"""SYN-GAP02-01..08 & EMX-P1-8: Unified concurrency slots, timeout/cancel lifecycle,
Web UI & MCP cancellation with tenant isolation, LTMLE bootstrap crash protection,
four-engine atomic publishing, and responsive SVG widths (strictly synthetic_only).
"""

from __future__ import annotations

import base64
import copy
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
from starlette.testclient import TestClient

from emulatrx_preview.dualmode_views import workbench_home_view
from emulatrx_preview.tte_runner import TTERunner
from emulatrx_preview.tte_views import result_view
from emulatrx_tte._common import ContractError, GateBlockedError, json_bytes
from emulatrx_tte.gformula import generate_synthetic_gformula_cohort, run_gformula
from emulatrx_tte.ltmle import (
    _fit_binary,
    analyze_ltmle,
    generate_synthetic_ltmle_cohort,
    read_ltmle_cohort,
    run_ltmle,
)
from emulatrx_tte.misclassification_qba import run_misclassification_qba
from emulatrx_tte.sequential_trials import run_sequential, synth_sequential

ROOT = Path(__file__).resolve().parents[1]
SEQUENTIAL = json.loads((ROOT / "examples/tte_sequential_v1.json").read_text(encoding="utf-8"))
GFORMULA = json.loads((ROOT / "examples/tte_gformula_v1.json").read_text(encoding="utf-8"))
LTMLE = json.loads((ROOT / "examples/tte_ltmle_v1.json").read_text(encoding="utf-8"))
MISCLASS = json.loads((ROOT / "examples/tte_misclassification_v1.json").read_text(encoding="utf-8"))
PREVIEW_PROTO = json.loads((ROOT / "examples/tte_preview_v1.json").read_text(encoding="utf-8"))


def _fast_gformula() -> dict:
    p = copy.deepcopy(GFORMULA)
    p["mc_size"] = 2000
    p["bootstrap_iterations"] = 40
    return p


def _fast_ltmle() -> dict:
    p = copy.deepcopy(LTMLE)
    p["followup_periods"] = 2
    p["positivity_gate"]["min_effective_sample_size"] = 15.0
    p["bootstrap_iterations"] = 40
    return p


def _fast_s3() -> dict:
    p = copy.deepcopy(MISCLASS)
    p["mc_iterations"] = 1000
    return p


class SyntheticGap02ServiceTests(unittest.TestCase):
    """SYN-GAP02-01..04 & SYN-GAP02-08: unified slots, timeout, cancel, MCP & tenant isolation."""

    def _boot_service(self, tmp: Path, *, max_slots: int = 1, slot_wait: str = "0"):
        (tmp / "web").write_text("w" * 40, encoding="utf-8")
        (tmp / "mcp").write_text("m" * 40, encoding="utf-8")
        tokens = {
            "tenant_a": ("01tenant_a" + "A" * 40)[:40],
            "tenant_b": ("02tenant_b" + "B" * 40)[:40],
        }
        (tmp / "user_tokens.json").write_text(json.dumps(tokens), encoding="utf-8")
        env = {
            "EMULATRX_RUNS_DIR": str(tmp / "runs"),
            "EMULATRX_WEB_PASSWORD_FILE": str(tmp / "web"),
            "EMULATRX_MCP_TOKEN_FILE": str(tmp / "mcp"),
            "EMULATRX_MCP_USER_TOKENS_FILE": str(tmp / "user_tokens.json"),
            "EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER": "0",
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_OFFLINE_RCT_CATALOG": "1",
            "EMULATRX_CODE_COMMIT": "c" * 40,
            "EMULATRX_CODE_DIRTY": "false",
            "EMULATRX_MAX_CONCURRENT_RUNS": str(max_slots),
            "EMULATRX_SLOT_WAIT_SECONDS": slot_wait,
        }
        return env, tokens

    @staticmethod
    def _wait_terminal(runner: TTERunner, run_id: str, timeout: float = 15.0) -> dict:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            st = runner.get(run_id)
            if st["state"] in ("completed", "blocked", "failed", "interrupted"):
                return st
            time.sleep(0.03)
        raise AssertionError(f"run {run_id} did not reach a terminal state within {timeout}s")

    def _assert_slot_available(self, runner: TTERunner, timeout: float = 5.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if runner._slot.acquire(blocking=False):
                runner._slot.release()
                return
            time.sleep(0.02)
        self.fail("concurrency slot remained leaked after terminal transition")

    def test_syn_gap02_01_02_slots_cancel_timeout_and_exception_recovery_for_all_four_engines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            env, _tokens = self._boot_service(root, max_slots=1, slot_wait="0")
            web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}

            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app

                service = importlib.reload(app)
                runner = service.runner

                specs = [
                    (
                        "L2-sequential",
                        "/api/v1/tte/sequential/run-synthetic?async=1",
                        {"protocol": copy.deepcopy(SEQUENTIAL), "seed": 42, "cases": 500},
                        "emulatrx_tte.sequential_trials.run_sequential",
                    ),
                    (
                        "L3-gformula",
                        "/api/v1/tte/gformula/run-synthetic?async=1",
                        {"protocol": _fast_gformula(), "seed": 42, "cases": 500},
                        "emulatrx_tte.gformula.run_gformula",
                    ),
                    (
                        "L4-ltmle",
                        "/api/v1/tte/ltmle/run-synthetic?async=1",
                        {"protocol": _fast_ltmle(), "seed": 42, "cases": 500},
                        "emulatrx_tte.ltmle.run_ltmle",
                    ),
                    (
                        "S3-misclassification",
                        "/api/v1/tte/misclassification-qba?async=1",
                        {"protocol": _fast_s3()},
                        "emulatrx_tte.misclassification_qba.analyze_misclassification",
                    ),
                ]

                with TestClient(service.app) as client:
                    for label, url, payload, patch_target in specs:
                        with self.subTest(engine=label):
                            entered = threading.Event()
                            release = threading.Event()

                            def blocking_engine(*args, **kwargs):
                                entered.set()
                                release.wait(15.0)
                                raise RuntimeError("unblocked after test")

                            with mock.patch(patch_target, side_effect=blocking_engine):
                                started = client.post(url, headers=web_auth, json=payload)
                                self.assertEqual(started.status_code, 202, started.text)
                                body = started.json()
                                run_id = body["run_id"]
                                self.assertTrue(entered.wait(5.0), f"{label} did not enter compute")

                                # Slot saturation: concurrent S3 or L4 request returns 429 BUSY.
                                busy = client.post(
                                    "/api/v1/tte/misclassification-qba",
                                    headers=web_auth,
                                    json={"protocol": _fast_s3()},
                                )
                                self.assertEqual(busy.status_code, 429, busy.text)
                                self.assertEqual(busy.json()["code"], "BUSY")

                                # In-flight /runs/{run_id} page renders cancel button.
                                run_page = client.get(f"/runs/{run_id}", headers=web_auth)
                                self.assertEqual(run_page.status_code, 200)
                                self.assertIn("btn-cancel-synthetic-run", run_page.text)

                                # Negative: unauthenticated cancel -> 401.
                                self.assertEqual(client.post(f"/api/v1/tte/runs/{run_id}/cancel").status_code, 401)

                                # Negative: cross-origin cancel -> 400 ORIGIN_MISMATCH; run still active.
                                bad_origin = client.post(
                                    f"/api/v1/tte/runs/{run_id}/cancel",
                                    headers={**web_auth, "Origin": "https://evil.example"},
                                )
                                self.assertEqual(bad_origin.status_code, 400)
                                self.assertEqual(bad_origin.json()["code"], "ORIGIN_MISMATCH")

                                # Positive: cancel via unified endpoint -> 202.
                                cancel_resp = client.post(f"/api/v1/tte/runs/{run_id}/cancel", headers=web_auth)
                                self.assertEqual(cancel_resp.status_code, 202, cancel_resp.text)
                                self.assertTrue(cancel_resp.json()["cancel_requested"])

                                terminal = self._wait_terminal(runner, run_id, timeout=10.0)
                                release.set()
                                self.assertEqual(
                                    (terminal["state"], terminal["stage"], terminal.get("error_code")),
                                    ("failed", "cancelled", "RUN_CANCELLED"),
                                )
                                self.assertIsNone(terminal["gate_status"])
                                self.assertTrue(terminal["finished_utc"])
                                self.assertEqual([p.name for p in runner._path(run_id).iterdir()], ["status.json"])

                                # Idempotent repeat cancel on already-cancelled run -> 202.
                                repeat = client.post(f"/api/dual-runs/{run_id}/cancel", headers=web_auth)
                                self.assertEqual(repeat.status_code, 202, repeat.text)
                                self.assertTrue(repeat.json()["already_terminal"])
                                self.assertTrue(repeat.json()["cancel_requested"])

                                self._assert_slot_available(runner)

                    # Timeout recovery on L4 & S3
                    for label, url, payload, patch_target in specs[2:]:
                        with self.subTest(timeout_engine=label):
                            entered = threading.Event()
                            release = threading.Event()

                            def slow_engine(*args, **kwargs):
                                entered.set()
                                release.wait(15.0)
                                raise RuntimeError("still sleeping")

                            with mock.patch("emulatrx_preview.tte_runner.RUN_TIMEOUT_SECONDS", 0.25), \
                                 mock.patch(patch_target, side_effect=slow_engine):
                                started = client.post(url, headers=web_auth, json=payload)
                                self.assertEqual(started.status_code, 202)
                                run_id = started.json()["run_id"]
                                self.assertTrue(entered.wait(5.0))
                                terminal = self._wait_terminal(runner, run_id, timeout=10.0)
                                release.set()
                                self.assertEqual(
                                    (terminal["state"], terminal["stage"], terminal.get("error_code")),
                                    ("failed", "timed_out", "RUN_TIMEOUT"),
                                )
                                self.assertEqual([p.name for p in runner._path(run_id).iterdir()], ["status.json"])
                                self._assert_slot_available(runner)

                    # Exception recovery: engine crash must still release slot cleanly.
                    with mock.patch("emulatrx_tte.misclassification_qba.analyze_misclassification", side_effect=RuntimeError("boom")):
                        with self.assertRaises(RuntimeError):
                            runner.run_outcome_misclassification_qba(_fast_s3(), wait=True)
                    self._assert_slot_available(runner)

                    # Next healthy run succeeds after cancel + timeout + exception.
                    healthy = client.post("/api/v1/tte/misclassification-qba", headers=web_auth, json={"protocol": _fast_s3()})
                    self.assertEqual(healthy.status_code, 200, healthy.text)
                    self.assertEqual(healthy.json()["gate_status"], "passed")
                    self._assert_slot_available(runner)

                    # Negative: non-synthetic_only (user_cohort) run cannot be cancelled -> 403 RUN_CANCEL_UNSUPPORTED.
                    upload = client.post("/api/sessions/upload", headers=web_auth, json={"sample_id": "t2dm_cv_carolina"})
                    self.assertEqual(upload.status_code, 200)
                    sid = upload.json()["session_id"]
                    mapping = upload.json()["default_mapping"]
                    user_run = client.post(
                        "/api/dual-runs",
                        headers=web_auth,
                        json={"project_mode": "user_cohort", "session_id": sid, "mapping": mapping},
                    )
                    self.assertEqual(user_run.status_code, 202, user_run.text)
                    u_rid = user_run.json()["run_id"]
                    self._wait_terminal(runner, u_rid, timeout=30.0)
                    reject = client.post(f"/api/v1/tte/runs/{u_rid}/cancel", headers=web_auth)
                    self.assertEqual(reject.status_code, 403, reject.text)
                    self.assertEqual(reject.json()["code"], "RUN_CANCEL_UNSUPPORTED")

    def test_syn_gap02_03_04_mcp_cancel_tool_and_cross_tenant_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            env, tokens = self._boot_service(root, max_slots=2, slot_wait="0")
            headers_a = {
                "Authorization": f"Bearer {tokens['tenant_a']}",
                "Accept": "application/json, text/event-stream",
            }
            headers_b = {
                "Authorization": f"Bearer {tokens['tenant_b']}",
                "Accept": "application/json, text/event-stream",
            }

            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app

                service = importlib.reload(app)
                runner = service.runner

                with TestClient(service.app) as client:
                    listed = client.post("/mcp", headers=headers_a, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                    self.assertEqual(listed.status_code, 200)
                    self.assertIn("cancel_synthetic_run", listed.text)

                    entered = threading.Event()
                    release = threading.Event()

                    def slow_ltmle(*args, **kwargs):
                        entered.set()
                        release.wait(15.0)
                        raise RuntimeError("released")

                    with mock.patch("emulatrx_tte.ltmle.run_ltmle", side_effect=slow_ltmle):
                        started = client.post(
                            "/mcp",
                            headers=headers_a,
                            json={
                                "jsonrpc": "2.0",
                                "id": 2,
                                "method": "tools/call",
                                "params": {
                                    "name": "run_ltmle_synthetic",
                                    "arguments": {"protocol": _fast_ltmle(), "seed": 42, "cases": 500, "wait": False},
                                },
                            },
                        )
                        self.assertEqual(started.status_code, 200, started.text)
                        started_payload = json.loads(started.json()["result"]["content"][0]["text"])
                        run_id = started_payload["run_id"]
                        self.assertEqual(started_payload["user_namespace"], "tenant_a")
                        self.assertTrue(entered.wait(5.0))

                        # Cross-tenant MCP cancel from tenant_b -> rejected with RUN_NOT_FOUND!
                        cross_mcp = client.post(
                            "/mcp",
                            headers=headers_b,
                            json={
                                "jsonrpc": "2.0",
                                "id": 3,
                                "method": "tools/call",
                                "params": {"name": "cancel_synthetic_run", "arguments": {"run_id": run_id}},
                            },
                        )
                        self.assertEqual(cross_mcp.status_code, 200)
                        self.assertTrue(cross_mcp.json()["result"]["isError"], cross_mcp.text)
                        self.assertIn("RUN_NOT_FOUND", cross_mcp.text)

                        # Cross-tenant HTTP cancel from tenant_b -> rejected with 404 RUN_NOT_FOUND!
                        cross_http = client.post(
                            f"/api/v1/tte/runs/{run_id}/cancel",
                            headers={"Authorization": f"Bearer {tokens['tenant_b']}"},
                        )
                        self.assertEqual(cross_http.status_code, 404, cross_http.text)
                        self.assertEqual(cross_http.json()["code"], "RUN_NOT_FOUND")

                        # Same-tenant MCP cancel from tenant_a -> succeeds!
                        ok_mcp = client.post(
                            "/mcp",
                            headers=headers_a,
                            json={
                                "jsonrpc": "2.0",
                                "id": 4,
                                "method": "tools/call",
                                "params": {"name": "cancel_synthetic_run", "arguments": {"run_id": run_id}},
                            },
                        )
                        self.assertEqual(ok_mcp.status_code, 200, ok_mcp.text)
                        self.assertFalse(ok_mcp.json()["result"].get("isError"), ok_mcp.text)
                        cancel_out = json.loads(ok_mcp.json()["result"]["content"][0]["text"])
                        self.assertTrue(cancel_out["cancel_requested"])
                        self.assertEqual(cancel_out["user_namespace"], "tenant_a")

                        # Wait for terminal state via MCP get_tte_run_status
                        end = time.monotonic() + 10.0
                        status_out = {}
                        while time.monotonic() < end:
                            st = client.post(
                                "/mcp",
                                headers=headers_a,
                                json={
                                    "jsonrpc": "2.0",
                                    "id": 5,
                                    "method": "tools/call",
                                    "params": {"name": "get_tte_run_status", "arguments": {"run_id": run_id}},
                                },
                            )
                            status_out = json.loads(st.json()["result"]["content"][0]["text"])
                            if status_out["state"] == "failed":
                                break
                            time.sleep(0.03)
                        release.set()
                        self.assertEqual(status_out["state"], "failed")

                        # Idempotent repeat MCP cancel
                        repeat = client.post(
                            "/mcp",
                            headers=headers_a,
                            json={
                                "jsonrpc": "2.0",
                                "id": 6,
                                "method": "tools/call",
                                "params": {"name": "cancel_synthetic_run", "arguments": {"run_id": run_id}},
                            },
                        )
                        self.assertEqual(repeat.status_code, 200)
                        repeat_out = json.loads(repeat.json()["result"]["content"][0]["text"])
                        self.assertTrue(repeat_out["already_terminal"])
                        self.assertEqual(repeat_out["error_code"], "RUN_CANCELLED")
                        self._assert_slot_available(runner)

    def test_syn_gap02_08_wizard_async_synthetic_only_boundary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            env, _tokens = self._boot_service(root, max_slots=2, slot_wait="0")
            web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app

                service = importlib.reload(app)
                with TestClient(service.app) as client:
                    for url, proto in (
                        ("/api/v1/tte/wizard-longitudinal/ltmle/run-synthetic?async=1", _fast_ltmle()),
                        ("/api/v1/tte/wizard-misclassification/run-synthetic?async=1", _fast_s3()),
                    ):
                        resp = client.post(url, headers=web_auth, json={"project_mode": "user_cohort", "protocol": proto})
                        self.assertEqual(resp.status_code, 403, resp.text)
                        self.assertEqual(resp.json()["code"], "WIZARD_LONGITUDINAL_SYNTHETIC_ONLY")
                    self.assertEqual(list((root / "runs").rglob("status.json")), [])


class SyntheticGap02WebUITests(unittest.TestCase):
    """Web wizard cancel button rendering and JS async cancel flows (L2/L3/L4 + S3)."""

    def test_web_ui_renders_cancel_buttons_for_longitudinal_s3_and_running_page(self):
        html_home = workbench_home_view()
        for token in (
            'id="btn-cancel-longitudinal"',
            "cancelActiveLongitudinalRun()",
            'id="longitudinal-status"',
            'id="btn-cancel-w4-s3"',
            "cancelActiveW4S3Run()",
            'id="w4-s3-status"',
            "/api/v1/tte/runs/",
        ):
            self.assertIn(token, html_home)

        running_html = result_view(
            {"run_id": "abc123", "state": "running", "stage": "running", "source_mode": "synthetic_only"},
            Path("/tmp"),
        )
        self.assertIn("id='btn-cancel-synthetic-run'", running_html)
        self.assertIn("/api/v1/tte/runs/abc123/cancel", running_html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for JS UI cancel test")
    def test_js_wizard_longitudinal_and_s3_inflight_cancel_flows(self):
        script = r"""
const fs = require('fs'), vm = require('vm');
function makeEl(initialVal) {
  const classes = new Set();
  return {
    value: initialVal ?? '',
    checked: false,
    disabled: false,
    textContent: '',
    innerHTML: '',
    classList: {
      toggle(name, force) { if (force) classes.add(name); else classes.delete(name); },
      contains(name) { return classes.has(name); }
    },
    setAttribute() {}
  };
}
const els = {
  'l4-followup': makeEl('3'), 'l4-kind': makeEl('continuous'), 'l4-lag': makeEl('1'),
  'l4-operator': makeEl('>='), 'l4-threshold': makeEl('0.5'), 'l4-calibration': makeEl('0.1'),
  'l4-max-ipw': makeEl('50'), 'l4-seed': makeEl('42'), 'l4-cases': makeEl('500'),
  'btn-run-longitudinal': makeEl(''), 'btn-cancel-longitudinal': makeEl(''),
  'longitudinal-status': makeEl(''), 'longitudinal-error': makeEl(''), 'longitudinal-result': makeEl(''),
  'w4-qba-grid': makeEl('{"se_treated":[0.9],"se_control":[0.9],"sp_treated":[0.95],"sp_control":[0.95]}'),
  'w4-pba-priors': makeEl('{"se_treated":{"family":"beta","alpha":90,"beta":10},"se_control":{"family":"beta","alpha":90,"beta":10},"sp_treated":{"family":"beta","alpha":95,"beta":5},"sp_control":{"family":"beta","alpha":95,"beta":5}}'),
  'w4-correlation': makeEl('non_differential'), 'w4-min-compatible': makeEl('0.5'),
  'w4-mc': makeEl('1000'), 'w4-seed': makeEl('20261217'), 'w4-upstream-run-id': makeEl(''),
  'btn-run-w4-s3': makeEl(''), 'btn-cancel-w4-s3': makeEl(''),
  'w4-s3-status': makeEl(''), 'w4-s3-error': makeEl(''), 'w4-s3-result': makeEl('')
};
els['btn-cancel-longitudinal'].classList.toggle('hidden', true);
els['btn-cancel-w4-s3'].classList.toggle('hidden', true);

const calls = [];
let l4Cancelled = false, s3Cancelled = false;
async function mockFetch(url, opts) {
  calls.push({ url, method: (opts && opts.method) || 'GET' });
  if (url === '/api/v1/tte/wizard-longitudinal/ltmle/run-synthetic?async=1') {
    return { ok: true, status: 202, json: async () => ({ run_id: 'synrun_l4', state: 'queued', status_url: '/api/v1/tte/wizard-longitudinal/ltmle/runs/synrun_l4' }) };
  }
  if (url === '/api/v1/tte/runs/synrun_l4/cancel') {
    l4Cancelled = true;
    return { ok: true, status: 202, json: async () => ({ run_id: 'synrun_l4', cancel_requested: true, already_terminal: false, state: 'running' }) };
  }
  if (url === '/api/v1/tte/wizard-longitudinal/ltmle/runs/synrun_l4') {
    if (!l4Cancelled) {
      await context.cancelActiveLongitudinalRun();
      return { ok: true, status: 200, json: async () => ({ run_id: 'synrun_l4', state: 'running' }) };
    }
    return { ok: true, status: 200, json: async () => ({ run_id: 'synrun_l4', state: 'failed', stage: 'cancelled', error_code: 'RUN_CANCELLED' }) };
  }
  if (url === '/api/v1/tte/wizard-misclassification/run-synthetic?async=1') {
    return { ok: true, status: 202, json: async () => ({ run_id: 'synrun_s3', state: 'queued', status_url: '/api/v1/tte/wizard-misclassification/runs/synrun_s3' }) };
  }
  if (url === '/api/v1/tte/runs/synrun_s3/cancel') {
    s3Cancelled = true;
    return { ok: true, status: 202, json: async () => ({ run_id: 'synrun_s3', cancel_requested: true, already_terminal: false, state: 'running' }) };
  }
  if (url === '/api/v1/tte/wizard-misclassification/runs/synrun_s3') {
    if (!s3Cancelled) {
      await context.cancelActiveW4S3Run();
      return { ok: true, status: 200, json: async () => ({ run_id: 'synrun_s3', state: 'running' }) };
    }
    return { ok: true, status: 200, json: async () => ({ run_id: 'synrun_s3', state: 'failed', stage: 'cancelled', error_code: 'RUN_CANCELLED' }) };
  }
  throw Error('Unexpected fetch: ' + url);
}

const context = {
  STATE: { mode: 'simulated_cohort', simDesignMode: 'ltmle', currentStep: 4, longitudinalResult: null },
  BOOT: { wizard_ccw_enabled: false, wizard_longitudinal_enabled: true, wizard_misclassification_enabled: true },
  document: { getElementById: id => els[id] || null, querySelector: () => null },
  fetch: mockFetch,
  AbortController,
  encodeURIComponent,
  setTimeout: (fn) => { fn(); return 0; },
  escHtml: s => s,
  goStep: n => { context.STATE.currentStep = n; },
  invalidateDownstream: () => {},
  syncCcwPanelsVisibility: () => {},
  switchSimDesignMode: () => {},
  showError: () => {},
  isCcwActive: () => false,
  setStep4Locked: () => {},
  setStep5Enabled: () => {},
  preflightFreshPassed: () => false,
  renderStudyTimeline: () => {},
  renderSummaryChips: () => {}
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);

(async () => {
  await context.runWizardLongitudinal();
  if (!l4Cancelled) throw Error('L4 cancel endpoint was not called');
  if (!els['longitudinal-error'].textContent.includes('RUN_CANCELLED')) throw Error('L4 RUN_CANCELLED message missing');
  if (!els['btn-cancel-longitudinal'].classList.contains('hidden')) throw Error('L4 cancel button remained visible after cancel');
  if (els['btn-run-longitudinal'].disabled) throw Error('L4 run button remained disabled after cancel');

  await context.runWizardMisclassification();
  if (!s3Cancelled) throw Error('S3 cancel endpoint was not called');
  if (!els['w4-s3-error'].textContent.includes('RUN_CANCELLED')) throw Error('S3 RUN_CANCELLED message missing');
  if (!els['btn-cancel-w4-s3'].classList.contains('hidden')) throw Error('S3 cancel button remained visible after cancel');
  if (els['btn-run-w4-s3'].disabled) throw Error('S3 run button remained disabled after cancel');
})().catch(err => { console.error(err); process.exit(1); });
"""
        proc = subprocess.run(
            [
                "node",
                "-e",
                script,
                str(ROOT / "emulatrx_preview/wizard_longitudinal_ui.js"),
                str(ROOT / "emulatrx_preview/wizard_misclassification_ui.js"),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class EmxP18EngineResilienceTests(unittest.TestCase):
    """SYN-GAP02-05..07 (EMX-P1-8): LTMLE bootstrap crash guard, 4-engine atomic publish, responsive SVG."""

    def test_syn_gap02_05_ltmle_bootstrap_crash_protection_and_transparent_accounting(self):
        # Direct _fit_binary guard for empty and non-finite design matrices
        with self.assertRaises(RuntimeError):
            _fit_binary([], [])
        with self.assertRaises(np.linalg.LinAlgError):
            _fit_binary([[1.0, float("nan")]], [1.0])

        p = _fast_ltmle()
        p["bootstrap_iterations"] = 40
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            proto_path = root / "ltmle.json"
            cohort_path = root / "cohort.csv"
            proto_path.write_text(json.dumps(p), encoding="utf-8")
            generate_synthetic_ltmle_cohort(proto_path, 42, 600, cohort_path)
            data = read_ltmle_cohort(cohort_path, p)

            # Case 1: Partial degenerate bootstrap draws (LinAlgError / RuntimeError / non-finite)
            real_analyze = analyze_ltmle
            call_count = {"n": 0}

            def flaky_bootstrap(*args, **kwargs):
                call_count["n"] += 1
                if not kwargs.get("bootstrap", False):
                    if call_count["n"] == 2:
                        raise np.linalg.LinAlgError("singular matrix in degenerate resample")
                    if call_count["n"] == 3:
                        raise RuntimeError("positivity gate inconsistency")
                    if call_count["n"] == 4:
                        res = real_analyze(*args, **kwargs)
                        first_key = next(iter(res["estimates"]))
                        res["estimates"][first_key]["risk"] = float("nan")
                        return res
                return real_analyze(*args, **kwargs)

            with mock.patch("emulatrx_tte.ltmle.analyze_ltmle", side_effect=flaky_bootstrap):
                partial = real_analyze(data, p, bootstrap=True, _compare=False)
            bdiag = partial["diagnostics"]["bootstrap_diagnostics"]
            self.assertEqual(bdiag["requested_iterations"], 40)
            self.assertEqual(bdiag["failed_iterations"], 3)
            self.assertEqual(bdiag["valid_iterations"], 37)
            self.assertTrue(bdiag["sufficient"])
            self.assertEqual(bdiag["status"], "ok")
            for item in partial["estimates"].values():
                self.assertIsNotNone(item["cluster_bootstrap_ci_95"])
                self.assertIn("risk", item["cluster_bootstrap_ci_95"])
            # Strict JSON serialization (allow_nan=False) must pass
            json_bytes(partial)

            # Case 2: All bootstrap resamples fail -> never crashes, never fabricates zero-width CI
            def always_singular(*args, **kwargs):
                if not kwargs.get("bootstrap", False):
                    raise np.linalg.LinAlgError("all resamples degenerate")
                return real_analyze(*args, **kwargs)

            with mock.patch("emulatrx_tte.ltmle.analyze_ltmle", side_effect=always_singular):
                degraded = real_analyze(data, p, bootstrap=True, _compare=False)
            bdiag_fail = degraded["diagnostics"]["bootstrap_diagnostics"]
            self.assertEqual(bdiag_fail["requested_iterations"], 40)
            self.assertEqual(bdiag_fail["valid_iterations"], 0)
            self.assertEqual(bdiag_fail["failed_iterations"], 40)
            self.assertFalse(bdiag_fail["sufficient"])
            self.assertEqual(bdiag_fail["status"], "insufficient_valid_draws")
            for item in degraded["estimates"].values():
                self.assertIsNone(item["cluster_bootstrap_ci_95"])
                self.assertIsNone(item["se_ratio_eic_over_bootstrap"])
            json_bytes(degraded)

    def test_syn_gap02_06_07_four_engines_atomic_publish_and_responsive_svg(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            l2_proto = root / "l2.json"
            l2_cohort = root / "l2.csv"
            l2_proto.write_text(json.dumps(SEQUENTIAL), encoding="utf-8")
            synth_sequential(l2_proto, 42, 500, l2_cohort)

            l3_proto = root / "l3.json"
            l3_cohort = root / "l3.csv"
            l3_proto.write_text(json.dumps(_fast_gformula()), encoding="utf-8")
            generate_synthetic_gformula_cohort(l3_proto, 42, 500, l3_cohort)

            l4_proto = root / "l4.json"
            l4_cohort = root / "l4.csv"
            l4_proto.write_text(json.dumps(_fast_ltmle()), encoding="utf-8")
            generate_synthetic_ltmle_cohort(l4_proto, 42, 600, l4_cohort)

            s3_proto = root / "s3.json"
            s3_proto.write_text(json.dumps(_fast_s3()), encoding="utf-8")

            engines = [
                ("L2", lambda out: run_sequential(l2_proto, l2_cohort, out), "sequential_cif_comparison.svg", "emulatrx_tte.sequential_trials.atomic_write_text"),
                ("L3", lambda out: run_gformula(l3_proto, l3_cohort, out), "gformula_cif_curves.svg", "emulatrx_tte.gformula.atomic_write_text"),
                ("L4", lambda out: run_ltmle(l4_proto, l4_cohort, out), "ltmle_vs_gformula_cif.svg", "emulatrx_tte.ltmle.atomic_write_text"),
                ("S3", lambda out: run_misclassification_qba(s3_proto, out), "misclassification_qba.svg", "emulatrx_tte.misclassification_qba.atomic_write_text"),
            ]

            for label, fn, svg_name, write_patch in engines:
                with self.subTest(engine=label):
                    # 1. Interrupted publish leaves NO destination dir and NO sibling stage dir
                    broken_parent = root / f"broken_{label}"
                    broken_parent.mkdir()
                    broken_out = broken_parent / "out"
                    with mock.patch(write_patch, side_effect=OSError("simulated mid-write crash")):
                        with self.assertRaises(ContractError) as exc_cm:
                            fn(broken_out)
                    self.assertEqual(exc_cm.exception.code, "OUTPUT_IO_ERROR")
                    self.assertFalse(broken_out.exists(), f"{label} left partial output dir on failure")
                    self.assertEqual(list(broken_parent.iterdir()), [], f"{label} leaked temp staging dir")

                    # 2. Healthy publish uses os.replace and leaves zero temp files
                    ok_parent = root / f"ok_{label}"
                    ok_parent.mkdir()
                    ok_out = ok_parent / "out"
                    replace_calls = []
                    real_replace = os.replace

                    def spy_replace(src, dst):
                        replace_calls.append((str(src), str(dst)))
                        return real_replace(src, dst)

                    with mock.patch("os.replace", side_effect=spy_replace):
                        fn(ok_out)
                    self.assertTrue(ok_out.is_dir())
                    self.assertTrue(any(dst == str(ok_out) for _src, dst in replace_calls), f"{label} did not atomically os.replace output dir")
                    self.assertEqual([p.name for p in ok_parent.iterdir()], ["out"])
                    self.assertFalse([p for p in ok_out.iterdir() if p.name.startswith(".")])

                    # 3. Responsive SVG checks
                    svg = (ok_out / svg_name).read_text(encoding="utf-8")
                    self.assertRegex(svg, r'viewBox="0 0 \d+ \d+"')
                    self.assertIn('width="100%"', svg)
                    self.assertIn("max-width:100%", svg)
                    self.assertIn("height:auto", svg)
                    self.assertNotRegex(svg, r'<svg[^>]*\bwidth="\d+"')


if __name__ == "__main__":
    unittest.main()
