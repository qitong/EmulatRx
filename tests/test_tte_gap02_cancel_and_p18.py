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
from emulatrx_tte._common import (
    ContractError, GateBlockedError, SyntheticRunCancelEvent,
    SyntheticRunCancelledError, check_synthetic_execution_guard, json_bytes,
    synthetic_execution_guard,
)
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

    def test_real_ltmle_checkpoint_timeout_sync_and_async_without_cancel(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env, _tokens = self._boot_service(Path(tmpdir))
            env["EMULATRX_LONGITUDINAL_RUN_TIMEOUT_SECONDS"] = "0.15"
            web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app

                service = importlib.reload(app)
                runner = service.runner
                with TestClient(service.app) as client:
                    for async_run in (False, True):
                        with self.subTest(async_run=async_run):
                            url = "/api/v1/tte/ltmle/run-synthetic" + ("?async=1" if async_run else "")
                            response = client.post(
                                url, headers=web_auth,
                                json={"protocol": _fast_ltmle(), "seed": 42, "cases": 500},
                            )
                            if async_run:
                                self.assertEqual(response.status_code, 202, response.text)
                                run_id = response.json()["run_id"]
                                terminal = self._wait_terminal(runner, run_id)
                            else:
                                self.assertEqual(response.status_code, 504, response.text)
                                self.assertEqual(response.json()["code"], "RUN_TIMEOUT")
                                self.assertEqual(response.json()["error_code"], "RUN_TIMEOUT")
                                run_id = response.json()["run_id"]
                                terminal = runner.get(run_id)
                            self.assertEqual(
                                (terminal["state"], terminal["stage"], terminal.get("error_code")),
                                ("failed", "timed_out", "RUN_TIMEOUT"),
                            )
                            self._assert_slot_available(runner)
                            self.assertEqual([p.name for p in runner._path(run_id).iterdir()], ["status.json"])
                            # A new request may use the slot as soon as the timed-out worker exits.
                            with mock.patch("emulatrx_preview.tte_runner.RUN_TIMEOUT_SECONDS", 10):
                                retry = client.post(
                                    "/api/v1/tte/misclassification-qba", headers=web_auth,
                                    json={"protocol": _fast_s3()},
                                )
                            self.assertEqual(retry.status_code, 200, retry.text)
                            self.assertEqual(retry.json()["state"], "completed")

    def test_cooperative_user_cancel_before_deadline_keeps_cancel_attribution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env, _tokens = self._boot_service(Path(tmpdir))
            web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
            entered = threading.Event()

            def cooperative_engine(*_args, **_kwargs):
                entered.set()
                while True:
                    check_synthetic_execution_guard()
                    time.sleep(0.005)

            with mock.patch.dict(os.environ, env), \
                 mock.patch("emulatrx_preview.tte_runner.RUN_TIMEOUT_SECONDS", 2), \
                 mock.patch("emulatrx_tte.ltmle.run_ltmle", side_effect=cooperative_engine):
                from emulatrx_preview import app

                service = importlib.reload(app)
                runner = service.runner
                with TestClient(service.app) as client:
                    started = client.post(
                        "/api/v1/tte/ltmle/run-synthetic?async=1", headers=web_auth,
                        json={"protocol": _fast_ltmle(), "seed": 42, "cases": 500},
                    )
                    self.assertEqual(started.status_code, 202, started.text)
                    run_id = started.json()["run_id"]
                    self.assertTrue(entered.wait(5))
                    cancelled = client.post(f"/api/v1/tte/runs/{run_id}/cancel", headers=web_auth)
                    self.assertEqual(cancelled.status_code, 202, cancelled.text)
                    terminal = self._wait_terminal(runner, run_id)
                    self.assertEqual(
                        (terminal["state"], terminal["stage"], terminal.get("error_code")),
                        ("failed", "cancelled", "RUN_CANCELLED"),
                    )
                    self._assert_slot_available(runner)
                    self.assertEqual([p.name for p in runner._path(run_id).iterdir()], ["status.json"])

        # The request time, rather than the next checkpoint time, decides a deadline race.
        cancel_event = SyntheticRunCancelEvent()
        deadline = time.monotonic() + 0.01
        cancel_event.set()
        time.sleep(0.02)
        with synthetic_execution_guard(cancel_event=cancel_event, deadline=deadline):
            with self.assertRaises(SyntheticRunCancelledError):
                check_synthetic_execution_guard()

        late_cancel = SyntheticRunCancelEvent()
        expired_deadline = time.monotonic() - 0.01
        late_cancel.set()
        with synthetic_execution_guard(cancel_event=late_cancel, deadline=expired_deadline):
            with self.assertRaises(TimeoutError):
                check_synthetic_execution_guard()

    def test_post_publish_timeout_rollback_is_invisible_to_concurrent_reader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = TTERunner(Path(tmpdir) / "runs")
            published = threading.Event()
            release_publish = threading.Event()
            read_started = threading.Event()
            read_done = threading.Event()
            observed = []

            def publish(dest, status, _computed):
                status.update(state="completed", stage="completed")
                runner._write_status(dest, status)
                (dest / "partial.txt").write_text("partial", encoding="utf-8")
                published.set()
                self.assertTrue(release_publish.wait(5))
                return dict(status)

            with mock.patch("emulatrx_preview.tte_runner.RUN_TIMEOUT_SECONDS", 0.5):
                started = runner._run_managed_synthetic_task(
                    kind="outcome_misclassification_qba", initial_fields={},
                    compute_fn=lambda: {}, publish_fn=publish, wait=False,
                )
            run_id = started["run_id"]
            self.assertTrue(published.wait(5))

            def read_status():
                read_started.set()
                observed.append(runner.get(run_id))
                read_done.set()

            reader = threading.Thread(target=read_status)
            reader.start()
            self.assertTrue(read_started.wait(5))
            time.sleep(0.6)
            self.assertFalse(read_done.is_set(), "reader observed completed before rollback")
            release_publish.set()
            reader.join(5)
            self.assertFalse(reader.is_alive())
            self.assertEqual((observed[0]["state"], observed[0]["stage"]), ("failed", "timed_out"))
            self._assert_slot_available(runner)
            self.assertEqual([p.name for p in runner._path(run_id).iterdir()], ["status.json"])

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

                                # Negative: cross-origin cancel -> 403 ORIGIN_MISMATCH; run still active.
                                bad_origin = client.post(
                                    f"/api/v1/tte/runs/{run_id}/cancel",
                                    headers={**web_auth, "Origin": "https://evil.example"},
                                )
                                self.assertEqual(bad_origin.status_code, 403)
                                self.assertEqual(bad_origin.json()["code"], "ORIGIN_MISMATCH")

                                # Positive: cancel via unified endpoint -> 202.
                                cancel_resp = client.post(f"/api/v1/tte/runs/{run_id}/cancel", headers=web_auth)
                                self.assertEqual(cancel_resp.status_code, 202, cancel_resp.text)
                                self.assertTrue(cancel_resp.json()["cancel_requested"])

                                terminal = self._wait_terminal(runner, run_id, timeout=10.0)
                                self.assertEqual(
                                    (terminal["state"], terminal["stage"], terminal.get("error_code")),
                                    ("failed", "cancelled", "RUN_CANCELLED"),
                                )
                                # Blocking 1: while worker has not yet exited, slot MUST stay occupied (no oversubscription).
                                self.assertFalse(
                                    runner._slot.acquire(blocking=False),
                                    f"{label} released concurrency slot before worker exited on cancel",
                                )
                                still_busy = client.post(
                                    "/api/v1/tte/misclassification-qba",
                                    headers=web_auth,
                                    json={"protocol": _fast_s3()},
                                )
                                self.assertEqual(still_busy.status_code, 429, still_busy.text)
                                self.assertEqual(still_busy.json()["code"], "BUSY")

                                # Once worker actually exits, slot is freed exactly once.
                                release.set()
                                self.assertIsNone(terminal["gate_status"])
                                self.assertTrue(terminal["finished_utc"])
                                self.assertEqual([p.name for p in runner._path(run_id).iterdir()], ["status.json"])

                                # Idempotent repeat cancel on already-cancelled run -> 202.
                                repeat = client.post(f"/api/dual-runs/{run_id}/cancel", headers=web_auth)
                                self.assertEqual(repeat.status_code, 202, repeat.text)
                                self.assertTrue(repeat.json()["already_terminal"])
                                self.assertTrue(repeat.json()["cancel_requested"])

                                self._assert_slot_available(runner)

                    # Timeout recovery on L4 & S3 (including strict non-oversubscription before worker exit)
                    for label, url, payload, patch_target in specs[2:]:
                        with self.subTest(timeout_engine=label):
                            entered = threading.Event()
                            release = threading.Event()

                            def slow_engine(*args, **kwargs):
                                entered.set()
                                release.wait(15.0)
                                raise RuntimeError("still sleeping")

                            with mock.patch("emulatrx_preview.tte_runner.RUN_TIMEOUT_SECONDS", 0.2), \
                                 mock.patch(patch_target, side_effect=slow_engine):
                                started = client.post(url, headers=web_auth, json=payload)
                                self.assertEqual(started.status_code, 202)
                                run_id = started.json()["run_id"]
                                self.assertTrue(entered.wait(5.0))
                                terminal = self._wait_terminal(runner, run_id, timeout=10.0)
                                self.assertEqual(
                                    (terminal["state"], terminal["stage"], terminal.get("error_code")),
                                    ("failed", "timed_out", "RUN_TIMEOUT"),
                                )
                                # Blocking 1: worker still blocked -> second task MUST be rejected with 429 BUSY.
                                self.assertFalse(
                                    runner._slot.acquire(blocking=False),
                                    f"{label} released concurrency slot before worker exited on timeout",
                                )
                                oversub = client.post(
                                    "/api/v1/tte/misclassification-qba",
                                    headers=web_auth,
                                    json={"protocol": _fast_s3()},
                                )
                                self.assertEqual(oversub.status_code, 429, oversub.text)
                                self.assertEqual(oversub.json()["code"], "BUSY")

                                release.set()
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

    def test_syn_gap02_same_origin_enforces_full_scheme_host_port(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            env, _tokens = self._boot_service(root, max_slots=2, slot_wait="0")
            web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app

                service = importlib.reload(app)
                completed = service.runner.run_outcome_misclassification_qba(_fast_s3(), wait=True)
                rid = completed["run_id"]

                # HTTPS client: cross-scheme http://testserver MUST be rejected (even with spoofed X-Forwarded-Proto);
                # https://testserver[:443] accepted.
                with TestClient(service.app, base_url="https://testserver") as https_client:
                    cross_scheme = https_client.post(
                        f"/api/v1/tte/runs/{rid}/cancel",
                        headers={**web_auth, "Origin": "http://testserver"},
                    )
                    self.assertEqual(cross_scheme.status_code, 403, cross_scheme.text)
                    self.assertEqual(cross_scheme.json()["code"], "ORIGIN_MISMATCH")

                    # Blocking 1 (Round-2): spoofed X-Forwarded-Proto header MUST NEVER bypass scheme check,
                    # even if EMULATRX_TRUST_X_FORWARDED_PROTO=1 is set in env.
                    with mock.patch.dict(os.environ, {"EMULATRX_TRUST_X_FORWARDED_PROTO": "1"}):
                        spoofed_xfp = https_client.post(
                            f"/api/v1/tte/runs/{rid}/cancel",
                            headers={**web_auth, "Origin": "http://testserver", "X-Forwarded-Proto": "http"},
                        )
                        self.assertEqual(spoofed_xfp.status_code, 403, spoofed_xfp.text)
                        self.assertEqual(spoofed_xfp.json()["code"], "ORIGIN_MISMATCH")

                    # Non-blocking 1 (Round-2): malformed IPv6 / port Origins MUST return deterministic 403 ORIGIN_MISMATCH (never 500).
                    for malformed_origin in (
                        "https://[broken",
                        "https://[::1:443",
                        "https://testserver:999999",
                        "https://testserver:abc",
                        "",
                        "null",
                    ):
                        malformed = https_client.post(
                            f"/api/v1/tte/runs/{rid}/cancel",
                            headers={**web_auth, "Origin": malformed_origin},
                        )
                        self.assertEqual(malformed.status_code, 403, (malformed_origin, malformed.text))
                        self.assertEqual(malformed.json()["code"], "ORIGIN_MISMATCH")

                    # Referer fallback when Origin is absent: reject cross-scheme/host/port/malformed, allow same-origin.
                    for bad_ref in (
                        "http://testserver/wizard",
                        "https://evil.example/wizard",
                        "https://testserver:8443/wizard",
                        "https://[broken/wizard",
                        "",
                        "null",
                    ):
                        ref_rej = https_client.post(
                            f"/api/v1/tte/runs/{rid}/cancel",
                            headers={**web_auth, "Referer": bad_ref},
                        )
                        self.assertEqual(ref_rej.status_code, 403, (bad_ref, ref_rej.text))
                        self.assertEqual(ref_rej.json()["code"], "ORIGIN_MISMATCH")

                    ok_ref = https_client.post(
                        f"/api/v1/tte/runs/{rid}/cancel",
                        headers={**web_auth, "Referer": "https://testserver/wizard"},
                    )
                    self.assertEqual(ok_ref.status_code, 202, ok_ref.text)

                    for valid_origin in ("https://testserver", "https://testserver:443"):
                        ok = https_client.post(
                            f"/api/v1/tte/runs/{rid}/cancel",
                            headers={**web_auth, "Origin": valid_origin},
                        )
                        self.assertEqual(ok.status_code, 202, ok.text)

                # HTTP client: cross-scheme https://testserver, wrong port, malformed IPv6, and null origin MUST be rejected.
                service = importlib.reload(app)
                with TestClient(service.app, base_url="http://testserver") as http_client:
                    for bad_origin in (
                        "https://testserver",
                        "http://testserver:8080",
                        "null",
                        "http://testserver/evil",
                        "https://[broken",
                    ):
                        bad = http_client.post(
                            f"/api/v1/tte/runs/{rid}/cancel",
                            headers={**web_auth, "Origin": bad_origin},
                        )
                        self.assertEqual(bad.status_code, 403, (bad_origin, bad.text))
                        self.assertEqual(bad.json()["code"], "ORIGIN_MISMATCH")

                    with mock.patch.dict(os.environ, {"EMULATRX_TRUST_X_FORWARDED_PROTO": "1"}):
                        spoofed_https = http_client.post(
                            f"/api/v1/tte/runs/{rid}/cancel",
                            headers={**web_auth, "X-Forwarded-Proto": "https", "Origin": "https://testserver"},
                        )
                        self.assertEqual(spoofed_https.status_code, 403, spoofed_https.text)
                        self.assertEqual(spoofed_https.json()["code"], "ORIGIN_MISMATCH")

                    for valid_origin in ("http://testserver", "http://testserver:80"):
                        ok = http_client.post(
                            f"/api/v1/tte/runs/{rid}/cancel",
                            headers={**web_auth, "Origin": valid_origin},
                        )
                        self.assertEqual(ok.status_code, 202, ok.text)

                    # Round-4 Blocking 1: all dedicated same-origin endpoints MUST uniformly return 403 ORIGIN_MISMATCH.
                    evil_headers = {**web_auth, "Origin": "https://evil.example"}
                    endpoint_cases = (
                        ("cancel", "POST", f"/api/v1/tte/runs/{rid}/cancel", {"headers": evil_headers}, "json"),
                        ("runs", "POST", "/runs", {"headers": evil_headers, "data": {"study_title": "SYN"}}, "html"),
                        ("validate", "POST", "/validate", {"headers": evil_headers, "data": {"study_title": "SYN"}}, "html"),
                        ("protocol_edit", "POST", "/protocol/edit", {"headers": evil_headers, "data": {"study_title": "SYN"}}, "html"),
                        ("delete_session", "DELETE", "/api/sessions/nonexistent-session", {"headers": evil_headers}, "json"),
                    )
                    for name, method, path, kwargs, mode in endpoint_cases:
                        with self.subTest(endpoint=name):
                            resp = http_client.request(method, path, **kwargs)
                            self.assertEqual(resp.status_code, 403, (name, resp.text))
                            if mode == "json":
                                self.assertEqual(resp.json()["code"], "ORIGIN_MISMATCH")
                            else:
                                self.assertIn("ORIGIN_MISMATCH", resp.text)

                    # Non-origin form errors on /runs, /validate, /protocol/edit MUST preserve HTTP 400.
                    for form_path in ("/runs", "/validate", "/protocol/edit"):
                        with self.subTest(non_origin_400=form_path):
                            resp = http_client.post(form_path, headers=web_auth, data={"study_title": "incomplete"})
                            self.assertEqual(resp.status_code, 400, (form_path, resp.text))

    def test_syn_gap02_cancel_racing_completion_returns_idempotent_already_terminal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = TTERunner(Path(tmpdir) / "runs")
            done = runner.run_outcome_misclassification_qba(_fast_s3(), wait=True)
            rid = done["run_id"]
            real_status = runner._status
            calls = {"n": 0}

            def racing_status(path: Path):
                calls["n"] += 1
                actual = real_status(path)
                if calls["n"] == 1:
                    # Simulate reading in-flight status right before worker finalizes and removes event.
                    return dict(actual, state="running", stage="running")
                return actual

            with mock.patch.object(runner, "_status", side_effect=racing_status):
                resp = runner.cancel_synthetic(rid)
            self.assertTrue(resp["already_terminal"])
            self.assertEqual(resp["state"], "completed")
            self.assertFalse(resp["cancel_requested"])

            # Genuine orphan (persists as running on disk with no active event) still raises RUN_CANCEL_UNAVAILABLE.
            orphan_path = runner._path(rid)
            orphan_st = dict(real_status(orphan_path), state="running", stage="running")
            runner._write_status(orphan_path, orphan_st)
            with self.assertRaises(ContractError) as exc_cm:
                runner.cancel_synthetic(rid)
            self.assertEqual(exc_cm.exception.code, "RUN_CANCEL_UNAVAILABLE")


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

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for JS race condition tests")
    def test_js_wizard_cancel_races_before_202_and_late_stale_cancel_response(self):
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
function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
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

let handler = null;
const context = {
  STATE: { mode: 'simulated_cohort', simDesignMode: 'ltmle', currentStep: 4, longitudinalResult: null },
  BOOT: { wizard_ccw_enabled: false, wizard_longitudinal_enabled: true, wizard_misclassification_enabled: true },
  document: { getElementById: id => els[id] || null, querySelector: () => null },
  fetch: (url, opts) => handler(url, opts),
  AbortController,
  encodeURIComponent,
  setTimeout: (fn) => { Promise.resolve().then(fn); return 0; },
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
  // Race 1 (L4): click Cancel BEFORE 202 returns run_id -> must NOT lose run_id and MUST POST /cancel!
  const l4Submit = deferred();
  const l4CancelCalls = [];
  handler = async (url) => {
    if (url.endsWith('/ltmle/run-synthetic?async=1')) return l4Submit.promise;
    if (url === '/api/v1/tte/runs/l4_pre202/cancel') {
      l4CancelCalls.push(url);
      return { ok: true, status: 202, json: async () => ({ run_id: 'l4_pre202', cancel_requested: true, already_terminal: false, state: 'running' }) };
    }
    if (url === '/api/v1/tte/wizard-longitudinal/ltmle/runs/l4_pre202') {
      return { ok: true, status: 200, json: async () => ({ run_id: 'l4_pre202', state: 'failed', stage: 'cancelled', error_code: 'RUN_CANCELLED' }) };
    }
    throw Error('Unexpected L4 Race 1 fetch: ' + url);
  };
  const l4RunPromise = context.runWizardLongitudinal();
  await Promise.resolve();
  await context.cancelActiveLongitudinalRun();
  l4Submit.resolve({ ok: true, status: 202, json: async () => ({ run_id: 'l4_pre202', state: 'queued', status_url: '/api/v1/tte/wizard-longitudinal/ltmle/runs/l4_pre202' }) });
  await l4RunPromise;
  if (l4CancelCalls.length !== 1) throw Error('L4 Race 1: cancel was not dispatched after 202 arrived');
  if (!els['longitudinal-error'].textContent.includes('RUN_CANCELLED')) throw Error('L4 Race 1: missing RUN_CANCELLED');

  // Race 1 (S3): click Cancel BEFORE 202 returns run_id -> must POST /cancel after 202!
  const s3Submit = deferred();
  const s3CancelCalls = [];
  handler = async (url) => {
    if (url.endsWith('/wizard-misclassification/run-synthetic?async=1')) return s3Submit.promise;
    if (url === '/api/v1/tte/runs/s3_pre202/cancel') {
      s3CancelCalls.push(url);
      return { ok: true, status: 202, json: async () => ({ run_id: 's3_pre202', cancel_requested: true, already_terminal: false, state: 'running' }) };
    }
    if (url === '/api/v1/tte/wizard-misclassification/runs/s3_pre202') {
      return { ok: true, status: 200, json: async () => ({ run_id: 's3_pre202', state: 'failed', stage: 'cancelled', error_code: 'RUN_CANCELLED' }) };
    }
    throw Error('Unexpected S3 Race 1 fetch: ' + url);
  };
  const s3RunPromise = context.runWizardMisclassification();
  await Promise.resolve();
  await context.cancelActiveW4S3Run();
  s3Submit.resolve({ ok: true, status: 202, json: async () => ({ run_id: 's3_pre202', state: 'queued', status_url: '/api/v1/tte/wizard-misclassification/runs/s3_pre202' }) });
  await s3RunPromise;
  if (s3CancelCalls.length !== 1) throw Error('S3 Race 1: cancel was not dispatched after 202 arrived');
  if (!els['w4-s3-error'].textContent.includes('RUN_CANCELLED')) throw Error('S3 Race 1: missing RUN_CANCELLED');

  // Race 2 (L4 & S3): stale cancel response from old run arrives LATE after new run started -> must NOT clobber new run!
  const staleL4Cancel = deferred();
  const newL4Poll = deferred();
  let l4SubmitCount = 0;
  handler = async (url) => {
    if (url.endsWith('/ltmle/run-synthetic?async=1')) {
      l4SubmitCount += 1;
      const rid = l4SubmitCount === 1 ? 'l4_old' : 'l4_new';
      return { ok: true, status: 202, json: async () => ({ run_id: rid, state: 'queued', status_url: '/api/v1/tte/wizard-longitudinal/ltmle/runs/' + rid }) };
    }
    if (url === '/api/v1/tte/runs/l4_old/cancel') return staleL4Cancel.promise;
    if (url === '/api/v1/tte/wizard-longitudinal/ltmle/runs/l4_old') {
      return { ok: true, status: 200, json: async () => ({ run_id: 'l4_old', state: 'running' }) };
    }
    if (url === '/api/v1/tte/wizard-longitudinal/ltmle/runs/l4_new') return newL4Poll.promise;
    if (url === '/api/v1/tte/runs/l4_new/cancel') {
      return { ok: false, status: 500, json: async () => ({ error: 'HTTP 500 transient' }) };
    }
    throw Error('Unexpected L4 Race 2 fetch: ' + url);
  };
  const oldL4Promise = context.runWizardLongitudinal();
  await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
  const staleCancelPromise = context.cancelActiveLongitudinalRun();
  const newL4Promise = context.runWizardLongitudinal();
  await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
  staleL4Cancel.resolve({ ok: true, status: 202, json: async () => ({ run_id: 'l4_old', already_terminal: true, state: 'completed' }) });
  await staleCancelPromise;
  if (!els['btn-run-longitudinal'].disabled) throw Error('L4 Race 2: stale cancel re-enabled run button during new run');
  if (els['btn-cancel-longitudinal'].classList.contains('hidden')) throw Error('L4 Race 2: stale cancel hid cancel button during new run');

  // Recoverable non-2xx cancel error on l4_new re-enables cancel button
  await context.cancelActiveLongitudinalRun();
  if (els['btn-cancel-longitudinal'].disabled) throw Error('L4 Error recovery: cancel button stayed disabled after 500');
  if (!els['longitudinal-error'].textContent.includes('500')) throw Error('L4 Error recovery: missing error feedback');

  newL4Poll.resolve({ ok: true, status: 200, json: async () => ({ run_id: 'l4_new', state: 'failed', stage: 'cancelled', error_code: 'RUN_CANCELLED' }) });
  await Promise.all([oldL4Promise, newL4Promise]);

  // Same Race 2 for S3
  const staleS3Cancel = deferred();
  const newS3Poll = deferred();
  let s3SubmitCount = 0;
  handler = async (url) => {
    if (url.endsWith('/wizard-misclassification/run-synthetic?async=1')) {
      s3SubmitCount += 1;
      const rid = s3SubmitCount === 1 ? 's3_old' : 's3_new';
      return { ok: true, status: 202, json: async () => ({ run_id: rid, state: 'queued', status_url: '/api/v1/tte/wizard-misclassification/runs/' + rid }) };
    }
    if (url === '/api/v1/tte/runs/s3_old/cancel') return staleS3Cancel.promise;
    if (url === '/api/v1/tte/wizard-misclassification/runs/s3_old') {
      return { ok: true, status: 200, json: async () => ({ run_id: 's3_old', state: 'running' }) };
    }
    if (url === '/api/v1/tte/wizard-misclassification/runs/s3_new') return newS3Poll.promise;
    if (url === '/api/v1/tte/runs/s3_new/cancel') throw new Error('offline');
    throw Error('Unexpected S3 Race 2 fetch: ' + url);
  };
  const oldS3Promise = context.runWizardMisclassification();
  await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
  const staleS3CancelPromise = context.cancelActiveW4S3Run();
  const newS3Promise = context.runWizardMisclassification();
  await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
  staleS3Cancel.resolve({ ok: true, status: 202, json: async () => ({ run_id: 's3_old', already_terminal: true, state: 'completed' }) });
  await staleS3CancelPromise;
  if (!els['btn-run-w4-s3'].disabled) throw Error('S3 Race 2: stale cancel re-enabled run button during new run');
  if (els['btn-cancel-w4-s3'].classList.contains('hidden')) throw Error('S3 Race 2: stale cancel hid cancel button during new run');

  // Network error on S3 cancel re-enables cancel button
  await context.cancelActiveW4S3Run();
  if (els['btn-cancel-w4-s3'].disabled) throw Error('S3 Error recovery: cancel button stayed disabled after network error');

  newS3Poll.resolve({ ok: true, status: 200, json: async () => ({ run_id: 's3_new', state: 'failed', stage: 'cancelled', error_code: 'RUN_CANCELLED' }) });
  await Promise.all([oldS3Promise, newS3Promise]);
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
                    self.assertIn('style="max-width:100%;height:auto;display:block"', svg)
                    self.assertNotIn(' height="auto"', svg.split(">", 1)[0])
                    self.assertNotRegex(svg, r'<svg[^>]*\bwidth="\d+"')

    def test_syn_gap02_svg_max_followup_k24_vertices_strictly_within_viewbox(self):
        """Blocking 4: K=24 (max legal follow-up periods) polyline points stay strictly inside viewBox."""

        def assert_all_polylines_in_bounds(svg_text: str, expected_points: int) -> None:
            vb = re.search(r'viewBox="0 0 (\d+(?:\.\d+)?) (\d+(?:\.\d+)?)"', svg_text)
            self.assertIsNotNone(vb, svg_text[:200])
            vw, vh = float(vb.group(1)), float(vb.group(2))
            polylines = re.findall(r'points="([^"]+)"', svg_text)
            self.assertTrue(polylines, "expected at least one polyline")
            for pts_str in polylines:
                pairs = [tuple(float(v) for v in p.split(",")) for p in pts_str.strip().split()]
                self.assertEqual(len(pairs), expected_points)
                for x, y in pairs:
                    self.assertGreaterEqual(x, 0.0)
                    self.assertLessEqual(x, vw)
                    self.assertGreaterEqual(y, 0.0)
                    self.assertLessEqual(y, vh)

        curve_24 = [round(0.01 + 0.03 * j, 4) for j in range(24)]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # L3 g-formula K=24
            gf_proto = copy.deepcopy(_fast_gformula())
            gf_proto["followup_periods"] = 24
            gf_p = root / "gf24.json"
            gf_c = root / "gf24.csv"
            gf_p.write_text(json.dumps(gf_proto), encoding="utf-8")
            gf_c.write_text("subject_id,period,treatment,event,censored,baseline_risk,biomarker\nSYN-000001,0,0,0,0,0,0.5\n", encoding="utf-8")
            mock_gf = {
                "status": "passed", "gate_status": "passed",
                "natural_course": [{"time": k + 1, "observed_cif": curve_24[k], "predicted_cif": curve_24[k], "absolute_residual": 0.0, "standardized_residual": 0.0} for k in range(24)],
                "period_diagnostics": {"period_treatment_cells": [], "n_unique_subjects": 500, "n_period_rows": 5000},
                "primary_time": 24,
                "comparison_tiers": {
                    "tier_1_naive_baseline": {"always_treat_risk": 0.4, "never_treat_risk": 0.5, "risk_difference": -0.1},
                    "tier_2_conventional_time_varying": {"always_treat_risk": 0.42, "never_treat_risk": 0.5, "risk_difference": -0.08},
                },
                "estimates": {
                    "always": {"cif_curve": curve_24, "risk": curve_24[-1], "risk_difference": -0.05, "risk_ratio": 0.9, "bootstrap_95_ci": {"risk_difference": [-0.1, 0.0]}},
                    "never": {"cif_curve": [min(0.95, v + 0.05) for v in curve_24], "risk": min(0.95, curve_24[-1] + 0.05), "risk_difference": 0.0, "risk_ratio": 1.0, "bootstrap_95_ci": {"risk_difference": [0.0, 0.0]}},
                },
            }
            with mock.patch("emulatrx_tte.gformula.read_gformula_cohort", return_value=[]), \
                 mock.patch("emulatrx_tte.gformula.analyze_gformula", return_value=mock_gf):
                run_gformula(gf_p, gf_c, root / "gf24_out")
            assert_all_polylines_in_bounds((root / "gf24_out" / "gformula_cif_curves.svg").read_text(encoding="utf-8"), 24)

            # L4 LTMLE K=24
            lt_proto = copy.deepcopy(_fast_ltmle())
            lt_proto["followup_periods"] = 24
            lt_p = root / "lt24.json"
            lt_c = root / "lt24.csv"
            lt_p.write_text(json.dumps(lt_proto), encoding="utf-8")
            lt_c.write_text("subject_id,period,treatment,event,censored,baseline_risk,biomarker\nSYN-000001,0,0,0,0,0,0.5\n", encoding="utf-8")
            mock_lt = {
                "diagnostics": {
                    "gate_status": "passed",
                    "support_diagnostics": {"always": {"followers_per_period": [100] * 24, "min_period_ess": 50.0, "minimum_conditional_adherence_probability": 0.2, "max_observed_cumulative_ipw": 5.0}},
                    "period_diagnostics": {"period_treatment_cells": [], "n_unique_subjects": 500, "n_period_rows": 5000},
                    "gformula_cif_curves": {"always": curve_24, "never": [min(0.95, v + 0.05) for v in curve_24]},
                    "gformula_vs_ltmle_contrast": {},
                    "limitations": [],
                },
                "estimates": {
                    "always": {"cif_curve": curve_24, "risk": curve_24[-1], "eic_se": 0.01, "eic_mean": 0.0, "eic_ci_95": [0.68, 0.72], "cluster_bootstrap_ci_95": {"risk": [0.68, 0.72]}, "risk_difference": -0.05, "risk_ratio": 0.9},
                    "never": {"cif_curve": [min(0.95, v + 0.05) for v in curve_24], "risk": min(0.95, curve_24[-1] + 0.05), "eic_se": 0.01, "eic_mean": 0.0, "eic_ci_95": [0.73, 0.77], "cluster_bootstrap_ci_95": {"risk": [0.73, 0.77]}, "risk_difference": 0.0, "risk_ratio": 1.0},
                },
            }
            with mock.patch("emulatrx_tte.ltmle.read_ltmle_cohort", return_value=[]), \
                 mock.patch("emulatrx_tte.ltmle.analyze_ltmle", return_value=mock_lt):
                run_ltmle(lt_p, lt_c, root / "lt24_out")
            assert_all_polylines_in_bounds((root / "lt24_out" / "ltmle_vs_gformula_cif.svg").read_text(encoding="utf-8"), 24)

            # L2 sequential trials K=24
            sq_proto = copy.deepcopy(SEQUENTIAL)
            sq_proto["trial_followup_periods"] = 24
            sq_p = root / "sq24.json"
            sq_c = root / "sq24.csv"
            sq_p.write_text(json.dumps(sq_proto), encoding="utf-8")
            sq_c.write_text("subject_id,period,treatment,event,censored,baseline_risk\nSYN-000001,0,0,0,0,0\n", encoding="utf-8")
            mock_sq = {
                "cif_by_arm": {"0": curve_24, "1": [max(0.0, v - 0.01) for v in curve_24]},
                "risk_difference": -0.01, "risk_ratio": 0.98, "risk_difference_ci95": [-0.05, 0.03],
                "unclustered_person_trial_se_rd": 0.01, "clustered_sandwich_se_rd": 0.02,
                "n_unique_subjects": 500, "n_person_trials": 1000,
                "surveillance_diagnostics": {"warning": False},
                "comparison_tiers": {
                    "tier_1": {"naive_ever_vs_never_primary_event_risk": {"0": 0.5, "1": 0.48}, "single_origin_m0": {"risk_difference": -0.01}},
                    "tier_2": {}, "tier_3": {},
                },
            }
            with mock.patch("emulatrx_tte.sequential_trials.read_person_period", return_value=[]), \
                 mock.patch("emulatrx_tte.sequential_trials._estimate", return_value=mock_sq):
                run_sequential(sq_p, sq_c, root / "sq24_out")
            assert_all_polylines_in_bounds((root / "sq24_out" / "sequential_cif_comparison.svg").read_text(encoding="utf-8"), 24)


if __name__ == "__main__":
    unittest.main()
