"""End-to-end HTTP + Node VM tests for EmulatRx-W2 Step-5 RCT benchmark & NCO drawer (Issue #28)."""

from __future__ import annotations

import base64
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from starlette.testclient import TestClient

from emulatrx_tte.benchmarking import generate_hidden_confounding_benchmark_cohort


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_JS = ROOT / "emulatrx_preview" / "wizard_benchmark_ui.js"
BENCHMARK_ENDPOINT = "/api/v1/tte/benchmark"
ECOLOGICAL_DISCLAIMER = (
    "生态级外部参照探索（ipd_used=false）：研究层面数值接近目标 RCT 绝不证明无未测混杂、因果有效性或监管等效"
)
GREYED_BADGE_TEXT = "因阴性对照检出残余混杂，一致性徽章已失效置灰"
NO_RESULTS_TEXT = "该注册试验无公开结构化结果摘要，不可直接对标"


def _nco_window_fields(time_col: str) -> dict:
    return {
        "negative_control_time_col": time_col,
        "negative_control_t0_day": 0,
        "negative_control_risk_windows": [
            {"label": "short", "start_day": 1, "end_day": 14},
            {"label": "long", "start_day": 15, "end_day": 90},
        ],
    }

FROZEN_SHA256 = {
    "v1-codebase.ipynb": "eecb5a577512e21dd099f4710815008abb9c705f343746cd4eab199fcedce773",
    "environment.yml": "22f7c435f9858d907d292826c24eeb5b04aa6500d9afe149a4d26d667d307b2e",
    "emulatrx_tte/ccw.py": "627c60649dfc7b7879ecf732590313a565fb12b0fe6dc03e98dbc7c8f9072b1e",
    "emulatrx_tte/competing_risks.py": "e261e14637172a5d392ba18559ccb192f16725b847ab7129390376866a1662b7",
    "emulatrx_tte/weighting.py": "80b67457047634bfb39f74acac3086ca339d9c2bb5ac98558f23ca83c2f0d1fd",  # re-anchored for approved Issue #72 (EmulatRx-T149-P05)
    "emulatrx_tte/evalue.py": "c15ee5e3b84594b5bc1d014b172906c9f1a533f802aa6885bb059f2a061f1760",
    "emulatrx_tte/benchmarking.py": "31be65e18971ab958d4ab93462a57f228a4ff4765bcdbc951f4b86f0af297640",
}


class WizardBenchmarkDrawerTests(unittest.TestCase):
    def setUp(self):
        self.node = shutil.which("node")
        self.assertIsNotNone(self.node, "Node.js is required to execute wizard_benchmark_ui.js VM tests without skip")

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "web_secret").write_text("w" * 40, encoding="utf-8")
        (root / "mcp_secret").write_text("m" * 40, encoding="utf-8")
        (root / "user_tokens.json").write_text(
            json.dumps({"zhangsan": "z" * 40, "lisi": "l" * 40}),
            encoding="utf-8",
        )
        self.runs_dir = root / "runs"
        self.env = mock.patch.dict(
            os.environ,
            {
                "EMULATRX_RUNS_DIR": str(self.runs_dir),
                "EMULATRX_WEB_PASSWORD_FILE": str(root / "web_secret"),
                "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp_secret"),
                "EMULATRX_MCP_USER_TOKENS_FILE": str(root / "user_tokens.json"),
                "EMULATRX_CODE_COMMIT": "c" * 40,
                "EMULATRX_CODE_DIRTY": "false",
                "EMULATRX_ALLOWED_HOSTS": "testserver",
                "EMULATRX_TTE_DEPENDENCY_COMMIT": "c" * 40,
                "EMULATRX_OFFLINE_RCT_CATALOG": "1",
                "EMULATRX_ENABLE_BENCHMARKING": "1",
                "EMULATRX_ENABLE_WIZARD_CCW": "1",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)

        from emulatrx_preview import app as preview_app

        self.service = importlib.reload(preview_app)
        self.client = TestClient(self.service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.auth = {
            "Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()
        }
        self.zhang_auth = {"Authorization": "Bearer " + "z" * 40}
        self.li_auth = {"Authorization": "Bearer " + "l" * 40}

    def _wait_dual_run(self, run_id: str, timeout: float = 35.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            resp = self.client.get(f"/api/dual-runs/{run_id}", headers=self.auth)
            self.assertEqual(resp.status_code, 200, resp.text[:400])
            payload = resp.json()
            if payload.get("state") not in ("queued", "running"):
                return payload
            time.sleep(0.08)
        self.fail(f"Dual run {run_id} did not reach terminal state within {timeout}s")

    def _run_node_vm(self, script: str, payload: dict | None = None) -> dict:
        self.assertTrue(BENCHMARK_JS.is_file(), f"Missing frontend script: {BENCHMARK_JS}")
        proc = subprocess.run(
            [self.node, "-e", script, str(BENCHMARK_JS)],
            input=json.dumps(payload or {}, ensure_ascii=False),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        return json.loads(proc.stdout)

    def _render_report_in_vm(self, report: dict, *, http_ok: bool = True, selected_nco: str = "") -> str:
        vm_code = r"""
const fs = require('fs'), vm = require('vm');
const jsSource = fs.readFileSync(process.argv[1], 'utf8');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const context = {
  BOOT: { benchmarking_enabled: true, wizard_ccw_enabled: true },
  STATE: { mode: 'user_cohort', simDesignMode: 'static', currentRunId: 'run-1', lastRun: { run_id: 'run-1' } },
  isCcwActive: () => false,
  escHtml: s => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'),
  safeRecordHref: url => {
    const t = String(url ?? '').trim();
    return (t.startsWith('https://') || t.startsWith('http://')) ? t : '#';
  },
  invalidateDownstream: () => {}
};
vm.createContext(context);
vm.runInContext(jsSource, context);
const html = context.renderWizardBenchmarkOutcome(input.report, { httpOk: input.http_ok, selectedNcoCol: input.selected_nco });
process.stdout.write(JSON.stringify({ html }));
"""
        return self._run_node_vm(
            vm_code,
            {"report": report, "http_ok": http_ok, "selected_nco": selected_nco},
        )["html"]

    def _start_sample_run(
        self,
        sample_id: str,
        target_nct: str,
        *,
        confirm_mismatch: bool = False,
        max_abs_smd: float = 0.10,
        min_ess_ratio: float = 0.20,
    ) -> tuple[dict, dict, dict]:
        up = self.client.post("/api/sessions/upload", headers=self.auth, json={"sample_id": sample_id})
        self.assertEqual(up.status_code, 200, up.text)
        up_data = up.json()
        sid = up_data["session_id"]
        interp = up_data["interpretation"]

        sr = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={
                "session_id": sid,
                "project_mode": "user_cohort",
                "query": target_nct,
                "condition": interp.get("condition_query_en", ""),
                "intervention": interp.get("intervention_query_en", ""),
                "comparator": interp.get("comparator_query_en", ""),
                "outcome": interp.get("outcome_query_en", ""),
                "max_results": 8,
            },
        )
        self.assertEqual(sr.status_code, 200, sr.text)
        rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == target_nct)

        draft = self.client.post(
            "/api/rcts/draft",
            headers=self.auth,
            json={
                "project_mode": "user_cohort",
                "session_id": sid,
                "target_rct": rct,
                "confirm_arm_mismatch": confirm_mismatch,
                "confirm_protocol_mismatch": confirm_mismatch,
            },
        )
        self.assertEqual(draft.status_code, 200, draft.text)
        draft_data = draft.json()
        mapping = dict(draft_data["mapping"])
        mapping["bootstrap_iterations"] = 20
        mapping["max_abs_smd"] = max_abs_smd
        mapping["min_ess_ratio"] = min_ess_ratio

        preflight = self.client.post(
            "/api/v1/tte/diagnose-preflight",
            headers=self.auth,
            json={
                "project_mode": "user_cohort",
                "session_id": sid,
                "mapping": mapping,
                "target_rct": draft_data["target_rct"],
                "confirm_arm_mismatch": confirm_mismatch,
                "confirm_protocol_mismatch": confirm_mismatch,
            },
        )
        self.assertEqual(preflight.status_code, 200, preflight.text)

        started = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={
                "project_mode": "user_cohort",
                "session_id": sid,
                "mapping": mapping,
                "target_rct": draft_data["target_rct"],
                "confirm_arm_mismatch": confirm_mismatch,
                "confirm_protocol_mismatch": confirm_mismatch,
            },
        )
        self.assertEqual(started.status_code, 202, started.text)
        finished = self._wait_dual_run(started.json()["run_id"])
        return up_data, preflight.json(), finished

    def test_syn_nco_time_rest_receipt_and_fail_closed_without_artifacts(self):
        _upload, _preflight, finished = self._start_sample_run(
            "t2dm_cv_carolina_hidden_u", "NCT01243424"
        )
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]
        before = self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()
        missing = self.client.post(
            BENCHMARK_ENDPOINT, headers=self.auth,
            json={"run_id": rid, "nct_id": "NCT01243424",
                  "negative_control_outcome_col": "nco_frailty_fall_fracture",
                  "negative_control_time_col": "nco_frailty_time_days",
                  "negative_control_t0_day": 0},
        )
        self.assertEqual(missing.status_code, 400, missing.text)
        self.assertEqual(missing.json()["code"], "NCO_RISK_WINDOWS_REQUIRED")
        after_missing = self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()
        self.assertEqual(before["manifest_sha256"], after_missing["manifest_sha256"])

        for extra, expected_code in (
            ({"negative_control_time_col": None}, "NCO_TIME_COLUMN_REQUIRED"),
            ({"negative_control_t0_day": 1}, "NCO_T0_MISMATCH"),
            ({"negative_control_risk_windows": [{"label": "late", "start_day": 15, "end_day": 9999}]}, "NCO_WINDOW_OUTSIDE_FOLLOWUP"),
        ):
            invalid = self.client.post(
                BENCHMARK_ENDPOINT, headers=self.auth,
                json={"run_id": rid, "nct_id": "NCT01243424",
                      "negative_control_outcome_col": "nco_frailty_fall_fracture",
                      **_nco_window_fields("nco_frailty_time_days"), **extra},
            )
            self.assertEqual(invalid.status_code, 400, invalid.text)
            self.assertEqual(invalid.json()["code"], expected_code)
            self.assertEqual(before["manifest_sha256"],
                             self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()["manifest_sha256"])

        payload = {
            "run_id": rid, "nct_id": "NCT01243424",
            "negative_control_outcome_col": "nco_frailty_fall_fracture",
            "negative_control_time_col": "nco_frailty_time_days",
            "negative_control_t0_day": 0,
            "negative_control_risk_windows": [
                {"label": "short", "start_day": 1, "end_day": 14},
                {"label": "long", "start_day": 15, "end_day": 90},
            ],
        }
        response = self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json=payload)
        self.assertEqual(response.status_code, 200, response.text[:600])
        report = response.json()
        self.assertEqual(len(report["negative_control_windows"]), 2)
        self.assertEqual(report["negative_control_time_receipt"]["t0_day"], 0)
        self.assertEqual(report["negative_control_time_receipt"]["treatment_col"], "initiated_drug")
        self.assertEqual(report["negative_control_window_comparability"], "incomparable")
        self.assertFalse(report["consistency_conclusion_allowed"])
        html = self._render_report_in_vm(report, selected_nco="nco_frailty_fall_fracture")
        self.assertIn("时间窗不可比", html)
        self.assertNotIn("bm-badge-ok", html)
        dossier = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
        self.assertEqual(dossier.status_code, 200)
        self.assertIn("nco_frailty_time_days", dossier.text)
        self.assertIn(report["negative_control_time_receipt"]["run_sha256"], dossier.text)
        self.assertNotIn('class="badge badge-proximity"', dossier.text)

        repeated = self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json=payload)
        self.assertEqual(repeated.status_code, 200, repeated.text[:600])
        self.assertEqual(repeated.json()["negative_control_windows"], report["negative_control_windows"])
        self.assertEqual(repeated.json()["negative_control_time_receipt"], report["negative_control_time_receipt"])

        spoof = self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json={**payload, "treatment_col": "female"})
        self.assertEqual(spoof.status_code, 400)
        self.assertEqual(spoof.json()["code"], "RUN_ROLE_OVERRIDE_PROHIBITED")

    def test_syn_nco_time_mcp_run_id_uses_same_window_gate_and_receipt(self):
        _upload, _preflight, finished = self._start_sample_run(
            "t2dm_cv_carolina_hidden_u", "NCT01243424"
        )
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]
        run_dir = self.service.runner._path(rid)
        benchmark_path = run_dir / "benchmark_result.json"
        dossier_path = run_dir / "clinician_executive_dossier.html"
        before_manifest = self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()["manifest_sha256"]
        before_dossier = dossier_path.read_bytes()
        self.assertFalse(benchmark_path.exists())

        def mcp_call(arguments):
            response = self.client.post(
                "/mcp",
                headers={"Authorization": "Bearer " + "m" * 40,
                         "Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 516, "method": "tools/call",
                      "params": {"name": "benchmark_rct_and_negative_control", "arguments": arguments}},
            )
            self.assertEqual(response.status_code, 200, response.text[:600])
            return response.json()["result"]

        base = {"run_id": rid, "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_frailty_fall_fracture",
                "negative_control_time_col": "nco_frailty_time_days",
                "negative_control_t0_day": 0}
        for arguments, code in (
            (base, "NCO_RISK_WINDOWS_REQUIRED"),
            ({**base, **_nco_window_fields("nco_frailty_time_days"),
              "negative_control_time_col": ""}, "NCO_TIME_COLUMN_REQUIRED"),
            ({**base, **_nco_window_fields("missing_nco_time")}, "NCO_TIME_COLUMN_INVALID"),
            ({**base, **_nco_window_fields("initiated_drug")}, "NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE"),
            ({**base, **_nco_window_fields("nco_frailty_time_days"), "treatment_col": "female"},
             "RUN_ROLE_OVERRIDE_PROHIBITED"),
            ({**base, **_nco_window_fields("nco_frailty_time_days"), "negative_control_t0_day": 1}, "NCO_T0_MISMATCH"),
            ({**base, **_nco_window_fields("nco_frailty_time_days"),
              "negative_control_risk_windows": [{"label": "late", "start_day": 15, "end_day": 9999}]}, "NCO_WINDOW_OUTSIDE_FOLLOWUP"),
        ):
            result = mcp_call(arguments)
            self.assertTrue(result.get("isError"), result)
            self.assertIn(code, result["content"][0]["text"])
            self.assertFalse(benchmark_path.exists())
            self.assertEqual(dossier_path.read_bytes(), before_dossier)
            self.assertEqual(self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()["manifest_sha256"],
                             before_manifest)

        clean_args = {**base, "negative_control_outcome_col": "nco_clean_dental_visit",
                      **_nco_window_fields("nco_clean_time_days")}
        valid = mcp_call(clean_args)
        self.assertFalse(valid.get("isError"), valid)
        report = json.loads(valid["content"][0]["text"])
        self.assertEqual(report["negative_control_window_comparability"], "incomparable")
        self.assertFalse(report["negative_control"]["residual_confounding_alert"])
        self.assertFalse(report["consistency_conclusion_allowed"])
        self.assertEqual(report["overall_validity_flag"], "nco_time_window_incomparable")
        self.assertEqual(report["negative_control_time_receipt"]["treatment_col"], "initiated_drug")
        self.assertEqual(len(report["negative_control_windows"]), 2)
        self.assertTrue(benchmark_path.exists())
        self.assertIn(report["negative_control_time_receipt"]["run_sha256"], dossier_path.read_text())

        # An older red alert on the locked run must survive an NCO switch.
        red = mcp_call({**base, **_nco_window_fields("nco_frailty_time_days")})
        self.assertFalse(red.get("isError"), red)
        self.assertTrue(json.loads(red["content"][0]["text"])["negative_control"]["residual_confounding_alert"])
        switched = mcp_call(clean_args)
        self.assertFalse(switched.get("isError"), switched)
        switched_report = json.loads(switched["content"][0]["text"])
        self.assertTrue(switched_report["negative_control"]["residual_confounding_alert"])
        self.assertFalse(switched_report["consistency_conclusion_allowed"])

        # The established run_id call without NCO and the unbound SYN demo remain valid,
        # AND the locked run without NCO must still preserve its prior red alert (no whitewashing).
        legacy_run = mcp_call({"run_id": rid, "nct_id": "NCT01243424"})
        self.assertFalse(legacy_run.get("isError"), legacy_run)
        legacy_run_report = json.loads(legacy_run["content"][0]["text"])
        self.assertEqual(legacy_run_report["status"], "benchmarked")
        self.assertTrue(legacy_run_report["prior_negative_control_alert_preserved"])
        self.assertTrue(legacy_run_report["negative_control"]["residual_confounding_alert"])
        self.assertEqual(legacy_run_report["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(legacy_run_report["consistency_conclusion_allowed"])

        legacy_demo = mcp_call({"synthetic_demo": "clean_null", "n": 400})
        self.assertFalse(legacy_demo.get("isError"), legacy_demo)
        self.assertEqual(json.loads(legacy_demo["content"][0]["text"])["status"], "benchmarked")

    def test_positive_1_carolina_public_results_receipt_smd_bars_and_rct_duplicate(self):
        home = self.client.get("/", headers=self.auth)
        self.assertEqual(home.status_code, 200)
        dual = self.client.get("/dual", headers=self.auth)
        self.assertEqual(dual.status_code, 200)
        for page_html in (home.text, dual.text):
            self.assertIn("step5-benchmark-drawer", page_html)
            self.assertNotIn("benchmark-diagnostic-panel", page_html)
            self.assertIn("目标 RCT 公开结果对标与阴性对照体检抽屉", page_html)

        boot = self.client.get("/api/workbench/bootstrap", headers=self.auth)
        self.assertEqual(boot.status_code, 200)
        self.assertTrue(boot.json()["benchmarking_enabled"])

        up_data, preflight_data, finished = self._start_sample_run("t2dm_cv_carolina", "NCT01243424")
        self.assertTrue(preflight_data["gate_passed"])
        self.assertLessEqual(preflight_data["max_abs_smd_weighted"], 0.10)
        self.assertEqual(finished["state"], "completed")
        self.assertEqual(finished["gate_status"], "passed")

        # Verify NCO candidate column filtering excludes treatment, time, outcome, and ID columns
        cand_vm = r"""
const fs = require('fs'), vm = require('vm');
const jsSource = fs.readFileSync(process.argv[1], 'utf8');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const context = {
  BOOT: { benchmarking_enabled: true },
  STATE: { mode: 'user_cohort', simDesignMode: 'static', profile: input.profile, lastRun: input.run },
  isCcwActive: () => false,
  escHtml: s => String(s ?? ''),
  safeRecordHref: u => String(u ?? '#'),
  invalidateDownstream: () => {}
};
vm.createContext(context);
vm.runInContext(jsSource, context);
const cols = context.getBenchmarkCandidateNcoColumns(input.run).map(c => c.name);
process.stdout.write(JSON.stringify({ cols }));
"""
        cand_cols = self._run_node_vm(cand_vm, {"profile": up_data["profile"], "run": finished})["cols"]
        # Must strictly exclude core role columns, all PS-weighted covariates (including binary female/prior_ascvd),
        # and non-binary continuous columns (age_years, egfr_ml_min, hba1c_pct)
        for forbidden_col in (
            "deid_patient_id",
            "initiated_drug",
            "followup_months",
            "mace_outcome",
            "female",
            "prior_ascvd",
            "age_years",
            "egfr_ml_min",
            "hba1c_pct",
        ):
            self.assertNotIn(forbidden_col, cand_cols)
        self.assertEqual(cand_cols, ["nco_clean_dental_visit"])

        # Call POST /api/v1/tte/benchmark without NCO first, then with clean NCO
        resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": finished["run_id"], "nct_id": "NCT01243424"},
        )
        self.assertEqual(resp.status_code, 200, resp.text[:600])
        report = resp.json()
        self.assertEqual(report["status"], "benchmarked")
        self.assertIs(report["ipd_used"], False)
        self.assertEqual(report["source_receipt"]["nct_id"], "NCT01243424")
        self.assertEqual(len(report["source_receipt"]["payload_sha256"]), 64)
        baseline_rows = report["baseline_comparability"]["rows"]
        self.assertGreaterEqual(len(baseline_rows), 2)
        self.assertEqual({row["covariate"] for row in baseline_rows}, {"age", "female"})

        rendered = self._render_report_in_vm(report)
        self.assertIn("NCT01243424", rendered)
        self.assertIn(report["source_receipt"]["payload_sha256"], rendered)
        self.assertIn("ipd_used: false", rendered)
        self.assertIn(ECOLOGICAL_DISCLAIMER, rendered)
        self.assertIn('data-smd-approx-bar="1"', rendered)
        self.assertIn('data-benchmark-card="receipt"', rendered)
        self.assertIn('data-benchmark-card="duplicate"', rendered)
        self.assertIn('data-benchmark-card="nco"', rendered)
        self.assertIn("RCT-DUPLICATE", rendered)
        self.assertIn("Z_diff", rendered)
        self.assertNotIn('data-nco-bias-alert="1"', rendered)

        clean_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": finished["run_id"],
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_clean_dental_visit",
                **_nco_window_fields("nco_clean_time_days"),
            },
        )
        self.assertEqual(clean_resp.status_code, 200, clean_resp.text[:600])
        clean_report = clean_resp.json()
        self.assertEqual(clean_report["status"], "benchmarked")
        self.assertFalse(clean_report["negative_control"]["residual_confounding_alert"])
        clean_html = self._render_report_in_vm(clean_report, selected_nco="nco_clean_dental_visit")
        self.assertNotIn('data-nco-bias-alert="1"', clean_html)
        self.assertNotIn(GREYED_BADGE_TEXT, clean_html)

    def test_positive_2_hidden_confounder_u_balances_observed_smd_but_nco_triggers_red_alert_and_greys_badges(self):
        # 2A: White-box causal DAG verification under identical exogenous noise:
        # U precedes treatment, U -> T, U -> primary MACE Y, U -> NCO, and NCO(do(T=1)) === NCO(do(T=0)) elementwise!
        from emulatrx_tte.sample_cohorts import simulate_carolina_cohort_dgp, simulate_carolina_hidden_u_dgp

        clean_t0 = simulate_carolina_cohort_dgp(force_treatment=0)
        clean_t1 = simulate_carolina_cohort_dgp(force_treatment=1)
        self.assertTrue(np.array_equal(clean_t0["nco_clean_dental_visit"], clean_t1["nco_clean_dental_visit"]))

        obs_u = simulate_carolina_hidden_u_dgp(force_treatment=None)
        cf_t0 = simulate_carolina_hidden_u_dgp(force_treatment=0)
        cf_t1 = simulate_carolina_hidden_u_dgp(force_treatment=1)
        self.assertTrue(np.array_equal(cf_t0["hidden_u"], cf_t1["hidden_u"]))
        self.assertTrue(np.array_equal(obs_u["hidden_u"], cf_t0["hidden_u"]))
        # Exact zero structural causal effect of treatment on both NCOs for EVERY individual:
        self.assertTrue(np.array_equal(cf_t0["nco_frailty_fall_fracture"], cf_t1["nco_frailty_fall_fracture"]))
        self.assertEqual(
            float(np.mean(cf_t1["nco_frailty_fall_fracture"]) - np.mean(cf_t0["nco_frailty_fall_fracture"])),
            0.0,
        )
        self.assertTrue(np.array_equal(cf_t0["nco_clean_dental_visit"], cf_t1["nco_clean_dental_visit"]))
        # Verify U genuinely confounds BOTH treatment T and primary 3P-MACE outcome Y:
        high_u = obs_u["hidden_u"] > 0.0
        low_u = obs_u["hidden_u"] <= 0.0
        self.assertGreater(float(np.mean(obs_u["is_lina"][high_u]) - np.mean(obs_u["is_lina"][low_u])), 0.30)
        self.assertLess(float(np.mean(cf_t0["t_mace_mo"][high_u])), float(np.mean(cf_t0["t_mace_mo"][low_u])))
        self.assertGreater(float(np.mean(cf_t0["nco_frailty_fall_fracture"][high_u])), float(np.mean(cf_t0["nco_frailty_fall_fracture"][low_u])) + 0.15)

        # Built-in t2dm_cv_carolina_hidden_u sample cohort (100% SYN-* IDs) end-to-end through Wizard Step 4 -> Step 5
        _up_carolina, preflight_carolina, finished_carolina = self._start_sample_run(
            "t2dm_cv_carolina_hidden_u",
            "NCT01243424",
        )
        self.assertTrue(preflight_carolina["gate_passed"])
        self.assertLessEqual(preflight_carolina["max_abs_smd_weighted"], 0.10)
        used_covs = finished_carolina["ingest_manifest"]["column_mapping"]["selected_raw_covariates"]
        self.assertNotIn("nco_frailty_fall_fracture", used_covs)
        self.assertNotIn("nco_clean_dental_visit", used_covs)
        self.assertNotIn("hidden_u", used_covs)

        nco_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": finished_carolina["run_id"],
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_frailty_fall_fracture",
                **_nco_window_fields("nco_frailty_time_days"),
            },
        )
        self.assertEqual(nco_resp.status_code, 200, nco_resp.text[:600])
        nco_report = nco_resp.json()
        self.assertEqual(nco_report["status"], "benchmarked")
        self.assertTrue(nco_report["negative_control"]["residual_confounding_alert"])
        self.assertEqual(nco_report["negative_control"]["alert_code"], "NEGATIVE_CONTROL_BIAS_DETECTED")
        self.assertEqual(nco_report["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(nco_report["consistency_conclusion_allowed"])

        carolina_html = self._render_report_in_vm(nco_report, selected_nco="nco_frailty_fall_fracture")
        self.assertIn('data-nco-bias-alert="1"', carolina_html)
        self.assertIn("NEGATIVE_CONTROL_BIAS_DETECTED", carolina_html)
        self.assertIn(GREYED_BADGE_TEXT, carolina_html)
        self.assertIn("bm-badge-greyed", carolina_html)
        self.assertNotIn("bm-badge-ok", carolina_html)

        # 2B: Fixed-seed hidden-U synthetic cohort (seed=20261125) uploaded through the 5-step wizard API
        generated = generate_hidden_confounding_benchmark_cohort(
            n=1600,
            seed=20261125,
            hidden_confounding_strength=1.2,
        )
        df = generated["cohort"].copy()
        df.insert(0, "subject_id", [f"SYN-BENCH-{idx + 1:05d}" for idx in range(len(df))])
        df["initiated_drug"] = df["treatment"].map({1: "Linagliptin", 0: "Glimepiride"})
        df["followup_years"] = df["outcome_time"].round(4)
        df["mace_status"] = df["outcome_event"].map({1: "MACE_CV_Event", 0: "Alive_Censored"})
        df["negative_control_time_days"] = np.maximum(1, np.ceil(df["negative_control_time"] * 365)).astype(int)
        upload_df = df[
            [
                "subject_id",
                "age",
                "bmi",
                "prior_cvd",
                "initiated_drug",
                "followup_years",
                "mace_status",
                "negative_control_outcome",
                "negative_control_time_days",
            ]
        ]
        csv_bytes = upload_df.to_csv(index=False, lineterminator="\n").encode("utf-8")

        up = self.client.post(
            "/api/sessions/upload",
            headers=self.auth,
            files={"file": ("hidden_u_carolina.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"user_note": ""},
        )
        self.assertEqual(up.status_code, 200, up.text)
        sid = up.json()["session_id"]

        sr = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={
                "session_id": sid,
                "project_mode": "user_cohort",
                "query": "NCT01243424",
                "condition": "Type 2 Diabetes Cardiovascular Risk",
                "intervention": "Linagliptin",
                "comparator": "Glimepiride",
                "outcome": "Cardiovascular Death Myocardial Infarction Stroke MACE",
            },
        )
        self.assertEqual(sr.status_code, 200, sr.text)
        carolina_rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")

        mapping = {
            "id_column": "subject_id",
            "study_title": "Hidden U Synthetic Benchmark vs NCT01243424",
            "treatment_column": "initiated_drug",
            "comparator_value": "Glimepiride",
            "active_value": "Linagliptin",
            "time_column": "followup_years",
            "time_unit": "years",
            "outcome_column": "mace_status",
            "primary_event_values": ["MACE_CV_Event"],
            "competing_event_values": [],
            "censor_values": ["Alive_Censored"],
            "covariate_columns": ["age", "bmi", "prior_cvd"],
            "eligibility_criteria": [],
            "horizon_days": [365, 730, 1095],
            "administrative_end_day": 1500,
            "weight_method": "overlap",
            "max_abs_smd": 0.10,
            "min_ess_ratio": 0.20,
            "positivity_epsilon": 0.01,
            "bootstrap_iterations": 20,
            "seed": 42,
        }
        pf = self.client.post(
            "/api/v1/tte/diagnose-preflight",
            headers=self.auth,
            json={
                "project_mode": "user_cohort",
                "session_id": sid,
                "mapping": mapping,
                "target_rct": carolina_rct,
                "condition": "Type 2 Diabetes Cardiovascular Risk",
                "intervention": "Linagliptin",
                "comparator": "Glimepiride",
                "outcome": "Cardiovascular Death Myocardial Infarction Stroke MACE",
                "target_followup_days": 1095,
            },
        )
        self.assertEqual(pf.status_code, 200, pf.text)
        self.assertTrue(pf.json()["gate_passed"])
        self.assertLessEqual(pf.json()["max_abs_smd_weighted"], 0.10)

        run_resp = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={
                "project_mode": "user_cohort",
                "session_id": sid,
                "mapping": mapping,
                "target_rct": carolina_rct,
                "condition": "Type 2 Diabetes Cardiovascular Risk",
                "intervention": "Linagliptin",
                "comparator": "Glimepiride",
                "outcome": "Cardiovascular Death Myocardial Infarction Stroke MACE",
                "target_followup_days": 1095,
            },
        )
        self.assertEqual(run_resp.status_code, 202, run_resp.text)
        finished_hidden = self._wait_dual_run(run_resp.json()["run_id"])
        self.assertEqual(finished_hidden["state"], "completed")

        bm_hidden = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": finished_hidden["run_id"],
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "negative_control_outcome",
                **_nco_window_fields("negative_control_time_days"),
            },
        )
        self.assertEqual(bm_hidden.status_code, 200, bm_hidden.text[:600])
        hidden_report = bm_hidden.json()
        self.assertTrue(hidden_report["negative_control"]["residual_confounding_alert"])
        self.assertLess(hidden_report["negative_control"]["p_nco"], 0.01)
        self.assertFalse(hidden_report["consistency_conclusion_allowed"])

        hidden_html = self._render_report_in_vm(hidden_report, selected_nco="negative_control_outcome")
        self.assertIn('data-nco-bias-alert="1"', hidden_html)
        self.assertIn(GREYED_BADGE_TEXT, hidden_html)
        self.assertNotIn("bm-badge-ok", hidden_html)

    def test_negative_1_missing_results_section_honest_block_and_curated_citation_recovery(self):
        # KEYNOTE-189 (NCT02578680) is 4D protocol_aligned with oncology_io_nsclc but has no offline resultsSection
        _up_onc, pf_onc, finished_onc = self._start_sample_run("oncology_io_nsclc", "NCT02578680")
        self.assertTrue(pf_onc["gate_passed"])
        self.assertEqual(finished_onc["state"], "completed")

        no_res = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": finished_onc["run_id"], "nct_id": "NCT02578680"},
        )
        self.assertEqual(no_res.status_code, 200, no_res.text[:500])
        no_res_body = no_res.json()
        self.assertEqual(no_res_body["gate_code"], "BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION")
        self.assertFalse(no_res_body["benchmarkable"])
        self.assertIsNone(no_res_body["effect_comparison"])
        self.assertFalse(no_res_body["consistency_conclusion_allowed"])

        no_res_html = self._render_report_in_vm(no_res_body)
        self.assertIn(NO_RESULTS_TEXT, no_res_html)
        self.assertIn("BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION", no_res_html)
        self.assertNotIn("bm-badge-ok", no_res_html)
        self.assertNotIn('data-benchmark-card="duplicate"', no_res_html)

        # Empty source_citation still fails closed with BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION
        unsourced = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": finished_onc["run_id"],
                "nct_id": "NCT02578680",
                "curated_published_summary": {
                    "effect_scale": "hr",
                    "point_estimate": 0.49,
                    "ci_lower": 0.38,
                    "ci_upper": 0.64,
                    "n_treatment": 410,
                    "n_control": 206,
                    "primary_outcome_label": "Overall Survival",
                    "source_citation": "   ",
                },
            },
        )
        self.assertEqual(unsourced.status_code, 200)
        self.assertEqual(unsourced.json()["gate_code"], "BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION")

        # Supplying valid curated_published_summary with journal/DOI citation succeeds with ipd_used=false
        citation = "Gandhi L, et al. N Engl J Med. 2018;378(22):2078-2092. doi:10.1056/NEJMoa1801005"
        sourced = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": finished_onc["run_id"],
                "nct_id": "NCT02578680",
                "curated_published_summary": {
                    "effect_scale": "hr",
                    "point_estimate": 0.49,
                    "ci_lower": 0.38,
                    "ci_upper": 0.64,
                    "n_treatment": 410,
                    "n_control": 206,
                    "primary_outcome_label": "Overall Survival",
                    "source_citation": citation,
                    "source_url": "https://pubmed.ncbi.nlm.nih.gov/29658856/",
                },
            },
        )
        self.assertEqual(sourced.status_code, 200, sourced.text[:600])
        sourced_body = sourced.json()
        self.assertEqual(sourced_body["status"], "benchmarked")
        self.assertIs(sourced_body["ipd_used"], False)
        self.assertEqual(sourced_body["source_receipt"]["source_mode"], "curated_published_summary")
        self.assertEqual(sourced_body["source_receipt"]["source_citation"], citation)

        sourced_html = self._render_report_in_vm(sourced_body)
        self.assertIn(citation, sourced_html)
        self.assertIn("curated_published_summary", sourced_html)
        self.assertIn(ECOLOGICAL_DISCLAIMER, sourced_html)
        self.assertIn('data-benchmark-card="duplicate"', sourced_html)

    def test_negative_2_protocol_mismatch_and_upstream_gate_blocked_fail_closed(self):
        # 2A: Exploratory TTE run with confirm_protocol_mismatch=True (cardiorenal_sglt2i vs CAROLINA NCT01243424)
        _up_mis, _pf_mis, finished_mis = self._start_sample_run(
            "cardiorenal_sglt2i",
            "NCT01243424",
            confirm_mismatch=True,
        )
        self.assertEqual(finished_mis["state"], "completed")

        mis_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": finished_mis["run_id"],
                "nct_id": "NCT01243424",
                "confirm_protocol_mismatch": True,
                "confirm_arm_mismatch": True,
            },
        )
        self.assertEqual(mis_resp.status_code, 200, mis_resp.text[:500])
        mis_body = mis_resp.json()
        self.assertEqual(mis_body["gate_code"], "BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH")
        self.assertIsNone(mis_body["effect_comparison"])
        self.assertFalse(mis_body["consistency_conclusion_allowed"])

        mis_html = self._render_report_in_vm(mis_body)
        self.assertIn("BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH", mis_html)
        self.assertNotIn("bm-badge-ok", mis_html)
        self.assertNotIn('data-benchmark-card="duplicate"', mis_html)

        # 2B: Real upstream diagnostic gate blocked run (min_ess_ratio=0.999 -> gate_status="blocked")
        _up_blk, pf_blk, finished_blk = self._start_sample_run(
            "t2dm_cv_carolina",
            "NCT01243424",
            min_ess_ratio=0.999,
        )
        self.assertFalse(pf_blk["gate_passed"])
        self.assertEqual(finished_blk["state"], "blocked")
        self.assertEqual(finished_blk["gate_status"], "blocked")
        blk_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": finished_blk["run_id"], "nct_id": "NCT01243424"},
        )
        self.assertEqual(blk_resp.status_code, 200, blk_resp.text[:500])
        blk_body = blk_resp.json()
        self.assertEqual(blk_body["gate_code"], "BENCHMARK_BLOCKED_UPSTREAM_DIAGNOSTIC_FAILED")
        blk_html = self._render_report_in_vm(blk_body)
        self.assertIn("BENCHMARK_BLOCKED_UPSTREAM_DIAGNOSTIC_FAILED", blk_html)
        self.assertNotIn("bm-badge-ok", blk_html)

        # 2C: Scale mismatch fail-closed rendering
        scale_html = self._render_report_in_vm(
            {
                "status": "scale_mismatch",
                "gate_code": "BENCHMARK_SCALE_MISMATCH",
                "benchmarkable": False,
                "effect_comparison": None,
                "consistency_conclusion_allowed": False,
                "ipd_used": False,
                "message_zh": "RWD 与公开 RCT 的效应尺度不一致，且 TTE 结果中没有可配对的同一尺度，已失败关闭。",
            }
        )
        self.assertIn("BENCHMARK_SCALE_MISMATCH", scale_html)
        self.assertNotIn("bm-badge-ok", scale_html)

    def test_negative_3_race_invalidation_drops_stale_benchmark_responses_across_rerun_step_and_mode_switches(self):
        race_vm = r"""
const fs = require('fs'), vm = require('vm');
const jsSource = fs.readFileSync(process.argv[1], 'utf8');
const queue = [];
const dom = {
  'step5-benchmark-drawer': { classList: { hidden: true, add() { this.hidden = true; }, remove() { this.hidden = false; }, toggle(c, f) { this.hidden = Boolean(f); } } },
  'bm-nct-display': { textContent: '', innerHTML: '' },
  'bm-nco-col': { value: '', innerHTML: '', disabled: false },
  'bm-nco-hint': { textContent: '' },
  'bm-nco-time-col': { value: 'nco_day' },
  'bm-nco-short-start': { value: '1' },
  'bm-nco-short-end': { value: '14' },
  'bm-nco-long-start': { value: '15' },
  'bm-nco-long-end': { value: '90' },
  'bm-nco-long-enabled': { checked: true },
  'bm-use-curated': { checked: false },
  'bm-curated-details': { open: false },
  'bm-results-host': { innerHTML: 'INITIAL' },
  'btn-run-wizard-benchmark': { disabled: false, textContent: '运行目标 RCT 对标与阴性对照体检' }
};
const context = {
  BOOT: { benchmarking_enabled: true, wizard_ccw_enabled: true },
  STATE: {
    mode: 'user_cohort',
    simDesignMode: 'static',
    currentRunId: 'run-old',
    selectedRct: { nct_id: 'NCT01243424' },
    lastRun: { run_id: 'run-old', kind: 'user_cohort_tte', gate_status: 'passed', target_rct: { nct_id: 'NCT01243424' } },
    profile: { id_column_guess: 'id', columns: [{ name: 'nco_col', inferred_role: 'binary_covariate', dtype_kind: 'numeric', n_unique: 2 }] }
  },
  document: {
    getElementById: id => dom[id] || null
  },
  isCcwActive: function() { return context.STATE.mode === 'simulated_cohort' && context.STATE.simDesignMode === 'grace_period_ccw'; },
  escHtml: s => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'),
  safeRecordHref: u => String(u ?? '#'),
  invalidateCalls: 0,
  invalidateDownstream: function() { context.invalidateCalls += 1; },
  fetch: function(url, opts) {
    return new Promise(resolve => {
      queue.push({
        url,
        body: JSON.parse(opts.body),
        resolve: res => resolve({ ok: res.ok !== false, status: res.status || 200, json: async () => res.payload })
      });
    });
  }
};
vm.createContext(context);
vm.runInContext(jsSource, context);

function makeBenchmarkedPayload(tag, biasAlert) {
  return {
    status: 'benchmarked',
    benchmarkable: true,
    ipd_used: false,
    consistency_conclusion_allowed: !biasAlert,
    overall_validity_flag: biasAlert ? 'high_residual_bias_risk' : 'numerical_proximity_only',
    source_receipt: {
      nct_id: 'NCT01243424',
      source_mode: 'clinicaltrials_results_section',
      source_url: 'https://clinicaltrials.gov/api/v2/studies/NCT01243424',
      source_citation: tag,
      payload_sha256: 'a'.repeat(64),
      ipd_used: false
    },
    baseline_comparability: { rows: [], interpretation_zh: '' },
    effect_comparison: {
      effect_scale: 'hr',
      rwd: { point_estimate: 0.95, ci_lower: 0.80, ci_upper: 1.12 },
      rct: { point_estimate: 0.98, ci_lower: 0.84, ci_upper: 1.14 },
      standardized_difference_z: -0.25,
      p_difference: 0.80,
      standardized_difference_within_196: true,
      prediction_interval_95: [0.75, 1.25],
      estimate_within_95_pi: true,
      regulatory_direction_agreement: { agree: true, rwd_direction: 'nonsignificant', rct_direction: 'nonsignificant' }
    },
    negative_control: biasAlert ? {
      status: 'evaluated',
      residual_confounding_alert: true,
      alert_code: 'NEGATIVE_CONTROL_BIAS_DETECTED',
      primary_estimand: 'rr',
      estimate: 1.85,
      ci_lower: 1.35,
      ci_upper: 2.52,
      p_nco: 0.0001,
      message_zh: '残余混杂告警'
    } : null,
    interpretive_guardrail: { summary_zh: '非因果声明' }
  };
}

(async () => {
  context.mountWizardBenchmarkDrawer(context.STATE.lastRun);
  const reqOld = context.runWizardBenchmark();
  // User navigates back / changes config / starts new run before reqOld returns
  context.invalidateDownstream(3);
  if (dom['bm-results-host'].innerHTML !== '') {
    throw new Error('invalidateDownstream did not immediately clear benchmark DOM');
  }
  context.STATE.currentRunId = 'run-new';
  context.STATE.lastRun = { run_id: 'run-new', kind: 'user_cohort_tte', gate_status: 'passed', target_rct: { nct_id: 'NCT01243424' } };
  context.mountWizardBenchmarkDrawer(context.STATE.lastRun);
  dom['bm-results-host'].innerHTML = 'FRESH_NEW_RUN_PLACEHOLDER';

  // Late arrival from run-old MUST be discarded
  queue[0].resolve({ ok: true, payload: makeBenchmarkedPayload('STALE_OLD_RUN_MARKER', false) });
  await reqOld;
  if (dom['bm-results-host'].innerHTML !== 'FRESH_NEW_RUN_PLACEHOLDER') {
    throw new Error('stale run-old response polluted new run DOM: ' + dom['bm-results-host'].innerHTML);
  }
  if (context.STATE.benchmarkReport) {
    throw new Error('stale run-old response polluted STATE.benchmarkReport');
  }

  // Same run: slow clean request #1 vs fast NCO-alert request #2
  const slowClean = context.runWizardBenchmark();
  dom['bm-nco-col'].value = 'nco_col';
  const fastAlert = context.runWizardBenchmark();
  queue[2].resolve({ ok: true, payload: makeBenchmarkedPayload('FAST_ALERT_MARKER', true) });
  await fastAlert;
  if (!dom['bm-results-host'].innerHTML.includes('FAST_ALERT_MARKER') || !dom['bm-results-host'].innerHTML.includes('data-nco-bias-alert="1"')) {
    throw new Error('fast alert response did not render');
  }
  queue[1].resolve({ ok: true, payload: makeBenchmarkedPayload('SLOW_CLEAN_MARKER', false) });
  await slowClean;
  if (dom['bm-results-host'].innerHTML.includes('SLOW_CLEAN_MARKER') || !dom['bm-results-host'].innerHTML.includes('data-nco-bias-alert="1"')) {
    throw new Error('late clean response overwrote NCO red alert');
  }

  // Switching mode to synthetic grace_period_ccw clears and hides drawer and drops inflight response
  const beforeCcwSwitch = context.runWizardBenchmark();
  context.STATE.mode = 'simulated_cohort';
  context.STATE.simDesignMode = 'grace_period_ccw';
  context.invalidateDownstream(4);
  queue[3].resolve({ ok: true, payload: makeBenchmarkedPayload('AFTER_CCW_SWITCH_MARKER', false) });
  await beforeCcwSwitch;
  if (dom['bm-results-host'].innerHTML !== '' || !dom['step5-benchmark-drawer'].classList.hidden) {
    throw new Error('benchmark drawer leaked into synthetic grace_period_ccw mode');
  }
  process.stdout.write(JSON.stringify({ ok: true }));
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
        result = self._run_node_vm(race_vm)
        self.assertTrue(result["ok"])

        # Real home-page inline script VM test: goStep(4) during inflight benchmark aborts, increments seq, and drops response
        home_html = self.client.get("/", headers=self.auth).text
        scripts = re.findall(r"<script>([\s\S]*?)</script>", home_html)
        self.assertEqual(len(scripts), 1)
        boot_match = re.search(r'<script id="wb-boot-data" type="application/json">([\s\S]*?)</script>', home_html)
        self.assertIsNotNone(boot_match)

        gostep_vm = r"""
const vm = require('vm'), fs = require('fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const queue = [];
const elements = {};
function makeClassList(initialHidden = false) {
  const set = new Set(initialHidden ? ['hidden'] : []);
  return {
    add: (...names) => names.forEach(n => set.add(n)),
    remove: (...names) => names.forEach(n => set.delete(n)),
    toggle: (name, force) => {
      const shouldAdd = force !== undefined ? Boolean(force) : !set.has(name);
      if (shouldAdd) set.add(name); else set.delete(name);
    },
    contains: name => set.has(name)
  };
}
function getEl(id) {
  if (!elements[id]) {
    if (id === 'wb-boot-data') {
      elements[id] = { textContent: input.bootJson };
    } else {
      elements[id] = {
        id,
        value: id === 'timeline-landmark' ? '0' : (id === 'timeline-horizon' ? '365' : ''),
        checked: false,
        open: false,
        disabled: false,
        innerHTML: '',
        textContent: '',
        className: '',
        classList: makeClassList(id.startsWith('panel-step-') && id !== 'panel-step-1'),
        setAttribute() {},
        addEventListener() {}
      };
    }
  }
  return elements[id];
}
const context = {
  AbortController,
  setTimeout,
  clearTimeout,
  console,
  window: null,
  document: {
    getElementById: getEl,
    querySelector: () => null,
    querySelectorAll: () => [],
    createElement: () => getEl('dyn-' + Math.random())
  },
  fetch: (url, opts) => new Promise(resolve => {
    queue.push({
      url,
      opts,
      signal: opts && opts.signal,
      resolve: res => resolve({ ok: res.ok !== false, status: res.status || 200, json: async () => res.payload })
    });
  })
};
context.window = context;
context.window.scrollTo = () => {};
vm.createContext(context);
vm.runInContext(input.pageScript, context);

(async () => {
  const runObj = {
    run_id: 'run-step5-live',
    kind: 'user_cohort_tte',
    gate_status: 'passed',
    target_rct: { nct_id: 'NCT01243424' }
  };
  vm.runInContext(`
    STATE.preflight = { gate_passed: true, gate_status: 'passed' };
    STATE.currentRunId = 'run-step5-live';
    STATE.lastRun = ${JSON.stringify(runObj)};
  `, context);
  context.goStep(5);
  context.mountWizardBenchmarkDrawer(vm.runInContext('STATE.lastRun', context));

  const seqBeforeReq = context.benchmarkReqSeq;
  const inflight = context.runWizardBenchmark();
  const seqDuringReq = context.benchmarkReqSeq;
  if (seqDuringReq !== seqBeforeReq + 1) throw new Error('runWizardBenchmark did not increment benchmarkReqSeq');
  if (queue.length !== 1) throw new Error('expected 1 inflight fetch');
  const firstCall = queue[0];
  if (!firstCall.signal || firstCall.signal.aborted) throw new Error('expected active AbortSignal before goStep(4)');

  // Navigate back to Step 4 WITHOUT modifying config / calling invalidateDownstream
  context.goStep(4);
  if (context.benchmarkReqSeq <= seqDuringReq) {
    throw new Error('goStep(4) did not increment benchmarkReqSeq');
  }
  if (!firstCall.signal.aborted) {
    throw new Error('goStep(4) did not abort inflight benchmark AbortController');
  }
  const stillCurrentAtStep4 = context.isBenchmarkRequestCurrent(
    vm.runInContext('STATE.lastRun', context),
    'run-step5-live',
    'user_cohort',
    'static',
    seqDuringReq
  );
  if (stillCurrentAtStep4 !== false) {
    throw new Error('isBenchmarkRequestCurrent remained true after goStep(4)');
  }

  // Even if user returns to Step 5 before old response arrives, old response MUST be dropped
  context.goStep(5);
  firstCall.resolve({
    ok: true,
    payload: {
      status: 'benchmarked',
      benchmarkable: true,
      ipd_used: false,
      consistency_conclusion_allowed: true,
      overall_validity_flag: 'numerical_proximity_only',
      source_receipt: { nct_id: 'NCT01243424', source_mode: 'clinicaltrials_results_section', source_citation: 'STALE_FROM_BEFORE_GOSTEP4', payload_sha256: 'b'.repeat(64), ipd_used: false },
      baseline_comparability: { rows: [] },
      effect_comparison: {
        effect_scale: 'hr',
        rwd: { point_estimate: 0.95, ci_lower: 0.80, ci_upper: 1.12 },
        rct: { point_estimate: 0.98, ci_lower: 0.84, ci_upper: 1.14 },
        standardized_difference_z: -0.25,
        p_difference: 0.80,
        standardized_difference_within_196: true,
        prediction_interval_95: [0.75, 1.25],
        estimate_within_95_pi: true,
        regulatory_direction_agreement: { agree: true, rwd_direction: 'nonsignificant', rct_direction: 'nonsignificant' }
      },
      negative_control: null,
      interpretive_guardrail: { summary_zh: 'guard' }
    }
  });
  await inflight;
  if (getEl('bm-results-host').innerHTML !== '') {
    throw new Error('stale response before goStep(4) wrote into bm-results-host: ' + getEl('bm-results-host').innerHTML);
  }
  if (vm.runInContext('STATE.benchmarkReport', context) !== null) {
    throw new Error('stale response before goStep(4) polluted STATE.benchmarkReport');
  }
  process.stdout.write(JSON.stringify({ ok: true }));
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
        gostep_res = self._run_node_vm(
            gostep_vm,
            {"bootJson": boot_match.group(1), "pageScript": scripts[0]},
        )
        self.assertTrue(gostep_res["ok"])

    def test_negative_4_feature_flag_off_ccw_isolation_xss_escaping_and_frozen_files(self):
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_BENCHMARKING": "0"}):
            home_off = self.client.get("/", headers=self.auth)
            self.assertEqual(home_off.status_code, 200)
            self.assertNotIn("step5-benchmark-drawer", home_off.text)
            self.assertNotIn("btn-run-wizard-benchmark", home_off.text)

            dual_off = self.client.get("/dual", headers=self.auth)
            self.assertEqual(dual_off.status_code, 200)
            self.assertNotIn("step5-benchmark-drawer", dual_off.text)

            boot_off = self.client.get("/api/workbench/bootstrap", headers=self.auth)
            self.assertEqual(boot_off.status_code, 200)
            self.assertFalse(boot_off.json()["benchmarking_enabled"])

            api_off = self.client.post(
                BENCHMARK_ENDPOINT,
                headers=self.auth,
                json={"synthetic_demo": "clean_null", "n": 200},
            )
            self.assertEqual(api_off.status_code, 503)
            self.assertEqual(api_off.json()["error_code"], "BENCHMARKING_FEATURE_DISABLED")

        # Malicious XSS payloads in column names, citation, covariate, error message, and javascript: source_url
        xss_img = '<img src=x onerror=alert(1)>'
        xss_script = '<script>alert(2)</script>'
        hostile_report = {
            "status": "benchmarked",
            "benchmarkable": True,
            "ipd_used": False,
            "consistency_conclusion_allowed": False,
            "overall_validity_flag": "high_residual_bias_risk",
            "source_receipt": {
                "nct_id": f"NCT01243424{xss_img}",
                "source_mode": "curated_published_summary",
                "source_url": "javascript:alert(1)",
                "source_citation": f"Hostile Citation {xss_img}",
                "official_title": f"Title {xss_script}",
                "primary_outcome_title": f"Outcome {xss_img}",
                "payload_sha256": "f" * 64,
                "ipd_used": False,
            },
            "baseline_comparability": {
                "rows": [
                    {
                        "covariate": f"age{xss_img}",
                        "kind": "continuous",
                        "rwd_mean": 65.0,
                        "rwd_sd": 9.0,
                        "rct_mean": 64.0,
                        "rct_sd": 9.5,
                        "smd_approx": 0.11,
                        "transportability_shift_flag": False,
                    }
                ],
                "interpretation_zh": f"Note {xss_img}",
            },
            "effect_comparison": {
                "effect_scale": "hr",
                "rwd": {"point_estimate": 0.92, "ci_lower": 0.78, "ci_upper": 1.09},
                "rct": {"point_estimate": 0.98, "ci_lower": 0.84, "ci_upper": 1.14},
                "standardized_difference_z": -0.51,
                "p_difference": 0.61,
                "standardized_difference_within_196": True,
                "prediction_interval_95": [0.76, 1.26],
                "estimate_within_95_pi": True,
                "regulatory_direction_agreement": {
                    "agree": True,
                    "rwd_direction": "nonsignificant",
                    "rct_direction": "nonsignificant",
                },
            },
            "negative_control": {
                "status": "evaluated",
                "residual_confounding_alert": True,
                "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "primary_estimand": "rr",
                "estimate": 1.72,
                "ci_lower": 1.25,
                "ci_upper": 2.38,
                "p_nco": 0.0008,
                "message_zh": f"Alert {xss_img}",
            },
            "interpretive_guardrail": {"summary_zh": f"Guard {xss_img}"},
        }
        escaped_html = self._render_report_in_vm(hostile_report, selected_nco=f'bad_col">{xss_img}')
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", escaped_html)
        self.assertIn("&lt;script&gt;alert(2)&lt;/script&gt;", escaped_html)
        self.assertNotIn("<img", escaped_html)
        self.assertNotIn("<script>", escaped_html)
        self.assertNotIn("javascript:alert", escaped_html)
        self.assertIn('href="#"', escaped_html)

        # Verify all 7 frozen files remain byte-for-byte identical
        for rel_path, expected_digest in FROZEN_SHA256.items():
            actual_digest = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
            self.assertEqual(actual_digest, expected_digest, f"Frozen file modified: {rel_path}")

    def test_synthetic_instance_hardlock_compatibility_with_carolina_nco_and_sidecar_inspection(self):
        from emulatrx_preview.isolation_guard import inspect_synthetic_run_dir

        with tempfile.TemporaryDirectory() as synth_tmp:
            sbase = Path(synth_tmp)
            (sbase / "web_secret").write_text("w" * 40, encoding="utf-8")
            (sbase / "mcp_secret").write_text("m" * 40, encoding="utf-8")
            sruns = sbase / "synth_runs"
            with mock.patch.dict(
                os.environ,
                {
                    "EMULATRX_RUNS_DIR": str(sruns),
                    "EMULATRX_WEB_PASSWORD_FILE": str(sbase / "web_secret"),
                    "EMULATRX_MCP_TOKEN_FILE": str(sbase / "mcp_secret"),
                    "EMULATRX_MCP_USER_TOKENS_FILE": "",
                    "EMULATRX_ALLOWED_HOSTS": "testserver",
                    "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
                    "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                    "EMULATRX_OFFLINE_RCT_CATALOG": "1",
                    "EMULATRX_ENABLE_BENCHMARKING": "1",
                },
            ):
                from emulatrx_preview import app as preview_app

                synth_service = importlib.reload(preview_app)
                with TestClient(synth_service.app) as sclient:
                    up = sclient.post(
                        "/api/sessions/upload",
                        headers=self.auth,
                        json={"sample_id": "t2dm_cv_carolina_hidden_u"},
                    )
                    self.assertEqual(up.status_code, 200, up.text)
                    sid = up.json()["session_id"]

                    sr = sclient.post(
                        "/api/rcts/search",
                        headers=self.auth,
                        json={"session_id": sid, "project_mode": "user_cohort", "query": "NCT01243424"},
                    )
                    self.assertEqual(sr.status_code, 200, sr.text)
                    rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")

                    mapping = dict(up.json()["default_mapping"])
                    mapping["bootstrap_iterations"] = 20
                    started = sclient.post(
                        "/api/v1/tte/run",
                        headers=self.auth,
                        json={"project_mode": "user_cohort", "session_id": sid, "mapping": mapping, "target_rct": rct},
                    )
                    self.assertEqual(started.status_code, 202, started.text)
                    rid = started.json()["run_id"]
                    deadline = time.time() + 35.0
                    finished = None
                    while time.time() < deadline:
                        st = sclient.get(f"/api/dual-runs/{rid}", headers=self.auth).json()
                        if st.get("state") not in ("queued", "running"):
                            finished = st
                            break
                        time.sleep(0.08)
                    self.assertIsNotNone(finished)
                    self.assertEqual(finished["state"], "completed")

                    bm = sclient.post(
                        BENCHMARK_ENDPOINT,
                        headers=self.auth,
                        json={
                            "run_id": rid,
                            "nct_id": "NCT01243424",
                            "negative_control_outcome_col": "nco_frailty_fall_fracture",
                            **_nco_window_fields("nco_frailty_time_days"),
                        },
                    )
                    self.assertEqual(bm.status_code, 200, bm.text[:500])
                    bm_data = bm.json()
                    self.assertTrue(bm_data["negative_control"]["residual_confounding_alert"])
                    self.assertGreaterEqual(len(bm_data["baseline_comparability"]["rows"]), 2)
                    self.assertIs(bm_data["ipd_used"], False)

                    ok, reason, _st = inspect_synthetic_run_dir(sruns / rid)
                    self.assertTrue(ok, reason)

    def test_blocking_2_3_and_nb_1_2_covariate_overlap_ipd_rows_and_session_mismatch(self):
        # 1. Blocking 3: Top-level and nested 'rows' and all IPD container keys fail closed with HTTP 400 IPD_NOT_ACCEPTED
        for bad_payload in (
            {"synthetic_demo": "clean_null", "n": 200, "rows": [{"subject_id": "real-patient-1"}]},
            {"synthetic_demo": "clean_null", "n": 200, "data_rows": [{"id": 1}]},
            {"synthetic_demo": "clean_null", "n": 200, "patient_rows": [{"id": 1}]},
            {"synthetic_demo": "clean_null", "n": 200, "individual_records": [{"id": 1}]},
            {
                "synthetic_demo": "clean_null",
                "n": 200,
                "curated_published_summary": {"nested": [{"rows": [{"subject_id": "PT-1"}]}]},
            },
        ):
            with self.subTest(bad_payload=list(bad_payload.keys())):
                ipd_resp = self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json=bad_payload)
                self.assertEqual(ipd_resp.status_code, 400, ipd_resp.text)
                self.assertEqual(ipd_resp.json()["code"], "IPD_NOT_ACCEPTED")

        # Deeply nested payload (>32 levels) fails closed with HTTP 400
        deep: dict = {"leaf": 1}
        for _ in range(36):
            deep = {"child": deep}
        deep_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"synthetic_demo": "clean_null", "n": 200, "meta": deep},
        )
        self.assertEqual(deep_resp.status_code, 400, deep_resp.text)

        # 2. Blocking 2 + NB-2: Backend rejects PS model covariates & core role columns; frontend filters non-binary & PS cols
        up_carolina, _pf_carolina, finished_carolina = self._start_sample_run("t2dm_cv_carolina", "NCT01243424")
        for overlap_col in ("female", "prior_ascvd", "age_years", "cov_female", "initiated_drug", "mace_outcome", "deid_patient_id"):
            with self.subTest(overlap_col=overlap_col):
                ov_resp = self.client.post(
                    BENCHMARK_ENDPOINT,
                    headers=self.auth,
                    json={
                        "run_id": finished_carolina["run_id"],
                        "nct_id": "NCT01243424",
                        "negative_control_outcome_col": overlap_col,
                    },
                )
                self.assertIn(ov_resp.status_code, (400, 422), ov_resp.text)
                self.assertEqual(ov_resp.json()["code"], "NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE")

        # Verify frontend dropdown marks non-nco_* binary columns with explicit methodological warning & excludes non-0/1
        synthetic_profile = {
            "id_column_guess": "subject_id",
            "columns": [
                {"name": "subject_id", "dtype_kind": "categorical", "inferred_role": "identifier", "n_unique": 500},
                {"name": "female", "dtype_kind": "numeric", "inferred_role": "binary_covariate", "n_unique": 2, "numeric_summary": {"min": 0, "max": 1}},
                {"name": "age_years", "dtype_kind": "numeric", "inferred_role": "continuous_covariate", "n_unique": 74, "numeric_summary": {"min": 40, "max": 86}},
                {"name": "ecog_1_2", "dtype_kind": "numeric", "inferred_role": "continuous_covariate", "n_unique": 2, "numeric_summary": {"min": 1, "max": 2}},
                {"name": "sex_str", "dtype_kind": "categorical", "inferred_role": "categorical_covariate", "n_unique": 2, "top_categories": [{"value": "F", "count": 10}, {"value": "M", "count": 10}]},
                {"name": "unadjusted_bin_flag", "dtype_kind": "numeric", "inferred_role": "binary_covariate", "n_unique": 2, "numeric_summary": {"min": 0, "max": 1}},
                {"name": "nco_prespecified_burn", "dtype_kind": "numeric", "inferred_role": "binary_covariate", "n_unique": 2, "numeric_summary": {"min": 0, "max": 1}},
            ],
        }
        filter_vm = r"""
const fs = require('fs'), vm = require('vm');
const jsSource = fs.readFileSync(process.argv[1], 'utf8');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const dom = {
  'step5-benchmark-drawer': { classList: { add() {}, remove() {} } },
  'bm-nct-display': { innerHTML: '' },
  'bm-nco-col': { innerHTML: '', value: '' },
  'bm-nco-hint': { textContent: '' },
  'bm-use-curated': { checked: false },
  'bm-curated-details': { open: false },
  'bm-results-host': { innerHTML: '' },
  'bm-form-error': { textContent: '', classList: { add() {}, remove() {} } },
  'btn-run-wizard-benchmark': { disabled: false, textContent: '' }
};
const context = {
  BOOT: { benchmarking_enabled: true },
  STATE: {
    mode: 'user_cohort',
    simDesignMode: 'static',
    profile: input.profile,
    lastRun: {
      run_id: 'r1',
      kind: 'user_cohort_tte',
      target_rct: { nct_id: 'NCT01243424' },
      ingest_manifest: { column_mapping: { id_column: 'subject_id', treatment_column: 'trt', time_column: 't', outcome_column: 'y', selected_raw_covariates: ['female'] } }
    }
  },
  document: { getElementById: id => dom[id] || null },
  isCcwActive: () => false,
  escHtml: s => String(s ?? ''),
  safeRecordHref: u => String(u ?? '#'),
  invalidateDownstream: () => {}
};
vm.createContext(context);
vm.runInContext(jsSource, context);
context.mountWizardBenchmarkDrawer(context.STATE.lastRun);
const cols = context.getBenchmarkCandidateNcoColumns(context.STATE.lastRun).map(c => c.name);
process.stdout.write(JSON.stringify({ cols, selectHtml: dom['bm-nco-col'].innerHTML, hint: dom['bm-nco-hint'].textContent }));
"""
        f_out = self._run_node_vm(filter_vm, {"profile": synthetic_profile})
        self.assertEqual(f_out["cols"], ["nco_prespecified_burn", "unadjusted_bin_flag"])
        self.assertIn("禁止拿普通基线特征事后充当阴性对照", f_out["hint"] + f_out["selectHtml"])

        # 3. Non-blocking 1: Same-tenant mismatched session_id fails closed with RUN_SESSION_MISMATCH; cross-tenant stays 404
        up_onc = self.client.post("/api/sessions/upload", headers=self.auth, json={"sample_id": "oncology_io_nsclc"})
        self.assertEqual(up_onc.status_code, 200, up_onc.text)
        sid_onc = up_onc.json()["session_id"]

        # Matching session_id succeeds
        match_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": finished_carolina["run_id"],
                "session_id": up_carolina["session_id"],
                "nct_id": "NCT01243424",
            },
        )
        self.assertEqual(match_resp.status_code, 200, match_resp.text)

        # Mismatched same-tenant session_id fails closed with RUN_SESSION_MISMATCH
        mismatch_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": finished_carolina["run_id"],
                "session_id": sid_onc,
                "nct_id": "NCT01243424",
            },
        )
        self.assertIn(mismatch_resp.status_code, (400, 422), mismatch_resp.text)
        self.assertEqual(mismatch_resp.json()["code"], "RUN_SESSION_MISMATCH")

        # Simulated cohort run (no persisted session_id) called with a non-empty session_id also fails closed with RUN_SESSION_MISMATCH
        sim_start = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={
                "project_mode": "simulated_cohort",
                "idea_text": "2型糖尿病高心血管风险人群比较利格列汀（Linagliptin）与格列美脲（Glimepiride）对MACE心血管事件的影响",
                "sim_config": {"cases": 400, "bootstrap_iterations": 20, "seed": 42},
            },
        )
        self.assertEqual(sim_start.status_code, 202, sim_start.text)
        sim_finished = self._wait_dual_run(sim_start.json()["run_id"])
        self.assertFalse(str(sim_finished.get("session_id") or "").strip())
        sim_sess_mismatch = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": sim_finished["run_id"],
                "session_id": sid_onc,
                "nct_id": "NCT01243424",
            },
        )
        self.assertIn(sim_sess_mismatch.status_code, (400, 422), sim_sess_mismatch.text)
        self.assertEqual(sim_sess_mismatch.json()["code"], "RUN_SESSION_MISMATCH")

        # Cross-tenant isolation: zhangsan's session/run stays 404 for lisi (zero existence disclosure)
        z_up = self.client.post("/api/sessions/upload", headers=self.zhang_auth, json={"sample_id": "t2dm_cv_carolina"})
        self.assertEqual(z_up.status_code, 200, z_up.text)
        z_sid = z_up.json()["session_id"]
        l_up = self.client.post("/api/sessions/upload", headers=self.li_auth, json={"sample_id": "t2dm_cv_carolina"})
        self.assertEqual(l_up.status_code, 200, l_up.text)
        l_sid = l_up.json()["session_id"]
        l_sr = self.client.post(
            "/api/rcts/search",
            headers=self.li_auth,
            json={"session_id": l_sid, "project_mode": "user_cohort", "query": "NCT01243424"},
        )
        l_rct = next(c for c in l_sr.json()["candidates"] if c["nct_id"] == "NCT01243424")
        l_map = dict(l_up.json()["default_mapping"])
        l_map["bootstrap_iterations"] = 20
        l_start = self.client.post(
            "/api/v1/tte/run",
            headers=self.li_auth,
            json={"project_mode": "user_cohort", "session_id": l_sid, "mapping": l_map, "target_rct": l_rct},
        )
        self.assertEqual(l_start.status_code, 202, l_start.text)
        l_rid = l_start.json()["run_id"]
        deadline = time.time() + 35.0
        while time.time() < deadline:
            st = self.client.get(f"/api/dual-runs/{l_rid}", headers=self.li_auth).json()
            if st.get("state") not in ("queued", "running"):
                break
            time.sleep(0.08)

        # lisi probing zhangsan's session_id alongside lisi's own run_id MUST get 404 SESSION_NOT_FOUND
        cross_sess_probe = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.li_auth,
            json={"run_id": l_rid, "session_id": z_sid, "nct_id": "NCT01243424"},
        )
        self.assertEqual(cross_sess_probe.status_code, 404, cross_sess_probe.text)
        # zhangsan probing lisi's run_id MUST get 404 RUN_NOT_FOUND
        cross_run_probe = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.zhang_auth,
            json={"run_id": l_rid, "session_id": z_sid, "nct_id": "NCT01243424"},
        )
        self.assertEqual(cross_run_probe.status_code, 404, cross_run_probe.text)

    def test_round2_blocking_run_id_locks_persisted_treatment_and_rejects_role_overrides(self):
        from emulatrx_tte.sample_cohorts import generate_sample_cohort_csv_bytes

        _up_u, pf_u, finished_u = self._start_sample_run("t2dm_cv_carolina_hidden_u", "NCT01243424")
        self.assertTrue(pf_u["gate_passed"])
        self.assertEqual(finished_u["state"], "completed")
        run_id = finished_u["run_id"]

        # 1. Baseline without override: triggers NEGATIVE_CONTROL_BIAS_DETECTED, greys all 3 consistency badges,
        # AND atomically refreshes PR #43 clinician_executive_dossier.html + Scope-A manifest hash!
        man_before_resp = self.client.get(f"/api/runs/{run_id}/manifest", headers=self.auth)
        self.assertEqual(man_before_resp.status_code, 200, man_before_resp.text)
        man_before = man_before_resp.json()
        by_name_before = {item["name"]: item for item in man_before["artifacts"]}
        self.assertIn("clinician_executive_dossier.html", by_name_before)

        base_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": run_id,
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_frailty_fall_fracture",
                **_nco_window_fields("nco_frailty_time_days"),
            },
        )
        self.assertEqual(base_resp.status_code, 200, base_resp.text)
        base_report = base_resp.json()
        self.assertTrue(base_report["negative_control"]["residual_confounding_alert"])
        self.assertEqual(base_report["negative_control"]["alert_code"], "NEGATIVE_CONTROL_BIAS_DETECTED")
        self.assertFalse(base_report["consistency_conclusion_allowed"])

        man_after_resp = self.client.get(f"/api/runs/{run_id}/manifest", headers=self.auth)
        self.assertEqual(man_after_resp.status_code, 200, man_after_resp.text)
        man_after = man_after_resp.json()
        by_name_after = {item["name"]: item for item in man_after["artifacts"]}
        self.assertIn("benchmark_result.json", by_name_after)
        self.assertIn("clinician_executive_dossier.html", by_name_after)
        self.assertNotEqual(man_before["manifest_sha256"], man_after["manifest_sha256"])
        self.assertNotEqual(
            by_name_before["clinician_executive_dossier.html"]["sha256"],
            by_name_after["clinician_executive_dossier.html"]["sha256"],
        )
        dossier_resp = self.client.get(f"/api/v1/tte/runs/{run_id}/executive-dossier", headers=self.auth)
        self.assertEqual(dossier_resp.status_code, 200, dossier_resp.text[:300])
        self.assertIn("NEGATIVE_CONTROL_BIAS_DETECTED", dossier_resp.text)

        # 2. Exact Round-2 audit probe: injecting treatment_col='female' (or any role/weight/cohort override)
        # alongside run_id MUST fail closed with HTTP 400 RUN_ROLE_OVERRIDE_PROHIBITED and zero green badges
        curated_same_scale = {
            "effect_scale": "hr",
            "point_estimate": 0.98,
            "ci_lower": 0.84,
            "ci_upper": 1.14,
            "n_treatment": 3023,
            "n_control": 3010,
            "primary_outcome_label": "3P-MACE",
            "source_citation": "Rosenstock J, et al. JAMA. 2019;322(12):1155-1166. doi:10.1001/jama.2019.13772",
        }
        for bad_override in (
            {"treatment_col": "female"},
            {"treatment_col": "treatment_idx"},
            {"treatment_column": "female"},
            {"weight_col": "female"},
            {"weight_column": "analysis_weight"},
            {"weights": [1.0, 1.0]},
            {"outcome_col": "female"},
            {"outcome_column": "mace_outcome"},
            {"time_col": "followup_months"},
            {"time_column": "followup_months"},
            {"id_col": "deid_patient_id"},
            {"id_column": "deid_patient_id"},
            {"weighted_cohort": "diagnostics/weighted_cohort.csv"},
            {"horizon_time": 365.0},
            {"unexpected_role_override": "female"},
        ):
            with self.subTest(bad_override=bad_override):
                spoof_resp = self.client.post(
                    BENCHMARK_ENDPOINT,
                    headers=self.auth,
                    json={
                        "run_id": run_id,
                        "nct_id": "NCT01243424",
                        "negative_control_outcome_col": "nco_frailty_fall_fracture",
                        "curated_published_summary": curated_same_scale,
                        **bad_override,
                    },
                )
                self.assertEqual(spoof_resp.status_code, 400, spoof_resp.text)
                spoof_body = spoof_resp.json()
                self.assertEqual(spoof_body["code"], "RUN_ROLE_OVERRIDE_PROHIBITED")
                self.assertEqual(spoof_body["error_code"], "RUN_ROLE_OVERRIDE_PROHIBITED")
                spoof_html = self._render_report_in_vm(
                    spoof_body,
                    http_ok=False,
                    selected_nco="nco_frailty_fall_fracture",
                )
                self.assertIn("RUN_ROLE_OVERRIDE_PROHIBITED", spoof_html)
                self.assertNotIn("bm-badge-ok", spoof_html)

        # 3. Passing PS covariate as negative_control_time_col also fails closed
        bad_time_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": run_id,
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_frailty_fall_fracture",
                **_nco_window_fields("nco_frailty_time_days"),
                "negative_control_time_col": "age_years",
            },
        )
        self.assertEqual(bad_time_resp.status_code, 400, bad_time_resp.text)
        self.assertEqual(bad_time_resp.json()["code"], "NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE")

        # 4. Defense-in-depth: even if a raw uploaded CSV contains an unmapped binary column literally named 'treatment'
        # (copying balanced 'female') while mapped treatment_column is 'initiated_drug', the persisted run's locked
        # treatment arm MUST win and still trigger NEGATIVE_CONTROL_BIAS_DETECTED!
        import pandas as pd

        _fname, raw_hidden_csv = generate_sample_cohort_csv_bytes("t2dm_cv_carolina_hidden_u")
        shadow_df = pd.read_csv(io.BytesIO(raw_hidden_csv))
        shadow_df["treatment"] = shadow_df["female"].astype(int)
        shadow_bytes = shadow_df.to_csv(index=False, lineterminator="\n").encode("utf-8")

        up_shadow = self.client.post(
            "/api/sessions/upload",
            headers=self.auth,
            files={"file": ("shadow_treatment_col.csv", io.BytesIO(shadow_bytes), "text/csv")},
            data={"user_note": ""},
        )
        self.assertEqual(up_shadow.status_code, 200, up_shadow.text)
        sid_shadow = up_shadow.json()["session_id"]
        sr_shadow = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={"session_id": sid_shadow, "project_mode": "user_cohort", "query": "NCT01243424"},
        )
        carolina_rct = next(c for c in sr_shadow.json()["candidates"] if c["nct_id"] == "NCT01243424")
        shadow_map = dict(up_shadow.json()["default_mapping"])
        shadow_map["treatment_column"] = "initiated_drug"
        shadow_map["covariate_columns"] = ["age_years", "female", "egfr_ml_min", "hba1c_pct", "prior_ascvd"]
        shadow_map["bootstrap_iterations"] = 20
        run_shadow = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={"project_mode": "user_cohort", "session_id": sid_shadow, "mapping": shadow_map, "target_rct": carolina_rct},
        )
        self.assertEqual(run_shadow.status_code, 202, run_shadow.text)
        fin_shadow = self._wait_dual_run(run_shadow.json()["run_id"])
        self.assertEqual(fin_shadow["state"], "completed")

        bm_shadow = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": fin_shadow["run_id"],
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_frailty_fall_fracture",
                **_nco_window_fields("nco_frailty_time_days"),
            },
        )
        self.assertEqual(bm_shadow.status_code, 200, bm_shadow.text)
        bm_shadow_body = bm_shadow.json()
        self.assertTrue(bm_shadow_body["negative_control"]["residual_confounding_alert"])
        self.assertEqual(bm_shadow_body["negative_control"]["alert_code"], "NEGATIVE_CONTROL_BIAS_DETECTED")
        self.assertFalse(bm_shadow_body["consistency_conclusion_allowed"])

    def test_syn_p01_06_no_nco_followup_cannot_whitewash_prior_red_alert_full_or_window(self):
        # Part A: Full-period red NCO alert on a locked run cannot be whitewashed by
        # a subsequent REST or MCP benchmark request omitting NCO parameters (nor via a mismatched NCT bounce).
        _upload, _preflight, finished = self._start_sample_run(
            "t2dm_cv_carolina_hidden_u", "NCT01243424"
        )
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]

        red_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": rid,
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_frailty_fall_fracture",
                **_nco_window_fields("nco_frailty_time_days"),
            },
        )
        self.assertEqual(red_resp.status_code, 200, red_resp.text[:600])
        red_report = red_resp.json()
        self.assertTrue(red_report["negative_control"]["residual_confounding_alert"])
        self.assertEqual(red_report["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(red_report["consistency_conclusion_allowed"])

        # Follow-up REST request WITHOUT any NCO parameters must stay fail-closed and preserve the red alert.
        followup_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": rid, "nct_id": "NCT01243424"},
        )
        self.assertEqual(followup_resp.status_code, 200, followup_resp.text[:600])
        followup = followup_resp.json()
        self.assertEqual(followup["status"], "benchmarked")
        self.assertTrue(followup["prior_negative_control_alert_preserved"])
        self.assertTrue(followup["negative_control"]["residual_confounding_alert"])
        self.assertEqual(followup["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(followup["consistency_conclusion_allowed"])
        self.assertEqual(
            followup["negative_control_time_receipt"]["run_sha256"],
            red_report["negative_control_time_receipt"]["run_sha256"],
        )

        # Persisted benchmark_result.json, executive dossier, and rendered UI must all remain red/locked.
        persisted = json.loads((self.service.runner._path(rid) / "benchmark_result.json").read_text(encoding="utf-8"))
        self.assertTrue(persisted["prior_negative_control_alert_preserved"])
        self.assertEqual(persisted["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(persisted["consistency_conclusion_allowed"])
        html = self._render_report_in_vm(followup)
        self.assertIn('data-nco-bias-alert="1"', html)
        self.assertNotIn("bm-badge-ok", html)
        dossier = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
        self.assertEqual(dossier.status_code, 200)
        self.assertNotIn('class="badge badge-proximity"', dossier.text)
        self.assertIn("NEGATIVE_CONTROL_BIAS_DETECTED", dossier.text)

        # Even bouncing through a mismatched NCT (blocked) and back to a non-NCO request cannot launder the red alert.
        mismatch = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": rid, "nct_id": "NCT02578680"},
        )
        self.assertEqual(mismatch.status_code, 200, mismatch.text[:600])
        self.assertEqual(mismatch.json()["status"], "blocked_protocol_mismatch")
        after_bounce = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": rid, "nct_id": "NCT01243424"},
        )
        self.assertEqual(after_bounce.status_code, 200, after_bounce.text[:600])
        after_bounce_body = after_bounce.json()
        self.assertTrue(after_bounce_body["prior_negative_control_alert_preserved"])
        self.assertEqual(after_bounce_body["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(after_bounce_body["consistency_conclusion_allowed"])

        # Part B: Window-only red alert (full-period NCO is green, short window is red) must neither
        # overwrite full-period status nor be whitewashed by a follow-up non-NCO request.
        import pandas as pd
        from emulatrx_tte.sample_cohorts import generate_sample_cohort_csv_bytes

        _fname, raw_csv = generate_sample_cohort_csv_bytes("t2dm_cv_carolina")
        df = pd.read_csv(io.BytesIO(raw_csv))
        # Equal full-period NCO rates across arms (green), but timing strongly differs by arm (red short/long windows).
        df["nco_window_only"] = 0
        df["nco_window_time_days"] = 90
        for arm_val, early_count in (("Linagliptin", 40), ("Glimepiride", 10)):
            arm_idx = df.index[df["initiated_drug"] == arm_val].tolist()
            event_idx = arm_idx[:50]
            df.loc[event_idx, "nco_window_only"] = 1
            df.loc[event_idx[:early_count], "nco_window_time_days"] = 10
            df.loc[event_idx[early_count:], "nco_window_time_days"] = 45
        csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")

        up_win = self.client.post(
            "/api/sessions/upload",
            headers=self.auth,
            files={"file": ("syn_window_only_red.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"user_note": ""},
        )
        self.assertEqual(up_win.status_code, 200, up_win.text)
        sid_win = up_win.json()["session_id"]
        sr_win = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={"session_id": sid_win, "project_mode": "user_cohort", "query": "NCT01243424"},
        )
        carolina_rct = next(c for c in sr_win.json()["candidates"] if c["nct_id"] == "NCT01243424")
        win_map = dict(up_win.json()["default_mapping"])
        win_map["treatment_column"] = "initiated_drug"
        win_map["covariate_columns"] = ["age_years", "female", "egfr_ml_min", "hba1c_pct", "prior_ascvd"]
        win_map["bootstrap_iterations"] = 20
        run_win = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={"project_mode": "user_cohort", "session_id": sid_win, "mapping": win_map, "target_rct": carolina_rct},
        )
        self.assertEqual(run_win.status_code, 202, run_win.text)
        fin_win = self._wait_dual_run(run_win.json()["run_id"])
        self.assertEqual(fin_win["state"], "completed")
        win_rid = fin_win["run_id"]

        win_red_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": win_rid,
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_window_only",
                **_nco_window_fields("nco_window_time_days"),
            },
        )
        self.assertEqual(win_red_resp.status_code, 200, win_red_resp.text[:600])
        win_red = win_red_resp.json()
        self.assertFalse(win_red["negative_control"]["residual_confounding_alert"])
        self.assertFalse(win_red["negative_control_full_period"]["residual_confounding_alert"])
        self.assertIs(win_red["primary_nco_overwritten_by_window"], False)
        self.assertTrue(win_red["window_level_residual_confounding_alert"])
        self.assertTrue(win_red["negative_control_window_alerts"])
        self.assertEqual(win_red["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(win_red["consistency_conclusion_allowed"])

        # Follow-up non-NCO request on the window-only-red run must preserve the window red alert!
        win_followup_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": win_rid, "nct_id": "NCT01243424"},
        )
        self.assertEqual(win_followup_resp.status_code, 200, win_followup_resp.text[:600])
        win_followup = win_followup_resp.json()
        self.assertTrue(win_followup["prior_negative_control_alert_preserved"])
        self.assertTrue(win_followup["window_level_residual_confounding_alert"])
        self.assertTrue(win_followup["negative_control_window_alerts"])
        self.assertFalse(win_followup["negative_control"]["residual_confounding_alert"])
        self.assertEqual(win_followup["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(win_followup["consistency_conclusion_allowed"])

    def test_syn_p01_08_concurrent_mcp_no_nco_cannot_whitewash_rest_red_alert(self):
        # Blocking 1 regression: interleaved concurrent MCP (no-NCO) and REST (red NCO) requests
        # must serialize under the tenant exclusive lock, and record_benchmark_artifact must also
        # preserve on-disk red alerts against any stale writeback.
        import threading
        from emulatrx_preview.mcp_tools import benchmark_from_payload
        from emulatrx_preview.wizard_benchmark import execute_rest_benchmark
        from emulatrx_tte import benchmarking as bench_mod

        _upload, _preflight, finished = self._start_sample_run(
            "t2dm_cv_carolina_hidden_u", "NCT01243424"
        )
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]
        runner = self.service.runner

        # 1. Two-thread interleaved concurrency test: REST red NCO starts first and holds lock while
        # MCP no-NCO starts concurrently; when both finish, persisted artifact MUST keep the red alert.
        rest_entered = threading.Event()
        release_rest = threading.Event()
        real_exec = bench_mod.execute_benchmark_request

        def gated_exec(*args, **kwargs):
            if args and isinstance(args[0], dict) and args[0].get("negative_control_outcome_col"):
                rest_entered.set()
                release_rest.wait(timeout=5.0)
            return real_exec(*args, **kwargs)

        errors = []
        outcomes = {}

        def run_rest_red():
            try:
                outcomes["rest"] = execute_rest_benchmark(
                    {
                        "run_id": rid,
                        "nct_id": "NCT01243424",
                        "negative_control_outcome_col": "nco_frailty_fall_fracture",
                        **_nco_window_fields("nco_frailty_time_days"),
                    },
                    runner,
                )
            except Exception as exc:
                errors.append(exc)

        def run_mcp_no_nco():
            try:
                rest_entered.wait(timeout=5.0)
                # Let MCP contend on the tenant lock while REST is mid-flight, then release REST.
                threading.Timer(0.15, release_rest.set).start()
                outcomes["mcp"] = benchmark_from_payload(
                    {"run_id": rid, "nct_id": "NCT01243424"},
                    runner,
                )
            except Exception as exc:
                errors.append(exc)

        with mock.patch("emulatrx_preview.wizard_benchmark.execute_benchmark_request", side_effect=gated_exec):
            t_rest = threading.Thread(target=run_rest_red)
            t_mcp = threading.Thread(target=run_mcp_no_nco)
            t_rest.start()
            t_mcp.start()
            t_rest.join(timeout=15.0)
            t_mcp.join(timeout=15.0)
        self.assertEqual(errors, [])
        self.assertTrue(outcomes["rest"]["negative_control"]["residual_confounding_alert"])
        self.assertTrue(outcomes["mcp"]["prior_negative_control_alert_preserved"])
        self.assertTrue(outcomes["mcp"]["negative_control"]["residual_confounding_alert"])
        self.assertEqual(outcomes["mcp"]["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(outcomes["mcp"]["consistency_conclusion_allowed"])

        persisted = json.loads((runner._path(rid) / "benchmark_result.json").read_text(encoding="utf-8"))
        self.assertTrue(persisted["negative_control"]["residual_confounding_alert"])
        self.assertEqual(persisted["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(persisted["consistency_conclusion_allowed"])

        # 1b. Reverse interleaving (exact Codex race): MCP no-NCO enters first on a fresh run,
        # pauses mid-flight while REST red NCO starts; exclusive tenant lock must serialize them so
        # REST red NCO runs AFTER MCP finishes and cannot be overwritten by MCP's stale green writeback.
        _up2, _pf2, finished2 = self._start_sample_run("t2dm_cv_carolina_hidden_u", "NCT01243424")
        self.assertEqual(finished2["state"], "completed")
        rid2 = finished2["run_id"]
        mcp_entered = threading.Event()
        release_mcp = threading.Event()
        errors2 = []
        outcomes2 = {}

        def gated_mcp_exec(*args, **kwargs):
            if args and isinstance(args[0], dict) and not args[0].get("negative_control_outcome_col"):
                mcp_entered.set()
                release_mcp.wait(timeout=5.0)
            return real_exec(*args, **kwargs)

        def run_mcp_first():
            try:
                outcomes2["mcp"] = benchmark_from_payload({"run_id": rid2, "nct_id": "NCT01243424"}, runner)
            except Exception as exc:
                errors2.append(exc)

        def run_rest_second():
            try:
                mcp_entered.wait(timeout=5.0)
                threading.Timer(0.15, release_mcp.set).start()
                outcomes2["rest"] = execute_rest_benchmark(
                    {
                        "run_id": rid2,
                        "nct_id": "NCT01243424",
                        "negative_control_outcome_col": "nco_frailty_fall_fracture",
                        **_nco_window_fields("nco_frailty_time_days"),
                    },
                    runner,
                )
            except Exception as exc:
                errors2.append(exc)

        with mock.patch("emulatrx_tte.benchmarking.execute_benchmark_request", side_effect=gated_mcp_exec):
            t1 = threading.Thread(target=run_mcp_first)
            t2 = threading.Thread(target=run_rest_second)
            t1.start()
            t2.start()
            t1.join(timeout=15.0)
            t2.join(timeout=15.0)
        self.assertEqual(errors2, [])
        self.assertTrue(outcomes2["rest"]["negative_control"]["residual_confounding_alert"])
        persisted2 = json.loads((runner._path(rid2) / "benchmark_result.json").read_text(encoding="utf-8"))
        self.assertTrue(persisted2["negative_control"]["residual_confounding_alert"])
        self.assertEqual(persisted2["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(persisted2["consistency_conclusion_allowed"])

        # 2. Defense-in-depth: even if a stale green dict computed BEFORE the red alert is written
        # directly to record_benchmark_artifact, the locked merge must preserve the on-disk red alert.
        stale_green = {
            "status": "benchmarked",
            "ipd_used": False,
            "benchmarkable": True,
            "consistency_conclusion_allowed": True,
            "overall_validity_flag": "numerical_proximity_only",
            "negative_control": None,
            "effect_comparison": persisted.get("effect_comparison"),
            "source_receipt": persisted.get("source_receipt"),
            "interpretive_guardrail": persisted.get("interpretive_guardrail"),
        }
        runner.record_benchmark_artifact(rid, stale_green)
        self.assertTrue(stale_green["prior_negative_control_alert_preserved"])
        self.assertEqual(stale_green["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(stale_green["consistency_conclusion_allowed"])
        persisted_after = json.loads((runner._path(rid) / "benchmark_result.json").read_text(encoding="utf-8"))
        self.assertTrue(persisted_after["negative_control"]["residual_confounding_alert"])
        self.assertFalse(persisted_after["consistency_conclusion_allowed"])

    def test_syn_p01_09_window_only_red_ui_and_dossier_decouple_full_period_and_mask_small_cells(self):
        # Blocking 2 & 3 regression: when full-period NCO is green (p=0.7000) while a sub-window
        # triggers red (short [1, 14], p=0.0010), UI and executive dossier must keep full-period
        # green, cite the alerting window's p=0.0010 in the red banner (never p=0.7000 or "未报警"),
        # still grey out consistency badges, and render masked <5 small-cell risk sets safely.
        from emulatrx_tte.executive_dossier import _detect_nco_alert, _render_chapter3_benchmark_html

        synthetic_window_red_report = {
            "status": "benchmarked",
            "benchmarkable": True,
            "ipd_used": False,
            "consistency_conclusion_allowed": False,
            "overall_validity_flag": "high_residual_bias_risk",
            "primary_nco_overwritten_by_window": False,
            "window_level_residual_confounding_alert": True,
            "negative_control_any_alert": True,
            "negative_control_alert_sources": ["window"],
            "negative_control_window_comparability": "incomparable",
            "negative_control_window_message_zh": "时间窗不可比，不宜直接外推至主结局全随访期；正向一致性徽章已抑制。",
            "interpretive_guardrail": {
                "numerical_proximity_proves_causality": False,
                "clinical_efficacy_claim_prohibited": True,
                "summary_zh": "数值接近绝不证明因果效应。",
                "summary_en": "Numerical proximity never proves causality.",
            },
            "source_receipt": {
                "nct_id": "NCT01243424",
                "source_mode": "clinicaltrials_results_section",
                "payload_sha256": "a" * 64,
                "ipd_used": False,
            },
            "effect_comparison": {
                "effect_scale": "hr",
                "rwd": {"point_estimate": 0.99, "ci_lower": 0.85, "ci_upper": 1.15},
                "rct": {"point_estimate": 0.98, "ci_lower": 0.84, "ci_upper": 1.14},
                "prediction_interval_95": [0.78, 1.23],
                "estimate_within_95_pi": True,
                "standardized_difference_z": 0.09,
                "p_difference": 0.92,
                "standardized_difference_within_196": True,
                "regulatory_direction_agreement": {"rwd_direction": "nonsignificant", "rct_direction": "nonsignificant", "agree": True},
            },
            "negative_control": {
                "status": "evaluated",
                "residual_confounding_alert": False,
                "alert_code": None,
                "primary_estimand": "rr",
                "estimate": 1.04,
                "ci_lower": 0.85,
                "ci_upper": 1.27,
                "p_nco": 0.7,
                "events_treated": 24,
                "events_control": 24,
                "message_zh": "阴性对照的加权 95% 区间覆盖无效值。这只说明该探针未报警，不能解释为没有残余混杂。",
            },
            "negative_control_full_period": {
                "status": "evaluated",
                "residual_confounding_alert": False,
                "alert_code": None,
                "primary_estimand": "rr",
                "estimate": 1.04,
                "ci_lower": 0.85,
                "ci_upper": 1.27,
                "p_nco": 0.7,
                "events_treated": 24,
                "events_control": 24,
                "message_zh": "阴性对照的加权 95% 区间覆盖无效值。这只说明该探针未报警，不能解释为没有残余混杂。",
            },
            "negative_control_window_alerts": [
                {
                    "label": "short",
                    "start_day": 1,
                    "end_day": 14,
                    "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                    "estimate": 0.33,
                    "p_nco": 0.001,
                    "n_at_risk": 120,
                    "events": 24,
                    "sparse_risk_set_denominator": False,
                }
            ],
            "negative_control_time_receipt": {
                "treatment_col": "initiated_drug",
                "negative_control_outcome_col": "nco_window_only",
                "negative_control_time_col": "nco_window_time_days",
                "t0_day": 0,
                "main_outcome_window_days": [1, 90],
                "run_sha256": "b" * 64,
                "ipd_used": False,
            },
            "negative_control_windows": [
                {
                    "window": {"label": "short", "start_day": 1, "end_day": 14},
                    "risk_set": {
                        "n_at_risk": 120,
                        "n_at_risk_treated": 60,
                        "n_at_risk_control": 60,
                        "sparse_risk_set_denominator": False,
                        "small_cell_suppressed": False,
                    },
                    "diagnostic": {
                        "status": "evaluated",
                        "residual_confounding_alert": True,
                        "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                        "primary_estimand": "rr",
                        "estimate": 0.33,
                        "ci_lower": 0.16,
                        "ci_upper": 0.68,
                        "p_nco": 0.001,
                        "events_treated": 6,
                        "events_control": 18,
                        "message_zh": "短时间窗检出显著偏移。",
                    },
                },
                {
                    "window": {"label": "late", "start_day": 60, "end_day": 90},
                    "risk_set": {
                        "n_at_risk": "suppressed_complementary",
                        "n_at_risk_treated": "<5",
                        "n_at_risk_control": "suppressed_complementary",
                        "sparse_risk_set_denominator": True,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "insufficient_events_inconclusive",
                        "residual_confounding_alert": False,
                        "events_treated": "<5",
                        "events_control": "suppressed_complementary",
                        "message_zh": "任一治疗组阴性对照事件数少于 5，结果无结论。",
                    },
                },
            ],
        }

        # 1. Verify UI rendering via Node VM
        html = self._render_report_in_vm(synthetic_window_red_report, selected_nco="nco_window_only")
        banner_match = re.search(r'<div class="bm-nco-red-banner"[^>]*>.*?</div>', html, re.S)
        self.assertIsNotNone(banner_match, html)
        banner_html = banner_match.group(0)
        self.assertIn('data-nco-alert-scope="window"', banner_html)
        self.assertIn("short", banner_html)
        self.assertIn("0.0010", banner_html)
        self.assertNotIn("0.7000", banner_html)
        # Card B badges must remain greyed out
        self.assertIn("bm-badge-greyed", html)
        self.assertNotIn("bm-badge-ok", html)
        # Card C full-period card must stay green/not_alerted while short window is marked red
        self.assertIn('class="bm-lamp-green" role="status" data-full-period-nco-status="not_alerted"', html)
        self.assertIn('data-nco-window="short" data-nco-window-alert="1"', html)
        # Late window small cells must be rendered as masked placeholders (never raw suppressed_complementary)
        self.assertIn("&lt;5 / 互补遮蔽", html)
        self.assertIn("小单元格已遮蔽", html)
        self.assertNotIn("suppressed_complementary", html)

        # 2. Verify Executive Dossier alert detection & HTML rendering
        is_alert, alert_msg = _detect_nco_alert(synthetic_window_red_report)
        self.assertTrue(is_alert)
        self.assertIn("short [1, 14] 日", alert_msg)
        self.assertIn("0.0010", alert_msg)
        self.assertIn("全周期阴性对照未报警", alert_msg)
        self.assertNotIn("加权 95% 区间覆盖无效值", alert_msg)

        section_html = _render_chapter3_benchmark_html(
            synthetic_window_red_report,
            gate_passed=True,
            nco_alert=is_alert,
        )
        self.assertNotIn("badge-proximity", section_html)
        self.assertIn("badge-revoked", section_html)
        self.assertIn('<div class="subcard" data-full-period-nco-status="not_alerted">', section_html)
        self.assertIn("residual_confounding_alert = False", section_html)
        self.assertIn('<div class="blocked-panel" data-nco-time-receipt="1">', section_html)
        self.assertIn('data-nco-window-alert="1"', section_html)
        self.assertIn("&lt;5/互补遮蔽", section_html)
        self.assertNotIn("suppressed_complementary", section_html)

    def test_syn_p01_12_full_period_sparse_1_per_arm_and_cross_request_reslice_blocked_e2e(self):
        # Round-2 Blocking 1 & 2 E2E (REST + MCP + UI + Executive Dossier):
        # Part A: 1 NCO event/arm full-period must be masked to <5 across API, UI, and dossier.
        # Part B: Re-slicing the same (run_id, nco_col) from start_day=15 to start_day=30 must
        # fail closed with NCO_WINDOW_RESLICE_PROHIBITED across REST and MCP (even after a non-NCO call).
        import pandas as pd
        from emulatrx_tte.sample_cohorts import generate_sample_cohort_csv_bytes

        _fname, raw_csv = generate_sample_cohort_csv_bytes("t2dm_cv_carolina")
        df = pd.read_csv(io.BytesIO(raw_csv))
        # Sparse 1-event-per-arm NCO column
        df["nco_sparse_one"] = 0
        df["nco_sparse_time_days"] = 90
        # Reslice-probe NCO column (>=5 events in both [15,90] and [30,90], 2 exits between day 15 and 30)
        df["nco_reslice_probe"] = 0
        df["nco_reslice_time_days"] = 90
        for arm_val in ("Linagliptin", "Glimepiride"):
            arm_idx = df.index[df["initiated_drug"] == arm_val].tolist()
            df.loc[arm_idx[0], "nco_sparse_one"] = 1
            df.loc[arm_idx[0], "nco_sparse_time_days"] = 10
            # 10 exits before day 15, 2 exits on day 20, 10 events on day 50
            df.loc[arm_idx[:10], "nco_reslice_probe"] = 1
            df.loc[arm_idx[:10], "nco_reslice_time_days"] = 10
            df.loc[arm_idx[10:12], "nco_reslice_time_days"] = 20
            df.loc[arm_idx[12:22], "nco_reslice_probe"] = 1
            df.loc[arm_idx[12:22], "nco_reslice_time_days"] = 50
        csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")

        up = self.client.post(
            "/api/sessions/upload",
            headers=self.auth,
            files={"file": ("syn_round2_privacy.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"user_note": ""},
        )
        self.assertEqual(up.status_code, 200, up.text)
        sid = up.json()["session_id"]
        sr = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={"session_id": sid, "project_mode": "user_cohort", "query": "NCT01243424"},
        )
        carolina_rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")
        mapping = dict(up.json()["default_mapping"])
        mapping["treatment_column"] = "initiated_drug"
        mapping["covariate_columns"] = ["age_years", "female", "egfr_ml_min", "hba1c_pct", "prior_ascvd"]
        mapping["bootstrap_iterations"] = 20
        run_resp = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={"project_mode": "user_cohort", "session_id": sid, "mapping": mapping, "target_rct": carolina_rct},
        )
        self.assertEqual(run_resp.status_code, 202, run_resp.text)
        finished = self._wait_dual_run(run_resp.json()["run_id"])
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]

        # Part A: 1 event/arm full-period NCO
        sparse_resp = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={
                "run_id": rid,
                "nct_id": "NCT01243424",
                "negative_control_outcome_col": "nco_sparse_one",
                **_nco_window_fields("nco_sparse_time_days"),
            },
        )
        self.assertEqual(sparse_resp.status_code, 200, sparse_resp.text[:600])
        sparse_report = sparse_resp.json()
        self.assertEqual(sparse_report["negative_control"]["status"], "insufficient_events_inconclusive")
        self.assertEqual(sparse_report["negative_control"]["events_treated"], "<5")
        self.assertEqual(sparse_report["negative_control"]["events_control"], "<5")
        self.assertEqual(sparse_report["negative_control_full_period"]["events_treated"], "<5")
        self.assertEqual(sparse_report["negative_control_full_period"]["events_control"], "<5")
        self.assertFalse(sparse_report["consistency_conclusion_allowed"])

        sparse_ui = self._render_report_in_vm(sparse_report, selected_nco="nco_sparse_one")
        self.assertIn("试验臂事件数：&lt;5 · 对照臂事件数：&lt;5", sparse_ui)
        self.assertNotIn("试验臂事件数：1", sparse_ui)
        self.assertNotIn("对照臂事件数：1", sparse_ui)

        dossier_resp = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
        self.assertEqual(dossier_resp.status_code, 200)
        self.assertIn("干预臂 <code>&lt;5</code> 例 vs 对照臂 <code>&lt;5</code> 例", dossier_resp.text)
        self.assertNotIn("干预臂 <code>1</code> 例", dossier_resp.text)
        self.assertNotIn("对照臂 <code>1</code> 例", dossier_resp.text)

        # Part B: Prespecified window lock blocks cross-request 15d vs 30d re-slicing (REST & MCP)
        w15_payload = {
            "run_id": rid,
            "nct_id": "NCT01243424",
            "negative_control_outcome_col": "nco_reslice_probe",
            "negative_control_time_col": "nco_reslice_time_days",
            "negative_control_t0_day": 0,
            "negative_control_risk_windows": [{"label": "from15", "start_day": 15, "end_day": 90}],
        }
        r15 = self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json=w15_payload)
        self.assertEqual(r15.status_code, 200, r15.text[:600])
        r15_body = r15.json()
        rs15 = r15_body["negative_control_windows"][0]["risk_set"]
        self.assertEqual(rs15["risk_set_coarsening_width"], 5)
        self.assertIsInstance(rs15["n_at_risk_treated"], str)
        self.assertRegex(rs15["n_at_risk_treated"], r"^\d+-\d+$")
        self.assertRegex(rs15["at_risk_fraction_treated"], r"^(?:<10%|\d+-\d+%)$")

        # Identical repeat succeeds; intermediate non-NCO request preserves locked_nco_window_plans.
        self.assertEqual(self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json=w15_payload).status_code, 200)
        self.assertEqual(
            self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json={"run_id": rid, "nct_id": "NCT01243424"}).status_code,
            200,
        )
        manifest_before = self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()["manifest_sha256"]

        # Re-slicing the same (run_id, nco_reslice_probe) to start_day=30 fails closed via REST
        w30_payload = {
            **w15_payload,
            "negative_control_risk_windows": [{"label": "from30", "start_day": 30, "end_day": 90}],
        }
        r30 = self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json=w30_payload)
        self.assertEqual(r30.status_code, 400, r30.text)
        self.assertEqual(r30.json()["code"], "NCO_WINDOW_RESLICE_PROHIBITED")
        self.assertEqual(
            self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()["manifest_sha256"],
            manifest_before,
        )

        # Same re-slice attempt via MCP also fails closed with NCO_WINDOW_RESLICE_PROHIBITED
        mcp_r30 = self.client.post(
            "/mcp",
            headers={"Authorization": "Bearer " + "m" * 40, "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 999,
                "method": "tools/call",
                "params": {"name": "benchmark_rct_and_negative_control", "arguments": w30_payload},
            },
        )
        self.assertEqual(mcp_r30.status_code, 200, mcp_r30.text[:600])
        mcp_res = mcp_r30.json()["result"]
        self.assertTrue(mcp_res.get("isError"), mcp_res)
        self.assertIn("NCO_WINDOW_RESLICE_PROHIBITED", mcp_res["content"][0]["text"])

    def test_syn_p01_13_full_rest_and_mcp_response_no_weighted_risk_inversion_10_6_4(self):
        # Round-3 Blocking 1 E2E regression: 60 subjects/arm with identical covariates across arms
        # (uniform overlap weights -> weighted_risk would equal exact 10/60=0.166666... and 6/60=0.1),
        # full-period=10, early [1,14]=6, late [15,90]=4. Recursively verify BOTH full REST and MCP
        # JSON payloads cannot invert 10, 6, or 4 from any float or integer in any NCO subtree,
        # while UI and executive dossier render cleanly without NaN/undefined.
        import pandas as pd

        rows = []
        for arm_idx, drug in enumerate(("Glimepiride", "Linagliptin")):
            for i in range(60):
                if i < 6:
                    nco_ev, nco_day = 1, 10
                elif i < 10:
                    nco_ev, nco_day = 1, 45
                else:
                    nco_ev, nco_day = 0, 90
                rows.append({
                    "deid_patient_id": f"SYN-R3-{arm_idx}-{i:03d}",
                    "initiated_drug": drug,
                    "age_years": 62.0 + (i % 10),
                    "female": int(i % 2 == 0),
                    "egfr_ml_min": 75.0 + (i % 8),
                    "hba1c_pct": 7.4 + 0.1 * (i % 5),
                    "prior_ascvd": int(i % 3 == 0),
                    "followup_months": 12.0 + float(i % 24),
                    "mace_outcome": "3P_MACE" if i < 18 else "Censored_Alive",
                    "nco_10_6_4": nco_ev,
                    "nco_10_6_4_days": nco_day,
                })
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")

        up = self.client.post(
            "/api/sessions/upload",
            headers=self.auth,
            files={"file": ("syn_r3_10_6_4.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"user_note": ""},
        )
        self.assertEqual(up.status_code, 200, up.text)
        sid = up.json()["session_id"]
        sr = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={"session_id": sid, "project_mode": "user_cohort", "query": "NCT01243424"},
        )
        carolina_rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")
        mapping = {
            "id_column": "deid_patient_id",
            "study_title": "SYN Round-3 10/6/4 Risk Inversion Guard",
            "treatment_column": "initiated_drug",
            "comparator_value": "Glimepiride",
            "active_value": "Linagliptin",
            "time_column": "followup_months",
            "time_unit": "months",
            "outcome_column": "mace_outcome",
            "primary_event_values": ["3P_MACE"],
            "competing_event_values": [],
            "censor_values": ["Censored_Alive"],
            "covariate_columns": ["age_years", "female", "egfr_ml_min", "hba1c_pct", "prior_ascvd"],
            "eligibility_criteria": [],
            "horizon_days": [365, 730, 1095],
            "administrative_end_day": 1200,
            "weight_method": "overlap",
            "max_abs_smd": 0.10,
            "min_ess_ratio": 0.20,
            "positivity_epsilon": 0.01,
            "bootstrap_iterations": 20,
            "seed": 42,
        }
        run_resp = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={"project_mode": "user_cohort", "session_id": sid, "mapping": mapping, "target_rct": carolina_rct},
        )
        self.assertEqual(run_resp.status_code, 202, run_resp.text)
        finished = self._wait_dual_run(run_resp.json()["run_id"])
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]

        req_payload = {
            "run_id": rid,
            "nct_id": "NCT01243424",
            "negative_control_outcome_col": "nco_10_6_4",
            "negative_control_time_col": "nco_10_6_4_days",
            "negative_control_t0_day": 0,
            "negative_control_risk_windows": [
                {"label": "early", "start_day": 1, "end_day": 14},
                {"label": "late", "start_day": 15, "end_day": 90},
            ],
        }
        rest_resp = self.client.post(BENCHMARK_ENDPOINT, headers=self.auth, json=req_payload)
        self.assertEqual(rest_resp.status_code, 200, rest_resp.text[:600])
        rest_body = rest_resp.json()

        mcp_resp = self.client.post(
            "/mcp",
            headers={"Authorization": "Bearer " + "m" * 40, "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1064,
                "method": "tools/call",
                "params": {"name": "benchmark_rct_and_negative_control", "arguments": req_payload},
            },
        )
        self.assertEqual(mcp_resp.status_code, 200, mcp_resp.text[:600])
        mcp_result = mcp_resp.json()["result"]
        self.assertFalse(mcp_result.get("isError"), mcp_result)
        mcp_body = json.loads(mcp_result["content"][0]["text"])

        def _collect_numbers(obj, path=""):
            found = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("start_day", "end_day", "t0_day", "main_outcome_window_days", "risk_set_coarsening_width", "null_value"):
                        continue
                    found.extend(_collect_numbers(v, f"{path}.{k}" if path else k))
            elif isinstance(obj, list):
                for idx, v in enumerate(obj):
                    found.extend(_collect_numbers(v, f"{path}[{idx}]"))
            elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
                found.append((path, obj))
            return found

        for source_name, body in (("REST", rest_body), ("MCP", mcp_body)):
            with self.subTest(source=source_name):
                self.assertEqual(body["status"], "benchmarked")
                self.assertFalse(body["consistency_conclusion_allowed"])
                self.assertTrue(body["negative_control"]["risk_metrics_suppressed"])
                self.assertTrue(body["negative_control_full_period"]["risk_metrics_suppressed"])
                self.assertEqual(body["negative_control"]["events_treated"], "suppressed_complementary")
                self.assertEqual(body["negative_control_windows"][0]["diagnostic"]["events_treated"], "suppressed_complementary")
                self.assertEqual(body["negative_control_windows"][1]["diagnostic"]["events_treated"], "<5")
                # Recursively verify NO invertible floats (e.g. 10/60=0.1666..., 6/60=0.1, SE/CI) or
                # exact counts (10, 6, 4, 60) leak anywhere across all NCO subtrees.
                nco_subtrees = {
                    k: body.get(k)
                    for k in (
                        "negative_control",
                        "negative_control_full_period",
                        "negative_control_windows",
                        "negative_control_window_alerts",
                    )
                }
                leaked = _collect_numbers(nco_subtrees)
                self.assertEqual(leaked, [], f"{source_name} leaked numeric fields in suppressed NCO response: {leaked}")
                raw_json = json.dumps(nco_subtrees)
                self.assertNotIn("0.1666", raw_json)
                self.assertNotIn("0.0666", raw_json)

        # Verify UI and Executive Dossier render gracefully with zero NaN/undefined
        ui_html = self._render_report_in_vm(rest_body, selected_nco="nco_10_6_4")
        self.assertNotIn("NaN", ui_html)
        self.assertNotIn("undefined", ui_html)
        self.assertIn("风险与效应数值因小单元格互补遮蔽已隐去", ui_html)
        self.assertIn("互补遮蔽", ui_html)
        self.assertIn("&lt;5", ui_html)

        dossier_resp = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
        self.assertEqual(dossier_resp.status_code, 200)
        self.assertNotIn("NaN", dossier_resp.text)
        self.assertNotIn("undefined", dossier_resp.text)
        self.assertIn("小单元格互补遮蔽：精确风险与效应数值已隐去", dossier_resp.text)

    def test_syn_p01_14_legacy_b9c52b3_red_json_replay_rest_mcp_nct_mismatch_and_dossier(self):
        """Replaying legacy b9c52b3 red benchmark_result.json via REST/MCP no-NCO, NCT mismatch, and dossier scrubs window metrics."""
        import copy
        import pandas as pd

        # Build a clean completed 60/arm run locked to NCT01243424
        rows = []
        for arm_idx, drug in ((1, "Linagliptin"), (0, "Glimepiride")):
            for i in range(60):
                rows.append({
                    "deid_patient_id": f"SYN_R4_LEG_{arm_idx}_{i:03d}",
                    "initiated_drug": drug,
                    "age_years": 62.0 + (i % 10),
                    "female": int(i % 2 == 0),
                    "egfr_ml_min": 75.0 + (i % 8),
                    "hba1c_pct": 7.4 + 0.1 * (i % 5),
                    "prior_ascvd": int(i % 3 == 0),
                    "followup_months": 12.0 + float(i % 24),
                    "mace_outcome": "3P_MACE" if i < 18 else "Censored_Alive",
                })
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")

        up = self.client.post(
            "/api/sessions/upload",
            headers=self.auth,
            files={"file": ("syn_r4_legacy_replay.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"user_note": ""},
        )
        self.assertEqual(up.status_code, 200, up.text)
        sid = up.json()["session_id"]
        sr = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={"session_id": sid, "project_mode": "user_cohort", "query": "NCT01243424"},
        )
        carolina_rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")
        mapping = {
            "id_column": "deid_patient_id",
            "study_title": "SYN Round-4 Legacy Red Replay Scrub",
            "treatment_column": "initiated_drug",
            "comparator_value": "Glimepiride",
            "active_value": "Linagliptin",
            "time_column": "followup_months",
            "time_unit": "months",
            "outcome_column": "mace_outcome",
            "primary_event_values": ["3P_MACE"],
            "competing_event_values": [],
            "censor_values": ["Censored_Alive"],
            "covariate_columns": ["age_years", "female", "egfr_ml_min", "hba1c_pct", "prior_ascvd"],
            "eligibility_criteria": [],
            "horizon_days": [365, 730, 1095],
            "administrative_end_day": 1200,
            "weight_method": "overlap",
            "max_abs_smd": 0.10,
            "min_ess_ratio": 0.20,
            "positivity_epsilon": 0.01,
            "bootstrap_iterations": 20,
            "seed": 42,
        }
        run_resp = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={"project_mode": "user_cohort", "session_id": sid, "mapping": mapping, "target_rct": carolina_rct},
        )
        self.assertEqual(run_resp.status_code, 202, run_resp.text)
        finished = self._wait_dual_run(run_resp.json()["run_id"])
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]

        # Exact b9c52b3-style persisted red benchmark_result.json:
        # 60/arm; control full=10, early=6, late=4; treated full=30, early=25, late=5.
        # Counts were complementarily suppressed, but early weighted_risk_control=0.1 and
        # window_alerts estimate/p_nco remained unsanitized on disk.
        legacy_b9c52b3_json = {
            "status": "benchmarked",
            "benchmarkable": True,
            "ipd_used": False,
            "consistency_conclusion_allowed": False,
            "overall_validity_flag": "high_residual_bias_risk",
            "window_level_residual_confounding_alert": True,
            "negative_control_any_alert": True,
            "negative_control_alert_sources": ["full_period", "window"],
            "primary_nco_overwritten_by_window": False,
            "source_receipt": {
                "nct_id": "NCT01243424",
                "source_mode": "curated_published_summary",
                "source_citation": "CAROLINA (JAMA 2019)",
                "official_title": "CAROLINA",
                "primary_outcome_title": "3P-MACE",
                "primary_outcome_timeframe": "Up to 6.3 years",
                "payload_sha256": "a" * 64,
                "ipd_used": False,
            },
            "negative_control": {
                "status": "evaluated",
                "gate_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "residual_confounding_alert": True,
                "inconclusive_warning": False,
                "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "alert_severity": "high",
                "primary_estimand": "rr",
                "estimate": 3.0,
                "ci_lower": 1.6137,
                "ci_upper": 5.5772,
                "p_nco": 0.0005123,
                "null_value": 1.0,
                "ci_excludes_null": True,
                "weighted_risk_treated": 0.5,
                "weighted_risk_control": 10.0 / 60.0,
                "weighted_rd": {"estimate": 20.0 / 60.0, "se": 0.0801, "ci_lower": 0.1763, "ci_upper": 0.4904, "p_value": 0.00003},
                "weighted_rr": {"estimate": 3.0, "se_log": 0.3162, "ci_lower": 1.6137, "ci_upper": 5.5772, "p_value": 0.0005123},
                "weighted_hr": None,
                "events_treated": "suppressed_complementary",
                "events_control": "suppressed_complementary",
                "small_cell_suppressed": True,
                "message_zh": "预先指定的阴性对照在加权后仍显著偏离无效值。",
            },
            "negative_control_full_period": {
                "status": "evaluated",
                "gate_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "residual_confounding_alert": True,
                "inconclusive_warning": False,
                "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "alert_severity": "high",
                "primary_estimand": "rr",
                "estimate": 3.0,
                "ci_lower": 1.6137,
                "ci_upper": 5.5772,
                "p_nco": 0.0005123,
                "null_value": 1.0,
                "ci_excludes_null": True,
                "weighted_risk_treated": 0.5,
                "weighted_risk_control": 10.0 / 60.0,
                "weighted_rd": {"estimate": 20.0 / 60.0, "se": 0.0801},
                "weighted_rr": {"estimate": 3.0, "se_log": 0.3162},
                "events_treated": "suppressed_complementary",
                "events_control": "suppressed_complementary",
                "small_cell_suppressed": True,
                "message_zh": "预先指定的阴性对照在加权后仍显著偏离无效值。",
            },
            "negative_control_time_receipt": {
                "treatment_col": "initiated_drug",
                "negative_control_outcome_col": "nco_legacy",
                "negative_control_time_col": "nco_legacy_days",
                "t0_day": 0,
                "main_outcome_window_days": [1, 1095],
                "risk_windows": [
                    {"label": "early", "start_day": 1, "end_day": 14},
                    {"label": "late", "start_day": 15, "end_day": 90},
                ],
                "run_sha256": "b" * 64,
                "ipd_used": False,
            },
            "negative_control_windows": [
                {
                    "window": {"label": "early", "start_day": 1, "end_day": 14},
                    "risk_set": {
                        "denominator_basis": "baseline_cohort_event_indicator",
                        "risk_set_coarsening_width": 5,
                        "is_late_window": False,
                        "n_at_risk": "120-124",
                        "n_at_risk_treated": "60-64",
                        "n_at_risk_control": "60-64",
                        "n_baseline_total": "120-124",
                        "n_baseline_treated": "60-64",
                        "n_baseline_control": "60-64",
                        "at_risk_fraction_treated": "90-100%",
                        "at_risk_fraction_control": "90-100%",
                        "weighted_at_risk_ess_treated": "60-64",
                        "weighted_at_risk_ess_control": "60-64",
                        "events": "suppressed_complementary",
                        "events_total": "suppressed_complementary",
                        "events_treated": "suppressed_complementary",
                        "events_control": "suppressed_complementary",
                        "sparse_risk_set_denominator": False,
                        "risk_set_small_cell_suppressed": False,
                        "events_small_cell_suppressed": True,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "evaluated",
                        "gate_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                        "residual_confounding_alert": True,
                        "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                        "primary_estimand": "rr",
                        "estimate": 25.0 / 6.0,
                        "ci_lower": 1.8412,
                        "ci_upper": 9.4281,
                        "p_nco": 0.0002345,
                        "null_value": 1.0,
                        "ci_excludes_null": True,
                        "weighted_risk_treated": 25.0 / 60.0,
                        "weighted_risk_control": 0.1,
                        "weighted_rd": {"estimate": 19.0 / 60.0, "se": 0.0748},
                        "weighted_rr": {"estimate": 25.0 / 6.0, "se_log": 0.4167},
                        "weighted_hr": None,
                        "n_at_risk": "120-124",
                        "n_at_risk_treated": "60-64",
                        "n_at_risk_control": "60-64",
                        "events": "suppressed_complementary",
                        "events_total": "suppressed_complementary",
                        "events_treated": "suppressed_complementary",
                        "events_control": "suppressed_complementary",
                        "sparse_risk_set_denominator": False,
                        "small_cell_suppressed": True,
                        "message_zh": "预先指定的阴性对照在加权后仍显著偏离无效值。",
                    },
                },
                {
                    "window": {"label": "late", "start_day": 15, "end_day": 90},
                    "risk_set": {
                        "denominator_basis": "baseline_cohort_event_indicator",
                        "risk_set_coarsening_width": 5,
                        "is_late_window": True,
                        "n_at_risk": "120-124",
                        "n_at_risk_treated": "60-64",
                        "n_at_risk_control": "60-64",
                        "events": "suppressed_complementary",
                        "events_total": "suppressed_complementary",
                        "events_treated": "suppressed_complementary",
                        "events_control": "<5",
                        "sparse_risk_set_denominator": False,
                        "risk_set_small_cell_suppressed": False,
                        "events_small_cell_suppressed": True,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "insufficient_events_inconclusive",
                        "residual_confounding_alert": False,
                        "events_treated": "suppressed_complementary",
                        "events_control": "<5",
                        "p_nco": None,
                        "small_cell_suppressed": True,
                        "message_zh": "任一治疗组阴性对照事件数少于 5，结果无结论。",
                    },
                },
            ],
            "negative_control_window_alerts": [
                {
                    "label": "early",
                    "start_day": 1,
                    "end_day": 14,
                    "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                    "estimate": 25.0 / 6.0,
                    "p_nco": 0.0002345,
                    "n_at_risk": "120-124",
                    "events": "suppressed_complementary",
                    "sparse_risk_set_denominator": False,
                }
            ],
        }

        # Locate the persisted run directory for the default auth namespace
        run_dirs = list(self.runs_dir.rglob(rid))
        run_dir = next(d for d in run_dirs if d.is_dir() and (d / "status.json").is_file())
        bench_path = run_dir / "benchmark_result.json"

        def _seed_legacy_disk_json():
            bench_path.write_text(json.dumps(copy.deepcopy(legacy_b9c52b3_json), ensure_ascii=False), encoding="utf-8")

        def _collect_numbers(obj, path=""):
            found = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("start_day", "end_day", "t0_day", "main_outcome_window_days", "risk_set_coarsening_width", "null_value"):
                        continue
                    found.extend(_collect_numbers(v, f"{path}.{k}" if path else k))
            elif isinstance(obj, list):
                for idx, v in enumerate(obj):
                    found.extend(_collect_numbers(v, f"{path}[{idx}]"))
            elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
                found.append((path, obj))
            return found

        def _assert_clean_replay(label: str, body: dict):
            self.assertFalse(body["consistency_conclusion_allowed"], f"{label}: must block consistency conclusion")
            self.assertTrue(body.get("prior_negative_control_alert_preserved"), f"{label}: must flag preserved alert")
            self.assertTrue(body.get("negative_control_any_alert"), f"{label}: must keep any_alert")
            self.assertTrue(body.get("window_level_residual_confounding_alert"), f"{label}: must keep window red alert")
            self.assertTrue(body["negative_control"]["residual_confounding_alert"], f"{label}: must keep full red alert")
            self.assertTrue(body["negative_control"]["risk_metrics_suppressed"], f"{label}: full risk_metrics_suppressed")
            self.assertTrue(body["negative_control_windows"][0]["diagnostic"]["risk_metrics_suppressed"], f"{label}: early risk_metrics_suppressed")
            self.assertTrue(body["negative_control_window_alerts"][0]["risk_metrics_suppressed"], f"{label}: alert risk_metrics_suppressed")
            nco_subtrees = {
                k: body.get(k)
                for k in (
                    "negative_control",
                    "negative_control_full_period",
                    "negative_control_windows",
                    "negative_control_window_alerts",
                )
            }
            leaked = _collect_numbers(nco_subtrees)
            self.assertEqual(leaked, [], f"{label} leaked residual numbers from legacy benchmark_result.json: {leaked}")
            serialized = json.dumps(nco_subtrees)
            for forbidden in ("0.1", "0.1666", "0.4166", "4.166", "0.0002345", "0.0005123"):
                self.assertNotIn(forbidden, serialized, f"{label} leaked {forbidden}")

        # 0. Direct executive dossier rendering straight from unsanitized legacy benchmark_result.json on disk
        _seed_legacy_disk_json()
        from emulatrx_tte.executive_dossier import render_executive_dossier_from_run_dir

        direct_dossier = render_executive_dossier_from_run_dir(run_dir)
        self.assertIsNotNone(direct_dossier)
        direct_html = direct_dossier["html"]
        self.assertIn("NEGATIVE_CONTROL_BIAS_DETECTED", direct_html)
        self.assertIn("小单元格互补遮蔽：精确风险与效应数值已隐去", direct_html)
        for forbidden in ("0.1666", "4.167", "4.166", "0.0002", "0.0005", "NaN", "undefined"):
            self.assertNotIn(forbidden, direct_html)

        # 1. REST no-NCO replay
        _seed_legacy_disk_json()
        rest_replay = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": rid, "nct_id": "NCT01243424"},
        )
        self.assertEqual(rest_replay.status_code, 200, rest_replay.text[:600])
        _assert_clean_replay("REST_no_NCO", rest_replay.json())

        # 2. MCP no-NCO replay
        _seed_legacy_disk_json()
        mcp_replay = self.client.post(
            "/mcp",
            headers={"Authorization": "Bearer " + "m" * 40, "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1401,
                "method": "tools/call",
                "params": {
                    "name": "benchmark_rct_and_negative_control",
                    "arguments": {"run_id": rid, "nct_id": "NCT01243424"},
                },
            },
        )
        self.assertEqual(mcp_replay.status_code, 200, mcp_replay.text[:600])
        mcp_res = mcp_replay.json()["result"]
        self.assertFalse(mcp_res.get("isError"), mcp_res)
        _assert_clean_replay("MCP_no_NCO", json.loads(mcp_res["content"][0]["text"]))

        # 3. NCT mismatch fallback replay
        _seed_legacy_disk_json()
        nct_mismatch_replay = self.client.post(
            BENCHMARK_ENDPOINT,
            headers=self.auth,
            json={"run_id": rid, "nct_id": "NCT09999999"},
        )
        self.assertEqual(nct_mismatch_replay.status_code, 200, nct_mismatch_replay.text[:600])
        nct_body = nct_mismatch_replay.json()
        self.assertEqual(nct_body["status"], "blocked_protocol_mismatch")
        _assert_clean_replay("NCT_mismatch_fallback", nct_body)
        _assert_clean_replay("Persisted_benchmark_result_after_replay", json.loads(bench_path.read_text(encoding="utf-8")))

        # 4. Executive dossier endpoint after replay must also remain scrubbed
        dossier_resp = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
        self.assertEqual(dossier_resp.status_code, 200)
        for forbidden in ("0.1666", "4.167", "4.166", "0.0002", "0.0005", "NaN", "undefined"):
            self.assertNotIn(forbidden, dossier_resp.text)
        self.assertIn("小单元格互补遮蔽：精确风险与效应数值已隐去", dossier_resp.text)

    def test_syn_p01_15_direct_artifact_download_mcp_export_and_cached_dossier_scrub_before_replay(self):
        """Direct REST/MCP artifact downloads & cached executive dossier scrub legacy b9c52b3 files before any benchmark replay."""
        import copy
        import hashlib
        import pandas as pd

        rows = []
        for arm_idx, drug in ((1, "Linagliptin"), (0, "Glimepiride")):
            for i in range(60):
                rows.append({
                    "deid_patient_id": f"SYN_R5_DIR_{arm_idx}_{i:03d}",
                    "initiated_drug": drug,
                    "age_years": 62.0 + (i % 10),
                    "female": int(i % 2 == 0),
                    "egfr_ml_min": 75.0 + (i % 8),
                    "hba1c_pct": 7.4 + 0.1 * (i % 5),
                    "prior_ascvd": int(i % 3 == 0),
                    "followup_months": 12.0 + float(i % 24),
                    "mace_outcome": "3P_MACE" if i < 18 else "Censored_Alive",
                })
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")

        up = self.client.post(
            "/api/sessions/upload",
            headers=self.auth,
            files={"file": ("syn_r5_direct_read.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"user_note": ""},
        )
        self.assertEqual(up.status_code, 200, up.text)
        sid = up.json()["session_id"]
        sr = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={"session_id": sid, "project_mode": "user_cohort", "query": "NCT01243424"},
        )
        carolina_rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")
        mapping = {
            "id_column": "deid_patient_id",
            "study_title": "SYN Round-5 Direct Artifact & Cached Dossier Scrub",
            "treatment_column": "initiated_drug",
            "comparator_value": "Glimepiride",
            "active_value": "Linagliptin",
            "time_column": "followup_months",
            "time_unit": "months",
            "outcome_column": "mace_outcome",
            "primary_event_values": ["3P_MACE"],
            "competing_event_values": [],
            "censor_values": ["Censored_Alive"],
            "covariate_columns": ["age_years", "female", "egfr_ml_min", "hba1c_pct", "prior_ascvd"],
            "eligibility_criteria": [],
            "horizon_days": [365, 730, 1095],
            "administrative_end_day": 1200,
            "weight_method": "overlap",
            "max_abs_smd": 0.10,
            "min_ess_ratio": 0.20,
            "positivity_epsilon": 0.01,
            "bootstrap_iterations": 20,
            "seed": 42,
        }
        run_resp = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={"project_mode": "user_cohort", "session_id": sid, "mapping": mapping, "target_rct": carolina_rct},
        )
        self.assertEqual(run_resp.status_code, 202, run_resp.text)
        finished = self._wait_dual_run(run_resp.json()["run_id"])
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]

        run_dirs = list(self.runs_dir.rglob(rid))
        run_dir = next(d for d in run_dirs if d.is_dir() and (d / "status.json").is_file())
        bench_path = run_dir / "benchmark_result.json"
        dossier_path = run_dir / "clinician_executive_dossier.html"

        legacy_b9c52b3_json = {
            "status": "benchmarked",
            "benchmarkable": True,
            "ipd_used": False,
            "consistency_conclusion_allowed": False,
            "overall_validity_flag": "high_residual_bias_risk",
            "window_level_residual_confounding_alert": True,
            "negative_control_any_alert": True,
            "negative_control_alert_sources": ["full_period", "window"],
            "primary_nco_overwritten_by_window": False,
            "source_receipt": {
                "nct_id": "NCT01243424",
                "source_mode": "curated_published_summary",
                "source_citation": "CAROLINA (JAMA 2019)",
                "official_title": "CAROLINA",
                "primary_outcome_title": "3P-MACE",
                "primary_outcome_timeframe": "Up to 6.3 years",
                "payload_sha256": "a" * 64,
                "ipd_used": False,
            },
            "negative_control": {
                "status": "evaluated",
                "gate_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "residual_confounding_alert": True,
                "inconclusive_warning": False,
                "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "alert_severity": "high",
                "primary_estimand": "rr",
                "estimate": 3.0,
                "ci_lower": 1.6137,
                "ci_upper": 5.5772,
                "p_nco": 0.0005123,
                "null_value": 1.0,
                "ci_excludes_null": True,
                "weighted_risk_treated": 0.5,
                "weighted_risk_control": 10.0 / 60.0,
                "weighted_rd": {"estimate": 20.0 / 60.0, "se": 0.0801},
                "weighted_rr": {"estimate": 3.0, "se_log": 0.3162},
                "weighted_hr": None,
                "events_treated": "suppressed_complementary",
                "events_control": "suppressed_complementary",
                "small_cell_suppressed": True,
                "message_zh": "预先指定的阴性对照在加权后仍显著偏离无效值。",
            },
            "negative_control_full_period": {
                "status": "evaluated",
                "gate_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "residual_confounding_alert": True,
                "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "primary_estimand": "rr",
                "estimate": 3.0,
                "ci_lower": 1.6137,
                "ci_upper": 5.5772,
                "p_nco": 0.0005123,
                "null_value": 1.0,
                "ci_excludes_null": True,
                "weighted_risk_treated": 0.5,
                "weighted_risk_control": 10.0 / 60.0,
                "events_treated": "suppressed_complementary",
                "events_control": "suppressed_complementary",
                "small_cell_suppressed": True,
                "message_zh": "预先指定的阴性对照在加权后仍显著偏离无效值。",
            },
            "negative_control_time_receipt": {
                "treatment_col": "initiated_drug",
                "negative_control_outcome_col": "nco_legacy",
                "negative_control_time_col": "nco_legacy_days",
                "t0_day": 0,
                "main_outcome_window_days": [1, 1095],
                "risk_windows": [
                    {"label": "early", "start_day": 1, "end_day": 14},
                    {"label": "late", "start_day": 15, "end_day": 90},
                ],
                "run_sha256": "b" * 64,
                "ipd_used": False,
            },
            "negative_control_windows": [
                {
                    "window": {"label": "early", "start_day": 1, "end_day": 14},
                    "risk_set": {
                        "denominator_basis": "baseline_cohort_event_indicator",
                        "risk_set_coarsening_width": 5,
                        "is_late_window": False,
                        "n_at_risk": "120-124",
                        "n_at_risk_treated": "60-64",
                        "n_at_risk_control": "60-64",
                        "events": "suppressed_complementary",
                        "events_total": "suppressed_complementary",
                        "events_treated": "suppressed_complementary",
                        "events_control": "suppressed_complementary",
                        "sparse_risk_set_denominator": False,
                        "risk_set_small_cell_suppressed": False,
                        "events_small_cell_suppressed": True,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "evaluated",
                        "gate_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                        "residual_confounding_alert": True,
                        "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                        "primary_estimand": "rr",
                        "estimate": 25.0 / 6.0,
                        "ci_lower": 1.8412,
                        "ci_upper": 9.4281,
                        "p_nco": 0.0002345,
                        "null_value": 1.0,
                        "ci_excludes_null": True,
                        "weighted_risk_treated": 25.0 / 60.0,
                        "weighted_risk_control": 0.1,
                        "weighted_rd": {"estimate": 19.0 / 60.0, "se": 0.0748},
                        "weighted_rr": {"estimate": 25.0 / 6.0, "se_log": 0.4167},
                        "weighted_hr": None,
                        "events_treated": "suppressed_complementary",
                        "events_control": "suppressed_complementary",
                        "small_cell_suppressed": True,
                        "message_zh": "预先指定的阴性对照在加权后仍显著偏离无效值。",
                    },
                },
                {
                    "window": {"label": "late", "start_day": 15, "end_day": 90},
                    "risk_set": {
                        "n_at_risk": "120-124",
                        "n_at_risk_treated": "60-64",
                        "n_at_risk_control": "60-64",
                        "events": "suppressed_complementary",
                        "events_total": "suppressed_complementary",
                        "events_treated": "suppressed_complementary",
                        "events_control": "<5",
                        "sparse_risk_set_denominator": False,
                        "events_small_cell_suppressed": True,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "insufficient_events_inconclusive",
                        "residual_confounding_alert": False,
                        "events_treated": "suppressed_complementary",
                        "events_control": "<5",
                        "p_nco": None,
                        "small_cell_suppressed": True,
                    },
                },
            ],
            "negative_control_window_alerts": [
                {
                    "label": "early",
                    "start_day": 1,
                    "end_day": 14,
                    "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                    "estimate": 25.0 / 6.0,
                    "p_nco": 0.0002345,
                    "n_at_risk": "120-124",
                    "events": "suppressed_complementary",
                    "sparse_risk_set_denominator": False,
                }
            ],
        }
        stale_cached_dossier_html = (
            "<!doctype html><html><body><h1>LEGACY CACHED DOSSIER</h1>"
            "<p>early weighted_risk_control=0.1 estimate=4.167 p_nco=0.0002345 full_p=0.0005123</p>"
            "</body></html>"
        )

        def _seed_legacy_files():
            bench_path.write_text(json.dumps(copy.deepcopy(legacy_b9c52b3_json), ensure_ascii=False), encoding="utf-8")
            dossier_path.write_text(stale_cached_dossier_html, encoding="utf-8")

        def _collect_numbers(obj, path=""):
            found = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("start_day", "end_day", "t0_day", "main_outcome_window_days", "risk_set_coarsening_width", "null_value"):
                        continue
                    found.extend(_collect_numbers(v, f"{path}.{k}" if path else k))
            elif isinstance(obj, list):
                for idx, v in enumerate(obj):
                    found.extend(_collect_numbers(v, f"{path}[{idx}]"))
            elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
                found.append((path, obj))
            return found

        def _assert_clean_bench(label: str, parsed: dict):
            self.assertFalse(parsed["consistency_conclusion_allowed"], label)
            self.assertTrue(parsed["negative_control"]["residual_confounding_alert"], label)
            self.assertTrue(parsed["negative_control"]["risk_metrics_suppressed"], label)
            self.assertTrue(parsed["negative_control_windows"][0]["diagnostic"]["risk_metrics_suppressed"], label)
            self.assertTrue(parsed["negative_control_window_alerts"][0]["risk_metrics_suppressed"], label)
            nco_subtrees = {
                k: parsed.get(k)
                for k in (
                    "negative_control",
                    "negative_control_full_period",
                    "negative_control_windows",
                    "negative_control_window_alerts",
                )
            }
            leaked = _collect_numbers(nco_subtrees)
            self.assertEqual(leaked, [], f"{label} leaked numeric values: {leaked}")
            serialized = json.dumps(nco_subtrees)
            for tok in ("0.1", "0.1666", "0.4166", "4.166", "0.0002345", "0.0005123"):
                self.assertNotIn(tok, serialized, f"{label} leaked {tok}")

        def _assert_clean_html(label: str, html_text: str):
            self.assertNotIn("LEGACY CACHED DOSSIER", html_text, label)
            self.assertIn("NEGATIVE_CONTROL_BIAS_DETECTED", html_text, label)
            self.assertIn("小单元格互补遮蔽：精确风险与效应数值已隐去", html_text, label)
            for tok in ("weighted_risk_control=0.1", "4.167", "0.0002345", "0.0005123", "0.1666", "NaN", "undefined"):
                self.assertNotIn(tok, html_text, f"{label} leaked {tok}")

        mcp_headers = {"Authorization": "Bearer " + "m" * 40, "Accept": "application/json, text/event-stream"}

        def _mcp_call(req_id: int, tool_name: str, args: dict) -> dict:
            resp = self.client.post(
                "/mcp",
                headers=mcp_headers,
                json={"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": tool_name, "arguments": args}},
            )
            self.assertEqual(resp.status_code, 200, resp.text[:600])
            res = resp.json()["result"]
            self.assertFalse(res.get("isError"), res)
            return json.loads(res["content"][0]["text"])

        # Seed legacy disk artifacts WITHOUT calling POST /api/v1/tte/benchmark (zero replay!)
        # 1. Direct REST /runs/{run_id}/artifacts/benchmark_result.json & clinician_executive_dossier.html
        _seed_legacy_files()
        rest_bench = self.client.get(f"/runs/{rid}/artifacts/benchmark_result.json", headers=self.auth)
        self.assertEqual(rest_bench.status_code, 200)
        _assert_clean_bench("REST_artifact_benchmark_result", json.loads(rest_bench.content.decode("utf-8")))

        rest_dossier_art = self.client.get(f"/runs/{rid}/artifacts/clinician_executive_dossier.html", headers=self.auth)
        self.assertEqual(rest_dossier_art.status_code, 200)
        _assert_clean_html("REST_artifact_dossier", rest_dossier_art.content.decode("utf-8"))

        _seed_legacy_files()
        rest_alias_art = self.client.get(f"/runs/{rid}/artifacts/clinical_summary_report.html", headers=self.auth)
        self.assertEqual(rest_alias_art.status_code, 200)
        _assert_clean_html("REST_artifact_dossier_alias", rest_alias_art.content.decode("utf-8"))

        # Verify Scope-A manifest sha256/size_bytes match returned bytes 100%
        manifest = self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()
        by_name = {item["name"]: item for item in manifest["artifacts"]}
        self.assertEqual(by_name["benchmark_result.json"]["size_bytes"], len(rest_bench.content))
        self.assertEqual(by_name["benchmark_result.json"]["sha256"], hashlib.sha256(rest_bench.content).hexdigest())
        self.assertEqual(by_name["clinician_executive_dossier.html"]["size_bytes"], len(rest_dossier_art.content))
        self.assertEqual(by_name["clinician_executive_dossier.html"]["sha256"], hashlib.sha256(rest_dossier_art.content).hexdigest())

        # 2. Direct REST /api/v1/tte/runs/{run_id}/executive-dossier against fresh legacy cached files
        _seed_legacy_files()
        direct_exec = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
        self.assertEqual(direct_exec.status_code, 200)
        _assert_clean_html("REST_executive_dossier_endpoint", direct_exec.text)

        # 3. Direct MCP export_tte_artifact (json, text, base64_chunk) & read_tte_artifact alias before any replay
        _seed_legacy_files()
        exp_json = _mcp_call(1501, "export_tte_artifact", {"run_id": rid, "artifact_name": "benchmark_result.json", "mode": "json"})
        _assert_clean_bench("MCP_export_json", exp_json["json"])

        _seed_legacy_files()
        exp_text = _mcp_call(1502, "export_tte_artifact", {"run_id": rid, "artifact_name": "benchmark_result.json", "mode": "text"})
        _assert_clean_bench("MCP_export_text", json.loads(exp_text["text"]))

        _seed_legacy_files()
        chunks = []
        offset = 0
        last_chunk = None
        while True:
            last_chunk = _mcp_call(
                1503,
                "export_tte_artifact",
                {"run_id": rid, "artifact_name": "benchmark_result.json", "mode": "base64_chunk", "offset": offset, "limit": 16384},
            )
            chunks.append(base64.b64decode(last_chunk["data"]))
            if last_chunk["eof"]:
                break
            offset = last_chunk["next_offset"]
        raw_b64_bench = b"".join(chunks)
        self.assertEqual(len(raw_b64_bench), last_chunk["size_bytes"])
        self.assertEqual(hashlib.sha256(raw_b64_bench).hexdigest(), last_chunk["sha256"])
        _assert_clean_bench("MCP_export_base64_chunk", json.loads(raw_b64_bench.decode("utf-8")))

        _seed_legacy_files()
        read_chunks = []
        r_offset = 0
        while True:
            rc = _mcp_call(1504, "read_tte_artifact", {"run_id": rid, "name": "benchmark_result.json", "offset": r_offset, "limit": 16384})
            read_chunks.append(base64.b64decode(rc["data"]))
            if rc["next_offset"] >= rc["total_bytes"]:
                break
            r_offset = rc["next_offset"]
        raw_read_bench = b"".join(read_chunks)
        _assert_clean_bench("MCP_read_tte_artifact", json.loads(raw_read_bench.decode("utf-8")))

        # MCP export clinician_executive_dossier.html (text & base64_chunk) & read_tte_artifact alias
        _seed_legacy_files()
        exp_dossier_txt = _mcp_call(
            1505,
            "export_tte_artifact",
            {"run_id": rid, "artifact_name": "clinician_executive_dossier.html", "mode": "text"},
        )
        _assert_clean_html("MCP_export_dossier_text", exp_dossier_txt["text"])

        _seed_legacy_files()
        d_chunks = []
        d_off = 0
        d_last = None
        while True:
            d_last = _mcp_call(
                1506,
                "export_tte_artifact",
                {"run_id": rid, "artifact_name": "clinician_executive_dossier.html", "mode": "base64_chunk", "offset": d_off, "limit": 16384},
            )
            d_chunks.append(base64.b64decode(d_last["data"]))
            if d_last["eof"]:
                break
            d_off = d_last["next_offset"]
        raw_d_bytes = b"".join(d_chunks)
        self.assertEqual(len(raw_d_bytes), d_last["size_bytes"])
        self.assertEqual(hashlib.sha256(raw_d_bytes).hexdigest(), d_last["sha256"])
        _assert_clean_html("MCP_export_dossier_base64", raw_d_bytes.decode("utf-8"))

        mcp_manifest = _mcp_call(1507, "get_tte_artifact_manifest", {"run_id": rid})
        mcp_by_name = {item["name"]: item for item in mcp_manifest["artifacts"]}
        self.assertEqual(mcp_by_name["benchmark_result.json"]["sha256"], last_chunk["sha256"])
        self.assertEqual(mcp_by_name["benchmark_result.json"]["size_bytes"], last_chunk["size_bytes"])
        self.assertEqual(mcp_by_name["clinician_executive_dossier.html"]["sha256"], d_last["sha256"])
        self.assertEqual(mcp_by_name["clinician_executive_dossier.html"]["size_bytes"], d_last["size_bytes"])

        # 4. Read-only fallback: even when atomic write fails (simulated OSError), zero raw legacy bytes leak
        _seed_legacy_files()
        with mock.patch("emulatrx_preview.tte_runner._atomic_write_private_json", side_effect=PermissionError("read-only mount")):
            ro_manifest = self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth).json()
            ro_bench = self.client.get(f"/runs/{rid}/artifacts/benchmark_result.json", headers=self.auth)
            ro_dossier = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
            self.assertEqual(ro_bench.status_code, 200)
            self.assertEqual(ro_dossier.status_code, 200)
            _assert_clean_bench("ReadOnly_REST_bench", json.loads(ro_bench.content.decode("utf-8")))
            _assert_clean_html("ReadOnly_REST_dossier", ro_dossier.text)
            ro_by_name = {item["name"]: item for item in ro_manifest["artifacts"]}
            self.assertEqual(ro_by_name["benchmark_result.json"]["size_bytes"], len(ro_bench.content))
            self.assertEqual(ro_by_name["benchmark_result.json"]["sha256"], hashlib.sha256(ro_bench.content).hexdigest())
            self.assertEqual(ro_by_name["clinician_executive_dossier.html"]["size_bytes"], len(ro_dossier.text.encode("utf-8")))
            self.assertEqual(ro_by_name["clinician_executive_dossier.html"]["sha256"], hashlib.sha256(ro_dossier.text.encode("utf-8")).hexdigest())

    def test_syn_p01_16_corrupted_benchmark_json_and_dossier_rerender_failure_fail_closed(self):
        """Corrupted legacy benchmark_result.json or dossier re-render exceptions fail closed with zero raw-byte leakage."""
        import copy
        import pandas as pd
        from emulatrx_tte._common import ContractError

        rows = []
        for arm_idx, drug in ((1, "Linagliptin"), (0, "Glimepiride")):
            for i in range(60):
                rows.append({
                    "deid_patient_id": f"SYN_R6_FC_{arm_idx}_{i:03d}",
                    "initiated_drug": drug,
                    "age_years": 62.0 + (i % 10),
                    "female": int(i % 2 == 0),
                    "egfr_ml_min": 75.0 + (i % 8),
                    "hba1c_pct": 7.4 + 0.1 * (i % 5),
                    "prior_ascvd": int(i % 3 == 0),
                    "followup_months": 12.0 + float(i % 24),
                    "mace_outcome": "3P_MACE" if i < 18 else "Censored_Alive",
                })
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")

        up = self.client.post(
            "/api/sessions/upload",
            headers=self.auth,
            files={"file": ("syn_r6_fail_closed.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"user_note": ""},
        )
        self.assertEqual(up.status_code, 200, up.text)
        sid = up.json()["session_id"]
        sr = self.client.post(
            "/api/rcts/search",
            headers=self.auth,
            json={"session_id": sid, "project_mode": "user_cohort", "query": "NCT01243424"},
        )
        carolina_rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")
        mapping = {
            "id_column": "deid_patient_id",
            "study_title": "SYN Round-6 Fail-Closed Sanitization",
            "treatment_column": "initiated_drug",
            "comparator_value": "Glimepiride",
            "active_value": "Linagliptin",
            "time_column": "followup_months",
            "time_unit": "months",
            "outcome_column": "mace_outcome",
            "primary_event_values": ["3P_MACE"],
            "competing_event_values": [],
            "censor_values": ["Censored_Alive"],
            "covariate_columns": ["age_years", "female", "egfr_ml_min", "hba1c_pct", "prior_ascvd"],
            "eligibility_criteria": [],
            "horizon_days": [365, 730, 1095],
            "administrative_end_day": 1200,
            "weight_method": "overlap",
            "max_abs_smd": 0.10,
            "min_ess_ratio": 0.20,
            "positivity_epsilon": 0.01,
            "bootstrap_iterations": 20,
            "seed": 42,
        }
        run_resp = self.client.post(
            "/api/v1/tte/run",
            headers=self.auth,
            json={"project_mode": "user_cohort", "session_id": sid, "mapping": mapping, "target_rct": carolina_rct},
        )
        self.assertEqual(run_resp.status_code, 202, run_resp.text)
        finished = self._wait_dual_run(run_resp.json()["run_id"])
        self.assertEqual(finished["state"], "completed")
        rid = finished["run_id"]

        run_dirs = list(self.runs_dir.rglob(rid))
        run_dir = next(d for d in run_dirs if d.is_dir() and (d / "status.json").is_file())
        bench_path = run_dir / "benchmark_result.json"
        dossier_path = run_dir / "clinician_executive_dossier.html"
        alias_path = run_dir / "clinical_summary_report.html"

        legacy_b9c52b3_json = {
            "status": "benchmarked",
            "benchmarkable": True,
            "ipd_used": False,
            "consistency_conclusion_allowed": False,
            "overall_validity_flag": "high_residual_bias_risk",
            "window_level_residual_confounding_alert": True,
            "negative_control_any_alert": True,
            "negative_control": {
                "status": "evaluated",
                "residual_confounding_alert": True,
                "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "primary_estimand": "rr",
                "estimate": 3.0,
                "p_nco": 0.0005123,
                "weighted_risk_treated": 0.5,
                "weighted_risk_control": 10.0 / 60.0,
                "events_treated": "suppressed_complementary",
                "events_control": "suppressed_complementary",
                "small_cell_suppressed": True,
            },
            "negative_control_windows": [
                {
                    "window": {"label": "early", "start_day": 1, "end_day": 14},
                    "risk_set": {
                        "n_at_risk": "120-124",
                        "events": "suppressed_complementary",
                        "events_treated": "suppressed_complementary",
                        "events_control": "suppressed_complementary",
                        "events_small_cell_suppressed": True,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "evaluated",
                        "residual_confounding_alert": True,
                        "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                        "primary_estimand": "rr",
                        "estimate": 25.0 / 6.0,
                        "p_nco": 0.0002345,
                        "weighted_risk_treated": 25.0 / 60.0,
                        "weighted_risk_control": 0.1,
                        "events_treated": "suppressed_complementary",
                        "events_control": "suppressed_complementary",
                        "small_cell_suppressed": True,
                    },
                },
            ],
            "negative_control_window_alerts": [
                {
                    "label": "early",
                    "start_day": 1,
                    "end_day": 14,
                    "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                    "estimate": 25.0 / 6.0,
                    "p_nco": 0.0002345,
                    "n_at_risk": "120-124",
                    "events": "suppressed_complementary",
                }
            ],
        }
        stale_cached_html = (
            "<!doctype html><html><body><h1>STALE_RAW_DOSSIER_SENTINEL</h1>"
            "<p>weighted_risk_control=0.1 estimate=4.167 p_nco=0.0002345</p></body></html>"
        )
        forbidden_leaks = (
            "weighted_risk_control",
            "0.1666",
            "4.167",
            "0.0002345",
            "0.0005123",
            "STALE_RAW_DOSSIER_SENTINEL",
            "CORRUPT_TAIL_SENTINEL",
        )
        mcp_headers = {"Authorization": "Bearer " + "m" * 40, "Accept": "application/json, text/event-stream"}

        def _mcp_raw(req_id: int, tool_name: str, args: dict) -> dict:
            resp = self.client.post(
                "/mcp",
                headers=mcp_headers,
                json={"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": tool_name, "arguments": args}},
            )
            self.assertEqual(resp.status_code, 200, resp.text[:600])
            return resp.json()

        def _assert_no_leaks(label: str, text: str):
            for tok in forbidden_leaks:
                self.assertNotIn(tok, text, f"{label} leaked {tok!r} in error body: {text[:400]}")

        # Scenario A: Corrupted legacy benchmark_result.json (valid JSON prefix containing 0.1 + trailing garbage)
        corrupted_payload = json.dumps(copy.deepcopy(legacy_b9c52b3_json), ensure_ascii=False) + "\nCORRUPT_TAIL_SENTINEL{{{"
        bench_path.write_text(corrupted_payload, encoding="utf-8")
        dossier_path.write_text(stale_cached_html, encoding="utf-8")
        alias_path.write_text(stale_cached_html, encoding="utf-8")

        # Direct runner method must raise ARTIFACT_SANITIZATION_FAILED (never return raw_bytes)
        with self.assertRaises(ContractError) as direct_ctx:
            self.service.runner._read_sanitized_artifact_bytes(rid, bench_path, "benchmark_result.json")  # noqa: SLF001
        self.assertEqual(direct_ctx.exception.code, "ARTIFACT_SANITIZATION_FAILED")
        _assert_no_leaks("direct_read_sanitized_corrupt", str(direct_ctx.exception))

        # REST downloads (benchmark_result.json, clinician_executive_dossier.html, clinical_summary_report.html)
        for art_name in ("benchmark_result.json", "clinician_executive_dossier.html", "clinical_summary_report.html"):
            r = self.client.get(f"/runs/{rid}/artifacts/{art_name}", headers=self.auth)
            self.assertGreaterEqual(r.status_code, 400, f"REST artifact {art_name} must fail closed on corrupt JSON")
            _assert_no_leaks(f"REST_artifact_{art_name}_corrupt", r.text)

        # REST executive-dossier endpoint & manifest endpoint
        r_exec = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
        self.assertGreaterEqual(r_exec.status_code, 400)
        self.assertIn("ARTIFACT_SANITIZATION_FAILED", r_exec.text)
        _assert_no_leaks("REST_exec_dossier_corrupt", r_exec.text)

        r_man = self.client.get(f"/api/runs/{rid}/manifest", headers=self.auth)
        self.assertGreaterEqual(r_man.status_code, 400)
        self.assertIn("ARTIFACT_SANITIZATION_FAILED", r_man.text)
        _assert_no_leaks("REST_manifest_corrupt", r_man.text)

        # MCP export_tte_artifact (json, text, base64_chunk) & read_tte_artifact on benchmark_result.json and dossier
        for idx, (tool_name, args) in enumerate([
            ("export_tte_artifact", {"run_id": rid, "artifact_name": "benchmark_result.json", "mode": "json"}),
            ("export_tte_artifact", {"run_id": rid, "artifact_name": "benchmark_result.json", "mode": "text"}),
            ("export_tte_artifact", {"run_id": rid, "artifact_name": "benchmark_result.json", "mode": "base64_chunk", "offset": 0, "limit": 16384}),
            ("read_tte_artifact", {"run_id": rid, "name": "benchmark_result.json", "offset": 0, "limit": 16384}),
            ("export_tte_artifact", {"run_id": rid, "artifact_name": "clinician_executive_dossier.html", "mode": "text"}),
            ("export_tte_artifact", {"run_id": rid, "artifact_name": "clinical_summary_report.html", "mode": "base64_chunk", "offset": 0, "limit": 16384}),
            ("read_tte_artifact", {"run_id": rid, "name": "clinician_executive_dossier.html", "offset": 0, "limit": 16384}),
        ], start=1601):
            mcp_out = _mcp_raw(idx, tool_name, args)
            mcp_res = mcp_out.get("result") or {}
            self.assertTrue(mcp_res.get("isError") or "error" in mcp_out, f"MCP {tool_name}({args}) must fail closed: {mcp_out}")
            raw_txt = json.dumps(mcp_out, ensure_ascii=False)
            self.assertIn("ARTIFACT_SANITIZATION_FAILED", raw_txt)
            _assert_no_leaks(f"MCP_{tool_name}_{idx}_corrupt", raw_txt)

        # Scenario B: Valid legacy benchmark_result.json + stale cached dossier/alias HTML,
        # while dossier re-rendering raises ValueError, ContractError, or OSError.
        for exc_idx, exc_obj in enumerate([
            ValueError("synthetic render value error"),
            ContractError("INVALID_DOSSIER_FIELD_TYPE", "synthetic dossier contract error"),
            OSError("synthetic dossier read failure"),
        ], start=1):
            with self.subTest(render_exception=type(exc_obj).__name__):
                bench_path.write_text(json.dumps(copy.deepcopy(legacy_b9c52b3_json), ensure_ascii=False), encoding="utf-8")
                dossier_path.write_text(stale_cached_html, encoding="utf-8")
                alias_path.write_text(stale_cached_html, encoding="utf-8")
                with mock.patch("emulatrx_preview.tte_runner.render_executive_dossier_from_run_dir", side_effect=exc_obj):
                    for art_name in ("clinician_executive_dossier.html", "clinical_summary_report.html"):
                        r = self.client.get(f"/runs/{rid}/artifacts/{art_name}", headers=self.auth)
                        self.assertGreaterEqual(r.status_code, 400, f"REST {art_name} must fail closed on {exc_obj!r}")
                        _assert_no_leaks(f"REST_{art_name}_{type(exc_obj).__name__}", r.text)

                    r_exec = self.client.get(f"/api/v1/tte/runs/{rid}/executive-dossier", headers=self.auth)
                    self.assertGreaterEqual(r_exec.status_code, 400)
                    self.assertIn("ARTIFACT_SANITIZATION_FAILED", r_exec.text)
                    _assert_no_leaks(f"REST_exec_{type(exc_obj).__name__}", r_exec.text)

                    for sub_i, (tool_name, args) in enumerate([
                        ("export_tte_artifact", {"run_id": rid, "artifact_name": "clinician_executive_dossier.html", "mode": "text"}),
                        ("export_tte_artifact", {"run_id": rid, "artifact_name": "clinician_executive_dossier.html", "mode": "base64_chunk", "offset": 0, "limit": 16384}),
                        ("export_tte_artifact", {"run_id": rid, "artifact_name": "clinical_summary_report.html", "mode": "text"}),
                        ("read_tte_artifact", {"run_id": rid, "name": "clinician_executive_dossier.html", "offset": 0, "limit": 16384}),
                    ], start=1):
                        mcp_out = _mcp_raw(1650 + exc_idx * 10 + sub_i, tool_name, args)
                        mcp_res = mcp_out.get("result") or {}
                        self.assertTrue(mcp_res.get("isError") or "error" in mcp_out, f"MCP {tool_name} must fail closed: {mcp_out}")
                        raw_txt = json.dumps(mcp_out, ensure_ascii=False)
                        self.assertIn("ARTIFACT_SANITIZATION_FAILED", raw_txt)
                        _assert_no_leaks(f"MCP_{tool_name}_{type(exc_obj).__name__}", raw_txt)


if __name__ == "__main__":
    unittest.main()
