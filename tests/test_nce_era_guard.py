"""SYN-NCE-01..04: synthetic NCE/era diagnostic, gates, anti-whitewash and rollback."""

from __future__ import annotations

import base64
import copy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_tte.nce_era_guard import NceEraError, analyze_nce_era_guard, merge_nce_era_receipt


ROOT = Path(__file__).resolve().parents[1]


def example_c() -> dict:
    """400 deterministic SYN rows; integer-cell approximation to Issue #73 Example C."""
    groups = [("historical", 0, 30), ("concurrent", 0, 20),
              ("concurrent", 1, 15), ("historical", 1, 48)]
    rows = []
    for era, arm, events in groups:
        for i in range(100):
            rows.append({"subject_id": f"SYN-NCE-{len(rows):03d}", "calendar_era": era,
                         "treatment": arm, "outcome": int(i < events), "nce": 0,
                         "visit_interval_days": 30 if arm else 90,
                         "true_outcome": 0, "visit_detected_outcome": 0})
    # NCE exposed: 66/127 outcome events vs 47/273, giving RD≈0.347464 and z≈6.967.
    exposed = [i for i, row in enumerate(rows) if row["outcome"]][:66]
    exposed += [i for i, row in enumerate(rows) if not row["outcome"]][:61]
    for i in exposed:
        rows[i]["nce"] = 1
        rows[i]["nce_exposure_day"] = -30
    for arm in (0, 1):
        arm_rows = [row for row in rows if row["treatment"] == arm]
        for i, row in enumerate(arm_rows):
            row["true_outcome"] = int(i < (40 if arm == 0 else 34))
            row["visit_detected_outcome"] = int(i < (31 if arm == 0 else 42))
            if row["visit_detected_outcome"]:
                row["detection_delay_days"] = 50.738 if arm == 0 else 15.063
    return {
        "project_mode": "synthetic_only",
        "protocol": {"t0_day": 0, "nce_window": {"start_day": -90, "end_day": -1},
                     "nce_exclusion_rationale": "The pre-baseline exposure has no direct biological path to this outcome.",
                     "alert_thresholds": {"nce_alpha": 0.05, "max_abs_nce_rd": 0.1,
                                          "max_visit_rate_ratio": 1.5}},
        "rows": rows,
    }


class NceEraGuardTests(unittest.TestCase):
    def test_syn_nce_01_example_c_and_independent_artifact(self):
        report = analyze_nce_era_guard(example_c())
        self.assertEqual(report["n"], 400)
        self.assertAlmostEqual(report["nce_association"]["rd_nce"], 0.347464, delta=0.0001)
        self.assertAlmostEqual(report["nce_association"]["z_statistic"], 6.967, delta=0.002)
        self.assertTrue(report["nce_association"]["residual_confounding_alert"])
        self.assertEqual(report["assessment"]["visit_rate_ratio"], 3.0)
        arms = report["assessment"]["arms"]
        self.assertAlmostEqual(arms["treated"]["mean_detection_delay_days"], 15.063)
        self.assertAlmostEqual(arms["control"]["mean_detection_delay_days"], 50.738)
        self.assertAlmostEqual(report["assessment"]["true_risk_difference"], -0.028380, delta=0.002)
        self.assertAlmostEqual(report["assessment"]["visit_detected_risk_difference"], 0.054189, delta=0.001)
        self.assertAlmostEqual(report["calendar_era"]["naive_historical_rr"], 0.50)
        self.assertAlmostEqual(report["calendar_era"]["concurrent_rr"], 0.75)
        self.assertFalse(report["causal_effect_adjustment_applied"])
        prior = {"negative_control_full_period": {"residual_confounding_alert": True},
                 "negative_control_window_alerts": [{"label": "short"}], "consistency_conclusion_allowed": True}
        merged = merge_nce_era_receipt(prior, report)
        self.assertTrue(merged["negative_control_full_period"]["residual_confounding_alert"])
        self.assertEqual(merged["negative_control_window_alerts"], [{"label": "short"}])
        self.assertFalse(merged["consistency_conclusion_allowed"])
        from emulatrx_tte.executive_dossier import _render_chapter3_benchmark_html
        html = _render_chapter3_benchmark_html(
            {"status": "nce_era_only", "ipd_used": False, "nce_era_guard": report},
            gate_passed=True, nco_alert=True,
        )
        self.assertIn('data-nce-era-guard="1"', html)
        self.assertIn("0.500", html)

    def test_syn_nce_02_no_alert_notice_and_sparse_mask(self):
        payload = example_c()
        rows = payload["rows"]
        for row in rows:
            row["visit_interval_days"] = 30
            row["nce"] = 0
            row.pop("nce_exposure_day", None)
        # Within both outcome classes, split NCE evenly enough to remove association.
        for outcome in (0, 1):
            selected = [r for r in rows if r["outcome"] == outcome]
            for row in selected[:len(selected)//2]:
                row["nce"] = 1
                row["nce_exposure_day"] = -30
        report = analyze_nce_era_guard(payload)
        self.assertEqual(report["assessment"]["visit_rate_ratio"], 1.0)
        self.assertFalse(report["alert"])
        self.assertTrue(report["no_alert_not_no_bias"])
        self.assertIn("无告警不等于无偏", report["notice_zh"])
        for row in rows:
            if row["calendar_era"] == "concurrent" and row["treatment"] == 1:
                row["outcome"] = int(row["subject_id"].endswith(("200", "201", "202", "203")))
        sparse = analyze_nce_era_guard(payload)
        concurrent = sparse["calendar_era"]["strata"][1]
        self.assertEqual(concurrent["label"], "稀疏无结论")
        self.assertEqual(concurrent["cells"]["treated"]["events"], "<5 masked")
        self.assertIsNone(concurrent["cells"]["control"]["risk"])
        self.assertIsNone(sparse["calendar_era"]["concurrent_rr"])

    def test_syn_nce_03_invalid_inputs_and_collinearity(self):
        base = example_c()
        cases = [
            (lambda p: p["rows"][0].update(nce=1, nce_exposure_day=1), "NCE_POST_BASELINE_EXPOSURE"),
            (lambda p: p["protocol"].update(nce_exclusion_rationale=" "), "NCE_EXCLUSION_RATIONALE_REQUIRED"),
            (lambda p: p["protocol"]["alert_thresholds"].pop("nce_alpha"), "NCE_ERA_THRESHOLDS_REQUIRED"),
            (lambda p: p["rows"][0].update(subject_id="PAT-001"), "NCE_ERA_SYNTHETIC_ONLY"),
            (lambda p: p.update(project_mode="user_cohort"), "NCE_ERA_SYNTHETIC_ONLY"),
            (lambda p: p["protocol"].pop("nce_window"), "NCE_PREBASELINE_WINDOW_REQUIRED"),
        ]
        for mutate, code in cases:
            with self.subTest(code=code):
                payload = copy.deepcopy(base)
                mutate(payload)
                with self.assertRaises(NceEraError) as cm:
                    analyze_nce_era_guard(payload)
                self.assertEqual(cm.exception.code, code)
                self.assertEqual(cm.exception.exit_code, 2)
        collinear = copy.deepcopy(base)
        for row in collinear["rows"]:
            if row["calendar_era"] == "concurrent":
                row["treatment"] = 1
        with self.assertRaises(NceEraError) as cm:
            analyze_nce_era_guard(collinear)
        self.assertEqual(cm.exception.code, "NCE_ERA_POSITIVITY_COLLINEAR")
        self.assertEqual(cm.exception.exit_code, 3)
        self.assertEqual(cm.exception.diagnostic["concurrent_control_n"], 0)
        red = analyze_nce_era_guard(base)
        second = {"status": "benchmarked", "ipd_used": False, "consistency_conclusion_allowed": True}
        merge_nce_era_receipt(second, red)
        self.assertFalse(second["consistency_conclusion_allowed"])
        self.assertTrue(second["nce_era_alert_preserved"])

    def test_syn_nce_03_persisted_second_benchmark_cannot_whitewash(self):
        from emulatrx_preview.tte_runner import TTERunner

        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp))
            run_id, run_dir = runner._allocate_run_dir(runner._namespace())
            (run_dir / "status.json").write_text(json.dumps({
                "run_id": run_id, "state": "completed", "kind": "synthetic_tte",
                "project_mode": "synthetic_only", "gate_status": "passed",
            }))
            first = {"status": "benchmarked", "ipd_used": False, "consistency_conclusion_allowed": False,
                     "negative_control_full_period": {"residual_confounding_alert": True},
                     "negative_control": {"residual_confounding_alert": True}}
            runner.record_benchmark_artifact(run_id, first)
            runner.record_nce_era_artifact(run_id, analyze_nce_era_guard(example_c()))
            second = {"status": "benchmarked", "ipd_used": False, "consistency_conclusion_allowed": True}
            runner.record_benchmark_artifact(run_id, second)
            stored = json.loads((run_dir / "benchmark_result.json").read_text())
            self.assertTrue(stored["nce_era_guard"]["alert"])
            self.assertTrue(stored["negative_control_full_period"]["residual_confounding_alert"])
            self.assertFalse(stored["consistency_conclusion_allowed"])
            self.assertIn("nce_era_guard.json", runner.artifacts(run_id))
            with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_NCE_ERA_GUARD": "0"}):
                from emulatrx_tte._common import ContractError
                self.assertNotIn("nce_era_guard.json", runner.artifacts(run_id))
                self.assertIn("benchmark_result.json", runner.artifacts(run_id))
                with self.assertRaises(ContractError) as cm:
                    runner.artifact_path(run_id, "nce_era_guard.json")
                self.assertEqual(cm.exception.code, "NCE_ERA_GUARD_DISABLED")

    def test_syn_nce_03_run_binding_rejects_unmatched_subjects(self):
        from emulatrx_preview.wizard_benchmark import execute_rest_nce_era_guard

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "screen").mkdir()
            base = example_c()
            lines = ["synthetic_case_id,treatment_idx,event_code"]
            for i, row in enumerate(base["rows"]):
                arm = 1 - row["treatment"] if i == 0 else row["treatment"]
                lines.append(f"{row['subject_id']},{arm},{row['outcome']}")
            (root / "screen" / "eligible_cohort.csv").write_text("\n".join(lines) + "\n")

            class LockedRun:
                def get(self, _run_id):
                    return {"project_mode": "synthetic_only", "kind": "synthetic_tte"}

                def _path(self, _run_id):
                    return root

                def _assert_run_artifact_contained(self, _root, path):
                    return path

            payload = base
            payload["run_id"] = "a" * 32
            with self.assertRaises(NceEraError) as cm:
                execute_rest_nce_era_guard(payload, LockedRun())
            self.assertEqual(cm.exception.code, "NCE_ERA_RUN_COHORT_MISMATCH")

    def test_syn_nce_04_cli_rollback(self):
        from emulatrx_tte.benchmarking import is_benchmarking_enabled
        from emulatrx_preview.wizard_benchmark import _preserve_prior_red_nco_alert
        benchmark_on = is_benchmarking_enabled()
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_NCE_ERA_GUARD": "0"}):
            self.assertEqual(is_benchmarking_enabled(), benchmark_on)
            nco = _preserve_prior_red_nco_alert(
                {"status": "benchmarked", "ipd_used": False, "consistency_conclusion_allowed": True},
                {"negative_control": {"residual_confounding_alert": True}}, nco_requested=False,
            )
            self.assertTrue(nco["negative_control_any_alert"])
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.json"
            target = Path(tmp) / "receipt.json"
            source.write_text(json.dumps(example_c()), encoding="utf-8")
            command = [sys.executable, "-m", "emulatrx_tte", "nce-era-guard", "--input", str(source), "--out", str(target)]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(target.read_text())["n"], 400)
            target.unlink()
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30,
                                    env={**os.environ, "EMULATRX_ENABLE_NCE_ERA_GUARD": "0"})
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stderr)["error_code"], "NCE_ERA_GUARD_DISABLED")
            self.assertFalse(target.exists())


class NceEraRestTests(unittest.TestCase):
    def test_syn_nce_03_csrf_scope_and_04_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "web").write_text("w" * 40)
            (root / "mcp").write_text("m" * 40)
            env = {"EMULATRX_RUNS_DIR": str(root / "runs"),
                   "EMULATRX_WEB_PASSWORD_FILE": str(root / "web"),
                   "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp"),
                   "EMULATRX_ALLOWED_HOSTS": "testserver",
                   "EMULATRX_CODE_COMMIT": "c" * 40, "EMULATRX_CODE_DIRTY": "false"}
            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app
                service = importlib.reload(app)
                auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
                with TestClient(service.app) as client:
                    bad_origin = client.post("/api/v1/tte/nce-era-guard", headers={**auth, "Origin": "https://evil.example"}, json=example_c())
                    self.assertEqual(bad_origin.status_code, 403)
                    bad_scope = example_c()
                    bad_scope["rows"][0]["subject_id"] = "PAT-001"
                    response = client.post("/api/v1/tte/nce-era-guard", headers=auth, json=bad_scope)
                    self.assertEqual(response.status_code, 403)
                    self.assertEqual(response.json()["error_code"], "NCE_ERA_SYNTHETIC_ONLY")
                    with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_NCE_ERA_GUARD": "0"}):
                        off = client.post("/api/v1/tte/nce-era-guard", headers=auth, json=example_c())
                        self.assertEqual(off.status_code, 503)
                        self.assertEqual(off.json()["error_code"], "NCE_ERA_GUARD_DISABLED")
                    good = client.post("/api/v1/tte/nce-era-guard", headers=auth, json=example_c())
                    self.assertEqual(good.status_code, 200, good.text)
                    self.assertTrue(good.json()["alert"])
                    mcp_auth = {"Authorization": "Bearer " + "m" * 40,
                                "Accept": "application/json, text/event-stream"}
                    listed = client.post("/mcp", headers=mcp_auth, json={
                        "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).json()
                    self.assertIn("analyze_synthetic_nce_era_guard",
                                  {tool["name"] for tool in listed["result"]["tools"]})
                    resources = client.post("/mcp", headers=mcp_auth, json={
                        "jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": {}}).json()
                    self.assertIn("emulatrx://schemas/tte-nce-era-v1",
                                  {item["uri"] for item in resources["result"]["resources"]})
                    called = client.post("/mcp", headers=mcp_auth, json={
                        "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                            "name": "analyze_synthetic_nce_era_guard",
                            "arguments": {"protocol": example_c()["protocol"], "rows": example_c()["rows"]}}}).json()
                    self.assertIn('"n": 400', called["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
