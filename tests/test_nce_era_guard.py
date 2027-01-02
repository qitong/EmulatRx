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

    def test_syn_nce_02_cross_era_complementary_mask_reviewer_repro(self):
        payload = example_c()
        rows = []
        for era, arm, total, events in (("historical", 0, 100, 30), ("historical", 1, 100, 48),
                                         ("concurrent", 0, 20, 1), ("concurrent", 1, 3, 2)):
            for index in range(total):
                exposed = len(rows) % 2 == 0
                row = {"subject_id": f"SYN-REPRO-{len(rows)}", "calendar_era": era, "treatment": arm,
                       "outcome": int(index < events), "nce": int(exposed),
                       "visit_interval_days": 30 if arm else 90,
                       "true_outcome": int(index < events), "visit_detected_outcome": 0}
                if exposed:
                    row["nce_exposure_day"] = -30
                rows.append(row)
        payload["rows"] = rows
        receipt = analyze_nce_era_guard(payload)
        self.assertTrue(receipt["small_cell_masked"])
        self.assertEqual(receipt["n"], "<5 masked")
        for stratum in receipt["calendar_era"]["strata"]:
            self.assertEqual(stratum["label"], "稀疏无结论")
            for cell in stratum["cells"].values():
                self.assertEqual(cell["n"], "<5 masked")
                self.assertEqual(cell["events"], "<5 masked")
                self.assertIsNone(cell["risk"])
        for arm in receipt["assessment"]["arms"].values():
            self.assertEqual(arm["n"], "<5 masked")
            self.assertTrue(all(value is None for key, value in arm.items() if key != "n"))
        self.assertIsNone(receipt["nce_association"]["rd_nce"])
        self.assertIsNone(receipt["nce_association"]["standard_error"])
        self.assertIsNone(receipt["nce_association"]["nce_exposed_n"])
        self.assertIsNone(receipt["assessment"]["true_risk_difference"])
        self.assertIsNone(receipt["assessment"]["visit_detected_risk_difference"])

    def test_syn_nce_02_small_nonevent_complement_and_nce_margin_mask(self):
        payload = example_c()
        for row in payload["rows"]:
            if row["calendar_era"] == "concurrent":
                row["outcome"] = int(int(row["subject_id"].rsplit("-", 1)[1]) % 100 <
                                     (19 if row["treatment"] == 0 else 18))
        # Keep only 20 subjects in each concurrent arm: 19/20 and 18/20.
        payload["rows"] = [row for row in payload["rows"] if row["calendar_era"] == "historical" or
                           int(row["subject_id"].rsplit("-", 1)[1]) % 100 < 20]
        complement = analyze_nce_era_guard(payload)
        self.assertTrue(complement["small_cell_masked"])
        self.assertEqual(complement["n"], "<5 masked")
        self.assertTrue(all(cell["events"] == "<5 masked" and cell["n"] == "<5 masked"
                            for era in complement["calendar_era"]["strata"] for cell in era["cells"].values()))
        self.assertIsNone(complement["nce_association"]["rd_nce"])
        payload = example_c()
        for row in payload["rows"]:
            row["nce"] = 0
            row.pop("nce_exposure_day", None)
        for row in payload["rows"][:3]:
            row["nce"] = 1
            row["nce_exposure_day"] = -30
        margin = analyze_nce_era_guard(payload)
        self.assertTrue(margin["small_cell_masked"])
        self.assertEqual(margin["n"], "<5 masked")
        self.assertIsNone(margin["nce_association"]["nce_exposed_n"])
        self.assertIsNone(margin["nce_association"]["nce_unexposed_n"])
        self.assertIsNone(margin["nce_association"]["rd_nce"])
        self.assertIsNone(margin["nce_association"]["standard_error"])
        self.assertTrue(all(cell["events"] == "<5 masked" and cell["n"] == "<5 masked"
                            for era in margin["calendar_era"]["strata"] for cell in era["cells"].values()))
        self.assertTrue(all(arm["n"] == "<5 masked" and arm["true_risk"] is None
                            for arm in margin["assessment"]["arms"].values()))

    def test_syn_nce_03_dossier_nce_and_nco_banners_are_independent(self):
        from emulatrx_tte.executive_dossier import render_executive_dossier_from_run_dir
        red_nce = analyze_nce_era_guard(example_c())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = json.loads((ROOT / "examples/tte_preview_v1.json").read_text())
            (root / "normalized_protocol.json").write_text(json.dumps(protocol))
            (root / "status.json").write_text(json.dumps({
                "state": "completed", "kind": "synthetic_tte", "project_mode": "synthetic_only"}))
            (root / "nce_era_guard.json").write_text(json.dumps(red_nce))
            clean_nco = {"residual_confounding_alert": False}
            benchmark = {"status": "benchmarked", "ipd_used": False, "negative_control": clean_nco,
                         "negative_control_any_alert": False, "overall_validity_flag": "high_residual_bias_risk",
                         "consistency_conclusion_allowed": True}
            (root / "benchmark_result.json").write_text(json.dumps(benchmark))
            only_nce = render_executive_dossier_from_run_dir(root)
            html = only_nce["html"]
            self.assertFalse(only_nce["nco_alert"])
            self.assertIn('data-banner="nce-era-diagnostic-alert"', html)
            self.assertNotIn('data-banner="negative-control-bias-alert"', html)
            self.assertNotIn("NEGATIVE_CONTROL_BIAS_DETECTED", html)
            self.assertNotIn('class="badge badge-proximity"', html)
            self.assertIn('class="badge badge-revoked"', html)
            benchmark["negative_control"] = {"residual_confounding_alert": True}
            (root / "benchmark_result.json").write_text(json.dumps(benchmark))
            both = render_executive_dossier_from_run_dir(root)
            self.assertTrue(both["nco_alert"])
            self.assertIn('data-banner="negative-control-bias-alert"', both["html"])
            self.assertIn('data-banner="nce-era-diagnostic-alert"', both["html"])

    def test_syn_nce_03_perfect_separation_and_extreme_visit_ratio(self):
        payload = example_c()
        for row in payload["rows"]:
            row["outcome"] = row["nce"]
            row["visit_interval_days"] = 1e15 if row["treatment"] else 1.0
        receipt = analyze_nce_era_guard(payload)
        self.assertTrue(receipt["nce_association"]["residual_confounding_alert"])
        self.assertTrue(receipt["assessment"]["visit_rate_alert"])
        self.assertTrue(receipt["alert"])
        for row, original in zip(payload["rows"], example_c()["rows"]):
            row["outcome"] = original["outcome"]
        receipt = analyze_nce_era_guard(payload)
        self.assertGreater(receipt["assessment"]["visit_rate_ratio"], 0)
        self.assertLess(receipt["assessment"]["visit_rate_ratio"], 1e-12)
        for row in payload["rows"]:
            row["visit_interval_days"] = 1e-300 if row["treatment"] else 1e300
        self.assertTrue(analyze_nce_era_guard(payload)["assessment"]["visit_rate_alert"])

    def test_syn_nce_03_json_schema_matches_optional_row_values(self):
        from jsonschema import Draft202012Validator
        schema = json.loads((ROOT / "schemas/tte-nce-era-v1.schema.json").read_text())
        validator = Draft202012Validator(schema)
        payload = example_c()
        unexposed = next(row for row in payload["rows"] if row["nce"] == 0)
        unexposed["nce_exposure_day"] = None
        self.assertFalse(list(validator.iter_errors(payload)))
        undetected = next(row for row in payload["rows"] if not row["visit_detected_outcome"])
        undetected["detection_delay_days"] = 999.0
        self.assertTrue(list(validator.iter_errors(payload)))
        with self.assertRaises(NceEraError) as cm:
            analyze_nce_era_guard(payload)
        self.assertEqual(cm.exception.code, "NCE_ERA_DETECTION_DELAY_WITHOUT_EVENT")

    def test_syn_nce_03_invalid_inputs_and_collinearity(self):
        base = example_c()
        cases = [
            (lambda p: p["rows"][0].update(nce=1, nce_exposure_day=1), "NCE_POST_BASELINE_EXPOSURE"),
            (lambda p: p["protocol"].update(nce_exclusion_rationale=" "), "NCE_EXCLUSION_RATIONALE_REQUIRED"),
            (lambda p: p["protocol"]["alert_thresholds"].pop("nce_alpha"), "NCE_ERA_THRESHOLDS_REQUIRED"),
            (lambda p: p["rows"][0].update(subject_id="PAT-001"), "NCE_ERA_SYNTHETIC_ONLY"),
            (lambda p: p.update(project_mode="user_cohort"), "NCE_ERA_SYNTHETIC_ONLY"),
            (lambda p: p["protocol"].pop("nce_window"), "NCE_PREBASELINE_WINDOW_REQUIRED"),
            (lambda p: p["rows"][100].update(detection_delay_days=999.0, visit_detected_outcome=0), "NCE_ERA_DETECTION_DELAY_WITHOUT_EVENT"),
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

    def test_syn_nce_03_clean_nco_red_nce_clean_benchmark_and_axis_union(self):
        from emulatrx_preview.tte_runner import TTERunner
        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp))
            run_id, run_dir = runner._allocate_run_dir(runner._namespace())
            (run_dir / "status.json").write_text(json.dumps({
                "run_id": run_id, "state": "completed", "kind": "synthetic_tte", "project_mode": "synthetic_only"}))
            clean_nco = {"residual_confounding_alert": False}
            runner.record_benchmark_artifact(run_id, {"status": "benchmarked", "ipd_used": False,
                "negative_control": clean_nco, "negative_control_any_alert": False,
                "consistency_conclusion_allowed": True})
            first = analyze_nce_era_guard(example_c())
            runner.record_nce_era_artifact(run_id, first)
            runner.record_benchmark_artifact(run_id, {"status": "benchmarked", "ipd_used": False,
                "negative_control": clean_nco, "negative_control_any_alert": False,
                "consistency_conclusion_allowed": True})
            stored = json.loads((run_dir / "benchmark_result.json").read_text())
            self.assertFalse(stored["negative_control_any_alert"])
            self.assertNotIn("negative_control_alert_sources", stored)
            self.assertNotEqual(stored.get("overall_validity_flag"), "high_residual_bias_risk")
            self.assertTrue(stored["nce_era_guard"]["alert"])
            self.assertTrue(stored["nce_era_alert_preserved"])
            self.assertFalse(stored["consistency_conclusion_allowed"])
            self.assertFalse(stored["benchmark_badges_enabled"])
            second = copy.deepcopy(first)
            second["alert_codes"] = ["VISIT_RATE_ASYMMETRY_ALERT"]
            second["nce_association"]["residual_confounding_alert"] = False
            merged = runner.record_nce_era_artifact(run_id, second)
            self.assertEqual(set(merged["alert_codes"]), {
                "NCE_RESIDUAL_CONFOUNDING_ALERT", "VISIT_RATE_ASYMMETRY_ALERT"})
            self.assertTrue(merged["prior_nce_era_alert_preserved"])

    def test_syn_nce_03_gate_order_before_runner_and_io(self):
        from emulatrx_preview.wizard_benchmark import execute_rest_nce_era_guard
        class NoRunnerCalls:
            def get(self, _run_id):
                raise AssertionError("runner.get must not be called")
        payload = example_c()
        payload["run_id"] = "a" * 32
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_NCE_ERA_GUARD": "0"}):
            with self.assertRaises(NceEraError) as cm:
                execute_rest_nce_era_guard(payload, NoRunnerCalls())
            self.assertEqual(cm.exception.code, "NCE_ERA_GUARD_DISABLED")
        payload["project_mode"] = "user_cohort"
        with self.assertRaises(NceEraError) as cm:
            execute_rest_nce_era_guard(payload, NoRunnerCalls())
        self.assertEqual(cm.exception.code, "NCE_ERA_SYNTHETIC_ONLY")

    def test_syn_nce_03_browser_banner_is_nce_specific(self):
        script = r'''
const fs=require('fs'),vm=require('vm');
const ctx={safeRecordHref:x=>x,escHtml:x=>String(x??'')};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync('emulatrx_preview/wizard_benchmark_ui.js','utf8'),ctx);
const report={status:'benchmarked',effect_comparison:{rwd:{point_estimate:1},rct:{point_estimate:1,ci_lower:0.8,ci_upper:1.2}},negative_control:{residual_confounding_alert:false},negative_control_any_alert:false,nce_era_guard:{alert:true,notice_zh:'诊断告警'},consistency_conclusion_allowed:false};
const html=ctx.renderWizardBenchmarkOutcome(report,{httpOk:true});
if (html.includes('data-nco-bias-alert="1"') || html.includes('NEGATIVE_CONTROL_BIAS_DETECTED') || !html.includes('data-badge-invalidated="nce_bias"')) process.exit(1);
'''
        result = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_syn_nce_04_web_panel_and_dossier_rollback(self):
        from emulatrx_preview.dualmode_views import workbench_home_view
        from emulatrx_tte.executive_dossier import render_executive_dossier_from_run_dir
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = json.loads((ROOT / "examples/tte_preview_v1.json").read_text())
            (root / "normalized_protocol.json").write_text(json.dumps(protocol))
            (root / "status.json").write_text(json.dumps({
                "state": "completed", "kind": "synthetic_tte", "project_mode": "synthetic_only"}))
            (root / "nce_era_guard.json").write_text(json.dumps(analyze_nce_era_guard(example_c())))
            self.assertIn('<details id="step5-nce-era-panel"', workbench_home_view())
            self.assertIn('data-nce-era-guard="1"', render_executive_dossier_from_run_dir(root)["html"])
            with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_NCE_ERA_GUARD": "0"}):
                self.assertNotIn('<details id="step5-nce-era-panel"', workbench_home_view())
                self.assertNotIn('data-nce-era-guard="1"', render_executive_dossier_from_run_dir(root)["html"])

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
            source.unlink()
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30,
                                    env={**os.environ, "EMULATRX_ENABLE_NCE_ERA_GUARD": "0"})
            self.assertEqual(json.loads(result.stderr)["error_code"], "NCE_ERA_GUARD_DISABLED")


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
                        bootstrap = client.get("/api/workbench/bootstrap", headers=auth)
                        self.assertFalse(bootstrap.json()["nce_era_enabled"])
                        off = client.post("/api/v1/tte/nce-era-guard", headers=auth, json=example_c())
                        self.assertEqual(off.status_code, 503)
                        self.assertEqual(off.json()["error_code"], "NCE_ERA_GUARD_DISABLED")
                    self.assertTrue(client.get("/api/workbench/bootstrap", headers=auth).json()["nce_era_enabled"])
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
                    with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_NCE_ERA_GUARD": "0"}):
                        disabled_mcp = client.post("/mcp", headers=mcp_auth, json={
                            "jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                                "name": "analyze_synthetic_nce_era_guard",
                                "arguments": {"protocol": example_c()["protocol"], "rows": example_c()["rows"],
                                              "run_id": "a" * 32}}}).json()
                        self.assertIn("NCE_ERA_GUARD_DISABLED", json.dumps(disabled_mcp))


if __name__ == "__main__":
    unittest.main()
