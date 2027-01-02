"""SYN-NCO-TIME-01..03: prespecified NCO risk-window receipts and fail-closed gates."""

from __future__ import annotations

import copy
import json
import unittest

import numpy as np
import pandas as pd

from emulatrx_tte._common import ContractError
from emulatrx_preview.nco_time import evaluate_prespecified_nco_windows


def _synthetic_rows() -> pd.DataFrame:
    # Same true NCO event totals in both arms. Treatment changes detection timing,
    # not the underlying NCO event: short and long observed windows differ.
    rows = []
    for arm in (0, 1):
        for i in range(60):
            event = int(i < 24)
            if event:
                day = 14 if (i < (18 if arm == 0 else 6)) else 15
            else:
                day = 90
            rows.append({"synthetic_case_id": f"SYN-NCO-{arm}-{i:03d}",
                         "treatment": arm, "nco": event, "nco_day": day})
    return pd.DataFrame(rows)


def _run_record() -> dict:
    return {
        "run_id": "a" * 32,
        "gate_status": "passed",
        "ingest_manifest": {"input_sha256": "b" * 64},
        "normalized_protocol": {
            "time_zero": {"landmark_day": 0},
            "followup": {"horizon_days": [90]},
        },
    }


def _base_report() -> dict:
    return {
        "status": "benchmarked", "effect_comparison": {"effect_scale": "hr"},
        "consistency_conclusion_allowed": True,
        "overall_validity_flag": "numerical_proximity_only", "ipd_used": False,
        "negative_control": {"status": "evaluated", "residual_confounding_alert": False},
    }


def _request(windows=None) -> dict:
    return {
        "negative_control_outcome_col": "nco",
        "negative_control_time_col": "nco_day",
        "negative_control_t0_day": 0,
        "negative_control_risk_windows": windows if windows is not None else [
            {"label": "short", "start_day": 1, "end_day": 14},
            {"label": "long", "start_day": 15, "end_day": 90},
        ],
    }


class NcoTimeWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cohort = _synthetic_rows()
        self.weights = np.ones(len(self.cohort))

    def _evaluate(self, payload=None, *, cohort=None, base=None):
        return evaluate_prespecified_nco_windows(
            payload or _request(), _run_record(), cohort if cohort is not None else self.cohort,
            self.weights, "treatment", None, base or _base_report(),
        )

    def test_syn_nco_time_01_two_windows_receipts_and_no_positive_badge(self):
        self.assertEqual(self.cohort.groupby("treatment")["nco"].sum().tolist(), [24, 24])
        report = self._evaluate()
        receipt = report["negative_control_time_receipt"]
        self.assertEqual(receipt["treatment_col"], "treatment")
        self.assertEqual(receipt["negative_control_outcome_col"], "nco")
        self.assertEqual(receipt["negative_control_time_col"], "nco_day")
        self.assertEqual(receipt["t0_day"], 0)
        self.assertEqual(receipt["main_outcome_window_days"], [1, 90])
        self.assertRegex(receipt["run_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(len(report["negative_control_windows"]), 2)
        self.assertEqual([w["window"]["label"] for w in report["negative_control_windows"]], ["short", "long"])
        self.assertFalse(report["consistency_conclusion_allowed"])
        self.assertEqual(report["negative_control_window_comparability"], "incomparable")
        self.assertIn("时间窗不可比", report["negative_control_window_message_zh"])
        self.assertNotEqual(report["negative_control_windows"][0]["diagnostic"]["events_treated"],
                            report["negative_control_windows"][1]["diagnostic"]["events_treated"])
        self.assertEqual(json.dumps(report, sort_keys=True), json.dumps(self._evaluate(), sort_keys=True))

    def test_syn_nco_time_02_boundary_sparse_and_matching_warning(self):
        report = self._evaluate()
        short, long = report["negative_control_windows"]
        self.assertEqual((short["diagnostic"]["events_treated"], short["diagnostic"]["events_control"]), (6, 18))
        self.assertEqual((long["diagnostic"]["events_treated"], long["diagnostic"]["events_control"]), (18, 6))

        sparse = self._synthetic_sparse()
        sparse_result = self._evaluate(cohort=sparse)
        self.assertEqual(sparse_result["negative_control_windows"][0]["diagnostic"]["status"],
                         "insufficient_events_inconclusive")
        self.assertFalse(sparse_result["consistency_conclusion_allowed"])

        matched = self._evaluate(payload=_request([{"label": "full", "start_day": 1, "end_day": 90}]))
        self.assertEqual(matched["negative_control_window_comparability"], "comparable")
        self.assertIn("不证明无未测残余偏倚", matched["negative_control_window_message_zh"])

    def _synthetic_sparse(self):
        frame = self.cohort.copy()
        frame.loc[(frame.treatment == 1) & (frame.nco_day == 14), "nco"] = 0
        return frame

    def test_syn_nco_time_03_invalid_windows_time_and_red_preservation(self):
        invalid = [
            ({"negative_control_risk_windows": None}, "NCO_RISK_WINDOWS_REQUIRED"),
            ({"negative_control_time_col": None}, "NCO_TIME_COLUMN_REQUIRED"),
            ({"negative_control_t0_day": 1}, "NCO_T0_MISMATCH"),
            ({"negative_control_risk_windows": [{"label": "late", "start_day": 15, "end_day": 91}]}, "NCO_WINDOW_OUTSIDE_FOLLOWUP"),
        ]
        for overrides, code in invalid:
            with self.subTest(code=code), self.assertRaises(ContractError) as raised:
                self._evaluate(payload={**_request(), **overrides})
            self.assertEqual(raised.exception.code, code)

        bad = self.cohort.drop(columns=["nco_day"])
        with self.assertRaises(ContractError) as raised:
            self._evaluate(cohort=bad)
        self.assertEqual(raised.exception.code, "NCO_TIME_COLUMN_INVALID")
        nonpositive = self.cohort.copy()
        nonpositive.loc[0, "nco_day"] = 0
        with self.assertRaises(ContractError) as raised:
            self._evaluate(cohort=nonpositive)
        self.assertEqual(raised.exception.code, "NCO_TIME_COLUMN_INVALID")

        red = copy.deepcopy(_base_report())
        red["negative_control"]["residual_confounding_alert"] = True
        red["negative_control"]["alert_code"] = "NEGATIVE_CONTROL_BIAS_DETECTED"
        preserved = self._evaluate(payload=_request([{"label": "full", "start_day": 1, "end_day": 90}]), base=red)
        self.assertTrue(preserved["negative_control"]["residual_confounding_alert"])
        self.assertEqual(preserved["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(preserved["consistency_conclusion_allowed"])

    def test_syn_p01_04_window_red_alert_does_not_overwrite_full_period_nco(self):
        # Full-period NCO has equal totals (24 vs 24, green), while short [1,14] (6 vs 18)
        # and long [15,90] (18 vs 6) both trigger window-level red alerts.
        report = self._evaluate()
        self.assertFalse(report["negative_control"]["residual_confounding_alert"])
        self.assertFalse(report["negative_control_full_period"]["residual_confounding_alert"])
        self.assertIs(report["primary_nco_overwritten_by_window"], False)
        self.assertTrue(report["window_level_residual_confounding_alert"])
        self.assertTrue(report["negative_control_any_alert"])
        self.assertEqual(report["negative_control_alert_sources"], ["window"])
        self.assertEqual([a["label"] for a in report["negative_control_window_alerts"]], ["short", "long"])
        self.assertEqual(report["overall_validity_flag"], "high_residual_bias_risk")
        self.assertFalse(report["consistency_conclusion_allowed"])

    def test_syn_p01_05_late_window_exposes_effective_risk_set_and_sparse_denominator(self):
        # Construct cohort where 52/60 per arm exit before day 60, leaving only 8/arm at risk in late [60, 90].
        rows = []
        for arm in (0, 1):
            for i in range(60):
                if i < 52:
                    event = int(i < 10)
                    day = 10
                else:
                    event = int(i < 57)  # 5 events in [60, 90] out of 8 at risk
                    day = 75 if event else 90
                rows.append({
                    "synthetic_case_id": f"SYN-LATE-{arm}-{i:03d}",
                    "treatment": arm,
                    "nco": event,
                    "nco_day": day,
                })
        cohort = pd.DataFrame(rows)
        report = self._evaluate(
            payload=_request([
                {"label": "early", "start_day": 1, "end_day": 14},
                {"label": "late", "start_day": 60, "end_day": 90},
            ]),
            cohort=cohort,
        )
        early, late = report["negative_control_windows"]
        self.assertFalse(early["risk_set"]["is_late_window"])
        self.assertEqual(early["risk_set"]["risk_set_coarsening_width"], 5)
        self.assertEqual(early["risk_set"]["n_at_risk"], "120-124")
        self.assertEqual(early["risk_set"]["n_at_risk_treated"], "60-64")
        self.assertEqual(early["risk_set"]["n_at_risk_control"], "60-64")
        self.assertEqual(early["risk_set"]["at_risk_fraction_treated"], "90-100%")
        self.assertEqual(early["risk_set"]["weighted_at_risk_ess_treated"], "60-64")
        self.assertFalse(early["risk_set"]["sparse_risk_set_denominator"])

        self.assertTrue(late["risk_set"]["is_late_window"])
        self.assertEqual(late["risk_set"]["n_at_risk"], "15-19")
        self.assertEqual(late["risk_set"]["n_at_risk_treated"], "5-9")
        self.assertEqual(late["risk_set"]["n_at_risk_control"], "5-9")
        self.assertEqual(late["risk_set"]["n_baseline_total"], "120-124")
        self.assertEqual(late["risk_set"]["events"], 10)
        self.assertEqual(late["risk_set"]["events_treated"], 5)
        self.assertEqual(late["risk_set"]["events_control"], 5)
        self.assertEqual(late["risk_set"]["at_risk_fraction_treated"], "10-19%")
        self.assertEqual(late["risk_set"]["weighted_at_risk_ess_treated"], "5-9")
        self.assertTrue(late["risk_set"]["sparse_risk_set_denominator"])
        self.assertEqual(late["diagnostic"]["n_at_risk"], "15-19")
        self.assertTrue(late["diagnostic"]["sparse_risk_set_denominator"])

    def test_syn_p01_07_late_risk_set_and_events_small_cell_suppression_0_to_4(self):
        # Verify strict <5 + complementary suppression across symmetric (0..4 per arm),
        # asymmetric (1 vs 20), and small-exited (58/60 -> 2 exited) late risk sets.
        for label, treated_late, control_late in (
            ("zero_both", 0, 0),
            ("one_both", 1, 1),
            ("two_both", 2, 2),
            ("three_both", 3, 3),
            ("four_both", 4, 4),
            ("asymmetric_1_vs_20", 1, 20),
            ("small_exited_58_of_60", 58, 50),
        ):
            with self.subTest(case=label):
                rows = []
                for arm, n_late in ((1, treated_late), (0, control_late)):
                    for i in range(60):
                        if i < 60 - n_late:
                            event = int(i < 8)
                            day = 10
                        else:
                            event = int((i - (60 - n_late)) < min(1, n_late))
                            day = 75 if event else 90
                        rows.append({
                            "synthetic_case_id": f"SYN-SMALL-{arm}-{i:03d}",
                            "treatment": arm,
                            "nco": event,
                            "nco_day": day,
                        })
                cohort = pd.DataFrame(rows)
                report = self._evaluate(
                    payload=_request([
                        {"label": "early", "start_day": 1, "end_day": 14},
                        {"label": "late", "start_day": 60, "end_day": 90},
                    ]),
                    cohort=cohort,
                )
                late = report["negative_control_windows"][1]
                rs = late["risk_set"]
                diag = late["diagnostic"]
                self.assertTrue(rs["is_late_window"])
                self.assertTrue(rs["small_cell_suppressed"])
                self.assertTrue(rs["risk_set_small_cell_suppressed"])
                self.assertTrue(diag["small_cell_suppressed"])
                # Risk-set counts, totals, fractions, and ESS must never leak exact <5 or back-calculable values.
                if treated_late < 5:
                    self.assertEqual(rs["n_at_risk_treated"], "<5")
                    self.assertEqual(diag["n_at_risk_treated"], "<5")
                else:
                    self.assertEqual(rs["n_at_risk_treated"], "suppressed_complementary")
                if control_late < 5:
                    self.assertEqual(rs["n_at_risk_control"], "<5")
                    self.assertEqual(diag["n_at_risk_control"], "<5")
                else:
                    self.assertEqual(rs["n_at_risk_control"], "suppressed_complementary")
                self.assertEqual(rs["n_at_risk"], "suppressed_complementary")
                self.assertEqual(diag["n_at_risk"], "suppressed_complementary")
                self.assertIsNone(rs["at_risk_fraction_treated"])
                self.assertIsNone(rs["at_risk_fraction_control"])
                self.assertIsNone(rs["weighted_at_risk_ess_treated"])
                self.assertIsNone(rs["weighted_at_risk_ess_control"])
                # Event counts (<5 in this construction) must also be masked consistently.
                self.assertEqual(rs["events_treated"], "<5")
                self.assertEqual(rs["events_control"], "<5")
                self.assertEqual(rs["events"], "suppressed_complementary")
                self.assertEqual(diag["events_treated"], "<5")
                self.assertEqual(diag["events_control"], "<5")
                self.assertEqual(diag["events"], "suppressed_complementary")

    def test_syn_p01_10_full_period_sparse_1_per_arm_masked_in_report_and_dossier(self):
        # Round-2 Blocking 1: 60 subjects/arm with 1 NCO event/arm must mask exact 1/1 in
        # negative_control, negative_control_full_period, windows, and executive dossier HTML.
        from emulatrx_tte.benchmarking import evaluate_negative_control_outcome
        from emulatrx_tte.executive_dossier import _render_chapter3_benchmark_html

        rows = []
        for arm in (0, 1):
            for i in range(60):
                ev = int(i == 0)
                day = 10 if ev else 90
                rows.append({
                    "synthetic_case_id": f"SYN-FP1-{arm}-{i:03d}",
                    "treatment": arm,
                    "nco": ev,
                    "nco_day": day,
                })
        cohort = pd.DataFrame(rows)
        weights = np.ones(len(cohort))
        base = copy.deepcopy(_base_report())
        base["negative_control"] = evaluate_negative_control_outcome(
            cohort,
            treatment_col="treatment",
            weights=weights,
            negative_control_outcome_col="nco",
        )
        # Confirm frozen benchmarking.py itself emits 1/1 before nco_time sanitization
        self.assertEqual(base["negative_control"]["events_treated"], 1)
        self.assertEqual(base["negative_control"]["events_control"], 1)

        report = evaluate_prespecified_nco_windows(
            _request([
                {"label": "short", "start_day": 1, "end_day": 14},
                {"label": "long", "start_day": 15, "end_day": 90},
            ]),
            _run_record(),
            cohort,
            weights,
            "treatment",
            None,
            base,
        )
        for slot in ("negative_control", "negative_control_full_period"):
            self.assertEqual(report[slot]["status"], "insufficient_events_inconclusive")
            self.assertEqual(report[slot]["events_treated"], "<5")
            self.assertEqual(report[slot]["events_control"], "<5")
            self.assertTrue(report[slot]["small_cell_suppressed"])
        self.assertFalse(report["consistency_conclusion_allowed"])

        dossier_html = _render_chapter3_benchmark_html(report, gate_passed=True, nco_alert=False)
        self.assertIn("干预臂 <code>&lt;5</code> 例 vs 对照臂 <code>&lt;5</code> 例", dossier_html)
        self.assertNotIn("干预臂 <code>1</code> 例", dossier_html)
        self.assertNotIn("对照臂 <code>1</code> 例", dossier_html)

    def test_syn_p01_11_differencing_attacks_full_10_early_6_late_4_and_risk_set_50_vs_48(self):
        # Round-2 Blocking 2: block within-report subtraction (full 10 - early 6 = late 4),
        # single-window residual subtraction (full 10 - early 6 = unrequested 4),
        # adjacent risk-set subtraction (50 - 48 = 2), and cross-request 15d vs 30d risk-set differencing.
        from emulatrx_tte.benchmarking import evaluate_negative_control_outcome

        # 1. Full = 10/arm, Early [1,14] = 6/arm, Late [15,90] = 4/arm
        rows_10 = []
        for arm in (0, 1):
            for i in range(60):
                if i < 6:
                    ev, day = 1, 10
                elif i < 10:
                    ev, day = 1, 45
                else:
                    ev, day = 0, 90
                rows_10.append({
                    "synthetic_case_id": f"SYN-DIFF10-{arm}-{i:03d}",
                    "treatment": arm,
                    "nco": ev,
                    "nco_day": day,
                })
        cohort_10 = pd.DataFrame(rows_10)
        w10 = np.ones(len(cohort_10))
        base_10 = copy.deepcopy(_base_report())
        base_10["negative_control"] = evaluate_negative_control_outcome(
            cohort_10, treatment_col="treatment", weights=w10, negative_control_outcome_col="nco",
        )
        rep_two = evaluate_prespecified_nco_windows(
            _request([
                {"label": "early", "start_day": 1, "end_day": 14},
                {"label": "late", "start_day": 15, "end_day": 90},
            ]),
            _run_record(),
            cohort_10,
            w10,
            "treatment",
            None,
            base_10,
        )
        # Full-period (10) and early (6) must be complementarily suppressed AND all invertible
        # risk/effect/CI/SE floats (e.g. 10/60=0.1666..., 6/60=0.1) must be nulled so 10/6/4 cannot be inverted.
        self.assertEqual(rep_two["negative_control"]["events_treated"], "suppressed_complementary")
        self.assertEqual(rep_two["negative_control"]["events_control"], "suppressed_complementary")
        self.assertEqual(rep_two["negative_control_full_period"]["events_treated"], "suppressed_complementary")
        early_w, late_w = rep_two["negative_control_windows"]
        self.assertEqual(early_w["diagnostic"]["events_treated"], "suppressed_complementary")
        self.assertEqual(early_w["diagnostic"]["events_control"], "suppressed_complementary")
        self.assertEqual(late_w["diagnostic"]["events_treated"], "<5")
        self.assertEqual(late_w["diagnostic"]["events_control"], "<5")
        for diag_obj in (
            rep_two["negative_control"],
            rep_two["negative_control_full_period"],
            early_w["diagnostic"],
            late_w["diagnostic"],
        ):
            self.assertTrue(diag_obj["risk_metrics_suppressed"])
            for field in (
                "weighted_risk_treated",
                "weighted_risk_control",
                "weighted_rd",
                "weighted_rr",
                "weighted_hr",
                "estimate",
                "ci_lower",
                "ci_upper",
                "p_nco",
            ):
                self.assertIsNone(diag_obj.get(field), f"Expected {field} to be None when suppressed")

        # 2. Single-window early [1,14] = 6/arm while full = 10/arm (unrequested residual = 4/arm)
        rep_one = evaluate_prespecified_nco_windows(
            _request([{"label": "early", "start_day": 1, "end_day": 14}]),
            _run_record(),
            cohort_10,
            w10,
            "treatment",
            None,
            base_10,
        )
        self.assertEqual(rep_one["negative_control"]["events_treated"], "suppressed_complementary")
        self.assertIsNone(rep_one["negative_control"]["weighted_risk_treated"])
        self.assertIsNone(rep_one["negative_control"]["estimate"])
        self.assertEqual(rep_one["negative_control_windows"][0]["diagnostic"]["events_treated"], "suppressed_complementary")
        self.assertIsNone(rep_one["negative_control_windows"][0]["diagnostic"]["weighted_risk_treated"])
        self.assertIsNone(rep_one["negative_control_windows"][0]["diagnostic"]["estimate"])

        # 3. Adjacent windows with risk sets 50/arm (start=15) and 48/arm (start=30) + stateless cross-request 15d vs 30d
        rows_50_48 = []
        for arm in (0, 1):
            for i in range(60):
                if i < 10:
                    # 10 exits before day 15 -> 50 at risk entering day 15
                    ev, day = 1, 10
                elif i < 12:
                    # 2 exits in [15, 29] -> 48 at risk entering day 30
                    ev, day = 0, 20
                elif i < 20:
                    # 8 events in [30, 90] (>=5 in both [15,90] and [30,90])
                    ev, day = 1, 50
                else:
                    ev, day = 0, 90
                rows_50_48.append({
                    "synthetic_case_id": f"SYN-RS5048-{arm}-{i:03d}",
                    "treatment": arm,
                    "nco": ev,
                    "nco_day": day,
                })
        cohort_50_48 = pd.DataFrame(rows_50_48)
        w50 = np.ones(len(cohort_50_48))
        base_50 = copy.deepcopy(_base_report())
        base_50["negative_control"] = evaluate_negative_control_outcome(
            cohort_50_48, treatment_col="treatment", weights=w50, negative_control_outcome_col="nco",
        )
        rep_adj = evaluate_prespecified_nco_windows(
            _request([
                {"label": "w15", "start_day": 15, "end_day": 29},
                {"label": "w30", "start_day": 30, "end_day": 90},
            ]),
            _run_record(),
            cohort_50_48,
            w50,
            "treatment",
            None,
            base_50,
        )
        rs15 = rep_adj["negative_control_windows"][0]["risk_set"]
        rs30 = rep_adj["negative_control_windows"][1]["risk_set"]
        self.assertEqual(rs15["n_at_risk_treated"], "50-54")
        self.assertEqual(rs30["n_at_risk_treated"], "45-49")
        self.assertEqual(rs15["at_risk_fraction_treated"], "80-89%")
        self.assertEqual(rs30["at_risk_fraction_treated"], "80-89%")
        self.assertEqual(rs15["weighted_at_risk_ess_treated"], "50-54")
        self.assertEqual(rs30["weighted_at_risk_ess_treated"], "45-49")

        # Separate requests starting at day 15 vs day 30 (events >= 5 in both): no exact 50/48 or exact fractions/ESS
        rep_req15 = evaluate_prespecified_nco_windows(
            _request([{"label": "from15", "start_day": 15, "end_day": 90}]),
            _run_record(), cohort_50_48, w50, "treatment", None, base_50,
        )
        rep_req30 = evaluate_prespecified_nco_windows(
            _request([{"label": "from30", "start_day": 30, "end_day": 90}]),
            _run_record(), cohort_50_48, w50, "treatment", None, base_50,
        )
        for rep_item, expected_band in ((rep_req15, "50-54"), (rep_req30, "45-49")):
            rs = rep_item["negative_control_windows"][0]["risk_set"]
            self.assertEqual(rs["n_at_risk_treated"], expected_band)
            self.assertEqual(rs["n_at_risk_control"], expected_band)
            self.assertEqual(rs["at_risk_fraction_treated"], "80-89%")
            self.assertEqual(rs["weighted_at_risk_ess_treated"], expected_band)

    def test_syn_p01_14_sanitize_nco_report_small_cells_legacy_b9c52b3_and_unbanded_replay(self):
        """Unified sanitize_nco_report_small_cells scrubs legacy b9c52b3 & unbanded reports idempotently."""
        from emulatrx_preview.nco_time import sanitize_nco_report_small_cells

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

        legacy_b9c52b3 = {
            "status": "benchmarked",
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
                "ci_lower": 1.61,
                "ci_upper": 5.58,
                "p_nco": 0.0005,
                "null_value": 1.0,
                "ci_excludes_null": True,
                "weighted_risk_treated": 0.5,
                "weighted_risk_control": 10.0 / 60.0,
                "weighted_rd": {"estimate": 20.0 / 60.0, "se": 0.08},
                "weighted_rr": {"estimate": 3.0, "se_log": 0.31},
                "events_treated": "suppressed_complementary",
                "events_control": "suppressed_complementary",
                "small_cell_suppressed": True,
            },
            "negative_control_full_period": {
                "status": "evaluated",
                "residual_confounding_alert": True,
                "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "primary_estimand": "rr",
                "estimate": 3.0,
                "ci_lower": 1.61,
                "ci_upper": 5.58,
                "p_nco": 0.0005,
                "null_value": 1.0,
                "ci_excludes_null": True,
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
                        "n_at_risk_treated": "60-64",
                        "n_at_risk_control": "60-64",
                        "events": "suppressed_complementary",
                        "events_total": "suppressed_complementary",
                        "events_treated": "suppressed_complementary",
                        "events_control": "suppressed_complementary",
                        "sparse_risk_set_denominator": False,
                        "events_small_cell_suppressed": True,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "evaluated",
                        "residual_confounding_alert": True,
                        "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                        "primary_estimand": "rr",
                        "estimate": 25.0 / 6.0,
                        "ci_lower": 1.84,
                        "ci_upper": 9.42,
                        "p_nco": 0.0002,
                        "null_value": 1.0,
                        "ci_excludes_null": True,
                        "weighted_risk_treated": 25.0 / 60.0,
                        "weighted_risk_control": 0.1,
                        "weighted_rd": {"estimate": 19.0 / 60.0, "se": 0.075},
                        "weighted_rr": {"estimate": 25.0 / 6.0, "se_log": 0.41},
                        "events_treated": "suppressed_complementary",
                        "events_control": "suppressed_complementary",
                        "small_cell_suppressed": True,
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
                    "p_nco": 0.0002,
                    "n_at_risk": "120-124",
                    "events": "suppressed_complementary",
                    "sparse_risk_set_denominator": False,
                }
            ],
        }

        cleaned = sanitize_nco_report_small_cells(legacy_b9c52b3)
        self.assertEqual(sanitize_nco_report_small_cells(cleaned), cleaned)
        self.assertTrue(cleaned["negative_control"]["residual_confounding_alert"])
        self.assertTrue(cleaned["negative_control"]["risk_metrics_suppressed"])
        self.assertTrue(cleaned["negative_control_windows"][0]["diagnostic"]["residual_confounding_alert"])
        self.assertTrue(cleaned["negative_control_windows"][0]["diagnostic"]["risk_metrics_suppressed"])
        self.assertTrue(cleaned["negative_control_window_alerts"][0]["risk_metrics_suppressed"])
        self.assertIsNone(cleaned["negative_control_window_alerts"][0]["estimate"])
        self.assertIsNone(cleaned["negative_control_window_alerts"][0]["p_nco"])
        leaked = _collect_numbers({
            k: cleaned.get(k)
            for k in (
                "negative_control",
                "negative_control_full_period",
                "negative_control_windows",
                "negative_control_window_alerts",
            )
        })
        self.assertEqual(leaked, [], f"Legacy b9c52b3 sanitizer leaked numbers: {leaked}")

        # Pre-Round-2 completely unbanded legacy JSON (raw counts 10/6/4 and raw risk_set 60/60)
        legacy_unbanded = {
            "status": "benchmarked",
            "negative_control": {
                "status": "evaluated",
                "residual_confounding_alert": True,
                "estimate": 3.0,
                "p_nco": 0.0005,
                "weighted_risk_treated": 0.5,
                "weighted_risk_control": 10.0 / 60.0,
                "events_treated": 30,
                "events_control": 10,
            },
            "negative_control_windows": [
                {
                    "window": {"label": "early", "start_day": 1, "end_day": 14},
                    "risk_set": {
                        "n_at_risk": 120,
                        "n_at_risk_treated": 60,
                        "n_at_risk_control": 60,
                        "n_baseline_total": 120,
                        "n_baseline_treated": 60,
                        "n_baseline_control": 60,
                        "at_risk_fraction_treated": 1.0,
                        "at_risk_fraction_control": 1.0,
                        "weighted_at_risk_ess_treated": 60.0,
                        "weighted_at_risk_ess_control": 60.0,
                        "events": 31,
                        "events_treated": 25,
                        "events_control": 6,
                    },
                    "diagnostic": {
                        "status": "evaluated",
                        "residual_confounding_alert": True,
                        "estimate": 25.0 / 6.0,
                        "p_nco": 0.0002,
                        "weighted_risk_treated": 25.0 / 60.0,
                        "weighted_risk_control": 0.1,
                        "events_treated": 25,
                        "events_control": 6,
                    },
                },
                {
                    "window": {"label": "late", "start_day": 15, "end_day": 90},
                    "risk_set": {
                        "n_at_risk": 108,
                        "n_at_risk_treated": 55,
                        "n_at_risk_control": 53,
                        "n_baseline_total": 120,
                        "n_baseline_treated": 60,
                        "n_baseline_control": 60,
                        "at_risk_fraction_treated": 55.0 / 60.0,
                        "at_risk_fraction_control": 53.0 / 60.0,
                        "weighted_at_risk_ess_treated": 55.0,
                        "weighted_at_risk_ess_control": 53.0,
                        "events": 9,
                        "events_treated": 5,
                        "events_control": 4,
                    },
                    "diagnostic": {
                        "status": "insufficient_events_inconclusive",
                        "residual_confounding_alert": False,
                        "events_treated": 5,
                        "events_control": 4,
                    },
                },
            ],
            "negative_control_window_alerts": [
                {
                    "label": "early",
                    "start_day": 1,
                    "end_day": 14,
                    "estimate": 25.0 / 6.0,
                    "p_nco": 0.0002,
                    "n_at_risk": 120,
                    "events": 31,
                }
            ],
        }
        cleaned_unbanded = sanitize_nco_report_small_cells(legacy_unbanded)
        self.assertEqual(cleaned_unbanded["negative_control_windows"][0]["risk_set"]["n_at_risk_treated"], "60-64")
        self.assertEqual(cleaned_unbanded["negative_control_windows"][0]["risk_set"]["at_risk_fraction_treated"], "90-100%")
        self.assertEqual(cleaned_unbanded["negative_control_windows"][0]["risk_set"]["weighted_at_risk_ess_treated"], "60-64")
        self.assertEqual(cleaned_unbanded["negative_control_windows"][1]["risk_set"]["n_at_risk_control"], "50-54")
        self.assertEqual(cleaned_unbanded["negative_control_window_alerts"][0]["n_at_risk"], "120-124")
        self.assertEqual(_collect_numbers({
            k: cleaned_unbanded.get(k)
            for k in (
                "negative_control",
                "negative_control_windows",
                "negative_control_window_alerts",
            )
        }), [])

        # Large-residual non-regression: full 340/460 + short <5 + long 40/35 must NOT wipe full-period or long window
        non_invertible = {
            "status": "benchmarked",
            "negative_control": {
                "status": "evaluated",
                "residual_confounding_alert": True,
                "estimate": 0.74,
                "p_nco": 0.0001,
                "events_treated": 340,
                "events_control": 460,
            },
            "negative_control_windows": [
                {
                    "window": {"label": "short", "start_day": 1, "end_day": 30},
                    "risk_set": {
                        "n_at_risk": "1000-1004",
                        "events": "suppressed_complementary",
                        "events_treated": "<5",
                        "events_control": "suppressed_complementary",
                        "events_small_cell_suppressed": True,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "insufficient_events_inconclusive",
                        "residual_confounding_alert": False,
                        "events_treated": "<5",
                        "events_control": "suppressed_complementary",
                        "events_small_cell_suppressed": True,
                        "small_cell_suppressed": True,
                        "risk_metrics_suppressed": True,
                    },
                },
                {
                    "window": {"label": "long", "start_day": 31, "end_day": 90},
                    "risk_set": {
                        "n_at_risk": "900-904",
                        "events": 75,
                        "events_treated": 40,
                        "events_control": 35,
                        "risk_set_small_cell_suppressed": True,
                        "events_small_cell_suppressed": False,
                        "small_cell_suppressed": True,
                    },
                    "diagnostic": {
                        "status": "evaluated",
                        "residual_confounding_alert": True,
                        "estimate": 1.14,
                        "p_nco": 0.02,
                        "events_treated": 40,
                        "events_control": 35,
                        "events_small_cell_suppressed": False,
                        "small_cell_suppressed": True,
                    },
                },
            ],
            "negative_control_window_alerts": [
                {"label": "long", "start_day": 31, "end_day": 90, "estimate": 1.14, "p_nco": 0.02, "events": 75, "n_at_risk": "900-904"}
            ],
        }
        kept = sanitize_nco_report_small_cells(non_invertible)
        self.assertEqual(kept["negative_control"]["events_treated"], 340)
        self.assertAlmostEqual(kept["negative_control"]["p_nco"], 0.0001)
        self.assertEqual(kept["negative_control_windows"][1]["diagnostic"]["events_treated"], 40)
        self.assertAlmostEqual(kept["negative_control_windows"][1]["diagnostic"]["p_nco"], 0.02)
        self.assertAlmostEqual(kept["negative_control_window_alerts"][0]["p_nco"], 0.02)


if __name__ == "__main__":
    unittest.main()
