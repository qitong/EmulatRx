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
        self.assertEqual(early["risk_set"]["n_at_risk"], 120)
        self.assertEqual(early["risk_set"]["n_at_risk_treated"], 60)
        self.assertEqual(early["risk_set"]["n_at_risk_control"], 60)
        self.assertFalse(early["risk_set"]["sparse_risk_set_denominator"])

        self.assertTrue(late["risk_set"]["is_late_window"])
        self.assertEqual(late["risk_set"]["n_at_risk"], 16)
        self.assertEqual(late["risk_set"]["n_at_risk_treated"], 8)
        self.assertEqual(late["risk_set"]["n_at_risk_control"], 8)
        self.assertEqual(late["risk_set"]["n_baseline_total"], 120)
        self.assertEqual(late["risk_set"]["events"], 10)
        self.assertEqual(late["risk_set"]["events_treated"], 5)
        self.assertEqual(late["risk_set"]["events_control"], 5)
        self.assertLess(late["risk_set"]["at_risk_fraction_treated"], 0.20)
        self.assertTrue(late["risk_set"]["sparse_risk_set_denominator"])
        self.assertEqual(late["diagnostic"]["n_at_risk"], 16)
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


if __name__ == "__main__":
    unittest.main()
