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


if __name__ == "__main__":
    unittest.main()
