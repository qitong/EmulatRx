"""Dedicated test runner module for EmulatRx-S1 Slice 2 measured-covariate conditional partial-association benchmarks."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import json
import math
import tempfile

import numpy as np
import pandas as pd

from emulatrx_tte._common import ContractError
from emulatrx_tte.executive_dossier import render_executive_dossier
from emulatrx_tte.tipping_point import (
    _breslow_baseline_cumhaz_at_horizon,
    _estimate_benchmarks_from_protocol_and_cohort,
    assert_no_tipping_row_level_data,
    build_tipping_sensitivity_summary,
    compute_tipping_point_contour,
    estimate_measured_covariate_benchmarks,
    extract_tipping_contour_from_estimates,
    load_benchmarks_from_json_payload,
    render_tipping_point_contour_html_card,
    render_tipping_point_contour_svg,
    tipping_contour_command,
)
from test_tipping_point_contour import (  # noqa: E402
    PREVIEW_PROTOCOL,
    TippingPointCovariateBenchmarksSlice2Tests,
)

__all__ = [
    "TippingPointCovariateBenchmarksSlice2Tests",
    "CodexRound1BlockingBenchmarkRegressionTests",
]


class CodexRound1BlockingBenchmarkRegressionTests(unittest.TestCase):
    """Codex round-1 blocking regressions for explicit covariates, synthetic IDs, CIF RR_CY, and horizon leakage."""

    def test_b1_omitted_covariates_do_not_infer_identifier_or_future_columns(self) -> None:
        rng = np.random.default_rng(11)
        n = 80
        x_age = rng.normal(60.0, 8.0, size=n)
        subject_identifier = rng.integers(10000, 99999, size=n).astype(np.float64)
        future_lab = rng.normal(1.2, 0.3, size=n)
        arm = np.where(rng.random(n) < 0.5, "strategy_active", "strategy_control")
        duration = rng.uniform(20.0, 200.0, size=n)
        event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])
        frame = pd.DataFrame(
            {
                "subject_identifier": subject_identifier,
                "future_lab_day30": future_lab,
                "baseline_age": x_age,
                "treatment_arm": arm,
                "duration_day": duration,
                "event_code": event,
            }
        )
        omitted_protocol = {
            "protocol_version": "1.0",
            "time_zero": {"landmark_day": 0},
            "treatment_strategies": [{"id": "strategy_control"}, {"id": "strategy_active"}],
            "outcomes": {"primary_event_code": 1, "competing_event_codes": [2]},
        }
        empty_protocol = {**omitted_protocol, "covariates": []}
        ccw_omitted_protocol = {
            "protocol_version": "tte-ccw-v1",
            "grace_period_spec": {"grace_period_days": 14},
        }
        with tempfile.TemporaryDirectory() as tmp:
            cohort_path = Path(tmp) / "cohort.csv"
            proto_path = Path(tmp) / "proto.json"
            frame.to_csv(cohort_path, index=False)
            proto_path.write_text(json.dumps(omitted_protocol), encoding="utf-8")

            for label, proto_obj in (
                ("tte_omitted", omitted_protocol),
                ("tte_empty", empty_protocol),
                ("ccw_omitted", ccw_omitted_protocol),
            ):
                with self.subTest(case=label):
                    result = _estimate_benchmarks_from_protocol_and_cohort(proto_obj, cohort_path, horizon_days=180.0)
                    self.assertIsNotNone(result)
                    assert result is not None
                    self.assertIs(result["measured_covariate_benchmarks_included"], False)
                    self.assertEqual(result["measured_covariate_benchmarks"], [])
                    self.assertEqual(result["skipped_covariates"], [])
                    self.assertEqual(result["benchmark_unavailable_reason"], "NO_EXPLICIT_MODELED_BASELINE_COVARIATES")
                    blob = json.dumps(result, ensure_ascii=False)
                    self.assertNotIn("subject_identifier", blob)
                    self.assertNotIn("future_lab_day30", blob)
                    self.assertNotIn("baseline_age", blob)

            cli_res = tipping_contour_command(
                rr=0.75,
                ci_low=0.60,
                ci_high=0.92,
                horizon_days=180.0,
                cohort_csv=cohort_path,
                protocol_json=proto_path,
            )
            self.assertIs(cli_res["measured_covariate_benchmarks_included"], False)
            self.assertEqual(cli_res["measured_covariate_benchmarks"], [])
            self.assertEqual(cli_res["benchmark_unavailable_reason"], "NO_EXPLICIT_MODELED_BASELINE_COVARIATES")

        # Direct estimator call with empty covariate_specs=[] also fails closed cleanly
        t_all = (frame["treatment_arm"].to_numpy() == "strategy_active").astype(np.float64)
        e_all = (frame["event_code"].to_numpy() == 1).astype(np.float64)
        empty_direct = estimate_measured_covariate_benchmarks(
            frame,
            covariate_specs=[],
            treatment_vec=t_all,
            primary_event_vec=e_all,
            duration_vec=frame["duration_day"].to_numpy(dtype=np.float64),
            horizon_days=180.0,
        )
        self.assertIs(empty_direct["measured_covariate_benchmarks_included"], False)
        self.assertEqual(empty_direct["measured_covariate_benchmarks"], [])
        self.assertEqual(empty_direct["benchmark_unavailable_reason"], "NO_EXPLICIT_MODELED_BASELINE_COVARIATES")

        tiny = frame.iloc[:8].reset_index(drop=True)
        t_vec = (tiny["treatment_arm"].to_numpy() == "strategy_active").astype(np.float64)
        e_vec = (tiny["event_code"].to_numpy() == 1).astype(np.float64)
        for alias in (
            "subject_identifier",
            "patient_identifier",
            "record_id",
            "mrn",
            "subject_code",
            "patient_id",
            "usubjid",
            "row_id",
            "id",
        ):
            with self.subTest(alias=alias):
                with self.assertRaises(ContractError) as ctx:
                    estimate_measured_covariate_benchmarks(
                        tiny,
                        covariate_specs=[{"name": alias}],
                        treatment_vec=t_vec,
                        primary_event_vec=e_vec,
                        duration_vec=tiny["duration_day"].to_numpy(dtype=np.float64),
                        horizon_days=180.0,
                    )
                self.assertEqual(ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
        for post_col in ("future_lab_day30", "followup_marker", "post_landmark_crp", "after_time_zero_wbc"):
            with self.subTest(post_col=post_col):
                with self.assertRaises(ContractError) as post_ctx:
                    estimate_measured_covariate_benchmarks(
                        tiny,
                        covariate_specs=[{"name": post_col}],
                        treatment_vec=t_vec,
                        primary_event_vec=e_vec,
                        duration_vec=tiny["duration_day"].to_numpy(dtype=np.float64),
                        horizon_days=180.0,
                    )
                self.assertEqual(post_ctx.exception.code, "POST_TIME_ZERO_COVARIATE_PROHIBITED")

    def test_b2_alphabetic_syn_and_sim_tokens_rejected_in_json_svg_and_dossier(self) -> None:
        tokens = ("SYN-ABC", "SIM-XYZ", "SIM-ALPHA", "syn-abc", "sim-alpha", "cov_SYN-ABC", "x_SIM-ALPHA")
        for token in tokens:
            with self.subTest(token=token):
                with self.assertRaises(ContractError) as scan_ctx:
                    assert_no_tipping_row_level_data({"label": token}, context="json_payload")
                self.assertEqual(scan_ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
                with self.assertRaises(ContractError) as cov_ctx:
                    compute_tipping_point_contour(
                        1.4,
                        measured_covariate_benchmarks=[
                            {
                                "covariate": token,
                                "label": "baseline marker",
                                "contrast_type": "binary_1_vs_0",
                                "rr_cd": 1.2,
                                "rr_cy": 1.3,
                            }
                        ],
                    )
                self.assertEqual(cov_ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
                with self.assertRaises(ContractError) as json_ctx:
                    compute_tipping_point_contour(
                        1.4,
                        measured_covariate_benchmarks=[
                            {
                                "covariate": "age_years",
                                "label": token,
                                "contrast_type": "binary_1_vs_0",
                                "rr_cd": 1.2,
                                "rr_cy": 1.3,
                            }
                        ],
                    )
                self.assertEqual(json_ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
                with self.assertRaises(ContractError) as load_ctx:
                    load_benchmarks_from_json_payload(
                        {"measured_covariate_benchmarks": [{"covariate": "age_years", "label": token, "contrast_type": "binary_1_vs_0", "rr_cd": 1.2, "rr_cy": 1.3}]}
                    )
                self.assertEqual(load_ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

        contour = compute_tipping_point_contour(1.4, measure="RR_CIF", horizon_days=365.0)
        contour["measure_label"] = "SIM-XYZ"
        with self.assertRaises(ContractError) as svg_ctx:
            render_tipping_point_contour_svg(contour)
        self.assertEqual(svg_ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
        with self.assertRaises(ContractError) as card_ctx:
            render_tipping_point_contour_html_card(contour)
        self.assertEqual(card_ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
        for gate_state in ("passed", "blocked"):
            with self.subTest(gate_state=gate_state):
                with self.assertRaises(ContractError) as dossier_ctx:
                    render_executive_dossier(
                        PREVIEW_PROTOCOL,
                        gate_status=gate_state,
                        estimates={"rr_cif_primary": 0.72},
                        tipping_contour=contour,
                    )
                self.assertEqual(dossier_ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

    def test_b3_competing_risk_rr_cy_matches_primary_cif_ratio(self) -> None:
        rng = np.random.default_rng(20261215)
        n = 12000
        x = rng.binomial(1, 0.5, size=n).astype(np.float64)
        treat = rng.binomial(1, 0.5, size=n).astype(np.float64)
        lam1 = np.full(n, 0.15)
        lam2 = np.where(x > 0.5, 0.50, 0.05)
        t1 = rng.exponential(1.0 / lam1)
        t2 = rng.exponential(1.0 / lam2)
        dur = np.minimum(np.minimum(t1, t2), 4.0)
        event = np.zeros(n, dtype=np.int64)
        event[(t1 <= t2) & (t1 <= 4.0)] = 1
        event[(t2 < t1) & (t2 <= 4.0)] = 2
        frame = pd.DataFrame(
            {
                "x_bin": x.astype(int),
                "treatment": treat.astype(int),
                "duration_day": dur,
                "event_code": event,
            }
        )
        true_cif = lambda lam2_arm: (0.15 / (0.15 + lam2_arm)) * (1.0 - math.exp(-(0.15 + lam2_arm) * 4.0))
        true_ratio = true_cif(0.50) / true_cif(0.05)
        self.assertAlmostEqual(true_ratio, 0.517, places=2)

        # 1. Explicit competing_event_vec
        result = estimate_measured_covariate_benchmarks(
            frame,
            covariate_specs=[{"name": "x_bin", "type": "binary", "label": "binary marker"}],
            treatment_vec=treat,
            primary_event_vec=(event == 1).astype(np.float64),
            competing_event_vec=(event == 2).astype(np.float64),
            duration_vec=dur,
            horizon_days=4.0,
        )
        self.assertIs(result["measured_covariate_benchmarks_included"], True)
        self.assertEqual(result["rr_cy_scale"], "primary_event_cif")
        std = result["rr_cy_standardization"]
        self.assertIn("S(t_k-|X)", std["event_free_survival"])
        self.assertIn("Lambda_2", std["event_free_survival"])
        self.assertIn("1 - exp(-Lambda_1(t*) * exp(eta_1))", std["no_competing_events_reduction"])
        self.assertGreater(std["n_competing_events_by_horizon"], 0)
        bench = result["measured_covariate_benchmarks"][0]
        self.assertLess(abs(bench["raw_rr_cy"] - true_ratio), 0.03)
        self.assertAlmostEqual(bench["rr_cy"], 1.0 / bench["raw_rr_cy"], places=10)
        self.assertEqual(bench["raw_direction_cy"], "negative")
        self.assertGreater(abs(bench["raw_rr_cy"] - 1.0), 0.40)

        # 2. Implicit competing status column ('event') or multi-state primary_event_vec ({0, 1, 2}) produce identical CIF RR_CY
        frame_ev_col = pd.DataFrame({"x_bin": x.astype(int), "event": event})
        res_ev_col = estimate_measured_covariate_benchmarks(
            frame_ev_col,
            covariate_specs=[{"name": "x_bin", "type": "binary"}],
            treatment_vec=treat,
            primary_event_vec=(event == 1).astype(np.float64),
            duration_vec=dur,
            horizon_days=4.0,
        )
        self.assertAlmostEqual(
            res_ev_col["measured_covariate_benchmarks"][0]["raw_rr_cy"],
            bench["raw_rr_cy"],
            places=12,
        )
        res_multistate = estimate_measured_covariate_benchmarks(
            pd.DataFrame({"x_bin": x.astype(int)}),
            covariate_specs=[{"name": "x_bin", "type": "binary"}],
            treatment_vec=treat,
            primary_event_vec=event.astype(np.float64),
            duration_vec=dur,
            horizon_days=4.0,
        )
        self.assertAlmostEqual(
            res_multistate["measured_covariate_benchmarks"][0]["raw_rr_cy"],
            bench["raw_rr_cy"],
            places=12,
        )

        # 3. Protocol + CSV CLI roundtrip & sensitivity summary metadata preservation
        proto = {
            "protocol_version": "1.0",
            "time_zero": {"landmark_day": 0},
            "treatment_strategies": [{"id": "ctrl"}, {"id": "act"}],
            "outcomes": {"primary_event_code": 1, "competing_event_codes": [2]},
            "covariates": [{"name": "x_bin", "type": "binary", "assessed_day_offset": 0}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            c_path = Path(tmp) / "comp.csv"
            p_path = Path(tmp) / "comp_proto.json"
            frame.to_csv(c_path, index=False)
            p_path.write_text(json.dumps(proto), encoding="utf-8")
            cli_out = tipping_contour_command(
                rr=0.72,
                ci_low=0.60,
                ci_high=0.86,
                measure_type="RR_CIF",
                horizon_days=4.0,
                cohort_csv=c_path,
                protocol_json=p_path,
            )
            self.assertEqual(cli_out["rr_cy_scale"], "primary_event_cif")
            self.assertAlmostEqual(
                cli_out["measured_covariate_benchmarks"][0]["raw_rr_cy"],
                bench["raw_rr_cy"],
                places=12,
            )
            rehydrated = extract_tipping_contour_from_estimates(
                {
                    "rr_cif": 0.72,
                    "ci_lower": 0.60,
                    "ci_upper": 0.86,
                    "horizon_days": 4.0,
                    "tipping_point_sensitivity": build_tipping_sensitivity_summary(cli_out),
                }
            )
            assert rehydrated is not None
            self.assertEqual(rehydrated["rr_cy_scale"], "primary_event_cif")
            self.assertIn("cif_formula", rehydrated["rr_cy_standardization"])

        # 4. Zero competing events (count == 0) smoothly reduces to standard 1 - exp(-Lambda_1(t*) * exp(eta_1))
        no_comp_res = estimate_measured_covariate_benchmarks(
            pd.DataFrame({"x_bin": x.astype(int)}),
            covariate_specs=[{"name": "x_bin", "type": "binary"}],
            treatment_vec=treat,
            primary_event_vec=(event == 1).astype(np.float64),
            competing_event_vec=np.zeros(n, dtype=np.float64),
            duration_vec=dur,
            horizon_days=4.0,
        )
        self.assertEqual(no_comp_res["rr_cy_scale"], "cause_specific_cumulative_risk")
        self.assertEqual(no_comp_res["rr_cy_standardization"]["n_competing_events_by_horizon"], 0)

    def test_b4_no_events_by_horizon_skips_rr_cy_without_later_event_leakage(self) -> None:
        rng = np.random.default_rng(4)
        n = 48
        x = np.array([0, 1] * (n // 2), dtype=np.float64)
        treat = np.array([0, 0, 1, 1] * (n // 4), dtype=np.float64)
        duration = rng.uniform(10.0, 15.0, size=n)
        event = np.ones(n, dtype=np.float64)
        eta = np.zeros(n, dtype=np.float64)
        self.assertEqual(_breslow_baseline_cumhaz_at_horizon(eta, duration, event, 5.0), 0.0)
        # Even 1e-9 after horizon t*=5.0 must not leak into t*
        near_boundary = duration.copy()
        near_boundary[0] = 5.0 + 1e-9
        self.assertEqual(_breslow_baseline_cumhaz_at_horizon(eta, near_boundary, event, 5.0), 0.0)
        leaked = _breslow_baseline_cumhaz_at_horizon(eta, duration, event, 15.0)
        self.assertGreater(leaked, 0.5)

        # Case A: All subjects have primary events in [10, 15] > t*=5.0 (uncensored survival cohort)
        frame = pd.DataFrame({"x_bin": x.astype(int), "duration_day": duration, "event_code": event.astype(int)})
        result = estimate_measured_covariate_benchmarks(
            frame,
            covariate_specs=[{"name": "x_bin", "type": "binary", "label": "binary marker"}],
            treatment_vec=treat,
            primary_event_vec=event,
            duration_vec=duration,
            horizon_days=5.0,
        )
        self.assertIs(result["measured_covariate_benchmarks_included"], False)
        self.assertEqual(result["measured_covariate_benchmarks"], [])
        self.assertEqual(result["benchmark_unavailable_reason"], "NO_EVENTS_BY_HORIZON")
        self.assertEqual(result["rr_cy_scale"], "undefined_no_events_by_horizon")
        self.assertEqual(len(result["skipped_covariates"]), 1)
        self.assertEqual(result["skipped_covariates"][0]["reason_code"], "NO_EVENTS_BY_HORIZON")
        self.assertEqual(result["rr_cy_standardization"]["n_primary_events_by_horizon"], 0)
        blob = json.dumps(result)
        self.assertNotIn("raw_rr_cy", blob)

        # Case B: Competing events occur before t*=5.0, censored observations exist, and primary events occur only > 5.0
        comp_dur = duration.copy()
        comp_ev = np.array([1, 0, 2, 1] * (n // 4), dtype=np.int64)
        comp_dur[comp_ev == 2] = 2.5
        comp_frame = pd.DataFrame({"x_bin": x.astype(int), "duration_day": comp_dur, "event_code": comp_ev})
        comp_res = estimate_measured_covariate_benchmarks(
            comp_frame,
            covariate_specs=[{"name": "x_bin", "type": "binary"}],
            treatment_vec=treat,
            primary_event_vec=(comp_ev == 1).astype(np.float64),
            competing_event_vec=(comp_ev == 2).astype(np.float64),
            duration_vec=comp_dur,
            horizon_days=5.0,
        )
        self.assertIs(comp_res["measured_covariate_benchmarks_included"], False)
        self.assertEqual(comp_res["measured_covariate_benchmarks"], [])
        self.assertEqual(comp_res["benchmark_unavailable_reason"], "NO_EVENTS_BY_HORIZON")
        self.assertEqual(comp_res["skipped_covariates"][0]["reason_code"], "NO_EVENTS_BY_HORIZON")
        self.assertEqual(comp_res["rr_cy_standardization"]["n_primary_events_by_horizon"], 0)
        self.assertGreater(comp_res["rr_cy_standardization"]["n_competing_events_by_horizon"], 0)

if __name__ == "__main__":
    unittest.main()
