"""SYN-NUM-01..04: Numerical convergence gates, unclipped log-sum-exp exact gradients,
reversible Option A/B convergence policy, deterministic hot-path benchmark, and CI orphan guard.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize
from scipy.special import expit, logit, softmax

from emulatrx_tte import cli as tte_cli
from emulatrx_tte import gformula as gf
from emulatrx_tte import ltmle as lt
from emulatrx_tte import sequential_trials as st
from emulatrx_tte import subgroup_hte as sh
from emulatrx_tte import weighting as wt
from emulatrx_tte._common import ContractError, GateBlockedError, json_bytes
from emulatrx_tte._convergence import (
    OPTIMIZER_CONVERGENCE_ENV_FLAG,
    OPTIMIZER_CONVERGENCE_ERROR_CODE,
    POLICY_MODE_WARNING_OPTION_B,
    has_binary_complete_separation_lp,
    has_multinomial_complete_separation_lp,
    is_strict_optimizer_convergence_enabled,
)
from emulatrx_tte.diagnostics import diagnose_cohort
from emulatrx_tte.protocol import validate_protocol_dict
from emulatrx_tte.subgroup_hte import analyze_subgroup_hte, assert_no_row_level_data, render_subgroup_svg
from emulatrx_tte.synthetic import generate_synthetic_cohort
from emulatrx_tte.weighting import (
    _exact_binary_grad,
    _exact_multinomial_grad,
    _standardize_design_matrix,
    binary_logistic_nll_and_grad,
    compute_weights,
    fit_binary_logistic_mle,
    fit_multinomial_logistic_mle,
    multinomial_logistic_nll_and_grad,
)
from scripts import tte_ci_shards

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PROTOCOL = ROOT / "examples" / "tte_competing_risk_v1.json"
GFORMULA_PROTOCOL = ROOT / "examples" / "tte_gformula_v1.json"
SEQUENTIAL_PROTOCOL = ROOT / "examples" / "tte_sequential_v1.json"
LTMLE_PROTOCOL = ROOT / "examples" / "tte_ltmle_v1.json"


def _central_fd_grad(fn, theta: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(theta, dtype=np.float64)
    for j in range(theta.size):
        tp = theta.copy()
        tm = theta.copy()
        tp[j] += eps
        tm[j] -= eps
        grad[j] = (fn(tp)[0] - fn(tm)[0]) / (2.0 * eps)
    return grad


def _legacy_clipped_multinomial_nll_and_grad(
    X_aug: np.ndarray,
    arm_idx: np.ndarray,
    num_arms: int,
    theta: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Reference replica of pre-fix hard-clipped [-35, 35] objective with unmasked gradient."""
    n, d = X_aug.shape
    Y = np.eye(num_arms, dtype=np.float64)[arm_idx]
    B = theta.reshape((num_arms - 1, d))
    logits = np.zeros((n, num_arms), dtype=np.float64)
    logits[:, 1:] = np.clip(X_aug @ B.T, -35.0, 35.0)
    mx = np.max(logits, axis=1, keepdims=True)
    log_probs = logits - np.log(np.sum(np.exp(logits - mx), axis=1, keepdims=True)) - mx
    nll = -float(np.sum(Y * log_probs))
    probs = softmax(logits, axis=1)
    grad_B = (probs[:, 1:] - Y[:, 1:]).T @ X_aug
    return nll, grad_B.ravel()


class NumericConvergenceAndPerfGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def _run_cli(self, args: list[str], *, env_extra: dict[str, str] | None = None):
        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, "-m", "emulatrx_tte", *args],
            cwd=ROOT,
            text=True,
            capture_output=True,
            env=env,
        )

    def test_syn_num_01_quasi_sep_gradient_exact_binary_intercept_and_zero_drift(self):
        """SYN-NUM-01 (Positive): quasi-separated gradient error < 1e-6, exact 50/50 intercept, healthy zero-drift."""
        # 1. 3-arm N=120 quasi-separated fixture (max|eta| > 35, >= 100 entries exceeding +-35)
        rng = np.random.default_rng(42)
        n, p, K = 120, 4, 3
        X = rng.standard_normal((n, p))
        X_aug = np.column_stack([np.ones(n, dtype=np.float64), X])
        arm_idx = rng.integers(0, K, size=n)
        d = p + 1
        theta = rng.standard_normal((K - 1) * d) * 28.0
        eta = X_aug @ theta.reshape((K - 1, d)).T
        self.assertGreater(float(np.max(np.abs(eta))), 35.0)
        self.assertGreaterEqual(int(np.sum(np.abs(eta) > 35.0)), 100)

        _, old_grad = _legacy_clipped_multinomial_nll_and_grad(X_aug, arm_idx, K, theta)
        old_fd = _central_fd_grad(
            lambda th: _legacy_clipped_multinomial_nll_and_grad(X_aug, arm_idx, K, th),
            theta,
        )
        old_err = float(np.max(np.abs(old_grad - old_fd)))
        self.assertGreater(old_err, 10.0)

        _, new_grad = multinomial_logistic_nll_and_grad(X_aug, arm_idx, K, theta)
        new_fd = _central_fd_grad(
            lambda th: multinomial_logistic_nll_and_grad(X_aug, arm_idx, K, th),
            theta,
        )
        new_err = float(np.max(np.abs(new_grad - new_fd)))
        self.assertLess(new_err, 1e-6, f"Expected log-sum-exp grad error < 1e-6, got {new_err}")

        # Binary quasi-separated gradient check (max|eta| > 35)
        y_bin = (arm_idx > 0).astype(np.float64)
        beta_q = rng.standard_normal(d) * 25.0
        self.assertGreater(float(np.max(np.abs(X_aug @ beta_q))), 35.0)
        _, bg_ana = binary_logistic_nll_and_grad(X_aug, y_bin, beta_q)
        bg_fd = _central_fd_grad(lambda b: binary_logistic_nll_and_grad(X_aug, y_bin, b), beta_q)
        self.assertLess(float(np.max(np.abs(bg_ana - bg_fd))), 1e-6)

        # 2. Binary intercept-only N=100 (50/50) -> exact p_hat=0.5, beta=0, sum(T - p_hat)=0
        y_50 = np.array([0.0] * 50 + [1.0] * 50, dtype=np.float64)
        for X_const in (np.zeros((100, 1), dtype=np.float64), np.empty((100, 0), dtype=np.float64)):
            p_hat = fit_binary_logistic_mle(X_const, y_50)
            np.testing.assert_allclose(p_hat, 0.5, atol=1e-15)
            np.testing.assert_allclose(logit(p_hat), 0.0, atol=1e-15)
            self.assertAlmostEqual(float(np.sum(y_50 - p_hat)), 0.0, places=14)

        # 3. Healthy SYN-* static 2-arm OW exact balance + deterministic bytes
        synth_dir = self.base / "synth_2arm"
        generate_synthetic_cohort(EXAMPLE_PROTOCOL, seed=42, cases=400, out_dir=synth_dir)
        diag_a = self.base / "diag_a"
        diag_b = self.base / "diag_b"
        res_a, code_a = diagnose_cohort(EXAMPLE_PROTOCOL, synth_dir / "cohort.csv", weight_method="overlap", out_dir=diag_a)
        res_b, code_b = diagnose_cohort(EXAMPLE_PROTOCOL, synth_dir / "cohort.csv", weight_method="overlap", out_dir=diag_b)
        self.assertEqual((code_a, code_b), (0, 0))
        self.assertEqual(res_a["gate_status"], "passed")
        for fname in ("diagnostics_summary.json", "weighted_cohort.csv", "balance_diagnostics.csv"):
            self.assertEqual((diag_a / fname).read_bytes(), (diag_b / fname).read_bytes())
        sum_2 = json.loads((diag_a / "diagnostics_summary.json").read_text(encoding="utf-8"))
        self.assertLess(sum_2["max_abs_smd_weighted"], 1e-12)
        self.assertNotIn("optimizer_convergence_warnings", sum_2)

        # Healthy 3-arm generalized_overlap exact score equation + determinism
        proto_3 = json.loads(EXAMPLE_PROTOCOL.read_text(encoding="utf-8"))
        proto_3["treatment_strategies"].append({"id": "strategy_alt", "label": "Alt", "role": "experimental"})
        proto_3["estimand"]["target_estimand"] = "GENERALIZED_ATO"
        p3_path = self.base / "proto_3.json"
        p3_path.write_text(json.dumps(proto_3), encoding="utf-8")
        synth_3 = self.base / "synth_3"
        generate_synthetic_cohort(p3_path, seed=99, cases=600, out_dir=synth_3)
        df3 = pd.read_csv(synth_3 / "cohort.csv")
        covs3 = [c["name"] for c in proto_3["covariates"]]
        X3 = df3[covs3].to_numpy(dtype=np.float64)
        arm_map3 = {s["id"]: i for i, s in enumerate(proto_3["treatment_strategies"])}
        a3 = df3["treatment_arm"].map(arm_map3).to_numpy(dtype=np.int64)
        w3 = compute_weights(X3, a3, list(arm_map3.keys()), weight_method="generalized_overlap")
        self.assertTrue(w3.optimizer_converged)
        self.assertEqual(w3.optimizer_diagnostics, ())
        X3_aug = np.column_stack([np.ones(len(X3)), _standardize_design_matrix(X3)])
        Y3 = np.eye(3, dtype=np.float64)[a3]
        score_3 = (w3.propensity_matrix[:, 1:] - Y3[:, 1:]).T @ X3_aug
        self.assertLess(float(np.max(np.abs(score_3))), 1e-10)

        # 4. Healthy L2 / L3 / L4 synthetic cohorts pass deterministically with zero convergence warnings
        # L2 Sequential
        seq_p = json.loads(SEQUENTIAL_PROTOCOL.read_text(encoding="utf-8"))
        seq_p.update(enrollment_periods=4, trial_followup_periods=3)
        seq_p_path = self.base / "seq_p.json"
        seq_p_path.write_text(json.dumps(seq_p), encoding="utf-8")
        seq_c = self.base / "seq_c.csv"
        st.synth_sequential(seq_p_path, 42, 350, seq_c)
        st.run_sequential(seq_p_path, seq_c, self.base / "seq_1")
        st.run_sequential(seq_p_path, seq_c, self.base / "seq_2")
        for fname in ("sequential_estimates.json", "sequential_cif_comparison.svg"):
            self.assertEqual((self.base / "seq_1" / fname).read_bytes(), (self.base / "seq_2" / fname).read_bytes())
        seq_est = json.loads((self.base / "seq_1" / "sequential_estimates.json").read_text(encoding="utf-8"))
        self.assertNotIn("optimizer_convergence_warnings", seq_est)

        # L3 g-formula
        gf_p = json.loads(GFORMULA_PROTOCOL.read_text(encoding="utf-8"))
        gf_p.update(mc_size=2000, bootstrap_iterations=40, max_extrapolated_trajectory_fraction=0.1)
        gf_p_path = self.base / "gf_p.json"
        gf_p_path.write_text(json.dumps(gf_p), encoding="utf-8")
        gf_c = self.base / "gf_c.csv"
        gf.generate_synthetic_gformula_cohort(gf_p_path, 42, 300, gf_c)
        gf_data = gf.read_gformula_cohort(gf_c, gf_p)
        gf_r1 = gf.analyze_gformula(gf_data, gf_p, bootstrap=False)
        gf_r2 = gf.analyze_gformula(gf_data, gf_p, bootstrap=False)
        self.assertEqual(gf_r1["gate_status"], "passed")
        self.assertEqual(json_bytes(gf_r1), json_bytes(gf_r2))
        self.assertNotIn("optimizer_convergence_warnings", gf_r1)

        # L4 LTMLE
        lt_p = json.loads(LTMLE_PROTOCOL.read_text(encoding="utf-8"))
        lt_p["positivity_gate"] = {"max_cumulative_ipw": 500.0, "min_effective_sample_size": 15.0}
        lt_p_path = self.base / "lt_p.json"
        lt_p_path.write_text(json.dumps(lt_p), encoding="utf-8")
        lt_c = self.base / "lt_c.csv"
        lt.generate_synthetic_ltmle_cohort(lt_p_path, 42, 600, lt_c)
        lt_data = lt.read_ltmle_cohort(lt_c, lt_p)
        lt_r1 = lt.analyze_ltmle(lt_data, lt_p, bootstrap=False)
        lt_r2 = lt.analyze_ltmle(lt_data, lt_p, bootstrap=False)
        self.assertEqual(lt_r1["diagnostics"]["gate_status"], "passed")
        self.assertEqual(json_bytes(lt_r1), json_bytes(lt_r2))

    def test_syn_num_02_deterministic_single_thread_benchmark_and_budget_gate(self):
        """SYN-NUM-02 (Boundary): single-thread JSON benchmark report & explainable budget violation."""
        out_ok = self.base / "bench_ok.json"
        proc_ok = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "tte_numeric_perf_bench.py"), "--seed", "42", "--out-json", str(out_ok)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
        report = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(report["data_mode"], "synthetic_only")
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["budget_passed"])
        self.assertEqual(
            report["thread_env"],
            {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        self.assertGreater(report["total_wall_ms"], 0.0)
        self.assertGreater(report["peak_rss_mib"], 0.0)
        for key in (
            "weighting_3arm_generalized_overlap",
            "gformula_longitudinal_fit_and_sim",
            "sequential_trials_stacked_estimate",
        ):
            self.assertIn(key, report["workloads"])
            self.assertGreater(report["workloads"][key]["wall_ms"], 0.0)
            self.assertTrue(report["workloads"][key]["converged"])
        self.assertLess(report["workloads"]["weighting_3arm_generalized_overlap"]["quasi_sep_max_grad_abs_error"], 1e-6)
        raw_txt = out_ok.read_text(encoding="utf-8")
        self.assertNotIn("SYN-", raw_txt)
        self.assertNotIn("SIM-", raw_txt)

        # Low-budget fixture triggers deterministic exit 3 + explainable violations
        low_budget = self.base / "low_budget.json"
        low_budget.write_text(
            json.dumps(
                {
                    "max_total_wall_ms": 0.001,
                    "max_peak_rss_mib": 0.001,
                    "workloads": {"weighting_3arm_generalized_overlap": {"max_wall_ms": 0.001}},
                }
            ),
            encoding="utf-8",
        )
        out_fail = self.base / "bench_fail.json"
        proc_fail = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "tte_numeric_perf_bench.py"),
                "--seed",
                "42",
                "--budget-json",
                str(low_budget),
                "--out-json",
                str(out_fail),
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(proc_fail.returncode, 3, proc_fail.stderr)
        self.assertIn("PERF_BUDGET_EXCEEDED", proc_fail.stderr)
        fail_report = json.loads(out_fail.read_text(encoding="utf-8"))
        self.assertEqual(fail_report["status"], "budget_exceeded")
        self.assertFalse(fail_report["budget_passed"])
        viol_metrics = {(v["metric"], v["workload"]) for v in fail_report["violations"]}
        self.assertIn(("total_wall_ms", "all"), viol_metrics)
        self.assertIn(("peak_rss_mib", "all"), viol_metrics)
        self.assertIn(("wall_ms", "weighting_3arm_generalized_overlap"), viol_metrics)
        for v in fail_report["violations"]:
            self.assertGreater(v["excess"], 0.0)
            self.assertTrue(v["explanation"])

        # Invalid negative budget -> exit 2
        bad_budget = self.base / "bad_budget.json"
        bad_budget.write_text(json.dumps({"max_total_wall_ms": -5.0}), encoding="utf-8")
        proc_bad = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "tte_numeric_perf_bench.py"), "--budget-json", str(bad_budget)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc_bad.returncode, 2)
        self.assertIn("INVALID_PERF_BUDGET", proc_bad.stderr)

    def _assert_convergence_blocked(self, exc: GateBlockedError):
        self.assertEqual(exc.code, OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertEqual(exc.exit_code, 3)
        diag = getattr(exc, "diagnostics", None)
        self.assertIsInstance(diag, dict)
        self.assertFalse(diag["optimizer_converged"])
        for key in ("nit", "grad_norm", "optimizer_status", "optimizer_message"):
            self.assertIn(key, diag)
        # Must be strictly JSON-serializable without NaN/Inf
        encoded = json_bytes(diag)
        self.assertTrue(len(encoded) > 0)

    def test_syn_num_03_fail_closed_exit_3_zero_effect_output_and_non_syn_guard(self):
        """SYN-NUM-03 (Negative/Gate): complete separation, maxiter=1, and NaN/Inf -> exit 3 & zero effect files; non-SYN rejected."""
        # --- A. Complete linear separation (SYN-SEP-*) across all 3 estimators + CLI ---
        # A1. Weighting (binary diagnose CLI + 3-arm direct & CLI)
        sep_rows = []
        for i in range(80):
            x_age = -2.0 + 4.0 * (i / 79.0)
            arm = "strategy_active" if x_age > 0.0 else "strategy_control"
            sep_rows.append(
                {
                    "synthetic_case_id": f"SYN-SEP-{i + 1:04d}",
                    "treatment_arm": arm,
                    "duration_day": 120.0 + (i % 30),
                    "event_code": 1 if i % 5 == 0 else (2 if i % 7 == 0 else 0),
                    "x_age_std": round(x_age, 6),
                    "x_biomarker_std": round(float((i % 9) - 4) * 0.25, 6),
                    "x_comorbidity_bin": i % 2,
                    "x_high_risk_bin": (i // 2) % 2,
                }
            )
        sep_csv = self.base / "syn_sep_weighting.csv"
        with sep_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(sep_rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(sep_rows)

        diag_sep_out = self.base / "diag_sep_out"
        r_diag = self._run_cli(
            [
                "diagnose",
                "--protocol",
                str(EXAMPLE_PROTOCOL),
                "--cohort",
                str(sep_csv),
                "--weight-method",
                "overlap",
                "--out",
                str(diag_sep_out),
            ]
        )
        self.assertEqual(r_diag.returncode, 3, r_diag.stderr)
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, r_diag.stderr)
        self.assertFalse((diag_sep_out / "weighted_cohort.csv").exists())
        self.assertFalse((diag_sep_out / "estimates.json").exists())
        diag_sep_sum = json.loads((diag_sep_out / "diagnostics_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(diag_sep_sum["gate_status"], "blocked")
        self.assertFalse(diag_sep_sum["optimizer_converged"])
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, {f["code"] for f in diag_sep_sum["gate_failures"]})

        # 3-arm complete separation CLI
        proto_3 = json.loads(EXAMPLE_PROTOCOL.read_text(encoding="utf-8"))
        proto_3["treatment_strategies"].append({"id": "strategy_alt", "label": "Alt", "role": "experimental"})
        proto_3["estimand"]["target_estimand"] = "GENERALIZED_ATO"
        p3_path = self.base / "p3_sep.json"
        p3_path.write_text(json.dumps(proto_3), encoding="utf-8")
        sep3_rows = []
        for i, row in enumerate(sep_rows):
            r = dict(row)
            x_val = float(row["x_age_std"])
            r["treatment_arm"] = "strategy_control" if x_val < -0.6 else ("strategy_active" if x_val < 0.6 else "strategy_alt")
            sep3_rows.append(r)
        sep3_csv = self.base / "syn_sep_3arm.csv"
        with sep3_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(sep3_rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(sep3_rows)
        diag_sep3_out = self.base / "diag_sep3_out"
        r_diag3 = self._run_cli(
            [
                "diagnose",
                "--protocol",
                str(p3_path),
                "--cohort",
                str(sep3_csv),
                "--weight-method",
                "generalized_overlap",
                "--out",
                str(diag_sep3_out),
            ]
        )
        self.assertEqual(r_diag3.returncode, 3, r_diag3.stderr)
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, r_diag3.stderr)
        self.assertFalse((diag_sep3_out / "weighted_cohort.csv").exists())

        # A2. g-formula CLI complete separation (SYN-SEP-*)
        gf_p = json.loads(GFORMULA_PROTOCOL.read_text(encoding="utf-8"))
        gf_p.update(mc_size=2000, bootstrap_iterations=40)
        gf_p_path = self.base / "gf_sep_p.json"
        gf_p_path.write_text(json.dumps(gf_p), encoding="utf-8")
        gf_sep_csv = self.base / "gf_sep_cohort.csv"
        with gf_sep_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["subject_id", "period", "treatment", "event", "censored", "baseline_risk", "biomarker"],
                lineterminator="\n",
            )
            w.writeheader()
            for i in range(60):
                for k in range(3):
                    bm = -1.5 + 3.0 * ((i + 0.1 * k) / 60.0)
                    trt = 1 if bm >= 0.0 else 0
                    ev = 1 if (k == 2 and i % 6 == 0) else 0
                    w.writerow(
                        {
                            "subject_id": f"SYN-SEP-{i + 1:04d}",
                            "period": k,
                            "treatment": trt,
                            "event": ev,
                            "censored": 0,
                            "baseline_risk": float(i % 2),
                            "biomarker": round(bm, 6),
                        }
                    )
        gf_sep_out = self.base / "gf_sep_out"
        r_gf = self._run_cli(
            ["run-gformula", "--protocol", str(gf_p_path), "--cohort", str(gf_sep_csv), "--out", str(gf_sep_out)]
        )
        self.assertEqual(r_gf.returncode, 3, r_gf.stderr)
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, r_gf.stderr)
        self.assertFalse((gf_sep_out / "gformula_estimates.json").exists())
        self.assertFalse((gf_sep_out / "gformula_cif_curves.svg").exists())
        gf_nc = json.loads((gf_sep_out / "gformula_natural_course.json").read_text(encoding="utf-8"))
        self.assertEqual(gf_nc["error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertFalse(gf_nc["optimizer_converged"])
        self.assertIsNone(gf_nc["estimates"])

        # A3. sequential_trials CLI complete separation (SYN-SEP-*)
        seq_p = json.loads(SEQUENTIAL_PROTOCOL.read_text(encoding="utf-8"))
        seq_p.update(enrollment_periods=2, trial_followup_periods=2)
        seq_p_path = self.base / "seq_sep_p.json"
        seq_p_path.write_text(json.dumps(seq_p), encoding="utf-8")
        seq_sep_csv = self.base / "seq_sep_cohort.csv"
        with seq_sep_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["subject_id", "period", "treatment", "event", "censored", "visit_observed", "baseline_risk"],
                lineterminator="\n",
            )
            w.writeheader()
            for i in range(80):
                # Strict complete separation at enrollment starts: baseline_risk > 0 iff treatment == 1
                if i < 40:
                    risk = -2.0 + 1.5 * (i / 39.0)
                    for t in range(3):
                        w.writerow(
                            {
                                "subject_id": f"SYN-SEP-{i + 1:04d}",
                                "period": t,
                                "treatment": 0,
                                "event": 1 if (t == 2 and i < 10) else 0,
                                "censored": 0,
                                "visit_observed": 1,
                                "baseline_risk": round(risk, 6),
                            }
                        )
                else:
                    risk = 0.5 + 1.5 * ((i - 40) / 39.0)
                    init_t = 0 if i < 60 else 1
                    for t in range(3):
                        trt = 1 if t >= init_t else 0
                        # Keep period 0 untreated subjects at risk <= 0 so starts remain strictly separated
                        r_val = round(-0.2 - 0.01 * i, 6) if (t == 0 and init_t == 1) else round(risk, 6)
                        w.writerow(
                            {
                                "subject_id": f"SYN-SEP-{i + 1:04d}",
                                "period": t,
                                "treatment": trt,
                                "event": 1 if (t == 2 and i < 50) else 0,
                                "censored": 0,
                                "visit_observed": 1,
                                "baseline_risk": r_val,
                            }
                        )
        seq_sep_out = self.base / "seq_sep_out"
        r_seq = self._run_cli(
            ["run-sequential", "--protocol", str(seq_p_path), "--cohort", str(seq_sep_csv), "--out", str(seq_sep_out)]
        )
        self.assertEqual(r_seq.returncode, 3, r_seq.stderr)
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, r_seq.stderr)
        self.assertFalse((seq_sep_out / "sequential_estimates.json").exists())
        self.assertFalse((seq_sep_out / "sequential_cif_comparison.svg").exists())
        seq_diag = json.loads((seq_sep_out / "sequential_diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(seq_diag["error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertFalse(seq_diag["optimizer_converged"])

        # --- B. maxiter=1 forcing res.success == False across all 3 estimators ---
        rng = np.random.default_rng(123)
        Xh = rng.standard_normal((120, 3))
        Xh_aug = np.column_stack([np.ones(120), Xh])
        yh = (rng.random(120) < 1.0 / (1.0 + np.exp(-(0.8 * Xh[:, 0] - 0.6 * Xh[:, 1])))).astype(float)
        ah = rng.integers(0, 3, size=120)

        for label, fn in (
            ("weighting.bin.maxiter1", lambda: fit_binary_logistic_mle(Xh, yh, max_iter=1)),
            ("weighting.multi.maxiter1", lambda: fit_multinomial_logistic_mle(Xh, ah, 3, max_iter=1)),
            ("gformula.bin.maxiter1", lambda: gf._fit(Xh_aug, yh, "binary", maxiter=1)),
            ("gformula.multi.maxiter1", lambda: gf._multinomial_fit(Xh_aug, ah, [1, 2], maxiter=1)),
            ("sequential.bin.maxiter1", lambda: st._logistic_fit(Xh_aug, yh, maxiter=1)),
        ):
            with self.subTest(case=label):
                with self.assertRaises(GateBlockedError) as ctx:
                    fn()
                self._assert_convergence_blocked(ctx.exception)
                self.assertEqual(ctx.exception.diagnostics["nit"], 1)

        # Also verify run_gformula & run_sequential write ZERO effect outputs on maxiter=1
        gf_h_csv = self.base / "gf_h.csv"
        gf.generate_synthetic_gformula_cohort(gf_p_path, 42, 200, gf_h_csv)
        orig_gf_fit = gf._fit
        with mock.patch.object(gf, "_fit", side_effect=lambda X, y, kind: orig_gf_fit(X, y, kind, maxiter=1)):
            gf_m1_out = self.base / "gf_m1_out"
            with self.assertRaises(GateBlockedError) as ctx_gf:
                gf.run_gformula(gf_p_path, gf_h_csv, gf_m1_out)
            self._assert_convergence_blocked(ctx_gf.exception)
            self.assertFalse((gf_m1_out / "gformula_estimates.json").exists())
            self.assertFalse((gf_m1_out / "gformula_cif_curves.svg").exists())

        seq_h_csv = self.base / "seq_h.csv"
        st.synth_sequential(seq_p_path, 42, 250, seq_h_csv)
        orig_seq_fit = st._logistic_fit
        with mock.patch.object(st, "_logistic_fit", side_effect=lambda X, y, w=None: orig_seq_fit(X, y, w, maxiter=1)):
            seq_m1_out = self.base / "seq_m1_out"
            with self.assertRaises(GateBlockedError) as ctx_seq:
                st.run_sequential(seq_p_path, seq_h_csv, seq_m1_out)
            self._assert_convergence_blocked(ctx_seq.exception)
            self.assertFalse((seq_m1_out / "sequential_estimates.json").exists())
            self.assertFalse((seq_m1_out / "sequential_cif_comparison.svg").exists())

        # --- C. Injected NaN / Inf across all 3 estimators ---
        X_nan = Xh.copy()
        X_nan[0, 0] = np.nan
        X_inf = Xh.copy()
        X_inf[0, 0] = np.inf
        X_aug_nan = np.column_stack([np.ones(120), X_nan])
        X_aug_inf = np.column_stack([np.ones(120), X_inf])
        for label, fn in (
            ("weighting.bin.nan", lambda: fit_binary_logistic_mle(X_nan, yh)),
            ("weighting.multi.inf", lambda: fit_multinomial_logistic_mle(X_inf, ah, 3)),
            ("gformula.bin.nan", lambda: gf._fit(X_aug_nan, yh, "binary")),
            ("gformula.multi.inf", lambda: gf._multinomial_fit(X_aug_inf, ah, [1, 2])),
            ("sequential.bin.nan", lambda: st._logistic_fit(X_aug_nan, yh)),
            ("sequential.bin.inf_w", lambda: st._logistic_fit(Xh_aug, yh, np.full(120, np.inf))),
        ):
            with self.subTest(case=label):
                with self.assertRaises(GateBlockedError) as ctx:
                    fn()
                self._assert_convergence_blocked(ctx.exception)
                self.assertFalse(ctx.exception.diagnostics["grad_norm_finite"])
                self.assertEqual(ctx.exception.diagnostics["optimizer_status"], 3)

        # --- D. Non-SYN-* inputs continue fail-closed exit 2 rejection ---
        bad_gf_csv = self.base / "real_gf.csv"
        bad_gf_csv.write_text(
            "subject_id,period,treatment,event,censored,baseline_risk,biomarker\nREAL-001,0,0,0,0,0.0,0.5\n",
            encoding="utf-8",
        )
        r_bad_gf = self._run_cli(
            ["run-gformula", "--protocol", str(gf_p_path), "--cohort", str(bad_gf_csv), "--out", str(self.base / "bad_gf_out")]
        )
        self.assertEqual(r_bad_gf.returncode, 2)
        self.assertIn("GFORMULA_SYNTHETIC_ONLY", r_bad_gf.stderr)
        self.assertFalse((self.base / "bad_gf_out").exists())

        bad_seq_csv = self.base / "real_seq.csv"
        bad_seq_csv.write_text(
            "subject_id,period,treatment,event,censored,visit_observed,baseline_risk\nPATIENT-001,0,0,0,0,1,0.0\n",
            encoding="utf-8",
        )
        r_bad_seq = self._run_cli(
            ["run-sequential", "--protocol", str(seq_p_path), "--cohort", str(bad_seq_csv), "--out", str(self.base / "bad_seq_out")]
        )
        self.assertEqual(r_bad_seq.returncode, 2)
        self.assertIn("SEQUENTIAL_TRIALS_SYNTHETIC_ONLY", r_bad_seq.stderr)
        self.assertFalse((self.base / "bad_seq_out").exists())

        bad_w_csv = self.base / "real_w.csv"
        bad_w_csv.write_text(
            "subject_id,treatment_arm,duration_day,event_code,x_age_std,x_biomarker_std,x_comorbidity_bin,x_high_risk_bin\n"
            "PATIENT-001,strategy_control,100,0,0.1,0.2,0,1\n",
            encoding="utf-8",
        )
        r_bad_w = self._run_cli(
            [
                "diagnose",
                "--protocol",
                str(EXAMPLE_PROTOCOL),
                "--cohort",
                str(bad_w_csv),
                "--weight-method",
                "overlap",
                "--out",
                str(self.base / "bad_w_out"),
            ],
            env_extra={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1"},
        )
        self.assertEqual(r_bad_w.returncode, 2)
        self.assertIn("SYNTHETIC_INSTANCE_ONLY", r_bad_w.stderr)
        self.assertFalse((self.base / "bad_w_out").exists())

    def test_syn_num_04_reversible_option_b_rollback_and_ci_anti_orphan_guard(self):
        """SYN-NUM-04 (Rollback & Orphan Guard): EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0 degrades cleanly + 0 CI orphans."""
        # Invalid boolean flag fails closed
        with mock.patch.dict(os.environ, {OPTIMIZER_CONVERGENCE_ENV_FLAG: "not_a_bool"}):
            with self.assertRaises(ContractError) as ctx_flag:
                is_strict_optimizer_convergence_enabled()
            self.assertEqual(ctx_flag.exception.code, "INVALID_CONVERGENCE_POLICY_FLAG")

        # Prepare small healthy cohorts for Option B maxiter=1 rollback tests across all 3 estimators
        rng = np.random.default_rng(77)
        X_sep = np.linspace(-2.0, 2.0, 60).reshape(-1, 1)
        arm_sep = np.where(X_sep[:, 0] < -0.6, 0, np.where(X_sep[:, 0] < 0.6, 1, 2))

        with mock.patch.dict(os.environ, {OPTIMIZER_CONVERGENCE_ENV_FLAG: "0"}):
            self.assertFalse(is_strict_optimizer_convergence_enabled())

            # 1. Weighting Option B rollback: warns + optimizer_converged=False (never silently pretending success)
            with warnings.catch_warnings(record=True) as caught_w:
                warnings.simplefilter("always")
                wres = compute_weights(X_sep, arm_sep, ["a0", "a1", "a2"], weight_method="generalized_overlap")
            self.assertFalse(wres.optimizer_converged)
            self.assertTrue(len(wres.optimizer_diagnostics) >= 1)
            self.assertEqual(wres.optimizer_diagnostics[0]["policy_mode"], POLICY_MODE_WARNING_OPTION_B)
            self.assertFalse(wres.optimizer_diagnostics[0]["optimizer_converged"])
            self.assertTrue(any("OPTIMIZER_CONVERGENCE_WARNING" in str(w.message) for w in caught_w))

            # diagnose_cohort surfaces optimizer_converged=False in diagnostics_summary.json
            synth_dir = self.base / "rb_synth"
            generate_synthetic_cohort(EXAMPLE_PROTOCOL, seed=42, cases=250, out_dir=synth_dir)
            orig_bin_fit = fit_binary_logistic_mle
            with mock.patch(
                "emulatrx_tte.weighting.fit_binary_logistic_mle",
                side_effect=lambda X, y, **kw: orig_bin_fit(X, y, max_iter=1),
            ):
                with warnings.catch_warnings(record=True) as caught_d:
                    warnings.simplefilter("always")
                    diag_rb_out = self.base / "diag_rb_out"
                    _dres, _dcode = diagnose_cohort(
                        EXAMPLE_PROTOCOL,
                        synth_dir / "cohort.csv",
                        weight_method="overlap",
                        out_dir=diag_rb_out,
                    )
            self.assertTrue(any("OPTIMIZER_CONVERGENCE_WARNING" in str(w.message) for w in caught_d))
            diag_rb_sum = json.loads((diag_rb_out / "diagnostics_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(diag_rb_sum["optimizer_converged"])
            self.assertTrue(diag_rb_sum["optimizer_convergence_warnings"])

            # 2. g-formula Option B rollback: warns + optimizer_converged=False + red banner in HTML
            gf_p = json.loads(GFORMULA_PROTOCOL.read_text(encoding="utf-8"))
            gf_p.update(mc_size=2000, bootstrap_iterations=40, max_extrapolated_trajectory_fraction=0.1)
            gf_p_path = self.base / "gf_rb_p.json"
            gf_p_path.write_text(json.dumps(gf_p), encoding="utf-8")
            gf_csv = self.base / "gf_rb.csv"
            gf.generate_synthetic_gformula_cohort(gf_p_path, 42, 250, gf_csv)
            orig_gf_fit = gf._fit
            gf_rb_out = self.base / "gf_rb_out"
            with mock.patch.object(gf, "_fit", side_effect=lambda X, y, kind: orig_gf_fit(X, y, kind, maxiter=1)):
                with warnings.catch_warnings(record=True) as caught_gf:
                    warnings.simplefilter("always")
                    try:
                        gf.run_gformula(gf_p_path, gf_csv, gf_rb_out)
                    except GateBlockedError as exc:
                        # Calibration or positivity gate may still block; optimizer gate must NOT have raised!
                        self.assertNotEqual(exc.code, OPTIMIZER_CONVERGENCE_ERROR_CODE)
            self.assertTrue(any("OPTIMIZER_CONVERGENCE_WARNING" in str(w.message) for w in caught_gf))
            gf_rb_nc = json.loads((gf_rb_out / "gformula_natural_course.json").read_text(encoding="utf-8"))
            self.assertFalse(gf_rb_nc["optimizer_converged"])
            self.assertTrue(gf_rb_nc["optimizer_convergence_warnings"])
            gf_rb_html = (gf_rb_out / "gformula_report.html").read_text(encoding="utf-8")
            self.assertIn("optimizer_converged=false", gf_rb_html)

            # 3. sequential_trials Option B rollback: warns + optimizer_converged=False + red banner in HTML
            seq_p = json.loads(SEQUENTIAL_PROTOCOL.read_text(encoding="utf-8"))
            seq_p.update(enrollment_periods=3, trial_followup_periods=3)
            seq_p_path = self.base / "seq_rb_p.json"
            seq_p_path.write_text(json.dumps(seq_p), encoding="utf-8")
            seq_csv = self.base / "seq_rb.csv"
            st.synth_sequential(seq_p_path, 42, 300, seq_csv)
            orig_seq_fit = st._logistic_fit
            seq_rb_out = self.base / "seq_rb_out"
            with mock.patch.object(st, "_logistic_fit", side_effect=lambda X, y, w=None: orig_seq_fit(X, y, w, maxiter=1)):
                with warnings.catch_warnings(record=True) as caught_seq:
                    warnings.simplefilter("always")
                    try:
                        st.run_sequential(seq_p_path, seq_csv, seq_rb_out)
                    except GateBlockedError as exc:
                        self.assertNotEqual(exc.code, OPTIMIZER_CONVERGENCE_ERROR_CODE)
            self.assertTrue(any("OPTIMIZER_CONVERGENCE_WARNING" in str(w.message) for w in caught_seq))
            seq_rb_diag = json.loads((seq_rb_out / "sequential_diagnostics.json").read_text(encoding="utf-8"))
            self.assertFalse(seq_rb_diag["optimizer_converged"])
            self.assertTrue(seq_rb_diag["optimizer_convergence_warnings"])
            seq_rb_html = (seq_rb_out / "sequential_report.html").read_text(encoding="utf-8")
            if (seq_rb_out / "sequential_estimates.json").exists():
                self.assertIn("optimizer_converged=false", seq_rb_html)
                seq_rb_est = json.loads((seq_rb_out / "sequential_estimates.json").read_text(encoding="utf-8"))
                self.assertFalse(seq_rb_est["optimizer_converged"])
                self.assertTrue(seq_rb_est["optimizer_convergence_warnings"])

        # 4. CI anti-orphan guard registration (scripts/tte_ci_shards.py)
        covered_files = tte_ci_shards.assert_no_orphan_test_files()
        self.assertIn("test_tte_numeric_convergence.py", covered_files)
        all_ids = tte_ci_shards.discover_ids()
        self.assertEqual(len(all_ids), len(set(all_ids)))
        num_ids = [tid for tid in all_ids if tid.startswith("test_tte_numeric_convergence.")]
        self.assertGreaterEqual(len(num_ids), 4)
        self.assertTrue(any("test_syn_num_01_" in tid for tid in num_ids))
        self.assertTrue(any("test_syn_num_02_" in tid for tid in num_ids))
        self.assertTrue(any("test_syn_num_03_" in tid for tid in num_ids))
        self.assertTrue(any("test_syn_num_04_" in tid for tid in num_ids))

    def test_round1_b1_gformula_scale_invariant_complete_separation(self):
        """Blocking 1 regression: scaled binary (X=+-100, +-1e-4, +-1e4), scaled 3-class (-100/0/+100),
        and scaled SYN-SEP-* g-formula CLI deterministically fail closed with OPTIMIZER_CONVERGENCE_FAILED."""
        for scale in (1e-4, 1.0, 100.0, 1e4):
            with self.subTest(binary_scale=scale):
                X_bin = np.column_stack([np.ones(120), np.where(np.arange(120) < 60, -scale, scale)])
                y_bin = np.where(np.arange(120) < 60, 0.0, 1.0)
                with self.assertRaises(GateBlockedError) as ctx:
                    gf._fit(X_bin, y_bin, "binary")
                self._assert_convergence_blocked(ctx.exception)
                self.assertEqual(ctx.exception.diagnostics["optimizer_status"], 4)

        for scale in (1e-2, 1.0, 100.0):
            with self.subTest(multinomial_scale=scale):
                X_tri = np.column_stack([np.ones(120), np.repeat([-scale, 0.0, scale], 40)])
                y_tri = np.repeat([0, 1, 2], 40)
                with self.assertRaises(GateBlockedError) as ctx:
                    gf._multinomial_fit(X_tri, y_tri, [1, 2])
                self._assert_convergence_blocked(ctx.exception)
                self.assertEqual(ctx.exception.diagnostics["optimizer_status"], 4)

        # Scaled SYN-SEP-* g-formula CLI cohort (biomarker = -100 / +100)
        gf_p = json.loads(GFORMULA_PROTOCOL.read_text(encoding="utf-8"))
        gf_p.update(mc_size=2000, bootstrap_iterations=40)
        gf_p_path = self.base / "gf_scaled_sep_p.json"
        gf_p_path.write_text(json.dumps(gf_p), encoding="utf-8")
        gf_sep_csv = self.base / "gf_scaled_sep_cohort.csv"
        with gf_sep_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["subject_id", "period", "treatment", "event", "censored", "baseline_risk", "biomarker"],
                lineterminator="\n",
            )
            w.writeheader()
            for i in range(60):
                bm = -100.0 if i < 30 else 100.0
                trt = 0 if i < 30 else 1
                for k in range(3):
                    w.writerow(
                        {
                            "subject_id": f"SYN-SEP-{i + 1:04d}",
                            "period": k,
                            "treatment": trt,
                            "event": 1 if (k == 2 and i % 6 == 0) else 0,
                            "censored": 0,
                            "baseline_risk": float(i % 2),
                            "biomarker": bm,
                        }
                    )
        gf_sep_out = self.base / "gf_scaled_sep_out"
        r_gf = self._run_cli(
            ["run-gformula", "--protocol", str(gf_p_path), "--cohort", str(gf_sep_csv), "--out", str(gf_sep_out)]
        )
        self.assertEqual(r_gf.returncode, 3, r_gf.stderr)
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, r_gf.stderr)
        self.assertFalse((gf_sep_out / "gformula_estimates.json").exists())
        self.assertFalse((gf_sep_out / "gformula_cif_curves.svg").exists())
        gf_nc = json.loads((gf_sep_out / "gformula_natural_course.json").read_text(encoding="utf-8"))
        self.assertEqual(gf_nc["error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertFalse(gf_nc["optimizer_converged"])
        self.assertIsNone(gf_nc["estimates"])
        self.assertEqual(gf_nc["optimizer_status"], 4)

    def test_round1_b2_healthy_zero_drift_parity_and_unconverged_status2_gate(self):
        """Blocking 2 regression: exact byte-for-byte parity vs origin/main@dc43dd1d on healthy
        sequential (seed=42, 350 cases, 4 enrollment, 3 follow-up) & g-formula cohorts, while still
        blocking unconverged status=2 failures."""
        # 1. Sequential healthy parity against verbatim origin/main@dc43dd1d baseline _logistic_fit
        seq_p = json.loads(SEQUENTIAL_PROTOCOL.read_text(encoding="utf-8"))
        seq_p.update(enrollment_periods=4, trial_followup_periods=3)
        seq_p_path = self.base / "seq_parity_p.json"
        seq_p_path.write_text(json.dumps(seq_p), encoding="utf-8")
        seq_c = self.base / "seq_parity_c.csv"
        st.synth_sequential(seq_p_path, 42, 350, seq_c)

        out_head = self.base / "seq_parity_head"
        st.run_sequential(seq_p_path, seq_c, out_head)

        def _origin_main_logistic_fit(X, y, w=None):
            w_arr = np.ones(len(y)) if w is None else np.asarray(w)
            def loss(b):
                z = X @ b
                p = expit(z)
                return np.logaddexp(0, z) @ w_arr - (y * z) @ w_arr, X.T @ (w_arr * (p - y))
            fit = minimize(loss, np.zeros(X.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 300})
            return fit.x

        out_base = self.base / "seq_parity_base"
        with mock.patch.object(st, "_logistic_fit", side_effect=_origin_main_logistic_fit):
            st.run_sequential(seq_p_path, seq_c, out_base)

        for fname in (
            "sequential_estimates.json",
            "sequential_diagnostics.json",
            "sequential_cif_comparison.svg",
            "sequential_report.html",
        ):
            head_raw = (out_head / fname).read_bytes()
            base_raw = (out_base / fname).read_bytes()
            self.assertEqual(
                hashlib.sha256(head_raw).hexdigest(),
                hashlib.sha256(base_raw).hexdigest(),
                f"Byte drift detected vs origin/main@dc43dd1d in {fname}",
            )
            self.assertEqual(head_raw, base_raw)

        head_est = json.loads((out_head / "sequential_estimates.json").read_text(encoding="utf-8"))
        base_est = json.loads((out_base / "sequential_estimates.json").read_text(encoding="utf-8"))
        self.assertEqual(head_est["risk_difference"], base_est["risk_difference"])
        # Exact 0-byte / 0-ULP parity vs origin/main is asserted above; allow cross-platform BLAS jitter (~1.6e-10) vs macOS anchor.
        self.assertAlmostEqual(head_est["risk_difference"], 0.0017325014266581507, delta=1e-8)

        # 2. G-formula healthy parity against verbatim origin/main@dc43dd1d baseline _fit
        gf_p = json.loads(GFORMULA_PROTOCOL.read_text(encoding="utf-8"))
        gf_p.update(mc_size=2000, bootstrap_iterations=40, max_extrapolated_trajectory_fraction=0.1)
        gf_p_path = self.base / "gf_parity_p.json"
        gf_p_path.write_text(json.dumps(gf_p), encoding="utf-8")
        gf_c = self.base / "gf_parity_c.csv"
        gf.generate_synthetic_gformula_cohort(gf_p_path, 42, 300, gf_c)
        gf_data = gf.read_gformula_cohort(gf_c, gf_p)
        gf_head = gf.analyze_gformula(gf_data, gf_p, bootstrap=False)

        def _origin_main_gf_fit(X, y, kind):
            X_arr = np.asarray(X, float)
            y_arr = np.asarray(y, float)
            if kind == "continuous":
                b = np.linalg.lstsq(X_arr, y_arr, rcond=None)[0]
                rank = np.linalg.matrix_rank(X_arr)
                sigma = float(np.sqrt(np.sum((y_arr - X_arr @ b) ** 2) / max(len(y_arr) - rank, 1)))
                return b, sigma
            def fun(b):
                z = X_arr @ b
                p = expit(z)
                ridge = 1e-6 * np.dot(b[1:], b[1:])
                loss = np.logaddexp(0, z).sum() - y_arr @ z + ridge
                grad = X_arr.T @ (p - y_arr)
                grad[1:] += 2e-6 * b[1:]
                return float(loss), grad
            fit = minimize(fun, np.zeros(X_arr.shape[1]), jac=True, method="L-BFGS-B")
            return fit.x, 0.0

        with mock.patch.object(gf, "_fit", side_effect=_origin_main_gf_fit):
            gf_base = gf.analyze_gformula(gf_data, gf_p, bootstrap=False)
        self.assertEqual(json_bytes(gf_head), json_bytes(gf_base))

        # 3. Unconverged status=2 (non-zero gradient or nit=0) MUST still fail closed
        rng = np.random.default_rng(7)
        Xh = np.column_stack([np.ones(100), rng.standard_normal((100, 2))])
        yh = rng.integers(0, 2, size=100).astype(float)
        for bad_res in (
            OptimizeResult(x=np.zeros(3), success=False, status=2, nit=5, message="Desired error not necessarily achieved due to precision loss."),
            OptimizeResult(x=np.zeros(3), success=False, status=2, nit=0, message="Desired error not necessarily achieved due to precision loss."),
        ):
            with mock.patch("scipy.optimize.minimize", return_value=bad_res):
                with self.assertRaises(GateBlockedError) as ctx:
                    st._logistic_fit(Xh, yh)
                self._assert_convergence_blocked(ctx.exception)

    def test_round1_nb1_subgroup_hte_preserves_optimizer_convergence_diagnostics(self):
        """Non-blocking 1 regression: subgroup_hte preserves OPTIMIZER_CONVERGENCE_FAILED and
        structured diagnostics (nit, grad_norm, optimizer_status) when a stratum fails convergence."""
        rng = np.random.default_rng(33)
        n = 500
        marker = rng.integers(0, 2, n)
        age = rng.normal(65.0, 10.0, n)
        risk = rng.integers(0, 2, n)
        age_z = (age - 65.0) / 10.0
        ps = 1.0 / (1.0 + np.exp(-(0.5 * age_z + 0.2 * risk)))
        arm = rng.binomial(1, ps)
        # Induce strict complete separation ONLY in marker == 1 stratum
        sep_mask = marker == 1
        arm[sep_mask] = (age[sep_mask] >= 65.0).astype(int)
        primary_time = rng.exponential(1.0 / (0.0045 * np.exp(0.2 * age_z)))
        competing_time = rng.exponential(1.0 / 0.0012, n)
        time_day = np.minimum(np.minimum(primary_time, competing_time), 180.0)
        event = np.where(
            (primary_time < competing_time) & (primary_time < 180.0),
            1,
            np.where((competing_time < primary_time) & (competing_time < 180.0), 2, 0),
        )
        frame = pd.DataFrame(
            {
                "synthetic_case_id": [f"SYN-SEP-{i + 1:06d}" for i in range(n)],
                "treatment_idx": arm,
                "treatment_arm": np.where(arm == 1, "strategy_active", "strategy_control"),
                "duration_day": time_day,
                "event_code": event,
                "biomarker_pos": marker,
                "age": age,
                "risk_bin": risk,
            }
        )
        csv_path = self.base / "subgroup_sep.csv"
        frame.to_csv(csv_path, index=False)

        raw = copy.deepcopy(json.loads(EXAMPLE_PROTOCOL.read_text(encoding="utf-8")))
        raw["covariates"] = [
            {"name": "biomarker_pos", "type": "binary", "assessed_day_offset": 0},
            {"name": "age", "type": "continuous", "assessed_day_offset": 0},
            {"name": "risk_bin", "type": "binary", "assessed_day_offset": 0},
        ]
        raw["prespecified_subgroups"] = [{"variable": "biomarker_pos", "label": "Biomarker", "kind": "binary"}]
        raw["followup"]["horizon_days"] = [90.0]
        raw["followup"]["administrative_end_day"] = 220.0
        raw["estimand"]["diagnostic_gates"]["min_ess_ratio"] = 0.1
        proto = validate_protocol_dict(raw)

        res = analyze_subgroup_hte(proto, csv_path, overall_gate_passed=True, seed=42, bootstrap_iterations=25)
        assert_no_row_level_data(res)
        svg = render_subgroup_svg(res)
        strata = res["subgroups"][0]["strata"]
        healthy_row, sep_row = strata[0], strata[1]

        # Healthy stratum stays PASS without extra optimizer failure fields
        self.assertEqual(healthy_row["gate_status"], "PASS")
        self.assertNotIn("optimizer_convergence_diagnostics", healthy_row)

        # Separated stratum is blocked, emits no effect, and preserves structured optimizer diagnostics
        self.assertEqual(sep_row["gate_status"], "SUBGROUP_GATE_BLOCKED")
        self.assertIsNone(sep_row["rr_cif"])
        self.assertIsNone(sep_row["rd_cif"])
        self.assertIn("PROPENSITY_SEPARATION", sep_row["block_reasons"])
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, sep_row["block_reasons"])
        self.assertFalse(sep_row["optimizer_converged"])
        self.assertEqual(sep_row["optimizer_error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        opt_diag = sep_row["optimizer_convergence_diagnostics"]
        self.assertEqual(opt_diag["error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertIsInstance(opt_diag["nit"], int)
        self.assertIn("grad_norm", opt_diag)
        self.assertEqual(opt_diag["optimizer_status"], 4)
        self.assertTrue(opt_diag["optimizer_message"])
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, svg)
        self.assertNotIn("SYN-", svg)

    def test_round2_b1_tiny_scale_lp_separation_and_full_cli_gate(self):
        """Round-2 Blocking 1 regression: optimizer-independent HiGHS LP separation certificate
        catches tiny-scale separation (+-1e-8 binary, +-1e-10 sequential, -0.0001/0/+0.0001 3-class,
        and 300-case full CLI tiny_sep=+-1e-8) while keeping benign +-100 / +-1e-8 zero false positives."""
        # 1. Binary g-formula tiny scale +-1e-8 and shifted 1000 +- 1e-8
        y_bin = np.where(np.arange(120) < 60, 0.0, 1.0)
        for vals in (
            np.where(np.arange(120) < 60, -1e-8, 1e-8),
            np.where(np.arange(120) < 60, 1000.0 - 1e-8, 1000.0 + 1e-8),
        ):
            X_tiny = np.column_stack([np.ones(120), vals])
            with self.assertRaises(GateBlockedError) as ctx:
                gf._fit(X_tiny, y_bin, "binary")
            self._assert_convergence_blocked(ctx.exception)
            self.assertEqual(ctx.exception.diagnostics["optimizer_status"], 4)

        # 2. Sequential binary tiny scale +-1e-10 (including weighted case with zero-weight outliers)
        X_seq_tiny = np.column_stack([np.ones(120), np.where(np.arange(120) < 60, -1e-10, 1e-10)])
        with self.assertRaises(GateBlockedError) as ctx:
            st._logistic_fit(X_seq_tiny, y_bin)
        self._assert_convergence_blocked(ctx.exception)
        self.assertEqual(ctx.exception.diagnostics["optimizer_status"], 4)

        X_seq_w = np.vstack([X_seq_tiny, [[1.0, 1e-10], [1.0, -1e-10]]])
        y_seq_w = np.concatenate([y_bin, [0.0, 1.0]])
        w_seq_w = np.concatenate([np.ones(120), [0.0, 0.0]])
        with self.assertRaises(GateBlockedError) as ctx:
            st._logistic_fit(X_seq_w, y_seq_w, w_seq_w)
        self._assert_convergence_blocked(ctx.exception)
        self.assertEqual(ctx.exception.diagnostics["optimizer_status"], 4)

        # 3. 3-class g-formula tiny scale -0.0001 / 0 / +0.0001 (40 per class)
        X_tri_tiny = np.column_stack([np.ones(120), np.repeat([-1e-4, 0.0, 1e-4], 40)])
        y_tri_tiny = np.repeat([0, 1, 2], 40)
        with self.assertRaises(GateBlockedError) as ctx:
            gf._multinomial_fit(X_tri_tiny, y_tri_tiny, [1, 2])
        self._assert_convergence_blocked(ctx.exception)
        self.assertEqual(ctx.exception.diagnostics["optimizer_status"], 4)

        # 4. Benign non-separated +-1e-8 and +-100 -> zero false positives
        rng = np.random.default_rng(42)
        for scale in (1e-8, 100.0):
            with self.subTest(benign_scale=scale):
                Xb = np.column_stack([np.ones(200), rng.choice([-scale, scale], size=200)])
                yb = rng.binomial(1, 0.5, size=200).astype(float)
                yt = rng.integers(0, 3, size=200)
                gf._fit(Xb, yb, "binary")
                gf._multinomial_fit(Xb, yt, [1, 2])
                st._logistic_fit(Xb, yb)

        # 5. Full 300-case SYN-* g-formula CLI with tiny_sep=+-1e-8 determining treatment + 2 valid interventions
        base_gf_p = json.loads(GFORMULA_PROTOCOL.read_text(encoding="utf-8"))
        base_gf_p.update(mc_size=2000, bootstrap_iterations=40, max_extrapolated_trajectory_fraction=0.1)
        p_gen = self.base / "gf_tiny_gen_p.json"
        p_gen.write_text(json.dumps(base_gf_p), encoding="utf-8")
        c_raw = self.base / "gf_tiny_raw.csv"
        gf.generate_synthetic_gformula_cohort(p_gen, 42, 300, c_raw)

        tiny_p = copy.deepcopy(base_gf_p)
        tiny_p["baseline_covariates"].append({"name": "tiny_sep", "assessed_period_offset": 0})
        tiny_p["interventions"] = [tiny_p["interventions"][0], tiny_p["interventions"][1]]
        p_tiny = self.base / "gf_tiny_cli_p.json"
        p_tiny.write_text(json.dumps(tiny_p), encoding="utf-8")

        c_tiny = self.base / "gf_tiny_cli.csv"
        with c_raw.open("r", encoding="utf-8", newline="") as fin, c_tiny.open("w", encoding="utf-8", newline="") as fout:
            rows = list(csv.DictReader(fin))
            sids = sorted({r["subject_id"] for r in rows})
            half = len(sids) // 2
            sid_sign = {sid: (1 if idx >= half else 0) for idx, sid in enumerate(sids)}
            writer = csv.DictWriter(fout, fieldnames=[*rows[0].keys(), "tiny_sep"], lineterminator="\n")
            writer.writeheader()
            for r in rows:
                sgn = sid_sign[r["subject_id"]]
                r["tiny_sep"] = "1e-8" if sgn == 1 else "-1e-8"
                r["treatment"] = str(sgn)
                writer.writerow(r)

        out_tiny = self.base / "gf_tiny_cli_out"
        proc = self._run_cli(
            ["run-gformula", "--protocol", str(p_tiny), "--cohort", str(c_tiny), "--out", str(out_tiny)]
        )
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, proc.stderr)
        self.assertFalse((out_tiny / "gformula_estimates.json").exists())
        self.assertFalse((out_tiny / "gformula_cif_curves.svg").exists())
        nc = json.loads((out_tiny / "gformula_natural_course.json").read_text(encoding="utf-8"))
        self.assertEqual(nc["error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertFalse(nc["optimizer_converged"])
        self.assertEqual(nc["optimizer_status"], 4)
        self.assertIsNone(nc["estimates"])

    def test_round2_b2_subgroup_bootstrap_single_failure_strict_and_rollback(self):
        """Round-2 Blocking 2 regression: injecting 1 real separated bootstrap refit out of 50 must
        block the stratum under Option A strict mode (with <5 masking intact and full diagnostics),
        and retain failure count/diagnostics/warnings without silent swallowing under env=0 rollback."""
        rng = np.random.default_rng(33)
        n = 1200
        marker = rng.integers(0, 2, n)
        age = rng.normal(65.0, 10.0, n)
        risk = rng.integers(0, 2, n)
        age_z = (age - 65.0) / 10.0
        ps = 1.0 / (1.0 + np.exp(-(0.55 * age_z + 0.20 * risk)))
        arm = rng.binomial(1, ps)
        primary_time = rng.exponential(1.0 / (0.0046 * np.exp(0.25 * age_z)))
        competing_time = rng.exponential(1.0 / 0.0012, n)
        time_day = np.minimum(np.minimum(primary_time, competing_time), 180.0)
        event = np.where(
            (primary_time < competing_time) & (primary_time < 180.0),
            1,
            np.where((competing_time < primary_time) & (competing_time < 180.0), 2, 0),
        )
        # Ensure stratum 0 control arm has exactly 3 primary events before day 90 so <5 masking is also verified
        ctrl0_idx = np.where((marker == 0) & (arm == 0))[0]
        event[ctrl0_idx] = 0
        time_day[ctrl0_idx] = 150.0
        event[ctrl0_idx[:3]] = 1
        time_day[ctrl0_idx[:3]] = 45.0

        frame = pd.DataFrame(
            {
                "synthetic_case_id": [f"SYN-BOOT-{i + 1:06d}" for i in range(n)],
                "treatment_idx": arm,
                "treatment_arm": np.where(arm == 1, "strategy_active", "strategy_control"),
                "duration_day": time_day,
                "event_code": event,
                "biomarker_pos": marker,
                "age": age,
                "risk_bin": risk,
            }
        )
        csv_path = self.base / "subgroup_boot_sep.csv"
        frame.to_csv(csv_path, index=False)

        raw = copy.deepcopy(json.loads(EXAMPLE_PROTOCOL.read_text(encoding="utf-8")))
        raw["covariates"] = [
            {"name": "biomarker_pos", "type": "binary", "assessed_day_offset": 0},
            {"name": "age", "type": "continuous", "assessed_day_offset": 0},
            {"name": "risk_bin", "type": "binary", "assessed_day_offset": 0},
        ]
        raw["prespecified_subgroups"] = [{"variable": "biomarker_pos", "label": "Biomarker", "kind": "binary"}]
        raw["followup"]["horizon_days"] = [90.0]
        raw["followup"]["administrative_end_day"] = 220.0
        raw["estimand"]["diagnostic_gates"]["min_ess_ratio"] = 0.1
        proto = validate_protocol_dict(raw)

        orig_fit = sh._fit
        calls = {"n": 0}

        def inject_first_bootstrap_separation(X, arm_vec, eps):
            calls["n"] += 1
            # Call 1 is stratum 0 main fit; call 2 is stratum 0 bootstrap iteration 0 (1 of 50)
            if calls["n"] == 2:
                X_sep = X.copy()
                X_sep[:, 0] = np.where(arm_vec == 1, 10.0, -10.0)
                return orig_fit(X_sep, arm_vec, eps)
            return orig_fit(X, arm_vec, eps)

        # 1. Default strict mode (Option A: EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=1)
        with mock.patch.object(sh, "_fit", side_effect=inject_first_bootstrap_separation):
            res_strict = analyze_subgroup_hte(
                proto, csv_path, overall_gate_passed=True, seed=42, bootstrap_iterations=50
            )
        assert_no_row_level_data(res_strict)
        svg_strict = render_subgroup_svg(res_strict)
        s0, s1 = res_strict["subgroups"][0]["strata"]

        self.assertEqual(s0["events_control"], "<5")
        self.assertEqual(s0["gate_status"], "SUBGROUP_GATE_BLOCKED")
        self.assertEqual(s0["balance_light"], "RED")
        for key in ("rr_cif", "rr_ci_lower", "rr_ci_upper", "rd_cif", "rd_ci_lower", "rd_ci_upper", "log_rr_variance"):
            self.assertIsNone(s0[key])
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, s0["block_reasons"])
        self.assertFalse(s0["optimizer_converged"])
        self.assertEqual(s0["optimizer_error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertEqual(s0["bootstrap_optimizer_failure_count"], 1)
        self.assertEqual(len(s0["bootstrap_optimizer_failures"]), 1)
        bf = s0["bootstrap_optimizer_failures"][0]
        self.assertEqual(bf["bootstrap_index"], 0)
        self.assertEqual(bf["error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertEqual(bf["optimizer_status"], 4)
        self.assertIsInstance(bf["nit"], int)
        self.assertIn("grad_norm", bf)
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, svg_strict)
        self.assertNotIn("SYN-", svg_strict)
        # Healthy unaffected stratum stays PASS with zero extra failure fields
        self.assertEqual(s1["gate_status"], "PASS")
        self.assertNotIn("bootstrap_optimizer_failure_count", s1)

        # 2. Emergency rollback mode (EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0): retains 80% PASS + diagnostics
        calls["n"] = 0
        with mock.patch.dict(os.environ, {OPTIMIZER_CONVERGENCE_ENV_FLAG: "0"}):
            with mock.patch.object(sh, "_fit", side_effect=inject_first_bootstrap_separation):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res_rb = analyze_subgroup_hte(
                        proto, csv_path, overall_gate_passed=True, seed=42, bootstrap_iterations=50
                    )
        assert_no_row_level_data(res_rb)
        render_subgroup_svg(res_rb)
        rb0 = res_rb["subgroups"][0]["strata"][0]
        self.assertEqual(rb0["events_control"], "<5")
        self.assertEqual(rb0["gate_status"], "PASS")
        self.assertIsNotNone(rb0["rr_cif"])
        self.assertIsNotNone(rb0["rr_ci_lower"])
        self.assertFalse(rb0["optimizer_converged"])
        self.assertEqual(rb0["optimizer_error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertEqual(rb0["bootstrap_optimizer_failure_count"], 1)
        self.assertEqual(len(rb0["bootstrap_optimizer_failures"]), 1)
        self.assertEqual(rb0["bootstrap_optimizer_failures"][0]["bootstrap_index"], 0)
        self.assertEqual(rb0["bootstrap_optimizer_failures"][0]["optimizer_status"], 4)
        self.assertTrue(rb0["optimizer_convergence_warnings"])
        self.assertTrue(any("OPTIMIZER_CONVERGENCE_WARNING" in str(w.message) for w in caught))

    def test_round3_b1_small_relative_margin_dual_layer_certificate_and_overlap_guard(self):
        """Round-3 Blocking 1 regression: dual-layer (1D exact + unbounded min-L1 HiGHS LP +
        Decimal-60 verification) catches arbitrarily small relative positive margins (binary
        [-1, 0, 1e-10, 1] x {1, 1e-8, 1e8}, 3-class [-1,0]/[1e-10,2e-10]/[1], multivariate 2D
        1e-10 gap, and 300-case CLI [-1e-8, 0, 1e-18, 1e-8]) while rejecting overlapping controls."""
        # 1. Binary 120 rows: x=[-1(30), 0(30), 1e-10(30), 1(30)], y=[0(60), 1(60)]
        x_base = np.concatenate([np.full(30, -1.0), np.zeros(30), np.full(30, 1e-10), np.ones(30)])
        y_bin = np.where(np.arange(120) < 60, 0.0, 1.0)
        for scale in (1.0, 1e-8, 1e8, 1e-100, 1e100):
            with self.subTest(binary_rel_scale=scale):
                X = np.column_stack([np.ones(120), x_base * scale])
                self.assertTrue(has_binary_complete_separation_lp(X, y_bin))
                if 1e-12 <= scale <= 1e12:
                    with self.assertRaises(GateBlockedError) as ctx_gf:
                        gf._fit(X, y_bin, "binary")
                    self._assert_convergence_blocked(ctx_gf.exception)
                    self.assertEqual(ctx_gf.exception.diagnostics["optimizer_status"], 4)
                    with self.assertRaises(GateBlockedError) as ctx_st:
                        st._logistic_fit(X, y_bin)
                    self._assert_convergence_blocked(ctx_st.exception)
                    self.assertEqual(ctx_st.exception.diagnostics["optimizer_status"], 4)

        # 2. 3-class ordered fixture: class 0 at [-1, 0], class 1 at [1e-10, 2e-10], class 2 at [1]
        x_tri = np.concatenate([
            np.full(20, -1.0), np.zeros(20),
            np.full(20, 1e-10), np.full(20, 2e-10),
            np.ones(40),
        ])
        y_tri = np.repeat([0, 1, 2], 40)
        for scale in (1.0, 1e-8, 1e8):
            with self.subTest(multinomial_rel_scale=scale):
                X3 = np.column_stack([np.ones(120), x_tri * scale])
                self.assertTrue(has_multinomial_complete_separation_lp(X3, y_tri, [0, 1, 2]))
                with self.assertRaises(GateBlockedError) as ctx_m:
                    gf._multinomial_fit(X3, y_tri, [1, 2])
                self._assert_convergence_blocked(ctx_m.exception)
                self.assertEqual(ctx_m.exception.diagnostics["optimizer_status"], 4)

        # 3. Multivariate 2D small-relative-margin (1e-10) where every 1D column overlaps
        rng = np.random.default_rng(7)
        u = rng.uniform(-1.0, 1.0, 120)
        X2d = np.column_stack([np.ones(120), 0.5 * (x_base + u), 0.5 * (x_base - u)])
        self.assertGreaterEqual(float(np.max(X2d[y_bin == 0, 1])), float(np.min(X2d[y_bin == 1, 1])))
        self.assertGreaterEqual(float(np.max(X2d[y_bin == 0, 2])), float(np.min(X2d[y_bin == 1, 2])))
        self.assertTrue(has_binary_complete_separation_lp(X2d, y_bin))
        with self.assertRaises(GateBlockedError) as ctx_2d:
            gf._fit(X2d, y_bin, "binary")
        self._assert_convergence_blocked(ctx_2d.exception)
        self.assertEqual(ctx_2d.exception.diagnostics["optimizer_status"], 4)
        with self.assertRaises(GateBlockedError) as ctx_2d_seq:
            st._logistic_fit(X2d, y_bin)
        self._assert_convergence_blocked(ctx_2d_seq.exception)
        self.assertEqual(ctx_2d_seq.exception.diagnostics["optimizer_status"], 4)

        # Ultra-tiny 2D diagonal gap (1e-12) and near-collinear correlated 2D (u +- 1e-9*s)
        x_12 = np.concatenate([np.full(30, -1.0), np.zeros(30), np.full(30, 1e-12), np.ones(30)])
        X2d_12 = np.column_stack([np.ones(120), 0.5 * (x_12 + u), 0.5 * (x_12 - u)])
        self.assertTrue(has_binary_complete_separation_lp(X2d_12, y_bin))
        with self.assertRaises(GateBlockedError) as ctx_2d_12:
            gf._fit(X2d_12, y_bin, "binary")
        self._assert_convergence_blocked(ctx_2d_12.exception)

        s_corr = np.where(np.arange(120) < 60, -1.0, 1.0)
        X2d_corr = np.column_stack([np.ones(120), u + 1e-9 * s_corr, u - 1e-9 * s_corr])
        self.assertTrue(has_binary_complete_separation_lp(X2d_corr, y_bin))
        with self.assertRaises(GateBlockedError) as ctx_2d_corr:
            gf._fit(X2d_corr, y_bin, "binary")
        self._assert_convergence_blocked(ctx_2d_corr.exception)

        u3 = rng.uniform(-1.0, 1.0, 120)
        X2d3 = np.column_stack([np.ones(120), 0.5 * (x_tri + u3), 0.5 * (x_tri - u3)])
        self.assertTrue(has_multinomial_complete_separation_lp(X2d3, y_tri, [0, 1, 2]))
        with self.assertRaises(GateBlockedError) as ctx_2d3:
            gf._multinomial_fit(X2d3, y_tri, [1, 2])
        self._assert_convergence_blocked(ctx_2d3.exception)
        self.assertEqual(ctx_2d3.exception.diagnostics["optimizer_status"], 4)

        # 4. Overlapping negative controls (1D & 2D): control at 0 vs treated at {0, -1e-10, -1e-8} -> MUST return False
        for treated_val in (0.0, -1e-10, -1e-8):
            with self.subTest(overlap_treated=treated_val):
                x_ov = np.concatenate([np.full(30, -1.0), np.zeros(30), np.full(30, treated_val), np.ones(30)])
                X_ov = np.column_stack([np.ones(120), x_ov])
                self.assertFalse(has_binary_complete_separation_lp(X_ov, y_bin))
                gf._fit(X_ov, y_bin, "binary")
                st._logistic_fit(X_ov, y_bin)
                X_ov2d = np.column_stack([np.ones(120), 0.5 * (x_ov + u), 0.5 * (x_ov - u)])
                self.assertFalse(has_binary_complete_separation_lp(X_ov2d, y_bin))

        x_ov3 = np.concatenate([np.full(20, -1.0), np.zeros(20), np.zeros(20), np.full(20, 2e-10), np.ones(40)])
        X_ov3 = np.column_stack([np.ones(120), x_ov3])
        self.assertFalse(has_multinomial_complete_separation_lp(X_ov3, y_tri, [0, 1, 2]))
        gf._multinomial_fit(X_ov3, y_tri, [1, 2])

        # 5. Full 300-case SYN-* g-formula CLI with 4-level tiny_sep (-1e-8, 0, 1e-18, 1e-8) + 2 valid interventions
        base_gf_p = json.loads(GFORMULA_PROTOCOL.read_text(encoding="utf-8"))
        base_gf_p.update(mc_size=2000, bootstrap_iterations=40, max_extrapolated_trajectory_fraction=0.1)
        p_gen = self.base / "gf_r3_gen_p.json"
        p_gen.write_text(json.dumps(base_gf_p), encoding="utf-8")
        c_raw = self.base / "gf_r3_raw.csv"
        gf.generate_synthetic_gformula_cohort(p_gen, 42, 300, c_raw)

        r3_p = copy.deepcopy(base_gf_p)
        r3_p["baseline_covariates"].append({"name": "tiny_sep", "assessed_period_offset": 0})
        r3_p["interventions"] = [r3_p["interventions"][0], r3_p["interventions"][1]]
        p_r3 = self.base / "gf_r3_cli_p.json"
        p_r3.write_text(json.dumps(r3_p), encoding="utf-8")

        c_r3 = self.base / "gf_r3_cli.csv"
        levels = ["-1e-8", "0", "1e-18", "1e-8"]
        with c_raw.open("r", encoding="utf-8", newline="") as fin, c_r3.open("w", encoding="utf-8", newline="") as fout:
            rows = list(csv.DictReader(fin))
            sids = sorted({r["subject_id"] for r in rows})
            sid_lvl = {sid: levels[idx % 4] for idx, sid in enumerate(sids)}
            writer = csv.DictWriter(fout, fieldnames=[*rows[0].keys(), "tiny_sep"], lineterminator="\n")
            writer.writeheader()
            for r in rows:
                lv = sid_lvl[r["subject_id"]]
                r["tiny_sep"] = lv
                r["treatment"] = "1" if float(lv) > 5e-19 else "0"
                writer.writerow(r)

        out_r3 = self.base / "gf_r3_cli_out"
        proc = self._run_cli(
            ["run-gformula", "--protocol", str(p_r3), "--cohort", str(c_r3), "--out", str(out_r3)]
        )
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, proc.stderr)
        self.assertFalse((out_r3 / "gformula_estimates.json").exists())
        self.assertFalse((out_r3 / "gformula_cif_curves.svg").exists())
        nc = json.loads((out_r3 / "gformula_natural_course.json").read_text(encoding="utf-8"))
        self.assertEqual(nc["error_code"], OPTIMIZER_CONVERGENCE_ERROR_CODE)
        self.assertFalse(nc["optimizer_converged"])
        self.assertEqual(nc["optimizer_status"], 4)
        self.assertIsNone(nc["estimates"])

    def test_a2_finding_01_large_n_2400_fsum_recheck_and_anti_false_pass(self):
        """A2-FINDING-01 regression (PR #77 x PR #78): preserve strict original acceptance tolerance
        orig_tol = max(tol, 1e-14 * n), using trigger_tol = max(orig_tol, 1e-12 * n) strictly to
        trigger exact math.fsum gradient verification/polish. Proves BOTH:
          1) Anti-false-block: n=2400 cond~1.0 grouped binary cohorts (real & simulated +4.76e-11
             BLAS dgemv summation jitter) converge with nit << 100 and exact grad_fsum <= orig_tol;
          2) Anti-false-pass: synthetic mid-band cohort with orig_tol < grad_fsum <= trigger_tol
             (~1.909e-10 in (2.4e-11, 2.4e-9]) NEVER passes early (even under lucky BLAS cancellation),
             strictly triggers GateBlockedError / CLI exit 3 with zero effect output, and n=2400
             complete separation remains strictly blocked."""
        n = 2400
        orig_tol = max(1e-13, 1e-14 * float(n))  # 2.4e-11
        trigger_tol = max(orig_tol, 1e-12 * float(n))  # 2.4e-9

        def _make_grouped_2x2(n00: int, n01: int, n10: int, n11: int) -> tuple[np.ndarray, np.ndarray]:
            x = np.concatenate([np.zeros(n00), np.ones(n10), np.zeros(n01), np.ones(n11)])
            y = np.concatenate([np.zeros(n00 + n10), np.ones(n01 + n11)])
            return x[:, None], y

        # 1. Anti-false-block: real grouped n=2400 cohorts mimicking PR #78 observational_confounded bootstrap
        #    (S=0 stacked above S=1 so partial sums climb to O(n) in BLAS dgemv)
        real_cases = [
            (840, 945, 207, 408),  # Apple Silicon Accelerate seed=17 repro
            (648, 1003, 593, 156),  # Apple Silicon Accelerate seed=31 repro
            (900, 300, 300, 900),  # exact symmetric cond=1.0
            (720, 480, 360, 840),  # mildly confounded cond=1.0
        ]
        for counts in real_cases:
            with self.subTest(anti_false_block_counts=counts):
                X_g, y_g = _make_grouped_2x2(*counts)
                X_aug = np.column_stack([np.ones(n), _standardize_design_matrix(X_g)])
                self.assertLess(float(np.linalg.cond(X_aug)), 1.05)
                recorded: list[dict] = []
                orig_handler = wt.handle_optimizer_convergence

                def _spy_handler(**kwargs):
                    recorded.append(dict(kwargs))
                    return orig_handler(**kwargs)

                with mock.patch.object(wt, "handle_optimizer_convergence", side_effect=_spy_handler):
                    wres = compute_weights(X_g, y_g.astype(np.int64), ["target", "source"], weight_method="overlap")
                self.assertTrue(wres.optimizer_converged)
                self.assertEqual(wres.optimizer_diagnostics, ())
                self.assertEqual(len(recorded), 1)
                self.assertTrue(recorded[0]["converged"])
                self.assertLess(recorded[0]["nit"], 20)
                self.assertLessEqual(recorded[0]["grad_norm"], orig_tol)
                p_hat = wres.propensity_matrix[:, 1]
                exact_gn = float(np.max(np.abs(_exact_binary_grad(X_aug, p_hat - y_g))))
                self.assertLessEqual(exact_gn, orig_tol)
                # Verify exact theoretical 2x2 MLE probabilities (zero drift)
                n00, n01, n10, n11 = counts
                self.assertAlmostEqual(float(np.mean(p_hat[X_g[:, 0] == 0.0])), n01 / (n00 + n01), places=12)
                self.assertAlmostEqual(float(np.mean(p_hat[X_g[:, 0] == 1.0])), n11 / (n10 + n11), places=12)

        # 2. Cross-platform deterministic BLAS ULP jitter simulation (+4.76e-11 > orig_tol=2.4e-11):
        #    reproduces ARM64 dgemv rounding oscillation even on x86_64 CI and proves math.fsum passes cleanly.
        X_sym, y_sym = _make_grouped_2x2(900, 300, 300, 900)
        X_sym_aug = np.column_stack([np.ones(n), _standardize_design_matrix(X_sym)])
        orig_nll_grad = wt.binary_logistic_nll_and_grad
        jitter_calls = {"injected": 0}

        def _noisy_blas_nll_grad(Xa: np.ndarray, yy: np.ndarray, b: np.ndarray):
            nll_v, g_v = orig_nll_grad(Xa, yy, b)
            if float(np.max(np.abs(g_v))) <= orig_tol:
                jitter_calls["injected"] += 1
                g_v = g_v + np.array([4.762402e-11, -3.14e-11], dtype=np.float64)
            return nll_v, g_v

        recorded_noisy: list[dict] = []
        orig_handler = wt.handle_optimizer_convergence
        with mock.patch.object(wt, "binary_logistic_nll_and_grad", side_effect=_noisy_blas_nll_grad), mock.patch.object(
            wt,
            "handle_optimizer_convergence",
            side_effect=lambda **kw: (recorded_noisy.append(dict(kw)), orig_handler(**kw))[1],
        ):
            p_noisy = fit_binary_logistic_mle(X_sym, y_sym)
        self.assertGreaterEqual(jitter_calls["injected"], 1)
        self.assertEqual(len(recorded_noisy), 1)
        self.assertTrue(recorded_noisy[0]["converged"])
        self.assertLess(recorded_noisy[0]["nit"], 20)
        self.assertLessEqual(recorded_noisy[0]["grad_norm"], orig_tol)
        self.assertLessEqual(float(np.max(np.abs(_exact_binary_grad(X_sym_aug, p_noisy - y_sym)))), orig_tol)

        # 3. Anti-false-pass (mid-band counterexample): orig_tol < grad_fsum <= trigger_tol MUST NOT pass!
        #    On symmetric (900, 300, 300, 900) n=2400, nit=4 yields deterministic exact grad_fsum ~ 1.909e-10,
        #    strictly inside (orig_tol=2.4e-11, trigger_tol=2.4e-9].
        with self.assertRaises(GateBlockedError) as ctx_mid:
            fit_binary_logistic_mle(X_sym, y_sym, max_iter=4)
        self._assert_convergence_blocked(ctx_mid.exception)
        self.assertEqual(ctx_mid.exception.diagnostics["optimizer_status"], 1)
        self.assertEqual(ctx_mid.exception.diagnostics["nit"], 4)
        mid_gn = float(ctx_mid.exception.diagnostics["grad_norm"])
        self.assertGreater(mid_gn, orig_tol)
        self.assertLessEqual(mid_gn, trigger_tol)

        # Unconstrained max_iter=100 must NOT stop early at nit=4 (proves in-loop trigger band refuses early pass)
        recorded_full: list[dict] = []
        with mock.patch.object(
            wt,
            "handle_optimizer_convergence",
            side_effect=lambda **kw: (recorded_full.append(dict(kw)), orig_handler(**kw))[1],
        ):
            fit_binary_logistic_mle(X_sym, y_sym, max_iter=100)
        self.assertTrue(recorded_full[0]["converged"])
        self.assertGreaterEqual(recorded_full[0]["nit"], 5)
        self.assertLessEqual(recorded_full[0]["grad_norm"], orig_tol)

        # Even if BLAS falsely under-reports grad_blas <= orig_tol (lucky cancellation) when true grad_fsum
        # is in (orig_tol, trigger_tol], math.fsum verification STILL blocks!
        def _underreporting_blas_nll_grad(Xa: np.ndarray, yy: np.ndarray, b: np.ndarray):
            nll_v, g_v = orig_nll_grad(Xa, yy, b)
            gn = float(np.max(np.abs(g_v)))
            if orig_tol < gn <= trigger_tol:
                g_v = np.full_like(g_v, 5.0e-12)
            return nll_v, g_v

        with mock.patch.object(wt, "binary_logistic_nll_and_grad", side_effect=_underreporting_blas_nll_grad):
            with self.assertRaises(GateBlockedError) as ctx_lucky:
                fit_binary_logistic_mle(X_sym, y_sym, max_iter=4)
        self._assert_convergence_blocked(ctx_lucky.exception)
        self.assertGreater(float(ctx_lucky.exception.diagnostics["grad_norm"]), orig_tol)
        self.assertLessEqual(float(ctx_lucky.exception.diagnostics["grad_norm"]), trigger_tol)

        # End-to-end CLI exit 3 with ZERO effect output when optimizer exhausts inside (orig_tol, trigger_tol]
        proto_2400 = json.loads(EXAMPLE_PROTOCOL.read_text(encoding="utf-8"))
        proto_2400["covariates"] = [{"name": "x_age_std", "type": "binary", "assessed_day_offset": 0}]
        p_mid_path = self.base / "a2_midband_proto.json"
        p_mid_path.write_text(json.dumps(proto_2400), encoding="utf-8")
        c_mid_path = self.base / "a2_midband_cohort.csv"
        with c_mid_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["synthetic_case_id", "treatment_arm", "duration_day", "event_code", "x_age_std"],
                lineterminator="\n",
            )
            writer.writeheader()
            for idx in range(n):
                writer.writerow(
                    {
                        "synthetic_case_id": f"SYN-A2-{idx + 1:04d}",
                        "treatment_arm": "strategy_active" if int(y_sym[idx]) == 1 else "strategy_control",
                        "duration_day": 180.0,
                        "event_code": 1 if (idx % 10 == 0) else 0,
                        "x_age_std": int(X_sym[idx, 0]),
                    }
                )
        out_mid = self.base / "a2_midband_out"
        orig_fit_bin = wt.fit_binary_logistic_mle
        with mock.patch.object(
            wt,
            "fit_binary_logistic_mle",
            side_effect=lambda X, y, **kw: orig_fit_bin(X, y, max_iter=4),
        ):
            rc_mid = tte_cli.main(
                [
                    "diagnose",
                    "--protocol",
                    str(p_mid_path),
                    "--cohort",
                    str(c_mid_path),
                    "--weight-method",
                    "overlap",
                    "--out",
                    str(out_mid),
                ]
            )
        self.assertEqual(rc_mid, 3)
        self.assertFalse((out_mid / "weighted_cohort.csv").exists())
        self.assertFalse((out_mid / "estimates.json").exists())
        mid_diag = json.loads((out_mid / "diagnostics_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(mid_diag["gate_status"], "blocked")
        self.assertFalse(mid_diag["optimizer_converged"])
        self.assertIn(OPTIMIZER_CONVERGENCE_ERROR_CODE, {g["code"] for g in mid_diag["gate_failures"]})

        # 4. Large-n=2400 complete separation MUST STILL strictly block (optimizer_status=4)
        X_sep_2400 = np.concatenate([np.zeros(1200), np.ones(1200)])[:, None]
        y_sep_2400 = np.concatenate([np.zeros(1200), np.ones(1200)])
        with self.assertRaises(GateBlockedError) as ctx_sep_2400:
            fit_binary_logistic_mle(X_sep_2400, y_sep_2400)
        self._assert_convergence_blocked(ctx_sep_2400.exception)
        self.assertEqual(ctx_sep_2400.exception.diagnostics["optimizer_status"], 4)

        # 5. Large-n=2400 3-arm sorted multinomial converges cleanly with exact math.fsum score <= orig_gtol
        rng3 = np.random.default_rng(42)
        X_m3 = rng3.integers(0, 2, size=n).astype(float)[:, None]
        arm_m3 = np.concatenate([np.zeros(800, dtype=np.int64), np.ones(800, dtype=np.int64), np.full(800, 2, dtype=np.int64)])
        ps_m3 = fit_multinomial_logistic_mle(X_m3, arm_m3, 3)
        X_m3_aug = np.column_stack([np.ones(n), _standardize_design_matrix(X_m3)])
        Y_m3 = np.eye(3, dtype=np.float64)[arm_m3]
        exact_m3 = float(np.max(np.abs(_exact_multinomial_grad(X_m3_aug, ps_m3[:, 1:] - Y_m3[:, 1:]))))
        self.assertLessEqual(exact_m3, max(1e-11, 1e-13 * float(n), 1e-9))


if __name__ == "__main__":
    unittest.main()
