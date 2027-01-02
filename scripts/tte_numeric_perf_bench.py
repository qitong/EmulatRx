#!/usr/bin/env python3
"""Deterministic single-thread hot-path performance benchmark for core emulatrx_tte estimators.

Orthogonal to PR #59 CI test sharding (`scripts/tte_ci_shards.py`): measures single-thread
wall-time (ms) and peak RSS (MiB) across weighting, parametric g-formula, and sequential target
trials on fixed synthetic SYN-* fixtures, with optional configurable budget verification.
"""

from __future__ import annotations

import os

# Enforce single-thread BLAS/OpenMP determinism BEFORE importing numpy/scipy.
_THREAD_ENV_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
for _key in (*_THREAD_ENV_KEYS, "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import copy
import json
import math
from pathlib import Path
import platform
import re
import resource
import sys
import tempfile
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from emulatrx_tte import gformula as gf
from emulatrx_tte import sequential_trials as st
from emulatrx_tte._common import is_strict_number, json_bytes, read_strict_json
from emulatrx_tte.weighting import compute_weights, multinomial_logistic_nll_and_grad

_SYN_ID_RE = re.compile(r"(?i)(?<![A-Za-z0-9])(?:SYN|SIM)-[A-Za-z0-9_*-]+")


def peak_rss_mib() -> float:
    """Return process peak resident set size in MiB across macOS (bytes) and Linux (KiB)."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _assert_no_subject_id_leak(payload: object) -> None:
    if isinstance(payload, dict):
        for k, v in payload.items():
            _assert_no_subject_id_leak(k)
            _assert_no_subject_id_leak(v)
    elif isinstance(payload, list):
        for item in payload:
            _assert_no_subject_id_leak(item)
    elif isinstance(payload, str) and _SYN_ID_RE.search(payload):
        raise ValueError(f"Subject identifier token leaked into benchmark output: {payload!r}")


def _bench_weighting(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = 600
    X = rng.standard_normal((n, 4))
    logits = np.column_stack(
        [
            np.zeros(n),
            0.15 + 0.50 * X[:, 0] - 0.35 * X[:, 1] + 0.25 * X[:, 2] - 0.20 * X[:, 3],
            -0.10 - 0.30 * X[:, 0] + 0.45 * X[:, 1] - 0.25 * X[:, 2] + 0.30 * X[:, 3],
        ]
    )
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    u = rng.random(n)
    arm_idx = (u > probs[:, 0]).astype(np.int64) + (u > (probs[:, 0] + probs[:, 1])).astype(np.int64)

    # Quasi-separated 3-arm N=120 analytic vs central finite-difference gradient check
    rng_q = np.random.default_rng(seed + 101)
    Xq = rng_q.standard_normal((120, 4))
    Xq_aug = np.column_stack([np.ones(120, dtype=np.float64), Xq])
    arm_q = rng_q.integers(0, 3, size=120)
    theta_q = rng_q.standard_normal(2 * 5) * 15.0

    t0 = time.perf_counter()
    w3 = compute_weights(X, arm_idx, ["arm_0", "arm_1", "arm_2"], weight_method="generalized_overlap")
    w2 = compute_weights(X, (arm_idx > 0).astype(np.int64), ["arm_0", "arm_1"], weight_method="overlap")
    _nll_q, g_ana = multinomial_logistic_nll_and_grad(Xq_aug, arm_q, 3, theta_q)
    eps = 1e-6
    g_fd = np.zeros_like(theta_q)
    for j in range(theta_q.size):
        tp = theta_q.copy()
        tm = theta_q.copy()
        tp[j] += eps
        tm[j] -= eps
        g_fd[j] = (
            multinomial_logistic_nll_and_grad(Xq_aug, arm_q, 3, tp)[0]
            - multinomial_logistic_nll_and_grad(Xq_aug, arm_q, 3, tm)[0]
        ) / (2.0 * eps)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    max_grad_err = float(np.max(np.abs(g_ana - g_fd)))
    return {
        "wall_ms": round(elapsed_ms, 3),
        "cases": n,
        "arms": 3,
        "converged": bool(w3.optimizer_converged and w2.optimizer_converged),
        "quasi_sep_max_grad_abs_error": max_grad_err,
    }


def _bench_gformula(seed: int) -> dict:
    base = json.loads((ROOT / "examples" / "tte_gformula_v1.json").read_text(encoding="utf-8"))
    proto = copy.deepcopy(base)
    proto.update(mc_size=2000, bootstrap_iterations=40, seed=seed, max_extrapolated_trajectory_fraction=0.1)
    with tempfile.TemporaryDirectory(prefix="emulatrx-bench-gf-") as tmp:
        root = Path(tmp)
        p_path = root / "protocol.json"
        c_path = root / "cohort.csv"
        p_path.write_bytes(json_bytes(proto))
        gf.generate_synthetic_gformula_cohort(p_path, seed, 300, c_path)
        data = gf.read_gformula_cohort(c_path, proto)
        t0 = time.perf_counter()
        result = gf.analyze_gformula(data, proto, bootstrap=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "wall_ms": round(elapsed_ms, 3),
        "cases": 300,
        "mc_size": 2000,
        "gate_status": result["gate_status"],
        "converged": result.get("optimizer_converged", True),
    }


def _bench_sequential(seed: int) -> dict:
    base = json.loads((ROOT / "examples" / "tte_sequential_v1.json").read_text(encoding="utf-8"))
    proto = copy.deepcopy(base)
    proto.update(enrollment_periods=4, trial_followup_periods=3)
    with tempfile.TemporaryDirectory(prefix="emulatrx-bench-seq-") as tmp:
        root = Path(tmp)
        p_path = root / "protocol.json"
        c_path = root / "cohort.csv"
        p_path.write_bytes(json_bytes(proto))
        st.synth_sequential(p_path, seed, 350, c_path)
        data = st.read_person_period(c_path, proto)
        t0 = time.perf_counter()
        result = st._estimate(data, proto, inference=True, tiers=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "wall_ms": round(elapsed_ms, 3),
        "cases": 350,
        "enrollment_periods": 4,
        "trial_followup_periods": 3,
        "gate_status": result["gate_status"],
        "converged": result.get("optimizer_converged", True),
    }


def _parse_budget_spec(
    budget_json_path: Path | None,
    *,
    max_total_wall_ms: float | None,
    max_peak_rss_mib: float | None,
) -> dict:
    spec: dict = {}
    if budget_json_path is not None:
        _, raw = read_strict_json(budget_json_path, max_bytes=64 * 1024, io_error_code="BUDGET_IO_ERROR")
        spec = copy.deepcopy(raw)
    if max_total_wall_ms is not None:
        spec["max_total_wall_ms"] = max_total_wall_ms
    if max_peak_rss_mib is not None:
        spec["max_peak_rss_mib"] = max_peak_rss_mib

    for top_key in ("max_total_wall_ms", "max_peak_rss_mib"):
        if top_key in spec:
            val = spec[top_key]
            if not is_strict_number(val) or float(val) <= 0.0:
                raise ValueError(f"INVALID_PERF_BUDGET: {top_key} must be a finite positive number")
            spec[top_key] = float(val)
    if "workloads" in spec:
        if not isinstance(spec["workloads"], dict):
            raise ValueError("INVALID_PERF_BUDGET: workloads must be an object mapping workload name to limits")
        for wname, limits in spec["workloads"].items():
            if not isinstance(limits, dict):
                raise ValueError(f"INVALID_PERF_BUDGET: workloads.{wname} must be an object")
            if "max_wall_ms" in limits:
                val = limits["max_wall_ms"]
                if not is_strict_number(val) or float(val) <= 0.0:
                    raise ValueError(f"INVALID_PERF_BUDGET: workloads.{wname}.max_wall_ms must be > 0")
                limits["max_wall_ms"] = float(val)
    return spec


def evaluate_budget(report: dict, budget: dict) -> list[dict]:
    violations: list[dict] = []
    if "max_total_wall_ms" in budget:
        limit = float(budget["max_total_wall_ms"])
        observed = float(report["total_wall_ms"])
        if observed > limit:
            violations.append(
                {
                    "metric": "total_wall_ms",
                    "workload": "all",
                    "observed": observed,
                    "budget": limit,
                    "excess": round(observed - limit, 3),
                    "explanation": (
                        f"Total single-thread wall time {observed:.3f} ms exceeded "
                        f"configured budget {limit:.3f} ms by {observed - limit:.3f} ms."
                    ),
                }
            )
    if "max_peak_rss_mib" in budget:
        limit = float(budget["max_peak_rss_mib"])
        observed = float(report["peak_rss_mib"])
        if observed > limit:
            violations.append(
                {
                    "metric": "peak_rss_mib",
                    "workload": "all",
                    "observed": observed,
                    "budget": limit,
                    "excess": round(observed - limit, 3),
                    "explanation": (
                        f"Process peak RSS {observed:.3f} MiB exceeded "
                        f"configured budget {limit:.3f} MiB by {observed - limit:.3f} MiB."
                    ),
                }
            )
    for wname, limits in (budget.get("workloads") or {}).items():
        if wname not in report["workloads"]:
            violations.append(
                {
                    "metric": "workload_present",
                    "workload": wname,
                    "observed": None,
                    "budget": limits,
                    "excess": None,
                    "explanation": f"Configured budget workload '{wname}' was not executed.",
                }
            )
            continue
        if "max_wall_ms" in limits:
            limit = float(limits["max_wall_ms"])
            observed = float(report["workloads"][wname]["wall_ms"])
            if observed > limit:
                violations.append(
                    {
                        "metric": "wall_ms",
                        "workload": wname,
                        "observed": observed,
                        "budget": limit,
                        "excess": round(observed - limit, 3),
                        "explanation": (
                            f"Workload '{wname}' wall time {observed:.3f} ms exceeded "
                            f"configured budget {limit:.3f} ms by {observed - limit:.3f} ms."
                        ),
                    }
                )
    return violations


def run_benchmark(
    *,
    seed: int = 42,
    budget_json_path: Path | None = None,
    max_total_wall_ms: float | None = None,
    max_peak_rss_mib: float | None = None,
) -> tuple[dict, int]:
    budget = _parse_budget_spec(
        budget_json_path,
        max_total_wall_ms=max_total_wall_ms,
        max_peak_rss_mib=max_peak_rss_mib,
    )
    tracemalloc.start()
    try:
        overall_t0 = time.perf_counter()
        workloads = {
            "weighting_3arm_generalized_overlap": _bench_weighting(seed),
            "gformula_longitudinal_fit_and_sim": _bench_gformula(seed),
            "sequential_trials_stacked_estimate": _bench_sequential(seed),
        }
        total_wall_ms = round((time.perf_counter() - overall_t0) * 1000.0, 3)
        _cur_bytes, peak_py_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    rss_mib = round(peak_rss_mib(), 3)
    py_peak_mib = round(peak_py_bytes / (1024.0 * 1024.0), 3)
    budget_checked = bool(budget)
    report: dict = {
        "schema_version": "tte-numeric-perf-bench-v1",
        "data_mode": "synthetic_only",
        "seed": int(seed),
        "thread_env": {k: os.environ.get(k) for k in _THREAD_ENV_KEYS},
        "runtime": {
            "python": platform.python_version(),
            "platform": sys.platform,
            "machine": platform.machine(),
        },
        "workloads": workloads,
        "total_wall_ms": total_wall_ms,
        "peak_rss_mib": rss_mib,
        "peak_python_alloc_mib": py_peak_mib,
        "budget_checked": budget_checked,
        "budget": budget if budget_checked else None,
        "violations": [],
        "budget_passed": True,
        "status": "ok",
    }

    violations = evaluate_budget(report, budget) if budget_checked else []
    if violations:
        report["violations"] = violations
        report["budget_passed"] = False
        report["status"] = "budget_exceeded"
        _assert_no_subject_id_leak(report)
        return report, 3

    _assert_no_subject_id_leak(report)
    return report, 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic single-thread numeric hot-path benchmark for emulatrx_tte (synthetic_only)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Fixed deterministic synthetic seed (default: 42)")
    parser.add_argument("--budget-json", type=Path, default=None, help="Optional JSON file with explicit wall/RSS budgets")
    parser.add_argument("--max-total-wall-ms", type=float, default=None, help="Optional total wall-time budget in ms")
    parser.add_argument("--max-peak-rss-mib", type=float, default=None, help="Optional peak RSS budget in MiB")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write structured JSON report")
    args = parser.parse_args(argv)

    if not (0 <= args.seed <= 2**32 - 1):
        print("INVALID_PERF_BUDGET: seed must be in 0..4294967295", file=sys.stderr)
        return 2

    try:
        report, exit_code = run_benchmark(
            seed=args.seed,
            budget_json_path=args.budget_json,
            max_total_wall_ms=args.max_total_wall_ms,
            max_peak_rss_mib=args.max_peak_rss_mib,
        )
    except Exception as exc:
        print(f"INVALID_PERF_BUDGET: {exc}", file=sys.stderr)
        return 2

    encoded = json_bytes(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_bytes(encoded)
    sys.stdout.write(encoded.decode("utf-8"))
    if exit_code != 0:
        summary = "; ".join(v["explanation"] for v in report["violations"])
        print(f"PERF_BUDGET_EXCEEDED: {summary}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
