"""Prespecified synthetic-only subgroup HTE with within-stratum refitted OW.

Marginal full-cohort balance does not imply balance within a subgroup: opposite
confounding can cancel. Each stratum therefore refits its own propensity model,
and every displayed effect must independently pass ESS, balance, positivity, and
horizon-event gates. No column scanning or data-derived cutpoints are offered.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import tempfile
import warnings
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from ._common import (
    ContractError as _ContractError, GateBlockedError as _GateBlockedError, SOURCE_MODE_SYNTHETIC_ONLY, atomic_publish, check_destination,
    is_strict_int, is_strict_number, json_bytes, parse_strict_bool_env, sha256_file,
)
from ._convergence import (
    OPTIMIZER_CONVERGENCE_ENV_FLAG,
    OPTIMIZER_CONVERGENCE_ERROR_CODE,
    convergence_trace_scope,
    is_strict_optimizer_convergence_enabled,
)
from .competing_risks import evaluate_step_curve, weighted_aalen_johansen_cif
from .protocol import load_and_validate_protocol, validate_protocol_dict
from .weighting import fit_binary_logistic_mle, kish_ess


DISCLAIMER = (
    "探索性预设亚组效应异质性分析（协议预声明上限 3 项，层内独立重拟合重叠加权 OW，"
    "附 Holm-Bonferroni 多重比较校正提示）：亚组森林图与交互检验 p 值仅用于先验假设生成"
    "与方向一致性核查，绝不构成确证性亚组临床疗效证据或个体化处方依据。"
)
_ID_RE = re.compile(r"^SYN-[A-Za-z0-9_*-]+$", re.I)
_OUTPUT_ID_RE = re.compile(r"(?i)(?<![A-Za-z0-9])(?:SYN|SIM)-\S+")
_FORBIDDEN_KEYS = frozenset({"rows", "patients", "subjects", "subject_ids", "raw_records"})
_HEX = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_COLORS = {"ink": "#17253A", "muted": "#64748B", "green": "#16834A", "red": "#C73535",
           "axis": "#CBD5E1", "blue": "#2563EB", "white": "#FFFFFF"}
assert all(_HEX.fullmatch(c) for c in _COLORS.values())


class ContractError(_ContractError):
    """Keep S2 codes visible through transports that expose only exception text."""

    def __init__(self, code: str, detail: str, **kwargs):
        super().__init__(code, detail if detail.startswith(f"{code}:") else f"{code}: {detail}", **kwargs)


class GateBlockedError(_GateBlockedError):
    def __init__(self, code: str, detail: str, **kwargs):
        super().__init__(code, detail if detail.startswith(f"{code}:") else f"{code}: {detail}", **kwargs)


def is_subgroup_hte_enabled() -> bool:
    return parse_strict_bool_env("EMULATRX_ENABLE_SUBGROUP_HTE", default=True)


def assert_subgroup_hte_enabled() -> None:
    if not is_subgroup_hte_enabled():
        raise ContractError("SUBGROUP_HTE_DISABLED", "Prespecified subgroup HTE is disabled")


def assert_no_row_level_data(value: object) -> None:
    """Reject every output object or SVG containing individual identifiers or row arrays."""
    def visit(node: object) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                if not isinstance(key, str) or key.lower() in _FORBIDDEN_KEYS or _OUTPUT_ID_RE.search(key):
                    raise ContractError("ROW_LEVEL_DATA_PROHIBITED", "Row-level key or identifier in HTE artifact")
                visit(val)
        elif isinstance(node, (list, tuple)):
            for val in node:
                visit(val)
        elif isinstance(node, str) and _OUTPUT_ID_RE.search(node):
            raise ContractError("ROW_LEVEL_DATA_PROHIBITED", "Subject identifier in HTE artifact")
    visit(value)


def _read_synthetic_cohort(path: Path, protocol: dict) -> pd.DataFrame:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 25 * 1024 * 1024:
        raise ContractError("INVALID_COHORT_SCHEMA", "Cohort CSV is missing, linked, or too large")
    try:
        df = pd.read_csv(path, low_memory=False)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ContractError("INVALID_COHORT_SCHEMA", "Cannot read synthetic cohort CSV") from exc
    id_names = {"synthetic_case_id", "subject_id", "__subject_id", "subject_identifier", "patient_id",
                "patient_identifier", "deid_patient_id", "person_id", "record_id", "case_no", "mrn", "id"}
    id_cols = [c for c in df if c.strip().lower() in id_names]
    if not id_cols or df.empty or len(df) > 50000:
        raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "Explicit SYN-* subject identifiers are required")
    for col in id_cols:
        if not df[col].map(lambda v: isinstance(v, str) and bool(_ID_RE.fullmatch(v))).all():
            raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "Every subject identifier must be SYN-*")
        if df[col].duplicated().any():
            raise ContractError("INVALID_COHORT_SCHEMA", "Subject identifiers must be unique for individual bootstrap")
    required = {"treatment_idx", "duration_day", "event_code"}
    required.update(c["name"] for c in protocol["covariates"])
    if not required.issubset(df.columns):
        raise ContractError("INVALID_COHORT_SCHEMA", "Missing treatment, time, event, or declared baseline covariate")
    for col in ("treatment_idx", "duration_day", "event_code"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["treatment_idx", "duration_day", "event_code"]].isna().any().any():
        raise ContractError("INVALID_COHORT_SCHEMA", "Invalid treatment, time, or event value")
    if (not df["treatment_idx"].isin([0, 1]).all()
            or not np.isfinite(df["duration_day"].to_numpy(dtype=float)).all()
            or not (df["duration_day"] > 0).all()):
        raise ContractError("INVALID_COHORT_SCHEMA", "Treatment must be binary and follow-up positive")
    codes = {0, 1, *protocol["outcomes"]["competing_event_codes"]}
    if not df["event_code"].isin(codes).all():
        raise ContractError("INVALID_COHORT_SCHEMA", "Event code is not declared")
    for cov in protocol["covariates"]:
        name = cov["name"]
        if cov["assessed_day_offset"] > 0:
            raise ContractError("POST_TIME_ZERO_SUBGROUP", "Post-time-zero covariate cannot enter OW")
        for suffix in ("__assessed_day_offset", "_assessed_day_offset", "__measurement_offset", "_measurement_offset", "__time_offset", "_time_offset"):
            meta = f"{name}{suffix}"
            if meta in df:
                offsets = pd.to_numeric(df[meta], errors="coerce")
                if offsets.isna().any() or not np.isfinite(offsets.to_numpy(dtype=float)).all() or (offsets > 0).any():
                    raise ContractError("POST_TIME_ZERO_SUBGROUP", "Cohort metadata marks a post-time-zero measurement")
        for suffix in ("__role", "_role"):
            meta = f"{name}{suffix}"
            if meta in df and not df[meta].astype(str).isin(("baseline", "baseline_covariate")).all():
                raise ContractError("INVALID_SUBGROUP_ROLE", "Cohort metadata marks a non-baseline role")
        if df[name].isna().any():
            raise ContractError("INVALID_COHORT_SCHEMA", "Declared covariate has missing values")
        if cov["type"] != "categorical":
            df[name] = pd.to_numeric(df[name], errors="coerce")
            if df[name].isna().any() or not np.isfinite(df[name].to_numpy(float)).all():
                raise ContractError("INVALID_COHORT_SCHEMA", "Declared numeric covariate has nonnumeric values")
    return df


def _strata(df: pd.DataFrame, spec: dict) -> list[tuple[str, np.ndarray]]:
    variable = spec["variable"]
    values = df[variable]
    if spec["kind"] == "continuous_cutpoint":
        nums = pd.to_numeric(values, errors="coerce")
        if nums.isna().any() or not np.isfinite(nums.to_numpy(float)).all():
            raise ContractError("INVALID_COHORT_SCHEMA", "Continuous subgroup needs finite numeric values")
        cuts = spec["cutpoints"]
        groups = np.searchsorted(cuts, nums.to_numpy(float), side="right")
        names = [f"<{cuts[0]:g}"] + [f"[{cuts[i-1]:g}, {cuts[i]:g})" for i in range(1, len(cuts))] + [f">={cuts[-1]:g}"]
    else:
        unique = sorted(str(v) for v in values.unique())
        if len(unique) < 2 or len(unique) > 4 or (spec["kind"] == "binary" and len(unique) != 2):
            raise ContractError("INVALID_SUBGROUP_CARDINALITY", "Observed subgroup needs 2..4 mutually exclusive levels")
        groups = values.astype(str).to_numpy()
        names = unique
    if not 2 <= len(names) <= 4:
        raise ContractError("INVALID_SUBGROUP_CARDINALITY", "Subgroup needs 2..4 strata")
    result = [(name, np.asarray(groups == (i if spec["kind"] == "continuous_cutpoint" else name))) for i, name in enumerate(names)]
    if any(not mask.any() for _, mask in result):
        raise ContractError("INVALID_SUBGROUP_CARDINALITY", "Every fixed stratum must contain observations")
    return result


def _design(df: pd.DataFrame, protocol: dict, excluded: str | None) -> tuple[np.ndarray, list[str]]:
    columns: list[np.ndarray] = []
    names: list[str] = []
    for cov in protocol["covariates"]:
        name = cov["name"]
        if name == excluded:
            continue
        if cov["type"] == "categorical":
            values = df[name].astype(str)
            for level in sorted(values.unique())[1:]:
                columns.append((values == level).to_numpy(dtype=float))
                names.append(name)
        else:
            columns.append(df[name].to_numpy(dtype=float))
            names.append(name)
    return (np.column_stack(columns) if columns else np.empty((len(df), 0), dtype=float)), names


def _fit(X: np.ndarray, arm: np.ndarray, positivity_eps: float) -> tuple[np.ndarray, float, float, float, list[str], np.ndarray]:
    if not np.any(arm == 0) or not np.any(arm == 1):
        raise ValueError("one arm empty")
    varying = np.std(X, axis=0) > 1e-12 if X.shape[1] else np.array([], dtype=bool)
    e = fit_binary_logistic_mle(X[:, varying], arm)
    if not np.isfinite(e).all() or np.min(e) < positivity_eps or np.max(e) > 1.0 - positivity_eps:
        raise ValueError("propensity model diverged")
    fitted_x = X[:, varying]
    if fitted_x.shape[1]:
        fitted_x = (fitted_x - np.mean(fitted_x, axis=0)) / np.std(fitted_x, axis=0)
    score = np.column_stack([np.ones(len(arm)), fitted_x]).T @ (arm - e) / len(arm)
    if not np.isfinite(score).all() or float(np.max(np.abs(score))) > 1e-5:
        raise ValueError("propensity model failed MLE score convergence")
    w = np.where(arm == 1, 1.0 - e, e)
    ess0, ess1 = (float(kish_ess(w[arm == a])) for a in (0, 1))
    smds: list[float] = []
    constant: list[str] = []
    for j in range(X.shape[1]):
        x0, x1 = X[arm == 0, j], X[arm == 1, j]
        sd = math.sqrt(0.5 * (float(np.var(x0)) + float(np.var(x1))))
        diff = abs(float(np.average(x1, weights=w[arm == 1]) - np.average(x0, weights=w[arm == 0])))
        if sd <= 1e-12:
            constant.append(str(j))
            smds.append(0.0 if diff <= 1e-10 else float("inf"))
        else:
            smds.append(diff / sd)
    return w, ess0, ess1, max(smds, default=0.0), constant, e


def _cif(time: np.ndarray, event: np.ndarray, arm: np.ndarray, w: np.ndarray,
         horizon: float, origin_day: float) -> tuple[float, float]:
    # Explicit administrative censoring prevents events after t* entering any risk calculation.
    t = np.minimum(time, horizon)
    ev = np.where(time <= horizon, event, 0)
    risks = []
    for a in (0, 1):
        mask = arm == a
        curve = weighted_aalen_johansen_cif(t[mask], np.where(ev[mask] > 1, 2, ev[mask]),
                                            w[mask], origin_day=origin_day)
        risks.append(float(evaluate_step_curve(curve["time_day"], curve["cif_primary"], [horizon])[0]))
    return risks[0], risks[1]


def _mask_small(n: int) -> int | str:
    return "<5" if n < 5 else n


def _format_optimizer_failure_entry(
    source: _GateBlockedError | dict,
    *,
    bootstrap_index: int | None = None,
) -> dict:
    if isinstance(source, _GateBlockedError):
        code = str(getattr(source, "code", "") or OPTIMIZER_CONVERGENCE_ERROR_CODE)
        diag = getattr(source, "diagnostics", None)
        if not isinstance(diag, dict):
            diag = {}
        nested = diag.get("optimizer_convergence_diagnostics")
        src = nested if isinstance(nested, dict) else diag
        fallback_msg = str(source)
    else:
        src = source if isinstance(source, dict) else {}
        code = str(src.get("error_code") or OPTIMIZER_CONVERGENCE_ERROR_CODE)
        fallback_msg = str(src.get("optimizer_message") or src.get("warning") or code)
    nit_val = src.get("nit")
    status_val = src.get("optimizer_status")
    entry = {
        "error_code": code,
        "estimator": str(src.get("estimator", "weighting.binary_logistic_mle")),
        "method": str(src.get("method", "newton_raphson")),
        "nit": int(nit_val) if nit_val is not None else None,
        "grad_norm": src.get("grad_norm"),
        "grad_norm_finite": bool(src.get("grad_norm_finite", False)),
        "param_norm": src.get("param_norm"),
        "param_norm_finite": bool(src.get("param_norm_finite", False)),
        "optimizer_status": int(status_val) if status_val is not None else None,
        "optimizer_message": str(src.get("optimizer_message", fallback_msg)),
        "policy_mode": str(src.get("policy_mode", "")),
    }
    if src.get("warning"):
        entry["warning"] = str(src["warning"])
    if bootstrap_index is not None:
        entry["bootstrap_index"] = int(bootstrap_index)
    return entry


def _attach_optimizer_failure_diagnostics(
    row: dict,
    source: _GateBlockedError | dict,
    *,
    add_block_reason: bool = True,
) -> dict:
    entry = _format_optimizer_failure_entry(source)
    code = entry["error_code"]
    if add_block_reason and code and code not in row["block_reasons"]:
        row["block_reasons"].append(code)
    row["optimizer_converged"] = False
    row["optimizer_error_code"] = code
    row["optimizer_convergence_diagnostics"] = entry
    return entry


def _attach_bootstrap_optimizer_failures(
    row: dict,
    failures: list[dict],
    *,
    add_block_reason: bool,
) -> None:
    if not failures:
        return
    primary = failures[0]
    code = primary["error_code"]
    if add_block_reason and code and code not in row["block_reasons"]:
        row["block_reasons"].append(code)
    row["optimizer_converged"] = False
    row["optimizer_error_code"] = code
    row["optimizer_convergence_diagnostics"] = {
        k: v for k, v in primary.items() if k != "bootstrap_index"
    }
    row["bootstrap_optimizer_failure_count"] = len(failures)
    row["bootstrap_optimizer_failures"] = failures[:100]
    if not add_block_reason:
        existing_warnings = list(row.get("optimizer_convergence_warnings") or [])
        existing_warnings.extend(
            str(item.get("warning") or item.get("optimizer_message") or item["error_code"])
            for item in failures[:100]
        )
        row["optimizer_convergence_warnings"] = existing_warnings


def _estimate_stratum(df: pd.DataFrame, X: np.ndarray, cov_names: list[str], horizon: float,
                      origin_day: float, min_ratio: float, positivity_eps: float, smd_limit: float,
                      rng: np.random.Generator, bootstrap_iterations: int) -> dict:
    strict_convergence = is_strict_optimizer_convergence_enabled()
    arm = df["treatment_idx"].to_numpy(dtype=int)
    time = df["duration_day"].to_numpy(dtype=float)
    event = df["event_code"].to_numpy(dtype=int)
    n0, n1 = (int(np.sum(arm == a)) for a in (0, 1))
    ev0, ev1 = (int(np.sum((arm == a) & (time <= horizon) & (event == 1))) for a in (0, 1))
    row = {"n_control": _mask_small(n0), "n_treated": _mask_small(n1),
           "events_control": _mask_small(ev0), "events_treated": _mask_small(ev1),
           "ess_control": None, "ess_treated": None, "max_abs_smd_ow": None,
           "constant_covariates": [], "gate_status": "SUBGROUP_GATE_BLOCKED", "balance_light": "RED",
           "block_reasons": [], "rr_cif": None, "rr_ci_lower": None, "rr_ci_upper": None,
           "rd_cif": None, "rd_ci_lower": None, "rd_ci_upper": None, "log_rr_variance": None}
    reasons = row["block_reasons"]
    if n0 < 30 or n1 < 30:
        reasons.append("ESS_BELOW_30_PER_ARM")
    if n0 == 0 or n1 == 0:
        return row
    with convergence_trace_scope() as main_trace:
        try:
            w, ess0, ess1, smd, constant, e = _fit(X, arm, positivity_eps)
        except _GateBlockedError as exc:
            reasons.append("PROPENSITY_SEPARATION")
            _attach_optimizer_failure_diagnostics(row, exc, add_block_reason=True)
            return row
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            reasons.append("PROPENSITY_SEPARATION")
            if main_trace.has_failures:
                _attach_optimizer_failure_diagnostics(row, main_trace.failures[0], add_block_reason=True)
            return row
    if main_trace.has_failures:
        _attach_optimizer_failure_diagnostics(
            row, main_trace.failures[0], add_block_reason=strict_convergence
        )
        if not strict_convergence:
            row["optimizer_convergence_warnings"] = [
                str(f.get("warning") or f.get("optimizer_message") or OPTIMIZER_CONVERGENCE_ERROR_CODE)
                for f in main_trace.failures
            ]
        else:
            return row
    row.update(ess_control=round(ess0, 6) if n0 >= 5 else None,
               ess_treated=round(ess1, 6) if n1 >= 5 else None,
               max_abs_smd_ow=round(smd, 10) if math.isfinite(smd) else None,
               constant_covariates=sorted(set(cov_names[int(j)] for j in constant)))
    if ((ess0 < max(30.0, min_ratio * n0) or ess1 < max(30.0, min_ratio * n1))
            and "ESS_BELOW_30_PER_ARM" not in reasons):
        reasons.append("ESS_BELOW_30_PER_ARM")
    if not math.isfinite(smd) or smd >= smd_limit:
        reasons.append("MAX_ABS_SMD_EXCEEDED")
    if np.min(e) < positivity_eps or np.max(e) > 1.0 - positivity_eps or not np.isfinite(w).all():
        reasons.append("PROPENSITY_SEPARATION")
    if ev0 == 0 or ev1 == 0:
        reasons.append("ZERO_HORIZON_PRIMARY_EVENTS")
    if reasons:
        return row
    c0, c1 = _cif(time, event, arm, w, horizon, origin_day)
    if c0 <= 0 or c1 <= 0:
        reasons.append("ZERO_HORIZON_PRIMARY_EVENTS")
        return row
    log_rrs: list[float] = []
    rds: list[float] = []
    boot_opt_failures: list[dict] = []
    for boot_idx in range(bootstrap_iterations):
        idx = rng.integers(0, len(df), len(df))
        ba, bt, be = arm[idx], time[idx], event[idx]
        if not np.any(ba == 0) or not np.any(ba == 1):
            continue
        with convergence_trace_scope() as boot_trace:
            try:
                bw, *_ = _fit(X[idx], ba, positivity_eps)
                bc0, bc1 = _cif(bt, be, ba, bw, horizon, origin_day)
            except _GateBlockedError as exc:
                entry = _format_optimizer_failure_entry(exc, bootstrap_index=boot_idx)
                boot_opt_failures.append(entry)
                if not strict_convergence:
                    warnings.warn(
                        f"OPTIMIZER_CONVERGENCE_WARNING ({OPTIMIZER_CONVERGENCE_ENV_FLAG}=0): "
                        f"subgroup bootstrap[{boot_idx}] failed ({entry['error_code']}: {entry['optimizer_message']})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                continue
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                if boot_trace.has_failures:
                    for rec in boot_trace.failures:
                        boot_opt_failures.append(
                            _format_optimizer_failure_entry(rec, bootstrap_index=boot_idx)
                        )
                continue
        if boot_trace.has_failures:
            for rec in boot_trace.failures:
                boot_opt_failures.append(
                    _format_optimizer_failure_entry(rec, bootstrap_index=boot_idx)
                )
        if bc0 > 0 and bc1 > 0:
            log_rrs.append(math.log(bc1 / bc0))
            rds.append(bc1 - bc0)
    if boot_opt_failures and strict_convergence:
        if len(log_rrs) < max(20, math.ceil(bootstrap_iterations * 0.8)):
            reasons.append("PROPENSITY_SEPARATION")
        _attach_bootstrap_optimizer_failures(row, boot_opt_failures, add_block_reason=True)
        return row
    if len(log_rrs) < max(20, math.ceil(bootstrap_iterations * 0.8)):
        reasons.append("PROPENSITY_SEPARATION")
        if boot_opt_failures:
            _attach_bootstrap_optimizer_failures(row, boot_opt_failures, add_block_reason=True)
        return row
    if boot_opt_failures:
        _attach_bootstrap_optimizer_failures(row, boot_opt_failures, add_block_reason=False)
    var = float(np.var(log_rrs, ddof=1))
    if var <= 0 or not math.isfinite(var):
        reasons.append("BOOTSTRAP_UNSTABLE")
        return row
    theta = math.log(c1 / c0)
    z = float(norm.ppf(0.975))
    if theta + z * math.sqrt(var) > 700:
        reasons.append("BOOTSTRAP_UNSTABLE")
        return row
    row.update(gate_status="PASS", balance_light="GREEN", rr_cif=c1 / c0,
               rr_ci_lower=math.exp(theta - z * math.sqrt(var)),
               rr_ci_upper=math.exp(theta + z * math.sqrt(var)),
               rd_cif=c1 - c0,
               rd_ci_lower=float(np.quantile(rds, 0.025)),
               rd_ci_upper=float(np.quantile(rds, 0.975)),
               log_rr_variance=var)
    return row


def analyze_subgroup_hte(protocol: dict, cohort_path: Path, *, data_mode: str = SOURCE_MODE_SYNTHETIC_ONLY,
                         overall_gate_passed: bool, seed: int = 42, bootstrap_iterations: int = 100,
                         horizon: float | None = None) -> dict:
    """Return aggregate-only HTE diagnostics; caller publishes only after all checks finish."""
    assert_subgroup_hte_enabled()
    if data_mode != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "Subgroup HTE requires data_mode=synthetic_only")
    protocol = validate_protocol_dict(protocol)
    if protocol.get("project_mode", SOURCE_MODE_SYNTHETIC_ONLY) != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "Subgroup HTE requires data_mode=synthetic_only")
    if overall_gate_passed is not True:
        raise GateBlockedError("SUBGROUP_GATE_BLOCKED", "Overall TTE diagnostic gate did not pass")
    if not is_strict_int(seed) or seed < 0 or seed > 2**32 - 1:
        raise ContractError("INVALID_SEED", "seed must be a uint32 integer")
    if not is_strict_int(bootstrap_iterations) or not 20 <= bootstrap_iterations <= 5000:
        raise ContractError("INVALID_BOOTSTRAP_ITERATIONS", "bootstrap_iterations must be 20..5000")
    specs = protocol.get("prespecified_subgroups")
    if not isinstance(specs, list) or not specs:
        raise ContractError("UNDECLARED_BASELINE_COVARIATE", "No prespecified_subgroups declared")
    if len(specs) > 3:
        raise ContractError("TOO_MANY_SUBGROUPS", "At most three subgroups are allowed")
    if not protocol.get("covariates"):
        raise ContractError("UNDECLARED_BASELINE_COVARIATE", "Explicit baseline covariates are required")
    if len(protocol["treatment_strategies"]) != 2:
        raise ContractError("INVALID_STRATEGIES", "Subgroup HTE supports exactly two arms")
    if horizon is not None and not is_strict_number(horizon):
        raise ContractError("INVALID_FOLLOWUP", "HTE horizon must be a finite protocol-prespecified number")
    horizon = float(horizon if horizon is not None else protocol["followup"]["horizon_days"][0])
    if horizon <= 0 or horizon > float(protocol["followup"]["administrative_end_day"]):
        raise ContractError("INVALID_FOLLOWUP", "HTE horizon must fall within declared follow-up")
    df = _read_synthetic_cohort(cohort_path, protocol)
    origin_day = float(protocol["time_zero"]["landmark_day"])
    if origin_day >= horizon:
        raise ContractError("INVALID_FOLLOWUP", "Landmark must precede the HTE horizon")
    # Match the upstream diagnostic/estimator risk set before any stratum counts or PS fit.
    df = df.loc[df["duration_day"] > origin_day].reset_index(drop=True)
    result = {"schema_version": "tte-subgroup-hte-v1", "data_mode": SOURCE_MODE_SYNTHETIC_ONLY,
              "horizon_days": horizon, "estimand": "RR_CIF(t*)", "weighting": "within_stratum_refitted_overlap_ato",
              "bootstrap_iterations": bootstrap_iterations, "seed": seed,
              "disclaimer": DISCLAIMER, "holm_test_count": 0, "subgroups": []}
    gates = protocol["estimand"]["diagnostic_gates"]
    min_ratio = float(gates["min_ess_ratio"])
    positivity_eps = max(1e-5, float(gates.get("positivity_epsilon", 1e-5)))
    smd_limit = min(0.10, float(gates.get("max_abs_smd", 0.10)))
    for k, spec in enumerate(specs):
        X_all, cov_names = _design(df, protocol, spec["variable"] if spec["kind"] != "continuous_cutpoint" else None)
        item = {"variable": spec["variable"], "label": spec["label"], "kind": spec["kind"],
                "strata": [], "p_interaction": None, "p_interaction_holm": None,
                "interaction_status": "INSUFFICIENT_PASSING_STRATA", "passing_strata_count": 0,
                "interaction_df": None}
        for g, (level, mask) in enumerate(_strata(df, spec)):
            rng = np.random.default_rng(np.random.SeedSequence([seed, k, g]))
            row = _estimate_stratum(df.loc[mask], X_all[mask], cov_names, horizon, origin_day,
                                    min_ratio, positivity_eps, smd_limit, rng, bootstrap_iterations)
            item["strata"].append({"level": level, **row})
        passing = [row for row in item["strata"] if row["gate_status"] == "PASS"]
        item["passing_strata_count"] = len(passing)
        if len(passing) >= 2:
            item["interaction_df"] = len(passing) - 1
            theta = np.array([math.log(row["rr_cif"]) for row in passing])
            var = np.array([row["log_rr_variance"] for row in passing])
            inv = 1.0 / var
            center = float(np.sum(inv * theta) / np.sum(inv))
            q = float(np.sum(inv * (theta - center) ** 2))
            item["p_interaction"] = float(chi2.sf(q, len(passing) - 1))
            item["interaction_status"] = "PASS" if len(passing) == len(item["strata"]) else "PARTIAL_PASSING_STRATA"
        result["subgroups"].append(item)
    tested = sorted((item for item in result["subgroups"] if item["p_interaction"] is not None),
                    key=lambda item: (item["p_interaction"], item["variable"]))
    m = len(tested)
    result["holm_test_count"] = m
    running = 0.0
    for rank, item in enumerate(tested):
        running = max(running, (m - rank) * item["p_interaction"])
        item["p_interaction_holm"] = min(1.0, running)
    assert_no_row_level_data(result)
    return result


def render_subgroup_svg(result: dict) -> str:
    assert_no_row_level_data(result)
    def x(v: object) -> str:
        return escape(str(v), {'"': '&quot;', "'": '&#x27;'})
    count = sum(len(item["strata"]) for item in result["subgroups"])
    height = 132 + 66 * count + 64 * len(result["subgroups"])
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}" role="img" aria-label="Prespecified subgroup HTE forest plot">',
           f'<rect width="900" height="{height}" fill="{_COLORS["white"]}"/>',
           f'<text x="24" y="31" fill="{_COLORS["ink"]}" font-size="17">预设亚组 RR_CIF(t*) 森林图 · 层内重拟合 OW</text>',
           f'<line x1="680" x2="680" y1="52" y2="{height-50}" stroke="{_COLORS["axis"]}"/>',
           f'<text x="521" y="49" fill="{_COLORS["muted"]}" font-size="10">0.25</text>',
           f'<text x="598" y="49" fill="{_COLORS["muted"]}" font-size="10">0.5</text>',
           f'<text x="677" y="49" fill="{_COLORS["muted"]}" font-size="10">1</text>',
           f'<text x="752" y="49" fill="{_COLORS["muted"]}" font-size="10">2</text>',
           f'<text x="827" y="49" fill="{_COLORS["muted"]}" font-size="10">4</text>']
    y = 68
    for item in result["subgroups"]:
        p, holm = item["p_interaction"], item["p_interaction_holm"]
        p_text = "不可估" if p is None else f"{p:.4g}"
        h_text = "不可估" if holm is None else f"{holm:.4g}"
        partial_note = " · 仅基于通过层" if item["interaction_status"] == "PARTIAL_PASSING_STRATA" else ""
        out.append(f'<text x="24" y="{y}" fill="{_COLORS["ink"]}" font-size="14">{x(item["label"])} · p_interaction={p_text} · p_interaction_holm={h_text} (M={result["holm_test_count"]}){partial_note}</text>')
        y += 35
        for row in item["strata"]:
            out.append(f'<text x="42" y="{y}" fill="{_COLORS["ink"]}" font-size="13">{x(row["level"])}</text>')
            color = _COLORS["green"] if row["gate_status"] == "PASS" else _COLORS["red"]
            out.append(f'<circle cx="480" cy="{y-5}" r="7" fill="{color}"/>')
            if row["gate_status"] == "PASS":
                # Fixed log axis 0.25..4, clipped only for display; numerical estimates remain in JSON.
                pos = lambda v: max(530.0, min(830.0, 530.0 + 300.0 * math.log(float(v) / 0.25) / math.log(16.0)))
                lo, hi, rr = pos(row["rr_ci_lower"]), pos(row["rr_ci_upper"]), pos(row["rr_cif"])
                out.append(f'<line x1="{lo:.2f}" x2="{hi:.2f}" y1="{y-5}" y2="{y-5}" stroke="{_COLORS["blue"]}" stroke-width="2"/>')
                out.append(f'<rect x="{rr-5:.2f}" y="{y-10}" width="10" height="10" fill="{_COLORS["blue"]}"/>')
                out.append(f'<text x="42" y="{y+18}" fill="{_COLORS["muted"]}" font-size="11">RR={row["rr_cif"]:.3f}; RD={row["rd_cif"]:.3f}; ESS={row["ess_control"]:.1f}/{row["ess_treated"]:.1f}; max|SMD|={row["max_abs_smd_ow"]:.3f}</text>')
            else:
                out.append(f'<text x="530" y="{y}" fill="{_COLORS["red"]}" font-size="12">熔断：{x(", ".join(row["block_reasons"]))}</text>')
            y += 66
        y += 29
    left, right = DISCLAIMER.split("：", 1)
    out.append(f'<text x="24" y="{height-38}" fill="{_COLORS["muted"]}" font-size="11">{x(left)}：</text>')
    out.append(f'<text x="24" y="{height-20}" fill="{_COLORS["muted"]}" font-size="11">{x(right)}</text>')
    out.append('</svg>')
    svg = "\n".join(out) + "\n"
    assert_no_row_level_data(svg)
    if re.search(r"(?i)<script\b|\bon[a-z]+\s*=|\b(?:href|src)\s*=", svg):
        raise ContractError("ROW_LEVEL_DATA_PROHIBITED", "Unsafe SVG attribute")
    return svg


def subgroup_hte_command(protocol_path: Path, cohort_path: Path, out_dir: Path, *, seed: int = 42,
                         bootstrap_iterations: int = 100, data_mode: str = SOURCE_MODE_SYNTHETIC_ONLY) -> dict:
    assert_subgroup_hte_enabled()
    if data_mode != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "Subgroup HTE is synthetic-only")
    check_destination(out_dir)
    _, protocol = load_and_validate_protocol(protocol_path)
    if protocol.get("project_mode", SOURCE_MODE_SYNTHETIC_ONLY) != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "Protocol project_mode must be synthetic_only")
    _read_synthetic_cohort(cohort_path, protocol)
    from .diagnostics import diagnose_cohort
    with tempfile.TemporaryDirectory(prefix=".emulatrx-subgroup-diagnostic-", dir=out_dir.parent) as temp:
        _, code = diagnose_cohort(protocol_path, cohort_path, weight_method="overlap", out_dir=Path(temp) / "diag")
    if code == 3:
        raise GateBlockedError("SUBGROUP_GATE_BLOCKED", "Overall TTE diagnostic gate did not pass")
    result = analyze_subgroup_hte(protocol, cohort_path, data_mode=data_mode,
                                  overall_gate_passed=True, seed=seed,
                                  bootstrap_iterations=bootstrap_iterations)
    svg = render_subgroup_svg(result)
    def populate(stage: Path) -> None:
        (stage / "subgroup_hte.json").write_bytes(json_bytes(result))
        (stage / "subgroup_hte.svg").write_text(svg, encoding="utf-8")
        manifest = {"status": "subgroup_hte_completed", "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                    "output_paths": ["subgroup_hte.json", "subgroup_hte.svg"],
                    "output_bytes": {name: (stage / name).stat().st_size for name in ("subgroup_hte.json", "subgroup_hte.svg")},
                    "output_sha256": {name: sha256_file(stage / name) for name in ("subgroup_hte.json", "subgroup_hte.svg")}}
        (stage / "run_manifest.json").write_bytes(json_bytes(manifest))
    atomic_publish(out_dir, populate)
    return {"status": "subgroup_hte_completed", "output_path": str(out_dir), "holm_test_count": result["holm_test_count"]}
