"""Thin REST adapter connecting Step-5 Wizard runs to the frozen ``emulatrx_tte.benchmarking`` engine.

Keeps ``emulatrx_tte/benchmarking.py``, ``emulatrx_preview/mcp_tools.py``, and ``emulatrx_preview/tte_runner.py``
untouched while attaching in-memory session negative-control columns and weighted RWD baseline summaries
for ``run_id``-anchored study-level benchmarking (``ipd_used=false``; zero patient rows returned or persisted).
"""

from __future__ import annotations

import copy
import json
import math
import re

import numpy as np
import pandas as pd

from emulatrx_tte._common import ContractError
from emulatrx_tte.benchmarking import (
    SCHEMA_VERSION,
    audit_benchmark_eligibility,
    benchmarking_disabled_payload,
    compute_baseline_comparability,
    execute_benchmark_request,
    is_benchmarking_enabled,
    resolve_rct_public_results,
)
from emulatrx_tte.cohort_ingest import read_tabular_cohort_bytes
from .mcp_tools import benchmark_from_payload, load_run_weights
from .nco_time import (
    evaluate_prespecified_nco_windows,
    sanitize_nco_report_small_cells,
    sanitize_nco_small_cells,
    validate_prespecified_nco_time_request,
)


_FORBIDDEN_IPD_KEYS_LOWER = frozenset(
    {
        "rows",
        "data_rows",
        "cohort_rows",
        "subject_rows",
        "patients",
        "ipd",
        "records",
        "patient_rows",
        "individual_records",
    }
)
_MAX_BENCHMARK_JSON_DEPTH = 32
_MAX_BENCHMARK_JSON_CONTAINERS = 10000
_LOCKED_TREATMENT_COL = "__locked_run_treatment_01"
_LOCKED_OUTCOME_COL = "__locked_run_outcome"
_INTERNAL_ROLE_AND_WEIGHT_COLS = frozenset(
    {
        "__subject_id",
        "subject_id",
        "synthetic_case_id",
        "simulation_or_data_label",
        "treatment",
        "treatment_arm",
        "treatment_idx",
        "duration_day",
        "duration_since_landmark_day",
        "event_code",
        "outcome_time",
        "outcome_event",
        "tilting_h",
        "raw_weight",
        "normalized_weight",
        "analysis_weight",
        _LOCKED_TREATMENT_COL,
        _LOCKED_OUTCOME_COL,
    }
)
_FORBIDDEN_RUN_ROLE_OVERRIDE_KEYS = frozenset(
    {
        "treatment_col",
        "treatment_column",
        "weight_col",
        "weight_column",
        "weights",
        "outcome_col",
        "outcome_column",
        "time_col",
        "time_column",
        "id_col",
        "id_column",
        "weighted_cohort",
        "standardized_cohort",
        "cohort",
        "horizon_time",
    }
)
_RUN_BENCHMARK_ALLOWED_KEYS = frozenset(
    {
        "run_id",
        "nct_id",
        "study_json",
        "curated_published_summary",
        "negative_control_outcome_col",
        "negative_control_time_col",
        "negative_control_t0_day",
        "negative_control_risk_windows",
        "allow_live",
        "confirm_protocol_mismatch",
        "confirm_arm_mismatch",
    }
)
_RUN_BENCHMARK_IGNORED_SPOOF_KEYS = frozenset(
    {
        "session_id",
        "tte_result",
        "alignment_audit",
        "synthetic_demo",
        "n",
        "seed",
    }
)
_NCT_ID_RE = re.compile(r"^NCT[0-9]{8}$")
_SOURCE_COL_DESC_RE = re.compile(r"^Source column:\s*(.+)$")
_ONEHOT_COL_DESC_RE = re.compile(r"^One-hot indicator\s+(.+?)\s*==\s*'")


def assert_no_ipd_in_benchmark_payload(payload: object) -> None:
    """Iteratively scan all nested dicts/lists to reject patient-level row containers fail-closed."""
    stack: list[tuple[object, int]] = [(payload, 0)]
    containers_seen = 0
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            containers_seen += 1
            if depth > _MAX_BENCHMARK_JSON_DEPTH or containers_seen > _MAX_BENCHMARK_JSON_CONTAINERS:
                raise ContractError(
                    "IPD_NOT_ACCEPTED",
                    "对标请求 JSON 嵌套深度（>32）或容器节点数（>10000）超出安全上限，已失败关闭（ipd_used=false）。",
                )
            for raw_key, value in node.items():
                norm_key = str(raw_key).strip().lower()
                if norm_key in _FORBIDDEN_IPD_KEYS_LOWER:
                    raise ContractError(
                        "IPD_NOT_ACCEPTED",
                        f"对标接口严格仅接受研究层面汇总统计或 run_id 引用（ipd_used=false），拒绝个体行字段 '{raw_key}'。",
                    )
                if isinstance(value, (dict, list, tuple)):
                    stack.append((value, depth + 1))
        elif isinstance(node, (list, tuple)):
            containers_seen += 1
            if depth > _MAX_BENCHMARK_JSON_DEPTH or containers_seen > _MAX_BENCHMARK_JSON_CONTAINERS:
                raise ContractError(
                    "IPD_NOT_ACCEPTED",
                    "对标请求 JSON 嵌套深度（>32）或容器节点数（>10000）超出安全上限，已失败关闭（ipd_used=false）。",
                )
            for item in node:
                if isinstance(item, (dict, list, tuple)):
                    stack.append((item, depth + 1))


def collect_run_forbidden_nco_columns(run_record: dict) -> set[str]:
    """Collect all PS-weighted covariates, encoded dummy columns, and core TTE role columns for a run."""
    forbidden: set[str] = set(_INTERNAL_ROLE_AND_WEIGHT_COLS)
    ingest_manifest = run_record.get("ingest_manifest") if isinstance(run_record.get("ingest_manifest"), dict) else {}
    col_mapping = ingest_manifest.get("column_mapping") if isinstance(ingest_manifest.get("column_mapping"), dict) else {}

    for role_key in ("id_column", "treatment_column", "time_column", "outcome_column"):
        val = str(col_mapping.get(role_key) or "").strip()
        if val:
            forbidden.add(val)

    for list_key in ("selected_raw_covariates", "covariate_columns"):
        raw_list = col_mapping.get(list_key)
        if isinstance(raw_list, (list, tuple)):
            for item in raw_list:
                s = str(item or "").strip()
                if s:
                    forbidden.add(s)

    display_labels = ingest_manifest.get("covariate_display_labels")
    if isinstance(display_labels, dict):
        for enc_name, label in display_labels.items():
            enc_s = str(enc_name or "").strip()
            if enc_s:
                forbidden.add(enc_s)
            lbl_s = str(label or "").strip()
            if lbl_s:
                forbidden.add(lbl_s)
                if " = " in lbl_s:
                    forbidden.add(lbl_s.split(" = ", 1)[0].strip())

    norm_proto = run_record.get("normalized_protocol") if isinstance(run_record.get("normalized_protocol"), dict) else {}
    proto_covs = norm_proto.get("covariates")
    if isinstance(proto_covs, list):
        for spec in proto_covs:
            if not isinstance(spec, dict):
                continue
            cname = str(spec.get("name") or "").strip()
            if cname:
                forbidden.add(cname)
            desc = str(spec.get("description") or "").strip()
            m_src = _SOURCE_COL_DESC_RE.match(desc)
            if m_src and m_src.group(1).strip():
                forbidden.add(m_src.group(1).strip())
            m_oh = _ONEHOT_COL_DESC_RE.match(desc)
            if m_oh and m_oh.group(1).strip():
                forbidden.add(m_oh.group(1).strip())

    diag = run_record.get("diagnostics") if isinstance(run_record.get("diagnostics"), dict) else {}
    diag_covs = diag.get("covariates")
    if isinstance(diag_covs, list):
        for item in diag_covs:
            if isinstance(item, dict):
                for k in ("name", "covariate", "source_column", "label"):
                    v = str(item.get(k) or "").strip()
                    if v:
                        forbidden.add(v)
            elif isinstance(item, str) and item.strip():
                forbidden.add(item.strip())

    # Also include `cov_<name>` aliases so prefixed references to model covariates fail closed
    for base_name in list(forbidden):
        if base_name and not base_name.startswith("cov_"):
            forbidden.add(f"cov_{base_name}")

    return forbidden


def _attach_session_raw_columns(runner, run_record: dict, cohort: pd.DataFrame) -> pd.DataFrame:
    """Attach unmapped raw session columns (such as prespecified NCO columns) in-process by subject_id."""
    session_id = str(run_record.get("session_id") or "").strip()
    if not session_id or "subject_id" not in cohort.columns:
        return cohort
    try:
        sess = runner.get_session(session_id)
    except (ContractError, OSError, ValueError):
        return cohort
    cohort_path = sess.get("cohort_path")
    if cohort_path is None or not cohort_path.is_file() or cohort_path.is_symlink():
        return cohort
    try:
        df_raw, _, _ = read_tabular_cohort_bytes(cohort_path.read_bytes(), filename=cohort_path.name)
    except (ContractError, OSError, ValueError):
        return cohort

    ingest_manifest = run_record.get("ingest_manifest") if isinstance(run_record.get("ingest_manifest"), dict) else {}
    col_mapping = ingest_manifest.get("column_mapping") if isinstance(ingest_manifest.get("column_mapping"), dict) else {}
    id_col = str(col_mapping.get("id_column") or "").strip()
    if id_col and id_col in df_raw.columns:
        subj_ids = [
            str(val).strip() if pd.notna(val) and str(val).strip() else f"SUBJ-{idx + 1:06d}"
            for idx, val in enumerate(df_raw[id_col])
        ]
    else:
        subj_ids = [f"SUBJ-{idx + 1:06d}" for idx in range(len(df_raw))]

    lookup = df_raw.copy()
    lookup["__subject_id"] = subj_ids
    lookup = lookup.drop_duplicates(subset=["__subject_id"], keep="first").set_index("__subject_id")
    keys = cohort["subject_id"].astype(str).str.strip()

    enriched = cohort.copy()
    for raw_col in df_raw.columns:
        if raw_col not in enriched.columns:
            enriched[raw_col] = keys.map(lookup[raw_col]).to_numpy()
    return enriched


def _extract_weighted_rwd_baseline(cohort: pd.DataFrame, weights: np.ndarray) -> dict:
    """Compute aggregate weighted RWD baseline summaries (age, female, bmi) without exposing row values."""
    weight_arr = np.asarray(weights, dtype=float)
    if len(cohort) == 0 or weight_arr.shape[0] != len(cohort):
        return {}
    baseline: dict[str, dict] = {}

    def _continuous(candidates: tuple[str, ...]) -> dict | None:
        for col in candidates:
            if col not in cohort.columns:
                continue
            vals = pd.to_numeric(cohort[col], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(vals) & np.isfinite(weight_arr) & (weight_arr > 0.0)
            if not np.any(mask):
                continue
            w = weight_arr[mask]
            x = vals[mask]
            total_w = float(np.sum(w))
            if total_w <= 0.0:
                continue
            mean_val = float(np.sum(w * x) / total_w)
            var_val = float(np.sum(w * (x - mean_val) ** 2) / total_w)
            return {"mean": mean_val, "sd": math.sqrt(max(var_val, 0.0))}
        return None

    def _binary(candidates: tuple[str, ...]) -> dict | None:
        for col in candidates:
            if col not in cohort.columns:
                continue
            vals = pd.to_numeric(cohort[col], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(vals) & np.isfinite(weight_arr) & (weight_arr > 0.0)
            if not np.any(mask):
                continue
            x = vals[mask]
            if not np.all(np.isin(x, (0.0, 1.0))):
                continue
            w = weight_arr[mask]
            total_w = float(np.sum(w))
            if total_w <= 0.0:
                continue
            prop = float(np.sum(w * x) / total_w)
            return {"proportion": min(1.0, max(0.0, prop))}
        return None

    age_summary = _continuous(("age_years", "age", "cov_age_years", "cov_age"))
    if age_summary is not None:
        baseline["age"] = age_summary
    female_summary = _binary(("female", "cov_female"))
    if female_summary is not None:
        baseline["female"] = female_summary
    bmi_summary = _continuous(("bmi_kg_m2", "bmi", "cov_bmi_kg_m2", "cov_bmi"))
    if bmi_summary is not None:
        baseline["bmi"] = bmi_summary
    return baseline


def _extract_persisted_target_nct(run_record: dict) -> str:
    """Return persisted target ``NCT########`` bound to ``run_record`` when present."""
    candidates: list[object] = []
    if isinstance(run_record.get("target_rct"), dict):
        candidates.append(run_record["target_rct"].get("nct_id"))
    if isinstance(run_record.get("normalized_protocol"), dict):
        proto_trct = run_record["normalized_protocol"].get("target_rct")
        if isinstance(proto_trct, dict):
            candidates.append(proto_trct.get("nct_id"))
    if isinstance(run_record.get("alignment_audit"), dict):
        candidates.append(run_record["alignment_audit"].get("nct_id"))
    for item in candidates:
        token = str(item or "").strip().upper()
        if _NCT_ID_RE.fullmatch(token):
            return token
    return ""


def _extract_study_json_nct(study_json: object) -> str:
    if not isinstance(study_json, dict):
        return ""
    direct = str(study_json.get("nctId") or study_json.get("nct_id") or "").strip().upper()
    if _NCT_ID_RE.fullmatch(direct):
        return direct
    proto = study_json.get("protocolSection")
    if isinstance(proto, dict) and isinstance(proto.get("identificationModule"), dict):
        nested = str(proto["identificationModule"].get("nctId") or "").strip().upper()
        if _NCT_ID_RE.fullmatch(nested):
            return nested
    return ""


def _build_locked_nct_mismatch_report() -> dict:
    blocked = audit_benchmark_eligibility(
        {"gate_passed": True},
        {
            "overall_alignment": "mismatched",
            "population_aligned": False,
            "arms_aligned": False,
            "outcome_aligned": False,
            "timeframe_aligned": False,
        },
    )
    blocked["schema_version"] = SCHEMA_VERSION
    blocked["overall_validity_flag"] = "not_interpretable"
    return blocked


def _lock_persisted_run_roles_on_cohort(
    runner,
    run_record: dict,
    cohort: pd.DataFrame,
) -> tuple[pd.DataFrame, str, str | None, str]:
    """Pin authoritative binary treatment, primary outcome, and weight column BEFORE attaching raw columns."""
    locked_weight_col = next(
        (col for col in ("analysis_weight", "normalized_weight", "raw_weight") if col in cohort.columns),
        "analysis_weight",
    )

    locked_trt_arr: np.ndarray | None = None
    norm_proto = run_record.get("normalized_protocol") if isinstance(run_record.get("normalized_protocol"), dict) else {}
    strategies = norm_proto.get("treatment_strategies") if isinstance(norm_proto.get("treatment_strategies"), list) else []
    if "treatment_arm" in cohort.columns and len(strategies) == 2:
        active_ids = {
            str(s.get("id")).strip()
            for s in strategies
            if isinstance(s, dict) and str(s.get("role") or "").strip() == "active" and str(s.get("id") or "").strip()
        }
        control_ids = {
            str(s.get("id")).strip()
            for s in strategies
            if isinstance(s, dict)
            and str(s.get("role") or "").strip() in {"control", "comparator", "reference"}
            and str(s.get("id") or "").strip()
        }
        if len(active_ids) == 1 and len(control_ids) == 1:
            act_id = next(iter(active_ids))
            ctrl_id = next(iter(control_ids))
            arm_vals = cohort["treatment_arm"].astype(str).str.strip()
            if set(arm_vals.unique().tolist()) <= {act_id, ctrl_id}:
                locked_trt_arr = (arm_vals == act_id).to_numpy(dtype=np.int64)

    if locked_trt_arr is None and "treatment_idx" in cohort.columns:
        num_idx = pd.to_numeric(cohort["treatment_idx"], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isfinite(num_idx)) and np.all(np.isin(num_idx, (0.0, 1.0))):
            locked_trt_arr = num_idx.astype(np.int64)

    if locked_trt_arr is None and "treatment" in cohort.columns:
        num_trt = pd.to_numeric(cohort["treatment"], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isfinite(num_trt)) and np.all(np.isin(num_trt, (0.0, 1.0))):
            locked_trt_arr = num_trt.astype(np.int64)

    locked_out_arr: np.ndarray | None = None
    if "event_code" in cohort.columns:
        locked_out_arr = cohort["event_code"].to_numpy(copy=True)
    elif "outcome_event" in cohort.columns:
        locked_out_arr = cohort["outcome_event"].to_numpy(copy=True)

    enriched = _attach_session_raw_columns(runner, run_record, cohort)
    if locked_trt_arr is not None:
        enriched = enriched.copy()
        enriched[_LOCKED_TREATMENT_COL] = locked_trt_arr
        locked_treatment_col = _LOCKED_TREATMENT_COL
    elif "treatment_idx" in enriched.columns:
        locked_treatment_col = "treatment_idx"
    else:
        locked_treatment_col = "treatment"

    locked_outcome_col: str | None = None
    if locked_out_arr is not None:
        if locked_trt_arr is None:
            enriched = enriched.copy()
        enriched[_LOCKED_OUTCOME_COL] = locked_out_arr
        locked_outcome_col = _LOCKED_OUTCOME_COL

    return enriched, locked_treatment_col, locked_outcome_col, locked_weight_col


def _extract_red_window_alerts(report: dict) -> list[dict]:
    alerts = report.get("negative_control_window_alerts")
    if isinstance(alerts, list) and alerts:
        return [dict(item) for item in alerts if isinstance(item, dict)]
    windows = report.get("negative_control_windows")
    if not isinstance(windows, list):
        return []
    extracted: list[dict] = []
    for item in windows:
        if not isinstance(item, dict):
            continue
        diag = item.get("diagnostic")
        win = item.get("window")
        rset = item.get("risk_set") if isinstance(item.get("risk_set"), dict) else {}
        if isinstance(diag, dict) and diag.get("residual_confounding_alert"):
            extracted.append(
                {
                    "label": win.get("label") if isinstance(win, dict) else None,
                    "start_day": win.get("start_day") if isinstance(win, dict) else None,
                    "end_day": win.get("end_day") if isinstance(win, dict) else None,
                    "alert_code": diag.get("alert_code") or diag.get("gate_code"),
                    "estimate": diag.get("estimate"),
                    "p_nco": diag.get("p_nco"),
                    "n_at_risk": rset.get("n_at_risk"),
                    "events": rset.get("events"),
                    "sparse_risk_set_denominator": rset.get("sparse_risk_set_denominator"),
                    "risk_metrics_suppressed": bool(diag.get("risk_metrics_suppressed")),
                }
            )
    return extracted


def _has_red_nco_alert(report: object) -> bool:
    if not isinstance(report, dict):
        return False
    nco = report.get("negative_control")
    if isinstance(nco, dict) and nco.get("residual_confounding_alert"):
        return True
    full_nco = report.get("negative_control_full_period")
    if isinstance(full_nco, dict) and full_nco.get("residual_confounding_alert"):
        return True
    if report.get("window_level_residual_confounding_alert") or report.get("negative_control_any_alert"):
        return True
    return bool(_extract_red_window_alerts(report))


def _load_prior_benchmark_report(runner, run_id: str) -> dict | None:
    prior_path = runner._path(run_id) / "benchmark_result.json"  # noqa: SLF001
    if not prior_path.is_file():
        return None
    prior_path = runner._assert_run_artifact_contained(runner._path(run_id), prior_path)  # noqa: SLF001
    with prior_path.open("r", encoding="utf-8") as stream:
        previous = json.load(stream)
    return sanitize_nco_report_small_cells(previous) if isinstance(previous, dict) else None


def _canonical_window_plan(time_col: str, windows: list[dict]) -> dict:
    spans = sorted(
        (
            {"start_day": int(item["start_day"]), "end_day": int(item["end_day"])}
            for item in windows
            if isinstance(item, dict) and "start_day" in item and "end_day" in item
        ),
        key=lambda item: (item["start_day"], item["end_day"]),
    )
    return {"time_col": str(time_col).strip(), "windows": spans}


def _extract_locked_window_plans(report: object) -> dict[str, dict]:
    if not isinstance(report, dict):
        return {}
    plans: dict[str, dict] = {}
    stored = report.get("locked_nco_window_plans")
    if isinstance(stored, dict):
        for col, plan in stored.items():
            if (
                isinstance(col, str)
                and col.strip()
                and isinstance(plan, dict)
                and isinstance(plan.get("windows"), list)
            ):
                plans[col.strip()] = _canonical_window_plan(
                    str(plan.get("time_col") or ""),
                    plan["windows"],
                )
    receipt = report.get("negative_control_time_receipt")
    if isinstance(receipt, dict):
        col = str(receipt.get("negative_control_outcome_col") or "").strip()
        time_col = str(receipt.get("negative_control_time_col") or "").strip()
        windows = receipt.get("risk_windows")
        if col and time_col and isinstance(windows, list) and col not in plans:
            plans[col] = _canonical_window_plan(time_col, windows)
    return plans


def _merge_locked_window_plans(result: dict, previous: dict | None) -> dict:
    merged = _extract_locked_window_plans(previous)
    merged.update(_extract_locked_window_plans(result))
    if merged:
        result["locked_nco_window_plans"] = merged
    return result


def _sanitize_report_nco_small_cells(result: dict) -> dict:
    if not isinstance(result, dict):
        return result
    sanitized = sanitize_nco_report_small_cells(result)
    if isinstance(sanitized, dict):
        result.clear()
        result.update(sanitized)
    return result


def _preserve_prior_red_nco_alert(result: dict, previous: dict | None, *, nco_requested: bool) -> dict:
    """Fail-closed guard: preserve locked window plans and any prior red NCO alert (full-period or window)."""
    clean_previous = sanitize_nco_report_small_cells(previous) if isinstance(previous, dict) else None
    _merge_locked_window_plans(result, clean_previous)
    _sanitize_report_nco_small_cells(result)
    if not isinstance(clean_previous, dict) or not _has_red_nco_alert(clean_previous):
        return result

    prior_nco = clean_previous.get("negative_control")
    prior_full_nco = clean_previous.get("negative_control_full_period")
    prior_full_red = bool(
        (isinstance(prior_nco, dict) and prior_nco.get("residual_confounding_alert"))
        or (isinstance(prior_full_nco, dict) and prior_full_nco.get("residual_confounding_alert"))
    )
    prior_window_alerts = _extract_red_window_alerts(clean_previous)
    prior_window_red = bool(clean_previous.get("window_level_residual_confounding_alert") or prior_window_alerts)

    current_nco = result.get("negative_control")
    current_full_red = bool(isinstance(current_nco, dict) and current_nco.get("residual_confounding_alert"))
    current_window_alerts = _extract_red_window_alerts(result)
    current_window_red = bool(result.get("window_level_residual_confounding_alert") or current_window_alerts)

    preserved = False
    if prior_full_red and not current_full_red:
        source_full_red = prior_full_nco if (isinstance(prior_full_nco, dict) and prior_full_nco.get("residual_confounding_alert")) else prior_nco
        if isinstance(source_full_red, dict):
            result["negative_control"] = copy.deepcopy(source_full_red)
            result["negative_control_full_period"] = copy.deepcopy(source_full_red)
            preserved = True
    elif not nco_requested and isinstance(prior_nco, dict) and result.get("negative_control") is None:
        result["negative_control"] = copy.deepcopy(prior_nco)
        if isinstance(prior_full_nco, dict):
            result["negative_control_full_period"] = copy.deepcopy(prior_full_nco)
        preserved = True

    if prior_window_red and not current_window_red:
        result["window_level_residual_confounding_alert"] = True
        if prior_window_alerts:
            result["negative_control_window_alerts"] = copy.deepcopy(prior_window_alerts)
        preserved = True

    if not nco_requested:
        for key in (
            "negative_control_time_receipt",
            "negative_control_windows",
            "negative_control_window_comparability",
            "negative_control_window_message_zh",
        ):
            if key not in result and key in clean_previous:
                result[key] = copy.deepcopy(clean_previous[key])
                preserved = True

    effective_full_red = bool((result.get("negative_control") or {}).get("residual_confounding_alert"))
    effective_window_red = bool(result.get("window_level_residual_confounding_alert") or _extract_red_window_alerts(result))
    result["negative_control_any_alert"] = True
    result["negative_control_alert_sources"] = [
        src for src, active in (("full_period", effective_full_red), ("window", effective_window_red)) if active
    ] or list(clean_previous.get("negative_control_alert_sources") or ["prior_red_alert"])
    if preserved or not nco_requested or not (current_full_red or current_window_red):
        result["prior_negative_control_alert_preserved"] = True
    result["consistency_conclusion_allowed"] = False
    if result.get("status") == "benchmarked":
        result["overall_validity_flag"] = "high_residual_bias_risk"
    return _sanitize_report_nco_small_cells(result)


def execute_rest_benchmark(payload: dict, runner) -> dict:
    """Execute ``POST /api/v1/tte/benchmark`` preserving authoritative persisted run state."""
    if not is_benchmarking_enabled():
        return benchmarking_disabled_payload()
    if not isinstance(payload, dict):
        raise ContractError("INVALID_JSON", "Benchmark body must be an object")
    assert_no_ipd_in_benchmark_payload(payload)

    raw_session_id = payload.get("session_id")
    if raw_session_id is not None and not isinstance(raw_session_id, str):
        raise ContractError("RUN_SESSION_MISMATCH", "session_id 必须为字符串且与 run_id 绑定的源会话一致。")
    requested_sid = str(raw_session_id or "").strip()

    run_id = str(payload.get("run_id") or "").strip()
    if not run_id:
        if requested_sid:
            # Resolve in caller's namespace first so unknown/cross-tenant session_id keeps 404 non-disclosure
            runner.get_session(requested_sid)
            raise ContractError(
                "RUN_SESSION_MISMATCH",
                "显式传入 session_id 时必须同时指定归属该会话的 run_id，禁止脱离运行独立混用会话。",
            )
        return benchmark_from_payload(payload, runner)

    with runner._tenant_lock(runner._namespace(), shared=False):  # noqa: SLF001
        run_record = runner.get(run_id)
        persisted_sid = str(run_record.get("session_id") or "").strip()
        if requested_sid and requested_sid != persisted_sid:
            # Probe caller's own namespace first so cross-tenant session_ids return 404 SESSION_NOT_FOUND
            runner.get_session(requested_sid)
            raise ContractError(
                "RUN_SESSION_MISMATCH",
                "请求的 session_id 与该 run_id 持久化绑定的源会话不一致（或该运行无源会话），已失败关闭拒绝混用。",
            )

        for raw_key in payload:
            if raw_key in _FORBIDDEN_RUN_ROLE_OVERRIDE_KEYS or (
                raw_key not in _RUN_BENCHMARK_ALLOWED_KEYS
                and raw_key not in _RUN_BENCHMARK_IGNORED_SPOOF_KEYS
            ):
                raise ContractError(
                    "RUN_ROLE_OVERRIDE_PROHIBITED",
                    f"携带 run_id 对标时，治疗、权重、结局、时间与主键等角色列由服务端持久化产物强锁定，严禁通过请求参数 '{raw_key}' 覆盖或注入未授权角色字段（已失败关闭）。",
                )

        if run_record.get("state") in ("queued", "running"):
            raise ContractError("HANDBACK_RUN_NOT_READY", "[HANDBACK_RUN_NOT_READY] run is not ready for benchmarking")
        if run_record.get("state") not in ("completed", "blocked"):
            raise ContractError("HANDBACK_RUN_FAILED", "[HANDBACK_RUN_FAILED] failed or interrupted run cannot be benchmarked")

        sanitized_record = {key: value for key, value in run_record.items() if key != "sample_cases"}
        forbidden_nco_cols: set[str] | None = None
        for nco_field, field_label in (
            ("negative_control_outcome_col", "阴性对照结局"),
            ("negative_control_time_col", "阴性对照时间"),
        ):
            col_val = str(payload.get(nco_field) or "").strip()
            if not col_val:
                continue
            if forbidden_nco_cols is None:
                forbidden_nco_cols = collect_run_forbidden_nco_columns(sanitized_record)
            if (
                col_val in forbidden_nco_cols
                or col_val.startswith(("ps_", "raw_weight__", "normalized_weight__", "__locked_run_"))
            ):
                raise ContractError(
                    "NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE",
                    f"列 '{col_val}' 已作为本次倾向得分加权协变量或核心暴露/时间/主结局/主键列参与建模，严禁充当{field_label}（已失败关闭）。",
                )

        # Strict allowlist construction: never pass caller-supplied unvalidated keys downstream
        effective_payload: dict = {
            key: payload[key]
            for key in _RUN_BENCHMARK_ALLOWED_KEYS
            if key in payload
        }

        previous = _load_prior_benchmark_report(runner, run_id)

        # Strict persisted NCT parity guard: a run already bound to a specific NCT######## cannot swap to another NCT########
        persisted_nct = _extract_persisted_target_nct(sanitized_record)
        if persisted_nct:
            req_nct_token = str(effective_payload.get("nct_id") or "").strip().upper()
            study_nct_token = _extract_study_json_nct(effective_payload.get("study_json"))
            if (_NCT_ID_RE.fullmatch(req_nct_token) and req_nct_token != persisted_nct) or (
                study_nct_token and study_nct_token != persisted_nct
            ):
                blocked_nct_report = _preserve_prior_red_nco_alert(
                    _build_locked_nct_mismatch_report(),
                    previous,
                    nco_requested=False,
                )
                runner.record_benchmark_artifact(run_id, blocked_nct_report)
                return blocked_nct_report

        cohort, weights = load_run_weights(runner, run_id)
        if cohort is not None and weights is not None:
            cohort, locked_trt_col, locked_out_col, locked_weight_col = _lock_persisted_run_roles_on_cohort(
                runner,
                sanitized_record,
                cohort,
            )
            effective_payload["treatment_col"] = locked_trt_col
            effective_payload["weight_col"] = locked_weight_col
            if locked_out_col is not None:
                effective_payload["outcome_col"] = locked_out_col
        else:
            effective_payload["treatment_col"] = "treatment"
            effective_payload["weight_col"] = "analysis_weight"

        nco_requested = bool(str(effective_payload.get("negative_control_outcome_col") or "").strip())
        if nco_requested:
            if cohort is None or weights is None:
                raise ContractError("NCO_WEIGHTED_COHORT_UNAVAILABLE", "缺少已锁定加权队列，不能执行预设 NCO 时间窗诊断。")
            parsed_nco = validate_prespecified_nco_time_request(effective_payload, sanitized_record, cohort)
            nco_col_key = str(effective_payload.get("negative_control_outcome_col") or "").strip()
            locked_plans = _extract_locked_window_plans(previous)
            current_plan = _canonical_window_plan(parsed_nco["time_col"], parsed_nco["windows"])
            if nco_col_key in locked_plans and locked_plans[nco_col_key] != current_plan:
                raise ContractError(
                    "NCO_WINDOW_RESLICE_PROHIBITED",
                    "同一运行中同一阴性对照列的风险时间窗方案已预设锁定，严禁反复重切起止时间窗以防止事后挑选窗口与跨请求小单元格差分泄露。",
                )

        result = execute_benchmark_request(
            effective_payload,
            run_record=sanitized_record,
            cohort=cohort,
            weights=weights,
        )
        if nco_requested and result.get("status") == "benchmarked":
            result = evaluate_prespecified_nco_windows(
                effective_payload,
                sanitized_record,
                cohort,
                weights,
                effective_payload["treatment_col"],
                effective_payload.get("outcome_col"),
                result,
            )

        # A prior red NCO alert (full-period or window-level) for this locked run
        # cannot be whitewashed by narrowing/switching windows OR by a follow-up
        # benchmark request that omits NCO parameters.
        result = _preserve_prior_red_nco_alert(
            result,
            previous,
            nco_requested=nco_requested,
        )

        if (
            result.get("status") == "benchmarked"
            and cohort is not None
            and weights is not None
            and not ((result.get("baseline_comparability") or {}).get("rows"))
        ):
            rwd_baseline = _extract_weighted_rwd_baseline(cohort, weights)
            if rwd_baseline:
                resolved_nct = str(
                    (result.get("source_receipt") or {}).get("nct_id")
                    or effective_payload.get("nct_id")
                    or ""
                ).strip()
                resolved = resolve_rct_public_results(
                    resolved_nct or None,
                    study_json=effective_payload.get("study_json")
                    if isinstance(effective_payload.get("study_json"), dict)
                    else None,
                    curated_published_summary=effective_payload.get("curated_published_summary")
                    if isinstance(effective_payload.get("curated_published_summary"), dict)
                    else None,
                    allow_live=bool(effective_payload.get("allow_live")),
                )
                if resolved.get("status") == "resolved":
                    rct_baseline = (resolved.get("aggregate") or {}).get("baseline_characteristics") or {}
                    result["baseline_comparability"] = compute_baseline_comparability(rwd_baseline, rct_baseline)

        runner.record_benchmark_artifact(run_id, result)
        return result


def execute_rest_nce_era_guard(payload: dict, runner) -> dict:
    """Run the same pure-synthetic aggregate engine used by CLI and MCP."""
    from emulatrx_tte.nce_era_guard import NceEraError, analyze_nce_era_guard, assert_nce_era_enabled

    assert_nce_era_enabled()
    if not isinstance(payload, dict):
        raise NceEraError("NCE_ERA_PROTOCOL_REQUIRED", "JSON object required")
    if payload.get("project_mode") != "synthetic_only" or "user_cohort" in payload:
        raise NceEraError("NCE_ERA_SYNTHETIC_ONLY", "Only synthetic_only input is allowed")
    run_id = payload.get("run_id")
    if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
        raise NceEraError("NCE_ERA_RUN_INVALID", "run_id must be a nonempty string")
    if run_id:
        status = runner.get(run_id)
        if status.get("project_mode") != "synthetic_only" or status.get("kind") != "synthetic_tte":
            raise NceEraError("NCE_ERA_SYNTHETIC_ONLY", "Only synthetic_tte runs are accepted")
        import csv
        import hashlib
        cohort_path = runner._path(run_id) / "screen" / "eligible_cohort.csv"  # noqa: SLF001
        try:
            cohort_path = runner._assert_run_artifact_contained(runner._path(run_id), cohort_path)  # noqa: SLF001
            with cohort_path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                id_col = next((name for name in ("synthetic_case_id", "subject_id") if name in (reader.fieldnames or [])), None)
                if id_col is None:
                    raise NceEraError("NCE_ERA_RUN_COHORT_MISMATCH", "Locked run has no synthetic subject ID column")
                if not {"treatment_idx", "event_code"}.issubset(reader.fieldnames or []):
                    raise NceEraError("NCE_ERA_RUN_COHORT_MISMATCH", "Locked run lacks treatment/outcome roles")
                expected_roles = {}
                for row in reader:
                    try:
                        arm = int(row["treatment_idx"])
                        event = int(row["event_code"])
                    except (TypeError, ValueError) as exc:
                        raise NceEraError("NCE_ERA_RUN_COHORT_MISMATCH", "Locked run has invalid roles") from exc
                    if arm not in (0, 1) or event < 0:
                        raise NceEraError("NCE_ERA_RUN_COHORT_MISMATCH", "Locked run has invalid treatment/outcome roles")
                    expected_roles[str(row[id_col])] = (arm, int(event == 1))
        except (OSError, csv.Error, ContractError) as exc:
            raise NceEraError("NCE_ERA_RUN_COHORT_MISMATCH", "Locked run cohort is unavailable") from exc
        supplied_rows = payload.get("rows")
        supplied_ids = ([row.get("subject_id") for row in supplied_rows]
                        if isinstance(supplied_rows, list) and all(isinstance(row, dict) for row in supplied_rows) else [])
        if len(expected_roles) != len(supplied_ids) or set(expected_roles) != set(supplied_ids):
            raise NceEraError("NCE_ERA_RUN_COHORT_MISMATCH", "SYN-* rows must exactly match locked run subjects")
        if any((row.get("treatment"), row.get("outcome")) != expected_roles[row["subject_id"]]
               for row in supplied_rows):
            raise NceEraError("NCE_ERA_RUN_COHORT_MISMATCH", "Treatment/outcome roles must match locked run")
    receipt = analyze_nce_era_guard(payload)
    if run_id:
        receipt["source_run_id"] = run_id
        receipt["eligible_cohort_sha256"] = hashlib.sha256(cohort_path.read_bytes()).hexdigest()
        receipt = runner.record_nce_era_artifact(run_id, receipt)
    return receipt
