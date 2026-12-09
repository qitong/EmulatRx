"""Thin REST adapter connecting Step-5 Wizard runs to the frozen ``emulatrx_tte.benchmarking`` engine.

Keeps ``emulatrx_tte/benchmarking.py``, ``emulatrx_preview/mcp_tools.py``, and ``emulatrx_preview/tte_runner.py``
untouched while attaching in-memory session negative-control columns and weighted RWD baseline summaries
for ``run_id``-anchored study-level benchmarking (``ipd_used=false``; zero patient rows returned or persisted).
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from emulatrx_tte._common import ContractError
from emulatrx_tte.benchmarking import (
    benchmarking_disabled_payload,
    compute_baseline_comparability,
    execute_benchmark_request,
    is_benchmarking_enabled,
    resolve_rct_public_results,
)
from emulatrx_tte.cohort_ingest import read_tabular_cohort_bytes
from .mcp_tools import benchmark_from_payload, load_run_weights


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
    }
)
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

    run_record = runner.get(run_id)
    persisted_sid = str(run_record.get("session_id") or "").strip()
    if requested_sid and requested_sid != persisted_sid:
        # Probe caller's own namespace first so cross-tenant session_ids return 404 SESSION_NOT_FOUND
        runner.get_session(requested_sid)
        raise ContractError(
            "RUN_SESSION_MISMATCH",
            f"请求的 session_id 与该 run_id 持久化绑定的源会话不一致（或该运行无源会话），已失败关闭拒绝混用。",
        )

    if run_record.get("state") in ("queued", "running"):
        raise ContractError("HANDBACK_RUN_NOT_READY", "[HANDBACK_RUN_NOT_READY] run is not ready for benchmarking")
    if run_record.get("state") not in ("completed", "blocked"):
        raise ContractError("HANDBACK_RUN_FAILED", "[HANDBACK_RUN_FAILED] failed or interrupted run cannot be benchmarked")

    sanitized_record = {key: value for key, value in run_record.items() if key != "sample_cases"}
    nco_col = str(payload.get("negative_control_outcome_col") or "").strip()
    if nco_col:
        forbidden_nco_cols = collect_run_forbidden_nco_columns(sanitized_record)
        if (
            nco_col in forbidden_nco_cols
            or nco_col.startswith(("ps_", "raw_weight__", "normalized_weight__"))
        ):
            raise ContractError(
                "NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE",
                f"列 '{nco_col}' 已作为本次倾向得分加权协变量或核心暴露/时间/主结局/主键列参与建模，严禁充当阴性对照结局（已失败关闭）。",
            )

    effective_payload = {
        key: value
        for key, value in payload.items()
        if key not in {"tte_result", "alignment_audit", "synthetic_demo", "session_id"}
    }

    cohort, weights = load_run_weights(runner, run_id)
    if cohort is not None and weights is not None:
        cohort = _attach_session_raw_columns(runner, sanitized_record, cohort)
        if "treatment" not in cohort.columns and "treatment_idx" in cohort.columns:
            if not effective_payload.get("treatment_col"):
                effective_payload["treatment_col"] = "treatment_idx"

    result = execute_benchmark_request(
        effective_payload,
        run_record=sanitized_record,
        cohort=cohort,
        weights=weights,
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
