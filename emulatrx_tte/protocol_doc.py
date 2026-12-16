"""Deterministic Chinese TTE Clinical Study Design Protocol renderer (Markdown + offline self-contained HTML).

Supports both:
- ``tte-protocol-v1`` (static baseline & fixed landmark designs across ``user_cohort``, ``simulated_cohort``, ``synthetic_only``)
- ``tte-ccw-v1`` (bilateral grace-period Clone-Censor-Weight designs)

Security & privacy invariants:
- 100% pure Python deterministic template translation (zero LLM calls, zero hallucinated fields, byte-for-byte reproducible).
- Rejects any payload containing row-level patient arrays (``rows``, ``records``, ``patients``, ``ipd``, ``cohort_rows``, ``data_rows``, etc.) fail-closed with ``ContractError("ROW_LEVEL_DATA_PROHIBITED", ...)``.
- Offline self-contained HTML with zero external scripts, stylesheets, fonts, or images; all dynamic text escaped with ``html.escape(..., quote=True)``.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
import re
from typing import Any

from ._common import (
    ALLOWED_SOURCE_MODES,
    METHODOLOGICAL_DISCLAIMER,
    OBSERVATIONAL_CAUSAL_ASSUMPTIONS,
    PROHIBITED_CLAIMS,
    PROTOCOL_VERSION,
    SIMULATED_COHORT_CLAIMS,
    SOURCE_MODE_SIMULATED_COHORT,
    SOURCE_MODE_SYNTHETIC_ONLY,
    SOURCE_MODE_USER_COHORT,
    USER_COHORT_CAUSAL_CLAIMS,
    ContractError,
    atomic_publish,
    check_destination,
    code_provenance,
    dependency_versions,
    json_bytes,
    read_strict_json,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from .ccw import (
    CCW_IDENTIFICATION_ASSUMPTIONS,
    CCW_PROTOCOL_VERSION,
    validate_ccw_protocol_dict,
)
from .protocol import validate_protocol_dict


PROTOCOL_DOC_ENV_FLAG = "EMULATRX_ENABLE_PROTOCOL_DOC"
_DISABLED_ENV_VALUES = frozenset({"0", "false", "off", "no"})

PROHIBITED_ROW_LEVEL_KEYS = frozenset(
    {
        "rows",
        "records",
        "patients",
        "ipd",
        "cohort_rows",
        "data_rows",
        "individual_records",
        "patient_rows",
        "raw_rows",
        "sample_cases",
    }
)

_SOURCE_MODE_BADGE_ZH = {
    SOURCE_MODE_USER_COHORT: "自有脱敏队列真项目分析（user_cohort · 观察性因果推断）",
    SOURCE_MODE_SIMULATED_COHORT: "无数据目标试验模拟可行性预演（simulated_cohort · 非真实患者数据、非临床疗效证据）",
    SOURCE_MODE_SYNTHETIC_ONLY: "纯合成方法学基准演示（synthetic_only · 非真实患者数据、非临床疗效证据）",
}

_ESTIMAND_DESC_ZH = {
    "ATO": "重叠人群平均处理效应（Average Treatment Effect in the Overlap Population, ATO · 倾向性评分重叠加权）",
    "ATE": "目标全人群平均处理效应（Average Treatment Effect, ATE · 逆概率处理加权 IPTW）",
    "ATT": "处理组人群平均处理效应（Average Treatment Effect in the Treated, ATT）",
    "PAIRWISE_ATO": "多臂成对重叠人群平均处理效应（Pairwise ATO）",
    "GENERALIZED_ATO": "多臂广义共同临床均衡人群平均处理效应（Generalized Overlap ATO）",
}

_EFFECT_MEASURE_DESC_ZH = {
    "RD": "预设评估时点累计发生率风险差（Risk Difference = CIF_试验臂(t*) - CIF_对照臂(t*)）",
    "RR_CIF": "预设评估时点累计发生率风险比（Risk Ratio = CIF_试验臂(t*) / CIF_对照臂(t*)，同步用于计算未测混杂敏感性 E-value）",
    "sHR": "Fine–Gray 亚分布风险比（Subdistribution Hazard Ratio，显式保留竞争事件时间依赖 IPCW 风险集）",
    "csHR": "原因特异 Cox 风险比（Cause-Specific Hazard Ratio，同时拟合主要事件与竞争事件）",
    "HR": "Cox 比例风险比（Hazard Ratio）",
}


def is_protocol_doc_enabled() -> bool:
    """Return True unless ``EMULATRX_ENABLE_PROTOCOL_DOC`` explicitly disables the feature."""
    raw = os.environ.get(PROTOCOL_DOC_ENV_FLAG, "1")
    return str(raw).strip().lower() not in _DISABLED_ENV_VALUES


def assert_protocol_doc_enabled() -> None:
    if not is_protocol_doc_enabled():
        raise ContractError(
            "PROTOCOL_DOC_FEATURE_DISABLED",
            f"PROTOCOL_DOC_FEATURE_DISABLED: deterministic protocol document rendering is disabled via {PROTOCOL_DOC_ENV_FLAG}=0.",
        )


MAX_PROTOCOL_SCAN_DEPTH = 32
MAX_PROTOCOL_SCAN_NODES = 10_000
MAX_PROTOCOL_SCAN_BYTES = 2 * 1024 * 1024


def assert_no_row_level_data(obj: Any, *, context: str = "payload") -> None:
    """Exhaustively reject any nested payload carrying row-level patient records; fail closed on excessive complexity."""
    visited_nodes = 0
    visited_bytes = 0
    root_ancestors: frozenset[int] = frozenset()
    stack: list[tuple[Any, str, int, frozenset[int]]] = [(obj, context, 0, root_ancestors)]

    while stack:
        cur, cur_ctx, depth, ancestors = stack.pop()
        if depth > MAX_PROTOCOL_SCAN_DEPTH:
            raise ContractError(
                "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: '{cur_ctx}' exceeds maximum nesting depth "
                f"({MAX_PROTOCOL_SCAN_DEPTH}); refusing partial row-level privacy scan.",
            )
        visited_nodes += 1
        if visited_nodes > MAX_PROTOCOL_SCAN_NODES:
            raise ContractError(
                "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum node count "
                f"({MAX_PROTOCOL_SCAN_NODES}); refusing partial row-level privacy scan.",
            )

        if isinstance(cur, (str, bytes, bytearray)):
            raw_len = len(cur.encode("utf-8", errors="replace")) if isinstance(cur, str) else len(cur)
            visited_bytes += raw_len
            if visited_bytes > MAX_PROTOCOL_SCAN_BYTES:
                raise ContractError(
                    "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                    f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum scan payload size "
                    f"({MAX_PROTOCOL_SCAN_BYTES} bytes); refusing partial row-level privacy scan.",
                )
            continue

        if isinstance(cur, dict):
            obj_id = id(cur)
            if obj_id in ancestors:
                raise ContractError(
                    "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                    f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: cyclic container reference detected at '{cur_ctx}'.",
                )
            next_ancestors = ancestors | {obj_id}
            items = list(cur.items())
            for key, _val in items:
                key_s = str(key).strip()
                visited_bytes += len(key_s.encode("utf-8", errors="replace"))
                if visited_bytes > MAX_PROTOCOL_SCAN_BYTES:
                    raise ContractError(
                        "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                        f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum scan payload size "
                        f"({MAX_PROTOCOL_SCAN_BYTES} bytes).",
                    )
                if key_s.lower() in PROHIBITED_ROW_LEVEL_KEYS:
                    raise ContractError(
                        "ROW_LEVEL_DATA_PROHIBITED",
                        f"ROW_LEVEL_DATA_PROHIBITED: row-level patient record field '{key_s}' in {cur_ctx} is strictly prohibited in protocol rendering.",
                    )
            for key, val in reversed(items):
                key_s = str(key).strip()
                stack.append((val, f"{cur_ctx}.{key_s}", depth + 1, next_ancestors))
        elif isinstance(cur, (list, tuple, set, frozenset)):
            obj_id = id(cur)
            if obj_id in ancestors:
                raise ContractError(
                    "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                    f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: cyclic sequence reference detected at '{cur_ctx}'.",
                )
            next_ancestors = ancestors | {obj_id}
            seq = list(cur)
            for idx in range(len(seq) - 1, -1, -1):
                stack.append((seq[idx], f"{cur_ctx}[{idx}]", depth + 1, next_ancestors))


_LINE_BREAK_CTRL_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f\u2028\u2029]+")
_SAFE_CTGOV_HTTPS_URL_RE = re.compile(r"^https://clinicaltrials\.gov/study/NCT[0-9]{8}\Z")

_KNOWN_ARM_STATUS_CODES = frozenset(
    {
        "exact_dual_arm",
        "single_intervention_matched",
        "unspecified",
        "aligned",
        "class_dual_arm",
        "single_arm_or_comparator_mismatch",
        "unmatched_interventions",
        "arm_mismatch_reference",
        "unverified_arms",
        "unverified_mismatch",
    }
)

_KNOWN_OVERALL_STATUS_CODES = frozenset(
    {
        "protocol_aligned",
        "partial_protocol_reference",
        "protocol_mismatch_reference",
        "protocol_divergent_reference",
        "arm_mismatch_reference",
        "non_efficacy_excluded",
        "unverified_mismatch",
    }
)


def _esc(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _md_inline(value: object) -> str:
    """Collapse all line/control breaks and escape Markdown backslash/link/image/block/table/HTML tokens."""
    text = _LINE_BREAK_CTRL_RE.sub(" ", "" if value is None else str(value)).strip()
    for ch in ("\\", "|", "#", "`", "<", ">", "!", "[", "]", "(", ")"):
        text = text.replace(ch, f"\\{ch}")
    return text


def _md_code(value: object) -> str:
    """Sanitize dynamic text placed inside single-backtick Markdown code spans."""
    text = _LINE_BREAK_CTRL_RE.sub(" ", "" if value is None else str(value)).strip()
    cleaned = text.replace("`", "'").replace("|", "\\|")
    return cleaned or "—"


def _md_cell(value: object) -> str:
    return _md_inline(value)


def _fmt_num(value: int | float) -> str:
    fval = float(value)
    if abs(fval - round(fval)) <= 1e-9:
        return str(int(round(fval)))
    return f"{fval:g}"


def _safe_https_url(raw_url: object, fallback_nct: str = "") -> str:
    """Return strictly canonical ClinicalTrials.gov study URLs; reject all arbitrary or syntax-Injection URLs."""
    norm_nct = str(fallback_nct or "").strip().upper()
    if norm_nct and re.fullmatch(r"NCT[0-9]{8}", norm_nct):
        return f"https://clinicaltrials.gov/study/{norm_nct}"
    text = str(raw_url or "").strip()
    if _SAFE_CTGOV_HTTPS_URL_RE.fullmatch(text):
        return text
    return ""


def _extract_safe_ingest_meta(ingest_manifest: dict | None) -> dict[str, Any]:
    if not isinstance(ingest_manifest, dict):
        return {}
    col_map = ingest_manifest.get("column_mapping")
    cov_labels = ingest_manifest.get("covariate_display_labels")
    arm_counts = ingest_manifest.get("arm_counts")
    event_counts = ingest_manifest.get("event_counts")
    time_conv = ingest_manifest.get("time_conversion")
    dropped = ingest_manifest.get("dropped_constant_or_collinear_covariates")
    return {
        "source_mode": str(ingest_manifest.get("source_mode") or ""),
        "input_filename": str(ingest_manifest.get("input_filename") or ""),
        "input_sha256": str(ingest_manifest.get("input_sha256") or ""),
        "raw_row_count": ingest_manifest.get("raw_row_count"),
        "eligible_row_count": ingest_manifest.get("eligible_row_count"),
        "arm_counts": dict(arm_counts) if isinstance(arm_counts, dict) else {},
        "event_counts": dict(event_counts) if isinstance(event_counts, dict) else {},
        "zero_competing_events_notice": str(ingest_manifest.get("zero_competing_events_notice") or ""),
        "time_conversion": dict(time_conv) if isinstance(time_conv, dict) else {},
        "column_mapping": dict(col_map) if isinstance(col_map, dict) else {},
        "covariate_display_labels": {str(k): str(v) for k, v in cov_labels.items()} if isinstance(cov_labels, dict) else {},
        "dropped_covariates": list(dropped) if isinstance(dropped, list) else [],
    }


def _merge_target_rct(
    protocol_rct: dict | None,
    extra_rct: dict | None,
    *,
    confirm_arm_mismatch: bool = False,
    confirm_protocol_mismatch: bool = False,
) -> dict[str, Any] | None:
    merged: dict[str, Any] = {}
    if isinstance(protocol_rct, dict):
        merged.update(protocol_rct)
    if isinstance(extra_rct, dict):
        has_authoritative_audit = any(
            k in extra_rct for k in ("arm_alignment_status", "overall_alignment_status", "dimension_audit")
        )
        for k, v in extra_rct.items():
            if v not in (None, "") or (
                has_authoritative_audit
                and k in (
                    "arm_alignment_warning",
                    "protocol_alignment_warning",
                    "arm_alignment_status",
                    "overall_alignment_status",
                )
            ):
                merged[k] = v
    raw_nct = str(merged.get("nct_id") or "").strip()
    if not raw_nct:
        return None
    nct_id = raw_nct.upper() if re.fullmatch(r"NCT[0-9]{8}", raw_nct.upper()) else re.sub(r"[^A-Za-z0-9_-]+", "_", raw_nct)[:32]
    if not nct_id:
        return None
    po_list = merged.get("primary_outcomes") if isinstance(merged.get("primary_outcomes"), list) else []
    po0 = po_list[0] if po_list and isinstance(po_list[0], dict) else {}
    exp_arms = merged.get("experimental_arms") if isinstance(merged.get("experimental_arms"), list) else []
    comp_arms = merged.get("comparator_arms") if isinstance(merged.get("comparator_arms"), list) else []

    raw_arm_status = str(merged.get("arm_alignment_status") or "").strip()
    raw_arm_warn = str(merged.get("arm_alignment_warning") or "").strip()
    raw_overall_status = str(merged.get("overall_alignment_status") or "").strip()
    raw_proto_warn = str(merged.get("protocol_alignment_warning") or "").strip()

    arm_status = (
        raw_arm_status
        if raw_arm_status in _KNOWN_ARM_STATUS_CODES
        else ("unverified_mismatch" if raw_arm_status else "")
    )
    overall_status = (
        raw_overall_status
        if raw_overall_status in _KNOWN_OVERALL_STATUS_CODES
        else ("unverified_mismatch" if raw_overall_status else "")
    )

    has_arm_divergence = bool(raw_arm_warn) or (
        bool(arm_status)
        and arm_status not in ("exact_dual_arm", "single_intervention_matched", "unspecified", "aligned")
    )
    has_proto_divergence = bool(raw_proto_warn) or (
        bool(overall_status) and overall_status != "protocol_aligned"
    )
    has_any_divergence = has_arm_divergence or has_proto_divergence

    arm_confirmed = type(confirm_arm_mismatch) is bool and confirm_arm_mismatch is True
    proto_confirmed = (type(confirm_protocol_mismatch) is bool and confirm_protocol_mismatch is True) or (
        has_arm_divergence and arm_confirmed and overall_status in ("", "arm_mismatch_reference")
    )
    divergence_confirmed = bool(
        has_any_divergence
        and (not has_arm_divergence or arm_confirmed)
        and (not has_proto_divergence or proto_confirmed)
    )

    # Root-cause isolation: NEVER echo caller-supplied warning free text unless the corresponding typed boolean is True.
    if has_arm_divergence:
        if arm_confirmed:
            safe_arm_warn = (
                raw_arm_warn
                or f"双臂对标偏离参考声明（研究者已显式确认）：目标试验 {nct_id} 对齐状态码为 {arm_status or 'arm_mismatch_reference'}。"
            )
        else:
            arm_code_disp = arm_status or "unverified_mismatch"
            safe_arm_warn = (
                f"双臂对标偏离警示（系统核验：未显式确认；对齐状态码：{arm_code_disp}）："
                f"目标试验 {nct_id} 与当前方案存在双臂偏离且当前渲染调用未提供研究者双臂偏离布尔确认标志，"
                "不可视作已确认对标（调用方附带的未核验警告说明已隔离省略）。"
            )
    else:
        safe_arm_warn = ""

    if has_proto_divergence:
        if proto_confirmed:
            safe_proto_warn = (
                raw_proto_warn
                or f"四维 PICO-T 方案偏离参考声明（研究者已显式确认）：目标试验 {nct_id} 综合对齐状态码为 {overall_status or 'protocol_mismatch_reference'}。"
            )
        else:
            proto_code_disp = overall_status or "unverified_mismatch"
            safe_proto_warn = (
                f"PICO-T 方案偏离警示（系统核验：未显式确认；综合对齐状态码：{proto_code_disp}）："
                f"目标试验 {nct_id} 与当前方案存在四维偏离且当前渲染调用未提供研究者方案偏离布尔确认标志，"
                "不可视作已确认对标（调用方附带的未核验警告说明已隔离省略）。"
            )
    else:
        safe_proto_warn = ""

    raw_src = str(merged.get("source") or "clinicaltrials_gov_api_v2").strip()
    safe_src = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_src)[:64] or "clinicaltrials_gov_api_v2"
    raw_sha = str(merged.get("receipt_sha256") or "").strip()
    safe_sha = raw_sha.lower() if re.fullmatch(r"[0-9a-fA-F]{64}", raw_sha) else ""

    return {
        "nct_id": nct_id,
        "brief_title": str(merged.get("brief_title") or nct_id).strip(),
        "record_url": _safe_https_url(merged.get("record_url"), fallback_nct=nct_id),
        "source": safe_src,
        "receipt_sha256": safe_sha,
        "experimental_arms": [str(a).strip() for a in exp_arms if str(a).strip()],
        "comparator_arms": [str(a).strip() for a in comp_arms if str(a).strip()],
        "primary_outcome_measure": str(merged.get("primary_outcome_measure") or po0.get("measure") or "").strip(),
        "primary_outcome_timeframe": str(merged.get("primary_outcome_timeframe") or po0.get("timeFrame") or "").strip(),
        "arm_alignment_status": arm_status,
        "arm_alignment_warning": safe_arm_warn,
        "overall_alignment_status": overall_status,
        "protocol_alignment_warning": safe_proto_warn,
        "has_any_divergence": has_any_divergence,
        "divergence_confirmed": divergence_confirmed,
    }


def _normalize_any_protocol(protocol: dict) -> tuple[str, str, str, dict]:
    if not isinstance(protocol, dict):
        raise ContractError("INVALID_TYPE", "Protocol must be a JSON object")
    is_ccw = protocol.get("protocol_version") == CCW_PROTOCOL_VERSION or "grace_period_spec" in protocol
    if is_ccw:
        norm = validate_ccw_protocol_dict(protocol)
        return "tte-ccw-v1", "grace_period_ccw", str(norm.get("source_mode") or SOURCE_MODE_SYNTHETIC_ONLY), norm

    # Strip non-schema keys only if caller passed an already-enriched wrapper? No: validate_protocol_dict enforces exact keys.
    norm = validate_protocol_dict(protocol)
    landmark_day = int(norm["time_zero"].get("landmark_day", 0))
    design_mode = "landmark" if norm["assignment_mode"] == "observational_landmark" or landmark_day > 0 else "static"
    source_mode = str(norm.get("project_mode") or SOURCE_MODE_SYNTHETIC_ONLY)
    if source_mode not in ALLOWED_SOURCE_MODES:
        source_mode = SOURCE_MODE_SYNTHETIC_ONLY
    return "tte-protocol-v1", design_mode, source_mode, norm


def _build_structured_sections(
    *,
    schema: str,
    design_mode: str,
    source_mode: str,
    normalized: dict,
    protocol_sha256: str,
    ingest_meta: dict[str, Any],
    rct_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """Construct canonical 5-chapter clinical content shared 1:1 between Markdown and HTML renderers."""
    study_title = str(normalized["study_title"])
    sim_label = str(normalized["simulation_or_data_label"])
    mode_badge = _SOURCE_MODE_BADGE_ZH.get(source_mode, _SOURCE_MODE_BADGE_ZH[SOURCE_MODE_SYNTHETIC_ONLY])

    design_label_map = {
        "static": "静态基线分配模式（observational_baseline，landmark_day = 0）",
        "landmark": f"固定地标分配模式（observational_landmark，landmark_day = {normalized.get('time_zero', {}).get('landmark_day', 0)} 天）",
        "grace_period_ccw": "双侧宽限期治疗克隆–人工删失–分臂稳定化 IPCW 模式（tte-ccw-v1）",
    }
    design_label_zh = design_label_map[design_mode]

    # Summary & Seven-element rows
    seven_rows: list[tuple[str, str, str]] = []
    cov_items: list[dict[str, str]] = []
    tv_cov_items: list[dict[str, str]] = []
    gate_items: list[tuple[str, str, str]] = []
    dropped_cov_notes: list[str] = []
    tv_feedback_note = ""

    if schema == "tte-protocol-v1":
        strats = normalized["treatment_strategies"]
        comp_s = strats[0]
        act_list = strats[1:]
        act_labels = " / ".join(s["label"] for s in act_list)
        horizons_str = "、".join(f"{_fmt_num(h)} 天" for h in normalized["followup"]["horizon_days"])
        admin_str = f"{_fmt_num(normalized['followup']['administrative_end_day'])} 天"
        est = normalized["estimand"]
        gates = est["diagnostic_gates"]
        rct_tag = f"对标目标试验 {rct_info['nct_id']}，" if rct_info else ""
        one_liner = (
            f"{rct_tag}围绕「{study_title}」，模拟评估干预策略「{act_labels}」对比对照策略「{comp_s['label']}」"
            f"在预设评估时点（{horizons_str}）的目标因果效应（{est['target_estimand']}）。"
        )
        gate_brief = (
            f"强制设置正值性（positivity_epsilon = {_fmt_num(gates['positivity_epsilon'])}）、"
            f"最小有效样本量比（min_ess_ratio = {_fmt_num(gates['min_ess_ratio'])}）与加权后最大协变量失衡"
            f"（max_abs_smd <= {_fmt_num(gates['max_abs_smd'])}）三道失败关闭（Fail-Closed, exit 3）门禁。"
        )

        # 1. Eligibility
        inc = normalized["eligibility"]["inclusion_criteria"]
        exc = normalized["eligibility"]["exclusion_criteria"]
        map_elig = (ingest_meta.get("column_mapping") or {}).get("eligibility_criteria") or []
        elig_parts: list[str] = []
        for item in inc:
            desc_s = f"（{item['description']}）" if item.get("description") else ""
            elig_parts.append(
                f"纳入 [{item['id']}]: {item['variable']} {item['operator']} {item['value']} "
                f"(assessed_day_offset = {item['assessed_day_offset']}){desc_s}"
            )
        for item in exc:
            desc_s = f"（{item['description']}）" if item.get("description") else ""
            elig_parts.append(
                f"排除 [{item['id']}]: {item['variable']} {item['operator']} {item['value']} "
                f"(assessed_day_offset = {item['assessed_day_offset']}){desc_s}"
            )
        for item in map_elig:
            if isinstance(item, dict) and item.get("variable"):
                kind_zh = "入库前纳入" if item.get("kind", "inclusion") == "inclusion" else "入库前排除"
                elig_parts.append(f"{kind_zh}: {item.get('variable')} {item.get('operator')} {item.get('value')}")
        if not elig_parts:
            fname_note = f"（输入脱敏表 {ingest_meta['input_filename']}）" if ingest_meta.get("input_filename") else ""
            elig_exec = (
                f"入库预筛队列全量纳入{fname_note}（协议内 inclusion_criteria = []、exclusion_criteria = []，"
                "仅执行暴露双臂有效值、正数随访时间及基线协变量完全病例核查；全部判定锁定于时间零点/地标日或之前）"
            )
        else:
            elig_exec = "；".join(elig_parts)
        seven_rows.append(
            (
                "1. 合格纳排标准 (Eligibility Criteria)",
                f"目标随机对照试验预设入组适应证与基线器官功能合格人群（{rct_info['brief_title']}）"
                if rct_info
                else "随机化前完成基线适应证与入排标准筛选的合格受试者",
                elig_exec,
            )
        )

        # 2. Treatment Strategies
        col_map = ingest_meta.get("column_mapping") or {}
        arm_counts = ingest_meta.get("arm_counts") or {}
        strat_parts = []
        for s in strats:
            role_zh = "对照/参照策略" if s == comp_s else "试验/干预策略"
            cnt_note = f"，合格样本 {arm_counts[s['id']]} 例" if s["id"] in arm_counts else ""
            desc_note = f"（执行映射：{s['description']}）" if s.get("description") else ""
            strat_parts.append(f"{role_zh} [{s['id']}, role={s['role']}]: {s['label']}{desc_note}{cnt_note}")
        if col_map.get("treatment_column"):
            strat_parts.append(
                f"原始暴露列 {col_map['treatment_column']}（对照取值 '{col_map.get('comparator_value')}' vs 试验取值 '{col_map.get('active_value')}'）"
            )
        rct_arms_ideal = (
            f"原试验实验组：{' / '.join(rct_info['experimental_arms'])} vs 对照组：{' / '.join(rct_info['comparator_arms'])}"
            if rct_info and (rct_info["experimental_arms"] or rct_info["comparator_arms"])
            else f"随机分配启动干预策略（{act_labels}）对比明确阳性/标准对照策略（{comp_s['label']}）"
        )
        seven_rows.append(("2. 治疗策略 (Treatment Strategies)", rct_arms_ideal, "；".join(strat_parts)))

        # 3. Treatment Assignment
        cov_count = len(normalized.get("covariates") or [])
        weight_zh = "倾向性评分重叠加权（Overlap Weighting）" if "ATO" in est["target_estimand"] else "逆概率处理加权（IPTW）"
        seven_rows.append(
            (
                "3. 治疗分配机制 (Treatment Assignment)",
                "基线随机化分配（期望可测与未测基线混杂自然均衡）",
                f"非随机观察性分配（assignment_mode = {normalized['assignment_mode']}）：假定在控制协议声明的 {cov_count} 项基线特征后满足条件可交换性，采用{weight_zh}消除基线选择偏倚",
            )
        )

        # 4. Time Zero
        tz = normalized["time_zero"]
        lm_day = int(tz.get("landmark_day", 0))
        lm_desc = (
            "landmark_day = 0（静态基线无地标截断：合格判定、暴露策略分配与随访计时于 Day 0 同步启动，杜绝不朽时间偏倚）"
            if lm_day == 0
            else f"landmark_day = {lm_day} 天（固定地标风险集：严格排除在 Day {lm_day} 或之前已发生结局事件或删失的个体，自地标日起算风险）"
        )
        tz_extra = f"；说明：{tz['description']}" if tz.get("description") else ""
        seven_rows.append(
            (
                "4. 时间零点 t0 与地标窗 (Time Zero & Landmark)",
                "完成基线合格评估并随机化分配当日（Day 0）",
                f"锚定事件 anchor_event = {tz['anchor_event']}（day_offset = {tz['day_offset']}）；{lm_desc}{tz_extra}",
            )
        )

        # 5. Follow-up
        tc = ingest_meta.get("time_conversion") or {}
        tc_note = (
            f"；来源时间列 {tc.get('source_column')}（原始单位 {tc.get('source_unit')}，按系数 {tc.get('multiplier_to_days')} 换算为天）"
            if tc.get("source_column")
            else ""
        )
        rct_fu_ideal = (
            f"自随机化起随访至主要终点或数据截止（原试验随访窗：{rct_info['primary_outcome_timeframe']}）"
            if rct_info and rct_info.get("primary_outcome_timeframe")
            else "自随机化当日追踪至主要终点事件、竞争事件、失访或行政截止"
        )
        seven_rows.append(
            (
                "5. 随访窗口与行政截止 (Follow-up Window)",
                rct_fu_ideal,
                f"核心因果评估时点 horizon_days = [{horizons_str}]；行政右删失截止日 administrative_end_day = {admin_str}{tc_note}",
            )
        )

        # 6. Outcomes & Competing Risks
        out = normalized["outcomes"]
        comp_codes_str = ", ".join(str(c) for c in out["competing_event_codes"]) or "无"
        out_map_note = ""
        if col_map.get("outcome_column"):
            out_map_note = (
                f"；原始结局列 {col_map['outcome_column']}（主要事件值 {col_map.get('primary_event_values')}、"
                f"竞争事件值 {col_map.get('competing_event_values')}、删失值 {col_map.get('censor_values')}）"
            )
        zero_comp_note = (
            f"；数据观测提示：{ingest_meta['zero_competing_events_notice']}"
            if ingest_meta.get("zero_competing_events_notice")
            else "；零竞争事件退化契约：若实际观测无 code=2 竞争事件，加权 Aalen–Johansen CIF 精确退化为加权 1-KM，Fine–Gray sHR 等价于原因特异 Cox csHR"
        )
        rct_out_ideal = (
            f"原试验预设主要终点：{rct_info['primary_outcome_measure']}"
            if rct_info and rct_info.get("primary_outcome_measure")
            else "预设主要临床终点事件时间与竞争死亡事件"
        )
        seven_rows.append(
            (
                "6. 结局与竞争风险编码 (Outcomes & Competing Risks)",
                rct_out_ideal,
                f"主要事件 primary_event_code = {out['primary_event_code']}，竞争风险事件编码 competing_event_codes = [{comp_codes_str}]，"
                f"右删失 censor_code = {out['censor_code']}，处理策略 competing_event_handling = {out['competing_event_handling']}"
                f"{out_map_note}{zero_comp_note}",
            )
        )

        # 7. Estimand & Effect Measures
        est_zh = _ESTIMAND_DESC_ZH.get(est["target_estimand"], est["target_estimand"])
        measures_zh = "；".join(
            f"{m}（{_EFFECT_MEASURE_DESC_ZH.get(m, m)}）" for m in est["effect_measures"]
        )
        seven_rows.append(
            (
                "7. 因果估计量与效应指标 (Estimand & Effect Measures)",
                "意向性治疗（ITT）或方案持续（Per-Protocol）边际绝对风险差与相对风险比",
                f"目标因果估计量 target_estimand = {est['target_estimand']}：{est_zh}；预设效应指标 effect_measures：{measures_zh}",
            )
        )

        # Chapter 3: Covariates
        disp_map = ingest_meta.get("covariate_display_labels") or {}
        for idx, cov in enumerate(normalized.get("covariates") or [], start=1):
            cname = cov["name"]
            ctype_zh = {"continuous": "连续型 (continuous)", "binary": "二分类/独热指标 (binary)",
                        "categorical": "多分类变量 (categorical)"}[cov["type"]]
            label = disp_map.get(cname) or cov.get("description") or cname
            if cov.get("description") and disp_map.get(cname) and cov["description"] != disp_map[cname]:
                label = f"{disp_map[cname]} — {cov['description']}"
            cov_items.append(
                {
                    "index": str(idx),
                    "name": cname,
                    "type_zh": ctype_zh,
                    "lock": f"assessed_day_offset = {cov['assessed_day_offset']}（<= landmark_day = {lm_day}）",
                    "label": label,
                }
            )
        for d_item in ingest_meta.get("dropped_covariates") or []:
            if isinstance(d_item, dict) and d_item.get("column"):
                dropped_cov_notes.append(f"{d_item['column']}（剔除原因：{d_item.get('reason', 'constant_or_collinear')}）")

        # Chapter 4: Gates
        gate_items = [
            (
                "正值性边界门禁 (positivity_epsilon)",
                _fmt_num(gates["positivity_epsilon"]),
                "防范倾向性评分贴近 0 或 1 导致的确定性治疗分配与组间重叠坍塌（违例触发 POSITIVITY_VIOLATION，exit 3）。",
            ),
            (
                "最小有效样本量比门禁 (min_ess_ratio)",
                _fmt_num(gates["min_ess_ratio"]),
                "加权后 Kish 有效样本量与原始保留样本量之比不得低于该下限，防止极少数极端权重个体主导估计（违例触发 ESS_RATIO_BELOW_MIN，exit 3）。",
            ),
            (
                "加权后最大协变量失衡门禁 (max_abs_smd)",
                f"<= {_fmt_num(gates['max_abs_smd'])}",
                "全部入模基线特征在加权后的绝对标准化均数差 |SMD| 必须达标（违例触发 SMD_EXCEEDS_MAX，exit 3）。",
            ),
        ]

    else:
        # tte-ccw-v1
        gp = normalized["grace_period_spec"]
        grace_d = float(gp["grace_period_days"])
        step_d = float(gp["period_length_days"])
        max_fu_d = float(gp["max_followup_days"])
        m_g = int(round(grace_d / step_d))
        k_tot = int(round(max_fu_d / step_d))
        horizons_str = "、".join(f"{_fmt_num(h)} 天" for h in gp["evaluation_horizons_days"])
        gates = normalized["diagnostic_gates"]
        ipcw = normalized["ipcw_spec"]

        one_liner = (
            f"围绕「{study_title}」（协议 ID: {normalized['protocol_id']}），采用双侧宽限期克隆–删失–加权（CCW）评估"
            f"策略 1「宽限期 [0, {_fmt_num(grace_d)}] 天内启动治疗」对比策略 0「随访全程始终未启动治疗」"
            f"在预设评估时点（{horizons_str}）的边际竞争风险累计发生率差异，消除延迟启动不朽时间偏倚。"
        )
        gate_brief = (
            f"强制设置宽限期后每克隆最小未删失人数（min_uncensored_subjects_per_clone >= {gates['min_uncensored_subjects_per_clone']}）、"
            f"最小有效样本量比（min_ess_ratio >= {_fmt_num(gates['min_ess_ratio'])}）、"
            f"最大稳定化 IPCW 权重（max_stabilized_weight <= {_fmt_num(gates['max_stabilized_weight'])}）与宽限期后均衡门禁"
            f"（max_post_grace_smd <= {_fmt_num(gates['max_post_grace_smd'])}），违例立即以 exit 3 失败关闭。"
        )

        seven_rows = [
            (
                "1. 合格纳排标准 (Eligibility Criteria)",
                "基线满足目标适应证且尚未启动目标治疗、具备完整基线特征记录的受试者",
                "t0 = 0 合格合成受试者（source_mode = synthetic_only，仅接受 SYN-* 合成标识）全量进入基线风险集，对称展开为 2N 条双策略克隆记录并保留宽限期 <= g 未启动前共享早期事件",
            ),
            (
                "2. 治疗策略 (Treatment Strategies)",
                "策略 1：随机分配在宽限期 [0, g] 内启动目标治疗 vs 策略 0：随机分配全程始终不启动目标治疗",
                f"双侧持续策略对比——策略 0（strategy_0_never_initiate，「始终未启动」）：全随访期内始终不启动治疗，一旦在某离散期启动即于当期期初人工删失；"
                f"策略 1（strategy_1_initiate_within_grace，「宽限期内启动」）：允许在宽限期 [0, {_fmt_num(grace_d)}] 天内自然启动（<= g 早期事件不删失），存活跨越 t = {_fmt_num(grace_d)} 天仍未启动者于宽限期末人工删失",
            ),
            (
                "3. 治疗分配机制 (Treatment Assignment)",
                "基线 1:1 随机化分配至双侧持续治疗策略",
                f"对称双侧克隆 + 人工删失 + 分臂独立稳定化逆删失概率加权（Arm-Specific Stabilized IPCW；"
                f"truncate_quantiles = {ipcw['truncate_quantiles']}，include_admin_ipcw = {ipcw['include_admin_ipcw']}）",
            ),
            (
                "4. 时间零点 t0 与宽限期网格 (Time Zero & Grace-Period Grid)",
                "合格入组随机化当日（t0 = 0），预设给药宽限期 [0, g]",
                f"时间零点 t0 = 0；宽限期窗口 [0, g] = [0, {_fmt_num(grace_d)}] 天，离散期步长 Δ = {_fmt_num(step_d)} 天，"
                f"宽限期离散期数 m_g = {m_g} 期，全随访总离散期数 K = {k_tot} 期（严格整除时间网格）",
            ),
            (
                "5. 随访窗口与行政截止 (Follow-up Window)",
                "自 t0 = 0 追踪至主要事件、竞争事件或最大随访截止日",
                f"预设核心评估时点 evaluation_horizons_days = [{horizons_str}]；最大随访/行政截止日 max_followup_days = {_fmt_num(max_fu_d)} 天（共 K = {k_tot} 期）",
            ),
            (
                "6. 结局与竞争风险编码 (Outcomes & Competing Risks)",
                "主要终点事件与竞争死亡事件并列评估",
                "离散时间竞争风险编码：主要事件 event_code = 1、竞争风险事件 event_code = 2、右删失 event_code = 0；采用分臂 IPCW 加权离散时间 Aalen–Johansen 递推同时估计 CIF_1(t) 与 CIF_2(t)",
            ),
            (
                "7. 因果估计量与效应指标 (Estimand & Effect Measures)",
                "双侧宽限期协议持续边际风险差（RD）与风险比（RR_CIF）",
                "评估策略 1（宽限期内启动）相对策略 0（始终未启动）在各评估时点的边际累计发生率风险差 RD（ccw_rd_event1）、"
                "累计发生率风险比 RR_CIF（ccw_rr_cif_event1 及未测混杂 E-value），并同步量化朴素事后分组不朽时间偏倚膨胀量（naive_rd - ccw_rd）；"
                "置信区间采用克隆前患者主键聚类重拟合 Bootstrap（subject_cluster_bootstrap_with_ipcw_refit）",
            ),
        ]

        for idx, cov in enumerate(normalized["covariates"]["baseline_covariates"], start=1):
            ctype_zh = "连续型 (continuous)" if cov["type"] == "continuous" else "二分类 (binary)"
            cov_items.append(
                {
                    "index": str(idx),
                    "name": cov["name"],
                    "type_zh": ctype_zh,
                    "lock": f"assessed_day_offset = {_fmt_num(cov['assessed_day_offset'])}（<= 0，锁定于 t0 = 0 或之前）",
                    "label": cov.get("description") or cov["name"],
                }
            )
        for idx, tcov in enumerate(normalized["covariates"]["time_varying_covariates"], start=1):
            ctype_zh = "连续型 (continuous)" if tcov["type"] == "continuous" else "二分类 (binary)"
            tv_cov_items.append(
                {
                    "index": str(idx),
                    "name": tcov["name"],
                    "type_zh": ctype_zh,
                    "lock": f"offset_from_period_start_days = {_fmt_num(tcov['offset_from_period_start_days'])} 天（< 0，严格早于第 k 期决策起点 (k-1)*Δ）",
                    "label": tcov.get("description") or tcov["name"],
                }
            )
        tv_feedback_note = (
            "期前时变协变量边界锁（无治疗–混杂反馈边界）：tte-ccw-v1 中声明的 time_varying_covariates 必须严格在每期给药决策起点 (k-1)*Δ 之前测定（offset < 0），"
            "且限定为不受宽限期 (0, g] 内前期给药影响的决策前混杂因素；若存在给药后治疗–混杂反馈（Treatment–Confounder Feedback），须改用序贯目标试验模拟或参数 g-formula。"
        )

        eff_pre_w = gates.get("max_pre_truncation_weight", gates["max_stabilized_weight"])
        gate_items = [
            (
                "宽限期后每克隆最小未删失人数 (min_uncensored_subjects_per_clone)",
                f">= {gates['min_uncensored_subjects_per_clone']} 例",
                "确保策略 1 与策略 0 克隆在跨越宽限期边界 t = g+ 时均保留足够未人工删失受试者（违例触发 UNCENSORED_BELOW_MIN，exit 3）。",
            ),
            (
                "最小克隆有效样本量比 (min_ess_ratio)",
                f">= {_fmt_num(gates['min_ess_ratio'])}",
                "t = g+ 及各评估时点分臂稳定化 IPCW 加权后的 Kish 有效样本量比下限（违例触发 ESS_RATIO_BELOW_MIN，exit 3）。",
            ),
            (
                "截尾前最大稳定化权重上限 (max_pre_truncation_weight)",
                f"<= {_fmt_num(eff_pre_w)}",
                "直接检验纵向正值性违例，防止通过激进分位数截尾掩盖极端逆删失权重（违例触发 PRE_TRUNCATION_WEIGHT_EXCEEDED，exit 3）。",
            ),
            (
                "截尾后最大稳定化权重上限 (max_stabilized_weight)",
                f"<= {_fmt_num(gates['max_stabilized_weight'])}",
                "限制最终用于离散 Aalen–Johansen 估计的最大稳定化 IPCW 权重（违例触发 MAX_WEIGHT_EXCEEDED，exit 3）。",
            ),
            (
                "宽限期后最大协变量失衡门禁 (max_post_grace_smd)",
                f"<= {_fmt_num(gates['max_post_grace_smd'])}",
                "t = g+ 风险集内分臂稳定化 IPCW 加权后的最大绝对标准化均数差 |SMD| 上限（违例触发 POST_GRACE_SMD_EXCEEDS_MAX，exit 3）。",
            ),
        ]
        if "min_truncation_quantile_span" in gates or "max_truncated_weight_fraction" in gates:
            q_span = gates.get("min_truncation_quantile_span", 0.80)
            max_tf = gates.get("max_truncated_weight_fraction", "auto")
            gate_items.append(
                (
                    "分位数截尾保护门禁 (min_truncation_quantile_span / max_truncated_weight_fraction)",
                    f"span >= {q_span}, max_fraction <= {max_tf}",
                    "防止过度裁剪权重扭曲目标边际人群定义（违例触发 EXCESSIVE_WEIGHT_TRUNCATION，exit 3）。",
                )
            )

    if source_mode == SOURCE_MODE_USER_COHORT:
        claims = list(USER_COHORT_CAUSAL_CLAIMS)
        assumptions = list(OBSERVATIONAL_CAUSAL_ASSUMPTIONS)
    elif source_mode == SOURCE_MODE_SIMULATED_COHORT:
        claims = list(SIMULATED_COHORT_CLAIMS)
        assumptions = list(OBSERVATIONAL_CAUSAL_ASSUMPTIONS)
    else:
        claims = list(PROHIBITED_CLAIMS)
        assumptions = list(CCW_IDENTIFICATION_ASSUMPTIONS if schema == "tte-ccw-v1" else OBSERVATIONAL_CAUSAL_ASSUMPTIONS)

    return {
        "study_title": study_title,
        "sim_label": sim_label,
        "schema": schema,
        "protocol_version": str(normalized["protocol_version"]),
        "protocol_id": str(normalized.get("protocol_id") or ""),
        "design_mode": design_mode,
        "design_label_zh": design_label_zh,
        "source_mode": source_mode,
        "mode_badge": mode_badge,
        "protocol_sha256": protocol_sha256,
        "one_liner": one_liner,
        "gate_brief": gate_brief,
        "ingest_meta": ingest_meta,
        "rct_info": rct_info,
        "seven_rows": seven_rows,
        "cov_items": cov_items,
        "tv_cov_items": tv_cov_items,
        "tv_feedback_note": tv_feedback_note,
        "dropped_cov_notes": dropped_cov_notes,
        "gate_items": gate_items,
        "claims": claims,
        "assumptions": assumptions,
        "methodological_disclaimer": str(normalized.get("methodological_disclaimer") or METHODOLOGICAL_DISCLAIMER),
    }


def _render_markdown(sec: dict[str, Any]) -> str:
    lines: list[str] = [
        "# 目标试验模拟（TTE）临床研究设计方案",
        "",
        "> **一眼摘要**",
        f"> - **一句话**：{_md_inline(sec['one_liner'])}",
        f"> - **来源契约**：由 EmulatRx 确定性协议引擎基于规范化契约 `{_md_code(sec['schema'])}`（版本 `{_md_code(sec['protocol_version'])}`，`source_mode = {_md_code(sec['source_mode'])}`，协议 SHA-256 `{_md_code(sec['protocol_sha256'])}`）逐字段 1:1 确定性转译，零大模型润色、零虚构字段。",
        f"> - **方法学与证据边界**：当前模式为「{_md_inline(sec['mode_badge'])}」；{_md_inline(sec['gate_brief'])}",
        "",
        "---",
        "",
        "## 一、项目标识与对标目标 RCT 溯源（Project Identity & Target RCT Provenance）",
        "",
        f"- **研究题目**：{_md_inline(sec['study_title'])}",
    ]
    if sec["protocol_id"]:
        lines.append(f"- **协议标识符（`protocol_id`）**：`{_md_code(sec['protocol_id'])}`")
    lines.extend(
        [
            f"- **协议 Schema 与设计模式**：`{_md_code(sec['schema'])}`（`{_md_code(sec['protocol_version'])}`）｜{_md_inline(sec['design_label_zh'])}",
            f"- **项目与数据模式标签（`source_mode`）**：`{_md_code(sec['source_mode'])}` — {_md_inline(sec['mode_badge'])}",
            f"- **数据与声明标识（`simulation_or_data_label`）**：{_md_inline(sec['sim_label'])}",
        ]
    )

    ing = sec["ingest_meta"]
    if ing.get("input_filename") or ing.get("input_sha256"):
        lines.append(
            f"- **脱敏队列入库元数据摘要**（零逐行记录读取）：来源文件 `{_md_code(ing.get('input_filename') or '—')}`，"
            f"原始文件 SHA-256 `{_md_code(ing.get('input_sha256') or '—')}`，"
            f"原始总行数 `{_md_code(ing.get('raw_row_count', '—'))}` → 合格纳入 `{_md_code(ing.get('eligible_row_count', '—'))}` 例"
        )

    rct = sec["rct_info"]
    if rct:
        safe_nct_md = _md_inline(rct["nct_id"])
        link_md = f"[{safe_nct_md}]({rct['record_url']})" if rct["record_url"] else f"`{_md_code(rct['nct_id'])}`"
        sha_txt = f"`{_md_code(rct['receipt_sha256'])}`" if rct["receipt_sha256"] else "未附带外部收据哈希"
        lines.extend(
            [
                "- **对标目标随机对照试验（Target RCT）**：",
                f"  - **注册号与官方链接**：{link_md}（数据源：`{_md_code(rct['source'])}`，公开收据 SHA-256：{sha_txt}）",
                f"  - **官方试验名称（`brief_title`）**：{_md_inline(rct['brief_title'])}",
            ]
        )
        if rct["experimental_arms"] or rct["comparator_arms"]:
            exp_txt = _md_code(" / ".join(rct["experimental_arms"]) or "—")
            comp_txt = _md_code(" / ".join(rct["comparator_arms"]) or "—")
            lines.append(f"  - **原试验分组**：实验组 `{exp_txt}` vs 对照组 `{comp_txt}`")
        if rct["primary_outcome_measure"] or rct["primary_outcome_timeframe"]:
            lines.append(
                f"  - **原试验主要终点与随访窗**：{_md_inline(rct['primary_outcome_measure'] or '—')}"
                f"（随访时间窗：{_md_inline(rct['primary_outcome_timeframe'] or '—')}）"
            )
        if rct["overall_alignment_status"] or rct["arm_alignment_status"]:
            lines.append(
                f"  - **对齐核验状态**：`overall_alignment_status = {_md_code(rct['overall_alignment_status'] or '—')}`，"
                f"`arm_alignment_status = {_md_code(rct['arm_alignment_status'] or '—')}`"
            )
        if rct["has_any_divergence"]:
            lines.append("")
            if rct["divergence_confirmed"]:
                lines.append("> **⚠️ 目标 RCT 对标偏离参考声明（研究者已显式确认偏离）**")
            else:
                lines.append("> **⚠️ 目标 RCT 对标偏离警示：未显式确认（仅供方法学核查，不可视作已确认对标）**")
                lines.append(
                    "> - **确认状态核验**：当前协议携带目标 RCT 对标偏离信息（存在未显式确认的对标偏离警告），"
                    "本次调用未提供对应布尔确认标志，不得视为已完成对标确认。"
                )
            if rct["arm_alignment_warning"]:
                lines.append(f"> - **双臂对齐偏离说明（`arm_alignment_warning`）**：{_md_inline(rct['arm_alignment_warning'])}")
            if rct["protocol_alignment_warning"]:
                lines.append(f"> - **PICO-T 方案偏离说明（`protocol_alignment_warning`）**：{_md_inline(rct['protocol_alignment_warning'])}")
            lines.append("> - **使用边界**：目标试验在此仅作为纳排结构与随访时间窗的公开参考锚点，不得宣称与原随机对照试验具备直接可比性。")
    else:
        lines.append("- **对标目标随机对照试验（Target RCT）**：当前协议未绑定外部 `ClinicalTrials.gov` 注册试验号（独立协议定义）。")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、目标试验模拟（TTE）七要素设计对照表（Seven-Element TTE Specification）",
            "",
            "| 七要素维度 | 理想目标试验框架 | 本模拟方案执行定义 |",
            "| :--- | :--- | :--- |",
        ]
    )
    for dim, ideal, actual in sec["seven_rows"]:
        lines.append(f"| **{_md_cell(dim)}** | {_md_cell(ideal)} | {_md_cell(actual)} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、混杂控制变量清单与防时间穿越锁（Confounding Control & Anti-Time-Travel Lock）",
            "",
        ]
    )
    if sec["cov_items"]:
        lines.append("### 3.1 基线混杂控制变量清单")
        lines.append("")
        for item in sec["cov_items"]:
            lines.append(
                f"{item['index']}. `{_md_code(item['name'])}`（{_md_inline(item['type_zh'])}｜时间锁：`{_md_code(item['lock'])}`）：{_md_inline(item['label'])}"
            )
    else:
        lines.append("- 当前协议未显式声明独立协变量数组（`covariates` 为空或由外部入库阶段绑定）。")

    if sec["schema"] == "tte-ccw-v1":
        lines.append("")
        lines.append("### 3.2 期前时变混杂变量与无治疗–混杂反馈边界")
        lines.append("")
        if sec["tv_cov_items"]:
            for item in sec["tv_cov_items"]:
                lines.append(
                    f"{item['index']}. `{_md_code(item['name'])}`（{_md_inline(item['type_zh'])}｜时间锁：`{_md_code(item['lock'])}`）：{_md_inline(item['label'])}"
                )
        else:
            lines.append("- `time_varying_covariates = []`（仅基于基线协变量拟合分臂逆删失概率权重）。")
        lines.append(f"- **{_md_inline(sec['tv_feedback_note'])}**")

    if sec["dropped_cov_notes"]:
        lines.append("")
        lines.append("### 3.3 入库阶段自动剔除的常数/完全共线列")
        lines.append("")
        for note in sec["dropped_cov_notes"]:
            lines.append(f"- {_md_inline(note)}")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 四、预设统计可行性与失败关闭（Fail-Closed）质量门禁",
            "",
            "在启动加权生存曲线与 Bootstrap 置信区间估计前，引擎对下列预设客观诊断阈值执行硬性审查；**任一门禁不达标将立即触发失败关闭（CLI `exit 3` / `gate_status = \"blocked\"`），系统严格阻断并拒绝输出任何效应点估计（不生成 `estimates.json` / `ccw_estimates.json`），仅保留本设计方案书与诊断失衡表供研究者复盘修正**：",
            "",
        ]
    )
    for idx, (g_name, g_val, g_desc) in enumerate(sec["gate_items"], start=1):
        lines.append(f"{idx}. **{_md_inline(g_name)}**：阈值 `{_md_code(g_val)}` — {_md_inline(g_desc)}")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 五、方法学免责与因果推断边界声明（Methodological Disclaimer & Provenance）",
            "",
            "### 5.1 显式规则检查器边界",
            f"- 自动化协议与时间戳校验仅能拦截所提供字段与元数据中的**结构性违例或基线后时间穿越泄漏**，无法从观测数据内部检测未测混杂（Unmeasured Confounding）、测量误差或信息性删失，亦不能证明因果有效性（原文：`{_md_code(sec['methodological_disclaimer'])}`）。",
            "",
            "### 5.2 数据与证据红线声明锁",
            *[f"- {_md_inline(c)}" for c in sec["claims"]],
            "",
            "### 5.3 因果识别四大核心假设前提",
            *[f"- {_md_inline(a)}" for a in sec["assumptions"]],
            "",
            "### 5.4 规范化协议 SHA-256 指纹",
            f"- `protocol_sha256`: `{_md_code(sec['protocol_sha256'])}`",
            "",
        ]
    )
    return "\n".join(lines)


def _render_html(sec: dict[str, Any]) -> str:
    rct = sec["rct_info"]
    ing = sec["ingest_meta"]

    ingest_li = ""
    if ing.get("input_filename") or ing.get("input_sha256"):
        ingest_li = (
            "<li><strong>脱敏队列入库元数据摘要（零逐行记录读取）</strong>："
            f"来源文件 <code>{_esc(ing.get('input_filename') or '—')}</code> · "
            f"原始 SHA-256 <code>{_esc(ing.get('input_sha256') or '—')}</code> · "
            f"原始总行数 <code>{_esc(ing.get('raw_row_count', '—'))}</code> → "
            f"合格纳入 <code>{_esc(ing.get('eligible_row_count', '—'))}</code> 例</li>"
        )

    rct_html = "<p><strong>对标目标随机对照试验（Target RCT）</strong>：当前协议未绑定外部 <code>ClinicalTrials.gov</code> 注册试验号（独立协议定义）。</p>"
    if rct:
        nct_link = (
            f"<a href=\"{_esc(rct['record_url'])}\" rel=\"noopener noreferrer\">{_esc(rct['nct_id'])}</a>"
            if rct["record_url"]
            else f"<code>{_esc(rct['nct_id'])}</code>"
        )
        arms_li = ""
        if rct["experimental_arms"] or rct["comparator_arms"]:
            arms_li = (
                f"<li><strong>原试验分组</strong>：实验组 <code>{_esc(' / '.join(rct['experimental_arms']) or '—')}</code> "
                f"vs 对照组 <code>{_esc(' / '.join(rct['comparator_arms']) or '—')}</code></li>"
            )
        out_li = ""
        if rct["primary_outcome_measure"] or rct["primary_outcome_timeframe"]:
            out_li = (
                f"<li><strong>原试验主要终点与随访窗</strong>：{_esc(rct['primary_outcome_measure'] or '—')}"
                f"（随访窗：{_esc(rct['primary_outcome_timeframe'] or '—')}）</li>"
            )
        align_li = ""
        if rct["overall_alignment_status"] or rct["arm_alignment_status"]:
            align_li = (
                f"<li><strong>对齐核验状态</strong>：<code>overall_alignment_status = {_esc(rct['overall_alignment_status'] or '—')}</code> · "
                f"<code>arm_alignment_status = {_esc(rct['arm_alignment_status'] or '—')}</code></li>"
            )
        warn_box = ""
        if rct["has_any_divergence"]:
            warn_items = []
            if rct["divergence_confirmed"]:
                warn_heading = "⚠️ 目标 RCT 对标偏离参考声明（研究者已显式确认偏离）"
            else:
                warn_heading = "⚠️ 目标 RCT 对标偏离警示：未显式确认（仅供方法学核查，不可视作已确认对标）"
                warn_items.append(
                    "<li><strong>确认状态核验</strong>：当前协议携带目标 RCT 对标偏离信息（存在未显式确认的对标偏离警告），"
                    "本次调用未提供对应布尔确认标志，不得视为已完成对标确认。</li>"
                )
            if rct["arm_alignment_warning"]:
                warn_items.append(
                    f"<li><strong>双臂对齐偏离说明（<code>arm_alignment_warning</code>）</strong>：{_esc(rct['arm_alignment_warning'])}</li>"
                )
            if rct["protocol_alignment_warning"]:
                warn_items.append(
                    f"<li><strong>PICO-T 方案偏离说明（<code>protocol_alignment_warning</code>）</strong>：{_esc(rct['protocol_alignment_warning'])}</li>"
                )
            warn_items.append("<li><strong>使用边界</strong>：目标试验仅作为纳排结构与随访时间窗的公开参考锚点，不得宣称与原随机对照试验具备直接可比性。</li>")
            warn_box = (
                "<div class=\"warn-box\" role=\"alert\">"
                f"<strong>{warn_heading}</strong>"
                f"<ul>{''.join(warn_items)}</ul></div>"
            )
        rct_html = (
            "<div class=\"rct-block\"><strong>对标目标随机对照试验（Target RCT）</strong><ul>"
            f"<li><strong>注册号与官方链接</strong>：{nct_link}（数据源：<code>{_esc(rct['source'])}</code> · "
            f"公开收据 SHA-256：<code>{_esc(rct['receipt_sha256'] or '未附带')}</code>）</li>"
            f"<li><strong>官方试验名称（<code>brief_title</code>）</strong>：{_esc(rct['brief_title'])}</li>"
            f"{arms_li}{out_li}{align_li}</ul>{warn_box}</div>"
        )

    seven_trs = "".join(
        f"<tr><td><strong>{_esc(dim)}</strong></td><td>{_esc(ideal)}</td><td>{_esc(actual)}</td></tr>"
        for dim, ideal, actual in sec["seven_rows"]
    )

    if sec["cov_items"]:
        cov_trs = "".join(
            f"<tr><td>{_esc(it['index'])}</td><td><code>{_esc(it['name'])}</code></td>"
            f"<td>{_esc(it['type_zh'])}</td><td><code>{_esc(it['lock'])}</code></td><td>{_esc(it['label'])}</td></tr>"
            for it in sec["cov_items"]
        )
        cov_html = (
            "<h3>3.1 基线混杂控制变量清单</h3>"
            "<table><thead><tr><th>#</th><th>变量名</th><th>特征类型</th><th>防时间穿越锁</th><th>临床含义 / 独热参照说明</th></tr></thead>"
            f"<tbody>{cov_trs}</tbody></table>"
        )
    else:
        cov_html = "<p>当前协议未显式声明独立协变量数组（<code>covariates</code> 为空或由外部入库阶段绑定）。</p>"

    tv_html = ""
    if sec["schema"] == "tte-ccw-v1":
        if sec["tv_cov_items"]:
            tv_trs = "".join(
                f"<tr><td>{_esc(it['index'])}</td><td><code>{_esc(it['name'])}</code></td>"
                f"<td>{_esc(it['type_zh'])}</td><td><code>{_esc(it['lock'])}</code></td><td>{_esc(it['label'])}</td></tr>"
                for it in sec["tv_cov_items"]
            )
            tv_list_html = (
                "<table><thead><tr><th>#</th><th>时变变量名</th><th>特征类型</th><th>期前决策时间锁</th><th>说明</th></tr></thead>"
                f"<tbody>{tv_trs}</tbody></table>"
            )
        else:
            tv_list_html = "<p><code>time_varying_covariates = []</code>（仅基于基线协变量拟合分臂逆删失概率权重）。</p>"
        tv_html = f"<h3>3.2 期前时变混杂变量与无治疗–混杂反馈边界</h3>{tv_list_html}<p class=\"note-box\">{_esc(sec['tv_feedback_note'])}</p>"

    dropped_html = ""
    if sec["dropped_cov_notes"]:
        dropped_html = (
            "<h3>3.3 入库阶段自动剔除的常数/完全共线列</h3><ul>"
            + "".join(f"<li>{_esc(n)}</li>" for n in sec["dropped_cov_notes"])
            + "</ul>"
        )

    gate_trs = "".join(
        f"<tr><td><strong>{_esc(g_name)}</strong></td><td><code>{_esc(g_val)}</code></td><td>{_esc(g_desc)}</td></tr>"
        for g_name, g_val, g_desc in sec["gate_items"]
    )
    claims_lis = "".join(f"<li>{_esc(c)}</li>" for c in sec["claims"])
    assump_lis = "".join(f"<li>{_esc(a)}</li>" for a in sec["assumptions"])
    pid_li = f"<li><strong>协议标识符（<code>protocol_id</code>）</strong>：<code>{_esc(sec['protocol_id'])}</code></li>" if sec["protocol_id"] else ""

    mode_cls = {
        SOURCE_MODE_USER_COHORT: "badge-user",
        SOURCE_MODE_SIMULATED_COHORT: "badge-sim",
        SOURCE_MODE_SYNTHETIC_ONLY: "badge-syn",
    }.get(sec["source_mode"], "badge-syn")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TTE 临床研究设计方案 · {_esc(sec['study_title'])}</title>
<style>
  :root {{
    color-scheme: light;
    --ink: #0f172a;
    --muted: #475569;
    --line: #cbd5e1;
    --bg: #f8fafc;
    --card: #ffffff;
    --accent: #0f766e;
    --accent-soft: #f0fdfa;
    --warn-bg: #fffbeb;
    --warn-border: #d97706;
    --warn-ink: #92400e;
    --danger-bg: #fef2f2;
    --danger-border: #dc2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font: 15px/1.68 -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
  }}
  main {{
    max-width: 1120px;
    margin: 24px auto;
    padding: 28px 32px 44px;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
  }}
  h1 {{ margin: 0 0 10px; font-size: 1.72rem; line-height: 1.35; }}
  h2 {{
    margin: 28px 0 12px;
    padding-bottom: 6px;
    border-bottom: 2px solid #e2e8f0;
    font-size: 1.24rem;
    color: #134e4a;
  }}
  h3 {{ margin: 16px 0 8px; font-size: 1.04rem; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
  }}
  .badge-user {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
  .badge-sim {{ background: #f3e8ff; color: #6b21a8; border: 1px solid #d8b4fe; }}
  .badge-syn {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
  .badge-schema {{ background: #e2e8f0; color: #1e293b; }}
  .summary-box {{
    background: var(--accent-soft);
    border-left: 5px solid var(--accent);
    border-radius: 6px;
    padding: 14px 18px;
    margin: 14px 0 22px;
  }}
  .summary-box ul {{ margin: 6px 0 0; padding-left: 20px; }}
  .warn-box {{
    background: var(--warn-bg);
    border: 1.5px solid var(--warn-border);
    border-radius: 8px;
    padding: 12px 16px;
    margin-top: 12px;
    color: var(--warn-ink);
  }}
  .gate-banner {{
    background: var(--danger-bg);
    border-left: 4px solid var(--danger-border);
    padding: 10px 14px;
    border-radius: 6px;
    margin-bottom: 12px;
    font-size: 0.92rem;
  }}
  .note-box {{
    background: #f1f5f9;
    border-left: 4px solid #475569;
    padding: 10px 14px;
    border-radius: 6px;
    font-size: 0.92rem;
  }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 16px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid var(--line); padding: 9px 11px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 700; }}
  code {{
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 0.86em;
    background: #f1f5f9;
    padding: 1px 5px;
    border-radius: 4px;
    word-break: break-all;
  }}
  a {{ color: var(--accent); }}
  @media print {{
    body {{ background: #fff; }}
    main {{ border: 0; box-shadow: none; margin: 0; max-width: none; padding: 0; }}
  }}
</style>
</head>
<body>
<main>
  <div class="badges">
    <span class="badge {mode_cls}">{_esc(sec['source_mode'])} · {_esc(sec['mode_badge'])}</span>
    <span class="badge badge-schema">Schema: {_esc(sec['schema'])} ({_esc(sec['protocol_version'])})</span>
    <span class="badge badge-schema">设计模式: {_esc(sec['design_mode'])}</span>
  </div>
  <h1>目标试验模拟（TTE）临床研究设计方案：{_esc(sec['study_title'])}</h1>

  <section class="summary-box" aria-label="一眼摘要">
    <strong>一眼摘要</strong>
    <ul>
      <li><strong>一句话</strong>：{_esc(sec['one_liner'])}</li>
      <li><strong>来源契约</strong>：由 EmulatRx 确定性协议引擎基于规范化契约 <code>{_esc(sec['schema'])}</code>（协议 SHA-256：<code>{_esc(sec['protocol_sha256'])}</code>）逐字段 1:1 转译，零大模型生成、零幻觉字段。</li>
      <li><strong>方法学与证据边界</strong>：{_esc(sec['mode_badge'])}；{_esc(sec['gate_brief'])}</li>
    </ul>
  </section>

  <h2>一、项目标识与对标目标 RCT 溯源</h2>
  <ul>
    <li><strong>研究题目</strong>：{_esc(sec['study_title'])}</li>
    {pid_li}
    <li><strong>协议 Schema 与设计模式</strong>：<code>{_esc(sec['schema'])}</code>（版本 <code>{_esc(sec['protocol_version'])}</code>）｜{_esc(sec['design_label_zh'])}</li>
    <li><strong>项目与数据模式标签（<code>source_mode</code>）</strong>：<code>{_esc(sec['source_mode'])}</code> — {_esc(sec['mode_badge'])}</li>
    <li><strong>数据与声明标识（<code>simulation_or_data_label</code>）</strong>：{_esc(sec['sim_label'])}</li>
    {ingest_li}
  </ul>
  {rct_html}

  <h2>二、目标试验模拟（TTE）七要素设计对照表</h2>
  <table>
    <thead>
      <tr>
        <th style="width:20%">七要素维度</th>
        <th style="width:34%">理想目标试验框架</th>
        <th style="width:46%">本模拟方案执行定义</th>
      </tr>
    </thead>
    <tbody>
      {seven_trs}
    </tbody>
  </table>

  <h2>三、混杂控制变量清单与防时间穿越锁</h2>
  {cov_html}
  {tv_html}
  {dropped_html}

  <h2>四、预设统计可行性与失败关闭（Fail-Closed）质量门禁</h2>
  <div class="gate-banner">
    <strong>硬性失败关闭契约（<code>exit 3</code> / <code>gate_status = &quot;blocked&quot;</code>）</strong>：任一预设门禁不达标时，系统立即阻断加权生存与置信区间估计（绝不写出 <code>estimates.json</code> / <code>ccw_estimates.json</code>），仅保留本设计方案书与诊断失衡证据供研究者修正方案。
  </div>
  <table>
    <thead>
      <tr>
        <th style="width:32%">预设质量门禁项</th>
        <th style="width:18%">客观阻断阈值</th>
        <th style="width:50%">统计保护机制与违例行为</th>
      </tr>
    </thead>
    <tbody>
      {gate_trs}
    </tbody>
  </table>

  <h2>五、方法学免责与因果推断边界声明</h2>
  <h3>5.1 显式规则检查器边界</h3>
  <p>自动化协议与时间戳校验仅能检测所提供元数据与字段时间戳中的结构性或基线后时间穿越违例，无法从观测数据内部检测未测混杂、测量误差或信息性删失，亦不能证明因果有效性（原文：<code>{_esc(sec['methodological_disclaimer'])}</code>）。</p>
  <h3>5.2 数据与证据红线声明锁</h3>
  <ul>{claims_lis}</ul>
  <h3>5.3 因果识别四大核心假设前提</h3>
  <ul>{assump_lis}</ul>
  <h3>5.4 规范化协议密码学溯源指纹</h3>
  <p><code>protocol_sha256</code> = <code>{_esc(sec['protocol_sha256'])}</code></p>
</main>
</body>
</html>
"""


def render_protocol_documents(
    protocol: dict,
    *,
    ingest_manifest: dict | None = None,
    target_rct: dict | None = None,
    confirm_arm_mismatch: bool = False,
    confirm_protocol_mismatch: bool = False,
) -> dict[str, Any]:
    """Validate/normalize a TTE v1 or CCW v1 protocol dict and render deterministic Markdown + HTML documents."""
    assert_no_row_level_data(protocol, context="protocol")
    if ingest_manifest is not None:
        if not isinstance(ingest_manifest, dict):
            raise ContractError("INVALID_TYPE", "ingest_manifest must be a JSON object when provided")
        assert_no_row_level_data(ingest_manifest, context="ingest_manifest")
    if target_rct is not None:
        if not isinstance(target_rct, dict):
            raise ContractError("INVALID_TYPE", "target_rct must be a JSON object when provided")
        assert_no_row_level_data(target_rct, context="target_rct")

    schema, design_mode, proto_source_mode, normalized = _normalize_any_protocol(protocol)
    ingest_meta = _extract_safe_ingest_meta(ingest_manifest)
    source_mode = proto_source_mode
    if schema == "tte-protocol-v1" and "project_mode" not in normalized and ingest_meta.get("source_mode") in ALLOWED_SOURCE_MODES:
        source_mode = ingest_meta["source_mode"]

    rct_info = _merge_target_rct(
        normalized.get("target_rct"),
        target_rct,
        confirm_arm_mismatch=confirm_arm_mismatch,
        confirm_protocol_mismatch=confirm_protocol_mismatch,
    )
    norm_bytes = json_bytes(normalized)
    protocol_sha256 = sha256_bytes(norm_bytes)

    sections = _build_structured_sections(
        schema=schema,
        design_mode=design_mode,
        source_mode=source_mode,
        normalized=normalized,
        protocol_sha256=protocol_sha256,
        ingest_meta=ingest_meta,
        rct_info=rct_info,
    )
    md_text = _render_markdown(sections)
    html_text = _render_html(sections)
    md_bytes = md_text.encode("utf-8")
    html_bytes = html_text.encode("utf-8")
    return {
        "schema": schema,
        "design_mode": design_mode,
        "source_mode": source_mode,
        "study_title": normalized["study_title"],
        "protocol_sha256": protocol_sha256,
        "markdown": md_text,
        "html": html_text,
        "markdown_sha256": sha256_bytes(md_bytes),
        "html_sha256": sha256_bytes(html_bytes),
        "normalized_protocol": normalized,
    }


def write_protocol_documents_to_dir(
    target_dir: Path,
    protocol: dict,
    *,
    ingest_manifest: dict | None = None,
    target_rct: dict | None = None,
    confirm_arm_mismatch: bool = False,
    confirm_protocol_mismatch: bool = False,
) -> dict[str, Any]:
    """Render and write ``protocol_document.md`` and ``protocol_document.html`` into ``target_dir``."""
    bundle = render_protocol_documents(
        protocol,
        ingest_manifest=ingest_manifest,
        target_rct=target_rct,
        confirm_arm_mismatch=confirm_arm_mismatch,
        confirm_protocol_mismatch=confirm_protocol_mismatch,
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "protocol_document.md").write_bytes(bundle["markdown"].encode("utf-8"))
    (target_dir / "protocol_document.html").write_bytes(bundle["html"].encode("utf-8"))
    return bundle


def attach_protocol_documents_to_bundle_dir(bundle_dir: Path) -> dict[str, Any] | None:
    """Attach ``protocol_document.md`` and ``protocol_document.html`` to an existing published bundle directory and update ``run_manifest.json``."""
    import json
    import uuid

    norm_path = bundle_dir / "normalized_protocol.json"
    if norm_path.is_symlink() or not norm_path.is_file():
        return None
    proto_obj = json.loads(norm_path.read_text(encoding="utf-8"))
    bundle = render_protocol_documents(proto_obj)

    for fname, raw_bytes in (
        ("protocol_document.md", bundle["markdown"].encode("utf-8")),
        ("protocol_document.html", bundle["html"].encode("utf-8")),
    ):
        dest = bundle_dir / fname
        tmp = bundle_dir / f".{fname}.{uuid.uuid4().hex}.tmp"
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, dest)

    manifest_path = bundle_dir / "run_manifest.json"
    if manifest_path.is_file() and not manifest_path.is_symlink():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out_paths = list(manifest.get("output_paths") or [])
        out_sha = dict(manifest.get("output_sha256") or {})
        for fname in ("protocol_document.html", "protocol_document.md"):
            if fname not in out_paths:
                out_paths.append(fname)
            out_sha[fname] = sha256_file(bundle_dir / fname)
        manifest["output_paths"] = sorted(out_paths)
        manifest["output_sha256"] = {k: out_sha[k] for k in sorted(out_sha)}
        tmp_man = bundle_dir / f".run_manifest.json.{uuid.uuid4().hex}.tmp"
        tmp_man.write_bytes(json_bytes(manifest))
        os.replace(tmp_man, manifest_path)
    return bundle


def render_protocol_command(
    protocol_path: Path,
    out_dir: Path,
    *,
    ingest_manifest_path: Path | None = None,
    target_rct_path: Path | None = None,
) -> dict[str, Any]:
    """CLI handler for ``python -m emulatrx_tte render-protocol`` with sibling atomic staging."""
    check_destination(out_dir)
    raw_proto, proto_obj = read_strict_json(protocol_path, io_error_code="PROTOCOL_IO_ERROR")
    ingest_obj: dict | None = None
    if ingest_manifest_path is not None:
        _, ingest_obj = read_strict_json(
            ingest_manifest_path,
            max_bytes=512 * 1024,
            io_error_code="INGEST_MANIFEST_IO_ERROR",
        )
    rct_obj: dict | None = None
    if target_rct_path is not None:
        _, rct_obj = read_strict_json(
            target_rct_path,
            max_bytes=512 * 1024,
            io_error_code="TARGET_RCT_IO_ERROR",
        )

    bundle = render_protocol_documents(proto_obj, ingest_manifest=ingest_obj, target_rct=rct_obj)
    norm_bytes = json_bytes(bundle["normalized_protocol"])
    md_bytes = bundle["markdown"].encode("utf-8")
    html_bytes = bundle["html"].encode("utf-8")
    commit, code_dirty = code_provenance()
    deps = dependency_versions()
    output_paths = ["normalized_protocol.json", "protocol_document.html", "protocol_document.md"]

    def _populate(stage: Path) -> None:
        (stage / "normalized_protocol.json").write_bytes(norm_bytes)
        (stage / "protocol_document.md").write_bytes(md_bytes)
        (stage / "protocol_document.html").write_bytes(html_bytes)
        manifest = {
            "status": "protocol_document_rendered",
            "activity": "tte_protocol_document_deterministic_render",
            "schema": bundle["schema"],
            "design_mode": bundle["design_mode"],
            "source_mode": bundle["source_mode"],
            "study_title": bundle["study_title"],
            "input_sha256": sha256_bytes(raw_proto),
            "normalized_protocol_sha256": bundle["protocol_sha256"],
            "code_commit": commit,
            "code_dirty": code_dirty,
            "dependency_versions": deps,
            "output_paths": output_paths,
            "output_sha256": {p: sha256_file(stage / p) for p in output_paths},
            "run_at_utc": utc_now_iso(),
        }
        (stage / "run_manifest.json").write_bytes(json_bytes(manifest))

    atomic_publish(out_dir, _populate)
    return {
        "status": "protocol_document_rendered",
        "schema": bundle["schema"],
        "design_mode": bundle["design_mode"],
        "source_mode": bundle["source_mode"],
        "study_title": bundle["study_title"],
        "protocol_sha256": bundle["protocol_sha256"],
        "markdown_sha256": bundle["markdown_sha256"],
        "html_sha256": bundle["html_sha256"],
        "output_path": str(out_dir),
    }
