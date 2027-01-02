"""Deterministic one-page offline Chinese Clinician Executive Dossier renderer (``clinician_executive_dossier.html``).

Combines into a single A4-printable, zero-CDN offline HTML clinical report:
- Top risk-gate banners (upstream diagnostic gate fail-closed block & negative-control residual confounding alert)
- Chapter 1: Seven-element Target Trial Emulation design protocol, anti-time-travel covariate lock, attrition waterfall funnel, and inline SVG covariate balance Love Plot
- Chapter 2: Clinician 3-tier debiasing evidence ladder (Tier 1 crude 1-KM/CIF -> Tier 2 1:1 PSM / simple IPTW -> Tier 3 full TTE + plain-language bias attribution) & inline weighted CIF step-curve SVG (strictly omitting Tier-3 point estimates and weighted survival curves when the diagnostic gate is blocked)
- Chapter 3: Target RCT public-results benchmark receipt (``ipd_used=false``), baseline transportability ``SMD_approx`` bars, RCT-DUPLICATE metrics, and Negative-Control Outcome (NCO) probe card (or explicit neutral card when unbenchmarked)
- Chapter 4: Reproducibility audit receipt, four causal identification assumptions, and aggregate artifact SHA-256 inventory

Security & privacy invariants:
- 100% pure Python deterministic rendering (zero LLM calls, zero wall-clock timestamps or random IDs in HTML, byte-for-byte reproducible).
- Rejects any payload carrying row-level patient arrays (``rows``, ``records``, ``patients``, ``ipd``, ``cohort_rows``, ``sample_cases``, etc.) fail-closed with ``ContractError("ROW_LEVEL_DATA_PROHIBITED", ...)``.
- Zero external stylesheets, scripts, fonts, or images; external links strictly restricted to canonical ``https://clinicaltrials.gov/study/NCT########``; all dynamic text in HTML and inline ``<svg>`` escaped via ``html.escape(..., quote=True)``.
"""

from __future__ import annotations

import csv
import html
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import uuid

from ._common import (
    ALLOWED_SOURCE_MODES,
    SOURCE_MODE_SIMULATED_COHORT,
    SOURCE_MODE_SYNTHETIC_ONLY,
    SOURCE_MODE_USER_COHORT,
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
from .benchmarking import INTERPRETIVE_GUARDRAIL
from .protocol_doc import (
    PROHIBITED_ROW_LEVEL_KEYS,
    _build_structured_sections,
    _extract_safe_ingest_meta,
    _fmt_num,
    _merge_target_rct,
    _normalize_any_protocol,
    _safe_https_url,
)


EXECUTIVE_DOSSIER_ENV_FLAG = "EMULATRX_ENABLE_EXECUTIVE_DOSSIER"
EXECUTIVE_DOSSIER_FILENAME = "clinician_executive_dossier.html"
EXECUTIVE_DOSSIER_ALIASES = frozenset(
    {
        "clinician_executive_dossier.html",
        "clinical_summary_report.html",
    }
)
_DISABLED_ENV_VALUES = frozenset({"0", "false", "off", "no"})

_ROW_SUBJECT_ID_KEYS = frozenset(
    {
        "subject_id",
        "subject_ids",
        "__subject_id",
        "patient_id",
        "patient_ids",
        "deid_patient_id",
        "synthetic_case_id",
        "case_no",
        "hospital_id",
    }
)
_EXTRA_PROHIBITED_ROW_KEYS = (
    PROHIBITED_ROW_LEVEL_KEYS
    | _ROW_SUBJECT_ID_KEYS
    | frozenset(
        {
            "subject_rows",
            "subjects",
            "person_period_rows",
        }
    )
)
_ALLOWED_BASELINE_COMPARABILITY_ROW_KEYS = frozenset(
    {
        "covariate",
        "kind",
        "rwd_mean",
        "rwd_sd",
        "rct_mean",
        "rct_sd",
        "rwd_proportion",
        "rct_proportion",
        "smd_approx",
        "transportability_shift_flag",
    }
)
_SCALAR_DISPLAY_TYPES = (str, int, float, bool)
_SAFE_SVG_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

MAX_DOSSIER_SCAN_DEPTH = 36
MAX_DOSSIER_SCAN_NODES = 25_000
MAX_DOSSIER_SCAN_BYTES = 4 * 1024 * 1024

_AGGREGATE_AUDIT_ARTIFACTS = (
    "normalized_protocol.json",
    "protocol_check/normalized_protocol.json",
    "bundle/normalized_protocol.json",
    "protocol_document.md",
    "protocol_document.html",
    "protocol_check_report.md",
    "ingest_manifest.json",
    "bundle/ingest_manifest.json",
    "ingest_attrition.csv",
    "bundle/ingest_attrition.csv",
    "screen/eligibility_attrition.csv",
    "attrition_table.csv",
    "diagnostics/attrition_table.csv",
    "bundle/attrition_table.csv",
    "balance_diagnostics.csv",
    "diagnostics/balance_diagnostics.csv",
    "bundle/balance_diagnostics.csv",
    "balance_post_grace.csv",
    "diagnostics_summary.json",
    "diagnostics/diagnostics_summary.json",
    "bundle/diagnostics_summary.json",
    "ccw_attrition.json",
    "ccw_diagnostics.json",
    "estimates.json",
    "estimates/estimates.json",
    "bundle/estimates.json",
    "ccw_estimates.json",
    "tipping_point_contour.json",
    "tipping_point_contour.svg",
    "subgroup_hte.json",
    "subgroup_hte.svg",
    "misclassification_qba.json",
    "misclassification_qba.svg",
    "bundle/tipping_point_contour.json",
    "bundle/tipping_point_contour.svg",
    "bundle/subgroup_hte.json",
    "bundle/subgroup_hte.svg",
    "audit_report.md",
    "cif_curves.csv",
    "curves/ccw_cif_curves.csv",
    "curves/naive_cif_curves.csv",
    "report.html",
    "dualmode_report.html",
    "ccw_preview_report.html",
    "benchmark_result.json",
    "nce_era_guard.json",
    "benchmark_report.json",
)


def is_executive_dossier_enabled() -> bool:
    """Return True unless ``EMULATRX_ENABLE_EXECUTIVE_DOSSIER`` explicitly disables the feature."""
    raw = os.environ.get(EXECUTIVE_DOSSIER_ENV_FLAG, "1")
    return str(raw).strip().lower() not in _DISABLED_ENV_VALUES


def assert_executive_dossier_enabled() -> None:
    if not is_executive_dossier_enabled():
        raise ContractError(
            "EXECUTIVE_DOSSIER_FEATURE_DISABLED",
            f"EXECUTIVE_DOSSIER_FEATURE_DISABLED: clinician executive dossier rendering is disabled via {EXECUTIVE_DOSSIER_ENV_FLAG}=0.",
        )


def _require_scalar_text(value: Any, field_name: str, *, default: str = "") -> str:
    """Require a scalar display value (str | int | float | bool | None); fail closed on any container/object."""
    if value is None:
        return default
    if not isinstance(value, _SCALAR_DISPLAY_TYPES):
        raise ContractError(
            "INVALID_DOSSIER_FIELD_TYPE",
            f"INVALID_DOSSIER_FIELD_TYPE: display field '{field_name}' must be a scalar (str, int, float, bool, or None), got {type(value).__name__}.",
        )
    if isinstance(value, float) and not math.isfinite(value):
        return default
    return str(value)


def _pick_scalar_text(*pairs: tuple[Any, str], fallback: str = "—") -> str:
    """Validate every candidate display field is scalar (rejecting any container), then return first non-empty text or fallback."""
    chosen = ""
    for val, fname in pairs:
        txt = _require_scalar_text(val, fname, default="").strip()
        if not chosen and txt:
            chosen = txt
    return chosen if chosen else fallback


def _esc(val: Any, field_name: str = "display_value") -> str:
    """HTML-escape strictly scalar display text; never serialize dict/list/tuple/set containers into HTML."""
    txt = _require_scalar_text(val, field_name, default="")
    return html.escape(txt, quote=True)


def _safe_svg_color(color_value: Any, fallback: str = "#0f766e") -> str:
    """Accept ONLY strict #RGB or #RRGGBB hex literals for inline SVG paint attributes; fail closed on url(...) or non-hex strings."""
    if not isinstance(fallback, str) or not _SAFE_SVG_HEX_COLOR_RE.fullmatch(fallback):
        fallback = "#0f766e"
    if color_value is None or color_value == "":
        return fallback.lower()
    if not isinstance(color_value, str) or isinstance(color_value, bool):
        raise ContractError(
            "INVALID_SVG_COLOR",
            f"INVALID_SVG_COLOR: inline SVG paint color must be a #RGB or #RRGGBB hex string, got {type(color_value).__name__}.",
        )
    cleaned = color_value.strip()
    if not cleaned:
        return fallback.lower()
    if not _SAFE_SVG_HEX_COLOR_RE.fullmatch(cleaned):
        raise ContractError(
            "INVALID_SVG_COLOR",
            "INVALID_SVG_COLOR: external SVG paint servers (url(...)) and non-hex color strings are strictly prohibited in offline clinician executive dossiers.",
        )
    return cleaned.lower()


def _is_valid_aggregate_baseline_comparability_rows(val: Any, *, cur_ctx: str) -> bool:
    """Allow ``baseline_comparability.rows`` ONLY under benchmark_result as scalar covariate summary dicts with zero subject IDs."""
    allowed_ctxs = (
        "baseline_comparability",
        "payload.baseline_comparability",
        "benchmark_result.baseline_comparability",
        "payload.benchmark_result.baseline_comparability",
        "render_executive_dossier.benchmark_result.baseline_comparability",
    )
    if cur_ctx not in allowed_ctxs:
        return False
    if not isinstance(val, list) or len(val) > 256:
        return False
    for item in val:
        if not isinstance(item, dict) or "covariate" not in item:
            return False
        if not isinstance(item.get("covariate"), str):
            return False
        for k, v in item.items():
            if not isinstance(k, str):
                return False
            kl = k.strip().lower()
            if kl in _ROW_SUBJECT_ID_KEYS or kl in _EXTRA_PROHIBITED_ROW_KEYS:
                return False
            if k not in _ALLOWED_BASELINE_COMPARABILITY_ROW_KEYS:
                return False
            if v is not None and not isinstance(v, _SCALAR_DISPLAY_TYPES):
                return False
    return True


def assert_no_dossier_row_level_data(obj: Any, *, context: str = "payload") -> None:
    """Exhaustively reject any nested payload carrying row-level patient records; fail closed on excessive complexity."""
    visited_nodes = 0
    visited_bytes = 0
    root_ancestors: frozenset[int] = frozenset()
    stack: list[tuple[Any, str, str, int, frozenset[int]]] = [(obj, context, "", 0, root_ancestors)]

    while stack:
        cur, cur_ctx, parent_key, depth, ancestors = stack.pop()
        if depth > MAX_DOSSIER_SCAN_DEPTH:
            raise ContractError(
                "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: '{cur_ctx}' exceeds maximum nesting depth ({MAX_DOSSIER_SCAN_DEPTH}).",
            )
        visited_nodes += 1
        if visited_nodes > MAX_DOSSIER_SCAN_NODES:
            raise ContractError(
                "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum node count ({MAX_DOSSIER_SCAN_NODES}).",
            )

        if isinstance(cur, (str, bytes, bytearray)):
            raw_len = len(cur.encode("utf-8", errors="replace")) if isinstance(cur, str) else len(cur)
            visited_bytes += raw_len
            if visited_bytes > MAX_DOSSIER_SCAN_BYTES:
                raise ContractError(
                    "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                    f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum scan payload size ({MAX_DOSSIER_SCAN_BYTES} bytes).",
                )
            if isinstance(cur, str):
                from .tipping_point import _assert_no_subject_id_token

                _assert_no_subject_id_token(cur, field_name=cur_ctx)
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
            for key, val in items:
                key_s = str(key).strip()
                key_l = key_s.lower()
                visited_bytes += len(key_s.encode("utf-8", errors="replace"))
                if visited_bytes > MAX_DOSSIER_SCAN_BYTES:
                    raise ContractError(
                        "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED",
                        f"PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum scan payload size.",
                    )
                if key_l in _EXTRA_PROHIBITED_ROW_KEYS:
                    if (
                        key_l == "rows"
                        and parent_key == "baseline_comparability"
                        and _is_valid_aggregate_baseline_comparability_rows(val, cur_ctx=cur_ctx)
                    ):
                        continue
                    raise ContractError(
                        "ROW_LEVEL_DATA_PROHIBITED",
                        f"ROW_LEVEL_DATA_PROHIBITED: row-level patient record field '{key_s}' in {cur_ctx} is strictly prohibited in clinician executive dossier rendering.",
                    )
                from .tipping_point import _assert_no_subject_id_token

                _assert_no_subject_id_token(key_s, field_name=f"{cur_ctx}.{key_s}")
            for key, val in reversed(items):
                key_s = str(key).strip()
                stack.append((val, f"{cur_ctx}.{key_s}", key_s.lower(), depth + 1, next_ancestors))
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
                stack.append((seq[idx], f"{cur_ctx}[{idx}]", parent_key, depth + 1, next_ancestors))


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    if isinstance(val, (dict, list, tuple, set, frozenset)):
        raise ContractError(
            "INVALID_DOSSIER_FIELD_TYPE",
            f"INVALID_DOSSIER_FIELD_TYPE: numeric display slot received non-scalar container {type(val).__name__}.",
        )
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _fmt_f(val: Any, digits: int = 4, *, signed: bool = False) -> str:
    num = _finite_float(val)
    if num is None:
        return "—"
    fmt = f"{num:+.{digits}f}" if signed else f"{num:.{digits}f}"
    return fmt


def _fmt_exact_or_dash(val: Any) -> str:
    num = _finite_float(val)
    if num is None:
        return "—"
    return repr(num) if isinstance(val, float) else str(val)


def _fmt_ci(lo: Any, hi: Any, digits: int = 4, *, signed: bool = False) -> str:
    lo_f = _finite_float(lo)
    hi_f = _finite_float(hi)
    if lo_f is None or hi_f is None:
        return "—"
    if signed:
        return f"[{lo_f:+.{digits}f}, {hi_f:+.{digits}f}]"
    return f"[{lo_f:.{digits}f}, {hi_f:.{digits}f}]"


def _fmt_ci_pair(pair: Any, digits: int = 4, *, signed: bool = False) -> str:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return "—"
    return _fmt_ci(pair[0], pair[1], digits=digits, signed=signed)


def _detect_gate_passed(
    *,
    gate_status: str | None,
    diagnostics: dict | None,
    estimates: dict | None,
) -> tuple[bool, str, list[dict[str, str]]]:
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    raw_failures = diag.get("gate_failures")
    if raw_failures is not None and not isinstance(raw_failures, list):
        raise ContractError(
            "INVALID_DOSSIER_FIELD_TYPE",
            "INVALID_DOSSIER_FIELD_TYPE: diagnostics.gate_failures must be a list of failure dicts.",
        )
    failures: list[dict[str, str]] = []
    for item in raw_failures or []:
        if not isinstance(item, dict):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                "INVALID_DOSSIER_FIELD_TYPE: diagnostics.gate_failures[] must be a dict.",
            )
        failures.append(
            {
                "code": _pick_scalar_text((item.get("code"), "diagnostics.gate_failures[].code"), fallback="DIAGNOSTIC_GATE_BLOCKED"),
                "detail": _pick_scalar_text((item.get("detail"), "diagnostics.gate_failures[].detail"), fallback="统计可行性或协变量均衡门禁未达标"),
            }
        )
    explicit_status = _pick_scalar_text(
        (gate_status, "gate_status"),
        (diag.get("gate_status"), "diagnostics.gate_status"),
        fallback="",
    ).lower()
    if explicit_status in ("blocked", "gate_blocked", "failed") or failures:
        if not failures:
            failures.append(
                {
                    "code": "DIAGNOSTIC_GATE_BLOCKED",
                    "detail": "上游统计可行性/正值性/ESS/协变量均衡门禁未通过，已依法阻断第三阶效应点估计。",
                }
            )
        return False, "blocked", failures
    if explicit_status == "passed" and isinstance(estimates, dict) and bool(estimates):
        return True, "passed", []
    if isinstance(estimates, dict) and bool(estimates) and explicit_status != "blocked":
        return True, "passed", []
    if not failures:
        failures.append(
            {
                "code": "UPSTREAM_GATE_NOT_PASSED",
                "detail": "未检出通过门禁的估计结果文件（estimates 缺失或门禁阻断），已按失败关闭规则隐藏第三阶效应估计。",
            }
        )
    return False, "blocked", failures


def _fmt_small_cell(val: Any) -> str:
    if val is None or val == "":
        return "—"
    if val == "suppressed_complementary":
        return "互补遮蔽"
    if isinstance(val, (int, float)) and not isinstance(val, bool) and val < 5:
        return "<5"
    return str(val)


def _extract_nco_window_alerts(benchmark_result: dict) -> list[dict]:
    alerts = benchmark_result.get("negative_control_window_alerts")
    if isinstance(alerts, list) and alerts:
        return [item for item in alerts if isinstance(item, dict)]
    windows = benchmark_result.get("negative_control_windows")
    if not isinstance(windows, list):
        return []
    extracted: list[dict] = []
    for entry in windows:
        if not isinstance(entry, dict):
            continue
        diag = entry.get("diagnostic")
        win = entry.get("window")
        if isinstance(diag, dict) and diag.get("residual_confounding_alert") is True:
            extracted.append(
                {
                    "label": win.get("label") if isinstance(win, dict) else None,
                    "start_day": win.get("start_day") if isinstance(win, dict) else None,
                    "end_day": win.get("end_day") if isinstance(win, dict) else None,
                    "estimate": diag.get("estimate"),
                    "p_nco": diag.get("p_nco"),
                    "alert_code": diag.get("alert_code") or diag.get("gate_code"),
                }
            )
    return extracted


def _is_full_period_nco_red(benchmark_result: dict | None) -> bool:
    if not isinstance(benchmark_result, dict):
        return False
    nco = benchmark_result.get("negative_control_full_period")
    if not isinstance(nco, dict):
        nco = benchmark_result.get("negative_control")
    if not isinstance(nco, dict):
        nco = {}
    return bool(
        nco.get("residual_confounding_alert") is True
        or nco.get("bias_detected") is True
        or nco.get("alert_code") == "NEGATIVE_CONTROL_BIAS_DETECTED"
        or nco.get("gate_code") == "NEGATIVE_CONTROL_BIAS_DETECTED"
        or benchmark_result.get("gate_code") == "NEGATIVE_CONTROL_BIAS_DETECTED"
        or benchmark_result.get("error_code") == "NEGATIVE_CONTROL_BIAS_DETECTED"
    )


def _sanitize_dossier_benchmark_result(benchmark_result: dict | None) -> dict | None:
    if not isinstance(benchmark_result, dict):
        return benchmark_result
    from emulatrx_preview.nco_time import sanitize_nco_report_small_cells

    return sanitize_nco_report_small_cells(benchmark_result)


def _detect_nco_alert(benchmark_result: dict | None) -> tuple[bool, str]:
    if not isinstance(benchmark_result, dict):
        return False, ""
    benchmark_result = _sanitize_dossier_benchmark_result(benchmark_result) or benchmark_result
    nco_raw = benchmark_result.get("negative_control")
    if nco_raw is not None and not isinstance(nco_raw, dict):
        raise ContractError(
            "INVALID_DOSSIER_FIELD_TYPE",
            "INVALID_DOSSIER_FIELD_TYPE: benchmark_result.negative_control must be a dict or null.",
        )
    nco = nco_raw or {}
    codes = " ".join(
        _require_scalar_text(val, fname, default="")
        for val, fname in (
            (benchmark_result.get("gate_code"), "benchmark_result.gate_code"),
            (benchmark_result.get("error_code"), "benchmark_result.error_code"),
            (benchmark_result.get("status"), "benchmark_result.status"),
            (benchmark_result.get("overall_validity_flag"), "benchmark_result.overall_validity_flag"),
            (nco.get("gate_code"), "benchmark_result.negative_control.gate_code"),
            (nco.get("alert_code"), "benchmark_result.negative_control.alert_code"),
            (nco.get("status"), "benchmark_result.negative_control.status"),
        )
    )
    full_period_red = bool(
        nco.get("residual_confounding_alert") is True
        or nco.get("bias_detected") is True
        or "NEGATIVE_CONTROL_BIAS_DETECTED" in codes
    )
    window_alerts = _extract_nco_window_alerts(benchmark_result)
    window_red = bool(benchmark_result.get("window_level_residual_confounding_alert") is True or window_alerts)
    is_alert = bool(full_period_red or window_red)
    if not is_alert:
        return False, ""
    if full_period_red:
        msg = _pick_scalar_text(
            (nco.get("message_zh"), "benchmark_result.negative_control.message_zh"),
            (benchmark_result.get("message_zh"), "benchmark_result.message_zh"),
            fallback="预设阴性对照结局在倾向加权后仍检出具有统计学意义的非零偏移（NEGATIVE_CONTROL_BIAS_DETECTED），提示存在显著未测残余混杂风险，主要因果效应估计与目标 RCT 公开结果正向汇总结论均不可采信。",
        )
        return True, msg
    if window_red:
        parts = []
        for item in window_alerts:
            lbl = _require_scalar_text(item.get("label"), "negative_control_window_alerts[].label", default="window")
            sd = item.get("start_day")
            ed = item.get("end_day")
            span = f" [{sd}, {ed}] 日" if sd is not None and ed is not None else ""
            if item.get("risk_metrics_suppressed") or (item.get("p_nco") is None and item.get("estimate") is None):
                parts.append(f"{lbl}{span}（风险与效应数值因小单元格互补遮蔽已隐去）")
            else:
                p_txt = _fmt_f(item.get("p_nco"), 4)
                est_txt = _fmt_f(item.get("estimate"), 3)
                parts.append(f"{lbl}{span}（估计值 = {est_txt}，p = {p_txt}）")
        detail = "；".join(parts) if parts else "预设子时间窗检出显著偏移"
        return True, (
            f"全周期阴性对照未报警，但预设风险时间窗检出显著残余未测混杂或监测时序偏移（NEGATIVE_CONTROL_BIAS_DETECTED）："
            f"{detail}。正向一致性结论已强制撤销并置灰。"
        )
    return True, (
        "本运行存在已保留的残余未测混杂红灯告警（NEGATIVE_CONTROL_BIAS_DETECTED），"
        "正向一致性结论已按失败关闭原则强制撤销并置灰。"
    )


def _detect_nce_era_alert(benchmark_result: dict | None) -> tuple[bool, str]:
    """Keep the pre-baseline NCE diagnostic separate from NCO evidence."""
    if not isinstance(benchmark_result, dict):
        return False, ""
    receipt = benchmark_result.get("nce_era_guard")
    if not isinstance(receipt, dict) or receipt.get("alert") is not True:
        return False, ""
    return True, "独立 NCE/年代/访视频次诊断检出偏倚风险；正向一致性徽章已置灰，该诊断不自动扣减或校正治疗效应。"


def _render_love_plot_svg(
    balance_rows: list[dict[str, Any]],
    *,
    smd_threshold: float,
    title_zh: str,
) -> str:
    if not balance_rows:
        return (
            '<div class="empty-chart">未采集到协变量标准化均数差（|SMD|）明细行（风险集为空或未声明协变量）。</div>'
        )

    all_parsed: list[tuple[str, float | None, float | None]] = []
    max_val = max(0.25, smd_threshold * 1.6)
    for row in balance_rows:
        if not isinstance(row, dict):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                f"INVALID_DOSSIER_FIELD_TYPE: balance_rows[] must be a dict, got {type(row).__name__}.",
            )
        cov = _pick_scalar_text((row.get("covariate"), "balance_rows[].covariate"), fallback="—")
        u_val = _finite_float(row.get("abs_smd_unweighted"))
        w_val = _finite_float(row.get("abs_smd_weighted"))
        all_parsed.append((cov, abs(u_val) if u_val is not None else None, abs(w_val) if w_val is not None else None))

    parsed = all_parsed[:40]
    for _cov, u_abs, w_abs in parsed:
        if u_abs is not None:
            max_val = max(max_val, u_abs)
        if w_abs is not None:
            max_val = max(max_val, w_abs)

    axis_max = min(max(round(max_val * 1.12, 2), 0.25), 3.0)
    width = 560
    left_pad = 168
    right_pad = 36
    top_pad = 36
    bottom_pad = 34
    row_h = 26
    plot_w = width - left_pad - right_pad
    height = top_pad + len(parsed) * row_h + bottom_pad

    def x_pos(val: float) -> float:
        clamped = min(max(val, 0.0), axis_max)
        return round(left_pad + (clamped / axis_max) * plot_w, 2)

    x_zero = x_pos(0.0)
    x_thr = x_pos(smd_threshold)

    elems: list[str] = [
        f'<svg class="inline-svg love-plot-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title_zh)}">',
        f"<title>{_esc(title_zh)}</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
        f'<text x="{left_pad}" y="20" font-size="11.5" font-weight="700" fill="#0f172a">{_esc(title_zh)}</text>',
        f'<line x1="{x_zero}" y1="{top_pad - 6}" x2="{x_zero}" y2="{height - bottom_pad}" stroke="#94a3b8" stroke-width="1"/>',
        f'<line x1="{x_thr}" y1="{top_pad - 6}" x2="{x_thr}" y2="{height - bottom_pad}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="4,3"/>',
        f'<text x="{x_thr + 4}" y="{top_pad - 8}" font-size="10" font-weight="700" fill="#b91c1c">门禁阈值 {_esc(_fmt_num(smd_threshold))}</text>',
    ]

    for tick_frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        t_val = axis_max * tick_frac
        tx = x_pos(t_val)
        elems.append(
            f'<line x1="{tx}" y1="{height - bottom_pad}" x2="{tx}" y2="{height - bottom_pad + 4}" stroke="#64748b" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{tx}" y="{height - bottom_pad + 16}" text-anchor="middle" font-size="9.5" fill="#475569">{t_val:.2f}</text>'
        )
    elems.append(
        f'<text x="{left_pad + plot_w / 2:.1f}" y="{height - 4}" text-anchor="middle" font-size="10" fill="#334155">绝对标准化均数差 |SMD|（圆点：橙=加权前，绿=加权后）</text>'
    )

    for idx, (cov, u_val, w_val) in enumerate(parsed):
        cy = top_pad + idx * row_h + 12
        label_disp = cov if len(cov) <= 22 else (cov[:20] + "…")
        elems.append(
            f'<line x1="{left_pad}" y1="{cy}" x2="{width - right_pad}" y2="{cy}" stroke="#f1f5f9" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{left_pad - 8}" y="{cy + 4}" text-anchor="end" font-size="10.5" fill="#1e293b"><title>{_esc(cov)}</title>{_esc(label_disp)}</text>'
        )
        if u_val is not None and w_val is not None:
            elems.append(
                f'<line x1="{x_pos(u_val)}" y1="{cy}" x2="{x_pos(w_val)}" y2="{cy}" stroke="#94a3b8" stroke-width="1.5"/>'
            )
        if u_val is not None:
            elems.append(
                f'<circle cx="{x_pos(u_val)}" cy="{cy}" r="4.2" fill="#f59e0b" stroke="#b45309" stroke-width="0.8"><title>{_esc(cov)} 加权前 |SMD|={u_val:.4f}</title></circle>'
            )
        if w_val is not None:
            w_fill = _safe_svg_color("#dc2626" if w_val > smd_threshold + 1e-9 else "#0f766e")
            w_stroke = _safe_svg_color("#991b1b" if w_val > smd_threshold + 1e-9 else "#115e59")
            elems.append(
                f'<circle cx="{x_pos(w_val)}" cy="{cy}" r="4.5" fill="{w_fill}" stroke="{w_stroke}" stroke-width="0.9"><title>{_esc(cov)} 加权后 |SMD|={w_val:.4f}</title></circle>'
            )

    elems.append("</svg>")
    return "\n".join(elems)


def _step_path_d(points: list[tuple[float, float]], x_fn, y_fn) -> str:
    if not points:
        return ""
    sorted_pts = sorted(points, key=lambda item: item[0])
    cmds = [f"M {x_fn(sorted_pts[0][0]):.2f} {y_fn(sorted_pts[0][1]):.2f}"]
    prev_y = sorted_pts[0][1]
    for t_val, y_val in sorted_pts[1:]:
        xt = x_fn(t_val)
        cmds.append(f"H {xt:.2f}")
        cmds.append(f"V {y_fn(y_val):.2f}")
        prev_y = y_val
    del prev_y
    return " ".join(cmds)


def _render_cif_curves_svg(
    curve_series: list[dict[str, Any]],
    *,
    title_zh: str,
) -> str:
    if not curve_series:
        return '<div class="empty-chart">未找到可绘制的加权累计发生率（CIF）曲线数据表。</div>'

    max_t = 1.0
    max_y = 0.05
    min_t = 0.0
    all_t: list[float] = []
    prepared: list[tuple[str, str, list[tuple[float, float]]]] = []
    palette = ("#0f766e", "#b45309", "#1d4ed8", "#7e22ce")

    for idx, series in enumerate(curve_series):
        if not isinstance(series, dict):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                f"INVALID_DOSSIER_FIELD_TYPE: curve_series[] must be a dict, got {type(series).__name__}.",
            )
        label = _pick_scalar_text(
            (series.get("label"), "curve_series[].label"),
            (series.get("arm_id"), "curve_series[].arm_id"),
            fallback=f"Arm {idx}",
        )
        color = _safe_svg_color(series.get("color"), fallback=palette[idx % len(palette)])
        pts_raw = series.get("points")
        if pts_raw is not None and not isinstance(pts_raw, (list, tuple)):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                f"INVALID_DOSSIER_FIELD_TYPE: curve_series[].points must be a list, got {type(pts_raw).__name__}.",
            )
        pts: list[tuple[float, float]] = []
        for pt in pts_raw or []:
            if not isinstance(pt, dict):
                raise ContractError(
                    "INVALID_DOSSIER_FIELD_TYPE",
                    f"INVALID_DOSSIER_FIELD_TYPE: curve_series[].points[] must be a dict, got {type(pt).__name__}.",
                )
            t_v = _finite_float(pt.get("t"))
            y_v = _finite_float(pt.get("cif1"))
            if t_v is not None and y_v is not None:
                pts.append((t_v, max(0.0, min(1.0, y_v))))
                if idx < 4:
                    all_t.append(t_v)
                    max_y = max(max_y, y_v)
        if pts and idx < 4:
            prepared.append((label, color, pts))

    if not prepared:
        return '<div class="empty-chart">加权累计发生率（CIF）曲线点集为空。</div>'

    min_t = min(0.0, min(all_t))
    max_t = max(max(all_t), min_t + 1.0)
    y_top = min(1.0, max(round(max_y * 1.22, 2), 0.10))

    width = 640
    height = 290
    left_pad = 58
    right_pad = 24
    top_pad = 36
    bottom_pad = 44
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad

    def x_fn(t_val: float) -> float:
        return left_pad + ((t_val - min_t) / (max_t - min_t)) * plot_w

    def y_fn(c_val: float) -> float:
        clamped = min(max(c_val, 0.0), y_top)
        return top_pad + plot_h - (clamped / y_top) * plot_h

    elems: list[str] = [
        f'<svg class="inline-svg cif-curve-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title_zh)}">',
        f"<title>{_esc(title_zh)}</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
        f'<text x="{left_pad}" y="21" font-size="12" font-weight="700" fill="#0f172a">{_esc(title_zh)}</text>',
    ]

    for y_frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = y_top * y_frac
        yp = y_fn(yv)
        elems.append(
            f'<line x1="{left_pad}" y1="{yp:.2f}" x2="{width - right_pad}" y2="{yp:.2f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{left_pad - 7}" y="{yp + 3.5:.2f}" text-anchor="end" font-size="9.5" fill="#475569">{yv * 100:.1f}%</text>'
        )

    for x_frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tv = min_t + (max_t - min_t) * x_frac
        xp = x_fn(tv)
        elems.append(
            f'<line x1="{xp:.2f}" y1="{top_pad + plot_h}" x2="{xp:.2f}" y2="{top_pad + plot_h + 4}" stroke="#64748b" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{xp:.2f}" y="{top_pad + plot_h + 16}" text-anchor="middle" font-size="9.5" fill="#475569">{tv:.0f}d</text>'
        )

    elems.append(
        f'<line x1="{left_pad}" y1="{top_pad}" x2="{left_pad}" y2="{top_pad + plot_h}" stroke="#475569" stroke-width="1.2"/>'
    )
    elems.append(
        f'<line x1="{left_pad}" y1="{top_pad + plot_h}" x2="{width - right_pad}" y2="{top_pad + plot_h}" stroke="#475569" stroke-width="1.2"/>'
    )
    elems.append(
        f'<text x="{left_pad + plot_w / 2:.1f}" y="{height - 7}" text-anchor="middle" font-size="10.5" fill="#334155">随访时间（天，Day）</text>'
    )

    for idx, (label, color, pts) in enumerate(prepared):
        dash = ' stroke-dasharray="6,3"' if idx == 0 else ""
        path_d = _step_path_d(pts, x_fn, y_fn)
        elems.append(
            f'<path d="{path_d}" fill="none" stroke="{_esc(color)}" stroke-width="2.3"{dash}><title>{_esc(label)}</title></path>'
        )
        lx = left_pad + idx * 240
        ly = 31
        if lx < width - 80:
            elems.append(
                f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 18}" y2="{ly - 3}" stroke="{_esc(color)}" stroke-width="2.4"{dash}/>'
            )
            short_lbl = label if len(label) <= 28 else (label[:26] + "…")
            elems.append(
                f'<text x="{lx + 23}" y="{ly}" font-size="10" font-weight="600" fill="#1e293b"><title>{_esc(label)}</title>{_esc(short_lbl)}</text>'
            )

    elems.append("</svg>")
    return "\n".join(elems)


def _render_attrition_html(
    *,
    schema: str,
    attrition_rows: list[dict[str, Any]],
    ccw_attrition: dict[str, Any] | None,
    diagnostics: dict[str, Any] | None,
) -> str:
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    if schema == "tte-ccw-v1":
        att = ccw_attrition if isinstance(ccw_attrition, dict) else {}
        s1 = att.get("strategy_1_initiate_within_grace") if isinstance(att.get("strategy_1_initiate_within_grace"), dict) else {}
        s0 = att.get("strategy_0_never_initiate") if isinstance(att.get("strategy_0_never_initiate"), dict) else {}
        pg = diag.get("post_grace_entry_summary") if isinstance(diag.get("post_grace_entry_summary"), dict) else {}
        w_sum = diag.get("stabilized_weight_summary") if isinstance(diag.get("stabilized_weight_summary"), dict) else {}
        return f"""
        <div class="subcard">
          <h3>1.3 双侧克隆与人工删失瀑布漏斗（Clone–Censor Funnel）</h3>
          <table>
            <thead>
              <tr><th>克隆漏斗节点</th><th>策略 1（宽限期内启动）</th><th>策略 0（始终未启动）</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>t0 = 0 原始受试者 → 双策略克隆</strong></td>
                <td><code>{_esc(s1.get("initial_clones", att.get("total_subjects", "—")))}</code></td>
                <td><code>{_esc(s0.get("initial_clones", att.get("total_subjects", "—")))}</code></td>
              </tr>
              <tr>
                <td><strong>宽限期 ≤ g 人工删失人数</strong></td>
                <td><code>0</code>（早期事件全保留：主要事件 <code>{_esc(s1.get("pre_or_at_grace_primary_events", "—"))}</code>）</td>
                <td><code>{_esc(s0.get("artificially_censored_within_grace", "—"))}</code>（给药当期期初删失）</td>
              </tr>
              <tr>
                <td><strong>宽限期末 t = g 逾期未启动删失</strong></td>
                <td><code>{_esc(s1.get("artificially_censored_at_grace_end", "—"))}</code></td>
                <td><code>0</code></td>
              </tr>
              <tr>
                <td><strong>进入 t = g+ 未删失风险集（Kish ESS）</strong></td>
                <td><code>{_esc(s1.get("uncensored_entering_post_grace", "—"))}</code>（ESS: <code>{_esc(_fmt_f(pg.get("strategy_1_ess"), 1))}</code> · 比值 <code>{_esc(_fmt_f(pg.get("strategy_1_ess_ratio"), 3))}</code>）</td>
                <td><code>{_esc(s0.get("uncensored_entering_post_grace", "—"))}</code>（ESS: <code>{_esc(_fmt_f(pg.get("strategy_0_ess"), 1))}</code> · 比值 <code>{_esc(_fmt_f(pg.get("strategy_0_ess_ratio"), 3))}</code>）</td>
              </tr>
            </tbody>
          </table>
          <p class="small-muted">最大稳定化 IPCW 权重（截尾前 / 截尾后）：<code>{_esc(_fmt_f(diag.get("pre_truncation_max_stabilized_weight", w_sum.get("pre_truncation_max_stabilized_weight")), 4))}</code> / <code>{_esc(_fmt_f(diag.get("post_truncation_max_stabilized_weight", w_sum.get("overall_max_weight")), 4))}</code></p>
        </div>
        """

    trs: list[str] = []
    for row in attrition_rows:
        if not isinstance(row, dict):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                f"INVALID_DOSSIER_FIELD_TYPE: attrition_rows[] must be a dict, got {type(row).__name__}.",
            )
        step_id = _pick_scalar_text(
            (row.get("step_id"), "attrition_rows[].step_id"),
            (row.get("stage"), "attrition_rows[].stage"),
            fallback="step",
        )
        desc = _pick_scalar_text(
            (row.get("description"), "attrition_rows[].description"),
            (row.get("reason"), "attrition_rows[].reason"),
            fallback=step_id,
        )
        rem = _pick_scalar_text(
            (row.get("remaining_n"), "attrition_rows[].remaining_n"),
            (row.get("retained_n"), "attrition_rows[].retained_n"),
            fallback="—",
        )
        excl = _pick_scalar_text(
            (row.get("excluded_n"), "attrition_rows[].excluded_n"),
            (row.get("dropped_n"), "attrition_rows[].dropped_n"),
            fallback="0",
        )
        trs.append(
            f"<tr><td><code>{_esc(step_id)}</code><br><span class=\"small-muted\">{_esc(desc)}</span></td>"
            f"<td><code>{_esc(rem)}</code></td><td><code>{_esc(excl)}</code></td></tr>"
        )
    if not trs:
        init_n = diag.get("initial_n", "—")
        ret_n = diag.get("retained_n", "—")
        excl_n = diag.get("landmark_excluded_n", "—")
        trs.append(
            f"<tr><td><code>risk_set_summary</code></td><td><code>{_esc(ret_n)}</code>（初始 <code>{_esc(init_n)}</code>）</td><td><code>{_esc(excl_n)}</code></td></tr>"
        )

    ess_diag = diag.get("ess_diagnostics") if isinstance(diag.get("ess_diagnostics"), dict) else {}
    by_arm = ess_diag.get("by_arm") if isinstance(ess_diag.get("by_arm"), dict) else {}
    ess_parts: list[str] = []
    for aid, info in by_arm.items():
        if isinstance(info, dict):
            ess_parts.append(
                f"{_esc(aid)}: n=<code>{_esc(info.get('n', '—'))}</code>, ESS=<code>{_esc(_fmt_f(info.get('ess'), 1))}</code> ({_esc(_fmt_f(info.get('ess_ratio'), 3))})"
            )
    ess_note = " ｜ ".join(ess_parts) if ess_parts else f"最小观测 ESS 比：<code>{_esc(_fmt_f(ess_diag.get('min_ess_ratio_observed'), 4))}</code>"

    return f"""
    <div class="subcard">
      <h3>1.3 纳排筛选与风险集瀑布漏斗表</h3>
      <table>
        <thead>
          <tr><th>筛选步骤</th><th>保留人数</th><th>剔除人数</th></tr>
        </thead>
        <tbody>{"".join(trs)}</tbody>
      </table>
      <p class="small-muted">加权有效样本量（Kish ESS）：{ess_note}</p>
    </div>
    """


def _render_chapter2_html(
    *,
    schema: str,
    gate_passed: bool,
    gate_failures: list[dict[str, str]],
    protocol: dict[str, Any],
    estimates: dict[str, Any] | None,
    curve_series: list[dict[str, Any]],
    tipping_contour: dict[str, Any] | None = None,
) -> str:
    if not gate_passed or not isinstance(estimates, dict):
        fail_lis = "".join(
            f"<li><code>{_esc(f['code'])}</code>：{_esc(f['detail'])}</li>" for f in gate_failures
        )
        return f"""
        <div class="blocked-panel" role="alert">
          <strong>🛑 第三阶效应点估计与加权生存曲线已按失败关闭（Fail-Closed, exit 3）规则完全省略</strong>
          <p>上游统计可行性或协变量均衡门禁未通过（<code>gate_status = &quot;blocked&quot;</code>）。为严防在正值性坍塌、有效样本量不足或残余协变量失衡条件下输出误导性因果效应数字，本报告不输出任何第三阶风险差（RD）、风险比（RR_CIF）、风险比（sHR / csHR）、E-value 及加权累计发生率（CIF）曲线。</p>
          <ul>{fail_lis}</ul>
        </div>
        """

    ladder = estimates.get("clinical_comparison_ladder") if isinstance(estimates.get("clinical_comparison_ladder"), dict) else {}
    beyond = estimates.get("what_tte_controlled_beyond_psm") if isinstance(estimates.get("what_tte_controlled_beyond_psm"), dict) else {}
    t1 = ladder.get("tier_1_unadjusted_crude") if isinstance(ladder.get("tier_1_unadjusted_crude"), dict) else {}
    t2 = ladder.get("tier_2_conventional_ps") if isinstance(ladder.get("tier_2_conventional_ps"), dict) else {}
    t3 = ladder.get("tier_3_target_trial_emulation") if isinstance(ladder.get("tier_3_target_trial_emulation"), dict) else {}
    psm = t2.get("psm_1to1") if isinstance(t2.get("psm_1to1"), dict) else {}
    iptw = t2.get("simple_iptw") if isinstance(t2.get("simple_iptw"), dict) else {}

    primary_h = ladder.get("primary_horizon_days")
    h_tag = f"（核心评估时点 {_fmt_num(primary_h)} 天）" if _finite_float(primary_h) is not None else ""

    t3_hr_val = t3.get("shr") if t3.get("shr") is not None else t3.get("cshr_1")
    t3_hr_ci = t3.get("shr_ci_95") if t3.get("shr") is not None else t3.get("cshr_1_ci_95")

    ladder_html = ""
    if t1 or t2 or t3:
        psm_discard_pct = _finite_float(psm.get("discarded_subjects_pct"))
        psm_status = _require_scalar_text(psm.get("status"), "psm_1to1.status", default="—") or "—"
        psm_pairs = _require_scalar_text(psm.get("matched_pairs"), "psm_1to1.matched_pairs", default="0") or "0"
        psm_note = (
            f"匹配 {psm_pairs} 对（折损 {psm_discard_pct * 100:.1f}%）"
            if psm_status == "matched" and psm_discard_pct is not None
            else f"状态：{psm_status}"
        )
        ladder_html = f"""
        <h3>2.1 三阶去偏效应递进对比梯队{_esc(h_tag)}</h3>
        <p class="lead-note">{_esc(beyond.get("headline_progression_zh") or "由原始未校正粗分析递进至常规倾向评分与完整目标试验模拟（TTE）。")}</p>
        <table>
          <thead>
            <tr>
              <th>分析阶梯与方法</th>
              <th>干预臂累计风险</th>
              <th>对照臂累计风险</th>
              <th>绝对风险差 RD</th>
              <th>相对效应（HR / sHR / RR_CIF）</th>
              <th>样本保留与均衡诊断</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>① 第一阶：原始直接粗分析</strong><br><span class="small-muted">未校正 1-KM / 原始 CIF</span></td>
              <td>CIF: <code>{_esc(_fmt_f(t1.get("unadjusted_cif_treated")))}</code><br><span class="small-muted">1-KM: <code>{_esc(_fmt_f(t1.get("unadjusted_km_risk_treated")))}</code></span></td>
              <td>CIF: <code>{_esc(_fmt_f(t1.get("unadjusted_cif_comparator")))}</code><br><span class="small-muted">1-KM: <code>{_esc(_fmt_f(t1.get("unadjusted_km_risk_comparator")))}</code></span></td>
              <td>CIF RD: <code>{_esc(_fmt_f(t1.get("crude_rd_cif"), signed=True))}</code><br><span class="small-muted">1-KM RD: <code>{_esc(_fmt_f(t1.get("crude_rd_km"), signed=True))}</code></span></td>
              <td>粗 HR: <code>{_esc(_fmt_f(t1.get("crude_hr")))}</code> {_esc(_fmt_ci_pair(t1.get("crude_hr_ci_95")))}<br><span class="small-muted">粗 RR_CIF: <code>{_esc(_fmt_f(t1.get("crude_rr_cif")))}</code></span></td>
              <td>n = <code>{_esc(t1.get("analytic_n_treated", "—"))}</code> vs <code>{_esc(t1.get("analytic_n_comparator", "—"))}</code><br>max |SMD| = <code>{_esc(_fmt_f(t1.get("max_unadjusted_abs_smd")))}</code></td>
            </tr>
            <tr>
              <td><strong>② 第二阶 A：常规 1:1 卡尺 PSM</strong><br><span class="small-muted">传统倾向评分匹配</span></td>
              <td>CIF: <code>{_esc(_fmt_f(psm.get("psm_cif_treated")))}</code><br><span class="small-muted">1-KM: <code>{_esc(_fmt_f(psm.get("psm_km_risk_treated")))}</code></span></td>
              <td>CIF: <code>{_esc(_fmt_f(psm.get("psm_cif_comparator")))}</code><br><span class="small-muted">1-KM: <code>{_esc(_fmt_f(psm.get("psm_km_risk_comparator")))}</code></span></td>
              <td><code>{_esc(_fmt_f(psm.get("psm_rd"), signed=True))}</code></td>
              <td>HR: <code>{_esc(_fmt_f(psm.get("psm_hr")))}</code> {_esc(_fmt_ci_pair(psm.get("psm_hr_ci_95")))}</td>
              <td>{_esc(psm_note)}<br>max |SMD| = <code>{_esc(_fmt_f(psm.get("post_psm_max_abs_smd")))}</code></td>
            </tr>
            <tr>
              <td><strong>② 第二阶 B：常规简单基线 IPTW</strong><br><span class="small-muted">稳定化逆概率加权</span></td>
              <td>CIF: <code>{_esc(_fmt_f(iptw.get("iptw_cif_treated")))}</code></td>
              <td>CIF: <code>{_esc(_fmt_f(iptw.get("iptw_cif_comparator")))}</code></td>
              <td><code>{_esc(_fmt_f(iptw.get("iptw_rd"), signed=True))}</code></td>
              <td>HR: <code>{_esc(_fmt_f(iptw.get("iptw_hr")))}</code> {_esc(_fmt_ci_pair(iptw.get("iptw_hr_ci_95")))}</td>
              <td>ESS = <code>{_esc(_fmt_f(iptw.get("iptw_ess"), 1))}</code><br>max |SMD| = <code>{_esc(_fmt_f(iptw.get("post_iptw_max_abs_smd")))}</code></td>
            </tr>
            <tr class="tier3-highlight">
              <td><strong>③ 第三阶：完整目标试验模拟（TTE）</strong><br><span class="small-muted">方案时间零点 + 门禁通过 ({_esc(t3.get("weighting_scheme", "overlap"))})</span></td>
              <td>CIF_1: <code>{_esc(_fmt_f(t3.get("tte_cif_treated")))}</code></td>
              <td>CIF_1: <code>{_esc(_fmt_f(t3.get("tte_cif_comparator")))}</code></td>
              <td><strong><code>{_esc(_fmt_f(t3.get("tte_rd"), signed=True))}</code></strong><br><span class="small-muted">95% CI {_esc(_fmt_ci_pair(t3.get("tte_rd_ci_95"), signed=True))}</span></td>
              <td>RR_CIF: <code>{_esc(_fmt_f(t3.get("tte_rr_cif")))}</code> {_esc(_fmt_ci_pair(t3.get("tte_rr_ci_95")))}<br>sHR/csHR: <code>{_esc(_fmt_f(t3_hr_val))}</code> {_esc(_fmt_ci_pair(t3_hr_ci))}<br>E-value: <code>{_esc(_fmt_f(t3.get("evalue_point"), 2))}</code> (CI界: <code>{_esc(_fmt_f(t3.get("evalue_ci_bound"), 2))}</code>)</td>
              <td>保留 N = <code>{_esc(t3.get("tte_retained_n", "—"))}</code> · ESS = <code>{_esc(_fmt_f(t3.get("tte_ess"), 1))}</code><br>max |SMD| = <code>{_esc(_fmt_f(t3.get("post_tte_max_abs_smd")))}</code></td>
            </tr>
          </tbody>
        </table>
        """

    attr_items = beyond.get("extra_tte_controls") if isinstance(beyond.get("extra_tte_controls"), list) else []
    attr_lis: list[str] = []
    for item in attr_items:
        if not isinstance(item, dict):
            continue
        badge_txt = "已触发控制" if item.get("active") else "本方案未额外触发"
        cls_flag = "pill-active" if item.get("active") else "pill-muted"
        attr_lis.append(
            f"<li><span class=\"{cls_flag}\">{_esc(badge_txt)}</span> <strong>{_esc(item.get('label_zh'))}</strong>：{_esc(item.get('clinical_explanation_zh'))}</li>"
        )
    attribution_html = ""
    if attr_lis or beyond.get("clinician_takeaway_zh"):
        attribution_html = (
            '<div class="attribution-card"><h4>临床白话归因：完整 TTE 相比常规 1:1 PSM 额外消除了什么偏倚（<code>what_tte_controlled_beyond_psm</code>）</h4>'
            f"<ul>{''.join(attr_lis)}</ul>"
            f"<p class=\"takeaway\">{_esc(beyond.get('clinician_takeaway_zh') or '')}</p></div>"
        )

    # Full horizon table (100% field-faithful to estimates.json / ccw_estimates.json)
    horizon_html = ""
    if schema == "tte-ccw-v1":
        h_rows = estimates.get("horizon_estimates") if isinstance(estimates.get("horizon_estimates"), list) else []
        naive_map = ((estimates.get("naive_immortal_time_comparison") or {}).get("horizons") or {}) if isinstance(estimates.get("naive_immortal_time_comparison"), dict) else {}
        trs = []
        for row in h_rows:
            if not isinstance(row, dict):
                continue
            h_day = row.get("horizon_day")
            h_day_scalar = _require_scalar_text(h_day, "horizon_estimates[].horizon_day", default="0")
            h_key = f"{float(h_day):g}" if _finite_float(h_day) is not None else h_day_scalar
            s1_b = row.get("strategy_1_initiate_within_grace") or {}
            s0_b = row.get("strategy_0_never_initiate") or {}
            ev_b = row.get("evalue_rr_cif_event1") if isinstance(row.get("evalue_rr_cif_event1"), dict) else {}
            n_row = naive_map.get(h_key) if isinstance(naive_map.get(h_key), dict) else {}
            trs.append(
                "<tr>"
                f"<td><strong>{_esc(_fmt_num(h_day))} 天</strong></td>"
                f"<td><code>{_esc(_fmt_f(s1_b.get('CIF_1')))}</code> {_esc(_fmt_ci(s1_b.get('CIF_1_ci_lower'), s1_b.get('CIF_1_ci_upper')))}</td>"
                f"<td><code>{_esc(_fmt_f(s0_b.get('CIF_1')))}</code> {_esc(_fmt_ci(s0_b.get('CIF_1_ci_lower'), s0_b.get('CIF_1_ci_upper')))}</td>"
                f"<td><strong><code>{_esc(_fmt_f(row.get('ccw_rd_event1'), signed=True))}</code></strong> {_esc(_fmt_ci(row.get('ccw_rd_event1_ci_lower'), row.get('ccw_rd_event1_ci_upper'), signed=True))}"
                f"<br><span class=\"small-muted\">精确值: <code>{_esc(_fmt_exact_or_dash(row.get('ccw_rd_event1')))}</code></span></td>"
                f"<td><code>{_esc(_fmt_f(row.get('ccw_rr_cif_event1')))}</code> {_esc(_fmt_ci(row.get('ccw_rr_cif_event1_ci_lower'), row.get('ccw_rr_cif_event1_ci_upper')))}"
                f"<br><span class=\"small-muted\">精确值: <code>{_esc(_fmt_exact_or_dash(row.get('ccw_rr_cif_event1')))}</code></span></td>"
                f"<td>朴素 RD: <code>{_esc(_fmt_f(n_row.get('naive_rd'), signed=True))}</code><br>偏倚膨胀: <code>{_esc(_fmt_f(n_row.get('immortal_time_bias_rd_inflation'), signed=True))}</code></td>"
                f"<td><code>{_esc(_fmt_f(ev_b.get('point_estimate'), 2))}</code>（CI界: <code>{_esc(_fmt_f(ev_b.get('ci_limit_closer_to_null'), 2))}</code>）</td>"
                "</tr>"
            )
        if trs:
            horizon_html = (
                "<h3>2.2 双侧宽限期 CCW 各预设时点完整竞争风险效应表（逐字段源自 <code>ccw_estimates.json</code>）</h3>"
                "<table><thead><tr><th>评估时点</th><th>策略 1 CIF_1 [95% CI]</th><th>策略 0 CIF_1 [95% CI]</th>"
                "<th>双侧 CCW RD [95% CI]</th><th>双侧 CCW RR_CIF [95% CI]</th><th>朴素事后分组不朽时间偏倚</th><th>RR_CIF E-value</th></tr></thead>"
                f"<tbody>{''.join(trs)}</tbody></table>"
            )
    else:
        co_rows = estimates.get("co_presented_comparison_table") if isinstance(estimates.get("co_presented_comparison_table"), list) else []
        arm_labels = {str(s["id"]): str(s["label"]) for s in protocol.get("treatment_strategies") or [] if isinstance(s, dict) and "id" in s}
        trs = []
        for row in co_rows:
            if not isinstance(row, dict):
                continue
            act_id = _require_scalar_text(row.get("active_arm_id"), "co_presented_comparison_table[].active_arm_id", default="")
            ref_id = _require_scalar_text(row.get("reference_arm_id"), "co_presented_comparison_table[].reference_arm_id", default="")
            contrast_lbl = f"{arm_labels.get(act_id, act_id)} vs {arm_labels.get(ref_id, ref_id)}"
            trs.append(
                "<tr>"
                f"<td><strong>{_esc(_fmt_num(row.get('horizon_day', 0)))} 天</strong><br><span class=\"small-muted\">{_esc(contrast_lbl)}</span></td>"
                f"<td>干预: <code>{_esc(_fmt_f(row.get('cif_primary_active')))}</code><br>对照: <code>{_esc(_fmt_f(row.get('cif_primary_ref')))}</code></td>"
                f"<td><strong><code>{_esc(_fmt_f(row.get('rd_primary'), signed=True))}</code></strong> {_esc(_fmt_ci(row.get('rd_primary_ci_lower'), row.get('rd_primary_ci_upper'), signed=True))}"
                f"<br><span class=\"small-muted\">精确值: <code>{_esc(_fmt_exact_or_dash(row.get('rd_primary')))}</code> {_esc(_fmt_ci(row.get('rd_primary_ci_lower'), row.get('rd_primary_ci_upper'), digits=6, signed=True))}</span></td>"
                f"<td><code>{_esc(_fmt_f(row.get('rr_cif_primary')))}</code> {_esc(_fmt_ci(row.get('rr_cif_primary_ci_lower'), row.get('rr_cif_primary_ci_upper')))}"
                f"<br><span class=\"small-muted\">精确值: <code>{_esc(_fmt_exact_or_dash(row.get('rr_cif_primary')))}</code></span></td>"
                f"<td>sHR: <code>{_esc(_fmt_f(row.get('shr_primary')))}</code> {_esc(_fmt_ci(row.get('shr_primary_ci_lower'), row.get('shr_primary_ci_upper')))}<br>"
                f"csHR_1: <code>{_esc(_fmt_f(row.get('cshr_primary')))}</code> {_esc(_fmt_ci(row.get('cshr_primary_ci_lower'), row.get('cshr_primary_ci_upper')))}"
                f"<br><span class=\"small-muted\">csHR_1 精确: <code>{_esc(_fmt_exact_or_dash(row.get('cshr_primary')))}</code></span></td>"
                f"<td>CIF_2 差: <code>{_esc(_fmt_f(row.get('rd_competing'), signed=True))}</code><br>csHR_2: <code>{_esc(_fmt_f(row.get('cshr_competing')))}</code> {_esc(_fmt_ci(row.get('cshr_competing_ci_lower'), row.get('cshr_competing_ci_upper')))}</td>"
                f"<td><code>{_esc(_fmt_f(row.get('evalue_rr_cif_point'), 2))}</code><br><span class=\"small-muted\">CI界: <code>{_esc(_fmt_f(row.get('evalue_rr_cif_ci_limit'), 2))}</code></span></td>"
                "</tr>"
            )
        if trs:
            horizon_html = (
                "<h3>2.2 预设随访截点五维并列竞争风险效应表（逐字段源自 <code>estimates.json</code>）</h3>"
                "<table><thead><tr><th>评估时点与对比</th><th>主要结局 CIF_1</th><th>绝对风险差 RD_1 [95% CI]</th>"
                "<th>相对风险比 RR_CIF_1 [95% CI]</th><th>Fine–Gray sHR &amp; 原因特异 csHR_1</th>"
                "<th>竞争风险事件（CIF_2 / csHR_2）</th><th>未测混杂 E-value</th></tr></thead>"
                f"<tbody>{''.join(trs)}</tbody></table>"
            )

    mw = estimates.get("methodological_warnings") if isinstance(estimates.get("methodological_warnings"), dict) else {}
    warn_alerts: list[str] = []
    div_alerts = mw.get("competing_mortality_divergence_alert")
    if isinstance(div_alerts, dict):
        if not set(div_alerts.keys()).issubset({"triggered", "detail"}):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                "INVALID_DOSSIER_FIELD_TYPE: competing_mortality_divergence_alert dict only permits {'triggered', 'detail'}.",
            )
        txt_alert = _require_scalar_text(
            div_alerts.get("detail"),
            "methodological_warnings.competing_mortality_divergence_alert.detail",
            default="",
        ).strip()
        if div_alerts.get("triggered") and txt_alert:
            warn_alerts.append(txt_alert)
    elif isinstance(div_alerts, list):
        for item_alert in div_alerts:
            txt_alert = _require_scalar_text(
                item_alert,
                "methodological_warnings.competing_mortality_divergence_alert[]",
                default="",
            ).strip()
            if txt_alert:
                warn_alerts.append(txt_alert)
    elif div_alerts is not None:
        txt_alert = _require_scalar_text(
            div_alerts,
            "methodological_warnings.competing_mortality_divergence_alert",
            default="",
        ).strip()
        if txt_alert:
            warn_alerts.append(txt_alert)
    mw_html = ""
    if warn_alerts:
        mw_html = (
            '<div class="warn-box"><strong>⚠️ 竞争死亡风险偏离解读提示</strong><ul>'
            + "".join(f"<li>{_esc(w)}</li>" for w in warn_alerts)
            + "</ul></div>"
        )

    svg_title = (
        "双侧宽限期分臂稳定化 IPCW 加权累计发生率曲线 CIF_1(t)"
        if schema == "tte-ccw-v1"
        else "重叠加权 / IPTW Aalen–Johansen 主要结局累计发生率阶梯曲线 CIF_1(t)"
    )
    cif_svg_html = f'<figure class="chart-card">{_render_cif_curves_svg(curve_series, title_zh=svg_title)}</figure>'

    tipping_html = ""
    from .tipping_point import (
        TIPPING_CONTOUR_SLICE,
        extract_tipping_contour_from_estimates,
        is_tipping_contour_enabled,
        render_tipping_point_contour_html_card,
    )

    if is_tipping_contour_enabled():
        tip_contour = (
            tipping_contour
            if isinstance(tipping_contour, dict)
            else extract_tipping_contour_from_estimates(estimates, strict=False)
        )
        if tip_contour is not None:
            has_cov_bench = bool(tip_contour.get("measured_covariate_benchmarks_included"))
            heading_24 = (
                f"2.4 未测混杂敏感性分析：Ding & VanderWeele 二维临界翻转等高线与基线协变量条件偏关联标尺（{TIPPING_CONTOUR_SLICE}）"
                if has_cov_bench
                else f"2.4 未测混杂敏感性分析：纯解析 Ding & VanderWeele 二维临界翻转等高线矩阵（{TIPPING_CONTOUR_SLICE}）"
            )
            tipping_html = render_tipping_point_contour_html_card(
                tip_contour,
                heading_zh=heading_24,
            )

    return f"{ladder_html}{attribution_html}{horizon_html}{mw_html}<h3>2.3 加权累计发生率（CIF）双臂阶梯曲线</h3>{cif_svg_html}{tipping_html}"


def _render_chapter3_benchmark_html(
    benchmark_result: dict[str, Any] | None,
    *,
    gate_passed: bool,
    nco_alert: bool,
) -> str:
    if benchmark_result is None:
        return """
        <div class="neutral-status-card" data-benchmark-state="not_executed">
          <h3>未执行公开结果对标与阴性对照检验</h3>
          <p>本次运行尚未调用目标随机对照试验公开汇总结果对标（<code>POST /api/v1/tte/benchmark</code>、MCP <code>benchmark_rct_and_negative_control</code> 或 CLI <code>benchmark-rct</code>）。本区域保持中性留档状态，绝不填补或推测任何外部试验对标数字。</p>
          <p class="small-muted">如需补充对标：在确保上游诊断门禁通过且四维 PICO-T 完全对齐的前提下对本 <code>run_id</code> 执行公开汇总结果对标（强制 <code>ipd_used = false</code>），系统将自动原子刷新本总报告与 SHA-256 回传清单。</p>
        </div>
        """
    benchmark_result = _sanitize_dossier_benchmark_result(benchmark_result) or benchmark_result

    guard = benchmark_result.get("interpretive_guardrail") if isinstance(benchmark_result.get("interpretive_guardrail"), dict) else INTERPRETIVE_GUARDRAIL
    guard_zh = _pick_scalar_text(
        (guard.get("summary_zh"), "benchmark_result.interpretive_guardrail.summary_zh"),
        fallback=INTERPRETIVE_GUARDRAIL["summary_zh"],
    )
    status_str = _pick_scalar_text(
        (benchmark_result.get("status"), "benchmark_result.status"),
        fallback="unknown",
    )
    raw_ipd = benchmark_result.get("ipd_used")
    ipd_flag = "false" if raw_ipd is False else _require_scalar_text(raw_ipd, "benchmark_result.ipd_used", default="false")

    allow_positive_badge = bool(
        gate_passed
        and not nco_alert
        and status_str == "benchmarked"
        and benchmark_result.get("consistency_conclusion_allowed") is True
    )
    if allow_positive_badge:
        verdict_badge = (
            '<span class="badge badge-proximity">公开汇总统计对标一致（仅数值分布接近 · 绝非因果或临床疗效证明）</span>'
        )
    else:
        verdict_badge = (
            '<span class="badge badge-revoked">统计汇总结论已撤销/置灰（存在 NCO/NCE 诊断告警、偏离或门禁阻断）</span>'
        )

    guard_banner = f"""
    <div class="warn-box">
      <strong>⚠️ 非因果与非疗效证据铁律声明（<code>ipd_used = {_esc(ipd_flag)}</code> · <code>numerical_proximity_proves_causality = false</code>）</strong>
      <p style="margin:6px 0 4px">数值接近目标 RCT 绝不证明无未测混杂、因果效应或临床疗效。{_esc(guard_zh)}</p>
      <div>对标综合状态：<code>{_esc(status_str)}</code> · 有效性标记：<code>{_esc(benchmark_result.get("overall_validity_flag", "—"))}</code> · {verdict_badge}</div>
    </div>
    """

    # 1. Source Receipt
    receipt = benchmark_result.get("source_receipt") if isinstance(benchmark_result.get("source_receipt"), dict) else {}
    rec_nct = _require_scalar_text(receipt.get("nct_id"), "benchmark_result.source_receipt.nct_id", default="").strip()
    rec_url_raw = _require_scalar_text(receipt.get("source_url"), "benchmark_result.source_receipt.source_url", default="").strip()
    safe_ctgov = _safe_https_url(rec_url_raw, fallback_nct=rec_nct)
    rec_ipd_txt = _require_scalar_text(receipt.get("ipd_used", False), "benchmark_result.source_receipt.ipd_used", default="false").lower()
    nct_cell = (
        f'<a href="{_esc(safe_ctgov)}" rel="noopener noreferrer">{_esc(rec_nct)}</a>'
        if safe_ctgov and rec_nct
        else f"<code>{_esc(rec_nct or '—')}</code>"
    )
    receipt_html = f"""
    <div class="subcard">
      <h3>3.1 公开研究级汇总结果来源收据（<code>resultsSection</code> Source Receipt）</h3>
      <table>
        <tbody>
          <tr><th style="width:28%">目标试验 NCT 编号</th><td>{nct_cell}（<code>ipd_used = {_esc(rec_ipd_txt)}</code>）</td></tr>
          <tr><th>公开数据源模式与文献出处</th><td>模式：<code>{_esc(receipt.get("source_mode", "—"))}</code> · 引用/URL：<code>{_esc(receipt.get("source_citation") or receipt.get("source_url") or "—")}</code></td></tr>
          <tr><th>官方标题与主要终点</th><td>{_esc(receipt.get("official_title") or "—")}<br><span class="small-muted">终点：{_esc(receipt.get("primary_outcome_title") or "—")}（时间窗：{_esc(receipt.get("primary_outcome_timeframe") or "—")}）</span></td></tr>
          <tr><th>公开载荷 SHA-256 收据指纹</th><td><code>payload_sha256 = {_esc(receipt.get("payload_sha256") or "—")}</code></td></tr>
        </tbody>
      </table>
    </div>
    """

    # 2. Baseline Comparability SMD_approx bars
    base_comp = benchmark_result.get("baseline_comparability") if isinstance(benchmark_result.get("baseline_comparability"), dict) else {}
    base_rows = base_comp.get("rows") if isinstance(base_comp.get("rows"), list) else []
    if base_rows:
        bar_trs: list[str] = []
        for row in base_rows:
            if not isinstance(row, dict):
                raise ContractError(
                    "INVALID_DOSSIER_FIELD_TYPE",
                    f"INVALID_DOSSIER_FIELD_TYPE: baseline_comparability.rows[] must be a dict, got {type(row).__name__}.",
                )
            cov = _pick_scalar_text((row.get("covariate"), "baseline_comparability.rows[].covariate"), fallback="—")
            smd_ap = _finite_float(row.get("smd_approx"))
            abs_s = abs(smd_ap) if smd_ap is not None else 0.0
            pct_w = min(100.0, round((abs_s / 0.50) * 100.0, 1))
            shifted = bool(row.get("transportability_shift_flag"))
            bar_cls = "smd-bar-fill smd-bar-warn" if shifted else "smd-bar-fill"
            shift_txt = "⚠️ 偏移 (|SMD|≥0.20)" if shifted else "可比 (<0.20)"
            bar_trs.append(
                "<tr>"
                f"<td><code>{_esc(cov)}</code></td>"
                f"<td><code>{_esc(_fmt_f(smd_ap, 4, signed=True))}</code></td>"
                f"<td><div class=\"smd-bar-track\"><div class=\"{bar_cls}\" style=\"width:{pct_w}%\"></div></div></td>"
                f"<td>{_esc(shift_txt)}</td>"
                "</tr>"
            )
        baseline_html = f"""
        <div class="subcard">
          <h3>3.2 基线人群可运输性近似标准化差（<code>SMD_approx</code> 对比条）</h3>
          <table>
            <thead><tr><th>共同基线特征</th><th>RWD vs RCT <code>SMD_approx</code></th><th>偏移幅度条（满幅 0.50）</th><th>可运输性评估</th></tr></thead>
            <tbody>{"".join(bar_trs)}</tbody>
          </table>
          <p class="small-muted">{_esc(base_comp.get("interpretation_zh") or "RWD 与公开 RCT 基线差异反映目标人群可运输性或效应修饰，而非内部组间混杂。")}</p>
        </div>
        """
    else:
        baseline_html = """
        <div class="subcard">
          <h3>3.2 基线人群可运输性近似标准化差（<code>SMD_approx</code>）</h3>
          <p class="small-muted">当前对标未附带可配对的研究级共同基线汇总均值/比例（或对标已在前置资格门禁处阻断）。</p>
        </div>
        """

    # 3. RCT-DUPLICATE 3 metrics
    comp = benchmark_result.get("effect_comparison") if isinstance(benchmark_result.get("effect_comparison"), dict) else None
    if comp:
        rwd_b = comp.get("rwd") if isinstance(comp.get("rwd"), dict) else {}
        rct_b = comp.get("rct") if isinstance(comp.get("rct"), dict) else {}
        reg_dir = comp.get("regulatory_direction_agreement") if isinstance(comp.get("regulatory_direction_agreement"), dict) else {}
        eff_scale_txt = _require_scalar_text(comp.get("effect_scale"), "effect_comparison.effect_scale", default="").upper()
        dup_html = f"""
        <div class="subcard">
          <h3>3.3 RCT-DUPLICATE 三项统计对标指标卡（效应尺度：<code>{_esc(eff_scale_txt)}</code>）</h3>
          <table>
            <thead>
              <tr><th>指标维度</th><th>观察性 TTE / 公开 RCT 数值</th><th>判定结果（仅反映分布接近度）</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>双源点估计与 95% CI</strong></td>
                <td>RWD TTE: <code>{_esc(_fmt_f(rwd_b.get("point_estimate")))}</code> {_esc(_fmt_ci(rwd_b.get("ci_lower"), rwd_b.get("ci_upper")))}（精确值: <code>{_esc(_fmt_exact_or_dash(rwd_b.get("point_estimate")))}</code>）<br>
                    公开 RCT: <code>{_esc(_fmt_f(rct_b.get("point_estimate")))}</code> {_esc(_fmt_ci(rct_b.get("ci_lower"), rct_b.get("ci_upper")))}（精确值: <code>{_esc(_fmt_exact_or_dash(rct_b.get("point_estimate")))}</code>）</td>
                <td>临床尺度差值: <code>{_esc(_fmt_f(comp.get("clinical_scale_difference"), signed=True))}</code></td>
              </tr>
              <tr>
                <td><strong>① 标准化差异 Z 检验</strong></td>
                <td><code>Z = {_esc(_fmt_f(comp.get("standardized_difference_z"), 4, signed=True))}</code> · <code>p_difference = {_esc(_fmt_f(comp.get("p_difference"), 4))}</code></td>
                <td><code>|Z| &lt; 1.96</code>: <code>{_esc(comp.get("standardized_difference_within_196"))}</code></td>
              </tr>
              <tr>
                <td><strong>② 95% 预测区间（95% PI）覆盖</strong></td>
                <td>95% PI: <code>{_esc(_fmt_ci_pair(comp.get("prediction_interval_95")))}</code></td>
                <td><code>estimate_within_95_pi = {_esc(comp.get("estimate_within_95_pi"))}</code></td>
              </tr>
              <tr>
                <td><strong>③ 统计显著性方向一致性</strong></td>
                <td>RWD 方向: <code>{_esc(reg_dir.get("rwd_direction", "—"))}</code> vs RCT 方向: <code>{_esc(reg_dir.get("rct_direction", "—"))}</code></td>
                <td><code>direction_agree = {_esc(reg_dir.get("agree"))}</code></td>
              </tr>
            </tbody>
          </table>
        </div>
        """
    else:
        block_reason = _pick_scalar_text(
            (benchmark_result.get("message_zh"), "benchmark_result.message_zh"),
            (benchmark_result.get("gate_code"), "benchmark_result.gate_code"),
            fallback="未产出效应对比指标（前置门禁或尺度校验阻断）。",
        )
        dup_html = f"""
        <div class="subcard">
          <h3>3.3 RCT-DUPLICATE 统计对标指标卡</h3>
          <p><strong>未输出效应对比（<code>effect_comparison = null</code>）</strong>：{_esc(block_reason)}</p>
        </div>
        """

    # 4. Negative Control Outcome (NCO) probe card
    nco = benchmark_result.get("negative_control") if isinstance(benchmark_result.get("negative_control"), dict) else None
    full_period_red = _is_full_period_nco_red(benchmark_result)
    window_alerts_list = _extract_nco_window_alerts(benchmark_result)
    window_red = bool(benchmark_result.get("window_level_residual_confounding_alert") is True or window_alerts_list)
    time_receipt = benchmark_result.get("negative_control_time_receipt")
    window_results = benchmark_result.get("negative_control_windows")
    nco_time_html = ""
    if isinstance(time_receipt, dict) and isinstance(window_results, list):
        main_span = time_receipt.get("main_outcome_window_days")
        if not isinstance(main_span, list) or len(main_span) != 2:
            main_span = ["—", "—"]
        window_lines = []
        for entry in window_results:
            if not isinstance(entry, dict):
                continue
            window = entry.get("window") if isinstance(entry.get("window"), dict) else {}
            risk_set = entry.get("risk_set") if isinstance(entry.get("risk_set"), dict) else {}
            diagnostic = entry.get("diagnostic") if isinstance(entry.get("diagnostic"), dict) else {}
            is_win_red = bool(diagnostic.get("residual_confounding_alert") is True)
            risk_set_frag = (
                f"风险集（试验/对照）{_esc(_fmt_small_cell(risk_set.get('n_at_risk_treated')))}/{_esc(_fmt_small_cell(risk_set.get('n_at_risk_control')))}"
                f"{'（小单元格已遮蔽）' if risk_set.get('small_cell_suppressed') else ''}"
                f"{'（稀疏分母警示）' if risk_set.get('sparse_risk_set_denominator') else ''}；"
                if risk_set
                else ""
            )
            win_alert_frag = "<strong>🔴 时间窗红灯（NEGATIVE_CONTROL_BIAS_DETECTED）</strong>；" if is_win_red else ""
            p_frag = f"p = {_esc(_fmt_f(diagnostic.get('p_nco'), 4))}；" if diagnostic.get("p_nco") is not None else ""
            suppressed_frag = "小单元格互补遮蔽：精确风险与效应数值已隐去；" if diagnostic.get("risk_metrics_suppressed") else ""
            li_attr = ' data-nco-window-alert="1"' if is_win_red else ""
            window_lines.append(
                f"<li{li_attr}><strong>{_esc(window.get('label', '—'))} "
                f"[{_esc(window.get('start_day', '—'))}, {_esc(window.get('end_day', '—'))}] 日</strong>："
                f"{_esc(diagnostic.get('status', '—'))}；{win_alert_frag}{risk_set_frag}事件数（试验/对照）"
                f"{_esc(_fmt_small_cell(diagnostic.get('events_treated')))}/{_esc(_fmt_small_cell(diagnostic.get('events_control')))}；"
                f"{_esc(diagnostic.get('primary_estimand', '—'))} = {_esc(_fmt_f(diagnostic.get('estimate')))}；"
                f"95% CI {_esc(_fmt_ci(diagnostic.get('ci_lower'), diagnostic.get('ci_upper')))}；{p_frag}{suppressed_frag}"
                f"{_esc(diagnostic.get('message_zh', ''))}</li>"
            )
        nco_time_cls = "blocked-panel" if window_red else "subcard"
        nco_time_html = f"""
        <div class="{nco_time_cls}" data-nco-time-receipt="1">
          <h3>3.5 预设 NCO 风险时间窗与主结局窗口可比性收据</h3>
          <p>本收据记录研究者本次显式声明的窗口，不构成结果前独立冻结证明。</p>
          <p>治疗列 <code>{_esc(time_receipt.get('treatment_col', ''))}</code> · NCO 列 <code>{_esc(time_receipt.get('negative_control_outcome_col', ''))}</code> · 时间列 <code>{_esc(time_receipt.get('negative_control_time_col', ''))}</code></p>
          <p>t0 = {_esc(time_receipt.get('t0_day', '—'))} 日 · 主结局窗口 [{_esc(main_span[0])}, {_esc(main_span[1])}] 日 · 运行 SHA-256 <code>{_esc(time_receipt.get('run_sha256', ''))}</code></p>
          <p><strong>{_esc(benchmark_result.get('negative_control_window_message_zh', ''))}</strong></p>
          {'<p><strong>本运行先前的 NCO 红灯已保留；切换窗口不能撤销该告警。</strong></p>' if benchmark_result.get('prior_negative_control_alert_preserved') else ''}
          <ul>{''.join(window_lines)}</ul>
          <p>阴性对照未告警不证明无未测残余偏倚。</p>
        </div>
        """
    if nco:
        nco_cls = "blocked-panel" if full_period_red else "subcard"
        full_period_flag = nco.get("residual_confounding_alert") if "residual_confounding_alert" in nco else full_period_red
        window_note = (
            "<li><strong>子时间窗状态说明</strong>：全周期探针本身未触发红灯，但第 3.5 节预设子时间窗检出显著偏移，正向一致性结论已强制撤销。</li>"
            if (not full_period_red and window_red)
            else ""
        )
        nco_html = f"""
        <div class="{nco_cls}" data-full-period-nco-status="{'alerted' if full_period_red else 'not_alerted'}">
          <h3>3.4 预设阴性对照结局（NCO）残余未测混杂探针详情</h3>
          <ul>
            <li><strong>检验状态与警报码</strong>：<code>status = {_esc(nco.get("status", "—"))}</code> · <code>alert_code = {_esc(nco.get("alert_code") or nco.get("gate_code") or "none")}</code> · <code>residual_confounding_alert = {_esc(full_period_flag)}</code></li>
            <li><strong>加权阴性对照效应估计</strong>：尺度 <code>{_esc(nco.get("primary_estimand", "—"))}</code> = <code>{_esc(_fmt_f(nco.get("estimate")))}</code>，95% CI <code>{_esc(_fmt_ci(nco.get("ci_lower"), nco.get("ci_upper")))}</code>，<code>p_nco = {_esc(_fmt_f(nco.get("p_nco")))}</code>（精确值: <code>{_esc(_fmt_exact_or_dash(nco.get("estimate")))}</code>）{' · 小单元格互补遮蔽：精确风险与效应数值已隐去' if nco.get('risk_metrics_suppressed') else ''}</li>
            <li><strong>双臂阴性对照事件数</strong>：干预臂 <code>{_esc(_fmt_small_cell(nco.get("events_treated")))}</code> 例 vs 对照臂 <code>{_esc(_fmt_small_cell(nco.get("events_control")))}</code> 例</li>
            <li><strong>方法学结论</strong>：{_esc(nco.get("message_zh") or "阴性对照探针用于排查加权后仍存留的隐藏选择/健康使用者偏倚。")}</li>
            {window_note}
          </ul>
        </div>
        """
    else:
        nco_html = """
        <div class="subcard">
          <h3>3.4 预设阴性对照结局（NCO）残余未测混杂探针</h3>
          <p class="small-muted">本次对标未指定预设阴性对照结局列（<code>negative_control = null</code>）；未测混杂风险仍须结合 RR_CIF E-value 与临床机制审慎评估。</p>
        </div>
        """

    nce_html = ""
    nce_receipt = benchmark_result.get("nce_era_guard")
    if isinstance(nce_receipt, dict):
        assoc = nce_receipt.get("nce_association") or {}
        era = nce_receipt.get("calendar_era") or {}
        assessment = nce_receipt.get("assessment") or {}
        rows = []
        for stratum in era.get("strata") or []:
            cells = stratum.get("cells") or {}
            def _cell(arm: str) -> str:
                cell = cells.get(arm) or {}
                if cell.get("risk") is None:
                    return _esc(cell.get("events", "—"))
                return f"{_esc(cell.get('events'))}/{_esc(cell.get('n'))} = {_esc(_fmt_f(cell.get('risk')))}"
            rows.append(
                f"<tr><td>{_esc(stratum.get('era'))}</td><td>{_cell('control')}</td>"
                f"<td>{_cell('treated')}</td><td>{_esc(stratum.get('label'))}</td></tr>"
            )
        cls = "blocked-panel" if nce_receipt.get("alert") else "subcard"
        nce_html = f"""
        <div class="{cls}" data-nce-era-guard="1">
          <h3>3.6 基线前 NCE 与日历年代/访视频次双轴诊断</h3>
          <p>RD_NCE = {_esc(_fmt_f(assoc.get('rd_nce')))}；z = {_esc(_fmt_f(assoc.get('z_statistic')))}；p = {_esc(_fmt_f(assoc.get('p_value')))}。</p>
          <table><thead><tr><th>年代</th><th>对照</th><th>治疗</th><th>解释</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
          <p>历史比 RR = {_esc(_fmt_f(era.get('naive_historical_rr')))}；同期比 RR = {_esc(_fmt_f(era.get('concurrent_rr')))}；访视频次比 = {_esc(_fmt_f(assessment.get('visit_rate_ratio')))}。</p>
          <p>真实事件 RD = {_esc(_fmt_f(assessment.get('true_risk_difference')))}；按访视检出 RD = {_esc(_fmt_f(assessment.get('visit_detected_risk_difference')))}。</p>
          <p><strong>{_esc(nce_receipt.get('notice_zh'))}</strong> 仅作诊断，未自动扣减或校正治疗效应。</p>
        </div>"""
    return f"{guard_banner}{receipt_html}<div class=\"two-col\">{baseline_html}{dup_html}</div>{nco_html}{nco_time_html}{nce_html}"


def _validate_ingest_and_rct_display_scalars(
    ingest_manifest: dict[str, Any] | None,
    proto_rct: Any,
    target_rct: dict[str, Any] | None,
) -> None:
    if isinstance(ingest_manifest, dict):
        for scalar_k in ("source_mode", "input_filename", "input_sha256", "raw_row_count", "eligible_row_count", "zero_competing_events_notice"):
            if scalar_k in ingest_manifest:
                _require_scalar_text(ingest_manifest.get(scalar_k), f"ingest_manifest.{scalar_k}")
        for map_k in ("covariate_display_labels", "arm_counts", "event_counts"):
            sub = ingest_manifest.get(map_k)
            if sub is not None:
                if not isinstance(sub, dict):
                    raise ContractError("INVALID_DOSSIER_FIELD_TYPE", f"INVALID_DOSSIER_FIELD_TYPE: ingest_manifest.{map_k} must be a dict.")
                for mk, mv in sub.items():
                    _require_scalar_text(mk, f"ingest_manifest.{map_k}.key")
                    _require_scalar_text(mv, f"ingest_manifest.{map_k}.{mk}")
        dropped = ingest_manifest.get("dropped_constant_or_collinear_covariates")
        if dropped is not None:
            if not isinstance(dropped, list):
                raise ContractError(
                    "INVALID_DOSSIER_FIELD_TYPE",
                    "INVALID_DOSSIER_FIELD_TYPE: ingest_manifest.dropped_constant_or_collinear_covariates must be a list.",
                )
            for item in dropped:
                if isinstance(item, dict):
                    if not set(item.keys()).issubset({"column", "reason"}):
                        raise ContractError(
                            "INVALID_DOSSIER_FIELD_TYPE",
                            "INVALID_DOSSIER_FIELD_TYPE: dropped_constant_or_collinear_covariates[] dict only permits {'column', 'reason'}.",
                        )
                    _require_scalar_text(item.get("column"), "ingest_manifest.dropped_constant_or_collinear_covariates[].column")
                    _require_scalar_text(item.get("reason"), "ingest_manifest.dropped_constant_or_collinear_covariates[].reason")
                else:
                    _require_scalar_text(item, "ingest_manifest.dropped_constant_or_collinear_covariates[]")

    for rct_ctx, rct_d in (("protocol.target_rct", proto_rct), ("target_rct", target_rct)):
        if rct_d is None:
            continue
        if not isinstance(rct_d, dict):
            raise ContractError("INVALID_DOSSIER_FIELD_TYPE", f"INVALID_DOSSIER_FIELD_TYPE: {rct_ctx} must be a dict.")
        for rk in (
            "nct_id",
            "brief_title",
            "official_title",
            "record_url",
            "arm_alignment_status",
            "overall_alignment_status",
            "arm_alignment_warning",
            "protocol_alignment_warning",
        ):
            if rk in rct_d:
                _require_scalar_text(rct_d.get(rk), f"{rct_ctx}.{rk}")


def _prevalidate_sequence_display_slots(
    *,
    attrition_rows: Any,
    balance_rows: Any,
    curve_series: Any,
) -> None:
    """Validate sequence arguments, scalar display fields, and SVG colors upfront (even when upstream gate is blocked)."""
    for seq_name, seq_val in (
        ("attrition_rows", attrition_rows),
        ("balance_rows", balance_rows),
        ("curve_series", curve_series),
    ):
        if seq_val is None:
            continue
        if not isinstance(seq_val, (list, tuple)):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                f"INVALID_DOSSIER_FIELD_TYPE: '{seq_name}' must be a list of dicts when provided, got {type(seq_val).__name__}.",
            )
        for idx, item in enumerate(seq_val):
            if not isinstance(item, dict):
                raise ContractError(
                    "INVALID_DOSSIER_FIELD_TYPE",
                    f"INVALID_DOSSIER_FIELD_TYPE: '{seq_name}[{idx}]' must be a dict, got {type(item).__name__}.",
                )

    for idx, row in enumerate(attrition_rows or []):
        for k in ("step_id", "stage", "description", "reason", "remaining_n", "retained_n", "excluded_n", "dropped_n"):
            if k in row:
                _require_scalar_text(row.get(k), f"attrition_rows[{idx}].{k}")

    for idx, row in enumerate(balance_rows or []):
        if "covariate" in row:
            _require_scalar_text(row.get("covariate"), f"balance_rows[{idx}].covariate")
        _finite_float(row.get("abs_smd_unweighted"))
        _finite_float(row.get("abs_smd_weighted"))

    palette = ("#0f766e", "#b45309", "#1d4ed8", "#7e22ce")
    for idx, series in enumerate(curve_series or []):
        for k in ("label", "arm_id"):
            if k in series:
                _require_scalar_text(series.get(k), f"curve_series[{idx}].{k}")
        _safe_svg_color(series.get("color"), fallback=palette[idx % len(palette)])
        pts_raw = series.get("points")
        if pts_raw is not None:
            if not isinstance(pts_raw, (list, tuple)):
                raise ContractError(
                    "INVALID_DOSSIER_FIELD_TYPE",
                    f"INVALID_DOSSIER_FIELD_TYPE: 'curve_series[{idx}].points' must be a list, got {type(pts_raw).__name__}.",
                )
            for p_idx, pt in enumerate(pts_raw):
                if not isinstance(pt, dict):
                    raise ContractError(
                        "INVALID_DOSSIER_FIELD_TYPE",
                        f"INVALID_DOSSIER_FIELD_TYPE: 'curve_series[{idx}].points[{p_idx}]' must be a dict, got {type(pt).__name__}.",
                    )
                _finite_float(pt.get("t"))
                _finite_float(pt.get("cif1"))


def render_executive_dossier(
    protocol: dict[str, Any],
    *,
    run_id: str | None = None,
    gate_status: str | None = None,
    ingest_manifest: dict[str, Any] | None = None,
    target_rct: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
    attrition_rows: list[dict[str, Any]] | None = None,
    ccw_attrition: dict[str, Any] | None = None,
    balance_rows: list[dict[str, Any]] | None = None,
    estimates: dict[str, Any] | None = None,
    curve_series: list[dict[str, Any]] | None = None,
    benchmark_result: dict[str, Any] | None = None,
    subgroup_hte: dict[str, Any] | None = None,
    misclassification_qba: dict[str, Any] | None = None,
    artifact_sha256_map: dict[str, str] | None = None,
    code_commit: str | None = None,
    code_dirty: bool | None = None,
    dep_versions: dict[str, Any] | None = None,
    confirm_arm_mismatch: bool = False,
    confirm_protocol_mismatch: bool = False,
    tipping_contour: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically render the self-contained Chinese clinician executive dossier HTML."""
    assert_executive_dossier_enabled()

    all_inputs = {
        "protocol": protocol,
        "run_id": run_id,
        "gate_status": gate_status,
        "ingest_manifest": ingest_manifest,
        "target_rct": target_rct,
        "diagnostics": diagnostics,
        "attrition_rows": attrition_rows,
        "ccw_attrition": ccw_attrition,
        "balance_rows": balance_rows,
        "estimates": estimates,
        "curve_series": curve_series,
        "benchmark_result": benchmark_result,
        "subgroup_hte": subgroup_hte,
        "misclassification_qba": misclassification_qba,
        "artifact_sha256_map": artifact_sha256_map,
        "code_commit": code_commit,
        "code_dirty": code_dirty,
        "dep_versions": dep_versions,
        "confirm_arm_mismatch": confirm_arm_mismatch,
        "confirm_protocol_mismatch": confirm_protocol_mismatch,
        "tipping_contour": tipping_contour,
    }
    assert_no_dossier_row_level_data(all_inputs, context="render_executive_dossier")

    if not isinstance(protocol, dict):
        raise ContractError("INVALID_TYPE", "protocol must be a JSON object")
    for ctx_name, payload in (
        ("ingest_manifest", ingest_manifest),
        ("target_rct", target_rct),
        ("diagnostics", diagnostics),
        ("ccw_attrition", ccw_attrition),
        ("estimates", estimates),
        ("benchmark_result", benchmark_result),
        ("subgroup_hte", subgroup_hte),
        ("artifact_sha256_map", artifact_sha256_map),
        ("dep_versions", dep_versions),
        ("tipping_contour", tipping_contour),
    ):
        if payload is not None and not isinstance(payload, dict):
            raise ContractError("INVALID_TYPE", f"{ctx_name} must be a JSON object when provided")

    for str_name, str_val in (("run_id", run_id), ("gate_status", gate_status), ("code_commit", code_commit)):
        if str_val is not None and (not isinstance(str_val, str) or isinstance(str_val, bool)):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                f"INVALID_DOSSIER_FIELD_TYPE: '{str_name}' must be a string or None, got {type(str_val).__name__}.",
            )
    for bool_name, bool_val in (
        ("code_dirty", code_dirty),
        ("confirm_arm_mismatch", confirm_arm_mismatch),
        ("confirm_protocol_mismatch", confirm_protocol_mismatch),
    ):
        if bool_val is not None and not isinstance(bool_val, bool):
            raise ContractError(
                "INVALID_DOSSIER_FIELD_TYPE",
                f"INVALID_DOSSIER_FIELD_TYPE: '{bool_name}' must be a bool, got {type(bool_val).__name__}.",
            )

    _prevalidate_sequence_display_slots(
        attrition_rows=attrition_rows,
        balance_rows=balance_rows,
        curve_series=curve_series,
    )
    _validate_ingest_and_rct_display_scalars(ingest_manifest, protocol.get("target_rct"), target_rct)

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
    protocol_sha256 = sha256_bytes(json_bytes(normalized))
    sec = _build_structured_sections(
        schema=schema,
        design_mode=design_mode,
        source_mode=source_mode,
        normalized=normalized,
        protocol_sha256=protocol_sha256,
        ingest_meta=ingest_meta,
        rct_info=rct_info,
    )

    gate_passed, eff_gate_status, gate_failures = _detect_gate_passed(
        gate_status=gate_status,
        diagnostics=diagnostics,
        estimates=estimates,
    )
    eff_estimates = estimates if gate_passed else None
    eff_curves = list(curve_series or []) if gate_passed else []
    eff_tipping = tipping_contour if gate_passed else None

    if isinstance(benchmark_result, dict):
        benchmark_result = _sanitize_dossier_benchmark_result(benchmark_result)
    nco_alert, nco_alert_msg = _detect_nco_alert(benchmark_result)
    nce_alert, nce_alert_msg = _detect_nce_era_alert(benchmark_result)

    if code_commit is None or code_dirty is None:
        resolved_commit, resolved_dirty = code_provenance()
        eff_commit = code_commit if code_commit is not None else resolved_commit
        eff_dirty = code_dirty if code_dirty is not None else resolved_dirty
    else:
        eff_commit, eff_dirty = code_commit, code_dirty
    eff_deps = dep_versions if isinstance(dep_versions, dict) else dependency_versions()

    if schema == "tte-ccw-v1":
        smd_threshold = float(normalized["diagnostic_gates"]["max_post_grace_smd"])
        love_title = "1.4 宽限期后 t = g+ 协变量均衡 Love Plot（未加权 vs 分臂稳定化 IPCW）"
    else:
        smd_threshold = float(normalized["estimand"]["diagnostic_gates"]["max_abs_smd"])
        love_title = "1.4 基线协变量均衡 Love Plot（加权前 vs 加权后 |SMD|）"

    eff_balance = list(balance_rows or [])
    if not eff_balance and schema == "tte-ccw-v1" and isinstance(diagnostics, dict):
        pg = diagnostics.get("post_grace_entry_summary")
        if isinstance(pg, dict) and isinstance(pg.get("covariate_balance_rows"), list):
            eff_balance = list(pg["covariate_balance_rows"])

    mode_cls = {
        SOURCE_MODE_USER_COHORT: "badge-user",
        SOURCE_MODE_SIMULATED_COHORT: "badge-sim",
        SOURCE_MODE_SYNTHETIC_ONLY: "badge-syn",
    }.get(source_mode, "badge-syn")

    # Top Red-Light Banners
    top_banners: list[str] = []
    if not gate_passed:
        fail_summary = "；".join(f"{f['code']} ({f['detail']})" for f in gate_failures)
        top_banners.append(
            '<section class="red-alert-banner red-gate-banner" role="alert" data-banner="upstream-gate-blocked">'
            "<strong>🛑 统计可行性/均衡门禁未通过 — 第三阶加权生存点估计已依法阻断</strong>"
            "<p>本次运行未通过预设统计质量门禁（<code>exit 3</code> / <code>gate_status = &quot;blocked&quot;</code>）。系统已严格隐藏第三阶加权效应点估计、加权生存曲线与一切正向对标徽章，请先依据第一章诊断漏斗与 Love Plot 修订方案。</p>"
            f"<p class=\"small-code\">阻断明细：<code>{_esc(fail_summary)}</code></p>"
            "</section>"
        )
    if nco_alert:
        top_banners.append(
            '<section class="red-alert-banner red-nco-banner" role="alert" data-banner="negative-control-bias-alert">'
            "<strong>🚨 阴性对照检出显著残余未测混杂警示（NEGATIVE_CONTROL_BIAS_DETECTED）</strong>"
            f"<p>{_esc(nco_alert_msg)}</p>"
            "<p class=\"small-code\">安全处置：任何正向对标汇总结论已强制撤销并置灰，严禁将第二章主分析数字解读为有效因果效应。</p>"
            "</section>"
        )
    if nce_alert:
        top_banners.append(
            '<section class="red-alert-banner red-nce-era-banner" role="alert" data-banner="nce-era-diagnostic-alert">'
            "<strong>🚨 NCE / 年代 / 访视频次诊断告警</strong>"
            f"<p>{_esc(nce_alert_msg)}</p>"
            "<p class=\"small-code\">安全处置：正向一致性徽章已撤销并置灰；诊断结果不自动调整治疗效应。</p>"
            "</section>"
        )

    gate_badge_html = (
        '<span class="badge badge-gate-pass">质量门禁：通过 (passed)</span>'
        if gate_passed
        else '<span class="badge badge-gate-block">质量门禁：阻断 (blocked / exit 3)</span>'
    )

    # Top RCT provenance / unconfirmed mismatch box (reusing protocol_doc rct_info)
    rct_box_html = ""
    if rct_info:
        nct_link = (
            f'<a href="{_esc(rct_info["record_url"])}" rel="noopener noreferrer">{_esc(rct_info["nct_id"])}</a>'
            if rct_info["record_url"]
            else f"<code>{_esc(rct_info['nct_id'])}</code>"
        )
        div_html = ""
        if rct_info["has_any_divergence"]:
            div_title = (
                "⚠️ 目标 RCT 对标偏离参考声明（研究者已显式确认偏离）"
                if rct_info["divergence_confirmed"]
                else "⚠️ 目标 RCT 对标偏离警示：未显式确认（仅供方法学核查，不可视作已确认对标）"
            )
            div_notes = []
            if rct_info["arm_alignment_warning"]:
                div_notes.append(f"<li>{_esc(rct_info['arm_alignment_warning'])}</li>")
            if rct_info["protocol_alignment_warning"]:
                div_notes.append(f"<li>{_esc(rct_info['protocol_alignment_warning'])}</li>")
            div_html = f'<div class="warn-box"><strong>{_esc(div_title)}</strong><ul>{"".join(div_notes)}</ul></div>'
        rct_box_html = (
            '<div class="meta-strip">'
            f"<strong>锚定参考目标试验（Target RCT）</strong>：{nct_link} — {_esc(rct_info['brief_title'])} "
            f"（对齐状态：<code>{_esc(rct_info['overall_alignment_status'] or 'unspecified')}</code> / "
            f"<code>{_esc(rct_info['arm_alignment_status'] or 'unspecified')}</code>）"
            f"{div_html}</div>"
        )

    # Chapter 1: 7-element table + covariates + funnel + Love plot
    seven_trs = "".join(
        f"<tr><td><strong>{_esc(dim)}</strong></td><td>{_esc(ideal)}</td><td>{_esc(actual)}</td></tr>"
        for dim, ideal, actual in sec["seven_rows"]
    )
    if sec["cov_items"]:
        cov_trs = "".join(
            f"<tr><td>{_esc(it['index'])}</td><td><code>{_esc(it['name'])}</code></td><td>{_esc(it['type_zh'])}</td>"
            f"<td><code>{_esc(it['lock'])}</code></td><td>{_esc(it['label'])}</td></tr>"
            for it in sec["cov_items"]
        )
        cov_table_html = (
            "<h3>1.2 混杂控制变量与防时间穿越锁清单</h3>"
            "<table><thead><tr><th>#</th><th>协变量列名</th><th>类型</th><th>基线/地标时间锁</th><th>临床含义</th></tr></thead>"
            f"<tbody>{cov_trs}</tbody></table>"
        )
    else:
        cov_table_html = "<h3>1.2 混杂控制变量与防时间穿越锁清单</h3><p class=\"small-muted\">协议未显式声明独立协变量数组。</p>"

    attrition_html = _render_attrition_html(
        schema=schema,
        attrition_rows=list(attrition_rows or []),
        ccw_attrition=ccw_attrition,
        diagnostics=diagnostics,
    )
    love_svg_html = (
        '<div class="subcard">'
        f"<h3>{_esc(love_title)}</h3>"
        f"{_render_love_plot_svg(eff_balance, smd_threshold=smd_threshold, title_zh=love_title)}"
        "</div>"
    )

    # Chapter 2
    chapter2_html = _render_chapter2_html(
        schema=schema,
        gate_passed=gate_passed,
        gate_failures=gate_failures,
        protocol=normalized,
        estimates=eff_estimates,
        curve_series=eff_curves,
        tipping_contour=eff_tipping,
    )
    if gate_passed and source_mode == SOURCE_MODE_SYNTHETIC_ONLY and misclassification_qba is not None:
        from .misclassification_qba import is_outcome_misclassification_qba_enabled, render_misclassification_section
        if is_outcome_misclassification_qba_enabled():
            chapter2_html += render_misclassification_section(misclassification_qba)
    subgroup_html = ""
    if gate_passed and source_mode == SOURCE_MODE_SYNTHETIC_ONLY and subgroup_hte is not None:
        from .subgroup_hte import DISCLAIMER, assert_no_row_level_data, is_subgroup_hte_enabled, render_subgroup_svg
        if is_subgroup_hte_enabled():
            assert_no_row_level_data(subgroup_hte)
            svg = render_subgroup_svg(subgroup_hte)
            gray = (
                '<p class="small-muted">阴性对照或 NCE/Era 诊断提示偏倚风险：阳性亚组方向一致性解读已置灰。</p>'
                if (nco_alert or nce_alert) else ""
            )
            subgroup_cls = "blocked-panel" if (nco_alert or nce_alert) else "subcard"
            revoked = '<span class="badge badge-revoked">诊断红灯：亚组阳性解读已撤销</span>' if (nco_alert or nce_alert) else ""
            subgroup_html = (
                '<section id="subgroup-hte"><h2 class="chapter-title">预设亚组效应异质性（HTE）森林图与层内均衡体检</h2>'
                f'{revoked}<div class="{subgroup_cls}" style="overflow:auto">{svg}</div>{gray}<p>{_esc(DISCLAIMER)}</p></section>'
            )

    # Chapter 3
    chapter3_html = _render_chapter3_benchmark_html(
        benchmark_result,
        gate_passed=gate_passed,
        nco_alert=nco_alert or nce_alert,
    )

    # Chapter 4
    claims_lis = "".join(f"<li>{_esc(c)}</li>" for c in sec["claims"])
    assump_lis = "".join(f"<li>{_esc(a)}</li>" for a in sec["assumptions"])
    ext_pkgs = eff_deps.get("external_packages") if isinstance(eff_deps.get("external_packages"), dict) else {}
    deps_parts: list[str] = []
    for k, v in sorted(ext_pkgs.items()):
        k_txt = _require_scalar_text(k, "dep_versions.external_packages.key", default="")
        v_txt = _require_scalar_text(v, f"dep_versions.external_packages.{k_txt}", default="")
        if k_txt and v_txt:
            deps_parts.append(f"{k_txt}={v_txt}")
    deps_summary = ", ".join(deps_parts) or "standard"
    sha_map = dict(artifact_sha256_map or {})
    for rel_k, dig in sha_map.items():
        _require_scalar_text(rel_k, "artifact_sha256_map.key")
        _require_scalar_text(dig, f"artifact_sha256_map[{rel_k}]")
    sha_trs = "".join(
        f"<tr><td><code>{_esc(rel_k)}</code></td><td><code>{_esc(dig)}</code></td></tr>"
        for rel_k, dig in sorted(sha_map.items())
    ) or '<tr><td colspan="2" class="small-muted">内存即时渲染模式（落盘后由 run_manifest.json 统一记录完整产物 SHA-256 清单）</td></tr>'

    ing_sha_row = ""
    if ingest_meta.get("input_sha256"):
        ing_sha_row = (
            f"<tr><th>脱敏输入队列表 SHA-256（零逐行记录回显）</th>"
            f"<td><code>{_esc(ingest_meta['input_sha256'])}</code>（原始总行数 <code>{_esc(ingest_meta.get('raw_row_count', '—'))}</code> → 合格纳入 <code>{_esc(ingest_meta.get('eligible_row_count', '—'))}</code> 例）</td></tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>临床总报告（一页式离线归档） · {_esc(sec['study_title'])}</title>
<style>
  :root {{
    color-scheme: light;
    --ink: #0f172a;
    --muted: #475569;
    --line: #cbd5e1;
    --bg: #f1f5f9;
    --card: #ffffff;
    --accent: #0f766e;
    --accent-soft: #f0fdfa;
    --warn-bg: #fffbeb;
    --warn-border: #d97706;
    --warn-ink: #78350f;
    --danger-bg: #fef2f2;
    --danger-border: #dc2626;
    --danger-ink: #7f1d1d;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font: 14px/1.62 -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
  }}
  main.dossier-sheet {{
    max-width: 1140px;
    margin: 18px auto;
    padding: 24px 28px 36px;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
  }}
  header.dossier-header {{
    border-bottom: 2px solid #0f766e;
    padding-bottom: 14px;
    margin-bottom: 16px;
  }}
  h1 {{ margin: 6px 0 8px; font-size: 1.52rem; line-height: 1.32; color: #0f172a; }}
  h2.chapter-title {{
    margin: 24px 0 10px;
    padding: 7px 12px;
    background: #f0fdfa;
    border-left: 5px solid var(--accent);
    border-radius: 4px;
    font-size: 1.14rem;
    color: #134e4a;
  }}
  h3 {{ margin: 14px 0 7px; font-size: 0.98rem; color: #1e293b; }}
  h4 {{ margin: 8px 0 6px; font-size: 0.93rem; color: #134e4a; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }}
  .badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
  }}
  .badge-user {{ background: #dcfce7; color: #14532d; border: 1px solid #86efac; }}
  .badge-sim {{ background: #f3e8ff; color: #581c87; border: 1px solid #d8b4fe; }}
  .badge-syn {{ background: #fef3c7; color: #78350f; border: 1px solid #fcd34d; }}
  .badge-schema {{ background: #e2e8f0; color: #1e293b; border: 1px solid #cbd5e1; }}
  .badge-gate-pass {{ background: #ccfbf1; color: #115e59; border: 1px solid #5eead4; }}
  .badge-gate-block {{ background: #fee2e2; color: #991b1b; border: 1.5px solid #dc2626; }}
  .badge-proximity {{ background: #e0f2fe; color: #075985; border: 1px solid #7dd3fc; }}
  .badge-revoked {{ background: #e2e8f0; color: #475569; border: 1px solid #94a3b8; text-decoration: line-through; }}
  .red-alert-banner {{
    background: var(--danger-bg);
    border: 2px solid var(--danger-border);
    border-left: 7px solid var(--danger-border);
    color: var(--danger-ink);
    border-radius: 8px;
    padding: 13px 16px;
    margin: 0 0 14px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .red-alert-banner strong {{ display: block; font-size: 1.02rem; margin-bottom: 4px; }}
  .red-alert-banner p {{ margin: 4px 0; }}
  .boundary-banner {{
    background: #f8fafc;
    border: 1px solid var(--line);
    border-left: 5px solid #334155;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 10px 0 14px;
    font-size: 0.88rem;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .meta-strip {{
    background: var(--accent-soft);
    border: 1px solid #99f6e4;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 10px 0;
    font-size: 0.89rem;
  }}
  .warn-box {{
    background: var(--warn-bg);
    border: 1.5px solid var(--warn-border);
    color: var(--warn-ink);
    border-radius: 7px;
    padding: 10px 14px;
    margin: 10px 0;
    font-size: 0.88rem;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .blocked-panel {{
    background: var(--danger-bg);
    border: 1.5px solid var(--danger-border);
    color: var(--danger-ink);
    border-radius: 8px;
    padding: 13px 16px;
    margin: 12px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .neutral-status-card {{
    background: #f8fafc;
    border: 1.5px dashed #94a3b8;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 10px 0;
    color: #334155;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .attribution-card {{
    background: #f0fdfa;
    border: 1px solid #99f6e4;
    border-radius: 7px;
    padding: 11px 15px;
    margin: 10px 0 14px;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .attribution-card ul {{ margin: 6px 0; padding-left: 18px; }}
  .takeaway {{ margin: 6px 0 0; font-weight: 600; color: #115e59; }}
  .pill-active {{
    display: inline-block;
    background: #ccfbf1;
    color: #115e59;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 1px 7px;
    border-radius: 999px;
  }}
  .pill-muted {{
    display: inline-block;
    background: #e2e8f0;
    color: #475569;
    font-size: 0.74rem;
    padding: 1px 7px;
    border-radius: 999px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    align-items: start;
    margin: 10px 0;
  }}
  .subcard, figure.chart-card {{
    margin: 0;
    padding: 11px 13px;
    border: 1px solid var(--line);
    border-radius: 7px;
    background: #ffffff;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .inline-svg {{
    display: block;
    width: 100%;
    max-width: 100%;
    height: auto;
  }}
  .empty-chart {{
    padding: 18px;
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 6px;
    color: var(--muted);
    font-size: 0.86rem;
    text-align: center;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px;
    font-size: 0.84rem;
  }}
  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; page-break-inside: avoid; }}
  th, td {{
    border: 1px solid var(--line);
    padding: 6px 8px;
    text-align: left;
    vertical-align: top;
  }}
  th {{ background: #f1f5f9; font-weight: 700; color: #1e293b; }}
  tr.tier3-highlight td {{ background: #f0fdfa; }}
  code {{
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 0.84em;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    word-break: break-all;
  }}
  .small-muted {{ font-size: 0.8rem; color: var(--muted); }}
  .small-code {{ font-size: 0.82rem; margin: 4px 0 0; }}
  .lead-note {{ margin: 6px 0 10px; font-weight: 600; color: #0f172a; }}
  .smd-bar-track {{
    width: 100%;
    min-width: 90px;
    height: 10px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
  }}
  .smd-bar-fill {{ height: 100%; background: #0f766e; }}
  .smd-bar-warn {{ background: #dc2626; }}
  a {{ color: var(--accent); }}
  @media (max-width: 860px) {{
    .two-col {{ grid-template-columns: 1fr; }}
  }}
  @page {{
    size: A4;
    margin: 11mm 12mm;
  }}
  @media print {{
    * {{
      -webkit-print-color-adjust: exact !important;
      print-color-adjust: exact !important;
    }}
    body {{ background: #ffffff; font-size: 9.5pt; line-height: 1.45; }}
    main.dossier-sheet {{
      max-width: none;
      margin: 0;
      padding: 0;
      border: 0;
      box-shadow: none;
    }}
    h1 {{ font-size: 14pt; }}
    h2.chapter-title {{
      font-size: 11pt;
      margin-top: 14px;
      break-after: avoid;
      page-break-after: avoid;
    }}
    .two-col {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }}
    .red-alert-banner, .warn-box, .blocked-panel, .neutral-status-card, .subcard, figure.chart-card, .attribution-card {{
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    table {{ font-size: 8pt; }}
    th, td {{ padding: 4px 5px; }}
    svg.inline-svg {{ max-width: 100% !important; height: auto !important; }}
  }}
</style>
</head>
<body>
<main class="dossier-sheet">
  {"".join(top_banners)}

  <header class="dossier-header">
    <div class="badges">
      <span class="badge {mode_cls}">{_esc(source_mode)} · {_esc(sec['mode_badge'])}</span>
      <span class="badge badge-schema">契约: {_esc(schema)} ({_esc(sec['protocol_version'])})</span>
      <span class="badge badge-schema">设计: {_esc(design_mode)}</span>
      {gate_badge_html}
    </div>
    <h1>目标试验模拟（TTE）一页式合并临床总报告：{_esc(sec['study_title'])}</h1>
    <p class="small-muted" style="margin:0">{_esc(sec['one_liner'])}</p>
  </header>

  <section class="boundary-banner" aria-label="非临床确证疗效证据边界声明">
    <strong>证据与隐私边界声明（<code>{_esc(source_mode)}</code>）</strong>：{_esc(sec['sim_label'])}。本文件为 100% 离线自包含确定性临床审阅总报告（零外部 CDN、零逐行患者个体记录 IPD），仅供目标试验模拟设计复核、组会讨论与方法学归档，<strong>绝不等同于随机对照临床试验（RCT）确证性临床疗效或安全性证据，不可直接作为临床处方决策依据</strong>。
  </section>

  {rct_box_html}

  <section id="chapter-1">
    <h2 class="chapter-title">第一章 · 目标试验 7 要素研究设计方案、纳排漏斗与均衡 Love Plot</h2>
    <h3>1.1 目标试验模拟（TTE）七要素设计对照表</h3>
    <table>
      <thead>
        <tr>
          <th style="width:21%">七要素维度</th>
          <th style="width:33%">理想目标随机试验框架</th>
          <th style="width:46%">本模拟方案确定性执行定义</th>
        </tr>
      </thead>
      <tbody>{seven_trs}</tbody>
    </table>
    {cov_table_html}
    <div class="two-col">
      {attrition_html}
      {love_svg_html}
    </div>
  </section>

  <section id="chapter-2">
    <h2 class="chapter-title">第二章 · 面向临床专家的三阶去偏对比梯队与加权累计发生率（CIF）曲线</h2>
    {chapter2_html}
  </section>

  {subgroup_html}

  <section id="chapter-3">
    <h2 class="chapter-title">第三章 · 目标 RCT 公开结果对标与阴性对照（NCO）残余混杂体检卡</h2>
    {chapter3_html}
  </section>

  <section id="chapter-4">
    <h2 class="chapter-title">第四章 · 可复现性审计收据与产物 SHA-256 清单</h2>
    <div class="two-col">
      <div class="subcard">
        <h3>4.1 运行溯源与密码学收据</h3>
        <table>
          <tbody>
            <tr><th style="width:36%">运行编号（<code>run_id</code>）</th><td><code>{_esc(run_id or "CLI 离线确定性运行包（无会话 run_id）")}</code></td></tr>
            <tr><th>规范化协议指纹（<code>protocol_sha256</code>）</th><td><code>{_esc(protocol_sha256)}</code></td></tr>
            {ing_sha_row}
            <tr><th>引擎代码提交（<code>code_commit</code>）</th><td><code>{_esc(eff_commit)}</code>（<code>dirty={_esc(str(bool(eff_dirty)).lower())}</code>）</td></tr>
            <tr><th>核心科学计算依赖摘要</th><td><code>python={_esc(eff_deps.get("python", "—"))}, emulatrx_tte={_esc(eff_deps.get("emulatrx_tte", "—"))}, {_esc(deps_summary)}</code></td></tr>
          </tbody>
        </table>
      </div>
      <div class="subcard">
        <h3>4.2 因果识别四大核心假设与红线锁</h3>
        <ul style="margin:4px 0 8px;padding-left:18px;font-size:0.83rem">{assump_lis}</ul>
        <h4>模式声明红线</h4>
        <ul style="margin:4px 0 0;padding-left:18px;font-size:0.81rem">{claims_lis}</ul>
      </div>
    </div>
    <h3>4.3 本次运行关联聚合产物 SHA-256 校验清单（本总报告自身哈希登记于根级 <code>run_manifest.json</code>）</h3>
    <table>
      <thead><tr><th style="width:38%">聚合产物相对路径</th><th>SHA-256 校验指纹</th></tr></thead>
      <tbody>{sha_trs}</tbody>
    </table>
  </section>
</main>
</body>
</html>
"""
    html_bytes = html_doc.encode("utf-8")
    return {
        "schema": schema,
        "design_mode": design_mode,
        "source_mode": source_mode,
        "study_title": str(normalized["study_title"]),
        "protocol_sha256": protocol_sha256,
        "gate_status": eff_gate_status,
        "gate_passed": gate_passed,
        "nco_alert": nco_alert,
        "benchmarked": benchmark_result is not None,
        "html": html_doc,
        "html_sha256": sha256_bytes(html_bytes),
    }


def _assert_contained_in_dir(base_dir: Path, candidate: Path) -> Path:
    resolved_base = base_dir.resolve()
    if os.path.islink(base_dir):
        raise ContractError("PATH_TRAVERSAL_BLOCKED", f"Run directory must not be a symlink: {base_dir}")
    walk_root = base_dir
    try:
        rel = candidate.relative_to(base_dir)
    except ValueError:
        try:
            rel = candidate.relative_to(resolved_base)
            walk_root = resolved_base
        except ValueError as exc:
            raise ContractError("PATH_TRAVERSAL_BLOCKED", f"Artifact escaped run directory: {candidate}") from exc
    cursor = walk_root
    for part in rel.parts:
        if part in ("", ".", ".."):
            raise ContractError("PATH_TRAVERSAL_BLOCKED", f"Unsafe relative path inside run directory: {rel}")
        cursor = cursor / part
        if os.path.islink(cursor):
            raise ContractError("PATH_TRAVERSAL_BLOCKED", f"Symlink blocked inside run directory: {rel}")
    resolved_cand = candidate.resolve()
    try:
        resolved_cand.relative_to(resolved_base)
    except ValueError as exc:
        raise ContractError("PATH_TRAVERSAL_BLOCKED", f"Artifact escaped run directory: {candidate}") from exc
    return resolved_cand


def _first_existing_file(base_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        cand = base_dir / rel
        if os.path.lexists(cand):
            resolved = _assert_contained_in_dir(base_dir, cand)
            if resolved.is_file():
                return resolved
    return None


def _read_csv_dict_rows(path: Path | None, *, limit: int = 100) -> list[dict[str, str]]:
    if path is None or not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        out: list[dict[str, str]] = []
        for idx, row in enumerate(reader):
            if idx >= limit:
                break
            out.append(dict(row))
        return out


def _load_curves_from_run_dir(
    run_dir: Path,
    *,
    schema: str,
    normalized_protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    if schema == "tte-ccw-v1":
        gp = normalized_protocol["grace_period_spec"]
        grace_d = _fmt_num(gp["grace_period_days"])
        ccw_csv = _first_existing_file(run_dir, ("curves/ccw_cif_curves.csv", "cif_curves.csv"))
        rows = _read_csv_dict_rows(ccw_csv, limit=500)
        if not rows:
            return []
        s0_pts = []
        s1_pts = []
        for r in rows:
            t_v = _finite_float(r.get("time_day"))
            c0 = _finite_float(r.get("strategy_0_cif_event1"))
            c1 = _finite_float(r.get("strategy_1_cif_event1"))
            if t_v is not None and c0 is not None:
                s0_pts.append({"t": t_v, "cif1": c0})
            if t_v is not None and c1 is not None:
                s1_pts.append({"t": t_v, "cif1": c1})
        return [
            {"arm_id": "strategy_0", "label": "策略 0：始终未启动治疗 (对照)", "color": "#b45309", "points": s0_pts},
            {"arm_id": "strategy_1", "label": f"策略 1：宽限期 ≤{grace_d}d 启动 (干预)", "color": "#0f766e", "points": s1_pts},
        ]

    arm_labels = {
        str(s["id"]): f"{s['label']} ({s['id']})"
        for s in normalized_protocol.get("treatment_strategies") or []
        if isinstance(s, dict) and "id" in s
    }
    arm_order = [str(s["id"]) for s in normalized_protocol.get("treatment_strategies") or [] if isinstance(s, dict) and "id" in s]

    for rel_dir in ("curves", "bundle/curves", "estimates/curves"):
        cdir = run_dir / rel_dir
        if os.path.lexists(cdir):
            resolved_dir = _assert_contained_in_dir(run_dir, cdir)
            if resolved_dir.is_dir():
                by_arm: dict[str, list[dict[str, float]]] = {}
                for cfile in sorted(resolved_dir.glob("*.csv")):
                    if os.path.islink(cfile) or not cfile.is_file():
                        continue
                    _assert_contained_in_dir(run_dir, cfile)
                    crows = _read_csv_dict_rows(cfile, limit=2000)
                    if not crows:
                        continue
                    aid = str(crows[0].get("treatment_arm") or cfile.stem.replace("cif_", ""))
                    pts = [
                        {"t": float(r["time_day"]), "cif1": float(r["cif_primary"])}
                        for r in crows
                        if _finite_float(r.get("time_day")) is not None and _finite_float(r.get("cif_primary")) is not None
                    ]
                    if pts and aid not in by_arm:
                        by_arm[aid] = pts
                if by_arm:
                    ordered_ids = [a for a in arm_order if a in by_arm] + [a for a in sorted(by_arm) if a not in arm_order]
                    return [
                        {
                            "arm_id": aid,
                            "label": arm_labels.get(aid, aid),
                            "color": "#b45309" if idx == 0 else "#0f766e",
                            "points": by_arm[aid],
                        }
                        for idx, aid in enumerate(ordered_ids)
                    ]

    combined = _first_existing_file(run_dir, ("cif_curves.csv",))
    if combined is not None:
        crows = _read_csv_dict_rows(combined, limit=4000)
        by_arm = {}
        for r in crows:
            aid = str(r.get("treatment_arm") or "")
            if not aid:
                continue
            if _finite_float(r.get("time_day")) is not None and _finite_float(r.get("cif_primary")) is not None:
                by_arm.setdefault(aid, []).append({"t": float(r["time_day"]), "cif1": float(r["cif_primary"])})
        if by_arm:
            ordered_ids = [a for a in arm_order if a in by_arm] + [a for a in sorted(by_arm) if a not in arm_order]
            return [
                {
                    "arm_id": aid,
                    "label": arm_labels.get(aid, aid),
                    "color": "#b45309" if idx == 0 else "#0f766e",
                    "points": by_arm[aid],
                }
                for idx, aid in enumerate(ordered_ids)
            ]
    return []


def render_executive_dossier_from_run_dir(
    run_dir: Path,
    *,
    benchmark_result: dict[str, Any] | None = None,
    confirm_arm_mismatch: bool | None = None,
    confirm_protocol_mismatch: bool | None = None,
    status_override: dict[str, Any] | None = None,
    require_protocol: bool = True,
) -> dict[str, Any] | None:
    """Inspect a completed or gate-blocked run directory (CLI flat bundle or TTERunner layout) and render the dossier."""
    assert_executive_dossier_enabled()
    if os.path.islink(run_dir) or not run_dir.is_dir():
        raise ContractError("RUN_DIR_NOT_FOUND", f"Run directory does not exist or is a symlink: {run_dir}")

    proto_file = _first_existing_file(
        run_dir,
        (
            "normalized_protocol.json",
            "bundle/normalized_protocol.json",
            "protocol_check/normalized_protocol.json",
            "protocol.json",
        ),
    )
    if proto_file is None:
        if not require_protocol:
            return None
        raise ContractError("MISSING_PROTOCOL_IN_RUN_DIR", f"No normalized_protocol.json or protocol.json found in {run_dir}")

    _, proto_obj = read_strict_json(proto_file, max_bytes=256 * 1024, io_error_code="PROTOCOL_IO_ERROR")

    status_file = _first_existing_file(run_dir, ("status.json",))
    status_obj: dict[str, Any] = {}
    if status_file is not None:
        _, status_obj = read_strict_json(status_file, max_bytes=256 * 1024, io_error_code="STATUS_IO_ERROR")
    if isinstance(status_override, dict):
        status_obj = {**status_obj, **status_override}

    eff_confirm_arm = (
        bool(confirm_arm_mismatch)
        if confirm_arm_mismatch is not None
        else bool(status_obj.get("confirm_arm_mismatch") is True)
    )
    eff_confirm_proto = (
        bool(confirm_protocol_mismatch)
        if confirm_protocol_mismatch is not None
        else bool(status_obj.get("confirm_protocol_mismatch") is True)
    )

    ingest_file = _first_existing_file(run_dir, ("ingest_manifest.json", "bundle/ingest_manifest.json"))
    ingest_obj = read_strict_json(ingest_file, max_bytes=512 * 1024)[1] if ingest_file is not None else None

    rct_file = _first_existing_file(run_dir, ("target_rct.json",))
    rct_obj = read_strict_json(rct_file, max_bytes=512 * 1024)[1] if rct_file is not None else None

    diag_file = _first_existing_file(
        run_dir,
        (
            "ccw_diagnostics.json",
            "diagnostics_summary.json",
            "bundle/diagnostics_summary.json",
            "diagnostics/diagnostics_summary.json",
        ),
    )
    diag_obj = read_strict_json(diag_file, max_bytes=1024 * 1024)[1] if diag_file is not None else None

    ccw_attr_file = _first_existing_file(run_dir, ("ccw_attrition.json",))
    ccw_attr_obj = read_strict_json(ccw_attr_file, max_bytes=512 * 1024)[1] if ccw_attr_file is not None else None

    attr_rows: list[dict[str, Any]] = []
    for prefix_attr in ("ingest_attrition.csv", "bundle/ingest_attrition.csv", "screen/eligibility_attrition.csv"):
        f_pre = _first_existing_file(run_dir, (prefix_attr,))
        if f_pre is not None:
            attr_rows.extend(_read_csv_dict_rows(f_pre, limit=50))
            break
    f_diag_attr = _first_existing_file(
        run_dir,
        ("attrition_table.csv", "bundle/attrition_table.csv", "diagnostics/attrition_table.csv"),
    )
    for row in _read_csv_dict_rows(f_diag_attr, limit=50):
        if attr_rows and row.get("step_id") == "initial_cohort":
            continue
        attr_rows.append(row)

    bal_file = _first_existing_file(
        run_dir,
        (
            "balance_post_grace.csv",
            "balance_diagnostics.csv",
            "bundle/balance_diagnostics.csv",
            "diagnostics/balance_diagnostics.csv",
        ),
    )
    bal_rows = _read_csv_dict_rows(bal_file, limit=100)

    est_file = _first_existing_file(
        run_dir,
        (
            "ccw_estimates.json",
            "estimates.json",
            "bundle/estimates.json",
            "estimates/estimates.json",
        ),
    )
    est_obj = read_strict_json(est_file, max_bytes=2 * 1024 * 1024)[1] if est_file is not None else None
    subgroup_file = _first_existing_file(run_dir, ("subgroup_hte.json", "bundle/subgroup_hte.json"))
    subgroup_obj = (
        read_strict_json(subgroup_file, max_bytes=2 * 1024 * 1024)[1]
        if subgroup_file is not None else None
    )
    misclassification_file = _first_existing_file(run_dir, ("misclassification_qba.json",))
    misclassification_obj = (
        read_strict_json(misclassification_file, max_bytes=20 * 1024 * 1024)[1]
        if misclassification_file is not None else None
    )

    eff_benchmark = benchmark_result
    if eff_benchmark is None:
        bench_file = _first_existing_file(run_dir, ("benchmark_result.json", "benchmark_report.json"))
        if bench_file is not None:
            _, eff_benchmark = read_strict_json(bench_file, max_bytes=2 * 1024 * 1024, io_error_code="BENCHMARK_IO_ERROR")
    from .nce_era_guard import is_nce_era_enabled
    if not is_nce_era_enabled() and isinstance(eff_benchmark, dict):
        eff_benchmark = dict(eff_benchmark)
        eff_benchmark.pop("nce_era_guard", None)
        eff_benchmark.pop("nce_era_alert_preserved", None)
    nce_file = _first_existing_file(run_dir, ("nce_era_guard.json",)) if is_nce_era_enabled() else None
    if nce_file is not None:
        from .nce_era_guard import merge_nce_era_receipt
        _, nce_receipt = read_strict_json(nce_file, max_bytes=2 * 1024 * 1024, io_error_code="NCE_ERA_IO_ERROR")
        eff_benchmark = merge_nce_era_receipt(
            dict(eff_benchmark) if isinstance(eff_benchmark, dict) else {"status": "nce_era_only", "ipd_used": False},
            nce_receipt,
        )

    man_file = _first_existing_file(run_dir, ("run_manifest.json", "preview_manifest.json", "bundle/run_manifest.json"))
    man_obj = read_strict_json(man_file, max_bytes=512 * 1024)[1] if man_file is not None else {}

    gate_status = _pick_scalar_text(
        (status_obj.get("gate_status"), "status.gate_status"),
        (man_obj.get("gate_status"), "run_manifest.gate_status"),
        ((diag_obj or {}).get("gate_status") if isinstance(diag_obj, dict) else None, "diagnostics.gate_status"),
        fallback="",
    )

    tip_contour_obj: dict[str, Any] | None = None
    from .tipping_point import (
        _attach_benchmarks_to_contour,
        _benchmark_outcome_metadata,
        estimate_run_dir_covariate_benchmarks,
        extract_tipping_contour_from_estimates,
        is_tipping_contour_enabled,
    )

    gate_passed_hint, _, _ = _detect_gate_passed(
        gate_status=gate_status or None,
        diagnostics=diag_obj,
        estimates=est_obj,
    )
    if gate_passed_hint and is_tipping_contour_enabled() and isinstance(est_obj, dict):
        tip_file = _first_existing_file(run_dir, ("tipping_point_contour.json", "bundle/tipping_point_contour.json"))
        if tip_file is not None:
            _, loaded_tip = read_strict_json(tip_file, max_bytes=2 * 1024 * 1024, io_error_code="TIPPING_IO_ERROR")
            if isinstance(loaded_tip, dict):
                tip_contour_obj = loaded_tip
        if tip_contour_obj is None:
            cand_tip = extract_tipping_contour_from_estimates(est_obj, strict=False)
            if cand_tip is not None:
                if (
                    not cand_tip.get("measured_covariate_benchmarks_included")
                    and not cand_tip.get("skipped_covariates")
                    and not cand_tip.get("benchmark_unavailable_reason")
                ):
                    domain = cand_tip.get("axis_domain") if isinstance(cand_tip.get("axis_domain"), dict) else {}
                    ax_max = float(domain.get("rr_ud_max") or 3.5)
                    b_res = estimate_run_dir_covariate_benchmarks(
                        run_dir,
                        horizon_days=cand_tip.get("horizon_days"),
                        contrast_label=cand_tip.get("contrast_label"),
                        axis_max=ax_max,
                    )
                    if b_res is not None:
                        _attach_benchmarks_to_contour(
                            cand_tip,
                            b_res["measured_covariate_benchmarks"],
                            b_res["skipped_covariates"],
                            outcome_metadata=_benchmark_outcome_metadata(b_res),
                        )
                tip_contour_obj = cand_tip
    schema_tmp, _, _, norm_proto_tmp = _normalize_any_protocol(proto_obj)
    curves = _load_curves_from_run_dir(run_dir, schema=schema_tmp, normalized_protocol=norm_proto_tmp)

    artifact_shas: dict[str, str] = {}
    for rel_cand in (*_AGGREGATE_AUDIT_ARTIFACTS, "frozen_design.json", "time_zero.svg"):
        f_cand = _first_existing_file(run_dir, (rel_cand,))
        if f_cand is not None:
            artifact_shas[rel_cand] = sha256_file(f_cand)
    resolved_run_dir = run_dir.resolve()
    for c_rel_dir in ("curves", "bundle/curves", "estimates/curves"):
        c_dir = run_dir / c_rel_dir
        if os.path.lexists(c_dir):
            res_cdir = _assert_contained_in_dir(run_dir, c_dir)
            if res_cdir.is_dir():
                for cf in sorted(res_cdir.glob("*.csv")):
                    if cf.is_file() and not os.path.islink(cf):
                        _assert_contained_in_dir(run_dir, cf)
                        rel_p = cf.resolve().relative_to(resolved_run_dir).as_posix()
                        artifact_shas[rel_p] = sha256_file(cf)

    run_id_val = _require_scalar_text(status_obj.get("run_id"), "status.run_id", default="").strip() or None
    code_commit = _require_scalar_text(man_obj.get("code_commit"), "run_manifest.code_commit", default="").strip() or None
    code_dirty = man_obj.get("code_dirty") if isinstance(man_obj.get("code_dirty"), bool) else None
    dep_versions = man_obj.get("dependency_versions") if isinstance(man_obj.get("dependency_versions"), dict) else None

    rendered = render_executive_dossier(
        proto_obj,
        run_id=run_id_val,
        gate_status=gate_status or None,
        ingest_manifest=ingest_obj,
        target_rct=rct_obj,
        diagnostics=diag_obj,
        attrition_rows=attr_rows,
        ccw_attrition=ccw_attr_obj,
        balance_rows=bal_rows,
        estimates=est_obj,
        curve_series=curves,
        benchmark_result=eff_benchmark,
        subgroup_hte=subgroup_obj,
        misclassification_qba=misclassification_obj,
        artifact_sha256_map=artifact_shas,
        code_commit=code_commit,
        code_dirty=code_dirty,
        dep_versions=dep_versions,
        confirm_arm_mismatch=eff_confirm_arm,
        confirm_protocol_mismatch=eff_confirm_proto,
        tipping_contour=tip_contour_obj,
    )
    freeze_file = _first_existing_file(run_dir, ("frozen_design.json",))
    if freeze_file is not None:
        from .design_freeze import design_note_html, frozen_digest

        _, freeze_receipt = read_strict_json(freeze_file, max_bytes=65536)
        if (not isinstance(freeze_receipt, dict) or
                frozen_digest(freeze_receipt.get("normalized_protocol"), freeze_receipt.get("design_declarations"))
                != freeze_receipt.get("frozen_protocol_sha256")):
            raise ContractError("DESIGN_STORE_INVALID", "run frozen design receipt failed integrity check")
        rendered["html"] = rendered["html"].replace(
            "</body>", design_note_html(freeze_receipt) + "\n</body>"
        )
    return rendered


def _atomic_write_file(dest: Path, raw_bytes: bytes) -> None:
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def attach_executive_dossier_to_bundle_dir(
    bundle_dir: Path,
    *,
    benchmark_result: dict[str, Any] | None = None,
    confirm_arm_mismatch: bool | None = None,
    confirm_protocol_mismatch: bool | None = None,
    status_override: dict[str, Any] | None = None,
    compact_manifests: bool = False,
) -> dict[str, Any] | None:
    """Render/refresh ``clinician_executive_dossier.html`` in ``bundle_dir`` and atomically update manifest SHA-256 maps."""
    if not is_executive_dossier_enabled():
        return None
    if os.path.islink(bundle_dir) or not bundle_dir.is_dir():
        return None

    rendered = render_executive_dossier_from_run_dir(
        bundle_dir,
        benchmark_result=benchmark_result,
        confirm_arm_mismatch=confirm_arm_mismatch,
        confirm_protocol_mismatch=confirm_protocol_mismatch,
        status_override=status_override,
        require_protocol=False,
    )
    if rendered is None:
        return None

    dest_html = _assert_contained_in_dir(bundle_dir, bundle_dir / EXECUTIVE_DOSSIER_FILENAME)
    _atomic_write_file(dest_html, rendered["html"].encode("utf-8"))
    new_sha = sha256_file(dest_html)

    def _encode_man(obj: dict[str, Any], *, force_compact: bool) -> bytes:
        if force_compact:
            return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        return json_bytes(obj)

    prev_man_path = bundle_dir / "preview_manifest.json"
    has_prev_man = os.path.lexists(prev_man_path) and not os.path.islink(prev_man_path) and prev_man_path.is_file()
    if has_prev_man:
        _assert_contained_in_dir(bundle_dir, prev_man_path)
        prev_man = json.loads(prev_man_path.read_text(encoding="utf-8"))
        prev_sha = dict(prev_man.get("output_sha256") or {})
        prev_sha[EXECUTIVE_DOSSIER_FILENAME] = new_sha
        prev_man["output_sha256"] = {k: prev_sha[k] for k in sorted(prev_sha)}
        _atomic_write_file(prev_man_path, _encode_man(prev_man, force_compact=True))

    run_man_path = bundle_dir / "run_manifest.json"
    if os.path.lexists(run_man_path) and not os.path.islink(run_man_path) and run_man_path.is_file():
        _assert_contained_in_dir(bundle_dir, run_man_path)
        run_man = json.loads(run_man_path.read_text(encoding="utf-8"))
        out_paths = list(run_man.get("output_paths") or [])
        out_sha = dict(run_man.get("output_sha256") or {})
        if EXECUTIVE_DOSSIER_FILENAME not in out_paths:
            out_paths.append(EXECUTIVE_DOSSIER_FILENAME)
        out_sha[EXECUTIVE_DOSSIER_FILENAME] = new_sha
        run_man["output_paths"] = sorted(out_paths)
        run_man["output_sha256"] = {k: out_sha[k] for k in sorted(out_sha)}
        _atomic_write_file(run_man_path, _encode_man(run_man, force_compact=compact_manifests or has_prev_man))

    return rendered


def export_clinical_summary_command(
    run_dir: Path,
    out_path: Path,
    *,
    benchmark_json_path: Path | None = None,
) -> dict[str, Any]:
    """CLI handler for ``export-clinical-summary`` / ``export-executive-dossier`` with non-overwrite atomic output."""
    assert_executive_dossier_enabled()
    check_destination(out_path)

    bench_obj: dict[str, Any] | None = None
    if benchmark_json_path is not None:
        _, bench_obj = read_strict_json(
            benchmark_json_path,
            max_bytes=2 * 1024 * 1024,
            io_error_code="BENCHMARK_IO_ERROR",
        )

    rendered = render_executive_dossier_from_run_dir(
        run_dir,
        benchmark_result=bench_obj,
        require_protocol=True,
    )
    assert rendered is not None
    html_bytes = rendered["html"].encode("utf-8")

    if out_path.suffix.lower() in (".html", ".htm"):
        tmp = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_bytes(html_bytes)
            if os.path.lexists(out_path):
                raise ContractError("OUTPUT_EXISTS", f"Destination already exists: {out_path}")
            os.replace(tmp, out_path)
        except ContractError:
            raise
        except OSError as exc:
            raise ContractError("OUTPUT_IO_ERROR", str(exc)) from exc
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        target_html_path = out_path
    else:
        commit, code_dirty = code_provenance()
        deps = dependency_versions()

        def _populate(stage: Path) -> None:
            (stage / EXECUTIVE_DOSSIER_FILENAME).write_bytes(html_bytes)
            manifest = {
                "status": "clinician_executive_dossier_exported",
                "activity": "tte_clinician_executive_dossier_export",
                "schema": rendered["schema"],
                "design_mode": rendered["design_mode"],
                "source_mode": rendered["source_mode"],
                "study_title": rendered["study_title"],
                "gate_status": rendered["gate_status"],
                "nco_alert": rendered["nco_alert"],
                "benchmarked": rendered["benchmarked"],
                "normalized_protocol_sha256": rendered["protocol_sha256"],
                "code_commit": commit,
                "code_dirty": code_dirty,
                "dependency_versions": deps,
                "output_paths": [EXECUTIVE_DOSSIER_FILENAME],
                "output_sha256": {EXECUTIVE_DOSSIER_FILENAME: sha256_file(stage / EXECUTIVE_DOSSIER_FILENAME)},
                "run_at_utc": utc_now_iso(),
            }
            (stage / "run_manifest.json").write_bytes(json_bytes(manifest))

        atomic_publish(out_path, _populate)
        target_html_path = out_path / EXECUTIVE_DOSSIER_FILENAME

    return {
        "status": "clinician_executive_dossier_exported",
        "schema": rendered["schema"],
        "design_mode": rendered["design_mode"],
        "source_mode": rendered["source_mode"],
        "study_title": rendered["study_title"],
        "gate_status": rendered["gate_status"],
        "nco_alert": rendered["nco_alert"],
        "benchmarked": rendered["benchmarked"],
        "protocol_sha256": rendered["protocol_sha256"],
        "html_sha256": rendered["html_sha256"],
        "output_path": str(out_path),
        "dossier_html_path": str(target_html_path),
    }


def validate_ltmle_executive_dossier_html(body: str) -> str:
    """Keep the LTMLE report and downloadable dossier on the same disclosure text."""
    required = ('LTMLE', 'g-formula', '有限样本', '不能单凭差值唯一归因', '不构成临床疗效或处方依据')
    if not isinstance(body, str) or any(term not in body for term in required):
        raise ContractError('INVALID_LTMLE_DOSSIER', 'INVALID_LTMLE_DOSSIER: mandatory methodology statement missing')
    return body
