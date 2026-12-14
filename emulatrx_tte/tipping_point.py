"""Model-free analytical Ding & VanderWeele (2016, 2017) 2D tipping-point contour matrix (EmulatRx-S1 Slice 1).

Scope & methodological invariants (S1-Slice 1 ONLY):
- Computes exact closed-form 2D unmeasured-confounding bounding-factor contours ``(RR_UD, RR_UY)``
  on the symmetric risk-ratio scale ``RR* >= 1`` (where ``RR* = RR_obs`` if ``RR_obs >= 1`` else ``1 / RR_obs``):
    ``BF(RR_UD, RR_UY) = (RR_UD * RR_UY) / (RR_UD + RR_UY - 1)``
    ``RR_UY(RR_UD; RR*) = RR* * (RR_UD - 1) / (RR_UD - RR*),   RR_UD > RR*``
- Verifies exact diagonal equivalence ``RR_UD = RR_UY = E = RR* + sqrt(RR* * (RR* - 1))`` against
  ``emulatrx_tte.evalue.compute_evalue`` (relative error ``< 1e-12``, strict contract ``< 1e-6``)
  without modifying ``emulatrx_tte/evalue.py``.
- Degenerate 95% CI & null handling:
  - When ``ci_low <= 1.0 <= ci_high``, sets ``ci_crosses_null = True``, ``evalue_ci_limit = 1.0``,
    ``rr_star_ci = 1.0``, ``ci_curve_points = []``, omits any misleading CI hyperbola from SVG, and
    prominently annotates that the 95% CI already crosses the null ``1.0`` (``CI E-value = 1.0``).
  - When ``rr == 1.0``, sets ``point_at_null = True``, ``evalue_point = 1.0``, ``point_curve_points = []``,
    and omits the point-estimate hyperbola.
- Fail-closed boundaries:
  - Rejects non-ratio scales (e.g., ``RD``), missing/non-positive/non-finite/boolean numbers, malformed CIs,
    and any payload carrying row-level patient records or subject identifiers (``ROW_LEVEL_DATA_PROHIBITED``).
  - Upstream diagnostic gate failure (``exit 3`` / ``gate_status == "blocked"``) renders ZERO tipping-point SVGs.
  - Strictly excludes S1-Slice 2 measured-covariate leave-one-out empirical benchmark coordinates
    (``measured_covariate_benchmarks_included = False``).
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
import os
import re
from typing import Any
import uuid

import numpy as np

from ._common import (
    ContractError,
    GateBlockedError,
    check_destination,
    is_strict_number,
    json_bytes,
    parse_strict_bool_env,
    read_strict_json,
    sha256_bytes,
    sha256_file,
)
from .evalue import compute_evalue


TIPPING_CONTOUR_ENV_FLAG = "EMULATRX_ENABLE_TIPPING_CONTOUR"
TIPPING_CONTOUR_JSON_FILENAME = "tipping_point_contour.json"
TIPPING_CONTOUR_SVG_FILENAME = "tipping_point_contour.svg"
TIPPING_CONTOUR_ARTIFACTS = frozenset(
    {
        TIPPING_CONTOUR_JSON_FILENAME,
        TIPPING_CONTOUR_SVG_FILENAME,
        f"bundle/{TIPPING_CONTOUR_JSON_FILENAME}",
        f"bundle/{TIPPING_CONTOUR_SVG_FILENAME}",
    }
)
TIPPING_CONTOUR_SCHEMA_VERSION = "tte-tipping-contour-v1"
TIPPING_CONTOUR_SLICE = "S1-Slice-1"

TIPPING_CONTOUR_DISCLAIMER_ZH = (
    "高 E-value 绝不证明不存在未测混杂，仅表示将当前观测比率关联推向无效线（RR = 1.0）所需的最小未测混杂关联强度数学下界，"
    "不构成真实临床因果疗效证据；当前仅输出无模型假设的纯解析 Ding & VanderWeele 二维临界翻转等高线（S1-Slice 1），"
    "不含已测协变量经验标尺。"
)

CI_CROSSES_NULL_NOTE_ZH = (
    "当前 95% 置信区间已包含无效值 1.0（统计上未排除空效应），无需额外未测混杂即可跨越无效线（CI E-value = 1.0）。"
)

POINT_AT_NULL_NOTE_ZH = (
    "当前观测点估计已位于无效线 RR = 1.0（点估计 E-value = 1.0），无需额外未测混杂偏倚因子即可解释为空效应。"
)

_ALLOWED_RATIO_MEASURES = {
    "RR_CIF": "RR_CIF",
    "RR": "RR",
    "RISK_RATIO": "RR",
}

_PROHIBITED_ROW_AND_ID_KEYS = frozenset(
    {
        "rows",
        "records",
        "patients",
        "ipd",
        "cohort_rows",
        "subject_rows",
        "subjects",
        "data_rows",
        "sample_cases",
        "person_period_rows",
        "individual_records",
        "patient_records",
        "raw_rows",
        "cohort_data",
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

_SAFE_SVG_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_MAX_SCAN_DEPTH = 36
_MAX_SCAN_NODES = 25_000
_MAX_SCAN_BYTES = 4 * 1024 * 1024
_MAX_LABEL_CHARS = 300


def is_tipping_contour_enabled(env: dict[str, str] | None = None) -> bool:
    """Return True unless ``EMULATRX_ENABLE_TIPPING_CONTOUR`` disables the feature (strict boolean parsing)."""
    return parse_strict_bool_env(TIPPING_CONTOUR_ENV_FLAG, default=True, env=env)


def assert_tipping_contour_enabled(env: dict[str, str] | None = None) -> None:
    """Fail closed with ``TIPPING_CONTOUR_FEATURE_DISABLED`` (CLI exit 2) when rollback switch is off."""
    try:
        enabled = is_tipping_contour_enabled(env=env)
    except RuntimeError as exc:
        raise ContractError("INVALID_TIPPING_ENV_FLAG", str(exc)) from exc
    if not enabled:
        raise ContractError(
            "TIPPING_CONTOUR_FEATURE_DISABLED",
            f"TIPPING_CONTOUR_FEATURE_DISABLED: 2D tipping-point contour sensitivity output is disabled via {TIPPING_CONTOUR_ENV_FLAG}=0.",
        )


def assert_no_tipping_row_level_data(obj: Any, *, context: str = "tipping_point") -> None:
    """Exhaustively reject any nested payload containing row-level patient arrays or subject identifiers."""
    visited_nodes = 0
    visited_bytes = 0
    root_ancestors: frozenset[int] = frozenset()
    stack: list[tuple[Any, str, int, frozenset[int]]] = [(obj, context, 0, root_ancestors)]

    while stack:
        cur, cur_ctx, depth, ancestors = stack.pop()
        if depth > _MAX_SCAN_DEPTH:
            raise ContractError(
                "TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED",
                f"TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED: '{cur_ctx}' exceeds maximum nesting depth ({_MAX_SCAN_DEPTH}).",
            )
        visited_nodes += 1
        if visited_nodes > _MAX_SCAN_NODES:
            raise ContractError(
                "TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED",
                f"TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum node count ({_MAX_SCAN_NODES}).",
            )

        if isinstance(cur, (str, bytes, bytearray)):
            raw_len = len(cur.encode("utf-8", errors="replace")) if isinstance(cur, str) else len(cur)
            visited_bytes += raw_len
            if visited_bytes > _MAX_SCAN_BYTES:
                raise ContractError(
                    "TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED",
                    f"TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum scan size ({_MAX_SCAN_BYTES} bytes).",
                )
            continue

        if isinstance(cur, dict):
            obj_id = id(cur)
            if obj_id in ancestors:
                raise ContractError(
                    "TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED",
                    f"TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED: cyclic container reference detected at '{cur_ctx}'.",
                )
            next_ancestors = ancestors | {obj_id}
            items = list(cur.items())
            for key, _val in items:
                key_s = str(key).strip()
                key_l = key_s.lower()
                visited_bytes += len(key_s.encode("utf-8", errors="replace"))
                if visited_bytes > _MAX_SCAN_BYTES:
                    raise ContractError(
                        "TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED",
                        f"TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED: '{context}' exceeds maximum scan size.",
                    )
                if key_l in _PROHIBITED_ROW_AND_ID_KEYS:
                    raise ContractError(
                        "ROW_LEVEL_DATA_PROHIBITED",
                        f"ROW_LEVEL_DATA_PROHIBITED: row-level patient or subject identifier field '{key_s}' in '{cur_ctx}' is strictly prohibited.",
                    )
            for key, val in reversed(items):
                key_s = str(key).strip()
                stack.append((val, f"{cur_ctx}.{key_s}", depth + 1, next_ancestors))
        elif isinstance(cur, (list, tuple, set, frozenset)):
            obj_id = id(cur)
            if obj_id in ancestors:
                raise ContractError(
                    "TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED",
                    f"TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED: cyclic sequence reference detected at '{cur_ctx}'.",
                )
            next_ancestors = ancestors | {obj_id}
            seq = list(cur)
            for idx in range(len(seq) - 1, -1, -1):
                stack.append((seq[idx], f"{cur_ctx}[{idx}]", depth + 1, next_ancestors))


def _safe_svg_color(color_value: Any, fallback: str = "#0f766e") -> str:
    """Accept ONLY strict #RGB or #RRGGBB hex literals; fail closed on url(...) or non-hex strings."""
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
            "INVALID_SVG_COLOR: external SVG paint servers (url(...)) and non-hex color strings are strictly prohibited.",
        )
    return cleaned.lower()


def _validate_scalar_str(name: str, value: Any, *, max_chars: int = _MAX_LABEL_CHARS) -> str:
    if not isinstance(value, str) or isinstance(value, bool):
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            f"INVALID_TIPPING_INPUT: '{name}' must be a scalar string, got {type(value).__name__}.",
        )
    cleaned = value.strip()
    if len(cleaned) > max_chars:
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            f"INVALID_TIPPING_INPUT: '{name}' exceeds maximum length of {max_chars} characters.",
        )
    return cleaned


def _esc(value: Any, field_name: str = "display_value") -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple, set, frozenset)):
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            f"INVALID_TIPPING_INPUT: display field '{field_name}' must be a scalar, got {type(value).__name__}.",
        )
    return html.escape(str(value), quote=True)


def _validate_positive_float(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ContractError("INVALID_TIPPING_INPUT", f"INVALID_TIPPING_INPUT: '{name}' cannot be a boolean")
    if isinstance(value, (np.floating, np.integer)):
        value = float(value)
    if not is_strict_number(value) or float(value) <= 0.0:
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            f"INVALID_TIPPING_INPUT: '{name}' must be a finite positive number (> 0)",
        )
    return float(value)


def ding_vanderweele_bounding_factor(rr_ud: float, rr_uy: float) -> float:
    """Compute Ding & VanderWeele (2016) 2D unmeasured-confounding bounding factor ``BF(RR_UD, RR_UY)``."""
    u = _validate_positive_float("rr_ud", rr_ud)
    v = _validate_positive_float("rr_uy", rr_uy)
    if u < 1.0 or v < 1.0:
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            "INVALID_TIPPING_INPUT: rr_ud and rr_uy must be >= 1.0 on the risk-ratio bounding scale",
        )
    if u == 1.0 or v == 1.0:
        return 1.0
    return float((u * v) / (u + v - 1.0))


def ding_vanderweele_hyperbola_rr_uy(rr_ud: float, rr_star: float) -> float:
    """Closed-form critical tipping contour ``RR_UY(RR_UD; RR*) = RR* * (RR_UD - 1) / (RR_UD - RR*)``."""
    u = _validate_positive_float("rr_ud", rr_ud)
    r_star = _validate_positive_float("rr_star", rr_star)
    if r_star <= 1.0:
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            "INVALID_TIPPING_INPUT: hyperbola closed-form requires rr_star > 1.0",
        )
    if u <= r_star:
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            f"INVALID_TIPPING_INPUT: rr_ud ({u}) must strictly exceed asymptote rr_star ({r_star})",
        )
    return float((r_star * (u - 1.0)) / (u - r_star))


def _analytical_evalue_from_rr_star(rr_star: float) -> float:
    if rr_star <= 1.0:
        return 1.0
    return float(rr_star + math.sqrt(rr_star * (rr_star - 1.0)))


def _choose_nice_axis_max(e_point: float, rr_star_point: float) -> float:
    if e_point <= 1.0:
        return 3.5
    raw_target = max(3.5, e_point * 1.85, rr_star_point * 2.15)
    if raw_target <= 6.0:
        step = 0.5
    elif raw_target <= 15.0:
        step = 1.0
    elif raw_target <= 30.0:
        step = 2.0
    elif raw_target <= 100.0:
        step = 5.0
    else:
        mag = 10.0 ** math.floor(math.log10(raw_target))
        step = mag / 2.0
    nice = math.ceil(raw_target / step) * step
    if nice <= e_point * 1.15:
        nice += step
    return float(round(nice, 6))


def _sample_hyperbola_points(
    rr_star: float,
    e_diag: float,
    axis_max: float,
    *,
    half_steps: int = 36,
) -> list[dict[str, float]]:
    """Sample symmetric exact points along ``BF(RR_UD, RR_UY) = RR*`` inside ``[1.0, axis_max]^2``."""
    if rr_star <= 1.0:
        return []
    # Exact RR_UD where RR_UY(RR_UD; rr_star) == axis_max
    rr_ud_min = (rr_star * (axis_max - 1.0)) / (axis_max - rr_star)
    delta_min = rr_ud_min - rr_star
    delta_diag = e_diag - rr_star
    if delta_min <= 0.0 or delta_diag <= delta_min:
        return [{"rr_ud": float(e_diag), "rr_uy": float(e_diag)}]

    log_lo = math.log(delta_min)
    log_mid = math.log(delta_diag)

    left_branch: list[tuple[float, float]] = []
    for i in range(half_steps):
        frac = i / float(half_steps)
        u = rr_star + math.exp(log_lo + frac * (log_mid - log_lo))
        if i == 0:
            u = rr_ud_min
        v = ding_vanderweele_hyperbola_rr_uy(u, rr_star)
        left_branch.append((u, v))

    points: list[dict[str, float]] = [{"rr_ud": u, "rr_uy": v} for u, v in left_branch]
    points.append({"rr_ud": float(e_diag), "rr_uy": float(e_diag)})

    for u_left, v_left in reversed(left_branch):
        u_right = v_left
        v_right = ding_vanderweele_hyperbola_rr_uy(u_right, rr_star)
        del u_left
        points.append({"rr_ud": u_right, "rr_uy": v_right})

    return points


def _check_context_gate(extra_context: dict[str, Any] | None) -> None:
    if not isinstance(extra_context, dict):
        return
    exit_code = extra_context.get("exit_code")
    gate_passed = extra_context.get("gate_passed")
    gate_status = str(extra_context.get("gate_status") or "").strip().lower()
    status = str(extra_context.get("status") or extra_context.get("state") or "").strip().lower()
    raw_failures = extra_context.get("gate_failures")
    failures = list(raw_failures) if isinstance(raw_failures, list) else None
    if (
        exit_code == 3
        or gate_passed is False
        or gate_status in ("blocked", "gate_blocked", "failed")
        or status in ("blocked", "gate_blocked", "estimate_gate_blocked")
        or "blocked" in status
        or (failures is not None and len(failures) > 0)
    ):
        raise GateBlockedError(
            "TIPPING_CONTOUR_GATE_BLOCKED",
            "Upstream diagnostic balance/overlap/positivity gate is blocked (exit 3); 2D tipping-point contour rendering is suppressed fail-closed.",
            gate_failures=failures,
        )


def compute_tipping_point_contour(
    rr: Any,
    *,
    ci_low: Any = None,
    ci_high: Any = None,
    measure: str = "RR_CIF",
    measure_label: str | None = None,
    horizon_days: Any = None,
    contrast_label: str | None = None,
    extra_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute pure analytical Ding & VanderWeele (2016) 2D tipping-point contour data (S1-Slice 1)."""
    assert_tipping_contour_enabled()
    assert_no_tipping_row_level_data(
        {
            "rr": rr,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "measure": measure,
            "measure_label": measure_label,
            "horizon_days": horizon_days,
            "contrast_label": contrast_label,
            "extra_context": extra_context,
        },
        context="compute_tipping_point_contour",
    )
    if extra_context is not None and not isinstance(extra_context, dict):
        raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: extra_context must be a dict when provided")
    _check_context_gate(extra_context)

    if not isinstance(measure, str) or isinstance(measure, bool):
        raise ContractError("UNSUPPORTED_TIPPING_MEASURE", "UNSUPPORTED_TIPPING_MEASURE: measure must be a ratio measure string")
    measure_key = measure.strip().upper()
    if measure_key not in _ALLOWED_RATIO_MEASURES:
        raise ContractError(
            "UNSUPPORTED_TIPPING_MEASURE",
            f"UNSUPPORTED_TIPPING_MEASURE: '{measure}' is not a supported positive risk-ratio measure "
            "(allowed: 'RR_CIF', 'RR'; risk differences 'RD' and non-ratio scales cannot be passed to Ding & VanderWeele tipping contours).",
        )
    norm_measure = _ALLOWED_RATIO_MEASURES[measure_key]

    if rr is None:
        raise ContractError(
            "MISSING_RATIO_ESTIMATE",
            "MISSING_RATIO_ESTIMATE: observed risk-ratio estimate (rr / rr_cif) is missing or null.",
        )
    rr_f = _validate_positive_float("rr", rr)

    if (ci_low is None) != (ci_high is None):
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            "INVALID_TIPPING_INPUT: ci_low and ci_high must both be provided together or both omitted.",
        )
    lo_f: float | None = None
    hi_f: float | None = None
    if ci_low is not None and ci_high is not None:
        lo_f = _validate_positive_float("ci_low", ci_low)
        hi_f = _validate_positive_float("ci_high", ci_high)
        if lo_f > hi_f:
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                f"INVALID_TIPPING_INPUT: ci_low ({lo_f}) cannot exceed ci_high ({hi_f}).",
            )
        if not (lo_f <= rr_f <= hi_f):
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                f"INVALID_TIPPING_INPUT: observed rr ({rr_f}) must lie within [ci_low, ci_high] ([{lo_f}, {hi_f}]).",
            )

    horizon_f: float | None = None
    if horizon_days is not None:
        horizon_f = _validate_positive_float("horizon_days", horizon_days)

    eff_measure_label = (
        _validate_scalar_str("measure_label", measure_label)
        if measure_label is not None
        else (f"{norm_measure} ({horizon_f:g}d)" if horizon_f is not None else norm_measure)
    )
    if not eff_measure_label:
        eff_measure_label = norm_measure

    eff_contrast_label = (
        _validate_scalar_str("contrast_label", contrast_label)
        if contrast_label is not None
        else None
    )

    # Read-only scalar cross-verification against frozen emulatrx_tte/evalue.py
    evalue_scalar = compute_evalue(
        rr_f,
        ci_lower=lo_f,
        ci_upper=hi_f,
        measure_type=norm_measure,
        has_competing_risks=(norm_measure == "RR_CIF"),
    )

    point_at_null = rr_f == 1.0
    if point_at_null:
        effect_direction = "null"
        rr_star_point = 1.0
    elif rr_f < 1.0:
        effect_direction = "protective"
        rr_star_point = 1.0 / rr_f
    else:
        effect_direction = "elevated_risk"
        rr_star_point = rr_f

    evalue_point = _analytical_evalue_from_rr_star(rr_star_point)
    ref_point_ev = float(evalue_scalar["point_estimate"])
    rel_err_point = abs(evalue_point - ref_point_ev) / max(ref_point_ev, 1.0)

    ci_crosses_null: bool | None = None
    ci_bound_near_null: float | None = None
    rr_star_ci: float | None = None
    evalue_ci_limit: float | None = None
    ci_status = "not_provided"
    rel_err_ci = 0.0

    if lo_f is not None and hi_f is not None:
        if lo_f <= 1.0 <= hi_f:
            ci_status = "crosses_null"
            ci_crosses_null = True
            ci_bound_near_null = 1.0
            rr_star_ci = 1.0
            evalue_ci_limit = 1.0
            ci_status_note_zh = CI_CROSSES_NULL_NOTE_ZH
        elif hi_f < 1.0:
            ci_status = "bounded_away_from_null"
            ci_crosses_null = False
            ci_bound_near_null = hi_f
            rr_star_ci = 1.0 / hi_f
            evalue_ci_limit = _analytical_evalue_from_rr_star(rr_star_ci)
            ci_status_note_zh = (
                f"95% 置信区间整体位于无效线 1.0 以下（最近无效线界限 ci_high = {hi_f:.4f}，"
                f"对称折算 RR*_CI = {rr_star_ci:.4f}，对角线 CI E-value = {evalue_ci_limit:.4f}）。"
            )
        else:
            ci_status = "bounded_away_from_null"
            ci_crosses_null = False
            ci_bound_near_null = lo_f
            rr_star_ci = lo_f
            evalue_ci_limit = _analytical_evalue_from_rr_star(rr_star_ci)
            ci_status_note_zh = (
                f"95% 置信区间整体位于无效线 1.0 以上（最近无效线界限 ci_low = {lo_f:.4f}，"
                f"对称折算 RR*_CI = {rr_star_ci:.4f}，对角线 CI E-value = {evalue_ci_limit:.4f}）。"
            )
        ref_ci_ev = float(evalue_scalar["ci_limit_closer_to_null"])
        rel_err_ci = abs(evalue_ci_limit - ref_ci_ev) / max(ref_ci_ev, 1.0)
    else:
        ci_status_note_zh = "本次调用未提供 95% 置信区间上下界，仅绘制点估计临界翻转等高线。"

    max_rel_err = float(max(rel_err_point, rel_err_ci))
    if max_rel_err >= 1e-6:
        raise ContractError(
            "EVALUE_DIAGONAL_MISMATCH",
            f"EVALUE_DIAGONAL_MISMATCH: diagonal analytical solution diverged from emulatrx_tte.evalue (rel_err={max_rel_err:.3e}).",
        )

    axis_max = _choose_nice_axis_max(evalue_point, rr_star_point)
    point_curve_points = (
        []
        if point_at_null
        else _sample_hyperbola_points(rr_star_point, evalue_point, axis_max)
    )
    ci_curve_points = (
        []
        if (ci_crosses_null is not False or rr_star_ci is None or evalue_ci_limit is None)
        else _sample_hyperbola_points(rr_star_ci, evalue_ci_limit, axis_max)
    )

    bf_max_abs_err = 0.0
    for pt in point_curve_points:
        bf_val = ding_vanderweele_bounding_factor(pt["rr_ud"], pt["rr_uy"])
        bf_max_abs_err = max(bf_max_abs_err, abs(bf_val - rr_star_point))
    if rr_star_ci is not None and ci_crosses_null is False:
        for pt in ci_curve_points:
            bf_val = ding_vanderweele_bounding_factor(pt["rr_ud"], pt["rr_uy"])
            bf_max_abs_err = max(bf_max_abs_err, abs(bf_val - rr_star_ci))
    if bf_max_abs_err >= 1e-9:
        raise ContractError(
            "BOUNDING_FACTOR_CONTOUR_MISMATCH",
            f"BOUNDING_FACTOR_CONTOUR_MISMATCH: contour sample point violated BF(RR_UD, RR_UY) == RR* (max_abs_err={bf_max_abs_err:.3e}).",
        )

    point_status_note_zh = (
        POINT_AT_NULL_NOTE_ZH
        if point_at_null
        else (
            f"观测比率点估计 RR_obs = {rr_f:.4f}（对称尺度 RR* = {rr_star_point:.4f}），"
            f"对角线对称临界点 RR_UD = RR_UY = {evalue_point:.4f}。"
        )
    )

    return {
        "schema_version": TIPPING_CONTOUR_SCHEMA_VERSION,
        "slice": TIPPING_CONTOUR_SLICE,
        "method": "ding_vanderweele_2016_analytical_bounding_factor",
        "measure": norm_measure,
        "measure_label": eff_measure_label,
        "contrast_label": eff_contrast_label,
        "horizon_days": horizon_f,
        "effect_direction": effect_direction,
        "point_at_null": point_at_null,
        "rr_observed": rr_f,
        "ci_low": lo_f,
        "ci_high": hi_f,
        "raw_ci_low": lo_f,
        "raw_ci_high": hi_f,
        "ci_status": ci_status,
        "rr_star_point": rr_star_point,
        "evalue_point": evalue_point,
        "ci_crosses_null": ci_crosses_null,
        "ci_bound_near_null": ci_bound_near_null,
        "rr_star_ci": rr_star_ci,
        "evalue_ci_limit": evalue_ci_limit,
        "diagonal_equivalence_max_rel_error": max_rel_err,
        "bounding_factor_identity_max_abs_error": float(bf_max_abs_err),
        "measured_covariate_benchmarks_included": False,
        "point_status_note_zh": point_status_note_zh,
        "ci_status_note_zh": ci_status_note_zh,
        "disclaimer": TIPPING_CONTOUR_DISCLAIMER_ZH,
        "artifacts": {
            "contour_json": TIPPING_CONTOUR_JSON_FILENAME,
            "contour_svg": TIPPING_CONTOUR_SVG_FILENAME,
        },
        "axis_domain": {
            "rr_ud_min": 1.0,
            "rr_ud_max": axis_max,
            "rr_uy_min": 1.0,
            "rr_uy_max": axis_max,
        },
        "asymptotes": {
            "point_rr_star": None if point_at_null else rr_star_point,
            "ci_rr_star": rr_star_ci if (ci_crosses_null is False and rr_star_ci is not None) else None,
        },
        "diagonal_anchors": {
            "point": {
                "rr_ud": evalue_point,
                "rr_uy": evalue_point,
                "drawn": not point_at_null,
            },
            "ci_limit": (
                None
                if evalue_ci_limit is None
                else {
                    "rr_ud": evalue_ci_limit,
                    "rr_uy": evalue_ci_limit,
                    "drawn": bool(ci_crosses_null is False),
                }
            ),
        },
        "point_curve_points": point_curve_points,
        "ci_curve_points": ci_curve_points,
    }


def build_tipping_sensitivity_summary(contour: dict[str, Any]) -> dict[str, Any]:
    """Extract compact, backward-compatible ``tipping_point_sensitivity`` metadata (zero inline SVG bloat)."""
    assert_no_tipping_row_level_data(contour, context="build_tipping_sensitivity_summary")
    summary: dict[str, Any] = {
        "schema_version": str(contour.get("schema_version") or TIPPING_CONTOUR_SCHEMA_VERSION),
        "slice": TIPPING_CONTOUR_SLICE,
        "method": str(contour.get("method") or "ding_vanderweele_2016_analytical_bounding_factor"),
        "measure": contour.get("measure"),
        "measure_label": contour.get("measure_label"),
        "horizon_days": contour.get("horizon_days"),
        "effect_direction": contour.get("effect_direction"),
        "point_at_null": bool(contour.get("point_at_null")),
        "rr_observed": contour.get("rr_observed"),
        "ci_low": contour.get("ci_low"),
        "ci_high": contour.get("ci_high"),
        "raw_ci_low": contour.get("raw_ci_low"),
        "raw_ci_high": contour.get("raw_ci_high"),
        "ci_status": str(contour.get("ci_status") or ("not_provided" if contour.get("ci_low") is None else "bounded_away_from_null")),
        "rr_star_point": contour.get("rr_star_point"),
        "evalue_point": contour.get("evalue_point"),
        "ci_crosses_null": contour.get("ci_crosses_null"),
        "ci_bound_near_null": contour.get("ci_bound_near_null"),
        "rr_star_ci": contour.get("rr_star_ci"),
        "evalue_ci_limit": contour.get("evalue_ci_limit"),
        "diagonal_equivalence_max_rel_error": contour.get("diagonal_equivalence_max_rel_error"),
        "bounding_factor_identity_max_abs_error": contour.get("bounding_factor_identity_max_abs_error"),
        "measured_covariate_benchmarks_included": False,
        "ci_status_note_zh": contour.get("ci_status_note_zh"),
        "disclaimer": str(contour.get("disclaimer") or TIPPING_CONTOUR_DISCLAIMER_ZH),
        "artifacts": {
            "contour_json": TIPPING_CONTOUR_JSON_FILENAME,
            "contour_svg": TIPPING_CONTOUR_SVG_FILENAME,
        },
        "contour_json_artifact": TIPPING_CONTOUR_JSON_FILENAME,
        "contour_svg_artifact": TIPPING_CONTOUR_SVG_FILENAME,
    }
    if isinstance(contour.get("horizon_summaries"), list):
        summary["horizon_summaries"] = contour["horizon_summaries"]
    return summary


def render_tipping_point_contour_svg(
    contour: dict[str, Any],
    *,
    palette: dict[str, str] | None = None,
    include_xmlns: bool = True,
) -> str:
    """Deterministically render an offline, XSS-safe, print-ready inline ``<svg>`` for ``(RR_UD, RR_UY)``."""
    assert_tipping_contour_enabled()
    assert_no_tipping_row_level_data(contour, context="render_tipping_point_contour_svg")
    if not isinstance(contour, dict):
        raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: contour must be a dict")
    if palette is not None and not isinstance(palette, dict):
        raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: palette must be a dict when provided")

    pal = palette or {}
    c_bg = _safe_svg_color(pal.get("background"), "#ffffff")
    c_panel = _safe_svg_color(pal.get("panel"), "#f8fafc")
    c_border = _safe_svg_color(pal.get("border"), "#cbd5e1")
    c_grid = _safe_svg_color(pal.get("grid"), "#e2e8f0")
    c_axis = _safe_svg_color(pal.get("axis"), "#334155")
    c_ink = _safe_svg_color(pal.get("ink"), "#0f172a")
    c_muted = _safe_svg_color(pal.get("muted"), "#475569")
    c_point = _safe_svg_color(pal.get("point_curve"), "#0f766e")
    c_point_dark = _safe_svg_color(pal.get("point_anchor"), "#115e59")
    c_ci = _safe_svg_color(pal.get("ci_curve"), "#d97706")
    c_ci_dark = _safe_svg_color(pal.get("ci_anchor"), "#b45309")
    c_zone = _safe_svg_color(pal.get("tipping_zone"), "#ccfbf1")
    c_warn_bg = _safe_svg_color(pal.get("warn_bg"), "#fffbeb")
    c_warn_border = _safe_svg_color(pal.get("warn_border"), "#d97706")
    c_warn_ink = _safe_svg_color(pal.get("warn_ink"), "#92400e")

    domain = contour.get("axis_domain") if isinstance(contour.get("axis_domain"), dict) else {}
    axis_min = 1.0
    axis_max = float(domain.get("rr_ud_max") or 3.5)
    if not math.isfinite(axis_max) or axis_max <= 1.05:
        axis_max = 3.5

    measure_lbl = _validate_scalar_str("measure_label", str(contour.get("measure_label") or contour.get("measure") or "RR_CIF"))
    rr_obs = _validate_positive_float("rr_observed", contour.get("rr_observed"))
    rr_star_pt = _validate_positive_float("rr_star_point", contour.get("rr_star_point"))
    ev_pt = _validate_positive_float("evalue_point", contour.get("evalue_point"))
    point_at_null = bool(contour.get("point_at_null"))
    ci_crosses_null = contour.get("ci_crosses_null")
    ci_lo = contour.get("ci_low")
    ci_hi = contour.get("ci_high")
    ev_ci = contour.get("evalue_ci_limit")
    ci_status = _validate_scalar_str("ci_status", str(contour.get("ci_status") or ""))
    raw_ci_lo = _finite_scalar_or_none(contour.get("raw_ci_low"))
    raw_ci_hi = _finite_scalar_or_none(contour.get("raw_ci_high"))

    width = 680
    height = 486
    p_left = 68.0
    p_top = 48.0
    plot_side = 352.0
    p_right = p_left + plot_side
    p_bottom = p_top + plot_side

    def x_px(val: float) -> float:
        clamped = min(max(float(val), axis_min), axis_max)
        return p_left + ((clamped - axis_min) / (axis_max - axis_min)) * plot_side

    def y_px(val: float) -> float:
        clamped = min(max(float(val), axis_min), axis_max)
        return p_bottom - ((clamped - axis_min) / (axis_max - axis_min)) * plot_side

    title_zh = f"Ding & VanderWeele 未测混杂二维临界翻转等高线矩阵（{measure_lbl}）"
    xmlns_attr = ' xmlns="http://www.w3.org/2000/svg"' if include_xmlns else ""
    elems: list[str] = [
        f'<svg{xmlns_attr} class="inline-svg tipping-contour-svg" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title_zh, "title")}">',
        f"<title>{_esc(title_zh, 'title')}</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{c_bg}" rx="8"/>',
        f'<text x="20" y="25" font-size="12.5" font-weight="700" fill="{c_ink}">{_esc(title_zh, "title")}</text>',
        f'<rect x="{p_left:.1f}" y="{p_top:.1f}" width="{plot_side:.1f}" height="{plot_side:.1f}" fill="{c_panel}" stroke="{c_border}" stroke-width="1"/>',
    ]

    # Shaded tipping region above point-estimate hyperbola: BF(RR_UD, RR_UY) >= RR*_point
    pt_pts = contour.get("point_curve_points") if isinstance(contour.get("point_curve_points"), list) else []
    ci_pts = contour.get("ci_curve_points") if isinstance(contour.get("ci_curve_points"), list) else []

    if not point_at_null and len(pt_pts) >= 3:
        poly_cmds = [f"M {x_px(pt_pts[0]['rr_ud']):.2f} {y_px(pt_pts[0]['rr_uy']):.2f}"]
        for pt in pt_pts[1:]:
            poly_cmds.append(f"L {x_px(pt['rr_ud']):.2f} {y_px(pt['rr_uy']):.2f}")
        poly_cmds.append(f"L {p_right:.2f} {p_top:.2f}")
        poly_cmds.append("Z")
        elems.append(
            f'<path class="tipping-region-point" d="{" ".join(poly_cmds)}" fill="{c_zone}" fill-opacity="0.52"/>'
        )
        elems.append(
            f'<text x="{p_right - 10:.1f}" y="{p_top + 20:.1f}" text-anchor="end" font-size="9.5" font-weight="700" fill="{c_point_dark}">'
            "可推翻点估计至无效线区域 (BF ≥ RR*)</text>"
        )

    # Grid lines and ticks (5 intervals -> 6 ticks from 1.0 to axis_max)
    for idx in range(6):
        frac = idx / 5.0
        val = axis_min + frac * (axis_max - axis_min)
        xp = x_px(val)
        yp = y_px(val)
        if 0 < idx < 5:
            elems.append(
                f'<line x1="{xp:.2f}" y1="{p_top:.1f}" x2="{xp:.2f}" y2="{p_bottom:.1f}" stroke="{c_grid}" stroke-width="1"/>'
            )
            elems.append(
                f'<line x1="{p_left:.1f}" y1="{yp:.2f}" x2="{p_right:.1f}" y2="{yp:.2f}" stroke="{c_grid}" stroke-width="1"/>'
            )
        elems.append(
            f'<line x1="{xp:.2f}" y1="{p_bottom:.1f}" x2="{xp:.2f}" y2="{p_bottom + 4:.1f}" stroke="{c_axis}" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{xp:.2f}" y="{p_bottom + 16:.1f}" text-anchor="middle" font-size="9.5" fill="{c_muted}">{val:.2f}</text>'
        )
        elems.append(
            f'<line x1="{p_left - 4:.1f}" y1="{yp:.2f}" x2="{p_left:.1f}" y2="{yp:.2f}" stroke="{c_axis}" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{p_left - 7:.1f}" y="{yp + 3.5:.2f}" text-anchor="end" font-size="9.5" fill="{c_muted}">{val:.2f}</text>'
        )

    # Symmetry diagonal RR_UD = RR_UY
    elems.append(
        f'<line class="tipping-symmetry-diagonal" x1="{p_left:.1f}" y1="{p_bottom:.1f}" '
        f'x2="{p_right:.1f}" y2="{p_top:.1f}" stroke="{c_border}" stroke-width="1.2" stroke-dasharray="4,4"/>'
    )

    # Asymptotes RR_UD = RR* and RR_UY = RR* for point estimate when RR* > 1
    if not point_at_null and axis_min < rr_star_pt < axis_max:
        ax_x = x_px(rr_star_pt)
        ax_y = y_px(rr_star_pt)
        elems.append(
            f'<line class="tipping-asymptote-ud" x1="{ax_x:.2f}" y1="{p_top:.1f}" x2="{ax_x:.2f}" y2="{p_bottom:.1f}" '
            f'stroke="{c_border}" stroke-width="1" stroke-dasharray="2,3"/>'
        )
        elems.append(
            f'<line class="tipping-asymptote-uy" x1="{p_left:.1f}" y1="{ax_y:.2f}" x2="{p_right:.1f}" y2="{ax_y:.2f}" '
            f'stroke="{c_border}" stroke-width="1" stroke-dasharray="2,3"/>'
        )

    # 95% CI tipping curve (ONLY when CI is present and does NOT cross 1.0)
    if ci_crosses_null is False and len(ci_pts) >= 2 and ev_ci is not None:
        ci_cmds = [f"M {x_px(ci_pts[0]['rr_ud']):.2f} {y_px(ci_pts[0]['rr_uy']):.2f}"]
        for pt in ci_pts[1:]:
            ci_cmds.append(f"L {x_px(pt['rr_ud']):.2f} {y_px(pt['rr_uy']):.2f}")
        elems.append(
            f'<path class="tipping-curve-ci" d="{" ".join(ci_cmds)}" fill="none" '
            f'stroke="{c_ci}" stroke-width="2.1" stroke-dasharray="6,4">'
            f"<title>95% CI 临界翻转等高线 (CI E-value = {float(ev_ci):.4f})</title></path>"
        )
        cx_ci = x_px(float(ev_ci))
        cy_ci = y_px(float(ev_ci))
        elems.append(
            f'<circle class="tipping-anchor-ci" cx="{cx_ci:.2f}" cy="{cy_ci:.2f}" r="4.6" '
            f'fill="{c_ci}" stroke="{c_ci_dark}" stroke-width="1.2">'
            f"<title>95% CI 对角线锚点 ({float(ev_ci):.4f}, {float(ev_ci):.4f})</title></circle>"
        )
        elems.append(
            f'<text x="{max(p_left + 6.0, cx_ci - 8.0):.2f}" y="{min(p_bottom - 8.0, cy_ci + 14.0):.2f}" '
            f'text-anchor="end" font-size="9.5" font-weight="700" fill="{c_ci_dark}">'
            f"E_CI={float(ev_ci):.2f}</text>"
        )

    # Point estimate tipping curve (ONLY when RR_obs != 1.0)
    if not point_at_null and len(pt_pts) >= 2:
        pt_cmds = [f"M {x_px(pt_pts[0]['rr_ud']):.2f} {y_px(pt_pts[0]['rr_uy']):.2f}"]
        for pt in pt_pts[1:]:
            pt_cmds.append(f"L {x_px(pt['rr_ud']):.2f} {y_px(pt['rr_uy']):.2f}")
        elems.append(
            f'<path class="tipping-curve-point" d="{" ".join(pt_cmds)}" fill="none" '
            f'stroke="{c_point}" stroke-width="2.6">'
            f"<title>点估计临界翻转等高线 (Point E-value = {ev_pt:.4f})</title></path>"
        )
        cx_pt = x_px(ev_pt)
        cy_pt = y_px(ev_pt)
        elems.append(
            f'<circle class="tipping-anchor-point" cx="{cx_pt:.2f}" cy="{cy_pt:.2f}" r="5.0" '
            f'fill="{c_point}" stroke="{c_point_dark}" stroke-width="1.3">'
            f"<title>点估计对角线锚点 ({ev_pt:.4f}, {ev_pt:.4f})</title></circle>"
        )
        elems.append(
            f'<text x="{min(p_right - 6.0, cx_pt + 8.0):.2f}" y="{max(p_top + 14.0, cy_pt - 7.0):.2f}" '
            f'font-size="10" font-weight="700" fill="{c_point_dark}">'
            f"E_点=({ev_pt:.2f}, {ev_pt:.2f})</text>"
        )

    # Degenerate in-plot badges when point_at_null or ci_crosses_null
    if point_at_null:
        elems.append(
            f'<rect x="{p_left + 20:.1f}" y="{p_top + 132:.1f}" width="{plot_side - 40:.1f}" height="68" '
            f'rx="6" fill="{c_warn_bg}" stroke="{c_warn_border}" stroke-width="1.3"/>'
        )
        elems.append(
            f'<text x="{p_left + plot_side / 2:.1f}" y="{p_top + 158:.1f}" text-anchor="middle" '
            f'font-size="10.5" font-weight="700" fill="{c_warn_ink}">观测点估计已位于无效线 RR = 1.0 (E-value = 1.00)</text>'
        )
        elems.append(
            f'<text x="{p_left + plot_side / 2:.1f}" y="{p_top + 180:.1f}" text-anchor="middle" '
            f'font-size="9.5" fill="{c_warn_ink}">不绘制点估计与 95% CI 翻转双曲线（无需未测混杂即可解释为空效应）</text>'
        )
    elif ci_crosses_null is True:
        elems.append(
            f'<rect x="{p_left + 12:.1f}" y="{p_bottom - 52:.1f}" width="{plot_side - 24:.1f}" height="42" '
            f'rx="5" fill="{c_warn_bg}" stroke="{c_warn_border}" stroke-width="1.2"/>'
        )
        elems.append(
            f'<text x="{p_left + plot_side / 2:.1f}" y="{p_bottom - 34:.1f}" text-anchor="middle" '
            f'font-size="9.2" font-weight="700" fill="{c_warn_ink}">95% CI 已跨无效值 1.0：不绘制 CI 翻转双曲线</text>'
        )
        elems.append(
            f'<text x="{p_left + plot_side / 2:.1f}" y="{p_bottom - 18:.1f}" text-anchor="middle" '
            f'font-size="8.8" fill="{c_warn_ink}">无需额外未测混杂即可跨越无效线（CI E-value = 1.0）</text>'
        )
    elif ci_status == "omitted_nonpositive_lower_bound_crosses_null":
        elems.append(
            f'<rect x="{p_left + 12:.1f}" y="{p_bottom - 52:.1f}" width="{plot_side - 24:.1f}" height="42" '
            f'rx="5" fill="{c_warn_bg}" stroke="{c_warn_border}" stroke-width="1.2"/>'
        )
        elems.append(
            f'<text x="{p_left + plot_side / 2:.1f}" y="{p_bottom - 34:.1f}" text-anchor="middle" '
            f'font-size="9.0" font-weight="700" fill="{c_warn_ink}">原始 95% CI 下限非正（≤ 0）且上界 ≥ 1.0：已安全省略 CI 双曲线</text>'
        )
        elems.append(
            f'<text x="{p_left + plot_side / 2:.1f}" y="{p_bottom - 18:.1f}" text-anchor="middle" '
            f'font-size="8.6" fill="{c_warn_ink}">稀疏样本 Bootstrap 下界触及 0 且区间已跨越/触及无效线 1.0</text>'
        )
    elif ci_status.startswith("omitted_"):
        elems.append(
            f'<rect x="{p_left + 12:.1f}" y="{p_bottom - 52:.1f}" width="{plot_side - 24:.1f}" height="42" '
            f'rx="5" fill="{c_warn_bg}" stroke="{c_warn_border}" stroke-width="1.2"/>'
        )
        elems.append(
            f'<text x="{p_left + plot_side / 2:.1f}" y="{p_bottom - 34:.1f}" text-anchor="middle" '
            f'font-size="9.0" font-weight="700" fill="{c_warn_ink}">原始 95% CI 下限非正（≤ 0）：已安全省略 CI 翻转双曲线</text>'
        )
        elems.append(
            f'<text x="{p_left + plot_side / 2:.1f}" y="{p_bottom - 18:.1f}" text-anchor="middle" '
            f'font-size="8.6" fill="{c_warn_ink}">稀疏样本分位 Bootstrap 触及 0，比率尺度仅绘制点估计临界翻转线</text>'
        )

    # Outer plot border & axis titles
    elems.append(
        f'<line x1="{p_left:.1f}" y1="{p_top:.1f}" x2="{p_left:.1f}" y2="{p_bottom:.1f}" stroke="{c_axis}" stroke-width="1.3"/>'
    )
    elems.append(
        f'<line x1="{p_left:.1f}" y1="{p_bottom:.1f}" x2="{p_right:.1f}" y2="{p_bottom:.1f}" stroke="{c_axis}" stroke-width="1.3"/>'
    )
    elems.append(
        f'<text x="{p_left + plot_side / 2:.1f}" y="{p_bottom + 34:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" fill="{c_ink}">'
        "RR_UD：未测混杂因素 U 与治疗/暴露分配的关联风险比</text>"
    )
    elems.append(
        f'<text x="18" y="{p_top + plot_side / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" fill="{c_ink}" '
        f'transform="rotate(-90 18 {p_top + plot_side / 2:.1f})">RR_UY：未测混杂因素 U 与临床结局的关联风险比</text>'
    )

    # Right-hand analytical summary & legend card
    rx = 436.0
    rw = 228.0
    elems.append(
        f'<rect x="{rx:.1f}" y="{p_top:.1f}" width="{rw:.1f}" height="{plot_side:.1f}" rx="6" fill="{c_panel}" stroke="{c_border}" stroke-width="1"/>'
    )
    elems.append(
        f'<text x="{rx + 12:.1f}" y="{p_top + 22:.1f}" font-size="11" font-weight="700" fill="{c_ink}">纯解析偏倚因子参数摘要</text>'
    )
    if ci_lo is not None and ci_hi is not None:
        ci_disp = f"[{float(ci_lo):.4f}, {float(ci_hi):.4f}]"
    elif ci_status.startswith("omitted_") and raw_ci_lo is not None and raw_ci_hi is not None:
        ci_disp = f"[{raw_ci_lo:.4f}, {raw_ci_hi:.4f}] (下界≤0)"
    elif ci_status.startswith("omitted_"):
        ci_disp = "原始区间异常 (已省略)"
    else:
        ci_disp = "未提供"

    if ev_ci is not None:
        ev_ci_disp = f"{float(ev_ci):.4f}"
    elif ci_status == "omitted_nonpositive_lower_bound_crosses_null":
        ev_ci_disp = "已省略 (下界≤0/跨1.0)"
    elif ci_status.startswith("omitted_"):
        ev_ci_disp = "已省略 (下界≤0)"
    else:
        ev_ci_disp = "—"
    dir_map = {
        "protective": "保护方向 (RR < 1)",
        "elevated_risk": "风险升高 (RR > 1)",
        "null": "无效线 (RR = 1.0)",
    }
    dir_txt = dir_map.get(str(contour.get("effect_direction") or ""), "比率尺度")

    summary_lines = [
        f"指标尺度：{measure_lbl}",
        f"观测点估计 RR_obs：{rr_obs:.4f}",
        f"95% 置信区间：{ci_disp}",
        f"效应方向：{dir_txt}",
        f"对称折算倍数 RR*：{rr_star_pt:.4f}",
        f"点估计 E-value：{ev_pt:.4f}",
        f"95% CI 界限 E-value：{ev_ci_disp}",
    ]
    for l_idx, line_txt in enumerate(summary_lines):
        elems.append(
            f'<text x="{rx + 12:.1f}" y="{p_top + 44 + l_idx * 19:.1f}" font-size="9.6" fill="{c_axis}">{_esc(line_txt, "summary_line")}</text>'
        )

    # Legend items
    ly = p_top + 190.0
    elems.append(
        f'<line x1="{rx + 12:.1f}" y1="{ly:.1f}" x2="{rx + rw - 12:.1f}" y2="{ly:.1f}" stroke="{c_grid}" stroke-width="1"/>'
    )
    elems.append(
        f'<line x1="{rx + 12:.1f}" y1="{ly + 18:.1f}" x2="{rx + 34:.1f}" y2="{ly + 18:.1f}" stroke="{c_point}" stroke-width="2.6"/>'
    )
    elems.append(
        f'<text x="{rx + 40:.1f}" y="{ly + 21.5:.1f}" font-size="9.4" fill="{c_ink}">点估计翻转边界 (BF = RR*)</text>'
    )
    elems.append(
        f'<line x1="{rx + 12:.1f}" y1="{ly + 38:.1f}" x2="{rx + 34:.1f}" y2="{ly + 38:.1f}" stroke="{c_ci}" stroke-width="2.1" stroke-dasharray="5,3"/>'
    )
    if ci_crosses_null is True:
        ci_leg_txt = "95% CI 已含 1.0 (不绘双曲线)"
        ci_leg_color = c_warn_ink
    elif ci_crosses_null is False:
        ci_leg_txt = "95% CI 翻转边界 (BF = RR*_CI)"
        ci_leg_color = c_ink
    elif ci_status == "omitted_nonpositive_lower_bound_crosses_null":
        ci_leg_txt = "原始 CI 下界≤0且跨1.0 (已省略)"
        ci_leg_color = c_warn_ink
    elif ci_status.startswith("omitted_"):
        ci_leg_txt = "原始 CI 下界≤0 (已省略双曲线)"
        ci_leg_color = c_warn_ink
    else:
        ci_leg_txt = "95% CI 未传入"
        ci_leg_color = c_ink
    elems.append(
        f'<text x="{rx + 40:.1f}" y="{ly + 41.5:.1f}" font-size="9.4" fill="{ci_leg_color}">{_esc(ci_leg_txt, "ci_legend")}</text>'
    )
    elems.append(
        f'<line x1="{rx + 12:.1f}" y1="{ly + 58:.1f}" x2="{rx + 34:.1f}" y2="{ly + 58:.1f}" stroke="{c_border}" stroke-width="1.3" stroke-dasharray="4,4"/>'
    )
    elems.append(
        f'<text x="{rx + 40:.1f}" y="{ly + 61.5:.1f}" font-size="9.4" fill="{c_muted}">对称对角线 RR_UD = RR_UY</text>'
    )

    # Explicit Slice 1 scope box inside right panel
    elems.append(
        f'<rect x="{rx + 10:.1f}" y="{p_bottom - 86:.1f}" width="{rw - 20:.1f}" height="76" rx="5" fill="{c_bg}" stroke="{c_border}" stroke-width="1"/>'
    )
    elems.append(
        f'<text x="{rx + 18:.1f}" y="{p_bottom - 68:.1f}" font-size="9.2" font-weight="700" fill="{c_point_dark}">范围锁：S1-Slice 1（纯解析解）</text>'
    )
    elems.append(
        f'<text x="{rx + 18:.1f}" y="{p_bottom - 52:.1f}" font-size="8.7" fill="{c_muted}">BF = (RR_UD·RR_UY)/(RR_UD+RR_UY-1)</text>'
    )
    elems.append(
        f'<text x="{rx + 18:.1f}" y="{p_bottom - 36:.1f}" font-size="8.7" fill="{c_muted}">无模型假设精确闭式双曲线</text>'
    )
    elems.append(
        f'<text x="{rx + 18:.1f}" y="{p_bottom - 20:.1f}" font-size="8.7" fill="{c_muted}">不含已测协变量经验标尺卡</text>'
    )

    # Bottom mandatory anti-misinterpretation disclaimer strip inside SVG
    elems.append(
        f'<text x="20" y="{height - 25}" font-size="8.8" font-weight="700" fill="{c_warn_ink}">'
        "反误读声明：高 E-value 绝不证明不存在未测混杂，仅表示将当前观测比率关联推向无效线（RR = 1.0）所需的最小未测混杂关联强度数学下界，</text>"
    )
    elems.append(
        f'<text x="20" y="{height - 10}" font-size="8.8" fill="{c_muted}">'
        "不构成真实临床因果疗效证据；当前仅输出无模型假设的纯解析 Ding &amp; VanderWeele 二维临界翻转等高线（S1-Slice 1），不含已测协变量经验标尺。</text>"
    )

    elems.append("</svg>")
    return "\n".join(elems)


def render_tipping_point_contour_html_card(
    contour: dict[str, Any],
    svg_markup: str | None = None,
    *,
    heading_zh: str | None = None,
) -> str:
    """Render an offline, A4-print-safe HTML card embedding the 2D tipping-point contour SVG and disclaimers.

    Fail-closed security contract:
    - Always computes the authoritative inline SVG directly from ``render_tipping_point_contour_svg(contour)``.
    - If a caller explicitly passes ``svg_markup``, it MUST be a string matching the deterministic SVG
      generated by ``render_tipping_point_contour_svg(contour)`` byte-for-byte; any untrusted, modified,
      or injected markup immediately raises ``ContractError("UNTRUSTED_SVG_MARKUP", ...)``.
    """
    assert_tipping_contour_enabled()
    assert_no_tipping_row_level_data(contour, context="render_tipping_point_contour_html_card")
    canonical_inline_svg = render_tipping_point_contour_svg(contour, include_xmlns=False)
    if svg_markup is not None:
        if not isinstance(svg_markup, str) or isinstance(svg_markup, bool):
            raise ContractError(
                "UNTRUSTED_SVG_MARKUP",
                f"UNTRUSTED_SVG_MARKUP: svg_markup must be a str matching render_tipping_point_contour_svg(contour), got {type(svg_markup).__name__}.",
            )
        canonical_standalone_svg = render_tipping_point_contour_svg(contour, include_xmlns=True)
        allowed_exact_markups = {
            canonical_inline_svg,
            canonical_inline_svg + "\n",
            canonical_standalone_svg,
            canonical_standalone_svg + "\n",
        }
        if svg_markup not in allowed_exact_markups:
            raise ContractError(
                "UNTRUSTED_SVG_MARKUP",
                "UNTRUSTED_SVG_MARKUP: arbitrary or tampered svg_markup is prohibited; "
                "svg_markup must match render_tipping_point_contour_svg(contour) byte-for-byte.",
            )
    svg_html = canonical_inline_svg
    heading_html = (
        f"<h3>{_esc(heading_zh, 'heading_zh')}</h3>"
        if heading_zh
        else ""
    )
    ci_note = ""
    ci_status = str(contour.get("ci_status") or "")
    if contour.get("point_at_null"):
        ci_note = (
            '<div class="tipping-degenerate-alert" role="note" '
            'style="background:#fffbeb;border:1.5px solid #d97706;color:#92400e;border-radius:6px;padding:9px 12px;margin:8px 0;font-size:0.86rem">'
            f"<strong>⚠️ 点估计位于无效线退化提示：</strong>{_esc(contour.get('point_status_note_zh') or POINT_AT_NULL_NOTE_ZH, 'point_status_note_zh')}"
            "</div>"
        )
    elif contour.get("ci_crosses_null") is True:
        ci_note = (
            '<div class="tipping-degenerate-alert" role="note" '
            'style="background:#fffbeb;border:1.5px solid #d97706;color:#92400e;border-radius:6px;padding:9px 12px;margin:8px 0;font-size:0.86rem">'
            f"<strong>⚠️ 95% 置信区间跨 1.0 退化标注：</strong>{_esc(CI_CROSSES_NULL_NOTE_ZH, 'ci_crosses_null_note')}"
            "</div>"
        )
    elif ci_status.startswith("omitted_"):
        omitted_txt = str(
            contour.get("ci_status_note_zh")
            or "原始 95% 置信区间下限非正（如稀疏样本分位 Bootstrap 触及 0），已安全省略比率尺度 CI 翻转双曲线。"
        )
        ci_note = (
            '<div class="tipping-degenerate-alert" role="note" '
            'style="background:#fffbeb;border:1.5px solid #d97706;color:#92400e;border-radius:6px;padding:9px 12px;margin:8px 0;font-size:0.86rem">'
            f"<strong>⚠️ 原始 95% 置信区间下限非正降级标注：</strong>{_esc(omitted_txt, 'ci_omitted_note')}"
            "</div>"
        )

    disclaimer_txt = str(contour.get("disclaimer") or TIPPING_CONTOUR_DISCLAIMER_ZH)
    return (
        f"{heading_html}"
        '<figure class="chart-card tipping-contour-card" data-tipping-contour-slice="S1-Slice-1" '
        'style="display:block;width:100%;max-width:100%;margin:12px 0;padding:12px 14px;border:1px solid #cbd5e1;'
        'border-radius:7px;background:#ffffff;break-inside:avoid;page-break-inside:avoid">'
        '<figcaption style="font-weight:700;margin-bottom:6px;color:#0f172a">'
        f"未测混杂敏感性分析：纯解析 Ding &amp; VanderWeele 二维临界翻转等高线（<code>{_esc(contour.get('measure_label') or contour.get('measure') or 'RR_CIF')}</code> · S1-Slice 1）"
        "</figcaption>"
        f"{ci_note}"
        f"{svg_html}"
        '<div class="tipping-boundary-disclaimer" '
        'style="margin-top:8px;padding:8px 11px;background:#f8fafc;border-left:4px solid #0f766e;font-size:0.83rem;color:#334155">'
        f"<strong>非因果反误读与范围边界声明：</strong>{_esc(disclaimer_txt, 'disclaimer')}"
        "</div>"
        "</figure>"
    )


def _finite_scalar_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (dict, list, tuple, set, frozenset)):
        raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: expected scalar numeric ratio field")
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _positive_scalar_or_none(val: Any) -> float | None:
    num = _finite_scalar_or_none(val)
    if num is None or num <= 0.0:
        return None
    return num


def _normalize_bootstrap_ci_for_estimate(
    rr_val: float,
    raw_lo: Any,
    raw_hi: Any,
    *,
    strict: bool,
    allow_zero_bootstrap_lower: bool = True,
) -> tuple[float | None, float | None, dict[str, Any] | None]:
    if raw_lo is None and raw_hi is None:
        return None, None, None
    if (raw_lo is None) != (raw_hi is None):
        if strict:
            raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: incomplete confidence interval in estimates")
        return (
            None,
            None,
            {
                "ci_status": "omitted_invalid_upstream_ci",
                "raw_ci_low": _finite_scalar_or_none(raw_lo),
                "raw_ci_high": _finite_scalar_or_none(raw_hi),
                "ci_status_note_zh": "原始 95% 置信区间缺少单侧界限，已安全省略比率尺度 CI 翻转双曲线。",
            },
        )
    f_lo = _finite_scalar_or_none(raw_lo)
    f_hi = _finite_scalar_or_none(raw_hi)
    if f_lo is None or f_hi is None or f_lo > f_hi or f_hi <= 0.0:
        if strict:
            raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: non-positive or inverted confidence interval in estimates")
        return (
            None,
            None,
            {
                "ci_status": "omitted_invalid_upstream_ci",
                "raw_ci_low": f_lo,
                "raw_ci_high": f_hi,
                "ci_status_note_zh": "原始 95% 置信区间存在非正上界或倒置界限，已安全省略比率尺度 CI 翻转双曲线。",
            },
        )
    if f_lo <= 0.0:
        if strict and (not allow_zero_bootstrap_lower or f_lo < 0.0):
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                f"INVALID_TIPPING_INPUT: ci_low ({f_lo}) must be strictly positive on the risk-ratio scale.",
            )
        if f_hi >= 1.0:
            note = (
                f"原始 95% 置信区间 [{f_lo:.4f}, {f_hi:.4f}] 下限非正（如稀疏样本分位 Bootstrap 触及 0）"
                "且区间上界已跨越/触及无效值 1.0，无需额外未测混杂即可跨越无效线，已安全省略比率尺度 CI 翻转双曲线。"
            )
            status_code = "omitted_nonpositive_lower_bound_crosses_null"
        else:
            note = (
                f"原始 95% 置信区间 [{f_lo:.4f}, {f_hi:.4f}] 下限非正（如稀疏样本分位 Bootstrap 触及 0），"
                "比率尺度在零界处无有限倒数折算，已安全省略比率尺度 CI 翻转双曲线，仅绘制点估计临界翻转等高线。"
            )
            status_code = "omitted_nonpositive_lower_bound"
        return (
            None,
            None,
            {
                "ci_status": status_code,
                "raw_ci_low": f_lo,
                "raw_ci_high": f_hi,
                "ci_status_note_zh": note,
            },
        )
    # Bootstrap percentile intervals on small samples may sit slightly to one side of plug-in CIF ratio
    # (handled identically to ccw.py line 3513: min(lo, rr), max(hi, rr) when lo <= hi and both > 0)
    return min(f_lo, rr_val), max(f_hi, rr_val), None


def _apply_ci_degradation_meta(contour: dict[str, Any], meta: dict[str, Any] | None) -> dict[str, Any]:
    if not meta:
        return contour
    contour["ci_status"] = str(meta["ci_status"])
    contour["raw_ci_low"] = meta.get("raw_ci_low")
    contour["raw_ci_high"] = meta.get("raw_ci_high")
    contour["ci_status_note_zh"] = str(meta["ci_status_note_zh"])
    return contour


_EXPLICIT_SCALE_KEYS = frozenset({"effect_scale", "measure", "measure_type", "scale"})


def _validate_explicit_scale_allowlist(
    payload: dict[str, Any],
    *,
    default_measure: str,
    strict: bool,
) -> str | None:
    """Strictly validate any explicit scale fields against ``_ALLOWED_RATIO_MEASURES`` without rewriting.

    Strictly distinguishes absent scale keys (which fall back to ``default_measure`` only when an explicit
    risk-ratio value key is matched) from scale keys explicitly present with ``None`` (JSON ``null``),
    non-string, blank, or non-allowlisted values (which always fail closed).
    """
    resolved: str | None = None
    for raw_key, raw_val in payload.items():
        key_norm = str(raw_key).strip().lower()
        if key_norm not in _EXPLICIT_SCALE_KEYS:
            continue
        if raw_val is None or not isinstance(raw_val, str) or isinstance(raw_val, bool) or not raw_val.strip():
            if strict:
                raise ContractError(
                    "UNSUPPORTED_TIPPING_MEASURE",
                    f"UNSUPPORTED_TIPPING_MEASURE: explicit '{raw_key}' cannot be null, empty, or non-string "
                    f"(got {raw_val!r}; allowed: {sorted(_ALLOWED_RATIO_MEASURES.keys())}).",
                )
            return None
        token = raw_val.strip().upper()
        if token not in _ALLOWED_RATIO_MEASURES:
            if strict:
                raise ContractError(
                    "UNSUPPORTED_TIPPING_MEASURE",
                    f"UNSUPPORTED_TIPPING_MEASURE: '{raw_val}' in '{raw_key}' is not a supported direct risk-ratio scale "
                    f"(allowed: {sorted(_ALLOWED_RATIO_MEASURES.keys())}).",
                )
            return None
        norm = _ALLOWED_RATIO_MEASURES[token]
        if resolved is not None and resolved != norm:
            if strict:
                raise ContractError(
                    "UNSUPPORTED_TIPPING_MEASURE",
                    f"UNSUPPORTED_TIPPING_MEASURE: conflicting risk-ratio scale declarations ('{resolved}' vs '{norm}').",
                )
            return None
        resolved = norm
    return resolved if resolved is not None else default_measure


def extract_tipping_contour_from_estimates(
    estimates: dict[str, Any],
    *,
    horizon_days: float | None = None,
    measure_label: str | None = None,
    strict: bool = False,
) -> dict[str, Any] | None:
    """Extract primary (or requested horizon) ``RR_CIF`` contour from ``estimates.json`` or ``ccw_estimates.json``."""
    if not is_tipping_contour_enabled():
        return None
    if not isinstance(estimates, dict):
        if strict:
            raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: estimates payload must be a JSON object")
        return None
    assert_no_tipping_row_level_data(estimates, context="estimates")

    top_default = "RR_CIF" if ("rr_cif" in estimates or "co_presented_comparison_table" in estimates or "horizon_estimates" in estimates) else "RR"
    top_measure = _validate_explicit_scale_allowlist(estimates, default_measure=top_default, strict=strict)
    if top_measure is None:
        return None

    target_h = _validate_positive_float("horizon_days", horizon_days) if horizon_days is not None else None

    # 1. Static / Landmark / Simulated / User-cohort TTE (estimates.json -> co_presented_comparison_table)
    co_rows = estimates.get("co_presented_comparison_table")
    if isinstance(co_rows, list) and co_rows:
        candidates: list[dict[str, Any]] = []
        horizon_summaries: list[dict[str, Any]] = []
        for row in co_rows:
            if not isinstance(row, dict):
                continue
            row_measure = _validate_explicit_scale_allowlist(row, default_measure=top_measure, strict=strict)
            if row_measure is None:
                continue
            h_val = _positive_scalar_or_none(row.get("horizon_day"))
            raw_rr = row.get("rr_cif_primary")
            if raw_rr is not None and _positive_scalar_or_none(raw_rr) is None and strict:
                raise ContractError(
                    "INVALID_TIPPING_INPUT",
                    f"INVALID_TIPPING_INPUT: rr_cif_primary ({raw_rr!r}) must be a finite positive ratio.",
                )
            rr_val = _positive_scalar_or_none(raw_rr)
            if rr_val is None:
                continue
            lo_val, hi_val, ci_meta = _normalize_bootstrap_ci_for_estimate(
                rr_val,
                row.get("rr_cif_primary_ci_lower"),
                row.get("rr_cif_primary_ci_upper"),
                strict=strict,
                allow_zero_bootstrap_lower=True,
            )
            contrast_id = str(row.get("contrast_id") or "").strip() or None
            entry = {
                "horizon_day": h_val,
                "rr": rr_val,
                "ci_low": lo_val,
                "ci_high": hi_val,
                "ci_meta": ci_meta,
                "measure": row_measure,
                "contrast_label": contrast_id,
            }
            candidates.append(entry)
            sub = _apply_ci_degradation_meta(
                compute_tipping_point_contour(
                    rr_val,
                    ci_low=lo_val,
                    ci_high=hi_val,
                    measure=row_measure,
                    horizon_days=h_val,
                    contrast_label=contrast_id,
                ),
                ci_meta,
            )
            horizon_summaries.append(
                {
                    "horizon_days": h_val,
                    "contrast_label": contrast_id,
                    "rr_observed": sub["rr_observed"],
                    "ci_low": sub["ci_low"],
                    "ci_high": sub["ci_high"],
                    "raw_ci_low": sub["raw_ci_low"],
                    "raw_ci_high": sub["raw_ci_high"],
                    "ci_status": sub["ci_status"],
                    "ci_status_note_zh": sub["ci_status_note_zh"],
                    "rr_star_point": sub["rr_star_point"],
                    "evalue_point": sub["evalue_point"],
                    "ci_crosses_null": sub["ci_crosses_null"],
                    "evalue_ci_limit": sub["evalue_ci_limit"],
                }
            )

        if not candidates:
            if strict:
                raise ContractError(
                    "MISSING_RATIO_ESTIMATE",
                    "MISSING_RATIO_ESTIMATE: estimates.json contains no positive ratio estimate (rr_cif_primary); risk differences (RD) cannot be used.",
                )
            return None

        if target_h is not None:
            matched = [c for c in candidates if c["horizon_day"] is not None and abs(c["horizon_day"] - target_h) < 1e-6]
            if not matched:
                if strict:
                    raise ContractError(
                        "HORIZON_NOT_FOUND",
                        f"HORIZON_NOT_FOUND: requested horizon_days={target_h:g} not found among valid RR_CIF horizons.",
                    )
                return None
            chosen = matched[0]
        else:
            horizons_list = estimates.get("horizons_days")
            pref_h = _positive_scalar_or_none(horizons_list[-1]) if isinstance(horizons_list, list) and horizons_list else None
            matched = [c for c in candidates if pref_h is not None and c["horizon_day"] is not None and abs(c["horizon_day"] - pref_h) < 1e-6]
            chosen = matched[0] if matched else candidates[-1]

        contour = _apply_ci_degradation_meta(
            compute_tipping_point_contour(
                chosen["rr"],
                ci_low=chosen["ci_low"],
                ci_high=chosen["ci_high"],
                measure=chosen["measure"],
                measure_label=measure_label,
                horizon_days=chosen["horizon_day"],
                contrast_label=chosen["contrast_label"],
            ),
            chosen["ci_meta"],
        )
        contour["horizon_summaries"] = horizon_summaries
        return contour

    # 2. Bilateral Grace-Period CCW (ccw_estimates.json -> horizon_estimates)
    ccw_rows = estimates.get("horizon_estimates")
    if isinstance(ccw_rows, list) and ccw_rows:
        candidates = []
        horizon_summaries = []
        for row in ccw_rows:
            if not isinstance(row, dict):
                continue
            row_measure = _validate_explicit_scale_allowlist(row, default_measure=top_measure, strict=strict)
            if row_measure is None:
                continue
            h_val = _positive_scalar_or_none(row.get("horizon_day"))
            raw_rr = row.get("ccw_rr_cif_event1")
            if raw_rr is not None and _positive_scalar_or_none(raw_rr) is None and strict:
                raise ContractError(
                    "INVALID_TIPPING_INPUT",
                    f"INVALID_TIPPING_INPUT: ccw_rr_cif_event1 ({raw_rr!r}) must be a finite positive ratio.",
                )
            rr_val = _positive_scalar_or_none(raw_rr)
            if rr_val is None:
                continue
            lo_val, hi_val, ci_meta = _normalize_bootstrap_ci_for_estimate(
                rr_val,
                row.get("ccw_rr_cif_event1_ci_lower"),
                row.get("ccw_rr_cif_event1_ci_upper"),
                strict=strict,
                allow_zero_bootstrap_lower=True,
            )
            contrast_id = "strategy_1_initiate_within_grace__vs__strategy_0_never_initiate"
            entry = {
                "horizon_day": h_val,
                "rr": rr_val,
                "ci_low": lo_val,
                "ci_high": hi_val,
                "ci_meta": ci_meta,
                "measure": row_measure,
                "contrast_label": contrast_id,
            }
            candidates.append(entry)
            sub = _apply_ci_degradation_meta(
                compute_tipping_point_contour(
                    rr_val,
                    ci_low=lo_val,
                    ci_high=hi_val,
                    measure=row_measure,
                    horizon_days=h_val,
                    contrast_label=contrast_id,
                ),
                ci_meta,
            )
            horizon_summaries.append(
                {
                    "horizon_days": h_val,
                    "contrast_label": contrast_id,
                    "rr_observed": sub["rr_observed"],
                    "ci_low": sub["ci_low"],
                    "ci_high": sub["ci_high"],
                    "raw_ci_low": sub["raw_ci_low"],
                    "raw_ci_high": sub["raw_ci_high"],
                    "ci_status": sub["ci_status"],
                    "ci_status_note_zh": sub["ci_status_note_zh"],
                    "rr_star_point": sub["rr_star_point"],
                    "evalue_point": sub["evalue_point"],
                    "ci_crosses_null": sub["ci_crosses_null"],
                    "evalue_ci_limit": sub["evalue_ci_limit"],
                }
            )

        if not candidates:
            if strict:
                raise ContractError(
                    "MISSING_RATIO_ESTIMATE",
                    "MISSING_RATIO_ESTIMATE: ccw_estimates.json contains no positive ratio estimate (ccw_rr_cif_event1).",
                )
            return None

        if target_h is not None:
            matched = [c for c in candidates if c["horizon_day"] is not None and abs(c["horizon_day"] - target_h) < 1e-6]
            if not matched:
                if strict:
                    raise ContractError(
                        "HORIZON_NOT_FOUND",
                        f"HORIZON_NOT_FOUND: requested horizon_days={target_h:g} not found among valid CCW RR_CIF horizons.",
                    )
                return None
            chosen = matched[0]
        else:
            chosen = candidates[-1]

        contour = _apply_ci_degradation_meta(
            compute_tipping_point_contour(
                chosen["rr"],
                ci_low=chosen["ci_low"],
                ci_high=chosen["ci_high"],
                measure=chosen["measure"],
                measure_label=measure_label,
                horizon_days=chosen["horizon_day"],
                contrast_label=chosen["contrast_label"],
            ),
            chosen["ci_meta"],
        )
        contour["horizon_summaries"] = horizon_summaries
        return contour

    # 3. Direct scalar ratio dictionary fallback (strictly allowlisted ratio scales ONLY; never rewrites csHR/HR/OR/sHR/RD/unknown)
    if any(k in estimates for k in ("rr_cif", "risk_ratio", "rr")):
        raw_rr = (
            estimates.get("rr_cif")
            if estimates.get("rr_cif") is not None
            else (estimates.get("risk_ratio") if estimates.get("risk_ratio") is not None else estimates.get("rr"))
        )
        rr_val = _positive_scalar_or_none(raw_rr)
        if rr_val is None:
            if strict:
                return compute_tipping_point_contour(
                    raw_rr,
                    ci_low=estimates.get("ci_low", estimates.get("ci_lower")),
                    ci_high=estimates.get("ci_high", estimates.get("ci_upper")),
                    measure=top_measure,
                    measure_label=measure_label,
                    horizon_days=horizon_days if horizon_days is not None else estimates.get("horizon_days"),
                )
            return None
        raw_ci_lo = estimates.get("ci_low", estimates.get("ci_lower"))
        raw_ci_hi = estimates.get("ci_high", estimates.get("ci_upper"))
        if strict:
            return compute_tipping_point_contour(
                raw_rr,
                ci_low=raw_ci_lo,
                ci_high=raw_ci_hi,
                measure=top_measure,
                measure_label=measure_label,
                horizon_days=horizon_days if horizon_days is not None else estimates.get("horizon_days"),
            )
        lo_val, hi_val, ci_meta = _normalize_bootstrap_ci_for_estimate(
            rr_val,
            raw_ci_lo,
            raw_ci_hi,
            strict=False,
            allow_zero_bootstrap_lower=True,
        )
        raw_h = horizon_days if horizon_days is not None else estimates.get("horizon_days")
        h_val = _positive_scalar_or_none(raw_h) if raw_h is not None else None
        return _apply_ci_degradation_meta(
            compute_tipping_point_contour(
                rr_val,
                ci_low=lo_val,
                ci_high=hi_val,
                measure=top_measure,
                measure_label=measure_label,
                horizon_days=h_val,
            ),
            ci_meta,
        )

    if strict:
        raise ContractError(
            "MISSING_RATIO_ESTIMATE",
            "MISSING_RATIO_ESTIMATE: no valid risk-ratio estimate (rr_cif_primary / ccw_rr_cif_event1 / risk_ratio) found; risk difference (RD) cannot substitute for a ratio.",
        )
    return None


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


def _atomic_write_file(dest: Path, raw_bytes: bytes, *, allow_overwrite: bool = True) -> None:
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_bytes(raw_bytes)
        if not allow_overwrite and os.path.lexists(dest):
            raise ContractError("OUTPUT_EXISTS", f"Destination already exists: {dest}")
        os.replace(tmp, dest)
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


def _inspect_run_dir_gate_and_estimates(
    run_dir: Path,
    *,
    status_override: dict[str, Any] | None = None,
) -> tuple[bool, list[dict[str, Any]], Path | None, dict[str, Any] | None]:
    """Return ``(gate_passed, gate_failures, primary_estimates_path, estimates_obj)``."""
    status_file = _first_existing_file(run_dir, ("status.json",))
    status_obj: dict[str, Any] = {}
    if status_file is not None:
        _, status_obj = read_strict_json(status_file, max_bytes=256 * 1024, io_error_code="STATUS_IO_ERROR")
    if isinstance(status_override, dict):
        status_obj = {**status_obj, **status_override}

    man_file = _first_existing_file(run_dir, ("run_manifest.json", "preview_manifest.json", "bundle/run_manifest.json"))
    man_obj = read_strict_json(man_file, max_bytes=512 * 1024)[1] if man_file is not None else {}

    diag_file = _first_existing_file(
        run_dir,
        (
            "ccw_diagnostics.json",
            "diagnostics_summary.json",
            "bundle/diagnostics_summary.json",
            "diagnostics/diagnostics_summary.json",
        ),
    )
    diag_obj = read_strict_json(diag_file, max_bytes=1024 * 1024)[1] if diag_file is not None else {}

    failures: list[dict[str, Any]] = []
    for raw_f in (diag_obj.get("gate_failures") or status_obj.get("gate_failures") or []):
        if isinstance(raw_f, dict):
            failures.append(
                {
                    "code": str(raw_f.get("code") or "DIAGNOSTIC_GATE_BLOCKED"),
                    "detail": str(raw_f.get("detail") or "Upstream diagnostic gate blocked"),
                }
            )

    gate_tokens = [
        str(status_obj.get("gate_status") or "").strip().lower(),
        str(status_obj.get("state") or "").strip().lower(),
        str(man_obj.get("gate_status") or "").strip().lower(),
        str(man_obj.get("status") or "").strip().lower(),
        str(diag_obj.get("gate_status") or "").strip().lower(),
    ]
    if (
        any(tok in ("blocked", "gate_blocked", "failed") or "blocked" in tok for tok in gate_tokens if tok)
        or status_obj.get("gate_passed") is False
        or failures
    ):
        if not failures:
            failures.append(
                {
                    "code": "DIAGNOSTIC_GATE_BLOCKED",
                    "detail": "Upstream balance/overlap/positivity diagnostic gate did not pass (exit 3).",
                }
            )
        return False, failures, None, None

    est_file = _first_existing_file(
        run_dir,
        (
            "ccw_estimates.json",
            "estimates.json",
            "bundle/estimates.json",
            "estimates/estimates.json",
        ),
    )
    if est_file is None:
        if diag_file is not None or man_file is not None or status_file is not None:
            return (
                False,
                [
                    {
                        "code": "UPSTREAM_GATE_NOT_PASSED",
                        "detail": "No passed estimates artifact exists in run directory.",
                    }
                ],
                None,
                None,
            )
        return True, [], None, None

    _, est_obj = read_strict_json(est_file, max_bytes=2 * 1024 * 1024, io_error_code="ESTIMATES_IO_ERROR")
    return True, [], est_file, est_obj


def load_tipping_contour_from_run_dir(
    run_dir: Path,
    *,
    horizon_days: float | None = None,
    measure_label: str | None = None,
) -> dict[str, Any]:
    """Read-only extraction of 2D tipping-point contour from a persisted run directory.

    Raises ``GateBlockedError`` (CLI exit 3) when upstream diagnostic gate is blocked.
    """
    assert_tipping_contour_enabled()
    if os.path.islink(run_dir) or not run_dir.is_dir():
        raise ContractError("RUN_DIR_NOT_FOUND", f"Run directory does not exist or is a symlink: {run_dir}")

    gate_passed, failures, est_file, est_obj = _inspect_run_dir_gate_and_estimates(run_dir)
    if not gate_passed:
        raise GateBlockedError(
            failures[0]["code"] if failures else "DIAGNOSTIC_GATE_BLOCKED",
            "Upstream diagnostic gate blocked (exit 3); 2D tipping-point contour generation refused fail-closed.",
            gate_failures=failures,
        )
    if est_file is None or est_obj is None:
        raise ContractError(
            "MISSING_ESTIMATES_IN_RUN_DIR",
            f"MISSING_ESTIMATES_IN_RUN_DIR: no estimates.json or ccw_estimates.json found in {run_dir}",
        )

    contour = extract_tipping_contour_from_estimates(
        est_obj,
        horizon_days=horizon_days,
        measure_label=measure_label,
        strict=True,
    )
    assert contour is not None
    return contour


def attach_tipping_contour_to_bundle_dir(
    bundle_dir: Path,
    *,
    status_override: dict[str, Any] | None = None,
    compact_manifests: bool = False,
) -> dict[str, Any] | None:
    """Persist ``tipping_point_contour.json`` + ``.svg``, enrich ``estimates.json``, and update manifests when gate passed."""
    if not is_tipping_contour_enabled():
        return None
    if os.path.islink(bundle_dir) or not bundle_dir.is_dir():
        return None

    gate_passed, _failures, est_file, est_obj = _inspect_run_dir_gate_and_estimates(
        bundle_dir,
        status_override=status_override,
    )
    if not gate_passed or est_file is None or est_obj is None:
        return None

    contour = extract_tipping_contour_from_estimates(est_obj, strict=False)
    if contour is None:
        return None

    svg_text = render_tipping_point_contour_svg(contour)
    summary = build_tipping_sensitivity_summary(contour)

    dest_json = _assert_contained_in_dir(bundle_dir, bundle_dir / TIPPING_CONTOUR_JSON_FILENAME)
    dest_svg = _assert_contained_in_dir(bundle_dir, bundle_dir / TIPPING_CONTOUR_SVG_FILENAME)
    _atomic_write_file(dest_json, json_bytes(contour))
    _atomic_write_file(dest_svg, (svg_text + "\n").encode("utf-8"))

    updated_rel_files: list[str] = [TIPPING_CONTOUR_JSON_FILENAME, TIPPING_CONTOUR_SVG_FILENAME]

    # Attach lightweight backward-compatible summary to estimates.json / ccw_estimates.json
    resolved_root = bundle_dir.resolve()
    for cand_rel in ("estimates.json", "ccw_estimates.json", "estimates/estimates.json"):
        cand = bundle_dir / cand_rel
        if os.path.lexists(cand) and not os.path.islink(cand) and cand.is_file():
            _assert_contained_in_dir(bundle_dir, cand)
            _, cur_est = read_strict_json(cand, max_bytes=2 * 1024 * 1024, io_error_code="ESTIMATES_IO_ERROR")
            cur_est["tipping_point_sensitivity"] = summary
            _atomic_write_file(cand, json_bytes(cur_est))
            rel_posix = cand.resolve().relative_to(resolved_root).as_posix()
            if rel_posix not in updated_rel_files:
                updated_rel_files.append(rel_posix)
            if cand_rel == "estimates/estimates.json":
                sub_man = bundle_dir / "estimates" / "run_manifest.json"
                if os.path.lexists(sub_man) and not os.path.islink(sub_man) and sub_man.is_file():
                    _assert_contained_in_dir(bundle_dir, sub_man)
                    sub_obj = json.loads(sub_man.read_text(encoding="utf-8"))
                    if isinstance(sub_obj.get("output_sha256"), dict):
                        sub_obj["output_sha256"]["estimates.json"] = sha256_file(cand)
                        _atomic_write_file(sub_man, json_bytes(sub_obj))
                        sub_rel = sub_man.resolve().relative_to(resolved_root).as_posix()
                        if sub_rel not in updated_rel_files:
                            updated_rel_files.append(sub_rel)

    # Inject inline 2D tipping contour card into CCW offline HTML report (while keeping frozen ccw.py untouched)
    ccw_card_html = (
        '<div class="section-card" data-tipping-contour-ccw-host="S1-Slice-1">'
        "<h2>未测混杂二维临界翻转等高线矩阵（纯解析 Ding &amp; VanderWeele · S1-Slice 1）</h2>"
        + render_tipping_point_contour_html_card(contour, svg_markup=svg_text)
        + "</div>"
    )
    for ccw_html_rel in ("ccw_preview_report.html",):
        ccw_html_path = bundle_dir / ccw_html_rel
        if os.path.lexists(ccw_html_path) and not os.path.islink(ccw_html_path) and ccw_html_path.is_file():
            _assert_contained_in_dir(bundle_dir, ccw_html_path)
            raw_html = ccw_html_path.read_text(encoding="utf-8")
            if 'data-tipping-contour-slice="S1-Slice-1"' not in raw_html:
                anchor = "</div>\n<script>"
                if anchor in raw_html:
                    patched_html = raw_html.replace(anchor, f"  {ccw_card_html}\n{anchor}", 1)
                elif "</body>" in raw_html:
                    patched_html = raw_html.replace("</body>", f"{ccw_card_html}\n</body>", 1)
                else:
                    patched_html = raw_html + "\n" + ccw_card_html
                _atomic_write_file(ccw_html_path, patched_html.encode("utf-8"))
                updated_rel_files.append(ccw_html_rel)
                rep_alias = bundle_dir / "report.html"
                if os.path.lexists(rep_alias) and not os.path.islink(rep_alias) and rep_alias.is_file():
                    _assert_contained_in_dir(bundle_dir, rep_alias)
                    _atomic_write_file(rep_alias, patched_html.encode("utf-8"))
                    updated_rel_files.append("report.html")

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
        for rel_name in updated_rel_files:
            prev_sha[rel_name] = sha256_file(bundle_dir / rel_name)
        prev_man["output_sha256"] = {k: prev_sha[k] for k in sorted(prev_sha)}
        _atomic_write_file(prev_man_path, _encode_man(prev_man, force_compact=True))

    run_man_path = bundle_dir / "run_manifest.json"
    if os.path.lexists(run_man_path) and not os.path.islink(run_man_path) and run_man_path.is_file():
        _assert_contained_in_dir(bundle_dir, run_man_path)
        run_man = json.loads(run_man_path.read_text(encoding="utf-8"))
        out_paths = list(run_man.get("output_paths") or [])
        out_sha = dict(run_man.get("output_sha256") or {})
        for rel_name in updated_rel_files:
            if rel_name not in out_paths:
                out_paths.append(rel_name)
            out_sha[rel_name] = sha256_file(bundle_dir / rel_name)
        run_man["output_paths"] = sorted(out_paths)
        run_man["output_sha256"] = {k: out_sha[k] for k in sorted(out_sha)}
        _atomic_write_file(run_man_path, _encode_man(run_man, force_compact=compact_manifests or has_prev_man))

    return {
        "contour": contour,
        "summary": summary,
        "contour_json_sha256": sha256_file(dest_json),
        "contour_svg_sha256": sha256_file(dest_svg),
    }


def tipping_contour_command(
    *,
    rr: float | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
    measure_type: str = "RR_CIF",
    measure_label: str | None = None,
    horizon_days: float | None = None,
    run_dir: Path | None = None,
    out_json: Path | None = None,
    out_svg: Path | None = None,
) -> dict[str, Any]:
    """CLI handler for ``python -m emulatrx_tte tipping-contour``."""
    assert_tipping_contour_enabled()

    if out_json is not None:
        check_destination(out_json)
    if out_svg is not None:
        check_destination(out_svg)
    if out_json is not None and out_svg is not None and out_json.resolve() == out_svg.resolve():
        raise ContractError("INVALID_TIPPING_CLI_ARGS", "INVALID_TIPPING_CLI_ARGS: --out-json and --out-svg must be distinct paths")

    if (run_dir is None) == (rr is None):
        raise ContractError(
            "INVALID_TIPPING_CLI_ARGS",
            "INVALID_TIPPING_CLI_ARGS: specify either scalar '--rr <float>' or '--run-dir <path>', not both or neither.",
        )
    if run_dir is not None and (ci_low is not None or ci_high is not None):
        raise ContractError(
            "INVALID_TIPPING_CLI_ARGS",
            "INVALID_TIPPING_CLI_ARGS: '--ci-low' and '--ci-high' cannot be combined with '--run-dir'.",
        )

    if not isinstance(measure_type, str) or isinstance(measure_type, bool) or measure_type.strip().upper() not in _ALLOWED_RATIO_MEASURES:
        raise ContractError(
            "UNSUPPORTED_TIPPING_MEASURE",
            f"UNSUPPORTED_TIPPING_MEASURE: '{measure_type}' is not a supported positive risk-ratio measure "
            f"(allowed: {sorted(_ALLOWED_RATIO_MEASURES.keys())}).",
        )

    if run_dir is not None:
        contour = load_tipping_contour_from_run_dir(
            run_dir,
            horizon_days=horizon_days,
            measure_label=measure_label,
        )
    else:
        contour = compute_tipping_point_contour(
            rr,
            ci_low=ci_low,
            ci_high=ci_high,
            measure=measure_type,
            measure_label=measure_label,
            horizon_days=horizon_days,
        )

    svg_bytes = (render_tipping_point_contour_svg(contour) + "\n").encode("utf-8")
    contour_bytes = json_bytes(contour)

    if out_json is not None:
        _atomic_write_file(out_json, contour_bytes, allow_overwrite=False)
    if out_svg is not None:
        _atomic_write_file(out_svg, svg_bytes, allow_overwrite=False)

    response = dict(contour)
    response["status"] = "tipping_point_contour_computed"
    response["contour_json_sha256"] = sha256_bytes(contour_bytes)
    response["contour_svg_sha256"] = sha256_bytes(svg_bytes)
    if out_json is not None:
        response["out_json_path"] = str(out_json)
    if out_svg is not None:
        response["out_svg_path"] = str(out_svg)
    return response


__all__ = [
    "CI_CROSSES_NULL_NOTE_ZH",
    "POINT_AT_NULL_NOTE_ZH",
    "TIPPING_CONTOUR_ARTIFACTS",
    "TIPPING_CONTOUR_DISCLAIMER_ZH",
    "TIPPING_CONTOUR_ENV_FLAG",
    "TIPPING_CONTOUR_JSON_FILENAME",
    "TIPPING_CONTOUR_SCHEMA_VERSION",
    "TIPPING_CONTOUR_SLICE",
    "TIPPING_CONTOUR_SVG_FILENAME",
    "assert_no_tipping_row_level_data",
    "assert_tipping_contour_enabled",
    "attach_tipping_contour_to_bundle_dir",
    "build_tipping_sensitivity_summary",
    "compute_tipping_point_contour",
    "ding_vanderweele_bounding_factor",
    "ding_vanderweele_hyperbola_rr_uy",
    "extract_tipping_contour_from_estimates",
    "is_tipping_contour_enabled",
    "load_tipping_contour_from_run_dir",
    "render_tipping_point_contour_html_card",
    "render_tipping_point_contour_svg",
    "tipping_contour_command",
]
