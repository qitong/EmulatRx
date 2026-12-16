"""Analytical Ding & VanderWeele (2016, 2017) 2D tipping-point contour matrix with conditional partial-association covariate benchmarks (EmulatRx-S1 Slice 1 + Slice 2).

Scope & methodological invariants (Issue #32: S1-Slice 1 + S1-Slice 2):
- Pure analytical foundation (S1-Slice 1 zero-drift invariant):
  - Computes exact closed-form 2D unmeasured-confounding bounding-factor contours ``(RR_UD, RR_UY)``
    on the symmetric risk-ratio scale ``RR* >= 1`` (where ``RR* = RR_obs`` if ``RR_obs >= 1`` else ``1 / RR_obs``):
      ``BF(RR_UD, RR_UY) = (RR_UD * RR_UY) / (RR_UD + RR_UY - 1)``
      ``RR_UY(RR_UD; RR*) = RR* * (RR_UD - 1) / (RR_UD - RR*),   RR_UD > RR*``
  - Verifies exact diagonal equivalence ``RR_UD = RR_UY = E = RR* + sqrt(RR* * (RR* - 1))`` against
    ``emulatrx_tte.evalue.compute_evalue`` (relative error ``< 1e-12``, strict contract ``< 1e-6``)
    without modifying ``emulatrx_tte/evalue.py``.
  - Analytical curve points, diagonal anchors, asymptotes, and ``axis_domain`` remain 100% identical
    point-by-point regardless of whether measured-covariate benchmarks are provided or omitted.
- Measured baseline covariate empirical benchmarks (S1-Slice 2):
  - Strictly restricted to pre-``time_zero`` / pre-landmark baseline covariates (never post-``time_zero``
    follow-up variables, weights, or subject identifier columns).
  - Binary covariates (``{0, 1}``): ``1 vs 0`` contrast (``contrast_type = "binary_1_vs_0"``).
  - Continuous covariates: standardized interquartile range ``P75 vs P25`` contrast
    (``contrast_type = "continuous_iqr_p75_vs_p25"``, recording aggregate ``p25``, ``p75``, ``iqr_span``
    only — zero row-level patient arrays or subject IDs).
  - Conditional partial association models (not bare univariate leave-one-out):
    - Conditional exposure model ``P(T = 1 | X_j, X_{-j})`` (multivariable logistic regression with
      standardized g-computation risk-ratio projection ``RR_CD,j``, folded to ``[1, inf)`` with
      ``raw_direction_cd`` preserved).
    - Conditional outcome model ``R_1(t* | T, X_j, X_{-j})`` on the primary-event cumulative-incidence
      scale. Survival cohorts fit a multivariable Breslow cause-specific Cox model for the primary event
      (``event == 1``). When competing events (``event == 2`` or any other non-primary event) occur by
      horizon ``t*``, a second cause-specific Cox model is fit for the competing event and ``RR_CY`` is
      the standardized primary-event CIF
      ``sum_{t_k <= t*} S(t_k- | X) dLambda_1(t_k | X)``, where
      ``S(t_k- | X) = exp(-(Lambda_1(t_k-) exp(eta_1) + Lambda_2(t_k-) exp(eta_2)))`` and both cumulative
      hazards are the right-continuous left limits (strictly ``t < t_k``). When the competing-event count
      by ``t*`` is 0, this reduces to ``1 - exp(-Lambda_1(t*) exp(eta_1))``. Binary outcomes use a
      multivariable logistic g-computation risk ratio. Ratios fold to ``[1, inf)`` with ``raw_direction_cy``
      preserved. A horizon with zero primary events keeps ``Lambda_1(t*) = 0`` and skips ``RR_CY``
      (``NO_EVENTS_BY_HORIZON``); later event times and ``exp(beta)`` are never substituted.
  - Fail-closed covariate admission: benchmarks are computed only from an explicit modeled baseline
    covariate list. A protocol that omits ``covariates`` (or supplies an empty list) records
    ``measured_covariate_benchmarks_included = false`` and does not infer columns from the CSV.
    Identifier aliases and post-time-zero names are rejected even when numeric.
  - Fail-closed degeneracy handling: zero-variance, constant, ``IQR == 0``, collinear/rank-deficient,
    complete/quasi-complete separation, non-finite columns, or no primary events by the horizon never
    crash or emit bogus coordinates; they are recorded in ``skipped_covariates`` with explicit reason
    codes (``ZERO_VARIANCE_OR_ZERO_IQR``, ``COLLINEAR_OR_SEPARATED``, ``NON_FINITE_ESTIMATE``,
    ``NO_EVENTS_BY_HORIZON``), gracefully falling back to
    ``measured_covariate_benchmarks_included = False`` when all covariates degenerate.
  - Mandatory Cinelli & Hazlett (2020) collinearity anti-misinterpretation warning across JSON, SVG,
    HTML cards, and Section 2.4 of the one-page clinician executive dossier.
- Degenerate 95% CI, gate-blocked & privacy guardrails:
  - When ``ci_low <= 1.0 <= ci_high``, sets ``ci_crosses_null = True``, ``evalue_ci_limit = 1.0``,
    ``rr_star_ci = 1.0``, ``ci_curve_points = []``, omits any misleading CI hyperbola from SVG, and
    retains point-estimate curve and valid measured benchmarks.
  - Upstream diagnostic gate failure (``exit 3`` / ``gate_status == "blocked"``) emits ZERO contours
    and ZERO covariate benchmarks.
"""

from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import uuid

import numpy as np
import pandas as pd
from scipy.special import expit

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
TIPPING_CONTOUR_SLICE = "S1-Slice-2"
BENCHMARK_METHOD_CONDITIONAL_IQR = "conditional_partial_association_iqr"

COLLINEARITY_WARNING_ZH = (
    "已测协变量标尺采用条件偏关联估算（连续变量按 P75 vs P25 四分位距对比），仅作相对量级直觉参考；"
    "高度共线性协变量的条件关联可能被其他变量分摊低估（Cinelli & Hazlett 批评），"
    "绝不构成未测混杂强度上界或因果无混杂证明。"
)

TIPPING_CONTOUR_DISCLAIMER_ZH = (
    "高 E-value 绝不证明不存在未测混杂，仅表示将当前观测比率关联推向无效线（RR = 1.0）所需的最小未测混杂关联强度数学下界，"
    "不构成真实临床因果疗效证据；当前未叠加有效已测基线协变量条件偏关联标尺，"
    "仅展示无模型假设的纯解析 Ding & VanderWeele 二维临界翻转等高线。"
)

TIPPING_CONTOUR_BENCHMARK_DISCLAIMER_ZH = (
    "高 E-value 绝不证明不存在未测混杂，仅表示将当前观测比率关联推向无效线（RR = 1.0）所需的最小未测混杂关联强度数学下界，"
    "不构成真实临床因果疗效证据；"
    + COLLINEARITY_WARNING_ZH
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

_ALLOWED_SKIP_REASON_CODES = frozenset(
    {
        "ZERO_VARIANCE_OR_ZERO_IQR",
        "COLLINEAR_OR_SEPARATED",
        "NON_FINITE_ESTIMATE",
        "NO_EVENTS_BY_HORIZON",
    }
)

_BENCHMARK_UNAVAILABLE_NO_EXPLICIT_COVARIATES = "NO_EXPLICIT_MODELED_BASELINE_COVARIATES"
_BENCHMARK_OUTCOME_META_KEYS = (
    "benchmark_unavailable_reason",
    "benchmark_unavailable_detail",
    "rr_cy_scale",
    "rr_cy_standardization",
)

_ALLOWED_CONTRAST_TYPES = frozenset(
    {
        "binary_1_vs_0",
        "continuous_iqr_p75_vs_p25",
    }
)

_ALLOWED_RAW_DIRECTIONS = frozenset({"positive", "negative", "neutral"})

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

_PROHIBITED_BENCHMARK_COVARIATE_NAMES = (
    _PROHIBITED_ROW_AND_ID_KEYS
    | frozenset(
        {
            "simulation_or_data_label",
            "simulation_label",
            "treatment_arm",
            "treatment_idx",
            "treatment",
            "initiation_day",
            "duration_day",
            "duration_since_landmark_day",
            "event_code",
            "outcome_event",
            "raw_weight",
            "normalized_weight",
            "weight",
            "weights",
            "analysis_weight",
            "propensity_score",
            "ps",
        }
    )
)

class TippingContractValueError(ContractError, ValueError):
    """Deterministic contract validation error satisfying both ``ContractError`` (CLI exit 2) and ``ValueError``."""


_SUBJECT_ID_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:SYN|SIM)-(?:[A-Za-z0-9_-]+|(?!\*(?:$|[^A-Za-z0-9_-])|\.\.\.(?:$|[^A-Za-z0-9_-]))\S+)",
    re.IGNORECASE,
)
_IDENTIFIER_ALIAS_EXACT = frozenset(
    {
        "id",
        "subjid",
        "usubjid",
        "subj_id",
        "subject_identifier",
        "subject_code",
        "subject_key",
        "subject_no",
        "subject_num",
        "subject_number",
        "subject_uuid",
        "subjectid",
        "patient_identifier",
        "patient_code",
        "patient_key",
        "patient_no",
        "patient_num",
        "patient_number",
        "patient_uuid",
        "patientid",
        "pat_id",
        "pt_id",
        "record_id",
        "record_identifier",
        "record_code",
        "record_key",
        "record_no",
        "record_number",
        "rec_id",
        "row_id",
        "rowid",
        "row_no",
        "row_number",
        "row_index",
        "mrn",
        "mrn_id",
        "mrn_no",
        "mrn_number",
        "medical_record_no",
        "medical_record_number",
        "medical_record_id",
        "person_id",
        "person_identifier",
        "individual_id",
        "individual_identifier",
        "participant_id",
        "participant_identifier",
        "member_id",
        "beneficiary_id",
        "enrollee_id",
        "patid",
        "ptid",
        "emr_id",
        "ehr_id",
        "chart_id",
        "chart_no",
        "encounter_id",
        "visit_id",
        "admission_id",
        "stay_id",
        "hadm_id",
        "icustay_id",
        "case_id",
        "case_code",
        "case_identifier",
        "study_subject_id",
        "national_id",
        "ssn",
    }
)
_IDENTIFIER_ALIAS_RE = re.compile(
    r"^(?:u?subj(?:ect)?|pat(?:ient)?|pt|person|participant|member|beneficiary|enrollee|rec(?:ord)?|row|individual|case|encounter|visit|admission|hospital|chart|mrn|ehr|emr)[_-]?(?:id|ids|identifier|identifiers|code|key|no|num|number|uuid|guid|idx)$",
    re.IGNORECASE,
)
_POST_TIME_ZERO_COVARIATE_RE = re.compile(
    r"(?:^|_)(?:future|followup|follow_up|post_time_zero|post_landmark|postbaseline|post_baseline|post_treatment|post_grace|after_time_zero|after_landmark|after_baseline|time_varying)(?:_|$)",
    re.IGNORECASE,
)
_SAFE_SVG_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_MAX_SCAN_DEPTH = 36
_MAX_SCAN_NODES = 25_000
_MAX_SCAN_BYTES = 4 * 1024 * 1024
_MAX_LABEL_CHARS = 300
_MAX_BENCHMARK_COVARIATES = 128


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


def _assert_no_subject_id_token(text: str, *, field_name: str) -> None:
    if _SUBJECT_ID_TOKEN_RE.search(text):
        raise TippingContractValueError(
            "ROW_LEVEL_DATA_PROHIBITED",
            f"ROW_LEVEL_DATA_PROHIBITED: subject identifier token detected in '{field_name}'.",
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
            if isinstance(cur, str):
                _assert_no_subject_id_token(cur, field_name=cur_ctx)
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
                _assert_no_subject_id_token(key_s, field_name=f"{cur_ctx}.{key_s}")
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
    _assert_no_subject_id_token(cleaned, field_name=name)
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


def _validate_finite_float(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TippingContractValueError("INVALID_TIPPING_INPUT", f"INVALID_TIPPING_INPUT: '{name}' cannot be a boolean")
    if isinstance(value, (np.floating, np.integer)):
        value = float(value)
    if not is_strict_number(value):
        raise TippingContractValueError(
            "INVALID_TIPPING_INPUT",
            f"INVALID_TIPPING_INPUT: '{name}' must be a finite number",
        )
    return float(value)


def _validate_positive_float(name: str, value: Any) -> float:
    val = _validate_finite_float(name, value)
    if val <= 0.0:
        raise TippingContractValueError(
            "INVALID_TIPPING_INPUT",
            f"INVALID_TIPPING_INPUT: '{name}' must be a finite positive number (> 0)",
        )
    return val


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


def _is_offset_column_name(col_name: str) -> bool:
    col_l = col_name.strip().lower()
    return col_l.endswith("__assessed_day_offset") or col_l.endswith("_assessed_day_offset") or col_l.endswith("__assessed_day")


def _is_identifier_alias_name(col_name: str) -> bool:
    """Reject subject/patient/record identifier aliases even when they are numeric and not on the exact key list."""
    low = col_name.strip().lower()
    if low in _IDENTIFIER_ALIAS_EXACT or low in _PROHIBITED_ROW_AND_ID_KEYS:
        return True
    if low.endswith("_identifier") or low.endswith("_mrn") or "subject_identifier" in low or "patient_identifier" in low:
        return True
    return _IDENTIFIER_ALIAS_RE.fullmatch(low) is not None


def _is_post_time_zero_covariate_name(col_name: str) -> bool:
    """Reject follow-up / post-time-zero column names even when no assessed-day offset metadata is present."""
    low = col_name.strip().lower()
    if _is_offset_column_name(low):
        return True
    return _POST_TIME_ZERO_COVARIATE_RE.search(low) is not None


def _assert_allowed_benchmark_covariate_name(name: str, *, context: str) -> str:
    cleaned = _validate_scalar_str(f"{context}.covariate", name, max_chars=128)
    if not cleaned:
        raise ContractError("INVALID_BENCHMARK_COVARIATE", f"INVALID_BENCHMARK_COVARIATE: empty covariate name in '{context}'.")
    low = cleaned.lower()
    if _is_identifier_alias_name(low):
        raise ContractError(
            "ROW_LEVEL_DATA_PROHIBITED",
            f"ROW_LEVEL_DATA_PROHIBITED: subject identifier field '{cleaned}' cannot be used as a benchmark covariate.",
        )
    if (
        low in _PROHIBITED_BENCHMARK_COVARIATE_NAMES
        or _is_post_time_zero_covariate_name(low)
        or low.startswith("ps__")
        or low.startswith("raw_weight__")
        or low.startswith("weight__")
    ):
        raise ContractError(
            "POST_TIME_ZERO_COVARIATE_PROHIBITED",
            f"POST_TIME_ZERO_COVARIATE_PROHIBITED: follow-up, treatment, weight, or identifier column '{cleaned}' cannot be used as a baseline covariate benchmark.",
        )
    return cleaned


def _format_contrast_span_label_zh(
    contrast_type: str,
    *,
    p25: float | None,
    p75: float | None,
    iqr_span: float | None,
) -> str:
    if contrast_type == "binary_1_vs_0":
        return "1 vs 0（二元）"
    assert p25 is not None and p75 is not None and iqr_span is not None
    return f"P75 vs P25（IQR = {iqr_span:.4f}；[{p25:.4f}, {p75:.4f}]）"


def _normalize_benchmark_records(
    raw_benchmarks: list[dict[str, Any]] | None,
    raw_skipped: list[dict[str, Any]] | None,
    *,
    axis_max: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate and canonicalize aggregate measured-covariate benchmark and skipped-covariate lists."""
    norm_benchmarks: list[dict[str, Any]] = []
    if raw_benchmarks is not None:
        if not isinstance(raw_benchmarks, list):
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                "INVALID_TIPPING_INPUT: measured_covariate_benchmarks must be a list of aggregate dicts when provided.",
            )
        if len(raw_benchmarks) > _MAX_BENCHMARK_COVARIATES:
            raise ContractError(
                "TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED",
                f"TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED: measured_covariate_benchmarks exceeds limit ({_MAX_BENCHMARK_COVARIATES}).",
            )
        seen_names: set[str] = set()
        for idx, item in enumerate(raw_benchmarks):
            ctx = f"measured_covariate_benchmarks[{idx}]"
            if not isinstance(item, dict):
                raise ContractError("INVALID_TIPPING_INPUT", f"INVALID_TIPPING_INPUT: {ctx} must be a dict.")
            assert_no_tipping_row_level_data(item, context=ctx)
            cov_name = _assert_allowed_benchmark_covariate_name(item.get("covariate"), context=ctx)
            if cov_name in seen_names:
                raise ContractError(
                    "INVALID_TIPPING_INPUT",
                    f"INVALID_TIPPING_INPUT: duplicate covariate '{cov_name}' in measured_covariate_benchmarks.",
                )
            seen_names.add(cov_name)

            raw_lbl = item.get("label")
            lbl = _validate_scalar_str(f"{ctx}.label", raw_lbl) if raw_lbl is not None else cov_name
            if not lbl:
                lbl = cov_name

            c_type = _validate_scalar_str(f"{ctx}.contrast_type", item.get("contrast_type"))
            if c_type not in _ALLOWED_CONTRAST_TYPES:
                raise ContractError(
                    "INVALID_TIPPING_INPUT",
                    f"INVALID_TIPPING_INPUT: {ctx}.contrast_type must be one of {sorted(_ALLOWED_CONTRAST_TYPES)}, got {c_type!r}.",
                )

            if c_type == "binary_1_vs_0":
                cov_kind = "binary"
                p25_val: float | None = None
                p75_val: float | None = None
                iqr_val: float | None = None
            else:
                cov_kind = "continuous"
                if item.get("p25") is None or item.get("p75") is None:
                    raise ContractError(
                        "INVALID_TIPPING_INPUT",
                        f"INVALID_TIPPING_INPUT: continuous benchmark '{cov_name}' requires finite p25 and p75.",
                    )
                p25_val = _validate_finite_float(f"{ctx}.p25", item.get("p25"))
                p75_val = _validate_finite_float(f"{ctx}.p75", item.get("p75"))
                derived_iqr = p75_val - p25_val
                if derived_iqr <= 0.0:
                    raise ContractError(
                        "INVALID_TIPPING_INPUT",
                        f"INVALID_TIPPING_INPUT: continuous benchmark '{cov_name}' requires p75 > p25 (got [{p25_val}, {p75_val}]).",
                    )
                if item.get("iqr_span") is not None:
                    iqr_val = _validate_positive_float(f"{ctx}.iqr_span", item.get("iqr_span"))
                    if abs(iqr_val - derived_iqr) > max(1e-4, 1e-4 * abs(derived_iqr)):
                        raise ContractError(
                            "INVALID_TIPPING_INPUT",
                            f"INVALID_TIPPING_INPUT: '{cov_name}' iqr_span ({iqr_val}) does not match p75 - p25 ({derived_iqr}).",
                        )
                else:
                    iqr_val = float(derived_iqr)

            rr_cd = _validate_positive_float(f"{ctx}.rr_cd", item.get("rr_cd"))
            rr_cy = _validate_positive_float(f"{ctx}.rr_cy", item.get("rr_cy"))
            if rr_cd < 1.0 or rr_cy < 1.0:
                raise ContractError(
                    "INVALID_TIPPING_INPUT",
                    f"INVALID_TIPPING_INPUT: '{cov_name}' rr_cd ({rr_cd}) and rr_cy ({rr_cy}) must be folded to >= 1.0.",
                )

            raw_rr_cd = (
                _validate_positive_float(f"{ctx}.raw_rr_cd", item.get("raw_rr_cd"))
                if item.get("raw_rr_cd") is not None
                else rr_cd
            )
            raw_rr_cy = (
                _validate_positive_float(f"{ctx}.raw_rr_cy", item.get("raw_rr_cy"))
                if item.get("raw_rr_cy") is not None
                else rr_cy
            )

            dir_cd = (
                _validate_scalar_str(f"{ctx}.raw_direction_cd", item.get("raw_direction_cd"))
                if item.get("raw_direction_cd") is not None
                else ("neutral" if abs(raw_rr_cd - 1.0) <= 1e-12 else ("positive" if raw_rr_cd > 1.0 else "negative"))
            )
            dir_cy = (
                _validate_scalar_str(f"{ctx}.raw_direction_cy", item.get("raw_direction_cy"))
                if item.get("raw_direction_cy") is not None
                else ("neutral" if abs(raw_rr_cy - 1.0) <= 1e-12 else ("positive" if raw_rr_cy > 1.0 else "negative"))
            )
            if dir_cd not in _ALLOWED_RAW_DIRECTIONS or dir_cy not in _ALLOWED_RAW_DIRECTIONS:
                raise ContractError(
                    "INVALID_TIPPING_INPUT",
                    f"INVALID_TIPPING_INPUT: raw_direction must be one of {sorted(_ALLOWED_RAW_DIRECTIONS)}.",
                )

            bf_j = ding_vanderweele_bounding_factor(rr_cd, rr_cy)
            span_lbl = _format_contrast_span_label_zh(c_type, p25=p25_val, p75=p75_val, iqr_span=iqr_val)
            norm_benchmarks.append(
                {
                    "covariate": cov_name,
                    "label": lbl,
                    "covariate_type": cov_kind,
                    "contrast_type": c_type,
                    "contrast_span_label_zh": span_lbl,
                    "p25": p25_val,
                    "p75": p75_val,
                    "iqr_span": iqr_val,
                    "rr_cd": float(rr_cd),
                    "rr_cy": float(rr_cy),
                    "raw_rr_cd": float(raw_rr_cd),
                    "raw_rr_cy": float(raw_rr_cy),
                    "raw_direction_cd": dir_cd,
                    "raw_direction_cy": dir_cy,
                    "bounding_factor": float(bf_j),
                    "clipped_to_axis_domain": bool(rr_cd > axis_max or rr_cy > axis_max),
                }
            )

    norm_skipped: list[dict[str, Any]] = []
    if raw_skipped is not None:
        if not isinstance(raw_skipped, list):
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                "INVALID_TIPPING_INPUT: skipped_covariates must be a list of dicts when provided.",
            )
        if len(raw_skipped) > _MAX_BENCHMARK_COVARIATES:
            raise ContractError(
                "TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED",
                f"TIPPING_PAYLOAD_COMPLEXITY_EXCEEDED: skipped_covariates exceeds limit ({_MAX_BENCHMARK_COVARIATES}).",
            )
        for idx, item in enumerate(raw_skipped):
            ctx = f"skipped_covariates[{idx}]"
            if not isinstance(item, dict):
                raise ContractError("INVALID_TIPPING_INPUT", f"INVALID_TIPPING_INPUT: {ctx} must be a dict.")
            assert_no_tipping_row_level_data(item, context=ctx)
            cov_name = _assert_allowed_benchmark_covariate_name(item.get("covariate"), context=ctx)
            rcode = _validate_scalar_str(f"{ctx}.reason_code", item.get("reason_code"))
            if rcode not in _ALLOWED_SKIP_REASON_CODES:
                raise ContractError(
                    "INVALID_TIPPING_INPUT",
                    f"INVALID_TIPPING_INPUT: {ctx}.reason_code must be one of {sorted(_ALLOWED_SKIP_REASON_CODES)}, got {rcode!r}.",
                )
            detail = _validate_scalar_str(
                f"{ctx}.detail",
                item.get("detail") if item.get("detail") is not None else rcode,
            )
            norm_skipped.append(
                {
                    "covariate": cov_name,
                    "reason_code": rcode,
                    "detail": detail,
                }
            )

    return norm_benchmarks, norm_skipped


def _benchmark_outcome_metadata(bench_res: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(bench_res, dict):
        return None
    meta = {key: bench_res[key] for key in _BENCHMARK_OUTCOME_META_KEYS if bench_res.get(key) is not None}
    if meta.get("rr_cy_scale") is not None and "rr_cy_standardization" not in meta:
        meta["rr_cy_standardization"] = _rr_cy_standardization_payload(
            scale=str(meta["rr_cy_scale"]),
            n_primary_by_horizon=int(bench_res.get("n_primary_events_by_horizon") or 0),
            n_competing_by_horizon=int(bench_res.get("n_competing_events_by_horizon") or 0),
            horizon_t=_finite_scalar_or_none(bench_res.get("horizon_t", bench_res.get("horizon_days"))),
        )
    return meta or None


def _attach_benchmarks_to_contour(
    contour: dict[str, Any],
    raw_benchmarks: list[dict[str, Any]] | None,
    raw_skipped: list[dict[str, Any]] | None,
    *,
    outcome_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach validated benchmark metadata without altering analytical curves, anchors, or axis_domain."""
    domain = contour.get("axis_domain") if isinstance(contour.get("axis_domain"), dict) else {}
    axis_max = float(domain.get("rr_ud_max") or 3.5)
    norm_benchmarks, norm_skipped = _normalize_benchmark_records(
        raw_benchmarks,
        raw_skipped,
        axis_max=axis_max,
    )
    included = len(norm_benchmarks) > 0
    contour["measured_covariate_benchmarks_included"] = included
    contour["benchmark_method"] = BENCHMARK_METHOD_CONDITIONAL_IQR
    contour["measured_covariate_benchmarks"] = norm_benchmarks
    contour["skipped_covariates"] = norm_skipped
    contour["collinearity_warning"] = COLLINEARITY_WARNING_ZH
    contour["disclaimer"] = TIPPING_CONTOUR_BENCHMARK_DISCLAIMER_ZH if included else TIPPING_CONTOUR_DISCLAIMER_ZH
    if isinstance(outcome_metadata, dict):
        for key in _BENCHMARK_OUTCOME_META_KEYS:
            if outcome_metadata.get(key) is not None:
                contour[key] = outcome_metadata[key]
    return contour


def load_benchmarks_from_json_payload(payload: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse an aggregate covariate benchmark JSON payload (list or object) fail-closed against row-level data."""
    assert_no_tipping_row_level_data(payload, context="benchmarks_json")
    if isinstance(payload, list):
        raw_bench = payload
        raw_skip: list[dict[str, Any]] = []
    elif isinstance(payload, dict):
        if "measured_covariate_benchmarks" not in payload and "skipped_covariates" not in payload:
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                "INVALID_TIPPING_INPUT: benchmarks JSON object must contain 'measured_covariate_benchmarks' and/or 'skipped_covariates'.",
            )
        raw_bench = payload.get("measured_covariate_benchmarks") if payload.get("measured_covariate_benchmarks") is not None else []
        raw_skip = payload.get("skipped_covariates") if payload.get("skipped_covariates") is not None else []
    else:
        raise ContractError(
            "INVALID_TIPPING_INPUT",
            "INVALID_TIPPING_INPUT: benchmarks JSON must be a JSON object or array of aggregate benchmark entries.",
        )
    return _normalize_benchmark_records(raw_bench, raw_skip, axis_max=3.5)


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
    measured_covariate_benchmarks: list[dict[str, Any]] | None = None,
    skipped_covariates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute analytical Ding & VanderWeele (2016) 2D tipping-point contour data with optional conditional covariate benchmarks."""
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
            "measured_covariate_benchmarks": measured_covariate_benchmarks,
            "skipped_covariates": skipped_covariates,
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

    # Zero-drift invariant: axis_max and sampled hyperbola points depend ONLY on (evalue_point, rr_star_point, rr_star_ci).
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

    contour: dict[str, Any] = {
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
        "benchmark_method": BENCHMARK_METHOD_CONDITIONAL_IQR,
        "measured_covariate_benchmarks": [],
        "skipped_covariates": [],
        "collinearity_warning": COLLINEARITY_WARNING_ZH,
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
    return _attach_benchmarks_to_contour(contour, measured_covariate_benchmarks, skipped_covariates)


def _compact_benchmark_entry_for_summary(item: dict[str, Any]) -> dict[str, Any]:
    """Build a compact, losslessly re-hydratable aggregate benchmark dict for ``estimates['tipping_point_sensitivity']``."""
    entry: dict[str, Any] = {
        "covariate": item["covariate"],
        "contrast_type": item["contrast_type"],
        "rr_cd": round(float(item["rr_cd"]), 8),
        "rr_cy": round(float(item["rr_cy"]), 8),
        "raw_rr_cd": round(float(item["raw_rr_cd"]), 8),
        "raw_rr_cy": round(float(item["raw_rr_cy"]), 8),
        "raw_direction_cd": item["raw_direction_cd"],
        "raw_direction_cy": item["raw_direction_cy"],
        "bounding_factor": round(float(item["bounding_factor"]), 8),
    }
    if item.get("label") and item["label"] != item["covariate"]:
        entry["label"] = item["label"]
    if item["contrast_type"] == "continuous_iqr_p75_vs_p25":
        entry["p25"] = round(float(item["p25"]), 8)
        entry["p75"] = round(float(item["p75"]), 8)
        entry["iqr_span"] = round(float(item["iqr_span"]), 8)
    return entry


def _compact_skipped_entry_for_summary(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "covariate": item["covariate"],
        "reason_code": item["reason_code"],
    }


def build_tipping_sensitivity_summary(contour: dict[str, Any]) -> dict[str, Any]:
    """Extract compact, backward-compatible ``tipping_point_sensitivity`` metadata (zero inline SVG bloat)."""
    assert_no_tipping_row_level_data(contour, context="build_tipping_sensitivity_summary")
    bench_included = bool(contour.get("measured_covariate_benchmarks_included"))
    raw_bench = contour.get("measured_covariate_benchmarks") if isinstance(contour.get("measured_covariate_benchmarks"), list) else []
    raw_skip = contour.get("skipped_covariates") if isinstance(contour.get("skipped_covariates"), list) else []
    bench_list = [_compact_benchmark_entry_for_summary(b) for b in raw_bench if isinstance(b, dict)]
    skip_list = [_compact_skipped_entry_for_summary(s) for s in raw_skip if isinstance(s, dict)]

    compact_disclaimer = (
        "高 E-value 绝不证明不存在未测混杂，仅表示推向无效线（RR = 1.0）所需最小关联下界，不构成因果疗效证据；"
        "条件偏关联协变量标尺受共线性分摊影响（Cinelli & Hazlett 批评），详见 collinearity_warning。"
        if bench_included
        else TIPPING_CONTOUR_DISCLAIMER_ZH
    )
    summary: dict[str, Any] = {
        "schema_version": str(contour.get("schema_version") or TIPPING_CONTOUR_SCHEMA_VERSION),
        "slice": str(contour.get("slice") or TIPPING_CONTOUR_SLICE),
        "method": str(contour.get("method") or "ding_vanderweele_2016_analytical_bounding_factor"),
        "measure": contour.get("measure"),
        "measure_label": contour.get("measure_label"),
        "contrast_label": contour.get("contrast_label"),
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
        "measured_covariate_benchmarks_included": bench_included,
        "benchmark_method": str(contour.get("benchmark_method") or BENCHMARK_METHOD_CONDITIONAL_IQR),
        "measured_covariate_benchmarks": bench_list,
        "skipped_covariates": skip_list,
        "collinearity_warning": str(contour.get("collinearity_warning") or COLLINEARITY_WARNING_ZH),
        "ci_status_note_zh": contour.get("ci_status_note_zh"),
        "disclaimer": compact_disclaimer,
        "artifacts": {
            "contour_json": TIPPING_CONTOUR_JSON_FILENAME,
            "contour_svg": TIPPING_CONTOUR_SVG_FILENAME,
        },
        "contour_json_artifact": TIPPING_CONTOUR_JSON_FILENAME,
        "contour_svg_artifact": TIPPING_CONTOUR_SVG_FILENAME,
    }
    if contour.get("benchmark_unavailable_reason") is not None:
        summary["benchmark_unavailable_reason"] = contour["benchmark_unavailable_reason"]
    if contour.get("rr_cy_scale") is not None:
        summary["rr_cy_scale"] = contour["rr_cy_scale"]
    std_meta = contour.get("rr_cy_standardization")
    if isinstance(std_meta, dict):
        if std_meta.get("n_primary_events_by_horizon") is not None:
            summary["n_primary_events_by_horizon"] = int(std_meta["n_primary_events_by_horizon"])
        if std_meta.get("n_competing_events_by_horizon") is not None:
            summary["n_competing_events_by_horizon"] = int(std_meta["n_competing_events_by_horizon"])
        if std_meta.get("horizon_t") is not None:
            summary["horizon_t"] = float(std_meta["horizon_t"])
    if isinstance(contour.get("horizon_summaries"), list):
        compact_horizons: list[dict[str, Any]] = []
        for h_row in contour["horizon_summaries"]:
            if not isinstance(h_row, dict):
                continue
            compact_horizons.append(
                {
                    k: v
                    for k, v in h_row.items()
                    if k != "ci_status_note_zh"
                }
            )
        summary["horizon_summaries"] = compact_horizons
    return summary


# ---------------------------------------------------------------------------
# S1-Slice 2: Deterministic Conditional Partial-Association Covariate Engine
# ---------------------------------------------------------------------------


def _fit_logistic_newton(
    Z: np.ndarray,
    y: np.ndarray,
    *,
    max_iter: int = 60,
    tol: float = 1e-9,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Deterministic unpenalized MLE logistic regression via Newton-Raphson with backtracking line search.

    ``Z`` includes the leading intercept column ``1``. Returns ``(converged, coef, cov_matrix)``.
    """
    n, p = Z.shape
    if n <= p or p < 1:
        return False, np.full(p, np.nan), np.full((p, p), np.nan)

    p_bar = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
    beta = np.zeros(p, dtype=np.float64)
    beta[0] = math.log(p_bar / (1.0 - p_bar))

    def _loglik(b: np.ndarray) -> float:
        eta = Z @ b
        # Stable log-likelihood: sum(y * eta - log(1 + exp(eta)))
        pos = np.maximum(eta, 0.0)
        log1p_exp = pos + np.log1p(np.exp(-np.abs(eta)))
        return float(np.sum(y * eta - log1p_exp))

    ll_curr = _loglik(beta)
    converged = False
    info_mat = np.zeros((p, p), dtype=np.float64)

    for _ in range(max_iter):
        eta = Z @ beta
        if not np.all(np.isfinite(eta)) or float(np.max(np.abs(eta))) > 35.0:
            return False, beta, np.full((p, p), np.nan)
        prob = expit(eta)
        grad = Z.T @ (y - prob)
        w = prob * (1.0 - prob)
        info_mat = (Z * w[:, None]).T @ Z

        if not np.all(np.isfinite(info_mat)) or not np.all(np.isfinite(grad)):
            return False, beta, np.full((p, p), np.nan)

        grad_inf = float(np.max(np.abs(grad)))
        if grad_inf < tol:
            converged = True
            break

        try:
            cond_num = float(np.linalg.cond(info_mat))
        except np.linalg.LinAlgError:
            return False, beta, np.full((p, p), np.nan)
        if not math.isfinite(cond_num) or cond_num > 1e12:
            return False, beta, np.full((p, p), np.nan)

        try:
            step = np.linalg.solve(info_mat, grad)
        except np.linalg.LinAlgError:
            return False, beta, np.full((p, p), np.nan)
        if not np.all(np.isfinite(step)):
            return False, beta, np.full((p, p), np.nan)

        step_scale = float(np.max(np.abs(step)))
        if step_scale > 5.0:
            step = step * (5.0 / step_scale)

        alpha_ls = 1.0
        accepted = False
        directional = float(np.dot(grad, step))
        for _ls in range(25):
            cand = beta + alpha_ls * step
            ll_cand = _loglik(cand)
            if math.isfinite(ll_cand) and ll_cand >= ll_curr + 1e-4 * alpha_ls * max(directional, 0.0):
                beta = cand
                ll_curr = ll_cand
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            return False, beta, np.full((p, p), np.nan)

        if float(np.max(np.abs(alpha_ls * step))) < tol:
            eta = Z @ beta
            prob = expit(eta)
            w = prob * (1.0 - prob)
            info_mat = (Z * w[:, None]).T @ Z
            converged = True
            break

    if not converged:
        return False, beta, np.full((p, p), np.nan)

    try:
        cond_final = float(np.linalg.cond(info_mat))
        if not math.isfinite(cond_final) or cond_final > 1e12:
            return False, beta, np.full((p, p), np.nan)
        cov = np.linalg.inv(info_mat)
    except np.linalg.LinAlgError:
        return False, beta, np.full((p, p), np.nan)

    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) < 0.0):
        return False, beta, np.full((p, p), np.nan)
    return True, beta, cov


def _fit_cox_breslow_newton(
    Z: np.ndarray,
    time_vec: np.ndarray,
    event_vec: np.ndarray,
    *,
    max_iter: int = 60,
    tol: float = 1e-9,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Deterministic unpenalized multivariable Breslow Cox PH solver via Newton-Raphson.

    ``Z`` has shape ``(N, P)`` with no intercept column; ``event_vec`` is ``1.0`` for target event and ``0.0`` otherwise.
    Returns ``(converged, coef, cov_matrix)``.
    """
    n, p = Z.shape
    ev_mask = event_vec > 0.5
    n_events = int(np.sum(ev_mask))
    if n <= p or p < 1 or n_events < max(2, p + 1):
        return False, np.zeros(p, dtype=np.float64), np.full((p, p), np.nan)

    # Sort descending by time so risk set {i : t_i >= u_m} is prefix 0..last_idx(u_m)
    order_desc = np.argsort(-time_vec, kind="mergesort")
    t_desc = time_vec[order_desc]
    e_desc = ev_mask[order_desc]
    Z_desc = Z[order_desc]

    uniq_ev_times = np.unique(t_desc[e_desc])  # ascending unique event times
    # For each unique event time u_m, find last index in descending t_desc where t_desc >= u_m
    # Since -t_desc is ascending, searchsorted(-t_desc, -u_m, side="right") - 1 gives exact right boundary!
    neg_t_asc = -t_desc
    risk_end_idx = np.searchsorted(neg_t_asc, -uniq_ev_times, side="right") - 1

    # Aggregate event counts d_m and event covariate sums s_m for each unique event time u_m
    ev_times_only = t_desc[e_desc]
    Z_ev_only = Z_desc[e_desc]
    ev_group_idx = np.searchsorted(uniq_ev_times, ev_times_only)
    d_m = np.bincount(ev_group_idx, minlength=len(uniq_ev_times)).astype(np.float64)
    s_m = np.zeros((len(uniq_ev_times), p), dtype=np.float64)
    np.add.at(s_m, ev_group_idx, Z_ev_only)

    # Precompute outer products Z_i Z_i^T per row -> shape (N, P, P)
    ZZ_desc = Z_desc[:, :, None] * Z_desc[:, None, :]

    def _eval_obj(gamma: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        eta = Z_desc @ gamma
        if not np.all(np.isfinite(eta)) or float(np.max(np.abs(eta))) > 35.0:
            return -math.inf, np.full(p, np.nan), np.full((p, p), np.nan)
        c_shift = float(np.max(eta))
        w = np.exp(eta - c_shift)
        S0_all = np.cumsum(w)
        S1_all = np.cumsum(w[:, None] * Z_desc, axis=0)
        S2_all = np.cumsum(w[:, None, None] * ZZ_desc, axis=0)

        S0 = S0_all[risk_end_idx]
        S1 = S1_all[risk_end_idx]
        S2 = S2_all[risk_end_idx]
        if np.any(S0 <= 0.0):
            return -math.inf, np.full(p, np.nan), np.full((p, p), np.nan)

        ll = float(np.sum(np.sum(s_m * gamma[None, :], axis=1) - d_m * (c_shift + np.log(S0))))
        mean_Z = S1 / S0[:, None]
        grad = np.sum(s_m - d_m[:, None] * mean_Z, axis=0)
        cov_Z = (S2 / S0[:, None, None]) - (mean_Z[:, :, None] * mean_Z[:, None, :])
        info = np.sum(d_m[:, None, None] * cov_Z, axis=0)
        return ll, grad, info

    gamma = np.zeros(p, dtype=np.float64)
    ll_curr, grad, info_mat = _eval_obj(gamma)
    if not math.isfinite(ll_curr):
        return False, gamma, np.full((p, p), np.nan)

    converged = False
    for _ in range(max_iter):
        if not np.all(np.isfinite(grad)) or not np.all(np.isfinite(info_mat)):
            return False, gamma, np.full((p, p), np.nan)
        if float(np.max(np.abs(grad))) < tol:
            converged = True
            break

        try:
            cond_num = float(np.linalg.cond(info_mat))
        except np.linalg.LinAlgError:
            return False, gamma, np.full((p, p), np.nan)
        if not math.isfinite(cond_num) or cond_num > 1e12:
            return False, gamma, np.full((p, p), np.nan)

        try:
            step = np.linalg.solve(info_mat, grad)
        except np.linalg.LinAlgError:
            return False, gamma, np.full((p, p), np.nan)
        if not np.all(np.isfinite(step)):
            return False, gamma, np.full((p, p), np.nan)

        step_scale = float(np.max(np.abs(step)))
        if step_scale > 5.0:
            step = step * (5.0 / step_scale)

        alpha_ls = 1.0
        accepted = False
        directional = float(np.dot(grad, step))
        for _ls in range(25):
            cand = gamma + alpha_ls * step
            ll_cand, grad_cand, info_cand = _eval_obj(cand)
            if math.isfinite(ll_cand) and ll_cand >= ll_curr + 1e-4 * alpha_ls * max(directional, 0.0):
                gamma = cand
                ll_curr = ll_cand
                grad = grad_cand
                info_mat = info_cand
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            return False, gamma, np.full((p, p), np.nan)

        if float(np.max(np.abs(alpha_ls * step))) < tol:
            converged = True
            break

    if not converged:
        return False, gamma, np.full((p, p), np.nan)

    try:
        cond_final = float(np.linalg.cond(info_mat))
        if not math.isfinite(cond_final) or cond_final > 1e12:
            return False, gamma, np.full((p, p), np.nan)
        cov = np.linalg.inv(info_mat)
    except np.linalg.LinAlgError:
        return False, gamma, np.full((p, p), np.nan)

    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) < 0.0):
        return False, gamma, np.full((p, p), np.nan)
    return True, gamma, cov


def _breslow_baseline_increments(
    eta_centered: np.ndarray,
    time_vec: np.ndarray,
    event_vec: np.ndarray,
    horizon_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Breslow jumps ``(t_k, dLambda_0(t_k))`` for event times ``t_k <= horizon_t`` only.

    An empty set of events at or before the horizon returns empty arrays. Later event times are
    never substituted into the horizon baseline.
    """
    ev_mask = event_vec > 0.5
    order_desc = np.argsort(-time_vec, kind="mergesort")
    t_desc = time_vec[order_desc]
    e_desc = ev_mask[order_desc]
    eta_desc = eta_centered[order_desc]
    empty_t = np.zeros(0, dtype=np.float64)
    empty_d = np.zeros(0, dtype=np.float64)
    if not np.any(e_desc):
        return empty_t, empty_d

    uniq_ev_times = np.unique(t_desc[e_desc])
    h_val = float(horizon_t)
    eligible_times = uniq_ev_times[uniq_ev_times <= h_val]
    if len(eligible_times) == 0:
        return empty_t, empty_d

    neg_t_asc = -t_desc
    risk_end_idx = np.searchsorted(neg_t_asc, -eligible_times, side="right") - 1

    ev_times_only = t_desc[e_desc]
    in_h_mask = ev_times_only <= h_val
    ev_group_idx = np.searchsorted(eligible_times, ev_times_only[in_h_mask])
    d_m = np.bincount(ev_group_idx, minlength=len(eligible_times)).astype(np.float64)

    w = np.exp(eta_desc)
    S0_all = np.cumsum(w)
    S0 = S0_all[risk_end_idx]
    dlam = np.zeros(len(eligible_times), dtype=np.float64)
    valid = S0 > 0.0
    dlam[valid] = d_m[valid] / S0[valid]
    return eligible_times.astype(np.float64, copy=False), dlam


def _breslow_baseline_cumhaz_at_horizon(
    eta_centered: np.ndarray,
    time_vec: np.ndarray,
    event_vec: np.ndarray,
    horizon_t: float,
) -> float:
    """Compute Breslow baseline cumulative hazard ``Lambda_0(t*)`` for centered linear predictor ``eta_centered``.

    Stays at ``0.0`` when no events fall at or before ``t*``.
    """
    _times, dlam = _breslow_baseline_increments(eta_centered, time_vec, event_vec, horizon_t)
    if dlam.size == 0:
        return 0.0
    return float(np.sum(dlam))


def _standardized_primary_event_cif(
    eta1: np.ndarray,
    eta2: np.ndarray,
    times1: np.ndarray,
    dlam1: np.ndarray,
    times2: np.ndarray,
    dlam2: np.ndarray,
) -> np.ndarray:
    """Aalen–Johansen primary-event CIF at the last supplied jump, using left-limit cumulative hazards.

    ``CIF_1 = sum_k S(t_k- | X) * dLambda_1(t_k | X)`` with
    ``S(t_k- | X) = exp(-(Lambda_1(t_k-) exp(eta_1) + Lambda_2(t_k-) exp(eta_2)))``.
    ``Lambda_c(t_k-)`` sums jumps at times strictly less than ``t_k``.
    """
    eta1_arr = np.asarray(eta1, dtype=np.float64)
    eta2_arr = np.asarray(eta2, dtype=np.float64)
    n = int(eta1_arr.shape[0])
    if times1.size == 0:
        return np.zeros(n, dtype=np.float64)
    lam1_before = np.cumsum(dlam1) - dlam1
    if times2.size == 0:
        lam2_before = np.zeros(times1.shape[0], dtype=np.float64)
    else:
        cum2 = np.cumsum(dlam2)
        before_idx = np.searchsorted(times2, times1, side="left") - 1
        lam2_before = np.zeros(times1.shape[0], dtype=np.float64)
        ok = before_idx >= 0
        lam2_before[ok] = cum2[before_idx[ok]]
    exp_eta1 = np.exp(np.clip(eta1_arr, -35.0, 35.0))
    exp_eta2 = np.exp(np.clip(eta2_arr, -35.0, 35.0))
    cif = np.zeros(n, dtype=np.float64)
    chunk = 128
    for start in range(0, int(times1.shape[0]), chunk):
        stop = min(start + chunk, int(times1.shape[0]))
        l1 = lam1_before[start:stop]
        l2 = lam2_before[start:stop]
        dl = dlam1[start:stop]
        survival = np.exp(-(exp_eta1[:, None] * l1[None, :] + exp_eta2[:, None] * l2[None, :]))
        cif += np.sum(survival * (exp_eta1[:, None] * dl[None, :]), axis=1)
    return np.clip(cif, 0.0, 1.0)


def _rr_cy_standardization_payload(
    *,
    scale: str,
    n_primary_by_horizon: int,
    n_competing_by_horizon: int,
    horizon_t: float | None,
) -> dict[str, Any]:
    """JSON-serializable description of the primary-event CIF standardization used for ``RR_CY``."""
    return {
        "rr_cy_scale": scale,
        "primary_event": "event == 1 or the protocol primary_event_code",
        "competing_event": "event == 2 or any other non-primary observed event; censoring is excluded",
        "models": (
            "Cause-specific Cox models are fit for the primary event and, when competing events occur "
            "by t*, for the competing event. Both linear predictors are conditional on treatment and the "
            "active baseline covariates."
        ),
        "cif_formula": "CIF_1(t*|X) = sum_{t_k <= t*} S(t_k-|X) * dLambda_1(t_k|X) over observed primary event times",
        "event_free_survival": "S(t_k-|X) = exp(-(Lambda_1(t_k-) * exp(eta_1) + Lambda_2(t_k-) * exp(eta_2)))",
        "left_limit": "Baseline cumulative hazards are right-continuous and are evaluated strictly at t < t_k.",
        "no_competing_events_reduction": (
            "When the competing-event count by t* is 0, the primary-event CIF reduces to "
            "1 - exp(-Lambda_1(t*) * exp(eta_1))."
        ),
        "no_primary_events_by_horizon": (
            "When no primary event has time <= t*, Lambda_1(t*) stays 0 and RR_CY is skipped with "
            "NO_EVENTS_BY_HORIZON. Event times after t* and exp(beta) are never substituted."
        ),
        "n_primary_events_by_horizon": int(n_primary_by_horizon),
        "n_competing_events_by_horizon": int(n_competing_by_horizon),
        "horizon_t": None if horizon_t is None else float(horizon_t),
        "applied_scale": scale,
    }


def _no_explicit_baseline_covariate_benchmarks() -> dict[str, Any]:
    """Fail closed when the protocol does not name an explicit modeled baseline covariate list."""
    return {
        "measured_covariate_benchmarks_included": False,
        "benchmark_method": BENCHMARK_METHOD_CONDITIONAL_IQR,
        "measured_covariate_benchmarks": [],
        "skipped_covariates": [],
        "collinearity_warning": COLLINEARITY_WARNING_ZH,
        "benchmark_unavailable_reason": _BENCHMARK_UNAVAILABLE_NO_EXPLICIT_COVARIATES,
        "benchmark_unavailable_detail": (
            "协议未提供非空的显式已入模基线协变量列表。拒绝从 CSV 任意列自动推断标尺，"
            "标识符别名与 time_zero 之后的列即使为数值也不会进入基准。"
        ),
    }


def _has_binary_or_1d_separation(x: np.ndarray, is_binary: bool, target_bin: np.ndarray) -> bool:
    """Detect 2x2 zero-cell quasi-separation for binary covariates or 1D hyperplane separation for continuous covariates."""
    t1 = target_bin > 0.5
    t0 = ~t1
    if not np.any(t1) or not np.any(t0):
        return True
    if is_binary:
        x1 = x > 0.5
        x0 = ~x1
        c00 = int(np.sum(x0 & t0))
        c01 = int(np.sum(x0 & t1))
        c10 = int(np.sum(x1 & t0))
        c11 = int(np.sum(x1 & t1))
        return min(c00, c01, c10, c11) == 0
    x_t0 = x[t0]
    x_t1 = x[t1]
    return bool(float(np.max(x_t0)) <= float(np.min(x_t1)) or float(np.max(x_t1)) <= float(np.min(x_t0)))


def _has_cox_binary_zero_event_separation(x: np.ndarray, is_binary: bool, event_bin: np.ndarray) -> bool:
    """Detect binary zero-event or 1D disjoint-support separation for survival Cox PH without rejecting uncensored cohorts."""
    e1 = event_bin > 0.5
    if not np.any(e1):
        return True
    if is_binary:
        x1 = x > 0.5
        x0 = ~x1
        return int(np.sum(x0 & e1)) == 0 or int(np.sum(x1 & e1)) == 0
    e0 = ~e1
    if not np.any(e0):
        return False
    x_e0 = x[e0]
    x_e1 = x[e1]
    return bool(float(np.max(x_e0)) <= float(np.min(x_e1)) or float(np.max(x_e1)) <= float(np.min(x_e0)))


def _identify_worst_offending_index(
    coef_delta: np.ndarray,
    se_delta: np.ndarray,
    Z_std: np.ndarray,
) -> int:
    """Pick the deterministic 0-based active covariate index responsible for separation, non-finite values, or collinearity."""
    k = len(coef_delta)
    for idx in range(k):
        if not math.isfinite(float(coef_delta[idx])):
            return idx
    any_finite_se = any(math.isfinite(float(se_delta[i])) for i in range(k))
    scores = np.zeros(k, dtype=np.float64)
    for idx in range(k):
        cd = abs(float(coef_delta[idx]))
        se_v = float(se_delta[idx])
        if math.isfinite(se_v):
            scores[idx] = max(cd, se_v * 2.0)
        elif any_finite_se:
            scores[idx] = 1e9 + cd
        else:
            scores[idx] = cd
    best = int(np.argmax(scores))
    if scores[best] > 0.0:
        return best
    # Fallback: highest R^2 against other columns in Z_std
    worst_idx = k - 1
    min_resid = math.inf
    for idx in range(k):
        others = [j for j in range(k) if j != idx]
        if not others:
            return 0
        A = np.column_stack([np.ones(Z_std.shape[0]), Z_std[:, others]])
        q, _ = np.linalg.qr(A, mode="reduced")
        u = Z_std[:, idx]
        unorm = float(np.linalg.norm(u))
        if unorm <= 0.0:
            return idx
        u_unit = u / unorm
        r = u_unit - q @ (q.T @ u_unit)
        resid = float(np.dot(r, r))
        if resid < min_resid:
            min_resid = resid
            worst_idx = idx
    return worst_idx


def _resolve_primary_and_competing_event_indicators(
    cohort_df: pd.DataFrame,
    *,
    raw_primary_event_vec: np.ndarray,
    competing_event_vec: np.ndarray | None,
    excluded_cov_names: set[str],
    has_survival_duration: bool,
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 0/1 ``(primary_bin, competing_bin)`` indicators aligned to the analysis rows.

    - Supports multi-state status vectors in ``primary_event_vec`` (``0`` = censored, ``1`` = primary, ``>=2`` = competing)
      as well as binary ``0/1`` primary indicators.
    - Explicit ``competing_event_vec`` wins. Otherwise inspects ``event_code`` / ``event`` / ``event_status`` / ``status``
      columns (not in ``excluded_cov_names``) when ``has_survival_duration`` is True and marks positive non-primary codes
      (``event == 2`` and other non-primary events) as competing. Primary events are never also counted as competing.
    """
    raw_ev = np.asarray(raw_primary_event_vec, dtype=np.float64)
    inferred_comp: np.ndarray | None = None
    if has_survival_duration and np.any(raw_ev >= 1.5):
        primary = (raw_ev > 0.5) & (raw_ev < 1.5)
        inferred_comp = (raw_ev >= 1.5).astype(np.float64)
    else:
        primary = raw_ev > 0.5
    e_bin = primary.astype(np.float64)

    if competing_event_vec is not None:
        competing = np.asarray(competing_event_vec, dtype=np.float64)
        if competing.shape[0] != n_rows:
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                "INVALID_TIPPING_INPUT: competing_event_vec length mismatch.",
            )
        if not np.all(np.isfinite(competing)):
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                "INVALID_TIPPING_INPUT: competing_event_vec must be finite.",
            )
        c_bin = (competing > 0.5).astype(np.float64)
    elif inferred_comp is not None:
        c_bin = inferred_comp
    elif has_survival_duration:
        c_bin = np.zeros(n_rows, dtype=np.float64)
        for cand_col in ("event_code", "event", "event_status", "status"):
            if cand_col in cohort_df.columns and cand_col not in excluded_cov_names:
                ev = pd.to_numeric(cohort_df[cand_col], errors="coerce").to_numpy(dtype=np.float64)
                if ev.shape[0] != n_rows:
                    raise ContractError("INVALID_TIPPING_INPUT", f"INVALID_TIPPING_INPUT: {cand_col} length mismatch.")
                finite = np.isfinite(ev)
                c_bin[finite & (ev >= 1.5) & (~primary)] = 1.0
                break
    else:
        c_bin = np.zeros(n_rows, dtype=np.float64)
    c_bin = np.where(primary, 0.0, c_bin)
    return e_bin, c_bin


def _validate_competing_event_codes(
    competing_codes: Any,
    *,
    primary_code: Any = 1,
    censor_code: Any = 0,
    context: str = "outcomes.competing_event_codes",
) -> list[int] | None:
    """Strictly validate ``primary_event_code == 1``, ``censor_code == 0``, and ``competing_event_codes >= 2``."""
    if isinstance(primary_code, (bool, np.bool_)) or not isinstance(primary_code, (int, np.integer)) or int(primary_code) != 1:
        raise TippingContractValueError(
            "INVALID_OUTCOMES",
            "INVALID_OUTCOMES: outcomes.primary_event_code must be integer 1.",
        )
    if isinstance(censor_code, (bool, np.bool_)) or not isinstance(censor_code, (int, np.integer)) or int(censor_code) != 0:
        raise TippingContractValueError(
            "INVALID_OUTCOMES",
            "INVALID_OUTCOMES: outcomes.censor_code must be integer 0.",
        )
    if competing_codes is None:
        return None
    if not isinstance(competing_codes, (list, tuple)):
        raise TippingContractValueError(
            "INVALID_OUTCOMES",
            f"INVALID_OUTCOMES: {context} must be a list of integers >= 2.",
        )
    validated: list[int] = []
    for idx, code in enumerate(competing_codes):
        if isinstance(code, (bool, np.bool_)) or not isinstance(code, (int, np.integer)):
            raise TippingContractValueError(
                "INVALID_OUTCOMES",
                f"INVALID_OUTCOMES: {context}[{idx}] must be an integer >= 2 (got {code!r}).",
            )
        code_i = int(code)
        if code_i < 2 or code_i == int(censor_code) or code_i == int(primary_code):
            raise TippingContractValueError(
                "INVALID_OUTCOMES",
                f"INVALID_OUTCOMES: {context}[{idx}] ({code_i}) must be >= 2 and distinct from censor_code (0) and primary_event_code (1).",
            )
        if code_i in validated:
            raise TippingContractValueError(
                "INVALID_OUTCOMES",
                f"INVALID_OUTCOMES: duplicate competing event code {code_i} in {context}.",
            )
        validated.append(code_i)
    return validated


def _validate_pre_time_zero_assessed_day_offset(
    spec: dict[str, Any],
    *,
    covariate_name: str,
    landmark_day: float,
    context: str,
) -> int:
    """Require explicit pre-time-zero ``assessed_day_offset <= 0`` (integer-compatible, non-bool) on every baseline covariate."""
    if "assessed_day_offset" not in spec or spec.get("assessed_day_offset") is None:
        raise TippingContractValueError(
            "MISSING_COVARIATE_TIMING",
            f"MISSING_COVARIATE_TIMING: covariate '{covariate_name}' in '{context}' must explicitly declare pre-time-zero 'assessed_day_offset' (<= 0).",
        )
    raw_off = spec["assessed_day_offset"]
    if isinstance(raw_off, (bool, np.bool_)) or not isinstance(raw_off, (int, float, np.integer, np.floating)):
        raise TippingContractValueError(
            "INVALID_COVARIATE_TIMING",
            f"INVALID_COVARIATE_TIMING: '{context}.assessed_day_offset' for '{covariate_name}' must be an integer <= 0, got {raw_off!r}.",
        )
    off_f = float(raw_off)
    if not math.isfinite(off_f) or (not isinstance(raw_off, (int, np.integer)) and not off_f.is_integer()):
        raise TippingContractValueError(
            "INVALID_COVARIATE_TIMING",
            f"INVALID_COVARIATE_TIMING: '{context}.assessed_day_offset' for '{covariate_name}' must be an integer <= 0, got {raw_off!r}.",
        )
    off_i = int(off_f)
    if off_i > 0 or off_f > float(landmark_day):
        raise TippingContractValueError(
            "POST_TIME_ZERO_COVARIATE_PROHIBITED",
            f"POST_TIME_ZERO_COVARIATE_PROHIBITED: covariate '{covariate_name}' has assessed_day_offset={off_i} > 0; baseline covariate benchmarks require pre-time-zero measurement (assessed_day_offset <= 0).",
        )
    return off_i


def _validate_csv_assessed_day_offset_columns(
    cohort_df: pd.DataFrame,
    covariate_specs: list[dict[str, Any]],
    *,
    max_allowed_csv_offset: float,
) -> None:
    """Fail closed on any nonfinite (-inf, +inf, NaN), boolean, non-numeric, or post-time-zero CSV sidecar offset column."""
    target_names_lower = {
        str(sp.get("name", "")).strip().lower()
        for sp in covariate_specs
        if isinstance(sp, dict) and str(sp.get("name", "")).strip()
    }
    if not target_names_lower:
        return
    for col in cohort_df.columns:
        col_s = str(col).strip()
        col_l = col_s.lower()
        for suffix in ("__assessed_day_offset", "_assessed_day_offset", "__assessed_day"):
            if col_l.endswith(suffix) and len(col_s) > len(suffix):
                target_cov = col_s[: -len(suffix)]
                if target_cov.lower() in target_names_lower:
                    series_raw = cohort_df[col]
                    has_bool = str(series_raw.dtype) == "bool" or any(
                        isinstance(v, (bool, np.bool_)) for v in series_raw
                    )
                    off_arr = pd.to_numeric(series_raw, errors="coerce").to_numpy(dtype=np.float64)
                    if (
                        has_bool
                        or len(off_arr) == 0
                        or not np.all(np.isfinite(off_arr))
                        or float(np.max(off_arr)) > max_allowed_csv_offset
                    ):
                        raise TippingContractValueError(
                            "POST_TIME_ZERO_COVARIATE_PROHIBITED",
                            f"POST_TIME_ZERO_COVARIATE_PROHIBITED: covariate '{target_cov}' has non-finite, non-numeric, or post-time-zero CSV assessed_day_offset (> 0).",
                        )
                break


def _competing_indicator_from_codes(
    event_codes: pd.Series,
    *,
    primary_code: Any = 1,
    competing_codes: Any = None,
    censor_code: Any = 0,
) -> np.ndarray:
    validated = _validate_competing_event_codes(
        competing_codes,
        primary_code=primary_code,
        censor_code=censor_code,
    )
    ev = pd.to_numeric(event_codes, errors="coerce")
    if validated is not None:
        if len(validated) == 0:
            return np.zeros(len(ev), dtype=np.float64)
        return ev.isin(validated).fillna(False).to_numpy(dtype=np.float64)
    return ((ev >= 2) & (ev != int(primary_code)) & (ev != int(censor_code))).fillna(False).to_numpy(dtype=np.float64)


def estimate_measured_covariate_benchmarks(
    cohort_df: pd.DataFrame,
    *,
    covariate_specs: list[dict[str, Any]],
    treatment_vec: np.ndarray,
    primary_event_vec: np.ndarray,
    duration_vec: np.ndarray | None = None,
    competing_event_vec: np.ndarray | None = None,
    competing_event_codes: Any = None,
    horizon_days: float | None = None,
    landmark_day: float = 0.0,
    axis_max: float = 3.5,
) -> dict[str, Any]:
    """Deterministically estimate conditional partial-association coordinates ``(RR_CD, RR_CY)`` for baseline covariates.

    Never emits row-level patient records or subject identifiers; all degenerate/collinear/separated covariates
    are isolated in ``skipped_covariates`` with explicit reason codes while surviving covariates are estimated cleanly.
    """
    assert_tipping_contour_enabled()
    if not isinstance(cohort_df, pd.DataFrame):
        raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: cohort_df must be a pandas DataFrame.")
    if not isinstance(covariate_specs, list) or len(covariate_specs) > _MAX_BENCHMARK_COVARIATES:
        raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: covariate_specs must be a bounded list.")
    validated_comp_codes = _validate_competing_event_codes(competing_event_codes)

    lm_val = _validate_finite_float("landmark_day", landmark_day)
    h_val: float | None = None
    if horizon_days is not None:
        h_val = _validate_positive_float("horizon_days", horizon_days)

    # Verify any CSV offset columns for anti-time-travel pre-time-zero compliance (finite and <= 0)
    max_allowed_csv_offset = min(0.0, lm_val)
    _validate_csv_assessed_day_offset_columns(
        cohort_df,
        covariate_specs,
        max_allowed_csv_offset=max_allowed_csv_offset,
    )

    t_arr = np.asarray(treatment_vec, dtype=np.float64)
    e_arr = np.asarray(primary_event_vec, dtype=np.float64)
    n_rows = len(cohort_df)
    if len(t_arr) != n_rows or len(e_arr) != n_rows:
        raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: treatment_vec and primary_event_vec length mismatch.")

    dur_arr: np.ndarray | None = None
    if duration_vec is not None:
        dur_arr = np.asarray(duration_vec, dtype=np.float64)
        if len(dur_arr) != n_rows:
            raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: duration_vec length mismatch.")
        if h_val is not None and h_val <= lm_val:
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                f"INVALID_TIPPING_INPUT: horizon_days ({h_val:g}) must strictly exceed landmark_day ({lm_val:g}).",
            )

    # Validate specs first (fail-closed on forbidden subject-ID, missing timing, or post-time-zero covariates)
    ordered_cov_names: list[str] = []
    normalized_specs: list[dict[str, Any]] = []
    seen_covs: set[str] = set()
    for idx, spec in enumerate(covariate_specs):
        ctx = f"covariate_specs[{idx}]"
        if isinstance(spec, str):
            _assert_allowed_benchmark_covariate_name(spec, context=ctx)
        if not isinstance(spec, dict):
            raise TippingContractValueError("INVALID_TIPPING_INPUT", f"INVALID_TIPPING_INPUT: {ctx} must be a dict.")
        cname = _assert_allowed_benchmark_covariate_name(spec.get("name"), context=ctx)
        if cname in seen_covs:
            continue
        seen_covs.add(cname)
        off_i = _validate_pre_time_zero_assessed_day_offset(
            spec,
            covariate_name=cname,
            landmark_day=lm_val,
            context=ctx,
        )
        raw_desc = spec.get("label") or spec.get("description")
        lbl = _validate_scalar_str(f"{ctx}.label", raw_desc) if isinstance(raw_desc, str) and raw_desc.strip() else cname
        ordered_cov_names.append(cname)
        normalized_specs.append({"name": cname, "label": lbl, "declared_type": spec.get("type"), "assessed_day_offset": off_i})

    if not normalized_specs:
        return _no_explicit_baseline_covariate_benchmarks()

    skipped_by_name: dict[str, dict[str, Any]] = {}

    def _record_skip(cname: str, reason_code: str, detail: str) -> None:
        if cname not in skipped_by_name:
            skipped_by_name[cname] = {
                "covariate": cname,
                "reason_code": reason_code,
                "detail": detail,
            }

    # Check global exposure/outcome finiteness
    finite_outcome = (
        np.all(np.isfinite(t_arr))
        and np.all(np.isfinite(e_arr))
        and (dur_arr is None or (np.all(np.isfinite(dur_arr)) and np.all(dur_arr >= 0.0)))
    )
    if not finite_outcome:
        for sp in normalized_specs:
            _record_skip(sp["name"], "NON_FINITE_ESTIMATE", "队列暴露或结局时间存在非有限数值（NaN/Inf），已跳过条件偏关联拟合。")
        return {
            "measured_covariate_benchmarks_included": False,
            "benchmark_method": BENCHMARK_METHOD_CONDITIONAL_IQR,
            "measured_covariate_benchmarks": [],
            "skipped_covariates": [skipped_by_name[c] for c in ordered_cov_names if c in skipped_by_name],
            "collinearity_warning": COLLINEARITY_WARNING_ZH,
        }

    eff_competing_vec = competing_event_vec
    if eff_competing_vec is None and validated_comp_codes is not None and dur_arr is not None:
        for cand_col in ("event_code", "event", "event_status", "status"):
            if cand_col in cohort_df.columns and cand_col not in seen_covs:
                eff_competing_vec = _competing_indicator_from_codes(
                    cohort_df[cand_col],
                    primary_code=1,
                    competing_codes=validated_comp_codes,
                    censor_code=0,
                )
                break

    t_bin = (t_arr > 0.5).astype(np.float64)
    e_bin, c_bin = _resolve_primary_and_competing_event_indicators(
        cohort_df,
        raw_primary_event_vec=e_arr,
        competing_event_vec=eff_competing_vec,
        excluded_cov_names=seen_covs,
        has_survival_duration=(dur_arr is not None),
        n_rows=n_rows,
    )
    n_t1 = int(np.sum(t_bin > 0.5))
    n_t0 = n_rows - n_t1
    n_e1 = int(np.sum(e_bin > 0.5))
    n_e0 = n_rows - n_e1

    horizon_followup: float | None = None
    n_primary_by_horizon = n_e1
    n_competing_by_horizon = 0
    if dur_arr is not None:
        horizon_followup = (h_val - lm_val) if h_val is not None else float(np.max(dur_arr))
        n_primary_by_horizon = int(np.sum((e_bin > 0.5) & (dur_arr <= horizon_followup)))
        n_competing_by_horizon = int(np.sum((c_bin > 0.5) & (dur_arr <= horizon_followup)))

    # Step 1: Per-covariate finite, variance/IQR, and contrast checks (prior to horizon/separation checks)
    pre_candidates: list[dict[str, Any]] = []
    for sp in normalized_specs:
        cname = sp["name"]
        if cname not in cohort_df.columns:
            _record_skip(cname, "NON_FINITE_ESTIMATE", f"分析队列中缺少基线协变量列 '{cname}'。")
            continue
        series_num = pd.to_numeric(cohort_df[cname], errors="coerce")
        if series_num.isna().any():
            _record_skip(cname, "NON_FINITE_ESTIMATE", f"基线协变量 '{cname}' 含缺失或非数值项。")
            continue
        x_raw = series_num.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(x_raw)):
            _record_skip(cname, "NON_FINITE_ESTIMATE", f"基线协变量 '{cname}' 含非有限数值（NaN/Inf）。")
            continue

        x_std_val = float(np.std(x_raw))
        x_ptp_val = float(np.ptp(x_raw))
        if not math.isfinite(x_std_val) or x_ptp_val <= 1e-12 or x_std_val <= 1e-12:
            _record_skip(cname, "ZERO_VARIANCE_OR_ZERO_IQR", f"基线协变量 '{cname}' 在分析集中为零方差常数列。")
            continue

        uniq_vals = np.unique(x_raw)
        is_bin = bool(len(uniq_vals) == 2 and np.allclose(np.sort(uniq_vals), [0.0, 1.0], atol=1e-12))
        if is_bin:
            cov_type = "binary"
            contrast_type = "binary_1_vs_0"
            p25_v: float | None = None
            p75_v: float | None = None
            iqr_v: float | None = None
            x_lo = 0.0
            x_hi = 1.0
            delta_v = 1.0
        else:
            cov_type = "continuous"
            contrast_type = "continuous_iqr_p75_vs_p25"
            p25_v = float(np.percentile(x_raw, 25, method="linear"))
            p75_v = float(np.percentile(x_raw, 75, method="linear"))
            iqr_v = float(p75_v - p25_v)
            if not math.isfinite(iqr_v) or iqr_v <= 1e-12:
                _record_skip(
                    cname,
                    "ZERO_VARIANCE_OR_ZERO_IQR",
                    f"连续基线协变量 '{cname}' 的四分位距 IQR 为 0（P75 == P25 = {p25_v:.4f}）。",
                )
                continue
            x_lo = p25_v
            x_hi = p75_v
            delta_v = iqr_v

        x_mean = float(np.mean(x_raw))
        pre_candidates.append(
            {
                "name": cname,
                "label": sp["label"],
                "is_bin": is_bin,
                "covariate_type": cov_type,
                "contrast_type": contrast_type,
                "p25": p25_v,
                "p75": p75_v,
                "iqr_span": iqr_v,
                "x_lo": x_lo,
                "x_hi": x_hi,
                "delta": delta_v,
                "x_raw": x_raw,
                "x_mean": x_mean,
                "x_scale": x_std_val,
                "x_norm": (x_raw - x_mean) / x_std_val,
            }
        )

    # Strictly forbid post-horizon event leakage when zero primary events occur at or before t*
    if dur_arr is not None and n_primary_by_horizon == 0:
        assert horizon_followup is not None
        for cand in pre_candidates:
            _record_skip(
                cand["name"],
                "NO_EVENTS_BY_HORIZON",
                (
                    f"基线协变量 '{cand['name']}' 在评估时点 t*={horizon_followup:g} 之前没有主要结局事件；"
                    "地平线基线累积风险严格保持 0，RR_CY 未定义，拒绝改用 t* 之后的事件时间或 exp(beta)。"
                ),
            )
        return {
            "measured_covariate_benchmarks_included": False,
            "benchmark_method": BENCHMARK_METHOD_CONDITIONAL_IQR,
            "measured_covariate_benchmarks": [],
            "skipped_covariates": [skipped_by_name[c] for c in ordered_cov_names if c in skipped_by_name],
            "collinearity_warning": COLLINEARITY_WARNING_ZH,
            "benchmark_unavailable_reason": "NO_EVENTS_BY_HORIZON",
            "benchmark_unavailable_detail": (
                "评估时点之前主要结局事件数为 0，地平线基线累积风险为 0，未输出 RR_CY。"
            ),
            "rr_cy_scale": "undefined_no_events_by_horizon",
            "rr_cy_standardization": _rr_cy_standardization_payload(
                scale="undefined_no_events_by_horizon",
                n_primary_by_horizon=0,
                n_competing_by_horizon=n_competing_by_horizon,
                horizon_t=horizon_followup,
            ),
        }

    if n_rows < 6 or min(n_t1, n_t0) < 2 or n_e1 < 2 or (dur_arr is None and n_e0 < 2):
        for cand in pre_candidates:
            _record_skip(
                cand["name"],
                "COLLINEAR_OR_SEPARATED",
                "有效样本量不足或暴露/主要结局事件缺乏双侧变异，无法拟合稳定的条件偏关联模型。",
            )
        return {
            "measured_covariate_benchmarks_included": False,
            "benchmark_method": BENCHMARK_METHOD_CONDITIONAL_IQR,
            "measured_covariate_benchmarks": [],
            "skipped_covariates": [skipped_by_name[c] for c in ordered_cov_names if c in skipped_by_name],
            "collinearity_warning": COLLINEARITY_WARNING_ZH,
        }

    # Step 2: 1D exposure / primary-outcome / competing-outcome zero-cell separation checks
    c_by_horizon_bin = (
        ((c_bin > 0.5) & (dur_arr <= float(horizon_followup))).astype(np.float64)
        if (dur_arr is not None and horizon_followup is not None and n_competing_by_horizon > 0)
        else None
    )
    candidates: list[dict[str, Any]] = []
    for cand in pre_candidates:
        x_raw = cand["x_raw"]
        is_bin = bool(cand["is_bin"])
        sep_exp = _has_binary_or_1d_separation(x_raw, is_bin, t_bin)
        sep_out = (
            _has_binary_or_1d_separation(x_raw, is_bin, e_bin)
            if dur_arr is None
            else _has_cox_binary_zero_event_separation(x_raw, is_bin, e_bin)
        )
        sep_comp = (
            (
                _has_cox_binary_zero_event_separation(x_raw, is_bin, c_bin)
                or _has_cox_binary_zero_event_separation(x_raw, is_bin, c_by_horizon_bin)
            )
            if c_by_horizon_bin is not None
            else False
        )
        if sep_exp or sep_out or sep_comp:
            _record_skip(
                cand["name"],
                "COLLINEAR_OR_SEPARATED",
                f"基线协变量 '{cand['name']}' 与治疗暴露、主要结局或竞争事件存在完全/准完全分离。",
            )
            continue
        candidates.append(cand)

    # Step 3: Sequential QR / Gram-Schmidt multicollinearity screen (including against treatment T)
    active: list[dict[str, Any]] = []
    basis_cols: list[np.ndarray] = [np.ones(n_rows, dtype=np.float64) / math.sqrt(float(n_rows))]
    t_centered = t_bin - float(np.mean(t_bin))
    t_unit = t_centered / float(np.linalg.norm(t_centered))

    for cand in candidates:
        u = cand["x_norm"]
        u_norm = float(np.linalg.norm(u))
        if not math.isfinite(u_norm) or u_norm <= 1e-12:
            _record_skip(cand["name"], "ZERO_VARIANCE_OR_ZERO_IQR", f"基线协变量 '{cand['name']}' 标准化范数为 0。")
            continue
        u_unit = u / u_norm
        B_mat = np.column_stack(basis_cols)
        r_vec = u_unit - B_mat @ (B_mat.T @ u_unit)
        resid_sq = float(np.dot(r_vec, r_vec))
        # Also verify non-collinearity when treatment T is included in outcome conditioning set
        B_with_t = np.column_stack([B_mat, t_unit - B_mat @ (B_mat.T @ t_unit)])
        q_bt, _ = np.linalg.qr(B_with_t, mode="reduced")
        r_bt = u_unit - q_bt @ (q_bt.T @ u_unit)
        resid_bt_sq = float(np.dot(r_bt, r_bt))

        if not math.isfinite(resid_sq) or not math.isfinite(resid_bt_sq) or min(resid_sq, resid_bt_sq) < 1e-5:
            r2_est = 1.0 - max(0.0, min(resid_sq, resid_bt_sq))
            _record_skip(
                cand["name"],
                "COLLINEAR_OR_SEPARATED",
                f"基线协变量 '{cand['name']}' 与其他已入模变量高度共线或线性冗余（R^2 = {r2_est:.6f}）。",
            )
            continue

        basis_cols.append(r_vec / math.sqrt(resid_sq))
        active.append(cand)

    # Step 4 & 5: Iterative joint conditional exposure & outcome fitting with multivariable separation guard
    exp_beta: np.ndarray | None = None
    out_params: np.ndarray | None = None
    fitted_comp_params: np.ndarray | None = None

    n_c1 = int(np.sum(c_bin > 0.5))
    while active:
        k_act = len(active)
        if (
            n_rows <= k_act + 3
            or n_e1 <= k_act + 1
            or (dur_arr is not None and n_competing_by_horizon > 0 and n_c1 <= k_act + 1)
        ):
            dropped = active.pop()
            _record_skip(
                dropped["name"],
                "COLLINEAR_OR_SEPARATED",
                f"相对于事件数/样本量维度过高，已移除 '{dropped['name']}' 以避免奇异矩阵。",
            )
            continue

        X_std = np.column_stack([c["x_norm"] for c in active])
        deltas_std = np.array([c["delta"] / c["x_scale"] for c in active], dtype=np.float64)

        # Exposure model: P(T = 1 | X_active)
        Z_exp = np.column_stack([np.ones(n_rows, dtype=np.float64), X_std])
        ok_exp, b_exp, cov_exp = _fit_logistic_newton(Z_exp, t_bin)
        if not ok_exp:
            bad_idx = _identify_worst_offending_index(
                b_exp[1:] * deltas_std if len(b_exp) == k_act + 1 else np.full(k_act, np.nan),
                np.sqrt(np.maximum(np.diag(cov_exp)[1:], 0.0)) * deltas_std if cov_exp.shape == (k_act + 1, k_act + 1) else np.full(k_act, np.nan),
                X_std,
            )
            dropped = active.pop(bad_idx)
            rcode = "NON_FINITE_ESTIMATE" if not np.all(np.isfinite(b_exp)) else "COLLINEAR_OR_SEPARATED"
            _record_skip(
                dropped["name"],
                rcode,
                f"条件暴露模型在协变量 '{dropped['name']}' 处出现多变量分离或奇异海森矩阵。",
            )
            continue

        alpha_std = b_exp[1:]
        se_alpha_std = np.sqrt(np.maximum(np.diag(cov_exp)[1:], 0.0))
        alpha_contrast = alpha_std * deltas_std
        se_alpha_contrast = se_alpha_std * deltas_std
        if (
            not np.all(np.isfinite(alpha_contrast))
            or not np.all(np.isfinite(se_alpha_contrast))
            or float(np.max(np.abs(alpha_contrast))) > 10.0
            or float(np.max(se_alpha_contrast)) > 5.0
        ):
            bad_idx = _identify_worst_offending_index(alpha_contrast, se_alpha_contrast, X_std)
            dropped = active.pop(bad_idx)
            rcode = "NON_FINITE_ESTIMATE" if not np.all(np.isfinite(alpha_contrast)) else "COLLINEAR_OR_SEPARATED"
            _record_skip(
                dropped["name"],
                rcode,
                f"条件暴露模型在协变量 '{dropped['name']}' 处估计发散或准完全分离。",
            )
            continue

        # Outcome model: survival cause-specific Cox PH or binary logistic regression conditional on (T, X_active)
        if dur_arr is not None:
            Z_out = np.column_stack([t_bin, X_std])
            ok_out, g_out, cov_out = _fit_cox_breslow_newton(Z_out, dur_arr, e_bin)
            beta_offset = 1
        else:
            Z_out = np.column_stack([np.ones(n_rows, dtype=np.float64), t_bin, X_std])
            ok_out, g_out, cov_out = _fit_logistic_newton(Z_out, e_bin)
            beta_offset = 2

        if not ok_out:
            bad_idx = _identify_worst_offending_index(
                g_out[beta_offset:] * deltas_std if len(g_out) == k_act + beta_offset else np.full(k_act, np.nan),
                (
                    np.sqrt(np.maximum(np.diag(cov_out)[beta_offset:], 0.0)) * deltas_std
                    if cov_out.shape == (k_act + beta_offset, k_act + beta_offset)
                    else np.full(k_act, np.nan)
                ),
                X_std,
            )
            dropped = active.pop(bad_idx)
            rcode = "NON_FINITE_ESTIMATE" if not np.all(np.isfinite(g_out)) else "COLLINEAR_OR_SEPARATED"
            _record_skip(
                dropped["name"],
                rcode,
                f"条件结局模型在协变量 '{dropped['name']}' 处出现多变量分离或奇异海森矩阵。",
            )
            continue

        beta_std = g_out[beta_offset:]
        se_beta_std = np.sqrt(np.maximum(np.diag(cov_out)[beta_offset:], 0.0))
        beta_contrast = beta_std * deltas_std
        se_beta_contrast = se_beta_std * deltas_std
        if (
            not np.all(np.isfinite(beta_contrast))
            or not np.all(np.isfinite(se_beta_contrast))
            or float(np.max(np.abs(beta_contrast))) > 10.0
            or float(np.max(se_beta_contrast)) > 5.0
        ):
            bad_idx = _identify_worst_offending_index(beta_contrast, se_beta_contrast, X_std)
            dropped = active.pop(bad_idx)
            rcode = "NON_FINITE_ESTIMATE" if not np.all(np.isfinite(beta_contrast)) else "COLLINEAR_OR_SEPARATED"
            _record_skip(
                dropped["name"],
                rcode,
                f"条件结局模型在协变量 '{dropped['name']}' 处估计发散或准完全分离。",
            )
            continue

        # Competing-event cause-specific Cox (strictly unpenalized, fail-closed on separation/divergence).
        if dur_arr is not None and n_competing_by_horizon > 0:
            ok_c, g_c, cov_c = _fit_cox_breslow_newton(Z_out, dur_arr, c_bin)
            if not ok_c:
                bad_idx = _identify_worst_offending_index(
                    g_c[1:] * deltas_std if len(g_c) == k_act + 1 else np.full(k_act, np.nan),
                    (
                        np.sqrt(np.maximum(np.diag(cov_c)[1:], 0.0)) * deltas_std
                        if cov_c.shape == (k_act + 1, k_act + 1)
                        else np.full(k_act, np.nan)
                    ),
                    X_std,
                )
                dropped = active.pop(bad_idx)
                _record_skip(
                    dropped["name"],
                    "COLLINEAR_OR_SEPARATED",
                    f"竞争事件原因特异 Cox 模型在协变量 '{dropped['name']}' 处出现完全/准完全分离或奇异海森矩阵。",
                )
                continue
            beta_c_contrast = g_c[1:] * deltas_std
            se_c_contrast = np.sqrt(np.maximum(np.diag(cov_c)[1:], 0.0)) * deltas_std
            theta_c_val = float(g_c[0])
            se_theta_c_val = float(np.sqrt(max(float(cov_c[0, 0]), 0.0)))
            if (
                not np.all(np.isfinite(beta_c_contrast))
                or not np.all(np.isfinite(se_c_contrast))
                or not math.isfinite(theta_c_val)
                or not math.isfinite(se_theta_c_val)
                or float(np.max(np.abs(beta_c_contrast))) > 10.0
                or float(np.max(se_c_contrast)) > 5.0
                or abs(theta_c_val) > 15.0
                or se_theta_c_val > 10.0
            ):
                bad_idx = _identify_worst_offending_index(beta_c_contrast, se_c_contrast, X_std)
                dropped = active.pop(bad_idx)
                _record_skip(
                    dropped["name"],
                    "COLLINEAR_OR_SEPARATED",
                    f"竞争事件原因特异 Cox 模型在协变量 '{dropped['name']}' 处估计发散或准完全分离。",
                )
                continue
            fitted_comp_params = g_c
        else:
            fitted_comp_params = None

        exp_beta = b_exp
        out_params = g_out
        break

    if not active or exp_beta is None or out_params is None:
        return {
            "measured_covariate_benchmarks_included": False,
            "benchmark_method": BENCHMARK_METHOD_CONDITIONAL_IQR,
            "measured_covariate_benchmarks": [],
            "skipped_covariates": [skipped_by_name[c] for c in ordered_cov_names if c in skipped_by_name],
            "collinearity_warning": COLLINEARITY_WARNING_ZH,
        }

    # Step 6: Standardized conditional risk-ratio g-computation projection & first-quadrant folding
    X_std_final = np.column_stack([c["x_norm"] for c in active])
    eta_exp_full = float(exp_beta[0]) + X_std_final @ exp_beta[1:]

    use_primary_cif = bool(dur_arr is not None and n_competing_by_horizon > 0 and fitted_comp_params is not None)
    if dur_arr is not None:
        theta_t = float(out_params[0])
        beta_vec_std = out_params[1:]
        eta_out_raw = theta_t * t_bin + X_std_final @ beta_vec_std
        eta_center = float(np.mean(eta_out_raw))
        eta_out_centered = eta_out_raw - eta_center
        eff_h = float(horizon_followup if horizon_followup is not None else np.max(dur_arr))
        if use_primary_cif:
            assert fitted_comp_params is not None
            theta_c = float(fitted_comp_params[0])
            beta_c_std = fitted_comp_params[1:]
            eta_c_raw = theta_c * t_bin + X_std_final @ beta_c_std
            eta_c_center = float(np.mean(eta_c_raw))
            eta_c_centered = eta_c_raw - eta_c_center
            times1, dlam1 = _breslow_baseline_increments(eta_out_centered, dur_arr, e_bin, eff_h)
            times2, dlam2 = _breslow_baseline_increments(eta_c_centered, dur_arr, c_bin, eff_h)
            lam0_h = float(np.sum(dlam1)) if dlam1.size else 0.0
        else:
            theta_c = 0.0
            beta_c_std = np.zeros(beta_vec_std.shape[0], dtype=np.float64)
            eta_c_center = 0.0
            times1 = np.zeros(0, dtype=np.float64)
            dlam1 = np.zeros(0, dtype=np.float64)
            times2 = np.zeros(0, dtype=np.float64)
            dlam2 = np.zeros(0, dtype=np.float64)
            lam0_h = _breslow_baseline_cumhaz_at_horizon(eta_out_centered, dur_arr, e_bin, eff_h)
        if (not use_primary_cif and lam0_h <= 1e-15) or (use_primary_cif and lam0_h <= 1e-15):
            for cand in active:
                _record_skip(
                    cand["name"],
                    "NO_EVENTS_BY_HORIZON",
                    (
                        f"基线协变量 '{cand['name']}' 在 t*={eff_h:g} 的主要结局基线累积风险为 0；"
                        "RR_CY 未定义，拒绝改用 t* 之后的事件时间或 exp(beta)。"
                    ),
                )
            return {
                "measured_covariate_benchmarks_included": False,
                "benchmark_method": BENCHMARK_METHOD_CONDITIONAL_IQR,
                "measured_covariate_benchmarks": [],
                "skipped_covariates": [skipped_by_name[c] for c in ordered_cov_names if c in skipped_by_name],
                "collinearity_warning": COLLINEARITY_WARNING_ZH,
                "benchmark_unavailable_reason": "NO_EVENTS_BY_HORIZON",
                "benchmark_unavailable_detail": "地平线基线累积风险为 0，未输出 RR_CY。",
                "rr_cy_scale": "undefined_no_events_by_horizon",
                "rr_cy_standardization": _rr_cy_standardization_payload(
                    scale="undefined_no_events_by_horizon",
                    n_primary_by_horizon=n_primary_by_horizon,
                    n_competing_by_horizon=n_competing_by_horizon,
                    horizon_t=eff_h,
                ),
            }
    else:
        eta_out_full_bin = float(out_params[0]) + float(out_params[1]) * t_bin + X_std_final @ out_params[2:]
        beta_vec_std = out_params[2:]
        eta_center = 0.0
        lam0_h = 0.0
        theta_t = 0.0
        theta_c = 0.0
        beta_c_std = np.zeros(0, dtype=np.float64)
        eta_c_center = 0.0
        use_primary_cif = False
        times1 = np.zeros(0, dtype=np.float64)
        dlam1 = np.zeros(0, dtype=np.float64)
        times2 = np.zeros(0, dtype=np.float64)
        dlam2 = np.zeros(0, dtype=np.float64)

    raw_benchmarks_out: list[dict[str, Any]] = []
    for j, cand in enumerate(active):
        cname = cand["name"]
        z_lo = (cand["x_lo"] - cand["x_mean"]) / cand["x_scale"]
        z_hi = (cand["x_hi"] - cand["x_mean"]) / cand["x_scale"]
        z_col = X_std_final[:, j]

        # Conditional exposure risk ratio RR_CD,j
        a_j = float(exp_beta[1 + j])
        eta_exp_base = eta_exp_full - a_j * z_col
        p_t_hi = float(np.mean(expit(eta_exp_base + a_j * z_hi)))
        p_t_lo = float(np.mean(expit(eta_exp_base + a_j * z_lo)))

        # Conditional outcome risk ratio RR_CY,j on the primary-event CIF scale when competing risks are present.
        b_j = float(beta_vec_std[j])
        if dur_arr is not None and use_primary_cif:
            b_c = float(beta_c_std[j])
            eta1_base = (theta_t * t_bin + X_std_final @ beta_vec_std - eta_center) - b_j * z_col
            eta2_base = (theta_c * t_bin + X_std_final @ beta_c_std - eta_c_center) - b_c * z_col
            r_y_hi = float(
                np.mean(
                    _standardized_primary_event_cif(
                        eta1_base + b_j * z_hi,
                        eta2_base + b_c * z_hi,
                        times1,
                        dlam1,
                        times2,
                        dlam2,
                    )
                )
            )
            r_y_lo = float(
                np.mean(
                    _standardized_primary_event_cif(
                        eta1_base + b_j * z_lo,
                        eta2_base + b_c * z_lo,
                        times1,
                        dlam1,
                        times2,
                        dlam2,
                    )
                )
            )
        elif dur_arr is not None:
            eta_out_base = (theta_t * t_bin + X_std_final @ beta_vec_std - eta_center) - b_j * z_col
            # No competing events by t*: CIF reduces to 1 - exp(-Lambda_1(t*) exp(eta_1)).
            # A zero horizon hazard is an undefined ratio, never an exp(beta) substitute.
            if lam0_h <= 1e-15:
                _record_skip(
                    cname,
                    "NO_EVENTS_BY_HORIZON",
                    f"基线协变量 '{cname}' 在 t* 的主要结局风险为 0，RR_CY 未定义。",
                )
                continue
            r_y_hi = float(np.mean(-np.expm1(-lam0_h * np.exp(np.clip(eta_out_base + b_j * z_hi, -35.0, 35.0)))))
            r_y_lo = float(np.mean(-np.expm1(-lam0_h * np.exp(np.clip(eta_out_base + b_j * z_lo, -35.0, 35.0)))))
        else:
            eta_bin_base = eta_out_full_bin - b_j * z_col
            r_y_hi = float(np.mean(expit(eta_bin_base + b_j * z_hi)))
            r_y_lo = float(np.mean(expit(eta_bin_base + b_j * z_lo)))

        if not math.isfinite(r_y_hi) or not math.isfinite(r_y_lo):
            _record_skip(cname, "NON_FINITE_ESTIMATE", f"基线协变量 '{cname}' 条件结局风险数值非有限。")
            continue

        if dur_arr is not None and (r_y_hi <= 1e-15 or r_y_lo <= 1e-15):
            _record_skip(
                cname,
                "NO_EVENTS_BY_HORIZON",
                f"基线协变量 '{cname}' 在 t* 的主要结局累计发生率无法形成正的风险比。",
            )
            continue

        if (
            not math.isfinite(p_t_hi)
            or not math.isfinite(p_t_lo)
            or p_t_hi <= 0.0
            or p_t_lo <= 0.0
            or not math.isfinite(r_y_hi)
            or not math.isfinite(r_y_lo)
            or r_y_hi <= 0.0
            or r_y_lo <= 0.0
        ):
            _record_skip(cname, "NON_FINITE_ESTIMATE", f"基线协变量 '{cname}' 条件风险比数值非正或非有限。")
            continue

        raw_rr_cd = p_t_hi / p_t_lo
        raw_rr_cy = r_y_hi / r_y_lo
        if not math.isfinite(raw_rr_cd) or not math.isfinite(raw_rr_cy) or raw_rr_cd <= 0.0 or raw_rr_cy <= 0.0:
            _record_skip(cname, "NON_FINITE_ESTIMATE", f"基线协变量 '{cname}' 条件风险比数值非有限。")
            continue

        if abs(raw_rr_cd - 1.0) <= 1e-12:
            rr_cd = 1.0
            dir_cd = "neutral"
        elif raw_rr_cd > 1.0:
            rr_cd = float(raw_rr_cd)
            dir_cd = "positive"
        else:
            rr_cd = float(1.0 / raw_rr_cd)
            dir_cd = "negative"

        if abs(raw_rr_cy - 1.0) <= 1e-12:
            rr_cy = 1.0
            dir_cy = "neutral"
        elif raw_rr_cy > 1.0:
            rr_cy = float(raw_rr_cy)
            dir_cy = "positive"
        else:
            rr_cy = float(1.0 / raw_rr_cy)
            dir_cy = "negative"

        raw_benchmarks_out.append(
            {
                "covariate": cname,
                "label": cand["label"],
                "covariate_type": cand["covariate_type"],
                "contrast_type": cand["contrast_type"],
                "p25": cand["p25"],
                "p75": cand["p75"],
                "iqr_span": cand["iqr_span"],
                "rr_cd": rr_cd,
                "rr_cy": rr_cy,
                "raw_rr_cd": float(raw_rr_cd),
                "raw_rr_cy": float(raw_rr_cy),
                "raw_direction_cd": dir_cd,
                "raw_direction_cy": dir_cy,
            }
        )

    ordered_skipped = [skipped_by_name[c] for c in ordered_cov_names if c in skipped_by_name]
    norm_bench, norm_skip = _normalize_benchmark_records(raw_benchmarks_out, ordered_skipped, axis_max=axis_max)
    if dur_arr is None:
        rr_cy_scale = "binary_logistic_risk"
    elif n_competing_by_horizon > 0:
        rr_cy_scale = "primary_event_cif"
    else:
        rr_cy_scale = "cause_specific_cumulative_risk"
    payload: dict[str, Any] = {
        "measured_covariate_benchmarks_included": len(norm_bench) > 0,
        "benchmark_method": BENCHMARK_METHOD_CONDITIONAL_IQR,
        "measured_covariate_benchmarks": norm_bench,
        "skipped_covariates": norm_skip,
        "collinearity_warning": COLLINEARITY_WARNING_ZH,
        "rr_cy_scale": rr_cy_scale,
        "rr_cy_standardization": _rr_cy_standardization_payload(
            scale=rr_cy_scale,
            n_primary_by_horizon=n_primary_by_horizon,
            n_competing_by_horizon=n_competing_by_horizon,
            horizon_t=horizon_followup,
        ),
    }
    if len(norm_bench) == 0 and any(item.get("reason_code") == "NO_EVENTS_BY_HORIZON" for item in norm_skip):
        payload["benchmark_unavailable_reason"] = "NO_EVENTS_BY_HORIZON"
        payload["benchmark_unavailable_detail"] = "没有协变量能在 t* 之前形成有定义的主要结局风险比。"
        payload["rr_cy_scale"] = "undefined_no_events_by_horizon"
        payload["rr_cy_standardization"] = _rr_cy_standardization_payload(
            scale="undefined_no_events_by_horizon",
            n_primary_by_horizon=n_primary_by_horizon,
            n_competing_by_horizon=n_competing_by_horizon,
            horizon_t=horizon_followup,
        )
    return payload


def _validate_protocol_explicit_covariate_specs(
    raw_list: Any,
    *,
    landmark_day: float,
    context: str,
    reference_specs_by_name: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]] | None:
    """Validate explicit modeled baseline covariate specs; require explicit ``assessed_day_offset <= 0`` on every entry."""
    if raw_list is None:
        return None
    if not isinstance(raw_list, list):
        raise TippingContractValueError("INVALID_TIPPING_INPUT", f"INVALID_TIPPING_INPUT: '{context}' must be a list when provided.")
    if len(raw_list) == 0:
        return None
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_list):
        item_ctx = f"{context}[{idx}]"
        if isinstance(item, str):
            cname = _assert_allowed_benchmark_covariate_name(item, context=item_ctx)
            if reference_specs_by_name is not None and cname in reference_specs_by_name:
                out.append(dict(reference_specs_by_name[cname]))
                continue
            raise TippingContractValueError(
                "MISSING_COVARIATE_TIMING",
                f"MISSING_COVARIATE_TIMING: {item_ctx} ('{cname}') lacks a matching protocol covariate specification with 'assessed_day_offset <= 0'.",
            )
        if not isinstance(item, dict):
            raise TippingContractValueError("INVALID_TIPPING_INPUT", f"INVALID_TIPPING_INPUT: {item_ctx} must be a covariate spec object.")
        cname = _assert_allowed_benchmark_covariate_name(item.get("name"), context=item_ctx)
        off_i = _validate_pre_time_zero_assessed_day_offset(
            item,
            covariate_name=cname,
            landmark_day=landmark_day,
            context=item_ctx,
        )
        norm_item = dict(item)
        norm_item["name"] = cname
        norm_item["assessed_day_offset"] = off_i
        out.append(norm_item)
    return out


def _validate_protocol_outcomes_block(protocol_obj: dict[str, Any]) -> tuple[int, int, list[int] | None]:
    """Validate ``protocol.outcomes`` event codes before constructing primary or competing event indicators."""
    raw_outcomes = protocol_obj.get("outcomes")
    if raw_outcomes is None:
        return 1, 0, None
    if not isinstance(raw_outcomes, dict):
        raise TippingContractValueError("INVALID_OUTCOMES", "INVALID_OUTCOMES: protocol.outcomes must be an object.")
    primary_code = raw_outcomes.get("primary_event_code", 1)
    censor_code = raw_outcomes.get("censor_code", 0)
    competing_codes = _validate_competing_event_codes(
        raw_outcomes.get("competing_event_codes"),
        primary_code=primary_code,
        censor_code=censor_code,
        context="protocol.outcomes.competing_event_codes",
    )
    if competing_codes and raw_outcomes.get("competing_event_handling") == "none":
        raise TippingContractValueError(
            "UNHANDLED_COMPETING_EVENT",
            "UNHANDLED_COMPETING_EVENT: outcomes.competing_event_codes is non-empty while competing_event_handling is 'none'.",
        )
    return int(primary_code), int(censor_code), competing_codes


def _estimate_benchmarks_from_protocol_and_cohort(
    protocol_obj: dict[str, Any],
    cohort_path: Path,
    *,
    horizon_days: float | None = None,
    contrast_label: str | None = None,
    axis_max: float = 3.5,
) -> dict[str, Any] | None:
    """Resolve baseline covariates, exposure T, and primary outcome Y from a TTE v1 or CCW v1 protocol + CSV."""
    assert_no_tipping_row_level_data(protocol_obj, context="protocol")
    proto_ver = str(protocol_obj.get("protocol_version") or "").strip()
    is_ccw = proto_ver == "tte-ccw-v1" or isinstance(protocol_obj.get("grace_period_spec"), dict)

    primary_code, censor_code, validated_comp_codes = _validate_protocol_outcomes_block(protocol_obj)

    if is_ccw:
        cov_block = protocol_obj.get("covariates")
        if cov_block is None:
            return _no_explicit_baseline_covariate_benchmarks()
        if not isinstance(cov_block, dict):
            raise TippingContractValueError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: CCW protocol covariates must be an object.")
        # Strictly baseline covariates ONLY (never time_varying_covariates)
        cov_specs_opt = _validate_protocol_explicit_covariate_specs(
            cov_block.get("baseline_covariates"),
            landmark_day=0.0,
            context="protocol.covariates.baseline_covariates",
        )
        if not cov_specs_opt:
            return _no_explicit_baseline_covariate_benchmarks()
        cov_specs = cov_specs_opt
    else:
        tz_raw = protocol_obj.get("time_zero")
        if tz_raw is not None and not isinstance(tz_raw, dict):
            raise TippingContractValueError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: protocol.time_zero must be an object.")
        tz = tz_raw if isinstance(tz_raw, dict) else {}
        raw_lm = tz.get("landmark_day", 0.0)
        landmark_day = 0.0 if raw_lm is None else _validate_finite_float("protocol.time_zero.landmark_day", raw_lm)
        if landmark_day < 0.0:
            raise TippingContractValueError(
                "INVALID_TIPPING_INPUT",
                f"INVALID_TIPPING_INPUT: protocol.time_zero.landmark_day must be >= 0 (got {landmark_day:g}).",
            )
        base_proto_specs = _validate_protocol_explicit_covariate_specs(
            protocol_obj.get("covariates"),
            landmark_day=landmark_day,
            context="protocol.covariates",
        )
        ref_by_name = {sp["name"]: sp for sp in (base_proto_specs or [])}
        explicit_subset_raw = (
            protocol_obj.get("ps_covariates")
            if protocol_obj.get("ps_covariates") is not None
            else protocol_obj.get("baseline_covariates")
        )
        if explicit_subset_raw is not None:
            cov_specs_opt = _validate_protocol_explicit_covariate_specs(
                explicit_subset_raw,
                landmark_day=landmark_day,
                context="protocol.ps_covariates" if protocol_obj.get("ps_covariates") is not None else "protocol.baseline_covariates",
                reference_specs_by_name=ref_by_name,
            )
        else:
            cov_specs_opt = base_proto_specs
        if not cov_specs_opt:
            return _no_explicit_baseline_covariate_benchmarks()
        cov_specs = cov_specs_opt

    try:
        df = pd.read_csv(cohort_path)
    except Exception as exc:
        raise ContractError("COHORT_IO_ERROR", f"COHORT_IO_ERROR: failed to read cohort CSV '{cohort_path.name}': {exc}") from exc

    if len(df) == 0:
        return None

    _validate_csv_assessed_day_offset_columns(
        df,
        cov_specs,
        max_allowed_csv_offset=0.0 if is_ccw else min(0.0, landmark_day),
    )

    if is_ccw:
        gp = protocol_obj.get("grace_period_spec") if isinstance(protocol_obj.get("grace_period_spec"), dict) else {}
        raw_grace = gp.get("grace_period_days")
        grace_days = 0.0 if raw_grace is None else _validate_positive_float("protocol.grace_period_spec.grace_period_days", raw_grace)
        if "initiation_day" not in df.columns or "duration_day" not in df.columns or "event_code" not in df.columns:
            return None
        init_series = pd.to_numeric(df["initiation_day"], errors="coerce")
        dur_series = pd.to_numeric(df["duration_day"], errors="coerce")
        ev_series = pd.to_numeric(df["event_code"], errors="coerce")
        t_vec = (init_series.notna() & np.isfinite(init_series) & (init_series >= 0.0) & (init_series <= grace_days)).to_numpy(dtype=np.float64)
        e_vec = (ev_series == 1).to_numpy(dtype=np.float64)
        c_vec = _competing_indicator_from_codes(
            ev_series,
            primary_code=primary_code,
            competing_codes=validated_comp_codes,
            censor_code=censor_code,
        )
        d_vec = dur_series.to_numpy(dtype=np.float64)
        return estimate_measured_covariate_benchmarks(
            df,
            covariate_specs=cov_specs,
            treatment_vec=t_vec,
            primary_event_vec=e_vec,
            competing_event_vec=c_vec,
            duration_vec=d_vec,
            horizon_days=horizon_days,
            landmark_day=0.0,
            axis_max=axis_max,
        )

    # Static / Landmark / Simulated / User-cohort TTE v1
    strategies = [s for s in (protocol_obj.get("treatment_strategies") or []) if isinstance(s, dict) and "id" in s]
    arm_ids = [str(s["id"]) for s in strategies]
    act_id: str | None = None
    ref_id: str | None = None
    if contrast_label and "__vs__" in contrast_label:
        cand_act, cand_ref = contrast_label.split("__vs__", 1)
        if not arm_ids or (cand_act in arm_ids and cand_ref in arm_ids):
            act_id, ref_id = cand_act, cand_ref
    if (act_id is None or ref_id is None) and len(arm_ids) >= 2:
        ref_id = arm_ids[0]
        act_id = arm_ids[1]

    work_df = df
    if "treatment_arm" in work_df.columns and act_id is not None and ref_id is not None:
        arm_str = work_df["treatment_arm"].astype(str).str.strip()
        # Apply landmark survival filter if reading raw cohort.csv rather than post-landmark weighted_cohort.csv
        if "duration_since_landmark_day" not in work_df.columns and landmark_day > 0.0 and "duration_day" in work_df.columns:
            dur_pre = pd.to_numeric(work_df["duration_day"], errors="coerce")
            keep_mask = arm_str.isin([act_id, ref_id]) & (dur_pre > landmark_day)
        else:
            keep_mask = arm_str.isin([act_id, ref_id])
        work_df = work_df.loc[keep_mask].reset_index(drop=True)
        t_vec = (work_df["treatment_arm"].astype(str).str.strip() == act_id).to_numpy(dtype=np.float64)
    elif "treatment_idx" in work_df.columns:
        t_num = pd.to_numeric(work_df["treatment_idx"], errors="coerce")
        keep_mask = t_num.isin([0, 1])
        work_df = work_df.loc[keep_mask].reset_index(drop=True)
        t_vec = (pd.to_numeric(work_df["treatment_idx"], errors="coerce") == 1).to_numpy(dtype=np.float64)
    elif "treatment" in work_df.columns:
        t_num = pd.to_numeric(work_df["treatment"], errors="coerce")
        keep_mask = t_num.isin([0, 1])
        work_df = work_df.loc[keep_mask].reset_index(drop=True)
        t_vec = (pd.to_numeric(work_df["treatment"], errors="coerce") == 1).to_numpy(dtype=np.float64)
    else:
        return None

    if len(work_df) == 0:
        return None

    c_vec: np.ndarray | None = None
    if "event_code" in work_df.columns:
        ev_series = pd.to_numeric(work_df["event_code"], errors="coerce")
        e_vec = (ev_series == primary_code).to_numpy(dtype=np.float64)
        c_vec = _competing_indicator_from_codes(
            ev_series,
            primary_code=primary_code,
            competing_codes=validated_comp_codes,
            censor_code=censor_code,
        )
    elif "outcome_event" in work_df.columns:
        ev_series = pd.to_numeric(work_df["outcome_event"], errors="coerce")
        e_vec = (ev_series == 1).to_numpy(dtype=np.float64)
    else:
        return None

    d_vec_opt: np.ndarray | None = None
    eff_landmark = landmark_day
    if "duration_since_landmark_day" in work_df.columns:
        d_vec_opt = pd.to_numeric(work_df["duration_since_landmark_day"], errors="coerce").to_numpy(dtype=np.float64)
        eff_landmark = landmark_day
    elif "duration_day" in work_df.columns:
        d_raw = pd.to_numeric(work_df["duration_day"], errors="coerce").to_numpy(dtype=np.float64)
        d_vec_opt = d_raw - landmark_day
        eff_landmark = landmark_day

    return estimate_measured_covariate_benchmarks(
        work_df,
        covariate_specs=cov_specs,
        treatment_vec=t_vec,
        primary_event_vec=e_vec,
        competing_event_vec=c_vec,
        duration_vec=d_vec_opt,
        horizon_days=horizon_days,
        landmark_day=eff_landmark,
        axis_max=axis_max,
    )


# ---------------------------------------------------------------------------
# Deterministic Offline SVG & HTML Card Rendering
# ---------------------------------------------------------------------------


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
    c_bench_bin = _safe_svg_color(pal.get("benchmark_binary"), "#4338ca")
    c_bench_cont = _safe_svg_color(pal.get("benchmark_continuous"), "#7c3aed")
    c_bench_fill = _safe_svg_color(pal.get("benchmark_fill"), "#eef2ff")

    domain = contour.get("axis_domain") if isinstance(contour.get("axis_domain"), dict) else {}
    axis_min = 1.0
    axis_max = float(domain.get("rr_ud_max") or 3.5)
    if not math.isfinite(axis_max) or axis_max <= 1.05:
        axis_max = 3.5

    raw_bench_list = contour.get("measured_covariate_benchmarks") if isinstance(contour.get("measured_covariate_benchmarks"), list) else None
    raw_skip_list = contour.get("skipped_covariates") if isinstance(contour.get("skipped_covariates"), list) else None
    bench_items, skip_items = _normalize_benchmark_records(raw_bench_list, raw_skip_list, axis_max=axis_max)
    has_benchmarks = bool(contour.get("measured_covariate_benchmarks_included")) and len(bench_items) > 0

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
    height = 532 if (has_benchmarks or len(skip_items) > 0) else 486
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

    title_suffix = " + 已测基线协变量条件偏关联标尺" if has_benchmarks else ""
    title_zh = f"Ding & VanderWeele 未测混杂二维临界翻转等高线矩阵{title_suffix}（{measure_lbl}）"
    xmlns_attr = ' xmlns="http://www.w3.org/2000/svg"' if include_xmlns else ""
    elems: list[str] = [
        f'<svg{xmlns_attr} class="inline-svg tipping-contour-svg" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title_zh, "title")}">',
        f"<title>{_esc(title_zh, 'title')}</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{c_bg}" rx="8"/>',
        f'<text x="20" y="25" font-size="12.2" font-weight="700" fill="{c_ink}">{_esc(title_zh, "title")}</text>',
        f'<rect x="{p_left:.1f}" y="{p_top:.1f}" width="{plot_side:.1f}" height="{plot_side:.1f}" fill="{c_panel}" stroke="{c_border}" stroke-width="1"/>',
    ]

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

    # Overlay S1-Slice 2 measured baseline covariate empirical benchmarks
    if has_benchmarks:
        placed_labels: list[tuple[float, float]] = []
        candidate_offsets = (
            (7.0, -6.0),
            (7.0, 11.0),
            (-7.0, -6.0),
            (-7.0, 11.0),
            (7.0, -17.0),
            (7.0, 21.0),
        )
        for b_item in bench_items:
            bx = x_px(b_item["rr_cd"])
            by = y_px(b_item["rr_cy"])
            is_bin_b = b_item["contrast_type"] == "binary_1_vs_0"
            is_clipped = bool(b_item.get("clipped_to_axis_domain"))
            stroke_c = c_bench_bin if is_bin_b else c_bench_cont
            dash_attr = ' stroke-dasharray="2,1.5"' if is_clipped else ""
            tip_title = (
                f"{b_item['covariate']} [{b_item['contrast_span_label_zh']}]: "
                f"RR_CD={b_item['rr_cd']:.4f}, RR_CY={b_item['rr_cy']:.4f}, BF={b_item['bounding_factor']:.4f}"
                + (" (超出坐标轴上限已贴边标注)" if is_clipped else "")
            )
            if is_bin_b:
                r_d = 5.0
                pts_d = f"{bx:.2f},{by - r_d:.2f} {bx + r_d:.2f},{by:.2f} {bx:.2f},{by + r_d:.2f} {bx - r_d:.2f},{by:.2f}"
                elems.append(
                    f'<polygon class="tipping-benchmark-marker tipping-benchmark-binary" points="{pts_d}" '
                    f'fill="{c_bench_fill}" stroke="{stroke_c}" stroke-width="1.6"{dash_attr}>'
                    f"<title>{_esc(tip_title, 'benchmark_title')}</title></polygon>"
                )
            else:
                elems.append(
                    f'<circle class="tipping-benchmark-marker tipping-benchmark-continuous" cx="{bx:.2f}" cy="{by:.2f}" r="4.3" '
                    f'fill="{c_bench_fill}" stroke="{stroke_c}" stroke-width="1.6"{dash_attr}>'
                    f"<title>{_esc(tip_title, 'benchmark_title')}</title></circle>"
                )

            short_cov = b_item["covariate"]
            if len(short_cov) > 22:
                short_cov = short_cov[:20] + ".."
            tag_suffix = " (IQR↗)" if (not is_bin_b and is_clipped) else (" (↗)" if is_clipped else ("" if is_bin_b else " (IQR)"))
            disp_tag = f"{short_cov}{tag_suffix}"

            chosen_lx = min(max(bx + 7.0, p_left + 6.0), p_right - 6.0)
            chosen_ly = min(max(by - 6.0, p_top + 12.0), p_bottom - 8.0)
            chosen_anchor = "start"
            for dx, dy in candidate_offsets:
                cand_anchor = "end" if dx < 0 or (bx > p_right - 78.0 and dx > 0) else "start"
                eff_dx = -abs(dx) if cand_anchor == "end" else abs(dx)
                lx = min(max(bx + eff_dx, p_left + 6.0), p_right - 6.0)
                ly = min(max(by + dy, p_top + 13.0), p_bottom - 8.0)
                if all(abs(lx - px) > 42.0 or abs(ly - py) > 10.5 for px, py in placed_labels):
                    chosen_lx, chosen_ly, chosen_anchor = lx, ly, cand_anchor
                    break
            placed_labels.append((chosen_lx, chosen_ly))
            elems.append(
                f'<text class="tipping-benchmark-label" x="{chosen_lx:.2f}" y="{chosen_ly:.2f}" '
                f'text-anchor="{chosen_anchor}" font-size="8.4" font-weight="600" fill="{stroke_c}">'
                f"{_esc(disp_tag, 'benchmark_label')}</text>"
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
        "RR_UD / RR_CD：混杂因素与治疗暴露分配关联风险比</text>"
    )
    elems.append(
        f'<text x="18" y="{p_top + plot_side / 2:.1f}" text-anchor="middle" font-size="10.2" font-weight="600" fill="{c_ink}" '
        f'transform="rotate(-90 18 {p_top + plot_side / 2:.1f})">RR_UY / RR_CY：混杂因素与临床结局关联风险比</text>'
    )

    # Right-hand analytical summary & legend card
    rx = 436.0
    rw = 228.0
    elems.append(
        f'<rect x="{rx:.1f}" y="{p_top:.1f}" width="{rw:.1f}" height="{plot_side:.1f}" rx="6" fill="{c_panel}" stroke="{c_border}" stroke-width="1"/>'
    )
    elems.append(
        f'<text x="{rx + 12:.1f}" y="{p_top + 20:.1f}" font-size="10.8" font-weight="700" fill="{c_ink}">纯解析偏倚因子与条件标尺摘要</text>'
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
            f'<text x="{rx + 12:.1f}" y="{p_top + 39 + l_idx * 17.5:.1f}" font-size="9.3" fill="{c_axis}">{_esc(line_txt, "summary_line")}</text>'
        )

    # Legend items
    ly = p_top + 166.0
    elems.append(
        f'<line x1="{rx + 12:.1f}" y1="{ly:.1f}" x2="{rx + rw - 12:.1f}" y2="{ly:.1f}" stroke="{c_grid}" stroke-width="1"/>'
    )
    elems.append(
        f'<line x1="{rx + 12:.1f}" y1="{ly + 16:.1f}" x2="{rx + 34:.1f}" y2="{ly + 16:.1f}" stroke="{c_point}" stroke-width="2.6"/>'
    )
    elems.append(
        f'<text x="{rx + 40:.1f}" y="{ly + 19.5:.1f}" font-size="9.1" fill="{c_ink}">点估计翻转边界 (BF = RR*)</text>'
    )
    elems.append(
        f'<line x1="{rx + 12:.1f}" y1="{ly + 34:.1f}" x2="{rx + 34:.1f}" y2="{ly + 34:.1f}" stroke="{c_ci}" stroke-width="2.1" stroke-dasharray="5,3"/>'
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
        f'<text x="{rx + 40:.1f}" y="{ly + 37.5:.1f}" font-size="9.1" fill="{ci_leg_color}">{_esc(ci_leg_txt, "ci_legend")}</text>'
    )
    elems.append(
        f'<line x1="{rx + 12:.1f}" y1="{ly + 52:.1f}" x2="{rx + 34:.1f}" y2="{ly + 52:.1f}" stroke="{c_border}" stroke-width="1.3" stroke-dasharray="4,4"/>'
    )
    elems.append(
        f'<text x="{rx + 40:.1f}" y="{ly + 55.5:.1f}" font-size="9.1" fill="{c_muted}">对称对角线 RR_UD = RR_UY</text>'
    )

    if has_benchmarks:
        dx_m = rx + 23.0
        dy_bin = ly + 70.0
        elems.append(
            f'<polygon points="{dx_m:.1f},{dy_bin - 4.5:.1f} {dx_m + 4.5:.1f},{dy_bin:.1f} {dx_m:.1f},{dy_bin + 4.5:.1f} {dx_m - 4.5:.1f},{dy_bin:.1f}" '
            f'fill="{c_bench_fill}" stroke="{c_bench_bin}" stroke-width="1.5"/>'
        )
        elems.append(
            f'<text x="{rx + 40:.1f}" y="{dy_bin + 3.2:.1f}" font-size="8.9" fill="{c_ink}">二元基线协变量标尺 (1 vs 0)</text>'
        )
        dy_cont = ly + 87.0
        elems.append(
            f'<circle cx="{dx_m:.1f}" cy="{dy_cont:.1f}" r="4.0" fill="{c_bench_fill}" stroke="{c_bench_cont}" stroke-width="1.5"/>'
        )
        elems.append(
            f'<text x="{rx + 40:.1f}" y="{dy_cont + 3.2:.1f}" font-size="8.9" fill="{c_ink}">连续基线协变量标尺 (P75 vs P25)</text>'
        )

    # Scope & benchmark summary box inside right panel
    elems.append(
        f'<rect x="{rx + 10:.1f}" y="{p_bottom - 82:.1f}" width="{rw - 20:.1f}" height="72" rx="5" fill="{c_bg}" stroke="{c_border}" stroke-width="1"/>'
    )
    if has_benchmarks:
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 65:.1f}" font-size="9.0" font-weight="700" fill="{c_point_dark}">范围：S1-Slice 2（解析线 + 条件标尺）</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 50:.1f}" font-size="8.5" fill="{c_muted}">已投射基线标尺：{len(bench_items)} 项（跳过退化：{len(skip_items)} 项）</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 35:.1f}" font-size="8.5" fill="{c_muted}">连续变量统一 IQR（P75 vs P25）跨度</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 20:.1f}" font-size="8.5" fill="{c_warn_ink}">共线性可能分摊低估（Cinelli 警示）</text>'
        )
    elif len(skip_items) > 0:
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 65:.1f}" font-size="9.0" font-weight="700" fill="{c_warn_ink}">协变量全部退化：已回退纯解析线</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 49:.1f}" font-size="8.5" fill="{c_muted}">跳过退化协变量：{len(skip_items)} 项（零伪坐标）</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 34:.1f}" font-size="8.5" fill="{c_muted}">BF = (RR_UD·RR_UY)/(RR_UD+RR_UY-1)</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 19:.1f}" font-size="8.5" fill="{c_muted}">纯解析双曲线保持 100% 零漂移</text>'
        )
    else:
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 65:.1f}" font-size="9.0" font-weight="700" fill="{c_point_dark}">纯解析闭式双曲线（未传入协变量标尺）</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 49:.1f}" font-size="8.5" fill="{c_muted}">BF = (RR_UD·RR_UY)/(RR_UD+RR_UY-1)</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 34:.1f}" font-size="8.5" fill="{c_muted}">无模型假设精确闭式双曲线</text>'
        )
        elems.append(
            f'<text x="{rx + 18:.1f}" y="{p_bottom - 19:.1f}" font-size="8.5" fill="{c_muted}">当前未叠加已测协变量经验标尺</text>'
        )

    # Bottom mandatory anti-misinterpretation & Cinelli & Hazlett collinearity disclaimer strip inside SVG
    if has_benchmarks or len(skip_items) > 0:
        elems.append(
            '<text x="20" y="458" font-size="8.4" font-weight="700" fill="' + c_warn_ink + '">'
            "反误读声明：高 E-value 绝不证明不存在未测混杂，仅表示将当前观测比率关联推向无效线（RR = 1.0）所需的最小未测混杂关联强度数学下界，不构成真实临床因果疗效证据。</text>"
        )
        elems.append(
            '<text x="20" y="474" font-size="8.3" font-weight="700" fill="' + c_warn_ink + '">'
            "Cinelli &amp; Hazlett 共线性防误读警示：已测协变量标尺采用条件偏关联估算（连续变量按 P75 vs P25 四分位距对比），仅作相对量级直觉参考；</text>"
        )
        elems.append(
            '<text x="20" y="489" font-size="8.3" fill="' + c_muted + '">'
            "高度共线性协变量的条件关联可能被其他变量分摊低估（Cinelli &amp; Hazlett 批评），绝不构成未测混杂强度上界或因果无混杂证明。</text>"
        )
        if skip_items:
            skip_summary_txt = "已自动跳过退化基线协变量：" + "、".join(
                f"{s['covariate']} ({s['reason_code']})" for s in skip_items[:5]
            )
            if len(skip_items) > 5:
                skip_summary_txt += f" 等共 {len(skip_items)} 项"
            elems.append(
                f'<text x="20" y="505" font-size="8.1" fill="{c_muted}">{_esc(skip_summary_txt, "skip_summary")}</text>'
            )
    else:
        elems.append(
            f'<text x="20" y="{height - 25}" font-size="8.7" font-weight="700" fill="{c_warn_ink}">'
            "反误读声明：高 E-value 绝不证明不存在未测混杂，仅表示将当前观测比率关联推向无效线（RR = 1.0）所需的最小未测混杂关联强度数学下界，</text>"
        )
        elems.append(
            f'<text x="20" y="{height - 10}" font-size="8.7" fill="{c_muted}">'
            "不构成真实临床因果疗效证据；当前未叠加有效已测基线协变量条件偏关联标尺，仅展示无模型假设的纯解析 Ding &amp; VanderWeele 二维临界翻转等高线。</text>"
        )

    elems.append("</svg>")
    return "\n".join(elems)


def _render_benchmark_html_table_block(
    bench_items: list[dict[str, Any]],
    skip_items: list[dict[str, Any]],
    collinearity_warning: str,
) -> str:
    """Render an offline A4-print-safe HTML covariate benchmark table + Cinelli & Hazlett warning block."""
    if not bench_items and not skip_items:
        return ""

    dir_badge = {
        "positive": "正向 (≥1)",
        "negative": "负向折返 (1/RR)",
        "neutral": "中性 (=1.0)",
    }

    table_html = ""
    if bench_items:
        rows_html: list[str] = []
        for item in bench_items:
            cov_disp = f"<code>{_esc(item['covariate'], 'covariate')}</code>"
            if item.get("label") and item["label"] != item["covariate"]:
                cov_disp += f"<br><span style=\"font-size:0.78rem;color:#475569\">{_esc(item['label'], 'label')}</span>"
            clip_note = (
                '<br><span style="font-size:0.76rem;color:#b45309">↗ 超出绘轴上限已贴边标注</span>'
                if item.get("clipped_to_axis_domain")
                else ""
            )
            rows_html.append(
                "<tr>"
                f"<td>{cov_disp}</td>"
                f"<td>{_esc(item['contrast_span_label_zh'], 'contrast_span')}</td>"
                f"<td><code>{item['rr_cd']:.4f}</code><br><span style=\"font-size:0.76rem;color:#475569\">原始: {item['raw_rr_cd']:.4f} · {_esc(dir_badge.get(item['raw_direction_cd'], item['raw_direction_cd']), 'dir_cd')}</span></td>"
                f"<td><code>{item['rr_cy']:.4f}</code><br><span style=\"font-size:0.76rem;color:#475569\">原始: {item['raw_rr_cy']:.4f} · {_esc(dir_badge.get(item['raw_direction_cy'], item['raw_direction_cy']), 'dir_cy')}</span>{clip_note}</td>"
                f"<td><code>{item['bounding_factor']:.4f}</code></td>"
                "</tr>"
            )
        table_html = (
            '<div class="tipping-benchmark-table-wrap" style="margin-top:10px">'
            '<div style="font-weight:700;font-size:0.88rem;color:#0f172a;margin-bottom:4px">'
            "已测基线协变量条件偏关联经验标尺表（<code>conditional_partial_association_iqr</code>）"
            "</div>"
            '<table class="tipping-covariate-benchmark-table" '
            'style="width:100%;border-collapse:collapse;font-size:0.82rem;margin:4px 0 8px">'
            "<thead><tr style=\"background:#f1f5f9;color:#0f172a;text-align:left\">"
            '<th style="padding:6px 8px;border:1px solid #cbd5e1">基线协变量</th>'
            '<th style="padding:6px 8px;border:1px solid #cbd5e1">对比跨度（二元 1 vs 0 / 连续 P75 vs P25 IQR）</th>'
            '<th style="padding:6px 8px;border:1px solid #cbd5e1">条件暴露关联 RR_CD</th>'
            '<th style="padding:6px 8px;border:1px solid #cbd5e1">条件结局关联 RR_CY</th>'
            '<th style="padding:6px 8px;border:1px solid #cbd5e1">隐含偏倚因子 BF</th>'
            "</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
            "</div>"
        )

    skip_html = ""
    if skip_items:
        skip_lis = "".join(
            f"<li><code>{_esc(s['covariate'], 'skip_cov')}</code> — "
            f"<code>{_esc(s['reason_code'], 'skip_code')}</code>：{_esc(s['detail'], 'skip_detail')}</li>"
            for s in skip_items
        )
        fallback_prefix = (
            "全部候选基线协变量均触发退化保护（已安全回退为仅展示纯解析双曲线，零伪坐标投射）："
            if not bench_items
            else "已自动排除退化/共线/分离基线协变量（失败关闭保护，不投射伪坐标）："
        )
        skip_html = (
            '<div class="tipping-skipped-covariates" '
            'style="margin-top:6px;padding:7px 10px;background:#f8fafc;border:1px dashed #94a3b8;border-radius:5px;font-size:0.80rem;color:#334155">'
            f"<strong>{_esc(fallback_prefix, 'skip_heading')}</strong>"
            f"<ul style=\"margin:4px 0 0;padding-left:18px\">{skip_lis}</ul>"
            "</div>"
        )

    warn_html = (
        '<div class="tipping-collinearity-warning" role="note" '
        'style="margin-top:8px;padding:8px 11px;background:#fffbeb;border-left:4px solid #d97706;font-size:0.83rem;color:#92400e">'
        f"<strong>⚠️ Cinelli &amp; Hazlett 共线性防误读警示：</strong>{_esc(collinearity_warning, 'collinearity_warning')}"
        "</div>"
    )
    return f"{table_html}{skip_html}{warn_html}"


def render_tipping_point_contour_html_card(
    contour: dict[str, Any],
    svg_markup: str | None = None,
    *,
    heading_zh: str | None = None,
) -> str:
    """Render an offline, A4-print-safe HTML card embedding the 2D tipping-point contour SVG, covariate benchmarks, and warnings.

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

    domain = contour.get("axis_domain") if isinstance(contour.get("axis_domain"), dict) else {}
    axis_max = float(domain.get("rr_ud_max") or 3.5)
    raw_bench = contour.get("measured_covariate_benchmarks") if isinstance(contour.get("measured_covariate_benchmarks"), list) else None
    raw_skip = contour.get("skipped_covariates") if isinstance(contour.get("skipped_covariates"), list) else None
    bench_items, skip_items = _normalize_benchmark_records(raw_bench, raw_skip, axis_max=axis_max)
    has_bench = bool(contour.get("measured_covariate_benchmarks_included")) and len(bench_items) > 0
    collinearity_warn = _validate_scalar_str(
        "collinearity_warning",
        str(contour.get("collinearity_warning") or COLLINEARITY_WARNING_ZH),
    )
    benchmark_block_html = _render_benchmark_html_table_block(
        bench_items if has_bench else [],
        skip_items,
        collinearity_warn,
    )

    slice_tag = _validate_scalar_str("slice", str(contour.get("slice") or TIPPING_CONTOUR_SLICE))
    cap_mode_zh = "解析等高线 + 已测基线协变量条件偏关联标尺" if has_bench else "纯解析 Ding &amp; VanderWeele 二维临界翻转等高线"
    disclaimer_txt = str(
        contour.get("disclaimer")
        or (TIPPING_CONTOUR_BENCHMARK_DISCLAIMER_ZH if has_bench else TIPPING_CONTOUR_DISCLAIMER_ZH)
    )
    return (
        f"{heading_html}"
        f'<figure class="chart-card tipping-contour-card" data-tipping-contour-slice="{_esc(slice_tag, "slice")}" '
        'style="display:block;width:100%;max-width:100%;margin:12px 0;padding:12px 14px;border:1px solid #cbd5e1;'
        'border-radius:7px;background:#ffffff;break-inside:avoid;page-break-inside:avoid">'
        '<figcaption style="font-weight:700;margin-bottom:6px;color:#0f172a">'
        f"未测混杂敏感性分析：{cap_mode_zh}（<code>{_esc(contour.get('measure_label') or contour.get('measure') or 'RR_CIF')}</code> · {_esc(slice_tag, 'slice')}）"
        "</figcaption>"
        f"{ci_note}"
        f"{svg_html}"
        f"{benchmark_block_html}"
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
    """Strictly validate any explicit scale fields against ``_ALLOWED_RATIO_MEASURES`` without rewriting."""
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


def _maybe_reattach_embedded_benchmarks(
    contour: dict[str, Any],
    estimates: dict[str, Any],
    *,
    strict: bool,
) -> dict[str, Any]:
    """Re-hydrate validated aggregate benchmarks persisted inside ``estimates['tipping_point_sensitivity']``."""
    embedded = estimates.get("tipping_point_sensitivity")
    if not isinstance(embedded, dict):
        return contour
    emb_h = _positive_scalar_or_none(embedded.get("horizon_days"))
    con_h = _positive_scalar_or_none(contour.get("horizon_days"))
    if emb_h is not None and con_h is not None and abs(emb_h - con_h) > 1e-6:
        return contour
    raw_bench = embedded.get("measured_covariate_benchmarks")
    raw_skip = embedded.get("skipped_covariates")
    if not isinstance(raw_bench, list) and not isinstance(raw_skip, list):
        return contour
    try:
        return _attach_benchmarks_to_contour(
            contour,
            raw_bench if isinstance(raw_bench, list) else [],
            raw_skip if isinstance(raw_skip, list) else [],
            outcome_metadata=_benchmark_outcome_metadata(embedded),
        )
    except ContractError:
        if strict:
            raise
        return contour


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
        return _maybe_reattach_embedded_benchmarks(contour, estimates, strict=strict)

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
        return _maybe_reattach_embedded_benchmarks(contour, estimates, strict=strict)

    # 3. Direct scalar ratio dictionary fallback (strictly allowlisted ratio scales ONLY)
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
            base_c = compute_tipping_point_contour(
                raw_rr,
                ci_low=raw_ci_lo,
                ci_high=raw_ci_hi,
                measure=top_measure,
                measure_label=measure_label,
                horizon_days=horizon_days if horizon_days is not None else estimates.get("horizon_days"),
            )
            return _maybe_reattach_embedded_benchmarks(base_c, estimates, strict=True)
        lo_val, hi_val, ci_meta = _normalize_bootstrap_ci_for_estimate(
            rr_val,
            raw_ci_lo,
            raw_ci_hi,
            strict=False,
            allow_zero_bootstrap_lower=True,
        )
        raw_h = horizon_days if horizon_days is not None else estimates.get("horizon_days")
        h_val = _positive_scalar_or_none(raw_h) if raw_h is not None else None
        base_c = _apply_ci_degradation_meta(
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
        return _maybe_reattach_embedded_benchmarks(base_c, estimates, strict=False)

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


def estimate_run_dir_covariate_benchmarks(
    run_dir: Path,
    *,
    horizon_days: float | None = None,
    contrast_label: str | None = None,
    axis_max: float = 3.5,
) -> dict[str, Any] | None:
    """Locate protocol and eligible baseline cohort inside a passed ``run_dir`` and compute conditional benchmarks."""
    assert_tipping_contour_enabled()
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
        return None
    _, proto_obj = read_strict_json(proto_file, max_bytes=256 * 1024, io_error_code="PROTOCOL_IO_ERROR")
    if not isinstance(proto_obj, dict):
        return None

    proto_ver = str(proto_obj.get("protocol_version") or "").strip()
    is_ccw = proto_ver == "tte-ccw-v1" or isinstance(proto_obj.get("grace_period_spec"), dict)
    if is_ccw:
        cohort_file = _first_existing_file(run_dir, ("cohort.csv", "bundle/cohort.csv"))
    else:
        cohort_file = _first_existing_file(
            run_dir,
            (
                "weighted_cohort.csv",
                "diagnostics/weighted_cohort.csv",
                "bundle/weighted_cohort.csv",
                "screen/eligible_cohort.csv",
                "standardized_cohort.csv",
                "bundle/standardized_cohort.csv",
                "cohort.csv",
                "cohort/cohort.csv",
            ),
        )
    if cohort_file is None:
        return None

    return _estimate_benchmarks_from_protocol_and_cohort(
        proto_obj,
        cohort_file,
        horizon_days=horizon_days,
        contrast_label=contrast_label,
        axis_max=axis_max,
    )


def load_tipping_contour_from_run_dir(
    run_dir: Path,
    *,
    horizon_days: float | None = None,
    measure_label: str | None = None,
    include_benchmarks: bool = True,
) -> dict[str, Any]:
    """Read-only extraction of 2D tipping-point contour (and baseline covariate benchmarks) from a persisted run directory.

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

    if not include_benchmarks:
        return _attach_benchmarks_to_contour(contour, None, None)

    domain = contour.get("axis_domain") if isinstance(contour.get("axis_domain"), dict) else {}
    axis_max = float(domain.get("rr_ud_max") or 3.5)
    bench_res = estimate_run_dir_covariate_benchmarks(
        run_dir,
        horizon_days=contour.get("horizon_days"),
        contrast_label=contour.get("contrast_label"),
        axis_max=axis_max,
    )
    if bench_res is not None:
        _attach_benchmarks_to_contour(
            contour,
            bench_res["measured_covariate_benchmarks"],
            bench_res["skipped_covariates"],
            outcome_metadata=_benchmark_outcome_metadata(bench_res),
        )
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

    domain = contour.get("axis_domain") if isinstance(contour.get("axis_domain"), dict) else {}
    axis_max = float(domain.get("rr_ud_max") or 3.5)
    bench_res = estimate_run_dir_covariate_benchmarks(
        bundle_dir,
        horizon_days=contour.get("horizon_days"),
        contrast_label=contour.get("contrast_label"),
        axis_max=axis_max,
    )
    if bench_res is not None:
        _attach_benchmarks_to_contour(
            contour,
            bench_res["measured_covariate_benchmarks"],
            bench_res["skipped_covariates"],
            outcome_metadata=_benchmark_outcome_metadata(bench_res),
        )

    svg_text = render_tipping_point_contour_svg(contour)
    summary = build_tipping_sensitivity_summary(contour)

    dest_json = _assert_contained_in_dir(bundle_dir, bundle_dir / TIPPING_CONTOUR_JSON_FILENAME)
    dest_svg = _assert_contained_in_dir(bundle_dir, bundle_dir / TIPPING_CONTOUR_SVG_FILENAME)
    _atomic_write_file(dest_json, json_bytes(contour))
    _atomic_write_file(dest_svg, (svg_text + "\n").encode("utf-8"))

    updated_rel_files: list[str] = [TIPPING_CONTOUR_JSON_FILENAME, TIPPING_CONTOUR_SVG_FILENAME]

    # Attach lightweight backward-compatible summary (including aggregate benchmark coordinates) to estimates.json / ccw_estimates.json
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
        f'<div class="section-card" data-tipping-contour-ccw-host="{TIPPING_CONTOUR_SLICE}">'
        f"<h2>未测混杂二维临界翻转等高线矩阵与基线协变量条件偏关联标尺（Ding &amp; VanderWeele · {TIPPING_CONTOUR_SLICE}）</h2>"
        + render_tipping_point_contour_html_card(contour, svg_markup=svg_text)
        + "</div>"
    )
    for ccw_html_rel in ("ccw_preview_report.html",):
        ccw_html_path = bundle_dir / ccw_html_rel
        if os.path.lexists(ccw_html_path) and not os.path.islink(ccw_html_path) and ccw_html_path.is_file():
            _assert_contained_in_dir(bundle_dir, ccw_html_path)
            raw_html = ccw_html_path.read_text(encoding="utf-8")
            if 'class="chart-card tipping-contour-card"' not in raw_html:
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
    benchmarks_json: Path | None = None,
    cohort_csv: Path | None = None,
    protocol_json: Path | None = None,
    no_benchmarks: bool = False,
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
    if benchmarks_json is not None and cohort_csv is not None:
        raise ContractError(
            "INVALID_TIPPING_CLI_ARGS",
            "INVALID_TIPPING_CLI_ARGS: '--benchmarks-json' and '--cohort' cannot be combined.",
        )
    if no_benchmarks and (benchmarks_json is not None or cohort_csv is not None):
        raise ContractError(
            "INVALID_TIPPING_CLI_ARGS",
            "INVALID_TIPPING_CLI_ARGS: '--no-benchmarks' cannot be combined with '--benchmarks-json' or '--cohort'.",
        )
    if cohort_csv is not None and protocol_json is None and run_dir is None:
        raise ContractError(
            "INVALID_TIPPING_CLI_ARGS",
            "INVALID_TIPPING_CLI_ARGS: '--cohort' requires '--protocol <path>' when '--run-dir' is not supplied.",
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
            include_benchmarks=(not no_benchmarks and benchmarks_json is None and cohort_csv is None),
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

    domain = contour.get("axis_domain") if isinstance(contour.get("axis_domain"), dict) else {}
    axis_max = float(domain.get("rr_ud_max") or 3.5)

    if benchmarks_json is not None:
        _, raw_payload = read_strict_json(benchmarks_json, max_bytes=1024 * 1024, io_error_code="BENCHMARKS_IO_ERROR")
        b_list, s_list = load_benchmarks_from_json_payload(raw_payload)
        _attach_benchmarks_to_contour(contour, b_list, s_list)
    elif cohort_csv is not None:
        if protocol_json is not None:
            _, proto_obj = read_strict_json(protocol_json, max_bytes=256 * 1024, io_error_code="PROTOCOL_IO_ERROR")
        else:
            assert run_dir is not None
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
                raise ContractError("MISSING_PROTOCOL_IN_RUN_DIR", f"No protocol found in {run_dir}")
            _, proto_obj = read_strict_json(proto_file, max_bytes=256 * 1024, io_error_code="PROTOCOL_IO_ERROR")
        if not isinstance(proto_obj, dict):
            raise ContractError("INVALID_TIPPING_INPUT", "INVALID_TIPPING_INPUT: protocol JSON must be an object.")
        est_b = _estimate_benchmarks_from_protocol_and_cohort(
            proto_obj,
            cohort_csv,
            horizon_days=contour.get("horizon_days"),
            contrast_label=contour.get("contrast_label"),
            axis_max=axis_max,
        )
        if est_b is None:
            raise ContractError(
                "INVALID_TIPPING_INPUT",
                f"INVALID_TIPPING_INPUT: unable to resolve baseline covariates, treatment, and outcome from '{cohort_csv.name}'.",
            )
        _attach_benchmarks_to_contour(
            contour,
            est_b["measured_covariate_benchmarks"],
            est_b["skipped_covariates"],
            outcome_metadata=_benchmark_outcome_metadata(est_b),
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
    "BENCHMARK_METHOD_CONDITIONAL_IQR",
    "CI_CROSSES_NULL_NOTE_ZH",
    "COLLINEARITY_WARNING_ZH",
    "POINT_AT_NULL_NOTE_ZH",
    "TIPPING_CONTOUR_ARTIFACTS",
    "TIPPING_CONTOUR_BENCHMARK_DISCLAIMER_ZH",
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
    "estimate_measured_covariate_benchmarks",
    "estimate_run_dir_covariate_benchmarks",
    "extract_tipping_contour_from_estimates",
    "is_tipping_contour_enabled",
    "load_benchmarks_from_json_payload",
    "load_tipping_contour_from_run_dir",
    "render_tipping_point_contour_html_card",
    "render_tipping_point_contour_svg",
    "tipping_contour_command",
]
