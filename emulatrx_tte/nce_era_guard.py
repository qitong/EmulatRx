"""Pure-synthetic, diagnostic-only NCE, calendar-era and assessment audit."""

from __future__ import annotations

import math
import os
import re
import sys
from collections import defaultdict


class NceEraError(Exception):
    def __init__(self, code: str, message: str, *, exit_code: int = 2, diagnostic: dict | None = None):
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code
        self.diagnostic = diagnostic or {}

    def payload(self) -> dict:
        return {"error_code": self.code, "exit_code": self.exit_code, "message": str(self),
                "diagnostic": self.diagnostic}


def is_nce_era_enabled() -> bool:
    return os.environ.get("EMULATRX_ENABLE_NCE_ERA_GUARD", "1").strip().lower() not in {"0", "false", "off", "no"}


def assert_nce_era_enabled() -> None:
    if not is_nce_era_enabled():
        raise NceEraError("NCE_ERA_GUARD_DISABLED", "NCE/Era guard is disabled")


def _number(value, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise NceEraError("INVALID_NCE_ERA_NUMBER", f"{label} must be a finite number")
    if positive and value <= 0:
        raise NceEraError("INVALID_NCE_ERA_NUMBER", f"{label} must be positive")
    return float(value)


def _binary(value, label: str) -> int:
    if type(value) is not int or value not in (0, 1):
        raise NceEraError("INVALID_NCE_ERA_BINARY", f"{label} must be integer 0 or 1")
    return value


def _risk(rows: list[dict], key: str) -> float | None:
    return sum(row[key] for row in rows) / len(rows) if rows else None


def _log_assessment_rate(rows: list[dict]) -> float:
    """Average reciprocal interval in log space; finite positive intervals stay valid."""
    terms = [-math.log(row["visit_interval_days"]) for row in rows]
    largest = max(terms)
    return largest + math.log(math.fsum(math.exp(term - largest) for term in terms) / len(terms))


def _finite_exp(value: float) -> float | None:
    return math.exp(value) if math.log(sys.float_info.min * sys.float_info.epsilon) <= value <= math.log(sys.float_info.max) else None


def analyze_nce_era_guard(payload: dict) -> dict:
    """Compute aggregate diagnostics only. No causal effect adjustment is performed."""
    assert_nce_era_enabled()
    if not isinstance(payload, dict) or payload.get("project_mode") != "synthetic_only" or "user_cohort" in payload:
        raise NceEraError("NCE_ERA_SYNTHETIC_ONLY", "Only synthetic_only input is allowed")
    if set(payload) - {"project_mode", "protocol", "rows", "run_id"}:
        raise NceEraError("NCE_ERA_UNEXPECTED_FIELD", "Unexpected request field")
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict):
        raise NceEraError("NCE_ERA_PROTOCOL_REQUIRED", "Explicit protocol is required")
    if set(protocol) - {"t0_day", "nce_window", "nce_exclusion_rationale", "alert_thresholds"}:
        raise NceEraError("NCE_ERA_UNEXPECTED_FIELD", "Unexpected protocol field")
    rationale = protocol.get("nce_exclusion_rationale")
    if not isinstance(rationale, str) or len(rationale.strip()) < 12 or len(set(rationale.strip())) < 4:
        raise NceEraError("NCE_EXCLUSION_RATIONALE_REQUIRED", "Written biological exclusion rationale is required")
    t0 = _number(protocol.get("t0_day"), "t0_day")
    window = protocol.get("nce_window")
    if not isinstance(window, dict) or "start_day" not in window or "end_day" not in window:
        raise NceEraError("NCE_PREBASELINE_WINDOW_REQUIRED", "Explicit pre-baseline NCE window is required")
    start = _number(window["start_day"], "nce_window.start_day")
    end = _number(window["end_day"], "nce_window.end_day")
    if start > end or end >= t0:
        raise NceEraError("NCE_PREBASELINE_WINDOW_INVALID", "NCE window must end strictly before t0")
    thresholds = protocol.get("alert_thresholds")
    if not isinstance(thresholds, dict) or not all(k in thresholds for k in
            ("nce_alpha", "max_abs_nce_rd", "max_visit_rate_ratio")):
        raise NceEraError("NCE_ERA_THRESHOLDS_REQUIRED", "All alert thresholds must be explicitly supplied")
    if set(thresholds) - {"nce_alpha", "max_abs_nce_rd", "max_visit_rate_ratio"}:
        raise NceEraError("NCE_ERA_UNEXPECTED_FIELD", "Unexpected threshold field")
    alpha = _number(thresholds["nce_alpha"], "nce_alpha", positive=True)
    max_rd = _number(thresholds["max_abs_nce_rd"], "max_abs_nce_rd")
    max_vrr = _number(thresholds["max_visit_rate_ratio"], "max_visit_rate_ratio", positive=True)
    if alpha >= 1 or max_rd < 0 or max_rd > 1 or max_vrr < 1:
        raise NceEraError("INVALID_NCE_ERA_THRESHOLD", "Thresholds must satisfy alpha<1, 0<=RD<=1, visit ratio>=1")
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows or len(rows) > 100_000:
        raise NceEraError("NCE_ERA_ROWS_REQUIRED", "Nonempty bounded synthetic rows are required")
    clean: list[dict] = []
    seen: set[str] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise NceEraError("NCE_ERA_ROW_INVALID", f"row {idx} must be an object")
        if set(row) - {"subject_id", "calendar_era", "treatment", "nce", "nce_exposure_day", "outcome",
                       "visit_interval_days", "detection_delay_days", "true_outcome", "visit_detected_outcome"}:
            raise NceEraError("NCE_ERA_UNEXPECTED_FIELD", f"row {idx} contains unapproved fields")
        sid = row.get("subject_id")
        if not isinstance(sid, str) or not re.fullmatch(r"SYN-[A-Za-z0-9_-]+", sid):
            raise NceEraError("NCE_ERA_SYNTHETIC_ONLY", f"row {idx} has no SYN-* subject_id")
        if sid in seen:
            raise NceEraError("NCE_ERA_DUPLICATE_SUBJECT", "Duplicate synthetic subject_id")
        seen.add(sid)
        era = row.get("calendar_era")
        if era not in ("historical", "concurrent"):
            raise NceEraError("NCE_ERA_INVALID_ERA", f"row {idx} requires historical or concurrent era")
        nce = _binary(row.get("nce"), "nce")
        exposure_day = row.get("nce_exposure_day")
        if nce:
            day = _number(exposure_day, "nce_exposure_day")
            if not start <= day <= end or day >= t0:
                raise NceEraError("NCE_POST_BASELINE_EXPOSURE", "NCE exposure must occur inside the pre-t0 window")
        elif exposure_day is not None:
            raise NceEraError("NCE_EXPOSURE_DAY_WITHOUT_EXPOSURE", "Unexposed row cannot carry an exposure day")
        normalized = {"treatment": _binary(row.get("treatment"), "treatment"), "calendar_era": era,
                      "nce": nce, "outcome": _binary(row.get("outcome"), "outcome"),
                      "visit_interval_days": _number(row.get("visit_interval_days"), "visit_interval_days", positive=True)}
        for required_binary in ("true_outcome", "visit_detected_outcome"):
            normalized[required_binary] = _binary(row.get(required_binary), required_binary)
        if normalized["visit_detected_outcome"] and row.get("detection_delay_days") is None:
            raise NceEraError("NCE_ERA_DETECTION_DELAY_REQUIRED", "Detected events require a detection delay")
        if not normalized["visit_detected_outcome"] and row.get("detection_delay_days") is not None:
            raise NceEraError("NCE_ERA_DETECTION_DELAY_WITHOUT_EVENT", "Undetected rows cannot carry a detection delay")
        if "detection_delay_days" in row and row["detection_delay_days"] is not None:
            normalized["detection_delay_days"] = _number(row["detection_delay_days"], "detection_delay_days")
            if normalized["detection_delay_days"] < 0:
                raise NceEraError("INVALID_NCE_ERA_NUMBER", "detection_delay_days cannot be negative")
        clean.append(normalized)

    by_era_arm: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    by_arm: dict[int, list[dict]] = defaultdict(list)
    by_nce: dict[int, list[dict]] = defaultdict(list)
    for row in clean:
        by_era_arm[row["calendar_era"]][row["treatment"]].append(row)
        by_arm[row["treatment"]].append(row)
        by_nce[row["nce"]].append(row)
    if not by_era_arm["concurrent"][0] or not by_era_arm["concurrent"][1]:
        raise NceEraError("NCE_ERA_POSITIVITY_COLLINEAR", "No concurrent overlap between treatment arms",
                          exit_code=3, diagnostic={"concurrent_control_n": len(by_era_arm["concurrent"][0]),
                                                   "concurrent_treated_n": len(by_era_arm["concurrent"][1]),
                                                   "label": "年代-治疗完全共线；同期比较不可识别"})
    if not by_nce[0] or not by_nce[1] or not by_arm[0] or not by_arm[1]:
        raise NceEraError("NCE_ERA_COMPARISON_UNAVAILABLE", "Both NCE and treatment groups are required")
    p1, p0 = _risk(by_nce[1], "outcome"), _risk(by_nce[0], "outcome")
    rd = p1 - p0
    se = math.sqrt(p1 * (1-p1) / len(by_nce[1]) + p0 * (1-p0) / len(by_nce[0]))
    z = rd / se if se else None
    # A degenerate unpooled Wald SE cannot turn perfect separation into a clean card.
    p_value = math.erfc(abs(z)/math.sqrt(2)) if z is not None else (0.0 if rd else 1.0)
    nce_alert = bool(p_value is not None and p_value <= alpha and abs(rd) > max_rd)

    era_table = []
    for era in ("historical", "concurrent"):
        arm_rows = by_era_arm[era]
        present = [arm for arm in (0, 1) if arm_rows[arm]]
        sparse = any(
            len(arm_rows[arm]) < 5
            or sum(r["outcome"] for r in arm_rows[arm]) < 5
            or len(arm_rows[arm]) - sum(r["outcome"] for r in arm_rows[arm]) < 5
            for arm in present
        )
        cells = {}
        for arm in (0, 1):
            subset = arm_rows[arm]
            events = sum(r["outcome"] for r in subset)
            cells["treated" if arm else "control"] = {
                "n": len(subset) if not sparse else "<5 masked",
                "events": events if not sparse else "<5 masked",
                "risk": events/len(subset) if subset and not sparse else None,
            }
        era_table.append({"era": era, "cells": cells, "small_cell_masked": sparse,
                          "label": "稀疏无结论" if sparse else "descriptive_only"})
    nce_exposed_events = sum(row["outcome"] for row in by_nce[1])
    nce_unexposed_events = sum(row["outcome"] for row in by_nce[0])
    nce_cells = (len(by_nce[1]), len(by_nce[0]), nce_exposed_events,
                 len(by_nce[1]) - nce_exposed_events, nce_unexposed_events,
                 len(by_nce[0]) - nce_unexposed_events)
    any_sparse = any(item["small_cell_masked"] for item in era_table) or any(0 < value < 5 for value in nce_cells)
    if any_sparse:
        # Complementary suppression covers every era and every aggregate that could
        # invert a sparse cell through subtraction or the NCE RD/SE equations.
        for item in era_table:
            item["small_cell_masked"] = True
            item["label"] = "稀疏无结论"
            for cell in item["cells"].values():
                cell.update(n="<5 masked", events="<5 masked", risk=None)
    hc = _risk(by_era_arm["historical"][0], "outcome")
    cc = _risk(by_era_arm["concurrent"][0], "outcome")
    ct = _risk(by_era_arm["concurrent"][1], "outcome")
    historical_rr = ct/hc if hc and not era_table[0]["small_cell_masked"] and not era_table[1]["small_cell_masked"] else None
    concurrent_rr = ct/cc if cc and not era_table[1]["small_cell_masked"] else None

    assessment = {}
    for arm in (0, 1):
        subset = by_arm[arm]
        delays = [r["detection_delay_days"] for r in subset if "detection_delay_days" in r]
        assessment["treated" if arm else "control"] = {
            "n": len(subset), "assessment_rate_per_day": _finite_exp(_log_assessment_rate(subset)),
            "mean_detection_delay_days": sum(delays)/len(delays) if delays else None,
            "true_risk": _risk(subset, "true_outcome") if all("true_outcome" in r for r in subset) else None,
            "visit_detected_risk": _risk(subset, "visit_detected_outcome") if all("visit_detected_outcome" in r for r in subset) else None,
        }
    control, treated = assessment["control"], assessment["treated"]
    log_ratio = _log_assessment_rate(by_arm[1]) - _log_assessment_rate(by_arm[0])
    raw_ratio = _finite_exp(log_ratio)
    ratio = round(raw_ratio, 12) if raw_ratio is not None and 1e-12 <= raw_ratio <= 1e12 else raw_ratio
    vrr_alert = abs(log_ratio) > math.log(max_vrr)
    true_rd = (treated["true_risk"]-control["true_risk"] if treated["true_risk"] is not None and control["true_risk"] is not None else None)
    detected_rd = (treated["visit_detected_risk"]-control["visit_detected_risk"] if treated["visit_detected_risk"] is not None and control["visit_detected_risk"] is not None else None)
    any_alert = nce_alert or vrr_alert
    return {
        "status": "diagnostic_alert" if any_alert else "no_alert", "project_mode": "synthetic_only",
        "n": "<5 masked" if any_sparse else len(clean), "ipd_used": False, "diagnostic_only": True, "causal_effect_adjustment_applied": False,
        "small_cell_masked": any_sparse,
        "nce_association": {"rd_nce": None if any_sparse else rd, "standard_error": None if any_sparse else se,
                            "z_statistic": None if any_sparse else z, "p_value": None if any_sparse else p_value,
                            "nce_exposed_n": None if any_sparse else len(by_nce[1]),
                            "nce_unexposed_n": None if any_sparse else len(by_nce[0]),
                            "residual_confounding_alert": nce_alert},
        "calendar_era": {"strata": era_table, "naive_historical_rr": historical_rr,
                         "concurrent_rr": concurrent_rr, "causal_interpretation_allowed": False},
        "assessment": {"arms": ({arm: {key: ("<5 masked" if key == "n" else None) for key in values}
                                  for arm, values in assessment.items()} if any_sparse else assessment),
                       "visit_rate_ratio": None if any_sparse else ratio,
                       "true_risk_difference": None if any_sparse else true_rd,
                       "visit_detected_risk_difference": None if any_sparse else detected_rd,
                       "detection_bias_difference": None if any_sparse else (detected_rd-true_rd if true_rd is not None and detected_rd is not None else None),
                       "visit_rate_alert": vrr_alert},
        "alert": any_alert, "alert_codes": [code for code, on in
            (("NCE_RESIDUAL_CONFOUNDING_ALERT", nce_alert), ("VISIT_RATE_ASYMMETRY_ALERT", vrr_alert)) if on],
        "no_alert_not_no_bias": not any_alert,
        "notice_zh": "无告警不等于无偏" if not any_alert else "诊断告警仅提示偏倚风险；不可自动扣减治疗效应。",
        "protocol_thresholds": {"nce_alpha": alpha, "max_abs_nce_rd": max_rd, "max_visit_rate_ratio": max_vrr},
    }


def merge_nce_era_receipt(report: dict, receipt: dict | None) -> dict:
    """Preserve a prior red receipt across later benchmark calls that omit NCE/Era."""
    if not isinstance(receipt, dict):
        return report
    existing = report.get("nce_era_guard")
    chosen = receipt if receipt.get("alert") or not isinstance(existing, dict) or not existing.get("alert") else existing
    report["nce_era_guard"] = chosen
    if chosen.get("alert"):
        report["nce_era_alert_preserved"] = True
        report["consistency_conclusion_allowed"] = False
        report["benchmark_badges_enabled"] = False
    return report
