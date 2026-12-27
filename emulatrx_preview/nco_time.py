"""Prespecified, run-anchored NCO risk windows for the Step-5 interpretation layer.

The existing weighted NCO estimator is called unchanged for each window. Windowed
events are baseline-cohort event indicators; no delayed-entry Cox model is implied.
Only aggregate diagnostics and a stable run receipt leave this module.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pandas as pd

from emulatrx_tte._common import ContractError
from emulatrx_tte.benchmarking import evaluate_negative_control_outcome


WINDOW_INCOMPARABLE_ZH = "时间窗不可比，不宜直接外推至主结局全随访期；正向一致性徽章已抑制。"
WINDOW_NULL_WARNING_ZH = "阴性对照未告警不证明无未测残余偏倚。"


def _whole_day(value: object, code: str) -> int:
    if isinstance(value, bool):
        raise ContractError(code, "时间窗边界必须是整数日。")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ContractError(code, "时间窗边界必须是整数日。") from None
    if not math.isfinite(number) or not number.is_integer():
        raise ContractError(code, "时间窗边界必须是整数日。")
    return int(number)


def _main_window(run_record: dict) -> tuple[int, int]:
    protocol = run_record.get("normalized_protocol")
    if not isinstance(protocol, dict):
        raise ContractError("NCO_MAIN_WINDOW_UNAVAILABLE", "运行缺少已锁定的标准化方案，无法比对 NCO 时间窗。")
    time_zero = protocol.get("time_zero")
    followup = protocol.get("followup")
    if not isinstance(time_zero, dict) or not isinstance(followup, dict):
        raise ContractError("NCO_MAIN_WINDOW_UNAVAILABLE", "运行缺少 t0 或主结局随访期。")
    landmark = _whole_day(time_zero.get("landmark_day", 0), "NCO_MAIN_WINDOW_UNAVAILABLE")
    horizons = followup.get("horizon_days")
    if not isinstance(horizons, list) or not horizons:
        raise ContractError("NCO_MAIN_WINDOW_UNAVAILABLE", "运行缺少主结局随访终点。")
    end_day = max(_whole_day(v, "NCO_MAIN_WINDOW_UNAVAILABLE") for v in horizons)
    if landmark < 0 or end_day <= landmark:
        raise ContractError("NCO_MAIN_WINDOW_UNAVAILABLE", "主结局随访期与地标日不一致。")
    return landmark + 1, end_day


def validate_prespecified_nco_time_request(payload: dict, run_record: dict, cohort: pd.DataFrame) -> dict:
    """Validate an explicit t0-relative window plan before any new artifact is written."""
    if not str(payload.get("negative_control_outcome_col") or "").strip():
        raise ContractError("NCO_OUTCOME_COLUMN_REQUIRED", "必须预设 NCO 结局列。")
    time_col = payload.get("negative_control_time_col")
    if not isinstance(time_col, str) or not time_col.strip():
        raise ContractError("NCO_TIME_COLUMN_REQUIRED", "必须预设 NCO 事件/删失时间列。")
    time_col = time_col.strip()
    if time_col not in cohort.columns:
        raise ContractError("NCO_TIME_COLUMN_INVALID", "NCO 时间列不存在。")
    times = pd.to_numeric(cohort[time_col], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(times)) or np.any(times <= 0.0):
        raise ContractError("NCO_TIME_COLUMN_INVALID", "NCO 时间列必须为相对 t0 的有限正数日。")

    t0 = payload.get("negative_control_t0_day")
    if t0 is None or _whole_day(t0, "NCO_T0_MISMATCH") != 0:
        raise ContractError("NCO_T0_MISMATCH", "NCO 时间列必须以已锁定运行的 t0=0 日计时。")

    main_start, main_end = _main_window(run_record)
    windows = payload.get("negative_control_risk_windows")
    if not isinstance(windows, list) or not 1 <= len(windows) <= 4:
        raise ContractError("NCO_RISK_WINDOWS_REQUIRED", "必须显式预设 1–4 个 NCO 风险时间窗。")
    normalized = []
    seen_labels: set[str] = set()
    for item in windows:
        if not isinstance(item, dict) or set(item) != {"label", "start_day", "end_day"}:
            raise ContractError("NCO_RISK_WINDOW_INVALID", "每个时间窗必须且只能包含 label、start_day、end_day。")
        label = item.get("label")
        if not isinstance(label, str) or not label.strip() or len(label.strip()) > 40:
            raise ContractError("NCO_RISK_WINDOW_INVALID", "时间窗标签须为不超过 40 字的非空文本。")
        label = label.strip()
        if label in seen_labels:
            raise ContractError("NCO_RISK_WINDOW_INVALID", "时间窗标签不得重复。")
        seen_labels.add(label)
        start = _whole_day(item.get("start_day"), "NCO_RISK_WINDOW_INVALID")
        end = _whole_day(item.get("end_day"), "NCO_RISK_WINDOW_INVALID")
        if start < main_start or end > main_end:
            raise ContractError("NCO_WINDOW_OUTSIDE_FOLLOWUP", "NCO 时间窗超出已锁定主结局随访期或起于 t0/地标之前。")
        if start > end:
            raise ContractError("NCO_RISK_WINDOW_INVALID", "时间窗起始日不得晚于结束日。")
        normalized.append({"label": label, "start_day": start, "end_day": end})
    ordered = sorted(normalized, key=lambda w: (w["start_day"], w["end_day"]))
    if any(left["end_day"] >= right["start_day"] for left, right in zip(ordered, ordered[1:])):
        raise ContractError("NCO_RISK_WINDOW_INVALID", "预设 NCO 时间窗不得重叠。")
    return {
        "time_col": time_col,
        "times": times,
        "windows": normalized,
        "main_window": [main_start, main_end],
    }


def _coarsen_band_5(value: int) -> str:
    """Coarsen an aggregate count into a 5-wide privacy band (or '<5' for 0..4)."""
    if value < 5:
        return "<5"
    low = (value // 5) * 5
    return f"{low}-{low + 4}"


def _coarsen_pct_band_10(fraction: float) -> str:
    """Coarsen an at-risk proportion into a 10%-wide band that cannot invert exact counts."""
    pct = max(0.0, min(100.0, float(fraction) * 100.0))
    if pct < 10.0:
        return "<10%"
    if pct >= 90.0:
        return "90-100%"
    low = int(pct // 10) * 10
    return f"{low}-{low + 9}%"


_INVERTIBLE_NCO_METRIC_KEYS = (
    "weighted_risk_treated",
    "weighted_risk_control",
    "weighted_rd",
    "weighted_rr",
    "weighted_hr",
    "estimate",
    "ci_lower",
    "ci_upper",
    "p_nco",
    "risk_difference",
    "risk_ratio",
    "log_rr",
    "se",
    "se_log",
    "ci_95",
)


def sanitize_nco_small_cells(nco: dict | None, *, force_complementary: bool = False) -> dict | None:
    """Apply <5 primary and complementary suppression to public NCO counts and invertible risk/effect metrics."""
    if not isinstance(nco, dict):
        return nco
    out = dict(nco)
    has_t = "events_treated" in out
    has_c = "events_control" in out
    if not has_t and not has_c and not force_complementary:
        return out
    raw_t = out.get("events_treated")
    raw_c = out.get("events_control")
    t_is_num = isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool)
    c_is_num = isinstance(raw_c, (int, float)) and not isinstance(raw_c, bool)
    t_small = (t_is_num and raw_t < 5) or raw_t == "<5"
    c_small = (c_is_num and raw_c < 5) or raw_c == "<5"
    already_suppressed = (
        raw_t in ("<5", "suppressed_complementary")
        or raw_c in ("<5", "suppressed_complementary")
        or bool(out.get("small_cell_suppressed"))
        or bool(out.get("risk_metrics_suppressed"))
    )
    if not (t_small or c_small or already_suppressed or force_complementary):
        return out
    if has_t:
        out["events_treated"] = "<5" if t_small else "suppressed_complementary"
    if has_c:
        out["events_control"] = "<5" if c_small else "suppressed_complementary"
    if "events" in out:
        out["events"] = "suppressed_complementary"
    if "events_total" in out:
        out["events_total"] = "suppressed_complementary"
    for metric_key in _INVERTIBLE_NCO_METRIC_KEYS:
        if metric_key in out:
            out[metric_key] = None
    out["small_cell_suppressed"] = True
    out["risk_metrics_suppressed"] = True
    return out


def evaluate_prespecified_nco_windows(
    payload: dict,
    run_record: dict,
    cohort: pd.DataFrame,
    weights,
    treatment_col: str,
    outcome_col: str | None,
    base_report: dict,
) -> dict:
    """Attach separate aggregate window diagnostics and suppress misleading badges."""
    parsed = validate_prespecified_nco_time_request(payload, run_record, cohort)
    if base_report.get("status") != "benchmarked":
        return base_report
    nco_col = str(payload["negative_control_outcome_col"]).strip()
    if nco_col not in cohort.columns:
        raise ContractError("INVALID_NEGATIVE_CONTROL_COLUMN", "预设 NCO 结局列不存在。")
    raw_event = pd.to_numeric(cohort[nco_col], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(raw_event)) or not np.all(np.isin(raw_event, (0.0, 1.0))):
        raise ContractError("INVALID_NEGATIVE_CONTROL_COLUMN", "NCO 结局列必须严格为二元 {0,1}。")
    main_window = parsed["main_window"]
    main_start = main_window[0]
    trt = pd.to_numeric(cohort[treatment_col], errors="coerce").to_numpy(dtype=float) if treatment_col in cohort.columns else np.full(len(cohort), np.nan)
    weight_arr = np.asarray(weights, dtype=float)
    n_baseline_total = int(len(cohort))
    n_baseline_treated = int(np.sum(trt == 1.0))
    n_baseline_control = int(np.sum(trt == 0.0))
    full_events_treated = int(np.sum((raw_event == 1.0) & (trt == 1.0)))
    full_events_control = int(np.sum((raw_event == 1.0) & (trt == 0.0)))

    def _weighted_ess(mask: np.ndarray) -> float:
        if len(weight_arr) != len(cohort) or not np.any(mask):
            return 0.0
        w = weight_arr[mask]
        w = w[np.isfinite(w) & (w > 0.0)]
        if w.size == 0:
            return 0.0
        denom = float(np.sum(w * w))
        return float(np.sum(w) ** 2 / denom) if denom > 0.0 else 0.0

    def _suppress_event_pair(c_treated: int, c_control: int, *, force: bool = False) -> tuple[int | str, int | str, int | str, bool]:
        """Apply strict <5 primary + complementary small-cell suppression to a 2-arm event count pair."""
        if not force and c_treated >= 5 and c_control >= 5:
            return c_treated, c_control, c_treated + c_control, False
        pub_t: int | str = "<5" if c_treated < 5 else "suppressed_complementary"
        pub_c: int | str = "<5" if c_control < 5 else "suppressed_complementary"
        return pub_t, pub_c, "suppressed_complementary", True

    def _coarsen_risk_pair(
        c_treated: int,
        c_control: int,
        *,
        baseline_treated: int | None = None,
        baseline_control: int | None = None,
    ) -> tuple[str, str, str, bool]:
        """Coarsen risk-set counts into 5-wide bands with <5 + complementary suppression."""
        primary_small = c_treated < 5 or c_control < 5
        exited_small = False
        if baseline_treated is not None and baseline_control is not None:
            exited_t = baseline_treated - c_treated
            exited_c = baseline_control - c_control
            exited_small = (0 < exited_t < 5) or (0 < exited_c < 5)
        if primary_small or exited_small:
            pub_t = "<5" if c_treated < 5 else "suppressed_complementary"
            pub_c = "<5" if c_control < 5 else "suppressed_complementary"
            return pub_t, pub_c, "suppressed_complementary", True
        return _coarsen_band_5(c_treated), _coarsen_band_5(c_control), _coarsen_band_5(c_treated + c_control), False

    pub_base_t, pub_base_c, pub_base_tot, base_suppressed = _coarsen_risk_pair(
        n_baseline_treated,
        n_baseline_control,
    )

    # First pass: compute diagnostics and raw window counts so cross-window / full-period
    # complementary suppression can close all within-report subtraction leaks (e.g. 10 - 6 = 4).
    staged = []
    for window in parsed["windows"]:
        in_window = (parsed["times"] >= window["start_day"]) & (parsed["times"] <= window["end_day"])
        at_risk = parsed["times"] >= window["start_day"]
        window_event = raw_event.astype(bool) & in_window
        window_cohort = cohort.copy()
        internal_col = "__nco_time_window_event"
        if internal_col in window_cohort.columns:
            raise ContractError("NCO_RISK_WINDOW_INVALID", "NCO 内部事件列发生命名冲突。")
        window_cohort[internal_col] = window_event.astype(int)
        raw_diagnostic = evaluate_negative_control_outcome(
            window_cohort,
            treatment_col=treatment_col,
            weights=weights,
            negative_control_outcome_col=internal_col,
            outcome_col=outcome_col,
        )
        n_at_risk_treated = int(np.sum(at_risk & (trt == 1.0)))
        n_at_risk_control = int(np.sum(at_risk & (trt == 0.0)))
        events_treated = int(np.sum(window_event & (trt == 1.0)))
        events_control = int(np.sum(window_event & (trt == 0.0)))
        staged.append(
            {
                "window": window,
                "at_risk": at_risk,
                "raw_diagnostic": raw_diagnostic,
                "n_at_risk_treated": n_at_risk_treated,
                "n_at_risk_control": n_at_risk_control,
                "events_treated": events_treated,
                "events_control": events_control,
            }
        )

    sum_win_ev_t = sum(item["events_treated"] for item in staged)
    sum_win_ev_c = sum(item["events_control"] for item in staged)
    residual_ev_t = full_events_treated - sum_win_ev_t
    residual_ev_c = full_events_control - sum_win_ev_c
    any_win_ev_small_t = any(item["events_treated"] < 5 for item in staged)
    any_win_ev_small_c = any(item["events_control"] < 5 for item in staged)
    cross_window_event_suppress = bool(
        full_events_treated < 5
        or full_events_control < 5
        or (0 < residual_ev_t < 5)
        or (0 < residual_ev_c < 5)
        or (any_win_ev_small_t and residual_ev_t < 5)
        or (any_win_ev_small_c and residual_ev_c < 5)
    )

    results = []
    for item in staged:
        window = item["window"]
        at_risk = item["at_risk"]
        raw_diagnostic = item["raw_diagnostic"]
        n_at_risk_treated = item["n_at_risk_treated"]
        n_at_risk_control = item["n_at_risk_control"]
        events_treated = item["events_treated"]
        events_control = item["events_control"]
        frac_treated = n_at_risk_treated / n_baseline_treated if n_baseline_treated else 0.0
        frac_control = n_at_risk_control / n_baseline_control if n_baseline_control else 0.0
        sparse_risk_set = bool(
            n_at_risk_treated < 10
            or n_at_risk_control < 10
            or (n_baseline_treated > 0 and frac_treated < 0.20)
            or (n_baseline_control > 0 and frac_control < 0.20)
        )

        pub_risk_t, pub_risk_c, pub_risk_tot, risk_suppressed = _coarsen_risk_pair(
            n_at_risk_treated,
            n_at_risk_control,
            baseline_treated=n_baseline_treated,
            baseline_control=n_baseline_control,
        )
        pub_ev_t, pub_ev_c, pub_ev_tot, events_suppressed = _suppress_event_pair(
            events_treated,
            events_control,
            force=cross_window_event_suppress,
        )
        hide_risk_derived = risk_suppressed or base_suppressed
        small_cell_suppressed = bool(risk_suppressed or events_suppressed or base_suppressed)
        ess_1 = _weighted_ess(at_risk & (trt == 1.0))
        ess_0 = _weighted_ess(at_risk & (trt == 0.0))

        risk_set = {
            "denominator_basis": "baseline_cohort_event_indicator",
            "risk_set_coarsening_width": 5,
            "is_late_window": bool(window["start_day"] > main_start),
            "n_at_risk": pub_risk_tot,
            "n_at_risk_treated": pub_risk_t,
            "n_at_risk_control": pub_risk_c,
            "n_baseline_total": pub_base_tot,
            "n_baseline_treated": pub_base_t,
            "n_baseline_control": pub_base_c,
            "at_risk_fraction_treated": None if hide_risk_derived else _coarsen_pct_band_10(frac_treated),
            "at_risk_fraction_control": None if hide_risk_derived else _coarsen_pct_band_10(frac_control),
            "weighted_at_risk_ess_treated": None if risk_suppressed else _coarsen_band_5(int(math.floor(ess_1))),
            "weighted_at_risk_ess_control": None if risk_suppressed else _coarsen_band_5(int(math.floor(ess_0))),
            "events": pub_ev_tot,
            "events_total": pub_ev_tot,
            "events_treated": pub_ev_t,
            "events_control": pub_ev_c,
            "sparse_risk_set_denominator": sparse_risk_set,
            "risk_set_small_cell_suppressed": risk_suppressed,
            "events_small_cell_suppressed": events_suppressed,
            "small_cell_suppressed": small_cell_suppressed,
        }
        diagnostic = sanitize_nco_small_cells(raw_diagnostic, force_complementary=events_suppressed)
        diagnostic["n_at_risk"] = pub_risk_tot
        diagnostic["n_at_risk_treated"] = pub_risk_t
        diagnostic["n_at_risk_control"] = pub_risk_c
        diagnostic["events"] = pub_ev_tot
        diagnostic["events_total"] = pub_ev_tot
        diagnostic["events_treated"] = pub_ev_t
        diagnostic["events_control"] = pub_ev_c
        diagnostic["sparse_risk_set_denominator"] = sparse_risk_set
        diagnostic["small_cell_suppressed"] = small_cell_suppressed
        if events_suppressed:
            diagnostic["risk_metrics_suppressed"] = True
        results.append({"window": window, "risk_set": risk_set, "diagnostic": diagnostic})

    comparable = len(parsed["windows"]) == 1 and [
        parsed["windows"][0]["start_day"], parsed["windows"][0]["end_day"]
    ] == main_window
    sanitized_full_nco = sanitize_nco_small_cells(
        base_report.get("negative_control"),
        force_complementary=cross_window_event_suppress,
    )
    full_period_red = bool((sanitized_full_nco or {}).get("residual_confounding_alert"))
    window_alerts = [
        {
            "label": result["window"]["label"],
            "start_day": result["window"]["start_day"],
            "end_day": result["window"]["end_day"],
            "alert_code": result["diagnostic"].get("alert_code") or result["diagnostic"].get("gate_code"),
            "estimate": result["diagnostic"].get("estimate"),
            "p_nco": result["diagnostic"].get("p_nco"),
            "n_at_risk": result["risk_set"]["n_at_risk"],
            "events": result["risk_set"]["events"],
            "sparse_risk_set_denominator": result["risk_set"]["sparse_risk_set_denominator"],
            "risk_metrics_suppressed": bool(result["diagnostic"].get("risk_metrics_suppressed")),
        }
        for result in results
        if result["diagnostic"].get("residual_confounding_alert")
    ]
    window_red = bool(window_alerts)
    any_red = full_period_red or window_red
    any_inconclusive = any(result["diagnostic"].get("status") != "evaluated" for result in results)

    stable_identity = {
        "run_id": run_record.get("run_id"),
        "input_sha256": (run_record.get("ingest_manifest") or {}).get("input_sha256"),
        "normalized_protocol": run_record.get("normalized_protocol"),
        "gate_status": run_record.get("gate_status"),
    }
    run_sha = hashlib.sha256(json.dumps(stable_identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                        default=str).encode("utf-8")).hexdigest()
    column_mapping = (run_record.get("ingest_manifest") or {}).get("column_mapping") or {}
    source_treatment_col = column_mapping.get("treatment_column") if isinstance(column_mapping, dict) else None
    receipt = {
        "treatment_col": str(source_treatment_col or treatment_col),
        "analysis_treatment_col": treatment_col,
        "negative_control_outcome_col": nco_col,
        "negative_control_time_col": parsed["time_col"],
        "t0_day": 0,
        "main_outcome_window_days": main_window,
        "risk_windows": parsed["windows"],
        "run_sha256": run_sha,
        "ipd_used": False,
    }
    report = dict(base_report)
    if sanitized_full_nco is not None:
        report["negative_control"] = dict(sanitized_full_nco)
    report["negative_control_time_receipt"] = receipt
    report["negative_control_windows"] = results
    report["negative_control_window_comparability"] = "comparable" if comparable else "incomparable"
    report["negative_control_window_message_zh"] = (
        WINDOW_NULL_WARNING_ZH if comparable else WINDOW_INCOMPARABLE_ZH + " " + WINDOW_NULL_WARNING_ZH
    )
    # Keep full-period NCO status strictly separated from window-level alerts;
    # never overwrite report["negative_control"] with a sub-window diagnostic.
    report["negative_control_full_period"] = (
        dict(sanitized_full_nco) if isinstance(sanitized_full_nco, dict) else sanitized_full_nco
    )
    report["negative_control_window_alerts"] = window_alerts
    report["window_level_residual_confounding_alert"] = window_red
    report["negative_control_any_alert"] = any_red
    report["negative_control_alert_sources"] = [
        source for source, active in (("full_period", full_period_red), ("window", window_red)) if active
    ]
    report["primary_nco_overwritten_by_window"] = False
    if any_red:
        report["consistency_conclusion_allowed"] = False
        report["overall_validity_flag"] = "high_residual_bias_risk"
    elif not comparable or any_inconclusive:
        report["consistency_conclusion_allowed"] = False
        report["overall_validity_flag"] = (
            "nco_inconclusive_underpowered" if any_inconclusive else "nco_time_window_incomparable"
        )
    return report
