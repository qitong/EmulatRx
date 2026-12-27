"""Prespecified, run-anchored NCO risk windows for the Step-5 interpretation layer.

The existing weighted NCO estimator is called unchanged for each window. Windowed
events are baseline-cohort event indicators; no delayed-entry Cox model is implied.
Only aggregate diagnostics and a stable run receipt leave this module.
"""

from __future__ import annotations

import copy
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
    "p_value",
    "z",
    "risk_difference",
    "risk_ratio",
    "log_rr",
    "se",
    "se_log",
    "ci_95",
)


def _is_finite_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_suppressed_token(value: object) -> bool:
    return value in ("<5", "suppressed_complementary")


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


def _nco_events_suppressed(nco: dict | None) -> bool:
    if not isinstance(nco, dict):
        return False
    raw_t = nco.get("events_treated")
    raw_c = nco.get("events_control")
    raw_ev = nco.get("events")
    raw_tot = nco.get("events_total")
    t_num = _is_finite_num(raw_t)
    c_num = _is_finite_num(raw_c)
    if (t_num and float(raw_t) < 5) or (c_num and float(raw_c) < 5):
        return True
    if (_is_finite_num(raw_ev) and float(raw_ev) < 5) or (_is_finite_num(raw_tot) and float(raw_tot) < 5):
        return True
    if any(_is_suppressed_token(v) for v in (raw_t, raw_c, raw_ev, raw_tot)):
        return True
    if bool(nco.get("events_small_cell_suppressed")) or bool(nco.get("risk_metrics_suppressed")):
        return True
    if bool(nco.get("small_cell_suppressed")):
        if nco.get("events_small_cell_suppressed") is False:
            return False
        if t_num and c_num and float(raw_t) >= 5 and float(raw_c) >= 5:
            return False
        return True
    return False


def sanitize_nco_small_cells(nco: dict | None, *, force_complementary: bool = False) -> dict | None:
    """Apply <5 primary and complementary suppression to public NCO counts and invertible risk/effect metrics."""
    if not isinstance(nco, dict):
        return nco
    out = copy.deepcopy(nco)
    has_t = "events_treated" in out
    has_c = "events_control" in out
    if not has_t and not has_c and not force_complementary:
        if not _nco_events_suppressed(out):
            return out
    raw_t = out.get("events_treated")
    raw_c = out.get("events_control")
    t_is_num = _is_finite_num(raw_t)
    c_is_num = _is_finite_num(raw_c)
    t_small = (t_is_num and float(raw_t) < 5) or raw_t == "<5"
    c_small = (c_is_num and float(raw_c) < 5) or raw_c == "<5"
    already_suppressed = _nco_events_suppressed(out)
    if not (t_small or c_small or already_suppressed or force_complementary):
        return out
    if has_t:
        out["events_treated"] = "<5" if t_small else "suppressed_complementary"
    if has_c:
        out["events_control"] = "<5" if c_small else "suppressed_complementary"
    if "events" in out:
        out["events"] = "<5" if out.get("events") == "<5" else "suppressed_complementary"
    if "events_total" in out:
        out["events_total"] = "<5" if out.get("events_total") == "<5" else "suppressed_complementary"
    for metric_key in _INVERTIBLE_NCO_METRIC_KEYS:
        if metric_key in out:
            out[metric_key] = None
    out["events_small_cell_suppressed"] = True
    out["small_cell_suppressed"] = True
    out["risk_metrics_suppressed"] = True
    return out


def _sanitize_window_risk_set_dict(
    risk_set: dict,
    *,
    force_events_suppressed: bool,
    diag_t_small: bool,
    diag_c_small: bool,
) -> tuple[dict, bool, bool]:
    """Idempotently sanitize a window risk_set dict (including legacy unbanded counts/fractions/ESS)."""
    out = copy.deepcopy(risk_set)

    raw_base_t = out.get("n_baseline_treated")
    raw_base_c = out.get("n_baseline_control")
    raw_base_tot = out.get("n_baseline_total")
    base_t_num = int(round(float(raw_base_t))) if _is_finite_num(raw_base_t) else None
    base_c_num = int(round(float(raw_base_c))) if _is_finite_num(raw_base_c) else None
    base_suppressed = any(_is_suppressed_token(v) for v in (raw_base_t, raw_base_c, raw_base_tot))
    if base_t_num is not None and base_c_num is not None:
        pb_t, pb_c, pb_tot, base_suppressed = _coarsen_risk_pair(base_t_num, base_c_num)
        out["n_baseline_treated"] = pb_t
        out["n_baseline_control"] = pb_c
        if "n_baseline_total" in out:
            out["n_baseline_total"] = pb_tot
    else:
        for bk in ("n_baseline_treated", "n_baseline_control", "n_baseline_total"):
            if bk in out and _is_finite_num(out[bk]):
                val = int(round(float(out[bk])))
                out[bk] = _coarsen_band_5(val)
                if val < 5:
                    base_suppressed = True

    raw_risk_t = out.get("n_at_risk_treated")
    raw_risk_c = out.get("n_at_risk_control")
    raw_risk_tot = out.get("n_at_risk")
    risk_t_num = int(round(float(raw_risk_t))) if _is_finite_num(raw_risk_t) else None
    risk_c_num = int(round(float(raw_risk_c))) if _is_finite_num(raw_risk_c) else None
    risk_suppressed = bool(
        out.get("risk_set_small_cell_suppressed")
        or any(_is_suppressed_token(v) for v in (raw_risk_t, raw_risk_c, raw_risk_tot))
    )
    if risk_t_num is not None and risk_c_num is not None:
        pr_t, pr_c, pr_tot, risk_suppressed = _coarsen_risk_pair(
            risk_t_num,
            risk_c_num,
            baseline_treated=base_t_num,
            baseline_control=base_c_num,
        )
        out["n_at_risk_treated"] = pr_t
        out["n_at_risk_control"] = pr_c
        if "n_at_risk" in out:
            out["n_at_risk"] = pr_tot
    else:
        for rk in ("n_at_risk_treated", "n_at_risk_control", "n_at_risk"):
            if rk in out and _is_finite_num(out[rk]):
                val = int(round(float(out[rk])))
                out[rk] = _coarsen_band_5(val)
                if val < 5:
                    risk_suppressed = True

    hide_risk_derived = bool(risk_suppressed or base_suppressed)
    for fk in ("at_risk_fraction_treated", "at_risk_fraction_control"):
        if fk in out:
            if hide_risk_derived:
                out[fk] = None
            elif _is_finite_num(out[fk]):
                out[fk] = _coarsen_pct_band_10(float(out[fk]))
    for ek in ("weighted_at_risk_ess_treated", "weighted_at_risk_ess_control"):
        if ek in out:
            if risk_suppressed:
                out[ek] = None
            elif _is_finite_num(out[ek]):
                out[ek] = _coarsen_band_5(int(math.floor(float(out[ek]))))

    if any(k in out for k in ("n_at_risk", "n_at_risk_treated", "n_at_risk_control")):
        out["risk_set_coarsening_width"] = 5

    raw_ev_t = out.get("events_treated")
    raw_ev_c = out.get("events_control")
    t_small = diag_t_small or (_is_finite_num(raw_ev_t) and float(raw_ev_t) < 5) or raw_ev_t == "<5"
    c_small = diag_c_small or (_is_finite_num(raw_ev_c) and float(raw_ev_c) < 5) or raw_ev_c == "<5"
    ev_suppressed = bool(
        force_events_suppressed
        or t_small
        or c_small
        or out.get("events_small_cell_suppressed")
        or any(_is_suppressed_token(out.get(k)) for k in ("events_treated", "events_control", "events", "events_total"))
        or (_is_finite_num(out.get("events")) and float(out["events"]) < 5)
        or (_is_finite_num(out.get("events_total")) and float(out["events_total"]) < 5)
    )
    if ev_suppressed:
        if "events_treated" in out:
            out["events_treated"] = "<5" if t_small else "suppressed_complementary"
        if "events_control" in out:
            out["events_control"] = "<5" if c_small else "suppressed_complementary"
        if "events" in out:
            out["events"] = "<5" if out.get("events") == "<5" else "suppressed_complementary"
        if "events_total" in out:
            out["events_total"] = "<5" if out.get("events_total") == "<5" else "suppressed_complementary"

    out["risk_set_small_cell_suppressed"] = risk_suppressed
    out["events_small_cell_suppressed"] = ev_suppressed
    out["small_cell_suppressed"] = bool(risk_suppressed or ev_suppressed or base_suppressed)
    return out, ev_suppressed, bool(out["small_cell_suppressed"])


def sanitize_nco_report_small_cells(report: dict | None) -> dict | None:
    """Unified, idempotent small-cell and invertible-metric sanitizer for full NCO benchmark reports.

    Covers newly generated reports as well as historical persisted ``benchmark_result.json``
    replayed across REST, MCP, NCT-mismatch fallbacks, and executive dossier rendering.
    """
    if not isinstance(report, dict):
        return report
    out = copy.deepcopy(report)

    nco_main = out.get("negative_control") if isinstance(out.get("negative_control"), dict) else None
    nco_full = out.get("negative_control_full_period") if isinstance(out.get("negative_control_full_period"), dict) else None
    raw_windows = out.get("negative_control_windows") if isinstance(out.get("negative_control_windows"), list) else None

    full_already_suppressed = _nco_events_suppressed(nco_main) or _nco_events_suppressed(nco_full)

    def _pick_num_arm(key: str) -> int | None:
        for cand in (nco_full, nco_main):
            if isinstance(cand, dict) and _is_finite_num(cand.get(key)):
                return int(round(float(cand[key])))
        return None

    full_ev_t = _pick_num_arm("events_treated")
    full_ev_c = _pick_num_arm("events_control")

    cross_window_event_suppress = bool(
        full_already_suppressed
        or (full_ev_t is not None and full_ev_t < 5)
        or (full_ev_c is not None and full_ev_c < 5)
    )

    if raw_windows is not None and not cross_window_event_suppress:
        win_nums_t: list[int] = []
        win_nums_c: list[int] = []
        all_t_num = True
        all_c_num = True
        any_small_t = False
        any_small_c = False
        for entry in raw_windows:
            if not isinstance(entry, dict):
                continue
            diag = entry.get("diagnostic") if isinstance(entry.get("diagnostic"), dict) else {}
            rset = entry.get("risk_set") if isinstance(entry.get("risk_set"), dict) else {}
            vt = diag.get("events_treated") if "events_treated" in diag else rset.get("events_treated")
            vc = diag.get("events_control") if "events_control" in diag else rset.get("events_control")
            if _is_finite_num(vt):
                ival = int(round(float(vt)))
                win_nums_t.append(ival)
                if ival < 5:
                    any_small_t = True
            else:
                all_t_num = False
                if vt == "<5":
                    any_small_t = True
            if _is_finite_num(vc):
                ival = int(round(float(vc)))
                win_nums_c.append(ival)
                if ival < 5:
                    any_small_c = True
            else:
                all_c_num = False
                if vc == "<5":
                    any_small_c = True

        if full_ev_t is not None and raw_windows:
            if all_t_num and len(win_nums_t) == len(raw_windows):
                res_t = full_ev_t - sum(win_nums_t)
                if (0 < res_t < 5) or (any_small_t and res_t < 5):
                    cross_window_event_suppress = True
            elif any_small_t and (full_ev_t - sum(win_nums_t)) < 9:
                cross_window_event_suppress = True
        if full_ev_c is not None and raw_windows:
            if all_c_num and len(win_nums_c) == len(raw_windows):
                res_c = full_ev_c - sum(win_nums_c)
                if (0 < res_c < 5) or (any_small_c and res_c < 5):
                    cross_window_event_suppress = True
            elif any_small_c and (full_ev_c - sum(win_nums_c)) < 9:
                cross_window_event_suppress = True

    if nco_main is not None:
        out["negative_control"] = sanitize_nco_small_cells(
            nco_main,
            force_complementary=cross_window_event_suppress,
        )
    if nco_full is not None:
        out["negative_control_full_period"] = sanitize_nco_small_cells(
            nco_full,
            force_complementary=cross_window_event_suppress,
        )

    sanitized_windows_by_key: dict[tuple[object, object, object], dict] = {}
    sanitized_windows_by_label: dict[object, dict] = {}
    if raw_windows is not None:
        cleaned_windows = []
        for entry in raw_windows:
            if not isinstance(entry, dict):
                cleaned_windows.append(entry)
                continue
            item = copy.deepcopy(entry)
            diag = item.get("diagnostic") if isinstance(item.get("diagnostic"), dict) else None
            rset = item.get("risk_set") if isinstance(item.get("risk_set"), dict) else None
            diag_ev_t = diag.get("events_treated") if diag is not None else None
            diag_ev_c = diag.get("events_control") if diag is not None else None
            diag_t_small = (_is_finite_num(diag_ev_t) and float(diag_ev_t) < 5) or diag_ev_t == "<5"
            diag_c_small = (_is_finite_num(diag_ev_c) and float(diag_ev_c) < 5) or diag_ev_c == "<5"
            diag_ev_suppressed = _nco_events_suppressed(diag)

            win_ev_suppressed = bool(cross_window_event_suppress or diag_ev_suppressed or diag_t_small or diag_c_small)
            win_small_cell_suppressed = win_ev_suppressed

            if rset is not None:
                clean_rset, rset_ev_suppressed, rset_small_cell = _sanitize_window_risk_set_dict(
                    rset,
                    force_events_suppressed=win_ev_suppressed,
                    diag_t_small=diag_t_small,
                    diag_c_small=diag_c_small,
                )
                item["risk_set"] = clean_rset
                win_ev_suppressed = bool(win_ev_suppressed or rset_ev_suppressed)
                win_small_cell_suppressed = bool(win_small_cell_suppressed or rset_small_cell)
                rset = clean_rset

            if diag is not None:
                clean_diag = sanitize_nco_small_cells(diag, force_complementary=win_ev_suppressed)
                if rset is not None:
                    for rk in ("n_at_risk", "n_at_risk_treated", "n_at_risk_control"):
                        if rk in clean_diag and rk in rset:
                            clean_diag[rk] = rset[rk]
                    for ek in ("events", "events_total", "events_treated", "events_control"):
                        if ek in clean_diag and ek in rset and win_ev_suppressed:
                            clean_diag[ek] = rset[ek]
                else:
                    raw_dt = clean_diag.get("n_at_risk_treated")
                    raw_dc = clean_diag.get("n_at_risk_control")
                    if _is_finite_num(raw_dt) and _is_finite_num(raw_dc):
                        pt, pc, ptot, r_sup = _coarsen_risk_pair(int(round(float(raw_dt))), int(round(float(raw_dc))))
                        clean_diag["n_at_risk_treated"] = pt
                        clean_diag["n_at_risk_control"] = pc
                        if "n_at_risk" in clean_diag:
                            clean_diag["n_at_risk"] = ptot
                        if r_sup:
                            win_small_cell_suppressed = True
                    else:
                        for rk in ("n_at_risk", "n_at_risk_treated", "n_at_risk_control"):
                            if rk in clean_diag and _is_finite_num(clean_diag[rk]):
                                val = int(round(float(clean_diag[rk])))
                                clean_diag[rk] = _coarsen_band_5(val)
                                if val < 5:
                                    win_small_cell_suppressed = True
                if win_ev_suppressed:
                    clean_diag["events_small_cell_suppressed"] = True
                    clean_diag["risk_metrics_suppressed"] = True
                if win_small_cell_suppressed:
                    clean_diag["small_cell_suppressed"] = True
                item["diagnostic"] = clean_diag

            win_meta = item.get("window") if isinstance(item.get("window"), dict) else {}
            wkey = (win_meta.get("label"), win_meta.get("start_day"), win_meta.get("end_day"))
            sanitized_windows_by_key[wkey] = item
            if win_meta.get("label") is not None:
                sanitized_windows_by_label[win_meta.get("label")] = item
            cleaned_windows.append(item)
        out["negative_control_windows"] = cleaned_windows

    raw_alerts = out.get("negative_control_window_alerts")
    if isinstance(raw_alerts, list):
        cleaned_alerts = []
        for alert in raw_alerts:
            if not isinstance(alert, dict):
                cleaned_alerts.append(alert)
                continue
            item = copy.deepcopy(alert)
            akey = (item.get("label"), item.get("start_day"), item.get("end_day"))
            matched = sanitized_windows_by_key.get(akey) or sanitized_windows_by_label.get(item.get("label"))
            suppress_alert = bool(
                cross_window_event_suppress
                or item.get("risk_metrics_suppressed")
                or item.get("events_small_cell_suppressed")
                or _is_suppressed_token(item.get("events"))
                or _is_suppressed_token(item.get("events_treated"))
                or _is_suppressed_token(item.get("events_control"))
                or (_is_finite_num(item.get("events")) and float(item["events"]) < 5)
                or (_is_finite_num(item.get("events_treated")) and float(item["events_treated"]) < 5)
                or (_is_finite_num(item.get("events_control")) and float(item["events_control"]) < 5)
            )
            if isinstance(matched, dict):
                mdiag = matched.get("diagnostic") if isinstance(matched.get("diagnostic"), dict) else {}
                mrset = matched.get("risk_set") if isinstance(matched.get("risk_set"), dict) else {}
                if mdiag.get("risk_metrics_suppressed") or mrset.get("events_small_cell_suppressed"):
                    suppress_alert = True
                if "n_at_risk" in mrset:
                    item["n_at_risk"] = mrset["n_at_risk"]
                if "events" in mrset:
                    item["events"] = mrset["events"]
                if "sparse_risk_set_denominator" in mrset:
                    item["sparse_risk_set_denominator"] = mrset["sparse_risk_set_denominator"]
            else:
                if "n_at_risk" in item and _is_finite_num(item["n_at_risk"]):
                    item["n_at_risk"] = _coarsen_band_5(int(round(float(item["n_at_risk"]))))
                if "events" in item and _is_finite_num(item["events"]) and float(item["events"]) < 5:
                    item["events"] = "<5"
                    suppress_alert = True
            if suppress_alert:
                for metric_key in _INVERTIBLE_NCO_METRIC_KEYS:
                    if metric_key in item:
                        item[metric_key] = None
                if "events" in item and item["events"] != "<5":
                    item["events"] = "suppressed_complementary"
                item["risk_metrics_suppressed"] = True
            cleaned_alerts.append(item)
        out["negative_control_window_alerts"] = cleaned_alerts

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
        diagnostic["events_small_cell_suppressed"] = events_suppressed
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
