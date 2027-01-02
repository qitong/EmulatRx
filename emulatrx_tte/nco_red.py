"""Pure, outcome-value-free predicate for run-bound NCO red-alert receipts."""

from __future__ import annotations


def has_red_nco_alert(report: object) -> bool:
    if not isinstance(report, dict):
        return False
    for key in ("negative_control", "negative_control_full_period"):
        item = report.get(key)
        if isinstance(item, dict) and item.get("residual_confounding_alert"):
            return True
    if report.get("window_level_residual_confounding_alert") or report.get("negative_control_any_alert"):
        return True
    if report.get("overall_validity_flag") == "high_residual_bias_risk":
        return True
    alerts = report.get("negative_control_window_alerts")
    if isinstance(alerts, list) and any(isinstance(item, dict) for item in alerts):
        return True
    windows = report.get("negative_control_windows")
    return isinstance(windows, list) and any(
        isinstance(item, dict) and isinstance(item.get("diagnostic"), dict)
        and item["diagnostic"].get("residual_confounding_alert") for item in windows
    )
