"""Read-only single-subject CCW clone trajectories for EmulatRx-E2.

The file is built by calling ``clone_and_censor()`` (and, only after a passed
diagnostic gate, ``_fit_arm_specific_ipcw_and_aj()``) on the cohort and protocol
already written by the synthetic pipeline. No estimand formula in
``emulatrx_tte/ccw.py`` is modified. The payload never carries an individual
treatment effect, a survival prediction, or a treatment recommendation.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from emulatrx_tte import SOURCE_MODE_SYNTHETIC_ONLY, ContractError
from emulatrx_tte._common import json_bytes, sha256_file
from emulatrx_tte.ccw import (
    _fit_arm_specific_ipcw_and_aj,
    clone_and_censor,
    validate_ccw_cohort_df,
)

TRAJECTORY_FILENAME = "ccw_subject_trajectories.json"
SCHEMA_VERSION = "tte-ccw-subject-trajectory-v1"
SYN_SUBJECT_ID_RE = re.compile(r"^SYN-[0-9]{6,}\Z")
SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
NON_COUNTERFACTUAL_NOTICE = (
    "synthetic_only 纯合成教学演示：单主体克隆时间轴仅用于解释 CCW 的对称克隆与人工删失计算机制，"
    "绝不输出个体反事实效果（ITE）、个体生存预测或临床治疗建议"
)
PROHIBITED_INTERPRETATIONS = (
    "NOT_INDIVIDUAL_TREATMENT_EFFECT_ITE",
    "NOT_SINGLE_PATIENT_COUNTERFACTUAL_PREDICTION",
    "NOT_REAL_PATIENT_RECORD",
    "NOT_CLINICAL_TREATMENT_ADVICE",
)
WEIGHT_MEANING = "仅反映计算权重，非个体疗效"
FATE_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "early_event_within_grace",
        "shared_early_event_uninitiated",
        "宽限期内未给药即发生事件（双克隆共享早期事件）",
    ),
    (
        "initiated_within_grace",
        "grace_window_initiator",
        "宽限期内启动给药（策略 0 当期人工删失，策略 1 持续随访）",
    ),
    (
        "uninitiated_censored_arm1",
        "never_initiated_post_grace_survivor",
        "跨越 t=g 仍未启动（策略 1 在 t=g 人工删失，策略 0 持续随访）",
    ),
    (
        "admin_censored",
        "administrative_right_censor",
        "行政右删失（未偏离目标策略的随访在行政截尾处结束）",
    ),
)
_FATE_LABELS = {fate: label for fate, _archetype, label in FATE_SPECS}
_CLONE_KEYS = ("never_initiate", "initiate_within_grace")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    if path.is_symlink():
        raise ContractError("PATH_TRAVERSAL_BLOCKED", "拒绝写入符号链接轨迹文件。")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def classify_subject_fate(arm0: pd.Series, arm1: pd.Series, grace_days: float) -> str:
    """Assign one teaching fate from the two clone rows of a single subject."""
    initiation = _optional_float(arm0["initiation_day"])
    duration = float(arm0["duration_day"])
    event_code = int(arm0["event_code"])
    initiated = initiation is not None
    if duration <= grace_days + 1e-9 and not initiated and event_code != 0:
        return "early_event_within_grace"
    if initiated and initiation <= grace_days + 1e-9:
        return "initiated_within_grace"
    if int(arm1["artificial_censored"]) == 1 and (not initiated or initiation > grace_days):
        return "uninitiated_censored_arm1"
    if (
        event_code == 0
        and int(arm0["artificial_censored"]) == 0
        and int(arm1["artificial_censored"]) == 0
    ):
        return "admin_censored"
    if event_code == 0:
        return "admin_censored"
    return "other"


def _censor_reason(clone_arm: int, censor_period: int | None) -> tuple[str, str] | None:
    if censor_period is None:
        return None
    if clone_arm == 0:
        return (
            f"initiated_in_period_{censor_period}",
            f"策略 0（永不启动）：在第 {censor_period} 期给药时被人工删失",
        )
    return (
        "uninitiated_at_grace_boundary",
        "策略 1（宽限期内启动）：于 t=g 因仍未启动给药被人工删失",
    )


def _period_trace(
    *,
    clone_arm: int,
    delta: float,
    last_period: int,
    censor_period: int | None,
    weights: np.ndarray | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for period_idx in range(1, last_period + 1):
        item: dict[str, Any] = {
            "period_idx": period_idx,
            "start_day": round((period_idx - 1) * delta, 6),
            "end_day": round(period_idx * delta, 6),
            "at_risk": True,
        }
        if weights is not None:
            item["stabilized_ipcw"] = round(float(weights[period_idx - 1]), 8)
            item["weight_meaning"] = WEIGHT_MEANING
        rows.append(item)
    if censor_period is not None:
        reason = _censor_reason(clone_arm, censor_period)
        censored: dict[str, Any] = {
            "period_idx": censor_period,
            "start_day": round((censor_period - 1) * delta, 6),
            "end_day": round(censor_period * delta, 6),
            "at_risk": False,
        }
        if reason is not None:
            censored["censored_reason"] = reason[0]
            censored["censored_reason_zh"] = reason[1]
        rows.append(censored)
    return rows


def _clone_payload(
    row: pd.Series,
    *,
    delta: float,
    weights: np.ndarray | None,
) -> dict[str, Any]:
    censor_period = _optional_int(row["censor_period"])
    last_period = int(row["last_uncensored_period"])
    payload: dict[str, Any] = {
        "clone_arm": int(row["clone_arm"]),
        "clone_strategy": str(row["clone_strategy"]),
        "T_clone": float(row["T_clone"]),
        "event_clone": int(row["event_clone"]),
        "artificial_censored": int(row["artificial_censored"]),
        "censor_period": censor_period,
        "last_uncensored_period": last_period,
        "period_trace": _period_trace(
            clone_arm=int(row["clone_arm"]),
            delta=delta,
            last_period=last_period,
            censor_period=censor_period,
            weights=weights,
        ),
    }
    reason = _censor_reason(int(row["clone_arm"]), censor_period)
    if reason is not None:
        payload["censored_reason"] = reason[0]
        payload["censored_reason_zh"] = reason[1]
    return payload


def _weights_by_subject(run_dir: Path, protocol: dict[str, Any]) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    cohort_path = run_dir / "cohort.csv"
    validated = validate_ccw_cohort_df(cohort_path, protocol)
    grace = protocol["grace_period_spec"]
    delta = float(grace["period_length_days"])
    grace_days = float(grace["grace_period_days"])
    max_followup = float(grace["max_followup_days"])
    fit = _fit_arm_specific_ipcw_and_aj(
        T_eff=validated["T_eff"],
        E_eff=validated["E_eff"],
        has_init=validated["has_init"],
        init_day_eff=validated["init_day_eff"],
        k_init=validated["k_init"],
        k_exit=validated["k_exit"],
        X_base=validated["X_base"],
        X_tv=validated["X_tv"],
        delta=delta,
        grace_days=grace_days,
        m_g=int(round(grace_days / delta)),
        k_total=int(round(max_followup / delta)),
        truncate_quantiles=protocol["ipcw_spec"]["truncate_quantiles"],
        include_admin_ipcw=bool(protocol["ipcw_spec"]["include_admin_ipcw"]),
    )
    mapping: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index, subject_id in enumerate(validated["subject_ids"]):
        mapping[subject_id] = (fit["W0"][index], fit["W1"][index])
    return mapping


def _conservation(clones: pd.DataFrame, attrition: dict[str, Any]) -> dict[str, int]:
    grace_steps = int(attrition["grace_period_steps"])
    arm0 = clones.loc[clones["clone_arm"] == 0]
    arm1 = clones.loc[clones["clone_arm"] == 1]
    censored_at_grace_end = int((arm1["artificial_censored"] == 1).sum())
    censored_within_grace = 0
    for value in arm0["censor_period"].tolist():
        period = _optional_int(value)
        if period is not None and period <= grace_steps:
            censored_within_grace += 1
    expected_grace_end = int(
        attrition["strategy_1_initiate_within_grace"]["artificially_censored_at_grace_end"]
    )
    expected_within = int(attrition["strategy_0_never_initiate"]["artificially_censored_within_grace"])
    if censored_at_grace_end != expected_grace_end or censored_within_grace != expected_within:
        raise ContractError(
            "CCW_TRAJECTORY_DRIFT",
            "单主体克隆删失计数与 ccw_attrition.json 不一致，已拒绝落盘。",
        )
    return {
        "artificially_censored_at_grace_end": censored_at_grace_end,
        "artificially_censored_within_grace": censored_within_grace,
    }


def persist_ccw_subject_trajectories(run_dir: Path, *, gate_passed: bool) -> dict[str, Any]:
    """Write ``ccw_subject_trajectories.json`` and bind its digest into the run manifest."""
    cohort_path = run_dir / "cohort.csv"
    protocol_path = run_dir / "normalized_protocol.json"
    manifest_path = run_dir / "run_manifest.json"
    status_path = run_dir / "status.json"
    for path in (cohort_path, protocol_path, manifest_path, status_path):
        if path.is_symlink() or not path.is_file():
            raise ContractError("CCW_TRAJECTORY_SOURCE_MISSING", f"缺少合成 CCW 来源文件：{path.name}")

    import json

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if protocol.get("source_mode") != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError("SYNTHETIC_ONLY_VIOLATION", "轨迹导出只接受 synthetic_only 协议。")
    if status.get("kind") != "grace_period_ccw" or status.get("project_mode") != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError("SYNTHETIC_ONLY_VIOLATION", "轨迹导出只接受合成宽限期 CCW 运行。")

    clones, attrition = clone_and_censor(cohort_path, protocol_path)
    conservation = _conservation(clones, attrition)
    grace_days = float(protocol["grace_period_spec"]["grace_period_days"])
    delta = float(protocol["grace_period_spec"]["period_length_days"])
    weights = _weights_by_subject(run_dir, protocol) if gate_passed else None

    grouped: dict[str, dict[int, pd.Series]] = {}
    for _index, row in clones.iterrows():
        grouped.setdefault(str(row["subject_id"]), {})[int(row["clone_arm"])] = row

    subjects: dict[str, Any] = {}
    fate_members: dict[str, list[str]] = {fate: [] for fate, _archetype, _label in FATE_SPECS}
    for subject_id in sorted(grouped):
        pair = grouped[subject_id]
        if 0 not in pair or 1 not in pair:
            raise ContractError("CCW_TRAJECTORY_DRIFT", f"{subject_id} 缺少对称双克隆行。")
        if not SYN_SUBJECT_ID_RE.fullmatch(subject_id):
            raise ContractError("SYNTHETIC_ONLY_VIOLATION", f"{subject_id} 不是 SYN-* 合成主键。")
        fate = classify_subject_fate(pair[0], pair[1], grace_days)
        if fate in fate_members:
            fate_members[fate].append(subject_id)
        arm_weights = weights.get(subject_id) if weights is not None else None
        observed_initiation = _optional_float(pair[0]["initiation_day"])
        subjects[subject_id] = {
            "subject_id": subject_id,
            "fate": fate,
            "observed": {
                "initiation_day": observed_initiation,
                "duration_day": float(pair[0]["duration_day"]),
                "event_code": int(pair[0]["event_code"]),
            },
            "clones": {
                "never_initiate": _clone_payload(
                    pair[0],
                    delta=delta,
                    weights=None if arm_weights is None else arm_weights[0],
                ),
                "initiate_within_grace": _clone_payload(
                    pair[1],
                    delta=delta,
                    weights=None if arm_weights is None else arm_weights[1],
                ),
            },
        }

    archetypes = []
    for fate, archetype_id, label in FATE_SPECS:
        members = fate_members[fate]
        if not members:
            continue
        archetypes.append(
            {
                "fate": fate,
                "archetype_id": archetype_id,
                "label_zh": label,
                "subject_id": members[0],
                "count": len(members),
            }
        )

    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
        "synthetic_only": True,
        "measurement_scope": "mechanical_clone_censor_weight_illustration_only",
        "non_counterfactual_notice": NON_COUNTERFACTUAL_NOTICE,
        "prohibited_interpretations": list(PROHIBITED_INTERPRETATIONS),
        "effect_estimates_omitted": True,
        "gate_status": "passed" if gate_passed else "blocked",
        "gate_passed": bool(gate_passed),
        "weights_included": weights is not None,
        "run_id": str(status["run_id"]),
        "seed": manifest.get("seed"),
        "protocol_sha256": manifest.get("protocol_sha256"),
        "normalized_protocol_sha256": manifest.get("normalized_protocol_sha256"),
        "grace_period_days": grace_days,
        "period_length_days": delta,
        "max_followup_days": float(protocol["grace_period_spec"]["max_followup_days"]),
        "archetypes": archetypes,
        "fate_counts": {fate: len(members) for fate, members in fate_members.items()},
        "attrition_conservation": conservation,
        "subjects": subjects,
    }
    destination = run_dir / TRAJECTORY_FILENAME
    _atomic_write_bytes(destination, json_bytes(document))

    output_paths = list(manifest.get("output_paths") or [])
    if TRAJECTORY_FILENAME not in output_paths:
        output_paths.append(TRAJECTORY_FILENAME)
    output_paths = sorted(output_paths)
    output_sha = dict(manifest.get("output_sha256") or {})
    output_sha[TRAJECTORY_FILENAME] = sha256_file(destination)
    manifest["output_paths"] = output_paths
    manifest["output_sha256"] = output_sha
    _atomic_write_bytes(manifest_path, json_bytes(manifest))
    return document


def load_trajectory_document(run_dir: Path) -> dict[str, Any]:
    import json

    path = run_dir / TRAJECTORY_FILENAME
    manifest_path = run_dir / "run_manifest.json"
    if path.is_symlink() or not path.is_file() or manifest_path.is_symlink() or not manifest_path.is_file():
        raise ContractError("SUBJECT_TRAJECTORY_NOT_FOUND", "该运行没有可核验的单主体克隆轨迹。")
    document = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("synthetic_only") is not True:
        raise ContractError("SYNTHETIC_ONLY_VIOLATION", "轨迹文件不是 synthetic_only 合成教学产物。")
    if document.get("source_mode") != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError("SYNTHETIC_ONLY_VIOLATION", "轨迹来源不是 synthetic_only。")
    recorded = str((manifest.get("output_sha256") or {}).get(TRAJECTORY_FILENAME) or "")
    actual = sha256_file(path)
    if recorded != actual or document.get("protocol_sha256") != manifest.get("protocol_sha256"):
        raise ContractError(
            "PROTOCOL_SHA256_MISMATCH",
            "run_id 与 protocol_sha256 或轨迹哈希来源不一致。",
        )
    return document


def assert_requested_provenance(document: dict[str, Any], presented: str | None) -> None:
    if presented is None:
        return
    expected = str(document.get("protocol_sha256") or "")
    if not SHA256_RE.fullmatch(presented) or not secrets_equal(presented, expected):
        raise ContractError("PROTOCOL_SHA256_MISMATCH", "protocol_sha256 与本次运行来源不一致。")


def secrets_equal(presented: str, expected: str) -> bool:
    import secrets

    if len(presented) != len(expected):
        return False
    return secrets.compare_digest(presented, expected)


def _envelope(document: dict[str, Any]) -> dict[str, Any]:
    gate_status = "passed" if document.get("gate_status") == "passed" and document.get("gate_passed") else "blocked"
    return {
        "schema_version": SCHEMA_VERSION,
        "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
        "synthetic_only": True,
        "measurement_scope": "mechanical_clone_censor_weight_illustration_only",
        "non_counterfactual_notice": NON_COUNTERFACTUAL_NOTICE,
        "prohibited_interpretations": list(PROHIBITED_INTERPRETATIONS),
        "effect_estimates_omitted": True,
        "gate_status": gate_status,
        "gate_passed": gate_status == "passed",
        "weights_included": bool(document.get("weights_included")) and gate_status == "passed",
        "run_id": document.get("run_id"),
        "seed": document.get("seed"),
        "protocol_sha256": document.get("protocol_sha256"),
        "grace_period_days": document.get("grace_period_days"),
        "period_length_days": document.get("period_length_days"),
        "max_followup_days": document.get("max_followup_days"),
    }


def _public_clone(clone: dict[str, Any], *, include_weights: bool) -> dict[str, Any]:
    trace: list[dict[str, Any]] = []
    for item in clone.get("period_trace") or []:
        public = {
            "period_idx": item.get("period_idx"),
            "start_day": item.get("start_day"),
            "end_day": item.get("end_day"),
            "at_risk": bool(item.get("at_risk")),
        }
        if item.get("censored_reason"):
            public["censored_reason"] = item.get("censored_reason")
            public["censored_reason_zh"] = item.get("censored_reason_zh")
        if include_weights and item.get("at_risk") and "stabilized_ipcw" in item:
            public["stabilized_ipcw"] = item.get("stabilized_ipcw")
            public["weight_meaning"] = WEIGHT_MEANING
        trace.append(public)
    payload = {
        "clone_arm": clone.get("clone_arm"),
        "clone_strategy": clone.get("clone_strategy"),
        "T_clone": clone.get("T_clone"),
        "event_clone": clone.get("event_clone"),
        "artificial_censored": clone.get("artificial_censored"),
        "censor_period": clone.get("censor_period"),
        "last_uncensored_period": clone.get("last_uncensored_period"),
        "period_trace": trace,
    }
    if clone.get("censored_reason"):
        payload["censored_reason"] = clone.get("censored_reason")
        payload["censored_reason_zh"] = clone.get("censored_reason_zh")
    return payload


def subject_index_payload(document: dict[str, Any]) -> dict[str, Any]:
    payload = _envelope(document)
    payload["archetypes"] = [
        {
            "fate": item.get("fate"),
            "archetype_id": item.get("archetype_id"),
            "label_zh": item.get("label_zh"),
            "subject_id": item.get("subject_id"),
            "count": item.get("count"),
        }
        for item in document.get("archetypes") or []
        if SYN_SUBJECT_ID_RE.fullmatch(str(item.get("subject_id") or ""))
    ]
    payload["fate_counts"] = dict(document.get("fate_counts") or {})
    payload["attrition_conservation"] = dict(document.get("attrition_conservation") or {})
    payload["subjects"] = [
        {"subject_id": subject_id, "fate": record.get("fate"), "label_zh": _FATE_LABELS.get(str(record.get("fate")), "")}
        for subject_id, record in sorted((document.get("subjects") or {}).items())
        if SYN_SUBJECT_ID_RE.fullmatch(subject_id)
    ]
    return payload


def subject_detail_payload(document: dict[str, Any], subject_id: str) -> dict[str, Any]:
    if not SYN_SUBJECT_ID_RE.fullmatch(subject_id):
        raise ContractError(
            "SYNTHETIC_ONLY_VIOLATION",
            "单主体时间轴只接受 SYN-* 合成主键，拒绝真实或非合成标识。",
        )
    record = (document.get("subjects") or {}).get(subject_id)
    if not isinstance(record, dict):
        raise ContractError("SUBJECT_TRAJECTORY_NOT_FOUND", f"运行中不存在合成主体 {subject_id}。")
    include_weights = bool(document.get("weights_included")) and document.get("gate_status") == "passed"
    clones = record.get("clones") or {}
    payload = _envelope(document)
    payload["subject"] = {
        "subject_id": subject_id,
        "fate": record.get("fate"),
        "label_zh": _FATE_LABELS.get(str(record.get("fate")), ""),
        "observed": {
            "initiation_day": (record.get("observed") or {}).get("initiation_day"),
            "duration_day": (record.get("observed") or {}).get("duration_day"),
            "event_code": (record.get("observed") or {}).get("event_code"),
        },
        "clones": {key: _public_clone(clones[key], include_weights=include_weights) for key in _CLONE_KEYS if key in clones},
    }
    return payload


def reject_non_synthetic_request(*, query: dict[str, str], subject_id: str | None) -> None:
    """Fail closed before any cohort lookup when the request leaves synthetic_only."""
    for key in ("source_mode", "project_mode"):
        if key in query and query[key] != SOURCE_MODE_SYNTHETIC_ONLY:
            raise ContractError("SYNTHETIC_ONLY_VIOLATION", "单主体克隆时间轴拒绝 user_cohort 或非合成来源。")
    for key in ("session_id", "cohort", "cohort_rows", "user_cohort"):
        if key in query:
            raise ContractError("SYNTHETIC_ONLY_VIOLATION", "单主体克隆时间轴拒绝真实队列会话参数。")
    if subject_id is not None and not SYN_SUBJECT_ID_RE.fullmatch(subject_id):
        raise ContractError(
            "SYNTHETIC_ONLY_VIOLATION",
            "单主体时间轴只接受 SYN-* 合成主键，拒绝真实或非合成标识。",
        )
    presented = query.get("protocol_sha256")
    if presented is not None and not SHA256_RE.fullmatch(presented):
        raise ContractError("PROTOCOL_SHA256_MISMATCH", "protocol_sha256 格式非法或与运行来源不一致。")
