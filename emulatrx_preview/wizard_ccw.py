"""Synthetic-only 5-step wizard bridge for bilateral grace-period CCW (EmulatRx-E1).

Strict scope & safety invariants:
1. Reuses ``emulatrx_tte.ccw.run_ccw_synthetic_pipeline`` without modifying any mathematical
   formulas or estimand definitions in ``emulatrx_tte/ccw.py``.
2. Enforces ``source_mode == "synthetic_only"`` and ``SYN-*`` identifiers only; immediately
   rejects ``user_cohort`` sessions, uploaded rows, or non-``SYN-*`` IDs with
   ``SYNTHETIC_ONLY_VIOLATION``.
3. Enforces ``0 < grace_period_days < max_followup_days``, ``period_length_days > 0``, and
   exact integer divisibility of all timeline milestones with ``INVALID_TIMELINE_WINDOW``.
4. Enforces diagnostic gate fail-closed semantics (exit code 3): when any gate fails,
   ``ccw_estimates``, ``clinical_comparison_ladder``, ``what_tte_controlled_beyond_psm``,
   and ``curves`` are strictly ``None`` and zero effect point estimates are emitted.
5. Controlled by independent rollback switch ``EMULATRX_ENABLE_WIZARD_CCW`` (default enabled;
   ``0``/``false``/``off``/``no`` disables entry and blocks the API fail-closed).
"""

from __future__ import annotations

import csv
import html
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from emulatrx_tte import (
    CCW_PROTOCOL_VERSION,
    PROHIBITED_CLAIMS,
    SOURCE_MODE_SYNTHETIC_ONLY,
    ContractError,
    run_ccw_synthetic_pipeline,
)

from .ccw_subject_trajectories import (
    NON_COUNTERFACTUAL_NOTICE,
    persist_ccw_subject_trajectories,
)

WIZARD_CCW_ENV_FLAG = "EMULATRX_ENABLE_WIZARD_CCW"
_DISABLED_VALUES = frozenset({"0", "false", "off", "no"})
_SYN_SUBJECT_RE = re.compile(r"^SYN-[A-Za-z0-9_-]{1,64}$")

DEFAULT_WIZARD_CCW_CASES = 1800
MIN_WIZARD_CCW_CASES = 300
MAX_WIZARD_CCW_CASES = 3000

DEFAULT_WIZARD_CCW_BOOTSTRAP = 40
MIN_WIZARD_CCW_BOOTSTRAP = 10
MAX_WIZARD_CCW_BOOTSTRAP = 200

DEFAULT_WIZARD_CCW_SEED = 20261130
MAX_WIZARD_CCW_SEED = 2_147_483_647

MAX_WIZARD_CCW_FOLLOWUP_DAYS = 720
MAX_WIZARD_CCW_PERIOD_LENGTH_DAYS = 90
MAX_WIZARD_CCW_TOTAL_PERIODS = 72

SCENARIO_SPECS: dict[str, dict[str, Any]] = {
    "null_effect": {
        "scenario_id": "null_effect",
        "label_zh": "零因果效应基准（真值 HR = 1.00）：检验朴素分组与 1:1 PSM 的不朽时间假阳性",
        "dgp_params": {
            "true_log_hr_event1": 0.0,
            "true_log_hr_event2": 0.0,
        },
        "default_title": "合成宽限期 CCW 空效应去偏实验（真值 HR=1.00，检验不朽时间假阳性消除）",
    },
    "protective_effect": {
        "scenario_id": "protective_effect",
        "label_zh": "真实保护效应基准（真值 log-HR = -0.45 / HR ≈ 0.64）：验证双侧 CCW 无偏恢复",
        "dgp_params": {
            "true_log_hr_event1": -0.45,
            "true_log_hr_event2": 0.0,
        },
        "default_title": "合成宽限期 CCW 保护效应恢复实验（真值 HR≈0.64，双侧克隆–删失–加权验证）",
    },
}

BASE_SYNTHETIC_CCW_COVARIATES: list[dict[str, Any]] = [
    {
        "name": "x_age_std",
        "type": "continuous",
        "assessed_day_offset": 0,
        "description": "Synthetic baseline standardized age index measured at t0=0",
    },
    {
        "name": "x_biomarker_std",
        "type": "continuous",
        "assessed_day_offset": 0,
        "description": "Synthetic baseline standardized severity biomarker measured at t0=0",
    },
    {
        "name": "x_comorbidity_bin",
        "type": "binary",
        "assessed_day_offset": 0,
        "description": "Synthetic baseline binary comorbidity indicator measured at t0=0",
    },
    {
        "name": "x_high_risk_bin",
        "type": "binary",
        "assessed_day_offset": 0,
        "description": "Synthetic baseline binary high-risk stratum indicator measured at t0=0",
    },
]

DEFAULT_DIAGNOSTIC_GATES: dict[str, int | float] = {
    "min_ess_ratio": 0.35,
    "max_post_grace_smd": 0.15,
    "max_stabilized_weight": 15.0,
    "max_pre_truncation_weight": 25.0,
    "min_truncation_quantile_span": 0.8,
    "max_truncated_weight_fraction": 0.15,
    "min_uncensored_subjects_per_clone": 30,
}

_FORBIDDEN_REAL_DATA_KEYS = (
    "session_id",
    "cohort",
    "cohort_rows",
    "cohort_csv",
    "user_cohort",
    "individual_records",
    "upload_ticket",
    "mapping",
    "file",
)
_ALLOWED_INPUT_KEYS = frozenset({
    "source_mode", "project_mode", "id_prefix", "subject_id", "subject_ids",
    "period_length_days", "grace_period_days", "max_followup_days",
    "evaluation_horizons_days", "scenario", "cases", "n_cases",
    "bootstrap_iterations", "seed", "diagnostic_gates", "study_title",
    "simulation_or_data_label",
})


def is_wizard_ccw_enabled() -> bool:
    """Return True unless ``EMULATRX_ENABLE_WIZARD_CCW`` explicitly disables the feature."""
    raw = os.environ.get(WIZARD_CCW_ENV_FLAG, "1")
    return raw.strip().lower() not in _DISABLED_VALUES


def wizard_ccw_disabled_payload() -> dict[str, Any]:
    """Fail-closed error payload returned when ``EMULATRX_ENABLE_WIZARD_CCW=0``."""
    return {
        "error": (
            "WIZARD_CCW_FEATURE_DISABLED: 五步向导合成宽限期 CCW 实验台当前已通过 "
            f"{WIZARD_CCW_ENV_FLAG}=0 关闭。"
        ),
        "code": "WIZARD_CCW_FEATURE_DISABLED",
        "error_code": "WIZARD_CCW_FEATURE_DISABLED",
        "wizard_ccw_enabled": False,
        "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
    }


def _clean_text(value: Any, *, default: str, max_len: int = 200) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ContractError("INVALID_TYPE", "文本字段必须为字符串。")
    cleaned = "".join(ch for ch in value.strip() if ch >= " " or ch in ("\t",))
    if not cleaned:
        return default
    return cleaned[:max_len]


def _strict_int(value: Any, field: str, error_code: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ContractError(error_code, f"{field} 必须为整数。")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or value != math.floor(value):
            raise ContractError(error_code, f"{field} 必须为有限整数。")
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"[+-]?[0-9]+", text):
            return int(text)
    raise ContractError(error_code, f"{field} 必须为整数。")


def _strict_positive_float(value: Any, field: str, error_code: str = "INVALID_DIAGNOSTIC_GATE") -> float:
    if isinstance(value, bool) or value is None:
        raise ContractError(error_code, f"{field} 必须为有限正数。")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(error_code, f"{field} 必须为有限正数。") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ContractError(error_code, f"{field} 必须严格大于 0。")
    return num


def _enforce_synthetic_only_boundary(payload: dict[str, Any]) -> None:
    """Fail-closed guard rejecting any non-synthetic mode, session reference, or non-SYN-* ID."""
    if "source_mode" in payload and payload["source_mode"] != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError(
            "SYNTHETIC_ONLY_VIOLATION",
            f"五步向导宽限期 CCW 实验台仅支持 source_mode='{SOURCE_MODE_SYNTHETIC_ONLY}'，"
            f"已拒绝 '{payload['source_mode']}'。",
        )

    if "project_mode" in payload and payload["project_mode"] not in (None, ""):
        pmode = payload["project_mode"]
        if pmode not in (SOURCE_MODE_SYNTHETIC_ONLY, "simulated_cohort"):
            raise ContractError(
                "SYNTHETIC_ONLY_VIOLATION",
                f"五步向导宽限期 CCW 实验台严禁用于真实队列模式（project_mode='{pmode}'），"
                "仅允许纯合成演示模式。",
            )

    for forbidden_key in _FORBIDDEN_REAL_DATA_KEYS:
        if forbidden_key in payload:
            raise ContractError(
                "SYNTHETIC_ONLY_VIOLATION",
                f"合成宽限期 CCW 实验台严禁传入 '{forbidden_key}'（严禁接入 user_cohort 会话或个体患者记录）。",
            )

    unknown = set(payload) - _ALLOWED_INPUT_KEYS
    if unknown:
        raise ContractError(
            "SYNTHETIC_ONLY_VIOLATION",
            f"合成实验台不接受未声明字段（可能携带非 SYN-* 标识或患者行）：{', '.join(sorted(unknown))}。",
        )

    if "id_prefix" in payload and payload["id_prefix"] is not None:
        prefix = str(payload["id_prefix"])
        if not prefix.startswith("SYN-"):
            raise ContractError(
                "SYNTHETIC_ONLY_VIOLATION",
                f"主体标识前缀必须为 'SYN-'，已拒绝 '{prefix}'。",
            )

    if "subject_id" in payload and payload["subject_id"] is not None:
        sid = str(payload["subject_id"])
        if not _SYN_SUBJECT_RE.fullmatch(sid):
            raise ContractError(
                "SYNTHETIC_ONLY_VIOLATION",
                f"非法主体标识 '{sid}'：全流程强制要求 'SYN-*' 合成标识。",
            )

    if "subject_ids" in payload and payload["subject_ids"] is not None:
        sids = payload["subject_ids"]
        if not isinstance(sids, list):
            raise ContractError("SYNTHETIC_ONLY_VIOLATION", "subject_ids 必须为 SYN-* 字符串数组。")
        for sid in sids:
            if not isinstance(sid, str) or not _SYN_SUBJECT_RE.fullmatch(sid):
                raise ContractError(
                    "SYNTHETIC_ONLY_VIOLATION",
                    f"非法主体标识 '{sid}'：全流程强制要求 'SYN-*' 合成标识。",
                )


def _parse_evaluation_horizons(
    raw_horizons: Any,
    *,
    grace_days: int,
    period_len: int,
    max_followup: int,
) -> list[int]:
    if raw_horizons is None or (isinstance(raw_horizons, str) and not raw_horizons.strip()):
        candidates = {grace_days, max_followup}
        mid_steps = (grace_days // period_len + max_followup // period_len) // 2
        mid_day = mid_steps * period_len
        if grace_days < mid_day < max_followup:
            candidates.add(mid_day)
        return sorted(candidates)

    if isinstance(raw_horizons, str):
        parts = [p.strip() for p in raw_horizons.split(",") if p.strip()]
    elif isinstance(raw_horizons, list):
        parts = raw_horizons
    else:
        raise ContractError("INVALID_TIMELINE_WINDOW", "evaluation_horizons_days 必须为整数列表或逗号分隔天数。")

    if not parts or len(parts) > 12:
        raise ContractError("INVALID_TIMELINE_WINDOW", "evaluation_horizons_days 需包含 1 至 12 个有效评估时点。")

    horizons: list[int] = []
    for idx, item in enumerate(parts):
        h = _strict_int(item, f"evaluation_horizons_days[{idx}]", "INVALID_TIMELINE_WINDOW")
        if h <= 0 or h > max_followup:
            raise ContractError(
                "INVALID_TIMELINE_WINDOW",
                f"评估时点 {h}d 必须位于 (0, max_followup_days={max_followup}d] 区间内。",
            )
        if h % period_len != 0:
            raise ContractError(
                "INVALID_TIMELINE_WINDOW",
                f"评估时点 {h}d 必须能被期别步长 period_length_days={period_len}d 整除。",
            )
        if h in horizons:
            raise ContractError("INVALID_TIMELINE_WINDOW", f"评估时点存在重复值：{h}d。")
        horizons.append(h)

    horizons.sort()
    return horizons


def validate_wizard_ccw_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate incoming JSON payload and build a normalized synthetic CCW run request."""
    if not isinstance(payload, dict):
        raise ContractError("INVALID_TYPE", "请求体必须为 JSON 对象。")

    _enforce_synthetic_only_boundary(payload)

    period_len = _strict_int(
        payload.get("period_length_days", 10),
        "period_length_days",
        "INVALID_TIMELINE_WINDOW",
    )
    if period_len <= 0 or period_len > MAX_WIZARD_CCW_PERIOD_LENGTH_DAYS:
        raise ContractError(
            "INVALID_TIMELINE_WINDOW",
            f"period_length_days ({period_len}) 必须位于 1..{MAX_WIZARD_CCW_PERIOD_LENGTH_DAYS} 天之间。",
        )

    grace_days = _strict_int(
        payload.get("grace_period_days", 60),
        "grace_period_days",
        "INVALID_TIMELINE_WINDOW",
    )
    max_followup = _strict_int(
        payload.get("max_followup_days", 180),
        "max_followup_days",
        "INVALID_TIMELINE_WINDOW",
    )

    if grace_days <= 0:
        raise ContractError(
            "INVALID_TIMELINE_WINDOW",
            f"宽限期 grace_period_days ({grace_days}) 必须严格大于 0 天。",
        )
    if max_followup > MAX_WIZARD_CCW_FOLLOWUP_DAYS:
        raise ContractError(
            "INVALID_TIMELINE_WINDOW",
            f"max_followup_days ({max_followup}) 超出交互实验台受控上限 {MAX_WIZARD_CCW_FOLLOWUP_DAYS} 天。",
        )
    if grace_days >= max_followup:
        raise ContractError(
            "INVALID_TIMELINE_WINDOW",
            f"宽限期 grace_period_days ({grace_days}d) 必须严格小于随访终点 max_followup_days ({max_followup}d)。",
        )
    if grace_days % period_len != 0:
        raise ContractError(
            "INVALID_TIMELINE_WINDOW",
            f"宽限期 grace_period_days ({grace_days}d) 必须能被期别步长 period_length_days ({period_len}d) 整除。",
        )
    if max_followup % period_len != 0:
        raise ContractError(
            "INVALID_TIMELINE_WINDOW",
            f"随访终点 max_followup_days ({max_followup}d) 必须能被期别步长 period_length_days ({period_len}d) 整除。",
        )
    if max_followup // period_len > MAX_WIZARD_CCW_TOTAL_PERIODS:
        raise ContractError(
            "INVALID_TIMELINE_WINDOW",
            f"总离散期数 ({max_followup // period_len}) 超出上限 {MAX_WIZARD_CCW_TOTAL_PERIODS} 期，请增大步长或缩短随访上限。",
        )

    horizons = _parse_evaluation_horizons(
        payload.get("evaluation_horizons_days"),
        grace_days=grace_days,
        period_len=period_len,
        max_followup=max_followup,
    )

    scenario = str(payload.get("scenario", "null_effect")).strip()
    if scenario not in SCENARIO_SPECS:
        raise ContractError(
            "INVALID_SCENARIO",
            f"未知的合成实验场景 '{scenario}'；可选值为 {', '.join(SCENARIO_SPECS)}。",
        )
    spec = SCENARIO_SPECS[scenario]

    raw_cases = payload.get("cases", payload.get("n_cases", DEFAULT_WIZARD_CCW_CASES))
    cases = _strict_int(raw_cases, "cases", "INVALID_SIMULATION_BOUNDS")
    if cases < MIN_WIZARD_CCW_CASES or cases > MAX_WIZARD_CCW_CASES:
        raise ContractError(
            "INVALID_SIMULATION_BOUNDS",
            f"合成队列样本量 cases ({cases}) 必须位于 {MIN_WIZARD_CCW_CASES}..{MAX_WIZARD_CCW_CASES} 之间。",
        )

    boot = _strict_int(
        payload.get("bootstrap_iterations", DEFAULT_WIZARD_CCW_BOOTSTRAP),
        "bootstrap_iterations",
        "INVALID_SIMULATION_BOUNDS",
    )
    if boot < MIN_WIZARD_CCW_BOOTSTRAP or boot > MAX_WIZARD_CCW_BOOTSTRAP:
        raise ContractError(
            "INVALID_SIMULATION_BOUNDS",
            f"bootstrap_iterations ({boot}) 必须位于 {MIN_WIZARD_CCW_BOOTSTRAP}..{MAX_WIZARD_CCW_BOOTSTRAP} 之间。",
        )

    seed = _strict_int(
        payload.get("seed", DEFAULT_WIZARD_CCW_SEED),
        "seed",
        "INVALID_SIMULATION_BOUNDS",
    )
    if seed < 0 or seed > MAX_WIZARD_CCW_SEED:
        raise ContractError(
            "INVALID_SIMULATION_BOUNDS",
            f"随机种子 seed ({seed}) 必须位于 0..{MAX_WIZARD_CCW_SEED} 之间。",
        )

    gates = dict(DEFAULT_DIAGNOSTIC_GATES)
    raw_gates = payload.get("diagnostic_gates")
    if raw_gates is not None:
        if not isinstance(raw_gates, dict):
            raise ContractError("INVALID_DIAGNOSTIC_GATE", "diagnostic_gates 必须为对象。")
        allowed_gate_keys = set(DEFAULT_DIAGNOSTIC_GATES)
        unknown_gate_keys = set(raw_gates) - allowed_gate_keys
        if unknown_gate_keys:
            raise ContractError(
                "INVALID_DIAGNOSTIC_GATE",
                f"未知的门禁字段：{', '.join(sorted(unknown_gate_keys))}。",
            )
        if "min_ess_ratio" in raw_gates:
            val = _strict_positive_float(raw_gates["min_ess_ratio"], "diagnostic_gates.min_ess_ratio")
            if val > 1.0:
                raise ContractError("INVALID_DIAGNOSTIC_GATE", "min_ess_ratio 不能大于 1.0。")
            gates["min_ess_ratio"] = val
        if "max_post_grace_smd" in raw_gates:
            gates["max_post_grace_smd"] = _strict_positive_float(
                raw_gates["max_post_grace_smd"], "diagnostic_gates.max_post_grace_smd"
            )
        if "max_stabilized_weight" in raw_gates:
            gates["max_stabilized_weight"] = _strict_positive_float(
                raw_gates["max_stabilized_weight"], "diagnostic_gates.max_stabilized_weight"
            )
        if "max_pre_truncation_weight" in raw_gates:
            gates["max_pre_truncation_weight"] = _strict_positive_float(
                raw_gates["max_pre_truncation_weight"], "diagnostic_gates.max_pre_truncation_weight"
            )
        if "min_truncation_quantile_span" in raw_gates:
            val = _strict_positive_float(
                raw_gates["min_truncation_quantile_span"], "diagnostic_gates.min_truncation_quantile_span"
            )
            if val > 1.0:
                raise ContractError("INVALID_DIAGNOSTIC_GATE", "min_truncation_quantile_span 不能大于 1.0。")
            gates["min_truncation_quantile_span"] = val
        if "max_truncated_weight_fraction" in raw_gates:
            val = _strict_positive_float(
                raw_gates["max_truncated_weight_fraction"], "diagnostic_gates.max_truncated_weight_fraction"
            )
            if val > 1.0:
                raise ContractError("INVALID_DIAGNOSTIC_GATE", "max_truncated_weight_fraction 不能大于 1.0。")
            gates["max_truncated_weight_fraction"] = val
        if "min_uncensored_subjects_per_clone" in raw_gates:
            min_unc = _strict_int(
                raw_gates["min_uncensored_subjects_per_clone"],
                "diagnostic_gates.min_uncensored_subjects_per_clone",
                "INVALID_DIAGNOSTIC_GATE",
            )
            if min_unc < 1:
                raise ContractError("INVALID_DIAGNOSTIC_GATE", "min_uncensored_subjects_per_clone 必须 >= 1。")
            gates["min_uncensored_subjects_per_clone"] = min_unc

    study_title = _clean_text(payload.get("study_title"), default=spec["default_title"], max_len=180)
    sim_label = _clean_text(
        payload.get("simulation_or_data_label"),
        default="synthetic_only 纯合成宽限期 CCW 教学实验台（全量 SYN-* 生成，非真实患者数据、非临床疗效证据）",
        max_len=200,
    )

    protocol_dict: dict[str, Any] = {
        "protocol_id": f"wizard_ccw_{scenario}_g{grace_days}_s{period_len}_h{max_followup}",
        "protocol_version": CCW_PROTOCOL_VERSION,
        "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
        "study_title": study_title,
        "simulation_or_data_label": sim_label,
        "grace_period_spec": {
            "grace_period_days": grace_days,
            "period_length_days": period_len,
            "max_followup_days": max_followup,
            "evaluation_horizons_days": horizons,
        },
        "covariates": {
            "baseline_covariates": [dict(c) for c in BASE_SYNTHETIC_CCW_COVARIATES],
            "time_varying_covariates": [],
        },
        "ipcw_spec": {
            "truncate_quantiles": None,
            "include_admin_ipcw": False,
        },
        "diagnostic_gates": gates,
    }

    return {
        "protocol": protocol_dict,
        "scenario": scenario,
        "scenario_label_zh": spec["label_zh"],
        "dgp_params": dict(spec["dgp_params"]),
        "cases": cases,
        "bootstrap_iterations": boot,
        "seed": seed,
    }


def _read_curve_csv(path: Path) -> list[dict[str, float | int]]:
    if not path.is_file() or path.is_symlink():
        return []
    rows: list[dict[str, float | int]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            parsed: dict[str, float | int] = {}
            for k, v in raw.items():
                if k == "period_idx":
                    parsed[k] = int(v)
                else:
                    parsed[k] = round(float(v), 8)
            rows.append(parsed)
    return rows


def execute_wizard_ccw_synthetic(payload: dict[str, Any], runner: Any) -> dict[str, Any]:
    """Validate request, run deterministic synthetic grace-period CCW, adopt into runner, and format response."""
    req = validate_wizard_ccw_payload(payload)
    protocol_dict = req["protocol"]
    seed = req["seed"]
    cases = req["cases"]
    boot = req["bootstrap_iterations"]

    with runner.execution_slot():
        with tempfile.TemporaryDirectory(prefix="emulatrx-wizard-ccw-") as tmp_root:
            stage_out = Path(tmp_root) / "ccw_bundle"
            pipeline_res, exit_code = run_ccw_synthetic_pipeline(
                protocol_dict,
                seed=seed,
                n_cases=cases,
                bootstrap_iterations=boot,
                dgp_params=req["dgp_params"],
                out_dir=stage_out,
            )
            if exit_code not in (0, 3):
                raise ContractError("CCW_PIPELINE_FAILED", "合成 CCW 管道未能发布可核验的诊断产物。")
            stage_diagnostics = json.loads((stage_out / "ccw_diagnostics.json").read_text(encoding="utf-8"))
            if stage_diagnostics.get("gate_status") != ("passed" if exit_code == 0 else "blocked"):
                raise ContractError("CCW_PIPELINE_FAILED", "合成 CCW 退出码与诊断门禁状态不一致，已拒绝发布结果。")
            gate_status = "passed" if exit_code == 0 else "blocked"
            adopted = runner.adopt_ccw_directory(
                stage_out,
                gate_status=gate_status,
                seed=seed,
                case_count=cases,
            )

    run_id = adopted["run_id"]
    with runner._tenant_lock(runner._namespace(), shared=False):  # noqa: SLF001
        run_dir = runner._path(run_id)  # noqa: SLF001 - internal path containment verified by runner

        norm_proto = json.loads((run_dir / "normalized_protocol.json").read_text(encoding="utf-8"))
        attrition = json.loads((run_dir / "ccw_attrition.json").read_text(encoding="utf-8"))
        diagnostics = json.loads((run_dir / "ccw_diagnostics.json").read_text(encoding="utf-8"))
        dgp_truth = json.loads((run_dir / "dgp_truth.json").read_text(encoding="utf-8"))

        gate_passed = exit_code == 0 and diagnostics.get("gate_status") == "passed"
        trajectory = persist_ccw_subject_trajectories(run_dir, gate_passed=gate_passed)
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))

        # Fail-closed invariant: when exit_code != 0 or gate_status != "passed", ZERO point estimates may leave the server.
        ccw_estimates: dict[str, Any] | None = None
        clinical_ladder: dict[str, Any] | None = None
        beyond_psm: dict[str, Any] | None = None
        curves: dict[str, Any] | None = None
        dgp_truth_public: dict[str, Any] = {
            "scenario": req["scenario"],
            "scenario_label_zh": req["scenario_label_zh"],
            "seed": seed,
            "n_cases": cases,
            "observed_cohort_summary": dgp_truth.get("observed_cohort_summary"),
        }

        if gate_passed:
            est_path = run_dir / "ccw_estimates.json"
            ccw_estimates = json.loads(est_path.read_text(encoding="utf-8"))
            clinical_ladder = ccw_estimates.get("clinical_comparison_ladder")
            beyond_psm = ccw_estimates.get("what_tte_controlled_beyond_psm")
            curves = {
                "ccw_cif": _read_curve_csv(run_dir / "curves" / "ccw_cif_curves.csv"),
                "naive_cif": _read_curve_csv(run_dir / "curves" / "naive_cif_curves.csv"),
                "truth_cif_initiate_within_grace": dgp_truth.get("truth_cif_initiate_within_grace") or [],
                "truth_cif_never_initiate": dgp_truth.get("truth_cif_never_initiate") or [],
            }
            dgp_truth_public["horizons"] = dgp_truth.get("horizons")
            dgp_truth_public["horizon_truth_table"] = dgp_truth.get("horizon_truth_table")
        available_artifacts = runner.artifacts(run_id)

    return {
        "run_id": run_id,
        "kind": "grace_period_ccw",
        "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
        "synthetic_only": True,
        "protocol_sha256": manifest.get("protocol_sha256"),
        "non_counterfactual_notice": NON_COUNTERFACTUAL_NOTICE,
        "subject_index_url": f"/api/v1/tte/ccw/{run_id}/subjects",
        "subject_trajectory_schema": trajectory.get("schema_version"),
        "synthetic_disclaimer_zh": (
            "synthetic_only 纯合成教学演示：全部受试者均为 SYN-* 随机数生成，"
            "非真实患者数据、非临床疗效证据、不可用于任何临床诊疗决策。"
        ),
        "prohibited_claims": list(PROHIBITED_CLAIMS),
        "scenario": req["scenario"],
        "scenario_label_zh": req["scenario_label_zh"],
        "seed": seed,
        "case_count": cases,
        "bootstrap_iterations": boot,
        "exit_code": int(exit_code),
        "gate_passed": bool(gate_passed),
        "gate_status": "passed" if gate_passed else "blocked",
        "gate_failures": diagnostics.get("gate_failures") or pipeline_res.get("gate_failures") or [],
        "protocol": norm_proto,
        "attrition": attrition,
        "diagnostics": diagnostics,
        "dgp_truth": dgp_truth_public,
        "ccw_estimates": ccw_estimates,
        "clinical_comparison_ladder": clinical_ladder,
        "what_tte_controlled_beyond_psm": beyond_psm,
        "curves": curves,
        "report_url": f"/runs/{run_id}/report",
        "report_download_url": f"/runs/{run_id}/report?download=1",
        "run_url": f"/runs/{run_id}",
        "available_artifacts": available_artifacts,
    }


def render_ccw_run_or_blocked_html(run_dir: Path, result: dict[str, Any], *, standalone_report: bool = False) -> str:
    """Render either the passed CCW report or a fail-closed blocked diagnostic report (zero point estimates)."""
    esc = lambda val: html.escape("" if val is None else str(val), quote=True)  # noqa: E731

    gate_status = str(result.get("gate_status") or "")
    report_file = run_dir / "ccw_preview_report.html"
    if gate_status == "passed" and report_file.is_file() and not report_file.is_symlink():
        return report_file.read_text(encoding="utf-8")

    # Fail-closed blocked diagnostic HTML (exit_code == 3): strictly diagnostics & attrition only, zero estimates.
    proto_path = run_dir / "normalized_protocol.json"
    diag_path = run_dir / "ccw_diagnostics.json"
    attr_path = run_dir / "ccw_attrition.json"

    proto = json.loads(proto_path.read_text(encoding="utf-8")) if proto_path.is_file() else {}
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}
    attr = json.loads(attr_path.read_text(encoding="utf-8")) if attr_path.is_file() else {}

    study_title = esc(proto.get("study_title") or "合成双侧宽限期 CCW 诊断报告（门禁阻断）")
    sim_label = esc(proto.get("simulation_or_data_label") or "synthetic_only 纯合成教学演示")
    gp = proto.get("grace_period_spec") or {}
    failures = diag.get("gate_failures") or []
    s1 = attr.get("strategy_1_initiate_within_grace") or {}
    s0 = attr.get("strategy_0_never_initiate") or {}
    w_sum = diag.get("stabilized_weight_summary") or {}
    pg = diag.get("post_grace_entry_summary") or {}

    failure_items = "".join(
        f"<li><strong><code>{esc(f.get('code'))}</code></strong>：{esc(f.get('detail'))}</li>"
        for f in failures
    ) or "<li>诊断门禁未通过，已按失败关闭（Fail-Closed）规则省略全部效应估计。</li>"

    claims_items = "".join(f"<li>{esc(c)}</li>" for c in PROHIBITED_CLAIMS)

    body = f"""
<section class="ccw-blocked-report" style="max-width:1040px;margin:0 auto;padding:16px">
  <div style="background:#fffbeb;border:1.5px solid #f59e0b;border-radius:8px;padding:12px 16px;margin-bottom:16px">
    <strong>合成数据与方法学边界声明锁（source_mode = &quot;{esc(SOURCE_MODE_SYNTHETIC_ONLY)}&quot;）</strong>
    <p style="margin:6px 0 4px">{sim_label}</p>
    <ul style="margin:4px 0 0 18px;font-size:.9rem">{claims_items}</ul>
  </div>

  <h2>{study_title}</h2>
  <p style="color:#475569;font-size:.92rem">
    宽限期 g = <strong>{esc(gp.get('grace_period_days', '—'))}</strong> 天 ·
    期别步长 Δ = <strong>{esc(gp.get('period_length_days', '—'))}</strong> 天 ·
    最大随访 = <strong>{esc(gp.get('max_followup_days', '—'))}</strong> 天
  </p>

  <div role="alert" style="background:#fef2f2;border:2px solid #dc2626;border-radius:8px;padding:16px 18px;margin:16px 0;color:#991b1b">
    <h3 style="margin:0 0 8px;color:#991b1b">🛑 诊断门禁未通过（Fail-Closed 失败关闭：已阻断全部效应点估计）</h3>
    <p style="margin:0 0 8px">当前合成配置触发纵向阳性/均衡性或有效样本量门禁违例。为防止输出失真的因果效应数字，系统已强制省略全部 CIF 风险差（RD）、风险比（RR）与三阶效应估计。</p>
    <ul style="margin:0 0 0 18px">{failure_items}</ul>
  </div>

  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin:16px 0">
    <div style="border:1px solid #cbd5e1;border-radius:8px;padding:14px;background:#fff">
      <h4 style="margin:0 0 8px">双侧克隆删失人数摘要</h4>
      <ul style="margin:0 0 0 18px;font-size:.9rem">
        <li>原始合成受试者 → 双克隆数：<code>{esc(attr.get('total_subjects', '—'))} → {esc(attr.get('total_clones_created', '—'))}</code></li>
        <li>策略 1 进入 t=g+ 未删失人数：<code>{esc(s1.get('uncensored_entering_post_grace', '—'))}</code>（逾期人工删失 <code>{esc(s1.get('artificially_censored_at_grace_end', '—'))}</code>）</li>
        <li>策略 0 进入 t=g+ 未删失人数：<code>{esc(s0.get('uncensored_entering_post_grace', '—'))}</code>（宽限期内给药人工删失 <code>{esc(s0.get('artificially_censored_within_grace', '—'))}</code>）</li>
      </ul>
    </div>
    <div style="border:1px solid #cbd5e1;border-radius:8px;padding:14px;background:#fff">
      <h4 style="margin:0 0 8px">稳定化 IPCW 权重与均衡诊断</h4>
      <ul style="margin:0 0 0 18px;font-size:.9rem">
        <li>截尾前最大权重：<code>{esc(diag.get('pre_truncation_max_stabilized_weight', w_sum.get('pre_truncation_max_stabilized_weight', '—')))}</code></li>
        <li>截尾后最大权重：<code>{esc(diag.get('post_truncation_max_stabilized_weight', w_sum.get('overall_max_weight', '—')))}</code></li>
        <li>t=g+ 策略 1 / 策略 0 ESS 比：<code>{esc(pg.get('strategy_1_ess_ratio', '—'))}</code> / <code>{esc(pg.get('strategy_0_ess_ratio', '—'))}</code></li>
        <li>t=g+ 加权后最大 |SMD|：<code>{esc(pg.get('max_weighted_abs_smd', '—'))}</code></li>
      </ul>
    </div>
  </div>
</section>
"""
    if not standalone_report:
        return body
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>双侧宽限期 CCW 诊断阻断报告 · {study_title}</title>
</head>
<body style="font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif;background:#f8fafc;color:#0f172a;margin:0;padding:24px">
{body}
</body>
</html>
"""
