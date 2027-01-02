"""Pure-synthetic target-population transportability (IOSW / OR / DR) with fail-closed positivity gates.

Implements Issue #74 (EmulatRx-T149-F02-TRANSPORT-IOSW):
- Strictly synthetic_only (source SYN-S1-*, target SYN-S0-*); rejects real/user cohorts with zero writes.
- Pre-t0 effect-modifier covariates only (assessed_day_offset <= 0).
- Zero software-default clinical gate thresholds: min_ess_transport, max_transport_weight, and
  target_sampling_design MUST be explicitly declared in the protocol.
- Owner-confirmed rule q-12cc05fb: any zero-overlap target subgroup fails closed with exit 3
  (TRANSPORT_POSITIVITY_VIOLATION), explicitly enumerating missing-reference subgroups and emitting
  ZERO transported point estimates (never auto-trimming).
- Owner-confirmed rule q-7717d291: adequate overlap emits Source sample ATE alongside IOSW, OR, and DR.
- target_sampling_design == "unknown" forbids/hides the "目标总体 ATE" label and displays only
  "两合成样本重加权对比".
"""

from __future__ import annotations

import csv
import html
import io
import json
import math
from pathlib import Path
import re
import unicodedata

from jsonschema import Draft202012Validator
import numpy as np
from scipy.special import expit

from ._common import (
    ContractError,
    GateBlockedError,
    PROTOCOL_VERSION,
    atomic_publish,
    check_destination,
    check_synthetic_execution_guard,
    code_provenance,
    dependency_versions,
    is_strict_int,
    is_strict_number,
    is_transportability_enabled,
    json_bytes,
    read_strict_json,
    sha256_bytes,
    sha256_file,
)
from .weighting import fit_binary_logistic_mle, kish_ess


SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "tte-transportability-v1.schema.json"
MAX_COHORT_CSV_BYTES = 2 * 1024 * 1024
MAX_COHORT_ROWS = 20000

SOURCE_ID_RE = re.compile(r"^SYN-S1-[A-Za-z0-9_-]+$")
TARGET_ID_RE = re.compile(r"^SYN-S0-[A-Za-z0-9_-]+$")
PUBLIC_LEAK_RE = re.compile(r"(?i)(?<![A-Za-z0-9])(?:SYN|SIM)-[A-Za-z0-9_*-]+")
ROW_KEYS_RE = re.compile(
    r"(?i)(?:^|_)(?:rows?|records?|raw_records|patients?|subjects?|persons?|individuals?|"
    r"case_ids?|subject_ids?|patient_ids?|mrn|usubjid|ipd|cohort_csv|source_cohort_csv|"
    r"target_cohort_csv|csv_text|csv_base64|raw_data)(?:$|_)"
)
POST_T0_NAME_RE = re.compile(
    r"(?i)(?:^|_)(?:post_t0|post_baseline|post_treatment|after_t0|followup|lead|next|future)(?:$|_)"
)
PII_COLUMN_RE = re.compile(
    r"(?i)(?:^|_)(?:full_name|patient_name|first_name|last_name|name|ssn|social_security|"
    r"national_id|id_card|dob|date_of_birth|birth_date|email|phone|mobile|telephone|"
    r"address|home_address|mrn|medical_record)(?:$|_)|"
    r"(?:姓名|患者姓名|身份证|证件号|手机号|电话|联系方式|住址|家庭地址|出生日期|病案号|住院号|病历号|病历编号|医保卡号|医保号|就诊卡号)"
)


def _is_pii_column_name(raw_name: str) -> bool:
    normalized = unicodedata.normalize("NFKC", raw_name).strip()
    compact = re.sub(r"\s+", "", normalized)
    return bool(PII_COLUMN_RE.search(normalized) or PII_COLUMN_RE.search(compact))

ALLOWED_ID_COLUMNS = frozenset(
    (
        "synthetic_case_id",
        "subject_id",
        "__subject_id",
        "patient_id",
        "deid_patient_id",
        "case_no",
        "id",
    )
)
RESERVED_COLUMNS = ALLOWED_ID_COLUMNS | frozenset(("treatment", "outcome", "sample_indicator", "s"))
REQUIRED_GATE_KEYS = ("min_ess_transport", "max_transport_weight", "target_sampling_design")
ALLOWED_SAMPLING_DESIGNS = frozenset(
    ("nested_census", "known_probability_sample", "simple_random_sample", "unknown")
)
ALLOWED_TREATMENT_WEIGHTINGS = frozenset(("none", "iptw"))
NUMERIC_POSITIVITY_FLOOR = 1e-6
SMALL_CELL_THRESHOLD = 5
SMALL_CELL_MASK = "<5"
COMPLEMENTARY_MASK = "suppressed"
MAX_DISPLAY_JOINT_CELLS = 512

METHODOLOGY_REFERENCES = (
    {
        "id": "M01",
        "citation": "Westreich D, Edwards JK, Lesko CR, Stuart E, Cole SR. Transportability of Trial Results Using Inverse Odds of Sampling Weights. Am J Epidemiol. 2017;186(8):1010-1014.",
        "doi": "10.1093/aje/kwx164",
        "pmid": "28535275",
        "note": "Original RCT IOSW formulation; observational TTE additionally requires internal conditional exchangeability.",
    },
    {
        "id": "M02",
        "citation": "Dahabreh IJ, Robertson SE, Steingrimsson JA, Stuart EA, Hernan MA. Extending inferences from a randomized trial to a new target population. Stat Med. 2020;39(14):1999-2014.",
        "doi": "10.1002/sim.8426",
        "pmid": "32253789",
        "note": "Outcome regression (OR), inverse odds weighting (IOW/IOSW), and doubly robust (DR) estimators.",
    },
    {
        "id": "M03",
        "citation": "Dahabreh IJ, Haneuse SJPA, Robins JM, et al. Study Designs for Extending Causal Inferences From a Randomized Trial to a Target Population. Am J Epidemiol. 2021;190(8):1632-1642.",
        "doi": "10.1093/aje/kwaa270",
        "pmid": "33324969",
        "note": "Nested vs non-nested target sampling designs and identifiability scope.",
    },
)


def assert_transportability_enabled() -> None:
    if not is_transportability_enabled():
        raise ContractError(
            "TRANSPORTABILITY_DISABLED",
            "Target-population transportability module is disabled (EMULATRX_ENABLE_TRANSPORTABILITY=0)",
        )


def is_transportability_artifact_name(name: str | None) -> bool:
    """Return True when an artifact path or name explicitly targets a transportability_* artifact."""
    if not isinstance(name, str) or not name.strip():
        return False
    normalized = name.strip().replace("\\", "/")
    base = Path(normalized).name.lower()
    first = normalized.lstrip("/").lower()
    return base.startswith("transportability_") or first.startswith("transportability_")


def _safe_public(value: object) -> object:
    """Recursively reject row-level keys, synthetic subject IDs, and non-finite numbers in public outputs."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or ROW_KEYS_RE.search(key) or PUBLIC_LEAK_RE.search(key):
                raise ContractError(
                    "ROW_LEVEL_DATA_PROHIBITED",
                    "row-level field or synthetic subject identifier is prohibited in public output",
                )
            _safe_public(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _safe_public(item)
    elif isinstance(value, str):
        if PUBLIC_LEAK_RE.search(value):
            raise ContractError(
                "ROW_LEVEL_DATA_PROHIBITED",
                "synthetic subject identifier token is prohibited in public output",
            )
    elif type(value) is float and not math.isfinite(value):
        raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", "non-finite numeric value is prohibited")
    return value


def _scope_metadata(target_sampling_design: str) -> dict:
    """Return mandatory sampling-scope label metadata; hide '目标总体 ATE' when design is 'unknown'."""
    if target_sampling_design == "unknown":
        return {
            "target_sampling_design": "unknown",
            "target_population_ate_allowed": False,
            "target_population_ate_label_suppressed": True,
            "estimand_scope_label": "两合成样本重加权对比",
            "estimand_scope_label_en": "Reweighted comparison between two synthetic samples",
            "sampling_design_notice": (
                "目标样本抽样概率未知（unknown）：当前结果仅表示「两合成样本重加权对比」，"
                "已严格隐藏外推总体标签，不得解释为真实外部人群的总体平均处理效应。"
            ),
        }
    design_labels = {
        "nested_census": "嵌套目标人群普查（nested_census）",
        "known_probability_sample": "已知抽样概率非嵌套样本（known_probability_sample）",
        "simple_random_sample": "目标人群简单随机抽样（simple_random_sample）",
    }
    return {
        "target_sampling_design": target_sampling_design,
        "target_population_ate_allowed": True,
        "target_population_ate_label_suppressed": False,
        "estimand_scope_label": "目标总体 ATE（纯合成教学口径）",
        "estimand_scope_label_en": "Synthetic target population ATE (teaching benchmark)",
        "sampling_design_notice": (
            f"已声明目标抽样设计：{design_labels[target_sampling_design]}。"
            "仅在完全合成教学口径下标注「目标总体 ATE（纯合成教学口径）」，仍受双层可交换性与正性假设约束。"
        ),
    }


def _dual_exchangeability_warning(target_sampling_design: str) -> dict:
    """Build mandatory dual-exchangeability red-box warning without leaking forbidden labels under unknown."""
    scope_line = (
        "目标抽样概率未知，本次计算仅构成「两合成样本重加权对比」。"
        if target_sampling_design == "unknown"
        else "即便在已声明的合成抽样设计下，纯合成算术复算仅核验估计器公式与门禁逻辑。"
    )
    return {
        "severity": "critical_red_box",
        "title": "双层可交换性假设与纯合成方法学边界警示",
        "layer_1_internal_exchangeability": (
            "第一层（源观察性 TTE 内部条件可交换性）：Westreich (2017) 与 Dahabreh (2020) 原方法以随机对照试验（RCT）为源样本；"
            "观察性目标试验模拟不自动满足随机化前提，必须额外满足源队列内部给定已测基线协变量的治疗条件可交换性、一致性与内部正值性。"
        ),
        "layer_2_conditional_transportability": (
            "第二层（源–目标条件可迁移性）：给定已测 t0 前效应修饰协变量 X，条件治疗效应须在源样本（S=1）与目标样本（S=0）间保持可迁移；"
            "任何未测效应修饰因子、跨医疗体系版本干预差异或随访机制偏移均无法通过纯合成检验排除。"
        ),
        "synthetic_arithmetic_boundary": (
            f"{scope_line}本模块严格运行于完全合成（synthetic_only）数据，"
            "非真实患者数据、非临床疗效证据、非因果实证或真实临床外推有效性证明。"
        ),
    }


def validate_transportability_protocol(protocol: dict, *, _skip_enabled: bool = False) -> dict:
    """Strictly validate a tte-transportability-v1 protocol with zero software-default clinical thresholds."""
    if not _skip_enabled:
        assert_transportability_enabled()
    if not isinstance(protocol, dict):
        raise ContractError("TRANSPORTABILITY_SYNTHETIC_ONLY", "protocol must be a JSON object with data_mode=synthetic_only")
    _safe_public(protocol)
    if protocol.get("data_mode") != "synthetic_only":
        raise ContractError(
            "TRANSPORTABILITY_SYNTHETIC_ONLY",
            "data_mode must be 'synthetic_only'; real or user_cohort transportability is prohibited",
        )

    # Check required zero-default gate parameters explicitly before schema validation for crystal-clear error codes.
    missing_gates = [key for key in REQUIRED_GATE_KEYS if key not in protocol or protocol[key] is None]
    if missing_gates:
        raise ContractError(
            "MISSING_TRANSPORT_GATE_PARAMETER",
            f"Protocol must explicitly declare clinical transport gate parameter(s) with zero software defaults: {', '.join(missing_gates)}",
        )

    # Check pre-t0 covariate rules explicitly before schema so post-t0 errors emit POST_TIME_ZERO_COVARIATE_PROHIBITED.
    raw_covs = protocol.get("effect_modifier_covariates")
    if isinstance(raw_covs, list):
        seen_lower: set[str] = set()
        for item in raw_covs:
            if not isinstance(item, dict):
                continue
            cname = item.get("name")
            if isinstance(cname, str):
                if POST_T0_NAME_RE.search(cname):
                    raise ContractError(
                        "POST_TIME_ZERO_COVARIATE_PROHIBITED",
                        f"Effect-modifier covariate '{cname}' indicates post-t0/future measurement; only pre-t0 covariates are permitted",
                    )
                if _is_pii_column_name(cname):
                    raise ContractError("PII_COLUMN_PROHIBITED", f"Covariate name '{cname}' matches prohibited PII pattern")
                if cname.lower() in RESERVED_COLUMNS:
                    raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", f"Covariate name '{cname}' conflicts with reserved column")
                if cname.lower() in seen_lower:
                    raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", f"Duplicate covariate name '{cname}'")
                seen_lower.add(cname.lower())
            offset = item.get("assessed_day_offset")
            if offset is not None:
                if not is_strict_number(offset):
                    raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", f"assessed_day_offset for '{cname}' must be a finite number")
                if float(offset) > 0.0:
                    raise ContractError(
                        "POST_TIME_ZERO_COVARIATE_PROHIBITED",
                        f"Effect-modifier covariate '{cname}' has assessed_day_offset={offset} > 0 (post-t0 covariates are prohibited)",
                    )

    # Strict numeric / int checks (jsonschema accepts bool as int/number).
    for key in ("min_ess_transport", "max_transport_weight", "outcome_horizon_days"):
        val = protocol.get(key)
        if key in protocol and (not is_strict_number(val) or float(val) <= 0.0):
            code = "MISSING_TRANSPORT_GATE_PARAMETER" if key in REQUIRED_GATE_KEYS else "INVALID_TRANSPORTABILITY_PROTOCOL"
            raise ContractError(code, f"{key} must be a strictly positive finite number")
    if protocol.get("target_sampling_design") not in ALLOWED_SAMPLING_DESIGNS:
        raise ContractError(
            "MISSING_TRANSPORT_GATE_PARAMETER",
            f"target_sampling_design must be one of {sorted(ALLOWED_SAMPLING_DESIGNS)}",
        )
    if protocol.get("source_treatment_weighting") not in ALLOWED_TREATMENT_WEIGHTINGS:
        raise ContractError(
            "INVALID_TRANSPORTABILITY_PROTOCOL",
            f"source_treatment_weighting must be one of {sorted(ALLOWED_TREATMENT_WEIGHTINGS)}",
        )
    for key in ("seed", "bootstrap_iterations"):
        if key in protocol and not is_strict_int(protocol[key]):
            raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", f"{key} must be an integer")

    fixture = protocol.get("synthetic_fixture")
    if isinstance(fixture, dict):
        for key in ("n_source", "n_target"):
            if key in fixture and not is_strict_int(fixture[key]):
                raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", f"synthetic_fixture.{key} must be an integer")
        for key in ("p_x1_source", "p_x1_target", "delta_x0", "delta_x1", "baseline_risk"):
            if key in fixture and not is_strict_number(fixture[key]):
                raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", f"synthetic_fixture.{key} must be finite numeric")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(protocol),
        key=lambda err: (list(map(str, err.absolute_path)), err.message),
    )
    if errors:
        raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", errors[0].message)
    return protocol


def _canonical_level(raw: object) -> str:
    """Normalize discrete covariate levels canonically (e.g., 2 / '2' / '2.0' -> '2')."""
    if raw is None:
        return ""
    if isinstance(raw, bool):
        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", "boolean level is invalid; use 0/1 or string levels")
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", "non-finite covariate value")
        return str(int(raw)) if raw.is_integer() else f"{raw:g}"
    text = str(raw).strip()
    if not text:
        return ""
    try:
        num = float(text)
        if math.isfinite(num) and num.is_integer() and re.fullmatch(r"[+-]?\d+(?:\.0+)?", text):
            return str(int(num))
    except ValueError:
        pass
    return text


def _parse_binary_01(raw: object, field_name: str, row_num: int) -> int:
    text = _canonical_level(raw)
    if text == "0":
        return 0
    if text == "1":
        return 1
    raise ContractError(
        "INVALID_TRANSPORTABILITY_COHORT",
        f"Row {row_num}: '{field_name}' must be binary 0 or 1 (got {raw!r})",
    )


def generate_synthetic_transportability_cohorts(protocol: dict) -> tuple[list[dict], list[dict], dict]:
    """Deterministically generate synthetic SYN-S1-* source and SYN-S0-* target cohorts for a declared fixture."""
    validate_transportability_protocol(protocol)
    fixture = protocol.get("synthetic_fixture")
    if not isinstance(fixture, dict):
        raise ContractError(
            "INVALID_TRANSPORTABILITY_PROTOCOL",
            "synthetic_fixture is required when external synthetic cohort CSVs are not provided",
        )
    preset = fixture["preset"]
    seed = int(protocol["seed"])
    covs = protocol["effect_modifier_covariates"]
    cov_names = [c["name"] for c in covs]
    rng = np.random.default_rng(seed)

    if preset in ("example_b", "zero_overlap_x2"):
        if len(covs) != 1:
            raise ContractError(
                "INVALID_TRANSPORTABILITY_PROTOCOL",
                f"synthetic_fixture preset '{preset}' requires exactly 1 effect_modifier_covariate",
            )
        cov_name = cov_names[0]
        n1 = int(fixture.get("n_source", 400))
        n0 = int(fixture.get("n_target", 400))
        p1 = float(fixture.get("p_x1_source", 0.20))
        p0 = float(fixture.get("p_x1_target", 0.70))
        base_risk = float(fixture.get("baseline_risk", 0.30))
        delta0 = float(fixture.get("delta_x0", -0.04))
        delta1 = float(fixture.get("delta_x1", -0.16))

        # Exact Example B draw order verified against Issue #74:
        # x1 -> x0 -> a1 -> y1 using default_rng(20261227).random().
        x1 = (rng.random(n1) < p1).astype(int)
        x0 = (rng.random(n0) < p0).astype(int)
        a1 = (rng.random(n1) < 0.50).astype(int)
        p_y = np.clip(base_risk + np.where(x1 == 0, delta0, delta1) * a1, 1e-6, 1.0 - 1e-6)
        y1 = (rng.random(n1) < p_y).astype(int)

        if preset == "zero_overlap_x2":
            if covs[0]["type"] != "categorical":
                raise ContractError(
                    "INVALID_TRANSPORTABILITY_PROTOCOL",
                    "synthetic_fixture preset 'zero_overlap_x2' requires covariate type='categorical'",
                )
            # Replace target X=0 stratum (130 subjects at seed=20261227) with X=2 unseen in source.
            x0 = np.where(x0 == 0, 2, x0)

        source_rows = [
            {
                "synthetic_case_id": f"SYN-S1-{i + 1:04d}",
                "treatment": int(a1[i]),
                "outcome": int(y1[i]),
                cov_name: int(x1[i]),
            }
            for i in range(n1)
        ]
        target_rows = [
            {
                "synthetic_case_id": f"SYN-S0-{i + 1:04d}",
                cov_name: int(x0[i]),
            }
            for i in range(n0)
        ]
        meta = {
            "preset": preset,
            "n_source": n1,
            "n_target": n0,
            "design_p_x1_source": p1,
            "design_p_x1_target": p0,
            "design_delta_x0": delta0,
            "design_delta_x1": delta1,
            "source_theoretical_rd": round(p1 * delta1 + (1.0 - p1) * delta0, 12),
            "target_theoretical_rd": (
                None if preset == "zero_overlap_x2" else round(p0 * delta1 + (1.0 - p0) * delta0, 12)
            ),
        }
        return source_rows, target_rows, meta

    if preset == "observational_confounded":
        if len(covs) != 1 or covs[0]["type"] != "binary":
            raise ContractError(
                "INVALID_TRANSPORTABILITY_PROTOCOL",
                "synthetic_fixture preset 'observational_confounded' requires 1 binary covariate",
            )
        cov_name = cov_names[0]
        n1 = int(fixture.get("n_source", 1200))
        n0 = int(fixture.get("n_target", 1200))
        p1 = float(fixture.get("p_x1_source", 0.25))
        p0 = float(fixture.get("p_x1_target", 0.70))
        base_risk = float(fixture.get("baseline_risk", 0.28))
        delta0 = float(fixture.get("delta_x0", -0.04))
        delta1 = float(fixture.get("delta_x1", -0.18))

        x1 = (rng.random(n1) < p1).astype(int)
        x0 = (rng.random(n0) < p0).astype(int)
        # Confounded treatment assignment in observational source TTE: P(A=1|X=0)=0.25, P(A=1|X=1)=0.75
        p_a = np.where(x1 == 0, 0.25, 0.75)
        a1 = (rng.random(n1) < p_a).astype(int)
        # X is both a strong prognostic factor (+0.20) and an effect modifier!
        p_y = np.clip(base_risk + 0.20 * x1 + np.where(x1 == 0, delta0, delta1) * a1, 1e-6, 1.0 - 1e-6)
        y1 = (rng.random(n1) < p_y).astype(int)

        source_rows = [
            {
                "synthetic_case_id": f"SYN-S1-{i + 1:04d}",
                "treatment": int(a1[i]),
                "outcome": int(y1[i]),
                cov_name: int(x1[i]),
            }
            for i in range(n1)
        ]
        target_rows = [
            {
                "synthetic_case_id": f"SYN-S0-{i + 1:04d}",
                cov_name: int(x0[i]),
            }
            for i in range(n0)
        ]
        meta = {
            "preset": preset,
            "n_source": n1,
            "n_target": n0,
            "design_p_x1_source": p1,
            "design_p_x1_target": p0,
            "design_delta_x0": delta0,
            "design_delta_x1": delta1,
            "source_theoretical_rd": round(p1 * delta1 + (1.0 - p1) * delta0, 12),
            "target_theoretical_rd": round(p0 * delta1 + (1.0 - p0) * delta0, 12),
        }
        return source_rows, target_rows, meta

    raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", f"Unknown synthetic_fixture preset: {preset}")


def _write_csv_bytes(rows: list[dict], fieldnames: list[str]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row[k] for k in fieldnames})
    return buf.getvalue().encode("utf-8")


def synth_transportability_cohorts(protocol_path: Path, out_dir: Path) -> dict:
    """CLI helper: generate deterministic SYN-S1-* source and SYN-S0-* target CSVs into a new directory."""
    assert_transportability_enabled()
    out_dir = Path(out_dir)
    check_destination(out_dir)
    _, protocol = read_strict_json(Path(protocol_path))
    validate_transportability_protocol(protocol)
    source_rows, target_rows, meta = generate_synthetic_transportability_cohorts(protocol)
    cov_names = [c["name"] for c in protocol["effect_modifier_covariates"]]
    source_bytes = _write_csv_bytes(source_rows, ["synthetic_case_id", "treatment", "outcome", *cov_names])
    target_bytes = _write_csv_bytes(target_rows, ["synthetic_case_id", *cov_names])

    def _populate(stage: Path) -> None:
        (stage / "source_cohort.csv").write_bytes(source_bytes)
        (stage / "target_cohort.csv").write_bytes(target_bytes)

    atomic_publish(out_dir, _populate)
    return _safe_public(
        {
            "status": "generated",
            "data_mode": "synthetic_only",
            "source_n": len(source_rows),
            "target_n": len(target_rows),
            "source_sha256": sha256_bytes(source_bytes),
            "target_sha256": sha256_bytes(target_bytes),
            "fixture_summary": meta,
            "output_path": str(out_dir),
        }
    )


def _read_single_cohort_csv(
    source_input: Path | str,
    *,
    role: str,
    id_regex: re.Pattern[str],
    protocol: dict,
    require_treatment_outcome: bool,
) -> list[dict]:
    """Read and strictly validate a synthetic source (SYN-S1-*) or target (SYN-S0-*) CSV."""
    if isinstance(source_input, Path):
        try:
            raw_bytes = source_input.read_bytes()
        except OSError as exc:
            raise ContractError("COHORT_IO_ERROR", f"Failed to read {role} cohort CSV: {exc}") from exc
    elif isinstance(source_input, str):
        raw_bytes = source_input.encode("utf-8")
    else:
        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort input must be a path or CSV text")

    if len(raw_bytes) > MAX_COHORT_CSV_BYTES:
        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort CSV exceeds {MAX_COHORT_CSV_BYTES} bytes")
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort CSV is not valid UTF-8") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    fields = reader.fieldnames or []
    if not fields:
        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort CSV has an empty header")

    lower_map: dict[str, str] = {}
    for col in fields:
        if not isinstance(col, str) or not col.strip():
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort CSV has a blank column name")
        low = col.strip().lower()
        if low in lower_map:
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort CSV has duplicate column '{col}'")
        lower_map[low] = col

    for col in fields:
        stripped = col.strip()
        if _is_pii_column_name(stripped):
            raise ContractError("PII_COLUMN_PROHIBITED", f"{role} cohort CSV contains prohibited PII column '{stripped}'")
        if POST_T0_NAME_RE.search(stripped):
            raise ContractError(
                "POST_TIME_ZERO_COVARIATE_PROHIBITED",
                f"{role} cohort CSV contains post-t0/future column '{stripped}'",
            )

    id_cols = [col for col in fields if col.strip().lower() in ALLOWED_ID_COLUMNS]
    if not id_cols:
        raise ContractError(
            "TRANSPORTABILITY_SYNTHETIC_ONLY",
            f"{role} cohort CSV must include an explicit synthetic subject ID column matching {id_regex.pattern}",
        )

    cov_specs = protocol["effect_modifier_covariates"]
    required_cols = [c["name"] for c in cov_specs]
    if require_treatment_outcome:
        required_cols.extend(["treatment", "outcome"])
    missing_cols = [name for name in required_cols if name.lower() not in lower_map]
    if missing_cols:
        raise ContractError(
            "INVALID_TRANSPORTABILITY_COHORT",
            f"{role} cohort CSV is missing required column(s): {', '.join(missing_cols)}",
        )

    offset_cols = [
        col
        for col in fields
        if col.strip().lower().endswith(("__assessed_day_offset", "_assessed_day_offset", "__assessed_period_offset"))
    ]

    parsed_rows: list[dict] = []
    seen_ids: set[str] = set()
    for row_idx, row in enumerate(reader, start=1):
        if row_idx > MAX_COHORT_ROWS:
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort exceeds {MAX_COHORT_ROWS} rows")
        if None in row or any(v is None for v in row.values()):
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort row {row_idx} is ragged/malformed")

        row_ids = [str(row[c]).strip() for c in id_cols]
        if len(set(row_ids)) != 1:
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort row {row_idx} has conflicting ID columns")
        sid = row_ids[0]
        if not id_regex.fullmatch(sid):
            expected_prefix = "SYN-S1-*" if role == "source" else "SYN-S0-*"
            raise ContractError(
                "TRANSPORTABILITY_SYNTHETIC_ONLY",
                f"{role} cohort row {row_idx} has non-{expected_prefix} subject ID; real or mismatched cohort rejected",
            )
        if sid in seen_ids:
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort contains duplicate subject ID at row {row_idx}")
        seen_ids.add(sid)

        for ocol in offset_cols:
            try:
                off_val = float(str(row[ocol]).strip())
            except ValueError as exc:
                raise ContractError(
                    "POST_TIME_ZERO_COVARIATE_PROHIBITED",
                    f"{role} cohort row {row_idx} has non-numeric offset in '{ocol}'",
                ) from exc
            if not math.isfinite(off_val) or off_val > 0.0:
                raise ContractError(
                    "POST_TIME_ZERO_COVARIATE_PROHIBITED",
                    f"{role} cohort row {row_idx} violates pre-t0 lock: '{ocol}'={off_val:g} > 0",
                )

        out_row: dict = {"synthetic_case_id": sid}
        if require_treatment_outcome:
            out_row["treatment"] = _parse_binary_01(row[lower_map["treatment"]], "treatment", row_idx)
            out_row["outcome"] = _parse_binary_01(row[lower_map["outcome"]], "outcome", row_idx)
        for spec in cov_specs:
            cname = spec["name"]
            ctype = spec["type"]
            raw_val = row[lower_map[cname.lower()]]
            if ctype == "binary":
                out_row[cname] = _parse_binary_01(raw_val, cname, row_idx)
            elif ctype == "categorical":
                lvl = _canonical_level(raw_val)
                if not lvl:
                    raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort row {row_idx} has empty '{cname}'")
                if PUBLIC_LEAK_RE.search(lvl):
                    raise ContractError("ROW_LEVEL_DATA_PROHIBITED", f"Categorical level in '{cname}' contains forbidden ID token")
                out_row[cname] = lvl
            else:
                try:
                    num = float(str(raw_val).strip())
                except ValueError as exc:
                    raise ContractError(
                        "INVALID_TRANSPORTABILITY_COHORT",
                        f"{role} cohort row {row_idx} has non-numeric value in continuous covariate '{cname}'",
                    ) from exc
                if not math.isfinite(num):
                    raise ContractError(
                        "INVALID_TRANSPORTABILITY_COHORT",
                        f"{role} cohort row {row_idx} has non-finite value in continuous covariate '{cname}'",
                    )
                out_row[cname] = num
        parsed_rows.append(out_row)

    if not parsed_rows:
        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} cohort CSV contains 0 rows")
    return parsed_rows


def read_transportability_cohorts(
    source_input: Path | str,
    target_input: Path | str,
    protocol: dict,
) -> tuple[list[dict], list[dict]]:
    """Read and strictly validate both source (SYN-S1-*) and target (SYN-S0-*) synthetic cohorts."""
    validate_transportability_protocol(protocol)
    src = _read_single_cohort_csv(
        source_input,
        role="source",
        id_regex=SOURCE_ID_RE,
        protocol=protocol,
        require_treatment_outcome=True,
    )
    tgt = _read_single_cohort_csv(
        target_input,
        role="target",
        id_regex=TARGET_ID_RE,
        protocol=protocol,
        require_treatment_outcome=False,
    )
    return src, tgt


def _validate_in_memory_rows(source_rows: list[dict], target_rows: list[dict], protocol: dict) -> tuple[list[dict], list[dict]]:
    """Validate pre-parsed row lists with the same strict SYN-S1-* / SYN-S0-* and covariate rules."""
    cov_specs = protocol["effect_modifier_covariates"]
    if not source_rows or not target_rows:
        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", "Both source and target cohorts must be non-empty")
    if len(source_rows) > MAX_COHORT_ROWS or len(target_rows) > MAX_COHORT_ROWS:
        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"Cohort exceeds {MAX_COHORT_ROWS} rows")

    def _clean(rows: list[dict], *, role: str, regex: re.Pattern[str], req_ta: bool) -> list[dict]:
        out: list[dict] = []
        seen: set[str] = set()
        for idx, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} row {idx} must be a dict")
            sid = str(row.get("synthetic_case_id") or row.get("subject_id") or "").strip()
            if not regex.fullmatch(sid):
                raise ContractError("TRANSPORTABILITY_SYNTHETIC_ONLY", f"{role} row {idx} violates synthetic ID prefix")
            if sid in seen:
                raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} duplicate subject ID at row {idx}")
            seen.add(sid)
            item: dict = {"synthetic_case_id": sid}
            if req_ta:
                item["treatment"] = _parse_binary_01(row.get("treatment"), "treatment", idx)
                item["outcome"] = _parse_binary_01(row.get("outcome"), "outcome", idx)
            for spec in cov_specs:
                cname = spec["name"]
                ctype = spec["type"]
                if cname not in row:
                    raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} row {idx} missing '{cname}'")
                val = row[cname]
                if ctype == "binary":
                    item[cname] = _parse_binary_01(val, cname, idx)
                elif ctype == "categorical":
                    lvl = _canonical_level(val)
                    if not lvl or PUBLIC_LEAK_RE.search(lvl):
                        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} row {idx} invalid '{cname}'")
                    item[cname] = lvl
                else:
                    if not is_strict_number(val):
                        raise ContractError("INVALID_TRANSPORTABILITY_COHORT", f"{role} row {idx} invalid continuous '{cname}'")
                    item[cname] = float(val)
            out.append(item)
        return out

    return (
        _clean(source_rows, role="source", regex=SOURCE_ID_RE, req_ta=True),
        _clean(target_rows, role="target", regex=TARGET_ID_RE, req_ta=False),
    )


def _fit_logistic_model(X: np.ndarray, y: np.ndarray, *, max_iter: int = 100, tol: float = 1e-13) -> dict:
    """Fit unpenalized binary logistic regression MLE returning reusable parameters for out-of-sample prediction."""
    X_f = np.asarray(X, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    n, p = X_f.shape
    if n == 0:
        return {"constant": 0.5}
    y_mean = float(np.mean(y_f))
    if y_mean <= 0.0:
        return {"constant": 0.0}
    if y_mean >= 1.0:
        return {"constant": 1.0}
    if p == 0:
        return {"constant": y_mean}

    mean = np.mean(X_f, axis=0)
    sd = np.std(X_f, axis=0)
    active = sd > 1e-12
    safe_sd = np.where(active, sd, 1.0)
    X_std = np.where(active[None, :], (X_f - mean[None, :]) / safe_sd[None, :], 0.0)
    X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_std])
    beta = np.zeros(p + 1, dtype=np.float64)

    def _nll(b: np.ndarray) -> float:
        eta = np.clip(X_aug @ b, -35.0, 35.0)
        return float(np.sum(np.logaddexp(0.0, eta) - y_f * eta))

    nll = _nll(beta)
    for _ in range(max_iter):
        eta = np.clip(X_aug @ beta, -35.0, 35.0)
        prob = expit(eta)
        grad = X_aug.T @ (prob - y_f)
        if float(np.max(np.abs(grad))) <= tol:
            break
        w = prob * (1.0 - prob)
        if float(np.max(w)) < 1e-15:
            break
        hess = (X_aug * np.maximum(w, 1e-14)[:, None]).T @ X_aug
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(hess + 1e-12 * np.eye(p + 1), grad, rcond=None)

        alpha = 1.0
        accepted = False
        while alpha >= 1e-6:
            cand = beta - alpha * step
            if np.max(np.abs(X_aug @ cand)) > 35.0 and np.max(np.abs(eta)) >= 34.5:
                break
            cand_nll = _nll(cand)
            if cand_nll <= nll + 1e-12:
                beta = cand
                nll = cand_nll
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    return {"constant": None, "beta": beta, "mean": mean, "safe_sd": safe_sd, "active": active}


def _predict_logistic_model(model: dict, X: np.ndarray) -> np.ndarray:
    X_f = np.asarray(X, dtype=np.float64)
    n = X_f.shape[0]
    if model.get("constant") is not None:
        return np.full(n, float(model["constant"]), dtype=np.float64)
    mean = model["mean"]
    safe_sd = model["safe_sd"]
    active = model["active"]
    X_std = np.where(active[None, :], (X_f - mean[None, :]) / safe_sd[None, :], 0.0)
    X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_std])
    return expit(np.clip(X_aug @ model["beta"], -35.0, 35.0))


def _mask_partition_counts(
    raw_counts: list[int],
    *,
    force_suppress_idxs: set[int] | None = None,
    suppress_all_large: bool = False,
) -> tuple[list[int | str], bool]:
    """Apply primary (<5) and complementary masking across a partition of counts while preserving exact 0."""
    forced = force_suppress_idxs or set()
    masked: list[int | str] = list(raw_counts)
    any_masked = False

    for idx, count in enumerate(raw_counts):
        if 1 <= count < SMALL_CELL_THRESHOLD:
            masked[idx] = SMALL_CELL_MASK
            any_masked = True
        elif count >= SMALL_CELL_THRESHOLD and (suppress_all_large or idx in forced):
            masked[idx] = COMPLEMENTARY_MASK
            any_masked = True

    if not any_masked:
        return masked, False

    masked_idxs = [idx for idx, val in enumerate(masked) if isinstance(val, str)]
    has_large_masked = any(raw_counts[idx] >= SMALL_CELL_THRESHOLD for idx in masked_idxs)
    unmasked_large = [
        idx for idx, val in enumerate(masked) if isinstance(val, int) and val >= SMALL_CELL_THRESHOLD
    ]
    if (len(masked_idxs) == 1 or not has_large_masked) and unmasked_large:
        comp_idx = min(unmasked_large, key=lambda idx: (raw_counts[idx], idx))
        masked[comp_idx] = COMPLEMENTARY_MASK
    return masked, True


def _mask_source_strata_and_arms(
    raw_s: list[int],
    raw_a1: list[int],
    raw_a0: list[int],
    *,
    force_suppress_idxs: set[int] | None = None,
    suppress_all_large: bool = False,
) -> tuple[list[int | str], list[int | str], list[int | str], bool]:
    """Fixed-point primary (<5) + complementary masking across parent source_n and arm counts (a1, a0).

    Preserves exact 0 (required for zero-reference positivity explanations) while ensuring that any
    masked arm count also suppresses its parent source_n (and companion stratum) so neither parent
    subtraction (e.g. 6 - 5 = 1) nor arm summation can recover a <5 cell.
    """
    forced = force_suppress_idxs or set()
    s_out: list[int | str] = list(raw_s)
    a1_out: list[int | str] = list(raw_a1)
    a0_out: list[int | str] = list(raw_a0)
    any_masked = False

    def _seed_col(raw_col: list[int], out_col: list[int | str]) -> None:
        nonlocal any_masked
        for idx, count in enumerate(raw_col):
            if 1 <= count < SMALL_CELL_THRESHOLD:
                out_col[idx] = SMALL_CELL_MASK
                any_masked = True
            elif count >= SMALL_CELL_THRESHOLD and (suppress_all_large or idx in forced):
                out_col[idx] = COMPLEMENTARY_MASK
                any_masked = True

    _seed_col(raw_s, s_out)
    _seed_col(raw_a1, a1_out)
    _seed_col(raw_a0, a0_out)

    if not any_masked:
        return s_out, a1_out, a0_out, False

    while True:
        changed = False
        # Row closure: if any of (s[i], a1[i], a0[i]) is masked, suppress all nonzero >=5 entries in row i.
        for idx in range(len(raw_s)):
            if isinstance(s_out[idx], str) or isinstance(a1_out[idx], str) or isinstance(a0_out[idx], str):
                for raw_col, out_col in ((raw_s, s_out), (raw_a1, a1_out), (raw_a0, a0_out)):
                    if isinstance(out_col[idx], int) and raw_col[idx] >= SMALL_CELL_THRESHOLD:
                        out_col[idx] = COMPLEMENTARY_MASK
                        changed = True
        # Column closure: prevent inverting a lone masked row or all-<5 masked rows from column totals.
        for raw_col, out_col in ((raw_s, s_out), (raw_a1, a1_out), (raw_a0, a0_out)):
            masked_idxs = [idx for idx, val in enumerate(out_col) if isinstance(val, str)]
            if not masked_idxs:
                continue
            has_large_masked = any(raw_col[idx] >= SMALL_CELL_THRESHOLD for idx in masked_idxs)
            unmasked_large = [
                idx for idx, val in enumerate(out_col) if isinstance(val, int) and val >= SMALL_CELL_THRESHOLD
            ]
            if (len(masked_idxs) == 1 or not has_large_masked) and unmasked_large:
                comp_idx = min(unmasked_large, key=lambda idx: (raw_col[idx], idx))
                out_col[comp_idx] = COMPLEMENTARY_MASK
                changed = True
        if not changed:
            break

    return s_out, a1_out, a0_out, True


def _detect_outcome_small_cells(
    source_rows: list[dict],
    cov_specs: list[dict],
) -> dict[str, object]:
    """Detect whether binary source outcome events or non-events are 1..4 across ALL overall, marginal, and joint discrete cells.

    Covers overall pooled/arm counts plus every observed discrete marginal stratum (2, 3+, up to 20 levels)
    and multivariable discrete joint partition cell (per-arm and pooled) matching the overlap table schema,
    preventing multi-estimator linear-system inversion (Source/IOSW/OR/DR + denominators).
    """
    a1_rows = [r for r in source_rows if int(r["treatment"]) == 1]
    a0_rows = [r for r in source_rows if int(r["treatment"]) == 0]
    e1 = sum(int(r["outcome"]) for r in a1_rows)
    ne1 = len(a1_rows) - e1
    e0 = sum(int(r["outcome"]) for r in a0_rows)
    ne0 = len(a0_rows) - e0
    e_all = e1 + e0
    ne_all = len(source_rows) - e_all

    def _is_small_outcome(n_total: int, n_events: int) -> bool:
        if n_total <= 0:
            return False
        n_non_events = n_total - n_events
        return (1 <= n_events < SMALL_CELL_THRESHOLD) or (1 <= n_non_events < SMALL_CELL_THRESHOLD)

    scopes: list[str] = []
    small_a1 = _is_small_outcome(len(a1_rows), e1)
    small_a0 = _is_small_outcome(len(a0_rows), e0)
    small_pooled = _is_small_outcome(len(source_rows), e_all)
    if small_a1 or small_a0 or small_pooled:
        scopes.append("overall_arm")

    discrete_covs = [spec for spec in cov_specs if spec["type"] in ("binary", "categorical")]

    # Check EVERY observed marginal discrete stratum x arm (and pooled stratum) regardless of level count (2, 3+, ...).
    marginal_hit = False
    for spec in discrete_covs:
        cname = spec["name"]
        # map level -> [n1, e1, n0, e0]
        counts_by_lvl: dict[str, list[int]] = {}
        for r in source_rows:
            lvl = _canonical_level(r[cname])
            rec = counts_by_lvl.setdefault(lvl, [0, 0, 0, 0])
            ev = int(r["outcome"])
            if int(r["treatment"]) == 1:
                rec[0] += 1
                rec[1] += ev
            else:
                rec[2] += 1
                rec[3] += ev
        for n_t, ev_t, n_c, ev_c in counts_by_lvl.values():
            if _is_small_outcome(n_t, ev_t):
                small_a1 = True
                marginal_hit = True
            if _is_small_outcome(n_c, ev_c):
                small_a0 = True
                marginal_hit = True
            if _is_small_outcome(n_t + n_c, ev_t + ev_c):
                small_pooled = True
                marginal_hit = True
    if marginal_hit:
        scopes.append("marginal_discrete_stratum_arm")

    # Check EVERY observed multivariable discrete joint partition cell x arm (and pooled cell).
    joint_hit = False
    if len(discrete_covs) >= 2:
        d_names = [spec["name"] for spec in discrete_covs]
        counts_by_joint: dict[tuple[str, ...], list[int]] = {}
        for r in source_rows:
            key = tuple(_canonical_level(r[c]) for c in d_names)
            rec = counts_by_joint.setdefault(key, [0, 0, 0, 0])
            ev = int(r["outcome"])
            if int(r["treatment"]) == 1:
                rec[0] += 1
                rec[1] += ev
            else:
                rec[2] += 1
                rec[3] += ev
        for n_t, ev_t, n_c, ev_c in counts_by_joint.values():
            if _is_small_outcome(n_t, ev_t):
                small_a1 = True
                joint_hit = True
            if _is_small_outcome(n_c, ev_c):
                small_a0 = True
                joint_hit = True
            if _is_small_outcome(n_t + n_c, ev_t + ev_c):
                small_pooled = True
                joint_hit = True
    if joint_hit:
        scopes.append("joint_discrete_cell_arm")

    any_small = bool(small_a1 or small_a0 or small_pooled)
    return {
        "any_small": any_small,
        "treated_small": bool(small_a1),
        "control_small": bool(small_a0),
        "scopes": scopes,
        "suppress_transported_rd": any_small,
    }


def _mask_single_count(count: int) -> int | str:
    """Mask an isolated nonzero <5 count while preserving exact 0 and >=5."""
    if 1 <= count < SMALL_CELL_THRESHOLD:
        return SMALL_CELL_MASK
    return count


def _check_overlap_and_positivity(
    source_rows: list[dict],
    target_rows: list[dict],
    cov_specs: list[dict],
    *,
    outcome_small_any: bool = False,
    outcome_masking_scopes: list[str] | None = None,
) -> tuple[list[dict], dict, dict]:
    """Enumerate ALL discrete & continuous source-target covariate support and apply small-cell masking."""
    n1 = len(source_rows)
    n0 = len(target_rows)
    missing_subgroups_raw: list[dict] = []
    strata_raw_by_covariate: dict[str, list[dict]] = {}
    continuous_support: dict[str, dict] = {}
    discrete_covs: list[dict] = []
    source_small_cell_masked = bool(outcome_small_any)
    target_small_cell_masked = False

    for spec in cov_specs:
        cname = spec["name"]
        ctype = spec["type"]
        if ctype in ("binary", "categorical"):
            discrete_covs.append(spec)
            src_vals = [_canonical_level(r[cname]) for r in source_rows]
            src_trts = [int(r["treatment"]) for r in source_rows]
            tgt_vals = [_canonical_level(r[cname]) for r in target_rows]
            all_levels = sorted(set(src_vals) | set(tgt_vals))
            if len(all_levels) > 20:
                raise ContractError(
                    "INVALID_TRANSPORTABILITY_COHORT",
                    f"Categorical covariate '{cname}' exceeds 20 distinct levels ({len(all_levels)})",
                )
            rows_raw: list[dict] = []
            for lvl in all_levels:
                t_n = sum(1 for v in tgt_vals if v == lvl)
                s_n = sum(1 for v in src_vals if v == lvl)
                s_a1 = sum(1 for v, a in zip(src_vals, src_trts) if v == lvl and a == 1)
                s_a0 = sum(1 for v, a in zip(src_vals, src_trts) if v == lvl and a == 0)
                overlap_ok = (t_n == 0) or (s_n > 0 and s_a1 > 0 and s_a0 > 0)
                rows_raw.append(
                    {
                        "level": lvl,
                        "source_n": s_n,
                        "source_treated_n": s_a1,
                        "source_control_n": s_a0,
                        "target_n": t_n,
                        "overlap_ok": overlap_ok,
                    }
                )
                if t_n > 0 and s_n == 0:
                    missing_subgroups_raw.append(
                        {
                            "scope": "marginal",
                            "subgroup": {cname: lvl},
                            "label": f"{cname}={lvl}",
                            "target_n": t_n,
                            "source_n": 0,
                            "source_treated_n": 0,
                            "source_control_n": 0,
                            "reason": "ZERO_SOURCE_SUPPORT",
                        }
                    )
                elif t_n > 0 and (s_a1 == 0 or s_a0 == 0):
                    missing_subgroups_raw.append(
                        {
                            "scope": "marginal",
                            "subgroup": {cname: lvl},
                            "label": f"{cname}={lvl}",
                            "target_n": t_n,
                            "source_n": s_n,
                            "source_treated_n": s_a1,
                            "source_control_n": s_a0,
                            "reason": "ZERO_SOURCE_TREATMENT_ARM_SUPPORT",
                        }
                    )
            strata_raw_by_covariate[cname] = rows_raw
        else:
            s_arr = np.array([float(r[cname]) for r in source_rows], dtype=np.float64)
            a_arr = np.array([int(r["treatment"]) for r in source_rows], dtype=np.int64)
            t_arr = np.array([float(r[cname]) for r in target_rows], dtype=np.float64)
            src_min, src_max = float(np.min(s_arr)), float(np.max(s_arr))
            tgt_min, tgt_max = float(np.min(t_arr)), float(np.max(t_arr))
            outside_src_mask = (t_arr < src_min) | (t_arr > src_max)
            outside_src_n = int(np.sum(outside_src_mask))
            s1_arr = s_arr[a_arr == 1]
            s0_arr = s_arr[a_arr == 0]
            arm_lo = max(float(np.min(s1_arr)), float(np.min(s0_arr)))
            arm_hi = min(float(np.max(s1_arr)), float(np.max(s0_arr)))
            outside_arm_n = int(np.sum((t_arr < arm_lo) | (t_arr > arm_hi)))
            if 1 <= outside_src_n < SMALL_CELL_THRESHOLD or 1 <= outside_arm_n < SMALL_CELL_THRESHOLD:
                target_small_cell_masked = True
            continuous_support[cname] = {
                "source_range": [round(src_min, 6), round(src_max, 6)],
                "source_common_arm_range": [round(arm_lo, 6), round(arm_hi, 6)],
                "target_range": [round(tgt_min, 6), round(tgt_max, 6)],
                "target_outside_source_n": _mask_single_count(outside_src_n),
                "target_outside_arm_n": _mask_single_count(outside_arm_n),
                "overlap_ok": outside_src_n == 0 and outside_arm_n == 0,
            }
            if outside_src_n > 0:
                missing_subgroups_raw.append(
                    {
                        "scope": "continuous_range",
                        "subgroup": {cname: f"outside_[{src_min:.6g},{src_max:.6g}]"},
                        "label": f"{cname} 超出源样本支持区间 [{src_min:.6g}, {src_max:.6g}]",
                        "target_n": outside_src_n,
                        "source_n": 0,
                        "source_treated_n": 0,
                        "source_control_n": 0,
                        "source_range": [round(src_min, 6), round(src_max, 6)],
                        "target_range": [round(tgt_min, 6), round(tgt_max, 6)],
                        "reason": "OUTSIDE_SOURCE_CONTINUOUS_SUPPORT",
                    }
                )
            elif outside_arm_n > 0:
                missing_subgroups_raw.append(
                    {
                        "scope": "continuous_range",
                        "subgroup": {cname: f"outside_arm_overlap_[{arm_lo:.6g},{arm_hi:.6g}]"},
                        "label": f"{cname} 超出源样本双臂重叠区间 [{arm_lo:.6g}, {arm_hi:.6g}]",
                        "target_n": outside_arm_n,
                        "source_n": 0,
                        "source_treated_n": 0,
                        "source_control_n": 0,
                        "source_range": [round(arm_lo, 6), round(arm_hi, 6)],
                        "target_range": [round(tgt_min, 6), round(tgt_max, 6)],
                        "reason": "OUTSIDE_SOURCE_TREATMENT_ARM_SUPPORT",
                    }
                )

    # Evaluate ALL observed joint discrete target cells unconditionally (never skip above 256 cells!).
    joint_cells_raw: list[dict] = []
    joint_cells_evaluated = 0
    joint_cells_missing_count = 0
    if len(discrete_covs) >= 2:
        d_names = [c["name"] for c in discrete_covs]
        src_counts: dict[tuple[str, ...], list[int]] = {}
        for r in source_rows:
            key = tuple(_canonical_level(r[c]) for c in d_names)
            rec = src_counts.setdefault(key, [0, 0, 0])
            rec[0] += 1
            if int(r["treatment"]) == 1:
                rec[1] += 1
            else:
                rec[2] += 1
        tgt_counts: dict[tuple[str, ...], int] = {}
        for r in target_rows:
            key = tuple(_canonical_level(r[c]) for c in d_names)
            tgt_counts[key] = tgt_counts.get(key, 0) + 1
        joint_cells_evaluated = len(tgt_counts)
        for key in sorted(tgt_counts):
            t_n = tgt_counts[key]
            s_n, s_a1, s_a0 = src_counts.get(key, [0, 0, 0])
            subgroup_map = dict(zip(d_names, key))
            label = ", ".join(f"{k}={v}" for k, v in subgroup_map.items())
            joint_cells_raw.append(
                {
                    "subgroup": subgroup_map,
                    "label": label,
                    "source_n": s_n,
                    "source_treated_n": s_a1,
                    "source_control_n": s_a0,
                    "target_n": t_n,
                    "overlap_ok": s_n > 0 and s_a1 > 0 and s_a0 > 0,
                }
            )
            if s_n == 0 or s_a1 == 0 or s_a0 == 0:
                joint_cells_missing_count += 1
                missing_subgroups_raw.append(
                    {
                        "scope": "joint",
                        "subgroup": subgroup_map,
                        "label": label,
                        "target_n": t_n,
                        "source_n": s_n,
                        "source_treated_n": s_a1,
                        "source_control_n": s_a0,
                        "reason": "ZERO_SOURCE_SUPPORT" if s_n == 0 else "ZERO_SOURCE_TREATMENT_ARM_SUPPORT",
                    }
                )

    # Apply fixed-point primary (<5) + complementary masking consistently across marginal strata and joint cells.
    joint_cells: list[dict] = []
    joint_masked_by_label: dict[str, tuple[int | str, int | str, int | str, int | str]] = {}
    joint_masked_tgt_levels: dict[str, set[str]] = {}
    joint_masked_src_levels: dict[str, set[str]] = {}
    if joint_cells_raw:
        js_masked, ja1_masked, ja0_masked, js_any = _mask_source_strata_and_arms(
            [r["source_n"] for r in joint_cells_raw],
            [r["source_treated_n"] for r in joint_cells_raw],
            [r["source_control_n"] for r in joint_cells_raw],
            suppress_all_large=outcome_small_any,
        )
        jt_masked, jt_small = _mask_partition_counts([r["target_n"] for r in joint_cells_raw])
        if js_any:
            source_small_cell_masked = True
        if jt_small:
            target_small_cell_masked = True
        for idx, row in enumerate(joint_cells_raw):
            joint_masked_by_label[row["label"]] = (
                js_masked[idx],
                ja1_masked[idx],
                ja0_masked[idx],
                jt_masked[idx],
            )
            if isinstance(jt_masked[idx], str):
                for cname, lvl in row["subgroup"].items():
                    joint_masked_tgt_levels.setdefault(cname, set()).add(lvl)
            if isinstance(js_masked[idx], str) or isinstance(ja1_masked[idx], str) or isinstance(ja0_masked[idx], str):
                for cname, lvl in row["subgroup"].items():
                    joint_masked_src_levels.setdefault(cname, set()).add(lvl)
        for idx, row in enumerate(joint_cells_raw[:MAX_DISPLAY_JOINT_CELLS]):
            joint_cells.append(
                {
                    "subgroup": row["subgroup"],
                    "label": row["label"],
                    "source_n": js_masked[idx],
                    "source_treated_n": ja1_masked[idx],
                    "source_control_n": ja0_masked[idx],
                    "target_n": jt_masked[idx],
                    "overlap_ok": row["overlap_ok"],
                }
            )

    # Check if any missing_reference_subgroups entry itself triggers small-cell masking.
    for item in missing_subgroups_raw:
        if 1 <= item["target_n"] < SMALL_CELL_THRESHOLD:
            target_small_cell_masked = True
        if (
            1 <= item["source_n"] < SMALL_CELL_THRESHOLD
            or 1 <= item["source_treated_n"] < SMALL_CELL_THRESHOLD
            or 1 <= item["source_control_n"] < SMALL_CELL_THRESHOLD
        ):
            source_small_cell_masked = True

    # Finalize strata_by_covariate with fixed-point parent/arm masking, joint-to-marginal linkage & proportion suppression.
    strata_masked_stage: dict[str, tuple[list[dict], list[int | str], list[int | str], list[int | str], list[int | str]]] = {}
    for cname, rows_raw in strata_raw_by_covariate.items():
        jm_s = joint_masked_src_levels.get(cname, set())
        jm_t = joint_masked_tgt_levels.get(cname, set())
        force_src_idxs = {idx for idx, row in enumerate(rows_raw) if row["level"] in jm_s}
        force_tgt_idxs = {idx for idx, row in enumerate(rows_raw) if row["level"] in jm_t}
        s_masked, a1_masked, a0_masked, s_any = _mask_source_strata_and_arms(
            [r["source_n"] for r in rows_raw],
            [r["source_treated_n"] for r in rows_raw],
            [r["source_control_n"] for r in rows_raw],
            force_suppress_idxs=force_src_idxs,
            suppress_all_large=outcome_small_any,
        )
        t_masked, t_small = _mask_partition_counts(
            [r["target_n"] for r in rows_raw],
            force_suppress_idxs=force_tgt_idxs,
        )
        if s_any:
            source_small_cell_masked = True
        if t_small:
            target_small_cell_masked = True
        strata_masked_stage[cname] = (rows_raw, s_masked, a1_masked, a0_masked, t_masked)

    strata_by_covariate: dict[str, list[dict]] = {}
    marginal_lookup: dict[tuple[str, str], dict] = {}
    for cname, (rows_raw, s_masked, a1_masked, a0_masked, t_masked) in strata_masked_stage.items():
        final_rows: list[dict] = []
        for idx, row in enumerate(rows_raw):
            lvl = row["level"]
            s_val = s_masked[idx]
            a1_val = a1_masked[idx]
            a0_val = a0_masked[idx]
            t_val = t_masked[idx]
            s_prop = None if (source_small_cell_masked or isinstance(s_val, str)) else round(row["source_n"] / n1, 6)
            t_prop = None if (target_small_cell_masked or isinstance(t_val, str)) else round(row["target_n"] / n0, 6)
            final_row = {
                "level": lvl,
                "source_n": s_val,
                "source_proportion": s_prop,
                "source_treated_n": a1_val,
                "source_control_n": a0_val,
                "target_n": t_val,
                "target_proportion": t_prop,
                "overlap_ok": row["overlap_ok"],
            }
            final_rows.append(final_row)
            marginal_lookup[(cname, lvl)] = final_row
        strata_by_covariate[cname] = final_rows

    # Finalize missing_reference_subgroups: ALWAYS preserve exact 0 for source_n/arms, consistent with masked strata/joints.
    missing_subgroups: list[dict] = []
    for item in missing_subgroups_raw:
        t_raw = item["target_n"]
        s_raw = item["source_n"]
        a1_raw = item["source_treated_n"]
        a0_raw = item["source_control_n"]
        if item["scope"] == "marginal" and len(item["subgroup"]) == 1:
            cname, lvl = next(iter(item["subgroup"].items()))
            m_row = marginal_lookup[(cname, lvl)]
            s_m, a1_m, a0_m, t_m, t_prop = (
                m_row["source_n"],
                m_row["source_treated_n"],
                m_row["source_control_n"],
                m_row["target_n"],
                m_row["target_proportion"],
            )
        elif item["scope"] == "joint" and item["label"] in joint_masked_by_label:
            s_m, a1_m, a0_m, t_m = joint_masked_by_label[item["label"]]
            t_prop = None if (target_small_cell_masked or isinstance(t_m, str)) else round(t_raw / n0, 6)
        else:
            s_m = _mask_single_count(s_raw)
            a1_m = _mask_single_count(a1_raw)
            a0_m = _mask_single_count(a0_raw)
            t_m = _mask_single_count(t_raw)
            t_prop = None if (target_small_cell_masked or isinstance(t_m, str)) else round(t_raw / n0, 6)
        entry = {
            **item,
            "target_n": t_m,
            "target_proportion": t_prop,
            "source_n": 0 if s_raw == 0 else s_m,
            "source_treated_n": 0 if a1_raw == 0 else a1_m,
            "source_control_n": 0 if a0_raw == 0 else a0_m,
        }
        missing_subgroups.append(entry)

    applied = bool(source_small_cell_masked or target_small_cell_masked or outcome_small_any)
    scopes_out = list(outcome_masking_scopes or []) if outcome_small_any else []
    reason_parts: list[str] = []
    if source_small_cell_masked and not outcome_small_any:
        reason_parts.append("源队列协变量或治疗臂存在 1-4 小单元格")
    if target_small_cell_masked:
        reason_parts.append("目标队列协变量存在 1-4 小单元格")
    if outcome_small_any:
        reason_parts.append("源队列总体或离散分层/联合分区×治疗臂结局事件或非事件存在 1-4 小单元格")
    reason_text = (
        f"触发小单元格防反推遮蔽（{'；'.join(reason_parts)}），已同步遮蔽主单元格、互补单元格、可反推分母/比例/权重及结局风险与 RD（精确 0 保留用于零重叠门禁说明）。"
        if applied
        else None
    )
    masking_info = {
        "applied": applied,
        "threshold": SMALL_CELL_THRESHOLD,
        "source_masked": bool(source_small_cell_masked),
        "target_masked": bool(target_small_cell_masked),
        "outcome_masked": bool(outcome_small_any),
        "outcome_masking_scopes": scopes_out,
        "reason": reason_text,
    }
    overlap_diag = {
        "strata_by_covariate": strata_by_covariate,
        "continuous_support": continuous_support,
        "joint_discrete_cells": joint_cells,
        "joint_cells_evaluated": joint_cells_evaluated,
        "joint_cells_missing_count": joint_cells_missing_count,
        "joint_discrete_cells_truncated": joint_cells_evaluated > MAX_DISPLAY_JOINT_CELLS,
    }
    return missing_subgroups, overlap_diag, masking_info


def _build_design_matrices(
    source_rows: list[dict],
    target_rows: list[dict],
    cov_specs: list[dict],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Encode pre-t0 covariates consistently across source and target samples."""
    src_cols: list[np.ndarray] = []
    tgt_cols: list[np.ndarray] = []
    feature_names: list[str] = []

    for spec in cov_specs:
        cname = spec["name"]
        ctype = spec["type"]
        if ctype == "binary":
            src_cols.append(np.array([float(r[cname]) for r in source_rows], dtype=np.float64))
            tgt_cols.append(np.array([float(r[cname]) for r in target_rows], dtype=np.float64))
            feature_names.append(cname)
        elif ctype == "categorical":
            src_vals = [_canonical_level(r[cname]) for r in source_rows]
            tgt_vals = [_canonical_level(r[cname]) for r in target_rows]
            levels = sorted(set(src_vals) | set(tgt_vals))
            for lvl in levels[1:]:
                src_cols.append(np.array([1.0 if v == lvl else 0.0 for v in src_vals], dtype=np.float64))
                tgt_cols.append(np.array([1.0 if v == lvl else 0.0 for v in tgt_vals], dtype=np.float64))
                feature_names.append(f"{cname}=={lvl}")
        else:
            src_cols.append(np.array([float(r[cname]) for r in source_rows], dtype=np.float64))
            tgt_cols.append(np.array([float(r[cname]) for r in target_rows], dtype=np.float64))
            feature_names.append(cname)

    if not src_cols:
        return (
            np.zeros((len(source_rows), 0), dtype=np.float64),
            np.zeros((len(target_rows), 0), dtype=np.float64),
            [],
        )
    return np.column_stack(src_cols), np.column_stack(tgt_cols), feature_names


def _compute_source_target_smd(
    X_src: np.ndarray,
    X_tgt: np.ndarray,
    w_iosw: np.ndarray,
    feature_names: list[str],
) -> list[dict]:
    """Compute unweighted and IOSW-weighted source-vs-target standardized mean differences."""
    rows: list[dict] = []
    w_sum = float(np.sum(w_iosw))
    for idx, fname in enumerate(feature_names):
        xs = X_src[:, idx]
        xt = X_tgt[:, idx]
        ms_u = float(np.mean(xs))
        mt = float(np.mean(xt))
        ms_w = float(np.sum(w_iosw * xs) / w_sum) if w_sum > 0.0 else ms_u
        vs = float(np.var(xs, ddof=1)) if xs.size > 1 else 0.0
        vt = float(np.var(xt, ddof=1)) if xt.size > 1 else 0.0
        pooled_sd = math.sqrt(0.5 * (vs + vt))
        if pooled_sd <= 1e-15:
            smd_u = 0.0 if abs(mt - ms_u) <= 1e-15 else float("inf")
            smd_w = 0.0 if abs(mt - ms_w) <= 1e-15 else float("inf")
        else:
            smd_u = abs(mt - ms_u) / pooled_sd
            smd_w = abs(mt - ms_w) / pooled_sd
        rows.append(
            {
                "feature": fname,
                "source_unweighted_mean": round(ms_u, 6),
                "source_iosw_weighted_mean": round(ms_w, 6),
                "target_mean": round(mt, 6),
                "abs_smd_unweighted": round(smd_u, 6) if math.isfinite(smd_u) else None,
                "abs_smd_iosw_weighted": round(smd_w, 6) if math.isfinite(smd_w) else None,
            }
        )
    return rows


def _safe_rr(risk_treated: float, risk_control: float) -> float | None:
    if not (math.isfinite(risk_treated) and math.isfinite(risk_control)):
        return None
    if risk_control <= 0.0 or risk_treated < 0.0:
        return None
    return float(risk_treated / risk_control)


def _compute_point_estimates(
    X_src: np.ndarray,
    A_src: np.ndarray,
    Y_src: np.ndarray,
    X_tgt: np.ndarray,
    *,
    source_treatment_weighting: str,
) -> dict | None:
    """Compute Source, IOSW, OR, and DR point estimates for one sample (original or bootstrap draw)."""
    n1 = X_src.shape[0]
    n0 = X_tgt.shape[0]
    mask1 = A_src == 1
    mask0 = A_src == 0
    if int(np.sum(mask1)) == 0 or int(np.sum(mask0)) == 0:
        return None

    # 1. Sampling probability model P(S=1 | X) via weighting.fit_binary_logistic_mle
    if X_src.shape[1] == 0:
        p_s_src = np.full(n1, n1 / (n1 + n0), dtype=np.float64)
        p_s_tgt = np.full(n0, n1 / (n1 + n0), dtype=np.float64)
    else:
        X_pool = np.vstack([X_src, X_tgt])
        S_pool = np.concatenate([np.ones(n1, dtype=np.float64), np.zeros(n0, dtype=np.float64)])
        p_s_pool = fit_binary_logistic_mle(X_pool, S_pool)
        p_s_src = p_s_pool[:n1]
        p_s_tgt = p_s_pool[n1:]

    if float(np.min(p_s_src)) <= NUMERIC_POSITIVITY_FLOOR or float(np.min(p_s_tgt)) <= NUMERIC_POSITIVITY_FLOOR:
        return None

    # Stabilized inverse odds of sampling weights: equals (1 - p_s)/p_s identically whenever n1 == n0.
    raw_odds_w = (1.0 - p_s_src) / p_s_src
    w_iosw = raw_odds_w * (n1 / n0)

    # 2. Source treatment propensity e(X) = P(A=1 | X, S=1) for DR and observational IPTW-IOSW
    if X_src.shape[1] == 0:
        e_hat = np.full(n1, float(np.mean(A_src)), dtype=np.float64)
    else:
        e_hat = fit_binary_logistic_mle(X_src, A_src.astype(np.float64))
    e_hat_clipped = np.clip(e_hat, NUMERIC_POSITIVITY_FLOOR, 1.0 - NUMERIC_POSITIVITY_FLOOR)

    # 3. Source crude effect
    src_r1 = float(np.mean(Y_src[mask1]))
    src_r0 = float(np.mean(Y_src[mask0]))
    src_rd = src_r1 - src_r0

    # 4. IOSW estimator (Westreich 2017 pure IOSW when 'none'; observational IOSW*IPTW when 'iptw')
    if source_treatment_weighting == "iptw":
        if float(np.min(e_hat)) <= NUMERIC_POSITIVITY_FLOOR or float(np.max(e_hat)) >= 1.0 - NUMERIC_POSITIVITY_FLOOR:
            return None
        w1_iosw = w_iosw[mask1] / e_hat[mask1]
        w0_iosw = w_iosw[mask0] / (1.0 - e_hat[mask0])
    else:
        w1_iosw = w_iosw[mask1]
        w0_iosw = w_iosw[mask0]
    iosw_r1 = float(np.sum(w1_iosw * Y_src[mask1]) / np.sum(w1_iosw))
    iosw_r0 = float(np.sum(w0_iosw * Y_src[mask0]) / np.sum(w0_iosw))
    iosw_rd = iosw_r1 - iosw_r0

    # 5. Outcome Regression (OR / g-computation standardized to target X)
    m1 = _fit_logistic_model(X_src[mask1], Y_src[mask1])
    m0 = _fit_logistic_model(X_src[mask0], Y_src[mask0])
    g1_tgt = _predict_logistic_model(m1, X_tgt)
    g0_tgt = _predict_logistic_model(m0, X_tgt)
    g1_src = _predict_logistic_model(m1, X_src)
    g0_src = _predict_logistic_model(m0, X_src)

    or_r1 = float(np.mean(g1_tgt))
    or_r0 = float(np.mean(g0_tgt))
    or_rd = or_r1 - or_r0
    src_adj_r1 = float(np.mean(g1_src))
    src_adj_r0 = float(np.mean(g0_src))
    src_adj_rd = src_adj_r1 - src_adj_r0

    # 6. Doubly Robust (DR / Augmented IOSW, Dahabreh et al. 2020 Stat Med normalized form)
    w1_dr = w_iosw[mask1] / e_hat_clipped[mask1]
    w0_dr = w_iosw[mask0] / (1.0 - e_hat_clipped[mask0])
    dr_r1 = or_r1 + float(np.sum(w1_dr * (Y_src[mask1] - g1_src[mask1])) / np.sum(w1_dr))
    dr_r0 = or_r0 + float(np.sum(w0_dr * (Y_src[mask0] - g0_src[mask0])) / np.sum(w0_dr))
    dr_rd = dr_r1 - dr_r0

    return {
        "p_s_src": p_s_src,
        "p_s_tgt": p_s_tgt,
        "e_hat": e_hat,
        "raw_odds_w": raw_odds_w,
        "w_iosw": w_iosw,
        "src_r1": src_r1,
        "src_r0": src_r0,
        "src_rd": src_rd,
        "src_adj_r1": src_adj_r1,
        "src_adj_r0": src_adj_r0,
        "src_adj_rd": src_adj_rd,
        "iosw_r1": iosw_r1,
        "iosw_r0": iosw_r0,
        "iosw_rd": iosw_rd,
        "or_r1": or_r1,
        "or_r0": or_r0,
        "or_rd": or_rd,
        "dr_r1": dr_r1,
        "dr_r0": dr_r0,
        "dr_rd": dr_rd,
    }


def _bootstrap_ci(values: list[float]) -> tuple[list[float] | None, float | None]:
    if len(values) < 5:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    se = float(np.std(arr, ddof=1))
    return [round(float(lo), 6), round(float(hi), 6)], round(se, 6)


def analyze_transportability(
    protocol: dict,
    *,
    source_rows: list[dict] | None = None,
    target_rows: list[dict] | None = None,
    source_csv: Path | str | None = None,
    target_csv: Path | str | None = None,
) -> dict:
    """Run overlap/positivity diagnostics, Kish ESS/weight gates, and side-by-side IOSW/OR/DR estimation."""
    validate_transportability_protocol(protocol)
    fixture_meta: dict | None = None

    if source_csv is not None or target_csv is not None:
        if source_csv is None or target_csv is None:
            raise ContractError(
                "INVALID_TRANSPORTABILITY_COHORT",
                "Both source and target synthetic cohort CSVs must be provided together",
            )
        src_clean, tgt_clean = read_transportability_cohorts(source_csv, target_csv, protocol)
    elif source_rows is not None or target_rows is not None:
        if source_rows is None or target_rows is None:
            raise ContractError(
                "INVALID_TRANSPORTABILITY_COHORT",
                "Both source_rows and target_rows must be provided together",
            )
        src_clean, tgt_clean = _validate_in_memory_rows(source_rows, target_rows, protocol)
    else:
        src_clean, tgt_clean, fixture_meta = generate_synthetic_transportability_cohorts(protocol)

    n1 = len(src_clean)
    n0 = len(tgt_clean)
    A_src = np.array([int(r["treatment"]) for r in src_clean], dtype=np.int64)
    Y_src = np.array([int(r["outcome"]) for r in src_clean], dtype=np.int64)
    n1_a1 = int(np.sum(A_src == 1))
    n1_a0 = int(np.sum(A_src == 0))
    if n1_a1 == 0 or n1_a0 == 0:
        raise ContractError(
            "INVALID_TRANSPORTABILITY_COHORT",
            "Source synthetic cohort must contain both treated (treatment=1) and control (treatment=0) subjects",
        )

    cov_specs = protocol["effect_modifier_covariates"]
    target_sampling_design = str(protocol["target_sampling_design"])
    source_treatment_weighting = str(protocol["source_treatment_weighting"])
    min_ess_gate = float(protocol["min_ess_transport"])
    max_weight_gate = float(protocol["max_transport_weight"])

    scope_meta = _scope_metadata(target_sampling_design)
    warning_card = _dual_exchangeability_warning(target_sampling_design)

    # Step 1: Exact overlap, positivity & outcome small-cell detection BEFORE any weighting or effect estimation!
    outcome_mask_flags = _detect_outcome_small_cells(src_clean, cov_specs)
    outcome_small_any = bool(outcome_mask_flags["any_small"])
    outcome_masking_scopes = list(outcome_mask_flags["scopes"])
    suppress_transported_rd = bool(outcome_mask_flags["suppress_transported_rd"])
    missing_subgroups, overlap_diag, masking_info = _check_overlap_and_positivity(
        src_clean,
        tgt_clean,
        cov_specs,
        outcome_small_any=outcome_small_any,
        outcome_masking_scopes=outcome_masking_scopes,
    )
    src_masked = masking_info["source_masked"]
    tgt_masked = masking_info["target_masked"]
    any_small_masked = masking_info["applied"]

    base_diagnostics = {
        "data_mode": "synthetic_only",
        "outcome_horizon_days": float(protocol["outcome_horizon_days"]),
        "sample_sizes": {
            "source_n": COMPLEMENTARY_MASK if src_masked else n1,
            "source_treated_n": COMPLEMENTARY_MASK if src_masked else n1_a1,
            "source_control_n": COMPLEMENTARY_MASK if src_masked else n1_a0,
            "target_n": COMPLEMENTARY_MASK if tgt_masked else n0,
        },
        "small_cell_masking": masking_info,
        "protocol_gates": {
            "min_ess_transport": min_ess_gate,
            "max_transport_weight": max_weight_gate,
            "target_sampling_design": target_sampling_design,
            "source_treatment_weighting": source_treatment_weighting,
        },
        **scope_meta,
        "dual_exchangeability_warning": warning_card,
        "auto_trimming_applied": False,
        "missing_reference_subgroups": missing_subgroups,
        "overlap_diagnostics": overlap_diag,
    }

    if missing_subgroups:
        labels = ", ".join(item["label"] for item in missing_subgroups[:5])
        gate_failures = [
            {
                "code": "TRANSPORT_POSITIVITY_VIOLATION",
                "detail": (
                    f"目标样本存在 {len(missing_subgroups)} 个源样本零参照亚群（{labels}）；"
                    "按零重叠硬阻断规则停止输出任何外推估计，绝不自动裁切目标人群。"
                ),
            }
        ]
        diagnostics = _safe_public(
            {
                **base_diagnostics,
                "status": "blocked",
                "gate_status": "blocked",
                "error_code": "TRANSPORT_POSITIVITY_VIOLATION",
                "positivity_ok": False,
                "ess_gate_ok": None,
                "weight_gate_ok": None,
                "transported_estimates_emitted": False,
                "weight_diagnostics": None,
                "covariate_balance": [],
                "gate_failures": gate_failures,
            }
        )
        exc = GateBlockedError(
            "TRANSPORT_POSITIVITY_VIOLATION",
            gate_failures[0]["detail"],
            gate_failures=gate_failures,
        )
        exc.diagnostics = diagnostics
        raise exc

    # Step 2: Fit sampling model, evaluate positivity / ESS_transport / max weight gates.
    X_src, X_tgt, feature_names = _build_design_matrices(src_clean, tgt_clean, cov_specs)
    point = _compute_point_estimates(
        X_src,
        A_src,
        Y_src,
        X_tgt,
        source_treatment_weighting=source_treatment_weighting,
    )
    if point is None:
        gate_failures = [
            {
                "code": "TRANSPORT_POSITIVITY_VIOLATION",
                "detail": "多维协变量空间出现抽样或源治疗倾向近完全分离（正性支持违背），停止输出外推估计。",
            }
        ]
        diagnostics = _safe_public(
            {
                **base_diagnostics,
                "status": "blocked",
                "gate_status": "blocked",
                "error_code": "TRANSPORT_POSITIVITY_VIOLATION",
                "positivity_ok": False,
                "ess_gate_ok": None,
                "weight_gate_ok": None,
                "transported_estimates_emitted": False,
                "weight_diagnostics": None,
                "covariate_balance": [],
                "gate_failures": gate_failures,
            }
        )
        exc = GateBlockedError(
            "TRANSPORT_POSITIVITY_VIOLATION",
            gate_failures[0]["detail"],
            gate_failures=gate_failures,
        )
        exc.diagnostics = diagnostics
        raise exc

    w_iosw = point["w_iosw"]
    raw_odds_w = point["raw_odds_w"]
    ess_transport = float(kish_ess(w_iosw))
    ess_ratio = ess_transport / n1
    max_w = float(np.max(w_iosw))
    min_w = float(np.min(w_iosw))
    mean_w = float(np.mean(w_iosw))
    q95_w, q99_w = (float(v) for v in np.quantile(w_iosw, [0.95, 0.99]))

    # Compute mean IOSW weight per stratum for discrete covariates (transparently exposes Example B w(0), w(1)).
    stratum_weights: dict[str, dict[str, float]] = {}
    for spec in cov_specs:
        if spec["type"] in ("binary", "categorical"):
            cname = spec["name"]
            lvl_map: dict[str, list[float]] = {}
            for r, wval in zip(src_clean, w_iosw):
                lvl_map.setdefault(_canonical_level(r[cname]), []).append(float(wval))
            stratum_weights[cname] = {lvl: round(float(np.mean(vals)), 6) for lvl, vals in sorted(lvl_map.items())}

    if any_small_masked:
        weight_diag = {
            "small_cell_masked": True,
            "ess_transport": None,
            "ess_transport_ratio": None,
            "min_ess_transport_threshold": min_ess_gate,
            "max_transport_weight_observed": None,
            "raw_odds_weight_max": None,
            "max_transport_weight_threshold": max_weight_gate,
            "min_transport_weight_observed": None,
            "mean_transport_weight": None,
            "p95_transport_weight": None,
            "p99_transport_weight": None,
            "min_sampling_propensity_source": None,
            "max_sampling_propensity_source": None,
            "min_source_treatment_propensity": None,
            "max_source_treatment_propensity": None,
            "stratum_weights": {cname: {lvl: None for lvl in smap} for cname, smap in stratum_weights.items()},
        }
    else:
        weight_diag = {
            "small_cell_masked": False,
            "ess_transport": round(ess_transport, 6),
            "ess_transport_ratio": round(ess_ratio, 6),
            "min_ess_transport_threshold": min_ess_gate,
            "max_transport_weight_observed": round(max_w, 6),
            "raw_odds_weight_max": round(float(np.max(raw_odds_w)), 6),
            "max_transport_weight_threshold": max_weight_gate,
            "min_transport_weight_observed": round(min_w, 6),
            "mean_transport_weight": round(mean_w, 6),
            "p95_transport_weight": round(q95_w, 6),
            "p99_transport_weight": round(q99_w, 6),
            "min_sampling_propensity_source": round(float(np.min(point["p_s_src"])), 8),
            "max_sampling_propensity_source": round(float(np.max(point["p_s_src"])), 8),
            "min_source_treatment_propensity": round(float(np.min(point["e_hat"])), 8),
            "max_source_treatment_propensity": round(float(np.max(point["e_hat"])), 8),
            "stratum_weights": stratum_weights,
        }
    covariate_balance = _compute_source_target_smd(X_src, X_tgt, w_iosw, feature_names)
    if any_small_masked:
        for row in covariate_balance:
            row["small_cell_masked"] = True
            if src_masked:
                row["source_unweighted_mean"] = None
            if tgt_masked:
                row["target_mean"] = None
            row["source_iosw_weighted_mean"] = None
            row["abs_smd_unweighted"] = None
            row["abs_smd_iosw_weighted"] = None

    gate_failures: list[dict] = []
    ess_ok = ess_transport >= min_ess_gate
    weight_ok = max_w <= max_weight_gate
    if not ess_ok:
        detail = (
            f"Kish ESS_transport 低于协议预设下限 min_ess_transport={min_ess_gate:.3f}（存在 <5 小单元格，精确值已遮蔽）"
            if any_small_masked
            else f"Kish ESS_transport={ess_transport:.3f} 低于协议预设下限 min_ess_transport={min_ess_gate:.3f}"
        )
        gate_failures.append({"code": "TRANSPORT_ESS_BELOW_MIN", "detail": detail})
    if not weight_ok:
        detail = (
            f"最大迁移权重超过协议预设上限 max_transport_weight={max_weight_gate:.6f}（存在 <5 小单元格，精确值已遮蔽）"
            if any_small_masked
            else f"最大迁移权重 max(w_IOSW)={max_w:.6f} 超过协议预设上限 max_transport_weight={max_weight_gate:.6f}"
        )
        gate_failures.append({"code": "TRANSPORT_WEIGHT_EXCEEDS_MAX", "detail": detail})

    if gate_failures:
        diagnostics = _safe_public(
            {
                **base_diagnostics,
                "status": "blocked",
                "gate_status": "blocked",
                "error_code": "TRANSPORT_ESS_OR_WEIGHT_BLOCKED",
                "positivity_ok": True,
                "ess_gate_ok": ess_ok,
                "weight_gate_ok": weight_ok,
                "transported_estimates_emitted": False,
                "weight_diagnostics": weight_diag,
                "covariate_balance": covariate_balance,
                "gate_failures": gate_failures,
            }
        )
        exc = GateBlockedError(
            "TRANSPORT_ESS_OR_WEIGHT_BLOCKED",
            "; ".join(item["detail"] for item in gate_failures),
            gate_failures=gate_failures,
        )
        exc.diagnostics = diagnostics
        raise exc

    # Step 3: Deterministic stratified-by-S bootstrap for 95% CIs across Source, IOSW, OR, and DR.
    boot_n = int(protocol["bootstrap_iterations"])
    boot_rng = np.random.default_rng((int(protocol["seed"]) + 104729) % (2**32))
    boot_src: list[float] = []
    boot_iosw: list[float] = []
    boot_or: list[float] = []
    boot_dr: list[float] = []
    for b_idx in range(boot_n):
        if b_idx % 25 == 0:
            check_synthetic_execution_guard()
        idx1 = boot_rng.integers(0, n1, size=n1)
        idx0 = boot_rng.integers(0, n0, size=n0)
        b_pt = _compute_point_estimates(
            X_src[idx1],
            A_src[idx1],
            Y_src[idx1],
            X_tgt[idx0],
            source_treatment_weighting=source_treatment_weighting,
        )
        if b_pt is None:
            continue
        boot_src.append(b_pt["src_rd"])
        boot_iosw.append(b_pt["iosw_rd"])
        boot_or.append(b_pt["or_rd"])
        boot_dr.append(b_pt["dr_rd"])

    ci_src, se_src = _bootstrap_ci(boot_src)
    ci_iosw, se_iosw = _bootstrap_ci(boot_iosw)
    ci_or, se_or = _bootstrap_ci(boot_or)
    ci_dr, se_dr = _bootstrap_ci(boot_dr)

    diagnostics = {
        **base_diagnostics,
        "status": "passed",
        "gate_status": "passed",
        "error_code": None,
        "positivity_ok": True,
        "ess_gate_ok": True,
        "weight_gate_ok": True,
        "transported_estimates_emitted": True,
        "weight_diagnostics": weight_diag,
        "covariate_balance": covariate_balance,
        "gate_failures": [],
    }

    source_summary = {
        "estimator_id": "source_crude",
        "label": "源样本粗对比（S=1 原样本）",
        "outcome_small_cell_masked": outcome_small_any,
        "crude_risk_treated": None if outcome_small_any else round(point["src_r1"], 6),
        "crude_risk_control": None if outcome_small_any else round(point["src_r0"], 6),
        "crude_rd": None if outcome_small_any else round(point["src_rd"], 6),
        "crude_rr": None
        if outcome_small_any
        else (
            round(_safe_rr(point["src_r1"], point["src_r0"]), 6)
            if _safe_rr(point["src_r1"], point["src_r0"]) is not None
            else None
        ),
        "ci_95_crude_rd": None if outcome_small_any else ci_src,
        "se_crude_rd": None if outcome_small_any else se_src,
        "adjusted_or_risk_treated": None if outcome_small_any else round(point["src_adj_r1"], 6),
        "adjusted_or_risk_control": None if outcome_small_any else round(point["src_adj_r0"], 6),
        "adjusted_or_rd": None if outcome_small_any else round(point["src_adj_rd"], 6),
        "adjusted_or_rr": None
        if outcome_small_any
        else (
            round(_safe_rr(point["src_adj_r1"], point["src_adj_r0"]), 6)
            if _safe_rr(point["src_adj_r1"], point["src_adj_r0"]) is not None
            else None
        ),
    }

    scope_tag = scope_meta["estimand_scope_label"]
    iosw_label = (
        f"IOSW 逆抽样比值加权（{scope_tag}）"
        if source_treatment_weighting == "none"
        else f"IOSW×IPTW 联合加权（{scope_tag}）"
    )
    est_iosw = {
        "estimator_id": "iosw",
        "label": iosw_label,
        "weighting_scheme": "pure_iosw" if source_treatment_weighting == "none" else "iosw_x_iptw",
        "outcome_small_cell_masked": outcome_small_any,
        "risk_treated": None if outcome_small_any else round(point["iosw_r1"], 6),
        "risk_control": None if outcome_small_any else round(point["iosw_r0"], 6),
        "rd": None if suppress_transported_rd else round(point["iosw_rd"], 6),
        "rr": None
        if outcome_small_any
        else (
            round(_safe_rr(point["iosw_r1"], point["iosw_r0"]), 6)
            if _safe_rr(point["iosw_r1"], point["iosw_r0"]) is not None
            else None
        ),
        "ci_95_rd": None if suppress_transported_rd else ci_iosw,
        "se_rd": None if suppress_transported_rd else se_iosw,
    }
    est_or = {
        "estimator_id": "or",
        "label": f"OR 结果回归标准化（{scope_tag}）",
        "outcome_small_cell_masked": outcome_small_any,
        "risk_treated": None if outcome_small_any else round(point["or_r1"], 6),
        "risk_control": None if outcome_small_any else round(point["or_r0"], 6),
        "rd": None if suppress_transported_rd else round(point["or_rd"], 6),
        "rr": None
        if outcome_small_any
        else (
            round(_safe_rr(point["or_r1"], point["or_r0"]), 6)
            if _safe_rr(point["or_r1"], point["or_r0"]) is not None
            else None
        ),
        "ci_95_rd": None if suppress_transported_rd else ci_or,
        "se_rd": None if suppress_transported_rd else se_or,
    }
    est_dr = {
        "estimator_id": "dr",
        "label": f"DR 双重稳健增广 IOSW（{scope_tag}）",
        "outcome_small_cell_masked": outcome_small_any,
        "risk_treated": None if outcome_small_any else round(point["dr_r1"], 6),
        "risk_control": None if outcome_small_any else round(point["dr_r0"], 6),
        "rd": None if suppress_transported_rd else round(point["dr_rd"], 6),
        "rr": None
        if outcome_small_any
        else (
            round(_safe_rr(point["dr_r1"], point["dr_r0"]), 6)
            if _safe_rr(point["dr_r1"], point["dr_r0"]) is not None
            else None
        ),
        "ci_95_rd": None if suppress_transported_rd else ci_dr,
        "se_rd": None if suppress_transported_rd else se_dr,
    }

    rds = [point["iosw_rd"], point["or_rd"], point["dr_rd"]]
    max_div = None if suppress_transported_rd else float(max(rds) - min(rds))
    side_by_side = [
        {
            "estimator_id": "source_crude",
            "label": source_summary["label"],
            "scope": "source_sample",
            "outcome_small_cell_masked": outcome_small_any,
            "risk_treated": source_summary["crude_risk_treated"],
            "risk_control": source_summary["crude_risk_control"],
            "rd": source_summary["crude_rd"],
            "rr": source_summary["crude_rr"],
            "ci_95_rd": source_summary["ci_95_crude_rd"],
        },
        {
            "estimator_id": "iosw",
            "label": est_iosw["label"],
            "scope": scope_tag,
            "outcome_small_cell_masked": outcome_small_any,
            "risk_treated": est_iosw["risk_treated"],
            "risk_control": est_iosw["risk_control"],
            "rd": est_iosw["rd"],
            "rr": est_iosw["rr"],
            "ci_95_rd": est_iosw["ci_95_rd"],
        },
        {
            "estimator_id": "or",
            "label": est_or["label"],
            "scope": scope_tag,
            "outcome_small_cell_masked": outcome_small_any,
            "risk_treated": est_or["risk_treated"],
            "risk_control": est_or["risk_control"],
            "rd": est_or["rd"],
            "rr": est_or["rr"],
            "ci_95_rd": est_or["ci_95_rd"],
        },
        {
            "estimator_id": "dr",
            "label": est_dr["label"],
            "scope": scope_tag,
            "outcome_small_cell_masked": outcome_small_any,
            "risk_treated": est_dr["risk_treated"],
            "risk_control": est_dr["risk_control"],
            "rd": est_dr["rd"],
            "rr": est_dr["rr"],
            "ci_95_rd": est_dr["ci_95_rd"],
        },
    ]

    fixture_ref = None
    if fixture_meta is not None:
        tgt_truth = fixture_meta.get("target_theoretical_rd")
        fixture_ref = {
            **fixture_meta,
            "iosw_error_vs_target_truth": (
                None if (suppress_transported_rd or tgt_truth is None) else round(point["iosw_rd"] - tgt_truth, 6)
            ),
            "or_error_vs_target_truth": (
                None if (suppress_transported_rd or tgt_truth is None) else round(point["or_rd"] - tgt_truth, 6)
            ),
            "dr_error_vs_target_truth": (
                None if (suppress_transported_rd or tgt_truth is None) else round(point["dr_rd"] - tgt_truth, 6)
            ),
        }

    result = {
        "status": "passed",
        "gate_status": "passed",
        "data_mode": "synthetic_only",
        "outcome_horizon_days": float(protocol["outcome_horizon_days"]),
        **scope_meta,
        "source_treatment_weighting": source_treatment_weighting,
        "dual_exchangeability_warning": warning_card,
        "diagnostics": diagnostics,
        "source_sample": source_summary,
        "estimators": {
            "iosw": est_iosw,
            "or": est_or,
            "dr": est_dr,
        },
        "side_by_side_comparison": side_by_side,
        "estimator_agreement": {
            "max_abs_rd_divergence": None if max_div is None else round(max_div, 6),
            "bootstrap_iterations_requested": boot_n,
            "valid_bootstrap_draws": len(boot_iosw),
            "interpretation_note": (
                "IOSW、OR 与 DR 三估计并排接近仅表明给定已测基线协变量 X 下的模型设定内部一致性，"
                "绝不排除未测效应修饰因子或源观察性 TTE 的残余混杂。"
            ),
        },
        "fixture_reference": fixture_ref,
        "references": list(METHODOLOGY_REFERENCES),
    }
    return _safe_public(result)


def render_transportability_svg(result: dict) -> str:
    """Render deterministic hex-only forest/dot comparison SVG for Source, IOSW, OR, and DR."""
    _safe_public(result)
    rows = result["side_by_side_comparison"]
    scope_label = str(result["estimand_scope_label"])
    vals: list[float] = [0.0]
    for row in rows:
        if row.get("rd") is not None:
            vals.append(float(row["rd"]))
        if isinstance(row.get("ci_95_rd"), list) and len(row["ci_95_rd"]) == 2:
            vals.extend([float(row["ci_95_rd"][0]), float(row["ci_95_rd"][1])])
    lo_val = min(vals)
    hi_val = max(vals)
    span = max(hi_val - lo_val, 0.05)
    x_min = lo_val - 0.15 * span
    x_max = hi_val + 0.15 * span

    width = 760
    height = 240
    plot_left = 290
    plot_right = 660
    plot_w = plot_right - plot_left

    def _x(v: float) -> float:
        return plot_left + ((v - x_min) / (x_max - x_min)) * plot_w

    colors = {
        "source_crude": "#5b6472",
        "iosw": "#1d4ed8",
        "or": "#0f766e",
        "dr": "#7c3aed",
    }
    all_rd_masked = all(row.get("rd") is None for row in rows)
    subtitle_txt = (
        "因存在 1–4 结局小单元格，全部风险差 RD 与 95% 区间已遮蔽以防线性方程反推"
        if all_rd_masked
        else "Risk Difference (RD) 与 95% Bootstrap 区间；虚线为 RD=0 零效应参照"
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="16" y="24" fill="#172334" font-size="14" font-weight="bold">EmulatRx 合成可迁移性并排对比（{html.escape(scope_label)}）</text>',
        f'<text x="16" y="42" fill="#4b5563" font-size="11">{subtitle_txt}</text>',
    ]
    x_zero = _x(0.0)
    parts.append(
        f'<line x1="{x_zero:.2f}" y1="56" x2="{x_zero:.2f}" y2="196" stroke="#9ca3af" stroke-width="1" stroke-dasharray="4,3"/>'
    )
    for idx, row in enumerate(rows):
        y = 78 + idx * 34
        color = colors.get(row["estimator_id"], "#172334")
        parts.append(
            f'<text x="16" y="{y + 4}" fill="#172334" font-size="11">{html.escape(str(row["label"]))}</text>'
        )
        if row.get("rd") is None:
            parts.append(
                f'<text x="670" y="{y + 4}" fill="#6b7280" font-size="11">已遮蔽(&lt;5)</text>'
            )
            continue
        rd_val = float(row["rd"])
        cx = _x(rd_val)
        ci = row.get("ci_95_rd")
        if isinstance(ci, list) and len(ci) == 2:
            x_lo = _x(float(ci[0]))
            x_hi = _x(float(ci[1]))
            parts.append(
                f'<line x1="{x_lo:.2f}" y1="{y}" x2="{x_hi:.2f}" y2="{y}" stroke="{color}" stroke-width="2"/>'
            )
            parts.append(f'<line x1="{x_lo:.2f}" y1="{y - 5}" x2="{x_lo:.2f}" y2="{y + 5}" stroke="{color}" stroke-width="2"/>')
            parts.append(f'<line x1="{x_hi:.2f}" y1="{y - 5}" x2="{x_hi:.2f}" y2="{y + 5}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<circle cx="{cx:.2f}" cy="{y}" r="5" fill="{color}"/>')
        parts.append(f'<text x="670" y="{y + 4}" fill="#172334" font-size="11">{rd_val:+.4f}</text>')

    parts.append(f'<line x1="{plot_left}" y1="198" x2="{plot_right}" y2="198" stroke="#374151" stroke-width="1"/>')
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tick_v = x_min + frac * (x_max - x_min)
        tx = _x(tick_v)
        parts.append(f'<line x1="{tx:.2f}" y1="198" x2="{tx:.2f}" y2="203" stroke="#374151" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.2f}" y="217" text-anchor="middle" fill="#4b5563" font-size="10">{tick_v:+.3f}</text>')
    parts.append("</svg>\n")
    return _safe_public("".join(parts))


def _fmt_masked_count(value: object) -> str:
    if value == COMPLEMENTARY_MASK:
        return "已互补遮蔽"
    if value == SMALL_CELL_MASK:
        return "&lt;5"
    return html.escape(str(value))


def _fmt_masked_prop(value: object, digits: int = 3) -> str:
    if value is None:
        return "已遮蔽"
    return f"{float(value):.{digits}f}"


def _fmt_masked_float(value: object, digits: int = 4) -> str:
    if value is None:
        return "已遮蔽"
    return f"{float(value):.{digits}f}"


def render_transportability_report(result: dict | None, diagnostics: dict | None = None) -> str:
    """Render standalone offline zero-CDN Chinese HTML report (passed or fail-closed blocked)."""
    if result is None and diagnostics is None:
        raise ValueError("result or diagnostics required")
    diag = diagnostics if diagnostics is not None else result["diagnostics"]
    _safe_public(diag)
    if result is not None:
        _safe_public(result)

    warning = diag["dual_exchangeability_warning"]
    scope_label = str(diag["estimand_scope_label"])
    sampling_design = str(diag["target_sampling_design"])
    sampling_notice = str(diag["sampling_design_notice"])
    sizes = diag["sample_sizes"]
    gates = diag["protocol_gates"]
    mask_meta = diag.get("small_cell_masking") or {"applied": False}

    red_box = (
        '<section id="dual-exchangeability-warning" style="border:2px solid #b91c1c;background:#fef2f2;color:#7f1d1d;padding:14px 16px;margin:16px 0;border-radius:6px">'
        f'<h2 style="margin-top:0;color:#991b1b">{html.escape(warning["title"])}</h2>'
        f'<p><strong>1.</strong> {html.escape(warning["layer_1_internal_exchangeability"])}</p>'
        f'<p><strong>2.</strong> {html.escape(warning["layer_2_conditional_transportability"])}</p>'
        f'<p><strong>3.</strong> {html.escape(warning["synthetic_arithmetic_boundary"])}</p>'
        "</section>"
    )

    scope_banner = (
        '<section id="sampling-scope" style="border:1px solid #cbd5e1;background:#f8fafc;padding:12px 16px;margin:14px 0;border-radius:6px">'
        f'<p style="margin:0"><strong>口径标签：</strong><code>{html.escape(scope_label)}</code>'
        f' ｜ <strong>目标抽样设计：</strong><code>{html.escape(sampling_design)}</code>'
        f' ｜ <strong>源治疗加权：</strong><code>{html.escape(str(gates["source_treatment_weighting"]))}</code></p>'
        f'<p style="margin:6px 0 0 0">{html.escape(sampling_notice)}</p>'
        "</section>"
    )

    # Overlap & subgroup support section (always present!)
    overlap = diag["overlap_diagnostics"]
    overlap_rows_html: list[str] = []
    for cname, strata in sorted(overlap.get("strata_by_covariate", {}).items()):
        for st in strata:
            badge = "通过" if st["overlap_ok"] else "阻断（缺少源参照）"
            overlap_rows_html.append(
                "<tr>"
                f"<td>{html.escape(cname)}={html.escape(str(st['level']))}</td>"
                f"<td>{_fmt_masked_count(st['source_n'])} ({_fmt_masked_prop(st['source_proportion'])}; A=1:{_fmt_masked_count(st['source_treated_n'])}, A=0:{_fmt_masked_count(st['source_control_n'])})</td>"
                f"<td>{_fmt_masked_count(st['target_n'])} ({_fmt_masked_prop(st['target_proportion'])})</td>"
                f"<td>{html.escape(badge)}</td>"
                "</tr>"
            )
    for cname, cinfo in sorted(overlap.get("continuous_support", {}).items()):
        badge = "通过" if cinfo["overlap_ok"] else "阻断（越出源支撑区间）"
        overlap_rows_html.append(
            "<tr>"
            f"<td>{html.escape(cname)}（连续）</td>"
            f"<td>[{cinfo['source_range'][0]}, {cinfo['source_range'][1]}]</td>"
            f"<td>[{cinfo['target_range'][0]}, {cinfo['target_range'][1]}]（越界 {_fmt_masked_count(cinfo['target_outside_source_n'])} 人）</td>"
            f"<td>{html.escape(badge)}</td>"
            "</tr>"
        )
    mask_reason = mask_meta.get("reason") or (
        "存在 1–4 人的非零协变量、治疗臂或二分类结局（事件/非事件）单元格，已对主单元格（<5）、互补单元格及可反推的样本总数、分层父计数、比例、权重明细与结局风险/RD 同步遮蔽；精确零值（0）保留用于零重叠门禁说明。"
    )
    mask_notice_html = (
        f"<p><strong>小单元格保护：</strong>{html.escape(str(mask_reason))}</p>"
        if mask_meta.get("applied")
        else ""
    )
    overlap_section = (
        '<section id="overlap-diagnostics"><h2>源–目标协变量正性重叠诊断</h2>'
        f"<p>源样本 S=1（N={_fmt_masked_count(sizes['source_n'])}，A=1:{_fmt_masked_count(sizes['source_treated_n'])}，A=0:{_fmt_masked_count(sizes['source_control_n'])}）"
        f" vs 目标样本 S=0（N={_fmt_masked_count(sizes['target_n'])}）；协议门禁："
        f"<code>min_ess_transport={gates['min_ess_transport']:g}</code>，"
        f"<code>max_transport_weight={gates['max_transport_weight']:g}</code>。</p>"
        f"{mask_notice_html}"
        "<table><thead><tr><th>协变量 / 亚群</th><th>源样本 S=1 分布</th><th>目标样本 S=0 分布</th><th>重叠状态</th></tr></thead>"
        f"<tbody>{''.join(overlap_rows_html)}</tbody></table></section>"
    )

    if result is None:
        # Fail-closed blocked report: ZERO transported point estimates!
        err_code = html.escape(str(diag.get("error_code") or "TRANSPORT_GATE_BLOCKED"))
        failures_li = "".join(
            f"<li><code>{html.escape(str(f['code']))}</code>：{html.escape(str(f['detail']))}</li>"
            for f in diag.get("gate_failures", [])
        )
        missing_list = diag.get("missing_reference_subgroups") or []
        missing_html = ""
        if missing_list:
            m_rows = "".join(
                "<tr>"
                f"<td><code>{html.escape(str(m['label']))}</code></td>"
                f"<td>{html.escape(str(m['scope']))}</td>"
                f"<td>{_fmt_masked_count(m['target_n'])} ({_fmt_masked_prop(m['target_proportion'])})</td>"
                f"<td>{_fmt_masked_count(m['source_n'])} (A=1:{_fmt_masked_count(m['source_treated_n'])}, A=0:{_fmt_masked_count(m['source_control_n'])})</td>"
                f"<td><code>{html.escape(str(m['reason']))}</code></td>"
                "</tr>"
                for m in missing_list
            )
            missing_html = (
                "<h3>缺少源队列参照的目标人群清单（严禁自动裁切）</h3>"
                "<table><thead><tr><th>目标亚群</th><th>维度</th><th>目标样本人数</th><th>源样本人数</th><th>阻断原因</th></tr></thead>"
                f"<tbody>{m_rows}</tbody></table>"
            )
        wdiag = diag.get("weight_diagnostics")
        weight_block = ""
        if isinstance(wdiag, dict):
            if wdiag.get("small_cell_masked"):
                weight_block = (
                    "<h3>权重与有效样本量诊断</h3>"
                    f"<p>Kish <code>ESS_transport</code> 与 <code>max(w_IOSW)</code> 精确值因小单元格保护已遮蔽（协议下限 {wdiag['min_ess_transport_threshold']:g}；上限 {wdiag['max_transport_weight_threshold']:g}）。</p>"
                )
            else:
                weight_block = (
                    "<h3>权重与有效样本量诊断</h3>"
                    f"<p>Kish <code>ESS_transport = {wdiag['ess_transport']:.3f}</code>（协议下限 {wdiag['min_ess_transport_threshold']:g}）；"
                    f"<code>max(w_IOSW) = {wdiag['max_transport_weight_observed']:.6f}</code>（协议上限 {wdiag['max_transport_weight_threshold']:g}）。</p>"
                )
        main_section = (
            '<section id="transport-blocked" style="border:2px solid #dc2626;background:#fff5f5;padding:14px 16px;margin:16px 0;border-radius:6px">'
            f'<h2 style="color:#991b1b">可迁移性门禁阻断（<code>{err_code}</code> · exit 3）</h2>'
            "<p>门禁未通过，已停止输出任何外推效应点估计（未生成估计 JSON 与对比图），且未执行自动裁切。</p>"
            f"<ul>{failures_li}</ul>"
            f"{missing_html}{weight_block}"
            "</section>"
        )
    else:
        wdiag = diag["weight_diagnostics"]
        est_rows_html = []
        for row in result["side_by_side_comparison"]:
            masked_outcome = bool(row.get("outcome_small_cell_masked"))
            r1_txt = (
                f"{row['risk_treated']:.4f}"
                if row.get("risk_treated") is not None
                else ("已遮蔽 (&lt;5 结局单元)" if masked_outcome else "—")
            )
            r0_txt = (
                f"{row['risk_control']:.4f}"
                if row.get("risk_control") is not None
                else ("已遮蔽 (&lt;5 结局单元)" if masked_outcome else "—")
            )
            rd_txt = (
                f"<strong>{row['rd']:+.6f}</strong>"
                if row.get("rd") is not None
                else ("已遮蔽 (&lt;5 结局单元)" if masked_outcome else "—")
            )
            ci_txt = (
                f"[{row['ci_95_rd'][0]:+.4f}, {row['ci_95_rd'][1]:+.4f}]"
                if isinstance(row.get("ci_95_rd"), list)
                else ("已遮蔽" if (masked_outcome and row.get("rd") is None) else "—")
            )
            rr_txt = (
                f"{row['rr']:.4f}"
                if row.get("rr") is not None
                else ("已遮蔽" if masked_outcome else "—")
            )
            est_rows_html.append(
                "<tr>"
                f"<td>{html.escape(str(row['label']))}</td>"
                f"<td>{r1_txt}</td>"
                f"<td>{r0_txt}</td>"
                f"<td>{rd_txt}</td>"
                f"<td>{ci_txt}</td>"
                f"<td>{rr_txt}</td>"
                "</tr>"
            )
        smd_rows_html = "".join(
            "<tr>"
            f"<td><code>{html.escape(str(r['feature']))}</code></td>"
            f"<td>{_fmt_masked_float(r['source_unweighted_mean'])}</td>"
            f"<td>{_fmt_masked_float(r['source_iosw_weighted_mean'])}</td>"
            f"<td>{_fmt_masked_float(r['target_mean'])}</td>"
            f"<td>{_fmt_masked_float(r['abs_smd_unweighted'])}</td>"
            f"<td>{_fmt_masked_float(r['abs_smd_iosw_weighted'])}</td>"
            "</tr>"
            for r in diag.get("covariate_balance", [])
        )
        stratum_w_parts = []
        for cname, smap in sorted(wdiag.get("stratum_weights", {}).items()):
            pairs = "，".join(
                f"{cname}={k}: {'已遮蔽' if v is None else f'{v:.6f}'}" for k, v in sorted(smap.items())
            )
            stratum_w_parts.append(pairs)
        stratum_w_line = (
            f"<p><strong>分层 IOSW 权重：</strong>{html.escape('；'.join(stratum_w_parts))}</p>"
            if stratum_w_parts
            else ""
        )
        div_val = result["estimator_agreement"]["max_abs_rd_divergence"]
        div_txt = "已遮蔽" if div_val is None else f"<code>{div_val:.6f}</code>"
        if wdiag.get("small_cell_masked"):
            weight_summary_p = (
                f"<p>Kish <code>ESS_transport</code> 与 <code>max(w_IOSW)</code> 均已通过协议门禁（&ge; {wdiag['min_ess_transport_threshold']:g} / &le; {wdiag['max_transport_weight_threshold']:g}；因存在 &lt;5 小单元格，精确权重与 ESS 数值已遮蔽）；"
                f"三外推估计器最大 RD 差异 {div_txt}。</p>"
            )
        else:
            weight_summary_p = (
                f"<p>Kish <code>ESS_transport = {wdiag['ess_transport']:.3f}</code>（占比 {wdiag['ess_transport_ratio']:.3f}，门禁 &ge; {wdiag['min_ess_transport_threshold']:g}）；"
                f"<code>max(w_IOSW) = {wdiag['max_transport_weight_observed']:.6f}</code>（门禁 &le; {wdiag['max_transport_weight_threshold']:g}）；"
                f"三外推估计器最大 RD 差异 {div_txt}。</p>"
            )
        svg_markup = render_transportability_svg(result)
        main_section = (
            '<section id="transport-estimates">'
            f'<h2>四估计并排对照（{html.escape(scope_label)}）</h2>'
            f"{weight_summary_p}"
            f"{stratum_w_line}"
            "<table><thead><tr><th>估计器</th><th>治疗组风险</th><th>对照组风险</th><th>风险差 RD</th><th>95% Bootstrap CI</th><th>风险比 RR</th></tr></thead>"
            f"<tbody>{''.join(est_rows_html)}</tbody></table>"
            f"<figure>{svg_markup}<figcaption>并排展示原源样本粗对比与 IOSW、OR、DR 三种估计器（口径：{html.escape(scope_label)}）。</figcaption></figure>"
            "<h3>源–目标协变量分布均衡（加权前 vs IOSW 加权后）</h3>"
            "<table><thead><tr><th>协变量特征</th><th>源样本均值（加权前）</th><th>源样本均值（IOSW 后）</th><th>目标样本均值</th><th>加权前 |SMD|</th><th>IOSW 后 |SMD|</th></tr></thead>"
            f"<tbody>{smd_rows_html}</tbody></table>"
            f"<p>{html.escape(result['estimator_agreement']['interpretation_note'])}</p>"
            "</section>"
        )

    refs_html = "".join(
        f"<li>[{html.escape(r['id'])}] {html.escape(r['citation'])} DOI: <code>{html.escape(r['doi'])}</code>; PMID: <code>{html.escape(r['pmid'])}</code>.</li>"
        for r in METHODOLOGY_REFERENCES
    )
    document = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        f"<title>EmulatRx · 合成目标人群可迁移性报告（{html.escape(scope_label)}）</title>"
        "<style>"
        "body{font:15px/1.6 -apple-system,BlinkMacSystemFont,sans-serif;color:#172334;background:#f5f7f7;margin:0}"
        "main{max-width:1020px;margin:24px auto;padding:24px;background:#ffffff;border:1px solid #d7dee4;border-radius:8px}"
        "h1,h2,h3{color:#172334}table{border-collapse:collapse;width:100%;margin:12px 0}"
        "th,td{border:1px solid #cbd5e1;padding:8px 10px;text-align:left;font-size:14px}"
        "th{background:#f1f5f9}code{background:#f1f5f9;padding:1px 4px;border-radius:3px}"
        "figure{margin:18px 0;overflow:auto}figcaption{font-size:13px;color:#475569;margin-top:6px}"
        "</style></head><body><main>"
        f"<h1>EmulatRx · 纯合成可迁移性加权报告（{html.escape(scope_label)}）</h1>"
        f"{red_box}{scope_banner}{main_section}{overlap_section}"
        f'<section id="references"><h2>方法学一手文献</h2><ul>{refs_html}</ul></section>'
        "</main></body></html>\n"
    )
    return _safe_public(document)


def run_transportability(
    protocol_path: Path,
    out_dir: Path,
    *,
    source_cohort_path: Path | None = None,
    target_cohort_path: Path | None = None,
) -> dict:
    """Execute synthetic transportability CLI run with atomic Scope-A publishing (zero row-level export)."""
    assert_transportability_enabled()
    out_dir = Path(out_dir)
    check_destination(out_dir)
    raw_proto, protocol = read_strict_json(Path(protocol_path))
    validate_transportability_protocol(protocol)

    if (source_cohort_path is None) != (target_cohort_path is None):
        raise ContractError(
            "INVALID_TRANSPORTABILITY_COHORT",
            "Both --source-cohort and --target-cohort must be provided together (or both omitted to use synthetic_fixture)",
        )

    commit, code_dirty = code_provenance()
    deps = dependency_versions(("numpy", "scipy", "jsonschema"))
    proto_sha = sha256_bytes(raw_proto)

    try:
        result = analyze_transportability(
            protocol,
            source_csv=Path(source_cohort_path) if source_cohort_path is not None else None,
            target_csv=Path(target_cohort_path) if target_cohort_path is not None else None,
        )
    except GateBlockedError as exc:
        diag_bytes = json_bytes(exc.diagnostics)
        report_bytes = render_transportability_report(None, exc.diagnostics).encode("utf-8")

        def _populate_blocked(stage: Path) -> None:
            (stage / "transportability_diagnostics.json").write_bytes(diag_bytes)
            (stage / "transportability_report.html").write_bytes(report_bytes)
            output_paths = ["transportability_diagnostics.json", "transportability_report.html"]
            manifest = {
                "status": "transportability_blocked",
                "gate_status": "blocked",
                "source_mode": "synthetic_only",
                "protocol_version": PROTOCOL_VERSION,
                "protocol_sha256": proto_sha,
                "code_commit": commit,
                "code_dirty": code_dirty,
                "dependency_versions": deps,
                "output_paths": output_paths,
                "output_sha256": {name: sha256_file(stage / name) for name in output_paths},
            }
            (stage / "run_manifest.json").write_bytes(json_bytes(manifest))

        atomic_publish(out_dir, _populate_blocked)
        raise

    diag_bytes = json_bytes(result["diagnostics"])
    est_bytes = json_bytes(result)
    svg_bytes = render_transportability_svg(result).encode("utf-8")
    report_bytes = render_transportability_report(result).encode("utf-8")

    def _populate_passed(stage: Path) -> None:
        (stage / "transportability_diagnostics.json").write_bytes(diag_bytes)
        (stage / "transportability_estimates.json").write_bytes(est_bytes)
        (stage / "transportability_comparison.svg").write_bytes(svg_bytes)
        (stage / "transportability_report.html").write_bytes(report_bytes)
        output_paths = [
            "transportability_comparison.svg",
            "transportability_diagnostics.json",
            "transportability_estimates.json",
            "transportability_report.html",
        ]
        manifest = {
            "status": "transportability_passed",
            "gate_status": "passed",
            "source_mode": "synthetic_only",
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": proto_sha,
            "code_commit": commit,
            "code_dirty": code_dirty,
            "dependency_versions": deps,
            "output_paths": output_paths,
            "output_sha256": {name: sha256_file(stage / name) for name in output_paths},
        }
        (stage / "run_manifest.json").write_bytes(json_bytes(manifest))

    atomic_publish(out_dir, _populate_passed)
    return result


def transportability_command(
    protocol_path: Path,
    out_dir: Path,
    *,
    source_cohort_path: Path | None = None,
    target_cohort_path: Path | None = None,
) -> dict:
    """Importable CLI helper alias exported by ``emulatrx_tte.cli``."""
    return run_transportability(
        protocol_path,
        out_dir,
        source_cohort_path=source_cohort_path,
        target_cohort_path=target_cohort_path,
    )
