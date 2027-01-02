"""Shared error, provenance, strict JSON, and atomic directory staging helpers for emulatrx_tte."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid


PROTOCOL_VERSION = "1.0"
PACKAGE_VERSION = "0.3.0"
MAX_PROTOCOL_BYTES = 64 * 1024
MAX_SYNTH_CASES = 20000
MAX_USER_COHORT_BYTES = 25 * 1024 * 1024
MAX_USER_COHORT_ROWS = 50000
MAX_BOOTSTRAP_ITERATIONS = 5000
MAX_SEED = 2**32 - 1

SOURCE_MODE_SYNTHETIC_ONLY = "synthetic_only"
SOURCE_MODE_SIMULATED_COHORT = "simulated_cohort"
SOURCE_MODE_USER_COHORT = "user_cohort"
ALLOWED_SOURCE_MODES = frozenset(
    (
        SOURCE_MODE_SYNTHETIC_ONLY,
        SOURCE_MODE_SIMULATED_COHORT,
        SOURCE_MODE_USER_COHORT,
    )
)

PROHIBITED_CLAIMS = (
    "非真实患者数据 (not_real_patient_data: synthetic-only benchmark cohort; contains zero real-world patient records)",
    "非临床疗效证据 (not_clinical_efficacy_evidence: must never be cited or interpreted as clinical treatment efficacy or safety evidence)",
    "非因果实证证明 (not_causal_proof: observable-rule checks, propensity balance, and sensitivity E-values do not prove absence of unmeasured confounding or causal validity)",
)

SIMULATED_COHORT_CLAIMS = (
    "无数据模拟预演队列 (simulated_rehearsal_cohort: virtual cohort generated from target RCT parameters; contains zero real-world patient records)",
    "非临床疗效证据 (not_clinical_efficacy_evidence: feasibility & bias-control simulation rehearsal only; must never be cited as clinical treatment efficacy or safety evidence)",
    "非因果实证证明 (not_causal_proof: simulation recovery evaluates estimator properties under assumed DGP parameters, not absence of real-world unmeasured confounding)",
)

USER_COHORT_CAUSAL_CLAIMS = (
    "观察性自有队列分析 (observational_user_cohort_analysis: derived from user-supplied de-identified cohort mapped to target trial seven-element protocol)",
    "受观察性因果识别四大前提约束 (causal_identification_assumptions_required: valid causal interpretation requires Consistency, Conditional Exchangeability given measured baseline covariates, Positivity, and Conditional Non-Informative Censoring)",
    "非随机对照试验直接证明 (not_randomized_trial_proof: observable timestamp checks, overlap/IPTW balance, and RR_CIF E-values cannot rule out residual unmeasured confounding, pre-baseline selection bias, or measurement error)",
)

OBSERVATIONAL_CAUSAL_ASSUMPTIONS = (
    "一致性 (Consistency)：患者实际接受的治疗策略与目标试验方案所定义的暴露策略一致，无隐性治疗版本干扰。",
    "条件可交换性 / 无未测混杂 (Conditional Exchangeability)：在已纳入倾向模型的基线协变量条件下，治疗分配独立于潜在主要结局与竞争风险事件（不可被观测数据直接检验，须结合 E-value 评估残余未测混杂敏感性）。",
    "正值性 (Positivity)：各基线特征亚组接受对照策略与试验策略的概率均严格位于 (0, 1) 之间（已通过倾向得分重叠度与正值性门禁核查）。",
    "条件独立右删失 (Conditional Non-Informative Censoring)：在给定治疗策略（及可选 IPCW 删失模型协变量）下，随访右删失独立于潜在主要事件与竞争死亡发生时间。",
)


def claims_for_source_mode(source_mode: str) -> tuple[str, ...]:
    if source_mode == SOURCE_MODE_SIMULATED_COHORT:
        return SIMULATED_COHORT_CLAIMS
    if source_mode == SOURCE_MODE_USER_COHORT:
        return USER_COHORT_CAUSAL_CLAIMS
    return PROHIBITED_CLAIMS

METHODOLOGICAL_DISCLAIMER = (
    "Methodological boundary: observable-rule checking detects only structural/timestamp "
    "rule violations in supplied metadata/columns and cannot detect unmeasured confounding, "
    "measurement error, informative censoring, or prove causal validity."
)


class ContractError(Exception):
    """Deterministic contract / input validation error mapped to CLI exit code 2."""

    exit_code = 2

    def __init__(self, code: str, detail: str, *, extra: dict | None = None):
        if not str(detail).startswith(f"{code}:"):
            detail = f"{code}: {detail}"
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.extra = dict(extra) if isinstance(extra, dict) else None


class GateBlockedError(Exception):
    """Fail-closed statistical / upstream diagnostic gate block mapped to CLI exit code 3."""

    exit_code = 3

    def __init__(self, code: str, detail: str, *, gate_failures: list[dict] | None = None):
        if not str(detail).startswith(f"{code}:"):
            detail = f"{code}: {detail}"
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.gate_failures = (
            list(gate_failures) if gate_failures is not None else [{"code": code, "detail": detail}]
        )


def is_strict_int(value: object) -> bool:
    return type(value) is int


def is_strict_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def check_destination(out: Path) -> None:
    if os.path.lexists(out):
        raise ContractError("OUTPUT_EXISTS", f"Destination already exists: {out}")
    if not out.parent.is_dir():
        raise ContractError("OUTPUT_PARENT_MISSING", f"Parent directory does not exist: {out.parent}")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("INVALID_JSON", f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_strict_json(
    path: Path,
    *,
    max_bytes: int = MAX_PROTOCOL_BYTES,
    io_error_code: str = "INPUT_IO_ERROR",
) -> tuple[bytes, dict]:
    try:
        with path.open("rb") as stream:
            raw = stream.read(max_bytes + 1)
    except OSError as exc:
        raise ContractError(io_error_code, str(exc)) from exc
    if len(raw) > max_bytes:
        raise ContractError("INVALID_JSON", f"JSON input exceeds {max_bytes} bytes: {path}")
    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {token}")),
        )
    except ContractError:
        raise
    except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ContractError("INVALID_JSON", str(exc)) from exc
    if not isinstance(obj, dict):
        raise ContractError("INVALID_TYPE", "Root JSON value must be an object")
    return raw, obj


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def code_provenance() -> tuple[str, bool]:
    image_commit = os.environ.get("EMULATRX_CODE_COMMIT")
    if image_commit is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", image_commit):
            raise ContractError("CODE_VERSION_UNAVAILABLE", "Invalid image commit SHA")
        if os.environ.get("EMULATRX_CODE_DIRTY") != "false":
            raise ContractError("CODE_VERSION_UNAVAILABLE", "Image source state is not clean")
        return image_commit, False
    root = Path(__file__).resolve().parents[1]
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ContractError("CODE_VERSION_UNAVAILABLE", "Git commit provenance could not be resolved") from exc
    commit = rev.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ContractError("CODE_VERSION_UNAVAILABLE", "Resolved Git commit SHA is invalid")
    return commit, bool(status.stdout.strip())


def dependency_versions(packages: tuple[str, ...] = ("numpy", "scipy", "pandas", "scikit-learn", "lifelines")) -> dict:
    external = {}
    for pkg in packages:
        try:
            external[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            external[pkg] = None
    return {
        "python": platform.python_version(),
        "emulatrx_tte": PACKAGE_VERSION,
        "external_packages": external,
    }


class SyntheticRunCancelledError(Exception):
    """Raised cooperatively when an in-flight synthetic run is cancelled."""


class SyntheticRunCancelEvent(threading.Event):
    """Record when a user requested cancellation so it can win a later deadline race."""

    def __init__(self) -> None:
        super().__init__()
        self.requested_at: float | None = None
        self._request_lock = threading.Lock()

    def set(self) -> None:
        with self._request_lock:
            if self.requested_at is None:
                self.requested_at = time.monotonic()
            super().set()


_EXECUTION_GUARD = threading.local()


@contextmanager
def synthetic_execution_guard(*, cancel_event: threading.Event | None = None, deadline: float | None = None):
    """Bind a per-thread cancellation/timeout guard for cooperative engine checkpoints."""
    previous = getattr(_EXECUTION_GUARD, "state", None)
    _EXECUTION_GUARD.state = (cancel_event, deadline)
    try:
        yield
    finally:
        _EXECUTION_GUARD.state = previous


def check_synthetic_execution_guard() -> None:
    """Abort cooperative synthetic computation promptly on cancel or timeout."""
    state = getattr(_EXECUTION_GUARD, "state", None)
    if state is None:
        return
    cancel_event, deadline = state
    cancel_requested = cancel_event is not None and cancel_event.is_set()
    cancelled_at = getattr(cancel_event, "requested_at", None)
    if cancel_requested and (deadline is None or cancelled_at is not None and cancelled_at < deadline):
        raise SyntheticRunCancelledError("RUN_CANCELLED: synthetic run was cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("RUN_TIMEOUT: synthetic run exceeded timeout")
    if cancel_requested:
        raise SyntheticRunCancelledError("RUN_CANCELLED: synthetic run was cancelled")


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write bytes via a same-directory temp file and os.replace."""
    target = Path(target)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if os.path.lexists(tmp):
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_text(target: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text via a same-directory temp file and os.replace."""
    atomic_write_bytes(target, text.encode(encoding))


def atomic_publish(out: Path, populate_stage_fn) -> None:
    """Create a sibling staging directory, populate all files, and publish atomically via os.replace."""
    out = Path(out)
    check_destination(out)
    stage: Path | None = None
    try:
        stage = Path(tempfile.mkdtemp(prefix=".emulatrx-tte-stage-", dir=out.parent))
        populate_stage_fn(stage)
        check_synthetic_execution_guard()
        if os.path.lexists(out):
            raise ContractError("OUTPUT_EXISTS", f"Destination already exists: {out}")
        os.replace(stage, out)
        stage = None
    except ContractError:
        raise
    except OSError as exc:
        raise ContractError("OUTPUT_IO_ERROR", str(exc)) from exc
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_STRICT_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_STRICT_BOOL_FALSE = frozenset({"0", "false", "no", "off"})
_FORBIDDEN_SYNTH_HOST_SUFFIXES = (":8600", ":8602")


def parse_strict_bool_env(
    name: str,
    *,
    default: bool,
    env: dict[str, str] | None = None,
) -> bool:
    """Parse a boolean environment variable strictly (fail-closed on unrecognized values)."""
    src = env if env is not None else os.environ
    raw = src.get(name)
    if raw is None:
        return bool(default)
    normalized = str(raw).strip().lower()
    if normalized == "":
        return bool(default)
    if normalized in _STRICT_BOOL_TRUE:
        return True
    if normalized in _STRICT_BOOL_FALSE:
        return False
    raise RuntimeError(
        f"SYNTHETIC_ISOLATION_VIOLATION: invalid boolean value {raw!r} for {name} "
        "(expected one of 1/true/yes/on or 0/false/no/off)"
    )


def is_sequential_trials_enabled(env: dict[str, str] | None = None) -> bool:
    """Strict, default-on switch for the synthetic sequential-trials module."""
    try:
        return parse_strict_bool_env("EMULATRX_ENABLE_SEQUENTIAL_TRIALS", default=True, env=env)
    except RuntimeError as exc:
        raise ContractError("SEQUENTIAL_TRIALS_DISABLED", str(exc)) from exc


def is_wizard_longitudinal_enabled(env: dict[str, str] | None = None) -> bool:
    """Strict, default-on switch for the synthetic longitudinal wizard."""
    try:
        return parse_strict_bool_env("EMULATRX_ENABLE_WIZARD_LONGITUDINAL", default=True, env=env)
    except RuntimeError as exc:
        raise ContractError("WIZARD_LONGITUDINAL_DISABLED", str(exc)) from exc


def is_synthetic_instance_only(env: dict[str, str] | None = None) -> bool:
    """Return True when the server-side pure synthetic instance hard-lock is active."""
    return parse_strict_bool_env("EMULATRX_SYNTHETIC_INSTANCE_ONLY", default=False, env=env)


def is_startup_purge_disabled(env: dict[str, str] | None = None) -> bool:
    """Return True (default) when startup/import destructive disk deletion is disabled."""
    return parse_strict_bool_env("EMULATRX_DISABLE_STARTUP_PURGE", default=True, env=env)


def is_retention_dry_run_enabled(env: dict[str, str] | None = None) -> bool:
    """Return False by default (active 168h rolling auto-deletion enabled, ``EMULATRX_RETENTION_DRY_RUN=0``).

    Returns ``True`` when ``EMULATRX_RETENTION_DRY_RUN`` is explicitly truthy (``1`` / ``true``),
    and fails closed to ``True`` on any unrecognized or non-string environment flag.
    """
    src = env if env is not None else os.environ
    raw = src.get("EMULATRX_RETENTION_DRY_RUN")
    if raw is None:
        return False
    if not isinstance(raw, str):
        return True
    normalized = raw.strip().lower()
    if normalized == "":
        return False
    if normalized in _STRICT_BOOL_TRUE:
        return True
    if normalized in _STRICT_BOOL_FALSE:
        return False
    return True


def is_blank_or_synthetic_volume_required(env: dict[str, str] | None = None) -> bool:
    """Return True when startup must verify the runs root is blank or pure-synthetic."""
    synth_only = is_synthetic_instance_only(env=env)
    return parse_strict_bool_env(
        "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME",
        default=synth_only,
        env=env,
    )


def validate_synthetic_instance_env(
    env: dict[str, str] | None = None,
    *,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
) -> None:
    """Validate boolean flags and fail-closed on any synthetic isolation violation."""
    src = env if env is not None else os.environ
    synth_only = is_synthetic_instance_only(env=src)
    purge_disabled = is_startup_purge_disabled(env=src)
    blank_required = is_blank_or_synthetic_volume_required(env=src)

    raw_dev_trust = src.get("EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER")
    dev_trust_enabled = (
        parse_strict_bool_env("EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER", default=False, env=src)
        if raw_dev_trust is not None
        else False
    )

    if not synth_only:
        return

    if not purge_disabled:
        raise RuntimeError(
            "SYNTHETIC_ISOLATION_VIOLATION: EMULATRX_DISABLE_STARTUP_PURGE must remain enabled "
            "when EMULATRX_SYNTHETIC_INSTANCE_ONLY=1"
        )
    if not blank_required:
        raise RuntimeError(
            "SYNTHETIC_ISOLATION_VIOLATION: EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME must remain enabled "
            "when EMULATRX_SYNTHETIC_INSTANCE_ONLY=1"
        )
    if src.get("EMULATRX_MCP_USER_TOKENS_FILE", "").strip():
        raise RuntimeError(
            "SYNTHETIC_ISOLATION_VIOLATION: EMULATRX_MCP_USER_TOKENS_FILE is forbidden "
            "when EMULATRX_SYNTHETIC_INSTANCE_ONLY=1"
        )
    if src.get("EMULATRX_MCP_ALLOWED_INGEST_DIR", "").strip():
        raise RuntimeError(
            "SYNTHETIC_ISOLATION_VIOLATION: EMULATRX_MCP_ALLOWED_INGEST_DIR is forbidden "
            "when EMULATRX_SYNTHETIC_INSTANCE_ONLY=1"
        )
    if dev_trust_enabled:
        raise RuntimeError(
            "SYNTHETIC_ISOLATION_VIOLATION: EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER is forbidden "
            "when EMULATRX_SYNTHETIC_INSTANCE_ONLY=1"
        )

    host_entries: list[str] = []
    raw_hosts = src.get("EMULATRX_ALLOWED_HOSTS", "")
    if raw_hosts:
        host_entries.extend(item.strip() for item in raw_hosts.split(",") if item.strip())
    if allowed_hosts is not None:
        host_entries.extend(str(item).strip() for item in allowed_hosts if str(item).strip())

    for host in host_entries:
        lower_host = host.lower()
        if (
            "tte.medinc.cn" in lower_host
            or lower_host.endswith(_FORBIDDEN_SYNTH_HOST_SUFFIXES)
            or lower_host in {"8600", "8602"}
        ):
            raise RuntimeError(
                f"SYNTHETIC_ISOLATION_VIOLATION: forbidden host or port {host!r} in EMULATRX_ALLOWED_HOSTS"
            )



def is_gformula_enabled(env: dict[str, str] | None = None) -> bool:
    try:
        return parse_strict_bool_env("EMULATRX_ENABLE_GFORMULA", default=True, env=env)
    except RuntimeError as exc:
        raise ContractError("GFORMULA_DISABLED", f"GFORMULA_DISABLED: {exc}") from exc


def is_ltmle_enabled(env: dict[str, str] | None = None) -> bool:
    try:
        return parse_strict_bool_env("EMULATRX_ENABLE_LTMLE", default=True, env=env)
    except RuntimeError as exc:
        raise ContractError("LTMLE_DISABLED", f"LTMLE_DISABLED: {exc}") from exc


def is_transportability_enabled(env: dict[str, str] | None = None) -> bool:
    """Strict, default-on rollback switch for synthetic-only TTE transportability (IOSW/OR/DR)."""
    try:
        return parse_strict_bool_env("EMULATRX_ENABLE_TRANSPORTABILITY", default=True, env=env)
    except RuntimeError as exc:
        raise ContractError("TRANSPORTABILITY_DISABLED", f"TRANSPORTABILITY_DISABLED: {exc}") from exc
