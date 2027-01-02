"""Bounded, restart-aware orchestration for legacy synthetic, simulated-cohort, and session-isolated user-cohort TTE runs."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Callable, Mapping
import contextvars
import csv
from contextlib import contextmanager, nullcontext
from datetime import date, datetime, timedelta, timezone
import errno
import fcntl
import hashlib
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, NoReturn
import uuid

from emulatrx_tte.cohort_ingest import apply_timeline_window
from emulatrx_tte import (
    EXECUTIVE_DOSSIER_ALIASES,
    EXECUTIVE_DOSSIER_FILENAME,
    TIPPING_CONTOUR_ARTIFACTS,
    TIPPING_CONTOUR_JSON_FILENAME,
    TIPPING_CONTOUR_SVG_FILENAME,
    assert_executive_dossier_enabled,
    assert_tipping_contour_enabled,
    attach_executive_dossier_to_bundle_dir,
    attach_protocol_documents_to_bundle_dir,
    attach_tipping_contour_to_bundle_dir,
    build_simulated_protocol_and_dgp,
    diagnose_cohort,
    generate_synthetic_cohort,
    ingest_user_cohort,
    interpret_cohort_profile,
    is_executive_dossier_enabled,
    is_tipping_contour_enabled,
    profile_cohort_dataframe,
    read_tabular_cohort_bytes,
    recommend_column_mapping,
    run_simulated_cohort_pipeline,
    run_user_cohort_pipeline,
    validate_protocol_dict,
    verify_and_enrich_target_rct,
    write_protocol_documents_to_dir,
)
from emulatrx_tte.cohort_ingest import assert_no_pii_columns
from emulatrx_tte.executive_dossier import render_executive_dossier_from_run_dir
from emulatrx_tte.subgroup_hte import (
    analyze_subgroup_hte, assert_subgroup_hte_enabled, is_subgroup_hte_enabled, render_subgroup_svg,
)
from emulatrx_tte._common import (
    ContractError,
    GateBlockedError,
    MAX_USER_COHORT_BYTES,
    SOURCE_MODE_SIMULATED_COHORT,
    SOURCE_MODE_SYNTHETIC_ONLY,
    SOURCE_MODE_USER_COHORT,
    SyntheticRunCancelEvent,
    SyntheticRunCancelledError,
    check_synthetic_execution_guard,
    synthetic_execution_guard,
)
from emulatrx_tte.llm_assist import (
    SAFE_CONTROLLED_CLINICAL_WORDS,
    extract_untrusted_Note_forbidden_tokens,
    is_whitelisted_clinical_category,
)
from .isolation_guard import (
    assert_disjoint_from_legacy_roots,
    is_blank_or_synthetic_volume_required,
    is_retention_dry_run_enabled,
    is_startup_purge_disabled,
    is_synthetic_instance_only,
    validate_synthetic_instance_env,
    verify_synthetic_run_dir,
    verify_synthetic_session_record,
    verify_volume_blank_or_synthetic,
)
from .retention_dryrun import (
    EVICTION_DECISIONS,
    HARD_CEILING_SECONDS,
    HARD_PROTECTED_MAX_RUNS_PER_USER,
    HARD_PROTECTED_MAX_SESSIONS_PER_USER,
    INFLIGHT_MAX_SECONDS,
    INFLIGHT_STATES,
    MAX_CLOCK_SKEW_SECONDS,
    MODE_DRY_RUN_ZERO_WRITE,
    PENDING_ACK_PROTECT_SECONDS,
    POLICY_VERSION,
    RESERVED_ROOT_NAMES,
    RUN_STATUS_TIMESTAMP_KEYS,
    RetentionDryRunError,
    SCHEMA_VERSION,
    SESSION_META_TIMESTAMP_KEYS,
    SOFT_MAX_RUNS_PER_USER,
    SOFT_MAX_SESSIONS_PER_USER,
    STATIC_ERROR_DETAILS as DRYRUN_STATIC_ERROR_DETAILS,
    TERMINAL_STATES,
    TERMINAL_TTL_SECONDS,
    TICKET_STEM_RE,
    _assert_not_overlapping_legacy_roots,
    _assert_report_zero_pii_and_zero_paths,
    _collect_root_inodes,
    _collect_self_and_ancestor_inodes,
    _compute_tree_manifest_with_io_state,
    _discover_namespaces_readonly,
    _evaluate_single_run,
    _evaluate_single_session,
    _expanded_candidate_paths,
    _find_symlink_component,
    _format_utc_z,
    _has_symlink_cycle_lstat,
    _make_anomaly_entry,
    _parse_strict_json_object_text,
    _parse_ticket_expiration,
    _paths_overlap,
    _read_regular_json_dict,
    _resolve_now_utc,
    _safe_lexical_abspath,
    _safe_lstat_optional,
    _scan_namespace_readonly,
    _scan_upload_tickets_readonly,
    compute_tree_manifest_sha256_readonly,
    evaluate_retention_dryrun,
    hash_object,
    hash_tenant,
    is_retention_paused,
    parse_strict_utc_iso,
    resolve_audit_salt,
    resolve_retention_pause_state,
    resolve_retention_window_parameters,
    serialize_dryrun_report,
    validate_report_out_path,
    validate_runs_dir_readonly,
    validate_strict_cli_namespace,
    write_exclusive_0600_report,
)
from .tte_screen import screen_cohort, validate_screening_criteria
from .user_context import CURRENT_USER_NAMESPACE, USER_NAMESPACE_RE, resolve_user_namespace


RUN_ID = re.compile(r"[0-9a-f]{32}\Z")
SESSION_ID = re.compile(r"[0-9a-f]{32}\Z")
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_PROTOCOL_BYTES = 16 * 1024
MAX_CASES = 5000


def _timeline_overlay(payload: dict | None) -> dict:
    if not isinstance(payload, dict):
        return {}
    keys = ("landmark_time", "landmark_days", "landmark_day", "horizons", "horizon_days", "horizon")
    return {key: payload[key] for key in keys if key in payload}


def _optional_float(value: object) -> float | None:
    text = str(value or "").strip()
    if not text or text in {"inf", "-inf", "nan"}:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _ess_funnel(ess: dict, retained_n: int) -> tuple[float | None, float | None]:
    ratio_raw = ess.get("min_ess_ratio_observed") if isinstance(ess, dict) else None
    ratio = _optional_float(ratio_raw)
    total = 0.0
    found = False
    by_arm = ess.get("by_arm") if isinstance(ess, dict) else None
    if isinstance(by_arm, dict):
        for item in by_arm.values():
            if isinstance(item, dict) and item.get("ess") is not None:
                total += float(item["ess"])
                found = True
    pairwise = ess.get("pairwise") if isinstance(ess, dict) else None
    if not found and isinstance(pairwise, list):
        for pair in pairwise:
            if not isinstance(pair, dict):
                continue
            for side in ("arm_j", "arm_k"):
                block = pair.get(side) or {}
                if isinstance(block, dict) and block.get("ess") is not None:
                    total += float(block["ess"])
                    found = True
    if not found and ratio is not None:
        total = ratio * float(retained_n)
        found = True
    return (round(total, 4) if found else None, ratio)
MAX_BOOTSTRAP = 300
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
DEFAULT_RUNTIME_RETENTION_SECONDS = 7 * 24 * 60 * 60
RETENTION_SECONDS = int(os.environ.get("EMULATRX_RETENTION_SECONDS", str(DEFAULT_RUNTIME_RETENTION_SECONDS)))
MAX_RUNS_PER_USER = 100
MAX_SESSIONS_PER_USER = 60
MAX_RUNS = MAX_RUNS_PER_USER
MAX_SESSIONS = MAX_SESSIONS_PER_USER
RUN_TIMEOUT_SECONDS = 90
LONGITUDINAL_RUN_TIMEOUT_SECONDS = 300
MCP_CHUNK_BYTES = 16 * 1024
UPLOAD_TICKET_TTL_SECONDS = 600
AUDIT_RETENTION_DAYS = 30
DEFAULT_RETENTION_LOCK_DIR = "/tmp/emulatrx-retention-locks"
DEFAULT_RETENTION_AUDIT_BASE_DIR = "/tmp/emulatrx-retention-audit"
DEFAULT_RETENTION_LOCK_TIMEOUT_SECONDS = 15.0
MODE_APPLY_AUDITED = "apply"
_LEGACY_ROOT_SKIP = frozenset({"sessions", "users", "upload_tickets", "_audit"})
_STRICT_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_STRICT_BOOL_FALSE = frozenset({"0", "false", "no", "off"})
_AUDIT_DAILY_FILE_RE = re.compile(r"\Aretention_events-(\d{4}-\d{2}-\d{2})\.jsonl\Z")
_AUDIT_ALL_FILE_RE = re.compile(r"\Aretention_events(?:-\d{4}-\d{2}-\d{2})?\.jsonl\Z")
_AUDIT_STRICT_KEYS = (
    "event_utc",
    "policy_version",
    "event_code",
    "reason_code",
    "tenant_hash",
    "object_hash",
    "object_type",
)

CLEANUP_STATIC_ERROR_DETAILS: dict[str, str] = {
    **DRYRUN_STATIC_ERROR_DETAILS,
    "INVALID_CLI_ARGUMENTS": (
        "INVALID_CLI_ARGUMENTS: invalid or conflicting command-line arguments for controlled retention maintenance."
    ),
    "RETENTION_DRY_RUN_ENABLED": (
        "RETENTION_DRY_RUN_ENABLED: physical deletion (--apply) is blocked while EMULATRX_RETENTION_DRY_RUN or control file enforces dry-run."
    ),
    "RETENTION_DRY_RUN_INVALID_FAIL_CLOSED": (
        "RETENTION_DRY_RUN_INVALID_FAIL_CLOSED: invalid EMULATRX_RETENTION_DRY_RUN value; failing closed with zero deletions."
    ),
    "RETENTION_PAUSED_INVALID_FAIL_CLOSED": (
        "RETENTION_PAUSED_INVALID_FAIL_CLOSED: malformed retention pause configuration; failing closed with zero deletions."
    ),
    "AUDIT_SALT_INVALID": (
        "AUDIT_SALT_INVALID: apply mode requires a non-symlink mode-0400 or mode-0600 audit salt file with 32..256 printable ASCII characters."
    ),
    "AUDIT_DIR_INVALID": (
        "AUDIT_DIR_INVALID: audit directory path is invalid, overlaps an unsafe directory, or traverses a symlink."
    ),
    "AUDIT_WRITE_FAILED": (
        "AUDIT_WRITE_FAILED: failed to prepare mode-0700 audit directory or fsync mode-0600 Zero-PII audit event; failing closed with zero deletions."
    ),
    "LOCK_DIR_INVALID": (
        "LOCK_DIR_INVALID: cross-process retention lock directory path is invalid or traverses a symlink."
    ),
    "LOCK_DIR_OVERLAPS_RUNS_DIR": (
        "LOCK_DIR_OVERLAPS_RUNS_DIR: cross-process retention lock directory must lie strictly outside runs directory."
    ),
    "LOCK_ACQUISITION_TIMEOUT": (
        "LOCK_ACQUISITION_TIMEOUT: timed out acquiring per-tenant lock; failing closed with zero deletions."
    ),
    "STATUS_TRANSITION_WRITE_FAILED": (
        "STATUS_TRANSITION_WRITE_FAILED: failed to atomically persist interrupted status transition; failing closed with zero deletions."
    ),
    "DELETE_EXECUTION_FAILED": (
        "DELETE_EXECUTION_FAILED: filesystem error while deleting audited target object."
    ),
    "SNAPSHOT_ARCHIVE_INVALID": (
        "SNAPSHOT_ARCHIVE_INVALID: out-of-volume snapshot archive or receipt path must lie strictly outside runs and legacy directories without symlinks."
    ),
    "SNAPSHOT_VERIFICATION_FAILED": (
        "SNAPSHOT_VERIFICATION_FAILED: out-of-volume tenant snapshot SHA-256 or restored tree manifest failed byte-for-byte verification."
    ),
    "QUOTA_EXHAUSTED_PROTECTED": (
        "QUOTA_EXHAUSTED_PROTECTED: per-tenant protected object hard cap (120 runs or 80 sessions) reached."
    ),
    "INTERNAL_CLEANUP_ERROR": (
        "INTERNAL_CLEANUP_ERROR: unexpected failure during controlled local retention maintenance."
    ),
}


class RetentionCleanupError(ContractError):
    """Static Zero-PII / Zero-path contract error for controlled local retention maintenance."""


def _raise_cleanup_error(code: str) -> NoReturn:
    static_code = code if code in CLEANUP_STATIC_ERROR_DETAILS else "INTERNAL_CLEANUP_ERROR"
    raise RetentionCleanupError(static_code, CLEANUP_STATIC_ERROR_DETAILS[static_code]) from None


_PROCESS_RLOCK_GUARD = threading.Lock()
_PROCESS_TENANT_RLOCKS: dict[tuple[str, str], threading.RLock] = {}
_THREAD_FLOCK_STATE = threading.local()


def _get_process_tenant_rlock(root_key: str, namespace: str) -> threading.RLock:
    key = (os.path.realpath(str(root_key)), namespace)
    with _PROCESS_RLOCK_GUARD:
        lock = _PROCESS_TENANT_RLOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PROCESS_TENANT_RLOCKS[key] = lock
        return lock


def _get_thread_held_flocks() -> dict[tuple[str, str, str], list[Any]]:
    held = getattr(_THREAD_FLOCK_STATE, "held", None)
    if held is None:
        held = {}
        _THREAD_FLOCK_STATE.held = held
    return held


def _bounded_int_env(name: str, default: int, *, low: int, high: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _bounded_float_env(name: str, default: float, *, low: float, high: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _mkdir_0700(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write bytes via a same-directory temporary file and `os.replace`."""
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_private_json(target: Path, value: dict) -> None:
    """Publish an owner-only JSON receipt without exposing a permissive temp file."""
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(_bytes(value))
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def _collect_cohort_forbidden_values(df, profile: dict, user_note: str = "") -> list[str]:
    """Collect non-whitelisted string values from cohort columns and untrusted tokens from `user_note`."""
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(tok: str) -> None:
        s = tok.strip()
        if len(s) < 3 or s.lower() in SAFE_CONTROLLED_CLINICAL_WORDS:
            return
        if s not in seen and len(ordered) < 2000:
            seen.add(s)
            ordered.append(s)

    id_col = profile.get("id_column_guess")
    if id_col and id_col in df.columns:
        for val in df[id_col].dropna().astype(str).iloc[:500]:
            _add(val)

    for col in df.columns:
        ser = df[col]
        if str(ser.dtype) in ("object", "string", "category") or str(ser.dtype).startswith("str"):
            vc = ser.dropna().astype(str).value_counts()
            for raw_val, cnt in list(vc.items())[:300]:
                val_s = str(raw_val).strip()
                if not is_whitelisted_clinical_category(val_s, int(cnt)):
                    _add(val_s)

    for tok in extract_untrusted_Note_forbidden_tokens(user_note):
        _add(tok)

    return ordered


def _csv_rows(path, limit=None):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader) if limit is None else list(row for _, row in zip(range(limit), reader))
        return reader.fieldnames or [], rows


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _propensity_bins_by_arm(weighted_csv_path: Path, arm_ids: list[str], active_id: str) -> dict:
    """Compute 10-bin propensity score distribution split by reference vs active arm for overlap visualization."""
    bins_by_arm = {aid: [0] * 10 for aid in arm_ids}
    ps_col = f"ps_{active_id}"
    if not weighted_csv_path.is_file():
        return {"bin_edges": [round(i / 10, 1) for i in range(11)], "counts_by_arm": bins_by_arm}
    with weighted_csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or ps_col not in reader.fieldnames:
            return {"bin_edges": [round(i / 10, 1) for i in range(11)], "counts_by_arm": bins_by_arm}
        for row in reader:
            arm = row.get("treatment_arm", "")
            if arm not in bins_by_arm:
                continue
            try:
                val = float(row[ps_col])
            except (ValueError, TypeError):
                continue
            idx = min(9, max(0, int(val * 10)))
            bins_by_arm[arm][idx] += 1
    return {
        "bin_edges": [round(i / 10, 1) for i in range(11)],
        "counts_by_arm": bins_by_arm,
    }


def _read_curve_series(curves_dir: Path) -> list[dict]:
    if not curves_dir.is_dir():
        return []
    out = []
    for cpath in sorted(curves_dir.glob("*.csv")):
        if cpath.is_symlink() or not cpath.is_file():
            continue
        with cpath.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue
        arm_id = rows[0].get("treatment_arm", cpath.stem.replace("cif_", ""))
        points = [
            {
                "t": round(float(r["time_day"]), 4),
                "cif1": round(float(r["cif_primary"]), 6),
                "cif2": round(float(r["cif_competing"]), 6),
                "surv": round(float(r.get("overall_survival", 0.0)), 6),
            }
            for r in rows
        ]
        out.append({"arm_id": arm_id, "points": points})
    return out


def _lexical_or_cleanup_error(raw_path: object, *, invalid_code: str) -> Path:
    try:
        return _safe_lexical_abspath(raw_path, error_code="REPORT_OUT_INVALID")
    except ContractError:
        _raise_cleanup_error(invalid_code)


def _check_no_symlink_or_cleanup_error(
    lexical_path: Path,
    *,
    symlink_code: str,
    invalid_code: str | None = None,
) -> None:
    bad_code = invalid_code or symlink_code
    try:
        sym = _find_symlink_component(
            lexical_path,
            error_code="REPORT_OUT_SYMLINK_BLOCKED",
            invalid_path_code="REPORT_OUT_INVALID",
        )
    except ContractError as exc:
        _raise_cleanup_error(symlink_code if exc.code == "REPORT_OUT_SYMLINK_BLOCKED" else bad_code)
    if sym is not None or _has_symlink_cycle_lstat(lexical_path):
        _raise_cleanup_error(symlink_code)


def _check_not_legacy_or_cleanup_error(
    lexical_path: Path,
    *,
    env: Mapping[str, Any] | None,
    symlink_code: str,
) -> None:
    try:
        _assert_not_overlapping_legacy_roots(
            lexical_path,
            env=env,
            target_error_code="REPORT_OUT_SYMLINK_BLOCKED",
        )
    except ContractError as exc:
        if exc.code == "FORBIDDEN_LEGACY_ROOT_OVERLAP":
            _raise_cleanup_error("FORBIDDEN_LEGACY_ROOT_OVERLAP")
        _raise_cleanup_error(symlink_code)


def _check_disjoint_from_runs_or_cleanup_error(
    lexical_target: Path,
    runs_candidate: Path,
    *,
    overlap_code: str,
    symlink_code: str,
) -> None:
    try:
        t_cands = _expanded_candidate_paths(lexical_target, error_code="REPORT_OUT_SYMLINK_BLOCKED")
        r_cands = _expanded_candidate_paths(runs_candidate, error_code="RUNS_DIR_SYMLINK_BLOCKED")
    except ContractError as exc:
        if exc.code == "RUNS_DIR_SYMLINK_BLOCKED":
            _raise_cleanup_error("RUNS_DIR_SYMLINK_BLOCKED")
        _raise_cleanup_error(symlink_code)
    for tc in t_cands:
        for rc in r_cands:
            if _paths_overlap(tc, rc):
                _raise_cleanup_error(overlap_code)
    t_root_inodes = _collect_root_inodes(t_cands)
    t_anc_inodes = _collect_self_and_ancestor_inodes(t_cands)
    r_root_inodes = _collect_root_inodes(r_cands)
    r_anc_inodes = _collect_self_and_ancestor_inodes(r_cands)
    if (r_root_inodes & t_anc_inodes) or (t_root_inodes & r_anc_inodes):
        _raise_cleanup_error(overlap_code)


def resolve_effective_dry_run_state(env: Mapping[str, Any] | None = None) -> tuple[bool, bool]:
    """Resolve ``(dry_run_active, invalid_fail_closed)`` with default ``False`` (active 168h auto-delete) and one-way downgrade."""
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        return True, True

    env_dry = False
    invalid = False
    if "EMULATRX_RETENTION_DRY_RUN" in src and src["EMULATRX_RETENTION_DRY_RUN"] is not None:
        raw_flag = src["EMULATRX_RETENTION_DRY_RUN"]
        if not isinstance(raw_flag, str):
            return True, True
        norm = raw_flag.strip().lower()
        if norm != "":
            if norm in _STRICT_BOOL_TRUE:
                env_dry = True
            elif norm in _STRICT_BOOL_FALSE:
                env_dry = False
            else:
                return True, True

    ctrl_dry = False
    if "EMULATRX_RETENTION_CONTROL_FILE" in src and src["EMULATRX_RETENTION_CONTROL_FILE"]:
        _paused, pause_invalid, _reasons = resolve_retention_pause_state(env=dict(src))
        if pause_invalid:
            return True, True
        raw_ctrl = src["EMULATRX_RETENTION_CONTROL_FILE"]
        if isinstance(raw_ctrl, str) and raw_ctrl.strip():
            ctrl_lex = _lexical_or_cleanup_error(raw_ctrl, invalid_code="CONTROL_FILE_PATH_INVALID")
            try:
                ctrl_obj = _parse_strict_json_object_text(ctrl_lex.read_text(encoding="utf-8"))
            except (OSError, UnicodeError):
                ctrl_obj = None
            if ctrl_obj is None:
                return True, True
            if "dry_run" in ctrl_obj and ctrl_obj["dry_run"] is not None:
                dval = ctrl_obj["dry_run"]
                if dval is True or (isinstance(dval, str) and dval.strip().lower() in _STRICT_BOOL_TRUE):
                    ctrl_dry = True
                elif dval is False or (isinstance(dval, str) and dval.strip().lower() in _STRICT_BOOL_FALSE):
                    ctrl_dry = False
                else:
                    return True, True

    return bool(env_dry or ctrl_dry), invalid


def resolve_retention_lock_dir(
    runs_root: str | Path,
    *,
    lock_dir: str | Path | None = None,
    env: Mapping[str, Any] | None = None,
) -> Path:
    """Resolve and validate out-of-volume cross-process ``fcntl.flock`` directory (never inside ``runs_root``)."""
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_cleanup_error("INTERNAL_CLEANUP_ERROR")

    runs_lex = _lexical_or_cleanup_error(runs_root, invalid_code="RUNS_DIR_INVALID")
    if lock_dir is not None:
        raw_lock = lock_dir
    elif "EMULATRX_RETENTION_LOCK_DIR" in src and src["EMULATRX_RETENTION_LOCK_DIR"] is not None:
        env_ld = src["EMULATRX_RETENTION_LOCK_DIR"]
        if not isinstance(env_ld, str) or (env_ld != "" and env_ld.strip() == ""):
            _raise_cleanup_error("LOCK_DIR_INVALID")
        raw_lock = env_ld if env_ld != "" else DEFAULT_RETENTION_LOCK_DIR
    else:
        raw_lock = DEFAULT_RETENTION_LOCK_DIR

    lock_lex = _lexical_or_cleanup_error(raw_lock, invalid_code="LOCK_DIR_INVALID")
    _check_no_symlink_or_cleanup_error(lock_lex, symlink_code="LOCK_DIR_INVALID")
    _check_not_legacy_or_cleanup_error(lock_lex, env=src, symlink_code="LOCK_DIR_INVALID")
    _check_disjoint_from_runs_or_cleanup_error(
        lock_lex,
        runs_lex,
        overlap_code="LOCK_DIR_OVERLAPS_RUNS_DIR",
        symlink_code="LOCK_DIR_INVALID",
    )
    env_runs = src.get("EMULATRX_RUNS_DIR")
    if isinstance(env_runs, str) and env_runs.strip():
        env_runs_lex = _lexical_or_cleanup_error(env_runs, invalid_code="RUNS_DIR_INVALID")
        _check_disjoint_from_runs_or_cleanup_error(
            lock_lex,
            env_runs_lex,
            overlap_code="LOCK_DIR_OVERLAPS_RUNS_DIR",
            symlink_code="LOCK_DIR_INVALID",
        )
    return lock_lex


@contextmanager
def acquire_tenant_dual_lock(
    runs_root: str | Path,
    namespace: str,
    *,
    shared: bool = False,
    timeout_seconds: float | None = None,
    lock_dir: str | Path | None = None,
    env: Mapping[str, Any] | None = None,
):
    """Acquire per-tenant ``threading.RLock`` + out-of-volume ``fcntl.flock`` with thread re-entrancy & timeout."""
    src = env if env is not None else os.environ
    validated_lock_dir = resolve_retention_lock_dir(runs_root, lock_dir=lock_dir, env=src)
    runs_key = os.path.realpath(str(_lexical_or_cleanup_error(runs_root, invalid_code="RUNS_DIR_INVALID")))
    eff_timeout = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else _bounded_float_env(
            "EMULATRX_RETENTION_LOCK_TIMEOUT_SECONDS",
            DEFAULT_RETENTION_LOCK_TIMEOUT_SECONDS,
            low=0.05,
            high=120.0,
        )
    )
    deadline = time.monotonic() + max(0.01, eff_timeout)

    rlock = _get_process_tenant_rlock(runs_key, namespace)
    if not rlock.acquire(timeout=max(0.01, deadline - time.monotonic())):
        _raise_cleanup_error("LOCK_ACQUISITION_TIMEOUT")

    held_map = _get_thread_held_flocks()
    flock_key = (os.path.realpath(str(validated_lock_dir)), runs_key, namespace)
    opened_here = False
    fd = -1
    try:
        if flock_key in held_map:
            cur_entry = held_map[flock_key]
            cur_fd, cur_depth, cur_excl = int(cur_entry[0]), int(cur_entry[1]), bool(cur_entry[2])
            if not shared and not cur_excl:
                while True:
                    try:
                        fcntl.flock(cur_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        cur_entry[2] = True
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN)):
                            _raise_cleanup_error("LOCK_DIR_INVALID")
                        if time.monotonic() >= deadline:
                            _raise_cleanup_error("LOCK_ACQUISITION_TIMEOUT")
                        time.sleep(0.01)
            cur_entry[1] = cur_depth + 1
            try:
                yield validated_lock_dir
            finally:
                cur_entry[1] -= 1
            return

        try:
            validated_lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            ld_st = os.lstat(validated_lock_dir)
        except OSError:
            _raise_cleanup_error("LOCK_DIR_INVALID")
        if stat.S_ISLNK(ld_st.st_mode) or not stat.S_ISDIR(ld_st.st_mode):
            _raise_cleanup_error("LOCK_DIR_INVALID")

        lock_fname = hashlib.sha256(f"emulatrx-tenant-lock:{runs_key}:{namespace}".encode("utf-8")).hexdigest() + ".lock"
        lock_fpath = validated_lock_dir / lock_fname
        open_flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(lock_fpath, open_flags, 0o600)
            opened_here = True
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                _raise_cleanup_error("LOCK_DIR_INVALID")
        except RetentionCleanupError:
            raise
        except OSError:
            _raise_cleanup_error("LOCK_DIR_INVALID")

        flock_op = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB
        while True:
            try:
                fcntl.flock(fd, flock_op)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN)):
                    _raise_cleanup_error("LOCK_DIR_INVALID")
                if time.monotonic() >= deadline:
                    _raise_cleanup_error("LOCK_ACQUISITION_TIMEOUT")
                time.sleep(0.01)

        held_map[flock_key] = [fd, 1, not shared]
        try:
            yield validated_lock_dir
        finally:
            held_map.pop(flock_key, None)
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        if opened_here and fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        rlock.release()


def resolve_audit_dir(
    runs_root: str | Path,
    *,
    audit_dir: str | Path | None = None,
    env: Mapping[str, Any] | None = None,
) -> Path:
    """Resolve and validate ``EMULATRX_AUDIT_DIR`` (defaults to out-of-volume ``/tmp/emulatrx-retention-audit/<hash>``)."""
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_cleanup_error("AUDIT_DIR_INVALID")
    runs_lex = _lexical_or_cleanup_error(runs_root, invalid_code="RUNS_DIR_INVALID")
    runs_canon_hash = hashlib.sha256(os.path.realpath(str(runs_lex)).encode("utf-8")).hexdigest()[:24]
    default_out_of_volume = Path(DEFAULT_RETENTION_AUDIT_BASE_DIR) / runs_canon_hash

    raw_aud: str | Path
    if audit_dir is not None:
        raw_aud = audit_dir
    elif "EMULATRX_AUDIT_DIR" in src and src["EMULATRX_AUDIT_DIR"] is not None:
        env_ad = src["EMULATRX_AUDIT_DIR"]
        if not isinstance(env_ad, str) or (env_ad != "" and env_ad.strip() == ""):
            _raise_cleanup_error("AUDIT_DIR_INVALID")
        raw_aud = env_ad if env_ad != "" else default_out_of_volume
    else:
        raw_aud = default_out_of_volume

    aud_lex = _lexical_or_cleanup_error(raw_aud, invalid_code="AUDIT_DIR_INVALID")
    _check_no_symlink_or_cleanup_error(aud_lex, symlink_code="AUDIT_DIR_INVALID")
    _check_not_legacy_or_cleanup_error(aud_lex, env=src, symlink_code="AUDIT_DIR_INVALID")

    _check_disjoint_from_runs_or_cleanup_error(
        aud_lex,
        runs_lex,
        overlap_code="AUDIT_DIR_INVALID",
        symlink_code="AUDIT_DIR_INVALID",
    )
    env_runs = src.get("EMULATRX_RUNS_DIR")
    if isinstance(env_runs, str) and env_runs.strip():
        env_runs_lex = _lexical_or_cleanup_error(env_runs, invalid_code="RUNS_DIR_INVALID")
        _check_disjoint_from_runs_or_cleanup_error(
            aud_lex,
            env_runs_lex,
            overlap_code="AUDIT_DIR_INVALID",
            symlink_code="AUDIT_DIR_INVALID",
        )
    return aud_lex


def resolve_apply_audit_salt(
    *,
    validated_audit_dir: Path,
    eval_now_utc: datetime,
    audit_salt_file: str | Path | None = None,
    env: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Validate explicit mode-``0400``/``0600`` ``EMULATRX_AUDIT_SALT_FILE``, or auto-persist ``0600`` ``.audit_salt`` in ``validated_audit_dir``."""
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_cleanup_error("AUDIT_SALT_INVALID")

    has_explicit_env_salt = "EMULATRX_AUDIT_SALT_FILE" in src and src["EMULATRX_AUDIT_SALT_FILE"] is not None
    if audit_salt_file is not None or has_explicit_env_salt:
        if audit_salt_file is not None:
            raw_salt_path: object = audit_salt_file
        else:
            raw_env_salt = src.get("EMULATRX_AUDIT_SALT_FILE")
            if not isinstance(raw_env_salt, str) or raw_env_salt.strip() == "":
                _raise_cleanup_error("AUDIT_SALT_INVALID")
            raw_salt_path = raw_env_salt

        salt_lex = _lexical_or_cleanup_error(raw_salt_path, invalid_code="AUDIT_SALT_INVALID")
        _check_no_symlink_or_cleanup_error(salt_lex, symlink_code="AUDIT_SALT_INVALID")
        st, io_err = _safe_lstat_optional(salt_lex)
        if io_err or st is None or stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            _raise_cleanup_error("AUDIT_SALT_INVALID")
        imode = stat.S_IMODE(st.st_mode)
        if imode not in (0o400, 0o600) or (imode & 0o177) != 0:
            _raise_cleanup_error("AUDIT_SALT_INVALID")
        try:
            salt, salt_mode, salt_fp = resolve_audit_salt(audit_salt_file=salt_lex, env=dict(src))
        except ContractError as exc:
            if exc.code == "FORBIDDEN_LEGACY_ROOT_OVERLAP":
                _raise_cleanup_error("FORBIDDEN_LEGACY_ROOT_OVERLAP")
            _raise_cleanup_error("AUDIT_SALT_INVALID")
        if salt_mode != "configured_secret":
            _raise_cleanup_error("AUDIT_SALT_INVALID")
        return salt, salt_fp

    # Out-of-the-box auto-persisted mode-0600 32-byte random hex salt inside validated_audit_dir.
    prepare_and_rotate_audit_dir(validated_audit_dir, eval_now_utc=eval_now_utc)
    auto_salt_path = validated_audit_dir / ".audit_salt"
    st_auto, io_auto = _safe_lstat_optional(auto_salt_path)
    if io_auto:
        _raise_cleanup_error("AUDIT_SALT_INVALID")
    if st_auto is None:
        tmp_salt = validated_audit_dir / f"..audit_salt.{uuid.uuid4().hex}.tmp"
        sfd = -1
        try:
            sfd = os.open(
                tmp_salt,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            if hasattr(os, "fchmod"):
                os.fchmod(sfd, 0o600)
            os.write(sfd, (secrets.token_hex(32) + "\n").encode("ascii"))
            os.fsync(sfd)
            os.close(sfd)
            sfd = -1
            if not os.path.lexists(auto_salt_path):
                os.replace(tmp_salt, auto_salt_path)
        except OSError:
            _raise_cleanup_error("AUDIT_WRITE_FAILED")
        finally:
            if sfd >= 0:
                try:
                    os.close(sfd)
                except OSError:
                    pass
            if os.path.lexists(tmp_salt):
                try:
                    tmp_salt.unlink()
                except OSError:
                    pass

    try:
        salt, salt_mode, salt_fp = resolve_audit_salt(audit_salt_file=auto_salt_path, env=dict(src))
    except ContractError as exc:
        if exc.code == "FORBIDDEN_LEGACY_ROOT_OVERLAP":
            _raise_cleanup_error("FORBIDDEN_LEGACY_ROOT_OVERLAP")
        _raise_cleanup_error("AUDIT_SALT_INVALID")
    if salt_mode != "configured_secret":
        _raise_cleanup_error("AUDIT_SALT_INVALID")
    return salt, salt_fp


def _write_or_append_0600_fsync(target_file: Path, data: bytes, *, truncate: bool = False) -> None:
    if not data:
        return
    st, io_err = _safe_lstat_optional(target_file)
    if io_err:
        _raise_cleanup_error("AUDIT_WRITE_FAILED")
    if st is not None:
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            _raise_cleanup_error("AUDIT_WRITE_FAILED")
        if stat.S_IMODE(st.st_mode) != 0o600:
            _raise_cleanup_error("AUDIT_WRITE_FAILED")

    if truncate:
        tmp_path = target_file.parent / f".{target_file.name}.{uuid.uuid4().hex}.tmp"
        fd = -1
        try:
            fd = os.open(
                tmp_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, view[written:])
                if n <= 0:
                    _raise_cleanup_error("AUDIT_WRITE_FAILED")
                written += n
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(tmp_path, target_file)
        except RetentionCleanupError:
            raise
        except OSError:
            _raise_cleanup_error("AUDIT_WRITE_FAILED")
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if os.path.lexists(tmp_path):
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return

    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        fd = os.open(target_file, flags, 0o600)
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            _raise_cleanup_error("AUDIT_WRITE_FAILED")
        if stat.S_IMODE(fst.st_mode) != 0o600:
            if st is None and hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            else:
                _raise_cleanup_error("AUDIT_WRITE_FAILED")
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                _raise_cleanup_error("AUDIT_WRITE_FAILED")
            written += n
        os.fsync(fd)
    except RetentionCleanupError:
        raise
    except OSError:
        _raise_cleanup_error("AUDIT_WRITE_FAILED")
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                _raise_cleanup_error("AUDIT_WRITE_FAILED")


def prepare_and_rotate_audit_dir(audit_dir: Path, *, eval_now_utc: datetime) -> None:
    """Validate/create mode-``0700`` audit directory, rotate daily ``0600`` logs, and prune ``>30d`` archives."""
    st, io_err = _safe_lstat_optional(audit_dir)
    if io_err:
        _raise_cleanup_error("AUDIT_WRITE_FAILED")
    if st is None:
        try:
            audit_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
            os.chmod(audit_dir, 0o700)
            st = os.lstat(audit_dir)
        except OSError:
            _raise_cleanup_error("AUDIT_WRITE_FAILED")

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        _raise_cleanup_error("AUDIT_WRITE_FAILED")
    # Fail closed even under root UID if operator/test marked _audit read-only (0400/0500) or group/world accessible.
    if stat.S_IMODE(st.st_mode) != 0o700:
        _raise_cleanup_error("AUDIT_WRITE_FAILED")

    today_date = eval_now_utc.astimezone(timezone.utc).date()
    today_str = today_date.strftime("%Y-%m-%d")

    try:
        with os.scandir(audit_dir) as it:
            entries = sorted(list(it), key=lambda e: e.name)
    except OSError:
        _raise_cleanup_error("AUDIT_WRITE_FAILED")

    for entry in entries:
        ep = Path(entry.path)
        est, e_io = _safe_lstat_optional(ep)
        if e_io or est is None or stat.S_ISLNK(est.st_mode) or not stat.S_ISREG(est.st_mode):
            _raise_cleanup_error("AUDIT_WRITE_FAILED")
        if entry.name.startswith(".") and entry.name.endswith(".tmp"):
            continue
        if entry.name == ".audit_salt":
            if stat.S_IMODE(est.st_mode) not in (0o400, 0o600):
                _raise_cleanup_error("AUDIT_WRITE_FAILED")
            continue
        if not _AUDIT_ALL_FILE_RE.fullmatch(entry.name) or stat.S_IMODE(est.st_mode) != 0o600:
            _raise_cleanup_error("AUDIT_WRITE_FAILED")
        m_daily = _AUDIT_DAILY_FILE_RE.fullmatch(entry.name)
        if m_daily is not None:
            try:
                file_dt = date.fromisoformat(m_daily.group(1))
            except ValueError:
                _raise_cleanup_error("AUDIT_WRITE_FAILED")
            if (today_date - file_dt).days > AUDIT_RETENTION_DAYS:
                try:
                    ep.unlink()
                except OSError:
                    _raise_cleanup_error("AUDIT_WRITE_FAILED")

    active_file = audit_dir / "retention_events.jsonl"
    ast_res, a_io = _safe_lstat_optional(active_file)
    if a_io:
        _raise_cleanup_error("AUDIT_WRITE_FAILED")
    if ast_res is not None and ast_res.st_size > 0:
        try:
            raw_lines = active_file.read_bytes().splitlines(keepends=True)
        except OSError:
            _raise_cleanup_error("AUDIT_WRITE_FAILED")
        keep_today: list[bytes] = []
        older_by_day: dict[str, list[bytes]] = {}
        for rline in raw_lines:
            if not rline.strip():
                continue
            try:
                parsed = json.loads(rline.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError):
                _raise_cleanup_error("AUDIT_WRITE_FAILED")
            ev_utc = parsed.get("event_utc") if isinstance(parsed, dict) else None
            ev_day = ev_utc[:10] if isinstance(ev_utc, str) and len(ev_utc) >= 10 else today_str
            if ev_day == today_str:
                keep_today.append(rline if rline.endswith(b"\n") else rline + b"\n")
            else:
                older_by_day.setdefault(ev_day, []).append(rline if rline.endswith(b"\n") else rline + b"\n")
        if older_by_day:
            for old_day, lines_for_day in sorted(older_by_day.items()):
                try:
                    old_dt = date.fromisoformat(old_day)
                except ValueError:
                    old_dt = today_date
                if (today_date - old_dt).days <= AUDIT_RETENTION_DAYS:
                    daily_target = audit_dir / f"retention_events-{old_day}.jsonl"
                    existing_bytes = b""
                    dst_st, _ = _safe_lstat_optional(daily_target)
                    if dst_st is not None:
                        try:
                            existing_bytes = daily_target.read_bytes()
                        except OSError:
                            _raise_cleanup_error("AUDIT_WRITE_FAILED")
                    missing_lines = [ln for ln in lines_for_day if ln not in existing_bytes]
                    if missing_lines:
                        _write_or_append_0600_fsync(daily_target, b"".join(missing_lines), truncate=False)
            new_active = b"".join(keep_today)
            if new_active:
                _write_or_append_0600_fsync(active_file, new_active, truncate=True)
            else:
                # Truncate active file cleanly via atomic empty 0600 replacement.
                tmp_empty = audit_dir / f".retention_events.jsonl.{uuid.uuid4().hex}.tmp"
                try:
                    efd = os.open(tmp_empty, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    os.fsync(efd)
                    os.close(efd)
                    os.replace(tmp_empty, active_file)
                except OSError:
                    _raise_cleanup_error("AUDIT_WRITE_FAILED")

    # Probe active & daily file writability with a 0-byte open check so unwritable filesystems fail before deletion.
    for probe_name in ("retention_events.jsonl", f"retention_events-{today_str}.jsonl"):
        probe_path = audit_dir / probe_name
        pfd = -1
        try:
            pfd = os.open(
                probe_path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            pfst = os.fstat(pfd)
            if not stat.S_ISREG(pfst.st_mode) or stat.S_IMODE(pfst.st_mode) != 0o600:
                _raise_cleanup_error("AUDIT_WRITE_FAILED")
            os.fsync(pfd)
        except RetentionCleanupError:
            raise
        except OSError:
            _raise_cleanup_error("AUDIT_WRITE_FAILED")
        finally:
            if pfd >= 0:
                try:
                    os.close(pfd)
                except OSError:
                    _raise_cleanup_error("AUDIT_WRITE_FAILED")


def append_zero_pii_audit_event(
    audit_dir: Path,
    *,
    eval_now_utc: datetime,
    event_code: str,
    reason_code: str,
    tenant_hash: str,
    object_hash: str,
    object_type: str,
) -> dict[str, str]:
    """Write and ``fsync`` a strict 7-field Zero-PII ``0600`` audit record BEFORE any mutation/deletion."""
    if not re.fullmatch(r"\A[0-9a-f]{64}\Z", tenant_hash) or not re.fullmatch(r"\A[0-9a-f]{64}\Z", object_hash):
        _raise_cleanup_error("AUDIT_WRITE_FAILED")
    record = {
        "event_utc": _format_utc_z(eval_now_utc),
        "policy_version": POLICY_VERSION,
        "event_code": event_code,
        "reason_code": reason_code,
        "tenant_hash": tenant_hash,
        "object_hash": object_hash,
        "object_type": object_type,
    }
    if tuple(record.keys()) != _AUDIT_STRICT_KEYS:
        _raise_cleanup_error("AUDIT_WRITE_FAILED")
    encoded = (json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    if b"/" in encoded or b"SYN-" in encoded:
        _raise_cleanup_error("ZERO_PII_REPORT_VIOLATION")

    prepare_and_rotate_audit_dir(audit_dir, eval_now_utc=eval_now_utc)
    today_str = eval_now_utc.astimezone(timezone.utc).strftime("%Y-%m-%d")
    _write_or_append_0600_fsync(audit_dir / f"retention_events-{today_str}.jsonl", encoded, truncate=False)
    _write_or_append_0600_fsync(audit_dir / "retention_events.jsonl", encoded, truncate=False)
    return record


def _validate_out_of_volume_dest(
    dest_path: str | Path,
    *,
    runs_root: Path,
    env: Mapping[str, Any] | None,
) -> Path:
    lex = _lexical_or_cleanup_error(dest_path, invalid_code="SNAPSHOT_ARCHIVE_INVALID")
    _check_no_symlink_or_cleanup_error(lex, symlink_code="SNAPSHOT_ARCHIVE_INVALID")
    _check_not_legacy_or_cleanup_error(lex, env=env, symlink_code="SNAPSHOT_ARCHIVE_INVALID")
    _check_disjoint_from_runs_or_cleanup_error(
        lex,
        runs_root,
        overlap_code="SNAPSHOT_ARCHIVE_INVALID",
        symlink_code="SNAPSHOT_ARCHIVE_INVALID",
    )
    parent = lex.parent
    pst, pio = _safe_lstat_optional(parent)
    if pio or pst is None or not os.path.isdir(parent):
        _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
    ost, oio = _safe_lstat_optional(lex)
    if oio or ost is not None:
        _raise_cleanup_error("OUTPUT_EXISTS" if ost is not None else "SNAPSHOT_ARCHIVE_INVALID")
    return lex


def create_out_of_volume_tenant_snapshot(
    runs_dir: str | Path,
    namespace: str,
    archive_out: str | Path,
    *,
    receipt_out: str | Path | None = None,
    now_utc: datetime | str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Create a mode-``0600`` out-of-volume tar.gz snapshot and SHA-256 manifest receipt for one tenant."""
    src = env if env is not None else os.environ
    synth_only = is_synthetic_instance_only(env=src)
    validated_ns = validate_strict_cli_namespace(namespace, synthetic_only=synth_only)
    validated_runs = validate_runs_dir_readonly(runs_dir, env=src)
    eval_dt, _cs = _resolve_now_utc(now_utc)
    validated_archive = _validate_out_of_volume_dest(archive_out, runs_root=validated_runs, env=src)
    validated_receipt: Path | None = None
    if receipt_out is not None:
        validated_receipt = _validate_out_of_volume_dest(receipt_out, runs_root=validated_runs, env=src)
        if validated_receipt == validated_archive:
            _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")

    if validated_ns == "default":
        runs_parent = validated_runs
        sessions_parent = validated_runs / "sessions"
        run_skip = RESERVED_ROOT_NAMES
    else:
        u_root = validated_runs / "users" / validated_ns
        runs_parent = u_root / "runs"
        sessions_parent = u_root / "sessions"
        run_skip = frozenset()

    file_digests: dict[str, dict[str, Any]] = {}
    run_ids: list[str] = []
    session_ids: list[str] = []

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
        if os.path.lexists(runs_parent):
            rp_st, rp_io = _safe_lstat_optional(runs_parent)
            if rp_io or rp_st is None or stat.S_ISLNK(rp_st.st_mode) or not stat.S_ISDIR(rp_st.st_mode):
                _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
            for entry in sorted(os.scandir(runs_parent), key=lambda e: e.name):
                if entry.name in run_skip or not RUN_ID.fullmatch(entry.name):
                    continue
                rdir = Path(entry.path)
                _tsha, _tb, has_sym, has_io = _compute_tree_manifest_with_io_state(rdir)
                if has_sym or has_io or os.path.islink(rdir) or not rdir.is_dir():
                    _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
                run_ids.append(entry.name)
                for dirpath, dirnames, filenames in os.walk(rdir, topdown=True, followlinks=False):
                    dirnames.sort()
                    filenames.sort()
                    cur = Path(dirpath)
                    for fn in filenames:
                        fp = cur / fn
                        fst = os.lstat(fp)
                        if stat.S_ISLNK(fst.st_mode) or not stat.S_ISREG(fst.st_mode):
                            _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
                        arc_rel = f"runs/{entry.name}/{fp.relative_to(rdir).as_posix()}"
                        raw_b = fp.read_bytes()
                        file_digests[arc_rel] = {
                            "size_bytes": len(raw_b),
                            "sha256": hashlib.sha256(raw_b).hexdigest(),
                        }
                        ti = tarfile.TarInfo(name=arc_rel)
                        ti.size = len(raw_b)
                        ti.mode = 0o600
                        ti.mtime = int(eval_dt.timestamp())
                        tf.addfile(ti, io.BytesIO(raw_b))

        if os.path.lexists(sessions_parent):
            sp_st, sp_io = _safe_lstat_optional(sessions_parent)
            if sp_io or sp_st is None or stat.S_ISLNK(sp_st.st_mode) or not stat.S_ISDIR(sp_st.st_mode):
                _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
            for entry in sorted(os.scandir(sessions_parent), key=lambda e: e.name):
                if not SESSION_ID.fullmatch(entry.name):
                    continue
                sdir = Path(entry.path)
                _tsha, _tb, has_sym, has_io = _compute_tree_manifest_with_io_state(sdir)
                if has_sym or has_io or os.path.islink(sdir) or not sdir.is_dir():
                    _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
                session_ids.append(entry.name)
                for dirpath, dirnames, filenames in os.walk(sdir, topdown=True, followlinks=False):
                    dirnames.sort()
                    filenames.sort()
                    cur = Path(dirpath)
                    for fn in filenames:
                        fp = cur / fn
                        fst = os.lstat(fp)
                        if stat.S_ISLNK(fst.st_mode) or not stat.S_ISREG(fst.st_mode):
                            _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
                        arc_rel = f"sessions/{entry.name}/{fp.relative_to(sdir).as_posix()}"
                        raw_b = fp.read_bytes()
                        file_digests[arc_rel] = {
                            "size_bytes": len(raw_b),
                            "sha256": hashlib.sha256(raw_b).hexdigest(),
                        }
                        ti = tarfile.TarInfo(name=arc_rel)
                        ti.size = len(raw_b)
                        ti.mode = 0o600
                        ti.mtime = int(eval_dt.timestamp())
                        tf.addfile(ti, io.BytesIO(raw_b))

    archive_bytes = buf.getvalue()
    archive_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    manifest_canonical = json.dumps(file_digests, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    snapshot_tree_sha256 = hashlib.sha256(manifest_canonical).hexdigest()

    fd = -1
    try:
        fd = os.open(
            validated_archive,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        os.write(fd, archive_bytes)
        os.fsync(fd)
    except OSError:
        _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
    finally:
        if fd >= 0:
            os.close(fd)

    receipt = {
        "schema_version": "emulatrx-retention-snapshot-receipt-v1",
        "created_utc": _format_utc_z(eval_dt),
        "user_namespace": validated_ns,
        "archive_path": str(validated_archive),
        "archive_size_bytes": len(archive_bytes),
        "archive_sha256": archive_sha256,
        "snapshot_tree_manifest_sha256": snapshot_tree_sha256,
        "run_count": len(run_ids),
        "session_count": len(session_ids),
        "total_file_count": len(file_digests),
        "total_payload_bytes": sum(int(v["size_bytes"]) for v in file_digests.values()),
        "files": file_digests,
    }
    if validated_receipt is not None:
        r_bytes = (json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        rfd = -1
        try:
            rfd = os.open(
                validated_receipt,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            if hasattr(os, "fchmod"):
                os.fchmod(rfd, 0o600)
            os.write(rfd, r_bytes)
            os.fsync(rfd)
        except OSError:
            _raise_cleanup_error("SNAPSHOT_ARCHIVE_INVALID")
        finally:
            if rfd >= 0:
                os.close(rfd)
    return receipt


def verify_out_of_volume_tenant_snapshot(
    receipt_or_path: dict[str, Any] | str | Path,
    *,
    restore_dir: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify out-of-volume snapshot archive SHA-256 and isolated byte-for-byte restore fidelity."""
    src = env if env is not None else os.environ
    if isinstance(receipt_or_path, (str, Path)):
        rec_lex = _lexical_or_cleanup_error(receipt_or_path, invalid_code="SNAPSHOT_VERIFICATION_FAILED")
        _check_no_symlink_or_cleanup_error(rec_lex, symlink_code="SNAPSHOT_VERIFICATION_FAILED")
        _check_not_legacy_or_cleanup_error(rec_lex, env=src, symlink_code="SNAPSHOT_VERIFICATION_FAILED")
        loaded, kind = _read_regular_json_dict(rec_lex)
        if kind != "ok" or loaded is None:
            _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")
        receipt = loaded
    elif isinstance(receipt_or_path, dict):
        receipt = receipt_or_path
    else:
        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")

    if receipt.get("schema_version") != "emulatrx-retention-snapshot-receipt-v1":
        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")
    raw_arch = receipt.get("archive_path")
    expected_arch_sha = receipt.get("archive_sha256")
    expected_tree_sha = receipt.get("snapshot_tree_manifest_sha256")
    expected_files = receipt.get("files")
    if (
        not isinstance(raw_arch, str)
        or not isinstance(expected_arch_sha, str)
        or not re.fullmatch(r"\A[0-9a-f]{64}\Z", expected_arch_sha)
        or not isinstance(expected_tree_sha, str)
        or not re.fullmatch(r"\A[0-9a-f]{64}\Z", expected_tree_sha)
        or not isinstance(expected_files, dict)
    ):
        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")

    arch_lex = _lexical_or_cleanup_error(raw_arch, invalid_code="SNAPSHOT_VERIFICATION_FAILED")
    _check_no_symlink_or_cleanup_error(arch_lex, symlink_code="SNAPSHOT_VERIFICATION_FAILED")
    _check_not_legacy_or_cleanup_error(arch_lex, env=src, symlink_code="SNAPSHOT_VERIFICATION_FAILED")
    ast_res, aio = _safe_lstat_optional(arch_lex)
    if aio or ast_res is None or stat.S_ISLNK(ast_res.st_mode) or not stat.S_ISREG(ast_res.st_mode):
        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")

    try:
        actual_arch_sha = _sha256(arch_lex)
    except OSError:
        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")
    if actual_arch_sha != expected_arch_sha:
        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")

    @contextmanager
    def _target_restore_root():
        if restore_dir is not None:
            r_lex = _lexical_or_cleanup_error(restore_dir, invalid_code="SNAPSHOT_VERIFICATION_FAILED")
            _check_no_symlink_or_cleanup_error(r_lex, symlink_code="SNAPSHOT_VERIFICATION_FAILED")
            _check_not_legacy_or_cleanup_error(r_lex, env=src, symlink_code="SNAPSHOT_VERIFICATION_FAILED")
            r_lex.mkdir(mode=0o700, parents=True, exist_ok=True)
            yield r_lex
        else:
            with tempfile.TemporaryDirectory(prefix="emulatrx-snap-verify-") as tmp_d:
                yield Path(tmp_d)

    restored_files: dict[str, dict[str, Any]] = {}
    with _target_restore_root() as target_dir:
        try:
            with tarfile.open(arch_lex, mode="r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or member.issym() or member.islnk():
                        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")
                    rel_parts = Path(member.name).parts
                    if not rel_parts or any(p in ("", ".", "..") for p in rel_parts):
                        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")
                    if rel_parts[0] not in ("runs", "sessions") or len(rel_parts) < 3:
                        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")
                    extracted_stream = tf.extractfile(member)
                    if extracted_stream is None:
                        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")
                    data = extracted_stream.read()
                    dest_fp = target_dir.joinpath(*rel_parts)
                    dest_fp.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    dest_fp.write_bytes(data)
                    os.chmod(dest_fp, 0o600)
                    norm_rel = "/".join(rel_parts)
                    restored_files[norm_rel] = {
                        "size_bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
        except RetentionCleanupError:
            raise
        except (OSError, tarfile.TarError):
            _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")

    if restored_files != expected_files:
        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")
    recomputed_tree_sha = hashlib.sha256(
        json.dumps(restored_files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recomputed_tree_sha != expected_tree_sha:
        _raise_cleanup_error("SNAPSHOT_VERIFICATION_FAILED")

    return {
        "verified": True,
        "archive_sha256": actual_arch_sha,
        "snapshot_tree_manifest_sha256": recomputed_tree_sha,
        "verified_file_count": len(restored_files),
    }


def _has_corrupt_json_or_symlink_in_tree(root_dir: Path) -> bool:
    """Return True if ``root_dir`` contains any symlink, unreadable entry, or malformed ``*.json`` file."""
    rst, rio = _safe_lstat_optional(root_dir)
    if rio or rst is None or stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
        return True
    try:
        for dirpath, dirnames, filenames in os.walk(root_dir, topdown=True, followlinks=False):
            cur = Path(dirpath)
            for name in list(dirnames) + list(filenames):
                child = cur / name
                cst, cio = _safe_lstat_optional(child)
                if cio or cst is None or stat.S_ISLNK(cst.st_mode):
                    return True
                if stat.S_ISREG(cst.st_mode) and name.endswith(".json"):
                    try:
                        raw = child.read_text(encoding="utf-8")
                        json.loads(
                            raw,
                            parse_constant=lambda _c: (_ for _ in ()).throw(ValueError("non-finite")),
                        )
                    except (OSError, UnicodeError, ValueError):
                        return True
    except OSError:
        return True
    return False


def _is_genuinely_missing_legacy_run_timestamps(
    rdir: Path,
    *,
    namespace: str,
    eval_now_utc: datetime,
    terminal_ttl_seconds: int,
) -> bool:
    """Return True ONLY for pre-B2 terminal demo run dirs with valid JSON, zero malformed/skewed timestamps, and st_mtime >= TTL."""
    rst, rio = _safe_lstat_optional(rdir)
    if rio or rst is None or stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
        return False
    if (eval_now_utc.timestamp() - float(rst.st_mtime)) < float(terminal_ttl_seconds):
        return False
    if _has_corrupt_json_or_symlink_in_tree(rdir):
        return False

    status_path = rdir / "status.json"
    st_lstat, st_io = _safe_lstat_optional(status_path)
    if st_io:
        return False
    if st_lstat is None:
        return True
    if stat.S_ISLNK(st_lstat.st_mode) or not stat.S_ISREG(st_lstat.st_mode):
        return False

    st_dict, st_kind = _read_regular_json_dict(status_path)
    if st_kind != "ok" or st_dict is None:
        return False

    recorded_ns = st_dict.get("user_namespace")
    if recorded_ns is not None and recorded_ns != "" and recorded_ns != namespace:
        return False

    if "state" in st_dict:
        raw_state = st_dict.get("state")
        if not isinstance(raw_state, str) or raw_state in INFLIGHT_STATES or raw_state not in TERMINAL_STATES:
            return False

    parsed_ts: dict[str, datetime] = {}
    for key in RUN_STATUS_TIMESTAMP_KEYS:
        if key not in st_dict:
            continue
        dt = parse_strict_utc_iso(st_dict[key])
        if dt is None:
            return False
        if (eval_now_utc - dt).total_seconds() < -float(MAX_CLOCK_SKEW_SECONDS):
            return False
        if (eval_now_utc - dt).total_seconds() < float(terminal_ttl_seconds):
            return False
        parsed_ts[key] = dt

    ordered_pairs = (
        ("queued_utc", "started_utc"),
        ("queued_utc", "finished_utc"),
        ("queued_utc", "interrupted_utc"),
        ("started_utc", "finished_utc"),
        ("started_utc", "interrupted_utc"),
    )
    for earlier_key, later_key in ordered_pairs:
        if earlier_key in parsed_ts and later_key in parsed_ts:
            if parsed_ts[later_key] < parsed_ts[earlier_key]:
                return False

    return "queued_utc" not in parsed_ts or "finished_utc" not in parsed_ts


def _is_genuinely_missing_legacy_session_timestamps(
    sdir: Path,
    *,
    namespace: str,
    eval_now_utc: datetime,
    terminal_ttl_seconds: int,
) -> bool:
    """Return True ONLY for pre-B2 demo session dirs with valid JSON, zero malformed/skewed timestamps, and st_mtime >= TTL."""
    sst, sio = _safe_lstat_optional(sdir)
    if sio or sst is None or stat.S_ISLNK(sst.st_mode) or not stat.S_ISDIR(sst.st_mode):
        return False
    if (eval_now_utc.timestamp() - float(sst.st_mtime)) < float(terminal_ttl_seconds):
        return False
    if _has_corrupt_json_or_symlink_in_tree(sdir):
        return False

    meta_path = sdir / "session_meta.json"
    m_lstat, m_io = _safe_lstat_optional(meta_path)
    if m_io:
        return False
    if m_lstat is None:
        return True
    if stat.S_ISLNK(m_lstat.st_mode) or not stat.S_ISREG(m_lstat.st_mode):
        return False

    meta, meta_kind = _read_regular_json_dict(meta_path)
    if meta_kind != "ok" or meta is None:
        return False

    rec_ns = meta.get("user_namespace")
    if rec_ns is not None and rec_ns != "" and rec_ns != namespace:
        return False

    parsed_ts: dict[str, datetime] = {}
    for key in SESSION_META_TIMESTAMP_KEYS:
        if key not in meta:
            continue
        dt = parse_strict_utc_iso(meta[key])
        if dt is None:
            return False
        if (eval_now_utc - dt).total_seconds() < -float(MAX_CLOCK_SKEW_SECONDS):
            return False
        if (eval_now_utc - dt).total_seconds() < float(terminal_ttl_seconds):
            return False
        parsed_ts[key] = dt

    if "created_utc" in parsed_ts:
        for later_key in ("updated_utc", "last_referenced_utc"):
            if later_key in parsed_ts and parsed_ts[later_key] < parsed_ts["created_utc"]:
                return False

    return any(req_key not in parsed_ts for req_key in SESSION_META_TIMESTAMP_KEYS)


def _collect_namespace_apply_plan(
    runs_root: Path,
    namespace: str,
    *,
    eval_now_utc: datetime,
    salt: str,
    env: dict[str, str] | None,
    terminal_ttl_seconds: int = DEFAULT_RUNTIME_RETENTION_SECONDS,
    pending_ack_protect_seconds: int = PENDING_ACK_PROTECT_SECONDS,
    hard_ceiling_seconds: int = DEFAULT_RUNTIME_RETENTION_SECONDS + HARD_CEILING_SECONDS,
    purge_legacy_missing_timestamps: bool = False,
) -> dict[str, Any]:
    """Evaluate a single namespace under lock, returning both dry-run summary/entries and raw paths for Apply."""
    ns_summary, ns_entries, ns_counters = _scan_namespace_readonly(
        runs_root,
        namespace,
        eval_now_utc=eval_now_utc,
        salt=salt,
        env=env,
        terminal_ttl_seconds=terminal_ttl_seconds,
        pending_ack_protect_seconds=pending_ack_protect_seconds,
        hard_ceiling_seconds=hard_ceiling_seconds,
    )
    if namespace == "default":
        runs_parent = runs_root
        sessions_parent = runs_root / "sessions"
        skip_in_runs = RESERVED_ROOT_NAMES
    else:
        u_root = runs_root / "users" / namespace
        runs_parent = u_root / "runs"
        sessions_parent = u_root / "sessions"
        skip_in_runs = frozenset()

    run_dir_by_hash: dict[str, tuple[str, Path]] = {}
    if os.path.lexists(runs_parent) and not os.path.islink(runs_parent) and runs_parent.is_dir():
        try:
            with os.scandir(runs_parent) as it:
                for entry in it:
                    if entry.name in skip_in_runs or not RUN_ID.fullmatch(entry.name):
                        continue
                    ep = Path(entry.path)
                    if not os.path.islink(ep) and ep.is_dir():
                        run_dir_by_hash[hash_object(salt, namespace, "run", entry.name)] = (entry.name, ep)
        except OSError:
            pass

    sess_dir_by_hash: dict[str, tuple[str, Path]] = {}
    if os.path.lexists(sessions_parent) and not os.path.islink(sessions_parent) and sessions_parent.is_dir():
        try:
            with os.scandir(sessions_parent) as it:
                for entry in it:
                    if not SESSION_ID.fullmatch(entry.name):
                        continue
                    ep = Path(entry.path)
                    if not os.path.islink(ep) and ep.is_dir():
                        sess_dir_by_hash[hash_object(salt, namespace, "session", entry.name)] = (entry.name, ep)
        except OSError:
            pass

    if purge_legacy_missing_timestamps:
        promoted_runs = 0
        promoted_sessions = 0
        promoted_anomalies = 0
        for obj in ns_entries:
            if obj["decision"] != "FAIL_CLOSED_SKIP":
                continue
            if obj["object_type"] == "run" and obj["reason_code"] == "MISSING_OR_INVALID_TERMINAL_TIMESTAMP":
                pair = run_dir_by_hash.get(obj["object_hash"])
                if pair is None:
                    continue
                _rid, rdir = pair
                if _is_genuinely_missing_legacy_run_timestamps(
                    rdir,
                    namespace=namespace,
                    eval_now_utc=eval_now_utc,
                    terminal_ttl_seconds=terminal_ttl_seconds,
                ):
                    obj["decision"] = "WOULD_EVICT_TTL"
                    promoted_runs += 1
                    promoted_anomalies += 1
            elif obj["object_type"] == "session" and obj["reason_code"] == "MISSING_OR_INVALID_SESSION_TIMESTAMP":
                if int(obj.get("referenced_by_protected_run_count") or 0) > 0:
                    continue
                pair = sess_dir_by_hash.get(obj["object_hash"])
                if pair is None:
                    continue
                _sid, sdir = pair
                if _is_genuinely_missing_legacy_session_timestamps(
                    sdir,
                    namespace=namespace,
                    eval_now_utc=eval_now_utc,
                    terminal_ttl_seconds=terminal_ttl_seconds,
                ):
                    obj["decision"] = "WOULD_EVICT_TTL"
                    promoted_sessions += 1
                    promoted_anomalies += 1
        if promoted_anomalies:
            ns_summary = dict(ns_summary)
            ns_summary["runs_would_evict"] = int(ns_summary["runs_would_evict"]) + promoted_runs
            ns_summary["sessions_would_evict"] = int(ns_summary["sessions_would_evict"]) + promoted_sessions
            ns_summary["fail_closed_anomalies"] = max(0, int(ns_summary["fail_closed_anomalies"]) - promoted_anomalies)

    has_blocking_anomaly = (
        ns_counters["cross_tenant_count"] > 0
        or any(
            e["decision"] == "FAIL_CLOSED_BLOCK"
            or e["reason_code"] in ("SYMLINK_DETECTED_FAIL_CLOSED", "CROSS_TENANT_INVARIANT_VIOLATION")
            for e in ns_entries
        )
    )
    return {
        "ns_summary": ns_summary,
        "ns_entries": ns_entries,
        "ns_counters": ns_counters,
        "run_dir_by_hash": run_dir_by_hash,
        "sess_dir_by_hash": sess_dir_by_hash,
        "has_blocking_anomaly": has_blocking_anomaly,
    }


def _collect_expired_tickets_for_apply(
    runs_root: Path,
    *,
    scope_mode: str,
    target_namespace: str | None,
    eval_now_utc: datetime,
    salt: str,
) -> tuple[dict[str, list[tuple[str, Path, dict[str, Any]]]], bool]:
    """Collect expired valid ``upload_tickets/*.json`` grouped by tenant namespace, plus symlink/IO block flag."""
    tickets_dir = runs_root / "upload_tickets"
    td_st, td_io = _safe_lstat_optional(tickets_dir)
    if td_io:
        return {}, True
    if td_st is None:
        return {}, False
    if stat.S_ISLNK(td_st.st_mode) or not stat.S_ISDIR(td_st.st_mode):
        return {}, True

    grouped: dict[str, list[tuple[str, Path, dict[str, Any]]]] = {}
    blocked = False
    try:
        with os.scandir(tickets_dir) as it:
            entries = sorted(list(it), key=lambda e: e.name)
    except OSError:
        return {}, True

    for entry in entries:
        ep = Path(entry.path)
        est, e_io = _safe_lstat_optional(ep)
        if e_io or est is None or stat.S_ISLNK(est.st_mode):
            blocked = True
            continue
        if not stat.S_ISREG(est.st_mode) or not entry.name.endswith(".json"):
            continue
        stem = entry.name[:-5]
        if not TICKET_STEM_RE.fullmatch(stem):
            continue
        record, rec_kind = _read_regular_json_dict(ep)
        if rec_kind in ("io_error", "symlink"):
            blocked = True
            continue
        if record is None:
            continue
        raw_tns = record.get("user_namespace")
        if (
            not isinstance(raw_tns, str)
            or raw_tns == ""
            or raw_tns in RESERVED_ROOT_NAMES
            or not USER_NAMESPACE_RE.fullmatch(raw_tns)
        ):
            continue
        exp_dt, anchor_field = _parse_ticket_expiration(record, eval_now_utc=eval_now_utc)
        if exp_dt is None:
            continue
        if scope_mode == "single_namespace" and raw_tns != target_namespace:
            continue
        if (eval_now_utc - exp_dt).total_seconds() > 0.0:
            grouped.setdefault(raw_tns, []).append(
                (
                    stem,
                    ep,
                    {
                        "tenant_hash": hash_tenant(salt, raw_tns),
                        "object_hash": hash_object(salt, raw_tns, "upload_ticket", stem),
                        "anchor_field": anchor_field,
                        "size_bytes": int(est.st_size),
                    },
                )
            )
    return grouped, blocked


def evaluate_or_apply_retention(
    runs_dir: str | Path | None = None,
    *,
    apply: bool = False,
    namespace: str | None = None,
    all_namespaces: bool = False,
    now_utc: datetime | str | None = None,
    audit_salt_file: str | Path | None = None,
    audit_dir: str | Path | None = None,
    lock_dir: str | Path | None = None,
    lock_timeout_seconds: float | None = None,
    retention_seconds: int | None = None,
    hard_ceiling_seconds: int | None = None,
    purge_legacy_missing_timestamps: bool = False,
    verify_snapshot_receipt: dict[str, Any] | str | Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute controlled 168h (configurable) retention in Zero-Write Dry-Run or Audited Fail-Closed Apply mode."""
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_cleanup_error("INTERNAL_CLEANUP_ERROR")
    env_dict = dict(src)

    try:
        validate_synthetic_instance_env(env=env_dict)
        synth_only = is_synthetic_instance_only(env=env_dict)
        startup_purge_off = is_startup_purge_disabled(env=env_dict)
    except RuntimeError:
        _raise_cleanup_error("SYNTHETIC_ISOLATION_VIOLATION")

    if synth_only and purge_legacy_missing_timestamps:
        _raise_cleanup_error("SYNTHETIC_INSTANCE_ONLY")

    has_ns = namespace is not None
    if (has_ns and all_namespaces) or (not has_ns and not all_namespaces):
        _raise_cleanup_error("INVALID_USER_NAMESPACE")

    validated_ns: str | None = None
    if has_ns:
        validated_ns = validate_strict_cli_namespace(namespace, synthetic_only=synth_only)
        scope_mode = "single_namespace"
    else:
        scope_mode = "all_namespaces"

    eff_ttl, eff_pending_ack, eff_hard_ceiling = resolve_retention_window_parameters(
        retention_seconds,
        hard_ceiling_seconds,
        default_retention_seconds=DEFAULT_RUNTIME_RETENTION_SECONDS,
        env=env_dict,
    )
    eval_dt, clock_source = _resolve_now_utc(now_utc)
    validated_runs_root = validate_runs_dir_readonly(runs_dir, env=env_dict)

    if verify_snapshot_receipt is not None:
        verify_out_of_volume_tenant_snapshot(verify_snapshot_receipt, env=env_dict)

    paused, pause_invalid, _pause_reasons = resolve_retention_pause_state(env=env_dict)
    if apply and pause_invalid:
        _raise_cleanup_error("RETENTION_PAUSED_INVALID_FAIL_CLOSED")

    dry_run_active, dry_run_invalid = resolve_effective_dry_run_state(env=env_dict)
    if dry_run_invalid:
        if apply:
            _raise_cleanup_error("RETENTION_DRY_RUN_INVALID_FAIL_CLOSED")
        # In pure dry-run mode, fall through with dry_run=True.

    if not apply:
        dry_rep = evaluate_retention_dryrun(
            validated_runs_root,
            namespace=validated_ns,
            all_namespaces=all_namespaces,
            now_utc=eval_dt,
            audit_salt_file=audit_salt_file,
            retention_seconds=eff_ttl,
            hard_ceiling_seconds=eff_hard_ceiling,
            env=env_dict,
        )
        if not purge_legacy_missing_timestamps or dry_rep.get("retention_paused"):
            return dry_rep
        # Opt-in --purge-legacy-missing-timestamps dry-run preview (read-only).
        preview_salt, _sm, _sfp = resolve_audit_salt(audit_salt_file=audit_salt_file, env=env_dict)
        preview_ns = [validated_ns] if validated_ns is not None else _discover_namespaces_readonly(
            validated_runs_root,
            ticket_namespaces=set(),
            salt=preview_salt,
        )[0]
        rewritten_ns: list[dict[str, Any]] = []
        rewritten_objs: list[dict[str, Any]] = []
        for ns_item in preview_ns:
            p_plan = _collect_namespace_apply_plan(
                validated_runs_root,
                ns_item,
                eval_now_utc=eval_dt,
                salt=preview_salt,
                env=env_dict,
                terminal_ttl_seconds=eff_ttl,
                pending_ack_protect_seconds=eff_pending_ack,
                hard_ceiling_seconds=eff_hard_ceiling,
                purge_legacy_missing_timestamps=True,
            )
            rewritten_ns.append(p_plan["ns_summary"])
            rewritten_objs.extend(p_plan["ns_entries"])
        dry_rep = dict(dry_rep)
        dry_rep["namespace_summaries"] = rewritten_ns
        dry_rep["objects"] = rewritten_objs
        dry_rep["summary"] = dict(dry_rep["summary"])
        dry_rep["summary"]["would_evict_ttl_count"] = sum(1 for o in rewritten_objs if o["decision"] == "WOULD_EVICT_TTL")
        dry_rep["summary"]["would_reclaim_bytes"] = sum(
            int(o["object_bytes"]) for o in rewritten_objs if o["decision"] in EVICTION_DECISIONS
        )
        dry_rep["summary"]["fail_closed_anomalies"] = sum(
            1 for o in rewritten_objs if o["decision"] in ("FAIL_CLOSED_SKIP", "FAIL_CLOSED_BLOCK")
        )
        serialize_dryrun_report(dry_rep)
        return dry_rep

    # Apply mode hard gates:
    if paused:
        # Paused state performs zero writes and zero deletions immediately.
        paused_rep = evaluate_retention_dryrun(
            validated_runs_root,
            namespace=validated_ns,
            all_namespaces=all_namespaces,
            now_utc=eval_dt,
            audit_salt_file=audit_salt_file,
            retention_seconds=eff_ttl,
            hard_ceiling_seconds=eff_hard_ceiling,
            env=env_dict,
        )
        paused_rep["mode"] = MODE_APPLY_AUDITED
        return paused_rep

    if dry_run_active:
        _raise_cleanup_error("RETENTION_DRY_RUN_ENABLED")

    validated_lock_dir = resolve_retention_lock_dir(validated_runs_root, lock_dir=lock_dir, env=env_dict)
    validated_audit_dir = resolve_audit_dir(validated_runs_root, audit_dir=audit_dir, env=env_dict)
    salt, salt_fp = resolve_apply_audit_salt(
        validated_audit_dir=validated_audit_dir,
        eval_now_utc=eval_dt,
        audit_salt_file=audit_salt_file,
        env=env_dict,
    )
    prepare_and_rotate_audit_dir(validated_audit_dir, eval_now_utc=eval_dt)

    # Pre-scan upload_tickets & namespaces before entering per-tenant locks.
    ticket_items_ro, ticket_namespaces = _scan_upload_tickets_readonly(
        validated_runs_root,
        scope_mode=scope_mode,
        target_namespace=validated_ns,
        eval_now_utc=eval_dt,
        salt=salt,
    )
    expired_tickets_by_ns, tickets_blocked = _collect_expired_tickets_for_apply(
        validated_runs_root,
        scope_mode=scope_mode,
        target_namespace=validated_ns,
        eval_now_utc=eval_dt,
        salt=salt,
    )

    extra_root_anomalies: list[dict[str, Any]] = []
    extra_orphans = 0
    if scope_mode == "single_namespace":
        assert validated_ns is not None
        namespaces_to_scan = [validated_ns]
    else:
        namespaces_to_scan, extra_root_anomalies, extra_orphans = _discover_namespaces_readonly(
            validated_runs_root,
            ticket_namespaces=ticket_namespaces,
            salt=salt,
        )

    root_has_blocking_anomaly = any(
        ae["decision"] == "FAIL_CLOSED_BLOCK" or ae["reason_code"] == "SYMLINK_DETECTED_FAIL_CLOSED"
        for ae in extra_root_anomalies
    )

    actual_deleted_count = 0
    actual_interrupted_count = 0
    actual_reclaimed_bytes = 0
    audit_events_written = 0
    namespace_summaries: list[dict[str, Any]] = []
    ns_summary_by_name: dict[str, dict[str, Any]] = {}
    all_objects: list[dict[str, Any]] = []
    total_orphans = extra_orphans
    total_cross_tenant = 0

    def _hot_abort_if_paused_or_dry() -> bool:
        p_now, p_inv, _ = resolve_retention_pause_state(env=env_dict)
        if p_inv:
            _raise_cleanup_error("RETENTION_PAUSED_INVALID_FAIL_CLOSED")
        if p_now:
            return True
        d_now, d_inv = resolve_effective_dry_run_state(env=env_dict)
        if d_inv:
            _raise_cleanup_error("RETENTION_DRY_RUN_INVALID_FAIL_CLOSED")
        if d_now:
            _raise_cleanup_error("RETENTION_DRY_RUN_ENABLED")
        return False

    aborted_by_hot_pause = False
    for ns in namespaces_to_scan:
        if _hot_abort_if_paused_or_dry():
            aborted_by_hot_pause = True
            break

        with acquire_tenant_dual_lock(
            validated_runs_root,
            ns,
            shared=False,
            timeout_seconds=lock_timeout_seconds,
            lock_dir=validated_lock_dir,
            env=env_dict,
        ):
            if _hot_abort_if_paused_or_dry():
                aborted_by_hot_pause = True
                break

            plan = _collect_namespace_apply_plan(
                validated_runs_root,
                ns,
                eval_now_utc=eval_dt,
                salt=salt,
                env=env_dict,
                terminal_ttl_seconds=eff_ttl,
                pending_ack_protect_seconds=eff_pending_ack,
                hard_ceiling_seconds=eff_hard_ceiling,
                purge_legacy_missing_timestamps=purge_legacy_missing_timestamps,
            )
            ns_sum = plan["ns_summary"]
            ns_entries = plan["ns_entries"]
            ns_counters = plan["ns_counters"]
            run_dir_by_hash = plan["run_dir_by_hash"]
            sess_dir_by_hash = plan["sess_dir_by_hash"]

            if not root_has_blocking_anomaly and not plan["has_blocking_anomaly"]:
                # 1) Mark >30m in-flight runs as interrupted (audit-first, atomic status.json with finished_utc).
                interrupted_any_in_ns = False
                for obj in ns_entries:
                    if obj["object_type"] != "run" or obj["decision"] != "WOULD_MARK_INTERRUPTED":
                        continue
                    if _hot_abort_if_paused_or_dry():
                        aborted_by_hot_pause = True
                        break
                    target_pair = run_dir_by_hash.get(obj["object_hash"])
                    if target_pair is None:
                        continue
                    _rid, rdir = target_pair
                    _tsha, _tb, sub_sym, sub_io = _compute_tree_manifest_with_io_state(rdir)
                    if sub_sym or sub_io:
                        continue
                    st_dict, st_kind = _read_regular_json_dict(rdir / "status.json")
                    if st_kind != "ok" or st_dict is None or st_dict.get("state") not in INFLIGHT_STATES:
                        continue
                    append_zero_pii_audit_event(
                        validated_audit_dir,
                        eval_now_utc=eval_dt,
                        event_code="INFLIGHT_MARKED_INTERRUPTED",
                        reason_code="INFLIGHT_TIMEOUT_30M_WOULD_INTERRUPT",
                        tenant_hash=obj["tenant_hash"],
                        object_hash=obj["object_hash"],
                        object_type="run",
                    )
                    audit_events_written += 1
                    now_iso = _format_utc_z(eval_dt)
                    updated_status = dict(
                        st_dict,
                        state="interrupted",
                        stage="interrupted",
                        interrupted_utc=now_iso,
                        finished_utc=now_iso,
                        error="In-flight 30m retention protection window exceeded",
                    )
                    if (
                        parse_strict_utc_iso(updated_status.get("queued_utc")) is None
                        and parse_strict_utc_iso(updated_status.get("started_utc")) is not None
                    ):
                        updated_status["queued_utc"] = updated_status["started_utc"]
                    try:
                        _atomic_write_bytes(rdir / "status.json", _bytes(updated_status))
                    except OSError:
                        _raise_cleanup_error("STATUS_TRANSITION_WRITE_FAILED")
                    actual_interrupted_count += 1
                    interrupted_any_in_ns = True

                if aborted_by_hot_pause:
                    namespace_summaries.append(ns_sum)
                    ns_summary_by_name[ns] = ns_sum
                    all_objects.extend(ns_entries)
                    total_orphans += ns_counters["orphan_count"]
                    total_cross_tenant += ns_counters["cross_tenant_count"]
                    break

                # Re-evaluate namespace after marking timed-out inflight runs interrupted so newly terminal runs
                # anchor linked sessions to their fresh finished_utc instead of prematurely evicting linked sessions.
                if interrupted_any_in_ns:
                    refreshed_plan = _collect_namespace_apply_plan(
                        validated_runs_root,
                        ns,
                        eval_now_utc=eval_dt,
                        salt=salt,
                        env=env_dict,
                        terminal_ttl_seconds=eff_ttl,
                        pending_ack_protect_seconds=eff_pending_ack,
                        hard_ceiling_seconds=eff_hard_ceiling,
                        purge_legacy_missing_timestamps=purge_legacy_missing_timestamps,
                    )
                    if refreshed_plan["has_blocking_anomaly"]:
                        namespace_summaries.append(refreshed_plan["ns_summary"])
                        ns_summary_by_name[ns] = refreshed_plan["ns_summary"]
                        all_objects.extend(refreshed_plan["ns_entries"])
                        total_orphans += refreshed_plan["ns_counters"]["orphan_count"]
                        total_cross_tenant += refreshed_plan["ns_counters"]["cross_tenant_count"]
                        continue
                    exec_entries = refreshed_plan["ns_entries"]
                    run_dir_by_hash = refreshed_plan["run_dir_by_hash"]
                    sess_dir_by_hash = refreshed_plan["sess_dir_by_hash"]
                else:
                    exec_entries = ns_entries

                # 2) Evict eligible runs (audit-first, zero silent error suppression).
                for obj in exec_entries:
                    if obj["object_type"] != "run" or obj["decision"] not in EVICTION_DECISIONS:
                        continue
                    if _hot_abort_if_paused_or_dry():
                        aborted_by_hot_pause = True
                        break
                    target_pair = run_dir_by_hash.get(obj["object_hash"])
                    if target_pair is None:
                        continue
                    _rid, rdir = target_pair
                    _tsha, r_bytes, sub_sym, sub_io = _compute_tree_manifest_with_io_state(rdir)
                    if sub_sym or sub_io or os.path.islink(rdir) or not rdir.is_dir():
                        continue
                    ev_code = (
                        "FORCED_EVICTION"
                        if obj["decision"] == "WOULD_FORCE_EVICT_24H"
                        else ("EVICTED_SOFT_QUOTA" if obj["decision"] == "WOULD_EVICT_SOFT_QUOTA" else "EVICTED_TTL")
                    )
                    append_zero_pii_audit_event(
                        validated_audit_dir,
                        eval_now_utc=eval_dt,
                        event_code=ev_code,
                        reason_code=obj["reason_code"],
                        tenant_hash=obj["tenant_hash"],
                        object_hash=obj["object_hash"],
                        object_type="run",
                    )
                    audit_events_written += 1
                    try:
                        shutil.rmtree(rdir)
                    except OSError:
                        try:
                            append_zero_pii_audit_event(
                                validated_audit_dir,
                                eval_now_utc=eval_dt,
                                event_code="DELETE_FAILED",
                                reason_code=obj["reason_code"],
                                tenant_hash=obj["tenant_hash"],
                                object_hash=obj["object_hash"],
                                object_type="run",
                            )
                        except Exception:
                            pass
                        _raise_cleanup_error("DELETE_EXECUTION_FAILED")
                    actual_deleted_count += 1
                    actual_reclaimed_bytes += r_bytes

                if not aborted_by_hot_pause:
                    # 3) Evict eligible sessions (audit-first, zero silent error suppression).
                    for obj in exec_entries:
                        if obj["object_type"] != "session" or obj["decision"] not in EVICTION_DECISIONS:
                            continue
                        if _hot_abort_if_paused_or_dry():
                            aborted_by_hot_pause = True
                            break
                        target_pair = sess_dir_by_hash.get(obj["object_hash"])
                        if target_pair is None:
                            continue
                        _sid, sdir = target_pair
                        _tsha, s_bytes, sub_sym, sub_io = _compute_tree_manifest_with_io_state(sdir)
                        if sub_sym or sub_io or os.path.islink(sdir) or not sdir.is_dir():
                            continue
                        ev_code = (
                            "FORCED_EVICTION"
                            if obj["decision"] == "WOULD_FORCE_EVICT_24H"
                            else ("EVICTED_SOFT_QUOTA" if obj["decision"] == "WOULD_EVICT_SOFT_QUOTA" else "EVICTED_TTL")
                        )
                        append_zero_pii_audit_event(
                            validated_audit_dir,
                            eval_now_utc=eval_dt,
                            event_code=ev_code,
                            reason_code=obj["reason_code"],
                            tenant_hash=obj["tenant_hash"],
                            object_hash=obj["object_hash"],
                            object_type="session",
                        )
                        audit_events_written += 1
                        try:
                            shutil.rmtree(sdir)
                        except OSError:
                            try:
                                append_zero_pii_audit_event(
                                    validated_audit_dir,
                                    eval_now_utc=eval_dt,
                                    event_code="DELETE_FAILED",
                                    reason_code=obj["reason_code"],
                                    tenant_hash=obj["tenant_hash"],
                                    object_hash=obj["object_hash"],
                                    object_type="session",
                                )
                            except Exception:
                                pass
                            _raise_cleanup_error("DELETE_EXECUTION_FAILED")
                        actual_deleted_count += 1
                        actual_reclaimed_bytes += s_bytes

                if not aborted_by_hot_pause and not tickets_blocked and ns in expired_tickets_by_ns:
                    # 4) Unlink expired unconsumed upload_tickets/*.json for this tenant (audit-first).
                    for _stem, tpath, tmeta in expired_tickets_by_ns[ns]:
                        if _hot_abort_if_paused_or_dry():
                            aborted_by_hot_pause = True
                            break
                        tst, tio = _safe_lstat_optional(tpath)
                        if tio or tst is None or stat.S_ISLNK(tst.st_mode) or not stat.S_ISREG(tst.st_mode):
                            continue
                        append_zero_pii_audit_event(
                            validated_audit_dir,
                            eval_now_utc=eval_dt,
                            event_code="EVICTED_TTL",
                            reason_code="EXPIRED_UPLOAD_TICKET_ORPHAN",
                            tenant_hash=tmeta["tenant_hash"],
                            object_hash=tmeta["object_hash"],
                            object_type="upload_ticket",
                        )
                        audit_events_written += 1
                        try:
                            tpath.unlink()
                        except OSError:
                            try:
                                append_zero_pii_audit_event(
                                    validated_audit_dir,
                                    eval_now_utc=eval_dt,
                                    event_code="DELETE_FAILED",
                                    reason_code="EXPIRED_UPLOAD_TICKET_ORPHAN",
                                    tenant_hash=tmeta["tenant_hash"],
                                    object_hash=tmeta["object_hash"],
                                    object_type="upload_ticket",
                                )
                            except Exception:
                                pass
                            _raise_cleanup_error("DELETE_EXECUTION_FAILED")
                        actual_deleted_count += 1
                        actual_reclaimed_bytes += int(tst.st_size)

            namespace_summaries.append(ns_sum)
            ns_summary_by_name[ns] = ns_sum
            all_objects.extend(ns_entries)
            total_orphans += ns_counters["orphan_count"]
            total_cross_tenant += ns_counters["cross_tenant_count"]

        if aborted_by_hot_pause:
            break

    if extra_root_anomalies:
        all_objects.extend(extra_root_anomalies)
        if "default" in ns_summary_by_name:
            ns_summary_by_name["default"]["fail_closed_anomalies"] += len(extra_root_anomalies)

    for t_ns, t_entry, t_is_anom in ticket_items_ro:
        all_objects.append(t_entry)
        total_orphans += 1
        if t_is_anom and t_ns in ns_summary_by_name:
            ns_summary_by_name[t_ns]["fail_closed_anomalies"] += 1

    post_tree_sha, _post_bytes, post_sym, post_io = _compute_tree_manifest_with_io_state(validated_runs_root)
    fail_closed_anomalies = sum(
        1 for o in all_objects if o["decision"] in ("FAIL_CLOSED_SKIP", "FAIL_CLOSED_BLOCK")
    )
    protected_eviction_candidates = sum(
        1
        for o in all_objects
        if o["decision"] in EVICTION_DECISIONS
        and o["reason_code"]
        in (
            "PROTECTED_INFLIGHT_UNDER_30M",
            "PROTECTED_PENDING_ACK_UNDER_4H",
            "PROTECTED_REFERENCED_BY_ACTIVE_OR_UNACKED_RUN",
        )
    )
    quota_exhausted_protected_namespaces = sum(
        1
        for ns_s in namespace_summaries
        if ns_s["protected_runs_at_or_above_hard_cap"] or ns_s["protected_sessions_at_or_above_hard_cap"]
    )

    blocking_reasons: list[str] = []
    if aborted_by_hot_pause:
        blocking_reasons.append("RETENTION_PAUSED")
    if fail_closed_anomalies > 0 or post_sym or post_io or tickets_blocked:
        blocking_reasons.append("FAIL_CLOSED_ANOMALIES_PRESENT")
    if total_cross_tenant > 0:
        blocking_reasons.append("CROSS_TENANT_CANDIDATES_DETECTED")
    if protected_eviction_candidates > 0:
        blocking_reasons.append("PROTECTED_EVICTION_CANDIDATES_DETECTED")

    gate_verdict = (
        "PAUSED"
        if (aborted_by_hot_pause and len(blocking_reasons) == 1)
        else ("FAIL_CLOSED_BLOCKED" if blocking_reasons else "PASS_APPLIED")
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "policy_version": POLICY_VERSION,
        "mode": MODE_APPLY_AUDITED,
        "status": "paused" if aborted_by_hot_pause else "ok",
        "evaluated_at_utc": _format_utc_z(eval_dt),
        "clock_source": clock_source,
        "scope_mode": scope_mode,
        "retention_paused": aborted_by_hot_pause,
        "startup_purge_disabled": startup_purge_off,
        "synthetic_instance_only": synth_only,
        "salt_mode": "configured_secret",
        "salt_fingerprint_sha256": salt_fp,
        "runs_root_tree_manifest_sha256": post_tree_sha,
        "gate_verdict": gate_verdict,
        "blocking_reasons": blocking_reasons,
        "policy_parameters": {
            "terminal_ttl_seconds": eff_ttl,
            "inflight_max_seconds": INFLIGHT_MAX_SECONDS,
            "pending_ack_protect_seconds": eff_pending_ack,
            "hard_ceiling_seconds": eff_hard_ceiling,
            "soft_max_runs_per_user": SOFT_MAX_RUNS_PER_USER,
            "soft_max_sessions_per_user": SOFT_MAX_SESSIONS_PER_USER,
            "hard_protected_max_runs_per_user": HARD_PROTECTED_MAX_RUNS_PER_USER,
            "hard_protected_max_sessions_per_user": HARD_PROTECTED_MAX_SESSIONS_PER_USER,
            "max_clock_skew_seconds": MAX_CLOCK_SKEW_SECONDS,
        },
        "summary": {
            "namespaces_scanned": len(namespace_summaries),
            "runs_scanned": sum(1 for o in all_objects if o["object_type"] == "run"),
            "sessions_scanned": sum(1 for o in all_objects if o["object_type"] == "session"),
            "orphan_entries_scanned": total_orphans,
            "keep_protected_count": sum(1 for o in all_objects if o["decision"] == "KEEP_PROTECTED"),
            "keep_within_ttl_count": sum(1 for o in all_objects if o["decision"] == "KEEP_WITHIN_TTL"),
            "would_mark_interrupted_count": sum(1 for o in all_objects if o["decision"] == "WOULD_MARK_INTERRUPTED"),
            "would_evict_ttl_count": sum(1 for o in all_objects if o["decision"] == "WOULD_EVICT_TTL"),
            "would_evict_soft_quota_count": sum(1 for o in all_objects if o["decision"] == "WOULD_EVICT_SOFT_QUOTA"),
            "would_force_evict_24h_count": sum(1 for o in all_objects if o["decision"] == "WOULD_FORCE_EVICT_24H"),
            "would_reclaim_bytes": sum(int(o["object_bytes"]) for o in all_objects if o["decision"] in EVICTION_DECISIONS),
            "fail_closed_anomalies": fail_closed_anomalies,
            "cross_tenant_candidates": total_cross_tenant,
            "protected_eviction_candidates": protected_eviction_candidates,
            "quota_exhausted_protected_namespaces": quota_exhausted_protected_namespaces,
            "actual_interrupted_count": actual_interrupted_count,
            "actual_deleted_count": actual_deleted_count,
            "actual_reclaimed_bytes": actual_reclaimed_bytes,
            "audit_events_written": audit_events_written,
        },
        "namespace_summaries": namespace_summaries,
        "objects": all_objects,
    }
    serialize_dryrun_report(report)
    return report


def _emit_cleanup_blocked_stderr(error_code: str) -> None:
    static_code = error_code if error_code in CLEANUP_STATIC_ERROR_DETAILS else "INTERNAL_CLEANUP_ERROR"
    payload = {
        "status": "blocked",
        "error_code": static_code,
        "detail": CLEANUP_STATIC_ERROR_DETAILS[static_code],
    }
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _assert_report_zero_pii_and_zero_paths(encoded)
    sys.stderr.write(encoded.decode("utf-8") + "\n")
    sys.stderr.flush()


class _CleanupArgumentParser(argparse.ArgumentParser):
    def error(self, _message: str) -> NoReturn:
        _emit_cleanup_blocked_stderr("INVALID_CLI_ARGUMENTS")
        raise SystemExit(2)


def build_retention_cleanup_arg_parser() -> argparse.ArgumentParser:
    parser = _CleanupArgumentParser(
        prog="retention_cleanup",
        description=(
            "Controlled local 168h (configurable) retention maintenance CLI (EmulatRx-M1b Slice 2). "
            "CLI defaults to --dry-run unless --apply is passed; honors EMULATRX_RETENTION_DRY_RUN and EMULATRX_RETENTION_PAUSED."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Execute zero-write read-only dry-run (default CLI mode).")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Execute audited physical eviction (blocked when EMULATRX_RETENTION_DRY_RUN=1 or EMULATRX_RETENTION_PAUSED=1).",
    )
    parser.add_argument("--runs-dir", default=None, help="Runs data volume root (defaults to EMULATRX_RUNS_DIR).")
    parser.add_argument("--namespace", default=None, help="Target a single strict user namespace.")
    parser.add_argument("--all-namespaces", action="store_true", help="Target default and all valid named user namespaces.")
    parser.add_argument("--now-utc", default=None, help="Optional deterministic UTC ISO-8601 clock override.")
    parser.add_argument("--report-out", default=None, help="Optional out-of-volume exclusive 0600 report destination.")
    parser.add_argument(
        "--audit-salt-file",
        default=None,
        help="Optional mode-0400/0600 audit salt file (auto-persisted in EMULATRX_AUDIT_DIR/.audit_salt if unset).",
    )
    parser.add_argument("--audit-dir", default=None, help="Out-of-volume mode-0700 audit JSONL directory.")
    parser.add_argument("--lock-dir", default=None, help="Out-of-volume flock directory (defaults to EMULATRX_RETENTION_LOCK_DIR).")
    parser.add_argument("--lock-timeout-seconds", type=float, default=None, help="Per-tenant flock acquisition timeout in seconds.")
    parser.add_argument("--retention-seconds", type=int, default=None, help="Terminal retention window in seconds (default 604800 = 168h).")
    parser.add_argument("--hard-ceiling-seconds", type=int, default=None, help="Hard forced-eviction ceiling in seconds.")
    parser.add_argument(
        "--purge-legacy-missing-timestamps",
        action="store_true",
        help="Opt-in one-shot cleanup of pre-B2 directories missing persisted UTC timestamps whose st_mtime exceeds retention_seconds.",
    )
    parser.add_argument("--verify-snapshot-receipt", default=None, help="Verify out-of-volume snapshot receipt JSON before proceeding.")
    return parser


def retention_cleanup_cli_main(
    argv: list[str] | None = None,
    *,
    env: dict[str, str] | None = None,
) -> int:
    """Controlled local maintenance CLI entrypoint (zero HTTP/MCP exposure)."""
    src = env if env is not None else os.environ
    env_dict = dict(src)
    parser = build_retention_cleanup_arg_parser()
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if args.dry_run and args.apply:
            _raise_cleanup_error("INVALID_CLI_ARGUMENTS")
        apply_mode = bool(args.apply)

        validated_runs_dir = validate_runs_dir_readonly(args.runs_dir, env=env_dict)
        validated_out_path: Path | None = None
        if args.report_out is not None:
            validated_out_path = validate_report_out_path(
                args.report_out,
                runs_dir=validated_runs_dir,
                env=env_dict,
            )

        report = evaluate_or_apply_retention(
            validated_runs_dir,
            apply=apply_mode,
            namespace=args.namespace,
            all_namespaces=bool(args.all_namespaces),
            now_utc=args.now_utc,
            audit_salt_file=args.audit_salt_file,
            audit_dir=args.audit_dir,
            lock_dir=args.lock_dir,
            lock_timeout_seconds=args.lock_timeout_seconds,
            retention_seconds=args.retention_seconds,
            hard_ceiling_seconds=args.hard_ceiling_seconds,
            purge_legacy_missing_timestamps=bool(args.purge_legacy_missing_timestamps),
            verify_snapshot_receipt=args.verify_snapshot_receipt,
            env=env_dict,
        )
        payload_bytes = serialize_dryrun_report(report)
        if validated_out_path is not None:
            write_exclusive_0600_report(validated_out_path, payload_bytes, runs_dir=validated_runs_dir, env=env_dict)
    except ContractError as exc:
        _emit_cleanup_blocked_stderr(exc.code)
        return 2
    except Exception:
        _emit_cleanup_blocked_stderr("INTERNAL_CLEANUP_ERROR")
        return 2

    sys.stdout.write(payload_bytes.decode("utf-8"))
    sys.stdout.flush()
    return 0


class _SyntheticRunCancelled(Exception):
    """Cooperative stop for an in-flight synthetic preview subprocess."""


class TTERunner:
    def __init__(self, root, *, clock_fn: Callable[[], datetime] | None = None):
        validate_synthetic_instance_env()
        raw_root = Path(root).expanduser()
        if is_synthetic_instance_only():
            assert_disjoint_from_legacy_roots(raw_root)
            if os.path.islink(raw_root):
                raise RuntimeError("SYNTHETIC_ISOLATION_VIOLATION: runs root must not be a symlink")
        if is_blank_or_synthetic_volume_required():
            verify_volume_blank_or_synthetic(raw_root)
        self.root = raw_root.resolve()
        _mkdir_0700(self.root)
        self.sessions_root = self.root / "sessions"
        _mkdir_0700(self.sessions_root)
        slots = _bounded_int_env("EMULATRX_MAX_CONCURRENT_RUNS", 8, low=1, high=32)
        self._slot = threading.BoundedSemaphore(slots)
        self._synthetic_cancel_lock = threading.Lock()
        self._synthetic_cancel_events: dict[str, threading.Event] = {}
        self._synthetic_cancel_namespaces: dict[str, str] = {}
        self._maintenance = threading.Lock()
        self._clock_fn = clock_fn
        if is_startup_purge_disabled():
            self._mark_interrupted_on_startup()
        else:
            self.cleanup(startup=True)

    def _now_utc_dt(self) -> datetime:
        if self._clock_fn is not None:
            dt = self._clock_fn()
            utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
            return utc_dt.replace(microsecond=0)
        return datetime.fromtimestamp(time.time(), tz=timezone.utc).replace(microsecond=0)

    def _now_utc_iso(self) -> str:
        return _format_utc_z(self._now_utc_dt())

    def _monotonic_terminal_utc_iso(self, status: dict) -> str:
        now_dt = self._now_utc_dt()
        q_dt = parse_strict_utc_iso(status.get("queued_utc")) or parse_strict_utc_iso(status.get("started_utc"))
        if q_dt is not None and now_dt < q_dt:
            now_dt = q_dt
        return _format_utc_z(now_dt)

    def _user_lock(self, ns: str) -> threading.RLock:
        return _get_process_tenant_rlock(str(self.root), ns)

    @contextmanager
    def _tenant_lock(
        self,
        ns: str,
        *,
        shared: bool = False,
        timeout_seconds: float | None = None,
    ):
        with acquire_tenant_dual_lock(
            self.root,
            ns,
            shared=shared,
            timeout_seconds=timeout_seconds,
        ) as lock_dir:
            yield lock_dir

    def _count_active_tickets_for_namespace(self, ns: str, eval_dt: datetime) -> dict[str, Any]:
        tickets_dir = self.root / "upload_tickets"
        td_st, td_io = _safe_lstat_optional(tickets_dir)
        if td_io or td_st is None or stat.S_ISLNK(td_st.st_mode) or not stat.S_ISDIR(td_st.st_mode):
            return {"count": 0, "earliest_expires_dt": None}
        count = 0
        earliest_exp: datetime | None = None
        try:
            with os.scandir(tickets_dir) as it:
                entries = list(it)
        except OSError:
            return {"count": 0, "earliest_expires_dt": None}
        for entry in entries:
            if not entry.name.endswith(".json"):
                continue
            ep = Path(entry.path)
            record, rec_kind = _read_regular_json_dict(ep)
            if rec_kind != "ok" or record is None or record.get("user_namespace") != ns:
                continue
            exp_dt, _anchor = _parse_ticket_expiration(record, eval_now_utc=eval_dt)
            if exp_dt is not None and exp_dt >= eval_dt:
                count += 1
                if earliest_exp is None or exp_dt < earliest_exp:
                    earliest_exp = exp_dt
        return {"count": count, "earliest_expires_dt": earliest_exp}

    def _enforce_protected_quota_before_create(
        self,
        ns: str,
        *,
        include_active_tickets: bool = False,
    ) -> None:
        """Fail closed with HTTP 429 QUOTA_EXHAUSTED_PROTECTED when a tenant hits 120 protected runs or 80 protected sessions."""
        eval_dt = self._now_utc_dt()
        env_now = dict(os.environ)
        eff_ttl, eff_pending_ack, eff_hard_ceiling = resolve_retention_window_parameters(
            default_retention_seconds=DEFAULT_RUNTIME_RETENTION_SECONDS,
            env=env_now,
        )
        ns_summary, ns_entries, _counters = _scan_namespace_readonly(
            self.root,
            ns,
            eval_now_utc=eval_dt,
            salt="quota-probe-ephemeral-salt-0123456789abcdef",
            env=env_now,
            terminal_ttl_seconds=eff_ttl,
            pending_ack_protect_seconds=eff_pending_ack,
            hard_ceiling_seconds=eff_hard_ceiling,
        )
        ticket_info = (
            self._count_active_tickets_for_namespace(ns, eval_dt)
            if include_active_tickets
            else {"count": 0, "earliest_expires_dt": None}
        )
        runs_prot = int(ns_summary["runs_protected"])
        sess_prot = int(ns_summary["sessions_protected"]) + int(ticket_info["count"])
        if (
            runs_prot < HARD_PROTECTED_MAX_RUNS_PER_USER
            and sess_prot < HARD_PROTECTED_MAX_SESSIONS_PER_USER
        ):
            return

        release_candidates: list[datetime] = []
        for entry in ns_entries:
            if entry.get("object_type") != "run" or entry.get("decision") != "KEEP_PROTECTED":
                continue
            est_raw = entry.get("estimated_reclaim_utc")
            est_dt = parse_strict_utc_iso(est_raw) if isinstance(est_raw, str) else None
            if est_dt is not None:
                release_candidates.append(est_dt)
                continue
            if entry.get("reason_code") == "PROTECTED_INFLIGHT_UNDER_30M":
                age_val = entry.get("age_seconds")
                if isinstance(age_val, (int, float)):
                    rem = max(1.0, float(INFLIGHT_MAX_SECONDS) - float(age_val))
                    release_candidates.append(eval_dt + timedelta(seconds=rem))
        if ticket_info["earliest_expires_dt"] is not None:
            release_candidates.append(ticket_info["earliest_expires_dt"])

        earliest_dt = (
            min(release_candidates)
            if release_candidates
            else (eval_dt + timedelta(seconds=INFLIGHT_MAX_SECONDS))
        )
        earliest_iso = _format_utc_z(earliest_dt.replace(microsecond=0))
        retry_after_sec = max(1, int(math.ceil((earliest_dt - eval_dt).total_seconds())))
        remediation_zh = (
            "请先对已收妥的终态分析调用 acknowledge_tte_handback 释放 4h 未确认保护，"
            "或等待在途 30m / 终态 4h 保护窗口自然到期后再发起新建请求。"
        )
        detail = (
            f"[QUOTA_EXHAUSTED_PROTECTED] 当前租户受保护对象已达硬上限"
            f"（受保护运行 {runs_prot}/{HARD_PROTECTED_MAX_RUNS_PER_USER}，"
            f"受保护会话 {sess_prot}/{HARD_PROTECTED_MAX_SESSIONS_PER_USER}）。"
            f"预计最早保护释放时间：{earliest_iso}（约 {retry_after_sec} 秒后）。{remediation_zh}"
        )
        raise ContractError(
            "QUOTA_EXHAUSTED_PROTECTED",
            detail,
            extra={
                "error_code": "QUOTA_EXHAUSTED_PROTECTED",
                "protected_runs": runs_prot,
                "hard_protected_max_runs": HARD_PROTECTED_MAX_RUNS_PER_USER,
                "protected_sessions": sess_prot,
                "hard_protected_max_sessions": HARD_PROTECTED_MAX_SESSIONS_PER_USER,
                "expected_earliest_release_utc": earliest_iso,
                "retry_after_seconds": retry_after_sec,
                "remediation_hint_zh": remediation_zh,
            },
        )

    def _namespace(self, explicit: str | None = None) -> str:
        ns = resolve_user_namespace(explicit)
        if is_synthetic_instance_only() and ns != "default":
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例仅允许单命名空间 default，禁止多租户用户目录访问。",
            )
        return ns

    def _assert_contained(self, path: Path) -> Path:
        """Reject symlink escapes. The resolved path must stay inside ``self.root``."""
        root = self.root.resolve()
        err_code = "SYNTHETIC_INSTANCE_ONLY" if is_synthetic_instance_only() else "PATH_TRAVERSAL_BLOCKED"
        if os.path.islink(path):
            raise ContractError(err_code, "symlink traversal blocked")
        try:
            lex_rel = path.relative_to(self.root)
            cursor = self.root
            for part in lex_rel.parts:
                if part in ("", ".", ".."):
                    raise ContractError(err_code, "unsafe relative segment blocked")
                cursor = cursor / part
                if os.path.islink(cursor):
                    raise ContractError(err_code, "symlink traversal blocked")
        except ValueError:
            pass
        try:
            relative = path.resolve().relative_to(root)
        except ValueError as exc:
            raise ContractError(err_code, "resolved path escaped the runs root") from exc
        cursor = root
        for part in relative.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ContractError(err_code, "symlink traversal blocked")
        return cursor

    def _assert_run_artifact_contained(self, run_dir: Path, candidate: Path) -> Path:
        """Walk every component from ``self.root`` and ``run_dir`` to ``candidate`` and reject any symlink or escape."""
        err_code = "SYNTHETIC_INSTANCE_ONLY" if is_synthetic_instance_only() else "PATH_TRAVERSAL_BLOCKED"
        self._assert_contained(run_dir)
        try:
            rel_lex = candidate.relative_to(run_dir)
        except ValueError as exc:
            raise ContractError(err_code, "artifact path escaped run directory") from exc
        if not rel_lex.parts or any(part in ("", ".", "..") for part in rel_lex.parts):
            raise ContractError(err_code, "invalid relative artifact path")
        cursor = run_dir
        for part in rel_lex.parts:
            cursor = cursor / part
            if os.path.islink(cursor):
                raise ContractError(err_code, f"symlink component {part!r} blocked inside run directory")
        resolved_run = run_dir.resolve()
        resolved_cand = candidate.resolve()
        try:
            resolved_rel = resolved_cand.relative_to(resolved_run)
        except ValueError as exc:
            raise ContractError(err_code, "resolved artifact path escaped run directory") from exc
        walk = resolved_run
        for part in resolved_rel.parts:
            walk = walk / part
            if os.path.islink(walk):
                raise ContractError(err_code, "symlink traversal blocked")
        return resolved_cand

    def _is_contained_regular_artifact(self, run_dir: Path, rel_name: str) -> bool:
        target = run_dir / rel_name
        self._assert_run_artifact_contained(run_dir, target)
        return target.is_file() and not os.path.islink(target)

    def _user_dirs(self, ns: str) -> tuple[Path, Path]:
        """Return ``(sessions_dir, runs_dir)`` for a namespace.

        ``default`` keeps the historical layout (``<root>/sessions`` and ``<root>/<run_id>``)
        so existing white-box tests that read ``runner.sessions_root`` and ``runner.root / run_id``
        stay valid. Every other namespace is physically isolated under ``<root>/users/<ns>/``.
        """
        if ns == "default":
            return self.sessions_root, self.root
        users = self.root / "users"
        user_root = users / ns
        sessions = user_root / "sessions"
        runs = user_root / "runs"
        for directory in (users, user_root, sessions, runs):
            if directory.is_symlink():
                raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
            _mkdir_0700(directory)
            self._assert_contained(directory)
        return sessions, runs

    def _sessions_parent(self, ns: str | None = None) -> Path:
        sessions, _runs = self._user_dirs(self._namespace(ns))
        return sessions

    def _runs_parent(self, ns: str | None = None) -> Path:
        _sessions, runs = self._user_dirs(self._namespace(ns))
        return runs

    def _slot_wait_seconds(self) -> float:
        return _bounded_float_env("EMULATRX_SLOT_WAIT_SECONDS", 60.0, low=0.0, high=300.0)

    def _acquire_slot(self) -> None:
        if not self._slot.acquire(timeout=self._slot_wait_seconds()):
            raise ContractError("BUSY", "all TTE execution slots are busy")

    @contextmanager
    def execution_slot(self):
        """Hold one pool slot for a synchronous MCP analysis (CCW or inline TTE)."""
        self._enforce_protected_quota_before_create(self._namespace())
        self._acquire_slot()
        try:
            yield
        finally:
            self._slot.release()

    def _allocate_run_dir(self, ns: str) -> tuple[str, Path]:
        run_id = uuid.uuid4().hex
        parent = self._runs_parent(ns)
        path = parent / run_id
        if path.is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
        path.mkdir(mode=0o700)
        os.chmod(path, 0o700)
        self._assert_contained(path)
        return run_id, path

    def _allocate_published_run(self, ns: str, status_for) -> tuple[str, Path, dict]:
        """Create a run directory and its initial status while holding the per-tenant dual lock.

        ``cleanup`` takes the same per-tenant dual lock before inspecting or deleting a directory,
        so a brand-new run is never observed without ``status.json``.
        """
        with self._tenant_lock(ns, shared=False):
            self._enforce_protected_quota_before_create(ns)
            run_id, path = self._allocate_run_dir(ns)
            status = status_for(run_id)
            self._write_status(path, status)
            return run_id, path, status

    def _path(self, run_id, user_namespace: str | None = None):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ContractError("INVALID_RUN_ID", "invalid run ID")
        ns = self._namespace(user_namespace)
        path = self._runs_parent(ns) / run_id
        if path.is_symlink() or not path.is_dir():
            raise ContractError("RUN_NOT_FOUND", "RUN_NOT_FOUND")
        self._assert_contained(path)
        return path

    def _session_path(self, session_id: str, *, user_namespace: str | None = None) -> Path:
        if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
            raise ContractError("INVALID_SESSION_ID", "无效的会话编号。")
        ns = self._namespace(user_namespace)
        path = self._sessions_parent(ns) / session_id
        if path.is_symlink() or not path.is_dir():
            raise ContractError("SESSION_NOT_FOUND", "SESSION_NOT_FOUND")
        self._assert_contained(path)
        return path

    def _status(self, path):
        return json.loads((path / "status.json").read_text(encoding="utf-8"))

    def _write_status(self, path, status):
        _atomic_write_bytes(path / "status.json", _bytes(status))

    def _mark_interrupted_namespace(self, runs_parent: Path, ns: str, *, skip_names: frozenset[str]) -> None:
        """Startup-only recovery: mark queued/running/adopting runs as interrupted with persisted finished_utc and ZERO deletions."""
        with self._tenant_lock(ns, shared=False):
            if not runs_parent.is_dir() or runs_parent.is_symlink():
                return
            for path in runs_parent.iterdir():
                if path.name in skip_names:
                    continue
                if path.is_symlink() or not path.is_dir() or not RUN_ID.fullmatch(path.name):
                    continue
                status_file = path / "status.json"
                if status_file.is_symlink() or not status_file.is_file():
                    continue
                try:
                    status = self._status(path)
                except (OSError, ValueError):
                    continue
                if isinstance(status, dict) and status.get("state") in INFLIGHT_STATES:
                    fin_iso = self._monotonic_terminal_utc_iso(status)
                    if (
                        parse_strict_utc_iso(status.get("queued_utc")) is None
                        and parse_strict_utc_iso(status.get("started_utc")) is not None
                    ):
                        status["queued_utc"] = status["started_utc"]
                    status.update(
                        state="interrupted",
                        interrupted_utc=fin_iso,
                        finished_utc=fin_iso,
                        error="Server restarted before this run finished",
                    )
                    self._write_status(path, status)

    def _mark_interrupted_on_startup(self) -> None:
        assert_disjoint_from_legacy_roots(self.root)
        with self._maintenance:
            self._mark_interrupted_namespace(self.root, "default", skip_names=_LEGACY_ROOT_SKIP)
            users = self.root / "users"
            if users.is_symlink() or not users.is_dir():
                return
            for child in list(users.iterdir()):
                if child.is_symlink() or not child.is_dir():
                    continue
                if not USER_NAMESPACE_RE.fullmatch(child.name) or child.name in RESERVED_ROOT_NAMES:
                    continue
                self._mark_interrupted_namespace(child / "runs", child.name, skip_names=frozenset())

    def _list_active_namespaces_for_lock(self, *, namespace: str | None = None) -> list[str]:
        if namespace is not None:
            return [validate_strict_cli_namespace(namespace, synthetic_only=is_synthetic_instance_only())]
        found: list[str] = ["default"]
        users = self.root / "users"
        if not os.path.islink(users) and users.is_dir():
            for child in sorted(users.iterdir(), key=lambda p: p.name):
                if (
                    not os.path.islink(child)
                    and child.is_dir()
                    and child.name not in RESERVED_ROOT_NAMES
                    and USER_NAMESPACE_RE.fullmatch(child.name)
                ):
                    found.append(child.name)
        return found

    def run_retention_cleanup(
        self,
        *,
        apply: bool | None = None,
        namespace: str | None = None,
        all_namespaces: bool | None = None,
        now_utc: datetime | str | None = None,
        audit_salt_file: str | Path | None = None,
        audit_dir: str | Path | None = None,
        lock_dir: str | Path | None = None,
        lock_timeout_seconds: float | None = None,
        retention_seconds: int | None = None,
        hard_ceiling_seconds: int | None = None,
        purge_legacy_missing_timestamps: bool = False,
        verify_snapshot_receipt: dict[str, Any] | str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Controlled local retention maintenance entrypoint (zero HTTP/MCP exposure)."""
        eff_env = dict(os.environ if env is None else env)
        assert_disjoint_from_legacy_roots(self.root, env=eff_env)
        eff_now = now_utc if now_utc is not None else self._now_utc_dt()
        if namespace is not None:
            all_ns = False if all_namespaces is None else bool(all_namespaces)
        else:
            all_ns = True if all_namespaces is None else bool(all_namespaces)

        if apply is None:
            dry_active, dry_invalid = resolve_effective_dry_run_state(eff_env)
            eff_apply = not (dry_active or dry_invalid)
        else:
            eff_apply = bool(apply)

        if not eff_apply:
            for ns in self._list_active_namespaces_for_lock(namespace=namespace if not all_ns else None):
                with acquire_tenant_dual_lock(
                    self.root,
                    ns,
                    shared=False,
                    timeout_seconds=lock_timeout_seconds,
                    lock_dir=lock_dir,
                    env=eff_env,
                ):
                    pass
            return evaluate_or_apply_retention(
                self.root,
                apply=False,
                namespace=namespace,
                all_namespaces=all_ns,
                now_utc=eff_now,
                audit_salt_file=audit_salt_file,
                audit_dir=audit_dir,
                lock_dir=lock_dir,
                lock_timeout_seconds=lock_timeout_seconds,
                retention_seconds=retention_seconds,
                hard_ceiling_seconds=hard_ceiling_seconds,
                purge_legacy_missing_timestamps=purge_legacy_missing_timestamps,
                verify_snapshot_receipt=verify_snapshot_receipt,
                env=eff_env,
            )

        return evaluate_or_apply_retention(
            self.root,
            apply=True,
            namespace=namespace,
            all_namespaces=all_ns,
            now_utc=eff_now,
            audit_salt_file=audit_salt_file,
            audit_dir=audit_dir,
            lock_dir=lock_dir,
            lock_timeout_seconds=lock_timeout_seconds,
            retention_seconds=retention_seconds,
            hard_ceiling_seconds=hard_ceiling_seconds,
            purge_legacy_missing_timestamps=purge_legacy_missing_timestamps,
            verify_snapshot_receipt=verify_snapshot_receipt,
            env=eff_env,
        )

    def cleanup(
        self,
        startup: bool = False,
        *,
        namespace: str | None = None,
        now_utc: datetime | str | None = None,
        retention_seconds: int | None = None,
    ) -> dict[str, Any] | None:
        assert_disjoint_from_legacy_roots(self.root)
        if startup:
            self._mark_interrupted_on_startup()
            if is_startup_purge_disabled():
                return None

        paused, pause_invalid, _ = resolve_retention_pause_state()
        dry_active, dry_invalid = resolve_effective_dry_run_state()
        with self._maintenance:
            if paused or pause_invalid or dry_active or dry_invalid:
                return self.run_retention_cleanup(
                    apply=False,
                    namespace=namespace,
                    all_namespaces=(namespace is None),
                    now_utc=now_utc,
                    retention_seconds=retention_seconds,
                )
            return self.run_retention_cleanup(
                apply=True,
                namespace=namespace,
                all_namespaces=(namespace is None),
                now_utc=now_utc,
                retention_seconds=retention_seconds,
            )

    # ------------------------------------------------------------------
    # Session-Isolated Cohort Management (User-Cohort Track)
    # ------------------------------------------------------------------

    def save_session_cohort(
        self,
        raw_bytes: bytes,
        filename: str,
        *,
        session_id: str | None = None,
        user_note: str = "",
        sample_id: str | None = None,
        user_namespace: str | None = None,
    ) -> dict:
        ns = self._namespace(user_namespace)
        synth_only = is_synthetic_instance_only()
        canonical_sample_id: str | None = None
        synthetic_builtin_verified = False

        if synth_only:
            from emulatrx_tte.sample_cohorts import (
                SAMPLE_COHORT_SPECS,
                SAMPLE_ID_ALIASES,
                generate_sample_cohort_csv_bytes,
            )

            if (user_note or "").strip() != "":
                raise ContractError(
                    "SYNTHETIC_INSTANCE_ONLY",
                    "纯合成隔离实例禁止提交自由文本临床备注（user_note）。",
                )
            raw_sid = (sample_id or "").strip()
            canonical_sample_id = SAMPLE_ID_ALIASES.get(raw_sid, raw_sid)
            if not raw_sid or canonical_sample_id not in SAMPLE_COHORT_SPECS:
                raise ContractError(
                    "SYNTHETIC_INSTANCE_ONLY",
                    "纯合成隔离实例已硬锁关闭外部队列上传；请仅载入内置 SYN-* 合成样表或使用无数据模拟预演。",
                )
            expected_fname, expected_bytes = generate_sample_cohort_csv_bytes(
                canonical_sample_id,
                force_syn_ids=True,
            )
            if (
                len(raw_bytes) != len(expected_bytes)
                or hashlib.sha256(raw_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest()
            ):
                raise ContractError(
                    "SYNTHETIC_INSTANCE_ONLY",
                    "纯合成隔离实例拒绝非内置确定性 SYN-* 样表字节流。",
                )
            filename = expected_fname
            if session_id and SESSION_ID.fullmatch(session_id):
                existing_cand = self._sessions_parent(ns) / session_id
                if os.path.lexists(existing_cand):
                    verify_synthetic_session_record(existing_cand)

        sessions_parent = self._sessions_parent(ns)
        is_existing_session_dir = bool(
            session_id
            and SESSION_ID.fullmatch(session_id)
            and os.path.lexists(sessions_parent / session_id)
            and not os.path.islink(sessions_parent / session_id)
            and (sessions_parent / session_id).is_dir()
        )
        if not is_existing_session_dir:
            self._enforce_protected_quota_before_create(ns, include_active_tickets=True)

        if len(raw_bytes) > MAX_USER_COHORT_BYTES:
            raise ContractError("COHORT_FILE_TOO_LARGE", "上传数据文件超过 25 MB 限制。")

        df, delimiter, encoding = read_tabular_cohort_bytes(raw_bytes, filename=filename)
        assert_no_pii_columns(df.columns)
        input_sha = hashlib.sha256(raw_bytes).hexdigest()

        if synth_only:
            explicit_id_cols = {
                "synthetic_case_id",
                "subject_id",
                "__subject_id",
                "deid_patient_id",
                "case_no",
                "patient_id",
                "id",
            }
            matched_cols = [col for col in df.columns if str(col).strip().lower() in explicit_id_cols]
            if not matched_cols or len(df) == 0:
                raise ContractError(
                    "SYNTHETIC_INSTANCE_ONLY",
                    "纯合成隔离实例要求所有受试者主键列非空且以 SYN- 开头。",
                )
            for id_col in matched_cols:
                col_obj = df[id_col]
                if hasattr(col_obj, "ndim") and col_obj.ndim == 2:
                    for sub_idx in range(col_obj.shape[1]):
                        sub_series = col_obj.iloc[:, sub_idx].dropna().astype(str).str.strip()
                        if len(sub_series) != len(df) or not bool((sub_series.str.startswith("SYN-") & (sub_series.str.len() > 4)).all()):
                            raise ContractError(
                                "SYNTHETIC_INSTANCE_ONLY",
                                "纯合成隔离实例检测到非 SYN-* 受试者主键，已拒绝写入会话。",
                            )
                else:
                    id_series = col_obj.dropna().astype(str).str.strip()
                    if len(id_series) != len(df) or not bool((id_series.str.startswith("SYN-") & (id_series.str.len() > 4)).all()):
                        raise ContractError(
                            "SYNTHETIC_INSTANCE_ONLY",
                            "纯合成隔离实例检测到非 SYN-* 受试者主键，已拒绝写入会话。",
                        )
            synthetic_builtin_verified = True

        # Collect all non-whitelisted cohort strings & note identifiers so every outbound LLM call in this session enforces 0 leakage
        profile = profile_cohort_dataframe(df, filename=filename, input_sha256=input_sha)
        forbidden_list = _collect_cohort_forbidden_values(df, profile, user_note=user_note)
        forbidden_tokens = tuple(forbidden_list)
        default_mapping = recommend_column_mapping(profile)

        interpretation = interpret_cohort_profile(
            profile,
            user_note=user_note,
            forbidden_values=forbidden_tokens,
            default_mapping=default_mapping,
            sample_id=sample_id,
        )

        with self._tenant_lock(ns, shared=False):
            still_existing = bool(
                session_id
                and SESSION_ID.fullmatch(session_id)
                and os.path.lexists(sessions_parent / session_id)
                and not os.path.islink(sessions_parent / session_id)
                and (sessions_parent / session_id).is_dir()
            )
            if not still_existing:
                self._enforce_protected_quota_before_create(ns, include_active_tickets=True)
            saved = self._write_session_cohort(
                ns,
                sessions_parent,
                df_profile=(profile, interpretation, default_mapping, forbidden_list),
                raw_bytes=raw_bytes,
                filename=filename,
                session_id=session_id,
                user_note=user_note,
                sample_id=sample_id,
                canonical_sample_id=canonical_sample_id,
                synthetic_builtin_verified=synthetic_builtin_verified,
                input_sha=input_sha,
                delimiter=delimiter,
                encoding=encoding,
            )
        return saved

    def _write_session_cohort(
        self,
        ns: str,
        sessions_parent: Path,
        *,
        df_profile: tuple,
        raw_bytes: bytes,
        filename: str,
        session_id: str | None,
        user_note: str,
        sample_id: str | None,
        canonical_sample_id: str | None = None,
        synthetic_builtin_verified: bool = False,
        input_sha: str,
        delimiter: str,
        encoding: str,
    ) -> dict:
        profile, interpretation, default_mapping, forbidden_list = df_profile
        if session_id and SESSION_ID.fullmatch(session_id):
            sid = session_id
            sdir = sessions_parent / sid
            if os.path.lexists(sdir):
                if os.path.islink(sdir) or not sdir.is_dir():
                    raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
                raw_dir = sdir / "raw"
                if os.path.islink(raw_dir):
                    raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
                if raw_dir.is_dir():
                    shutil.rmtree(raw_dir)
            else:
                _mkdir_0700(sdir)
        else:
            sid = uuid.uuid4().hex
            sdir = sessions_parent / sid
            _mkdir_0700(sdir)
        self._assert_contained(sdir)
        os.chmod(sdir, 0o700)

        raw_dir = sdir / "raw"
        _mkdir_0700(raw_dir)
        safe_fname = SAFE_FILENAME_RE.sub("_", Path(filename).name).strip("_") or "cohort.csv"
        cohort_file = raw_dir / safe_fname
        _atomic_write_bytes(cohort_file, raw_bytes)

        now_iso = self._now_utc_iso()
        meta_path = sdir / "session_meta.json"
        prev_runs = []
        created_iso = now_iso
        if meta_path.is_file() and not os.path.islink(meta_path):
            try:
                prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                prev_runs = prev_meta.get("run_ids", [])
                prev_created = prev_meta.get("created_utc")
                if parse_strict_utc_iso(prev_created) is not None:
                    created_iso = str(prev_created)
            except Exception:
                prev_runs = []

        meta = {
            "session_id": sid,
            "user_namespace": ns,
            "filename": safe_fname,
            "cohort_relpath": f"raw/{safe_fname}",
            "input_sha256": input_sha,
            "detected_delimiter": delimiter,
            "detected_encoding": encoding,
            "sample_id": sample_id,
            "user_note": (user_note or "")[:300],
            "created_utc": created_iso,
            "updated_utc": now_iso,
            "last_referenced_utc": now_iso,
            "run_ids": prev_runs,
        }
        if synthetic_builtin_verified and canonical_sample_id:
            meta["synthetic_builtin_verified"] = True
            meta["canonical_sample_id"] = canonical_sample_id
        _atomic_write_bytes(sdir / "profile.json", _bytes(profile))
        _atomic_write_bytes(sdir / "interpretation.json", _bytes(interpretation))
        _atomic_write_bytes(sdir / "default_mapping.json", _bytes(default_mapping))
        _atomic_write_bytes(sdir / "forbidden_tokens.json", _bytes(forbidden_list))
        _atomic_write_bytes(meta_path, _bytes(meta))
        return {
            "session_id": sid,
            "user_namespace": ns,
            "meta": meta,
            "profile": profile,
            "interpretation": interpretation,
            "default_mapping": default_mapping,
        }

    def get_session(self, session_id: str) -> dict:
        ns = self._namespace()
        with self._tenant_lock(ns, shared=True):
            sdir = self._session_path(session_id, user_namespace=ns)
            try:
                meta = json.loads((sdir / "session_meta.json").read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                if is_synthetic_instance_only():
                    raise ContractError(
                        "SYNTHETIC_INSTANCE_ONLY",
                        "纯合成隔离实例拒绝读取元数据缺失或损坏的会话。",
                    ) from exc
                raise
            if is_synthetic_instance_only():
                meta = verify_synthetic_session_record(sdir, meta)
            profile = json.loads((sdir / "profile.json").read_text(encoding="utf-8"))
            interpretation = json.loads((sdir / "interpretation.json").read_text(encoding="utf-8"))
            default_mapping = json.loads((sdir / "default_mapping.json").read_text(encoding="utf-8"))
            cohort_path = sdir / meta["cohort_relpath"]
            return {
                "session_id": session_id,
                "cohort_path": cohort_path,
                "meta": meta,
                "profile": profile,
                "interpretation": interpretation,
                "default_mapping": default_mapping,
            }

    def issue_upload_ticket(self, filename: str = "cohort.csv") -> dict:
        """Reserve a single-use 600s upload ticket bound to the caller's user namespace without pre-creating an empty session directory."""
        if is_synthetic_instance_only():
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例已硬锁关闭外部文件与上传票据入口；请仅使用内置 SYN-* 合成样表或无数据模拟预演。",
            )
        ns = self._namespace()
        with self._tenant_lock(ns, shared=False):
            self._enforce_protected_quota_before_create(ns, include_active_tickets=True)
            ticket = secrets.token_urlsafe(32)
            session_id = uuid.uuid4().hex
            folder = self.root / "upload_tickets"
            if folder.is_symlink():
                raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
            _mkdir_0700(folder)
            self._assert_contained(folder)
            # Ensure tenant sessions parent directory exists without pre-creating a meta-less sessions/<session_id> dir.
            self._assert_contained(self._sessions_parent(ns))
            now_dt = self._now_utc_dt()
            exp_dt = now_dt + timedelta(seconds=UPLOAD_TICKET_TTL_SECONDS)
            record = {
                "ticket_id": ticket,
                "session_id": session_id,
                "filename": filename or "cohort.csv",
                "user_namespace": ns,
                "created_utc": _format_utc_z(now_dt),
                "expires_utc": _format_utc_z(exp_dt),
                "expires_at": now_dt.timestamp() + UPLOAD_TICKET_TTL_SECONDS,
                "used": False,
            }
            _atomic_write_private_json(folder / f"{ticket}.json", record)
            return record

    def consume_upload_ticket(self, ticket_id: str, raw: bytes, filename: str | None = None) -> dict:
        if is_synthetic_instance_only():
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例已硬锁关闭外部文件与上传票据入口；请仅使用内置 SYN-* 合成样表或无数据模拟预演。",
            )
        if not isinstance(ticket_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", ticket_id):
            raise ContractError("UPLOAD_TICKET_INVALID", "upload ticket is unknown or already used")
        path = self.root / "upload_tickets" / f"{ticket_id}.json"
        if path.is_symlink() or not path.is_file():
            raise ContractError("UPLOAD_TICKET_INVALID", "upload ticket is unknown or already used")
        record = json.loads(path.read_text(encoding="utf-8"))
        path.unlink()
        if self._now_utc_dt().timestamp() > float(record["expires_at"]):
            raise ContractError("UPLOAD_TICKET_EXPIRED", "upload ticket expired")
        chosen = filename or str(record.get("filename") or "cohort.csv")
        ns = str(record.get("user_namespace") or "default")
        return self.save_session_cohort(
            raw,
            chosen,
            session_id=record["session_id"],
            user_namespace=ns,
        )

    def _run_managed_synthetic_task(
        self,
        *,
        kind: str,
        initial_fields: dict[str, Any],
        compute_fn: Callable[[], dict[str, Any]],
        publish_fn: Callable[[Path, dict[str, Any], dict[str, Any]], dict[str, Any]],
        wait: bool = True,
    ) -> dict[str, Any]:
        """Run a synthetic_only engine task under unified slot, timeout, and cancel lifecycle."""
        ns = self._namespace()
        self._enforce_protected_quota_before_create(ns)
        self._acquire_slot()
        slot_lock = threading.Lock()
        slot_released = False

        def release_slot_once() -> None:
            nonlocal slot_released
            with slot_lock:
                if not slot_released:
                    slot_released = True
                    self._slot.release()

        try:
            now = self._now_utc_iso()

            def _initial(run_id: str) -> dict[str, Any]:
                return {
                    "run_id": run_id,
                    "user_namespace": ns,
                    "state": "queued" if not wait else "running",
                    "kind": kind,
                    "project_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                    "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                    "gate_status": None,
                    "stage": "queued" if not wait else "running",
                    "queued_utc": now,
                    "started_utc": now,
                    **initial_fields,
                }

            run_id, dest, status = self._allocate_published_run(ns, _initial)
            cancel_event = SyntheticRunCancelEvent()
            with self._synthetic_cancel_lock:
                self._synthetic_cancel_events[run_id] = cancel_event
                self._synthetic_cancel_namespaces[run_id] = ns
        except Exception:
            release_slot_once()
            raise

        timeout_seconds = (
            float(RUN_TIMEOUT_SECONDS)
            if float(RUN_TIMEOUT_SECONDS) != 90.0
            else _bounded_float_env(
                "EMULATRX_LONGITUDINAL_RUN_TIMEOUT_SECONDS",
                float(LONGITUDINAL_RUN_TIMEOUT_SECONDS),
                low=0.1,
                high=1800.0,
            )
        )
        deadline = time.monotonic() + timeout_seconds
        state_lock = threading.Lock()
        done_event = threading.Event()
        finalized = False
        terminal_result: dict[str, Any] | None = None
        terminal_error: BaseException | None = None

        def _mark_failed(
            stage: str,
            error_code: str,
            error_msg: str,
            *,
            exc_to_raise: BaseException | None = None,
            clear_cancel_registry: bool = True,
            tenant_lock_held: bool = False,
        ) -> None:
            nonlocal finalized, terminal_result, terminal_error
            with nullcontext() if tenant_lock_held else self._tenant_lock(ns, shared=False):
                with self._synthetic_cancel_lock:
                    with state_lock:
                        if finalized:
                            return
                        finalized = True
                        self._discard_partial_synthetic_artifacts(dest)
                        failed_status = dict(
                            status,
                            state="failed",
                            stage=stage,
                            error_code=error_code,
                            gate_status=None,
                            error=error_msg,
                            finished_utc=self._monotonic_terminal_utc_iso(status),
                        )
                        self._write_status(dest, failed_status)
                        if clear_cancel_registry:
                            self._synthetic_cancel_events.pop(run_id, None)
                            self._synthetic_cancel_namespaces.pop(run_id, None)
                        terminal_result = failed_status
                        if exc_to_raise is not None:
                            terminal_error = exc_to_raise
                        elif error_code == "RUN_CANCELLED":
                            terminal_error = ContractError(
                                "RUN_CANCELLED",
                                "synthetic run was cancelled",
                                extra={"run_id": run_id, "state": "failed", "stage": "cancelled"},
                            )
                        elif error_code == "RUN_TIMEOUT":
                            terminal_error = ContractError(
                                "RUN_TIMEOUT",
                                f"synthetic run exceeded {timeout_seconds:g} seconds",
                                extra={"run_id": run_id, "state": "failed", "stage": "timed_out"},
                            )

        def _record_failure(exc: Exception, *, tenant_lock_held: bool = False) -> None:
            if isinstance(exc, (SyntheticRunCancelledError, _SyntheticRunCancelled)):
                _mark_failed("cancelled", "RUN_CANCELLED", "运行已取消。", tenant_lock_held=tenant_lock_held)
            elif isinstance(exc, (subprocess.TimeoutExpired, TimeoutError)):
                _mark_failed(
                    "timed_out", "RUN_TIMEOUT",
                    f"运行超过 {int(timeout_seconds)} 秒，请减少队列行数或重抽样次数。",
                    tenant_lock_held=tenant_lock_held,
                )
            elif isinstance(exc, ContractError):
                _mark_failed("failed", exc.code, str(exc), exc_to_raise=exc, tenant_lock_held=tenant_lock_held)
            else:
                _mark_failed(
                    "failed", "RUN_FAILED", "运行在当前阶段失败；请检查方案、门禁或资源配额。",
                    exc_to_raise=exc, tenant_lock_held=tenant_lock_held,
                )

        def worker() -> None:
            nonlocal finalized, terminal_result, terminal_error
            try:
                with synthetic_execution_guard(cancel_event=cancel_event, deadline=deadline):
                    if not wait:
                        with self._tenant_lock(ns, shared=False):
                            with state_lock:
                                if finalized:
                                    return
                                status["state"] = "running"
                                status["stage"] = "running"
                                self._write_status(dest, status)
                    check_synthetic_execution_guard()
                    computed = compute_fn()
                    check_synthetic_execution_guard()
                    with self._tenant_lock(ns, shared=False):
                        try:
                            with self._synthetic_cancel_lock:
                                with state_lock:
                                    if finalized:
                                        return
                                    check_synthetic_execution_guard()
                                    published = publish_fn(dest, status, computed)
                                    check_synthetic_execution_guard()
                                    finalized = True
                                    terminal_result = published
                                    self._synthetic_cancel_events.pop(run_id, None)
                                    self._synthetic_cancel_namespaces.pop(run_id, None)
                        except Exception as exc:
                            # A completed status written by publish_fn must be rolled back
                            # before any concurrent reader can acquire the tenant lock.
                            _record_failure(exc, tenant_lock_held=True)
                            raise
            except Exception as exc:
                _record_failure(exc)
            finally:
                with self._synthetic_cancel_lock:
                    self._synthetic_cancel_events.pop(run_id, None)
                    self._synthetic_cancel_namespaces.pop(run_id, None)
                release_slot_once()
                done_event.set()

        def monitor_until_terminal() -> None:
            def cancelled_before_deadline() -> bool:
                return (
                    cancel_event.is_set()
                    and cancel_event.requested_at is not None
                    and cancel_event.requested_at < deadline
                )

            while not done_event.wait(timeout=0.05):
                if cancelled_before_deadline():
                    done_event.wait(timeout=0.15)
                    if not done_event.is_set():
                        # Mark terminal cancelled status promptly while keeping the slot
                        # and cancel registry occupied until worker() truly exits in finally.
                        _mark_failed(
                            "cancelled",
                            "RUN_CANCELLED",
                            "运行已取消。",
                            clear_cancel_registry=False,
                        )
                    return
                if time.monotonic() >= deadline:
                    done_event.wait(timeout=0.15)
                    if not done_event.is_set():
                        # A cancellation can arrive between the first check and the deadline.
                        # Keep its original attribution even if the worker is still unwinding.
                        if cancelled_before_deadline():
                            _mark_failed(
                                "cancelled", "RUN_CANCELLED", "运行已取消。",
                                clear_cancel_registry=False,
                            )
                        else:
                            _mark_failed(
                                "timed_out", "RUN_TIMEOUT",
                                f"运行超过 {int(timeout_seconds)} 秒，请减少队列行数或重抽样次数。",
                                clear_cancel_registry=False,
                            )
                    return

        ctx_worker = contextvars.copy_context()
        try:
            threading.Thread(target=ctx_worker.run, args=(worker,), daemon=True).start()
            if not wait:
                ctx_monitor = contextvars.copy_context()
                threading.Thread(target=ctx_monitor.run, args=(monitor_until_terminal,), daemon=True).start()
                return dict(status)
        except Exception:
            with self._synthetic_cancel_lock:
                self._synthetic_cancel_events.pop(run_id, None)
                self._synthetic_cancel_namespaces.pop(run_id, None)
            release_slot_once()
            raise

        monitor_until_terminal()
        if terminal_error is not None:
            raise terminal_error
        assert terminal_result is not None
        return terminal_result

    def run_ltmle_synthetic(
        self,
        protocol: dict,
        *,
        seed: int = 42,
        cases: int = 500,
        cohort_csv: str | None = None,
        wait: bool = True,
    ) -> dict:
        """Publish an aggregate synthetic LTMLE run under unified slot, timeout, cancel, and tenant lock."""
        from emulatrx_tte.ltmle import validate_ltmle_protocol, read_ltmle_cohort, generate_synthetic_ltmle_cohort, run_ltmle
        from emulatrx_tte.gformula import _needs_suppression
        validate_ltmle_protocol(protocol)
        if type(seed) is not int or not 0 <= seed < 2**32 or type(cases) is not int or not 100 <= cases <= 20000:
            raise ContractError("INVALID_LTMLE_PROTOCOL", "INVALID_LTMLE_PROTOCOL: invalid seed or cases")
        if cohort_csv is not None and (not isinstance(cohort_csv, str) or len(cohort_csv.encode("utf-8")) > 2_000_000):
            raise ContractError("INVALID_LTMLE_COHORT", "INVALID_LTMLE_COHORT: cohort_csv must be UTF-8 under 2 MB")
        validated_case_count: int | None = None
        if cohort_csv is not None:
            with tempfile.TemporaryDirectory(prefix="emulatrx-ltmle-check-") as chk:
                chk_path = Path(chk) / "cohort.csv"
                chk_path.write_text(cohort_csv, encoding="utf-8")
                data = read_ltmle_cohort(chk_path, protocol)
                validated_case_count = None if _needs_suppression(data, protocol) else len({r["subject_id"] for r in data})

        def _compute() -> dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="emulatrx-ltmle-") as tmp:
                temp = Path(tmp)
                protocol_path = temp / "protocol.json"
                _atomic_write_bytes(protocol_path, _bytes(protocol))
                cohort_path = temp / "cohort.csv"
                if cohort_csv is None:
                    generate_synthetic_ltmle_cohort(protocol_path, seed, cases, cohort_path)
                    data_inner = read_ltmle_cohort(cohort_path, protocol)
                    case_count = None if _needs_suppression(data_inner, protocol) else len({r["subject_id"] for r in data_inner})
                else:
                    cohort_path.write_text(cohort_csv, encoding="utf-8")
                    case_count = validated_case_count
                check_synthetic_execution_guard()
                output = temp / "output"
                try:
                    result, exit_code = run_ltmle(protocol_path, cohort_path, output)
                except GateBlockedError as exc:
                    result = {"error_code": exc.code}
                    exit_code = 3
                files = {source.name: source.read_bytes() for source in output.iterdir() if source.is_file() and not source.is_symlink()}
                return {"case_count": case_count, "exit_code": exit_code, "error_code": result.get("error_code"), "files": files}

        def _publish(dest: Path, status: dict[str, Any], computed: dict[str, Any]) -> dict[str, Any]:
            exit_code = computed["exit_code"]
            error_code = computed["error_code"]
            status.update(
                state="adopting",
                stage="adopting",
                gate_status="blocked" if exit_code == 3 else "passed",
                case_count=computed["case_count"],
            )
            self._write_status(dest, status)
            for name, raw in computed["files"].items():
                target = self._assert_run_artifact_contained(dest, dest / name)
                _atomic_write_bytes(target, raw)
            names = sorted(p.name for p in dest.iterdir() if p.name != "status.json")
            manifest = {"source_mode": "synthetic_only", "output_paths": names, "output_sha256": {name: _sha256(dest / name) for name in names}}
            _atomic_write_bytes(dest / "run_manifest.json", _bytes(manifest))
            status.update(
                state="blocked" if exit_code == 3 else "completed",
                stage="blocked" if exit_code == 3 else "completed",
                finished_utc=self._monotonic_terminal_utc_iso(status),
            )
            if error_code:
                status["error_code"] = error_code
            self._write_status(dest, status)
            if is_synthetic_instance_only():
                verify_synthetic_run_dir(dest)
            return {**status, "error_code": error_code, "available_artifacts": self.artifacts(status["run_id"], _status_override=status)}

        return self._run_managed_synthetic_task(
            kind="ltmle",
            initial_fields={"seed": seed, "case_count": validated_case_count if cohort_csv is not None else cases},
            compute_fn=_compute,
            publish_fn=_publish,
            wait=wait,
        )

    def run_gformula_synthetic(
        self,
        protocol: dict,
        *,
        seed: int = 42,
        cases: int = 500,
        cohort_csv: str | None = None,
        wait: bool = True,
    ) -> dict:
        """Publish an aggregate synthetic g-formula run under unified slot, timeout, cancel, and tenant lock."""
        from emulatrx_tte.gformula import validate_gformula_protocol, read_gformula_cohort, generate_synthetic_gformula_cohort, run_gformula, _needs_suppression
        validate_gformula_protocol(protocol)
        if type(seed) is not int or not 0 <= seed < 2**32 or type(cases) is not int or not 100 <= cases <= 20000:
            raise ContractError("INVALID_GFORMULA_PROTOCOL", "INVALID_GFORMULA_PROTOCOL: invalid seed or cases")
        if cohort_csv is not None and (not isinstance(cohort_csv, str) or len(cohort_csv.encode("utf-8")) > 2_000_000):
            raise ContractError("INVALID_GFORMULA_COHORT", "INVALID_GFORMULA_COHORT: cohort_csv must be UTF-8 under 2 MB")
        validated_case_count: int | None = None
        if cohort_csv is not None:
            with tempfile.TemporaryDirectory(prefix="emulatrx-gformula-check-") as chk:
                chk_path = Path(chk) / "cohort.csv"
                chk_path.write_text(cohort_csv, encoding="utf-8")
                data = read_gformula_cohort(chk_path, protocol)
                validated_case_count = None if _needs_suppression(data, protocol) else len({r["subject_id"] for r in data})

        def _compute() -> dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="emulatrx-gformula-") as tmp:
                temp = Path(tmp)
                protocol_path = temp / "protocol.json"
                _atomic_write_bytes(protocol_path, _bytes(protocol))
                cohort_path = temp / "cohort.csv"
                if cohort_csv is None:
                    generate_synthetic_gformula_cohort(protocol_path, seed, cases, cohort_path)
                    data_inner = read_gformula_cohort(cohort_path, protocol)
                    case_count = None if _needs_suppression(data_inner, protocol) else len({r["subject_id"] for r in data_inner})
                else:
                    cohort_path.write_text(cohort_csv, encoding="utf-8")
                    case_count = validated_case_count
                check_synthetic_execution_guard()
                output = temp / "output"
                try:
                    result, exit_code = run_gformula(protocol_path, cohort_path, output)
                except GateBlockedError as exc:
                    result = {"error_code": exc.code}
                    exit_code = 3
                files = {source.name: source.read_bytes() for source in output.iterdir() if source.is_file() and not source.is_symlink()}
                return {"case_count": case_count, "exit_code": exit_code, "error_code": result.get("error_code"), "files": files}

        def _publish(dest: Path, status: dict[str, Any], computed: dict[str, Any]) -> dict[str, Any]:
            exit_code = computed["exit_code"]
            error_code = computed["error_code"]
            status.update(
                state="adopting",
                stage="adopting",
                gate_status="blocked" if exit_code == 3 else "passed",
                case_count=computed["case_count"],
            )
            self._write_status(dest, status)
            for name, raw in computed["files"].items():
                target = self._assert_run_artifact_contained(dest, dest / name)
                _atomic_write_bytes(target, raw)
            names = sorted(p.name for p in dest.iterdir() if p.name != "status.json")
            manifest = {"source_mode": "synthetic_only", "output_paths": names, "output_sha256": {name: _sha256(dest / name) for name in names}}
            _atomic_write_bytes(dest / "run_manifest.json", _bytes(manifest))
            status.update(
                state="blocked" if exit_code == 3 else "completed",
                stage="blocked" if exit_code == 3 else "completed",
                finished_utc=self._monotonic_terminal_utc_iso(status),
            )
            if error_code:
                status["error_code"] = error_code
            self._write_status(dest, status)
            if is_synthetic_instance_only():
                verify_synthetic_run_dir(dest)
            return {**status, "error_code": error_code, "available_artifacts": self.artifacts(status["run_id"], _status_override=status)}

        return self._run_managed_synthetic_task(
            kind="gformula",
            initial_fields={"seed": seed, "case_count": validated_case_count if cohort_csv is not None else cases},
            compute_fn=_compute,
            publish_fn=_publish,
            wait=wait,
        )

    def run_sequential_synthetic(
        self,
        protocol: dict,
        *,
        seed: int = 42,
        cases: int = 500,
        cohort_csv: str | None = None,
        wait: bool = True,
    ) -> dict:
        """Run a verified SYN-only sequential trial analysis under unified slot, timeout, cancel, and atomic publish."""
        from emulatrx_tte.sequential_trials import read_person_period, run_sequential, synth_sequential, validate_sequential_protocol

        validate_sequential_protocol(protocol)
        if type(seed) is not int or not 0 <= seed < 2**32 or type(cases) is not int or not 100 <= cases <= 20000:
            raise ContractError("INVALID_SEQUENTIAL_PROTOCOL", "seed or cases outside supported range")
        if cohort_csv is not None and (not isinstance(cohort_csv, str) or len(cohort_csv.encode("utf-8")) > 2_000_000):
            raise ContractError("INVALID_SEQUENTIAL_COHORT", "cohort_csv must be a UTF-8 CSV under 2 MB")
        validated_case_count: int | None = None
        if cohort_csv is not None:
            with tempfile.TemporaryDirectory(prefix="emulatrx-sequential-check-") as chk:
                chk_path = Path(chk) / "cohort.csv"
                chk_path.write_text(cohort_csv, encoding="utf-8")
                verified_data = read_person_period(chk_path, protocol)
                validated_case_count = len({row["subject_id"] for row in verified_data})

        def _compute() -> dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="emulatrx-sequential-") as tmp:
                temp = Path(tmp)
                protocol_path = temp / "protocol.json"
                _atomic_write_bytes(protocol_path, _bytes(protocol))
                cohort_path = temp / "cohort.csv"
                if cohort_csv is None:
                    synth_sequential(protocol_path, seed, cases, cohort_path)
                    verified_inner = read_person_period(cohort_path, protocol)
                    verified_case_count = len({row["subject_id"] for row in verified_inner})
                else:
                    cohort_path.write_text(cohort_csv, encoding="utf-8")
                    verified_case_count = validated_case_count
                check_synthetic_execution_guard()
                output = temp / "output"
                blocked_code = None
                try:
                    run_sequential(protocol_path, cohort_path, output)
                except GateBlockedError as exc:
                    blocked_code = exc.code
                files = {source.name: source.read_bytes() for source in output.iterdir() if source.is_file() and not source.is_symlink()}
                return {"case_count": verified_case_count, "blocked_code": blocked_code, "files": files}

        def _publish(dest: Path, status: dict[str, Any], computed: dict[str, Any]) -> dict[str, Any]:
            blocked_code = computed["blocked_code"]
            status.update(
                state="adopting",
                stage="adopting",
                gate_status="blocked" if blocked_code else "passed",
                case_count=computed["case_count"],
            )
            self._write_status(dest, status)
            for name, raw in computed["files"].items():
                target = self._assert_run_artifact_contained(dest, dest / name)
                _atomic_write_bytes(target, raw)
            names = sorted(p.name for p in dest.iterdir() if p.name != "status.json")
            manifest = {"source_mode": "synthetic_only", "output_paths": names, "output_sha256": {name: _sha256(dest / name) for name in names}}
            _atomic_write_bytes(dest / "run_manifest.json", _bytes(manifest))
            status.update(
                state="blocked" if blocked_code else "completed",
                stage="blocked" if blocked_code else "completed",
                finished_utc=self._monotonic_terminal_utc_iso(status),
            )
            if blocked_code:
                status["error_code"] = blocked_code
            self._write_status(dest, status)
            if is_synthetic_instance_only():
                verify_synthetic_run_dir(dest)
            return {**status, "error_code": blocked_code, "available_artifacts": self.artifacts(status["run_id"], _status_override=status)}

        return self._run_managed_synthetic_task(
            kind="sequential_trials",
            initial_fields={"seed": seed, "case_count": validated_case_count if cohort_csv is not None else cases},
            compute_fn=_compute,
            publish_fn=_publish,
            wait=wait,
        )

    def run_outcome_misclassification_qba(
        self,
        protocol: dict,
        *,
        upstream_run_id: str | None = None,
        wait: bool = True,
    ) -> dict:
        """Publish aggregate-only QBA/PBA artifacts under unified slot, timeout, cancel, and tenant lock."""
        from emulatrx_tte.misclassification_qba import (
            _safe_public, analyze_misclassification, bind_upstream_aggregates,
            is_outcome_misclassification_qba_enabled,
            render_misclassification_report, render_qba_svg,
            validate_misclassification_protocol,
        )

        _safe_public(protocol)
        if not isinstance(protocol, dict) or protocol.get("data_mode") != "synthetic_only":
            raise ContractError("MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
        if not is_outcome_misclassification_qba_enabled():
            raise ContractError("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "Outcome misclassification QBA is disabled")
        ns = self._namespace()
        upstream_dir = None
        bound_protocol = protocol
        if upstream_run_id is not None:
            with self._tenant_lock(ns, shared=True):
                upstream_dir = self._path(upstream_run_id, user_namespace=ns)
                upstream_status_path = self._assert_run_artifact_contained(upstream_dir, upstream_dir / "status.json")
                upstream_status = json.loads(upstream_status_path.read_text(encoding="utf-8"))
                if upstream_status.get("source_mode", upstream_status.get("project_mode")) != "synthetic_only":
                    raise ContractError("MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "upstream run must be synthetic_only")
                if upstream_status.get("gate_status") != "passed" or upstream_status.get("state") != "completed":
                    raise GateBlockedError("UPSTREAM_GATE_BLOCKED", "upstream run did not pass its gate")
                if upstream_status.get("kind") != "synthetic_tte":
                    raise ContractError("UPSTREAM_AGGREGATE_UNAVAILABLE", "linked QBA requires a passed synthetic_tte aggregate run")
                estimates_path = self._assert_run_artifact_contained(upstream_dir, upstream_dir / "estimates" / "estimates.json")
                diagnostics_path = self._assert_run_artifact_contained(upstream_dir, upstream_dir / "diagnostics" / "diagnostics_summary.json")
                bound_protocol = bind_upstream_aggregates(
                    protocol,
                    json.loads(estimates_path.read_text(encoding="utf-8")),
                    json.loads(diagnostics_path.read_text(encoding="utf-8")),
                )
        validate_misclassification_protocol(bound_protocol)

        def _compute() -> dict[str, Any]:
            blocked = None
            result = None
            try:
                result = analyze_misclassification(bound_protocol)
            except GateBlockedError as exc:
                blocked = exc
            return {"blocked": blocked, "result": result}

        def _publish(dest: Path, status: dict[str, Any], computed: dict[str, Any]) -> dict[str, Any]:
            blocked = computed["blocked"]
            result = computed["result"]
            status.update(
                state="adopting",
                stage="adopting",
                gate_status="blocked" if blocked else "passed",
            )
            self._write_status(dest, status)
            if blocked:
                diagnostics = blocked.diagnostics
                _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "misclassification_diagnostics.json"), _bytes(diagnostics))
                report = render_misclassification_report(None, diagnostics)
            else:
                _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "misclassification_qba.json"), _bytes(result))
                _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "misclassification_qba.svg"), render_qba_svg(result).encode("utf-8"))
                report = render_misclassification_report(result)
            _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "clinician_executive_dossier.html"), report.encode("utf-8"))
            names = sorted(p.name for p in dest.iterdir() if p.name != "status.json")
            manifest = {"source_mode": "synthetic_only", "output_paths": names,
                        "output_sha256": {name: _sha256(dest / name) for name in names}}
            _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "run_manifest.json"), _bytes(manifest))
            status.update(
                state="blocked" if blocked else "completed",
                stage="blocked" if blocked else "completed",
                finished_utc=self._monotonic_terminal_utc_iso(status),
            )
            if blocked:
                status["error_code"] = blocked.code
            self._write_status(dest, status)
            if upstream_dir is not None and not blocked:
                self._attach_misclassification_to_upstream(upstream_dir, result)
            if is_synthetic_instance_only():
                verify_synthetic_run_dir(dest)
            return {
                **status,
                "error_code": blocked.code if blocked else None,
                "diagnostics": blocked.diagnostics if blocked else result["pba"]["diagnostics"],
                "available_artifacts": self.artifacts(status["run_id"], _status_override=status),
            }

        initial_fields: dict[str, Any] = {}
        if upstream_run_id is not None:
            initial_fields["upstream_run_id"] = upstream_run_id
        return self._run_managed_synthetic_task(
            kind="outcome_misclassification_qba",
            initial_fields=initial_fields,
            compute_fn=_compute,
            publish_fn=_publish,
            wait=wait,
        )

    def run_exposure_misclassification_qba(self, protocol: dict, *, upstream_run_id: str | None = None) -> dict:
        """Publish S4 in its own run; an upstream frozen design is a read-only reference."""
        from emulatrx_tte.exposure_misclassification_qba import (
            analyze_exposure_misclassification, render_exposure_misclassification_report,
            render_exposure_qba_svg, validate_exposure_misclassification_protocol,
        )
        from emulatrx_tte.misclassification_qba import _safe_public

        _safe_public(protocol)
        if not isinstance(protocol, dict) or protocol.get("data_mode") != "synthetic_only":
            raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
        validate_exposure_misclassification_protocol(protocol)
        ns = self._namespace()
        with self._tenant_lock(ns, shared=False):
            frozen_reference = None
            if upstream_run_id is not None:
                upstream_dir = self._path(upstream_run_id, user_namespace=ns)
                upstream_status_path = self._assert_run_artifact_contained(upstream_dir, upstream_dir / "status.json")
                try:
                    upstream_status = json.loads(upstream_status_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, ValueError) as exc:
                    raise ContractError("UPSTREAM_AGGREGATE_UNAVAILABLE", "upstream status is unreadable") from exc
                if not isinstance(upstream_status, dict):
                    raise ContractError("UPSTREAM_AGGREGATE_UNAVAILABLE", "upstream status is invalid")
                if upstream_status.get("source_mode", upstream_status.get("project_mode")) != "synthetic_only":
                    raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "upstream run must be synthetic_only")
                if upstream_status.get("gate_status") != "passed" or upstream_status.get("state") != "completed":
                    raise GateBlockedError("UPSTREAM_GATE_BLOCKED", "upstream TTE gate is blocked")
                if upstream_status.get("kind") not in ("synthetic_tte", "grace_period_ccw"):
                    raise ContractError("UPSTREAM_AGGREGATE_UNAVAILABLE", "linked exposure QBA requires a passed synthetic TTE run")
                freeze_path = self._assert_run_artifact_contained(upstream_dir, upstream_dir / "frozen_design.json")
                if freeze_path.is_file():
                    from emulatrx_tte.design_freeze import frozen_digest

                    try:
                        freeze_receipt = json.loads(freeze_path.read_text(encoding="utf-8"))
                        if not isinstance(freeze_receipt, dict):
                            raise ValueError("frozen receipt must be an object")
                        if type(freeze_receipt.get("version")) is not int or freeze_receipt["version"] < 1:
                            raise ValueError("frozen receipt version is invalid")
                        digest = frozen_digest(freeze_receipt.get("normalized_protocol"), freeze_receipt.get("design_declarations"))
                    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
                        raise ContractError("DESIGN_STORE_INVALID", "linked frozen design receipt is invalid") from exc
                    if (digest != freeze_receipt.get("frozen_protocol_sha256") or
                            (upstream_status.get("frozen_protocol_sha256") and digest != upstream_status["frozen_protocol_sha256"]) or
                            (upstream_status.get("design_version") and freeze_receipt["version"] != upstream_status["design_version"])):
                        raise ContractError("DESIGN_STORE_INVALID", "linked frozen design digest mismatch")
                    frozen_reference = {"frozen_protocol_sha256": digest,
                                        "design_version": freeze_receipt.get("version"),
                                        "post_hoc_amendment": upstream_status.get("post_hoc_amendment")}
                elif upstream_status.get("frozen_protocol_sha256"):
                    raise ContractError("DESIGN_STORE_INVALID", "linked frozen design receipt is missing")
            blocked = None
            result = None
            try:
                result = analyze_exposure_misclassification(protocol)
            except GateBlockedError as exc:
                blocked = exc
            self._enforce_protected_quota_before_create(ns)
            run_id, dest = self._allocate_run_dir(ns)
            now = self._now_utc_iso()
            try:
                status = {"run_id": run_id, "user_namespace": ns, "state": "adopting",
                          "kind": "exposure_misclassification_qba", "project_mode": "synthetic_only",
                          "source_mode": "synthetic_only", "gate_status": "blocked" if blocked else "passed",
                          "stage": "adopting", "queued_utc": now, "started_utc": now}
                if upstream_run_id is not None:
                    status["upstream_run_id"] = upstream_run_id
                if frozen_reference is not None:
                    status["frozen_protocol_sha256"] = frozen_reference["frozen_protocol_sha256"]
                    status["design_version"] = frozen_reference["design_version"]
                    status["post_hoc_amendment"] = frozen_reference["post_hoc_amendment"]
                self._write_status(dest, status)
                if blocked:
                    diagnostics = blocked.diagnostics
                    _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "exposure_misclassification_diagnostics.json"), _bytes(diagnostics))
                    report = render_exposure_misclassification_report(None, diagnostics, frozen_reference)
                else:
                    _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "exposure_misclassification_qba.json"), _bytes(result))
                    _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "exposure_misclassification_qba.svg"), render_exposure_qba_svg(result).encode("utf-8"))
                    report = render_exposure_misclassification_report(result, frozen_reference=frozen_reference)
                _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "clinician_executive_dossier.html"), report.encode("utf-8"))
                names = sorted(path.name for path in dest.iterdir() if path.name != "status.json")
                manifest = {"source_mode": "synthetic_only", "output_paths": names,
                            "output_sha256": {name: _sha256(dest / name) for name in names}}
                if frozen_reference is not None:
                    manifest.update(frozen_reference)
                _atomic_write_bytes(self._assert_run_artifact_contained(dest, dest / "run_manifest.json"), _bytes(manifest))
                status.update(state="blocked" if blocked else "completed", stage="blocked" if blocked else "completed",
                              finished_utc=self._monotonic_terminal_utc_iso(status))
                if blocked:
                    status["error_code"] = blocked.code
                self._write_status(dest, status)
                if is_synthetic_instance_only():
                    verify_synthetic_run_dir(dest)
            except Exception:
                shutil.rmtree(dest)
                raise
            return {**status, "error_code": blocked.code if blocked else None,
                    "diagnostics": blocked.diagnostics if blocked else result["pba"]["diagnostics"],
                    "available_artifacts": self.artifacts(run_id)}

    def run_transportability_iosw(
        self,
        protocol: dict,
        *,
        source_cohort_csv: str | None = None,
        target_cohort_csv: str | None = None,
    ) -> dict:
        """Run synthetic-only transportability (IOSW/OR/DR) and persist Scope-A aggregate artifacts only."""
        from emulatrx_tte.transportability import (
            analyze_transportability,
            assert_transportability_enabled,
            render_transportability_report,
            render_transportability_svg,
            validate_transportability_protocol,
        )

        assert_transportability_enabled()
        if not isinstance(protocol, dict):
            raise ContractError("TRANSPORTABILITY_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
        if protocol.get("data_mode") != "synthetic_only":
            raise ContractError("TRANSPORTABILITY_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
        if source_cohort_csv is not None and not isinstance(source_cohort_csv, str):
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", "source_cohort_csv must be a UTF-8 CSV string")
        if target_cohort_csv is not None and not isinstance(target_cohort_csv, str):
            raise ContractError("INVALID_TRANSPORTABILITY_COHORT", "target_cohort_csv must be a UTF-8 CSV string")
        validate_transportability_protocol(protocol)

        blocked = None
        result = None
        try:
            result = analyze_transportability(
                protocol,
                source_csv=source_cohort_csv,
                target_csv=target_cohort_csv,
            )
        except GateBlockedError as exc:
            blocked = exc

        ns = self._namespace()
        with self._tenant_lock(ns, shared=False):
            self._enforce_protected_quota_before_create(ns)
            run_id, dest = self._allocate_run_dir(ns)
            now = self._now_utc_iso()
            try:
                status = {
                    "run_id": run_id,
                    "user_namespace": ns,
                    "state": "adopting",
                    "kind": "transportability_iosw",
                    "project_mode": "synthetic_only",
                    "source_mode": "synthetic_only",
                    "gate_status": "blocked" if blocked else "passed",
                    "stage": "adopting",
                    "queued_utc": now,
                    "started_utc": now,
                }
                self._write_status(dest, status)
                if blocked is not None:
                    diagnostics = blocked.diagnostics
                    _atomic_write_bytes(
                        self._assert_run_artifact_contained(dest, dest / "transportability_diagnostics.json"),
                        _bytes(diagnostics),
                    )
                    report_html = render_transportability_report(None, diagnostics)
                else:
                    assert result is not None
                    diagnostics = result["diagnostics"]
                    _atomic_write_bytes(
                        self._assert_run_artifact_contained(dest, dest / "transportability_diagnostics.json"),
                        _bytes(diagnostics),
                    )
                    _atomic_write_bytes(
                        self._assert_run_artifact_contained(dest, dest / "transportability_estimates.json"),
                        _bytes(result),
                    )
                    _atomic_write_bytes(
                        self._assert_run_artifact_contained(dest, dest / "transportability_comparison.svg"),
                        render_transportability_svg(result).encode("utf-8"),
                    )
                    report_html = render_transportability_report(result)
                _atomic_write_bytes(
                    self._assert_run_artifact_contained(dest, dest / "transportability_report.html"),
                    report_html.encode("utf-8"),
                )
                names = sorted(path.name for path in dest.iterdir() if path.name != "status.json")
                manifest = {
                    "source_mode": "synthetic_only",
                    "output_paths": names,
                    "output_sha256": {name: _sha256(dest / name) for name in names},
                }
                _atomic_write_bytes(
                    self._assert_run_artifact_contained(dest, dest / "run_manifest.json"),
                    _bytes(manifest),
                )
                status.update(
                    state="blocked" if blocked else "completed",
                    stage="blocked" if blocked else "completed",
                    finished_utc=self._monotonic_terminal_utc_iso(status),
                )
                if blocked is not None:
                    status["error_code"] = blocked.code
                self._write_status(dest, status)
                if is_synthetic_instance_only():
                    verify_synthetic_run_dir(dest)
            except Exception:
                shutil.rmtree(dest)
                raise

            payload = {
                **status,
                "error_code": blocked.code if blocked else None,
                "diagnostics": diagnostics,
                "available_artifacts": self.artifacts(run_id),
            }
            if blocked is None:
                payload["estimates"] = result
            return payload

    def _attach_misclassification_to_upstream(self, upstream_dir: Path, result: dict) -> None:
        """Refresh a passed synthetic run's sensitivity section and both hash maps atomically."""
        from emulatrx_tte.misclassification_qba import render_qba_svg

        updates = {"misclassification_qba.json": _bytes(result),
                   "misclassification_qba.svg": render_qba_svg(result).encode("utf-8")}
        names = (*updates, "clinician_executive_dossier.html", "preview_manifest.json", "run_manifest.json")
        paths = {name: self._assert_run_artifact_contained(upstream_dir, upstream_dir / name) for name in names}
        previous = {name: (paths[name].read_bytes() if paths[name].is_file() else None) for name in names}
        try:
            for name, raw in updates.items():
                _atomic_write_bytes(paths[name], raw)
            for man_name in ("preview_manifest.json", "run_manifest.json"):
                manifest = json.loads(paths[man_name].read_text(encoding="utf-8"))
                sha_map = dict(manifest.get("output_sha256") or {})
                for name in updates:
                    sha_map[name] = _sha256(paths[name])
                manifest["output_sha256"] = {key: sha_map[key] for key in sorted(sha_map)}
                out_paths = list(manifest.get("output_paths") or [])
                manifest["output_paths"] = sorted(set(out_paths) | set(updates))
                _atomic_write_bytes(paths[man_name], _bytes(manifest))
            attach_executive_dossier_to_bundle_dir(upstream_dir)
            if is_synthetic_instance_only():
                verify_synthetic_run_dir(upstream_dir)
        except Exception:
            for name in reversed(names):
                if previous[name] is None:
                    paths[name].unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(paths[name], previous[name])
            raise

    def adopt_ccw_directory(
        self,
        source: Path,
        *,
        gate_status: str,
        seed: int,
        case_count: int,
        session_id: str | None = None,
    ) -> dict:
        """Publish a finished CCW directory under the caller's run root so status and artifact tools can read it."""
        if session_id:
            if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
                raise ContractError("INVALID_SESSION_ID", "无效的会话编号。")
            if is_synthetic_instance_only():
                self.get_session(session_id)
        ns = self._namespace()
        self._enforce_protected_quota_before_create(ns)
        parent = self._runs_parent(ns)
        run_id = uuid.uuid4().hex
        staging = parent / f".{run_id}.adopting.tmp"
        dest = parent / run_id
        now_utc = self._now_utc_iso()
        _mkdir_0700(staging)
        try:
            if staging.is_symlink():
                raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
            with self._tenant_lock(ns, shared=False):
                self._write_status(
                    staging,
                    {
                        "run_id": run_id,
                        "user_namespace": ns,
                        "state": "adopting",
                        "kind": "grace_period_ccw",
                        "project_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                        "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                        "gate_status": gate_status,
                        "stage": "adopting",
                        "seed": seed,
                        "case_count": case_count,
                        "queued_utc": now_utc,
                        "started_utc": now_utc,
                    },
                )
            for item in source.iterdir():
                target = staging / item.name
                if item.is_dir():
                    shutil.copytree(item, target)
                elif item.is_file():
                    shutil.copyfile(item, target)
            attach_protocol_documents_to_bundle_dir(staging)
            if gate_status == "passed":
                attach_tipping_contour_to_bundle_dir(staging, compact_manifests=True)
                if (staging / "ccw_preview_report.html").is_file():
                    shutil.copyfile(staging / "ccw_preview_report.html", staging / "report.html")
                if (staging / "curves" / "ccw_cif_curves.csv").is_file():
                    shutil.copyfile(staging / "curves" / "ccw_cif_curves.csv", staging / "cif_curves.csv")
                ccw_man_path = staging / "run_manifest.json"
                if ccw_man_path.is_file() and not ccw_man_path.is_symlink():
                    ccw_man = json.loads(ccw_man_path.read_text(encoding="utf-8"))
                    out_paths = list(ccw_man.get("output_paths") or [])
                    out_sha = dict(ccw_man.get("output_sha256") or {})
                    for alias_name in ("report.html", "cif_curves.csv"):
                        if (staging / alias_name).is_file():
                            if alias_name not in out_paths:
                                out_paths.append(alias_name)
                            out_sha[alias_name] = _sha256(staging / alias_name)
                    ccw_man["output_paths"] = sorted(out_paths)
                    ccw_man["output_sha256"] = {k: out_sha[k] for k in sorted(out_sha)}
                    _atomic_write_bytes(ccw_man_path, _bytes(ccw_man))
            state = "completed" if gate_status == "passed" else "blocked"
            fin_utc = self._monotonic_terminal_utc_iso({"queued_utc": now_utc, "started_utc": now_utc})
            status = {
                "run_id": run_id,
                "user_namespace": ns,
                "state": state,
                "kind": "grace_period_ccw",
                "project_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                "gate_status": gate_status,
                "stage": state,
                "seed": seed,
                "case_count": case_count,
                "queued_utc": now_utc,
                "started_utc": now_utc,
                "finished_utc": fin_utc,
            }
            if session_id:
                status["session_id"] = session_id
            with self._tenant_lock(ns, shared=False):
                self._enforce_protected_quota_before_create(ns)
                self._write_status(staging, status)
                attach_executive_dossier_to_bundle_dir(staging)
                os.replace(staging, dest)
                os.chmod(dest, 0o700)
                self._assert_contained(dest)
                if session_id:
                    sdir_cand = self._sessions_parent(ns) / session_id
                    smeta_file = sdir_cand / "session_meta.json"
                    if not os.path.islink(sdir_cand) and sdir_cand.is_dir() and not os.path.islink(smeta_file) and smeta_file.is_file():
                        try:
                            smeta = json.loads(smeta_file.read_text(encoding="utf-8"))
                            if isinstance(smeta, dict):
                                smeta["run_ids"] = list(dict.fromkeys([*smeta.get("run_ids", []), run_id]))
                                if parse_strict_utc_iso(smeta.get("created_utc")) is None:
                                    smeta["created_utc"] = fin_utc
                                if parse_strict_utc_iso(smeta.get("updated_utc")) is None:
                                    smeta["updated_utc"] = fin_utc
                                smeta["last_referenced_utc"] = fin_utc
                                _atomic_write_bytes(smeta_file, _bytes(smeta))
                        except (OSError, ValueError):
                            pass
            return status
        except Exception:
            if os.path.lexists(staging) and not os.path.islink(staging) and staging.is_dir():
                shutil.rmtree(staging)
            raise

    def get_session_forbidden_values(self, session_id: str) -> tuple[str, ...]:
        """Return persisted forbidden cohort/note tokens for a session (fail-safe empty tuple if session not found)."""
        if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
            return ()
        fpath = self._sessions_parent() / session_id / "forbidden_tokens.json"
        if not fpath.is_file():
            return ()
        try:
            vals = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(vals, list):
                return tuple(str(v) for v in vals if isinstance(v, str) and v.strip())
        except Exception:
            return ()
        return ()

    def update_session_note(self, session_id: str, user_note: str) -> dict:
        if is_synthetic_instance_only():
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例禁止写入自由文本会话备注。",
            )
        ns = self._namespace()
        with self._tenant_lock(ns, shared=False):
            sess = self.get_session(session_id)
            sdir = self._session_path(session_id, user_namespace=ns)
            existing_forbidden = list(self.get_session_forbidden_values(session_id))
            for tok in extract_untrusted_Note_forbidden_tokens(user_note):
                if tok not in existing_forbidden and len(existing_forbidden) < 2000:
                    existing_forbidden.append(tok)
            _atomic_write_bytes(sdir / "forbidden_tokens.json", _bytes(existing_forbidden))
            interp = interpret_cohort_profile(
                sess["profile"],
                user_note=user_note,
                forbidden_values=tuple(existing_forbidden),
                default_mapping=sess["default_mapping"],
                sample_id=sess["meta"].get("sample_id"),
            )
            now_iso = self._now_utc_iso()
            meta = dict(
                sess["meta"],
                user_note=(user_note or "")[:300],
                updated_utc=now_iso,
                last_referenced_utc=now_iso,
            )
            if parse_strict_utc_iso(meta.get("created_utc")) is None:
                meta["created_utc"] = now_iso
            # Clear stale Step 2 condition/outcome overrides when Step 1 clinical note is re-submitted
            meta.pop("override_condition", None)
            meta.pop("override_outcome", None)
            meta.pop("override_target_followup_days", None)
            _atomic_write_bytes(sdir / "interpretation.json", _bytes(interp))
            _atomic_write_bytes(sdir / "session_meta.json", _bytes(meta))
            return {"session_id": session_id, "interpretation": interp, "meta": meta}

    def delete_session(self, session_id: str) -> dict:
        """Physically delete isolated session directory AND unconditionally sweep all derived run directories."""
        if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
            raise ContractError("INVALID_SESSION_ID", "无效的会话编号。")
        ns = self._namespace()
        sdir = self._sessions_parent(ns) / session_id
        runs_parent = self._runs_parent(ns)
        if sdir.is_symlink() or not sdir.is_dir():
            raise ContractError("SESSION_NOT_FOUND", "SESSION_NOT_FOUND")
        with self._tenant_lock(ns, shared=False):
            purged_files = 0
            candidate_run_dirs: dict[str, Path] = {}

            # 1. Read run_ids recorded in session_meta.json if readable (tolerating corrupt or missing JSON)
            if sdir.is_dir() and not sdir.is_symlink():
                try:
                    meta = json.loads((sdir / "session_meta.json").read_text(encoding="utf-8"))
                    if isinstance(meta, dict) and isinstance(meta.get("run_ids"), list):
                        for rid in meta["run_ids"]:
                            if isinstance(rid, str) and RUN_ID.fullmatch(rid):
                                rpath = runs_parent / rid
                                if os.path.lexists(rpath):
                                    candidate_run_dirs[rid] = rpath
                except Exception:
                    pass

            # 2. Scan only this user's run directories for status.json referencing session_id
            for rpath in runs_parent.iterdir():
                if rpath.name in _LEGACY_ROOT_SKIP or not RUN_ID.fullmatch(rpath.name):
                    continue
                if rpath.is_dir() and not rpath.is_symlink():
                    matches_session = False
                    try:
                        st = self._status(rpath)
                        if isinstance(st, dict) and st.get("session_id") == session_id:
                            matches_session = True
                    except Exception:
                        st_file = rpath / "status.json"
                        try:
                            if st_file.is_file() and session_id in st_file.read_text(encoding="utf-8", errors="ignore"):
                                matches_session = True
                        except OSError:
                            pass
                    if matches_session:
                        candidate_run_dirs[rpath.name] = rpath

            # 3. Physically remove every matched derived run directory (fail closed on symlinks)
            purged_runs: list[str] = []
            for rid, rpath in sorted(candidate_run_dirs.items()):
                if os.path.islink(rpath):
                    raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
                if rpath.is_dir():
                    purged_files += sum(1 for p in rpath.rglob("*") if os.path.lexists(p) and not p.is_dir())
                    shutil.rmtree(rpath)
                    purged_runs.append(rid)

            # 4. Physically remove the session directory itself (fail closed on symlinks)
            if os.path.islink(sdir):
                raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
            if sdir.is_dir():
                purged_files += sum(1 for p in sdir.rglob("*") if os.path.lexists(p) and not p.is_dir())
                shutil.rmtree(sdir)

            # 5. Post-deletion disk verification: never report session_deleted=True if any residue remains
            residual_runs = [rid for rid, rp in candidate_run_dirs.items() if os.path.lexists(rp)]
            for rpath in runs_parent.iterdir():
                if rpath.name in _LEGACY_ROOT_SKIP or not RUN_ID.fullmatch(rpath.name):
                    continue
                if rpath.is_dir() and not rpath.is_symlink():
                    try:
                        if self._status(rpath).get("session_id") == session_id:
                            residual_runs.append(rpath.name)
                    except Exception:
                        pass

            if os.path.lexists(sdir) or residual_runs:
                raise RuntimeError(
                    f"SESSION_WIPE_INCOMPLETE: residual paths remain for session {session_id} "
                    f"(session_exists={os.path.lexists(sdir)}, residual_runs={residual_runs})"
                )

            return {
                "status": "session_deleted",
                "session_deleted": True,
                "session_id": session_id,
                "purged_files": purged_files,
                "purged_runs": purged_runs,
                "session_exists_on_disk": False,
                "user_namespace": ns,
            }

    # ------------------------------------------------------------------
    # Legacy Synthetic-Only Validation & Execution (100% Backward Compatible)
    # ------------------------------------------------------------------

    def validate(self, protocol):
        if not isinstance(protocol, dict):
            raise ContractError("INVALID_TYPE", "protocol must be a JSON object")
        try:
            raw = _bytes(protocol)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ContractError("INVALID_PROTOCOL", "protocol is not finite JSON") from exc
        if len(raw) > MAX_PROTOCOL_BYTES:
            raise ContractError("PROTOCOL_TOO_LARGE", "protocol exceeds 16 KiB service limit")
        normalized = validate_protocol_dict(protocol)
        validate_screening_criteria(normalized)
        if len(normalized["treatment_strategies"]) != 2 or normalized["estimand"]["target_estimand"] != "ATO":
            raise ContractError("UNSUPPORTED_PREVIEW_DESIGN", "preview supports two-arm ATO overlap designs")
        if (normalized["outcomes"]["competing_event_handling"] != "explicit_cif_and_subdistribution"
                or not normalized["outcomes"]["competing_event_codes"]):
            raise ContractError("UNSUPPORTED_PREVIEW_DESIGN", "preview requires an explicit competing event")
        if not {"RD", "RR_CIF", "sHR", "csHR"}.issubset(normalized["estimand"]["effect_measures"]):
            raise ContractError("UNSUPPORTED_PREVIEW_DESIGN", "preview requires RD, RR_CIF, sHR, and csHR")
        return normalized

    def _write_frozen_design_artifacts(self, path: Path, receipt: dict) -> None:
        """Copy the server-owned immutable version into one run, never from a client body."""
        from emulatrx_tte._common import json_bytes
        from emulatrx_tte.design_freeze import frozen_digest, sha256_json, timeline_svg

        normalized = receipt["normalized_protocol"]
        declarations = receipt["design_declarations"]
        if frozen_digest(normalized, declarations) != receipt["frozen_protocol_sha256"]:
            raise ContractError("DESIGN_STORE_INVALID", "frozen design digest mismatch")
        if sha256_json(normalized) != receipt["normalized_protocol_sha256"]:
            raise ContractError("DESIGN_STORE_INVALID", "normalized protocol digest mismatch")
        _atomic_write_bytes(path / "normalized_protocol.json", json_bytes(normalized))
        _atomic_write_bytes(path / "frozen_design.json", json_bytes(receipt))
        _atomic_write_bytes(path / "time_zero.svg", timeline_svg(normalized, declarations).encode("utf-8"))

    def _append_frozen_design_to_docs(self, path: Path) -> None:
        from emulatrx_tte.design_freeze import design_note_html, design_note_markdown

        receipt = json.loads((path / "frozen_design.json").read_text(encoding="utf-8"))
        md = path / "protocol_document.md"
        page = path / "protocol_document.html"
        if md.is_file():
            body = md.read_text(encoding="utf-8")
            if "## 方案冻结与版本引用" not in body:
                _atomic_write_bytes(md, (body.rstrip() + "\n\n" + design_note_markdown(receipt)).encode("utf-8"))
        if page.is_file():
            body = page.read_text(encoding="utf-8")
            if 'id="design-freeze"' not in body:
                note = design_note_html(receipt)
                body = body.replace("</body>", note + "\n</body>")
                _atomic_write_bytes(page, body.encode("utf-8"))

    def attach_frozen_design(self, run_id: str, receipt: dict) -> None:
        """Bind a completed CCW run to the version frozen before its effect request."""
        ns = self._namespace()
        with self._tenant_lock(ns, shared=False):
            path = self._path(run_id)
            status = self._status(path)
            if status.get("kind") != "grace_period_ccw" or status.get("state") not in ("completed", "blocked"):
                raise ContractError("DESIGN_RUN_NOT_READY", "only completed synthetic CCW runs accept a frozen design")
            if (path / "frozen_design.json").exists():
                raise ContractError("DESIGN_VERSION_EXISTS", "run already has a frozen design")
            self._write_frozen_design_artifacts(path, receipt)
            self._append_frozen_design_to_docs(path)
            status.update({
                "frozen_protocol_sha256": receipt["frozen_protocol_sha256"],
                "design_version": receipt["version"],
                "post_hoc_amendment": receipt["post_hoc_amendment"],
            })
            self._write_status(path, status)
            attach_executive_dossier_to_bundle_dir(path, status_override=status)
            man_path = path / "run_manifest.json"
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
            tracked = dict(manifest.get("output_sha256") or {})
            for name in ("normalized_protocol.json", "frozen_design.json", "time_zero.svg",
                         "protocol_document.md", "protocol_document.html", "clinician_executive_dossier.html"):
                target = path / name
                if target.is_file():
                    tracked[name] = _sha256(target)
            manifest.update({
                "frozen_protocol_sha256": receipt["frozen_protocol_sha256"],
                "design_version": receipt["version"],
                "post_hoc_amendment": receipt["post_hoc_amendment"],
                "output_paths": sorted(tracked), "output_sha256": {k: tracked[k] for k in sorted(tracked)},
            })
            _atomic_write_bytes(man_path, _bytes(manifest))

    def start(self, protocol, *, cases=2000, seed=42, bootstrap_iterations=100, weight_method="overlap", design_freeze=None):
        normalized = self.validate(protocol)
        if type(cases) is not int or not 100 <= cases <= MAX_CASES:
            raise ContractError("INVALID_CASE_COUNT", "preview cases must be 100..5000")
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ContractError("INVALID_SEED", "seed must be 0..4294967295")
        if type(bootstrap_iterations) is not int or not 20 <= bootstrap_iterations <= MAX_BOOTSTRAP:
            raise ContractError("INVALID_BOOTSTRAP_ITERATIONS", "preview bootstrap iterations must be 20..300")
        if weight_method != "overlap" or len(normalized["treatment_strategies"]) != 2:
            raise ContractError("INVALID_WEIGHT_METHOD", "preview supports two-arm overlap weighting")
        ns = self._namespace()
        self._enforce_protected_quota_before_create(ns)
        self._acquire_slot()
        try:
            started_utc = self._now_utc_iso()

            def _queued(run_id: str) -> dict:
                return {
                    "run_id": run_id,
                    "user_namespace": ns,
                    "state": "queued",
                    "kind": "synthetic_tte",
                    "project_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                    "source_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                    "case_count": cases,
                    "seed": seed,
                    "bootstrap_iterations": bootstrap_iterations,
                    "weight_method": weight_method,
                    "gate_status": None,
                    "stage": "queued",
                    "queued_utc": started_utc,
                    "started_utc": started_utc,
                    **({"frozen_protocol_sha256": design_freeze["frozen_protocol_sha256"],
                        "design_version": design_freeze["version"],
                        "post_hoc_amendment": design_freeze["post_hoc_amendment"]} if design_freeze else {}),
                }

            run_id, path, status = self._allocate_published_run(ns, _queued)
            (path / "protocol.json").write_bytes(_bytes(protocol))
            if design_freeze is not None:
                self._write_frozen_design_artifacts(path, design_freeze)
            cancel_event = threading.Event()
            with self._synthetic_cancel_lock:
                self._synthetic_cancel_events[run_id] = cancel_event
                self._synthetic_cancel_namespaces[run_id] = ns
            try:
                threading.Thread(target=self._execute, args=(path, status, normalized, cancel_event), daemon=True).start()
            except Exception:
                with self._synthetic_cancel_lock:
                    self._synthetic_cancel_events.pop(run_id, None)
                    self._synthetic_cancel_namespaces.pop(run_id, None)
                raise
            return status
        except Exception:
            self._slot.release()
            raise

    # ------------------------------------------------------------------
    # New Dual-Mode Run Starters (`simulated_cohort` & `user_cohort`)
    # ------------------------------------------------------------------

    def resolve_user_cohort_arms(
        self,
        sess: dict,
        mapping: dict,
        *,
        intervention_override: str = "",
        comparator_override: str = "",
    ) -> tuple[str, str]:
        """Resolve effective (active_arm, comparator_arm) strings for dual-arm RCT alignment verification."""
        from emulatrx_tte.rct_matcher import normalize_intervention_spec

        meta = sess.get("meta") or {}
        interp = sess.get("interpretation") or {}

        ovr_act = (intervention_override or str(mapping.get("active_drug_label") or meta.get("override_intervention") or "")).strip()
        ovr_comp = (comparator_override or str(mapping.get("comparator_drug_label") or meta.get("override_comparator") or "")).strip()

        map_act = str(mapping.get("active_value") or "").strip()
        map_comp = str(mapping.get("comparator_value") or "").strip()

        # Preserve full multi-drug regimen in `mapping["active_value"]` (e.g. `Pembrolizumab_Plus_Chemo`) when `ovr_act` merely echoes `interp["intervention_query_en"]` (`Pembrolizumab`)
        if ovr_act and map_act and ovr_act == str(interp.get("intervention_query_en") or "").strip():
            ovr_ids = set(normalize_intervention_spec(ovr_act)["drug_ids"])
            map_ids = set(normalize_intervention_spec(map_act)["drug_ids"])
            if ovr_ids and ovr_ids.issubset(map_ids) and len(map_ids) > len(ovr_ids):
                ovr_act = map_act

        act_raw = ovr_act or map_act
        comp_raw = ovr_comp or map_comp
        if act_raw in ("", "0", "1", "yes", "no", "true", "false"):
            act_raw = str(interp.get("intervention_query_en") or act_raw).strip()
        if comp_raw in ("", "0", "1", "yes", "no", "true", "false"):
            comp_raw = str(interp.get("comparator_query_en") or comp_raw).strip()
        return act_raw, comp_raw

    def resolve_user_cohort_pico_context(
        self,
        sess: dict,
        mapping: dict,
        *,
        condition_override: str = "",
        intervention_override: str = "",
        comparator_override: str = "",
        outcome_override: str = "",
        target_followup_days_override: float | None = None,
    ) -> dict:
        """Resolve full 4D PICO-T target context (arms, condition, clinical outcome, follow-up days) with override precedence."""
        from emulatrx_tte.sample_cohorts import SAMPLE_COHORT_SPECS, SAMPLE_ID_ALIASES

        eff_act, eff_comp = self.resolve_user_cohort_arms(
            sess,
            mapping,
            intervention_override=intervention_override,
            comparator_override=comparator_override,
        )
        meta = sess.get("meta") or {}
        interp = sess.get("interpretation") or {}
        raw_sid = str(meta.get("sample_id") or "").strip()
        canon_sid = SAMPLE_ID_ALIASES.get(raw_sid, raw_sid)
        spec = SAMPLE_COHORT_SPECS.get(canon_sid) if canon_sid else None

        eff_cond_ovr = (
            condition_override
            or str(mapping.get("target_condition") or meta.get("override_condition") or "")
        ).strip()
        if eff_cond_ovr:
            target_cond = eff_cond_ovr
        elif spec and spec.get("condition_en"):
            target_cond = str(spec["condition_en"]).strip()
        else:
            target_cond = str(interp.get("condition_query_en", "")).strip()

        eff_out_ovr = (
            outcome_override
            or str(mapping.get("target_outcome") or meta.get("override_outcome") or "")
        ).strip()
        if eff_out_ovr:
            target_out = eff_out_ovr
        else:
            out_parts: list[str] = []
            if spec and spec.get("outcome_en"):
                out_parts.append(str(spec["outcome_en"]))
            if interp.get("outcome_query_en"):
                out_parts.append(str(interp["outcome_query_en"]))
            for v in mapping.get("primary_event_values") or []:
                vs = str(v).strip()
                if vs and vs.lower() not in ("0", "1", "2"):
                    out_parts.append(vs.replace("_", " "))
            if mapping.get("outcome_column"):
                out_parts.append(str(mapping["outcome_column"]).replace("_", " "))
            target_out = " ".join(dict.fromkeys(p for p in out_parts if p)).strip()

        if target_followup_days_override is not None and float(target_followup_days_override) > 0:
            target_fu = float(target_followup_days_override)
        elif meta.get("override_target_followup_days") is not None and float(meta["override_target_followup_days"]) > 0:
            target_fu = float(meta["override_target_followup_days"])
        else:
            fu_candidates: list[float] = []
            if spec and spec.get("target_followup_days"):
                fu_candidates.append(float(spec["target_followup_days"]))
            if interp.get("target_followup_days"):
                try:
                    fu_candidates.append(float(interp["target_followup_days"]))
                except (TypeError, ValueError):
                    pass
            for h in mapping.get("horizon_days") or []:
                try:
                    fu_candidates.append(float(h))
                except (TypeError, ValueError):
                    pass
            target_fu = max(fu_candidates) if fu_candidates else 365.0

        return {
            "intervention": eff_act,
            "comparator": eff_comp,
            "target_condition": target_cond,
            "target_outcome": target_out,
            "target_followup_days": target_fu,
        }

    def save_session_pico_overrides(
        self,
        session_id: str,
        *,
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
        target_followup_days: float | None = None,
    ) -> None:
        """Persist researcher-supplied Step 2 PICO overrides & register any untrusted tokens into `forbidden_tokens.json`."""
        if not session_id or not SESSION_ID.fullmatch(session_id):
            return
        ns = self._namespace()
        sdir = self._sessions_parent(ns) / session_id
        meta_file = sdir / "session_meta.json"
        if is_synthetic_instance_only() and os.path.lexists(sdir):
            verify_synthetic_session_record(sdir)
        if sdir.is_symlink() or not meta_file.is_file():
            return
        raw_probe = " ".join(p for p in (condition, intervention, comparator, outcome) if p)
        new_forbidden = extract_untrusted_Note_forbidden_tokens(raw_probe) if raw_probe else []
        with self._tenant_lock(ns, shared=False):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                return
            if new_forbidden:
                fpath = sdir / "forbidden_tokens.json"
                existing_fb: list[str] = []
                if fpath.is_file():
                    try:
                        loaded = json.loads(fpath.read_text(encoding="utf-8"))
                        if isinstance(loaded, list):
                            existing_fb = [str(x) for x in loaded if isinstance(x, str) and x.strip()]
                    except Exception:
                        existing_fb = []
                fb_changed = False
                for tok in new_forbidden:
                    if tok not in existing_fb and len(existing_fb) < 2000:
                        existing_fb.append(tok)
                        fb_changed = True
                if fb_changed:
                    _atomic_write_bytes(fpath, _bytes(existing_fb))
            changed = False
            if condition.strip():
                meta["override_condition"] = condition.strip()[:160]
                changed = True
            if intervention.strip():
                meta["override_intervention"] = intervention.strip()[:100]
                changed = True
            if comparator.strip():
                meta["override_comparator"] = comparator.strip()[:100]
                changed = True
            if outcome.strip():
                meta["override_outcome"] = outcome.strip()[:160]
                changed = True
            if target_followup_days is not None and float(target_followup_days) > 0:
                meta["override_target_followup_days"] = float(target_followup_days)
                changed = True
            if changed:
                now_iso = self._now_utc_iso()
                meta["updated_utc"] = now_iso
                meta["last_referenced_utc"] = now_iso
                if parse_strict_utc_iso(meta.get("created_utc")) is None:
                    meta["created_utc"] = now_iso
                _atomic_write_bytes(meta_file, _bytes(meta))

    def save_session_arm_overrides(self, session_id: str, intervention: str = "", comparator: str = "") -> None:
        """Backward-compatible wrapper delegating to `save_session_pico_overrides`."""
        self.save_session_pico_overrides(
            session_id,
            intervention=intervention,
            comparator=comparator,
        )

    def resolve_simulated_effective_pico(
        self,
        *,
        pico: dict | None = None,
        idea_text: str = "",
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
        sim_config: dict | None = None,
        protocol: dict | None = None,
        target_rct: dict | None = None,
    ) -> tuple[dict | None, str, str]:
        """Build a normalized effective PICO and (intervention, comparator) pair across all simulated request fields."""
        from emulatrx_tte import normalize_intervention_spec, parse_research_idea_pico

        cfg = dict(sim_config or {})
        trct = target_rct if isinstance(target_rct, dict) else {}
        trct_exp0 = str((trct.get("experimental_arms") or [""])[0]).strip()
        trct_comp0 = str((trct.get("comparator_arms") or [""])[0]).strip()

        # Extract explicit overrides from top-level fields and sim_config
        cfg_act_lbl = str(cfg.get("active_label") or cfg.get("treatment_label") or "").strip()
        cfg_comp_lbl = str(cfg.get("comparator_label") or "").strip()

        # When `pico` was already supplied (e.g. browser Step 3 form auto-populated from `target_rct`),
        # ignore `active_label` / `comparator_label` ONLY if they merely echo `target_rct`'s own arm labels.
        has_pico_dict = isinstance(pico, dict)
        if has_pico_dict and cfg_act_lbl and cfg_act_lbl == trct_exp0:
            cfg_act_lbl = ""
        if has_pico_dict and cfg_comp_lbl and cfg_comp_lbl == trct_comp0:
            cfg_comp_lbl = ""

        explicit_cond = str(condition or cfg.get("condition") or "").strip()
        explicit_out = str(outcome or cfg.get("outcome") or "").strip()
        explicit_intr = (
            str(intervention or "").strip()
            or str(cfg.get("intervention") or "").strip()
            or cfg_act_lbl
        )
        explicit_comp = (
            str(comparator or "").strip()
            or str(cfg.get("comparator") or "").strip()
            or cfg_comp_lbl
        )

        # Fallback extraction from protocol.treatment_strategies if a protocol object was passed
        proto_obj = protocol if isinstance(protocol, dict) else (cfg.get("protocol") if isinstance(cfg.get("protocol"), dict) else None)
        proto_act = ""
        proto_comp = ""
        if isinstance(proto_obj, dict):
            for strat in proto_obj.get("treatment_strategies") or []:
                if not isinstance(strat, dict):
                    continue
                lbl = str(strat.get("label") or "").strip()
                role = str(strat.get("role") or "").strip().lower()
                if not lbl or not normalize_intervention_spec(lbl)["has_specific_agent"]:
                    continue
                if role == "active" and not proto_act:
                    proto_act = lbl
                elif role == "control" and not proto_comp:
                    proto_comp = lbl

        if has_pico_dict:
            eff_pico: dict = dict(pico)  # type: ignore[arg-type]
        elif str(idea_text or "").strip():
            eff_pico = dict(parse_research_idea_pico(str(idea_text), explicit_comparator=explicit_comp))
        else:
            eff_pico = {}

        sim_intr = (
            explicit_intr
            or str(eff_pico.get("active_arm_label") or eff_pico.get("intervention_query_en") or eff_pico.get("intervention") or "").strip()
            or proto_act
        )
        if explicit_comp:
            sim_comp = explicit_comp
            eff_pico["comparator_explicit"] = True
            eff_pico["comparator"] = explicit_comp
            eff_pico["comparator_arm_label"] = explicit_comp
            eff_pico["comparator_query_en"] = explicit_comp
        else:
            sim_comp = str(eff_pico.get("comparator_arm_label") or eff_pico.get("comparator_query_en") or "").strip()
            if not sim_comp and eff_pico.get("comparator_explicit") is True:
                sim_comp = str(eff_pico.get("comparator") or "").strip()
            if not sim_comp and proto_comp and eff_pico.get("comparator_explicit") is not False:
                sim_comp = proto_comp
                eff_pico["comparator_explicit"] = True

        if explicit_intr:
            eff_pico["intervention"] = explicit_intr
            eff_pico["active_arm_label"] = explicit_intr
            eff_pico["intervention_query_en"] = explicit_intr
        elif sim_intr and not eff_pico.get("intervention"):
            eff_pico["intervention"] = sim_intr

        if explicit_cond:
            eff_pico["condition_query_en"] = explicit_cond
            eff_pico["population"] = explicit_cond
        if explicit_out:
            eff_pico["primary_outcome"] = explicit_out
            eff_pico["outcome_query_en"] = explicit_out

        return (eff_pico if eff_pico else None), sim_intr, sim_comp

    def start_simulated_cohort(
        self,
        *,
        target_rct: dict | None = None,
        pico: dict | None = None,
        idea_text: str = "",
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
        protocol: dict | None = None,
        sim_config: dict | None = None,
        confirm_arm_mismatch: bool = False,
        confirm_protocol_mismatch: bool = False,
    ) -> dict:
        cfg = dict(sim_config or {})
        apply_timeline_window(cfg)
        if str(intervention or "").strip():
            cfg.setdefault("intervention", str(intervention).strip())
        if str(comparator or "").strip():
            cfg.setdefault("comparator", str(comparator).strip())

        cases = int(cfg.get("cases", 1200))
        seed = int(cfg.get("seed", 42))
        bootstrap_iterations = int(cfg.get("bootstrap_iterations", 80))
        weight_method = str(cfg.get("weight_method", "overlap"))

        if not 100 <= cases <= MAX_CASES:
            raise ContractError("INVALID_CASE_COUNT", f"模拟样本量须在 100 至 {MAX_CASES} 之间。")
        if not 0 <= seed <= 2**32 - 1:
            raise ContractError("INVALID_SEED", "随机种子须在有效非负整数范围内。")
        if not 20 <= bootstrap_iterations <= MAX_BOOTSTRAP:
            raise ContractError("INVALID_BOOTSTRAP_ITERATIONS", f"Bootstrap 次数须在 20 至 {MAX_BOOTSTRAP} 之间。")
        if weight_method not in ("overlap", "stabilized_iptw", "iptw"):
            raise ContractError("INVALID_WEIGHT_METHOD", f"不支持的加权方式：{weight_method}")

        eff_pico, sim_intr, sim_comp = self.resolve_simulated_effective_pico(
            pico=pico,
            idea_text=idea_text,
            condition=condition,
            intervention=intervention,
            comparator=comparator,
            outcome=outcome,
            sim_config=cfg,
            protocol=protocol,
            target_rct=target_rct,
        )
        # Unconditional server-side 4D PICO-T alignment gate whenever `target_rct` is provided
        if target_rct:
            sim_cond = str((eff_pico or {}).get("condition_query_en") or "").strip()
            sim_out = str((eff_pico or {}).get("outcome_query_en") or (eff_pico or {}).get("primary_outcome") or "").strip()
            target_rct = verify_and_enrich_target_rct(
                target_rct,
                intervention=sim_intr,
                comparator=sim_comp,
                target_condition=sim_cond,
                target_outcome=sim_out,
                project_mode=SOURCE_MODE_SIMULATED_COHORT,
                confirm_arm_mismatch=confirm_arm_mismatch,
                confirm_protocol_mismatch=confirm_protocol_mismatch,
            )

        normalized_proto, dgp_params = build_simulated_protocol_and_dgp(
            target_rct=target_rct,
            pico=eff_pico,
            sim_config=cfg,
        )
        ns = self._namespace()
        self._enforce_protected_quota_before_create(ns)
        self._acquire_slot()
        try:
            started_utc = self._now_utc_iso()

            def _queued(run_id: str) -> dict:
                return {
                    "run_id": run_id,
                    "user_namespace": ns,
                    "state": "queued",
                    "kind": "simulated_cohort_tte",
                    "project_mode": SOURCE_MODE_SIMULATED_COHORT,
                    "source_mode": SOURCE_MODE_SIMULATED_COHORT,
                    "case_count": cases,
                    "seed": seed,
                    "bootstrap_iterations": bootstrap_iterations,
                    "weight_method": weight_method,
                    "sim_config": cfg,
                    "confirm_arm_mismatch": bool(confirm_arm_mismatch),
                    "confirm_protocol_mismatch": bool(confirm_protocol_mismatch),
                    "gate_status": None,
                    "stage": "queued",
                    "queued_utc": started_utc,
                    "started_utc": started_utc,
                }

            run_id, path, status = self._allocate_published_run(ns, _queued)
            _atomic_write_bytes(path / "protocol.json", _bytes(normalized_proto))
            _atomic_write_bytes(path / "dgp_params.json", _bytes(dgp_params))
            if target_rct:
                _atomic_write_bytes(path / "target_rct.json", _bytes(target_rct))
            if eff_pico:
                _atomic_write_bytes(path / "pico.json", _bytes(eff_pico))
            threading.Thread(target=self._execute_simulated, args=(path, status), daemon=True).start()
            return status
        except Exception:
            self._slot.release()
            raise

    def start_user_cohort(
        self,
        session_id: str,
        mapping: dict,
        *,
        target_rct: dict | None = None,
        seed: int = 42,
        bootstrap_iterations: int = 80,
        weight_method: str | None = None,
        condition_override: str = "",
        intervention_override: str = "",
        comparator_override: str = "",
        outcome_override: str = "",
        target_followup_days_override: float | None = None,
        confirm_arm_mismatch: bool = False,
        confirm_protocol_mismatch: bool = False,
    ) -> dict:
        if any(
            x.strip()
            for x in (condition_override, intervention_override, comparator_override, outcome_override)
        ) or target_followup_days_override is not None:
            self.save_session_pico_overrides(
                session_id,
                condition=condition_override,
                intervention=intervention_override,
                comparator=comparator_override,
                outcome=outcome_override,
                target_followup_days=target_followup_days_override,
            )
        sess = self.get_session(session_id)
        mapping = dict(mapping)
        apply_timeline_window(mapping)
        cohort_path = sess["cohort_path"]
        if not cohort_path.is_file():
            raise ContractError("SESSION_COHORT_MISSING", "会话中的队列数据文件已不存在，请重新上传。")

        chosen_weight = str(weight_method or mapping.get("weight_method") or "overlap")
        if chosen_weight not in ("overlap", "stabilized_iptw", "iptw"):
            raise ContractError("INVALID_WEIGHT_METHOD", f"不支持的加权方式：{chosen_weight}")
        seed_i = int(mapping.get("seed", seed))
        boot_i = int(mapping.get("bootstrap_iterations", bootstrap_iterations))
        if not 20 <= boot_i <= MAX_BOOTSTRAP:
            raise ContractError("INVALID_BOOTSTRAP_ITERATIONS", f"Bootstrap 次数须在 20 至 {MAX_BOOTSTRAP} 之间。")

        if target_rct:
            pctx = self.resolve_user_cohort_pico_context(
                sess,
                mapping,
                condition_override=condition_override,
                intervention_override=intervention_override,
                comparator_override=comparator_override,
                outcome_override=outcome_override,
                target_followup_days_override=target_followup_days_override,
            )
            target_rct = verify_and_enrich_target_rct(
                target_rct,
                intervention=pctx["intervention"],
                comparator=pctx["comparator"],
                target_condition=pctx["target_condition"],
                target_outcome=pctx["target_outcome"],
                target_followup_days=pctx["target_followup_days"],
                project_mode=SOURCE_MODE_USER_COHORT,
                confirm_arm_mismatch=confirm_arm_mismatch,
                confirm_protocol_mismatch=confirm_protocol_mismatch,
            )

        ns = self._namespace()
        self._enforce_protected_quota_before_create(ns)
        self._acquire_slot()
        try:
            started_utc = self._now_utc_iso()

            def _queued(run_id: str) -> dict:
                smeta_src = sess.get("meta") or {}
                out_st = {
                    "run_id": run_id,
                    "user_namespace": ns,
                    "session_id": session_id,
                    "state": "queued",
                    "kind": "user_cohort_tte",
                    "project_mode": SOURCE_MODE_USER_COHORT,
                    "source_mode": SOURCE_MODE_USER_COHORT,
                    "seed": seed_i,
                    "bootstrap_iterations": boot_i,
                    "weight_method": chosen_weight,
                    "confirm_arm_mismatch": bool(confirm_arm_mismatch),
                    "confirm_protocol_mismatch": bool(confirm_protocol_mismatch),
                    "gate_status": None,
                    "stage": "queued",
                    "queued_utc": started_utc,
                    "started_utc": started_utc,
                }
                if smeta_src.get("synthetic_builtin_verified") is True:
                    out_st["synthetic_builtin_verified"] = True
                    out_st["sample_id"] = smeta_src.get("canonical_sample_id") or smeta_src.get("sample_id")
                return out_st

            with self._tenant_lock(ns, shared=False):
                sdir = self._session_path(session_id, user_namespace=ns)
                if not cohort_path.is_file():
                    raise ContractError("SESSION_COHORT_MISSING", "会话中的队列数据文件已不存在，请重新上传。")
                run_id, path, status = self._allocate_published_run(ns, _queued)
                _atomic_write_bytes(path / "mapping.json", _bytes(mapping))
                if target_rct:
                    _atomic_write_bytes(path / "target_rct.json", _bytes(target_rct))
                smeta = dict(sess["meta"])
                smeta["run_ids"] = list(dict.fromkeys([*smeta.get("run_ids", []), run_id]))
                smeta["user_namespace"] = ns
                smeta["last_referenced_utc"] = started_utc
                if parse_strict_utc_iso(smeta.get("created_utc")) is None:
                    smeta["created_utc"] = started_utc
                if parse_strict_utc_iso(smeta.get("updated_utc")) is None:
                    smeta["updated_utc"] = started_utc
                _atomic_write_bytes(sdir / "session_meta.json", _bytes(smeta))

            threading.Thread(
                target=self._execute_user_cohort,
                args=(path, status, cohort_path, mapping, target_rct),
                daemon=True,
            ).start()
            return status
        except Exception:
            self._slot.release()
            raise

    def cancel_synthetic(self, run_id: str) -> dict:
        """Request idempotent cancellation of an in-flight synthetic_only run, scoped to its tenant."""
        ns = self._namespace()
        with self._tenant_lock(ns, shared=True):
            path = self._path(run_id, user_namespace=ns)
            if is_synthetic_instance_only():
                status = verify_synthetic_run_dir(path)
            else:
                status = self._status(path)
            if str(status.get("user_namespace") or "default") != ns:
                raise ContractError("RUN_NOT_FOUND", "run not found")
            effective_mode = status.get("source_mode") or status.get("project_mode")
            if effective_mode != SOURCE_MODE_SYNTHETIC_ONLY:
                raise ContractError("RUN_CANCEL_UNSUPPORTED", "only synthetic_only runs can be cancelled")
            with self._synthetic_cancel_lock:
                event = self._synthetic_cancel_events.get(run_id)
                event_ns = self._synthetic_cancel_namespaces.get(run_id)
                if event is not None and event_ns not in (None, ns):
                    raise ContractError("RUN_NOT_FOUND", "run not found")
                if event is not None:
                    event.set()
            state = status.get("state")
            in_flight = state in ("queued", "running", "adopting")
            if event is None and in_flight:
                status = verify_synthetic_run_dir(path) if is_synthetic_instance_only() else self._status(path)
                state = status.get("state")
                in_flight = state in ("queued", "running", "adopting")
        if event is None and in_flight:
            raise ContractError("RUN_CANCEL_UNAVAILABLE", "run is not active in this process")
        already_cancelled = (state == "failed" and status.get("error_code") == "RUN_CANCELLED")
        return {
            "run_id": run_id,
            "kind": status.get("kind"),
            "cancel_requested": event is not None or already_cancelled,
            "already_terminal": not in_flight,
            "state": state,
            "stage": status.get("stage"),
            "error_code": status.get("error_code"),
            "user_namespace": ns,
        }

    @staticmethod
    def _discard_partial_synthetic_artifacts(path: Path) -> None:
        for child in path.iterdir():
            if child.name == "status.json":
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()

    def _command(self, command, deadline, env, permitted=(0,), cancel_event=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("TTE run exceeded 90 seconds")
        if cancel_event is not None and cancel_event.is_set():
            raise _SyntheticRunCancelled()
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("TTE run exceeded 90 seconds")
                if cancel_event is not None and cancel_event.is_set():
                    raise _SyntheticRunCancelled()
                try:
                    _stdout, stderr = process.communicate(timeout=min(0.25, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode not in permitted:
            raise RuntimeError(stderr.strip() or "TTE command failed")
        return process.returncode

    def _empty_eligibility_gate(self, path, screen):
        diagnostics = path / "diagnostics"
        diagnostics.mkdir(mode=0o700)
        payload = {
            "gate_status": "blocked",
            "initial_n": screen["eligible_rows"],
            "gate_failures": [
                {
                    "code": "NO_ELIGIBLE_SYNTHETIC_RISK_SET",
                    "detail": "No eligible synthetic rows remain in both strategy arms after screening",
                }
            ],
            "weight_method": "overlap",
        }
        (diagnostics / "diagnostics_summary.json").write_bytes(_bytes(payload))
        with (diagnostics / "balance_diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
            stream.write("covariate,abs_smd_unweighted,abs_smd_weighted\n")
        with (diagnostics / "attrition_table.csv").open("w", encoding="utf-8", newline="") as stream:
            stream.write("step_id,remaining_n,excluded_n,excluded_primary_events,excluded_competing_events,arm_counts_json\n")

    def _execute(self, path, status, protocol, cancel_event=None):
        try:
            status = dict(status, state="running")
            deadline = time.monotonic() + RUN_TIMEOUT_SECONDS

            def ensure_active():
                if time.monotonic() >= deadline:
                    raise TimeoutError("TTE run exceeded 90 seconds")
                if cancel_event is not None and cancel_event.is_set():
                    raise _SyntheticRunCancelled()

            def mark_timeout():
                self._discard_partial_synthetic_artifacts(path)
                self._write_status(
                    path,
                    dict(status, state="failed", stage="timed_out", error_code="RUN_TIMEOUT",
                         gate_status=None, error="运行超过 90 秒，请减少队列行数或 Bootstrap 次数。",
                         finished_utc=self._monotonic_terminal_utc_iso(status)),
                )

            def advance(stage):
                ensure_active()
                status["stage"] = stage
                self._write_status(path, status)

            advance("protocol_validation")
            env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            protocol_path = str(path / "protocol.json")
            prefix = [sys.executable, "-m", "emulatrx_tte"]
            self._command([*prefix, "validate-protocol", "--protocol", protocol_path,
                           "--out", str(path / "protocol_check")], deadline, env, cancel_event=cancel_event)
            advance("synthetic_generation")
            self._command([*prefix, "synth", "--protocol", protocol_path, "--seed", str(status["seed"]),
                           "--cases", str(status["case_count"]), "--out", str(path / "cohort")], deadline, env, cancel_event=cancel_event)
            cohort_file = path / "cohort" / "cohort.csv"
            cohort_manifest = json.loads((path / "cohort" / "run_manifest.json").read_text(encoding="utf-8"))
            if cohort_manifest["output_sha256"]["cohort.csv"] != _sha256(cohort_file):
                raise RuntimeError("generated cohort hash mismatch")
            advance("eligibility_screening")
            screen = screen_cohort(protocol, cohort_file, path / "screen")
            status["cohort_rows"] = screen["generated_rows"]
            status["eligible_rows"] = screen["eligible_rows"]
            status["screen_arm_counts"] = screen["arm_counts"]
            status["cohort_columns"], _ = _csv_rows(cohort_file, limit=1)
            eligible_file = path / "screen" / "eligible_cohort.csv"
            if screen["eligible_rows"] == 0 or any(count == 0 for count in screen["arm_counts"].values()):
                self._empty_eligibility_gate(path, screen)
                status["gate_status"] = "blocked"
            else:
                advance("diagnostics")
                diag_code = self._command([*prefix, "diagnose", "--protocol", protocol_path,
                                           "--cohort", str(eligible_file), "--weight-method", "overlap",
                                           "--out", str(path / "diagnostics")], deadline, env, permitted=(0, 3), cancel_event=cancel_event)
                status["gate_status"] = "blocked" if diag_code == 3 else "passed"
                diag_manifest = json.loads((path / "diagnostics" / "run_manifest.json").read_text(encoding="utf-8"))
                if diag_manifest["cohort_sha256"] != _sha256(eligible_file) or diag_manifest["gate_status"] != status["gate_status"]:
                    raise RuntimeError("diagnostic input or gate hash mismatch")
                if diag_code == 0:
                    advance("estimation")
                    self._command([*prefix, "estimate", "--protocol", protocol_path,
                                   "--diagnostics-dir", str(path / "diagnostics"), "--seed", str(status["seed"]),
                                   "--bootstrap-iterations", str(status["bootstrap_iterations"]),
                                   "--out", str(path / "estimates")], deadline, env, cancel_event=cancel_event)
                    est_manifest = json.loads((path / "estimates" / "run_manifest.json").read_text(encoding="utf-8"))
                    if est_manifest["diagnostics_manifest_sha256"] != _sha256(path / "diagnostics" / "run_manifest.json"):
                        raise RuntimeError("estimate diagnostic lineage mismatch")
                    if protocol.get("prespecified_subgroups") and is_subgroup_hte_enabled():
                        advance("subgroup_hte")
                        hte_result = analyze_subgroup_hte(
                            protocol, eligible_file, data_mode=SOURCE_MODE_SYNTHETIC_ONLY,
                            overall_gate_passed=True, seed=status["seed"],
                            bootstrap_iterations=max(20, min(100, status["bootstrap_iterations"])),
                        )
                        hte_svg = render_subgroup_svg(hte_result)
                        _atomic_write_bytes(path / "subgroup_hte.json", _bytes(hte_result))
                        _atomic_write_bytes(path / "subgroup_hte.svg", hte_svg.encode("utf-8"))
            advance("artifact_audit")
            write_protocol_documents_to_dir(path, protocol)
            if (path / "frozen_design.json").is_file():
                self._append_frozen_design_to_docs(path)
            ensure_active()
            if status["gate_status"] == "passed":
                if (path / "estimates" / "audit_report.md").is_file():
                    shutil.copyfile(path / "estimates" / "audit_report.md", path / "audit_report.md")
                if (path / "estimates" / "estimates.json").is_file():
                    shutil.copyfile(path / "estimates" / "estimates.json", path / "estimates.json")
                self._write_combined_cif_curves_csv(path / "estimates" / "curves", path / "cif_curves.csv")
            ensure_active()

            protocol_manifest = json.loads((path / "protocol_check" / "run_manifest.json").read_text(encoding="utf-8"))
            finished_utc = self._monotonic_terminal_utc_iso(status)
            status["state"] = "completed" if status["gate_status"] == "passed" else "blocked"
            status["stage"] = "complete"
            status["finished_utc"] = finished_utc

            base_manifest = {
                "source_mode": "synthetic_only",
                "code_commit": protocol_manifest["code_commit"],
                "code_dirty": protocol_manifest["code_dirty"],
                "tte_dependency_commit": os.environ.get("EMULATRX_TTE_DEPENDENCY_COMMIT"),
                "gate_status": status["gate_status"],
                "cohort_rows": screen["generated_rows"],
                "eligible_rows": screen["eligible_rows"],
                "dependency_versions": protocol_manifest["dependency_versions"],
                "output_sha256": {},
                **({"frozen_protocol_sha256": status["frozen_protocol_sha256"],
                    "design_version": status["design_version"],
                    "post_hoc_amendment": status["post_hoc_amendment"]}
                   if status.get("frozen_protocol_sha256") else {}),
            }
            _atomic_write_bytes(path / "preview_manifest.json", _bytes(base_manifest))
            if status["gate_status"] == "passed":
                attach_tipping_contour_to_bundle_dir(path, status_override=status)
                ensure_active()
                self._publish_synthetic_report(path, status)
                ensure_active()
            attach_executive_dossier_to_bundle_dir(path, status_override=status)
            ensure_active()

            files = sorted(
                (p for p in path.rglob("*") if p.is_file() and not p.is_symlink()),
                key=lambda item: str(item.relative_to(path)),
            )
            total_bytes = sum(p.stat().st_size for p in files)
            if total_bytes > MAX_ARTIFACT_BYTES:
                raise RuntimeError("run artifacts exceed limit")
            status["artifact_bytes"] = total_bytes
            out_sha = {
                p.relative_to(path).as_posix(): _sha256(p)
                for p in files
                if p.relative_to(path).as_posix() not in ("status.json", "preview_manifest.json", "run_manifest.json")
                and not p.name.startswith(".status-")
                and not p.name.startswith(".")
            }
            manifest = {
                **base_manifest,
                "output_sha256": out_sha,
            }
            run_manifest = {
                "status": "completed" if status["gate_status"] == "passed" else "gate_blocked",
                "activity": "tte_synthetic_preview_bundle",
                **base_manifest,
                "output_paths": sorted(out_sha),
                "output_sha256": out_sha,
                "output_bytes": {name: (path / name).stat().st_size for name in ("subgroup_hte.json", "subgroup_hte.svg") if (path / name).is_file()},
                "run_at_utc": finished_utc,
            }
            _atomic_write_bytes(path / "preview_manifest.json", _bytes(manifest))
            _atomic_write_bytes(path / "run_manifest.json", _bytes(run_manifest))
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                with self._synthetic_cancel_lock:
                    ensure_active()
                    self._write_status(path, status)
                    if time.monotonic() >= deadline:
                        mark_timeout()
                        return
                    self._synthetic_cancel_events.pop(status["run_id"], None)
                    self._synthetic_cancel_namespaces.pop(status["run_id"], None)
        except _SyntheticRunCancelled:
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._discard_partial_synthetic_artifacts(path)
                self._write_status(path, dict(status, state="failed", stage="cancelled",
                                              error_code="RUN_CANCELLED", gate_status=None,
                                              finished_utc=self._monotonic_terminal_utc_iso(status)))
        except (subprocess.TimeoutExpired, TimeoutError):
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                mark_timeout()
        except ContractError as exc:
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._write_status(
                    path,
                    dict(
                        status,
                        state="failed",
                        error=f"{exc.code}: {exc}",
                        finished_utc=self._monotonic_terminal_utc_iso(status),
                    ),
                )
        except (OSError, ValueError, RuntimeError):
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._write_status(
                    path,
                    dict(
                        status,
                        state="failed",
                        error="运行在当前阶段失败；请检查方案、门禁或资源配额。",
                        finished_utc=self._monotonic_terminal_utc_iso(status),
                    ),
                )
        finally:
            with self._synthetic_cancel_lock:
                self._synthetic_cancel_events.pop(status["run_id"], None)
                self._synthetic_cancel_namespaces.pop(status["run_id"], None)
            self._slot.release()

    def _execute_simulated(self, path: Path, status: dict) -> None:
        try:
            status = dict(status, state="running", stage="simulated_generation_and_estimation")
            self._write_status(path, status)
            bundle_dir = path / "bundle"
            res, code = run_simulated_cohort_pipeline(
                path / "protocol.json",
                seed=status["seed"],
                cases=status["case_count"],
                weight_method=status["weight_method"],
                bootstrap_iterations=status["bootstrap_iterations"],
                out_dir=bundle_dir,
                dgp_params_path=path / "dgp_params.json",
                confirm_arm_mismatch=bool(status.get("confirm_arm_mismatch") is True),
                confirm_protocol_mismatch=bool(status.get("confirm_protocol_mismatch") is True),
            )
            diag = json.loads((bundle_dir / "diagnostics_summary.json").read_text(encoding="utf-8"))
            run_man = json.loads((bundle_dir / "run_manifest.json").read_text(encoding="utf-8"))
            status["cohort_rows"] = status["case_count"]
            status["eligible_rows"] = diag.get("retained_n", 0)
            if (bundle_dir / "cohort.csv").is_file():
                status["cohort_columns"], _ = _csv_rows(bundle_dir / "cohort.csv", limit=1)
            else:
                status["cohort_columns"] = []
            status["gate_status"] = "blocked" if code == 3 else "passed"
            for doc_name in ("protocol_document.md", "protocol_document.html"):
                if (bundle_dir / doc_name).is_file():
                    shutil.copyfile(bundle_dir / doc_name, path / doc_name)
            if status["gate_status"] == "passed":
                if (bundle_dir / "audit_report.md").is_file():
                    shutil.copyfile(bundle_dir / "audit_report.md", path / "audit_report.md")
                if (bundle_dir / "estimates.json").is_file():
                    shutil.copyfile(bundle_dir / "estimates.json", path / "estimates.json")
                for tip_name in (TIPPING_CONTOUR_JSON_FILENAME, TIPPING_CONTOUR_SVG_FILENAME):
                    if (bundle_dir / tip_name).is_file():
                        shutil.copyfile(bundle_dir / tip_name, path / tip_name)
                self._write_combined_cif_curves_csv(bundle_dir / "curves", path / "cif_curves.csv")

            finished_utc = self._monotonic_terminal_utc_iso(status)
            status["state"] = "completed" if code == 0 else "blocked"
            status["stage"] = "complete"
            status["finished_utc"] = finished_utc

            base_man = {
                "source_mode": SOURCE_MODE_SIMULATED_COHORT,
                "code_commit": run_man["code_commit"],
                "code_dirty": run_man["code_dirty"],
                "tte_dependency_commit": os.environ.get("EMULATRX_TTE_DEPENDENCY_COMMIT"),
                "gate_status": status["gate_status"],
                "cohort_rows": status["cohort_rows"],
                "eligible_rows": status["eligible_rows"],
                "dependency_versions": run_man["dependency_versions"],
                "output_sha256": {},
            }
            _atomic_write_bytes(path / "preview_manifest.json", _bytes(base_man))
            self._publish_dualmode_report(path, status)
            if (path / "dualmode_report.html").is_file():
                shutil.copyfile(path / "dualmode_report.html", path / "report.html")
            attach_executive_dossier_to_bundle_dir(
                path,
                confirm_arm_mismatch=bool(status.get("confirm_arm_mismatch") is True),
                confirm_protocol_mismatch=bool(status.get("confirm_protocol_mismatch") is True),
                status_override=status,
            )

            files = sorted(
                (p for p in path.rglob("*") if p.is_file() and not p.is_symlink()),
                key=lambda item: str(item.relative_to(path)),
            )
            out_sha = {
                p.relative_to(path).as_posix(): _sha256(p)
                for p in files
                if p.relative_to(path).as_posix() not in ("status.json", "preview_manifest.json", "run_manifest.json")
                and not p.name.startswith(".status-")
                and not p.name.startswith(".")
            }
            preview_man = {**base_man, "output_sha256": out_sha}
            unified_man = {
                "status": "completed" if status["gate_status"] == "passed" else "gate_blocked",
                "activity": "tte_simulated_cohort_bundle",
                **base_man,
                "output_paths": sorted(out_sha),
                "output_sha256": out_sha,
                "run_at_utc": finished_utc,
            }
            _atomic_write_bytes(path / "preview_manifest.json", _bytes(preview_man))
            _atomic_write_bytes(path / "run_manifest.json", _bytes(unified_man))
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._write_status(path, status)
        except ContractError as exc:
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._write_status(
                    path,
                    dict(
                        status,
                        state="failed",
                        error=f"{exc.code}: {exc}",
                        finished_utc=self._monotonic_terminal_utc_iso(status),
                    ),
                )
        except Exception as exc:
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._write_status(
                    path,
                    dict(
                        status,
                        state="failed",
                        error=f"模拟预演运行失败：{exc}",
                        finished_utc=self._monotonic_terminal_utc_iso(status),
                    ),
                )
        finally:
            self._slot.release()

    def _execute_user_cohort(self, path: Path, status: dict, cohort_path: Path, mapping: dict, target_rct: dict | None) -> None:
        try:
            status = dict(status, state="running", stage="cohort_ingestion_and_estimation")
            self._write_status(path, status)
            bundle_dir = path / "bundle"
            res, code = run_user_cohort_pipeline(
                cohort_path,
                mapping,
                out_dir=bundle_dir,
                target_rct=target_rct,
                seed=status["seed"],
                bootstrap_iterations=status["bootstrap_iterations"],
                weight_method=status["weight_method"],
                confirm_arm_mismatch=bool(status.get("confirm_arm_mismatch") is True),
                confirm_protocol_mismatch=bool(status.get("confirm_protocol_mismatch") is True),
            )
            diag = json.loads((bundle_dir / "diagnostics_summary.json").read_text(encoding="utf-8"))
            run_man = json.loads((bundle_dir / "run_manifest.json").read_text(encoding="utf-8"))
            status["cohort_rows"] = res["raw_row_count"]
            status["eligible_rows"] = diag.get("retained_n", res["eligible_row_count"])
            status["input_sha256"] = res["input_sha256"]
            status["gate_status"] = "blocked" if code == 3 else "passed"
            if (bundle_dir / "standardized_cohort.csv").is_file():
                status["cohort_columns"], _ = _csv_rows(bundle_dir / "standardized_cohort.csv", limit=1)
            else:
                status["cohort_columns"] = []
            for doc_name in ("protocol_document.md", "protocol_document.html"):
                if (bundle_dir / doc_name).is_file():
                    shutil.copyfile(bundle_dir / doc_name, path / doc_name)
            if status["gate_status"] == "passed":
                if (bundle_dir / "audit_report.md").is_file():
                    shutil.copyfile(bundle_dir / "audit_report.md", path / "audit_report.md")
                if (bundle_dir / "estimates.json").is_file():
                    shutil.copyfile(bundle_dir / "estimates.json", path / "estimates.json")
                for tip_name in (TIPPING_CONTOUR_JSON_FILENAME, TIPPING_CONTOUR_SVG_FILENAME):
                    if (bundle_dir / tip_name).is_file():
                        shutil.copyfile(bundle_dir / tip_name, path / tip_name)
                self._write_combined_cif_curves_csv(bundle_dir / "curves", path / "cif_curves.csv")

            finished_utc = self._monotonic_terminal_utc_iso(status)
            status["state"] = "completed" if code == 0 else "blocked"
            status["stage"] = "complete"
            status["finished_utc"] = finished_utc

            base_man = {
                "source_mode": SOURCE_MODE_USER_COHORT,
                "code_commit": run_man["code_commit"],
                "code_dirty": run_man["code_dirty"],
                "tte_dependency_commit": os.environ.get("EMULATRX_TTE_DEPENDENCY_COMMIT"),
                "gate_status": status["gate_status"],
                "cohort_rows": status["cohort_rows"],
                "eligible_rows": status["eligible_rows"],
                "input_sha256": res["input_sha256"],
                "dependency_versions": run_man["dependency_versions"],
                "output_sha256": {},
            }
            _atomic_write_bytes(path / "preview_manifest.json", _bytes(base_man))
            self._publish_dualmode_report(path, status)
            if (path / "dualmode_report.html").is_file():
                shutil.copyfile(path / "dualmode_report.html", path / "report.html")
            attach_executive_dossier_to_bundle_dir(
                path,
                confirm_arm_mismatch=bool(status.get("confirm_arm_mismatch") is True),
                confirm_protocol_mismatch=bool(status.get("confirm_protocol_mismatch") is True),
                status_override=status,
            )

            files = sorted(
                (p for p in path.rglob("*") if p.is_file() and not p.is_symlink()),
                key=lambda item: str(item.relative_to(path)),
            )
            out_sha = {
                p.relative_to(path).as_posix(): _sha256(p)
                for p in files
                if p.relative_to(path).as_posix() not in ("status.json", "preview_manifest.json", "run_manifest.json")
                and not p.name.startswith(".status-")
                and not p.name.startswith(".")
                and p.relative_to(path).as_posix() not in ("bundle/standardized_cohort.csv", "bundle/weighted_cohort.csv")
            }
            preview_man = {**base_man, "output_sha256": out_sha}
            unified_man = {
                "status": "completed" if status["gate_status"] == "passed" else "gate_blocked",
                "activity": "tte_user_cohort_bundle",
                **base_man,
                "output_paths": sorted(out_sha),
                "output_sha256": out_sha,
                "run_at_utc": finished_utc,
            }
            _atomic_write_bytes(path / "preview_manifest.json", _bytes(preview_man))
            _atomic_write_bytes(path / "run_manifest.json", _bytes(unified_man))
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._write_status(path, status)
        except ContractError as exc:
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._write_status(
                    path,
                    dict(
                        status,
                        state="failed",
                        error=f"{exc.code}: {exc}",
                        finished_utc=self._monotonic_terminal_utc_iso(status),
                    ),
                )
        except Exception as exc:
            with self._tenant_lock(str(status.get("user_namespace") or "default"), shared=False):
                self._write_status(
                    path,
                    dict(
                        status,
                        state="failed",
                        error=f"自有队列分析失败：{exc}",
                        finished_utc=self._monotonic_terminal_utc_iso(status),
                    ),
                )
        finally:
            self._slot.release()

    def _bind_worker_namespace(self, status: dict):
        return CURRENT_USER_NAMESPACE.set(str(status.get("user_namespace") or "default"))

    @staticmethod
    def _write_combined_cif_curves_csv(curves_dir: Path, dest: Path) -> bool:
        if not curves_dir.is_dir():
            return False
        curve_files = [p for p in sorted(curves_dir.glob("*.csv")) if p.is_file() and not p.is_symlink()]
        if not curve_files:
            return False
        fieldnames: list[str] | None = None
        merged_rows: list[dict[str, str]] = []
        for cpath in curve_files:
            with cpath.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames and fieldnames is None:
                    fieldnames = list(reader.fieldnames)
                for row in reader:
                    merged_rows.append(dict(row))
        if not fieldnames:
            shutil.copyfile(curve_files[0], dest)
            return True
        import io as _io

        buf = _io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in merged_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
        _atomic_write_bytes(dest, buf.getvalue().encode("utf-8"))
        return True

    def _publish_synthetic_report(self, path: Path, status: dict) -> None:
        if status.get("kind", "synthetic_tte") != "synthetic_tte":
            return
        token = self._bind_worker_namespace(status)
        try:
            import html as _html
            from .tte_views import report_view

            view = self._materialize(path, status)
            if "normalized_protocol" not in view:
                return
            body = report_view(view, path.parent)
            title = f"EmulatRx · 合成目标试验模拟研究方案与分析报告（{view['normalized_protocol']['study_title']}）"
            code_commit = str((view.get("preview_manifest") or {}).get("code_commit") or "development")
            doc = (
                "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
                "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                f"<title>{_html.escape(title)}</title>"
                "<style>:root{--ink:#18332f;--muted:#536965;--line:#d5dfd9;--paper:#fbfaf6;--accent:#176b5e;--soft:#e9f3ee;--warn:#fff1d7}"
                "*{box-sizing:border-box}body{font:16px/1.65 'PingFang SC','Noto Sans CJK SC','Source Han Sans SC',sans-serif;background:#eef2ef;color:var(--ink);margin:0}"
                "main{max-width:1180px;margin:22px auto;padding:clamp(18px,3vw,40px);background:var(--paper);border:1px solid var(--line);box-shadow:0 8px 28px #18332f12}"
                "h1,h2,h3{font-family:'Noto Serif CJK SC','Songti SC',serif;line-height:1.35}h1{margin:0 0 6px;font-size:1.82rem}h2{margin:32px 0 14px;font-size:1.48rem;border-bottom:1px solid var(--line);padding-bottom:8px}h3{margin:18px 0 8px;font-size:1.14rem}"
                "p{max-width:86ch}.eyebrow{font-size:.78rem;letter-spacing:.1em;color:var(--accent);font-weight:700}"
                ".notice{background:var(--warn);border-left:5px solid #a26416;padding:12px 16px;margin:16px 0;font-size:.92rem}.error{background:#fff0ec;color:#912b1d;border-left:4px solid #ae4937;padding:10px 14px}"
                "pre{white-space:pre-wrap;word-break:break-word;background:#eef2ef;padding:14px;max-height:550px;overflow:auto;font-size:.82rem}details{border:1px solid var(--line);border-radius:5px;background:#fff;margin:14px 0;padding:10px 14px}summary{cursor:pointer;font-weight:700;color:var(--accent)}"
                ".scroll{overflow:auto;max-width:100%}table{border-collapse:collapse;width:100%;font-size:.88rem}td,th{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{background:#eef3ef}"
                "figure{display:inline-block;vertical-align:top;max-width:48.5%;min-width:320px;margin:8px 1% 8px 0}figure svg{width:100%;height:auto;background:#f8faf8}figcaption{font-weight:700;margin-bottom:6px}.legend{font-size:.8rem;margin-top:6px}a{color:#125e53}code{font-size:.82rem;word-break:break-all}"
                "@media print{body{background:white;color:#111}main{border:0;box-shadow:none;max-width:none;margin:0;padding:0}.notice{background:white;border:1px solid #aaa}.print-hide{display:none!important}details{border:0;padding:0}details>summary{display:none}details>*{display:block}figure{break-inside:avoid}.scroll{overflow:visible}table{font-size:9pt}td,th{white-space:normal;padding:4px}}"
                "</style></head><body><main>"
                "<h1>EmulatRx · 目标试验模拟（TTE）双轨研究工作台</h1>"
                "<div class=\"notice\"><strong>方法学与数据隐私边界：</strong>合成基准（synthetic_only）为完全合成教学实例，非真实患者数据、非临床疗效证据。</div>"
                f"<p class=\"eyebrow\">确定性引擎提交 <code>{_html.escape(code_commit)}</code></p>"
                f"{body}</main></body></html>"
            )
            _atomic_write_bytes(path / "report.html", doc.encode("utf-8"))
        finally:
            CURRENT_USER_NAMESPACE.reset(token)

    def _publish_dualmode_report(self, path: Path, status: dict) -> None:
        if status.get("kind") not in ("user_cohort_tte", "simulated_cohort_tte"):
            return
        token = self._bind_worker_namespace(status)
        try:
            from .dualmode_views import render_dualmode_run_view

            view = self._materialize(path, status)
            if "normalized_protocol" not in view:
                return
            html = render_dualmode_run_view(view, self.root, standalone_report=True)
            _atomic_write_bytes(path / "dualmode_report.html", html.encode("utf-8"))
        except Exception:
            return
        finally:
            CURRENT_USER_NAMESPACE.reset(token)

    def get(self, run_id):
        ns = self._namespace()
        with self._tenant_lock(ns, shared=True):
            path = self._path(run_id, user_namespace=ns)
            if is_synthetic_instance_only():
                status = verify_synthetic_run_dir(path)
            else:
                status = self._status(path)
            return self._materialize(path, status)

    def _materialize(self, path: Path, status: dict):
        run_id = status["run_id"]
        if status.get("kind") == "transportability_iosw":
            from emulatrx_tte.transportability import assert_transportability_enabled
            assert_transportability_enabled()
        if status["state"] not in ("completed", "blocked"):
            return status

        kind = status.get("kind", "synthetic_tte")
        if kind == "grace_period_ccw":
            ccw_out = {**status, "available_artifacts": self.artifacts(run_id, _status_override=status)}
            if status.get("gate_status") == "passed" and is_tipping_contour_enabled() and (path / "ccw_estimates.json").is_file():
                ccw_est = json.loads((path / "ccw_estimates.json").read_text(encoding="utf-8"))
                if ccw_est.get("tipping_point_sensitivity") is not None:
                    ccw_out["tipping_point_sensitivity"] = ccw_est["tipping_point_sensitivity"]
            return ccw_out
        if kind == "ltmle":
            from emulatrx_tte._common import is_ltmle_enabled
            if not is_ltmle_enabled():
                raise ContractError("LTMLE_DISABLED", "LTMLE_DISABLED: module disabled")
            for name in ('ltmle_vs_gformula_cif.svg','ltmle_report.html','clinician_executive_dossier.html'):
                candidate=path/name
                if os.path.lexists(candidate):self._assert_run_artifact_contained(path,candidate)
            result={**status,"available_artifacts":self.artifacts(run_id,_status_override=status)}
            result['diagnostics']=json.loads(self._assert_run_artifact_contained(path,path/'ltmle_diagnostics.json').read_text(encoding='utf-8'))
            if status.get('gate_status')=='passed':result['estimates']=json.loads(self._assert_run_artifact_contained(path,path/'ltmle_estimates.json').read_text(encoding='utf-8'))
            return result
        if kind == "gformula":
            from emulatrx_tte._common import is_gformula_enabled
            if not is_gformula_enabled():
                raise ContractError("GFORMULA_DISABLED", "GFORMULA_DISABLED: module disabled")
            result={**status,"available_artifacts":self.artifacts(run_id,_status_override=status)}
            result['diagnostics']=json.loads(self._assert_run_artifact_contained(path,path/'gformula_natural_course.json').read_text(encoding='utf-8'))
            if status.get('gate_status')=='passed':result['estimates']=json.loads(self._assert_run_artifact_contained(path,path/'gformula_estimates.json').read_text(encoding='utf-8'))
            return result
        if kind == "sequential_trials":
            from emulatrx_tte._common import is_sequential_trials_enabled
            if not is_sequential_trials_enabled():
                raise ContractError("SEQUENTIAL_TRIALS_DISABLED", "Sequential trials are disabled")
            result = {**status, "available_artifacts": self.artifacts(run_id, _status_override=status)}
            result["diagnostics"] = json.loads((path / "sequential_diagnostics.json").read_text(encoding="utf-8"))
            if status.get("gate_status") == "passed":
                result["estimates"] = json.loads((path / "sequential_estimates.json").read_text(encoding="utf-8"))
            return result
        if kind == "outcome_misclassification_qba":
            from emulatrx_tte.misclassification_qba import is_outcome_misclassification_qba_enabled
            if not is_outcome_misclassification_qba_enabled():
                raise ContractError("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "Outcome misclassification QBA is disabled")
            result = {**status, "available_artifacts": self.artifacts(run_id, _status_override=status)}
            name = "misclassification_diagnostics.json" if status.get("gate_status") == "blocked" else "misclassification_qba.json"
            summary = json.loads(self._assert_run_artifact_contained(path, path / name).read_text(encoding="utf-8"))
            result["diagnostics"] = summary if status.get("gate_status") == "blocked" else summary["pba"]["diagnostics"]
            if status.get("gate_status") == "passed":
                result["estimates"] = summary
            return result
        if kind == "exposure_misclassification_qba":
            from emulatrx_tte.exposure_misclassification_qba import is_exposure_misclassification_qba_enabled
            if not is_exposure_misclassification_qba_enabled():
                raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", "Exposure misclassification QBA is disabled")
            result = {**status, "available_artifacts": self.artifacts(run_id, _status_override=status)}
            name = ("exposure_misclassification_diagnostics.json" if status.get("gate_status") == "blocked"
                    else "exposure_misclassification_qba.json")
            summary = json.loads(self._assert_run_artifact_contained(path, path / name).read_text(encoding="utf-8"))
            result["diagnostics"] = summary if status.get("gate_status") == "blocked" else summary["pba"]["diagnostics"]
            if status.get("gate_status") == "passed":
                result["estimates"] = summary
            return result
        if kind == "transportability_iosw":
            from emulatrx_tte.transportability import assert_transportability_enabled
            assert_transportability_enabled()
            result = {**status, "available_artifacts": self.artifacts(run_id, _status_override=status)}
            diag_path = self._assert_run_artifact_contained(path, path / "transportability_diagnostics.json")
            result["diagnostics"] = json.loads(diag_path.read_text(encoding="utf-8"))
            if status.get("gate_status") == "passed":
                est_path = self._assert_run_artifact_contained(path, path / "transportability_estimates.json")
                result["estimates"] = json.loads(est_path.read_text(encoding="utf-8"))
            return result
        if kind == "synthetic_tte":
            diagnostic = json.loads((path / "diagnostics" / "diagnostics_summary.json").read_text(encoding="utf-8"))
            _, screening_attrition = _csv_rows(path / "screen" / "eligibility_attrition.csv", limit=30)
            _, diagnosis_attrition = _csv_rows(path / "diagnostics" / "attrition_table.csv", limit=30)
            _, balance = _csv_rows(path / "diagnostics" / "balance_diagnostics.csv", limit=50)
            _, sample = _csv_rows(path / "cohort" / "cohort.csv", limit=8)
            manifest = json.loads((path / "preview_manifest.json").read_text(encoding="utf-8"))
            result = {
                **status,
                "normalized_protocol": json.loads((path / "protocol_check" / "normalized_protocol.json").read_text(encoding="utf-8")),
                "diagnostics": diagnostic,
                "attrition": screening_attrition + diagnosis_attrition,
                "balance": balance,
                "sample_cases": sample,
                "preview_manifest": manifest,
                "available_artifacts": self.artifacts(run_id, _status_override=status),
            }
            if status["gate_status"] == "passed":
                estimates = json.loads((path / "estimates" / "estimates.json").read_text(encoding="utf-8"))
                est_summary = {
                    "co_presented_comparison_table": estimates["co_presented_comparison_table"],
                    "arm_cif_summaries": estimates["arm_cif_summaries"],
                    "methodological_warnings": estimates["methodological_warnings"],
                }
                if is_tipping_contour_enabled() and estimates.get("tipping_point_sensitivity") is not None:
                    est_summary["tipping_point_sensitivity"] = estimates["tipping_point_sensitivity"]
                    result["tipping_point_sensitivity"] = estimates["tipping_point_sensitivity"]
                result["estimates"] = est_summary
                qba_path = path / "misclassification_qba.json"
                from emulatrx_tte.misclassification_qba import is_outcome_misclassification_qba_enabled
                if is_outcome_misclassification_qba_enabled() and qba_path.is_file():
                    qba = json.loads(self._assert_run_artifact_contained(path, qba_path).read_text(encoding="utf-8"))
                    result["outcome_misclassification_qba"] = {"t_star": qba["t_star"], "pba": qba["pba"]}
            return result

        # Dual-mode bundle (`simulated_cohort_tte` or `user_cohort_tte`)
        bdir = path / "bundle"
        norm_proto = json.loads((bdir / "normalized_protocol.json").read_text(encoding="utf-8"))
        diagnostic = json.loads((bdir / "diagnostics_summary.json").read_text(encoding="utf-8"))
        _, diag_attr = _csv_rows(bdir / "attrition_table.csv", limit=30)
        ingest_attr = []
        if (bdir / "ingest_attrition.csv").is_file():
            _, ingest_attr = _csv_rows(bdir / "ingest_attrition.csv", limit=30)
        # Avoid duplicate baseline row between ingest_attrition final row and diag_attr initial_cohort row
        merged_attr = list(ingest_attr)
        for row in diag_attr:
            if merged_attr and row.get("step_id") == "initial_cohort":
                continue
            merged_attr.append(row)

        _, balance = _csv_rows(bdir / "balance_diagnostics.csv", limit=80)
        manifest = json.loads((path / "preview_manifest.json").read_text(encoding="utf-8"))
        target_rct = json.loads((path / "target_rct.json").read_text(encoding="utf-8")) if (path / "target_rct.json").is_file() else norm_proto.get("target_rct")
        ingest_manifest = json.loads((bdir / "ingest_manifest.json").read_text(encoding="utf-8")) if (bdir / "ingest_manifest.json").is_file() else None

        arm_ids = [s["id"] for s in norm_proto["treatment_strategies"]]
        active_id = arm_ids[1] if len(arm_ids) > 1 else arm_ids[0]
        ps_hist = _propensity_bins_by_arm(bdir / "weighted_cohort.csv", arm_ids, active_id)

        result = {
            **status,
            "normalized_protocol": norm_proto,
            "target_rct": target_rct,
            "ingest_manifest": ingest_manifest,
            "diagnostics": diagnostic,
            "attrition": merged_attr,
            "balance": balance,
            "propensity_overlap": ps_hist,
            "preview_manifest": manifest,
            "available_artifacts": self.artifacts(run_id, _status_override=status),
        }
        if status["gate_status"] == "passed":
            estimates = json.loads((bdir / "estimates.json").read_text(encoding="utf-8"))
            if not is_tipping_contour_enabled() and "tipping_point_sensitivity" in estimates:
                estimates = {k: v for k, v in estimates.items() if k != "tipping_point_sensitivity"}
            result["estimates"] = estimates
            if is_tipping_contour_enabled() and estimates.get("tipping_point_sensitivity") is not None:
                result["tipping_point_sensitivity"] = estimates["tipping_point_sensitivity"]
            result["curve_series"] = _read_curve_series(bdir / "curves")
            result["audit_report_markdown"] = (bdir / "audit_report.md").read_text(encoding="utf-8")
        return result

    def artifacts(self, run_id, *, _status_override: dict | None = None):
        path = self._path(run_id)
        if is_synthetic_instance_only():
            verified_st = verify_synthetic_run_dir(path)
            status = _status_override if isinstance(_status_override, dict) else verified_st
        else:
            status = _status_override if isinstance(_status_override, dict) else self._status(path)
        if status.get("kind") == "transportability_iosw":
            from emulatrx_tte.transportability import assert_transportability_enabled
            assert_transportability_enabled()
        if status["state"] not in ("completed", "blocked"):
            return []
        kind = status.get("kind", "synthetic_tte")
        dossier_on = is_executive_dossier_enabled()
        tipping_on = is_tipping_contour_enabled()
        subgroup_on = (is_subgroup_hte_enabled() and status.get("state") == "completed"
                       and status.get("gate_status") == "passed")
        from emulatrx_tte.misclassification_qba import is_outcome_misclassification_qba_enabled
        misclassification_on = is_outcome_misclassification_qba_enabled()
        if kind == "outcome_misclassification_qba":
            from emulatrx_tte.misclassification_qba import is_outcome_misclassification_qba_enabled
            if not is_outcome_misclassification_qba_enabled():
                raise ContractError("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "Outcome misclassification QBA is disabled")
            names = ["status.json", "run_manifest.json", "clinician_executive_dossier.html"]
            names += (["misclassification_diagnostics.json"] if status.get("gate_status") == "blocked"
                      else ["misclassification_qba.json", "misclassification_qba.svg"])
            return [name for name in names if self._is_contained_regular_artifact(path, name)]
        if kind == "exposure_misclassification_qba":
            from emulatrx_tte.exposure_misclassification_qba import is_exposure_misclassification_qba_enabled
            if not is_exposure_misclassification_qba_enabled():
                raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", "Exposure misclassification QBA is disabled")
            names = ["status.json", "run_manifest.json", "clinician_executive_dossier.html"]
            names += (["exposure_misclassification_diagnostics.json"] if status.get("gate_status") == "blocked"
                      else ["exposure_misclassification_qba.json", "exposure_misclassification_qba.svg"])
            return [name for name in names if self._is_contained_regular_artifact(path, name)]
        if kind == "transportability_iosw":
            from emulatrx_tte.transportability import assert_transportability_enabled
            assert_transportability_enabled()
            names = ["status.json", "run_manifest.json", "transportability_diagnostics.json", "transportability_report.html"]
            if status.get("gate_status") == "passed":
                names += ["transportability_estimates.json", "transportability_comparison.svg"]
            return [name for name in names if self._is_contained_regular_artifact(path, name)]
        if kind == "ltmle":
            from emulatrx_tte._common import is_ltmle_enabled
            if not is_ltmle_enabled():raise ContractError("LTMLE_DISABLED","LTMLE_DISABLED: module disabled")
            names=['status.json','run_manifest.json','ltmle_diagnostics.json','ltmle_report.html']
            if status.get('gate_status')=='passed':names+=['ltmle_estimates.json','ltmle_vs_gformula_cif.svg']
            visible=[]
            for name in names:
                try:
                    if self._is_contained_regular_artifact(path,name):visible.append(name)
                except ContractError:pass
            return visible
        if kind == "gformula":
            from emulatrx_tte._common import is_gformula_enabled
            if not is_gformula_enabled():raise ContractError("GFORMULA_DISABLED","GFORMULA_DISABLED: module disabled")
            names=['status.json','run_manifest.json','gformula_natural_course.json','gformula_report.html']
            if status.get('gate_status')=='passed':names+=['gformula_estimates.json','gformula_cif_curves.svg']
            visible=[]
            for name in names:
                try:
                    if self._is_contained_regular_artifact(path,name):visible.append(name)
                except ContractError:pass
            return visible
        if kind == "grace_period_ccw":
            names = [
                "status.json",
                "normalized_protocol.json",
                "frozen_design.json",
                "time_zero.svg",
                "protocol_document.md",
                "protocol_document.html",
                *(["clinician_executive_dossier.html"] if dossier_on else []),
                *([TIPPING_CONTOUR_JSON_FILENAME, TIPPING_CONTOUR_SVG_FILENAME] if tipping_on else []),
                "report.html",
                "ccw_estimates.json",
                "ccw_preview_report.html",
                "audit_report.md",
                "cif_curves.csv",
                "run_manifest.json",
                "ccw_diagnostics.json",
                "ccw_attrition.json",
                "ccw_subject_trajectories.json",
                "curves/ccw_cif_curves.csv",
                "curves/naive_cif_curves.csv",
            ]
            names.append("benchmark_result.json")
            return [name for name in names if self._is_contained_regular_artifact(path, name)]
        if kind == "sequential_trials":
            from emulatrx_tte._common import is_sequential_trials_enabled
            if not is_sequential_trials_enabled():
                raise ContractError("SEQUENTIAL_TRIALS_DISABLED", "Sequential trials are disabled")
            names = ["status.json", "run_manifest.json", "sequential_diagnostics.json", "sequential_report.html"]
            if status.get("gate_status") == "passed":
                names += ["sequential_estimates.json", "sequential_cif_comparison.svg"]
            return [name for name in names if self._is_contained_regular_artifact(path, name)]
        if kind == "synthetic_tte":
            names = [
                "protocol.json",
                "normalized_protocol.json",
                "frozen_design.json",
                "time_zero.svg",
                "protocol_document.md",
                "protocol_document.html",
                *(["clinician_executive_dossier.html"] if dossier_on else []),
                *([TIPPING_CONTOUR_JSON_FILENAME, TIPPING_CONTOUR_SVG_FILENAME] if tipping_on else []),
                *(["subgroup_hte.json", "subgroup_hte.svg"] if subgroup_on else []),
                *(["misclassification_qba.json", "misclassification_qba.svg"] if misclassification_on and status.get("gate_status") == "passed" else []),
                "report.html",
                "audit_report.md",
                "estimates.json",
                "cif_curves.csv",
                "run_manifest.json",
                "preview_manifest.json",
                "protocol_check/normalized_protocol.json",
                "protocol_check/protocol_check_report.md",
                "protocol_check/run_manifest.json",
                "cohort/cohort.csv",
                "cohort/dgp_truth.json",
                "cohort/PURPOSE.txt",
                "cohort/run_manifest.json",
                "screen/eligible_cohort.csv",
                "screen/eligibility_attrition.csv",
                "diagnostics/attrition_table.csv",
                "diagnostics/balance_diagnostics.csv",
                "diagnostics/diagnostics_summary.json",
                "diagnostics/weighted_cohort.csv",
                "diagnostics/run_manifest.json",
                "estimates/estimates.json",
                "estimates/audit_report.md",
                "estimates/run_manifest.json",
            ]
            est_dir = path / "estimates"
            curve_dir = est_dir / "curves"
            if est_dir.is_dir() and not os.path.islink(est_dir) and curve_dir.is_dir() and not os.path.islink(curve_dir):
                self._assert_run_artifact_contained(path, curve_dir)
                names.extend(
                    f"estimates/curves/{p.name}"
                    for p in sorted(curve_dir.glob("*.csv"))
                    if p.is_file() and not p.is_symlink()
                )
            names.append("benchmark_result.json")
            return [name for name in names if self._is_contained_regular_artifact(path, name)]

        # Dual-mode bundle artifacts (note: for user_cohort, expose aggregated reports/curves/manifests, omit raw individual rows if desired; standardized/weighted cohorts stay inside isolated session/run and are wiped on session delete)
        candidates = [
            "benchmark_result.json",
            *(["clinician_executive_dossier.html"] if dossier_on else []),
            *([TIPPING_CONTOUR_JSON_FILENAME, TIPPING_CONTOUR_SVG_FILENAME] if tipping_on else []),
            "dualmode_report.html",
            "report.html",
            "protocol_document.md",
            "protocol_document.html",
            "audit_report.md",
            "estimates.json",
            "cif_curves.csv",
            "run_manifest.json",
            "preview_manifest.json",
            "target_rct.json",
            "bundle/normalized_protocol.json",
            "bundle/protocol_check_report.md",
            "bundle/protocol_document.md",
            "bundle/protocol_document.html",
            *(["bundle/clinician_executive_dossier.html"] if dossier_on else []),
            *(
                [
                    f"bundle/{TIPPING_CONTOUR_JSON_FILENAME}",
                    f"bundle/{TIPPING_CONTOUR_SVG_FILENAME}",
                ]
                if tipping_on
                else []
            ),
            "bundle/ingest_manifest.json",
            "bundle/ingest_attrition.csv",
            "bundle/dgp_truth.json",
            "bundle/attrition_table.csv",
            "bundle/balance_diagnostics.csv",
            "bundle/diagnostics_summary.json",
            "bundle/estimates.json",
            "bundle/audit_report.md",
            "bundle/run_manifest.json",
        ]
        if kind == "simulated_cohort_tte":
            candidates.extend(["bundle/cohort.csv", "bundle/weighted_cohort.csv"])
        bdir = path / "bundle"
        curve_dir = bdir / "curves"
        if bdir.is_dir() and not os.path.islink(bdir) and curve_dir.is_dir() and not os.path.islink(curve_dir):
            self._assert_run_artifact_contained(path, curve_dir)
            candidates.extend(
                f"bundle/curves/{p.name}"
                for p in sorted(curve_dir.glob("*.csv"))
                if p.is_file() and not p.is_symlink()
            )
        return [name for name in candidates if self._is_contained_regular_artifact(path, name)]

    def record_benchmark_artifact(self, run_id: str, benchmark_result: dict) -> None:
        """Keep the aggregate benchmark response with its namespace-bound run."""
        ns = self._namespace()
        with self._tenant_lock(ns, shared=False):
            path = self._path(run_id)
            if is_synthetic_instance_only():
                verify_synthetic_run_dir(path)
            state = self._status(path).get("state")
            if state in ("queued", "running"):
                raise ContractError("HANDBACK_RUN_NOT_READY", "[HANDBACK_RUN_NOT_READY] run has no completed benchmark artifacts")
            if state not in ("completed", "blocked"):
                raise ContractError("HANDBACK_RUN_FAILED", "[HANDBACK_RUN_FAILED] failed or interrupted run has no benchmark handback")
            if not isinstance(benchmark_result, dict) or benchmark_result.get("ipd_used") is not False:
                raise ContractError("INVALID_BENCHMARK_RESULT", "[INVALID_BENCHMARK_RESULT] only aggregate, IPD-free benchmark results may be saved")
            target = self._assert_contained(path / "benchmark_result.json")
            from .wizard_benchmark import _preserve_prior_red_nco_alert, _sanitize_report_nco_small_cells

            if target.is_file():
                with target.open("r", encoding="utf-8") as stream:
                    existing = json.load(stream)
                if isinstance(existing, dict):
                    has_nco_fields = bool(
                        benchmark_result.get("negative_control") is not None
                        or benchmark_result.get("negative_control_time_receipt") is not None
                    )
                    _preserve_prior_red_nco_alert(
                        benchmark_result,
                        existing,
                        nco_requested=has_nco_fields,
                    )
            _sanitize_report_nco_small_cells(benchmark_result)
            _atomic_write_private_json(target, benchmark_result)
            attach_executive_dossier_to_bundle_dir(path, benchmark_result=benchmark_result)

    @staticmethod
    def _report_has_suppressed_nco(report: dict) -> bool:
        for key in ("negative_control", "negative_control_full_period"):
            sec = report.get(key)
            if isinstance(sec, dict) and (sec.get("risk_metrics_suppressed") or sec.get("small_cell_suppressed")):
                return True
        for win in report.get("negative_control_windows") or ():
            if not isinstance(win, dict):
                continue
            for subkey in ("diagnostic", "risk_set"):
                sec = win.get(subkey)
                if isinstance(sec, dict) and (sec.get("risk_metrics_suppressed") or sec.get("small_cell_suppressed")):
                    return True
        for alert in report.get("negative_control_window_alerts") or ():
            if isinstance(alert, dict) and alert.get("risk_metrics_suppressed"):
                return True
        return False

    def _inspect_legacy_benchmark_state(
        self,
        run_dir: Path,
        *,
        verify_dossier: bool = True,
    ) -> tuple[bool, bool, dict | None, bytes | None]:
        """Inspect whether persisted benchmark_result.json or cached dossier HTML need small-cell sanitization.

        Fail-closed invariant:
        - If ``benchmark_result.json`` exists but cannot be decoded, parsed as a JSON object,
          or sanitized, raises ``ContractError("ARTIFACT_SANITIZATION_FAILED", ...)``.
        - If ``verify_dossier`` is True and cached dossier HTML requires sanitization/verification
          but re-rendering raises any exception or produces no HTML, raises
          ``ContractError("ARTIFACT_SANITIZATION_FAILED", ...)``.
        """
        bench_path = run_dir / "benchmark_result.json"
        if not os.path.lexists(bench_path) or os.path.islink(bench_path) or not bench_path.is_file():
            return False, False, None, None
        bench_resolved = self._assert_run_artifact_contained(run_dir, bench_path)
        try:
            raw_text = bench_resolved.read_bytes().decode("utf-8")
            raw_bench = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, ValueError):
            raise ContractError(
                "ARTIFACT_SANITIZATION_FAILED",
                "ARTIFACT_SANITIZATION_FAILED: persisted benchmark_result.json could not be parsed or sanitized; refusing raw export.",
            ) from None
        if not isinstance(raw_bench, dict):
            raise ContractError(
                "ARTIFACT_SANITIZATION_FAILED",
                "ARTIFACT_SANITIZATION_FAILED: persisted benchmark_result.json could not be parsed or sanitized; refusing raw export.",
            )
        from .nco_time import sanitize_nco_report_small_cells

        try:
            sanitized = sanitize_nco_report_small_cells(raw_bench)
        except Exception:
            raise ContractError(
                "ARTIFACT_SANITIZATION_FAILED",
                "ARTIFACT_SANITIZATION_FAILED: persisted benchmark_result.json could not be parsed or sanitized; refusing raw export.",
            ) from None
        if not isinstance(sanitized, dict):
            raise ContractError(
                "ARTIFACT_SANITIZATION_FAILED",
                "ARTIFACT_SANITIZATION_FAILED: persisted benchmark_result.json could not be parsed or sanitized; refusing raw export.",
            )
        bench_needs_migration = sanitized != raw_bench
        dossier_needs_migration = False
        rendered_html_bytes: bytes | None = None
        if (
            verify_dossier
            and (bench_needs_migration or self._report_has_suppressed_nco(sanitized))
            and is_executive_dossier_enabled()
        ):
            dossier_candidates = [
                run_dir / EXECUTIVE_DOSSIER_FILENAME,
                run_dir / "clinical_summary_report.html",
            ]
            existing_dossiers = [
                p for p in dossier_candidates
                if os.path.lexists(p) and not os.path.islink(p) and p.is_file()
            ]
            if existing_dossiers:
                try:
                    rendered = render_executive_dossier_from_run_dir(
                        run_dir,
                        benchmark_result=sanitized,
                        require_protocol=False,
                    )
                except Exception:
                    raise ContractError(
                        "ARTIFACT_SANITIZATION_FAILED",
                        "ARTIFACT_SANITIZATION_FAILED: cached clinician executive dossier could not be re-rendered with sanitized NCO metrics; refusing raw export.",
                    ) from None
                if not isinstance(rendered, dict) or not isinstance(rendered.get("html"), str):
                    raise ContractError(
                        "ARTIFACT_SANITIZATION_FAILED",
                        "ARTIFACT_SANITIZATION_FAILED: cached clinician executive dossier could not be re-rendered with sanitized NCO metrics; refusing raw export.",
                    )
                rendered_html_bytes = rendered["html"].encode("utf-8")
                for dp in existing_dossiers:
                    self._assert_run_artifact_contained(run_dir, dp)
                    try:
                        if dp.read_bytes() != rendered_html_bytes:
                            dossier_needs_migration = True
                            break
                    except OSError:
                        dossier_needs_migration = True
                        break
        return bench_needs_migration, dossier_needs_migration, sanitized, rendered_html_bytes

    def _ensure_legacy_benchmark_artifacts_sanitized(
        self,
        run_id: str,
        *,
        target_name: str | None = None,
    ) -> None:
        """Lazily and atomically migrate legacy unsanitized benchmark_result.json and cached dossier HTML."""
        ns = self._namespace()
        base_target = Path(target_name).name if target_name else None
        is_benchmark_target = base_target == "benchmark_result.json"
        is_dossier_target = base_target in EXECUTIVE_DOSSIER_ALIASES if base_target else False
        fail_closed_target = base_target is None or is_benchmark_target or is_dossier_target
        verify_dossier = base_target is None or is_dossier_target
        try:
            with self._tenant_lock(ns, shared=True):
                run_dir = self._path(run_id)
                if is_synthetic_instance_only():
                    verify_synthetic_run_dir(run_dir)
                status = self._status(run_dir)
                if status.get("state") not in ("completed", "blocked"):
                    return
                bench_dirty, dossier_dirty, _, _ = self._inspect_legacy_benchmark_state(
                    run_dir,
                    verify_dossier=verify_dossier,
                )
        except ContractError as exc:
            if exc.code == "ARTIFACT_SANITIZATION_FAILED" and fail_closed_target:
                raise
            return
        except (OSError, ValueError):
            return
        if not (bench_dirty or dossier_dirty):
            return

        with self._tenant_lock(ns, shared=False):
            try:
                run_dir = self._path(run_id)
                if is_synthetic_instance_only():
                    verify_synthetic_run_dir(run_dir)
                status = self._status(run_dir)
                if status.get("state") not in ("completed", "blocked"):
                    return
                bench_dirty, dossier_dirty, sanitized, _ = self._inspect_legacy_benchmark_state(
                    run_dir,
                    verify_dossier=verify_dossier,
                )
            except ContractError as exc:
                if exc.code == "ARTIFACT_SANITIZATION_FAILED" and fail_closed_target:
                    raise
                return
            except (OSError, ValueError):
                return
            if not (bench_dirty or dossier_dirty) or sanitized is None:
                return
            if bench_dirty:
                try:
                    target = self._assert_contained(run_dir / "benchmark_result.json")
                    _atomic_write_private_json(target, sanitized)
                except OSError:
                    # Read-only mount: parsing & sanitization succeeded; fail-closed in-memory
                    # fallback in _read_sanitized_artifact_bytes still returns sanitized bytes.
                    return
            if is_executive_dossier_enabled():
                main_dossier = run_dir / EXECUTIVE_DOSSIER_FILENAME
                alias_dossier = run_dir / "clinical_summary_report.html"
                has_main = os.path.lexists(main_dossier) and not os.path.islink(main_dossier) and main_dossier.is_file()
                has_alias = os.path.lexists(alias_dossier) and not os.path.islink(alias_dossier) and alias_dossier.is_file()
                if has_main or has_alias:
                    try:
                        pre_rendered = render_executive_dossier_from_run_dir(
                            run_dir,
                            benchmark_result=sanitized,
                            require_protocol=False,
                        )
                    except Exception:
                        if verify_dossier:
                            raise ContractError(
                                "ARTIFACT_SANITIZATION_FAILED",
                                "ARTIFACT_SANITIZATION_FAILED: cached clinician executive dossier could not be re-rendered with sanitized NCO metrics; refusing raw export.",
                            ) from None
                        return
                    if not isinstance(pre_rendered, dict) or not isinstance(pre_rendered.get("html"), str):
                        if verify_dossier:
                            raise ContractError(
                                "ARTIFACT_SANITIZATION_FAILED",
                                "ARTIFACT_SANITIZATION_FAILED: cached clinician executive dossier could not be re-rendered with sanitized NCO metrics; refusing raw export.",
                            )
                        return
                    try:
                        rendered = attach_executive_dossier_to_bundle_dir(run_dir, benchmark_result=sanitized)
                        if isinstance(rendered, dict) and isinstance(rendered.get("html"), str):
                            html_bytes = rendered["html"].encode("utf-8")
                            if has_alias:
                                alias_resolved = self._assert_contained(alias_dossier)
                                tmp = alias_resolved.parent / f".{alias_resolved.name}.{uuid.uuid4().hex}.tmp"
                                try:
                                    tmp.write_bytes(html_bytes)
                                    os.replace(tmp, alias_resolved)
                                finally:
                                    if tmp.exists():
                                        try:
                                            tmp.unlink()
                                        except OSError:
                                            pass
                    except OSError:
                        # Read-only mount on disk write only (rendering succeeded above).
                        return

    def _read_sanitized_artifact_bytes(self, run_id: str, resolved: Path, name: str) -> bytes:
        """Read artifact bytes with strict fail-closed sanitization (never returns unsanitized raw bytes)."""
        raw_bytes = resolved.read_bytes()
        base_name = Path(name).name
        if base_name == "benchmark_result.json":
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise ContractError(
                    "ARTIFACT_SANITIZATION_FAILED",
                    "ARTIFACT_SANITIZATION_FAILED: persisted benchmark_result.json could not be parsed or sanitized; refusing raw export.",
                ) from None
            if not isinstance(parsed, dict):
                raise ContractError(
                    "ARTIFACT_SANITIZATION_FAILED",
                    "ARTIFACT_SANITIZATION_FAILED: persisted benchmark_result.json could not be parsed or sanitized; refusing raw export.",
                )
            from .nco_time import sanitize_nco_report_small_cells

            try:
                sanitized = sanitize_nco_report_small_cells(parsed)
            except Exception:
                raise ContractError(
                    "ARTIFACT_SANITIZATION_FAILED",
                    "ARTIFACT_SANITIZATION_FAILED: persisted benchmark_result.json could not be parsed or sanitized; refusing raw export.",
                ) from None
            if not isinstance(sanitized, dict):
                raise ContractError(
                    "ARTIFACT_SANITIZATION_FAILED",
                    "ARTIFACT_SANITIZATION_FAILED: persisted benchmark_result.json could not be parsed or sanitized; refusing raw export.",
                )
            if sanitized != parsed:
                return _bytes(sanitized)
            return raw_bytes
        if base_name in EXECUTIVE_DOSSIER_ALIASES and is_executive_dossier_enabled():
            run_dir = self._path(run_id)
            bench_dirty, dossier_dirty, _, rendered_html_bytes = self._inspect_legacy_benchmark_state(
                run_dir,
                verify_dossier=True,
            )
            if bench_dirty or dossier_dirty:
                if rendered_html_bytes is None:
                    raise ContractError(
                        "ARTIFACT_SANITIZATION_FAILED",
                        "ARTIFACT_SANITIZATION_FAILED: cached clinician executive dossier could not be re-rendered with sanitized NCO metrics; refusing raw export.",
                    )
                return rendered_html_bytes
        return raw_bytes

    def artifact_manifest(self, run_id: str) -> dict:
        ns = self._namespace()
        self._ensure_legacy_benchmark_artifacts_sanitized(run_id)
        with self._tenant_lock(ns, shared=True):
            path = self._path(run_id)
            status = self._status(path)
            if status.get("kind") == "transportability_iosw":
                from emulatrx_tte.transportability import assert_transportability_enabled
                assert_transportability_enabled()
            state = status.get("state")
            if state in ("queued", "running"):
                raise ContractError("HANDBACK_RUN_NOT_READY", "[HANDBACK_RUN_NOT_READY] run is not ready for handback")
            if state not in ("completed", "blocked"):
                raise ContractError("HANDBACK_RUN_FAILED", "[HANDBACK_RUN_FAILED] failed or interrupted run has no handback")
            entries = []
            for name in sorted(self.artifacts(run_id)):
                artifact = self.artifact_path(run_id, name)
                if Path(name).name == "benchmark_result.json" or Path(name).name in EXECUTIVE_DOSSIER_ALIASES:
                    raw = self._read_sanitized_artifact_bytes(run_id, artifact, name)
                    size = len(raw)
                    digest_item = hashlib.sha256(raw).hexdigest()
                else:
                    size = artifact.stat().st_size
                    digest_item = _sha256(artifact)
                entries.append({
                    "name": name,
                    "size_bytes": size,
                    "sha256": digest_item,
                    "media_type": mimetypes.guess_type(name)[0] or "application/octet-stream",
                    "chunk_limit_bytes": MCP_CHUNK_BYTES,
                    "required_chunks": max(1, (size + MCP_CHUNK_BYTES - 1) // MCP_CHUNK_BYTES),
                })
            identity = {
                "run_id": run_id,
                "user_namespace": ns,
                "state": state,
                "gate_status": status.get("gate_status"),
                "artifacts": [{key: item[key] for key in ("name", "size_bytes", "sha256")} for item in entries],
                **({"frozen_protocol_sha256": status["frozen_protocol_sha256"],
                    "design_version": status["design_version"],
                    "post_hoc_amendment": status["post_hoc_amendment"]}
                   if status.get("frozen_protocol_sha256") else {}),
            }
            digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            return {
                **{key: identity[key] for key in ("run_id", "user_namespace", "state", "gate_status")},
                "artifacts": entries,
                "artifact_count": len(entries),
                "total_bytes": sum(item["size_bytes"] for item in entries),
                "manifest_sha256": digest,
                **({"frozen_protocol_sha256": status["frozen_protocol_sha256"],
                    "design_version": status["design_version"],
                    "post_hoc_amendment": status["post_hoc_amendment"]}
                   if status.get("frozen_protocol_sha256") else {}),
                "evidence_note": "Bytes and SHA-256 are verifiable evidence; ACK is the Agent's declaration of saved artifacts.",
            }

    def _compute_estimated_reclaim_utc(self, status: dict, *, handback_state: str, ack: dict | None) -> str | None:
        fin_dt = parse_strict_utc_iso(status.get("finished_utc")) or parse_strict_utc_iso(status.get("interrupted_utc"))
        if fin_dt is None:
            return None
        q_dt = parse_strict_utc_iso(status.get("queued_utc")) or parse_strict_utc_iso(status.get("started_utc"))
        if q_dt is not None and fin_dt < q_dt:
            return None
        eff_ttl, _eff_pa, _eff_hc = resolve_retention_window_parameters(
            default_retention_seconds=DEFAULT_RUNTIME_RETENTION_SECONDS,
            env=dict(os.environ),
        )
        ttl_dt = fin_dt + timedelta(seconds=eff_ttl)
        return _format_utc_z(ttl_dt)

    def get_handback_status(self, run_id: str) -> dict:
        ns = self._namespace()
        self._ensure_legacy_benchmark_artifacts_sanitized(run_id)
        with self._tenant_lock(ns, shared=True):
            path = self._path(run_id)
            status = self._status(path)
            if status.get("kind") == "transportability_iosw":
                from emulatrx_tte.transportability import assert_transportability_enabled
                assert_transportability_enabled()
            state = status.get("state")
            if state in ("queued", "running", "adopting"):
                return {
                    "handback_state": "not_ready",
                    "manifest_sha256": None,
                    "artifact_count": 0,
                    "total_artifact_bytes": 0,
                    "handback_ack": None,
                    "estimated_reclaim_utc": None,
                }
            if state not in ("completed", "blocked"):
                return {
                    "handback_state": "not_applicable",
                    "manifest_sha256": None,
                    "artifact_count": 0,
                    "total_artifact_bytes": 0,
                    "handback_ack": None,
                    "estimated_reclaim_utc": self._compute_estimated_reclaim_utc(
                        status,
                        handback_state="not_applicable",
                        ack=None,
                    ),
                }
            manifest = self.artifact_manifest(run_id)
            ack_path = path / "handback_ack.json"
            ack = None
            if ack_path.is_file() and not ack_path.is_symlink():
                try:
                    loaded = json.loads(ack_path.read_text(encoding="utf-8"))
                    receipt_hash = loaded.get("ack_receipt_sha256") if isinstance(loaded, dict) else None
                    receipt_body = {key: value for key, value in loaded.items() if key != "ack_receipt_sha256"} if isinstance(loaded, dict) else {}
                    expected_hash = hashlib.sha256(json.dumps(receipt_body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                    if isinstance(loaded, dict) and loaded.get("run_id") == run_id and loaded.get("user_namespace") == ns and loaded.get("client_saved_confirmed") is True and receipt_hash == expected_hash:
                        ack = loaded
                except (OSError, ValueError):
                    pass
            current = ack is not None and ack.get("manifest_sha256") == manifest["manifest_sha256"]
            hb_state = "acked" if current else "pending_ack"
            result = {
                "handback_state": hb_state,
                "manifest_sha256": manifest["manifest_sha256"],
                "artifact_count": manifest["artifact_count"],
                "total_artifact_bytes": manifest["total_bytes"],
                "handback_ack": ack if current else None,
                "estimated_reclaim_utc": self._compute_estimated_reclaim_utc(
                    status,
                    handback_state=hb_state,
                    ack=ack if current else None,
                ),
            }
            if ack and not current:
                result["previous_acked_manifest_sha256"] = ack["manifest_sha256"]
            return result

    def acknowledge_handback(self, run_id: str, *, manifest_sha256: str, client_saved_confirmed: bool, verified_artifacts=None, client_note: str = "") -> dict:
        ns = self._namespace()
        with self._tenant_lock(ns, shared=False):
            path = self._path(run_id)  # existence and namespace are checked before any ACK state
            status = self._status(path)
            if status.get("kind") == "transportability_iosw":
                from emulatrx_tte.transportability import assert_transportability_enabled
                assert_transportability_enabled()
            if not isinstance(manifest_sha256, str) or not manifest_sha256:
                raise ContractError("INVALID_MANIFEST_SHA256", "[INVALID_MANIFEST_SHA256] manifest_sha256 must be a non-empty string")
            if not isinstance(client_note, str) or len(client_note) > 1000:
                raise ContractError("INVALID_CLIENT_NOTE", "[INVALID_CLIENT_NOTE] client_note must be a string of at most 1000 characters")
            if is_synthetic_instance_only() and client_note:
                raise ContractError("SYNTHETIC_INSTANCE_ONLY", "[SYNTHETIC_INSTANCE_ONLY] free-text handback notes are disabled on the synthetic-only instance")
            if client_saved_confirmed is not True:
                raise ContractError("HANDBACK_CLIENT_SAVE_NOT_CONFIRMED", "[HANDBACK_CLIENT_SAVE_NOT_CONFIRMED] Agent must confirm durable local save")
            manifest = self.artifact_manifest(run_id)
            if manifest_sha256 != manifest["manifest_sha256"]:
                raise ContractError("HANDBACK_MANIFEST_MISMATCH", "[HANDBACK_MANIFEST_MISMATCH] manifest changed; verify and acknowledge the current version")
            expected = [{key: item[key] for key in ("name", "size_bytes", "sha256")} for item in manifest["artifacts"]]
            if verified_artifacts is not None:
                if not isinstance(verified_artifacts, list) or len(verified_artifacts) != len(expected) or any(not isinstance(item, dict) or set(item) != {"name", "size_bytes", "sha256"} for item in verified_artifacts):
                    raise ContractError("HANDBACK_ARTIFACT_VERIFICATION_FAILED", "[HANDBACK_ARTIFACT_VERIFICATION_FAILED] verified artifacts differ from manifest")
                supplied = sorted(verified_artifacts, key=lambda item: str(item["name"]))
                if any(type(item["size_bytes"]) is not int for item in supplied) or supplied != expected:
                    raise ContractError("HANDBACK_ARTIFACT_VERIFICATION_FAILED", "[HANDBACK_ARTIFACT_VERIFICATION_FAILED] verified artifacts differ from manifest")
            ack_path = path / "handback_ack.json"
            current = self.get_handback_status(run_id)
            if current["handback_state"] == "acked":
                return {
                    **current["handback_ack"],
                    "handback_state": "acked",
                    "idempotent_replay": True,
                    "estimated_reclaim_utc": current["estimated_reclaim_utc"],
                }
            receipt = {
                "run_id": run_id,
                "user_namespace": ns,
                "manifest_sha256": manifest_sha256,
                "client_saved_confirmed": True,
                "verified_artifact_count": len(expected) if verified_artifacts is not None else None,
                "client_note": client_note,
                "acked_utc": self._now_utc_iso(),
            }
            receipt["ack_receipt_sha256"] = hashlib.sha256(json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            _atomic_write_private_json(self._assert_contained(ack_path), receipt)
            updated_status = self.get_handback_status(run_id)
            return {
                **receipt,
                "handback_state": "acked",
                "idempotent_replay": False,
                "estimated_reclaim_utc": updated_status["estimated_reclaim_utc"],
            }

    def artifact_path(self, run_id, name):
        from emulatrx_tte.transportability import assert_transportability_enabled, is_transportability_artifact_name
        if is_transportability_artifact_name(name):
            assert_transportability_enabled()
        run_dir = self._path(run_id)
        run_status = self._status(run_dir)
        if is_synthetic_instance_only():
            verify_synthetic_run_dir(run_dir)
        err_code = "SYNTHETIC_INSTANCE_ONLY" if is_synthetic_instance_only() else "PATH_TRAVERSAL_BLOCKED"
        if not isinstance(name, str) or not name or name.startswith("/"):
            raise ContractError(err_code, "invalid artifact path")
        parts = Path(name).parts
        if not parts or any(p in ("", ".", "..") for p in parts):
            raise ContractError(err_code, "invalid artifact path")
        if name in EXECUTIVE_DOSSIER_ALIASES:
            assert_executive_dossier_enabled()
            name = EXECUTIVE_DOSSIER_FILENAME
            if (run_dir / "misclassification_qba.json").is_file():
                from emulatrx_tte.misclassification_qba import is_outcome_misclassification_qba_enabled
                if not is_outcome_misclassification_qba_enabled():
                    raise ContractError("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "Outcome misclassification QBA is disabled")
            if run_status.get("kind") == "exposure_misclassification_qba":
                from emulatrx_tte.exposure_misclassification_qba import is_exposure_misclassification_qba_enabled
                if not is_exposure_misclassification_qba_enabled():
                    raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", "Exposure misclassification QBA is disabled")
            if run_status.get("kind") == "transportability_iosw":
                from emulatrx_tte.transportability import assert_transportability_enabled
                assert_transportability_enabled()
        if name in TIPPING_CONTOUR_ARTIFACTS:
            assert_tipping_contour_enabled()
        if name in ("subgroup_hte.json", "subgroup_hte.svg"):
            assert_subgroup_hte_enabled()
        if name in ("misclassification_qba.json", "misclassification_qba.svg", "misclassification_diagnostics.json"):
            from emulatrx_tte.misclassification_qba import is_outcome_misclassification_qba_enabled
            if not is_outcome_misclassification_qba_enabled():
                raise ContractError("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "Outcome misclassification QBA is disabled")
        if name in ("exposure_misclassification_qba.json", "exposure_misclassification_qba.svg", "exposure_misclassification_diagnostics.json"):
            from emulatrx_tte.exposure_misclassification_qba import is_exposure_misclassification_qba_enabled
            if not is_exposure_misclassification_qba_enabled():
                raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", "Exposure misclassification QBA is disabled")
        if name in ("transportability_diagnostics.json", "transportability_estimates.json", "transportability_comparison.svg", "transportability_report.html") or run_status.get("kind") == "transportability_iosw":
            from emulatrx_tte.transportability import assert_transportability_enabled
            assert_transportability_enabled()
        candidate = run_dir / name
        resolved = self._assert_run_artifact_contained(run_dir, candidate)
        if name not in self.artifacts(run_id):
            raise ContractError("ARTIFACT_NOT_FOUND", "ARTIFACT_NOT_FOUND: artifact is unavailable for this run")
        if os.path.islink(candidate) or not resolved.is_file():
            raise ContractError("ARTIFACT_NOT_FOUND", "ARTIFACT_NOT_FOUND: artifact is unavailable")
        return resolved

    def read_artifact_snapshot(self, run_id: str, name: str, *, artifact_name: str, mode: str = "text", offset: int = 0, limit: int = MCP_CHUNK_BYTES) -> dict:
        """Read and encode one allowed artifact version under the per-tenant dual lock."""
        from emulatrx_tte.transportability import assert_transportability_enabled, is_transportability_artifact_name
        if is_transportability_artifact_name(name) or is_transportability_artifact_name(artifact_name):
            assert_transportability_enabled()
        ns = self._namespace()
        self._ensure_legacy_benchmark_artifacts_sanitized(run_id, target_name=name)
        with self._tenant_lock(ns, shared=True):
            if mode not in ("text", "json", "base64_chunk"):
                raise ContractError("INVALID_EXPORT_MODE", "[INVALID_EXPORT_MODE] mode must be text, json, or base64_chunk")
            if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MCP_CHUNK_BYTES:
                raise ContractError("INVALID_RANGE", "offset/limit outside allowed range")
            raw = self._read_sanitized_artifact_bytes(run_id, self.artifact_path(run_id, name), name)
            size = len(raw)
            digest = hashlib.sha256(raw).hexdigest()
            common = {"artifact_name": artifact_name, "sha256": digest, "size_bytes": size}
            if mode == "base64_chunk":
                if offset > size:
                    raise ContractError("INVALID_RANGE", "offset exceeds artifact size")
                chunk = raw[offset:offset + limit]
                next_offset = offset + len(chunk)
                return {**common, "name": name, "offset": offset, "total_bytes": size, "next_offset": next_offset, "eof": next_offset >= size, "encoding": "base64", "data": base64.b64encode(chunk).decode("ascii")}
            if mode == "json":
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise ContractError("ARTIFACT_NOT_JSON", "[ARTIFACT_NOT_JSON] Artifact is not valid UTF-8 JSON; use mode='base64_chunk'.") from exc
                return {**common, "mode": "json", "truncated": False, "json": parsed}
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ContractError("ARTIFACT_NOT_TEXT", "[ARTIFACT_NOT_TEXT] Artifact is not valid UTF-8 text; use mode='base64_chunk'.") from exc
            returned = decoded[:200000]
            response = {**common, "mode": "text", "total_chars": len(decoded), "returned_chars": len(returned), "returned_bytes": len(returned.encode("utf-8")), "truncated": len(decoded) > 200000, "text": returned}
            if response["truncated"]:
                response.update(truncation_warning="Text is truncated at 200000 characters; use base64_chunk to verify the complete artifact.", recommended_mode="base64_chunk")
            return response

    def read_artifact(self, run_id, name, offset=0, limit=MCP_CHUNK_BYTES):
        from emulatrx_tte.transportability import assert_transportability_enabled, is_transportability_artifact_name
        if is_transportability_artifact_name(name):
            assert_transportability_enabled()
        ns = self._namespace()
        self._ensure_legacy_benchmark_artifacts_sanitized(run_id, target_name=name)
        with self._tenant_lock(ns, shared=True):
            if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MCP_CHUNK_BYTES:
                raise ContractError("INVALID_RANGE", "offset/limit outside allowed range")
            path = self.artifact_path(run_id, name)
            self._assert_contained(path)
            raw = self._read_sanitized_artifact_bytes(run_id, path, name)
            size = len(raw)
            if offset > size:
                raise ContractError("INVALID_RANGE", "offset exceeds artifact size")
            chunk = raw[offset:offset + limit]
            return {
                "name": name,
                "offset": offset,
                "total_bytes": size,
                "next_offset": offset + len(chunk),
                "encoding": "base64",
                "data": base64.b64encode(chunk).decode("ascii"),
            }

    def read_artifact_bytes(self, run_id: str, name: str) -> tuple[bytes, str, str]:
        """Atomically read full artifact bytes under the per-tenant dual lock for safe Web downloads."""
        from emulatrx_tte.transportability import assert_transportability_enabled, is_transportability_artifact_name
        if is_transportability_artifact_name(name):
            assert_transportability_enabled()
        ns = self._namespace()
        self._ensure_legacy_benchmark_artifacts_sanitized(run_id, target_name=name)
        with self._tenant_lock(ns, shared=True):
            from emulatrx_tte._common import is_sequential_trials_enabled
            run_status = self._status(self._path(run_id))
            if run_status.get("kind") == "sequential_trials" and not is_sequential_trials_enabled():
                raise ContractError("SEQUENTIAL_TRIALS_DISABLED", "Sequential trials are disabled")
            resolved = self.artifact_path(run_id, name)
            self._assert_contained(resolved)
            raw_bytes = self._read_sanitized_artifact_bytes(run_id, resolved, name)
            media_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
            return raw_bytes, resolved.name, media_type

    def read_executive_dossier_html(self, run_id: str) -> str:
        """Atomically read or render ``clinician_executive_dossier.html`` under the per-tenant dual lock."""
        ns = self._namespace()
        self._ensure_legacy_benchmark_artifacts_sanitized(run_id, target_name=EXECUTIVE_DOSSIER_FILENAME)
        with self._tenant_lock(ns, shared=True):
            status = self._status(self._path(run_id))
            if status.get("kind") == "sequential_trials":
                from emulatrx_tte._common import is_sequential_trials_enabled
                if not is_sequential_trials_enabled():
                    raise ContractError("SEQUENTIAL_TRIALS_DISABLED", "Sequential trials are disabled")
                return self.artifact_path(run_id, "sequential_report.html").read_text(encoding="utf-8")
            if status.get("kind") == "transportability_iosw":
                from emulatrx_tte.transportability import assert_transportability_enabled
                assert_transportability_enabled()
                return self.artifact_path(run_id, "transportability_report.html").read_text(encoding="utf-8")
            assert_executive_dossier_enabled()
            result = self.get(run_id)
            if result["state"] not in ("completed", "blocked"):
                raise ContractError(
                    "HANDBACK_RUN_NOT_READY",
                    "HANDBACK_RUN_NOT_READY: 运行尚未结束，暂不可导出临床总报告。",
                )
            try:
                path = self.artifact_path(run_id, EXECUTIVE_DOSSIER_FILENAME)
                return self._read_sanitized_artifact_bytes(run_id, path, EXECUTIVE_DOSSIER_FILENAME).decode("utf-8")
            except ContractError as inner_exc:
                if inner_exc.code != "ARTIFACT_NOT_FOUND":
                    raise
                rendered = render_executive_dossier_from_run_dir(self._path(run_id), require_protocol=True)
                assert rendered is not None
                return str(rendered["html"])

    def diagnose_preflight(self, payload: dict) -> dict:
        """Eligibility, weighting, ESS, and balance gates with no survival bootstrap.

        Arm and protocol mismatch confirmation uses the same ``verify_and_enrich_target_rct``
        call as ``start_user_cohort`` / ``start_simulated_cohort``.
        """
        if not isinstance(payload, dict):
            raise ContractError("INVALID_TYPE", "preflight payload must be an object")
        mode = str(payload.get("project_mode") or "")
        applied_landmark = 0
        applied_horizons: list = []
        target_rct = payload.get("target_rct") if isinstance(payload.get("target_rct"), dict) else None
        confirm_arm = bool(payload.get("confirm_arm_mismatch") is True)
        confirm_proto = bool(payload.get("confirm_protocol_mismatch") is True)
        cond_ovr = str(payload.get("condition") or "").strip()
        intr_ovr = str(payload.get("intervention") or "").strip()
        comp_ovr = str(payload.get("comparator") or "").strip()
        out_ovr = str(payload.get("outcome") or "").strip()
        fu_raw = payload.get("target_followup_days")
        fu_ovr = float(fu_raw) if isinstance(fu_raw, (int, float)) and not isinstance(fu_raw, bool) else None

        with tempfile.TemporaryDirectory(prefix="emulatrx-preflight-") as tmp:
            work = Path(tmp)
            if mode == SOURCE_MODE_USER_COHORT:
                session_id = str(payload.get("session_id") or "")
                with self._tenant_lock(self._namespace(), shared=True):
                    sess = self.get_session(session_id)
                    mapping = payload.get("mapping")
                    if mapping is None:
                        mapping = recommend_column_mapping(sess["profile"], target_rct=target_rct)
                    if not isinstance(mapping, dict):
                        raise ContractError("INVALID_MAPPING", "mapping must be an object")
                    mapping = dict(mapping)
                    apply_timeline_window(mapping, _timeline_overlay(payload))
                    if target_rct:
                        pctx = self.resolve_user_cohort_pico_context(
                            sess,
                            mapping,
                            condition_override=cond_ovr,
                            intervention_override=intr_ovr,
                            comparator_override=comp_ovr,
                            outcome_override=out_ovr,
                            target_followup_days_override=fu_ovr,
                        )
                        verify_and_enrich_target_rct(
                            target_rct,
                            intervention=pctx["intervention"],
                            comparator=pctx["comparator"],
                            target_condition=pctx["target_condition"],
                            target_outcome=pctx["target_outcome"],
                            target_followup_days=pctx["target_followup_days"],
                            project_mode=SOURCE_MODE_USER_COHORT,
                            confirm_arm_mismatch=confirm_arm,
                            confirm_protocol_mismatch=confirm_proto,
                        )
                    weight_method = str(mapping.get("weight_method") or "overlap")
                    try:
                        ingest_user_cohort(sess["cohort_path"], mapping, out_dir=work / "ingest", target_rct=target_rct)
                    except FileNotFoundError as exc:
                        raise ContractError("SESSION_NOT_FOUND", "SESSION_NOT_FOUND") from exc
                protocol_path = work / "ingest" / "normalized_protocol.json"
                cohort_path = work / "ingest" / "standardized_cohort.csv"
            elif mode == SOURCE_MODE_SIMULATED_COHORT:
                pico = payload.get("pico") if isinstance(payload.get("pico"), dict) else None
                proto_in = payload.get("protocol") if isinstance(payload.get("protocol"), dict) else None
                cfg = dict(payload.get("sim_config")) if isinstance(payload.get("sim_config"), dict) else {}
                apply_timeline_window(cfg, _timeline_overlay(payload))
                if intr_ovr:
                    cfg.setdefault("intervention", intr_ovr)
                if comp_ovr:
                    cfg.setdefault("comparator", comp_ovr)
                cases = int(cfg.get("cases", 400))
                seed = int(cfg.get("seed", 1))
                weight_method = str(cfg.get("weight_method") or "overlap")
                if not 100 <= cases <= MAX_CASES:
                    raise ContractError("INVALID_CASE_COUNT", f"模拟样本量须在 100 至 {MAX_CASES} 之间。")
                if not 0 <= seed <= 2**32 - 1:
                    raise ContractError("INVALID_SEED", "随机种子须在有效非负整数范围内。")
                if weight_method not in ("overlap", "stabilized_iptw", "iptw"):
                    raise ContractError("INVALID_WEIGHT_METHOD", f"不支持的加权方式：{weight_method}")
                eff_pico, sim_intr, sim_comp = self.resolve_simulated_effective_pico(
                    pico=pico,
                    idea_text=str(payload.get("idea_text") or ""),
                    condition=cond_ovr,
                    intervention=intr_ovr,
                    comparator=comp_ovr,
                    outcome=out_ovr,
                    sim_config=cfg,
                    protocol=proto_in,
                    target_rct=target_rct,
                )
                if target_rct:
                    verify_and_enrich_target_rct(
                        target_rct,
                        intervention=sim_intr,
                        comparator=sim_comp,
                        target_condition=str((eff_pico or {}).get("condition_query_en") or "").strip(),
                        target_outcome=str((eff_pico or {}).get("outcome_query_en") or (eff_pico or {}).get("primary_outcome") or "").strip(),
                        project_mode=SOURCE_MODE_SIMULATED_COHORT,
                        confirm_arm_mismatch=confirm_arm,
                        confirm_protocol_mismatch=confirm_proto,
                    )
                normalized_proto, dgp_params = build_simulated_protocol_and_dgp(
                    target_rct=target_rct,
                    pico=eff_pico,
                    sim_config=cfg,
                )
                protocol_path = work / "protocol.json"
                protocol_path.write_text(json.dumps(normalized_proto), encoding="utf-8")
                dgp_path = work / "dgp.json"
                dgp_path.write_text(json.dumps(dgp_params), encoding="utf-8")
                generate_synthetic_cohort(
                    protocol_path,
                    seed=seed,
                    cases=cases,
                    out_dir=work / "synth",
                    dgp_params_path=dgp_path,
                    id_prefix="SYN" if is_synthetic_instance_only() else "SIM",
                )
                cohort_path = work / "synth" / "cohort.csv"
            else:
                raise ContractError("UNSUPPORTED_SOURCE_MODE", f"Unsupported project_mode: {mode}")

            if weight_method not in ("overlap", "stabilized_iptw", "iptw"):
                raise ContractError("INVALID_WEIGHT_METHOD", f"不支持的加权方式：{weight_method}")
            summary, _code = diagnose_cohort(
                protocol_path,
                cohort_path,
                weight_method=weight_method,
                out_dir=work / "diag",
            )
            summary_path = work / "diag" / "diagnostics_summary.json"
            if summary_path.is_file():
                summary = {**json.loads(summary_path.read_text(encoding="utf-8")), **summary}
            balance_path = work / "diag" / "balance_diagnostics.csv"
            attrition_path = work / "diag" / "attrition_table.csv"
            smd_rows = []
            if balance_path.is_file():
                with balance_path.open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        smd_rows.append(
                            {
                                "covariate": row.get("covariate") or "",
                                "abs_smd_before": _optional_float(row.get("abs_smd_unweighted")),
                                "abs_smd_after": _optional_float(row.get("abs_smd_weighted")),
                                "abs_smd_unweighted": _optional_float(row.get("abs_smd_unweighted")),
                                "abs_smd_weighted": _optional_float(row.get("abs_smd_weighted")),
                            }
                        )
            waterfall = []
            if attrition_path.is_file():
                with attrition_path.open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        waterfall.append(
                            {
                                "step_id": row.get("step_id") or "",
                                "description": row.get("description") or "",
                                "remaining_n": int(float(row["remaining_n"])) if row.get("remaining_n") else 0,
                                "excluded_n": int(float(row["excluded_n"])) if row.get("excluded_n") else 0,
                            }
                        )
            applied_proto = json.loads(protocol_path.read_text(encoding="utf-8"))
            applied_landmark = int(applied_proto["time_zero"]["landmark_day"])
            applied_horizons = list(applied_proto["followup"]["horizon_days"])
        loaded_n = int(summary.get("initial_n") or 0)
        eligible_n = int(summary.get("retained_n") or 0)
        ess_n, ess_ratio = _ess_funnel(summary.get("ess_diagnostics") or {}, eligible_n)
        gate_status = str(summary.get("gate_status") or "blocked")
        return {
            "project_mode": mode,
            "gate_passed": gate_status == "passed",
            "gate_status": gate_status,
            "gate_failures": summary.get("gate_failures") or [],
            "funnel": [
                {"id": "loaded", "label_zh": "原始载入 N", "n": loaded_n},
                {"id": "eligible", "label_zh": "符合纳排与地标 n", "n": eligible_n},
                {
                    "id": "ess",
                    "label_zh": "加权有效样本量 ESS",
                    "n": ess_n,
                    "ratio": ess_ratio,
                },
            ],
            "smd": smd_rows,
            "max_abs_smd_unweighted": summary.get("max_abs_smd_unweighted"),
            "max_abs_smd_weighted": summary.get("max_abs_smd_weighted"),
            "ess_ratio": ess_ratio,
            "waterfall": waterfall,
            "weight_method": summary.get("weight_method"),
            "landmark_time": applied_landmark,
            "horizon_days": applied_horizons,
            "landmark_excluded_n": int(summary.get("landmark_excluded_n") or 0),
        }


if __name__ == "__main__":
    sys.exit(retention_cleanup_cli_main())
