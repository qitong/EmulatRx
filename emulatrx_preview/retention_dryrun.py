"""Zero-write, zero-deletion read-only 4-hour retention dry-run evaluator and local CLI (EmulatRx-M1b Slice 1).

Implements the ``emulatrx-retention-dryrun-report-v1`` contract for ``qitong/EmulatRx#31`` (Slice 1):
- Zero physical deletion calls (``0`` occurrences of ``rmtree`` / ``unlink`` / ``remove`` / ``rmdir``).
- Zero mutations on ``EMULATRX_RUNS_DIR`` (``0`` ``mkdir``, ``0`` ``chmod``, ``0`` ``utime``, ``0`` lockfiles or ``_audit`` dirs).
- Unconditional legacy-root disjointness guard against ``/opt/emulatrx-preview`` and ``EMULATRX_FORBIDDEN_LEGACY_ROOTS``.
- Fail-closed per-segment symlink & permission/IO error detection, deterministic persisted UTC timestamp validation
  across all present timestamp fields (zero ``st_mtime`` fallback), Scope-A ``manifest_sha256`` / ``handback_ack.json``
  verification, 100/60 soft-quota protection exemption, 120/80 protected hard-cap reporting, hot-reloaded
  ``EMULATRX_RETENTION_PAUSED`` control, and full 64-hex salted Zero-PII / Zero-path output on both stdout and stderr.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import errno
from collections.abc import Mapping
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from typing import Any, Callable, NoReturn, TypeVar

from .user_context import USER_NAMESPACE_RE

try:
    from emulatrx_tte._common import (
        ContractError,
        is_startup_purge_disabled,
        is_synthetic_instance_only,
        parse_strict_bool_env,
        validate_synthetic_instance_env,
    )
except Exception:  # pragma: no cover - pure-stdlib fallback when scientific stack is absent
    _STRICT_BOOL_TRUE_FALLBACK = frozenset({"1", "true", "yes", "on"})
    _STRICT_BOOL_FALSE_FALLBACK = frozenset({"0", "false", "no", "off"})

    class ContractError(Exception):  # type: ignore[no-redef]
        """Deterministic contract error mapped to CLI exit code 2."""

        exit_code = 2

        def __init__(self, code: str, detail: str):
            if code == "SYNTHETIC_INSTANCE_ONLY" and not str(detail).startswith("SYNTHETIC_INSTANCE_ONLY:"):
                detail = f"SYNTHETIC_INSTANCE_ONLY: {detail}"
            super().__init__(detail)
            self.code = code

    def parse_strict_bool_env(
        name: str,
        *,
        default: bool,
        env: dict[str, str] | None = None,
    ) -> bool:
        src = env if env is not None else os.environ
        raw = src.get(name)
        if raw is None:
            return bool(default)
        normalized = str(raw).strip().lower()
        if normalized == "":
            return bool(default)
        if normalized in _STRICT_BOOL_TRUE_FALLBACK:
            return True
        if normalized in _STRICT_BOOL_FALSE_FALLBACK:
            return False
        raise RuntimeError("SYNTHETIC_ISOLATION_VIOLATION: invalid boolean environment flag")

    def is_synthetic_instance_only(env: dict[str, str] | None = None) -> bool:
        return parse_strict_bool_env("EMULATRX_SYNTHETIC_INSTANCE_ONLY", default=False, env=env)

    def is_startup_purge_disabled(env: dict[str, str] | None = None) -> bool:
        return parse_strict_bool_env("EMULATRX_DISABLE_STARTUP_PURGE", default=True, env=env)

    def validate_synthetic_instance_env(env: dict[str, str] | None = None) -> None:
        src = env if env is not None else os.environ
        synth_only = is_synthetic_instance_only(env=src)
        purge_disabled = is_startup_purge_disabled(env=src)
        blank_req = parse_strict_bool_env(
            "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME",
            default=synth_only,
            env=src,
        )
        if synth_only and (not purge_disabled or not blank_req):
            raise RuntimeError("SYNTHETIC_ISOLATION_VIOLATION: invalid synthetic instance flags")


try:
    from .isolation_guard import ALWAYS_FORBIDDEN_LEGACY_ROOTS, DEFAULT_FORBIDDEN_LEGACY_ROOTS, forbidden_legacy_roots
except Exception:  # pragma: no cover - pure-stdlib fallback with identical semantics
    DEFAULT_FORBIDDEN_LEGACY_ROOTS = ("/opt/emulatrx-preview",)
    ALWAYS_FORBIDDEN_LEGACY_ROOTS = DEFAULT_FORBIDDEN_LEGACY_ROOTS

    def forbidden_legacy_roots(env: dict[str, str] | None = None) -> list[str]:
        src = env if env is not None else os.environ
        try:
            synth_only = is_synthetic_instance_only(env=src)
        except RuntimeError:
            synth_only = True
        raw_extra = src.get("EMULATRX_FORBIDDEN_LEGACY_ROOTS")
        has_explicit_extra = "EMULATRX_FORBIDDEN_LEGACY_ROOTS" in src and (
            not isinstance(raw_extra, str) or raw_extra.strip() != ""
        )
        ordered: list[str] = list(DEFAULT_FORBIDDEN_LEGACY_ROOTS) if (synth_only or has_explicit_extra) else []
        if isinstance(raw_extra, str):
            for item in raw_extra.split(os.pathsep):
                cleaned = item.strip()
                if cleaned and cleaned not in ordered:
                    ordered.append(cleaned)
        return ordered


SCHEMA_VERSION = "emulatrx-retention-dryrun-report-v1"
POLICY_VERSION = "emulatrx-m1b-4h-v1"
MODE_DRY_RUN_ZERO_WRITE = "dry_run_zero_write"

DEFAULT_RETENTION_SECONDS = 14400
TERMINAL_TTL_SECONDS = DEFAULT_RETENTION_SECONDS
INFLIGHT_MAX_SECONDS = 1800
PENDING_ACK_PROTECT_SECONDS = 14400
HARD_CEILING_SECONDS = 86400
SOFT_MAX_RUNS_PER_USER = 100
SOFT_MAX_SESSIONS_PER_USER = 60
HARD_PROTECTED_MAX_RUNS_PER_USER = 120
HARD_PROTECTED_MAX_SESSIONS_PER_USER = 80
MAX_CLOCK_SKEW_SECONDS = 60

RESERVED_ROOT_NAMES = frozenset({"users", "sessions", "upload_tickets", "_audit"})
RUN_ID_RE = re.compile(r"\A[0-9a-f]{32}\Z")
SESSION_ID_RE = re.compile(r"\A[0-9a-f]{32}\Z")
TICKET_STEM_RE = re.compile(r"\A[A-Za-z0-9_-]{8,128}\Z")
STRICT_UTC_ISO_RE = re.compile(
    r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|\+00:00|-00:00)\Z"
)
_OS_ROOT_ANCESTOR_SYMLINKS = frozenset({Path("/tmp"), Path("/var"), Path("/etc")})
_STRICT_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_STRICT_BOOL_FALSE = frozenset({"0", "false", "no", "off"})

INFLIGHT_STATES = frozenset({"queued", "running", "adopting"})
TERMINAL_STATES = frozenset({"completed", "blocked", "failed", "interrupted"})
ALL_KNOWN_RUN_STATES = INFLIGHT_STATES | TERMINAL_STATES
RUN_STATUS_TIMESTAMP_KEYS = ("queued_utc", "started_utc", "finished_utc", "interrupted_utc")
SESSION_META_TIMESTAMP_KEYS = ("last_referenced_utc", "updated_utc", "created_utc")

ALLOWED_DECISIONS = frozenset(
    {
        "KEEP_PROTECTED",
        "KEEP_WITHIN_TTL",
        "WOULD_MARK_INTERRUPTED",
        "WOULD_EVICT_TTL",
        "WOULD_EVICT_SOFT_QUOTA",
        "WOULD_FORCE_EVICT_24H",
        "FAIL_CLOSED_SKIP",
        "FAIL_CLOSED_BLOCK",
    }
)
EVICTION_DECISIONS = frozenset(
    {
        "WOULD_EVICT_TTL",
        "WOULD_EVICT_SOFT_QUOTA",
        "WOULD_FORCE_EVICT_24H",
    }
)
ALLOWED_REASON_CODES = frozenset(
    {
        "PROTECTED_INFLIGHT_UNDER_30M",
        "PROTECTED_PENDING_ACK_UNDER_4H",
        "PROTECTED_REFERENCED_BY_ACTIVE_OR_UNACKED_RUN",
        "WITHIN_4H_TERMINAL_TTL",
        "INFLIGHT_TIMEOUT_30M_WOULD_INTERRUPT",
        "ACKED_ELIGIBLE_FOR_EVICTION",
        "EXPIRED_4H_TERMINAL_TTL",
        "SOFT_QUOTA_EVICTABLE_OLDEST",
        "HARD_CAP_24H_FORCED_EVICTION",
        "EXPIRED_UPLOAD_TICKET_ORPHAN",
        "MISSING_OR_INVALID_TERMINAL_TIMESTAMP",
        "MISSING_OR_INVALID_INFLIGHT_TIMESTAMP",
        "MISSING_OR_INVALID_SESSION_TIMESTAMP",
        "TIMESTAMP_CLOCK_SKEW_OR_FUTURE",
        "SYMLINK_DETECTED_FAIL_CLOSED",
        "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
        "CROSS_TENANT_INVARIANT_VIOLATION",
    }
)

# Pure static Zero-PII / Zero-path error catalog: never interpolates paths, OS strerror, or user arguments.
STATIC_ERROR_DETAILS: dict[str, str] = {
    "INVALID_CLI_ARGUMENTS": (
        "INVALID_CLI_ARGUMENTS: invalid or unsupported command-line arguments; only --dry-run inspection flags are accepted."
    ),
    "APPLY_MODE_NOT_ENABLED_IN_SLICE1": (
        "APPLY_MODE_NOT_ENABLED_IN_SLICE1: physical deletion (--apply) is disabled in M1b-Slice 1; pass --dry-run explicitly."
    ),
    "SYNTHETIC_ISOLATION_VIOLATION": (
        "SYNTHETIC_ISOLATION_VIOLATION: synthetic instance isolation environment flags are invalid or conflicting."
    ),
    "SYNTHETIC_INSTANCE_ONLY": (
        "SYNTHETIC_INSTANCE_ONLY: pure synthetic isolated instance permits scanning only the default namespace."
    ),
    "INVALID_USER_NAMESPACE": (
        "INVALID_USER_NAMESPACE: specify exactly one valid non-reserved user namespace slug or --all-namespaces."
    ),
    "INVALID_NOW_UTC": (
        "INVALID_NOW_UTC: clock override must be a strict timezone-aware UTC ISO-8601 timestamp."
    ),
    "MISSING_RUNS_DIR": (
        "MISSING_RUNS_DIR: --runs-dir or EMULATRX_RUNS_DIR must be provided."
    ),
    "RUNS_DIR_REQUIRED": (
        "RUNS_DIR_REQUIRED: runs_dir argument or EMULATRX_RUNS_DIR environment variable must be provided to verify report output disjointness."
    ),
    "FORBIDDEN_LEGACY_ROOT_OVERLAP": (
        "FORBIDDEN_LEGACY_ROOT_OVERLAP: target path overlaps or shares an inode with a frozen legacy root."
    ),
    "RUNS_DIR_SYMLINK_BLOCKED": (
        "RUNS_DIR_SYMLINK_BLOCKED: runs directory must not be or traverse a non-system symlink."
    ),
    "RUNS_DIR_NOT_FOUND": (
        "RUNS_DIR_NOT_FOUND: runs directory does not exist."
    ),
    "RUNS_DIR_INVALID": (
        "RUNS_DIR_INVALID: runs directory is unreadable or is not a regular directory."
    ),
    "REPORT_OUT_INVALID": (
        "REPORT_OUT_INVALID: report output destination must not be blank."
    ),
    "REPORT_OUT_SYMLINK_BLOCKED": (
        "REPORT_OUT_SYMLINK_BLOCKED: report output destination must not be or traverse a symlink."
    ),
    "REPORT_OUT_OVERLAPS_RUNS_DIR": (
        "REPORT_OUT_OVERLAPS_RUNS_DIR: report output destination must lie strictly outside runs directory."
    ),
    "OUTPUT_PARENT_MISSING": (
        "OUTPUT_PARENT_MISSING: report output parent directory does not exist or is not a regular directory."
    ),
    "OUTPUT_EXISTS": (
        "OUTPUT_EXISTS: report output destination already exists."
    ),
    "REPORT_WRITE_FAILED": (
        "REPORT_WRITE_FAILED: failed to create report output file exclusively with mode 0600 outside runs and legacy directories."
    ),
    "AUDIT_SALT_INVALID": (
        "AUDIT_SALT_INVALID: configured audit salt file must be a non-symlink regular file with mode 0400 or 0600 and 32..256 printable ASCII characters."
    ),
    "CONTROL_FILE_PATH_INVALID": (
        "CONTROL_FILE_PATH_INVALID: retention control file path must be a non-symlink regular file outside frozen legacy directories."
    ),
    "ZERO_PII_REPORT_VIOLATION": (
        "ZERO_PII_REPORT_VIOLATION: serialized dry-run report contains a prohibited path or subject identifier token."
    ),
    "INTERNAL_DRYRUN_ERROR": (
        "INTERNAL_DRYRUN_ERROR: unexpected failure during read-only retention dry-run inspection."
    ),
}


class RetentionDryRunError(ContractError):
    """Static Zero-PII / Zero-path contract exception for retention dry-run API and CLI."""


_F = TypeVar("_F", bound=Callable[..., Any])


def _raise_contract_error(code: str) -> NoReturn:
    static_code = code if code in STATIC_ERROR_DETAILS else "INTERNAL_DRYRUN_ERROR"
    raise RetentionDryRunError(static_code, STATIC_ERROR_DETAILS[static_code]) from None


def _guard_public_api_zero_leak(fn: _F) -> _F:
    """Ensure every public Python API function only ever raises unchained static ``RetentionDryRunError``."""

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        caught_code: str | None = None
        try:
            return fn(*args, **kwargs)
        except RetentionDryRunError as exc:
            if (
                isinstance(exc.code, str)
                and exc.code in STATIC_ERROR_DETAILS
                and exc.args == (STATIC_ERROR_DETAILS[exc.code],)
                and exc.__cause__ is None
                and exc.__context__ is None
            ):
                raise
            caught_code = (
                exc.code if isinstance(exc.code, str) and exc.code in STATIC_ERROR_DETAILS else "INTERNAL_DRYRUN_ERROR"
            )
        except ContractError as exc:
            caught_code = (
                exc.code if isinstance(exc.code, str) and exc.code in STATIC_ERROR_DETAILS else "INTERNAL_DRYRUN_ERROR"
            )
        except Exception:
            caught_code = "INTERNAL_DRYRUN_ERROR"
        _raise_contract_error(caught_code)

    return _wrapped  # type: ignore[return-value]


def _safe_lstat_optional(path: Path) -> tuple[os.stat_result | None, bool]:
    """Perform ``os.lstat(path)`` distinguishing ``FileNotFoundError`` from permission or I/O errors.

    Returns ``(stat_result, has_io_error)``:
    - ``(st, False)`` when ``lstat`` succeeds.
    - ``(None, False)`` ONLY when ``FileNotFoundError`` (``ENOENT``) proves the optional child is absent.
    - ``(None, True)`` on ``PermissionError`` / ``EACCES`` / ``ENOTDIR`` / ``ELOOP`` / ``ValueError`` / any other error.
    """
    try:
        return os.lstat(path), False
    except FileNotFoundError:
        return None, False
    except (OSError, ValueError, RuntimeError, TypeError):
        return None, True


def _sha256_file_readonly(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _format_utc_z(dt: datetime) -> str:
    utc_dt = dt.astimezone(timezone.utc)
    if utc_dt.microsecond:
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_strict_utc_iso(raw: object) -> datetime | None:
    """Parse a strict timezone-aware UTC ISO-8601 timestamp without guessing or stripping."""
    if not isinstance(raw, str) or not STRICT_UTC_ISO_RE.fullmatch(raw):
        return None
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dot_idx = normalized.find(".")
    if dot_idx != -1:
        tz_idx = max(normalized.rfind("+"), normalized.rfind("-"))
        if tz_idx > dot_idx:
            frac = normalized[dot_idx + 1 : tz_idx]
            if len(frac) > 6:
                normalized = normalized[: dot_idx + 1] + frac[:6] + normalized[tz_idx:]
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        return None
    return parsed.astimezone(timezone.utc)


def _resolve_now_utc(now_utc: datetime | str | None) -> tuple[datetime, str]:
    if now_utc is None:
        return datetime.now(timezone.utc), "system_utc"
    if isinstance(now_utc, datetime):
        if now_utc.tzinfo is None or now_utc.utcoffset() != timedelta(0):
            _raise_contract_error("INVALID_NOW_UTC")
        return now_utc.astimezone(timezone.utc), "injected_fake_clock"
    if isinstance(now_utc, str):
        parsed = parse_strict_utc_iso(now_utc)
        if parsed is None:
            _raise_contract_error("INVALID_NOW_UTC")
        return parsed, "injected_fake_clock"
    _raise_contract_error("INVALID_NOW_UTC")


_MAX_PATH_COMPONENT_UTF8_BYTES = 255
_MAX_TOTAL_PATH_UTF8_BYTES = 4096


def _has_overlong_path_component(path_str: str) -> bool:
    if len(path_str.encode("utf-8", errors="surrogateescape")) > _MAX_TOTAL_PATH_UTF8_BYTES:
        return True
    for part in path_str.split(os.sep):
        if part and len(part.encode("utf-8", errors="surrogateescape")) > _MAX_PATH_COMPONENT_UTF8_BYTES:
            return True
    return False


def _safe_lexical_abspath(raw_path: object, *, error_code: str) -> Path:
    """Convert ``raw_path`` to an expanded lexical absolute ``Path`` or raise unchained static ``error_code``."""
    if not isinstance(raw_path, (str, Path)):
        _raise_contract_error(error_code)
    raw_s = str(raw_path)
    if raw_s.strip() == "" or "\x00" in raw_s or _has_overlong_path_component(raw_s):
        _raise_contract_error(error_code)
    lexical: Path | None = None
    failed = False
    try:
        expanded = os.path.expanduser(raw_s)
        if "\x00" in expanded or _has_overlong_path_component(expanded):
            failed = True
        else:
            lexical = Path(os.path.abspath(expanded))
    except (OSError, RuntimeError, ValueError, TypeError):
        failed = True
    if failed or lexical is None:
        _raise_contract_error(error_code)
    lex_s = str(lexical)
    if "\x00" in lex_s or _has_overlong_path_component(lex_s):
        _raise_contract_error(error_code)
    return lexical


def _has_symlink_cycle_lstat(lexical_path: Path, *, max_hops: int = 40) -> bool:
    """Detect symlink loops along ``lexical_path`` using pure ``os.lstat`` + ``os.readlink`` (never calls ``resolve``)."""
    visited: set[str] = set()
    current = lexical_path
    for _hop in range(max_hops):
        key = str(current)
        if key in visited:
            return True
        visited.add(key)
        parts = current.parts
        if not parts:
            return False
        cursor = Path(parts[0])
        advanced = False
        for idx in range(1, len(parts)):
            cursor = cursor / parts[idx]
            is_strict_ancestor = idx < len(parts) - 1
            if is_strict_ancestor and cursor in _OS_ROOT_ANCESTOR_SYMLINKS:
                continue
            try:
                st = os.lstat(cursor)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    return True
                return False
            if stat.S_ISLNK(st.st_mode):
                try:
                    link_raw = os.readlink(cursor)
                    if "\x00" in link_raw:
                        return True
                    target = Path(os.path.abspath(os.path.join(str(cursor.parent), link_raw)))
                except (OSError, RuntimeError, ValueError, TypeError):
                    return True
                remainder = Path(*parts[idx + 1 :]) if idx + 1 < len(parts) else Path()
                current = target / remainder if remainder.parts else target
                advanced = True
                break
        if not advanced:
            return False
    return True


def _safe_resolve_non_strict(path_obj: Path, *, error_code: str) -> Path:
    """Resolve ``path_obj`` with ``strict=False``, converting symlink loops or path errors into static ``error_code``."""
    resolved: Path | None = None
    failed = False
    try:
        resolved = path_obj.resolve(strict=False)
    except (OSError, RuntimeError, ValueError, TypeError):
        failed = True
    if failed or resolved is None:
        _raise_contract_error(error_code)
    return resolved


def _expanded_candidate_paths(
    raw_str: str | Path,
    *,
    error_code: str = "FORBIDDEN_LEGACY_ROOT_OVERLAP",
) -> set[Path]:
    """Collect lexical, intermediate-symlink-mapped, and resolved representations without leaking path exceptions."""
    lexical = _safe_lexical_abspath(raw_str, error_code=error_code)
    if _has_symlink_cycle_lstat(lexical):
        _raise_contract_error(error_code)
    candidates: set[Path] = {lexical, _safe_resolve_non_strict(lexical, error_code=error_code)}
    parts = lexical.parts
    if not parts:
        return candidates
    cursor = Path(parts[0])
    for idx in range(1, len(parts)):
        cursor = cursor / parts[idx]
        st, io_err = _safe_lstat_optional(cursor)
        if io_err or st is None:
            continue
        if stat.S_ISLNK(st.st_mode):
            try:
                link_raw = os.readlink(cursor)
                if "\x00" in link_raw:
                    link_target: Path | None = None
                else:
                    link_target = Path(os.path.abspath(os.path.join(str(cursor.parent), link_raw)))
            except (OSError, RuntimeError, ValueError, TypeError):
                link_target = None
            if link_target is None:
                _raise_contract_error(error_code)
            remainder = Path(*parts[idx + 1 :]) if idx + 1 < len(parts) else Path()
            mapped = link_target / remainder if remainder.parts else link_target
            if _has_symlink_cycle_lstat(mapped):
                _raise_contract_error(error_code)
            candidates.add(mapped)
            candidates.add(_safe_resolve_non_strict(mapped, error_code=error_code))
    return candidates


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or right in left.parents or left in right.parents


def _find_symlink_component(
    raw_path: str | Path,
    *,
    error_code: str = "INTERNAL_DRYRUN_ERROR",
    invalid_path_code: str | None = None,
) -> Path | None:
    """Return the first non-OS-root symlink component along ``raw_path`` via pure per-segment ``os.lstat``."""
    bad_path_code = invalid_path_code or error_code
    lexical = _safe_lexical_abspath(raw_path, error_code=bad_path_code)
    parts = lexical.parts
    if not parts:
        return None
    cursor = Path(parts[0])
    for idx in range(1, len(parts)):
        cursor = cursor / parts[idx]
        is_strict_ancestor = idx < len(parts) - 1
        if is_strict_ancestor and cursor in _OS_ROOT_ANCESTOR_SYMLINKS:
            continue
        try:
            st = os.lstat(cursor)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return cursor
            if exc.errno in (errno.ENAMETOOLONG, errno.EINVAL, getattr(errno, "EILSEQ", -1)):
                _raise_contract_error(bad_path_code)
            continue
        except (ValueError, RuntimeError, TypeError):
            _raise_contract_error(bad_path_code)
        if stat.S_ISLNK(st.st_mode):
            return cursor
    return None


def _collect_root_inodes(candidates: set[Path]) -> set[tuple[int, int]]:
    inodes: set[tuple[int, int]] = set()
    for cp in candidates:
        try:
            lst = os.lstat(cp)
            inodes.add((int(lst.st_dev), int(lst.st_ino)))
        except (OSError, ValueError, RuntimeError, TypeError):
            pass
        try:
            st = os.stat(cp)
            inodes.add((int(st.st_dev), int(st.st_ino)))
        except (OSError, ValueError, RuntimeError, TypeError):
            pass
    return inodes


def _collect_self_and_ancestor_inodes(candidates: set[Path]) -> set[tuple[int, int]]:
    inodes: set[tuple[int, int]] = set()
    for cp in candidates:
        chain = [cp, *cp.parents]
        for node in chain:
            try:
                lst = os.lstat(node)
                inodes.add((int(lst.st_dev), int(lst.st_ino)))
            except (OSError, ValueError, RuntimeError, TypeError):
                pass
            try:
                st = os.stat(node)
                inodes.add((int(st.st_dev), int(st.st_ino)))
            except (OSError, ValueError, RuntimeError, TypeError):
                pass
    return inodes


def _safe_forbidden_legacy_roots(env: Mapping[str, Any] | None = None) -> list[str]:
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_contract_error("INTERNAL_DRYRUN_ERROR")
    if "EMULATRX_FORBIDDEN_LEGACY_ROOTS" in src:
        raw_extra = src["EMULATRX_FORBIDDEN_LEGACY_ROOTS"]
        if not isinstance(raw_extra, str) or "\x00" in raw_extra:
            _raise_contract_error("FORBIDDEN_LEGACY_ROOT_OVERLAP")
    return forbidden_legacy_roots(env=src)  # type: ignore[arg-type]


def _assert_not_overlapping_legacy_roots(
    target_path: str | Path,
    *,
    env: Mapping[str, Any] | None = None,
    target_error_code: str = "FORBIDDEN_LEGACY_ROOT_OVERLAP",
) -> None:
    """Reject any path overlapping ``/opt/emulatrx-preview`` or ``EMULATRX_FORBIDDEN_LEGACY_ROOTS``."""
    target_cands = _expanded_candidate_paths(target_path, error_code=target_error_code)
    target_root_inodes = _collect_root_inodes(target_cands)
    target_ancestor_inodes = _collect_self_and_ancestor_inodes(target_cands)

    for forb_str in _safe_forbidden_legacy_roots(env=env):
        forb_cands = _expanded_candidate_paths(forb_str, error_code="FORBIDDEN_LEGACY_ROOT_OVERLAP")
        for tc in target_cands:
            for fc in forb_cands:
                if _paths_overlap(tc, fc):
                    _raise_contract_error("FORBIDDEN_LEGACY_ROOT_OVERLAP")
        forb_root_inodes = _collect_root_inodes(forb_cands)
        if forb_root_inodes & target_ancestor_inodes:
            _raise_contract_error("FORBIDDEN_LEGACY_ROOT_OVERLAP")
        forb_ancestor_inodes = _collect_self_and_ancestor_inodes(forb_cands)
        if target_root_inodes & forb_ancestor_inodes:
            _raise_contract_error("FORBIDDEN_LEGACY_ROOT_OVERLAP")


@_guard_public_api_zero_leak
def validate_runs_dir_readonly(
    runs_dir: str | Path | None,
    *,
    env: dict[str, str] | None = None,
) -> Path:
    """Validate ``runs_dir`` unconditionally against legacy roots and symlinks with zero disk writes."""
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_contract_error("INTERNAL_DRYRUN_ERROR")
    if runs_dir is not None:
        if not isinstance(runs_dir, (str, Path)):
            _raise_contract_error("RUNS_DIR_INVALID")
        raw_val = str(runs_dir)
    else:
        if "EMULATRX_RUNS_DIR" in src and src["EMULATRX_RUNS_DIR"] is not None and not isinstance(
            src["EMULATRX_RUNS_DIR"], str
        ):
            _raise_contract_error("RUNS_DIR_INVALID")
        raw_val = src.get("EMULATRX_RUNS_DIR") or ""
    if not isinstance(raw_val, str) or raw_val.strip() == "":
        _raise_contract_error("MISSING_RUNS_DIR")
    if "\x00" in raw_val:
        _raise_contract_error("RUNS_DIR_INVALID")

    lexical = _safe_lexical_abspath(raw_val, error_code="RUNS_DIR_INVALID")
    if _has_symlink_cycle_lstat(lexical):
        _raise_contract_error("RUNS_DIR_SYMLINK_BLOCKED")

    _assert_not_overlapping_legacy_roots(
        lexical,
        env=src,
        target_error_code="RUNS_DIR_SYMLINK_BLOCKED",
    )

    if (
        _find_symlink_component(
            lexical,
            error_code="RUNS_DIR_SYMLINK_BLOCKED",
            invalid_path_code="RUNS_DIR_INVALID",
        )
        is not None
    ):
        _raise_contract_error("RUNS_DIR_SYMLINK_BLOCKED")

    st, io_err = _safe_lstat_optional(lexical)
    if io_err:
        _raise_contract_error("RUNS_DIR_INVALID")
    if st is None:
        _raise_contract_error("RUNS_DIR_NOT_FOUND")
    if stat.S_ISLNK(st.st_mode):
        _raise_contract_error("RUNS_DIR_SYMLINK_BLOCKED")
    if not stat.S_ISDIR(st.st_mode):
        _raise_contract_error("RUNS_DIR_INVALID")
    return lexical


def _assert_report_disjoint_from_runs_candidate(
    *,
    out_cands: set[Path],
    out_root_inodes: set[tuple[int, int]],
    out_ancestor_inodes: set[tuple[int, int]],
    runs_candidate: Path,
) -> None:
    runs_cands = _expanded_candidate_paths(runs_candidate, error_code="RUNS_DIR_SYMLINK_BLOCKED")
    for oc in out_cands:
        for rc in runs_cands:
            if _paths_overlap(oc, rc):
                _raise_contract_error("REPORT_OUT_OVERLAPS_RUNS_DIR")
    runs_inodes = _collect_root_inodes(runs_cands)
    runs_ancestor_inodes = _collect_self_and_ancestor_inodes(runs_cands)
    if (runs_inodes & out_ancestor_inodes) or (out_root_inodes & runs_ancestor_inodes):
        _raise_contract_error("REPORT_OUT_OVERLAPS_RUNS_DIR")


@_guard_public_api_zero_leak
def validate_report_out_path(
    report_out: str | Path,
    *,
    runs_dir: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> Path:
    """Enforce 4-step path containment and non-overwrite guard on ``--report-out`` before scanning or writing.

    Resolves the active runs data volume from explicit ``runs_dir`` and/or ``EMULATRX_RUNS_DIR`` in ``env``
    (defaulting to ``os.environ`` when ``env is None``). Fails closed with ``RUNS_DIR_REQUIRED`` if neither is
    provided, and enforces bidirectional non-overlap against **both** when both are supplied and non-blank.
    """
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_contract_error("INTERNAL_DRYRUN_ERROR")
    if not isinstance(report_out, (str, Path)):
        _raise_contract_error("REPORT_OUT_INVALID")
    raw_str = str(report_out)
    if raw_str.strip() == "" or "\x00" in raw_str:
        _raise_contract_error("REPORT_OUT_INVALID")

    lexical_out = _safe_lexical_abspath(raw_str, error_code="REPORT_OUT_INVALID")

    # Step (a): per-segment os.lstat symlink refusal FIRST (immediately catches leaf/ancestor/cyclic symlinks).
    if (
        _find_symlink_component(
            lexical_out,
            error_code="REPORT_OUT_SYMLINK_BLOCKED",
            invalid_path_code="REPORT_OUT_INVALID",
        )
        is not None
    ):
        _raise_contract_error("REPORT_OUT_SYMLINK_BLOCKED")
    if _has_symlink_cycle_lstat(lexical_out):
        _raise_contract_error("REPORT_OUT_SYMLINK_BLOCKED")

    # Step (b): resolve effective runs_dir(s) from explicit argument and/or EMULATRX_RUNS_DIR; fail closed if absent.
    has_env_runs_key = "EMULATRX_RUNS_DIR" in src
    raw_env_runs = src["EMULATRX_RUNS_DIR"] if has_env_runs_key else None
    if has_env_runs_key and raw_env_runs is not None and not isinstance(raw_env_runs, str):
        _raise_contract_error("RUNS_DIR_INVALID")
    env_runs_str = raw_env_runs if isinstance(raw_env_runs, str) else ""
    has_nonblank_env_runs = env_runs_str.strip() != ""

    if runs_dir is None:
        if not has_nonblank_env_runs:
            _raise_contract_error("RUNS_DIR_REQUIRED")
        primary_runs_source: str | Path = env_runs_str
        secondary_env_runs: str | None = None
    else:
        if not isinstance(runs_dir, (str, Path)):
            _raise_contract_error("RUNS_DIR_INVALID")
        if str(runs_dir).strip() == "":
            _raise_contract_error("RUNS_DIR_REQUIRED")
        primary_runs_source = runs_dir
        secondary_env_runs = env_runs_str if has_nonblank_env_runs else None

    validated_runs = validate_runs_dir_readonly(primary_runs_source, env=src)  # type: ignore[arg-type]
    out_cands = _expanded_candidate_paths(lexical_out, error_code="REPORT_OUT_SYMLINK_BLOCKED")
    out_ancestor_inodes = _collect_self_and_ancestor_inodes(out_cands)
    out_root_inodes = _collect_root_inodes(out_cands)

    _assert_report_disjoint_from_runs_candidate(
        out_cands=out_cands,
        out_root_inodes=out_root_inodes,
        out_ancestor_inodes=out_ancestor_inodes,
        runs_candidate=validated_runs,
    )

    if secondary_env_runs is not None:
        sec_lex = _safe_lexical_abspath(secondary_env_runs, error_code="RUNS_DIR_INVALID")
        if _has_symlink_cycle_lstat(sec_lex):
            _raise_contract_error("RUNS_DIR_SYMLINK_BLOCKED")
        _assert_not_overlapping_legacy_roots(
            sec_lex,
            env=src,
            target_error_code="RUNS_DIR_SYMLINK_BLOCKED",
        )
        if (
            _find_symlink_component(
                sec_lex,
                error_code="RUNS_DIR_SYMLINK_BLOCKED",
                invalid_path_code="RUNS_DIR_INVALID",
            )
            is not None
        ):
            _raise_contract_error("RUNS_DIR_SYMLINK_BLOCKED")
        _assert_report_disjoint_from_runs_candidate(
            out_cands=out_cands,
            out_root_inodes=out_root_inodes,
            out_ancestor_inodes=out_ancestor_inodes,
            runs_candidate=sec_lex,
        )

    # Step (c): bidirectional disjointness against /opt/emulatrx-preview and EMULATRX_FORBIDDEN_LEGACY_ROOTS.
    _assert_not_overlapping_legacy_roots(
        lexical_out,
        env=src,
        target_error_code="REPORT_OUT_SYMLINK_BLOCKED",
    )

    # Step (d): parent must already exist as a regular directory; target must not exist.
    parent = lexical_out.parent
    parent_st, parent_io_err = _safe_lstat_optional(parent)
    if parent_io_err:
        _raise_contract_error("REPORT_WRITE_FAILED")
    if parent_st is None:
        _raise_contract_error("OUTPUT_PARENT_MISSING")
    if parent not in _OS_ROOT_ANCESTOR_SYMLINKS and stat.S_ISLNK(parent_st.st_mode):
        _raise_contract_error("REPORT_OUT_SYMLINK_BLOCKED")
    if not os.path.isdir(parent):
        _raise_contract_error("OUTPUT_PARENT_MISSING")

    out_st, out_io_err = _safe_lstat_optional(lexical_out)
    if out_io_err:
        _raise_contract_error("REPORT_WRITE_FAILED")
    if out_st is not None:
        if stat.S_ISLNK(out_st.st_mode):
            _raise_contract_error("REPORT_OUT_SYMLINK_BLOCKED")
        _raise_contract_error("OUTPUT_EXISTS")
    return lexical_out


@_guard_public_api_zero_leak
def write_exclusive_0600_report(
    out_path: str | Path,
    payload_bytes: bytes,
    *,
    runs_dir: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    """Create ``out_path`` exclusively with ``0600`` permissions and ``fsync`` (zero temp files / unlinks).

    Unconditionally runs ``validate_report_out_path`` prior to ``os.open``, resolving ``runs_dir`` from the
    explicit argument and/or ``EMULATRX_RUNS_DIR`` in ``env`` (or ``os.environ`` when ``env is None``), failing
    closed with ``RUNS_DIR_REQUIRED`` when neither is supplied, and enforcing bidirectional non-overlap against
    both when both are present.
    """
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_contract_error("INTERNAL_DRYRUN_ERROR")
    lexical_out = validate_report_out_path(out_path, runs_dir=runs_dir, env=src)  # type: ignore[arg-type]
    if not isinstance(payload_bytes, (bytes, bytearray, memoryview)):
        _raise_contract_error("REPORT_WRITE_FAILED")

    raw_bytes = bytes(payload_bytes)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    open_err_code: str | None = None
    fd = -1
    try:
        fd = os.open(lexical_out, flags, 0o600)
    except FileExistsError:
        open_err_code = "OUTPUT_EXISTS"
    except OSError as exc:
        open_err_code = "REPORT_OUT_SYMLINK_BLOCKED" if exc.errno == errno.ELOOP else "REPORT_WRITE_FAILED"
    if open_err_code is not None:
        _raise_contract_error(open_err_code)

    write_err_code: str | None = None
    try:
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            view = memoryview(raw_bytes)
            written = 0
            while written < len(raw_bytes):
                n = os.write(fd, view[written:])
                if n <= 0:
                    write_err_code = "REPORT_WRITE_FAILED"
                    break
                written += n
            if write_err_code is None:
                os.fsync(fd)
        except OSError:
            write_err_code = "REPORT_WRITE_FAILED"
    finally:
        try:
            os.close(fd)
        except OSError:
            write_err_code = write_err_code or "REPORT_WRITE_FAILED"
    if write_err_code is not None:
        _raise_contract_error(write_err_code)


write_dryrun_report_exclusive = write_exclusive_0600_report


@_guard_public_api_zero_leak
def validate_strict_cli_namespace(
    raw_ns: object,
    *,
    synthetic_only: bool,
) -> str:
    """Validate an explicit ``--namespace <ns>`` value without collapsing blanks or stripping whitespace."""
    if not isinstance(raw_ns, str) or raw_ns == "":
        _raise_contract_error("INVALID_USER_NAMESPACE")
    if raw_ns in RESERVED_ROOT_NAMES or not USER_NAMESPACE_RE.fullmatch(raw_ns):
        _raise_contract_error("INVALID_USER_NAMESPACE")
    if synthetic_only and raw_ns != "default":
        _raise_contract_error("SYNTHETIC_INSTANCE_ONLY")
    return raw_ns


@_guard_public_api_zero_leak
def resolve_audit_salt(
    *,
    audit_salt_file: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Load and validate ``EMULATRX_AUDIT_SALT_FILE`` or generate an in-memory ephemeral CSPRNG dry-run salt."""
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_contract_error("INTERNAL_DRYRUN_ERROR")
    raw_path: str | None
    if audit_salt_file is not None:
        if not isinstance(audit_salt_file, (str, Path)):
            _raise_contract_error("AUDIT_SALT_INVALID")
        raw_path = str(audit_salt_file)
    else:
        if "EMULATRX_AUDIT_SALT_FILE" in src:
            raw_env_salt = src["EMULATRX_AUDIT_SALT_FILE"]
            if not isinstance(raw_env_salt, str):
                _raise_contract_error("AUDIT_SALT_INVALID")
            raw_path = raw_env_salt
        else:
            raw_path = None

    if raw_path is None or raw_path == "":
        # Still validate EMULATRX_FORBIDDEN_LEGACY_ROOTS if configured so malformed/cyclic legacy roots fail closed.
        for forb_str in _safe_forbidden_legacy_roots(env=src):
            _expanded_candidate_paths(forb_str, error_code="FORBIDDEN_LEGACY_ROOT_OVERLAP")
        ephemeral = secrets.token_hex(32)
        fp = hashlib.sha256(b"emulatrx-salt-fp:" + ephemeral.encode("utf-8")).hexdigest()[:16]
        return ephemeral, "ephemeral_dry_run", fp

    if raw_path.strip() == "" or "\x00" in raw_path:
        _raise_contract_error("AUDIT_SALT_INVALID")

    lexical = _safe_lexical_abspath(raw_path, error_code="AUDIT_SALT_INVALID")
    # Per-segment os.lstat symlink refusal FIRST (immediately catches cyclic symlinks before resolve()).
    if (
        _find_symlink_component(
            lexical,
            error_code="AUDIT_SALT_INVALID",
            invalid_path_code="AUDIT_SALT_INVALID",
        )
        is not None
    ):
        _raise_contract_error("AUDIT_SALT_INVALID")
    if _has_symlink_cycle_lstat(lexical):
        _raise_contract_error("AUDIT_SALT_INVALID")

    _assert_not_overlapping_legacy_roots(
        lexical,
        env=src,
        target_error_code="AUDIT_SALT_INVALID",
    )

    st, io_err = _safe_lstat_optional(lexical)
    if io_err or st is None:
        _raise_contract_error("AUDIT_SALT_INVALID")
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        _raise_contract_error("AUDIT_SALT_INVALID")

    imode = stat.S_IMODE(st.st_mode)
    if imode not in (0o400, 0o600) or (imode & 0o177) != 0:
        _raise_contract_error("AUDIT_SALT_INVALID")

    raw_bytes: bytes | None = None
    try:
        with lexical.open("rb") as stream:
            raw_bytes = stream.read(1025)
    except OSError:
        raw_bytes = None
    if raw_bytes is None or len(raw_bytes) > 1024:
        _raise_contract_error("AUDIT_SALT_INVALID")

    decoded: str | None = None
    try:
        decoded = raw_bytes.decode("ascii")
    except UnicodeDecodeError:
        decoded = None
    if decoded is None:
        _raise_contract_error("AUDIT_SALT_INVALID")

    if decoded.endswith("\r\n"):
        salt = decoded[:-2]
    elif decoded.endswith("\n") or decoded.endswith("\r"):
        salt = decoded[:-1]
    else:
        salt = decoded

    if not (32 <= len(salt) <= 256) or salt.strip() == "":
        _raise_contract_error("AUDIT_SALT_INVALID")
    if any(not (ch.isascii() and ch.isprintable()) or ch in ("\r", "\n", "\t") for ch in salt):
        _raise_contract_error("AUDIT_SALT_INVALID")

    for other_token_env in ("EMULATRX_WEB_PASSWORD", "EMULATRX_MCP_TOKEN"):
        other_val = src.get(other_token_env, "").strip()
        if other_val and other_val == salt:
            _raise_contract_error("AUDIT_SALT_INVALID")

    salt_inode = (int(st.st_dev), int(st.st_ino))
    for other_file_env in ("EMULATRX_WEB_PASSWORD_FILE", "EMULATRX_MCP_TOKEN_FILE"):
        raw_other = src.get(other_file_env, "")
        if "\x00" in str(raw_other):
            _raise_contract_error("AUDIT_SALT_INVALID")
        other_fpath = str(raw_other).strip()
        if other_fpath:
            ost, o_err = _safe_lstat_optional(Path(other_fpath))
            if not o_err and ost is not None and (int(ost.st_dev), int(ost.st_ino)) == salt_inode:
                _raise_contract_error("AUDIT_SALT_INVALID")

    fp = hashlib.sha256(b"emulatrx-salt-fp:" + salt.encode("utf-8")).hexdigest()[:16]
    return salt, "configured_secret", fp


def hash_tenant(salt: str, namespace: str) -> str:
    return hashlib.sha256(f"{salt}:tenant:{namespace}".encode("utf-8")).hexdigest()


def hash_object(salt: str, namespace: str, object_type: str, object_id: str) -> str:
    return hashlib.sha256(f"{salt}:object:{namespace}:{object_type}:{object_id}".encode("utf-8")).hexdigest()


def _strict_unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = val
    return out


def _reject_nonfinite_json_constant(_token: str) -> NoReturn:
    raise ValueError("non-finite JSON constant")


def _parse_strict_json_object_text(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_strict_unique_json_pairs,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


@_guard_public_api_zero_leak
def resolve_retention_pause_state(env: dict[str, str] | None = None) -> tuple[bool, bool, list[str]]:
    """Hot-read ``EMULATRX_RETENTION_PAUSED`` and ``EMULATRX_RETENTION_CONTROL_FILE`` (fail-closed -> True).

    Enforces a strict two-tier contract on ``EMULATRX_RETENTION_CONTROL_FILE``:
    1. **Path contract violations** (non-string value, whitespace-only string, embedded NUL ``\\x00``, overlong
       path component ``ENAMETOOLONG``, any non-system symlink segment or symlink cycle, non-regular-file target
       such as a directory, or overlap with ``/opt/emulatrx-preview`` / ``EMULATRX_FORBIDDEN_LEGACY_ROOTS``)
       immediately raise an unchained static ``RetentionDryRunError`` (``CONTROL_FILE_PATH_INVALID`` or
       ``FORBIDDEN_LEGACY_ROOT_OVERLAP``) with zero path or sentinel leakage.
    2. **Runtime file-read or content/schema failures** on a valid non-symlink regular file path (missing file
       ``FileNotFoundError``, unreadable file ``PermissionError``, oversized file, corrupt JSON, or non-boolean
       ``paused`` / ``dry_run`` field such as ``{"paused": "maybe"}``) fail closed per Spec Section 3.2 by
       returning ``(True, True, ["RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED"])``, causing
       ``evaluate_retention_dryrun`` to report ``retention_paused=True`` and ``gate_verdict="FAIL_CLOSED_BLOCKED"``.
    """
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_contract_error("INTERNAL_DRYRUN_ERROR")
    paused = False
    invalid_fail_closed = False
    reasons: list[str] = []

    if "EMULATRX_RETENTION_PAUSED" in src:
        raw_env_paused = src["EMULATRX_RETENTION_PAUSED"]
        if raw_env_paused is not None:
            if not isinstance(raw_env_paused, str):
                paused = True
                invalid_fail_closed = True
                reasons.append("RETENTION_PAUSED_INVALID_ENV_FAIL_CLOSED")
            else:
                norm = raw_env_paused.strip().lower()
                if norm != "":
                    if norm in _STRICT_BOOL_TRUE:
                        paused = True
                        reasons.append("RETENTION_PAUSED")
                    elif norm in _STRICT_BOOL_FALSE:
                        pass
                    else:
                        paused = True
                        invalid_fail_closed = True
                        reasons.append("RETENTION_PAUSED_INVALID_ENV_FAIL_CLOSED")

    if "EMULATRX_RETENTION_CONTROL_FILE" in src:
        raw_ctrl_path = src["EMULATRX_RETENTION_CONTROL_FILE"]
        if not isinstance(raw_ctrl_path, str):
            _raise_contract_error("CONTROL_FILE_PATH_INVALID")
        if raw_ctrl_path != "":
            if raw_ctrl_path.strip() == "" or "\x00" in raw_ctrl_path:
                _raise_contract_error("CONTROL_FILE_PATH_INVALID")
            ctrl_lex = _safe_lexical_abspath(raw_ctrl_path, error_code="CONTROL_FILE_PATH_INVALID")
            if (
                _find_symlink_component(
                    ctrl_lex,
                    error_code="CONTROL_FILE_PATH_INVALID",
                    invalid_path_code="CONTROL_FILE_PATH_INVALID",
                )
                is not None
            ):
                _raise_contract_error("CONTROL_FILE_PATH_INVALID")
            if _has_symlink_cycle_lstat(ctrl_lex):
                _raise_contract_error("CONTROL_FILE_PATH_INVALID")
            _assert_not_overlapping_legacy_roots(
                ctrl_lex,
                env=src,
                target_error_code="CONTROL_FILE_PATH_INVALID",
            )
            cst: os.stat_result | None = None
            c_io_err = False
            c_path_invalid = False
            try:
                cst = os.lstat(ctrl_lex)
            except FileNotFoundError:
                cst = None
                c_io_err = False
            except OSError as exc:
                if exc.errno in (
                    errno.ELOOP,
                    errno.ENAMETOOLONG,
                    errno.ENOTDIR,
                    errno.EINVAL,
                    getattr(errno, "EILSEQ", -1),
                ):
                    c_path_invalid = True
                else:
                    cst = None
                    c_io_err = True
            except (ValueError, RuntimeError, TypeError):
                c_path_invalid = True

            if c_path_invalid:
                _raise_contract_error("CONTROL_FILE_PATH_INVALID")
            if cst is not None and (stat.S_ISLNK(cst.st_mode) or not stat.S_ISREG(cst.st_mode)):
                _raise_contract_error("CONTROL_FILE_PATH_INVALID")

            if c_io_err or cst is None:
                paused = True
                invalid_fail_closed = True
                reasons.append("RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED")
            else:
                ctrl_obj: dict[str, Any] | None = None
                if cst.st_size <= 65536:
                    try:
                        ctrl_obj = _parse_strict_json_object_text(ctrl_lex.read_text(encoding="utf-8"))
                    except (OSError, UnicodeError):
                        ctrl_obj = None
                if ctrl_obj is None:
                    paused = True
                    invalid_fail_closed = True
                    reasons.append("RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED")
                else:
                    if "paused" in ctrl_obj and ctrl_obj["paused"] is not None:
                        pval = ctrl_obj["paused"]
                        if pval is True:
                            paused = True
                            if "RETENTION_PAUSED" not in reasons:
                                reasons.append("RETENTION_PAUSED")
                        elif pval is False:
                            pass
                        elif isinstance(pval, str) and pval.strip().lower() in _STRICT_BOOL_TRUE:
                            paused = True
                            if "RETENTION_PAUSED" not in reasons:
                                reasons.append("RETENTION_PAUSED")
                        elif isinstance(pval, str) and pval.strip().lower() in _STRICT_BOOL_FALSE:
                            pass
                        else:
                            paused = True
                            invalid_fail_closed = True
                            reasons.append("RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED")
                    if "dry_run" in ctrl_obj and ctrl_obj["dry_run"] is not None:
                        dval = ctrl_obj["dry_run"]
                        valid_dry = isinstance(dval, bool) or (
                            isinstance(dval, str)
                            and dval.strip().lower() in (_STRICT_BOOL_TRUE | _STRICT_BOOL_FALSE)
                        )
                        if not valid_dry:
                            paused = True
                            invalid_fail_closed = True
                            reasons.append("RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED")

    return paused, invalid_fail_closed, reasons


@_guard_public_api_zero_leak
def is_retention_paused(env: dict[str, str] | None = None) -> bool:
    """Return True whenever retention is hot-paused or fails closed due to malformed pause configuration."""
    paused, _invalid, _reasons = resolve_retention_pause_state(env=env)
    return paused


def _compute_tree_manifest_with_io_state(root_dir: Path) -> tuple[str, int, bool, bool]:
    """Compute ``(tree_sha256, total_regular_bytes, has_symlink, has_io_error)`` purely read-only."""
    try:
        top_st = os.lstat(root_dir)
    except OSError:
        return hashlib.sha256(b"").hexdigest(), 0, False, True

    if stat.S_ISLNK(top_st.st_mode):
        has_io = False
        try:
            target_raw = os.readlink(root_dir)
        except OSError:
            target_raw = ""
            has_io = True
        return hashlib.sha256(f"L\t.\t{target_raw}\n".encode("utf-8")).hexdigest(), 0, True, has_io

    if stat.S_ISREG(top_st.st_mode):
        has_io = False
        try:
            fsha = _sha256_file_readonly(root_dir)
        except OSError:
            fsha = ""
            has_io = True
        line = f"F\t.\t{int(top_st.st_size)}\t{fsha}\n".encode("utf-8")
        return hashlib.sha256(line).hexdigest(), int(top_st.st_size), False, has_io

    if not stat.S_ISDIR(top_st.st_mode):
        return hashlib.sha256(b"O\t.\n").hexdigest(), 0, False, False

    records: list[tuple[str, bytes]] = []
    total_bytes = 0
    has_symlink = False
    has_io_error = False

    stack: list[tuple[Path, str]] = [(root_dir, "")]
    while stack:
        cur_dir, rel_prefix = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                entries = sorted(list(it), key=lambda e: e.name)
        except OSError:
            has_io_error = True
            continue
        for entry in entries:
            rel_posix = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            ep = Path(entry.path)
            try:
                est = os.lstat(ep)
            except OSError:
                has_io_error = True
                continue
            if stat.S_ISLNK(est.st_mode):
                has_symlink = True
                try:
                    ltarget = os.readlink(ep)
                except OSError:
                    ltarget = ""
                    has_io_error = True
                records.append((rel_posix, f"L\t{rel_posix}\t{ltarget}\n".encode("utf-8")))
            elif stat.S_ISDIR(est.st_mode):
                records.append((rel_posix, f"D\t{rel_posix}\n".encode("utf-8")))
                stack.append((ep, rel_posix))
            elif stat.S_ISREG(est.st_mode):
                fsize = int(est.st_size)
                total_bytes += fsize
                try:
                    fsha = _sha256_file_readonly(ep)
                except OSError:
                    fsha = ""
                    has_io_error = True
                records.append((rel_posix, f"F\t{rel_posix}\t{fsize}\t{fsha}\n".encode("utf-8")))
            else:
                records.append((rel_posix, f"O\t{rel_posix}\n".encode("utf-8")))

    records.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for _key, raw_line in records:
        digest.update(raw_line)
    return digest.hexdigest(), total_bytes, has_symlink, has_io_error


@_guard_public_api_zero_leak
def compute_tree_manifest_sha256_readonly(root_dir: str | Path) -> tuple[str, int, bool]:
    """Compute deterministic read-only ``(tree_manifest_sha256, total_regular_bytes, has_symlink)``."""
    if not isinstance(root_dir, (str, Path)) or "\x00" in str(root_dir):
        _raise_contract_error("RUNS_DIR_INVALID")
    sha, total_bytes, has_sym, _has_io = _compute_tree_manifest_with_io_state(Path(root_dir))
    return sha, total_bytes, has_sym


def _is_contained_regular_file_readonly(run_dir: Path, rel_name: str) -> bool:
    parts = Path(rel_name).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return False
    cursor = run_dir
    for idx, part in enumerate(parts):
        cursor = cursor / part
        try:
            st = os.lstat(cursor)
        except OSError:
            return False
        if stat.S_ISLNK(st.st_mode):
            return False
        is_last = idx == len(parts) - 1
        if is_last:
            return stat.S_ISREG(st.st_mode)
        if not stat.S_ISDIR(st.st_mode):
            return False
    return False


def _list_csv_children_readonly(run_dir: Path, subdir_rel: str) -> list[str]:
    sub = run_dir / subdir_rel
    parts = Path(subdir_rel).parts
    cursor = run_dir
    for part in parts:
        cursor = cursor / part
        try:
            st = os.lstat(cursor)
        except OSError:
            return []
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return []
    found: list[str] = []
    try:
        with os.scandir(sub) as it:
            for entry in sorted(list(it), key=lambda e: e.name):
                if not entry.name.endswith(".csv"):
                    continue
                try:
                    est = os.lstat(entry.path)
                except OSError:
                    continue
                if not stat.S_ISLNK(est.st_mode) and stat.S_ISREG(est.st_mode):
                    found.append(f"{subdir_rel}/{entry.name}")
    except OSError:
        return []
    return found


def _approved_artifact_names_readonly(
    run_dir: Path,
    status: dict[str, Any],
    *,
    env: dict[str, str] | None = None,
) -> list[str]:
    """Read-only mirror of ``TTERunner.artifacts(run_id)`` without touching ``st_mtime`` or ``_mkdir_0700``."""
    state = status.get("state")
    if state not in ("completed", "blocked"):
        return []

    try:
        dossier_on = parse_strict_bool_env("EMULATRX_ENABLE_EXECUTIVE_DOSSIER", default=True, env=env)
    except RuntimeError:
        dossier_on = True
    try:
        tipping_on = parse_strict_bool_env("EMULATRX_ENABLE_TIPPING_CONTOUR", default=True, env=env)
    except RuntimeError:
        tipping_on = True

    kind = status.get("kind", "synthetic_tte")
    if kind == "grace_period_ccw":
        names = [
            "status.json",
            "normalized_protocol.json",
            "protocol_document.md",
            "protocol_document.html",
            *(["clinician_executive_dossier.html"] if dossier_on else []),
            *(["tipping_point_contour.json", "tipping_point_contour.svg"] if tipping_on else []),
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
            "benchmark_result.json",
        ]
        return [name for name in names if _is_contained_regular_file_readonly(run_dir, name)]

    if kind == "synthetic_tte":
        names = [
            "protocol.json",
            "protocol_document.md",
            "protocol_document.html",
            *(["clinician_executive_dossier.html"] if dossier_on else []),
            *(["tipping_point_contour.json", "tipping_point_contour.svg"] if tipping_on else []),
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
        names.extend(_list_csv_children_readonly(run_dir, "estimates/curves"))
        names.append("benchmark_result.json")
        return [name for name in names if _is_contained_regular_file_readonly(run_dir, name)]

    candidates = [
        "benchmark_result.json",
        *(["clinician_executive_dossier.html"] if dossier_on else []),
        *(["tipping_point_contour.json", "tipping_point_contour.svg"] if tipping_on else []),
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
        *(["bundle/tipping_point_contour.json", "bundle/tipping_point_contour.svg"] if tipping_on else []),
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
    candidates.extend(_list_csv_children_readonly(run_dir, "bundle/curves"))
    return [name for name in candidates if _is_contained_regular_file_readonly(run_dir, name)]


@_guard_public_api_zero_leak
def compute_scope_a_handback_state_readonly(
    run_dir: str | Path,
    run_id: str,
    namespace: str,
    status: dict[str, Any],
    *,
    env: dict[str, str] | None = None,
) -> tuple[str, str | None]:
    """Compute ``(handback_state, current_manifest_sha256)`` matching ``TTERunner.get_handback_status``."""
    lexical_run_dir = _safe_lexical_abspath(run_dir, error_code="RUNS_DIR_INVALID")
    if _find_symlink_component(lexical_run_dir, error_code="RUNS_DIR_SYMLINK_BLOCKED") is not None:
        _raise_contract_error("RUNS_DIR_SYMLINK_BLOCKED")
    if _has_symlink_cycle_lstat(lexical_run_dir):
        _raise_contract_error("RUNS_DIR_SYMLINK_BLOCKED")
    run_dir = lexical_run_dir
    if not isinstance(status, dict):
        _raise_contract_error("INTERNAL_DRYRUN_ERROR")
    state = status.get("state")
    if state in INFLIGHT_STATES:
        return "not_ready", None
    if state not in ("completed", "blocked"):
        return "not_applicable", None

    artifact_entries: list[dict[str, Any]] = []
    for name in sorted(_approved_artifact_names_readonly(run_dir, status, env=env)):
        apath = run_dir / name
        try:
            ast = os.lstat(apath)
            if stat.S_ISLNK(ast.st_mode) or not stat.S_ISREG(ast.st_mode):
                continue
            fsha = _sha256_file_readonly(apath)
        except OSError:
            continue
        artifact_entries.append(
            {
                "name": name,
                "size_bytes": int(ast.st_size),
                "sha256": fsha,
            }
        )

    identity = {
        "run_id": run_id,
        "user_namespace": namespace,
        "state": state,
        "gate_status": status.get("gate_status"),
        "artifacts": artifact_entries,
    }
    manifest_sha256 = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    ack_path = run_dir / "handback_ack.json"
    ack_st, ack_io_err = _safe_lstat_optional(ack_path)
    if ack_io_err or ack_st is None:
        return "pending_ack", manifest_sha256
    if stat.S_ISLNK(ack_st.st_mode) or not stat.S_ISREG(ack_st.st_mode):
        return "pending_ack", manifest_sha256

    try:
        loaded = _parse_strict_json_object_text(ack_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        return "pending_ack", manifest_sha256
    if loaded is None:
        return "pending_ack", manifest_sha256

    receipt_hash = loaded.get("ack_receipt_sha256")
    receipt_body = {key: value for key, value in loaded.items() if key != "ack_receipt_sha256"}
    expected_hash = hashlib.sha256(
        json.dumps(receipt_body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    is_valid_ack = (
        loaded.get("run_id") == run_id
        and loaded.get("user_namespace") == namespace
        and loaded.get("client_saved_confirmed") is True
        and receipt_hash == expected_hash
        and loaded.get("manifest_sha256") == manifest_sha256
    )
    return ("acked" if is_valid_ack else "pending_ack"), manifest_sha256


def _read_regular_json_dict(path: Path) -> tuple[dict[str, Any] | None, str]:
    """Read a strict JSON dict from ``path`` via ``os.lstat`` without following symlinks.

    Returns ``(parsed_dict_or_None, kind)`` where ``kind`` is one of:
    ``"ok"``, ``"missing"``, ``"symlink"``, ``"io_error"``, or ``"invalid"``.
    """
    st, io_err = _safe_lstat_optional(path)
    if io_err:
        return None, "io_error"
    if st is None:
        return None, "missing"
    if stat.S_ISLNK(st.st_mode):
        return None, "symlink"
    if not stat.S_ISREG(st.st_mode) or st.st_size > 4 * 1024 * 1024:
        return None, "invalid"
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError:
        return None, "io_error"
    except UnicodeError:
        return None, "invalid"
    parsed = _parse_strict_json_object_text(raw_text)
    if parsed is None:
        return None, "invalid"
    return parsed, "ok"


def _format_age(delta_seconds: float) -> int | float:
    clamped = 0.0 if -MAX_CLOCK_SKEW_SECONDS <= delta_seconds < 0.0 else delta_seconds
    rounded_int = int(round(clamped))
    if abs(clamped - float(rounded_int)) < 1e-9:
        return rounded_int
    return round(clamped, 3)


def _validate_run_timestamps(
    status: dict[str, Any],
    *,
    state: str,
    eval_now_utc: datetime,
) -> tuple[datetime | None, str, str | None]:
    """Validate ALL present timestamp fields in ``status.json`` for format, future skew, ordering, and B2 completeness.

    Returns ``(anchor_dt, anchor_field_used, error_reason_code_or_None)``.
    """
    is_inflight = state in INFLIGHT_STATES
    invalid_format_code = (
        "MISSING_OR_INVALID_INFLIGHT_TIMESTAMP" if is_inflight else "MISSING_OR_INVALID_TERMINAL_TIMESTAMP"
    )

    parsed_ts: dict[str, datetime] = {}
    for key in RUN_STATUS_TIMESTAMP_KEYS:
        if key not in status:
            continue
        dt = parse_strict_utc_iso(status[key])
        if dt is None:
            return None, "none", invalid_format_code
        parsed_ts[key] = dt

    if is_inflight:
        anchor_hint = (
            "status.queued_utc"
            if "queued_utc" in parsed_ts
            else ("status.started_utc" if "started_utc" in parsed_ts else "none")
        )
    else:
        anchor_hint = "status.finished_utc" if "finished_utc" in parsed_ts else "none"

    # Every present persisted timestamp must be within +60s future clock-skew tolerance.
    for _k, dt in parsed_ts.items():
        if (eval_now_utc - dt).total_seconds() < -float(MAX_CLOCK_SKEW_SECONDS):
            return None, anchor_hint, "TIMESTAMP_CLOCK_SKEW_OR_FUTURE"

    # Enforce strict chronological ordering across all present lifecycle timestamps.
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
                return None, anchor_hint, "TIMESTAMP_CLOCK_SKEW_OR_FUTURE"

    if is_inflight:
        if "queued_utc" in parsed_ts:
            anchor_dt = parsed_ts["queued_utc"]
            anchor_field = "status.queued_utc"
        elif "started_utc" in parsed_ts:
            anchor_dt = parsed_ts["started_utc"]
            anchor_field = "status.started_utc"
        else:
            return None, "none", "MISSING_OR_INVALID_INFLIGHT_TIMESTAMP"
    else:
        if "queued_utc" not in parsed_ts or "finished_utc" not in parsed_ts:
            return None, "none", "MISSING_OR_INVALID_TERMINAL_TIMESTAMP"
        anchor_dt = parsed_ts["finished_utc"]
        anchor_field = "status.finished_utc"

    return anchor_dt, anchor_field, None


def resolve_retention_window_parameters(
    retention_seconds: int | None = None,
    hard_ceiling_seconds: int | None = None,
    *,
    default_retention_seconds: int = DEFAULT_RETENTION_SECONDS,
    env: Mapping[str, Any] | None = None,
) -> tuple[int, int, int]:
    """Resolve ``(terminal_ttl_seconds, pending_ack_protect_seconds, hard_ceiling_seconds)`` without 24h collision."""
    src = env if env is not None else os.environ
    if not isinstance(src, Mapping):
        _raise_contract_error("INTERNAL_DRYRUN_ERROR")

    if retention_seconds is not None:
        if type(retention_seconds) is not int or retention_seconds < 60:
            _raise_contract_error("INVALID_CLI_ARGUMENTS")
        eff_ttl = int(retention_seconds)
    elif "EMULATRX_RETENTION_SECONDS" in src and src["EMULATRX_RETENTION_SECONDS"] is not None:
        raw_ret = src["EMULATRX_RETENTION_SECONDS"]
        if not isinstance(raw_ret, str):
            _raise_contract_error("INVALID_CLI_ARGUMENTS")
        stripped = raw_ret.strip()
        if stripped == "":
            eff_ttl = int(default_retention_seconds)
        else:
            try:
                eff_ttl = int(stripped)
            except ValueError:
                _raise_contract_error("INVALID_CLI_ARGUMENTS")
            if eff_ttl < 60:
                _raise_contract_error("INVALID_CLI_ARGUMENTS")
    else:
        eff_ttl = int(default_retention_seconds)

    eff_pending_ack = min(PENDING_ACK_PROTECT_SECONDS, eff_ttl)

    if hard_ceiling_seconds is not None:
        if type(hard_ceiling_seconds) is not int or hard_ceiling_seconds < eff_ttl:
            _raise_contract_error("INVALID_CLI_ARGUMENTS")
        eff_hard = int(hard_ceiling_seconds)
    elif "EMULATRX_RETENTION_HARD_CEILING_SECONDS" in src and src["EMULATRX_RETENTION_HARD_CEILING_SECONDS"] is not None:
        raw_hc = src["EMULATRX_RETENTION_HARD_CEILING_SECONDS"]
        if not isinstance(raw_hc, str):
            _raise_contract_error("INVALID_CLI_ARGUMENTS")
        stripped_hc = raw_hc.strip()
        if stripped_hc == "":
            eff_hard = HARD_CEILING_SECONDS if eff_ttl <= 14400 else max(HARD_CEILING_SECONDS, eff_ttl + HARD_CEILING_SECONDS)
        else:
            try:
                eff_hard = int(stripped_hc)
            except ValueError:
                _raise_contract_error("INVALID_CLI_ARGUMENTS")
            if eff_hard < eff_ttl:
                _raise_contract_error("INVALID_CLI_ARGUMENTS")
    else:
        eff_hard = HARD_CEILING_SECONDS if eff_ttl <= 14400 else max(HARD_CEILING_SECONDS, eff_ttl + HARD_CEILING_SECONDS)

    return eff_ttl, eff_pending_ack, eff_hard


def _evaluate_single_run(
    run_dir: Path,
    run_id: str,
    namespace: str,
    *,
    eval_now_utc: datetime,
    salt: str,
    env: dict[str, str] | None,
    terminal_ttl_seconds: int = TERMINAL_TTL_SECONDS,
    pending_ack_protect_seconds: int = PENDING_ACK_PROTECT_SECONDS,
    hard_ceiling_seconds: int = HARD_CEILING_SECONDS,
) -> dict[str, Any]:
    tenant_h = hash_tenant(salt, namespace)
    object_h = hash_object(salt, namespace, "run", run_id)
    tree_sha, obj_bytes, has_internal_symlink, has_io_error = _compute_tree_manifest_with_io_state(run_dir)

    if has_internal_symlink:
        return {
            "_raw_id": run_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_session_id": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "run",
                "state": "anomaly",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": 0,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_BLOCK",
                "reason_code": "SYMLINK_DETECTED_FAIL_CLOSED",
            },
        }

    status, status_kind = _read_regular_json_dict(run_dir / "status.json")
    if status_kind == "symlink":
        return {
            "_raw_id": run_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_session_id": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "run",
                "state": "anomaly",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": 0,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_BLOCK",
                "reason_code": "SYMLINK_DETECTED_FAIL_CLOSED",
            },
        }

    if has_io_error or status_kind == "io_error":
        return {
            "_raw_id": run_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_session_id": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "run",
                "state": "anomaly",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": 0,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_BLOCK",
                "reason_code": "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
            },
        }

    if status is None:
        return {
            "_raw_id": run_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_session_id": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "run",
                "state": "unknown",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": 0,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_SKIP",
                "reason_code": "MISSING_OR_INVALID_TERMINAL_TIMESTAMP",
            },
        }

    recorded_ns = status.get("user_namespace")
    if recorded_ns is not None and recorded_ns != "" and recorded_ns != namespace:
        return {
            "_raw_id": run_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_session_id": None,
            "_is_anomaly": True,
            "_is_cross_tenant": True,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "run",
                "state": "anomaly",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": 0,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_BLOCK",
                "reason_code": "CROSS_TENANT_INVARIANT_VIOLATION",
            },
        }

    raw_state = status.get("state")
    state = raw_state if isinstance(raw_state, str) and raw_state in ALL_KNOWN_RUN_STATES else "unknown"
    raw_sid = status.get("session_id")
    linked_sid = raw_sid if isinstance(raw_sid, str) and SESSION_ID_RE.fullmatch(raw_sid) else None

    if state == "unknown":
        return {
            "_raw_id": run_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_session_id": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "run",
                "state": "unknown",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": 0,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_SKIP",
                "reason_code": "MISSING_OR_INVALID_TERMINAL_TIMESTAMP",
            },
        }

    handback_state = "not_ready" if state in INFLIGHT_STATES else "not_applicable"
    if state in ("completed", "blocked"):
        handback_state, _manifest_sha = compute_scope_a_handback_state_readonly(
            run_dir,
            run_id,
            namespace,
            status,
            env=env,
        )

    anchor_dt, anchor_field, ts_err_code = _validate_run_timestamps(
        status,
        state=state,
        eval_now_utc=eval_now_utc,
    )
    if ts_err_code is not None or anchor_dt is None:
        return {
            "_raw_id": run_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_session_id": linked_sid,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "run",
                "state": state,
                "handback_state": handback_state,
                "anchor_field_used": anchor_field,
                "age_seconds": None,
                "referenced_by_protected_run_count": 0,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_SKIP",
                "reason_code": ts_err_code or "MISSING_OR_INVALID_TERMINAL_TIMESTAMP",
            },
        }

    delta = (eval_now_utc - anchor_dt).total_seconds()

    if state in INFLIGHT_STATES:
        if delta <= float(INFLIGHT_MAX_SECONDS):
            decision = "KEEP_PROTECTED"
            reason_code = "PROTECTED_INFLIGHT_UNDER_30M"
        else:
            decision = "WOULD_MARK_INTERRUPTED"
            reason_code = "INFLIGHT_TIMEOUT_30M_WOULD_INTERRUPT"
        return {
            "_raw_id": run_id,
            "_namespace": namespace,
            "_anchor_dt": anchor_dt,
            "_session_id": linked_sid,
            "_is_anomaly": False,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "run",
                "state": state,
                "handback_state": "not_ready",
                "anchor_field_used": anchor_field,
                "age_seconds": _format_age(delta),
                "referenced_by_protected_run_count": 0,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": decision,
                "reason_code": reason_code,
            },
        }

    ttl_reclaim_dt = anchor_dt + timedelta(seconds=terminal_ttl_seconds)
    hard_cap_dt = anchor_dt + timedelta(seconds=hard_ceiling_seconds)

    if delta > float(hard_ceiling_seconds):
        decision = "WOULD_FORCE_EVICT_24H"
        reason_code = "HARD_CAP_24H_FORCED_EVICTION"
        est_reclaim = _format_utc_z(hard_cap_dt)
    elif state in ("completed", "blocked") and handback_state == "pending_ack":
        if delta <= float(pending_ack_protect_seconds):
            decision = "KEEP_PROTECTED"
            reason_code = "PROTECTED_PENDING_ACK_UNDER_4H"
            est_reclaim = _format_utc_z(ttl_reclaim_dt)
        elif delta <= float(terminal_ttl_seconds):
            decision = "KEEP_WITHIN_TTL"
            reason_code = "WITHIN_4H_TERMINAL_TTL"
            est_reclaim = _format_utc_z(ttl_reclaim_dt)
        else:
            decision = "WOULD_EVICT_TTL"
            reason_code = "EXPIRED_4H_TERMINAL_TTL"
            est_reclaim = _format_utc_z(ttl_reclaim_dt)
    elif state in ("completed", "blocked") and handback_state == "acked":
        if delta > float(terminal_ttl_seconds):
            decision = "WOULD_EVICT_TTL"
            reason_code = "EXPIRED_4H_TERMINAL_TTL"
            est_reclaim = _format_utc_z(ttl_reclaim_dt)
        else:
            decision = "KEEP_WITHIN_TTL"
            reason_code = "ACKED_ELIGIBLE_FOR_EVICTION"
            est_reclaim = _format_utc_z(ttl_reclaim_dt)
    else:
        if delta > float(terminal_ttl_seconds):
            decision = "WOULD_EVICT_TTL"
            reason_code = "EXPIRED_4H_TERMINAL_TTL"
            est_reclaim = _format_utc_z(ttl_reclaim_dt)
        else:
            decision = "KEEP_WITHIN_TTL"
            reason_code = "WITHIN_4H_TERMINAL_TTL"
            est_reclaim = _format_utc_z(ttl_reclaim_dt)

    return {
        "_raw_id": run_id,
        "_namespace": namespace,
        "_anchor_dt": anchor_dt,
        "_session_id": linked_sid,
        "_is_anomaly": False,
        "_is_cross_tenant": False,
        "entry": {
            "tenant_hash": tenant_h,
            "object_hash": object_h,
            "object_type": "run",
            "state": state,
            "handback_state": handback_state,
            "anchor_field_used": "status.finished_utc",
            "age_seconds": _format_age(delta),
            "referenced_by_protected_run_count": 0,
            "quota_rank_in_deletable_pool": None,
            "object_bytes": obj_bytes,
            "tree_manifest_sha256": tree_sha,
            "estimated_reclaim_utc": est_reclaim,
            "decision": decision,
            "reason_code": reason_code,
        },
    }


def _evaluate_single_session(
    sess_dir: Path,
    session_id: str,
    namespace: str,
    *,
    eval_now_utc: datetime,
    salt: str,
    protected_run_ids: set[str],
    protected_runs_referencing_sid: dict[str, set[str]],
    terminal_run_finished_by_id: dict[str, datetime],
    terminal_runs_referencing_sid: dict[str, list[datetime]],
    terminal_ttl_seconds: int = TERMINAL_TTL_SECONDS,
    hard_ceiling_seconds: int = HARD_CEILING_SECONDS,
) -> dict[str, Any]:
    tenant_h = hash_tenant(salt, namespace)
    object_h = hash_object(salt, namespace, "session", session_id)
    tree_sha, obj_bytes, has_internal_symlink, has_io_error = _compute_tree_manifest_with_io_state(sess_dir)

    ref_protected_rids: set[str] = set(protected_runs_referencing_sid.get(session_id, set()))

    if has_internal_symlink:
        return {
            "_raw_id": session_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "session",
                "state": "anomaly",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": len(ref_protected_rids),
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_BLOCK",
                "reason_code": "SYMLINK_DETECTED_FAIL_CLOSED",
            },
        }

    meta, meta_kind = _read_regular_json_dict(sess_dir / "session_meta.json")
    if meta_kind == "symlink":
        return {
            "_raw_id": session_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "session",
                "state": "anomaly",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": len(ref_protected_rids),
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_BLOCK",
                "reason_code": "SYMLINK_DETECTED_FAIL_CLOSED",
            },
        }

    if has_io_error or meta_kind == "io_error":
        return {
            "_raw_id": session_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "session",
                "state": "anomaly",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": len(ref_protected_rids),
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_BLOCK",
                "reason_code": "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
            },
        }

    if meta is not None:
        rec_ns = meta.get("user_namespace")
        if rec_ns is not None and rec_ns != "" and rec_ns != namespace:
            return {
                "_raw_id": session_id,
                "_namespace": namespace,
                "_anchor_dt": None,
                "_is_anomaly": True,
                "_is_cross_tenant": True,
                "entry": {
                    "tenant_hash": tenant_h,
                    "object_hash": object_h,
                    "object_type": "session",
                    "state": "anomaly",
                    "handback_state": "not_applicable",
                    "anchor_field_used": "none",
                    "age_seconds": None,
                    "referenced_by_protected_run_count": len(ref_protected_rids),
                    "quota_rank_in_deletable_pool": None,
                    "object_bytes": obj_bytes,
                    "tree_manifest_sha256": tree_sha,
                    "estimated_reclaim_utc": None,
                    "decision": "FAIL_CLOSED_BLOCK",
                    "reason_code": "CROSS_TENANT_INVARIANT_VIOLATION",
                },
            }

    meta_run_ids: list[str] = []
    if meta is not None and isinstance(meta.get("run_ids"), list):
        for rid in meta["run_ids"]:
            if isinstance(rid, str) and RUN_ID_RE.fullmatch(rid):
                meta_run_ids.append(rid)
                if rid in protected_run_ids:
                    ref_protected_rids.add(rid)

    ref_count = len(ref_protected_rids)

    # Validate ALL present persisted UTC timestamps in session_meta.json BEFORE active-reference classification.
    parsed_meta_anchors: list[tuple[datetime, str]] = []
    parsed_sess_by_key: dict[str, datetime] = {}
    timestamp_format_bad = False
    timestamp_skew_bad = False

    if meta is not None:
        for field_name in SESSION_META_TIMESTAMP_KEYS:
            if field_name not in meta:
                continue
            dt = parse_strict_utc_iso(meta[field_name])
            if dt is None:
                timestamp_format_bad = True
            else:
                if (eval_now_utc - dt).total_seconds() < -float(MAX_CLOCK_SKEW_SECONDS):
                    timestamp_skew_bad = True
                parsed_meta_anchors.append((dt, f"session_meta.{field_name}"))
                parsed_sess_by_key[field_name] = dt

        if "created_utc" in parsed_sess_by_key:
            c_dt = parsed_sess_by_key["created_utc"]
            for later_field in ("updated_utc", "last_referenced_utc"):
                if later_field in parsed_sess_by_key and parsed_sess_by_key[later_field] < c_dt:
                    timestamp_skew_bad = True

    # Missing session_meta.json or missing/malformed persisted UTC timestamps MUST fail closed even if referenced!
    if meta is None or timestamp_format_bad or not parsed_meta_anchors:
        return {
            "_raw_id": session_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "session",
                "state": "unknown",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": ref_count,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_SKIP",
                "reason_code": "MISSING_OR_INVALID_SESSION_TIMESTAMP",
            },
        }

    if timestamp_skew_bad:
        return {
            "_raw_id": session_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "session",
                "state": "active",
                "handback_state": "not_applicable",
                "anchor_field_used": parsed_meta_anchors[0][1],
                "age_seconds": None,
                "referenced_by_protected_run_count": ref_count,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_SKIP",
                "reason_code": "TIMESTAMP_CLOCK_SKEW_OR_FUTURE",
            },
        }

    if any(req_key not in parsed_sess_by_key for req_key in SESSION_META_TIMESTAMP_KEYS):
        return {
            "_raw_id": session_id,
            "_namespace": namespace,
            "_anchor_dt": None,
            "_is_anomaly": True,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "session",
                "state": "unknown",
                "handback_state": "not_applicable",
                "anchor_field_used": "none",
                "age_seconds": None,
                "referenced_by_protected_run_count": ref_count,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "FAIL_CLOSED_SKIP",
                "reason_code": "MISSING_OR_INVALID_SESSION_TIMESTAMP",
            },
        }

    if ref_count > 0:
        best_anchor_dt, best_anchor_field = max(parsed_meta_anchors, key=lambda item: item[0])
        age_val = _format_age((eval_now_utc - best_anchor_dt).total_seconds())
        return {
            "_raw_id": session_id,
            "_namespace": namespace,
            "_anchor_dt": best_anchor_dt,
            "_is_anomaly": False,
            "_is_cross_tenant": False,
            "entry": {
                "tenant_hash": tenant_h,
                "object_hash": object_h,
                "object_type": "session",
                "state": "active",
                "handback_state": "not_applicable",
                "anchor_field_used": best_anchor_field,
                "age_seconds": age_val,
                "referenced_by_protected_run_count": ref_count,
                "quota_rank_in_deletable_pool": None,
                "object_bytes": obj_bytes,
                "tree_manifest_sha256": tree_sha,
                "estimated_reclaim_utc": None,
                "decision": "KEEP_PROTECTED",
                "reason_code": "PROTECTED_REFERENCED_BY_ACTIVE_OR_UNACKED_RUN",
            },
        }

    candidate_anchors: list[tuple[datetime, str]] = list(parsed_meta_anchors)
    for fin_dt in terminal_runs_referencing_sid.get(session_id, []):
        candidate_anchors.append((fin_dt, "linked_run.status.finished_utc"))
    for rid in meta_run_ids:
        if rid in terminal_run_finished_by_id:
            candidate_anchors.append((terminal_run_finished_by_id[rid], "linked_run.status.finished_utc"))

    anchor_dt, anchor_field = max(candidate_anchors, key=lambda item: item[0])
    delta = (eval_now_utc - anchor_dt).total_seconds()
    ttl_reclaim_dt = anchor_dt + timedelta(seconds=terminal_ttl_seconds)
    hard_cap_dt = anchor_dt + timedelta(seconds=hard_ceiling_seconds)

    if delta > float(hard_ceiling_seconds):
        decision = "WOULD_FORCE_EVICT_24H"
        reason_code = "HARD_CAP_24H_FORCED_EVICTION"
        est_reclaim = _format_utc_z(hard_cap_dt)
    elif delta > float(terminal_ttl_seconds):
        decision = "WOULD_EVICT_TTL"
        reason_code = "EXPIRED_4H_TERMINAL_TTL"
        est_reclaim = _format_utc_z(ttl_reclaim_dt)
    else:
        decision = "KEEP_WITHIN_TTL"
        reason_code = "WITHIN_4H_TERMINAL_TTL"
        est_reclaim = _format_utc_z(ttl_reclaim_dt)

    return {
        "_raw_id": session_id,
        "_namespace": namespace,
        "_anchor_dt": anchor_dt,
        "_is_anomaly": False,
        "_is_cross_tenant": False,
        "entry": {
            "tenant_hash": tenant_h,
            "object_hash": object_h,
            "object_type": "session",
            "state": "active",
            "handback_state": "not_applicable",
            "anchor_field_used": anchor_field,
            "age_seconds": _format_age(delta),
            "referenced_by_protected_run_count": 0,
            "quota_rank_in_deletable_pool": None,
            "object_bytes": obj_bytes,
            "tree_manifest_sha256": tree_sha,
            "estimated_reclaim_utc": est_reclaim,
            "decision": decision,
            "reason_code": reason_code,
        },
    }


def _make_anomaly_entry(
    *,
    salt: str,
    namespace: str,
    object_type: str,
    raw_id: str,
    object_bytes: int,
    tree_sha: str,
    decision: str,
    reason_code: str,
) -> dict[str, Any]:
    return {
        "tenant_hash": hash_tenant(salt, namespace),
        "object_hash": hash_object(salt, namespace, object_type, raw_id),
        "object_type": object_type,
        "state": "anomaly",
        "handback_state": "not_applicable",
        "anchor_field_used": "none",
        "age_seconds": None,
        "referenced_by_protected_run_count": 0,
        "quota_rank_in_deletable_pool": None,
        "object_bytes": object_bytes,
        "tree_manifest_sha256": tree_sha,
        "estimated_reclaim_utc": None,
        "decision": decision,
        "reason_code": reason_code,
    }


def _parse_ticket_expiration(
    record: dict[str, Any],
    *,
    eval_now_utc: datetime,
) -> tuple[datetime | None, str]:
    """Validate expiration and optional creation timestamps on an upload ticket record."""
    created_dt: datetime | None = None
    if "created_utc" in record:
        created_dt = parse_strict_utc_iso(record["created_utc"])
        if created_dt is None:
            return None, "none"
        if (eval_now_utc - created_dt).total_seconds() < -float(MAX_CLOCK_SKEW_SECONDS):
            return None, "none"

    exp_dt: datetime | None = None
    anchor_field = "none"

    if "expires_utc" in record:
        exp_dt = parse_strict_utc_iso(record["expires_utc"])
        if exp_dt is None:
            return None, "none"
        anchor_field = "ticket.expires_utc"

    if "expires_at" in record:
        raw_exp = record["expires_at"]
        parsed_at: datetime | None = None
        if type(raw_exp) in (int, float) and math.isfinite(float(raw_exp)) and float(raw_exp) > 0.0:
            try:
                parsed_at = datetime.fromtimestamp(float(raw_exp), tz=timezone.utc)
            except (OSError, OverflowError, ValueError):
                parsed_at = None
        elif isinstance(raw_exp, str):
            parsed_at = parse_strict_utc_iso(raw_exp)
        if parsed_at is None:
            return None, "none"
        if exp_dt is None:
            exp_dt = parsed_at
            anchor_field = "ticket.expires_at"

    if exp_dt is None:
        return None, "none"
    if created_dt is not None and exp_dt < created_dt:
        return None, "none"
    return exp_dt, anchor_field


def _scan_upload_tickets_readonly(
    runs_root: Path,
    *,
    scope_mode: str,
    target_namespace: str | None,
    eval_now_utc: datetime,
    salt: str,
) -> tuple[list[tuple[str, dict[str, Any], bool]], set[str]]:
    """Scan ``upload_tickets/*.json`` strictly fail-closed in BOTH all-namespace and single-namespace modes."""
    tickets_dir = runs_root / "upload_tickets"
    attr_ns = target_namespace if (scope_mode == "single_namespace" and target_namespace) else "default"

    td_st, td_io_err = _safe_lstat_optional(tickets_dir)
    if td_io_err:
        return [
            (
                attr_ns,
                _make_anomaly_entry(
                    salt=salt,
                    namespace=attr_ns,
                    object_type="upload_ticket",
                    raw_id="upload_tickets_io_error",
                    object_bytes=0,
                    tree_sha=hashlib.sha256(b"").hexdigest(),
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                ),
                True,
            )
        ], {attr_ns}
    if td_st is None:
        return [], set()

    results: list[tuple[str, dict[str, Any], bool]] = []
    ticket_namespaces: set[str] = set()

    if stat.S_ISLNK(td_st.st_mode):
        tree_sha, _, _ = compute_tree_manifest_sha256_readonly(tickets_dir)
        results.append(
            (
                attr_ns,
                _make_anomaly_entry(
                    salt=salt,
                    namespace=attr_ns,
                    object_type="upload_ticket",
                    raw_id="upload_tickets",
                    object_bytes=0,
                    tree_sha=tree_sha,
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                ),
                True,
            )
        )
        ticket_namespaces.add(attr_ns)
        return results, ticket_namespaces

    if not stat.S_ISDIR(td_st.st_mode):
        tree_sha, obj_bytes, _ = compute_tree_manifest_sha256_readonly(tickets_dir)
        results.append(
            (
                attr_ns,
                _make_anomaly_entry(
                    salt=salt,
                    namespace=attr_ns,
                    object_type="orphan",
                    raw_id="upload_tickets",
                    object_bytes=obj_bytes,
                    tree_sha=tree_sha,
                    decision="FAIL_CLOSED_SKIP",
                    reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                ),
                True,
            )
        )
        ticket_namespaces.add(attr_ns)
        return results, ticket_namespaces

    try:
        with os.scandir(tickets_dir) as it:
            entries = sorted(list(it), key=lambda e: e.name)
    except OSError:
        results.append(
            (
                attr_ns,
                _make_anomaly_entry(
                    salt=salt,
                    namespace=attr_ns,
                    object_type="upload_ticket",
                    raw_id="upload_tickets_scandir_error",
                    object_bytes=0,
                    tree_sha=hashlib.sha256(b"").hexdigest(),
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                ),
                True,
            )
        )
        ticket_namespaces.add(attr_ns)
        return results, ticket_namespaces

    for entry in entries:
        ep = Path(entry.path)
        est, e_io_err = _safe_lstat_optional(ep)
        if e_io_err or est is None:
            results.append(
                (
                    attr_ns,
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=attr_ns,
                        object_type="upload_ticket",
                        raw_id=entry.name,
                        object_bytes=0,
                        tree_sha=hashlib.sha256(b"").hexdigest(),
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    ),
                    True,
                )
            )
            ticket_namespaces.add(attr_ns)
            continue

        if stat.S_ISLNK(est.st_mode):
            tree_sha, _, _ = compute_tree_manifest_sha256_readonly(ep)
            results.append(
                (
                    attr_ns,
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=attr_ns,
                        object_type="upload_ticket",
                        raw_id=entry.name,
                        object_bytes=0,
                        tree_sha=tree_sha,
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                    ),
                    True,
                )
            )
            ticket_namespaces.add(attr_ns)
            continue

        if not stat.S_ISREG(est.st_mode) or not entry.name.endswith(".json"):
            tree_sha, obj_bytes, has_sym, sub_io_err = _compute_tree_manifest_with_io_state(ep)
            dec = "FAIL_CLOSED_BLOCK" if (has_sym or sub_io_err) else "FAIL_CLOSED_SKIP"
            rcode = "SYMLINK_DETECTED_FAIL_CLOSED" if has_sym else "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY"
            results.append(
                (
                    attr_ns,
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=attr_ns,
                        object_type="orphan",
                        raw_id=entry.name,
                        object_bytes=obj_bytes,
                        tree_sha=tree_sha,
                        decision=dec,
                        reason_code=rcode,
                    ),
                    True,
                )
            )
            ticket_namespaces.add(attr_ns)
            continue

        stem = entry.name[:-5]
        fsize = int(est.st_size)
        file_io_err = False
        try:
            fsha = _sha256_file_readonly(ep)
        except OSError:
            fsha = hashlib.sha256(b"").hexdigest()
            file_io_err = True

        record, rec_kind = _read_regular_json_dict(ep)
        if file_io_err or rec_kind == "io_error":
            results.append(
                (
                    attr_ns,
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=attr_ns,
                        object_type="upload_ticket",
                        raw_id=entry.name,
                        object_bytes=fsize,
                        tree_sha=fsha,
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    ),
                    True,
                )
            )
            ticket_namespaces.add(attr_ns)
            continue

        if record is None or not TICKET_STEM_RE.fullmatch(stem):
            results.append(
                (
                    attr_ns,
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=attr_ns,
                        object_type="upload_ticket",
                        raw_id=entry.name,
                        object_bytes=fsize,
                        tree_sha=fsha,
                        decision="FAIL_CLOSED_SKIP",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    ),
                    True,
                )
            )
            ticket_namespaces.add(attr_ns)
            continue

        # Strictly require an explicit, valid user_namespace string (zero fallback to "default").
        raw_tns = record.get("user_namespace")
        if (
            not isinstance(raw_tns, str)
            or raw_tns == ""
            or raw_tns in RESERVED_ROOT_NAMES
            or not USER_NAMESPACE_RE.fullmatch(raw_tns)
        ):
            results.append(
                (
                    attr_ns,
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=attr_ns,
                        object_type="upload_ticket",
                        raw_id=stem,
                        object_bytes=fsize,
                        tree_sha=fsha,
                        decision="FAIL_CLOSED_SKIP",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    ),
                    True,
                )
            )
            ticket_namespaces.add(attr_ns)
            continue

        tns = raw_tns
        exp_dt, anchor_field = _parse_ticket_expiration(record, eval_now_utc=eval_now_utc)
        if exp_dt is None:
            err_ns = target_namespace if (scope_mode == "single_namespace" and target_namespace) else tns
            results.append(
                (
                    err_ns,
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=err_ns,
                        object_type="upload_ticket",
                        raw_id=stem,
                        object_bytes=fsize,
                        tree_sha=fsha,
                        decision="FAIL_CLOSED_SKIP",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    ),
                    True,
                )
            )
            ticket_namespaces.add(err_ns)
            continue

        # Only when both ticket structure and explicit user_namespace are 100% valid may non-target tenants be ignored.
        if scope_mode == "single_namespace" and tns != target_namespace:
            continue

        ticket_namespaces.add(tns)

        overdue_delta = (eval_now_utc - exp_dt).total_seconds()
        if overdue_delta > 0.0:
            decision = "WOULD_EVICT_TTL"
            reason_code = "EXPIRED_UPLOAD_TICKET_ORPHAN"
            state_label = "expired_unconsumed"
            age_val: int | float = _format_age(overdue_delta)
        else:
            decision = "KEEP_WITHIN_TTL"
            reason_code = "WITHIN_4H_TERMINAL_TTL"
            state_label = "active"
            age_val = 0

        results.append(
            (
                tns,
                {
                    "tenant_hash": hash_tenant(salt, tns),
                    "object_hash": hash_object(salt, tns, "upload_ticket", stem),
                    "object_type": "upload_ticket",
                    "state": state_label,
                    "handback_state": "not_applicable",
                    "anchor_field_used": anchor_field,
                    "age_seconds": age_val,
                    "referenced_by_protected_run_count": 0,
                    "quota_rank_in_deletable_pool": None,
                    "object_bytes": fsize,
                    "tree_manifest_sha256": fsha,
                    "estimated_reclaim_utc": _format_utc_z(exp_dt),
                    "decision": decision,
                    "reason_code": reason_code,
                },
                False,
            )
        )

    return results, ticket_namespaces


def _scan_namespace_readonly(
    runs_root: Path,
    namespace: str,
    *,
    eval_now_utc: datetime,
    salt: str,
    env: dict[str, str] | None,
    terminal_ttl_seconds: int = TERMINAL_TTL_SECONDS,
    pending_ack_protect_seconds: int = PENDING_ACK_PROTECT_SECONDS,
    hard_ceiling_seconds: int = HARD_CEILING_SECONDS,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    """Read-only evaluation of one namespace with per-segment ``os.lstat`` before descending into any child."""
    anomaly_entries: list[dict[str, Any]] = []
    orphan_count = 0
    cross_tenant_count = 0

    can_scan_runs = False
    can_scan_sessions = False
    runs_parent: Path = runs_root
    sessions_parent: Path = runs_root / "sessions"
    skip_in_runs: frozenset[str] = frozenset()

    if namespace == "default":
        runs_parent = runs_root
        sessions_parent = runs_root / "sessions"
        skip_in_runs = RESERVED_ROOT_NAMES
        can_scan_runs = True
        can_scan_sessions = True
    else:
        # Step 1: os.lstat(runs_root / "users") BEFORE touching users/<namespace>.
        users_dir = runs_root / "users"
        u_st, u_io_err = _safe_lstat_optional(users_dir)
        if u_io_err:
            orphan_count += 1
            anomaly_entries.append(
                _make_anomaly_entry(
                    salt=salt,
                    namespace=namespace,
                    object_type="orphan",
                    raw_id="users_container_io_error",
                    object_bytes=0,
                    tree_sha=hashlib.sha256(b"").hexdigest(),
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                )
            )
        elif u_st is None:
            # Optional users/ container has not been created yet on this readable volume.
            pass
        elif stat.S_ISLNK(u_st.st_mode):
            tsha, _, _ = compute_tree_manifest_sha256_readonly(users_dir)
            orphan_count += 1
            anomaly_entries.append(
                _make_anomaly_entry(
                    salt=salt,
                    namespace=namespace,
                    object_type="orphan",
                    raw_id="users_container_symlink",
                    object_bytes=0,
                    tree_sha=tsha,
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                )
            )
        elif not stat.S_ISDIR(u_st.st_mode):
            tsha, obytes, _ = compute_tree_manifest_sha256_readonly(users_dir)
            orphan_count += 1
            anomaly_entries.append(
                _make_anomaly_entry(
                    salt=salt,
                    namespace=namespace,
                    object_type="orphan",
                    raw_id="users_container_non_dir",
                    object_bytes=obytes,
                    tree_sha=tsha,
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                )
            )
        else:
            # Step 2: os.lstat(runs_root / "users" / namespace) BEFORE touching runs/ or sessions/.
            user_container = users_dir / namespace
            uc_st, uc_io_err = _safe_lstat_optional(user_container)
            if uc_io_err:
                orphan_count += 1
                anomaly_entries.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=namespace,
                        object_type="orphan",
                        raw_id="user_root_io_error",
                        object_bytes=0,
                        tree_sha=hashlib.sha256(b"").hexdigest(),
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    )
                )
            elif uc_st is None:
                pass
            elif stat.S_ISLNK(uc_st.st_mode):
                tsha, _, _ = compute_tree_manifest_sha256_readonly(user_container)
                orphan_count += 1
                anomaly_entries.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=namespace,
                        object_type="orphan",
                        raw_id="user_root_symlink",
                        object_bytes=0,
                        tree_sha=tsha,
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                    )
                )
            elif not stat.S_ISDIR(uc_st.st_mode):
                tsha, obytes, _ = compute_tree_manifest_sha256_readonly(user_container)
                orphan_count += 1
                anomaly_entries.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=namespace,
                        object_type="orphan",
                        raw_id="user_root_non_dir",
                        object_bytes=obytes,
                        tree_sha=tsha,
                        decision="FAIL_CLOSED_SKIP",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    )
                )
            else:
                runs_parent = user_container / "runs"
                sessions_parent = user_container / "sessions"
                can_scan_runs = True
                can_scan_sessions = True
                try:
                    with os.scandir(user_container) as uc_it:
                        uc_children = sorted(list(uc_it), key=lambda e: e.name)
                except OSError:
                    uc_children = []
                    orphan_count += 1
                    anomaly_entries.append(
                        _make_anomaly_entry(
                            salt=salt,
                            namespace=namespace,
                            object_type="orphan",
                            raw_id="user_root_scandir_error",
                            object_bytes=0,
                            tree_sha=hashlib.sha256(b"").hexdigest(),
                            decision="FAIL_CLOSED_BLOCK",
                            reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                        )
                    )
                for uc_entry in uc_children:
                    if uc_entry.name in ("runs", "sessions"):
                        continue
                    ep = Path(uc_entry.path)
                    est, e_io_err = _safe_lstat_optional(ep)
                    if e_io_err or est is None:
                        orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type="orphan",
                                raw_id=f"user_child:{uc_entry.name}",
                                object_bytes=0,
                                tree_sha=hashlib.sha256(b"").hexdigest(),
                                decision="FAIL_CLOSED_BLOCK",
                                reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                            )
                        )
                        continue
                    tsha, obytes, has_sym, sub_io = _compute_tree_manifest_with_io_state(ep)
                    if stat.S_ISLNK(est.st_mode) or has_sym:
                        orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type="orphan",
                                raw_id=f"user_child:{uc_entry.name}",
                                object_bytes=0,
                                tree_sha=tsha,
                                decision="FAIL_CLOSED_BLOCK",
                                reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                            )
                        )
                    else:
                        orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type="orphan",
                                raw_id=f"user_child:{uc_entry.name}",
                                object_bytes=obytes,
                                tree_sha=tsha,
                                decision="FAIL_CLOSED_BLOCK" if sub_io else "FAIL_CLOSED_SKIP",
                                reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                            )
                        )

    run_wrappers: list[dict[str, Any]] = []
    if can_scan_runs:
        rp_st, rp_io_err = _safe_lstat_optional(runs_parent)
        if rp_io_err:
            orphan_count += 1
            anomaly_entries.append(
                _make_anomaly_entry(
                    salt=salt,
                    namespace=namespace,
                    object_type="run",
                    raw_id="runs_parent_io_error",
                    object_bytes=0,
                    tree_sha=hashlib.sha256(b"").hexdigest(),
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                )
            )
        elif rp_st is not None:
            if stat.S_ISLNK(rp_st.st_mode):
                tsha, _, _ = compute_tree_manifest_sha256_readonly(runs_parent)
                anomaly_entries.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=namespace,
                        object_type="run",
                        raw_id="runs_parent_symlink",
                        object_bytes=0,
                        tree_sha=tsha,
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                    )
                )
            elif not stat.S_ISDIR(rp_st.st_mode):
                tsha, obytes, _ = compute_tree_manifest_sha256_readonly(runs_parent)
                orphan_count += 1
                anomaly_entries.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=namespace,
                        object_type="orphan",
                        raw_id="runs_parent_non_dir",
                        object_bytes=obytes,
                        tree_sha=tsha,
                        decision="FAIL_CLOSED_SKIP",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    )
                )
            else:
                try:
                    with os.scandir(runs_parent) as rp_it:
                        rp_entries = sorted(list(rp_it), key=lambda e: e.name)
                except OSError:
                    rp_entries = []
                    orphan_count += 1
                    anomaly_entries.append(
                        _make_anomaly_entry(
                            salt=salt,
                            namespace=namespace,
                            object_type="run",
                            raw_id="runs_parent_scandir_error",
                            object_bytes=0,
                            tree_sha=hashlib.sha256(b"").hexdigest(),
                            decision="FAIL_CLOSED_BLOCK",
                            reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                        )
                    )
                for entry in rp_entries:
                    if entry.name in skip_in_runs:
                        continue
                    ep = Path(entry.path)
                    est, e_io_err = _safe_lstat_optional(ep)
                    if e_io_err or est is None:
                        orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type="orphan",
                                raw_id=entry.name,
                                object_bytes=0,
                                tree_sha=hashlib.sha256(b"").hexdigest(),
                                decision="FAIL_CLOSED_BLOCK",
                                reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                            )
                        )
                        continue
                    if stat.S_ISLNK(est.st_mode):
                        tsha, _, _ = compute_tree_manifest_sha256_readonly(ep)
                        obj_type = "run" if RUN_ID_RE.fullmatch(entry.name) else "orphan"
                        if obj_type == "orphan":
                            orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type=obj_type,
                                raw_id=entry.name,
                                object_bytes=0,
                                tree_sha=tsha,
                                decision="FAIL_CLOSED_BLOCK",
                                reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                            )
                        )
                        continue
                    if not stat.S_ISDIR(est.st_mode) or not RUN_ID_RE.fullmatch(entry.name):
                        tsha, obytes, has_sym, sub_io = _compute_tree_manifest_with_io_state(ep)
                        orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type="orphan",
                                raw_id=entry.name,
                                object_bytes=obytes,
                                tree_sha=tsha,
                                decision="FAIL_CLOSED_BLOCK" if (has_sym or sub_io) else "FAIL_CLOSED_SKIP",
                                reason_code="SYMLINK_DETECTED_FAIL_CLOSED" if has_sym else "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                            )
                        )
                        continue
                    run_wrappers.append(
                        _evaluate_single_run(
                            ep,
                            entry.name,
                            namespace,
                            eval_now_utc=eval_now_utc,
                            salt=salt,
                            env=env,
                            terminal_ttl_seconds=terminal_ttl_seconds,
                            pending_ack_protect_seconds=pending_ack_protect_seconds,
                            hard_ceiling_seconds=hard_ceiling_seconds,
                        )
                    )

    protected_run_ids: set[str] = set()
    protected_runs_referencing_sid: dict[str, set[str]] = {}
    terminal_run_finished_by_id: dict[str, datetime] = {}
    terminal_runs_referencing_sid: dict[str, list[datetime]] = {}

    for rw in run_wrappers:
        rid = rw["_raw_id"]
        sid = rw["_session_id"]
        entry_obj = rw["entry"]
        if rw["_is_cross_tenant"]:
            cross_tenant_count += 1
        if entry_obj["decision"] == "KEEP_PROTECTED":
            protected_run_ids.add(rid)
            if sid is not None:
                protected_runs_referencing_sid.setdefault(sid, set()).add(rid)
        elif not rw["_is_anomaly"] and entry_obj["state"] in TERMINAL_STATES and rw["_anchor_dt"] is not None:
            terminal_run_finished_by_id[rid] = rw["_anchor_dt"]
            if sid is not None:
                terminal_runs_referencing_sid.setdefault(sid, []).append(rw["_anchor_dt"])

    sess_wrappers: list[dict[str, Any]] = []
    if can_scan_sessions:
        sp_st, sp_io_err = _safe_lstat_optional(sessions_parent)
        if sp_io_err:
            orphan_count += 1
            anomaly_entries.append(
                _make_anomaly_entry(
                    salt=salt,
                    namespace=namespace,
                    object_type="session",
                    raw_id="sessions_parent_io_error",
                    object_bytes=0,
                    tree_sha=hashlib.sha256(b"").hexdigest(),
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                )
            )
        elif sp_st is not None:
            if stat.S_ISLNK(sp_st.st_mode):
                tsha, _, _ = compute_tree_manifest_sha256_readonly(sessions_parent)
                anomaly_entries.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=namespace,
                        object_type="session",
                        raw_id="sessions_parent_symlink",
                        object_bytes=0,
                        tree_sha=tsha,
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                    )
                )
            elif not stat.S_ISDIR(sp_st.st_mode):
                tsha, obytes, _ = compute_tree_manifest_sha256_readonly(sessions_parent)
                orphan_count += 1
                anomaly_entries.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace=namespace,
                        object_type="orphan",
                        raw_id="sessions_parent_non_dir",
                        object_bytes=obytes,
                        tree_sha=tsha,
                        decision="FAIL_CLOSED_SKIP",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    )
                )
            else:
                try:
                    with os.scandir(sessions_parent) as sp_it:
                        sp_entries = sorted(list(sp_it), key=lambda e: e.name)
                except OSError:
                    sp_entries = []
                    orphan_count += 1
                    anomaly_entries.append(
                        _make_anomaly_entry(
                            salt=salt,
                            namespace=namespace,
                            object_type="session",
                            raw_id="sessions_parent_scandir_error",
                            object_bytes=0,
                            tree_sha=hashlib.sha256(b"").hexdigest(),
                            decision="FAIL_CLOSED_BLOCK",
                            reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                        )
                    )
                for entry in sp_entries:
                    ep = Path(entry.path)
                    est, e_io_err = _safe_lstat_optional(ep)
                    if e_io_err or est is None:
                        orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type="orphan",
                                raw_id=entry.name,
                                object_bytes=0,
                                tree_sha=hashlib.sha256(b"").hexdigest(),
                                decision="FAIL_CLOSED_BLOCK",
                                reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                            )
                        )
                        continue
                    if stat.S_ISLNK(est.st_mode):
                        tsha, _, _ = compute_tree_manifest_sha256_readonly(ep)
                        obj_type = "session" if SESSION_ID_RE.fullmatch(entry.name) else "orphan"
                        if obj_type == "orphan":
                            orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type=obj_type,
                                raw_id=entry.name,
                                object_bytes=0,
                                tree_sha=tsha,
                                decision="FAIL_CLOSED_BLOCK",
                                reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                            )
                        )
                        continue
                    if not stat.S_ISDIR(est.st_mode) or not SESSION_ID_RE.fullmatch(entry.name):
                        tsha, obytes, has_sym, sub_io = _compute_tree_manifest_with_io_state(ep)
                        orphan_count += 1
                        anomaly_entries.append(
                            _make_anomaly_entry(
                                salt=salt,
                                namespace=namespace,
                                object_type="orphan",
                                raw_id=entry.name,
                                object_bytes=obytes,
                                tree_sha=tsha,
                                decision="FAIL_CLOSED_BLOCK" if (has_sym or sub_io) else "FAIL_CLOSED_SKIP",
                                reason_code="SYMLINK_DETECTED_FAIL_CLOSED" if has_sym else "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                            )
                        )
                        continue
                    sw = _evaluate_single_session(
                        ep,
                        entry.name,
                        namespace,
                        eval_now_utc=eval_now_utc,
                        salt=salt,
                        protected_run_ids=protected_run_ids,
                        protected_runs_referencing_sid=protected_runs_referencing_sid,
                        terminal_run_finished_by_id=terminal_run_finished_by_id,
                        terminal_runs_referencing_sid=terminal_runs_referencing_sid,
                        terminal_ttl_seconds=terminal_ttl_seconds,
                        hard_ceiling_seconds=hard_ceiling_seconds,
                    )
                    if sw["_is_cross_tenant"]:
                        cross_tenant_count += 1
                    sess_wrappers.append(sw)

    # Assign deterministic deletable-pool ranks and apply per-tenant soft quotas (100 runs / 60 sessions).
    deletable_runs = [
        rw
        for rw in run_wrappers
        if rw["entry"]["decision"] in ("WOULD_FORCE_EVICT_24H", "WOULD_EVICT_TTL", "KEEP_WITHIN_TTL")
        and rw["_anchor_dt"] is not None
    ]
    deletable_runs.sort(key=lambda rw: (rw["_anchor_dt"], rw["_raw_id"]))
    for rank_idx, rw in enumerate(deletable_runs, start=1):
        rw["entry"]["quota_rank_in_deletable_pool"] = rank_idx

    surviving_runs = [rw for rw in run_wrappers if rw["entry"]["decision"] not in EVICTION_DECISIONS]
    if len(surviving_runs) > SOFT_MAX_RUNS_PER_USER:
        excess_runs = len(surviving_runs) - SOFT_MAX_RUNS_PER_USER
        soft_run_candidates = [
            rw
            for rw in deletable_runs
            if rw["entry"]["decision"] == "KEEP_WITHIN_TTL"
            and rw["entry"]["handback_state"] != "pending_ack"
        ]
        for rw in soft_run_candidates[:excess_runs]:
            rw["entry"]["decision"] = "WOULD_EVICT_SOFT_QUOTA"
            rw["entry"]["reason_code"] = "SOFT_QUOTA_EVICTABLE_OLDEST"
            rw["entry"]["estimated_reclaim_utc"] = _format_utc_z(eval_now_utc)

    deletable_sessions = [
        sw
        for sw in sess_wrappers
        if sw["entry"]["decision"] in ("WOULD_FORCE_EVICT_24H", "WOULD_EVICT_TTL", "KEEP_WITHIN_TTL")
        and sw["_anchor_dt"] is not None
    ]
    deletable_sessions.sort(key=lambda sw: (sw["_anchor_dt"], sw["_raw_id"]))
    for rank_idx, sw in enumerate(deletable_sessions, start=1):
        sw["entry"]["quota_rank_in_deletable_pool"] = rank_idx

    surviving_sessions = [sw for sw in sess_wrappers if sw["entry"]["decision"] not in EVICTION_DECISIONS]
    if len(surviving_sessions) > SOFT_MAX_SESSIONS_PER_USER:
        excess_sessions = len(surviving_sessions) - SOFT_MAX_SESSIONS_PER_USER
        soft_sess_candidates = [sw for sw in deletable_sessions if sw["entry"]["decision"] == "KEEP_WITHIN_TTL"]
        for sw in soft_sess_candidates[:excess_sessions]:
            sw["entry"]["decision"] = "WOULD_EVICT_SOFT_QUOTA"
            sw["entry"]["reason_code"] = "SOFT_QUOTA_EVICTABLE_OLDEST"
            sw["entry"]["estimated_reclaim_utc"] = _format_utc_z(eval_now_utc)

    ns_run_entries = [rw["entry"] for rw in run_wrappers] + [
        ae for ae in anomaly_entries if ae["object_type"] == "run"
    ]
    ns_sess_entries = [sw["entry"] for sw in sess_wrappers] + [
        ae for ae in anomaly_entries if ae["object_type"] == "session"
    ]
    ns_orphan_entries = [ae for ae in anomaly_entries if ae["object_type"] == "orphan"]

    runs_protected = sum(1 for e in ns_run_entries if e["decision"] == "KEEP_PROTECTED")
    runs_would_evict = sum(1 for e in ns_run_entries if e["decision"] in EVICTION_DECISIONS)
    sessions_protected = sum(
        1
        for e in ns_sess_entries
        if e["decision"] == "KEEP_PROTECTED" or int(e.get("referenced_by_protected_run_count") or 0) > 0
    )
    sessions_would_evict = sum(1 for e in ns_sess_entries if e["decision"] in EVICTION_DECISIONS)

    ns_anomalies = (
        sum(1 for rw in run_wrappers if rw["_is_anomaly"])
        + sum(1 for sw in sess_wrappers if sw["_is_anomaly"])
        + len(anomaly_entries)
    )

    ns_summary = {
        "tenant_hash": hash_tenant(salt, namespace),
        "runs_total": len(ns_run_entries),
        "runs_protected": runs_protected,
        "runs_would_evict": runs_would_evict,
        "sessions_total": len(ns_sess_entries),
        "sessions_protected": sessions_protected,
        "sessions_would_evict": sessions_would_evict,
        "protected_runs_at_or_above_hard_cap": runs_protected >= HARD_PROTECTED_MAX_RUNS_PER_USER,
        "protected_sessions_at_or_above_hard_cap": sessions_protected >= HARD_PROTECTED_MAX_SESSIONS_PER_USER,
        "fail_closed_anomalies": ns_anomalies,
    }

    all_ns_entries = ns_run_entries + ns_sess_entries + ns_orphan_entries
    counters = {
        "orphan_count": orphan_count,
        "cross_tenant_count": cross_tenant_count,
    }
    return ns_summary, all_ns_entries, counters


def _discover_namespaces_readonly(
    runs_root: Path,
    *,
    ticket_namespaces: set[str],
    salt: str,
) -> tuple[list[str], list[dict[str, Any]], int]:
    """Discover active namespaces under ``--all-namespaces`` without creating any directories or masking I/O errors."""
    extra_root_anomalies: list[dict[str, Any]] = []
    extra_orphans = 0

    default_has_activity = "default" in ticket_namespaces
    try:
        with os.scandir(runs_root) as it:
            root_entries = sorted(list(it), key=lambda e: e.name)
    except OSError:
        root_entries = []
        extra_orphans += 1
        extra_root_anomalies.append(
            _make_anomaly_entry(
                salt=salt,
                namespace="default",
                object_type="orphan",
                raw_id="runs_root_scandir_error",
                object_bytes=0,
                tree_sha=hashlib.sha256(b"").hexdigest(),
                decision="FAIL_CLOSED_BLOCK",
                reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
            )
        )

    for entry in root_entries:
        if entry.name == "_audit":
            ep = Path(entry.path)
            est, e_io_err = _safe_lstat_optional(ep)
            if e_io_err or est is None:
                extra_orphans += 1
                extra_root_anomalies.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace="default",
                        object_type="orphan",
                        raw_id="_audit_io_error",
                        object_bytes=0,
                        tree_sha=hashlib.sha256(b"").hexdigest(),
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    )
                )
                default_has_activity = True
                continue
            tsha, _ob, sub_sym, sub_io = _compute_tree_manifest_with_io_state(ep)
            if stat.S_ISLNK(est.st_mode) or sub_sym:
                extra_orphans += 1
                extra_root_anomalies.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace="default",
                        object_type="orphan",
                        raw_id="_audit",
                        object_bytes=0,
                        tree_sha=tsha,
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                    )
                )
                default_has_activity = True
            elif sub_io:
                extra_orphans += 1
                extra_root_anomalies.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace="default",
                        object_type="orphan",
                        raw_id="_audit_unreadable",
                        object_bytes=0,
                        tree_sha=tsha,
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    )
                )
                default_has_activity = True
            continue
        if entry.name in ("users", "upload_tickets"):
            continue
        if entry.name == "sessions":
            sp = Path(entry.path)
            sst, s_io_err = _safe_lstat_optional(sp)
            if s_io_err or sst is None or stat.S_ISLNK(sst.st_mode) or not stat.S_ISDIR(sst.st_mode):
                default_has_activity = True
            else:
                try:
                    with os.scandir(sp) as s_it:
                        if any(True for _ in s_it):
                            default_has_activity = True
                except OSError:
                    # Activate default scan so _scan_namespace_readonly emits the sessions_parent_scandir_error anomaly.
                    default_has_activity = True
            continue
        default_has_activity = True

    named_namespaces: set[str] = {ns for ns in ticket_namespaces if ns != "default"}
    users_dir = runs_root / "users"
    ust, u_io_err = _safe_lstat_optional(users_dir)
    if u_io_err:
        extra_orphans += 1
        extra_root_anomalies.append(
            _make_anomaly_entry(
                salt=salt,
                namespace="default",
                object_type="orphan",
                raw_id="users_io_error",
                object_bytes=0,
                tree_sha=hashlib.sha256(b"").hexdigest(),
                decision="FAIL_CLOSED_BLOCK",
                reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
            )
        )
    elif ust is not None:
        if stat.S_ISLNK(ust.st_mode):
            tsha, _, _ = compute_tree_manifest_sha256_readonly(users_dir)
            extra_orphans += 1
            extra_root_anomalies.append(
                _make_anomaly_entry(
                    salt=salt,
                    namespace="default",
                    object_type="orphan",
                    raw_id="users",
                    object_bytes=0,
                    tree_sha=tsha,
                    decision="FAIL_CLOSED_BLOCK",
                    reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                )
            )
        elif not stat.S_ISDIR(ust.st_mode):
            tsha, obytes, _ = compute_tree_manifest_sha256_readonly(users_dir)
            extra_orphans += 1
            extra_root_anomalies.append(
                _make_anomaly_entry(
                    salt=salt,
                    namespace="default",
                    object_type="orphan",
                    raw_id="users",
                    object_bytes=obytes,
                    tree_sha=tsha,
                    decision="FAIL_CLOSED_SKIP",
                    reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                )
            )
        else:
            try:
                with os.scandir(users_dir) as u_it:
                    u_entries = sorted(list(u_it), key=lambda e: e.name)
            except OSError:
                u_entries = []
                extra_orphans += 1
                extra_root_anomalies.append(
                    _make_anomaly_entry(
                        salt=salt,
                        namespace="default",
                        object_type="orphan",
                        raw_id="users_scandir_error",
                        object_bytes=0,
                        tree_sha=hashlib.sha256(b"").hexdigest(),
                        decision="FAIL_CLOSED_BLOCK",
                        reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                    )
                )
            for child in u_entries:
                cp = Path(child.path)
                cst, c_io_err = _safe_lstat_optional(cp)
                if c_io_err or cst is None:
                    extra_orphans += 1
                    extra_root_anomalies.append(
                        _make_anomaly_entry(
                            salt=salt,
                            namespace="default",
                            object_type="orphan",
                            raw_id=f"users_child:{child.name}",
                            object_bytes=0,
                            tree_sha=hashlib.sha256(b"").hexdigest(),
                            decision="FAIL_CLOSED_BLOCK",
                            reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                        )
                    )
                    continue
                if stat.S_ISLNK(cst.st_mode):
                    tsha, _, _ = compute_tree_manifest_sha256_readonly(cp)
                    extra_orphans += 1
                    extra_root_anomalies.append(
                        _make_anomaly_entry(
                            salt=salt,
                            namespace="default",
                            object_type="orphan",
                            raw_id=f"users_child:{child.name}",
                            object_bytes=0,
                            tree_sha=tsha,
                            decision="FAIL_CLOSED_BLOCK",
                            reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
                        )
                    )
                    continue
                if (
                    not stat.S_ISDIR(cst.st_mode)
                    or child.name in RESERVED_ROOT_NAMES
                    or not USER_NAMESPACE_RE.fullmatch(child.name)
                ):
                    tsha, obytes, has_sym, sub_io = _compute_tree_manifest_with_io_state(cp)
                    extra_orphans += 1
                    extra_root_anomalies.append(
                        _make_anomaly_entry(
                            salt=salt,
                            namespace="default",
                            object_type="orphan",
                            raw_id=f"users_child:{child.name}",
                            object_bytes=obytes,
                            tree_sha=tsha,
                            decision="FAIL_CLOSED_BLOCK" if (has_sym or sub_io) else "FAIL_CLOSED_SKIP",
                            reason_code="SYMLINK_DETECTED_FAIL_CLOSED" if has_sym else "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
                        )
                    )
                    continue
                named_namespaces.add(child.name)

    ordered: list[str] = []
    if default_has_activity:
        ordered.append("default")
    ordered.extend(sorted(named_namespaces))
    return ordered, extra_root_anomalies, extra_orphans


def _assert_report_zero_pii_and_zero_paths(serialized_utf8: bytes) -> None:
    """Hard output invariant: report JSON must contain zero '/' path separators and zero 'SYN-' tokens."""
    if b"/" in serialized_utf8 or b"SYN-" in serialized_utf8:
        _raise_contract_error("ZERO_PII_REPORT_VIOLATION")


@_guard_public_api_zero_leak
def serialize_dryrun_report(report: dict[str, Any]) -> bytes:
    """Serialize an ``emulatrx-retention-dryrun-report-v1`` dictionary and assert Zero-PII / Zero-path rules."""
    encoded = (json.dumps(report, ensure_ascii=False, sort_keys=False, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    _assert_report_zero_pii_and_zero_paths(encoded)
    return encoded


@_guard_public_api_zero_leak
def evaluate_retention_dryrun(
    runs_dir: str | Path | None = None,
    *,
    namespace: str | None = None,
    all_namespaces: bool = False,
    now_utc: datetime | str | None = None,
    audit_salt_file: str | Path | None = None,
    retention_seconds: int | None = None,
    hard_ceiling_seconds: int | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run a strictly read-only, zero-write retention dry-run evaluation (standalone fallback 14400s)."""
    src = env if env is not None else os.environ

    synth_invalid = False
    synth_only = False
    startup_purge_off = True
    try:
        validate_synthetic_instance_env(env=src)
        synth_only = is_synthetic_instance_only(env=src)
        startup_purge_off = is_startup_purge_disabled(env=src)
    except RuntimeError:
        synth_invalid = True
    if synth_invalid:
        _raise_contract_error("SYNTHETIC_ISOLATION_VIOLATION")

    has_ns = namespace is not None
    if (has_ns and all_namespaces) or (not has_ns and not all_namespaces):
        _raise_contract_error("INVALID_USER_NAMESPACE")

    validated_ns: str | None = None
    if has_ns:
        validated_ns = validate_strict_cli_namespace(namespace, synthetic_only=synth_only)
        scope_mode = "single_namespace"
    else:
        scope_mode = "all_namespaces"

    eff_ttl, eff_pending_ack, eff_hard_ceiling = resolve_retention_window_parameters(
        retention_seconds,
        hard_ceiling_seconds,
        default_retention_seconds=DEFAULT_RETENTION_SECONDS,
        env=src,
    )
    eval_dt, clock_source = _resolve_now_utc(now_utc)
    validated_runs_root = validate_runs_dir_readonly(runs_dir, env=src)
    salt, salt_mode, salt_fp = resolve_audit_salt(audit_salt_file=audit_salt_file, env=src)
    paused, pause_invalid_fail_closed, pause_reasons = resolve_retention_pause_state(env=src)

    root_tree_sha, _total_root_bytes, root_has_sym, root_has_io_err = _compute_tree_manifest_with_io_state(
        validated_runs_root
    )

    policy_params = {
        "terminal_ttl_seconds": eff_ttl,
        "inflight_max_seconds": INFLIGHT_MAX_SECONDS,
        "pending_ack_protect_seconds": eff_pending_ack,
        "hard_ceiling_seconds": eff_hard_ceiling,
        "soft_max_runs_per_user": SOFT_MAX_RUNS_PER_USER,
        "soft_max_sessions_per_user": SOFT_MAX_SESSIONS_PER_USER,
        "hard_protected_max_runs_per_user": HARD_PROTECTED_MAX_RUNS_PER_USER,
        "hard_protected_max_sessions_per_user": HARD_PROTECTED_MAX_SESSIONS_PER_USER,
        "max_clock_skew_seconds": MAX_CLOCK_SKEW_SECONDS,
    }

    if paused:
        verdict = "FAIL_CLOSED_BLOCKED" if pause_invalid_fail_closed else "PAUSED"
        report = {
            "schema_version": SCHEMA_VERSION,
            "policy_version": POLICY_VERSION,
            "mode": MODE_DRY_RUN_ZERO_WRITE,
            "status": "paused",
            "evaluated_at_utc": _format_utc_z(eval_dt),
            "clock_source": clock_source,
            "scope_mode": scope_mode,
            "retention_paused": True,
            "startup_purge_disabled": startup_purge_off,
            "synthetic_instance_only": synth_only,
            "salt_mode": salt_mode,
            "salt_fingerprint_sha256": salt_fp,
            "runs_root_tree_manifest_sha256": root_tree_sha,
            "gate_verdict": verdict,
            "blocking_reasons": pause_reasons or ["RETENTION_PAUSED"],
            "policy_parameters": policy_params,
            "summary": {
                "namespaces_scanned": 0,
                "runs_scanned": 0,
                "sessions_scanned": 0,
                "orphan_entries_scanned": 0,
                "keep_protected_count": 0,
                "keep_within_ttl_count": 0,
                "would_mark_interrupted_count": 0,
                "would_evict_ttl_count": 0,
                "would_evict_soft_quota_count": 0,
                "would_force_evict_24h_count": 0,
                "would_reclaim_bytes": 0,
                "fail_closed_anomalies": 1 if pause_invalid_fail_closed else 0,
                "cross_tenant_candidates": 0,
                "protected_eviction_candidates": 0,
                "quota_exhausted_protected_namespaces": 0,
                "actual_deleted_count": 0,
                "actual_bytes_written_to_runs_dir": 0,
            },
            "namespace_summaries": [],
            "objects": [],
        }
        serialize_dryrun_report(report)
        return report

    ticket_items, ticket_namespaces = _scan_upload_tickets_readonly(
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

    namespace_summaries: list[dict[str, Any]] = []
    ns_summary_by_name: dict[str, dict[str, Any]] = {}
    all_objects: list[dict[str, Any]] = []
    total_orphans = extra_orphans
    total_cross_tenant = 0

    for ns in namespaces_to_scan:
        mid_paused, mid_invalid, mid_reasons = resolve_retention_pause_state(env=src)
        if mid_paused:
            mid_verdict = "FAIL_CLOSED_BLOCKED" if mid_invalid else "PAUSED"
            paused_report = {
                "schema_version": SCHEMA_VERSION,
                "policy_version": POLICY_VERSION,
                "mode": MODE_DRY_RUN_ZERO_WRITE,
                "status": "paused",
                "evaluated_at_utc": _format_utc_z(eval_dt),
                "clock_source": clock_source,
                "scope_mode": scope_mode,
                "retention_paused": True,
                "startup_purge_disabled": startup_purge_off,
                "synthetic_instance_only": synth_only,
                "salt_mode": salt_mode,
                "salt_fingerprint_sha256": salt_fp,
                "runs_root_tree_manifest_sha256": root_tree_sha,
                "gate_verdict": mid_verdict,
                "blocking_reasons": mid_reasons or ["RETENTION_PAUSED"],
                "policy_parameters": policy_params,
                "summary": {
                    "namespaces_scanned": 0,
                    "runs_scanned": 0,
                    "sessions_scanned": 0,
                    "orphan_entries_scanned": 0,
                    "keep_protected_count": 0,
                    "keep_within_ttl_count": 0,
                    "would_mark_interrupted_count": 0,
                    "would_evict_ttl_count": 0,
                    "would_evict_soft_quota_count": 0,
                    "would_force_evict_24h_count": 0,
                    "would_reclaim_bytes": 0,
                    "fail_closed_anomalies": 1 if mid_invalid else 0,
                    "cross_tenant_candidates": 0,
                    "protected_eviction_candidates": 0,
                    "quota_exhausted_protected_namespaces": 0,
                    "actual_deleted_count": 0,
                    "actual_bytes_written_to_runs_dir": 0,
                },
                "namespace_summaries": [],
                "objects": [],
            }
            serialize_dryrun_report(paused_report)
            return paused_report

        ns_sum, ns_objs, ns_counters = _scan_namespace_readonly(
            validated_runs_root,
            ns,
            eval_now_utc=eval_dt,
            salt=salt,
            env=src,
            terminal_ttl_seconds=eff_ttl,
            pending_ack_protect_seconds=eff_pending_ack,
            hard_ceiling_seconds=eff_hard_ceiling,
        )
        namespace_summaries.append(ns_sum)
        ns_summary_by_name[ns] = ns_sum
        all_objects.extend(ns_objs)
        total_orphans += ns_counters["orphan_count"]
        total_cross_tenant += ns_counters["cross_tenant_count"]

    if extra_root_anomalies:
        all_objects.extend(extra_root_anomalies)
        if "default" in ns_summary_by_name:
            ns_summary_by_name["default"]["fail_closed_anomalies"] += len(extra_root_anomalies)

    for t_ns, t_entry, t_is_anomaly in ticket_items:
        all_objects.append(t_entry)
        total_orphans += 1
        if t_is_anomaly and t_ns in ns_summary_by_name:
            ns_summary_by_name[t_ns]["fail_closed_anomalies"] += 1

    # Unconditionally consume root tree symlink and I/O flags so no symlink or unreadable path ever passes observation.
    fallback_attr_ns = validated_ns if (scope_mode == "single_namespace" and validated_ns) else "default"
    if root_has_sym and not any(o["reason_code"] == "SYMLINK_DETECTED_FAIL_CLOSED" for o in all_objects):
        sym_anom = _make_anomaly_entry(
            salt=salt,
            namespace=fallback_attr_ns,
            object_type="orphan",
            raw_id="volume_root_symlink_detected",
            object_bytes=0,
            tree_sha=root_tree_sha,
            decision="FAIL_CLOSED_BLOCK",
            reason_code="SYMLINK_DETECTED_FAIL_CLOSED",
        )
        all_objects.append(sym_anom)
        total_orphans += 1
        if fallback_attr_ns in ns_summary_by_name:
            ns_summary_by_name[fallback_attr_ns]["fail_closed_anomalies"] += 1

    if root_has_io_err and not any(
        o["decision"] == "FAIL_CLOSED_BLOCK" and o["reason_code"] == "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY"
        for o in all_objects
    ):
        io_anom = _make_anomaly_entry(
            salt=salt,
            namespace=fallback_attr_ns,
            object_type="orphan",
            raw_id="volume_root_io_error_detected",
            object_bytes=0,
            tree_sha=root_tree_sha,
            decision="FAIL_CLOSED_BLOCK",
            reason_code="UNEXPECTED_ROOT_OR_ORPHAN_ENTRY",
        )
        all_objects.append(io_anom)
        total_orphans += 1
        if fallback_attr_ns in ns_summary_by_name:
            ns_summary_by_name[fallback_attr_ns]["fail_closed_anomalies"] += 1

    # Verify strict single-namespace tenant-hash isolation invariant.
    if scope_mode == "single_namespace" and validated_ns is not None:
        expected_th = hash_tenant(salt, validated_ns)
        for obj in all_objects:
            if obj["tenant_hash"] != expected_th:
                total_cross_tenant += 1

    runs_scanned = sum(1 for o in all_objects if o["object_type"] == "run")
    sessions_scanned = sum(1 for o in all_objects if o["object_type"] == "session")
    keep_protected_count = sum(1 for o in all_objects if o["decision"] == "KEEP_PROTECTED")
    keep_within_ttl_count = sum(1 for o in all_objects if o["decision"] == "KEEP_WITHIN_TTL")
    would_mark_interrupted_count = sum(1 for o in all_objects if o["decision"] == "WOULD_MARK_INTERRUPTED")
    would_evict_ttl_count = sum(1 for o in all_objects if o["decision"] == "WOULD_EVICT_TTL")
    would_evict_soft_quota_count = sum(1 for o in all_objects if o["decision"] == "WOULD_EVICT_SOFT_QUOTA")
    would_force_evict_24h_count = sum(1 for o in all_objects if o["decision"] == "WOULD_FORCE_EVICT_24H")
    would_reclaim_bytes = sum(int(o["object_bytes"]) for o in all_objects if o["decision"] in EVICTION_DECISIONS)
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
        for ns_sum in namespace_summaries
        if ns_sum["protected_runs_at_or_above_hard_cap"] or ns_sum["protected_sessions_at_or_above_hard_cap"]
    )

    blocking_reasons: list[str] = []
    if fail_closed_anomalies > 0 or root_has_sym or root_has_io_err:
        blocking_reasons.append("FAIL_CLOSED_ANOMALIES_PRESENT")
    if total_cross_tenant > 0:
        blocking_reasons.append("CROSS_TENANT_CANDIDATES_DETECTED")
    if protected_eviction_candidates > 0:
        blocking_reasons.append("PROTECTED_EVICTION_CANDIDATES_DETECTED")

    gate_verdict = "FAIL_CLOSED_BLOCKED" if blocking_reasons else "PASS_READY_FOR_OBSERVATION"

    report = {
        "schema_version": SCHEMA_VERSION,
        "policy_version": POLICY_VERSION,
        "mode": MODE_DRY_RUN_ZERO_WRITE,
        "status": "ok",
        "evaluated_at_utc": _format_utc_z(eval_dt),
        "clock_source": clock_source,
        "scope_mode": scope_mode,
        "retention_paused": False,
        "startup_purge_disabled": startup_purge_off,
        "synthetic_instance_only": synth_only,
        "salt_mode": salt_mode,
        "salt_fingerprint_sha256": salt_fp,
        "runs_root_tree_manifest_sha256": root_tree_sha,
        "gate_verdict": gate_verdict,
        "blocking_reasons": blocking_reasons,
        "policy_parameters": policy_params,
        "summary": {
            "namespaces_scanned": len(namespaces_to_scan),
            "runs_scanned": runs_scanned,
            "sessions_scanned": sessions_scanned,
            "orphan_entries_scanned": total_orphans,
            "keep_protected_count": keep_protected_count,
            "keep_within_ttl_count": keep_within_ttl_count,
            "would_mark_interrupted_count": would_mark_interrupted_count,
            "would_evict_ttl_count": would_evict_ttl_count,
            "would_evict_soft_quota_count": would_evict_soft_quota_count,
            "would_force_evict_24h_count": would_force_evict_24h_count,
            "would_reclaim_bytes": would_reclaim_bytes,
            "fail_closed_anomalies": fail_closed_anomalies,
            "cross_tenant_candidates": total_cross_tenant,
            "protected_eviction_candidates": protected_eviction_candidates,
            "quota_exhausted_protected_namespaces": quota_exhausted_protected_namespaces,
            "actual_deleted_count": 0,
            "actual_bytes_written_to_runs_dir": 0,
        },
        "namespace_summaries": namespace_summaries,
        "objects": all_objects,
    }
    serialize_dryrun_report(report)
    return report


def _emit_static_blocked_stderr(error_code: str) -> None:
    static_code = error_code if error_code in STATIC_ERROR_DETAILS else "INTERNAL_DRYRUN_ERROR"
    payload = {
        "status": "blocked",
        "error_code": static_code,
        "detail": STATIC_ERROR_DETAILS[static_code],
    }
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _assert_report_zero_pii_and_zero_paths(encoded)
    sys.stderr.write(encoded.decode("utf-8") + "\n")
    sys.stderr.flush()


class _ContractArgumentParser(argparse.ArgumentParser):
    def error(self, _message: str) -> NoReturn:
        _emit_static_blocked_stderr("INVALID_CLI_ARGUMENTS")
        raise SystemExit(2)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = _ContractArgumentParser(
        prog="retention_dryrun",
        description=(
            "Zero-write, read-only 4-hour retention dry-run evaluator (EmulatRx-M1b Slice 1). "
            "Physical deletions (--apply) are strictly disabled in Slice 1."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Required in Slice 1: execute zero-write read-only retention evaluation.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Disabled in Slice 1: always rejected with exit code 2 (APPLY_MODE_NOT_ENABLED_IN_SLICE1).",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Runs data volume root (defaults to EMULATRX_RUNS_DIR).",
    )
    parser.add_argument(
        "--namespace",
        default=None,
        help="Scan a single strict user namespace (mutually exclusive with --all-namespaces).",
    )
    parser.add_argument(
        "--all-namespaces",
        action="store_true",
        help="Scan default and all valid named user namespaces (mutually exclusive with --namespace).",
    )
    parser.add_argument(
        "--now-utc",
        default=None,
        help="Optional deterministic ISO-8601 UTC clock override for synthetic dry-run replay.",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Optional out-of-volume non-existing destination file created exclusively with mode 0600.",
    )
    parser.add_argument(
        "--audit-salt-file",
        default=None,
        help="Optional mode 0400 or 0600 audit salt file (defaults to EMULATRX_AUDIT_SALT_FILE or ephemeral salt).",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    env: dict[str, str] | None = None,
) -> int:
    src = env if env is not None else os.environ
    parser = build_arg_parser()
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if args.apply or not args.dry_run:
            _raise_contract_error("APPLY_MODE_NOT_ENABLED_IN_SLICE1")

        validated_runs_dir = validate_runs_dir_readonly(args.runs_dir, env=src)
        validated_out_path: Path | None = None
        if args.report_out is not None:
            validated_out_path = validate_report_out_path(
                args.report_out,
                runs_dir=validated_runs_dir,
                env=src,
            )

        report = evaluate_retention_dryrun(
            validated_runs_dir,
            namespace=args.namespace,
            all_namespaces=bool(args.all_namespaces),
            now_utc=args.now_utc,
            audit_salt_file=args.audit_salt_file,
            env=src,
        )
        payload_bytes = serialize_dryrun_report(report)
        if validated_out_path is not None:
            write_exclusive_0600_report(validated_out_path, payload_bytes, runs_dir=validated_runs_dir, env=src)
    except ContractError as exc:
        _emit_static_blocked_stderr(exc.code)
        return 2
    except Exception:
        _emit_static_blocked_stderr("INTERNAL_DRYRUN_ERROR")
        return 2

    sys.stdout.write(payload_bytes.decode("utf-8"))
    sys.stdout.flush()
    return 0


__all__ = [
    "ALLOWED_DECISIONS",
    "ALLOWED_REASON_CODES",
    "DEFAULT_RETENTION_SECONDS",
    "EVICTION_DECISIONS",
    "HARD_CEILING_SECONDS",
    "HARD_PROTECTED_MAX_RUNS_PER_USER",
    "HARD_PROTECTED_MAX_SESSIONS_PER_USER",
    "INFLIGHT_MAX_SECONDS",
    "MAX_CLOCK_SKEW_SECONDS",
    "MODE_DRY_RUN_ZERO_WRITE",
    "PENDING_ACK_PROTECT_SECONDS",
    "POLICY_VERSION",
    "RESERVED_ROOT_NAMES",
    "RetentionDryRunError",
    "SCHEMA_VERSION",
    "SOFT_MAX_RUNS_PER_USER",
    "SOFT_MAX_SESSIONS_PER_USER",
    "STATIC_ERROR_DETAILS",
    "TERMINAL_TTL_SECONDS",
    "build_arg_parser",
    "compute_scope_a_handback_state_readonly",
    "compute_tree_manifest_sha256_readonly",
    "evaluate_retention_dryrun",
    "hash_object",
    "hash_tenant",
    "is_retention_paused",
    "main",
    "parse_strict_utc_iso",
    "resolve_audit_salt",
    "resolve_retention_pause_state",
    "resolve_retention_window_parameters",
    "serialize_dryrun_report",
    "validate_report_out_path",
    "validate_runs_dir_readonly",
    "validate_strict_cli_namespace",
    "write_dryrun_report_exclusive",
    "write_exclusive_0600_report",
]


if __name__ == "__main__":
    sys.exit(main())
