"""Server-side pure synthetic instance isolation, legacy-root disjointness, and read-only volume verification."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re

from emulatrx_tte._common import (
    ContractError,
    is_blank_or_synthetic_volume_required,
    is_startup_purge_disabled,
    is_synthetic_instance_only,
    parse_strict_bool_env,
    sha256_file,
    validate_synthetic_instance_env,
)
from emulatrx_tte.sample_cohorts import (
    SAMPLE_COHORT_SPECS,
    SAMPLE_ID_ALIASES,
    builtin_syn_sample_digests,
)

ALWAYS_FORBIDDEN_LEGACY_ROOTS = ("/opt/emulatrx-preview",)
RUN_ID_RE = re.compile(r"[0-9a-f]{32}\Z")
SESSION_ID_RE = re.compile(r"[0-9a-f]{32}\Z")
_ALLOWED_SESSION_TOP_FILES = frozenset(
    {
        "session_meta.json",
        "profile.json",
        "interpretation.json",
        "default_mapping.json",
        "forbidden_tokens.json",
    }
)
_ALLOWED_PURE_SYNTH_MODES = frozenset(
    {
        "synthetic_only",
        "simulated_cohort",
        "synthetic_benchmark",
    }
)


def forbidden_legacy_roots(env: dict[str, str] | None = None) -> list[str]:
    """Return non-removable ``/opt/emulatrx-preview`` plus ``EMULATRX_FORBIDDEN_LEGACY_ROOTS``."""
    src = env if env is not None else os.environ
    ordered: list[str] = list(ALWAYS_FORBIDDEN_LEGACY_ROOTS)
    extra = src.get("EMULATRX_FORBIDDEN_LEGACY_ROOTS", "")
    for item in extra.split(os.pathsep):
        cleaned = item.strip()
        if cleaned and cleaned not in ordered:
            ordered.append(cleaned)
    return ordered


def _expanded_candidate_paths(raw_str: str) -> set[Path]:
    """Collect lexical, intermediate-symlink-mapped, and resolved representations without touching disk."""
    lexical = Path(os.path.abspath(os.path.expanduser(raw_str)))
    candidates: set[Path] = {lexical, lexical.resolve(strict=False)}

    parts = lexical.parts
    cursor = Path(parts[0])
    for idx in range(1, len(parts)):
        cursor = cursor / parts[idx]
        if os.path.islink(cursor):
            try:
                link_raw = os.readlink(cursor)
            except OSError:
                continue
            target = Path(os.path.abspath(os.path.join(str(cursor.parent), link_raw)))
            remainder = Path(*parts[idx + 1 :]) if idx + 1 < len(parts) else Path()
            mapped = target / remainder if remainder.parts else target
            candidates.add(mapped)
            candidates.add(mapped.resolve(strict=False))
    return candidates


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or right in left.parents or left in right.parents


def assert_disjoint_from_legacy_roots(
    root: str | Path,
    *,
    env: dict[str, str] | None = None,
) -> None:
    """Reject any runs root overlapping ``/opt/emulatrx-preview`` or ``EMULATRX_FORBIDDEN_LEGACY_ROOTS``."""
    cand_set = _expanded_candidate_paths(str(root))
    cand_inodes: set[tuple[int, int]] = set()
    for cp in cand_set:
        if os.path.lexists(cp):
            try:
                st = os.stat(cp)
                cand_inodes.add((st.st_dev, st.st_ino))
            except OSError:
                pass

    for forb_str in forbidden_legacy_roots(env=env):
        forb_set = _expanded_candidate_paths(forb_str)
        for cp in cand_set:
            for fp in forb_set:
                if _paths_overlap(cp, fp):
                    raise RuntimeError(
                        "SYNTHETIC_ISOLATION_VIOLATION: synthetic instance root "
                        f"{str(root)!r} overlaps forbidden legacy path {forb_str!r}"
                    )
        for fp in forb_set:
            if os.path.lexists(fp):
                try:
                    fst = os.stat(fp)
                    if (fst.st_dev, fst.st_ino) in cand_inodes:
                        raise RuntimeError(
                            "SYNTHETIC_ISOLATION_VIOLATION: synthetic instance root "
                            f"{str(root)!r} shares inode with forbidden legacy path {forb_str!r}"
                        )
                except OSError:
                    pass


def _csv_all_rows_have_syn_id(cohort_file: Path) -> tuple[bool, str]:
    try:
        with cohort_file.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = list(reader.fieldnames or [])
            if not headers:
                return False, "cohort CSV has empty header"
            id_col = None
            for candidate in ("subject_id", "deid_patient_id", "case_no", "patient_id", "id"):
                if candidate in headers:
                    id_col = candidate
                    break
            if id_col is None:
                id_col = headers[0]
            row_count = 0
            for row in reader:
                row_count += 1
                val = str(row.get(id_col) or "").strip()
                if not val.startswith("SYN-"):
                    return False, f"non-synthetic subject identifier {val!r} in column {id_col!r}"
            if row_count == 0:
                return False, "cohort CSV contains zero rows"
            return True, id_col
    except (OSError, UnicodeError, csv.Error) as exc:
        return False, f"failed to inspect cohort CSV: {exc}"


def inspect_synthetic_session_dir(sdir: Path) -> tuple[bool, str, dict | None]:
    """Read-only verification of a session directory against deterministic built-in ``SYN-*`` cohorts."""
    if os.path.islink(sdir) or not sdir.is_dir():
        return False, f"session path {sdir.name!r} is not a regular directory", None
    if not SESSION_ID_RE.fullmatch(sdir.name):
        return False, f"invalid session directory name {sdir.name!r}", None

    for dirpath, dirnames, filenames in os.walk(sdir, followlinks=False):
        cur = Path(dirpath)
        for dname in dirnames:
            if os.path.islink(cur / dname):
                return False, f"symlink directory {dname!r} inside session {sdir.name}", None
        for fname in filenames:
            if os.path.islink(cur / fname):
                return False, f"symlink file {fname!r} inside session {sdir.name}", None

    for entry in sdir.iterdir():
        if entry.name == "raw":
            if not entry.is_dir() or os.path.islink(entry):
                return False, f"session {sdir.name} raw entry is not a directory", None
        elif entry.name in _ALLOWED_SESSION_TOP_FILES:
            if not entry.is_file() or os.path.islink(entry):
                return False, f"session {sdir.name} metadata entry {entry.name!r} is invalid", None
        else:
            return False, f"unexpected entry {entry.name!r} inside session {sdir.name}", None

    meta_path = sdir / "session_meta.json"
    if not meta_path.is_file():
        return False, f"session {sdir.name} is missing session_meta.json", None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, f"session {sdir.name} has invalid session_meta.json: {exc}", None
    if not isinstance(meta, dict):
        return False, f"session {sdir.name} session_meta.json must be an object", None

    if meta.get("synthetic_builtin_verified") is not True:
        return False, f"session {sdir.name} lacks synthetic_builtin_verified=true", None
    if str(meta.get("user_namespace") or "default") != "default":
        return False, f"session {sdir.name} belongs to non-default namespace {meta.get('user_namespace')!r}", None
    if str(meta.get("user_note") or "").strip() != "":
        return False, f"session {sdir.name} contains prohibited free-text user_note", None

    raw_canon = str(meta.get("canonical_sample_id") or "").strip()
    if raw_canon not in SAMPLE_COHORT_SPECS:
        return False, f"session {sdir.name} has unknown canonical_sample_id {raw_canon!r}", None

    expected_fname, expected_sha = builtin_syn_sample_digests()[raw_canon]
    if meta.get("cohort_relpath") != f"raw/{expected_fname}":
        return False, f"session {sdir.name} cohort_relpath {meta.get('cohort_relpath')!r} does not match raw/{expected_fname}", None
    if meta.get("input_sha256") not in (None, expected_sha):
        return False, f"session {sdir.name} input_sha256 mismatch in session_meta.json", None

    raw_dir = sdir / "raw"
    if not raw_dir.is_dir():
        return False, f"session {sdir.name} is missing raw directory", None
    raw_entries = list(raw_dir.iterdir())
    if len(raw_entries) != 1 or raw_entries[0].name != expected_fname or not raw_entries[0].is_file():
        return False, f"session {sdir.name} raw directory must contain only {expected_fname!r}", None

    cohort_file = raw_entries[0]
    if sha256_file(cohort_file) != expected_sha:
        return False, f"session {sdir.name} cohort CSV SHA-256 does not match deterministic SYN-* sample {raw_canon!r}", None

    ok_syn, syn_detail = _csv_all_rows_have_syn_id(cohort_file)
    if not ok_syn:
        return False, f"session {sdir.name} cohort failed SYN-* row check: {syn_detail}", None

    profile_path = sdir / "profile.json"
    if profile_path.is_file():
        try:
            prof = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return False, f"session {sdir.name} has corrupt profile.json: {exc}", None
        if not isinstance(prof, dict) or prof.get("input_sha256") != expected_sha:
            return False, f"session {sdir.name} profile.json input_sha256 mismatch", None

    return True, "ok", meta


def verify_synthetic_session_record(sdir: Path, meta: dict | None = None) -> dict:
    """Enforce ``SYNTHETIC_INSTANCE_ONLY`` on runtime session access."""
    ok, detail, verified_meta = inspect_synthetic_session_dir(sdir)
    if not ok or verified_meta is None:
        raise ContractError(
            "SYNTHETIC_INSTANCE_ONLY",
            f"纯合成隔离实例拒绝读取未经验证或非 SYN-* 会话（{detail}）。",
        )
    if meta is not None and meta.get("synthetic_builtin_verified") is not True:
        raise ContractError(
            "SYNTHETIC_INSTANCE_ONLY",
            "纯合成隔离实例拒绝读取缺少 synthetic_builtin_verified 标记的会话。",
        )
    return verified_meta


def inspect_synthetic_run_dir(rdir: Path) -> tuple[bool, str, dict | None]:
    """Read-only verification of a run directory on disk."""
    if os.path.islink(rdir) or not rdir.is_dir():
        return False, f"run path {rdir.name!r} is not a regular directory", None
    if not RUN_ID_RE.fullmatch(rdir.name):
        return False, f"invalid run directory name {rdir.name!r}", None

    status_path = rdir / "status.json"
    if not status_path.is_file() or os.path.islink(status_path):
        return False, f"run {rdir.name} is missing status.json", None
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, f"run {rdir.name} has invalid status.json: {exc}", None
    if not isinstance(status, dict):
        return False, f"run {rdir.name} status.json must be an object", None

    if str(status.get("user_namespace") or "default") != "default":
        return False, f"run {rdir.name} belongs to non-default namespace {status.get('user_namespace')!r}", None

    source_mode = str(status.get("source_mode") or "").strip()
    project_mode = str(status.get("project_mode") or "").strip()
    effective_mode = source_mode or project_mode

    if effective_mode in _ALLOWED_PURE_SYNTH_MODES and project_mode != "user_cohort" and source_mode != "user_cohort":
        return True, "ok", status

    if project_mode == "user_cohort" or source_mode == "user_cohort":
        if status.get("synthetic_builtin_verified") is not True:
            return False, f"user_cohort run {rdir.name} lacks synthetic_builtin_verified=true", None
        raw_sid = str(status.get("sample_id") or "").strip()
        canon_sid = SAMPLE_ID_ALIASES.get(raw_sid, raw_sid)
        if canon_sid not in SAMPLE_COHORT_SPECS:
            return False, f"user_cohort run {rdir.name} has unverified sample_id {raw_sid!r}", None
        _fname, expected_sha = builtin_syn_sample_digests()[canon_sid]
        if status.get("input_sha256") not in (None, expected_sha):
            return False, f"user_cohort run {rdir.name} input_sha256 does not match SYN-* sample {canon_sid!r}", None
        ing_path = rdir / "bundle" / "ingest_manifest.json"
        if ing_path.is_file():
            try:
                ing = json.loads(ing_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                return False, f"user_cohort run {rdir.name} has corrupt ingest_manifest.json: {exc}", None
            if not isinstance(ing, dict) or ing.get("input_sha256") != expected_sha:
                return False, f"user_cohort run {rdir.name} ingest_manifest input_sha256 mismatch", None
        return True, "ok", status

    return False, f"run {rdir.name} has unpermitted mode (source_mode={source_mode!r}, project_mode={project_mode!r})", None


def verify_synthetic_run_dir(rdir: Path) -> dict:
    """Enforce ``SYNTHETIC_INSTANCE_ONLY`` on runtime run access."""
    ok, detail, status = inspect_synthetic_run_dir(rdir)
    if not ok or status is None:
        raise ContractError(
            "SYNTHETIC_INSTANCE_ONLY",
            f"纯合成隔离实例拒绝访问未经验证的外部队列运行（{detail}）。",
        )
    return status


def verify_volume_blank_or_synthetic(raw_root: str | Path) -> None:
    """Read-only startup check ensuring ``raw_root`` is blank or contains only verified ``SYN-*`` state."""
    root = Path(raw_root).expanduser()
    if os.path.islink(root):
        raise RuntimeError("SYNTHETIC_ISOLATION_VIOLATION: runs root must not be a symlink")
    if not os.path.lexists(root):
        return
    if not root.is_dir():
        raise RuntimeError(
            f"SYNTHETIC_VOLUME_CONTAMINATION: runs root {str(root)!r} exists and is not a directory"
        )

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        for dname in dirnames:
            if os.path.islink(cur / dname):
                raise RuntimeError(
                    f"SYNTHETIC_VOLUME_CONTAMINATION: symlink directory {(cur / dname)!s} detected under synthetic volume"
                )
        for fname in filenames:
            if os.path.islink(cur / fname):
                raise RuntimeError(
                    f"SYNTHETIC_VOLUME_CONTAMINATION: symlink file {(cur / fname)!s} detected under synthetic volume"
                )

    for entry in root.iterdir():
        if entry.name in ("users", "upload_tickets"):
            if not entry.is_dir() or any(entry.iterdir()):
                raise RuntimeError(
                    f"SYNTHETIC_VOLUME_CONTAMINATION: {entry.name!r} directory contains non-synthetic or multi-tenant state"
                )
            continue
        if entry.name == "sessions":
            if not entry.is_dir():
                raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: 'sessions' entry is not a directory")
            for sdir in entry.iterdir():
                ok, detail, _meta = inspect_synthetic_session_dir(sdir)
                if not ok:
                    raise RuntimeError(f"SYNTHETIC_VOLUME_CONTAMINATION: {detail}")
            continue
        if RUN_ID_RE.fullmatch(entry.name) and entry.is_dir():
            ok, detail, _st = inspect_synthetic_run_dir(entry)
            if not ok:
                raise RuntimeError(f"SYNTHETIC_VOLUME_CONTAMINATION: {detail}")
            continue
        raise RuntimeError(
            f"SYNTHETIC_VOLUME_CONTAMINATION: unexpected entry {entry.name!r} in synthetic volume"
        )


__all__ = [
    "ALWAYS_FORBIDDEN_LEGACY_ROOTS",
    "assert_disjoint_from_legacy_roots",
    "forbidden_legacy_roots",
    "inspect_synthetic_run_dir",
    "inspect_synthetic_session_dir",
    "is_blank_or_synthetic_volume_required",
    "is_startup_purge_disabled",
    "is_synthetic_instance_only",
    "parse_strict_bool_env",
    "validate_synthetic_instance_env",
    "verify_synthetic_run_dir",
    "verify_synthetic_session_record",
    "verify_volume_blank_or_synthetic",
]
