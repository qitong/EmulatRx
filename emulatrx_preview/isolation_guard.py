"""Server-side pure synthetic instance isolation, legacy-root disjointness, and read-only volume verification."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from emulatrx_tte._common import (
    ContractError,
    is_blank_or_synthetic_volume_required,
    is_retention_dry_run_enabled,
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

DEFAULT_FORBIDDEN_LEGACY_ROOTS = ("/opt/emulatrx-preview",)
ALWAYS_FORBIDDEN_LEGACY_ROOTS = DEFAULT_FORBIDDEN_LEGACY_ROOTS
DEFAULT_SYNTH_ISOLATED_ROOT = "/opt/emulatrx-synth-preview-8614"
DEFAULT_SYNTH_ISOLATED_DATA_DIR = "/opt/emulatrx-synth-preview-8614/data"
DEFAULT_SYNTH_ISOLATED_SECRETS_DIR = "/opt/emulatrx-synth-preview-8614/secrets"
DEFAULT_CONTAINER_DATA_DIR = "/data"
DEFAULT_CONTAINER_RUNS_DIR = "/data/tte"
DEFAULT_OFFLINE_RCT_CATALOG = "0"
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
_ALLOWED_RUN_STATES = frozenset(
    {
        "queued",
        "running",
        "adopting",
        "completed",
        "blocked",
        "failed",
        "interrupted",
    }
)
_ALLOWED_RUN_KINDS = frozenset(
    {
        "synthetic_tte",
        "simulated_cohort_tte",
        "user_cohort_tte",
        "grace_period_ccw",
        "sequential_trials",
        "gformula",
        "ltmle",
        "outcome_misclassification_qba",
        "exposure_misclassification_qba",
        "transportability_iosw",
    }
)
_AGGREGATE_NON_COHORT_CSV_BASENAMES = frozenset(
    {
        "cif_curves.csv",
        "eligibility_attrition.csv",
        "attrition_table.csv",
        "balance_diagnostics.csv",
        "balance_post_grace.csv",
        "ingest_attrition.csv",
        "ccw_cif_curves.csv",
        "naive_cif_curves.csv",
    }
)
_EXPLICIT_ID_COLUMNS = (
    "synthetic_case_id",
    "subject_id",
    "__subject_id",
    "deid_patient_id",
    "case_no",
    "patient_id",
    "id",
)
_EXPLICIT_ID_COLUMNS_SET = frozenset(_EXPLICIT_ID_COLUMNS)


def forbidden_legacy_roots(env: dict[str, str] | None = None) -> list[str]:
    """Return active forbidden legacy roots.

    ``DEFAULT_FORBIDDEN_LEGACY_ROOTS`` (``/opt/emulatrx-preview``) is enforced ONLY when
    ``EMULATRX_SYNTHETIC_INSTANCE_ONLY=1`` OR when ``EMULATRX_FORBIDDEN_LEGACY_ROOTS`` is
    explicitly set in ``env``. When ``EMULATRX_SYNTHETIC_INSTANCE_ONLY=0`` and
    ``EMULATRX_FORBIDDEN_LEGACY_ROOTS`` is unset (standard ``:8602`` demo deployment),
    ``/opt/emulatrx-preview`` is allowed.
    """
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


def _csv_all_rows_have_syn_id(
    cohort_file: Path,
    *,
    allow_empty_rows: bool = False,
) -> tuple[bool, str]:
    try:
        with cohort_file.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            raw_headers = next(reader, None)
            if not raw_headers:
                return False, "cohort CSV has empty header"
            matched_id_cols = [
                (idx, str(col).strip())
                for idx, col in enumerate(raw_headers)
                if str(col).strip().lower() in _EXPLICIT_ID_COLUMNS_SET
            ]
            if not matched_id_cols:
                return False, f"cohort CSV {cohort_file.name!r} lacks a recognized subject ID column"
            expected_width = len(raw_headers)
            row_count = 0
            for row in reader:
                row_count += 1
                if len(row) != expected_width:
                    return False, f"cohort CSV {cohort_file.name!r} row {row_count} has mismatched column count"
                for col_idx, col_label in matched_id_cols:
                    val = str(row[col_idx]).strip()
                    if not val.startswith("SYN-") or len(val) <= 4:
                        return False, f"non-synthetic subject identifier {val!r} in column {col_label!r}"
            if row_count == 0 and not allow_empty_rows:
                return False, "cohort CSV contains zero rows"
            return True, ",".join(label for _idx, label in matched_id_cols)
    except (OSError, UnicodeError, csv.Error) as exc:
        return False, f"failed to inspect cohort CSV {cohort_file.name!r}: {exc}"


def _is_aggregate_curve_or_summary_csv(rel_posix: str) -> bool:
    p = Path(rel_posix)
    if p.name in _AGGREGATE_NON_COHORT_CSV_BASENAMES:
        return True
    if p.suffix.lower() == ".csv" and p.parent.name == "curves":
        return True
    return False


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


def _read_json_dict(path: Path, label: str) -> tuple[dict | None, str | None]:
    if not path.is_file() or os.path.islink(path):
        return None, f"missing {label}"
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"invalid {label}: {exc}"
    if not isinstance(parsed, dict):
        return None, f"{label} must be a JSON object"
    return parsed, None


def _verify_sha_map_against_files(
    rdir: Path,
    expected_sha_map: dict,
    actual_rel_files: set[str],
    *,
    exempt_meta_files: frozenset[str],
) -> tuple[bool, str]:
    for rel_key, expected_digest in expected_sha_map.items():
        if not isinstance(rel_key, str) or not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
            return False, f"run {rdir.name} manifest contains malformed output_sha256 entry for {rel_key!r}"
        rel_parts = Path(rel_key).parts
        if not rel_parts or any(p in ("", ".", "..") for p in rel_parts):
            return False, f"run {rdir.name} manifest contains unsafe relative path {rel_key!r}"

    expected_all = set(expected_sha_map.keys()) | set(exempt_meta_files)
    unrecognized = sorted(actual_rel_files - expected_all)
    if unrecognized:
        return False, f"run {rdir.name} contains unrecognized or unhashed file(s): {unrecognized}"
    missing = sorted(set(expected_sha_map.keys()) - actual_rel_files)
    if missing:
        return False, f"run {rdir.name} is missing manifest-declared file(s): {missing}"

    for rel_key, expected_digest in sorted(expected_sha_map.items()):
        target = rdir / rel_key
        if os.path.islink(target) or not target.is_file():
            return False, f"run {rdir.name} artifact {rel_key!r} is missing or a symlink"
        try:
            actual_digest = sha256_file(target)
        except OSError as exc:
            return False, f"run {rdir.name} failed hashing {rel_key!r}: {exc}"
        if actual_digest != expected_digest:
            return False, f"run {rdir.name} SHA-256 mismatch on {rel_key!r}"
    return True, "ok"


def _verify_handback_sidecars(rdir: Path, actual_rel_files: set[str]) -> tuple[bool, str, frozenset[str]]:
    """Validate the two post-run scope-A files before exempting them from the pipeline manifest."""
    sidecars = frozenset(actual_rel_files & {"benchmark_result.json", "handback_ack.json"})
    if "benchmark_result.json" in sidecars:
        report, err = _read_json_dict(rdir / "benchmark_result.json", f"run {rdir.name} benchmark_result.json")
        if err or report is None or report.get("ipd_used") is not False:
            return False, err or f"run {rdir.name} benchmark result is not an IPD-free object", frozenset()
        stack = [(report, "")]
        scanned = 0
        while stack:
            item, parent = stack.pop()
            scanned += 1
            if scanned > 100000:
                return False, f"run {rdir.name} benchmark result exceeds safe scan size", frozenset()
            if isinstance(item, dict):
                for key, value in item.items():
                    label = str(key).strip().lower()
                    if label in {"cohort_rows", "patients", "ipd", "records", "subject_rows", "data_rows"}:
                        return False, f"run {rdir.name} benchmark result contains row-level field {label!r}", frozenset()
                    if label == "rows" and parent != "baseline_comparability":
                        return False, f"run {rdir.name} benchmark result contains unapproved rows", frozenset()
                    stack.append((value, label))
            elif isinstance(item, list):
                stack.extend((value, parent) for value in item)
    if "handback_ack.json" in sidecars:
        ack, err = _read_json_dict(rdir / "handback_ack.json", f"run {rdir.name} handback_ack.json")
        if err or ack is None:
            return False, err or f"run {rdir.name} handback ACK is invalid", frozenset()
        digest = ack.get("ack_receipt_sha256")
        body = {key: value for key, value in ack.items() if key != "ack_receipt_sha256"}
        expected = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if (
            ack.get("run_id") != rdir.name
            or ack.get("user_namespace") != "default"
            or ack.get("client_saved_confirmed") is not True
            or ack.get("client_note") != ""
            or not isinstance(ack.get("manifest_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", ack["manifest_sha256"])
            or digest != expected
        ):
            return False, f"run {rdir.name} handback ACK receipt failed verification", frozenset()
    return True, "ok", sidecars


def inspect_synthetic_run_dir(
    rdir: Path,
    *,
    allow_transient_workdirs: bool = False,
) -> tuple[bool, str, dict | None]:
    """Deep read-only verification of a run directory: symlinks, status, cohort SYN-* rows, and manifest SHA-256s."""
    if os.path.islink(rdir) or not rdir.is_dir():
        return False, f"run path {rdir.name!r} is not a regular directory", None
    if not RUN_ID_RE.fullmatch(rdir.name):
        return False, f"invalid run directory name {rdir.name!r}", None

    status, st_err = _read_json_dict(rdir / "status.json", f"run {rdir.name} status.json")
    if st_err or status is None:
        return False, st_err or f"run {rdir.name} invalid status.json", None

    if str(status.get("user_namespace") or "default") != "default":
        return False, f"run {rdir.name} belongs to non-default namespace {status.get('user_namespace')!r}", None

    state = str(status.get("state") or "").strip()
    if state not in _ALLOWED_RUN_STATES:
        return False, f"run {rdir.name} has invalid state {state!r}", None

    is_transient_inflight = allow_transient_workdirs and state in ("queued", "running", "adopting")

    actual_rel_files: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(rdir, topdown=True, followlinks=False):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = cur / dname
            rel_dparts = dpath.relative_to(rdir).parts
            is_transient_dir = any(p.startswith(".") for p in rel_dparts)
            try:
                dst = os.lstat(dpath)
            except FileNotFoundError:
                if is_transient_inflight and is_transient_dir:
                    continue
                return False, f"vanished directory {dpath.relative_to(rdir).as_posix()!r} inside run {rdir.name}", None
            if stat.S_ISLNK(dst.st_mode):
                return False, f"symlink directory {dpath.relative_to(rdir).as_posix()!r} inside run {rdir.name}", None
            if not stat.S_ISDIR(dst.st_mode):
                return False, f"non-directory entry {dpath.relative_to(rdir).as_posix()!r} inside run {rdir.name}", None
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            fpath = cur / fname
            rel_fparts = fpath.relative_to(rdir).parts
            is_transient_file = any(p.startswith(".") for p in rel_fparts)
            try:
                fst = os.lstat(fpath)
            except FileNotFoundError:
                if is_transient_inflight and is_transient_file:
                    continue
                return False, f"vanished file {fpath.relative_to(rdir).as_posix()!r} inside run {rdir.name}", None
            if stat.S_ISLNK(fst.st_mode):
                return False, f"symlink file {fpath.relative_to(rdir).as_posix()!r} inside run {rdir.name}", None
            if not stat.S_ISREG(fst.st_mode):
                return False, f"non-regular file {fpath.relative_to(rdir).as_posix()!r} inside run {rdir.name}", None
            if is_transient_inflight and is_transient_file:
                continue
            actual_rel_files.add(fpath.relative_to(rdir).as_posix())

    kind = str(status.get("kind") or "synthetic_tte").strip()
    if kind not in _ALLOWED_RUN_KINDS:
        return False, f"run {rdir.name} has unrecognized kind {kind!r}", None

    source_mode = str(status.get("source_mode") or "").strip()
    project_mode = str(status.get("project_mode") or "").strip()
    effective_mode = source_mode or project_mode
    expected_sample_sha: str | None = None

    if kind == "user_cohort_tte" or project_mode == "user_cohort" or source_mode == "user_cohort":
        if kind != "user_cohort_tte":
            return False, f"run {rdir.name} mismatched kind {kind!r} for user_cohort", None
        if status.get("synthetic_builtin_verified") is not True:
            return False, f"user_cohort run {rdir.name} lacks synthetic_builtin_verified=true", None
        raw_sid = str(status.get("sample_id") or "").strip()
        canon_sid = SAMPLE_ID_ALIASES.get(raw_sid, raw_sid)
        if canon_sid not in SAMPLE_COHORT_SPECS:
            return False, f"user_cohort run {rdir.name} has unverified sample_id {raw_sid!r}", None
        _fname, expected_sample_sha = builtin_syn_sample_digests()[canon_sid]
        if status.get("input_sha256") not in (None, expected_sample_sha):
            return False, f"user_cohort run {rdir.name} input_sha256 does not match SYN-* sample {canon_sid!r}", None
    elif effective_mode not in _ALLOWED_PURE_SYNTH_MODES:
        return False, f"run {rdir.name} has unpermitted mode (source_mode={source_mode!r}, project_mode={project_mode!r})", None

    # Every subject-level CSV present on disk (in ANY run state) must contain exclusively SYN-* subject IDs.
    for rel_posix in sorted(actual_rel_files):
        if not rel_posix.endswith(".csv") or _is_aggregate_curve_or_summary_csv(rel_posix):
            continue
        allow_empty = (
            rel_posix in ("screen/eligible_cohort.csv", "bundle/standardized_cohort.csv", "bundle/cohort.csv")
            and status.get("gate_status") == "blocked"
            and (status.get("eligible_rows") == 0 or status.get("retained_n") == 0)
        )
        ok_syn, syn_detail = _csv_all_rows_have_syn_id(rdir / rel_posix, allow_empty_rows=allow_empty)
        if not ok_syn:
            return False, f"run {rdir.name} cohort CSV {rel_posix!r} failed SYN-* verification: {syn_detail}", None

    if state in ("queued", "running", "adopting"):
        return True, "ok", status

    if state in ("failed", "interrupted"):
        # Failed/interrupted runs are never served as artifacts, but must still not harbor unexpected top-level files.
        allowed_partial_roots = {
            "status.json",
            "protocol.json",
            "normalized_protocol.json",
            "frozen_design.json",
            "time_zero.svg",
            "dgp_params.json",
            "target_rct.json",
            "pico.json",
            "mapping.json",
            "preview_manifest.json",
            "run_manifest.json",
            "protocol_document.md",
            "protocol_document.html",
            "clinician_executive_dossier.html",
            "tipping_point_contour.json",
            "tipping_point_contour.svg",
            "subgroup_hte.json",
            "subgroup_hte.svg",
            "audit_report.md",
            "estimates.json",
            "cif_curves.csv",
            "dualmode_report.html",
            "report.html",
        }
        allowed_partial_dirs = {"protocol_check", "cohort", "screen", "diagnostics", "estimates", "bundle", "curves"}
        for rel_posix in actual_rel_files:
            parts = Path(rel_posix).parts
            if len(parts) == 1:
                if parts[0] not in allowed_partial_roots and not (parts[0].startswith(".") and parts[0].endswith(".tmp")):
                    return False, f"run {rdir.name} ({state}) contains unexpected file {rel_posix!r}", None
            elif parts[0] not in allowed_partial_dirs:
                return False, f"run {rdir.name} ({state}) contains unexpected directory {parts[0]!r}", None
        return True, "ok", status

    # Terminal completed / blocked runs may add two independently checked scope-A sidecars.
    sidecars_ok, sidecars_err, sidecars = _verify_handback_sidecars(rdir, actual_rel_files)
    if not sidecars_ok:
        return False, sidecars_err, None

    # Terminal completed / blocked runs require complete manifest SHA-256 verification and canonical cohort presence.
    if kind == "outcome_misclassification_qba":
        from emulatrx_tte.misclassification_qba import _safe_public
        manifest, man_err = _read_json_dict(rdir / "run_manifest.json", f"run {rdir.name} run_manifest.json")
        if man_err or manifest is None or manifest.get("source_mode") != "synthetic_only":
            return False, man_err or "misclassification run manifest is invalid", None
        common = {"clinician_executive_dossier.html"}
        effects = {"misclassification_qba.json", "misclassification_qba.svg"}
        blocked_only = {"misclassification_diagnostics.json"}
        expected = common | (effects if state == "completed" else blocked_only)
        permitted = expected | {"run_manifest.json", "status.json"} | sidecars
        if actual_rel_files - permitted or not expected.issubset(actual_rel_files):
            return False, "misclassification run has unexpected or missing artifacts", None
        if not isinstance(manifest.get("output_sha256"), dict):
            return False, "misclassification manifest lacks hash map", None
        ok_sha, sha_err = _verify_sha_map_against_files(
            rdir, manifest["output_sha256"], actual_rel_files,
            exempt_meta_files=frozenset({"status.json", "run_manifest.json"}) | sidecars,
        )
        if not ok_sha:
            return False, sha_err, None
        try:
            for name in expected:
                raw = (rdir / name).read_text(encoding="utf-8")
                _safe_public(json.loads(raw) if name.endswith(".json") else raw)
        except (OSError, UnicodeError, ValueError, ContractError):
            return False, "misclassification artifact failed public-output scan", None
        return True, "ok", status

    if kind == "exposure_misclassification_qba":
        from emulatrx_tte.misclassification_qba import _safe_public
        manifest, man_err = _read_json_dict(rdir / "run_manifest.json", f"run {rdir.name} run_manifest.json")
        if man_err or manifest is None or manifest.get("source_mode") != "synthetic_only":
            return False, man_err or "exposure misclassification run manifest is invalid", None
        common = {"clinician_executive_dossier.html"}
        effects = {"exposure_misclassification_qba.json", "exposure_misclassification_qba.svg"}
        blocked_only = {"exposure_misclassification_diagnostics.json"}
        expected = common | (effects if state == "completed" else blocked_only)
        permitted = expected | {"run_manifest.json", "status.json"} | sidecars
        if actual_rel_files - permitted or not expected.issubset(actual_rel_files):
            return False, "exposure misclassification run has unexpected or missing artifacts", None
        if not isinstance(manifest.get("output_sha256"), dict):
            return False, "exposure misclassification manifest lacks hash map", None
        if status.get("frozen_protocol_sha256") != manifest.get("frozen_protocol_sha256"):
            return False, "exposure misclassification frozen reference differs from manifest", None
        ok_sha, sha_err = _verify_sha_map_against_files(
            rdir, manifest["output_sha256"], actual_rel_files,
            exempt_meta_files=frozenset({"status.json", "run_manifest.json"}) | sidecars,
        )
        if not ok_sha:
            return False, sha_err, None
        try:
            for name in expected:
                raw = (rdir / name).read_text(encoding="utf-8")
                _safe_public(json.loads(raw) if name.endswith(".json") else raw)
        except (OSError, UnicodeError, ValueError, ContractError):
            return False, "exposure misclassification artifact failed public-output scan", None
        return True, "ok", status

    if kind == "transportability_iosw":
        from emulatrx_tte.transportability import _safe_public
        manifest, man_err = _read_json_dict(rdir / "run_manifest.json", f"run {rdir.name} run_manifest.json")
        if man_err or manifest is None or manifest.get("source_mode") != "synthetic_only":
            return False, man_err or "transportability run manifest is invalid", None
        common = {"transportability_diagnostics.json", "transportability_report.html"}
        effects = {"transportability_estimates.json", "transportability_comparison.svg"}
        expected = common | (effects if state == "completed" else set())
        permitted = expected | {"run_manifest.json", "status.json"} | sidecars
        if actual_rel_files - permitted or not expected.issubset(actual_rel_files):
            return False, "transportability run has unexpected or missing artifacts", None
        if state == "blocked" and actual_rel_files.intersection(effects):
            return False, "blocked transportability run exposes effect artifacts", None
        if not isinstance(manifest.get("output_sha256"), dict):
            return False, "transportability manifest lacks hash map", None
        ok_sha, sha_err = _verify_sha_map_against_files(
            rdir,
            manifest["output_sha256"],
            actual_rel_files,
            exempt_meta_files=frozenset({"status.json", "run_manifest.json"}) | sidecars,
        )
        if not ok_sha:
            return False, sha_err, None
        try:
            for name in expected:
                raw = (rdir / name).read_text(encoding="utf-8")
                _safe_public(json.loads(raw) if name.endswith(".json") else raw)
        except (OSError, UnicodeError, ValueError, ContractError):
            return False, "transportability artifact failed public-output scan", None
        return True, "ok", status

    if kind == "grace_period_ccw":
        ccw_man, man_err = _read_json_dict(rdir / "run_manifest.json", f"run {rdir.name} run_manifest.json")
        if man_err or ccw_man is None:
            return False, man_err or f"run {rdir.name} missing run_manifest.json", None
        if ccw_man.get("source_mode") != "synthetic_only":
            return False, f"CCW run {rdir.name} run_manifest source_mode must be 'synthetic_only'", None
        sha_map = ccw_man.get("output_sha256")
        if not isinstance(sha_map, dict) or "cohort.csv" not in sha_map:
            return False, f"CCW run {rdir.name} run_manifest.json is missing cohort.csv hash", None
        ok_sha, sha_err = _verify_sha_map_against_files(
            rdir,
            sha_map,
            actual_rel_files,
            exempt_meta_files=frozenset({"status.json", "run_manifest.json"}) | sidecars,
        )
        if not ok_sha:
            return False, sha_err, None
        if "ccw_estimates.json" in actual_rel_files:
            est_obj, est_err = _read_json_dict(rdir / "ccw_estimates.json", f"run {rdir.name} ccw_estimates.json")
            if est_err or est_obj is None or est_obj.get("source_mode") != "synthetic_only":
                return False, f"CCW run {rdir.name} ccw_estimates.json failed synthetic_only check", None
        if "ccw_subject_trajectories.json" in actual_rel_files:
            traj_obj, traj_err = _read_json_dict(
                rdir / "ccw_subject_trajectories.json",
                f"run {rdir.name} ccw_subject_trajectories.json",
            )
            if (
                traj_err
                or traj_obj is None
                or traj_obj.get("source_mode") != "synthetic_only"
                or traj_obj.get("synthetic_only") is not True
            ):
                return False, f"CCW run {rdir.name} ccw_subject_trajectories.json failed synthetic_only check", None
            subj_dict = traj_obj.get("subjects")
            if not isinstance(subj_dict, dict) or any(not str(k).startswith("SYN-") for k in subj_dict):
                return False, f"CCW run {rdir.name} ccw_subject_trajectories.json contains non-SYN-* subjects", None
        return True, "ok", status

    if kind == "ltmle":
        from emulatrx_tte.gformula import _safe_public
        manifest,man_err=_read_json_dict(rdir/'run_manifest.json',f'run {rdir.name} run_manifest.json')
        if man_err or manifest is None or manifest.get('source_mode')!='synthetic_only':return False,man_err or 'ltmle manifest invalid',None
        common={'ltmle_diagnostics.json','ltmle_report.html'}
        effects={'ltmle_estimates.json','ltmle_vs_gformula_cif.svg'}
        permitted=common|effects|{'run_manifest.json','status.json'}|sidecars
        if actual_rel_files-permitted or not common.issubset(actual_rel_files):return False,'ltmle artifacts invalid',None
        if state=='completed' and not effects.issubset(actual_rel_files):return False,'ltmle effect artifacts missing',None
        if state=='blocked' and actual_rel_files&effects:return False,'blocked ltmle exposes effect artifact',None
        if not isinstance(manifest.get('output_sha256'),dict):return False,'ltmle manifest lacks hashes',None
        ok_sha,sha_err=_verify_sha_map_against_files(rdir,manifest['output_sha256'],actual_rel_files,exempt_meta_files=frozenset({'status.json','run_manifest.json'})|sidecars)
        if not ok_sha:return False,sha_err,None
        try:
            for name in common|effects:
                if name in actual_rel_files:
                    raw=(rdir/name).read_text(encoding='utf-8');_safe_public(json.loads(raw) if name.endswith('.json') else raw)
        except (OSError,UnicodeError,ValueError,ContractError):return False,'ltmle artifact failed public scan',None
        return True,'ok',status

    if kind == "gformula":
        from emulatrx_tte.gformula import _safe_public
        manifest,man_err=_read_json_dict(rdir/'run_manifest.json',f'run {rdir.name} run_manifest.json')
        if man_err or manifest is None or manifest.get('source_mode')!='synthetic_only':return False,man_err or 'gformula manifest invalid',None
        common={'gformula_natural_course.json','gformula_report.html'}
        effects={'gformula_estimates.json','gformula_cif_curves.svg'}
        permitted=common|effects|{'run_manifest.json','status.json'}|sidecars
        if actual_rel_files-permitted or not common.issubset(actual_rel_files):return False,'gformula artifacts invalid',None
        if state=='completed' and not effects.issubset(actual_rel_files):return False,'gformula effect artifacts missing',None
        if state=='blocked' and actual_rel_files&effects:return False,'blocked gformula exposes effect artifact',None
        if not isinstance(manifest.get('output_sha256'),dict):return False,'gformula manifest lacks hashes',None
        ok_sha,sha_err=_verify_sha_map_against_files(rdir,manifest['output_sha256'],actual_rel_files,exempt_meta_files=frozenset({'status.json','run_manifest.json'})|sidecars)
        if not ok_sha:return False,sha_err,None
        try:
            for name in common|effects:
                if name in actual_rel_files:
                    raw=(rdir/name).read_text(encoding='utf-8');_safe_public(json.loads(raw) if name.endswith('.json') else raw)
        except (OSError,UnicodeError,ValueError,ContractError):return False,'gformula artifact failed public scan',None
        return True,'ok',status

    if kind == "sequential_trials":
        from emulatrx_tte.sequential_trials import _safe_public
        manifest, man_err = _read_json_dict(rdir / "run_manifest.json", f"run {rdir.name} run_manifest.json")
        if man_err or manifest is None or manifest.get("source_mode") != "synthetic_only":
            return False, man_err or "sequential run manifest is invalid", None
        expected = {"sequential_diagnostics.json", "sequential_estimates.json", "sequential_cif_comparison.svg", "sequential_report.html"}
        permitted = expected | {"run_manifest.json", "status.json"} | sidecars
        if actual_rel_files - permitted or "sequential_diagnostics.json" not in actual_rel_files:
            return False, "sequential run contains unexpected or missing artifacts", None
        if state == "completed" and not expected.issubset(actual_rel_files):
            return False, "completed sequential run is missing effect artifacts", None
        if state == "blocked" and actual_rel_files.intersection(expected - {"sequential_diagnostics.json", "sequential_report.html"}):
            return False, "blocked sequential run exposes an effect artifact", None
        if not isinstance(manifest.get("output_sha256"), dict):
            return False, "sequential manifest lacks hash map", None
        ok_sha, sha_err = _verify_sha_map_against_files(rdir, manifest["output_sha256"], actual_rel_files, exempt_meta_files=frozenset({"status.json", "run_manifest.json"}) | sidecars)
        if not ok_sha:
            return False, sha_err, None
        try:
            for name in expected & actual_rel_files:
                raw=(rdir / name).read_text(encoding="utf-8")
                _safe_public(json.loads(raw) if name.endswith(".json") else raw)
        except (OSError, UnicodeError, ValueError, ContractError):
            return False, "sequential artifact failed public-output scan", None
        return True, "ok", status

    prev_man, prev_err = _read_json_dict(rdir / "preview_manifest.json", f"run {rdir.name} preview_manifest.json")
    if prev_err or prev_man is None:
        return False, prev_err or f"run {rdir.name} missing preview_manifest.json", None
    root_man, root_err = _read_json_dict(rdir / "run_manifest.json", f"run {rdir.name} run_manifest.json")
    if root_err or root_man is None:
        return False, root_err or f"run {rdir.name} missing run_manifest.json", None

    prev_sha_map = prev_man.get("output_sha256")
    root_sha_map = root_man.get("output_sha256")
    if not isinstance(prev_sha_map, dict) or not isinstance(root_sha_map, dict) or prev_sha_map != root_sha_map:
        return False, f"run {rdir.name} preview_manifest.json and run_manifest.json output_sha256 mismatch", None

    combined_sha = dict(prev_sha_map)

    if kind == "synthetic_tte":
        if prev_man.get("source_mode") != "synthetic_only":
            return False, f"synthetic_tte run {rdir.name} preview_manifest source_mode must be 'synthetic_only'", None
        if "cohort/cohort.csv" not in combined_sha:
            return False, f"synthetic_tte run {rdir.name} is missing cohort/cohort.csv in manifest", None
        if state == "completed" and "diagnostics/weighted_cohort.csv" not in combined_sha:
            return False, f"completed synthetic_tte run {rdir.name} is missing diagnostics/weighted_cohort.csv", None
    elif kind == "simulated_cohort_tte":
        if prev_man.get("source_mode") != "simulated_cohort":
            return False, f"simulated_cohort_tte run {rdir.name} preview_manifest source_mode must be 'simulated_cohort'", None
        if state == "completed":
            for req_rel in ("bundle/cohort.csv", "bundle/weighted_cohort.csv"):
                if req_rel not in combined_sha:
                    return False, f"completed simulated_cohort_tte run {rdir.name} is missing {req_rel}", None
        else:
            if "bundle/diagnostics_summary.json" not in combined_sha:
                return False, f"blocked simulated_cohort_tte run {rdir.name} is missing bundle/diagnostics_summary.json", None
    elif kind == "user_cohort_tte":
        assert expected_sample_sha is not None
        if prev_man.get("source_mode") != "user_cohort" or prev_man.get("input_sha256") != expected_sample_sha:
            return False, f"user_cohort_tte run {rdir.name} preview_manifest input_sha256 mismatch", None
        if status.get("input_sha256") != expected_sample_sha:
            return False, f"user_cohort_tte run {rdir.name} status input_sha256 mismatch", None
        if "bundle/run_manifest.json" not in combined_sha or "bundle/ingest_manifest.json" not in combined_sha:
            return False, f"user_cohort_tte run {rdir.name} is missing bundle manifests in preview_manifest", None
        ing_obj, ing_err = _read_json_dict(rdir / "bundle" / "ingest_manifest.json", f"run {rdir.name} ingest_manifest.json")
        if ing_err or ing_obj is None or ing_obj.get("input_sha256") != expected_sample_sha:
            return False, f"user_cohort_tte run {rdir.name} ingest_manifest input_sha256 mismatch", None
        bman_obj, bman_err = _read_json_dict(rdir / "bundle" / "run_manifest.json", f"run {rdir.name} bundle/run_manifest.json")
        if bman_err or bman_obj is None or not isinstance(bman_obj.get("output_sha256"), dict):
            return False, f"user_cohort_tte run {rdir.name} bundle/run_manifest.json invalid", None
        b_sha = bman_obj["output_sha256"]
        for hidden_rel in ("standardized_cohort.csv", "weighted_cohort.csv"):
            if hidden_rel in b_sha:
                combined_sha[f"bundle/{hidden_rel}"] = b_sha[hidden_rel]
        if state == "completed":
            for req_rel in ("bundle/standardized_cohort.csv", "bundle/weighted_cohort.csv"):
                if req_rel not in combined_sha:
                    return False, f"completed user_cohort_tte run {rdir.name} is missing {req_rel} hash", None

    ok_sha, sha_err = _verify_sha_map_against_files(
        rdir,
        combined_sha,
        actual_rel_files,
        exempt_meta_files=frozenset({"status.json", "preview_manifest.json", "run_manifest.json"}) | sidecars,
    )
    if not ok_sha:
        return False, sha_err, None
    if kind == "synthetic_tte" and "misclassification_qba.json" in actual_rel_files:
        from emulatrx_tte.misclassification_qba import _safe_public
        try:
            _safe_public(json.loads((rdir / "misclassification_qba.json").read_text(encoding="utf-8")))
            _safe_public((rdir / "misclassification_qba.svg").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError, ContractError):
            return False, "misclassification sensitivity artifacts failed public scan", None
    return True, "ok", status


def verify_synthetic_run_dir(rdir: Path) -> dict:
    """Enforce ``SYNTHETIC_INSTANCE_ONLY`` on runtime run access."""
    ok, detail, status = inspect_synthetic_run_dir(rdir, allow_transient_workdirs=True)
    if not ok or status is None:
        raise ContractError(
            "SYNTHETIC_INSTANCE_ONLY",
            f"纯合成隔离实例拒绝访问未经验证的外部队列运行（{detail}）。",
        )
    return status


_AUDIT_FILE_RE = re.compile(r"\Aretention_events(?:-\d{4}-\d{2}-\d{2})?\.jsonl\Z")
_AUDIT_ALLOWED_KEYS = frozenset(
    {
        "event_utc",
        "policy_version",
        "event_code",
        "reason_code",
        "tenant_hash",
        "object_hash",
        "object_type",
    }
)
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _inspect_zero_pii_audit_dir(audit_dir: Path) -> tuple[bool, str]:
    """Verify an optional ``_audit`` directory is mode ``0700`` and holds only Zero-PII ``0600`` JSONL logs."""
    try:
        ast = os.lstat(audit_dir)
    except OSError as exc:
        return False, f"unable to lstat _audit directory: {exc}"
    if stat.S_ISLNK(ast.st_mode) or not stat.S_ISDIR(ast.st_mode):
        return False, "'_audit' entry is not a regular directory"
    if (stat.S_IMODE(ast.st_mode) & 0o177) != 0:
        return False, f"'_audit' directory mode {oct(stat.S_IMODE(ast.st_mode))} exposes group/other permissions"
    for child in sorted(audit_dir.iterdir(), key=lambda p: p.name):
        try:
            cst = os.lstat(child)
        except OSError as exc:
            return False, f"unable to lstat _audit/{child.name}: {exc}"
        if stat.S_ISLNK(cst.st_mode) or not stat.S_ISREG(cst.st_mode):
            return False, f"_audit/{child.name!r} is not a regular file"
        if child.name == ".audit_salt":
            if (stat.S_IMODE(cst.st_mode) & 0o177) != 0:
                return False, "_audit/.audit_salt has non-private mode"
            try:
                salt_raw = child.read_bytes().strip()
            except OSError as exc:
                return False, f"unable to read _audit/.audit_salt: {exc}"
            if not (32 <= len(salt_raw) <= 256) or b"/" in salt_raw or b"SYN-" in salt_raw:
                return False, "_audit/.audit_salt has invalid length or prohibited bytes"
            continue
        if not _AUDIT_FILE_RE.fullmatch(child.name):
            return False, f"unexpected file {child.name!r} inside _audit directory"
        if (stat.S_IMODE(cst.st_mode) & 0o177) != 0:
            return False, f"_audit/{child.name!r} has non-private mode {oct(stat.S_IMODE(cst.st_mode))}"
        try:
            raw_bytes = child.read_bytes()
        except OSError as exc:
            return False, f"unable to read _audit/{child.name!r}: {exc}"
        if b"/" in raw_bytes or b"SYN-" in raw_bytes:
            return False, f"_audit/{child.name!r} contains prohibited path separator or subject token"
        for line_no, raw_line in enumerate(raw_bytes.splitlines(), start=1):
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                return False, f"_audit/{child.name!r} line {line_no} is invalid JSON: {exc}"
            if not isinstance(rec, dict) or set(rec.keys()) != _AUDIT_ALLOWED_KEYS:
                return False, f"_audit/{child.name!r} line {line_no} violates strict 7-field Zero-PII allowlist"
            if not isinstance(rec.get("tenant_hash"), str) or not _HEX64_RE.fullmatch(rec["tenant_hash"]):
                return False, f"_audit/{child.name!r} line {line_no} has invalid tenant_hash"
            if not isinstance(rec.get("object_hash"), str) or not _HEX64_RE.fullmatch(rec["object_hash"]):
                return False, f"_audit/{child.name!r} line {line_no} has invalid object_hash"
    return True, "ok"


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
        if entry.name == "_design_freeze":
            if not entry.is_dir() or entry.is_symlink():
                raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: design freeze store is not a directory")
            for child in entry.rglob("*"):
                parts = child.relative_to(entry).parts
                if child.is_symlink() or (not child.is_dir() and not child.is_file()):
                    raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: invalid design freeze store entry")
                if child.is_dir():
                    valid_dir = (len(parts) == 1 or
                                 (len(parts) == 2 and parts[1] in ("preflights", "designs", "effects")) or
                                 (len(parts) == 3 and parts[1] in ("designs", "effects")))
                    if not valid_dir:
                        raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: unexpected design freeze directory")
                if child.is_file():
                    valid_file = ((len(parts) == 3 and parts[1] == "preflights") or
                                  (len(parts) == 4 and parts[1] in ("designs", "effects")))
                    if not valid_file or child.suffix != ".json" or child.stat().st_size > 65536:
                        raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: invalid design freeze receipt")
                    try:
                        value = json.loads(child.read_text(encoding="utf-8"))
                    except (OSError, UnicodeError, ValueError) as exc:
                        raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: unreadable design freeze receipt") from exc
                    if not isinstance(value, dict):
                        raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: design freeze receipt must be an object")
                    if parts[1] == "effects":
                        if set(value) != {"run_id", "frozen_protocol_sha256", "requested_utc"}:
                            raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: invalid design effect marker")
                    else:
                        proto = value.get("normalized_protocol")
                        if not isinstance(proto, dict) or proto.get("source_mode", proto.get("project_mode", "synthetic_only")) != "synthetic_only":
                            raise RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: non-synthetic design protocol")
            continue
        if entry.name == "_audit":
            ok_aud, aud_detail = _inspect_zero_pii_audit_dir(entry)
            if not ok_aud:
                raise RuntimeError(f"SYNTHETIC_VOLUME_CONTAMINATION: {aud_detail}")
            continue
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
    "DEFAULT_CONTAINER_DATA_DIR",
    "DEFAULT_CONTAINER_RUNS_DIR",
    "DEFAULT_FORBIDDEN_LEGACY_ROOTS",
    "DEFAULT_OFFLINE_RCT_CATALOG",
    "DEFAULT_SYNTH_ISOLATED_DATA_DIR",
    "DEFAULT_SYNTH_ISOLATED_ROOT",
    "DEFAULT_SYNTH_ISOLATED_SECRETS_DIR",
    "assert_disjoint_from_legacy_roots",
    "forbidden_legacy_roots",
    "inspect_synthetic_run_dir",
    "inspect_synthetic_session_dir",
    "is_blank_or_synthetic_volume_required",
    "is_retention_dry_run_enabled",
    "is_startup_purge_disabled",
    "is_synthetic_instance_only",
    "parse_strict_bool_env",
    "validate_synthetic_instance_env",
    "verify_synthetic_run_dir",
    "verify_synthetic_session_record",
    "verify_volume_blank_or_synthetic",
]
