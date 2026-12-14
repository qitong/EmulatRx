"""Bounded, restart-aware orchestration for legacy synthetic, simulated-cohort, and session-isolated user-cohort TTE runs."""

from __future__ import annotations

import base64
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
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
from emulatrx_tte._common import (
    ContractError,
    MAX_USER_COHORT_BYTES,
    SOURCE_MODE_SIMULATED_COHORT,
    SOURCE_MODE_SYNTHETIC_ONLY,
    SOURCE_MODE_USER_COHORT,
)
from emulatrx_tte.llm_assist import (
    SAFE_CONTROLLED_CLINICAL_WORDS,
    extract_untrusted_Note_forbidden_tokens,
    is_whitelisted_clinical_category,
)
from .isolation_guard import (
    assert_disjoint_from_legacy_roots,
    is_blank_or_synthetic_volume_required,
    is_startup_purge_disabled,
    is_synthetic_instance_only,
    validate_synthetic_instance_env,
    verify_synthetic_run_dir,
    verify_synthetic_session_record,
    verify_volume_blank_or_synthetic,
)
from .tte_screen import screen_cohort, validate_screening_criteria
from .user_context import CURRENT_USER_NAMESPACE, resolve_user_namespace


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
RETENTION_SECONDS = 24 * 60 * 60
MAX_RUNS_PER_USER = 100
MAX_SESSIONS_PER_USER = 60
MAX_RUNS = MAX_RUNS_PER_USER
MAX_SESSIONS = MAX_SESSIONS_PER_USER
RUN_TIMEOUT_SECONDS = 90
MCP_CHUNK_BYTES = 16 * 1024
_LEGACY_ROOT_SKIP = frozenset({"sessions", "users", "upload_tickets"})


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


class TTERunner:
    def __init__(self, root):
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
        self._maintenance = threading.Lock()
        self._lock_guard = threading.Lock()
        self._user_locks: dict[str, threading.RLock] = {}
        if is_startup_purge_disabled():
            self._mark_interrupted_on_startup()
        else:
            self.cleanup(startup=True)

    def _user_lock(self, ns: str) -> threading.RLock:
        with self._lock_guard:
            lock = self._user_locks.get(ns)
            if lock is None:
                lock = threading.RLock()
                self._user_locks[ns] = lock
            return lock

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
        """Create a run directory and its initial status while holding the user lock.

        ``cleanup`` takes the same lock before it can delete a directory, so a
        brand-new run is never observed without ``status.json``.
        """
        with self._user_lock(ns):
            run_id, path = self._allocate_run_dir(ns)
            status = status_for(run_id)
            self._write_status(path, status)
            return run_id, path, status

    def _path(self, run_id, user_namespace: str | None = None):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ContractError("INVALID_RUN_ID", "invalid run ID")
        ns = self._namespace(user_namespace)
        path = self._runs_parent(ns) / run_id
        if path.is_symlink() or not path.is_dir() or time.time() - path.stat().st_mtime > RETENTION_SECONDS:
            raise ContractError("RUN_NOT_FOUND", "RUN_NOT_FOUND")
        self._assert_contained(path)
        return path

    def _session_path(self, session_id: str, *, user_namespace: str | None = None) -> Path:
        if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
            raise ContractError("INVALID_SESSION_ID", "无效的会话编号。")
        ns = self._namespace(user_namespace)
        path = self._sessions_parent(ns) / session_id
        if path.is_symlink() or not path.is_dir() or time.time() - path.stat().st_mtime > RETENTION_SECONDS:
            raise ContractError("SESSION_NOT_FOUND", "SESSION_NOT_FOUND")
        self._assert_contained(path)
        return path

    def _status(self, path):
        return json.loads((path / "status.json").read_text(encoding="utf-8"))

    def _write_status(self, path, status):
        _atomic_write_bytes(path / "status.json", _bytes(status))

    def _mark_interrupted_namespace(self, runs_parent: Path, ns: str, *, skip_names: frozenset[str]) -> None:
        """Startup-only recovery: mark queued/running runs as interrupted with ZERO file/dir deletions."""
        with self._user_lock(ns):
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
                if isinstance(status, dict) and status.get("state") in ("queued", "running"):
                    status.update(state="interrupted", error="Server restarted before this run finished")
                    self._write_status(path, status)

    def _mark_interrupted_on_startup(self) -> None:
        with self._maintenance:
            self._mark_interrupted_namespace(self.root, "default", skip_names=_LEGACY_ROOT_SKIP)
            users = self.root / "users"
            if users.is_symlink() or not users.is_dir():
                return
            for child in list(users.iterdir()):
                if child.is_symlink() or not child.is_dir():
                    continue
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}", child.name):
                    continue
                self._mark_interrupted_namespace(child / "runs", child.name, skip_names=frozenset())

    def cleanup(self, startup=False):
        if startup and is_startup_purge_disabled():
            self._mark_interrupted_on_startup()
            return
        with self._maintenance:
            self._cleanup_namespace(self.root, self.sessions_root, "default", startup=startup, skip_names=_LEGACY_ROOT_SKIP)
            users = self.root / "users"
            if users.is_symlink() or not users.is_dir():
                return
            for child in list(users.iterdir()):
                if child.is_symlink() or not child.is_dir():
                    continue
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}", child.name):
                    continue
                self._cleanup_namespace(child / "runs", child / "sessions", child.name, startup=startup, skip_names=frozenset())

    def _cleanup_namespace(self, runs_parent: Path, sessions_parent: Path, ns: str, *, startup: bool, skip_names: frozenset[str]) -> None:
        """Apply the per-user retention cap without holding the lock across statistical work."""
        with self._user_lock(ns):
            now = time.time()
            retained = []
            if runs_parent.is_dir() and not runs_parent.is_symlink():
                for path in runs_parent.iterdir():
                    if path.name in skip_names:
                        continue
                    if path.is_symlink():
                        path.unlink()
                        continue
                    if not path.is_dir() or not RUN_ID.fullmatch(path.name):
                        continue
                    try:
                        age = now - path.stat().st_mtime
                    except OSError:
                        continue
                    if age > RETENTION_SECONDS:
                        shutil.rmtree(path, ignore_errors=True)
                        continue
                    try:
                        status = self._status(path)
                    except (OSError, ValueError):
                        # A just-created run may not have status.json yet. Never
                        # delete that directory inside the allocation race window.
                        if age < 60.0:
                            continue
                        shutil.rmtree(path, ignore_errors=True)
                        continue
                    if startup and status.get("state") in ("queued", "running"):
                        status.update(state="interrupted", error="Server restarted before this run finished")
                        self._write_status(path, status)
                    retained.append(path)
            for path in sorted(retained, key=lambda p: p.stat().st_mtime)[:-MAX_RUNS_PER_USER]:
                shutil.rmtree(path, ignore_errors=True)

            if sessions_parent.is_dir() and not sessions_parent.is_symlink():
                sess_retained = []
                for spath in sessions_parent.iterdir():
                    if spath.is_symlink():
                        spath.unlink()
                        continue
                    if not spath.is_dir() or not SESSION_ID.fullmatch(spath.name):
                        continue
                    if now - spath.stat().st_mtime > RETENTION_SECONDS:
                        shutil.rmtree(spath, ignore_errors=True)
                        continue
                    sess_retained.append(spath)
                for spath in sorted(sess_retained, key=lambda p: p.stat().st_mtime)[:-MAX_SESSIONS_PER_USER]:
                    shutil.rmtree(spath, ignore_errors=True)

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

        if len(raw_bytes) > MAX_USER_COHORT_BYTES:
            raise ContractError("COHORT_FILE_TOO_LARGE", "上传数据文件超过 25 MB 限制。")

        df, delimiter, encoding = read_tabular_cohort_bytes(raw_bytes, filename=filename)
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

        self.cleanup()
        sessions_parent = self._sessions_parent(ns)
        with self._user_lock(ns):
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
        existing = sessions_parent / session_id if session_id else None
        if existing is not None and SESSION_ID.fullmatch(session_id or "") and existing.is_dir() and not existing.is_symlink():
            sid = session_id
            sdir = existing
            raw_dir = sdir / "raw"
            if raw_dir.is_dir():
                shutil.rmtree(raw_dir)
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

        meta_path = sdir / "session_meta.json"
        prev_runs = []
        if meta_path.is_file():
            try:
                prev_runs = json.loads(meta_path.read_text(encoding="utf-8")).get("run_ids", [])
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
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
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
        sdir = self._session_path(session_id)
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
        """Reserve a single-use 600s upload ticket bound to the caller's user namespace."""
        if is_synthetic_instance_only():
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例已硬锁关闭外部文件与上传票据入口；请仅使用内置 SYN-* 合成样表或无数据模拟预演。",
            )
        ns = self._namespace()
        ticket = secrets.token_urlsafe(32)
        session_id = uuid.uuid4().hex
        folder = self.root / "upload_tickets"
        if folder.is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
        _mkdir_0700(folder)
        session_dir = self._sessions_parent(ns) / session_id
        _mkdir_0700(session_dir)
        self._assert_contained(session_dir)
        record = {
            "ticket_id": ticket,
            "session_id": session_id,
            "filename": filename or "cohort.csv",
            "user_namespace": ns,
            "expires_at": time.time() + 600,
            "used": False,
        }
        _atomic_write_bytes(folder / f"{ticket}.json", _bytes(record))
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
        if time.time() > float(record["expires_at"]):
            raise ContractError("UPLOAD_TICKET_EXPIRED", "upload ticket expired")
        chosen = filename or str(record.get("filename") or "cohort.csv")
        ns = str(record.get("user_namespace") or "default")
        return self.save_session_cohort(
            raw,
            chosen,
            session_id=record["session_id"],
            user_namespace=ns,
        )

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
        self.cleanup()
        parent = self._runs_parent(ns)
        run_id = uuid.uuid4().hex
        staging = parent / f".{run_id}.adopting.tmp"
        dest = parent / run_id
        now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _mkdir_0700(staging)
        try:
            if staging.is_symlink():
                raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlink traversal blocked")
            with self._user_lock(ns):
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
                "started_utc": now_utc,
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            if session_id:
                status["session_id"] = session_id
            with self._user_lock(ns):
                self._write_status(staging, status)
                attach_executive_dossier_to_bundle_dir(staging)
                os.replace(staging, dest)
                os.chmod(dest, 0o700)
                self._assert_contained(dest)
            return status
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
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
        sess = self.get_session(session_id)
        sdir = self._session_path(session_id)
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
        meta = dict(
            sess["meta"],
            user_note=(user_note or "")[:300],
            updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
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
        with self._user_lock(ns):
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

            # 3. Physically remove every matched derived run directory
            purged_runs: list[str] = []
            for rid, rpath in sorted(candidate_run_dirs.items()):
                if rpath.is_symlink():
                    rpath.unlink()
                    purged_files += 1
                    purged_runs.append(rid)
                elif rpath.is_dir():
                    purged_files += sum(1 for p in rpath.rglob("*") if os.path.lexists(p) and not p.is_dir())
                    shutil.rmtree(rpath)
                    purged_runs.append(rid)

            # 4. Physically remove the session directory itself
            if sdir.is_symlink():
                sdir.unlink()
                purged_files += 1
            elif sdir.is_dir():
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

    def start(self, protocol, *, cases=2000, seed=42, bootstrap_iterations=100, weight_method="overlap"):
        normalized = self.validate(protocol)
        if type(cases) is not int or not 100 <= cases <= MAX_CASES:
            raise ContractError("INVALID_CASE_COUNT", "preview cases must be 100..5000")
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ContractError("INVALID_SEED", "seed must be 0..4294967295")
        if type(bootstrap_iterations) is not int or not 20 <= bootstrap_iterations <= MAX_BOOTSTRAP:
            raise ContractError("INVALID_BOOTSTRAP_ITERATIONS", "preview bootstrap iterations must be 20..300")
        if weight_method != "overlap" or len(normalized["treatment_strategies"]) != 2:
            raise ContractError("INVALID_WEIGHT_METHOD", "preview supports two-arm overlap weighting")
        self._acquire_slot()
        try:
            ns = self._namespace()
            self.cleanup()
            started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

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
                    "started_utc": started_utc,
                }

            run_id, path, status = self._allocate_published_run(ns, _queued)
            (path / "protocol.json").write_bytes(_bytes(protocol))
            threading.Thread(target=self._execute, args=(path, status, normalized), daemon=True).start()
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
        with self._user_lock(ns):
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
        self._acquire_slot()
        try:
            ns = self._namespace()
            self.cleanup()
            started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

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

        self._acquire_slot()
        try:
            ns = self._namespace()
            self.cleanup()
            started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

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
                    "started_utc": started_utc,
                }
                if smeta_src.get("synthetic_builtin_verified") is True:
                    out_st["synthetic_builtin_verified"] = True
                    out_st["sample_id"] = smeta_src.get("canonical_sample_id") or smeta_src.get("sample_id")
                return out_st

            run_id, path, status = self._allocate_published_run(ns, _queued)
            _atomic_write_bytes(path / "mapping.json", _bytes(mapping))
            if target_rct:
                _atomic_write_bytes(path / "target_rct.json", _bytes(target_rct))

            with self._user_lock(ns):
                sdir = self._session_path(session_id, user_namespace=ns)
                smeta = dict(sess["meta"])
                smeta["run_ids"] = list(dict.fromkeys([*smeta.get("run_ids", []), run_id]))
                smeta["user_namespace"] = ns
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

    def _command(self, command, deadline, env, permitted=(0,)):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("TTE run exceeded 90 seconds")
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=remaining, check=False)
        if result.returncode not in permitted:
            raise RuntimeError(result.stderr.strip() or "TTE command failed")
        return result.returncode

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

    def _execute(self, path, status, protocol):
        try:
            status = dict(status, state="running")

            def advance(stage):
                status["stage"] = stage
                self._write_status(path, status)

            advance("protocol_validation")
            deadline = time.monotonic() + RUN_TIMEOUT_SECONDS
            env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            protocol_path = str(path / "protocol.json")
            prefix = [sys.executable, "-m", "emulatrx_tte"]
            self._command([*prefix, "validate-protocol", "--protocol", protocol_path,
                           "--out", str(path / "protocol_check")], deadline, env)
            advance("synthetic_generation")
            self._command([*prefix, "synth", "--protocol", protocol_path, "--seed", str(status["seed"]),
                           "--cases", str(status["case_count"]), "--out", str(path / "cohort")], deadline, env)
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
                                           "--out", str(path / "diagnostics")], deadline, env, permitted=(0, 3))
                status["gate_status"] = "blocked" if diag_code == 3 else "passed"
                diag_manifest = json.loads((path / "diagnostics" / "run_manifest.json").read_text(encoding="utf-8"))
                if diag_manifest["cohort_sha256"] != _sha256(eligible_file) or diag_manifest["gate_status"] != status["gate_status"]:
                    raise RuntimeError("diagnostic input or gate hash mismatch")
                if diag_code == 0:
                    advance("estimation")
                    self._command([*prefix, "estimate", "--protocol", protocol_path,
                                   "--diagnostics-dir", str(path / "diagnostics"), "--seed", str(status["seed"]),
                                   "--bootstrap-iterations", str(status["bootstrap_iterations"]),
                                   "--out", str(path / "estimates")], deadline, env)
                    est_manifest = json.loads((path / "estimates" / "run_manifest.json").read_text(encoding="utf-8"))
                    if est_manifest["diagnostics_manifest_sha256"] != _sha256(path / "diagnostics" / "run_manifest.json"):
                        raise RuntimeError("estimate diagnostic lineage mismatch")
            advance("artifact_audit")
            write_protocol_documents_to_dir(path, protocol)
            if status["gate_status"] == "passed":
                if (path / "estimates" / "audit_report.md").is_file():
                    shutil.copyfile(path / "estimates" / "audit_report.md", path / "audit_report.md")
                if (path / "estimates" / "estimates.json").is_file():
                    shutil.copyfile(path / "estimates" / "estimates.json", path / "estimates.json")
                self._write_combined_cif_curves_csv(path / "estimates" / "curves", path / "cif_curves.csv")

            protocol_manifest = json.loads((path / "protocol_check" / "run_manifest.json").read_text(encoding="utf-8"))
            finished_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
            }
            _atomic_write_bytes(path / "preview_manifest.json", _bytes(base_manifest))
            if status["gate_status"] == "passed":
                attach_tipping_contour_to_bundle_dir(path, status_override=status)
                self._publish_synthetic_report(path, status)
            attach_executive_dossier_to_bundle_dir(path, status_override=status)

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
                "run_at_utc": finished_utc,
            }
            _atomic_write_bytes(path / "preview_manifest.json", _bytes(manifest))
            _atomic_write_bytes(path / "run_manifest.json", _bytes(run_manifest))
            self._write_status(path, status)
        except (subprocess.TimeoutExpired, TimeoutError):
            self._write_status(path, dict(status, state="failed", error="运行超过 90 秒，请减少队列行数或 Bootstrap 次数。",
                                          finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        except ContractError as exc:
            self._write_status(path, dict(status, state="failed", error=f"{exc.code}: {exc}",
                                          finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        except (OSError, ValueError, RuntimeError):
            self._write_status(path, dict(status, state="failed", error="运行在当前阶段失败；请检查方案、门禁或资源配额。",
                                          finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        finally:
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

            finished_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
            self._write_status(path, status)
        except ContractError as exc:
            self._write_status(
                path,
                dict(
                    status,
                    state="failed",
                    error=f"{exc.code}: {exc}",
                    finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
        except Exception as exc:
            self._write_status(
                path,
                dict(
                    status,
                    state="failed",
                    error=f"模拟预演运行失败：{exc}",
                    finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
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

            finished_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
            self._write_status(path, status)
        except ContractError as exc:
            self._write_status(
                path,
                dict(
                    status,
                    state="failed",
                    error=f"{exc.code}: {exc}",
                    finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
        except Exception as exc:
            self._write_status(
                path,
                dict(
                    status,
                    state="failed",
                    error=f"自有队列分析失败：{exc}",
                    finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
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
        path = self._path(run_id)
        if is_synthetic_instance_only():
            status = verify_synthetic_run_dir(path)
        else:
            status = self._status(path)
        return self._materialize(path, status)

    def _materialize(self, path: Path, status: dict):
        run_id = status["run_id"]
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
        if status["state"] not in ("completed", "blocked"):
            return []
        kind = status.get("kind", "synthetic_tte")
        dossier_on = is_executive_dossier_enabled()
        tipping_on = is_tipping_contour_enabled()
        if kind == "grace_period_ccw":
            names = [
                "status.json",
                "normalized_protocol.json",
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
        if kind == "synthetic_tte":
            names = [
                "protocol.json",
                "protocol_document.md",
                "protocol_document.html",
                *(["clinician_executive_dossier.html"] if dossier_on else []),
                *([TIPPING_CONTOUR_JSON_FILENAME, TIPPING_CONTOUR_SVG_FILENAME] if tipping_on else []),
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
        with self._user_lock(ns):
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
            _atomic_write_private_json(target, benchmark_result)
            attach_executive_dossier_to_bundle_dir(path, benchmark_result=benchmark_result)

    def artifact_manifest(self, run_id: str) -> dict:
        ns = self._namespace()
        with self._user_lock(ns):
            path = self._path(run_id)
            status = self._status(path)
            state = status.get("state")
            if state in ("queued", "running"):
                raise ContractError("HANDBACK_RUN_NOT_READY", "[HANDBACK_RUN_NOT_READY] run is not ready for handback")
            if state not in ("completed", "blocked"):
                raise ContractError("HANDBACK_RUN_FAILED", "[HANDBACK_RUN_FAILED] failed or interrupted run has no handback")
            entries = []
            for name in sorted(self.artifacts(run_id)):
                artifact = self.artifact_path(run_id, name)
                size = artifact.stat().st_size
                entries.append({
                    "name": name,
                    "size_bytes": size,
                    "sha256": _sha256(artifact),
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
            }
            digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            return {
                **{key: identity[key] for key in ("run_id", "user_namespace", "state", "gate_status")},
                "artifacts": entries,
                "artifact_count": len(entries),
                "total_bytes": sum(item["size_bytes"] for item in entries),
                "manifest_sha256": digest,
                "evidence_note": "Bytes and SHA-256 are verifiable evidence; ACK is the Agent's declaration of saved artifacts.",
            }

    def get_handback_status(self, run_id: str) -> dict:
        ns = self._namespace()
        with self._user_lock(ns):
            path = self._path(run_id)
            state = self._status(path).get("state")
            if state in ("queued", "running"):
                return {"handback_state": "not_ready", "manifest_sha256": None, "artifact_count": 0, "total_artifact_bytes": 0, "handback_ack": None}
            if state not in ("completed", "blocked"):
                return {"handback_state": "not_applicable", "manifest_sha256": None, "artifact_count": 0, "total_artifact_bytes": 0, "handback_ack": None}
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
            result = {
                "handback_state": "acked" if current else "pending_ack",
                "manifest_sha256": manifest["manifest_sha256"],
                "artifact_count": manifest["artifact_count"],
                "total_artifact_bytes": manifest["total_bytes"],
                "handback_ack": ack if current else None,
            }
            if ack and not current:
                result["previous_acked_manifest_sha256"] = ack["manifest_sha256"]
            return result

    def acknowledge_handback(self, run_id: str, *, manifest_sha256: str, client_saved_confirmed: bool, verified_artifacts=None, client_note: str = "") -> dict:
        ns = self._namespace()
        with self._user_lock(ns):
            path = self._path(run_id)  # existence and namespace are checked before any ACK state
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
                return {**current["handback_ack"], "handback_state": "acked", "idempotent_replay": True}
            receipt = {
                "run_id": run_id,
                "user_namespace": ns,
                "manifest_sha256": manifest_sha256,
                "client_saved_confirmed": True,
                "verified_artifact_count": len(expected) if verified_artifacts is not None else None,
                "client_note": client_note,
                "acked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            receipt["ack_receipt_sha256"] = hashlib.sha256(json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            _atomic_write_private_json(self._assert_contained(ack_path), receipt)
            return {**receipt, "handback_state": "acked", "idempotent_replay": False}

    def artifact_path(self, run_id, name):
        run_dir = self._path(run_id)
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
        if name in TIPPING_CONTOUR_ARTIFACTS:
            assert_tipping_contour_enabled()
        candidate = run_dir / name
        resolved = self._assert_run_artifact_contained(run_dir, candidate)
        if name not in self.artifacts(run_id):
            raise ContractError("ARTIFACT_NOT_FOUND", "ARTIFACT_NOT_FOUND: artifact is unavailable for this run")
        if os.path.islink(candidate) or not resolved.is_file():
            raise ContractError("ARTIFACT_NOT_FOUND", "ARTIFACT_NOT_FOUND: artifact is unavailable")
        return resolved

    def read_artifact_snapshot(self, run_id: str, name: str, *, artifact_name: str, mode: str = "text", offset: int = 0, limit: int = MCP_CHUNK_BYTES) -> dict:
        """Read and encode one allowed artifact version under the namespace lock."""
        ns = self._namespace()
        with self._user_lock(ns):
            if mode not in ("text", "json", "base64_chunk"):
                raise ContractError("INVALID_EXPORT_MODE", "[INVALID_EXPORT_MODE] mode must be text, json, or base64_chunk")
            if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MCP_CHUNK_BYTES:
                raise ContractError("INVALID_RANGE", "offset/limit outside allowed range")
            raw = self.artifact_path(run_id, name).read_bytes()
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
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MCP_CHUNK_BYTES:
            raise ContractError("INVALID_RANGE", "offset/limit outside allowed range")
        path = self.artifact_path(run_id, name)
        self._assert_contained(path)
        size = path.stat().st_size
        if offset > size:
            raise ContractError("INVALID_RANGE", "offset exceeds artifact size")
        with path.open("rb") as stream:
            stream.seek(offset)
            chunk = stream.read(limit)
        return {
            "name": name,
            "offset": offset,
            "total_bytes": size,
            "next_offset": offset + len(chunk),
            "encoding": "base64",
            "data": base64.b64encode(chunk).decode("ascii"),
        }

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
                ingest_user_cohort(sess["cohort_path"], mapping, out_dir=work / "ingest", target_rct=target_rct)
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
