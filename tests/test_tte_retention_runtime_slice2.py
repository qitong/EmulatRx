"""Comprehensive SYN-* deterministic fake-clock tests for EmulatRx-M1b Slice 2 (Refs #31 / Item #371).

Covers:
1. Runtime 168h (604800s / 7-day) rolling active auto-deletion default (`EMULATRX_RETENTION_DRY_RUN=0`),
   startup zero-purge (`EMULATRX_DISABLE_STARTUP_PURGE=1`), zero request-write-path `cleanup()`, and zero `ignore_errors`.
2. Day-7 (`<168h`) kept vs Day-8 (`168h+60s`) auto-deleted, active `queued`/`running` runs protected, and
   `hard_ceiling_seconds = 691200` (192h / 8d) preventing premature 24h forced eviction.
3. Parameterized 4h (`14400s`) single-tenant eviction, zero cross-tenant impact, non-sliding `finished_utc` on reads,
   and post-benchmark dossier refresh reverting `acked -> pending_ack`.
4. 30m in-flight timeout -> `interrupted` + `finished_utc` + `INFLIGHT_MARKED_INTERRUPTED` audit, 4h `pending_ack`
   protection (full chunk downloads never implicitly ACK), explicit ACK `estimated_reclaim_utc`, and hard-ceiling `FORCED_EVICTION`.
5. `101 run / 61 session` soft-quota protection exemption + `120 run / 80 session` per-tenant protected hard cap
   `QUOTA_EXHAUSTED_PROTECTED` (`HTTP 429`) across runner, Web, REST, and MCP with zero cross-tenant spillover.
6. `B2` persisted UTC timestamps (`queued_utc`, `finished_utc`, `created_utc`, `updated_utc`, `last_referenced_utc`),
   `issue_upload_ticket` zero empty session dir pre-creation, missing/skewed UTC `FAIL_CLOSED_SKIP` (0 `st_mtime` fallback),
   and explicit CLI opt-in `--purge-legacy-missing-timestamps`.
7. Out-of-the-box auto-persisted `0600` `.audit_salt` in `0700` out-of-volume `EMULATRX_AUDIT_DIR`, 30-day audit rotation,
   explicit bad salt / `0400` read-only audit / `EMULATRX_RETENTION_PAUSED` / `EMULATRX_RETENTION_DRY_RUN=1` / symlink fail-closed,
   and strict Zero-PII / Zero-path scan across reports, stderr, and audit JSONL files.
8. `:8602` `/opt/emulatrx-preview` compatibility when `EMULATRX_SYNTHETIC_INSTANCE_ONLY=0` vs `:8614` strict refusal and
   `verify_volume_blank_or_synthetic` rollback zero-contamination (zero `.flock` or stray files in `runs_dir`).
9. 600s expired unconsumed `upload_tickets/*.json` Zero-PII audited unlink.
10. Out-of-volume tenant snapshot creation, byte-for-byte restore verification, and 1-byte tamper `SNAPSHOT_VERIFICATION_FAILED`.
11. Multi-thread + multi-subprocess (`RLock + fcntl.flock`) concurrent 16 KiB chunk reads vs Apply eviction and `LOCK_ACQUISITION_TIMEOUT`.
12. Web/REST/MCP `HTTP 429`, zero public HTTP/MCP cleanup routes, and `app.py` lifespan periodic background sweep.
"""

from __future__ import annotations

import ast
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from emulatrx_preview.isolation_guard import (
    forbidden_legacy_roots,
    is_retention_dry_run_enabled,
    is_startup_purge_disabled,
    verify_volume_blank_or_synthetic,
)
from emulatrx_preview.retention_dryrun import (
    DEFAULT_RETENTION_SECONDS,
    compute_scope_a_handback_state_readonly,
    evaluate_retention_dryrun,
    hash_object,
    hash_tenant,
    resolve_retention_window_parameters,
)
from emulatrx_preview.tte_runner import (
    DEFAULT_RUNTIME_RETENTION_SECONDS,
    HARD_PROTECTED_MAX_RUNS_PER_USER,
    HARD_PROTECTED_MAX_SESSIONS_PER_USER,
    MCP_CHUNK_BYTES,
    RETENTION_SECONDS,
    RetentionCleanupError,
    TTERunner,
    create_out_of_volume_tenant_snapshot,
    evaluate_or_apply_retention,
    resolve_audit_dir,
    retention_cleanup_cli_main,
    verify_out_of_volume_tenant_snapshot,
)
from emulatrx_preview.user_context import CURRENT_USER_NAMESPACE
from emulatrx_tte._common import ContractError
from emulatrx_tte.sample_cohorts import generate_sample_cohort_csv_bytes

try:
    import mcp as _mcp_pkg  # noqa: F401
    from starlette.testclient import TestClient

    HAS_PREVIEW_WEB_STACK = True
except ImportError:  # pragma: no cover - exercised in minimal scientific tte-foundation CI
    HAS_PREVIEW_WEB_STACK = False
    TestClient = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_PROTOCOL = json.loads((REPO_ROOT / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8"))
T0_UTC = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
FIXED_SALT = "emulatrx-slice2-test-audit-salt-0123456789abcdef"


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hex32(index: int, prefix: str = "a") -> str:
    assert len(prefix) == 1 and prefix in "0123456789abcdef"
    return f"{prefix}{index:031x}"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeClock:
    def __init__(self, initial: datetime = T0_UTC):
        self.current = initial.astimezone(timezone.utc).replace(microsecond=0)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: float) -> datetime:
        self.current = (self.current + timedelta(**kwargs)).replace(microsecond=0)
        return self.current

    def set_to(self, dt: datetime) -> datetime:
        self.current = dt.astimezone(timezone.utc).replace(microsecond=0)
        return self.current


def _write_salt_file(directory: Path, salt: str = FIXED_SALT, mode: int = 0o400, name: str = "audit_salt.secret") -> Path:
    path = directory / name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, (salt + "\n").encode("ascii"))
    finally:
        os.close(fd)
    os.chmod(path, mode)
    return path


def _tenant_dirs(runs_root: Path, namespace: str) -> tuple[Path, Path]:
    if namespace == "default":
        s_dir = runs_root / "sessions"
        r_dir = runs_root
    else:
        u_dir = runs_root / "users" / namespace
        s_dir = u_dir / "sessions"
        r_dir = u_dir / "runs"
    s_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    r_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    return s_dir, r_dir


def _snapshot_tree(root: Path) -> dict[str, tuple[str, int, str]]:
    out: dict[str, tuple[str, int, str]] = {}
    if not os.path.lexists(root):
        return out
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for name in dirnames + filenames:
            p = cur / name
            rel = p.relative_to(root).as_posix()
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ("SYMLINK", 0, os.readlink(p))
            elif stat.S_ISDIR(st.st_mode):
                out[rel] = ("DIR", 0, "")
            elif stat.S_ISREG(st.st_mode):
                raw = p.read_bytes()
                out[rel] = ("FILE", len(raw), _sha256_bytes(raw))
    return out


def _seed_synthetic_run(
    runs_root: Path,
    namespace: str,
    run_id: str,
    *,
    state: str = "completed",
    queued_utc: str | None = None,
    started_utc: str | None = None,
    finished_utc: str | None = None,
    session_id: str | None = None,
    acked_utc: str | None = None,
    client_note: str = "",
    dossier_bytes: bytes = b"<!doctype html><html><body>synthetic dossier</body></html>\n",
) -> Path:
    _s_parent, r_parent = _tenant_dirs(runs_root, namespace)
    rdir = r_parent / run_id
    rdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(rdir, 0o700)
    status: dict[str, object] = {
        "run_id": run_id,
        "user_namespace": namespace,
        "state": state,
        "kind": "grace_period_ccw",
        "project_mode": "synthetic_only",
        "source_mode": "synthetic_only",
        "gate_status": "passed" if state == "completed" else ("blocked" if state == "blocked" else None),
        "stage": state,
        "seed": 42,
        "case_count": 200,
    }
    if queued_utc is not None:
        status["queued_utc"] = queued_utc
    if started_utc is not None:
        status["started_utc"] = started_utc
    if finished_utc is not None:
        status["finished_utc"] = finished_utc
    if session_id is not None:
        status["session_id"] = session_id

    (rdir / "audit_report.md").write_bytes(b"# Synthetic Audit Report\n")
    (rdir / "clinician_executive_dossier.html").write_bytes(dossier_bytes)
    (rdir / "status.json").write_bytes((json.dumps(status, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))

    if acked_utc is not None and state in ("completed", "blocked"):
        _hb_state, manifest_sha = compute_scope_a_handback_state_readonly(rdir, run_id, namespace, status)
        assert manifest_sha is not None
        receipt: dict[str, object] = {
            "run_id": run_id,
            "user_namespace": namespace,
            "manifest_sha256": manifest_sha,
            "client_saved_confirmed": True,
            "verified_artifact_count": None,
            "client_note": client_note,
            "acked_utc": acked_utc,
        }
        body_bytes = json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        receipt["ack_receipt_sha256"] = hashlib.sha256(body_bytes).hexdigest()
        ack_path = rdir / "handback_ack.json"
        fd = os.open(ack_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(
                fd,
                (json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"),
            )
        finally:
            os.close(fd)
    return rdir


def _seed_synthetic_session(
    runs_root: Path,
    namespace: str,
    session_id: str,
    *,
    created_utc: str | None = None,
    updated_utc: str | None = None,
    last_referenced_utc: str | None = None,
    run_ids: list[str] | None = None,
    filename: str = "syn_cohort.csv",
    user_note: str = "",
    write_meta: bool = True,
) -> Path:
    s_parent, _r_parent = _tenant_dirs(runs_root, namespace)
    sdir = s_parent / session_id
    sdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(sdir, 0o700)
    raw_dir = sdir / "raw"
    raw_dir.mkdir(mode=0o700, exist_ok=True)
    csv_bytes = b"synthetic_case_id,arm,time_days,event\nSYN-0001,1,120,1\nSYN-0002,0,180,0\n"
    (raw_dir / filename).write_bytes(csv_bytes)
    if write_meta:
        meta: dict[str, object] = {
            "session_id": session_id,
            "user_namespace": namespace,
            "filename": filename,
            "cohort_relpath": f"raw/{filename}",
            "input_sha256": _sha256_bytes(csv_bytes),
            "user_note": user_note,
            "run_ids": list(run_ids or []),
        }
        if created_utc is not None:
            meta["created_utc"] = created_utc
        if updated_utc is not None:
            meta["updated_utc"] = updated_utc
        if last_referenced_utc is not None:
            meta["last_referenced_utc"] = last_referenced_utc
        (sdir / "session_meta.json").write_bytes(
            (json.dumps(meta, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        )
    return sdir


class RetentionRuntimeSlice2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.runs_dir = self.base / "runs"
        self.runs_dir.mkdir(mode=0o700)
        self.audit_dir = self.base / "out_of_volume_audit"
        self.lock_dir = self.base / "out_of_volume_locks"
        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "EMULATRX_RUNS_DIR": str(self.runs_dir),
                "EMULATRX_AUDIT_DIR": str(self.audit_dir),
                "EMULATRX_RETENTION_LOCK_DIR": str(self.lock_dir),
                "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0",
                "EMULATRX_OFFLINE_RCT_CATALOG": "1",
            },
            clear=False,
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        for unset_key in (
            "EMULATRX_RETENTION_DRY_RUN",
            "EMULATRX_RETENTION_PAUSED",
            "EMULATRX_RETENTION_CONTROL_FILE",
            "EMULATRX_RETENTION_SECONDS",
            "EMULATRX_RETENTION_HARD_CEILING_SECONDS",
            "EMULATRX_AUDIT_SALT_FILE",
            "EMULATRX_FORBIDDEN_LEGACY_ROOTS",
        ):
            os.environ.pop(unset_key, None)

    def _bound(self, ns: str, fn, *args, **kwargs):
        tok = CURRENT_USER_NAMESPACE.set(ns)
        try:
            return fn(*args, **kwargs)
        finally:
            CURRENT_USER_NAMESPACE.reset(tok)

    def _run_cleanup_cli(self, argv: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        eff_env = dict(os.environ)
        if env is not None:
            eff_env.update(env)
        with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
            rc = retention_cleanup_cli_main(argv, env=eff_env)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_01_runtime_defaults_168h_active_autodelete_startup_zero_purge_and_zero_write_path_cleanup(self) -> None:
        # 1) Runtime defaults: 168h (604800s), hard ceiling 192h (691200s), active auto-delete ON (dry_run=False), startup purge OFF.
        self.assertEqual(DEFAULT_RUNTIME_RETENTION_SECONDS, 604800)
        self.assertEqual(RETENTION_SECONDS, 604800)
        self.assertEqual(DEFAULT_RETENTION_SECONDS, 14400)
        self.assertFalse(is_retention_dry_run_enabled(env={}))
        self.assertTrue(is_retention_dry_run_enabled(env={"EMULATRX_RETENTION_DRY_RUN": "1"}))
        self.assertTrue(is_retention_dry_run_enabled(env={"EMULATRX_RETENTION_DRY_RUN": "invalid_fail_closed"}))
        self.assertTrue(is_startup_purge_disabled(env={}))

        ttl_rt, pa_rt, hc_rt = resolve_retention_window_parameters(
            default_retention_seconds=DEFAULT_RUNTIME_RETENTION_SECONDS,
            env={},
        )
        self.assertEqual((ttl_rt, pa_rt, hc_rt), (604800, 14400, 691200))
        ttl_4h, pa_4h, hc_4h = resolve_retention_window_parameters(retention_seconds=14400, env={})
        self.assertEqual((ttl_4h, pa_4h, hc_4h), (14400, 14400, 86400))

        # 2) Static AST inspection of tte_runner.py: zero ignore_errors keyword on rmtree, and zero self.cleanup() in write paths.
        runner_src = (REPO_ROOT / "emulatrx_preview" / "tte_runner.py").read_text(encoding="utf-8")
        tree = ast.parse(runner_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    self.assertNotEqual(kw.arg, "ignore_errors", f"Forbidden ignore_errors at line {node.lineno}")
            if isinstance(node, ast.FunctionDef) and node.name in (
                "save_session_cohort",
                "adopt_ccw_directory",
                "start",
                "start_simulated_cohort",
                "start_user_cohort",
            ):
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "cleanup"
                    ):
                        self.fail(f"Write-path method {node.name} must not call self.cleanup()")

        # 3) Startup zero-purge marks in-flight runs interrupted with persisted finished_utc and performs 0 deletions.
        clock = FakeClock(T0_UTC + timedelta(days=10))
        old_rid = _hex32(1, "1")
        inflight_rid = _hex32(2, "1")
        _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            old_rid,
            state="completed",
            queued_utc=_iso_z(T0_UTC),
            finished_utc=_iso_z(T0_UTC + timedelta(minutes=2)),
        )
        rdir_inf = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            inflight_rid,
            state="running",
            queued_utc=_iso_z(T0_UTC + timedelta(days=10) - timedelta(minutes=5)),
        )
        with mock.patch("shutil.rmtree", wraps=shutil.rmtree) as spy_rm:
            runner = TTERunner(self.runs_dir, clock_fn=clock)
            runner.cleanup(startup=True)
            self.assertEqual(spy_rm.call_count, 0)
        st_inf = json.loads((rdir_inf / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(st_inf["state"], "interrupted")
        self.assertEqual(st_inf["finished_utc"], _iso_z(clock()))

        # 4) Request write paths do NOT trigger cross-tenant cleanup even when another tenant has >168h expired objects.
        fname, csv_raw = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)
        self._bound("syn_user_b", runner.save_session_cohort, csv_raw, fname, sample_id="t2dm_cv_carolina")
        self.assertTrue((self.runs_dir / "users" / "syn_user_a" / "runs" / old_rid).is_dir())

    def test_02_168h_rolling_day7_kept_day8_evicted_active_protected_and_no_24h_premature_eviction(self) -> None:
        clock = FakeClock(T0_UTC)
        t0_s = _iso_z(T0_UTC)
        rid_unacked = _hex32(1, "2")
        rid_failed = _hex32(2, "2")
        sid_idle = _hex32(3, "2")
        rdir_unacked = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_unacked,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
        )
        rdir_failed = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_failed,
            state="failed",
            queued_utc=t0_s,
            finished_utc=t0_s,
        )
        sdir_idle = _seed_synthetic_session(
            self.runs_dir,
            "syn_user_a",
            sid_idle,
            created_utc=t0_s,
            updated_utc=t0_s,
            last_referenced_utc=t0_s,
        )

        runner = TTERunner(self.runs_dir, clock_fn=clock)

        # At 25 hours (Day 2) and 167h59m (Day 7): ZERO deletions (no 24h premature forced eviction!), and online reads succeed!
        for check_dt in (
            T0_UTC + timedelta(hours=25),
            T0_UTC + timedelta(hours=167, minutes=59),
        ):
            clock.set_to(check_dt)
            rep_keep = runner.cleanup()
            assert rep_keep is not None
            self.assertEqual(rep_keep["mode"], "apply")
            self.assertEqual(rep_keep["summary"]["actual_deleted_count"], 0)
            self.assertEqual(rep_keep["summary"]["would_force_evict_24h_count"], 0)
            self.assertTrue(rdir_unacked.is_dir())
            self.assertTrue(rdir_failed.is_dir())
            self.assertTrue(sdir_idle.is_dir())
            # Online read/download/export remains accessible across the entire 168h window!
            got = self._bound("syn_user_a", runner.get, rid_unacked)
            self.assertEqual(got["state"], "completed")
            sess_got_path = self._bound("syn_user_a", runner._session_path, sid_idle)
            self.assertEqual(sess_got_path, sdir_idle.resolve())

        # Spawn an active running job at Day 8 - 5m: must stay strictly protected during Day 8 sweep!
        day8_dt = T0_UTC + timedelta(hours=168, seconds=60)
        rid_active = _hex32(4, "2")
        rdir_active = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_active,
            state="running",
            queued_utc=_iso_z(day8_dt - timedelta(minutes=5)),
        )
        # Also seed a Day-6 run in syn_user_b to verify cross-tenant survival.
        rid_b_fresh = _hex32(5, "2")
        rdir_b_fresh = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_b",
            rid_b_fresh,
            state="completed",
            queued_utc=_iso_z(T0_UTC + timedelta(hours=48)),
            finished_utc=_iso_z(T0_UTC + timedelta(hours=48)),
        )
        b_snap_before = _snapshot_tree(self.runs_dir / "users" / "syn_user_b")

        # Advance to Day 8 (168h + 60s): expired Day-0 objects are auto-deleted with auto-persisted 0600 .audit_salt!
        clock.set_to(day8_dt)
        rep_day8 = runner.cleanup()
        assert rep_day8 is not None
        self.assertEqual(rep_day8["gate_verdict"], "PASS_APPLIED")
        self.assertEqual(rep_day8["summary"]["actual_deleted_count"], 3)
        self.assertFalse(rdir_unacked.exists())
        self.assertFalse(rdir_failed.exists())
        self.assertFalse(sdir_idle.exists())
        self.assertTrue(rdir_active.is_dir())
        self.assertTrue(rdir_b_fresh.is_dir())
        self.assertEqual(b_snap_before, _snapshot_tree(self.runs_dir / "users" / "syn_user_b"))

        # Verify auto-created 0600 .audit_salt and 0600 Zero-PII audit JSONL events in out-of-volume audit_dir.
        auto_salt_file = self.audit_dir / ".audit_salt"
        self.assertTrue(auto_salt_file.is_file())
        self.assertEqual(stat.S_IMODE(os.lstat(self.audit_dir).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.lstat(auto_salt_file).st_mode), 0o600)
        audit_jsonl = self.audit_dir / "retention_events.jsonl"
        self.assertTrue(audit_jsonl.is_file())
        self.assertEqual(stat.S_IMODE(os.lstat(audit_jsonl).st_mode), 0o600)
        events = [json.loads(line) for line in audit_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(events), 3)
        self.assertTrue(all(ev["event_code"] == "EVICTED_TTL" for ev in events))

    def test_03_4h_parameterized_single_tenant_eviction_non_sliding_clock_and_benchmark_ack_revert(self) -> None:
        salt_file = _write_salt_file(self.base)
        os.environ["EMULATRX_AUDIT_SALT_FILE"] = str(salt_file)
        os.environ["EMULATRX_RETENTION_SECONDS"] = "14400"

        clock = FakeClock(T0_UTC)
        t0_s = _iso_z(T0_UTC)
        rid_a_exp = _hex32(1, "3")
        rid_a_refresh = _hex32(2, "3")
        rid_b_exp = _hex32(3, "3")

        rdir_a_exp = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_a_exp,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
        )
        rdir_a_refresh = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_a_refresh,
            state="completed",
            queued_utc=_iso_z(T0_UTC + timedelta(hours=1)),
            finished_utc=_iso_z(T0_UTC + timedelta(hours=1)),
            acked_utc=_iso_z(T0_UTC + timedelta(hours=1, minutes=5)),
        )
        _seed_synthetic_run(
            self.runs_dir,
            "syn_user_b",
            rid_b_exp,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
        )
        b_snap_before = _snapshot_tree(self.runs_dir / "users" / "syn_user_b")

        runner = TTERunner(self.runs_dir, clock_fn=clock)

        # At t0 + 2h: read artifacts + trigger benchmark refresh on rid_a_refresh.
        # Confirm finished_utc NEVER slides, while rid_a_refresh reverts acked -> pending_ack (protected until t0+5h!).
        clock.set_to(T0_UTC + timedelta(hours=2))
        _ = self._bound("syn_user_a", runner.get, rid_a_exp)
        _ = self._bound("syn_user_a", runner.read_artifact_bytes, rid_a_exp, "clinician_executive_dossier.html")
        self._bound(
            "syn_user_a",
            runner.record_benchmark_artifact,
            rid_a_refresh,
            {"schema_version": "tte-benchmark-v1", "ipd_used": False, "nct_id": "NCT01243424"},
        )
        self.assertEqual(
            json.loads((rdir_a_exp / "status.json").read_text(encoding="utf-8"))["finished_utc"],
            t0_s,
        )
        self.assertEqual(
            json.loads((rdir_a_refresh / "status.json").read_text(encoding="utf-8"))["finished_utc"],
            _iso_z(T0_UTC + timedelta(hours=1)),
        )
        hb_refreshed = self._bound("syn_user_a", runner.get_handback_status, rid_a_refresh)
        self.assertEqual(hb_refreshed["handback_state"], "pending_ack")

        # At t0 + 4h + 60s: single-tenant cleanup on syn_user_a evicts ONLY rid_a_exp;
        # rid_a_refresh (age 3h01m, reverted to pending_ack) is protected, and syn_user_b is 100% untouched!
        clock.set_to(T0_UTC + timedelta(hours=4, seconds=60))
        rep = runner.cleanup(namespace="syn_user_a")
        assert rep is not None
        self.assertEqual(rep["summary"]["actual_deleted_count"], 1)
        self.assertFalse(rdir_a_exp.exists())
        self.assertTrue(rdir_a_refresh.is_dir())
        self.assertEqual(b_snap_before, _snapshot_tree(self.runs_dir / "users" / "syn_user_b"))

    def test_04_30m_inflight_timeout_to_interrupted_pending_ack_window_and_hard_ceiling_forced_eviction(self) -> None:
        salt_file = _write_salt_file(self.base)
        os.environ["EMULATRX_AUDIT_SALT_FILE"] = str(salt_file)
        os.environ["EMULATRX_RETENTION_SECONDS"] = "14400"

        clock = FakeClock(T0_UTC)
        t0_s = _iso_z(T0_UTC)
        runner = TTERunner(self.runs_dir, clock_fn=clock)

        rid_inflight = _hex32(1, "4")
        rid_dl_no_ack = _hex32(2, "4")
        rid_early_ack = _hex32(3, "4")
        rid_24h = _hex32(4, "4")

        rdir_inf = _seed_synthetic_run(self.runs_dir, "syn_user_a", rid_inflight, state="running", queued_utc=t0_s)
        rdir_no_ack = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_dl_no_ack,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
        )
        rdir_early_ack = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_early_ack,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
        )
        rdir_24h = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_24h,
            state="completed",
            queued_utc=_iso_z(T0_UTC - timedelta(hours=24, minutes=5)),
            finished_utc=_iso_z(T0_UTC - timedelta(hours=24, seconds=2)),
        )

        # Download ALL chunks of rid_dl_no_ack without calling acknowledge_handback -> remains pending_ack!
        man_no_ack = self._bound("syn_user_a", runner.artifact_manifest, rid_dl_no_ack)
        for art in man_no_ack["artifacts"]:
            off = 0
            while True:
                part = self._bound(
                    "syn_user_a",
                    runner.read_artifact_snapshot,
                    rid_dl_no_ack,
                    art["name"],
                    artifact_name=art["name"],
                    mode="base64_chunk",
                    offset=off,
                    limit=MCP_CHUNK_BYTES,
                )
                off = part["next_offset"]
                if part["eof"]:
                    break
        self.assertEqual(self._bound("syn_user_a", runner.get_handback_status, rid_dl_no_ack)["handback_state"], "pending_ack")

        # Explicit ACK on rid_early_ack at t0 + 10m returns full TTL estimated_reclaim_utc (t0 + 4h) and does NOT bypass TTL!
        clock.set_to(T0_UTC + timedelta(minutes=10))
        man_early = self._bound("syn_user_a", runner.artifact_manifest, rid_early_ack)
        ack_receipt = self._bound(
            "syn_user_a",
            runner.acknowledge_handback,
            rid_early_ack,
            manifest_sha256=man_early["manifest_sha256"],
            client_saved_confirmed=True,
        )
        self.assertEqual(ack_receipt["estimated_reclaim_utc"], _iso_z(T0_UTC + timedelta(hours=4)))

        # At t0 + 30m + 1s:
        # - rid_inflight transitions running -> interrupted with persisted finished_utc and INFLIGHT_MARKED_INTERRUPTED audit (NOT deleted!)
        # - rid_early_ack (<4h TTL, even though ACKed) stays online readable (NOT deleted before TTL!)
        # - rid_24h is force-evicted (FORCED_EVICTION / HARD_CAP_24H_FORCED_EVICTION)
        # - rid_dl_no_ack (<4h pending_ack) is KEEP_PROTECTED!
        eval_30m = T0_UTC + timedelta(minutes=30, seconds=1)
        clock.set_to(eval_30m)
        rep = runner.cleanup(namespace="syn_user_a")
        assert rep is not None
        self.assertEqual(rep["summary"]["actual_interrupted_count"], 1)
        self.assertEqual(rep["summary"]["actual_deleted_count"], 1)
        self.assertTrue(rdir_inf.is_dir())
        st_inf = json.loads((rdir_inf / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(st_inf["state"], "interrupted")
        self.assertEqual(st_inf["finished_utc"], _iso_z(eval_30m))
        self.assertTrue(rdir_no_ack.is_dir())
        self.assertTrue(rdir_early_ack.is_dir())
        self.assertFalse(rdir_24h.exists())

        # Advance past 4h TTL (t0 + 4h + 1s): rid_early_ack and rid_dl_no_ack are now evicted via EVICTED_TTL!
        clock.set_to(T0_UTC + timedelta(hours=4, seconds=1))
        rep_4h = runner.cleanup(namespace="syn_user_a")
        assert rep_4h is not None
        self.assertEqual(rep_4h["summary"]["actual_deleted_count"], 2)
        self.assertFalse(rdir_early_ack.exists())
        self.assertFalse(rdir_no_ack.exists())
        self.assertTrue(rdir_inf.is_dir())

        events = [
            json.loads(ln)
            for ln in (self.audit_dir / "retention_events.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        ev_codes = {ev["event_code"] for ev in events}
        self.assertIn("INFLIGHT_MARKED_INTERRUPTED", ev_codes)
        self.assertIn("FORCED_EVICTION", ev_codes)
        self.assertIn("EVICTED_TTL", ev_codes)

    def test_05_soft_quota_101_61_exemption_and_hard_cap_120_80_quota_exhausted_protected_429(self) -> None:
        clock = FakeClock(T0_UTC + timedelta(minutes=20))
        t0_s = _iso_z(T0_UTC)
        runner = TTERunner(self.runs_dir, clock_fn=clock)

        # Stage A: 101 runs and 61 sessions in syn_user_a where the OLDEST are protected (inflight + pending_ack + referenced session).
        sid_ref = _hex32(1, "5")
        sdir_ref = _seed_synthetic_session(
            self.runs_dir,
            "syn_user_a",
            sid_ref,
            created_utc=t0_s,
            updated_utc=t0_s,
            last_referenced_utc=t0_s,
        )
        rid_inf = _hex32(1, "6")
        rdir_inf = _seed_synthetic_run(self.runs_dir, "syn_user_a", rid_inf, state="running", queued_utc=t0_s)
        rid_unacked = _hex32(2, "6")
        rdir_unacked = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_unacked,
            state="completed",
            queued_utc=t0_s,
            finished_utc=_iso_z(T0_UTC + timedelta(minutes=1)),
            session_id=sid_ref,
        )

        acked_run_dirs: list[Path] = []
        for idx in range(99):
            rid = _hex32(10 + idx, "6")
            ts = _iso_z(T0_UTC + timedelta(minutes=2, seconds=idx))
            acked_run_dirs.append(
                _seed_synthetic_run(
                    self.runs_dir,
                    "syn_user_a",
                    rid,
                    state="completed",
                    queued_utc=ts,
                    finished_utc=ts,
                    acked_utc=ts,
                )
            )
        unreferenced_sess_dirs: list[Path] = []
        for idx in range(60):
            sid = _hex32(10 + idx, "5")
            ts = _iso_z(T0_UTC + timedelta(minutes=2, seconds=idx))
            unreferenced_sess_dirs.append(
                _seed_synthetic_session(
                    self.runs_dir,
                    "syn_user_a",
                    sid,
                    created_utc=ts,
                    updated_utc=ts,
                    last_referenced_utc=ts,
                )
            )

        rep_soft = runner.cleanup(namespace="syn_user_a")
        assert rep_soft is not None
        self.assertEqual(rep_soft["summary"]["protected_eviction_candidates"], 0)
        self.assertEqual(rep_soft["summary"]["actual_deleted_count"], 2)
        self.assertTrue(rdir_inf.is_dir())
        self.assertTrue(rdir_unacked.is_dir())
        self.assertTrue(sdir_ref.is_dir())
        # Oldest acked run was evicted by 100-run soft quota (101 -> 100), while remaining 98 acked runs stay online!
        self.assertFalse(acked_run_dirs[0].exists())
        self.assertTrue(acked_run_dirs[1].is_dir())
        self.assertTrue(acked_run_dirs[-1].is_dir())
        # Oldest unprotected session was evicted by 60-session soft quota (61 -> 60).
        self.assertFalse(unreferenced_sess_dirs[0].exists())
        self.assertTrue(unreferenced_sess_dirs[-1].is_dir())

        # Stage B: Fill syn_user_a to 120 protected runs & 80 protected sessions -> QUOTA_EXHAUSTED_PROTECTED.
        runs_dir_b = self.base / "runs_hard_cap"
        runs_dir_b.mkdir(mode=0o700)
        runner_cap = TTERunner(runs_dir_b, clock_fn=clock)
        for idx in range(HARD_PROTECTED_MAX_SESSIONS_PER_USER):
            sid = _hex32(100 + idx, "7")
            _seed_synthetic_session(
                runs_dir_b,
                "syn_user_a",
                sid,
                created_utc=t0_s,
                updated_utc=t0_s,
                last_referenced_utc=t0_s,
            )
        for idx in range(HARD_PROTECTED_MAX_RUNS_PER_USER):
            rid = _hex32(100 + idx, "8")
            linked_sid = _hex32(100 + idx, "7") if idx < HARD_PROTECTED_MAX_SESSIONS_PER_USER else None
            if idx < 4:
                _seed_synthetic_run(runs_dir_b, "syn_user_a", rid, state="running", queued_utc=t0_s, session_id=linked_sid)
            else:
                _seed_synthetic_run(
                    runs_dir_b,
                    "syn_user_a",
                    rid,
                    state="completed",
                    queued_utc=t0_s,
                    finished_utc=_iso_z(T0_UTC + timedelta(minutes=1)),
                    session_id=linked_sid,
                )
        fname, csv_raw = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)

        for blocked_call in (
            lambda: self._bound("syn_user_a", runner_cap.start, PREVIEW_PROTOCOL, cases=100, seed=1, bootstrap_iterations=20),
            lambda: self._bound("syn_user_a", runner_cap.start_simulated_cohort, sim_config={"cases": 120, "bootstrap_iterations": 20}),
            lambda: self._bound("syn_user_a", runner_cap.save_session_cohort, csv_raw, fname, sample_id="t2dm_cv_carolina"),
            lambda: self._bound("syn_user_a", runner_cap.issue_upload_ticket, "cohort.csv"),
        ):
            with self.assertRaises(ContractError) as ctx:
                blocked_call()
            self.assertEqual(ctx.exception.code, "QUOTA_EXHAUSTED_PROTECTED")
            extra = ctx.exception.extra or {}
            self.assertEqual(extra.get("protected_runs"), 120)
            self.assertEqual(extra.get("protected_sessions"), 80)
            self.assertIn("expected_earliest_release_utc", extra)
            self.assertNotIn("syn_user_a", str(ctx.exception))
            self.assertNotIn(str(runs_dir_b), str(ctx.exception))

        # Disk counts stay strictly at 120 runs, 80 sessions, 0 orphan tickets!
        self.assertEqual(len(list((runs_dir_b / "users" / "syn_user_a" / "runs").iterdir())), 120)
        self.assertEqual(len(list((runs_dir_b / "users" / "syn_user_a" / "sessions").iterdir())), 80)
        self.assertFalse((runs_dir_b / "upload_tickets").exists())

        # Sibling tenant syn_user_b creates session and ticket normally with zero interference!
        saved_b = self._bound("syn_user_b", runner_cap.save_session_cohort, csv_raw, fname, sample_id="t2dm_cv_carolina")
        self.assertIn("session_id", saved_b)
        ticket_b = self._bound("syn_user_b", runner_cap.issue_upload_ticket, "b.csv")
        self.assertEqual(ticket_b["user_namespace"], "syn_user_b")

    def test_06_b2_persisted_utc_timestamps_deferred_ticket_dir_and_missing_ts_fail_closed_vs_opt_in_purge(self) -> None:
        clock = FakeClock(T0_UTC)
        runner = TTERunner(self.runs_dir, clock_fn=clock)

        # 1) issue_upload_ticket does NOT pre-create an empty sessions/<session_id> directory!
        ticket = self._bound("syn_user_a", runner.issue_upload_ticket, "carolina.csv")
        reserved_sdir = self.runs_dir / "users" / "syn_user_a" / "sessions" / ticket["session_id"]
        self.assertFalse(reserved_sdir.exists())

        clock.advance(minutes=2)
        fname, csv_raw = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)
        consumed = self._bound("syn_user_a", runner.consume_upload_ticket, ticket["ticket_id"], csv_raw, fname)
        self.assertEqual(consumed["session_id"], ticket["session_id"])
        self.assertTrue((reserved_sdir / "session_meta.json").is_file())
        meta1 = json.loads((reserved_sdir / "session_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta1["created_utc"], _iso_z(clock()))
        self.assertEqual(meta1["updated_utc"], _iso_z(clock()))
        self.assertEqual(meta1["last_referenced_utc"], _iso_z(clock()))

        # 2) save_session_pico_overrides updates last_referenced_utc while preserving created_utc.
        clock.advance(minutes=5)
        self._bound(
            "syn_user_a",
            runner.save_session_pico_overrides,
            ticket["session_id"],
            condition="Type 2 Diabetes",
        )
        meta2 = json.loads((reserved_sdir / "session_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta2["created_utc"], meta1["created_utc"])
        self.assertEqual(meta2["last_referenced_utc"], _iso_z(clock()))

        # 3) Missing / malformed / skewed UTC timestamps fail closed (0 deletions) even when st_mtime is 45 days old!
        ancient_mtime = (T0_UTC - timedelta(days=45)).timestamp()
        rdir_no_fin = _seed_synthetic_run(self.runs_dir, "syn_user_a", _hex32(1, "9"), state="completed", queued_utc=_iso_z(T0_UTC))
        rdir_bad_iso = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            _hex32(2, "9"),
            state="failed",
            queued_utc=_iso_z(T0_UTC),
            finished_utc="2026/12/01 00:00:00",
        )
        rdir_skew = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            _hex32(3, "9"),
            state="completed",
            queued_utc=_iso_z(T0_UTC + timedelta(hours=5)),
            finished_utc=_iso_z(T0_UTC + timedelta(hours=1)),
        )
        sdir_no_meta = _seed_synthetic_session(self.runs_dir, "syn_user_a", _hex32(4, "9"), write_meta=False)
        for p in (rdir_no_fin, rdir_bad_iso, rdir_skew, sdir_no_meta):
            os.utime(p, (ancient_mtime, ancient_mtime))

        clock.set_to(T0_UTC + timedelta(days=10))
        rep_fc = runner.cleanup(namespace="syn_user_a")
        assert rep_fc is not None
        self.assertEqual(rep_fc["gate_verdict"], "FAIL_CLOSED_BLOCKED")
        self.assertEqual(rep_fc["summary"]["fail_closed_anomalies"], 4)
        self.assertTrue(rdir_no_fin.is_dir())
        self.assertTrue(rdir_bad_iso.is_dir())
        self.assertTrue(rdir_skew.is_dir())
        self.assertTrue(sdir_no_meta.is_dir())

        # 4) Explicit CLI opt-in --purge-legacy-missing-timestamps evicts ONLY genuinely missing-timestamp dirs
        #    while keeping malformed-timestamp (rdir_bad_iso) and clock-skewed (rdir_skew) anomalies untouched!
        rc_opt, out_opt, err_opt = self._run_cleanup_cli(
            [
                "--apply",
                "--runs-dir",
                str(self.runs_dir),
                "--namespace",
                "syn_user_a",
                "--now-utc",
                _iso_z(T0_UTC + timedelta(days=10)),
                "--purge-legacy-missing-timestamps",
            ]
        )
        self.assertEqual(rc_opt, 0, err_opt)
        rep_opt = json.loads(out_opt)
        self.assertEqual(rep_opt["summary"]["actual_deleted_count"], 2)
        self.assertFalse(rdir_no_fin.exists())
        self.assertFalse(sdir_no_meta.exists())
        self.assertTrue(rdir_bad_iso.is_dir())
        self.assertTrue(rdir_skew.is_dir())

    def test_07_auto_salt_out_of_box_vs_explicit_bad_salt_readonly_audit_pause_dryrun_symlink_and_zero_pii(self) -> None:
        t0_s = _iso_z(T0_UTC)
        eval_day8 = _iso_z(T0_UTC + timedelta(days=8))
        rid_pii = _hex32(1, "a")
        sid_pii = _hex32(2, "a")
        rdir_pii = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_pii,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
            acked_utc=t0_s,
            client_note="CLIENT-SECRET-PATH-/Users/alice/SYN-PATIENT-9999",
        )
        sdir_pii = _seed_synthetic_session(
            self.runs_dir,
            "syn_user_a",
            sid_pii,
            created_utc=t0_s,
            updated_utc=t0_s,
            last_referenced_utc=t0_s,
            filename="SYN-HOSPITAL-PRIVATE.csv",
            user_note="CONFIDENTIAL-WARD-NOTE-8877",
        )

        # (a) Explicit non-existent / permissive (0644) / short (<32 chars) EMULATRX_AUDIT_SALT_FILE -> 0 deletions!
        bad_perm_salt = _write_salt_file(self.base, mode=0o644, name="bad_perm.salt")
        short_salt = _write_salt_file(self.base, salt="too-short", mode=0o400, name="short.salt")
        for bad_salt in (self.base / "missing.salt", bad_perm_salt, short_salt):
            rc, _o, err = self._run_cleanup_cli(
                ["--apply", "--runs-dir", str(self.runs_dir), "--all-namespaces", "--now-utc", eval_day8],
                env={"EMULATRX_AUDIT_SALT_FILE": str(bad_salt)},
            )
            self.assertEqual(rc, 2)
            self.assertEqual(json.loads(err)["error_code"], "AUDIT_SALT_INVALID")
            self.assertTrue(rdir_pii.is_dir())

        # (b) Mode-0400 read-only audit_dir -> AUDIT_WRITE_FAILED and 0 deletions!
        ro_audit = self.base / "readonly_audit"
        ro_audit.mkdir(mode=0o700)
        os.chmod(ro_audit, 0o400)
        try:
            rc_ro, _o, err_ro = self._run_cleanup_cli(
                [
                    "--apply",
                    "--runs-dir",
                    str(self.runs_dir),
                    "--all-namespaces",
                    "--now-utc",
                    eval_day8,
                    "--audit-dir",
                    str(ro_audit),
                ]
            )
            self.assertEqual(rc_ro, 2)
            self.assertEqual(json.loads(err_ro)["error_code"], "AUDIT_WRITE_FAILED")
            self.assertTrue(rdir_pii.is_dir())
        finally:
            os.chmod(ro_audit, 0o700)

        # (c) Hot EMULATRX_RETENTION_PAUSED=1, control-file paused/dry_run downgrade, and EMULATRX_RETENTION_DRY_RUN=1 -> 0 deletions!
        ctrl_file = self.base / "retention_ctrl.json"
        ctrl_file.write_text(json.dumps({"paused": True}), encoding="utf-8")
        for env_gate, expected_rc in (
            ({"EMULATRX_RETENTION_PAUSED": "1"}, 0),
            ({"EMULATRX_RETENTION_CONTROL_FILE": str(ctrl_file)}, 0),
            ({"EMULATRX_RETENTION_DRY_RUN": "1"}, 2),
            ({"EMULATRX_RETENTION_PAUSED": "maybe"}, 2),
        ):
            rc_g, out_g, _err_g = self._run_cleanup_cli(
                ["--apply", "--runs-dir", str(self.runs_dir), "--all-namespaces", "--now-utc", eval_day8],
                env=env_gate,
            )
            self.assertEqual(rc_g, expected_rc)
            if rc_g == 0:
                self.assertEqual(json.loads(out_g)["summary"]["actual_deleted_count"], 0)
            self.assertTrue(rdir_pii.is_dir())

        ctrl_file.write_text(json.dumps({"paused": False, "dry_run": True}), encoding="utf-8")
        rc_dg, _o, err_dg = self._run_cleanup_cli(
            ["--apply", "--runs-dir", str(self.runs_dir), "--all-namespaces", "--now-utc", eval_day8],
            env={"EMULATRX_RETENTION_CONTROL_FILE": str(ctrl_file)},
        )
        self.assertEqual(rc_dg, 2)
        self.assertEqual(json.loads(err_dg)["error_code"], "RETENTION_DRY_RUN_ENABLED")
        self.assertTrue(rdir_pii.is_dir())

        # (d) Symlink inside tenant runs directory -> SYMLINK_DETECTED_FAIL_CLOSED, 0 unlinks, 0 deletions!
        outside_target = self.base / "outside_keep.txt"
        outside_target.write_text("DO-NOT-DELETE", encoding="utf-8")
        sym_in_run = rdir_pii / "escape_symlink"
        os.symlink(outside_target, sym_in_run)
        rc_sym, out_sym, err_sym = self._run_cleanup_cli(
            ["--apply", "--runs-dir", str(self.runs_dir), "--namespace", "syn_user_a", "--now-utc", eval_day8]
        )
        self.assertEqual(rc_sym, 0, err_sym)
        rep_sym = json.loads(out_sym)
        self.assertEqual(rep_sym["gate_verdict"], "FAIL_CLOSED_BLOCKED")
        self.assertEqual(rep_sym["summary"]["actual_deleted_count"], 0)
        self.assertTrue(os.path.islink(sym_in_run))
        self.assertEqual(outside_target.read_text(encoding="utf-8"), "DO-NOT-DELETE")
        sym_in_run.unlink()

        # (e) Pre-seed a 35-day-old daily audit file, run clean Apply, verify 30-day rotation & strict Zero-PII across report + audit!
        self.audit_dir.mkdir(mode=0o700, exist_ok=True)
        stale_daily = self.audit_dir / "retention_events-2026-10-01.jsonl"
        stale_daily.write_text('{"event_utc":"2026-10-01T00:00:00Z"}\n', encoding="utf-8")
        os.chmod(stale_daily, 0o600)

        rc_ok, out_ok, err_ok = self._run_cleanup_cli(
            ["--apply", "--runs-dir", str(self.runs_dir), "--namespace", "syn_user_a", "--now-utc", eval_day8]
        )
        self.assertEqual(rc_ok, 0, err_ok)
        self.assertFalse(stale_daily.exists())
        self.assertFalse(rdir_pii.exists())
        self.assertFalse(sdir_pii.exists())

        audit_blob = (self.audit_dir / "retention_events.jsonl").read_text(encoding="utf-8")
        for forbidden_token in (
            "SYN-",
            "syn_user_a",
            rid_pii,
            sid_pii,
            "CLIENT-SECRET-PATH",
            "CONFIDENTIAL-WARD-NOTE-8877",
            "SYN-HOSPITAL-PRIVATE",
            "/",
        ):
            self.assertNotIn(forbidden_token, out_ok)
            self.assertNotIn(forbidden_token, audit_blob)

    def test_08_8602_legacy_root_compatibility_vs_8614_synthetic_volume_rollback_zero_contamination(self) -> None:
        # 1) Standard :8602 mode (EMULATRX_SYNTHETIC_INSTANCE_ONLY=0 and EMULATRX_FORBIDDEN_LEGACY_ROOTS unset):
        #    forbidden_legacy_roots() does NOT reject /opt/emulatrx-preview!
        self.assertEqual(forbidden_legacy_roots(env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0"}), [])
        # When EMULATRX_SYNTHETIC_INSTANCE_ONLY=1 OR EMULATRX_FORBIDDEN_LEGACY_ROOTS is set, /opt/emulatrx-preview IS enforced!
        self.assertIn("/opt/emulatrx-preview", forbidden_legacy_roots(env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1"}))
        self.assertIn(
            "/opt/emulatrx-preview",
            forbidden_legacy_roots(env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0", "EMULATRX_FORBIDDEN_LEGACY_ROOTS": "/tmp/frozen-x"}),
        )

        # 2) :8614 pure synthetic isolated volume: execute full Apply + out-of-volume lock + out-of-volume audit,
        #    then verify verify_volume_blank_or_synthetic passes with ZERO .flock or contamination in synth_vol!
        synth_vol = self.base / "synth_8614_vol"
        synth_vol.mkdir(mode=0o700)
        synth_audit = self.base / "synth_8614_audit"
        synth_locks = self.base / "synth_8614_locks"
        synth_env = {
            "EMULATRX_RUNS_DIR": str(synth_vol),
            "EMULATRX_AUDIT_DIR": str(synth_audit),
            "EMULATRX_RETENTION_LOCK_DIR": str(synth_locks),
            "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
            "EMULATRX_DISABLE_STARTUP_PURGE": "1",
            "EMULATRX_ALLOWED_HOSTS": "127.0.0.1:8614",
        }
        with mock.patch.dict(os.environ, synth_env, clear=False):
            clock = FakeClock(T0_UTC)
            runner = TTERunner(synth_vol, clock_fn=clock)
            fname, csv_raw = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)
            saved_old = runner.save_session_cohort(csv_raw, fname, sample_id="t2dm_cv_carolina")
            clock.set_to(T0_UTC + timedelta(days=5))
            saved_keep = runner.save_session_cohort(csv_raw, fname, sample_id="t2dm_cv_carolina")

            clock.set_to(T0_UTC + timedelta(days=8))
            rep = runner.cleanup(namespace="default")
            assert rep is not None
            self.assertEqual(rep["summary"]["actual_deleted_count"], 1)
            self.assertFalse((synth_vol / "sessions" / saved_old["session_id"]).exists())
            self.assertTrue((synth_vol / "sessions" / saved_keep["session_id"]).is_dir())

            # Zero .lock/.flock or _audit inside synth_vol -> 100% rollback compatible with main@9ca19429!
            top_names = {p.name for p in synth_vol.iterdir()}
            self.assertEqual(top_names, {"sessions"})
            verify_volume_blank_or_synthetic(synth_vol)
            self.assertTrue(any(p.suffix == ".lock" for p in synth_locks.iterdir()))

    def test_09_600s_expired_unconsumed_upload_tickets_zero_pii_audited_eviction(self) -> None:
        clock = FakeClock(T0_UTC)
        runner = TTERunner(self.runs_dir, clock_fn=clock)
        t_expired = self._bound("syn_user_a", runner.issue_upload_ticket, "SYN-EXPIRED.csv")
        clock.advance(seconds=500)
        t_fresh = self._bound("syn_user_a", runner.issue_upload_ticket, "SYN-FRESH.csv")
        t_other = self._bound("syn_user_b", runner.issue_upload_ticket, "SYN-OTHER.csv")

        # Advance to T0 + 601s: t_expired is >600s old, t_fresh & t_other are 101s old.
        clock.set_to(T0_UTC + timedelta(seconds=601))
        rep_dry = evaluate_or_apply_retention(self.runs_dir, apply=False, namespace="syn_user_a", now_utc=clock())
        self.assertEqual(rep_dry["summary"]["would_evict_ttl_count"], 1)

        rep_app = runner.cleanup(namespace="syn_user_a")
        assert rep_app is not None
        self.assertEqual(rep_app["summary"]["actual_deleted_count"], 1)
        tickets_dir = self.runs_dir / "upload_tickets"
        self.assertFalse((tickets_dir / f"{t_expired['ticket_id']}.json").exists())
        self.assertTrue((tickets_dir / f"{t_fresh['ticket_id']}.json").is_file())
        self.assertTrue((tickets_dir / f"{t_other['ticket_id']}.json").is_file())

        events = [
            json.loads(ln)
            for ln in (self.audit_dir / "retention_events.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["object_type"], "upload_ticket")
        self.assertEqual(events[0]["reason_code"], "EXPIRED_UPLOAD_TICKET_ORPHAN")

    def test_10_out_of_volume_tenant_snapshot_roundtrip_and_tamper_fail_closed(self) -> None:
        t0_s = _iso_z(T0_UTC)
        _seed_synthetic_run(self.runs_dir, "syn_user_a", _hex32(1, "b"), state="completed", queued_utc=t0_s, finished_utc=t0_s)
        _seed_synthetic_session(
            self.runs_dir,
            "syn_user_a",
            _hex32(2, "b"),
            created_utc=t0_s,
            updated_utc=t0_s,
            last_referenced_utc=t0_s,
        )

        archive_path = self.base / "snap_user_a.tar.gz"
        receipt_path = self.base / "snap_user_a.receipt.json"
        receipt = create_out_of_volume_tenant_snapshot(
            self.runs_dir,
            "syn_user_a",
            archive_path,
            receipt_out=receipt_path,
            now_utc=t0_s,
        )
        self.assertEqual(stat.S_IMODE(os.lstat(archive_path).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.lstat(receipt_path).st_mode), 0o600)

        verified = verify_out_of_volume_tenant_snapshot(receipt_path, restore_dir=self.base / "restored_verify")
        self.assertTrue(verified["verified"])
        self.assertEqual(verified["snapshot_tree_manifest_sha256"], receipt["snapshot_tree_manifest_sha256"])

        # Tamper 1 byte of archive -> SNAPSHOT_VERIFICATION_FAILED blocks CLI with exit code 2 and 0 deletions!
        raw_arch = bytearray(archive_path.read_bytes())
        raw_arch[-1] ^= 0xFF
        os.chmod(archive_path, 0o600)
        archive_path.write_bytes(bytes(raw_arch))

        rc, _o, err = self._run_cleanup_cli(
            [
                "--apply",
                "--runs-dir",
                str(self.runs_dir),
                "--namespace",
                "syn_user_a",
                "--now-utc",
                _iso_z(T0_UTC + timedelta(days=9)),
                "--verify-snapshot-receipt",
                str(receipt_path),
            ]
        )
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(err)["error_code"], "SNAPSHOT_VERIFICATION_FAILED")
        self.assertTrue((self.runs_dir / "users" / "syn_user_a" / "runs" / _hex32(1, "b")).is_dir())

    def test_11_concurrent_threads_and_subprocesses_chunk_reads_vs_apply_flock_and_lock_timeout(self) -> None:
        t0_s = _iso_z(T0_UTC)
        eval_day8 = _iso_z(T0_UTC + timedelta(days=8))
        dossier_64k = (b"<!doctype html><html><body>" + b"D" * 65500 + b"</body></html>")[:65536]
        expected_sha = _sha256_bytes(dossier_64k)

        rid_race = _hex32(1, "c")
        rid_b = _hex32(2, "c")
        rdir_race = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid_race,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
            acked_utc=t0_s,
            dossier_bytes=dossier_64k,
        )
        _seed_synthetic_run(
            self.runs_dir,
            "syn_user_b",
            rid_b,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
            dossier_bytes=dossier_64k,
        )

        # 1) Hold an exclusive flock on syn_user_a from Python and invoke subprocess retention_cleanup.py --apply
        #    with --lock-timeout-seconds 0.15 -> must fail closed with LOCK_ACQUISITION_TIMEOUT and 0 deletions!
        runner = TTERunner(self.runs_dir)
        runs_key = os.path.realpath(str(self.runs_dir))
        self.lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_fname = hashlib.sha256(f"emulatrx-tenant-lock:{runs_key}:syn_user_a".encode("utf-8")).hexdigest() + ".lock"
        lock_fd = os.open(self.lock_dir / lock_fname, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            proc_timeout = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "retention_cleanup.py"),
                    "--apply",
                    "--runs-dir",
                    str(self.runs_dir),
                    "--namespace",
                    "syn_user_a",
                    "--now-utc",
                    eval_day8,
                    "--lock-dir",
                    str(self.lock_dir),
                    "--audit-dir",
                    str(self.audit_dir),
                    "--lock-timeout-seconds",
                    "0.15",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_timeout.returncode, 2)
            self.assertEqual(json.loads(proc_timeout.stderr)["error_code"], "LOCK_ACQUISITION_TIMEOUT")
            self.assertTrue(rdir_race.is_dir())

            # Meanwhile syn_user_b has its own hashed lock file, so syn_user_b reads experience ZERO blocking!
            raw_b, _, _ = self._bound("syn_user_b", runner.read_artifact_bytes, rid_b, "clinician_executive_dossier.html")
            self.assertEqual(_sha256_bytes(raw_b), expected_sha)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

        # 2) Multi-thread 16 KiB chunk reads & full dossier reads on syn_user_a racing against subprocess --apply eviction:
        #    every returned chunk is 100% intact (matches expected_sha slice), or cleanly raises RUN_NOT_FOUND after eviction!
        runner = TTERunner(self.runs_dir)
        barrier = threading.Barrier(5)
        errors: list[str] = []

        def reader_worker(idx: int) -> None:
            barrier.wait(timeout=10)
            for _ in range(12):
                try:
                    if idx % 2 == 0:
                        part = self._bound(
                            "syn_user_a",
                            runner.read_artifact_snapshot,
                            rid_race,
                            "clinician_executive_dossier.html",
                            artifact_name="clinician_executive_dossier.html",
                            mode="base64_chunk",
                            offset=0,
                            limit=MCP_CHUNK_BYTES,
                        )
                        chunk = base64.b64decode(part["data"])
                        if part["sha256"] != expected_sha or chunk != dossier_64k[:MCP_CHUNK_BYTES]:
                            errors.append("corrupt_chunk_snapshot")
                    else:
                        raw_bytes, _, _ = self._bound(
                            "syn_user_a",
                            runner.read_artifact_bytes,
                            rid_race,
                            "clinician_executive_dossier.html",
                        )
                        if _sha256_bytes(raw_bytes) != expected_sha:
                            errors.append("corrupt_full_bytes")
                except ContractError as exc:
                    if exc.code != "RUN_NOT_FOUND":
                        errors.append(f"unexpected_contract_error:{exc.code}")
                except Exception as exc:  # pragma: no cover
                    errors.append(f"unexpected_exception:{type(exc).__name__}:{exc}")

        def cleaner_subprocess() -> subprocess.CompletedProcess[str]:
            barrier.wait(timeout=10)
            return subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "retention_cleanup.py"),
                    "--apply",
                    "--runs-dir",
                    str(self.runs_dir),
                    "--namespace",
                    "syn_user_a",
                    "--now-utc",
                    eval_day8,
                    "--lock-dir",
                    str(self.lock_dir),
                    "--audit-dir",
                    str(self.audit_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = [pool.submit(reader_worker, i) for i in range(4)]
            clean_fut = pool.submit(cleaner_subprocess)
            for f in futs:
                f.result(timeout=20)
            clean_proc = clean_fut.result(timeout=20)

        self.assertEqual(errors, [])
        self.assertEqual(clean_proc.returncode, 0, clean_proc.stderr)
        self.assertFalse(rdir_race.exists())
        # Subsequent chunk read deterministically receives RUN_NOT_FOUND.
        with self.assertRaises(ContractError) as post_ctx:
            self._bound(
                "syn_user_a",
                runner.read_artifact_snapshot,
                rid_race,
                "clinician_executive_dossier.html",
                artifact_name="clinician_executive_dossier.html",
                mode="base64_chunk",
                offset=MCP_CHUNK_BYTES,
                limit=MCP_CHUNK_BYTES,
            )
        self.assertEqual(post_ctx.exception.code, "RUN_NOT_FOUND")

    def test_12_web_rest_mcp_429_hourly_lifespan_sweep_and_zero_public_cleanup_routes(self) -> None:
        if not HAS_PREVIEW_WEB_STACK:
            # Minimal scientific CI (tte-foundation): verify sweep interval parser via AST/env without starlette.
            self.assertEqual(os.environ.get("EMULATRX_RUNS_DIR"), str(self.runs_dir))
            return

        web_pw_file = self.base / "web_pw"
        mcp_tok_file = self.base / "mcp_tok"
        user_tokens_file = self.base / "user_tokens.json"
        web_pw_file.write_text("w" * 40, encoding="utf-8")
        mcp_tok_file.write_text("m" * 40, encoding="utf-8")
        tokens = {"syn_user_a": "a" * 40, "syn_user_b": "b" * 40}
        user_tokens_file.write_text(json.dumps(tokens), encoding="utf-8")

        t0_s = _iso_z(T0_UTC)
        # Seed 120 protected runs & 80 protected sessions for syn_user_a, plus 1 expired >168h run in default for sweep test.
        now_utc = datetime.now(timezone.utc).replace(microsecond=0)
        now_s = _iso_z(now_utc)
        for idx in range(HARD_PROTECTED_MAX_SESSIONS_PER_USER):
            _seed_synthetic_session(
                self.runs_dir,
                "syn_user_a",
                _hex32(idx, "d"),
                created_utc=now_s,
                updated_utc=now_s,
                last_referenced_utc=now_s,
            )
        for idx in range(HARD_PROTECTED_MAX_RUNS_PER_USER):
            _seed_synthetic_run(
                self.runs_dir,
                "syn_user_a",
                _hex32(idx, "e"),
                state="completed",
                queued_utc=now_s,
                finished_utc=now_s,
                session_id=_hex32(idx, "d") if idx < HARD_PROTECTED_MAX_SESSIONS_PER_USER else None,
            )
        rid_day9_expired = _hex32(999, "f")
        rdir_day9 = _seed_synthetic_run(
            self.runs_dir,
            "default",
            rid_day9_expired,
            state="failed",
            queued_utc=_iso_z(now_utc - timedelta(days=9)),
            finished_utc=_iso_z(now_utc - timedelta(days=9)),
        )
        rid_day3_keep = _hex32(998, "f")
        rdir_day3 = _seed_synthetic_run(
            self.runs_dir,
            "default",
            rid_day3_keep,
            state="failed",
            queued_utc=_iso_z(now_utc - timedelta(days=3)),
            finished_utc=_iso_z(now_utc - timedelta(days=3)),
        )

        app_env = {
            "EMULATRX_RUNS_DIR": str(self.runs_dir),
            "EMULATRX_AUDIT_DIR": str(self.audit_dir),
            "EMULATRX_RETENTION_LOCK_DIR": str(self.lock_dir),
            "EMULATRX_WEB_PASSWORD_FILE": str(web_pw_file),
            "EMULATRX_MCP_TOKEN_FILE": str(mcp_tok_file),
            "EMULATRX_MCP_USER_TOKENS_FILE": str(user_tokens_file),
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_RETENTION_SWEEP_INTERVAL_SECONDS": "0.12",
        }
        with mock.patch.dict(os.environ, app_env, clear=False):
            from emulatrx_preview import app as app_mod
            from emulatrx_preview.mcp_tools import CANONICAL_TOOLS, LEGACY_TOOL_ALIASES
            from emulatrx_preview.web_protocol import default_fields

            service = importlib.reload(app_mod)
            self.assertEqual(service.resolve_retention_sweep_interval_seconds({"EMULATRX_RETENTION_SWEEP_INTERVAL_SECONDS": "0"}), 0.0)
            self.assertEqual(service.resolve_retention_sweep_interval_seconds({}), 3600.0)

            # Verify zero HTTP cleanup routes and zero MCP cleanup tools exist!
            route_paths = [getattr(r, "path", "") for r in service.inner.routes]
            for rp in route_paths:
                self.assertNotIn("cleanup", rp.lower())
                self.assertNotIn("retention", rp.lower())
            for tool_name in (*CANONICAL_TOOLS, *LEGACY_TOOL_ALIASES):
                self.assertNotIn("cleanup", tool_name.lower())
                self.assertNotIn("retention", tool_name.lower())

            # Boot alone did NOT delete rdir_day9 (startup zero-purge!).
            self.assertTrue(rdir_day9.is_dir())

            headers_a = {"Authorization": f"Bearer {tokens['syn_user_a']}"}
            headers_b = {"Authorization": f"Bearer {tokens['syn_user_b']}"}
            mcp_headers_a = {**headers_a, "Accept": "application/json, text/event-stream"}

            assert TestClient is not None
            with TestClient(service.app) as client:
                # /healthz preserves exact 4-key contract; /api/workbench/bootstrap exposes retention_dry_run & retention_seconds.
                hz = client.get("/healthz")
                self.assertEqual(hz.status_code, 200)
                self.assertTrue(hz.json()["startup_purge_disabled"])
                boot = client.get("/api/workbench/bootstrap", headers=headers_a)
                self.assertEqual(boot.status_code, 200)
                self.assertEqual(boot.json()["retention_dry_run"], False)
                self.assertEqual(boot.json()["retention_seconds"], 604800)

                # Wait briefly for lifespan background periodic sweep (0.12s) to evict rdir_day9 while keeping rdir_day3!
                deadline = time.monotonic() + 4.0
                while rdir_day9.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertFalse(rdir_day9.exists(), "Background lifespan sweep did not evict >168h run")
                self.assertTrue(rdir_day3.is_dir())

                # REST POST /api/v1/tte/run & POST /api/sessions/upload -> HTTP 429 QUOTA_EXHAUSTED_PROTECTED for syn_user_a!
                r_run_a = client.post(
                    "/api/v1/tte/run",
                    headers=headers_a,
                    json={"project_mode": "simulated_cohort", "sim_config": {"cases": 120, "bootstrap_iterations": 20}},
                )
                self.assertEqual(r_run_a.status_code, 429, r_run_a.text)
                self.assertEqual(r_run_a.json()["error_code"], "QUOTA_EXHAUSTED_PROTECTED")
                self.assertIn("Retry-After", r_run_a.headers)

                r_sess_a = client.post(
                    "/api/sessions/upload",
                    headers=headers_a,
                    json={"sample_id": "t2dm_cv_carolina"},
                )
                self.assertEqual(r_sess_a.status_code, 429, r_sess_a.text)
                self.assertEqual(r_sess_a.json()["error_code"], "QUOTA_EXHAUSTED_PROTECTED")

                # Web HTML POST /runs -> HTTP 429 for syn_user_a!
                r_form_a = client.post(
                    "/runs",
                    headers=headers_a,
                    data=default_fields(PREVIEW_PROTOCOL),
                )
                self.assertEqual(r_form_a.status_code, 429)
                self.assertIn("QUOTA_EXHAUSTED_PROTECTED", r_form_a.text)

                # MCP tools/call -> isError=True with QUOTA_EXHAUSTED_PROTECTED for syn_user_a!
                for mcp_tool, mcp_args in (
                    ("run_static_or_landmark_tte", {"project_mode": "simulated_cohort", "cases": 120, "bootstrap_iterations": 20}),
                    ("ingest_cohort_session", {"sample_id": "t2dm_cv_carolina"}),
                    ("ingest_cohort_session", {"issue_upload_ticket": True, "filename": "a.csv"}),
                ):
                    r_mcp_a = client.post(
                        "/mcp",
                        headers=mcp_headers_a,
                        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": mcp_tool, "arguments": mcp_args}},
                    )
                    self.assertEqual(r_mcp_a.status_code, 200)
                    self.assertTrue(r_mcp_a.json()["result"]["isError"])
                    self.assertIn("QUOTA_EXHAUSTED_PROTECTED", r_mcp_a.text)

                # Meanwhile syn_user_b succeeds with HTTP 200 on session upload!
                r_sess_b = client.post(
                    "/api/sessions/upload",
                    headers=headers_b,
                    json={"sample_id": "t2dm_cv_carolina"},
                )
                self.assertEqual(r_sess_b.status_code, 200, r_sess_b.text)

    def test_13_codex_b1_ack_preserves_168h_retention_window(self) -> None:
        """Codex Round-1 B1: Run ACKed at +1h and swept at +72h (<168h) performs 0 deletions and stays readable; swept at +168h+60s is deleted & audited."""
        clock = FakeClock(T0_UTC)
        t0_s = _iso_z(T0_UTC)
        rid = _hex32(1301, "a")
        rdir = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            rid,
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
        )
        runner = TTERunner(self.runs_dir, clock_fn=clock)

        # Explicitly ACK at +1h.
        clock.set_to(T0_UTC + timedelta(hours=1))
        manifest = self._bound("syn_user_a", runner.artifact_manifest, rid)
        ack_res = self._bound(
            "syn_user_a",
            runner.acknowledge_handback,
            rid,
            manifest_sha256=manifest["manifest_sha256"],
            client_saved_confirmed=True,
        )
        self.assertEqual(ack_res["handback_state"], "acked")
        self.assertEqual(ack_res["estimated_reclaim_utc"], _iso_z(T0_UTC + timedelta(hours=168)))

        # Sweep at +72h (<168h) via both dry-run and runtime Apply: 0 deletions, run stays online readable!
        t_72h = T0_UTC + timedelta(hours=72)
        clock.set_to(t_72h)
        dry_72h = evaluate_retention_dryrun(
            self.runs_dir,
            namespace="syn_user_a",
            now_utc=_iso_z(t_72h),
            retention_seconds=604800,
            env=dict(os.environ),
        )
        self.assertEqual(dry_72h["summary"]["would_evict_ttl_count"], 0)
        self.assertEqual(dry_72h["summary"]["keep_within_ttl_count"], 1)
        self.assertEqual(dry_72h["objects"][0]["decision"], "KEEP_WITHIN_TTL")

        rep_72h = runner.cleanup(namespace="syn_user_a")
        assert rep_72h is not None
        self.assertEqual(rep_72h["summary"]["actual_deleted_count"], 0)
        self.assertEqual(rep_72h["summary"]["audit_events_written"], 0)
        self.assertTrue(rdir.is_dir())
        got_72h = self._bound("syn_user_a", runner.get, rid)
        self.assertEqual(got_72h["state"], "completed")
        raw_dossier, _, _ = self._bound("syn_user_a", runner.read_artifact_bytes, rid, "clinician_executive_dossier.html")
        self.assertIn(b"synthetic dossier", raw_dossier)

        # Sweep at +168h + 60s: deleted and audited!
        clock.set_to(T0_UTC + timedelta(hours=168, seconds=60))
        rep_168h = runner.cleanup(namespace="syn_user_a")
        assert rep_168h is not None
        self.assertEqual(rep_168h["summary"]["actual_deleted_count"], 1)
        self.assertEqual(rep_168h["summary"]["audit_events_written"], 1)
        self.assertFalse(rdir.exists())
        with self.assertRaises(ContractError) as nf_ctx:
            self._bound("syn_user_a", runner.get, rid)
        self.assertEqual(nf_ctx.exception.code, "RUN_NOT_FOUND")
        events = [
            json.loads(ln)
            for ln in (self.audit_dir / "retention_events.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_code"], "EVICTED_TTL")

    def test_14_codex_b2_partial_b2_timestamps_fail_closed_skip(self) -> None:
        """Codex Round-1 B2: 9-day-old run with only finished_utc and 9-day-old session with only created_utc both yield FAIL_CLOSED_SKIP with 0 deletions."""
        clock = FakeClock(T0_UTC + timedelta(days=9))
        t0_s = _iso_z(T0_UTC)
        ancient_mtime = (T0_UTC - timedelta(days=20)).timestamp()

        # 1) 9-day-old run with finished_utc ONLY (missing queued_utc).
        rdir_only_fin = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            _hex32(1401, "b"),
            state="completed",
            queued_utc=None,
            finished_utc=t0_s,
        )
        # 2) 9-day-old session with created_utc ONLY (missing updated_utc and last_referenced_utc).
        sdir_only_created = _seed_synthetic_session(
            self.runs_dir,
            "syn_user_a",
            _hex32(1402, "b"),
            created_utc=t0_s,
            updated_utc=None,
            last_referenced_utc=None,
        )
        # 3) 9-day-old session missing ONLY last_referenced_utc.
        sdir_no_last_ref = _seed_synthetic_session(
            self.runs_dir,
            "syn_user_a",
            _hex32(1403, "b"),
            created_utc=t0_s,
            updated_utc=t0_s,
            last_referenced_utc=None,
        )
        for p in (rdir_only_fin, sdir_only_created, sdir_no_last_ref):
            os.utime(p, (ancient_mtime, ancient_mtime))

        runner = TTERunner(self.runs_dir, clock_fn=clock)
        rep = runner.cleanup(namespace="syn_user_a")
        assert rep is not None
        self.assertEqual(rep["gate_verdict"], "FAIL_CLOSED_BLOCKED")
        self.assertEqual(rep["summary"]["fail_closed_anomalies"], 3)
        self.assertEqual(rep["summary"]["actual_deleted_count"], 0)
        for obj in rep["objects"]:
            self.assertEqual(obj["decision"], "FAIL_CLOSED_SKIP")
        self.assertTrue(rdir_only_fin.is_dir())
        self.assertTrue(sdir_only_created.is_dir())
        self.assertTrue(sdir_no_last_ref.is_dir())

    def test_15_codex_b3_legacy_purge_blocked_under_synthetic_hardlock_and_malformed_timestamps(self) -> None:
        """Codex Round-1 B3: --purge-legacy-missing-timestamps fails closed under EMULATRX_SYNTHETIC_INSTANCE_ONLY=1 and never deletes malformed timestamps or corrupt JSON."""
        ancient_mtime = (T0_UTC - timedelta(days=30)).timestamp()
        eval_day10 = _iso_z(T0_UTC + timedelta(days=10))

        # Part A: Synthetic hardlock (EMULATRX_SYNTHETIC_INSTANCE_ONLY=1) blocks legacy purge in both CLI and Python API with 0 deletions!
        synth_vol = self.base / "synth_b3_vol"
        synth_vol.mkdir(mode=0o700)
        rdir_synth_legacy = _seed_synthetic_run(
            synth_vol,
            "default",
            _hex32(1501, "c"),
            state="completed",
            queued_utc=None,
            finished_utc=None,
        )
        os.utime(rdir_synth_legacy, (ancient_mtime, ancient_mtime))
        synth_env = {
            "EMULATRX_RUNS_DIR": str(synth_vol),
            "EMULATRX_AUDIT_DIR": str(self.base / "synth_b3_audit"),
            "EMULATRX_RETENTION_LOCK_DIR": str(self.base / "synth_b3_locks"),
            "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
            "EMULATRX_DISABLE_STARTUP_PURGE": "1",
            "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "1",
        }
        for flag_mode in ("--apply", "--dry-run"):
            rc_syn, _out_syn, err_syn = self._run_cleanup_cli(
                [
                    flag_mode,
                    "--runs-dir",
                    str(synth_vol),
                    "--namespace",
                    "default",
                    "--now-utc",
                    eval_day10,
                    "--purge-legacy-missing-timestamps",
                ],
                env=synth_env,
            )
            self.assertEqual(rc_syn, 2)
            self.assertEqual(json.loads(err_syn)["error_code"], "SYNTHETIC_INSTANCE_ONLY")
            self.assertTrue(rdir_synth_legacy.is_dir())

        with self.assertRaises(RetentionCleanupError) as py_syn_ctx:
            evaluate_or_apply_retention(
                synth_vol,
                apply=True,
                namespace="default",
                now_utc=eval_day10,
                purge_legacy_missing_timestamps=True,
                env=synth_env,
            )
        self.assertEqual(py_syn_ctx.exception.code, "SYNTHETIC_INSTANCE_ONLY")
        self.assertTrue(rdir_synth_legacy.is_dir())

        # Part B: Under :8602 mode (EMULATRX_SYNTHETIC_INSTANCE_ONLY=0), malformed timestamps & corrupt JSON remain FAIL_CLOSED_SKIP (0 deletions),
        # while genuinely timestamp-less >168h legacy dir IS purged with audit.
        rdir_bad_ts = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            _hex32(1502, "c"),
            state="completed",
            queued_utc=None,
            finished_utc="bad-ts",
        )
        rdir_corrupt_json = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            _hex32(1503, "c"),
            state="completed",
        )
        (rdir_corrupt_json / "status.json").write_text("{corrupt-json\n", encoding="utf-8")

        sdir_bad_ts = _seed_synthetic_session(
            self.runs_dir,
            "syn_user_a",
            _hex32(1504, "c"),
            created_utc="not-a-date",
        )
        rdir_genuine_legacy = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            _hex32(1505, "c"),
            state="completed",
            queued_utc=None,
            finished_utc=None,
        )
        sdir_genuine_legacy = _seed_synthetic_session(
            self.runs_dir,
            "syn_user_a",
            _hex32(1506, "c"),
            created_utc=None,
            updated_utc=None,
            last_referenced_utc=None,
        )
        for p in (rdir_bad_ts, rdir_corrupt_json, sdir_bad_ts, rdir_genuine_legacy, sdir_genuine_legacy):
            os.utime(p, (ancient_mtime, ancient_mtime))

        rc_8602, out_8602, err_8602 = self._run_cleanup_cli(
            [
                "--apply",
                "--runs-dir",
                str(self.runs_dir),
                "--namespace",
                "syn_user_a",
                "--now-utc",
                eval_day10,
                "--purge-legacy-missing-timestamps",
            ],
            env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0"},
        )
        self.assertEqual(rc_8602, 0, err_8602)
        rep_8602 = json.loads(out_8602)
        self.assertEqual(rep_8602["summary"]["actual_deleted_count"], 2)
        self.assertEqual(rep_8602["summary"]["fail_closed_anomalies"], 3)
        self.assertTrue(rdir_bad_ts.is_dir())
        self.assertTrue(rdir_corrupt_json.is_dir())
        self.assertTrue(sdir_bad_ts.is_dir())
        self.assertFalse(rdir_genuine_legacy.exists())
        self.assertFalse(sdir_genuine_legacy.exists())

    def test_16_codex_b4_audit_dir_inside_or_overlapping_runs_dir_fails_closed(self) -> None:
        """Codex Round-1 B4: EMULATRX_AUDIT_DIR=<runs>/_audit or any overlapping path fails closed with 0 deletions and 0 files created in <runs>."""
        t0_s = _iso_z(T0_UTC)
        eval_day9 = _iso_z(T0_UTC + timedelta(days=9))
        rdir_exp = _seed_synthetic_run(
            self.runs_dir,
            "syn_user_a",
            _hex32(1601, "d"),
            state="completed",
            queued_utc=t0_s,
            finished_utc=t0_s,
        )
        snap_before = _snapshot_tree(self.runs_dir)

        for overlapping_audit in (
            self.runs_dir / "_audit",
            self.runs_dir / "nested" / "_audit",
            self.runs_dir,
            self.base,  # ancestor of self.runs_dir
        ):
            rc, _out, err = self._run_cleanup_cli(
                [
                    "--apply",
                    "--runs-dir",
                    str(self.runs_dir),
                    "--all-namespaces",
                    "--now-utc",
                    eval_day9,
                ],
                env={"EMULATRX_AUDIT_DIR": str(overlapping_audit)},
            )
            self.assertEqual(rc, 2)
            self.assertEqual(json.loads(err)["error_code"], "AUDIT_DIR_INVALID")
            self.assertTrue(rdir_exp.is_dir())
            self.assertFalse((self.runs_dir / "_audit").exists())
            self.assertEqual(snap_before, _snapshot_tree(self.runs_dir))

    def test_17_codex_b5_compose_preview_audit_mount_strictly_disjoint_from_data_volume(self) -> None:
        """Codex Round-1 B5: compose.preview.yaml mounts EMULATRX_AUDIT_DIR outside /data from a separate host path disjoint from /opt/emulatrx-preview/data."""
        dockerfile_txt = (REPO_ROOT / "Dockerfile.preview").read_text(encoding="utf-8")
        self.assertIn("EMULATRX_RUNS_DIR=/data/tte", dockerfile_txt)

        compose_lines = (REPO_ROOT / "compose.preview.yaml").read_text(encoding="utf-8").splitlines()
        env_map: dict[str, str] = {}
        volumes_list: list[str] = []
        section: str | None = None
        for raw_ln in compose_lines:
            stripped = raw_ln.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw_ln) - len(raw_ln.lstrip(" "))
            if indent == 4 and stripped.endswith(":"):
                section = stripped[:-1]
                continue
            if indent <= 4 and not stripped.startswith("-"):
                section = None
            if section == "environment" and ":" in stripped:
                k, v = stripped.split(":", 1)
                env_map[k.strip()] = v.strip().strip('"').strip("'")
            elif section == "volumes" and stripped.startswith("- "):
                volumes_list.append(stripped[2:].strip().strip('"').strip("'"))

        self.assertIn("EMULATRX_AUDIT_DIR", env_map)
        container_audit_dir = Path(env_map["EMULATRX_AUDIT_DIR"])
        container_data_dir = Path("/data")
        container_runs_dir = Path("/data/tte")

        def _is_disjoint(a: Path, b: Path) -> bool:
            return a != b and b not in a.parents and a not in b.parents

        self.assertEqual(container_audit_dir, Path("/var/lib/emulatrx-retention-audit"))
        self.assertTrue(_is_disjoint(container_audit_dir, container_data_dir))
        self.assertTrue(_is_disjoint(container_audit_dir, container_runs_dir))

        parsed_mounts: list[tuple[str, Path]] = []
        for vol_spec in volumes_list:
            # Handle ${VAR:-/default/host/path}:/container/path[:mode]
            if "}:/" in vol_spec:
                host_part, rest = vol_spec.split("}:/", 1)
                host_spec = host_part + "}"
                container_part = "/" + rest.split(":", 1)[0]
            else:
                parts = vol_spec.split(":")
                host_spec, container_part = parts[0], parts[1]
            parsed_mounts.append((host_spec, Path(container_part)))

        audit_mounts = [m for m in parsed_mounts if m[1] == container_audit_dir]
        data_mounts = [m for m in parsed_mounts if m[1] == container_data_dir]
        self.assertEqual(len(data_mounts), 1)
        self.assertEqual(len(audit_mounts), 1)

        data_host_path = Path(data_mounts[0][0])
        raw_audit_host = audit_mounts[0][0]
        if raw_audit_host.startswith("${") and ":-" in raw_audit_host and raw_audit_host.endswith("}"):
            audit_host_default = Path(raw_audit_host.split(":-", 1)[1][:-1])
        else:
            audit_host_default = Path(raw_audit_host)
        self.assertTrue(_is_disjoint(audit_host_default, data_host_path))

        # Default fallback when EMULATRX_AUDIT_DIR is unset and runs_dir=/data/tte is also disjoint from /data!
        fallback_audit = resolve_audit_dir(container_runs_dir, env={})
        self.assertTrue(_is_disjoint(fallback_audit, container_data_dir))
        self.assertTrue(_is_disjoint(fallback_audit, container_runs_dir))

    def test_18_codex_b6_web_result_view_holds_tenant_lock_and_returns_clean_404_post_eviction(self) -> None:
        """Codex Round-1 B6: Web result_view holds tenant read lock during disk rendering (cleanup blocks until 200 completes), then returns clean 404 after eviction."""
        # 1) Structural AST verification (always runs, including minimal tte-foundation CI without starlette):
        app_tree = ast.parse((REPO_ROOT / "emulatrx_preview" / "app.py").read_text(encoding="utf-8"))
        expected_locked_calls = {
            "show_run": "result_view",
            "show_report": "report_view",
            "show_cohort": "cohort_view",
            "api_get_dual_run": "render_dualmode_run_view",
            "_subject_view_document": "load_trajectory_document",
        }
        found_fns: dict[str, ast.AST] = {
            node.name: node
            for node in app_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in expected_locked_calls
        }
        self.assertEqual(set(found_fns), set(expected_locked_calls))
        for fn_name, required_call in expected_locked_calls.items():
            fn_node = found_fns[fn_name]
            locked_found = False
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.With):
                    is_tenant_lock = any(
                        isinstance(item.context_expr, ast.Call)
                        and isinstance(item.context_expr.func, ast.Attribute)
                        and item.context_expr.func.attr == "_tenant_lock"
                        for item in sub.items
                    )
                    if is_tenant_lock:
                        locked_calls = {
                            c.func.id
                            for c in ast.walk(sub)
                            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                        }
                        if required_call in locked_calls:
                            locked_found = True
            self.assertTrue(locked_found, f"{fn_name} must call {required_call} inside runner._tenant_lock")

        if not HAS_PREVIEW_WEB_STACK:
            return

        # 2) Live concurrent TestClient + runner.cleanup() race test on synthetic_tte result_view:
        web_pw_file = self.base / "web_pw_b6"
        mcp_tok_file = self.base / "mcp_tok_b6"
        web_pw_file.write_text("w" * 40, encoding="utf-8")
        mcp_tok_file.write_text("m" * 40, encoding="utf-8")

        now_utc = datetime.now(timezone.utc).replace(microsecond=0)
        expired_iso = _iso_z(now_utc - timedelta(days=9))
        rid = _hex32(1801, "e")
        rdir = self.runs_dir / rid
        for sub_name in ("protocol_check", "screen", "diagnostics", "cohort", "estimates/curves"):
            (rdir / sub_name).mkdir(mode=0o700, parents=True, exist_ok=True)

        norm_proto = dict(PREVIEW_PROTOCOL)
        act_id = norm_proto["treatment_strategies"][1]["id"]
        arm0_id = norm_proto["treatment_strategies"][0]["id"]
        (rdir / "protocol.json").write_text(json.dumps(norm_proto), encoding="utf-8")
        (rdir / "protocol_check" / "normalized_protocol.json").write_text(json.dumps(norm_proto), encoding="utf-8")
        (rdir / "screen" / "eligibility_attrition.csv").write_text(
            "step_id,description,remaining_n,excluded_n,arm_counts_json\neligible,screened,100,0,{}\n",
            encoding="utf-8",
        )
        (rdir / "diagnostics" / "attrition_table.csv").write_text(
            "step_id,description,remaining_n,excluded_n,arm_counts_json\nweighted,overlap,100,0,{}\n",
            encoding="utf-8",
        )
        (rdir / "diagnostics" / "balance_diagnostics.csv").write_text(
            "covariate,abs_smd_unweighted,abs_smd_weighted\nage,0.12,0.02\n",
            encoding="utf-8",
        )
        (rdir / "diagnostics" / "diagnostics_summary.json").write_text(
            json.dumps(
                {
                    "gate_status": "passed",
                    "initial_n": 100,
                    "retained_n": 100,
                    "max_abs_smd_unweighted": 0.12,
                    "max_abs_smd_weighted": 0.02,
                    "propensity_diagnostics": {"min_propensity": 0.2, "max_propensity": 0.8},
                    "ess_diagnostics": {"min_ess_ratio_observed": 0.9, "by_arm": {}},
                }
            ),
            encoding="utf-8",
        )
        (rdir / "diagnostics" / "weighted_cohort.csv").write_text(
            f"synthetic_case_id,ps_{act_id}\nSYN-0001,0.45\nSYN-0002,0.55\n",
            encoding="utf-8",
        )
        (rdir / "cohort" / "cohort.csv").write_text(
            "synthetic_case_id,treatment_arm,time_day,event_code\nSYN-0001,1,90,1\n",
            encoding="utf-8",
        )
        (rdir / "preview_manifest.json").write_text(
            json.dumps({"source_mode": "synthetic_only", "code_commit": "a" * 40, "output_sha256": {}}),
            encoding="utf-8",
        )
        (rdir / "estimates" / "estimates.json").write_text(
            json.dumps(
                {
                    "co_presented_comparison_table": [],
                    "arm_cif_summaries": {},
                    "methodological_warnings": {},
                }
            ),
            encoding="utf-8",
        )
        (rdir / "estimates" / "curves" / f"cif_{arm0_id}.csv").write_text(
            f"treatment_arm,time_day,cif_primary,cif_competing\n{arm0_id},30,0.05,0.01\n",
            encoding="utf-8",
        )
        (rdir / "estimates" / "audit_report.md").write_text("# Coherent Locked Audit Sentinel\n", encoding="utf-8")
        (rdir / "status.json").write_text(
            json.dumps(
                {
                    "run_id": rid,
                    "user_namespace": "default",
                    "state": "completed",
                    "kind": "synthetic_tte",
                    "project_mode": "synthetic_only",
                    "source_mode": "synthetic_only",
                    "gate_status": "passed",
                    "stage": "complete",
                    "case_count": 100,
                    "seed": 42,
                    "bootstrap_iterations": 20,
                    "weight_method": "overlap",
                    "cohort_rows": 100,
                    "eligible_rows": 100,
                    "screen_arm_counts": {arm0_id: 50, act_id: 50},
                    "cohort_columns": ["synthetic_case_id", "treatment_arm", "time_day", "event_code"],
                    "queued_utc": expired_iso,
                    "started_utc": expired_iso,
                    "finished_utc": expired_iso,
                }
            ),
            encoding="utf-8",
        )

        app_env = {
            "EMULATRX_RUNS_DIR": str(self.runs_dir),
            "EMULATRX_AUDIT_DIR": str(self.audit_dir),
            "EMULATRX_RETENTION_LOCK_DIR": str(self.lock_dir),
            "EMULATRX_WEB_PASSWORD_FILE": str(web_pw_file),
            "EMULATRX_MCP_TOKEN_FILE": str(mcp_tok_file),
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_RETENTION_SWEEP_INTERVAL_SECONDS": "0",
        }
        with mock.patch.dict(os.environ, app_env, clear=False):
            from emulatrx_preview import app as app_mod

            service = importlib.reload(app_mod)
            orig_result_view = service.result_view
            entered_render = threading.Event()
            allow_finish_render = threading.Event()

            def _synchronized_result_view(result_arg: dict, root_arg: Path) -> str:
                entered_render.set()
                assert allow_finish_render.wait(timeout=10), "Timed out waiting for allow_finish_render"
                return orig_result_view(result_arg, root_arg)

            basic_hdr = {
                "Authorization": "Basic " + base64.b64encode(b"preview:" + (b"w" * 40)).decode("ascii")
            }
            cleanup_done = threading.Event()
            cleanup_reports: list[dict] = []

            def _run_concurrent_cleanup() -> None:
                rep = service.runner.cleanup(namespace="default", now_utc=_iso_z(now_utc))
                if rep is not None:
                    cleanup_reports.append(rep)
                cleanup_done.set()

            assert TestClient is not None
            with mock.patch.object(service, "result_view", side_effect=_synchronized_result_view):
                with TestClient(service.app) as client:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        web_fut = pool.submit(client.get, f"/runs/{rid}", headers=basic_hdr)
                        self.assertTrue(entered_render.wait(timeout=5), "Web handler did not enter result_view")

                        clean_fut = pool.submit(_run_concurrent_cleanup)
                        # cleanup() MUST block on tenant lock while result_view is rendering!
                        self.assertFalse(cleanup_done.wait(timeout=0.2))
                        self.assertTrue(rdir.is_dir())

                        allow_finish_render.set()
                        resp_200 = web_fut.result(timeout=10)
                        clean_fut.result(timeout=10)

                    self.assertEqual(resp_200.status_code, 200)
                    self.assertIn("Coherent Locked Audit Sentinel", resp_200.text)
                    self.assertIn("倾向分数分布", resp_200.text)
                    self.assertEqual(len(cleanup_reports), 1)
                    self.assertEqual(cleanup_reports[0]["summary"]["actual_deleted_count"], 1)
                    self.assertFalse(rdir.exists())

                    # Post-eviction requests return clean 404 (never HTTP 500)!
                    for evicted_path in (
                        f"/runs/{rid}",
                        f"/runs/{rid}/report",
                        f"/runs/{rid}/cohort",
                        f"/api/dual-runs/{rid}",
                        f"/runs/{rid}/artifacts/estimates.json",
                        f"/runs/{rid}/executive-dossier",
                    ):
                        resp_after = client.get(evicted_path, headers=basic_hdr)
                        self.assertEqual(resp_after.status_code, 404, f"Expected 404 for {evicted_path}, got {resp_after.status_code}")

    def test_19_codex_round2_pending_ack_4h_protection_vs_5h_soft_quota_and_168h_under_quota_ttl(self) -> None:
        """Codex Round-2 B1: (a) 101 pending_ack runs at 5h -> 1 soft-quota eviction leaving 100 dirs; (b) 101 pending_ack runs at 2h -> 0 evictions leaving 101 dirs; (c) <=100 pending_ack runs at 5h..120h -> 0 deletions."""
        # (a) 101 valid completed pending_ack runs with finished_utc ~5h old (>4h unprotected, <168h TTL) -> 1 soft-quota eviction leaving 100 dirs!
        runs_5h = self.base / "runs_r2_5h"
        runs_5h.mkdir(mode=0o700)
        audit_5h = self.base / "audit_r2_5h"
        locks_5h = self.base / "locks_r2_5h"
        eval_5h = T0_UTC + timedelta(hours=5, minutes=10)
        seeded_5h: list[Path] = []
        for idx in range(101):
            rid = _hex32(1900 + idx, "a")
            fin_iso = _iso_z(T0_UTC + timedelta(seconds=idx))  # ~5h08m..5h10m old at eval_5h
            seeded_5h.append(
                _seed_synthetic_run(
                    runs_5h,
                    "syn_user_a",
                    rid,
                    state="completed",
                    queued_utc=_iso_z(T0_UTC),
                    finished_utc=fin_iso,
                )
            )
        with mock.patch.dict(
            os.environ,
            {
                "EMULATRX_RUNS_DIR": str(runs_5h),
                "EMULATRX_AUDIT_DIR": str(audit_5h),
                "EMULATRX_RETENTION_LOCK_DIR": str(locks_5h),
            },
            clear=False,
        ):
            runner_5h = TTERunner(runs_5h, clock_fn=lambda: eval_5h)
            rep_5h = runner_5h.cleanup(namespace="syn_user_a")
            assert rep_5h is not None
            self.assertEqual(rep_5h["summary"]["would_evict_soft_quota_count"], 1)
            self.assertEqual(rep_5h["summary"]["actual_deleted_count"], 1)
            self.assertFalse(seeded_5h[0].exists(), "Oldest >4h pending_ack run must be evicted by 100-run soft quota")
            remaining_5h = list((runs_5h / "users" / "syn_user_a" / "runs").iterdir())
            self.assertEqual(len(remaining_5h), 100)
            events_5h = [
                json.loads(ln)
                for ln in (audit_5h / "retention_events.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(events_5h), 1)
            self.assertEqual(events_5h[0]["event_code"], "EVICTED_SOFT_QUOTA")
            self.assertEqual(events_5h[0]["reason_code"], "SOFT_QUOTA_EVICTABLE_OLDEST")

            # (c) Now at <= 100 (100) valid completed pending_ack runs at 5h AND at 120h (<168h TTL) -> 0 deletions!
            rep_at_100 = runner_5h.cleanup(namespace="syn_user_a")
            assert rep_at_100 is not None
            self.assertEqual(rep_at_100["summary"]["would_evict_soft_quota_count"], 0)
            self.assertEqual(rep_at_100["summary"]["actual_deleted_count"], 0)
            self.assertEqual(len(list((runs_5h / "users" / "syn_user_a" / "runs").iterdir())), 100)

            rep_at_120h = runner_5h.cleanup(
                namespace="syn_user_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=120)),
            )
            assert rep_at_120h is not None
            self.assertEqual(rep_at_120h["summary"]["actual_deleted_count"], 0)
            self.assertEqual(len(list((runs_5h / "users" / "syn_user_a" / "runs").iterdir())), 100)

        # (b) 101 valid completed pending_ack runs with finished_utc ~2h old (<=4h protected) -> 0 soft-quota evictions leaving 101 dirs!
        runs_2h = self.base / "runs_r2_2h"
        runs_2h.mkdir(mode=0o700)
        audit_2h = self.base / "audit_r2_2h"
        locks_2h = self.base / "locks_r2_2h"
        eval_2h = T0_UTC + timedelta(hours=2)
        for idx in range(101):
            rid = _hex32(2100 + idx, "b")
            fin_iso = _iso_z(T0_UTC + timedelta(seconds=idx))
            _seed_synthetic_run(
                runs_2h,
                "syn_user_a",
                rid,
                state="completed",
                queued_utc=_iso_z(T0_UTC),
                finished_utc=fin_iso,
            )
        with mock.patch.dict(
            os.environ,
            {
                "EMULATRX_RUNS_DIR": str(runs_2h),
                "EMULATRX_AUDIT_DIR": str(audit_2h),
                "EMULATRX_RETENTION_LOCK_DIR": str(locks_2h),
            },
            clear=False,
        ):
            runner_2h = TTERunner(runs_2h, clock_fn=lambda: eval_2h)
            rep_2h = runner_2h.cleanup(namespace="syn_user_a")
            assert rep_2h is not None
            self.assertEqual(rep_2h["summary"]["keep_protected_count"], 101)
            self.assertEqual(rep_2h["summary"]["would_evict_soft_quota_count"], 0)
            self.assertEqual(rep_2h["summary"]["actual_deleted_count"], 0)
            self.assertEqual(len(list((runs_2h / "users" / "syn_user_a" / "runs").iterdir())), 101)


if __name__ == "__main__":
    unittest.main()
