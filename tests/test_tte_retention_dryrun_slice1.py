"""10 deterministic SYN-* fake-clock positive, boundary, and fail-closed tests for Issue #31 / EmulatRx-M1b Slice 1.

Named ``test_tte_retention_dryrun_slice1.py`` so ``.github/workflows/synthetic-contract.yml`` (``tte-foundation``)
discovers and runs the entire suite in minimal scientific CI (without ``fastapi`` or ``mcp``) as well as full
preview-service test discovery.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import traceback
import unittest
from unittest import mock

from emulatrx_preview.isolation_guard import verify_volume_blank_or_synthetic
from emulatrx_preview.retention_dryrun import (
    ALLOWED_DECISIONS,
    ALLOWED_REASON_CODES,
    POLICY_VERSION,
    RetentionDryRunError,
    SCHEMA_VERSION,
    STATIC_ERROR_DETAILS,
    compute_scope_a_handback_state_readonly,
    evaluate_retention_dryrun,
    hash_object,
    hash_tenant,
    is_retention_paused,
    main as dryrun_cli_main,
    resolve_audit_salt,
    resolve_retention_pause_state,
    validate_report_out_path,
    validate_runs_dir_readonly,
    write_dryrun_report_exclusive,
)
from emulatrx_preview.tte_runner import MCP_CHUNK_BYTES, TTERunner
from emulatrx_preview.user_context import CURRENT_USER_NAMESPACE
from emulatrx_tte._common import ContractError
from emulatrx_tte.sample_cohorts import generate_sample_cohort_csv_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_PROTOCOL = json.loads((REPO_ROOT / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8"))
T0_UTC = datetime(2026, 12, 10, 0, 0, 0, tzinfo=timezone.utc)
FIXED_TEST_SALT = "emulatrx-slice1-test-audit-salt-0123456789abcdef"


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot_tree_identity(root: Path) -> list[tuple[str, int, int, int, int, int, str]]:
    """Capture ``(rel_path, st_dev, st_ino, st_mode, st_size, st_mtime_ns, sha256_or_kind)`` across ``root``."""
    entries: list[tuple[str, int, int, int, int, int, str]] = []
    root_st = os.lstat(root)
    entries.append(
        (
            ".",
            int(root_st.st_dev),
            int(root_st.st_ino),
            int(root_st.st_mode),
            int(root_st.st_size),
            int(root_st.st_mtime_ns),
            "DIR",
        )
    )
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for name in dirnames + filenames:
            p = cur / name
            rel = p.relative_to(root).as_posix()
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                digest = f"SYMLINK:{os.readlink(p)}"
            elif stat.S_ISDIR(st.st_mode):
                digest = "DIR"
            elif stat.S_ISREG(st.st_mode):
                digest = _sha256_bytes(p.read_bytes())
            else:
                digest = "OTHER"
            entries.append(
                (
                    rel,
                    int(st.st_dev),
                    int(st.st_ino),
                    int(st.st_mode),
                    int(st.st_size),
                    int(st.st_mtime_ns),
                    digest,
                )
            )
    entries.sort(key=lambda item: item[0])
    return entries


def _write_salt_file(directory: Path, salt: str = FIXED_TEST_SALT, mode: int = 0o400) -> Path:
    salt_path = directory / "audit_salt.secret"
    fd = os.open(salt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, (salt + "\n").encode("ascii"))
    finally:
        os.close(fd)
    os.chmod(salt_path, mode)
    return salt_path


def _hex32(index: int, prefix: str = "a") -> str:
    assert len(prefix) == 1 and prefix in "0123456789abcdef"
    return f"{prefix}{index:031x}"


def _namespace_dirs(runs_root: Path, namespace: str) -> tuple[Path, Path]:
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


def _make_synthetic_session(
    runs_root: Path,
    namespace: str,
    session_id: str,
    *,
    created_utc: str | None = None,
    updated_utc: str | None = None,
    last_referenced_utc: str | None = None,
    run_ids: list[str] | None = None,
    extra_meta: dict | None = None,
    write_meta: bool = True,
) -> Path:
    sessions_parent, _runs_parent = _namespace_dirs(runs_root, namespace)
    sdir = sessions_parent / session_id
    sdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if write_meta:
        meta: dict = {
            "session_id": session_id,
            "user_namespace": namespace,
            "canonical_sample_id": "t2dm_cv_carolina",
            "synthetic_builtin_verified": True,
        }
        if created_utc is not None:
            meta["created_utc"] = created_utc
        if updated_utc is not None:
            meta["updated_utc"] = updated_utc
        if last_referenced_utc is not None:
            meta["last_referenced_utc"] = last_referenced_utc
        if run_ids is not None:
            meta["run_ids"] = list(run_ids)
        if extra_meta:
            meta.update(extra_meta)
        (sdir / "session_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    raw_dir = sdir / "raw"
    raw_dir.mkdir(mode=0o700, exist_ok=True)
    (raw_dir / "syn_cohort.csv").write_text(
        "synthetic_case_id,arm,followup_days,event\nSYN-HOSP-2024-0001,1,180,0\n",
        encoding="utf-8",
    )
    return sdir


def _write_scope_a_ack_for_run(
    run_dir: Path,
    run_id: str,
    namespace: str,
    status: dict,
    *,
    acked_utc: str,
    client_note: str = "",
) -> str:
    """Write a cryptographically valid Scope-A ``handback_ack.json`` matching current artifacts."""
    from emulatrx_preview.retention_dryrun import compute_scope_a_handback_state_readonly

    _state, manifest_sha = compute_scope_a_handback_state_readonly(run_dir, run_id, namespace, status)
    assert manifest_sha is not None
    receipt = {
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
    ack_path = run_dir / "handback_ack.json"
    fd = os.open(ack_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(
            fd,
            (json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"),
        )
    finally:
        os.close(fd)
    return manifest_sha


def _make_synthetic_run(
    runs_root: Path,
    namespace: str,
    run_id: str,
    *,
    state: str = "completed",
    queued_utc: str | None = None,
    started_utc: str | None = None,
    finished_utc: str | None = None,
    session_id: str | None = None,
    acked: bool = False,
    acked_utc: str | None = None,
    dossier_bytes: bytes | None = None,
    extra_status: dict | None = None,
) -> Path:
    _sessions_parent, runs_parent = _namespace_dirs(runs_root, namespace)
    rdir = runs_parent / run_id
    rdir.mkdir(mode=0o700, parents=True, exist_ok=True)

    status: dict = {
        "run_id": run_id,
        "user_namespace": namespace,
        "kind": "synthetic_tte",
        "source_mode": "synthetic_only",
        "state": state,
        "gate_status": "passed" if state == "completed" else ("blocked" if state == "blocked" else "pending"),
    }
    if queued_utc is not None:
        status["queued_utc"] = queued_utc
    if started_utc is not None:
        status["started_utc"] = started_utc
    if finished_utc is not None:
        status["finished_utc"] = finished_utc
    if session_id is not None:
        status["session_id"] = session_id
    if extra_status:
        status.update(extra_status)

    (rdir / "status.json").write_text(
        json.dumps(status, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if state in ("completed", "blocked"):
        payload = dossier_bytes if dossier_bytes is not None else b"<html><body>SYN dossier</body></html>\n"
        (rdir / "clinician_executive_dossier.html").write_bytes(payload)
        (rdir / "estimates.json").write_text('{"ipd_used": false}\n', encoding="utf-8")
        if acked:
            _write_scope_a_ack_for_run(
                rdir,
                run_id,
                namespace,
                status,
                acked_utc=acked_utc or (finished_utc or _iso_z(T0_UTC)),
            )
    return rdir


class RetentionDryRunSlice1Tests(unittest.TestCase):
    """Implements all 10 SYN-* deterministic fake-clock scenarios for EmulatRx-M1b Slice 1."""

    def _index_objects(self, report: dict) -> dict[str, dict]:
        return {obj["object_hash"]: obj for obj in report["objects"]}

    def _run_cli(self, argv: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = dryrun_cli_main(argv, env=env)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_syn_pos_1_multitenant_zero_write_tree_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            runs_dir.mkdir(mode=0o700)
            salt_file = _write_salt_file(base)

            rid_a1 = _hex32(1, "a")
            sid_a1 = _hex32(2, "a")
            rid_b1 = _hex32(1, "b")
            sid_b1 = _hex32(2, "b")

            t0_s = _iso_z(T0_UTC)
            t1h_s = _iso_z(T0_UTC + timedelta(hours=1))

            _make_synthetic_session(
                runs_dir,
                "syn_tenant_a",
                sid_a1,
                created_utc=t0_s,
                updated_utc=t0_s,
                last_referenced_utc=t0_s,
                run_ids=[rid_a1],
            )
            _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_a1,
                state="completed",
                queued_utc=t0_s,
                started_utc=t0_s,
                finished_utc=t0_s,
                session_id=sid_a1,
                acked=False,
            )

            _make_synthetic_session(
                runs_dir,
                "syn_tenant_b",
                sid_b1,
                created_utc=t1h_s,
                updated_utc=t1h_s,
                last_referenced_utc=t1h_s,
                run_ids=[rid_b1],
            )
            _make_synthetic_run(
                runs_dir,
                "syn_tenant_b",
                rid_b1,
                state="completed",
                queued_utc=t1h_s,
                started_utc=t1h_s,
                finished_utc=t1h_s,
                session_id=sid_b1,
                acked=False,
            )

            snap_before = _snapshot_tree_identity(runs_dir)

            # 1) t0 + 3h59m (14340s): both tenants remain protected (< 4h).
            rep_before_4h = evaluate_retention_dryrun(
                runs_dir,
                all_namespaces=True,
                now_utc=_iso_z(T0_UTC + timedelta(hours=3, minutes=59)),
                audit_salt_file=salt_file,
                env={},
            )
            self.assertEqual(rep_before_4h["schema_version"], SCHEMA_VERSION)
            self.assertEqual(rep_before_4h["policy_version"], POLICY_VERSION)
            self.assertEqual(rep_before_4h["gate_verdict"], "PASS_READY_FOR_OBSERVATION")
            self.assertEqual(rep_before_4h["summary"]["namespaces_scanned"], 2)
            self.assertEqual(rep_before_4h["summary"]["would_evict_ttl_count"], 0)
            self.assertEqual(rep_before_4h["summary"]["keep_protected_count"], 4)
            self.assertEqual(rep_before_4h["summary"]["actual_deleted_count"], 0)
            self.assertEqual(rep_before_4h["summary"]["actual_bytes_written_to_runs_dir"], 0)

            # 2) t0 + 4h + 60s (14460s): only syn_tenant_a transitions to WOULD_EVICT_TTL; syn_tenant_b stays protected.
            report_out = base / "dryrun_pos1_report.json"
            rc, _out_s, err_s = self._run_cli(
                [
                    "--dry-run",
                    "--runs-dir",
                    str(runs_dir),
                    "--all-namespaces",
                    "--now-utc",
                    _iso_z(T0_UTC + timedelta(hours=4, seconds=60)),
                    "--audit-salt-file",
                    str(salt_file),
                    "--report-out",
                    str(report_out),
                ],
                env={},
            )
            self.assertEqual(rc, 0, err_s)
            self.assertEqual(stat.S_IMODE(os.lstat(report_out).st_mode), 0o600)
            rep_after_4h = json.loads(report_out.read_text(encoding="utf-8"))

            self.assertEqual(rep_after_4h["gate_verdict"], "PASS_READY_FOR_OBSERVATION")
            self.assertEqual(rep_after_4h["summary"]["would_evict_ttl_count"], 2)
            self.assertEqual(rep_after_4h["summary"]["keep_protected_count"], 2)
            self.assertEqual(rep_after_4h["summary"]["actual_deleted_count"], 0)
            self.assertEqual(rep_after_4h["summary"]["actual_bytes_written_to_runs_dir"], 0)
            self.assertEqual(
                rep_before_4h["runs_root_tree_manifest_sha256"],
                rep_after_4h["runs_root_tree_manifest_sha256"],
            )

            by_hash = self._index_objects(rep_after_4h)
            obj_ra1 = by_hash[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_a1)]
            obj_sa1 = by_hash[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "session", sid_a1)]
            obj_rb1 = by_hash[hash_object(FIXED_TEST_SALT, "syn_tenant_b", "run", rid_b1)]
            obj_sb1 = by_hash[hash_object(FIXED_TEST_SALT, "syn_tenant_b", "session", sid_b1)]

            self.assertEqual(obj_ra1["decision"], "WOULD_EVICT_TTL")
            self.assertEqual(obj_ra1["reason_code"], "EXPIRED_4H_TERMINAL_TTL")
            self.assertEqual(obj_ra1["anchor_field_used"], "status.finished_utc")
            self.assertEqual(obj_ra1["age_seconds"], 14460)

            self.assertEqual(obj_sa1["decision"], "WOULD_EVICT_TTL")
            self.assertEqual(obj_sa1["reason_code"], "EXPIRED_4H_TERMINAL_TTL")
            self.assertEqual(obj_sa1["age_seconds"], 14460)

            self.assertEqual(obj_rb1["decision"], "KEEP_PROTECTED")
            self.assertEqual(obj_rb1["age_seconds"], 10860)
            self.assertEqual(obj_sb1["decision"], "KEEP_PROTECTED")

            snap_after = _snapshot_tree_identity(runs_dir)
            self.assertEqual(snap_before, snap_after)
            self.assertFalse((runs_dir / "_audit").exists())

    def test_syn_pos_2_non_sliding_clock_and_benchmark_manifest_refresh_reverts_ack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            salt_file = _write_salt_file(base)

            with mock.patch.dict(os.environ, {"EMULATRX_RUNS_DIR": str(runs_dir)}, clear=False):
                runner = TTERunner(runs_dir)
                tok = CURRENT_USER_NAMESPACE.set("syn_tenant_a")
                try:
                    started = runner.start(
                        PREVIEW_PROTOCOL,
                        seed=42,
                        cases=1000,
                        weight_method="overlap",
                        bootstrap_iterations=20,
                    )
                    run_id = started["run_id"]
                    for _ in range(400):
                        st = runner.get(run_id)
                        if st["state"] in ("completed", "blocked", "failed"):
                            break
                        threading.Event().wait(0.05)
                    self.assertEqual(runner.get(run_id)["state"], "completed")

                    run_dir = runs_dir / "users" / "syn_tenant_a" / "runs" / run_id
                    status_path = run_dir / "status.json"
                    persisted_status = json.loads(status_path.read_text(encoding="utf-8"))
                    persisted_status["queued_utc"] = _iso_z(T0_UTC - timedelta(minutes=1))
                    persisted_status["started_utc"] = _iso_z(T0_UTC - timedelta(minutes=1))
                    persisted_status["finished_utc"] = _iso_z(T0_UTC)
                    status_path.write_text(
                        json.dumps(persisted_status, ensure_ascii=False, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )

                    # t0 + 10m: explicit Scope-A ACK against manifest_sha_v1.
                    man_v1 = runner.artifact_manifest(run_id)
                    sha_v1 = man_v1["manifest_sha256"]
                    ack_res = runner.acknowledge_handback(
                        run_id,
                        manifest_sha256=sha_v1,
                        client_saved_confirmed=True,
                    )
                    self.assertEqual(ack_res["handback_state"], "acked")

                    # t0 + 2h: Step-5 benchmark refresh atomically updates benchmark_result.json + dossier + manifests.
                    runner.record_benchmark_artifact(
                        run_id,
                        {
                            "schema_version": "tte-benchmark-v1",
                            "ipd_used": False,
                            "nct_id": "NCT01243424",
                            "negative_control_outcome": {
                                "column": "nco_frailty_fall_fracture",
                                "residual_confounding_alert": False,
                            },
                            "baseline_comparability": {"rows": []},
                        },
                    )
                    hb_after_bm = runner.get_handback_status(run_id)
                    sha_v2 = hb_after_bm["manifest_sha256"]
                    self.assertNotEqual(sha_v2, sha_v1)
                    self.assertEqual(hb_after_bm["handback_state"], "pending_ack")
                    self.assertEqual(hb_after_bm["previous_acked_manifest_sha256"], sha_v1)

                    # Replaying stale manifest_sha_v1 MUST fail closed with HANDBACK_MANIFEST_MISMATCH.
                    with self.assertRaises(ContractError) as mismatch_ctx:
                        runner.acknowledge_handback(
                            run_id,
                            manifest_sha256=sha_v1,
                            client_saved_confirmed=True,
                        )
                    self.assertEqual(mismatch_ctx.exception.code, "HANDBACK_MANIFEST_MISMATCH")

                    # t0 + 3h: read executive dossier chunk without submitting new ACK.
                    chunk = runner.read_artifact_snapshot(
                        run_id,
                        "clinician_executive_dossier.html",
                        artifact_name="clinician_executive_dossier.html",
                        mode="base64_chunk",
                        offset=0,
                        limit=MCP_CHUNK_BYTES,
                    )
                    self.assertGreater(chunk["size_bytes"], 0)
                finally:
                    CURRENT_USER_NAMESPACE.reset(tok)

            # Force directory and file st_mtime to t0 + 2h to prove clock does NOT slide with st_mtime!
            mtime_2h = (T0_UTC + timedelta(hours=2)).timestamp()
            for dirpath, _dnames, fnames in os.walk(run_dir):
                cur = Path(dirpath)
                for fname in fnames:
                    os.utime(cur / fname, (mtime_2h, mtime_2h))
                os.utime(cur, (mtime_2h, mtime_2h))

            self.assertEqual(
                json.loads((run_dir / "status.json").read_text(encoding="utf-8"))["finished_utc"],
                _iso_z(T0_UTC),
            )
            obj_key = hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", run_id)

            # At t0 + 3h59m: reverted to pending_ack & < 4h -> KEEP_PROTECTED (not prematurely evicted by stale ACK).
            rep_3h59m = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=3, minutes=59)),
                audit_salt_file=salt_file,
                env={},
            )
            item_3h59m = self._index_objects(rep_3h59m)[obj_key]
            self.assertEqual(item_3h59m["handback_state"], "pending_ack")
            self.assertEqual(item_3h59m["decision"], "KEEP_PROTECTED")
            self.assertEqual(item_3h59m["reason_code"], "PROTECTED_PENDING_ACK_UNDER_4H")
            self.assertEqual(item_3h59m["age_seconds"], 14340)

            # At t0 + 4h + 1s and t0 + 5h59m (even though now - st_mtime < 4h!): deterministic WOULD_EVICT_TTL.
            for eval_dt, expected_age in (
                (T0_UTC + timedelta(hours=4, seconds=1), 14401),
                (T0_UTC + timedelta(hours=5, minutes=59), 21540),
            ):
                rep = evaluate_retention_dryrun(
                    runs_dir,
                    namespace="syn_tenant_a",
                    now_utc=_iso_z(eval_dt),
                    audit_salt_file=salt_file,
                    env={},
                )
                item = self._index_objects(rep)[obj_key]
                self.assertEqual(item["anchor_field_used"], "status.finished_utc")
                self.assertEqual(item["age_seconds"], expected_age)
                self.assertEqual(item["decision"], "WOULD_EVICT_TTL")
                self.assertEqual(item["reason_code"], "EXPIRED_4H_TERMINAL_TTL")

    def test_syn_pos_3_single_namespace_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            runs_dir.mkdir(mode=0o700)
            salt_file = _write_salt_file(base)
            t0_s = _iso_z(T0_UTC)

            for idx, ns in enumerate(("default", "syn_tenant_a", "syn_tenant_b"), start=1):
                sid = _hex32(idx * 10 + 1, "c")
                rid = _hex32(idx * 10 + 2, "c")
                _make_synthetic_session(runs_dir, ns, sid, created_utc=t0_s, updated_utc=t0_s, last_referenced_utc=t0_s)
                _make_synthetic_run(runs_dir, ns, rid, state="completed", queued_utc=t0_s, started_utc=t0_s, finished_utc=t0_s)

            tickets_dir = runs_dir / "upload_tickets"
            tickets_dir.mkdir(mode=0o700)
            for ns in ("default", "syn_tenant_a", "syn_tenant_b"):
                tfile = tickets_dir / f"ticket_{ns}_000001.json"
                tfile.write_text(
                    json.dumps(
                        {
                            "ticket_id": f"ticket_{ns}_000001",
                            "user_namespace": ns,
                            "expires_at": (T0_UTC + timedelta(minutes=10)).timestamp(),
                        }
                    ),
                    encoding="utf-8",
                )

            snap_before = _snapshot_tree_identity(runs_dir)
            report = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                audit_salt_file=salt_file,
                env={},
            )

            expected_tenant_hash = hash_tenant(FIXED_TEST_SALT, "syn_tenant_a")
            self.assertEqual(report["scope_mode"], "single_namespace")
            self.assertEqual(report["summary"]["namespaces_scanned"], 1)
            self.assertEqual(report["summary"]["cross_tenant_candidates"], 0)
            self.assertEqual(len(report["namespace_summaries"]), 1)
            self.assertEqual(report["namespace_summaries"][0]["tenant_hash"], expected_tenant_hash)
            self.assertEqual(len(report["objects"]), 3)  # 1 run + 1 session + 1 upload_ticket for syn_tenant_a
            for obj in report["objects"]:
                self.assertEqual(obj["tenant_hash"], expected_tenant_hash)
                self.assertNotEqual(obj["tenant_hash"], hash_tenant(FIXED_TEST_SALT, "syn_tenant_b"))
                self.assertNotEqual(obj["tenant_hash"], hash_tenant(FIXED_TEST_SALT, "default"))

            self.assertEqual(snap_before, _snapshot_tree_identity(runs_dir))

    def test_syn_bnd_1_inflight_30m_boundary_zero_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            runs_dir.mkdir(mode=0o700)
            salt_file = _write_salt_file(base)

            t0_s = _iso_z(T0_UTC)
            rid_q = _hex32(1, "d")
            rid_r = _hex32(2, "d")
            rdir_q = _make_synthetic_run(runs_dir, "syn_tenant_a", rid_q, state="queued", queued_utc=t0_s)
            rdir_r = _make_synthetic_run(runs_dir, "syn_tenant_a", rid_r, state="running", started_utc=t0_s)

            q_status_before = (rdir_q / "status.json").read_bytes()
            r_status_before = (rdir_r / "status.json").read_bytes()
            q_mtime_before = os.lstat(rdir_q / "status.json").st_mtime_ns
            r_mtime_before = os.lstat(rdir_r / "status.json").st_mtime_ns

            # Simulate read polling at t0 + 15m (reading status.json) — must never reset age_seconds.
            _ = json.loads((rdir_q / "status.json").read_text(encoding="utf-8"))
            _ = json.loads((rdir_r / "status.json").read_text(encoding="utf-8"))

            rep_29m59s = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(minutes=29, seconds=59)),
                audit_salt_file=salt_file,
                env={},
            )
            idx_before = self._index_objects(rep_29m59s)
            for rid, expected_anchor in ((rid_q, "status.queued_utc"), (rid_r, "status.started_utc")):
                obj = idx_before[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid)]
                self.assertEqual(obj["decision"], "KEEP_PROTECTED")
                self.assertEqual(obj["reason_code"], "PROTECTED_INFLIGHT_UNDER_30M")
                self.assertEqual(obj["handback_state"], "not_ready")
                self.assertEqual(obj["anchor_field_used"], expected_anchor)
                self.assertEqual(obj["age_seconds"], 1799)

            rep_30m01s = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(minutes=30, seconds=1)),
                audit_salt_file=salt_file,
                env={},
            )
            self.assertEqual(rep_30m01s["summary"]["would_mark_interrupted_count"], 2)
            self.assertEqual(rep_30m01s["summary"]["actual_bytes_written_to_runs_dir"], 0)
            idx_after = self._index_objects(rep_30m01s)
            for rid in (rid_q, rid_r):
                obj = idx_after[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid)]
                self.assertEqual(obj["decision"], "WOULD_MARK_INTERRUPTED")
                self.assertEqual(obj["reason_code"], "INFLIGHT_TIMEOUT_30M_WOULD_INTERRUPT")
                self.assertEqual(obj["age_seconds"], 1801)

            # Disk status.json bytes and st_mtime_ns MUST remain 100% untouched.
            self.assertEqual((rdir_q / "status.json").read_bytes(), q_status_before)
            self.assertEqual((rdir_r / "status.json").read_bytes(), r_status_before)
            self.assertEqual(os.lstat(rdir_q / "status.json").st_mtime_ns, q_mtime_before)
            self.assertEqual(os.lstat(rdir_r / "status.json").st_mtime_ns, r_mtime_before)

    def test_syn_bnd_2_soft_quota_101_61_exemption_and_hard_cap_120_80_flag(self) -> None:
        # Phase A: 101 runs / 61 sessions where the OLDEST items are protected (inflight, pending_ack, referenced session).
        with tempfile.TemporaryDirectory() as tmp_a:
            base_a = Path(tmp_a)
            runs_dir_a = base_a / "runs"
            runs_dir_a.mkdir(mode=0o700)
            salt_file_a = _write_salt_file(base_a)

            eval_dt = T0_UTC + timedelta(hours=2)  # 120m (< 4h)
            sid_ref = _hex32(1, "e")
            rid_inflight = _hex32(2, "e")
            rid_unacked = _hex32(3, "e")

            # Oldest session (t0), referenced by protected run_unacked -> MUST be exempted!
            _make_synthetic_session(
                runs_dir_a,
                "syn_tenant_a",
                sid_ref,
                created_utc=_iso_z(T0_UTC),
                updated_utc=_iso_z(T0_UTC),
                last_referenced_utc=_iso_z(T0_UTC),
                run_ids=[rid_unacked],
            )
            # Protected inflight run (< 30m before eval_dt = t0+120m -> queued at t0+95m, but even if oldest mtime t0!).
            rdir_inf = _make_synthetic_run(
                runs_dir_a,
                "syn_tenant_a",
                rid_inflight,
                state="running",
                queued_utc=_iso_z(T0_UTC + timedelta(minutes=95)),
            )
            os.utime(rdir_inf, (T0_UTC.timestamp(), T0_UTC.timestamp()))

            # Oldest terminal run (t0 + 1m), pending_ack (< 4h) -> MUST be exempted!
            _make_synthetic_run(
                runs_dir_a,
                "syn_tenant_a",
                rid_unacked,
                state="completed",
                queued_utc=_iso_z(T0_UTC),
                started_utc=_iso_z(T0_UTC),
                finished_utc=_iso_z(T0_UTC + timedelta(minutes=1)),
                session_id=sid_ref,
                acked=False,
            )

            # 99 non-protected KEEP_WITHIN_TTL runs (state="failed", finished_utc = t0 + 5m .. t0 + 103m) -> total 101 runs.
            deletable_rids: list[str] = []
            for idx in range(99):
                rid = _hex32(100 + idx, "e")
                deletable_rids.append(rid)
                fin_s = _iso_z(T0_UTC + timedelta(minutes=5 + idx))
                _make_synthetic_run(
                    runs_dir_a,
                    "syn_tenant_a",
                    rid,
                    state="failed",
                    queued_utc=_iso_z(T0_UTC),
                    started_utc=_iso_z(T0_UTC),
                    finished_utc=fin_s,
                )

            # 60 unreferenced KEEP_WITHIN_TTL sessions (updated_utc = t0 + 5m .. t0 + 64m) -> total 61 sessions.
            deletable_sids: list[str] = []
            for idx in range(60):
                sid = _hex32(500 + idx, "e")
                deletable_sids.append(sid)
                upd_s = _iso_z(T0_UTC + timedelta(minutes=5 + idx))
                _make_synthetic_session(
                    runs_dir_a,
                    "syn_tenant_a",
                    sid,
                    created_utc=upd_s,
                    updated_utc=upd_s,
                    last_referenced_utc=upd_s,
                )

            # Neighbor syn_tenant_b with 1 run + 1 session (zero cross-tenant impact).
            b_ts = _iso_z(T0_UTC + timedelta(minutes=10))
            _make_synthetic_session(
                runs_dir_a,
                "syn_tenant_b",
                _hex32(901, "b"),
                created_utc=b_ts,
                updated_utc=b_ts,
                last_referenced_utc=b_ts,
            )
            _make_synthetic_run(
                runs_dir_a,
                "syn_tenant_b",
                _hex32(902, "b"),
                state="completed",
                queued_utc=_iso_z(T0_UTC),
                started_utc=_iso_z(T0_UTC),
                finished_utc=b_ts,
            )

            rep_a = evaluate_retention_dryrun(
                runs_dir_a,
                all_namespaces=True,
                now_utc=_iso_z(eval_dt),
                audit_salt_file=salt_file_a,
                env={},
            )
            self.assertEqual(rep_a["summary"]["protected_eviction_candidates"], 0)
            self.assertEqual(rep_a["summary"]["would_evict_soft_quota_count"], 2)  # 1 oldest deletable run + 1 oldest deletable session

            idx_a = self._index_objects(rep_a)
            self.assertEqual(idx_a[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_inflight)]["decision"], "KEEP_PROTECTED")
            self.assertEqual(idx_a[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_unacked)]["decision"], "KEEP_PROTECTED")
            self.assertEqual(idx_a[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "session", sid_ref)]["decision"], "KEEP_PROTECTED")

            oldest_del_run = idx_a[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", deletable_rids[0])]
            self.assertEqual(oldest_del_run["decision"], "WOULD_EVICT_SOFT_QUOTA")
            self.assertEqual(oldest_del_run["reason_code"], "SOFT_QUOTA_EVICTABLE_OLDEST")
            self.assertEqual(oldest_del_run["quota_rank_in_deletable_pool"], 1)

            second_del_run = idx_a[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", deletable_rids[1])]
            self.assertEqual(second_del_run["decision"], "KEEP_WITHIN_TTL")

            oldest_del_sess = idx_a[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "session", deletable_sids[0])]
            self.assertEqual(oldest_del_sess["decision"], "WOULD_EVICT_SOFT_QUOTA")
            self.assertEqual(oldest_del_sess["reason_code"], "SOFT_QUOTA_EVICTABLE_OLDEST")
            self.assertEqual(oldest_del_sess["quota_rank_in_deletable_pool"], 1)

        # Phase B: 120 protected runs / 80 protected sessions -> accurately flags hard cap without evicting protected items.
        with tempfile.TemporaryDirectory() as tmp_b:
            base_b = Path(tmp_b)
            runs_dir_b = base_b / "runs"
            runs_dir_b.mkdir(mode=0o700)
            salt_file_b = _write_salt_file(base_b)

            t_now = T0_UTC + timedelta(minutes=20)
            prot_sids: list[str] = []
            for s_idx in range(80):
                sid = _hex32(1000 + s_idx, "f")
                prot_sids.append(sid)
                _make_synthetic_session(
                    runs_dir_b,
                    "syn_tenant_a",
                    sid,
                    created_utc=_iso_z(T0_UTC),
                    updated_utc=_iso_z(T0_UTC),
                    last_referenced_utc=_iso_z(T0_UTC),
                )

            for r_idx in range(4):
                rid = _hex32(2000 + r_idx, "f")
                _make_synthetic_run(
                    runs_dir_b,
                    "syn_tenant_a",
                    rid,
                    state="running",
                    queued_utc=_iso_z(T0_UTC + timedelta(minutes=5)),
                )
            for r_idx in range(116):
                rid = _hex32(2100 + r_idx, "f")
                linked_sid = prot_sids[r_idx % 80]
                _make_synthetic_run(
                    runs_dir_b,
                    "syn_tenant_a",
                    rid,
                    state="completed",
                    queued_utc=_iso_z(T0_UTC),
                    started_utc=_iso_z(T0_UTC),
                    finished_utc=_iso_z(T0_UTC + timedelta(minutes=5)),
                    session_id=linked_sid,
                    acked=False,
                )

            b5_ts = _iso_z(T0_UTC + timedelta(minutes=5))
            _make_synthetic_session(
                runs_dir_b,
                "syn_tenant_b",
                _hex32(3001, "b"),
                created_utc=b5_ts,
                updated_utc=b5_ts,
                last_referenced_utc=b5_ts,
            )

            rep_b = evaluate_retention_dryrun(
                runs_dir_b,
                all_namespaces=True,
                now_utc=_iso_z(t_now),
                audit_salt_file=salt_file_b,
                env={},
            )
            self.assertEqual(rep_b["summary"]["protected_eviction_candidates"], 0)
            self.assertEqual(rep_b["summary"]["would_evict_soft_quota_count"], 0)
            self.assertEqual(rep_b["summary"]["quota_exhausted_protected_namespaces"], 1)

            ns_by_hash = {item["tenant_hash"]: item for item in rep_b["namespace_summaries"]}
            ns_a = ns_by_hash[hash_tenant(FIXED_TEST_SALT, "syn_tenant_a")]
            ns_b = ns_by_hash[hash_tenant(FIXED_TEST_SALT, "syn_tenant_b")]
            self.assertEqual(ns_a["runs_protected"], 120)
            self.assertEqual(ns_a["sessions_protected"], 80)
            self.assertTrue(ns_a["protected_runs_at_or_above_hard_cap"])
            self.assertTrue(ns_a["protected_sessions_at_or_above_hard_cap"])
            self.assertFalse(ns_b["protected_runs_at_or_above_hard_cap"])
            self.assertFalse(ns_b["protected_sessions_at_or_above_hard_cap"])

    def test_syn_bnd_3_pending_ack_explicit_ack_24h_hard_ceiling_and_expired_ticket(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            runs_dir.mkdir(mode=0o700)
            salt_file = _write_salt_file(base)
            t0_s = _iso_z(T0_UTC)

            rid_dl_no_ack = _hex32(11, "a")
            rid_early_ack = _hex32(12, "a")
            rid_24h_cap = _hex32(13, "a")

            rdir_no_ack = _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_dl_no_ack,
                state="completed",
                queued_utc=t0_s,
                started_utc=t0_s,
                finished_utc=t0_s,
                acked=False,
                dossier_bytes=b"D" * 40000,
            )
            _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_early_ack,
                state="completed",
                queued_utc=t0_s,
                started_utc=t0_s,
                finished_utc=t0_s,
                acked=True,
                acked_utc=_iso_z(T0_UTC + timedelta(minutes=30)),
            )
            rdir_24h = _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_24h_cap,
                state="completed",
                queued_utc=t0_s,
                started_utc=t0_s,
                finished_utc=t0_s,
                acked=False,
            )

            # Simulate full chunked download of dossier on rid_dl_no_ack without calling acknowledge_handback.
            dossier_data = (rdir_no_ack / "clinician_executive_dossier.html").read_bytes()
            chunks = [
                dossier_data[offset : offset + MCP_CHUNK_BYTES]
                for offset in range(0, len(dossier_data), MCP_CHUNK_BYTES)
            ]
            self.assertEqual(b"".join(chunks), dossier_data)

            # Unconsumed upload ticket (expires at t0 + 10m -> 600s TTL).
            tickets_dir = runs_dir / "upload_tickets"
            tickets_dir.mkdir(mode=0o700)
            ticket_stem = "syn_unconsumed_ticket_0001"
            (tickets_dir / f"{ticket_stem}.json").write_text(
                json.dumps(
                    {
                        "ticket_id": ticket_stem,
                        "session_id": _hex32(99, "a"),
                        "filename": "cohort.csv",
                        "user_namespace": "syn_tenant_a",
                        "expires_at": (T0_UTC + timedelta(seconds=600)).timestamp(),
                        "used": False,
                    }
                ),
                encoding="utf-8",
            )

            # 1) At t0 + 31m: rid_early_ack stays KEEP_WITHIN_TTL (ACKED_ELIGIBLE_FOR_EVICTION for soft quota, NOT evicted before TTL!);
            #    rid_dl_no_ack remains pending_ack & KEEP_PROTECTED; ticket (>600s) is EXPIRED_UPLOAD_TICKET_ORPHAN.
            rep_31m = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(minutes=31)),
                audit_salt_file=salt_file,
                env={},
            )
            idx_31m = self._index_objects(rep_31m)
            early_obj = idx_31m[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_early_ack)]
            self.assertEqual(early_obj["handback_state"], "acked")
            self.assertEqual(early_obj["decision"], "KEEP_WITHIN_TTL")
            self.assertEqual(early_obj["reason_code"], "ACKED_ELIGIBLE_FOR_EVICTION")
            self.assertEqual(early_obj["estimated_reclaim_utc"], _iso_z(T0_UTC + timedelta(hours=4)))

            no_ack_31m = idx_31m[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_dl_no_ack)]
            self.assertEqual(no_ack_31m["handback_state"], "pending_ack")
            self.assertEqual(no_ack_31m["decision"], "KEEP_PROTECTED")
            self.assertEqual(no_ack_31m["reason_code"], "PROTECTED_PENDING_ACK_UNDER_4H")

            ticket_obj = idx_31m[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "upload_ticket", ticket_stem)]
            self.assertEqual(ticket_obj["object_type"], "upload_ticket")
            self.assertEqual(ticket_obj["decision"], "WOULD_EVICT_TTL")
            self.assertEqual(ticket_obj["reason_code"], "EXPIRED_UPLOAD_TICKET_ORPHAN")
            self.assertTrue((tickets_dir / f"{ticket_stem}.json").is_file())  # 0 unlinks

            # 2) At t0 + 3h59m vs t0 + 4h + 1s for rid_dl_no_ack.
            rep_3h59m = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=3, minutes=59)),
                audit_salt_file=salt_file,
                env={},
            )
            self.assertEqual(
                self._index_objects(rep_3h59m)[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_dl_no_ack)]["decision"],
                "KEEP_PROTECTED",
            )

            rep_4h01s = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=4, seconds=1)),
                audit_salt_file=salt_file,
                env={},
            )
            no_ack_4h01s = self._index_objects(rep_4h01s)[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_dl_no_ack)]
            self.assertEqual(no_ack_4h01s["decision"], "WOULD_EVICT_TTL")
            self.assertEqual(no_ack_4h01s["reason_code"], "EXPIRED_4H_TERMINAL_TTL")
            early_4h01s = self._index_objects(rep_4h01s)[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_early_ack)]
            self.assertEqual(early_4h01s["decision"], "WOULD_EVICT_TTL")
            self.assertEqual(early_4h01s["reason_code"], "EXPIRED_4H_TERMINAL_TTL")

            # 3) Refresh rid_24h_cap st_mtime to t0 + 20h; verify 23h59m vs 24h + 1s unresettable hard ceiling.
            mtime_20h = (T0_UTC + timedelta(hours=20)).timestamp()
            os.utime(rdir_24h, (mtime_20h, mtime_20h))

            rep_23h59m = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=23, minutes=59)),
                audit_salt_file=salt_file,
                env={},
            )
            self.assertEqual(rep_23h59m["summary"]["would_force_evict_24h_count"], 0)

            rep_24h01s = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=24, seconds=1)),
                audit_salt_file=salt_file,
                env={},
            )
            cap_obj = self._index_objects(rep_24h01s)[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_24h_cap)]
            self.assertEqual(cap_obj["age_seconds"], 86401)
            self.assertEqual(cap_obj["decision"], "WOULD_FORCE_EVICT_24H")
            self.assertEqual(cap_obj["reason_code"], "HARD_CAP_24H_FORCED_EVICTION")

    def test_syn_neg_1_missing_or_skewed_utc_timestamps_fail_closed_zero_mtime_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            runs_dir.mkdir(mode=0o700)
            salt_file = _write_salt_file(base)

            eval_dt = T0_UTC + timedelta(hours=6)
            ancient_mtime = (T0_UTC - timedelta(hours=72)).timestamp()

            # 1) completed run missing finished_utc
            rid_no_fin = _hex32(1, "1")
            d1 = _make_synthetic_run(runs_dir, "syn_tenant_a", rid_no_fin, state="completed", started_utc=_iso_z(T0_UTC))

            # 2) legacy startup-interrupted run with started_utc only (missing finished_utc)
            rid_leg_intr = _hex32(2, "1")
            d2 = _make_synthetic_run(runs_dir, "syn_tenant_a", rid_leg_intr, state="interrupted", started_utc=_iso_z(T0_UTC))

            # 3) failed run with malformed non-ISO / timezone-less finished_utc
            rid_bad_iso = _hex32(3, "1")
            d3 = _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_bad_iso,
                state="failed",
                started_utc=_iso_z(T0_UTC),
                finished_utc="2026/12/10 00:00",
            )

            # 4) completed run skewed +600s into future (> 60s max_clock_skew_seconds)
            rid_future = _hex32(4, "1")
            d4 = _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_future,
                state="completed",
                started_utc=_iso_z(T0_UTC),
                finished_utc=_iso_z(eval_dt + timedelta(seconds=600)),
            )

            # 5) empty pre-created session directory missing session_meta.json
            sid_no_meta = _hex32(5, "1")
            d5 = _make_synthetic_session(runs_dir, "syn_tenant_a", sid_no_meta, write_meta=False)

            for p in (d1, d2, d3, d4, d5):
                for sub_root, _dnames, fnames in os.walk(p):
                    sp = Path(sub_root)
                    for fn in fnames:
                        os.utime(sp / fn, (ancient_mtime, ancient_mtime))
                    os.utime(sp, (ancient_mtime, ancient_mtime))

            report = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(eval_dt),
                audit_salt_file=salt_file,
                env={},
            )
            self.assertEqual(report["summary"]["fail_closed_anomalies"], 5)
            self.assertEqual(report["gate_verdict"], "FAIL_CLOSED_BLOCKED")
            self.assertEqual(report["summary"]["would_evict_ttl_count"], 0)
            self.assertEqual(report["summary"]["would_force_evict_24h_count"], 0)
            self.assertEqual(report["summary"]["actual_deleted_count"], 0)

            idx = self._index_objects(report)
            for rid in (rid_no_fin, rid_leg_intr, rid_bad_iso):
                obj = idx[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid)]
                self.assertEqual(obj["decision"], "FAIL_CLOSED_SKIP")
                self.assertEqual(obj["reason_code"], "MISSING_OR_INVALID_TERMINAL_TIMESTAMP")

            fut_obj = idx[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_future)]
            self.assertEqual(fut_obj["decision"], "FAIL_CLOSED_SKIP")
            self.assertEqual(fut_obj["reason_code"], "TIMESTAMP_CLOCK_SKEW_OR_FUTURE")

            sess_obj = idx[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "session", sid_no_meta)]
            self.assertEqual(sess_obj["decision"], "FAIL_CLOSED_SKIP")
            self.assertEqual(sess_obj["reason_code"], "MISSING_OR_INVALID_SESSION_TIMESTAMP")

    def test_syn_neg_2_zero_pii_sentinels_invalid_ns_symlinks_legacy_roots_and_apply_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir = base / "runs"
            runs_dir.mkdir(mode=0o700)
            fake_legacy = base / "frozen_legacy_preview"
            fake_legacy.mkdir(mode=0o700)
            outside_dir = base / "outside_target_dir"
            outside_dir.mkdir(mode=0o700)
            outside_file = base / "outside_keep.txt"
            outside_file.write_text("KEEP-ME-INTACT\n", encoding="utf-8")

            # 1) Inject high-visibility PII / path / filename sentinels into session, run, ACK, and ticket.
            sid_pii = _hex32(71, "2")
            rid_pii = _hex32(72, "2")
            t0_s = _iso_z(T0_UTC)
            _make_synthetic_session(
                runs_dir,
                "syn_tenant_secret_alpha",
                sid_pii,
                updated_utc=t0_s,
                extra_meta={
                    "user_note": "CONFIDENTIAL-NOTE-9981 SYN-NAME-ALICE SYN-ID-0001",
                    "original_filename": "private_hospital_cohort.csv",
                    "study_title": "SECRET-STUDY-TITLE-772",
                },
            )
            rdir_pii = _make_synthetic_run(
                runs_dir,
                "syn_tenant_secret_alpha",
                rid_pii,
                state="completed",
                started_utc=t0_s,
                finished_utc=t0_s,
                extra_status={"idea_text": "SYN-NAME-ALICE private_hospital_cohort.csv"},
            )
            status_pii = json.loads((rdir_pii / "status.json").read_text(encoding="utf-8"))
            _write_scope_a_ack_for_run(
                rdir_pii,
                rid_pii,
                "syn_tenant_secret_alpha",
                status_pii,
                acked_utc=t0_s,
                client_note="CLIENT-SAVE-PATH-/Users/alice/secret",
            )

            report_pii_path = base / "zero_pii_report.json"
            rc_pii, _out_pii, err_pii = self._run_cli(
                [
                    "--dry-run",
                    "--runs-dir",
                    str(runs_dir),
                    "--all-namespaces",
                    "--now-utc",
                    _iso_z(T0_UTC + timedelta(hours=5)),
                    "--report-out",
                    str(report_pii_path),
                ],
                env={},
            )
            self.assertEqual(rc_pii, 0, err_pii)
            raw_json_text = report_pii_path.read_text(encoding="utf-8")
            self.assertEqual(json.loads(raw_json_text)["salt_mode"], "ephemeral_dry_run")

            forbidden_substrings = (
                "SYN-NAME-ALICE",
                "SYN-ID-0001",
                "SYN-",
                "CONFIDENTIAL-NOTE-9981",
                "CLIENT-SAVE-PATH",
                "/Users/alice/secret",
                "private_hospital_cohort.csv",
                "SECRET-STUDY-TITLE-772",
                "syn_tenant_secret_alpha",
                sid_pii,
                rid_pii,
                "/",
            )
            for sentinel in forbidden_substrings:
                self.assertNotIn(sentinel, raw_json_text, f"Forbidden token {sentinel!r} leaked into dry-run JSON")

            for obj in json.loads(raw_json_text)["objects"]:
                self.assertIn(obj["decision"], ALLOWED_DECISIONS)
                self.assertIn(obj["reason_code"], ALLOWED_REASON_CODES)
                self.assertRegex(obj["tenant_hash"], r"\A[0-9a-f]{64}\Z")
                self.assertRegex(obj["object_hash"], r"\A[0-9a-f]{64}\Z")

            # 2) Invalid --namespace values, missing scope, and SYNTHETIC_INSTANCE_ONLY non-default refusal -> exit 2.
            for bad_ns in ("../root", "syn_a/../../etc", "* ", "*", "", "   ", "users", "sessions", "upload_tickets", "_audit"):
                rc_ns, _o, err_ns = self._run_cli(
                    ["--dry-run", "--runs-dir", str(runs_dir), "--namespace", bad_ns],
                    env={},
                )
                self.assertEqual(rc_ns, 2, f"Expected exit 2 for invalid namespace {bad_ns!r}")
                self.assertEqual(json.loads(err_ns)["error_code"], "INVALID_USER_NAMESPACE")

            rc_synth_ns, _o, err_synth_ns = self._run_cli(
                ["--dry-run", "--runs-dir", str(runs_dir), "--namespace", "syn_tenant_a"],
                env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1"},
            )
            self.assertEqual(rc_synth_ns, 2)
            self.assertEqual(json.loads(err_synth_ns)["error_code"], "SYNTHETIC_INSTANCE_ONLY")

            # 3) --apply or missing --dry-run -> exit 2 (APPLY_MODE_NOT_ENABLED_IN_SLICE1) with zero writes.
            snap_pre_apply = _snapshot_tree_identity(runs_dir)
            for rejected_argv in (
                ["--apply", "--runs-dir", str(runs_dir), "--all-namespaces"],
                ["--dry-run", "--apply", "--runs-dir", str(runs_dir), "--all-namespaces"],
                ["--runs-dir", str(runs_dir), "--all-namespaces"],
            ):
                rc_app, _o, err_app = self._run_cli(rejected_argv, env={})
                self.assertEqual(rc_app, 2)
                self.assertEqual(json.loads(err_app)["error_code"], "APPLY_MODE_NOT_ENABLED_IN_SLICE1")
            self.assertEqual(snap_pre_apply, _snapshot_tree_identity(runs_dir))

            # 4) Internal & top-level symlinks inside runs_dir -> SYMLINK_DETECTED_FAIL_CLOSED and 0 unlinks.
            os.symlink(outside_file, rdir_pii / "escape_link")
            top_sym_rid = "f" * 32
            top_sym_path = runs_dir / "users" / "syn_tenant_secret_alpha" / "runs" / top_sym_rid
            os.symlink(outside_dir, top_sym_path)

            rep_sym = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_secret_alpha",
                now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                env={},
            )
            self.assertEqual(rep_sym["gate_verdict"], "FAIL_CLOSED_BLOCKED")
            self.assertGreaterEqual(rep_sym["summary"]["fail_closed_anomalies"], 2)
            sym_reasons = [o["reason_code"] for o in rep_sym["objects"] if o["decision"] == "FAIL_CLOSED_BLOCK"]
            self.assertIn("SYMLINK_DETECTED_FAIL_CLOSED", sym_reasons)
            self.assertTrue(os.path.islink(rdir_pii / "escape_link"))
            self.assertTrue(os.path.islink(top_sym_path))
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "KEEP-ME-INTACT\n")
            self.assertTrue(outside_dir.is_dir())

            # 5) Legacy-root overlap, runs_dir overlap, symlink report-out, and OUTPUT_EXISTS -> exit 2 & zero legacy drift.
            legacy_lstat_before = os.lstat(fake_legacy)
            sym_to_legacy = base / "link_to_legacy"
            os.symlink(fake_legacy, sym_to_legacy)
            sym_report = base / "symlink_report.json"
            os.symlink(base / "nonexistent_target.json", sym_report)

            env_with_legacy = {"EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(fake_legacy)}
            blocked_invocations = [
                (["--dry-run", "--runs-dir", "/opt/emulatrx-preview", "--all-namespaces"], "FORBIDDEN_LEGACY_ROOT_OVERLAP"),
                (["--dry-run", "--runs-dir", str(fake_legacy), "--all-namespaces"], "FORBIDDEN_LEGACY_ROOT_OVERLAP"),
                (["--dry-run", "--runs-dir", str(sym_to_legacy), "--all-namespaces"], "FORBIDDEN_LEGACY_ROOT_OVERLAP"),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces", "--report-out", "/opt/emulatrx-preview/out.json"],
                    "FORBIDDEN_LEGACY_ROOT_OVERLAP",
                ),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces", "--report-out", str(fake_legacy / "out.json")],
                    "FORBIDDEN_LEGACY_ROOT_OVERLAP",
                ),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces", "--report-out", str(runs_dir / "inside.json")],
                    "REPORT_OUT_OVERLAPS_RUNS_DIR",
                ),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces", "--report-out", str(sym_report)],
                    "REPORT_OUT_SYMLINK_BLOCKED",
                ),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces", "--report-out", str(report_pii_path)],
                    "OUTPUT_EXISTS",
                ),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces", "--report-out", str(base / "no_such_dir" / "out.json")],
                    "OUTPUT_PARENT_MISSING",
                ),
            ]
            for argv_case, expected_code in blocked_invocations:
                rc_blk, _o, err_blk = self._run_cli(argv_case, env=env_with_legacy)
                self.assertEqual(rc_blk, 2, f"Expected exit 2 for {argv_case}")
                self.assertEqual(json.loads(err_blk)["error_code"], expected_code)
            self.assertFalse((base / "no_such_dir").exists())

            legacy_lstat_after = os.lstat(fake_legacy)
            self.assertEqual(legacy_lstat_before.st_mtime_ns, legacy_lstat_after.st_mtime_ns)
            self.assertEqual(legacy_lstat_before.st_ctime_ns, legacy_lstat_after.st_ctime_ns)

    def test_syn_neg_3_hot_pause_salt_validation_and_synthetic_volume_zero_contamination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1) Hot-reloaded EMULATRX_RETENTION_PAUSED and EMULATRX_RETENTION_CONTROL_FILE (including fail-closed "maybe").
            runs_dir = base / "runs_hot"
            runs_dir.mkdir(mode=0o700)
            _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                _hex32(1, "3"),
                state="completed",
                queued_utc=_iso_z(T0_UTC),
                started_utc=_iso_z(T0_UTC),
                finished_utc=_iso_z(T0_UTC),
            )
            ctrl_file = base / "retention_control.json"
            ctrl_file.write_text('{"paused": false}\n', encoding="utf-8")

            # Active round before pause -> finds 1 expired candidate.
            rep_active = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                env={"EMULATRX_RETENTION_CONTROL_FILE": str(ctrl_file)},
            )
            self.assertFalse(rep_active["retention_paused"])
            self.assertEqual(rep_active["summary"]["would_evict_ttl_count"], 1)

            # Hot-update control file to {"paused": true} in same process without restart!
            ctrl_file.write_text('{"paused": true}\n', encoding="utf-8")
            rep_ctrl_paused = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                env={"EMULATRX_RETENTION_CONTROL_FILE": str(ctrl_file)},
            )
            self.assertTrue(rep_ctrl_paused["retention_paused"])
            self.assertEqual(rep_ctrl_paused["status"], "paused")
            self.assertEqual(rep_ctrl_paused["summary"]["would_evict_ttl_count"], 0)
            self.assertEqual(rep_ctrl_paused["summary"]["actual_deleted_count"], 0)

            # Env EMULATRX_RETENTION_PAUSED="true" and invalid "maybe" -> fail-closed paused!
            rep_env_paused = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                env={"EMULATRX_RETENTION_PAUSED": "true"},
            )
            self.assertTrue(rep_env_paused["retention_paused"])

            rep_env_maybe = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                env={"EMULATRX_RETENTION_PAUSED": "maybe"},
            )
            self.assertTrue(rep_env_maybe["retention_paused"])
            self.assertEqual(rep_env_maybe["gate_verdict"], "FAIL_CLOSED_BLOCKED")

            ctrl_file.write_text("{corrupt-json", encoding="utf-8")
            rep_ctrl_corrupt = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                env={"EMULATRX_RETENTION_CONTROL_FILE": str(ctrl_file)},
            )
            self.assertTrue(rep_ctrl_corrupt["retention_paused"])
            self.assertEqual(rep_ctrl_corrupt["gate_verdict"], "FAIL_CLOSED_BLOCKED")

            # 2) Invalid EMULATRX_AUDIT_SALT_FILE cases -> CLI exit code 2 (AUDIT_SALT_INVALID).
            bad_short_salt = base / "short.salt"
            bad_short_salt.write_text("too-short\n", encoding="utf-8")
            os.chmod(bad_short_salt, 0o400)

            bad_perm_salt = base / "perm0644.salt"
            bad_perm_salt.write_text("s" * 48 + "\n", encoding="utf-8")
            os.chmod(bad_perm_salt, 0o644)

            sym_salt = base / "sym.salt"
            os.symlink(bad_perm_salt, sym_salt)

            for bad_salt_path in (base / "missing.salt", bad_short_salt, bad_perm_salt, sym_salt):
                rc_salt, _o, err_salt = self._run_cli(
                    ["--dry-run", "--runs-dir", str(runs_dir), "--namespace", "syn_tenant_a"],
                    env={"EMULATRX_AUDIT_SALT_FILE": str(bad_salt_path)},
                )
                self.assertEqual(rc_salt, 2)
                self.assertEqual(json.loads(err_salt)["error_code"], "AUDIT_SALT_INVALID")

            # 3) Pure synthetic volume (:8614 hardlock) -> verify_volume_blank_or_synthetic passes 100% after dry-run!
            synth_vol = base / "pure_synth_volume"
            synth_env = {
                "EMULATRX_RUNS_DIR": str(synth_vol),
                "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
                "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "1",
            }
            with mock.patch.dict(os.environ, synth_env, clear=False):
                runner = TTERunner(synth_vol)
                syn_fname, syn_csv_bytes = generate_sample_cohort_csv_bytes(
                    "t2dm_cv_carolina",
                    force_syn_ids=True,
                )
                runner.save_session_cohort(
                    syn_csv_bytes,
                    syn_fname,
                    sample_id="t2dm_cv_carolina",
                )
                started = runner.start(
                    PREVIEW_PROTOCOL,
                    seed=42,
                    cases=1000,
                    weight_method="overlap",
                    bootstrap_iterations=20,
                )
                for _ in range(400):
                    if runner.get(started["run_id"])["state"] in ("completed", "blocked", "failed"):
                        break
                    threading.Event().wait(0.05)
                self.assertEqual(runner.get(started["run_id"])["state"], "completed")

            verify_volume_blank_or_synthetic(synth_vol)
            synth_snap_before = _snapshot_tree_identity(synth_vol)

            rc_synth, _o_syn, err_syn = self._run_cli(
                [
                    "--dry-run",
                    "--runs-dir",
                    str(synth_vol),
                    "--namespace",
                    "default",
                    "--now-utc",
                    _iso_z(datetime.now(timezone.utc) + timedelta(hours=72)),
                ],
                env=synth_env,
            )
            self.assertEqual(rc_synth, 0, err_syn)
            verify_volume_blank_or_synthetic(synth_vol)
            self.assertEqual(synth_snap_before, _snapshot_tree_identity(synth_vol))

    def test_syn_neg_4_concurrent_threads_and_subprocesses_readonly_and_ast_zero_delete_guard(self) -> None:
        # 1) Static AST zero-physical-delete guard across emulatrx_preview/retention_dryrun.py & scripts/retention_dryrun.py.
        forbidden_delete_names = {"rmtree", "unlink", "remove", "rmdir"}
        for rel_module in ("emulatrx_preview/retention_dryrun.py", "scripts/retention_dryrun.py"):
            mod_path = REPO_ROOT / rel_module
            tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
            delete_calls: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Name) and func.id in forbidden_delete_names:
                        delete_calls.append(f"{rel_module}:{node.lineno}:{func.id}")
                    elif isinstance(func, ast.Attribute) and func.attr in forbidden_delete_names:
                        delete_calls.append(f"{rel_module}:{node.lineno}:{func.attr}")
            self.assertEqual(delete_calls, [], f"Forbidden physical deletion calls found: {delete_calls}")

        # 2) Multi-thread + multi-subprocess concurrent dry-run & 64 KiB executive dossier chunk reads.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir = base / "runs_conc"
            runs_dir.mkdir(mode=0o700)
            salt_file = _write_salt_file(base)

            dossier_64k = (b"<!-- SYN-DOSSIER-BLOCK --><html><body>" + b"X" * 65500 + b"</body></html>")[:65536]
            dossier_sha = _sha256_bytes(dossier_64k)
            t0_s = _iso_z(T0_UTC)

            rid_race = _hex32(1, "4")
            rid_b_ok = _hex32(2, "4")
            rdir_a = _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_race,
                state="completed",
                queued_utc=t0_s,
                started_utc=t0_s,
                finished_utc=t0_s,
                acked=True,
                dossier_bytes=dossier_64k,
            )
            rdir_b = _make_synthetic_run(
                runs_dir,
                "syn_tenant_b",
                rid_b_ok,
                state="completed",
                queued_utc=t0_s,
                started_utc=t0_s,
                finished_utc=t0_s,
                acked=False,
                dossier_bytes=dossier_64k,
            )

            snap_before = _snapshot_tree_identity(runs_dir)
            eval_iso = _iso_z(T0_UTC + timedelta(hours=4, seconds=1))
            barrier = threading.Barrier(6)

            def _thread_dryrun_worker(ns_arg: str | None) -> dict:
                barrier.wait(timeout=15)
                if ns_arg is None:
                    return evaluate_retention_dryrun(
                        runs_dir,
                        all_namespaces=True,
                        now_utc=eval_iso,
                        audit_salt_file=salt_file,
                        env={},
                    )
                return evaluate_retention_dryrun(
                    runs_dir,
                    namespace=ns_arg,
                    now_utc=eval_iso,
                    audit_salt_file=salt_file,
                    env={},
                )

            def _thread_chunk_reader(target_dir: Path) -> str:
                barrier.wait(timeout=15)
                dossier_file = target_dir / "clinician_executive_dossier.html"
                buf = bytearray()
                with dossier_file.open("rb") as stream:
                    for offset in range(0, 65536, MCP_CHUNK_BYTES):
                        stream.seek(offset)
                        piece = stream.read(MCP_CHUNK_BYTES)
                        buf.extend(piece)
                return _sha256_bytes(bytes(buf))

            script_path = REPO_ROOT / "scripts" / "retention_dryrun.py"
            procs = [
                subprocess.Popen(
                    [
                        sys.executable,
                        str(script_path),
                        "--dry-run",
                        "--runs-dir",
                        str(runs_dir),
                        "--all-namespaces",
                        "--now-utc",
                        eval_iso,
                        "--audit-salt-file",
                        str(salt_file),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for _ in range(3)
            ]

            with ThreadPoolExecutor(max_workers=6) as pool:
                futs_dry = [
                    pool.submit(_thread_dryrun_worker, None),
                    pool.submit(_thread_dryrun_worker, "syn_tenant_a"),
                    pool.submit(_thread_dryrun_worker, "syn_tenant_b"),
                ]
                futs_read = [
                    pool.submit(_thread_chunk_reader, rdir_a),
                    pool.submit(_thread_chunk_reader, rdir_a),
                    pool.submit(_thread_chunk_reader, rdir_b),
                ]
                for fut in futs_read:
                    self.assertEqual(fut.result(timeout=20), dossier_sha)
                for fut in futs_dry:
                    res = fut.result(timeout=20)
                    self.assertEqual(res["summary"]["actual_deleted_count"], 0)
                    self.assertEqual(res["summary"]["actual_bytes_written_to_runs_dir"], 0)

            for proc in procs:
                out_txt, err_txt = proc.communicate(timeout=30)
                self.assertEqual(proc.returncode, 0, err_txt)
                parsed = json.loads(out_txt)
                self.assertEqual(parsed["gate_verdict"], "PASS_READY_FOR_OBSERVATION")
                self.assertEqual(parsed["summary"]["actual_deleted_count"], 0)

            # 3) Verify `python -m emulatrx_preview.retention_dryrun` AND zero fastapi/starlette/mcp dependency.
            mod_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "emulatrx_preview.retention_dryrun",
                    "--dry-run",
                    "--runs-dir",
                    str(runs_dir),
                    "--namespace",
                    "syn_tenant_a",
                    "--audit-salt-file",
                    str(salt_file),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(mod_proc.returncode, 0, mod_proc.stderr)
            self.assertEqual(json.loads(mod_proc.stdout)["clock_source"], "system_utc")

            no_web_deps_code = (
                "import sys, json\n"
                "for pkg in ('fastapi', 'starlette', 'mcp', 'httpx', 'uvicorn'):\n"
                "    sys.modules[pkg] = None\n"
                "from emulatrx_preview.retention_dryrun import evaluate_retention_dryrun\n"
                f"rep = evaluate_retention_dryrun({str(runs_dir)!r}, all_namespaces=True, now_utc={eval_iso!r})\n"
                "assert rep['summary']['actual_deleted_count'] == 0\n"
                "print('NO_WEB_DEPS_OK')\n"
            )
            noweb_proc = subprocess.run(
                [sys.executable, "-c", no_web_deps_code],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(noweb_proc.returncode, 0, noweb_proc.stderr)
            self.assertIn("NO_WEB_DEPS_OK", noweb_proc.stdout)

            self.assertEqual(snap_before, _snapshot_tree_identity(runs_dir))

    def test_syn_neg_5_codex_round1_blocking_regressions(self) -> None:
        """Regression suite covering all 6 Codex Round-1 Blocking findings (B1..B6)."""
        # B1: Single-namespace & all-namespace intermediate symlink traversal refusal + _root_has_sym consumption.
        with tempfile.TemporaryDirectory() as tmp_b1:
            base = Path(tmp_b1)
            runs_dir = base / "runs"
            runs_dir.mkdir(mode=0o700)
            outside_users = base / "outside_users"
            outside_run_dir = outside_users / "syn_tenant_a" / "runs" / _hex32(1, "5")
            outside_run_dir.mkdir(mode=0o700, parents=True)
            (outside_run_dir / "status.json").write_text(
                json.dumps(
                    {
                        "run_id": _hex32(1, "5"),
                        "user_namespace": "syn_tenant_a",
                        "state": "completed",
                        "started_utc": _iso_z(T0_UTC),
                        "finished_utc": _iso_z(T0_UTC),
                    }
                ),
                encoding="utf-8",
            )
            os.symlink(outside_users, runs_dir / "users")

            rep_b1_single = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                env={},
            )
            self.assertEqual(rep_b1_single["gate_verdict"], "FAIL_CLOSED_BLOCKED")
            self.assertEqual(rep_b1_single["summary"]["runs_scanned"], 0)
            self.assertEqual(rep_b1_single["summary"]["would_evict_ttl_count"], 0)
            self.assertGreaterEqual(rep_b1_single["summary"]["fail_closed_anomalies"], 1)
            self.assertEqual(rep_b1_single["summary"]["cross_tenant_candidates"], 0)
            self.assertIn(
                "SYMLINK_DETECTED_FAIL_CLOSED",
                [o["reason_code"] for o in rep_b1_single["objects"]],
            )

            # Also verify _root_has_sym blocks single-namespace scan even when symlink sits elsewhere in runs_dir.
            runs_dir_root_sym = base / "runs_root_sym"
            runs_dir_root_sym.mkdir(mode=0o700)
            _make_synthetic_run(
                runs_dir_root_sym,
                "syn_tenant_a",
                _hex32(2, "5"),
                state="completed",
                started_utc=_iso_z(T0_UTC),
                finished_utc=_iso_z(T0_UTC),
            )
            os.symlink(outside_users, runs_dir_root_sym / "sessions")
            rep_b1_rootsym = evaluate_retention_dryrun(
                runs_dir_root_sym,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=1)),
                env={},
            )
            self.assertEqual(rep_b1_rootsym["gate_verdict"], "FAIL_CLOSED_BLOCKED")
            self.assertGreaterEqual(rep_b1_rootsym["summary"]["fail_closed_anomalies"], 1)
            self.assertEqual(rep_b1_rootsym["summary"]["cross_tenant_candidates"], 0)
            self.assertIn(
                "SYMLINK_DETECTED_FAIL_CLOSED",
                [o["reason_code"] for o in rep_b1_rootsym["objects"]],
            )

        # B2: Unreadable runs_dir / subdirectory OSError (chmod 000 + simulated scandir PermissionError) -> FAIL_CLOSED_BLOCKED.
        with tempfile.TemporaryDirectory() as tmp_b2:
            base = Path(tmp_b2)
            unreadable_runs = base / "runs_chmod000"
            unreadable_runs.mkdir(mode=0o700)
            _make_synthetic_run(
                unreadable_runs,
                "syn_tenant_a",
                _hex32(10, "5"),
                state="completed",
                started_utc=_iso_z(T0_UTC),
                finished_utc=_iso_z(T0_UTC),
            )
            try:
                os.chmod(unreadable_runs, 0o000)
                if hasattr(os, "geteuid") and os.geteuid() != 0:
                    for kwargs in ({"all_namespaces": True}, {"namespace": "syn_tenant_a"}):
                        rep_perm = evaluate_retention_dryrun(
                            unreadable_runs,
                            now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                            env={},
                            **kwargs,
                        )
                        self.assertEqual(rep_perm["gate_verdict"], "FAIL_CLOSED_BLOCKED")
                        self.assertGreaterEqual(rep_perm["summary"]["fail_closed_anomalies"], 1)
                        self.assertNotEqual(rep_perm["gate_verdict"], "PASS_READY_FOR_OBSERVATION")
            finally:
                os.chmod(unreadable_runs, 0o700)

            with mock.patch("os.scandir", side_effect=PermissionError(13, "Permission denied")):
                rep_mock_perm = evaluate_retention_dryrun(
                    unreadable_runs,
                    all_namespaces=True,
                    now_utc=_iso_z(T0_UTC + timedelta(hours=5)),
                    env={},
                )
                self.assertEqual(rep_mock_perm["gate_verdict"], "FAIL_CLOSED_BLOCKED")
                self.assertGreaterEqual(rep_mock_perm["summary"]["fail_closed_anomalies"], 1)

        # B3: Zero path, zero OS strerror, and zero user-input sentinel leakage in CLI stderr/stdout & Python exceptions.
        with tempfile.TemporaryDirectory() as tmp_b3:
            base = Path(tmp_b3)
            runs_dir = base / "runs_b3"
            runs_dir.mkdir(mode=0o700)
            sentinel_dir = base / "SYN-PATIENT-SECRET-DIR"
            sentinel_dir.mkdir(mode=0o700)
            ro_report_target = sentinel_dir / "SYN-PATIENT-SECRET-OUT.json"
            script_path = REPO_ROOT / "scripts" / "retention_dryrun.py"

            try:
                os.chmod(sentinel_dir, 0o500)
                if hasattr(os, "geteuid") and os.geteuid() != 0:
                    proc_ro = subprocess.run(
                        [
                            sys.executable,
                            str(script_path),
                            "--dry-run",
                            "--runs-dir",
                            str(runs_dir),
                            "--all-namespaces",
                            "--report-out",
                            str(ro_report_target),
                        ],
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    self.assertEqual(proc_ro.returncode, 2)
                    self.assertEqual(json.loads(proc_ro.stderr)["error_code"], "REPORT_WRITE_FAILED")
                    for leaked in ("SYN-PATIENT-SECRET", "SYN-", str(base), "/"):
                        self.assertNotIn(leaked, proc_ro.stdout)
                        self.assertNotIn(leaked, proc_ro.stderr)
            finally:
                os.chmod(sentinel_dir, 0o700)

            # Also verify mocked OSError containing sentinel filename on os.open never leaks into stderr or ContractError.
            with mock.patch(
                "os.open",
                side_effect=PermissionError(13, "Permission denied", "/Users/SYN-PATIENT-SECRET/report.json"),
            ):
                rc_mock_ro, out_ro, err_ro = self._run_cli(
                    [
                        "--dry-run",
                        "--runs-dir",
                        str(runs_dir),
                        "--all-namespaces",
                        "--report-out",
                        str(sentinel_dir / "fresh_out.json"),
                    ],
                    env={},
                )
                self.assertEqual(rc_mock_ro, 2)
                self.assertEqual(json.loads(err_ro)["error_code"], "REPORT_WRITE_FAILED")
                for leaked in ("SYN-PATIENT-SECRET", "SYN-", "Users", "/"):
                    self.assertNotIn(leaked, out_ro)
                    self.assertNotIn(leaked, err_ro)

            # Unknown CLI flags & bad env/path arguments containing sentinels MUST NOT echo back in stderr or stdout.
            hostile_cli_cases = [
                (
                    ["--dry-run", "--unknown-SYN-PATIENT-SECRET=/Users/alice/secret.csv"],
                    {},
                    "INVALID_CLI_ARGUMENTS",
                ),
                (
                    ["--dry-run", "--runs-dir", str(sentinel_dir / "missing-SYN-PATIENT-SECRET"), "--all-namespaces"],
                    {},
                    "RUNS_DIR_NOT_FOUND",
                ),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces", "--now-utc", "SYN-PATIENT-SECRET"],
                    {},
                    "INVALID_NOW_UTC",
                ),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces"],
                    {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "SYN-PATIENT-SECRET"},
                    "SYNTHETIC_ISOLATION_VIOLATION",
                ),
                (
                    ["--dry-run", "--runs-dir", str(runs_dir), "--all-namespaces"],
                    {"EMULATRX_AUDIT_SALT_FILE": str(sentinel_dir / "SYN-PATIENT-SECRET.salt")},
                    "AUDIT_SALT_INVALID",
                ),
            ]
            for argv_case, env_case, expected_err in hostile_cli_cases:
                rc_h, out_h, err_h = self._run_cli(argv_case, env=env_case)
                self.assertEqual(rc_h, 2)
                self.assertEqual(json.loads(err_h)["error_code"], expected_err)
                for leaked in ("SYN-PATIENT-SECRET", "SYN-", "alice", "/"):
                    self.assertNotIn(leaked, out_h)
                    self.assertNotIn(leaked, err_h)

        # B4: In-flight started_utc future skew (+10m > 60s) & all present status/session timestamps validated.
        with tempfile.TemporaryDirectory() as tmp_b4:
            base = Path(tmp_b4)
            runs_dir = base / "runs_b4"
            runs_dir.mkdir(mode=0o700)
            salt_file = _write_salt_file(base)

            rid_future_start = _hex32(21, "5")
            _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_future_start,
                state="running",
                queued_utc="2026-12-10T00:00:00Z",
                started_utc="2026-12-10T00:20:00Z",
            )
            sid_future_ref = _hex32(22, "5")
            _make_synthetic_session(
                runs_dir,
                "syn_tenant_a",
                sid_future_ref,
                created_utc="2026-12-10T00:00:00Z",
                updated_utc="2026-12-10T00:05:00Z",
                last_referenced_utc="2026-12-10T00:25:00Z",
            )
            sid_inverted_ref = _hex32(23, "5")
            _make_synthetic_session(
                runs_dir,
                "syn_tenant_a",
                sid_inverted_ref,
                created_utc="2026-12-10T00:08:00Z",
                last_referenced_utc="2026-12-10T00:02:00Z",
            )

            rep_b4 = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc="2026-12-10T00:10:00Z",
                audit_salt_file=salt_file,
                env={},
            )
            self.assertEqual(rep_b4["gate_verdict"], "FAIL_CLOSED_BLOCKED")
            self.assertEqual(rep_b4["summary"]["fail_closed_anomalies"], 3)
            idx_b4 = self._index_objects(rep_b4)
            for obj_t, obj_id in (
                ("run", rid_future_start),
                ("session", sid_future_ref),
                ("session", sid_inverted_ref),
            ):
                entry = idx_b4[hash_object(FIXED_TEST_SALT, "syn_tenant_a", obj_t, obj_id)]
                self.assertEqual(entry["decision"], "FAIL_CLOSED_SKIP")
                self.assertEqual(entry["reason_code"], "TIMESTAMP_CLOCK_SKEW_OR_FUTURE")

        # B5: Active <30m running run referencing an empty session without session_meta.json MUST emit FAIL_CLOSED_SKIP.
        with tempfile.TemporaryDirectory() as tmp_b5:
            base = Path(tmp_b5)
            runs_dir = base / "runs_b5"
            runs_dir.mkdir(mode=0o700)
            salt_file = _write_salt_file(base)

            sid_empty_ref = _hex32(31, "5")
            rid_active_ref = _hex32(32, "5")
            _make_synthetic_session(runs_dir, "syn_tenant_a", sid_empty_ref, write_meta=False)
            _make_synthetic_run(
                runs_dir,
                "syn_tenant_a",
                rid_active_ref,
                state="running",
                queued_utc=_iso_z(T0_UTC),
                session_id=sid_empty_ref,
            )

            rep_b5 = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(minutes=10)),
                audit_salt_file=salt_file,
                env={},
            )
            self.assertEqual(rep_b5["gate_verdict"], "FAIL_CLOSED_BLOCKED")
            self.assertEqual(rep_b5["summary"]["fail_closed_anomalies"], 1)
            self.assertEqual(rep_b5["summary"]["would_evict_ttl_count"], 0)
            self.assertEqual(rep_b5["summary"]["would_evict_soft_quota_count"], 0)

            idx_b5 = self._index_objects(rep_b5)
            run_entry_b5 = idx_b5[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "run", rid_active_ref)]
            self.assertEqual(run_entry_b5["decision"], "KEEP_PROTECTED")

            sess_entry_b5 = idx_b5[hash_object(FIXED_TEST_SALT, "syn_tenant_a", "session", sid_empty_ref)]
            self.assertEqual(sess_entry_b5["decision"], "FAIL_CLOSED_SKIP")
            self.assertEqual(sess_entry_b5["reason_code"], "MISSING_OR_INVALID_SESSION_TIMESTAMP")
            self.assertEqual(sess_entry_b5["referenced_by_protected_run_count"], 1)
            self.assertEqual(rep_b5["namespace_summaries"][0]["sessions_protected"], 1)

        # B6: Corrupt upload ticket JSON & missing user_namespace ticket fail closed in BOTH single and all namespaces.
        with tempfile.TemporaryDirectory() as tmp_b6a:
            base = Path(tmp_b6a)
            runs_dir = base / "runs_b6a"
            runs_dir.mkdir(mode=0o700)
            (runs_dir / "upload_tickets").mkdir(mode=0o700)
            (runs_dir / "upload_tickets" / "corrupt_ticket_0001.json").write_text("{corrupt-json", encoding="utf-8")

            rep_b6_corrupt_single = evaluate_retention_dryrun(
                runs_dir,
                namespace="syn_tenant_a",
                now_utc=_iso_z(T0_UTC + timedelta(hours=1)),
                env={},
            )
            self.assertEqual(rep_b6_corrupt_single["gate_verdict"], "FAIL_CLOSED_BLOCKED")
            self.assertEqual(rep_b6_corrupt_single["summary"]["fail_closed_anomalies"], 1)
            self.assertEqual(rep_b6_corrupt_single["summary"]["cross_tenant_candidates"], 0)
            self.assertEqual(rep_b6_corrupt_single["objects"][0]["decision"], "FAIL_CLOSED_SKIP")
            self.assertEqual(rep_b6_corrupt_single["objects"][0]["reason_code"], "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY")

        with tempfile.TemporaryDirectory() as tmp_b6b:
            base = Path(tmp_b6b)
            runs_dir = base / "runs_b6b"
            runs_dir.mkdir(mode=0o700)
            (runs_dir / "upload_tickets").mkdir(mode=0o700)
            (runs_dir / "upload_tickets" / "missing_ns_ticket_0002.json").write_text(
                json.dumps(
                    {
                        "ticket_id": "missing_ns_ticket_0002",
                        "expires_at": T0_UTC.timestamp(),
                        "used": False,
                    }
                ),
                encoding="utf-8",
            )

            for kwargs in (
                {"all_namespaces": True},
                {"namespace": "default"},
                {"namespace": "syn_tenant_a"},
            ):
                rep_b6_no_ns = evaluate_retention_dryrun(
                    runs_dir,
                    now_utc=_iso_z(T0_UTC + timedelta(hours=1)),
                    env={},
                    **kwargs,
                )
                self.assertEqual(rep_b6_no_ns["gate_verdict"], "FAIL_CLOSED_BLOCKED")
                self.assertEqual(rep_b6_no_ns["summary"]["would_evict_ttl_count"], 0)
                self.assertEqual(rep_b6_no_ns["summary"]["fail_closed_anomalies"], 1)
                self.assertEqual(rep_b6_no_ns["summary"]["cross_tenant_candidates"], 0)
                self.assertEqual(rep_b6_no_ns["objects"][0]["decision"], "FAIL_CLOSED_SKIP")
                self.assertEqual(rep_b6_no_ns["objects"][0]["reason_code"], "UNEXPECTED_ROOT_OR_ORPHAN_ENTRY")

    def test_syn_neg_6_codex_round2_python_api_cyclic_symlink_and_nul_zero_leak(self) -> None:
        """Round-2 B3 regression: cyclic symlinks & embedded-NUL paths via Python API raise static unchained errors."""
        sentinel = "SYN-PATIENT-SECRET-999"

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            valid_runs_dir = base / "valid_runs"
            valid_runs_dir.mkdir(mode=0o700)
            valid_out_dir = base / "valid_out"
            valid_out_dir.mkdir(mode=0o700)
            valid_salt_file = _write_salt_file(base)
            valid_out_candidate = valid_out_dir / "never_created_report.json"

            snap_before = _snapshot_tree_identity(valid_runs_dir)

            # 1. Self-pointing cyclic symlink containing sentinel.
            loop_self = base / f"{sentinel}-SELF"
            os.symlink(str(loop_self), str(loop_self))

            # 2. Two-node mutual symlink cycle containing sentinel.
            loop_a = base / f"{sentinel}-LOOP-A"
            loop_b = base / f"{sentinel}-LOOP-B"
            os.symlink(str(loop_b), str(loop_a))
            os.symlink(str(loop_a), str(loop_b))

            # 3. Nested child underneath a cyclic symlink containing sentinel.
            loop_child = loop_self / f"nested-{sentinel}.json"

            # 4. Embedded NUL byte path containing sentinel.
            nul_path = f"{base}/{sentinel}\x00/secret.json"

            def _assert_zero_leak_static_error(
                call: object,
                expected_codes: set[str],
            ) -> None:
                assert callable(call)
                with self.assertRaises(RetentionDryRunError) as ctx:
                    call()
                exc = ctx.exception
                self.assertIsInstance(exc, ContractError)
                self.assertIn(exc.code, expected_codes)
                self.assertEqual(exc.args, (STATIC_ERROR_DETAILS[exc.code],))
                self.assertIsNone(exc.__cause__)
                self.assertIsNone(exc.__context__)
                formatted_tb = "".join(traceback.format_exception(exc))
                for surface in (str(exc), repr(exc), repr(exc.args), formatted_tb):
                    self.assertEqual(surface.count(sentinel), 0, msg=f"Sentinel leaked in: {surface}")
                    self.assertEqual(surface.count("SYN-"), 0, msg=f"SYN- prefix leaked in: {surface}")
                    self.assertEqual(surface.count(str(base)), 0, msg=f"Temp path leaked in: {surface}")
                    self.assertEqual(surface.count("\x00"), 0, msg=f"NUL byte leaked in: {surface}")

            for bad_input, is_nul in (
                (loop_self, False),
                (loop_a, False),
                (loop_child, False),
                (nul_path, True),
            ):
                expected_runs_codes = {"RUNS_DIR_INVALID"} if is_nul else {"RUNS_DIR_SYMLINK_BLOCKED"}
                expected_report_codes = {"REPORT_OUT_INVALID"} if is_nul else {"REPORT_OUT_SYMLINK_BLOCKED"}

                # (a) runs_dir via evaluate_retention_dryrun, validate_runs_dir_readonly, write_dryrun_report_exclusive
                _assert_zero_leak_static_error(
                    lambda b=bad_input: evaluate_retention_dryrun(b, all_namespaces=True, env={}),
                    expected_runs_codes,
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: evaluate_retention_dryrun(
                        None,
                        all_namespaces=True,
                        env={"EMULATRX_RUNS_DIR": str(b)},
                    ),
                    expected_runs_codes,
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: validate_runs_dir_readonly(b, env={}),
                    expected_runs_codes,
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: write_dryrun_report_exclusive(
                        valid_out_candidate,
                        b"{}\n",
                        runs_dir=b,
                        env={},
                    ),
                    expected_runs_codes,
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: compute_scope_a_handback_state_readonly(
                        b,
                        _hex32(1, "6"),
                        "default",
                        {"state": "completed"},
                        env={},
                    ),
                    expected_runs_codes,
                )

                # (b) audit_salt_file via resolve_audit_salt & evaluate_retention_dryrun
                _assert_zero_leak_static_error(
                    lambda b=bad_input: resolve_audit_salt(audit_salt_file=b, env={}),
                    {"AUDIT_SALT_INVALID"},
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: resolve_audit_salt(env={"EMULATRX_AUDIT_SALT_FILE": str(b)}),
                    {"AUDIT_SALT_INVALID"},
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: evaluate_retention_dryrun(
                        valid_runs_dir,
                        all_namespaces=True,
                        audit_salt_file=b,
                        env={},
                    ),
                    {"AUDIT_SALT_INVALID"},
                )

                # (c) report_out via write_dryrun_report_exclusive & validate_report_out_path
                _assert_zero_leak_static_error(
                    lambda b=bad_input: write_dryrun_report_exclusive(
                        b,
                        b"{}\n",
                        runs_dir=valid_runs_dir,
                        env={},
                    ),
                    expected_report_codes,
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: write_dryrun_report_exclusive(b, b"{}\n", env={}),
                    expected_report_codes,
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: validate_report_out_path(b, runs_dir=valid_runs_dir, env={}),
                    expected_report_codes,
                )

                # (d) EMULATRX_FORBIDDEN_LEGACY_ROOTS via evaluate_retention_dryrun, resolve_audit_salt, write_dryrun_report_exclusive
                _assert_zero_leak_static_error(
                    lambda b=bad_input: evaluate_retention_dryrun(
                        valid_runs_dir,
                        all_namespaces=True,
                        env={"EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(b)},
                    ),
                    {"FORBIDDEN_LEGACY_ROOT_OVERLAP"},
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: resolve_audit_salt(
                        env={"EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(b)},
                    ),
                    {"FORBIDDEN_LEGACY_ROOT_OVERLAP"},
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: resolve_audit_salt(
                        audit_salt_file=valid_salt_file,
                        env={"EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(b)},
                    ),
                    {"FORBIDDEN_LEGACY_ROOT_OVERLAP"},
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: write_dryrun_report_exclusive(
                        valid_out_candidate,
                        b"{}\n",
                        runs_dir=valid_runs_dir,
                        env={"EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(b)},
                    ),
                    {"FORBIDDEN_LEGACY_ROOT_OVERLAP"},
                )

                # (e) EMULATRX_RETENTION_CONTROL_FILE via evaluate_retention_dryrun & resolve_retention_pause_state
                _assert_zero_leak_static_error(
                    lambda b=bad_input: evaluate_retention_dryrun(
                        valid_runs_dir,
                        all_namespaces=True,
                        env={"EMULATRX_RETENTION_CONTROL_FILE": str(b)},
                    ),
                    {"CONTROL_FILE_PATH_INVALID"},
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: resolve_retention_pause_state(
                        env={"EMULATRX_RETENTION_CONTROL_FILE": str(b)},
                    ),
                    {"CONTROL_FILE_PATH_INVALID"},
                )
                _assert_zero_leak_static_error(
                    lambda b=bad_input: is_retention_paused(
                        env={"EMULATRX_RETENTION_CONTROL_FILE": str(b)},
                    ),
                    {"CONTROL_FILE_PATH_INVALID"},
                )

            # (f) Outer public-API catch-all guard: even an unexpected internal RuntimeError with sentinel text is scrubbed
            # and unchained (`__cause__ is None` and `__context__ is None`).
            with mock.patch(
                "emulatrx_preview.retention_dryrun._discover_namespaces_readonly",
                side_effect=RuntimeError(f"Symlink loop from '{base}/{sentinel}'"),
            ):
                _assert_zero_leak_static_error(
                    lambda: evaluate_retention_dryrun(valid_runs_dir, all_namespaces=True, env={}),
                    {"INTERNAL_DRYRUN_ERROR"},
                )

            self.assertFalse(valid_out_candidate.exists())
            self.assertEqual(snap_before, _snapshot_tree_identity(valid_runs_dir))

    def test_syn_neg_7_codex_round3_report_out_env_disjointness_and_control_file_two_tier_contract(self) -> None:
        """Round-3 regressions: write_dryrun_report_exclusive env runs_dir guard & two-tier control-file contract."""
        sentinel = "SYN-PATIENT-SECRET-R3"

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs_dir_a = base / "runs_vol_a"
            runs_dir_a.mkdir(mode=0o700)
            runs_dir_b = base / "runs_vol_b"
            runs_dir_b.mkdir(mode=0o700)
            out_dir = base / "safe_reports"
            out_dir.mkdir(mode=0o700)

            snap_a_before = _snapshot_tree_identity(runs_dir_a)
            snap_b_before = _snapshot_tree_identity(runs_dir_b)

            def _assert_unchained_static_error(call: object, expected_code: str) -> None:
                assert callable(call)
                with self.assertRaises(RetentionDryRunError) as ctx:
                    call()
                exc = ctx.exception
                self.assertIsInstance(exc, ContractError)
                self.assertEqual(exc.code, expected_code)
                self.assertEqual(exc.args, (STATIC_ERROR_DETAILS[expected_code],))
                self.assertIsNone(exc.__cause__)
                self.assertIsNone(exc.__context__)
                tb_text = "".join(traceback.format_exception(exc))
                for surface in (str(exc), repr(exc), repr(exc.args), tb_text):
                    self.assertEqual(surface.count(sentinel), 0, msg=f"Sentinel leaked in: {surface}")
                    self.assertEqual(surface.count("SYN-"), 0, msg=f"SYN- leaked in: {surface}")
                    self.assertEqual(surface.count(str(base)), 0, msg=f"Path leaked in: {surface}")
                    self.assertEqual(surface.count("\x00"), 0)

            # --- Part 1 (Blocking 1): write_dryrun_report_exclusive & validate_report_out_path env/runs_dir guards ---
            with mock.patch("emulatrx_preview.retention_dryrun.os.open") as mock_os_open:
                # 1a) Exact Round-3 probe: runs_dir=None while env["EMULATRX_RUNS_DIR"] points at runs_dir_a.
                _assert_unchained_static_error(
                    lambda: write_dryrun_report_exclusive(
                        runs_dir_a / f"inside-{sentinel}.json",
                        b"{}\n",
                        env={"EMULATRX_RUNS_DIR": str(runs_dir_a)},
                    ),
                    "REPORT_OUT_OVERLAPS_RUNS_DIR",
                )
                _assert_unchained_static_error(
                    lambda: validate_report_out_path(
                        runs_dir_a / f"inside-{sentinel}.json",
                        env={"EMULATRX_RUNS_DIR": str(runs_dir_a)},
                    ),
                    "REPORT_OUT_OVERLAPS_RUNS_DIR",
                )

                # 1b) runs_dir=None & env=None falling back to os.environ["EMULATRX_RUNS_DIR"].
                with mock.patch.dict(os.environ, {"EMULATRX_RUNS_DIR": str(runs_dir_a)}, clear=False):
                    _assert_unchained_static_error(
                        lambda: write_dryrun_report_exclusive(
                            runs_dir_a / f"osenv-{sentinel}.json",
                            b"{}\n",
                        ),
                        "REPORT_OUT_OVERLAPS_RUNS_DIR",
                    )

                # 1c) Missing or blank runs_dir AND missing or blank EMULATRX_RUNS_DIR -> RUNS_DIR_REQUIRED (0 os.open).
                for empty_kwargs in (
                    {"env": {}},
                    {"env": {"EMULATRX_RUNS_DIR": ""}},
                    {"env": {"EMULATRX_RUNS_DIR": "   "}},
                    {"runs_dir": "", "env": {}},
                    {"runs_dir": "   ", "env": {"EMULATRX_RUNS_DIR": str(runs_dir_a)}},
                ):
                    _assert_unchained_static_error(
                        lambda kw=empty_kwargs: write_dryrun_report_exclusive(
                            out_dir / f"no-runs-{sentinel}.json",
                            b"{}\n",
                            **kw,
                        ),
                        "RUNS_DIR_REQUIRED",
                    )
                    _assert_unchained_static_error(
                        lambda kw=empty_kwargs: validate_report_out_path(
                            out_dir / f"no-runs-{sentinel}.json",
                            **kw,
                        ),
                        "RUNS_DIR_REQUIRED",
                    )

                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("EMULATRX_RUNS_DIR", None)
                    _assert_unchained_static_error(
                        lambda: write_dryrun_report_exclusive(
                            out_dir / f"no-osenv-runs-{sentinel}.json",
                            b"{}\n",
                        ),
                        "RUNS_DIR_REQUIRED",
                    )

                # 1d) Both explicit runs_dir AND env["EMULATRX_RUNS_DIR"] supplied -> BOTH are protected from overlap!
                _assert_unchained_static_error(
                    lambda: write_dryrun_report_exclusive(
                        runs_dir_b / f"dual-b-{sentinel}.json",
                        b"{}\n",
                        runs_dir=runs_dir_a,
                        env={"EMULATRX_RUNS_DIR": str(runs_dir_b)},
                    ),
                    "REPORT_OUT_OVERLAPS_RUNS_DIR",
                )
                _assert_unchained_static_error(
                    lambda: write_dryrun_report_exclusive(
                        runs_dir_a / f"dual-a-{sentinel}.json",
                        b"{}\n",
                        runs_dir=runs_dir_a,
                        env={"EMULATRX_RUNS_DIR": str(runs_dir_b)},
                    ),
                    "REPORT_OUT_OVERLAPS_RUNS_DIR",
                )

                self.assertEqual(mock_os_open.call_count, 0)

            # 1e) Positive env-only report write strictly outside runs_dir_a succeeds with mode 0600 & zero volume drift.
            env_only_out = out_dir / "env_only_valid_report.json"
            write_dryrun_report_exclusive(
                env_only_out,
                b'{"status":"ok"}\n',
                env={"EMULATRX_RUNS_DIR": str(runs_dir_a)},
            )
            self.assertTrue(env_only_out.is_file())
            self.assertEqual(stat.S_IMODE(os.lstat(env_only_out).st_mode), 0o600)
            self.assertEqual(snap_a_before, _snapshot_tree_identity(runs_dir_a))
            self.assertEqual(snap_b_before, _snapshot_tree_identity(runs_dir_b))

            # --- Part 2 (Non-blocking 1): Two-tier contract on EMULATRX_RETENTION_CONTROL_FILE ---
            regular_ctrl = base / "valid_ctrl.json"
            regular_ctrl.write_text('{"paused": false}\n', encoding="utf-8")
            sym_ctrl = base / f"sym-{sentinel}.json"
            os.symlink(str(regular_ctrl), str(sym_ctrl))
            ctrl_dir_target = base / f"dir-ctrl-{sentinel}"
            ctrl_dir_target.mkdir(mode=0o700)
            fake_legacy_ctrl = base / f"legacy-{sentinel}"
            fake_legacy_ctrl.mkdir(mode=0o700)
            overlong_seg = f"{sentinel}-" + ("x" * 260)

            # Tier 1: Path contract violations -> raise static unchained RetentionDryRunError across all public APIs.
            tier1_invalid_ctrl_envs: list[tuple[dict[str, object], str]] = [
                ({"EMULATRX_RETENTION_CONTROL_FILE": 12345}, "CONTROL_FILE_PATH_INVALID"),
                ({"EMULATRX_RETENTION_CONTROL_FILE": None}, "CONTROL_FILE_PATH_INVALID"),
                ({"EMULATRX_RETENTION_CONTROL_FILE": [f"{base}/{sentinel}"]}, "CONTROL_FILE_PATH_INVALID"),
                ({"EMULATRX_RETENTION_CONTROL_FILE": base / f"pathobj-{sentinel}.json"}, "CONTROL_FILE_PATH_INVALID"),
                ({"EMULATRX_RETENTION_CONTROL_FILE": "   "}, "CONTROL_FILE_PATH_INVALID"),
                ({"EMULATRX_RETENTION_CONTROL_FILE": f"{base}/{sentinel}\x00.json"}, "CONTROL_FILE_PATH_INVALID"),
                ({"EMULATRX_RETENTION_CONTROL_FILE": f"{base}/{overlong_seg}.json"}, "CONTROL_FILE_PATH_INVALID"),
                (
                    {"EMULATRX_RETENTION_CONTROL_FILE": f"{base}/absent_parent/{overlong_seg}.json"},
                    "CONTROL_FILE_PATH_INVALID",
                ),
                ({"EMULATRX_RETENTION_CONTROL_FILE": str(sym_ctrl)}, "CONTROL_FILE_PATH_INVALID"),
                ({"EMULATRX_RETENTION_CONTROL_FILE": str(ctrl_dir_target)}, "CONTROL_FILE_PATH_INVALID"),
                (
                    {
                        "EMULATRX_RETENTION_CONTROL_FILE": str(fake_legacy_ctrl / "ctrl.json"),
                        "EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(fake_legacy_ctrl),
                    },
                    "FORBIDDEN_LEGACY_ROOT_OVERLAP",
                ),
            ]
            for bad_env, expected_code in tier1_invalid_ctrl_envs:
                _assert_unchained_static_error(
                    lambda e=bad_env: resolve_retention_pause_state(env=e),  # type: ignore[arg-type]
                    expected_code,
                )
                _assert_unchained_static_error(
                    lambda e=bad_env: is_retention_paused(env=e),  # type: ignore[arg-type]
                    expected_code,
                )
                _assert_unchained_static_error(
                    lambda e=bad_env: evaluate_retention_dryrun(
                        runs_dir_a,
                        all_namespaces=True,
                        env=e,  # type: ignore[arg-type]
                    ),
                    expected_code,
                )

            # Overlong path component (`ENAMETOOLONG`) on other public path inputs also raises static unchained error.
            overlong_candidate = f"{base}/absent_parent/{overlong_seg}"
            _assert_unchained_static_error(
                lambda: evaluate_retention_dryrun(overlong_candidate, all_namespaces=True, env={}),
                "RUNS_DIR_INVALID",
            )
            _assert_unchained_static_error(
                lambda: resolve_audit_salt(audit_salt_file=overlong_candidate, env={}),
                "AUDIT_SALT_INVALID",
            )
            _assert_unchained_static_error(
                lambda: write_dryrun_report_exclusive(
                    overlong_candidate,
                    b"{}\n",
                    runs_dir=runs_dir_a,
                    env={},
                ),
                "REPORT_OUT_INVALID",
            )

            # Tier 2: Valid non-symlink regular file path with missing file, PermissionError, corrupt JSON, or "maybe"
            # -> hot-pause fail-closed `(True, True, ["RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED"])`.
            missing_valid_ctrl = base / "missing_regular_control.json"
            tier2_envs: list[dict[str, str]] = [
                {"EMULATRX_RETENTION_CONTROL_FILE": str(missing_valid_ctrl)},
            ]

            corrupt_ctrl = base / "corrupt_ctrl.json"
            corrupt_ctrl.write_text("{corrupt-json", encoding="utf-8")
            tier2_envs.append({"EMULATRX_RETENTION_CONTROL_FILE": str(corrupt_ctrl)})

            maybe_ctrl = base / "maybe_ctrl.json"
            maybe_ctrl.write_text('{"paused": "maybe"}\n', encoding="utf-8")
            tier2_envs.append({"EMULATRX_RETENTION_CONTROL_FILE": str(maybe_ctrl)})

            for t2_env in tier2_envs:
                paused, invalid_fc, reasons = resolve_retention_pause_state(env=t2_env)
                self.assertTrue(paused)
                self.assertTrue(invalid_fc)
                self.assertEqual(reasons, ["RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED"])
                rep_t2 = evaluate_retention_dryrun(runs_dir_a, all_namespaces=True, env=t2_env)
                self.assertTrue(rep_t2["retention_paused"])
                self.assertEqual(rep_t2["status"], "paused")
                self.assertEqual(rep_t2["gate_verdict"], "FAIL_CLOSED_BLOCKED")

            # Unreadable control file (`chmod 000` + deterministic PermissionError mock for root containers).
            unreadable_ctrl = base / "unreadable_ctrl.json"
            unreadable_ctrl.write_text('{"paused": false}\n', encoding="utf-8")
            unreadable_env = {"EMULATRX_RETENTION_CONTROL_FILE": str(unreadable_ctrl)}
            os.chmod(unreadable_ctrl, 0o000)
            try:
                if os.geteuid() != 0:
                    paused_p, invalid_p, reasons_p = resolve_retention_pause_state(env=unreadable_env)
                    self.assertTrue(paused_p)
                    self.assertTrue(invalid_p)
                    self.assertEqual(reasons_p, ["RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED"])
                    rep_perm = evaluate_retention_dryrun(runs_dir_a, all_namespaces=True, env=unreadable_env)
                    self.assertTrue(rep_perm["retention_paused"])
                    self.assertEqual(rep_perm["gate_verdict"], "FAIL_CLOSED_BLOCKED")
            finally:
                os.chmod(unreadable_ctrl, 0o600)

            with mock.patch.object(
                Path,
                "read_text",
                side_effect=PermissionError(13, "Permission denied", f"{base}/{sentinel}"),
            ):
                paused_m, invalid_m, reasons_m = resolve_retention_pause_state(env=unreadable_env)
                self.assertTrue(paused_m)
                self.assertTrue(invalid_m)
                self.assertEqual(reasons_m, ["RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED"])
                rep_mock_perm = evaluate_retention_dryrun(runs_dir_a, all_namespaces=True, env=unreadable_env)
                self.assertTrue(rep_mock_perm["retention_paused"])
                self.assertEqual(rep_mock_perm["gate_verdict"], "FAIL_CLOSED_BLOCKED")

            self.assertEqual(snap_a_before, _snapshot_tree_identity(runs_dir_a))
            self.assertEqual(snap_b_before, _snapshot_tree_identity(runs_dir_b))


if __name__ == "__main__":
    unittest.main()
