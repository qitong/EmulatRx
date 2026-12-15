"""Comprehensive positive, negative, startup zero-purge, volume isolation, and preflight CLI tests for Item #192."""

from __future__ import annotations

import base64
import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import pandas as pd
from starlette.testclient import TestClient

from emulatrx_preview.isolation_guard import (
    is_blank_or_synthetic_volume_required,
    is_startup_purge_disabled,
    is_synthetic_instance_only,
    parse_strict_bool_env,
    validate_synthetic_instance_env,
)
from emulatrx_preview.tte_runner import (
    MAX_RUNS_PER_USER,
    MAX_SESSIONS_PER_USER,
    RETENTION_SECONDS,
    TTERunner,
)
from emulatrx_preview.web_protocol import default_fields
from emulatrx_tte._common import ContractError
from emulatrx_tte.sample_cohorts import (
    SAMPLE_COHORT_SPECS,
    SAMPLE_ID_ALIASES,
    generate_sample_cohort_csv_bytes,
)
from scripts import preflight_synthetic_isolated_preview as preflight_cli

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = json.loads((ROOT / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8"))


def _make_external_csv_bytes() -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["patient_id", "age", "sex", "initiated_drug", "followup_days", "outcome_event"])
    for idx in range(40):
        writer.writerow(
            [
                f"EXT-PAT-{idx + 1:04d}",
                55 + (idx % 20),
                idx % 2,
                "ActiveDrug" if idx % 2 == 0 else "ControlDrug",
                120 + idx * 5,
                1 if idx % 5 == 0 else (2 if idx % 7 == 0 else 0),
            ]
        )
    return buf.getvalue().encode("utf-8")


def _make_external_xlsx_bytes() -> bytes:
    df = pd.read_csv(io.BytesIO(_make_external_csv_bytes()))
    out = io.BytesIO()
    df.to_excel(out, index=False)
    return out.getvalue()


class EnvFlagAndIsolationGuardTests(unittest.TestCase):
    def test_strict_boolean_parsing_and_invalid_values_fail_closed(self):
        for truthy in ("1", "true", "TRUE", "Yes", "on", " 1 "):
            self.assertTrue(
                parse_strict_bool_env("EMULATRX_SYNTHETIC_INSTANCE_ONLY", default=False, env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": truthy})
            )
        for falsy in ("0", "false", "FALSE", "No", "off", " 0 "):
            self.assertFalse(
                parse_strict_bool_env("EMULATRX_DISABLE_STARTUP_PURGE", default=True, env={"EMULATRX_DISABLE_STARTUP_PURGE": falsy})
            )
        self.assertFalse(is_synthetic_instance_only(env={}))
        self.assertTrue(is_startup_purge_disabled(env={}))
        self.assertFalse(is_blank_or_synthetic_volume_required(env={}))
        self.assertTrue(is_blank_or_synthetic_volume_required(env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1"}))

        for env_name in (
            "EMULATRX_SYNTHETIC_INSTANCE_ONLY",
            "EMULATRX_DISABLE_STARTUP_PURGE",
            "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME",
            "EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER",
        ):
            for bad in ("2", "maybe", "invalid"):
                with self.subTest(env_name=env_name, bad=bad):
                    with self.assertRaisesRegex(RuntimeError, rf"SYNTHETIC_ISOLATION_VIOLATION.*{env_name}"):
                        validate_synthetic_instance_env(env={env_name: bad})

    def test_synthetic_env_isolation_rejects_forbidden_combinations(self):
        forbidden_envs = [
            {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_DISABLE_STARTUP_PURGE": "0"},
            {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "false"},
            {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_MCP_USER_TOKENS_FILE": "/run/secrets/mcp_users.json"},
            {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_MCP_ALLOWED_INGEST_DIR": "/tmp"},
            {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER": "1"},
            {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_ALLOWED_HOSTS": "tte.medinc.cn"},
            {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_ALLOWED_HOSTS": "127.0.0.1:8614,100.121.92.1:8602"},
            {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_ALLOWED_HOSTS": "localhost:8600"},
        ]
        for bad_env in forbidden_envs:
            with self.subTest(bad_env=bad_env):
                with self.assertRaisesRegex(RuntimeError, "SYNTHETIC_ISOLATION_VIOLATION"):
                    validate_synthetic_instance_env(env=bad_env)

    def test_legacy_root_overlap_and_symlink_refusal_with_zero_disk_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_legacy = base / "fake-legacy-preview"
            fake_legacy.mkdir()
            sentinel = fake_legacy / "do_not_touch.txt"
            sentinel.write_text("legacy", encoding="utf-8")
            symlink_to_opt = base / "sneaky-opt-link"
            os.symlink("/opt/emulatrx-preview", symlink_to_opt)
            symlink_to_custom = base / "sneaky-custom-link"
            os.symlink(fake_legacy, symlink_to_custom)
            real_synth = base / "real-synth"
            real_synth.mkdir()
            root_symlink = base / "runs-root-symlink"
            os.symlink(real_synth, root_symlink)

            env_patch = {
                "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
                "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                "EMULATRX_ALLOWED_HOSTS": "testserver",
                "EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(fake_legacy),
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                for candidate in (
                    Path("/opt/emulatrx-preview"),
                    Path("/opt/emulatrx-preview/data/tte"),
                    Path("/opt"),
                    symlink_to_opt / "data" / "tte",
                    fake_legacy,
                    fake_legacy / "child" / "tte",
                    base,  # ancestor of fake_legacy
                    symlink_to_custom / "sub",
                    root_symlink,
                ):
                    with self.subTest(candidate=str(candidate)):
                        with self.assertRaisesRegex(RuntimeError, "SYNTHETIC_ISOLATION_VIOLATION"):
                            TTERunner(candidate)
            self.assertTrue(sentinel.is_file())
            self.assertEqual([p.name for p in fake_legacy.iterdir()], ["do_not_touch.txt"])

    def test_contaminated_volumes_refused_readonly_without_deleting_anything(self):
        cases = (
            "users_tte1",
            "upload_tickets",
            "non_syn_session",
            "tampered_syn_session",
            "unverified_user_run",
            "stray_file",
            "inner_symlink",
        )
        for kind in cases:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "runs"
                root.mkdir(mode=0o700)
                (root / "sessions").mkdir(mode=0o700)

                if kind == "users_tte1":
                    (root / "users" / "tte1" / "sessions").mkdir(parents=True)
                elif kind == "upload_tickets":
                    (root / "upload_tickets").mkdir()
                    (root / "upload_tickets" / "ticket1.json").write_text("{}", encoding="utf-8")
                elif kind == "non_syn_session":
                    sdir = root / "sessions" / ("a" * 32)
                    (sdir / "raw").mkdir(parents=True)
                    fname, raw_legacy = generate_sample_cohort_csv_bytes("cardiorenal_sglt2i", force_syn_ids=False)
                    (sdir / "raw" / fname).write_bytes(raw_legacy)
                    (sdir / "session_meta.json").write_text(
                        json.dumps(
                            {
                                "session_id": "a" * 32,
                                "synthetic_builtin_verified": True,
                                "canonical_sample_id": "cardiorenal_sglt2i",
                                "cohort_relpath": f"raw/{fname}",
                            }
                        ),
                        encoding="utf-8",
                    )
                elif kind == "tampered_syn_session":
                    sdir = root / "sessions" / ("b" * 32)
                    (sdir / "raw").mkdir(parents=True)
                    fname, raw_syn = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)
                    (sdir / "raw" / fname).write_bytes(raw_syn + b"\n")
                    (sdir / "session_meta.json").write_text(
                        json.dumps(
                            {
                                "session_id": "b" * 32,
                                "synthetic_builtin_verified": True,
                                "canonical_sample_id": "t2dm_cv_carolina",
                                "cohort_relpath": f"raw/{fname}",
                            }
                        ),
                        encoding="utf-8",
                    )
                elif kind == "unverified_user_run":
                    rdir = root / ("c" * 32)
                    rdir.mkdir()
                    (rdir / "status.json").write_text(
                        json.dumps({"run_id": "c" * 32, "project_mode": "user_cohort", "state": "completed"}),
                        encoding="utf-8",
                    )
                elif kind == "stray_file":
                    (root / "unexpected.txt").write_text("contaminant", encoding="utf-8")
                elif kind == "inner_symlink":
                    os.symlink("/tmp", root / "sessions" / "bad_link")

                before_entries = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
                if os.path.lexists(root / "sessions" / "bad_link"):
                    before_entries.append("sessions/bad_link")

                with mock.patch.dict(
                    os.environ,
                    {
                        "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
                        "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                        "EMULATRX_ALLOWED_HOSTS": "testserver",
                    },
                    clear=False,
                ):
                    with self.assertRaisesRegex(RuntimeError, "SYNTHETIC_VOLUME_CONTAMINATION"):
                        TTERunner(root)

                after_entries = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
                if os.path.lexists(root / "sessions" / "bad_link"):
                    after_entries.append("sessions/bad_link")
                self.assertEqual(before_entries, after_entries)


class StartupZeroPurgeTests(unittest.TestCase):
    def test_startup_zero_purge_deletes_nothing_and_preserves_item_185_constants(self):
        self.assertEqual(RETENTION_SECONDS, 7 * 24 * 60 * 60)
        self.assertEqual(MAX_RUNS_PER_USER, 100)
        self.assertEqual(MAX_SESSIONS_PER_USER, 60)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            (root / "sessions").mkdir(parents=True)
            (root / "users" / "tte1" / "runs").mkdir(parents=True)
            (root / "users" / "tte1" / "sessions").mkdir(parents=True)

            old_mtime = time.time() - 72 * 3600  # 72h old (> 24h RETENTION_SECONDS)

            # 105 runs in default (> 100 cap), aged 72h
            for idx in range(105):
                rid = f"{idx:032x}"
                rdir = root / rid
                rdir.mkdir()
                state = "running" if idx == 0 else ("queued" if idx == 1 else "completed")
                (rdir / "status.json").write_text(json.dumps({"run_id": rid, "state": state}), encoding="utf-8")
                os.utime(rdir, (old_mtime, old_mtime))

            # 300s status-less run dir (> 60s allocation window)
            statusless_rid = "f" * 32
            statusless_dir = root / statusless_rid
            statusless_dir.mkdir()
            os.utime(statusless_dir, (time.time() - 300, time.time() - 300))

            # 65 sessions in default (> 60 cap), aged 72h
            for idx in range(65):
                sid = f"{idx + 1000:032x}"
                sdir = root / "sessions" / sid
                sdir.mkdir()
                (sdir / "session_meta.json").write_text(json.dumps({"session_id": sid}), encoding="utf-8")
                os.utime(sdir, (old_mtime, old_mtime))

            # Aged run + session in users/tte1
            u_rid = "d" * 32
            u_rdir = root / "users" / "tte1" / "runs" / u_rid
            u_rdir.mkdir()
            (u_rdir / "status.json").write_text(json.dumps({"run_id": u_rid, "state": "running"}), encoding="utf-8")
            os.utime(u_rdir, (old_mtime, old_mtime))

            u_sid = "e" * 32
            u_sdir = root / "users" / "tte1" / "sessions" / u_sid
            u_sdir.mkdir()
            os.utime(u_sdir, (old_mtime, old_mtime))

            # Symlinks in runs and sessions
            sym_target = Path(tmp) / "outside_target"
            sym_target.write_text("keep", encoding="utf-8")
            os.symlink(sym_target, root / "symlink_in_runs")
            os.symlink(sym_target, root / "sessions" / "symlink_in_sessions")

            with mock.patch.dict(os.environ, {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0"}, clear=False):
                with mock.patch("shutil.rmtree", wraps=shutil.rmtree) as spy_rmtree, mock.patch.object(
                    Path, "unlink", autospec=True, side_effect=Path.unlink
                ) as spy_unlink:
                    runner1 = TTERunner(root)
                    runner2 = TTERunner(root)
                    runner2.cleanup(startup=True)
                    self.assertEqual(spy_rmtree.call_count, 0)
                    # Note: _atomic_write_bytes replaces tmp files via os.replace so tmp.exists() is False -> 0 unlinks!
                    self.assertEqual(spy_unlink.call_count, 0)

            self.assertEqual(len([p for p in root.iterdir() if p.is_dir() and len(p.name) == 32]), 106)
            self.assertEqual(len([p for p in (root / "sessions").iterdir() if p.is_dir() and len(p.name) == 32]), 65)
            self.assertTrue(statusless_dir.is_dir())
            self.assertTrue(u_rdir.is_dir())
            self.assertTrue(u_sdir.is_dir())
            self.assertTrue(os.path.islink(root / "symlink_in_runs"))
            self.assertTrue(os.path.islink(root / "sessions" / "symlink_in_sessions"))

            st0 = json.loads((root / f"{0:032x}" / "status.json").read_text(encoding="utf-8"))
            st1 = json.loads((root / f"{1:032x}" / "status.json").read_text(encoding="utf-8"))
            st2 = json.loads((root / f"{2:032x}" / "status.json").read_text(encoding="utf-8"))
            st_u = json.loads((u_rdir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(st0["state"], "interrupted")
            self.assertEqual(st1["state"], "interrupted")
            self.assertEqual(st2["state"], "completed")
            self.assertEqual(st_u["state"], "interrupted")
            self.assertIsNotNone(runner1)


class SampleCohortSynDeterminismTests(unittest.TestCase):
    def test_all_four_samples_and_aliases_emit_syn_ids_only_when_locked(self):
        expected_prefixes = {
            "cardiorenal_sglt2i": ("Hosp-2023-", "SYN-HOSP-2023-"),
            "oncology_io_nsclc": ("ONC-88", "SYN-ONC-88"),
            "t2dm_cv_carolina": ("Hosp-2024-", "SYN-HOSP-2024-"),
            "t2dm_cv_carolina_hidden_u": ("SYN-CAROLINA-U-", "SYN-CAROLINA-U-"),
            "nsclc_egfr_flaura": ("ONC-89", "SYN-ONC-89"),
        }
        all_ids = [*SAMPLE_COHORT_SPECS.keys(), *SAMPLE_ID_ALIASES.keys()]
        for raw_id in all_ids:
            canon = SAMPLE_ID_ALIASES.get(raw_id, raw_id)
            legacy_pfx, syn_pfx = expected_prefixes[canon]

            with mock.patch.dict(os.environ, {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0"}, clear=False):
                _fn0, raw0 = generate_sample_cohort_csv_bytes(raw_id)
            rows0 = list(csv.reader(io.StringIO(raw0.decode("utf-8"))))[1:]
            self.assertEqual(len(rows0), SAMPLE_COHORT_SPECS[canon]["row_count"])
            self.assertTrue(all(r[0].startswith(legacy_pfx) for r in rows0))

            with mock.patch.dict(os.environ, {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1"}, clear=False):
                _fn1, raw1 = generate_sample_cohort_csv_bytes(raw_id)
            rows1 = list(csv.reader(io.StringIO(raw1.decode("utf-8"))))[1:]
            self.assertEqual(len(rows1), SAMPLE_COHORT_SPECS[canon]["row_count"])
            self.assertTrue(all(r[0].startswith(syn_pfx) and r[0].startswith("SYN-") for r in rows1))


class SyntheticInstanceHardlockServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / "web_secret").write_text("w" * 40, encoding="utf-8")
        (self.base / "mcp_secret").write_text("m" * 40, encoding="utf-8")
        self.runs_dir = self.base / "synth_runs"

        env_vars = {
            "EMULATRX_RUNS_DIR": str(self.runs_dir),
            "EMULATRX_WEB_PASSWORD_FILE": str(self.base / "web_secret"),
            "EMULATRX_MCP_TOKEN_FILE": str(self.base / "mcp_secret"),
            "EMULATRX_CODE_COMMIT": "b" * 40,
            "EMULATRX_CODE_DIRTY": "false",
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_TTE_DEPENDENCY_COMMIT": "152af0610d4317cd18691da1173cd297566fee09",
            "EMULATRX_OFFLINE_RCT_CATALOG": "1",
            "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
            "EMULATRX_DISABLE_STARTUP_PURGE": "1",
            "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "1",
            "EMULATRX_MCP_USER_TOKENS_FILE": "",
            "EMULATRX_MCP_ALLOWED_INGEST_DIR": "",
            "EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER": "0",
        }
        patch = mock.patch.dict(os.environ, env_vars, clear=False)
        patch.start()
        self.addCleanup(patch.stop)

        from emulatrx_preview import app

        self.service = importlib.reload(app)
        self.addCleanup(self._restore_default_app_module)
        self.web_auth = {
            "Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()
        }
        self.mcp_auth = {
            "Authorization": "Bearer " + "m" * 40,
            "Accept": "application/json, text/event-stream",
        }
        self.client = TestClient(self.service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def _restore_default_app_module(self):
        with tempfile.TemporaryDirectory() as restore_tmp:
            rbase = Path(restore_tmp)
            (rbase / "w").write_text("w" * 40, encoding="utf-8")
            (rbase / "m").write_text("m" * 40, encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {
                    "EMULATRX_RUNS_DIR": str(rbase / "runs"),
                    "EMULATRX_WEB_PASSWORD_FILE": str(rbase / "w"),
                    "EMULATRX_MCP_TOKEN_FILE": str(rbase / "m"),
                    "EMULATRX_ALLOWED_HOSTS": "testserver",
                    "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0",
                    "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                },
                clear=False,
            ):
                from emulatrx_preview import app

                importlib.reload(app)

    def mcp_rpc(self, method: str, params: dict | None = None, rpc_id: int = 1):
        payload: dict = {"jsonrpc": "2.0", "id": rpc_id, "method": method}
        if params is not None:
            payload["params"] = params
        return self.client.post("/mcp", json=payload, headers=self.mcp_auth)

    def wait_run(self, run_id: str) -> dict:
        for _ in range(250):
            res = self.service.runner.get(run_id)
            if res["state"] not in ("queued", "running"):
                return res
            time.sleep(0.1)
        self.fail(f"Run {run_id} did not finish within 25s")

    def test_healthz_bootstrap_home_ui_and_host_spoof_rejection(self):
        hz = self.client.get("/healthz")
        self.assertEqual(hz.status_code, 200)
        self.assertEqual(
            hz.json(),
            {
                "status": "ok",
                "service": "emulatrx-dualmode-tte-workbench",
                "synthetic_instance_only": True,
                "startup_purge_disabled": True,
            },
        )

        boot = self.client.get("/api/workbench/bootstrap", headers=self.web_auth)
        self.assertEqual(boot.status_code, 200)
        self.assertTrue(boot.json()["synthetic_instance_only"])
        self.assertTrue(boot.json()["startup_purge_disabled"])

        home = self.client.get("/", headers=self.web_auth)
        self.assertEqual(home.status_code, 200)
        self.assertIn('data-synthetic-instance-only="true"', home.text)
        self.assertIn('id="cohort-file-input"', home.text)
        self.assertIn("disabled", home.text)

        for bad_host in ("tte.medinc.cn", "127.0.0.1:8602", "127.0.0.1:8600", "spoofed.example.org"):
            resp = self.client.get("/", headers={**self.web_auth, "Host": bad_host})
            self.assertEqual(resp.status_code, 403, bad_host)
            self.assertEqual(resp.json()["code"], "INVALID_HOST_HEADER")

    def test_external_uploads_tickets_notes_and_mcp_ingest_fail_closed_with_zero_disk_writes(self):
        ext_csv = _make_external_csv_bytes()
        ext_xlsx = _make_external_xlsx_bytes()

        # 1. Multipart CSV & .xlsx upload -> 403 SYNTHETIC_INSTANCE_ONLY
        r_csv = self.client.post(
            "/api/sessions/upload",
            files={"file": ("patient_cohort.csv", ext_csv, "text/csv")},
            headers=self.web_auth,
        )
        self.assertEqual(r_csv.status_code, 403)
        self.assertEqual(r_csv.json()["code"], "SYNTHETIC_INSTANCE_ONLY")

        r_xlsx = self.client.post(
            "/api/sessions/upload",
            files={
                "file": (
                    "patient_cohort.xlsx",
                    ext_xlsx,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
            headers=self.web_auth,
        )
        self.assertEqual(r_xlsx.status_code, 403)
        self.assertEqual(r_xlsx.json()["code"], "SYNTHETIC_INSTANCE_ONLY")

        # 2. Raw text/csv, JSON with user_note, JSON with extra keys -> 403
        r_raw = self.client.post(
            "/api/sessions/upload",
            content=ext_csv,
            headers={**self.web_auth, "Content-Type": "text/csv"},
        )
        self.assertEqual(r_raw.status_code, 403)
        self.assertEqual(r_raw.json()["code"], "SYNTHETIC_INSTANCE_ONLY")

        r_note = self.client.post(
            "/api/sessions/upload",
            json={"sample_id": "t2dm_cv_carolina", "user_note": "华山医院心内患者备注"},
            headers=self.web_auth,
        )
        self.assertEqual(r_note.status_code, 403)
        self.assertEqual(r_note.json()["code"], "SYNTHETIC_INSTANCE_ONLY")

        r_extra = self.client.post(
            "/api/sessions/upload",
            json={"sample_id": "t2dm_cv_carolina", "csv_text": ext_csv.decode("utf-8")},
            headers=self.web_auth,
        )
        self.assertEqual(r_extra.status_code, 403)
        self.assertEqual(r_extra.json()["code"], "SYNTHETIC_INSTANCE_ONLY")

        # 3. Upload ticket endpoint -> unauth 401, auth 403; runner methods -> ContractError
        ticket_url = "/api/sessions/upload-ticket/abcdefghijklmnopqrstuvwx"
        r_tk_unauth = self.client.post(ticket_url, content=ext_csv, headers={"Content-Type": "text/csv"})
        self.assertEqual(r_tk_unauth.status_code, 401)

        r_tk_auth = self.client.post(
            ticket_url,
            content=ext_csv,
            headers={**self.web_auth, "Content-Type": "text/csv"},
        )
        self.assertEqual(r_tk_auth.status_code, 403)
        self.assertEqual(r_tk_auth.json()["code"], "SYNTHETIC_INSTANCE_ONLY")

        with self.assertRaises(ContractError) as ctx_issue:
            self.service.runner.issue_upload_ticket("ext.csv")
        self.assertEqual(ctx_issue.exception.code, "SYNTHETIC_INSTANCE_ONLY")

        with self.assertRaises(ContractError) as ctx_consume:
            self.service.runner.consume_upload_ticket("abcdefghijklmnopqrstuvwx", ext_csv, "ext.csv")
        self.assertEqual(ctx_consume.exception.code, "SYNTHETIC_INSTANCE_ONLY")

        # 4. Session note endpoint -> 403
        r_upd_note = self.client.post(
            f"/api/sessions/{'a' * 32}/note",
            json={"user_note": "free text"},
            headers=self.web_auth,
        )
        self.assertEqual(r_upd_note.status_code, 403)
        self.assertEqual(r_upd_note.json()["code"], "SYNTHETIC_INSTANCE_ONLY")

        # 5. MCP ingest_cohort_session & profile_cohort_session via HTTP /mcp & direct registration
        ext_file = self.base / "external_local.csv"
        ext_file.write_bytes(ext_csv)
        mcp_forbidden_calls = [
            ("ingest_cohort_session", {"issue_upload_ticket": True}),
            ("ingest_cohort_session", {"file_path": str(ext_file)}),
            ("ingest_cohort_session", {"csv_text": ext_csv.decode("utf-8")}),
            ("ingest_cohort_session", {"csv_base64": base64.b64encode(ext_csv).decode("ascii")}),
            ("ingest_cohort_session", {"sample_id": "t2dm_cv_carolina", "user_note": "patient note"}),
            ("profile_cohort_session", {"file_path": str(ext_file)}),
            ("profile_cohort_session", {"csv_text": ext_csv.decode("utf-8")}),
            ("profile_cohort_session", {"csv_base64": base64.b64encode(ext_csv).decode("ascii")}),
            ("profile_cohort_session", {"sample_id": "t2dm_cv_carolina", "user_note": "patient note"}),
        ]
        for tool_name, arguments in mcp_forbidden_calls:
            with self.subTest(tool=tool_name, args=list(arguments.keys())):
                mcp_resp = self.mcp_rpc("tools/call", {"name": tool_name, "arguments": arguments})
                self.assertEqual(mcp_resp.status_code, 200)
                body = mcp_resp.json()
                self.assertTrue(body["result"].get("isError"), body)
                self.assertIn("SYNTHETIC_INSTANCE_ONLY", json.dumps(body, ensure_ascii=False))

        guide_resp = self.mcp_rpc("resources/read", {"uri": "emulatrx://guide/error-and-gate-codes"})
        self.assertEqual(guide_resp.status_code, 200)
        self.assertIn("SYNTHETIC_INSTANCE_ONLY", json.dumps(guide_resp.json()))

        # Also verify direct stdio-mode tool registration raises ContractError("SYNTHETIC_INSTANCE_ONLY")
        from mcp.server.fastmcp import FastMCP
        from emulatrx_preview.mcp_tools import register_tools

        stdio_mcp = FastMCP("StdioHardlockTest", stateless_http=True, json_response=True)
        register_tools(stdio_mcp, self.service.runner, transport="stdio", allow_ingest_dirs=[])
        for direct_tool in ("ingest_cohort_session", "profile_cohort_session"):
            fn = stdio_mcp._tool_manager._tools[direct_tool].fn  # noqa: SLF001
            with self.assertRaises(ContractError) as direct_ctx:
                fn(csv_text=ext_csv.decode("utf-8"))
            self.assertEqual(direct_ctx.exception.code, "SYNTHETIC_INSTANCE_ONLY")

        # Assert ZERO session directories, ZERO run directories, ZERO upload_tickets created!
        self.assertEqual(list((self.runs_dir / "sessions").iterdir()), [])
        self.assertFalse((self.runs_dir / "upload_tickets").exists())
        self.assertEqual([p.name for p in self.runs_dir.iterdir()], ["sessions"])

    def test_tampered_or_non_syn_session_blocks_all_web_and_mcp_entrypoints(self):
        # First create a valid session, then clone/tamper into 3 adversarial variants on disk
        valid_resp = self.client.post(
            "/api/sessions/upload",
            json={"sample_id": "cardiorenal_sglt2i"},
            headers=self.web_auth,
        )
        self.assertEqual(valid_resp.status_code, 200, valid_resp.text)
        valid_sid = valid_resp.json()["session_id"]
        valid_sdir = self.runs_dir / "sessions" / valid_sid

        variants = {
            "1" * 32: "non_syn_csv",
            "2" * 32: "tampered_byte",
            "3" * 32: "missing_verified_flag",
        }
        for bad_sid, mode in variants.items():
            dest = self.runs_dir / "sessions" / bad_sid
            shutil.copytree(valid_sdir, dest)
            meta = json.loads((dest / "session_meta.json").read_text(encoding="utf-8"))
            meta["session_id"] = bad_sid
            fname = meta["filename"]
            if mode == "non_syn_csv":
                _fn, legacy_bytes = generate_sample_cohort_csv_bytes("cardiorenal_sglt2i", force_syn_ids=False)
                (dest / "raw" / fname).write_bytes(legacy_bytes)
            elif mode == "tampered_byte":
                orig = (dest / "raw" / fname).read_bytes()
                (dest / "raw" / fname).write_bytes(orig + b" ")
            elif mode == "missing_verified_flag":
                meta.pop("synthetic_builtin_verified", None)
            (dest / "session_meta.json").write_text(json.dumps(meta), encoding="utf-8")

        for bad_sid, mode in variants.items():
            with self.subTest(mode=mode):
                self.assertEqual(self.client.get(f"/api/cohorts/{bad_sid}", headers=self.web_auth).status_code, 403)
                self.assertEqual(
                    self.client.post(
                        "/api/rcts/search",
                        json={"session_id": bad_sid, "project_mode": "user_cohort", "query": "Dapagliflozin"},
                        headers=self.web_auth,
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.post(
                        "/api/rcts/draft",
                        json={"session_id": bad_sid, "project_mode": "user_cohort"},
                        headers=self.web_auth,
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.post(
                        "/api/v1/tte/diagnose-preflight",
                        json={"session_id": bad_sid, "project_mode": "user_cohort"},
                        headers=self.web_auth,
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.post(
                        "/api/v1/tte/run",
                        json={"session_id": bad_sid, "project_mode": "user_cohort"},
                        headers=self.web_auth,
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.post(
                        "/api/v1/projects/user-cohort/runs",
                        json={"session_id": bad_sid},
                        headers=self.web_auth,
                    ).status_code,
                    403,
                )

                for mcp_tool, mcp_args in (
                    ("diagnose_tte_feasibility", {"session_id": bad_sid, "project_mode": "user_cohort"}),
                    ("run_static_or_landmark_tte", {"project_mode": "user_cohort", "session_id": bad_sid}),
                    ("start_user_cohort_tte", {"session_id": bad_sid}),
                ):
                    m_resp = self.mcp_rpc("tools/call", {"name": mcp_tool, "arguments": mcp_args})
                    self.assertTrue(m_resp.json()["result"].get("isError"), (mode, mcp_tool, m_resp.text))
                    self.assertIn("SYNTHETIC_INSTANCE_ONLY", m_resp.text)

    def test_cli_ingest_and_run_user_cohort_reject_external_csv_with_exit_code_2(self):
        ext_csv_path = self.base / "external_cli.csv"
        ext_csv_path.write_bytes(_make_external_csv_bytes())
        mapping_path = self.base / "mapping.json"
        mapping_path.write_text(
            json.dumps(
                {
                    "id_column": "patient_id",
                    "treatment_column": "initiated_drug",
                    "comparator_value": "ControlDrug",
                    "active_value": "ActiveDrug",
                    "time_column": "followup_days",
                    "time_unit": "days",
                    "outcome_column": "outcome_event",
                    "primary_event_values": ["1"],
                    "competing_event_values": ["2"],
                    "censor_values": ["0"],
                    "covariate_columns": ["age", "sex"],
                }
            ),
            encoding="utf-8",
        )
        env = {**os.environ, "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_DISABLE_STARTUP_PURGE": "1"}
        for subcmd in ("ingest-cohort", "run-user-cohort"):
            out_dir = self.base / f"cli_out_{subcmd}"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "emulatrx_tte",
                    subcmd,
                    "--cohort",
                    str(ext_csv_path),
                    "--mapping",
                    str(mapping_path),
                    "--out",
                    str(out_dir),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, (subcmd, proc.stdout, proc.stderr))
            self.assertIn("SYNTHETIC_INSTANCE_ONLY", proc.stderr)
            self.assertFalse(out_dir.exists())

        # Dual-ID-column CSV (first column SYN-*, second column REAL-001) -> rejected fail-closed on CLI ingest, run-user-cohort, and diagnose!
        dual_id_csv = self.base / "dual_id_cli.csv"
        dual_id_csv.write_text(
            "synthetic_case_id,subject_id,age,sex,initiated_drug,followup_days,outcome_event\n"
            "SYN-000001,REAL-001,60,1,ActiveDrug,180,1\n"
            "SYN-000002,SYN-000002,65,0,ControlDrug,210,0\n",
            encoding="utf-8",
        )
        dual_mapping = self.base / "dual_mapping.json"
        dual_mapping.write_text(
            json.dumps(
                {
                    "id_column": "synthetic_case_id",
                    "treatment_column": "initiated_drug",
                    "comparator_value": "ControlDrug",
                    "active_value": "ActiveDrug",
                    "time_column": "followup_days",
                    "time_unit": "days",
                    "outcome_column": "outcome_event",
                    "primary_event_values": ["1"],
                    "competing_event_values": ["2"],
                    "censor_values": ["0"],
                    "covariate_columns": ["age", "sex"],
                }
            ),
            encoding="utf-8",
        )
        for subcmd in ("ingest-cohort", "run-user-cohort"):
            out_dir = self.base / f"cli_dual_out_{subcmd}"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "emulatrx_tte",
                    subcmd,
                    "--cohort",
                    str(dual_id_csv),
                    "--mapping",
                    str(dual_mapping),
                    "--out",
                    str(out_dir),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, (subcmd, proc.stdout, proc.stderr))
            self.assertIn("SYNTHETIC_INSTANCE_ONLY", proc.stderr)
            self.assertFalse(out_dir.exists())

        proto_path = ROOT / "examples" / "tte_protocol_v1.json"
        if proto_path.is_file():
            diag_out = self.base / "cli_dual_diag_out"
            proc_diag = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "emulatrx_tte",
                    "diagnose",
                    "--protocol",
                    str(proto_path),
                    "--cohort",
                    str(dual_id_csv),
                    "--out",
                    str(diag_out),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_diag.returncode, 2, (proc_diag.stdout, proc_diag.stderr))
            self.assertIn("SYNTHETIC_INSTANCE_ONLY", proc_diag.stderr)
            self.assertFalse(diag_out.exists())

    def test_end_to_end_carolina_syn_sample_simulated_legacy_and_wizard_ccw_succeed(self):
        # 1. Built-in CAROLINA (SYN-*) Web + MCP + restart volume check + benchmark + delete -> 404
        up = self.client.post(
            "/api/sessions/upload",
            json={"sample_id": "t2dm_cv_carolina"},
            headers=self.web_auth,
        )
        self.assertEqual(up.status_code, 200, up.text)
        sid = up.json()["session_id"]

        dl = self.client.get("/api/samples/t2dm_cv_carolina/download", headers=self.web_auth)
        self.assertEqual(dl.status_code, 200)
        self.assertIn("SYN-HOSP-2024-0001", dl.text)

        sr = self.client.post(
            "/api/rcts/search",
            json={"session_id": sid, "project_mode": "user_cohort", "query": "Linagliptin Glimepiride"},
            headers=self.web_auth,
        )
        self.assertEqual(sr.status_code, 200, sr.text)
        carolina_rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")

        pf = self.client.post(
            "/api/v1/tte/diagnose-preflight",
            json={"session_id": sid, "project_mode": "user_cohort", "target_rct": carolina_rct},
            headers=self.web_auth,
        )
        self.assertEqual(pf.status_code, 200, pf.text)
        self.assertTrue(pf.json()["gate_passed"])

        run_resp = self.client.post(
            "/api/v1/projects/user-cohort/runs",
            json={
                "session_id": sid,
                "target_rct": carolina_rct,
                "mapping": {**up.json()["default_mapping"], "bootstrap_iterations": 20},
            },
            headers=self.web_auth,
        )
        self.assertEqual(run_resp.status_code, 202, run_resp.text)
        user_run_id = run_resp.json()["run_id"]
        finished_user = self.wait_run(user_run_id)
        self.assertEqual(finished_user["state"], "completed")

        # MCP ingest via sample_id & benchmark
        mcp_ing = self.mcp_rpc("tools/call", {"name": "ingest_cohort_session", "arguments": {"sample_id": "nsclc_egfr_flaura"}})
        self.assertFalse(mcp_ing.json()["result"].get("isError"), mcp_ing.text)
        flaura_sid = json.loads(mcp_ing.json()["result"]["content"][0]["text"])["session_id"]

        bm = self.client.post(
            "/api/v1/tte/benchmark",
            json={"run_id": user_run_id, "nct_id": "NCT01243424"},
            headers=self.web_auth,
        )
        self.assertEqual(bm.status_code, 200, bm.text)
        manifest_resp = self.client.get(f"/api/runs/{user_run_id}/manifest", headers=self.web_auth)
        self.assertEqual(manifest_resp.status_code, 200, manifest_resp.text)
        manifest = manifest_resp.json()
        self.assertIn("benchmark_result.json", [entry["name"] for entry in manifest["artifacts"]])
        self.assertFalse(any("standardized_cohort.csv" in entry["name"] or "weighted_cohort.csv" in entry["name"] for entry in manifest["artifacts"]))
        note_ack = self.client.post(
            f"/api/runs/{user_run_id}/handback-ack",
            json={"manifest_sha256": manifest["manifest_sha256"], "client_saved_confirmed": True, "client_note": "unreviewed free text"},
            headers=self.web_auth,
        )
        self.assertEqual(note_ack.status_code, 403, note_ack.text)
        self.assertEqual(note_ack.json()["code"], "SYNTHETIC_INSTANCE_ONLY")
        self.assertFalse((self.runs_dir / user_run_id / "handback_ack.json").exists())
        ack = self.client.post(
            f"/api/runs/{user_run_id}/handback-ack",
            json={"manifest_sha256": manifest["manifest_sha256"], "client_saved_confirmed": True},
            headers=self.web_auth,
        )
        self.assertEqual(ack.status_code, 200, ack.text)
        self.assertEqual(self.service.runner.get_handback_status(user_run_id)["handback_state"], "acked")

        # 2. Simulated cohort emits SYN-* rows under EMULATRX_SYNTHETIC_INSTANCE_ONLY=1
        sim_resp = self.client.post(
            "/api/v1/projects/simulated/runs",
            json={
                "idea_text": "达格列净对比西格列汀治疗2型糖尿病合并心衰",
                "sim_config": {"cases": 300, "bootstrap_iterations": 20, "seed": 42},
            },
            headers=self.web_auth,
        )
        self.assertEqual(sim_resp.status_code, 202, sim_resp.text)
        sim_run_id = sim_resp.json()["run_id"]
        finished_sim = self.wait_run(sim_run_id)
        self.assertEqual(finished_sim["state"], "completed")
        sim_cohort_csv = (self.runs_dir / sim_run_id / "bundle" / "cohort.csv").read_text(encoding="utf-8")
        self.assertIn("SYN-000001", sim_cohort_csv)
        self.assertNotIn("SIM-000001", sim_cohort_csv)

        # 3. Legacy /runs synthetic benchmark succeeds
        form_vals = default_fields(DEFAULT_PROTOCOL)
        form_vals["cases"] = "300"
        form_vals["bootstrap_iterations"] = "20"
        leg_resp = self.client.post("/runs", data=form_vals, headers=self.web_auth, follow_redirects=False)
        self.assertEqual(leg_resp.status_code, 303)
        leg_run_id = leg_resp.headers["location"].rsplit("/", 1)[-1]
        self.assertEqual(self.wait_run(leg_run_id)["state"], "completed")

        # 4. Wizard E1 + E2 single-subject SYN-* CCW succeeds
        ccw_resp = self.client.post(
            "/api/v1/tte/ccw/run-synthetic",
            json={
                "source_mode": "synthetic_only",
                "scenario": "null_effect",
                "cases": 300,
                "bootstrap_iterations": 10,
                "seed": 20261130,
            },
            headers=self.web_auth,
        )
        self.assertEqual(ccw_resp.status_code, 200, ccw_resp.text)
        ccw_run_id = ccw_resp.json()["run_id"]
        subj_idx = self.client.get(f"/api/v1/tte/ccw/{ccw_run_id}/subjects", headers=self.web_auth)
        self.assertEqual(subj_idx.status_code, 200, subj_idx.text)
        first_syn_id = subj_idx.json()["archetypes"][0]["subject_id"]
        self.assertTrue(first_syn_id.startswith("SYN-"))
        subj_det = self.client.get(
            f"/api/v1/tte/ccw/{ccw_run_id}/subjects/{first_syn_id}",
            headers=self.web_auth,
        )
        self.assertEqual(subj_det.status_code, 200, subj_det.text)

        # Verify protocol document rendering + artifact downloads across ALL 4 synthetic tracks!
        for track_run_id, sample_art in (
            (user_run_id, "preview_manifest.json"),
            (sim_run_id, "bundle/cohort.csv"),
            (leg_run_id, "cohort/cohort.csv"),
            (ccw_run_id, "ccw_estimates.json"),
        ):
            with self.subTest(track_run_id=track_run_id):
                pdoc = self.mcp_rpc(
                    "tools/call",
                    {"name": "render_tte_protocol_document", "arguments": {"run_id": track_run_id}},
                )
                self.assertFalse(pdoc.json()["result"].get("isError"), pdoc.text)
                art_http = self.client.get(
                    f"/runs/{track_run_id}/artifacts/{sample_art}",
                    headers=self.web_auth,
                )
                self.assertEqual(art_http.status_code, 200, art_http.text)
                art_mcp = self.mcp_rpc(
                    "tools/call",
                    {"name": "export_tte_artifact", "arguments": {"run_id": track_run_id, "artifact_name": sample_art}},
                )
                self.assertFalse(art_mcp.json()["result"].get("isError"), art_mcp.text)
                read_mcp = self.mcp_rpc(
                    "tools/call",
                    {"name": "read_tte_artifact", "arguments": {"run_id": track_run_id, "name": sample_art}},
                )
                self.assertFalse(read_mcp.json()["result"].get("isError"), read_mcp.text)

        # Verify container restart (re-instantiating TTERunner on populated synthetic volume) succeeds across all 4 tracks!
        restarted_runner = TTERunner(self.runs_dir)
        for track_run_id in (user_run_id, sim_run_id, leg_run_id, ccw_run_id):
            self.assertEqual(restarted_runner.get(track_run_id)["state"], "completed")

        # Scope-A sidecars remain usable across restart, and tampering still fails closed.
        for sidecar, field, tampered in (
            ("benchmark_result.json", "ipd_used", True),
            ("handback_ack.json", "client_note", "unreviewed free text"),
        ):
            sidecar_path = self.runs_dir / user_run_id / sidecar
            original = sidecar_path.read_bytes()
            changed = json.loads(original)
            changed[field] = tampered
            sidecar_path.write_text(json.dumps(changed), encoding="utf-8")
            try:
                with self.assertRaisesRegex(ContractError, "SYNTHETIC_INSTANCE_ONLY"):
                    restarted_runner.get(user_run_id)
            finally:
                sidecar_path.write_bytes(original)
        self.assertEqual(restarted_runner.get_handback_status(user_run_id)["handback_state"], "acked")

        # Delete CAROLINA & FLAURA sessions -> 404
        for target_sid in (sid, flaura_sid):
            del_r = self.client.delete(f"/api/cohorts/{target_sid}", headers=self.web_auth)
            self.assertEqual(del_r.status_code, 200)
            self.assertEqual(self.client.get(f"/api/cohorts/{target_sid}", headers=self.web_auth).status_code, 404)

    def test_forged_real_id_run_tampered_cohort_extra_file_and_intermediate_symlink_fail_closed(self):
        import hashlib

        # Start from legitimate completed synthetic_tte AND built-in SYN-* user_cohort runs
        form_vals = default_fields(DEFAULT_PROTOCOL)
        form_vals["cases"] = "300"
        form_vals["bootstrap_iterations"] = "20"
        leg_resp = self.client.post("/runs", data=form_vals, headers=self.web_auth, follow_redirects=False)
        self.assertEqual(leg_resp.status_code, 303, leg_resp.text)
        base_syn_rid = leg_resp.headers["location"].rsplit("/", 1)[-1]
        self.assertEqual(self.wait_run(base_syn_rid)["state"], "completed")

        up = self.client.post("/api/sessions/upload", json={"sample_id": "t2dm_cv_carolina"}, headers=self.web_auth)
        self.assertEqual(up.status_code, 200)
        sid = up.json()["session_id"]
        sr = self.client.post(
            "/api/rcts/search",
            json={"session_id": sid, "project_mode": "user_cohort", "query": "Linagliptin Glimepiride"},
            headers=self.web_auth,
        )
        carolina_rct = next(c for c in sr.json()["candidates"] if c["nct_id"] == "NCT01243424")
        ur = self.client.post(
            "/api/v1/projects/user-cohort/runs",
            json={
                "session_id": sid,
                "target_rct": carolina_rct,
                "mapping": {**up.json()["default_mapping"], "bootstrap_iterations": 20},
            },
            headers=self.web_auth,
        )
        self.assertEqual(ur.status_code, 202)
        base_user_rid = ur.json()["run_id"]
        self.assertEqual(self.wait_run(base_user_rid)["state"], "completed")

        def _assert_run_rejected_everywhere(bad_rid: str, sample_artifact: str) -> None:
            for fn_call in (
                lambda: self.service.runner.get(bad_rid),
                lambda: self.service.runner.artifacts(bad_rid),
                lambda: self.service.runner.artifact_path(bad_rid, sample_artifact),
                lambda: self.service.runner.read_artifact(bad_rid, sample_artifact),
            ):
                with self.assertRaises(ContractError) as r_ctx:
                    fn_call()
                self.assertEqual(r_ctx.exception.code, "SYNTHETIC_INSTANCE_ONLY")

            for web_url in (
                f"/runs/{bad_rid}",
                f"/runs/{bad_rid}/cohort",
                f"/runs/{bad_rid}/report",
                f"/runs/{bad_rid}/artifacts/{sample_artifact}",
                f"/api/dual-runs/{bad_rid}",
            ):
                resp = self.client.get(web_url, headers=self.web_auth)
                self.assertEqual(resp.status_code, 403, (web_url, resp.text))

            for mcp_tool, mcp_args in (
                ("get_tte_run_status", {"run_id": bad_rid}),
                ("export_tte_artifact", {"run_id": bad_rid, "artifact_name": sample_artifact}),
                ("read_tte_artifact", {"run_id": bad_rid, "name": sample_artifact}),
                ("render_tte_protocol_document", {"run_id": bad_rid}),
            ):
                m_resp = self.mcp_rpc("tools/call", {"name": mcp_tool, "arguments": mcp_args})
                self.assertTrue(m_resp.json()["result"].get("isError"), (mcp_tool, m_resp.text))
                self.assertIn("SYNTHETIC_INSTANCE_ONLY", m_resp.text)

            with self.assertRaisesRegex(RuntimeError, "SYNTHETIC_VOLUME_CONTAMINATION"):
                TTERunner(self.runs_dir)

        # 1. Forged completed synthetic_only run with REAL-001 inside cohort/cohort.csv (even with recomputed manifest SHA!)
        forged_rid = "a" * 32
        forged_dir = self.runs_dir / forged_rid
        shutil.copytree(self.runs_dir / base_syn_rid, forged_dir)
        cohort_csv_p = forged_dir / "cohort" / "cohort.csv"
        forged_csv = cohort_csv_p.read_text(encoding="utf-8").replace("SYN-000001", "REAL-001", 1)
        self.assertIn("REAL-001", forged_csv)
        cohort_csv_p.write_text(forged_csv, encoding="utf-8")
        new_sha = hashlib.sha256(cohort_csv_p.read_bytes()).hexdigest()
        for mname in ("preview_manifest.json", "run_manifest.json"):
            mobj = json.loads((forged_dir / mname).read_text(encoding="utf-8"))
            mobj["output_sha256"]["cohort/cohort.csv"] = new_sha
            (forged_dir / mname).write_text(json.dumps(mobj), encoding="utf-8")
        try:
            _assert_run_rejected_everywhere(forged_rid, "cohort/cohort.csv")
        finally:
            shutil.rmtree(forged_dir)

        # 1b. Round-2 QA Blocking reproducer: multi-ID-column CSV (synthetic_case_id=SYN-000001 + second ID column=REAL-001)
        #     with valid recomputed preview_manifest.json + run_manifest.json output_sha256 -> MUST fail closed everywhere!
        from emulatrx_preview.isolation_guard import verify_synthetic_run_dir

        for variant_idx, dual_csv_payload in enumerate(
            (
                "synthetic_case_id,subject_id\nSYN-000001,REAL-001\n",
                "synthetic_case_id, Patient_ID \nSYN-000001,REAL-001\n",
                "synthetic_case_id,synthetic_case_id\nSYN-000001,REAL-001\n",
            )
        ):
            with self.subTest(dual_id_variant=variant_idx):
                dual_rid = f"{variant_idx + 4:01x}" * 32
                dual_dir = self.runs_dir / dual_rid
                shutil.copytree(self.runs_dir / base_syn_rid, dual_dir)
                dual_csv_p = dual_dir / "cohort" / "cohort.csv"
                dual_csv_p.write_text(dual_csv_payload, encoding="utf-8")
                dual_sha = hashlib.sha256(dual_csv_p.read_bytes()).hexdigest()
                for mname in ("preview_manifest.json", "run_manifest.json"):
                    mobj = json.loads((dual_dir / mname).read_text(encoding="utf-8"))
                    mobj["output_sha256"]["cohort/cohort.csv"] = dual_sha
                    (dual_dir / mname).write_text(json.dumps(mobj), encoding="utf-8")
                try:
                    with self.assertRaises(ContractError) as v_ctx:
                        verify_synthetic_run_dir(dual_dir)
                    self.assertEqual(v_ctx.exception.code, "SYNTHETIC_INSTANCE_ONLY")
                    _assert_run_rejected_everywhere(dual_rid, "cohort/cohort.csv")
                finally:
                    shutil.rmtree(dual_dir)

        # Also verify grace_period_ccw cohort.csv with synthetic_case_id=SYN-000001 + subject_id=REAL-001 & recomputed run_manifest SHA fails closed!
        ccw_base_resp = self.client.post(
            "/api/v1/tte/ccw/run-synthetic",
            json={
                "source_mode": "synthetic_only",
                "scenario": "null_effect",
                "cases": 300,
                "bootstrap_iterations": 10,
                "seed": 20261130,
            },
            headers=self.web_auth,
        )
        self.assertEqual(ccw_base_resp.status_code, 200, ccw_base_resp.text)
        base_ccw_rid = ccw_base_resp.json()["run_id"]
        dual_ccw_rid = "7" * 32
        dual_ccw_dir = self.runs_dir / dual_ccw_rid
        shutil.copytree(self.runs_dir / base_ccw_rid, dual_ccw_dir)
        ccw_csv_p = dual_ccw_dir / "cohort.csv"
        ccw_csv_p.write_text("synthetic_case_id,subject_id\nSYN-000001,REAL-001\n", encoding="utf-8")
        ccw_man_p = dual_ccw_dir / "run_manifest.json"
        ccw_man = json.loads(ccw_man_p.read_text(encoding="utf-8"))
        ccw_man["output_sha256"]["cohort.csv"] = hashlib.sha256(ccw_csv_p.read_bytes()).hexdigest()
        ccw_man_p.write_text(json.dumps(ccw_man), encoding="utf-8")
        try:
            with self.assertRaises(ContractError) as ccw_v_ctx:
                verify_synthetic_run_dir(dual_ccw_dir)
            self.assertEqual(ccw_v_ctx.exception.code, "SYNTHETIC_INSTANCE_ONLY")
            _assert_run_rejected_everywhere(dual_ccw_rid, "run_manifest.json")
        finally:
            shutil.rmtree(dual_ccw_dir)

        # 2a. 1-byte modification in completed synthetic_tte cohort/cohort.csv (keeping SYN-* IDs!) -> rejected
        tampered_syn_rid = "b" * 32
        tampered_syn_dir = self.runs_dir / tampered_syn_rid
        shutil.copytree(self.runs_dir / base_syn_rid, tampered_syn_dir)
        (tampered_syn_dir / "cohort" / "cohort.csv").write_bytes(
            (tampered_syn_dir / "cohort" / "cohort.csv").read_bytes() + b"\n"
        )
        try:
            _assert_run_rejected_everywhere(tampered_syn_rid, "cohort/cohort.csv")
        finally:
            shutil.rmtree(tampered_syn_dir)

        # 2b. 1-byte modification in completed user_cohort bundle/standardized_cohort.csv -> rejected
        tampered_usr_rid = "c" * 32
        tampered_usr_dir = self.runs_dir / tampered_usr_rid
        shutil.copytree(self.runs_dir / base_user_rid, tampered_usr_dir)
        (tampered_usr_dir / "bundle" / "standardized_cohort.csv").write_bytes(
            (tampered_usr_dir / "bundle" / "standardized_cohort.csv").read_bytes() + b"\n"
        )
        try:
            _assert_run_rejected_everywhere(tampered_usr_rid, "preview_manifest.json")
        finally:
            shutil.rmtree(tampered_usr_dir)

        # 2c. Unrecognized extra file extra.csv dropped into completed run_dir (even with SYN-* IDs!) -> rejected
        extra_rid = "d" * 32
        extra_dir = self.runs_dir / extra_rid
        shutil.copytree(self.runs_dir / base_syn_rid, extra_dir)
        (extra_dir / "extra.csv").write_text("subject_id\nSYN-999999\n", encoding="utf-8")
        try:
            _assert_run_rejected_everywhere(extra_rid, "cohort/cohort.csv")
        finally:
            shutil.rmtree(extra_dir)

        # 3. Intermediate directory symlinks (run_dir/cohort -> outside_dir & run_dir/bundle -> outside_dir)
        outside_dir = self.base / "outside_escape_dir"
        outside_dir.mkdir()
        (outside_dir / "cohort.csv").write_text("synthetic_case_id\nSYN-000001\n", encoding="utf-8")
        (outside_dir / "diagnostics_summary.json").write_text("{}", encoding="utf-8")

        sym_cohort_rid = "e" * 32
        sym_cohort_dir = self.runs_dir / sym_cohort_rid
        shutil.copytree(self.runs_dir / base_syn_rid, sym_cohort_dir)
        shutil.rmtree(sym_cohort_dir / "cohort")
        os.symlink(outside_dir, sym_cohort_dir / "cohort")
        try:
            _assert_run_rejected_everywhere(sym_cohort_rid, "cohort/cohort.csv")
        finally:
            shutil.rmtree(sym_cohort_dir)

        sym_bundle_rid = "f" * 32
        sym_bundle_dir = self.runs_dir / sym_bundle_rid
        shutil.copytree(self.runs_dir / base_user_rid, sym_bundle_dir)
        shutil.rmtree(sym_bundle_dir / "bundle")
        os.symlink(outside_dir, sym_bundle_dir / "bundle")
        try:
            _assert_run_rejected_everywhere(sym_bundle_rid, "bundle/diagnostics_summary.json")
            # Also verify intermediate symlink is blocked fail-closed with PATH_TRAVERSAL_BLOCKED even when hardlock is OFF!
            with mock.patch.dict(os.environ, {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0", "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "0"}):
                for unlocked_call in (
                    lambda: self.service.runner.artifacts(sym_bundle_rid),
                    lambda: self.service.runner.artifact_path(sym_bundle_rid, "bundle/diagnostics_summary.json"),
                    lambda: self.service.runner.read_artifact(sym_bundle_rid, "bundle/diagnostics_summary.json"),
                ):
                    with self.assertRaises(ContractError) as unlocked_ctx:
                        unlocked_call()
                    self.assertEqual(unlocked_ctx.exception.code, "PATH_TRAVERSAL_BLOCKED")
        finally:
            shutil.rmtree(sym_bundle_dir)


class PreflightSyntheticIsolatedCliTests(unittest.TestCase):
    def _free_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        return port if port not in {8600, 8601, 8602} else 18614

    def test_preflight_rejects_forbidden_ports_occupied_socket_overlap_nonempty_and_bad_hosts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy_root = base / "legacy-preview"
            (legacy_root / "data").mkdir(parents=True)
            synth_root = base / "synth-preview-8614"

            # 1. Forbidden ports 8600 / 8602
            for bad_port in (8600, 8601, 8602):
                rc = preflight_cli.main(
                    [
                        "--mode",
                        "preflight",
                        "--port",
                        str(bad_port),
                        "--synth-root",
                        str(synth_root),
                        "--legacy-root",
                        str(legacy_root),
                        "--allowed-hosts",
                        "127.0.0.1:8614",
                    ]
                )
                self.assertEqual(rc, 2)

            # 2. Occupied TCP socket port
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
                occupied.bind(("127.0.0.1", 0))
                occupied.listen(1)
                occ_port = occupied.getsockname()[1]
                rc_occ = preflight_cli.main(
                    [
                        "preflight",
                        "--port",
                        str(occ_port),
                        "--synth-root",
                        str(synth_root),
                        "--legacy-root",
                        str(legacy_root),
                        "--allowed-hosts",
                        f"127.0.0.1:{occ_port}",
                    ]
                )
                self.assertEqual(rc_occ, 2)

            port = self._free_port()

            # 3. Legacy path / symlink overlap
            sym_legacy = base / "sym-to-legacy"
            os.symlink(legacy_root, sym_legacy)
            for bad_synth in (legacy_root, legacy_root / "sub", base, sym_legacy / "child"):
                rc_ov = preflight_cli.main(
                    [
                        "--mode",
                        "preflight",
                        "--port",
                        str(port),
                        "--synth-root",
                        str(bad_synth),
                        "--legacy-root",
                        str(legacy_root),
                        "--allowed-hosts",
                        f"127.0.0.1:{port}",
                    ]
                )
                self.assertEqual(rc_ov, 2)

            # 4. Non-empty target synth-data-dir
            (synth_root / "data").mkdir(parents=True)
            (synth_root / "data" / "existing.txt").write_text("not empty", encoding="utf-8")
            rc_nonempty = preflight_cli.main(
                [
                    "--mode",
                    "preflight",
                    "--port",
                    str(port),
                    "--synth-root",
                    str(synth_root),
                    "--legacy-root",
                    str(legacy_root),
                    "--allowed-hosts",
                    f"127.0.0.1:{port}",
                ]
            )
            self.assertEqual(rc_nonempty, 2)
            (synth_root / "data" / "existing.txt").unlink()

            # 5. Forbidden tte.medinc.cn / :8602 host
            for bad_hosts in ("tte.medinc.cn", "127.0.0.1:8602", ""):
                rc_host = preflight_cli.main(
                    [
                        "--mode",
                        "preflight",
                        "--port",
                        str(port),
                        "--synth-root",
                        str(synth_root),
                        "--legacy-root",
                        str(legacy_root),
                        "--allowed-hosts",
                        bad_hosts,
                    ]
                )
                self.assertEqual(rc_host, 2)

    def test_preflight_postcheck_zero_drift_and_simulated_mtime_drift_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy_root = base / "legacy-preview"
            (legacy_root / "data").mkdir(parents=True)
            (legacy_root / "secrets").mkdir(parents=True)
            (legacy_root / "secrets" / "web_password").write_text("SECRET_DO_NOT_READ", encoding="utf-8")
            synth_root = base / "synth-preview-8614"
            baseline_file = base / "baseline.json"
            port = self._free_port()

            rc_pre = preflight_cli.main(
                [
                    "--mode",
                    "preflight",
                    "--port",
                    str(port),
                    "--synth-root",
                    str(synth_root),
                    "--legacy-root",
                    str(legacy_root),
                    "--allowed-hosts",
                    f"127.0.0.1:{port}",
                    "--out-baseline",
                    str(baseline_file),
                ]
            )
            self.assertEqual(rc_pre, 0)
            self.assertTrue(baseline_file.is_file())
            self.assertNotIn("SECRET_DO_NOT_READ", baseline_file.read_text(encoding="utf-8"))

            # Start tiny mock healthz server for postcheck
            class _MockHealthHandler(BaseHTTPRequestHandler):
                def do_GET(self):  # noqa: N802
                    body = json.dumps(
                        {"status": "ok", "synthetic_instance_only": True, "startup_purge_disabled": True}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, format, *args):  # noqa: A002
                    return

            httpd = HTTPServer(("127.0.0.1", 0), _MockHealthHandler)
            h_port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                rc_post_ok = preflight_cli.main(
                    [
                        "--mode",
                        "postcheck",
                        "--baseline",
                        str(baseline_file),
                        "--healthz-url",
                        f"http://127.0.0.1:{h_port}/healthz",
                    ]
                )
                self.assertEqual(rc_post_ok, 0)
            finally:
                httpd.shutdown()
                httpd.server_close()

            rc_rb = preflight_cli.main(["--mode", "print-rollback", "--baseline", str(baseline_file)])
            self.assertEqual(rc_rb, 0)

            # Simulate mtime change on legacy data dir -> postcheck MUST exit 2!
            st_now = os.lstat(legacy_root / "data")
            os.utime(legacy_root / "data", ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 1_000_000_000))
            rc_post_drift = preflight_cli.main(["--mode", "postcheck", "--baseline", str(baseline_file)])
            self.assertEqual(rc_post_drift, 2)

    def test_preflight_secret_symlinks_hardlinks_forbidden_files_env_roots_and_legacy_secrets_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy_root = base / "legacy-preview"
            (legacy_root / "data").mkdir(parents=True)
            (legacy_root / "secrets").mkdir(parents=True)
            legacy_pw = legacy_root / "secrets" / "web_password"
            legacy_tok = legacy_root / "secrets" / "mcp_token"
            legacy_pw.write_text("TOP_SECRET_LEGACY_PW_NEVER_READ", encoding="utf-8")
            legacy_tok.write_text("TOP_SECRET_LEGACY_TOK_NEVER_READ", encoding="utf-8")

            extra_legacy_root = base / "extra-forbidden-legacy"
            (extra_legacy_root / "data").mkdir(parents=True)
            (extra_legacy_root / "secrets").mkdir(parents=True)

            synth_root = base / "synth-preview-8614"
            synth_secrets = synth_root / "secrets"
            synth_secrets.mkdir(parents=True)
            port = self._free_port()

            def _run_cli(argv: list[str], extra_env: dict[str, str] | None = None) -> tuple[int, str, str]:
                out_buf = io.StringIO()
                err_buf = io.StringIO()
                with mock.patch.dict(os.environ, extra_env or {}, clear=False):
                    with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
                        code = preflight_cli.main(argv)
                out_s = out_buf.getvalue()
                err_s = err_buf.getvalue()
                for secret_val in ("TOP_SECRET_LEGACY_PW_NEVER_READ", "TOP_SECRET_LEGACY_TOK_NEVER_READ"):
                    self.assertNotIn(secret_val, out_s)
                    self.assertNotIn(secret_val, err_s)
                return code, out_s, err_s

            base_args = [
                "--mode",
                "preflight",
                "--port",
                str(port),
                "--synth-root",
                str(synth_root),
                "--legacy-root",
                str(legacy_root),
                "--allowed-hosts",
                f"127.0.0.1:{port}",
            ]

            # (a1) Live symlink synth/secrets/web_password -> legacy/secrets/web_password
            os.symlink(legacy_pw, synth_secrets / "web_password")
            rc, _o, err = _run_cli(base_args)
            self.assertEqual(rc, 2)
            self.assertIn("SECRET_PATH_SYMLINK", err)
            (synth_secrets / "web_password").unlink()

            # (a2) Dangling / broken symlink synth/secrets/web_password -> nonexistent target
            os.symlink(base / "does-not-exist-secret", synth_secrets / "web_password")
            rc, _o, err = _run_cli(base_args)
            self.assertEqual(rc, 2)
            self.assertIn("SECRET_PATH_SYMLINK", err)
            (synth_secrets / "web_password").unlink()

            # (a3) Hardlink (os.link, exact same st_dev & st_ino!) synth/secrets/web_password -> legacy/secrets/web_password
            os.link(legacy_pw, synth_secrets / "web_password")
            rc, _o, err = _run_cli(base_args)
            self.assertEqual(rc, 2)
            self.assertIn("SECRET_INODE_OVERLAP", err)
            (synth_secrets / "web_password").unlink()

            # (b1) synth/secrets directory itself is a symlink to an external directory
            ext_sec = base / "external-secrets-dir"
            ext_sec.mkdir()
            shutil.rmtree(synth_secrets)
            os.symlink(ext_sec, synth_secrets)
            rc, _o, err = _run_cli(base_args)
            self.assertEqual(rc, 2)
            self.assertIn("SECRET_PATH_SYMLINK", err)
            synth_secrets.unlink()
            synth_secrets.mkdir(parents=True)

            # (b2) --synth-secrets-dir inside legacy_root
            rc, _o, err = _run_cli([*base_args, "--synth-secrets-dir", str(legacy_root / "secrets")])
            self.assertEqual(rc, 2)
            self.assertIn("SECRET_PATH_OVERLAP", err)

            # (c) Forbidden mcp_user_tokens.json or llm_api_key present in synth/secrets
            for forbidden_secret_name in ("mcp_user_tokens.json", "llm_api_key"):
                f_path = synth_secrets / forbidden_secret_name
                f_path.write_text("{}", encoding="utf-8")
                rc, _o, err = _run_cli(base_args)
                self.assertEqual(rc, 2)
                self.assertIn("FORBIDDEN_SYNTH_SECRET", err)
                f_path.unlink()

            # (d) N1: --synth-root overlapping an entry in EMULATRX_FORBIDDEN_LEGACY_ROOTS
            rc, _o, err = _run_cli(
                [
                    "--mode",
                    "preflight",
                    "--port",
                    str(port),
                    "--synth-root",
                    str(extra_legacy_root / "nested-synth"),
                    "--legacy-root",
                    str(legacy_root),
                    "--allowed-hosts",
                    f"127.0.0.1:{port}",
                ],
                extra_env={"EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(extra_legacy_root)},
            )
            self.assertEqual(rc, 2)
            self.assertIn(str(extra_legacy_root), err)

            # Valid distinct regular secret files -> preflight & postcheck pass, then detect legacy/secrets mtime_ns drift!
            (synth_secrets / "web_password").write_text("DISTINCT_SYNTH_PW", encoding="utf-8")
            (synth_secrets / "mcp_token").write_text("DISTINCT_SYNTH_TOK", encoding="utf-8")
            baseline_path = base / "baseline-b2.json"
            rc_ok, _o, err_ok = _run_cli(
                [*base_args, "--out-baseline", str(baseline_path)],
                extra_env={"EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(extra_legacy_root)},
            )
            self.assertEqual(rc_ok, 0, err_ok)
            baseline_raw = baseline_path.read_text(encoding="utf-8")
            self.assertNotIn("TOP_SECRET_LEGACY_PW_NEVER_READ", baseline_raw)
            self.assertNotIn("DISTINCT_SYNTH_PW", baseline_raw)
            baseline_obj = json.loads(baseline_raw)
            self.assertIn("legacy_secrets_dir", baseline_obj["legacy_snapshots"])

            rc_post_ok, _o, err_post_ok = _run_cli(
                ["--mode", "postcheck", "--baseline", str(baseline_path)],
                extra_env={"EMULATRX_FORBIDDEN_LEGACY_ROOTS": str(extra_legacy_root)},
            )
            self.assertEqual(rc_post_ok, 0, err_post_ok)

            # Postcheck also blocks if synth/secrets/mcp_token is swapped to a hardlink after preflight!
            (synth_secrets / "mcp_token").unlink()
            os.link(legacy_tok, synth_secrets / "mcp_token")
            rc_post_hl, _o, err_post_hl = _run_cli(["--mode", "postcheck", "--baseline", str(baseline_path)])
            self.assertEqual(rc_post_hl, 2)
            self.assertIn("SECRET_INODE_OVERLAP", err_post_hl)
            (synth_secrets / "mcp_token").unlink()
            (synth_secrets / "mcp_token").write_text("DISTINCT_SYNTH_TOK", encoding="utf-8")

            # Simulated mtime_ns drift on legacy/secrets -> postcheck exits 2 with LEGACY_VOLUME_DRIFT!
            sec_st = os.lstat(legacy_root / "secrets")
            os.utime(legacy_root / "secrets", ns=(sec_st.st_atime_ns, sec_st.st_mtime_ns + 2_000_000_000))
            rc_post_sec_drift, _o, err_post_sec_drift = _run_cli(
                ["--mode", "postcheck", "--baseline", str(baseline_path)]
            )
            self.assertEqual(rc_post_sec_drift, 2)
            self.assertIn("LEGACY_VOLUME_DRIFT on legacy_secrets_dir", err_post_sec_drift)


if __name__ == "__main__":
    unittest.main()
