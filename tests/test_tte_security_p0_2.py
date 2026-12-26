"""SYN-P02-01..09: Security, Chinese PII hard-block, offline synthetic LLM lock, CSRF cancel guard, and CI anti-orphan regressions."""

from __future__ import annotations

import asyncio
import base64
from collections import Counter
import gc
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import warnings

import pandas as pd
from starlette import formparsers as starlette_formparsers
from starlette.formparsers import MultiPartException
from starlette.testclient import TestClient

from emulatrx_tte import llm_assist
from emulatrx_tte._common import ContractError, MAX_USER_COHORT_BYTES
from emulatrx_tte.cohort_ingest import (
    assert_no_pii_columns,
    detect_missing_clinical_semantics,
    detect_pii_column_names,
    ingest_user_cohort,
    is_pii_column_name,
    profile_cohort_dataframe,
    read_tabular_cohort_bytes,
    recommend_column_mapping,
)
from emulatrx_tte.sample_cohorts import SAMPLE_COHORT_SPECS, generate_sample_cohort_csv_bytes
from scripts import tte_ci_shards


ROOT = Path(__file__).resolve().parents[1]
PREVIEW_PROTOCOL = json.loads((ROOT / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8"))


async def _run_asgi_post(
    asgi_app,
    path: str,
    *,
    headers: list[tuple[bytes, bytes]],
    chunks: list[bytes],
    scheme: str = "http",
) -> tuple[int, dict]:
    """Send a raw ASGI HTTP POST with exact headers/chunks (preserving invalid Content-Length or omitted length)."""
    queue = list(chunks)

    async def receive():
        if queue:
            body = queue.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(queue)}
        return {"type": "http.request", "body": b"", "more_body": False}

    status_code = 0
    response_body = bytearray()

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            response_body.extend(message.get("body") or b"")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": scheme,
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 443 if scheme == "https" else 80),
    }
    await asgi_app(scope, receive, send)
    payload = json.loads(response_body.decode("utf-8")) if response_body else {}
    return status_code, payload


class SecurityAndCIP02Tests(unittest.TestCase):
    def _load_service(self, tmp_root: Path, *, synthetic_only: bool = False):
        web = tmp_root / "web_pass"
        mcp = tmp_root / "mcp_token"
        web.write_text("w" * 40, encoding="utf-8")
        mcp.write_text("m" * 40, encoding="utf-8")
        env = {
            "EMULATRX_RUNS_DIR": str(tmp_root / "runs"),
            "EMULATRX_WEB_PASSWORD_FILE": str(web),
            "EMULATRX_MCP_TOKEN_FILE": str(mcp),
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1" if synthetic_only else "0",
            "EMULATRX_OFFLINE_RCT_CATALOG": "1",
        }
        return env, {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}

    def test_syn_p02_01_ticket_upload_streaming_25mb_cutoff_and_zero_leftover_files(self) -> None:
        """SYN-P02-01: Oversized >25MB ticket & standard uploads close every spooled file with 0 ResourceWarnings, return 413, and leave 0 files; valid SYN-* succeeds."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env, auth = self._load_service(root, synthetic_only=False)
            with mock.patch.dict(os.environ, env, clear=False):
                from emulatrx_preview import app

                service = importlib.reload(app)
                # Blocking #1 invariant: _UploadTooLargeError MUST subclass MultiPartException so all Starlette versions close spooled files on abort
                self.assertTrue(issubclass(service._UploadTooLargeError, MultiPartException))

                ticket = service.runner.issue_upload_ticket(filename="syn_ticket.csv")
                ticket_path = f"/api/sessions/upload-ticket/{ticket['ticket_id']}"
                sessions_root = service.runner.root / "sessions"
                before_sessions = set(sessions_root.iterdir()) if sessions_root.exists() else set()

                tracked_spools: list[tempfile.SpooledTemporaryFile] = []
                orig_spool = starlette_formparsers.SpooledTemporaryFile

                def spying_spool(*args, **kwargs):
                    sp = orig_spool(*args, **kwargs)
                    tracked_spools.append(sp)
                    return sp

                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter("always", ResourceWarning)
                    with mock.patch.object(starlette_formparsers, "SpooledTemporaryFile", side_effect=spying_spool):
                        # 1. Multipart wire stream > 25MB + 128 KiB WITHOUT Content-Length (bounded_receive aborts mid-stream) -> 413
                        boundary = b"----SynWireLimitBoundary"
                        wire_head = (
                            b"--" + boundary + b"\r\n"
                            b'Content-Disposition: form-data; name="file"; filename="syn_wire.csv"\r\n'
                            b"Content-Type: text/csv\r\n\r\n"
                        )
                        wire_chunk = b"SYN-0002,0,30,1\n" * 4096  # 64 KiB per chunk
                        n_chunks = (MAX_USER_COHORT_BYTES // len(wire_chunk)) + 6
                        mp_chunks = [wire_head] + [wire_chunk] * n_chunks + [b"\r\n--" + boundary + b"--\r\n"]
                        st_wire, body_wire = asyncio.run(
                            _run_asgi_post(
                                service.app,
                                ticket_path,
                                headers=[
                                    (b"host", b"testserver"),
                                    (b"content-type", b"multipart/form-data; boundary=" + boundary),
                                ],
                                chunks=mp_chunks,
                            )
                        )
                        self.assertEqual(st_wire, 413, body_wire)
                        self.assertEqual(body_wire.get("code"), "COHORT_FILE_TOO_LARGE")

                        # Also verify standard /api/sessions/upload oversized multipart closes spooled files cleanly
                        st_std_wire, body_std_wire = asyncio.run(
                            _run_asgi_post(
                                service.app,
                                "/api/sessions/upload",
                                headers=[
                                    (b"host", b"testserver"),
                                    (b"authorization", auth["Authorization"].encode("ascii")),
                                    (b"content-type", b"multipart/form-data; boundary=" + boundary),
                                ],
                                chunks=mp_chunks,
                            )
                        )
                        self.assertEqual(st_std_wire, 413, body_std_wire)
                        self.assertEqual(body_std_wire.get("code"), "COHORT_FILE_TOO_LARGE")

                        # 2. Raw body stream > 25MB WITHOUT Content-Length -> 413
                        raw_chunks = [wire_chunk] * ((MAX_USER_COHORT_BYTES // len(wire_chunk)) + 2)
                        st_raw, body_raw = asyncio.run(
                            _run_asgi_post(
                                service.app,
                                ticket_path,
                                headers=[(b"host", b"testserver"), (b"content-type", b"text/csv")],
                                chunks=raw_chunks,
                            )
                        )
                        self.assertEqual(st_raw, 413, body_raw)
                        self.assertEqual(body_raw.get("code"), "COHORT_FILE_TOO_LARGE")

                        with TestClient(service.app) as client:
                            # 3. Upfront oversized Content-Length -> 413
                            resp_cl = client.post(
                                ticket_path,
                                headers={
                                    "Content-Type": "multipart/form-data; boundary=----SynBoundary",
                                    "Content-Length": str(30 * 1024 * 1024),
                                },
                                content=b"------SynBoundary--\r\n",
                            )
                            self.assertEqual(resp_cl.status_code, 413, resp_cl.text)
                            self.assertEqual(resp_cl.json()["code"], "COHORT_FILE_TOO_LARGE")

                            # 4. Multipart file > 25MB (within 128 KiB wire overhead so 64 KiB chunked upload.read triggers) -> 413
                            oversized_csv = b"subject_id,arm,time_days,event\n" + (
                                b"SYN-0001,1,12,0\n" * ((MAX_USER_COHORT_BYTES // 16) + 1024)
                            )
                            self.assertGreater(len(oversized_csv), MAX_USER_COHORT_BYTES)
                            self.assertLess(len(oversized_csv), MAX_USER_COHORT_BYTES + 64 * 1024)
                            resp_mp = client.post(
                                ticket_path,
                                files={"file": ("syn_huge.csv", oversized_csv, "text/csv")},
                            )
                            self.assertEqual(resp_mp.status_code, 413, resp_mp.text)
                            self.assertEqual(resp_mp.json()["code"], "COHORT_FILE_TOO_LARGE")

                            # Zero leftover session directories on disk after all 413 rejections, and ticket remains unconsumed
                            after_sessions = set(sessions_root.iterdir()) if sessions_root.exists() else set()
                            self.assertEqual(after_sessions, before_sessions)

                            # 5. Positive control: valid SYN-* CSV consumes the ticket cleanly via multipart -> 200
                            fname, syn_csv = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)
                            ok_resp = client.post(
                                ticket_path,
                                files={"file": (fname, syn_csv, "text/csv")},
                            )
                            self.assertEqual(ok_resp.status_code, 200, ok_resp.text)
                            self.assertEqual(ok_resp.json()["session_id"], ticket["session_id"])

                    gc.collect()

                # Assert every SpooledTemporaryFile created by Starlette multipart parser was deterministically closed
                self.assertGreaterEqual(len(tracked_spools), 3)
                for idx, sp in enumerate(tracked_spools):
                    self.assertTrue(sp.closed, f"SpooledTemporaryFile #{idx} was left unclosed after upload abort")
                resource_warnings = [w for w in caught_warnings if issubclass(w.category, ResourceWarning)]
                self.assertEqual(
                    resource_warnings,
                    [],
                    f"Unexpected ResourceWarning(s): {[str(w.message) for w in resource_warnings]}",
                )

    def test_syn_p02_02_ticket_upload_malformed_and_negative_content_length_returns_400(self) -> None:
        """SYN-P02-02: Negative, non-integer, empty, or malformed Content-Length returns HTTP 400 INVALID_CONTENT_LENGTH (never 500)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env, _auth = self._load_service(root, synthetic_only=False)
            with mock.patch.dict(os.environ, env, clear=False):
                from emulatrx_preview import app

                service = importlib.reload(app)
                ticket = service.runner.issue_upload_ticket(filename="syn_cl.csv")
                ticket_path = f"/api/sessions/upload-ticket/{ticket['ticket_id']}"

                for bad_cl in (b"-1", b"-2048", b"abc", b"12.34", b"", b"+128", b"100, 200"):
                    with self.subTest(content_length=bad_cl):
                        status_code, payload = asyncio.run(
                            _run_asgi_post(
                                service.app,
                                ticket_path,
                                headers=[
                                    (b"host", b"testserver"),
                                    (b"content-type", b"text/csv"),
                                    (b"content-length", bad_cl),
                                ],
                                chunks=[b"SYN-0001,1,10,0\n"],
                            )
                        )
                        self.assertEqual(status_code, 400, f"bad_cl={bad_cl!r} payload={payload}")
                        self.assertEqual(payload.get("code"), "INVALID_CONTENT_LENGTH")
                        self.assertEqual(payload.get("error_code"), "INVALID_CONTENT_LENGTH")

                # Confirm no session directory was leaked on disk
                sessions_root = service.runner.root / "sessions"
                self.assertFalse(sessions_root.exists() and any(sessions_root.iterdir()))

    def test_syn_p02_03_chinese_pii_columns_aliases_and_unicode_obfuscation_hard_blocked(self) -> None:
        """SYN-P02-03: Chinese PII headers, medical ID aliases (病历号/病历编号/医保卡号), and whitespace/Unicode obfuscations (姓 名/全角) are blocked everywhere."""
        chinese_pii_cols = [
            "姓名",
            "姓 名",
            "姓\u3000名",
            "姓\u200b名",
            "患者 姓名",
            "病人姓名",
            "身份证",
            "身份证号",
            "手机",
            "手机号",
            "联系电话",
            "住院号",
            "病案号",
            "病历号",
            "病历编号",
            "医保号",
            "医保卡号",
            "社保卡号",
            "就诊卡号",
            "门诊号",
            "家庭住址",
            "地址",
            "ｐｈｏｎｅ",
            "patient name",
        ]
        n = 16
        base_data = {
            "subject_id": [f"SYN-PII-{i + 1:04d}" for i in range(n)],
            "initiated_drug": ["Dapagliflozin" if i % 2 == 0 else "Sitagliptin" for i in range(n)],
            "followup_days": [30 + i * 10 for i in range(n)],
            "outcome_status": [0, 1, 0, 1, 2, 0, 1, 0] * 2,
            "age_years": [52 + (i % 10) for i in range(n)],
        }
        # Deliberately use repeated values (low cardinality <= 3) so uniqueness heuristics alone would NOT catch them!
        for idx, col in enumerate(chinese_pii_cols):
            base_data[col] = [f"SYN-SECRET-VAL-{idx}-{i % 3}" for i in range(n)]

        df = pd.DataFrame(base_data)
        self.assertEqual(set(detect_pii_column_names(df.columns)), set(chinese_pii_cols))
        for col in chinese_pii_cols:
            self.assertTrue(is_pii_column_name(col), f"Failed to detect PII column {col!r}")

        profile = profile_cohort_dataframe(df, filename="syn_chinese_pii.csv")
        # 1. Zero PII cell values leak into profile.json and every PII col is forced to identifier
        profile_json = json.dumps(profile, ensure_ascii=False)
        self.assertNotIn("SYN-SECRET-VAL-", profile_json)
        self.assertEqual(profile["id_column_guess"], "subject_id")
        cols_by_name = {c["name"]: c for c in profile["columns"]}
        for col in chinese_pii_cols:
            self.assertEqual(cols_by_name[col]["inferred_role"], "identifier", col)
            self.assertEqual(cols_by_name[col]["top_categories"], [], col)

        # 2. detect_missing_clinical_semantics quarantines all PII columns
        semantics = detect_missing_clinical_semantics(df, profile)
        for col in chinese_pii_cols:
            self.assertIn(col, semantics["pii_columns_quarantined"])
        self.assertNotIn("SYN-SECRET-VAL-", json.dumps(semantics, ensure_ascii=False))

        # 3. recommend_column_mapping excludes every PII column
        mapping = recommend_column_mapping(profile)
        for col in chinese_pii_cols:
            self.assertNotIn(col, mapping["covariate_columns"])
            self.assertNotEqual(mapping["treatment_column"], col)
            self.assertNotEqual(mapping["time_column"], col)
            self.assertNotEqual(mapping["outcome_column"], col)

        # 4. sanitize_profile_for_llm strips every PII column (including whitespace/Unicode variants)
        sanitized = llm_assist.sanitize_profile_for_llm(profile)
        sanitized_names = {c["name"] for c in sanitized["columns"]}
        for col in chinese_pii_cols:
            self.assertNotIn(col, sanitized_names)

        # 5. ingest_user_cohort fails closed with PII_COLUMN_PROHIBITED and leaves zero output directory
        with tempfile.TemporaryDirectory() as td:
            for probe_col in ("病历号", "病历编号", "医保卡号", "姓 名"):
                with self.subTest(ingest_probe_col=probe_col):
                    fname, syn_raw = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)
                    syn_df, _, _ = read_tabular_cohort_bytes(syn_raw, fname)
                    syn_df[probe_col] = [f"SYN-MRN-{i:04d}" for i in range(len(syn_df))]
                    src_csv = Path(td) / f"syn_probe_{abs(hash(probe_col))}.csv"
                    out_dir = Path(td) / f"ingested_{abs(hash(probe_col))}"
                    syn_df.to_csv(src_csv, index=False)
                    syn_prof = profile_cohort_dataframe(syn_df, filename=src_csv.name)
                    syn_map = recommend_column_mapping(syn_prof)
                    with self.assertRaises(ContractError) as ctx:
                        ingest_user_cohort(src_csv, syn_map, out_dir=out_dir)
                    self.assertEqual(ctx.exception.code, "PII_COLUMN_PROHIBITED")
                    self.assertFalse(out_dir.exists())

    def test_syn_p02_03b_preview_http_uploads_reject_pii_with_422_and_zero_disk_persistence(self) -> None:
        """SYN-P02-03B (Blocking #2): Ticket upload & standard upload reject SYN-* CSVs containing PII columns with HTTP 422 BEFORE writing any bytes to disk."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env, auth = self._load_service(root, synthetic_only=False)
            with mock.patch.dict(os.environ, env, clear=False):
                from emulatrx_preview import app

                service = importlib.reload(app)
                fname, syn_raw = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)
                syn_df, _, _ = read_tabular_cohort_bytes(syn_raw, fname)
                sessions_root = service.runner.root / "sessions"

                with TestClient(service.app) as client:
                    for pii_col in ("姓名", "病历号", "医保卡号", "姓 名"):
                        with self.subTest(pii_col=pii_col):
                            bad_df = syn_df.copy()
                            bad_df[pii_col] = [f"SYN-PII-SENTINEL-{i:04d}" for i in range(len(bad_df))]
                            bad_bytes = bad_df.to_csv(index=False).encode("utf-8")

                            # 1. Ticket upload (multipart) -> 422 PII_COLUMN_PROHIBITED, zero session files written
                            tk_mp = service.runner.issue_upload_ticket(filename="probe.csv")
                            resp_tk_mp = client.post(
                                f"/api/sessions/upload-ticket/{tk_mp['ticket_id']}",
                                files={"file": ("probe.csv", bad_bytes, "text/csv")},
                            )
                            self.assertEqual(resp_tk_mp.status_code, 422, resp_tk_mp.text)
                            self.assertEqual(resp_tk_mp.json()["code"], "PII_COLUMN_PROHIBITED")
                            self.assertEqual(resp_tk_mp.json()["error_code"], "PII_COLUMN_PROHIBITED")

                            # 2. Ticket upload (raw text/csv body) -> 422 PII_COLUMN_PROHIBITED
                            tk_raw = service.runner.issue_upload_ticket(filename="probe_raw.csv")
                            resp_tk_raw = client.post(
                                f"/api/sessions/upload-ticket/{tk_raw['ticket_id']}",
                                headers={"Content-Type": "text/csv"},
                                content=bad_bytes,
                            )
                            self.assertEqual(resp_tk_raw.status_code, 422, resp_tk_raw.text)
                            self.assertEqual(resp_tk_raw.json()["code"], "PII_COLUMN_PROHIBITED")

                            # 3. Standard upload (/api/sessions/upload multipart) -> 422 PII_COLUMN_PROHIBITED
                            resp_std = client.post(
                                "/api/sessions/upload",
                                headers={**auth, "Origin": "http://testserver"},
                                files={"file": ("probe_std.csv", bad_bytes, "text/csv")},
                            )
                            self.assertEqual(resp_std.status_code, 422, resp_std.text)
                            self.assertEqual(resp_std.json()["code"], "PII_COLUMN_PROHIBITED")

                    # Verify ZERO session files or plaintext PII bytes were written anywhere under runner.root
                    self.assertFalse(sessions_root.exists() and any(sessions_root.rglob("*")))
                    for persisted in service.runner.root.rglob("*"):
                        if persisted.is_file():
                            self.assertNotIn(b"SYN-PII-SENTINEL-", persisted.read_bytes())

    def test_syn_p02_04_builtin_syn_cohorts_have_zero_pii_false_positives(self) -> None:
        """SYN-P02-04: All built-in SYN-* sample cohorts pass PII screening, profiling, mapping, and ingestion with zero false positives."""
        with tempfile.TemporaryDirectory() as td:
            for sample_id in SAMPLE_COHORT_SPECS:
                with self.subTest(sample_id=sample_id):
                    fname, raw = generate_sample_cohort_csv_bytes(sample_id, force_syn_ids=True)
                    df, _delim, _enc = read_tabular_cohort_bytes(raw, filename=fname)
                    self.assertEqual(detect_pii_column_names(df.columns), [])
                    assert_no_pii_columns(df.columns)
                    profile = profile_cohort_dataframe(df, filename=fname)
                    mapping = recommend_column_mapping(profile)
                    self.assertTrue(mapping["treatment_column"])
                    self.assertTrue(mapping["time_column"])
                    self.assertTrue(mapping["outcome_column"])
                    self.assertTrue(mapping["covariate_columns"])
                    src_path = Path(td) / f"{sample_id}.csv"
                    out_dir = Path(td) / f"out_{sample_id}"
                    src_path.write_bytes(raw)
                    res = ingest_user_cohort(src_path, mapping, out_dir=out_dir)
                    self.assertEqual(res["status"], "user_cohort_ingested")
                    self.assertGreater(res["eligible_row_count"], 100)

    def test_syn_p02_05_llm_assist_pure_synthetic_mode_locks_out_env_keys_and_network(self) -> None:
        """SYN-P02-05: Under synthetic-only lock, env/file LLM keys are ignored, get_llm_status reports disabled, and zero outbound calls occur."""
        with tempfile.TemporaryDirectory() as td:
            secret_file = Path(td) / "llm_key"
            secret_token = "sk-SYN-MUST-NEVER-LOAD-123456"
            secret_file.write_text(secret_token + "\n", encoding="utf-8")

            base_key_env = {
                "EMULATRX_LLM_API_KEY_FILE": str(secret_file),
                "EMULATRX_LLM_API_KEY": "sk-SYN-EMULATRX-ENV-999",
                "OPENAI_API_KEY": "sk-SYN-OPENAI-ENV-888",
                "DEEPSEEK_API_KEY": "sk-SYN-DEEPSEEK-ENV-777",
            }
            lock_variants = (
                {"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1"},
                {"EMULATRX_SYNTHETIC_ONLY": "1"},
                {"EMULATRX_INSTANCE_PROFILE": "synthetic_only"},
            )
            fname, raw = generate_sample_cohort_csv_bytes("t2dm_cv_carolina", force_syn_ids=True)
            df, _, _ = read_tabular_cohort_bytes(raw, fname)
            profile = profile_cohort_dataframe(df, filename=fname)

            for lock_env in lock_variants:
                with self.subTest(lock_env=lock_env):
                    merged = {**base_key_env, **lock_env}
                    with mock.patch.dict(os.environ, merged, clear=False):
                        key, source = llm_assist._resolve_api_key()
                        self.assertEqual(key, "")
                        self.assertEqual(source, "synthetic_only_locked")
                        status = llm_assist.get_llm_status()
                        self.assertFalse(status["enabled"])
                        self.assertEqual(status["mode"], "deterministic_rules")
                        self.assertEqual(status["key_source"], "synthetic_only_locked")
                        self.assertIsNone(status["model"])
                        self.assertNotIn(secret_token, json.dumps(status, ensure_ascii=False))
                        with mock.patch.object(
                            llm_assist,
                            "urlopen_llm",
                            side_effect=AssertionError("outbound LLM network call must not execute in synthetic_only mode"),
                        ) as mocked_net:
                            pico = llm_assist.parse_research_idea_pico("达格列净对比西格列汀治疗2型糖尿病合并心衰")
                            self.assertEqual(pico["assist_mode"], "deterministic_rules")
                            interp = llm_assist.interpret_cohort_profile(profile)
                            self.assertEqual(interp["assist_mode"], "deterministic_rules")
                            _reranked, rmode = llm_assist.rerank_and_explain_rcts(
                                [{"nct_id": "NCT01243424", "brief_title": "CAROLINA"}],
                                {"query": "Linagliptin Glimepiride"},
                            )
                            self.assertEqual(rmode, "deterministic_rules")
                            self.assertEqual(mocked_net.call_count, 0)

            # Positive control: outside synthetic-only mode, explicit secret file remains functional
            unlocked_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("EMULATRX_SYNTHETIC_INSTANCE_ONLY", "EMULATRX_SYNTHETIC_ONLY", "EMULATRX_INSTANCE_PROFILE")
            }
            unlocked_env.update(base_key_env)
            with mock.patch.dict(os.environ, unlocked_env, clear=True):
                st_open = llm_assist.get_llm_status()
                self.assertTrue(st_open["enabled"])
                self.assertEqual(st_open["key_source"], "secret_file")

    def test_syn_p02_06_and_07_cancel_synthetic_run_full_origin_csrf_and_404_not_found(self) -> None:
        """SYN-P02-06 & SYN-P02-07: Cross-scheme, cross-port, cross-host, null Origin, and cross-scheme Referer all return 403 ORIGIN_MISMATCH; same-origin returns 202/404."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env, auth = self._load_service(root, synthetic_only=True)
            with mock.patch.dict(os.environ, env, clear=False):
                from emulatrx_preview import app

                service = importlib.reload(app)
                runner = service.runner
                original_command = runner._command
                started_evt = threading.Event()

                def slow_command(command, deadline, subprocess_env, permitted=(0,), cancel_event=None):
                    started_evt.set()
                    return original_command(
                        [sys.executable, "-c", "import time; time.sleep(20)"],
                        deadline,
                        subprocess_env,
                        permitted,
                        cancel_event,
                    )

                with TestClient(service.app) as client:
                    missing_id = "0" * 32
                    # Cross-scheme, cross-port, cross-host, null Origin, malformed Origin/Referer (http://[), and cross-scheme Referer -> 403 ORIGIN_MISMATCH
                    for bad_hdrs in (
                        {"Origin": "https://testserver"},
                        {"Origin": "https://testserver:80"},
                        {"Origin": "http://testserver:8080"},
                        {"Origin": "http://evil.example"},
                        {"Origin": "https://evil.example"},
                        {"Origin": "null"},
                        {"Origin": "http://["},
                        {"Referer": "https://testserver/dual"},
                        {"Referer": "http://["},
                    ):
                        with self.subTest(bad_hdrs=bad_hdrs):
                            resp = client.post(
                                f"/api/dual-runs/{missing_id}/cancel",
                                headers={**auth, **bad_hdrs},
                            )
                            self.assertEqual(resp.status_code, 403, f"headers={bad_hdrs} body={resp.text}")
                            self.assertEqual(resp.json()["code"], "ORIGIN_MISMATCH")
                            self.assertEqual(resp.json()["error_code"], "ORIGIN_MISMATCH")

                    # Missing run_id with valid same-origin (default port omitted or explicit :80) returns deterministic 404 RUN_NOT_FOUND
                    for good_hdrs in (
                        {"Origin": "http://testserver"},
                        {"Origin": "http://testserver:80"},
                        {"Referer": "http://testserver/dual"},
                    ):
                        with self.subTest(good_hdrs=good_hdrs):
                            not_found = client.post(
                                f"/api/dual-runs/{missing_id}/cancel",
                                headers={**auth, **good_hdrs},
                            )
                            self.assertEqual(not_found.status_code, 404, not_found.text)
                            self.assertEqual(not_found.json()["code"], "RUN_NOT_FOUND")
                            self.assertEqual(not_found.json()["error_code"], "RUN_NOT_FOUND")

                    # Active synthetic run: cross-scheme https://testserver & cross-host rejected with 403 & run remains active; same-origin returns 202 & cancels
                    with mock.patch.object(runner, "_command", side_effect=slow_command):
                        started = runner.start(PREVIEW_PROTOCOL, cases=100, seed=42, bootstrap_iterations=20)
                        self.assertTrue(started_evt.wait(5))
                        run_id = started["run_id"]

                        for bad_origin in ("https://testserver", "http://testserver:8001", "https://attacker.invalid"):
                            bad_resp = client.post(
                                f"/api/dual-runs/{run_id}/cancel",
                                headers={**auth, "Origin": bad_origin},
                            )
                            self.assertEqual(bad_resp.status_code, 403, bad_resp.text)
                            self.assertEqual(bad_resp.json()["code"], "ORIGIN_MISMATCH")
                            self.assertIn(runner.get(run_id)["state"], ("queued", "running"))

                        good_origin = client.post(
                            f"/api/dual-runs/{run_id}/cancel",
                            headers={**auth, "Origin": "http://testserver"},
                        )
                        self.assertEqual(good_origin.status_code, 202, good_origin.text)
                        self.assertTrue(good_origin.json()["cancel_requested"])

                        deadline = time.monotonic() + 10.0
                        terminal = None
                        while time.monotonic() < deadline:
                            cur = runner.get(run_id)
                            if cur["state"] == "failed":
                                terminal = cur
                                break
                            time.sleep(0.05)
                        self.assertIsNotNone(terminal)
                        self.assertEqual(terminal["error_code"], "RUN_CANCELLED")

    def test_syn_p02_08_ci_shards_cover_all_15_tipping_point_benchmarks_balanced(self) -> None:
        """SYN-P02-08: scripts/tte_ci_shards.py discovers all 15 tests from test_tipping_point_benchmarks.py and partitions cleanly."""
        self.assertIn("test_tipping_point_benchmarks.py", tte_ci_shards.PATTERNS)
        loader = unittest.TestLoader()
        bench_ids = sorted(
            t.id()
            for t in tte_ci_shards._flatten(
                loader.discover(str(ROOT / "tests"), pattern="test_tipping_point_benchmarks.py", top_level_dir=str(ROOT / "tests"))
            )
        )
        self.assertEqual(len(bench_ids), 15)

        all_ids = tte_ci_shards.discover_ids()
        for tid in bench_ids:
            self.assertIn(tid, all_ids)
        self.assertEqual(len(all_ids), len(set(all_ids)))

        shards = [tte_ci_shards.assigned(all_ids, idx) for idx in range(tte_ci_shards.SHARD_COUNT)]
        union = [tid for part in shards for tid in part]
        self.assertEqual(Counter(union), Counter(all_ids))
        counts = [len(part) for part in shards]
        self.assertLessEqual(max(counts) - min(counts), 1)

    def test_syn_p02_09_ci_anti_orphan_strict_run_steps_and_recursive_subdirs(self) -> None:
        """SYN-P02-09 (Blocking #5): Anti-orphan guard rejects non-executing workflow name/comment/if:false spoofing and recursive nested orphans."""
        # Positive: real repo has zero orphans
        covered = tte_ci_shards.assert_no_orphan_test_files()
        self.assertIn("test_tipping_point_benchmarks.py", covered)
        self.assertIn("test_tte_security_p0_2.py", covered)

        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td)
            fake_tests = fake_root / "tests"
            fake_tests.mkdir()
            for p in (ROOT / "tests").glob("test_*.py"):
                (fake_tests / p.name).write_text("", encoding="utf-8")
            fake_wf = fake_root / ".github" / "workflows"
            shutil.copytree(ROOT / ".github" / "workflows", fake_wf)

            # 1. Top-level orphan test file -> fails closed
            probe = fake_tests / "test_orphan_probe.py"
            probe.write_text(
                "import unittest\nclass OrphanProbe(unittest.TestCase):\n    def test_noop(self): pass\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"TTE_CI_ORPHAN_TEST_DETECTED.*test_orphan_probe\.py"):
                tte_ci_shards.assert_no_orphan_test_files(tests_dir=fake_tests, workflows_dir=fake_wf)

            # 2. Each non-executing spoof pattern individually MUST fail closed (step trailing if:false, job trailing if:false, echo-only, heredoc, name/comment)
            spoof_cases = {
                "step_trailing_if_false": """
on: [pull_request]
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - run: |
          python -m unittest discover -s tests -p test_orphan_probe.py
        if: false
""",
                "job_trailing_if_false": """
on: [pull_request]
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - run: python -m unittest discover -s tests -p test_orphan_probe.py
    if: false
""",
                "echo_only_step": """
on: [pull_request]
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - run: echo python -m unittest discover -s tests -p test_orphan_probe.py
""",
                "heredoc_body_only": """
on: [pull_request]
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - run: |
          cat <<'EOF'
          python -m unittest discover -s tests -p test_orphan_probe.py
          EOF
""",
                "step_if_false_inline_comment": """
on: [pull_request]
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - if: false # disabled
        run: python -m unittest discover -s tests -p test_orphan_probe.py
      - if: 'false' # disabled quoted
        run: python -m unittest discover -s tests -p test_orphan_probe.py
      - if: ${{ false }} # disabled expression
        run: python -m unittest discover -s tests -p test_orphan_probe.py
      - run: |
          python -m unittest discover -s tests -p test_orphan_probe.py
        if: false # trailing disabled
""",
                "job_if_false_inline_comment": """
on: [pull_request]
jobs:
  j1:
    if: false # disabled job
    runs-on: ubuntu-latest
    steps:
      - run: python -m unittest discover -s tests -p test_orphan_probe.py
  j2:
    runs-on: ubuntu-latest
    steps:
      - run: python -m unittest discover -s tests -p test_orphan_probe.py
    if: ${{ false }} # trailing disabled job
""",
                "name_comment_and_leading_if_false": """
name: "unittest discover -s tests -p 'test_orphan_probe.py'"
on: [pull_request]
jobs:
  fake_only_name:
    runs-on: ubuntu-latest
    steps:
      - name: "python -m unittest discover -s tests -p 'test_orphan_probe.py'"
        run: echo "does not run tests"
      - name: |
          run: python -m unittest discover -s tests -p 'test_orphan_probe.py'
        run: |
          # python -m unittest discover -s tests -p 'test_orphan_probe.py'
          echo "commented out"
      - name: disabled step before run
        if: false
        run: python -m unittest discover -s tests -p 'test_orphan_probe.py'
  disabled_job_before_steps:
    if: ${{ false }}
    runs-on: ubuntu-latest
    steps:
      - run: python -m unittest discover -s tests -p 'test_orphan_probe.py'
""",
            }
            spoof_wf = fake_wf / "spoof-non-exec.yml"
            for case_name, wf_body in spoof_cases.items():
                with self.subTest(spoof_case=case_name):
                    # Verify BOTH the stdlib parser directly AND the public workflow_test_targets() entrypoint
                    stdlib_scripts = tte_ci_shards._extract_workflow_run_scripts_stdlib(wf_body)
                    stdlib_targets = [
                        t for s in stdlib_scripts for t in tte_ci_shards._parse_unittest_targets_from_script(s)
                    ]
                    self.assertEqual(stdlib_targets, [], f"stdlib parser leaked targets for {case_name}: {stdlib_targets}")
                    spoof_wf.write_text(wf_body, encoding="utf-8")
                    self.assertNotIn(("tests", "test_orphan_probe.py"), tte_ci_shards.workflow_test_targets(fake_wf))
                    with self.assertRaisesRegex(ValueError, r"TTE_CI_ORPHAN_TEST_DETECTED.*test_orphan_probe\.py"):
                        tte_ci_shards.assert_no_orphan_test_files(tests_dir=fake_tests, workflows_dir=fake_wf)
            with mock.patch.object(tte_ci_shards, "ROOT", fake_root):
                with self.assertRaisesRegex(ValueError, r"TTE_CI_ORPHAN_TEST_DETECTED.*test_orphan_probe\.py"):
                    tte_ci_shards.discover_ids()

            # Remove top-level orphan & spoof workflow before testing nested subdirectories
            probe.unlink()
            spoof_wf.unlink()

            # 3. Recursive nested orphan `tests/nested/test_orphan.py` AND `tests/nested/test_tte_orphan.py` (no __init__.py!) -> BOTH fail closed!
            nested_dir = fake_tests / "nested"
            nested_dir.mkdir()
            nested_orphan = nested_dir / "test_orphan.py"
            nested_orphan.write_text("import unittest\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"TTE_CI_ORPHAN_TEST_DETECTED.*nested/test_orphan\.py"):
                tte_ci_shards.assert_no_orphan_test_files(tests_dir=fake_tests, workflows_dir=fake_wf)
            nested_orphan.unlink()

            # Even a nested file matching `test_tte_*.py` by basename is NOT discovered by `unittest discover -s tests` without `__init__.py`!
            nested_tte = nested_dir / "test_tte_orphan.py"
            nested_tte.write_text("import unittest\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"TTE_CI_ORPHAN_TEST_DETECTED.*nested/test_tte_orphan\.py"):
                tte_ci_shards.assert_no_orphan_test_files(tests_dir=fake_tests, workflows_dir=fake_wf)

            # 4. Positive control: an actual executable `steps[*].run` command targeting `tests/nested` satisfies coverage cleanly
            real_wf = fake_wf / "nested-real.yml"
            real_wf.write_text(
                """
name: Nested real test
on: [pull_request]
jobs:
  nested:
    runs-on: ubuntu-latest
    steps:
      - name: Run nested suite
        run: PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests/nested -p 'test_tte_orphan.py' -v
""",
                encoding="utf-8",
            )
            covered_nested = tte_ci_shards.assert_no_orphan_test_files(tests_dir=fake_tests, workflows_dir=fake_wf)
            self.assertIn("nested/test_tte_orphan.py", covered_nested)


if __name__ == "__main__":
    unittest.main()
