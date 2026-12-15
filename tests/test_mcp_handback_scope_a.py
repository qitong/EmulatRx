"""Offline, synthetic-only contract tests for MCP handback scope A."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_tte._common import ContractError
from emulatrx_preview.tte_runner import RETENTION_SECONDS, TTERunner
from emulatrx_preview.user_context import CURRENT_USER_NAMESPACE


class HandbackScopeATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / "web").write_text("w" * 40)
        (self.base / "agent").write_text("a" * 40)
        self.tokens = {"tte1": "1" * 40, "tte2": "2" * 40}
        (self.base / "tokens.json").write_text(json.dumps(self.tokens))
        env = mock.patch.dict(os.environ, {
            "EMULATRX_RUNS_DIR": str(self.base / "runs"),
            "EMULATRX_WEB_PASSWORD_FILE": str(self.base / "web"),
            "EMULATRX_MCP_TOKEN_FILE": str(self.base / "agent"),
            "EMULATRX_MCP_USER_TOKENS_FILE": str(self.base / "tokens.json"),
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_OFFLINE_RCT_CATALOG": "1",
            "EMULATRX_SLOT_WAIT_SECONDS": "0",
            "EMULATRX_MAX_CONCURRENT_RUNS": "1",
        })
        env.start()
        self.addCleanup(env.stop)
        import importlib
        from emulatrx_preview import app
        self.service = importlib.reload(app)
        self.runner = self.service.runner
        self.client = TestClient(self.service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def bound(self, ns, fn, *args, **kwargs):
        token = CURRENT_USER_NAMESPACE.set(ns)
        try:
            return fn(*args, **kwargs)
        finally:
            CURRENT_USER_NAMESPACE.reset(token)

    def headers(self, ns):
        return {"Authorization": "Bearer " + self.tokens[ns], "Accept": "application/json, text/event-stream"}

    def mcp(self, ns, name, args, *, error=False):
        response = self.client.post("/mcp", headers=self.headers(ns), json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()["result"]
        if error:
            self.assertTrue(result["isError"], response.text)
            return response.text
        self.assertFalse(result.get("isError"), response.text)
        return json.loads(result["content"][0]["text"])

    def make_run(self, ns="tte1", *, state="completed", kind="grace_period_ccw", name="audit_report.md", data=b"synthetic report\n"):
        def build():
            run_id, path = self.runner._allocate_run_dir(ns)
            self.runner._write_status(path, {"run_id": run_id, "user_namespace": ns, "state": state, "kind": kind, "project_mode": "synthetic_only", "gate_status": "passed"})
            if name:
                target = path / name
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(data)
            return run_id, path
        return self.bound(ns, build)

    def verified(self, manifest):
        return [{key: row[key] for key in ("name", "size_bytes", "sha256")} for row in manifest["artifacts"]]

    def chunks(self, ns, run_id, name, *, start=0, first=None):
        offset, chunks = start, []
        while True:
            part = self.mcp(ns, "export_tte_artifact", {"run_id": run_id, "artifact_name": name, "mode": "base64_chunk", "offset": offset, "limit": 16384})
            self.assertEqual(part["offset"], offset)
            self.assertEqual(part["sha256"], hashlib.sha256((self.runner._runs_parent(ns) / run_id / name).read_bytes()).hexdigest())
            chunks.append(base64.b64decode(part["data"]))
            offset = part["next_offset"]
            if part["eof"] or (first is not None and len(chunks) == first):
                return b"".join(chunks), offset, part["eof"]

    def assert_code(self, code, fn, *args, **kwargs):
        with self.assertRaises(ContractError) as caught:
            fn(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)

    def test_25_minute_two_tenant_manifest_benchmark_chunks_and_ack(self):
        from emulatrx_tte.sample_cohorts import _build_carolina_csv

        t0 = time.time()
        ids = {}
        for ns in ("tte1", "tte2"):
            with mock.patch("emulatrx_preview.tte_runner.time.time", return_value=t0):
                ticket = self.bound(ns, self.runner.issue_upload_ticket, "carolina.csv")
                self.assertEqual(ticket["user_namespace"], ns)
                original = _build_carolina_csv()
                (self.base / f"original-{ns}.csv").write_bytes(original)
                session = self.bound(ns, self.runner.consume_upload_ticket, ticket["ticket_id"], original, "carolina.csv")
            with mock.patch("emulatrx_preview.tte_runner.time.time", return_value=t0 + 600):
                started = self.bound(ns, self.runner.start_user_cohort, session["session_id"], session["default_mapping"], bootstrap_iterations=20, confirm_arm_mismatch=True, confirm_protocol_mismatch=True)
                run_id = started["run_id"]
            path = self.runner._runs_parent(ns) / run_id
            for _ in range(600):
                if self.runner._status(path)["state"] not in ("queued", "running"):
                    break
                time.sleep(0.1)
            self.assertIn(self.runner._status(path)["state"], ("completed", "blocked"))
            with mock.patch("emulatrx_preview.tte_runner.time.time", return_value=t0 + 600):
                with mock.patch("emulatrx_tte.benchmarking.execute_benchmark_request", return_value={"ipd_used": False, "status": "benchmarked", "negative_control": {"synthetic_bias": 0.0}}):
                    self.bound(ns, __import__("emulatrx_preview.mcp_tools", fromlist=["benchmark_from_payload"]).benchmark_from_payload, {"run_id": run_id}, self.runner)
                ids[ns] = run_id
        with mock.patch("emulatrx_preview.tte_runner.time.time", return_value=t0 + 1500):
            for ns, run_id in ids.items():
                manifest = self.mcp(ns, "get_tte_artifact_manifest", {"run_id": run_id})
                rest_manifest = self.client.get(f"/api/runs/{run_id}/manifest", headers=self.headers(ns))
                self.assertEqual(rest_manifest.status_code, 200, rest_manifest.text)
                self.assertEqual(rest_manifest.json(), manifest)
                self.assertIn("benchmark_result.json", [row["name"] for row in manifest["artifacts"]])
                forbidden = ("raw/", "standardized_cohort.csv", "weighted_cohort.csv")
                self.assertFalse(any(any(piece in row["name"] for piece in forbidden) for row in manifest["artifacts"]))
                self.assertEqual(self.mcp(ns, "get_tte_run_status", {"run_id": run_id})["handback_state"], "pending_ack")
                for row in manifest["artifacts"]:
                    rebuilt, _, eof = self.chunks(ns, run_id, row["name"])
                    self.assertTrue(eof)
                    self.assertEqual(len(rebuilt), row["size_bytes"])
                    self.assertEqual(hashlib.sha256(rebuilt).hexdigest(), row["sha256"])
                self.assertEqual(self.mcp(ns, "get_tte_run_status", {"run_id": run_id})["handback_state"], "pending_ack")
                args = {"run_id": run_id, "manifest_sha256": manifest["manifest_sha256"], "client_saved_confirmed": True, "verified_artifacts": self.verified(manifest)}
                if ns == "tte2":
                    response = self.client.post(f"/api/runs/{run_id}/handback-ack", headers=self.headers(ns), json={key: value for key, value in args.items() if key != "run_id"})
                    self.assertEqual(response.status_code, 200, response.text)
                    receipt = response.json()
                else:
                    receipt = self.mcp(ns, "acknowledge_tte_handback", args)
                replay = self.mcp(ns, "acknowledge_tte_handback", args)
                self.assertEqual(receipt["handback_state"], "acked")
                self.assertTrue(replay["idempotent_replay"])
                self.assertEqual(replay["ack_receipt_sha256"], receipt["ack_receipt_sha256"])
                self.assertEqual((self.runner._runs_parent(ns) / run_id / "handback_ack.json").stat().st_mode & 0o777, 0o600)

    def test_large_text_truncation_full_chunks_and_sha(self):
        raw = ("合成" * 110000).encode()
        run_id, _ = self.make_run(data=raw)
        text_result = self.mcp("tte1", "export_tte_artifact", {"run_id": run_id, "artifact_name": "audit_report.md", "mode": "text"})
        self.assertTrue(text_result["truncated"])
        self.assertGreater(text_result["total_chars"], 200000)
        self.assertEqual(text_result["returned_chars"], 200000)
        self.assertEqual(text_result["returned_bytes"], len(text_result["text"].encode()))
        self.assertIn("base64_chunk", text_result["truncation_warning"])
        self.assertEqual(text_result["recommended_mode"], "base64_chunk")
        rebuilt, _, eof = self.chunks("tte1", run_id, "audit_report.md")
        self.assertTrue(eof)
        self.assertEqual(rebuilt, raw)
        self.assertEqual(text_result["sha256"], hashlib.sha256(raw).hexdigest())

    def test_disconnect_resume_after_two_chunks(self):
        raw = b"SYNTHETIC" * 6000
        run_id, _ = self.make_run(data=raw)
        head, offset, eof = self.chunks("tte1", run_id, "audit_report.md", first=2)
        self.assertFalse(eof)
        tail, _, eof = self.chunks("tte1", run_id, "audit_report.md", start=offset)
        self.assertTrue(eof)
        self.assertEqual(head + tail, raw)
        self.assertEqual(hashlib.sha256(head + tail).hexdigest(), self.bound("tte1", self.runner.artifact_manifest, run_id)["artifacts"][0]["sha256"])

    def test_ack_rejections_and_manifest_update_requires_new_ack(self):
        run_id, _ = self.make_run()
        manifest = self.bound("tte1", self.runner.artifact_manifest, run_id)
        sha = manifest["manifest_sha256"]
        ack = lambda **kw: self.bound("tte1", self.runner.acknowledge_handback, run_id, manifest_sha256=kw.get("sha", sha), client_saved_confirmed=kw.get("saved", True), verified_artifacts=kw.get("items", self.verified(manifest)))
        self.assert_code("HANDBACK_CLIENT_SAVE_NOT_CONFIRMED", ack, saved=False)
        self.assert_code("HANDBACK_ARTIFACT_VERIFICATION_FAILED", ack, items=[])
        bad = self.verified(manifest)
        bad[0]["sha256"] = "0" * 64
        self.assert_code("HANDBACK_ARTIFACT_VERIFICATION_FAILED", ack, items=bad)
        bad = self.verified(manifest)
        bad[0]["size_bytes"] += 1
        self.assert_code("HANDBACK_ARTIFACT_VERIFICATION_FAILED", ack, items=bad)
        self.assert_code("HANDBACK_MANIFEST_MISMATCH", ack, sha="0" * 64)
        self.assertEqual(self.bound("tte1", self.runner.get_handback_status, run_id)["handback_state"], "pending_ack")
        ack()
        self.bound("tte1", self.runner.record_benchmark_artifact, run_id, {"ipd_used": False, "negative_control": {"diagnostic": "synthetic"}})
        changed = self.bound("tte1", self.runner.get_handback_status, run_id)
        self.assertEqual(changed["handback_state"], "pending_ack")
        self.assertEqual(changed["previous_acked_manifest_sha256"], sha)
        self.assert_code("HANDBACK_MANIFEST_MISMATCH", ack)
        new_manifest = self.bound("tte1", self.runner.artifact_manifest, run_id)
        self.bound("tte1", self.runner.acknowledge_handback, run_id, manifest_sha256=new_manifest["manifest_sha256"], client_saved_confirmed=True, verified_artifacts=self.verified(new_manifest))
        self.assertEqual(self.bound("tte1", self.runner.get_handback_status, run_id)["handback_state"], "acked")
        ack_file = self.runner._runs_parent("tte1") / run_id / "handback_ack.json"
        forged = json.loads(ack_file.read_text())
        forged["client_saved_confirmed"] = False
        ack_file.write_text(json.dumps(forged))
        self.assertEqual(self.bound("tte1", self.runner.get_handback_status, run_id)["handback_state"], "pending_ack")

    def test_cross_tenant_and_impersonation(self):
        run_id, _ = self.make_run()
        self.assert_code("RUN_NOT_FOUND", self.bound, "tte2", self.runner.artifact_manifest, run_id)
        for endpoint in (f"/api/runs/{run_id}/manifest", f"/api/dual-runs/{run_id}"):
            response = self.client.get(endpoint, headers=self.headers("tte2"))
            self.assertEqual(response.status_code, 404, response.text)
        response = self.client.post(f"/api/runs/{run_id}/handback-ack", headers=self.headers("tte2"), json={"manifest_sha256": "0" * 64, "client_saved_confirmed": True})
        self.assertEqual(response.status_code, 404, response.text)
        for name, args in (("get_tte_artifact_manifest", {"run_id": run_id}), ("export_tte_artifact", {"run_id": run_id, "artifact_name": "audit_report.md"}), ("acknowledge_tte_handback", {"run_id": run_id, "manifest_sha256": "0" * 64, "client_saved_confirmed": True})):
            self.assertIn("RUN_NOT_FOUND", self.mcp("tte2", name, args, error=True))
        forged = {**self.headers("tte2"), "X-EmulatRx-User": "tte1"}
        forged_response = self.client.get(f"/api/runs/{run_id}/manifest", headers=forged)
        self.assertEqual(forged_response.status_code, 403)
        self.assertEqual(forged_response.json()["code"], "USER_NAMESPACE_MISMATCH")

    def test_busy_expired_ticket_and_failed_run(self):
        self.runner._slot.acquire()
        try:
            self.assert_code("BUSY", self.runner._acquire_slot)
            self.assertEqual(self.service._contract_error_json(ContractError("BUSY", "all slots occupied")).status_code, 429)
        finally:
            self.runner._slot.release()
        t0 = time.time()
        with mock.patch("emulatrx_preview.tte_runner.time.time", return_value=t0):
            ticket = self.bound("tte1", self.runner.issue_upload_ticket)
        with mock.patch("emulatrx_preview.tte_runner.time.time", return_value=t0 + 601):
            self.assert_code("UPLOAD_TICKET_EXPIRED", self.bound, "tte1", self.runner.consume_upload_ticket, ticket["ticket_id"], b"synthetic", "x.csv")
        run_id, _ = self.make_run(state="failed", name=None)
        status = self.mcp("tte1", "get_tte_run_status", {"run_id": run_id})
        self.assertEqual((status["state"], status["handback_state"]), ("failed", "not_applicable"))
        self.assert_code("HANDBACK_RUN_FAILED", self.bound, "tte1", self.runner.acknowledge_handback, run_id, manifest_sha256="0" * 64, client_saved_confirmed=True)
        queued_id, _ = self.make_run(state="queued", name=None)
        self.assertEqual(self.bound("tte1", self.runner.get_handback_status, queued_id)["handback_state"], "not_ready")
        self.assert_code("HANDBACK_RUN_NOT_READY", self.bound, "tte1", self.runner.artifact_manifest, queued_id)

    def test_restart_persistence_and_quota_counterexample_baseline(self):
        run_id, _ = self.make_run()
        pending_id, _ = self.make_run()
        manifest = self.bound("tte1", self.runner.artifact_manifest, run_id)
        self.bound("tte1", self.runner.acknowledge_handback, run_id, manifest_sha256=manifest["manifest_sha256"], client_saved_confirmed=True)
        restarted = TTERunner(self.runner.root)
        self.assertEqual(self.bound("tte1", restarted.get_handback_status, run_id)["handback_state"], "acked")
        self.assertEqual(self.bound("tte1", restarted.get_handback_status, pending_id)["handback_state"], "pending_ack")
        # M1b-Slice 2 contract: soft quota (100 runs / 60 sessions) protects active/pending_ack runs & referenced sessions,
        # timestamp-less dirs emit FAIL_CLOSED_SKIP with 0 st_mtime fallback, and eligible objects of target tenant are evicted.
        t0_iso = "2026-12-01T00:00:00Z"
        oldest_id, oldest_path = self.make_run(state="running", name=None)
        st_run_active = self.runner._status(oldest_path)
        st_run_active["queued_utc"] = "2026-12-15T00:05:00Z"
        self.runner._write_status(oldest_path, st_run_active)

        first_session = self.runner._sessions_parent("tte1") / ("a" * 32)
        first_session.mkdir()
        (first_session / "session_meta.json").write_text(
            json.dumps(
                {
                    "session_id": first_session.name,
                    "user_namespace": "tte1",
                    "created_utc": t0_iso,
                    "updated_utc": t0_iso,
                    "last_referenced_utc": t0_iso,
                }
            ),
            encoding="utf-8",
        )
        old = time.time() - 1000
        os.utime(oldest_path, (old, old))
        os.utime(first_session, (old, old))
        referenced_id, referenced_path = self.make_run(state="running", name=None)
        referenced_status = self.runner._status(referenced_path)
        referenced_status["session_id"] = first_session.name
        referenced_status["queued_utc"] = "2026-12-15T00:06:00Z"
        self.runner._write_status(referenced_path, referenced_status)

        acked_fresh_id, acked_fresh_path = self.make_run()
        st_fresh = self.runner._status(acked_fresh_path)
        st_fresh["queued_utc"] = "2026-12-15T00:01:00Z"
        st_fresh["finished_utc"] = "2026-12-15T00:02:00Z"
        self.runner._write_status(acked_fresh_path, st_fresh)
        fresh_man = self.bound("tte1", self.runner.artifact_manifest, acked_fresh_id)
        self.bound("tte1", self.runner.acknowledge_handback, acked_fresh_id, manifest_sha256=fresh_man["manifest_sha256"], client_saved_confirmed=True)

        evictable_run_id, evictable_run_path = self.make_run()
        st_ev = self.runner._status(evictable_run_path)
        st_ev["queued_utc"] = "2026-12-07T00:01:00Z"
        st_ev["finished_utc"] = "2026-12-07T00:02:00Z"
        self.runner._write_status(evictable_run_path, st_ev)
        ev_man = self.bound("tte1", self.runner.artifact_manifest, evictable_run_id)
        self.bound("tte1", self.runner.acknowledge_handback, evictable_run_id, manifest_sha256=ev_man["manifest_sha256"], client_saved_confirmed=True)

        evictable_sess = self.runner._sessions_parent("tte1") / ("b" * 32)
        evictable_sess.mkdir()
        (evictable_sess / "session_meta.json").write_text(
            json.dumps(
                {
                    "session_id": evictable_sess.name,
                    "user_namespace": "tte1",
                    "created_utc": "2026-12-07T00:00:00Z",
                    "updated_utc": "2026-12-07T00:00:00Z",
                    "last_referenced_utc": "2026-12-07T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        other_rid, other_rpath = self.make_run(ns="tte2")
        st_other = self.runner._status(other_rpath)
        st_other["queued_utc"] = "2026-12-01T00:00:00Z"
        st_other["finished_utc"] = "2026-12-01T00:05:00Z"
        self.runner._write_status(other_rpath, st_other)

        with mock.patch.dict(os.environ, {"EMULATRX_RETENTION_DRY_RUN": "1"}, clear=False):
            self.runner.cleanup(namespace="tte1", now_utc="2026-12-15T00:10:00Z")
        self.assertTrue(evictable_run_path.exists())
        self.assertTrue(evictable_sess.exists())

        rep_apply = self.runner.cleanup(namespace="tte1", now_utc="2026-12-15T00:10:00Z")
        self.assertIsNotNone(rep_apply)
        self.assertTrue(oldest_path.exists())
        self.assertTrue(first_session.exists())
        self.assertTrue(referenced_path.exists(), referenced_id)
        self.assertTrue(acked_fresh_path.exists(), acked_fresh_id)
        self.assertFalse(evictable_run_path.exists())
        self.assertFalse(evictable_sess.exists())
        self.assertTrue(other_rpath.exists(), other_rid)
        self.assertEqual(RETENTION_SECONDS, 7 * 24 * 60 * 60)

    def test_four_hour_boundary_keeps_pending_ack_contract_ready(self):
        run_id, path = self.make_run()
        t0 = time.time()
        with mock.patch("emulatrx_preview.tte_runner.time.time", return_value=t0 + 4 * 3600 + 60):
            self.runner.cleanup()
            state = self.mcp("tte1", "get_tte_run_status", {"run_id": run_id})
            self.assertTrue(path.exists())
            self.assertEqual(RETENTION_SECONDS, 7 * 24 * 60 * 60)
            self.assertEqual(state["handback_state"], "pending_ack")
            self.assertEqual(len(state["manifest_sha256"]), 64)
            self.assertGreater(state["total_artifact_bytes"], 0)

    def test_real_benchmark_engine_rest_and_mcp_refresh_manifest(self):
        run_id, path = self.make_run()
        status = self.runner._status(path)
        status.update({
            "target_rct": {
                "nct_id": "NCT01243424",
                "overall_alignment_status": "protocol_aligned",
                "population_alignment": "matched",
                "arm_alignment_status": "exact_dual_arm",
                "outcome_alignment": "matched",
                "followup_alignment": "adequate",
            },
            "estimates": {"co_presented_comparison_table": [{"cshr_primary": 0.90, "cshr_primary_ci_lower": 0.75, "cshr_primary_ci_upper": 1.08}]},
        })
        self.runner._write_status(path, status)
        before = self.bound("tte1", self.runner.artifact_manifest, run_id)
        self.bound("tte1", self.runner.acknowledge_handback, run_id, manifest_sha256=before["manifest_sha256"], client_saved_confirmed=True)
        with mock.patch("emulatrx_tte.benchmarking._utc_now", return_value="2026-12-04T00:00:00Z"):
            rest = self.client.post("/api/v1/tte/benchmark", headers=self.headers("tte1"), json={"run_id": run_id, "nct_id": "NCT01243424"})
        self.assertEqual(rest.status_code, 200, rest.text[:500])
        self.assertIs(rest.json()["ipd_used"], False)
        saved = json.loads((path / "benchmark_result.json").read_text())
        self.assertEqual(saved, rest.json())
        middle = self.bound("tte1", self.runner.artifact_manifest, run_id)
        self.assertIn("benchmark_result.json", [row["name"] for row in middle["artifacts"]])
        self.assertNotEqual(before["manifest_sha256"], middle["manifest_sha256"])
        self.assertEqual(self.bound("tte1", self.runner.get_handback_status, run_id)["handback_state"], "pending_ack")
        self.bound("tte1", self.runner.acknowledge_handback, run_id, manifest_sha256=middle["manifest_sha256"], client_saved_confirmed=True)
        with mock.patch("emulatrx_tte.benchmarking._utc_now", return_value="2026-12-04T00:00:01Z"):
            mcp_report = self.mcp("tte1", "benchmark_rct_and_negative_control", {"run_id": run_id, "nct_id": "NCT01243424"})
        self.assertIs(mcp_report["ipd_used"], False)
        self.assertEqual(json.loads((path / "benchmark_result.json").read_text()), mcp_report)
        after = self.bound("tte1", self.runner.artifact_manifest, run_id)
        self.assertNotEqual(middle["manifest_sha256"], after["manifest_sha256"])
        self.assertEqual(self.bound("tte1", self.runner.get_handback_status, run_id)["handback_state"], "pending_ack")

    def test_binary_text_invalid_json_empty_and_ranges(self):
        binary_id, _ = self.make_run(data=b"\xff\xfe\x00")
        self.assertIn("[ARTIFACT_NOT_TEXT]", self.mcp("tte1", "export_tte_artifact", {"run_id": binary_id, "artifact_name": "audit_report.md", "mode": "text"}, error=True))
        self.assertIn("base64_chunk", self.mcp("tte1", "export_tte_artifact", {"run_id": binary_id, "artifact_name": "audit_report.md", "mode": "text"}, error=True))
        invalid_id, _ = self.make_run(data=b"{not-json}")
        self.assertIn("[ARTIFACT_NOT_JSON]", self.mcp("tte1", "export_tte_artifact", {"run_id": invalid_id, "artifact_name": "audit_report.md", "mode": "json"}, error=True))
        empty_id, _ = self.make_run(data=b"")
        manifest = self.bound("tte1", self.runner.artifact_manifest, empty_id)
        empty_row = next(row for row in manifest["artifacts"] if row["name"] == "audit_report.md")
        self.assertEqual((empty_row["size_bytes"], empty_row["required_chunks"]), (0, 1))
        first = self.mcp("tte1", "export_tte_artifact", {"run_id": empty_id, "artifact_name": "audit_report.md", "mode": "base64_chunk"})
        self.assertTrue(first["eof"])
        self.assertEqual((first["data"], first["size_bytes"], first["sha256"]), ("", 0, hashlib.sha256(b"").hexdigest()))
        for offset, limit in ((-1, 1), (1, 1), (0, 0), (0, 16385)):
            self.assert_code("INVALID_RANGE", self.bound, "tte1", self.runner.read_artifact_snapshot, empty_id, "audit_report.md", artifact_name="audit_report.md", mode="base64_chunk", offset=offset, limit=limit)
        self.assertIn("[INVALID_EXPORT_MODE]", self.mcp("tte1", "export_tte_artifact", {"run_id": empty_id, "artifact_name": "audit_report.md", "mode": "unknown"}, error=True))

    def test_benchmark_rejects_ipd_and_failed_run_http_409(self):
        run_id, _ = self.make_run()
        self.assert_code("INVALID_BENCHMARK_RESULT", self.bound, "tte1", self.runner.record_benchmark_artifact, run_id, {"ipd_used": True})
        self.assert_code("INVALID_BENCHMARK_RESULT", self.bound, "tte1", self.runner.record_benchmark_artifact, run_id, {"status": "benchmarked"})
        failed_id, _ = self.make_run(state="failed", name=None)
        self.assert_code("HANDBACK_RUN_FAILED", self.bound, "tte1", self.runner.record_benchmark_artifact, failed_id, {"ipd_used": False})
        queued_id, _ = self.make_run(state="queued", name=None)
        self.assert_code("HANDBACK_RUN_NOT_READY", self.bound, "tte1", self.runner.record_benchmark_artifact, queued_id, {"ipd_used": False})
        response = self.client.post("/api/v1/tte/benchmark", headers=self.headers("tte1"), json={"run_id": failed_id})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["code"], "HANDBACK_RUN_FAILED")
        self.assertIn("interpretive_guardrail", response.json())

    def test_rest_ack_rejects_invalid_payload_types(self):
        run_id, _ = self.make_run()
        url = f"/api/runs/{run_id}/handback-ack"
        headers = self.headers("tte1")
        invalid_json = self.client.post(url, headers={**headers, "Content-Type": "application/json"}, content=b"{")
        self.assertEqual((invalid_json.status_code, invalid_json.json()["code"]), (400, "INVALID_JSON"))
        array_body = self.client.post(url, headers=headers, json=[])
        self.assertEqual((array_body.status_code, array_body.json()["code"]), (400, "INVALID_TYPE"))
        for payload in ({"client_saved_confirmed": True}, {"manifest_sha256": None, "client_saved_confirmed": True}, {"manifest_sha256": 1, "client_saved_confirmed": True}, {"manifest_sha256": "", "client_saved_confirmed": True}):
            response = self.client.post(url, headers=headers, json=payload)
            self.assertEqual((response.status_code, response.json()["code"]), (400, "INVALID_MANIFEST_SHA256"))
        digest = self.bound("tte1", self.runner.artifact_manifest, run_id)["manifest_sha256"]
        saved_string = self.client.post(url, headers=headers, json={"manifest_sha256": digest, "client_saved_confirmed": "true"})
        self.assertEqual((saved_string.status_code, saved_string.json()["code"]), (422, "HANDBACK_CLIENT_SAVE_NOT_CONFIRMED"))
        null_note = self.client.post(url, headers=headers, json={"manifest_sha256": digest, "client_saved_confirmed": True, "client_note": None})
        self.assertEqual((null_note.status_code, null_note.json()["code"]), (400, "INVALID_CLIENT_NOTE"))
        self.assertIn("[INVALID_MANIFEST_SHA256]", self.mcp("tte1", "acknowledge_tte_handback", {"run_id": run_id, "manifest_sha256": "", "client_saved_confirmed": True}, error=True))

    def test_legacy_get_run_includes_handback_full_and_compact(self):
        run_id, path = self.make_run()
        full = self.mcp("tte1", "get_tte_run", {"run_id": run_id})
        self.assertEqual(full["handback_state"], "pending_ack")
        self.assertEqual(len(full["manifest_sha256"]), 64)
        self.assertEqual(full["artifact_count"], 2)
        status = self.runner._status(path)
        status["synthetic_padding"] = "x" * 35000
        self.runner._write_status(path, status)
        compact = self.mcp("tte1", "get_tte_run", {"run_id": run_id})
        self.assertTrue(compact["truncated"])
        self.assertEqual(compact["handback_state"], "pending_ack")
        self.assertEqual(len(compact["manifest_sha256"]), 64)
        self.assertEqual(compact["artifact_count"], 2)
        self.assertIsNone(compact["handback_ack"])
        manifest = self.bound("tte1", self.runner.artifact_manifest, run_id)
        self.bound("tte1", self.runner.acknowledge_handback, run_id, manifest_sha256=manifest["manifest_sha256"], client_saved_confirmed=True)
        acked = self.mcp("tte1", "get_tte_run", {"run_id": run_id})
        self.assertEqual(acked["handback_state"], "acked")
        self.assertEqual(acked["handback_ack"]["manifest_sha256"], manifest["manifest_sha256"])
        html_page = self.client.get(f"/runs/{run_id}", headers=self.headers("tte1"))
        self.assertEqual(html_page.status_code, 200)
        self.assertIn("回传收妥状态", html_page.text)
        self.assertIn("acked", html_page.text)

    def test_export_snapshot_remains_self_consistent_during_atomic_replacement(self):
        versions = []
        for i in range(12):
            payload = {"ipd_used": False, "version": i, "padding": chr(65 + i) * (18000 + i)}
            raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
            versions.append(raw)
        run_id, _ = self.make_run(name="benchmark_result.json", data=versions[0])
        by_hash = {hashlib.sha256(raw).hexdigest(): raw for raw in versions}
        barrier = threading.Barrier(2)
        errors = []

        def writer():
            try:
                barrier.wait()
                for i in range(48):
                    self.bound("tte1", self.runner.record_benchmark_artifact, run_id, {"ipd_used": False, "version": i % 12, "padding": chr(65 + i % 12) * (18000 + i % 12)})
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=writer)
        thread.start()
        try:
            barrier.wait()
            for _ in range(32):
                part = self.mcp("tte1", "export_tte_artifact", {"run_id": run_id, "artifact_name": "benchmark_result.json", "mode": "base64_chunk", "offset": 16000, "limit": 16000})
                raw = by_hash.get(part["sha256"])
                self.assertIsNotNone(raw, part)
                self.assertEqual(part["size_bytes"], len(raw))
                self.assertEqual(base64.b64decode(part["data"]), raw[16000:32000])
                self.assertEqual(part["next_offset"], 16000 + len(raw[16000:32000]))
                self.assertEqual(part["eof"], part["next_offset"] >= len(raw))
        finally:
            thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_directory_mtime_slides_after_benchmark_and_ack_baseline(self):
        run_id, path = self.make_run()
        old = time.time() - 3600
        os.utime(path, (old, old))
        self.bound("tte1", self.runner.record_benchmark_artifact, run_id, {"ipd_used": False, "synthetic_diagnostic": "aggregate"})
        self.assertGreater(path.stat().st_mtime, old)
        os.utime(path, (old, old))
        manifest = self.bound("tte1", self.runner.artifact_manifest, run_id)
        self.bound("tte1", self.runner.acknowledge_handback, run_id, manifest_sha256=manifest["manifest_sha256"], client_saved_confirmed=True)
        self.assertGreater(path.stat().st_mtime, old)
        self.assertEqual(RETENTION_SECONDS, 7 * 24 * 60 * 60)


if __name__ == "__main__":
    unittest.main()
