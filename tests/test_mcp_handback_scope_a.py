"""Offline, synthetic-only contract tests for MCP handback scope A."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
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
        # Existing quota truncates oldest protected objects; this red-light baseline is intentionally unchanged.
        oldest_id, oldest_path = self.make_run(state="running", name=None)
        first_session = self.runner._sessions_parent("tte1") / ("a" * 32)
        first_session.mkdir()
        old = time.time() - 1000
        os.utime(oldest_path, (old, old))
        os.utime(first_session, (old, old))
        for _ in range(100):
            self.make_run()
        for i in range(60):
            (self.runner._sessions_parent("tte1") / f"{i:032x}").mkdir()
        self.runner.cleanup()
        self.assertFalse(oldest_path.exists())
        self.assertFalse(first_session.exists())
        self.assertEqual(RETENTION_SECONDS, 86400)

    def test_four_hour_boundary_keeps_pending_ack_contract_ready(self):
        run_id, path = self.make_run()
        t0 = time.time()
        with mock.patch("emulatrx_preview.tte_runner.time.time", return_value=t0 + 4 * 3600 + 60):
            self.runner.cleanup()
            state = self.mcp("tte1", "get_tte_run_status", {"run_id": run_id})
            self.assertTrue(path.exists())
            self.assertEqual(RETENTION_SECONDS, 24 * 60 * 60)
            self.assertEqual(state["handback_state"], "pending_ack")
            self.assertEqual(len(state["manifest_sha256"]), 64)
            self.assertGreater(state["total_artifact_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
