"""SYN-PERF-01: exact CI shard accounting and deterministic synthetic outputs."""

import copy
import base64
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_tte._common import ContractError
from emulatrx_preview.tte_runner import TTERunner
from scripts import tte_ci_shards


ROOT = Path(__file__).resolve().parents[1]


class SyntheticPerfBudget(unittest.TestCase):
    def _assert_wrapup_timeout(self, delayed_stage):
        protocol = json.loads((ROOT / "examples/tte_preview_v1.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "web").write_text("w" * 40)
            (root / "mcp").write_text("m" * 40)
            env = {"EMULATRX_RUNS_DIR": str(root / "runs"),
                   "EMULATRX_WEB_PASSWORD_FILE": str(root / "web"),
                   "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp"),
                   "EMULATRX_ALLOWED_HOSTS": "testserver",
                   "EMULATRX_MAX_CONCURRENT_RUNS": "1",
                   "EMULATRX_SLOT_WAIT_SECONDS": "0"}
            auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app
                service = importlib.reload(app)
                runner = service.runner
                real_command = runner._command
                real_publish = runner._publish_synthetic_report
                real_write_status = runner._write_status
                deadlines = []
                stage_entered = threading.Event()
                finish_stage = threading.Event()

                def capture_command(command, deadline, subprocess_env, permitted=(0,), cancel_event=None):
                    if not deadlines:
                        deadlines.append(deadline)
                    return real_command(command, deadline, subprocess_env, permitted, cancel_event)

                def delayed_publish(path, status):
                    real_publish(path, status)
                    if delayed_stage == "report":
                        stage_entered.set()
                        if not finish_stage.wait(30):
                            raise AssertionError("report release was not signaled")

                def delayed_status(path, status):
                    if delayed_stage == "terminal_status" and status.get("kind") == "synthetic_tte" and status.get("state") == "completed":
                        stage_entered.set()
                        if not finish_stage.wait(30):
                            raise AssertionError("terminal status release was not signaled")
                    return real_write_status(path, status)

                with TestClient(service.app) as client:
                    with mock.patch("emulatrx_preview.tte_runner.RUN_TIMEOUT_SECONDS", 12.0), \
                         mock.patch.object(runner, "_command", side_effect=capture_command), \
                         mock.patch.object(runner, "_publish_synthetic_report", side_effect=delayed_publish), \
                         mock.patch.object(runner, "_write_status", side_effect=delayed_status):
                        started = runner.start(protocol, cases=100, seed=42, bootstrap_iterations=20)
                        run_id = started["run_id"]
                        run_dir = runner._path(run_id)
                        try:
                            self.assertTrue(stage_entered.wait(20), "run did not reach the delayed publish stage")
                            self.assertTrue(deadlines)
                            self.assertTrue((run_dir / "report.html").is_file())
                            if delayed_stage == "report":
                                self.assertEqual(client.get(f"/runs/{run_id}/report", headers=auth).status_code, 409)
                            time.sleep(max(0, deadlines[0] + .25 - time.monotonic()))
                            if delayed_stage == "report":
                                with self.assertRaises(ContractError) as occupied:
                                    runner.start(protocol, cases=100, seed=43, bootstrap_iterations=20)
                                self.assertEqual(occupied.exception.code, "BUSY")
                            else:
                                self.assertFalse(runner._slot.acquire(blocking=False), "slot released during terminal write")
                        finally:
                            finish_stage.set()
                        end = time.monotonic() + 10
                        while time.monotonic() < end:
                            terminal = runner.get(run_id)
                            if terminal["state"] in ("completed", "blocked", "failed"):
                                break
                            time.sleep(.05)
                        else:
                            self.fail("delayed synthetic run did not reach a terminal state")
                    self.assertEqual((terminal["state"], terminal.get("error_code"), terminal["stage"]),
                                     ("failed", "RUN_TIMEOUT", "timed_out"))
                    self.assertTrue(terminal["finished_utc"])
                    self.assertEqual([path.name for path in run_dir.iterdir()], ["status.json"])
                    self.assertEqual(client.get(f"/runs/{run_id}/report", headers=auth).status_code, 409)
                    self.assertEqual(client.get("/healthz").status_code, 200)
                    end = time.monotonic() + 5
                    slot_released = False
                    while time.monotonic() < end:
                        if runner._slot.acquire(blocking=False):
                            slot_released = True
                            break
                        time.sleep(.01)
                    self.assertTrue(slot_released, "slot remained occupied after timeout")
                    runner._slot.release()
                    next_run = runner.start(protocol, cases=100, seed=42, bootstrap_iterations=20)
                    end = time.monotonic() + 90
                    while time.monotonic() < end:
                        normal = runner.get(next_run["run_id"])
                        if normal["state"] in ("completed", "blocked", "failed"):
                            break
                        time.sleep(.05)
                    self.assertEqual(normal["state"], "completed")
                    normal_dir = runner._path(next_run["run_id"])
                    self.assertTrue((normal_dir / "run_manifest.json").is_file())
                    self.assertEqual(client.get(f"/runs/{next_run['run_id']}/report", headers=auth).status_code, 200)
                    self.assertEqual(client.get("/healthz").status_code, 200)

    def test_deadline_during_report_publish_cleans_terminal_artifacts(self):
        self._assert_wrapup_timeout("report")

    def test_deadline_during_terminal_status_write_cleans_terminal_artifacts(self):
        self._assert_wrapup_timeout("terminal_status")

    def test_cancel_timeout_release_slot_and_next_healthy_run(self):
        protocol = json.loads((ROOT / "examples/tte_preview_v1.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "web").write_text("w" * 40)
            (root / "mcp").write_text("m" * 40)
            env = {"EMULATRX_RUNS_DIR": str(root / "runs"),
                   "EMULATRX_WEB_PASSWORD_FILE": str(root / "web"),
                   "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp"),
                   "EMULATRX_ALLOWED_HOSTS": "testserver",
                   "EMULATRX_MAX_CONCURRENT_RUNS": "1",
                   "EMULATRX_SLOT_WAIT_SECONDS": "0"}
            auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app
                service = importlib.reload(app)
                runner = service.runner
                original_command = runner._command
                command_started = threading.Event()

                def slow_command(command, deadline, subprocess_env, permitted=(0,), cancel_event=None):
                    command_started.set()
                    return original_command([sys.executable, "-c", "import time; time.sleep(20)"],
                                            deadline, subprocess_env, permitted, cancel_event)

                def wait_terminal(run_id):
                    end = time.monotonic() + 10
                    while time.monotonic() < end:
                        result = runner.get(run_id)
                        if result["state"] == "failed":
                            return result
                        time.sleep(.05)
                    self.fail("synthetic run did not reach a terminal state")

                with TestClient(service.app) as client:
                    with mock.patch.object(runner, "_command", side_effect=slow_command):
                        started = runner.start(protocol, cases=100, seed=42, bootstrap_iterations=20)
                        self.assertTrue(command_started.wait(5))
                        with self.assertRaises(ContractError) as occupied:
                            runner.start(protocol, cases=100, seed=43, bootstrap_iterations=20)
                        self.assertEqual(occupied.exception.code, "BUSY")
                        run_id = started["run_id"]
                        run_dir = runner._path(run_id)
                        (run_dir / "partial.txt").write_text("unfinished")
                        response = client.post(f"/api/dual-runs/{run_id}/cancel", headers=auth)
                        self.assertEqual(response.status_code, 202)
                        cancelled = wait_terminal(run_id)
                        self.assertEqual((cancelled["error_code"], cancelled["stage"]),
                                         ("RUN_CANCELLED", "cancelled"))
                        self.assertTrue(cancelled["finished_utc"])
                        self.assertEqual([p.name for p in run_dir.iterdir()], ["status.json"])
                        self.assertEqual(client.get("/healthz").status_code, 200)
                        with mock.patch("emulatrx_preview.tte_runner.RUN_TIMEOUT_SECONDS", 2.0):
                            command_started.clear()
                            started = runner.start(protocol, cases=100, seed=42, bootstrap_iterations=20)
                            self.assertTrue(command_started.wait(5))
                            with self.assertRaises(ContractError) as occupied:
                                runner.start(protocol, cases=100, seed=43, bootstrap_iterations=20)
                            self.assertEqual(occupied.exception.code, "BUSY")
                            timed_out = wait_terminal(started["run_id"])
                        self.assertEqual((timed_out["error_code"], timed_out["stage"]),
                                         ("RUN_TIMEOUT", "timed_out"))
                        self.assertEqual([p.name for p in runner._path(started["run_id"]).iterdir()], ["status.json"])
                        self.assertEqual(client.get("/healthz").status_code, 200)
                    next_run = runner.start(protocol, cases=100, seed=42, bootstrap_iterations=20)
                    end = time.monotonic() + 90
                    while time.monotonic() < end:
                        normal = runner.get(next_run["run_id"])
                        if normal["state"] in ("completed", "blocked", "failed"):
                            break
                        time.sleep(.1)
                    self.assertEqual(normal["state"], "completed")
                    normal_dir = runner._path(next_run["run_id"])
                    self.assertTrue((normal_dir / "run_manifest.json").is_file())
                    self.assertTrue((normal_dir / "clinician_executive_dossier.html").is_file())
                    manifest = json.loads((normal_dir / "run_manifest.json").read_text(encoding="utf-8"))
                    self.assertTrue(manifest["output_sha256"])
                    self.assertEqual(client.get(f"/runs/{next_run['run_id']}/report", headers=auth).status_code, 200)
                    self.assertEqual(client.get("/healthz").status_code, 200)

    def test_shard_receipts_fail_closed_on_missing_duplicate_and_missing_shard(self):
        ids = ["tests.fake.Test.test_" + str(i) for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inventory = root / "inventory.json"
            tte_ci_shards.write_json(inventory, {"head": "h", "test_ids": ids, "shard_count": 4})
            def receipt(shard):
                assigned = tte_ci_shards.assigned(ids, shard)
                tte_ci_shards.write_json(root / f"shard-{shard}.json", {
                    "head": "h", "shard": shard, "expected_ids": assigned,
                    "executed_ids": assigned, "tests_run": len(assigned),
                    "failures": 0, "errors": 0, "seconds": 1, "passed": True,
                })
            for shard in range(4):
                receipt(shard)
            tte_ci_shards.verify(inventory, root, root / "report.json")
            target = root / "shard-0.json"
            row = json.loads(target.read_text())
            removed = row["executed_ids"].pop()
            tte_ci_shards.write_json(target, row)
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                tte_ci_shards.verify(inventory, root, root / "report.json")
            row["executed_ids"].extend([removed, removed])
            tte_ci_shards.write_json(target, row)
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                tte_ci_shards.verify(inventory, root, root / "report.json")
            receipt(0)
            (root / "shard-3.json").unlink()
            with self.assertRaisesRegex(ValueError, "exactly one receipt"):
                tte_ci_shards.verify(inventory, root, root / "report.json")

    def test_fixed_seed_l2_l3_l4_s3_json_svg_bytes(self):
        examples = ROOT / "examples"
        def protocol(name):
            return json.loads((examples / name).read_text(encoding="utf-8"))
        l2 = protocol("tte_sequential_v1.json")
        l3 = protocol("tte_gformula_v1.json")
        l3["mc_size"] = 2000
        l3["bootstrap_iterations"] = 40
        l4 = protocol("tte_ltmle_v1.json")
        l4["positivity_gate"]["min_effective_sample_size"] = 15
        s3 = protocol("tte_misclassification_v1.json")
        s3["mc_iterations"] = 1000
        cases = [
            ("l2", lambda runner: runner.run_sequential_synthetic(copy.deepcopy(l2), seed=42, cases=500),
             ("sequential_estimates.json", "sequential_cif_comparison.svg")),
            ("l3", lambda runner: runner.run_gformula_synthetic(copy.deepcopy(l3), seed=42, cases=500),
             ("gformula_estimates.json", "gformula_cif_curves.svg")),
            ("l4", lambda runner: runner.run_ltmle_synthetic(copy.deepcopy(l4), seed=42, cases=1500),
             ("ltmle_estimates.json", "ltmle_vs_gformula_cif.svg")),
            ("s3", lambda runner: runner.run_outcome_misclassification_qba(copy.deepcopy(s3)),
             ("misclassification_qba.json", "misclassification_qba.svg")),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp) / "runs")
            for label, run, names in cases:
                with self.subTest(label=label):
                    first = run(runner)
                    second = run(runner)
                    self.assertEqual((first["gate_status"], second["gate_status"]), ("passed", "passed"))
                    paths = [runner._path(status["run_id"]) for status in (first, second)]
                    for name in names:
                        self.assertEqual((paths[0] / name).read_bytes(), (paths[1] / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
