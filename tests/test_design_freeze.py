"""SYN-DESIGN-01..03: service-owned preflight, freeze, amendment and timeline."""

import concurrent.futures
import base64
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_tte._common import ContractError
from emulatrx_tte.design_freeze import timeline_svg, validate_design
from emulatrx_preview.design_freeze import freeze, preflight, run_frozen
from emulatrx_preview.tte_runner import TTERunner
from emulatrx_preview.isolation_guard import verify_volume_blank_or_synthetic


ROOT = Path(__file__).resolve().parents[1]
STATIC = json.loads((ROOT / "examples/tte_preview_v1.json").read_text(encoding="utf-8"))
CCW = json.loads((ROOT / "examples/tte_grace_period_ccw_v1.json").read_text(encoding="utf-8"))
DECLARATIONS = {
    "target_trial_selection_rationale": "研究者选择假想目标试验用于合成教学，未对标注册 RCT。",
    "target_trial_itt": "目标试验 ITT 比较随机分配两策略后的全部受试者。",
    "target_trial_pp": "目标试验 PP 比较持续遵循所分配策略的受试者。",
    "emulated_trial_itt": "模拟 ITT 从时间零点按初始策略分组。",
    "emulated_trial_pp": "模拟 PP 按持续遵循策略估计。",
    "lookback_window_days": [-30, 0],
    "washout_window_days": [-30, -1],
    "eligibility_window_days": [-7, 0],
}


class DesignFreezeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runner = TTERunner(Path(self.tmp.name) / "runs")

    def _preflight(self, protocol=None, declarations=None, *, design_id="SYN-DESIGN-01", cases=500):
        return preflight(self.runner, {"design_id": design_id, "protocol": copy.deepcopy(protocol or STATIC),
                                       "design_declarations": copy.deepcopy(declarations or DECLARATIONS),
                                       "cases": cases, "seed": 42})

    def _wait(self, run_id):
        for _ in range(180):
            status = self.runner.get(run_id)
            if status["state"] in ("completed", "blocked", "failed"):
                return status
            time.sleep(0.25)
        self.fail("frozen synthetic run did not finish")

    def test_missing_design_declarations_and_postbaseline_eligibility_leave_no_freeze(self):
        with self.assertRaises(ContractError) as absent:
            preflight(self.runner, {"design_id": "SYN-DESIGN-01", "protocol": STATIC, "seed": 42, "cases": 500})
        self.assertEqual(absent.exception.extra["fields"],
                         [f"design_declarations.{name}" for name in (
                             "target_trial_selection_rationale", "target_trial_itt", "target_trial_pp",
                             "emulated_trial_itt", "emulated_trial_pp")])
        for field in ("target_trial_selection_rationale", "target_trial_itt", "target_trial_pp",
                      "emulated_trial_itt", "emulated_trial_pp"):
            with self.subTest(field=field):
                declarations = dict(DECLARATIONS)
                del declarations[field]
                with self.assertRaises(ContractError) as found:
                    self._preflight(declarations=declarations)
                self.assertEqual(found.exception.code, "MISSING_DESIGN_DECLARATION")
                self.assertIn(f"design_declarations.{field}", found.exception.extra["fields"])
        bad = copy.deepcopy(STATIC)
        bad["eligibility"]["inclusion_criteria"][0]["assessed_day_offset"] = 30
        with self.assertRaises(ContractError) as found:
            self._preflight(protocol=bad)
        self.assertEqual(found.exception.code, "POST_TIME_ZERO_ELIGIBILITY")
        self.assertFalse((self.runner.root / "_design_freeze").exists())
        self.assertFalse(list(self.runner.root.glob("[0-9a-f]" * 32)))

    def test_concurrent_first_effect_requests_share_immutable_version_and_amendment(self):
        checked = self._preflight()
        self.assertEqual(checked["gate_status"], "passed")
        with self.assertRaises(ContractError) as found:
            freeze(self.runner, {"preflight_id": checked["preflight_id"], "human_confirmed": False})
        self.assertEqual(found.exception.code, "HUMAN_CONFIRMATION_REQUIRED")
        frozen = freeze(self.runner, {"preflight_id": checked["preflight_id"], "human_confirmed": True})
        self.assertEqual(frozen["version"], 1)
        self.assertFalse(frozen["post_hoc_amendment"])
        request = {"design_id": frozen["design_id"], "frozen_protocol_sha256": frozen["frozen_protocol_sha256"],
                   "bootstrap_iterations": 20}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            starts = list(pool.map(lambda _: run_frozen(self.runner, request), range(2)))
        self.assertNotEqual(starts[0]["run_id"], starts[1]["run_id"])
        svg_digests = []
        for started in starts:
            status = self._wait(started["run_id"])
            self.assertEqual(status["state"], "completed")
            self.assertEqual(status["frozen_protocol_sha256"], frozen["frozen_protocol_sha256"])
            run_dir = self.runner.root / started["run_id"]
            receipt = json.loads((run_dir / "frozen_design.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["frozen_protocol_sha256"], frozen["frozen_protocol_sha256"])
            self.assertEqual(hashlib.sha256((run_dir / "normalized_protocol.json").read_bytes()).hexdigest(),
                             receipt["normalized_protocol_sha256"])
            for name in ("protocol_document.md", "clinician_executive_dossier.html"):
                body = (run_dir / name).read_text(encoding="utf-8")
                self.assertIn(frozen["frozen_protocol_sha256"], body)
                self.assertIn(DECLARATIONS["target_trial_selection_rationale"], body)
            manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["frozen_protocol_sha256"], frozen["frozen_protocol_sha256"])
            self.assertEqual(self.runner.artifact_manifest(started["run_id"])["frozen_protocol_sha256"],
                             frozen["frozen_protocol_sha256"])
            self.assertEqual(manifest["output_sha256"]["time_zero.svg"],
                             hashlib.sha256((run_dir / "time_zero.svg").read_bytes()).hexdigest())
            svg_digests.append(manifest["output_sha256"]["time_zero.svg"])
            self.runner.record_benchmark_artifact(started["run_id"], {
                "ipd_used": False, "status": "not_benchmarked",
                "negative_control": {"status": "not_requested"},
            })  # NCO atomic refresh path
            after = (run_dir / "clinician_executive_dossier.html").read_text(encoding="utf-8")
            self.assertIn(frozen["frozen_protocol_sha256"], after)
            self.assertIn("post_hoc_amendment: false", after)
        self.assertEqual(svg_digests[0], svg_digests[1])

        changed = copy.deepcopy(STATIC)
        changed["eligibility"]["inclusion_criteria"][0]["value"] = -0.9
        new_preflight = self._preflight(changed)
        self.assertEqual(new_preflight["gate_status"], "passed")
        amended = freeze(self.runner, {"preflight_id": new_preflight["preflight_id"], "human_confirmed": True})
        self.assertEqual(amended["version"], 2)
        self.assertTrue(amended["post_hoc_amendment"])
        self.assertTrue(any("eligibility.inclusion_criteria" in row["field"] for row in amended["field_diff"]))
        self.assertNotEqual(amended["frozen_protocol_sha256"], frozen["frozen_protocol_sha256"])
        self.assertEqual(self.runner.get(starts[0]["run_id"])["frozen_protocol_sha256"], frozen["frozen_protocol_sha256"])
        self.runner.record_benchmark_artifact(starts[0]["run_id"], {
            "ipd_used": False, "status": "not_benchmarked",
            "negative_control": {"status": "not_requested", "refresh": "after_amendment"},
        })
        old_report = (self.runner.root / starts[0]["run_id"] / "clinician_executive_dossier.html").read_text(encoding="utf-8")
        self.assertIn(frozen["frozen_protocol_sha256"], old_report)
        self.assertNotIn(amended["frozen_protocol_sha256"], old_report)
        verify_volume_blank_or_synthetic(self.runner.root)
        injected = self.runner.root / "_design_freeze" / "unexpected.json"
        injected.write_text('{"patient_id":"not-a-design-receipt"}', encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "SYNTHETIC_VOLUME_CONTAMINATION"):
            verify_volume_blank_or_synthetic(self.runner.root)
        injected.unlink()

    def test_ccw_grace_and_hypothetical_no_grace_svg_are_deterministic(self):
        ccw = copy.deepcopy(CCW)
        ccw["grace_period_spec"].update({"grace_period_days": 14, "period_length_days": 2,
                                         "max_followup_days": 180, "evaluation_horizons_days": [30, 90, 180]})
        # Explicitly choose permissive method-demo gates for this sparse, fixed SYN fixture.
        ccw["diagnostic_gates"].update({"max_pre_truncation_weight": 500.0,
                                        "max_stabilized_weight": 500.0, "min_ess_ratio": 0.05})
        checked = self._preflight(ccw, design_id="SYN-DESIGN-CCW", cases=800)
        self.assertEqual(checked["gate_status"], "passed")
        frozen = freeze(self.runner, {"preflight_id": checked["preflight_id"], "human_confirmed": True})
        started = run_frozen(self.runner, {"design_id": frozen["design_id"],
                                          "frozen_protocol_sha256": frozen["frozen_protocol_sha256"],
                                          "bootstrap_iterations": 20})
        self.assertEqual(started["state"], "completed")
        run_dir = self.runner.root / started["run_id"]
        for name in ("protocol_document.md", "clinician_executive_dossier.html", "run_manifest.json"):
            self.assertIn(frozen["frozen_protocol_sha256"], (run_dir / name).read_text(encoding="utf-8"))
        self.assertEqual(self.runner.artifact_manifest(started["run_id"])["frozen_protocol_sha256"],
                         frozen["frozen_protocol_sha256"])
        svg = (run_dir / "time_zero.svg").read_bytes()
        self.assertIn(b"[0, 14]", svg)
        self.assertIn("入组标准".encode(), svg)
        self.assertIn("随访起点".encode(), svg)
        self.assertIn("治疗分配".encode(), svg)
        static, declarations, _ = validate_design(STATIC, DECLARATIONS)
        no_grace = timeline_svg(static, declarations).encode("utf-8")
        self.assertNotIn("宽限期".encode(), no_grace)
        self.assertIn("假想目标试验（未对标既有注册 RCT）".encode(), no_grace)
        with mock.patch.dict(os.environ, {"TZ": "Pacific/Honolulu"}):
            self.assertEqual(no_grace, timeline_svg(static, declarations).encode("utf-8"))
        with mock.patch.dict(os.environ, {"TZ": "Asia/Shanghai"}):
            self.assertEqual(no_grace, timeline_svg(static, declarations).encode("utf-8"))

    def test_rest_missing_field_is_422_and_mcp_registers_freeze_tools(self):
        web = Path(self.tmp.name) / "web"
        agent = Path(self.tmp.name) / "agent"
        web.write_text("w" * 40)
        agent.write_text("a" * 40)
        with mock.patch.dict(os.environ, {
            "EMULATRX_RUNS_DIR": str(Path(self.tmp.name) / "service-runs"),
            "EMULATRX_WEB_PASSWORD_FILE": str(web),
            "EMULATRX_MCP_TOKEN_FILE": str(agent),
            "EMULATRX_ALLOWED_HOSTS": "testserver",
        }):
            from emulatrx_preview import app
            service = importlib.reload(app)
            auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
            with TestClient(service.app) as client:
                declarations = dict(DECLARATIONS)
                del declarations["target_trial_pp"]
                response = client.post("/api/v1/tte/designs/preflight", headers=auth, json={
                    "design_id": "SYN-REST", "protocol": STATIC, "design_declarations": declarations,
                })
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error_code"], "MISSING_DESIGN_DECLARATION")
                self.assertIn("design_declarations.target_trial_pp", response.json()["fields"])
                rpc = client.post("/mcp", headers={"Authorization": "Bearer " + "a" * 40,
                                                   "Accept": "application/json, text/event-stream"},
                                  json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                self.assertEqual(rpc.status_code, 200)
                for name in ("diagnose_synthetic_design_preflight", "freeze_synthetic_design",
                             "run_frozen_synthetic_design"):
                    self.assertIn(name, rpc.text)


if __name__ == "__main__":
    unittest.main()
