"""SYN-WIZ-01..04: read-only synthetic comparison and wizard guardrails."""

from __future__ import annotations

import copy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from emulatrx_tte._common import ContractError, json_bytes
from emulatrx_tte.design_freeze import frozen_digest, sha256_json
from emulatrx_tte.scenario_compare import BANNER, PROVENANCE_WARNING, compare_frozen_run_dirs, compare_frozen_runs
from emulatrx_tte.protocol import validate_protocol_dict
from emulatrx_preview.tte_runner import TTERunner


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8"))


class ScenarioCompareWizardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runner = TTERunner(self.root / "runs")

    def fixture(self, number: int, *, retained: int, ess: int, seed: int = 42,
                sparse: bool = False, mode: str = "synthetic_only") -> Path:
        run_id = f"{number:032x}"
        run = self.runner.root / run_id
        (run / "cohort").mkdir(parents=True)
        (run / "cohort" / "cohort.csv").write_text(
            "synthetic_case_id,treatment_idx\nSYN-000001,0\nSYN-000002,1\n", encoding="utf-8")
        protocol = copy.deepcopy(PROTOCOL)
        protocol["protocol_id"] = f"SYN-DESIGN-{number}"
        declarations = {"target_trial_selection_rationale": "合成教学",
                        "target_trial_itt": "ITT", "target_trial_pp": "PP",
                        "emulated_trial_itt": "ITT", "emulated_trial_pp": "PP"}
        diagnostics = {"gate_status": "passed", "eligible_rows": retained,
                       "arm_counts": {"control": 4 if sparse else retained // 2,
                                      "treated": retained - (4 if sparse else retained // 2)},
                       "ess_diagnostics": {"by_arm": {"control": {"ess": ess / 2},
                                                          "treated": {"ess": ess / 2}}},
                       "max_abs_smd_weighted": 0.07}
        candidate = {"design_id": "SYN-PAIR", "normalized_protocol": protocol,
                     "design_declarations": declarations, "kind": "static", "seed": seed,
                     "cases": 100, "diagnostics": diagnostics}
        receipt = {"schema_version": "emulatrx-design-freeze-v1", **candidate,
                   "frozen_protocol_sha256": frozen_digest(protocol, declarations),
                   "normalized_protocol_sha256": sha256_json(protocol),
                   "preflight_id": sha256_json(candidate), "preflight_diagnostics": diagnostics,
                   "human_confirmed": True}
        # The receipt's preflight hash covers the diagnostics but no outcome estimates.
        receipt.pop("diagnostics")
        (run / "frozen_design.json").write_text(json.dumps(receipt), encoding="utf-8")
        (run / "status.json").write_text(json.dumps({"run_id": run_id, "kind": "synthetic_tte",
            "project_mode": mode, "state": "completed", "seed": seed, "case_count": 100,
            "frozen_protocol_sha256": receipt["frozen_protocol_sha256"]}), encoding="utf-8")
        return run

    def test_syn_wiz_01_diagnostic_only_80_70_and_60_42(self):
        a = self.fixture(1, retained=80, ess=60)
        b = self.fixture(2, retained=70, ess=42)
        result = compare_frozen_run_dirs(a, b)
        self.assertEqual((result["delta_retained_n"], result["delta_ess"]), (-10, -18))
        self.assertEqual((result["design_a"]["retained_n"], result["design_b"]["retained_n"]), (80, 70))
        self.assertTrue(result["field_diff"])
        self.assertTrue(result["directly_comparable"])
        self.assertEqual(result["warning"], BANNER)
        self.assertNotIn("effect", json.dumps(result).lower())
        self.assertNotIn("winner", json.dumps(result).lower())
        self.assertEqual(compare_frozen_runs(self.runner, a.name, b.name), result)
        self.assertEqual(self.runner.compare_frozen_designs(a.name, b.name), result)
        from jsonschema import validate
        validate(result, json.loads((ROOT / "schemas" / "tte-scenario-compare-v1.schema.json").read_text()))
        cli = subprocess.run([sys.executable, "-m", "emulatrx_tte", "compare-frozen-designs",
                              "--run-a", str(a), "--run-b", str(b)],
                             cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertEqual(json.loads(cli.stdout), result)
        from emulatrx_tte.mcp_server import register_scenario_compare_tool
        class FakeMcp:
            def tool(self, **_kwargs):
                return lambda fn: setattr(self, "compare", fn) or fn
        server = FakeMcp()
        register_scenario_compare_tool(server, self.runner)
        self.assertEqual(server.compare(a.name, b.name), result)

    def test_syn_wiz_02_provenance_and_complementary_mask(self):
        a = self.fixture(3, retained=80, ess=60, sparse=True)
        b = self.fixture(4, retained=70, ess=42, seed=43)
        result = compare_frozen_run_dirs(a, b)
        self.assertEqual(result["provenance_warning"], PROVENANCE_WARNING)
        self.assertFalse(result["directly_comparable"])
        self.assertIsNone(result["design_a"]["retained_n"])
        self.assertIsNone(result["design_a"]["ess"])
        self.assertIsNone(result["delta_retained_n"])
        self.assertIsNone(result["delta_ess"])

    def test_syn_wiz_01_real_frozen_run_copies(self):
        from emulatrx_preview.design_freeze import preflight, freeze, run_frozen
        from tests.test_design_freeze import DECLARATIONS, STATIC
        checked = preflight(self.runner, {"design_id": "SYN-WIZ-REAL", "protocol": copy.deepcopy(STATIC),
                                          "design_declarations": copy.deepcopy(DECLARATIONS), "seed": 42, "cases": 500})
        self.assertEqual(checked["gate_status"], "passed")
        frozen = freeze(self.runner, {"preflight_id": checked["preflight_id"], "human_confirmed": True})
        runs = [run_frozen(self.runner, {"design_id": frozen["design_id"],
                 "frozen_protocol_sha256": frozen["frozen_protocol_sha256"], "bootstrap_iterations": 20})
                for _ in range(2)]
        for run in runs:
            for _ in range(180):
                if self.runner.get(run["run_id"])["state"] in ("completed", "blocked", "failed"):
                    break
                time.sleep(0.25)
            else:
                self.fail("Frozen synthetic run did not finish")
        result = compare_frozen_runs(self.runner, runs[0]["run_id"], runs[1]["run_id"])
        self.assertTrue(result["directly_comparable"])
        self.assertEqual(result["field_diff"], [])
        self.assertEqual(result["delta_retained_n"], 0)

    def test_syn_wiz_03_reject_draft_tamper_non_syn_and_non_synthetic(self):
        a = self.fixture(5, retained=80, ess=60)
        b = self.fixture(6, retained=70, ess=42)
        receipt_path = a / "frozen_design.json"
        original = receipt_path.read_text()
        receipt = json.loads(original)
        receipt["human_confirmed"] = False
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ContractError, "DESIGN_NOT_FROZEN"):
            compare_frozen_run_dirs(a, b)
        receipt_path.write_text(original)
        receipt = json.loads(original)
        receipt["frozen_protocol_sha256"] = "0" * 64
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ContractError, "DESIGN_STORE_INVALID"):
            compare_frozen_run_dirs(a, b)
        receipt_path.write_text(original)
        receipt = json.loads(original)
        receipt["preflight_diagnostics"]["eligible_rows"] = 999
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ContractError, "DESIGN_STORE_INVALID"):
            compare_frozen_run_dirs(a, b)
        receipt_path.write_text(original)
        receipt_path.rename(a / "draft_receipt.json")
        with self.assertRaisesRegex(ContractError, "DESIGN_NOT_FROZEN"):
            compare_frozen_run_dirs(a, b)
        (a / "draft_receipt.json").rename(receipt_path)
        (a / "cohort" / "cohort.csv").write_text("synthetic_case_id\nPAT-1\n")
        with self.assertRaisesRegex(ContractError, "SCENARIO_COMPARE_SYNTHETIC_ONLY"):
            compare_frozen_run_dirs(a, b)
        status_path = a / "status.json"
        status = json.loads(status_path.read_text())
        status["project_mode"] = "user_cohort"
        status_path.write_text(json.dumps(status))
        before = sorted(str(p) for p in self.runner.root.rglob("*"))
        with self.assertRaisesRegex(ContractError, "SCENARIO_COMPARE_SYNTHETIC_ONLY"):
            compare_frozen_runs(self.runner, a.name, b.name)
        self.assertEqual(before, sorted(str(p) for p in self.runner.root.rglob("*")))

    def test_syn_wiz_04_rollback_before_lookup_and_s2_protocol_guards(self):
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_SCENARIO_COMPARE": "0"}):
            with self.assertRaisesRegex(ContractError, "SCENARIO_COMPARE_DISABLED"):
                compare_frozen_runs(mock.Mock(), "bad", "bad")
            cli = subprocess.run([sys.executable, "-m", "emulatrx_tte", "compare-frozen-designs",
                                  "--run-a", str(self.root / "missing-a"), "--run-b", str(self.root / "missing-b")],
                                 cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(cli.returncode, 2)
            self.assertIn("SCENARIO_COMPARE_DISABLED", cli.stderr)
        raw = copy.deepcopy(PROTOCOL)
        raw["covariates"] = [{"name": "marker", "type": "binary", "assessed_day_offset": 0}]
        raw["prespecified_subgroups"] = [{"variable": "marker", "label": "Marker", "kind": "binary", "time_offset": 1}]
        with self.assertRaisesRegex(ContractError, "POST_TIME_ZERO_SUBGROUP"):
            validate_protocol_dict(raw)
        raw["prespecified_subgroups"] = [{"variable": "marker", "label": "Marker", "kind": "binary"}] * 4
        with self.assertRaisesRegex(ContractError, "TOO_MANY_SUBGROUPS"):
            validate_protocol_dict(raw)

    def test_syn_wiz_03_rest_csrf_and_flags(self):
        from starlette.testclient import TestClient
        web = self.root / "web"
        agent = self.root / "agent"
        web.write_text("w" * 40)
        agent.write_text("a" * 40)
        with mock.patch.dict(os.environ, {"EMULATRX_WEB_PASSWORD_FILE": str(web),
                "EMULATRX_MCP_TOKEN_FILE": str(agent), "EMULATRX_RUNS_DIR": str(self.runner.root),
                "EMULATRX_ALLOWED_HOSTS": "testserver"}):
            from emulatrx_preview import app
            importlib.reload(app)
            with mock.patch.object(app, "runner", self.runner), TestClient(app.inner) as client:
                payload = {"run_id_a": "bad", "run_id_b": "bad"}
                for origin in ("null", "https://evil.example"):
                    response = client.post("/api/v1/tte/designs/compare", json=payload, headers={"Origin": origin})
                    self.assertEqual(response.status_code, 403)
                    self.assertEqual(response.json()["error_code"], "ORIGIN_MISMATCH")
                    response = client.post("/api/v1/tte/wizard-subgroup-hte", json={"run_id": "bad"},
                                           headers={"Origin": origin})
                    self.assertEqual(response.status_code, 403)
                    self.assertEqual(response.json()["error_code"], "ORIGIN_MISMATCH")
                with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_SCENARIO_COMPARE": "0"}):
                    response = client.post("/api/v1/tte/designs/compare", json=payload)
                    self.assertEqual(response.status_code, 503)
                with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_SUBGROUP_HTE": "0"}):
                    response = client.post("/api/v1/tte/wizard-subgroup-hte", json={"run_id": "bad"})
                    self.assertEqual(response.status_code, 503)
                with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA": "0"}):
                    response = client.post("/api/v1/tte/exposure-misclassification-qba", json={"protocol": {}})
                    self.assertEqual(response.status_code, 503)
                response = client.post("/api/v1/tte/designs/compare", json={**payload, "data_mode": "user_cohort"})
                self.assertEqual(response.status_code, 403)
                before = sorted(str(p) for p in self.runner.root.rglob("*"))
                response = client.post("/api/v1/tte/wizard-subgroup-hte", json={"run_id": "bad", "data_mode": "user_cohort"})
                self.assertEqual(response.status_code, 403)
                self.assertEqual(before, sorted(str(p) for p in self.runner.root.rglob("*")))
                a = self.fixture(101, retained=80, ess=60)
                b = self.fixture(102, retained=70, ess=42)
                response = client.post("/api/v1/tte/designs/compare", json={"run_id_a": a.name, "run_id_b": b.name})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["delta_retained_n"], -10)

    def test_syn_wiz_01_web_s2_matches_cli_json_and_s4_svg(self):
        from starlette.testclient import TestClient
        from tests.test_subgroup_hte import _protocol, _cohort
        from emulatrx_tte.subgroup_hte import subgroup_hte_command
        web = self.root / "web"
        agent = self.root / "agent"
        web.write_text("w" * 40)
        agent.write_text("a" * 40)
        run = self.runner.root / ("a" * 32)
        (run / "screen").mkdir(parents=True)
        protocol = _protocol()
        (run / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
        cohort = run / "screen" / "eligible_cohort.csv"
        _cohort(200).to_csv(cohort, index=False)
        (run / "status.json").write_text(json.dumps({"run_id": run.name, "kind": "synthetic_tte",
            "project_mode": "synthetic_only", "state": "completed", "gate_status": "passed",
            "seed": 42, "bootstrap_iterations": 20}), encoding="utf-8")
        subgroup_hte_command(run / "protocol.json", cohort, self.root / "cli-s2", seed=42,
                             bootstrap_iterations=20, data_mode="synthetic_only")
        cli_bytes = (self.root / "cli-s2" / "subgroup_hte.json").read_bytes()
        with mock.patch.dict(os.environ, {"EMULATRX_WEB_PASSWORD_FILE": str(web),
                "EMULATRX_MCP_TOKEN_FILE": str(agent), "EMULATRX_RUNS_DIR": str(self.runner.root),
                "EMULATRX_ALLOWED_HOSTS": "testserver"}):
            from emulatrx_preview import app
            importlib.reload(app)
            with mock.patch.object(app, "runner", self.runner), TestClient(app.inner) as client:
                response = client.post("/api/v1/tte/wizard-subgroup-hte", json={"run_id": run.name,
                    "bootstrap_iterations": 20, "seed": 42, "data_mode": "synthetic_only"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(json_bytes(response.json()["result"]), cli_bytes)
                self.assertIn("<svg", response.json()["svg"])
                s4 = json.loads((ROOT / "examples" / "tte_exposure_misclassification_v1.json").read_text())
                s4["mc_iterations"] = 1000
                response = client.post("/api/v1/tte/exposure-misclassification-qba", json={"protocol": s4})
                self.assertEqual(response.status_code, 200, response.text)
                s4_run = self.runner.root / response.json()["run_id"]
                self.assertTrue((s4_run / "exposure_misclassification_qba.svg").is_file())

    def test_syn_wiz_02_hidden_drawers_preserve_gate_alert_nodes(self):
        from emulatrx_preview.dualmode_views import workbench_home_view
        view = workbench_home_view(scenario_compare_enabled=False,
                                   subgroup_hte_enabled=False, exposure_misclass_enabled=False)
        self.assertNotIn('id="step5-s2-drawer"', view)
        self.assertNotIn('id="step5-s4-drawer"', view)
        self.assertNotIn('id="step5-ab-drawer"', view)
        enabled = workbench_home_view()
        self.assertIn('id="step5-s4-drawer"', enabled)
        self.assertIn('id="s4-status" role="status">不可用', enabled)
        self.assertIn('id="preflight-gate"', enabled)
        script = (ROOT / "emulatrx_preview" / "wizard_scenario_ui.js").read_text()
        self.assertNotIn("scenarioEl('preflight-gate')", script)
        self.assertNotIn("scenarioEl('bm-results-host')", script)
