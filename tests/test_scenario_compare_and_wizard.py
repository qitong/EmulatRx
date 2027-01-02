"""SYN-WIZ-01..04: read-only synthetic comparison and wizard guardrails."""

from __future__ import annotations

import copy
import base64
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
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
        for side in ("design_a", "design_b"):
            self.assertTrue(math.isfinite(result[side]["ess"]))
            self.assertTrue(math.isfinite(result[side]["max_abs_smd"]))
        self.assertTrue(math.isfinite(result["delta_ess"]))

    def test_syn_wiz_03_verified_diagnostic_fallback_sparse_and_symlinks(self):
        a = self.fixture(31, retained=80, ess=60)
        b = self.fixture(32, retained=70, ess=42)
        receipt_path = a / "frozen_design.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["preflight_diagnostics"]["ess_diagnostics"] = None
        receipt["preflight_diagnostics"]["max_abs_smd_weighted"] = None
        candidate = {key: receipt[key] for key in ("design_id", "normalized_protocol", "design_declarations", "kind", "seed", "cases")}
        candidate["diagnostics"] = receipt["preflight_diagnostics"]
        receipt["preflight_id"] = sha256_json(candidate)
        receipt_path.write_text(json.dumps(receipt))
        diagnostics = a / "diagnostics"
        diagnostics.mkdir()
        summary_path = diagnostics / "diagnostics_summary.json"
        manifest_path = diagnostics / "run_manifest.json"
        summary = {"ess_diagnostics": {"by_arm": {"control": {"ess": 30}, "treated": {"ess": 30}}},
                   "max_abs_smd_weighted": 0.08, "retained_arm_counts": {"control": 40, "treated": 40},
                   "estimates": {"outcome_effect": 999}}
        def publish():
            raw = json.dumps(summary).encode()
            summary_path.write_bytes(raw)
            manifest_path.write_text(json.dumps({"normalized_protocol_sha256": receipt["normalized_protocol_sha256"],
                "output_sha256": {"diagnostics_summary.json": hashlib.sha256(raw).hexdigest()}}))
        publish()
        result = compare_frozen_run_dirs(a, b)
        self.assertEqual(result["design_a"]["ess"], 60)
        self.assertEqual(result["design_a"]["max_abs_smd"], 0.08)
        self.assertNotIn("999", json.dumps(result))
        summary["retained_arm_counts"]["control"] = 4
        publish()
        masked = compare_frozen_run_dirs(a, b)
        self.assertIsNone(masked["design_a"]["retained_n"])
        self.assertIsNone(masked["design_a"]["ess"])
        self.assertIsNone(masked["delta_ess"])
        summary_path.write_text("{}")
        with self.assertRaisesRegex(ContractError, "DESIGN_STORE_INVALID"):
            compare_frozen_run_dirs(a, b)
        publish()
        manifest = json.loads(manifest_path.read_text())
        manifest["normalized_protocol_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ContractError, "DESIGN_STORE_INVALID"):
            compare_frozen_run_dirs(a, b)
        publish()
        manifest = json.loads(manifest_path.read_text())
        manifest["output_sha256"] = ["invalid"]
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ContractError, "DESIGN_STORE_INVALID"):
            compare_frozen_run_dirs(a, b)
        publish()
        diagnostics.rename(a / "diagnostics-real")
        diagnostics.symlink_to(a / "diagnostics-real", target_is_directory=True)
        with self.assertRaisesRegex(ContractError, "DESIGN_STORE_INVALID"):
            compare_frozen_run_dirs(a, b)

    def test_syn_wiz_03_cohort_symlink_and_shared_compare_lock(self):
        a = self.fixture(33, retained=80, ess=60)
        b = self.fixture(34, retained=70, ess=42)
        original_lock = self.runner._tenant_lock
        held = []
        @contextmanager
        def tracking_lock(ns, *, shared=False, **kwargs):
            self.assertTrue(shared)
            with original_lock(ns, shared=shared, **kwargs):
                held.append(True)
                try:
                    yield
                finally:
                    held.pop()
        from emulatrx_tte import scenario_compare
        original_load = scenario_compare._load_run
        def tracked_load(*args, **kwargs):
            self.assertTrue(held)
            return original_load(*args, **kwargs)
        with mock.patch.object(self.runner, "_tenant_lock", tracking_lock), mock.patch.object(scenario_compare, "_load_run", tracked_load):
            self.assertEqual(compare_frozen_runs(self.runner, a.name, b.name)["delta_ess"], -18)
        (a / "cohort").rename(a / "cohort-real")
        (a / "cohort").symlink_to(a / "cohort-real", target_is_directory=True)
        with self.assertRaisesRegex(ContractError, "DESIGN_STORE_INVALID"):
            compare_frozen_run_dirs(a, b)
        with self.assertRaises(ContractError):
            compare_frozen_runs(self.runner, a.name, b.name)
        (a / "cohort").unlink()
        a.rename(self.runner.root / "run-real")
        a.symlink_to(self.runner.root / "run-real", target_is_directory=True)
        with self.assertRaises(ContractError):
            compare_frozen_run_dirs(a, b)
        with self.assertRaises(ContractError):
            compare_frozen_runs(self.runner, a.name, b.name)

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
                original_lock = self.runner._tenant_lock
                original_analyze = app.analyze_subgroup_hte
                held = []
                @contextmanager
                def tracking_lock(ns, *, shared=False, **kwargs):
                    self.assertTrue(shared)
                    with original_lock(ns, shared=shared, **kwargs):
                        held.append(True)
                        try:
                            yield
                        finally:
                            held.pop()
                def tracked_analyze(*args, **kwargs):
                    self.assertTrue(held)
                    return original_analyze(*args, **kwargs)
                with mock.patch.object(self.runner, "_tenant_lock", tracking_lock), mock.patch.object(app, "analyze_subgroup_hte", tracked_analyze):
                    response = client.post("/api/v1/tte/wizard-subgroup-hte", json={"run_id": run.name,
                        "bootstrap_iterations": 20, "seed": 42, "data_mode": "synthetic_only"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(json_bytes(response.json()["result"]), cli_bytes)
                self.assertIn("<svg", response.json()["svg"])
                status_path = run / "status.json"
                run_status = json.loads(status_path.read_text())
                run_status["bootstrap_iterations"] = None
                status_path.write_text(json.dumps(run_status))
                with mock.patch.object(app, "analyze_subgroup_hte", return_value=response.json()["result"]) as analyze:
                    fallback = client.post("/api/v1/tte/wizard-subgroup-hte", json={"run_id": run.name})
                self.assertEqual(fallback.status_code, 200, fallback.text)
                self.assertEqual(analyze.call_args.kwargs["bootstrap_iterations"], 100)
                too_many = client.post("/api/v1/tte/wizard-subgroup-hte", json={"run_id": run.name,
                    "bootstrap_iterations": 301})
                self.assertEqual(too_many.status_code, 422)
                (run / "protocol.json").rename(run / "protocol-missing.json")
                missing = client.post("/api/v1/tte/wizard-subgroup-hte", json={"run_id": run.name})
                self.assertEqual(missing.status_code, 404)
                self.assertEqual(missing.json()["error_code"], "RUN_NOT_FOUND")
                s4 = json.loads((ROOT / "examples" / "tte_exposure_misclassification_v1.json").read_text())
                s4["mc_iterations"] = 1000
                response = client.post("/api/v1/tte/exposure-misclassification-qba", json={"protocol": s4})
                self.assertEqual(response.status_code, 200, response.text)
                s4_run = self.runner.root / response.json()["run_id"]
                self.assertTrue((s4_run / "exposure_misclassification_qba.svg").is_file())

    def test_syn_wiz_01_s4_real_drawer_payload_to_authenticated_rest(self):
        from starlette.testclient import TestClient
        s4 = json.loads((ROOT / "examples" / "tte_exposure_misclassification_v1.json").read_text())
        s4["mc_iterations"] = 1000
        node_script = r"""
const fs = require('fs'), vm = require('vm');
const protocol = JSON.parse(process.argv[1]), behavior = process.argv[2];
const nodes = {
  's4-status': { textContent: '' },
  's4-output': { children: [], replaceChildren() { this.children = []; },
                 append(child) { this.children.push(child); }, prepend(child) { this.children.unshift(child); } },
  's4-protocol': { value: JSON.stringify(protocol) },
};
let payload;
const sandbox = {
  STATE: { mode: 'simulated_cohort' },
  BOOT: { exposure_misclass_enabled: true },
  document: { getElementById: id => nodes[id] || null,
              createElement: tag => ({ tag, style: {}, textContent: '', alt: '', src: '' }) },
  fetch: async (_url, request) => {
    payload = JSON.parse(request.body);
    if (behavior === 'race') sandbox.STATE.mode = 'user_cohort';
    return { ok: behavior !== 'blocked', status: behavior === 'blocked' ? 409 : 200,
      json: async () => behavior === 'blocked'
        ? { gate_status: 'blocked', diagnostics: { gate_failures: [{ code: 'S4_GATE' }] } }
        : { gate_status: 'passed', run_id: 'a'.repeat(32), diagnostics: { gate_status: 'passed' } } };
  },
};
vm.runInNewContext(fs.readFileSync('emulatrx_preview/wizard_scenario_ui.js', 'utf8'), sandbox);
sandbox.runWizardS4().then(() => console.log(JSON.stringify({
  payload, status: nodes['s4-status'].textContent, children: nodes['s4-output'].children.length
}))).catch(error => { console.error(error); process.exitCode = 1; });
"""
        def drawer(behavior):
            result = subprocess.run(["node", "-e", node_script, json.dumps(s4), behavior], cwd=ROOT,
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        actual = drawer("passed")
        self.assertEqual(set(actual["payload"]), {"protocol"})
        self.assertEqual(actual["payload"]["protocol"]["data_mode"], "synthetic_only")
        blocked = drawer("blocked")
        self.assertEqual(blocked["children"], 1)
        self.assertIn("门禁", blocked["status"])
        race = drawer("race")
        self.assertEqual(race["children"], 0)
        web = self.root / "web"
        agent = self.root / "agent"
        web.write_text("w" * 40)
        agent.write_text("a" * 40)
        auth = "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()
        with mock.patch.dict(os.environ, {"EMULATRX_WEB_PASSWORD_FILE": str(web),
                "EMULATRX_MCP_TOKEN_FILE": str(agent), "EMULATRX_RUNS_DIR": str(self.runner.root),
                "EMULATRX_ALLOWED_HOSTS": "testserver"}):
            from emulatrx_preview import app
            importlib.reload(app)
            with mock.patch.object(app, "runner", self.runner), TestClient(app.app) as client:
                response = client.post("/api/v1/tte/exposure-misclassification-qba",
                                       json=actual["payload"], headers={"Authorization": auth})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["gate_status"], "passed")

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

    def test_syn_wiz_02_s2_ab_mode_race_and_ab_table_header(self):
        script = r"""
const fs = require('fs'), vm = require('vm');
const make = tag => ({ tag, children: [], textContent: '', style: {},
  append(...items) { this.children.push(...items); },
  prepend(item) { this.children.unshift(item); },
  replaceChildren() { this.children = []; },
  setAttribute() {} });
const nodes = {};
for (const id of ['s2-status', 's2-output', 's2-run-id', 's2-bootstrap',
                  'ab-status', 'ab-output', 'ab-run-a', 'ab-run-b']) nodes[id] = make(id);
nodes['s2-run-id'].value = 'a'.repeat(32);
nodes['s2-bootstrap'].value = '20';
nodes['ab-run-a'].value = 'a'.repeat(32);
nodes['ab-run-b'].value = 'b'.repeat(32);
let race = true;
const result = { svg: '<svg/>', result: {}, warning: '只展示预检',
  design_a: {}, design_b: {}, field_diff: [], delta_retained_n: 0, delta_ess: 0 };
const sandbox = { STATE: { mode: 'simulated_cohort' },
  BOOT: { subgroup_hte_enabled: true, scenario_compare_enabled: true },
  document: { getElementById: id => nodes[id] || null, createElement: make },
  fetch: async () => {
    if (race) sandbox.STATE.mode = 'user_cohort';
    return { ok: true, status: 200, json: async () => result };
  } };
vm.runInNewContext(fs.readFileSync('emulatrx_preview/wizard_scenario_ui.js', 'utf8'), sandbox);
(async () => {
  await sandbox.runWizardS2();
  const s2Children = nodes['s2-output'].children.length;
  sandbox.STATE.mode = 'simulated_cohort';
  await sandbox.runWizardAB();
  const abChildren = nodes['ab-output'].children.length;
  race = false;
  sandbox.STATE.mode = 'simulated_cohort';
  await sandbox.runWizardAB();
  const table = nodes['ab-output'].children.find(item => item.tag === 'table');
  console.log(JSON.stringify({ s2Children, abChildren,
    header: table.children.find(item => item.tag === 'thead').children[0].children.map(item => item.textContent) }));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        run = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual((result["s2Children"], result["abChildren"]), (0, 0))
        self.assertEqual(result["header"], ["指标", "设计 A", "设计 B"])
