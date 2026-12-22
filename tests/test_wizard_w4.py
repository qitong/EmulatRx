"""SYN-W4-01..03: synthetic L4/S3 wizard, fail-closed output and rollback."""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_preview.dualmode_views import workbench_home_view
from emulatrx_preview.tte_runner import TTERunner
from emulatrx_preview.wizard_longitudinal import execute_wizard_longitudinal, execute_wizard_misclassification

ROOT = Path(__file__).resolve().parents[1]
L4 = json.loads((ROOT / "examples/tte_ltmle_v1.json").read_text())
S3 = json.loads((ROOT / "examples/tte_misclassification_v1.json").read_text())


class WizardW4(unittest.TestCase):
    def test_syn_w4_01_l4_s3_artifacts_and_manifest(self):
        l4 = copy.deepcopy(L4)
        l4["positivity_gate"]["min_effective_sample_size"] = 15
        s3 = copy.deepcopy(S3)
        s3["mc_iterations"] = 1000
        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp) / "runs")
            result = execute_wizard_longitudinal({"protocol": l4, "cases": 1500}, runner, "ltmle")
            self.assertEqual((result["gate_status"], result["exit_code"]), ("passed", 0))
            self.assertIn("gformula_vs_ltmle_contrast", result["diagnostics"])
            self.assertIn("<svg", result["curve_svg"])
            self.assertTrue(any("eic_ci_95" in row for row in result["estimates"].values()))
            s3_result = execute_wizard_misclassification({"protocol": s3}, runner)
            self.assertEqual((s3_result["gate_status"], s3_result["exit_code"]), ("passed", 0))
            self.assertIn("<svg", s3_result["qba_svg"])
            self.assertIn("RR_total_95_si", s3_result["pba_interval"])
            run_dir = runner._path(s3_result["run_id"])
            self.assertIn("outcome-misclassification-qba", (run_dir / "clinician_executive_dossier.html").read_text())
            manifest = json.loads((run_dir / "run_manifest.json").read_text())
            for name, digest in manifest["output_sha256"].items():
                self.assertEqual(hashlib.sha256((run_dir / name).read_bytes()).hexdigest(), digest)
            static_protocol = json.loads((ROOT / "examples/tte_preview_v1.json").read_text())
            upstream_id = runner.start(static_protocol, cases=500, seed=42, bootstrap_iterations=20)["run_id"]
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                upstream = runner.get(upstream_id)
                if upstream["state"] in ("completed", "blocked", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(upstream["gate_status"], "passed")
            upstream_dir = runner._path(upstream_id)
            before = hashlib.sha256((upstream_dir / "clinician_executive_dossier.html").read_bytes()).hexdigest()
            linked = copy.deepcopy(s3)
            linked.pop("observed_risks")
            linked.pop("effective_sample_sizes")
            attached = execute_wizard_misclassification({"protocol": linked, "upstream_run_id": upstream_id}, runner)
            self.assertEqual(attached["gate_status"], "passed")
            self.assertEqual(attached["upstream_report_url"], f"/runs/{upstream_id}/executive-dossier")
            after = hashlib.sha256((upstream_dir / "clinician_executive_dossier.html").read_bytes()).hexdigest()
            self.assertNotEqual(before, after)
            self.assertIn("misclassification_qba.svg", runner.artifacts(upstream_id))
            upstream_manifest = runner.artifact_manifest(upstream_id)
            self.assertEqual(next(a["sha256"] for a in upstream_manifest["artifacts"] if a["name"] == "clinician_executive_dossier.html"), after)

    def test_syn_w4_02_03_http_validation_isolation_and_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "web").write_text("w" * 40)
            (root / "mcp").write_text("m" * 40)
            env = {"EMULATRX_RUNS_DIR": str(root / "runs"), "EMULATRX_WEB_PASSWORD_FILE": str(root / "web"),
                   "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp"), "EMULATRX_ALLOWED_HOSTS": "testserver",
                   "EMULATRX_CODE_COMMIT": "c" * 40, "EMULATRX_CODE_DIRTY": "false"}
            auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
            with mock.patch.dict(os.environ, env):
                from emulatrx_preview import app
                service = importlib.reload(app)
                with TestClient(service.app) as client:
                    lurl = "/api/v1/tte/wizard-longitudinal/ltmle/run-synthetic"
                    surl = "/api/v1/tte/wizard-misclassification/run-synthetic"
                    missing_l4 = copy.deepcopy(L4)
                    missing_l4.pop("positivity_gate")
                    response = client.post(lurl, headers=auth, json={"protocol": missing_l4})
                    self.assertEqual((response.status_code, response.json()["code"]), (422, "MISSING_PRESPECIFIED_CUMULATIVE_IPW_BOUND"))
                    for key in ("pba_priors", "min_compatible_draw_fraction"):
                        bad = copy.deepcopy(S3)
                        bad.pop(key)
                        self.assertEqual(client.post(surl, headers=auth, json={"protocol": bad}).status_code, 422)
                    for url, protocol in ((lurl, L4), (surl, S3)):
                        self.assertEqual(client.post(url, headers=auth, json={"project_mode": "user_cohort", "protocol": protocol}).status_code, 403)
                        self.assertEqual(client.post(url, headers=auth, json={"protocol": {**protocol, "raw_records": []}}).status_code, 422)
                    self.assertEqual(list((root / "runs").rglob("status.json")), [])
                    for key, url, protocol in (("EMULATRX_ENABLE_WIZARD_LONGITUDINAL", lurl, L4),
                                               ("EMULATRX_ENABLE_LTMLE", lurl, L4),
                                               ("EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA", surl, S3)):
                        with mock.patch.dict(os.environ, {key: "0"}):
                            self.assertEqual(client.post(url, headers=auth, json={"protocol": protocol}).status_code, 503)
                    self.assertEqual(list((root / "runs").rglob("status.json")), [])
                    from tests.test_outcome_misclassification_qba import PBALimitDiagnostics1221
                    with mock.patch("emulatrx_tte.misclassification_qba._draw_priors", return_value=PBALimitDiagnostics1221.draws(4)):
                        blocked = client.post(surl, headers=auth, json={"protocol": PBALimitDiagnostics1221.protocol()})
                    self.assertEqual(blocked.status_code, 409)
                    self.assertEqual(blocked.json()["error_code"], "INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT")
                    self.assertIsNone(blocked.json()["pba_interval"])

    def test_syn_w4_02_blocked_l4_and_two_s3_reasons(self):
        from tests.test_outcome_misclassification_qba import PBALimitDiagnostics1221
        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp) / "runs")
            p = copy.deepcopy(L4)
            p["positivity_gate"]["max_cumulative_ipw"] = 1.01
            blocked = execute_wizard_longitudinal({"protocol": p, "cases": 500}, runner, "ltmle")
            self.assertEqual((blocked["gate_status"], blocked["exit_code"]), ("blocked", 3))
            self.assertIsNone(blocked["estimates"])
            self.assertIsNone(blocked["curve_svg"])
            self.assertEqual(blocked["benchmark_badges"], ["disabled"] * 3)
            for n, code in ((0, "INSUFFICIENT_COMPATIBLE_PBA_DRAWS"),
                            (4, "INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT")):
                s3 = PBALimitDiagnostics1221.protocol()
                with mock.patch("emulatrx_tte.misclassification_qba._draw_priors", return_value=PBALimitDiagnostics1221.draws(n)):
                    result = execute_wizard_misclassification({"protocol": s3}, runner)
                self.assertEqual((result["gate_status"], result["exit_code"], result["error_code"]), ("blocked", 3, code))
                self.assertIsNone(result["pba_interval"])
                self.assertIsNone(result["qba_svg"])
                self.assertNotIn("misclassification_qba.json", runner.artifacts(result["run_id"]))

    def test_syn_w4_01_ui_has_explicit_empty_inputs(self):
        page = workbench_home_view()
        self.assertIn('id="btn-sim-design-ltmle"', page)
        self.assertIn('id="l4-max-ipw" type="number" min="0" step="any" value=""', page)
        self.assertIn('id="w4-min-compatible" type="number" min="0" max="1" step="any" value=""', page)
        self.assertIn('id="w4-pba-priors"', page)
        self.assertIn("分歧不能唯一归因", page)
        self.assertNotIn("{w4_s3_drawer_html}", page)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed for the wizard visibility check")
    def test_syn_w4_03_l4_form_hides_on_every_mode_exit(self):
        script = r'''
const fs=require('fs'),vm=require('vm');
const visible={};
const context={
  STATE:{mode:'simulated_cohort',simDesignMode:'ltmle',currentStep:3,longitudinalResult:null},
  BOOT:{wizard_ccw_enabled:true,wizard_longitudinal_enabled:true},
  document:{getElementById:id=>({classList:{toggle:(name,hidden)=>{if(name==='hidden')visible[id]=!hidden;}}})},
  goStep:()=>{},invalidateDownstream:()=>{},syncCcwPanelsVisibility:()=>{},switchSimDesignMode:()=>{},
  isCcwActive:()=>false,setStep4Locked:()=>{},setStep5Enabled:()=>{},
  renderStudyTimeline:()=>{},renderSummaryChips:()=>{},preflightFreshPassed:()=>false
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),context);
vm.runInContext('syncCcwPanelsVisibility()',context);
if(!visible['l4-config'])throw Error('L4 form hidden in L4 mode');
for(const [mode,design] of [['simulated_cohort','static'],['simulated_cohort','grace_period_ccw'],['user_cohort','ltmle']]){
  context.STATE.mode=mode;context.STATE.simDesignMode=design;
  vm.runInContext('syncCcwPanelsVisibility()',context);
  if(visible['l4-config'])throw Error('L4 form leaked into '+mode+'/'+design);
}
'''
        result = subprocess.run(["node", "-e", script, str(ROOT / "emulatrx_preview/wizard_longitudinal_ui.js")],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
