"""SYN-S3-01..03: synthetic-only outcome misclassification acceptance."""
from __future__ import annotations

import copy
import hashlib
import html
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import base64
import importlib
import subprocess
import sys
import time

from starlette.testclient import TestClient

import numpy as np
from jsonschema import Draft202012Validator

from emulatrx_tte._common import ContractError, GateBlockedError, json_bytes
from emulatrx_tte.misclassification_qba import (
    MIN_COMPATIBLE_DRAWS_FLOOR, _correct, _draw_priors, _prior_mean,
    analyze_misclassification, render_misclassification_report, render_qba_svg,
    run_misclassification_qba, validate_misclassification_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "examples/tte_misclassification_v1.json").read_text())
SCHEMA = json.loads((ROOT / "schemas/tte-misclassification-v1.schema.json").read_text())


class OutcomeMisclassificationQBAAcceptance(unittest.TestCase):
    def test_syn_s3_01_qba_inversion_beta_tails_and_coverage(self):
        p = copy.deepcopy(EXAMPLE)
        true_p1, true_p0 = 0.16, 0.10
        se1, se0, sp1, sp0 = 0.90, 0.85, 0.96, 0.93
        n = 200000
        rng = np.random.default_rng(8101)
        p["observed_risks"] = {
            "treated": float(rng.binomial(n, true_p1*se1+(1-true_p1)*(1-sp1))/n),
            "control": float(rng.binomial(n, true_p0*se0+(1-true_p0)*(1-sp0))/n),
        }
        p["qba_grid"] = {"se_treated": [se1], "se_control": [se0], "sp_treated": [sp1], "sp_control": [sp0]}
        cell = analyze_misclassification(p)["qba_grid"][0]
        self.assertLessEqual(abs(cell["corrected_p1"]-true_p1), 0.015)
        self.assertLessEqual(abs(cell["corrected_p0"]-true_p0), 0.015)

        # A valid beta prior may draw Se+Sp<=1; rejection belongs to runtime.
        p = copy.deepcopy(EXAMPLE)
        broad = {"family": "beta", "alpha": 4, "beta": 2}
        p["pba_priors"] = dict.fromkeys(("se_treated", "se_control", "sp_treated", "sp_control"), broad)
        p["arm_correlation_mode"] = "non_differential"
        p.pop("rho_se"); p.pop("rho_sp")
        p["min_compatible_draw_fraction"] = 0.001
        outcome = analyze_misclassification(p)
        self.assertGreater(outcome["pba"]["diagnostics"]["discarded_noninformative_draws"], 0)

        # Prior-predictive calibration: draw true misclassification parameters,
        # simulate an aggregate observed cohort, then re-run the analysis.
        prior_se = {"family": "trapezoidal", "min": 0.85, "mode_low": 0.88, "mode_high": 0.93, "max": 0.97}
        prior_sp = {"family": "trapezoidal", "min": 0.96, "mode_low": 0.97, "mode_high": 0.98, "max": 0.99}
        widths = {}
        independent_widths = []
        for mode in ("non_differential", "correlated_differential"):
            p = copy.deepcopy(EXAMPLE)
            p["pba_priors"] = {"se_treated": prior_se, "se_control": prior_se, "sp_treated": prior_sp, "sp_control": prior_sp}
            p["arm_correlation_mode"] = mode
            if mode == "non_differential":
                p.pop("rho_se"); p.pop("rho_sp")
            p["mc_iterations"] = 1000
            p["effective_sample_sizes"] = {"treated": 3000, "control": 3000}
            p["min_compatible_draw_fraction"] = 0.8
            cover_log_rr = cover_rd = 0
            width = []
            generating_rng = np.random.default_rng(8102)
            true_draws = _draw_priors(p, generating_rng, 200)
            for repeat in range(200):
                p1o = true_p1*true_draws["se_treated"][repeat] + (1-true_p1)*(1-true_draws["sp_treated"][repeat])
                p0o = true_p0*true_draws["se_control"][repeat] + (1-true_p0)*(1-true_draws["sp_control"][repeat])
                p["observed_risks"] = {
                    "treated": float(generating_rng.binomial(3000, p1o)/3000),
                    "control": float(generating_rng.binomial(3000, p0o)/3000),
                }
                p["seed"] = repeat + 10000
                result = analyze_misclassification(p)["pba"]
                lo, hi = result["RR_total_95_si"]
                cover_log_rr += np.log(lo) <= np.log(true_p1/true_p0) <= np.log(hi)
                lo, hi = result["RD_total_95_si"]
                cover_rd += lo <= true_p1-true_p0 <= hi
                width.append(hi-lo)
                if mode == "correlated_differential":
                    independent = copy.deepcopy(p)
                    independent["arm_correlation_mode"] = "independent_differential"
                    independent.pop("rho_se"); independent.pop("rho_sp")
                    i_lo, i_hi = analyze_misclassification(independent)["pba"]["RD_total_95_si"]
                    independent_widths.append(i_hi-i_lo)
            self.assertTrue(0.900 <= cover_log_rr/200 <= 0.990, (mode, "logRR", cover_log_rr))
            self.assertTrue(0.900 <= cover_rd/200 <= 0.990, (mode, "RD", cover_rd))
            widths[mode] = float(np.mean(width))
        self.assertGreater(float(np.mean(independent_widths)), widths["correlated_differential"]*1.05)

    def test_syn_s3_02_static_vs_runtime_and_upstream(self):
        def reject_static(mutator):
            p = copy.deepcopy(EXAMPLE)
            mutator(p)
            with self.assertRaises(ContractError) as cm:
                validate_misclassification_protocol(p)
            self.assertEqual(cm.exception.exit_code, 2)

        reject_static(lambda p: p.pop("pba_priors"))
        reject_static(lambda p: p.pop("min_compatible_draw_fraction"))
        reject_static(lambda p: p.pop("rho_se"))
        reject_static(lambda p: p["qba_grid"]["se_treated"].append(0.01))
        reject_static(lambda p: p["pba_priors"].update(se_treated={"family": "beta", "alpha": 1, "beta": 99}))
        narrow_high = float(np.nextafter(0.6, 1.0))
        narrow = {"family": "trapezoidal", "min": 0.6, "mode_low": 0.6,
                  "mode_high": narrow_high, "max": narrow_high}
        self.assertAlmostEqual(_prior_mean(narrow), 0.6, places=12)
        p = copy.deepcopy(EXAMPLE)
        p["pba_priors"] = dict.fromkeys(("se_treated", "se_control", "sp_treated", "sp_control"), narrow)
        validate_misclassification_protocol(p)
        p = copy.deepcopy(EXAMPLE)
        p["qba_grid"]["sp_control"] = [0.89, 0.96]
        cell = next(c for c in analyze_misclassification(p)["qba_grid"] if c["sp_control"] == 0.89)
        self.assertEqual(cell["status"], "INCOMPATIBLE_WITH_OBSERVED_RISK")
        self.assertIsNone(cell["corrected_rr"])
        self.assertIsNone(cell["corrected_rd"])
        p = copy.deepcopy(EXAMPLE)
        p["min_compatible_draw_fraction"] = 1
        with self.assertRaises(GateBlockedError) as cm:
            analyze_misclassification(p)
        self.assertEqual(cm.exception.code, "INSUFFICIENT_COMPATIBLE_PBA_DRAWS")
        self.assertNotIn("RR_total_95_si", cm.exception.diagnostics)
        self.assertNotIn("total_error_simulation_interval_95", cm.exception.diagnostics)
        with tempfile.TemporaryDirectory() as tmp:
            proto = Path(tmp) / "protocol.json"
            proto.write_bytes(json_bytes(EXAMPLE))
            out = Path(tmp) / "output"
            with self.assertRaises(GateBlockedError) as cm:
                run_misclassification_qba(proto, out, upstream_status={"data_mode": "synthetic_only", "gate_status": "blocked"})
            self.assertEqual(cm.exception.code, "UPSTREAM_GATE_BLOCKED")
            self.assertFalse(out.exists())

    def test_syn_s3_03_determinism_leak_rejection_and_switch(self):
        result1 = analyze_misclassification(copy.deepcopy(EXAMPLE))
        result2 = analyze_misclassification(copy.deepcopy(EXAMPLE))
        self.assertEqual(hashlib.sha256(json_bytes(result1)).digest(), hashlib.sha256(json_bytes(result2)).digest())
        svg1, svg2 = render_qba_svg(result1), render_qba_svg(result2)
        self.assertEqual(hashlib.sha256(svg1.encode()).digest(), hashlib.sha256(svg2.encode()).digest())
        self.assertNotRegex(json_bytes(result1).decode()+svg1, r"(?:SYN|SIM)-")
        self.assertNotRegex(svg1, r"(?:fill|stroke)=\"(?!#[0-9a-fA-F]{6})")
        p = copy.deepcopy(EXAMPLE)
        p["extra"] = {"nested": {"rows": [{"id": "SYN-S3-SECRET"}]}}
        with self.assertRaises(ContractError) as cm:
            analyze_misclassification(p)
        self.assertEqual(cm.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
        with patch.dict(os.environ, {"EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA": "0"}):
            with self.assertRaises(ContractError) as cm:
                analyze_misclassification(EXAMPLE)
            self.assertEqual(cm.exception.code, "OUTCOME_MISCLASSIFICATION_QBA_DISABLED")

    def test_syn_s3_cli_and_http_mcp_scope_a(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proto = root / "protocol.json"
            proto.write_bytes(json_bytes(EXAMPLE))
            valid = subprocess.run([sys.executable, "-m", "emulatrx_tte", "validate-misclassification-protocol", "--protocol", str(proto)],
                                   cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            out = root / "cli-output"
            run = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-misclassification-qba", "--protocol", str(proto), "--out", str(out)],
                                 cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue((out / "misclassification_qba.svg").is_file())
            aggregate_estimates = root / "aggregate-estimates.json"
            aggregate_diagnostics = root / "aggregate-diagnostics.json"
            aggregate_estimates.write_bytes(json_bytes({"source_mode": "synthetic_only", "arm_cif_summaries": {
                "treated_arm": {"role": "active", "horizons": {"365": {"horizon_day": 365, "cif_primary": 0.15}}},
                "control_arm": {"role": "control", "horizons": {"365": {"horizon_day": 365, "cif_primary": 0.10}}}}}))
            aggregate_diagnostics.write_bytes(json_bytes({"gate_status": "passed", "ess_diagnostics": {"by_arm": {
                "treated_arm": {"ess": 2000}, "control_arm": {"ess": 2000}}}}))
            partial = copy.deepcopy(EXAMPLE)
            partial.pop("observed_risks"); partial.pop("effective_sample_sizes")
            proto.write_bytes(json_bytes(partial))
            aggregate_out = root / "aggregate-bound"
            aggregate_cli = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-misclassification-qba", "--protocol", str(proto),
                                            "--out", str(aggregate_out), "--upstream-estimates-json", str(aggregate_estimates),
                                            "--upstream-diagnostics-json", str(aggregate_diagnostics)],
                                           cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(aggregate_cli.returncode, 0, aggregate_cli.stderr)
            self.assertEqual(json.loads((aggregate_out / "misclassification_qba.json").read_text())["observed"]["p1"], 0.15)
            bad = copy.deepcopy(EXAMPLE)
            bad.pop("min_compatible_draw_fraction")
            proto.write_bytes(json_bytes(bad))
            bad_out = root / "static-invalid"
            run = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-misclassification-qba", "--protocol", str(proto), "--out", str(bad_out)],
                                 cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertFalse(bad_out.exists())
            blocked = copy.deepcopy(EXAMPLE)
            blocked["min_compatible_draw_fraction"] = 1
            proto.write_bytes(json_bytes(blocked))
            blocked_out = root / "runtime-blocked"
            run = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-misclassification-qba", "--protocol", str(proto), "--out", str(blocked_out)],
                                 cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(run.returncode, 3)
            self.assertTrue((blocked_out / "misclassification_diagnostics.json").is_file())
            self.assertFalse((blocked_out / "misclassification_qba.json").exists())

            (root / "web").write_text("w"*40)
            (root / "mcp").write_text("m"*40)
            env = {"EMULATRX_RUNS_DIR": str(root / "runs"), "EMULATRX_WEB_PASSWORD_FILE": str(root / "web"),
                   "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp"), "EMULATRX_ALLOWED_HOSTS": "testserver",
                   "EMULATRX_CODE_COMMIT": "c"*40, "EMULATRX_CODE_DIRTY": "false"}
            with patch.dict(os.environ, env):
                from emulatrx_preview import app
                service = importlib.reload(app)
                auth = {"Authorization": "Basic " + base64.b64encode(("preview:"+"w"*40).encode()).decode()}
                mcp_auth = {"Authorization": "Bearer " + "m"*40, "Accept": "application/json, text/event-stream"}
                endpoint = "/api/v1/tte/misclassification-qba"
                with TestClient(service.app) as client:
                    invalid = copy.deepcopy(EXAMPLE)
                    invalid.pop("pba_priors")
                    self.assertEqual(client.post(endpoint, headers=auth, json={"protocol": invalid}).status_code, 422)
                    self.assertFalse(any((root / "runs").glob("[0-9a-f]"*32)))
                    invalid = copy.deepcopy(EXAMPLE)
                    invalid["data_mode"] = "user_cohort"
                    self.assertEqual(client.post(endpoint, headers=auth, json={"protocol": invalid}).status_code, 403)
                    passed = client.post(endpoint, headers=auth, json={"protocol": EXAMPLE})
                    self.assertEqual(passed.status_code, 200, passed.text)
                    run_id = passed.json()["run_id"]
                    self.assertEqual(client.get(f"/runs/{run_id}/report", headers=auth).status_code, 200)
                    dossier = client.get(f"/runs/{run_id}/executive-dossier", headers=auth)
                    self.assertEqual(dossier.status_code, 200)
                    self.assertIn("主结局 t* 测量错分", dossier.text)
                    from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
                    verify_synthetic_run_dir(service.runner._path(run_id))
                    manifest = service.runner.artifact_manifest(run_id)
                    self.assertTrue(any(a["name"] == "misclassification_qba.json" for a in manifest["artifacts"]))
                    resource = client.post("/mcp", headers=mcp_auth, json={"jsonrpc": "2.0", "id": 1, "method": "resources/list", "params": {}})
                    self.assertIn("emulatrx://schemas/tte-misclassification-v1", resource.text)
                    mcp_result = client.post("/mcp", headers=mcp_auth, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                                                        "params": {"name": "run_outcome_misclassification_qba", "arguments": {"protocol": EXAMPLE}}})
                    self.assertEqual(mcp_result.status_code, 200, mcp_result.text)
                    self.assertIn("outcome_misclassification_qba", mcp_result.text)
                    blocked_http = client.post(endpoint, headers=auth, json={"protocol": blocked})
                    self.assertEqual(blocked_http.status_code, 409, blocked_http.text)
                    blocked_id = blocked_http.json()["run_id"]
                    self.assertNotIn("misclassification_qba.json", service.runner.artifacts(blocked_id))
                    verify_synthetic_run_dir(service.runner._path(blocked_id))
                    upstream = root / "runs" / ("a"*32)
                    upstream.mkdir()
                    external = root / "external-status.json"
                    external.write_text(json.dumps({"source_mode": "synthetic_only", "gate_status": "passed", "state": "completed"}))
                    (upstream / "status.json").symlink_to(external)
                    symlink = client.post(endpoint, headers=auth, json={"protocol": EXAMPLE, "upstream_run_id": "a"*32})
                    self.assertEqual(symlink.status_code, 403, symlink.text)
                    self.assertIn("PATH_TRAVERSAL_BLOCKED", symlink.text)
                    upstream_blocked = root / "runs" / ("b"*32)
                    upstream_blocked.mkdir()
                    (upstream_blocked / "status.json").write_bytes(json_bytes({"source_mode": "synthetic_only", "gate_status": "blocked", "state": "blocked"}))
                    before = len(list((root / "runs").glob("[0-9a-f]"*32)))
                    blocked_upstream = client.post(endpoint, headers=auth, json={"protocol": EXAMPLE, "upstream_run_id": "b"*32})
                    self.assertEqual(blocked_upstream.status_code, 409, blocked_upstream.text)
                    self.assertIn("UPSTREAM_GATE_BLOCKED", blocked_upstream.text)
                    self.assertEqual(len(list((root / "runs").glob("[0-9a-f]"*32))), before)
                    with patch.dict(os.environ, {"EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA": "0"}):
                        self.assertEqual(client.post(endpoint, headers=auth, json={"protocol": EXAMPLE}).status_code, 503)
                        self.assertEqual(client.get(f"/runs/{run_id}/artifacts/misclassification_qba.json", headers=auth).status_code, 503)
                        disabled = client.post("/mcp", headers=mcp_auth, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                                                             "params": {"name": "run_outcome_misclassification_qba", "arguments": {"protocol": EXAMPLE}}})
                        self.assertIn("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", disabled.text)

    def test_syn_s3_upstream_aggregate_binding_and_dossier_refresh(self):
        from emulatrx_preview.tte_runner import TTERunner
        from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
        upstream_protocol = json.loads((ROOT / "examples/tte_preview_v1.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp) / "runs")
            run_id = runner.start(upstream_protocol, cases=500, seed=42, bootstrap_iterations=20)["run_id"]
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                status = runner.get(run_id)
                if status["state"] in ("completed", "blocked", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["gate_status"], "passed", status)
            partial = copy.deepcopy(EXAMPLE)
            partial.pop("observed_risks")
            partial.pop("effective_sample_sizes")
            qba = runner.run_outcome_misclassification_qba(partial, upstream_run_id=run_id)
            self.assertEqual(qba["gate_status"], "passed")
            upstream_dir = runner._path(run_id)
            verify_synthetic_run_dir(upstream_dir)
            self.assertIn("misclassification_qba.json", runner.artifacts(run_id))
            dossier = (upstream_dir / "clinician_executive_dossier.html").read_text()
            self.assertIn('id="outcome-misclassification-qba"', dossier)
            self.assertLess(dossier.index('id="outcome-misclassification-qba"'), dossier.index('id="chapter-3"'))
            manifest = runner.artifact_manifest(run_id)
            self.assertIn("misclassification_qba.svg", [a["name"] for a in manifest["artifacts"]])
            mismatch = copy.deepcopy(EXAMPLE)
            with self.assertRaises(ContractError) as cm:
                runner.run_outcome_misclassification_qba(mismatch, upstream_run_id=run_id)
            self.assertEqual(cm.exception.code, "UPSTREAM_AGGREGATE_MISMATCH")
            with patch.dict(os.environ, {"EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA": "0"}):
                with self.assertRaises(ContractError) as cm:
                    runner.artifact_path(run_id, "clinician_executive_dossier.html")
                self.assertEqual(cm.exception.code, "OUTCOME_MISCLASSIFICATION_QBA_DISABLED")


class PBALimitDiagnostics1221(unittest.TestCase):
    """SYN-PBA-LIMIT-01..03: exact compatible draws without altering production priors."""

    @staticmethod
    def protocol(min_fraction=0.001):
        p = copy.deepcopy(EXAMPLE)
        p["mc_iterations"] = 1000
        p["min_compatible_draw_fraction"] = min_fraction
        return p

    @staticmethod
    def draws(compatible):
        # sp=.8 gives corrected control risk below zero; sp=.96 is compatible.
        sp = np.full(1000, 0.8)
        sp[:compatible] = 0.96
        se = np.full(1000, 0.9)
        return {"se_treated": se.copy(), "se_control": se.copy(),
                "sp_treated": sp.copy(), "sp_control": sp.copy()}

    def test_syn_pba_limit_01_zero_four_five_cli_rest_mcp(self):
        from emulatrx_tte.__main__ import main
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        expected_codes = {0: "INSUFFICIENT_COMPATIBLE_PBA_DRAWS",
                          4: "INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proto = root / "protocol.json"
            proto.write_bytes(json_bytes(self.protocol()))
            for n in (0, 4, 5):
                with patch("emulatrx_tte.misclassification_qba._draw_priors", return_value=self.draws(n)):
                    stdout, stderr = StringIO(), StringIO()
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        exit_code = main(["run-misclassification-qba", "--protocol", str(proto),
                                          "--out", str(root / f"cli-{n}")])
                self.assertEqual(exit_code, 3 if n < 5 else 0, stderr.getvalue())
                payload = json.loads(stdout.getvalue())
                diag = payload["diagnostics"] if n < 5 else payload["pba"]["diagnostics"]
                self.assertEqual((diag["total_draws"], diag["compatible_draws"]), (1000, n))
                self.assertEqual(diag["min_compatible_draws_floor"], 5)
                self.assertEqual(diag["all_draws_rejected"], n == 0)
                self.assertEqual(diag["fraction_gate_passed"], n != 0)
                self.assertEqual(diag["draw_count_floor_passed"], n == 5)
                out = root / f"cli-{n}"
                report = (out / "clinician_executive_dossier.html").read_text()
                self.assertIn("2.5%/97.5%", report)
                if n < 5:
                    self.assertEqual(payload["error_code"], expected_codes[n])
                    self.assertEqual(diag["gate_reason_code"], expected_codes[n])
                    self.assertIn("兼容抽样比例" if n == 0 else "有效兼容抽样数 < 5", diag["gate_reason"])
                    self.assertFalse((out / "misclassification_qba.json").exists())
                    self.assertFalse((out / "misclassification_qba.svg").exists())
                    self.assertNotIn("模拟区间</th>", report)
                else:
                    self.assertIsNone(diag["gate_reason_code"])
                    self.assertTrue((out / "misclassification_qba.json").is_file())
                    self.assertTrue((out / "misclassification_qba.svg").is_file())
                    self.assertIn("RR_total_95_si", payload["pba"])
                    self.assertIn("nominal coverage", payload["pba"]["interval_limitation"])

            (root / "web").write_text("w"*40)
            (root / "mcp").write_text("m"*40)
            env = {"EMULATRX_RUNS_DIR": str(root / "runs"), "EMULATRX_WEB_PASSWORD_FILE": str(root / "web"),
                   "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp"), "EMULATRX_ALLOWED_HOSTS": "testserver",
                   "EMULATRX_CODE_COMMIT": "c"*40, "EMULATRX_CODE_DIRTY": "false"}
            with patch.dict(os.environ, env):
                from emulatrx_preview import app
                service = importlib.reload(app)
                auth = {"Authorization": "Basic " + base64.b64encode(("preview:"+"w"*40).encode()).decode()}
                mcp_auth = {"Authorization": "Bearer " + "m"*40, "Accept": "application/json, text/event-stream"}
                with TestClient(service.app) as client:
                    for n in (0, 4, 5):
                        with patch("emulatrx_tte.misclassification_qba._draw_priors", return_value=self.draws(n)):
                            response = client.post("/api/v1/tte/misclassification-qba", headers=auth,
                                                   json={"protocol": self.protocol()})
                        self.assertEqual(response.status_code, 409 if n < 5 else 200, response.text)
                        body = response.json()
                        self.assertEqual(body["diagnostics"]["compatible_draws"], n)
                        self.assertEqual(body["error_code"], expected_codes.get(n))
                        run_id = body["run_id"]
                        summary = service.runner.get(run_id)
                        self.assertEqual(summary["diagnostics"]["compatible_draws"], n)
                        dossier = client.get(f"/runs/{run_id}/executive-dossier", headers=auth)
                        self.assertEqual(dossier.status_code, 200, dossier.text)
                        self.assertIn("2.5%/97.5%", dossier.text)
                        if n < 5:
                            self.assertNotIn("misclassification_qba.json", service.runner.artifacts(run_id))
                            self.assertNotIn("misclassification_qba.svg", service.runner.artifacts(run_id))
                            self.assertIn(html.escape(summary["diagnostics"]["gate_reason"]), dossier.text)
                        with patch("emulatrx_tte.misclassification_qba._draw_priors", return_value=self.draws(n)):
                            mcp = client.post("/mcp", headers=mcp_auth,
                                              json={"jsonrpc": "2.0", "id": n+1, "method": "tools/call",
                                                    "params": {"name": "run_outcome_misclassification_qba",
                                                               "arguments": {"protocol": self.protocol()}}})
                        self.assertEqual(mcp.status_code, 200, mcp.text)
                        self.assertIn(expected_codes.get(n, "interval_limitation"), mcp.text)
                        mcp_summary = client.post("/mcp", headers=mcp_auth,
                                                  json={"jsonrpc": "2.0", "id": n+11, "method": "tools/call",
                                                        "params": {"name": "get_tte_result_summary", "arguments": {"run_id": run_id}}})
                        self.assertEqual(mcp_summary.status_code, 200, mcp_summary.text)
                        mcp_summary_payload = json.loads(mcp_summary.json()["result"]["content"][0]["text"])
                        self.assertEqual(mcp_summary_payload["diagnostics"]["compatible_draws"], n)

    def test_syn_pba_limit_02_fraction_boundaries(self):
        for n in (499, 500, 501):
            with self.subTest(compatible_draws=n):
                with patch("emulatrx_tte.misclassification_qba._draw_priors", return_value=self.draws(n)):
                    if n < 500:
                        with self.assertRaises(GateBlockedError) as cm:
                            analyze_misclassification(self.protocol(0.5))
                        self.assertEqual(cm.exception.code, "INSUFFICIENT_COMPATIBLE_PBA_DRAWS")
                        self.assertTrue(cm.exception.diagnostics["draw_count_floor_passed"])
                        self.assertFalse(cm.exception.diagnostics["fraction_gate_passed"])
                        with tempfile.TemporaryDirectory() as tmp:
                            proto = Path(tmp) / "protocol.json"
                            proto.write_bytes(json_bytes(self.protocol(0.5)))
                            out = Path(tmp) / "blocked"
                            with self.assertRaises(GateBlockedError):
                                run_misclassification_qba(proto, out)
                            self.assertFalse((out / "misclassification_qba.json").exists())
                            self.assertFalse((out / "misclassification_qba.svg").exists())
                    else:
                        result = analyze_misclassification(self.protocol(0.5))
                        self.assertEqual(result["pba"]["diagnostics"]["compatible_draw_fraction"], n/1000)
                        self.assertTrue(result["pba"]["diagnostics"]["fraction_gate_passed"])
                        self.assertIsNotNone(result["pba"]["RR_total_95_si"])

    def test_syn_pba_limit_03_floor_and_statistical_limitations(self):
        self.assertEqual(MIN_COMPATIBLE_DRAWS_FLOOR, 5)
        self.assertAlmostEqual(_correct(0.15, 0.9, 0.96), (0.15-(1-0.96))/(0.9+0.96-1))
        with patch("emulatrx_tte.misclassification_qba._draw_priors", return_value=self.draws(5)):
            result = analyze_misclassification(self.protocol())
        pba = result["pba"]
        corrected_p1 = _correct(0.15, 0.9, 0.96)
        corrected_p0 = _correct(0.10, 0.9, 0.96)
        self.assertAlmostEqual(pba["systematic_bias_interval_95"]["rr"][0], corrected_p1/corrected_p0)
        self.assertAlmostEqual(pba["systematic_bias_interval_95"]["rd"][0], corrected_p1-corrected_p0)
        self.assertEqual(pba["diagnostics"]["interval_limitation"], pba["interval_limitation"])
        self.assertIn("2.5%/97.5%", pba["interval_limitation"])
        self.assertIn("名义覆盖率", render_misclassification_report(result))
        for name in ("FEATURE_API_OVERVIEW.md", "FEATURE_API_OVERVIEW.html"):
            overview = (ROOT / "docs" / name).read_text(encoding="utf-8")
            self.assertIn("INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT", overview)
            self.assertIn("2.5%/97.5%", overview)
            self.assertIn("min_compatible_draws_floor", overview)


if __name__ == "__main__":
    unittest.main()
