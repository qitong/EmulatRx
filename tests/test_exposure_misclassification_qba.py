"""SYN-EXP-QBA-01..03: synthetic-only exposure misclassification acceptance."""
from __future__ import annotations

import copy
import base64
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from starlette.testclient import TestClient

from emulatrx_tte._common import ContractError, GateBlockedError, json_bytes
from emulatrx_tte.exposure_misclassification_qba import (
    analyze_exposure_misclassification, analyze_exposure_qba, compatible_exposure_draws,
    correct_exposure_table, draw_exposure_priors,
    render_exposure_qba_svg, validate_exposure_misclassification_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "examples/tte_exposure_misclassification_v1.json").read_text(encoding="utf-8"))


class ExposureMisclassificationQBAAcceptance(unittest.TestCase):
    def test_syn_exp_qba_01_fixed_truth_inversion_for_both_mechanisms(self):
        rng = np.random.default_rng(51801)
        n = 400_000
        true_counts = np.array([int(n*0.16*0.5), int(n*0.10*0.5),
                                int(n*0.84*0.5), int(n*0.90*0.5)])
        true_rr = 0.16/0.10
        for params in (
            {"se_y1": 0.91, "se_y0": 0.91, "sp_y1": 0.97, "sp_y0": 0.97},
            {"se_y1": 0.95, "se_y0": 0.86, "sp_y1": 0.98, "sp_y0": 0.95},
        ):
            with self.subTest(params=params):
                e1_y1 = rng.binomial(true_counts[0], params["se_y1"]) + rng.binomial(true_counts[1], 1-params["sp_y1"])
                e1_y0 = rng.binomial(true_counts[2], params["se_y0"]) + rng.binomial(true_counts[3], 1-params["sp_y0"])
                counts = {"y1_e1": int(e1_y1), "y1_e0": int(sum(true_counts[:2])-e1_y1),
                          "y0_e1": int(e1_y0), "y0_e0": int(sum(true_counts[2:])-e1_y0)}
                p = copy.deepcopy(EXAMPLE)
                p["observed_counts"] = counts
                p["qba_grid"] = {key: [value] for key, value in params.items()}
                qba = analyze_exposure_qba(p)
                self.assertEqual(qba["sample_size"], n)
                self.assertEqual(qba["qba_grid"][0]["status"], "compatible")
                self.assertLessEqual(abs(qba["qba_grid"][0]["corrected_rr"]-true_rr), 0.015)
                self.assertAlmostEqual(sum(qba["qba_grid"][0]["corrected_counts"].values()), n)

    def test_syn_exp_qba_01_fixed_seed_total_error_coverage(self):
        true_joint = np.array([0.08, 0.05, 0.42, 0.45])
        true_rr = 0.16/0.10
        true_rd = 0.06
        generating_rng = np.random.default_rng(51802)
        se_prior = {"family": "trapezoidal", "min": 0.88, "mode_low": 0.90,
                    "mode_high": 0.92, "max": 0.94}
        sp_prior = {"family": "trapezoidal", "min": 0.96, "mode_low": 0.97,
                    "mode_high": 0.98, "max": 0.99}
        for mode in ("non_differential", "correlated_differential"):
            p = copy.deepcopy(EXAMPLE)
            p["pba_priors"] = {"se_y1": se_prior, "se_y0": se_prior,
                               "sp_y1": sp_prior, "sp_y0": sp_prior}
            p["outcome_correlation_mode"] = mode
            if mode == "non_differential":
                p.pop("rho_se"); p.pop("rho_sp")
            p["qba_grid"] = {"se_y1": [0.91], "se_y0": [0.91],
                             "sp_y1": [0.975], "sp_y0": [0.975]}
            p["mc_iterations"] = 1000
            p["min_compatible_draw_fraction"] = 0.8
            true_draws = draw_exposure_priors(p, generating_rng, 200)
            rr_covered = rd_covered = 0
            for repeat in range(200):
                se1, se0 = true_draws["se_y1"][repeat], true_draws["se_y0"][repeat]
                sp1, sp0 = true_draws["sp_y1"][repeat], true_draws["sp_y0"][repeat]
                observed_joint = [se1*true_joint[0]+(1-sp1)*true_joint[1],
                                  (1-se1)*true_joint[0]+sp1*true_joint[1],
                                  se0*true_joint[2]+(1-sp0)*true_joint[3],
                                  (1-se0)*true_joint[2]+sp0*true_joint[3]]
                counts = generating_rng.multinomial(3000, observed_joint)
                p["observed_counts"] = dict(zip(("y1_e1", "y1_e0", "y0_e1", "y0_e0"),
                                                (int(value) for value in counts)))
                p["seed"] = 10000 + repeat
                result = analyze_exposure_misclassification(p)["pba"]
                lo, hi = result["RR_total_95_si"]
                rr_covered += np.log(lo) <= np.log(true_rr) <= np.log(hi)
                lo, hi = result["RD_total_95_si"]
                rd_covered += lo <= true_rd <= hi
            self.assertTrue(0.900 <= rr_covered/200 <= 0.990, (mode, "RR", rr_covered))
            self.assertTrue(0.900 <= rd_covered/200 <= 0.990, (mode, "RD", rd_covered))

    def test_syn_exp_qba_02_static_fail_closed_and_negative_inversion(self):
        for mutation in (
            lambda p: p.pop("pba_priors"),
            lambda p: p.pop("min_compatible_draw_fraction"),
            lambda p: p.pop("rho_se"),
            lambda p: p["qba_grid"].update(se_y1=[0.05]),
            lambda p: p["pba_priors"].update(se_y1={"family": "beta", "alpha": 1, "beta": 99}),
            lambda p: p.update(data_mode="user_cohort"),
            lambda p: p.update(extra={"rows": [{"id": "SYN-secret"}]}),
        ):
            with self.subTest(mutation=mutation):
                p = copy.deepcopy(EXAMPLE)
                mutation(p)
                with self.assertRaises(ContractError):
                    validate_exposure_misclassification_protocol(p)
        incompatible = correct_exposure_table(EXAMPLE["observed_counts"],
                                              se_y1=0.5, se_y0=0.9, sp_y1=0.9, sp_y0=0.9)
        self.assertIsNone(incompatible)
        p = copy.deepcopy(EXAMPLE)
        p["qba_grid"] = {"se_y1": [0.5], "se_y0": [0.9], "sp_y1": [0.9], "sp_y0": [0.9]}
        cell = analyze_exposure_qba(p)["qba_grid"][0]
        self.assertEqual(cell["status"], "INCOMPATIBLE_WITH_OBSERVED_TABLE")
        self.assertIsNone(cell["corrected_rr"])
        self.assertIsNone(cell["corrected_counts"])

    def test_syn_exp_qba_03_order_seed_and_independent_switch(self):
        p = copy.deepcopy(EXAMPLE)
        qba1 = analyze_exposure_misclassification(p)
        for group in ("observed_counts", "qba_grid", "pba_priors"):
            p[group] = dict(reversed(list(p[group].items())))
        for key in p["qba_grid"]:
            p["qba_grid"][key] = list(reversed(p["qba_grid"][key]))
        qba2 = analyze_exposure_misclassification(p)
        self.assertEqual(hashlib.sha256(json_bytes(qba1)).digest(), hashlib.sha256(json_bytes(qba2)).digest())
        svg1, svg2 = render_exposure_qba_svg(qba1), render_exposure_qba_svg(qba2)
        self.assertEqual(hashlib.sha256(svg1.encode()).digest(), hashlib.sha256(svg2.encode()).digest())
        self.assertNotIn("SYN-", json_bytes(qba1).decode()+svg1)
        draws1 = draw_exposure_priors(p, np.random.default_rng(p["seed"]), 100)
        draws2 = draw_exposure_priors(EXAMPLE, np.random.default_rng(EXAMPLE["seed"]), 100)
        for key in draws1:
            np.testing.assert_array_equal(draws1[key], draws2[key])
        nondiff = copy.deepcopy(EXAMPLE)
        nondiff["outcome_correlation_mode"] = "non_differential"
        nondiff.pop("rho_se"); nondiff.pop("rho_sp")
        same = draw_exposure_priors(validate_exposure_misclassification_protocol(nondiff),
                                    np.random.default_rng(nondiff["seed"]), 100)
        np.testing.assert_array_equal(same["se_y1"], same["se_y0"])
        np.testing.assert_array_equal(same["sp_y1"], same["sp_y0"])
        independent = copy.deepcopy(EXAMPLE)
        independent["outcome_correlation_mode"] = "independent_differential"
        independent.pop("rho_se"); independent.pop("rho_sp")
        validate_exposure_misclassification_protocol(independent)
        with patch.dict("os.environ", {"EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA": "0"}):
            with self.assertRaises(ContractError) as cm:
                analyze_exposure_qba(EXAMPLE)
            self.assertEqual(cm.exception.code, "EXPOSURE_MISCLASSIFICATION_QBA_DISABLED")
            with tempfile.TemporaryDirectory() as tmp:
                protocol_file = Path(tmp) / "s4.json"
                protocol_file.write_bytes(json_bytes(EXAMPLE))
                out = Path(tmp) / "rollback-run"
                rejected = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-exposure-misclassification-qba",
                                           "--protocol", str(protocol_file), "--out", str(out)], cwd=ROOT,
                                          capture_output=True, text=True, check=False)
                self.assertEqual(rejected.returncode, 2)
                self.assertFalse(out.exists())
                s3_protocol = ROOT / "examples/tte_misclassification_v1.json"
                s3 = subprocess.run([sys.executable, "-m", "emulatrx_tte", "validate-misclassification-protocol",
                                     "--protocol", str(s3_protocol)], cwd=ROOT,
                                    capture_output=True, text=True, check=False)
                self.assertEqual(s3.returncode, 0, s3.stderr)
        self.assertEqual(analyze_exposure_qba(EXAMPLE)["status"], "passed")

    def test_cli_validation_rejects_missing_prior_without_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol_file = root / "protocol.json"
            protocol_file.write_bytes(json_bytes(EXAMPLE))
            command = [sys.executable, "-m", "emulatrx_tte", "validate-exposure-misclassification-protocol",
                       "--protocol", str(protocol_file)]
            accepted = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            self.assertEqual(json.loads(accepted.stdout)["status"], "valid")
            invalid = copy.deepcopy(EXAMPLE)
            invalid["pba_priors"].pop("se_y1")
            protocol_file.write_bytes(json_bytes(invalid))
            rejected = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(rejected.returncode, 2)
            self.assertEqual(json.loads(rejected.stderr)["error_code"], "INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL")
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["protocol.json"])

    def test_syn_exp_qba_02_independent_fraction_and_count_gates(self):
        def fixture(n_compatible: int) -> dict:
            se_y1 = np.full(1000, 0.5)
            se_y1[:n_compatible] = 0.9
            return {"se_y1": se_y1, "se_y0": np.full(1000, 0.9),
                    "sp_y1": np.full(1000, 0.9), "sp_y0": np.full(1000, 0.9)}

        p = copy.deepcopy(EXAMPLE)
        p["mc_iterations"] = 1000
        p["min_compatible_draw_fraction"] = 0.004
        with patch("emulatrx_tte.exposure_misclassification_qba.draw_exposure_priors", return_value=fixture(0)):
            with self.assertRaises(GateBlockedError) as cm:
                compatible_exposure_draws(p, np.random.default_rng(1))
        self.assertEqual(cm.exception.code, "INSUFFICIENT_COMPATIBLE_PBA_DRAWS")
        self.assertTrue(cm.exception.diagnostics["all_draws_rejected"])
        self.assertNotIn("total_error_simulation_interval_95", cm.exception.diagnostics)
        with patch("emulatrx_tte.exposure_misclassification_qba.draw_exposure_priors", return_value=fixture(4)):
            with self.assertRaises(GateBlockedError) as cm:
                compatible_exposure_draws(p, np.random.default_rng(1))
        self.assertEqual(cm.exception.code, "INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT")
        self.assertTrue(cm.exception.diagnostics["fraction_gate_passed"])
        self.assertFalse(cm.exception.diagnostics["draw_count_floor_passed"])
        with patch("emulatrx_tte.exposure_misclassification_qba.draw_exposure_priors", return_value=fixture(5)):
            corrected, diagnostic = compatible_exposure_draws(p, np.random.default_rng(1))
        self.assertEqual(len(corrected["y1_e1"]), 5)
        self.assertEqual(diagnostic["compatible_draws"], 5)
        self.assertEqual(diagnostic["compatibility_gate_status"], "passed")
        p["min_compatible_draw_fraction"] = 0.006
        with patch("emulatrx_tte.exposure_misclassification_qba.draw_exposure_priors", return_value=fixture(5)):
            with self.assertRaises(GateBlockedError) as cm:
                compatible_exposure_draws(p, np.random.default_rng(1))
        self.assertEqual(cm.exception.code, "INSUFFICIENT_COMPATIBLE_PBA_DRAWS")

    def test_syn_exp_qba_03_cli_rest_mcp_and_freeze_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol_file = root / "protocol.json"
            protocol_file.write_bytes(json_bytes(EXAMPLE))
            out = root / "cli-out"
            cli = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-exposure-misclassification-qba",
                                  "--protocol", str(protocol_file), "--out", str(out)], cwd=ROOT,
                                 capture_output=True, text=True, check=False)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertTrue((out / "exposure_misclassification_qba.svg").is_file())
            self.assertEqual(json.loads((out / "exposure_misclassification_qba.json").read_text())["sample_size"], 4000)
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
                endpoint = "/api/v1/tte/exposure-misclassification-qba"
                with TestClient(service.app) as client:
                    invalid = copy.deepcopy(EXAMPLE)
                    invalid.pop("pba_priors")
                    self.assertEqual(client.post(endpoint, headers=auth, json={"protocol": invalid}).status_code, 422)
                    invalid = copy.deepcopy(EXAMPLE)
                    invalid["data_mode"] = "user_cohort"
                    self.assertEqual(client.post(endpoint, headers=auth, json={"protocol": invalid}).status_code, 403)
                    for extra in ("effective_sample_size", "weighted_table"):
                        invalid = copy.deepcopy(EXAMPLE)
                        invalid[extra] = 4000
                        self.assertEqual(client.post(endpoint, headers=auth, json={"protocol": invalid}).status_code, 422)
                    self.assertFalse(list((root / "runs").glob("[0-9a-f]"*32)))
                    passed = client.post(endpoint, headers=auth, json={"protocol": EXAMPLE})
                    self.assertEqual(passed.status_code, 200, passed.text)
                    run_id = passed.json()["run_id"]
                    self.assertEqual(client.get(f"/runs/{run_id}/report", headers=auth).status_code, 200)
                    self.assertEqual(client.get(f"/runs/{run_id}/executive-dossier", headers=auth).status_code, 200)
                    from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
                    verify_synthetic_run_dir(service.runner._path(run_id))
                    blocked_protocol = copy.deepcopy(EXAMPLE)
                    blocked_protocol["mc_iterations"] = 1000
                    blocked_protocol["min_compatible_draw_fraction"] = 0.004
                    se_y1 = np.full(1000, 0.5)
                    se_y1[:4] = 0.9
                    gate_draws = {"se_y1": se_y1, "se_y0": np.full(1000, 0.9),
                                  "sp_y1": np.full(1000, 0.9), "sp_y0": np.full(1000, 0.9)}
                    with patch("emulatrx_tte.exposure_misclassification_qba.draw_exposure_priors", return_value=gate_draws):
                        blocked = client.post(endpoint, headers=auth, json={"protocol": blocked_protocol})
                    self.assertEqual(blocked.status_code, 409, blocked.text)
                    self.assertEqual(blocked.json()["error_code"], "INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT")
                    blocked_dir = service.runner._path(blocked.json()["run_id"])
                    self.assertFalse((blocked_dir / "exposure_misclassification_qba.json").exists())
                    self.assertFalse((blocked_dir / "exposure_misclassification_qba.svg").exists())
                    diagnostics = json.loads((blocked_dir / "exposure_misclassification_diagnostics.json").read_text())
                    self.assertFalse(diagnostics["draw_count_floor_passed"])
                    self.assertTrue(diagnostics["fraction_gate_passed"])
                    verify_synthetic_run_dir(blocked_dir)
                    resources = client.post("/mcp", headers=mcp_auth, json={"jsonrpc": "2.0", "id": 1,
                                                                         "method": "resources/list", "params": {}})
                    self.assertIn("emulatrx://schemas/tte-exposure-misclassification-v1", resources.text)
                    mcp = client.post("/mcp", headers=mcp_auth, json={"jsonrpc": "2.0", "id": 2,
                                                                   "method": "tools/call", "params": {
                                                                       "name": "run_exposure_misclassification_qba",
                                                                       "arguments": {"protocol": EXAMPLE}}})
                    self.assertIn("exposure_misclassification_qba", mcp.text)
                    mcp_summary = client.post("/mcp", headers=mcp_auth, json={"jsonrpc": "2.0", "id": 21,
                                                                           "method": "tools/call", "params": {
                                                                               "name": "get_tte_result_summary",
                                                                               "arguments": {"run_id": run_id}}})
                    self.assertIn("total_error_simulation_interval_95", mcp_summary.text)
                    from emulatrx_tte.design_freeze import frozen_digest
                    digest = frozen_digest({}, {})
                    upstream = root / "runs" / ("a"*32)
                    upstream.mkdir()
                    status = {"source_mode": "synthetic_only", "kind": "synthetic_tte", "gate_status": "passed",
                              "state": "completed", "frozen_protocol_sha256": digest}
                    (upstream / "status.json").write_bytes(json_bytes(status))
                    (upstream / "frozen_design.json").write_bytes(json_bytes({"normalized_protocol": {},
                                                                             "design_declarations": {},
                                                                             "frozen_protocol_sha256": digest,
                                                                             "version": 1}))
                    before = {name: (upstream / name).read_bytes() for name in ("status.json", "frozen_design.json")}
                    linked = client.post(endpoint, headers=auth, json={"protocol": EXAMPLE,
                                                                       "upstream_run_id": "a"*32})
                    self.assertEqual(linked.status_code, 200, linked.text)
                    linked_id = linked.json()["run_id"]
                    dossier = client.get(f"/runs/{linked_id}/executive-dossier", headers=auth)
                    self.assertIn(digest, dossier.text)
                    manifest = service.runner.artifact_manifest(linked_id)
                    self.assertEqual(manifest["frozen_protocol_sha256"], digest)
                    self.assertIn("exposure_misclassification_qba.json", {entry["name"] for entry in manifest["artifacts"]})
                    with patch("emulatrx_tte.exposure_misclassification_qba.draw_exposure_priors", return_value=gate_draws):
                        linked_blocked = client.post(endpoint, headers=auth, json={"protocol": blocked_protocol,
                                                                                  "upstream_run_id": "a"*32})
                    self.assertEqual(linked_blocked.status_code, 409, linked_blocked.text)
                    self.assertIn(digest, client.get(f"/runs/{linked_blocked.json()['run_id']}/report",
                                                     headers=auth).text)
                    self.assertEqual(before, {name: (upstream / name).read_bytes() for name in before})
                    with patch.dict(os.environ, {"EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA": "0"}):
                        self.assertEqual(client.post(endpoint, headers=auth, json={"protocol": EXAMPLE}).status_code, 503)
                        self.assertEqual(client.get(f"/runs/{run_id}/artifacts/exposure_misclassification_qba.json",
                                                    headers=auth).status_code, 503)
                        self.assertIn("EXPOSURE_MISCLASSIFICATION_QBA_DISABLED",
                                      client.post("/mcp", headers=mcp_auth, json={"jsonrpc": "2.0", "id": 3,
                                                                                   "method": "tools/call", "params": {
                                                                                       "name": "run_exposure_misclassification_qba",
                                                                                       "arguments": {"protocol": EXAMPLE}}}).text)


if __name__ == "__main__":
    unittest.main()
