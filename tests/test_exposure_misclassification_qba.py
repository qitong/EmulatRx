"""SYN-EXP-QBA-01..03: synthetic-only exposure misclassification acceptance."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emulatrx_tte._common import ContractError, GateBlockedError, json_bytes
from emulatrx_tte.exposure_misclassification_qba import (
    analyze_exposure_qba, compatible_exposure_draws, correct_exposure_table, draw_exposure_priors,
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
        qba1 = analyze_exposure_qba(p)
        for group in ("observed_counts", "qba_grid", "pba_priors"):
            p[group] = dict(reversed(list(p[group].items())))
        for key in p["qba_grid"]:
            p["qba_grid"][key] = list(reversed(p["qba_grid"][key]))
        qba2 = analyze_exposure_qba(p)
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


if __name__ == "__main__":
    unittest.main()
