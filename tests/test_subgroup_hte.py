"""SYN-S2 acceptance matrix for prespecified, synthetic-only subgroup HTE."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from emulatrx_tte.weighting import fit_binary_logistic_mle

from emulatrx_tte._common import ContractError, GateBlockedError
from emulatrx_tte.protocol import validate_protocol_dict
from emulatrx_tte.pipeline import run_synthetic_pipeline
from emulatrx_tte.synthetic import generate_synthetic_cohort
from emulatrx_tte.mcp_server import register_subgroup_hte_tool
from emulatrx_tte.subgroup_hte import (
    analyze_subgroup_hte, assert_no_row_level_data, render_subgroup_svg, subgroup_hte_command,
)


ROOT = Path(__file__).resolve().parents[1]
BASE_PROTOCOL = json.loads((ROOT / "examples/tte_competing_risk_v1.json").read_text(encoding="utf-8"))


def _protocol(*specs: dict) -> dict:
    raw = copy.deepcopy(BASE_PROTOCOL)
    raw["covariates"] = [
        {"name": "biomarker_pos", "type": "binary", "assessed_day_offset": 0},
        {"name": "age", "type": "continuous", "assessed_day_offset": 0},
        {"name": "risk_bin", "type": "binary", "assessed_day_offset": 0},
        {"name": "category", "type": "continuous", "assessed_day_offset": 0},
    ]
    raw["prespecified_subgroups"] = list(specs) or [
        {"variable": "biomarker_pos", "label": "预设生物标志物", "kind": "binary"}
    ]
    raw["followup"]["horizon_days"] = [90.0]
    raw["followup"]["administrative_end_day"] = 220.0
    raw["estimand"]["diagnostic_gates"]["min_ess_ratio"] = 0.1
    return raw


def _cohort(n: int = 1600, *, seed: int = 33, heterogeneous: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    marker = rng.integers(0, 2, n)
    age = rng.normal(65, 10, n)
    risk = rng.integers(0, 2, n)
    category = rng.choice(3, n, p=[0.45, 0.45, 0.10])
    age_z = (age - 65) / 10
    # Opposite treatment selection by marker; the marginal imbalance can cancel.
    propensity = 1 / (1 + np.exp(-(0.72 * age_z * (2 * marker - 1) + 0.18 * risk)))
    arm = rng.binomial(1, propensity)
    primary_rate = 0.0046 * np.exp(0.30 * age_z + 0.22 * risk)
    if heterogeneous:
        primary_rate *= np.where((marker == 1) & (arm == 1), 0.50, 1.0)
    else:
        primary_rate *= np.where(arm == 1, 0.80, 1.0)
    primary_time = rng.exponential(1 / primary_rate)
    competing_time = rng.exponential(1 / (0.0012 * np.exp(0.12 * age_z)))
    time = np.minimum(np.minimum(primary_time, competing_time), 180.0)
    event = np.where((primary_time < competing_time) & (primary_time < 180), 1,
                     np.where((competing_time < primary_time) & (competing_time < 180), 2, 0))
    return pd.DataFrame({
        "synthetic_case_id": [f"SYN-{i+1:06d}" for i in range(n)],
        "treatment_idx": arm, "treatment_arm": np.where(arm == 1, "strategy_active", "strategy_control"),
        "duration_day": time, "event_code": event,
        "biomarker_pos": marker, "age": age, "risk_bin": risk, "category": category,
    })


class SubgroupHTETests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def _csv(self, frame: pd.DataFrame, name: str = "cohort.csv") -> Path:
        path = self.base / name
        frame.to_csv(path, index=False)
        return path

    def _run(self, raw: dict, frame: pd.DataFrame, *, seed: int = 42, boots: int = 50) -> dict:
        return analyze_subgroup_hte(validate_protocol_dict(raw), self._csv(frame),
                                    overall_gate_passed=True, seed=seed, bootstrap_iterations=boots)

    def test_syn_s2_01_true_interaction_competing_risk(self):
        frame = _cohort()
        res = self._run(_protocol(), frame)
        rows = res["subgroups"][0]["strata"]
        self.assertTrue(all(r["gate_status"] == "PASS" and r["balance_light"] == "GREEN" for r in rows))
        self.assertTrue(all(r["ess_control"] >= 30 and r["ess_treated"] >= 30 and r["max_abs_smd_ow"] < .1 for r in rows))
        self.assertLess(rows[1]["rr_cif"], rows[0]["rr_cif"])
        self.assertLess(res["subgroups"][0]["p_interaction"], .01)
        self.assertLess(res["subgroups"][0]["p_interaction_holm"], .05)
        self.assertGreater(int((_cohort()["event_code"] == 2).sum()), 0)
        # A full-cohort OW fit can mask opposite within-marker age confounding.
        arm = frame["treatment_idx"].to_numpy()
        ps = fit_binary_logistic_mle(frame[["biomarker_pos", "age", "risk_bin", "category"]].to_numpy(), arm)
        global_w = np.where(arm == 1, 1 - ps, ps)
        old_smd = []
        for marker in (0, 1):
            mask = frame["biomarker_pos"].to_numpy() == marker
            age = frame["age"].to_numpy()
            diff = abs(np.average(age[mask & (arm == 1)], weights=global_w[mask & (arm == 1)])
                       - np.average(age[mask & (arm == 0)], weights=global_w[mask & (arm == 0)]))
            old_smd.append(diff / np.std(age[mask]))
        self.assertGreater(max(old_smd), .1)

    def test_syn_s2_02_null_three_subgroups_holm(self):
        raw = _protocol(
            {"variable": "biomarker_pos", "label": "Marker", "kind": "binary"},
            {"variable": "age", "label": "Age", "kind": "continuous_cutpoint", "cutpoint": 65.0},
            {"variable": "risk_bin", "label": "Risk", "kind": "binary"},
        )
        res = self._run(raw, _cohort(seed=44, heterogeneous=False))
        self.assertEqual(res["holm_test_count"], 3)
        self.assertTrue(all(s["gate_status"] == "PASS" for x in res["subgroups"] for s in x["strata"]))
        self.assertTrue(all(x["p_interaction"] > .10 for x in res["subgroups"]))
        ordered = sorted(res["subgroups"], key=lambda x: x["p_interaction"])
        self.assertEqual([x["p_interaction_holm"] for x in ordered],
                         sorted(x["p_interaction_holm"] for x in ordered))

    def test_syn_s2_03_sparse_stratum_suppressed(self):
        raw = _protocol({"variable": "category", "label": "Category", "kind": "categorical"})
        frame = _cohort()
        frame.loc[:, "category"] = np.where(np.arange(len(frame)) < 3, 2, frame["category"] % 2)
        res = self._run(raw, frame)
        rows = res["subgroups"][0]["strata"]
        self.assertEqual(rows[2]["gate_status"], "SUBGROUP_GATE_BLOCKED")
        self.assertIsNone(rows[2]["rr_cif"])
        self.assertIn("ESS_BELOW_30_PER_ARM", rows[2]["block_reasons"])
        self.assertIn("<5", [rows[2]["n_control"], rows[2]["n_treated"]])
        self.assertEqual(render_subgroup_svg(res).count('<rect x='), 2)

    def test_syn_s2_04_no_future_event_backfill(self):
        frame = _cohort()
        mask = frame["biomarker_pos"] == 1
        frame.loc[mask, "duration_day"] = 120.0
        frame.loc[mask, "event_code"] = 1
        res = self._run(_protocol(), frame)
        row = res["subgroups"][0]["strata"][1]
        self.assertIn("ZERO_HORIZON_PRIMARY_EVENTS", row["block_reasons"])
        self.assertIsNone(row["rr_cif"])
        self.assertIsNone(res["subgroups"][0]["p_interaction"])

    def test_syn_s2_05_mining_caps_and_fixed_cutpoint(self):
        raw = _protocol(*[{"variable": name, "label": name, "kind": "binary"}
                          for name in ("biomarker_pos", "risk_bin", "age", "category")])
        with self.assertRaises(ContractError) as e:
            validate_protocol_dict(raw)
        self.assertEqual(e.exception.code, "TOO_MANY_SUBGROUPS")
        raw = _protocol({"variable": "age", "label": "Age", "kind": "continuous_cutpoint"})
        with self.assertRaises(ContractError) as e:
            validate_protocol_dict(raw)
        self.assertEqual(e.exception.code, "UNSPECIFIED_SUBGROUP_CUTPOINT")
        raw = _protocol({"variable": "category", "label": "Cat", "kind": "categorical"})
        frame = _cohort()
        frame.loc[np.arange(len(frame)) < 20, "category"] = 4
        frame.loc[np.arange(len(frame)) < 10, "category"] = 3
        with self.assertRaises(ContractError) as e:
            self._run(raw, frame)
        self.assertEqual(e.exception.code, "INVALID_SUBGROUP_CARDINALITY")

    def test_syn_s2_06_time_zero_and_no_covariate_inference(self):
        raw = _protocol({"variable": "age", "label": "Followup", "kind": "continuous_cutpoint",
                         "cutpoint": 65.0, "time_offset": 1})
        with self.assertRaises(ContractError) as e:
            validate_protocol_dict(raw)
        self.assertEqual(e.exception.code, "POST_TIME_ZERO_SUBGROUP")
        raw = _protocol({"variable": "age", "label": "Age", "kind": "continuous_cutpoint", "cutpoint": -float("inf")})
        with self.assertRaises(ContractError) as e:
            validate_protocol_dict(raw)
        self.assertEqual(e.exception.code, "UNSPECIFIED_SUBGROUP_CUTPOINT")
        frame = _cohort(200)
        frame["age__assessed_day_offset"] = 0.0
        frame.loc[0, "age__assessed_day_offset"] = -float("inf")
        with self.assertRaises(ContractError) as e:
            self._run(_protocol(), frame)
        self.assertEqual(e.exception.code, "POST_TIME_ZERO_SUBGROUP")
        raw = _protocol()
        del raw["covariates"]
        with self.assertRaises(ContractError) as e:
            validate_protocol_dict(raw)
        self.assertEqual(e.exception.code, "UNDECLARED_BASELINE_COVARIATE")
        raw = _protocol({"variable": "patient_id", "label": "Identifier", "kind": "binary"})
        with self.assertRaises(ContractError) as e:
            validate_protocol_dict(raw)
        self.assertEqual(e.exception.code, "POST_TIME_ZERO_SUBGROUP")

    def test_syn_s2_07_mode_gate_and_rollback(self):
        frame = _cohort(200)
        raw = _protocol()
        wrong_mode = copy.deepcopy(raw)
        wrong_mode["project_mode"] = "user_cohort"
        with self.assertRaises(ContractError) as e:
            validate_protocol_dict(wrong_mode)
        self.assertEqual(e.exception.code, "SUBGROUP_HTE_SYNTHETIC_ONLY")
        path = self._csv(frame)
        proto = validate_protocol_dict(raw)
        with self.assertRaises(ContractError) as e:
            analyze_subgroup_hte(proto, path, data_mode="user_cohort", overall_gate_passed=True)
        self.assertEqual(e.exception.code, "SUBGROUP_HTE_SYNTHETIC_ONLY")
        frame.loc[0, "synthetic_case_id"] = "PAT-1"
        with self.assertRaises(ContractError) as e:
            self._run(raw, frame)
        self.assertEqual(e.exception.code, "SUBGROUP_HTE_SYNTHETIC_ONLY")
        with self.assertRaises(GateBlockedError):
            analyze_subgroup_hte(proto, path, overall_gate_passed=False)
        with self.assertRaises(GateBlockedError):
            analyze_subgroup_hte(proto, path, overall_gate_passed="false")
        frame = _cohort(200)
        frame.loc[0, "duration_day"] = float("inf")
        with self.assertRaises(ContractError) as e:
            self._run(raw, frame)
        self.assertEqual(e.exception.code, "INVALID_COHORT_SCHEMA")
        with patch.dict(os.environ, {"EMULATRX_ENABLE_SUBGROUP_HTE": "0"}):
            with self.assertRaises(ContractError) as e:
                analyze_subgroup_hte(proto, path, overall_gate_passed=True)
            self.assertEqual(e.exception.code, "SUBGROUP_HTE_DISABLED")

    def test_syn_s2_08_id_xss_and_deterministic_svg(self):
        raw = _protocol({"variable": "biomarker_pos", "label": '<script>"&\' danger', "kind": "binary"})
        frame = _cohort(300)
        a = self._run(raw, frame, boots=25)
        b = self._run(raw, frame, boots=25)
        svg_a, svg_b = render_subgroup_svg(a), render_subgroup_svg(b)
        self.assertEqual(hashlib.sha256(svg_a.encode()).digest(), hashlib.sha256(svg_b.encode()).digest())
        self.assertNotIn("<script>", svg_a)
        self.assertIn("&lt;script&gt;", svg_a)
        self.assertNotIn("href=", svg_a)
        with self.assertRaises(ContractError) as e:
            assert_no_row_level_data({"label": "SYN-ABC"})
        self.assertEqual(e.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
        bad = _protocol({"variable": "biomarker_pos", "label": "SYN-_ABC", "kind": "binary"})
        with self.assertRaises(ContractError) as e:
            self._run(bad, frame, boots=25)
        self.assertEqual(e.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

    def test_synthetic_pipeline_bundle_and_rollback(self):
        raw = copy.deepcopy(BASE_PROTOCOL)
        raw["prespecified_subgroups"] = [
            {"variable": "x_high_risk_bin", "label": '<script>"&\' risk', "kind": "binary"}
        ]
        raw["estimand"]["diagnostic_gates"]["min_ess_ratio"] = 0.1
        protocol_path = self.base / "protocol.json"
        protocol_path.write_text(json.dumps(raw), encoding="utf-8")
        out = self.base / "pipeline"
        _, code = run_synthetic_pipeline(
            protocol_path, seed=42, cases=700, weight_method="overlap",
            bootstrap_iterations=20, out_dir=out,
        )
        self.assertEqual(code, 0)
        for name in ("subgroup_hte.json", "subgroup_hte.svg", "clinician_executive_dossier.html"):
            self.assertTrue((out / name).is_file(), name)
        manifest = json.loads((out / "run_manifest.json").read_text())
        for name in ("subgroup_hte.json", "subgroup_hte.svg"):
            self.assertIn(name, manifest["output_paths"])
            self.assertEqual(manifest["output_sha256"][name], hashlib.sha256((out / name).read_bytes()).hexdigest())
        html = (out / "clinician_executive_dossier.html").read_text()
        self.assertIn("预设亚组效应异质性", html)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        with patch.dict(os.environ, {"EMULATRX_ENABLE_SUBGROUP_HTE": "0"}):
            off = self.base / "pipeline_off"
            _, code_off = run_synthetic_pipeline(
                protocol_path, seed=42, cases=700, weight_method="overlap",
                bootstrap_iterations=20, out_dir=off,
            )
            self.assertEqual(code_off, 0)
            self.assertFalse((off / "subgroup_hte.svg").exists())
            self.assertNotIn("预设亚组效应异质性（HTE）森林图", (off / "clinician_executive_dossier.html").read_text())

    def test_cli_subcommand_validates_mode_and_publishes_atomically(self):
        raw = copy.deepcopy(BASE_PROTOCOL)
        raw["prespecified_subgroups"] = [
            {"variable": "x_high_risk_bin", "label": "Baseline risk", "kind": "binary"}
        ]
        raw["estimand"]["diagnostic_gates"]["min_ess_ratio"] = 0.1
        protocol_path = self.base / "protocol_cli.json"
        protocol_path.write_text(json.dumps(raw), encoding="utf-8")
        synth_dir = self.base / "synth"
        generate_synthetic_cohort(protocol_path, seed=42, cases=700, out_dir=synth_dir)
        blocked = subprocess.run(
            [sys.executable, "-m", "emulatrx_tte", "subgroup-hte", "--protocol", str(protocol_path),
             "--cohort", str(synth_dir / "cohort.csv"), "--out-dir", str(self.base / "rejected"),
             "--data-mode", "user_cohort"], cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(blocked.returncode, 2)
        self.assertIn("SUBGROUP_HTE_SYNTHETIC_ONLY", blocked.stderr)
        self.assertFalse((self.base / "rejected").exists())
        result = subgroup_hte_command(protocol_path, synth_dir / "cohort.csv", self.base / "direct", bootstrap_iterations=20)
        self.assertEqual(result["status"], "subgroup_hte_completed")
        self.assertTrue((self.base / "direct" / "subgroup_hte.svg").is_file())

    def test_read_only_mcp_tool_has_no_subject_ids(self):
        root = self.base / "stored_run"
        (root / "cohort").mkdir(parents=True)
        raw = _protocol()
        (root / "protocol.json").write_text(json.dumps(raw), encoding="utf-8")
        _cohort(300).to_csv(root / "cohort" / "cohort.csv", index=False)

        class MCP:
            tools = {}
            def tool(self, **_kwargs):
                def register(fn):
                    self.tools[fn.__name__] = fn
                    return fn
                return register

        class Runner:
            def get(self, _run_id):
                return {"project_mode": "synthetic_only", "kind": "synthetic_tte", "state": "completed", "gate_status": "passed"}
            def _path(self, _run_id):
                return root

        mcp = MCP()
        register_subgroup_hte_tool(mcp, Runner())
        result = mcp.tools["analyze_prespecified_subgroup_hte"]("a" * 32)
        self.assertEqual(result["data_mode"], "synthetic_only")
        self.assertNotIn("SYN-", json.dumps(result))

    def test_preview_runner_scope_a_manifest_and_export(self):
        from emulatrx_preview.tte_runner import TTERunner
        raw = json.loads((ROOT / "examples/tte_preview_v1.json").read_text())
        raw["prespecified_subgroups"] = [
            {"variable": "x_comorbidity_bin", "label": "Baseline comorbidity", "kind": "binary"}
        ]
        with patch.dict(os.environ, {"EMULATRX_CODE_COMMIT": "a" * 40, "EMULATRX_CODE_DIRTY": "false"}):
            runner = TTERunner(self.base / "runner")
            started = runner.start(raw, cases=700, seed=42, bootstrap_iterations=20)
            run_id = started["run_id"]
            deadline = time.monotonic() + 75
            status = runner.get(run_id)
            while status["state"] not in ("completed", "blocked", "failed", "interrupted") and time.monotonic() < deadline:
                time.sleep(.1)
                status = runner.get(run_id)
            self.assertEqual(status["state"], "completed", status)
            names = runner.artifacts(run_id)
            self.assertIn("subgroup_hte.json", names)
            self.assertIn("subgroup_hte.svg", names)
            manifest = runner.artifact_manifest(run_id)
            self.assertIn("subgroup_hte.json", json.dumps(manifest))
            exported = runner.read_artifact_snapshot(run_id, "subgroup_hte.json",
                                                     artifact_name="subgroup_hte.json", mode="json")
            self.assertNotIn("SYN-", json.dumps(exported))


if __name__ == "__main__":
    unittest.main()
