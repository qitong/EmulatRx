"""Synthetic acceptance checks for the outcome-blind attrition audit."""

from __future__ import annotations

import copy
import base64
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import jsonschema

from emulatrx_tte._common import ContractError
from emulatrx_tte.attrition_audit import audit_rows, audit_run_dir, render_markdown
from emulatrx_tte.design_freeze import frozen_digest


def fixture():
    seeded_ids = list(range(200))
    random.Random(20261227).shuffle(seeded_ids)
    rules = [
        {"id": "age", "variable": "age", "operator": ">=", "value": 20, "assessed_day_offset": -1},
        {"id": "bmi", "variable": "bmi", "operator": ">=", "value": 20, "assessed_day_offset": -1},
        {"id": "egfr", "variable": "egfr", "operator": ">=", "value": 30, "assessed_day_offset": -1},
    ]
    protocol = {
        "project_mode": "synthetic_only",
        "treatment_strategies": [{"id": "A"}, {"id": "B"}],
        "covariates": [{"name": name, "assessed_day_offset": -1} for name in ("age", "bmi", "egfr")],
        "eligibility": {"inclusion_criteria": rules, "exclusion_criteria": []},
        "attrition_audit": {"missing_policy": "exclude_missing", "eligibility_order": ["age", "bmi", "egfr"],
                            "min_arm_n": 1, "min_arm_ess": 1.0, "max_abs_smd": 10.0, "positivity_epsilon": 0.01},
    }
    rows = []
    for i in range(200):
        rows.append({"synthetic_case_id": f"SYN-ATTR-{seeded_ids[i]:03d}", "treatment_arm": "A" if i % 2 == 0 else "B",
                     "age": "10" if i < 26 else "50", "bmi": "10" if 26 <= i < 63 else "30",
                     "egfr": "40" if 63 <= i < 146 else ("20" if 146 <= i < 156 else ""),
                     "event_code": "1" if i % 3 else "0", "event_day": str(10 + i), "analysis_weight": "1"})
    return protocol, rows


class AttritionAuditTests(unittest.TestCase):
    def test_syn_attr_01_reference_fixture_and_determinism(self):
        protocol, rows = fixture()
        report = audit_rows(protocol, rows)
        jsonschema.validate(report, json.loads((Path(__file__).resolve().parents[1] / "schemas" / "tte-attrition-audit-v1.schema.json").read_text()))
        self.assertEqual([sum(step["retained_by_arm"].values()) for step in report["steps"]], [174, 137, 83])
        last = report["steps"][-1]
        self.assertEqual([sum(item[key] for item in last["partition_by_arm"].values()) for key in ("met", "not_met", "missing")], [83, 10, 44])
        self.assertEqual({key: item["retained_n"] for key, item in report["policy_comparison"].items()},
                         {"exclude_missing": 83, "treat_as_eligible_bound": 127, "explicit_missing_indicator": 137})
        self.assertEqual(report["ess_by_arm"], {"A": 41.0, "B": 42.0})
        self.assertEqual(report["steps"][-1]["ess_by_arm"], report["ess_by_arm"])
        self.assertEqual(report["steps"][-1]["max_abs_smd"], report["max_abs_smd"])
        self.assertIn("egfr", report["policy_comparison"]["treat_as_eligible_bound"]["excluded_smd_covariates"])
        self.assertIn("egfr", report["policy_comparison"]["explicit_missing_indicator"]["excluded_smd_covariates"])
        self.assertIn("diagnostic control", report["policy_comparison"]["explicit_missing_indicator"]["qualification_label"])
        body = render_markdown(report)
        self.assertEqual(hashlib.sha256(body.encode()).hexdigest(), hashlib.sha256(render_markdown(audit_rows(protocol, rows)).encode()).hexdigest())
        self.assertNotIn("合规通过", body)
        self.assertIn("Draft — Not for Implementation", body)
        self.assertIn("non-interventional drug-safety studies using RWD", body)
        self.assertIn("| max|SMD| | Excluded SMD covariates |", body)

    def test_syn_attr_02_reordering_and_downstream_propagation(self):
        protocol, rows = fixture()
        reordered = copy.deepcopy(protocol)
        reordered["attrition_audit"]["eligibility_order"][:2] = ["bmi", "age"]
        report = audit_rows(reordered, rows)
        self.assertEqual([sum(step["retained_by_arm"].values()) for step in report["steps"][:2]], [163, 137])
        self.assertEqual(report["steps"][1]["step_input_by_arm"], report["steps"][0]["retained_by_arm"])
        six = [dict(row) for row in rows[63:69]]
        for index, row in enumerate(six):
            row["synthetic_case_id"] = f"SYN-SIX-{index}"
            row["egfr"] = "" if index < 2 else ("20" if index < 4 else "40")
            row["extra"] = "1" if index % 2 else "0"
        mini = copy.deepcopy(protocol)
        mini["eligibility"]["inclusion_criteria"].append({"id": "extra", "variable": "extra", "operator": ">=", "value": 1, "assessed_day_offset": -1})
        mini["covariates"].append({"name": "extra", "assessed_day_offset": -1})
        mini["attrition_audit"]["eligibility_order"].append("extra")
        mini["attrition_audit"].update(min_arm_ess=0.1, max_abs_smd=100)
        comparison = audit_rows(mini, six)["policy_comparison"]
        self.assertEqual([comparison[key]["retained_n"] for key in ("exclude_missing", "treat_as_eligible_bound", "explicit_missing_indicator")], [1, 2, 3])

    def test_syn_attr_03_outcome_blind_parity(self):
        protocol, rows = fixture()
        changed = [dict(row, event_code="9", event_day="999") for row in rows]
        first = audit_rows(protocol, rows)
        second = audit_rows(protocol, changed)
        self.assertEqual(first, second)
        self.assertEqual(render_markdown(first), render_markdown(second))
        serialized = json.dumps(first) + render_markdown(first)
        for forbidden in ("excluded_primary_events", "risk_difference", "event_code", "event_day"):
            self.assertNotIn(forbidden, serialized)

    def test_syn_attr_04_strict_temporality_all_policies(self):
        protocol, rows = fixture()
        rows = [dict(row) for row in rows[63:67]]
        for i, row in enumerate(rows):
            row["egfr_assessed_day_offset"] = str((-1, 0, 1, 0)[i])
            row["synthetic_case_id"] = f"SYN-TIME-{i}"
        for policy in ("exclude_missing", "treat_as_eligible_bound", "explicit_missing_indicator"):
            candidate = copy.deepcopy(protocol)
            candidate["attrition_audit"]["missing_policy"] = policy
            report = audit_rows(candidate, rows)
            self.assertEqual(sum(item["invalid_temporality"] for item in report["steps"][-1]["partition_by_arm"].values()), 3)
            self.assertEqual(sum(report["retained_by_arm"].values()), 1)
        rows[1].pop("egfr_assessed_day_offset")
        rows[1]["egfr_assessed_at"] = "2027-01-02"
        rows[1]["t0_timestamp"] = "2027-01-02T10:00:00+00:00"
        self.assertEqual(sum(item["invalid_temporality"] for item in audit_rows(protocol, rows)["steps"][-1]["partition_by_arm"].values()), 3)

    def test_review_b1_temporality_bypasses_fail_closed(self):
        protocol, rows = fixture()
        base = dict(rows[63], synthetic_case_id="SYN-TIME-REVIEW")
        for criterion_offset in (0, 5):
            candidate = copy.deepcopy(protocol)
            candidate["eligibility"]["inclusion_criteria"][2]["assessed_day_offset"] = criterion_offset
            step = audit_rows(candidate, [base])["steps"][-1]
            self.assertEqual(step["partition_by_arm"]["B"]["invalid_temporality"], 1)
        for observed, anchor in ((" ", "2027-01-02"), ("0000-00-00", "2027-01-02"),
                                 ("", "2027-01-02T10:00:00Z"),
                                 ("2027-01-01T23:00:00-05:00", "2027-01-02")):
            row = dict(base, egfr_assessed_at=observed, t0_timestamp=anchor)
            step = audit_rows(protocol, [row])["steps"][-1]
            self.assertEqual(step["partition_by_arm"]["B"]["invalid_temporality"], 1)
        row = dict(base, egfr__assessed_day_offset="5")
        self.assertEqual(audit_rows(protocol, [row])["steps"][-1]["partition_by_arm"]["B"]["invalid_temporality"], 1)
        valid = dict(base, egfr_assessed_at="2027-01-01T09:00:00Z", t0_timestamp="2027-01-02T10:00:00Z",
                     egfr__assessed_day_offset="-1")
        self.assertEqual(audit_rows(protocol, [valid])["steps"][-1]["partition_by_arm"]["B"]["met"], 1)
        crossing = dict(base, egfr_assessed_at="2027-01-01T23:00:00-05:00",
                        t0_timestamp="2027-01-02T03:00:00Z")
        self.assertEqual(audit_rows(protocol, [crossing])["steps"][-1]["partition_by_arm"]["B"]["invalid_temporality"], 1)

    def test_syn_attr_05_run_bound_receipts_and_nco(self):
        protocol, rows = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            digest = frozen_digest(protocol, {"declaration": "synthetic"})
            for run_id in ("run-A", "run-B"):
                root = Path(tmp) / run_id
                (root / "cohort").mkdir(parents=True)
                (root / "status.json").write_text(json.dumps({"run_id": run_id, "project_mode": "synthetic_only", "frozen_protocol_sha256": digest}))
                (root / "frozen_design.json").write_text(json.dumps({"normalized_protocol": protocol, "design_declarations": {"declaration": "synthetic"}, "frozen_protocol_sha256": digest}))
                import csv
                with (root / "cohort" / "cohort.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                paths.append(root)
            (paths[0] / "exposure_misclassification_qba.json").write_text("{}")
            (paths[0] / "misclassification_qba.json").write_text("{}")
            (paths[0] / "subgroup_hte.json").write_text("{}")
            (paths[0] / "benchmark_result.json").write_text(json.dumps({"prior_negative_control_alert_preserved": True}))
            a = audit_run_dir(paths[0])
            b = audit_run_dir(paths[1])
            self.assertEqual(a["frozen_protocol_sha256"], b["frozen_protocol_sha256"])
            self.assertNotEqual(a["upstream"]["S4"], "not_present")
            self.assertEqual(a["upstream"]["S3"]["artifact"], "misclassification_qba.json")
            self.assertEqual(a["upstream"]["S2"]["artifact"], "subgroup_hte.json")
            self.assertEqual(b["upstream"]["S4"], "not_present")
            self.assertEqual(b["upstream"]["S3"], "not_present")
            (paths[1] / "exposure_misclassification_qba.json").symlink_to(paths[0] / "exposure_misclassification_qba.json")
            with self.assertRaises(ContractError):
                audit_run_dir(paths[1])
            (paths[1] / "exposure_misclassification_qba.json").unlink()
            (paths[1] / "benchmark_result.json").symlink_to(paths[0] / "benchmark_result.json")
            with self.assertRaises(ContractError) as caught:
                audit_run_dir(paths[1])
            self.assertEqual(caught.exception.code, "PATH_TRAVERSAL_BLOCKED")
            (paths[1] / "benchmark_result.json").unlink()
            (paths[1] / "cohort" / "cohort.csv").rename(paths[1] / "cohort" / "cohort.backup")
            (paths[1] / "cohort" / "cohort.csv").symlink_to(paths[0] / "cohort" / "cohort.csv")
            with self.assertRaises(ContractError) as caught:
                audit_run_dir(paths[1])
            self.assertEqual(caught.exception.code, "PATH_TRAVERSAL_BLOCKED")
            (paths[1] / "cohort" / "cohort.csv").unlink()
            (paths[1] / "cohort" / "cohort.backup").rename(paths[1] / "cohort" / "cohort.csv")
            self.assertTrue(a["nco_red_alert"])
            self.assertFalse(b["nco_red_alert"])
            before = [(paths[0] / name).read_bytes() for name in ("synthetic_attrition_audit_v1.json", "regulatory_audit_bundle.md")]
            audit_run_dir(paths[0])
            self.assertEqual(before, [(paths[0] / name).read_bytes() for name in ("synthetic_attrition_audit_v1.json", "regulatory_audit_bundle.md")])
            legacy = Path(tmp) / "run-C"
            (legacy / "screen").mkdir(parents=True)
            (legacy / "status.json").write_text(json.dumps({"run_id": "run-C", "project_mode": "synthetic_only"}))
            old_csv = "step_order,step_id,description,remaining_n,excluded_n,excluded_primary_events,excluded_competing_events,excluded_censored,arm_counts_json\n"
            (legacy / "screen" / "eligibility_attrition.csv").write_text(old_csv)
            (legacy / "benchmark_result.json").write_text(json.dumps({"prior_negative_control_alert_preserved": True}))
            legacy_report = audit_run_dir(legacy)
            self.assertEqual(legacy_report["screening_status"], "not_present")
            self.assertEqual(legacy_report["upstream"]["S4"], "not_present")
            self.assertTrue(legacy_report["nco_red_alert"])
            self.assertEqual((legacy / "screen" / "eligibility_attrition.csv").read_text(), old_csv)
            self.assertNotIn("excluded_primary_events", (legacy / "regulatory_audit_bundle.md").read_text())

    def test_syn_attr_06_fail_closed_gates_and_security(self):
        protocol, rows = fixture()
        missing = copy.deepcopy(protocol)
        del missing["attrition_audit"]["missing_policy"]
        with self.assertRaises(ContractError):
            audit_rows(missing, rows)
        missing_gate = copy.deepcopy(protocol)
        del missing_gate["attrition_audit"]["min_arm_ess"]
        with self.assertRaises(ContractError):
            audit_rows(missing_gate, rows)
        non_syn = [dict(row) for row in rows]
        non_syn[0]["synthetic_case_id"] = "REAL-1"
        with self.assertRaises(ContractError):
            audit_rows(protocol, non_syn)
        user_cohort = copy.deepcopy(protocol)
        user_cohort["project_mode"] = "user_cohort"
        with self.assertRaises(ContractError):
            audit_rows(user_cohort, rows)
        blocked = [dict(row) for row in rows]
        for row in blocked:
            row["analysis_weight"] = "0"
        report = audit_rows(protocol, blocked)
        self.assertEqual(report["gate_status"], "blocked")
        self.assertEqual(report["ess_by_arm"], {"A": 0.0, "B": 0.0})
        self.assertIsNone(report["effect_output"])
        empty_arm = [row for row in rows if row["treatment_arm"] == "A"]
        empty_report = audit_rows(protocol, empty_arm)
        self.assertEqual(empty_report["gate_status"], "blocked")
        self.assertIn({"code": "MIN_ARM_N", "arm": "B"}, empty_report["gate_reasons"])
        self.assertIsNone(empty_report["effect_output"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "status.json").write_text(json.dumps({"run_id": "run-A", "project_mode": "synthetic_only", "frozen_protocol_sha256": "0" * 64}))
            (root / "frozen_design.json").write_text(json.dumps({"normalized_protocol": protocol, "design_declarations": {}, "frozen_protocol_sha256": "0" * 64}))
            with self.assertRaises(ContractError):
                audit_run_dir(root)
            self.assertFalse((root / "synthetic_attrition_audit_v1.json").exists())
            digest = frozen_digest(protocol, {})
            (root / "status.json").write_text(json.dumps({"run_id": "run-A", "project_mode": "synthetic_only", "frozen_protocol_sha256": digest}))
            (root / "frozen_design.json").write_text(json.dumps({"normalized_protocol": protocol, "design_declarations": {}, "frozen_protocol_sha256": digest}))
            (root / "cohort").mkdir()
            with (root / "cohort" / "cohort.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(blocked[0]))
                writer.writeheader()
                writer.writerows(blocked)
            command = subprocess.run([sys.executable, "-m", "emulatrx_tte", "attrition-audit", "--run-dir", str(root)],
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(command.returncode, 3, command.stderr)
            self.assertEqual(json.loads(command.stdout)["gate_status"], "blocked")
            self.assertIn("MIN_ARM_ESS", command.stderr)
            self.assertFalse((root / "estimates.json").exists())

    def test_review_b5_identifier_aliases_and_bad_run_files(self):
        protocol, rows = fixture()
        aliases = ("synthetic_case_id", "subject_id", "__subject_id", "deid_patient_id", "case_no", "patient_id",
                   "id", "mrn", "person_id", "record_id", "subject_identifier", "patient_identifier")
        for alias in aliases:
            with self.subTest(alias=alias):
                bad = [dict(rows[63], **{alias: "HOSP-99999"})]
                with self.assertRaises(ContractError) as caught:
                    audit_rows(protocol, bad)
                self.assertEqual(caught.exception.code, "ATTRITION_SYNTHETIC_ONLY")
        trailing = dict(rows[63])
        trailing[None] = ["extra"]
        with self.assertRaises(ContractError) as caught:
            audit_rows(protocol, [trailing])
        self.assertEqual(caught.exception.code, "INVALID_ATTRITION_COHORT")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "status.json").write_text(json.dumps({"run_id": "run-A", "project_mode": "synthetic_only"}))
            (root / "status.json").write_text("{not json")
            with self.assertRaises(ContractError) as caught:
                audit_run_dir(root)
            self.assertEqual(caught.exception.code, "INVALID_ATTRITION_COHORT")
            (root / "status.json").write_text(json.dumps({"run_id": "run-A", "project_mode": "synthetic_only"}))
            with self.assertRaises(ContractError):
                audit_run_dir(root)
            self.assertFalse((root / "synthetic_attrition_audit_v1.json").exists())
            (root / "protocol.json").write_text("{not json")
            with self.assertRaises(ContractError) as caught:
                audit_run_dir(root)
            self.assertEqual(caught.exception.code, "INVALID_ATTRITION_COHORT")
            (root / "frozen_design.json").write_text("{not json")
            with self.assertRaises(ContractError) as caught:
                audit_run_dir(root)
            self.assertEqual(caught.exception.code, "DESIGN_STORE_INVALID")

    def test_syn_attr_07_rollback(self):
        protocol, rows = fixture()
        with patch.dict(os.environ, {"EMULATRX_ENABLE_ATTRITION_AUDIT": "0"}):
            with self.assertRaises(ContractError) as caught:
                audit_rows(protocol, rows)
            command = subprocess.run([sys.executable, "-m", "emulatrx_tte", "attrition-audit", "--run-dir", "/tmp/nonexistent-attrition-audit"],
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(command.returncode, 2)
            self.assertIn("ATTRITION_AUDIT_DISABLED", command.stderr)
        self.assertEqual(caught.exception.code, "ATTRITION_AUDIT_DISABLED")

    def test_review_n5_design_preflight_applies_declared_audit_gate(self):
        from emulatrx_preview.design_freeze import freeze, preflight
        from emulatrx_preview.tte_runner import TTERunner
        from tests.test_design_freeze import DECLARATIONS

        protocol = json.loads((Path(__file__).resolve().parents[1] / "examples" / "tte_preview_v1.json").read_text())
        protocol["project_mode"] = "synthetic_only"
        for cov in protocol["covariates"]:
            cov["assessed_day_offset"] = -1
        for kind in ("inclusion_criteria", "exclusion_criteria"):
            for rule in protocol["eligibility"][kind]:
                rule["assessed_day_offset"] = -1
        protocol["attrition_audit"] = {"missing_policy": "exclude_missing",
            "eligibility_order": [rule["id"] for kind in ("inclusion_criteria", "exclusion_criteria") for rule in protocol["eligibility"][kind]],
            "min_arm_n": 10000, "min_arm_ess": 1.0, "max_abs_smd": 10.0, "positivity_epsilon": 0.01}
        with tempfile.TemporaryDirectory() as tmp:
            runner = TTERunner(Path(tmp) / "runs")
            payload = {"design_id": "SYN-ATTR-GATE", "protocol": protocol, "design_declarations": DECLARATIONS,
                       "seed": 20261227, "cases": 200}
            result = preflight(runner, payload)
            self.assertEqual(result["gate_status"], "blocked")
            self.assertIn("MIN_ARM_N", {item["code"] for item in result["gate_failures"]})
            with self.assertRaises(ContractError) as caught:
                freeze(runner, {"preflight_id": result["preflight_id"], "human_confirmed": True})
            self.assertEqual(caught.exception.code, "DESIGN_PREFLIGHT_BLOCKED")

    def test_review_n2_three_arm_pairwise_smd(self):
        protocol, rows = fixture()
        protocol["treatment_strategies"] = [{"id": arm} for arm in ("A", "B", "C")]
        sample = [dict(row) for row in rows[63:69]]
        for index, row in enumerate(sample):
            row["treatment_arm"] = ("A", "B", "C")[index % 3]
            row["age"] = str(45 + index)
            row["bmi"] = str(25 + index)
        report = audit_rows(protocol, sample)
        self.assertIsNotNone(report["max_abs_smd"])
        self.assertEqual(set(report["ess_by_arm"]), {"A", "B", "C"})

    def test_rest_web_mcp_manifest_parity_and_csrf(self):
        from starlette.testclient import TestClient
        protocol, rows = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "web").write_text("w" * 40)
            (base / "mcp").write_text("m" * 40)
            env = {"EMULATRX_RUNS_DIR": str(base / "runs"), "EMULATRX_WEB_PASSWORD_FILE": str(base / "web"),
                   "EMULATRX_MCP_TOKEN_FILE": str(base / "mcp"), "EMULATRX_ALLOWED_HOSTS": "testserver"}
            with patch.dict(os.environ, env):
                from emulatrx_preview import app
                service = importlib.reload(app)
                run_id, root = service.runner._allocate_run_dir("default")
                digest = frozen_digest(protocol, {"declaration": "synthetic"})
                (root / "status.json").write_text(json.dumps({"run_id": run_id, "kind": "synthetic_tte", "project_mode": "synthetic_only",
                                                              "state": "completed", "gate_status": "passed", "user_namespace": "default",
                                                              "frozen_protocol_sha256": digest, "design_version": 1,
                                                              "post_hoc_amendment": False}))
                (root / "frozen_design.json").write_text(json.dumps({"normalized_protocol": protocol,
                                                                       "design_declarations": {"declaration": "synthetic"},
                                                                       "frozen_protocol_sha256": digest}))
                (root / "cohort").mkdir()
                with (root / "cohort" / "cohort.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                (root / "preview_manifest.json").write_text(json.dumps({"output_sha256": {}}))
                (root / "run_manifest.json").write_text(json.dumps({"output_sha256": {}, "output_paths": [], "output_bytes": {}}))
                auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
                with TestClient(service.app) as client:
                    bootstrap = client.get("/api/workbench/bootstrap", headers=auth)
                    self.assertEqual(bootstrap.status_code, 200)
                    self.assertTrue(bootstrap.json()["attrition_audit_enabled"])
                    home = client.get("/", headers=auth)
                    self.assertIn('id="synthetic-attrition-panel" class="hidden"', home.text)
                    self.assertIn("STATE.simDesignMode === 'static' && !!BOOT.attrition_audit_enabled", home.text)
                    url = f"/api/v1/tte/runs/{run_id}/attrition-audit"
                    rejected = client.post(url, headers={**auth, "Origin": "https://evil.example"}, json={})
                    self.assertEqual(rejected.status_code, 403)
                    self.assertEqual(rejected.json()["code"], "ORIGIN_MISMATCH")
                    self.assertFalse((root / "synthetic_attrition_audit_v1.json").exists())
                    response = client.post(url, headers={**auth, "Origin": "http://testserver"}, json={})
                    self.assertEqual(response.status_code, 200, response.text)
                    report = response.json()
                    self.assertEqual(report, json.loads((root / "synthetic_attrition_audit_v1.json").read_text()))
                    web = client.get(f"/runs/{run_id}/attrition-audit", headers=auth)
                    self.assertEqual(web.status_code, 200)
                    self.assertIn("egfr", web.text)
                    self.assertNotIn("excluded_primary_events", web.text)
                    manifest = client.get(f"/api/runs/{run_id}/manifest", headers=auth)
                    self.assertEqual(manifest.status_code, 200)
                    indexed = {item["name"]: item for item in manifest.json()["artifacts"]}
                    for name in ("synthetic_attrition_audit_v1.json", "regulatory_audit_bundle.md"):
                        raw = (root / name).read_bytes()
                        self.assertEqual(indexed[name]["size_bytes"], len(raw))
                        self.assertEqual(indexed[name]["sha256"], hashlib.sha256(raw).hexdigest())
                    mcp = client.post("/mcp", headers={"Authorization": "Bearer " + "m" * 40,
                                                         "Accept": "application/json, text/event-stream"},
                                      json={"jsonrpc": "2.0", "id": 71, "method": "tools/call",
                                            "params": {"name": "run_synthetic_attrition_audit", "arguments": {"run_id": run_id}}})
                    self.assertEqual(mcp.status_code, 200, mcp.text)
                    self.assertEqual(json.loads(mcp.json()["result"]["content"][0]["text"]), report)
                    chunks = []
                    offset = 0
                    while True:
                        exported = client.post("/mcp", headers={"Authorization": "Bearer " + "m" * 40,
                                                                "Accept": "application/json, text/event-stream"},
                                               json={"jsonrpc": "2.0", "id": 72, "method": "tools/call",
                                                     "params": {"name": "export_tte_artifact", "arguments": {
                                                         "run_id": run_id, "artifact_name": "regulatory_audit_bundle.md",
                                                         "mode": "base64_chunk", "offset": offset, "limit": 1024}}})
                        self.assertEqual(exported.status_code, 200, exported.text)
                        part = json.loads(exported.json()["result"]["content"][0]["text"])
                        chunks.append(base64.b64decode(part["data"]))
                        offset = part["next_offset"]
                        if part["eof"]:
                            break
                    self.assertEqual(b"".join(chunks), (root / "regulatory_audit_bundle.md").read_bytes())
                    self.assertGreater(len(chunks), 1)
                    audit_json = root / "synthetic_attrition_audit_v1.json"
                    audit_json.rename(root / "synthetic_attrition_audit_v1.backup")
                    missing_web = client.get(f"/runs/{run_id}/attrition-audit", headers=auth)
                    self.assertEqual(missing_web.status_code, 404)
                    audit_json.with_suffix(".backup").rename(audit_json)
                    with patch.dict(os.environ, {"EMULATRX_ENABLE_ATTRITION_AUDIT": "0"}):
                        disabled_home = client.get("/", headers=auth)
                        self.assertNotIn('id="synthetic-attrition-panel"', disabled_home.text)
                        disabled_bootstrap = client.get("/api/workbench/bootstrap", headers=auth)
                        self.assertFalse(disabled_bootstrap.json()["attrition_audit_enabled"])
                        disabled = client.post(url, headers={**auth, "Origin": "http://testserver"}, json={})
                        self.assertEqual(disabled.status_code, 503)
                        self.assertEqual(disabled.json()["code"], "ATTRITION_AUDIT_DISABLED")
                        nonempty = client.post(url, headers={**auth, "Origin": "http://testserver"}, json={"foo": 1})
                        self.assertEqual((nonempty.status_code, nonempty.json()["code"]), (503, "ATTRITION_AUDIT_DISABLED"))
                        malformed = client.post(url, headers={**auth, "Origin": "http://testserver", "Content-Type": "application/json"},
                                                content=b"{bad json")
                        self.assertEqual((malformed.status_code, malformed.json()["code"]), (503, "ATTRITION_AUDIT_DISABLED"))
                        disabled_web = client.get(f"/runs/{run_id}/attrition-audit", headers=auth)
                        self.assertEqual(disabled_web.status_code, 503)
                        for name in ("synthetic_attrition_audit_v1.json", "regulatory_audit_bundle.md"):
                            download = client.get(f"/runs/{run_id}/artifacts/{name}", headers=auth)
                            self.assertEqual((download.status_code, download.json()["code"]), (503, "ATTRITION_AUDIT_DISABLED"))
                            for target_id in (run_id, "0" * 32):
                                mcp_export = client.post("/mcp", headers={"Authorization": "Bearer " + "m" * 40,
                                                                         "Accept": "application/json, text/event-stream"},
                                                         json={"jsonrpc": "2.0", "id": 73, "method": "tools/call",
                                                               "params": {"name": "export_tte_artifact", "arguments": {
                                                                   "run_id": target_id, "artifact_name": name, "mode": "text"}}})
                                self.assertIn("ATTRITION_AUDIT_DISABLED", json.dumps(mcp_export.json()))
                                self.assertNotIn("RUN_NOT_FOUND", json.dumps(mcp_export.json()))
                        example = json.loads((Path(__file__).resolve().parents[1] / "examples" / "tte_preview_v1.json").read_text())
                        example["project_mode"] = "synthetic_only"
                        example["attrition_audit"] = {"missing_policy": "exclude_missing",
                            "eligibility_order": [rule["id"] for rule in example["eligibility"]["inclusion_criteria"] + example["eligibility"]["exclusion_criteria"]],
                            "min_arm_n": 1, "min_arm_ess": 1.0, "max_abs_smd": 10.0, "positivity_epsilon": 0.01}
                        before_runs = {path.name for path in (base / "runs").iterdir()}
                        with self.assertRaises(ContractError) as caught:
                            service.runner.start(example, cases=200, seed=1, bootstrap_iterations=20, design_freeze={})
                        self.assertEqual(caught.exception.code, "ATTRITION_AUDIT_DISABLED")
                        self.assertEqual({path.name for path in (base / "runs").iterdir()}, before_runs)


if __name__ == "__main__":
    unittest.main()
