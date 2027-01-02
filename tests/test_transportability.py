"""SYN-TRN-01..04: synthetic-only target-population transportability (IOSW/OR/DR) acceptance."""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from starlette.testclient import TestClient

from emulatrx_tte._common import ContractError, GateBlockedError, json_bytes
from emulatrx_tte.cli import transportability_command
from emulatrx_tte.transportability import (
    analyze_transportability,
    generate_synthetic_transportability_cohorts,
    render_transportability_report,
    render_transportability_svg,
    validate_transportability_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "examples/tte_transportability_v1.json").read_text(encoding="utf-8"))
EXTERNAL_URL_RE = re.compile(r'(?i)(?:src|href)=["\']https?://|url\(\s*["\']?https?://|@import\s+url')


class TransportabilityAcceptanceTests(unittest.TestCase):
    def test_syn_trn_01_example_b_accuracy_side_by_side_and_determinism(self) -> None:
        result = analyze_transportability(EXAMPLE)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["gate_status"], "passed")
        self.assertEqual(result["data_mode"], "synthetic_only")
        self.assertTrue(result["target_population_ate_allowed"])
        self.assertIn("目标总体 ATE", result["estimand_scope_label"])

        diag = result["diagnostics"]
        self.assertTrue(diag["positivity_ok"])
        self.assertTrue(diag["ess_gate_ok"])
        self.assertTrue(diag["weight_gate_ok"])
        self.assertEqual(diag["missing_reference_subgroups"], [])
        self.assertEqual(diag["sample_sizes"]["source_n"], 400)
        self.assertEqual(diag["sample_sizes"]["target_n"], 400)

        # Verify Example B realized covariate proportions: 0.240 (96/400) and 0.675 (270/400)
        x_strata = {item["level"]: item for item in diag["overlap_diagnostics"]["strata_by_covariate"]["X"]}
        self.assertAlmostEqual(x_strata["1"]["source_proportion"], 0.240, places=6)
        self.assertAlmostEqual(x_strata["1"]["target_proportion"], 0.675, places=6)

        # Verify exact Example B weights, Kish ESS_transport, Source crude RD, IOSW RD, and OR/DR consistency
        wdiag = diag["weight_diagnostics"]
        self.assertAlmostEqual(wdiag["stratum_weights"]["X"]["0"], 0.427632, places=6)
        self.assertAlmostEqual(wdiag["stratum_weights"]["X"]["1"], 2.812500, places=6)
        self.assertAlmostEqual(wdiag["ess_transport"], 196.327, places=3)

        self.assertAlmostEqual(result["source_sample"]["crude_rd"], -0.058056, places=6)
        self.assertAlmostEqual(result["estimators"]["iosw"]["rd"], -0.129599, places=6)
        self.assertAlmostEqual(result["estimators"]["or"]["rd"], -0.128358, places=6)
        self.assertAlmostEqual(result["estimators"]["dr"]["rd"], -0.128358, places=6)
        self.assertAlmostEqual(result["fixture_reference"]["source_theoretical_rd"], -0.064, places=6)
        self.assertAlmostEqual(result["fixture_reference"]["target_theoretical_rd"], -0.124, places=6)
        self.assertAlmostEqual(result["fixture_reference"]["iosw_error_vs_target_truth"], -0.005599, places=6)
        self.assertLess(result["estimator_agreement"]["max_abs_rd_divergence"], 0.002)

        # Side-by-side comparison contains Source + IOSW + OR + DR
        self.assertEqual(
            [row["estimator_id"] for row in result["side_by_side_comparison"]],
            ["source_crude", "iosw", "or", "dr"],
        )
        # IOSW balances X perfectly toward target distribution
        bal = diag["covariate_balance"][0]
        self.assertGreater(bal["abs_smd_unweighted"], 0.90)
        self.assertLess(bal["abs_smd_iosw_weighted"], 1e-6)

        # Dual-exchangeability red-box warning + zero external CDN + zero SYN-* leaks
        html_doc = render_transportability_report(result)
        svg_doc = render_transportability_svg(result)
        self.assertIn("双层可交换性", html_doc)
        self.assertIn("border:2px solid #b91c1c", html_doc)
        self.assertIn("目标总体 ATE", html_doc)
        self.assertNotRegex(html_doc, EXTERNAL_URL_RE)
        self.assertNotIn("SYN-", json_bytes(result).decode("utf-8") + html_doc + svg_doc)

        # Byte-identical SHA-256 across rerun and key-permuted protocol
        permuted = dict(reversed(list(copy.deepcopy(EXAMPLE).items())))
        permuted["synthetic_fixture"] = dict(reversed(list(permuted["synthetic_fixture"].items())))
        result_2 = analyze_transportability(permuted)
        html_2 = render_transportability_report(result_2)
        svg_2 = render_transportability_svg(result_2)
        self.assertEqual(hashlib.sha256(json_bytes(result)).hexdigest(), hashlib.sha256(json_bytes(result_2)).hexdigest())
        self.assertEqual(hashlib.sha256(html_doc.encode("utf-8")).hexdigest(), hashlib.sha256(html_2.encode("utf-8")).hexdigest())
        self.assertEqual(hashlib.sha256(svg_doc.encode("utf-8")).hexdigest(), hashlib.sha256(svg_2.encode("utf-8")).hexdigest())

        # Observational confounded source TTE (IOSW*IPTW + OR + DR)
        obs = copy.deepcopy(EXAMPLE)
        obs["source_treatment_weighting"] = "iptw"
        obs["bootstrap_iterations"] = 40
        obs["synthetic_fixture"] = {"preset": "observational_confounded"}
        obs_res = analyze_transportability(obs)
        self.assertEqual(obs_res["estimators"]["iosw"]["weighting_scheme"], "iosw_x_iptw")
        self.assertAlmostEqual(obs_res["estimators"]["iosw"]["rd"], obs_res["estimators"]["or"]["rd"], places=6)
        self.assertAlmostEqual(obs_res["estimators"]["dr"]["rd"], obs_res["estimators"]["or"]["rd"], places=6)
        self.assertLess(abs(obs_res["estimators"]["dr"]["rd"] - obs_res["fixture_reference"]["target_theoretical_rd"]), 0.06)

    def test_syn_trn_01_cli_roundtrip_and_alias_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proto_path = root / "protocol.json"
            proto_path.write_bytes(json_bytes(EXAMPLE))

            # Validate protocol
            val = subprocess.run(
                [sys.executable, "-m", "emulatrx_tte", "validate-transportability-protocol", "--protocol", str(proto_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(val.returncode, 0, val.stderr)
            self.assertEqual(json.loads(val.stdout)["status"], "valid")

            # Generate synthetic SYN-S1-* and SYN-S0-* CSVs
            cohort_dir = root / "cohorts"
            syn = subprocess.run(
                [sys.executable, "-m", "emulatrx_tte", "synth-transportability", "--protocol", str(proto_path), "--out", str(cohort_dir)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(syn.returncode, 0, syn.stderr)
            self.assertTrue((cohort_dir / "source_cohort.csv").is_file())
            self.assertTrue((cohort_dir / "target_cohort.csv").is_file())

            # Run via CLI `transportability` with explicit CSVs AND via `transport-iosw` alias via emulatrx_tte.cli
            out_a = root / "run-a"
            out_b = root / "run-b"
            run_a = subprocess.run(
                [
                    sys.executable, "-m", "emulatrx_tte", "transportability",
                    "--protocol", str(proto_path),
                    "--source-cohort", str(cohort_dir / "source_cohort.csv"),
                    "--target-cohort", str(cohort_dir / "target_cohort.csv"),
                    "--out", str(out_a),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run_a.returncode, 0, run_a.stderr)
            run_b = subprocess.run(
                [
                    sys.executable, "-m", "emulatrx_tte.cli", "transport-iosw",
                    "--protocol", str(proto_path),
                    "--source-cohort", str(cohort_dir / "source_cohort.csv"),
                    "--target-cohort", str(cohort_dir / "target_cohort.csv"),
                    "--out", str(out_b),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run_b.returncode, 0, run_b.stderr)
            for fname in ("transportability_diagnostics.json", "transportability_estimates.json",
                          "transportability_comparison.svg", "transportability_report.html"):
                self.assertEqual(
                    hashlib.sha256((out_a / fname).read_bytes()).hexdigest(),
                    hashlib.sha256((out_b / fname).read_bytes()).hexdigest(),
                    fname,
                )
            # Scope-A manifest lists zero row-level CSVs
            manifest = json.loads((out_a / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(any(p.endswith(".csv") for p in manifest["output_paths"]))

            # Direct importable helper from emulatrx_tte.cli
            out_c = root / "run-c"
            direct = transportability_command(proto_path, out_c)
            self.assertAlmostEqual(direct["estimators"]["iosw"]["rd"], -0.129599, places=6)

    def test_syn_trn_02_unknown_sampling_design_and_ess_weight_gates(self) -> None:
        # 1. target_sampling_design == "unknown" MUST hide "目标总体 ATE" and show only "两合成样本重加权对比"
        unk = copy.deepcopy(EXAMPLE)
        unk["target_sampling_design"] = "unknown"
        unk["bootstrap_iterations"] = 40
        res_unk = analyze_transportability(unk)
        self.assertFalse(res_unk["target_population_ate_allowed"])
        self.assertTrue(res_unk["target_population_ate_label_suppressed"])
        self.assertEqual(res_unk["estimand_scope_label"], "两合成样本重加权对比")
        html_unk = render_transportability_report(res_unk)
        svg_unk = render_transportability_svg(res_unk)
        json_unk = json_bytes(res_unk).decode("utf-8")
        for label_name, content in (("json", json_unk), ("svg", svg_unk), ("html", html_unk)):
            self.assertNotIn("目标总体 ATE", content, label_name)
            self.assertNotIn("总体 ATE", content, label_name)
            self.assertIn("两合成样本重加权对比", content, label_name)

        # 2. min_ess_transport breach triggers exit 3 / TRANSPORT_ESS_OR_WEIGHT_BLOCKED with zero estimates
        ess_block = copy.deepcopy(EXAMPLE)
        ess_block["min_ess_transport"] = 250.0  # Example B ESS_transport = 196.327 < 250
        with self.assertRaises(GateBlockedError) as cm_ess:
            analyze_transportability(ess_block)
        self.assertEqual(cm_ess.exception.code, "TRANSPORT_ESS_OR_WEIGHT_BLOCKED")
        self.assertFalse(cm_ess.exception.diagnostics["ess_gate_ok"])
        self.assertTrue(cm_ess.exception.diagnostics["weight_gate_ok"])
        self.assertFalse(cm_ess.exception.diagnostics["transported_estimates_emitted"])
        self.assertNotIn("estimators", cm_ess.exception.diagnostics)

        # 3. max_transport_weight breach triggers exit 3 / TRANSPORT_ESS_OR_WEIGHT_BLOCKED with zero estimates
        w_block = copy.deepcopy(EXAMPLE)
        w_block["max_transport_weight"] = 2.0  # Example B max weight = 2.8125 > 2.0
        with self.assertRaises(GateBlockedError) as cm_w:
            analyze_transportability(w_block)
        self.assertEqual(cm_w.exception.code, "TRANSPORT_ESS_OR_WEIGHT_BLOCKED")
        self.assertFalse(cm_w.exception.diagnostics["weight_gate_ok"])
        self.assertFalse(cm_w.exception.diagnostics["transported_estimates_emitted"])
        self.assertEqual([f["code"] for f in cm_w.exception.gate_failures], ["TRANSPORT_WEIGHT_EXCEEDS_MAX"])

    def test_syn_trn_03_zero_overlap_exit3_and_static_fail_closed(self) -> None:
        # 1. Zero-overlap counterexample (X=2: target_n=130, source_n=0) -> CLI exit 3, explicit listing, ZERO estimates
        zero_proto = copy.deepcopy(EXAMPLE)
        zero_proto["effect_modifier_covariates"] = [{"name": "X", "type": "categorical", "assessed_day_offset": 0}]
        zero_proto["synthetic_fixture"] = {"preset": "zero_overlap_x2"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_path = root / "zero.json"
            p_path.write_bytes(json_bytes(zero_proto))
            out_dir = root / "zero-out"
            proc = subprocess.run(
                [sys.executable, "-m", "emulatrx_tte", "transportability", "--protocol", str(p_path), "--out", str(out_dir)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 3, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["error_code"], "TRANSPORT_POSITIVITY_VIOLATION")
            self.assertEqual(payload["gate_status"], "blocked")
            diag = json.loads((out_dir / "transportability_diagnostics.json").read_text(encoding="utf-8"))
            self.assertFalse(diag["positivity_ok"])
            self.assertFalse(diag["auto_trimming_applied"])
            self.assertFalse(diag["transported_estimates_emitted"])
            self.assertEqual(len(diag["missing_reference_subgroups"]), 1)
            missing = diag["missing_reference_subgroups"][0]
            self.assertEqual(missing["label"], "X=2")
            self.assertEqual(missing["target_n"], 130)
            self.assertEqual(missing["source_n"], 0)
            self.assertEqual(missing["reason"], "ZERO_SOURCE_SUPPORT")
            # ZERO transported point estimates written!
            self.assertFalse((out_dir / "transportability_estimates.json").exists())
            self.assertFalse((out_dir / "transportability_comparison.svg").exists())
            blocked_html = (out_dir / "transportability_report.html").read_text(encoding="utf-8")
            self.assertIn("TRANSPORT_POSITIVITY_VIOLATION", blocked_html)
            self.assertIn("X=2", blocked_html)
            self.assertIn("130", blocked_html)
            self.assertNotIn("transport-estimates", blocked_html)

            # OUTPUT_EXISTS fail-closed without modifying existing files
            before_bytes = (out_dir / "transportability_diagnostics.json").read_bytes()
            dup = subprocess.run(
                [sys.executable, "-m", "emulatrx_tte", "transportability", "--protocol", str(p_path), "--out", str(out_dir)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dup.returncode, 2)
            self.assertEqual(json.loads(dup.stderr)["code"], "OUTPUT_EXISTS")
            self.assertEqual((out_dir / "transportability_diagnostics.json").read_bytes(), before_bytes)

        # 2. Continuous covariate out-of-support zero-overlap -> TRANSPORT_POSITIVITY_VIOLATION
        cont_proto = copy.deepcopy(EXAMPLE)
        cont_proto.pop("synthetic_fixture")
        cont_proto["effect_modifier_covariates"] = [{"name": "age_z", "type": "continuous", "assessed_day_offset": -7}]
        src_rows = [
            {"synthetic_case_id": f"SYN-S1-{i:04d}", "treatment": i % 2, "outcome": (i % 3 == 0) * 1, "age_z": -1.0 + 0.05 * (i % 40)}
            for i in range(1, 81)
        ]
        tgt_rows = [
            {"synthetic_case_id": f"SYN-S0-{i:04d}", "age_z": 3.5 if i <= 15 else 0.0}
            for i in range(1, 81)
        ]
        with self.assertRaises(GateBlockedError) as cm_cont:
            analyze_transportability(cont_proto, source_rows=src_rows, target_rows=tgt_rows)
        self.assertEqual(cm_cont.exception.code, "TRANSPORT_POSITIVITY_VIOLATION")
        self.assertEqual(cm_cont.exception.diagnostics["missing_reference_subgroups"][0]["target_n"], 15)
        self.assertEqual(cm_cont.exception.diagnostics["missing_reference_subgroups"][0]["reason"], "OUTSIDE_SOURCE_CONTINUOUS_SUPPORT")

        # 3. Static fail-closed checks: missing gate params, post-t0 covariates, non-SYN/user_cohort, row keys
        for mutator, expected_code in (
            (lambda p: p.pop("min_ess_transport"), "MISSING_TRANSPORT_GATE_PARAMETER"),
            (lambda p: p.pop("max_transport_weight"), "MISSING_TRANSPORT_GATE_PARAMETER"),
            (lambda p: p.pop("target_sampling_design"), "MISSING_TRANSPORT_GATE_PARAMETER"),
            (lambda p: p["effect_modifier_covariates"][0].update(assessed_day_offset=7), "POST_TIME_ZERO_COVARIATE_PROHIBITED"),
            (lambda p: p["effect_modifier_covariates"][0].update(name="post_t0_biomarker"), "POST_TIME_ZERO_COVARIATE_PROHIBITED"),
            (lambda p: p.update(data_mode="user_cohort"), "TRANSPORTABILITY_SYNTHETIC_ONLY"),
            (lambda p: p.update(raw_records=[]), "ROW_LEVEL_DATA_PROHIBITED"),
        ):
            with self.subTest(expected_code=expected_code):
                mut = copy.deepcopy(EXAMPLE)
                mutator(mut)
                with self.assertRaises(ContractError) as cm:
                    validate_transportability_protocol(mut)
                self.assertEqual(cm.exception.code, expected_code)

        # 4. CSV-level non-SYN-* IDs, post-t0 sidecar offset, and PII columns fail-closed
        good_src = "synthetic_case_id,treatment,outcome,X\nSYN-S1-0001,1,0,0\nSYN-S1-0002,0,1,1\n"
        good_tgt = "synthetic_case_id,X\nSYN-S0-0001,0\nSYN-S0-0002,1\n"
        bad_id_tgt = "synthetic_case_id,X\nPAT-0001,0\nSYN-S0-0002,1\n"
        with self.assertRaises(ContractError) as cm_id:
            analyze_transportability(EXAMPLE, source_csv=good_src, target_csv=bad_id_tgt)
        self.assertEqual(cm_id.exception.code, "TRANSPORTABILITY_SYNTHETIC_ONLY")

        swapped_src = "synthetic_case_id,treatment,outcome,X\nSYN-S0-0001,1,0,0\nSYN-S0-0002,0,1,1\n"
        with self.assertRaises(ContractError) as cm_swap:
            analyze_transportability(EXAMPLE, source_csv=swapped_src, target_csv=good_tgt)
        self.assertEqual(cm_swap.exception.code, "TRANSPORTABILITY_SYNTHETIC_ONLY")

        post_t0_csv = "synthetic_case_id,treatment,outcome,X,X__assessed_day_offset\nSYN-S1-0001,1,0,0,14\nSYN-S1-0002,0,1,1,0\n"
        with self.assertRaises(ContractError) as cm_post:
            analyze_transportability(EXAMPLE, source_csv=post_t0_csv, target_csv=good_tgt)
        self.assertEqual(cm_post.exception.code, "POST_TIME_ZERO_COVARIATE_PROHIBITED")

        pii_csv = "synthetic_case_id,X,姓名\nSYN-S0-0001,0,张三\nSYN-S0-0002,1,李四\n"
        with self.assertRaises(ContractError) as cm_pii:
            analyze_transportability(EXAMPLE, source_csv=good_src, target_csv=pii_csv)
        self.assertEqual(cm_pii.exception.code, "PII_COLUMN_PROHIBITED")

    def test_syn_trn_03_04_rest_csrf_mcp_isolation_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "web").write_text("w" * 40, encoding="utf-8")
            (root / "mcp").write_text("m" * 40, encoding="utf-8")
            env = {
                "EMULATRX_RUNS_DIR": str(root / "runs"),
                "EMULATRX_WEB_PASSWORD_FILE": str(root / "web"),
                "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp"),
                "EMULATRX_ALLOWED_HOSTS": "testserver",
                "EMULATRX_CODE_COMMIT": "c" * 40,
                "EMULATRX_CODE_DIRTY": "false",
                "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
                "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "1",
            }
            with patch.dict(os.environ, env):
                from emulatrx_preview import app
                from emulatrx_preview.isolation_guard import verify_synthetic_run_dir

                service = importlib.reload(app)
                web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
                mcp_auth = {"Authorization": "Bearer " + "m" * 40, "Accept": "application/json, text/event-stream"}
                endpoint = "/api/v1/tte/transportability/run-synthetic"

                fast_proto = copy.deepcopy(EXAMPLE)
                fast_proto["bootstrap_iterations"] = 40

                with TestClient(service.app) as client:
                    # Cross-origin CSRF blocked with HTTP 403 ORIGIN_MISMATCH and ZERO disk writes
                    csrf_origin = client.post(
                        endpoint,
                        headers={**web_auth, "Origin": "https://evil.example"},
                        json={"protocol": fast_proto},
                    )
                    self.assertEqual((csrf_origin.status_code, csrf_origin.json()["code"]), (403, "ORIGIN_MISMATCH"))
                    csrf_ref = client.post(
                        endpoint,
                        headers={**web_auth, "Referer": "https://evil.example/page"},
                        json={"protocol": fast_proto},
                    )
                    self.assertEqual((csrf_ref.status_code, csrf_ref.json()["code"]), (403, "ORIGIN_MISMATCH"))

                    # Non-synthetic / user_cohort, missing gate param, post-t0, raw_records rejected with zero disk writes
                    user_proto = copy.deepcopy(fast_proto)
                    user_proto["data_mode"] = "user_cohort"
                    self.assertEqual(
                        client.post(endpoint, headers=web_auth, json={"protocol": user_proto}).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.post(endpoint, headers=web_auth, json={"protocol": fast_proto, "data_mode": "user_cohort"}).status_code,
                        403,
                    )
                    missing_gate = copy.deepcopy(fast_proto)
                    missing_gate.pop("min_ess_transport")
                    self.assertEqual(
                        client.post(endpoint, headers=web_auth, json={"protocol": missing_gate}).status_code,
                        422,
                    )
                    post_t0 = copy.deepcopy(fast_proto)
                    post_t0["effect_modifier_covariates"][0]["assessed_day_offset"] = 1
                    self.assertEqual(
                        client.post(endpoint, headers=web_auth, json={"protocol": post_t0}).status_code,
                        422,
                    )
                    self.assertEqual(
                        client.post(endpoint, headers=web_auth, json={"protocol": fast_proto, "raw_records": []}).status_code,
                        422,
                    )
                    self.assertEqual(list((root / "runs").glob("[0-9a-f]" * 32)), [])

                    # Same-origin passed REST run
                    passed = client.post(
                        endpoint,
                        headers={**web_auth, "Origin": "http://testserver"},
                        json={"protocol": fast_proto},
                    )
                    self.assertEqual(passed.status_code, 200, passed.text)
                    body = passed.json()
                    run_id = body["run_id"]
                    self.assertEqual(body["gate_status"], "passed")
                    self.assertAlmostEqual(body["estimates"]["estimators"]["iosw"]["rd"], -0.129599, places=6)
                    self.assertEqual(client.get(f"/runs/{run_id}", headers=web_auth).status_code, 200)
                    rep = client.get(f"/runs/{run_id}/report", headers=web_auth)
                    self.assertEqual(rep.status_code, 200)
                    self.assertIn("双层可交换性", rep.text)
                    self.assertEqual(client.get(f"/runs/{run_id}/executive-dossier", headers=web_auth).status_code, 200)

                    # Scope-A manifest & isolation_guard verification (zero row-level export!)
                    manifest_resp = client.get(f"/api/runs/{run_id}/manifest", headers=web_auth)
                    self.assertEqual(manifest_resp.status_code, 200, manifest_resp.text)
                    artifact_names = {entry["name"] for entry in manifest_resp.json()["artifacts"]}
                    self.assertIn("transportability_estimates.json", artifact_names)
                    self.assertIn("transportability_diagnostics.json", artifact_names)
                    self.assertIn("transportability_comparison.svg", artifact_names)
                    self.assertIn("transportability_report.html", artifact_names)
                    self.assertFalse(any(name.endswith(".csv") for name in artifact_names))
                    verify_synthetic_run_dir(service.runner._path(run_id))

                    # Zero-overlap REST run returns HTTP 409 blocked with zero estimates & passes isolation_guard
                    zero_proto = copy.deepcopy(fast_proto)
                    zero_proto["effect_modifier_covariates"] = [{"name": "X", "type": "categorical", "assessed_day_offset": 0}]
                    zero_proto["synthetic_fixture"] = {"preset": "zero_overlap_x2"}
                    blocked = client.post(endpoint, headers=web_auth, json={"protocol": zero_proto})
                    self.assertEqual(blocked.status_code, 409, blocked.text)
                    b_json = blocked.json()
                    self.assertEqual(b_json["error_code"], "TRANSPORT_POSITIVITY_VIOLATION")
                    self.assertNotIn("estimates", b_json)
                    self.assertEqual(b_json["diagnostics"]["missing_reference_subgroups"][0]["label"], "X=2")
                    self.assertEqual(b_json["diagnostics"]["missing_reference_subgroups"][0]["target_n"], 130)
                    b_dir = service.runner._path(b_json["run_id"])
                    self.assertFalse((b_dir / "transportability_estimates.json").exists())
                    self.assertFalse((b_dir / "transportability_comparison.svg").exists())
                    verify_synthetic_run_dir(b_dir)

                    # MCP schema resource & canonical tool call + result summary
                    res_list = client.post(
                        "/mcp",
                        headers=mcp_auth,
                        json={"jsonrpc": "2.0", "id": 1, "method": "resources/list", "params": {}},
                    )
                    self.assertIn("emulatrx://schemas/tte-transportability-v1", res_list.text)
                    mcp_run = client.post(
                        "/mcp",
                        headers=mcp_auth,
                        json={
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "run_transportability_iosw", "arguments": {"protocol": fast_proto}},
                        },
                    )
                    self.assertEqual(mcp_run.status_code, 200, mcp_run.text)
                    self.assertIn("transportability_iosw", mcp_run.text)
                    self.assertIn("-0.129599", mcp_run.text)
                    mcp_summary = client.post(
                        "/mcp",
                        headers=mcp_auth,
                        json={
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {"name": "get_tte_result_summary", "arguments": {"run_id": run_id}},
                        },
                    )
                    self.assertEqual(mcp_summary.status_code, 200)
                    self.assertIn("side_by_side_comparison", mcp_summary.text)

                    # SYN-TRN-04: EMULATRX_ENABLE_TRANSPORTABILITY=0 disables CLI, REST, artifact reads, and MCP!
                    with patch.dict(os.environ, {"EMULATRX_ENABLE_TRANSPORTABILITY": "0"}):
                        off_rest = client.post(endpoint, headers=web_auth, json={"protocol": fast_proto})
                        self.assertEqual((off_rest.status_code, off_rest.json()["code"]), (503, "TRANSPORTABILITY_DISABLED"))
                        self.assertEqual(
                            client.get(f"/runs/{run_id}/report", headers=web_auth).status_code,
                            503,
                        )
                        self.assertEqual(
                            client.get(f"/runs/{run_id}/artifacts/transportability_estimates.json", headers=web_auth).status_code,
                            503,
                        )
                        self.assertEqual(
                            client.get(f"/api/dual-runs/{run_id}", headers=web_auth).status_code,
                            503,
                        )
                        off_mcp = client.post(
                            "/mcp",
                            headers=mcp_auth,
                            json={
                                "jsonrpc": "2.0",
                                "id": 4,
                                "method": "tools/call",
                                "params": {"name": "run_transportability_iosw", "arguments": {"protocol": fast_proto}},
                            },
                        )
                        self.assertIn("TRANSPORTABILITY_DISABLED", off_mcp.text)

                        p_file = root / "rollback.json"
                        p_file.write_bytes(json_bytes(fast_proto))
                        off_out = root / "rollback-out"
                        off_cli = subprocess.run(
                            [sys.executable, "-m", "emulatrx_tte", "transportability", "--protocol", str(p_file), "--out", str(off_out)],
                            cwd=ROOT,
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(off_cli.returncode, 2)
                        self.assertEqual(json.loads(off_cli.stderr)["code"], "TRANSPORTABILITY_DISABLED")
                        self.assertFalse(off_out.exists())

    def test_syn_trn_04_ci_shards_inventory_zero_orphans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inv_path = Path(tmp) / "inventory.json"
            proc = subprocess.run(
                [sys.executable, "scripts/tte_ci_shards.py", "inventory", str(inv_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            inv = json.loads(inv_path.read_text(encoding="utf-8"))
            self.assertIn("test_transportability.py", inv["patterns"])
            self.assertTrue(any(tid.startswith("test_transportability.") for tid in inv["test_ids"]))


if __name__ == "__main__":
    unittest.main()
