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

    def test_r1_blocking_1_joint_zero_overlap_above_256_target_cells(self) -> None:
        """Exact Round-1 Blocking #1 reproducer: 3x7 categorical design (343 > 256 target cells), source missing (6,6,6)."""
        proto = copy.deepcopy(EXAMPLE)
        proto.pop("synthetic_fixture")
        proto["effect_modifier_covariates"] = [
            {"name": "C1", "type": "categorical", "assessed_day_offset": 0},
            {"name": "C2", "type": "categorical", "assessed_day_offset": 0},
            {"name": "C3", "type": "categorical", "assessed_day_offset": 0},
        ]
        proto["bootstrap_iterations"] = 20

        source_rows: list[dict] = []
        target_rows: list[dict] = []
        src_idx = 0
        tgt_idx = 0
        for c1 in range(7):
            for c2 in range(7):
                for c3 in range(7):
                    tgt_idx += 1
                    target_rows.append(
                        {
                            "synthetic_case_id": f"SYN-S0-{tgt_idx:04d}",
                            "C1": str(c1),
                            "C2": str(c2),
                            "C3": str(c3),
                        }
                    )
                    if (c1, c2, c3) == (6, 6, 6):
                        continue
                    for arm in (0, 1):
                        src_idx += 1
                        source_rows.append(
                            {
                                "synthetic_case_id": f"SYN-S1-{src_idx:04d}",
                                "treatment": arm,
                                "outcome": (src_idx + arm) % 2,
                                "C1": str(c1),
                                "C2": str(c2),
                                "C3": str(c3),
                            }
                        )

        with self.assertRaises(GateBlockedError) as cm:
            analyze_transportability(proto, source_rows=source_rows, target_rows=target_rows)
        self.assertEqual(cm.exception.code, "TRANSPORT_POSITIVITY_VIOLATION")
        diag = cm.exception.diagnostics
        self.assertFalse(diag["positivity_ok"])
        self.assertFalse(diag["transported_estimates_emitted"])
        self.assertFalse(diag["auto_trimming_applied"])
        self.assertEqual(diag["overlap_diagnostics"]["joint_cells_evaluated"], 343)
        self.assertEqual(diag["overlap_diagnostics"]["joint_cells_missing_count"], 1)
        self.assertEqual(len(diag["missing_reference_subgroups"]), 1)
        missing = diag["missing_reference_subgroups"][0]
        self.assertEqual(missing["scope"], "joint")
        self.assertEqual(missing["subgroup"], {"C1": "6", "C2": "6", "C3": "6"})
        self.assertEqual(missing["source_n"], 0)
        self.assertEqual(missing["source_treated_n"], 0)
        self.assertEqual(missing["source_control_n"], 0)
        self.assertEqual(missing["reason"], "ZERO_SOURCE_SUPPORT")
        self.assertEqual(missing["target_n"], "<5")
        self.assertIsNone(missing["target_proportion"])

        # Verify CLI also fails closed with exit 3 and emits zero estimate artifacts.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_path = root / "proto_343.json"
            s_path = root / "src_343.csv"
            t_path = root / "tgt_343.csv"
            out_dir = root / "out_343"
            p_path.write_bytes(json_bytes(proto))
            s_lines = ["synthetic_case_id,treatment,outcome,C1,C2,C3"] + [
                f"{r['synthetic_case_id']},{r['treatment']},{r['outcome']},{r['C1']},{r['C2']},{r['C3']}"
                for r in source_rows
            ]
            t_lines = ["synthetic_case_id,C1,C2,C3"] + [
                f"{r['synthetic_case_id']},{r['C1']},{r['C2']},{r['C3']}"
                for r in target_rows
            ]
            s_path.write_text("\n".join(s_lines) + "\n", encoding="utf-8")
            t_path.write_text("\n".join(t_lines) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable, "-m", "emulatrx_tte", "transportability",
                    "--protocol", str(p_path),
                    "--source-cohort", str(s_path),
                    "--target-cohort", str(t_path),
                    "--out", str(out_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 3, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["error_code"], "TRANSPORT_POSITIVITY_VIOLATION")
            self.assertFalse((out_dir / "transportability_estimates.json").exists())
            self.assertFalse((out_dir / "transportability_comparison.svg").exists())

    def test_r1_blocking_2_early_rollback_before_io_and_run_id_probing(self) -> None:
        """Round-1 Blocking #2: early rollback on dedicated/artifact/CLI paths + kind-gated isolation for unrelated runs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_proto = root / "does-not-exist.json"
            off_env = {**os.environ, "EMULATRX_ENABLE_TRANSPORTABILITY": "0"}

            # 1. CLI validate/synth/transportability with nonexistent file -> exit 2 TRANSPORTABILITY_DISABLED (not INPUT_IO_ERROR)
            for cmd in (
                [sys.executable, "-m", "emulatrx_tte", "validate-transportability-protocol", "--protocol", str(missing_proto)],
                [sys.executable, "-m", "emulatrx_tte", "synth-transportability", "--protocol", str(missing_proto), "--out", str(root / "o1")],
                [sys.executable, "-m", "emulatrx_tte", "transportability", "--protocol", str(missing_proto), "--out", str(root / "o2")],
            ):
                with self.subTest(cmd=cmd[3]):
                    proc = subprocess.run(cmd, cwd=ROOT, env=off_env, capture_output=True, text=True, check=False)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertEqual(json.loads(proc.stderr)["code"], "TRANSPORTABILITY_DISABLED")

            # 2-4. REST + MCP: create one transportability_iosw run and one unrelated exposure_misclassification_qba run while enabled
            (root / "web").write_text("w" * 40, encoding="utf-8")
            (root / "mcp").write_text("m" * 40, encoding="utf-8")
            base_env = {
                "EMULATRX_RUNS_DIR": str(root / "runs"),
                "EMULATRX_WEB_PASSWORD_FILE": str(root / "web"),
                "EMULATRX_MCP_TOKEN_FILE": str(root / "mcp"),
                "EMULATRX_ALLOWED_HOSTS": "testserver",
                "EMULATRX_CODE_COMMIT": "c" * 40,
                "EMULATRX_CODE_DIRTY": "false",
                "EMULATRX_ENABLE_TRANSPORTABILITY": "1",
                "EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA": "1",
            }
            exp_qba_proto = json.loads(
                (ROOT / "examples/tte_exposure_misclassification_v1.json").read_text(encoding="utf-8")
            )
            with patch.dict(os.environ, base_env):
                from emulatrx_preview import app

                service = importlib.reload(app)
                web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
                mcp_auth = {"Authorization": "Bearer " + "m" * 40, "Accept": "application/json, text/event-stream"}
                with TestClient(service.app) as client:
                    fast_proto = copy.deepcopy(EXAMPLE)
                    fast_proto["bootstrap_iterations"] = 20
                    trn_resp = client.post(
                        "/api/v1/tte/transportability/run-synthetic",
                        headers={**web_auth, "Origin": "http://testserver"},
                        json={"protocol": fast_proto},
                    )
                    self.assertEqual(trn_resp.status_code, 200, trn_resp.text)
                    trn_id = trn_resp.json()["run_id"]

                    qba_resp = client.post(
                        "/api/v1/tte/exposure-misclassification-qba",
                        headers=web_auth,
                        json={"protocol": exp_qba_proto},
                    )
                    self.assertEqual(qba_resp.status_code, 200, qba_resp.text)
                    qba_id = qba_resp.json()["run_id"]

                    # While enabled: dedicated transportability GET routes succeed for transportability runs and 404 for other kinds
                    for path in (
                        f"/api/v1/tte/transportability/runs/{trn_id}",
                        f"/api/v1/tte/transportability/runs/{trn_id}/report",
                        f"/api/v1/tte/transportability/runs/{trn_id}/manifest",
                        f"/api/v1/tte/transportability/runs/{trn_id}/artifacts/transportability_estimates.json",
                    ):
                        with self.subTest(enabled_dedicated=path):
                            ok = client.get(path, headers=web_auth)
                            self.assertEqual(ok.status_code, 200, (path, ok.text))
                    for cross_kind in (
                        f"/api/v1/tte/transportability/runs/{qba_id}",
                        f"/api/v1/tte/transportability/runs/{qba_id}/report",
                        f"/api/v1/tte/transportability/runs/{qba_id}/manifest",
                        f"/api/v1/tte/transportability/runs/{qba_id}/artifacts/exposure_misclassification_qba.json",
                    ):
                        with self.subTest(cross_kind_dedicated=cross_kind):
                            nf = client.get(cross_kind, headers=web_auth)
                            self.assertEqual(nf.status_code, 404, (cross_kind, nf.text))

                    # Now disable transportability only (EMULATRX_ENABLE_TRANSPORTABILITY=0)
                    with patch.dict(os.environ, {"EMULATRX_ENABLE_TRANSPORTABILITY": "0"}):
                        # 2. Dedicated POST (malformed JSON) & dedicated GET routes (malformed + nonexistent run_id) -> 503 BEFORE probing
                        post_bad = client.post(
                            "/api/v1/tte/transportability/run-synthetic",
                            headers={**web_auth, "Origin": "http://testserver", "Content-Type": "application/json"},
                            content=b"{not-valid-json",
                        )
                        self.assertEqual((post_bad.status_code, post_bad.json()["code"]), (503, "TRANSPORTABILITY_DISABLED"))

                        for path in (
                            "/api/v1/tte/transportability/runs/malformed!!id",
                            "/api/v1/tte/transportability/runs/malformed!!id/report",
                            "/api/v1/tte/transportability/runs/malformed!!id/manifest",
                            "/api/v1/tte/transportability/runs/malformed!!id/artifacts/transportability_estimates.json",
                            f"/api/v1/tte/transportability/runs/{'0' * 32}",
                            f"/api/v1/tte/transportability/runs/{'0' * 32}/manifest",
                            f"/api/v1/tte/transportability/runs/{trn_id}",
                        ):
                            with self.subTest(disabled_dedicated=path):
                                resp = client.get(path, headers=web_auth)
                                self.assertEqual(resp.status_code, 503, (path, resp.text))
                                self.assertEqual(resp.json()["code"], "TRANSPORTABILITY_DISABLED")

                        # 3. Shared REST & MCP artifact reads for transportability_* names -> 503 / TRANSPORTABILITY_DISABLED BEFORE run_id probing
                        for path in (
                            "/runs/malformed!!id/artifacts/transportability_estimates.json",
                            f"/runs/{'0' * 32}/artifacts/transportability_diagnostics.json",
                            "/runs/malformed!!id/artifacts/transportability_report.html",
                        ):
                            with self.subTest(disabled_shared_artifact=path):
                                resp = client.get(path, headers=web_auth)
                                self.assertEqual(resp.status_code, 503, (path, resp.text))
                                self.assertEqual(resp.json()["code"], "TRANSPORTABILITY_DISABLED")

                        for tool_name, arguments in (
                            ("run_transportability_iosw", {"protocol": {"bad": True}}),
                            ("export_tte_artifact", {"run_id": "malformed!!id", "artifact_name": "transportability_diagnostics.json"}),
                            ("export_tte_artifact", {"run_id": "0" * 32, "artifact_name": "transportability_estimates.json"}),
                            ("read_tte_artifact", {"run_id": "malformed!!id", "name": "transportability_diagnostics.json"}),
                            ("read_tte_artifact", {"run_id": "0" * 32, "name": "transportability_report.html"}),
                        ):
                            with self.subTest(disabled_mcp_early=tool_name, args=arguments):
                                mcp_resp = client.post(
                                    "/mcp",
                                    headers=mcp_auth,
                                    json={
                                        "jsonrpc": "2.0",
                                        "id": 99,
                                        "method": "tools/call",
                                        "params": {"name": tool_name, "arguments": arguments},
                                    },
                                )
                                self.assertEqual(mcp_resp.status_code, 200)
                                self.assertIn("TRANSPORTABILITY_DISABLED", mcp_resp.text)
                                self.assertNotIn("RUN_NOT_FOUND", mcp_resp.text)
                                self.assertNotIn("INVALID_RUN_ID", mcp_resp.text)

                        # 4a. Shared polymorphic reads for an existing transportability_iosw run -> 503 / TRANSPORTABILITY_DISABLED
                        for path in (
                            f"/runs/{trn_id}",
                            f"/runs/{trn_id}/report",
                            f"/runs/{trn_id}/executive-dossier",
                            f"/api/dual-runs/{trn_id}",
                            f"/api/runs/{trn_id}/manifest",
                        ):
                            with self.subTest(disabled_polymorphic_trn=path):
                                resp = client.get(path, headers=web_auth)
                                self.assertEqual(resp.status_code, 503, (path, resp.text))
                                self.assertEqual(resp.json()["code"], "TRANSPORTABILITY_DISABLED")

                        for tool_name in (
                            "get_tte_run_status",
                            "get_tte_run",
                            "get_tte_result_summary",
                            "get_tte_artifact_manifest",
                        ):
                            with self.subTest(disabled_mcp_trn=tool_name):
                                mcp_resp = client.post(
                                    "/mcp",
                                    headers=mcp_auth,
                                    json={
                                        "jsonrpc": "2.0",
                                        "id": 100,
                                        "method": "tools/call",
                                        "params": {"name": tool_name, "arguments": {"run_id": trn_id}},
                                    },
                                )
                                self.assertEqual(mcp_resp.status_code, 200)
                                self.assertIn("TRANSPORTABILITY_DISABLED", mcp_resp.text)

                        # 4b. Unrelated non-transportability run MUST keep working cleanly when EMULATRX_ENABLE_TRANSPORTABILITY=0
                        for path in (
                            f"/runs/{qba_id}",
                            f"/runs/{qba_id}/report",
                            f"/api/dual-runs/{qba_id}",
                            f"/api/runs/{qba_id}/manifest",
                            f"/runs/{qba_id}/artifacts/exposure_misclassification_qba.json",
                        ):
                            with self.subTest(unrelated_rest_still_works=path):
                                resp = client.get(path, headers=web_auth)
                                self.assertEqual(resp.status_code, 200, (path, resp.text))
                                self.assertNotIn("TRANSPORTABILITY_DISABLED", resp.text)

                        for tool_name, arguments in (
                            ("get_tte_run_status", {"run_id": qba_id}),
                            ("get_tte_run", {"run_id": qba_id}),
                            ("get_tte_result_summary", {"run_id": qba_id}),
                            ("get_tte_artifact_manifest", {"run_id": qba_id}),
                            ("export_tte_artifact", {"run_id": qba_id, "artifact_name": "exposure_misclassification_qba.json", "mode": "json"}),
                            ("read_tte_artifact", {"run_id": qba_id, "name": "exposure_misclassification_qba.json"}),
                        ):
                            with self.subTest(unrelated_mcp_still_works=tool_name):
                                mcp_resp = client.post(
                                    "/mcp",
                                    headers=mcp_auth,
                                    json={
                                        "jsonrpc": "2.0",
                                        "id": 101,
                                        "method": "tools/call",
                                        "params": {"name": tool_name, "arguments": arguments},
                                    },
                                )
                                self.assertEqual(mcp_resp.status_code, 200)
                                self.assertNotIn("TRANSPORTABILITY_DISABLED", mcp_resp.text)
                                self.assertNotIn('"isError":true', mcp_resp.text.replace(" ", ""))

    def test_r1_blocking_3_small_cell_primary_and_complementary_masking(self) -> None:
        """Exact Round-1 Blocking #3 reproducer: 100/100 cohort with target X=1 (n=1) cannot be back-calculated."""
        proto = copy.deepcopy(EXAMPLE)
        proto.pop("synthetic_fixture")
        proto["min_ess_transport"] = 10.0
        proto["max_transport_weight"] = 10.0
        proto["bootstrap_iterations"] = 20

        # Source: N1=100 (X=0: 50 [A=1:25, A=0:25], X=1: 50 [A=1:25, A=0:25]); all outcome cells >= 5
        source_rows: list[dict] = []
        idx = 0
        for x_val in (0, 1):
            for arm in (0, 1):
                for j in range(25):
                    idx += 1
                    outcome = 1 if j < (8 if arm == 0 else (6 if x_val == 0 else 5)) else 0
                    source_rows.append(
                        {
                            "synthetic_case_id": f"SYN-S1-{idx:04d}",
                            "treatment": arm,
                            "outcome": outcome,
                            "X": x_val,
                        }
                    )
        # Target: N0=100 (X=0: 99, X=1: 1)
        target_rows = [
            {"synthetic_case_id": f"SYN-S0-{i:04d}", "X": 1 if i == 1 else 0}
            for i in range(1, 101)
        ]

        res = analyze_transportability(proto, source_rows=source_rows, target_rows=target_rows)
        diag = res["diagnostics"]
        self.assertTrue(diag["small_cell_masking"]["applied"])
        self.assertEqual(diag["small_cell_masking"]["threshold"], 5)
        self.assertFalse(diag["small_cell_masking"]["source_masked"])
        self.assertTrue(diag["small_cell_masking"]["target_masked"])
        self.assertFalse(diag["small_cell_masking"]["outcome_masked"])
        self.assertEqual(diag["small_cell_masking"]["outcome_masking_scopes"], [])
        self.assertIsInstance(diag["small_cell_masking"]["reason"], str)
        # Redundant target total suppressed so N0 - X0_n subtraction is impossible
        self.assertEqual(diag["sample_sizes"]["target_n"], "suppressed")
        x_strata = {row["level"]: row for row in diag["overlap_diagnostics"]["strata_by_covariate"]["X"]}
        # Primary masking on X=1 (n=1 -> "<5") and complementary masking on X=0 (n=99 -> "suppressed")
        self.assertEqual(x_strata["1"]["target_n"], "<5")
        self.assertIsNone(x_strata["1"]["target_proportion"])
        self.assertEqual(x_strata["0"]["target_n"], "suppressed")
        self.assertIsNone(x_strata["0"]["target_proportion"])
        # Derived covariate balance and weight diagnostics cannot invert 1/100 or 1/50
        bal = diag["covariate_balance"][0]
        self.assertTrue(bal["small_cell_masked"])
        self.assertIsNone(bal["target_mean"])
        self.assertIsNone(bal["source_iosw_weighted_mean"])
        self.assertIsNone(bal["abs_smd_unweighted"])
        self.assertIsNone(bal["abs_smd_iosw_weighted"])
        wdiag = diag["weight_diagnostics"]
        self.assertTrue(wdiag["small_cell_masked"])
        self.assertIsNone(wdiag["ess_transport"])
        self.assertIsNone(wdiag["min_transport_weight_observed"])
        self.assertIsNone(wdiag["max_transport_weight_observed"])
        self.assertIsNone(wdiag["max_sampling_propensity_source"])
        self.assertEqual(wdiag["stratum_weights"]["X"], {"0": None, "1": None})

        # Verify neither JSON nor HTML discloses 1, 99, 0.01, 0.99, 0.02, 1.98, or 0.980392
        diag_json = json_bytes(diag).decode("utf-8")
        html_doc = render_transportability_report(res)
        self.assertIn("&lt;5", html_doc)
        self.assertIn("已互补遮蔽", html_doc)
        for forbidden_token in ('"target_n": 1', '"target_n": 99', "0.01", "0.99", "0.02", "1.98", "0.980392"):
            self.assertNotIn(forbidden_token, diag_json, forbidden_token)
        for forbidden_html in (">99 (", ">1 (", "N=100）；协议", "0.010", "0.990", "0.020000", "1.980000"):
            self.assertNotIn(forbidden_html, html_doc, forbidden_html)

        # Also verify exact source_n=0 is preserved in zero-overlap gate even when missing target subgroup has 1..4 subjects
        zero_small_proto = copy.deepcopy(proto)
        zero_small_proto["effect_modifier_covariates"] = [{"name": "X", "type": "categorical", "assessed_day_offset": 0}]
        tgt_zero_small = [
            {"synthetic_case_id": f"SYN-S0-{i:04d}", "X": "2" if i <= 2 else ("1" if i <= 52 else "0")}
            for i in range(1, 101)
        ]
        src_cat = [{**r, "X": str(r["X"])} for r in source_rows]
        with self.assertRaises(GateBlockedError) as cm_zs:
            analyze_transportability(zero_small_proto, source_rows=src_cat, target_rows=tgt_zero_small)
        self.assertEqual(cm_zs.exception.code, "TRANSPORT_POSITIVITY_VIOLATION")
        zs_diag = cm_zs.exception.diagnostics
        self.assertEqual(zs_diag["sample_sizes"]["target_n"], "suppressed")
        self.assertEqual(zs_diag["missing_reference_subgroups"][0]["label"], "X=2")
        self.assertEqual(zs_diag["missing_reference_subgroups"][0]["source_n"], 0)
        self.assertEqual(zs_diag["missing_reference_subgroups"][0]["target_n"], "<5")
        self.assertIsNone(zs_diag["missing_reference_subgroups"][0]["target_proportion"])
        zs_html = render_transportability_report(None, zs_diag)
        self.assertIn("X=2", zs_html)
        self.assertIn("&lt;5", zs_html)
        self.assertIn("0 (A=1:0, A=0:0)", zs_html)

    def test_r2_blocking_b3_stratum_parent_source_n_and_multi_level_masking(self) -> None:
        """Exact Round-2 B3 reproducer #1: 100/100 cohort with X=1 (source_n=6, treated=1, control=5) cannot invert 6-5=1."""
        proto = copy.deepcopy(EXAMPLE)
        proto.pop("synthetic_fixture")
        proto["min_ess_transport"] = 10.0
        proto["max_transport_weight"] = 10.0
        proto["bootstrap_iterations"] = 20

        # Source N1=100: X=0 has 94 (A=1: 49, A=0: 45); X=1 has 6 (A=1: 1, A=0: 5)
        source_rows: list[dict] = []
        idx = 0
        for x_val, a1_n, a0_n in ((0, 49, 45), (1, 1, 5)):
            for arm, count in ((1, a1_n), (0, a0_n)):
                for j in range(count):
                    idx += 1
                    outcome = 1 if (j % 3 == 0) else 0
                    source_rows.append(
                        {
                            "synthetic_case_id": f"SYN-S1-{idx:04d}",
                            "treatment": arm,
                            "outcome": outcome,
                            "X": x_val,
                        }
                    )
        # Target N0=100: X=0 has 70, X=1 has 30 (all >= 5)
        target_rows = [
            {"synthetic_case_id": f"SYN-S0-{i:04d}", "X": 1 if i <= 30 else 0}
            for i in range(1, 101)
        ]

        res = analyze_transportability(proto, source_rows=source_rows, target_rows=target_rows)
        diag = res["diagnostics"]
        self.assertTrue(diag["small_cell_masking"]["applied"])
        self.assertTrue(diag["small_cell_masking"]["source_masked"])
        self.assertFalse(diag["small_cell_masking"]["target_masked"])
        # Source totals suppressed so N1 - X0 cannot recover X1
        self.assertEqual(diag["sample_sizes"]["source_n"], "suppressed")
        self.assertEqual(diag["sample_sizes"]["source_treated_n"], "suppressed")
        self.assertEqual(diag["sample_sizes"]["source_control_n"], "suppressed")
        # Both X=1 parent source_n (6) and companion X=0 parent source_n (94) & arms suppressed
        x_strata = {row["level"]: row for row in diag["overlap_diagnostics"]["strata_by_covariate"]["X"]}
        self.assertEqual(x_strata["1"]["source_n"], "suppressed")
        self.assertIsNone(x_strata["1"]["source_proportion"])
        self.assertEqual(x_strata["1"]["source_treated_n"], "<5")
        self.assertEqual(x_strata["1"]["source_control_n"], "suppressed")
        self.assertEqual(x_strata["0"]["source_n"], "suppressed")
        self.assertIsNone(x_strata["0"]["source_proportion"])
        self.assertEqual(x_strata["0"]["source_treated_n"], "suppressed")
        self.assertEqual(x_strata["0"]["source_control_n"], "suppressed")

        full_json = json_bytes(res).decode("utf-8")
        html_doc = render_transportability_report(res)
        svg_doc = render_transportability_svg(res)
        self.assertIn("&lt;5", html_doc)
        self.assertIn("已互补遮蔽", html_doc)
        for forbidden_json in (
            '"source_n": 6',
            '"source_n": 94',
            '"source_treated_n": 1',
            '"source_treated_n": 49',
            '"source_control_n": 5',
            '"source_control_n": 45',
            '"source_proportion": 0.06',
            '"source_proportion": 0.94',
        ):
            self.assertNotIn(forbidden_json, full_json, forbidden_json)
        for forbidden_html in (">6 (", ">94 (", "A=1:1", "A=0:5", "A=1:49", "A=0:45", "N=100，A=1:50"):
            self.assertNotIn(forbidden_html, html_doc, forbidden_html)
        self.assertIn("<svg", svg_doc)

        # 3-level categorical: X=2 has (6, treated=1, control=5); both X=2 parent (6) and companion X=1 (34) suppressed
        cat3_proto = copy.deepcopy(proto)
        cat3_proto["effect_modifier_covariates"] = [{"name": "X", "type": "categorical", "assessed_day_offset": 0}]
        src3: list[dict] = []
        idx = 0
        for lvl, a1_n, a0_n in (("0", 30, 30), ("1", 19, 15), ("2", 1, 5)):
            for arm, count in ((1, a1_n), (0, a0_n)):
                for j in range(count):
                    idx += 1
                    src3.append(
                        {
                            "synthetic_case_id": f"SYN-S1-{idx:04d}",
                            "treatment": arm,
                            "outcome": 1 if (j % 2 == 0) else 0,
                            "X": lvl,
                        }
                    )
        tgt3 = [
            {"synthetic_case_id": f"SYN-S0-{i:04d}", "X": "0" if i <= 40 else ("1" if i <= 80 else "2")}
            for i in range(1, 101)
        ]
        res3 = analyze_transportability(cat3_proto, source_rows=src3, target_rows=tgt3)
        s3 = {row["level"]: row for row in res3["diagnostics"]["overlap_diagnostics"]["strata_by_covariate"]["X"]}
        self.assertEqual(s3["2"]["source_n"], "suppressed")
        self.assertEqual(s3["2"]["source_treated_n"], "<5")
        self.assertEqual(s3["2"]["source_control_n"], "suppressed")
        self.assertEqual(s3["1"]["source_n"], "suppressed")
        self.assertEqual(s3["1"]["source_treated_n"], "suppressed")
        self.assertEqual(s3["1"]["source_control_n"], "suppressed")
        self.assertEqual(res3["diagnostics"]["sample_sizes"]["source_n"], "suppressed")

        # Zero-overlap preservation: X=3 has source_n=0 while X=2 still has (6, 1, 5)
        tgt3_zero = tgt3 + [{"synthetic_case_id": f"SYN-S0-{i:04d}", "X": "3"} for i in range(101, 121)]
        with self.assertRaises(GateBlockedError) as cm_z:
            analyze_transportability(cat3_proto, source_rows=src3, target_rows=tgt3_zero)
        self.assertEqual(cm_z.exception.code, "TRANSPORT_POSITIVITY_VIOLATION")
        z_diag = cm_z.exception.diagnostics
        self.assertEqual(z_diag["missing_reference_subgroups"][0]["label"], "X=3")
        self.assertEqual(z_diag["missing_reference_subgroups"][0]["source_n"], 0)
        self.assertEqual(z_diag["missing_reference_subgroups"][0]["source_treated_n"], 0)
        self.assertEqual(z_diag["missing_reference_subgroups"][0]["source_control_n"], 0)
        z_strata = {row["level"]: row for row in z_diag["overlap_diagnostics"]["strata_by_covariate"]["X"]}
        self.assertEqual(z_strata["3"]["source_n"], 0)
        self.assertEqual(z_strata["2"]["source_n"], "suppressed")
        self.assertEqual(z_strata["2"]["source_treated_n"], "<5")
        z_html = render_transportability_report(None, z_diag)
        self.assertIn("0 (A=1:0, A=0:0)", z_html)
        self.assertNotIn(">6 (", z_html)

    def test_r2_blocking_b3_outcome_small_cell_risk_and_denominator_masking(self) -> None:
        """Exact Round-2 B3 reproducer #2: 40/40 cohort with 20 treated & 19 events (1 non-event) suppresses 0.95 & denom."""
        proto = copy.deepcopy(EXAMPLE)
        proto.pop("synthetic_fixture")
        proto["min_ess_transport"] = 10.0
        proto["max_transport_weight"] = 10.0
        proto["bootstrap_iterations"] = 20

        # Source N1=40: X=0 (A=1: 10 [10 events], A=0: 10 [5 events]); X=1 (A=1: 10 [9 events, 1 non-event], A=0: 10 [5 events])
        # Overall A=1: 20 subjects, 19 events (1 non-event -> crude risk 0.95); A=0: 20 subjects, 10 events (crude risk 0.50)
        source_rows: list[dict] = []
        idx = 0
        for x_val, a1_ev, a0_ev in ((0, 10, 5), (1, 9, 5)):
            for arm, ev_n in ((1, a1_ev), (0, a0_ev)):
                for j in range(10):
                    idx += 1
                    source_rows.append(
                        {
                            "synthetic_case_id": f"SYN-S1-{idx:04d}",
                            "treatment": arm,
                            "outcome": 1 if j < ev_n else 0,
                            "X": x_val,
                        }
                    )
        # Target N0=40: X=0: 20, X=1: 20
        target_rows = [
            {"synthetic_case_id": f"SYN-S0-{i:04d}", "X": 1 if i <= 20 else 0}
            for i in range(1, 41)
        ]

        res = analyze_transportability(proto, source_rows=source_rows, target_rows=target_rows)
        diag = res["diagnostics"]
        self.assertTrue(diag["small_cell_masking"]["applied"])
        self.assertEqual(diag["small_cell_masking"]["threshold"], 5)
        self.assertTrue(diag["small_cell_masking"]["source_masked"])
        self.assertFalse(diag["small_cell_masking"]["target_masked"])
        self.assertTrue(diag["small_cell_masking"]["outcome_masked"])
        self.assertIn("overall_arm", diag["small_cell_masking"]["outcome_masking_scopes"])
        self.assertIsInstance(diag["small_cell_masking"]["reason"], str)
        # Source denominators suppressed globally and per stratum so n=20 cannot be recovered
        self.assertEqual(diag["sample_sizes"]["source_n"], "suppressed")
        self.assertEqual(diag["sample_sizes"]["source_treated_n"], "suppressed")
        self.assertEqual(diag["sample_sizes"]["source_control_n"], "suppressed")
        for st in diag["overlap_diagnostics"]["strata_by_covariate"]["X"]:
            self.assertEqual(st["source_n"], "suppressed")
            self.assertIsNone(st["source_proportion"])
            self.assertEqual(st["source_treated_n"], "suppressed")
            self.assertEqual(st["source_control_n"], "suppressed")

        # Source arm crude/adjusted risks, RD, RR and transported arm risks/RR suppressed
        src_s = res["source_sample"]
        self.assertTrue(src_s["outcome_small_cell_masked"])
        for key in (
            "crude_risk_treated",
            "crude_risk_control",
            "crude_rd",
            "crude_rr",
            "ci_95_crude_rd",
            "se_crude_rd",
            "adjusted_or_risk_treated",
            "adjusted_or_risk_control",
            "adjusted_or_rd",
            "adjusted_or_rr",
        ):
            self.assertIsNone(src_s[key], key)
        for est_key in ("iosw", "or", "dr"):
            est = res["estimators"][est_key]
            self.assertTrue(est["outcome_small_cell_masked"])
            self.assertIsNone(est["risk_treated"])
            self.assertIsNone(est["risk_control"])
            self.assertIsNone(est["rd"])
            self.assertIsNone(est["rr"])
            self.assertIsNone(est["ci_95_rd"])
            self.assertIsNone(est["se_rd"])
        self.assertIsNone(res["estimator_agreement"]["max_abs_rd_divergence"])

        # Neither JSON, SVG, nor HTML leaks 0.95 / 0.9500 / denominator 20
        full_json = json_bytes(res).decode("utf-8")
        svg_doc = render_transportability_svg(res)
        html_doc = render_transportability_report(res)
        for forbidden in ("0.95", '"source_treated_n": 20', '"source_control_n": 20', '"source_n": 40'):
            self.assertNotIn(forbidden, full_json, forbidden)
        for forbidden_html in ("0.9500", "0.95", "A=1:20", "A=0:20", "N=40，"):
            self.assertNotIn(forbidden_html, html_doc, forbidden_html)
        self.assertNotIn("0.95", svg_doc)
        self.assertNotIn("<circle", svg_doc)
        self.assertEqual(svg_doc.count("已遮蔽(&lt;5)"), 4)
        self.assertIn("已遮蔽 (&lt;5 结局单元)", html_doc)
        self.assertIn("<svg", svg_doc)

        # Degenerate control arm (0/20 events) + 19/20 treated events: even transported RD=0.95 is suppressed
        deg_source = [
            {**r, "outcome": 0 if r["treatment"] == 0 else r["outcome"]}
            for r in source_rows
        ]
        deg_res = analyze_transportability(proto, source_rows=deg_source, target_rows=target_rows)
        for est_key in ("iosw", "or", "dr"):
            self.assertIsNone(deg_res["estimators"][est_key]["rd"])
        deg_blob = (
            json_bytes(deg_res).decode("utf-8")
            + render_transportability_svg(deg_res)
            + render_transportability_report(deg_res)
        )
        self.assertNotIn("0.95", deg_blob)

        # 2x2 stratum-outcome inversion guard: overall A=1 has 14/20 (>=5), but X=1, A=1 has 9/10 (1 non-event)
        strat_source: list[dict] = []
        idx = 0
        for x_val, a1_ev, a0_ev in ((0, 5, 5), (1, 9, 5)):
            for arm, ev_n in ((1, a1_ev), (0, a0_ev)):
                for j in range(10):
                    idx += 1
                    strat_source.append(
                        {
                            "synthetic_case_id": f"SYN-S1-{idx:04d}",
                            "treatment": arm,
                            "outcome": 1 if j < ev_n else 0,
                            "X": x_val,
                        }
                    )
        tgt_skew = [
            {"synthetic_case_id": f"SYN-S0-{i:04d}", "X": 1 if i <= 30 else 0}
            for i in range(1, 41)
        ]
        strat_res = analyze_transportability(proto, source_rows=strat_source, target_rows=tgt_skew)
        self.assertTrue(strat_res["diagnostics"]["small_cell_masking"]["outcome_masked"])
        self.assertIsNone(strat_res["source_sample"]["crude_risk_treated"])
        self.assertIsNone(strat_res["estimators"]["iosw"]["risk_treated"])
        self.assertEqual(strat_res["diagnostics"]["sample_sizes"]["source_treated_n"], "suppressed")

    def test_r3_blocking_b3_three_level_linear_inversion_probe(self) -> None:
        """Exact Round-3 B3 reproducer: 3-level X with (20,20)/(25,15)/(10,10), target (30,40,30), events (6,10,1)."""
        proto = copy.deepcopy(EXAMPLE)
        proto.pop("synthetic_fixture")
        proto["effect_modifier_covariates"] = [{"name": "X", "type": "categorical", "assessed_day_offset": 0}]
        proto["min_ess_transport"] = 10.0
        proto["max_transport_weight"] = 10.0
        proto["bootstrap_iterations"] = 20

        source_rows: list[dict] = []
        idx = 0
        # Source strata: X=0 (A=1: 20 [6 ev], A=0: 20 [10 ev]), X=1 (A=1: 25 [10 ev], A=0: 15 [8 ev]), X=2 (A=1: 10 [1 ev], A=0: 10 [5 ev])
        for lvl, a1_n, a1_ev, a0_n, a0_ev in (
            ("0", 20, 6, 20, 10),
            ("1", 25, 10, 15, 8),
            ("2", 10, 1, 10, 5),
        ):
            for arm, count, ev_n in ((1, a1_n, a1_ev), (0, a0_n, a0_ev)):
                for j in range(count):
                    idx += 1
                    source_rows.append(
                        {
                            "synthetic_case_id": f"SYN-S1-{idx:04d}",
                            "treatment": arm,
                            "outcome": 1 if j < ev_n else 0,
                            "X": lvl,
                        }
                    )
        # Target strata: (30, 40, 30)
        target_rows: list[dict] = []
        t_idx = 0
        for lvl, count in (("0", 30), ("1", 40), ("2", 30)):
            for _ in range(count):
                t_idx += 1
                target_rows.append({"synthetic_case_id": f"SYN-S0-{t_idx:04d}", "X": lvl})

        res = analyze_transportability(proto, source_rows=source_rows, target_rows=target_rows)
        diag = res["diagnostics"]
        masking = diag["small_cell_masking"]
        self.assertTrue(masking["applied"])
        self.assertTrue(masking["source_masked"])
        self.assertFalse(masking["target_masked"])
        self.assertTrue(masking["outcome_masked"])
        self.assertIn("marginal_discrete_stratum_arm", masking["outcome_masking_scopes"])
        self.assertNotIn("overall_arm", masking["outcome_masking_scopes"])
        self.assertTrue(masking["reason"])

        # All source totals and stratum/arm denominators suppressed so 3x3 inversion is impossible
        self.assertEqual(diag["sample_sizes"]["source_n"], "suppressed")
        self.assertEqual(diag["sample_sizes"]["source_treated_n"], "suppressed")
        self.assertEqual(diag["sample_sizes"]["source_control_n"], "suppressed")
        for st in diag["overlap_diagnostics"]["strata_by_covariate"]["X"]:
            self.assertEqual(st["source_n"], "suppressed")
            self.assertIsNone(st["source_proportion"])
            self.assertEqual(st["source_treated_n"], "suppressed")
            self.assertEqual(st["source_control_n"], "suppressed")

        # All outcome risks, RDs, RRs, CIs, SEs suppressed across source_sample & IOSW/OR/DR
        src_s = res["source_sample"]
        for key in (
            "crude_risk_treated",
            "crude_risk_control",
            "crude_rd",
            "crude_rr",
            "ci_95_crude_rd",
            "se_crude_rd",
            "adjusted_or_risk_treated",
            "adjusted_or_risk_control",
            "adjusted_or_rd",
            "adjusted_or_rr",
        ):
            self.assertIsNone(src_s[key], key)
        for est_key in ("iosw", "or", "dr"):
            est = res["estimators"][est_key]
            for key in ("risk_treated", "risk_control", "rd", "rr", "ci_95_rd", "se_rd"):
                self.assertIsNone(est[key], (est_key, key))
        self.assertIsNone(res["estimator_agreement"]["max_abs_rd_divergence"])

        # Verify JSON, HTML, and SVG leak none of 0.3091, 0.2909, 0.2800, or stratum arm denominators
        full_json = json_bytes(res).decode("utf-8")
        html_doc = render_transportability_report(res)
        svg_doc = render_transportability_svg(res)
        for forbidden_json in (
            "0.309091",
            "0.290909",
            "0.28",
            '"source_treated_n": 20',
            '"source_treated_n": 25',
            '"source_treated_n": 10',
            '"source_control_n": 15',
            '"source_control_n": 10',
        ):
            self.assertNotIn(forbidden_json, full_json, forbidden_json)
        for forbidden_html in ("0.3091", "0.2909", "0.2800", "A=1:20", "A=1:25", "A=1:10", "N=100，A=1:55"):
            self.assertNotIn(forbidden_html, html_doc, forbidden_html)
        self.assertNotIn("<circle", svg_doc)
        self.assertEqual(svg_doc.count("已遮蔽(&lt;5)"), 4)
        self.assertIn("已遮蔽 (&lt;5 结局单元)", html_doc)

    def test_r3_blocking_b3_multivariable_joint_partition_outcome_small_cell(self) -> None:
        """Round-3 B3 multivariable 2x2 joint partition: marginals >= 11, single joint cell has 1..4 events or non-events."""
        proto = copy.deepcopy(EXAMPLE)
        proto.pop("synthetic_fixture")
        proto["effect_modifier_covariates"] = [
            {"name": "C1", "type": "categorical", "assessed_day_offset": 0},
            {"name": "C2", "type": "categorical", "assessed_day_offset": 0},
        ]
        proto["min_ess_transport"] = 10.0
        proto["max_transport_weight"] = 10.0
        proto["bootstrap_iterations"] = 20

        target_rows: list[dict] = []
        t_idx = 0
        for c1, c2, cnt in (("0", "0", 20), ("0", "1", 20), ("1", "0", 20), ("1", "1", 40)):
            for _ in range(cnt):
                t_idx += 1
                target_rows.append({"synthetic_case_id": f"SYN-S0-{t_idx:04d}", "C1": c1, "C2": c2})

        # Case A: joint cell (1,1) A=1 has 1 event (out of 10); Case B: joint cell (1,1) A=0 has 9 events (1 non-event)
        for case_name, cell_spec in (
            (
                "joint_small_events_a1",
                (("0", "0", 20, 10, 20, 10), ("0", "1", 20, 10, 20, 10), ("1", "0", 20, 10, 20, 10), ("1", "1", 10, 1, 10, 5)),
            ),
            (
                "joint_small_non_events_a0",
                (("0", "0", 20, 10, 20, 10), ("0", "1", 20, 10, 20, 10), ("1", "0", 20, 10, 20, 10), ("1", "1", 10, 5, 10, 9)),
            ),
        ):
            with self.subTest(case=case_name):
                source_rows: list[dict] = []
                idx = 0
                for c1, c2, a1_n, a1_ev, a0_n, a0_ev in cell_spec:
                    for arm, count, ev_n in ((1, a1_n, a1_ev), (0, a0_n, a0_ev)):
                        for j in range(count):
                            idx += 1
                            source_rows.append(
                                {
                                    "synthetic_case_id": f"SYN-S1-{idx:04d}",
                                    "treatment": arm,
                                    "outcome": 1 if j < ev_n else 0,
                                    "C1": c1,
                                    "C2": c2,
                                }
                            )
                res = analyze_transportability(proto, source_rows=source_rows, target_rows=target_rows)
                diag = res["diagnostics"]
                masking = diag["small_cell_masking"]
                self.assertTrue(masking["applied"])
                self.assertTrue(masking["source_masked"])
                self.assertTrue(masking["outcome_masked"])
                self.assertEqual(masking["outcome_masking_scopes"], ["joint_discrete_cell_arm"])
                self.assertEqual(diag["sample_sizes"]["source_n"], "suppressed")
                self.assertEqual(diag["sample_sizes"]["source_treated_n"], "suppressed")
                self.assertEqual(diag["sample_sizes"]["source_control_n"], "suppressed")
                for cname in ("C1", "C2"):
                    for st in diag["overlap_diagnostics"]["strata_by_covariate"][cname]:
                        self.assertEqual(st["source_n"], "suppressed")
                        self.assertIsNone(st["source_proportion"])
                        self.assertEqual(st["source_treated_n"], "suppressed")
                        self.assertEqual(st["source_control_n"], "suppressed")
                for jc in diag["overlap_diagnostics"]["joint_discrete_cells"]:
                    self.assertEqual(jc["source_n"], "suppressed")
                    self.assertEqual(jc["source_treated_n"], "suppressed")
                    self.assertEqual(jc["source_control_n"], "suppressed")
                self.assertIsNone(res["source_sample"]["crude_risk_treated"])
                self.assertIsNone(res["source_sample"]["crude_risk_control"])
                self.assertIsNone(res["source_sample"]["crude_rd"])
                for est_key in ("iosw", "or", "dr"):
                    self.assertIsNone(res["estimators"][est_key]["risk_treated"])
                    self.assertIsNone(res["estimators"][est_key]["risk_control"])
                    self.assertIsNone(res["estimators"][est_key]["rd"])
                svg_doc = render_transportability_svg(res)
                html_doc = render_transportability_report(res)
                self.assertNotIn("<circle", svg_doc)
                self.assertEqual(svg_doc.count("已遮蔽(&lt;5)"), 4)
                self.assertIn("已遮蔽 (&lt;5 结局单元)", html_doc)


if __name__ == "__main__":
    unittest.main()
