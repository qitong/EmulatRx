"""Unit and black-box integration tests for deterministic Chinese protocol export, MCP protocol rendering, Stage-6 resources, and the 6-stage guided skill."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from emulatrx_tte._common import ContractError

ROOT = Path(__file__).resolve().parents[1]
PREVIEW_PROTOCOL = json.loads((ROOT / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8"))
CCW_PROTOCOL = json.loads((ROOT / "examples" / "tte_grace_period_ccw_v1.json").read_text(encoding="utf-8"))


class ProtocolDocumentRendererTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def test_renders_static_landmark_and_ccw_protocols_deterministically_and_offline(self) -> None:
        from emulatrx_tte.protocol_doc import render_protocol_documents

        # 1. user_cohort + ingest_manifest + target_rct with alignment warnings
        user_proto = {
            "protocol_version": "1.0",
            "project_mode": "user_cohort",
            "study_title": "DeLLphi-304 启发 TTE：Tarlatamab vs SOC",
            "simulation_or_data_label": "自有脱敏队列真项目分析（来源文件：sclc_cohort.csv，观察性因果推断）",
            "eligibility": {"inclusion_criteria": [], "exclusion_criteria": []},
            "time_zero": {
                "anchor_event": "baseline_regimen_initiation",
                "day_offset": 0,
                "landmark_day": 0,
                "description": "目标策略起始基线日",
            },
            "treatment_strategies": [
                {"id": "arm_comparator", "label": "soc", "role": "control", "description": "regimen == 'soc'"},
                {"id": "arm_active", "label": "tarlatamab", "role": "active", "description": "regimen == 'tarlatamab'"},
            ],
            "assignment_mode": "observational_baseline",
            "followup": {"horizon_days": [180.0, 365.0], "administrative_end_day": 395.0},
            "outcomes": {
                "primary_event_code": 1,
                "competing_event_codes": [2],
                "censor_code": 0,
                "competing_event_handling": "explicit_cif_and_subdistribution",
            },
            "estimand": {
                "target_estimand": "ATO",
                "effect_measures": ["RD", "RR_CIF", "sHR", "csHR"],
                "diagnostic_gates": {
                    "max_abs_smd": 0.10,
                    "min_ess_ratio": 0.20,
                    "positivity_epsilon": 0.01,
                },
            },
            "covariates": [
                {"name": "age_years", "type": "continuous", "assessed_day_offset": 0, "description": "Source column: age_years"},
                {"name": "sex__M", "type": "binary", "assessed_day_offset": 0, "description": "One-hot indicator sex == 'M' (ref: 'F')"},
            ],
            "target_rct": {
                "nct_id": "NCT05740566",
                "brief_title": "Study Comparing Tarlatamab With Standard of Care Chemotherapy in Relapsed Small Cell Lung Cancer",
                "record_url": "https://clinicaltrials.gov/study/NCT05740566",
                "source": "clinicaltrials_gov_api_v2",
                "receipt_sha256": "fde315a452f6a91893702393b31a2139fa4ff93ecaecc0c9289608255cbfae2b",
                "primary_outcome_measure": "Overall Survival (OS)",
                "primary_outcome_timeframe": "Up to 18.5 months",
                "arm_alignment_status": "arm_mismatch_reference",
                "arm_alignment_warning": "双臂文本存在缩写截断，已由研究者显式确认以框架参考模式锁定时窗。",
                "overall_alignment_status": "protocol_divergent_reference",
                "protocol_alignment_warning": "随访窗以 365 天为核心评估截点。",
            },
        }
        ingest_manifest = {
            "source_mode": "user_cohort",
            "input_filename": "sclc_cohort.csv",
            "input_sha256": "a" * 64,
            "raw_row_count": 420,
            "eligible_row_count": 398,
            "arm_counts": {"arm_comparator": 210, "arm_active": 188},
            "zero_competing_events_notice": "当前队列未观察到竞争风险事件（event_code=2 为 0 例）：加权 Aalen–Johansen 退化为加权 1-KM。",
            "column_mapping": {
                "treatment_column": "regimen",
                "comparator_value": "soc",
                "active_value": "tarlatamab",
                "time_column": "os_days",
                "time_unit": "days",
                "outcome_column": "vital_status",
                "primary_event_values": ["1"],
                "competing_event_values": ["2"],
                "censor_values": ["0"],
            },
            "covariate_display_labels": {
                "age_years": "age_years",
                "sex__M": "sex = M（参照：F）",
            },
        }
        target_rct_extra = {
            "nct_id": "NCT05740566",
            "experimental_arms": ["Tarlatamab"],
            "comparator_arms": ["Standard of Care (Lurbinectedin, Topotecan, Amrubicin)"],
        }

        bundle_a = render_protocol_documents(user_proto, ingest_manifest=ingest_manifest, target_rct=target_rct_extra)
        bundle_b = render_protocol_documents(user_proto, ingest_manifest=ingest_manifest, target_rct=target_rct_extra)
        self.assertEqual(bundle_a["markdown"], bundle_b["markdown"])
        self.assertEqual(bundle_a["html"], bundle_b["html"])
        self.assertEqual(bundle_a["schema"], "tte-protocol-v1")
        self.assertEqual(bundle_a["design_mode"], "static")
        self.assertEqual(bundle_a["source_mode"], "user_cohort")

        for doc in (bundle_a["markdown"], bundle_a["html"]):
            for expected in (
                "一眼摘要",
                "NCT05740566",
                "fde315a452f6a91893702393b31a2139fa4ff93ecaecc0c9289608255cbfae2b",
                "Tarlatamab",
                "Overall Survival (OS)",
                "双臂文本存在缩写截断",
                "随访窗以 365 天为核心评估截点",
                "sclc_cohort.csv",
                "sex = M（参照：F）",
                "assessed_day_offset",
                "0.1",
                "0.2",
                "0.01",
                "ATO",
                "RD",
                "RR_CIF",
                "sHR",
                "csHR",
                "exit 3",
                bundle_a["protocol_sha256"],
            ):
                self.assertIn(expected, doc)

        self.assertNotRegex(bundle_a["html"].lower(), r"<script[^>]+src=")
        self.assertNotRegex(bundle_a["html"].lower(), r"<link[^>]+href=")
        self.assertNotIn("http://", bundle_a["html"].lower())

        # 2. simulated_cohort landmark mode
        sim_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        sim_proto["project_mode"] = "simulated_cohort"
        sim_proto["assignment_mode"] = "observational_landmark"
        sim_proto["time_zero"]["landmark_day"] = 30
        sim_bundle = render_protocol_documents(sim_proto)
        self.assertEqual(sim_bundle["design_mode"], "landmark")
        self.assertEqual(sim_bundle["source_mode"], "simulated_cohort")
        self.assertIn("30", sim_bundle["markdown"])
        self.assertIn("无数据模拟预演", sim_bundle["markdown"])
        self.assertIn("非临床疗效证据", sim_bundle["html"])

        # 3. synthetic_only static mode
        syn_bundle = render_protocol_documents(PREVIEW_PROTOCOL)
        self.assertEqual(syn_bundle["source_mode"], "synthetic_only")
        self.assertIn("非真实患者数据", syn_bundle["markdown"])

        # 4. tte-ccw-v1 bilateral grace-period CCW mode with time-varying covariates
        ccw_proto = copy.deepcopy(CCW_PROTOCOL)
        ccw_proto["covariates"]["time_varying_covariates"] = [
            {
                "name": "x_tv_dyspnea",
                "type": "binary",
                "offset_from_period_start_days": -1,
                "description": "期前呼吸困难恶化指标",
            }
        ]
        ccw_bundle = render_protocol_documents(ccw_proto)
        self.assertEqual(ccw_bundle["schema"], "tte-ccw-v1")
        self.assertEqual(ccw_bundle["design_mode"], "grace_period_ccw")
        self.assertEqual(ccw_bundle["source_mode"], "synthetic_only")
        gp = ccw_bundle["normalized_protocol"]["grace_period_spec"]
        m_g = int(round(float(gp["grace_period_days"]) / float(gp["period_length_days"])))
        k_tot = int(round(float(gp["max_followup_days"]) / float(gp["period_length_days"])))
        for doc in (ccw_bundle["markdown"], ccw_bundle["html"]):
            self.assertIn(f"m_g = {m_g}", doc)
            self.assertIn(f"K = {k_tot}", doc)
            self.assertIn("始终未启动", doc)
            self.assertIn("宽限期内启动", doc)
            self.assertIn("x_tv_dyspnea", doc)
            self.assertIn("治疗–混杂反馈", doc)
            self.assertIn("min_uncensored_subjects_per_clone", doc)
            self.assertIn("max_post_grace_smd", doc)

    def test_row_level_patient_data_is_rejected_fail_closed(self) -> None:
        from emulatrx_tte.protocol_doc import render_protocol_documents

        for bad_key in ("rows", "records", "patients", "ipd", "cohort_rows", "data_rows"):
            bad_proto = copy.deepcopy(PREVIEW_PROTOCOL)
            bad_proto[bad_key] = [{"subject_id": "P001", "age": 65}]
            with self.assertRaises(ContractError) as ctx:
                render_protocol_documents(bad_proto)
            self.assertEqual(ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

            with self.assertRaises(ContractError) as ctx2:
                render_protocol_documents(PREVIEW_PROTOCOL, ingest_manifest={bad_key: [{"id": 1}]})
            self.assertEqual(ctx2.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

    def test_xss_payloads_are_escaped_in_html_output(self) -> None:
        from emulatrx_tte.protocol_doc import render_protocol_documents

        xss_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        xss_payload = '<img src=x onerror=alert(1)><script>alert("xss")</script>'
        xss_proto["study_title"] = f"安全测试 {xss_payload}"
        xss_proto["covariates"][0]["description"] = f"协变量备注 {xss_payload}"
        xss_proto["target_rct"] = {
            "nct_id": "NCT01243424",
            "brief_title": f"RCT {xss_payload}",
            "record_url": "javascript:alert(1)",
            "arm_alignment_warning": f"警告 {xss_payload}",
        }
        bundle = render_protocol_documents(
            xss_proto,
            ingest_manifest={"covariate_display_labels": {"x_age_std": f"年龄 {xss_payload}"}},
        )
        html_out = bundle["html"]
        self.assertNotIn("<img src=x", html_out)
        self.assertNotIn("<script>alert", html_out)
        self.assertNotIn("javascript:alert", html_out)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html_out)

    def test_cli_render_protocol_atomic_publish_and_non_overwrite(self) -> None:
        out_dir = self.base / "cli_proto_doc"
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "emulatrx_tte",
                "render-protocol",
                "--protocol",
                str(ROOT / "examples" / "tte_preview_v1.json"),
                "--out",
                str(out_dir),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "EMULATRX_CODE_COMMIT": "c" * 40, "EMULATRX_CODE_DIRTY": "false"},
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        for fname in ("protocol_document.md", "protocol_document.html", "normalized_protocol.json", "run_manifest.json"):
            self.assertTrue((out_dir / fname).is_file(), fname)
        manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            manifest["output_paths"],
            ["normalized_protocol.json", "protocol_document.html", "protocol_document.md"],
        )
        for rel, sha in manifest["output_sha256"].items():
            self.assertEqual(sha, hashlib.sha256((out_dir / rel).read_bytes()).hexdigest())

        # Second invocation against existing --out fails closed with exit code 2 OUTPUT_EXISTS
        res_dup = subprocess.run(
            [
                sys.executable,
                "-m",
                "emulatrx_tte",
                "render-protocol",
                "--protocol",
                str(ROOT / "examples" / "tte_preview_v1.json"),
                "--out",
                str(out_dir),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "EMULATRX_CODE_COMMIT": "c" * 40, "EMULATRX_CODE_DIRTY": "false"},
        )
        self.assertEqual(res_dup.returncode, 2)
        self.assertIn("OUTPUT_EXISTS", res_dup.stderr)

    def test_passed_and_blocked_pipelines_bundle_protocol_documents_without_leaking_estimates(self) -> None:
        from emulatrx_tte.ccw import run_ccw_synthetic_pipeline
        from emulatrx_tte.pipeline import run_simulated_cohort_pipeline, run_synthetic_pipeline

        env_patch = mock.patch.dict(
            os.environ,
            {"EMULATRX_CODE_COMMIT": "d" * 40, "EMULATRX_CODE_DIRTY": "false"},
        )
        with env_patch:
            # 1. Passed static/simulated pipeline
            sim_proto = copy.deepcopy(PREVIEW_PROTOCOL)
            sim_proto["project_mode"] = "simulated_cohort"
            sim_proto_path = self.base / "sim_proto.json"
            sim_proto_path.write_text(json.dumps(sim_proto), encoding="utf-8")
            sim_out = self.base / "sim_passed"
            _, sim_code = run_simulated_cohort_pipeline(
                sim_proto_path,
                seed=42,
                cases=400,
                bootstrap_iterations=15,
                out_dir=sim_out,
            )
            self.assertEqual(sim_code, 0)
            sim_man = json.loads((sim_out / "run_manifest.json").read_text(encoding="utf-8"))
            for doc_name in ("protocol_document.md", "protocol_document.html"):
                self.assertTrue((sim_out / doc_name).is_file())
                self.assertIn(doc_name, sim_man["output_paths"])
                self.assertEqual(
                    sim_man["output_sha256"][doc_name],
                    hashlib.sha256((sim_out / doc_name).read_bytes()).hexdigest(),
                )

            # 2. Gate-blocked static pipeline (exit 3): keeps protocol_document.md/.html, omits estimates.json
            blk_proto = copy.deepcopy(PREVIEW_PROTOCOL)
            blk_proto["estimand"]["diagnostic_gates"]["positivity_epsilon"] = 0.49
            blk_proto_path = self.base / "blk_proto.json"
            blk_proto_path.write_text(json.dumps(blk_proto), encoding="utf-8")
            blk_out = self.base / "syn_blocked"
            _, blk_code = run_synthetic_pipeline(
                blk_proto_path,
                seed=11,
                cases=250,
                weight_method="overlap",
                bootstrap_iterations=15,
                out_dir=blk_out,
            )
            self.assertEqual(blk_code, 3)
            self.assertTrue((blk_out / "protocol_document.md").is_file())
            self.assertTrue((blk_out / "protocol_document.html").is_file())
            self.assertFalse((blk_out / "estimates.json").exists())
            self.assertFalse((blk_out / "weighted_cohort.csv").exists())
            blk_man = json.loads((blk_out / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("protocol_document.md", blk_man["output_paths"])
            self.assertIn("protocol_document.html", blk_man["output_paths"])
            self.assertNotIn("estimates.json", blk_man["output_paths"])

            # 3. Passed & gate-blocked synthetic CCW CLI pipelines (emulatrx_tte/ccw.py remains byte-frozen)
            from emulatrx_tte.__main__ import main as tte_cli_main
            import io
            from contextlib import redirect_stderr, redirect_stdout

            ccw_ok_proto_path = self.base / "ccw_ok_proto.json"
            ccw_ok_proto_path.write_text(json.dumps(CCW_PROTOCOL), encoding="utf-8")
            ccw_ok_out = self.base / "ccw_passed"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                ccw_ok_code = tte_cli_main(
                    [
                        "run-ccw-synthetic",
                        "--protocol",
                        str(ccw_ok_proto_path),
                        "--seed",
                        "42",
                        "--cases",
                        "600",
                        "--bootstrap-iterations",
                        "12",
                        "--out",
                        str(ccw_ok_out),
                    ]
                )
            self.assertEqual(ccw_ok_code, 0)
            ccw_ok_man = json.loads((ccw_ok_out / "run_manifest.json").read_text(encoding="utf-8"))
            for doc_name in ("protocol_document.md", "protocol_document.html"):
                self.assertTrue((ccw_ok_out / doc_name).is_file())
                self.assertIn(doc_name, ccw_ok_man["output_paths"])
                self.assertEqual(
                    ccw_ok_man["output_sha256"][doc_name],
                    hashlib.sha256((ccw_ok_out / doc_name).read_bytes()).hexdigest(),
                )

            ccw_blk_proto = copy.deepcopy(CCW_PROTOCOL)
            ccw_blk_proto["diagnostic_gates"]["min_ess_ratio"] = 0.999
            ccw_blk_proto_path = self.base / "ccw_blk_proto.json"
            ccw_blk_proto_path.write_text(json.dumps(ccw_blk_proto), encoding="utf-8")
            ccw_blk_out = self.base / "ccw_blocked"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                ccw_blk_code = tte_cli_main(
                    [
                        "run-ccw-synthetic",
                        "--protocol",
                        str(ccw_blk_proto_path),
                        "--seed",
                        "42",
                        "--cases",
                        "400",
                        "--bootstrap-iterations",
                        "10",
                        "--out",
                        str(ccw_blk_out),
                    ]
                )
            self.assertEqual(ccw_blk_code, 3)
            self.assertTrue((ccw_blk_out / "protocol_document.md").is_file())
            self.assertTrue((ccw_blk_out / "protocol_document.html").is_file())
            self.assertFalse((ccw_blk_out / "ccw_estimates.json").exists())
            ccw_blk_man = json.loads((ccw_blk_out / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("protocol_document.md", ccw_blk_man["output_paths"])
            self.assertIn("protocol_document.html", ccw_blk_man["output_paths"])
            self.assertNotIn("ccw_estimates.json", ccw_blk_man["output_paths"])


class McpProtocolRenderAndGuidedSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        import importlib
        from starlette.testclient import TestClient

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / "web_pw").write_text("w" * 40, encoding="utf-8")
        (self.base / "shared_mcp").write_text("s" * 40, encoding="utf-8")
        self.user_tokens = {
            "zhangsan": "z" * 40,
            "lisi": "l" * 40,
        }
        (self.base / "user_tokens.json").write_text(json.dumps(self.user_tokens), encoding="utf-8")
        self.allow_dir = self.base / "allowed_ingest"
        self.allow_dir.mkdir()

        patch = mock.patch.dict(
            os.environ,
            {
                "EMULATRX_RUNS_DIR": str(self.base / "runs"),
                "EMULATRX_WEB_PASSWORD_FILE": str(self.base / "web_pw"),
                "EMULATRX_MCP_TOKEN_FILE": str(self.base / "shared_mcp"),
                "EMULATRX_MCP_USER_TOKENS_FILE": str(self.base / "user_tokens.json"),
                "EMULATRX_ALLOWED_HOSTS": "testserver",
                "EMULATRX_OFFLINE_RCT_CATALOG": "1",
                "EMULATRX_MCP_ALLOWED_INGEST_DIR": str(self.allow_dir),
                "EMULATRX_CODE_COMMIT": "e" * 40,
                "EMULATRX_CODE_DIRTY": "false",
                "EMULATRX_ENABLE_PROTOCOL_DOC": "1",
            },
        )
        patch.start()
        self.addCleanup(patch.stop)

        from emulatrx_preview import app

        self.service = importlib.reload(app)
        self.client = TestClient(self.service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def _headers(self, user: str = "zhangsan") -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.user_tokens[user]}",
            "X-EmulatRx-User": user,
            "Accept": "application/json, text/event-stream",
        }

    def mcp_call(self, name: str, arguments: dict, *, user: str = "zhangsan", rpc_id: int = 1) -> dict:
        resp = self.client.post(
            "/mcp",
            headers=self._headers(user),
            json={"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        if body.get("result", {}).get("isError"):
            raise AssertionError(resp.text)
        return json.loads(body["result"]["content"][0]["text"])

    def mcp_error(self, name: str, arguments: dict, *, user: str = "zhangsan") -> str:
        resp = self.client.post(
            "/mcp",
            headers=self._headers(user),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertTrue(resp.json()["result"]["isError"], resp.text)
        return resp.text

    def test_http_mcp_pre_run_post_run_blocked_export_and_readonly_resources(self) -> None:
        # Check readonly Stage-6 resources over HTTP /mcp
        res_list = self.client.post(
            "/mcp",
            headers=self._headers("zhangsan"),
            json={"jsonrpc": "2.0", "id": 10, "method": "resources/list"},
        )
        self.assertEqual(res_list.status_code, 200, res_list.text)
        for uri in (
            "emulatrx://schemas/tte-benchmark-v1",
            "emulatrx://guides/multiuser-upload-and-stages",
        ):
            self.assertIn(uri, res_list.text)
            r_read = self.client.post(
                "/mcp",
                headers=self._headers("zhangsan"),
                json={"jsonrpc": "2.0", "id": 11, "method": "resources/read", "params": {"uri": uri}},
            )
            self.assertEqual(r_read.status_code, 200, r_read.text)
            if uri.endswith("tte-benchmark-v1"):
                self.assertIn("tte-benchmark-v1", r_read.text)
                self.assertIn("ipd_used", r_read.text)
            else:
                self.assertIn("issue_upload_ticket", r_read.text)
                self.assertIn("render_tte_protocol_document", r_read.text)
                self.assertIn("benchmark_rct_and_negative_control", r_read.text)
                self.assertIn("0700", r_read.text)

        # Pre-run Mode A1: direct protocol dict (both tte-protocol-v1 and tte-ccw-v1)
        pre_static = self.mcp_call(
            "render_tte_protocol_document",
            {"protocol": PREVIEW_PROTOCOL, "output_format": "markdown"},
        )
        self.assertEqual(pre_static["schema"], "tte-protocol-v1")
        self.assertIsNotNone(pre_static["markdown"])
        self.assertIsNone(pre_static["html"])
        self.assertIn("两策略竞争风险目标试验模拟教学方案", pre_static["markdown"])

        pre_ccw = self.mcp_call(
            "render_tte_protocol_document",
            {"protocol": CCW_PROTOCOL, "output_format": "both"},
        )
        self.assertEqual(pre_ccw["schema"], "tte-ccw-v1")
        self.assertEqual(pre_ccw["design_mode"], "grace_period_ccw")
        self.assertIn("始终未启动", pre_ccw["markdown"])
        self.assertIn("宽限期内启动", pre_ccw["html"])

        # Pre-run Mode A2: draft+render with landmark & confirmed alignment
        pre_draft = self.mcp_call(
            "render_tte_protocol_document",
            {
                "design_mode": "landmark",
                "nct_id": "NCT01243424",
                "pico": {"intervention": "Linagliptin", "comparator": "Glimepiride"},
                "confirm_arm_mismatch": True,
                "confirm_protocol_mismatch": True,
            },
        )
        self.assertEqual(pre_draft["design_mode"], "landmark")
        self.assertIn("NCT01243424", pre_draft["markdown"])

        # Post-run Mode B1: user_cohort run -> run_id render + available_artifacts + export_tte_artifact + Web download
        ingested = self.mcp_call("ingest_cohort_session", {"sample_id": "t2dm_cv_carolina"}, user="zhangsan")
        started = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "user_cohort",
                "session_id": ingested["session_id"],
                "nct_id": "NCT01243424",
                "column_mapping": ingested["default_mapping"],
                "bootstrap_iterations": 20,
                "confirm_arm_mismatch": True,
                "confirm_protocol_mismatch": True,
                "wait_seconds": 30,
            },
            user="zhangsan",
        )
        run_id = started["run_id"]
        self.assertEqual(started["state"], "completed")
        st = self.mcp_call("get_tte_run_status", {"run_id": run_id}, user="zhangsan")
        self.assertIn("protocol_document.md", st["artifacts"])
        self.assertIn("protocol_document.html", st["artifacts"])

        post_doc = self.mcp_call("render_tte_protocol_document", {"run_id": run_id}, user="zhangsan")
        self.assertEqual(post_doc["source_mode"], "user_cohort")
        exp_md = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "protocol_document.md", "mode": "text"},
            user="zhangsan",
        )
        exp_html = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "protocol_document.html", "mode": "text"},
            user="zhangsan",
        )
        self.assertEqual(exp_md["sha256"], post_doc["markdown_sha256"])
        self.assertEqual(exp_html["sha256"], post_doc["html_sha256"])

        web_dl = self.client.get(
            f"/runs/{run_id}/artifacts/protocol_document.md",
            headers={"Authorization": f"Bearer {self.user_tokens['zhangsan']}"},
        )
        self.assertEqual(web_dl.status_code, 200)
        self.assertEqual(hashlib.sha256(web_dl.content).hexdigest(), post_doc["markdown_sha256"])

        # Post-run Mode B2: CCW run + gate-blocked synthetic run via runner
        ccw_run = self.mcp_call(
            "run_grace_period_ccw",
            {"synthetic_scenario": "null_effect", "seed": 42, "cases": 500, "bootstrap_replicates": 10},
            user="zhangsan",
        )
        ccw_st = self.mcp_call("get_tte_run_status", {"run_id": ccw_run["run_id"]}, user="zhangsan")
        self.assertIn("protocol_document.md", ccw_st["artifacts"])
        self.assertIn("protocol_document.html", ccw_st["artifacts"])
        ccw_exp = self.mcp_call(
            "export_tte_artifact",
            {"run_id": ccw_run["run_id"], "artifact_name": "protocol_document.md"},
            user="zhangsan",
        )
        self.assertIn("始终未启动", ccw_exp["text"])

        blocked_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        blocked_proto["estimand"]["diagnostic_gates"]["positivity_epsilon"] = 0.49
        blk_started = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "synthetic_only",
                "protocol": blocked_proto,
                "cases": 300,
                "seed": 7,
                "bootstrap_iterations": 20,
                "wait_seconds": 20,
            },
            user="zhangsan",
        )
        self.assertEqual(blk_started["state"], "blocked")
        blk_st = self.mcp_call("get_tte_run_status", {"run_id": blk_started["run_id"]}, user="zhangsan")
        self.assertIn("protocol_document.md", blk_st["artifacts"])
        self.assertIn("protocol_document.html", blk_st["artifacts"])
        self.assertFalse(any("estimates.json" in a for a in blk_st["artifacts"]))
        blk_doc = self.mcp_call("render_tte_protocol_document", {"run_id": blk_started["run_id"]}, user="zhangsan")
        self.assertIn("两策略竞争风险目标试验模拟教学方案", blk_doc["markdown"])

        # Negative test: multi-tenant isolation (lisi cannot read zhangsan's run_id via MCP or Web)
        err_cross_render = self.mcp_error("render_tte_protocol_document", {"run_id": run_id}, user="lisi")
        self.assertIn("RUN_NOT_FOUND", err_cross_render)
        err_cross_export = self.mcp_error(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "protocol_document.md"},
            user="lisi",
        )
        self.assertIn("RUN_NOT_FOUND", err_cross_export)
        cross_web = self.client.get(
            f"/runs/{run_id}/artifacts/protocol_document.md",
            headers={"Authorization": f"Bearer {self.user_tokens['lisi']}"},
        )
        self.assertEqual(cross_web.status_code, 404)

    def test_mcp_rejects_row_level_patient_records_fail_closed(self) -> None:
        for bad_key in ("rows", "patients", "ipd"):
            err_ipd = self.mcp_error(
                "render_tte_protocol_document",
                {"protocol": {**PREVIEW_PROTOCOL, bad_key: [{"id": "P1"}]}},
            )
            self.assertIn("ROW_LEVEL_DATA_PROHIBITED", err_ipd)

    def test_mcp_rejects_unconfirmed_arm_and_picot_mismatches_fail_closed(self) -> None:
        err_arm = self.mcp_error(
            "render_tte_protocol_document",
            {
                "design_mode": "static",
                "nct_id": "NCT01243424",
                "pico": {"intervention": "Aspirin", "comparator": "Placebo"},
                "confirm_arm_mismatch": False,
            },
        )
        self.assertIn("ARM_MISMATCH_CONFIRMATION_REQUIRED", err_arm)

        err_pico = self.mcp_error(
            "render_tte_protocol_document",
            {
                "design_mode": "static",
                "nct_id": "NCT02296125",
                "pico": {
                    "condition": "EGFR-mutated non-small cell lung cancer",
                    "intervention": "Osimertinib",
                    "comparator": "Gefitinib or Erlotinib",
                    "outcome": "ORR",
                },
                "confirm_arm_mismatch": True,
                "confirm_protocol_mismatch": False,
            },
        )
        self.assertIn("PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED", err_pico)

    def test_mcp_rollback_switch_disables_protocol_doc_fail_closed(self) -> None:
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_PROTOCOL_DOC": "0"}):
            err_disabled = self.mcp_error("render_tte_protocol_document", {"protocol": PREVIEW_PROTOCOL})
            self.assertIn("PROTOCOL_DOC_FEATURE_DISABLED", err_disabled)

    def test_stdio_mcp_protocol_render_and_stage6_resources(self) -> None:
        runs = self.base / "stdio_runs"
        proc = subprocess.Popen(
            [sys.executable, "-m", "emulatrx_tte", "mcp-serve", "--runs-dir", str(runs), "--user-namespace", "trainee01"],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(proc.kill)

        def rpc(msg: dict) -> dict | None:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            if "id" not in msg:
                return None
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise AssertionError(proc.stderr.read() if proc.stderr else "EOF")
                if line.startswith("{"):
                    parsed = json.loads(line)
                    if parsed.get("id") == msg["id"]:
                        return parsed

        rpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
            }
        )
        rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})

        res_list = rpc({"jsonrpc": "2.0", "id": 2, "method": "resources/list"})
        assert res_list is not None
        uris = {r["uri"] for r in res_list["result"]["resources"]}
        self.assertIn("emulatrx://schemas/tte-benchmark-v1", uris)
        self.assertIn("emulatrx://guides/multiuser-upload-and-stages", uris)

        guide_read = rpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "resources/read",
                "params": {"uri": "emulatrx://guides/multiuser-upload-and-stages"},
            }
        )
        assert guide_read is not None
        self.assertIn("issue_upload_ticket", json.dumps(guide_read, ensure_ascii=False))

        rendered = rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "render_tte_protocol_document",
                    "arguments": {"protocol": PREVIEW_PROTOCOL, "output_format": "both"},
                },
            }
        )
        assert rendered is not None
        self.assertFalse(rendered["result"].get("isError"), rendered)
        payload = json.loads(rendered["result"]["content"][0]["text"])
        self.assertEqual(payload["user_namespace"], "trainee01")
        self.assertIn("一眼摘要", payload["markdown"])
        self.assertIn("<!DOCTYPE html>", payload["html"])
        proc.terminate()
        proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()

    def test_guided_and_core_skill_contracts_and_zero_secrets(self) -> None:
        guided_path = ROOT / "skills" / "emulatrx-tte-guided" / "SKILL.md"
        core_path = ROOT / "skills" / "emulatrx-tte" / "SKILL.md"
        self.assertTrue(guided_path.is_file())
        self.assertTrue(core_path.is_file())

        guided = guided_path.read_text(encoding="utf-8")
        core = core_path.read_text(encoding="utf-8")

        self.assertTrue(guided.startswith("---\nname: emulatrx-tte-guided\n"))
        self.assertTrue(core.startswith("---\nname: emulatrx-tte\n"))

        for required_station in (
            "第 1 站",
            "第 2 站",
            "第 3 站",
            "第 4 站",
            "第 5 站",
            "第 6 站",
            "issue_upload_ticket",
            "profile_cohort_session",
            "search_target_rcts",
            "audit_target_rct_alignment",
            "draft_tte_protocol",
            "render_tte_protocol_document",
            "diagnose_tte_feasibility",
            "run_static_or_landmark_tte",
            "run_grace_period_ccw",
            "get_tte_result_summary",
            "benchmark_rct_and_negative_control",
            "export_tte_artifact",
            "protocol_document.md",
            "protocol_document.html",
            "dualmode_report.html",
            "audit_report.md",
            "estimates.json",
            "ipd_used = false",
            "numerical_proximity_proves_causality = false",
            "必停硬检查点",
            "skills/emulatrx-tte/SKILL.md",
        ):
            self.assertIn(required_station, guided, required_station)

        for core_req in (
            "render-protocol",
            "render_tte_protocol_document",
            "benchmark_rct_and_negative_control",
            "emulatrx://schemas/tte-benchmark-v1",
            "emulatrx://guides/multiuser-upload-and-stages",
            "issue_upload_ticket",
            "skills/emulatrx-tte-guided/SKILL.md",
        ):
            self.assertIn(core_req, core, core_req)

        # Ensure zero real secret/token material leaks in skills
        for text in (guided, core):
            self.assertNotIn("sk-", text)
            self.assertNotIn("ymadmin", text)


if __name__ == "__main__":
    unittest.main()
