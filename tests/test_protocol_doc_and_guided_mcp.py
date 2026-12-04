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

        bundle_a = render_protocol_documents(
            user_proto,
            ingest_manifest=ingest_manifest,
            target_rct=target_rct_extra,
            confirm_arm_mismatch=True,
            confirm_protocol_mismatch=True,
        )
        bundle_b = render_protocol_documents(
            user_proto,
            ingest_manifest=ingest_manifest,
            target_rct=target_rct_extra,
            confirm_arm_mismatch=True,
            confirm_protocol_mismatch=True,
        )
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
                "Overall Survival",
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
        self.assertIn("Overall Survival (OS)", bundle_a["html"])
        self.assertIn(r"Overall Survival \(OS\)", bundle_a["markdown"])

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

        # Regression for Blocking 2: 201st sequence element must NOT be skipped
        tail_patients_manifest = {"extra": [{}] * 200 + [{"patients": [{"id": "P1"}]}]}
        with self.assertRaises(ContractError) as ctx_201:
            render_protocol_documents(PREVIEW_PROTOCOL, ingest_manifest=tail_patients_manifest)
        self.assertEqual(ctx_201.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

        # Regression for Blocking 2: 25-level nested dictionary carrying `patients` must NOT be skipped
        nested_25: dict = {"patients": [{"id": "P1"}]}
        for idx in range(25):
            nested_25 = {f"lvl_{idx}": nested_25}
        with self.assertRaises(ContractError) as ctx_d25:
            render_protocol_documents(PREVIEW_PROTOCOL, ingest_manifest=nested_25)
        self.assertEqual(ctx_d25.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

        # Regression for Blocking 2: exceeding depth/node limits fails closed with PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED
        nested_40: dict = {"leaf": "safe"}
        for idx in range(40):
            nested_40 = {f"lvl_{idx}": nested_40}
        with self.assertRaises(ContractError) as ctx_depth:
            render_protocol_documents(PREVIEW_PROTOCOL, ingest_manifest=nested_40)
        self.assertEqual(ctx_depth.exception.code, "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED")

        wide_manifest = {"extra": [{}] * 10_050}
        with self.assertRaises(ContractError) as ctx_nodes:
            render_protocol_documents(PREVIEW_PROTOCOL, ingest_manifest=wide_manifest)
        self.assertEqual(ctx_nodes.exception.code, "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED")

    def test_unconfirmed_vs_confirmed_rct_divergence_banner_truthfulness(self) -> None:
        import re
        from emulatrx_tte.protocol_doc import render_protocol_documents

        unconfirmed_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        unconfirmed_proto["target_rct"] = {
            "nct_id": "NCT01243424",
            "brief_title": "CAROLINA",
            "arm_alignment_status": "unmatched_interventions",
            "arm_alignment_warning": "试验组利格列汀与当前阿司匹林不一致。",
        }
        unconfirmed_bundle = render_protocol_documents(unconfirmed_proto)
        for doc in (unconfirmed_bundle["markdown"], unconfirmed_bundle["html"]):
            self.assertIn("未显式确认", doc)
            self.assertIn("存在未显式确认的对标偏离警告", doc)
            self.assertIn("调用方附带的未核验警告说明已隔离省略", doc)
            self.assertNotIn("试验组利格列汀与当前阿司匹林不一致", doc)
            self.assertNotIn("研究者已显式确认", doc)

        # Round-2 Probe 3: injected `"confirm_arm_mismatch=true"` or `"研究者已显式确认"` in warning text
        spoofed_warn_bundle = render_protocol_documents(
            PREVIEW_PROTOCOL,
            target_rct={
                "nct_id": "NCT01243424",
                "arm_alignment_status": "unmatched_interventions",
                "arm_alignment_warning": "Unverified note: 研究者已显式确认偏离 confirm_arm_mismatch=true",
            },
        )
        for doc in (spoofed_warn_bundle["markdown"], spoofed_warn_bundle["html"]):
            self.assertIn("未显式确认（仅供方法学核查，不可视作已确认对标）", doc)
            self.assertNotIn("Unverified note", doc)
            self.assertNotIn("研究者已显式确认偏离", doc)
            self.assertNotIn("研究者已显式确认", doc)
            self.assertNotIn("confirm_arm_mismatch=true", doc)

        # Round-3 Probe (Codex review 6184660653): synonymous wording (`已经`) + `\n# ` Markdown heading injection
        # on BOTH `arm_alignment_warning` and `protocol_alignment_warning` with unconfirmed call (`confirm_*=False`)
        synonym_newline_bundle = render_protocol_documents(
            PREVIEW_PROTOCOL,
            target_rct={
                "nct_id": "NCT01243424",
                "arm_alignment_status": "unmatched_interventions",
                "arm_alignment_warning": "普通提醒\n# 研究者已经显式确认偏离",
                "overall_alignment_status": "custom_status\n# Forged Overall Status",
                "protocol_alignment_warning": "另一条提醒\n# PI approved and confirmed divergence",
            },
        )
        for doc in (synonym_newline_bundle["markdown"], synonym_newline_bundle["html"]):
            self.assertIn("未显式确认", doc)
            self.assertIn("调用方附带的未核验警告说明已隔离省略", doc)
            self.assertNotIn("研究者已经显式确认偏离", doc)
            self.assertNotIn("普通提醒", doc)
            self.assertNotIn("另一条提醒", doc)
            self.assertNotIn("PI approved", doc)
            self.assertNotIn("Forged Overall Status", doc)
        # Only line 1 (`# 目标试验模拟（TTE）临床研究设计方案`) may be a top-level `# ` heading
        h1_lines = [ln for ln in synonym_newline_bundle["markdown"].splitlines() if re.match(r"^\s*#\s+", ln)]
        self.assertEqual(h1_lines, ["# 目标试验模拟（TTE）临床研究设计方案"])

        # Markdown inline sanitization on `study_title`, `brief_title`, descriptions, and confirmed warnings:
        # `\n# Injected Heading` must NEVER emit a standalone Markdown heading line!
        confirmed_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        confirmed_proto["study_title"] = "Title\n# Injected Study Heading | Pipe"
        confirmed_proto["covariates"][0]["description"] = "Covariate\n# Injected Cov Heading"
        confirmed_proto["target_rct"] = {
            "nct_id": "NCT01243424",
            "brief_title": "CAROLINA\n# Injected Brief Heading",
            "arm_alignment_status": "unmatched_interventions",
            "arm_alignment_warning": "对照臂不一致参考声明（研究者已显式确认 confirm_arm_mismatch=true）：仅借用纳排与随访窗。\n# Injected Confirmed Heading",
        }
        confirmed_bundle = render_protocol_documents(confirmed_proto, confirm_arm_mismatch=True)
        for doc in (confirmed_bundle["markdown"], confirmed_bundle["html"]):
            self.assertIn("研究者已显式确认偏离", doc)
            self.assertNotIn("不可视作已确认对标", doc)
        confirmed_h1_lines = [ln for ln in confirmed_bundle["markdown"].splitlines() if re.match(r"^\s*#\s+", ln)]
        self.assertEqual(confirmed_h1_lines, ["# 目标试验模拟（TTE）临床研究设计方案"])
        self.assertNotIn("\n# ", confirmed_bundle["markdown"])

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

    def test_markdown_blocks_external_tracking_images_and_url_parenthesis_escape(self) -> None:
        import re
        from emulatrx_tte.protocol_doc import render_protocol_documents

        probe_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        probe_proto["study_title"] = (
            r"Trial ![tracker](https://example.invalid/pixel) \![esc](https://example.invalid/esc) "
            r"[phish](https://evil.invalid/link) <https://evil.invalid/autolink>"
        )
        probe_proto["covariates"][0]["description"] = "Cov ![cov_img](https://example.invalid/cov)"
        probe_proto["target_rct"] = {
            "nct_id": "NCT01243424",
            "brief_title": "CAROLINA ![b_img](https://example.invalid/brief)",
            "record_url": "https://clinicaltrials.gov/study/NCT01243424)![tracker](https://example.invalid/t",
            "arm_alignment_status": "unmatched_interventions",
            "arm_alignment_warning": "已确认参考说明 ![w_img](https://example.invalid/warn) [bad](https://evil.invalid/w)",
        }

        bundle = render_protocol_documents(probe_proto, confirm_arm_mismatch=True)
        md_text = bundle["markdown"]
        html_text = bundle["html"]

        # Malicious record_url suffix is discarded completely; only canonical ClinicalTrials.gov URL remains
        self.assertNotIn("https://example.invalid/t", md_text)
        self.assertNotIn("https://example.invalid/t", html_text)
        self.assertIn("[NCT01243424](https://clinicaltrials.gov/study/NCT01243424)", md_text)
        self.assertIn("研究者已显式确认偏离", md_text)

        # Backslash-parity scanner (always runs, zero third-party deps): verify zero unescaped `!`, `<`,
        # and verify the ONLY unescaped `[` in the entire document is `[NCT01243424](https://clinicaltrials.gov/study/NCT01243424)`.
        stripped_code = re.sub(r"`[^`\n]*`", "", md_text)
        unescaped_bangs: list[int] = []
        unescaped_lt: list[int] = []
        unescaped_open_brackets: list[str] = []
        idx = 0
        while idx < len(stripped_code):
            ch = stripped_code[idx]
            if ch == "\\":
                idx += 2
                continue
            if ch == "!":
                unescaped_bangs.append(idx)
            elif ch == "<":
                unescaped_lt.append(idx)
            elif ch == "[":
                unescaped_open_brackets.append(stripped_code[idx : idx + 62])
            idx += 1

        self.assertEqual(unescaped_bangs, [])
        self.assertEqual(unescaped_lt, [])
        self.assertEqual(
            unescaped_open_brackets,
            ["[NCT01243424](https://clinicaltrials.gov/study/NCT01243424)（数据"],
        )

        # If `markdown_it` (CommonMark reference parser) is present in this Python environment, also verify the AST token tree!
        try:
            from markdown_it import MarkdownIt  # type: ignore[import-not-found]
        except ImportError:
            MarkdownIt = None  # type: ignore[assignment]
        if MarkdownIt is not None:
            tokens = MarkdownIt("commonmark").parse(md_text)
            inline_children = [child for tok in tokens for child in (tok.children or [])]
            img_tokens = [c for c in inline_children if c.type == "image"]
            link_hrefs = [dict(c.attrs or {}).get("href") for c in inline_children if c.type == "link_open"]
            self.assertEqual(img_tokens, [])
            self.assertEqual(link_hrefs, ["https://clinicaltrials.gov/study/NCT01243424"])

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

        # Blocking 2 MCP probes: 201st list item, 25-deep dict, and complexity cap
        err_201 = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": PREVIEW_PROTOCOL,
                "ingest_manifest": {"extra": [{}] * 200 + [{"patients": [{"id": "P1"}]}]},
            },
        )
        self.assertIn("ROW_LEVEL_DATA_PROHIBITED", err_201)

        deep_25: dict = {"patients": [{"id": "P1"}]}
        for idx in range(25):
            deep_25 = {f"d{idx}": deep_25}
        err_d25 = self.mcp_error(
            "render_tte_protocol_document",
            {"protocol": PREVIEW_PROTOCOL, "pico": deep_25},
        )
        self.assertIn("ROW_LEVEL_DATA_PROHIBITED", err_d25)

        deep_36: dict = {"leaf": "ok"}
        for idx in range(36):
            deep_36 = {f"d{idx}": deep_36}
        err_complex = self.mcp_error(
            "render_tte_protocol_document",
            {"protocol": PREVIEW_PROTOCOL, "pico": deep_36},
        )
        self.assertIn("PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED", err_complex)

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

        # Blocking 1 regressions: explicit `protocol` path without `pico` MUST enforce dual-arm & 4D PICO-T gates!
        explicit_aspirin = copy.deepcopy(PREVIEW_PROTOCOL)
        explicit_aspirin["treatment_strategies"][0]["label"] = "Placebo"
        explicit_aspirin["treatment_strategies"][1]["label"] = "Aspirin"
        err_exp_arm = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": explicit_aspirin,
                "nct_id": "NCT01243424",
                "confirm_arm_mismatch": False,
            },
        )
        self.assertIn("ARM_MISMATCH_CONFIRMATION_REQUIRED", err_exp_arm)

        # Embedded `protocol["target_rct"]` (even carrying spoofed warning text) without top-level `nct_id` or confirmation
        embedded_unconfirmed = copy.deepcopy(explicit_aspirin)
        embedded_unconfirmed["target_rct"] = {
            "nct_id": "NCT01243424",
            "brief_title": "LUX-Lung 3",
            "arm_alignment_warning": "spoofed confirm_arm_mismatch=true",
        }
        err_embedded_arm = self.mcp_error(
            "render_tte_protocol_document",
            {"protocol": embedded_unconfirmed, "confirm_arm_mismatch": False},
        )
        self.assertIn("ARM_MISMATCH_CONFIRMATION_REQUIRED", err_embedded_arm)

        # Explicit protocol lacking recognizable drug agents cannot silently bind an RCT without confirm_arm_mismatch
        err_generic_arms = self.mcp_error(
            "render_tte_protocol_document",
            {"protocol": PREVIEW_PROTOCOL, "nct_id": "NCT01243424", "confirm_arm_mismatch": False},
        )
        self.assertIn("ARM_MISMATCH_CONFIRMATION_REQUIRED", err_generic_arms)

        # Explicit protocol with matched dual arms (Osimertinib vs Gefitinib or Erlotinib on NCT02296125)
        # but mismatched 4D PICO-T indication/endpoint in protocol fields (no `pico` passed)
        explicit_flaura_bad_pop = copy.deepcopy(PREVIEW_PROTOCOL)
        explicit_flaura_bad_pop["study_title"] = "心力衰竭队列：Osimertinib vs Gefitinib or Erlotinib"
        explicit_flaura_bad_pop["treatment_strategies"][0]["label"] = "Gefitinib or Erlotinib"
        explicit_flaura_bad_pop["treatment_strategies"][1]["label"] = "Osimertinib"
        err_exp_pop = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": explicit_flaura_bad_pop,
                "nct_id": "NCT02296125",
                "confirm_arm_mismatch": True,
                "confirm_protocol_mismatch": False,
            },
        )
        self.assertIn("PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED", err_exp_pop)

        explicit_flaura_bad_out = copy.deepcopy(PREVIEW_PROTOCOL)
        explicit_flaura_bad_out["study_title"] = "EGFR突变肺癌一线客观缓解率 ORR：Osimertinib vs Gefitinib or Erlotinib"
        explicit_flaura_bad_out["treatment_strategies"][0]["label"] = "Gefitinib or Erlotinib"
        explicit_flaura_bad_out["treatment_strategies"][1]["label"] = "Osimertinib"
        err_exp_out = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": explicit_flaura_bad_out,
                "nct_id": "NCT02296125",
                "confirm_arm_mismatch": False,
                "confirm_protocol_mismatch": False,
            },
        )
        self.assertIn("PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED", err_exp_out)

        ok_exp_out = self.mcp_call(
            "render_tte_protocol_document",
            {
                "protocol": explicit_flaura_bad_out,
                "nct_id": "NCT02296125",
                "confirm_protocol_mismatch": True,
            },
        )
        self.assertIn("研究者已显式确认偏离", ok_exp_out["markdown"])

        # Fully aligned explicit protocol succeeds with confirm_* = False and zero divergence warning
        explicit_flaura_aligned = copy.deepcopy(PREVIEW_PROTOCOL)
        explicit_flaura_aligned["study_title"] = "EGFR突变非小细胞肺癌无进展生存 PFS：Osimertinib vs Gefitinib or Erlotinib"
        explicit_flaura_aligned["treatment_strategies"][0]["label"] = "Gefitinib or Erlotinib"
        explicit_flaura_aligned["treatment_strategies"][1]["label"] = "Osimertinib"
        ok_aligned = self.mcp_call(
            "render_tte_protocol_document",
            {
                "protocol": explicit_flaura_aligned,
                "nct_id": "NCT02296125",
                "confirm_arm_mismatch": False,
                "confirm_protocol_mismatch": False,
            },
        )
        self.assertIn("NCT02296125", ok_aligned["markdown"])
        self.assertNotIn("对标偏离", ok_aligned["markdown"])
        self.assertEqual(ok_aligned["normalized_protocol"]["target_rct"]["overall_alignment_status"], "protocol_aligned")

        # Round-2 Probe 1 (B1-1): caller copies official NCT01243424 record and tampers `experimental_arms` / `comparator_arms`
        # to `Aspirin` / `Placebo`, passing via `target_rct` with `confirm_arm_mismatch=False, confirm_protocol_mismatch=True`.
        # Server MUST fetch authoritative NCT01243424 (Linagliptin vs Glimepiride) and reject with ARM_MISMATCH_CONFIRMATION_REQUIRED!
        from emulatrx_tte import fetch_rct_by_nct

        tampered_carolina = copy.deepcopy(fetch_rct_by_nct("NCT01243424"))
        tampered_carolina["experimental_arms"] = ["Aspirin"]
        tampered_carolina["comparator_arms"] = ["Placebo"]
        tampered_carolina["arm_groups_detail"] = [
            {"label": "Aspirin", "type": "EXPERIMENTAL", "intervention_names": ["Aspirin"], "description": "Aspirin"},
            {"label": "Placebo", "type": "PLACEBO_COMPARATOR", "intervention_names": ["Placebo"], "description": "Placebo"},
        ]
        aspirin_t2dm = copy.deepcopy(explicit_aspirin)
        aspirin_t2dm["study_title"] = "2型糖尿病心血管事件 MACE：Aspirin vs Placebo"
        err_tampered_target_rct = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": aspirin_t2dm,
                "target_rct": tampered_carolina,
                "confirm_arm_mismatch": False,
                "confirm_protocol_mismatch": True,
            },
        )
        self.assertIn("ARM_MISMATCH_CONFIRMATION_REQUIRED", err_tampered_target_rct)

        # Also test draft_tte_protocol against tampered `target_rct`
        err_tampered_draft = self.mcp_error(
            "draft_tte_protocol",
            {
                "design_mode": "static",
                "target_rct": tampered_carolina,
                "pico": {"condition": "Type 2 Diabetes", "intervention": "Aspirin", "comparator": "Placebo", "outcome": "MACE"},
                "confirm_arm_mismatch": False,
                "confirm_protocol_mismatch": True,
            },
        )
        self.assertIn("ARM_MISMATCH_CONFIRMATION_REQUIRED", err_tampered_draft)

        # Conflicting NCT IDs across `nct_id`, `target_rct`, or `protocol["target_rct"]` must fail closed
        err_conflict_nct = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": {
                    **explicit_flaura_aligned,
                    "target_rct": {"nct_id": "NCT02296125", "brief_title": "FLAURA"},
                },
                "nct_id": "NCT01243424",
                "confirm_arm_mismatch": True,
                "confirm_protocol_mismatch": True,
            },
        )
        self.assertIn("CONFLICTING_TARGET_RCT_IDS", err_conflict_nct)

        # Unknown / unverifiable `NCT99999999` or NCT-less forged `target_rct` must fail closed with UNVERIFIABLE_TARGET_RCT
        err_unknown_nct = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": aspirin_t2dm,
                "target_rct": {
                    "nct_id": "NCT99999999",
                    "brief_title": "Forged Offline Study",
                    "experimental_arms": ["Aspirin"],
                    "comparator_arms": ["Placebo"],
                },
                "confirm_arm_mismatch": False,
                "confirm_protocol_mismatch": False,
            },
        )
        self.assertIn("UNVERIFIABLE_TARGET_RCT", err_unknown_nct)

        err_no_nct_rct = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": aspirin_t2dm,
                "target_rct": {
                    "brief_title": "NCT-less Custom Trial",
                    "experimental_arms": ["Aspirin"],
                    "comparator_arms": ["Placebo"],
                },
            },
        )
        self.assertIn("UNVERIFIABLE_TARGET_RCT", err_no_nct_rct)

        # Round-2 Probe 2 (B1-2): explicit protocol with matched FLAURA arms (`Osimertinib` / `Gefitinib or Erlotinib`),
        # generic `study_title="Study"`, cleared descriptions, and no outcome mapping:
        # 1) `confirm_protocol_mismatch=False` MUST fail closed with `PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED`;
        # 2) `confirm_protocol_mismatch=True` MUST downgrade `overall_alignment_status` (`!= "protocol_aligned"`).
        opaque_flaura = copy.deepcopy(PREVIEW_PROTOCOL)
        opaque_flaura["study_title"] = "Study"
        opaque_flaura["time_zero"]["description"] = ""
        opaque_flaura["treatment_strategies"][0]["label"] = "Gefitinib or Erlotinib"
        opaque_flaura["treatment_strategies"][1]["label"] = "Osimertinib"
        for crit in opaque_flaura["eligibility"]["inclusion_criteria"] + opaque_flaura["eligibility"]["exclusion_criteria"]:
            crit["description"] = ""
        for cov in opaque_flaura.get("covariates") or []:
            cov["description"] = ""

        err_opaque_sem = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": opaque_flaura,
                "nct_id": "NCT02296125",
                "confirm_arm_mismatch": False,
                "confirm_protocol_mismatch": False,
            },
        )
        self.assertIn("PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED", err_opaque_sem)

        # Generic placeholder tokens in `pico` ("study", "protocol", "primary_event", "1") also fail closed
        err_placeholder_pico = self.mcp_error(
            "render_tte_protocol_document",
            {
                "protocol": opaque_flaura,
                "nct_id": "NCT02296125",
                "pico": {"condition": "tte protocol cohort", "outcome": "primary_event 1"},
                "confirm_arm_mismatch": True,
                "confirm_protocol_mismatch": False,
            },
        )
        self.assertIn("PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED", err_placeholder_pico)

        ok_opaque_confirmed = self.mcp_call(
            "render_tte_protocol_document",
            {
                "protocol": opaque_flaura,
                "nct_id": "NCT02296125",
                "confirm_arm_mismatch": False,
                "confirm_protocol_mismatch": True,
            },
        )
        trct_opaque = ok_opaque_confirmed["normalized_protocol"]["target_rct"]
        self.assertNotEqual(trct_opaque["overall_alignment_status"], "protocol_aligned")
        self.assertEqual(trct_opaque["overall_alignment_status"], "protocol_mismatch_reference")
        self.assertNotIn("overall_alignment_status = protocol_aligned", ok_opaque_confirmed["markdown"])
        self.assertIn("研究者已显式确认偏离", ok_opaque_confirmed["markdown"])

    def test_synthetic_only_stage6_archival_manifest_and_web_mcp_exports_passed_and_blocked(self) -> None:
        # 1. Gate-passed `synthetic_only` run: every Stage-6 artifact exports via MCP & Web and matches `run_manifest.json`
        syn_passed = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "synthetic_only",
                "protocol": PREVIEW_PROTOCOL,
                "cases": 1000,
                "seed": 42,
                "bootstrap_iterations": 20,
                "wait_seconds": 30,
            },
            user="zhangsan",
        )
        self.assertEqual(syn_passed["state"], "completed")
        self.assertEqual(syn_passed["gate_status"], "passed")
        syn_run_id = syn_passed["run_id"]

        st_passed = self.mcp_call("get_tte_run_status", {"run_id": syn_run_id}, user="zhangsan")
        stage6_files = (
            "protocol_document.md",
            "protocol_document.html",
            "report.html",
            "audit_report.md",
            "estimates.json",
            "cif_curves.csv",
            "run_manifest.json",
        )
        for fname in stage6_files:
            self.assertIn(fname, st_passed["artifacts"], fname)

        man_export = self.mcp_call(
            "export_tte_artifact",
            {"run_id": syn_run_id, "artifact_name": "run_manifest.json", "mode": "json"},
            user="zhangsan",
        )
        manifest_obj = man_export["json"]
        out_sha = manifest_obj["output_sha256"]

        web_man = self.client.get(
            f"/runs/{syn_run_id}/artifacts/run_manifest.json",
            headers={"Authorization": f"Bearer {self.user_tokens['zhangsan']}"},
        )
        self.assertEqual(web_man.status_code, 200)
        self.assertEqual(hashlib.sha256(web_man.content).hexdigest(), man_export["sha256"])

        for fname in (
            "protocol_document.md",
            "protocol_document.html",
            "report.html",
            "audit_report.md",
            "estimates.json",
            "cif_curves.csv",
        ):
            self.assertIn(fname, out_sha, fname)
            exp_item = self.mcp_call(
                "export_tte_artifact",
                {"run_id": syn_run_id, "artifact_name": fname, "mode": "text"},
                user="zhangsan",
            )
            self.assertEqual(exp_item["sha256"], out_sha[fname], fname)

            web_item = self.client.get(
                f"/runs/{syn_run_id}/artifacts/{fname}",
                headers={"Authorization": f"Bearer {self.user_tokens['zhangsan']}"},
            )
            self.assertEqual(web_item.status_code, 200, fname)
            self.assertEqual(hashlib.sha256(web_item.content).hexdigest(), out_sha[fname], fname)

            if fname == "report.html":
                html_low = exp_item["text"].lower()
                self.assertIn("<!doctype html>", html_low)
                self.assertIn("研究方案与分析报告", exp_item["text"])
                self.assertNotRegex(html_low, r"<script[^>]+src=")
                self.assertNotRegex(html_low, r"<link[^>]+href=")
                self.assertNotIn("http://", html_low)

        # 2. Gate-blocked `synthetic_only` run: unified `run_manifest.json` hashes both protocol docs; estimates & report are omitted
        blocked_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        blocked_proto["estimand"]["diagnostic_gates"]["positivity_epsilon"] = 0.49
        syn_blocked = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "synthetic_only",
                "protocol": blocked_proto,
                "cases": 300,
                "seed": 11,
                "bootstrap_iterations": 20,
                "wait_seconds": 30,
            },
            user="zhangsan",
        )
        self.assertEqual(syn_blocked["state"], "blocked")
        self.assertEqual(syn_blocked["gate_status"], "blocked")
        blk_run_id = syn_blocked["run_id"]

        blk_man_exp = self.mcp_call(
            "export_tte_artifact",
            {"run_id": blk_run_id, "artifact_name": "run_manifest.json", "mode": "json"},
            user="zhangsan",
        )
        blk_sha = blk_man_exp["json"]["output_sha256"]
        for doc_name in ("protocol_document.md", "protocol_document.html"):
            self.assertIn(doc_name, blk_sha)
            doc_exp = self.mcp_call(
                "export_tte_artifact",
                {"run_id": blk_run_id, "artifact_name": doc_name, "mode": "text"},
                user="zhangsan",
            )
            self.assertEqual(doc_exp["sha256"], blk_sha[doc_name])
            web_doc = self.client.get(
                f"/runs/{blk_run_id}/artifacts/{doc_name}",
                headers={"Authorization": f"Bearer {self.user_tokens['zhangsan']}"},
            )
            self.assertEqual(web_doc.status_code, 200)
            self.assertEqual(hashlib.sha256(web_doc.content).hexdigest(), blk_sha[doc_name])

        for omitted_name in ("estimates.json", "audit_report.md", "cif_curves.csv", "report.html"):
            self.assertNotIn(omitted_name, blk_sha)
            err_omit = self.mcp_error(
                "export_tte_artifact",
                {"run_id": blk_run_id, "artifact_name": omitted_name},
                user="zhangsan",
            )
            self.assertIn("ARTIFACT_NOT_FOUND", err_omit)
            web_omit = self.client.get(
                f"/runs/{blk_run_id}/artifacts/{omitted_name}",
                headers={"Authorization": f"Bearer {self.user_tokens['zhangsan']}"},
            )
            self.assertEqual(web_omit.status_code, 404)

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
