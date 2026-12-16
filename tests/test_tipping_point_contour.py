"""Comprehensive positive, boundary, and counterexample tests for Issue #32 (EmulatRx-S1 Slice 1):
Model-free analytical Ding & VanderWeele (2016) 2D (RR_UD, RR_UY) tipping-point contour matrix.

All tests use fixed random seeds and purely synthetic SYN-* data; zero real patient data is touched.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_preview.isolation_guard import inspect_synthetic_run_dir, verify_volume_blank_or_synthetic
from emulatrx_tte._common import ContractError, GateBlockedError
from emulatrx_tte.evalue import compute_evalue
from emulatrx_tte.executive_dossier import EXECUTIVE_DOSSIER_FILENAME, render_executive_dossier
from emulatrx_tte.tipping_point import (
    BENCHMARK_METHOD_CONDITIONAL_IQR,
    CI_CROSSES_NULL_NOTE_ZH,
    COLLINEARITY_WARNING_ZH,
    TIPPING_CONTOUR_BENCHMARK_DISCLAIMER_ZH,
    TIPPING_CONTOUR_DISCLAIMER_ZH,
    TIPPING_CONTOUR_JSON_FILENAME,
    TIPPING_CONTOUR_SLICE,
    TIPPING_CONTOUR_SVG_FILENAME,
    attach_tipping_contour_to_bundle_dir,
    build_tipping_sensitivity_summary,
    compute_tipping_point_contour,
    ding_vanderweele_bounding_factor,
    ding_vanderweele_hyperbola_rr_uy,
    estimate_measured_covariate_benchmarks,
    estimate_run_dir_covariate_benchmarks,
    extract_tipping_contour_from_estimates,
    load_benchmarks_from_json_payload,
    load_tipping_contour_from_run_dir,
    render_tipping_point_contour_html_card,
    render_tipping_point_contour_svg,
)


ROOT = Path(__file__).resolve().parents[1]
PREVIEW_PROTOCOL = json.loads((ROOT / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8"))
CCW_PROTOCOL = json.loads((ROOT / "examples" / "tte_grace_period_ccw_v1.json").read_text(encoding="utf-8"))

FORBIDDEN_SLICE2_KEYS = frozenset(
    {
        "measured_covariates",
        "covariate_benchmarks",
        "leave_one_out",
        "loo_covariates",
        "empirical_benchmarks",
        "covariate_coordinates",
        "iqr_scaled_covariates",
    }
)


class TippingPointContourSlice1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / "web_pass").write_text("w" * 40, encoding="utf-8")
        (self.base / "mcp_shared").write_text("m" * 40, encoding="utf-8")
        self.user_tokens = {
            "zhangsan": "z" * 40,
            "lisi": "l" * 40,
        }
        (self.base / "user_tokens.json").write_text(json.dumps(self.user_tokens), encoding="utf-8")
        self.runs_dir = self.base / "runs"

        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "EMULATRX_RUNS_DIR": str(self.runs_dir),
                "EMULATRX_WEB_PASSWORD_FILE": str(self.base / "web_pass"),
                "EMULATRX_MCP_TOKEN_FILE": str(self.base / "mcp_shared"),
                "EMULATRX_MCP_USER_TOKENS_FILE": str(self.base / "user_tokens.json"),
                "EMULATRX_ALLOWED_HOSTS": "testserver",
                "EMULATRX_OFFLINE_RCT_CATALOG": "1",
                "EMULATRX_ENABLE_BENCHMARKING": "1",
                "EMULATRX_ENABLE_EXECUTIVE_DOSSIER": "1",
                "EMULATRX_ENABLE_PROTOCOL_DOC": "1",
                "EMULATRX_ENABLE_TIPPING_CONTOUR": "1",
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

        from emulatrx_preview import app

        self.service = importlib.reload(app)
        self.runner = self.service.runner
        self.client = TestClient(self.service.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def bearer_headers(self, user: str = "zhangsan") -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.user_tokens[user]}",
            "Accept": "application/json, text/event-stream",
        }

    def web_basic_headers(self) -> dict[str, str]:
        token = base64.b64encode(b"preview:" + (b"w" * 40)).decode("ascii")
        return {"Authorization": f"Basic {token}"}

    def mcp_call(self, name: str, arguments: dict, *, user: str = "zhangsan", expect_error: bool = False):
        resp = self.client.post(
            "/mcp",
            headers=self.bearer_headers(user),
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        result = resp.json()["result"]
        if expect_error:
            self.assertTrue(result.get("isError"), resp.text)
            return resp.text
        self.assertFalse(result.get("isError"), resp.text)
        return json.loads(result["content"][0]["text"])

    def run_cli(self, *args: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1"}
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            [sys.executable, "-m", "emulatrx_tte", *args],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_valid_offline_svg(self, svg_text: str) -> ET.Element:
        stripped_ns = svg_text.replace('xmlns="http://www.w3.org/2000/svg"', "")
        lower_raw = stripped_ns.lower()
        for forbidden_raw in ("<script", "javascript:", "http://", "https://", "url("):
            self.assertNotIn(forbidden_raw, lower_raw)

        root = ET.fromstring(svg_text)
        for elem in root.iter():
            local_tag = elem.tag.split("}", 1)[-1].lower()
            self.assertNotIn(local_tag, {"script", "iframe", "foreignobject", "image", "embed", "object"})
            for attr_name, attr_val in elem.attrib.items():
                local_attr = attr_name.split("}", 1)[-1].lower()
                self.assertFalse(local_attr.startswith("on"), f"Forbidden event handler attribute: {attr_name}")
                val_lower = str(attr_val).lower()
                for forbidden_val in ("javascript:", "http://", "https://", "url("):
                    self.assertNotIn(forbidden_val, val_lower)
        return root

    # ------------------------------------------------------------------
    # [SYN 正例 1] 对角线解析等价与双曲线恒等式
    # ------------------------------------------------------------------
    def test_01_syn_positive_diagonal_equivalence_and_hyperbola_identity(self) -> None:
        """[SYN 正例 1] Protective (0.70 [0.58, 0.84]) & elevated-risk (1.45 [1.15, 1.82]) analytical verification."""
        cases = [
            ("protective", 0.70, 0.58, 0.84, 1.0 / 0.70, 1.0 / 0.84),
            ("elevated_risk", 1.45, 1.15, 1.82, 1.45, 1.15),
        ]
        for expected_dir, rr, lo, hi, expected_rr_star, expected_ci_star in cases:
            with self.subTest(direction=expected_dir, rr=rr):
                scalar_ref = compute_evalue(
                    rr,
                    ci_lower=lo,
                    ci_upper=hi,
                    measure_type="RR_CIF",
                    has_competing_risks=True,
                )
                contour = compute_tipping_point_contour(
                    rr,
                    ci_low=lo,
                    ci_high=hi,
                    measure="RR_CIF",
                    horizon_days=365,
                )

                self.assertEqual(contour["slice"], TIPPING_CONTOUR_SLICE)
                self.assertEqual(contour["effect_direction"], expected_dir)
                self.assertFalse(contour["point_at_null"])
                self.assertIs(contour["ci_crosses_null"], False)
                self.assertIs(contour["measured_covariate_benchmarks_included"], False)
                self.assertEqual(contour["measured_covariate_benchmarks"], [])
                self.assertEqual(contour["skipped_covariates"], [])
                self.assertEqual(contour["benchmark_method"], BENCHMARK_METHOD_CONDITIONAL_IQR)
                self.assertEqual(contour["collinearity_warning"], COLLINEARITY_WARNING_ZH)
                self.assertTrue(FORBIDDEN_SLICE2_KEYS.isdisjoint(contour.keys()))
                self.assertIn("高 E-value 绝不证明不存在未测混杂", contour["disclaimer"])
                self.assertIn("未叠加有效已测基线协变量条件偏关联标尺", contour["disclaimer"])

                self.assertAlmostEqual(contour["rr_star_point"], expected_rr_star, places=12)
                self.assertAlmostEqual(contour["rr_star_ci"], expected_ci_star, places=12)

                # Diagonal RR_UD = RR_UY exact agreement with emulatrx_tte/evalue.py (< 1e-6, IEEE-754 < 1e-12)
                rel_err_pt = abs(contour["evalue_point"] - scalar_ref["point_estimate"]) / scalar_ref["point_estimate"]
                rel_err_ci = (
                    abs(contour["evalue_ci_limit"] - scalar_ref["ci_limit_closer_to_null"])
                    / scalar_ref["ci_limit_closer_to_null"]
                )
                self.assertLess(rel_err_pt, 1e-12)
                self.assertLess(rel_err_ci, 1e-12)
                self.assertLess(contour["diagonal_equivalence_max_rel_error"], 1e-6)

                # Closed-form diagonal check: RR_UY(E; RR*) == E and BF(E, E) == RR*
                e_pt = contour["evalue_point"]
                self.assertAlmostEqual(ding_vanderweele_hyperbola_rr_uy(e_pt, expected_rr_star), e_pt, places=12)
                self.assertAlmostEqual(ding_vanderweele_bounding_factor(e_pt, e_pt), expected_rr_star, places=12)

                # Every sampled point on both hyperbolas satisfies |BF(RR_UD, RR_UY) - RR*| < 1e-9
                self.assertGreaterEqual(len(contour["point_curve_points"]), 35)
                self.assertGreaterEqual(len(contour["ci_curve_points"]), 35)
                for pt in contour["point_curve_points"]:
                    self.assertGreater(pt["rr_ud"], expected_rr_star)
                    self.assertGreater(pt["rr_uy"], expected_rr_star)
                    bf = ding_vanderweele_bounding_factor(pt["rr_ud"], pt["rr_uy"])
                    self.assertLess(abs(bf - expected_rr_star), 1e-9)
                for pt in contour["ci_curve_points"]:
                    self.assertGreater(pt["rr_ud"], expected_ci_star)
                    self.assertGreater(pt["rr_uy"], expected_ci_star)
                    bf = ding_vanderweele_bounding_factor(pt["rr_ud"], pt["rr_uy"])
                    self.assertLess(abs(bf - expected_ci_star), 1e-9)

                # SVG validation: well-formed XML, two curves, two diagonal anchors, tipping region, anti-misuse note
                svg_text = render_tipping_point_contour_svg(contour)
                self.assert_valid_offline_svg(svg_text)
                self.assertIn('class="tipping-curve-point"', svg_text)
                self.assertIn('class="tipping-curve-ci"', svg_text)
                self.assertIn('class="tipping-anchor-point"', svg_text)
                self.assertIn('class="tipping-anchor-ci"', svg_text)
                self.assertIn('class="tipping-region-point"', svg_text)
                self.assertIn("高 E-value 绝不证明不存在未测混杂", svg_text)
                self.assertIn("未叠加", svg_text)

        # Verify CLI scalar mode (with atomic file output and stdout-only JSON mode)
        out_json = self.base / "scalar_protective.json"
        out_svg = self.base / "scalar_protective.svg"
        cli_res = self.run_cli(
            "tipping-contour",
            "--rr",
            "0.70",
            "--ci-low",
            "0.58",
            "--ci-high",
            "0.84",
            "--measure-label",
            "SYN RR_CIF (365d)",
            "--horizon-days",
            "365",
            "--out-json",
            str(out_json),
            "--out-svg",
            str(out_svg),
        )
        self.assertEqual(cli_res.returncode, 0, cli_res.stderr)
        self.assertTrue(out_json.is_file())
        self.assertTrue(out_svg.is_file())
        disk_json = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(disk_json["slice"], "S1-Slice-2")
        self.assertIs(disk_json["measured_covariate_benchmarks_included"], False)
        self.assert_valid_offline_svg(out_svg.read_text(encoding="utf-8"))

        stdout_only = self.run_cli("tipping-contour", "--rr", "1.45", "--ci-low", "1.15", "--ci-high", "1.82")
        self.assertEqual(stdout_only.returncode, 0, stdout_only.stderr)
        parsed_stdout = json.loads(stdout_only.stdout)
        self.assertAlmostEqual(parsed_stdout["rr_observed"], 1.45, places=12)
        self.assertIs(parsed_stdout["ci_crosses_null"], False)

    # ------------------------------------------------------------------
    # [SYN 正例 2] 端到端运行包、离线总报告、MCP 范围 A 清单与 :8614 纯合成硬锁兼容
    # ------------------------------------------------------------------
    def test_02_syn_positive_end_to_end_bundle_reports_mcp_scope_a_and_hardlock(self) -> None:
        """[SYN 正例 2] Full pipeline -> Scope-A manifest/export/ACK -> benchmark refresh -> :8614 hardlock & 404 isolation."""
        ing = self.mcp_call("ingest_cohort_session", {"sample_id": "t2dm_cv_carolina"}, user="zhangsan")
        aud = self.mcp_call(
            "audit_target_rct_alignment",
            {"nct_id": "NCT01243424", "session_id": ing["session_id"]},
            user="zhangsan",
        )
        started = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "user_cohort",
                "session_id": ing["session_id"],
                "target_rct": aud["target_rct"],
                "seed": 42,
                "bootstrap_iterations": 25,
                "wait_seconds": 30,
            },
            user="zhangsan",
        )
        run_id = started["run_id"]
        self.assertEqual(started["state"], "completed")
        self.assertEqual(started["gate_status"], "passed")

        # 1. MCP result summary includes compact tipping_point_sensitivity without raw SVG bloat
        summary = self.mcp_call("get_tte_result_summary", {"run_id": run_id}, user="zhangsan")
        tip_sum = summary["tipping_point_sensitivity"]
        self.assertIsInstance(tip_sum, dict)
        self.assertEqual(tip_sum["slice"], "S1-Slice-2")
        self.assertIs(tip_sum["measured_covariate_benchmarks_included"], True)
        self.assertEqual(tip_sum["benchmark_method"], BENCHMARK_METHOD_CONDITIONAL_IQR)
        self.assertGreater(len(tip_sum["measured_covariate_benchmarks"]), 0)
        self.assertEqual(tip_sum["collinearity_warning"], COLLINEARITY_WARNING_ZH)
        self.assertIn("高 E-value 绝不证明不存在未测混杂", tip_sum["disclaimer"])
        self.assertIn("Cinelli & Hazlett 批评", tip_sum["disclaimer"])
        self.assertEqual(tip_sum["artifacts"]["contour_svg"], TIPPING_CONTOUR_SVG_FILENAME)
        self.assertNotIn("<svg", json.dumps(tip_sum, ensure_ascii=False))

        # 2. Scope-A get_tte_artifact_manifest includes tipping_point_contour.json & .svg with exact SHA-256
        manifest_pre = self.mcp_call("get_tte_artifact_manifest", {"run_id": run_id}, user="zhangsan")
        by_name_pre = {entry["name"]: entry for entry in manifest_pre["artifacts"]}
        self.assertIn(TIPPING_CONTOUR_JSON_FILENAME, by_name_pre)
        self.assertIn(TIPPING_CONTOUR_SVG_FILENAME, by_name_pre)
        self.assertIn(f"bundle/{TIPPING_CONTOUR_JSON_FILENAME}", by_name_pre)
        self.assertIn(f"bundle/{TIPPING_CONTOUR_SVG_FILENAME}", by_name_pre)

        exp_json = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": TIPPING_CONTOUR_JSON_FILENAME, "mode": "json"},
            user="zhangsan",
        )
        self.assertEqual(exp_json["sha256"], by_name_pre[TIPPING_CONTOUR_JSON_FILENAME]["sha256"])
        self.assertEqual(exp_json["json"]["slice"], "S1-Slice-2")
        self.assertIs(exp_json["json"]["measured_covariate_benchmarks_included"], True)

        exp_svg = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": TIPPING_CONTOUR_SVG_FILENAME, "mode": "text"},
            user="zhangsan",
        )
        self.assertEqual(exp_svg["sha256"], by_name_pre[TIPPING_CONTOUR_SVG_FILENAME]["sha256"])
        self.assert_valid_offline_svg(exp_svg["text"])
        self.assertIn("tipping-benchmark-marker", exp_svg["text"])
        self.assertIn("Cinelli &amp; Hazlett", exp_svg["text"])

        # 3. Offline HTML reports (dualmode_report.html, report.html, clinician_executive_dossier.html) embed 2D contour card
        for report_name in ("dualmode_report.html", "report.html", EXECUTIVE_DOSSIER_FILENAME):
            rep_txt = self.mcp_call(
                "export_tte_artifact",
                {"run_id": run_id, "artifact_name": report_name, "mode": "text"},
                user="zhangsan",
            )["text"]
            self.assertIn('data-tipping-contour-slice="S1-Slice-2"', rep_txt, report_name)
            self.assertIn("tipping-contour-svg", rep_txt, report_name)
            self.assertIn("tipping-covariate-benchmark-table", rep_txt, report_name)
            self.assertIn("高 E-value 绝不证明不存在未测混杂", rep_txt, report_name)
            self.assertIn("Cinelli &amp; Hazlett 批评", rep_txt, report_name)
            self.assertNotIn("http://", rep_txt.lower(), report_name)

        # 4. Cross-tenant isolation: tenant lisi gets strict 404 / RUN_NOT_FOUND
        cross_mcp = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": TIPPING_CONTOUR_SVG_FILENAME, "mode": "text"},
            user="lisi",
            expect_error=True,
        )
        self.assertIn("RUN_NOT_FOUND", cross_mcp)
        cross_http = self.client.get(
            f"/runs/{run_id}/artifacts/{TIPPING_CONTOUR_SVG_FILENAME}",
            headers=self.bearer_headers("lisi"),
        )
        self.assertEqual(cross_http.status_code, 404)

        owner_http = self.client.get(
            f"/runs/{run_id}/artifacts/{TIPPING_CONTOUR_SVG_FILENAME}",
            headers=self.bearer_headers("zhangsan"),
        )
        self.assertEqual(owner_http.status_code, 200)
        self.assert_valid_offline_svg(owner_http.text)

        # 5. Benchmark refresh preserves 2D tipping contour card in clinician_executive_dossier.html & passes Scope-A ACK
        self.mcp_call(
            "benchmark_rct_and_negative_control",
            {"run_id": run_id, "nct_id": "NCT01243424"},
            user="zhangsan",
        )
        manifest_post = self.mcp_call("get_tte_artifact_manifest", {"run_id": run_id}, user="zhangsan")
        dossier_post = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": EXECUTIVE_DOSSIER_FILENAME, "mode": "text"},
            user="zhangsan",
        )["text"]
        self.assertIn("2.4 未测混杂敏感性分析：Ding &amp; VanderWeele 二维临界翻转等高线与基线协变量条件偏关联标尺（S1-Slice-2）", dossier_post)
        self.assertIn("tipping-contour-svg", dossier_post)
        self.assertIn("tipping-covariate-benchmark-table", dossier_post)

        ack = self.mcp_call(
            "acknowledge_tte_handback",
            {
                "run_id": run_id,
                "manifest_sha256": manifest_post["manifest_sha256"],
                "client_saved_confirmed": True,
            },
            user="zhangsan",
        )
        self.assertEqual(ack["handback_state"], "acked")

        # 6. CLI --run-dir read-only extraction on zhangsan's persisted run dir
        user_run_dir = self.runs_dir / "users" / "zhangsan" / "runs" / run_id
        cli_extract_json = self.base / "extracted_from_run.json"
        cli_extract_svg = self.base / "extracted_from_run.svg"
        cli_run_res = self.run_cli(
            "tipping-contour",
            "--run-dir",
            str(user_run_dir),
            "--out-json",
            str(cli_extract_json),
            "--out-svg",
            str(cli_extract_svg),
        )
        self.assertEqual(cli_run_res.returncode, 0, cli_run_res.stderr)
        self.assertEqual(
            hashlib.sha256(cli_extract_svg.read_bytes()).hexdigest(),
            by_name_pre[TIPPING_CONTOUR_SVG_FILENAME]["sha256"],
        )

        # 7. Pure-synthetic :8614 hardlock volume verification across synthetic_only, user_cohort(SYN-*), and CCW + benchmark + ACK
        synth_vol = self.base / "synth_hardlock_8614"
        with mock.patch.dict(
            os.environ,
            {
                "EMULATRX_RUNS_DIR": str(synth_vol),
                "EMULATRX_MCP_USER_TOKENS_FILE": "",
                "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
                "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "1",
            },
        ):
            from emulatrx_preview import app as synth_app_mod

            synth_svc = importlib.reload(synth_app_mod)
            with TestClient(synth_svc.app) as s_client:
                shared_hdr = {
                    "Authorization": "Bearer " + "m" * 40,
                    "Accept": "application/json, text/event-stream",
                }

                def s_mcp(tool: str, args: dict) -> dict:
                    r = s_client.post(
                        "/mcp",
                        headers=shared_hdr,
                        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}},
                    )
                    self.assertEqual(r.status_code, 200, r.text)
                    self.assertFalse(r.json()["result"].get("isError"), r.text)
                    return json.loads(r.json()["result"]["content"][0]["text"])

                s_ing = s_mcp("ingest_cohort_session", {"sample_id": "t2dm_cv_carolina"})
                s_aud = s_mcp("audit_target_rct_alignment", {"nct_id": "NCT01243424", "session_id": s_ing["session_id"]})
                s_run = s_mcp(
                    "run_static_or_landmark_tte",
                    {
                        "project_mode": "user_cohort",
                        "session_id": s_ing["session_id"],
                        "target_rct": s_aud["target_rct"],
                        "seed": 42,
                        "bootstrap_iterations": 20,
                        "wait_seconds": 30,
                    },
                )
                s_rid = s_run["run_id"]
                ok_pre, err_pre, _ = inspect_synthetic_run_dir(synth_vol / s_rid)
                self.assertTrue(ok_pre, err_pre)

                s_mcp("benchmark_rct_and_negative_control", {"run_id": s_rid, "nct_id": "NCT01243424"})
                s_man = s_mcp("get_tte_artifact_manifest", {"run_id": s_rid})
                s_names = {item["name"] for item in s_man["artifacts"]}
                self.assertIn(TIPPING_CONTOUR_JSON_FILENAME, s_names)
                self.assertIn(TIPPING_CONTOUR_SVG_FILENAME, s_names)
                s_mcp(
                    "acknowledge_tte_handback",
                    {"run_id": s_rid, "manifest_sha256": s_man["manifest_sha256"], "client_saved_confirmed": True},
                )

                ccw_run = s_mcp(
                    "run_grace_period_ccw",
                    {"synthetic_scenario": "protective_effect", "cases": 600, "bootstrap_replicates": 15, "seed": 42},
                )
                ccw_man = s_mcp("get_tte_artifact_manifest", {"run_id": ccw_run["run_id"]})
                self.assertIn(TIPPING_CONTOUR_SVG_FILENAME, {item["name"] for item in ccw_man["artifacts"]})

                ok_post, err_post, _ = inspect_synthetic_run_dir(synth_vol / s_rid)
                self.assertTrue(ok_post, err_post)
                ok_ccw, err_ccw, _ = inspect_synthetic_run_dir(synth_vol / ccw_run["run_id"])
                self.assertTrue(ok_ccw, err_ccw)
                verify_volume_blank_or_synthetic(synth_vol)

        importlib.reload(self.service)

    # ------------------------------------------------------------------
    # [SYN 边界例] 95% CI 跨越 1.0 与点估计等于 1.0
    # ------------------------------------------------------------------
    def test_03_syn_boundary_ci_crosses_null_and_point_at_null(self) -> None:
        """[SYN 边界例] RR_CIF = 0.92 [0.85, 1.18] omits CI hyperbola; RR_CIF = 1.0 [0.88, 1.14] omits both hyperbolas."""
        c_cross = compute_tipping_point_contour(0.92, ci_low=0.85, ci_high=1.18, measure="RR_CIF", horizon_days=180)
        self.assertIs(c_cross["ci_crosses_null"], True)
        self.assertEqual(c_cross["evalue_ci_limit"], 1.0)
        self.assertEqual(c_cross["rr_star_ci"], 1.0)
        self.assertEqual(c_cross["ci_curve_points"], [])
        self.assertGreater(len(c_cross["point_curve_points"]), 20)
        self.assertEqual(c_cross["ci_status_note_zh"], CI_CROSSES_NULL_NOTE_ZH)

        svg_cross = render_tipping_point_contour_svg(c_cross)
        self.assert_valid_offline_svg(svg_cross)
        self.assertIn('class="tipping-curve-point"', svg_cross)
        self.assertNotIn('class="tipping-curve-ci"', svg_cross)
        self.assertNotIn('class="tipping-anchor-ci"', svg_cross)
        self.assertIn("无需额外未测混杂即可跨越无效线（CI E-value = 1.0）", svg_cross)

        html_cross = render_tipping_point_contour_html_card(c_cross, svg_markup=svg_cross)
        self.assertIn("无需额外未测混杂即可跨越无效线（CI E-value = 1.0）", html_cross)
        self.assertNotIn("http://", html_cross.lower())
        self.assertNotIn("https://", html_cross.lower())

        c_null = compute_tipping_point_contour(1.0, ci_low=0.88, ci_high=1.14, measure="RR_CIF", horizon_days=180)
        self.assertTrue(c_null["point_at_null"])
        self.assertEqual(c_null["evalue_point"], 1.0)
        self.assertEqual(c_null["point_curve_points"], [])
        self.assertIs(c_null["ci_crosses_null"], True)
        self.assertEqual(c_null["evalue_ci_limit"], 1.0)
        self.assertEqual(c_null["ci_curve_points"], [])

        svg_null = render_tipping_point_contour_svg(c_null)
        self.assert_valid_offline_svg(svg_null)
        self.assertNotIn('class="tipping-curve-point"', svg_null)
        self.assertNotIn('class="tipping-curve-ci"', svg_null)
        self.assertNotIn('class="tipping-anchor-point"', svg_null)
        self.assertNotIn('class="tipping-anchor-ci"', svg_null)
        self.assertIn("RR = 1.0", svg_null)

    # ------------------------------------------------------------------
    # [SYN 反例 1] 上游均衡/重叠门禁未过（exit 3）失败关闭
    # ------------------------------------------------------------------
    def test_04_syn_counterexample_upstream_gate_blocked_exit_3_zero_svg_rendering(self) -> None:
        """[SYN 反例 1] Exit-3 gate-blocked runs emit 0 tipping SVGs across files, HTML reports, MCP, and CLI."""
        strict_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        strict_proto["estimand"]["diagnostic_gates"]["positivity_epsilon"] = 0.49
        proto_path = self.base / "blocked_proto.json"
        proto_path.write_text(json.dumps(strict_proto), encoding="utf-8")

        # 1. CLI run-synthetic blocked -> exit 3, zero tipping artifacts, 0 tipping SVGs in dossier
        blk_cli_dir = self.base / "blocked_cli_bundle"
        r_pipe = self.run_cli(
            "run-synthetic",
            "--protocol",
            str(proto_path),
            "--seed",
            "11",
            "--cases",
            "300",
            "--weight-method",
            "overlap",
            "--bootstrap-iterations",
            "20",
            "--out",
            str(blk_cli_dir),
        )
        self.assertEqual(r_pipe.returncode, 3, r_pipe.stderr)
        self.assertFalse((blk_cli_dir / TIPPING_CONTOUR_SVG_FILENAME).exists())
        self.assertFalse((blk_cli_dir / TIPPING_CONTOUR_JSON_FILENAME).exists())
        dossier_blk = (blk_cli_dir / EXECUTIVE_DOSSIER_FILENAME).read_text(encoding="utf-8")
        self.assertEqual(dossier_blk.count("tipping-contour-svg"), 0)
        self.assertNotIn("data-tipping-contour-slice=", dossier_blk)
        self.assertNotIn("tipping-covariate-benchmark-table", dossier_blk)

        # 2. CLI tipping-contour --run-dir <blocked_dir> -> exit 3 and ZERO output files written
        attempt_json = self.base / "should_not_exist.json"
        attempt_svg = self.base / "should_not_exist.svg"
        r_tc_blk = self.run_cli(
            "tipping-contour",
            "--run-dir",
            str(blk_cli_dir),
            "--out-json",
            str(attempt_json),
            "--out-svg",
            str(attempt_svg),
        )
        self.assertEqual(r_tc_blk.returncode, 3, r_tc_blk.stderr)
        self.assertFalse(attempt_json.exists())
        self.assertFalse(attempt_svg.exists())
        with self.assertRaises(GateBlockedError):
            load_tipping_contour_from_run_dir(blk_cli_dir)

        # 3. MCP/Web blocked run -> 0 tipping artifacts in manifest, None in summary, 0 tipping SVGs in HTML views
        mcp_blk = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "synthetic_only",
                "protocol": strict_proto,
                "cases": 300,
                "seed": 11,
                "bootstrap_iterations": 20,
                "wait_seconds": 30,
            },
            user="zhangsan",
        )
        blk_rid = mcp_blk["run_id"]
        self.assertEqual(mcp_blk["gate_status"], "blocked")
        blk_man = self.mcp_call("get_tte_artifact_manifest", {"run_id": blk_rid}, user="zhangsan")
        blk_names = {item["name"] for item in blk_man["artifacts"]}
        self.assertNotIn(TIPPING_CONTOUR_SVG_FILENAME, blk_names)
        self.assertNotIn(TIPPING_CONTOUR_JSON_FILENAME, blk_names)

        blk_sum = self.mcp_call("get_tte_result_summary", {"run_id": blk_rid}, user="zhangsan")
        self.assertIsNone(blk_sum["tipping_point_sensitivity"])

        rep_resp = self.client.get(f"/runs/{blk_rid}/report", headers=self.bearer_headers("zhangsan"))
        self.assertEqual(rep_resp.status_code, 200)
        self.assertEqual(rep_resp.text.count("tipping-contour-svg"), 0)

        # Even if forged estimates are passed with gate_status="blocked" to render_executive_dossier, 0 tipping SVG
        forged_est = {
            "co_presented_comparison_table": [
                {
                    "horizon_day": 180,
                    "rr_cif_primary": 0.65,
                    "rr_cif_primary_ci_lower": 0.50,
                    "rr_cif_primary_ci_upper": 0.85,
                }
            ]
        }
        forged_dossier = render_executive_dossier(PREVIEW_PROTOCOL, gate_status="blocked", estimates=forged_est)["html"]
        self.assertEqual(forged_dossier.count("tipping-contour-svg"), 0)

    # ------------------------------------------------------------------
    # [SYN 反例 2] 退化入参、防逐行泄露、防 XSS 与回滚开关
    # ------------------------------------------------------------------
    def test_05_syn_counterexample_invalid_inputs_ipd_prohibition_xss_and_rollback(self) -> None:
        """[SYN 反例 2] Reject RR<=0/NaN/Inf/bool/bad CI/RD, ROW_LEVEL_DATA_PROHIBITED, XSS, OUTPUT_EXISTS, and flag=0."""
        # 1. Invalid numeric / CI / boolean / non-ratio inputs
        bad_calls: list[dict] = [
            {"rr": 0.0},
            {"rr": -0.72},
            {"rr": math.nan},
            {"rr": math.inf},
            {"rr": -math.inf},
            {"rr": True},
            {"rr": False},
            {"rr": "0.70"},
            {"rr": None},
            {"rr": 0.70, "ci_low": 0.58},  # single-sided CI
            {"rr": 0.70, "ci_high": 0.84},  # single-sided CI
            {"rr": 0.70, "ci_low": -0.1, "ci_high": 0.84},
            {"rr": 0.70, "ci_low": 0.90, "ci_high": 0.80},  # ci_low > ci_high
            {"rr": 0.70, "ci_low": 0.75, "ci_high": 0.95},  # rr outside [ci_low, ci_high]
            {"rr": 0.70, "ci_low": 0.58, "ci_high": 0.84, "measure": "RD"},
            {"rr": 0.70, "ci_low": 0.58, "ci_high": 0.84, "measure": "sHR"},
            {"rr": 0.70, "horizon_days": 0},
        ]
        for kwargs in bad_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ContractError):
                    compute_tipping_point_contour(**kwargs)

        # RD-only estimates dict without RR_CIF must fail closed on strict extraction (never substitute RD for RR)
        rd_only_estimates = {
            "co_presented_comparison_table": [
                {
                    "horizon_day": 180,
                    "rd_primary": -0.08,
                    "rd_primary_ci_lower": -0.12,
                    "rd_primary_ci_upper": -0.04,
                    "rr_cif_primary": None,
                }
            ]
        }
        self.assertIsNone(extract_tipping_contour_from_estimates(rd_only_estimates, strict=False))
        with self.assertRaises(ContractError) as rd_err:
            extract_tipping_contour_from_estimates(rd_only_estimates, strict=True)
        self.assertEqual(rd_err.exception.code, "MISSING_RATIO_ESTIMATE")

        # 2. Anti-IPD / subject-ID rejection (ROW_LEVEL_DATA_PROHIBITED)
        for bad_ctx in (
            {"rows": [{"age": 65}]},
            {"nested": {"subject_id": "SYN-000001"}},
            {"patients": ["SYN-000001"]},
            {"ipd": True},
        ):
            with self.assertRaises(ContractError) as ipd_ctx:
                compute_tipping_point_contour(0.70, extra_context=bad_ctx)
            self.assertEqual(ipd_ctx.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

        # 3. XSS & external SVG paint server protection
        malicious_label = '<script>alert("xss")</script><svg onload=alert(1)>"\'&'
        xss_contour = compute_tipping_point_contour(
            0.70,
            ci_low=0.58,
            ci_high=0.84,
            measure_label=malicious_label,
            contrast_label='<img src=x onerror=alert(2)>',
        )
        xss_svg = render_tipping_point_contour_svg(xss_contour)
        self.assert_valid_offline_svg(xss_svg)
        self.assertNotIn("<script>", xss_svg)
        self.assertNotIn("<svg onload=", xss_svg)
        self.assertIn("&lt;script&gt;", xss_svg)
        self.assertIn("&lt;svg onload=alert(1)&gt;", xss_svg)

        xss_card = render_tipping_point_contour_html_card(
            xss_contour,
            svg_markup=xss_svg,
            heading_zh="<script>evil()</script>",
        )
        self.assertNotIn("<script>", xss_card)
        self.assertIn("&lt;script&gt;evil()&lt;/script&gt;", xss_card)

        with self.assertRaises(ContractError) as paint_err:
            render_tipping_point_contour_svg(xss_contour, palette={"point_curve": "url(https://evil.example/#p)"})
        self.assertEqual(paint_err.exception.code, "INVALID_SVG_COLOR")

        # 4. OUTPUT_EXISTS non-overwrite exit 2
        existing_json = self.base / "already_exists.json"
        existing_json.write_text('{"keep": true}\n', encoding="utf-8")
        dup_cli = self.run_cli("tipping-contour", "--rr", "0.70", "--out-json", str(existing_json))
        self.assertEqual(dup_cli.returncode, 2)
        self.assertIn("OUTPUT_EXISTS", dup_cli.stderr)
        self.assertEqual(existing_json.read_text(encoding="utf-8"), '{"keep": true}\n')

        # 5. Rollback switch EMULATRX_ENABLE_TIPPING_CONTOUR=0
        disabled_cli = self.run_cli(
            "tipping-contour",
            "--rr",
            "0.70",
            env_overrides={"EMULATRX_ENABLE_TIPPING_CONTOUR": "0"},
        )
        self.assertEqual(disabled_cli.returncode, 2)
        self.assertIn("TIPPING_CONTOUR_FEATURE_DISABLED", disabled_cli.stderr)

        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_TIPPING_CONTOUR": "0"}):
            off_run = self.mcp_call(
                "run_static_or_landmark_tte",
                {
                    "project_mode": "synthetic_only",
                    "protocol": PREVIEW_PROTOCOL,
                    "cases": 400,
                    "seed": 42,
                    "bootstrap_iterations": 20,
                    "wait_seconds": 30,
                },
                user="zhangsan",
            )
            off_rid = off_run["run_id"]
            self.assertEqual(off_run["gate_status"], "passed")
            off_man = self.mcp_call("get_tte_artifact_manifest", {"run_id": off_rid}, user="zhangsan")
            off_names = {item["name"] for item in off_man["artifacts"]}
            self.assertNotIn(TIPPING_CONTOUR_JSON_FILENAME, off_names)
            self.assertNotIn(TIPPING_CONTOUR_SVG_FILENAME, off_names)

            off_sum = self.mcp_call("get_tte_result_summary", {"run_id": off_rid}, user="zhangsan")
            self.assertIsNone(off_sum["tipping_point_sensitivity"])

            off_dossier = self.mcp_call(
                "export_tte_artifact",
                {"run_id": off_rid, "artifact_name": EXECUTIVE_DOSSIER_FILENAME, "mode": "text"},
                user="zhangsan",
            )["text"]
            self.assertEqual(off_dossier.count("tipping-contour-svg"), 0)

            off_rep = self.mcp_call(
                "export_tte_artifact",
                {"run_id": off_rid, "artifact_name": "report.html", "mode": "text"},
                user="zhangsan",
            )["text"]
            self.assertEqual(off_rep.count("tipping-contour-svg"), 0)

            off_http = self.client.get(
                f"/runs/{off_rid}/artifacts/{TIPPING_CONTOUR_SVG_FILENAME}",
                headers=self.bearer_headers("zhangsan"),
            )
            self.assertEqual(off_http.status_code, 503)
            self.assertIn("TIPPING_CONTOUR_FEATURE_DISABLED", off_http.text)

    # ------------------------------------------------------------------
    # [Codex Round-1 Audit Regression Probes] Blocking 1 & 2 + Non-blocking 1
    # ------------------------------------------------------------------
    def test_06_codex_audit_round1_regression_probes(self) -> None:
        """Regression probes for PR #45 Round-1 audit: strict scale allowlist, untrusted svg_markup rejection, and 0-lower-bound CI provenance."""
        # 1. Blocking 1: non-RR scales (csHR, HR, OR, sHR, RD, unknown_scale) must never be rewritten to RR
        disallowed_scales = ("csHR", "HR", "OR", "sHR", "RD", "RISK_DIFFERENCE", "unknown_scale", "")
        for bad_scale in disallowed_scales:
            for scale_field in ("effect_scale", "measure", "measure_type"):
                payload = {"rr": 0.70, scale_field: bad_scale}
                with self.subTest(blocking1_scale=bad_scale, field=scale_field):
                    self.assertIsNone(extract_tipping_contour_from_estimates(payload, strict=False))
                    with self.assertRaises(ContractError) as sc_err:
                        extract_tipping_contour_from_estimates(payload, strict=True)
                    self.assertEqual(sc_err.exception.code, "UNSUPPORTED_TIPPING_MEASURE")

            run_dir = self.base / f"bad_scale_dir_{bad_scale or 'empty'}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "estimates.json").write_text(
                json.dumps({"rr": 0.70, "effect_scale": bad_scale}),
                encoding="utf-8",
            )
            self.assertIsNone(attach_tipping_contour_to_bundle_dir(run_dir))
            self.assertFalse((run_dir / TIPPING_CONTOUR_JSON_FILENAME).exists())
            self.assertFalse((run_dir / TIPPING_CONTOUR_SVG_FILENAME).exists())

            out_j = self.base / f"probe_{bad_scale or 'empty'}.json"
            out_s = self.base / f"probe_{bad_scale or 'empty'}.svg"
            cli_bad = self.run_cli(
                "tipping-contour",
                "--run-dir",
                str(run_dir),
                "--out-json",
                str(out_j),
                "--out-svg",
                str(out_s),
            )
            self.assertEqual(cli_bad.returncode, 2, cli_bad.stderr)
            self.assertIn("UNSUPPORTED_TIPPING_MEASURE", cli_bad.stderr)
            self.assertFalse(out_j.exists())
            self.assertFalse(out_s.exists())

        # Conflicting valid + invalid explicit scale keys must also fail closed
        conflict_payload = {"rr": 0.70, "effect_scale": "RR", "measure": "csHR"}
        self.assertIsNone(extract_tipping_contour_from_estimates(conflict_payload, strict=False))
        with self.assertRaises(ContractError) as conf_err:
            extract_tipping_contour_from_estimates(conflict_payload, strict=True)
        self.assertEqual(conf_err.exception.code, "UNSUPPORTED_TIPPING_MEASURE")

        # 2. Blocking 2: render_tipping_point_contour_html_card must reject any untrusted or tampered svg_markup
        valid_contour = compute_tipping_point_contour(0.70, ci_low=0.58, ci_high=0.84, measure="RR_CIF", horizon_days=365)
        legit_svg = render_tipping_point_contour_svg(valid_contour)
        tampered_markups: list[object] = [
            '<svg onload="alert(1)"><script>alert(1)</script></svg>',
            '<svg><image href="https://evil.example/pixel.png"/></svg>',
            legit_svg.replace("</svg>", '<image href="https://evil.example/x.png"/></svg>'),
            legit_svg.replace("<svg ", '<svg onload="alert(1)" ', 1),
            legit_svg.replace("#0f766e", "url(https://evil.example/#paint)", 1),
            legit_svg + "<!-- tampered -->",
            12345,
            True,
        ]
        for bad_svg in tampered_markups:
            with self.subTest(blocking2_svg=str(bad_svg)[:60]):
                with self.assertRaises(ContractError) as svg_err:
                    render_tipping_point_contour_html_card(valid_contour, svg_markup=bad_svg)  # type: ignore[arg-type]
                self.assertEqual(svg_err.exception.code, "UNTRUSTED_SVG_MARKUP")

        # Legitimate deterministic SVG (with or without trailing newline / xmlns) remains accepted
        accepted_card = render_tipping_point_contour_html_card(valid_contour, svg_markup=legit_svg + "\n")
        self.assertIn("tipping-contour-svg", accepted_card)
        self.assertNotIn("http://", accepted_card.lower())
        self.assertNotIn("<script", accepted_card.lower())

        # 3. Non-blocking 1: non-positive bootstrap CI lower bound (ci_low=0.0) omits CI hyperbola with accurate provenance
        zero_ci_cases = [
            (0.92, "omitted_nonpositive_lower_bound", False),
            (1.15, "omitted_nonpositive_lower_bound_crosses_null", True),
        ]
        for hi_bound, expected_status, expects_cross_mention in zero_ci_cases:
            with self.subTest(nonblocking1_hi=hi_bound):
                est_payload = {
                    "horizons_days": [180],
                    "co_presented_comparison_table": [
                        {
                            "horizon_day": 180,
                            "contrast_id": "arm_active_vs_arm_comparator",
                            "rr_cif_primary": 0.65,
                            "rr_cif_primary_ci_lower": 0.0,
                            "rr_cif_primary_ci_upper": hi_bound,
                            "rd_primary": -0.05,
                            "rd_primary_ci_lower": -0.09,
                            "rd_primary_ci_upper": -0.01,
                        }
                    ],
                    "arm_cif_summaries": {},
                    "methodological_warnings": {},
                }
                c_deg = extract_tipping_contour_from_estimates(est_payload, strict=False)
                self.assertIsNotNone(c_deg)
                assert c_deg is not None
                self.assertEqual(c_deg["ci_status"], expected_status)
                self.assertEqual(c_deg["raw_ci_low"], 0.0)
                self.assertAlmostEqual(c_deg["raw_ci_high"], hi_bound, places=12)
                self.assertIsNone(c_deg["ci_low"])
                self.assertIsNone(c_deg["ci_high"])
                self.assertEqual(c_deg["ci_curve_points"], [])
                self.assertIn("下限非正", c_deg["ci_status_note_zh"])
                self.assertIn("已安全省略", c_deg["ci_status_note_zh"])
                self.assertNotIn("未提供", c_deg["ci_status_note_zh"])
                if expects_cross_mention:
                    self.assertIn("跨越/触及无效值 1.0", c_deg["ci_status_note_zh"])

                sum_deg = build_tipping_sensitivity_summary(c_deg)
                self.assertEqual(sum_deg["ci_status"], expected_status)
                self.assertIn("下限非正", sum_deg["ci_status_note_zh"])
                self.assertNotIn("未提供", sum_deg["ci_status_note_zh"])

                svg_deg = render_tipping_point_contour_svg(c_deg)
                self.assert_valid_offline_svg(svg_deg)
                self.assertIn('class="tipping-curve-point"', svg_deg)
                self.assertNotIn('class="tipping-curve-ci"', svg_deg)
                self.assertIn("下界≤0", svg_deg)
                self.assertNotIn("未提供", svg_deg)
                self.assertNotIn("95% CI 未传入", svg_deg)

                dossier_deg = render_executive_dossier(
                    PREVIEW_PROTOCOL,
                    gate_status="passed",
                    estimates=est_payload,
                )["html"]
                self.assertIn("tipping-contour-svg", dossier_deg)
                self.assertIn("下限非正", dossier_deg)
                self.assertNotIn("未提供 95% 置信区间", dossier_deg)

                # Bundle attach + CLI --run-dir roundtrip on passed bundle with ci_low=0.0 exits 0 & matches SHA-256
                z_dir = self.base / f"zero_ci_bundle_{str(hi_bound).replace('.', '_')}"
                z_dir.mkdir(parents=True, exist_ok=True)
                (z_dir / "estimates.json").write_text(json.dumps(est_payload), encoding="utf-8")
                (z_dir / "status.json").write_text(
                    json.dumps({"state": "completed", "gate_status": "passed"}),
                    encoding="utf-8",
                )
                attached = attach_tipping_contour_to_bundle_dir(z_dir)
                self.assertIsNotNone(attached)
                assert attached is not None

                cli_z_json = self.base / f"cli_zero_{str(hi_bound).replace('.', '_')}.json"
                cli_z_svg = self.base / f"cli_zero_{str(hi_bound).replace('.', '_')}.svg"
                cli_z = self.run_cli(
                    "tipping-contour",
                    "--run-dir",
                    str(z_dir),
                    "--out-json",
                    str(cli_z_json),
                    "--out-svg",
                    str(cli_z_svg),
                )
                self.assertEqual(cli_z.returncode, 0, cli_z.stderr)
                self.assertEqual(
                    hashlib.sha256(cli_z_svg.read_bytes()).hexdigest(),
                    attached["contour_svg_sha256"],
                )

        # True omitted CI (no CI provided at all) continues to report ci_status == "not_provided"
        c_unprovided = compute_tipping_point_contour(0.65, measure="RR_CIF", horizon_days=180)
        self.assertEqual(c_unprovided["ci_status"], "not_provided")
        self.assertIn("未提供 95% 置信区间", c_unprovided["ci_status_note_zh"])

    # ------------------------------------------------------------------
    # [Codex Round-2 Audit Regression Probes] Explicit null scale fail-closed
    # ------------------------------------------------------------------
    def test_07_codex_audit_round2_explicit_null_scale_probes(self) -> None:
        """Regression probes for PR #45 Round-2 audit: explicit None (JSON null) scale keys must fail closed everywhere."""
        scale_keys = ("effect_scale", "measure", "measure_type", "scale")
        for idx, sk in enumerate(scale_keys):
            payloads = [
                ("scalar_rr", {"rr": 0.70, sk: None}),
                ("scalar_rr_cif", {"rr_cif": 0.70, "ci_low": 0.58, "ci_high": 0.84, sk: None}),
                (
                    "static_row",
                    {
                        "horizons_days": [180],
                        "co_presented_comparison_table": [
                            {
                                "horizon_day": 180,
                                "rr_cif_primary": 0.70,
                                "rr_cif_primary_ci_lower": 0.58,
                                "rr_cif_primary_ci_upper": 0.84,
                                sk: None,
                            }
                        ],
                    },
                ),
                (
                    "ccw_row",
                    {
                        "horizon_estimates": [
                            {
                                "horizon_day": 180,
                                "ccw_rr_cif_event1": 0.70,
                                "ccw_rr_cif_event1_ci_lower": 0.58,
                                "ccw_rr_cif_event1_ci_upper": 0.84,
                                sk: None,
                            }
                        ]
                    },
                ),
                (
                    "static_top_level_null",
                    {
                        sk: None,
                        "co_presented_comparison_table": [
                            {
                                "horizon_day": 180,
                                "rr_cif_primary": 0.70,
                                "rr_cif_primary_ci_lower": 0.58,
                                "rr_cif_primary_ci_upper": 0.84,
                            }
                        ],
                    },
                ),
            ]
            for shape_name, bad_payload in payloads:
                with self.subTest(scale_key=sk, shape=shape_name):
                    self.assertIsNone(extract_tipping_contour_from_estimates(bad_payload, strict=False))
                    with self.assertRaises(ContractError) as null_err:
                        extract_tipping_contour_from_estimates(bad_payload, strict=True)
                    self.assertEqual(null_err.exception.code, "UNSUPPORTED_TIPPING_MEASURE")

                    null_dir = self.base / f"round2_null_{idx}_{sk}_{shape_name}"
                    null_dir.mkdir(parents=True, exist_ok=True)
                    est_name = "ccw_estimates.json" if shape_name == "ccw_row" else "estimates.json"
                    (null_dir / est_name).write_text(json.dumps(bad_payload), encoding="utf-8")

                    self.assertIsNone(attach_tipping_contour_to_bundle_dir(null_dir))
                    self.assertFalse((null_dir / TIPPING_CONTOUR_JSON_FILENAME).exists())
                    self.assertFalse((null_dir / TIPPING_CONTOUR_SVG_FILENAME).exists())

                    out_j = self.base / f"r2_{idx}_{sk}_{shape_name}.json"
                    out_s = self.base / f"r2_{idx}_{sk}_{shape_name}.svg"
                    cli_null = self.run_cli(
                        "tipping-contour",
                        "--run-dir",
                        str(null_dir),
                        "--out-json",
                        str(out_j),
                        "--out-svg",
                        str(out_s),
                    )
                    self.assertEqual(cli_null.returncode, 2, cli_null.stderr)
                    self.assertIn("UNSUPPORTED_TIPPING_MEASURE", cli_null.stderr)
                    self.assertFalse(out_j.exists())
                    self.assertFalse(out_s.exists())


class TippingPointCovariateBenchmarksSlice2Tests(unittest.TestCase):
    """Comprehensive positive, boundary, collinear/separated, gate-blocked, and security tests for S1-Slice 2."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "EMULATRX_OFFLINE_RCT_CATALOG": "1",
                "EMULATRX_ENABLE_BENCHMARKING": "1",
                "EMULATRX_ENABLE_EXECUTIVE_DOSSIER": "1",
                "EMULATRX_ENABLE_PROTOCOL_DOC": "1",
                "EMULATRX_ENABLE_TIPPING_CONTOUR": "1",
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def run_cli(self, *args: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1"}
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            [sys.executable, "-m", "emulatrx_tte", *args],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_valid_hex_only_offline_svg(self, svg_text: str) -> ET.Element:
        stripped_ns = svg_text.replace('xmlns="http://www.w3.org/2000/svg"', "")
        lower_raw = stripped_ns.lower()
        for forbidden_raw in ("<script", "javascript:", "http://", "https://", "url("):
            self.assertNotIn(forbidden_raw, lower_raw)

        hex_re = os.sys.modules["re"].compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
        root = ET.fromstring(svg_text)
        for elem in root.iter():
            local_tag = elem.tag.split("}", 1)[-1].lower()
            self.assertNotIn(local_tag, {"script", "iframe", "foreignobject", "image", "embed", "object"})
            for attr_name, attr_val in elem.attrib.items():
                local_attr = attr_name.split("}", 1)[-1].lower()
                self.assertFalse(local_attr.startswith("on"), f"Forbidden event handler attribute: {attr_name}")
                val_str = str(attr_val).strip()
                for forbidden_val in ("javascript:", "http://", "https://", "url("):
                    self.assertNotIn(forbidden_val, val_str.lower())
                if local_attr in ("fill", "stroke") and val_str != "none":
                    self.assertIsNotNone(
                        hex_re.fullmatch(val_str),
                        f"SVG paint attribute {local_attr}={val_str!r} is not a strict #RGB/#RRGGBB hex literal",
                    )
        return root

    @staticmethod
    def _build_seeded_syn_confounded_cohort(seed: int = 20261215, n: int = 1600):
        import numpy as np
        import pandas as pd
        from scipy.special import expit

        rng = np.random.default_rng(seed)
        # 1. Strong binary confounder {0, 1}: positively increases both treatment and primary event risk
        x_strong_bin = rng.binomial(1, 0.42, size=n).astype(np.float64)
        # 2. Strong continuous confounder (scaled age/severity): negatively shifts treatment (raw_direction_cd="negative"),
        #    positively increases primary event risk (raw_direction_cy="positive")
        x_strong_cont = rng.normal(loc=62.0, scale=11.5, size=n)
        x_cont_centered = (x_strong_cont - 62.0) / 11.5
        # 3. Weak noise continuous covariate: minimal association with both treatment and outcome
        x_noise_cont = rng.normal(loc=0.0, scale=1.0, size=n)

        p_treat = expit(-0.25 + 1.35 * x_strong_bin - 0.95 * x_cont_centered + 0.02 * x_noise_cont)
        t_vec = rng.binomial(1, p_treat, size=n).astype(np.float64)

        # Survival competing-risks times over [0, 365]
        lam1 = 0.0014 * np.exp(-0.35 * t_vec + 1.15 * x_strong_bin + 0.85 * x_cont_centered + 0.01 * x_noise_cont)
        lam2 = 0.0004 * np.exp(0.20 * x_strong_bin)
        lam_c = np.full(n, 0.0003, dtype=np.float64)

        t1 = rng.exponential(1.0 / lam1)
        t2 = rng.exponential(1.0 / lam2)
        tc = rng.exponential(1.0 / lam_c)
        admin_end = 540.0

        dur = np.minimum(np.minimum(t1, t2), np.minimum(tc, admin_end))
        ev = np.zeros(n, dtype=np.int64)
        is_ev1 = (t1 <= t2) & (t1 <= tc) & (t1 <= admin_end)
        is_ev2 = (~is_ev1) & (t2 <= tc) & (t2 <= admin_end)
        ev[is_ev1] = 1
        ev[is_ev2] = 2

        df = pd.DataFrame(
            {
                "subject_id": [f"SYN-{i + 1:06d}" for i in range(n)],
                "simulation_or_data_label": ["SYN-Slice2-UnitTest"] * n,
                "treatment_arm": np.where(t_vec > 0.5, "strategy_active", "strategy_control"),
                "duration_day": np.round(np.maximum(dur, 0.5), 6),
                "event_code": ev,
                "x_strong_bin": x_strong_bin.astype(int),
                "x_strong_cont": np.round(x_strong_cont, 6),
                "x_noise_cont": np.round(x_noise_cont, 6),
            }
        )
        protocol = {
            "protocol_version": "1.0",
            "study_title": "SYN 二元与连续强混杂标尺方法学验证方案",
            "simulation_or_data_label": "教学与方法学合成基准，非真实患者数据、非临床疗效证据",
            "eligibility": {"inclusion_criteria": [], "exclusion_criteria": []},
            "time_zero": {
                "anchor_event": "first_eligible_strategy_initiation",
                "day_offset": 0,
                "landmark_day": 0,
                "description": "Baseline day 0",
            },
            "treatment_strategies": [
                {"id": "strategy_control", "label": "对照策略", "role": "control"},
                {"id": "strategy_active", "label": "干预策略", "role": "active"},
            ],
            "assignment_mode": "observational_baseline",
            "followup": {"horizon_days": [180.0, 365.0], "administrative_end_day": 540.0},
            "outcomes": {
                "primary_event_code": 1,
                "competing_event_codes": [2],
                "censor_code": 0,
                "competing_event_handling": "explicit_cif_and_subdistribution",
            },
            "estimand": {
                "target_estimand": "ATO",
                "effect_measures": ["RD", "RR_CIF", "sHR", "csHR"],
                "diagnostic_gates": {"max_abs_smd": 0.15, "min_ess_ratio": 0.20, "positivity_epsilon": 0.01},
            },
            "covariates": [
                {"name": "x_strong_bin", "type": "binary", "assessed_day_offset": 0, "description": "强二元基线混杂因子"},
                {"name": "x_strong_cont", "type": "continuous", "assessed_day_offset": 0, "description": "强连续基线混杂因子"},
                {"name": "x_noise_cont", "type": "continuous", "assessed_day_offset": 0, "description": "弱背景连续协变量"},
            ],
        }
        return df, protocol, t_vec, (ev == 1).astype(np.float64), df["duration_day"].to_numpy(dtype=np.float64)

    # ------------------------------------------------------------------
    # [Test 1] 纯解析零漂移回归（PR #45 全量样例逐点 < 1e-12）
    # ------------------------------------------------------------------
    def test_s2_01_analytical_zero_drift_regression_with_and_without_benchmarks(self) -> None:
        """[S1-Slice 2 Test 1] Pure analytical hyperbolas & E-value diagonals have < 1e-12 zero drift when benchmarks are overlaid."""
        sample_benchmarks = [
            {
                "covariate": "x_strong_bin",
                "label": "强二元混杂",
                "contrast_type": "binary_1_vs_0",
                "rr_cd": 2.15,
                "rr_cy": 2.40,
            },
            {
                "covariate": "x_extreme_offchart",
                "label": "超量程连续混杂",
                "contrast_type": "continuous_iqr_p75_vs_p25",
                "p25": 48.0,
                "p75": 74.0,
                "iqr_span": 26.0,
                "rr_cd": 14.50,
                "rr_cy": 12.20,
            },
        ]
        pr45_cases = [
            (0.70, 0.58, 0.84, "RR_CIF", 365.0),
            (1.45, 1.15, 1.82, "RR_CIF", 365.0),
            (0.92, 0.85, 1.18, "RR_CIF", 180.0),
            (1.00, 0.88, 1.14, "RR_CIF", 180.0),
            (0.65, None, None, "RR", None),
            (2.80, 1.90, 4.10, "RR", 90.0),
        ]
        for rr, lo, hi, meas, h_day in pr45_cases:
            with self.subTest(rr=rr, lo=lo, hi=hi, measure=meas):
                pure = compute_tipping_point_contour(rr, ci_low=lo, ci_high=hi, measure=meas, horizon_days=h_day)
                overlaid = compute_tipping_point_contour(
                    rr,
                    ci_low=lo,
                    ci_high=hi,
                    measure=meas,
                    horizon_days=h_day,
                    measured_covariate_benchmarks=sample_benchmarks,
                )
                self.assertIs(pure["measured_covariate_benchmarks_included"], False)
                self.assertIs(overlaid["measured_covariate_benchmarks_included"], True)

                for exact_key in ("rr_star_point", "evalue_point", "diagonal_equivalence_max_rel_error"):
                    self.assertLess(abs(float(pure[exact_key]) - float(overlaid[exact_key])), 1e-12)
                self.assertEqual(pure["axis_domain"], overlaid["axis_domain"])
                self.assertEqual(pure["asymptotes"], overlaid["asymptotes"])
                self.assertEqual(pure["diagonal_anchors"], overlaid["diagonal_anchors"])

                ref_ev = compute_evalue(rr, ci_lower=lo, ci_upper=hi, measure_type=meas, has_competing_risks=(meas == "RR_CIF"))
                self.assertLess(abs(overlaid["evalue_point"] - ref_ev["point_estimate"]) / max(ref_ev["point_estimate"], 1.0), 1e-12)
                if lo is not None and hi is not None:
                    assert overlaid["evalue_ci_limit"] is not None
                    self.assertLess(abs(pure["evalue_ci_limit"] - overlaid["evalue_ci_limit"]), 1e-12)
                    self.assertLess(
                        abs(overlaid["evalue_ci_limit"] - ref_ev["ci_limit_closer_to_null"])
                        / max(ref_ev["ci_limit_closer_to_null"], 1.0),
                        1e-12,
                    )

                self.assertEqual(len(pure["point_curve_points"]), len(overlaid["point_curve_points"]))
                for p_pt, o_pt in zip(pure["point_curve_points"], overlaid["point_curve_points"]):
                    self.assertLess(abs(p_pt["rr_ud"] - o_pt["rr_ud"]), 1e-12)
                    self.assertLess(abs(p_pt["rr_uy"] - o_pt["rr_uy"]), 1e-12)

                self.assertEqual(len(pure["ci_curve_points"]), len(overlaid["ci_curve_points"]))
                for p_pt, o_pt in zip(pure["ci_curve_points"], overlaid["ci_curve_points"]):
                    self.assertLess(abs(p_pt["rr_ud"] - o_pt["rr_ud"]), 1e-12)
                    self.assertLess(abs(p_pt["rr_uy"] - o_pt["rr_uy"]), 1e-12)

                # Off-chart benchmark marks clipped_to_axis_domain=True without distorting axis_domain
                by_cov = {b["covariate"]: b for b in overlaid["measured_covariate_benchmarks"]}
                self.assertTrue(by_cov["x_extreme_offchart"]["clipped_to_axis_domain"])

    # ------------------------------------------------------------------
    # [Test 2] SYN-* 强混杂二元 + 连续协变量正例（含 CLI / 总报告 / CCW / NCO 兼容）
    # ------------------------------------------------------------------
    def test_s2_02_syn_strong_binary_and_continuous_iqr_confounders_and_cli_dossier(self) -> None:
        """[S1-Slice 2 Test 2] Seeded SYN-* binary (1 vs 0) + continuous (P75 vs P25 IQR) conditional partial benchmarks."""
        import numpy as np

        df, proto, t_vec, e_vec, d_vec = self._build_seeded_syn_confounded_cohort(seed=20261215, n=1600)
        res = estimate_measured_covariate_benchmarks(
            df,
            covariate_specs=proto["covariates"],
            treatment_vec=t_vec,
            primary_event_vec=e_vec,
            duration_vec=d_vec,
            horizon_days=365.0,
            landmark_day=0.0,
        )
        self.assertIs(res["measured_covariate_benchmarks_included"], True)
        self.assertEqual(res["benchmark_method"], BENCHMARK_METHOD_CONDITIONAL_IQR)
        self.assertEqual(res["skipped_covariates"], [])
        self.assertEqual(res["collinearity_warning"], COLLINEARITY_WARNING_ZH)

        by_cov = {item["covariate"]: item for item in res["measured_covariate_benchmarks"]}
        self.assertEqual(set(by_cov.keys()), {"x_strong_bin", "x_strong_cont", "x_noise_cont"})

        # Strong binary confounder: 1 vs 0, both positive associations > 1.5
        b_bin = by_cov["x_strong_bin"]
        self.assertEqual(b_bin["contrast_type"], "binary_1_vs_0")
        self.assertIsNone(b_bin["p25"])
        self.assertIsNone(b_bin["p75"])
        self.assertIsNone(b_bin["iqr_span"])
        self.assertEqual(b_bin["raw_direction_cd"], "positive")
        self.assertEqual(b_bin["raw_direction_cy"], "positive")
        self.assertGreater(b_bin["rr_cd"], 1.55)
        self.assertGreater(b_bin["rr_cy"], 1.65)

        # Strong continuous confounder: negative exposure association folded >= 1.0, exact P75 vs P25 IQR span
        b_cont = by_cov["x_strong_cont"]
        self.assertEqual(b_cont["contrast_type"], "continuous_iqr_p75_vs_p25")
        exp_p25 = float(np.percentile(df["x_strong_cont"].to_numpy(dtype=np.float64), 25, method="linear"))
        exp_p75 = float(np.percentile(df["x_strong_cont"].to_numpy(dtype=np.float64), 75, method="linear"))
        self.assertAlmostEqual(b_cont["p25"], exp_p25, places=6)
        self.assertAlmostEqual(b_cont["p75"], exp_p75, places=6)
        self.assertAlmostEqual(b_cont["iqr_span"], exp_p75 - exp_p25, places=6)
        self.assertEqual(b_cont["raw_direction_cd"], "negative")
        self.assertLess(b_cont["raw_rr_cd"], 1.0)
        self.assertAlmostEqual(b_cont["rr_cd"], 1.0 / b_cont["raw_rr_cd"], places=10)
        self.assertGreater(b_cont["rr_cd"], 1.45)
        self.assertEqual(b_cont["raw_direction_cy"], "positive")
        self.assertGreater(b_cont["rr_cy"], 1.80)
        self.assertIn("P75 vs P25", b_cont["contrast_span_label_zh"])
        self.assertIn("IQR =", b_cont["contrast_span_label_zh"])

        # Weak noise covariate stays close to origin (1.0, 1.0) well below strong confounders
        b_noise = by_cov["x_noise_cont"]
        self.assertLess(b_noise["rr_cd"], 1.15)
        self.assertLess(b_noise["rr_cy"], 1.20)
        self.assertGreater(b_bin["bounding_factor"], b_noise["bounding_factor"])
        self.assertGreater(b_cont["bounding_factor"], b_noise["bounding_factor"])

        # CLI --cohort + --protocol and --benchmarks-json integration
        cohort_csv = self.base / "syn_confounded.csv"
        proto_json = self.base / "syn_proto.json"
        df.to_csv(cohort_csv, index=False)
        proto_json.write_text(json.dumps(proto, ensure_ascii=False), encoding="utf-8")

        cli_c_json = self.base / "cli_from_cohort.json"
        cli_c_svg = self.base / "cli_from_cohort.svg"
        r_cli_cohort = self.run_cli(
            "tipping-contour",
            "--rr",
            "0.68",
            "--ci-low",
            "0.55",
            "--ci-high",
            "0.84",
            "--horizon-days",
            "365",
            "--cohort",
            str(cohort_csv),
            "--protocol",
            str(proto_json),
            "--out-json",
            str(cli_c_json),
            "--out-svg",
            str(cli_c_svg),
        )
        self.assertEqual(r_cli_cohort.returncode, 0, r_cli_cohort.stderr)
        c_from_cohort = json.loads(cli_c_json.read_text(encoding="utf-8"))
        self.assertIs(c_from_cohort["measured_covariate_benchmarks_included"], True)
        self.assertEqual(len(c_from_cohort["measured_covariate_benchmarks"]), 3)
        self.assert_valid_hex_only_offline_svg(cli_c_svg.read_text(encoding="utf-8"))

        # CLI --benchmarks-json roundtrip
        bench_only_path = self.base / "precomputed_benchmarks.json"
        bench_only_path.write_text(
            json.dumps(
                {
                    "measured_covariate_benchmarks": c_from_cohort["measured_covariate_benchmarks"],
                    "skipped_covariates": [],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        cli_b_json = self.base / "cli_from_bench_json.json"
        r_cli_b = self.run_cli(
            "tipping-contour",
            "--rr",
            "0.68",
            "--ci-low",
            "0.55",
            "--ci-high",
            "0.84",
            "--horizon-days",
            "365",
            "--benchmarks-json",
            str(bench_only_path),
            "--out-json",
            str(cli_b_json),
        )
        self.assertEqual(r_cli_b.returncode, 0, r_cli_b.stderr)
        c_from_b = json.loads(cli_b_json.read_text(encoding="utf-8"))
        self.assertEqual(c_from_b["measured_covariate_benchmarks"], c_from_cohort["measured_covariate_benchmarks"])

        # Executive dossier Section 2.4 compatibility with NCO red-light alert & benchmark receipt
        est_stub = {
            "horizons_days": [365],
            "co_presented_comparison_table": [
                {
                    "horizon_day": 365,
                    "contrast_id": "strategy_active__vs__strategy_control",
                    "active_arm_id": "strategy_active",
                    "reference_arm_id": "strategy_control",
                    "cif_primary_active": 0.14,
                    "cif_primary_ref": 0.21,
                    "rd_primary": -0.07,
                    "rd_primary_ci_lower": -0.10,
                    "rd_primary_ci_upper": -0.04,
                    "rr_cif_primary": 0.68,
                    "rr_cif_primary_ci_lower": 0.55,
                    "rr_cif_primary_ci_upper": 0.84,
                    "evalue_rr_cif_point": c_from_cohort["evalue_point"],
                    "evalue_rr_cif_ci_limit": c_from_cohort["evalue_ci_limit"],
                }
            ],
            "tipping_point_sensitivity": build_tipping_sensitivity_summary(c_from_cohort),
        }
        nco_red_bench = {
            "status": "benchmarked_with_warnings",
            "ipd_used": False,
            "overall_validity_flag": "residual_confounding_suspected",
            "consistency_conclusion_allowed": False,
            "negative_control": {
                "executed": True,
                "bias_detected": True,
                "warning_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "summary_zh": "阴性对照终点检出显著非零关联，提示残余混杂。",
            },
        }
        dossier_nco = render_executive_dossier(
            proto,
            gate_status="passed",
            estimates=est_stub,
            benchmark_result=nco_red_bench,
        )
        self.assertTrue(dossier_nco["nco_alert"])
        self.assertIn("NEGATIVE_CONTROL_BIAS_DETECTED", dossier_nco["html"])
        self.assertIn("tipping-covariate-benchmark-table", dossier_nco["html"])
        self.assertIn("x_strong_bin", dossier_nco["html"])
        self.assertIn("x_strong_cont", dossier_nco["html"])
        self.assertIn("Cinelli &amp; Hazlett 批评", dossier_nco["html"])

    # ------------------------------------------------------------------
    # [Test 3] 95% CI 跨 1.0 边界例（保留 CI E-value = 1.0 退化提示，仍展示点估计线与已测标尺）
    # ------------------------------------------------------------------
    def test_s2_03_ci_crosses_null_boundary_with_covariate_benchmarks(self) -> None:
        """[S1-Slice 2 Test 3] When 95% CI crosses 1.0, omits misleading CI hyperbola while preserving point curve & benchmarks."""
        benchmarks = [
            {
                "covariate": "x_comorbidity_bin",
                "contrast_type": "binary_1_vs_0",
                "rr_cd": 1.65,
                "rr_cy": 1.90,
            },
            {
                "covariate": "x_age_std",
                "contrast_type": "continuous_iqr_p75_vs_p25",
                "p25": -0.68,
                "p75": 0.67,
                "iqr_span": 1.35,
                "rr_cd": 1.48,
                "rr_cy": 1.72,
            },
        ]
        contour = compute_tipping_point_contour(
            0.86,
            ci_low=0.71,
            ci_high=1.06,
            measure="RR_CIF",
            horizon_days=180,
            measured_covariate_benchmarks=benchmarks,
        )
        self.assertIs(contour["ci_crosses_null"], True)
        self.assertEqual(contour["evalue_ci_limit"], 1.0)
        self.assertEqual(contour["ci_curve_points"], [])
        self.assertGreater(len(contour["point_curve_points"]), 30)
        self.assertIs(contour["measured_covariate_benchmarks_included"], True)
        self.assertEqual(len(contour["measured_covariate_benchmarks"]), 2)

        svg = render_tipping_point_contour_svg(contour)
        self.assert_valid_hex_only_offline_svg(svg)
        self.assertIn('class="tipping-curve-point"', svg)
        self.assertNotIn('class="tipping-curve-ci"', svg)
        self.assertNotIn('class="tipping-anchor-ci"', svg)
        self.assertIn("CI E-value = 1.0", svg)
        self.assertIn("tipping-benchmark-binary", svg)
        self.assertIn("tipping-benchmark-continuous", svg)
        self.assertIn("Cinelli &amp; Hazlett", svg)

        card_html = render_tipping_point_contour_html_card(contour, svg_markup=svg)
        self.assertIn("CI E-value = 1.0", card_html)
        self.assertIn("tipping-covariate-benchmark-table", card_html)
        self.assertIn("x_comorbidity_bin", card_html)
        self.assertIn("x_age_std", card_html)

    # ------------------------------------------------------------------
    # [Test 4] 共线 / 零方差 / IQR==0 / 完全分离 / NaN 反例 + 全退化优雅回退
    # ------------------------------------------------------------------
    def test_s2_04_collinear_zero_variance_zero_iqr_separated_and_all_degenerate_fallback(self) -> None:
        """[S1-Slice 2 Test 4] Zero-variance, zero-IQR, collinear duplicate, separated, and NaN columns enter skipped_covariates safely."""
        import numpy as np

        df, proto, t_vec, e_vec, d_vec = self._build_seeded_syn_confounded_cohort(seed=99, n=1000)
        # Inject degenerate & pathological columns alongside valid baseline covariates
        df["x_const_zero"] = 0.0
        # 80% zeros -> P25 == P75 == 0 -> continuous IQR == 0 despite non-zero variance
        zero_iqr = np.zeros(len(df), dtype=np.float64)
        zero_iqr[:120] = np.linspace(1.5, 4.5, 120)
        df["x_zero_iqr"] = zero_iqr
        # Exact collinear duplicate & linear combination
        df["x_collinear_dup"] = df["x_strong_cont"] * 2.0 + 5.0
        df["x_collinear_comb"] = 0.7 * df["x_strong_cont"] - 1.3 * df["x_noise_cont"]
        # Complete/quasi separation with treatment (x_sep_bin == 1 implies T == 1 always)
        sep_bin = np.zeros(len(df), dtype=int)
        t_pos_idx = np.flatnonzero(t_vec > 0.5)[:80]
        sep_bin[t_pos_idx] = 1
        df["x_separated_bin"] = sep_bin
        # Non-finite column
        nan_col = df["x_noise_cont"].to_numpy(dtype=np.float64).copy()
        nan_col[5] = np.nan
        df["x_has_nan"] = nan_col

        specs = [
            *proto["covariates"],
            {"name": "x_const_zero", "type": "binary", "assessed_day_offset": 0},
            {"name": "x_zero_iqr", "type": "continuous", "assessed_day_offset": 0},
            {"name": "x_collinear_dup", "type": "continuous", "assessed_day_offset": 0},
            {"name": "x_collinear_comb", "type": "continuous", "assessed_day_offset": 0},
            {"name": "x_separated_bin", "type": "binary", "assessed_day_offset": 0},
            {"name": "x_has_nan", "type": "continuous", "assessed_day_offset": 0},
        ]
        res = estimate_measured_covariate_benchmarks(
            df,
            covariate_specs=specs,
            treatment_vec=t_vec,
            primary_event_vec=e_vec,
            duration_vec=d_vec,
            horizon_days=365.0,
        )
        self.assertIs(res["measured_covariate_benchmarks_included"], True)
        valid_names = [b["covariate"] for b in res["measured_covariate_benchmarks"]]
        self.assertEqual(valid_names, ["x_strong_bin", "x_strong_cont", "x_noise_cont"])

        skipped_map = {s["covariate"]: s["reason_code"] for s in res["skipped_covariates"]}
        self.assertEqual(skipped_map["x_const_zero"], "ZERO_VARIANCE_OR_ZERO_IQR")
        self.assertEqual(skipped_map["x_zero_iqr"], "ZERO_VARIANCE_OR_ZERO_IQR")
        self.assertEqual(skipped_map["x_collinear_dup"], "COLLINEAR_OR_SEPARATED")
        self.assertEqual(skipped_map["x_collinear_comb"], "COLLINEAR_OR_SEPARATED")
        self.assertEqual(skipped_map["x_separated_bin"], "COLLINEAR_OR_SEPARATED")
        self.assertEqual(skipped_map["x_has_nan"], "NON_FINITE_ESTIMATE")

        # When ALL covariates are degenerate -> graceful fallback to pure analytical hyperbola (measured_covariate_benchmarks_included=False)
        all_deg_res = estimate_measured_covariate_benchmarks(
            df,
            covariate_specs=[
                {"name": "x_const_zero", "type": "binary", "assessed_day_offset": 0},
                {"name": "x_separated_bin", "type": "binary", "assessed_day_offset": 0},
                {"name": "x_has_nan", "type": "continuous", "assessed_day_offset": 0},
            ],
            treatment_vec=t_vec,
            primary_event_vec=e_vec,
            duration_vec=d_vec,
            horizon_days=365.0,
        )
        self.assertIs(all_deg_res["measured_covariate_benchmarks_included"], False)
        self.assertEqual(all_deg_res["measured_covariate_benchmarks"], [])
        self.assertEqual(len(all_deg_res["skipped_covariates"]), 3)

        fallback_contour = compute_tipping_point_contour(
            0.72,
            ci_low=0.58,
            ci_high=0.89,
            measured_covariate_benchmarks=all_deg_res["measured_covariate_benchmarks"],
            skipped_covariates=all_deg_res["skipped_covariates"],
        )
        self.assertIs(fallback_contour["measured_covariate_benchmarks_included"], False)
        fallback_svg = render_tipping_point_contour_svg(fallback_contour)
        self.assert_valid_hex_only_offline_svg(fallback_svg)
        self.assertIn('class="tipping-curve-point"', fallback_svg)
        self.assertNotIn("tipping-benchmark-marker", fallback_svg)

    # ------------------------------------------------------------------
    # [Test 5] 上游 exit 3 门禁阻断与 EMULATRX_ENABLE_TIPPING_CONTOUR=0 开关反例
    # ------------------------------------------------------------------
    def test_s2_05_upstream_exit3_gate_blocked_and_rollback_switch_zero_benchmarks(self) -> None:
        """[S1-Slice 2 Test 5] Gate-blocked (exit 3) emits 0 contours & 0 benchmarks; flag=0 omits files & fails closed on CLI."""
        strict_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        strict_proto["estimand"]["diagnostic_gates"]["positivity_epsilon"] = 0.49
        proto_path = self.base / "s2_blocked_proto.json"
        proto_path.write_text(json.dumps(strict_proto), encoding="utf-8")

        blk_dir = self.base / "s2_blocked_bundle"
        r_blk = self.run_cli(
            "run-synthetic",
            "--protocol",
            str(proto_path),
            "--seed",
            "17",
            "--cases",
            "320",
            "--weight-method",
            "overlap",
            "--bootstrap-iterations",
            "15",
            "--out",
            str(blk_dir),
        )
        self.assertEqual(r_blk.returncode, 3, r_blk.stderr)
        self.assertFalse((blk_dir / TIPPING_CONTOUR_JSON_FILENAME).exists())
        self.assertFalse((blk_dir / TIPPING_CONTOUR_SVG_FILENAME).exists())
        blk_dossier = (blk_dir / EXECUTIVE_DOSSIER_FILENAME).read_text(encoding="utf-8")
        self.assertEqual(blk_dossier.count("tipping-contour-svg"), 0)
        self.assertNotIn("tipping-covariate-benchmark-table", blk_dossier)

        # Rollback flag EMULATRX_ENABLE_TIPPING_CONTOUR=0 on passed CLI run-synthetic -> 0 tipping files & 0 dossier Section 2.4
        ok_proto_path = self.base / "s2_ok_proto.json"
        ok_proto_path.write_text(json.dumps(PREVIEW_PROTOCOL), encoding="utf-8")
        off_dir = self.base / "s2_flag_off_bundle"
        r_off = self.run_cli(
            "run-synthetic",
            "--protocol",
            str(ok_proto_path),
            "--seed",
            "42",
            "--cases",
            "500",
            "--weight-method",
            "overlap",
            "--bootstrap-iterations",
            "15",
            "--out",
            str(off_dir),
            env_overrides={"EMULATRX_ENABLE_TIPPING_CONTOUR": "0"},
        )
        self.assertEqual(r_off.returncode, 0, r_off.stderr)
        self.assertFalse((off_dir / TIPPING_CONTOUR_JSON_FILENAME).exists())
        self.assertFalse((off_dir / TIPPING_CONTOUR_SVG_FILENAME).exists())
        off_man = json.loads((off_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn(TIPPING_CONTOUR_JSON_FILENAME, off_man["output_paths"])
        self.assertNotIn(TIPPING_CONTOUR_SVG_FILENAME, off_man["output_paths"])
        off_est = json.loads((off_dir / "estimates.json").read_text(encoding="utf-8"))
        self.assertNotIn("tipping_point_sensitivity", off_est)
        off_dossier = (off_dir / EXECUTIVE_DOSSIER_FILENAME).read_text(encoding="utf-8")
        self.assertEqual(off_dossier.count("tipping-contour-svg"), 0)
        self.assertNotIn("tipping-covariate-benchmark-table", off_dossier)

        # Direct estimator call also fails closed when EMULATRX_ENABLE_TIPPING_CONTOUR=0
        df, proto, t_vec, e_vec, d_vec = self._build_seeded_syn_confounded_cohort(seed=7, n=120)
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_TIPPING_CONTOUR": "0"}):
            with self.assertRaises(ContractError) as flag_err:
                estimate_measured_covariate_benchmarks(
                    df,
                    covariate_specs=proto["covariates"],
                    treatment_vec=t_vec,
                    primary_event_vec=e_vec,
                    duration_vec=d_vec,
                )
            self.assertEqual(flag_err.exception.code, "TIPPING_CONTOUR_FEATURE_DISABLED")

    # ------------------------------------------------------------------
    # [Test 6] 隐私防泄露（零 SYN-* 主体 ID、零逐行、禁随访列）与 SVG 十六进制/防 XSS 反例
    # ------------------------------------------------------------------
    def test_s2_06_privacy_no_syn_id_no_ipd_post_time_zero_rejection_and_svg_xss_safety(self) -> None:
        """[S1-Slice 2 Test 6] Zero SYN-* IDs or row arrays in JSON/SVG/dossier; reject post-time_zero & subject_id cols; escape XSS."""
        # 1. Full passed CLI run-synthetic + run-ccw-synthetic bundles contain zero SYN-* tokens in JSON, SVG, or dossier
        proto_path = self.base / "s2_priv_proto.json"
        proto_path.write_text(json.dumps(PREVIEW_PROTOCOL), encoding="utf-8")
        passed_dir = self.base / "s2_passed_bundle"
        r_ok = self.run_cli(
            "run-synthetic",
            "--protocol",
            str(proto_path),
            "--seed",
            "42",
            "--cases",
            "600",
            "--weight-method",
            "overlap",
            "--bootstrap-iterations",
            "15",
            "--out",
            str(passed_dir),
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        raw_json_txt = (passed_dir / TIPPING_CONTOUR_JSON_FILENAME).read_text(encoding="utf-8")
        raw_svg_txt = (passed_dir / TIPPING_CONTOUR_SVG_FILENAME).read_text(encoding="utf-8")
        raw_dossier_txt = (passed_dir / EXECUTIVE_DOSSIER_FILENAME).read_text(encoding="utf-8")

        for label, content in (("json", raw_json_txt), ("svg", raw_svg_txt), ("dossier", raw_dossier_txt)):
            self.assertNotIn("SYN-0", content, label)
            self.assertNotIn("SYN-HOSP", content, label)
        self.assert_valid_hex_only_offline_svg(raw_svg_txt)

        parsed_c = json.loads(raw_json_txt)
        self.assertIs(parsed_c["measured_covariate_benchmarks_included"], True)
        self.assertEqual(parsed_c["skipped_covariates"], [])
        included_names = {b["covariate"] for b in parsed_c["measured_covariate_benchmarks"]}
        self.assertEqual(included_names, {"x_age_std", "x_biomarker_std", "x_comorbidity_bin", "x_high_risk_bin"})

        # Also verify CCW synthetic bundle end-to-end (ccw_estimates.json + ccw_preview_report.html + dossier)
        ccw_proto_path = self.base / "s2_ccw_proto.json"
        ccw_proto_path.write_text(json.dumps(CCW_PROTOCOL), encoding="utf-8")
        ccw_dir = self.base / "s2_ccw_passed_bundle"
        r_ccw = self.run_cli(
            "run-ccw-synthetic",
            "--protocol",
            str(ccw_proto_path),
            "--seed",
            "42",
            "--cases",
            "600",
            "--bootstrap-iterations",
            "15",
            "--out",
            str(ccw_dir),
        )
        self.assertEqual(r_ccw.returncode, 0, r_ccw.stderr)
        ccw_json_txt = (ccw_dir / TIPPING_CONTOUR_JSON_FILENAME).read_text(encoding="utf-8")
        ccw_svg_txt = (ccw_dir / TIPPING_CONTOUR_SVG_FILENAME).read_text(encoding="utf-8")
        ccw_rep_txt = (ccw_dir / "ccw_preview_report.html").read_text(encoding="utf-8")
        ccw_dos_txt = (ccw_dir / EXECUTIVE_DOSSIER_FILENAME).read_text(encoding="utf-8")
        for label, content in (
            ("ccw_json", ccw_json_txt),
            ("ccw_svg", ccw_svg_txt),
            ("ccw_report", ccw_rep_txt),
            ("ccw_dossier", ccw_dos_txt),
        ):
            self.assertNotIn("SYN-0", content, label)
        self.assert_valid_hex_only_offline_svg(ccw_svg_txt)
        ccw_c = json.loads(ccw_json_txt)
        self.assertIs(ccw_c["measured_covariate_benchmarks_included"], True)
        self.assertEqual(
            {b["covariate"] for b in ccw_c["measured_covariate_benchmarks"]},
            {"x_age_std", "x_biomarker_std", "x_comorbidity_bin", "x_high_risk_bin"},
        )
        self.assertIn("tipping-covariate-benchmark-table", ccw_rep_txt)
        self.assertIn("tipping-covariate-benchmark-table", ccw_dos_txt)

        # Verify manifest SHA-256 exact match
        man_ok = json.loads((passed_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            man_ok["output_sha256"][TIPPING_CONTOUR_JSON_FILENAME],
            hashlib.sha256((passed_dir / TIPPING_CONTOUR_JSON_FILENAME).read_bytes()).hexdigest(),
        )
        self.assertEqual(
            man_ok["output_sha256"][TIPPING_CONTOUR_SVG_FILENAME],
            hashlib.sha256((passed_dir / TIPPING_CONTOUR_SVG_FILENAME).read_bytes()).hexdigest(),
        )

        # 2. Reject subject ID columns, post-time_zero follow-up columns, and SYN-* tokens in benchmark inputs
        df, _proto, t_vec, e_vec, d_vec = self._build_seeded_syn_confounded_cohort(seed=123, n=200)
        for bad_spec, expected_code in (
            ([{"name": "subject_id", "assessed_day_offset": 0}], "ROW_LEVEL_DATA_PROHIBITED"),
            ([{"name": "synthetic_case_id", "assessed_day_offset": 0}], "ROW_LEVEL_DATA_PROHIBITED"),
            ([{"name": "duration_day", "assessed_day_offset": 0}], "POST_TIME_ZERO_COVARIATE_PROHIBITED"),
            ([{"name": "event_code", "assessed_day_offset": 0}], "POST_TIME_ZERO_COVARIATE_PROHIBITED"),
            ([{"name": "x_strong_bin", "assessed_day_offset": 14}], "POST_TIME_ZERO_COVARIATE_PROHIBITED"),
        ):
            with self.subTest(bad_spec=bad_spec):
                with self.assertRaises(ContractError) as spec_err:
                    estimate_measured_covariate_benchmarks(
                        df,
                        covariate_specs=bad_spec,
                        treatment_vec=t_vec,
                        primary_event_vec=e_vec,
                        duration_vec=d_vec,
                        landmark_day=0.0,
                    )
                self.assertEqual(spec_err.exception.code, expected_code)

        for leaked_payload in (
            [{"covariate": "x_age", "label": "Patient SYN-000042", "contrast_type": "binary_1_vs_0", "rr_cd": 1.4, "rr_cy": 1.5}],
            {"measured_covariate_benchmarks": [], "rows": [{"x_age": 61.2}]},
            {"measured_covariate_benchmarks": [], "subject_ids": ["SYN-000001"]},
        ):
            with self.assertRaises(ContractError) as leak_err:
                load_benchmarks_from_json_payload(leaked_payload)
            self.assertEqual(leak_err.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

        # 3. Malicious XSS strings in benchmark covariate name/label/skipped detail & non-hex SVG palette rejection
        xss_contour = compute_tipping_point_contour(
            0.70,
            ci_low=0.58,
            ci_high=0.84,
            measured_covariate_benchmarks=[
                {
                    "covariate": 'x_xss_<script>alert(1)</script>',
                    "label": '<img src=x onerror=alert("pwn")>',
                    "contrast_type": "continuous_iqr_p75_vs_p25",
                    "p25": -1.0,
                    "p75": 1.0,
                    "iqr_span": 2.0,
                    "rr_cd": 1.85,
                    "rr_cy": 2.10,
                }
            ],
            skipped_covariates=[
                {
                    "covariate": "x_skip_<svg onload=evil()>",
                    "reason_code": "ZERO_VARIANCE_OR_ZERO_IQR",
                    "detail": 'constant "<script>bad()</script>"',
                }
            ],
        )
        xss_svg = render_tipping_point_contour_svg(xss_contour)
        self.assert_valid_hex_only_offline_svg(xss_svg)
        self.assertNotIn("<script>", xss_svg)
        self.assertNotIn("<svg onload=", xss_svg)
        self.assertIn("&lt;script&gt;", xss_svg)

        xss_html = render_tipping_point_contour_html_card(xss_contour, svg_markup=xss_svg)
        self.assertNotIn("<script>", xss_html)
        self.assertNotIn("<img src=x", xss_html)
        self.assertIn("&lt;img src=x onerror=alert(&quot;pwn&quot;)&gt;", xss_html)

        for bad_color_key in ("benchmark_binary", "benchmark_continuous", "benchmark_fill"):
            with self.assertRaises(ContractError) as col_err:
                render_tipping_point_contour_svg(xss_contour, palette={bad_color_key: "rgb(255,0,0)"})
            self.assertEqual(col_err.exception.code, "INVALID_SVG_COLOR")


if __name__ == "__main__":
    unittest.main()
