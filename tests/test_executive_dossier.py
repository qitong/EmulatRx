"""Comprehensive positive and counterexample tests for Issue #29 / EmulatRx-M1a:
One-page offline Chinese Clinician Executive Dossier (``clinician_executive_dossier.html``).
"""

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
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_tte._common import ContractError
from emulatrx_tte.benchmarking import generate_hidden_confounding_benchmark_cohort, run_synthetic_benchmark_demo
from emulatrx_tte.executive_dossier import (
    EXECUTIVE_DOSSIER_FILENAME,
    assert_no_dossier_row_level_data,
    render_executive_dossier,
    render_executive_dossier_from_run_dir,
)
from emulatrx_preview.isolation_guard import inspect_synthetic_run_dir, verify_volume_blank_or_synthetic


ROOT = Path(__file__).resolve().parents[1]
PREVIEW_PROTOCOL = json.loads((ROOT / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8"))
CCW_PROTOCOL = json.loads((ROOT / "examples" / "tte_grace_period_ccw_v1.json").read_text(encoding="utf-8"))


class ClinicianExecutiveDossierTests(unittest.TestCase):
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

    def download_all_chunks(self, run_id: str, artifact_name: str, *, user: str = "zhangsan") -> tuple[bytes, str]:
        offset = 0
        parts: list[bytes] = []
        reported_sha = ""
        while True:
            chunk = self.mcp_call(
                "export_tte_artifact",
                {
                    "run_id": run_id,
                    "artifact_name": artifact_name,
                    "mode": "base64_chunk",
                    "offset": offset,
                    "limit": 16384,
                },
                user=user,
            )
            self.assertEqual(chunk["offset"], offset)
            reported_sha = chunk["sha256"]
            parts.append(base64.b64decode(chunk["data"]))
            offset = chunk["next_offset"]
            if chunk["eof"]:
                break
        rebuilt = b"".join(parts)
        self.assertEqual(hashlib.sha256(rebuilt).hexdigest(), reported_sha)
        return rebuilt, reported_sha

    def assert_strictly_offline_self_contained_a4_html(self, html_text: str) -> None:
        lower = html_text.lower()
        self.assertIn("<!doctype html>", lower)
        self.assertIn("@media print", lower)
        self.assertIn("@page", lower)
        self.assertIn("size: a4", lower)
        self.assertIn("break-inside: avoid", lower)
        self.assertIn("page-break-inside: avoid", lower)
        self.assertNotRegex(lower, r"<script\b")
        self.assertNotRegex(lower, r"<link\b")
        self.assertNotRegex(lower, r"<img\b[^>]+src=")
        self.assertNotIn("@import", lower)
        self.assertNotIn("http://", lower)
        self.assertNotRegex(lower, r'(?:stroke|fill|style)\s*=\s*"[^"]*url\s*\(')
        for href in re.findall(r'href="([^"]+)"', html_text):
            if href.startswith("#"):
                continue
            self.assertRegex(
                href,
                r"^https://clinicaltrials\.gov/study/NCT[0-9]{8}\Z",
                f"Unexpected external link in offline dossier: {href}",
            )

    def test_01_positive_unbenchmarked_vs_benchmarked_dossier_field_fidelity_and_a4_layout(self) -> None:
        """Positive 1: Carolina synthetic sample before vs after benchmarking — offline A4 HTML, 4 chapters, SVGs, and 1:1 JSON numeric fidelity."""
        ingested = self.mcp_call("ingest_cohort_session", {"sample_id": "t2dm_cv_carolina"}, user="zhangsan")
        sid = ingested["session_id"]

        audited = self.mcp_call(
            "audit_target_rct_alignment",
            {"nct_id": "NCT01243424", "session_id": sid},
            user="zhangsan",
        )
        self.assertEqual(audited["overall_alignment_status"], "protocol_aligned")

        started = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "user_cohort",
                "session_id": sid,
                "target_rct": audited["target_rct"],
                "bootstrap_iterations": 20,
                "seed": 42,
                "wait_seconds": 30,
            },
            user="zhangsan",
        )
        self.assertEqual(started["state"], "completed")
        self.assertEqual(started["gate_status"], "passed")
        run_id = started["run_id"]

        # Pre-benchmark dossier check (via both canonical name and clinical_summary_report.html alias)
        pre_exp = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "clinician_executive_dossier.html", "mode": "text"},
            user="zhangsan",
        )
        alias_exp = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "clinical_summary_report.html", "mode": "text"},
            user="zhangsan",
        )
        self.assertEqual(pre_exp["sha256"], alias_exp["sha256"])
        pre_html = pre_exp["text"]
        self.assert_strictly_offline_self_contained_a4_html(pre_html)

        # Verify 4 chapters + Love Plot SVG + 3-tier ladder + CIF SVG + unbenchmarked neutral card
        for expected_token in (
            "第一章",
            "1. 合格纳排标准",
            "7. 因果估计量与效应指标",
            "love-plot-svg",
            "第二章",
            "第一阶：原始直接粗分析",
            "第二阶",
            "第三阶：完整目标试验模拟",
            "cif-curve-svg",
            "第三章",
            "未执行公开结果对标与阴性对照检验",
            "第四章",
            run_id,
        ):
            self.assertIn(expected_token, pre_html)

        # Verify field-by-field numeric fidelity against estimates.json
        est_exp = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "estimates.json", "mode": "json"},
            user="zhangsan",
        )
        estimates = est_exp["json"]
        co_row = estimates["co_presented_comparison_table"][0]
        ladder = estimates["clinical_comparison_ladder"]
        t1 = ladder["tier_1_unadjusted_crude"]
        t3 = ladder["tier_3_target_trial_emulation"]

        self.assertIn(f"{co_row['rd_primary']:+.4f}", pre_html)
        self.assertIn(f"[{co_row['rd_primary_ci_lower']:+.4f}, {co_row['rd_primary_ci_upper']:+.4f}]", pre_html)
        self.assertIn(f"{co_row['rr_cif_primary']:.4f}", pre_html)
        self.assertIn(f"{co_row['shr_primary']:.4f}", pre_html)
        self.assertIn(f"{co_row['cshr_primary']:.4f}", pre_html)
        self.assertIn(f"{t1['unadjusted_cif_treated']:.4f}", pre_html)
        self.assertIn(f"{t3['tte_cif_treated']:.4f}", pre_html)
        self.assertIn(ladder[" design_family"] if " design_family" in ladder else estimates["what_tte_controlled_beyond_psm"]["headline_progression_zh"], pre_html)

        # Now execute public RCT benchmark on the same run_id
        bench_res = self.mcp_call(
            "benchmark_rct_and_negative_control",
            {"run_id": run_id, "nct_id": "NCT01243424"},
            user="zhangsan",
        )
        self.assertEqual(bench_res["status"], "benchmarked")
        self.assertIs(bench_res["ipd_used"], False)

        post_exp = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "clinician_executive_dossier.html", "mode": "text"},
            user="zhangsan",
        )
        post_html = post_exp["text"]
        self.assertNotEqual(pre_exp["sha256"], post_exp["sha256"])
        self.assert_strictly_offline_self_contained_a4_html(post_html)
        self.assertNotIn("未执行公开结果对标与阴性对照检验", post_html)

        # Verify benchmark receipt & RCT-DUPLICATE numbers match benchmark JSON 1:1
        receipt = bench_res["source_receipt"]
        comp = bench_res["effect_comparison"]
        self.assertIn(receipt["payload_sha256"], post_html)
        self.assertIn("ipd_used = false", post_html)
        self.assertIn("numerical_proximity_proves_causality = false", post_html)
        self.assertIn("数值接近目标 RCT 绝不证明无未测混杂、因果效应或临床疗效", post_html)
        self.assertIn(f"{comp['rwd']['point_estimate']:.4f}", post_html)
        self.assertIn(f"{comp['rct']['point_estimate']:.4f}", post_html)
        self.assertIn(f"{comp['standardized_difference_z']:+.4f}", post_html)
        self.assertIn(f"{comp['p_difference']:.4f}", post_html)

        # Web artifact & executive-dossier endpoints serve identical SHA-256
        web_art = self.client.get(
            f"/runs/{run_id}/artifacts/clinician_executive_dossier.html",
            headers={"Authorization": f"Bearer {self.user_tokens['zhangsan']}"},
        )
        self.assertEqual(web_art.status_code, 200)
        self.assertEqual(hashlib.sha256(web_art.content).hexdigest(), post_exp["sha256"])

        web_direct = self.client.get(
            f"/api/v1/tte/runs/{run_id}/executive-dossier?download=1",
            headers={"Authorization": f"Bearer {self.user_tokens['zhangsan']}"},
        )
        self.assertEqual(web_direct.status_code, 200)
        self.assertIn("attachment;", web_direct.headers.get("content-disposition", ""))
        self.assertEqual(hashlib.sha256(web_direct.content).hexdigest(), post_exp["sha256"])

    def test_02_positive_benchmark_refresh_scope_a_manifest_sidecar_and_idempotent_ack(self) -> None:
        """Positive 2: Post-benchmark dossier refresh updates Scope-A manifest, invalidates prior ACK, and passes re-pull + ACK verification."""
        ingested = self.mcp_call("ingest_cohort_session", {"sample_id": "t2dm_cv_carolina"}, user="zhangsan")
        audited = self.mcp_call(
            "audit_target_rct_alignment",
            {"nct_id": "NCT01243424", "session_id": ingested["session_id"]},
            user="zhangsan",
        )
        started = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "user_cohort",
                "session_id": ingested["session_id"],
                "target_rct": audited["target_rct"],
                "bootstrap_iterations": 20,
                "seed": 7,
                "wait_seconds": 30,
            },
            user="zhangsan",
        )
        run_id = started["run_id"]

        # Initial Scope-A manifest & ACK
        man_before = self.mcp_call("get_tte_artifact_manifest", {"run_id": run_id}, user="zhangsan")
        by_name_before = {item["name"]: item for item in man_before["artifacts"]}
        self.assertIn(EXECUTIVE_DOSSIER_FILENAME, by_name_before)

        verified_before = [
            {k: item[k] for k in ("name", "size_bytes", "sha256")} for item in man_before["artifacts"]
        ]
        ack1 = self.mcp_call(
            "acknowledge_tte_handback",
            {
                "run_id": run_id,
                "manifest_sha256": man_before["manifest_sha256"],
                "client_saved_confirmed": True,
                "verified_artifacts": verified_before,
            },
            user="zhangsan",
        )
        self.assertEqual(ack1["handback_state"], "acked")

        # Execute REST benchmark -> atomically writes benchmark_result.json and refreshes clinician_executive_dossier.html + manifests
        rest_bench = self.client.post(
            "/api/v1/tte/benchmark",
            headers=self.bearer_headers("zhangsan"),
            json={"run_id": run_id, "nct_id": "NCT01243424"},
        )
        self.assertEqual(rest_bench.status_code, 200, rest_bench.text)

        st_after = self.mcp_call("get_tte_run_status", {"run_id": run_id}, user="zhangsan")
        self.assertEqual(st_after["handback_state"], "pending_ack")
        self.assertEqual(st_after["previous_acked_manifest_sha256"], man_before["manifest_sha256"])

        man_after = self.mcp_call("get_tte_artifact_manifest", {"run_id": run_id}, user="zhangsan")
        self.assertNotEqual(man_before["manifest_sha256"], man_after["manifest_sha256"])
        by_name_after = {item["name"]: item for item in man_after["artifacts"]}
        self.assertIn("benchmark_result.json", by_name_after)
        self.assertIn(EXECUTIVE_DOSSIER_FILENAME, by_name_after)
        self.assertNotEqual(
            by_name_before[EXECUTIVE_DOSSIER_FILENAME]["sha256"],
            by_name_after[EXECUTIVE_DOSSIER_FILENAME]["sha256"],
        )

        # Pull refreshed clinician_executive_dossier.html & run_manifest.json via base64_chunk and cross-verify SHA-256
        dossier_bytes, dossier_sha = self.download_all_chunks(run_id, EXECUTIVE_DOSSIER_FILENAME, user="zhangsan")
        self.assertEqual(len(dossier_bytes), by_name_after[EXECUTIVE_DOSSIER_FILENAME]["size_bytes"])
        self.assertEqual(dossier_sha, by_name_after[EXECUTIVE_DOSSIER_FILENAME]["sha256"])

        run_man_obj = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "run_manifest.json", "mode": "json"},
            user="zhangsan",
        )["json"]
        self.assertEqual(run_man_obj["output_sha256"][EXECUTIVE_DOSSIER_FILENAME], dossier_sha)

        prev_man_obj = self.mcp_call(
            "export_tte_artifact",
            {"run_id": run_id, "artifact_name": "preview_manifest.json", "mode": "json"},
            user="zhangsan",
        )["json"]
        self.assertEqual(prev_man_obj["output_sha256"][EXECUTIVE_DOSSIER_FILENAME], dossier_sha)

        # Submit fresh Scope-A ACK and verify idempotent replay
        verified_after = [
            {k: item[k] for k in ("name", "size_bytes", "sha256")} for item in man_after["artifacts"]
        ]
        ack2 = self.mcp_call(
            "acknowledge_tte_handback",
            {
                "run_id": run_id,
                "manifest_sha256": man_after["manifest_sha256"],
                "client_saved_confirmed": True,
                "verified_artifacts": verified_after,
            },
            user="zhangsan",
        )
        self.assertEqual(ack2["handback_state"], "acked")
        self.assertFalse(ack2["idempotent_replay"])

        ack2_replay = self.mcp_call(
            "acknowledge_tte_handback",
            {
                "run_id": run_id,
                "manifest_sha256": man_after["manifest_sha256"],
                "client_saved_confirmed": True,
                "verified_artifacts": verified_after,
            },
            user="zhangsan",
        )
        self.assertEqual(ack2_replay["handback_state"], "acked")
        self.assertTrue(ack2_replay["idempotent_replay"])
        self.assertEqual(ack2_replay["ack_receipt_sha256"], ack2["ack_receipt_sha256"])

    def test_03_positive_cli_export_clinical_summary_atomic_and_output_exists_exit_2(self) -> None:
        """Positive 3: CLI export-clinical-summary (and alias export-executive-dossier) atomic write, determinism, and OUTPUT_EXISTS exit 2."""
        syn_dir = self.base / "cli_syn_bundle"
        r_run = subprocess.run(
            [
                sys.executable,
                "-m",
                "emulatrx_tte",
                "run-synthetic",
                "--protocol",
                str(ROOT / "examples" / "tte_preview_v1.json"),
                "--seed",
                "42",
                "--cases",
                "600",
                "--weight-method",
                "overlap",
                "--bootstrap-iterations",
                "20",
                "--out",
                str(syn_dir),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_run.returncode, 0, r_run.stderr)
        self.assertTrue((syn_dir / EXECUTIVE_DOSSIER_FILENAME).is_file())

        # Export to standalone .html file
        out_html_a = self.base / "exported_a.html"
        r_exp_a = subprocess.run(
            [
                sys.executable,
                "-m",
                "emulatrx_tte",
                "export-clinical-summary",
                "--run-dir",
                str(syn_dir),
                "--out",
                str(out_html_a),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_exp_a.returncode, 0, r_exp_a.stderr)
        self.assertTrue(out_html_a.is_file())
        bytes_a = out_html_a.read_bytes()
        payload_a = json.loads(r_exp_a.stdout)
        self.assertEqual(payload_a["html_sha256"], hashlib.sha256(bytes_a).hexdigest())

        # Export via alias export-executive-dossier into a new bundle directory with --benchmark-json
        bench_demo = run_synthetic_benchmark_demo("clean_null", n=400, seed=20261125, retrieved_at_utc="2026-12-09T00:00:00Z")
        bench_json = self.base / "bench_clean.json"
        bench_json.write_text(json.dumps(bench_demo, ensure_ascii=False), encoding="utf-8")

        out_dir_b = self.base / "exported_dir_b"
        r_exp_b = subprocess.run(
            [
                sys.executable,
                "-m",
                "emulatrx_tte",
                "export-executive-dossier",
                "--run-dir",
                str(syn_dir),
                "--benchmark-json",
                str(bench_json),
                "--out",
                str(out_dir_b),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_exp_b.returncode, 0, r_exp_b.stderr)
        self.assertTrue((out_dir_b / EXECUTIVE_DOSSIER_FILENAME).is_file())
        self.assertTrue((out_dir_b / "run_manifest.json").is_file())
        self.assertIn("RCT-DUPLICATE", (out_dir_b / EXECUTIVE_DOSSIER_FILENAME).read_text(encoding="utf-8"))

        # Non-overwrite contract: existing file AND existing directory both fail closed with exit 2 OUTPUT_EXISTS
        original_content = b"DO_NOT_OVERWRITE"
        out_html_a.write_bytes(original_content)
        r_dup_file = subprocess.run(
            [
                sys.executable,
                "-m",
                "emulatrx_tte",
                "export-clinical-summary",
                "--run-dir",
                str(syn_dir),
                "--out",
                str(out_html_a),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_dup_file.returncode, 2)
        self.assertIn("OUTPUT_EXISTS", r_dup_file.stderr)
        self.assertEqual(out_html_a.read_bytes(), original_content)

        r_dup_dir = subprocess.run(
            [
                sys.executable,
                "-m",
                "emulatrx_tte",
                "export-clinical-summary",
                "--run-dir",
                str(syn_dir),
                "--out",
                str(out_dir_b),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_dup_dir.returncode, 2)
        self.assertIn("OUTPUT_EXISTS", r_dup_dir.stderr)

    def test_04_positive_ccw_and_synthetic_hardlock_volume_verification_after_benchmark_refresh(self) -> None:
        """Positive 4: Grace-period CCW dossier + EMULATRX_SYNTHETIC_INSTANCE_ONLY=1 volume & sidecar integrity after benchmark refresh."""
        ccw_res = self.mcp_call(
            "run_grace_period_ccw",
            {"synthetic_scenario": "protective_effect", "cases": 600, "bootstrap_replicates": 15, "seed": 42},
            user="zhangsan",
        )
        self.assertEqual(ccw_res["gate_status"], "passed")
        ccw_html = self.mcp_call(
            "export_tte_artifact",
            {"run_id": ccw_res["run_id"], "artifact_name": EXECUTIVE_DOSSIER_FILENAME, "mode": "text"},
            user="zhangsan",
        )["text"]
        self.assert_strictly_offline_self_contained_a4_html(ccw_html)
        self.assertIn("tte-ccw-v1", ccw_html)
        self.assertIn("双侧克隆与人工删失瀑布漏斗", ccw_html)
        self.assertIn("love-plot-svg", ccw_html)
        self.assertIn("cif-curve-svg", ccw_html)

        # Verify pure-synthetic hardlock volume inspection passes before & after benchmark refresh + ACK
        synth_vol = self.base / "synth_hardlock_vol"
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
                        "bootstrap_iterations": 20,
                        "wait_seconds": 30,
                    },
                )
                s_rid = s_run["run_id"]
                ok_pre, err_pre, _ = inspect_synthetic_run_dir(synth_vol / s_rid)
                self.assertTrue(ok_pre, err_pre)

                s_mcp("benchmark_rct_and_negative_control", {"run_id": s_rid, "nct_id": "NCT01243424"})
                s_man = s_mcp("get_tte_artifact_manifest", {"run_id": s_rid})
                s_mcp(
                    "acknowledge_tte_handback",
                    {"run_id": s_rid, "manifest_sha256": s_man["manifest_sha256"], "client_saved_confirmed": True},
                )

                ok_post, err_post, _ = inspect_synthetic_run_dir(synth_vol / s_rid)
                self.assertTrue(ok_post, err_post)
                verify_volume_blank_or_synthetic(synth_vol)

        # Restore multi-tenant app module for subsequent tests
        importlib.reload(self.service)

    def test_05_counterexample_upstream_gate_blocked_exit_3_omits_all_tier3_estimates(self) -> None:
        """Counterexample 1: On exit 3 upstream gate block, top red banner is pinned and 100% of Tier-3 point estimates are omitted."""
        blocked_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        blocked_proto["estimand"]["diagnostic_gates"]["positivity_epsilon"] = 0.49

        blk_run = self.mcp_call(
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
        self.assertEqual(blk_run["state"], "blocked")
        self.assertEqual(blk_run["gate_status"], "blocked")

        blk_html = self.mcp_call(
            "export_tte_artifact",
            {"run_id": blk_run["run_id"], "artifact_name": EXECUTIVE_DOSSIER_FILENAME, "mode": "text"},
            user="zhangsan",
        )["text"]
        self.assert_strictly_offline_self_contained_a4_html(blk_html)
        self.assertIn("统计可行性/均衡门禁未通过 — 第三阶加权生存点估计已依法阻断", blk_html)
        self.assertIn('data-banner="upstream-gate-blocked"', blk_html)
        self.assertNotIn("cif-curve-svg", blk_html)
        self.assertNotIn('class="tier3-highlight"', blk_html)
        self.assertNotIn("对标一致", blk_html)

        # Even if caller passes a fake estimates dict directly to render_executive_dossier when gate_status="blocked",
        # fail-closed logic MUST strip every Tier-3 point estimate number!
        forged_estimates = {
            "co_presented_comparison_table": [
                {
                    "horizon_day": 180,
                    "active_arm_id": "strategy_active",
                    "reference_arm_id": "strategy_control",
                    "cif_primary_active": 0.1357,
                    "cif_primary_ref": 0.2468,
                    "rd_primary": -0.1111,
                    "rd_primary_ci_lower": -0.1555,
                    "rd_primary_ci_upper": -0.0666,
                    "rr_cif_primary": 0.5498,
                    "shr_primary": 0.5123,
                    "cshr_primary": 0.5234,
                }
            ],
            "clinical_comparison_ladder": {
                "tier_3_target_trial_emulation": {
                    "tte_rd": -0.1111,
                    "tte_rr_cif": 0.5498,
                    "shr": 0.5123,
                    "cshr_1": 0.5234,
                }
            },
        }
        direct_blk = render_executive_dossier(
            blocked_proto,
            gate_status="blocked",
            diagnostics={"gate_status": "blocked", "gate_failures": [{"code": "SMD_EXCEEDS_MAX", "detail": "max smd 0.31 > 0.10"}]},
            estimates=forged_estimates,
            benchmark_result={"ipd_used": False, "status": "benchmarked", "consistency_conclusion_allowed": True},
        )["html"]
        self.assertIn("统计可行性/均衡门禁未通过 — 第三阶加权生存点估计已依法阻断", direct_blk)
        for forbidden_num in ("-0.1111", "0.5498", "0.5123", "0.5234", "0.1357", "0.2468"):
            self.assertNotIn(forbidden_num, direct_blk)
        self.assertNotIn("对标一致", direct_blk)

    def test_06_counterexample_negative_control_bias_alert_pins_red_banner_and_hides_consistency_badge(self) -> None:
        """Counterexample 2: When NCO detects residual confounding, top red NCO banner is pinned and positive consistency badge is hidden."""
        hidden_bench = run_synthetic_benchmark_demo(
            "hidden_bias",
            nct_id="NCT01243424",
            n=1800,
            seed=20261125,
            retrieved_at_utc="2026-12-09T00:00:00Z",
        )
        self.assertTrue(hidden_bench["negative_control"]["residual_confounding_alert"])
        self.assertEqual(hidden_bench["negative_control"]["alert_code"], "NEGATIVE_CONTROL_BIAS_DETECTED")

        rendered = render_executive_dossier(
            PREVIEW_PROTOCOL,
            gate_status="passed",
            diagnostics={"gate_status": "passed", "retained_n": 1800},
            estimates={"co_presented_comparison_table": []},
            benchmark_result=hidden_bench,
        )
        self.assertTrue(rendered["nco_alert"])
        html_nco = rendered["html"]
        self.assertIn("阴性对照检出显著残余未测混杂警示", html_nco)
        self.assertIn('data-banner="negative-control-bias-alert"', html_nco)
        self.assertIn('class="badge badge-revoked"', html_nco)
        self.assertNotIn('class="badge badge-proximity"', html_nco)
        self.assertNotIn("对标一致", html_nco)

        # Also verify `negative_control.bias_detected == True` trigger variant
        alt_bench = {
            "ipd_used": False,
            "status": "benchmarked",
            "consistency_conclusion_allowed": True,
            "negative_control": {"bias_detected": True, "status": "evaluated"},
        }
        rendered_alt = render_executive_dossier(
            PREVIEW_PROTOCOL,
            gate_status="passed",
            diagnostics={"gate_status": "passed"},
            estimates={"co_presented_comparison_table": []},
            benchmark_result=alt_bench,
        )
        self.assertTrue(rendered_alt["nco_alert"])
        self.assertIn("阴性对照检出显著残余未测混杂警示", rendered_alt["html"])
        self.assertNotIn("对标一致", rendered_alt["html"])

    def test_07_counterexample_multitenant_isolation_lisi_gets_404_run_not_found(self) -> None:
        """Counterexample 3: Tenant lisi accessing zhangsan's clinician_executive_dossier.html gets strict 404 / RUN_NOT_FOUND."""
        started = self.mcp_call(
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
        run_id = started["run_id"]

        # Web routes as lisi -> 404
        for web_path in (
            f"/runs/{run_id}/artifacts/clinician_executive_dossier.html",
            f"/runs/{run_id}/artifacts/clinical_summary_report.html",
            f"/api/v1/tte/runs/{run_id}/executive-dossier",
            f"/runs/{run_id}/executive-dossier",
        ):
            resp = self.client.get(web_path, headers=self.bearer_headers("lisi"))
            self.assertEqual(resp.status_code, 404, f"{web_path}: {resp.text}")

        # Header spoofing lisi token + X-EmulatRx-User: zhangsan -> 403 USER_NAMESPACE_MISMATCH
        spoof_resp = self.client.get(
            f"/api/v1/tte/runs/{run_id}/executive-dossier",
            headers={**self.bearer_headers("lisi"), "X-EmulatRx-User": "zhangsan"},
        )
        self.assertEqual(spoof_resp.status_code, 403)
        self.assertEqual(spoof_resp.json()["code"], "USER_NAMESPACE_MISMATCH")

        # MCP export_tte_artifact & read_tte_artifact as lisi -> RUN_NOT_FOUND
        for art_name in ("clinician_executive_dossier.html", "clinical_summary_report.html"):
            err_txt = self.mcp_call(
                "export_tte_artifact",
                {"run_id": run_id, "artifact_name": art_name, "mode": "text"},
                user="lisi",
                expect_error=True,
            )
            self.assertIn("RUN_NOT_FOUND", err_txt)

        raw_err = self.mcp_call(
            "read_tte_artifact",
            {"run_id": run_id, "name": "clinician_executive_dossier.html"},
            user="lisi",
            expect_error=True,
        )
        self.assertIn("RUN_NOT_FOUND", raw_err)

    def test_08_counterexample_xss_svg_escaping_ipd_prohibition_and_rollback_switch(self) -> None:
        """Counterexample 4: HTML & SVG XSS escaping, unconfirmed warning isolation, ROW_LEVEL_DATA_PROHIBITED, and EMULATRX_ENABLE_EXECUTIVE_DOSSIER=0."""
        xss_proto = copy.deepcopy(PREVIEW_PROTOCOL)
        xss_proto["study_title"] = 'XSS Title <script>alert("title")</script> "quote"'
        xss_proto["covariates"][0]["description"] = '<svg onload=alert("cov")>'
        xss_rct = {
            "nct_id": "NCT01243424",
            "brief_title": '<img src=x onerror=alert("rct")>',
            "record_url": "javascript:alert(1)",
            "arm_alignment_status": "arm_mismatch_reference",
            "arm_alignment_warning": "UNCONFIRMED_CALLER_SECRET_WARNING_<script>alert(9)</script>",
        }
        xss_bench = {
            "ipd_used": False,
            "status": "benchmarked",
            "consistency_conclusion_allowed": False,
            "source_receipt": {
                "nct_id": "NCT01243424",
                "source_url": "javascript:evil()",
                "source_citation": '<script>alert("cite")</script>',
                "official_title": '<svg onload=alert("off")>',
                "ipd_used": False,
            },
            "baseline_comparability": {
                "rows": [
                    {
                        "covariate": 'age"><svg onload=alert("base")>',
                        "smd_approx": 0.12,
                        "transportability_shift_flag": False,
                    }
                ]
            },
            "negative_control": {
                "status": "evaluated",
                "residual_confounding_alert": True,
                "alert_code": "NEGATIVE_CONTROL_BIAS_DETECTED",
                "message_zh": 'NCO <script>alert("nco")</script>',
            },
        }
        xss_rendered = render_executive_dossier(
            xss_proto,
            target_rct=xss_rct,
            gate_status="passed",
            diagnostics={"gate_status": "passed"},
            balance_rows=[
                {
                    "covariate": 'x_age"><svg onload=alert("love")>',
                    "abs_smd_unweighted": 0.35,
                    "abs_smd_weighted": 0.03,
                }
            ],
            estimates={"co_presented_comparison_table": []},
            curve_series=[
                {
                    "arm_id": "a0",
                    "label": 'Arm0 <svg onload=alert("cif")>',
                    "color": "#0f766e",
                    "points": [{"t": 0.0, "cif1": 0.0}, {"t": 180.0, "cif1": 0.12}],
                }
            ],
            benchmark_result=xss_bench,
            confirm_arm_mismatch=False,
        )["html"]

        self.assert_strictly_offline_self_contained_a4_html(xss_rendered)
        self.assertNotIn("<script>", xss_rendered)
        self.assertNotIn("<svg onload=", xss_rendered)
        self.assertNotIn("<img src=", xss_rendered)
        self.assertNotRegex(xss_rendered, r"<[a-zA-Z][^>]*\bon(?:load|error|mouseover)=")
        self.assertNotIn("javascript:", xss_rendered.lower())
        # Unconfirmed caller warning free text MUST be isolated & omitted when confirm_arm_mismatch=False
        self.assertNotIn("UNCONFIRMED_CALLER_SECRET_WARNING_", xss_rendered)
        self.assertIn("&lt;script&gt;alert(&quot;title&quot;)&lt;/script&gt;", xss_rendered)
        self.assertIn("&lt;svg onload=alert(&quot;love&quot;)&gt;", xss_rendered)
        self.assertIn("&lt;svg onload=alert(&quot;cif&quot;)&gt;", xss_rendered)

        # Row-level patient record rejection
        for bad_payload in (
            {**PREVIEW_PROTOCOL, "patients": [{"id": "P1"}]},
            {"ipd_used": False, "rows": [{"subject_id": "S1"}]},
            {"ipd_used": False, "ipd": [{"age": 65}]},
            {"ipd_used": False, "sample_cases": [{"x": 1}]},
            {"ipd_used": False, "baseline_comparability": {"rows": [{"covariate": "age", "subject_id": "P001"}]}},
        ):
            with self.assertRaises(ContractError) as ctx_err:
                assert_no_dossier_row_level_data(bad_payload)
            self.assertEqual(ctx_err.exception.code, "ROW_LEVEL_DATA_PROHIBITED")

        # Large >200,000 char mode="text" truncation contract on export_tte_artifact
        started_ok = self.mcp_call(
            "run_static_or_landmark_tte",
            {
                "project_mode": "synthetic_only",
                "protocol": PREVIEW_PROTOCOL,
                "cases": 300,
                "seed": 42,
                "bootstrap_iterations": 20,
                "wait_seconds": 30,
            },
            user="zhangsan",
        )
        ok_rid = started_ok["run_id"]
        run_path = self.runner._runs_parent("zhangsan") / ok_rid
        orig_dossier = (run_path / EXECUTIVE_DOSSIER_FILENAME).read_bytes()
        padded_dossier = orig_dossier + ("<!-- " + ("补" * 205000) + " -->").encode("utf-8")
        (run_path / EXECUTIVE_DOSSIER_FILENAME).write_bytes(padded_dossier)
        trunc_exp = self.mcp_call(
            "export_tte_artifact",
            {"run_id": ok_rid, "artifact_name": EXECUTIVE_DOSSIER_FILENAME, "mode": "text"},
            user="zhangsan",
        )
        self.assertTrue(trunc_exp["truncated"])
        self.assertGreater(trunc_exp["total_chars"], 200000)
        self.assertEqual(trunc_exp["returned_chars"], 200000)
        (run_path / EXECUTIVE_DOSSIER_FILENAME).write_bytes(orig_dossier)

        # Rollback switch EMULATRX_ENABLE_EXECUTIVE_DOSSIER=0
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_EXECUTIVE_DOSSIER": "0"}):
            with self.assertRaises(ContractError) as dis_err:
                render_executive_dossier(PREVIEW_PROTOCOL)
            self.assertEqual(dis_err.exception.code, "EXECUTIVE_DOSSIER_FEATURE_DISABLED")

            # HTTP endpoints return 503 EXECUTIVE_DOSSIER_FEATURE_DISABLED
            for dis_url in (
                f"/api/v1/tte/runs/{ok_rid}/executive-dossier",
                f"/runs/{ok_rid}/artifacts/clinician_executive_dossier.html",
                f"/runs/{ok_rid}/artifacts/clinical_summary_report.html",
            ):
                r503 = self.client.get(dis_url, headers=self.bearer_headers("zhangsan"))
                self.assertEqual(r503.status_code, 503, r503.text)
                self.assertEqual(r503.json()["code"], "EXECUTIVE_DOSSIER_FEATURE_DISABLED")

            # MCP export_tte_artifact fails closed with EXECUTIVE_DOSSIER_FEATURE_DISABLED
            mcp_dis = self.mcp_call(
                "export_tte_artifact",
                {"run_id": ok_rid, "artifact_name": EXECUTIVE_DOSSIER_FILENAME, "mode": "text"},
                user="zhangsan",
                expect_error=True,
            )
            self.assertIn("EXECUTIVE_DOSSIER_FEATURE_DISABLED", mcp_dis)

            # New runs skip writing clinician_executive_dossier.html when disabled
            disabled_bundle = self.base / "disabled_cli_run"
            r_dis_pipe = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "emulatrx_tte",
                    "run-synthetic",
                    "--protocol",
                    str(ROOT / "examples" / "tte_preview_v1.json"),
                    "--seed",
                    "42",
                    "--cases",
                    "300",
                    "--weight-method",
                    "overlap",
                    "--bootstrap-iterations",
                    "20",
                    "--out",
                    str(disabled_bundle),
                ],
                cwd=str(ROOT),
                env={**os.environ, "EMULATRX_ENABLE_EXECUTIVE_DOSSIER": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_dis_pipe.returncode, 0, r_dis_pipe.stderr)
            self.assertFalse((disabled_bundle / EXECUTIVE_DOSSIER_FILENAME).exists())

            r_dis_cli = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "emulatrx_tte",
                    "export-clinical-summary",
                    "--run-dir",
                    str(disabled_bundle),
                    "--out",
                    str(self.base / "should_not_exist.html"),
                ],
                cwd=str(ROOT),
                env={**os.environ, "EMULATRX_ENABLE_EXECUTIVE_DOSSIER": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_dis_cli.returncode, 2)
            self.assertIn("EXECUTIVE_DOSSIER_FEATURE_DISABLED", r_dis_cli.stderr)
            self.assertFalse((self.base / "should_not_exist.html").exists())

    def test_09_counterexample_codex_blocking1_all_params_ipd_scan_and_scalar_display_guard(self) -> None:
        """Probe A (Codex Blocking 1): All list/container params reject nested IPD with ROW_LEVEL_DATA_PROHIBITED, and non-scalar display fields fail closed with INVALID_DOSSIER_FIELD_TYPE."""
        ipd_probes = [
            {
                "balance_rows": [
                    {
                        "covariate": {"patients": [{"patient_id": "P123_PRIVATE", "age": 64}]},
                        "abs_smd_unweighted": 0.2,
                        "abs_smd_weighted": 0.1,
                    }
                ]
            },
            {
                "curve_series": [
                    {
                        "label": "Arm 0",
                        "rows": [{"patient_id": "P123_PRIVATE", "time": 12}],
                        "points": [{"t": 0.0, "cif1": 0.0}, {"t": 90.0, "cif1": 0.1}],
                    }
                ]
            },
            {
                "attrition_rows": [
                    {
                        "step_id": "eligible",
                        "ipd": [{"patient_id": "P123_PRIVATE"}],
                        "remaining_n": 120,
                        "excluded_n": 5,
                    }
                ]
            },
            {
                "balance_rows": [
                    {
                        "covariate": "x_age_std",
                        "patient_id": "P123_PRIVATE",
                        "abs_smd_unweighted": 0.2,
                        "abs_smd_weighted": 0.05,
                    }
                ]
            },
            {
                "curve_series": [
                    {
                        "label": "Arm 0",
                        "baseline_comparability": {"rows": [{"covariate": "P123_PRIVATE"}]},
                        "points": [{"t": 0.0, "cif1": 0.0}],
                    }
                ]
            },
            {"artifact_sha256_map": {"patients": "P123_PRIVATE"}},
            {"dep_versions": {"patients": [{"patient_id": "P123_PRIVATE"}]}},
        ]
        for kwargs in ipd_probes:
            rendered = None
            with self.assertRaises(ContractError, msg=f"Expected ROW_LEVEL_DATA_PROHIBITED for {kwargs}") as ctx_err:
                rendered = render_executive_dossier(
                    PREVIEW_PROTOCOL,
                    gate_status="passed",
                    diagnostics={"gate_status": "passed"},
                    estimates={"co_presented_comparison_table": []},
                    **kwargs,
                )
            self.assertIsNone(rendered)
            self.assertEqual(ctx_err.exception.code, "ROW_LEVEL_DATA_PROHIBITED")
            self.assertNotIn("P123_PRIVATE", str(ctx_err.exception))

        non_scalar_probes = [
            {"balance_rows": [{"covariate": {"foo": "bar"}, "abs_smd_unweighted": 0.2, "abs_smd_weighted": 0.1}]},
            {"balance_rows": [{"covariate": {}, "abs_smd_unweighted": 0.2, "abs_smd_weighted": 0.1}]},
            {"balance_rows": [{"covariate": ["x_age_std"], "abs_smd_unweighted": 0.2, "abs_smd_weighted": 0.1}]},
            {"attrition_rows": [{"step_id": {"foo": "bar"}, "remaining_n": 100, "excluded_n": 0}]},
            {"attrition_rows": [{"step_id": "s1", "remaining_n": {"count": 100}, "excluded_n": 0}]},
            {"curve_series": [{"label": {"foo": "bar"}, "points": [{"t": 0.0, "cif1": 0.0}]}]},
            {"target_rct": {"nct_id": "NCT01243424", "brief_title": {"foo": "bar"}}},
            {"ingest_manifest": {"covariate_display_labels": {"x_age_std": {"foo": "bar"}}}},
            {"run_id": {"bad": "dict"}},  # type: ignore[dict-item]
        ]
        for kwargs in non_scalar_probes:
            with self.assertRaises(ContractError, msg=f"Expected INVALID_DOSSIER_FIELD_TYPE for {kwargs}") as type_err:
                render_executive_dossier(
                    PREVIEW_PROTOCOL,
                    gate_status="passed",
                    diagnostics={"gate_status": "passed"},
                    estimates={"co_presented_comparison_table": []},
                    **kwargs,
                )
            self.assertEqual(type_err.exception.code, "INVALID_DOSSIER_FIELD_TYPE")

    def test_10_counterexample_codex_blocking2_inline_svg_paint_url_prohibition(self) -> None:
        """Probe B (Codex Blocking 2): Inline SVG color attributes reject url(...) paint servers and CSS injections fail-closed."""
        bad_colors = [
            "url(https://tracker.example/paint.svg)",
            "url(//tracker.example/paint.svg#grad)",
            "red; background:url(//evil)",
            "rgb(15, 118, 110)",
            {"color": "#0f766e"},
        ]
        for bad_color in bad_colors:
            for gate_kw in (
                {"gate_status": "passed", "diagnostics": {"gate_status": "passed"}, "estimates": {"co_presented_comparison_table": []}},
                {"gate_status": "blocked"},
            ):
                with self.assertRaises(ContractError, msg=f"Expected INVALID_SVG_COLOR for {bad_color!r}") as col_err:
                    render_executive_dossier(
                        PREVIEW_PROTOCOL,
                        curve_series=[
                            {
                                "arm_id": "a0",
                                "label": "Arm 0",
                                "color": bad_color,  # type: ignore[dict-item]
                                "points": [{"t": 0.0, "cif1": 0.0}, {"t": 180.0, "cif1": 0.12}],
                            }
                        ],
                        **gate_kw,
                    )
                self.assertEqual(col_err.exception.code, "INVALID_SVG_COLOR")

        safe_doc = render_executive_dossier(
            PREVIEW_PROTOCOL,
            gate_status="passed",
            diagnostics={"gate_status": "passed"},
            estimates={"co_presented_comparison_table": []},
            curve_series=[
                {
                    "arm_id": "a0",
                    "label": "Arm 0",
                    "color": "#1D4ED8",
                    "points": [{"t": 0.0, "cif1": 0.0}, {"t": 180.0, "cif1": 0.12}],
                },
                {
                    "arm_id": "a1",
                    "label": "Arm 1",
                    "color": None,
                    "points": [{"t": 0.0, "cif1": 0.0}, {"t": 180.0, "cif1": 0.08}],
                },
            ],
        )["html"]
        self.assert_strictly_offline_self_contained_a4_html(safe_doc)
        self.assertIn('stroke="#1d4ed8"', safe_doc)
        self.assertIn('stroke="#b45309"', safe_doc)
        self.assertNotIn("url(", safe_doc.lower())
        self.assertNotIn("tracker.example", safe_doc.lower())


if __name__ == "__main__":
    unittest.main()
