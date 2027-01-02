"""SYN-CONTRACT-01..03: executable synthetic entry and documentation contract."""
from __future__ import annotations

import base64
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

from emulatrx_preview.mcp_tools import CANONICAL_TOOLS, LEGACY_TOOL_ALIASES, RESOURCE_URIS

ROOT = Path(__file__).resolve().parents[1]
BASELINE_CANONICAL_TOOLS = frozenset(
    {
        "parse_research_idea",
        "ingest_cohort_session",
        "delete_cohort_session",
        "search_target_rcts",
        "audit_target_rct_alignment",
        "draft_tte_protocol",
        "render_tte_protocol_document",
        "validate_tte_protocol",
        "validate_ccw_protocol",
        "diagnose_tte_feasibility",
        "diagnose_synthetic_design_preflight",
        "freeze_synthetic_design",
        "run_frozen_synthetic_design",
        "run_static_or_landmark_tte",
        "run_grace_period_ccw",
        "run_sequential_target_trials",
        "run_outcome_misclassification_qba",
        "run_gformula_synthetic",
        "run_ltmle_synthetic",
        "cancel_synthetic_run",
        "get_tte_run_status",
        "get_tte_artifact_manifest",
        "acknowledge_tte_handback",
        "get_tte_result_summary",
        "analyze_prespecified_subgroup_hte",
        "export_tte_artifact",
        "benchmark_rct_and_negative_control",
    }
)
BASELINE_LEGACY_ALIASES = frozenset(
    {
        "profile_cohort_session",
        "start_user_cohort_tte",
        "start_simulated_rct_tte",
        "start_synthetic_tte",
        "get_tte_run",
        "read_tte_artifact",
    }
)
BASELINE_RESOURCE_URIS = frozenset(
    {
        "emulatrx://schemas/tte-protocol-v1",
        "emulatrx://schemas/tte-ccw-v1",
        "emulatrx://schemas/tte-benchmark-v1",
        "emulatrx://schemas/tte-sequential-v1",
        "emulatrx://schemas/tte-gformula-v1",
        "emulatrx://schemas/tte-ltmle-v1",
        "emulatrx://schemas/tte-misclassification-v1",
        "emulatrx://samples/catalog",
        "emulatrx://guide/error-and-gate-codes",
        "emulatrx://guides/multiuser-upload-and-stages",
    }
)
MD = (ROOT / "docs/FEATURE_API_OVERVIEW.md").read_text(encoding="utf-8")
HTML = (ROOT / "docs/FEATURE_API_OVERVIEW.html").read_text(encoding="utf-8")
CLI = {
    "L2": {"validate-sequential-protocol": {"--protocol"}, "synth-sequential": {"--protocol", "--out"}, "run-sequential": {"--protocol", "--cohort", "--out"}},
    "L3": {"validate-gformula-protocol": {"--protocol"}, "synth-gformula": {"--protocol", "--out"}, "run-gformula": {"--protocol", "--cohort", "--out"}},
    "L4": {"validate-ltmle-protocol": {"--protocol"}, "synth-ltmle": {"--protocol", "--out"}, "run-ltmle": {"--protocol", "--cohort", "--out"}},
    "S3": {"validate-misclassification-protocol": {"--protocol"}, "run-misclassification-qba": {"--protocol", "--out"}},
    "S4": {"validate-exposure-misclassification-protocol": {"--protocol"}, "run-exposure-misclassification-qba": {"--protocol", "--out"}},
    "F02": {
        "validate-transportability-protocol": {"--protocol"},
        "synth-transportability": {"--protocol", "--out"},
        "transportability": {"--protocol", "--out"},
    },
}
ROUTES = {
    "L2": ("/api/v1/tte/sequential/run-synthetic", "run_sequential_target_trials", "EMULATRX_ENABLE_SEQUENTIAL_TRIALS"),
    "L3": ("/api/v1/tte/gformula/run-synthetic", "run_gformula_synthetic", "EMULATRX_ENABLE_GFORMULA"),
    "L4": ("/api/v1/tte/ltmle/run-synthetic", "run_ltmle_synthetic", "EMULATRX_ENABLE_LTMLE"),
    "S3": ("/api/v1/tte/misclassification-qba", "run_outcome_misclassification_qba", "EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA"),
    "S4": ("/api/v1/tte/exposure-misclassification-qba", "run_exposure_misclassification_qba", "EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA"),
    "F02": ("/api/v1/tte/transportability/run-synthetic", "run_transportability_iosw", "EMULATRX_ENABLE_TRANSPORTABILITY"),
    "W3": ("/api/v1/tte/wizard-longitudinal/{method}/run-synthetic", None, "EMULATRX_ENABLE_WIZARD_LONGITUDINAL"),
}


def _documented_tools(document: str, html: bool) -> tuple[set[str], set[str]]:
    if html:
        section = document.split('<section id="contract-1221">', 1)[1].split("</section>", 1)[0]
        canonical = section.split("规范 MCP 工具：", 1)[1].split("。兼容别名：", 1)[0]
        aliases = section.split("。兼容别名：", 1)[1].split("。</p>", 1)[0]
        return set(re.findall(r"<code>(\w+)</code>", canonical)), set(re.findall(r"<code>(\w+)</code>", aliases))
    section = document.split("## EmulatRx-1221-CONTRACT", 1)[1]
    canonical = re.split(r"\d+ 个规范 MCP 工具：", section, maxsplit=1)[1].split("。六个兼容别名为", 1)[0]
    aliases = section.split("。六个兼容别名为", 1)[1].split("。", 1)[0]
    return set(re.findall(r"`(\w+)`", canonical)), set(re.findall(r"`(\w+)`", aliases))


class ContractAlignment1221(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        (cls.root / "web").write_text("w" * 40, encoding="utf-8")
        (cls.root / "mcp").write_text("m" * 40, encoding="utf-8")
        env = {
            "EMULATRX_RUNS_DIR": str(cls.root / "runs"),
            "EMULATRX_WEB_PASSWORD_FILE": str(cls.root / "web"),
            "EMULATRX_MCP_TOKEN_FILE": str(cls.root / "mcp"),
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_CODE_COMMIT": "c" * 40,
            "EMULATRX_CODE_DIRTY": "false",
            "EMULATRX_ENABLE_SEQUENTIAL_TRIALS": "1",
            "EMULATRX_ENABLE_GFORMULA": "1",
            "EMULATRX_ENABLE_LTMLE": "1",
            "EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA": "1",
            "EMULATRX_ENABLE_WIZARD_LONGITUDINAL": "1",
        }
        cls.env_patch = mock.patch.dict(os.environ, env)
        cls.env_patch.start()
        from emulatrx_preview import app
        cls.service = importlib.reload(app)
        cls.client = TestClient(cls.service.app)
        cls.client.__enter__()
        cls.web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
        cls.mcp_auth = {"Authorization": "Bearer " + "m" * 40, "Accept": "application/json, text/event-stream"}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)
        cls.env_patch.stop()
        cls.tmp.cleanup()

    def _mcp(self, method: str, params: dict) -> dict:
        response = self.client.post("/mcp", headers=self.mcp_auth,
                                    json={"jsonrpc": "2.0", "id": 1221, "method": method, "params": params})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_syn_contract_01_registry_cli_and_documents(self) -> None:
        actual = {tool["name"]: tool for tool in self._mcp("tools/list", {})["result"]["tools"]}
        md_canonical, md_aliases = _documented_tools(MD, False)
        html_canonical, html_aliases = _documented_tools(HTML, True)
        registry_canonical = set(CANONICAL_TOOLS)
        registry_aliases = set(LEGACY_TOOL_ALIASES)
        self.assertEqual(len(CANONICAL_TOOLS), len(registry_canonical))
        self.assertEqual(len(LEGACY_TOOL_ALIASES), len(registry_aliases))
        self.assertTrue(registry_canonical.isdisjoint(registry_aliases))
        self.assertEqual(len(registry_canonical), 29)
        self.assertEqual(len(md_canonical), 29)
        self.assertEqual(len(md_aliases), 6)
        self.assertEqual(md_aliases, BASELINE_LEGACY_ALIASES)
        self.assertTrue(BASELINE_CANONICAL_TOOLS.issubset(md_canonical))
        self.assertIn("cancel_synthetic_run", md_canonical)
        self.assertIn("run_exposure_misclassification_qba", md_canonical)
        self.assertIn("run_transportability_iosw", md_canonical)
        self.assertEqual((md_canonical, md_aliases), (html_canonical, html_aliases))
        self.assertEqual((md_canonical, md_aliases), (registry_canonical, registry_aliases))
        self.assertEqual(set(actual), registry_canonical | registry_aliases)
        resources = {item["uri"] for item in self._mcp("resources/list", {})["result"]["resources"]}
        self.assertEqual(len(RESOURCE_URIS), len(set(RESOURCE_URIS)))
        self.assertEqual(len(resources), 12)
        self.assertEqual(resources, set(RESOURCE_URIS))
        self.assertTrue(BASELINE_RESOURCE_URIS.issubset(resources))
        self.assertTrue(BASELINE_RESOURCE_URIS.issubset(set(RESOURCE_URIS)))
        for schema in (
            "tte-sequential-v1",
            "tte-gformula-v1",
            "tte-ltmle-v1",
            "tte-misclassification-v1",
            "tte-exposure-misclassification-v1",
            "tte-transportability-v1",
        ):
            self.assertIn(f"emulatrx://schemas/{schema}", resources)
        paths = {route.path for route in self.service.inner.routes}
        md_section = MD.split("## EmulatRx-1221-CONTRACT", 1)[1]
        html_section = HTML.split('<section id="contract-1221">', 1)[1].split("</section>", 1)[0]
        count_pattern = r"(\d+)\s*个规范工具、(\d+)\s*个兼容别名、(\d+)\s*个工具、(\d+)\s*项只读资源"
        expected_counts = (len(registry_canonical), len(registry_aliases), len(actual), len(resources))
        md_summary_counts = re.search(count_pattern, md_section)
        self.assertIsNotNone(md_summary_counts)
        self.assertEqual(tuple(int(x) for x in md_summary_counts.groups()), expected_counts)
        md_list_count = re.search(r"(\d+)\s*个规范 MCP 工具：", md_section)
        self.assertIsNotNone(md_list_count)
        self.assertEqual(int(md_list_count.group(1)), len(registry_canonical))
        html_summary_counts = re.search(count_pattern, html_section)
        self.assertIsNotNone(html_summary_counts)
        self.assertEqual(tuple(int(x) for x in html_summary_counts.groups()), expected_counts)
        for module, (route, tool, flag) in ROUTES.items():
            with self.subTest(module=module):
                self.assertIn(route, paths)
                for document in (md_section, html_section):
                    self.assertIn(route, document)
                    self.assertIn(flag, document)
                    if tool:
                        self.assertIn(tool, document)
                if tool:
                    self.assertEqual(actual[tool]["inputSchema"]["required"], ["protocol"])
        for module, commands in CLI.items():
            md_row = re.search(rf"\| {module} \| (.*?) \|", md_section).group(1)
            html_row = re.search(rf"<tr><td>{module}</td><td>(.*?)</td>", html_section).group(1)
            for command, required in commands.items():
                result = subprocess.run([sys.executable, "-m", "emulatrx_tte", command, "--help"],
                                        cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                usage = result.stdout.split("options:", 1)[0]
                mandatory = set(re.findall(r"--[a-z-]+", re.sub(r"\[[^\]]*\]", "", usage)))
                self.assertEqual(mandatory, required, command)
                for row in (md_row, html_row):
                    self.assertIn(command, row)
                    for option in required:
                        self.assertIn(option, row)
        self.assertNotRegex(HTML, r'(?i)(?:src|href)=["\']https?://|url\(\s*["\']?https?://|@import\s+url')

    def test_syn_contract_01_two_official_wizard_samples(self) -> None:
        for method, example, artifact in (
            ("sequential", "tte_sequential_v1.json", "sequential_report.html"),
            ("gformula", "tte_gformula_v1.json", "gformula_report.html"),
        ):
            with self.subTest(method=method):
                protocol = json.loads((ROOT / "examples" / example).read_text(encoding="utf-8"))
                response = self.client.post(f"/api/v1/tte/wizard-longitudinal/{method}/run-synthetic",
                                            headers=self.web_auth, json={"protocol": protocol, "cases": 500})
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["gate_status"], "passed", result)
                self.assertEqual(result["source_mode"], "synthetic_only")
                run_dir = self.service.runner._path(result["run_id"])
                self.assertTrue((run_dir / artifact).is_file())
                self.assertTrue((run_dir / "run_manifest.json").is_file())
                manifest = self.service.runner.artifact_manifest(result["run_id"])
                self.assertIn(artifact, {item["name"] for item in manifest["artifacts"]})

    def test_syn_contract_02_flags_output_and_raw_records(self) -> None:
        protocol = json.loads((ROOT / "examples/tte_misclassification_v1.json").read_text(encoding="utf-8"))
        proto = self.root / "s3-protocol.json"
        proto.write_text(json.dumps(protocol), encoding="utf-8")
        out = self.root / "existing-output"
        out.mkdir()
        artifact = out / "old.json"
        artifact.write_bytes(b'{"old":true}\n')
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
        result = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-misclassification-qba",
                                 "--protocol", str(proto), "--out", str(out)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stderr)["code"], "OUTPUT_EXISTS")
        self.assertEqual({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}, before)
        existing_file = self.root / "existing-file"
        existing_file.write_bytes(b"untouched file\n")
        result = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-misclassification-qba",
                                 "--protocol", str(proto), "--out", str(existing_file)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual((result.returncode, json.loads(result.stderr)["code"]), (2, "OUTPUT_EXISTS"))
        self.assertEqual(existing_file.read_bytes(), b"untouched file\n")
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA": "0"}):
            listed = {tool["name"] for tool in self._mcp("tools/list", {})["result"]["tools"]}
            self.assertIn("run_outcome_misclassification_qba", listed)
            disabled_cli = subprocess.run([sys.executable, "-m", "emulatrx_tte", "run-misclassification-qba",
                                           "--protocol", str(proto), "--out", str(self.root / "disabled-output")],
                                          cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(disabled_cli.returncode, 2)
            self.assertEqual(json.loads(disabled_cli.stderr)["code"], "OUTCOME_MISCLASSIFICATION_QBA_DISABLED")
            mcp = self._mcp("tools/call", {"name": "run_outcome_misclassification_qba", "arguments": {"protocol": protocol}})
            self.assertIn("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", json.dumps(mcp))
            http = self.client.post("/api/v1/tte/misclassification-qba", headers=self.web_auth, json={"protocol": protocol})
            self.assertEqual((http.status_code, http.json()["code"]), (503, "OUTCOME_MISCLASSIFICATION_QBA_DISABLED"))
        sequential = json.loads((ROOT / "examples/tte_sequential_v1.json").read_text(encoding="utf-8"))
        before_runs = {p.name for p in (self.root / "runs").glob("[0-9a-f]" * 32)}
        url = "/api/v1/tte/wizard-longitudinal/sequential/run-synthetic"
        for payload, status, code in (
            ({"protocol": sequential, "raw_records": []}, 422, "ROW_LEVEL_DATA_PROHIBITED"),
            ({"protocol": {**sequential, "raw_records": []}}, 422, "ROW_LEVEL_DATA_PROHIBITED"),
            ({"protocol": sequential, "data_mode": "user_cohort"}, 403, "WIZARD_LONGITUDINAL_SYNTHETIC_ONLY"),
            ({"protocol": {**sequential, "data_mode": "simulated_cohort"}}, 403, "WIZARD_LONGITUDINAL_SYNTHETIC_ONLY"),
        ):
            response = self.client.post(url, headers=self.web_auth, json=payload)
            self.assertEqual((response.status_code, response.json()["code"]), (status, code))
        with mock.patch.dict(os.environ, {"EMULATRX_ENABLE_WIZARD_LONGITUDINAL": "0"}):
            response = self.client.post(url, headers=self.web_auth, json={"protocol": sequential})
            self.assertEqual((response.status_code, response.json()["code"]), (503, "WIZARD_LONGITUDINAL_DISABLED"))
        self.assertEqual({p.name for p in (self.root / "runs").glob("[0-9a-f]" * 32)}, before_runs)

    def test_syn_contract_03_ci_matrix(self) -> None:
        foundation = (ROOT / ".github/workflows/synthetic-contract.yml").read_text(encoding="utf-8")
        service = (ROOT / ".github/workflows/preview-service.yml").read_text(encoding="utf-8")
        foundation_job = foundation.split("  tte-foundation:", 1)[1]
        service_job = service.split("  service:", 1)[1].split("  arm64-image:", 1)[0]
        inventory_script = (ROOT / "scripts/tte_ci_shards.py").read_text(encoding="utf-8")
        for filename in ("test_outcome_misclassification_qba.py", "test_contract_alignment_1221.py"):
            self.assertIn(filename, inventory_script)
            self.assertRegex(service_job, rf"run: .*unittest discover -s tests -p '{filename}' -v")
        self.assertIn("test_tte_*.py", inventory_script)
        self.assertIn("test_exposure_misclassification_qba.py", inventory_script)
        self.assertRegex(service_job, r"run: .*unittest discover -s tests -p 'test_exposure_misclassification_qba.py' -v")
        self.assertIn("test_transportability.py", inventory_script)
        self.assertRegex(service_job, r"run: .*unittest discover -s tests -p 'test_transportability.py' -v")
        self.assertIn("test_wizard_w4.py", inventory_script)
        self.assertIn("tte_ci_shards.py verify", foundation_job)
        self.assertIn("needs: [tte-inventory, tte-shard]", foundation_job)
        self.assertIn("test_wizard_longitudinal.py", service_job)
        self.assertIn("test_tte_ltmle.py", service_job)
        for name in ("validate", "tte-foundation"):
            self.assertIn(f"  {name}:", foundation)
        for name in ("service", "arm64-image"):
            self.assertIn(f"  {name}:", service)
        for document in (MD, HTML):
            for name in ("validate", "tte-foundation", "arm64-image", "service"):
                self.assertIn(name, document)


if __name__ == "__main__":
    unittest.main()
