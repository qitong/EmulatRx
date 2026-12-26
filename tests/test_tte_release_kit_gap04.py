"""Static contract & unit tests for T142-GAP-04 (:8614 isolated synthetic release kit, Issue #65).

Covers:
1. Workflow artifact retention-days == 14 & build-arg injection in .github/workflows/preview-service.yml.
2. Authenticated version provenance (code_commit / tte_dependency_commit) vs unauthenticated 401 & /healthz zero-leak.
3. Deterministic "unknown" fallback when commit env vars are unset, blank, or malformed (zero path leakage).
4. Immutable compose.synthetic-isolated.yaml (no build:, pinned image, pull_policy: never) and three-way default path consistency
   across compose.synthetic-isolated.yaml, Dockerfile.preview / app.py / isolation_guard.py, and preflight CLI.
5. Old-SHA rollback preflight (rollback-preflight), print-rollback --rollback-target-sha, and postcheck version/healthz verification
   (positive + negative cases, zero disk mutation on legacy roots).
6. FEATURE_API_OVERVIEW.md & self-contained offline FEATURE_API_OVERVIEW.html baseline sync to af61ab93 with in-flight markers.
"""

from __future__ import annotations

import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import socket
import tempfile
import threading
import unittest
from unittest import mock

from starlette.testclient import TestClient

from emulatrx_preview import isolation_guard
from scripts import preflight_synthetic_isolated_preview as preflight_cli

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "preview-service.yml"
COMPOSE_PATH = ROOT / "compose.synthetic-isolated.yaml"
DOCKERFILE_PATH = ROOT / "Dockerfile.preview"
OVERVIEW_MD_PATH = ROOT / "docs" / "FEATURE_API_OVERVIEW.md"
OVERVIEW_HTML_PATH = ROOT / "docs" / "FEATURE_API_OVERVIEW.html"


class ReleaseKitStaticContractTests(unittest.TestCase):
    def test_workflow_arm64_artifact_retention_14_and_build_args(self):
        raw = WORKFLOW_PATH.read_text(encoding="utf-8")
        arm_section = raw.split("  arm64-image:", 1)[1]

        self.assertIn("name: Build reviewed source revision", arm_section)
        self.assertIn('--build-arg CODE_COMMIT="$COMMIT_SHA"', arm_section)
        self.assertIn('--build-arg TTE_DEPENDENCY_COMMIT="$COMMIT_SHA"', arm_section)
        self.assertNotIn("development checkout", raw)

        upload_match = re.search(
            r"uses:\s*actions/upload-artifact@v4\s*\n\s*with:\s*\n\s*name:\s*emulatrx-preview-arm64\s*\n(.*?)(?:\n\s*-\s|\Z)",
            arm_section,
            re.DOTALL,
        )
        self.assertIsNotNone(upload_match, "emulatrx-preview-arm64 upload-artifact step not found")
        upload_block = upload_match.group(1)
        self.assertRegex(upload_block, r"(?m)^\s*retention-days:\s*14\s*$")
        self.assertNotRegex(upload_block, r"(?m)^\s*retention-days:\s*2\s*$")

    def test_immutable_compose_zero_build_and_three_way_default_path_consistency(self):
        compose_text = COMPOSE_PATH.read_text(encoding="utf-8")
        parsed = preflight_cli._parse_synthetic_compose_contract(compose_text)
        self.assertFalse(parsed["has_build"])
        self.assertEqual(parsed["pull_policy"], "never")
        self.assertRegex(parsed["image"] or "", r"^emulatrx-preview:\$\{EMULATRX_CODE_COMMIT:\?[^}]+\}$")
        self.assertNotIn("EMULATRX_EMULATRX_", compose_text)

        # Three-way default consistency: compose <-> isolation_guard/app/Dockerfile <-> preflight CLI
        self.assertEqual(isolation_guard.DEFAULT_SYNTH_ISOLATED_ROOT, "/opt/emulatrx-synth-preview-8614")
        self.assertEqual(preflight_cli.DEFAULT_SYNTH_ISOLATED_ROOT, isolation_guard.DEFAULT_SYNTH_ISOLATED_ROOT)
        self.assertEqual(
            parsed["volumes"],
            [f"{isolation_guard.DEFAULT_SYNTH_ISOLATED_DATA_DIR}:{isolation_guard.DEFAULT_CONTAINER_DATA_DIR}"],
        )
        self.assertEqual(
            parsed["secret_files"].get("synth_web_password"),
            f"{isolation_guard.DEFAULT_SYNTH_ISOLATED_SECRETS_DIR}/web_password",
        )
        self.assertEqual(
            parsed["secret_files"].get("synth_mcp_token"),
            f"{isolation_guard.DEFAULT_SYNTH_ISOLATED_SECRETS_DIR}/mcp_token",
        )
        self.assertEqual(parsed["environment"].get("EMULATRX_RUNS_DIR"), isolation_guard.DEFAULT_CONTAINER_RUNS_DIR)
        self.assertEqual(
            parsed["environment"].get("EMULATRX_OFFLINE_RCT_CATALOG"),
            f"${{EMULATRX_OFFLINE_RCT_CATALOG:-{isolation_guard.DEFAULT_OFFLINE_RCT_CATALOG}}}",
        )
        dockerfile_text = DOCKERFILE_PATH.read_text(encoding="utf-8")
        self.assertIn(f"EMULATRX_RUNS_DIR={isolation_guard.DEFAULT_CONTAINER_RUNS_DIR}", dockerfile_text)

        # Preflight's own contract verifier passes on real repo compose + Dockerfile
        self.assertEqual(
            preflight_cli.check_immutable_compose_and_path_contract(COMPOSE_PATH, DOCKERFILE_PATH),
            [],
        )

    def test_compose_verifier_rejects_implicit_build_unpinned_image_and_path_drift(self):
        good_text = COMPOSE_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. Implicit build: block must be blocked
            with_build = good_text.replace(
                "    image: emulatrx-preview:",
                "    build:\n      context: .\n    image: emulatrx-preview:",
                1,
            )
            p_build = base / "compose-with-build.yaml"
            p_build.write_text(with_build, encoding="utf-8")
            errs_build = preflight_cli.check_immutable_compose_and_path_contract(p_build, DOCKERFILE_PATH)
            self.assertTrue(any("COMPOSE_IMPLICIT_BUILD_PROHIBITED" in e for e in errs_build), errs_build)

            # 2. Unpinned :latest image or double-prefixed env var must be blocked
            bad_img = good_text.replace(
                "image: emulatrx-preview:${EMULATRX_CODE_COMMIT:?Set tested 40-hex commit SHA}",
                "image: emulatrx-preview:latest",
                1,
            )
            p_img = base / "compose-latest.yaml"
            p_img.write_text(bad_img, encoding="utf-8")
            errs_img = preflight_cli.check_immutable_compose_and_path_contract(p_img, DOCKERFILE_PATH)
            self.assertTrue(any("COMPOSE_UNPINNED_IMAGE" in e for e in errs_img), errs_img)

            # 3. Drifted host volume path must be blocked
            bad_vol = good_text.replace(
                "/opt/emulatrx-synth-preview-8614/data:/data",
                "/opt/emulatrx-other/data:/data",
                1,
            )
            p_vol = base / "compose-bad-vol.yaml"
            p_vol.write_text(bad_vol, encoding="utf-8")
            errs_vol = preflight_cli.check_immutable_compose_and_path_contract(p_vol, DOCKERFILE_PATH)
            self.assertTrue(any("COMPOSE_PATH_MISMATCH" in e for e in errs_vol), errs_vol)

    def test_feature_api_overview_md_and_html_synced_to_af61ab93_and_offline(self):
        md_text = OVERVIEW_MD_PATH.read_text(encoding="utf-8")
        html_text = OVERVIEW_HTML_PATH.read_text(encoding="utf-8")

        for doc_name, text in (("MD", md_text), ("HTML", html_text)):
            for token in (
                "af61ab93",
                "PR #41",
                "155f40c",
                "PR #58",
                "PR #59",
                "PR #60",
                "PR #61",
                "PR #67",
                "T142-GAP-04",
                "Issue #65",
                "/api/version",
                "rollback-preflight",
                "retention-days",
                "未合入",
                "Issue #62",
                "Issue #63",
                "Issue #64",
            ):
                self.assertIn(token, text, f"{doc_name} missing token {token!r}")
            # Round-1 Blocking 4: PR #41 merged into main (155f40c) must NOT be mislabeled as unmerged Draft PR #41
            self.assertNotIn("Draft PR #41", text, f"{doc_name} must not label merged PR #41 as Draft PR #41")

        # Strict offline self-contained check for HTML (zero external http(s) links/resources)
        self.assertNotRegex(
            html_text,
            r'(?i)(?:src|href)=["\']https?://|url\(\s*["\']?https?://|@import\s+url',
        )


class AuthenticatedVersionProvenanceTests(unittest.TestCase):
    def _build_client(self, env_overrides: dict[str, str | None]):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        (base / "web_secret").write_text("w" * 40, encoding="utf-8")
        (base / "mcp_secret").write_text("m" * 40, encoding="utf-8")

        env = {
            "EMULATRX_RUNS_DIR": str(base / "synth_runs"),
            "EMULATRX_WEB_PASSWORD_FILE": str(base / "web_secret"),
            "EMULATRX_MCP_TOKEN_FILE": str(base / "mcp_secret"),
            "EMULATRX_ALLOWED_HOSTS": "testserver",
            "EMULATRX_OFFLINE_RCT_CATALOG": "1",
            "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
            "EMULATRX_DISABLE_STARTUP_PURGE": "1",
            "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "1",
            "EMULATRX_MCP_USER_TOKENS_FILE": "",
            "EMULATRX_MCP_ALLOWED_INGEST_DIR": "",
            "EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER": "0",
        }
        removed_keys: list[str] = []
        for k, v in env_overrides.items():
            if v is None:
                removed_keys.append(k)
            else:
                env[k] = v

        patcher = mock.patch.dict(os.environ, env, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for k in removed_keys:
            os.environ.pop(k, None)

        from emulatrx_preview import app

        service = importlib.reload(app)
        self.addCleanup(self._restore_app_module)
        client = TestClient(service.app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)

        web_auth = {"Authorization": "Basic " + base64.b64encode(("preview:" + "w" * 40).encode()).decode()}
        mcp_auth = {"Authorization": "Bearer " + "m" * 40}
        return service, client, web_auth, mcp_auth

    def _restore_app_module(self):
        with tempfile.TemporaryDirectory() as restore_tmp:
            rbase = Path(restore_tmp)
            (rbase / "w").write_text("w" * 40, encoding="utf-8")
            (rbase / "m").write_text("m" * 40, encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {
                    "EMULATRX_RUNS_DIR": str(rbase / "runs"),
                    "EMULATRX_WEB_PASSWORD_FILE": str(rbase / "w"),
                    "EMULATRX_MCP_TOKEN_FILE": str(rbase / "m"),
                    "EMULATRX_ALLOWED_HOSTS": "testserver",
                    "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0",
                    "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                },
                clear=False,
            ):
                from emulatrx_preview import app

                importlib.reload(app)

    def test_unauthenticated_never_leaks_commits_and_authenticated_returns_exact_shas(self):
        code_sha = "af61ab93c44d0e1a6592094e0c7d640e38245b61"
        dep_sha = "152af0610d4317cd18691da1173cd297566fee09"
        _svc, client, web_auth, mcp_auth = self._build_client(
            {
                "EMULATRX_CODE_COMMIT": code_sha,
                "EMULATRX_TTE_DEPENDENCY_COMMIT": dep_sha,
            }
        )

        # 1. /healthz is unauthenticated and MUST NOT leak commit SHAs
        hz = client.get("/healthz")
        self.assertEqual(hz.status_code, 200)
        hz_json = hz.json()
        self.assertNotIn("code_commit", hz_json)
        self.assertNotIn("tte_dependency_commit", hz_json)
        self.assertNotIn(code_sha, hz.text)
        self.assertNotIn(dep_sha, hz.text)

        # 2. Unauthenticated /api/version and /api/workbench/bootstrap return 401 and leak zero commit metadata
        for path in ("/api/version", "/api/workbench/bootstrap"):
            resp_unauth = client.get(path)
            self.assertEqual(resp_unauth.status_code, 401, path)
            self.assertNotIn(code_sha, resp_unauth.text)
            self.assertNotIn(dep_sha, resp_unauth.text)

            bad_auth = {"Authorization": "Basic " + base64.b64encode(b"preview:wrong-password").decode()}
            resp_bad = client.get(path, headers=bad_auth)
            self.assertEqual(resp_bad.status_code, 401, path)
            self.assertNotIn(code_sha, resp_bad.text)

        # 3. Authenticated (Web Basic & MCP Bearer) return deterministic code_commit & tte_dependency_commit
        for label, hdrs in (("web_basic", web_auth), ("mcp_bearer", mcp_auth)):
            with self.subTest(auth=label):
                ver = client.get("/api/version", headers=hdrs)
                self.assertEqual(ver.status_code, 200, ver.text)
                self.assertEqual(ver.headers.get("cache-control"), "no-store")
                ver_json = ver.json()
                self.assertEqual(ver_json["code_commit"], code_sha)
                self.assertEqual(ver_json["tte_dependency_commit"], dep_sha)
                self.assertTrue(ver_json["synthetic_instance_only"])

                boot = client.get("/api/workbench/bootstrap", headers=hdrs)
                self.assertEqual(boot.status_code, 200, boot.text)
                boot_json = boot.json()
                self.assertEqual(boot_json["code_commit"], code_sha)
                self.assertEqual(boot_json["tte_dependency_commit"], dep_sha)

        # 4. Spoofed Host header on /api/version blocked with 403 INVALID_HOST_HEADER
        spoof = client.get("/api/version", headers={**web_auth, "Host": "tte.medinc.cn"})
        self.assertEqual(spoof.status_code, 403)
        self.assertEqual(spoof.json()["code"], "INVALID_HOST_HEADER")

    def test_unset_or_malformed_commit_env_falls_back_to_deterministic_unknown(self):
        _svc, client, web_auth, _mcp_auth = self._build_client(
            {
                "EMULATRX_CODE_COMMIT": None,
                "EMULATRX_TTE_DEPENDENCY_COMMIT": None,
            }
        )
        ver = client.get("/api/version", headers=web_auth)
        self.assertEqual(ver.status_code, 200)
        self.assertEqual(ver.json()["code_commit"], "unknown")
        self.assertEqual(ver.json()["tte_dependency_commit"], "unknown")
        self.assertNotIn("development checkout", ver.text)

        boot = client.get("/api/workbench/bootstrap", headers=web_auth)
        self.assertEqual(boot.status_code, 200)
        self.assertEqual(boot.json()["code_commit"], "unknown")
        self.assertEqual(boot.json()["tte_dependency_commit"], "unknown")

        # Malformed or path-like env values must sanitize to "unknown" (never leak filesystem paths)
        with mock.patch.dict(
            os.environ,
            {
                "EMULATRX_CODE_COMMIT": "/Users/secret/path",
                "EMULATRX_TTE_DEPENDENCY_COMMIT": "development checkout",
            },
            clear=False,
        ):
            ver_san = client.get("/api/version", headers=web_auth)
            self.assertEqual(ver_san.status_code, 200)
            self.assertEqual(ver_san.json()["code_commit"], "unknown")
            self.assertEqual(ver_san.json()["tte_dependency_commit"], "unknown")
            self.assertNotIn("/Users/secret/path", ver_san.text)
            self.assertNotIn("development checkout", ver_san.text)

    def test_synthetic_only_missing_runs_dir_defaults_to_container_runs_dir_not_tmp(self):
        """Round-1 Blocking 3: synthetic-only mode aligns missing EMULATRX_RUNS_DIR to /data/tte, never /tmp."""
        svc, _client, _web_auth, _mcp_auth = self._build_client({})
        self.assertEqual(
            svc.resolve_app_runs_dir(env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1"}),
            isolation_guard.DEFAULT_CONTAINER_RUNS_DIR,
        )
        self.assertEqual(
            svc.resolve_app_runs_dir(env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1", "EMULATRX_RUNS_DIR": "   "}),
            isolation_guard.DEFAULT_CONTAINER_RUNS_DIR,
        )
        self.assertEqual(
            svc.resolve_app_runs_dir(env={"EMULATRX_SYNTHETIC_INSTANCE_ONLY": "0"}),
            svc.DEFAULT_LOCAL_RUNS_DIR,
        )

        # Verify actual module reload with EMULATRX_SYNTHETIC_INSTANCE_ONLY=1 and EMULATRX_RUNS_DIR absent
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "w").write_text("w" * 40, encoding="utf-8")
            (base / "m").write_text("m" * 40, encoding="utf-8")
            captured_roots: list[str] = []

            class _FakeRunner:
                def __init__(self, root):
                    captured_roots.append(str(root))

            env_missing_runs = {
                "EMULATRX_WEB_PASSWORD_FILE": str(base / "w"),
                "EMULATRX_MCP_TOKEN_FILE": str(base / "m"),
                "EMULATRX_ALLOWED_HOSTS": "testserver",
                "EMULATRX_SYNTHETIC_INSTANCE_ONLY": "1",
                "EMULATRX_DISABLE_STARTUP_PURGE": "1",
                "EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME": "1",
                "EMULATRX_MCP_USER_TOKENS_FILE": "",
                "EMULATRX_MCP_ALLOWED_INGEST_DIR": "",
                "EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER": "0",
            }
            with mock.patch.dict(os.environ, env_missing_runs, clear=False):
                os.environ.pop("EMULATRX_RUNS_DIR", None)
                from emulatrx_preview import app, tte_runner

                with mock.patch.object(tte_runner, "TTERunner", _FakeRunner):
                    importlib.reload(app)
            self.assertEqual(captured_roots, [isolation_guard.DEFAULT_CONTAINER_RUNS_DIR])
            self.assertNotIn("/tmp/emulatrx-tte-preview-runs", captured_roots)


class RollbackPreflightAndPostcheckTests(unittest.TestCase):
    OLD_SHA = "8ccb555428dc5e7cf528232c3545daf4efc8ee36"
    NEW_SHA = "af61ab93c44d0e1a6592094e0c7d640e38245b61"

    def _run_cli(self, argv: list[str], env: dict[str, str] | None = None) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch.dict(os.environ, env or {}, clear=False):
            with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
                rc = preflight_cli.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_rollback_preflight_positive_with_populated_synthetic_volume_and_archive_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy_root = base / "legacy-preview"
            (legacy_root / "data").mkdir(parents=True)
            (legacy_root / "secrets").mkdir(parents=True)
            (legacy_root / "secrets" / "web_password").write_text("LEGACY_SECRET_DO_NOT_TOUCH", encoding="utf-8")

            synth_root = base / "synth-preview-8614"
            # Existing populated synthetic volume (/data/tte/sessions empty dir -> valid synthetic volume)
            (synth_root / "data" / "tte" / "sessions").mkdir(parents=True)
            (synth_root / "secrets").mkdir(parents=True)
            (synth_root / "secrets" / "web_password").write_text("SYNTH_PW", encoding="utf-8")
            (synth_root / "secrets" / "mcp_token").write_text("SYNTH_TOK", encoding="utf-8")

            archive = base / "emulatrx-preview-arm64.tar.gz"
            archive_bytes = b"synthetic-offline-oci-archive-fixture"
            archive.write_bytes(archive_bytes)
            sha_file = base / "emulatrx-preview-arm64.tar.gz.sha256"
            sha_file.write_text(f"{hashlib.sha256(archive_bytes).hexdigest()}  emulatrx-preview-arm64.tar.gz\n", encoding="utf-8")
            baseline_path = base / "rollback-baseline.json"

            # Even if port is currently bound by the running container, rollback-preflight succeeds!
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound:
                bound.bind(("127.0.0.1", 0))
                bound.listen(1)
                active_port = bound.getsockname()[1]

                rc, out, err = self._run_cli(
                    [
                        "rollback-preflight",
                        "--port",
                        str(active_port),
                        "--synth-root",
                        str(synth_root),
                        "--legacy-root",
                        str(legacy_root),
                        "--allowed-hosts",
                        f"127.0.0.1:{active_port}",
                        "--rollback-target-sha",
                        self.OLD_SHA,
                        "--current-sha",
                        self.NEW_SHA,
                        "--image-archive",
                        str(archive),
                        "--out-baseline",
                        str(baseline_path),
                    ]
                )
            self.assertEqual(rc, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "passed")
            self.assertEqual(payload["rollback_target_sha"], self.OLD_SHA)
            self.assertIn(f"EMULATRX_CODE_COMMIT={self.OLD_SHA}", payload["rollback_switch_command"])
            self.assertIn("--no-build --pull never", payload["rollback_switch_command"])
            self.assertTrue(baseline_path.is_file())
            self.assertNotIn("LEGACY_SECRET_DO_NOT_TOUCH", baseline_path.read_text(encoding="utf-8"))

            # print-rollback with --rollback-target-sha and --current-sha emits both switch and teardown commands
            rc_pr, out_pr, err_pr = self._run_cli(
                [
                    "--mode",
                    "print-rollback",
                    "--baseline",
                    str(baseline_path),
                    "--rollback-target-sha",
                    self.OLD_SHA,
                    "--current-sha",
                    self.NEW_SHA,
                ]
            )
            self.assertEqual(rc_pr, 0, err_pr)
            self.assertIn(f"EMULATRX_CODE_COMMIT={self.OLD_SHA}", out_pr)
            self.assertIn("down --remove-orphans", out_pr)
            pr_json = json.loads(out_pr.strip().splitlines()[-1])
            self.assertEqual(pr_json["current_sha"], self.NEW_SHA)
            self.assertEqual(pr_json["rollback_target_sha"], self.OLD_SHA)
            self.assertEqual(shlex.split(pr_json["post_rollback_verify_command"]), pr_json["post_rollback_verify_argv"])

            # Plain print-rollback without --rollback-target-sha stays backward compatible
            rc_plain, out_plain, err_plain = self._run_cli(
                ["--mode", "print-rollback", "--baseline", str(baseline_path)]
            )
            self.assertEqual(rc_plain, 0, err_plain)
            self.assertIn("down --remove-orphans", out_plain)
            self.assertNotIn("rollback_switch_command", out_plain)

    def test_rollback_preflight_negative_cases_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy_root = base / "legacy-preview"
            (legacy_root / "data").mkdir(parents=True)
            (legacy_root / "secrets").mkdir(parents=True)
            synth_root = base / "synth-preview-8614"
            (synth_root / "data" / "tte" / "sessions").mkdir(parents=True)
            (synth_root / "secrets").mkdir(parents=True)

            base_args = [
                "--mode",
                "rollback-preflight",
                "--port",
                "18614",
                "--synth-root",
                str(synth_root),
                "--legacy-root",
                str(legacy_root),
                "--allowed-hosts",
                "127.0.0.1:18614",
            ]

            # 1. Invalid rollback target SHAs (missing, short, uppercase, latest, shell metacharacters)
            for bad_sha in ("", "af61ab93", self.OLD_SHA.upper(), "latest", f"{self.OLD_SHA};rm -rf /"):
                rc, _o, err = self._run_cli(
                    [*base_args, "--rollback-target-sha", bad_sha, "--current-sha", self.NEW_SHA]
                )
                self.assertEqual(rc, 2, (bad_sha, err))
                self.assertIn("INVALID_ROLLBACK_TARGET_SHA", err)

            # 1b. Round-1 Blocking 1: omitting --current-sha MUST fail closed in both rollback-preflight and print-rollback!
            rc_miss_rp, out_miss_rp, err_miss_rp = self._run_cli(
                [*base_args, "--rollback-target-sha", self.OLD_SHA]
            )
            self.assertEqual(rc_miss_rp, 2)
            self.assertIn("MISSING_CURRENT_SHA", err_miss_rp)
            self.assertEqual(out_miss_rp.strip(), "")

            rc_miss_pr, out_miss_pr, err_miss_pr = self._run_cli(
                ["--mode", "print-rollback", "--rollback-target-sha", self.OLD_SHA]
            )
            self.assertEqual(rc_miss_pr, 2)
            self.assertIn("MISSING_CURRENT_SHA", err_miss_pr)
            self.assertEqual(out_miss_pr.strip(), "")

            # 1c. Round-2 Blocking 1: explicitly passing empty/whitespace --rollback-target-sha or --current-sha
            #     MUST NOT silently downgrade to plain teardown mode (must exit 2 with empty stdout)!
            for empty_target in ("", "   "):
                rc_et, out_et, err_et = self._run_cli(
                    ["--mode", "print-rollback", "--rollback-target-sha", empty_target]
                )
                self.assertEqual(rc_et, 2, (empty_target, out_et, err_et))
                self.assertIn("INVALID_ROLLBACK_TARGET_SHA", err_et)
                self.assertIn("MISSING_CURRENT_SHA", err_et)
                self.assertEqual(out_et.strip(), "")

                rc_et_cur, out_et_cur, err_et_cur = self._run_cli(
                    [
                        "--mode",
                        "print-rollback",
                        "--rollback-target-sha",
                        empty_target,
                        "--current-sha",
                        self.NEW_SHA,
                    ]
                )
                self.assertEqual(rc_et_cur, 2, (empty_target, out_et_cur, err_et_cur))
                self.assertIn("INVALID_ROLLBACK_TARGET_SHA", err_et_cur)
                self.assertEqual(out_et_cur.strip(), "")

            for empty_cur in ("", "   "):
                rc_ec_pr, out_ec_pr, err_ec_pr = self._run_cli(
                    [
                        "--mode",
                        "print-rollback",
                        "--rollback-target-sha",
                        self.OLD_SHA,
                        "--current-sha",
                        empty_cur,
                    ]
                )
                self.assertEqual(rc_ec_pr, 2, (empty_cur, out_ec_pr, err_ec_pr))
                self.assertIn("INVALID_CURRENT_SHA", err_ec_pr)
                self.assertEqual(out_ec_pr.strip(), "")

                rc_ec_only, out_ec_only, err_ec_only = self._run_cli(
                    ["--mode", "print-rollback", "--current-sha", empty_cur]
                )
                self.assertEqual(rc_ec_only, 2, (empty_cur, out_ec_only, err_ec_only))
                self.assertIn("INVALID_ROLLBACK_TARGET_SHA", err_ec_only)
                self.assertIn("INVALID_CURRENT_SHA", err_ec_only)
                self.assertEqual(out_ec_only.strip(), "")

                rc_ec_rp, out_ec_rp, err_ec_rp = self._run_cli(
                    [*base_args, "--rollback-target-sha", self.OLD_SHA, "--current-sha", empty_cur]
                )
                self.assertEqual(rc_ec_rp, 2, (empty_cur, out_ec_rp, err_ec_rp))
                self.assertIn("INVALID_CURRENT_SHA", err_ec_rp)
                self.assertEqual(out_ec_rp.strip(), "")

            # 2. Target SHA equals current SHA (no-op rollback rejected in BOTH rollback-preflight and print-rollback)
            rc_eq, out_eq, err_eq = self._run_cli(
                [*base_args, "--rollback-target-sha", self.OLD_SHA, "--current-sha", self.OLD_SHA]
            )
            self.assertEqual(rc_eq, 2)
            self.assertIn("ROLLBACK_TARGET_EQUALS_CURRENT_SHA", err_eq)
            self.assertEqual(out_eq.strip(), "")

            rc_eq_pr, out_eq_pr, err_eq_pr = self._run_cli(
                [
                    "--mode",
                    "print-rollback",
                    "--rollback-target-sha",
                    self.OLD_SHA,
                    "--current-sha",
                    self.OLD_SHA,
                ]
            )
            self.assertEqual(rc_eq_pr, 2)
            self.assertIn("ROLLBACK_TARGET_EQUALS_CURRENT_SHA", err_eq_pr)
            self.assertEqual(out_eq_pr.strip(), "")

            # 3. Corrupted image archive SHA-256 mismatch
            archive = base / "corrupt.tar.gz"
            archive.write_bytes(b"actual-bytes")
            (base / "corrupt.tar.gz.sha256").write_text(f"{'0' * 64}  corrupt.tar.gz\n", encoding="utf-8")
            rc_sha, _o, err_sha = self._run_cli(
                [
                    *base_args,
                    "--rollback-target-sha",
                    self.OLD_SHA,
                    "--current-sha",
                    self.NEW_SHA,
                    "--image-archive",
                    str(archive),
                ]
            )
            self.assertEqual(rc_sha, 2)
            self.assertIn("ROLLBACK_ARCHIVE_SHA256_MISMATCH", err_sha)

            # 4. Contaminated synthetic volume (unexpected stray file under data/tte) rejected without deletion
            stray = synth_root / "data" / "tte" / "unexpected_external.csv"
            stray.write_text("patient_id\nREAL-001\n", encoding="utf-8")
            rc_contam, _o, err_contam = self._run_cli(
                [*base_args, "--rollback-target-sha", self.OLD_SHA, "--current-sha", self.NEW_SHA]
            )
            self.assertEqual(rc_contam, 2)
            self.assertIn("SYNTHETIC_VOLUME_CONTAMINATION", err_contam)
            self.assertTrue(stray.is_file())
            stray.unlink()

            # 5. print-rollback with bad target SHA exits 2
            rc_bad_pr, _o, err_bad_pr = self._run_cli(
                [
                    "--mode",
                    "print-rollback",
                    "--rollback-target-sha",
                    "not-a-sha",
                    "--current-sha",
                    self.NEW_SHA,
                ]
            )
            self.assertEqual(rc_bad_pr, 2)
            self.assertIn("INVALID_ROLLBACK_TARGET_SHA", err_bad_pr)

    def test_shell_injection_guard_on_bind_ip_and_baseline_metacharacters(self):
        """Round-1 Blocking 2: invalid --bind-ip rejected; shell metacharacters in --baseline safely quoted."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy_root = base / "legacy-preview"
            (legacy_root / "data").mkdir(parents=True)
            (legacy_root / "secrets").mkdir(parents=True)
            synth_root = base / "synth-preview-8614"
            (synth_root / "data" / "tte" / "sessions").mkdir(parents=True)
            (synth_root / "secrets").mkdir(parents=True)

            # 1. Malicious --bind-ip containing shell metacharacters rejected in preflight, rollback-preflight & print-rollback
            bad_bind_ips = (
                "127.0.0.1;touch /tmp/pwned",
                "127.0.0.1$(id)",
                "not-an-ip",
                "",
            )
            for bad_ip in bad_bind_ips:
                rc_rp, out_rp, err_rp = self._run_cli(
                    [
                        "--mode",
                        "rollback-preflight",
                        "--port",
                        "18614",
                        "--bind-ip",
                        bad_ip,
                        "--synth-root",
                        str(synth_root),
                        "--legacy-root",
                        str(legacy_root),
                        "--allowed-hosts",
                        "127.0.0.1:18614",
                        "--rollback-target-sha",
                        self.OLD_SHA,
                        "--current-sha",
                        self.NEW_SHA,
                    ]
                )
                self.assertEqual(rc_rp, 2, (bad_ip, err_rp))
                self.assertIn("INVALID_BIND_IP", err_rp)
                self.assertEqual(out_rp.strip(), "")

                rc_pr, out_pr, err_pr = self._run_cli(
                    [
                        "--mode",
                        "print-rollback",
                        "--bind-ip",
                        bad_ip,
                        "--rollback-target-sha",
                        self.OLD_SHA,
                        "--current-sha",
                        self.NEW_SHA,
                    ]
                )
                self.assertEqual(rc_pr, 2, (bad_ip, err_pr))
                self.assertIn("INVALID_BIND_IP", err_pr)
                self.assertEqual(out_pr.strip(), "")

            # 2. Baseline path containing semicolons and command substitution is safely single-quoted via shlex.join
            tricky_baseline = base / "base;touch /tmp/pwned;$(id).json"
            rc_ok, out_ok, err_ok = self._run_cli(
                [
                    "--mode",
                    "rollback-preflight",
                    "--port",
                    "18614",
                    "--bind-ip",
                    "127.0.0.1",
                    "--synth-root",
                    str(synth_root),
                    "--legacy-root",
                    str(legacy_root),
                    "--allowed-hosts",
                    "127.0.0.1:18614",
                    "--rollback-target-sha",
                    self.OLD_SHA,
                    "--current-sha",
                    self.NEW_SHA,
                    "--out-baseline",
                    str(tricky_baseline),
                ]
            )
            self.assertEqual(rc_ok, 0, err_ok)
            rp_payload = json.loads(out_ok)
            cmd = rp_payload["post_rollback_verify_command"]
            argv = rp_payload["post_rollback_verify_argv"]
            self.assertEqual(shlex.split(cmd), argv)
            self.assertIn(str(tricky_baseline), argv)
            # Single-quoted token guarantees shell treats metacharacters as literal filename
            self.assertIn(shlex.quote(str(tricky_baseline)), cmd)

            rc_pr_ok, out_pr_ok, err_pr_ok = self._run_cli(
                [
                    "--mode",
                    "print-rollback",
                    "--baseline",
                    str(tricky_baseline),
                    "--rollback-target-sha",
                    self.OLD_SHA,
                    "--current-sha",
                    self.NEW_SHA,
                ]
            )
            self.assertEqual(rc_pr_ok, 0, err_pr_ok)
            pr_payload = json.loads(out_pr_ok.strip().splitlines()[-1])
            self.assertEqual(shlex.split(pr_payload["post_rollback_verify_command"]), pr_payload["post_rollback_verify_argv"])
            self.assertIn(shlex.quote(str(tricky_baseline)), pr_payload["post_rollback_verify_command"])

            # 3. Newline injection in --baseline fails closed
            rc_nl, out_nl, err_nl = self._run_cli(
                ["--mode", "print-rollback", "--baseline", "/tmp/a\nrm -rf /"]
            )
            self.assertEqual(rc_nl, 2)
            self.assertIn("INVALID_BASELINE_PATH", err_nl)
            self.assertEqual(out_nl.strip(), "")

    def test_postcheck_verifies_version_sha_and_blocks_healthz_commit_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            legacy_root = base / "legacy-preview"
            (legacy_root / "data").mkdir(parents=True)
            (legacy_root / "secrets").mkdir(parents=True)
            synth_root = base / "synth-preview-8614"
            baseline = base / "baseline.json"

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                free_port = probe.getsockname()[1]

            rc_pre, _o, err_pre = self._run_cli(
                [
                    "--mode",
                    "preflight",
                    "--port",
                    str(free_port),
                    "--synth-root",
                    str(synth_root),
                    "--legacy-root",
                    str(legacy_root),
                    "--allowed-hosts",
                    f"127.0.0.1:{free_port}",
                    "--out-baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc_pre, 0, err_pre)

            state = {
                "leak_healthz": False,
                "code_commit": self.OLD_SHA,
                "tte_dependency_commit": self.OLD_SHA,
            }
            expected_auth = "Bearer " + "z" * 40

            class _Handler(BaseHTTPRequestHandler):
                def do_GET(self):  # noqa: N802
                    if self.path == "/healthz":
                        body = {
                            "status": "ok",
                            "service": "emulatrx-dualmode-tte-workbench",
                            "synthetic_instance_only": True,
                            "startup_purge_disabled": True,
                        }
                        if state["leak_healthz"]:
                            body["code_commit"] = state["code_commit"]
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps(body).encode("utf-8"))
                        return
                    if self.path == "/api/version":
                        if self.headers.get("Authorization") != expected_auth:
                            self.send_response(401)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(b'{"error":"authentication required"}')
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(
                            json.dumps(
                                {
                                    "code_commit": state["code_commit"],
                                    "tte_dependency_commit": state["tte_dependency_commit"],
                                }
                            ).encode("utf-8")
                        )
                        return
                    self.send_response(404)
                    self.end_headers()

                def log_message(self, format, *args):  # noqa: A002
                    return

            httpd = HTTPServer(("127.0.0.1", 0), _Handler)
            h_port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)

            # 1. Exact version match + clean /healthz -> PASS (exit 0)
            rc_ok, out_ok, err_ok = self._run_cli(
                [
                    "--mode",
                    "postcheck",
                    "--baseline",
                    str(baseline),
                    "--healthz-url",
                    f"http://127.0.0.1:{h_port}/healthz",
                    "--version-url",
                    f"http://127.0.0.1:{h_port}/api/version",
                    "--auth-header-env",
                    "TEST_AUTH_HDR",
                    "--expected-code-commit",
                    self.OLD_SHA,
                    "--expected-tte-dependency-commit",
                    self.OLD_SHA,
                ],
                env={"TEST_AUTH_HDR": expected_auth},
            )
            self.assertEqual(rc_ok, 0, err_ok)
            self.assertNotIn(expected_auth, out_ok)
            self.assertNotIn(expected_auth, err_ok)

            # 2. Mismatched expected SHA -> FAIL (exit 2, VERSION_COMMIT_MISMATCH)
            rc_mis, _o, err_mis = self._run_cli(
                [
                    "--mode",
                    "postcheck",
                    "--baseline",
                    str(baseline),
                    "--version-url",
                    f"http://127.0.0.1:{h_port}/api/version",
                    "--auth-header-env",
                    "TEST_AUTH_HDR",
                    "--expected-code-commit",
                    self.NEW_SHA,
                ],
                env={"TEST_AUTH_HDR": expected_auth},
            )
            self.assertEqual(rc_mis, 2)
            self.assertIn("VERSION_COMMIT_MISMATCH", err_mis)

            # 3. Missing auth header env -> FAIL (exit 2, 401)
            rc_unauth, _o, err_unauth = self._run_cli(
                [
                    "--mode",
                    "postcheck",
                    "--baseline",
                    str(baseline),
                    "--version-url",
                    f"http://127.0.0.1:{h_port}/api/version",
                    "--expected-code-commit",
                    self.OLD_SHA,
                ]
            )
            self.assertEqual(rc_unauth, 2)
            self.assertIn("VERSION_CHECK_FAILED", err_unauth)

            # 4. /healthz leaking code_commit -> FAIL (exit 2, HEALTHZ_COMMIT_LEAK)
            state["leak_healthz"] = True
            rc_leak, _o, err_leak = self._run_cli(
                [
                    "--mode",
                    "postcheck",
                    "--baseline",
                    str(baseline),
                    "--healthz-url",
                    f"http://127.0.0.1:{h_port}/healthz",
                ]
            )
            self.assertEqual(rc_leak, 2)
            self.assertIn("HEALTHZ_COMMIT_LEAK", err_leak)


if __name__ == "__main__":
    unittest.main()
