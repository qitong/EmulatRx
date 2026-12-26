#!/usr/bin/env python3
"""Read-only preflight, postcheck, and rollback helper for isolated synthetic preview (:8614).

Guarantees zero mutations on legacy ``/opt/emulatrx-preview`` and never opens or reads inside
any ``secrets/`` or cohort files (strict ``os.lstat`` metadata inspection only). Exits ``0``
on pass and ``2`` on any isolation, secret-source, or legacy volume drift violation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import socket
import stat
import sys
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from emulatrx_preview.isolation_guard import (
        DEFAULT_CONTAINER_DATA_DIR,
        DEFAULT_CONTAINER_RUNS_DIR,
        DEFAULT_OFFLINE_RCT_CATALOG,
        DEFAULT_SYNTH_ISOLATED_DATA_DIR,
        DEFAULT_SYNTH_ISOLATED_ROOT,
        DEFAULT_SYNTH_ISOLATED_SECRETS_DIR,
        forbidden_legacy_roots,
        verify_volume_blank_or_synthetic,
    )
except Exception:  # pragma: no cover - standalone fallback with identical semantics
    DEFAULT_SYNTH_ISOLATED_ROOT = "/opt/emulatrx-synth-preview-8614"
    DEFAULT_SYNTH_ISOLATED_DATA_DIR = "/opt/emulatrx-synth-preview-8614/data"
    DEFAULT_SYNTH_ISOLATED_SECRETS_DIR = "/opt/emulatrx-synth-preview-8614/secrets"
    DEFAULT_CONTAINER_DATA_DIR = "/data"
    DEFAULT_CONTAINER_RUNS_DIR = "/data/tte"
    DEFAULT_OFFLINE_RCT_CATALOG = "0"

    def forbidden_legacy_roots(env: dict[str, str] | None = None) -> list[str]:
        src = env if env is not None else os.environ
        ordered: list[str] = ["/opt/emulatrx-preview"]
        extra = src.get("EMULATRX_FORBIDDEN_LEGACY_ROOTS", "")
        for item in extra.split(os.pathsep):
            cleaned = item.strip()
            if cleaned and cleaned not in ordered:
                ordered.append(cleaned)
        return ordered

    verify_volume_blank_or_synthetic = None  # type: ignore[assignment]


FORBIDDEN_PORTS = frozenset({8600, 8601, 8602})
ALWAYS_FORBIDDEN_LEGACY = Path("/opt/emulatrx-preview")
ROLLBACK_COMMAND = "docker compose -p emulatrx-synth-8614 -f compose.synthetic-isolated.yaml down --remove-orphans"
_SHA40_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_SHA64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_PINNED_COMPOSE_IMAGE_RE = re.compile(r"\Aemulatrx-preview:\$\{EMULATRX_CODE_COMMIT:\?[^}]+\}\Z")
_OS_ROOT_ANCESTOR_SYMLINKS = frozenset({Path("/tmp"), Path("/var"), Path("/etc")})
_LEGACY_SECRET_FILENAMES = (
    "web_password",
    "mcp_token",
    "mcp_user_tokens.json",
    "llm_api_key",
)
_FORBIDDEN_SYNTH_SECRET_FILENAMES = (
    "mcp_user_tokens.json",
    "llm_api_key",
)
_SNAPSHOT_COMPARE_FIELDS = (
    "exists",
    "is_symlink",
    "st_dev",
    "st_ino",
    "st_mode",
    "st_mtime_ns",
    "st_ctime_ns",
)


def _expanded_paths(raw_path: Path) -> set[Path]:
    lexical = Path(os.path.abspath(os.path.expanduser(str(raw_path))))
    out: set[Path] = {lexical, lexical.resolve(strict=False)}
    parts = lexical.parts
    cursor = Path(parts[0])
    for idx in range(1, len(parts)):
        cursor = cursor / parts[idx]
        if os.path.islink(cursor):
            try:
                link_raw = os.readlink(cursor)
            except OSError:
                continue
            target = Path(os.path.abspath(os.path.join(str(cursor.parent), link_raw)))
            remainder = Path(*parts[idx + 1 :]) if idx + 1 < len(parts) else Path()
            mapped = target / remainder if remainder.parts else target
            out.add(mapped)
            out.add(mapped.resolve(strict=False))
    return out


def _overlaps(a: Path, b: Path) -> bool:
    return a == b or b in a.parents or a in b.parents


def _find_symlink_component(raw_path: Path) -> Path | None:
    """Return the first symlink component along ``raw_path`` (including dangling leaf symlinks)."""
    lexical = Path(os.path.abspath(os.path.expanduser(str(raw_path))))
    parts = lexical.parts
    if not parts:
        return None
    cursor = Path(parts[0])
    for idx in range(1, len(parts)):
        cursor = cursor / parts[idx]
        is_strict_ancestor = idx < len(parts) - 1
        if is_strict_ancestor and cursor in _OS_ROOT_ANCESTOR_SYMLINKS:
            continue
        if os.path.islink(cursor):
            return cursor
    return None


def _lstat_snapshot(target: Path) -> dict:
    expanded = Path(os.path.abspath(os.path.expanduser(str(target))))
    if not os.path.lexists(expanded):
        return {
            "path": str(expanded),
            "exists": False,
            "is_symlink": False,
            "st_dev": None,
            "st_ino": None,
            "st_mode": None,
            "st_mtime_ns": None,
            "st_ctime_ns": None,
        }
    st = os.lstat(expanded)
    return {
        "path": str(expanded),
        "exists": True,
        "is_symlink": os.path.islink(expanded),
        "st_dev": int(st.st_dev),
        "st_ino": int(st.st_ino),
        "st_mode": int(st.st_mode),
        "st_mtime_ns": int(st.st_mtime_ns),
        "st_ctime_ns": int(st.st_ctime_ns),
    }


def _collect_forbidden_legacy_paths(
    legacy_root: Path,
    legacy_data_dir: Path,
    legacy_secrets_dir: Path,
    *,
    env: dict[str, str] | None = None,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Build complete forbidden legacy path list and secrets-dir list sharing ``EMULATRX_FORBIDDEN_LEGACY_ROOTS``."""
    ordered_paths: list[Path] = []
    ordered_secrets_dirs: list[Path] = []
    extra_roots: list[Path] = []

    def _add_path(p: Path) -> None:
        if p not in ordered_paths:
            ordered_paths.append(p)

    def _add_sec(p: Path) -> None:
        if p not in ordered_secrets_dirs:
            ordered_secrets_dirs.append(p)

    for p in (legacy_root, legacy_data_dir, legacy_secrets_dir):
        _add_path(p)
    _add_sec(legacy_secrets_dir)

    for raw_root in forbidden_legacy_roots(env=env):
        rp = Path(raw_root)
        _add_path(rp)
        _add_path(rp / "data")
        _add_path(rp / "secrets")
        _add_sec(rp / "secrets")
        if rp != ALWAYS_FORBIDDEN_LEGACY and rp != legacy_root and rp not in extra_roots:
            extra_roots.append(rp)

    return ordered_paths, ordered_secrets_dirs, extra_roots


def _check_port_available(bind_ip: str, port: int) -> str | None:
    if port in FORBIDDEN_PORTS:
        return f"port {port} is in forbidden reserved set {sorted(FORBIDDEN_PORTS)}"
    if not (1024 <= port <= 65535):
        return f"port {port} must be an unprivileged TCP port in 1024..65535"

    connect_ip = "127.0.0.1" if bind_ip in ("", "0.0.0.0") else bind_ip
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_conn:
        probe_conn.settimeout(0.5)
        try:
            if probe_conn.connect_ex((connect_ip, port)) == 0:
                return f"port {port} is already accepting connections on {connect_ip}"
        except OSError:
            pass

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_bind:
        try:
            probe_bind.bind((bind_ip or "127.0.0.1", port))
        except OSError as exc:
            return f"port {port} cannot be bound on {bind_ip or '127.0.0.1'}: {exc}"
    return None


def _check_disjoint(synth_path: Path, legacy_paths: list[Path]) -> list[str]:
    errors: list[str] = []
    raw_expanded = Path(os.path.abspath(os.path.expanduser(str(synth_path))))
    if os.path.islink(raw_expanded):
        errors.append(f"synthetic target path {synth_path} must not be a symlink")

    synth_set = _expanded_paths(synth_path)
    synth_inodes: set[tuple[int, int]] = set()
    for sp in synth_set:
        if os.path.lexists(sp):
            try:
                lst = os.lstat(sp)
                synth_inodes.add((int(lst.st_dev), int(lst.st_ino)))
            except OSError:
                pass
            if os.path.exists(sp):
                try:
                    st = os.stat(sp)
                    synth_inodes.add((int(st.st_dev), int(st.st_ino)))
                except OSError:
                    pass

    for leg in legacy_paths:
        leg_set = _expanded_paths(leg)
        for sp in synth_set:
            for lp in leg_set:
                if _overlaps(sp, lp):
                    errors.append(f"synthetic path {synth_path} overlaps forbidden legacy path {leg}")
        for lp in leg_set:
            if os.path.lexists(lp):
                try:
                    llst = os.lstat(lp)
                    if (int(llst.st_dev), int(llst.st_ino)) in synth_inodes:
                        errors.append(f"synthetic path {synth_path} shares inode with legacy path {leg}")
                except OSError:
                    pass
                if os.path.exists(lp):
                    try:
                        lst = os.stat(lp)
                        if (int(lst.st_dev), int(lst.st_ino)) in synth_inodes:
                            errors.append(f"synthetic path {synth_path} shares inode with legacy path {leg}")
                    except OSError:
                        pass
    return errors


def _validate_synth_secrets(
    synth_secrets_dir: Path,
    forbidden_paths: list[Path],
    legacy_secrets_dirs: list[Path],
) -> list[str]:
    """Validate synthetic secret directory & files strictly via ``os.lstat`` metadata (never reads contents)."""
    errors: list[str] = []
    sec_dir = Path(os.path.abspath(os.path.expanduser(str(synth_secrets_dir))))
    web_pw = sec_dir / "web_password"
    mcp_tok = sec_dir / "mcp_token"

    # 1. Walk every ancestor/component and target secret path for symlinks (including broken symlinks).
    for target in (
        sec_dir,
        web_pw,
        mcp_tok,
        *(sec_dir / fname for fname in _FORBIDDEN_SYNTH_SECRET_FILENAMES),
    ):
        sym = _find_symlink_component(target)
        if sym is not None:
            errors.append(
                f"SECRET_PATH_SYMLINK: synthetic secret path {target} contains symlink component {sym}"
            )

    if os.path.lexists(sec_dir) and not os.path.islink(sec_dir):
        try:
            dir_st = os.lstat(sec_dir)
            if not stat.S_ISDIR(dir_st.st_mode):
                errors.append(f"SECRET_PATH_INVALID: synth_secrets_dir {sec_dir} exists and is not a directory")
            else:
                with os.scandir(sec_dir) as it:
                    for entry in it:
                        if entry.is_symlink():
                            errors.append(
                                f"SECRET_PATH_SYMLINK: entry {entry.path} inside synth_secrets_dir is a symlink"
                            )
        except OSError as exc:
            errors.append(f"SECRET_PATH_INVALID: unable to inspect synth_secrets_dir {sec_dir}: {exc}")

    # 2. Reject forbidden multi-tenant or LLM secret files inside synthetic secrets directory.
    for forb_name in _FORBIDDEN_SYNTH_SECRET_FILENAMES:
        forb_target = sec_dir / forb_name
        if os.path.lexists(forb_target):
            errors.append(
                f"FORBIDDEN_SYNTH_SECRET: {forb_target} must not exist in isolated synthetic secrets directory"
            )

    # 3. Lexical, symlink-expanded, and resolved ancestor/descendant overlap against all forbidden roots.
    for target in (sec_dir, web_pw, mcp_tok):
        t_set = _expanded_paths(target)
        for leg in forbidden_paths:
            l_set = _expanded_paths(leg)
            for tp in t_set:
                for lp in l_set:
                    if _overlaps(tp, lp):
                        errors.append(
                            f"SECRET_PATH_OVERLAP: synthetic secret path {target} overlaps forbidden legacy path {leg}"
                        )

    # 4. Metadata-only (st_dev, st_ino) hardlink/inode overlap check via os.lstat ONLY (zero file reads).
    legacy_inodes: dict[tuple[int, int], str] = {}
    for leg in forbidden_paths:
        for lp in _expanded_paths(leg):
            if os.path.lexists(lp):
                try:
                    lst = os.lstat(lp)
                    legacy_inodes.setdefault((int(lst.st_dev), int(lst.st_ino)), str(lp))
                except OSError:
                    pass

    for lsec in legacy_secrets_dirs:
        lsec_abs = Path(os.path.abspath(os.path.expanduser(str(lsec))))
        for sname in _LEGACY_SECRET_FILENAMES:
            cand = lsec_abs / sname
            if os.path.lexists(cand):
                try:
                    cst = os.lstat(cand)
                    legacy_inodes.setdefault((int(cst.st_dev), int(cst.st_ino)), str(cand))
                except OSError:
                    pass
                if os.path.islink(cand) and os.path.exists(cand):
                    try:
                        rst = os.stat(cand)
                        legacy_inodes.setdefault((int(rst.st_dev), int(rst.st_ino)), str(cand))
                    except OSError:
                        pass

    synth_candidates: list[Path] = [sec_dir, web_pw, mcp_tok]
    if os.path.lexists(sec_dir) and not os.path.islink(sec_dir):
        try:
            if stat.S_ISDIR(os.lstat(sec_dir).st_mode):
                with os.scandir(sec_dir) as it:
                    for entry in it:
                        ep = Path(entry.path)
                        if ep not in synth_candidates:
                            synth_candidates.append(ep)
        except OSError:
            pass

    seen_secret_file_inodes: dict[tuple[int, int], Path] = {}
    for cand in synth_candidates:
        if not os.path.lexists(cand):
            continue
        try:
            cst = os.lstat(cand)
        except OSError as exc:
            errors.append(f"SECRET_PATH_INVALID: failed lstat on {cand}: {exc}")
            continue
        if cand in (web_pw, mcp_tok) and not os.path.islink(cand) and not stat.S_ISREG(cst.st_mode):
            errors.append(f"SECRET_PATH_INVALID: secret path {cand} exists and is not a regular file")
        key = (int(cst.st_dev), int(cst.st_ino))
        if key in legacy_inodes:
            errors.append(
                f"SECRET_INODE_OVERLAP: synthetic secret path {cand} shares (st_dev, st_ino) with legacy path {legacy_inodes[key]}"
            )
        if cand in (web_pw, mcp_tok) and not os.path.islink(cand):
            prev = seen_secret_file_inodes.get(key)
            if prev is not None and prev != cand:
                errors.append(
                    f"SECRET_INODE_OVERLAP: synthetic secrets {prev} and {cand} must not share the same inode"
                )
            seen_secret_file_inodes[key] = cand

    # Deduplicate while preserving deterministic order.
    deduped: list[str] = []
    for err in errors:
        if err not in deduped:
            deduped.append(err)
    return deduped


def _check_allowed_hosts(raw_hosts: str) -> list[str]:
    entries = [item.strip() for item in (raw_hosts or "").split(",") if item.strip()]
    if not entries:
        return ["allowed_hosts must not be empty"]
    errors: list[str] = []
    for host in entries:
        low = host.lower()
        if "tte.medinc.cn" in low:
            errors.append(f"allowed_hosts entry {host!r} contains forbidden domain tte.medinc.cn")
        if low.endswith((":8600", ":8602")) or low in {"8600", "8602"}:
            errors.append(f"allowed_hosts entry {host!r} references forbidden port 8600/8602")
    return errors


def _validate_sha40(raw: str | None, *, field_name: str, error_code: str) -> tuple[str | None, str | None]:
    if not isinstance(raw, str):
        return None, f"{error_code}: {field_name} must be a 40-character lowercase hex commit SHA"
    cleaned = raw.strip()
    if not _SHA40_RE.fullmatch(cleaned):
        return None, f"{error_code}: {field_name} ({raw!r}) must be a 40-character lowercase hex commit SHA"
    return cleaned, None


def _validate_bind_ip(raw_ip: str | None) -> tuple[str | None, str | None]:
    if not isinstance(raw_ip, str) or not raw_ip.strip():
        return None, f"INVALID_BIND_IP: --bind-ip ({raw_ip!r}) must be a valid IPv4 or IPv6 address"
    cleaned = raw_ip.strip()
    if any(ch in cleaned for ch in ("\n", "\r", "\x00")):
        return None, f"INVALID_BIND_IP: --bind-ip ({raw_ip!r}) contains forbidden control characters"
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None, f"INVALID_BIND_IP: --bind-ip ({raw_ip!r}) is not a valid IP address"
    return str(addr), None


def _validate_baseline_arg(raw_baseline: Path | str | None, *, field_name: str = "--baseline") -> tuple[str | None, str | None]:
    text = str(raw_baseline) if raw_baseline is not None else "/tmp/emulatrx-synth-8614-baseline.json"
    if not text.strip():
        return None, f"INVALID_BASELINE_PATH: {field_name} must not be empty"
    if any(ch in text for ch in ("\n", "\r", "\x00")):
        return None, f"INVALID_BASELINE_PATH: {field_name} must not contain newline or NUL characters"
    return text, None


def _build_post_rollback_verify_argv(
    baseline_arg: str,
    *,
    bind_ip: str | None = None,
    port: int | None = None,
    target_sha: str | None = None,
) -> tuple[list[str], str]:
    argv = [
        "python3",
        "scripts/preflight_synthetic_isolated_preview.py",
        "--mode",
        "postcheck",
        "--baseline",
        baseline_arg,
    ]
    if target_sha is not None and bind_ip is not None and port is not None:
        url_host = f"[{bind_ip}]" if ":" in bind_ip else bind_ip
        argv.extend(
            [
                "--healthz-url",
                f"http://{url_host}:{port}/healthz",
                "--version-url",
                f"http://{url_host}:{port}/api/version",
                "--auth-header-env",
                "EMULATRX_POSTCHECK_AUTH_HEADER",
                "--expected-code-commit",
                target_sha,
            ]
        )
    return argv, shlex.join(argv)


def build_rollback_switch_command(target_sha: str, compose_filename: str = "compose.synthetic-isolated.yaml") -> str:
    return (
        f"EMULATRX_CODE_COMMIT={target_sha} "
        f"docker compose -p emulatrx-synth-8614 -f {shlex.quote(compose_filename)} "
        "up -d --no-build --pull never --force-recreate"
    )


def _strip_yaml_quotes(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        return cleaned[1:-1]
    return cleaned


def _parse_synthetic_compose_contract(compose_text: str) -> dict:
    """Parse key structural fields of ``compose.synthetic-isolated.yaml`` using stdlib only."""
    has_build = False
    image_ref: str | None = None
    pull_policy: str | None = None
    env_map: dict[str, str] = {}
    volumes: list[str] = []
    secret_files: dict[str, str] = {}

    top_section: str | None = None
    service_name: str | None = None
    service_subsection: str | None = None
    secret_name: str | None = None

    for raw_line in compose_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))

        if indent == 0:
            service_name = None
            service_subsection = None
            secret_name = None
            if stripped.endswith(":"):
                top_section = stripped[:-1].strip()
            else:
                top_section = None
            continue

        if top_section == "services":
            if indent == 2 and stripped.endswith(":"):
                service_name = stripped[:-1].strip()
                service_subsection = None
                continue
            if indent == 4 and (stripped == "build:" or stripped.startswith("build:")):
                has_build = True
            if service_name != "synth-preview":
                continue
            if indent == 4:
                service_subsection = None
                if stripped == "build:" or stripped.startswith("build:"):
                    has_build = True
                    service_subsection = "build"
                elif stripped.startswith("image:"):
                    image_ref = _strip_yaml_quotes(stripped.split(":", 1)[1])
                elif stripped.startswith("pull_policy:"):
                    pull_policy = _strip_yaml_quotes(stripped.split(":", 1)[1])
                elif stripped.endswith(":"):
                    service_subsection = stripped[:-1].strip()
                continue
            if indent >= 6:
                if service_subsection == "environment" and ":" in stripped:
                    k, v = stripped.split(":", 1)
                    env_map[k.strip()] = _strip_yaml_quotes(v)
                elif service_subsection == "volumes" and stripped.startswith("- "):
                    volumes.append(_strip_yaml_quotes(stripped[2:]))
        elif top_section == "secrets":
            if indent == 2 and stripped.endswith(":"):
                secret_name = stripped[:-1].strip()
                continue
            if indent == 4 and secret_name and stripped.startswith("file:"):
                secret_files[secret_name] = _strip_yaml_quotes(stripped.split(":", 1)[1])

    return {
        "has_build": has_build,
        "image": image_ref,
        "pull_policy": pull_policy,
        "environment": env_map,
        "volumes": volumes,
        "secret_files": secret_files,
    }


def check_immutable_compose_and_path_contract(
    compose_path: Path,
    dockerfile_path: Path | None = None,
    *,
    expected_synth_root: str = DEFAULT_SYNTH_ISOLATED_ROOT,
    expected_container_data_dir: str = DEFAULT_CONTAINER_DATA_DIR,
    expected_container_runs_dir: str = DEFAULT_CONTAINER_RUNS_DIR,
    expected_offline_catalog_default: str = DEFAULT_OFFLINE_RCT_CATALOG,
) -> list[str]:
    """Verify immutable compose (no ``build:``, pinned image) and default path consistency across compose/Dockerfile/preflight."""
    violations: list[str] = []
    if os.path.islink(compose_path) or not compose_path.is_file():
        return [f"COMPOSE_FILE_INVALID: compose file {compose_path} is missing or a symlink"]
    try:
        compose_text = compose_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return [f"COMPOSE_FILE_INVALID: failed to read {compose_path}: {exc}"]

    parsed = _parse_synthetic_compose_contract(compose_text)
    if parsed["has_build"]:
        violations.append(
            f"COMPOSE_IMPLICIT_BUILD_PROHIBITED: {compose_path} must not define a 'build:' section; deploy prebuilt immutable image only"
        )
    image_ref = parsed["image"] or ""
    if not _PINNED_COMPOSE_IMAGE_RE.fullmatch(image_ref):
        violations.append(
            f"COMPOSE_UNPINNED_IMAGE: {compose_path} image ({image_ref!r}) must pin emulatrx-preview:${{EMULATRX_CODE_COMMIT:?...}}"
        )
    if parsed["pull_policy"] != "never":
        violations.append(
            f"COMPOSE_PULL_POLICY_NOT_NEVER: {compose_path} must set pull_policy: never to consume local loaded artifact only"
        )

    expected_data_mount = f"{expected_synth_root.rstrip('/')}/data:{expected_container_data_dir}"
    if expected_data_mount not in parsed["volumes"]:
        violations.append(
            f"COMPOSE_PATH_MISMATCH: {compose_path} volumes {parsed['volumes']!r} must mount {expected_data_mount!r}"
        )

    expected_secrets = {
        "synth_web_password": f"{expected_synth_root.rstrip('/')}/secrets/web_password",
        "synth_mcp_token": f"{expected_synth_root.rstrip('/')}/secrets/mcp_token",
    }
    for sec_key, sec_path in expected_secrets.items():
        actual_sec = parsed["secret_files"].get(sec_key)
        if actual_sec != sec_path:
            violations.append(
                f"COMPOSE_PATH_MISMATCH: {compose_path} secret {sec_key!r} is {actual_sec!r}, expected {sec_path!r}"
            )

    env_map = parsed["environment"]
    compose_runs_dir = env_map.get("EMULATRX_RUNS_DIR")
    if compose_runs_dir != expected_container_runs_dir:
        violations.append(
            f"COMPOSE_PATH_MISMATCH: {compose_path} EMULATRX_RUNS_DIR is {compose_runs_dir!r}, expected {expected_container_runs_dir!r}"
        )

    expected_offline_expr = f"${{EMULATRX_OFFLINE_RCT_CATALOG:-{expected_offline_catalog_default}}}"
    actual_offline = env_map.get("EMULATRX_OFFLINE_RCT_CATALOG")
    if actual_offline != expected_offline_expr:
        violations.append(
            f"COMPOSE_PATH_MISMATCH: {compose_path} EMULATRX_OFFLINE_RCT_CATALOG is {actual_offline!r}, expected {expected_offline_expr!r}"
        )

    if dockerfile_path is not None:
        if os.path.islink(dockerfile_path) or not dockerfile_path.is_file():
            violations.append(f"DOCKERFILE_INVALID: {dockerfile_path} is missing or a symlink")
        else:
            try:
                docker_text = dockerfile_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                violations.append(f"DOCKERFILE_INVALID: failed to read {dockerfile_path}: {exc}")
            else:
                if f"EMULATRX_RUNS_DIR={expected_container_runs_dir}" not in docker_text:
                    violations.append(
                        f"DOCKERFILE_PATH_MISMATCH: {dockerfile_path} must define EMULATRX_RUNS_DIR={expected_container_runs_dir}"
                    )
                for required_token in (
                    "ARG CODE_COMMIT",
                    "ARG TTE_DEPENDENCY_COMMIT",
                    "EMULATRX_CODE_COMMIT=$CODE_COMMIT",
                    "EMULATRX_TTE_DEPENDENCY_COMMIT=$TTE_DEPENDENCY_COMMIT",
                ):
                    if required_token not in docker_text:
                        violations.append(
                            f"DOCKERFILE_COMMIT_CONTRACT_MISSING: {dockerfile_path} is missing {required_token!r}"
                        )
    return violations


def _check_rollback_port(port: int) -> str | None:
    if port in FORBIDDEN_PORTS:
        return f"port {port} is in forbidden reserved set {sorted(FORBIDDEN_PORTS)}"
    if not (1024 <= port <= 65535):
        return f"port {port} must be an unprivileged TCP port in 1024..65535"
    return None


def _check_synth_data_for_rollback(synth_data_dir: Path) -> list[str]:
    """Read-only verification of an existing synthetic data directory before old-SHA rollback switchover."""
    expanded = Path(os.path.abspath(os.path.expanduser(str(synth_data_dir))))
    if os.path.islink(expanded):
        return [f"synth_data_dir {synth_data_dir} must not be a symlink"]
    if not os.path.lexists(expanded):
        return []
    if not expanded.is_dir():
        return [f"synth_data_dir {synth_data_dir} exists and is not a directory"]

    try:
        entries = list(expanded.iterdir())
    except OSError as exc:
        return [f"unable to inspect synth_data_dir {synth_data_dir}: {exc}"]
    if not entries:
        return []

    if verify_volume_blank_or_synthetic is None:  # pragma: no cover - fallback without package
        return ["ROLLBACK_VOLUME_CHECK_UNAVAILABLE: isolation_guard.verify_volume_blank_or_synthetic unavailable"]

    tte_sub = expanded / "tte"
    if os.path.lexists(tte_sub):
        if os.path.islink(tte_sub) or not tte_sub.is_dir():
            return [f"SYNTHETIC_VOLUME_CONTAMINATION: {tte_sub} must be a regular directory"]
        extra_entries = [item.name for item in entries if item.name != "tte"]
        if extra_entries:
            return [
                f"SYNTHETIC_VOLUME_CONTAMINATION: unexpected sibling entries {sorted(extra_entries)} alongside 'tte' under {synth_data_dir}"
            ]
        target_runs = tte_sub
    else:
        target_runs = expanded

    try:
        verify_volume_blank_or_synthetic(target_runs)
    except RuntimeError as exc:
        return [str(exc)]
    return []


def _check_rollback_image_archive(
    archive_path: Path,
    sha256_file: Path | None,
    forbidden_paths: list[Path],
) -> list[str]:
    errors: list[str] = []
    expanded = Path(os.path.abspath(os.path.expanduser(str(archive_path))))
    if _find_symlink_component(expanded) is not None:
        errors.append(f"ROLLBACK_ARCHIVE_SYMLINK: image archive {archive_path} contains a symlink component")
    errors.extend(_check_disjoint(expanded, forbidden_paths))
    if not os.path.lexists(expanded) or os.path.islink(expanded) or not expanded.is_file():
        errors.append(f"ROLLBACK_ARCHIVE_INVALID: image archive {archive_path} does not exist or is not a regular file")
        return errors

    sidecar = sha256_file
    if sidecar is None:
        candidate = Path(str(expanded) + ".sha256")
        if os.path.lexists(candidate):
            sidecar = candidate

    if sidecar is not None:
        sidecar_exp = Path(os.path.abspath(os.path.expanduser(str(sidecar))))
        if _find_symlink_component(sidecar_exp) is not None:
            errors.append(f"ROLLBACK_ARCHIVE_SYMLINK: sha256 file {sidecar} contains a symlink component")
            return errors
        errors.extend(_check_disjoint(sidecar_exp, forbidden_paths))
        if not sidecar_exp.is_file():
            errors.append(f"ROLLBACK_ARCHIVE_INVALID: sha256 file {sidecar} does not exist or is not a regular file")
            return errors
        try:
            raw_line = sidecar_exp.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            expected_digest = raw_line.split()[0].lower()
        except (OSError, UnicodeError, IndexError) as exc:
            errors.append(f"ROLLBACK_ARCHIVE_INVALID: unable to read sha256 file {sidecar}: {exc}")
            return errors
        if not _SHA64_RE.fullmatch(expected_digest):
            errors.append(f"ROLLBACK_ARCHIVE_INVALID: sha256 file {sidecar} does not start with a 64-hex digest")
            return errors
        digest = hashlib.sha256()
        with expanded.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        actual_digest = digest.hexdigest()
        if actual_digest != expected_digest:
            errors.append(
                f"ROLLBACK_ARCHIVE_SHA256_MISMATCH: expected {expected_digest}, got {actual_digest}"
            )
    return errors


def _default_compose_and_dockerfile(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    compose_file = args.compose_file
    if compose_file is None:
        candidate = _REPO_ROOT / "compose.synthetic-isolated.yaml"
        if candidate.is_file():
            compose_file = candidate
    dockerfile = args.dockerfile
    if dockerfile is None:
        candidate_df = _REPO_ROOT / "Dockerfile.preview"
        if candidate_df.is_file():
            dockerfile = candidate_df
    return compose_file, dockerfile


def _check_synth_data_blank(synth_data_dir: Path) -> list[str]:
    expanded = Path(os.path.abspath(os.path.expanduser(str(synth_data_dir))))
    if os.path.islink(expanded):
        return [f"synth_data_dir {synth_data_dir} must not be a symlink"]
    if not os.path.lexists(expanded):
        return []
    if not expanded.is_dir():
        return [f"synth_data_dir {synth_data_dir} exists and is not a directory"]
    try:
        children = [item.name for item in expanded.iterdir()]
    except OSError as exc:
        return [f"unable to inspect synth_data_dir {synth_data_dir}: {exc}"]
    if children:
        return [
            f"synth_data_dir {synth_data_dir} must be completely empty for clean isolated bootstrap (found {len(children)} entries)"
        ]
    return []


def run_preflight(args: argparse.Namespace) -> int:
    synth_root = args.synth_root
    synth_data_dir = args.synth_data_dir or (synth_root / "data")
    synth_secrets_dir = args.synth_secrets_dir or (synth_root / "secrets")
    synth_audit_dir: Path | None = args.synth_audit_dir or (
        Path(os.environ["EMULATRX_AUDIT_DIR"]) if os.environ.get("EMULATRX_AUDIT_DIR", "").strip() else None
    )
    retention_lock_dir: Path | None = args.retention_lock_dir or (
        Path(os.environ["EMULATRX_RETENTION_LOCK_DIR"])
        if os.environ.get("EMULATRX_RETENTION_LOCK_DIR", "").strip()
        else None
    )
    legacy_root = args.legacy_root
    legacy_data_dir = args.legacy_data_dir or (legacy_root / "data")
    legacy_secrets_dir = args.legacy_secrets_dir or (legacy_root / "secrets")

    forb_legacy, legacy_sec_dirs, extra_roots = _collect_forbidden_legacy_paths(
        legacy_root,
        legacy_data_dir,
        legacy_secrets_dir,
    )

    # Capture aggregate directory lstat snapshots first (zero file reads, zero secret filenames).
    extra_snapshots: dict[str, dict] = {}
    for er in extra_roots:
        er_key = str(Path(os.path.abspath(os.path.expanduser(str(er)))))
        extra_snapshots[er_key] = _lstat_snapshot(er)
        extra_snapshots[f"{er_key}/data"] = _lstat_snapshot(er / "data")
        extra_snapshots[f"{er_key}/secrets"] = _lstat_snapshot(er / "secrets")

    baseline_doc = {
        "schema": "emulatrx-synth-isolated-baseline-v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "port": args.port,
        "bind_ip": args.bind_ip,
        "synth_root": str(Path(os.path.abspath(os.path.expanduser(str(synth_root))))),
        "synth_data_dir": str(Path(os.path.abspath(os.path.expanduser(str(synth_data_dir))))),
        "synth_secrets_dir": str(Path(os.path.abspath(os.path.expanduser(str(synth_secrets_dir))))),
        "legacy_snapshots": {
            "legacy_root": _lstat_snapshot(legacy_root),
            "legacy_data_dir": _lstat_snapshot(legacy_data_dir),
            "legacy_secrets_dir": _lstat_snapshot(legacy_secrets_dir),
            "extra_forbidden_roots": extra_snapshots,
        },
    }

    violations: list[str] = []
    valid_bind_ip, bind_ip_err = _validate_bind_ip(args.bind_ip)
    if bind_ip_err:
        violations.append(bind_ip_err)
    else:
        assert valid_bind_ip is not None
        baseline_doc["bind_ip"] = valid_bind_ip
        port_err = _check_port_available(valid_bind_ip, args.port)
        if port_err:
            violations.append(port_err)

    violations.extend(_check_disjoint(synth_root, forb_legacy))
    violations.extend(_check_disjoint(synth_data_dir, forb_legacy))
    if synth_audit_dir is not None:
        if _find_symlink_component(synth_audit_dir) is not None:
            violations.append(f"synth_audit_dir {synth_audit_dir} must not contain symlink components")
        violations.extend(_check_disjoint(synth_audit_dir, forb_legacy))
    if retention_lock_dir is not None:
        if _find_symlink_component(retention_lock_dir) is not None:
            violations.append(f"retention_lock_dir {retention_lock_dir} must not contain symlink components")
        violations.extend(_check_disjoint(retention_lock_dir, forb_legacy))
        for lp in _expanded_paths(retention_lock_dir):
            for dp in _expanded_paths(synth_data_dir):
                if _overlaps(lp, dp):
                    violations.append(
                        f"retention_lock_dir {retention_lock_dir} must lie strictly outside synth_data_dir {synth_data_dir}"
                    )
    violations.extend(_validate_synth_secrets(synth_secrets_dir, forb_legacy, legacy_sec_dirs))
    violations.extend(_check_allowed_hosts(args.allowed_hosts))
    violations.extend(_check_synth_data_blank(synth_data_dir))
    compose_file, dockerfile = _default_compose_and_dockerfile(args)
    if compose_file is not None:
        violations.extend(check_immutable_compose_and_path_contract(compose_file, dockerfile))

    if violations:
        payload = {
            "mode": "preflight",
            "status": "blocked",
            "violations": violations,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    if args.out_baseline is not None:
        out_path = Path(args.out_baseline).expanduser()
        if _check_disjoint(out_path, forb_legacy):
            print(
                json.dumps(
                    {
                        "mode": "preflight",
                        "status": "blocked",
                        "violations": [f"out_baseline {out_path} overlaps forbidden legacy root"],
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 2
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(baseline_doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "mode": "preflight",
                "status": "passed",
                "violations": [],
                "baseline": baseline_doc,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def run_rollback_preflight(args: argparse.Namespace) -> int:
    """Read-only preflight before rolling ``:8614`` back to a previously tested 40-hex commit SHA."""
    synth_root = args.synth_root
    synth_data_dir = args.synth_data_dir or (synth_root / "data")
    synth_secrets_dir = args.synth_secrets_dir or (synth_root / "secrets")
    synth_audit_dir: Path | None = args.synth_audit_dir or (
        Path(os.environ["EMULATRX_AUDIT_DIR"]) if os.environ.get("EMULATRX_AUDIT_DIR", "").strip() else None
    )
    retention_lock_dir: Path | None = args.retention_lock_dir or (
        Path(os.environ["EMULATRX_RETENTION_LOCK_DIR"])
        if os.environ.get("EMULATRX_RETENTION_LOCK_DIR", "").strip()
        else None
    )
    legacy_root = args.legacy_root
    legacy_data_dir = args.legacy_data_dir or (legacy_root / "data")
    legacy_secrets_dir = args.legacy_secrets_dir or (legacy_root / "secrets")

    forb_legacy, legacy_sec_dirs, extra_roots = _collect_forbidden_legacy_paths(
        legacy_root,
        legacy_data_dir,
        legacy_secrets_dir,
    )

    extra_snapshots: dict[str, dict] = {}
    for er in extra_roots:
        er_key = str(Path(os.path.abspath(os.path.expanduser(str(er)))))
        extra_snapshots[er_key] = _lstat_snapshot(er)
        extra_snapshots[f"{er_key}/data"] = _lstat_snapshot(er / "data")
        extra_snapshots[f"{er_key}/secrets"] = _lstat_snapshot(er / "secrets")

    violations: list[str] = []
    target_sha, target_err = _validate_sha40(
        args.rollback_target_sha,
        field_name="--rollback-target-sha",
        error_code="INVALID_ROLLBACK_TARGET_SHA",
    )
    if target_err:
        violations.append(target_err)

    current_sha: str | None = None
    if args.current_sha is None or str(args.current_sha).strip() == "":
        violations.append(
            "MISSING_CURRENT_SHA: --current-sha is required for rollback-preflight to prevent same-SHA no-op rollback"
        )
    else:
        current_sha, cur_err = _validate_sha40(
            args.current_sha,
            field_name="--current-sha",
            error_code="INVALID_CURRENT_SHA",
        )
        if cur_err:
            violations.append(cur_err)
        elif target_sha is not None and current_sha == target_sha:
            violations.append(
                f"ROLLBACK_TARGET_EQUALS_CURRENT_SHA: rollback target {target_sha} matches current SHA"
            )

    valid_bind_ip, bind_ip_err = _validate_bind_ip(args.bind_ip)
    if bind_ip_err:
        violations.append(bind_ip_err)

    baseline_arg, baseline_err = _validate_baseline_arg(args.out_baseline, field_name="--out-baseline")
    if baseline_err:
        violations.append(baseline_err)

    port_err = _check_rollback_port(args.port)
    if port_err:
        violations.append(port_err)

    violations.extend(_check_disjoint(synth_root, forb_legacy))
    violations.extend(_check_disjoint(synth_data_dir, forb_legacy))
    if synth_audit_dir is not None:
        if _find_symlink_component(synth_audit_dir) is not None:
            violations.append(f"synth_audit_dir {synth_audit_dir} must not contain symlink components")
        violations.extend(_check_disjoint(synth_audit_dir, forb_legacy))
    if retention_lock_dir is not None:
        if _find_symlink_component(retention_lock_dir) is not None:
            violations.append(f"retention_lock_dir {retention_lock_dir} must not contain symlink components")
        violations.extend(_check_disjoint(retention_lock_dir, forb_legacy))
        for lp in _expanded_paths(retention_lock_dir):
            for dp in _expanded_paths(synth_data_dir):
                if _overlaps(lp, dp):
                    violations.append(
                        f"retention_lock_dir {retention_lock_dir} must lie strictly outside synth_data_dir {synth_data_dir}"
                    )
    violations.extend(_validate_synth_secrets(synth_secrets_dir, forb_legacy, legacy_sec_dirs))
    violations.extend(_check_allowed_hosts(args.allowed_hosts))
    violations.extend(_check_synth_data_for_rollback(synth_data_dir))

    compose_file, dockerfile = _default_compose_and_dockerfile(args)
    if compose_file is None:
        violations.append("COMPOSE_FILE_INVALID: compose.synthetic-isolated.yaml was not found")
    else:
        violations.extend(check_immutable_compose_and_path_contract(compose_file, dockerfile))

    if args.image_archive is not None:
        violations.extend(_check_rollback_image_archive(args.image_archive, args.image_sha256_file, forb_legacy))

    if violations:
        print(
            json.dumps(
                {"mode": "rollback-preflight", "status": "blocked", "violations": violations},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    assert target_sha is not None
    assert current_sha is not None
    assert valid_bind_ip is not None
    assert baseline_arg is not None
    baseline_doc = {
        "schema": "emulatrx-synth-isolated-baseline-v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "port": args.port,
        "bind_ip": valid_bind_ip,
        "rollback_target_sha": target_sha,
        "current_sha": current_sha,
        "synth_root": str(Path(os.path.abspath(os.path.expanduser(str(synth_root))))),
        "synth_data_dir": str(Path(os.path.abspath(os.path.expanduser(str(synth_data_dir))))),
        "synth_secrets_dir": str(Path(os.path.abspath(os.path.expanduser(str(synth_secrets_dir))))),
        "legacy_snapshots": {
            "legacy_root": _lstat_snapshot(legacy_root),
            "legacy_data_dir": _lstat_snapshot(legacy_data_dir),
            "legacy_secrets_dir": _lstat_snapshot(legacy_secrets_dir),
            "extra_forbidden_roots": extra_snapshots,
        },
    }

    if args.out_baseline is not None:
        out_path = Path(args.out_baseline).expanduser()
        if _check_disjoint(out_path, forb_legacy):
            print(
                json.dumps(
                    {
                        "mode": "rollback-preflight",
                        "status": "blocked",
                        "violations": [f"out_baseline {out_path} overlaps forbidden legacy root"],
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 2
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(baseline_doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    post_verify_argv, post_verify_cmd = _build_post_rollback_verify_argv(
        baseline_arg,
        bind_ip=valid_bind_ip,
        port=args.port,
        target_sha=target_sha,
    )
    print(
        json.dumps(
            {
                "mode": "rollback-preflight",
                "status": "passed",
                "violations": [],
                "current_sha": current_sha,
                "rollback_target_sha": target_sha,
                "rollback_image_ref": f"emulatrx-preview:{target_sha}",
                "rollback_switch_command": build_rollback_switch_command(target_sha),
                "rollback_command": ROLLBACK_COMMAND,
                "post_rollback_verify_command": post_verify_cmd,
                "post_rollback_verify_argv": post_verify_argv,
                "baseline": baseline_doc,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _fetch_json_url(url: str, *, headers: dict[str, str] | None = None) -> tuple[int, dict | None, str]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode("utf-8")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            return resp.status, (parsed if isinstance(parsed, dict) else None), raw
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, None, body
    except Exception as exc:
        return 0, None, str(exc)


def run_postcheck(args: argparse.Namespace) -> int:
    if args.baseline is None:
        print(
            json.dumps(
                {"mode": "postcheck", "status": "blocked", "violations": ["--baseline is required for postcheck"]},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    try:
        baseline = json.loads(Path(args.baseline).expanduser().read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(
            json.dumps(
                {"mode": "postcheck", "status": "blocked", "violations": [f"failed to read baseline JSON: {exc}"]},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    violations: list[str] = []
    snaps = baseline.get("legacy_snapshots") if isinstance(baseline, dict) else None
    required_snap_keys = ("legacy_root", "legacy_data_dir", "legacy_secrets_dir")
    if not isinstance(snaps, dict) or any(k not in snaps for k in required_snap_keys):
        violations.append(
            "baseline JSON is missing legacy_snapshots.legacy_root / legacy_data_dir / legacy_secrets_dir"
        )
    else:
        for key in required_snap_keys:
            expected = snaps[key]
            current = _lstat_snapshot(Path(expected["path"]))
            for field in _SNAPSHOT_COMPARE_FIELDS:
                if current.get(field) != expected.get(field):
                    violations.append(
                        f"LEGACY_VOLUME_DRIFT on {key} ({expected['path']}): {field} changed from {expected.get(field)!r} to {current.get(field)!r}"
                    )
        extra_snaps = snaps.get("extra_forbidden_roots")
        if isinstance(extra_snaps, dict):
            for extra_key, expected in sorted(extra_snaps.items()):
                if not isinstance(expected, dict) or "path" not in expected:
                    continue
                current = _lstat_snapshot(Path(expected["path"]))
                for field in _SNAPSHOT_COMPARE_FIELDS:
                    if current.get(field) != expected.get(field):
                        violations.append(
                            f"LEGACY_VOLUME_DRIFT on extra_forbidden_root {extra_key}: {field} changed from {expected.get(field)!r} to {current.get(field)!r}"
                        )

        base_legacy_root = Path(snaps["legacy_root"]["path"])
        base_legacy_data = Path(snaps["legacy_data_dir"]["path"])
        base_legacy_secrets = Path(snaps["legacy_secrets_dir"]["path"])
        forb_legacy, legacy_sec_dirs, _extra = _collect_forbidden_legacy_paths(
            base_legacy_root,
            base_legacy_data,
            base_legacy_secrets,
        )

        synth_root_post = (
            Path(baseline["synth_root"])
            if isinstance(baseline, dict) and isinstance(baseline.get("synth_root"), str)
            else args.synth_root
        )
        synth_data_post = args.synth_data_dir or (
            Path(baseline["synth_data_dir"])
            if isinstance(baseline, dict) and isinstance(baseline.get("synth_data_dir"), str)
            else (synth_root_post / "data")
        )
        synth_secrets_post = args.synth_secrets_dir or (
            Path(baseline["synth_secrets_dir"])
            if isinstance(baseline, dict) and isinstance(baseline.get("synth_secrets_dir"), str)
            else (synth_root_post / "secrets")
        )

        violations.extend(_check_disjoint(synth_root_post, forb_legacy))
        violations.extend(_check_disjoint(synth_data_post, forb_legacy))
        violations.extend(_validate_synth_secrets(synth_secrets_post, forb_legacy, legacy_sec_dirs))

    if args.healthz_url:
        code, body_json, raw_txt = _fetch_json_url(args.healthz_url)
        if code != 200 or not isinstance(body_json, dict):
            violations.append(f"synthetic healthz {args.healthz_url} returned status {code}: {raw_txt[:200]}")
        else:
            if body_json.get("status") != "ok":
                violations.append(f"synthetic healthz status is {body_json.get('status')!r}, expected 'ok'")
            if body_json.get("synthetic_instance_only") is not True:
                violations.append("synthetic healthz did not report synthetic_instance_only=true")
            if body_json.get("startup_purge_disabled") is not True:
                violations.append("synthetic healthz did not report startup_purge_disabled=true")
            for forbidden_key in ("code_commit", "tte_dependency_commit"):
                if forbidden_key in body_json:
                    violations.append(
                        f"HEALTHZ_COMMIT_LEAK: unauthenticated healthz must not expose {forbidden_key!r}"
                    )

    if (args.expected_code_commit or args.expected_tte_dependency_commit) and not args.version_url:
        violations.append(
            "VERSION_URL_REQUIRED: --version-url is required when --expected-code-commit or --expected-tte-dependency-commit is set"
        )

    if args.version_url:
        req_headers: dict[str, str] = {}
        if args.auth_header_env:
            auth_val = os.environ.get(args.auth_header_env, "").strip()
            if not auth_val:
                violations.append(
                    f"MISSING_AUTH_HEADER_ENV: environment variable {args.auth_header_env!r} is unset or empty"
                )
            else:
                req_headers["Authorization"] = auth_val
        vcode, vjson, vtxt = _fetch_json_url(args.version_url, headers=req_headers)
        if vcode != 200 or not isinstance(vjson, dict):
            violations.append(f"VERSION_CHECK_FAILED: {args.version_url} returned status {vcode}: {vtxt[:200]}")
        else:
            if args.expected_code_commit:
                exp_code, err_code = _validate_sha40(
                    args.expected_code_commit,
                    field_name="--expected-code-commit",
                    error_code="INVALID_EXPECTED_COMMIT",
                )
                if err_code:
                    violations.append(err_code)
                elif vjson.get("code_commit") != exp_code:
                    violations.append(
                        f"VERSION_COMMIT_MISMATCH: code_commit is {vjson.get('code_commit')!r}, expected {exp_code!r}"
                    )
            if args.expected_tte_dependency_commit:
                exp_dep, err_dep = _validate_sha40(
                    args.expected_tte_dependency_commit,
                    field_name="--expected-tte-dependency-commit",
                    error_code="INVALID_EXPECTED_COMMIT",
                )
                if err_dep:
                    violations.append(err_dep)
                elif vjson.get("tte_dependency_commit") != exp_dep:
                    violations.append(
                        f"VERSION_COMMIT_MISMATCH: tte_dependency_commit is {vjson.get('tte_dependency_commit')!r}, expected {exp_dep!r}"
                    )

    if args.gigatime_healthz_url:
        gcode, _gjson, gtxt = _fetch_json_url(args.gigatime_healthz_url)
        if gcode != 200:
            violations.append(f"GigaTIME healthz {args.gigatime_healthz_url} returned status {gcode}: {gtxt[:200]}")

    if violations:
        print(
            json.dumps({"mode": "postcheck", "status": "blocked", "violations": violations}, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        return 2

    print(
        json.dumps(
            {"mode": "postcheck", "status": "passed", "violations": [], "zero_legacy_drift": True},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def run_print_rollback(args: argparse.Namespace) -> int:
    violations: list[str] = []
    baseline_arg, baseline_err = _validate_baseline_arg(args.baseline, field_name="--baseline")
    if baseline_err:
        violations.append(baseline_err)

    valid_bind_ip, bind_ip_err = _validate_bind_ip(args.bind_ip)
    if bind_ip_err:
        violations.append(bind_ip_err)

    wants_target_switch = args.rollback_target_sha is not None and str(args.rollback_target_sha).strip() != ""
    target_sha: str | None = None
    current_sha: str | None = None
    if wants_target_switch:
        target_sha, err = _validate_sha40(
            args.rollback_target_sha,
            field_name="--rollback-target-sha",
            error_code="INVALID_ROLLBACK_TARGET_SHA",
        )
        if err:
            violations.append(err)
        if args.current_sha is None or str(args.current_sha).strip() == "":
            violations.append(
                "MISSING_CURRENT_SHA: --current-sha is required when --rollback-target-sha is specified"
            )
        else:
            current_sha, cur_err = _validate_sha40(
                args.current_sha,
                field_name="--current-sha",
                error_code="INVALID_CURRENT_SHA",
            )
            if cur_err:
                violations.append(cur_err)
            elif target_sha is not None and current_sha == target_sha:
                violations.append(
                    f"ROLLBACK_TARGET_EQUALS_CURRENT_SHA: rollback target {target_sha} matches current SHA"
                )
        port_err = _check_rollback_port(args.port)
        if port_err:
            violations.append(port_err)

    if violations:
        print(
            json.dumps({"mode": "print-rollback", "status": "blocked", "violations": violations}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2

    assert baseline_arg is not None
    assert valid_bind_ip is not None
    if wants_target_switch:
        assert target_sha is not None
        assert current_sha is not None
        post_argv, post_cmd = _build_post_rollback_verify_argv(
            baseline_arg,
            bind_ip=valid_bind_ip,
            port=args.port,
            target_sha=target_sha,
        )
        switch_cmd = build_rollback_switch_command(target_sha)
        payload: dict[str, object] = {
            "mode": "print-rollback",
            "current_sha": current_sha,
            "rollback_target_sha": target_sha,
            "rollback_switch_command": switch_cmd,
            "rollback_command": ROLLBACK_COMMAND,
            "post_rollback_verify_command": post_cmd,
            "post_rollback_verify_argv": post_argv,
        }
        print(f"# 1-command immutable old-SHA rollback switch (zero rebuild, never touches /opt/emulatrx-preview):\n{switch_cmd}")
    else:
        post_argv, post_cmd = _build_post_rollback_verify_argv(baseline_arg)
        payload = {
            "mode": "print-rollback",
            "rollback_command": ROLLBACK_COMMAND,
            "post_rollback_verify_command": post_cmd,
            "post_rollback_verify_argv": post_argv,
        }
    print(f"# 1-command isolated container teardown (never touches /opt/emulatrx-preview):\n{ROLLBACK_COMMAND}")
    print(f"# Post-rollback zero-drift verification:\n{payload['post_rollback_verify_command']}")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    positional_mode: str | None = None
    if raw_argv and raw_argv[0] in ("preflight", "rollback-preflight", "postcheck", "print-rollback"):
        positional_mode = raw_argv.pop(0)

    parser = argparse.ArgumentParser(
        description="Read-only preflight, rollback-preflight, postcheck, and rollback tool for isolated synthetic preview (:8614)."
    )
    parser.add_argument(
        "--mode",
        choices=("preflight", "rollback-preflight", "postcheck", "print-rollback"),
        default=positional_mode or "preflight",
        help="Execution mode: preflight, rollback-preflight, postcheck, or print-rollback",
    )
    parser.add_argument("--port", type=int, default=8614)
    parser.add_argument("--bind-ip", default="127.0.0.1")
    parser.add_argument("--synth-root", type=Path, default=Path(DEFAULT_SYNTH_ISOLATED_ROOT))
    parser.add_argument("--synth-data-dir", type=Path, default=None)
    parser.add_argument("--synth-secrets-dir", type=Path, default=None)
    parser.add_argument("--synth-audit-dir", type=Path, default=None)
    parser.add_argument("--retention-lock-dir", type=Path, default=None)
    parser.add_argument("--legacy-root", type=Path, default=Path("/opt/emulatrx-preview"))
    parser.add_argument("--legacy-data-dir", type=Path, default=None)
    parser.add_argument("--legacy-secrets-dir", type=Path, default=None)
    parser.add_argument(
        "--allowed-hosts",
        default=os.environ.get("EMULATRX_SYNTH_ALLOWED_HOSTS", "127.0.0.1:8614"),
    )
    parser.add_argument("--compose-file", type=Path, default=None)
    parser.add_argument("--dockerfile", type=Path, default=None)
    parser.add_argument("--rollback-target-sha", default=None)
    parser.add_argument("--current-sha", default=None)
    parser.add_argument("--image-archive", type=Path, default=None)
    parser.add_argument("--image-sha256-file", type=Path, default=None)
    parser.add_argument("--out-baseline", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--healthz-url", default="")
    parser.add_argument("--version-url", default="")
    parser.add_argument("--expected-code-commit", default="")
    parser.add_argument("--expected-tte-dependency-commit", default="")
    parser.add_argument("--auth-header-env", default="")
    parser.add_argument("--gigatime-healthz-url", default="")

    args = parser.parse_args(raw_argv)
    if args.mode == "preflight":
        return run_preflight(args)
    if args.mode == "rollback-preflight":
        return run_rollback_preflight(args)
    if args.mode == "postcheck":
        return run_postcheck(args)
    return run_print_rollback(args)


if __name__ == "__main__":
    sys.exit(main())
