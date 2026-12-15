#!/usr/bin/env python3
"""Read-only preflight, postcheck, and rollback helper for isolated synthetic preview (:8614).

Guarantees zero mutations on legacy ``/opt/emulatrx-preview`` and never opens or reads inside
any ``secrets/`` or cohort files (strict ``os.lstat`` metadata inspection only). Exits ``0``
on pass and ``2`` on any isolation, secret-source, or legacy volume drift violation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import stat
import sys
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from emulatrx_preview.isolation_guard import forbidden_legacy_roots
except Exception:  # pragma: no cover - standalone fallback with identical semantics
    def forbidden_legacy_roots(env: dict[str, str] | None = None) -> list[str]:
        src = env if env is not None else os.environ
        ordered: list[str] = ["/opt/emulatrx-preview"]
        extra = src.get("EMULATRX_FORBIDDEN_LEGACY_ROOTS", "")
        for item in extra.split(os.pathsep):
            cleaned = item.strip()
            if cleaned and cleaned not in ordered:
                ordered.append(cleaned)
        return ordered


FORBIDDEN_PORTS = frozenset({8600, 8601, 8602})
ALWAYS_FORBIDDEN_LEGACY = Path("/opt/emulatrx-preview")
ROLLBACK_COMMAND = "docker compose -p emulatrx-synth-8614 -f compose.synthetic-isolated.yaml down --remove-orphans"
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
    port_err = _check_port_available(args.bind_ip, args.port)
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


def _fetch_json_url(url: str) -> tuple[int, dict | None, str]:
    req = urllib.request.Request(url, method="GET")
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
    baseline_arg = str(args.baseline) if args.baseline else "/tmp/emulatrx-synth-8614-baseline.json"
    post_cmd = f"python3 scripts/preflight_synthetic_isolated_preview.py --mode postcheck --baseline {baseline_arg}"
    payload = {
        "mode": "print-rollback",
        "rollback_command": ROLLBACK_COMMAND,
        "post_rollback_verify_command": post_cmd,
    }
    print(f"# 1-command isolated container teardown (never touches /opt/emulatrx-preview):\n{ROLLBACK_COMMAND}")
    print(f"# Post-rollback zero-drift verification:\n{post_cmd}")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    positional_mode: str | None = None
    if raw_argv and raw_argv[0] in ("preflight", "postcheck", "print-rollback"):
        positional_mode = raw_argv.pop(0)

    parser = argparse.ArgumentParser(
        description="Read-only preflight, postcheck, and rollback tool for isolated synthetic preview (:8614)."
    )
    parser.add_argument(
        "--mode",
        choices=("preflight", "postcheck", "print-rollback"),
        default=positional_mode or "preflight",
        help="Execution mode: preflight, postcheck, or print-rollback",
    )
    parser.add_argument("--port", type=int, default=8614)
    parser.add_argument("--bind-ip", default="127.0.0.1")
    parser.add_argument("--synth-root", type=Path, default=Path("/opt/emulatrx-synth-preview-8614"))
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
    parser.add_argument("--out-baseline", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--healthz-url", default="")
    parser.add_argument("--gigatime-healthz-url", default="")

    args = parser.parse_args(raw_argv)
    if args.mode == "preflight":
        return run_preflight(args)
    if args.mode == "postcheck":
        return run_postcheck(args)
    return run_print_rollback(args)


if __name__ == "__main__":
    sys.exit(main())
