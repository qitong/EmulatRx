#!/usr/bin/env python3
"""Read-only preflight, postcheck, and rollback helper for isolated synthetic preview (:8614).

Guarantees zero mutations on legacy ``/opt/emulatrx-preview`` and never reads inside
any ``secrets/`` or cohort files. Exits ``0`` on pass and ``2`` on any isolation or
drift violation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
import urllib.error
import urllib.request

FORBIDDEN_PORTS = frozenset({8600, 8601, 8602})
ALWAYS_FORBIDDEN_LEGACY = Path("/opt/emulatrx-preview")
ROLLBACK_COMMAND = "docker compose -p emulatrx-synth-8614 -f compose.synthetic-isolated.yaml down --remove-orphans"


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
                st = os.stat(sp)
                synth_inodes.add((st.st_dev, st.st_ino))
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
                    lst = os.stat(lp)
                    if (lst.st_dev, lst.st_ino) in synth_inodes:
                        errors.append(f"synthetic path {synth_path} shares inode with legacy path {leg}")
                except OSError:
                    pass
    return errors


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
    legacy_root = args.legacy_root
    legacy_data_dir = args.legacy_data_dir or (legacy_root / "data")

    violations: list[str] = []
    port_err = _check_port_available(args.bind_ip, args.port)
    if port_err:
        violations.append(port_err)

    forb_legacy = [legacy_root, legacy_data_dir]
    if ALWAYS_FORBIDDEN_LEGACY not in forb_legacy:
        forb_legacy.append(ALWAYS_FORBIDDEN_LEGACY)
    violations.extend(_check_disjoint(synth_root, forb_legacy))
    violations.extend(_check_disjoint(synth_data_dir, forb_legacy))

    if synth_root != synth_data_dir and not (
        _expanded_paths(synth_root) & set(synth_data_dir.resolve(strict=False).parents)
        or synth_root in synth_data_dir.parents
    ):
        # Allow custom disjoint --synth-data-dir as long as it also passed legacy disjointness above.
        pass

    violations.extend(_check_allowed_hosts(args.allowed_hosts))
    violations.extend(_check_synth_data_blank(synth_data_dir))

    baseline_doc = {
        "schema": "emulatrx-synth-isolated-baseline-v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "port": args.port,
        "bind_ip": args.bind_ip,
        "synth_root": str(Path(os.path.abspath(os.path.expanduser(str(synth_root))))),
        "synth_data_dir": str(Path(os.path.abspath(os.path.expanduser(str(synth_data_dir))))),
        "legacy_snapshots": {
            "legacy_root": _lstat_snapshot(legacy_root),
            "legacy_data_dir": _lstat_snapshot(legacy_data_dir),
        },
    }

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
    if not isinstance(snaps, dict) or "legacy_root" not in snaps or "legacy_data_dir" not in snaps:
        violations.append("baseline JSON is missing legacy_snapshots.legacy_root / legacy_data_dir")
    else:
        for key in ("legacy_root", "legacy_data_dir"):
            expected = snaps[key]
            current = _lstat_snapshot(Path(expected["path"]))
            for field in ("exists", "is_symlink", "st_dev", "st_ino", "st_mtime_ns", "st_ctime_ns"):
                if current.get(field) != expected.get(field):
                    violations.append(
                        f"LEGACY_VOLUME_DRIFT on {key} ({expected['path']}): {field} changed from {expected.get(field)!r} to {current.get(field)!r}"
                    )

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
    parser.add_argument("--legacy-root", type=Path, default=Path("/opt/emulatrx-preview"))
    parser.add_argument("--legacy-data-dir", type=Path, default=None)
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
