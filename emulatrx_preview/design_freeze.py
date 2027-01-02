"""Tenant-locked, append-only synthetic design freeze service.

The preflight is diagnostic only. A separate explicit human confirmation creates a
server-owned immutable version before any effect runner can be launched here.
"""

from __future__ import annotations

import hashlib
import csv
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from emulatrx_tte import diagnose_cohort, generate_synthetic_cohort
from emulatrx_tte._common import ContractError, json_bytes
from emulatrx_tte.ccw import generate_synthetic_ccw_cohort
from emulatrx_tte.ccw_preflight import diagnose_ccw_preflight
from emulatrx_tte.design_freeze import field_diff, frozen_digest, sha256_json, validate_design

from .tte_screen import screen_cohort


_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def _finite_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    return value


def _private_dir(path: Path) -> None:
    if path.is_symlink():
        raise ContractError("DESIGN_STORE_INVALID", "design store contains a symlink")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _write_once(path: Path, value: dict) -> None:
    """Create one immutable 0600 JSON file; caller holds the tenant dual lock."""
    if path.exists() or path.is_symlink():
        raise ContractError("DESIGN_VERSION_EXISTS", "immutable design receipt already exists")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ContractError("DESIGN_RECEIPT_NOT_FOUND", "design receipt is unavailable")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError("DESIGN_STORE_INVALID", "design receipt is invalid") from exc
    if not isinstance(obj, dict):
        raise ContractError("DESIGN_STORE_INVALID", "design receipt must be an object")
    return obj


def _store_root(runner, ns: str) -> Path:
    path = runner.root / "_design_freeze" / ns
    _private_dir(path)
    runner._assert_contained(path)
    return path


def _preflight_static(normalized: dict, *, seed: int, cases: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="emulatrx-design-preflight-") as tmp:
        work = Path(tmp)
        proto = work / "protocol.json"
        proto.write_bytes(json_bytes(normalized))
        generate_synthetic_cohort(proto, seed=seed, cases=cases, out_dir=work / "cohort")
        if normalized.get("attrition_audit"):
            from emulatrx_tte.attrition_audit import audit_rows
            with (work / "cohort" / "cohort.csv").open(encoding="utf-8", newline="") as stream:
                audit = audit_rows(normalized, list(csv.DictReader(stream)))
            if audit["gate_status"] == "blocked":
                return {"gate_status": "blocked", "gate_failures": audit["gate_reasons"],
                        "eligible_rows": sum(audit["retained_by_arm"].values()),
                        "arm_counts": audit["retained_by_arm"], "attrition_audit_gate_reasons": audit["gate_reasons"]}
        screening = screen_cohort(normalized, work / "cohort" / "cohort.csv", work / "screen")
        if screening["eligible_rows"] == 0 or any(n == 0 for n in screening["arm_counts"].values()):
            return {"gate_status": "blocked", "gate_failures": [{"code": "ZERO_RISK_SET"}],
                    "eligible_rows": screening["eligible_rows"], "arm_counts": screening["arm_counts"]}
        diagnostic, code = diagnose_cohort(
            proto, work / "screen" / "eligible_cohort.csv", weight_method="overlap", out_dir=work / "diagnostics"
        )
        return {"gate_status": "passed" if code == 0 else "blocked",
                "gate_failures": diagnostic.get("gate_failures") or [],
                "eligible_rows": screening["eligible_rows"], "arm_counts": screening["arm_counts"],
                "ess_diagnostics": diagnostic.get("ess_diagnostics"),
                "max_abs_smd_weighted": diagnostic.get("max_abs_smd_weighted")}


def _preflight_ccw(normalized: dict, *, seed: int, cases: int) -> dict:
    generated = generate_synthetic_ccw_cohort(normalized, seed=seed, n_cases=cases, out_dir=None)
    result, code = diagnose_ccw_preflight(
        normalized, generated["cohort_df"], generated["person_period_df"],
    )
    diag = result["diagnostics"]
    return {"gate_status": "passed" if code == 0 else "blocked",
            "gate_failures": result["gate_failures"],
            "eligible_rows": result["attrition"]["total_subjects"],
            "ess_diagnostics": diag.get("post_grace_entry_summary"),
            "max_abs_smd_weighted": diag.get("post_grace_entry_summary", {}).get("max_weighted_abs_smd")}


def preflight(runner, payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ContractError("INVALID_DESIGN_REQUEST", "request must be an object")
    normalized, declarations, kind = validate_design(payload.get("protocol"), payload.get("design_declarations"))
    if normalized.get("attrition_audit"):
        from emulatrx_tte.attrition_audit import assert_enabled
        assert_enabled()
    design_id = payload.get("design_id", normalized.get("protocol_id"))
    if not isinstance(design_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", design_id):
        raise ContractError("INVALID_DESIGN_ID", "design_id must contain 1..128 ASCII letters, digits, underscore or hyphen")
    seed, cases = payload.get("seed", 42), payload.get("cases", 800)
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ContractError("INVALID_SEED", "seed must be an integer in 0..4294967295")
    if type(cases) is not int or not 100 <= cases <= 5000:
        raise ContractError("INVALID_CASE_COUNT", "cases must be an integer in 100..5000")
    if set(payload) - {"protocol", "design_declarations", "design_id", "seed", "cases"}:
        raise ContractError("UNKNOWN_DESIGN_FIELD", "preflight accepts design_id, protocol, design_declarations, seed and cases only")
    outcome = _finite_json(_preflight_ccw(normalized, seed=seed, cases=cases) if kind == "ccw" else _preflight_static(normalized, seed=seed, cases=cases))
    candidate = {"design_id": design_id, "normalized_protocol": normalized, "design_declarations": declarations,
                 "kind": kind, "seed": seed, "cases": cases, "diagnostics": outcome}
    preflight_id = sha256_json(candidate)
    ns = runner._namespace()
    with runner._tenant_lock(ns, shared=False):
        root = _store_root(runner, ns)
        pdir = root / "preflights"
        _private_dir(pdir)
        runner._assert_contained(pdir)
        target = pdir / f"{preflight_id}.json"
        if not target.exists():
            _write_once(target, candidate)
        elif _read(target) != candidate:
            raise ContractError("DESIGN_STORE_INVALID", "preflight digest collision")
    return {"preflight_id": preflight_id, "design_id": design_id,
            "normalized_protocol_sha256": sha256_json(normalized), **outcome}


def freeze(runner, payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ContractError("INVALID_DESIGN_REQUEST", "request must be an object")
    if set(payload) != {"preflight_id", "human_confirmed"}:
        raise ContractError("INVALID_DESIGN_REQUEST", "freeze requires preflight_id and human_confirmed")
    preflight_id = payload["preflight_id"]
    if not isinstance(preflight_id, str) or not _HEX64.fullmatch(preflight_id):
        raise ContractError("INVALID_PREFLIGHT_ID", "preflight_id must be a SHA-256 hex digest")
    if payload["human_confirmed"] is not True:
        raise ContractError("HUMAN_CONFIRMATION_REQUIRED", "human_confirmed must be true after reviewing the preflight")
    ns = runner._namespace()
    with runner._tenant_lock(ns, shared=False):
        root = _store_root(runner, ns)
        source_path = root / "preflights" / f"{preflight_id}.json"
        runner._assert_contained(source_path)
        source = _read(source_path)
        if sha256_json(source) != preflight_id:
            raise ContractError("DESIGN_STORE_INVALID", "preflight receipt digest mismatch")
        if source["diagnostics"]["gate_status"] != "passed":
            raise ContractError("DESIGN_PREFLIGHT_BLOCKED", "diagnostic gate must pass before freeze")
        normalized, declarations, kind = validate_design(source["normalized_protocol"], source["design_declarations"])
        if kind != source["kind"]:
            raise ContractError("DESIGN_STORE_INVALID", "preflight kind mismatch")
        design_id = source["design_id"]
        digest = frozen_digest(normalized, declarations)
        ddir = root / "designs" / design_id
        _private_dir(ddir)
        runner._assert_contained(ddir)
        target = ddir / f"{digest}.json"
        if target.exists():
            existing = _read(target)
            if existing.get("preflight_id") != preflight_id:
                raise ContractError("DESIGN_VERSION_CONFLICT", "same design version has a different preflight")
            return _public_receipt(existing)
        versions = [_read(p) for p in ddir.glob("*.json")]
        if any(v.get("frozen_protocol_sha256") == digest for v in versions):
            raise ContractError("DESIGN_STORE_INVALID", "duplicate frozen digest")
        previous = max(versions, key=lambda v: v["version"]) if versions else None
        effects = root / "effects" / design_id
        post_hoc = effects.is_dir() and any(effects.glob("*.json"))
        old_material = ({"normalized_protocol": previous["normalized_protocol"], "design_declarations": previous["design_declarations"]}
                        if previous else {})
        new_material = {"normalized_protocol": normalized, "design_declarations": declarations}
        receipt = {
            "schema_version": "emulatrx-design-freeze-v1", "design_id": design_id,
            "kind": kind, "version": 1 if previous is None else previous["version"] + 1,
            "parent_frozen_protocol_sha256": previous["frozen_protocol_sha256"] if previous else None,
            "frozen_protocol_sha256": digest,
            "normalized_protocol_sha256": sha256_json(normalized),
            "normalized_protocol": normalized, "design_declarations": declarations,
            "preflight_id": preflight_id, "preflight_diagnostics": source["diagnostics"],
            "seed": source["seed"], "cases": source["cases"],
            "post_hoc_amendment": bool(post_hoc),
            "field_diff": field_diff(old_material, new_material) if previous else [],
            "human_confirmed": True, "confirmed_utc": runner._now_utc_iso(),
        }
        _write_once(target, receipt)
        return _public_receipt(receipt)


def _public_receipt(receipt: dict) -> dict:
    return {key: receipt[key] for key in (
        "schema_version", "design_id", "kind", "version", "parent_frozen_protocol_sha256",
        "frozen_protocol_sha256", "normalized_protocol_sha256", "post_hoc_amendment",
        "field_diff", "human_confirmed", "confirmed_utc", "preflight_id",
    )}


def _get_frozen(runner, ns: str, design_id: str, digest: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", design_id or "") or not _HEX64.fullmatch(digest or ""):
        raise ContractError("INVALID_DESIGN_REFERENCE", "design_id and frozen_protocol_sha256 are required")
    path = _store_root(runner, ns) / "designs" / design_id / f"{digest}.json"
    runner._assert_contained(path)
    record = _read(path)
    if record.get("frozen_protocol_sha256") != digest or frozen_digest(record["normalized_protocol"], record["design_declarations"]) != digest:
        raise ContractError("DESIGN_STORE_INVALID", "frozen design digest mismatch")
    return record


def run_frozen(runner, payload: dict) -> dict:
    if not isinstance(payload, dict) or set(payload) - {"design_id", "frozen_protocol_sha256", "bootstrap_iterations"}:
        raise ContractError("INVALID_DESIGN_REQUEST", "run requires design_id, frozen_protocol_sha256 and optional bootstrap_iterations")
    design_id, digest = payload.get("design_id"), payload.get("frozen_protocol_sha256")
    bootstrap = payload.get("bootstrap_iterations", 20)
    if type(bootstrap) is not int or not 1 <= bootstrap <= 300:
        raise ContractError("INVALID_BOOTSTRAP_ITERATIONS", "bootstrap_iterations must be 1..300")
    ns = runner._namespace()
    with runner._tenant_lock(ns, shared=False):
        receipt = _get_frozen(runner, ns, design_id, digest)
        if receipt["preflight_diagnostics"]["gate_status"] != "passed" or receipt["human_confirmed"] is not True:
            raise ContractError("DESIGN_NOT_FROZEN", "design lacks a passed, human-confirmed preflight")
        if receipt["kind"] == "static" and bootstrap < 20:
            raise ContractError("INVALID_BOOTSTRAP_ITERATIONS", "static TTE requires bootstrap_iterations in 20..300")
        if receipt["kind"] == "ccw":
            from emulatrx_tte.ccw import run_ccw_synthetic_pipeline
            with runner.execution_slot(), tempfile.TemporaryDirectory(prefix="emulatrx-frozen-ccw-") as tmp:
                out = Path(tmp) / "out"
                result, code = run_ccw_synthetic_pipeline(
                    receipt["normalized_protocol"], seed=receipt["seed"], n_cases=receipt["cases"],
                    bootstrap_iterations=bootstrap, out_dir=out,
                )
                status = runner.adopt_ccw_directory(out, gate_status="passed" if code == 0 else "blocked",
                                                    seed=receipt["seed"], case_count=receipt["cases"])
                runner.attach_frozen_design(status["run_id"], receipt)
                status = runner.get(status["run_id"])
        else:
            status = runner.start(receipt["normalized_protocol"], cases=receipt["cases"], seed=receipt["seed"],
                                  bootstrap_iterations=bootstrap, design_freeze=receipt)
        effects = _store_root(runner, ns) / "effects" / design_id
        _private_dir(effects)
        runner._assert_contained(effects)
        _write_once(effects / f"{status['run_id']}.json", {
            "run_id": status["run_id"], "frozen_protocol_sha256": digest,
            "requested_utc": runner._now_utc_iso(),
        })
        return {"run_id": status["run_id"], "state": status["state"],
                "gate_status": status.get("gate_status"), **_public_receipt(receipt)}
