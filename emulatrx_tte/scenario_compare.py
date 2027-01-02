"""Read-only comparison of two human-confirmed synthetic design snapshots."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re

from ._common import ContractError, is_synthetic_instance_only, parse_strict_bool_env
from .design_freeze import field_diff, frozen_digest, sha256_json


BANNER = "两份设计可能对应不同目标试验与 estimand，仅展示预检诊断权衡，严禁作赢家排行或按结局挑方案"
PROVENANCE_WARNING = "不可直接比对（不同合成批次/种子）"
_RUN_ID = re.compile(r"[0-9a-f]{32}\Z")


def is_scenario_compare_enabled() -> bool:
    try:
        return parse_strict_bool_env("EMULATRX_ENABLE_SCENARIO_COMPARE", default=True)
    except RuntimeError as exc:
        raise ContractError("SCENARIO_COMPARE_DISABLED", str(exc)) from exc


def assert_scenario_compare_enabled() -> None:
    if not is_scenario_compare_enabled():
        raise ContractError("SCENARIO_COMPARE_DISABLED", "Frozen design comparison is disabled")


def _read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ContractError("DESIGN_NOT_FROZEN", "Frozen design snapshot is unavailable")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ContractError("DESIGN_STORE_INVALID", "Frozen design JSON is invalid") from exc
    if not isinstance(value, dict):
        raise ContractError("DESIGN_STORE_INVALID", "Frozen design JSON must be an object")
    return value


def _checked_artifact(run_dir: Path, *parts: str) -> Path:
    """Reject lexical or resolved escapes and symlinks at every run artifact level."""
    if run_dir.is_symlink():
        raise ContractError("DESIGN_STORE_INVALID", "Run path contains a symlink")
    resolved_run = run_dir.resolve()
    path = run_dir
    for part in parts:
        if part in ("", ".", "..") or "/" in part or "\\" in part:
            raise ContractError("DESIGN_STORE_INVALID", "Invalid artifact path")
        path = path / part
        if path.is_symlink() or not path.resolve().is_relative_to(resolved_run):
            raise ContractError("DESIGN_STORE_INVALID", "Run artifact path is unsafe")
    return path


def _verified_diagnostics(run_dir: Path, receipt: dict) -> dict:
    summary_path = _checked_artifact(run_dir, "diagnostics", "diagnostics_summary.json")
    manifest_path = _checked_artifact(run_dir, "diagnostics", "run_manifest.json")
    manifest = _read_json(manifest_path)
    output_hashes = manifest.get("output_sha256")
    expected = output_hashes.get("diagnostics_summary.json") if isinstance(output_hashes, dict) else None
    if (not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
            or manifest.get("normalized_protocol_sha256") != receipt["normalized_protocol_sha256"]):
        raise ContractError("DESIGN_STORE_INVALID", "Diagnostic manifest provenance mismatch")
    if summary_path.is_symlink() or not summary_path.is_file() or summary_path.stat().st_size > 1_000_000:
        raise ContractError("DESIGN_STORE_INVALID", "Diagnostic summary is unavailable")
    try:
        raw = summary_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ContractError("DESIGN_STORE_INVALID", "Diagnostic summary digest mismatch")
        summary = json.loads(raw)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ContractError("DESIGN_STORE_INVALID", "Diagnostic summary is invalid") from exc
    if not isinstance(summary, dict):
        raise ContractError("DESIGN_STORE_INVALID", "Diagnostic summary is invalid")
    return {key: summary.get(key) for key in
            ("ess_diagnostics", "max_abs_smd_weighted", "retained_arm_counts")}


def _load_run(run_dir: Path, expected_run_id: str | None = None) -> dict:
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise ContractError("RUN_NOT_FOUND", "Run is unavailable")
    status = _read_json(_checked_artifact(run_dir, "status.json"))
    run_id = status.get("run_id")
    if (not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id)
            or run_dir.name != run_id or (expected_run_id is not None and expected_run_id != run_id)):
        raise ContractError("RUN_NOT_FOUND", "Run identity mismatch")
    if any(status.get(key, "synthetic_only") != "synthetic_only" for key in ("project_mode", "source_mode")):
        raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Only synthetic_only runs are eligible")
    if status.get("kind") not in ("synthetic_tte", "grace_period_ccw"):
        raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Only frozen synthetic design runs are eligible")
    if status.get("state") not in ("completed", "blocked"):
        raise ContractError("DESIGN_NOT_FROZEN", "Run has not reached a terminal state")
    cohort = _cohort_path(run_dir)
    _assert_syn_ids(cohort)
    receipt = _read_json(_checked_artifact(run_dir, "frozen_design.json"))
    if receipt.get("schema_version") != "emulatrx-design-freeze-v1" or receipt.get("human_confirmed") is not True:
        raise ContractError("DESIGN_NOT_FROZEN", "Design lacks a human-confirmed immutable freeze")
    normalized = receipt.get("normalized_protocol")
    declarations = receipt.get("design_declarations")
    if not isinstance(normalized, dict) or not isinstance(declarations, dict):
        raise ContractError("DESIGN_STORE_INVALID", "Frozen payload is invalid")
    if any(normalized.get(key, "synthetic_only") != "synthetic_only" for key in ("project_mode", "source_mode")):
        raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Frozen protocol is not synthetic_only")
    digest = frozen_digest(normalized, declarations)
    if (digest != receipt.get("frozen_protocol_sha256")
            or digest != status.get("frozen_protocol_sha256")
            or sha256_json(normalized) != receipt.get("normalized_protocol_sha256")):
        raise ContractError("DESIGN_STORE_INVALID", "Frozen design digest mismatch")
    diagnostics = receipt.get("preflight_diagnostics")
    if not isinstance(diagnostics, dict) or diagnostics.get("gate_status") not in ("passed", "blocked"):
        raise ContractError("DESIGN_STORE_INVALID", "Frozen preflight diagnostics are invalid")
    preflight = {"design_id": receipt.get("design_id"), "normalized_protocol": normalized,
                 "design_declarations": declarations, "kind": receipt.get("kind"),
                 "seed": receipt.get("seed"), "cases": receipt.get("cases"), "diagnostics": diagnostics}
    if (sha256_json(preflight) != receipt.get("preflight_id")
            or receipt.get("seed") != status.get("seed")
            or receipt.get("cases") != status.get("case_count")):
        raise ContractError("DESIGN_STORE_INVALID", "Frozen preflight provenance mismatch")
    if diagnostics.get("ess_diagnostics") is None or diagnostics.get("max_abs_smd_weighted") is None:
        fallback = _verified_diagnostics(run_dir, receipt)
        diagnostics = {**diagnostics,
                       "ess_diagnostics": diagnostics.get("ess_diagnostics") if diagnostics.get("ess_diagnostics") is not None
                       else fallback["ess_diagnostics"],
                       "max_abs_smd_weighted": diagnostics.get("max_abs_smd_weighted") if diagnostics.get("max_abs_smd_weighted") is not None
                       else fallback["max_abs_smd_weighted"],
                       "retained_arm_counts": fallback["retained_arm_counts"]}
    return {"run_id": run_id, "frozen_protocol_sha256": digest, "receipt": receipt,
            "diagnostics": diagnostics, "run_dir": run_dir, "cohort_path": cohort}


def _cohort_path(run_dir: Path) -> Path:
    static = _checked_artifact(run_dir, "cohort", "cohort.csv")
    return static if static.is_file() else _checked_artifact(run_dir, "cohort.csv")


def _assert_syn_ids(path: Path) -> None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 25 * 1024 * 1024:
        raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Synthetic cohort is unavailable")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = [name for name in (reader.fieldnames or []) if name and name.lower() in
                       {"synthetic_case_id", "subject_id", "__subject_id", "subject_identifier", "person_id",
                        "patient_id", "patient_identifier", "deid_patient_id", "record_id", "case_no", "mrn", "id"}]
            if not columns:
                raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "SYN-* identifier column is required")
            seen = False
            for row in reader:
                seen = True
                if any(not isinstance(row.get(name), str) or not re.fullmatch(r"SYN-[A-Za-z0-9_-]+", row[name]) for name in columns):
                    raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Non-SYN-* identifier rejected")
            if not seen:
                raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Synthetic cohort is empty")
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Synthetic cohort cannot be verified") from exc


def _metric(record: dict) -> dict:
    diagnostics = record["diagnostics"]
    retained = diagnostics.get("eligible_rows")
    arm_counts = diagnostics.get("arm_counts")
    retained_arm_counts = diagnostics.get("retained_arm_counts")
    # Primary and complementary suppression: once any arm is sparse, suppress
    # the total and both arm counts so the small cell cannot be reconstructed.
    sparse = isinstance(retained, int) and retained < 5
    if isinstance(arm_counts, dict):
        sparse = sparse or any(type(n) in (int, float) and n < 5 for n in arm_counts.values())
    if isinstance(retained_arm_counts, dict):
        sparse = sparse or any(type(n) in (int, float) and n < 5 for n in retained_arm_counts.values())
    ess_diag = diagnostics.get("ess_diagnostics") or {}
    ess = None
    if isinstance(ess_diag, dict):
        sparse = sparse or any(type(ess_diag.get(key)) is int and ess_diag[key] < 5
                               for key in ("strategy_1_uncensored_n", "strategy_0_uncensored_n"))
        by_arm = ess_diag.get("by_arm")
        if isinstance(by_arm, dict):
            sparse = sparse or any(isinstance(item, dict) and type(item.get("n")) is int and item["n"] < 5
                                   for item in by_arm.values())
            values = [item.get("ess") for item in by_arm.values() if isinstance(item, dict)]
            if values and len(values) == len(by_arm) and all(type(x) in (int, float) and math.isfinite(x) for x in values):
                ess = round(sum(values), 6)
        elif (type(ess_diag.get("strategy_1_ess")) in (int, float) and math.isfinite(ess_diag["strategy_1_ess"])
              and type(ess_diag.get("strategy_0_ess")) in (int, float) and math.isfinite(ess_diag["strategy_0_ess"])):
            ess = round(ess_diag["strategy_1_ess"] + ess_diag["strategy_0_ess"], 6)
        elif type(ess_diag.get("ess")) in (int, float) and math.isfinite(ess_diag["ess"]):
            ess = ess_diag["ess"]
    smd = diagnostics.get("max_abs_smd_weighted")
    return {"retained_n": None if sparse else retained, "ess": None if sparse else ess,
            "max_abs_smd": smd if type(smd) in (int, float) and math.isfinite(smd) else None,
            "gate_status": diagnostics["gate_status"], "small_cell_masked": sparse}


def compare_frozen_run_dirs(run_a: Path, run_b: Path, *, source_mode: str = "synthetic_only") -> dict:
    """Compare immutable copies without writing to either directory or the runs root."""
    assert_scenario_compare_enabled()  # Rollback precedes even path validation.
    if source_mode != "synthetic_only":
        raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Only synthetic_only runs are eligible")
    a, b = _load_run(Path(run_a)), _load_run(Path(run_b))
    ra, rb = a["receipt"], b["receipt"]
    ma, mb = _metric(a), _metric(b)
    # The source cohort hash is read only after both runs pass scope and freeze checks.
    def source_hash(record: dict) -> str | None:
        path = record["cohort_path"]
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Synthetic cohort cannot be verified") from exc

    source_a, source_b = source_hash(a), source_hash(b)
    same_provenance = (ra.get("seed") == rb.get("seed") and ra.get("cases") == rb.get("cases")
                       and source_a == source_b)
    return {
        "schema_version": "tte-scenario-compare-v1", "warning": BANNER,
        "directly_comparable": same_provenance,
        "provenance_warning": None if same_provenance else PROVENANCE_WARNING,
        "design_a": {"run_id": a["run_id"], "frozen_protocol_sha256": a["frozen_protocol_sha256"], **ma},
        "design_b": {"run_id": b["run_id"], "frozen_protocol_sha256": b["frozen_protocol_sha256"], **mb},
        "field_diff": field_diff(
            {"normalized_protocol": ra["normalized_protocol"], "design_declarations": ra["design_declarations"]},
            {"normalized_protocol": rb["normalized_protocol"], "design_declarations": rb["design_declarations"]},
        ),
        "delta_retained_n": None if ma["retained_n"] is None or mb["retained_n"] is None else mb["retained_n"] - ma["retained_n"],
        "delta_ess": None if ma["ess"] is None or mb["ess"] is None else round(mb["ess"] - ma["ess"], 6),
    }


def compare_frozen_runs(runner, run_id_a: str, run_id_b: str, *, source_mode: str = "synthetic_only") -> dict:
    assert_scenario_compare_enabled()
    if source_mode != "synthetic_only":
        raise ContractError("SCENARIO_COMPARE_SYNTHETIC_ONLY", "Only synthetic_only runs are eligible")
    if not all(isinstance(x, str) and _RUN_ID.fullmatch(x) for x in (run_id_a, run_id_b)):
        raise ContractError("INVALID_RUN_ID", "Run IDs must be 32 lowercase hex characters")
    ns = runner._namespace()
    # Construct a read-only path. runner._runs_parent() creates tenant directories.
    base = runner.root if ns == "default" else runner.root / "users" / ns / "runs"
    paths = [base / run_id_a, base / run_id_b]
    with runner._tenant_lock(ns, shared=True):
        for path in paths:
            runner._assert_contained(path)
            runner._assert_run_artifact_contained(path, path / "status.json")
            runner._assert_run_artifact_contained(path, path / "frozen_design.json")
            if path.is_symlink() or not path.is_dir():
                raise ContractError("RUN_NOT_FOUND", "Run is unavailable")
            if is_synthetic_instance_only():
                from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
                verify_synthetic_run_dir(path)
        return compare_frozen_run_dirs(*paths, source_mode=source_mode)
