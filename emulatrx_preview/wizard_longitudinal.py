"""Synthetic-only adapter for the five-step longitudinal teaching panels."""

from __future__ import annotations

import json
import re
import csv
import tempfile
from pathlib import Path
from typing import Any

from emulatrx_tte._common import ContractError, is_gformula_enabled, is_sequential_trials_enabled, is_wizard_longitudinal_enabled


_REQUEST_KEYS = frozenset({"protocol", "seed", "cases", "scenario", "source_mode", "project_mode", "data_mode"})
_EXTERNAL_KEYS = frozenset({"session_id", "cohort_csv", "cohort_path", "upload_id", "upload_session_id"})


def _contains_external_reference(value: Any) -> bool:
    if isinstance(value, dict):
        return any(str(key).lower() in _EXTERNAL_KEYS or _contains_external_reference(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_contains_external_reference(item) for item in value)
    return False


def _contains_raw_records(value: Any) -> bool:
    if isinstance(value, dict):
        return any(str(key).lower() == "raw_records" or _contains_raw_records(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_contains_raw_records(item) for item in value)
    return False


def execute_wizard_longitudinal(payload: dict[str, Any], runner: Any, method: str) -> dict[str, Any]:
    if method not in ("sequential", "gformula"):
        raise ContractError("INVALID_GFORMULA_PROTOCOL", "Unknown longitudinal method")
    if not is_wizard_longitudinal_enabled():
        raise ContractError("WIZARD_LONGITUDINAL_DISABLED", "Longitudinal wizard is disabled")
    if method == "sequential" and not is_sequential_trials_enabled():
        raise ContractError("SEQUENTIAL_TRIALS_DISABLED", "Sequential trials are disabled")
    if method == "gformula" and not is_gformula_enabled():
        raise ContractError("GFORMULA_DISABLED", "G-formula is disabled")
    if not isinstance(payload, dict):
        raise ContractError("INVALID_SEQUENTIAL_PROTOCOL" if method == "sequential" else "INVALID_GFORMULA_PROTOCOL", "Request must be an object")
    if _contains_raw_records(payload):
        raise ContractError("ROW_LEVEL_DATA_PROHIBITED", "Inline raw_records are prohibited")
    # Reject bound uploads before the runner stages any input or output file.
    if (
        set(payload) - _REQUEST_KEYS
        or _contains_external_reference(payload)
        or payload.get("data_mode") not in (None, "synthetic_only")
        or payload.get("project_mode") not in (None, "synthetic_only", "simulated_cohort")
        or payload.get("source_mode") not in (None, "synthetic_only")
    ):
        raise ContractError("WIZARD_LONGITUDINAL_SYNTHETIC_ONLY", "Uploaded cohort sessions cannot use the longitudinal wizard")
    protocol = payload.get("protocol")
    if isinstance(protocol, dict) and protocol.get("data_mode") != "synthetic_only":
        raise ContractError("WIZARD_LONGITUDINAL_SYNTHETIC_ONLY", "Only synthetic_only protocols are accepted")
    if re.search(r"SYN-[_-]", json.dumps(payload, ensure_ascii=False)):
        raise ContractError("ROW_LEVEL_DATA_PROHIBITED", "Row-level data or malformed synthetic identifiers are prohibited")
    if method == "sequential":
        scenario = payload.get("scenario", "standard")
        if scenario not in ("standard", "visit_asymmetry", "zero_support"):
            raise ContractError("INVALID_SEQUENTIAL_PROTOCOL", "Unknown synthetic scenario")
        cohort_csv = None
        if scenario != "standard":
            from emulatrx_tte.sequential_trials import synth_sequential, validate_sequential_protocol
            validate_sequential_protocol(protocol)
            with tempfile.TemporaryDirectory(prefix="emulatrx-w3-scenario-") as tmp:
                protocol_file, cohort_file = Path(tmp) / "protocol.json", Path(tmp) / "cohort.csv"
                protocol_file.write_text(json.dumps(protocol), encoding="utf-8")
                synth_sequential(protocol_file, payload.get("seed", 42), payload.get("cases", 500), cohort_file)
                with cohort_file.open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                if scenario == "visit_asymmetry":
                    for row in rows:
                        row["visit_observed"] = "1" if row["treatment"] == "1" else str(int(int(row["subject_id"].split("-")[-1]) % 4 == 0))
                else:
                    for row in rows:
                        row["treatment"] = "0"
                with cohort_file.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
                    writer.writeheader(); writer.writerows(rows)
                cohort_csv = cohort_file.read_text(encoding="utf-8")
        status = runner.run_sequential_synthetic(protocol, seed=payload.get("seed", 42), cases=payload.get("cases", 500), cohort_csv=cohort_csv)
        prefix, curve_name, report_name = "sequential", "sequential_cif_comparison.svg", "sequential_report.html"
    else:
        status = runner.run_gformula_synthetic(protocol, seed=payload.get("seed", 42), cases=payload.get("cases", 500))
        prefix, curve_name, report_name = "gformula", "gformula_cif_curves.svg", "gformula_report.html"
    run_id = status["run_id"]
    with runner._tenant_lock(runner._namespace(), shared=True):
        root = runner._path(run_id)
        def read(name: str, *, required: bool = False):
            path = runner._assert_run_artifact_contained(root, root / name)
            if not path.is_file() or path.is_symlink():
                if required:
                    raise ContractError("RUN_NOT_FOUND", f"Missing {name}")
                return None
            return path.read_text(encoding="utf-8")
        diagnosis = json.loads(read("sequential_diagnostics.json" if method == "sequential" else "gformula_natural_course.json", required=True))
        passed = status["gate_status"] == "passed"
        estimates = json.loads(read(f"{prefix}_estimates.json", required=True)) if passed else None
        curve = read(curve_name, required=True) if passed else None
        report = read(report_name, required=True)
    return {
        "run_id": run_id, "method": method, "source_mode": "synthetic_only", "exit_code": 0 if passed else 3,
        "gate_status": status["gate_status"], "gate_passed": passed, "error_code": status.get("error_code"),
        "diagnostics": diagnosis, "estimates": estimates, "curve_svg": curve,
        "benchmark_badges_enabled": passed, "benchmark_badges": ["disabled"] * 3 if not passed else None,
        "report_url": f"/runs/{run_id}/report", "report_download_url": f"/runs/{run_id}/report?download=1",
        "report_html": report, "available_artifacts": status["available_artifacts"],
    }
