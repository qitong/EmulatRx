"""Outcome-blind, run-bound synthetic eligibility audit.

The audit reads baseline covariates only. It never consults event columns, and
its serialized reports contain no outcome-derived screening information.
"""

from __future__ import annotations

import csv
from datetime import date, datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from ._common import ContractError, json_bytes
from .design_freeze import frozen_digest
from .diagnostics import _compute_pair_smd_rows
from .nco_red import has_red_nco_alert
from .weighting import kish_ess

POLICIES = ("exclude_missing", "treat_as_eligible_bound", "explicit_missing_indicator")
JSON_NAME = "synthetic_attrition_audit_v1.json"
MD_NAME = "regulatory_audit_bundle.md"


def assert_enabled() -> None:
    if os.environ.get("EMULATRX_ENABLE_ATTRITION_AUDIT", "1") == "0":
        raise ContractError("ATTRITION_AUDIT_DISABLED", "attrition audit is disabled")


def _rules(protocol: dict) -> list[tuple[str, dict]]:
    audit = protocol.get("attrition_audit")
    if not isinstance(audit, dict) or set(audit) != {"missing_policy", "eligibility_order", "min_arm_n", "min_arm_ess", "max_abs_smd", "positivity_epsilon"}:
        raise ContractError("INVALID_ATTRITION_AUDIT", "protocol must explicitly declare missing_policy, eligibility_order and all arm, ESS, SMD and positivity gates")
    if audit["missing_policy"] not in POLICIES:
        raise ContractError("INVALID_ATTRITION_AUDIT", "invalid missing_policy")
    if type(audit["min_arm_n"]) is not int or audit["min_arm_n"] < 1:
        raise ContractError("INVALID_ATTRITION_AUDIT", "min_arm_n must be positive")
    for key in ("min_arm_ess", "max_abs_smd", "positivity_epsilon"):
        if type(audit[key]) not in (float, int) or not math.isfinite(audit[key]) or audit[key] <= 0:
            raise ContractError("INVALID_ATTRITION_AUDIT", f"{key} must be finite and positive")
    if audit["positivity_epsilon"] >= 0.5:
        raise ContractError("INVALID_ATTRITION_AUDIT", "positivity_epsilon must be below 0.5")
    eligibility = protocol.get("eligibility") or {}
    indexed = {item["id"]: (kind, item) for kind in ("inclusion_criteria", "exclusion_criteria") for item in eligibility.get(kind, [])}
    order = audit["eligibility_order"]
    if (not isinstance(order, list) or any(not isinstance(item, str) for item in order)
            or len(order) != len(indexed) or len(set(order)) != len(order) or set(order) != set(indexed)):
        raise ContractError("INVALID_ATTRITION_AUDIT", "eligibility_order must list every criterion exactly once")
    return [indexed[item] for item in order]


def _iso_temporal(value: object) -> date | datetime:
    text = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?", text):
        raise ValueError("timestamp is not a full ISO date or datetime")
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _strictly_before_t0(row: dict, variable: str, cov_offset: int | float, rule_offset: int | float) -> bool:
    if any(type(offset) not in (int, float) or not math.isfinite(offset) or offset >= 0
           for offset in (cov_offset, rule_offset)):
        return False
    for key in (f"{variable}__assessed_day_offset", f"{variable}_assessed_day_offset"):
        if key in row:
            try:
                offset = float(row[key])
            except (TypeError, ValueError):
                return False
            if not math.isfinite(offset) or offset >= 0:
                return False
    observed_keys = (f"{variable}_assessed_at", f"{variable}_assessed_timestamp")
    present = [key for key in observed_keys if key in row]
    if not present:
        return True
    anchor_keys = [key for key in ("t0_timestamp", "time_zero_timestamp") if key in row]
    if not anchor_keys:
        return False
    try:
        for anchor_key in anchor_keys:
            anchor = _iso_temporal(row[anchor_key])
            for key in present:
                observed = _iso_temporal(row[key])
                if isinstance(observed, datetime) and isinstance(anchor, datetime):
                    if (observed.tzinfo is None) != (anchor.tzinfo is None):
                        return False
                    if observed.tzinfo is not None:
                        if observed.astimezone(timezone.utc) >= anchor.astimezone(timezone.utc):
                            return False
                    elif observed >= anchor:
                        return False
                elif isinstance(observed, datetime) != isinstance(anchor, datetime):
                    dated = observed if isinstance(observed, datetime) else anchor
                    observed_date = observed.date() if isinstance(observed, datetime) else observed
                    anchor_date = anchor.date() if isinstance(anchor, datetime) else anchor
                    if dated.tzinfo is not None or observed_date >= anchor_date:
                        return False
                elif observed >= anchor:
                    return False
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _matches(row: dict, rule: dict) -> bool:
    value = float(row[rule["variable"]])
    target = rule["value"]
    op = rule["operator"]
    if op in ("in", "not_in"):
        found = value in {float(v) for v in target}
        return found if op == "in" else not found
    rhs = float(target)
    return {"==": value == rhs, "!=": value != rhs, "<": value < rhs,
            "<=": value <= rhs, ">": value > rhs, ">=": value >= rhs}[op]


def _classify(row: dict, kind: str, rule: dict, offsets: dict) -> str:
    variable = rule["variable"]
    if not _strictly_before_t0(row, variable, offsets.get(variable, rule["assessed_day_offset"]), rule["assessed_day_offset"]):
        return "invalid_temporality"
    raw = row.get(variable)
    if raw is None or not str(raw).strip():
        return "missing"
    try:
        if not math.isfinite(float(raw)):
            return "missing"
        matched = _matches(row, rule)
    except (TypeError, ValueError):
        return "missing"
    eligible = matched if kind == "inclusion_criteria" else not matched
    return "met" if eligible else "not_met"


def _arm_counts(rows: list[dict], arms: list[str]) -> dict[str, int]:
    return {arm: sum(row["treatment_arm"] == arm for row in rows) for arm in arms}


def _numeric_baseline(protocol: dict, rows: list[dict]) -> tuple[list[str], list[list[float]], list[str]]:
    covariates = protocol.get("covariates", [])
    usable = []
    matrix = []
    excluded = []
    for cov in covariates:
        name = cov["name"]
        if cov.get("assessed_day_offset", 0) >= 0 or not rows:
            excluded.append(name)
            continue
        values = []
        for row in rows:
            if not _strictly_before_t0(row, name, cov["assessed_day_offset"], cov["assessed_day_offset"]):
                break
            try:
                value = float(row[name])
            except (KeyError, TypeError, ValueError):
                break
            if not math.isfinite(value):
                break
            values.append(value)
        else:
            usable.append(name)
            matrix.append(values)
            continue
        excluded.append(name)
    return usable, matrix, excluded


def _diagnostics(protocol: dict, rows: list[dict], arms: list[str]) -> tuple[dict, float | None, list[str]]:
    ess = {}
    for arm in arms:
        weights = []
        for row in rows:
            if row["treatment_arm"] != arm:
                continue
            try:
                weight = float(row.get("analysis_weight", "1"))
            except (TypeError, ValueError):
                weight = 0.0
            weights.append(weight if math.isfinite(weight) and weight >= 0 else 0.0)
        ess[arm] = round(kish_ess(np.asarray(weights, dtype=np.float64)), 12)
    names, matrix, excluded = _numeric_baseline(protocol, rows)
    max_smd = None
    if len(arms) >= 2 and names and all(ess[arm] > 0 for arm in arms):
        indices = {arm: [i for i, row in enumerate(rows) if row["treatment_arm"] == arm] for arm in arms}
        x = np.asarray(matrix, dtype=np.float64).T
        finite = []
        for j, arm_j in enumerate(arms):
            for arm_k in arms[j + 1:]:
                smd = _compute_pair_smd_rows(pair_id="audit", arm_j_id=arm_j, arm_k_id=arm_k,
                                             X_j=x[indices[arm_j]], X_k=x[indices[arm_k]],
                                             w_j=np.ones(len(indices[arm_j])), w_k=np.ones(len(indices[arm_k])), cov_names=names)
                finite.extend(item["abs_smd_unweighted"] for item in smd if item["abs_smd_unweighted"] is not None)
        if finite:
            candidate = max(finite)
            max_smd = round(candidate, 12) if math.isfinite(candidate) else None
    return ess, max_smd, excluded


def _policy_funnel(protocol: dict, rows: list[dict], policy: str) -> tuple[list[dict], list[dict]]:
    arms = [arm["id"] for arm in protocol["treatment_strategies"]]
    offsets = {cov["name"]: cov["assessed_day_offset"] for cov in protocol.get("covariates", [])}
    retained = rows
    steps = []
    for index, (kind, rule) in enumerate(_rules(protocol), start=1):
        input_rows = retained
        classifications = [_classify(row, kind, rule, offsets) for row in input_rows]
        diagnostic_control = policy == "explicit_missing_indicator" and "missing" in classifications
        counts = {arm: {state: 0 for state in ("met", "not_met", "missing", "invalid_temporality")} for arm in arms}
        next_rows = []
        for row, state in zip(input_rows, classifications):
            counts[row["treatment_arm"]][state] += 1
            if state == "met" or (state == "missing" and policy != "exclude_missing") or (state == "not_met" and diagnostic_control):
                next_rows.append(row)
        retained = next_rows
        step_input = _arm_counts(input_rows, arms)
        assert all(sum(counts[arm].values()) == step_input[arm] for arm in arms)
        step_retained = _arm_counts(retained, arms)
        step_ess, step_smd, step_excluded = _diagnostics(protocol, retained, arms)
        steps.append({"step_order": index, "step_id": rule["id"], "variable": rule["variable"],
                      "step_input_by_arm": step_input, "partition_by_arm": counts,
                      "retained_by_arm": step_retained, "ess_by_arm": step_ess,
                      "max_abs_smd": step_smd, "excluded_smd_covariates": step_excluded,
                      "conditional_attrition_rate_by_arm": {arm: round(1 - step_retained[arm] / step_input[arm], 12) if step_input[arm] else None for arm in arms}})
    return steps, retained


def _crosswalk() -> list[dict]:
    entries = [
        ("TARGET 2025", "2025", "Item 8; eligibility criteria and selection flow", "Reporting guideline; synthetic selection flow only", "synthetic_demonstrated"),
        ("TARGET 2025", "2025", "Study design and treatment strategies reporting", "Reporting guideline; actual clinical protocol and strategy implementation require real-source evidence", "requires_real_source_evidence"),
        ("TARGET 2025", "2025", "Time zero, follow-up and outcome reporting", "Reporting guideline; synthetic time-zero receipt does not validate real timestamps or outcomes", "requires_real_source_evidence"),
        ("TARGET 2025", "2025", "Confounding control and analysis reporting", "Reporting guideline; synthetic ESS/SMD do not establish exchangeability in real data", "requires_real_source_evidence"),
        ("TARGET 2025", "2025", "Missing data, sensitivity analysis and limitations reporting", "Reporting guideline, not approval evidence; real missingness mechanisms remain unverified", "requires_real_source_evidence"),
        ("FDA ECT", "2023 Draft — Not for Implementation", "Study protocol and target trial specification", "Draft guidance; synthetic protocol freeze demonstrates format only", "synthetic_demonstrated"),
        ("FDA ECT", "2023 Draft — Not for Implementation", "Eligibility, time zero and treatment assignment", "Draft guidance; real source chronology and treatment ascertainment require verification", "requires_real_source_evidence"),
        ("FDA ECT", "2023 Draft — Not for Implementation", "Confounding, positivity and sensitivity analysis", "Draft guidance; synthetic diagnostics cannot establish regulatory fitness", "requires_real_source_evidence"),
        ("FDA EHR/Claims", "2024 Final", "Data relevance", "Real EHR/claims coverage, population and endpoint fitness are unavailable in synthetic data", "requires_real_source_evidence"),
        ("FDA EHR/Claims", "2024 Final", "Data reliability", "Real EHR/claims completeness, accuracy and provenance are unavailable in synthetic data", "requires_real_source_evidence"),
        ("FDA EHR/Claims", "2024 Final", "Data traceability and source documentation", "Synthetic run receipts do not replace real-source lineage or audit access", "requires_real_source_evidence"),
        ("ICH M14", "Final", "Scope; non-interventional drug-safety studies using RWD", "Only non-interventional drug-safety studies using RWD; not applicable to oncology efficacy submission", "not_applicable"),
        ("ICH M14", "Final", "Study design and data sources", "Non-interventional drug-safety RWD scope only; not applicable to oncology efficacy submission", "not_applicable"),
        ("ICH M14", "Final", "Bias control, sensitivity and reporting", "Non-interventional drug-safety RWD scope only; not applicable to oncology efficacy submission", "not_applicable"),
    ]
    return [{"standard": s, "version_date": v, "section": section, "scope_limitation": scope, "tag": tag}
            for s, v, section, scope, tag in entries]


def audit_rows(protocol: dict, rows: list[dict], *, run_id: str = "SYN-AUDIT", frozen_protocol_sha256: str | None = None,
               upstream: dict | None = None, nco_red_alert: bool = False) -> dict:
    assert_enabled()
    rules = _rules(protocol)
    if protocol.get("project_mode") != "synthetic_only" or protocol.get("source_mode", "synthetic_only") != "synthetic_only":
        raise ContractError("ATTRITION_SYNTHETIC_ONLY", "only synthetic_only protocols are accepted")
    arms = [arm["id"] for arm in protocol["treatment_strategies"]]
    id_names = {"synthetic_case_id", "subject_id", "__subject_id", "deid_patient_id", "case_no", "patient_id", "id",
                "mrn", "person_id", "record_id", "subject_identifier", "patient_identifier"}
    if any(not isinstance(key, str) for row in rows for key in row):
        raise ContractError("INVALID_ATTRITION_COHORT", "cohort contains an unnamed CSV field")
    present_ids = {key for row in rows for key in row if key.lower() in id_names}
    if not rows or not present_ids or any(not re.fullmatch(r"SYN-[A-Za-z0-9_-]+", str(row.get(key) or ""))
                                           for row in rows for key in present_ids):
        raise ContractError("ATTRITION_SYNTHETIC_ONLY", "every subject must have a SYN-* identifier")
    if any(row.get("treatment_arm") not in arms for row in rows):
        raise ContractError("INVALID_ATTRITION_COHORT", "unknown treatment arm")
    policies = {}
    for policy in POLICIES:
        steps, retained = _policy_funnel(protocol, rows, policy)
        ess, smd, excluded = _diagnostics(protocol, retained, arms)
        policies[policy] = {"steps": steps, "retained_by_arm": _arm_counts(retained, arms),
                            "retained_n": len(retained), "ess_by_arm": ess, "max_abs_smd": smd,
                            "excluded_smd_covariates": excluded,
                            "qualification_label": "diagnostic control; missing eligibility is unverified" if policy == "explicit_missing_indicator" else ("eligibility upper bound" if policy == "treat_as_eligible_bound" else "verified baseline eligible")}
    chosen = protocol["attrition_audit"]["missing_policy"]
    primary = policies[chosen]
    gates = protocol["attrition_audit"]
    reasons = []
    for arm in arms:
        if primary["retained_by_arm"][arm] < gates["min_arm_n"]:
            reasons.append({"code": "MIN_ARM_N", "arm": arm})
        if primary["ess_by_arm"][arm] < gates["min_arm_ess"]:
            reasons.append({"code": "MIN_ARM_ESS", "arm": arm})
    if primary["max_abs_smd"] is None:
        reasons.append({"code": "SMD_UNAVAILABLE"})
    elif primary["max_abs_smd"] > gates["max_abs_smd"]:
        reasons.append({"code": "MAX_ABS_SMD"})
    total = len(rows)
    for arm in arms:
        frac = primary["retained_by_arm"][arm] / max(1, sum(primary["retained_by_arm"].values()))
        if frac < gates["positivity_epsilon"]:
            reasons.append({"code": "POSITIVITY", "arm": arm})
    return {"schema_version": "tte-attrition-audit-v1", "run_id": run_id, "source_mode": "synthetic_only", "screening_status": "present",
            "frozen_protocol_sha256": frozen_protocol_sha256, "initial_n": total, "initial_by_arm": _arm_counts(rows, arms),
            "missing_policy": chosen, "steps": primary["steps"], "retained_by_arm": primary["retained_by_arm"],
            "ess_by_arm": primary["ess_by_arm"], "max_abs_smd": primary["max_abs_smd"],
            "excluded_smd_covariates": primary["excluded_smd_covariates"],
            "policy_comparison": policies, "gate_status": "blocked" if reasons else "passed", "gate_reasons": reasons,
            "upstream": upstream or {key: "not_present" for key in ("time_zero", "S1", "S2", "S3", "S4")},
            "nco_red_alert": bool(nco_red_alert), "regulatory_crosswalk": _crosswalk(),
            "effect_output": None}


def render_markdown(report: dict) -> str:
    lines = ["# Synthetic attrition and regulatory evidence audit", "", f"Run: {report['run_id']}",
             f"Frozen protocol SHA-256: {report['frozen_protocol_sha256'] or 'not_present'}", "",
             f"Gate: {report['gate_status']}", f"Gate reasons: {json.dumps(report['gate_reasons'], sort_keys=True) if report['gate_reasons'] else 'none'}", "",
             f"Screening: {report['screening_status']}", f"Missing policy: {report['missing_policy']}",
             f"Initial N: {report['initial_n'] if report['screening_status'] == 'present' else 'not_present'}", "",
             "## Conditional eligibility funnel", ""]
    for step in report["steps"]:
        lines.append(f"- {step['step_order']}. {step['step_id']}: input {sum(step['step_input_by_arm'].values())}; "
                     f"met {sum(c['met'] for c in step['partition_by_arm'].values())}; "
                     f"not_met {sum(c['not_met'] for c in step['partition_by_arm'].values())}; "
                     f"missing {sum(c['missing'] for c in step['partition_by_arm'].values())}; "
                     f"invalid_temporality {sum(c['invalid_temporality'] for c in step['partition_by_arm'].values())}; "
                     f"retained {sum(step['retained_by_arm'].values())}; "
                     f"ESS {json.dumps(step['ess_by_arm'], sort_keys=True)}; "
                     f"max|SMD| {step['max_abs_smd']}; "
                     f"excluded SMD covariates {json.dumps(step['excluded_smd_covariates'])}")
    lines += ["", "## Arm diagnostics", "", f"Retained: {json.dumps(report['retained_by_arm'], sort_keys=True)}",
              f"ESS: {json.dumps(report['ess_by_arm'], sort_keys=True)}", f"max|SMD|: {report['max_abs_smd']}",
              f"Excluded SMD covariates: {json.dumps(report['excluded_smd_covariates'])}", "",
              "## Missing-policy comparison", "", "| Policy | Retained N | Arm ESS | max|SMD| | Excluded SMD covariates | Qualification |",
              "| --- | ---: | --- | ---: | --- | --- |"]
    for key, item in report["policy_comparison"].items():
        lines.append(f"| {key} | {item['retained_n']} | {json.dumps(item['ess_by_arm'], sort_keys=True)} | "
                     f"{item['max_abs_smd']} | {json.dumps(item['excluded_smd_covariates'])} | {item['qualification_label']} |")
    lines += ["", "## Run-bound receipts", ""]
    for key, value in report["upstream"].items():
        lines.append(f"- {key}: {value}")
    lines += ["", f"NCO red alert preserved: {str(report['nco_red_alert']).lower()}", "",
              "## Regulatory evidence mapping", "", "No approval or regulatory status is asserted by this synthetic audit.", ""]
    for item in report["regulatory_crosswalk"]:
        lines.append(f"- {item['standard']} ({item['version_date']}), {item['section']}: {item['tag']}; {item['scope_limitation']}")
    lines += ["", "## Real-source evidence gaps", ""]
    for item in report["regulatory_crosswalk"]:
        if item["tag"] == "requires_real_source_evidence":
            lines.append(f"- {item['standard']} / {item['section']}: {item['scope_limitation']}")
    return "\n".join(lines) + "\n"


def _atomic_bytes(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".attrition-", delete=False) as stream:
        temp = Path(stream.name)
        os.chmod(temp, 0o600)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def _refresh_manifests(root: Path) -> None:
    for name in ("preview_manifest.json", "run_manifest.json"):
        target = root / name
        if target.is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", "manifest is symlinked")
        if not target.is_file():
            continue
        manifest = _read_run_json(target, missing_code="INVALID_ATTRITION_COHORT", invalid_code="INVALID_ATTRITION_COHORT")
        sha_map = dict(manifest.get("output_sha256") or {})
        for item in (JSON_NAME, MD_NAME):
            sha_map[item] = hashlib.sha256((root / item).read_bytes()).hexdigest()
        manifest["output_sha256"] = {key: sha_map[key] for key in sorted(sha_map)}
        if "output_paths" in manifest:
            manifest["output_paths"] = sorted(sha_map)
        if "output_bytes" in manifest:
            sizes = dict(manifest["output_bytes"])
            for item in (JSON_NAME, MD_NAME):
                sizes[item] = (root / item).stat().st_size
            manifest["output_bytes"] = {key: sizes[key] for key in sorted(sizes)}
        _atomic_bytes(target, json_bytes(manifest))


def _write_report(root: Path, report: dict) -> None:
    for name in (JSON_NAME, MD_NAME, "preview_manifest.json", "run_manifest.json"):
        if (root / name).is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", "audit output is symlinked")
    _atomic_bytes(root / JSON_NAME, json_bytes(report))
    _atomic_bytes(root / MD_NAME, render_markdown(report).encode("utf-8"))
    _refresh_manifests(root)


def _read_run_json(path: Path, *, missing_code: str, invalid_code: str) -> dict:
    if path.is_symlink():
        raise ContractError("PATH_TRAVERSAL_BLOCKED", f"symlinked run file: {path.name}")
    if not path.is_file():
        raise ContractError(missing_code, f"run file is unavailable: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(invalid_code, f"run file is unreadable: {path.name}") from exc
    if not isinstance(value, dict):
        raise ContractError(invalid_code, f"run file must contain an object: {path.name}")
    return value


def _run_bound_receipts(root: Path) -> tuple[dict, bool]:
    names = {"time_zero": "time_zero.svg", "S1": "tipping_point_contour.json",
             "S2": "subgroup_hte.json", "S3": "misclassification_qba.json",
             "S4": "exposure_misclassification_qba.json"}
    upstream = {}
    for key, name in names.items():
        path = root / name
        if path.is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", f"symlinked upstream artifact: {name}")
        if path.is_file():
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                raise ContractError("INVALID_ATTRITION_COHORT", f"unreadable upstream artifact: {name}") from exc
            upstream[key] = {"artifact": name, "sha256": digest,
                             "summary": "time-zero receipt present" if key == "time_zero"
                             else "run-bound artifact present; outcome-bearing content withheld"}
        else:
            upstream[key] = "not_present"
    benchmark = root / "benchmark_result.json"
    if benchmark.is_symlink():
        raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlinked benchmark_result.json")
    red = False
    if benchmark.is_file():
        value = _read_run_json(benchmark, missing_code="INVALID_ATTRITION_COHORT", invalid_code="INVALID_ATTRITION_COHORT")
        red = has_red_nco_alert(value) or bool(value.get("prior_negative_control_alert_preserved"))
    return upstream, red


def _legacy_report(root: Path, run_id: str, digest: str | None, protocol: dict | None, *, write: bool) -> dict:
    legacy = root / "screen" / "eligibility_attrition.csv"
    if (root / "screen").is_symlink() or legacy.is_symlink():
        raise ContractError("PATH_TRAVERSAL_BLOCKED", "legacy screening receipt is symlinked")
    if not legacy.is_file():
        raise ContractError("INVALID_ATTRITION_COHORT", "synthetic cohort is unavailable")
    upstream, nco_red = _run_bound_receipts(root)
    arms = [arm["id"] for arm in (protocol or {}).get("treatment_strategies", [])]
    report = {"schema_version": "tte-attrition-audit-v1", "run_id": run_id, "source_mode": "synthetic_only",
              "frozen_protocol_sha256": digest, "screening_status": "not_present", "initial_n": 0,
              "initial_by_arm": {arm: 0 for arm in arms}, "missing_policy": "not_present", "steps": [],
              "retained_by_arm": {arm: 0 for arm in arms}, "ess_by_arm": {arm: 0.0 for arm in arms},
              "max_abs_smd": None, "excluded_smd_covariates": [], "policy_comparison": {}, "gate_status": "blocked",
              "gate_reasons": [{"code": "UPSTREAM_COHORT_NOT_PRESENT"}],
              "upstream": upstream, "nco_red_alert": nco_red, "regulatory_crosswalk": _crosswalk(), "effect_output": None}
    if write:
        _write_report(root, report)
    return report


def audit_run_dir(run_dir: Path, *, expected_run_id: str | None = None, write: bool = True) -> dict:
    assert_enabled()
    root = Path(run_dir)
    if root.is_symlink() or not root.is_dir():
        raise ContractError("RUN_NOT_FOUND", "run directory is unavailable")
    status_file = root / "status.json"
    status = _read_run_json(status_file, missing_code="RUN_NOT_FOUND", invalid_code="INVALID_ATTRITION_COHORT")
    run_id = expected_run_id or status.get("run_id") or root.name
    if expected_run_id and status.get("run_id") != expected_run_id:
        raise ContractError("RUN_NOT_FOUND", "run identity mismatch")
    if status.get("project_mode") != "synthetic_only" or status.get("source_mode", "synthetic_only") != "synthetic_only":
        raise ContractError("ATTRITION_SYNTHETIC_ONLY", "run must be synthetic_only")
    freeze_path = root / "frozen_design.json"
    digest = None
    if freeze_path.is_symlink():
        raise ContractError("PATH_TRAVERSAL_BLOCKED", "symlinked freeze receipt")
    if freeze_path.is_file():
        receipt = _read_run_json(freeze_path, missing_code="DESIGN_STORE_INVALID", invalid_code="DESIGN_STORE_INVALID")
        try:
            digest = frozen_digest(receipt.get("normalized_protocol"), receipt.get("design_declarations"))
        except (TypeError, ValueError, KeyError) as exc:
            raise ContractError("DESIGN_STORE_INVALID", "frozen receipt is invalid") from exc
        if digest != receipt.get("frozen_protocol_sha256") or (status.get("frozen_protocol_sha256") and status["frozen_protocol_sha256"] != digest):
            raise ContractError("DESIGN_STORE_INVALID", "frozen protocol digest mismatch")
        protocol = receipt.get("normalized_protocol")
    else:
        if status.get("frozen_protocol_sha256"):
            raise ContractError("DESIGN_STORE_INVALID", "frozen receipt missing")
        protocol_path = root / "normalized_protocol.json"
        if protocol_path.is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", "protocol is symlinked")
        if not protocol_path.is_file():
            protocol_path = root / "protocol.json"
        if protocol_path.is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", "protocol is symlinked")
        legacy_path = root / "screen" / "eligibility_attrition.csv"
        if (root / "screen").is_symlink() or legacy_path.is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", "legacy screening receipt is symlinked")
        if not protocol_path.is_file() and legacy_path.is_file():
            return _legacy_report(root, run_id, digest, None, write=write)
        protocol = _read_run_json(protocol_path, missing_code="INVALID_ATTRITION_COHORT", invalid_code="INVALID_ATTRITION_COHORT")
    if not isinstance(protocol, dict):
        raise ContractError("DESIGN_STORE_INVALID", "frozen protocol must be an object")
    if protocol.get("project_mode") != "synthetic_only" or protocol.get("source_mode", "synthetic_only") != "synthetic_only":
        raise ContractError("ATTRITION_SYNTHETIC_ONLY", "protocol must be synthetic_only")
    cohort = root / "cohort" / "cohort.csv"
    if (root / "cohort").is_symlink():
        raise ContractError("PATH_TRAVERSAL_BLOCKED", "cohort directory is symlinked")
    if cohort.is_symlink():
        raise ContractError("PATH_TRAVERSAL_BLOCKED", "cohort.csv is symlinked")
    if not cohort.is_file():
        cohort = root / "cohort.csv"
    if cohort.is_symlink():
        raise ContractError("PATH_TRAVERSAL_BLOCKED", "cohort.csv is symlinked")
    if not cohort.is_file():
        return _legacy_report(root, run_id, digest, protocol, write=write)
    if digest is None:
        raise ContractError("DESIGN_NOT_FROZEN", "attrition audit requires a run-bound frozen design receipt")
    try:
        _rules(protocol)
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("INVALID_ATTRITION_AUDIT", "frozen protocol eligibility rules are invalid") from exc
    try:
        with cohort.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ContractError("INVALID_ATTRITION_COHORT", "cohort.csv is unreadable") from exc
    upstream, nco_red = _run_bound_receipts(root)
    try:
        report = audit_rows(protocol, rows, run_id=run_id, frozen_protocol_sha256=digest, upstream=upstream, nco_red_alert=nco_red)
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("INVALID_ATTRITION_COHORT", "frozen protocol or cohort fields are invalid") from exc
    if write:
        _write_report(root, report)
    return report
