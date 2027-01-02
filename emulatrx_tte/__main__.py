"""Command-line entry point for emulatrx_tte (validate-protocol, render-protocol, export-clinical-summary, tipping-contour, synth, diagnose, estimate, run-synthetic, run-simulated, run-user-cohort, validate-ccw, synth-ccw, run-ccw-synthetic, benchmark-rct)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

from ._common import (
    ALLOWED_SOURCE_MODES,
    ContractError,
    GateBlockedError,
    is_synthetic_instance_only,
    read_strict_json,
    validate_synthetic_instance_env,
)
from .ccw import (
    generate_synthetic_ccw_cohort,
    run_ccw_synthetic_pipeline,
    validate_ccw_protocol,
)
from .cohort_ingest import ingest_user_cohort
from .competing_risks import ALLOWED_CENSORING_IPCW, estimate_competing_risks
from .diagnostics import diagnose_cohort
from .pipeline import (
    run_simulated_cohort_pipeline,
    run_synthetic_pipeline,
    run_user_cohort_pipeline,
)
from .protocol import validate_protocol_command
from .protocol_doc import attach_protocol_documents_to_bundle_dir, render_protocol_command
from .executive_dossier import attach_executive_dossier_to_bundle_dir, export_clinical_summary_command
from .synthetic import generate_synthetic_cohort
from .subgroup_hte import subgroup_hte_command
from .tipping_point import attach_tipping_contour_to_bundle_dir, tipping_contour_command
from .weighting import ALLOWED_WEIGHT_METHODS


def _parse_strict_cli_int(raw: str) -> int:
    try:
        return int(raw, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: '{raw}'") from exc


def _assert_cli_cohort_syn_ids(cohort_path: Path) -> None:
    """Reject any CLI cohort CSV lacking SYN-* subject IDs across ALL recognized ID columns when hardlocked."""
    import csv

    explicit_id_cols = {
        "synthetic_case_id",
        "subject_id",
        "__subject_id",
        "deid_patient_id",
        "case_no",
        "patient_id",
        "id",
    }
    try:
        with cohort_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            raw_headers = next(reader, None)
            if not raw_headers:
                raise ContractError("SYNTHETIC_INSTANCE_ONLY", "纯合成隔离实例拒绝读取空表头外部队列文件。")
            matched_id_cols = [
                (idx, str(col).strip())
                for idx, col in enumerate(raw_headers)
                if str(col).strip().lower() in explicit_id_cols
            ]
            if not matched_id_cols:
                raise ContractError(
                    "SYNTHETIC_INSTANCE_ONLY",
                    f"纯合成隔离实例拒绝缺少显式受试者标识列的外部队列文件（{cohort_path.name}）。",
                )
            expected_width = len(raw_headers)
            rows_seen = 0
            for row in reader:
                rows_seen += 1
                if len(row) != expected_width:
                    raise ContractError(
                        "SYNTHETIC_INSTANCE_ONLY",
                        f"纯合成隔离实例拒绝列数不一致的外部队列行（第 {rows_seen} 行）。",
                    )
                for col_idx, col_label in matched_id_cols:
                    val = str(row[col_idx]).strip()
                    if not re.fullmatch(r"SYN-[A-Za-z0-9_-]+", val):
                        raise ContractError(
                            "SYNTHETIC_INSTANCE_ONLY",
                            f"纯合成隔离实例拒绝非 SYN-* 受试者标识（列 {col_label}: {val!r}）。",
                        )
            if rows_seen == 0:
                raise ContractError("SYNTHETIC_INSTANCE_ONLY", "纯合成隔离实例拒绝空队列文件。")
    except ContractError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ContractError("SYNTHETIC_INSTANCE_ONLY", f"纯合成隔离实例拒绝解析外部队列文件：{exc}") from exc


def _assert_cli_ingest_manifest_syn(manifest_path: Path) -> None:
    from .sample_cohorts import builtin_syn_sample_digests

    _, man_obj = read_strict_json(manifest_path, max_bytes=256 * 1024)
    allowed_shas = {sha for _f, sha in builtin_syn_sample_digests().values()}
    if str(man_obj.get("input_sha256") or "") not in allowed_shas:
        raise ContractError(
            "SYNTHETIC_INSTANCE_ONLY",
            "纯合成隔离实例拒绝使用非内置 SYN-* 样表派生的 ingest_manifest。",
        )


def main(argv: list[str] | None = None) -> int:
    validate_synthetic_instance_env()
    parser = argparse.ArgumentParser(prog="python -m emulatrx_tte")
    subparsers = parser.add_subparsers(dest="command", required=True)

    vp = subparsers.add_parser(
        "validate-protocol",
        help="Validate a TTE v1 protocol JSON and check observable structural/timestamp rules",
    )
    vp.add_argument("--protocol", type=Path, required=True)
    vp.add_argument("--out", type=Path, required=True)

    rp = subparsers.add_parser(
        "render-protocol",
        help="Deterministically render a Chinese clinical TTE study design protocol (Markdown + offline HTML)",
    )
    rp.add_argument("--protocol", type=Path, required=True)
    rp.add_argument("--ingest-manifest", type=Path, default=None)
    rp.add_argument("--target-rct", type=Path, default=None)
    rp.add_argument("--out", type=Path, required=True)

    ecs = subparsers.add_parser(
        "export-clinical-summary",
        aliases=["export-executive-dossier"],
        help="Deterministically export a one-page self-contained offline Chinese clinician executive dossier HTML from a run directory",
    )
    ecs.add_argument("--run-dir", type=Path, required=True)
    ecs.add_argument("--benchmark-json", type=Path, default=None)
    ecs.add_argument("--out", type=Path, required=True)

    tc = subparsers.add_parser(
        "tipping-contour",
        help="Compute Ding & VanderWeele 2D (RR_UD, RR_UY) tipping-point contour JSON/SVG with optional baseline covariate benchmarks (S1-Slice 2)",
    )
    tc.add_argument("--rr", type=float, default=None)
    tc.add_argument("--ci-low", type=float, default=None)
    tc.add_argument("--ci-high", type=float, default=None)
    tc.add_argument("--measure-type", default="RR_CIF")
    tc.add_argument("--measure-label", default=None)
    tc.add_argument("--horizon-days", type=float, default=None)
    tc.add_argument("--run-dir", type=Path, default=None)
    tc.add_argument("--benchmarks-json", type=Path, default=None)
    tc.add_argument("--cohort", type=Path, default=None)
    tc.add_argument("--protocol", type=Path, default=None)
    tc.add_argument("--no-benchmarks", action="store_true", default=False)
    tc.add_argument("--out-json", type=Path, default=None)
    tc.add_argument("--out-svg", type=Path, default=None)

    sh = subparsers.add_parser("subgroup-hte", help="Prespecified synthetic-only subgroup OW/CIF forest plot")
    sh.add_argument("--protocol", type=Path, required=True)
    sh.add_argument("--cohort", type=Path, required=True)
    sh.add_argument("--out-dir", type=Path, required=True)
    sh.add_argument("--seed", type=_parse_strict_cli_int, default=42)
    sh.add_argument("--bootstrap-iterations", type=_parse_strict_cli_int, default=100)
    sh.add_argument("--data-mode", default="synthetic_only", choices=sorted(ALLOWED_SOURCE_MODES))

    sy = subparsers.add_parser(
        "synth",
        help="Generate a seeded, purely synthetic competing-risks / multi-arm TTE cohort",
    )
    sy.add_argument("--protocol", type=Path, required=True)
    sy.add_argument("--seed", type=_parse_strict_cli_int, required=True)
    sy.add_argument("--cases", type=_parse_strict_cli_int, required=True)
    sy.add_argument("--dgp-params", type=Path, default=None)
    sy.add_argument("--out", type=Path, required=True)

    dg = subparsers.add_parser(
        "diagnose",
        help="Run landmark slicing, propensity/overlap weighting, balance/ESS diagnostics, and gate checks",
    )
    dg.add_argument("--protocol", type=Path, required=True)
    dg.add_argument("--cohort", type=Path, required=True)
    dg.add_argument(
        "--weight-method",
        required=True,
        choices=sorted(ALLOWED_WEIGHT_METHODS),
    )
    dg.add_argument("--truncate-quantiles", default=None)
    dg.add_argument("--covariate-offsets", type=Path, default=None)
    dg.add_argument("--out", type=Path, required=True)

    es = subparsers.add_parser(
        "estimate",
        help="Run fail-closed weighted competing-risks survival analysis (CIF, Fine-Gray sHR, Cox csHR, E-value)",
    )
    es.add_argument("--protocol", type=Path, required=True)
    es.add_argument("--diagnostics-dir", type=Path, default=None)
    es.add_argument("--weighted-cohort", type=Path, default=None)
    es.add_argument("--seed", type=_parse_strict_cli_int, required=True)
    es.add_argument("--bootstrap-iterations", type=_parse_strict_cli_int, required=True)
    es.add_argument("--horizons", default=None)
    es.add_argument(
        "--censoring-ipcw",
        default="none",
        choices=sorted(ALLOWED_CENSORING_IPCW),
    )
    es.add_argument("--ci-level", type=float, default=0.95)
    es.add_argument(
        "--source-mode",
        default="synthetic_only",
        choices=sorted(ALLOWED_SOURCE_MODES),
    )
    es.add_argument("--ingest-manifest", type=Path, default=None)
    es.add_argument("--out", type=Path, required=True)

    rs = subparsers.add_parser(
        "run-synthetic",
        help="Run end-to-end offline synthetic TTE competing-risks pipeline with SHA-256 audit bundle",
    )
    rs.add_argument("--protocol", type=Path, required=True)
    rs.add_argument("--seed", type=_parse_strict_cli_int, required=True)
    rs.add_argument("--cases", type=_parse_strict_cli_int, required=True)
    rs.add_argument(
        "--weight-method",
        required=True,
        choices=sorted(ALLOWED_WEIGHT_METHODS),
    )
    rs.add_argument("--bootstrap-iterations", type=_parse_strict_cli_int, required=True)
    rs.add_argument("--dgp-params", type=Path, default=None)
    rs.add_argument("--truncate-quantiles", default=None)
    rs.add_argument("--horizons", default=None)
    rs.add_argument(
        "--censoring-ipcw",
        default="none",
        choices=sorted(ALLOWED_CENSORING_IPCW),
    )
    rs.add_argument("--ci-level", type=float, default=0.95)
    rs.add_argument("--out", type=Path, required=True)

    vm = subparsers.add_parser("validate-misclassification-protocol", help="Validate synthetic-only t* outcome misclassification QBA/PBA protocol")
    vm.add_argument("--protocol", type=Path, required=True)
    ve = subparsers.add_parser("validate-exposure-misclassification-protocol", help="Validate synthetic-only time-zero binary exposure misclassification protocol")
    ve.add_argument("--protocol", type=Path, required=True)
    rexp = subparsers.add_parser("run-exposure-misclassification-qba", help="Run synthetic-only time-zero binary exposure QBA/PBA")
    rexp.add_argument("--protocol", type=Path, required=True)
    rexp.add_argument("--out", type=Path, required=True)
    rm = subparsers.add_parser("run-misclassification-qba", help="Run synthetic-only t* outcome misclassification QBA/PBA")
    rm.add_argument("--protocol", type=Path, required=True)
    rm.add_argument("--out", type=Path, required=True)
    rm.add_argument("--upstream-run-dir", type=Path)
    rm.add_argument("--upstream-estimates-json", type=Path)
    rm.add_argument("--upstream-diagnostics-json", type=Path)

    rsim = subparsers.add_parser(
        "run-simulated",
        help="Run no-data target-RCT simulated cohort TTE rehearsal pipeline (source_mode=simulated_cohort)",
    )
    rsim.add_argument("--protocol", type=Path, required=True)
    rsim.add_argument("--seed", type=_parse_strict_cli_int, required=True)
    rsim.add_argument("--cases", type=_parse_strict_cli_int, required=True)
    rsim.add_argument("--weight-method", default="overlap", choices=sorted(ALLOWED_WEIGHT_METHODS))
    rsim.add_argument("--bootstrap-iterations", type=_parse_strict_cli_int, default=100)
    rsim.add_argument("--dgp-params", type=Path, default=None)
    rsim.add_argument("--horizons", default=None)
    rsim.add_argument("--censoring-ipcw", default="none", choices=sorted(ALLOWED_CENSORING_IPCW))
    rsim.add_argument("--ci-level", type=float, default=0.95)
    rsim.add_argument("--out", type=Path, required=True)

    ic = subparsers.add_parser(
        "ingest-cohort",
        help="Ingest and standardize a cohort table according to ColumnMappingSpec",
    )
    ic.add_argument("--cohort", type=Path, required=True)
    ic.add_argument("--mapping", type=Path, required=True, help="Path to ColumnMappingSpec JSON file")
    ic.add_argument("--target-rct", type=Path, default=None, help="Optional Target RCT JSON file")
    ic.add_argument("--out", type=Path, required=True)

    ruc = subparsers.add_parser(
        "run-user-cohort",
        help="Run user-uploaded cohort ingestion, attrition, diagnostics, and TTE estimation (source_mode=user_cohort)",
    )
    ruc.add_argument("--cohort", type=Path, required=True)
    ruc.add_argument("--mapping", type=Path, required=True, help="Path to ColumnMappingSpec JSON file")
    ruc.add_argument("--target-rct", type=Path, default=None, help="Optional Target RCT JSON file")
    ruc.add_argument("--seed", type=_parse_strict_cli_int, default=42)
    ruc.add_argument("--bootstrap-iterations", type=_parse_strict_cli_int, default=100)
    ruc.add_argument("--weight-method", default=None, choices=sorted(ALLOWED_WEIGHT_METHODS))
    ruc.add_argument("--censoring-ipcw", default="none", choices=sorted(ALLOWED_CENSORING_IPCW))
    ruc.add_argument("--ci-level", type=float, default=0.95)
    ruc.add_argument("--out", type=Path, required=True)

    vc = subparsers.add_parser(
        "validate-ccw",
        help="Validate a tte-ccw-v1 grace-period CCW protocol JSON and anti-time-travel rules",
    )
    vc.add_argument("--protocol", type=Path, required=True)
    vc.add_argument("--out", type=Path, required=True)

    sc = subparsers.add_parser(
        "synth-ccw",
        help="Generate a seeded synthetic delayed-initiation competing-risks cohort and counterfactual truth",
    )
    sc.add_argument("--protocol", type=Path, required=True)
    sc.add_argument("--seed", type=_parse_strict_cli_int, required=True)
    sc.add_argument("--cases", type=_parse_strict_cli_int, required=True)
    sc.add_argument("--dgp-params", type=Path, default=None)
    sc.add_argument("--out", type=Path, required=True)

    rc = subparsers.add_parser(
        "run-ccw-synthetic",
        help="Run end-to-end synthetic bilateral grace-period CCW benchmark with HTML comparison report",
    )
    rc.add_argument("--protocol", type=Path, required=True)
    rc.add_argument("--seed", type=_parse_strict_cli_int, required=True)
    rc.add_argument("--cases", type=_parse_strict_cli_int, required=True)
    rc.add_argument("--bootstrap-iterations", type=_parse_strict_cli_int, default=200)
    rc.add_argument("--dgp-params", type=Path, default=None)
    rc.add_argument("--ci-level", type=float, default=0.95)
    rc.add_argument("--out", type=Path, required=True)

    br = subparsers.add_parser(
        "benchmark-rct",
        help="Benchmark a finished TTE against public RCT aggregates and optional negative-control diagnostics",
    )
    br.add_argument("--output-dir", type=Path, required=True)
    br.add_argument("--nct-id", default="NCT01243424")
    br.add_argument("--synthetic-demo", choices=("hidden_bias", "clean_null"), default=None)
    br.add_argument("--seed", type=_parse_strict_cli_int, default=20261125)
    br.add_argument("--n", type=_parse_strict_cli_int, default=2500)
    br.add_argument("--tte-result-json", type=Path, default=None)
    br.add_argument("--alignment-json", type=Path, default=None)
    br.add_argument("--study-json", type=Path, default=None)
    br.add_argument("--curated-summary-json", type=Path, default=None)
    br.add_argument("--cohort-csv", type=Path, default=None)
    br.add_argument("--treatment-col", default="treatment")
    br.add_argument("--outcome-col", default="outcome_event")
    br.add_argument("--weights-col", default="analysis_weight")
    br.add_argument("--negative-control-outcome-col", default=None)
    br.add_argument("--negative-control-time-col", default=None)

    serve = subparsers.add_parser(
        "mcp-serve",
        help="Serve the MCP registry, including RCT benchmarking, over stdio JSON-RPC",
    )
    serve.add_argument("--runs-dir", type=Path, default=Path("/tmp/emulatrx-mcp-stdio-runs"))
    serve.add_argument("--allow-ingest-dir", action="append", default=None)
    serve.add_argument(
        "--user-namespace",
        default=os.environ.get("EMULATRX_DEFAULT_USER_NAMESPACE", "default"),
        help="Namespace for stdio MCP calls (or set EMULATRX_DEFAULT_USER_NAMESPACE). Named users are stored under users/<namespace>/.",
    )

    vs = subparsers.add_parser("validate-sequential-protocol", help="Validate synthetic sequential target-trial protocol")
    vs.add_argument("--protocol", type=Path, required=True)
    ss = subparsers.add_parser("synth-sequential", help="Generate synthetic person-period cohort")
    ss.add_argument("--protocol", type=Path, required=True)
    ss.add_argument("--seed", type=_parse_strict_cli_int, default=42)
    ss.add_argument("--cases", type=_parse_strict_cli_int, default=500)
    ss.add_argument("--out", type=Path, required=True)
    rs = subparsers.add_parser("run-sequential", help="Run synthetic sequential target trials")
    rs.add_argument("--protocol", type=Path, required=True)
    rs.add_argument("--cohort", type=Path, required=True)
    rs.add_argument("--out", type=Path, required=True)

    vg = subparsers.add_parser("validate-gformula-protocol")
    vg.add_argument("--protocol", type=Path, required=True)
    sg = subparsers.add_parser("synth-gformula")
    sg.add_argument("--protocol", type=Path, required=True)
    sg.add_argument("--seed", type=_parse_strict_cli_int, default=42)
    sg.add_argument("--cases", type=_parse_strict_cli_int, default=500)
    sg.add_argument("--out", type=Path, required=True)
    rg = subparsers.add_parser("run-gformula")
    rg.add_argument("--protocol", type=Path, required=True)
    rg.add_argument("--cohort", type=Path, required=True)
    rg.add_argument("--out", type=Path, required=True)

    vl = subparsers.add_parser("validate-ltmle-protocol")
    vl.add_argument("--protocol", type=Path, required=True)
    sl = subparsers.add_parser("synth-ltmle")
    sl.add_argument("--protocol", type=Path, required=True)
    sl.add_argument("--seed", type=_parse_strict_cli_int, default=42)
    sl.add_argument("--cases", type=_parse_strict_cli_int, default=500)
    sl.add_argument("--out", type=Path, required=True)
    rl = subparsers.add_parser("run-ltmle")
    rl.add_argument("--protocol", type=Path, required=True)
    rl.add_argument("--cohort", type=Path, required=True)
    rl.add_argument("--out", type=Path, required=True)

    vt = subparsers.add_parser(
        "validate-transportability-protocol",
        help="Validate synthetic-only target-population transportability (IOSW/OR/DR) protocol",
    )
    vt.add_argument("--protocol", type=Path, required=True)
    st = subparsers.add_parser(
        "synth-transportability",
        help="Generate synthetic SYN-S1-* source and SYN-S0-* target cohorts for transportability",
    )
    st.add_argument("--protocol", type=Path, required=True)
    st.add_argument("--out", type=Path, required=True)
    rt = subparsers.add_parser(
        "transportability",
        aliases=["transport-iosw"],
        help="Run synthetic-only target-population transportability (IOSW/OR/DR) with positivity & ESS gates",
    )
    rt.add_argument("--protocol", type=Path, required=True)
    rt.add_argument("--out", type=Path, required=True)
    rt.add_argument("--source-cohort", type=Path, default=None)
    rt.add_argument("--target-cohort", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "mcp-serve":
        from emulatrx_preview.user_context import CURRENT_USER_NAMESPACE, InvalidUserNamespace, coerce_user_namespace

        try:
            namespace = coerce_user_namespace(args.user_namespace)
        except InvalidUserNamespace as exc:
            parser.error(str(exc))
        if is_synthetic_instance_only():
            if args.allow_ingest_dir:
                raise RuntimeError(
                    "SYNTHETIC_ISOLATION_VIOLATION: --allow-ingest-dir is forbidden when EMULATRX_SYNTHETIC_INSTANCE_ONLY=1"
                )
            if namespace != "default":
                raise RuntimeError(
                    "SYNTHETIC_ISOLATION_VIOLATION: non-default --user-namespace is forbidden when EMULATRX_SYNTHETIC_INSTANCE_ONLY=1"
                )
        CURRENT_USER_NAMESPACE.set(namespace)
        runs_dir = args.runs_dir.expanduser()
        allow = [Path(item).expanduser().resolve() for item in (args.allow_ingest_dir or [])]
        from .mcp_server import make_stdio_server
        server = make_stdio_server(runs_dir, allow_ingest_dirs=allow)
        server.run(transport="stdio")
        return 0

    try:
        synth_only = is_synthetic_instance_only()
        if args.command == "validate-misclassification-protocol":
            from .misclassification_qba import validate_misclassification_protocol
            _, protocol = read_strict_json(args.protocol)
            validate_misclassification_protocol(protocol)
            result, exit_code = {"status": "valid", "data_mode": "synthetic_only"}, 0
        elif args.command == "validate-exposure-misclassification-protocol":
            from .exposure_misclassification_qba import validate_exposure_misclassification_protocol
            _, protocol = read_strict_json(args.protocol)
            validate_exposure_misclassification_protocol(protocol)
            result, exit_code = {"status": "valid", "data_mode": "synthetic_only"}, 0
        elif args.command == "run-exposure-misclassification-qba":
            from .exposure_misclassification_qba import run_exposure_misclassification_qba
            result, exit_code = run_exposure_misclassification_qba(args.protocol, args.out), 0
        elif args.command == "validate-transportability-protocol":
            from .transportability import assert_transportability_enabled, validate_transportability_protocol
            assert_transportability_enabled()
            _, protocol = read_strict_json(args.protocol)
            validate_transportability_protocol(protocol)
            result, exit_code = {"status": "valid", "data_mode": "synthetic_only"}, 0
        elif args.command == "synth-transportability":
            from .transportability import synth_transportability_cohorts
            result, exit_code = synth_transportability_cohorts(args.protocol, args.out), 0
        elif args.command in ("transportability", "transport-iosw"):
            from .transportability import run_transportability
            result, exit_code = (
                run_transportability(
                    args.protocol,
                    args.out,
                    source_cohort_path=args.source_cohort,
                    target_cohort_path=args.target_cohort,
                ),
                0,
            )
        elif args.command == "run-misclassification-qba":
            from .misclassification_qba import run_misclassification_qba
            upstream_status = None
            upstream_estimates = upstream_diagnostics = None
            direct_aggregate = args.upstream_estimates_json is not None or args.upstream_diagnostics_json is not None
            if direct_aggregate and (args.upstream_run_dir is not None or args.upstream_estimates_json is None or args.upstream_diagnostics_json is None):
                raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", "provide both aggregate JSON files or one upstream run directory")
            if args.upstream_run_dir is not None:
                _, upstream_status = read_strict_json(args.upstream_run_dir / "status.json")
                if upstream_status.get("gate_status") == "passed":
                    estimates_path = args.upstream_run_dir / "estimates" / "estimates.json"
                    diagnostics_path = args.upstream_run_dir / "diagnostics" / "diagnostics_summary.json"
                    if not estimates_path.is_file():
                        estimates_path = args.upstream_run_dir / "estimates.json"
                    if not diagnostics_path.is_file():
                        diagnostics_path = args.upstream_run_dir / "diagnostics_summary.json"
                    _, upstream_estimates = read_strict_json(estimates_path, max_bytes=2 * 1024 * 1024)
                    _, upstream_diagnostics = read_strict_json(diagnostics_path, max_bytes=2 * 1024 * 1024)
            elif direct_aggregate:
                _, upstream_estimates = read_strict_json(args.upstream_estimates_json, max_bytes=2 * 1024 * 1024)
                _, upstream_diagnostics = read_strict_json(args.upstream_diagnostics_json, max_bytes=2 * 1024 * 1024)
                upstream_status = {"source_mode": upstream_estimates.get("source_mode"),
                                   "gate_status": upstream_diagnostics.get("gate_status")}
            result, exit_code = run_misclassification_qba(args.protocol, args.out, upstream_status=upstream_status,
                                                           upstream_estimates=upstream_estimates,
                                                           upstream_diagnostics=upstream_diagnostics), 0
        elif args.command == "validate-ltmle-protocol":
            from .ltmle import validate_ltmle_protocol
            _, protocol = read_strict_json(args.protocol)
            validate_ltmle_protocol(protocol)
            result, exit_code = {"status": "valid"}, 0
        elif args.command == "synth-ltmle":
            from .ltmle import generate_synthetic_ltmle_cohort
            result, exit_code = generate_synthetic_ltmle_cohort(args.protocol,args.seed,args.cases,args.out), 0
        elif args.command == "run-ltmle":
            from .ltmle import run_ltmle
            result, exit_code = run_ltmle(args.protocol,args.cohort,args.out)
        elif args.command == "validate-gformula-protocol":
            from .gformula import validate_gformula_protocol
            _, protocol = read_strict_json(args.protocol)
            validate_gformula_protocol(protocol)
            result, exit_code = {"status": "valid"}, 0
        elif args.command == "synth-gformula":
            from .gformula import generate_synthetic_gformula_cohort
            result, exit_code = generate_synthetic_gformula_cohort(args.protocol,args.seed,args.cases,args.out), 0
        elif args.command == "run-gformula":
            from .gformula import run_gformula
            result, exit_code = run_gformula(args.protocol, args.cohort, args.out)
        elif args.command == "validate-sequential-protocol":
            from .sequential_trials import validate_sequential_protocol
            _, protocol = read_strict_json(args.protocol)
            validate_sequential_protocol(protocol)
            result, exit_code = {"status": "valid"}, 0
        elif args.command == "run-sequential":
            from .sequential_trials import run_sequential
            result, exit_code = run_sequential(args.protocol, args.cohort, args.out), 0
        elif args.command == "synth-sequential":
            from .sequential_trials import synth_sequential
            result, exit_code = synth_sequential(args.protocol, args.seed, args.cases, args.out), 0
        elif args.command == "validate-protocol":
            result = validate_protocol_command(args.protocol, args.out)
            exit_code = 0
        elif args.command == "render-protocol":
            if synth_only and args.ingest_manifest is not None:
                _assert_cli_ingest_manifest_syn(args.ingest_manifest)
            result = render_protocol_command(
                args.protocol,
                args.out,
                ingest_manifest_path=args.ingest_manifest,
                target_rct_path=args.target_rct,
            )
            exit_code = 0
        elif args.command in ("export-clinical-summary", "export-executive-dossier"):
            if synth_only:
                for rel_ing in ("ingest_manifest.json", "bundle/ingest_manifest.json"):
                    ing_cand = args.run_dir / rel_ing
                    if ing_cand.is_file() and not ing_cand.is_symlink():
                        _assert_cli_ingest_manifest_syn(ing_cand)
                for rel_csv in (
                    "cohort.csv",
                    "cohort/cohort.csv",
                    "screen/eligible_cohort.csv",
                    "standardized_cohort.csv",
                    "bundle/standardized_cohort.csv",
                    "bundle/cohort.csv",
                    "weighted_cohort.csv",
                    "diagnostics/weighted_cohort.csv",
                    "bundle/weighted_cohort.csv",
                ):
                    csv_cand = args.run_dir / rel_csv
                    if csv_cand.is_file() and not csv_cand.is_symlink():
                        _assert_cli_cohort_syn_ids(csv_cand)
            result = export_clinical_summary_command(
                args.run_dir,
                args.out,
                benchmark_json_path=args.benchmark_json,
            )
            exit_code = 0
        elif args.command == "tipping-contour":
            if synth_only:
                if args.cohort is not None:
                    _assert_cli_cohort_syn_ids(args.cohort)
                if args.run_dir is not None and args.run_dir.is_dir() and not args.run_dir.is_symlink():
                    for rel_ing in ("ingest_manifest.json", "bundle/ingest_manifest.json"):
                        ing_cand = args.run_dir / rel_ing
                        if ing_cand.is_file() and not ing_cand.is_symlink():
                            _assert_cli_ingest_manifest_syn(ing_cand)
                    for rel_csv in (
                        "cohort.csv",
                        "cohort/cohort.csv",
                        "screen/eligible_cohort.csv",
                        "standardized_cohort.csv",
                        "bundle/standardized_cohort.csv",
                        "bundle/cohort.csv",
                        "weighted_cohort.csv",
                        "diagnostics/weighted_cohort.csv",
                        "bundle/weighted_cohort.csv",
                    ):
                        csv_cand = args.run_dir / rel_csv
                        if csv_cand.is_file() and not csv_cand.is_symlink():
                            _assert_cli_cohort_syn_ids(csv_cand)
            result = tipping_contour_command(
                rr=args.rr,
                ci_low=args.ci_low,
                ci_high=args.ci_high,
                measure_type=args.measure_type,
                measure_label=args.measure_label,
                horizon_days=args.horizon_days,
                run_dir=args.run_dir,
                benchmarks_json=args.benchmarks_json,
                cohort_csv=args.cohort,
                protocol_json=args.protocol,
                no_benchmarks=bool(args.no_benchmarks),
                out_json=args.out_json,
                out_svg=args.out_svg,
            )
            exit_code = 0
        elif args.command == "subgroup-hte":
            result = subgroup_hte_command(args.protocol, args.cohort, args.out_dir,
                                          seed=args.seed, bootstrap_iterations=args.bootstrap_iterations,
                                          data_mode=args.data_mode)
            exit_code = 0
        elif args.command == "synth":
            result = generate_synthetic_cohort(
                args.protocol,
                seed=args.seed,
                cases=args.cases,
                out_dir=args.out,
                dgp_params_path=args.dgp_params,
            )
            exit_code = 0
        elif args.command == "diagnose":
            if synth_only:
                _assert_cli_cohort_syn_ids(args.cohort)
            result, exit_code = diagnose_cohort(
                args.protocol,
                args.cohort,
                weight_method=args.weight_method,
                out_dir=args.out,
                truncate_quantiles=args.truncate_quantiles,
                covariate_day_offsets=args.covariate_offsets,
            )
        elif args.command == "estimate":
            if synth_only:
                if args.source_mode == "user_cohort":
                    if args.ingest_manifest is None:
                        raise ContractError(
                            "SYNTHETIC_INSTANCE_ONLY",
                            "纯合成隔离实例要求 user_cohort 估计必须携带已验证 SYN-* ingest_manifest。",
                        )
                    _assert_cli_ingest_manifest_syn(args.ingest_manifest)
                if args.weighted_cohort is not None:
                    _assert_cli_cohort_syn_ids(args.weighted_cohort)
                elif args.diagnostics_dir is not None and (args.diagnostics_dir / "weighted_cohort.csv").is_file():
                    _assert_cli_cohort_syn_ids(args.diagnostics_dir / "weighted_cohort.csv")
            result = estimate_competing_risks(
                args.protocol,
                diagnostics_dir=args.diagnostics_dir,
                weighted_cohort_path=args.weighted_cohort,
                seed=args.seed,
                bootstrap_iterations=args.bootstrap_iterations,
                out_dir=args.out,
                horizons_days=args.horizons,
                censoring_ipcw=args.censoring_ipcw,
                ci_level=args.ci_level,
                source_mode=args.source_mode,
                ingest_manifest_path=args.ingest_manifest,
            )
            exit_code = 0
        elif args.command == "run-simulated":
            result, exit_code = run_simulated_cohort_pipeline(
                args.protocol,
                seed=args.seed,
                cases=args.cases,
                weight_method=args.weight_method,
                bootstrap_iterations=args.bootstrap_iterations,
                out_dir=args.out,
                dgp_params_path=args.dgp_params,
                horizons_days=args.horizons,
                censoring_ipcw=args.censoring_ipcw,
                ci_level=args.ci_level,
            )
        elif args.command == "ingest-cohort":
            _, mapping_obj = read_strict_json(args.mapping, io_error_code="MAPPING_IO_ERROR")
            rct_obj = None
            if args.target_rct is not None:
                _, rct_obj = read_strict_json(args.target_rct, io_error_code="TARGET_RCT_IO_ERROR")
            result = ingest_user_cohort(
                args.cohort,
                mapping_obj,
                out_dir=args.out,
                target_rct=rct_obj,
            )
            exit_code = 0
        elif args.command == "run-user-cohort":
            _, mapping_obj = read_strict_json(args.mapping, io_error_code="MAPPING_IO_ERROR")
            rct_obj = None
            if args.target_rct is not None:
                _, rct_obj = read_strict_json(args.target_rct, io_error_code="TARGET_RCT_IO_ERROR")
            result, exit_code = run_user_cohort_pipeline(
                args.cohort,
                mapping_obj,
                out_dir=args.out,
                target_rct=rct_obj,
                seed=args.seed,
                bootstrap_iterations=args.bootstrap_iterations,
                weight_method=args.weight_method,
                censoring_ipcw=args.censoring_ipcw,
                ci_level=args.ci_level,
            )
        elif args.command == "validate-ccw":
            result = validate_ccw_protocol(args.protocol, args.out)
            exit_code = 0
        elif args.command == "synth-ccw":
            result = generate_synthetic_ccw_cohort(
                args.protocol,
                seed=args.seed,
                n_cases=args.cases,
                dgp_params=args.dgp_params,
                out_dir=args.out,
            )
            exit_code = 0
        elif args.command == "benchmark-rct":
            from .benchmarking import (
                execute_benchmark_request,
                is_benchmarking_enabled,
                run_synthetic_benchmark_demo,
                write_benchmark_report,
            )

            if not is_benchmarking_enabled():
                print("BENCHMARKING_FEATURE_DISABLED: benchmarking is turned off", file=sys.stderr)
                return 2
            if args.synthetic_demo:
                result = run_synthetic_benchmark_demo(
                    args.synthetic_demo,
                    nct_id=args.nct_id,
                    n=args.n,
                    seed=args.seed,
                )
            else:
                if args.tte_result_json is None or args.alignment_json is None:
                    raise ContractError(
                        "MISSING_BENCHMARK_INPUT",
                        "benchmark-rct requires --synthetic-demo or both --tte-result-json and --alignment-json",
                    )
                _, tte_result = read_strict_json(args.tte_result_json, max_bytes=2_000_000)
                _, alignment = read_strict_json(args.alignment_json, max_bytes=2_000_000)
                study_json = None
                curated = None
                if args.study_json is not None:
                    _, study_json = read_strict_json(args.study_json, max_bytes=2_000_000)
                if args.curated_summary_json is not None:
                    _, curated = read_strict_json(args.curated_summary_json, max_bytes=2_000_000)
                cohort = None
                weights = None
                if args.cohort_csv is not None:
                    if synth_only:
                        _assert_cli_cohort_syn_ids(args.cohort_csv)
                    import pandas as pd

                    cohort = pd.read_csv(args.cohort_csv)
                    if args.weights_col not in cohort.columns:
                        raise ContractError("INVALID_WEIGHTS", f"cohort is missing weights column {args.weights_col}")
                    weights = cohort[args.weights_col].to_numpy()
                result = execute_benchmark_request(
                    {
                        "nct_id": args.nct_id,
                        "tte_result": tte_result,
                        "alignment_audit": alignment,
                        "study_json": study_json,
                        "curated_published_summary": curated,
                        "treatment_col": args.treatment_col,
                        "outcome_col": args.outcome_col,
                        "negative_control_outcome_col": args.negative_control_outcome_col,
                        "negative_control_time_col": args.negative_control_time_col,
                    },
                    cohort=cohort,
                    weights=weights,
                )
            write_benchmark_report(result, args.output_dir)
            exit_code = 0
        elif args.command == "run-ccw-synthetic":
            result, exit_code = run_ccw_synthetic_pipeline(
                args.protocol,
                seed=args.seed,
                n_cases=args.cases,
                bootstrap_iterations=args.bootstrap_iterations,
                dgp_params=args.dgp_params,
                ci_level=args.ci_level,
                out_dir=args.out,
            )
            if exit_code in (0, 3):
                attach_protocol_documents_to_bundle_dir(args.out)
                if exit_code == 0:
                    attach_tipping_contour_to_bundle_dir(args.out)
                attach_executive_dossier_to_bundle_dir(args.out)
        else:
            result, exit_code = run_synthetic_pipeline(
                args.protocol,
                seed=args.seed,
                cases=args.cases,
                weight_method=args.weight_method,
                bootstrap_iterations=args.bootstrap_iterations,
                out_dir=args.out,
                dgp_params_path=args.dgp_params,
                truncate_quantiles=args.truncate_quantiles,
                horizons_days=args.horizons,
                censoring_ipcw=args.censoring_ipcw,
                ci_level=args.ci_level,
            )
    except ContractError as exc:
        msg = str(exc)
        err_text = msg if msg.startswith(f"{exc.code}:") else f"{exc.code}: {msg}"
        if args.command in (
            "run-misclassification-qba",
            "validate-misclassification-protocol",
            "validate-exposure-misclassification-protocol",
            "run-exposure-misclassification-qba",
            "validate-transportability-protocol",
            "synth-transportability",
            "transportability",
            "transport-iosw",
        ):
            print(json.dumps({"code": exc.code, "error_code": exc.code, "error": err_text},
                             ensure_ascii=False, sort_keys=True), file=sys.stderr)
        else:
            print(err_text, file=sys.stderr)
        return 2
    except GateBlockedError as exc:
        codes = ", ".join(f["code"] for f in exc.gate_failures)
        print(f"ESTIMATE_GATE_BLOCKED: {exc.code}: {exc} [{codes}]", file=sys.stderr)
        blocked_payload = {
            "status": "estimate_gate_blocked",
            "gate_status": "blocked",
            "error_code": exc.code,
            "gate_failures": exc.gate_failures,
        }
        if isinstance(getattr(exc, "diagnostics", None), dict):
            blocked_payload["diagnostics"] = exc.diagnostics
        print(json.dumps(blocked_payload, ensure_ascii=False, sort_keys=True))
        return 3

    if exit_code == 3:
        codes = ", ".join(f["code"] for f in result.get("gate_failures", []))
        print(f"DIAGNOSTIC_GATE_BLOCKED: {codes}", file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
