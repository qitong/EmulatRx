"""Read-only prespecified subgroup HTE MCP registration for the stdio TTE server."""

from __future__ import annotations

from ._common import SOURCE_MODE_SYNTHETIC_ONLY, is_synthetic_instance_only
from .protocol import load_and_validate_protocol
from .subgroup_hte import ContractError, GateBlockedError, analyze_subgroup_hte, assert_subgroup_hte_enabled


def register_subgroup_hte_tool(mcp, runner) -> None:
    """Register an aggregate-only deterministic analysis against a persisted synthetic run."""

    @mcp.tool(description="Read-only prespecified synthetic subgroup OW/CIF HTE; returns aggregate results only.")
    def analyze_prespecified_subgroup_hte(run_id: str, seed: int | None = None,
                                         bootstrap_iterations: int | None = None) -> dict:
        assert_subgroup_hte_enabled()
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            status = runner.get(run_id)
            if status.get("project_mode") != SOURCE_MODE_SYNTHETIC_ONLY or status.get("kind") != "synthetic_tte":
                raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "Only completed synthetic_tte runs are eligible")
            if status.get("state") != "completed" or status.get("gate_status") != "passed":
                raise GateBlockedError("SUBGROUP_GATE_BLOCKED", "Overall TTE diagnostic gate did not pass")
            root = runner._path(run_id)
            runner._assert_contained(root)
            if is_synthetic_instance_only():
                from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
                verify_synthetic_run_dir(root)
            protocol_path = runner._assert_run_artifact_contained(root, root / "protocol.json")
            cohort_path = runner._assert_run_artifact_contained(root, root / "screen" / "eligible_cohort.csv")
            if not protocol_path.is_file() or not cohort_path.is_file():
                raise ContractError("RUN_NOT_FOUND", "Screened cohort or protocol was evicted")
            _, protocol = load_and_validate_protocol(protocol_path)
            effective_seed = status.get("seed", 42) if seed is None else seed
            effective_boots = (max(20, min(100, int(status.get("bootstrap_iterations", 100))))
                               if bootstrap_iterations is None else bootstrap_iterations)
            return analyze_subgroup_hte(protocol, cohort_path, data_mode=SOURCE_MODE_SYNTHETIC_ONLY,
                                        overall_gate_passed=True, seed=effective_seed,
                                        bootstrap_iterations=effective_boots)


def register_attrition_audit_tool(mcp, runner) -> None:
    """Expose the same run-bound JSON as CLI and REST; bundle bytes use export_tte_artifact."""
    @mcp.tool(description="Run an outcome-blind synthetic attrition audit against a frozen run; export its Markdown through export_tte_artifact base64_chunk.")
    def run_synthetic_attrition_audit(run_id: str) -> dict:
        from .attrition_audit import assert_enabled
        assert_enabled()
        return runner.attrition_audit(run_id)


def make_stdio_server(runs_dir, *, allow_ingest_dirs=None):
    """Create the shared stdio MCP registry, including subgroup, sequential, g-formula, and LTMLE tools."""
    from mcp.server.fastmcp import FastMCP
    from emulatrx_preview.mcp_tools import register_tools
    from emulatrx_preview.tte_runner import TTERunner

    server = FastMCP("EmulatRx TTE", stateless_http=True, json_response=True)
    register_tools(server, TTERunner(runs_dir), transport="stdio", allow_ingest_dirs=allow_ingest_dirs)
    return server
