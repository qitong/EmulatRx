"""Read-only prespecified subgroup HTE MCP registration for the stdio TTE server."""

from __future__ import annotations

from ._common import ContractError, GateBlockedError, SOURCE_MODE_SYNTHETIC_ONLY, is_synthetic_instance_only
from .protocol import load_and_validate_protocol
from .subgroup_hte import analyze_subgroup_hte, assert_subgroup_hte_enabled


def register_subgroup_hte_tool(mcp, runner) -> None:
    """Register an aggregate-only deterministic analysis against a persisted synthetic run."""

    @mcp.tool(description="Read-only prespecified synthetic subgroup OW/CIF HTE; returns aggregate results only.")
    def analyze_prespecified_subgroup_hte(run_id: str, seed: int = 42) -> dict:
        assert_subgroup_hte_enabled()
        status = runner.get(run_id)
        if status.get("project_mode") != SOURCE_MODE_SYNTHETIC_ONLY or status.get("kind") != "synthetic_tte":
            raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "Only completed synthetic_tte runs are eligible")
        if status.get("state") != "completed" or status.get("gate_status") != "passed":
            raise GateBlockedError("SUBGROUP_GATE_BLOCKED", "Overall TTE diagnostic gate did not pass")
        root = runner._path(run_id)
        if is_synthetic_instance_only():
            from emulatrx_preview.isolation_guard import verify_synthetic_run_dir
            verify_synthetic_run_dir(root)
        protocol_path = root / "protocol.json"
        cohort_path = root / "cohort" / "cohort.csv"
        if protocol_path.is_symlink() or cohort_path.is_symlink():
            raise ContractError("PATH_TRAVERSAL_BLOCKED", "Run inputs must not be symlinks")
        _, protocol = load_and_validate_protocol(protocol_path)
        return analyze_subgroup_hte(protocol, cohort_path, data_mode=SOURCE_MODE_SYNTHETIC_ONLY,
                                    overall_gate_passed=True, seed=seed)
