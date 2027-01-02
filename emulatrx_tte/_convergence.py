"""Shared, reversible optimizer convergence diagnostics and policy boundary for emulatrx_tte.

Governance note (EmulatRx-T149-P05 / Issue #72 / Item 726):
  - Default strict fail-closed handling (Option A: raise GateBlockedError -> CLI exit 3,
    error code ``OPTIMIZER_CONVERGENCE_FAILED``, zero effect output written) is a
    provisional, reversible experimental hypothesis (推荐试验假设 A，非本人最终选型，
    待原周审线程/Item 726 启曈明确定案).
  - Setting ``EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0`` switches cleanly at this single
    policy boundary to Option B (explicit ``RuntimeWarning`` + ``optimizer_converged=false``
    diagnostics + red-banner HTML warning, never silently pretending convergence).
  - Switching the project default between Option A and Option B requires only changing
    ``DEFAULT_STRICT_OPTIMIZER_CONVERGENCE`` here without touching estimator algorithms.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading
import warnings
from typing import Iterator

from ._common import ContractError, GateBlockedError, parse_strict_bool_env


OPTIMIZER_CONVERGENCE_ENV_FLAG = "EMULATRX_STRICT_OPTIMIZER_CONVERGENCE"
OPTIMIZER_CONVERGENCE_ERROR_CODE = "OPTIMIZER_CONVERGENCE_FAILED"

# Provisional reversible experimental default (Option A); flip to False if Option B is chosen.
DEFAULT_STRICT_OPTIMIZER_CONVERGENCE = True

POLICY_MODE_STRICT_OPTION_A = "strict_fail_closed_option_a_provisional"
POLICY_MODE_WARNING_OPTION_B = "degraded_warning_option_b"

_TRACE_STATE = threading.local()


def _safe_json_float(value: float | None) -> tuple[float | None, bool]:
    if value is None:
        return None, False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, False
    if not math.isfinite(num):
        return None, False
    return num, True


def is_strict_optimizer_convergence_enabled(env: dict[str, str] | None = None) -> bool:
    """Return True for Option A (fail-closed exit 3) or False for Option B (explicit warning + optimizer_converged=false)."""
    try:
        return parse_strict_bool_env(
            OPTIMIZER_CONVERGENCE_ENV_FLAG,
            default=DEFAULT_STRICT_OPTIMIZER_CONVERGENCE,
            env=env,
        )
    except RuntimeError as exc:
        raise ContractError(
            "INVALID_CONVERGENCE_POLICY_FLAG",
            f"INVALID_CONVERGENCE_POLICY_FLAG: {exc}",
        ) from exc


@dataclass(frozen=True)
class OptimizerConvergenceRecord:
    estimator: str
    method: str
    optimizer_converged: bool
    nit: int
    grad_norm: float | None
    grad_norm_finite: bool
    param_norm: float | None
    param_norm_finite: bool
    optimizer_status: int
    optimizer_message: str
    policy_mode: str
    warning: str | None = None

    def to_dict(self) -> dict:
        payload = {
            "estimator": self.estimator,
            "method": self.method,
            "optimizer_converged": bool(self.optimizer_converged),
            "nit": int(self.nit),
            "grad_norm": self.grad_norm,
            "grad_norm_finite": bool(self.grad_norm_finite),
            "param_norm": self.param_norm,
            "param_norm_finite": bool(self.param_norm_finite),
            "optimizer_status": int(self.optimizer_status),
            "optimizer_message": str(self.optimizer_message),
            "policy_mode": self.policy_mode,
        }
        if self.warning is not None:
            payload["warning"] = self.warning
        return payload


class ConvergenceTrace:
    """Collects convergence records across nested optimizer calls within a single run."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, record: OptimizerConvergenceRecord) -> None:
        self.records.append(record.to_dict())

    @property
    def failures(self) -> list[dict]:
        return [r for r in self.records if not r.get("optimizer_converged", False)]

    @property
    def all_converged(self) -> bool:
        return len(self.failures) == 0

    @property
    def has_failures(self) -> bool:
        return len(self.failures) > 0


@contextmanager
def convergence_trace_scope() -> Iterator[ConvergenceTrace]:
    """Capture optimizer convergence records for all estimator calls inside the block."""
    stack: list[ConvergenceTrace] = getattr(_TRACE_STATE, "stack", None)
    if stack is None:
        stack = []
        _TRACE_STATE.stack = stack
    trace = ConvergenceTrace()
    stack.append(trace)
    try:
        yield trace
    finally:
        stack.pop()


def _record_in_active_traces(record: OptimizerConvergenceRecord) -> None:
    stack: list[ConvergenceTrace] | None = getattr(_TRACE_STATE, "stack", None)
    if not stack:
        return
    for trace in stack:
        trace.add(record)


def build_convergence_record(
    *,
    estimator: str,
    method: str,
    converged: bool,
    nit: int,
    grad_norm: float | None,
    param_norm: float | None,
    optimizer_status: int,
    optimizer_message: str,
    strict: bool,
) -> OptimizerConvergenceRecord:
    safe_gn, gn_finite = _safe_json_float(grad_norm)
    safe_pn, pn_finite = _safe_json_float(param_norm)
    policy_mode = POLICY_MODE_STRICT_OPTION_A if strict else POLICY_MODE_WARNING_OPTION_B
    warning_msg: str | None = None
    if not converged:
        gn_txt = f"{safe_gn:.6e}" if gn_finite and safe_gn is not None else "non_finite"
        warning_msg = (
            f"Optimizer non-convergence in {estimator} ({method}): "
            f"status={int(optimizer_status)}, nit={int(nit)}, grad_norm={gn_txt}, "
            f"message={optimizer_message} [optimizer_converged=false]"
        )
    return OptimizerConvergenceRecord(
        estimator=estimator,
        method=method,
        optimizer_converged=bool(converged),
        nit=int(nit),
        grad_norm=safe_gn,
        grad_norm_finite=gn_finite,
        param_norm=safe_pn,
        param_norm_finite=pn_finite,
        optimizer_status=int(optimizer_status),
        optimizer_message=str(optimizer_message),
        policy_mode=policy_mode,
        warning=warning_msg,
    )


def handle_optimizer_convergence(
    *,
    estimator: str,
    method: str,
    converged: bool,
    nit: int,
    grad_norm: float | None,
    param_norm: float | None,
    optimizer_status: int,
    optimizer_message: str,
) -> OptimizerConvergenceRecord:
    """Record convergence diagnostics and enforce the configured Option A / Option B policy."""
    strict = is_strict_optimizer_convergence_enabled()
    record = build_convergence_record(
        estimator=estimator,
        method=method,
        converged=converged,
        nit=nit,
        grad_norm=grad_norm,
        param_norm=param_norm,
        optimizer_status=optimizer_status,
        optimizer_message=optimizer_message,
        strict=strict,
    )
    _record_in_active_traces(record)

    if record.optimizer_converged:
        return record

    if strict:
        gn_txt = (
            f"{record.grad_norm:.6e}"
            if record.grad_norm_finite and record.grad_norm is not None
            else "non_finite"
        )
        detail = (
            f"{estimator} ({method}) failed to converge: {record.optimizer_message} "
            f"(optimizer_status={record.optimizer_status}, nit={record.nit}, grad_norm={gn_txt})"
        )
        diag_dict = record.to_dict()
        exc = GateBlockedError(
            OPTIMIZER_CONVERGENCE_ERROR_CODE,
            detail,
            gate_failures=[
                {
                    "code": OPTIMIZER_CONVERGENCE_ERROR_CODE,
                    "detail": f"{OPTIMIZER_CONVERGENCE_ERROR_CODE}: {detail}",
                    "diagnostics": diag_dict,
                }
            ],
        )
        exc.diagnostics = {
            "optimizer_converged": False,
            "optimizer_convergence_diagnostics": diag_dict,
            "nit": record.nit,
            "grad_norm": record.grad_norm,
            "grad_norm_finite": record.grad_norm_finite,
            "param_norm": record.param_norm,
            "param_norm_finite": record.param_norm_finite,
            "optimizer_status": record.optimizer_status,
            "optimizer_message": record.optimizer_message,
            "estimator": record.estimator,
            "method": record.method,
            "policy_mode": record.policy_mode,
        }
        raise exc

    warnings.warn(
        f"OPTIMIZER_CONVERGENCE_WARNING ({OPTIMIZER_CONVERGENCE_ENV_FLAG}=0): {record.warning}",
        RuntimeWarning,
        stacklevel=3,
    )
    return record
