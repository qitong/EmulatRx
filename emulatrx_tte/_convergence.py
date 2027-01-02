"""Shared, reversible optimizer convergence diagnostics and policy boundary for emulatrx_tte.

Governance note (EmulatRx-T149-P05 / Issue #72 / Plannotator msg_01MBB20C83AZH4C76VHM7CCZ2N):
  - Default strict fail-closed handling (Option A: raise GateBlockedError -> CLI exit 3,
    error code ``OPTIMIZER_CONVERGENCE_FAILED``, zero effect output written, retaining
    structured failure diagnostics) was formally confirmed by the owner on 2027-01-02 19:19 CST
    (Plannotator ``msg_01MBB20C83AZH4C76VHM7CCZ2N``, answering ``q-947d2468``).
  - Setting ``EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0`` serves as the emergency rollback
    switch to Option B (explicit ``RuntimeWarning`` + ``optimizer_converged=false``
    diagnostics + red-banner HTML warning, never silently pretending convergence).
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

# Owner-confirmed Option A default (msg_01MBB20C83AZH4C76VHM7CCZ2N); rollback via env=0.
DEFAULT_STRICT_OPTIMIZER_CONVERGENCE = True

POLICY_MODE_STRICT_OPTION_A = "strict_fail_closed_option_a"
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


def _standardize_design_for_separation(X):
    """Read-only column standardization onto [-1, 1] preserving exact linear span col(X).

    When ``X`` contains a non-zero constant column (e.g., intercept ``1.0``), every non-constant
    column is centered by its midpoint and scaled by half its range onto ``[-1, 1]`` while an
    explicit intercept variable represents all constant shifts, keeping ``{Z @ w + b} == col(X)``
    exactly invariant to arbitrary positive column scaling (from ``1e-300`` to ``1e+300``).
    When ``X`` has no constant column, every non-zero column is scaled by ``max(|col|)`` onto
    ``[-1, 1]`` with no added intercept, keeping ``{Z @ w} == col(X)``.
    """
    import numpy as np

    X_arr = np.asarray(X, dtype=np.float64)
    n, d = X_arr.shape
    col_min = np.min(X_arr, axis=0)
    col_max = np.max(X_arr, axis=0)
    half_span = 0.5 * col_max - 0.5 * col_min
    has_intercept = bool(np.any((half_span == 0.0) & (np.abs(col_min) > 0.0)))
    cols = []
    for j in range(d):
        hs = float(half_span[j])
        if hs > 0.0 and math.isfinite(hs):
            if has_intercept:
                mid = 0.5 * float(col_max[j]) + 0.5 * float(col_min[j])
                cols.append((X_arr[:, j] - mid) / hs)
            else:
                ma = float(np.max(np.abs(X_arr[:, j])))
                if ma > 0.0 and math.isfinite(ma):
                    cols.append(X_arr[:, j] / ma)
        elif not has_intercept:
            ma = float(np.max(np.abs(X_arr[:, j])))
            if ma > 0.0 and math.isfinite(ma):
                cols.append(X_arr[:, j] / ma)
    Z = np.column_stack(cols) if cols else np.empty((n, 0), dtype=np.float64)
    return Z, has_intercept


def has_binary_complete_separation_lp(X, y, *, w=None, probs=None, margin_tol: float = 1e-9) -> bool:
    """Optimizer-independent, scale-invariant HiGHS LP certificate for binary complete separation.

    Read-only: never modifies caller design matrices or optimizer parameters. Uses an exact
    mathematical non-separation upper bound when strictly interior probabilities ``probs`` are
    provided (avoiding unnecessary LP solves on converged healthy cohorts), and otherwise solves
    ``max m`` s.t. ``(2y_i - 1)(Z_i @ w + b) >= m``, ``w in [-1, 1]^p``, ``m in [0, 1]`` and
    directly verifies strict positive margins ``min_i (2y_i - 1)(Z_i @ w* + b*) > 0`` on ``Z``.
    """
    import numpy as np
    from scipy.optimize import linprog

    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or len(X_arr) == 0 or len(X_arr) != len(y_arr):
        return False
    if w is not None:
        w_arr = np.asarray(w, dtype=np.float64)
        if w_arr.ndim != 1 or len(w_arr) != len(y_arr) or not np.all(np.isfinite(w_arr)):
            return False
        pos = w_arr > 0.0
        if not np.any(pos):
            return False
        X_arr = X_arr[pos]
        y_arr = y_arr[pos]
        w_arr = w_arr[pos]
        if probs is not None:
            p_arr = np.asarray(probs, dtype=np.float64)
            probs = p_arr[pos] if p_arr.ndim == 1 and len(p_arr) == len(pos) else None
    else:
        w_arr = np.ones(len(y_arr), dtype=np.float64)
    if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr)) and np.all(np.isfinite(w_arr))):
        return False
    if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
        return False
    if not (np.any(y_arr == 0.0) and np.any(y_arr == 1.0)):
        return False

    Z, has_intercept = _standardize_design_for_separation(X_arr)
    n, p = Z.shape
    if p == 0 or not np.all(np.isfinite(Z)):
        return False

    # Exact dual LP non-separation upper bound: for ANY strictly interior probs in (0, 1)^n
    # and any feasible separating hyperplane (w, b, m) with ||w||_inf <= 1, weak duality gives
    # m <= (||Z^T (w_obs * (p - y))||_1 + p*|sum(w_obs * (p - y))|) / sum(w_obs * |p - y|).
    if probs is not None:
        from scipy.special import expit

        def _binary_dual_upper_bound(p_vec) -> float:
            if not (np.all(np.isfinite(p_vec)) and np.all((p_vec > 0.0) & (p_vec < 1.0))):
                return float("inf")
            resid = w_arr * (p_vec - y_arr)
            denom = float(np.sum(np.abs(resid)))
            if denom <= 0.0 or not math.isfinite(denom):
                return float("inf")
            g_z = Z.T @ resid
            g_b = abs(float(np.sum(resid))) if has_intercept else 0.0
            val = (float(np.sum(np.abs(g_z))) + float(p) * g_b) / denom
            return val if math.isfinite(val) else float("inf")

        p_arr = np.asarray(probs, dtype=np.float64)
        if p_arr.shape == (n,):
            m_upper = _binary_dual_upper_bound(p_arr)
            if m_upper < 0.5 * margin_tol:
                return False
            # Read-only Newton tightening of the dual probability vector (never mutates caller beta):
            # removes ridge/ULP gradient residuals on healthy interior fits so weak duality proves
            # non-separation in O(n*p^2) without invoking HiGHS LP.
            if m_upper < 0.05 and np.all((p_arr > 1e-12) & (p_arr < 1.0 - 1e-12)):
                Z_aug = np.column_stack([Z, np.ones(n, dtype=np.float64)]) if has_intercept else Z
                eta = np.log(p_arr / (1.0 - p_arr))
                pv = p_arr
                for _ in range(4):
                    resid = w_arr * (pv - y_arr)
                    wt = w_arr * pv * (1.0 - pv)
                    g = Z_aug.T @ resid
                    H = (Z_aug * wt[:, None]).T @ Z_aug
                    try:
                        step, *_ = np.linalg.lstsq(H, g, rcond=1e-12)
                    except np.linalg.LinAlgError:
                        break
                    if not np.all(np.isfinite(step)):
                        break
                    eta = eta - Z_aug @ step
                    if not np.all(np.isfinite(eta)) or float(np.max(np.abs(eta))) > 30.0:
                        break
                    pv = expit(eta)
                    if _binary_dual_upper_bound(pv) < 0.5 * margin_tol:
                        return False

    signs = 2.0 * y_arr - 1.0
    n_vars = p + (1 if has_intercept else 0) + 1
    c = np.zeros(n_vars, dtype=np.float64)
    c[-1] = -1.0
    ub_cols = [-(signs[:, None] * Z)]
    if has_intercept:
        ub_cols.append((-signs)[:, None])
    ub_cols.append(np.ones((n, 1), dtype=np.float64))
    A_ub = np.hstack(ub_cols)
    b_ub = np.zeros(n, dtype=np.float64)
    bounds = [(-1.0, 1.0)] * p + ([(None, None)] if has_intercept else []) + [(0.0, 1.0)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return False
    m_opt = float(res.x[-1])
    if not math.isfinite(m_opt) or m_opt <= margin_tol:
        return False
    w_opt = res.x[:p]
    b_opt = float(res.x[p]) if has_intercept else 0.0
    margins = signs * (Z @ w_opt + b_opt)
    return bool(np.all(np.isfinite(margins)) and float(np.min(margins)) > 0.0)


def has_multinomial_complete_separation_lp(
    X,
    y,
    all_codes,
    *,
    probs=None,
    margin_tol: float = 1e-9,
) -> bool:
    """Optimizer-independent, scale-invariant HiGHS LP certificate for multinomial complete separation.

    Read-only: checks whether there exist bounded class weights ``W_k in [-1, 1]^p`` and
    intercepts ``b_k`` (with reference observed class fixed at ``0``) such that for every row
    ``i`` and every other observed class ``c != y_i``, ``(Z_i @ W_{y_i} + b_{y_i}) - (Z_i @ W_c + b_c) >= m``
    with ``m > margin_tol``, verified directly on the standardized matrix ``Z``.
    """
    import numpy as np
    from scipy.optimize import linprog

    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    codes_list = [int(c) for c in all_codes]
    if X_arr.ndim != 2 or y_arr.ndim != 1 or len(X_arr) == 0 or len(X_arr) != len(y_arr):
        return False
    if not np.all(np.isfinite(X_arr)):
        return False
    obs_codes = [c for c in codes_list if np.any(y_arr == c)]
    K = len(obs_codes)
    if K < 2:
        return False
    if not np.all(np.isin(y_arr, obs_codes)):
        return False

    Z, has_intercept = _standardize_design_for_separation(X_arr)
    n, p = Z.shape
    if p == 0 or not np.all(np.isfinite(Z)):
        return False
    code_to_idx = {c: idx for idx, c in enumerate(obs_codes)}
    y_idx = np.array([code_to_idx[int(v)] for v in y_arr], dtype=int)

    # Exact mathematical non-separation upper bound when interior probabilities are available.
    if probs is not None:
        p_arr = np.asarray(probs, dtype=np.float64)
        if p_arr.shape == (n, len(codes_list)) and np.all(np.isfinite(p_arr)):
            obs_cols = [codes_list.index(c) for c in obs_codes]
            P_obs = p_arr[:, obs_cols]
            if np.all((P_obs > 0.0) & (P_obs < 1.0)):
                row_sums = np.sum(P_obs, axis=1, keepdims=True)
                if np.all(row_sums > 0.0):
                    P_obs = P_obs / row_sums
                    denom = float(np.sum(1.0 - P_obs[np.arange(n), y_idx]))
                    if denom > 0.0 and math.isfinite(denom):
                        Y_oh = np.eye(K, dtype=np.float64)[y_idx]
                        diff = P_obs[:, 1:] - Y_oh[:, 1:]
                        G = Z.T @ diff
                        g_b = np.abs(np.sum(diff, axis=0)) if has_intercept else np.zeros(K - 1, dtype=np.float64)
                        m_upper = float(np.sum(np.abs(G)) + float(p) * np.sum(g_b)) / denom
                        if math.isfinite(m_upper) and m_upper < 0.5 * margin_tol:
                            return False

    stride = p + (1 if has_intercept else 0)
    n_vars = (K - 1) * stride + 1
    c = np.zeros(n_vars, dtype=np.float64)
    c[-1] = -1.0
    Z_aug = np.column_stack([Z, np.ones(n, dtype=np.float64)]) if has_intercept else Z
    rows = n * (K - 1)
    A_ub = np.zeros((rows, n_vars), dtype=np.float64)
    r = 0
    for ci in range(K):
        mask = y_idx == ci
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        Zi = Z_aug[mask]
        for other in range(K):
            if other == ci:
                continue
            if ci > 0:
                A_ub[r : r + cnt, (ci - 1) * stride : ci * stride] = -Zi
            if other > 0:
                A_ub[r : r + cnt, (other - 1) * stride : other * stride] = Zi
            A_ub[r : r + cnt, -1] = 1.0
            r += cnt
    b_ub = np.zeros(rows, dtype=np.float64)
    block_bounds = [(-1.0, 1.0)] * p + ([(None, None)] if has_intercept else [])
    bounds = block_bounds * (K - 1) + [(0.0, 1.0)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return False
    m_opt = float(res.x[-1])
    if not math.isfinite(m_opt) or m_opt <= margin_tol:
        return False
    scores = np.zeros((n, K), dtype=np.float64)
    for k in range(1, K):
        vec = res.x[(k - 1) * stride : k * stride]
        scores[:, k] = Z_aug @ vec
    assigned = scores[np.arange(n), y_idx]
    mask = np.zeros_like(scores, dtype=bool)
    mask[np.arange(n), y_idx] = True
    max_other = np.max(np.where(mask, -np.inf, scores), axis=1)
    return bool(
        np.all(np.isfinite(assigned))
        and np.all(np.isfinite(max_other))
        and float(np.min(assigned - max_other)) > 0.0
    )
