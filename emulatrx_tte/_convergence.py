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
from decimal import Decimal, localcontext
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

    Returns ``(Z, has_intercept, transform_specs)`` where each entry of ``transform_specs`` is
    ``(col_idx, mid, scale)`` describing ``Z[:, k] = (X[:, col_idx] - mid) / scale`` so that any
    separating hyperplane ``(w, b)`` on ``Z`` maps back exactly in high-precision ``Decimal`` onto
    the unmodified raw matrix ``X``.
    """
    import numpy as np

    X_arr = np.asarray(X, dtype=np.float64)
    n, d = X_arr.shape
    col_min = np.min(X_arr, axis=0)
    col_max = np.max(X_arr, axis=0)
    half_span = 0.5 * col_max - 0.5 * col_min
    has_intercept = bool(np.any((half_span == 0.0) & (np.abs(col_min) > 0.0)))
    cols = []
    specs: list[tuple[int, float, float]] = []
    for j in range(d):
        hs = float(half_span[j])
        if hs > 0.0 and math.isfinite(hs):
            if has_intercept:
                mid = 0.5 * float(col_max[j]) + 0.5 * float(col_min[j])
                cols.append((X_arr[:, j] - mid) / hs)
                specs.append((j, mid, hs))
            else:
                ma = float(np.max(np.abs(X_arr[:, j])))
                if ma > 0.0 and math.isfinite(ma):
                    cols.append(X_arr[:, j] / ma)
                    specs.append((j, 0.0, ma))
        elif not has_intercept:
            ma = float(np.max(np.abs(X_arr[:, j])))
            if ma > 0.0 and math.isfinite(ma):
                cols.append(X_arr[:, j] / ma)
                specs.append((j, 0.0, ma))
    Z = np.column_stack(cols) if cols else np.empty((n, 0), dtype=np.float64)
    return Z, has_intercept, specs


def _verify_binary_hyperplane_decimal(X_arr, y_arr, beta_dec: list[Decimal], intercept_dec: Decimal) -> bool:
    """Hard zero-false-positive certificate: verify strict (2y_i - 1) * (X_i @ beta + b) > 0 in 60-digit Decimal."""
    active = [(j, beta_dec[j]) for j in range(len(beta_dec)) if beta_dec[j] != 0]
    if not active:
        return False
    zero = Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 60
        for i in range(len(y_arr)):
            lin = intercept_dec
            row = X_arr[i]
            for j, coef in active:
                lin += coef * Decimal.from_float(float(row[j]))
            margin = lin if y_arr[i] == 1.0 else -lin
            if margin <= zero:
                return False
    return True


def _verify_multinomial_hyperplane_decimal(
    X_arr,
    y_idx,
    num_classes: int,
    W_dec: list[list[Decimal]],
    b_dec: list[Decimal],
) -> bool:
    """Hard zero-false-positive certificate: verify strict class score dominance in 60-digit Decimal."""
    active_per_class = [
        [(j, W_dec[k][j]) for j in range(len(W_dec[k])) if W_dec[k][j] != 0]
        for k in range(num_classes)
    ]
    if not any(active_per_class):
        return False
    with localcontext() as ctx:
        ctx.prec = 60
        for i in range(len(y_idx)):
            row = X_arr[i]
            ci = int(y_idx[i])
            scores = [Decimal(0)] * num_classes
            for k in range(num_classes):
                val = b_dec[k]
                for j, coef in active_per_class[k]:
                    val += coef * Decimal.from_float(float(row[j]))
                scores[k] = val
            assigned = scores[ci]
            for other in range(num_classes):
                if other != ci and assigned <= scores[other]:
                    return False
    return True


def _has_binary_1d_exact_separation(X_arr, y_arr, has_intercept: bool) -> bool:
    """Layer-2 exact O(n*p) 1D separation check with 60-digit Decimal hard verification.

    Eliminates solver tolerance blind spots for arbitrarily small relative positive margins
    (e.g., [-1, 0, 1e-10, 1] or [-1e-8, 0, 1e-18, 1e-8]) down to full IEEE-754 float64 precision.
    """
    import numpy as np

    mask0 = y_arr == 0.0
    mask1 = y_arr == 1.0
    d = X_arr.shape[1]
    zero = Decimal(0)
    one = Decimal(1)
    neg_one = Decimal(-1)
    two = Decimal(2)
    for j in range(d):
        col = X_arr[:, j]
        min0, max0 = float(np.min(col[mask0])), float(np.max(col[mask0]))
        min1, max1 = float(np.min(col[mask1])), float(np.max(col[mask1]))
        if has_intercept:
            if max0 < min1:
                with localcontext() as ctx:
                    ctx.prec = 60
                    mid = (Decimal.from_float(max0) + Decimal.from_float(min1)) / two
                    beta = [zero] * d
                    beta[j] = one
                    intercept = -mid
                if _verify_binary_hyperplane_decimal(X_arr, y_arr, beta, intercept):
                    return True
            elif max1 < min0:
                with localcontext() as ctx:
                    ctx.prec = 60
                    mid = (Decimal.from_float(max1) + Decimal.from_float(min0)) / two
                    beta = [zero] * d
                    beta[j] = neg_one
                    intercept = mid
                if _verify_binary_hyperplane_decimal(X_arr, y_arr, beta, intercept):
                    return True
        else:
            if max0 < 0.0 and min1 > 0.0:
                beta = [zero] * d
                beta[j] = one
                if _verify_binary_hyperplane_decimal(X_arr, y_arr, beta, zero):
                    return True
            elif max1 < 0.0 and min0 > 0.0:
                beta = [zero] * d
                beta[j] = neg_one
                if _verify_binary_hyperplane_decimal(X_arr, y_arr, beta, zero):
                    return True
    return False


def _has_multinomial_1d_exact_separation(X_arr, y_idx, num_classes: int, has_intercept: bool) -> bool:
    """Layer-2 exact O(n*p) 1D disjoint-interval multinomial separation check with 60-digit Decimal verification.

    Any strictly disjoint ordered 1D class intervals [l_0, u_0] < [l_1, u_1] < ... < [l_{K-1}, u_{K-1}]
    admit an explicit linear softmax separator a_r*x + b_r (a_r = r, t_r = (u_{r-1}+l_r)/2, b_r = b_{r-1} - t_r).
    """
    import numpy as np

    if (not has_intercept) and num_classes != 2:
        return False
    d = X_arr.shape[1]
    class_masks = [y_idx == k for k in range(num_classes)]
    zero = Decimal(0)
    two = Decimal(2)
    for j in range(d):
        col = X_arr[:, j]
        intervals = []
        for k in range(num_classes):
            vals = col[class_masks[k]]
            intervals.append((float(np.min(vals)), float(np.max(vals)), k))
        intervals.sort(key=lambda item: (item[0], item[1]))
        if not all(intervals[r - 1][1] < intervals[r][0] for r in range(1, num_classes)):
            continue
        if not has_intercept:
            # K == 2 through origin: requires strictly negative lower interval and strictly positive upper interval
            if not (intervals[0][1] < 0.0 and intervals[1][0] > 0.0):
                continue
            W_dec = [[zero] * d for _ in range(num_classes)]
            b_dec = [zero] * num_classes
            c_lo = intervals[0][2]
            c_hi = intervals[1][2]
            W_dec[c_hi][j] = Decimal(1)
            W_dec[c_lo][j] = Decimal(-1)
            if _verify_multinomial_hyperplane_decimal(X_arr, y_idx, num_classes, W_dec, b_dec):
                return True
            continue
        with localcontext() as ctx:
            ctx.prec = 60
            slopes = [zero] * num_classes
            intercepts = [zero] * num_classes
            running_b = zero
            c0 = intervals[0][2]
            slopes[c0] = zero
            intercepts[c0] = zero
            for r in range(1, num_classes):
                t_r = (Decimal.from_float(intervals[r - 1][1]) + Decimal.from_float(intervals[r][0])) / two
                running_b -= t_r
                ck = intervals[r][2]
                slopes[ck] = Decimal(r)
                intercepts[ck] = running_b
            # Shift reference class 0 to (0, 0) without changing any pairwise score difference
            ref_s = slopes[0]
            ref_b = intercepts[0]
            W_dec = [[zero] * d for _ in range(num_classes)]
            b_dec = [zero] * num_classes
            for k in range(num_classes):
                W_dec[k][j] = slopes[k] - ref_s
                b_dec[k] = intercepts[k] - ref_b
        if _verify_multinomial_hyperplane_decimal(X_arr, y_idx, num_classes, W_dec, b_dec):
            return True
    return False


def _verify_binary_z_candidate_decimal(
    X_arr,
    y_arr,
    specs: list[tuple[int, float, float]],
    has_intercept: bool,
    w_opt,
    b_opt: float,
) -> bool:
    """Map candidate (w_opt, b_opt) in Z-space back to raw X and verify strict margin in 60-digit Decimal."""
    import numpy as np

    if w_opt is None or not np.all(np.isfinite(w_opt)) or not math.isfinite(b_opt):
        return False
    d = X_arr.shape[1]
    with localcontext() as ctx:
        ctx.prec = 60
        beta_dec = [Decimal(0)] * d
        intercept_dec = Decimal.from_float(float(b_opt)) if has_intercept else Decimal(0)
        for k, (col_idx, mid, scale) in enumerate(specs):
            wk = Decimal.from_float(float(w_opt[k]))
            inv_s = Decimal(1) / Decimal.from_float(scale)
            beta_dec[col_idx] += wk * inv_s
            if has_intercept and mid != 0.0:
                intercept_dec -= wk * Decimal.from_float(mid) * inv_s
    if _verify_binary_hyperplane_decimal(X_arr, y_arr, beta_dec, intercept_dec):
        return True
    if not has_intercept:
        return False
    # Exact optimal intercept midpoint along direction beta_dec in 60-digit Decimal
    active = [(j, beta_dec[j]) for j in range(d) if beta_dec[j] != 0]
    if not active:
        return False
    with localcontext() as ctx:
        ctx.prec = 60
        max0 = None
        min1 = None
        for i in range(len(y_arr)):
            row = X_arr[i]
            val = Decimal(0)
            for j, coef in active:
                val += coef * Decimal.from_float(float(row[j]))
            if y_arr[i] == 1.0:
                if min1 is None or val < min1:
                    min1 = val
            else:
                if max0 is None or val > max0:
                    max0 = val
        if max0 is None or min1 is None or max0 >= min1:
            return False
        mid_dec = -(max0 + min1) / Decimal(2)
    return _verify_binary_hyperplane_decimal(X_arr, y_arr, beta_dec, mid_dec)


def _verify_multinomial_z_candidate_decimal(
    X_arr,
    y_idx,
    K: int,
    specs: list[tuple[int, float, float]],
    has_intercept: bool,
    W_z,
    b_z,
) -> bool:
    """Map candidate class weights (W_z[1..K-1], b_z[1..K-1]) in Z-space back to raw X in 60-digit Decimal."""
    import numpy as np

    if not (np.all(np.isfinite(W_z)) and np.all(np.isfinite(b_z))):
        return False
    d = X_arr.shape[1]
    with localcontext() as ctx:
        ctx.prec = 60
        W_dec = [[Decimal(0)] * d for _ in range(K)]
        b_dec = [Decimal(0)] * K
        for cls_k in range(1, K):
            bk = Decimal.from_float(float(b_z[cls_k - 1])) if has_intercept else Decimal(0)
            for idx_z, (col_idx, mid, scale) in enumerate(specs):
                wk = Decimal.from_float(float(W_z[cls_k - 1, idx_z]))
                inv_s = Decimal(1) / Decimal.from_float(scale)
                W_dec[cls_k][col_idx] += wk * inv_s
                if has_intercept and mid != 0.0:
                    bk -= wk * Decimal.from_float(mid) * inv_s
            b_dec[cls_k] = bk
    return _verify_multinomial_hyperplane_decimal(X_arr, y_idx, K, W_dec, b_dec)


def _run_binary_l1_lp_attempts(M, signs, has_intercept: bool):
    """Yield candidate (w_M, b_M) from multi-scale RHS ladder and HiGHS solver fallbacks."""
    import numpy as np
    from scipy.optimize import linprog

    n, q = M.shape
    n_vars = 2 * q + (2 if has_intercept else 0)
    c = np.ones(n_vars, dtype=np.float64)
    sm = signs[:, None] * M
    ub_cols = [-sm, sm]
    if has_intercept:
        ub_cols.extend([(-signs)[:, None], signs[:, None]])
    A_ub = np.hstack(ub_cols)

    # First attempt: standard rhs=1.0 with default HiGHS
    attempts = [
        (1.0, "highs", {}),
        (1e-3, "highs", {}),
        (1e-6, "highs", {}),
        (
            1e-6,
            "highs-ds",
            {
                "presolve": False,
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        ),
        (1e-6, "highs-ipm", {"presolve": False}),
    ]
    for idx, (rhs, method, opts) in enumerate(attempts):
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=-np.full(n, rhs, dtype=np.float64),
            bounds=(0.0, None),
            method=method,
            options=opts or None,
        )
        if res.success and res.x is not None and np.all(np.isfinite(res.x)):
            w_m = res.x[:q] - res.x[q : 2 * q]
            b_m = float(res.x[2 * q] - res.x[2 * q + 1]) if has_intercept else 0.0
            yield w_m, b_m
        elif idx == 0 and res.status == 2:
            # Clean infeasibility at rhs=1.0: still do one tighter presolve-off rhs=1e-6 check
            # in case large-primal bounds hid a tiny-gap feasible solution.
            res_tight = linprog(
                c,
                A_ub=A_ub,
                b_ub=-np.full(n, 1e-6, dtype=np.float64),
                bounds=(0.0, None),
                method="highs-ds",
                options={
                    "presolve": False,
                    "primal_feasibility_tolerance": 1e-10,
                    "dual_feasibility_tolerance": 1e-10,
                },
            )
            if res_tight.success and res_tight.x is not None and np.all(np.isfinite(res_tight.x)):
                w_m = res_tight.x[:q] - res_tight.x[q : 2 * q]
                b_m = float(res_tight.x[2 * q] - res_tight.x[2 * q + 1]) if has_intercept else 0.0
                yield w_m, b_m
            break


def _run_multinomial_l1_lp_attempts(M, y_idx, K: int, has_intercept: bool):
    """Yield candidate (W_M, b_M) from multi-scale RHS ladder and HiGHS solver fallbacks."""
    import numpy as np
    from scipy.optimize import linprog

    n, q = M.shape
    raw_stride = q + (1 if has_intercept else 0)
    block_stride = 2 * raw_stride
    n_vars = (K - 1) * block_stride
    c = np.ones(n_vars, dtype=np.float64)
    M_aug = np.column_stack([M, np.ones(n, dtype=np.float64)]) if has_intercept else M
    rows = n * (K - 1)
    A_ub = np.zeros((rows, n_vars), dtype=np.float64)
    r = 0
    for ci in range(K):
        mask = y_idx == ci
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        Mi = M_aug[mask]
        for other in range(K):
            if other == ci:
                continue
            if ci > 0:
                base_ci = (ci - 1) * block_stride
                A_ub[r : r + cnt, base_ci : base_ci + raw_stride] = -Mi
                A_ub[r : r + cnt, base_ci + raw_stride : base_ci + block_stride] = Mi
            if other > 0:
                base_ot = (other - 1) * block_stride
                A_ub[r : r + cnt, base_ot : base_ot + raw_stride] = Mi
                A_ub[r : r + cnt, base_ot + raw_stride : base_ot + block_stride] = -Mi
            r += cnt

    def _unpack(x_vec):
        W_m = np.zeros((K - 1, q), dtype=np.float64)
        b_m = np.zeros(K - 1, dtype=np.float64)
        for cls_k in range(1, K):
            base = (cls_k - 1) * block_stride
            vec = x_vec[base : base + raw_stride] - x_vec[base + raw_stride : base + block_stride]
            W_m[cls_k - 1] = vec[:q]
            if has_intercept:
                b_m[cls_k - 1] = float(vec[q])
        return W_m, b_m

    attempts = [
        (1.0, "highs", {}),
        (1e-3, "highs", {}),
        (1e-6, "highs", {}),
        (
            1e-6,
            "highs-ds",
            {
                "presolve": False,
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        ),
        (1e-6, "highs-ipm", {"presolve": False}),
    ]
    for idx, (rhs, method, opts) in enumerate(attempts):
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=-np.full(rows, rhs, dtype=np.float64),
            bounds=(0.0, None),
            method=method,
            options=opts or None,
        )
        if res.success and res.x is not None and np.all(np.isfinite(res.x)):
            yield _unpack(res.x)
        elif idx == 0 and res.status == 2:
            res_tight = linprog(
                c,
                A_ub=A_ub,
                b_ub=-np.full(rows, 1e-6, dtype=np.float64),
                bounds=(0.0, None),
                method="highs-ds",
                options={
                    "presolve": False,
                    "primal_feasibility_tolerance": 1e-10,
                    "dual_feasibility_tolerance": 1e-10,
                },
            )
            if res_tight.success and res_tight.x is not None and np.all(np.isfinite(res_tight.x)):
                yield _unpack(res_tight.x)
            break


def _has_binary_boundary_svd_fallback(Z, y_arr, has_intercept: bool, X_arr, specs) -> bool:
    """Fallback for ultra-tiny multivariate relative gaps (1e-11..1e-14) below LP feasibility floors.

    Runs a few read-only SVD-IRLS steps in Z-space to locate the active boundary face {|z| < 1},
    extracts singular directions of the centered boundary face, and verifies any candidate
    separating direction strictly in 60-digit Decimal directly on raw X.
    """
    import numpy as np
    from scipy.special import expit

    n, p = Z.shape
    if p < 2:
        return False
    Z_aug = np.column_stack([Z, np.ones(n, dtype=np.float64)]) if has_intercept else Z
    theta = np.zeros(Z_aug.shape[1], dtype=np.float64)
    for _ in range(15):
        z = Z_aug @ theta
        if not np.all(np.isfinite(z)):
            break
        pv = expit(z)
        wt = pv * (1.0 - pv)
        active = wt > 1e-15
        if not np.any(active):
            break
        sw = np.sqrt(wt[active])
        try:
            step, *_ = np.linalg.lstsq(
                Z_aug[active] * sw[:, None],
                (pv[active] - y_arr[active]) / sw,
                rcond=None,
            )
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        theta = theta - step

    z = Z_aug @ theta
    if not np.all(np.isfinite(z)):
        return False
    cand_dirs = [theta[:p]]
    bmask = np.abs(z) < 1.0
    if int(np.sum(bmask)) >= 2:
        Zb = Z[bmask] - np.mean(Z[bmask], axis=0)
        try:
            _, _, vt = np.linalg.svd(Zb, full_matrices=False)
            for row in vt:
                cand_dirs.append(row)
        except np.linalg.LinAlgError:
            pass

    mask0 = y_arr == 0.0
    mask1 = y_arr == 1.0
    for w_dir in cand_dirs:
        if not np.all(np.isfinite(w_dir)) or float(np.max(np.abs(w_dir))) == 0.0:
            continue
        proj = Z @ w_dir
        if not np.all(np.isfinite(proj)):
            continue
        max0, min1 = float(np.max(proj[mask0])), float(np.min(proj[mask1]))
        max1, min0 = float(np.max(proj[mask1])), float(np.min(proj[mask0]))
        if has_intercept:
            if max0 < min1 and _verify_binary_z_candidate_decimal(
                X_arr, y_arr, specs, True, w_dir, -0.5 * (max0 + min1)
            ):
                return True
            if max1 < min0 and _verify_binary_z_candidate_decimal(
                X_arr, y_arr, specs, True, -w_dir, 0.5 * (max1 + min0)
            ):
                return True
        else:
            if max0 < 0.0 and min1 > 0.0 and _verify_binary_z_candidate_decimal(
                X_arr, y_arr, specs, False, w_dir, 0.0
            ):
                return True
            if max1 < 0.0 and min0 > 0.0 and _verify_binary_z_candidate_decimal(
                X_arr, y_arr, specs, False, -w_dir, 0.0
            ):
                return True
    return False


def has_binary_complete_separation_lp(X, y, *, w=None, probs=None, dual_tol: float = 1e-13) -> bool:
    """Optimizer-independent, scale-invariant dual-layer certificate for binary complete separation.

    Read-only: never modifies caller design matrices or optimizer parameters.
      - Layer 2 (runs first, O(n*p)): exact 1D per-column separation check verified in 60-digit
        ``Decimal`` on raw ``X``, catching arbitrarily small relative positive margins down to full
        IEEE-754 float64 precision (e.g. ``[-1, 0, 1e-10, 1]``, ``[-1e-8, 0, 1e-18, 1e-8]``).
      - Fast dual non-separation proof: when interior ``probs`` are supplied and read-only Newton
        tightening drives the weak-duality upper bound below ``dual_tol`` (``1e-13``), proves
        non-separation in O(n*p^2) with zero HiGHS LP calls on healthy cohorts.
      - Layer 1 (multivariate): unbounded-coefficient fixed-margin min-L1 HiGHS LP with multi-scale
        RHS ladder (``1.0, 1e-3, 1e-6``) and ``highs-ds (presolve=False)`` / ``highs-ipm`` / SVD
        pre-whitening / boundary-face SVD fallbacks (robust across SciPy 1.15–1.17+), followed by
        60-digit ``Decimal`` hard verification directly on raw ``X`` so overlapping data can never
        trigger a false positive.
    """
    import numpy as np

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

    Z, has_intercept, specs = _standardize_design_for_separation(X_arr)
    n, p = Z.shape
    if p == 0 or not np.all(np.isfinite(Z)):
        return False

    # Layer 2: exact 1D separation check with 60-digit Decimal hard verification on raw X
    if _has_binary_1d_exact_separation(X_arr, y_arr, has_intercept):
        return True

    # Exact dual LP non-separation upper bound (weak duality): for ANY strictly interior probs in
    # (0, 1)^n and any feasible separating hyperplane (w, b, m) with ||w||_inf <= 1,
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
            if m_upper < dual_tol:
                return False
            # Read-only Newton tightening of the dual probability vector (never mutates caller beta)
            if m_upper < 0.05 and np.all((p_arr > 1e-12) & (p_arr < 1.0 - 1e-12)):
                Z_aug = np.column_stack([Z, np.ones(n, dtype=np.float64)]) if has_intercept else Z
                eta = np.log(p_arr / (1.0 - p_arr))
                pv = p_arr
                for _ in range(5):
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
                    if _binary_dual_upper_bound(pv) < dual_tol:
                        return False

    # Layer 1a: multivariate multi-scale RHS ladder (1.0, 1e-3, 1e-6) + HiGHS solver fallbacks on Z
    signs = 2.0 * y_arr - 1.0
    for w_opt, b_opt in _run_binary_l1_lp_attempts(Z, signs, has_intercept):
        if _verify_binary_z_candidate_decimal(X_arr, y_arr, specs, has_intercept, w_opt, b_opt):
            return True

    # Layer 1b: SVD pre-whitened LP fallback for ill-conditioned / near-collinear multivariate designs
    if p >= 2:
        try:
            U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        except np.linalg.LinAlgError:
            U, S, Vt = None, None, None
        if U is not None and S is not None and Vt is not None:
            keep = S > 0.0
            if np.any(keep):
                Uk = U[:, keep]
                Sk = S[keep]
                Vtk = Vt[keep, :]
                col_max = np.max(np.abs(Uk), axis=0)
                valid_cols = col_max > 0.0
                if np.any(valid_cols):
                    Uk = Uk[:, valid_cols]
                    Sk = Sk[valid_cols]
                    Vtk = Vtk[valid_cols, :]
                    col_max = col_max[valid_cols]
                    W_svd = Uk / col_max
                    for v_opt, b_opt in _run_binary_l1_lp_attempts(W_svd, signs, has_intercept):
                        w_back = Vtk.T @ ((v_opt / col_max) / Sk)
                        if _verify_binary_z_candidate_decimal(X_arr, y_arr, specs, has_intercept, w_back, b_opt):
                            return True

        # Layer 1c: boundary-face SVD fallback for ultra-tiny relative gaps (1e-11..1e-14)
        if _has_binary_boundary_svd_fallback(Z, y_arr, has_intercept, X_arr, specs):
            return True

    return False


def has_multinomial_complete_separation_lp(
    X,
    y,
    all_codes,
    *,
    probs=None,
    dual_tol: float = 1e-13,
) -> bool:
    """Optimizer-independent, scale-invariant dual-layer certificate for multinomial complete separation.

    Read-only: combines exact 1D disjoint-interval separation checking (Layer 2) with a multi-scale
    unbounded-coefficient min-L1 HiGHS LP + SVD pre-whitening fallback (Layer 1, fixing reference
    observed class at ``0``), verified directly on raw ``X`` in 60-digit ``Decimal``.
    """
    import numpy as np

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

    Z, has_intercept, specs = _standardize_design_for_separation(X_arr)
    n, p = Z.shape
    if p == 0 or not np.all(np.isfinite(Z)):
        return False
    code_to_idx = {c: idx for idx, c in enumerate(obs_codes)}
    y_idx = np.array([code_to_idx[int(v)] for v in y_arr], dtype=int)

    # Layer 2: exact 1D ordered disjoint-interval check verified in 60-digit Decimal on raw X
    if _has_multinomial_1d_exact_separation(X_arr, y_idx, K, has_intercept):
        return True

    # Exact weak-duality non-separation upper bound when interior probabilities are available.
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
                        if math.isfinite(m_upper) and m_upper < dual_tol:
                            return False

    # Layer 1a: multivariate multi-scale RHS ladder (1.0, 1e-3, 1e-6) + HiGHS solver fallbacks on Z
    for W_z, b_z in _run_multinomial_l1_lp_attempts(Z, y_idx, K, has_intercept):
        if _verify_multinomial_z_candidate_decimal(X_arr, y_idx, K, specs, has_intercept, W_z, b_z):
            return True

    # Layer 1b: SVD pre-whitened LP fallback for ill-conditioned / near-collinear multivariate designs
    if p >= 2:
        try:
            U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        except np.linalg.LinAlgError:
            U, S, Vt = None, None, None
        if U is not None and S is not None and Vt is not None:
            keep = S > 0.0
            if np.any(keep):
                Uk = U[:, keep]
                Sk = S[keep]
                Vtk = Vt[keep, :]
                col_max = np.max(np.abs(Uk), axis=0)
                valid_cols = col_max > 0.0
                if np.any(valid_cols):
                    Uk = Uk[:, valid_cols]
                    Sk = Sk[valid_cols]
                    Vtk = Vtk[valid_cols, :]
                    col_max = col_max[valid_cols]
                    W_svd = Uk / col_max
                    for V_m, b_m in _run_multinomial_l1_lp_attempts(W_svd, y_idx, K, has_intercept):
                        W_back = ((V_m / col_max[None, :]) / Sk[None, :]) @ Vtk
                        if _verify_multinomial_z_candidate_decimal(
                            X_arr, y_idx, K, specs, has_intercept, W_back, b_m
                        ):
                            return True

    return False
