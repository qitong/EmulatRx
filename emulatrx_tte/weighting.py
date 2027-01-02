"""Exact propensity score estimation, overlap/IPTW weighting, and multi-arm weighting algorithms."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from ._common import ContractError
from ._convergence import convergence_trace_scope, handle_optimizer_convergence


ALLOWED_WEIGHT_METHODS = frozenset(
    ("overlap", "stabilized_iptw", "iptw", "generalized_overlap", "pairwise_overlap")
)

PAIRWISE_TRANSITIVITY_WARNING = (
    "Non-transitivity warning (pairwise_overlap): each unordered arm pair (j, k) tilts toward its own "
    "pairwise equipoise subpopulation h_{jk}(X) = e_{k|{j,k}}(X) * (1 - e_{k|{j,k}}(X)). Because "
    "pairwise ATO subpopulations differ across pairs and estimates are non-transitive "
    "(effect(A vs B) + effect(B vs C) need not equal effect(A vs C)), use 'generalized_overlap' when a "
    "single common multi-arm equipoise population is required."
)


@dataclass(frozen=True)
class PairWeightResult:
    pair_id: str
    arm_j_idx: int
    arm_k_idx: int
    arm_j_id: str
    arm_k_id: str
    subset_indices: np.ndarray
    binary_arm_indicator: np.ndarray  # 1 for arm_k, 0 for arm_j
    propensity_k_given_pair: np.ndarray
    tilting_h: np.ndarray
    raw_weights: np.ndarray
    normalized_weights: np.ndarray
    analysis_weights: np.ndarray
    truncation_bounds: tuple[float, float] | None


@dataclass(frozen=True)
class WeightingResult:
    weight_method: str
    propensity_matrix: np.ndarray | None  # (n, K) for joint models; None for pairwise_overlap
    tilting_h: np.ndarray | None
    raw_weights: np.ndarray | None
    normalized_weights: np.ndarray | None
    analysis_weights: np.ndarray | None
    pairwise_results: tuple[PairWeightResult, ...] | None
    truncation_quantiles: tuple[float, float] | None
    truncation_bounds: tuple[float, float] | None
    transitivity_warning: str | None
    optimizer_converged: bool = True
    optimizer_diagnostics: tuple[dict, ...] = ()


def parse_truncate_quantiles(spec: str | tuple[float, float] | None) -> tuple[float, float] | None:
    if spec is None:
        return None
    if isinstance(spec, tuple):
        if len(spec) != 2:
            raise ContractError("INVALID_TRUNCATE_QUANTILES", "truncate_quantiles tuple must have 2 floats")
        q_low, q_high = float(spec[0]), float(spec[1])
    elif isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",")]
        if len(parts) != 2:
            raise ContractError(
                "INVALID_TRUNCATE_QUANTILES",
                f"--truncate-quantiles '{spec}' must have format 'q_low,q_high' (e.g. '0.01,0.99')",
            )
        try:
            q_low, q_high = float(parts[0]), float(parts[1])
        except ValueError as exc:
            raise ContractError("INVALID_TRUNCATE_QUANTILES", f"Non-numeric quantile in '{spec}'") from exc
    else:
        raise ContractError("INVALID_TRUNCATE_QUANTILES", "Invalid truncate_quantiles specification")

    if not (np.isfinite(q_low) and np.isfinite(q_high)) or not (0.0 <= q_low < q_high <= 1.0):
        raise ContractError(
            "INVALID_TRUNCATE_QUANTILES",
            f"truncate_quantiles ({q_low}, {q_high}) must satisfy 0.0 <= q_low < q_high <= 1.0",
        )
    return (q_low, q_high)


def _standardize_design_matrix(X: np.ndarray) -> np.ndarray:
    """Center and scale non-constant columns for numerical stability while preserving exact column span."""
    X_f = np.asarray(X, dtype=np.float64)
    if X_f.ndim != 2 or X_f.shape[1] == 0 or X_f.shape[0] <= 1:
        return X_f.copy()
    mean = np.mean(X_f, axis=0)
    sd = np.std(X_f, axis=0)
    safe_sd = np.where(sd > 1e-12, sd, 1.0)
    centered = np.where(sd > 1e-12, (X_f - mean[None, :]) / safe_sd[None, :], 0.0)
    return centered


def binary_logistic_nll_and_grad(
    X_aug: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Numerically stable unclipped binary logistic negative log-likelihood and exact analytic gradient."""
    eta = X_aug @ beta
    nll_terms = np.where(
        eta >= 0.0,
        np.logaddexp(0.0, -eta) + (1.0 - y) * eta,
        np.logaddexp(0.0, eta) - y * eta,
    )
    nll = float(np.sum(nll_terms))
    prob = expit(eta)
    grad = X_aug.T @ (prob - y)
    return nll, grad


def multinomial_logistic_nll_and_grad(
    X_aug: np.ndarray,
    arm_idx: np.ndarray,
    num_arms: int,
    theta: np.ndarray,
    *,
    Y: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Numerically stable unclipped log-sum-exp multinomial NLL and exact matching analytic gradient."""
    n, d = X_aug.shape
    if Y is None:
        Y = np.eye(num_arms, dtype=np.float64)[arm_idx]
    B = theta.reshape((num_arms - 1, d))
    logits = np.zeros((n, num_arms), dtype=np.float64)
    logits[:, 1:] = X_aug @ B.T
    lse = logsumexp(logits, axis=1, keepdims=True)
    log_probs = logits - lse
    nll = float(np.sum(lse[:, 0] - logits[np.arange(n), arm_idx]))
    probs = np.exp(log_probs)
    grad_B = (probs[:, 1:] - Y[:, 1:]).T @ X_aug  # (K-1, d)
    return nll, grad_B.ravel()


def _exact_binary_grad(X_aug: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 math.fsum gradient X_aug.T @ resid, immune to BLAS dgemv summation drift."""
    return np.array(
        [math.fsum((X_aug[:, j] * resid).tolist()) for j in range(X_aug.shape[1])],
        dtype=np.float64,
    )


def _exact_binary_nll(X_aug: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    """Exact IEEE-754 math.fsum binary logistic negative log-likelihood for near-ULP line search."""
    eta = X_aug @ beta
    nll_terms = np.where(
        eta >= 0.0,
        np.logaddexp(0.0, -eta) + (1.0 - y) * eta,
        np.logaddexp(0.0, eta) - y * eta,
    )
    return float(math.fsum(nll_terms.tolist()))


def _exact_multinomial_grad(X_aug: np.ndarray, diff: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 math.fsum gradient (diff.T @ X_aug).ravel(), immune to BLAS dgemm summation drift."""
    km1 = diff.shape[1]
    d = X_aug.shape[1]
    out = np.empty(km1 * d, dtype=np.float64)
    idx = 0
    for k in range(km1):
        dk = diff[:, k]
        for j in range(d):
            out[idx] = math.fsum((dk * X_aug[:, j]).tolist())
            idx += 1
    return out


def _has_binary_complete_separation(eta: np.ndarray, y: np.ndarray) -> bool:
    """Exact Albert & Anderson (1984) Theorem 1 complete-separation certificate for binary logistic MLE."""
    if eta.size == 0 or not np.all(np.isfinite(eta)):
        return False
    if not np.all((y == 0.0) | (y == 1.0)):
        return False
    if not (np.any(y == 0.0) and np.any(y == 1.0)):
        return False
    margins = (2.0 * y - 1.0) * eta
    return bool(np.all(margins > 0.0))


def _has_multinomial_complete_separation(logits: np.ndarray, arm_idx: np.ndarray, Y: np.ndarray) -> bool:
    """Exact Albert & Anderson (1984) complete-separation certificate for multinomial logistic MLE."""
    n = logits.shape[0]
    if n == 0 or not np.all(np.isfinite(logits)):
        return False
    if len(np.unique(arm_idx)) < 2:
        return False
    assigned = logits[np.arange(n), arm_idx]
    masked_other = np.where(Y > 0.5, -np.inf, logits)
    max_other = np.max(masked_other, axis=1)
    return bool(np.all(assigned > max_other))


def _multinomial_hessian(X_aug: np.ndarray, probs: np.ndarray, num_arms: int) -> np.ndarray:
    """Exact block Fisher information / Hessian of unpenalized multinomial logistic NLL."""
    _n, d = X_aug.shape
    km1 = num_arms - 1
    H = np.zeros((km1 * d, km1 * d), dtype=np.float64)
    for a in range(km1):
        pa = probs[:, a + 1]
        for b in range(a, km1):
            pb = probs[:, b + 1]
            w = pa * (1.0 - pa) if a == b else -pa * pb
            blk = (X_aug * w[:, None]).T @ X_aug
            H[a * d : (a + 1) * d, b * d : (b + 1) * d] = blk
            if a != b:
                H[b * d : (b + 1) * d, a * d : (a + 1) * d] = blk.T
    return H


def fit_binary_logistic_mle(X: np.ndarray, y: np.ndarray, *, max_iter: int = 100, tol: float = 1e-13) -> np.ndarray:
    """Fit unpenalized binary logistic regression via damped Newton-Raphson on unclipped log-sum-exp NLL.

    Satisfies the exact MLE score equation X_aug.T @ (y - e_hat) = 0 to machine precision on
    non-separated data (required for exact finite-sample Overlap Weighting balance, Li et al. 2018),
    without introducing Firth/Ridge penalization. Non-convergence, complete linear separation, or
    non-finite values are routed through the reversible convergence policy boundary.
    """
    X_raw = np.asarray(X, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    if X_raw.ndim != 2 or y_f.ndim != 1 or X_raw.shape[0] != y_f.shape[0] or X_raw.shape[0] == 0:
        handle_optimizer_convergence(
            estimator="weighting.binary_logistic_mle",
            method="Newton-Raphson",
            converged=False,
            nit=0,
            grad_norm=float("nan"),
            param_norm=float("nan"),
            optimizer_status=3,
            optimizer_message="Invalid or empty design matrix / response array",
        )
        return np.full(max(int(y_f.shape[0]) if y_f.ndim >= 1 else 0, 0), 0.5, dtype=np.float64)

    n = X_raw.shape[0]
    if not np.all(np.isfinite(X_raw)) or not np.all(np.isfinite(y_f)):
        handle_optimizer_convergence(
            estimator="weighting.binary_logistic_mle",
            method="Newton-Raphson",
            converged=False,
            nit=0,
            grad_norm=float("nan"),
            param_norm=0.0,
            optimizer_status=3,
            optimizer_message="Non-finite values in design matrix or binary target",
        )
        return np.full(n, 0.5, dtype=np.float64)

    if np.all(y_f == 0.0) or np.all(y_f == 1.0):
        handle_optimizer_convergence(
            estimator="weighting.binary_logistic_mle",
            method="Newton-Raphson",
            converged=False,
            nit=0,
            grad_norm=float("nan"),
            param_norm=float("inf"),
            optimizer_status=4,
            optimizer_message="Single-class binary target has no finite unpenalized logistic MLE",
        )
        return np.full(n, float(np.clip(np.mean(y_f), 1e-15, 1.0 - 1e-15)), dtype=np.float64)

    X_std = _standardize_design_matrix(X_raw)
    p = X_std.shape[1]
    X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_std])
    beta = np.zeros(p + 1, dtype=np.float64)

    nll, grad = binary_logistic_nll_and_grad(X_aug, y_f, beta)
    orig_tol = max(tol, 1e-14 * float(n))
    trigger_tol = max(orig_tol, 1e-12 * float(n))
    nit = 0
    last_step_norm = float("inf")
    converged = False
    status = 1
    message = f"Maximum iterations ({max_iter}) reached before convergence"

    for _ in range(max_iter):
        eta = X_aug @ beta
        if not (np.all(np.isfinite(beta)) and np.all(np.isfinite(eta)) and np.isfinite(nll) and np.all(np.isfinite(grad))):
            status = 3
            message = "Non-finite parameters, objective, or gradient encountered"
            break
        if _has_binary_complete_separation(eta, y_f):
            status = 4
            message = "Complete linear separation detected (no finite unpenalized binary logistic MLE)"
            break
        grad_norm = float(np.max(np.abs(grad)))
        accept_tol = orig_tol if nit > 0 else tol
        prob = expit(eta)
        grad_for_step = grad
        used_exact_grad = False
        exact_grad_norm = grad_norm
        if grad_norm <= trigger_tol or (nit > 0 and last_step_norm <= 1e-12):
            exact_grad = _exact_binary_grad(X_aug, prob - y_f)
            if np.all(np.isfinite(exact_grad)):
                exact_grad_norm = float(np.max(np.abs(exact_grad)))
                if exact_grad_norm <= accept_tol:
                    grad = exact_grad
                    grad_norm = exact_grad_norm
                    converged = True
                    status = 0
                    message = "Optimization terminated successfully"
                    break
                if float(np.max(np.abs(grad - exact_grad))) > 0.05 * exact_grad_norm:
                    grad_for_step = exact_grad
                    used_exact_grad = True
            elif grad_norm <= accept_tol:
                converged = True
                status = 0
                message = "Optimization terminated successfully"
                break
        w = prob * (1.0 - prob)
        if float(np.max(w)) < 1e-15:
            status = 2
            message = "Fisher weights collapsed near zero before gradient convergence"
            break
        hess = (X_aug * np.maximum(w, 1e-14)[:, None]).T @ X_aug
        try:
            step = np.linalg.solve(hess, grad_for_step)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(hess + 1e-12 * np.eye(p + 1), grad_for_step, rcond=None)
        if not np.all(np.isfinite(step)):
            status = 3
            message = "Non-finite Newton step encountered"
            break

        # Backtracking line search on exact unclipped log-sum-exp NLL
        alpha = 1.0
        accepted = False
        nll_exact_ref = _exact_binary_nll(X_aug, y_f, beta) if used_exact_grad else nll
        while alpha >= 1e-10:
            cand = beta - alpha * step
            cand_nll, cand_grad = binary_logistic_nll_and_grad(X_aug, y_f, cand)
            if np.isfinite(cand_nll) and np.all(np.isfinite(cand_grad)):
                nll_ok = cand_nll <= nll + 1e-12
                if (not nll_ok) and used_exact_grad:
                    cand_nll_exact = _exact_binary_nll(X_aug, y_f, cand)
                    cand_exact_grad = _exact_binary_grad(X_aug, expit(X_aug @ cand) - y_f)
                    if np.isfinite(cand_nll_exact) and np.all(np.isfinite(cand_exact_grad)):
                        cand_exact_gn = float(np.max(np.abs(cand_exact_grad)))
                        nll_ok = cand_nll_exact <= nll_exact_ref + 1e-12 and cand_exact_gn < exact_grad_norm
                if nll_ok:
                    beta = cand
                    nll = cand_nll
                    grad = cand_grad
                    last_step_norm = float(np.max(np.abs(alpha * step)))
                    accepted = True
                    break
            alpha *= 0.5
        nit += 1
        if not accepted:
            status = 2
            message = "Backtracking line search failed to decrease unclipped negative log-likelihood"
            break

    eta_final = X_aug @ beta
    nll_final, grad_final = binary_logistic_nll_and_grad(X_aug, y_f, beta)
    finite_all = bool(
        np.all(np.isfinite(beta))
        and np.all(np.isfinite(eta_final))
        and np.isfinite(nll_final)
        and np.all(np.isfinite(grad_final))
    )
    grad_norm_final = float(np.max(np.abs(grad_final))) if np.all(np.isfinite(grad_final)) else float("nan")
    param_norm_final = float(np.max(np.abs(beta))) if np.all(np.isfinite(beta)) else float("nan")
    accept_tol_final = orig_tol if nit > 0 else tol
    if finite_all and (
        grad_norm_final <= trigger_tol
        or (nit > 0 and last_step_norm <= 1e-12)
    ):
        exact_final = _exact_binary_grad(X_aug, expit(eta_final) - y_f)
        if np.all(np.isfinite(exact_final)):
            grad_norm_final = float(np.max(np.abs(exact_final)))

    if not finite_all:
        converged = False
        status = 3
        message = "Non-finite parameters, objective, or gradient at termination"
    elif _has_binary_complete_separation(eta_final, y_f):
        converged = False
        status = 4
        message = "Complete linear separation detected (no finite unpenalized binary logistic MLE)"
    elif grad_norm_final <= accept_tol_final:
        converged = True
        status = 0
        message = "Optimization terminated successfully"
    elif not converged and status == 0:
        status = 1
        message = f"Gradient norm {grad_norm_final:.3e} exceeds tolerance {tol:.3e}"

    handle_optimizer_convergence(
        estimator="weighting.binary_logistic_mle",
        method="Newton-Raphson",
        converged=converged,
        nit=nit,
        grad_norm=grad_norm_final,
        param_norm=param_norm_final,
        optimizer_status=status,
        optimizer_message=message,
    )
    if not np.all(np.isfinite(eta_final)):
        eta_final = np.nan_to_num(eta_final, nan=0.0, posinf=35.0, neginf=-35.0)
    return expit(eta_final)


def fit_multinomial_logistic_mle(
    X: np.ndarray,
    arm_idx: np.ndarray,
    num_arms: int,
    *,
    max_iter: int = 2000,
    gtol: float = 1e-11,
) -> np.ndarray:
    """Fit unpenalized multinomial logistic regression with arm 0 as reference using exact log-sum-exp."""
    if num_arms == 2:
        bin_max_iter = 100 if max_iter == 2000 else int(max_iter)
        p1 = fit_binary_logistic_mle(X, (np.asarray(arm_idx) == 1).astype(np.float64), max_iter=bin_max_iter)
        return np.column_stack([1.0 - p1, p1])

    X_raw = np.asarray(X, dtype=np.float64)
    arm_arr = np.asarray(arm_idx, dtype=np.int64)
    n = int(X_raw.shape[0]) if X_raw.ndim >= 1 else 0
    if (
        X_raw.ndim != 2
        or arm_arr.ndim != 1
        or n == 0
        or arm_arr.shape[0] != n
        or not np.all(np.isfinite(X_raw))
        or int(np.min(arm_arr)) < 0
        or int(np.max(arm_arr)) >= num_arms
    ):
        handle_optimizer_convergence(
            estimator="weighting.multinomial_logistic_mle",
            method="BFGS",
            converged=False,
            nit=0,
            grad_norm=float("nan"),
            param_norm=0.0,
            optimizer_status=3,
            optimizer_message="Invalid or non-finite design matrix or arm indices",
        )
        return np.full((max(n, 0), num_arms), 1.0 / max(num_arms, 1), dtype=np.float64)

    if len(np.unique(arm_arr)) < num_arms:
        handle_optimizer_convergence(
            estimator="weighting.multinomial_logistic_mle",
            method="BFGS",
            converged=False,
            nit=0,
            grad_norm=float("nan"),
            param_norm=float("inf"),
            optimizer_status=4,
            optimizer_message="One or more treatment arms are absent; no finite unpenalized multinomial MLE",
        )
        return np.full((n, num_arms), 1.0 / num_arms, dtype=np.float64)

    X_std = _standardize_design_matrix(X_raw)
    p = X_std.shape[1]
    X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_std])
    d = p + 1
    Y = np.eye(num_arms, dtype=np.float64)[arm_arr]  # (n, K)

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        return multinomial_logistic_nll_and_grad(X_aug, arm_arr, num_arms, theta, Y=Y)

    init = np.zeros((num_arms - 1) * d, dtype=np.float64)
    res = minimize(
        _obj_and_grad,
        init,
        jac=True,
        method="BFGS",
        options={"gtol": gtol, "maxiter": max_iter},
    )

    theta = np.asarray(res.x, dtype=np.float64)
    nit = int(getattr(res, "nit", 0))
    status = int(getattr(res, "status", 0 if res.success else 2))
    message = str(getattr(res, "message", ""))

    res_jac = getattr(res, "jac", None)
    res_jac_finite = True if res_jac is None else bool(np.all(np.isfinite(np.asarray(res_jac, dtype=np.float64))))
    if np.all(np.isfinite(theta)):
        nll, grad = _obj_and_grad(theta)
        B_cur = theta.reshape((num_arms - 1, d))
        logits_cur = np.zeros((n, num_arms), dtype=np.float64)
        logits_cur[:, 1:] = X_aug @ B_cur.T
    else:
        nll = float("nan")
        grad = np.full_like(theta, np.nan)
        logits_cur = np.full((n, num_arms), np.nan, dtype=np.float64)

    finite_all = bool(
        np.all(np.isfinite(theta))
        and res_jac_finite
        and np.isfinite(nll)
        and np.all(np.isfinite(grad))
        and np.all(np.isfinite(logits_cur))
    )
    grad_norm = float(np.max(np.abs(grad))) if np.all(np.isfinite(grad)) else float("nan")
    orig_gtol = max(gtol, 1e-13 * float(n))
    trigger_gtol = max(orig_gtol, 1e-12 * float(n))
    separated = bool(finite_all and _has_multinomial_complete_separation(logits_cur, arm_arr, Y))
    bfgs_accept_gtol = max(orig_gtol, 1e-9)
    if finite_all and (not separated) and res.success and bfgs_accept_gtol < grad_norm <= trigger_gtol:
        exact_m_grad = _exact_multinomial_grad(X_aug, softmax(logits_cur, axis=1)[:, 1:] - Y[:, 1:])
        if np.all(np.isfinite(exact_m_grad)):
            grad_norm = float(np.max(np.abs(exact_m_grad)))
    converged = bool(res.success and finite_all and (not separated) and grad_norm <= bfgs_accept_gtol)

    # When BFGS hits float64 Wolfe line-search precision loss (status==2) near a genuine interior optimum,
    # refine with exact block Newton polish to achieve machine-precision score balance without altering MLE.
    if (
        (not converged)
        and finite_all
        and (not separated)
        and status == 2
        and nit < max_iter
        and (grad_norm / max(n, 1)) <= 1e-4
    ):
        for _ in range(10):
            probs_cur = softmax(logits_cur, axis=1)
            grad_for_step = grad
            used_exact_m_grad = False
            exact_m_gn = grad_norm
            if grad_norm <= trigger_gtol:
                exact_m_grad = _exact_multinomial_grad(X_aug, probs_cur[:, 1:] - Y[:, 1:])
                if np.all(np.isfinite(exact_m_grad)):
                    exact_m_gn = float(np.max(np.abs(exact_m_grad)))
                    if exact_m_gn <= orig_gtol:
                        grad = exact_m_grad
                        grad_norm = exact_m_gn
                        converged = True
                        status = 0
                        message = "Optimization terminated successfully after exact Newton polish"
                        break
                    if float(np.max(np.abs(grad - exact_m_grad))) > 0.05 * exact_m_gn:
                        grad_for_step = exact_m_grad
                        used_exact_m_grad = True
                elif grad_norm <= orig_gtol:
                    converged = True
                    status = 0
                    message = "Optimization terminated successfully after exact Newton polish"
                    break
            H = _multinomial_hessian(X_aug, probs_cur, num_arms)
            try:
                step = np.linalg.solve(H, grad_for_step)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            alpha = 1.0
            improved = False
            while alpha >= 1e-6:
                cand = theta - alpha * step
                cand_nll, cand_grad = _obj_and_grad(cand)
                if np.isfinite(cand_nll) and np.all(np.isfinite(cand_grad)):
                    cand_gn = float(np.max(np.abs(cand_grad)))
                    cand_B = cand.reshape((num_arms - 1, d))
                    cand_logits = np.zeros((n, num_arms), dtype=np.float64)
                    cand_logits[:, 1:] = X_aug @ cand_B.T
                    cand_gn_cmp = cand_gn
                    if used_exact_m_grad and np.all(np.isfinite(cand_logits)):
                        cand_exact_grad = _exact_multinomial_grad(
                            X_aug, softmax(cand_logits, axis=1)[:, 1:] - Y[:, 1:]
                        )
                        if np.all(np.isfinite(cand_exact_grad)):
                            cand_gn_cmp = float(np.max(np.abs(cand_exact_grad)))
                    ref_gn = exact_m_gn if used_exact_m_grad else grad_norm
                    if cand_nll <= nll + 1e-11 and cand_gn_cmp < ref_gn:
                        theta = cand
                        nll = cand_nll
                        grad = cand_grad
                        grad_norm = cand_gn_cmp
                        B_cur = cand_B
                        logits_cur = cand_logits
                        nit += 1
                        improved = True
                        break
                alpha *= 0.5
            if not improved:
                break
        if np.all(np.isfinite(logits_cur)) and _has_multinomial_complete_separation(logits_cur, arm_arr, Y):
            separated = True
            converged = False
        else:
            if (
                np.all(np.isfinite(theta))
                and np.all(np.isfinite(grad))
                and np.all(np.isfinite(logits_cur))
                and grad_norm <= trigger_gtol
            ):
                exact_m_final = _exact_multinomial_grad(X_aug, softmax(logits_cur, axis=1)[:, 1:] - Y[:, 1:])
                if np.all(np.isfinite(exact_m_final)):
                    grad_norm = float(np.max(np.abs(exact_m_final)))
            if np.all(np.isfinite(theta)) and np.all(np.isfinite(grad)) and grad_norm <= orig_gtol:
                converged = True
                status = 0
                message = "Optimization terminated successfully after exact Newton polish"

    finite_all = bool(
        np.all(np.isfinite(theta))
        and res_jac_finite
        and np.isfinite(nll)
        and np.all(np.isfinite(grad))
        and np.all(np.isfinite(logits_cur))
    )
    param_norm = float(np.max(np.abs(theta))) if np.all(np.isfinite(theta)) else float("nan")
    if not finite_all:
        converged = False
        status = 3
        message = "Non-finite parameters, objective, or gradient encountered in multinomial logistic MLE"
    elif separated:
        converged = False
        status = 4
        message = "Complete linear separation detected (no finite unpenalized multinomial logistic MLE)"

    handle_optimizer_convergence(
        estimator="weighting.multinomial_logistic_mle",
        method="BFGS",
        converged=converged,
        nit=nit,
        grad_norm=grad_norm,
        param_norm=param_norm,
        optimizer_status=status,
        optimizer_message=message,
    )

    if not np.all(np.isfinite(theta)):
        theta = np.nan_to_num(theta, nan=0.0, posinf=35.0, neginf=-35.0)
    B_hat = theta.reshape((num_arms - 1, d))
    logits_final = np.zeros((n, num_arms), dtype=np.float64)
    logits_final[:, 1:] = X_aug @ B_hat.T
    if not np.all(np.isfinite(logits_final)):
        logits_final = np.nan_to_num(logits_final, nan=0.0, posinf=35.0, neginf=-35.0)
    return softmax(logits_final, axis=1)


def _normalize_by_arm(raw_weights: np.ndarray, arm_idx: np.ndarray, num_arms: int) -> tuple[np.ndarray, np.ndarray]:
    norm_w = np.zeros_like(raw_weights, dtype=np.float64)
    analysis_w = np.zeros_like(raw_weights, dtype=np.float64)
    for k in range(num_arms):
        mask = arm_idx == k
        n_k = int(np.sum(mask))
        if n_k == 0:
            continue
        s_k = float(np.sum(raw_weights[mask]))
        if s_k <= 0.0:
            norm_w[mask] = 1.0 / n_k
        else:
            norm_w[mask] = raw_weights[mask] / s_k
        analysis_w[mask] = n_k * norm_w[mask]
    return norm_w, analysis_w


def _apply_truncation(
    raw_weights: np.ndarray,
    truncate_quantiles: tuple[float, float] | None,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    if truncate_quantiles is None:
        return raw_weights, None
    q_low, q_high = truncate_quantiles
    lo, hi = np.quantile(raw_weights, [q_low, q_high])
    lo_f, hi_f = float(lo), float(hi)
    return np.clip(raw_weights, lo_f, hi_f), (lo_f, hi_f)


def compute_weights(
    X: np.ndarray,
    arm_idx: np.ndarray,
    arm_ids: list[str],
    *,
    weight_method: str,
    truncate_quantiles: tuple[float, float] | None = None,
) -> WeightingResult:
    num_arms = len(arm_ids)
    if weight_method not in ALLOWED_WEIGHT_METHODS:
        raise ContractError(
            "INVALID_WEIGHT_METHOD",
            f"Unsupported weight_method '{weight_method}'. Allowed: {sorted(ALLOWED_WEIGHT_METHODS)}",
        )
    if weight_method == "overlap" and num_arms != 2:
        raise ContractError(
            "INVALID_WEIGHT_METHOD",
            f"Two-arm 'overlap' requires exactly 2 treatment strategies (got {num_arms}). "
            "Hint: Use 'generalized_overlap' or 'pairwise_overlap' for >=3 strategies.",
        )

    n = X.shape[0]
    with convergence_trace_scope() as conv_trace:
        if weight_method == "pairwise_overlap":
            pair_results: list[PairWeightResult] = []
            for j in range(num_arms):
                for k in range(j + 1, num_arms):
                    pair_mask = (arm_idx == j) | (arm_idx == k)
                    sub_idx = np.flatnonzero(pair_mask)
                    X_sub = X[sub_idx]
                    y_sub = (arm_idx[sub_idx] == k).astype(np.int64)
                    e_k = fit_binary_logistic_mle(X_sub, y_sub)
                    h_sub = e_k * (1.0 - e_k)
                    w_raw = np.where(y_sub == 1, 1.0 - e_k, e_k)
                    w_raw, bounds = _apply_truncation(w_raw, truncate_quantiles)
                    w_norm, w_analysis = _normalize_by_arm(w_raw, y_sub, 2)
                    pair_results.append(
                        PairWeightResult(
                            pair_id=f"{arm_ids[j]}__vs__{arm_ids[k]}",
                            arm_j_idx=j,
                            arm_k_idx=k,
                            arm_j_id=arm_ids[j],
                            arm_k_id=arm_ids[k],
                            subset_indices=sub_idx,
                            binary_arm_indicator=y_sub,
                            propensity_k_given_pair=e_k,
                            tilting_h=h_sub,
                            raw_weights=w_raw,
                            normalized_weights=w_norm,
                            analysis_weights=w_analysis,
                            truncation_bounds=bounds,
                        )
                    )
            return WeightingResult(
                weight_method=weight_method,
                propensity_matrix=None,
                tilting_h=None,
                raw_weights=None,
                normalized_weights=None,
                analysis_weights=None,
                pairwise_results=tuple(pair_results),
                truncation_quantiles=truncate_quantiles,
                truncation_bounds=None,
                transitivity_warning=PAIRWISE_TRANSITIVITY_WARNING,
                optimizer_converged=conv_trace.all_converged,
                optimizer_diagnostics=tuple(conv_trace.failures),
            )

        ps_mat = fit_multinomial_logistic_mle(X, arm_idx, num_arms)
        e_assigned = ps_mat[np.arange(n), arm_idx]

        if weight_method == "overlap":
            e1 = ps_mat[:, 1]
            tilting_h = e1 * (1.0 - e1)
            w_raw = np.where(arm_idx == 1, 1.0 - e1, e1)
        elif weight_method == "generalized_overlap":
            inv_ps = 1.0 / np.clip(ps_mat, 1e-15, 1.0)
            sum_inv = np.sum(inv_ps, axis=1)
            tilting_h = 1.0 / sum_inv
            w_raw = inv_ps[np.arange(n), arm_idx] / sum_inv
        elif weight_method == "iptw":
            tilting_h = np.ones(n, dtype=np.float64)
            w_raw = 1.0 / np.clip(e_assigned, 1e-15, 1.0)
        else:  # stabilized_iptw
            tilting_h = np.ones(n, dtype=np.float64)
            marginal_p = np.array([np.mean(arm_idx == k) for k in range(num_arms)], dtype=np.float64)
            w_raw = marginal_p[arm_idx] / np.clip(e_assigned, 1e-15, 1.0)

        w_raw, trunc_bounds = _apply_truncation(w_raw, truncate_quantiles)
        w_norm, w_analysis = _normalize_by_arm(w_raw, arm_idx, num_arms)
        return WeightingResult(
            weight_method=weight_method,
            propensity_matrix=ps_mat,
            tilting_h=tilting_h,
            raw_weights=w_raw,
            normalized_weights=w_norm,
            analysis_weights=w_analysis,
            pairwise_results=None,
            truncation_quantiles=truncate_quantiles,
            truncation_bounds=trunc_bounds,
            transitivity_warning=None,
            optimizer_converged=conv_trace.all_converged,
            optimizer_diagnostics=tuple(conv_trace.failures),
        )


def kish_ess(weights: np.ndarray) -> float:
    if weights.size == 0:
        return 0.0
    sum_w = float(np.sum(weights))
    sum_w2 = float(np.sum(weights * weights))
    if sum_w <= 0.0 or sum_w2 <= 0.0:
        return 0.0
    return float((sum_w * sum_w) / sum_w2)
