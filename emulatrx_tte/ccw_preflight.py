"""Diagnostic-only preflight for the byte-frozen CCW implementation.

The IPCW block mirrors the weight-fitting portion of ccw.py; no Aalen-Johansen
recursion, risk contrast, or bootstrap is present in this module.
"""
from __future__ import annotations

from typing import Any
import numpy as np

from .ccw import (
    _fit_and_predict_logistic_with_col_guard, _fit_logistic_with_col_guard,
    _fit_pooled_admin_ipcw_multiplier, _evaluate_ccw_diagnostic_gates,
    _resolve_ccw_protocol_input, clone_and_censor, validate_ccw_cohort_df,
)


def _fit_ipcw_without_outcome_effects(
    *,
    T_eff: np.ndarray,
    E_eff: np.ndarray,
    has_init: np.ndarray,
    init_day_eff: np.ndarray,
    k_init: np.ndarray,
    k_exit: np.ndarray,
    X_base: np.ndarray,
    X_tv: np.ndarray,
    delta: float,
    grace_days: float,
    m_g: int,
    k_total: int,
    truncate_quantiles: list[float] | None,
    include_admin_ipcw: bool,
) -> dict[str, Any]:
    """Fit the frozen CCW IPCW diagnostics without AJ curves or contrasts."""
    n = T_eff.shape[0]
    k_grid = np.arange(1, k_total + 1, dtype=np.int64)

    # --- Strategy 1 ('initiate_within_grace') ---
    adherent_g = has_init & (init_day_eff <= grace_days + 1e-12)
    R1 = k_exit[:, None] >= k_grid[None, :]
    R1[:, m_g:] = R1[:, m_g:] & adherent_g[:, None]

    W1 = np.where(R1, 1.0, 0.0)
    S_g = k_exit >= (m_g + 1)
    if np.any(S_g):
        idx_sg = np.flatnonzero(S_g)
        y1_sg = adherent_g[idx_sg].astype(np.float64)
        p1_num = float(np.mean(y1_sg))
        if 0.0 < p1_num < 1.0:
            if X_tv.shape[2] > 0:
                # Fit discrete-time grace-window initiation hazard P(A_{i,k}=1 | A_bar_{k-1}=0, T>(k-1)Delta, k, X_base, X_tv)
                k_g_grid = np.arange(1, m_g + 1, dtype=np.int64)
                E1_g = (k_exit[:, None] >= k_g_grid[None, :]) & (
                    (~has_init[:, None]) | (k_init[:, None] >= k_g_grid[None, :])
                )
                A1_g = E1_g & has_init[:, None] & (k_init[:, None] == k_g_grid[None, :])

                lam_sg = np.zeros((idx_sg.size, m_g), dtype=np.float64)
                active_g_ks: list[int] = []
                for k in range(1, m_g + 1):
                    n_ek = int(np.sum(E1_g[:, k - 1]))
                    if n_ek == 0:
                        continue
                    sum_ak = int(np.sum(A1_g[:, k - 1]))
                    if sum_ak == 0:
                        lam_sg[:, k - 1] = 0.0
                    elif sum_ak == n_ek:
                        lam_sg[:, k - 1] = 1.0
                    else:
                        active_g_ks.append(k)

                if active_g_ks:
                    tr_s: list[np.ndarray] = []
                    tr_k: list[np.ndarray] = []
                    tr_y: list[np.ndarray] = []
                    ev_s: list[np.ndarray] = []
                    ev_k: list[np.ndarray] = []
                    for k in active_g_ks:
                        idx_ek = np.flatnonzero(E1_g[:, k - 1])
                        tr_s.append(idx_ek)
                        tr_k.append(np.full(idx_ek.size, k, dtype=np.int64))
                        tr_y.append(A1_g[idx_ek, k - 1].astype(np.float64))
                        ev_s.append(idx_sg)
                        ev_k.append(np.full(idx_sg.size, k, dtype=np.int64))

                    tr_s_cat = np.concatenate(tr_s)
                    tr_k_cat = np.concatenate(tr_k)
                    tr_y_cat = np.concatenate(tr_y)
                    ev_s_cat = np.concatenate(ev_s)
                    ev_k_cat = np.concatenate(ev_k)

                    tr_feats: list[np.ndarray] = []
                    ev_feats: list[np.ndarray] = []
                    if len(active_g_ks) > 1:
                        tr_feats.append(
                            np.column_stack([(tr_k_cat == kv).astype(np.float64) for kv in active_g_ks[1:]])
                        )
                        ev_feats.append(
                            np.column_stack([(ev_k_cat == kv).astype(np.float64) for kv in active_g_ks[1:]])
                        )
                    tr_feats.append(X_base[tr_s_cat])
                    tr_feats.append(X_tv[tr_s_cat, tr_k_cat - 1, :])
                    ev_feats.append(X_base[ev_s_cat])
                    ev_feats.append(X_tv[ev_s_cat, ev_k_cat - 1, :])

                    pred_lam = _fit_and_predict_logistic_with_col_guard(
                        np.column_stack(tr_feats),
                        tr_y_cat,
                        np.column_stack(ev_feats),
                    )
                    n_sg = idx_sg.size
                    for pos_idx, k in enumerate(active_g_ks):
                        lam_sg[:, k - 1] = pred_lam[pos_idx * n_sg : (pos_idx + 1) * n_sg]

                p1_hat = 1.0 - np.prod(1.0 - np.clip(lam_sg, 0.0, 1.0), axis=1)
            else:
                p1_hat = _fit_logistic_with_col_guard(X_base[idx_sg], y1_sg)

            adh_local = adherent_g[idx_sg]
            adh_idx = idx_sg[adh_local]
            w1_post = p1_num / np.clip(p1_hat[adh_local], 1e-12, 1.0)
            W1[adh_idx, m_g:] = w1_post[:, None] * R1[adh_idx, m_g:].astype(np.float64)
        elif p1_num == 0.0:
            W1[:, m_g:] = 0.0

    if include_admin_ipcw:
        adm_m1 = _fit_pooled_admin_ipcw_multiplier(
            risk_mask=R1,
            k_exit=k_exit,
            E_eff=E_eff,
            X_base=X_base,
            X_tv=X_tv,
            k_total=k_total,
        )
        W1 = W1 * adm_m1

    W1_pre_trunc = W1.copy()
    s1_start_k = 1 if include_admin_ipcw else (m_g + 1)
    if truncate_quantiles is not None:
        for k in range(s1_start_k, k_total + 1):
            mk = R1[:, k - 1]
            if np.any(mk):
                lo, hi = np.quantile(W1[mk, k - 1], truncate_quantiles)
                W1[mk, k - 1] = np.clip(W1[mk, k - 1], float(lo), float(hi))

    active_r1_mask = R1[:, (s1_start_k - 1) :]
    if np.any(active_r1_mask):
        clipped1 = np.abs(W1[:, (s1_start_k - 1) :][active_r1_mask] - W1_pre_trunc[:, (s1_start_k - 1) :][active_r1_mask]) > 1e-12
        trunc_frac_1 = float(np.mean(clipped1))
    else:
        trunc_frac_1 = 0.0

    # --- Strategy 0 ('never_initiate') ---
    E0 = (k_exit[:, None] >= k_grid[None, :]) & ((~has_init[:, None]) | (k_init[:, None] >= k_grid[None, :]))
    R0 = E0 & ((~has_init[:, None]) | (k_init[:, None] > k_grid[None, :]))

    p0_num = np.ones(k_total, dtype=np.float64)
    active_ks: list[int] = []
    for k in range(1, k_total + 1):
        n_ent = int(np.sum(E0[:, k - 1]))
        if n_ent == 0:
            continue
        pn = float(np.sum(R0[:, k - 1])) / float(n_ent)
        p0_num[k - 1] = pn
        if 0.0 < pn < 1.0:
            active_ks.append(k)

    factor0 = np.ones((n, k_total), dtype=np.float64)
    if active_ks:
        subj_parts0: list[np.ndarray] = []
        k_parts0: list[np.ndarray] = []
        y_parts0: list[np.ndarray] = []
        for k in active_ks:
            idx_k = np.flatnonzero(E0[:, k - 1])
            subj_parts0.append(idx_k)
            k_parts0.append(np.full(idx_k.size, k, dtype=np.int64))
            y_parts0.append(R0[idx_k, k - 1].astype(np.float64))

        subj_cat0 = np.concatenate(subj_parts0)
        k_cat0 = np.concatenate(k_parts0)
        y_cat0 = np.concatenate(y_parts0)

        feat0: list[np.ndarray] = []
        if len(active_ks) > 1:
            ind0 = np.column_stack([(k_cat0 == kv).astype(np.float64) for kv in active_ks[1:]])
            feat0.append(ind0)
        feat0.append(X_base[subj_cat0])
        if X_tv.shape[2] > 0:
            feat0.append(X_tv[subj_cat0, k_cat0 - 1, :])
        X_pool0 = np.column_stack(feat0)
        p0_hat_all = _fit_logistic_with_col_guard(X_pool0, y_cat0)

        offset = 0
        for k in active_ks:
            idx_k = np.flatnonzero(E0[:, k - 1])
            cnt = idx_k.size
            p_sub = p0_hat_all[offset : offset + cnt]
            factor0[idx_k, k - 1] = p0_num[k - 1] / np.clip(p_sub, 1e-12, 1.0)
            offset += cnt

    W0 = np.cumprod(factor0, axis=1) * R0.astype(np.float64)
    if include_admin_ipcw:
        adm_m0 = _fit_pooled_admin_ipcw_multiplier(
            risk_mask=R0,
            k_exit=k_exit,
            E_eff=E_eff,
            X_base=X_base,
            X_tv=X_tv,
            k_total=k_total,
        )
        W0 = W0 * adm_m0

    W0_pre_trunc = W0.copy()
    if truncate_quantiles is not None:
        for k in range(1, k_total + 1):
            mk = R0[:, k - 1]
            if np.any(mk):
                lo, hi = np.quantile(W0[mk, k - 1], truncate_quantiles)
                W0[mk, k - 1] = np.clip(W0[mk, k - 1], float(lo), float(hi))

    if np.any(R0):
        trunc_frac_0 = float(np.mean(np.abs(W0[R0] - W0_pre_trunc[R0]) > 1e-12))
    else:
        trunc_frac_0 = 0.0

    return {
        "R1": R1, "W1": W1, "W1_pre_trunc": W1_pre_trunc, "trunc_frac_1": trunc_frac_1,
        "R0": R0, "W0": W0, "W0_pre_trunc": W0_pre_trunc, "trunc_frac_0": trunc_frac_0,
    }


def diagnose_ccw_preflight(protocol: dict, cohort_df: Any, person_period_df: Any) -> tuple[dict, int]:
    """Return eligibility, weighting and balance gates; never inspect event contrasts."""
    _, normalized = _resolve_ccw_protocol_input(protocol)
    validated = validate_ccw_cohort_df(cohort_df, normalized, person_period_covariates=person_period_df)
    _, attrition = clone_and_censor(validated["df"], normalized, person_period_covariates=person_period_df)
    gp = normalized["grace_period_spec"]
    delta = float(gp["period_length_days"])
    grace = float(gp["grace_period_days"])
    m_g = int(round(grace / delta))
    k_total = int(round(float(gp["max_followup_days"]) / delta))
    ipcw = normalized["ipcw_spec"]
    fitted = _fit_ipcw_without_outcome_effects(
        T_eff=validated["T_eff"], E_eff=validated["E_eff"],
        has_init=validated["has_init"], init_day_eff=validated["init_day_eff"],
        k_init=validated["k_init"], k_exit=validated["k_exit"],
        X_base=validated["X_base"], X_tv=validated["X_tv"],
        delta=delta, grace_days=grace, m_g=m_g, k_total=k_total,
        truncate_quantiles=ipcw["truncate_quantiles"],
        include_admin_ipcw=bool(ipcw["include_admin_ipcw"]),
    )
    diagnostics = _evaluate_ccw_diagnostic_gates(
        protocol=normalized, fit_res=fitted, X_base=validated["X_base"],
        cov_names=validated["base_cov_names"], X_tv=validated["X_tv"],
        tv_cov_names=validated["tv_cov_names"],
    )
    result = {"gate_status": diagnostics["gate_status"],
              "gate_failures": diagnostics["gate_failures"],
              "diagnostics": diagnostics, "attrition": attrition}
    return result, 0 if diagnostics["gate_status"] == "passed" else 3
