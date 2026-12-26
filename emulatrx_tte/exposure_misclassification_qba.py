"""Pure-synthetic time-zero binary exposure misclassification sensitivity analysis.

The observed input is an aggregate 2x2 table at a prespecified outcome horizon.
Each outcome stratum is inverted separately; no individual rows are accepted.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from scipy.special import ndtr

from ._common import ContractError, GateBlockedError, is_strict_number, parse_strict_bool_env
from .misclassification_qba import (
    MIN_COMPATIBLE_DRAWS_FLOOR, PBA_INTERVAL_LIMITATION, _count, _ppf,
    _prior_max, _prior_mean, _safe_public,
)


SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "tte-exposure-misclassification-v1.schema.json"
PRIOR_NAMES = ("se_y1", "se_y0", "sp_y1", "sp_y0")
COUNT_NAMES = ("y1_e1", "y1_e0", "y0_e1", "y0_e0")


def is_exposure_misclassification_qba_enabled() -> bool:
    try:
        return parse_strict_bool_env("EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA", default=True)
    except RuntimeError as exc:
        raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", str(exc)) from exc


def validate_exposure_misclassification_protocol(protocol: dict) -> dict:
    if not is_exposure_misclassification_qba_enabled():
        raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", "Exposure misclassification QBA is disabled")
    if not isinstance(protocol, dict):
        raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
    _safe_public(protocol)
    if protocol.get("data_mode") != "synthetic_only":
        raise ContractError("EXPOSURE_MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(protocol),
                    key=lambda error: (list(map(str, error.absolute_path)), error.message))
    if errors:
        raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", errors[0].message)
    for key in ("t_star", "min_compatible_draw_fraction"):
        if not is_strict_number(protocol[key]):
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"{key} must be finite numeric")
    for key in ("seed", "mc_iterations"):
        if type(protocol[key]) is not int:
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"{key} must be integer")
    for key in COUNT_NAMES:
        if type(protocol["observed_counts"][key]) is not int:
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", "observed 2x2 cells must be integers")
    grid = protocol["qba_grid"]
    for axis in PRIOR_NAMES:
        if any(not is_strict_number(value) for value in grid[axis]):
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"{axis} grid must be finite numeric")
    if math.prod(len(grid[k]) for k in PRIOR_NAMES) > 50000:
        raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", "QBA grid exceeds 50000 cells")
    for outcome in ("y1", "y0"):
        if any(se + sp <= 1 for se, sp in itertools.product(grid[f"se_{outcome}"], grid[f"sp_{outcome}"])):
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"qba_grid contains Se+Sp<=1 for {outcome}")
    priors = protocol["pba_priors"]
    for name in PRIOR_NAMES:
        prior = priors[name]
        if prior["family"] == "trapezoidal":
            values = [prior[k] for k in ("min", "mode_low", "mode_high", "max")]
            if any(not is_strict_number(v) for v in values) or not (0 <= values[0] <= values[1] <= values[2] <= values[3] <= 1 and values[3] > values[0]):
                raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"invalid trapezoidal prior {name}")
        elif any(not is_strict_number(prior[k]) for k in ("alpha", "beta")):
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"invalid beta prior {name}")
        elif prior["alpha"] <= 0 or prior["beta"] <= 0:
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"invalid beta prior {name}")
    for outcome in ("y1", "y0"):
        se, sp = priors[f"se_{outcome}"], priors[f"sp_{outcome}"]
        if _prior_max(se) + _prior_max(sp) <= 1 or _prior_mean(se) + _prior_mean(sp) <= 1:
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"{outcome} prior has no positive information")
    mode = protocol["outcome_correlation_mode"]
    if mode == "non_differential" and (priors["se_y1"] != priors["se_y0"] or priors["sp_y1"] != priors["sp_y0"]):
        raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", "non_differential priors must match across outcome strata")
    for key in ("rho_se", "rho_sp"):
        if key in protocol and not is_strict_number(protocol[key]):
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", f"{key} must be finite numeric")
    return protocol


def draw_exposure_priors(protocol: dict, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Draw the approved outcome-stratified Se/Sp marginals and explicit copula dependence."""
    priors = protocol["pba_priors"]
    mode = protocol["outcome_correlation_mode"]
    draws: dict[str, np.ndarray] = {}
    for prefix, rho_key in (("se", "rho_se"), ("sp", "rho_sp")):
        z1 = rng.standard_normal(n)
        if mode == "non_differential":
            draws[f"{prefix}_y1"] = _ppf(ndtr(z1), priors[f"{prefix}_y1"])
            draws[f"{prefix}_y0"] = draws[f"{prefix}_y1"].copy()
        else:
            z0 = rng.standard_normal(n)
            rho = protocol[rho_key] if mode == "correlated_differential" else 0.0
            draws[f"{prefix}_y1"] = _ppf(ndtr(z1), priors[f"{prefix}_y1"])
            draws[f"{prefix}_y0"] = _ppf(ndtr(rho*z1 + math.sqrt(1-rho*rho)*z0), priors[f"{prefix}_y0"])
    return draws


def _invert_stratum(e1: float, e0: float, se: float, sp: float) -> tuple[float, float]:
    determinant = se + sp - 1
    return ((sp*e1 - (1-sp)*e0)/determinant,
            (se*e0 - (1-se)*e1)/determinant)


def correct_exposure_table(counts: dict, se_y1: float, se_y0: float, sp_y1: float, sp_y0: float) -> dict | None:
    """Invert E*|E,Y in each Y stratum; reject negative cells rather than truncating."""
    if se_y1 + sp_y1 <= 1 or se_y0 + sp_y0 <= 1:
        return None
    y1e1, y1e0 = _invert_stratum(counts["y1_e1"], counts["y1_e0"], se_y1, sp_y1)
    y0e1, y0e0 = _invert_stratum(counts["y0_e1"], counts["y0_e0"], se_y0, sp_y0)
    cells = (y1e1, y1e0, y0e1, y0e0)
    if any(not math.isfinite(cell) or cell < 0 for cell in cells):
        return None
    if y1e1 + y0e1 <= 0 or y1e0 + y0e0 <= 0 or y1e0 <= 0:
        return None
    risk1 = y1e1/(y1e1+y0e1)
    risk0 = y1e0/(y1e0+y0e0)
    return {"corrected_counts": dict(zip(COUNT_NAMES, cells)),
            "corrected_risk_e1": risk1, "corrected_risk_e0": risk0,
            "corrected_rr": risk1/risk0, "corrected_rd": risk1-risk0}


def _observed_effect(counts: dict) -> dict:
    p1 = counts["y1_e1"]/(counts["y1_e1"]+counts["y0_e1"])
    p0 = counts["y1_e0"]/(counts["y1_e0"]+counts["y0_e0"])
    return {"risk_e1": p1, "risk_e0": p0, "rr": p1/p0, "rd": p1-p0}


def analyze_exposure_qba(protocol: dict) -> dict:
    validate_exposure_misclassification_protocol(protocol)
    counts = protocol["observed_counts"]
    observed = _observed_effect(counts)
    axes = [sorted(protocol["qba_grid"][key]) for key in PRIOR_NAMES]
    cells = []
    for values in itertools.product(*axes):
        params = dict(zip(PRIOR_NAMES, values))
        corrected = correct_exposure_table(counts, **params)
        if corrected is None:
            cells.append({**params, "status": "INCOMPATIBLE_WITH_OBSERVED_TABLE", "corrected_counts": None,
                          "corrected_risk_e1": None, "corrected_risk_e0": None, "corrected_rr": None,
                          "corrected_rd": None, "rr_flipped": None, "rd_flipped": None})
            continue
        rd = corrected["corrected_rd"]
        flip = None if observed["rd"] == 0 else (rd == 0 or ((rd > 0) != (observed["rd"] > 0)))
        cells.append({**params, "status": "compatible", **corrected,
                      "rr_flipped": flip, "rd_flipped": flip})
    result = {"status": "passed", "data_mode": "synthetic_only", "t_star": protocol["t_star"],
              "sample_size": sum(counts.values()), "observed_counts": counts, "observed": observed,
              "qba_grid": cells}
    return _safe_public(result)


def render_exposure_qba_svg(result: dict) -> str:
    """Deterministic two-axis flip matrix with hex-only paint values."""
    cells = result["qba_grid"]
    x_pairs = sorted({(c["se_y1"], c["se_y0"]) for c in cells})
    y_pairs = sorted({(c["sp_y1"], c["sp_y0"]) for c in cells})
    lookup = {(c["se_y1"], c["se_y0"], c["sp_y1"], c["sp_y0"]): c for c in cells}
    size = 28
    width, height = 200 + size*len(x_pairs), 130 + size*len(y_pairs)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<text x="16" y="24" fill="#172334" font-size="14">Time-zero exposure misclassification QBA at t*</text>',
             '<text x="16" y="45" fill="#172334" font-size="11">Columns: Se(Y=1, Y=0); rows: Sp(Y=1, Y=0)</text>']
    for xi, (se1, se0) in enumerate(x_pairs):
        x = 180 + xi*size
        parts.append(f'<text x="{x}" y="73" fill="#172334" font-size="8" transform="rotate(-55 {x} 73)">{se1:.2f}/{se0:.2f}</text>')
    for yi, (sp1, sp0) in enumerate(y_pairs):
        y = 100 + yi*size
        parts.append(f'<text x="6" y="{y}" fill="#172334" font-size="8">{sp1:.2f}/{sp0:.2f}</text>')
        for xi, (se1, se0) in enumerate(x_pairs):
            cell = lookup[(se1, se0, sp1, sp0)]
            paint = "#8b9099" if cell["status"] != "compatible" else ("#c74343" if cell["rr_flipped"] else "#287d62")
            parts.append(f'<rect x="{170+xi*size}" y="{82+yi*size}" width="{size-2}" height="{size-2}" fill="{paint}"/>')
    parts.append('</svg>\n')
    return _safe_public(''.join(parts))


def compatible_exposure_draws(protocol: dict, rng: np.random.Generator) -> tuple[dict[str, np.ndarray], dict]:
    """Apply S3's independently diagnosed fraction and count gates to S4 draws.

    This function deliberately stops before any total-error sampling or effect
    interval calculation. It returns only compatible corrected 2x2 tables.
    """
    validate_exposure_misclassification_protocol(protocol)
    m = protocol["mc_iterations"]
    draws = draw_exposure_priors(protocol, rng, m)
    noninfo = ((draws["se_y1"] + draws["sp_y1"] <= 1) |
               (draws["se_y0"] + draws["sp_y0"] <= 1))
    valid = ~noninfo
    observed = protocol["observed_counts"]
    corrected = {key: np.full(m, np.nan) for key in COUNT_NAMES}
    for outcome in ("y1", "y0"):
        se, sp = draws[f"se_{outcome}"], draws[f"sp_{outcome}"]
        determinant = se[valid] + sp[valid] - 1
        e1, e0 = observed[f"{outcome}_e1"], observed[f"{outcome}_e0"]
        corrected[f"{outcome}_e1"][valid] = (sp[valid]*e1 - (1-sp[valid])*e0)/determinant
        corrected[f"{outcome}_e0"][valid] = (se[valid]*e0 - (1-se[valid])*e1)/determinant
    risk_bad = valid & np.logical_or.reduce([~np.isfinite(corrected[k]) | (corrected[k] <= 0) for k in COUNT_NAMES])
    keep = valid & ~risk_bad
    n = int(np.count_nonzero(keep))
    fraction = n/m
    min_fraction = protocol["min_compatible_draw_fraction"]
    diagnostics = {
        "mc_iterations": m, "total_draws": m, "compatible_draws": n,
        "compatible_draw_fraction": fraction, "n_compatible": _count(n),
        "discarded_noninformative_draws": _count(int(np.count_nonzero(noninfo))),
        "discarded_table_incompatible_draws": _count(int(np.count_nonzero(risk_bad))),
        "min_compatible_draw_fraction": min_fraction,
        "min_compatible_draws_floor": MIN_COMPATIBLE_DRAWS_FLOOR,
        "fraction_gate_passed": fraction >= min_fraction,
        "draw_count_floor_passed": n >= MIN_COMPATIBLE_DRAWS_FLOOR,
        "all_draws_rejected": n == 0,
        "interval_limitation": PBA_INTERVAL_LIMITATION,
    }
    if fraction < min_fraction:
        code = "INSUFFICIENT_COMPATIBLE_PBA_DRAWS"
        reason = "兼容抽样比例低于方案预设门槛；全部抽样均被拒绝。" if n == 0 else "兼容抽样比例低于方案预设门槛。"
    elif n < MIN_COMPATIBLE_DRAWS_FLOOR:
        code = "INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT"
        reason = "方案兼容比例已达标，但有效兼容抽样数 < 5，不足非退化分位数输出底线。"
    else:
        code = reason = None
    diagnostics.update(compatibility_gate_status="blocked" if code else "passed",
                       gate_reason_code=code, gate_reason=reason)
    _safe_public(diagnostics)
    if code:
        exc = GateBlockedError(code, reason)
        exc.diagnostics = diagnostics
        raise exc
    return {key: corrected[key][keep] for key in COUNT_NAMES}, diagnostics
