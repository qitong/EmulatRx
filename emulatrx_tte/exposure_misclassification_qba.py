"""Pure-synthetic time-zero binary exposure misclassification sensitivity analysis.

The observed input is an aggregate 2x2 table at a prespecified outcome horizon.
Each outcome stratum is inverted separately; no individual rows are accepted.
"""
from __future__ import annotations

import itertools
import html
import json
import math
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from scipy.special import ndtr

from ._common import (
    ContractError, GateBlockedError, is_strict_number, json_bytes,
    parse_strict_bool_env, read_strict_json,
)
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
    diagnostics = {
        "mc_iterations": m, "total_draws": m, "compatible_draws": n,
        "compatible_draw_fraction": n/m, "n_compatible": _count(n),
        "discarded_noninformative_draws": _count(int(np.count_nonzero(noninfo))),
        "discarded_table_incompatible_draws": _count(int(np.count_nonzero(risk_bad))),
        "min_compatible_draw_fraction": protocol["min_compatible_draw_fraction"],
        "min_compatible_draws_floor": MIN_COMPATIBLE_DRAWS_FLOOR,
        "interval_limitation": PBA_INTERVAL_LIMITATION,
    }
    _enforce_compatibility_gate(diagnostics)
    return {**{key: corrected[key][keep] for key in COUNT_NAMES},
            **{key: draws[key][keep] for key in PRIOR_NAMES}}, diagnostics


def _enforce_compatibility_gate(diagnostics: dict) -> None:
    n = diagnostics["compatible_draws"]
    m = diagnostics["total_draws"]
    fraction = n/m
    min_fraction = diagnostics["min_compatible_draw_fraction"]
    diagnostics.update(compatible_draw_fraction=fraction, n_compatible=_count(n),
                       fraction_gate_passed=fraction >= min_fraction,
                       draw_count_floor_passed=n >= MIN_COMPATIBLE_DRAWS_FLOOR,
                       all_draws_rejected=n == 0)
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


def _effect_arrays(table: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    risk1 = table["y1_e1"]/(table["y1_e1"]+table["y0_e1"])
    risk0 = table["y1_e0"]/(table["y1_e0"]+table["y0_e0"])
    return risk1/risk0, risk1-risk0


def _interval(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def analyze_exposure_misclassification(protocol: dict) -> dict:
    """QBA plus total-error PBA under a multinomial observed-table sampling law."""
    qba = analyze_exposure_qba(protocol)
    rng = np.random.default_rng(protocol["seed"])
    fixed, fixed_diagnostics = compatible_exposure_draws(protocol, rng)
    n_fixed = len(fixed["y1_e1"])
    n_total = qba["sample_size"]
    observed = protocol["observed_counts"]
    probabilities = np.array([observed[key] for key in COUNT_NAMES], dtype=float)/n_total
    sampled = rng.multinomial(n_total, probabilities, size=n_fixed)
    total = {key: np.full(n_fixed, np.nan) for key in COUNT_NAMES}
    for outcome in ("y1", "y0"):
        se, sp = fixed[f"se_{outcome}"], fixed[f"sp_{outcome}"]
        determinant = se+sp-1
        e1 = sampled[:, COUNT_NAMES.index(f"{outcome}_e1")]
        e0 = sampled[:, COUNT_NAMES.index(f"{outcome}_e0")]
        total[f"{outcome}_e1"] = (sp*e1-(1-sp)*e0)/determinant
        total[f"{outcome}_e0"] = (se*e0-(1-se)*e1)/determinant
    total_keep = ~np.logical_or.reduce([~np.isfinite(total[key]) | (total[key] <= 0) for key in COUNT_NAMES])
    diagnostics = dict(fixed_diagnostics)
    diagnostics.update(fixed_table_compatible_draws=n_fixed,
                       discarded_multinomial_incompatible_draws=_count(n_fixed-int(np.count_nonzero(total_keep))),
                       compatible_draws=int(np.count_nonzero(total_keep)))
    _enforce_compatibility_gate(diagnostics)
    fixed_kept = {key: fixed[key][total_keep] for key in COUNT_NAMES}
    total_kept = {key: total[key][total_keep] for key in COUNT_NAMES}
    rr_systematic, rd_systematic = _effect_arrays(fixed_kept)
    rr_total, rd_total = _effect_arrays(total_kept)
    observed_rd = qba["observed"]["rd"]
    pba = {
        "outcome_correlation_mode": protocol["outcome_correlation_mode"],
        "rho_se": protocol.get("rho_se", 1.0 if protocol["outcome_correlation_mode"] == "non_differential" else 0.0),
        "rho_sp": protocol.get("rho_sp", 1.0 if protocol["outcome_correlation_mode"] == "non_differential" else 0.0),
        "priors": protocol["pba_priors"],
        "sampling_model": "multinomial_observed_joint_counts",
        "diagnostics": diagnostics,
        "interval_limitation": PBA_INTERVAL_LIMITATION,
        "systematic_bias_interval_95": {"rr": _interval(rr_systematic), "rd": _interval(rd_systematic)},
        "total_error_simulation_interval_95": {"rr": _interval(rr_total), "rd": _interval(rd_total)},
        "RR_total_95_si": _interval(rr_total), "RD_total_95_si": _interval(rd_total),
        "same_direction_fraction": (float(np.mean(np.sign(rd_total) == np.sign(observed_rd)))
                                    if observed_rd != 0 else None),
    }
    return _safe_public({**qba, "effect_target": "unweighted_marginal_crude_risk_ratio_at_t_star", "pba": pba})


def render_exposure_misclassification_report(result: dict | None,
                                             diagnostics: dict | None = None,
                                             frozen_reference: dict | None = None) -> str:
    """Aggregate-only dossier; a blocked run exposes diagnostics but no effect interval."""
    if result is None and diagnostics is None:
        raise ValueError("result or diagnostics required")
    freeze_note = ""
    if frozen_reference is not None:
        _safe_public(frozen_reference)
        sha = html.escape(str(frozen_reference["frozen_protocol_sha256"]))
        version = html.escape(str(frozen_reference.get("design_version", "")))
        freeze_note = (f'<section id="design-freeze"><h2>方案冻结引用</h2><p>frozen_protocol_sha256: '
                       f'<code>{sha}</code>；design_version: <code>{version}</code>。'
                       '本分析引用该已冻结版本；输入的四格合成频数由本次协议显式提供，未从上游自动核对。</p></section>')
    if result is None:
        reason = html.escape(str(diagnostics.get("gate_reason") or "PBA 兼容抽样门禁阻断。"))
        body = ("<section id=\"exposure-misclassification-qba\"><h2>基线暴露错分门禁阻断</h2>"
                f"<p>{reason} 未输出 QBA/PBA 校正效应或模拟区间。</p>"
                f"<pre>{html.escape(json.dumps(_safe_public(diagnostics), ensure_ascii=False, sort_keys=True))}</pre></section>")
    else:
        pba = result["pba"]
        diag = pba["diagnostics"]
        rr_lo, rr_hi = pba["RR_total_95_si"]
        rd_lo, rd_hi = pba["RD_total_95_si"]
        incompatible = sum(cell["status"] != "compatible" for cell in result["qba_grid"])
        body = ("<section id=\"exposure-misclassification-qba\"><h2>时间零点二分类治疗暴露错分 QBA/PBA</h2>"
                "<p>仅纯合成未加权四格原始整数频数；N 为四格之和。目标为 t* 边际粗风险比。"
                "多项分布传播观测联合频数抽样误差，再按结局分层的显式 Se/Sp 反解；负频数不截断。</p>"
                f"<table><tr><th>t*</th><td>{result['t_star']:g}</td></tr>"
                f"<tr><th>N</th><td>{result['sample_size']}</td></tr>"
                f"<tr><th>观测粗 RR</th><td>{result['observed']['rr']:.4f}</td></tr>"
                f"<tr><th>不兼容 QBA 格点</th><td>{incompatible}</td></tr>"
                f"<tr><th>相关结构</th><td>{html.escape(pba['outcome_correlation_mode'])}</td></tr>"
                f"<tr><th>兼容抽样比例 / 预设下限</th><td>{diag['compatible_draw_fraction']:.4f} / {diag['min_compatible_draw_fraction']:.4f}</td></tr>"
                f"<tr><th>兼容抽样数 / 输出底线</th><td>{diag['compatible_draws']} / {diag['min_compatible_draws_floor']}</td></tr>"
                f"<tr><th>RR 总误差 95% 模拟区间</th><td>{rr_lo:.4f}–{rr_hi:.4f}</td></tr>"
                f"<tr><th>RD 总误差 95% 模拟区间</th><td>{rd_lo:.4f}–{rd_hi:.4f}</td></tr></table>"
                "<p>兼容抽样数至少 5 仅防止退化分位数；不能单独证明尾部分位数稳定或名义覆盖率。</p>"
                f"<figure>{render_exposure_qba_svg(result)}<figcaption>绿色：方向保持；红色：翻转；灰色：列联表不兼容。</figcaption></figure></section>")
    document = ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
                "<title>EmulatRx 基线暴露错分敏感性总报告</title>"
                "<style>body{font:15px sans-serif;color:#172334;background:#f5f7f7;margin:0}main{max-width:980px;margin:28px auto;padding:24px;background:#ffffff}"
                "h1,h2{color:#172334}table{border-collapse:collapse;width:100%}th,td{border:1px solid #b4bec6;padding:8px;text-align:left}"
                "figure{margin:20px 0;overflow:auto}pre{white-space:pre-wrap}</style></head><body><main>"
                "<h1>EmulatRx · 暴露错分定量偏倚分析</h1>" + freeze_note + body +
                "<p>方法学界限：仅模拟时间零点二分类暴露错分；非真实患者数据，非临床疗效或因果实证证明。</p>"
                "</main></body></html>\n")
    return _safe_public(document)


def run_exposure_misclassification_qba(protocol_path: Path, out_dir: Path) -> dict:
    """CLI artifact run; static rejection writes nothing, runtime gate writes diagnostics only."""
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise ContractError("OUTPUT_EXISTS", f"Destination already exists: {out_dir}")
    _, protocol = read_strict_json(Path(protocol_path))
    validate_exposure_misclassification_protocol(protocol)
    try:
        result = analyze_exposure_misclassification(protocol)
    except GateBlockedError as exc:
        out_dir.mkdir(parents=False, exist_ok=False)
        (out_dir / "exposure_misclassification_diagnostics.json").write_bytes(json_bytes(exc.diagnostics))
        (out_dir / "clinician_executive_dossier.html").write_text(
            render_exposure_misclassification_report(None, exc.diagnostics), encoding="utf-8")
        raise
    out_dir.mkdir(parents=False, exist_ok=False)
    (out_dir / "exposure_misclassification_qba.json").write_bytes(json_bytes(result))
    (out_dir / "exposure_misclassification_qba.svg").write_text(render_exposure_qba_svg(result), encoding="utf-8")
    (out_dir / "clinician_executive_dossier.html").write_text(
        render_exposure_misclassification_report(result), encoding="utf-8")
    return result
