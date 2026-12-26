"""Synthetic-only t* outcome-misclassification QBA and probability bias analysis.

The Monte Carlo interval propagates prespecified misclassification priors and
effective-sample-size binomial uncertainty on the corrected logit scale.
No individual records are accepted or emitted.
"""
from __future__ import annotations

import html
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np
from jsonschema import Draft202012Validator
from scipy.special import expit, logit, ndtr
from scipy.stats import beta as beta_distribution

from ._common import (
    ContractError,
    GateBlockedError,
    atomic_publish,
    atomic_write_bytes,
    atomic_write_text,
    check_synthetic_execution_guard,
    is_strict_number,
    json_bytes,
    read_strict_json,
)


SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "tte-misclassification-v1.schema.json"
PRIOR_NAMES = ("se_treated", "se_control", "sp_treated", "sp_control")
LEAK = re.compile(r"(?i)(?<![A-Za-z0-9])(?:SYN|SIM)-[A-Za-z0-9_*-]+")
ROW_KEYS = re.compile(r"(?i)(?:^|_)(?:rows?|records?|patients?|subjects?|persons?|individuals?|case_ids?|subject_ids?|patient_ids?|mrn|usubjid|ipd|cohort|cohort_csv|csv_text|csv_base64|raw_data)(?:$|_)")
MIN_COMPATIBLE_DRAWS_FLOOR = 5
PBA_INTERVAL_LIMITATION = (
    "compatible_draws >= 5 is only the minimum sample count for nondegenerate quantile output; "
    "it does not by itself establish stability of the 2.5%/97.5% tail quantiles or nominal coverage."
)
PBA_INTERVAL_LIMITATION_ZH = (
    "兼容抽样数 >= 5 仅是防止退化分位数输出的最低样本数底线；"
    "不能单独证明 2.5%/97.5% 尾部分位数稳定或名义覆盖率达标。"
)


def is_outcome_misclassification_qba_enabled() -> bool:
    from ._common import parse_strict_bool_env

    try:
        return parse_strict_bool_env("EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA", default=True)
    except RuntimeError as exc:
        raise ContractError("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", str(exc)) from exc


def _enabled() -> None:
    if not is_outcome_misclassification_qba_enabled():
        raise ContractError("OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "Outcome misclassification QBA is disabled")


def _safe_public(value: object) -> object:
    """Reject row-shaped fields, synthetic IDs and nonfinite values at every depth."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or ROW_KEYS.search(key) or LEAK.search(key):
                raise ContractError("ROW_LEVEL_DATA_PROHIBITED", "row-level field or identifier is prohibited")
            _safe_public(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _safe_public(item)
    elif isinstance(value, str):
        if LEAK.search(value):
            raise ContractError("ROW_LEVEL_DATA_PROHIBITED", "synthetic individual identifier is prohibited")
    elif type(value) is float and not math.isfinite(value):
        raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", "nonfinite numeric input is prohibited")
    return value


def _prior_mean(prior: dict) -> float:
    if prior["family"] == "beta":
        scale = max(prior["alpha"], prior["beta"])
        return (prior["alpha"] / scale) / ((prior["alpha"] / scale) + (prior["beta"] / scale))
    a, b, c, d = (prior[k] for k in ("min", "mode_low", "mode_high", "max"))
    # Shift to zero before squaring: the direct analytic form loses precision
    # when a narrow prior lies far from zero.
    b0, c0, d0 = b-a, c-a, d-a
    return a + ((d0*d0 + c0*d0 + c0*c0) - b0*b0) / (3*(d0+c0-b0))


def _prior_max(prior: dict) -> float:
    return 1.0 if prior["family"] == "beta" else prior["max"]


def validate_misclassification_protocol(protocol: dict) -> dict:
    _enabled()
    if not isinstance(protocol, dict):
        raise ContractError("MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
    _safe_public(protocol)
    if protocol.get("data_mode") != "synthetic_only":
        raise ContractError("MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(protocol), key=lambda e: (list(map(str, e.absolute_path)), e.message))
    if errors:
        raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", errors[0].message)
    # jsonschema accepts bool as integer and inf as number; this module does not.
    for key in ("t_star", "min_compatible_draw_fraction"):
        if not is_strict_number(protocol[key]):
            raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"{key} must be finite numeric")
    for key in ("seed", "mc_iterations"):
        if key in protocol and type(protocol[key]) is not int:
            raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"{key} must be integer")
    for group in ("observed_risks", "effective_sample_sizes"):
        for val in protocol[group].values():
            if not is_strict_number(val):
                raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"{group} must contain finite numbers")
    grid = protocol["qba_grid"]
    for axis in PRIOR_NAMES:
        if any(not is_strict_number(v) for v in grid[axis]):
            raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"{axis} grid must be finite numeric")
    cells = math.prod(len(grid[k]) for k in PRIOR_NAMES)
    if cells > 50000:
        raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", "QBA grid exceeds 50000 cells")
    for arm in ("treated", "control"):
        if any(se + sp <= 1 for se, sp in itertools.product(grid[f"se_{arm}"], grid[f"sp_{arm}"])):
            raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"qba_grid contains Se+Sp<=1 for {arm}")
    priors = protocol["pba_priors"]
    for name, prior in priors.items():
        if prior["family"] == "trapezoidal":
            values = [prior[k] for k in ("min", "mode_low", "mode_high", "max")]
            if any(not is_strict_number(v) for v in values) or not (0 <= values[0] <= values[1] <= values[2] <= values[3] <= 1 and values[3] > values[0]):
                raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"invalid trapezoidal prior {name}")
        elif any(not is_strict_number(prior[k]) for k in ("alpha", "beta")):
            raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"invalid beta prior {name}")
    for arm in ("treated", "control"):
        se, sp = priors[f"se_{arm}"], priors[f"sp_{arm}"]
        if _prior_max(se) + _prior_max(sp) <= 1 or _prior_mean(se) + _prior_mean(sp) <= 1:
            raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"{arm} prior has no positive information")
    mode = protocol["arm_correlation_mode"]
    if mode == "non_differential" and (priors["se_treated"] != priors["se_control"] or priors["sp_treated"] != priors["sp_control"]):
        raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", "non_differential priors must match across arms")
    for key in ("rho_se", "rho_sp"):
        if key in protocol and not is_strict_number(protocol[key]):
            raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", f"{key} must be finite numeric")
    return protocol


def _trapezoid_ppf(u: np.ndarray, prior: dict) -> np.ndarray:
    a, b, c, d = (float(prior[k]) for k in ("min", "mode_low", "mode_high", "max"))
    height = 2.0 / (d + c - b - a)
    area_left = height * (b - a) / 2
    area_middle = height * (c - b)
    result = np.empty_like(u)
    left = u < area_left
    right = u > area_left + area_middle
    middle = ~(left | right)
    if b > a:
        result[left] = a + np.sqrt(2 * u[left] * (b - a) / height)
    if c > b:
        result[middle] = b + (u[middle] - area_left) / height
    if d > c:
        result[right] = d - np.sqrt(2 * (1-u[right]) * (d-c) / height)
    # Boundary segments with zero width have empty interiors. Assign exact endpoints.
    if b == a:
        result[left] = a
    if c == b:
        result[middle] = b
    if d == c:
        result[right] = d
    return result


def _ppf(u: np.ndarray, prior: dict) -> np.ndarray:
    u = np.clip(u, np.finfo(float).eps, 1 - np.finfo(float).eps)
    if prior["family"] == "beta":
        return beta_distribution.ppf(u, prior["alpha"], prior["beta"])
    return _trapezoid_ppf(u, prior)


def _draw_priors(protocol: dict, rng: np.random.Generator, m: int) -> dict[str, np.ndarray]:
    priors = protocol["pba_priors"]
    mode = protocol["arm_correlation_mode"]
    result = {}
    for prefix, rho_key in (("se", "rho_se"), ("sp", "rho_sp")):
        z1 = rng.standard_normal(m)
        if mode == "non_differential":
            treated = _ppf(ndtr(z1), priors[f"{prefix}_treated"])
            result[f"{prefix}_treated"] = treated
            result[f"{prefix}_control"] = treated.copy()
        else:
            z2 = rng.standard_normal(m)
            rho = protocol[rho_key] if mode == "correlated_differential" else 0.0
            result[f"{prefix}_treated"] = _ppf(ndtr(z1), priors[f"{prefix}_treated"])
            result[f"{prefix}_control"] = _ppf(ndtr(rho*z1 + math.sqrt(1-rho*rho)*z2), priors[f"{prefix}_control"])
    return result


def _correct(p_obs: float | np.ndarray, se: float | np.ndarray, sp: float | np.ndarray):
    return (p_obs - (1-sp)) / (se+sp-1)


def _flip(rd: float, observed_rd: float) -> bool | None:
    if observed_rd == 0:
        return None
    return rd == 0 or (rd > 0) != (observed_rd > 0)


def _qba(protocol: dict) -> list[dict]:
    p1, p0 = (protocol["observed_risks"][k] for k in ("treated", "control"))
    observed_rd = p1 - p0
    grid = protocol["qba_grid"]
    cells = []
    for se1, se0, sp1, sp0 in itertools.product(*(grid[k] for k in PRIOR_NAMES)):
        cell = {"se_treated": se1, "se_control": se0, "sp_treated": sp1, "sp_control": sp0}
        compatible = (1-sp1 <= p1 <= se1 and 1-sp0 <= p0 <= se0)
        if compatible:
            c1, c0 = float(_correct(p1, se1, sp1)), float(_correct(p0, se0, sp0))
            compatible = 0 <= c1 <= 1 and 0 < c0 <= 1
        if not compatible:
            cell.update(status="INCOMPATIBLE_WITH_OBSERVED_RISK", corrected_p1=None, corrected_p0=None,
                        corrected_rr=None, corrected_rd=None, rr_flipped=None, rd_flipped=None)
        else:
            rd, rr = c1-c0, c1/c0
            flipped = _flip(rd, observed_rd)
            cell.update(status="compatible", corrected_p1=c1, corrected_p0=c0,
                        corrected_rr=rr, corrected_rd=rd, rr_flipped=flipped, rd_flipped=flipped)
        cells.append(cell)
    return cells


def _interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def _count(value: int) -> int | str:
    return value if value >= 5 else "<5"


def extract_upstream_aggregates(estimates: dict, diagnostics: dict, t_star: float) -> dict:
    """Read only passed TTE aggregate CIF and per-arm ESS at the requested horizon."""
    try:
        summaries = estimates["arm_cif_summaries"]
        ess_by_arm = diagnostics["ess_diagnostics"]["by_arm"]
        by_role = {}
        for arm_id, summary in summaries.items():
            role = summary["role"]
            if role not in ("active", "control"):
                continue
            matching = [row for row in summary["horizons"].values()
                        if abs(float(row["horizon_day"]) - float(t_star)) <= 1e-8]
            if len(matching) != 1:
                raise ValueError("t_star must match one prespecified upstream horizon")
            by_role[role] = (matching[0]["cif_primary"], ess_by_arm[arm_id]["ess"])
        treated, control = by_role["active"], by_role["control"]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ContractError("UPSTREAM_AGGREGATE_UNAVAILABLE", "passed upstream TTE lacks t* primary CIF or per-arm ESS") from exc
    values = (treated[0], control[0], treated[1], control[1])
    if any(not is_strict_number(v) or v <= 0 for v in values):
        raise ContractError("UPSTREAM_AGGREGATE_UNAVAILABLE", "upstream aggregate risks or ESS invalid")
    return {"observed_risks": {"treated": treated[0], "control": control[0]},
            "effective_sample_sizes": {"treated": treated[1], "control": control[1]}}


def bind_upstream_aggregates(protocol: dict, estimates: dict, diagnostics: dict) -> dict:
    """Fill missing aggregate fields; reject claims inconsistent with the linked run."""
    if not isinstance(protocol, dict) or not is_strict_number(protocol.get("t_star")):
        raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", "t_star must be provided for upstream extraction")
    aggregate = extract_upstream_aggregates(estimates, diagnostics, protocol["t_star"])
    bound = dict(protocol)
    for key, source in aggregate.items():
        if key in bound and bound[key] != source:
            raise ContractError("UPSTREAM_AGGREGATE_MISMATCH", f"{key} differs from passed upstream aggregate")
        bound[key] = source
    return bound


def analyze_misclassification(protocol: dict) -> dict:
    validate_misclassification_protocol(protocol)
    check_synthetic_execution_guard()
    m = protocol.get("mc_iterations", 10000)
    rng = np.random.default_rng(protocol["seed"])
    draws = _draw_priors(protocol, rng, m)
    check_synthetic_execution_guard()
    noninfo = (draws["se_treated"] + draws["sp_treated"] <= 1) | (draws["se_control"] + draws["sp_control"] <= 1)
    valid = ~noninfo
    p1, p0 = (float(protocol["observed_risks"][k]) for k in ("treated", "control"))
    c1 = np.full(m, np.nan)
    c0 = np.full(m, np.nan)
    c1[valid] = _correct(p1, draws["se_treated"][valid], draws["sp_treated"][valid])
    c0[valid] = _correct(p0, draws["se_control"][valid], draws["sp_control"][valid])
    risk_bad = valid & (~np.isfinite(c1) | ~np.isfinite(c0) | (c1 <= 0) | (c1 >= 1) | (c0 <= 0) | (c0 >= 1))
    keep = valid & ~risk_bad
    n = int(np.count_nonzero(keep))
    diagnostics = {
        "mc_iterations": m,
        "total_draws": m,
        "compatible_draws": n,
        "compatible_draw_fraction": n/m,
        "n_compatible": _count(n),
        "discarded_noninformative_draws": _count(int(np.count_nonzero(noninfo))),
        "discarded_risk_incompatible_draws": _count(int(np.count_nonzero(risk_bad))),
        "min_compatible_draw_fraction": protocol["min_compatible_draw_fraction"],
        "min_compatible_draws_floor": MIN_COMPATIBLE_DRAWS_FLOOR,
        "fraction_gate_passed": n/m >= protocol["min_compatible_draw_fraction"],
        "draw_count_floor_passed": n >= MIN_COMPATIBLE_DRAWS_FLOOR,
        "all_draws_rejected": n == 0,
        "interval_limitation": PBA_INTERVAL_LIMITATION,
    }
    if n/m < protocol["min_compatible_draw_fraction"]:
        code = "INSUFFICIENT_COMPATIBLE_PBA_DRAWS"
        reason = "兼容抽样比例低于方案预设门槛；全部抽样均被拒绝。" if n == 0 else "兼容抽样比例低于方案预设门槛。"
    elif n < MIN_COMPATIBLE_DRAWS_FLOOR:
        code = "INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT"
        reason = "方案兼容比例已达标，但有效兼容抽样数 < 5，不足非退化分位数输出底线。"
    else:
        code = None
        reason = None
    diagnostics.update(compatibility_gate_status="blocked" if code else "passed",
                       gate_reason_code=code, gate_reason=reason)
    if code:
        exc = GateBlockedError(code, reason)
        exc.diagnostics = _safe_public(diagnostics)
        raise exc
    c1, c0 = c1[keep], c0[keep]
    rr, rd = c1/c0, c1-c0
    n1, n0 = (float(protocol["effective_sample_sizes"][k]) for k in ("treated", "control"))
    # Delta method from observed binomial risks to corrected logits. This has
    # the uncorrected logit-Wald limit when Se=Sp=1.
    d1 = draws["se_treated"][keep] + draws["sp_treated"][keep] - 1
    d0 = draws["se_control"][keep] + draws["sp_control"][keep] - 1
    sd1 = math.sqrt(p1*(1-p1)/n1) / (d1*c1*(1-c1))
    sd0 = math.sqrt(p0*(1-p0)/n0) / (d0*c0*(1-c0))
    total1 = expit(logit(c1) + sd1*rng.standard_normal(n))
    total0 = expit(logit(c0) + sd0*rng.standard_normal(n))
    total_rr, total_rd = total1/total0, total1-total0
    observed_rd = p1-p0
    result = {
        "status": "passed", "data_mode": "synthetic_only", "t_star": protocol["t_star"],
        "observed": {"p1": p1, "p0": p0, "rr": p1/p0, "rd": observed_rd},
        "qba_grid": _qba(protocol),
        "pba": {
            "arm_correlation_mode": protocol["arm_correlation_mode"],
            "rho_se": protocol.get("rho_se", 1.0 if protocol["arm_correlation_mode"] == "non_differential" else 0.0),
            "rho_sp": protocol.get("rho_sp", 1.0 if protocol["arm_correlation_mode"] == "non_differential" else 0.0),
            "priors": protocol["pba_priors"],
            "diagnostics": diagnostics,
            "interval_limitation": PBA_INTERVAL_LIMITATION,
            "systematic_bias_interval_95": {"rr": _interval(rr), "rd": _interval(rd)},
            "total_error_simulation_interval_95": {"rr": _interval(total_rr), "rd": _interval(total_rd)},
            "RR_total_95_si": _interval(total_rr),
            "RD_total_95_si": _interval(total_rd),
            "same_direction_fraction": (float(np.mean(np.sign(total_rd) == np.sign(observed_rd)))
                                        if observed_rd != 0 else None),
        },
    }
    return _safe_public(result)


def render_qba_svg(result: dict) -> str:
    """Deterministic 2D heatmap: Se pair on x, Sp pair on y; hex paints only."""
    cells = result["qba_grid"]
    x_pairs = list(dict.fromkeys((c["se_treated"], c["se_control"]) for c in cells))
    y_pairs = list(dict.fromkeys((c["sp_treated"], c["sp_control"]) for c in cells))
    lookup = {(c["se_treated"], c["se_control"], c["sp_treated"], c["sp_control"]): c for c in cells}
    cell_size = 28
    width, height = 180 + cell_size*len(x_pairs), 130 + cell_size*len(y_pairs)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" height="auto" style="max-width:100%;height:auto;display:block">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<text x="16" y="24" fill="#172334" font-size="14">Outcome misclassification QBA at t*</text>',
             '<text x="16" y="45" fill="#172334" font-size="11">Columns: Se(treated, control); rows: Sp(treated, control)</text>']
    for xi, (se1, se0) in enumerate(x_pairs):
        parts.append(f'<text x="{160+xi*cell_size}" y="73" fill="#172334" font-size="8" transform="rotate(-55 {160+xi*cell_size} 73)">{se1:.2f}/{se0:.2f}</text>')
    for yi, (sp1, sp0) in enumerate(y_pairs):
        parts.append(f'<text x="6" y="{100+yi*cell_size}" fill="#172334" font-size="8">{sp1:.2f}/{sp0:.2f}</text>')
        for xi, (se1, se0) in enumerate(x_pairs):
            cell = lookup[(se1, se0, sp1, sp0)]
            color = "#8b9099" if cell["status"] != "compatible" else ("#c74343" if cell["rr_flipped"] else "#287d62")
            parts.append(f'<rect x="{150+xi*cell_size}" y="{82+yi*cell_size}" width="{cell_size-2}" height="{cell_size-2}" fill="{color}"/>')
    parts.append('</svg>\n')
    return _safe_public(''.join(parts))


def render_misclassification_section(result: dict | None, diagnostics: dict | None = None) -> str:
    """HTML section for a dossier; blocked runs expose diagnostics alone."""
    if result is None and diagnostics is None:
        raise ValueError("result or diagnostics required")
    if result is None:
        reason = html.escape(diagnostics.get("gate_reason") or "PBA 兼容抽样门禁阻断。")
        body = ("<h2>主结局错分 PBA 兼容抽样门禁阻断</h2>"
                f"<p>{reason} 未输出校正效应或模拟区间。</p>"
                f"<p>{PBA_INTERVAL_LIMITATION_ZH}</p>"
                f"<pre>{html.escape(json.dumps(_safe_public(diagnostics), ensure_ascii=False, sort_keys=True))}</pre>")
    else:
        pba = result["pba"]
        rr_lo, rr_hi = pba["RR_total_95_si"]
        rd_lo, rd_hi = pba["RD_total_95_si"]
        compatible = sum(c["status"] == "compatible" for c in result["qba_grid"])
        incompatible = len(result["qba_grid"]) - compatible
        body = ("<h2>主结局 t* 测量错分敏感性分析</h2>"
                "<p>仅纯合成汇总输入。QBA 翻转矩阵灰色格点与观测风险不兼容；PBA 同时传播先验系统误差与有效样本量随机误差。</p>"
                f"<table><tr><th>主评估时间 t*</th><td>{result['t_star']:g}</td></tr>"
                f"<tr><th>兼容 / 不兼容 QBA 格点</th><td>{compatible} / {incompatible}</td></tr>"
                f"<tr><th>臂间相关结构</th><td>{html.escape(pba['arm_correlation_mode'])}</td></tr>"
                f"<tr><th>PBA 兼容抽样率 / 下限</th><td>{pba['diagnostics']['compatible_draw_fraction']:.4f} / {pba['diagnostics']['min_compatible_draw_fraction']:.4f}</td></tr>"
                f"<tr><th>PBA 兼容抽样数 / 输出底线</th><td>{pba['diagnostics']['compatible_draws']} / {pba['diagnostics']['min_compatible_draws_floor']}</td></tr>"
                f"<tr><th>RR 总误差 95% 模拟区间</th><td>{rr_lo:.4f}–{rr_hi:.4f}</td></tr>"
                f"<tr><th>RD 总误差 95% 模拟区间</th><td>{rd_lo:.4f}–{rd_hi:.4f}</td></tr></table>"
                f"<p>{PBA_INTERVAL_LIMITATION_ZH}</p>"
                f"<figure>{render_qba_svg(result)}<figcaption>绿色：效应方向保持；红色：跨越无效线；灰色：与观测风险不兼容。</figcaption></figure>")
    return _safe_public(f'<section id="outcome-misclassification-qba">{body}</section>')


def render_misclassification_report(result: dict | None, diagnostics: dict | None = None) -> str:
    """Self-contained aggregate-only dossier; blocked runs expose diagnostics alone."""
    section = render_misclassification_section(result, diagnostics)
    document = ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
                "<title>EmulatRx 主结局错分敏感性总报告</title>"
                "<style>body{font:15px sans-serif;color:#172334;background:#f5f7f7;margin:0}main{max-width:980px;margin:28px auto;padding:24px;background:#ffffff}"
                "h1,h2{color:#172334}table{border-collapse:collapse;width:100%}th,td{border:1px solid #b4bec6;padding:8px;text-align:left}"
                "figure{margin:20px 0;overflow:auto}pre{white-space:pre-wrap}</style></head><body><main>"
                "<h1>EmulatRx · 主结局错分定量偏倚分析</h1>" + section +
                "<p>方法学界限：仅模拟主评估时间点二分类累计事件的测量错分，非真实患者数据，非临床疗效或因果实证证明。</p>"
                "</main></body></html>\n")
    return _safe_public(document)


def run_misclassification_qba(protocol_path: Path, out_dir: Path, *, upstream_status: dict | None = None,
                              upstream_estimates: dict | None = None, upstream_diagnostics: dict | None = None) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise ContractError("OUTPUT_EXISTS", f"Destination already exists: {out_dir}")

    _, protocol = read_strict_json(Path(protocol_path))
    if not isinstance(protocol, dict) or protocol.get("data_mode") != "synthetic_only":
        raise ContractError("MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
    if upstream_status is not None:
        if upstream_status.get("data_mode", upstream_status.get("source_mode")) != "synthetic_only":
            raise ContractError("MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "upstream run is not synthetic_only")
        if upstream_status.get("gate_status") == "blocked" or upstream_status.get("exit_code") == 3:
            raise GateBlockedError("UPSTREAM_GATE_BLOCKED", "upstream TTE gate is blocked")
        if upstream_estimates is None or upstream_diagnostics is None:
            raise ContractError("UPSTREAM_AGGREGATE_UNAVAILABLE", "upstream aggregate estimates and diagnostics are required")
        protocol = bind_upstream_aggregates(protocol, upstream_estimates, upstream_diagnostics)
    validate_misclassification_protocol(protocol)
    try:
        result = analyze_misclassification(protocol)
    except GateBlockedError as exc:
        if getattr(exc, "diagnostics", None) is not None:
            diag_bytes = json_bytes(exc.diagnostics)
            report_html = render_misclassification_report(None, exc.diagnostics)
            def _populate_blocked(stage: Path) -> None:
                atomic_write_bytes(stage / "misclassification_diagnostics.json", diag_bytes)
                atomic_write_text(stage / "clinician_executive_dossier.html", report_html)
            atomic_publish(out_dir, _populate_blocked)
        raise
    qba_bytes = json_bytes(result)
    svg_text = render_qba_svg(result)
    report_html = render_misclassification_report(result)
    def _populate_passed(stage: Path) -> None:
        atomic_write_bytes(stage / "misclassification_qba.json", qba_bytes)
        atomic_write_text(stage / "misclassification_qba.svg", svg_text)
        atomic_write_text(stage / "clinician_executive_dossier.html", report_html)
    atomic_publish(out_dir, _populate_passed)
    return result
