"""Pure, deterministic pieces of the synthetic design-freeze contract."""

from __future__ import annotations

import hashlib
import html
import json
import math
from typing import Any

from ._common import ContractError, SOURCE_MODE_SYNTHETIC_ONLY, json_bytes
from .ccw import validate_ccw_protocol_dict
from .protocol import validate_protocol_dict


DECLARATION_FIELDS = (
    "target_trial_selection_rationale",
    "target_trial_itt",
    "target_trial_pp",
    "emulated_trial_itt",
    "emulated_trial_pp",
)
WINDOW_FIELDS = ("lookback_window_days", "washout_window_days", "eligibility_window_days")
_LABELS = {
    "target_trial_selection_rationale": "目标试验选择理据",
    "target_trial_itt": "目标试验 ITT 声明",
    "target_trial_pp": "目标试验 PP 声明",
    "emulated_trial_itt": "模拟试验 ITT 声明",
    "emulated_trial_pp": "模拟试验 PP 声明",
}


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def validate_design(protocol: dict, declarations: dict) -> tuple[dict, dict, str]:
    """Validate before any receipt is written; return normalized protocol and declarations."""
    if not isinstance(protocol, dict):
        raise ContractError("INVALID_DESIGN_PROTOCOL", "protocol must be an object")
    if not isinstance(declarations, dict):
        raise ContractError("MISSING_DESIGN_DECLARATION", "design_declarations must be an object",
                            extra={"fields": [f"design_declarations.{name}" for name in DECLARATION_FIELDS]})
    missing = [name for name in DECLARATION_FIELDS if not isinstance(declarations.get(name), str) or not declarations[name].strip()]
    if missing:
        raise ContractError(
            "MISSING_DESIGN_DECLARATION",
            "Required design_declarations field(s): " + ", ".join(missing),
            extra={"fields": [f"design_declarations.{name}" for name in missing]},
        )
    unknown = sorted(set(declarations) - set(DECLARATION_FIELDS) - set(WINDOW_FIELDS))
    if unknown:
        raise ContractError("UNKNOWN_DESIGN_FIELD", "Unknown design_declarations field(s): " + ", ".join(unknown))
    normalized_decl = {name: declarations[name].strip() for name in DECLARATION_FIELDS}
    for name in DECLARATION_FIELDS:
        if len(normalized_decl[name]) > 500:
            raise ContractError("INVALID_DESIGN_FIELD", f"design_declarations.{name} exceeds 500 characters")
    for name in WINDOW_FIELDS:
        if name not in declarations:
            continue
        value = declarations[name]
        if (not isinstance(value, list) or len(value) != 2
                or any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in value)
                or float(value[0]) > float(value[1]) or float(value[1]) > 0):
            raise ContractError("INVALID_DESIGN_WINDOW", f"design_declarations.{name} must be [start_day, end_day] with start <= end <= 0")
        normalized_decl[name] = [float(value[0]), float(value[1])]

    kind = "ccw" if protocol.get("protocol_version") == "tte-ccw-v1" else "static"
    normalized = validate_ccw_protocol_dict(protocol) if kind == "ccw" else validate_protocol_dict(protocol)
    source = normalized.get("source_mode", normalized.get("project_mode", SOURCE_MODE_SYNTHETIC_ONLY))
    if source != SOURCE_MODE_SYNTHETIC_ONLY:
        raise ContractError("DESIGN_FREEZE_SYNTHETIC_ONLY", "design freeze accepts only built-in synthetic_only protocols")
    return normalized, normalized_decl, kind


def frozen_digest(normalized: dict, declarations: dict) -> str:
    return sha256_json({"normalized_protocol": normalized, "design_declarations": declarations})


def field_diff(before: dict, after: dict) -> list[dict]:
    """Stable JSON-path difference, including an index for changed criterion fields."""
    result: list[dict] = []

    def visit(path: str, left: Any, right: Any) -> None:
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                p = f"{path}.{key}" if path else key
                visit(p, left.get(key), right.get(key))
        elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            for index, (old_item, new_item) in enumerate(zip(left, right)):
                visit(f"{path}[{index}]", old_item, new_item)
        elif left != right:
            result.append({"field": path, "before": left, "after": right})

    visit("", before, after)
    return result


def timeline_svg(normalized: dict, declarations: dict) -> str:
    """Research timeline containing only hex colors and no clock, locale or random input."""
    is_ccw = normalized.get("protocol_version") == "tte-ccw-v1"
    if is_ccw:
        gp = normalized["grace_period_spec"]
        grace = float(gp["grace_period_days"])
        end = float(gp["max_followup_days"])
        landmark = 0.0
        strategies = "宽限期内启动 vs 始终未启动（双侧克隆）"
    else:
        grace = 0.0
        end = float(normalized["followup"]["administrative_end_day"])
        landmark = float(normalized["time_zero"].get("landmark_day", 0))
        strategies = " vs ".join(str(x["label"]) for x in normalized["treatment_strategies"])
    start = min([0.0] + [v[0] for k in WINDOW_FIELDS if (v := declarations.get(k)) is not None])
    left, right = 90.0, 920.0
    span = end - start

    def x(day: float) -> str:
        return f"{left + (float(day) - start) * (right - left) / span:.2f}"

    def esc(value: Any) -> str:
        return html.escape(str(value), quote=True)

    def day(value: float) -> str:
        return f"{value:g}"

    rows: list[str] = []
    y = 52
    trial = normalized.get("target_rct")
    trial_text = f"目标注册试验 {trial['nct_id']}" if isinstance(trial, dict) and trial.get("nct_id") else "假想目标试验（未对标既有注册 RCT）"
    rows.append(f'<text x="32" y="{y}" fill="#17324d" font-size="20" font-weight="700">{esc(trial_text)}</text>')
    y += 34
    rows.append(f'<text x="32" y="{y}" fill="#35556b" font-size="15">t0 = 0 日 · 治疗分配：{esc(strategies)}</text>')
    y += 28
    if is_ccw:
        eligibility_text = "入组标准：方案未声明独立纳排条款"
    else:
        criteria = normalized["eligibility"]["inclusion_criteria"] + normalized["eligibility"]["exclusion_criteria"]
        eligibility_text = "入组标准：" + ("、".join(str(c.get("label") or c["variable"]) for c in criteria) if criteria else "未声明独立条款")
    rows.append(f'<text x="32" y="{y}" fill="#35556b" font-size="15">{esc(eligibility_text[:85])}</text>')
    y += 36
    rows.append(f'<text x="32" y="{y}" fill="#35556b" font-size="13">研究者声明（未核原始测量时间戳）；软件不验证隐藏时间穿越</text>')
    y += 27
    bar_y = y
    rows.append(f'<line x1="{x(start)}" y1="{bar_y}" x2="{x(end)}" y2="{bar_y}" stroke="#526b7e" stroke-width="2"/>')
    for label, value in (("起点", start), ("t0", 0.0), ("随访终点", end)):
        rows.append(f'<line x1="{x(value)}" y1="{bar_y-8}" x2="{x(value)}" y2="{bar_y+8}" stroke="#17324d" stroke-width="2"/>')
        rows.append(f'<text x="{x(value)}" y="{bar_y+27}" text-anchor="middle" fill="#17324d" font-size="13">{esc(label)} {day(value)}</text>')
    bar_y += 48
    for key, label, color in (("lookback_window_days", "回看窗", "#2b6b8a"), ("washout_window_days", "洗脱窗", "#8b5a2b"), ("eligibility_window_days", "资格评估窗", "#486a49")):
        window = declarations.get(key)
        if window is None:
            rows.append(f'<text x="32" y="{bar_y+5}" fill="#526b7e" font-size="13">{label}：未声明</text>')
        else:
            x1, x2 = x(window[0]), x(window[1])
            rows.append(f'<text x="32" y="{bar_y+5}" fill="{color}" font-size="13">{label} [{day(window[0])}, {day(window[1])}]</text>')
            rows.append(f'<line x1="{x1}" y1="{bar_y+20}" x2="{x2}" y2="{bar_y+20}" stroke="{color}" stroke-width="8" stroke-linecap="round"/>')
        bar_y += 51
    if landmark > 0:
        rows.append(f'<text x="32" y="{bar_y+5}" fill="#6b3f8a" font-size="13">地标日 {day(landmark)} · 从地标风险集起随访</text>')
        rows.append(f'<line x1="{x(landmark)}" y1="{bar_y+20}" x2="{x(landmark)}" y2="{bar_y+36}" stroke="#6b3f8a" stroke-width="3"/>')
        bar_y += 47
    if grace > 0:
        rows.append(f'<text x="32" y="{bar_y+5}" fill="#8a4b20" font-size="13">宽限期 [0, {day(grace)}]</text>')
        rows.append(f'<line x1="{x(0)}" y1="{bar_y+20}" x2="{x(grace)}" y2="{bar_y+20}" stroke="#8a4b20" stroke-width="8" stroke-linecap="round"/>')
        bar_y += 51
    rows.append(f'<text x="32" y="{bar_y+5}" fill="#17324d" font-size="13">随访起点：{esc("t0" if landmark == 0 else "地标日")}</text>')
    bar_y += 36
    for name in DECLARATION_FIELDS:
        label = _LABELS[name]
        value = declarations[name]
        chunks = [value[i:i+56] for i in range(0, len(value), 56)]
        rows.append(f'<text x="32" y="{bar_y}" fill="#17324d" font-size="13">{esc(label)}：{esc(chunks[0])}</text>')
        bar_y += 22
        for chunk in chunks[1:]:
            rows.append(f'<text x="48" y="{bar_y}" fill="#35556b" font-size="13">{esc(chunk)}</text>')
            bar_y += 22
        bar_y += 7
    height = bar_y + 25
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}" role="img" aria-label="研究级时间零点图">\n'
            + f'<rect width="960" height="{height}" fill="#ffffff"/>\n'
            + "\n".join(rows) + "\n</svg>\n")


def design_note_markdown(receipt: dict) -> str:
    diff = receipt.get("field_diff") or []
    declarations = receipt["design_declarations"]
    lines = [
        "## 方案冻结与版本引用",
        f"- `frozen_protocol_sha256`: `{receipt['frozen_protocol_sha256']}`",
        f"- `normalized_protocol_sha256`: `{receipt['normalized_protocol_sha256']}`",
        f"- 版本：`{receipt['version']}`；`post_hoc_amendment`: `{str(bool(receipt['post_hoc_amendment'])).lower()}`",
        "- 测量时间：研究者声明（未核原始测量时间戳）。",
        "",
        "### 目标与模拟试验声明",
    ]
    lines += [f"- **{_LABELS[name]}**：{declarations[name]}" for name in DECLARATION_FIELDS]
    if diff:
        lines += ["", "### 与上一版本的字段差异", "| 字段 | 旧值 | 新值 |", "| --- | --- | --- |"]
        for item in diff:
            values = [json.dumps(item[k], ensure_ascii=False, sort_keys=True) for k in ("before", "after")]
            lines.append("| " + item["field"].replace("|", "\\|") + " | " + " | ".join(v.replace("|", "\\|") for v in values) + " |")
    return "\n".join(lines) + "\n"


def design_note_html(receipt: dict) -> str:
    diff = receipt.get("field_diff") or []
    declarations = receipt["design_declarations"]
    parts = [
        '<section id="design-freeze"><h2>方案冻结与版本引用</h2>',
        f'<p>冻结摘要 <code>{html.escape(receipt["frozen_protocol_sha256"])}</code>；标准化方案 <code>{html.escape(receipt["normalized_protocol_sha256"])}</code>；版本 {int(receipt["version"])}。</p>',
        f'<p><strong>post_hoc_amendment: {str(bool(receipt["post_hoc_amendment"])).lower()}</strong>。测量时间：研究者声明（未核原始测量时间戳）。</p>',
        '<h3>目标与模拟试验声明</h3><dl>',
    ]
    parts += [f'<dt>{html.escape(_LABELS[name])}</dt><dd>{html.escape(declarations[name])}</dd>' for name in DECLARATION_FIELDS]
    parts.append('</dl>')
    if diff:
        parts.append('<table><thead><tr><th>字段</th><th>旧值</th><th>新值</th></tr></thead><tbody>')
        for item in diff:
            cells = [html.escape(json.dumps(item[k], ensure_ascii=False, sort_keys=True)) for k in ("before", "after")]
            parts.append(f'<tr><td>{html.escape(item["field"])}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>')
        parts.append('</tbody></table>')
    parts.append('</section>')
    return "\n".join(parts)
