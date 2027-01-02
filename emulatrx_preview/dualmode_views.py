"""Single-focus five-step visual TTE wizard and server-rendered dual-mode report views."""

from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path

from emulatrx_tte._common import (
    OBSERVATIONAL_CAUSAL_ASSUMPTIONS,
    SOURCE_MODE_SIMULATED_COHORT,
    SOURCE_MODE_USER_COHORT,
)
from emulatrx_tte.llm_assist import get_llm_status
from emulatrx_tte.sample_cohorts import CLINICAL_IDEA_PRESETS, SAMPLE_COHORT_SPECS
from emulatrx_tte.tipping_point import (
    extract_tipping_contour_from_estimates,
    is_tipping_contour_enabled,
    render_tipping_point_contour_html_card,
)


def esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def safe_record_href(url: object) -> str:
    """Allow only http(s) record links. Anything else, including javascript: URIs, becomes '#'."""
    text = str(url or "").strip()
    if text.startswith(("https://", "http://")):
        return text
    return "#"


def _fmt_num(val: object, digits: int = 4) -> str:
    if val is None or val == "":
        return "—"
    try:
        f = float(val)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return str(val)
    if not math.isfinite(f):
        return "—"
    return f"{f:.{digits}f}"


def _step_cif_svg(curve_paths: list[Path], column: str, title: str, arm_labels: dict[str, str]) -> str:
    series = []
    for cpath in curve_paths:
        with cpath.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue
        pts = [(float(r["time_day"]), float(r[column])) for r in rows]
        series.append((rows[0]["treatment_arm"], pts))
    if not series:
        return ""
    max_day = max(pt[0] for _, pts in series for pt in pts) or 1.0
    max_y = max((pt[1] for _, pts in series for pt in pts), default=0.25)
    y_top = min(1.0, max(0.20, math.ceil(max_y * 10.0 + 0.5) / 10.0))
    colors = ("#475569", "#0f766e", "#7c3aed", "#b45309")
    paths_html = []
    legends = []
    for idx, (arm_id, pts) in enumerate(series):
        d_cmd = f"M48.0,235.0 " + " ".join(
            f"H{48 + 600 * (x / max_day):.1f} V{235 - 205 * min(y / y_top, 1.0):.1f}"
            for x, y in pts
        )
        col = colors[idx % len(colors)]
        paths_html.append(f"<path class='cif-step' d='{d_cmd}' fill='none' stroke='{col}' stroke-width='2.6'/>")
        legends.append(f"<span style='color:{col};font-weight:700'>●</span> {esc(arm_labels.get(arm_id, arm_id))}")
    return (
        f"<figure class='chart-card'><figcaption>{esc(title)}</figcaption>"
        f"<svg viewBox='0 0 680 272' role='img' aria-label='{esc(title)}'>"
        "<line x1='48' y1='30' x2='652' y2='30' stroke='#e2e8f0' stroke-dasharray='4 4'/>"
        "<line x1='48' y1='132.5' x2='652' y2='132.5' stroke='#e2e8f0' stroke-dasharray='4 4'/>"
        "<path d='M48 24 V235 H656' fill='none' stroke='#64748b' stroke-width='1.3'/>"
        f"<text x='6' y='35' font-size='11' fill='#475569'>{y_top:.2f}</text>"
        f"<text x='6' y='136' font-size='11' fill='#475569'>{y_top * 0.5:.2f}</text>"
        "<text x='18' y='239' font-size='11' fill='#475569'>0.0</text>"
        "<text x='48' y='258' font-size='11' fill='#475569'>0 天</text>"
        f"<text x='605' y='258' font-size='11' fill='#475569'>{max_day:.0f} 天</text>"
        f"{''.join(paths_html)}</svg>"
        f"<div class='legend'>{' &nbsp;·&nbsp; '.join(legends)}</div></figure>"
    )


def _finite_smd(val: object) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        text = val.strip().lower()
        if text in {"", "inf", "-inf", "+inf", "nan"}:
            return None
    try:
        number = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _love_plot_svg(balance_rows: list[dict], cov_labels: dict[str, str], max_gate_smd: float) -> str:
    if not balance_rows:
        return ""
    h = max(180, 56 + 28 * len(balance_rows))
    finite_smds = [
        value
        for row in balance_rows
        for key in ("abs_smd_unweighted", "abs_smd_weighted")
        if (value := _finite_smd(row.get(key))) is not None
    ]
    max_smd = max(max_gate_smd * 2.0, 0.25, *finite_smds)
    x0, xw = 220.0, 420.0
    gate_x = x0 + xw * min(max_gate_smd / max_smd, 1.0)
    elems = [
        f"<line x1='{x0}' y1='22' x2='{x0}' y2='{h - 28}' stroke='#64748b'/>",
        f"<line x1='{gate_x:.1f}' y1='22' x2='{gate_x:.1f}' y2='{h - 28}' stroke='#dc2626' stroke-dasharray='5 4' stroke-width='1.5'/>",
        f"<text x='{gate_x + 4:.1f}' y='34' font-size='11' fill='#dc2626'>门禁阈值 {max_gate_smd:g}</text>",
    ]
    for idx, r in enumerate(balance_rows):
        cy = 48 + idx * 26
        lbl = cov_labels.get(r["covariate"], r["covariate"])[:26]
        su = _finite_smd(r.get("abs_smd_unweighted"))
        sw = _finite_smd(r.get("abs_smd_weighted"))
        if su is None or sw is None:
            lbl = f"{lbl} N/A"
        elems.append(f"<line x1='{x0}' y1='{cy}' x2='{x0 + xw}' y2='{cy}' stroke='#f1f5f9'/>")
        elems.append(f"<text x='{x0 - 8}' y='{cy + 4}' text-anchor='end' font-size='11.5' fill='#1e293b'>{esc(lbl)}</text>")
        if su is not None and sw is not None:
            xu = x0 + xw * min(su / max_smd, 1.0)
            x_wt = x0 + xw * min(sw / max_smd, 1.0)
            elems.append(f"<line x1='{xu:.1f}' y1='{cy}' x2='{x_wt:.1f}' y2='{cy}' stroke='#94a3b8' stroke-width='1.4'/>")
        if su is not None:
            xu = x0 + xw * min(su / max_smd, 1.0)
            elems.append(f"<circle cx='{xu:.1f}' cy='{cy}' r='4.5' fill='#f59e0b'/>")
        if sw is not None:
            x_wt = x0 + xw * min(sw / max_smd, 1.0)
            elems.append(f"<circle cx='{x_wt:.1f}' cy='{cy}' r='4.5' fill='#0f766e'/>")
    return (
        "<figure class='chart-card'><figcaption>协变量均衡 Love Plot（加权前 vs 加权后 |SMD|）</figcaption>"
        f"<svg viewBox='0 0 675 {h}' role='img' aria-label='Love Plot'>"
        + "".join(elems)
        + f"<text x='{x0}' y='{h - 8}' font-size='11' fill='#475569'>0.00</text>"
        + f"<text x='{x0 + xw - 30}' y='{h - 8}' font-size='11' fill='#475569'>{max_smd:.2f}</text>"
        "</svg><div class='legend'><span style='color:#f59e0b;font-weight:700'>●</span> 加权前 |SMD| &nbsp;·&nbsp; "
        "<span style='color:#0f766e;font-weight:700'>●</span> 加权后 |SMD| &nbsp;·&nbsp; "
        "<span style='color:#dc2626'>┆</span> 门禁上限</div></figure>"
    )


def _propensity_overlap_svg(ps_overlap: dict, arm_labels: dict[str, str]) -> str:
    counts_by_arm = ps_overlap.get("counts_by_arm", {})
    arms = list(counts_by_arm.keys())
    if len(arms) < 2:
        return ""
    c0 = counts_by_arm[arms[0]]
    c1 = counts_by_arm[arms[1]]
    max_c = max([*c0, *c1, 1])
    bars = []
    for b in range(10):
        x_base = 52 + b * 58
        h0 = 170 * (c0[b] / max_c)
        h1 = 170 * (c1[b] / max_c)
        bars.append(f"<rect x='{x_base}' y='{215 - h0:.1f}' width='22' height='{h0:.1f}' fill='#64748b' opacity='0.82'/>")
        bars.append(f"<rect x='{x_base + 24}' y='{215 - h1:.1f}' width='22' height='{h1:.1f}' fill='#0f766e' opacity='0.88'/>")
        bars.append(f"<text x='{x_base + 23}' y='234' text-anchor='middle' font-size='10.5' fill='#475569'>{b/10:.1f}-{ (b+1)/10:.1f}</text>")
    return (
        "<figure class='chart-card'><figcaption>两臂倾向得分重叠分布（P(试验策略 | 基线协变量)）</figcaption>"
        "<svg viewBox='0 0 660 252' role='img' aria-label='倾向得分重叠图'>"
        "<path d='M44 25 V215 H642' fill='none' stroke='#64748b'/>"
        + "".join(bars)
        + "</svg>"
        f"<div class='legend'><span style='color:#64748b;font-weight:700'>■</span> 对照臂：{esc(arm_labels.get(arms[0], arms[0]))} &nbsp;·&nbsp; "
        f"<span style='color:#0f766e;font-weight:700'>■</span> 试验臂：{esc(arm_labels.get(arms[1], arms[1]))}</div></figure>"
    )


def _attrition_waterfall_html(attrition_rows: list[dict], arm_labels: dict[str, str]) -> str:
    if not attrition_rows:
        return "<p>无筛选记录。</p>"
    top_n = max(int(attrition_rows[0].get("remaining_n", 1) or 1), 1)
    tr_list = []
    for r in attrition_rows:
        rem = int(r.get("remaining_n", 0) or 0)
        exc = int(r.get("excluded_n", 0) or 0)
        pct = min(100.0, max(2.0, 100.0 * rem / top_n)) if rem > 0 else 0.0
        try:
            ac = json.loads(r.get("arm_counts_json", "{}"))
            arm_str = " / ".join(f"{arm_labels.get(k, k)}: {v}" for k, v in ac.items())
        except Exception:
            arm_str = "—"
        tr_list.append(
            "<tr>"
            f"<td><strong>{esc(r.get('description') or r.get('step_id', ''))}</strong></td>"
            f"<td><div style='background:#e2e8f0;width:150px;height:12px;border-radius:3px'>"
            f"<div style='background:#0f766e;width:{pct:.1f}%;height:12px;border-radius:3px'></div></div></td>"
            f"<td><strong>{rem}</strong></td>"
            f"<td>{f'-{exc}' if exc > 0 else '0'}</td>"
            f"<td>{esc(arm_str)}</td>"
            "</tr>"
        )
    return (
        "<div class='scroll'><table><thead><tr>"
        "<th>纳排与完整性过滤步骤</th><th>留存比例</th><th>剩余例数</th><th>本步剔除</th><th>两臂留存分布</th>"
        "</tr></thead><tbody>" + "".join(tr_list) + "</tbody></table></div>"
    )


def render_dualmode_run_view(result: dict, root: Path, *, standalone_report: bool = False) -> str:
    """Server-side HTML view for both `/runs/{id}` and `/runs/{id}/report` on dual-mode runs."""
    state = result.get("state", "unknown")
    run_id = result["run_id"]
    pmode = result.get("project_mode", SOURCE_MODE_SIMULATED_COHORT)
    is_user = pmode == SOURCE_MODE_USER_COHORT

    if state in ("queued", "running"):
        badge = "🟢 自有队列真项目 TTE" if is_user else "🟣 无数据模拟预演项目 TTE"
        return (
            f"<section class='mode-banner {'user-mode' if is_user else 'sim-mode'}'>"
            f"<h2>{badge} · 正在分析计算中</h2>"
            f"<p>当前阶段：<code>{esc(result.get('stage', 'running'))}</code>；页面每 2 秒自动刷新（运行编号 <code>{esc(run_id)}</code>）。</p>"
            "</section>"
        )
    if state in ("failed", "interrupted"):
        return (
            f"<div class='error'><strong>分析未完成：</strong>{esc(result.get('error', state))}</div>"
            "<p><a class='primary-link' href='/'>返回双轨研究工作台</a></p>"
        )

    proto = result["normalized_protocol"]
    diag = result["diagnostics"]
    gate = result["gate_status"]
    trct = result.get("target_rct") or proto.get("target_rct") or {}
    arm_labels = {s["id"]: s["label"] for s in proto["treatment_strategies"]}
    ingest_man = result.get("ingest_manifest") or {}
    cov_labels = ingest_man.get("covariate_display_labels") or {
        "x_age_std": "模拟标准化基线年龄",
        "x_biomarker_std": "模拟标准化生物标志物",
        "x_comorbidity_bin": "模拟二元基础合并症",
        "x_high_risk_bin": "模拟二元高危临床分期",
    }

    if is_user:
        banner_cls = "user-mode"
        report_title = "🟢 真实队列目标试验模拟（真项目）分析报告"
        subtitle = (
            f"数据来源：用户上传脱敏自有队列（文件：{esc(ingest_man.get('input_filename', 'cohort.csv'))}，"
            f"原始 SHA-256：<code>{esc((ingest_man.get('input_sha256') or '')[:16])}…</code>） · 观察性因果推断模式（source_mode=user_cohort）"
        )
    else:
        banner_cls = "sim-mode"
        report_title = "🟣 目标试验模拟（无数据模拟预演项目）可行性报告"
        subtitle = "数据来源：基于对标 RCT 参数虚拟生成的立项预演队列（source_mode=simulated_cohort） · 仅供方案可行性与偏倚控制预演，绝非真实临床疗效证据"

    sess_id = result.get("session_id")
    wipe_btn = (
        f" <button type='button' class='danger-btn print-hide' onclick=\"purgeSession('{esc(sess_id)}')\">🗑️ 一键清除本次会话上传数据</button>"
        if (is_user and sess_id)
        else ""
    )
    purge_script = (
        "<script>async function purgeSession(sid){if(!confirm('确认物理删除本次会话上传的原始队列及全部派生分析文件吗？'))return;"
        "const r=await fetch('/api/sessions/'+sid,{method:'DELETE'});const d=await r.json();"
        "alert('会话数据已彻底物理清除（共清理 '+d.purged_files+' 个文件）。');window.location.href='/';}</script>"
        if (is_user and sess_id)
        else ""
    )

    parts = [
        purge_script,
        f"<section class='mode-banner {banner_cls}'>"
        f"<p class='eyebrow'>{'OWNED COHORT REAL TTE PROJECT' if is_user else 'NO-DATA SIMULATED TTE FEASIBILITY REHEARSAL'}</p>"
        f"<h2>{report_title}</h2>"
        f"<p><strong>研究标题：</strong>{esc(proto['study_title'])}</p>"
        f"<p>{subtitle}</p>",
    ]
    if trct.get("nct_id"):
        any_warn = trct.get("arm_alignment_warning") or trct.get("protocol_alignment_warning")
        rct_role_label = "参考框架 RCT（局部方案参考）" if any_warn else "对标目标 RCT"
        parts.append(
            f"<p><strong>{rct_role_label}：</strong><a href='{esc(safe_record_href(trct.get('record_url') or ('https://clinicaltrials.gov/study/' + trct['nct_id'])))}' target='_blank' rel='noopener'>"
            f"{esc(trct['nct_id'])}</a> — {esc(trct.get('brief_title', ''))} "
            f"（来源标识：<code>{esc(trct.get('source', 'clinicaltrials_gov_api_v2'))}</code>"
            + (f"，分组对齐状态：<code>{esc(trct['arm_alignment_status'])}</code>" if trct.get("arm_alignment_status") else "")
            + (f"，四维对标状态：<code>{esc(trct['overall_alignment_status'])}</code>" if trct.get("overall_alignment_status") else "")
            + "）</p>"
        )
        if trct.get("arm_alignment_warning"):
            parts.append(
                "<div class='notice arm-mismatch-callout' style='background:#fffbeb;border-left:5px solid #d97706;color:#92400e'>"
                f"<strong>⚠️ 对照不一致参考声明：</strong>{esc(trct['arm_alignment_warning'])}"
                "</div>"
            )
        elif trct.get("protocol_alignment_warning"):
            parts.append(
                "<div class='notice protocol-mismatch-callout arm-mismatch-callout' style='background:#fffbeb;border-left:5px solid #d97706;color:#92400e'>"
                f"<strong>⚠️ 四维 PICO-T 方案偏离参考声明：</strong>{esc(trct['protocol_alignment_warning'])}"
                "</div>"
            )
    parts.append(
        "<div class='actions print-hide'>"
        f"<a class='primary-link' href='/runs/{esc(run_id)}/report?download=1'>下载独立 HTML 报告</a>"
        + (f" <a class='secondary-link' href='/runs/{esc(run_id)}/report'>打开打印友好版报告</a>" if not standalone_report else f" <a class='secondary-link' href='/runs/{esc(run_id)}'>返回交互结果页</a>")
        + (f" <a class='secondary-link' href='/runs/{esc(run_id)}/artifacts/bundle/audit_report.md'>下载审计 Markdown</a>" if gate == "passed" else "")
        + " <a class='secondary-link' href='/'>返回双轨工作台新建项目</a>"
        + wipe_btn
        + "</div></section>"
    )
    estimates = result.get("estimates") if isinstance(result.get("estimates"), dict) else None
    if gate == "passed" and estimates and isinstance(estimates.get("clinical_comparison_ladder"), dict):
        from emulatrx_tte.clinical_ladder import render_clinical_ladder_html

        parts.append(
            render_clinical_ladder_html(
                {
                    "clinical_comparison_ladder": estimates["clinical_comparison_ladder"],
                    "what_tte_controlled_beyond_psm": estimates["what_tte_controlled_beyond_psm"],
                }
            )
        )

    parts.append(
        "<div class='metric-grid'>"
        f"<div><strong>{result.get('cohort_rows', 0)} 例</strong><span>{'上传原始总行数' if is_user else '虚拟生成样本量'}</span></div>"
        f"<div><strong>{result.get('eligible_rows', 0)} 例</strong><span>纳排与完整性筛选后风险集</span></div>"
        f"<div><strong>{'通过' if gate == 'passed' else '阻断'}</strong><span>倾向加权诊断门禁</span></div>"
        f"<div><strong>{_fmt_num(diag.get('max_abs_smd_weighted'), 4)}</strong><span>加权后最大 |SMD|</span></div>"
        f"<div><strong>{_fmt_num(diag.get('ess_diagnostics', {}).get('min_ess_ratio_observed'), 3)}</strong><span>最小有效样本量比 ESS</span></div>"
        "</div>"
    )

    if is_user:
        zero_note = (ingest_man.get("zero_competing_events_notice") or "")
        if zero_note:
            parts.append(f"<div class='notice'><strong>无竞争事件退化提示：</strong>{esc(zero_note)}</div>")
        dropped = ingest_man.get("dropped_constant_or_collinear_covariates") or []
        if dropped:
            d_txt = "、".join(f"{d['column']} ({d['reason']})" for d in dropped)
            parts.append(f"<div class='notice'><strong>常数/共线协变量自动保护：</strong>已自动剔除零方差或完全共线列：{esc(d_txt)}，防止倾向模型矩阵奇异。</div>")
        parts.append(
            "<h2>一、观察性因果推断四大识别前提与局限声明</h2>"
            "<div class='assumption-box'><ul>"
            + "".join(f"<li>{esc(a)}</li>" for a in OBSERVATIONAL_CAUSAL_ASSUMPTIONS)
            + "</ul><p><strong>未测混杂局限声明：</strong>本研究系基于既有观察性队列对标随机对照试验（Target Trial Emulation），"
            "尽管通过显式时间零点对齐、基线重叠加权/IPTW 门禁及竞争风险模型控制已测基线混杂与生存选择偏倚，"
            "仍无法排除未记录临床混杂因素、信息性删失或入组前选择偏倚，请结合下方指定时点 RR_CIF E-value 审慎解读。</p></div>"
        )
    else:
        parts.append(
            "<h2>一、无数据模拟预演声明与方案定位</h2>"
            "<div class='assumption-box sim-box'>"
            "<p><strong>模拟立项可行性预演声明：</strong>本报告全部个体时间与结局均根据目标 RCT 的干预对比结构与您设定的基线混杂强度/风险率参数虚拟生成，"
            "<strong>不包含任何真实患者数据，绝不可引用为临床治疗有效或安全的实证证据</strong>；用于正式提取医院专病库数据前检验七要素方案闭环、有效样本量损耗与偏倚消除能力。</p></div>"
        )

    parts.append("<h2>二、队列纳排瀑布（Attrition Waterfall）</h2>")
    parts.append(_attrition_waterfall_html(result.get("attrition", []), arm_labels))

    parts.append("<h2>三、倾向得分重叠与协变量均衡门禁诊断</h2>")
    max_gate_smd = float(proto["estimand"]["diagnostic_gates"]["max_abs_smd"])
    parts.append(_love_plot_svg(result.get("balance", []), cov_labels, max_gate_smd))
    if gate == "passed":
        parts.append(_propensity_overlap_svg(result.get("propensity_overlap", {}), arm_labels))

    if gate != "passed":
        failures_json = esc(json.dumps(diag.get("gate_failures", []), ensure_ascii=False, indent=2))
        parts.append(
            "<div class='error'><strong>统计诊断门禁未通过（Fail-Closed 阻断，退出码 3）：</strong>"
            "<p>为防止在严重正值性违背、有效样本量过低或残余协变量失衡时输出误导性效应估计，系统已按预设门禁自动阻断下游生存分析。</p>"
            f"<pre>{failures_json}</pre></div>"
        )
    else:
        curves_dir = Path(root) / run_id / "bundle" / "curves"
        curve_files = sorted(curves_dir.glob("*.csv")) if curves_dir.is_dir() else []
        parts.append("<h2>四、加权 Aalen–Johansen 累计发生率阶梯曲线（Step-After CIF）</h2>")
        parts.append(_step_cif_svg(curve_files, "cif_primary", "主要结局事件累计发生率 CIF_1(t)", arm_labels))
        parts.append(_step_cif_svg(curve_files, "cif_competing", "竞争风险事件累计发生率 CIF_2(t)", arm_labels))

        est = result["estimates"]
        parts.append("<h2>五、竞争风险核心五量并列效应表与 E-value 敏感性参考</h2>")
        rows_html = []
        for row in est.get("co_presented_comparison_table", []):
            rows_html.append(
                "<tr>"
                f"<td><strong>{row['horizon_day']:g} 天</strong></td>"
                f"<td>{_fmt_num(row['cif_primary_ref'])}</td>"
                f"<td>{_fmt_num(row['cif_primary_active'])}</td>"
                f"<td>{_fmt_num(row['rd_primary'])} [{_fmt_num(row['rd_primary_ci_lower'])}, {_fmt_num(row['rd_primary_ci_upper'])}]</td>"
                f"<td>{_fmt_num(row['rr_cif_primary'])} [{_fmt_num(row['rr_cif_primary_ci_lower'])}, {_fmt_num(row['rr_cif_primary_ci_upper'])}]</td>"
                f"<td>{_fmt_num(row['cif_competing_ref'])} / {_fmt_num(row['cif_competing_active'])}</td>"
                f"<td>{_fmt_num(row['shr_primary'])} [{_fmt_num(row['shr_primary_ci_lower'])}, {_fmt_num(row['shr_primary_ci_upper'])}]</td>"
                f"<td>{_fmt_num(row['cshr_primary'])} [{_fmt_num(row['cshr_primary_ci_lower'])}, {_fmt_num(row['cshr_primary_ci_upper'])}]</td>"
                f"<td>{_fmt_num(row['cshr_competing'])}</td>"
                f"<td>{_fmt_num(row['evalue_rr_cif_point'], 2)}（CI界：{_fmt_num(row['evalue_rr_cif_ci_limit'], 2)}）</td>"
                "</tr>"
            )
        parts.append(
            "<div class='scroll'><table><thead><tr>"
            "<th>评估时点</th><th>对照 CIF_1</th><th>试验 CIF_1</th><th>主要风险差 RD_1 (95%CI)</th>"
            "<th>累计发生率比 RR_CIF (95%CI)</th><th>竞争 CIF_2 (对照/试验)</th>"
            "<th>Fine–Gray sHR (95%CI)</th><th>主要原因 csHR_1 (95%CI)</th><th>竞争原因 csHR_2</th><th>RR_CIF E-value</th>"
            "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div>"
        )
        if is_tipping_contour_enabled():
            tip_contour = extract_tipping_contour_from_estimates(est, strict=False)
            if tip_contour is not None:
                parts.append(
                    render_tipping_point_contour_html_card(
                        tip_contour,
                        heading_zh="未测混杂二维临界翻转等高线矩阵（纯解析 Ding & VanderWeele · S1-Slice 1）",
                    )
                )

        if not is_user and est.get("simulation_recovery_table"):
            parts.append("<h2>六、预设模拟真值 vs 加权 TTE 估计恢复对比表（方案可行性核验）</h2>")
            rec_rows = []
            for rr in est["simulation_recovery_table"]:
                cov_badge = "✓ 95%CI 覆盖真值" if rr.get("covered_in_95ci") is True else ("未覆盖" if rr.get("covered_in_95ci") is False else "参考对比")
                rec_rows.append(
                    "<tr>"
                    f"<td>{esc(rr['metric'])}</td>"
                    f"<td><strong>{_fmt_num(rr['dgp_reference_truth'])}</strong></td>"
                    f"<td>{_fmt_num(rr['weighted_estimate'])} [{_fmt_num(rr['ci_lower'])}, {_fmt_num(rr['ci_upper'])}]</td>"
                    f"<td>{esc(cov_badge)}</td>"
                    "</tr>"
                )
            parts.append(
                "<div class='scroll'><table><thead><tr>"
                "<th>评估指标</th><th>预设模拟 DGP 真值</th><th>加权 TTE 估计值 (95%CI)</th><th>偏倚消除与区间覆盖</th>"
                "</tr></thead><tbody>" + "".join(rec_rows) + "</tbody></table></div>"
            )

    tech_payload = {
        "normalized_protocol": proto,
        "ingest_manifest": ingest_man if is_user else None,
        "preview_manifest": result.get("preview_manifest"),
    }
    parts.append(
        "<details class='tech-drawer print-hide'><summary>查看底层技术详情（规范化七要素协议 JSON / 字段映射与 SHA-256 审计清单）</summary>"
        f"<pre>{esc(json.dumps(tech_payload, ensure_ascii=False, indent=2))}</pre></details>"
    )
    return "".join(parts)


def workbench_home_view(
    *,
    wizard_ccw_enabled: bool = True,
    wizard_longitudinal_enabled: bool = True,
    benchmarking_enabled: bool = True,
    attrition_audit_enabled: bool = True,
    synthetic_instance_only: bool = False,
    startup_purge_disabled: bool = True,
) -> str:
    """Render the single-focus 5-step visual Target Trial Emulation wizard."""
    llm_info = get_llm_status()
    samples_list = list(SAMPLE_COHORT_SPECS.values())
    ideas_list = list(CLINICAL_IDEA_PRESETS)
    from emulatrx_tte.misclassification_qba import is_outcome_misclassification_qba_enabled

    boot_json = json.dumps(
        {
            "llm_status": llm_info,
            "samples": samples_list,
            "ideas": ideas_list,
            "wizard_ccw_enabled": bool(wizard_ccw_enabled),
            "wizard_longitudinal_enabled": bool(wizard_longitudinal_enabled),
            "wizard_misclassification_enabled": bool(wizard_longitudinal_enabled and is_outcome_misclassification_qba_enabled()),
            "benchmarking_enabled": bool(benchmarking_enabled),
            "attrition_audit_enabled": bool(attrition_audit_enabled),
            "synthetic_instance_only": bool(synthetic_instance_only),
            "startup_purge_disabled": bool(startup_purge_disabled),
        },
        ensure_ascii=False,
    )

    ccw_flag_attr = "1" if wizard_ccw_enabled else "0"
    ccw_script = (Path(__file__).with_name("wizard_ccw_ui.js")).read_text(encoding="utf-8")
    longitudinal_script = ((Path(__file__).with_name("wizard_longitudinal_ui.js")).read_text(encoding="utf-8")
                           + "\n" + (Path(__file__).with_name("wizard_misclassification_ui.js")).read_text(encoding="utf-8")) if wizard_longitudinal_enabled else ""
    longitudinal_switch_html = '''
    <button type="button" id="btn-sim-design-sequential" class="ccw-submode-btn" onclick="switchLongitudinalMode('sequential')">L2 逐期序贯目标试验</button>
    <button type="button" id="btn-sim-design-gformula" class="ccw-submode-btn" onclick="switchLongitudinalMode('gformula')">L3 参数化 g-formula</button>
    <button type="button" id="btn-sim-design-ltmle" class="ccw-submode-btn" onclick="switchLongitudinalMode('ltmle')">L4 LTMLE ↔ g-formula</button>''' if wizard_longitudinal_enabled else ""
    longitudinal_step3_html = '''<div id="step3-longitudinal" class="hidden" data-synthetic-only="true">
      <div class="ccw-synth-guard">SYN-* 纯合成方法学推演；不可上传真实患者纵表，不构成临床处方依据。</div>
      <div id="l2-config"><h3>L2 · 多起点滚动入组</h3><label>合成场景 <select id="l2-scenario"><option value="standard">标准滚动入组</option><option value="visit_asymmetry">高复查频率不对称</option><option value="zero_support">零支撑阻断</option></select></label><label>入组期数 <input id="l2-enrollment" type="number" min="2" max="12" value="12"></label><label>随访期数 <input id="l2-followup" type="number" min="2" max="24" value="4"></label><label>估计目标 <select id="l2-estimand"><option value="ITT">ITT</option><option value="per_protocol">per_protocol</option></select></label><label>权重 <select id="l2-weighting"><option value="overlap">overlap</option><option value="siptw">siptw</option></select></label><label>结局监测依赖 <select id="l2-surveillance"><option value="hard_clinical_event">硬临床终点</option><option value="visit_detected_asymptomatic">无症状访视检出依赖型结局</option></select></label><label>最大访视率比（检出依赖型必填） <input id="l2-visit-ratio" type="number" min="1" max="3" step="any" value=""></label><label>随机种子 <input id="l2-seed" type="number" value="42"></label><label>合成例数 <input id="l2-cases" type="number" min="100" max="20000" value="2000"></label></div>
      <div id="l3-config" class="hidden"><h3>L3 · 参数化 g-formula</h3><label>随访期数 <input id="l3-followup" type="number" min="2" max="24" value="3"></label><label>生物标志物 <select id="l3-kind"><option value="continuous">连续</option><option value="binary">二元</option></select></label><label>滞后阶数 <select id="l3-lag"><option value="1">1</option><option value="2">2</option></select></label><label>动态阈值方向 <select id="l3-operator"><option value=">=">≥</option><option value="<=">≤</option></select></label><label>动态阈值 <input id="l3-threshold" type="number" step="any" value=""></label><label><input id="l3-sustain" type="checkbox">启动后持续治疗</label><label>MC 样本量 <input id="l3-mc" type="number" value="2000"></label><label>Bootstrap 次数 <input id="l3-bootstrap" type="number" value="40"></label><label>自然病程 CIF 最大绝对校准残差（研究者必填） <input id="l3-calibration" type="number" min="0" max="0.15" step="any" value=""></label><label>随机种子 <input id="l3-seed" type="number" value="42"></label><label>合成例数 <input id="l3-cases" type="number" min="100" max="20000" value="2000"></label></div>
    </div>''' if wizard_longitudinal_enabled else ""
    l4_config_html = '''<div id="l4-config" class="hidden" data-synthetic-only="true"><h3>L4 · 纵向双稳健 LTMLE 与 g-formula 并排对照</h3>
      <p>两估计器的分歧不能唯一归因于某项模型失配；须核对自然病程残差与累积权重。</p>
      <label>随访期数 <input id="l4-followup" type="number" min="2" max="24" value="3"></label>
      <label>生物标志物 <select id="l4-kind"><option value="continuous">连续</option><option value="binary">二元</option></select></label>
      <label>滞后阶数 <select id="l4-lag"><option value="1">1</option><option value="2">2</option></select></label>
      <label>动态阈值方向 <select id="l4-operator"><option value=">=">≥</option><option value="<=">≤</option></select></label>
      <label>动态阈值 <input id="l4-threshold" type="number" step="any" value=""></label>
      <label>自然病程 CIF 最大绝对校准残差（研究者必填） <input id="l4-calibration" type="number" min="0" max="0.15" step="any" value=""></label>
      <label>累积权重上限 max_cumulative_ipw（研究者必填） <input id="l4-max-ipw" type="number" min="0" step="any" value=""></label>
      <label>随机种子 <input id="l4-seed" type="number" value="42"></label><label>合成例数 <input id="l4-cases" type="number" min="100" max="20000" value="2000"></label>
      </div>''' if wizard_longitudinal_enabled else ""
    longitudinal_step4_html = '''<div id="step4-longitudinal" class="hidden"><h3>纵向门禁预检与参数确认</h3><p>门禁阈值须由研究者显式预设；运行将验证全期诊断。</p><div class="actions"><button type="button" id="btn-run-longitudinal" onclick="runWizardLongitudinal()">运行纯合成纵向实验并查看门禁 →</button><button type="button" id="btn-cancel-longitudinal" class="secondary hidden" onclick="cancelActiveLongitudinalRun()">取消在途运行</button></div><p id="longitudinal-status" role="status"></p><p id="longitudinal-error" role="alert"></p></div>''' if wizard_longitudinal_enabled else ""
    longitudinal_step5_html = '''<div id="step5-longitudinal" class="hidden"><div id="longitudinal-result"></div></div>''' if wizard_longitudinal_enabled else ""
    w4_s3_drawer_html = '''<section id="w4-s3-drawer" class="hidden" data-synthetic-only="true"><h3>S3 · 主结局错分 QBA/PBA 体检</h3>
      <p>默认使用内置静态 SYN-* 聚合教学样表（t*=365；观察风险治疗/对照 0.15/0.10；有效样本量各 2000）。独立于纵向 L4 估计，不构成临床疗效证据。先验与兼容率门槛必须显式填写。</p>
      <label>可选：已通过的纯合成静态 synthetic_tte 运行号（绑定后原子刷新其总报告与范围 A 清单；五步模拟预演 run_id 不适用）<input id="w4-upstream-run-id" type="text" value=""></label>
      <label>QBA Se/Sp 四轴网格 JSON（必填）<textarea id="w4-qba-grid" placeholder='{"se_treated":[...],"se_control":[...],"sp_treated":[...],"sp_control":[...]}'></textarea></label>
      <label>PBA Se/Sp 四个先验 JSON（必填；trapezoidal 或 beta）<textarea id="w4-pba-priors" placeholder='{"se_treated":{"family":"trapezoidal",...},"se_control":{...},"sp_treated":{"family":"beta",...},"sp_control":{...}}'></textarea></label>
      <label>臂间相关结构（必选）<select id="w4-correlation"><option value="">请选择</option><option value="non_differential">非差异性</option><option value="independent_differential">独立差异性</option><option value="correlated_differential">相关差异性</option></select></label>
      <label>rho_se（相关差异性必填）<input id="w4-rho-se" type="number" step="any" value=""></label>
      <label>rho_sp（相关差异性必填）<input id="w4-rho-sp" type="number" step="any" value=""></label>
      <label>min_compatible_draw_fraction（研究者必填）<input id="w4-min-compatible" type="number" min="0" max="1" step="any" value=""></label>
      <label>MC 次数 <input id="w4-mc" type="number" min="1000" value="10000"></label><label>随机种子 <input id="w4-seed" type="number" value="20261217"></label>
      <div class="actions"><button type="button" id="btn-run-w4-s3" onclick="runWizardMisclassification()">运行纯合成 S3 体检</button><button type="button" id="btn-cancel-w4-s3" class="secondary hidden" onclick="cancelActiveW4S3Run()">取消在途 S3 运行</button></div><p id="w4-s3-status" role="status"></p><p id="w4-s3-error" role="alert"></p><div id="w4-s3-result"></div></section>''' if wizard_longitudinal_enabled else ""
    benchmark_script = (
        (Path(__file__).with_name("wizard_benchmark_ui.js")).read_text(encoding="utf-8")
        if benchmarking_enabled
        else ""
    )
    step5_benchmark_drawer_html = ""
    ccw_benchmark_scope_note_html = ""
    if benchmarking_enabled:
        ccw_benchmark_scope_note_html = (
            '<div id="ccw-benchmark-scope-note" class="notice" style="font-size:.86rem">'
            "<strong>ℹ️ 公开 RCT 对标适用域说明：</strong>「目标 RCT 公开结果对标与阴性对照体检抽屉」专用于对标已绑定目标 <code>NCT</code> 的静态/地标 TTE 运行，"
            "不支持与 <code>synthetic_only</code> 宽限期 CCW 实验串用 <code>run_id</code>。"
            "</div>"
        )
        step5_benchmark_drawer_html = """
    <details id="step5-benchmark-drawer" class="benchmark-drawer hidden" data-wizard-benchmark-drawer="5" open>
      <summary>🔬 目标 RCT 公开结果对标与阴性对照体检抽屉（研究级 <code>ipd_used=false</code> · 隐藏未测混杂排查）</summary>
      <div class="bm-drawer-body">
        <p style="margin:6px 0 12px;font-size:.88rem;color:var(--muted)">
          对照第 2 步选定的目标注册试验公开结果摘要（或附期刊/DOI/PMID 出处的已发表研究级汇总），同步运行预设二元阴性对照结局（NCO）探针。一旦阴性对照检出残余混杂告警，一致性徽章将自动熔断置灰。
        </p>
        <div class="field-grid">
          <div class="control">
            <span>当前锁定对标目标试验（Target RCT）</span>
            <div id="bm-nct-display" class="bm-readonly-field">—</div>
          </div>
          <label class="control">
            <span>预设阴性对照结局列（NCO · 二元 0/1）</span>
            <select id="bm-nco-col">
              <option value="">暂不指定阴性对照列（仅做公开 RCT 对标）</option>
            </select>
            <small id="bm-nco-hint">自动排除主治疗列、主生存时间列、主结局事件列及主体 ID 列。</small>
          </label>
        </div>
        <div class="field-grid" id="bm-nco-time-fields">
          <label class="control"><span>NCO 事件/删失时间列（相对 t0 的日数）</span><input id="bm-nco-time-col" type="text" maxlength="120" placeholder="例如 nco_frailty_time_days"></label>
          <div class="control"><span>已锁定运行时间零点与主结局窗口</span><div id="bm-nco-main-window" class="bm-readonly-field">t0 = 0 日 · 主结局窗口由服务端校验</div></div>
          <label class="control"><span>预设短窗起始日（含）</span><input id="bm-nco-short-start" type="number" min="1" step="1" value=""></label>
          <label class="control"><span>预设短窗终止日（含）</span><input id="bm-nco-short-end" type="number" min="1" step="1" value=""></label>
          <label class="control"><span>预设长窗起始日（含）</span><input id="bm-nco-long-start" type="number" min="1" step="1" value=""></label>
          <label class="control"><span>预设长窗终止日（含）</span><input id="bm-nco-long-end" type="number" min="1" step="1" value=""></label>
          <label class="control"><span><input id="bm-nco-long-enabled" type="checkbox" checked>同时检验第二窗口</span><small>两窗不重叠；单窗与主结局窗口完全一致时仍只表示探针未告警，不证明无残余偏倚。</small></label>
        </div>

        <details id="bm-curated-details" style="margin-top:10px;background:#f8fafc">
          <summary style="font-size:.88rem">📄 手工录入已公开发表文献汇总结果（当 ClinicalTrials.gov 无公开 resultsSection 时使用，需附期刊/DOI/PMID 出处引用）</summary>
          <div style="margin-top:10px">
            <label style="display:flex;align-items:center;gap:8px;font-weight:700;font-size:.88rem;cursor:pointer;margin-bottom:10px">
              <input type="checkbox" id="bm-use-curated" style="width:auto" onchange="onToggleCuratedSummary(this.checked)">
              <span>启用已公开发表文献研究级汇总数对标（<code>curated_published_summary</code> · 严格 <code>ipd_used=false</code>，严禁录入任何个体患者数据）</span>
            </label>
            <div class="field-grid">
              <label class="control">
                <span>效应尺度 <code>effect_scale</code></span>
                <select id="bm-curated-scale">
                  <option value="hr" selected>风险比 HR (Hazard Ratio)</option>
                  <option value="rr">相对危险度 RR (Risk Ratio)</option>
                  <option value="rd">绝对风险差 RD (Risk Difference)</option>
                </select>
              </label>
              <label class="control"><span>点估计 <code>point_estimate</code></span><input type="number" step="any" id="bm-curated-point" placeholder="如 0.49"></label>
              <label class="control"><span>95% CI 下界 <code>ci_lower</code></span><input type="number" step="any" id="bm-curated-lower" placeholder="如 0.38"></label>
              <label class="control"><span>95% CI 上界 <code>ci_upper</code></span><input type="number" step="any" id="bm-curated-upper" placeholder="如 0.64"></label>
              <label class="control"><span>试验臂样本量 <code>n_treatment</code></span><input type="number" step="1" min="1" id="bm-curated-ntrt" placeholder="如 410"></label>
              <label class="control"><span>对照臂样本量 <code>n_control</code></span><input type="number" step="1" min="1" id="bm-curated-nctrl" placeholder="如 206"></label>
              <label class="control"><span>主要终点名称 <code>primary_outcome_label</code></span><input type="text" id="bm-curated-outcome-label" maxlength="160" placeholder="如 Overall Survival 或 3P-MACE"></label>
              <label class="control"><span>文献出处引用 <code>source_citation</code>（必填）</span><input type="text" id="bm-curated-citation" maxlength="300" placeholder="必填：期刊 / 年份 / DOI / PMID"></label>
              <label class="control"><span>公开文献链接 <code>source_url</code>（可选 https://）</span><input type="url" id="bm-curated-url" maxlength="300" placeholder="https://pubmed.ncbi.nlm.nih.gov/..."></label>
            </div>
          </div>
        </details>

        <p id="bm-form-error" class="error hidden" role="alert"></p>
        <div class="actions" style="margin:12px 0">
          <button type="button" id="btn-run-wizard-benchmark" onclick="runWizardBenchmark()">运行目标 RCT 对标与阴性对照体检</button>
        </div>
        <div id="bm-results-host"></div>
      </div>
    </details>
"""
    ccw_step1_entry_html = ""
    ccw_step3_panel_html = ""
    ccw_step4_panel_html = ""
    ccw_step5_panel_html = ""

    if wizard_ccw_enabled:
        ccw_step1_entry_html = """
    <fieldset id="sim-ccw-entry-card" data-wizard-ccw-entry="1" style="border-color:#0f766e;background:#f0fdfa;margin-bottom:14px">
      <legend>🧪 合成宽限期 CCW 不朽时间偏倚实验台（<code>synthetic_only</code>）</legend>
      <p style="margin:4px 0 10px;font-size:.9rem;color:#134e4a">
        仅限 <code>SYN-*</code> 纯合成教学演示（严禁用于真实患者队列）：交互式配置宽限期 <code>[0, g]</code>，复现「事后按曾否给药分组 / 静态 1:1 PSM」的不朽时间假阳性，并对比双侧克隆–删失–加权（Bilateral CCW）去偏结果。
      </p>
      <div class="actions" style="margin-top:6px">
        <button type="button" id="btn-enter-wizard-ccw" onclick="enterWizardCcwWorkbench()">进入合成宽限期 CCW 实验台（第 3 步配置 [0, g]）→</button>
      </div>
    </fieldset>
"""
        ccw_step3_panel_html = """
  <div id="sim-step3-design-switcher" class="ccw-submode-bar hidden" data-ccw-sim-only="1">
    <button type="button" id="btn-sim-design-static" class="ccw-submode-btn active" onclick="switchSimDesignMode('static')">经典基线静态 / 地标预演</button>
    <button type="button" id="btn-sim-design-ccw" class="ccw-submode-btn" onclick="switchSimDesignMode('grace_period_ccw')">🧪 合成宽限期 CCW 不朽时间偏倚实验台（synthetic_only）</button>
    {longitudinal_switch_html}
  </div>

  <div id="step3-ccw-config" class="hidden" data-wizard-ccw-step="3">
    <div class="ccw-synth-guard" role="region" aria-label="纯合成教学声明">
      <strong>⚠️ <code>synthetic_only</code> 纯合成教学演示：</strong>全部受试者均为确定性随机数生成的 <code>SYN-*</code> 虚拟个体，<strong>非真实患者数据、非临床疗效证据、不可用于任何临床决策</strong>（真实队列 <code>user_cohort</code> 严禁开放本入口）。
    </div>

    <div class="timeline-card">
      <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;align-items:center">
        <strong>宽限期 <code>[0, g]</code> 双侧克隆–删失窗口动态示意</strong>
        <span class="metric-pill">N → 2N 对称双克隆 · ≤ g 未启动早期事件双臂共享</span>
      </div>
      <svg id="ccw-grace-window-svg" viewBox="0 0 760 156" role="img" aria-label="宽限期双侧克隆窗口示意"></svg>
      <div class="field-grid" style="margin-top:10px">
        <label class="control">
          <span>宽限期 <code>g</code> 滑块（天，<code>0 &lt; g &lt; H</code> 且被 Δ 整除）</span>
          <input type="range" id="ccw-grace-slider" min="0" max="170" step="10" value="60">
        </label>
        <label class="control">
          <span>宽限期天数 <code>grace_period_days</code></span>
          <input type="number" id="ccw-grace-days" min="1" max="710" step="10" value="60">
        </label>
        <label class="control">
          <span>离散期别步长 <code>period_length_days</code>（Δ 天）</span>
          <input type="number" id="ccw-period-days" min="1" max="90" step="1" value="10">
        </label>
        <label class="control">
          <span>最大随访终点 <code>max_followup_days</code>（H 天）</span>
          <input type="number" id="ccw-max-followup" min="20" max="720" step="10" value="180">
        </label>
      </div>
      <p id="ccw-window-error" class="error hidden" role="alert"></p>
    </div>

    <fieldset>
      <legend>合成数据生成机制（DGP）与可复现实验参数（全量 <code>SYN-*</code>）</legend>
      <div class="field-grid">
        <label class="control">
          <span>教学验证场景预设</span>
          <select id="ccw-scenario">
            <option value="null_effect" selected>零效应检验不朽时间假阳性（真值 HR = 1.00）</option>
            <option value="protective_effect">保护效应验证无偏恢复（真值 HR ≈ 0.64）</option>
          </select>
        </label>
        <label class="control">
          <span>评估时点 <code>evaluation_horizons_days</code>（逗号分隔）</span>
          <input type="text" id="ccw-horizons" value="60, 120, 180">
        </label>
        <label class="control">
          <span>合成受试者例数 <code>cases</code>（300–3,000）</span>
          <input type="number" id="ccw-cases" min="300" max="3000" step="100" value="1800">
        </label>
        <label class="control">
          <span>聚类 Bootstrap 次数（10–200）</span>
          <input type="number" id="ccw-boot" min="10" max="200" step="10" value="40">
        </label>
        <label class="control">
          <span>固定随机种子 <code>seed</code></span>
          <input type="number" id="ccw-seed" min="0" max="2147483647" step="1" value="20261130">
        </label>
        <label class="control">
          <span>实验标题 / 教学备注（自动 HTML 转义）</span>
          <input type="text" id="ccw-study-title" maxlength="180" placeholder="可选：输入本次合成宽限期教学实验标题">
        </label>
      </div>
      <details style="margin-top:10px">
        <summary style="cursor:pointer;font-weight:700;font-size:.88rem;color:#334155">高级纵向阳性与均衡门禁阈值（触发违例时强制 Fail-Closed 省略点估计）</summary>
        <div class="field-grid" style="margin-top:10px">
          <label class="control"><span>截尾前最大稳定化权重上限 <code>max_pre_truncation_weight</code></span><input type="number" id="ccw-gate-max-pre-weight" step="0.1" min="1.01" value="25.0"></label>
          <label class="control"><span>最小有效样本量比 <code>min_ess_ratio</code></span><input type="number" id="ccw-gate-min-ess" step="0.05" min="0.05" max="1.0" value="0.35"></label>
          <label class="control"><span>宽限期后最大加权 |SMD| <code>max_post_grace_smd</code></span><input type="number" id="ccw-gate-max-smd" step="0.01" min="0.02" value="0.15"></label>
          <label class="control"><span>每克隆最小未删失人数 <code>min_uncensored_subjects_per_clone</code></span><input type="number" id="ccw-gate-min-uncensored" step="1" min="5" value="30"></label>
        </div>
      </details>
    </fieldset>

    <div class="actions">
      <button type="button" id="btn-run-wizard-ccw" onclick="runWizardSyntheticCcw()">运行合成双侧 CCW 并进入第 4 步权重门禁诊断 →</button>
      <button type="button" class="secondary" onclick="switchSimDesignMode('static')">← 切回经典基线分配预演</button>
    </div>
  </div>
"""
        ccw_step3_panel_html = ccw_step3_panel_html.replace("{longitudinal_switch_html}", longitudinal_switch_html)
        ccw_step4_panel_html = """
  <div id="step4-ccw-panel" class="hidden" data-wizard-ccw-step="4">
    <div class="ccw-synth-guard">
      <strong><code>synthetic_only</code> 纯合成诊断面板：</strong>展示 <code>SYN-*</code> 对称双克隆未删失风险集留存、分臂稳定化 IPCW 分布与纵向门禁灯号（非真实患者数据、非临床疗效证据）。
    </div>
    <div id="ccw-step4-status" class="notice hidden"></div>
    <div id="ccw-step4-gates" class="ccw-gate-grid"></div>
    <div id="ccw-step4-attrition"></div>
    <div id="ccw-step4-weights"></div>
    <div id="ccw-step4-loveplot"></div>
    <div class="ccw-subject-non-counterfactual-banner" role="note" data-synthetic-only="true">
      <strong>synthetic_only 纯合成教学演示：单主体克隆时间轴仅用于解释 CCW 的对称克隆与人工删失计算机制，绝不输出个体反事实效果（ITE）、个体生存预测或临床治疗建议</strong>
    </div>
    <div class="ccw-subject-explorer" data-ccw-subject-explorer="4"></div>
    <div class="actions">
      <button type="button" id="btn-ccw-open-step5" onclick="goStep(5)" disabled>进入第 5 步：查看朴素 vs 双侧 CCW 曲线与三阶对比 →</button>
      <button type="button" class="secondary" onclick="goStep(3)">← 返回第 3 步调整宽限期 [0, g] 或门禁</button>
    </div>
  </div>
"""
        ccw_step5_panel_html = f"""
  <div id="step5-ccw-panel" class="hidden" data-wizard-ccw-step="5">
    <div class="ccw-synth-guard" role="region" aria-label="合成数据与非临床证据声明">
      <strong>🔒 <code>synthetic_only</code> 纯合成教学演示声明：</strong>本看板全部受试者均为 <code>SYN-*</code> 随机数合成，<strong>非真实患者数据、非临床疗效证据、非因果实证定论，严禁用于临床决策</strong>。
    </div>
    {ccw_benchmark_scope_note_html}
    <div id="ccw-step5-body">
      <p>请先在第 3 步运行合成宽限期 CCW 实验。</p>
    </div>
    <div class="ccw-subject-non-counterfactual-banner" role="note" data-synthetic-only="true">
      <strong>synthetic_only 纯合成教学演示：单主体克隆时间轴仅用于解释 CCW 的对称克隆与人工删失计算机制，绝不输出个体反事实效果（ITE）、个体生存预测或临床治疗建议</strong>
    </div>
    <div class="ccw-subject-explorer" data-ccw-subject-explorer="5"></div>
  </div>
"""

    if wizard_longitudinal_enabled and not wizard_ccw_enabled:
        ccw_step3_panel_html = f"""
  <div id="sim-step3-design-switcher" class="ccw-submode-bar hidden" data-ccw-sim-only="1">
    <button type="button" id="btn-sim-design-static" class="ccw-submode-btn active" onclick="switchSimDesignMode('static')">经典基线静态 / 地标预演</button>
    {longitudinal_switch_html}
  </div>
"""

    llm_badge_cls = "pill-ai" if llm_info["enabled"] else "pill-local"
    synth_lock_banner = (
        '<div class="notice" id="synth-hardlock-banner" data-synthetic-instance-only="true" '
        'style="background:#ecfdf5;border-left:5px solid #0f766e;color:#115e59">'
        "<strong>🔒 纯合成隔离实例已启用（SYNTHETIC_INSTANCE_ONLY=1）：</strong>"
        "服务端已硬锁关闭一切外部文件上传、单次上传票据与自由文本会话备注（任何尝试返回 HTTP 403 <code>SYNTHETIC_INSTANCE_ONLY</code>，零字节落盘）；"
        "仅开放内置确定性 <code>SYN-*</code> 合成样表、无数据模拟预演（<code>simulated_cohort</code>）与合成宽限期 CCW 实验台。"
        "</div>"
        if synthetic_instance_only
        else ""
    )
    upload_disabled_attr = " disabled aria-disabled=\"true\"" if synthetic_instance_only else ""
    attrition_panel_html = '''<details id="synthetic-attrition-panel" class="hidden" data-synthetic-only="true"><summary>合成方案入组流失审计（已冻结运行）</summary>
      <p>输入同租户 SYN-* 冻结运行编号，查看逐步条件漏斗、双臂 ESS、缺失策略对照与真实来源证据缺口。</p>
      <label>运行编号 <input id="attrition-audit-run-id" autocomplete="off" maxlength="64"></label>
      <button type="button" class="secondary" onclick="loadSyntheticAttritionAudit()">读取合成入组审计</button>
      <div id="synthetic-attrition-result" aria-live="polite"></div>
    </details>''' if attrition_audit_enabled else ""
    return f"""
<style>
.wb-topbar{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;padding:12px 16px;background:#f1f6f4;border:1px solid var(--line);border-radius:6px;margin:12px 0 20px}}
.pill{{display:inline-flex;align-items:center;gap:6px;padding:4px 11px;border-radius:999px;font-size:.82rem;font-weight:700}}
.pill-ai{{background:#dcfce7;color:#166534;border:1px solid #86efac}}
.pill-local{{background:#e0f2fe;color:#075985;border:1px solid #7dd3fc}}
.pill-priv{{background:#fef3c7;color:#92400e;border:1px solid #fcd34d}}
.stepper{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin:18px 0 12px}}
.step-tab{{padding:11px 12px;border:1px solid var(--line);background:#fff;border-radius:6px;font-size:.9rem;font-weight:700;color:var(--muted);cursor:pointer;text-align:left;transition:.15s}}
.step-tab.active{{border-color:var(--accent);background:#e6f4f0;color:var(--ink);box-shadow:0 2px 8px #176b5e1a}}
.step-tab small{{display:block;font-weight:400;font-size:.76rem;color:var(--muted)}}
.entry-cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px;margin:16px 0}}
.entry-card{{border:2px solid var(--line);border-radius:8px;padding:20px 22px;background:#fff;cursor:pointer;transition:.15s}}
.entry-card.selected-user{{border-color:#0f766e;background:#f0fdfa;box-shadow:0 6px 20px #0f766e17}}
.entry-card.selected-sim{{border-color:#6d28d9;background:#faf5ff;box-shadow:0 6px 20px #6d28d917}}
.badge-user{{display:inline-block;background:#0f766e;color:#fff;padding:3px 10px;border-radius:4px;font-size:.8rem;font-weight:700}}
.badge-sim{{display:inline-block;background:#6d28d9;color:#fff;padding:3px 10px;border-radius:4px;font-size:.8rem;font-weight:700}}
.dropzone{{border:2px dashed #64998e;border-radius:8px;padding:24px;text-align:center;background:#f7fbf9;margin:14px 0;transition:.15s}}
.dropzone.dragover{{background:#e0f2fe;border-color:#0284c7}}
.sample-box{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin:14px 0}}
.sample-card{{border:1px solid #cbd5e1;border-radius:6px;padding:14px 16px;background:#fff}}
.rct-grid{{display:grid;grid-template-columns:1fr;gap:14px;margin:16px 0}}
.rct-card{{border:1.5px solid #cbd5e1;border-radius:8px;padding:16px 18px;background:#fff}}
.rct-card.selected{{border-color:var(--accent);background:#f0fdf9}}
.rct-meta{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px;font-size:.83rem}}
.tag{{background:#f1f5f9;color:#334155;padding:2px 8px;border-radius:4px;font-weight:600}}
.tag-score{{background:#dcfce7;color:#166534;font-weight:700}}
.tag-score-warn{{background:#fef3c7;color:#92400e;font-weight:700}}
.tag-score-mismatch{{background:#fee2e2;color:#991b1b;font-weight:700}}
.tag-align-exact{{background:#dcfce7;color:#166534;border:1px solid #86efac;font-weight:700}}
.tag-align-class{{background:#fef3c7;color:#92400e;border:1px solid #fcd34d;font-weight:700}}
.tag-align-mismatch{{background:#fee2e2;color:#991b1b;border:1px solid #fca5a5;font-weight:700}}
.tag-fallback{{background:#ffedd5;color:#9a3412}}
.pico-pills{{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}}
.pico-pill{{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.78rem;font-weight:700}}
.pico-pill-ok{{background:#dcfce7;color:#166534;border:1px solid #86efac}}
.pico-pill-warn{{background:#fef3c7;color:#92400e;border:1px solid #fcd34d}}
.pico-pill-bad{{background:#fee2e2;color:#991b1b;border:1px solid #fca5a5}}
.mismatch-confirm-box{{background:#fffbeb;border:1.5px solid #f59e0b;border-radius:6px;padding:12px 16px;margin:12px 0;color:#78350f}}
.mode-banner{{padding:20px 24px;border-radius:8px;margin:16px 0}}
.mode-banner.user-mode{{background:#ecfdf5;border-left:6px solid #0f766e}}
.mode-banner.sim-mode{{background:#f5f3ff;border-left:6px solid #6d28d9}}
.assumption-box{{background:#fff;border:1px solid #cbd5e1;border-radius:6px;padding:14px 18px;margin:12px 0}}
.danger-btn{{background:#b91c1c!important;border-color:#b91c1c!important;color:#fff!important}}
.danger-btn:hover{{background:#991b1b!important}}
.secondary-link{{display:inline-block;padding:10px 16px;border:1px solid var(--accent);color:var(--accent);background:#fff;text-decoration:none;font-weight:700}}
.preset-chips{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin:12px 0}}
.preset-chip{{border:1px solid #cbd5e1;background:#fff;color:var(--ink);text-align:left;padding:10px 12px;border-radius:6px;font-weight:600;font-size:.88rem}}
.preset-chip:hover{{background:#f5f3ff;border-color:#6d28d9;color:var(--ink)}}
.outcome-chip-row{{display:grid;grid-template-columns:1.5fr repeat(3,1fr);gap:8px;align-items:center;padding:7px 10px;border-bottom:1px solid #e2e8f0}}
.cov-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;margin:10px 0}}
.cov-item{{display:flex;align-items:flex-start;gap:8px;padding:8px 10px;border:1px solid #e2e8f0;border-radius:5px;background:#fff;font-size:.88rem}}
.cov-item input{{width:auto;margin-top:4px}}
.elig-row{{display:grid;grid-template-columns:1fr 1.4fr 1fr 1fr auto;gap:8px;margin:8px 0;align-items:center}}
.hidden{{display:none!important}}
.wizard-rail{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin:8px 0 12px}}
.wizard-rail .step-tab{{min-height:64px}}
.wizard-rail .step-tab.is-done{{border-color:#86efac;background:#f0fdf4}}
.chip-strip{{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 14px}}
.summary-chip{{border:1px solid #99f6e4;background:#f0fdfa;color:#115e59;border-radius:999px;padding:4px 10px;font-size:.8rem;font-weight:700;cursor:pointer}}
.metric-pills{{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}}
.metric-pill{{background:#ecfeff;border:1px solid #a5f3fc;border-radius:999px;padding:3px 10px;font-size:.78rem;font-weight:700;color:#155e75}}
.score-ring{{width:42px;height:42px;border-radius:50%;display:inline-grid;place-items:center;font-size:.72rem;font-weight:800;background:conic-gradient(#0f766e calc(var(--p) * 1%), #e2e8f0 0);color:#134e4a}}
.score-ring span{{background:#fff;border-radius:50%;width:30px;height:30px;display:grid;place-items:center}}
.funnel{{display:grid;gap:8px;margin:12px 0}}
.funnel-row{{display:grid;grid-template-columns:180px 1fr 90px;gap:8px;align-items:center;font-size:.86rem}}
.funnel-bar{{height:16px;background:#e2e8f0;border-radius:8px;overflow:hidden}}
.funnel-bar i{{display:block;height:100%;background:#0f766e}}
.gate-ok{{background:#ecfdf5;border:1px solid #86efac;color:#166534;border-radius:8px;padding:12px 14px;font-weight:700}}
.gate-bad{{background:#fef2f2;border:1px solid #fca5a5;color:#991b1b;border-radius:8px;padding:12px 14px}}
.tier-row{{display:grid;grid-template-columns:1fr auto 1fr auto 1.15fr;gap:8px;align-items:stretch;margin:12px 0}}
.tier-card{{border:1px solid #cbd5e1;border-radius:10px;padding:12px 14px;background:#fff}}
.tier-card.hero{{border:2px solid #0f766e;background:#f0fdfa}}
.tier-arrow{{align-self:center;font-weight:800;color:#64748b}}
.timeline-card{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin:10px 0}}
.role-grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}
.ccw-synth-guard{{background:#fffbeb;border:1.5px solid #f59e0b;border-radius:8px;padding:11px 15px;margin:10px 0 14px;color:#78350f;font-size:.88rem}}
.ccw-submode-bar{{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 12px}}
.ccw-submode-btn{{border:1.5px solid #cbd5e1;background:#fff;color:#334155;padding:8px 14px;border-radius:999px;font-weight:700;font-size:.86rem;cursor:pointer}}
.ccw-submode-btn.active{{border-color:#0f766e;background:#0f766e;color:#fff}}
.ccw-gate-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin:12px 0}}
.ccw-gate-pill{{border-radius:8px;padding:10px 12px;border:1px solid #cbd5e1;background:#fff;font-size:.86rem}}
.ccw-gate-pill.ok{{border-color:#86efac;background:#f0fdf4;color:#166534}}
.ccw-gate-pill.fail{{border-color:#fca5a5;background:#fef2f2;color:#991b1b}}
.ccw-curve-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px;margin:14px 0}}
.benchmark-drawer{{border:2px solid #0f766e;background:#f7fbfa;border-radius:8px;padding:12px 16px;margin:16px 0}}
.benchmark-drawer>summary{{font-size:1.02rem;color:#115e59}}
.bm-readonly-field{{padding:8px 10px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;font-size:.92rem;margin-top:4px}}
.bm-cards-grid{{display:grid;gap:14px;margin-top:12px}}
.bm-card{{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:14px 16px}}
.bm-card h4{{margin:0 0 10px;font-size:1.02rem;color:#134e4a}}
.bm-disclaimer-banner{{background:#fffbeb;border:1.5px solid #d97706;border-left:5px solid #d97706;border-radius:6px;padding:10px 13px;color:#78350f;font-size:.88rem;margin:8px 0}}
.bm-nco-red-banner{{background:#fef2f2;border:2px solid #dc2626;border-left:6px solid #dc2626;border-radius:8px;padding:12px 15px;color:#7f1d1d;font-size:.9rem}}
.bm-smd-row{{display:grid;grid-template-columns:190px 1fr 185px;gap:10px;align-items:center;padding:6px 0;border-bottom:1px dashed #e2e8f0}}
.bm-smd-track{{position:relative;height:14px;background:#e2e8f0;border-radius:7px;overflow:hidden}}
.bm-smd-fill{{display:block;height:100%;background:#0f766e;border-radius:7px}}
.bm-smd-fill.shifted{{background:#d97706}}
.bm-smd-thresh{{position:absolute;top:0;bottom:0;width:2px;background:#dc2626}}
.bm-badge{{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.79rem;font-weight:700}}
.bm-badge-ok{{background:#dcfce7;color:#166534;border:1px solid #86efac}}
.bm-badge-warn{{background:#fef3c7;color:#92400e;border:1px solid #fcd34d}}
.bm-badge-greyed{{background:#e2e8f0;color:#475569;border:1px solid #94a3b8;text-decoration:line-through}}
.bm-lamp-red{{background:#fef2f2;border:1.5px solid #fca5a5;border-radius:6px;padding:10px 13px;color:#991b1b}}
.bm-lamp-amber{{background:#fffbeb;border:1.5px solid #fcd34d;border-radius:6px;padding:10px 13px;color:#92400e}}
.bm-lamp-green{{background:#f0fdf4;border:1.5px solid #86efac;border-radius:6px;padding:10px 13px;color:#166534}}
@media(max-width:900px){{.wizard-rail,.tier-row,.role-grid,.bm-smd-row{{grid-template-columns:1fr}}.tier-arrow{{transform:rotate(90deg);justify-self:center}}}}
.idea-input{{width:100%;min-height:92px;padding:10px 12px;border:1px solid #94a3b8;border-radius:5px;font:inherit;line-height:1.5}}
.chart-card{{background:#fff;border:1px solid var(--line);padding:12px;border-radius:6px}}
@media(max-width:760px){{.stepper,.wizard-rail{{grid-template-columns:1fr 1fr}}.elig-row,.outcome-chip-row{{grid-template-columns:1fr}}}}
</style>

<div class="wb-topbar">
  <div>
    <span id="llm-status-pill" class="pill {llm_badge_cls}">{esc(llm_info['label_zh'])}</span>
    <span class="pill pill-priv">🔒 隐私红线：个体患者行记录 0 外发 · 会话私网隔离</span>
  </div>
  <div id="session-bar" class="hidden">
    <span id="session-label" style="font-size:.84rem;color:var(--muted);margin-right:8px"></span>
    <button type="button" class="danger-btn" style="padding:7px 13px;font-size:.85rem" onclick="wipeCurrentSession()">🗑️ 一键清除本次会话上传数据</button>
  </div>
</div>

<div class="stepper wizard-rail" role="tablist" aria-label="目标试验模拟五步向导">
  <button type="button" class="step-tab active" id="tab-step-1" data-wizard-step="1" onclick="goStep(1)">① 选择起点与队列<small>脱敏数据或研究想法</small></button>
  <button type="button" class="step-tab" id="tab-step-2" data-wizard-step="2" onclick="goStep(2)">② 锁定对标 RCT<small>五维 PICO-T 信号</small></button>
  <button type="button" class="step-tab" id="tab-step-3" data-wizard-step="3" onclick="goStep(3)">③ 时间轴与角色映射<small>t₀ · 地标 · 随访</small></button>
  <button type="button" class="step-tab" id="tab-step-4" data-wizard-step="4" onclick="goStep(4)">④ 秒级均衡预检<small>漏斗与 |SMD|</small></button>
  <button type="button" class="step-tab" id="tab-step-5" data-wizard-step="5" onclick="goStep(5)" disabled aria-disabled="true">⑤ 三阶去偏结果看板<small>粗分析 → PSM → TTE</small></button>
</div>
<div id="wizard-summary-chips" class="chip-strip" data-summary-chips="1"></div>

<div id="wb-alert" class="error hidden" role="alert"></div>
{synth_lock_banner}

<!-- ==================== STEP 1 ==================== -->
<section id="panel-step-1" data-wizard-step="1" class="wizard-panel is-active">
  <div class="entry-cards">
    <div id="card-mode-user" class="entry-card selected-user" onclick="selectMode('user_cohort')">
      <span class="badge-user">真项目 · user_cohort</span>
      <h3 style="margin:10px 0 6px">我有脱敏数据 · 真项目</h3>
      <p style="margin:0;font-size:.92rem;color:var(--muted)">我有一批自有队列数据。拖入 CSV/TSV，或点样表芯片。</p>
    </div>
    <div id="card-mode-sim" class="entry-card" onclick="selectMode('simulated_cohort')">
      <span class="badge-sim">模拟预演 · simulated_cohort</span>
      <h3 style="margin:10px 0 6px">我只有研究想法 · 模拟预演</h3>
      <p style="margin:0;font-size:.92rem;color:var(--muted)">两行临床问题，先看 PICO-T 标签，再匹配候选 RCT。</p>
    </div>
  </div>

  <!-- Path 1: User Cohort Upload & Sample Demo -->
  <div id="subpanel-user">
    <fieldset>
      <legend>上传脱敏队列文件（CSV / TSV）或一键载入真实临床表头样表</legend>
      <div id="dropzone" class="dropzone">
        <p style="margin:0 auto 10px;font-weight:700">拖拽 <code>.csv</code> / <code>.tsv</code> 队列文件至此处，或点击选择本地文件</p>
        <p style="margin:0 auto 12px;font-size:.85rem;color:var(--muted)">支持 UTF-8 / UTF-8-BOM / GB18030 编码，自动识别逗号或制表符分隔（上限 50,000 行 / 25 MB；无需任何 SYN- 前缀）</p>
        <input type="file" id="cohort-file-input" accept=".csv,.tsv,.txt,.xlsx" style="max-width:340px"{upload_disabled_attr}>
      </div>

      <div class="preset-chips">
        <button type="button" class="preset-chip" onclick="loadSampleCohort('t2dm_cv_carolina')">加载 CAROLINA 心血管样表（干净 NCO）</button>
        <button type="button" class="preset-chip" onclick="loadSampleCohort('t2dm_cv_carolina_hidden_u')">加载 CAROLINA 隐匿混杂阳性对照样表</button>
        <button type="button" class="preset-chip" onclick="loadSampleCohort('nsclc_egfr_flaura')">加载 FLAURA 肿瘤样表</button>
        <button type="button" class="danger-btn" style="padding:8px 12px" onclick="wipeCurrentSession()">一键物理清除会话</button>
      </div>
      <div class="sample-box" id="sample-cards-container"></div>

      <label class="control" style="margin-top:14px">
        <span>可选临床背景补充说明（当表头为缩写或匿名编码如 x1, x2 时辅助精准检索目标 RCT）</span>
        <input type="text" id="user-domain-note" placeholder="例如：2型糖尿病合并心衰高危门诊队列，比较达格列净与西格列汀..." maxlength="260"{upload_disabled_attr}>
      </label>
    </fieldset>

    <div id="profile-result-box" class="hidden"></div>
  </div>

  <!-- Path 2: Clinical Idea Input -->
  <div id="subpanel-sim" class="hidden" data-wizard-ccw-enabled="{ccw_flag_attr}">
    {ccw_step1_entry_html}
    <fieldset>
      <legend>输入临床研究方向 / 立项想法（中文自由文本）</legend>
      <div class="preset-chips">
        <button type="button" class="preset-chip" onclick="applyNamedIdea('sglt2')">SGLT2i / DPP-4i 心血管结局</button>
        <button type="button" class="preset-chip" onclick="applyNamedIdea('egfr')">EGFRm 晚期非小细胞肺癌一线靶向</button>
      </div>
      <div id="pico-preview-chips" class="pico-pills" data-pico-preview="1"></div>
      <div class="preset-chips" id="idea-presets-container"></div>
      <label class="control" style="margin-top:12px">
        <span>研究问题与目标人群、干预对比描述</span>
        <div style="margin-top:6px">
          <input type="text" id="idea-input-box" class="idea-input" value="{esc(CLINICAL_IDEA_PRESETS[0]['idea_text'])}" maxlength="1000">
        </div>
      </label>
      <div class="actions">
        <button type="button" id="btn-parse-idea" onclick="parseIdeaAndSearchRCTs()">下一步：匹配候选 RCT →</button>
      </div>
    </fieldset>
    <div id="pico-result-box" class="hidden"></div>
  </div>
</section>

<!-- ==================== STEP 2 ==================== -->
<section id="panel-step-2" data-wizard-step="2" class="wizard-panel hidden">
  <fieldset>
    <legend>ClinicalTrials.gov 候选目标随机对照试验（Target RCT）检索与选定</legend>
    <div class="field-grid" style="grid-template-columns:repeat(auto-fit,minmax(210px,1fr))">
      <label class="control">
        <span>检索关键词（支持中英文疾病/药物词，或输入精确登记号如 <code>NCT03036124</code>）</span>
        <input type="text" id="rct-query-input" name="query" placeholder="例如：Dapagliflozin Heart Failure 或 NCT03036124">
      </label>
      <label class="control">
        <span>目标人群 / 适应证 (Condition / Population)</span>
        <input type="text" id="rct-cond-input" name="condition" placeholder="如：EGFR-mutated NSCLC 或 Type 2 Diabetes Heart Failure">
      </label>
      <label class="control">
        <span>干预策略 (Intervention / 1代表药物)</span>
        <input type="text" id="rct-intr-input" name="intervention" placeholder="如：达格列净 / Dapagliflozin">
      </label>
      <label class="control">
        <span>对照策略 (Comparator / 0代表对照)</span>
        <input type="text" id="rct-comp-input" name="comparator" placeholder="如：西格列汀（研究想法未限定可留空）">
      </label>
      <label class="control">
        <span>目标主要终点 (Primary Outcome)</span>
        <input type="text" id="rct-out-input" name="outcome" placeholder="如：Overall Survival / MACE / 心衰住院或心血管死亡">
      </label>
      <div style="display:flex;align-items:flex-end">
        <button type="button" onclick="executeRCTSearch()">重新检索并核验四维 PICO</button>
      </div>
    </div>
    <div id="rct-source-banner" style="margin-top:12px"></div>
    <div id="rct-cards-list" class="rct-grid"></div>
    <div id="rct-mismatch-confirm-box" class="mismatch-confirm-box hidden">
      <label style="display:flex;align-items:flex-start;gap:10px;cursor:pointer;font-weight:700">
        <input type="checkbox" id="confirm-arm-mismatch-checkbox" name="confirm_arm_mismatch" value="true" style="width:auto;margin-top:4px" onchange="onToggleMismatchConfirm(this.checked)">
        <span>我已知晓该试验在干预对照、目标人群、主要终点或随访窗上与当前研究存在偏离，仅将其作为局部方案参考框架</span>
      </label>
      <p id="rct-mismatch-detail-text" style="margin:6px 0 0 26px;font-size:.86rem;color:#92400e"></p>
    </div>
    <div class="actions" id="rct-step2-actions">
      <button type="button" id="btn-confirm-selected-rct" onclick="confirmSelectedTargetRCT()">锁定此目标试验，进入时间轴配置 →</button>
    </div>
  </fieldset>
</section>

<!-- ==================== STEP 3 ==================== -->
<section id="panel-step-3" data-wizard-step="3" class="wizard-panel hidden">
  {longitudinal_step3_html}
  {l4_config_html}
  {ccw_step3_panel_html}
  <div id="selected-rct-summary"></div>
  <div id="study-timeline" class="timeline-card" data-timeline-svg="1">
    <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;align-items:end">
      <strong>研究时间轴</strong>
      <span id="timeline-rule-badge" class="metric-pill">地标窗内发生终点者按方案排除，严禁事后偷看未来给药</span>
    </div>
    <svg id="study-timeline-svg" viewBox="0 0 760 92" role="img" aria-label="研究时间轴"></svg>
    <div class="field-grid">
      <label class="control"><span>地标 / 宽限期 landmark_time（天）</span><input type="number" id="timeline-landmark" min="0" max="3650" value="0"></label>
      <label class="control"><span>随访窗 horizon_time（天）</span><input type="number" id="timeline-horizon" min="1" max="7300" value="365"></label>
    </div>
    <p id="timeline-window-error" class="error hidden" role="alert"></p>
  </div>
  <input type="hidden" id="step3-cond-hidden" name="condition" value="">
  <input type="hidden" id="step3-intr-hidden" name="intervention" value="">
  <input type="hidden" id="step3-comp-hidden" name="comparator" value="">
  <input type="hidden" id="step3-out-hidden" name="outcome" value="">

  <!-- Step 3A: User Cohort Visual Mapping -->
  <div id="step3-user-mapping" class="hidden">
    <fieldset>
      <legend>💊 治疗分组 A</legend>
      <div class="field-grid">
        <label class="control"><span>暴露/治疗分组列</span><select id="map-trt-col" onchange="onTrtColChange()"></select></label>
        <label class="control"><span>对照臂取值（Comparator，参考组 0）</span><select id="map-comp-val"></select></label>
        <label class="control"><span>试验臂取值（Active，研究组 1）</span><select id="map-act-val"></select></label>
      </div>
    </fieldset>

    <fieldset>
      <legend>⏱ 随访时间 T</legend>
      <div class="field-grid">
        <label class="control"><span>随访时长列</span><select id="map-time-col"></select></label>
        <label class="control"><span>原始时间单位（自动换算为标准「天」）</span>
          <select id="map-time-unit">
            <option value="days">天（× 1.0）</option>
            <option value="months">月（× 30.4375 天）</option>
            <option value="years">年（× 365.25 天）</option>
          </select>
        </label>
        <label class="control"><span>研究标题（用于报告页眉）</span><input type="text" id="map-study-title" maxlength="160"></label>
      </div>
    </fieldset>

    <fieldset>
      <legend>🎯 终点事件 Y（含竞争事件 2）</legend>
      <label class="control" style="max-width:360px;margin-bottom:12px"><span>结局状态列</span><select id="map-out-col" onchange="onOutColChange()"></select></label>
      <div id="outcome-values-mapper" style="border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc"></div>
    </fieldset>

    <fieldset>
      <legend>⚖ 基线混杂协变量 X</legend>
      <div id="covariate-checkbox-list" class="cov-grid"></div>
    </fieldset>

    <fieldset>
      <legend>5 · 基线纳排筛选规则（在队列原始字段上逐条过滤并生成纳排瀑布图）</legend>
      <div id="eligibility-builder-rows"></div>
      <button type="button" class="secondary" style="margin-top:8px;padding:7px 14px;font-size:.88rem" onclick="addEligibilityRow()">+ 新增一条基线纳排条件</button>
    </fieldset>

    <fieldset>
      <legend>6 · 对标评估时点、倾向加权方式与统计诊断门禁</legend>
      <div class="field-grid">
        <label class="control"><span>评估时点（天，逗号分隔，已按队列有效随访裁剪）</span><input type="text" id="map-horizons" value="90, 180, 365"></label>
        <label class="control"><span>行政随访截尾上限（天，须大于最大评估时点）</span><input type="number" id="map-admin-end" step="any" min="10" value="540"></label>
        <label class="control"><span>加权</span>
          <select id="map-weight-method">
            <option value="overlap">重叠加权 OW（推荐）</option>
            <option value="stabilized_iptw">稳定化 sIPTW</option>
          </select>
        </label>
        <label class="control"><span>最大加权 |SMD| 门禁</span><input type="number" id="map-max-smd" step="0.01" min="0.01" value="0.10"></label>
        <label class="control"><span>最小有效样本量比 ESS 门禁</span><input type="number" id="map-min-ess" step="0.01" min="0.05" max="1" value="0.20"></label>
        <label class="control"><span>Bootstrap 重抽样次数（20–300）</span><input type="number" id="map-boot" step="10" min="20" max="300" value="80"></label>
      </div>
    </fieldset>

    <div class="actions">
      <button type="button" id="btn-run-user-tte" onclick="runPreflight()">下一步：运行秒级可行性与均衡预检 →</button>
      <button type="button" class="secondary" onclick="goStep(2)">← 返回重选目标 RCT</button>
      <button type="button" class="danger-btn" onclick="wipeCurrentSession()">🗑️ 一键清除本次会话上传数据</button>
    </div>
  </div>

  <!-- Step 3B: Simulated Cohort Protocol Card & Rehearsal Params -->
  <div id="step3-sim-config" class="hidden">
    <div id="sim-seven-element-card"></div>
    <fieldset>
      <legend>模拟预演队列生成与加权分析参数（零 JSON 可视化配置）</legend>
      <div class="field-grid">
        <label class="control"><span>对标对照臂显示名称（Index 0）</span><input type="text" id="sim-comp-label" maxlength="90"></label>
        <label class="control"><span>对标试验臂显示名称（Index 1）</span><input type="text" id="sim-act-label" maxlength="90"></label>
        <label class="control"><span>模拟队列样本量 N（600–5,000）</span><input type="number" id="sim-cases" min="600" max="5000" step="100" value="1500"></label>
        <label class="control"><span>基线混杂偏倚强度</span>
          <select id="sim-confounding">
            <option value="low">低度基线混杂（接近轻度失衡）</option>
            <option value="medium" selected>中度基线混杂（典型真实世界观察性失衡）</option>
            <option value="high">高度基线混杂（强选择偏倚压力测试）</option>
          </select>
        </label>
        <label class="control"><span>预设真实治疗效应方向（用于检验估计恢复）</span>
          <select id="sim-effect">
            <option value="protective_strong">显著保护效应（预设主要 csHR = 0.65）</option>
            <option value="protective_moderate" selected>中等保护效应（预设主要 csHR = 0.75）</option>
            <option value="null">无效零假设检验（预设主要 csHR = 1.00）</option>
            <option value="competing_divergence">高竞争死亡分歧反例（主要 csHR=1.00，竞争死亡升高）</option>
          </select>
        </label>
        <label class="control"><span>竞争风险事件发生率水平</span>
          <select id="sim-competing-level">
            <option value="low">低竞争死亡风险</option>
            <option value="medium" selected>中等竞争死亡风险</option>
            <option value="high">高竞争死亡风险（高龄/晚期肿瘤场景）</option>
          </select>
        </label>
        <label class="control"><span>随访评估时点（天，源自对标 RCT TimeFrame）</span><input type="text" id="sim-horizons" value="90, 180, 365"></label>
        <label class="control"><span>加权方法</span>
          <select id="sim-weight-method">
            <option value="overlap" selected>重叠加权 OW（推荐）</option>
            <option value="stabilized_iptw">稳定化 sIPTW</option>
          </select>
        </label>
        <label class="control"><span>随机种子 Seed（保障逐字节可复现）</span><input type="number" id="sim-seed" min="0" max="99999999" value="42"></label>
      </div>
    </fieldset>
    <div class="actions">
      <button type="button" id="btn-run-sim-tte" onclick="runPreflight()">下一步：运行秒级可行性与均衡预检 →</button>
      <button type="button" class="secondary" onclick="goStep(2)">← 返回重选目标 RCT</button>
    </div>
  </div>
</section>

<!-- ==================== STEP 4 ==================== -->
<section id="panel-step-4" data-wizard-step="4" class="wizard-panel hidden">
  {longitudinal_step4_html}
  <div id="step4-standard-panel">
    <div id="preflight-status" class="notice">完成时间轴配置后，这里在一秒内给出纳排漏斗与加权前后 |SMD|。</div>
    <div id="preflight-funnel" class="funnel" data-attrition-funnel="1"></div>
    <div id="preflight-loveplot" data-loveplot="smd" data-smd-preview="1"></div>
    <div id="preflight-gate"></div>
    {attrition_panel_html}
    <div class="actions">
      <button type="button" id="btn-open-tier-dashboard" onclick="launchFromPreflight()" disabled>生成临床三阶去偏对比报告 →</button>
      <button type="button" class="secondary" onclick="goStep(3)">← 返回调整协变量或地标窗</button>
    </div>
  </div>
  {ccw_step4_panel_html}
</section>

<!-- ==================== STEP 5 ==================== -->
<section id="panel-step-5" data-wizard-step="5" class="wizard-panel hidden">
  {longitudinal_step5_html}
  <div id="step5-standard-panel">
    <div id="clinical-ladder" data-clinical-ladder="3tier" data-tier-dashboard="1"></div>
    {step5_benchmark_drawer_html}
    <div id="step5-result-container">
      <p>请先通过第 4 步均衡预检，再生成三阶对比。</p>
    </div>
    <div id="step4-result-container" class="hidden"></div>
  </div>
  {ccw_step5_panel_html}
  {w4_s3_drawer_html}
</section>

<details class="compat-drawer print-hide" style="margin-top:38px">
  <summary>查看底层技术详情与经典七要素合成教学基准入口（向后兼容模式）</summary>
  <p>除上方双轨临床研究工作台外，系统完整保留阶段二合成基准教学流水线（<strong>方案 → 运行 → 结果</strong>）：<strong>默认示例</strong>使用固定种子 42 生成 <strong>2,000 行</strong>、<strong>10 列</strong>完全合成竞争风险队列（默认入排筛选后留存 <strong>954 行</strong>，支持<strong>全量 CSV 下载</strong>）。模拟预演与合成教学模式均为<strong>非真实患者</strong>数据，仅供方法学核验。</p>
  <p><a class="secondary-link" href="/protocol/new">载入可运行的合成教学实例</a></p>
</details>

<script id="wb-boot-data" type="application/json">{boot_json}</script>
<script>
const BOOT = JSON.parse(document.getElementById('wb-boot-data').textContent);
const STATE = {{
  mode: 'user_cohort',
  simDesignMode: 'static',
  sessionId: null,
  profile: null,
  interpretation: null,
  defaultMapping: null,
  pico: null,
  rctCandidates: [],
  selectedRctIdx: -1,
  selectedRct: null,
  confirmArmMismatch: false,
  outcomeCategoryCache: {{}},
  currentRunId: null,
  preflight: null,
  lastRun: null,
  ccwResult: null,
  ccwSubjectIndex: null,
  ccwSubjectTimeline: null,
  currentStep: 1,
  benchmarkReport: null,
  benchmarkMountedRunId: null,
  benchmarkLoading: false,
}};

function isCcwActive() {{
  return Boolean(BOOT.wizard_ccw_enabled && STATE.mode === 'simulated_cohort' && STATE.simDesignMode === 'grace_period_ccw');
}}

function showError(msg) {{
  const box = document.getElementById('wb-alert');
  if (!msg) {{ box.classList.add('hidden'); box.textContent = ''; return; }}
  box.textContent = msg;
  box.classList.remove('hidden');
  window.scrollTo({{ top: 0, behavior: 'smooth' }});
}}

function preflightFreshPassed() {{
  return Boolean(STATE.preflight && STATE.preflight.gate_passed === true && STATE.preflight.gate_status === 'passed');
}}

function setStep4Locked(locked) {{
  const tab4 = document.getElementById('tab-step-4');
  if (tab4) {{
    tab4.disabled = Boolean(locked);
    tab4.setAttribute('aria-disabled', locked ? 'true' : 'false');
  }}
}}

function setStep5Enabled(enabled) {{
  const tab5 = document.getElementById('tab-step-5');
  const launch = document.getElementById('btn-open-tier-dashboard');
  const ccwLaunch = document.getElementById('btn-ccw-open-step5');
  if (tab5) {{
    tab5.disabled = !enabled;
    tab5.setAttribute('aria-disabled', enabled ? 'false' : 'true');
  }}
  if (launch && !isCcwActive()) launch.disabled = !enabled;
  if (ccwLaunch && isCcwActive()) ccwLaunch.disabled = !enabled;
}}

function goStep(n) {{
  if (isCcwActive()) {{
    const ccwErr = ccwTimelineError(readCcwConfig());
    if ((n === 4 || n === 5) && ccwErr) {{
      showError(ccwErr);
      return;
    }}
    if (n === 5 && !STATE.ccwResult) {{
      showError('请先在第 3 步运行合成双侧 CCW 实验，再打开第 5 步看板。');
      return;
    }}
  }} else if (n === 5 && !preflightFreshPassed()) {{
    showError('请先完成并通过当前配置的秒级均衡预检，再打开第 5 步。');
    return;
  }}
  const targetStep = Number(n);
  if (targetStep !== 5) {{
    if (typeof window !== 'undefined' && window && typeof window.invalidateWizardBenchmarkState === 'function') {{
      window.invalidateWizardBenchmarkState('leave_step5');
    }} else if (typeof invalidateWizardBenchmarkState === 'function') {{
      invalidateWizardBenchmarkState('leave_step5');
    }}
  }}
  STATE.currentStep = targetStep;
  showError('');
  syncCcwPanelsVisibility();
  for (let i = 1; i <= 5; i++) {{
    const panel = document.getElementById('panel-step-' + i);
    const tab = document.getElementById('tab-step-' + i);
    const active = i === n;
    panel.classList.toggle('hidden', !active);
    panel.classList.toggle('is-active', active);
    tab.classList.toggle('active', active);
    tab.classList.toggle('is-done', i < n);
  }}
  renderSummaryChips();
  if (n === 3) {{
    if (isCcwActive()) renderCcwGraceWindowSvg();
    else renderStudyTimeline();
  }}
}}

function invalidateDownstream(fromStep) {{
  STATE.preflight = null;
  STATE.lastRun = null;
  STATE.currentRunId = null;
  STATE.ccwResult = null;
  const status = document.getElementById('preflight-status');
  const funnel = document.getElementById('preflight-funnel');
  const love = document.getElementById('preflight-loveplot');
  const gate = document.getElementById('preflight-gate');
  const ladder = document.getElementById('clinical-ladder');
  const box = document.getElementById('step5-result-container');
  const ccwBody = document.getElementById('ccw-step5-body');
  if (status) {{
    status.classList.remove('hidden');
    status.textContent = '配置已变更，请重新运行秒级均衡预检';
  }}
  if (funnel) funnel.innerHTML = '';
  if (love) love.innerHTML = '';
  if (gate) gate.innerHTML = '';
  if (ladder) ladder.innerHTML = '';
  if (box) box.innerHTML = '';
  if (ccwBody) ccwBody.innerHTML = '<p>参数已更新，请重新运行合成宽限期 CCW 实验。</p>';
  setStep5Enabled(false);
  if (fromStep && Number(fromStep) < 5) {{
    const panel5 = document.getElementById('panel-step-5');
    if (panel5 && panel5.classList.contains('is-active')) goStep(Math.min(4, Number(fromStep) + 1));
  }}
}}

function renderSummaryChips() {{
  const host = document.getElementById('wizard-summary-chips');
  if (!host) return;
  const chips = [];
  if (isCcwActive()) {{
    const cfg = readCcwConfig();
    const err = ccwTimelineError(cfg);
    chips.push({{ step: 1, text: '✓ 模式：synthetic_only 纯合成宽限期 CCW 实验台' }});
    chips.push({{
      step: 3,
      text: err
        ? '⚠️ 宽限期窗口无效，请修正 [0, g] 与步长 Δ'
        : `✓ 宽限期 [0, ${{cfg.grace_period_days}}d] · Δ=${{cfg.period_length_days}}d · 随访 ${{cfg.max_followup_days}}d · seed=${{cfg.seed}}`
    }});
    if (STATE.ccwResult) {{
      chips.push({{
        step: 4,
        text: STATE.ccwResult.gate_passed ? '✓ 纵向阳性与均衡门禁通过' : '🛑 诊断门禁阻断（Fail-Closed）'
      }});
    }}
  }} else {{
    if (STATE.profile) {{
      chips.push({{ step: 1, text: `✓ 起点：脱敏队列 ${{STATE.profile.filename || '队列'}} (${{STATE.profile.row_count}} 例)` }});
    }} else if (STATE.pico) {{
      chips.push({{ step: 1, text: '✓ 起点：研究想法 · 模拟预演' }});
    }}
    if (STATE.selectedRct) {{
      const aligned = STATE.selectedRct.overall_alignment_status === 'protocol_aligned' ? '五维一致' : '已确认偏离';
      chips.push({{ step: 2, text: `✓ 对标：${{STATE.selectedRct.nct_id}} · ${{aligned}}` }});
    }}
    if (STATE.selectedRct) {{
      const tl = currentTimeline();
      const err = timelineWindowError(tl);
      chips.push({{ step: 3, text: err ? '时间轴配置无效，请修正地标与随访窗' : (`✓ 时间轴：t₀=0d → 随访 ${{tl.horizon}}d` + (tl.landmark > 0 ? ` · 地标 ${{tl.landmark}}d` : '')) }});
    }}
  }}
  host.innerHTML = chips.map(chip => `<button type="button" class="summary-chip" onclick="goStep(${{chip.step}})">${{escHtml(chip.text)}} <span style="font-weight:600">[修改]</span></button>`).join('');
}}

function horizonsListId() {{
  return STATE.mode === 'simulated_cohort' ? 'sim-horizons' : 'map-horizons';
}}

function parseHorizonList(text) {{
  return String(text || '').split(',').map(part => Number(String(part).trim())).filter(n => Number.isFinite(n));
}}

function currentTimeline() {{
  const landmark = Number(document.getElementById('timeline-landmark') && document.getElementById('timeline-landmark').value);
  const horizon = Number(document.getElementById('timeline-horizon') && document.getElementById('timeline-horizon').value);
  const listEl = document.getElementById(horizonsListId());
  const listed = parseHorizonList(listEl && listEl.value);
  const horizons = listed.length ? listed : (Number.isFinite(horizon) ? [horizon] : []);
  return {{ landmark, horizon, horizons }};
}}

function timelineWindowError(tl) {{
  const landmark = tl ? tl.landmark : NaN;
  const horizons = (tl && tl.horizons) || [];
  if (!Number.isFinite(landmark) || landmark < 0) return '地标时间必须是大于等于 0 的有限天数。';
  if (!horizons.length || horizons.some(h => !Number.isFinite(h) || h <= 0)) return '随访 horizon 必须是大于 0 的有限天数。';
  if (landmark >= Math.min(...horizons)) return '地标时间必须小于最短评估时点（landmark < horizon）。';
  return '';
}}

let timelineSyncing = false;
function syncTimelineHorizonIntoList() {{
  if (timelineSyncing) return;
  const horizon = Number(document.getElementById('timeline-horizon').value);
  const el = document.getElementById(horizonsListId());
  if (!el || !Number.isFinite(horizon)) return;
  timelineSyncing = true;
  try {{
    const nums = parseHorizonList(el.value);
    if (!nums.length) {{
      el.value = String(horizon);
      return;
    }}
    const max = Math.max(...nums);
    el.value = nums.map(n => (n === max ? horizon : n)).join(', ');
  }} finally {{
    timelineSyncing = false;
  }}
}}

function syncListIntoTimelineHorizon() {{
  if (timelineSyncing) return;
  const el = document.getElementById(horizonsListId());
  const box = document.getElementById('timeline-horizon');
  if (!el || !box) return;
  const nums = parseHorizonList(el.value).filter(n => n > 0);
  if (!nums.length) return;
  timelineSyncing = true;
  try {{
    box.value = String(Math.max(...nums));
  }} finally {{
    timelineSyncing = false;
  }}
}}

function onStep3ConfigChanged(event) {{
  const id = event && event.target ? event.target.id : '';
  if (id.startsWith('ccw-')) {{
    onCcwStep3Changed(event);
    return;
  }}
  if (id === 'timeline-horizon') syncTimelineHorizonIntoList();
  if (id === 'map-horizons' || id === 'sim-horizons') syncListIntoTimelineHorizon();
  renderStudyTimeline();
}}

function renderStudyTimeline() {{
  const svg = document.getElementById('study-timeline-svg');
  if (!svg) return;
  const tl = currentTimeline();
  const err = timelineWindowError(tl);
  const errBox = document.getElementById('timeline-window-error');
  if (errBox) {{
    errBox.textContent = err || '';
    errBox.classList.toggle('hidden', !err);
  }}
  if (err || !Number.isFinite(tl.horizon) || tl.horizon <= 0) {{
    svg.innerHTML = `<text x="36" y="48" font-size="13" fill="#991b1b">${{escHtml(err || '时间轴无效')}}</text>`;
    return;
  }}
  const landmark = tl.landmark;
  const horizon = tl.horizon;
  const covariateW = 90;
  const total = covariateW + horizon;
  const x = (day) => 36 + 680 * (day / total);
  const x0 = x(covariateW);
  const xL = x(covariateW + landmark);
  const xT = x(covariateW + horizon);
  const showLandmark = landmark > 0;
  svg.innerHTML = `
    <line x1="36" y1="48" x2="724" y2="48" stroke="#94a3b8" stroke-width="3"/>
    <rect x="36" y="36" width="${{Math.max(8, x0 - 36)}}" height="24" fill="#e2e8f0"/>
    <rect x="${{x0}}" y="34" width="${{Math.max(8, xT - x0)}}" height="28" fill="#ccfbf1"/>
    ${{showLandmark ? `<rect x="${{x0}}" y="34" width="${{Math.max(6, xL - x0)}}" height="28" fill="#fde68a"/>` : ''}}
    <circle cx="${{x0}}" cy="48" r="7" fill="#0f766e"/>
    <text x="40" y="24" font-size="12" fill="#334155">基线协变量窗</text>
    <text x="${{x0 - 18}}" y="78" font-size="12" fill="#0f766e">t₀</text>
    ${{showLandmark ? `<text x="${{(x0 + xL) / 2}}" y="24" font-size="12" fill="#92400e">地标窗</text>` : ''}}
    <text x="${{Math.min(620, (xL + xT) / 2)}}" y="24" font-size="12" fill="#115e59">结局随访窗</text>
    <text x="690" y="78" font-size="12" fill="#334155">τ</text>
  `;
}}

function applyNamedIdea(kind) {{
  const box = document.getElementById('idea-input-box');
  if (kind === 'sglt2' && BOOT.ideas[0]) box.value = BOOT.ideas[0].idea_text;
  if (kind === 'egfr') box.value = 'EGFR 突变晚期非小细胞肺癌一线，比较奥希替尼（Osimertinib）与吉非替尼或厄洛替尼（Gefitinib or Erlotinib）的无进展生存和总生存，非肿瘤死亡作为竞争事件。';
  renderPicoPreview(box.value);
}}

function renderPicoPreview(text) {{
  const host = document.getElementById('pico-preview-chips');
  if (!host) return;
  const raw = text || '';
  const tags = [
    ['P', /心衰|肺癌|糖尿病|EGFR|NSCLC|房颤|肾病/.test(raw) ? '人群已识别' : '人群'],
    ['I', /达格列净|奥希替尼|Dapagliflozin|Osimertinib|帕博利珠/.test(raw) ? '试验臂已识别' : '试验臂'],
    ['C', /西格列汀|吉非替尼|Sitagliptin|Gefitinib|化疗|华法林/.test(raw) ? '对照臂已识别' : '对照臂'],
    ['O', /死亡|生存|MACE|住院|进展/.test(raw) ? '终点已识别' : '终点'],
    ['T', /个月|年|随访/.test(raw) ? '随访已识别' : '随访窗'],
  ];
  host.innerHTML = tags.map(([k, label]) => `<span class="pico-pill pico-pill-ok">${{k}} ${{escHtml(label)}}</span>`).join('');
}}

function selectMode(mode) {{
  invalidateDownstream(4);
  STATE.mode = mode;
  if (mode !== 'simulated_cohort') {{
    STATE.simDesignMode = 'static';
    setStep4Locked(false);
  }}
  document.getElementById('card-mode-user').className = 'entry-card' + (mode === 'user_cohort' ? ' selected-user' : '');
  document.getElementById('card-mode-sim').className = 'entry-card' + (mode === 'simulated_cohort' ? ' selected-sim' : '');
  document.getElementById('subpanel-user').classList.toggle('hidden', mode !== 'user_cohort');
  document.getElementById('subpanel-sim').classList.toggle('hidden', mode !== 'simulated_cohort');
  syncCcwPanelsVisibility();
}}

function escHtml(s) {{
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function safeRecordHref(url) {{
  const text = String(url ?? '').trim();
  if (text.startsWith('https://') || text.startsWith('http://')) return text;
  return '#';
}}

function initBootCards() {{
  const sc = document.getElementById('sample-cards-container');
  sc.innerHTML = BOOT.samples.map(s => `
    <div class="sample-card">
      <strong style="color:var(--accent)">${{escHtml(s.title_zh)}}</strong>
      <p style="font-size:.84rem;color:var(--muted);margin:6px 0 12px">${{escHtml(s.subtitle_zh)}}</p>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button type="button" style="padding:8px 13px;font-size:.86rem" onclick="loadSampleCohort('${{escHtml(s.sample_id)}}')">⚡ 一键载入样表并画像</button>
        <a class="secondary-link" style="padding:7px 11px;font-size:.84rem" href="/api/samples/${{escHtml(s.sample_id)}}/download">⬇ 下载原始 CSV 样表</a>
      </div>
    </div>
  `).join('');

  const ic = document.getElementById('idea-presets-container');
  ic.innerHTML = BOOT.ideas.map((item, idx) => `
    <button type="button" class="preset-chip" onclick="pickIdeaPreset(${{idx}})">
      <span style="display:block;font-size:.75rem;color:#6d28d9">${{escHtml(item.domain_zh)}}</span>
      ${{escHtml(item.title_zh)}}
    </button>
  `).join('');

  const dz = document.getElementById('dropzone');
  const fi = document.getElementById('cohort-file-input');
  dz.addEventListener('dragover', e => {{ e.preventDefault(); dz.classList.add('dragover'); }});
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', e => {{
    e.preventDefault(); dz.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadCohortFile(e.dataTransfer.files[0]);
  }});
  fi.addEventListener('change', () => {{ if (fi.files && fi.files[0]) uploadCohortFile(fi.files[0]); }});
  const ideaBox = document.getElementById('idea-input-box');
  if (ideaBox) {{
    ideaBox.addEventListener('input', () => renderPicoPreview(ideaBox.value));
    renderPicoPreview(ideaBox.value);
  }}
  const step3Panel = document.getElementById('panel-step-3');
  if (step3Panel) {{
    step3Panel.addEventListener('change', (event) => {{ onStep3ConfigChanged(event); invalidateDownstream(4); }});
    step3Panel.addEventListener('input', (event) => {{ onStep3ConfigChanged(event); invalidateDownstream(4); }});
  }}
  renderStudyTimeline();
  renderCcwGraceWindowSvg();
}}

function pickIdeaPreset(idx) {{
  const item = BOOT.ideas[idx];
  if (item) document.getElementById('idea-input-box').value = item.idea_text;
}}

function updateSessionBar() {{
  const bar = document.getElementById('session-bar');
  const lbl = document.getElementById('session-label');
  if (STATE.sessionId && STATE.profile) {{
    bar.classList.remove('hidden');
    lbl.textContent = `当前隔离会话：${{STATE.profile.filename}} (${{STATE.profile.row_count}} 行)`;
  }} else {{
    bar.classList.add('hidden');
  }}
}}

async function wipeCurrentSession() {{
  invalidateDownstream(4);
  if (!STATE.sessionId) return;
  const resp = await fetch('/api/sessions/' + STATE.sessionId, {{ method: 'DELETE' }});
  const data = await resp.json();
  STATE.sessionId = null; STATE.profile = null; STATE.interpretation = null;
  document.getElementById('profile-result-box').classList.add('hidden');
  document.getElementById('profile-result-box').innerHTML = '';
  updateSessionBar();
  goStep(1);
  alert(`已物理清除会话上传与派生文件（共删除 ${{data.purged_files || 0}} 个文件）。`);
}}

async function loadSampleCohort(sampleId) {{
  showError('');
  const note = BOOT.synthetic_instance_only ? '' : document.getElementById('user-domain-note').value;
  const resp = await fetch('/api/sessions/upload', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ sample_id: sampleId, user_note: note, session_id: STATE.sessionId }})
  }});
  const data = await resp.json();
  if (!resp.ok) {{ showError(data.error || '载入样表失败'); return; }}
  onCohortProfileLoaded(data);
}}

async function uploadCohortFile(file) {{
  showError('');
  const fd = new FormData();
  fd.append('file', file);
  fd.append('user_note', document.getElementById('user-domain-note').value || '');
  if (STATE.sessionId) fd.append('session_id', STATE.sessionId);
  const resp = await fetch('/api/sessions/upload', {{ method: 'POST', body: fd }});
  const data = await resp.json();
  if (!resp.ok) {{ showError(data.error || '上传解析失败'); return; }}
  onCohortProfileLoaded(data);
}}

function onCohortProfileLoaded(data) {{
  invalidateDownstream(4);
  STATE.sessionId = data.session_id;
  STATE.profile = data.profile;
  STATE.interpretation = data.interpretation;
  STATE.defaultMapping = data.default_mapping;
  updateSessionBar();

  const p = data.profile;
  const trtHtml = (p.candidate_treatment_columns || []).slice(0, 2).map(tc =>
    `<div><strong><code>${{escHtml(tc.column)}}</code></strong>：${{(tc.categories||[]).map(c => `${{escHtml(c.value)}} (${{c.count}}例)`).join(' vs ')}}</div>`
  ).join('') || '<div>请在下一步手动指定分组列</div>';

  const timeHtml = (p.candidate_time_columns || []).slice(0, 2).map(tc =>
    `<div><strong><code>${{escHtml(tc.column)}}</code></strong>（推断单位：${{escHtml(tc.inferred_unit)}}）：中位数 ${{tc.median}}，四分位 [${{tc.p25}}, ${{tc.p75}}]，范围 ${{tc.min}}–${{tc.max}}</div>`
  ).join('') || '<div>请在下一步指定随访时间列</div>';

  const outHtml = (p.candidate_outcome_columns || []).slice(0, 2).map(oc =>
    `<div><strong><code>${{escHtml(oc.column)}}</code></strong>：${{(oc.categories||[]).map(c => `${{escHtml(c.value)}} (${{c.count}}例)`).join(' · ')}}</div>`
  ).join('') || '<div>请在下一步指定结局列</div>';

  const covRows = (p.columns || []).map(c => {{
    let summary = '主键标识列（已自动脱敏屏蔽，绝不外发）';
    if (c.inferred_role !== 'identifier') {{
      if (c.numeric_summary) {{
        summary = `均值 ${{c.numeric_summary.mean}} ± ${{c.numeric_summary.sd}}，中位数 ${{c.numeric_summary.median}} [${{c.numeric_summary.min}}, ${{c.numeric_summary.max}}]`;
      }} else if (c.top_categories && c.top_categories.length) {{
        summary = c.top_categories.slice(0, 4).map(x => `${{escHtml(x.value)}} (${{(x.rate*100).toFixed(1)}}%)`).join('，');
      }} else {{
        summary = `去重取值 ${{c.n_unique}} 种`;
      }}
    }}
    return `<tr><td><code>${{escHtml(c.name)}}</code></td><td>${{escHtml(c.inferred_role)}}</td><td>${{(c.missing_rate*100).toFixed(1)}}%</td><td>${{summary}}</td></tr>`;
  }}).join('');

  const box = document.getElementById('profile-result-box');
  box.classList.remove('hidden');
  box.innerHTML = `
    <fieldset style="border-color:#0f766e;background:#f0fdfa">
      <legend>自动隐私安全数据画像（Data Profiling · 0 行个体记录外发）</legend>
      <div class="metric-pills">
        <span class="metric-pill">样本量 N ${{p.row_count}}</span>
        <span class="metric-pill">字段数 ${{p.column_count}}</span>
        <span class="metric-pill">编码 UTF-8 / GB18030</span>
      </div>
      ${{(data.missing_clinical_semantics || []).length ? `<div class="notice"><strong>临床语义待确认</strong>${{(data.missing_clinical_semantics || []).map(item => `<label class="cov-item"><input type="checkbox" style="width:auto" onchange="invalidateDownstream(4)"> ${{escHtml(item.question_zh || item.field || item.column || '字段')}}</label>`).join('')}}</div>` : ''}}
      <p><strong>临床领域与干预线索识别：</strong>${{escHtml(data.interpretation.domain_summary_zh)}}（推荐检索词：<code>${{escHtml(data.interpretation.search_query_en)}}</code>）</p>
      <div class="field-grid" style="margin:12px 0">
        <div class="sample-card"><strong>候选暴露/治疗分组列</strong>${{trtHtml}}</div>
        <div class="sample-card"><strong>候选随访时间列</strong>${{timeHtml}}</div>
        <div class="sample-card"><strong>候选结局状态列</strong>${{outHtml}}</div>
      </div>
      <details><summary>展开查看全部 ${{p.column_count}} 个字段的基线统计汇总与缺失率表</summary>
        <div class="scroll"><table><thead><tr><th>字段名</th><th>自动推断角色</th><th>缺失率</th><th>分布汇总（均值±SD / 分类占比）</th></tr></thead><tbody>${{covRows}}</tbody></table></div>
      </details>
      <div class="actions">
        <button type="button" onclick="searchRCTsFromProfile()">下一步：检索对标 RCT →</button>
      </div>
    </fieldset>
  `;
}}

async function searchRCTsFromProfile() {{
  if (!STATE.interpretation) return;
  const note = document.getElementById('user-domain-note').value;
  if (note && STATE.sessionId) {{
    const nr = await fetch(`/api/sessions/${{STATE.sessionId}}/note`, {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify({{ user_note: note }})
    }});
    if (nr.ok) STATE.interpretation = (await nr.json()).interpretation;
  }}
  document.getElementById('rct-query-input').value = STATE.interpretation.search_query_en || '';
  document.getElementById('rct-cond-input').value = STATE.interpretation.condition_query_en || '';
  document.getElementById('rct-intr-input').value = STATE.interpretation.intervention_query_en || '';
  document.getElementById('rct-comp-input').value = STATE.interpretation.comparator_query_en || '';
  document.getElementById('rct-out-input').value = STATE.interpretation.outcome_query_en || '';
  goStep(2);
  await executeRCTSearch(
    STATE.interpretation.condition_query_en || '',
    STATE.interpretation.intervention_query_en || '',
    STATE.interpretation.comparator_query_en || '',
    STATE.interpretation.outcome_query_en || ''
  );
}}

async function parseIdeaAndSearchRCTs() {{
  showError('');
  invalidateDownstream(4);
  const ideaText = document.getElementById('idea-input-box').value;
  const resp = await fetch('/api/idea/parse', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ idea_text: ideaText }})
  }});
  const data = await resp.json();
  if (!resp.ok) {{ showError(data.error || '解析研究想法失败'); return; }}
  STATE.pico = data.pico;
  const pbox = document.getElementById('pico-result-box');
  pbox.classList.remove('hidden');
  pbox.innerHTML = `
    <fieldset style="border-color:#6d28d9;background:#faf5ff">
      <legend>已提取结构化 PICO 要素</legend>
      <ul>
        <li><strong>目标人群 (P)：</strong>${{escHtml(STATE.pico.population)}}</li>
        <li><strong>试验干预 (I)：</strong>${{escHtml(STATE.pico.intervention)}}</li>
        <li><strong>对照策略 (C)：</strong>${{escHtml(STATE.pico.comparator)}}</li>
        <li><strong>主要终点 (O)：</strong>${{escHtml(STATE.pico.primary_outcome)}}</li>
        <li><strong>潜在竞争风险：</strong>${{escHtml(STATE.pico.competing_event)}}</li>
      </ul>
    </fieldset>
  `;
  document.getElementById('rct-query-input').value = STATE.pico.search_query_en || '';
  document.getElementById('rct-cond-input').value = STATE.pico.condition_query_en || '';
  document.getElementById('rct-intr-input').value = STATE.pico.intervention_query_en || '';
  document.getElementById('rct-comp-input').value = STATE.pico.comparator_query_en || '';
  document.getElementById('rct-out-input').value = STATE.pico.primary_outcome || '';
  goStep(2);
  await executeRCTSearch(
    STATE.pico.condition_query_en || '',
    STATE.pico.intervention_query_en || '',
    STATE.pico.comparator_query_en || '',
    STATE.pico.primary_outcome || ''
  );
}}

function needsRctConfirmation(cand) {{
  if (!cand) return false;
  if (cand.overall_alignment_status) return cand.overall_alignment_status !== 'protocol_aligned';
  return Boolean(cand.requires_protocol_confirmation || cand.requires_mismatch_confirmation);
}}

function onSelectRCTRadio(idx) {{
  invalidateDownstream(4);
  STATE.selectedRctIdx = idx;
  STATE.confirmArmMismatch = false;
  const cb = document.getElementById('confirm-arm-mismatch-checkbox');
  if (cb) cb.checked = false;
  document.querySelectorAll('#rct-cards-list .rct-card').forEach((el, i) => {{
    el.classList.toggle('selected', i === idx);
  }});
  const cand = STATE.rctCandidates[idx];
  const box = document.getElementById('rct-mismatch-confirm-box');
  const detailEl = document.getElementById('rct-mismatch-detail-text');
  if (cand && needsRctConfirmation(cand)) {{
    box.classList.remove('hidden');
    const divTxt = (cand.diverged_dimensions && cand.diverged_dimensions.length)
      ? cand.diverged_dimensions.join('；')
      : `当前研究对照：${{cand.expected_arms_summary || '—'}} ｜ 该试验实际分组：${{cand.trial_arms_summary || '—'}}`;
    detailEl.textContent = divTxt;
  }} else {{
    box.classList.add('hidden');
    detailEl.textContent = '';
  }}
}}

function onToggleMismatchConfirm(checked) {{
  STATE.confirmArmMismatch = Boolean(checked);
  invalidateDownstream(4);
}}

async function executeRCTSearch(cond='', intr='', comp='', out='') {{
  showError('');
  const q = document.getElementById('rct-query-input').value;
  const condBox = document.getElementById('rct-cond-input').value.trim();
  const intrBox = document.getElementById('rct-intr-input').value.trim();
  const compBox = document.getElementById('rct-comp-input').value.trim();
  const outBox = document.getElementById('rct-out-input').value.trim();
  const ctx = STATE.mode === 'user_cohort' ? (STATE.interpretation || {{}}) : (STATE.pico || {{}});
  const effCond = condBox || cond || ctx.condition_query_en || '';
  const effIntr = intrBox || intr || ctx.intervention_query_en || '';
  const effComp = compBox || comp || ctx.comparator_query_en || '';
  const effOut = outBox || out || ctx.outcome_query_en || ctx.primary_outcome || '';
  const listEl = document.getElementById('rct-cards-list');
  listEl.innerHTML = '<p>正在检索 ClinicalTrials.gov 公开注册随机对照试验并执行四维 PICO-T 对齐核验…</p>';
  const resp = await fetch('/api/rcts/search', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{
      query: q,
      condition: effCond,
      intervention: effIntr,
      comparator: effComp,
      outcome: effOut,
      session_id: STATE.sessionId || '',
      project_mode: STATE.mode,
      context_summary: ctx
    }})
  }});
  const data = await resp.json();
  if (!resp.ok) {{ listEl.innerHTML = ''; showError(data.error || '检索失败'); return; }}
  STATE.rctCandidates = data.candidates || [];
  STATE.confirmArmMismatch = false;
  const cb = document.getElementById('confirm-arm-mismatch-checkbox');
  if (cb) cb.checked = false;
  document.getElementById('rct-mismatch-confirm-box').classList.add('hidden');

  // Auto-preselect #1 ONLY when full 4D PICO-T `overall_alignment_status === 'protocol_aligned'` holds!
  const firstCand = STATE.rctCandidates[0];
  const allowPreselect = Boolean(firstCand && firstCand.overall_alignment_status === 'protocol_aligned');
  STATE.selectedRctIdx = allowPreselect ? 0 : -1;

  const isFallback = data.source === 'offline_curated_catalog_fallback';
  document.getElementById('rct-source-banner').innerHTML = `
    <span class="tag ${{isFallback ? 'tag-fallback' : 'tag-score'}}">${{escHtml(data.source_label_zh || data.source)}}</span>
    <span style="font-size:.85rem;color:var(--muted);margin-left:8px">检索词：<code>${{escHtml(data.query_used)}}</code> · 共返回 ${{STATE.rctCandidates.length}} 项候选目标 RCT</span>
  `;
  listEl.innerHTML = STATE.rctCandidates.map((c, idx) => {{
    const po = (c.primary_outcomes && c.primary_outcomes[0]) || {{ measure: '—', timeFrame: '—' }};
    const reasons = (c.match_reasons || []).map(r => `<li>${{escHtml(r)}}</li>`).join('');
    const elig = ((c.eligibility_summary && c.eligibility_summary.highlights) || []).slice(0, 3).map(h => `<li>${{escHtml(h)}}</li>`).join('');
    const overallSt = c.overall_alignment_status || 'protocol_aligned';
    const rawSc = typeof c.match_score === 'number' ? c.match_score : 0.5;
    const pct = c.match_score_pct != null ? c.match_score_pct : Math.round(rawSc <= 1 ? rawSc * 100 : rawSc);

    let alignCls = 'tag-align-exact';
    let scoreCls = 'tag-score';
    let alignText = c.overall_alignment_label || '四维方案一致 · 推荐对标';
    if (overallSt === 'non_efficacy_excluded') {{
      alignCls = 'tag-align-mismatch';
      scoreCls = 'tag-score-mismatch';
      alignText = c.overall_alignment_label || '健康受试者/药代试验 · 不可直接对标';
    }} else if (overallSt === 'partial_protocol_reference') {{
      alignCls = 'tag-align-class';
      scoreCls = 'tag-score-warn';
      alignText = c.overall_alignment_label || '双臂一致但人群/终点偏离 · 仅供参考';
    }} else if (overallSt === 'arm_mismatch_reference') {{
      const st = c.arm_alignment_status || 'single_arm_or_comparator_mismatch';
      alignCls = st === 'class_dual_arm' ? 'tag-align-class' : 'tag-align-mismatch';
      scoreCls = st === 'class_dual_arm' ? 'tag-score-warn' : 'tag-score-mismatch';
      alignText = c.overall_alignment_label || c.arm_alignment_label || '对照不一致 · 仅供参考';
    }}

    const da = c.dimension_audit || {{}};
    const toneOf = (d) => !d ? 'pico-pill-warn' : (d.tone === 'ok' ? 'pico-pill-ok' : (d.tone === 'warn' ? 'pico-pill-warn' : 'pico-pill-bad'));
    const markOf = (d) => !d ? '⚠ 待核' : (d.tone === 'ok' ? '✓ 一致' : (d.tone === 'warn' ? '⚠ 偏离' : '✕ 错配'));
    const matrix = [
      ['人群 P', da.population],
      ['试验臂 I', da.arms],
      ['对照臂 C', da.arms],
      ['主终点 O', da.outcome],
      ['随访窗 T', da.followup],
    ];
    const pillsHtml = matrix.map(([label, d]) => `<span class="pico-pill ${{toneOf(d)}}" title="${{escHtml((d && d.detail_zh) || '')}}">${{label}} ${{markOf(d)}}</span>`).join('');

    const isChecked = idx === STATE.selectedRctIdx;
    const reqConfirm = needsRctConfirmation(c);
    const mismatchBanner = reqConfirm
      ? `<div style="background:#fffbeb;border-left:4px solid #d97706;padding:8px 12px;margin:8px 0;font-size:.86rem;color:#92400e">
           <strong>当前研究对照：</strong>${{escHtml(c.expected_arms_summary || '—')}} &nbsp;|&nbsp;
           <strong>该试验分组：</strong>${{escHtml(c.trial_arms_summary || '—')}}<br>
           <span>${{escHtml(((c.diverged_dimensions || []).join('；')) || c.arm_alignment_detail || '')}}</span>
         </div>`
      : '';

    return `
      <div class="rct-card ${{isChecked ? 'selected' : ''}}">
        <div class="rct-meta">
          <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;font-weight:700">
            <input type="radio" name="target_rct_choice" value="${{idx}}" ${{isChecked ? 'checked' : ''}} style="width:auto" onchange="onSelectRCTRadio(${{idx}})">
            <span>选择</span>
          </label>
          <a href="${{escHtml(safeRecordHref(c.record_url))}}" target="_blank" rel="noopener"><strong>${{escHtml(c.nct_id)}} ↗</strong></a>
          <span class="tag ${{alignCls}}">${{escHtml(alignText)}}</span>
          <span class="score-ring" style="--p:${{Math.max(0, Math.min(100, pct))}}"><span>${{pct}}</span></span>
          <span class="tag ${{scoreCls}}">匹配度 ${{pct}}%</span>
          <span class="tag">${{escHtml((c.phases || []).join('/'))}}</span>
          <span class="tag">${{escHtml(c.overall_status)}}</span>
          ${{c.enrollment_count ? `<span class="tag">入组规模 N=${{c.enrollment_count}}</span>` : ''}}
        </div>
        <h3 style="margin:6px 0 8px">${{escHtml(c.brief_title)}}</h3>
        <div class="pico-pills" data-picot-matrix="1">${{pillsHtml}}</div>
        <p style="margin:4px 0;font-size:.9rem"><strong>I</strong> ${{escHtml((c.experimental_arms||[]).join('；'))}} · <strong>C</strong> ${{escHtml((c.comparator_arms||[]).join('；'))}}</p>
        ${{mismatchBanner}}
        ${{c.effective_score_cap != null && reqConfirm ? `<span class="metric-pill">评分上限 ≤${{Math.round(Number(c.effective_score_cap) * 100)}}%</span>` : ''}}
        <details><summary>终点、纳排与匹配说明</summary>
          <p>${{escHtml(po.measure)}} · ${{escHtml(po.timeFrame)}}</p>
          ${{elig ? `<ul>${{elig}}</ul>` : ''}}
          <ul>${{reasons}}</ul>
        </details>
        <button type="button" class="${{reqConfirm ? 'secondary' : ''}}" onclick="chooseTargetRCT(${{idx}})">${{reqConfirm ? '设为局部参考框架（需勾选下方偏离知情确认）' : `选定 ${{escHtml(c.nct_id)}} 作为对标目标试验 →`}}</button>
      </div>
    `;
  }}).join('');
}}

async function confirmSelectedTargetRCT() {{
  if (STATE.selectedRctIdx < 0 || !STATE.rctCandidates[STATE.selectedRctIdx]) {{
    showError('请先在上方候选列表中点选一项随机对照试验（若候选存在人群、主要终点、设计或双臂偏离，需手动点选并勾选下方知情确认框）。');
    return;
  }}
  await chooseTargetRCT(STATE.selectedRctIdx);
}}

async function chooseTargetRCT(idx) {{
  const rct = STATE.rctCandidates[idx];
  if (!rct) return;
  invalidateDownstream(4);
  if (STATE.selectedRctIdx !== idx) {{
    onSelectRCTRadio(idx);
  }}
  if (needsRctConfirmation(rct) && !STATE.confirmArmMismatch) {{
    showError(`所选试验 ${{rct.nct_id}} 与当前研究存在方案偏离（${{rct.overall_alignment_label || rct.arm_alignment_label || rct.overall_alignment_status}}）。若仅将其作为局部方案参考框架，请先勾选列表下方的「我已知晓该试验在干预对照、目标人群、主要终点或随访窗上与当前研究存在偏离…」确认框后再继续。`);
    return;
  }}
  const condOvr = document.getElementById('rct-cond-input').value.trim();
  const intrOvr = document.getElementById('rct-intr-input').value.trim();
  const compOvr = document.getElementById('rct-comp-input').value.trim();
  const outOvr = document.getElementById('rct-out-input').value.trim();
  document.getElementById('step3-cond-hidden').value = condOvr;
  document.getElementById('step3-intr-hidden').value = intrOvr;
  document.getElementById('step3-comp-hidden').value = compOvr;
  document.getElementById('step3-out-hidden').value = outOvr;
  const resp = await fetch('/api/rcts/draft', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{
      project_mode: STATE.mode,
      session_id: STATE.sessionId,
      target_rct: rct,
      pico: STATE.pico,
      condition: condOvr,
      intervention: intrOvr,
      comparator: compOvr,
      outcome: outOvr,
      confirm_arm_mismatch: STATE.confirmArmMismatch,
      confirm_protocol_mismatch: STATE.confirmArmMismatch
    }})
  }});
  const data = await resp.json();
  if (!resp.ok) {{ showError(data.error || '生成方案草稿失败'); return; }}
  STATE.selectedRct = data.target_rct || rct;

  const activeRct = STATE.selectedRct;
  const combinedWarn = activeRct.arm_alignment_warning || activeRct.protocol_alignment_warning || '';
  const warnTitle = activeRct.arm_alignment_warning ? '⚠️ 对照不一致参考声明：' : '⚠️ 四维 PICO-T 方案偏离参考声明：';
  const warnHtml = combinedWarn
    ? `<div class="notice arm-mismatch-callout protocol-mismatch-callout" style="background:#fffbeb;border-left-color:#d97706;color:#92400e"><strong>${{warnTitle}}</strong>${{escHtml(combinedWarn)}}</div>`
    : '';
  document.getElementById('selected-rct-summary').innerHTML = `
    <div class="notice" style="background:#eef6f4;border-left-color:var(--accent)">
      <strong>${{combinedWarn ? '当前局部参考框架 RCT：' : '当前四维对标目标 RCT：'}}</strong><a href="${{escHtml(safeRecordHref(activeRct.record_url))}}" target="_blank" rel="noopener">${{escHtml(activeRct.nct_id)}} ↗</a> — ${{escHtml(activeRct.brief_title)}}
    </div>
    ${{warnHtml}}
  `;

  if (STATE.mode === 'user_cohort') {{
    STATE.simDesignMode = 'static';
    document.getElementById('step3-user-mapping').classList.remove('hidden');
    document.getElementById('step3-sim-config').classList.add('hidden');
    populateUserMappingForm(data.mapping);
  }} else {{
    STATE.simDesignMode = 'static';
    document.getElementById('step3-user-mapping').classList.add('hidden');
    document.getElementById('step3-sim-config').classList.remove('hidden');
    populateSimConfigForm(data.protocol, rct);
  }}
  syncCcwPanelsVisibility();
  syncListIntoTimelineHorizon();
  renderStudyTimeline();
  goStep(3);
}}

function populateUserMappingForm(mapping) {{
  const cols = (STATE.profile && STATE.profile.columns) || [];
  const trtSel = document.getElementById('map-trt-col');
  const timeSel = document.getElementById('map-time-col');
  const outSel = document.getElementById('map-out-col');

  trtSel.innerHTML = cols.filter(c => c.top_categories && c.top_categories.length >= 2).map(c =>
    `<option value="${{escHtml(c.name)}}" ${{c.name === mapping.treatment_column ? 'selected' : ''}}>${{escHtml(c.name)}} (${{c.n_unique}} 类)</option>`
  ).join('');
  timeSel.innerHTML = cols.filter(c => c.dtype_kind === 'numeric').map(c =>
    `<option value="${{escHtml(c.name)}}" ${{c.name === mapping.time_column ? 'selected' : ''}}>${{escHtml(c.name)}}</option>`
  ).join('');
  outSel.innerHTML = cols.filter(c => c.top_categories && c.top_categories.length >= 2).map(c =>
    `<option value="${{escHtml(c.name)}}" ${{c.name === mapping.outcome_column ? 'selected' : ''}}>${{escHtml(c.name)}} (${{c.n_unique}} 类)</option>`
  ).join('');

  document.getElementById('map-time-unit').value = mapping.time_unit || 'days';
  document.getElementById('map-study-title').value = mapping.study_title || '';
  document.getElementById('map-horizons').value = (mapping.horizon_days || [90, 180, 365]).join(', ');
  document.getElementById('map-admin-end').value = mapping.administrative_end_day || 540;
  document.getElementById('map-weight-method').value = mapping.weight_method || 'overlap';

  onTrtColChange(mapping.comparator_value, mapping.active_value);
  onOutColChange(mapping.primary_event_values, mapping.competing_event_values, mapping.censor_values);
  renderCovariateCheckboxes(mapping.covariate_columns || []);

  const eb = document.getElementById('eligibility-builder-rows');
  eb.innerHTML = '';
  (mapping.eligibility_criteria || []).forEach(crit => addEligibilityRow(crit));
}}

function onTrtColChange(prefComp, prefAct) {{
  const colName = document.getElementById('map-trt-col').value;
  const colObj = ((STATE.profile && STATE.profile.columns) || []).find(c => c.name === colName);
  const cats = (colObj && colObj.top_categories) || [];
  const compSel = document.getElementById('map-comp-val');
  const actSel = document.getElementById('map-act-val');
  const defComp = prefComp || (cats[0] && cats[0].value) || '';
  const defAct = prefAct || (cats[1] && cats[1].value) || defComp;
  compSel.innerHTML = cats.map(c => `<option value="${{escHtml(c.value)}}" ${{c.value === defComp ? 'selected' : ''}}>${{escHtml(c.value)}} (${{c.count}} 例)</option>`).join('');
  actSel.innerHTML = cats.map(c => `<option value="${{escHtml(c.value)}}" ${{c.value === defAct ? 'selected' : ''}}>${{escHtml(c.value)}} (${{c.count}} 例)</option>`).join('');
  renderCovariateCheckboxes(getSelectedCovariates());
}}

function onOutColChange(primList, compList, censList) {{
  const colName = document.getElementById('map-out-col').value;
  const colObj = ((STATE.profile && STATE.profile.columns) || []).find(c => c.name === colName);
  const cats = (colObj && colObj.top_categories) || [];
  const box = document.getElementById('outcome-values-mapper');
  box.innerHTML = `<div class="outcome-chip-row" style="font-weight:700;background:#eef2f6"><div>原始结局列取值（例数）</div><div>主要结局事件 (1)</div><div>竞争风险事件 (2)</div><div>删失 / 存活 (0)</div></div>` +
    cats.map((c, idx) => {{
      const v = c.value;
      let role = '0';
      if (Array.isArray(primList) && primList.includes(v)) role = '1';
      else if (Array.isArray(compList) && compList.includes(v)) role = '2';
      else if (!primList && idx === 0) role = '1';
      return `
        <div class="outcome-chip-row" data-out-val="${{escHtml(v)}}">
          <div><code>${{escHtml(v)}}</code> <small style="color:var(--muted)">(${{c.count}} 例)</small></div>
          <label><input type="radio" name="out_role_${{idx}}" value="1" ${{role==='1'?'checked':''}} style="width:auto"> 主要事件 (1)</label>
          <label><input type="radio" name="out_role_${{idx}}" value="2" ${{role==='2'?'checked':''}} style="width:auto"> 竞争事件 (2)</label>
          <label><input type="radio" name="out_role_${{idx}}" value="0" ${{role==='0'?'checked':''}} style="width:auto"> 删失/存活 (0)</label>
        </div>
      `;
    }}).join('');
  renderCovariateCheckboxes(getSelectedCovariates());
}}

function getSelectedCovariates() {{
  return Array.from(document.querySelectorAll('.cov-check:checked')).map(el => el.value);
}}

function renderCovariateCheckboxes(selectedNames) {{
  const trtCol = document.getElementById('map-trt-col').value;
  const timeCol = document.getElementById('map-time-col').value;
  const outCol = document.getElementById('map-out-col').value;
  const idCol = STATE.profile && STATE.profile.id_column_guess;
  const cols = ((STATE.profile && STATE.profile.columns) || []).filter(c =>
    ![trtCol, timeCol, outCol, idCol].includes(c.name) && c.inferred_role !== 'identifier' && c.inferred_role !== 'constant_or_unusable'
  );
  const selSet = new Set(selectedNames && selectedNames.length ? selectedNames : cols.map(c => c.name));
  document.getElementById('covariate-checkbox-list').innerHTML = cols.map(c => {{
    const badge = c.dtype_kind === 'numeric' ? (c.inferred_role === 'binary_covariate' ? '二元 0/1' : '连续数值') : `多分类 (${{c.n_unique}}类 One-Hot)`;
    return `
      <label class="cov-item">
        <input type="checkbox" class="cov-check" value="${{escHtml(c.name)}}" ${{selSet.has(c.name) ? 'checked' : ''}}>
        <span><strong><code>${{escHtml(c.name)}}</code></strong><br><small style="color:var(--muted)">${{badge}} · 缺失率 ${{(c.missing_rate*100).toFixed(1)}}%</small></span>
      </label>
    `;
  }}).join('');
}}

function addEligibilityRow(crit) {{
  const cols = ((STATE.profile && STATE.profile.columns) || []).filter(c => c.inferred_role !== 'identifier');
  const c = crit || {{ kind: 'inclusion', variable: (cols[0] && cols[0].name) || '', operator: '>=', value: '' }};
  const row = document.createElement('div');
  row.className = 'elig-row';
  row.innerHTML = `
    <select class="el-kind">
      <option value="inclusion" ${{c.kind==='inclusion'?'selected':''}}>纳入 (Include)</option>
      <option value="exclusion" ${{c.kind==='exclusion'?'selected':''}}>排除 (Exclude)</option>
    </select>
    <select class="el-var">${{cols.map(col => `<option value="${{escHtml(col.name)}}" ${{col.name===c.variable?'selected':''}}>${{escHtml(col.name)}}</option>`).join('')}}</select>
    <select class="el-op">${{['>=','<=','>','<','==','!='].map(op => `<option value="${{op}}" ${{op===c.operator?'selected':''}}>${{op}}</option>`).join('')}}</select>
    <input type="text" class="el-val" value="${{escHtml(c.value)}}" placeholder="阈值">
    <button type="button" class="secondary" style="padding:7px 10px" onclick="this.parentElement.remove(); invalidateDownstream(4)">删除</button>
  `;
  document.getElementById('eligibility-builder-rows').appendChild(row);
}}

function populateSimConfigForm(proto, rct) {{
  const s0 = proto.treatment_strategies[0];
  const s1 = proto.treatment_strategies[1];
  document.getElementById('sim-comp-label').value = s0.label;
  document.getElementById('sim-act-label').value = s1.label;
  document.getElementById('sim-horizons').value = (proto.followup.horizon_days || [90, 180, 365]).join(', ');
  const po = (rct.primary_outcomes && rct.primary_outcomes[0]) || {{ measure: '主要临床结局', timeFrame: '12 months' }};
  document.getElementById('sim-seven-element-card').innerHTML = `
    <fieldset style="border-color:#6d28d9;background:#faf5ff">
      <legend>已自动转译的对标目标试验七要素方案卡片（中文可读版）</legend>
      <ol style="margin:6px 0;line-height:1.75">
        <li><strong>入排标准 (Eligibility)：</strong>对标 ${{escHtml(rct.nct_id)}} 成人准入人群，基线第 0 天完成评估筛选；</li>
        <li><strong>时间零点 (Time Zero)：</strong>合格患者首次起始对标治疗策略当日记为第 0 天（杜绝永生时间偏倚）；</li>
        <li><strong>治疗策略 (Strategies)：</strong>对照臂「${{escHtml(s0.label)}}」vs 试验臂「${{escHtml(s1.label)}}」；</li>
        <li><strong>分配模式 (Assignment)：</strong>观察性基线混杂分配，采用倾向得分重叠加权 / 稳定化 IPTW 平衡基线特征；</li>
        <li><strong>随访窗口 (Follow-up)：</strong>解析自对标终点时间窗（<code>${{escHtml(po.timeFrame)}}</code>），在 ${{(proto.followup.horizon_days||[]).join('、')}} 天评估累计发生率；</li>
        <li><strong>结局定义 (Outcomes)：</strong>主要终点「${{escHtml(po.measure)}}」（编码 1）与非目标疾病竞争死亡（编码 2）双事件显式建模；</li>
        <li><strong>目标估计量与门禁 (Estimand & Gates)：</strong>并列估计 CIF、RD(t)、RR_CIF(t)、Fine–Gray sHR、原因特异 csHR 及 E-value，受正值性/ESS/|SMD| 三重门禁保护。</li>
      </ol>
    </fieldset>
  `;
}}

function fmtNum(v) {{
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(3) : '—';
}}

function renderPreflight(data) {{
  STATE.preflight = data;
  const loaded = (data.funnel || []).find(row => row.id === 'loaded') || {{ n: 0 }};
  const eligible = (data.funnel || []).find(row => row.id === 'eligible') || {{ n: 0 }};
  const ess = (data.funnel || []).find(row => row.id === 'ess') || {{ n: 0, ratio: null }};
  const base = Math.max(loaded.n || 1, 1);
  const bar = (n) => `<div class="funnel-bar"><i style="width:${{Math.max(4, 100 * (Number(n) || 0) / base)}}%"></i></div>`;
  document.getElementById('preflight-funnel').innerHTML = [
    ['原始载入 N', loaded.n],
    ['符合纳排与地标 n', eligible.n],
    ['加权有效样本量 ESS', ess.n],
  ].map(([label, n]) => `<div class="funnel-row"><span>${{label}}</span>${{bar(n)}}<strong>${{n ?? '—'}}</strong></div>`).join('')
    + (ess.ratio != null ? `<span class="metric-pill">ESS 占比 ${{(Number(ess.ratio) * 100).toFixed(1)}}%</span>` : '');
  const rows = data.smd || [];
  const width = 420;
  const height = Math.max(120, 36 + rows.length * 22);
  const finiteSmds = [];
  rows.forEach(r => {{
    [r.abs_smd_before, r.abs_smd_after, r.abs_smd_unweighted, r.abs_smd_weighted].forEach(v => {{
      const n = Number(v);
      if (Number.isFinite(n)) finiteSmds.push(n);
    }});
  }});
  const maxS = Math.max(0.2, ...(finiteSmds.length ? finiteSmds : [0.2]));
  const gx = 160 + width * Math.min(0.1 / maxS, 1);
  const marks = rows.map((r, i) => {{
    const y = 28 + i * 22;
    const before = Number(r.abs_smd_before != null ? r.abs_smd_before : r.abs_smd_unweighted);
    const after = Number(r.abs_smd_after != null ? r.abs_smd_after : r.abs_smd_weighted);
    const beforeOk = Number.isFinite(before);
    const afterOk = Number.isFinite(after);
    const label = escHtml(r.covariate) + (beforeOk && afterOk ? '' : ' N/A');
    const xb = beforeOk ? 160 + width * Math.min(before / maxS, 1) : null;
    const xa = afterOk ? 160 + width * Math.min(after / maxS, 1) : null;
    const afterColor = afterOk && after > 0.1 ? '#dc2626' : '#0f766e';
    const beforeDot = beforeOk ? `<circle cx="${{xb}}" cy="${{y}}" r="4" fill="none" stroke="#94a3b8"/>` : '';
    const afterDot = afterOk ? `<circle cx="${{xa}}" cy="${{y}}" r="4" fill="${{afterColor}}"/>` : '';
    return `<text x="152" y="${{y + 4}}" text-anchor="end" font-size="11">${{label}}</text>${{beforeDot}}${{afterDot}}`;
  }}).join('');
  document.getElementById('preflight-loveplot').innerHTML = `<figure class="chart-card"><figcaption>协变量 |SMD| 加权前（空心）vs 加权后（实心），虚线 = 0.10</figcaption><svg viewBox="0 0 640 ${{height}}" role="img" aria-label="Love plot"><line x1="160" y1="16" x2="160" y2="${{height - 16}}" stroke="#64748b"/><line x1="${{gx}}" y1="16" x2="${{gx}}" y2="${{height - 16}}" stroke="#64748b" stroke-dasharray="4 3"/>${{marks}}</svg></figure>`;
  const gate = document.getElementById('preflight-gate');
  if (data.gate_passed) {{
    gate.innerHTML = `<div class="gate-ok">✓ 正值性与协变量均衡门禁通过 (max |SMD| = ${{fmtNum(data.max_abs_smd_weighted)}}, ESS 占比 = ${{ess.ratio == null ? '—' : (Number(ess.ratio) * 100).toFixed(1) + '%'}})</div>`;
  }} else {{
    const fails = (data.gate_failures || []).map(item => `<li><code>${{escHtml(item.code || item)}}</code> ${{escHtml(item.detail || item.message || '')}}</li>`).join('');
    gate.innerHTML = `<div class="gate-bad"><strong>预检未通过，不能进入未调整的最终估计。</strong><ul>${{fails}}</ul><button type="button" class="secondary" onclick="goStep(3)">← 返回调整协变量或地标窗</button></div>`;
  }}
  document.getElementById('preflight-status').classList.add('hidden');
  setStep5Enabled(data.gate_passed === true && data.gate_status === 'passed');
}}

async function loadSyntheticAttritionAudit() {{
  const host = document.getElementById('synthetic-attrition-result');
  const runId = document.getElementById('attrition-audit-run-id').value.trim();
  if (!/^[a-f0-9]{{32}}$/.test(runId)) {{ host.textContent = '请输入 32 位运行编号。'; return; }}
  host.textContent = '正在读取合成入组审计…';
  const response = await fetch(`/api/v1/tte/runs/${{runId}}/attrition-audit`, {{
    method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: '{{}}'
  }});
  const data = await response.json();
  if (!response.ok && response.status !== 409) {{ host.textContent = data.error || data.code || '审计不可用'; return; }}
  const sum = (values) => Object.values(values || {{}}).reduce((a, b) => a + Number(b || 0), 0);
  const rows = (data.steps || []).map(s => `<tr><td>${{escHtml(s.step_id)}}</td><td>${{sum(s.step_input_by_arm)}}</td><td>${{sum(s.retained_by_arm)}}</td><td>${{sum(Object.fromEntries(Object.entries(s.partition_by_arm || {{}}).map(([arm, v]) => [arm, v.missing])))}}</td><td>${{sum(Object.fromEntries(Object.entries(s.partition_by_arm || {{}}).map(([arm, v]) => [arm, v.invalid_temporality])))}}</td></tr>`).join('');
  const policies = Object.entries(data.policy_comparison || {{}}).map(([key, value]) => `<tr><td><code>${{escHtml(key)}}</code></td><td>${{Number(value.retained_n)}}</td><td>${{escHtml(JSON.stringify(value.ess_by_arm || {{}}))}}</td><td>${{escHtml(value.qualification_label)}}</td></tr>`).join('');
  const gaps = (data.regulatory_crosswalk || []).filter(item => item.tag === 'requires_real_source_evidence').map(item => `<li>${{escHtml(item.standard)}} / ${{escHtml(item.section)}}: ${{escHtml(item.scope_limitation)}}</li>`).join('');
  host.innerHTML = `<p><strong>${{data.gate_status === 'blocked' ? '红灯阻断' : '审计完成'}}</strong> · 门禁原因 ${{escHtml(JSON.stringify(data.gate_reasons || []))}} · NCO 红灯 ${{data.nco_red_alert ? '已保留' : '未见'}}</p>`
    + `<table><thead><tr><th>规则</th><th>输入</th><th>保留</th><th>基线缺失</th><th>时序无效</th></tr></thead><tbody>${{rows}}</tbody></table>`
    + `<p>双臂 ESS: ${{escHtml(JSON.stringify(data.ess_by_arm || {{}}))}} · max|SMD|: ${{escHtml(data.max_abs_smd ?? 'N/A')}}</p>`
    + `<h3>缺失策略对照</h3><table><thead><tr><th>策略</th><th>保留 N</th><th>双臂 ESS</th><th>解释</th></tr></thead><tbody>${{policies}}</tbody></table><h3>真实来源证据缺口</h3><ul>${{gaps}}</ul>`;
}}

function timelinePayloadFields() {{
  const tl = currentTimeline();
  return {{
    landmark_time: tl.landmark,
    landmark_days: tl.landmark,
    horizon: tl.horizon,
    horizons: tl.horizons,
    horizon_days: tl.horizons,
  }};
}}

function preflightPayload(mapping, simConfig) {{
  return {{
    project_mode: STATE.mode,
    session_id: STATE.sessionId,
    mapping: mapping,
    pico: STATE.pico,
    sim_config: simConfig,
    target_rct: STATE.selectedRct,
    ...timelinePayloadFields(),
    condition: document.getElementById('step3-cond-hidden').value.trim() || document.getElementById('rct-cond-input').value.trim(),
    intervention: document.getElementById('step3-intr-hidden').value.trim() || document.getElementById('rct-intr-input').value.trim(),
    comparator: document.getElementById('step3-comp-hidden').value.trim() || document.getElementById('rct-comp-input').value.trim(),
    outcome: document.getElementById('step3-out-hidden').value.trim() || document.getElementById('rct-out-input').value.trim(),
    confirm_arm_mismatch: STATE.confirmArmMismatch,
    confirm_protocol_mismatch: STATE.confirmArmMismatch
  }};
}}

function readUserMapping() {{
  const primVals = [], compVals = [], censVals = [];
  document.querySelectorAll('#outcome-values-mapper [data-out-val]').forEach(row => {{
    const val = row.getAttribute('data-out-val');
    const checked = row.querySelector('input[type="radio"]:checked');
    const role = checked ? checked.value : '0';
    if (role === '1') primVals.push(val);
    else if (role === '2') compVals.push(val);
    else censVals.push(val);
  }});
  const horizons = document.getElementById('map-horizons').value.split(',').map(x => parseFloat(x.trim())).filter(x => Number.isFinite(x));
  const elig = [];
  document.querySelectorAll('#eligibility-builder-rows .elig-row').forEach((r, i) => {{
    const v = r.querySelector('.el-val').value.trim();
    if (!v) return;
    const numV = Number(v);
    elig.push({{
      id: `user_elig_${{i+1}}`,
      kind: r.querySelector('.el-kind').value,
      variable: r.querySelector('.el-var').value,
      operator: r.querySelector('.el-op').value,
      value: Number.isFinite(numV) && v !== '' ? numV : v
    }});
  }});
  return {{
    id_column: (STATE.profile && STATE.profile.id_column_guess) || '',
    study_title: document.getElementById('map-study-title').value.trim(),
    treatment_column: document.getElementById('map-trt-col').value,
    comparator_value: document.getElementById('map-comp-val').value,
    active_value: document.getElementById('map-act-val').value,
    time_column: document.getElementById('map-time-col').value,
    time_unit: document.getElementById('map-time-unit').value,
    outcome_column: document.getElementById('map-out-col').value,
    primary_event_values: primVals,
    competing_event_values: compVals,
    censor_values: censVals,
    covariate_columns: getSelectedCovariates(),
    eligibility_criteria: elig,
    landmark_time: Number(document.getElementById('timeline-landmark').value),
    landmark_day: Number(document.getElementById('timeline-landmark').value),
    horizon_days: horizons,
    administrative_end_day: parseFloat(document.getElementById('map-admin-end').value) || 540,
    weight_method: document.getElementById('map-weight-method').value,
    max_abs_smd: parseFloat(document.getElementById('map-max-smd').value) || 0.10,
    min_ess_ratio: parseFloat(document.getElementById('map-min-ess').value) || 0.20,
    positivity_epsilon: 0.01,
    bootstrap_iterations: parseInt(document.getElementById('map-boot').value, 10) || 80,
    seed: 42
  }};
}}

function readSimConfig() {{
  const horizons = document.getElementById('sim-horizons').value.split(',').map(x => parseFloat(x.trim())).filter(x => Number.isFinite(x));
  return {{
    comparator_label: document.getElementById('sim-comp-label').value.trim(),
    active_label: document.getElementById('sim-act-label').value.trim(),
    cases: Math.min(800, parseInt(document.getElementById('sim-cases').value, 10) || 400),
    confounding_strength: document.getElementById('sim-confounding').value,
    effect_direction: document.getElementById('sim-effect').value,
    competing_rate_level: document.getElementById('sim-competing-level').value,
    landmark_time: Number(document.getElementById('timeline-landmark').value),
    landmark_day: Number(document.getElementById('timeline-landmark').value),
    horizon_days: horizons,
    weight_method: document.getElementById('sim-weight-method').value,
    seed: parseInt(document.getElementById('sim-seed').value, 10) || 42,
    bootstrap_iterations: 20
  }};
}}

async function runPreflight() {{
  showError('');
  const tlErr = timelineWindowError(currentTimeline());
  const errBox = document.getElementById('timeline-window-error');
  if (tlErr) {{
    if (errBox) {{ errBox.textContent = tlErr; errBox.classList.remove('hidden'); }}
    showError(tlErr);
    return;
  }}
  const mapping = STATE.mode === 'user_cohort' ? readUserMapping() : null;
  const simConfig = STATE.mode === 'simulated_cohort' ? readSimConfig() : null;
  goStep(4);
  document.getElementById('preflight-status').classList.remove('hidden');
  document.getElementById('preflight-status').textContent = '正在做秒级纳排与均衡预检…';
  const resp = await fetch('/api/v1/tte/diagnose-preflight', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(preflightPayload(mapping, simConfig))
  }});
  const data = await resp.json();
  if (!resp.ok) {{ showError(data.error || '预检失败'); return; }}
  renderPreflight(data);
}}

function renderTierDashboard(payload) {{
  const ladder = payload && payload.estimates && payload.estimates.clinical_comparison_ladder;
  const note = payload && payload.estimates && payload.estimates.what_tte_controlled_beyond_psm;
  const host = document.getElementById('clinical-ladder');
  if (!host) return;
  if (!payload || payload.gate_status !== 'passed' || !ladder) {{
    host.innerHTML = '<div class="notice">门禁未通过时不展示三阶点估计。</div>';
    return;
  }}
  const t1 = ladder.tier_1_unadjusted_crude || {{}};
  const t2 = ladder.tier_2_conventional_ps || {{}};
  const t3 = ladder.tier_3_target_trial_emulation || {{}};
  const psm = t2.psm_1to1 || {{}};
  const modeBadge = STATE.mode === 'simulated_cohort' ? '合成方法学预演（非临床证据）' : '自有脱敏队列探索分析（非因果定论）';
  const pills = ((note && (note.extra_tte_controls || note.attribution_items)) || []).map(item => `<span class="metric-pill">${{escHtml(item.label_zh || item.category || '')}}</span>`).join('');
  host.innerHTML = `
    <div class="tier-row">
      <article class="tier-card"><h3>① 原始直接粗分析</h3><p>1-KM / CIF RD ${{fmtNum(t1.crude_rd_cif)}}</p><p>Crude HR ${{fmtNum(t1.crude_hr)}}</p><span class="metric-pill">未控混杂与时间偏倚</span></article>
      <div class="tier-arrow">→</div>
      <article class="tier-card"><h3>② 常规倾向性评分调整</h3><p>PSM RD ${{fmtNum(psm.psm_rd)}} · HR ${{fmtNum(psm.psm_hr)}}</p><span class="metric-pill">匹配保留 ${{psm.matched_n_total ?? '—'}} · 丢弃 ${{psm.discarded_subjects_pct == null ? '—' : (Number(psm.discarded_subjects_pct) * 100).toFixed(1) + '%'}}</span><p>sIPTW RD ${{fmtNum((t2.simple_iptw || {{}}).iptw_rd)}} · HR ${{fmtNum((t2.simple_iptw || {{}}).iptw_hr)}}</p><span class="metric-pill">仅平衡基线观测协变量</span></article>
      <div class="tier-arrow">→</div>
      <article class="tier-card hero"><h3>③ 完整目标试验模拟</h3><p>TTE CIF RD ${{fmtNum(t3.tte_rd)}}</p><p>sHR ${{fmtNum(t3.shr)}} · csHR ${{fmtNum(t3.cshr_1)}} · E-value ${{fmtNum(t3.evalue_point)}}</p><span class="metric-pill">${{modeBadge}}</span></article>
    </div>
    <div><strong>相比传统 PSM，TTE 额外控制了什么？</strong><div class="pico-pills">${{pills}}</div><p>${{escHtml((note && note.clinician_takeaway_zh) || '')}}</p></div>
  `;
}}

async function launchFromPreflight() {{
  if (!preflightFreshPassed()) {{
    showError('均衡预检未通过，不能生成最终估计。');
    return;
  }}
  const tlErr = timelineWindowError(currentTimeline());
  if (tlErr) {{
    showError(tlErr);
    return;
  }}
  if (STATE.mode === 'user_cohort') return launchUserCohortRun();
  return launchSimulatedRun();
}}

async function launchUserCohortRun() {{
  showError('');
  const mapping = readUserMapping();

  const resp = await fetch('/api/v1/tte/run', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{
      project_mode: 'user_cohort',
      session_id: STATE.sessionId,
      mapping: mapping,
      ...timelinePayloadFields(),
      target_rct: STATE.selectedRct,
      condition: document.getElementById('step3-cond-hidden').value.trim() || document.getElementById('rct-cond-input').value.trim(),
      intervention: document.getElementById('step3-intr-hidden').value.trim() || document.getElementById('rct-intr-input').value.trim(),
      comparator: document.getElementById('step3-comp-hidden').value.trim() || document.getElementById('rct-comp-input').value.trim(),
      outcome: document.getElementById('step3-out-hidden').value.trim() || document.getElementById('rct-out-input').value.trim(),
      confirm_arm_mismatch: STATE.confirmArmMismatch,
      confirm_protocol_mismatch: STATE.confirmArmMismatch
    }})
  }});
  const data = await resp.json();
  if (!resp.ok) {{ showError(data.error || '启动真项目 TTE 分析失败'); return; }}
  pollDualRun(data.run_id);
}}

async function launchSimulatedRun() {{
  showError('');
  const simConfig = readSimConfig();
  simConfig.cases = parseInt(document.getElementById('sim-cases').value, 10) || 1500;
  simConfig.bootstrap_iterations = 80;
  const resp = await fetch('/api/v1/tte/run', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{
      ...timelinePayloadFields(),
      project_mode: 'simulated_cohort',
      target_rct: STATE.selectedRct,
      pico: STATE.pico,
      sim_config: simConfig,
      condition: document.getElementById('step3-cond-hidden').value.trim() || document.getElementById('rct-cond-input').value.trim(),
      intervention: document.getElementById('step3-intr-hidden').value.trim() || document.getElementById('rct-intr-input').value.trim(),
      comparator: document.getElementById('step3-comp-hidden').value.trim() || document.getElementById('rct-comp-input').value.trim(),
      outcome: document.getElementById('step3-out-hidden').value.trim() || document.getElementById('rct-out-input').value.trim(),
      confirm_arm_mismatch: STATE.confirmArmMismatch,
      confirm_protocol_mismatch: STATE.confirmArmMismatch
    }})
  }});
  const data = await resp.json();
  if (!resp.ok) {{ showError(data.error || '启动模拟预演失败'); return; }}
  pollDualRun(data.run_id);
}}

async function pollDualRun(runId) {{
  if (typeof invalidateWizardBenchmarkState === 'function') invalidateWizardBenchmarkState();
  STATE.currentRunId = runId;
  goStep(5);
  const box = document.getElementById('step5-result-container');
  box.innerHTML = `<div class="notice"><strong>正在生成三阶对比（运行号 <code>${{escHtml(runId)}}</code>）…</strong></div>`;
  for (let i = 0; i < 180; i++) {{
    const r = await fetch(`/api/dual-runs/${{runId}}`);
    const d = await r.json();
    if (d.state !== 'queued' && d.state !== 'running') {{
      if (STATE.currentRunId !== runId) return;
      STATE.lastRun = d;
      renderTierDashboard(d);
      if (typeof mountWizardBenchmarkDrawer === 'function') mountWizardBenchmarkDrawer(d);
      const report = d.rendered_html || `<p>已完成：<a href="/runs/${{escHtml(runId)}}">打开完整结果页</a></p>`;
      box.innerHTML = `<div class="actions"><a class="primary-link" href="/runs/${{escHtml(runId)}}/report?download=1">导出独立离线 HTML 审计报告</a><a class="secondary-link" href="/runs/${{escHtml(runId)}}/artifacts/bundle/estimates.json">导出 JSON 结果单</a></div><details><summary>方案 JSON、CIF 曲线与方法学说明</summary>${{report}}</details>`;
      return;
    }}
    await new Promise(res => setTimeout(res, 400));
  }}
  box.innerHTML = `<p>分析仍在后台执行，请点击查看：<a href="/runs/${{escHtml(runId)}}">/runs/${{escHtml(runId)}}</a></p>`;
}}

{ccw_script}
{longitudinal_script}
{benchmark_script}
initBootCards();
</script>
"""
