// EmulatRx-E1: synthetic-only grace-period CCW wizard. Embedded in the existing five-step page.
function ccwEl(id) { return document.getElementById(id); }
function ccwNumber(id) { return Number(ccwEl(id)?.value); }
function ccwFmt(value, digits=3) {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : '—';
}
function ccwPercent(value) { return value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value)) ? (100 * Number(value)).toFixed(1) + '%' : '—'; }
function readCcwConfig() {
  return {
    source_mode: 'synthetic_only', project_mode: 'simulated_cohort',
    grace_period_days: ccwNumber('ccw-grace-days'),
    period_length_days: ccwNumber('ccw-period-days'),
    max_followup_days: ccwNumber('ccw-max-followup'),
    evaluation_horizons_days: ccwEl('ccw-horizons')?.value || '',
    scenario: ccwEl('ccw-scenario')?.value || 'null_effect',
    cases: ccwNumber('ccw-cases'), bootstrap_iterations: ccwNumber('ccw-boot'),
    seed: ccwNumber('ccw-seed'), study_title: ccwEl('ccw-study-title')?.value || '',
    diagnostic_gates: {
      max_pre_truncation_weight: ccwNumber('ccw-gate-max-pre-weight'),
      min_ess_ratio: ccwNumber('ccw-gate-min-ess'),
      max_post_grace_smd: ccwNumber('ccw-gate-max-smd'),
      min_uncensored_subjects_per_clone: ccwNumber('ccw-gate-min-uncensored')
    }
  };
}
function ccwTimelineError(c) {
  if (!Number.isInteger(c.period_length_days) || c.period_length_days <= 0 || c.period_length_days > 90) return '期别步长 Δ 必须为 1–90 天的正整数。';
  if (!Number.isInteger(c.grace_period_days) || c.grace_period_days <= 0) return '宽限期 g 必须严格大于 0 天。';
  if (!Number.isInteger(c.max_followup_days) || c.max_followup_days > 720 || c.max_followup_days <= c.grace_period_days) return '随访终点 H 必须大于宽限期 g，且不超过 720 天。';
  if (c.grace_period_days % c.period_length_days || c.max_followup_days % c.period_length_days) return '宽限期 g 与随访终点 H 必须都能被期别步长 Δ 整除。';
  if (c.max_followup_days / c.period_length_days > 72) return '总离散期数不得超过 72。';
  const raw = String(c.evaluation_horizons_days).split(',').map(x => x.trim());
  const hs = raw.map(Number);
  if (!hs.length || hs.length > 12 || raw.some(x => !/^\d+$/.test(x)) || hs.some(h => h <= 0 || h > c.max_followup_days || h % c.period_length_days) || new Set(hs).size !== hs.length) return '评估时点须为 1–12 个互不重复、位于 (0, H] 且被 Δ 整除的整数。';
  if (!Number.isInteger(c.cases) || c.cases < 300 || c.cases > 3000) return '合成例数必须为 300–3000。';
  if (!Number.isInteger(c.bootstrap_iterations) || c.bootstrap_iterations < 10 || c.bootstrap_iterations > 200) return 'Bootstrap 次数必须为 10–200。';
  if (!Number.isInteger(c.seed) || c.seed < 0 || c.seed > 2147483647) return '随机种子必须为 0–2147483647 的整数。';
  const g = c.diagnostic_gates;
  if (!(g.max_pre_truncation_weight > 0 && g.min_ess_ratio > 0 && g.min_ess_ratio <= 1 && g.max_post_grace_smd > 0 && Number.isInteger(g.min_uncensored_subjects_per_clone) && g.min_uncensored_subjects_per_clone >= 1)) return '诊断门禁阈值必须为有效正数，ESS 比须不大于 1。';
  return '';
}
function syncCcwPanelsVisibility() {
  const active = isCcwActive();
  const sim = STATE.mode === 'simulated_cohort';
  const toggle = (id, show) => ccwEl(id)?.classList.toggle('hidden', !show);
  toggle('sim-step3-design-switcher', sim && !!BOOT.wizard_ccw_enabled);
  toggle('step3-ccw-config', active);
  toggle('step3-user-mapping', !active && !sim);
  toggle('step3-sim-config', !active && sim);
  for (const id of ['selected-rct-summary', 'study-timeline']) toggle(id, !active);
  toggle('step4-standard-panel', !active);
  toggle('synthetic-attrition-panel', sim && STATE.simDesignMode === 'static' && !!BOOT.attrition_audit_enabled);
  toggle('step4-ccw-panel', active);
  toggle('step5-standard-panel', !active);
  toggle('step5-ccw-panel', active);
  ccwEl('btn-sim-design-static')?.classList.toggle('active', !active);
  ccwEl('btn-sim-design-ccw')?.classList.toggle('active', active);
  if (active) renderCcwGraceWindowSvg();
}
function switchSimDesignMode(mode) {
  if (STATE.mode !== 'simulated_cohort' || !BOOT.wizard_ccw_enabled) return;
  if (mode !== 'static' && mode !== 'grace_period_ccw') return;
  if (STATE.simDesignMode !== mode) invalidateDownstream(4);
  STATE.simDesignMode = mode;
  syncCcwPanelsVisibility();
  if (mode === 'grace_period_ccw') renderCcwGraceWindowSvg();
  else { setStep4Locked(false); setStep5Enabled(preflightFreshPassed()); renderStudyTimeline(); }
  renderSummaryChips();
}
function enterWizardCcwWorkbench() {
  if (!BOOT.wizard_ccw_enabled || STATE.mode !== 'simulated_cohort') return;
  switchSimDesignMode('grace_period_ccw');
  goStep(3);
}
function onCcwStep3Changed(event) {
  if (!BOOT.wizard_ccw_enabled) return;
  if (event?.target?.id === 'ccw-grace-slider') ccwEl('ccw-grace-days').value = event.target.value;
  if (event?.target?.id === 'ccw-grace-days') ccwEl('ccw-grace-slider').value = event.target.value;
  invalidateDownstream(4);
  renderCcwGraceWindowSvg();
  renderSummaryChips();
}
function renderCcwGraceWindowSvg() {
  const svg = ccwEl('ccw-grace-window-svg');
  if (!svg) return;
  const cfg = readCcwConfig();
  const err = ccwTimelineError(cfg);
  const errBox = ccwEl('ccw-window-error');
  if (errBox) { errBox.textContent = err; errBox.classList.toggle('hidden', !err); }
  const run = ccwEl('btn-run-wizard-ccw');
  if (run) run.disabled = !!err || !isCcwActive();
  if (isCcwActive()) {
    setStep4Locked(!!err);
    if (err) setStep5Enabled(false);
  }
  if (err) { svg.innerHTML = `<text x="25" y="65" fill="#991b1b" font-size="14">${escHtml(err)}</text>`; return; }
  const x0 = 50, xH = 708, xG = x0 + (xH - x0) * cfg.grace_period_days / cfg.max_followup_days;
  svg.innerHTML = `
    <rect x="${x0}" y="23" width="${xG - x0}" height="112" rx="8" fill="#ccfbf1"/>
    <line x1="${x0}" y1="130" x2="${xH}" y2="130" stroke="#334155" stroke-width="2"/>
    <line x1="${xG}" y1="18" x2="${xG}" y2="136" stroke="#d97706" stroke-width="2" stroke-dasharray="5 4"/>
    <line x1="${x0}" y1="58" x2="${xH}" y2="58" stroke="#0f766e" stroke-width="4"/>
    <line x1="${x0}" y1="93" x2="${xH}" y2="93" stroke="#7c3aed" stroke-width="4"/>
    <text x="${x0}" y="17" fill="#134e4a" font-size="13">[0, g] 两臂共同入组、对称克隆</text>
    <text x="${x0 + 8}" y="52" fill="#134e4a" font-size="12">策略 1：宽限期内启动</text>
    <text x="${x0 + 8}" y="87" fill="#5b21b6" font-size="12">策略 0：始终未启动</text>
    <text x="${x0}" y="150" fill="#334155" font-size="12">t₀=0</text>
    <text x="${xG - 26}" y="150" fill="#92400e" font-size="12">g=${cfg.grace_period_days}d</text>
    <text x="${xH - 34}" y="150" fill="#334155" font-size="12">H=${cfg.max_followup_days}d</text>`;
  ccwEl('ccw-grace-slider').max = String(Math.max(1, cfg.max_followup_days - cfg.period_length_days));
  ccwEl('ccw-grace-slider').step = String(cfg.period_length_days);
}
function ccwGateCard(label, value, pass) {
  return `<div class="ccw-gate-pill ${pass ? 'ok' : 'fail'}"><strong>${pass ? '🟢' : '🔴'} ${escHtml(label)}</strong><div>${escHtml(value)}</div></div>`;
}
function renderCcwStep4(d) {
  const attr = d.attrition || {}, diag = d.diagnostics || {}, gates = diag.diagnostic_gates || {};
  const s0 = attr.strategy_0_never_initiate || {}, s1 = attr.strategy_1_initiate_within_grace || {};
  const pg = diag.post_grace_entry_summary || {}, ws = diag.stabilized_weight_summary || {};
  const failures = d.gate_failures || [];
  const status = ccwEl('ccw-step4-status');
  ccwEl('btn-ccw-open-step5').textContent = d.gate_passed
    ? '进入第 5 步：查看朴素 vs 双侧 CCW 曲线与三阶对比 →'
    : '进入第 5 步：查看红灯阻断说明（无效应估计）→';
  status.classList.remove('hidden');
  status.innerHTML = d.gate_passed
    ? '<strong>🟢 纵向阳性、权重、有效样本量与宽限期后均衡门禁通过。</strong>'
    : `<strong>🛑 诊断门禁未通过（Fail-Closed）：效应估计已阻断。</strong><ul>${failures.map(f => `<li><code>${escHtml(f.code)}</code>：${escHtml(f.detail)}</li>`).join('')}</ul>`;
  ccwEl('ccw-step4-gates').innerHTML = [
    ccwGateCard('截尾前最大权重', `${ccwFmt(diag.pre_truncation_max_stabilized_weight)} / 上限 ${ccwFmt(gates.effective_max_pre_truncation_weight)}`, Number(diag.pre_truncation_max_stabilized_weight) <= Number(gates.effective_max_pre_truncation_weight)),
    ccwGateCard('t=g+ 策略 0 ESS 比', `${ccwPercent(pg.strategy_0_ess_ratio)} / 下限 ${ccwPercent(gates.min_ess_ratio)}`, Number(pg.strategy_0_ess_ratio) >= Number(gates.min_ess_ratio)),
    ccwGateCard('t=g+ 策略 1 ESS 比', `${ccwPercent(pg.strategy_1_ess_ratio)} / 下限 ${ccwPercent(gates.min_ess_ratio)}`, Number(pg.strategy_1_ess_ratio) >= Number(gates.min_ess_ratio)),
    ccwGateCard('宽限期后最大加权 |SMD|', `${ccwFmt(pg.max_weighted_abs_smd)} / 上限 ${ccwFmt(gates.max_post_grace_smd)}`, Number(pg.max_weighted_abs_smd) <= Number(gates.max_post_grace_smd)),
    ccwGateCard('两臂最小未删失人数', `${Math.min(Number(pg.strategy_0_uncensored_n), Number(pg.strategy_1_uncensored_n))} / 下限 ${escHtml(gates.min_uncensored_subjects_per_clone)}`, Math.min(Number(pg.strategy_0_uncensored_n), Number(pg.strategy_1_uncensored_n)) >= Number(gates.min_uncensored_subjects_per_clone))
  ].join('');
  ccwEl('ccw-step4-attrition').innerHTML = `<div class="chart-card"><h3>双侧克隆与人工删失漏斗</h3><p>合成受试者 ${escHtml(attr.total_subjects)} → 对称双克隆 ${escHtml(attr.total_clones_created)}；未启动前共享早期事件 ${escHtml((attr.shared_early_events_within_grace_uninitiated || {}).total_events)}。</p><div class="role-grid"><div>策略 1（宽限期内启动）：t=g+ 未删失 <strong>${escHtml(s1.uncensored_entering_post_grace)}</strong>；逾期人工删失 ${escHtml(s1.artificially_censored_at_grace_end)}</div><div>策略 0（始终未启动）：t=g+ 未删失 <strong>${escHtml(s0.uncensored_entering_post_grace)}</strong>；启动时人工删失 ${escHtml(s0.artificially_censored_within_grace)}</div></div></div>`;
  const weightRows = [
    ['策略 0 全期', ws.strategy_0_all_periods || {}],
    ['策略 1 宽限期后', ws.strategy_1_post_grace || {}]
  ];
  ccwEl('ccw-step4-weights').innerHTML = `<div class="chart-card"><h3>分臂稳定化 IPCW 权重分布</h3><table><thead><tr><th>克隆策略</th><th>N 期记录</th><th>P05</th><th>中位数</th><th>P95</th><th>最大值</th></tr></thead><tbody>${weightRows.map(([name,w]) => `<tr><td>${escHtml(name)}</td><td>${escHtml(w.count)}</td><td>${ccwFmt(w.p05)}</td><td>${ccwFmt(w.median)}</td><td>${ccwFmt(w.p95)}</td><td>${ccwFmt(w.max)}</td></tr>`).join('')}</tbody></table></div>`;
  const rows = pg.covariate_balance_rows || [];
  ccwEl('ccw-step4-loveplot').innerHTML = `<div class="chart-card"><h3>t=g+ 协变量平衡：加权前后 |SMD|</h3><svg viewBox="0 0 660 ${Math.max(90, 45 + rows.length*36)}" role="img" aria-label="宽限期后加权前后 SMD 对比">${rows.map((r,i) => {
    const y = 38+i*36, before = Math.min(290, Number(r.abs_smd_unweighted)*700), after = Math.min(290, Number(r.abs_smd_weighted)*700);
    return `<text x="8" y="${y+10}" font-size="11">${escHtml(r.covariate)}</text><rect x="235" y="${y-3}" width="${before}" height="10" fill="#f59e0b"/><rect x="235" y="${y+10}" width="${after}" height="10" fill="#0f766e"/>`;
  }).join('')}</svg><p>橙色：加权前；绿色：加权后。门禁阈值 ${ccwFmt(gates.max_post_grace_smd)}。</p></div>`;
  mountCcwSubjectExplorer(4);
}
function ccwCurveSvg(rows, key0, key1, title, label0, label1) {
  if (!Array.isArray(rows) || rows.length < 2) return '<p>曲线不可用。</p>';
  const maxDay = Math.max(...rows.map(r => Number(r.time_day) || 0), 1);
  const x = r => 42 + 520 * Number(r.time_day) / maxDay;
  const y = (r,k) => 220 - 170 * Math.max(0, Math.min(1, Number(r[k]) || 0));
  const path = key => rows.map((r,i) => i
    ? `H${x(r).toFixed(1)} V${y(r,key).toFixed(1)}`
    : `M${x(r).toFixed(1)},${y(r,key).toFixed(1)}`).join(' ');
  return `<div class="chart-card"><h3>${escHtml(title)}</h3><svg viewBox="0 0 600 270" role="img" aria-label="${escHtml(title)}"><line x1="42" y1="220" x2="562" y2="220" stroke="#64748b"/><line x1="42" y1="48" x2="42" y2="220" stroke="#64748b"/><path d="${path(key0)}" fill="none" stroke="#7c3aed" stroke-width="3"/><path d="${path(key1)}" fill="none" stroke="#0f766e" stroke-width="3"/><text x="42" y="250" font-size="12">t₀=0</text><text x="510" y="250" font-size="12">${maxDay}d</text><text x="75" y="32" fill="#7c3aed" font-size="12">■ ${escHtml(label0)}</text><text x="320" y="32" fill="#0f766e" font-size="12">■ ${escHtml(label1)}</text></svg></div>`;
}
function renderCcwStep5(d) {
  const body = ccwEl('ccw-step5-body');
  if (!d.gate_passed || !d.ccw_estimates || !d.curves) {
    body.innerHTML = `<div class="ccw-gate-pill fail" role="alert"><h3>🛑 诊断门禁阻断：禁止展示任何效应点估计</h3><p>仅可查看第 4 步诊断摘要与双侧克隆删失人数。单主体泳道若打开，也只显示原始观测与删失事实。${(d.gate_failures || []).map(f => `<br><code>${escHtml(f.code)}</code>：${escHtml(f.detail)}`).join('')}</p></div>`;
    mountCcwSubjectExplorer(5);
    return;
  }
  const ladder = d.clinical_comparison_ladder || {};
  const t1 = ladder.tier_1_unadjusted_crude || {}, t2 = (ladder.tier_2_conventional_ps || {}).psm_1to1 || {}, t3 = ladder.tier_3_target_trial_emulation || {};
  const why = d.what_tte_controlled_beyond_psm || {};
  const curves = d.curves;
  body.innerHTML = `<div class="ccw-curve-grid">${ccwCurveSvg(
    curves.naive_cif, 'naive_group0_cif_event1', 'naive_group1_cif_event1',
    '朴素事后分组：不朽时间偏倚 CIF', '事后未启动组', '事后曾启动组'
  )}${ccwCurveSvg(
    curves.ccw_cif, 'strategy_0_cif_event1', 'strategy_1_cif_event1',
    '双侧 CCW 校正：分臂 CIF', '策略 0：始终未启动', '策略 1：宽限期内启动'
  )}</div>
  <div class="tier-row"><div class="chart-card"><strong>① 朴素粗分析</strong><p>事后按“曾否启动”分组；RD ${ccwPercent(t1.crude_rd_cif)}，粗 HR ${ccwFmt(t1.crude_hr)}。</p></div><div class="tier-arrow">→</div><div class="chart-card"><strong>② 基线 1:1 PSM</strong><p>RD ${ccwPercent(t2.psm_rd_cif)}；基线匹配仍无法消除给药前必须存活的不朽时间。</p></div><div class="tier-arrow">→</div><div class="chart-card"><strong>③ 双侧 CCW 校正</strong><p>RD ${ccwPercent(t3.tte_rd)}；95% CI [${ccwPercent((t3.tte_rd_ci_95 || [])[0])}, ${ccwPercent((t3.tte_rd_ci_95 || [])[1])}]。</p></div></div>
  <div class="notice"><strong>白话归因：</strong>${escHtml(why.clinician_takeaway_zh || '双侧克隆从同一时间零点比较策略，人工删失和按期加权处理宽限期不朽时间。')}</div>
  <p><a href="${escHtml(d.report_download_url)}">下载独立离线 HTML 审计报告</a> · <a href="${escHtml(d.run_url)}">查看运行详情</a></p>`;
  mountCcwSubjectExplorer(5);
}
async function runWizardSyntheticCcw() {
  if (!isCcwActive()) return;
  const cfg = readCcwConfig();
  const err = ccwTimelineError(cfg);
  if (err) { showError(err); renderCcwGraceWindowSvg(); return; }
  showError('');
  invalidateDownstream(4);
  const button = ccwEl('btn-run-wizard-ccw');
  button.disabled = true;
  button.textContent = '正在运行确定性 SYN-* 合成双侧 CCW…';
  try {
    const response = await fetch('/api/v1/tte/ccw/run-synthetic', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(cfg) });
    const d = await response.json();
    if (!response.ok) { showError(d.error || '合成 CCW 运行失败。'); return; }
    if (STATE.mode !== 'simulated_cohort' || !isCcwActive() || ccwTimelineError(readCcwConfig()) || JSON.stringify(readCcwConfig()) !== JSON.stringify(cfg)) return;
    invalidateCcwSubjectRequests();
    STATE.ccwResult = d;
    STATE.ccwSubjectIndex = null;
    STATE.ccwSubjectTimeline = null;
    renderCcwStep4(d);
    renderCcwStep5(d);
    loadCcwSubjectIndex(d);
    setStep4Locked(false);
    setStep5Enabled(true);
    renderSummaryChips();
    goStep(4);
  } catch (error) { showError('合成 CCW 请求失败：' + String(error)); }
  finally { button.textContent = '运行合成双侧 CCW 并进入第 4 步权重门禁诊断 →'; renderCcwGraceWindowSvg(); }
}
const CCW_SUBJECT_NON_COUNTERFACTUAL_NOTICE = 'synthetic_only 纯合成教学演示：单主体克隆时间轴仅用于解释 CCW 的对称克隆与人工删失计算机制，绝不输出个体反事实效果（ITE）、个体生存预测或临床治疗建议';
function ccwSubjectBannerHtml() {
  return `<div class="ccw-subject-non-counterfactual-banner" role="note" data-synthetic-only="true" style="background:#7f1d1d;color:#fff;padding:12px 14px;border-radius:8px;margin:12px 0"><strong>${escHtml(CCW_SUBJECT_NON_COUNTERFACTUAL_NOTICE)}</strong><div>双克隆泳道只解释对称克隆、人工删失和计算权重，绝不代表同一个体的反事实结局对比，严禁用于临床用药建议。</div></div>`;
}
function renderCcwSubjectTimelineCard(detail) {
  if (!detail || detail.ok === false || !detail.subject || detail.synthetic_only !== true) {
    const message = (detail && (detail.message || detail.error)) || '来源或门禁校验失败，已拒绝绘制单主体时间轴。';
    return `<div class="ccw-subject-timeline-rejected" role="alert">${ccwSubjectBannerHtml()}<p>${escHtml(message)}</p></div>`;
  }
  const subject = detail.subject;
  const observed = subject.observed || {};
  const grace = Number(detail.grace_period_days) || 0;
  const horizon = Math.max(Number(observed.duration_day) || 0, grace, Number(detail.max_followup_days) || 0, 1);
  const x = day => (48 + 640 * Math.max(0, Number(day) || 0) / horizon);
  const xText = day => x(day).toFixed(1);
  const gateNote = detail.gate_status === 'passed'
    ? ''
    : '<p role="alert"><strong>诊断门禁未通过：仅展示原始观测与删失事实，已省略效应点估计与期别权重。</strong></p>';
  const marker = (day, color, label) => {
    if (day === null || day === undefined || day === '' || !Number.isFinite(Number(day))) return '';
    const px = xText(day);
    return `<line x1="${px}" y1="28" x2="${px}" y2="228" stroke="${color}" stroke-dasharray="3 3"/><text x="${px}" y="24" font-size="11" fill="${color}">${escHtml(label)} ${escHtml(day)}</text>`;
  };
  const lane = (key, y, title, clone) => {
    const endDay = clone ? clone.T_clone : observed.duration_day;
    const censored = clone && Number(clone.artificial_censored) === 1;
    const reason = clone && clone.censored_reason_zh ? ` · ${escHtml(clone.censored_reason_zh)}` : '';
    const weightItems = (clone && Array.isArray(clone.period_trace) && detail.gate_status === 'passed' ? clone.period_trace : [])
      .filter(item => item && item.at_risk && item.stabilized_ipcw !== undefined);
    const weightText = weightItems.length
      ? `<text x="56" y="${y + 34}" font-size="11" fill="#334155">期别权重仅反映计算权重，非个体疗效</text>${weightItems.map(item => `<circle data-period="${escHtml(item.period_idx)}" data-stabilized-ipcw="${escHtml(item.stabilized_ipcw)}" cx="${xText(item.end_day)}" cy="${y}" r="3" fill="#0369a1"><title>第 ${escHtml(item.period_idx)} 期权重 ${escHtml(item.stabilized_ipcw)}，仅反映计算权重，非个体疗效</title></circle>`).join('')}`
      : '';
    return `<g data-lane="${key}"><text x="8" y="${y - 10}" font-size="13" fill="#0f172a">${escHtml(title)}</text><line x1="${xText(0)}" y1="${y}" x2="${xText(endDay)}" y2="${y}" stroke="${censored ? '#b45309' : '#0f766e'}" stroke-width="6"/>${weightText}<text x="56" y="${y + 18}" font-size="11" fill="#334155">T_clone=${escHtml(clone ? clone.T_clone : observed.duration_day)} · event=${escHtml(clone ? clone.event_clone : observed.event_code)}${reason}</text></g>`;
  };
  const arm1 = (subject.clones || {}).initiate_within_grace || null;
  const arm0 = (subject.clones || {}).never_initiate || null;
  return `<section class="ccw-subject-timeline" data-subject-id="${escHtml(subject.subject_id)}">${ccwSubjectBannerHtml()}${gateNote}<p><strong>${escHtml(subject.subject_id)}</strong> · ${escHtml(subject.label_zh || subject.fate || '')}</p><svg viewBox="0 0 760 260" role="img" aria-label="单主体双克隆时间轴 ${escHtml(subject.subject_id)}"><rect data-grace-window="1" x="${xText(0)}" y="36" width="${Math.max(0, x(grace) - x(0)).toFixed(1)}" height="190" fill="#ccfbf1"/><line x1="${xText(0)}" y1="230" x2="${xText(horizon)}" y2="230" stroke="#334155"/>${marker(0, '#334155', 't=0')}${marker(observed.initiation_day, '#0369a1', '给药日')}${marker(observed.duration_day, '#991b1b', '结局/删失日')}${lane('observed', 70, '原始观测轨', null)}${lane('strategy-1', 130, '策略 1（宽限期内启动）', arm1)}${lane('strategy-0', 190, '策略 0（永不启动）', arm0)}<text x="${xText(0)}" y="248" font-size="12">t=0</text><text x="${xText(grace)}" y="248" font-size="12">g=${escHtml(grace)}</text></svg><button type="button" class="btn-ccw-return-cohort" onclick="returnCcwCohortDiagnostics()">返回总体诊断与对比曲线</button></section>`;
}
function mountCcwSubjectExplorer(step) {
  const root = document.querySelector(`[data-ccw-subject-explorer="${step}"]`);
  if (!root || !isCcwActive()) return;
  const index = STATE.ccwSubjectIndex;
  const fates = index && Array.isArray(index.archetypes) ? index.archetypes : [];
  const buttons = fates.map(item => {
    const sid = String(item.subject_id || '');
    if (!/^SYN-[0-9]{6,}$/.test(sid)) return '';
    return `<button type="button" class="secondary" data-ccw-fate="${escHtml(item.fate)}" onclick="openCcwSubject('${sid}')">${escHtml(item.label_zh)} · ${escHtml(sid)}</button>`;
  }).join('');
  root.innerHTML = `${ccwSubjectBannerHtml()}<div class="ccw-fate-filters">${buttons}</div><label>单个 SYN-* 主体 <input class="ccw-subject-id-input" maxlength="32" placeholder="SYN-000001"></label> <button type="button" class="btn-ccw-open-subject" onclick="openCcwSubjectFromInput(this)">查看该主体双克隆时间轴</button><div data-ccw-subject-timeline="1">${STATE.ccwSubjectTimeline || ''}</div>`;
}
function openCcwSubjectFromInput(button) {
  const input = button && button.parentElement ? button.parentElement.querySelector('.ccw-subject-id-input') : null;
  openCcwSubject(input ? input.value : '');
}
function returnCcwCohortDiagnostics() {
  ccwSubjectDetailSeq += 1;
  const saved = STATE.ccwResult;
  STATE.ccwSubjectTimeline = null;
  if (!saved || !isCcwActive()) return;
  renderCcwStep4(saved);
  renderCcwStep5(saved);
}
var ccwSubjectDetailSeq = 0;
var ccwSubjectIndexSeq = 0;
function invalidateCcwSubjectRequests() {
  ccwSubjectDetailSeq += 1;
  ccwSubjectIndexSeq += 1;
  if (typeof STATE !== 'undefined' && STATE) {
    STATE.ccwSubjectTimeline = null;
    STATE.ccwSubjectIndex = null;
  }
}
function ccwSubjectRequestCurrent(targetRun, expectedRunId, reqSeq, seqNow) {
  return Boolean(
    isCcwActive()
    && targetRun
    && STATE.ccwResult === targetRun
    && STATE.ccwResult.run_id === expectedRunId
    && seqNow === reqSeq
  );
}
function ccwDetailProvenanceMatches(payload, expectedRunId, expectedProtoSha, subjectId) {
  return Boolean(
    payload
    && payload.run_id === expectedRunId
    && typeof payload.protocol_sha256 === 'string'
    && payload.protocol_sha256 === expectedProtoSha
    && expectedProtoSha.length === 64
    && payload.subject
    && payload.subject.subject_id === subjectId
  );
}
async function loadCcwSubjectIndex(d) {
  if (!isCcwActive() || !d || !d.run_id) return;
  const targetRun = d;
  const expectedRunId = targetRun.run_id;
  const expectedProtoSha = targetRun.protocol_sha256 || '';
  const reqSeq = ++ccwSubjectIndexSeq;
  try {
    const response = await fetch('/api/v1/tte/ccw/' + encodeURIComponent(expectedRunId) + '/subjects');
    const payload = await response.json();
    if (!ccwSubjectRequestCurrent(targetRun, expectedRunId, reqSeq, ccwSubjectIndexSeq)) return;
    const provenanceOk = payload && payload.synthetic_only === true && payload.run_id === expectedRunId && payload.protocol_sha256 === expectedProtoSha && expectedProtoSha.length === 64;
    if (!response.ok || !provenanceOk) {
      STATE.ccwSubjectIndex = null;
      STATE.ccwSubjectTimeline = renderCcwSubjectTimelineCard({ok:false, message: (!response.ok && payload && payload.error) || '主体索引的 run_id 或 protocol_sha256 与当前运行不一致，已拒绝绘制单主体时间轴。'});
    } else {
      STATE.ccwSubjectIndex = payload;
    }
    renderCcwStep4(targetRun);
    renderCcwStep5(targetRun);
  } catch (error) {
    if (!ccwSubjectRequestCurrent(targetRun, expectedRunId, reqSeq, ccwSubjectIndexSeq)) return;
    STATE.ccwSubjectTimeline = renderCcwSubjectTimelineCard({ok:false, message: '单主体索引读取失败，未绘制时间轴。'});
    renderCcwStep4(targetRun);
    renderCcwStep5(targetRun);
  }
}
async function openCcwSubject(subjectId) {
  if (!isCcwActive() || !STATE.ccwResult || !STATE.ccwResult.run_id) return;
  const targetRun = STATE.ccwResult;
  const expectedRunId = targetRun.run_id;
  const expectedProtoSha = targetRun.protocol_sha256 || '';
  const sid = String(subjectId || '').trim();
  const reqSeq = ++ccwSubjectDetailSeq;
  if (!/^SYN-[0-9]{6,}$/.test(sid)) {
    if (!ccwSubjectRequestCurrent(targetRun, expectedRunId, reqSeq, ccwSubjectDetailSeq)) return;
    STATE.ccwSubjectTimeline = renderCcwSubjectTimelineCard({ok:false, message: '只接受 SYN-* 合成主键，已拒绝绘制时间轴。'});
    renderCcwStep4(targetRun);
    renderCcwStep5(targetRun);
    return;
  }
  const hash = expectedProtoSha ? ('?protocol_sha256=' + encodeURIComponent(expectedProtoSha)) : '';
  try {
    const response = await fetch('/api/v1/tte/ccw/' + encodeURIComponent(expectedRunId) + '/subjects/' + encodeURIComponent(sid) + hash);
    const payload = await response.json();
    if (!ccwSubjectRequestCurrent(targetRun, expectedRunId, reqSeq, ccwSubjectDetailSeq)) return;
    if (!response.ok) {
      STATE.ccwSubjectTimeline = renderCcwSubjectTimelineCard({ok:false, message: (payload && payload.error) || '未找到该合成主体，已拒绝绘制时间轴。'});
    } else if (!ccwDetailProvenanceMatches(payload, expectedRunId, expectedProtoSha, sid)) {
      STATE.ccwSubjectTimeline = renderCcwSubjectTimelineCard({ok:false, message: 'run_id 或 protocol_sha256 与当前运行不一致，已拒绝绘制单主体时间轴。'});
    } else {
      STATE.ccwSubjectTimeline = renderCcwSubjectTimelineCard(payload);
    }
    renderCcwStep4(targetRun);
    renderCcwStep5(targetRun);
  } catch (error) {
    if (!ccwSubjectRequestCurrent(targetRun, expectedRunId, reqSeq, ccwSubjectDetailSeq)) return;
    STATE.ccwSubjectTimeline = renderCcwSubjectTimelineCard({ok:false, message: '单主体轨迹读取失败，已拒绝绘制时间轴。'});
    renderCcwStep4(targetRun);
    renderCcwStep5(targetRun);
  }
}
if (typeof invalidateDownstream === 'function' && !invalidateDownstream.ccwSubjectRequestsWrapped) {
  var ccwInvalidateDownstream = invalidateDownstream;
  invalidateDownstream = function(fromStep) {
    invalidateCcwSubjectRequests();
    return ccwInvalidateDownstream(fromStep);
  };
  invalidateDownstream.ccwSubjectRequestsWrapped = true;
}
