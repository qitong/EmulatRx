// EmulatRx-W2 (Issue #28): Step-5 Target RCT Public-Results Benchmark & Negative-Control Drawer.
// Reuses POST /api/v1/tte/benchmark (ipd_used=false) with monotonic benchmarkReqSeq race protection.

const BM_ECOLOGICAL_DISCLAIMER = '生态级外部参照探索（ipd_used=false）：研究层面数值接近目标 RCT 绝不证明无未测混杂、因果有效性或监管等效';
const BM_NO_RESULTS_TITLE = '该注册试验无公开结构化结果摘要，不可直接对标';
const BM_GREYED_BADGE_TEXT = '因阴性对照检出残余混杂，一致性徽章已失效置灰';
const BM_NCO_METHOD_WARNING = '仅限方案预指定、与主结局共享潜在未测混杂且不受研究治疗因果影响的二元结局变量，禁止拿普通基线特征事后充当阴性对照';
const BM_NCO_WINDOW_INCOMPARABLE = '时间窗不可比，不宜直接外推至主结局全随访期；正向一致性徽章已抑制。';

var benchmarkReqSeq = 0;
var benchmarkAbortController = null;

function bmEl(id) {
  if (typeof document === 'undefined' || !document || typeof document.getElementById !== 'function') return null;
  return document.getElementById(id);
}

function bmFmt(val, digits = 3) {
  if (val === null || val === undefined || val === '') return '—';
  const num = Number(val);
  return Number.isFinite(num) ? num.toFixed(digits) : '—';
}

function bmFmtP(val) {
  if (val === null || val === undefined || val === '') return '—';
  const num = Number(val);
  if (!Number.isFinite(num)) return '—';
  if (num < 0.0001) return '< 0.0001';
  return num.toFixed(4);
}

function bmIsCcwMode() {
  return typeof isCcwActive === 'function' && Boolean(isCcwActive());
}

function bmEcologicalBannerHtml(guardrailSummaryZh) {
  const extra = guardrailSummaryZh ? `<div style="margin-top:4px;font-size:.83rem;font-weight:400">${escHtml(guardrailSummaryZh)}</div>` : '';
  return `<div class="bm-disclaimer-banner" role="note" data-ecological-disclaimer="1"><strong>⚠️ ${escHtml(BM_ECOLOGICAL_DISCLAIMER)}</strong>${extra}</div>`;
}

function bmIsStrictBinary01Column(col) {
  if (!col || col.dtype_kind !== 'numeric') return false;
  const nUniq = Number(col.n_unique);
  if (!Number.isFinite(nUniq) || nUniq !== 2) return false;

  const allowedTokens = new Set(['0', '1', '0.0', '1.0']);
  if (Array.isArray(col.top_categories) && col.top_categories.length > 0) {
    return col.top_categories.every(item => {
      const rawVal = (item && typeof item === 'object' && 'value' in item) ? item.value : item;
      return allowedTokens.has(String(rawVal ?? '').trim());
    });
  }
  if (col.numeric_summary && typeof col.numeric_summary === 'object'
      && col.numeric_summary.min !== undefined && col.numeric_summary.max !== undefined) {
    const mn = Number(col.numeric_summary.min);
    const mx = Number(col.numeric_summary.max);
    return mn === 0 && mx === 1;
  }
  return col.inferred_role === 'binary_covariate';
}

function bmCollectExcludedModelAndRoleColumns(runData, profile) {
  const ingestManifest = (runData && runData.ingest_manifest && typeof runData.ingest_manifest === 'object')
    ? runData.ingest_manifest
    : {};
  const mapping = (ingestManifest.column_mapping && typeof ingestManifest.column_mapping === 'object')
    ? ingestManifest.column_mapping
    : {};
  const trtCol = String(mapping.treatment_column || (bmEl('map-trt-col') && bmEl('map-trt-col').value) || '').trim();
  const timeCol = String(mapping.time_column || (bmEl('map-time-col') && bmEl('map-time-col').value) || '').trim();
  const outCol = String(mapping.outcome_column || (bmEl('map-out-col') && bmEl('map-out-col').value) || '').trim();
  const idCol = String(mapping.id_column || (profile && profile.id_column_guess) || '').trim();

  const excluded = new Set([
    trtCol,
    timeCol,
    outCol,
    idCol,
    '__subject_id',
    'subject_id',
    'synthetic_case_id',
    'simulation_or_data_label',
    'treatment',
    'treatment_arm',
    'treatment_idx',
    'duration_day',
    'duration_since_landmark_day',
    'event_code',
    'outcome_time',
    'outcome_event',
    'raw_weight',
    'normalized_weight',
    'analysis_weight',
    'tilting_h'
  ].filter(Boolean));

  ['selected_raw_covariates', 'covariate_columns'].forEach(listKey => {
    const arr = mapping[listKey];
    if (Array.isArray(arr)) {
      arr.forEach(item => {
        const s = String(item || '').trim();
        if (s) excluded.add(s);
      });
    }
  });

  if (ingestManifest.covariate_display_labels && typeof ingestManifest.covariate_display_labels === 'object') {
    Object.entries(ingestManifest.covariate_display_labels).forEach(([encKey, lblVal]) => {
      const ek = String(encKey || '').trim();
      const lv = String(lblVal || '').trim();
      if (ek) excluded.add(ek);
      if (lv) {
        excluded.add(lv);
        if (lv.includes(' = ')) excluded.add(lv.split(' = ')[0].trim());
      }
    });
  }

  const protoCovs = runData && runData.normalized_protocol && Array.isArray(runData.normalized_protocol.covariates)
    ? runData.normalized_protocol.covariates
    : [];
  protoCovs.forEach(spec => {
    if (!spec || typeof spec !== 'object') return;
    const cname = String(spec.name || '').trim();
    if (cname) excluded.add(cname);
    const desc = String(spec.description || '').trim();
    const mSrc = desc.match(/^Source column:\s*(.+)$/);
    if (mSrc && mSrc[1].trim()) excluded.add(mSrc[1].trim());
    const mOh = desc.match(/^One-hot indicator\s+(.+?)\s*==\s*'/);
    if (mOh && mOh[1].trim()) excluded.add(mOh[1].trim());
  });

  const diagCovs = runData && runData.diagnostics && Array.isArray(runData.diagnostics.covariates)
    ? runData.diagnostics.covariates
    : [];
  diagCovs.forEach(item => {
    if (typeof item === 'string' && item.trim()) {
      excluded.add(item.trim());
    } else if (item && typeof item === 'object') {
      ['name', 'covariate', 'source_column', 'label'].forEach(k => {
        const v = String(item[k] || '').trim();
        if (v) excluded.add(v);
      });
    }
  });

  if ((!runData || !runData.ingest_manifest) && typeof getSelectedCovariates === 'function') {
    try {
      const uiCovs = getSelectedCovariates();
      if (Array.isArray(uiCovs)) {
        uiCovs.forEach(c => {
          const s = String(c || '').trim();
          if (s) excluded.add(s);
        });
      }
    } catch (_err) {}
  }

  return excluded;
}

function getBenchmarkCandidateNcoColumns(runData) {
  const profile = (typeof STATE !== 'undefined' && STATE && STATE.profile) ? STATE.profile : null;
  const cols = (profile && Array.isArray(profile.columns)) ? profile.columns : [];
  if (!cols.length) return [];

  const excluded = bmCollectExcludedModelAndRoleColumns(runData, profile);

  const candidates = [];
  cols.forEach((col, idx) => {
    const name = String((col && col.name) || '').trim();
    if (!name || excluded.has(name)) return;
    if (/^(ps_|raw_weight__|normalized_weight__)/.test(name)) return;
    if (col.inferred_role === 'identifier' || col.inferred_role === 'constant_or_unusable') return;
    if (!bmIsStrictBinary01Column(col)) return;
    const isRecommendedNco = /^(nco_|negative_control)/i.test(name);
    candidates.push({
      name,
      idx,
      isRecommendedNco,
      isBinary01: true,
      inferred_role: col.inferred_role || ''
    });
  });

  candidates.sort((a, b) => {
    if (a.isRecommendedNco !== b.isRecommendedNco) return a.isRecommendedNco ? -1 : 1;
    return a.idx - b.idx;
  });
  return candidates;
}

function invalidateWizardBenchmarkState() {
  benchmarkReqSeq += 1;
  if (benchmarkAbortController) {
    try { benchmarkAbortController.abort(); } catch (_err) {}
    benchmarkAbortController = null;
  }
  if (typeof STATE !== 'undefined' && STATE) {
    STATE.benchmarkReport = null;
    STATE.benchmarkLoading = false;
  }
  const host = bmEl('bm-results-host');
  if (host) host.innerHTML = '';
  const ncePanel = bmEl('step5-nce-era-panel');
  if (ncePanel) { ncePanel.classList.add('hidden'); ncePanel.open = false; }
  const nceHost = bmEl('bm-nce-results-host');
  if (nceHost) nceHost.innerHTML = '';
  const nceError = bmEl('bm-nce-error');
  if (nceError) { nceError.textContent = ''; nceError.classList.add('hidden'); }
  const formErr = bmEl('bm-form-error');
  if (formErr) {
    formErr.textContent = '';
    formErr.classList.add('hidden');
  }
  const btn = bmEl('btn-run-wizard-benchmark');
  if (btn) {
    btn.disabled = false;
    btn.textContent = '运行目标 RCT 对标与阴性对照体检';
  }
  const drawer = bmEl('step5-benchmark-drawer');
  const shouldHide = (
    typeof BOOT === 'undefined'
    || !BOOT
    || !BOOT.benchmarking_enabled
    || bmIsCcwMode()
    || typeof STATE === 'undefined'
    || !STATE
    || !STATE.lastRun
    || STATE.lastRun.kind === 'grace_period_ccw'
  );
  if (drawer && shouldHide) {
    drawer.classList.add('hidden');
  }
}

function mountWizardBenchmarkDrawer(runData) {
  const drawer = bmEl('step5-benchmark-drawer');
  if (typeof BOOT === 'undefined' || !BOOT || !BOOT.benchmarking_enabled) {
    if (drawer) drawer.classList.add('hidden');
    return;
  }
  if (bmIsCcwMode() || !runData || !runData.run_id || runData.kind === 'grace_period_ccw') {
    invalidateWizardBenchmarkState();
    if (drawer) drawer.classList.add('hidden');
    return;
  }

  invalidateWizardBenchmarkState();
  if (typeof STATE !== 'undefined' && STATE) {
    STATE.benchmarkMountedRunId = runData.run_id;
  }

  const trct = runData.target_rct || (typeof STATE !== 'undefined' && STATE && STATE.selectedRct) || {};
  const nctId = String(trct.nct_id || '').trim();
  const nctBox = bmEl('bm-nct-display');
  if (nctBox) {
    if (nctId) {
      const href = safeRecordHref(trct.record_url || ('https://clinicaltrials.gov/study/' + nctId));
      nctBox.innerHTML = `<a href="${escHtml(href)}" target="_blank" rel="noopener"><code>${escHtml(nctId)}</code> ↗</a>` +
        (trct.brief_title ? ` <span style="color:var(--muted);font-size:.84rem">— ${escHtml(trct.brief_title)}</span>` : '');
    } else {
      nctBox.innerHTML = '<span style="color:#92400e">当前运行未绑定目标 NCT 编号（可返回第 2 步选定目标 RCT）</span>';
    }
  }

  const sel = bmEl('bm-nco-col');
  const hint = bmEl('bm-nco-hint');
  const candidates = getBenchmarkCandidateNcoColumns(runData);
  if (sel) {
    const options = ['<option value="">暂不指定阴性对照列（仅做公开 RCT 对标）</option>'];
    candidates.forEach(c => {
      const tag = c.isRecommendedNco
        ? '（预设二元阴性对照 0/1）'
        : '（未入模二元 0/1 · 仅限方案预指定阴性对照，禁止拿普通基线特征事后充当阴性对照）';
      options.push(`<option value="${escHtml(c.name)}">${escHtml(c.name)}${tag}</option>`);
    });
    sel.innerHTML = options.join('');
    sel.value = '';
  }
  if (hint) {
    if (STATE && STATE.mode === 'simulated_cohort' && !candidates.length) {
      hint.textContent = '当前为无数据模拟预演队列（运行目录无额外未入模二元 0/1 阴性对照结局列），仅执行公开 RCT 结果摘要对标。';
    } else if (!candidates.length) {
      hint.textContent = '已自动剔除主治疗列、生存时间列、主结局列、主体 ID 列、本次全部已入模 PS 协变量及非二元 {0,1} 列；当前无剩余二元候选列，仅执行公开 RCT 对标。' + BM_NCO_METHOD_WARNING + '。';
    } else {
      hint.textContent = '已自动剔除核心暴露/时间/主结局/ID 列、本次全部已纳入 PS 模型的基线协变量及非二元 {0,1} 列。' + BM_NCO_METHOD_WARNING + '。';
    }
  }

  const protocol = runData.normalized_protocol || {};
  const horizonDays = ((protocol.followup || {}).horizon_days || []).map(Number).filter(Number.isFinite);
  const landmark = Number((protocol.time_zero || {}).landmark_day || 0);
  const mainBox = bmEl('bm-nco-main-window');
  if (mainBox) mainBox.textContent = horizonDays.length
    ? `t0 = 0 日 · 地标 ${landmark} 日 · 主结局 [${landmark + 1}, ${Math.max(...horizonDays)}] 日`
    : 't0 = 0 日 · 主结局窗口由服务端锁定校验';

  const useCurated = bmEl('bm-use-curated');
  if (useCurated) useCurated.checked = false;
  const curatedDetails = bmEl('bm-curated-details');
  if (curatedDetails) curatedDetails.open = false;

  if (drawer) drawer.classList.remove('hidden');
  const ncePanel = bmEl('step5-nce-era-panel');
  if (ncePanel) ncePanel.classList.toggle('hidden', !BOOT.nce_era_enabled || !STATE || STATE.mode === 'user_cohort');
}

function onToggleCuratedSummary(checked) {
  const details = bmEl('bm-curated-details');
  if (details && checked) details.open = true;
}

function readCuratedPublishedSummaryFromDom() {
  const toggle = bmEl('bm-use-curated');
  if (!toggle || !toggle.checked) {
    return { enabled: false, summary: null, error: '' };
  }
  const scale = String((bmEl('bm-curated-scale') && bmEl('bm-curated-scale').value) || 'hr').trim().toLowerCase();
  const point = Number(bmEl('bm-curated-point') && bmEl('bm-curated-point').value);
  const lower = Number(bmEl('bm-curated-lower') && bmEl('bm-curated-lower').value);
  const upper = Number(bmEl('bm-curated-upper') && bmEl('bm-curated-upper').value);
  const nTrt = Number(bmEl('bm-curated-ntrt') && bmEl('bm-curated-ntrt').value);
  const nCtrl = Number(bmEl('bm-curated-nctrl') && bmEl('bm-curated-nctrl').value);
  const label = String((bmEl('bm-curated-outcome-label') && bmEl('bm-curated-outcome-label').value) || '').trim();
  const citation = String((bmEl('bm-curated-citation') && bmEl('bm-curated-citation').value) || '').trim();
  const sourceUrl = String((bmEl('bm-curated-url') && bmEl('bm-curated-url').value) || '').trim();

  if (!citation) {
    return { enabled: true, summary: null, error: '手工录入发表文献汇总时，必须填写期刊 / DOI / PMID 出处引用（source_citation）。' };
  }
  if (!label) {
    return { enabled: true, summary: null, error: '请填写已发表文献的主要结局名称（如 Overall Survival 或 3P-MACE）。' };
  }
  if (!['hr', 'rr', 'rd'].includes(scale)) {
    return { enabled: true, summary: null, error: '效应尺度必须为 HR、RR 或 RD。' };
  }
  if (!Number.isFinite(point) || !Number.isFinite(lower) || !Number.isFinite(upper) || !(lower <= point && point <= upper)) {
    return { enabled: true, summary: null, error: '点估计与 95% CI 上下界必须为有效数值，且满足 CI 下界 ≤ 点估计 ≤ CI 上界。' };
  }
  if ((scale === 'hr' || scale === 'rr') && (point <= 0 || lower <= 0 || upper <= 0)) {
    return { enabled: true, summary: null, error: 'HR / RR 比值尺度的点估计与 95% CI 上下界必须严格大于 0。' };
  }
  if (!Number.isInteger(nTrt) || nTrt <= 0 || !Number.isInteger(nCtrl) || nCtrl <= 0) {
    return { enabled: true, summary: null, error: '试验臂与对照臂样本量必须为正整数（仅接受研究级汇总数，严禁个体行数据）。' };
  }
  if (sourceUrl && !/^https?:\/\//i.test(sourceUrl)) {
    return { enabled: true, summary: null, error: '文献外链（可选）仅允许 http:// 或 https:// 协议。' };
  }

  const summary = {
    effect_scale: scale,
    point_estimate: point,
    ci_lower: lower,
    ci_upper: upper,
    n_treatment: nTrt,
    n_control: nCtrl,
    primary_outcome_label: label,
    source_citation: citation
  };
  if (sourceUrl) summary.source_url = sourceUrl;
  return { enabled: true, summary, error: '' };
}

function bmIsStep5Active() {
  if (typeof STATE !== 'undefined' && STATE && STATE.currentStep !== undefined && Number(STATE.currentStep) !== 5) {
    return false;
  }
  const panel5 = bmEl('panel-step-5') || bmEl('step-panel-5');
  if (panel5 && panel5.classList) {
    if (typeof panel5.classList.contains === 'function' && panel5.classList.contains('hidden')) {
      return false;
    }
    if (panel5.classList.hidden === true) {
      return false;
    }
  }
  return true;
}

function isBenchmarkRequestCurrent(targetRun, expectedRunId, expectedMode, expectedSimDesign, reqSeq) {
  return Boolean(
    typeof BOOT !== 'undefined'
    && BOOT
    && BOOT.benchmarking_enabled
    && !bmIsCcwMode()
    && bmIsStep5Active()
    && typeof STATE !== 'undefined'
    && STATE
    && STATE.mode === expectedMode
    && STATE.simDesignMode === expectedSimDesign
    && STATE.currentRunId === expectedRunId
    && STATE.lastRun === targetRun
    && STATE.lastRun
    && STATE.lastRun.run_id === expectedRunId
    && STATE.lastRun.kind !== 'grace_period_ccw'
    && reqSeq === benchmarkReqSeq
  );
}

function _bmGateExplanationZh(code) {
  switch (code) {
    case 'BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH':
      return '四维 PICO-T 方案或主要硬终点未完全对齐（BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH）：即使第 2 步以 confirm_protocol_mismatch / confirm_arm_mismatch 放行了局部探索性 TTE 运行，系统仍严格失败关闭，禁止输出与该目标 RCT 的一致性对标结论。';
    case 'BENCHMARK_BLOCKED_UPSTREAM_DIAGNOSTIC_FAILED':
      return '上游倾向加权或正值性诊断门禁未通过（BENCHMARK_BLOCKED_UPSTREAM_DIAGNOSTIC_FAILED，gate_passed ≠ true）：已失败关闭拒绝目标 RCT 对标，严禁输出任何一致性徽章。';
    case 'BENCHMARK_SCALE_MISMATCH':
      return '效应尺度不匹配（BENCHMARK_SCALE_MISMATCH）：目标 RCT 公开结果效应尺度与当前 TTE 可用估计量尺度无法配对，已失败关闭。';
    case 'BENCHMARK_INVALID_EFFECT_BOUNDS':
    case 'INVALID_EFFECT_BOUNDS':
      return '效应估计区间无效或标准误非正（BENCHMARK_INVALID_EFFECT_BOUNDS）：已失败关闭。';
    case 'NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE':
      return '阴性对照列与已入模倾向得分协变量或核心角色列重叠（NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE）：已被权重平衡的基线协变量严禁充当阴性对照结局，系统已失败关闭。';
    case 'NCO_RISK_WINDOWS_REQUIRED':
    case 'NCO_RISK_WINDOW_INVALID':
    case 'NCO_WINDOW_OUTSIDE_FOLLOWUP':
    case 'NCO_TIME_COLUMN_REQUIRED':
    case 'NCO_TIME_COLUMN_INVALID':
    case 'NCO_T0_MISMATCH':
    case 'NCO_MAIN_WINDOW_UNAVAILABLE':
    case 'NCO_WEIGHTED_COHORT_UNAVAILABLE':
      return '阴性对照时间窗方案未通过服务端核验：请明确预设相对 t0 的正数日时间列及闭区间，且不得越出已锁定主结局随访期；失败请求不产生正向徽章或新报告。';
    case 'NCO_WINDOW_RESLICE_PROHIBITED':
      return '同一运行中同一阴性对照列的风险时间窗已预设锁定（NCO_WINDOW_RESLICE_PROHIBITED）：严禁反复重切起止时间窗以防事后筛选与小单元格差分泄露。';
    case 'RUN_ROLE_OVERRIDE_PROHIBITED':
      return '严禁覆盖已绑定运行的治疗/权重/结局等持久化角色列（RUN_ROLE_OVERRIDE_PROHIBITED）：携带 run_id 对标时角色与权重由服务端产物强锁定，已失败关闭。';
    case 'RUN_SESSION_MISMATCH':
      return '运行与会话归属不匹配（RUN_SESSION_MISMATCH）：显式传入的 session_id 与该 run_id 绑定的源会话不一致，已失败关闭。';
    case 'IPD_NOT_ACCEPTED':
      return '严禁提交个体患者行数据（IPD_NOT_ACCEPTED）：对标接口严格要求 ipd_used=false，已失败关闭。';
    case 'BENCHMARKING_FEATURE_DISABLED':
      return '目标 RCT 对标与阴性对照模块当前已通过 EMULATRX_ENABLE_BENCHMARKING 关闭。';
    default:
      return '目标 RCT 对标请求触发失败关闭门禁，未输出任何一致性结论。';
  }
}

function _renderSourceReceiptCardHtml(receipt, guardrailSummaryZh) {
  const r = receipt || {};
  const sourceMode = String(r.source_mode || 'clinicaltrials_results_section');
  const modeLabel = sourceMode === 'curated_published_summary'
    ? '已公开发表文献汇总（curated_published_summary）'
    : 'ClinicalTrials.gov 公开结构化结果（clinicaltrials_results_section）';
  const rawUrl = String(r.source_url || '').trim();
  const safeHref = safeRecordHref(rawUrl);
  const urlHtml = safeHref !== '#'
    ? `<a href="${escHtml(safeHref)}" target="_blank" rel="noopener">${escHtml(rawUrl)} ↗</a>`
    : (rawUrl ? '<a href="#" aria-disabled="true">非 HTTP(S) 链接已安全拦截</a>' : '<span>无外部 HTTP(S) 链接</span>');
  return `
    <article class="bm-card" data-benchmark-card="receipt">
      <h4>卡片 A · 公开来源收据与生态探索免责横幅</h4>
      ${bmEcologicalBannerHtml(guardrailSummaryZh)}
      <div class="metric-pills" style="margin:8px 0">
        <span class="metric-pill">目标试验：${escHtml(r.nct_id || '—')}</span>
        <span class="metric-pill">ipd_used: false</span>
        <span class="metric-pill">来源模式：${escHtml(sourceMode)}</span>
      </div>
      <div class="scroll">
        <table>
          <tbody>
            <tr><th>目标试验 NCT</th><td><code>${escHtml(r.nct_id || '—')}</code> ${r.official_title ? `— ${escHtml(r.official_title)}` : ''}</td></tr>
            <tr><th>公开数据来源</th><td>${escHtml(modeLabel)} · ${urlHtml}</td></tr>
            <tr><th>文献出处 Citation</th><td>${r.source_citation ? escHtml(r.source_citation) : '<span style="color:var(--muted)">注册库公开结构化摘要（未附额外期刊引用）</span>'}</td></tr>
            <tr><th>主要终点与随访窗</th><td>${escHtml(r.primary_outcome_title || '—')}${r.primary_outcome_timeframe ? `（${escHtml(r.primary_outcome_timeframe)}）` : ''}</td></tr>
            <tr><th>SHA-256 来源收据</th><td><code>${escHtml(r.payload_sha256 || '—')}</code></td></tr>
            <tr><th>个体患者数据红线</th><td><code>ipd_used: false</code>（仅研究层面汇总统计，零个体行记录）</td></tr>
          </tbody>
        </table>
      </div>
    </article>
  `;
}

function _renderDuplicateAndSmdCardHtml(report, ncoBiasDetected, nceRed, consistencyAllowed) {
  const comp = report.effect_comparison || {};
  const scale = String(comp.effect_scale || 'hr').toUpperCase();
  const rwd = comp.rwd || {};
  const rct = comp.rct || {};
  const dir = comp.regulatory_direction_agreement || {};
  const pi = Array.isArray(comp.prediction_interval_95) ? comp.prediction_interval_95 : [null, null];
  const inTargetCi = (
    Number.isFinite(Number(rwd.point_estimate))
    && Number.isFinite(Number(rct.ci_lower))
    && Number.isFinite(Number(rct.ci_upper))
    && Number(rwd.point_estimate) >= Number(rct.ci_lower)
    && Number(rwd.point_estimate) <= Number(rct.ci_upper)
  );

  const renderMetricBadge = (passed, passText, failText) => {
    if (ncoBiasDetected) {
      return `<span class="bm-badge bm-badge-greyed" data-badge-invalidated="nco_bias">${escHtml(BM_GREYED_BADGE_TEXT)}</span>`;
    }
    if (nceRed) {
      return '<span class="bm-badge bm-badge-greyed" data-badge-invalidated="nce_bias">NCE / 年代 / 访视频次诊断红灯，一致性徽章置灰</span>';
    }
    if (report.negative_control_window_comparability === 'incomparable') {
      return `<span class="bm-badge bm-badge-greyed" data-badge-invalidated="nco_window">${escHtml(BM_NCO_WINDOW_INCOMPARABLE)}</span>`;
    }
    if (!consistencyAllowed) {
      return `<span class="bm-badge bm-badge-greyed" data-badge-invalidated="nco_inconclusive">阴性对照未获充分排除结论，一致性徽章置灰保留</span>`;
    }
    if (passed) {
      return `<span class="bm-badge bm-badge-ok" data-rct-duplicate-badge="pass">${escHtml(passText)}（仅统计接近）</span>`;
    }
    return `<span class="bm-badge bm-badge-warn" data-rct-duplicate-badge="diverged">${escHtml(failText)}</span>`;
  };

  const baseComp = report.baseline_comparability || {};
  const baseRows = Array.isArray(baseComp.rows) ? baseComp.rows : [];
  const maxSmdScale = Math.max(
    0.5,
    ...baseRows.map(row => (Number.isFinite(Number(row.smd_approx)) ? Math.abs(Number(row.smd_approx)) : 0))
  );
  const threshPct = Math.min(100, (0.20 / maxSmdScale) * 100).toFixed(1);

  const smdBarsHtml = baseRows.length
    ? baseRows.map(row => {
        const rawSmd = Number(row.smd_approx);
        const absSmd = Number.isFinite(rawSmd) ? Math.abs(rawSmd) : null;
        const widthPct = absSmd === null ? 100 : Math.min(100, Math.max(2, (absSmd / maxSmdScale) * 100));
        const shifted = Boolean(row.transportability_shift_flag);
        const rwdDesc = row.kind === 'binary'
          ? `${(Number(row.rwd_proportion) * 100).toFixed(1)}%`
          : `${bmFmt(row.rwd_mean, 1)} ± ${bmFmt(row.rwd_sd, 1)}`;
        const rctDesc = row.kind === 'binary'
          ? `${(Number(row.rct_proportion) * 100).toFixed(1)}%`
          : `${bmFmt(row.rct_mean, 1)} ± ${bmFmt(row.rct_sd, 1)}`;
        return `
          <div class="bm-smd-row" data-smd-approx-bar="1">
            <div><strong><code>${escHtml(row.covariate)}</code></strong><br><small style="color:var(--muted)">本队列 ${escHtml(rwdDesc)} vs RCT ${escHtml(rctDesc)}</small></div>
            <div class="bm-smd-track" title="|SMD_approx| 阈值 0.20">
              <i class="bm-smd-fill ${shifted ? 'shifted' : ''}" style="width:${widthPct.toFixed(1)}%"></i>
              <span class="bm-smd-thresh" style="left:${threshPct}%"></span>
            </div>
            <div style="text-align:right;font-size:.84rem">
              <code>|SMD_approx| = ${absSmd === null ? '∞' : absSmd.toFixed(3)}</code><br>
              <small style="color:${shifted ? '#b45309' : '#0f766e'}">${shifted ? '⚠ 人群可运输性偏移 (≥0.20)' : '✓ 可运输性接近 (<0.20)'}</small>
            </div>
          </div>
        `;
      }).join('')
    : '<p style="font-size:.88rem;color:var(--muted);margin:6px 0">当前公开结果摘要或虚拟队列未提供共同可比基线特征均值/比例（不影响下方研究级效应尺度对标）。</p>';

  return `
    <article class="bm-card" data-benchmark-card="duplicate">
      <h4>卡片 B · 基线可运输性 <code>SMD_approx</code> 偏移条与 RCT-DUPLICATE 三项对标指标</h4>
      <div style="margin-bottom:12px">
        <strong>1. RWD vs 目标 RCT 基线可运输性近似偏移（<code>|SMD_approx|</code>，虚线阈值 = 0.20）</strong>
        ${smdBarsHtml}
        ${baseComp.interpretation_zh ? `<p style="font-size:.83rem;color:var(--muted);margin:6px 0 0">${escHtml(baseComp.interpretation_zh)}</p>` : ''}
      </div>
      <div>
        <strong>2. 目标 RCT 公开汇总 vs 本次加权 TTE 效应对比（尺度：<code>${escHtml(scale)}</code>）</strong>
        <div class="field-grid" style="margin:8px 0">
          <div class="sample-card">
            <small style="color:var(--muted)">目标 RCT 公开结果估计</small>
            <div style="font-size:1.06rem;font-weight:700;margin-top:2px">${escHtml(scale)} = ${bmFmt(rct.point_estimate)} <span style="font-weight:400;font-size:.9rem">(95% CI [${bmFmt(rct.ci_lower)}, ${bmFmt(rct.ci_upper)}])</span></div>
          </div>
          <div class="sample-card">
            <small style="color:var(--muted)">本次加权 TTE 估计</small>
            <div style="font-size:1.06rem;font-weight:700;margin-top:2px">${escHtml(scale)} = ${bmFmt(rwd.point_estimate)} <span style="font-weight:400;font-size:.9rem">(95% CI [${bmFmt(rwd.ci_lower)}, ${bmFmt(rwd.ci_upper)}])</span></div>
          </div>
        </div>
        <div class="scroll">
          <table>
            <thead>
              <tr><th>RCT-DUPLICATE 对标维度</th><th>统计量明细</th><th>对标状态徽章（受阴性对照熔断约束）</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>① 统计显著性与方向一致性</strong></td>
                <td>TTE: <code>${escHtml(dir.rwd_direction || '—')}</code> vs RCT: <code>${escHtml(dir.rct_direction || '—')}</code>${dir.non_inferiority_agreement ? ` · 非劣效界值 (${bmFmt(dir.non_inferiority_agreement.ni_margin, 2)}) 一致: <code>${escHtml(String(dir.non_inferiority_agreement.agree))}</code>` : ''}</td>
                <td>${renderMetricBadge(Boolean(dir.agree), '显著性方向一致', '显著性方向不一致')}</td>
              </tr>
              <tr>
                <td><strong>② 点估计落入 95% 预测区间 / 目标 CI</strong></td>
                <td>95% 预测区间 PI: <code>[${bmFmt(pi[0])}, ${bmFmt(pi[1])}]</code> · 落入目标 95% CI: <code>${inTargetCi ? '是' : '否'}</code></td>
                <td>${renderMetricBadge(Boolean(comp.estimate_within_95_pi), '落入 95% 预测区间', '超出 95% 预测区间')}</td>
              </tr>
              <tr>
                <td><strong>③ 标准化差异 <code>Z_diff</code></strong></td>
                <td><code>Z_diff = ${bmFmt(comp.standardized_difference_z)}</code> · <code>p_diff = ${bmFmtP(comp.p_difference)}</code>（阈值 <code>|Z_diff| &lt; 1.96</code>）</td>
                <td>${renderMetricBadge(Boolean(comp.standardized_difference_within_196), '|Z_diff| < 1.96 无显著差异', '|Z_diff| ≥ 1.96 存在显著差异')}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </article>
  `;
}

function bmFmtSmallCell(val) {
  if (val === null || val === undefined || val === '') return '—';
  if (val === 'suppressed_complementary') return '互补遮蔽';
  if (typeof val === 'number' && Number.isFinite(val) && val < 5) return '<5';
  return String(val);
}

function _bmExtractWindowAlerts(report) {
  if (!report || typeof report !== 'object') return [];
  if (Array.isArray(report.negative_control_window_alerts) && report.negative_control_window_alerts.length) {
    return report.negative_control_window_alerts.filter(item => item && typeof item === 'object');
  }
  const windows = Array.isArray(report.negative_control_windows) ? report.negative_control_windows : [];
  return windows
    .filter(w => w && w.diagnostic && w.diagnostic.residual_confounding_alert === true)
    .map(w => ({
      label: (w.window || {}).label,
      start_day: (w.window || {}).start_day,
      end_day: (w.window || {}).end_day,
      alert_code: w.diagnostic.alert_code || w.diagnostic.gate_code,
      estimate: w.diagnostic.estimate,
      p_nco: w.diagnostic.p_nco
    }));
}

function _renderNegativeControlCardHtml(nco, fullPeriodRed, windowRed, selectedNcoCol, report) {
  const receipt = report && report.negative_control_time_receipt;
  const windows = report && Array.isArray(report.negative_control_windows) ? report.negative_control_windows : [];
  const windowReceiptHtml = receipt ? `
    <div data-nco-time-receipt="1" style="margin:8px 0;padding:8px;background:#f8fafc">
      <strong>预设 NCO 风险时间窗收据</strong>
      <p>本收据记录研究者本次显式声明的窗口，不构成结果前独立冻结证明。</p>
      <p>治疗列 <code>${escHtml(receipt.treatment_col || '')}</code> · NCO 列 <code>${escHtml(receipt.negative_control_outcome_col || '')}</code> · 时间列 <code>${escHtml(receipt.negative_control_time_col || '')}</code></p>
      <p>t0 = ${escHtml(receipt.t0_day)} 日 · 主结局 [${escHtml((receipt.main_outcome_window_days || [])[0])}, ${escHtml((receipt.main_outcome_window_days || [])[1])}] 日 · 运行 SHA-256 <code>${escHtml(receipt.run_sha256 || '')}</code></p>
      <p>${escHtml(report.negative_control_window_message_zh || '')}</p>
      ${report.prior_negative_control_alert_preserved ? '<p><strong>本运行先前的 NCO 红灯已保留；切换窗口不能撤销该告警。</strong></p>' : ''}
      ${windows.map(w => {
        const d = w.diagnostic || {}, span = w.window || {}, rs = w.risk_set || {};
        const isWinRed = Boolean(d.residual_confounding_alert === true || d.alert_code === 'NEGATIVE_CONTROL_BIAS_DETECTED');
        const riskSetText = rs.n_at_risk_treated !== undefined
          ? ` · 风险集（试验/对照）${escHtml(bmFmtSmallCell(rs.n_at_risk_treated))} / ${escHtml(bmFmtSmallCell(rs.n_at_risk_control))}${rs.small_cell_suppressed ? '（小单元格已遮蔽）' : ''}${rs.sparse_risk_set_denominator ? '（稀疏分母警示）' : ''}`
          : '';
        const pText = d.p_nco !== undefined && d.p_nco !== null ? ` · p = ${bmFmtP(d.p_nco)}` : '';
        const alertTag = isWinRed ? ' · <strong>🔴 时间窗红灯（NEGATIVE_CONTROL_BIAS_DETECTED）</strong>' : '';
        return `<p data-nco-window="${escHtml(span.label || '')}"${isWinRed ? ' data-nco-window-alert="1" class="bm-lamp-red"' : ''}><strong>${escHtml(span.label || '')} [${escHtml(span.start_day)}, ${escHtml(span.end_day)}] 日</strong> · ${escHtml(d.status || '')}${alertTag}${riskSetText} · 事件数（试验/对照）${escHtml(bmFmtSmallCell(d.events_treated))} / ${escHtml(bmFmtSmallCell(d.events_control))} · ${escHtml((d.primary_estimand || '—').toUpperCase())} ${bmFmt(d.estimate)} · 95% CI [${bmFmt(d.ci_lower)}, ${bmFmt(d.ci_upper)}]${pText} · ${escHtml(d.message_zh || '')}</p>`;
      }).join('')}
    </div>` : '';
  if (!nco) {
    return `
      <article class="bm-card" data-benchmark-card="nco">
        <h4>卡片 C · 阴性对照结局（NCO）残余混杂体检卡</h4>
        <p style="margin:6px 0;color:var(--muted)">本次对标未指定阴性对照结局列。由于已观测协变量加权平衡（<code>|SMD| ≤ 0.10</code>）无法排除隐藏未测混杂，建议在上方下拉框中点选一个与治疗无直接因果效应的二元阴性对照列执行残余偏倚体检。</p>
        ${windowReceiptHtml}
      </article>
    `;
  }

  const colLabel = selectedNcoCol ? `（列：<code>${escHtml(selectedNcoCol)}</code>）` : '';
  if (nco.status === 'invalid_negative_control' || nco.status === 'insufficient_events_inconclusive') {
    const title = nco.status === 'invalid_negative_control'
      ? '🟡 阴性对照列格式不合法（非二元 0/1 或列缺失）'
      : '🟡 阴性对照事件数稀疏（任一臂 < 5 例，体检无结论）';
    return `
      <article class="bm-card" data-benchmark-card="nco">
        <h4>卡片 C · 阴性对照结局（NCO）残余混杂体检卡 ${colLabel}</h4>
        <div class="bm-lamp-amber" role="status" data-full-period-nco-status="inconclusive">
          <strong>${title}</strong>
          <p style="margin:6px 0 0">${escHtml(nco.message_zh || nco.gate_code || '')}</p>
          ${nco.events_treated !== undefined ? `<p style="margin:4px 0 0;font-size:.84rem">试验臂事件数：${escHtml(bmFmtSmallCell(nco.events_treated))} · 对照臂事件数：${escHtml(bmFmtSmallCell(nco.events_control))}</p>` : ''}
        </div>
        ${windowReceiptHtml}
      </article>
    `;
  }

  const estimand = String(nco.primary_estimand || 'rr').toUpperCase();
  const windowIncomparable = report && report.negative_control_window_comparability === 'incomparable';
  const windowInconclusive = windows.some(w => !w.diagnostic || w.diagnostic.status !== 'evaluated');
  const lampClass = fullPeriodRed
    ? 'bm-lamp-red'
    : ((windowIncomparable || windowInconclusive) && !windowRed ? 'bm-lamp-amber' : 'bm-lamp-green');
  const lampTitle = fullPeriodRed
    ? '🔴 全周期红灯告警：检出显著残余未测混杂信号（NEGATIVE_CONTROL_BIAS_DETECTED）'
    : (windowRed
        ? '🟢 全周期探针未报警（注意：下方预设子时间窗已触发红灯告警，正向一致性徽章已熔断置灰）'
        : (windowInconclusive
            ? '🟡 至少一个预设窗口事件稀疏，NCO 无结论'
            : (windowIncomparable
                ? '🟡 时间窗不可比：探针结果不可外推至主结局全随访期'
                : '🟢 绿灯（探针未报警）：阴性对照加权 95% CI 覆盖无效值（不等于证明零未测混杂）')));

  return `
    <article class="bm-card" data-benchmark-card="nco">
      <h4>卡片 C · 阴性对照结局（NCO）残余混杂体检卡 ${colLabel}</h4>
      <div class="${lampClass}" role="${fullPeriodRed ? 'alert' : 'status'}" data-full-period-nco-status="${fullPeriodRed ? 'alerted' : 'not_alerted'}">
        <strong>${lampTitle}</strong>
        <div class="metric-pills" style="margin:8px 0">
          <span class="metric-pill">加权 ${escHtml(estimand)} = ${bmFmt(nco.estimate)}</span>
          <span class="metric-pill">95% CI [${bmFmt(nco.ci_lower)}, ${bmFmt(nco.ci_upper)}]</span>
          <span class="metric-pill">p = ${bmFmtP(nco.p_nco)}</span>
          ${nco.risk_metrics_suppressed ? '<span class="metric-pill">风险与效应数值因小单元格互补遮蔽已隐去</span>' : ''}
          ${nco.events_treated !== undefined ? `<span class="metric-pill">事件数（试验/对照）：${escHtml(bmFmtSmallCell(nco.events_treated))} / ${escHtml(bmFmtSmallCell(nco.events_control))}</span>` : ''}
        </div>
        <p style="margin:6px 0 0">${escHtml(nco.message_zh || '')}</p>
        ${fullPeriodRed ? `<p style="margin:6px 0 0;font-weight:700">⚡ 联动熔断已触发：上方卡片 B 的所有“一致性”徽章已强制置灰失效（<code>${escHtml(BM_GREYED_BADGE_TEXT)}</code>）。</p>` : ''}
        ${!fullPeriodRed && windowRed ? `<p style="margin:6px 0 0;font-weight:700">⚡ 子时间窗告警联动熔断：全周期 NCO 未报警，但预设子时间窗检出残余混杂告警，上方卡片 B 的一致性徽章已强制置灰失效（<code>${escHtml(BM_GREYED_BADGE_TEXT)}</code>）。</p>` : ''}
      </div>
      ${windowReceiptHtml}
    </article>
  `;
}

function renderWizardBenchmarkOutcome(report, opts) {
  const options = opts || {};
  const httpOk = options.httpOk !== false;
  const selectedNcoCol = String(options.selectedNcoCol || '').trim();
  const body = report || {};
  const guardZh = (body.interpretive_guardrail && body.interpretive_guardrail.summary_zh) || '';
  const code = String(body.gate_code || body.error_code || body.code || '').trim();

  if (code === 'BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION' || body.status === 'unavailable_no_public_results') {
    return `
      <div class="bm-cards-grid">
        <div class="gate-bad" role="alert" data-benchmark-unavailable="no_results_section">
          <strong>🛑 ${escHtml(BM_NO_RESULTS_TITLE)}（<code>${escHtml(code || 'BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION')}</code>）</strong>
          <p style="margin:6px 0">${escHtml(body.message_zh || '')}</p>
          <p style="margin:6px 0;font-size:.88rem">系统严格拒绝输出任何虚假一致性徽章。若该试验已在同行评议期刊发表研究级汇总效应（HR / RR / RD、95% CI 与双臂样本量），请展开上方<strong>「手工录入已公开发表文献汇总结果（需附期刊/DOI/PMID 出处引用）」</strong>折叠表单补充后重新对标（全程保持 <code>ipd_used=false</code>）。</p>
        </div>
        ${body.source_receipt ? _renderSourceReceiptCardHtml(body.source_receipt, guardZh) : bmEcologicalBannerHtml(guardZh)}
      </div>
    `;
  }

  if (!httpOk || body.status !== 'benchmarked' || !body.effect_comparison) {
    const explain = _bmGateExplanationZh(code);
    const detailMsg = body.message_zh || body.error || '';
    return `
      <div class="bm-cards-grid">
        <div class="gate-bad" role="alert" data-benchmark-blocked="${escHtml(code || body.status || 'blocked')}">
          <strong>🛑 对标门禁失败关闭${code ? `（<code>${escHtml(code)}</code>）` : ''}</strong>
          <p style="margin:6px 0">${escHtml(explain)}</p>
          ${detailMsg && detailMsg !== explain ? `<p style="margin:6px 0;font-size:.88rem">${escHtml(detailMsg)}</p>` : ''}
        </div>
        ${body.source_receipt ? _renderSourceReceiptCardHtml(body.source_receipt, guardZh) : bmEcologicalBannerHtml(guardZh)}
      </div>
    `;
  }

  const nco = body.negative_control || null;
  const fullPeriodNco = (body.negative_control_full_period && typeof body.negative_control_full_period === 'object')
    ? body.negative_control_full_period
    : nco;
  const fullPeriodRed = Boolean(
    (fullPeriodNco && (
      fullPeriodNco.residual_confounding_alert === true
      || fullPeriodNco.bias_detected === true
      || fullPeriodNco.alert_code === 'NEGATIVE_CONTROL_BIAS_DETECTED'
      || fullPeriodNco.gate_code === 'NEGATIVE_CONTROL_BIAS_DETECTED'
    ))
    || code === 'NEGATIVE_CONTROL_BIAS_DETECTED'
  );
  const windowAlerts = _bmExtractWindowAlerts(body);
  const windowRed = Boolean(body.window_level_residual_confounding_alert === true || windowAlerts.length > 0);
  const ncoBiasDetected = Boolean(
    fullPeriodRed
    || windowRed
    || body.negative_control_any_alert === true
  );
  const nceReceipt = body.nce_era_guard && typeof body.nce_era_guard === 'object' ? body.nce_era_guard : null;
  const nceRed = Boolean(nceReceipt && nceReceipt.alert === true);
  const ncoInconclusiveOrInvalid = Boolean(
    nco && (
      nco.inconclusive_warning === true
      || nco.status === 'insufficient_events_inconclusive'
      || nco.status === 'invalid_negative_control'
    )
  );
  const consistencyAllowed = Boolean(body.consistency_conclusion_allowed === true && !ncoBiasDetected && !nceRed && !ncoInconclusiveOrInvalid);

  const windowAlertDesc = windowAlerts.map(a => {
    const spanTxt = (a.start_day !== undefined && a.end_day !== undefined) ? ` [${a.start_day}, ${a.end_day}] 日` : '';
    if (a.risk_metrics_suppressed || ((a.p_nco === undefined || a.p_nco === null) && (a.estimate === undefined || a.estimate === null))) {
      return `${a.label || 'window'}${spanTxt}（风险与效应数值因小单元格互补遮蔽已隐去）`;
    }
    const estTxt = (a.estimate !== undefined && a.estimate !== null) ? `，估计值 = ${bmFmt(a.estimate)}` : '';
    return `${a.label || 'window'}${spanTxt}（p = ${bmFmtP(a.p_nco)}${estTxt}）`;
  }).join('；');

  let redCircuitBreakerBanner = '';
  if (fullPeriodRed) {
    const fullPFrag = (fullPeriodNco && fullPeriodNco.p_nco !== undefined && fullPeriodNco.p_nco !== null)
      ? `（<code>p = ${bmFmtP(fullPeriodNco.p_nco)}</code>）`
      : '（精确风险与效应数值因小单元格互补遮蔽已隐去）';
    redCircuitBreakerBanner = `<div class="bm-nco-red-banner" role="alert" data-nco-bias-alert="1" data-nco-alert-scope="${windowRed ? 'full_period_and_window' : 'full_period'}">
         <strong>🚨 红色残余混杂告警（<code>NEGATIVE_CONTROL_BIAS_DETECTED</code>）：预设阴性对照检出显著未测混杂偏移！</strong>
         <p style="margin:6px 0 0">尽管第 4 步已观测基线协变量加权后 <code>|SMD|</code> 达标通过，全周期阴性对照结局在加权后仍显著偏离无效值${fullPFrag}，强烈提示存在隐藏未测混杂（如未记录衰弱、健康使用者或监测偏倚）。系统已触发联动熔断：<strong>${escHtml(BM_GREYED_BADGE_TEXT)}</strong>。</p>
       </div>`;
  } else if (windowRed) {
    redCircuitBreakerBanner = `<div class="bm-nco-red-banner" role="alert" data-nco-bias-alert="1" data-nco-alert-scope="window">
         <strong>🚨 预设时间窗红色残余混杂告警（<code>NEGATIVE_CONTROL_BIAS_DETECTED</code>）：子时间窗检出显著未测混杂或监测时序偏移！</strong>
         <p style="margin:6px 0 0">全周期阴性对照本身未报警，但以下预设子时间窗显著偏离无效值：<code>${escHtml(windowAlertDesc || '时间窗红灯')}</code>。系统已按失败关闭原则触发联动熔断：<strong>${escHtml(BM_GREYED_BADGE_TEXT)}</strong>。</p>
       </div>`;
  } else if (ncoBiasDetected) {
    redCircuitBreakerBanner = `<div class="bm-nco-red-banner" role="alert" data-nco-bias-alert="1" data-nco-alert-scope="prior_preserved">
         <strong>🚨 红色残余混杂告警（<code>NEGATIVE_CONTROL_BIAS_DETECTED</code>）：本运行存在已保留的历史残余混杂告警！</strong>
         <p style="margin:6px 0 0">系统已按失败关闭原则保留既有残余混杂告警并触发联动熔断：<strong>${escHtml(BM_GREYED_BADGE_TEXT)}</strong>。</p>
       </div>`;
  }

  return `
    <div class="bm-cards-grid">
      ${redCircuitBreakerBanner}
      ${nceRed ? '<div class="bm-nco-red-banner" role="alert"><strong>NCE / 年代 / 访视频次诊断红灯：正向一致性徽章已置灰。</strong></div>' : ''}
      ${_renderSourceReceiptCardHtml(body.source_receipt, guardZh)}
      ${_renderDuplicateAndSmdCardHtml(body, ncoBiasDetected, nceRed, consistencyAllowed)}
      ${_renderNegativeControlCardHtml(nco, fullPeriodRed, windowRed, selectedNcoCol, body)}
      ${nceReceipt ? renderNceEraReceipt(nceReceipt) : ''}
    </div>
  `;
}

function renderNceEraReceipt(receipt) {
  const nce = receipt.nce_association || {};
  const era = receipt.calendar_era || {};
  const assessment = receipt.assessment || {};
  const arms = assessment.arms || {};
  const eraRows = (era.strata || []).map(s => {
    const cells = s.cells || {};
    const formatCell = c => c && c.risk !== null && c.risk !== undefined
      ? `${escHtml(c.events)}/${escHtml(c.n)} = ${bmFmt(c.risk)}` : escHtml(c && c.events !== undefined ? c.events : '—');
    return `<tr><td>${escHtml(s.era)}</td><td>${formatCell(cells.control)}</td><td>${formatCell(cells.treated)}</td><td>${escHtml(s.label)}</td></tr>`;
  }).join('');
  return `<section class="${receipt.alert ? 'bm-nco-red-banner' : 'bm-readonly-field'}" data-nce-era-card="1">
    <h3>基线前 NCE 暴露诊断卡</h3>
    <p>RD_NCE ${bmFmt(nce.rd_nce, 6)} · SE ${bmFmt(nce.standard_error, 6)} · z ${bmFmt(nce.z_statistic)} · p ${bmFmtP(nce.p_value)}</p>
    <h3>日历年代 &amp; 访视频次比体检表</h3>
    <table><thead><tr><th>年代</th><th>对照事件/人数</th><th>治疗事件/人数</th><th>解释</th></tr></thead><tbody>${eraRows}</tbody></table>
    <p>历史比 RR ${bmFmt(era.naive_historical_rr)} · 同期比 RR ${bmFmt(era.concurrent_rr)} · visit_rate_ratio ${bmFmt(assessment.visit_rate_ratio)}</p>
    <p>平均发现延迟：治疗 ${bmFmt(arms.treated && arms.treated.mean_detection_delay_days)} 天，对照 ${bmFmt(arms.control && arms.control.mean_detection_delay_days)} 天。</p>
    <p>真实事件 RD ${bmFmt(assessment.true_risk_difference, 6)} · 按访视检出 RD ${bmFmt(assessment.visit_detected_risk_difference, 6)}。</p>
    <p><strong>${escHtml(receipt.notice_zh)}</strong> 无自动因果效应扣减。</p>
  </section>`;
}

async function runWizardNceEraGuard() {
  if (typeof BOOT === 'undefined' || !BOOT || !BOOT.nce_era_enabled || !STATE || STATE.mode === 'user_cohort') return;
  const error = bmEl('bm-nce-error');
  const host = bmEl('bm-nce-results-host');
  if (error) { error.textContent = ''; error.classList.add('hidden'); }
  const val = id => String((bmEl(id) && bmEl(id).value) || '').trim();
  try {
    const rows = JSON.parse(val('bm-nce-rows'));
    const payload = {
      project_mode: 'synthetic_only',
      protocol: {
        t0_day: Number(val('bm-nce-t0')),
        nce_window: {start_day: Number(val('bm-nce-start')), end_day: Number(val('bm-nce-end'))},
        nce_exclusion_rationale: val('bm-nce-rationale'),
        alert_thresholds: {
          nce_alpha: Number(val('bm-nce-alpha')),
          max_abs_nce_rd: Number(val('bm-nce-max-rd')),
          max_visit_rate_ratio: Number(val('bm-nce-max-vrr'))
        }
      }, rows
    };
    const explicitRunId = val('bm-nce-run-id');
    if (explicitRunId) payload.run_id = explicitRunId;
    else if (STATE.currentRunId && STATE.lastRun && STATE.lastRun.kind === 'synthetic_tte') payload.run_id = STATE.currentRunId;
    const required = ['bm-nce-t0', 'bm-nce-start', 'bm-nce-end', 'bm-nce-alpha', 'bm-nce-max-rd', 'bm-nce-max-vrr'];
    if (required.some(id => !val(id))) throw new Error('请显式填写所有 NCE 窗口和协议告警阈值。');
    const response = await fetch('/api/v1/tte/nce-era-guard', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    const result = await response.json();
    if (!response.ok) throw new Error(`${result.error_code || 'NCE_ERA_ERROR'}: ${result.message || '体检失败'}`);
    let effectiveResult = result;
    if (STATE && STATE.benchmarkReport) {
      const prior = STATE.benchmarkReport.nce_era_guard;
      if (prior && prior.alert) {
        effectiveResult = result.alert ? {...result, alert_codes: [...new Set([...(prior.alert_codes || []), ...(result.alert_codes || [])])], prior_nce_era_alert_preserved: true} : prior;
      }
      STATE.benchmarkReport.nce_era_guard = effectiveResult;
      if (effectiveResult.alert) {
        STATE.benchmarkReport.nce_era_alert_preserved = true;
        STATE.benchmarkReport.consistency_conclusion_allowed = false;
        STATE.benchmarkReport.benchmark_badges_enabled = false;
      }
      const benchmarkHost = bmEl('bm-results-host');
      if (benchmarkHost) benchmarkHost.innerHTML = renderWizardBenchmarkOutcome(STATE.benchmarkReport, {httpOk: true});
    }
    if (host) host.innerHTML = renderNceEraReceipt(effectiveResult);
  } catch (err) {
    if (error) { error.textContent = String(err); error.classList.remove('hidden'); }
  }
}

async function runWizardBenchmark() {
  if (typeof BOOT === 'undefined' || !BOOT || !BOOT.benchmarking_enabled) return;
  if (bmIsCcwMode()) return;
  if (typeof STATE === 'undefined' || !STATE || !STATE.lastRun || !STATE.currentRunId) return;
  if (STATE.lastRun.kind === 'grace_period_ccw') return;

  const formErr = bmEl('bm-form-error');
  if (formErr) {
    formErr.textContent = '';
    formErr.classList.add('hidden');
  }

  const curatedCheck = readCuratedPublishedSummaryFromDom();
  if (curatedCheck.error) {
    if (formErr) {
      formErr.textContent = curatedCheck.error;
      formErr.classList.remove('hidden');
    }
    return;
  }

  const targetRun = STATE.lastRun;
  const expectedRunId = STATE.currentRunId;
  const expectedMode = STATE.mode;
  const expectedSimDesign = STATE.simDesignMode;
  const selectedNcoCol = String((bmEl('bm-nco-col') && bmEl('bm-nco-col').value) || '').trim();
  let ncoTimePlan = null;
  if (selectedNcoCol) {
    const timeCol = String((bmEl('bm-nco-time-col') && bmEl('bm-nco-time-col').value) || '').trim();
    const readDay = id => {
      const raw = String((bmEl(id) && bmEl(id).value) || '').trim();
      const day = Number(raw);
      return raw && Number.isSafeInteger(day) && day > 0 ? day : null;
    };
    const shortStart = readDay('bm-nco-short-start'), shortEnd = readDay('bm-nco-short-end');
    const longEnabled = Boolean(bmEl('bm-nco-long-enabled') && bmEl('bm-nco-long-enabled').checked);
    const longStart = longEnabled ? readDay('bm-nco-long-start') : null;
    const longEnd = longEnabled ? readDay('bm-nco-long-end') : null;
    if (!timeCol || shortStart === null || shortEnd === null || shortStart > shortEnd
        || (longEnabled && (longStart === null || longEnd === null || longStart > longEnd || longStart <= shortEnd))) {
      if (formErr) {
        formErr.textContent = '请先显式预设 NCO 时间列、短窗边界及可选长窗边界（整数日、起止有序、两窗不重叠）；t0 与总随访期由服务端锁定校验。';
        formErr.classList.remove('hidden');
      }
      return;
    }
    ncoTimePlan = {
      negative_control_time_col: timeCol,
      negative_control_t0_day: 0,
      negative_control_risk_windows: [
        { label: 'short', start_day: shortStart, end_day: shortEnd },
        ...(longEnabled ? [{ label: 'long', start_day: longStart, end_day: longEnd }] : []),
      ],
    };
  }
  const trct = targetRun.target_rct || STATE.selectedRct || {};
  const nctId = String(trct.nct_id || '').trim();

  if (benchmarkAbortController) {
    try { benchmarkAbortController.abort(); } catch (_err) {}
    benchmarkAbortController = null;
  }
  const controller = typeof AbortController === 'function' ? new AbortController() : null;
  benchmarkAbortController = controller;
  const reqSeq = ++benchmarkReqSeq;
  STATE.benchmarkLoading = true;

  const btn = bmEl('btn-run-wizard-benchmark');
  if (btn) {
    btn.disabled = true;
    btn.textContent = '正在执行公开 RCT 对标与阴性对照体检…';
  }

  const reqPayload = { run_id: expectedRunId };
  if (nctId) reqPayload.nct_id = nctId;
  if (selectedNcoCol) reqPayload.negative_control_outcome_col = selectedNcoCol;
  if (ncoTimePlan) Object.assign(reqPayload, ncoTimePlan);
  if (curatedCheck.enabled && curatedCheck.summary) {
    reqPayload.curated_published_summary = curatedCheck.summary;
  }

  try {
    const fetchOpts = {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(reqPayload)
    };
    if (controller) fetchOpts.signal = controller.signal;
    const resp = await fetch('/api/v1/tte/benchmark', fetchOpts);
    const payload = await resp.json();
    if (!isBenchmarkRequestCurrent(targetRun, expectedRunId, expectedMode, expectedSimDesign, reqSeq)) {
      return;
    }
    STATE.benchmarkLoading = false;
    const priorNce = STATE.benchmarkReport && STATE.benchmarkReport.nce_era_guard;
    if (priorNce && priorNce.alert && payload && typeof payload === 'object') {
      const currentNce = payload.nce_era_guard;
      payload.nce_era_guard = currentNce && currentNce.alert
        ? {...currentNce, alert_codes: [...new Set([...(priorNce.alert_codes || []), ...(currentNce.alert_codes || [])])], prior_nce_era_alert_preserved: true}
        : priorNce;
      payload.nce_era_alert_preserved = true;
      payload.consistency_conclusion_allowed = false;
      payload.benchmark_badges_enabled = false;
    }
    STATE.benchmarkReport = payload;
    if (
      (payload && (payload.gate_code === 'BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION' || payload.status === 'unavailable_no_public_results'))
      && bmEl('bm-curated-details')
    ) {
      bmEl('bm-curated-details').open = true;
    }
    const host = bmEl('bm-results-host');
    if (host) {
      host.innerHTML = renderWizardBenchmarkOutcome(payload, {
        httpOk: Boolean(resp.ok),
        selectedNcoCol
      });
    }
  } catch (err) {
    if (!isBenchmarkRequestCurrent(targetRun, expectedRunId, expectedMode, expectedSimDesign, reqSeq)) {
      return;
    }
    STATE.benchmarkLoading = false;
    const host = bmEl('bm-results-host');
    if (host) {
      host.innerHTML = renderWizardBenchmarkOutcome(
        { status: 'request_failed', code: 'BENCHMARK_REQUEST_FAILED', message_zh: '对标请求异常：' + String(err) },
        { httpOk: false, selectedNcoCol }
      );
    }
  } finally {
    if (reqSeq === benchmarkReqSeq && btn) {
      btn.disabled = false;
      btn.textContent = '运行目标 RCT 对标与阴性对照体检';
    }
  }
}

if (typeof window !== 'undefined' && window) {
  window.invalidateWizardBenchmarkState = invalidateWizardBenchmarkState;
}

if (typeof invalidateDownstream === 'function' && !invalidateDownstream.wizardBenchmarkWrapped) {
  var _bmOrigInvalidateDownstream = invalidateDownstream;
  invalidateDownstream = function(fromStep) {
    invalidateWizardBenchmarkState();
    return _bmOrigInvalidateDownstream(fromStep);
  };
  invalidateDownstream.wizardBenchmarkWrapped = true;
}
