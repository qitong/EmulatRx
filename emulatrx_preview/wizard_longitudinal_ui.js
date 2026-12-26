// W3/W4: isolated synthetic longitudinal panels. No user-cohort data enters these requests.
let longitudinalController = null;
let longitudinalEpoch = 0;
let longitudinalRunId = null;
let longitudinalSubmitting = false;
let longitudinalPendingCancel = false;
function setLongitudinalInFlight(inFlight, statusText) {
  const runBtn = document.getElementById('btn-run-longitudinal');
  const cancelBtn = document.getElementById('btn-cancel-longitudinal');
  const statusBox = document.getElementById('longitudinal-status');
  if (runBtn) runBtn.disabled = !!inFlight;
  if (cancelBtn) {
    cancelBtn.classList?.toggle('hidden', !inFlight);
    cancelBtn.disabled = !inFlight;
  }
  if (statusBox && statusText !== undefined) statusBox.textContent = statusText;
}
async function notifyCancelLongitudinalServerRun(runId) {
  if (!runId || typeof fetch !== 'function') return { ok: false, status: 0, data: null, networkError: true };
  try {
    const response = await fetch('/api/v1/tte/runs/' + encodeURIComponent(runId) + '/cancel', { method: 'POST' });
    const data = await response.json().catch(() => ({}));
    return { ok: response.ok, status: response.status, data, networkError: false };
  } catch (_) {
    return { ok: false, status: 0, data: null, networkError: true };
  }
}
function cancelLongitudinalRequest() {
  longitudinalEpoch += 1;
  const activeRunId = longitudinalRunId;
  longitudinalRunId = null;
  if (longitudinalSubmitting) {
    longitudinalPendingCancel = true;
  } else {
    longitudinalPendingCancel = false;
    if (longitudinalController) longitudinalController.abort();
    longitudinalController = null;
  }
  setLongitudinalInFlight(false, '');
  if (activeRunId) notifyCancelLongitudinalServerRun(activeRunId);
}
async function cancelActiveLongitudinalRun() {
  const epoch = longitudinalEpoch;
  const activeRunId = longitudinalRunId;
  const cancelBtn = document.getElementById('btn-cancel-longitudinal');
  const statusBox = document.getElementById('longitudinal-status');
  const errBox = document.getElementById('longitudinal-error');
  if (cancelBtn) cancelBtn.disabled = true;
  if (!activeRunId) {
    if (longitudinalSubmitting) {
      longitudinalPendingCancel = true;
      if (statusBox) statusBox.textContent = '已记录取消请求，正在等待服务端返回运行号并立即终止…';
      return { ok: true, status: 0, pending: true, data: null };
    }
    cancelLongitudinalRequest();
    if (errBox) errBox.textContent = '已取消在途纵向实验请求。';
    return null;
  }
  if (statusBox) statusBox.textContent = `正在取消在途运行（${activeRunId}）…`;
  const resp = await notifyCancelLongitudinalServerRun(activeRunId);
  if (epoch !== longitudinalEpoch || longitudinalRunId !== activeRunId) return resp;
  if (!resp || resp.networkError || !resp.ok) {
    if (cancelBtn) cancelBtn.disabled = false;
    if (statusBox) statusBox.textContent = `取消请求未确认（运行号 ${activeRunId}），可重试点击“取消在途运行”。`;
    if (errBox) errBox.textContent = (resp && resp.data && (resp.data.error || resp.data.code)) || '取消请求网络异常，请重试。';
    return resp;
  }
  if (resp.data && resp.data.already_terminal) {
    longitudinalRunId = null;
    if (longitudinalController) longitudinalController.abort();
    longitudinalController = null;
    setLongitudinalInFlight(false, '');
    if (errBox) errBox.textContent = `运行已处于终态（${resp.data.error_code || resp.data.state || 'terminal'}）。`;
  }
  return resp;
}
function longitudinalActive() { return STATE.mode === 'simulated_cohort' && ['sequential','gformula','ltmle'].includes(STATE.simDesignMode); }
const previousInvalidateDownstream = invalidateDownstream;
invalidateDownstream = function(fromStep) {
  if (longitudinalActive()) {
    cancelLongitudinalRequest();
    STATE.longitudinalResult = null;
  }
  return previousInvalidateDownstream(fromStep);
};
const previousGoStep = goStep;
goStep = function(n) {
  if (Number(n) !== STATE.currentStep) cancelLongitudinalRequest();
  if (longitudinalActive() && Number(n) === 5 && !STATE.longitudinalResult) { showError('请先运行纵向实验。'); return; }
  if (longitudinalActive()) STATE.preflight = {gate_passed:true,gate_status:'passed'};
  return previousGoStep(n);
};
const previousSyncCcwPanels = syncCcwPanelsVisibility;
const previousSwitchSimDesignMode = switchSimDesignMode;
switchSimDesignMode = function(mode) {
  cancelLongitudinalRequest();
  STATE.longitudinalResult = null;
  if (mode === 'static' && !BOOT.wizard_ccw_enabled && BOOT.wizard_longitudinal_enabled && STATE.mode === 'simulated_cohort') {
    if (STATE.simDesignMode !== mode) invalidateDownstream(4);
    STATE.simDesignMode = mode;
    syncCcwPanelsVisibility();
    setStep4Locked(false);
    setStep5Enabled(preflightFreshPassed());
    renderStudyTimeline();
    renderSummaryChips();
    return;
  }
  return previousSwitchSimDesignMode(mode);
};
syncCcwPanelsVisibility = function() {
  previousSyncCcwPanels();
  const active = longitudinalActive();
  const show = (id, visible) => document.getElementById(id)?.classList.toggle('hidden', !visible);
  show('sim-step3-design-switcher', STATE.mode === 'simulated_cohort' && (BOOT.wizard_ccw_enabled || BOOT.wizard_longitudinal_enabled));
  show('btn-sim-design-ccw', BOOT.wizard_ccw_enabled);
  document.getElementById('btn-sim-design-static')?.classList.toggle('active', !active && !isCcwActive());
  show('step3-longitudinal', active);
  show('step4-longitudinal', active);
  show('step5-longitudinal', active);
  show('l4-config', active && STATE.simDesignMode === 'ltmle');
  if (active) {
    ['step3-sim-config','selected-rct-summary','study-timeline','step4-standard-panel','step5-standard-panel'].forEach(id => show(id, false));
    show('l2-config', STATE.simDesignMode === 'sequential');
    show('l3-config', STATE.simDesignMode === 'gformula');
  }
  for (const method of ['sequential','gformula','ltmle']) document.getElementById('btn-sim-design-'+method)?.classList.toggle('active', active && STATE.simDesignMode === method);
};
function switchLongitudinalMode(method) {
  if (!BOOT.wizard_longitudinal_enabled || STATE.mode !== 'simulated_cohort' || !['sequential','gformula','ltmle'].includes(method)) return;
  cancelLongitudinalRequest();
  invalidateDownstream(4);
  STATE.simDesignMode = method;
  STATE.longitudinalResult = null;
  syncCcwPanelsVisibility();
  setStep4Locked(false);
  setStep5Enabled(false);
  renderSummaryChips();
}
function longitudinalNumber(id) { const raw = document.getElementById(id)?.value; return raw === '' ? null : Number(raw); }
function longitudinalRequest(method) {
  if (method === 'sequential') {
    const outcome = {surveillance_dependency:document.getElementById('l2-surveillance').value, competing_event_codes:[]};
    const ratio = longitudinalNumber('l2-visit-ratio');
    if (outcome.surveillance_dependency === 'visit_detected_asymptomatic') {
      if (!(ratio > 1 && ratio <= 3 && Number.isFinite(ratio))) throw Error('请显式指定 (1, 3] 内的最大访视率比。');
      outcome.max_visit_rate_ratio = ratio;
    }
    return {seed:longitudinalNumber('l2-seed'),cases:longitudinalNumber('l2-cases'),scenario:document.getElementById('l2-scenario').value,protocol:{data_mode:'synthetic_only',enrollment_periods:longitudinalNumber('l2-enrollment'),trial_followup_periods:longitudinalNumber('l2-followup'),estimand:document.getElementById('l2-estimand').value,weighting:document.getElementById('l2-weighting').value,covariates:{baseline_risk:{assessed_period_offset:0}},period_eligibility:{},outcome}};
  }
  const prefix = method === 'ltmle' ? 'l4' : 'l3';
  const threshold = longitudinalNumber(prefix+'-threshold'), calibration = longitudinalNumber(prefix+'-calibration');
  if (!Number.isFinite(threshold)) throw Error('请显式指定有限的动态治疗阈值。');
  if (!(calibration > 0 && calibration <= .15 && Number.isFinite(calibration))) throw Error('请由研究者显式指定 (0, 0.15] 内的自然病程校准残差阈值。');
  const protocol = {data_mode:'synthetic_only',followup_periods:longitudinalNumber(prefix+'-followup'),baseline_covariates:[{name:'baseline_risk',assessed_period_offset:0}],time_varying_covariates:[{name:'biomarker',kind:document.getElementById(prefix+'-kind').value,lag_order:longitudinalNumber(prefix+'-lag')}],interventions:[{id:'always',type:'always_treat'},{id:'never',type:'never_treat'},{id:'threshold',type:'threshold_dynamic',covariate:'biomarker',operator:document.getElementById(prefix+'-operator').value,threshold}],reference_regime_id:'never',outcome:{competing_event_codes:[]},calibration_gate:{max_abs_natural_course_cif_residual:calibration}};
  if (method === 'ltmle') {
    const maxIpw = longitudinalNumber('l4-max-ipw');
    if (!(maxIpw > 0 && Number.isFinite(maxIpw))) throw Error('请由研究者显式指定正数累积权重上限 max_cumulative_ipw。');
    protocol.positivity_gate = {max_cumulative_ipw:maxIpw};
  } else {
    protocol.interventions[2].sustain_once_initiated = document.getElementById('l3-sustain').checked;
    protocol.max_extrapolated_trajectory_fraction = .05;
    protocol.mc_size = longitudinalNumber('l3-mc');
    protocol.bootstrap_iterations = longitudinalNumber('l3-bootstrap');
  }
  return {seed:longitudinalNumber(prefix+'-seed'),cases:longitudinalNumber(prefix+'-cases'),protocol};
}
async function runWizardLongitudinal() {
  const method = STATE.simDesignMode, box = document.getElementById('longitudinal-error');
  if (!longitudinalActive()) return;
  cancelLongitudinalRequest();
  const epoch = longitudinalEpoch;
  let payload;
  try { payload = longitudinalRequest(method); } catch (e) { box.textContent = e.message; return; }
  const pollController = new AbortController();
  longitudinalController = pollController;
  longitudinalSubmitting = true;
  longitudinalPendingCancel = false;
  box.textContent = '';
  setLongitudinalInFlight(true, '正在提交纯合成纵向实验…');
  try {
    const response = await fetch('/api/v1/tte/wizard-longitudinal/'+method+'/run-synthetic?async=1',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    let result = await response.json();
    const pendingCancel = longitudinalPendingCancel;
    if (epoch === longitudinalEpoch) {
      longitudinalSubmitting = false;
      longitudinalPendingCancel = false;
    }
    const isAsyncAccepted = response.ok && result && result.run_id && (response.status === 202 || result.state === 'queued' || result.state === 'running');
    if (epoch !== longitudinalEpoch || method !== STATE.simDesignMode || !longitudinalActive()) {
      if (isAsyncAccepted) notifyCancelLongitudinalServerRun(result.run_id);
      return;
    }
    if (!response.ok) throw Error(result.error || result.code || '纵向实验失败');
    if (isAsyncAccepted) {
      const runId = result.run_id;
      longitudinalRunId = runId;
      const statusUrl = result.status_url || ('/api/v1/tte/wizard-longitudinal/' + method + '/runs/' + encodeURIComponent(runId));
      setLongitudinalInFlight(true, `正在运行纯合成 ${method} 实验（运行号 ${runId}）…可随时点击“取消在途运行”。`);
      if (pendingCancel) {
        const cancelBtn = document.getElementById('btn-cancel-longitudinal');
        const statusBox = document.getElementById('longitudinal-status');
        if (cancelBtn) cancelBtn.disabled = true;
        if (statusBox) statusBox.textContent = `正在取消刚创建的运行（${runId}）…`;
        const cancelResp = await notifyCancelLongitudinalServerRun(runId);
        if (epoch !== longitudinalEpoch || longitudinalRunId !== runId || method !== STATE.simDesignMode || !longitudinalActive()) return;
        if (!cancelResp || cancelResp.networkError || !cancelResp.ok) {
          if (cancelBtn) cancelBtn.disabled = false;
          box.textContent = (cancelResp && cancelResp.data && (cancelResp.data.error || cancelResp.data.code)) || '提交后补发取消失败，请重试点击“取消在途运行”。';
        }
      }
      while (true) {
        await new Promise(resolve => setTimeout(resolve, 250));
        if (epoch !== longitudinalEpoch || longitudinalRunId !== runId || method !== STATE.simDesignMode || !longitudinalActive()) return;
        const pollResp = await fetch(statusUrl, { signal: pollController.signal });
        result = await pollResp.json();
        if (epoch !== longitudinalEpoch || longitudinalRunId !== runId || method !== STATE.simDesignMode || !longitudinalActive()) return;
        if (!pollResp.ok) throw Error(result.error || result.code || '查询纵向实验状态失败');
        if (result.state === 'queued' || result.state === 'running' || result.state === 'adopting') continue;
        break;
      }
      if (epoch !== longitudinalEpoch || longitudinalRunId !== runId) return;
      longitudinalRunId = null;
      if (result.state === 'failed' || result.state === 'interrupted') {
        setLongitudinalInFlight(false, '');
        if (result.error_code === 'RUN_CANCELLED') {
          box.textContent = '已取消纯合成纵向实验（RUN_CANCELLED），并发槽位已回收。';
        } else if (result.error_code === 'RUN_TIMEOUT') {
          box.textContent = '纯合成纵向实验超时（RUN_TIMEOUT），并发槽位已回收。';
        } else {
          box.textContent = result.error || result.error_code || '纵向实验失败';
        }
        return;
      }
    }
    if (epoch !== longitudinalEpoch) return;
    longitudinalRunId = null;
    setLongitudinalInFlight(false, '');
    STATE.longitudinalResult = result;
    box.textContent = '';
    setStep5Enabled(true);
    renderLongitudinalResult(result);
    goStep(5);
  } catch (e) {
    if (epoch === longitudinalEpoch) {
      longitudinalSubmitting = false;
      longitudinalPendingCancel = false;
      longitudinalRunId = null;
      setLongitudinalInFlight(false, '');
      if (e.name !== 'AbortError') box.textContent = e.message;
    }
  }
}
function renderLongitudinalResult(r) {
  const box = document.getElementById('longitudinal-result');
  const drawer = document.querySelector('[data-wizard-benchmark-drawer="5"]');
  if (drawer) { drawer.classList.add('hidden'); drawer.setAttribute('aria-disabled', 'true'); }
  const safe = v => escHtml(String(v ?? '—'));
  const diagnostic = r.method === 'gformula' ? (r.diagnostics.natural_course || []) : (r.diagnostics.period_diagnostics || []);
  let html = `<div role="${r.gate_passed ? 'status':'alert'}" class="ccw-gate-pill ${r.gate_passed ? 'ok':'fail'}"><h3>${r.gate_passed ? '🟢 全期门禁通过':'🔴 门禁阻断 · exit 3'}</h3><p>${safe(r.error_code || '全期校准与支撑诊断')}</p></div>`;
  if (r.method === 'sequential' && r.diagnostics.surveillance_diagnostics?.warning) html += '<div role="alert" class="ccw-gate-pill fail">⚠️ 两臂复查强度不对称：检出偏倚警示，硬临床终点仍须谨慎解释。</div>';
  html += '<h3>1..K 全期自然病程校准 / 动态支撑诊断</h3><pre>'+safe(JSON.stringify(diagnostic,null,2))+'</pre>';
  html += '<h3>门禁诊断</h3><pre>'+safe(JSON.stringify(r.diagnostics,null,2))+'</pre>';
  if (r.gate_passed) {
    html += r.method === 'sequential' ? '<h3>第一阶：朴素曾经 vs 从未及单起点对照 → 第二阶：未聚类池化参考 → 第三阶：多起点序贯堆叠与个体聚类 95% CI</h3>' : r.method === 'ltmle' ? '<h3>L4：LTMLE 与同协议 g-formula 并排边际风险曲线 · 受试者聚类 EIC 95% CI</h3>' : '<h3>第一阶：朴素粗对照 → 第二阶：传统调中间生物标志物回归（阻断间接路径与碰撞分层偏倚）→ 第三阶：参数化 g-formula 边际 CIF 与整群 Bootstrap 95% CI</h3>';
    html += '<pre>'+safe(JSON.stringify(r.estimates,null,2))+'</pre>';
    if (r.method === 'ltmle') html += '<h3>两估计器差异与自然病程诊断</h3><pre>'+safe(JSON.stringify(r.diagnostics.gformula_vs_ltmle_contrast || {},null,2))+'</pre><p>两估计器分歧不能唯一归因于单一模型失配；须同时核查自然病程残差、动态正值性与累积权重。EIC 聚类区间也不保证所有设定下名义覆盖。</p>';
    if (r.curve_svg && /^<svg[\s>]/i.test(r.curve_svg)) html += r.curve_svg;
    html += '<p><a href="'+safe(r.report_download_url)+'">下载一页式离线总报告</a></p>';
  } else {
    html += '<p>第 3 阶反事实估计与策略曲线已阻断。</p><div aria-disabled="true" class="ccw-gate-pill">目标 RCT 对标一致性：◯ ◯ ◯（置灰）</div>';
    if (typeof invalidateWizardBenchmarkState === 'function') invalidateWizardBenchmarkState('longitudinal_exit3');
  }
  if (r.method === 'gformula') html += '<p>参数模型可能出现 g-null 悖论；本合成推演不是临床处方依据。</p>';
  if (r.method === 'ltmle') html += '<p>纵向 LTMLE 与 g-formula 仅供合成方法学推演；需满足序贯可交换性、动态正值性与 nuisance 模型条件。</p>';
  box.innerHTML = html;
}
