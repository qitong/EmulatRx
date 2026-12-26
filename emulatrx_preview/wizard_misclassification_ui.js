// W4 S3 drawer: aggregate values are fixed, built-in SYN teaching values.
let w4S3Controller = null;
let w4S3Epoch = 0;
let w4S3RunId = null;
function setW4S3InFlight(inFlight, statusText) {
  const runBtn = document.getElementById('btn-run-w4-s3');
  const cancelBtn = document.getElementById('btn-cancel-w4-s3');
  const statusBox = document.getElementById('w4-s3-status');
  if (runBtn) runBtn.disabled = !!inFlight;
  if (cancelBtn) {
    cancelBtn.classList?.toggle('hidden', !inFlight);
    cancelBtn.disabled = !inFlight;
  }
  if (statusBox && statusText !== undefined) statusBox.textContent = statusText;
}
function notifyCancelW4S3ServerRun(runId) {
  if (!runId || typeof fetch !== 'function') return Promise.resolve(null);
  return fetch('/api/v1/tte/runs/' + encodeURIComponent(runId) + '/cancel', { method: 'POST' })
    .then(r => r.json().catch(() => ({})))
    .catch(() => null);
}
function cancelW4S3Request() {
  w4S3Epoch += 1;
  const activeRunId = w4S3RunId;
  w4S3RunId = null;
  if (w4S3Controller) w4S3Controller.abort();
  w4S3Controller = null;
  setW4S3InFlight(false, '');
  if (activeRunId) notifyCancelW4S3ServerRun(activeRunId);
}
async function cancelActiveW4S3Run() {
  const activeRunId = w4S3RunId;
  const cancelBtn = document.getElementById('btn-cancel-w4-s3');
  const statusBox = document.getElementById('w4-s3-status');
  const errBox = document.getElementById('w4-s3-error');
  if (cancelBtn) cancelBtn.disabled = true;
  if (statusBox) statusBox.textContent = activeRunId ? `正在取消在途 S3 运行（${activeRunId}）…` : '正在取消在途 S3 请求…';
  if (activeRunId) {
    const resp = await notifyCancelW4S3ServerRun(activeRunId);
    if (resp && resp.already_terminal && errBox) {
      errBox.textContent = `S3 运行已处于终态（${resp.state || 'terminal'}）。`;
      w4S3RunId = null;
      setW4S3InFlight(false, '');
    }
    return resp;
  }
  cancelW4S3Request();
  if (errBox) errBox.textContent = '已取消在途 S3 体检请求。';
  return null;
}
const previousW4SyncPanels = syncCcwPanelsVisibility;
syncCcwPanelsVisibility = function() {
  previousW4SyncPanels();
  const visible = STATE.mode === 'simulated_cohort' && BOOT.wizard_misclassification_enabled && !isCcwActive();
  document.getElementById('w4-s3-drawer')?.classList.toggle('hidden', !visible);
  if (!visible) cancelW4S3Request();
};
const previousW4GoStep = goStep;
goStep = function(n) {
  if (Number(n) !== 5) cancelW4S3Request();
  return previousW4GoStep(n);
};
function w4S3Number(id) {
  const raw = document.getElementById(id)?.value;
  return raw === '' ? null : Number(raw);
}
function w4S3Request() {
  const gridText = document.getElementById('w4-qba-grid').value.trim();
  const priorText = document.getElementById('w4-pba-priors').value.trim();
  const mode = document.getElementById('w4-correlation').value;
  const fraction = w4S3Number('w4-min-compatible');
  if (!gridText || !priorText || !mode || fraction === null) throw Error('请显式填写四轴 QBA 网格、四个 PBA 先验、臂间相关结构与兼容抽样率下限。');
  let grid, priors;
  try { grid = JSON.parse(gridText); priors = JSON.parse(priorText); }
  catch (_) { throw Error('QBA 网格与 PBA 先验必须是合法 JSON。'); }
  const protocol = {
    data_mode:'synthetic_only', t_star:365,
    observed_risks:{treated:0.15,control:0.10},
    effective_sample_sizes:{treated:2000,control:2000},
    qba_grid:grid, pba_priors:priors, arm_correlation_mode:mode,
    min_compatible_draw_fraction:fraction,
    mc_iterations:w4S3Number('w4-mc'), seed:w4S3Number('w4-seed')
  };
  if (mode === 'correlated_differential') {
    const se = w4S3Number('w4-rho-se'), sp = w4S3Number('w4-rho-sp');
    if (se === null || sp === null) throw Error('相关差异性先验须显式填写 rho_se 与 rho_sp。');
    protocol.rho_se = se; protocol.rho_sp = sp;
  }
  const upstreamRunId = document.getElementById('w4-upstream-run-id').value.trim();
  if (upstreamRunId) {
    delete protocol.observed_risks;
    delete protocol.effective_sample_sizes;
    return {source_mode:'synthetic_only', protocol, upstream_run_id:upstreamRunId};
  }
  return {source_mode:'synthetic_only', protocol};
}
async function runWizardMisclassification() {
  if (STATE.mode !== 'simulated_cohort' || !BOOT.wizard_misclassification_enabled || isCcwActive()) return;
  const errorBox = document.getElementById('w4-s3-error');
  const resultBox = document.getElementById('w4-s3-result');
  cancelW4S3Request();
  const epoch = w4S3Epoch;
  resultBox.innerHTML = '';
  let payload;
  try { payload = w4S3Request(); }
  catch (error) { errorBox.textContent = error.message; return; }
  w4S3Controller = new AbortController();
  errorBox.textContent = '';
  setW4S3InFlight(true, '正在提交纯合成 S3 体检…');
  try {
    const response = await fetch('/api/v1/tte/wizard-misclassification/run-synthetic?async=1', {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload), signal:w4S3Controller.signal
    });
    let result = await response.json();
    if (epoch !== w4S3Epoch || STATE.mode !== 'simulated_cohort') return;
    if (!response.ok && response.status !== 409) throw Error(result.error || result.code || result.error_code || 'S3 体检失败');
    if (response.status === 202 || result.state === 'queued' || result.state === 'running') {
      w4S3RunId = result.run_id;
      const statusUrl = result.status_url || ('/api/v1/tte/wizard-misclassification/runs/' + encodeURIComponent(result.run_id));
      setW4S3InFlight(true, `正在运行纯合成 S3 体检（运行号 ${result.run_id}）…可随时点击“取消在途 S3 运行”。`);
      while (true) {
        await new Promise(resolve => setTimeout(resolve, 250));
        if (epoch !== w4S3Epoch || STATE.mode !== 'simulated_cohort') return;
        const pollResp = await fetch(statusUrl, { signal: w4S3Controller.signal });
        result = await pollResp.json();
        if (epoch !== w4S3Epoch || STATE.mode !== 'simulated_cohort') return;
        if (!pollResp.ok && pollResp.status !== 409) throw Error(result.error || result.code || result.error_code || '查询 S3 体检状态失败');
        if (result.state === 'queued' || result.state === 'running' || result.state === 'adopting') continue;
        break;
      }
      w4S3RunId = null;
      if (result.state === 'failed' || result.state === 'interrupted') {
        setW4S3InFlight(false, '');
        if (result.error_code === 'RUN_CANCELLED') {
          errorBox.textContent = '已取消纯合成 S3 体检（RUN_CANCELLED），并发槽位已回收。';
        } else if (result.error_code === 'RUN_TIMEOUT') {
          errorBox.textContent = '纯合成 S3 体检超时（RUN_TIMEOUT），并发槽位已回收。';
        } else {
          errorBox.textContent = result.error || result.error_code || 'S3 体检失败';
        }
        return;
      }
    }
    w4S3RunId = null;
    setW4S3InFlight(false, '');
    errorBox.textContent = '';
    renderWizardMisclassification(result);
  } catch (error) {
    if (epoch === w4S3Epoch) {
      w4S3RunId = null;
      setW4S3InFlight(false, '');
      if (error.name !== 'AbortError') errorBox.textContent = error.message;
    }
  }
}
function renderWizardMisclassification(result) {
  const box = document.getElementById('w4-s3-result');
  const safe = value => escHtml(String(value ?? '—'));
  let html = `<div role="${result.gate_passed ? 'status' : 'alert'}" class="ccw-gate-pill ${result.gate_passed ? 'ok' : 'fail'}"><h3>${result.gate_passed ? '🟢 S3 兼容抽样门禁通过' : '🔴 S3 门禁阻断 · exit 3'}</h3><p>${safe(result.error_code || result.diagnostics?.gate_reason || 'QBA/PBA 体检')}</p></div>`;
  html += '<h3>兼容抽样分层诊断</h3><pre>'+safe(JSON.stringify(result.diagnostics,null,2))+'</pre>';
  if (result.gate_passed) {
    html += '<h3>QBA 热力图与 PBA 总误差区间</h3>';
    if (result.qba_svg && /^<svg[\s>]/i.test(result.qba_svg)) html += result.qba_svg;
    html += '<pre>'+safe(JSON.stringify(result.pba_interval,null,2))+'</pre>';
    html += '<p><a href="'+safe(result.report_url)+'">查看 S3 一页式离线总报告</a>；范围 A 清单已同步更新。</p>';
    if (result.upstream_report_url) html += '<p><a href="'+safe(result.upstream_report_url)+'">查看已原子刷新的上游静态纯合成总报告</a></p>';
  } else {
    html += '<p>PBA 区间与 QBA 校正效应已抑制。</p><div aria-disabled="true" class="ccw-gate-pill">目标 RCT 对标一致性：◯ ◯ ◯（置灰）</div>';
    if (typeof invalidateWizardBenchmarkState === 'function') invalidateWizardBenchmarkState('w4_s3_exit3');
  }
  html += '<p>兼容抽样数 ≥5 仅避免退化分位数，不保证尾部分位数稳定或名义覆盖率；合成推演不构成临床疗效证据。</p>';
  box.innerHTML = html;
}
