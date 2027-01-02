// Step 5 synthetic-only S2, S4, and frozen design comparison drawers.
// These functions never replace the existing gate or NCO alert containers.

function scenarioEl(id) { return document.getElementById(id); }

function syncScenarioDrawers() {
  const synthetic = STATE.mode === 'simulated_cohort';
  for (const [id, flag] of [
    ['step5-s2-drawer', BOOT.subgroup_hte_enabled],
    ['step5-s4-drawer', BOOT.exposure_misclass_enabled],
    ['step5-ab-drawer', BOOT.scenario_compare_enabled],
  ]) {
    const drawer = scenarioEl(id);
    if (drawer) drawer.classList.toggle('hidden', !synthetic || !flag);
  }
}

async function scenarioPost(url, payload, { dataMode = true, allowGateBlocked = false } = {}) {
  const response = await fetch(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(dataMode ? { ...payload, data_mode: 'synthetic_only' } : payload),
  });
  const data = await response.json();
  if (allowGateBlocked && response.status === 409 && data.gate_status === 'blocked') return data;
  if (!response.ok) throw new Error(data.error_code || data.code || data.error || `HTTP ${response.status}`);
  return data;
}

function scenarioSafeRunId(id) { return /^[0-9a-f]{32}$/.test(id); }

async function runWizardS2() {
  const status = scenarioEl('s2-status');
  const output = scenarioEl('s2-output');
  if (!status || !output || STATE.mode !== 'simulated_cohort' || !BOOT.subgroup_hte_enabled) return;
  output.replaceChildren();
  const runId = scenarioEl('s2-run-id').value.trim();
  const boots = Number(scenarioEl('s2-bootstrap').value);
  if (!scenarioSafeRunId(runId) || !Number.isInteger(boots) || boots < 20 || boots > 300) {
    status.textContent = '请输入有效的纯合成运行 ID 与 20–300 次 Bootstrap。'; return;
  }
  status.textContent = '正在分析预设亚组…';
  try {
    const data = await scenarioPost('/api/v1/tte/wizard-subgroup-hte', { run_id: runId, bootstrap_iterations: boots });
    if (STATE.mode !== 'simulated_cohort') return;
    const img = document.createElement('img');
    img.alt = 'S2 预设亚组森林图';
    img.style.maxWidth = '100%';
    img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(data.svg);
    const pre = document.createElement('pre');
    pre.textContent = JSON.stringify(data.result, null, 2);
    output.append(img, pre);
    status.textContent = '预设亚组结果已就绪；稀疏格与低 ESS 行由 S2 内核熔断。';
  } catch (error) { if (STATE.mode === 'simulated_cohort') status.textContent = String(error.message || error); }
}

async function runWizardS4() {
  const status = scenarioEl('s4-status');
  const output = scenarioEl('s4-output');
  if (!status || !output || STATE.mode !== 'simulated_cohort' || !BOOT.exposure_misclass_enabled) return;
  output.replaceChildren();
  let protocol;
  try { protocol = JSON.parse(scenarioEl('s4-protocol').value); }
  catch (_) { status.textContent = '不可用：方案 JSON 无法解析'; return; }
  if (!protocol || protocol.data_mode !== 'synthetic_only') {
    status.textContent = '不可用：仅允许 synthetic_only 合成聚合方案'; return;
  }
  status.textContent = '正在运行 S4 聚合 QBA/PBA…';
  try {
    const data = await scenarioPost('/api/v1/tte/exposure-misclassification-qba', { protocol },
      { dataMode: false, allowGateBlocked: true });
    if (STATE.mode !== 'simulated_cohort') return;
    const pre = document.createElement('pre');
    pre.textContent = JSON.stringify(data.diagnostics || data, null, 2);
    output.append(pre);
    if (scenarioSafeRunId(data.run_id) && data.gate_status === 'passed') {
      const img = document.createElement('img');
      img.alt = 'S4 暴露错分 QBA 图';
      img.style.maxWidth = '100%';
      img.src = `/runs/${data.run_id}/artifacts/exposure_misclassification_qba.svg`;
      output.prepend(img);
    }
    status.textContent = data.gate_status === 'passed' ? 'S4 诊断与图件已就绪' : '不可用：S4 门禁未通过';
  } catch (error) { if (STATE.mode === 'simulated_cohort') status.textContent = `不可用：${String(error.message || error)}`; }
}

function scenarioCell(row, value, tag = 'td') {
  const cell = document.createElement(tag);
  cell.textContent = value === null || value === undefined ? '已遮蔽 / 不可用' : String(value);
  row.append(cell);
}

async function runWizardAB() {
  const status = scenarioEl('ab-status');
  const output = scenarioEl('ab-output');
  if (!status || !output || STATE.mode !== 'simulated_cohort' || !BOOT.scenario_compare_enabled) return;
  output.replaceChildren();
  const runA = scenarioEl('ab-run-a').value.trim();
  const runB = scenarioEl('ab-run-b').value.trim();
  if (!scenarioSafeRunId(runA) || !scenarioSafeRunId(runB)) {
    status.textContent = '请输入两个已冻结的纯合成运行 ID。'; return;
  }
  status.textContent = '正在核验两份冻结快照…';
  try {
    const result = await scenarioPost('/api/v1/tte/designs/compare', { run_id_a: runA, run_id_b: runB });
    if (STATE.mode !== 'simulated_cohort') return;
    const notice = document.createElement('p');
    notice.setAttribute('role', 'alert');
    notice.textContent = result.provenance_warning || result.warning;
    output.append(notice);
    const table = document.createElement('table');
    const thead = document.createElement('thead');
    const header = document.createElement('tr');
    for (const label of ['指标', '设计 A', '设计 B']) scenarioCell(header, label, 'th');
    thead.append(header);
    table.append(thead);
    const tbody = document.createElement('tbody');
    for (const [label, key] of [
      ['运行 ID', 'run_id'], ['冻结 SHA-256', 'frozen_protocol_sha256'],
      ['保留 N', 'retained_n'], ['加权 ESS', 'ess'],
      ['最大 |SMD|', 'max_abs_smd'], ['预检门禁', 'gate_status'],
    ]) {
      const row = document.createElement('tr');
      scenarioCell(row, label, 'th');
      scenarioCell(row, result.design_a[key]);
      scenarioCell(row, result.design_b[key]);
      tbody.append(row);
    }
    table.append(tbody);
    output.append(table);
    const delta = document.createElement('p');
    delta.textContent = `B − A：保留 N ${result.delta_retained_n ?? '已遮蔽'}；ESS ${result.delta_ess ?? '已遮蔽'}`;
    output.append(delta);
    const diff = document.createElement('pre');
    diff.textContent = JSON.stringify(result.field_diff, null, 2);
    output.append(diff);
    status.textContent = '冻结设计预检权衡已就绪';
  } catch (error) { if (STATE.mode === 'simulated_cohort') status.textContent = String(error.message || error); }
}

syncScenarioDrawers();
