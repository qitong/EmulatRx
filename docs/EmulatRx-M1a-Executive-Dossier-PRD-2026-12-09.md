# EmulatRx-M1a 外部临床医生一页式合并离线临床总报告（Executive Dossier）PRD & Feature List

- **日期**：2026-12-09
- **关联议题**：`Issue #29`（`EmulatRx-M1a`）
- **交付产物**：`clinician_executive_dossier.html`（兼容导出别名 `clinical_summary_report.html`）、确定性渲染模块 `emulatrx_tte/executive_dossier.py`、CLI 子命令 `export-clinical-summary`（别名 `export-executive-dossier`）
- **并行正交边界**：本模块严禁触碰 `emulatrx_preview/dualmode_views.py`（与并行 `Issue #28` 保持 100% 零前端视图冲突），严禁改动 `v1-codebase.ipynb`、`environment.yml`、`emulatrx_tte/{ccw,competing_risks,weighting,evalue}.py` 数学公式以及 `emulatrx_preview/tte_runner.py` 留存时长与配额清理逻辑。

---

## 一、临床痛点与交付目标

外部临床医生在通过 Web/REST、确定性 CLI 或 WorkBuddy MCP 完成目标试验模拟（TTE）及可选公开 RCT 结果对标后，原先需要在 `protocol_document.html`（研究设计方案）、`report.html` / `dualmode_report.html`（分析结果）与 `benchmark_result.json`（公开结果对标与阴性对照诊断）多份独立产物之间来回切换，不利于科室晨交班/组会单屏投屏、A4 纸质打印传阅以及伦理/方法学归档复核。

本次交付**单文件自包含、零外部 CDN/字体/脚本依赖、内联 SVG 图表与 A4 打印分页样式的一页式合并离线中文临床总报告 `clinician_executive_dossier.html`**，实现「**设计方案 + 纳排与均衡诊断 + 三阶去偏对比与 CIF 曲线 + 目标 RCT 公开对标与阴性对照体检 + 密码学可复现收据**」一页闭环。

---

## 二、Feature List 与核心技术契约

### F1. 确定性单文件离线渲染与 A4 打印排版（`emulatrx_tte/executive_dossier.py`）
1. **100% 确定性与零外链自包含**：
   - 纯 Python 确定性模板拼装（零大模型调用、零时间戳随机数注入、相同输入逐字节可复现）；
   - 内联 CSS 与内联 `<svg>`，零外部样式表、零外部脚本、零外部字体与图片引用；任何外部超链接严格限制为通过正则核验的 `https://clinicaltrials.gov/study/NCT########`（与 `protocol_doc.py` 安全边界一致）。
2. **屏幕审阅与 `@media print` A4 打印双优化**：
   - 声明 `@page { size: A4; margin: 12mm 14mm; }`，关键卡片、警示横幅、表格与 SVG 图框设置 `break-inside: avoid; page-break-inside: avoid;`；
   - `thead { display: table-header-group; }` 保障跨页表头保真，SVG 采用响应式 `viewBox` + `max-width: 100%` 杜绝横向裁切，`print-color-adjust: exact` 保留红灯阻断与残余混杂高对比度警示框。

### F2. 顶部风险门禁横幅与固定四章临床审阅结构
同时支持 `tte-protocol-v1`（静态基线与固定地标，`user_cohort` / `simulated_cohort` / `synthetic_only`）与 `tte-ccw-v1`（双侧宽限期克隆–删失–加权 `grace_period_ccw`）：

1. **首屏总览与双红灯强阻断横幅**：
   - 醒目标注运行数据模式徽章（`user_cohort` 自有脱敏队列观察性因果推断 / `simulated_cohort` 无数据模拟预演 / `synthetic_only` 纯合成方法学基准）与非确证性临床疗效证据边界声明；
   - **红灯强阻断横幅 1（上游可行性/均衡门禁阻断）**：当 `exit 3` / `gate_passed == False` / `gate_status == "blocked"` 时，首屏置顶红色「统计可行性/均衡门禁未通过 — 第三阶加权生存点估计已依法阻断」横幅，**100% 隐藏第三阶效应点估计、加权生存曲线及任何“对标一致”正向徽章**；
   - **红灯强阻断横幅 2（阴性对照残余混杂告警）**：当对标/阴性对照结果检出残余未测混杂（`residual_confounding_alert == True` / `bias_detected == True` / `NEGATIVE_CONTROL_BIAS_DETECTED` / `overall_validity_flag == "high_residual_bias_risk"`）时，首屏置顶红色「阴性对照检出显著残余未测混杂警示」横幅，并**强制撤销/置灰任何“对标一致”正向结论徽章**。
2. **第一章 · 目标试验 7 要素研究设计方案、纳排漏斗与均衡 Love Plot**：
   - 直接复用 `emulatrx_tte/protocol_doc.py` 确定性协议解析、七要素对照表、混杂变量防时间穿越锁与未确认偏离诚实隔离规则（严守类型化布尔确认标志，绝不回显未确认调用方自由文本警告）；
   - 同章并排展示**纳排筛选瀑布漏斗表**（或 CCW 双克隆人工删失漏斗）与**内联 SVG 协变量均衡 Love Plot**（加权前 vs 加权后 `|SMD|` 及协议预设 `max_abs_smd` / `max_post_grace_smd` 门禁阈值竖线）。
3. **第二章 · 面向临床专家的三阶去偏对比梯队与加权 CIF 阶梯曲线**：
   - 严格按「① 原始未校正粗分析（1-KM / 原始 CIF）→ ② 常规倾向性评分调整（1:1 PSM / 简单基线 IPTW）→ ③ 完整 TTE 结果（仅门禁通过时输出 RD / RR_CIF / sHR / csHR / 95% CI / E-value）+ 额外受控偏倚白话归因（`what_tte_controlled_beyond_psm`）」呈现；
   - 内联渲染双臂加权累计发生率（CIF）阶梯曲线 SVG（门禁阻断时严格省略）；
   - **100% 逐字段数值保真**：全部展示数字逐字段直接读取自 `estimates.json` / `ccw_estimates.json` 与 `diagnostics_summary.json` / `ccw_diagnostics.json`，零硬编码伪造、零二次重算篡改。
4. **第三章 · 目标 RCT 公开结果对标与阴性对照（NCO）残余混杂体检卡**：
   - 已执行对标时（存在 `benchmark_result.json` / `benchmark_report.json` 或显式传入对标载荷）：展示公开 `resultsSection` SHA-256 来源收据（显式标注 `ipd_used = false`）、基线可运输性 `SMD_approx` 对比条、RCT-DUPLICATE 三项指标卡及阴性对照残余混杂探针结果，醒目声明「数值接近目标 RCT 绝不证明无未测混杂、因果效应或临床疗效（`numerical_proximity_proves_causality = false`）」；
   - 未执行对标时：显式渲染清晰中性状态卡 **「未执行公开结果对标与阴性对照检验」**（零留白、零报错、零伪造数字）。
5. **第四章 · 可复现性审计收据与产物 SHA-256 清单**：
   - 记录 `run_id`（若有）、规范化协议 `protocol_sha256`、引擎代码版本与依赖摘要、四大因果识别核心假设前提及本次运行聚合产物的 SHA-256 校验清单。

### F3. 隐私硬拦截、防 XSS 与独立回滚开关
1. **零逐行患者数据（Zero IPD）硬拦截**：深度扫描所有输入 JSON 载荷，发现 `rows`（除 `baseline_comparability.rows` 聚合协变量摘要外）、`records`、`patients`、`ipd`、`cohort_rows`、`sample_cases` 等逐行数组立即失败关闭并抛出 `ContractError("ROW_LEVEL_DATA_PROHIBITED", ...)`；渲染过程不读取任何受试者逐行 CSV。
2. **全量 HTML / SVG 转义**：所有拼入 HTML 正文、属性及内联 `<svg>` `<text>` / `<title>` 的动态字符串与列名 100% 经 `html.escape(..., quote=True)` 转义。
3. **独立回滚开关 `EMULATRX_ENABLE_EXECUTIVE_DOSSIER`**：默认开启 `"1"`；设为 `"0"` / `"false"` / `"off"` / `"no"` 时，运行管道跳过写出该文件，按需 CLI / MCP / HTTP 接口失败关闭返回 `ContractError("EXECUTIVE_DOSSIER_FEATURE_DISABLED", ...)`（HTTP `503`）。

### F4. CLI、管道落盘、对标自动刷新、Web 下载与 MCP 范围 A 清单联动
1. **CLI 子命令**：`python -m emulatrx_tte export-clinical-summary`（同时注册别名 `export-executive-dossier`），支持 `--run-dir <DIR>`、可选 `--benchmark-json <PATH>`、`--out <NEW_HTML_OR_DIR>`，目标已存在时遵循非覆盖契约返回 `exit 2`（`OUTPUT_EXISTS`）。
2. **全链路自动落盘与对标后原子刷新**：
   - `emulatrx_tte/pipeline.py`（`run-synthetic`、`run-simulated`、`run-user-cohort` 的通过与 `exit 3` 阻断运行）、`run-ccw-synthetic` 与 `emulatrx_preview/tte_runner.py`（静态/地标及 `adopt_ccw_directory`）完成时自动写出 `clinician_executive_dossier.html`，同步登记入 `run_manifest.json`（及 `preview_manifest.json`）的 `output_sha256` 与 MCP 范围 A 获准工件白名单；
   - 当后续对该 `run_id` 调用 `POST /api/v1/tte/benchmark` 或 MCP `benchmark_rct_and_negative_control` 落盘 `benchmark_result.json` 时，在同租户命名空间锁内**原子刷新 `clinician_executive_dossier.html` 并同步更新 `run_manifest.json` / `preview_manifest.json` 中的 `output_sha256`**；刷新后范围 A `manifest_sha256` 自动演进（若此前已 ACK 则回到 `pending_ack` 并保留 `previous_acked_manifest_sha256`），同时 100% 满足 `isolation_guard.py` `_verify_handback_sidecars` 与纯合成实例 SHA-256 完整性校验。
3. **导出与多租户隔离下载**：
   - MCP `export_tte_artifact(run_id, artifact_name="clinician_executive_dossier.html")`（兼容别名 `"clinical_summary_report.html"`）支持 `mode="text"`（遵守 `>200,000` 字符显式截断契约）与 `mode="base64_chunk"` 完整分块核验；
   - Web 只读产物下载路由 `/runs/{run_id}/artifacts/clinician_executive_dossier.html`（及按需只读路由 `/api/v1/tte/runs/{run_id}/executive-dossier`）严格执行 `X-EmulatRx-User` 跨租户 `404 RUN_NOT_FOUND` 隔离与 `EMULATRX_SYNTHETIC_INSTANCE_ONLY` 纯合成硬锁核验。
