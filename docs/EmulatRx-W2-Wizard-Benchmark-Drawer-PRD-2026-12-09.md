# EmulatRx-W2 · 五步向导第 5 步「目标 RCT 公开结果对标与阴性对照体检抽屉」轻量 PRD 与功能清单（Issue #28）

- **日期**：2026-12-09
- **关联议题**：`Closes #28`（`EmulatRx-W2`）
- **基线分支**：`origin/main`（`155f40c84c83b631e1e71738d39d7e34928e2f9b`）

---

## 一、 用户场景与交付目标

临床研究者在网页双轨五步向导（`GET /` 与 `GET /dual`）完成第 5 步静态或地标目标试验模拟（TTE）并查看三阶去偏对比看板后，无需切换至 CLI（`benchmark-rct`）或 MCP 客户端（`benchmark_rct_and_negative_control`），即可在第 5 步同屏展开可折叠的**「目标 RCT 公开结果对标与阴性对照体检抽屉」**：

1. 自动带入第 2 步锁定的目标注册试验 `NCT########`，读取 `ClinicalTrials.gov` 公开结构化结果摘要（`resultsSection`）或研究者附权威文献出处的发表级汇总统计（`curated_published_summary`），严格保持研究层面聚合对标（`ipd_used=false`，拒绝任何逐行患者数据）。
2. 允许研究者从当前队列中点选一个独立于主治疗列、主生存时间列、主结局事件列及主体标识列之外的**预设二元阴性对照结局列（NCO）**，复用该次运行的倾向得分分析权重执行残余未测混杂探针（Lipsitch et al., *Epidemiology* 2010）。
3. 同屏输出三大防误读可视化结果卡片（公开来源收据与生态探索免责声明、基线可运输性 `|SMD_approx|` 偏移条与 RCT-DUPLICATE 三项指标、阴性对照残余混杂体检灯号），并执行硬性联动熔断：**一旦阴性对照检出残余混杂告警（`residual_confounding_alert=true` / `NEGATIVE_CONTROL_BIAS_DETECTED`），立即亮起红色残余混杂告警横幅，并将对标卡片上的“一致性”正向徽章强制置灰失效**。

---

## 二、 工程红线与并行正交边界

1. **冻结文件零改动**：
   - `v1-codebase.ipynb`
   - `environment.yml`
   - `emulatrx_tte/ccw.py`
   - `emulatrx_tte/competing_risks.py`
   - `emulatrx_tte/weighting.py`
   - `emulatrx_tte/evalue.py`
   - `emulatrx_tte/benchmarking.py`
   以上 7 个核心文件在自动化单测中通过 SHA-256 基线指纹校验确保 0 字节改动。
2. **并行任务正交边界（防冲突）**：
   - 兄弟任务 `Issue #29` 聚焦后端离线总报告导出模块，不触碰 `emulatrx_preview/dualmode_views.py`。
   - 本任务（`Issue #28`）新增独立前端交互脚本 `emulatrx_preview/wizard_benchmark_ui.js` 与轻量 REST 适配层 `emulatrx_preview/wizard_benchmark.py`，挂载至 `emulatrx_preview/dualmode_views.py` 与 `emulatrx_preview/app.py`，**直接复用既有 `POST /api/v1/tte/benchmark` 与 `emulatrx_tte.benchmarking` 统计引擎，不改动 `emulatrx_preview/mcp_tools.py`、`emulatrx_preview/tte_runner.py` 或 24 小时留存/配额逻辑**。
3. **纯合成实例硬锁兼容（PR #42）**：
   - 内置 CAROLINA 样表（`t2dm_cv_carolina`，对标 `NCT01243424`）在保留既有 1,400 例全部基线协变量、治疗分配、随访时长、主要硬终点与 `SYN-HOSP-2024-*` / `Hosp-2024-*` 主键前缀完全不变的前提下，末尾增补两个确定性二元阴性对照结局列：
     - `nco_accidental_sprain`：无偏倚干净阴性对照探针（加权 95% CI 覆盖无效值）；
     - `nco_frailty_fall_fracture`：由隐藏未测衰弱混杂因子 `U` 驱动的阳性偏倚探针（第 4 步已观测协变量加权后 `max |SMD| < 0.01 <= 0.10` 全部绿灯通过，但第 5 步点选该列体检时 100% 确定性触发 `NEGATIVE_CONTROL_BIAS_DETECTED` 并置灰一致性徽章）。
   - `recommend_column_mapping` 默认不将 `nco_*` / `negative_control*` 列勾入基线倾向模型协变量，避免对结果型阴性对照列误做倾向平衡。

---

## 三、 功能清单与验收契约（Feature List）

| 模块编号 | 功能特性 | 输入 / 触发条件 | 失败关闭与临床防误读验收标准 |
| --- | --- | --- | --- |
| **W2-F1** | 回滚开关与适用域门禁 | 环境变量 `EMULATRX_ENABLE_BENCHMARKING`（默认 `1`）；`GET /api/workbench/bootstrap` 注入 `benchmarking_enabled` | `EMULATRX_ENABLE_BENCHMARKING=0` 时首页 HTML 与 bootstrap 彻底隐藏对标抽屉，后端返回 `503 BENCHMARKING_FEATURE_DISABLED`；合成宽限期 CCW 模式（`grace_period_ccw`）隐藏主抽屉并提示专用于绑定目标 `NCT` 的静态/地标运行，严禁跨模式串用 `run_id`。 |
| **W2-F2** | 目标 `NCT` 自动带入与 NCO 候选列选择器 | 第 5 步静态/地标运行产出 `run_id` 后挂载 `#step5-benchmark-drawer` | 自动带入锁定的 `NCT########`；NCO 下拉框默认保留「暂不指定阴性对照列（仅做公开 RCT 对标）」，候选列严格排除当前治疗列、生存时间列、主要结局列与主体 ID 列；`simulated_cohort` 无额外用户列时如实说明仅做公开 RCT 对标。 |
| **W2-F3** | 无公开 `resultsSection` 诚实阻断与文献汇总折叠表单 | 目标 `NCT` 无公开结构化结果（返回 `BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION`） | 清晰渲染「该注册试验无公开结构化结果摘要，不可直接对标」，**0 个一致性徽章**；自动引导展开 `curated_published_summary` 录入表单（尺度、点估计、95% CI、双臂样本量、终点名称与必填文献出处 `source_citation`，严格 `ipd_used=false`）。 |
| **W2-F4** | 三大可视化结果卡片与 NCO 熔断置灰硬规则 | `status === "benchmarked"` | **卡片 A**：`NCT`、来源模式、文献出处、`payload_sha256`、`ipd_used: false` 与常驻免责声明「生态级外部参照探索（`ipd_used=false`）：研究层面数值接近目标 RCT 绝不证明无未测混杂、因果有效性或监管等效」；**卡片 B**：共同基线特征 `|SMD_approx|` 水平条形图 + RCT vs TTE 效应对比与 RCT-DUPLICATE 三项指标；**卡片 C**：NCO 加权效应、95% CI、`p` 值与红/黄/绿灯号；**一旦检出残余混杂（`residual_confounding_alert=true` / `NEGATIVE_CONTROL_BIAS_DETECTED`），立即亮起红色告警横幅并强制将卡片 B 一致性徽章置灰为「因阴性对照检出残余混杂，一致性徽章已失效置灰」**。 |
| **W2-F5** | `benchmarkReqSeq` 竞态丢弃与跨步状态失效 | 切换模式、重传队列/样表、更换 RCT、修改时间窗/协变量、重跑第 4 步预检或第 5 步新 `run_id` | 立即递增 `benchmarkReqSeq`（并中止在途 `AbortController`），清空抽屉旧对标/NCO DOM；任何晚到的旧 `run_id` 响应 100% 丢弃，绝不覆盖新状态。 |
| **W2-F6** | 结构化阻断码承接与全量 XSS / URL 防护 | `confirm_protocol_mismatch` / `confirm_arm_mismatch` 偏离运行、上游门禁未过、尺度不匹配、恶意列名或引用文本 | 精准渲染 `BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH`、`BENCHMARK_BLOCKED_UPSTREAM_DIAGNOSTIC_FAILED`、`BENCHMARK_SCALE_MISMATCH` 中文失败关闭说明；所有动态文本经 `escHtml` 转义（`<img ...>` → `&lt;img ...&gt;`），所有链接经 `safeRecordHref` 限制为 `http(s)://`。 |
