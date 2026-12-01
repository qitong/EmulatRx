# PRD：`EmulatRx-E` 五步向导接入合成宽限期 CCW 实验台（`EmulatRx-E1` 总体交付与 `EmulatRx-E2` 单主体拆卡规范）

- **文档日期**：2026-11-30
- **关联议题**：[Issue #27](https://github.com/qitong/EmulatRx/issues/27)（启曈于 2026-11-30 批准 `EmulatRx-E` 单卡方向；不泛化至 `W2/M1a/M2/M3/M1b/S1/S2/L1/L2/L3`）
- **基线提交**：`origin/main` @ `004508de46d0408468edb915dc7ef4a14a24ea51`（含 `PR #18` `a9f98790` 双侧宽限期 CCW 引擎与 `PR #23` `bfc4a39c` 五步单焦点可视化向导）
- **实施分支**：`qitong/emulatrx-e1-wizard-ccw`
- **数据与方法边界**：`change_class = extension` · 全链路强制 `source_mode = "synthetic_only"`（仅 `SYN-*` 完全合成队列，零真实患者数据、零 `emulatrx_tte/ccw.py` 数学公式或估计量改动）

---

## 1. 背景、目标与 `E1` / `E2` 拆卡决策

### 1.1 核心问题
`PR #18` 已在 `emulatrx_tte/ccw.py` 中实现了经独立审计的确定性双侧宽限期克隆–删失–加权（Bilateral Grace-Period Clone–Censor–Weight, CCW）管道与 CLI（`validate-ccw` / `synth-ccw` / `run-ccw-synthetic`），`PR #23` 已在 `emulatrx_preview/dualmode_views.py` 中落地了面向临床专家与方法学教学的五步单焦点可视化向导。但当前五步向导仅覆盖基线静态分组/地标（landmark）模拟，尚未把「宽限期内延迟给药导致的不朽时间偏倚（Immortal-Time Bias）及其双侧 CCW 消除过程」接入交互式五步工作流。

### 1.2 范围拆分总表（严禁把 `E2` 混入本 PR 偷跑实现）

| 子卡编号 | 定位与交付形态 | 工时口径 | 本 PR 状态 | 核心边界 |
| --- | --- | --- | --- | --- |
| **`EmulatRx-E1`** | **五步向导接入合成宽限期 CCW 总体实验台**：在 `simulated_cohort` 模式下打通第 3 步宽限期 `[0, g]` 参数与克隆窗口示意 → 第 4 步双克隆删失漏斗、分臂稳定化 IPCW 权重分布与诊断门禁灯号 → 第 5 步朴素假阳性 vs 双侧 CCW CIF 并排曲线与三阶对比卡（含门禁失败关闭与 `EMULATRX_ENABLE_WIZARD_CCW` 独立回滚开关） | **`8–12 h`**（基础批准范围） | **本 PR 完整实施并交付测试与 CI** | 严格 `synthetic_only`；严禁向 `user_cohort` 开放入口；零修改 `emulatrx_tte/ccw.py` 数学公式、`v1-codebase.ipynb` 与 `environment.yml` |
| **`EmulatRx-E2`** | **单主体 `SYN-*` 双克隆路径可视化**：选定典型合成受试者（如早期未给药事件、宽限期内给药、逾期未给药存活者），用双泳道时间轴展示同一 `SYN-*` 个体在策略 1 / 策略 0 下的「克隆 → 人工删失 → 期别 IPCW 重加权」机械计算过程 | **`+6–9 h`**（独立保守增量，不覆盖原 `8–12 h`） | **仅在本 PRD 与 Feature List 输出代码级规范，待启曈确认范围、防误读安全文案与优先级；本 PR 零代码实现** | 严禁包装或暗示为个体治疗效应（ITE）或单患者反事实疗效预测 |

---

## 2. 基于真实代码与行号的现状核查：为何 `EmulatRx-E2` 必须独立拆卡

通过对 `origin/main`（`004508de`）的逐文件核查，`EmulatRx-E1` 所需的所有**总体（cohort-level）**统计产物均已由 `emulatrx_tte/ccw.py` 原生落盘，而 `EmulatRx-E2` 所需的**单主体双克隆期别轨迹**在后端落盘、Provenance 校验与前端渲染三层均不存在现成产物：

### 2.1 `emulatrx_tte/ccw.py` 核查实证
1. **`clone_and_censor()`（`emulatrx_tte/ccw.py:1527-1716`）仅在内存中构造 `clones_df`**：
   - 在 `L1583-1613` 中，`clone_and_censor()` 生成 `2N` 行的内存 `pandas.DataFrame` `clones_df`，包含字段：`subject_id`、`clone_arm`（`0`/`1`）、`clone_strategy`（`never_initiate` / `initiate_within_grace`）、`initiation_day`、`duration_day`、`event_code`、`T_clone`、`event_clone`、`artificial_censored`、`censor_period`、`last_uncensored_period` 及基线协变量列。
   - 但在主入口 `run_grace_period_ccw()`（`emulatrx_tte/ccw.py:3282-3793`）的 **`L3319`** 处，调用方式为：
     ```python
     _, attrition = clone_and_censor(validated["df"], norm_proto, person_period_covariates=person_period_covariates)
     ```
     `clones_df` 被下划线 `_` 显式丢弃，从未序列化为磁盘文件，也未写入 `run_manifest.json`。
2. **`_fit_arm_specific_ipcw_and_aj()`（`emulatrx_tte/ccw.py:1877-2127`）不持久化个体期别权重**：
   - 函数完整区间为 `L1877-2127`：在 `L1900`、`L1903` 构造策略 1 的 `(N, K)` 风险集 `R1` 与权重 `W1`，在 `L2015`、`L2061` 构造策略 0 的 `R0` 与 `W0`；两臂截尾前权重分别复制于 `L1997` 与 `L2073`，再于 `L2109-2110` 聚合为群体加权 Aalen–Johansen CIF 曲线。分位数摘要由后续 `_evaluate_ccw_diagnostic_gates()` 生成（`L2468-2477`），个体期别概率与权重并未回写到 `SYN-*` 记录。
3. **`run_ccw_synthetic_pipeline()`（`L3186-3279`）、`_populate_blocked()`（`L3389-3430`）与 `_populate_passed()`（`L3718-3777`）现有落盘全集**：
   - 门禁阻断（`exit_code == 3`）落盘：`PURPOSE.txt`、`cohort.csv`、`dgp_truth.json`、（可选 `person_period_covariates.csv`）、`normalized_protocol.json`、`ccw_attrition.json`、`ccw_diagnostics.json`、`balance_post_grace.csv`、`run_manifest.json`（含 `output_sha256`）。
   - 门禁通过（`exit_code == 0`）额外落盘：`protocol_check_report.md`、`ccw_estimates.json`（已在 `L3640-3650` 调用 `attach_ccw_ladder()` 注入 `clinical_comparison_ladder` 与 `what_tte_controlled_beyond_psm`）、`curves/ccw_cif_curves.csv`、`curves/naive_cif_curves.csv`、`audit_report.md`、`ccw_preview_report.html`。
   - **结论**：总体实验台（`E1`）可 100% 零侵入复用现有落盘 JSON/CSV；而单主体双克隆视图（`E2`）若不新增受 `run_manifest.json` SHA-256 约束的个体轨迹产物，前端只能靠浏览器端猜测或重算克隆删失规则，违背仓库「后端确定性真源 + Provenance 哈希锁」原则。

### 2.2 `emulatrx_preview/` 核查实证
1. **`emulatrx_preview/tte_runner.py`**：
   - `adopt_ccw_directory()`（`L634-705`）已支持将合成 CCW 目录原子接管进当前 `user_namespace` 的 `runs/<run_id>`；
   - `_materialize()`（`L1700-1701`）对 `kind == "grace_period_ccw"` 仅返回 `{**status, "available_artifacts": self.artifacts(run_id)}`，`artifacts()`（`L1777-1789`）白名单仅开放总体产物，不含个体克隆轨迹。
2. **`emulatrx_preview/app.py` 与 `dualmode_views.py`**：
   - `app.py` 路由表（`L976-1011`）尚无向导专用合成 CCW 运行端点；`_render_dualmode_or_ccw()`（`L798-808`）在门禁阻断且无 `ccw_preview_report.html` 时仅回退单行状态文本；
   - `dualmode_views.py:workbench_home_view()`（`L435-1962`）目前只有基线静态分配/地标 TTE 的五步面板，既无 `simulated_cohort` 专属的宽限期 CCW 总体实验台（`E1`），也无双泳道个体时间轴组件（`E2`）。

### 2.3 `EmulatRx-E2` 独立工时拆解（保守增量 `6–9 h`）
1. **后端只读轨迹导出与 Provenance 哈希绑定（`2.5–3.5 h`）**：在不改动 `ccw.py` 任何统计公式的前提下，导出典型/检索 `SYN-*` 个体的双克隆行与期别 `(k, R_k, W_k)` 轨迹产物（如 `ccw_subject_trajectories.json`），纳入 `run_manifest.json` 的 `output_sha256`，并校验个体轨迹加总人数与 `ccw_attrition.json` 严格一致。
2. **前端双泳道 `SYN-*` 时间轴 SVG 与典型原型切换器（`2.5–3.5 h`）**：构建支持「宽限期内未给药早期事件（双臂共享）」「宽限期内第 $t$ 天启动给药（策略 0 当期删失、策略 1 保留）」「跨越 $t=g$ 未给药（策略 1 在 $t=g$ 人工删失、策略 0 保留）」三类典型 `SYN-*` 原型的双泳道 SVG 与期别权重气泡。
3. **防个体反事实 / 防 ITE 误读强安全护栏与合成正反测试（`1.0–2.0 h`）**：固化强制防误读提示条、禁止在个体泳道计算所谓“单患者获益差值”，并补齐独立正反测试。

---

## 3. `EmulatRx-E1` 产品与技术设计（本 PR 实施范围，`8–12 h`）

### 3.1 独立回滚开关与权限模型
- **环境变量开关**：`EMULATRX_ENABLE_WIZARD_CCW`
  - 默认开启（未设置或非假值时为 `True`）；当设为 `0`、`false`、`off`、`no` 时立即进入 **Fail-Closed 回滚态**：
    - `GET /` 与 `GET /api/workbench/bootstrap` 隐藏向导内合成 CCW 实验台入口（`wizard_ccw_enabled: false`）；
    - `POST /api/v1/tte/ccw/run-synthetic` 直接返回 HTTP `503` 与错误码 `WIZARD_CCW_FEATURE_DISABLED`。
- **认证、CSRF 与命名空间隔离**：
  - 复用 `app.py` 现有 `/api/v1/*` 鉴权链（Web Basic Auth 或绑定命名空间的 Bearer Token）与 `_check_same_origin()` 同源校验；
  - 所有生成的合成 CCW 运行均通过 `runner.execution_slot()` 并发门禁与 `runner.adopt_ccw_directory()` 落盘至调用者专属 `user_namespace` 目录。

### 3.2 后端合成桥接契约：`POST /api/v1/tte/ccw/run-synthetic`
1. **严格 `synthetic_only` 输入门禁（HTTP `400`，错误码 `SYNTHETIC_ONLY_VIOLATION`）**：
   - 若请求携带 `source_mode` 或 `project_mode` 且不等于 `"synthetic_only"`（例如 `"user_cohort"`、`"real_world_ehr"`），立即拒绝；
   - 若请求携带任何 `session_id`、`cohort`、`cohort_rows`、`cohort_csv`、`user_cohort`，或携带任何非 `SYN-*` 主体标识（`subject_id` / `subject_ids`），立即拒绝，绝不触碰真实队列会话存储。
2. **严格时间轴与宽限期门禁（HTTP `400`，错误码 `INVALID_TIMELINE_WINDOW`）**：
   - 校验整数参数：`period_length_days > 0`（受控范围 `1..90`）、`grace_period_days > 0`、`max_followup_days > grace_period_days`（受控上限 `<= 720`）；
   - 校验 `grace_period_days % period_length_days == 0`、`max_followup_days % period_length_days == 0`；
   - 校验 `evaluation_horizons_days` 非空、严格递增、均位于 `(0, max_followup_days]` 且均可被 `period_length_days` 整除。
3. **可复现实验预设与防超时边界**：
   - 支持场景预设 `scenario`：
     - `"null_effect"`（零因果效应基准：`true_log_hr_event1 = 0.0, true_log_hr_event2 = 0.0`，检验朴素分组与静态 1:1 PSM 的不朽时间假阳性，以及双侧 CCW 的去偏归零能力）；
     - `"protective_effect"`（真实保护效应基准：复用 `ccw.py` 默认合成 DGP `true_log_hr_event1 = -0.45, true_log_hr_event2 = 0.0`，验证双侧 CCW 对真实保护效应的无偏恢复）。
   - 默认参数经 `seed=20261130` 实测标定：`cases = 1800`（允许范围 `300..3000`）、`bootstrap_iterations = 40`（允许范围 `10..200`）、`seed = 20261130`、`grace_period_days = 60`、`period_length_days = 10`、`max_followup_days = 180`、`evaluation_horizons_days = [60, 120, 180]`。在此默认配置下，空效应场景 `Tier 1` 粗分析 RD = `-0.1416`（`< -0.10`）、`Tier 2` 1:1 PSM RD = `-0.1112`（`< -0.10`），而双侧 CCW RD = `-0.0130`（95% CI `[-0.0436, +0.0320]` 覆盖 `0`），单次运行约 `2s`。
   - 支持可选诊断门禁覆写 `diagnostic_gates`（`min_ess_ratio`、`max_post_grace_smd`、`max_stabilized_weight`、`max_pre_truncation_weight`、`min_uncensored_subjects_per_clone`），全部经过类型与有限正数校验。
4. **门禁失败关闭契约（Fail-Closed，`exit_code == 3`）**：
   - 当 `run_ccw_synthetic_pipeline()` 返回 `exit_code == 3`（如 `PRE_TRUNCATION_WEIGHT_EXCEEDED`、`MAX_WEIGHT_EXCEEDED`、`ESS_RATIO_BELOW_MIN`、`UNCENSORED_BELOW_MIN`、`POST_GRACE_SMD_EXCEEDS_MAX`）：
     - 响应 JSON 中 `gate_passed: false`、`gate_status: "blocked"`、`exit_code: 3`；
     - **`ccw_estimates`、`clinical_comparison_ladder`、`what_tte_controlled_beyond_psm`、`curves` 强制为 `null`**，磁盘目录中不生成 `ccw_estimates.json`；
     - `/runs/{run_id}` 与 `/runs/{run_id}/report` 渲染红灯门禁阻断诊断页（仅含阻断原因、双克隆删失漏斗、权重/ESS/SMD 诊断与 `synthetic_only` 声明，零效应点估计）。

### 3.3 前端五步向导交互设计（仅限 `simulated_cohort` 模式）
1. **模式隔离锁**：
   - 仅当 `STATE.mode === "simulated_cohort"` 且 `wizard_ccw_enabled === true` 时，展示「经典基线分配预演 vs 🧪 合成宽限期 CCW 不朽时间偏倚实验台（`synthetic_only`）」模式切换卡；
   - 一旦用户切回 `user_cohort`（真实队列模式），自动退回常规真实队列流并彻底隐藏合成 CCW 实验台入口与面板，防止任何“已支持真实患者宽限期 CCW”的误导。
2. **第 3 步（宽限期 `[0, g]` 协议配置与动态克隆窗口 SVG）**：
   - 提供宽限期天数 `g` 滑块与数字联动框、离散期别步长 `Δ`、最大随访天数 `max_followup_days`、评估时点列表、实验场景切换（「零效应检验不朽时间假阳性 `HR=1.0`」/「保护效应验证无偏恢复 `HR≈0.64`」）、合成样本量 `cases`、Bootstrap 次数、随机种子 `seed`、研究标题备注与高级门禁阈值；
   - 实时重绘 **宽限期双侧克隆窗口动态 SVG**：直观标示 `t0 = 0` 双倍克隆（`N → 2N`）、`[0, g]` 早期未给药事件双臂共享区间、策略 1 在 `t = g` 对逾期未给药者的人工删失点、策略 0 在给药当期对启动者的人工删失点以及 `[g, H]` 随访评估窗；
   - **前端即时阻断**：当 `g <= 0`、`g >= max_followup_days` 或不满足 `Δ` 整除关系时，立即显示红底校验提示并禁用「运行合成 CCW 并进入第 4 步」及第 4/5 步页签跳转。
3. **第 4 步（双克隆删失漏斗、分臂 IPCW 分布与诊断门禁灯号）**：
   - 展示双克隆人数变化卡（原始 `SYN-*` 人数 `N → 2N`、`≤ g` 未启动双臂共享事件数、策略 1 跨越 `g` 与逾期人工删失及进入 `t=g+` 未删失风险集人数、策略 0 在 `≤ g` 与 `> g` 因给药人工删失及进入 `t=g+` 未删失人数）；
   - 展示分臂稳定化 IPCW 权重分布表（截尾前/截尾后 `min / p05 / median / p95 / max`）与 `t=g+` 基线协变量加权前后 `|SMD|` Love Plot SVG；
   - 展示四项核心门禁灯号（截尾前最大权重 `max_pre_truncation_weight`、稳定化最大权重 `max_stabilized_weight`、最小有效样本量比 `min_ess_ratio`、`t=g+` 最大加权 `|SMD|` 及每臂最小未删失人数）。
4. **第 5 步（并排 CIF 曲线、三阶对比卡与门禁失败关闭横幅）**：
   - 顶部常驻醒目黄色/琥珀色法规与方法学护栏横幅：**`synthetic_only` 纯合成教学演示（全部受试者均为 `SYN-*` 随机数生成）：非真实患者数据、非临床疗效证据、不可用于临床决策**；
   - **门禁通过（`gate_status === "passed"`）**：
     - 并排展示两幅阶梯 SVG 曲线：「朴素事后分组假阳性曲线（Naive Ever-Initiated）」vs「双侧宽限期分臂 IPCW-CCW 校正曲线（含合成 DGP Ground-Truth 虚线对照）」；
     - 展示三阶临床对比卡（① 朴素粗分析 → ② 1:1 PSM 仍残留不朽时间偏倚 → ③ 双侧 CCW 校正与白话归因解读）及多时点（60d/120d/180d）定量对照表与独立离线报告下载入口；
   - **门禁未通过（`gate_status === "blocked"`）**：
     - 强制渲染醒目红灯阻断横幅与逐条门禁违例明细，**不渲染任何 RD / RR / HR / sHR 效应点估计、曲线对比差值或三阶第三层数值**；
   - **全量 XSS 转义**：服务端 Python 使用 `html.escape(..., quote=True)`，前端 JS 统一通过 `escHtml()` 转义所有标题、标签、协变量名与错误消息。

---

## 4. `EmulatRx-E2` 代码级规范设计（本 PR 仅出规范，待启曈拍板后另开卡实施）

> **重要边界声明**：以下 `4.1–4.3` 为 `EmulatRx-E2`（保守增量 `6–9 h`）的完整设计契约与待确认事项；**本 PR 不包含任何 `E2` 后端或前端代码实现**。

### 4.1 拟议后端数据契约（`ccw_subject_trajectories.json` + 只读查询路由）
1. **落盘文件**：在 `run_grace_period_ccw()` 组装阶段（仅当显式启用或合成教学模式下），由内存 `clones_df`（`ccw.py:1583-1613`）与 `_fit_arm_specific_ipcw_and_aj()`（`ccw.py:1877-2127`）返回的期别矩阵 `(R1, W1, R0, W0)`（`R1:1900`、`W1:1903`、`R0:2015`、`W0:2061`，返回于 `2112-2127`）导出结构化只读文件 `ccw_subject_trajectories.json`，并写入 `run_manifest.json` 的 `output_paths` 与 `output_sha256`：
   ```json
   {
     "schema_version": "tte-ccw-subject-trajectory-v1",
     "source_mode": "synthetic_only",
     "measurement_scope": "mechanical_clone_censor_weight_illustration_only",
     "prohibited_interpretations": [
       "NOT_INDIVIDUAL_TREATMENT_EFFECT_ITE",
       "NOT_SINGLE_PATIENT_COUNTERFACTUAL_PREDICTION",
       "NOT_REAL_PATIENT_RECORD"
     ],
     "archetypes": [
       {
         "archetype_id": "shared_early_event_uninitiated",
         "label_zh": "宽限期内未给药即发生事件（双克隆共享早期事件）",
         "subject_id": "SYN-000014"
       },
       {
         "archetype_id": "grace_window_initiator",
         "label_zh": "宽限期内启动给药（策略 0 当期人工删失，策略 1 持续随访）",
         "subject_id": "SYN-000008"
       },
       {
         "archetype_id": "never_initiated_post_grace_survivor",
         "label_zh": "跨越 t=g 仍未启动（策略 1 在 t=g 人工删失，策略 0 持续随访）",
         "subject_id": "SYN-000003"
       }
     ],
     "subjects": {
       "SYN-000008": {
         "subject_id": "SYN-000008",
         "observed": {
           "initiation_day": 24.5,
           "duration_day": 152.0,
           "event_code": 1
         },
         "clones": {
           "initiate_within_grace": {
             "clone_arm": 1,
             "T_clone": 152.0,
             "event_clone": 1,
             "artificial_censored": 0,
             "censor_period": null,
             "period_trace": [
               {"period_idx": 1, "start_day": 0, "end_day": 10, "at_risk": true, "stabilized_ipcw": 1.0}
             ]
           },
           "never_initiate": {
             "clone_arm": 0,
             "T_clone": 20.0,
             "event_clone": 0,
             "artificial_censored": 1,
             "censor_period": 3,
             "period_trace": [
               {"period_idx": 1, "start_day": 0, "end_day": 10, "at_risk": true, "stabilized_ipcw": 1.04},
               {"period_idx": 2, "start_day": 10, "end_day": 20, "at_risk": true, "stabilized_ipcw": 1.11},
               {"period_idx": 3, "start_day": 20, "end_day": 30, "at_risk": false, "censored_reason": "initiated_in_period_3"}
             ]
           }
         }
       }
     }
   }
   ```
2. **只读 API 契约（拟议）**：
   - `GET /api/v1/tte/ccw/runs/{run_id}/subject-trajectories?subject_id=SYN-000008`
   - 强校验：`run.kind == "grace_period_ccw"`、`run.project_mode == "synthetic_only"`、`subject_id` 严格匹配 `^SYN-[0-9]{6,}$`；非 `SYN-*` 立即返回 `400 SYNTHETIC_ONLY_VIOLATION`。

### 4.2 `EmulatRx-E2` 防个体反事实 / 防 ITE 误读安全文案草案（待启曈审阅确认）
> **【拟议强制横幅文案 — 待启曈确认】**
> 「**单主体双克隆机制示意声明（非个体疗效预测 / 非 ITE）**：本图展示的 `SYN-*` 合成个体双泳道仅用于图解双侧 CCW 算法如何在程序上执行『1 人复制为 2 份克隆 → 偏离目标策略当期人工删失 → 由留在风险集内的同类未删失克隆承接 IPCW 权重』。在现实或合成观测中，任何个体只能经历一种真实给药历史，**双克隆泳道绝不代表同一患者的个体反事实结局对比（Individual Treatment Effect, ITE），严禁用于单患者个体化疗效判断或临床推荐。**」

### 4.3 待启曈拍板事项（`E2` 准入前提）
1. **主体开放粒度**：仅预设 3 类自动挑选的代表性 `SYN-*` 教学原型卡，还是额外允许下拉检索任意 `SYN-*` 编号（上限前 50 例以控制产物包体积）？
2. **安全文案措辞**：上述 `4.2` 防 ITE 误读横幅文案及「严禁在单主体卡片旁显示个体差值」规则是否满足方法学披露要求？
3. **门禁未通过时的行为**：当总体运行 `exit_code == 3`（如极端权重门禁阻断）时，单主体双泳道是隐藏 `stabilized_ipcw` 数值仅展示克隆/删失时刻，还是整卡随总体结果一并折叠阻断？
4. **排期优先级**：在 `E1` 验收合入后，是否立即排入 `E2`（`+6–9 h`）？

---

## 5. 独立完全合成正反验收标准（`E1` vs `E2`）

### 5.1 `EmulatRx-E1` 独立合成正反验收标准（本 PR 必须 100% 通过）
1. **正例 E1-P1（空效应不朽时间去偏与三阶对比闭环）**：
   - 在固定种子 `seed=20261130`、真值 `HR=1.0`（`scenario="null_effect"`）、宽限期 `g=60d`（`period_length_days=10`、`max_followup_days=180`、`cases=1800`）下调用 `POST /api/v1/tte/ccw/run-synthetic`：
   - 验证门禁通过（`gate_status == "passed"`），朴素事后分组与三阶卡第 1 阶粗分析、第 2 阶静态 `1:1 PSM` 均复现显著不朽时间假阳性保护效应（`RD < -0.10`），而第 3 阶双侧 CCW 在 180d 的 95% 聚类 Bootstrap CI 覆盖 `0.0`。
2. **正例 E1-P2（真实保护效应无偏恢复、`synthetic_only` 强声明与 XSS 防护）**：
   - 在保护效应场景（`scenario="protective_effect"`）且注入恶意标题/标签（如 `<script>alert(1)</script>` 与 `" onload="alert(1)`）时运行成功：
   - 验证双侧 CCW 180d 95% CI 覆盖合成 DGP 真值 `true_rd_event1` 且上界 `< 0`；向导与独立报告页面包含醒目 `synthetic_only` 及「非真实患者数据、非临床疗效证据」声明，且所有恶意标签被严格 HTML 转义、零裸 `<script>` 注入。
3. **反例 E1-N1（非法宽限期与时间网格越界阻断）**：
   - 提交 `grace_period_days <= 0`（如 `0`、`-10`）、`grace_period_days >= max_followup_days`（如 `180`、`210`）或无法被 `period_length_days` 整除的宽限期/评估时点（如 `g=65, Δ=10`），API 立即返回 HTTP `400/422` 与错误码 `INVALID_TIMELINE_WINDOW`；向导前端同步锁定第 4/5 步。
4. **反例 E1-N2 & E1-N3 & E1-N4（真实数据越界拒绝 + 极端权重门禁失败关闭 + 回滚开关与冻结文件零改动）**：
   - **真实数据越界**：传入 `source_mode="user_cohort"`、`project_mode="user_cohort"`、真实上传会话 `session_id` 或非 `SYN-*` 编号（如 `PT-0001`）立即返回 HTTP `400/422` 与 `SYNTHETIC_ONLY_VIOLATION`；`user_cohort` UI 模式下无合成 CCW 入口；
   - **门禁 Fail-Closed**：人工收紧 `max_pre_truncation_weight`（如 `1.02`）触发 `PRE_TRUNCATION_WEIGHT_EXCEEDED`（`exit_code == 3`）时，API 与报告仅返回诊断摘要、双克隆删失人数与失败原因，`ccw_estimates` 为 `null` 且磁盘与 HTML 中严禁出现任何效应点估计；
   - **回滚与冻结检查**：设置 `EMULATRX_ENABLE_WIZARD_CCW=0` 时向导隐藏入口且 API 返回显式关闭错误 `WIZARD_CCW_FEATURE_DISABLED`；`v1-codebase.ipynb`、`environment.yml` 与 `emulatrx_tte/ccw.py` 数学逻辑保持零改动。

### 5.2 `EmulatRx-E2` 独立合成正反验收标准（待启曈批准 `E2` 后实施验收）
1. **正例 E2-P1（三类典型 `SYN-*` 双克隆机械轨迹与 `clone_and_censor()` 精确对齐）**：
   - 在固定合成种子下，导出的三类原型（`≤ g` 未给药事件、`≤ g` 启动给药、`> g` 全程未启动）的 `T_clone`、`event_clone`、`artificial_censored`、`censor_period` 与 `emulatrx_tte.ccw.clone_and_censor()` 内存计算结果逐字段精确一致，且 `ccw_subject_trajectories.json` SHA-256 与 `run_manifest.json` 完全匹配。
2. **正例 E2-P2（个体轨迹汇总与总体删失漏斗守恒 & 防 ITE 声明必现）**：
   - 个体克隆状态汇总数严格等于 `ccw_attrition.json` 中 `artificially_censored_at_grace_end` 与 `artificially_censored_within_grace`；双泳道 SVG 页面显著展示防 ITE 误读横幅，且不含任何“单患者个体获益差值”字段。
3. **反例 E2-N1（非 `SYN-*` 或 `user_cohort` 运行越界拦截）**：
   - 对任何 `user_cohort` 运行 ID 或查询参数含非 `SYN-*` 编号（如 `subject_id=P001`）请求单主体轨迹，立即返回 `400/422 SYNTHETIC_ONLY_VIOLATION`。
4. **反例 E2-N2（总体门禁阻断时个体权重 Fail-Closed）**：
   - 当总体运行处于 `gate_status == "blocked"`（如极端权重违例）时，单主体接口严禁返回误导性的有效加权结局对比，并在界面突出显示总体阳性门禁阻断提示。
