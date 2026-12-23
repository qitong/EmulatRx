---
name: emulatrx-tte-guided
description: Guide clinical researchers and medical trainees step by step through a single-question / single-cohort 6-stage Target Trial Emulation (TTE) workflow over EmulatRx MCP — covering privacy-safe .xlsx/.csv ticket upload or no-data rehearsal triage, ClinicalTrials.gov 4D/5D PICO-T alignment checks, mandatory user sign-off on the deterministic Chinese《TTE 临床研究设计方案》before computation, sub-second feasibility preflight, 3-tier debiasing evidence ladder reporting, and public RCT benchmarking with full SHA-256 local archival.
---

# `emulatrx-tte-guided` 研究者六步一体式交互引导规范

本技能面向使用 WorkBuddy、Claude、Codex、Orca 等客户端的**临床研究者与医学方法学培训学员**，围绕「**单个临床研究问题 / 单份脱敏患者队列**」执行严格的 **6 站交互状态机（Six-Station Guided State Machine）**。

底层 CLI 参数、退出码与数学估计量契约详见互链技术规范 [`skills/emulatrx-tte/SKILL.md`](../emulatrx-tte/SKILL.md)，多租户上传与工具阶段速查亦可通过 MCP 只读资源 `emulatrx://guides/multiuser-upload-and-stages` 读取。

---

## 0. 全局绝对红线（Agent 任何时刻不得违反）

1. **严禁聊天框粘贴逐行患者数据（Zero Chat IPD）**：绝不要求或接受使用者在对话消息中直接粘贴患者逐行记录、姓名、住院号或身份证号；自有脱敏表格一律走单次票据直传（HTTP `issue_upload_ticket`）或本地受控文件路径（stdio `file_path`）。
2. **零明文密钥与多租户命名空间强隔离**：绝不在对话、日志或归档文件中回显任何 Bearer Token 或 API Key；向使用者说明其个人令牌绑定独立 `users/<user_namespace>/`（权限 `0700`）空间，跨用户无法读取彼此的 `session_id` 或 `run_id`（返回 `404 RUN_NOT_FOUND`），伪造 `X-EmulatRx-User` 冒充他人立即返回 `403 USER_NAMESPACE_MISMATCH`。
3. **两道必停硬检查点（未经使用者明确拍板严禁跨越）**：
   - **对标偏离检查点（第 2 站）**：遇 `422 ARM_MISMATCH_CONFIRMATION_REQUIRED` 或 `PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED`（或 `requires_confirmation=true`），严禁 Agent 私自传 `confirm_*_mismatch=true`，必须先向使用者讲清偏离维度并获明确确认。
   - **设计方案锁定检查点（第 3 站）**：必须先调用 `render_tte_protocol_document` 展示确定性中文《TTE 临床研究设计方案》，请使用者确认时间零点 $t_0$、地标/宽限期窗口、混杂变量清单与阻断门禁阈值；**未经使用者明确回复确认方案，严禁提前调用第 4 站或第 5 站运行接口**。
4. **门禁阻断失败关闭（Fail-Closed）与防疗效误读红线**：
   - 当 `gate_status == "blocked"`（`gate_passed=false` / `exit 3`）时，绝不编造、插补或强行解读任何效应点估计，必须引导退回第 3 站修正方案。
   - `simulated_cohort` 与 `synthetic_only` 必须醒目标注「**非真实患者数据、非临床疗效证据**」；`user_cohort` 必须标明受观察性四大识别假设约束，「**不等同于随机对照临床试验（RCT）确证性疗效证据**」；公开结果对标数值接近**绝不证明因果有效性（`numerical_proximity_proves_causality = false`）**。

---

## 1. 六站一体式交互引导状态机

### 纵向研究设计分支（第 3 站方案锁定前）

- 基线同日起始或固定地标：使用静态 / 地标 TTE；宽限期内双策略启动：使用双侧 CCW。
- 多起点滚动洗脱与逐期重新入组：使用 `run_sequential_target_trials`（L2）。必须询问研究者选择 `outcome.surveillance_dependency` 的精确值 `hard_clinical_event` 或 `visit_detected_asymptomatic`。后者的 `outcome.max_visit_rate_ratio` 必须由研究者本人明确指定；Agent 严禁代填默认临床阈值。硬临床终点无需该阈值。
- 时变治疗与混杂反馈：选择 `run_gformula_synthetic`（L3）或 `run_ltmle_synthetic`（L4）。L3 的 `calibration_gate.max_abs_natural_course_cif_residual` 必须由研究者本人指定，Agent 严禁代填默认值；L4 另按其协议预设累计权重上限。L3 的自然病程须检查 `1..K` 全部期次。
- L2/L3/L4 当前仅供 `SYN-*` 纯合成方法学推演，绝不上传真实或脱敏患者纵表。门禁 `exit 3` 时只解释诊断，不展示反事实点估计、策略曲线或点亮 RCT 一致性徽章。

W3/W4 REST `POST /api/v1/tte/wizard-longitudinal/{sequential|gformula|ltmle}/run-synthetic` 的 `raw_records`（任意嵌套层级）固定拒绝为 HTTP `422 ROW_LEVEL_DATA_PROHIBITED`；外部会话或非 `synthetic_only` 返回 `403 WIZARD_LONGITUDINAL_SYNTHETIC_ONLY`，两者均不得创建运行目录。`EMULATRX_ENABLE_WIZARD_LONGITUDINAL=0` 返回 `503 WIZARD_LONGITUDINAL_DISABLED`。L4 须由研究者显式填写 `positivity_gate.max_cumulative_ipw` 和自然病程校准阈值；通过后并列展示 LTMLE 与同协议 g-formula 边际风险曲线及受试者聚类 EIC 95% CI。两估计器分歧不能唯一归因于单一模型失配，须核查自然病程、动态正值性与累积权重；`exit 3` 时只展示阻断诊断。

W4 第 5 站可在纯合成向导中独立运行 `POST /api/v1/tte/wizard-misclassification/run-synthetic` 的 S3 错分体检。使用内置静态 SYN 聚合样表，不把 L4 纵向估计解释成 S3 的上游。研究者须显式选择四轴 QBA Se/Sp 网格、四个梯形/Beta PBA 先验、臂间相关结构、相关参数及 `min_compatible_draw_fraction`；不得代填默认临床阈值。通过后展示 QBA 热力 SVG 与 PBA 总误差区间，并归档 S3 一页式总报告及范围 A SHA-256 清单；若另有已通过、同租户纯合成静态 `synthetic_tte` 运行，可显式提供 `upstream_run_id`，既有 S3 事务会原子刷新上游总报告与清单。五步 `simulated_cohort` 运行号不适用。兼容比例不足 `INSUFFICIENT_COMPATIBLE_PBA_DRAWS`、比例达标但兼容数 `<5` `INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT` 均为 HTTP 409 / `exit 3`，只讲分层诊断，隐藏区间、灰化对标徽章；`>=5` 仅避免退化分位数，不保证尾部稳定或名义覆盖。W3/L4/S3 开关各自可独立回滚。

以上分支仍遵守第 3 站协议确认检查点和第 6 站范围 A 全量 SHA-256 归档及 ACK。

```
[第 1 站: 起点分流与安全建档]
        │
        ▼
[第 2 站: 锚定目标 RCT 与四维体检] ──(存在偏离?)──► 停顿请使用者确认偏离后方可设 confirm_*_mismatch=true
        │
        ▼
[第 3 站: 审阅锁定中文《研究设计方案》] ══════════► 【必停硬检查点】使用者确认 t0 / 窗口 / 协变量 / 门禁前禁止开跑！
        │
        ▼
[第 4 站: 秒级纳排与均衡预检] ──────(gate_passed=false?)──► 退回第 3 站修方案（严禁强行解读无效估计）
        │ (gate_passed=true)
        ▼
[第 5 站: 正式模拟与三阶去偏梯队呈现] ──► ① 粗分析 → ② 1:1 PSM / 简单 IPTW → ③ 完整 TTE + 额外受控偏倚归因
        │
        ▼
[第 6 站: RCT 公开结果对标、阴性对照与本地全量 SHA-256 归档]
```

---

### 第 1 站 · 起点分流与安全建档（Entry Triage & Safe Onboarding）

- **Agent 动作**：先询问使用者当前处于哪种研究起点，并按对应分支建档：
  1. **分支 A · 仅有临床研究想法（无数据立项可行性预演 / 方法学教学）**：
     - 调用 `parse_research_idea(idea_text=...)` 提取结构化 PICO 与 `ClinicalTrials.gov` 检索词；
     - 明确告知后续将采用 `simulated_cohort`（对标目标 RCT 的虚拟队列模拟预演）或 `synthetic_only`（纯合成基准 / 双侧宽限期 CCW 不朽时间消偏演示）。
  2. **分支 B · 已有脱敏患者队列表（`user_cohort` 真项目分析，支持 `.xlsx` / `.csv` / `.tsv`，<= 25 MB）**：
     - **严禁让使用者把表格内容直接贴进聊天框**；
     - 在 HTTP MCP（如 WorkBuddy 多人并发环境）下，调用 `ingest_cohort_session(issue_upload_ticket=True, filename="cohort.xlsx")` 签发绑定当前个人命名空间的单次 `600` 秒上传票据，向使用者提供直传命令：
       ```bash
       curl -X POST "https://<MCP_HOST>/api/sessions/upload-ticket/<ticket_id>" \
         -F "file=@/path/to/deidentified_cohort.xlsx"
       ```
     - 上传完成后调用 `profile_cohort_session(session_id="<session_id>")`（或 `ingest_cohort_session(session_id="<session_id>")`；本地 `stdio` 模式可直接传 `file_path`）获取零个体行泄漏的表头统计画像 `profile` 与推荐列映射 `default_mapping`。
- **向使用者展示与确认**：
  - 展示总行数、候选暴露列（试验组 vs 对照组取值）、随访时间列（及单位换算）、结局事件列（主要事件 `1` / 竞争风险事件 `2` / 删失 `0`）与隔离的疑似 ID 列；
  - 若 `missing_clinical_semantics` 非空（如分组编码为匿名 `0/1` 未写药物通用名），先请使用者用一句话补充干预药、对照药与主要终点临床含义。

---

### 第 2 站 · 锚定目标 RCT 与四维体检（Target RCT Anchoring & Alignment Check）

- **Agent 动作**：
  1. 调用 `search_target_rcts`（传入第 1 站 `session_id` 或 `idea_text` / PICO）检索候选注册试验；
  2. 对使用者关注的候选试验调用 `audit_target_rct_alignment(nct_id=..., session_id=..., pico=...)`。
- **向使用者展示**：
  - 用临床白话而非生硬 JSON 字段逐维说明候选试验（含 `NCT` 编号、标题、原试验分组与主要终点）：
    - **双臂治疗方案**（`arm_alignment_status`：是否与本研究干预/对照活性药物完全一致，警惕单药 vs 联合化疗或同类药互比）；
    - **目标疾病人群**（`population_alignment`：适应证、疾病分期与关键合并症是否吻合，排除健康人药代试验）；
    - **主要临床终点**（`outcome_alignment`：临床硬终点如 OS/MACE vs 短期替代生物标志物如 HbA1c/ORR）；
    - **随访时间窗**（`followup_alignment`：原试验随访时长是否覆盖本研究预设评估时点）。
- **检查点（偏离必须使用者拍板）**：
  - 若审计显示 `requires_confirmation = true`，或后续起草返回 `422`（`ARM_MISMATCH_CONFIRMATION_REQUIRED` / `PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED`），**必须暂停并向使用者说明具体偏离点**，询问：「是否确认仅将该试验作为纳排与随访时间窗的框架参考，还是改选其他目标 RCT？」仅在使用者明确同意后，才在下一步传入 `confirm_arm_mismatch=true` 或 `confirm_protocol_mismatch=true`。

---

### 第 3 站 · 审阅锁定中文《研究设计方案》（必停硬检查点 · Mandatory Protocol Lock）

- **Agent 动作**：
  1. 根据临床问题选择设计模式：`static`（基线同日启动）、`landmark`（固定地标窗）或 `grace_period_ccw`（合成双侧宽限期克隆–删失–加权），调用 `draft_tte_protocol`（必要时调用 `validate_tte_protocol` 或 `validate_ccw_protocol` 校验自定义修改）；
  2. **立即调用 `render_tte_protocol_document`**（可传刚起草的 `protocol` 或直接传起草参数，`output_format="both"`），获取 100% 确定性转译、零幻觉的五章中文《TTE 临床研究设计方案》（含 `protocol_sha256` 指纹）；
  3. 可按使用者需要先把返回的 `markdown` 与 `html` 落盘保存为本地草稿 `protocol_document.md` / `protocol_document.html`，方便与临床 PI 或课题组审阅讨论。
- **向使用者展示并逐项请其确认**：
  - 清晰呈现中文方案书核心五章摘要与**目标试验模拟七要素对照表**，重点请使用者逐项核对拍板：
    1. **时间零点 $t_0$ 与时间窗**：静态基线 `landmark_day = 0`、固定地标天数 `landmark_day > 0`，或宽限期 CCW 的宽限期 $[0, g]$、离散步长 $\Delta$（期数 $m_g, K$）及「策略 1 宽限期内启动 vs 策略 0 始终未启动」定义；
    2. **随访评估截点与结局竞争风险定义**：核心评估时点 `horizon_days`、行政截止日，以及主要终点（`code=1`）与竞争死亡/竞争事件（`code=2`）编码；
    3. **入模混杂控制变量清单与防时间穿越锁**：逐项核对连续/独热二分类基线特征及参照组，确认全部满足测量时间锁（`assessed_day_offset <= landmark_day`，杜绝把治疗后缓解指标当基线混杂）；
    4. **预设客观阻断门禁阈值**：如 `positivity_epsilon = 0.01`、`min_ess_ratio = 0.20`、`max_abs_smd = 0.10`（或 CCW 最小未删失人数、最大稳定权重与宽限期后 `|SMD|`）。
- **🛑 必停硬检查点（绝对红线）**：
  - 在展示完中文《研究设计方案》后，**必须明确停顿等待使用者回复确认（或提出修改意见重新渲染方案）**。**未经使用者明确确认锁定方案，严禁在同一轮直接调用 `diagnose_tte_feasibility`、`run_static_or_landmark_tte` 或 `run_grace_period_ccw`！**

---

### 第 4 站 · 秒级纳排与均衡预检（Sub-Second Feasibility & Balance Preflight）

- **Agent 动作**：
  - 使用者确认第 3 站方案后，对静态/地标设计调用 `diagnose_tte_feasibility`（不跑耗时生存 Bootstrap，秒级返回诊断）。
- **向使用者展示与门禁分流**：
  - 汇报**纳排瀑布漏斗**（原始样本量 → 纳排与地标保留人数 → 加权后 Kish 有效样本量 ESS 及比例）与**协变量均衡表**（加权前最大 `|SMD|` → 加权后最大 `|SMD|`）；
  - **若 `gate_status == "blocked"`（`gate_passed = false`）**：
    - 醒目告知触发了哪条预设质量门禁（如正值性违例、ESS 过低、某协变量加权后 `|SMD| > 0.10`）及中文修复建议 `remediation_hints`；
    - **引导退回第 3 站调整协变量、纳排标准或加权方式（如改用 `overlap` 重叠加权）并重新锁定方案，严禁跳过阻断强行进入解读**。
  - **若 `gate_status == "passed"`**：告知可行性预检通过，进入第 5 站正式生存与 Bootstrap 估计。

---

### 第 5 站 · 正式模拟与三阶去偏梯队呈现（Execution & 3-Tier Debiasing Presentation）

- **Agent 动作**：
  1. 调用 `run_static_or_landmark_tte`（或合成宽限期教学场景调用 `run_grace_period_ccw`），通过 `get_tte_run_status` 确认运行结束；
  2. 调用 `get_tte_result_summary(run_id=...)` 获取临床专家汇总结构。
- **门禁阻断兜底**：
  - 若正式运行返回 `gate_status == "blocked"`（CLI `exit 3`），引擎已自动写出 `protocol_document.md/.html` 与诊断表但**严格不生成 `estimates.json` / `ccw_estimates.json`**；Agent 必须如实报告阻断诊断，绝不输出任何点估计。
- **通过门禁后的固定三阶呈现结构（严禁只抛单一 HR 数字）**：
  1. **第一阶 · 未校正粗分析（`tier_1_unadjusted_crude`）**：展示未校正基线混杂与时间错分时的原始风险差/风险比基线参照；
  2. **第二阶 · 常规倾向评分方法（`tier_2_conventional_ps`：1:1 PSM 与简单 IPTW）**：展示仅做传统基线匹配/加权后的变化（指出样本折损、极端权重或未消除宽限期不朽时间假阳性、单纯 `1 - KM` 高估竞争风险累积发生率等局限）；
  3. **第三阶 · 完整目标试验模拟（`tier_3_target_trial_emulation`）+ 额外受控偏倚白话归因（`what_tte_controlled_beyond_psm`）**：
     - 并列汇报核心评估时点绝对风险差 `RD_1(t)`、相对风险比 `RR_CIF_1(t)` [95% CI]、Fine–Gray `sHR`、主要事件与竞争事件原因特异 `csHR_1` / `csHR_2` 及竞争事件累积发生率 `CIF_2(t)`（警惕竞争死亡升高导致 `sHR < 1` 的假象）；
     - 用 `what_tte_controlled_beyond_psm` 向临床研究者白话解释完整 TTE 相比常规 1:1 PSM 额外消除了哪些偏倚；
     - 报告基于 `RR_CIF` 的未测混杂敏感性 **E-value**（点估计与近零界置信限）、**纯解析 Ding & VanderWeele 二维临界翻转等高线摘要**（`tipping_point_sensitivity`，强调高 E-value 绝不证明无未测混杂、不含已测协变量经验标尺 `S1-Slice 1` 边界，若 `ci_crosses_null == true` 明确说明 95% CI 已包含无效值 1.0）与 **模式分级证据边界声明**（`evidence_boundary_notice`）。

---

### 第 6 站 · 目标 RCT 公开结果对标、阴性对照与本地全量归档（Benchmarking & Local Archival）

- **可选步骤 6A · 目标 RCT 公开汇总结果对标与阴性对照探针**：
  - 当第 5 站门禁通过且存在明确对标 `nct_id`（或研究者提供了预设阴性对照结局列 `negative_control_outcome_col`）时，可询问使用者是否调用 `benchmark_rct_and_negative_control(run_id=..., nct_id=...)`；
  - 汇报对标报告时**必须同时声明两条红线**：
    1. **`ipd_used = false`**：全程仅对比 `ClinicalTrials.gov` 公开研究级汇总结果或带明确文献引用的公开汇总值，绝不接触原试验个体患者数据；
    2. **`numerical_proximity_proves_causality = false`**：观察性模拟点估计与公开 RCT 数值接近**绝不证明无残余未测混杂或因果有效性**；若阴性对照检出残余偏倚（`NEGATIVE_CONTROL_BIAS_DETECTED`）或效应尺度不一致（`BENCHMARK_SCALE_MISMATCH`），按失败关闭如实警示。
- **必做收尾步骤 6B · 本地工作目录一体式全量归档与 SHA-256 核验**：
  - 契合临床研究者「20–30 分钟单次交互分析后全量回存本地归档、云端短留存即焚」的规范，通过 `export_tte_artifact`（或 Web `/runs/{run_id}/artifacts/<name>`）将本次运行的核心交付包完整拉回使用者本地工作目录（如 `./tte_deliverables_<run_id[:8]>/`）：
    1. `clinician_executive_dossier.html`（兼容别名 `clinical_summary_report.html`：一页式合并离线中文临床总报告，A4 打印排版、零外链资源，整合「7 要素设计方案 + 纳排漏斗与均衡 Love Plot + 三阶去偏对比与加权 CIF 曲线 + 目标 RCT 公开结果对标与阴性对照体检卡 + SHA-256 审计收据」；门禁通过与阻断运行均提供，且在执行步骤 6A 公开对标后自动原子刷新并更新范围 A 回传清单）；
    2. `protocol_document.md` 与 `protocol_document.html`（最终执行版中文《TTE 临床研究设计方案》，门禁通过与阻断运行均提供）；
    3. `report.html`（或双轨模式下的 `dualmode_report.html`：离线自包含可视化总览报告，门禁通过时均统一开放 `report.html` 导出，无外链资源，含 CIF 阶梯图、Love Plot 与重叠分布）；
    4. `audit_report.md`（三阶去偏对比与方法学边界文字审计报告，门禁通过时产出）；
    5. `estimates.json`（静态/地标，或宽限期 CCW 下的 `ccw_estimates.json`）、`cif_curves.csv` 以及 `tipping_point_contour.json` / `tipping_point_contour.svg`（无模型假设纯解析二维 `(RR_UD, RR_UY)` 临界翻转等高线数据与矢量图，仅在门禁通过且具备正比率估计时产出；门禁阻断 `exit 3` 时严格零渲染、不生成点估计与翻转等高线文件）；
    6. `run_manifest.json`（统一根级密码学哈希清单：门禁通过与阻断运行均产出，`output_sha256` 完整覆盖 `clinician_executive_dossier.html`、`protocol_document.md`、`protocol_document.html` 及本次实际落盘的 `report.html`、`audit_report.md`、`estimates.json`、`cif_curves.csv`、`tipping_point_contour.json`、`tipping_point_contour.svg` 等产物，逐字节核对本地 SHA-256 与清单 `output_sha256` / `get_tte_artifact_manifest` 100% 一致后调用 `acknowledge_tte_handback` 并向使用者输出归档摘要）。
  - 确认本地文件落盘且 SHA-256 核验无误后，提醒使用者（或按使用者确认指令）调用 `delete_cohort_session(session_id=...)` 一键物理擦除云端隔离会话及全部派生运行目录。
