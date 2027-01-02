# EmulatRx T149 F01 · 合成入组流失与证据映射审计

一眼摘要：仅对 `SYN-*` 合成队列，在冻结方案约束下展示逐步纳排、双臂 ESS、基线 `max|SMD|` 与三种缺失策略对照。
一眼摘要：每步以实际上一阶段保留者为分母；`t0` 当日、之后及同日顺序不明的测量一律列为 `invalid_temporality`，不能通过缺失保留策略。
一眼摘要：输出确定性 JSON/Markdown 与按运行绑定的上游收据；法规表只标记合成演示、待真实来源证据或不适用，绝不声明审批结论。

## 研究者协议与门禁

`protocol.attrition_audit` 明确写入 `missing_policy`、`eligibility_order`、`min_arm_n`、`min_arm_ess`、`max_abs_smd`、`positivity_epsilon`。缺字段为输入错误（CLI `exit 2`）。三种策略分别传播自己的保留人群；`explicit_missing_indicator` 是诊断对照，不代表缺失者已被 eGFR 资格证实。每一规则按双臂互斥划分 `met`、`not_met`、`missing`、`invalid_temporality`，四项之和必须等于该步输入。空臂或协议门禁失败时 `gate_status=blocked`、CLI `exit 3`、无效应输出。

每步单独列出保留者的双臂 ESS、最大两两 `|SMD|` 及因缺失或无效基线时序未参与 SMD 的协变量；缺失策略表也列出 `max|SMD|` 与排除名单。本功能限定 `synthetic_only` 与全部 `SYN-*` 标识，故为可核算分区保留精确小单元格整数（包括 `<5`）；这些数值仅供合成演示，绝不可用于真实或脱敏患者数据展示。
设计预检在冻结前对生成的合成基线队列执行同一组显式入组门禁；预检阻断的设计不得冻结。

## 安全与溯源

仅接受 `synthetic_only` 与所有受试者 ID 为 `SYN-*` 的队列。运行目录是上游产物唯一查找范围；冻结收据的内容摘要必须与其声明及运行状态一致。缺失的 `time_zero.svg`、S1、S3、S4 明示 `not_present`。审计展示 NCO 红灯布尔状态，不输出结局计数或效应。`EMULATRX_ENABLE_ATTRITION_AUDIT=0` 关闭新 CLI、REST、MCP 与 Web 入口，历史 `eligibility_attrition.csv` 继续保留原字段。

## 工件与入口

- `synthetic_attrition_audit_v1.json` 遵循 `schemas/tte-attrition-audit-v1.schema.json`。
- `regulatory_audit_bundle.md` 是可逐字节比较的纯文本。
- CLI `python -m emulatrx_tte attrition-audit --run-dir …`；REST `POST /api/v1/tte/runs/{run_id}/attrition-audit`；Web `GET /runs/{run_id}/attrition-audit`；MCP `run_synthetic_attrition_audit(run_id)`。MCP 通过既有 `export_tte_artifact(mode="base64_chunk")` 取 Markdown 完整字节。

## 法规证据边界

每项记录必须给出 `standard`、`version_date`、`section`、`scope_limitation` 和严格三态 `synthetic_demonstrated | requires_real_source_evidence | not_applicable`。TARGET 2025 是报告指南，Item 8 的合成纳排流程可以演示；真实来源、质量与研究执行证据仍待取得。FDA ECT 2023 标为 **Draft — Not for Implementation**。FDA EHR/Claims 2024 为 Final，但真实 EHR/理赔适用性、完整性和溯源不能由合成数据证明。FDA 采纳的 ICH M14 Final 限于使用 RWD 的**非干预药物安全性研究**；肿瘤疗效申报不适用。

## 验收

`SYN-ATTR-01..07` 覆盖 200 人参考漏斗 `200 → 174 → 137`、eGFR 步 `83/10/44`、三策略终点 `83/127/137`、顺序与下游传播、结局盲法、严格时序、同摘要跨运行隔离、篡改、零权重、回滚及 CI 孤儿清单。
