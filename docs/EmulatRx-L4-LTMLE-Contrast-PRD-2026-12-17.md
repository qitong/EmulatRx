一眼摘要：L4 在完全合成 person-period 队列上估计纵向 LTMLE 的逐期主事件累计发生率。
一眼摘要：同协议呈现参数化 g-formula 对照，严格执行动态支撑、截尾前累积权重和有效样本量门禁。
一眼摘要：所有输出只用于方法学教学，不构成临床疗效证据或处方建议。

# EmulatRx-L4 · 纵向 LTMLE 与 g-formula 对照

## 输入与协议

协议见 `schemas/tte-ltmle-v1.schema.json` 与 `examples/tte_ltmle_v1.json`。`data_mode` 固定为 `synthetic_only`；CSV 为期号从 0 连续开始的受试者纵向记录。`positivity_gate.max_cumulative_ipw` 必须预先指定，合法范围为 `(1, 500]`，没有默认值。动态阈值干预只能使用当前或先前已观测协变量。

## 估计与门禁

对每个策略、每个时间点，逆序拟合条件期望并以加权 logistic 波动更新。竞争事件将未来主结局累计指标固定为 0，主事件固定为 1；对继续随访的无事件个体使用下一期的靶向预测作为伪结局。治疗、期内未删失、期后继续随访分别建模。预设逐期遵循人数、条件概率、截尾前最大累积权重和 Kish ESS 任一越界即阻断第三阶点估计与曲线。若出现小于 5 的单元，统一遮蔽关联计数。

受试者聚类 EIC 区间为主区间，受试者整群 Bootstrap 为交叉核验。并排卡展示 LTMLE 与 g-formula 的风险及自然病程校准状态。LTMLE 的双稳健性是识别假设与至少一组序贯模型正确下的大样本性质，不保证有限样本零偏倚；两组同时失配仍可偏倚。两估计器分歧不能唯一归因于某个 nuisance 模型，应核查自然病程残差及累积权重分布。

## 入口与回滚

CLI：`validate-ltmle-protocol`、`synth-ltmle`、`run-ltmle`。REST：`POST /api/v1/tte/ltmle/run-synthetic`。MCP：`run_ltmle_synthetic` 与 `emulatrx://schemas/tte-ltmle-v1`。`EMULATRX_ENABLE_LTMLE=0` 禁用运行和读取。

门禁阻断时只保留 `ltmle_diagnostics.json` 与 `ltmle_report.html`，不发布 `ltmle_estimates.json` 或 `ltmle_vs_gformula_cif.svg`。
