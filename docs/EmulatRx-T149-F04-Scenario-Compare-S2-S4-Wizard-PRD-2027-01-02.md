# T149 F04 · 纯合成 S2 / S4 与冻结设计 A/B 向导

**一眼摘要**：第 5 步新增 S2 预设亚组、S4 暴露错分及冻结设计 A/B 预检抽屉。<br>
**一眼摘要**：A/B 仅显示方案字段差异、保留人数、加权 ESS、最大加权 |SMD| 和门禁；不显示结局效应、区间或赢家排行。<br>
**一眼摘要**：所有入口限 `synthetic_only`、`SYN-*`，独立开关可立即回滚；只读比较不改冻结快照。

## 决策来源与使用者目标

Owner 于 2027-01-02 19:19 CST 确认（Plannotator `msg_01MBB20CAP70JE5BCHD27KJJSC`，回答 `q-728d9429`）：**“只看方案差异、人数、平衡和检查结果”**。因此首版 A/B 只用于解释冻结方案的预检诊断权衡，不提供结局点估计、置信区间或“方案 A 优于 B”的排序。

## 行为契约

1. 选择两个同租户、已完成或门禁阻断的纯合成冻结运行。服务端验证两个 `frozen_design.json` 的冻结摘要、标准化方案摘要及预检来源摘要；草稿、篡改、缺失和跨租户运行失败关闭。
2. 并排显示两个运行 ID 与冻结 SHA-256、保留 N、加权 ESS、最大加权 |SMD|、门禁状态，以及 `field_diff`。B − A 只计算 N 和 ESS 的诊断差值；任一计数格 `<5` 时执行主格与互补格遮蔽。
3. 若合成种子、例数或来源队列字节摘要不同，显示 **“不可直接比对（不同合成批次/种子）”**。始终显示 **“两份设计可能对应不同目标试验与 estimand，仅展示预检诊断权衡，严禁作赢家排行或按结局挑方案”**。
4. S2 抽屉只运行协议已预设的最多三项基线亚组，直接复用现有 S2 内核的森林图、小格遮蔽与低 ESS 行熔断；S4 抽屉直接复用既有聚合 QBA/PBA 服务，缺少工件时显示“不可用”。切换抽屉保留既有 NCO 与预检门禁红色告警。
5. 三个入口在 `user_cohort` 模式与各自功能开关关闭时隐藏。REST 新增 POST 必须同源；开关关闭须在运行查找及文件读取之前返回 503。非合成输入在任何运行目录访问前返回 403。

## 接口与验收

CLI：`compare-frozen-designs --run-a <dir> --run-b <dir>`。MCP：`compare_frozen_synthetic_designs(run_id_a, run_id_b)`。REST：`POST /api/v1/tte/designs/compare`、`POST /api/v1/tte/wizard-subgroup-hte`，S4 使用现有 `POST /api/v1/tte/exposure-misclassification-qba`。返回结构定义于 `schemas/tte-scenario-compare-v1.schema.json`。`EMULATRX_ENABLE_SCENARIO_COMPARE=0` 独立回滚比较；S2/S4 分别沿用 `EMULATRX_ENABLE_SUBGROUP_HTE` 和 `EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA`。

验收矩阵：`SYN-WIZ-01` 正向与数值对照；`SYN-WIZ-02` 稀疏格、缺席 S4、不同来源与红告警保留；`SYN-WIZ-03` CSRF、草稿、篡改、非合成和后 t0 拒绝；`SYN-WIZ-04` 独立开关与 CI 零孤儿测试。仅允许虚构 SYN 数据；本工作止于 Draft PR 与同 HEAD CI。
