# 一眼摘要：W3 五步向导接入 L2 与 L3 纯合成纵向实验台
> 仅接受 `synthetic_only`、`SYN-*` 合成队列；上传会话返回 403。
> L2 检出门禁与 L3 自然病程校准阈值必须由研究者显式预设；阻断态只显示诊断。

第 3 步选择 L2 多起点序贯目标试验或 L3 参数化 g-formula。第 4 步配置门禁阈值并运行。第 5 步先展示全期诊断，通过后才展示三阶去偏比较、引擎原版 SVG 与离线报告。`exit 3` 首屏红灯，不发布反事实估计和策略曲线，对标徽章置灰。切换步骤或子模式时取消在途请求。

`POST /api/v1/tte/wizard-longitudinal/{sequential|gformula}/run-synthetic` 继承 Web Basic 与命名空间 Bearer 鉴权。`session_id`、`user_cohort`、`data_mode != "synthetic_only"` 或外部队列返回 `403 WIZARD_LONGITUDINAL_SYNTHETIC_ONLY`；任意层 `raw_records` 返回 `422 ROW_LEVEL_DATA_PROHIBITED`，拒绝后运行根目录零新增运行目录。`EMULATRX_ENABLE_WIZARD_LONGITUDINAL=0` 返回 503；底层 L2/L3 开关分别返回 503。协议缺失预设门禁返回 422。运行和报告沿用租户锁、配额、软链保护与范围 A SHA-256 清单。

| 验收 | 正例 | 反例 / 阻断 |
| --- | --- | --- |
| SYN-W3-01 · L2 | 标准滚动入组通过；显示全期诊断、三阶估计、SVG 与离线报告 | 访视不对称叠加访视检出依赖型结局并预设上限 1.5，或选择零支撑场景，得到 `exit 3`；估计、曲线与对标徽章不发布。硬临床终点下的访视不对称只发警告 |
| SYN-W3-02 · L3 | 研究者填写动态阈值和自然病程校准阈值后通过；逐期诊断与三阶比较可见 | 阈值缺失返回 422；严格校准阈值触发 `exit 3`，估计与曲线不发布 |
| SYN-W3-03 · 边界 | Web Basic 与命名空间 Bearer 均经鉴权；切换步骤、子模式或编辑配置撤销在途结果 | `session_id`、外部队列及 `user_cohort` 返回 403 且不创建 run manifest；关闭 W3 或 L2/L3 开关返回 503 |
