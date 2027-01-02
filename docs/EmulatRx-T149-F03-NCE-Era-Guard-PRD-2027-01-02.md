# EmulatRx T149 F03 · 基线前 NCE / 日历年代 / 访视频次诊断 PRD

## 一眼摘要

纯合成 `SYN-*` 队列新增独立 NCE 关联卡、年代分层表及访视频次/发现延迟诊断，原 NCO 全期与风险窗收据始终保留。
所有 NCE 生物学排除理由、基线前窗口和告警阈值由研究者显式提供；缺项失败关闭，红灯压制正向一致性徽章。
本人于 2027-01-02 19:19 CST 确认选型 A（Plannotator msg_01MBB20C83AZH4C76VHM7CCZ2N，答复 q-ea0310a2）：只输出诊断和告警，要求填写阴性对照理由，不做扣减；本 Draft 保持可回滚。

## 范围、输入和门禁

- Issue：[`qitong/EmulatRx#73`](https://github.com/qitong/EmulatRx/issues/73)。本 Draft 仅供评审，不进入发布。
- 共用引擎 `emulatrx_tte/nce_era_guard.py`；CLI `nce-era-guard --input --out`、REST `POST /api/v1/tte/nce-era-guard`、MCP `analyze_synthetic_nce_era_guard` 和 Step-5 独立抽屉使用同一计算。契约为 `schemas/tte-nce-era-v1.schema.json`。
- 请求只接受 `project_mode=synthetic_only` 和每行 `SYN-*` 主体 ID；既有 `user_cohort` 或非合成运行被拒绝。任何未批准的请求、协议或行字段均拒绝，聚合结果不含主体 ID。
- 绑定 `run_id` 时，行主体 ID 集、治疗臂和主事件标记必须与服务端锁定的 `screen/eligible_cohort.csv` 完全一致；收据只记录源运行 ID 和队列 SHA-256，不回传主体清单。
- 协议必填：`t0_day`、严格早于 `t0` 的 `nce_window`、有意义的 `nce_exclusion_rationale`，以及显式 `nce_alpha`、`max_abs_nce_rd`、`max_visit_rate_ratio`。软件不提供临床阈值默认值。
- 每行必填二元 NCE、结局、治疗、真实结局和按访视检出结局，以及年代和正访视间隔；NCE=1 必须有窗内暴露日，检出事件必须有非负发现延迟。无同期治疗和对照重叠时报 `NCE_ERA_POSITIVITY_COLLINEAR`，退出码 3 / REST 409，并附两臂人数诊断。
- 校验错误返回机器码、退出码 2 / REST 422；非合成返回 403，跨源请求返回 403。`EMULATRX_ENABLE_NCE_ERA_GUARD=0` 使所有新入口退出码 2 / REST 503，原 NCO 和 benchmark 继续可用。

## 计算与解释

- NCE 卡计算两组粗结局风险差 `RD_NCE`、非合并二项标准误、Wald `z` 和双侧正态 `p`；仅当 `p<=nce_alpha` 且 `|RD_NCE|>max_abs_nce_rd` 时亮 NCE 红灯。它是偏倚诊断，不能识别偏倚来源或治疗效应扣减量。
- 年代表给出历史和同期各治疗臂人数、事件、风险，及 `同期治疗/历史对照` 与 `同期治疗/同期对照` 的描述性 RR。任一年代臂的事件、非事件或人数出现 `<5`，或 NCE 暴露边际/2×2 单元格出现 `1–4` 时，跨年代及关联聚合值互补遮蔽，显示「稀疏无结论」。没有同期双臂交叠时停止，不输出可误读的 RR。
- 访视频次以两臂平均 `1/visit_interval_days` 之比表示；同时列出发现延迟均值、真实事件 RD、按访视检出 RD 及其差。访视频次比超过显式协议上限才亮灯。没有红灯时必须写「无告警不等于无偏」。
- 完整聚合收据单独写 `nce_era_guard.json`，进入 Scope A 清单与总报告第 3.6 节；benchmark 报告仅在专用 `nce_era_guard` 键引用它。持久化红灯即使后续 benchmark 请求不再传 NCE 也保留，`consistency_conclusion_allowed=false`；原 `negative_control_full_period` 和 NCO 时间窗均不覆写。

## 纯合成验收

| ID | 预期 |
| --- | --- |
| SYN-NCE-01 | 400 个 SYN 主体：`RD_NCE≈0.347464`，`z≈6.967`，访视频次比 `3.0`，平均延迟 `15.063/50.738` 天，历史/同期 RR `0.50/0.75`；产物与 NCO 正交。二元整数夹具的风险差和检测 RD 按示例数值的 `≈` 精度核验。 |
| SYN-NCE-02 | 访视频次比 `1.0` 且 NCE 未告警时显示「无告警不等于无偏」；稀疏事件、非事件与 NCE 暴露边际/2×2 单元格互补掩码且 RR 不输出。 |
| SYN-NCE-03 | 基线后 NCE、空排除理由、缺阈值、非 SYN/user cohort、无同期重叠、跨源请求拒绝；后续省略 NCE 不撤销既有红灯或 NCO 结果。 |
| SYN-NCE-04 | 回滚开关立即关闭 CLI/REST/MCP 新入口；原路径可独立运行。 |

## 评审保留项

Item 727 的 A/B 首版范围已由所有者在 2027-01-02 19:19 CST 通过 Plannotator msg_01MBB20C83AZH4C76VHM7CCZ2N 正式确认 A。当前实现保留独立模块、结果键和回滚开关；本 PR 仍只供 Draft 评审，不标记 Ready、不合并或部署。
