# EmulatRx-LIT-20261221-NCO-TIME-01 · NCO 预设风险时间窗 PRD / Feature List

基线：`main@158fb0e8`（含 #58/#59）。范围：五步向导第 5 步的静态/地标 `run_id` 对标与一页式离线临床总报告；仅使用内置固定种子 SYN 样表验收。方法选择：2026-12-22 回复 `msg_01MAEJXVES69JDPD01XNEWCHBF` 选 **B**，窗口不可比时抑制正向徽章并说明原因。

## 功能与 API

| 编号 | 输入 / 输出 | 验收与边界 |
| --- | --- | --- |
| NCO-TIME-F1 | `POST /api/v1/tte/benchmark` 或 MCP `benchmark_rct_and_negative_control` 携带已锁定 `run_id`、`negative_control_outcome_col`、`negative_control_time_col`、`negative_control_t0_day: 0` 与 1–4 个显式 `negative_control_risk_windows: [{label,start_day,end_day}]`。日界闭区间，不提供默认窗口。 | 未预设窗口/时间列、非正或非有限时间、非整数边界、重叠窗口、越出锁定主结局随访或 t0 冲突：REST HTTP 400 / MCP 工具错误包含错误码；失败请求不写对标侧车或总报告。两入口共用锁定角色、收据与红灯门禁。 |
| NCO-TIME-F2 | `negative_control_time_receipt` 记治疗/NCO/时间角色、t0、主结局窗口、逐窗边界、稳定运行 SHA-256、`ipd_used=false`；`negative_control_windows` 保留各窗聚合诊断。 | `[1,14]` 与 `[15,90]` 分别计算；14 日只属短窗、15 日只属长窗。每个窗口调用原有加权风险差/风险比探针与每臂 `<5` 稀疏门禁；不改统计公式，不把两个窗口折成单一“无偏”结论。 |
| NCO-TIME-F3 | 第 5 步卡片 C 与 `clinician_executive_dossier.html` 第三章同步显示收据和逐窗事件数、估计、区间、状态。 | 仅单窗与主结局 `[地标+1, 最长随访终点]` 完全相同标 `comparable`；其余 `incomparable`，明确“时间窗不可比，不宜直接外推至主结局全随访期”，抑制卡片 B 正向徽章。匹配且未告警时仍写“阴性对照未告警不证明无未测残余偏倚”。 |
| NCO-TIME-F4 | 原全随访 NCO 探针与逐窗探针并行，任一红灯触发 `NEGATIVE_CONTROL_BIAS_DETECTED`；同一锁定运行的既往红灯持续保留。 | 新时间窗不能掩盖已有红灯。服务端角色由持久化运行/权重锁定，`treatment_col` 等覆盖维持 `RUN_ROLE_OVERRIDE_PROHIBITED`；IPD、租户隔离、上游门禁、取消/发布超时契约维持。 |

窗口事件是原基线加权队列中「首次 NCO 事件发生于该闭区间」的二元指示，非事件及区间外事件在该窗口为 0；逐窗不声称延迟入组 Cox 风险比。全随访旧探针仍执行原统计公式。`run_sha256` 绑定运行 ID、原输入 SHA-256、标准化方案及门禁状态，避开会随对标刷新改变的回传清单 SHA。

本卡仅记录研究者在本次对标中显式声明的窗口，不构成结果前独立冻结证明；方案冻结属于后续独立卡。

## SYN 验收

- `SYN-NCO-TIME-01`：固定 SYN 队列结构性 NCO 零直接治疗效应；短窗和长窗偏倚观察不同。页面与报告独立呈现两窗、t0、角色及运行 SHA，无正向误读徽章。
- `SYN-NCO-TIME-02`：闭区间边界 14/15 日精确归属；窗口零事件或任一臂 `<5` 沿用无结论，重复请求 JSON 一致；匹配主窗口仍显示未告警不证明无偏倚。
- `SYN-NCO-TIME-03`：缺窗、时间列缺失/非正、越期、t0 冲突、运行角色覆盖均失败关闭，失败请求零新产物；既有红灯不随窗口切换消失。

回归：`tests/test_nco_time_windows.py`、`tests/test_wizard_benchmark_drawer.py`，以及现有 NCO、总报告、纯合成硬锁、CI 分片、取消与发布超时测试。
