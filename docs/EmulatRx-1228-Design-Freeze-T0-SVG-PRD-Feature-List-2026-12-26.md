# EmulatRx-1228-DESIGN-FREEZE-T0-SVG · PRD / Feature List

## 批准范围

依据 2026-12-22 方法选择（方案冻结点 A；目标试验理据与目标／模拟 ITT、PP 首版必填 A）和 Item 517 的 SYN-DESIGN-01..03 只读验收。本功能限内置 `SYN-*` 纯合成静态 TTE 与双侧 CCW；不处理自有或脱敏患者队列，不替研究者编写临床选择理由，不进行外部方案注册。

## 用户流程与服务契约

1. `POST /api/v1/tte/designs/preflight` 输入稳定 `design_id`、已定义的 `tte-protocol-v1` 或 `tte-ccw-v1` 合成方案、`design_declarations`、种子和样本量。声明必须逐项包含 `target_trial_selection_rationale`、`target_trial_itt`、`target_trial_pp`、`emulated_trial_itt`、`emulated_trial_pp`；可显式附 `lookback_window_days`、`washout_window_days`、`eligibility_window_days`，均为 `start <= end <= 0`。服务只生成纳排、加权、ESS 和均衡预检摘要与 `preflight_id`，不发布结局对比或效应工件。缺项返回 `MISSING_DESIGN_DECLARATION`，`fields` 定位具体字段；基线后资格继续沿现有 `POST_TIME_ZERO_ELIGIBILITY` 拒绝，REST 为 HTTP 422。CCW 的预检只拟合诊断所需权重，不计算 AJ 曲线、组间效应、置信区间或 Bootstrap 工件；实现位于 `ccw_preflight.py`，既有 `ccw.py` 字节冻结哈希保持不变。
2. 研究者审阅预检后，以 `POST /api/v1/tte/designs/freeze` 提交 `preflight_id` 和显式 `human_confirmed: true`。门禁未通过或未确认均不生成冻结版本。服务在租户双锁内以规范化方案和声明计算 `frozen_protocol_sha256`，只新建私有不可变 JSON 版本；同摘要、同预检重试幂等。
3. `POST /api/v1/tte/designs/run` 仅接受 `design_id`、`frozen_protocol_sha256` 和可选 Bootstrap 次数。服务读取自己的冻结版本及预检参数，不使用请求正文里的方案替换。每次运行在状态、`frozen_design.json`、根级 `normalized_protocol.json`、方案书、临床总报告、范围 A 工件清单及 `run_manifest.json` 中复用同一冻结摘要。首次请求与并发请求均指向相同版本；运行标记只追加。
4. 修改方案或声明须重新预检、人工确认，服务追加版本、父摘要及结构化 `field_diff`。已请求过效应后新增版本标 `post_hoc_amendment: true`，方案书和临床总报告显式显示差异；原运行工件与原冻结摘要不覆盖。NCO 原子刷新临床总报告时从该运行的 `frozen_design.json` 重新渲染，保持当次引用。

## 时间零点图

`time_zero.svg` 是无时钟、无随机数、无外链、仅十六进制颜色的确定性 SVG。它显示回看／洗脱／资格窗（未提供则如实写“未声明”）、`t0 = 0`、地标或宽限期、治疗分配、入组标准、随访起点与终点，以及研究者五项声明。无宽限期不画宽限条；无既有 NCT 号明确标“假想目标试验（未对标既有注册 RCT）”。字段真实测量时刻未知时写“研究者声明（未核原始测量时间戳）”，不声称识别隐藏的时间穿越。

## SYN 验收与边界

| 验收 | 合成输入与检查 |
| --- | --- |
| SYN-DESIGN-01 | `[-30,0]` 回看、14 日宽限、180 日终点；先预检、人工确认，核同一摘要跨方案书、报告和清单；两次并发首跑都引用同版本。 |
| SYN-DESIGN-02 | 基线 `t0=0` 且无宽限、无 NCT 的假想目标试验；重复与跨时区渲染 SVG 字节 SHA-256 相同，且不代填研究理由。 |
| SYN-DESIGN-03 | 五项声明逐项缺失、`+30` 日资格、未人工确认均无冻结与效应；首跑后改变纳排字段，只追加带字段 diff 的修订，原运行继续指向旧版。 |

既有旧运行接口保持其既有契约；新锁版保证适用于以上 `/designs/*` 工作流。服务需由调用方使用该工作流才能获得预检、确认与不可变版本链收据。该范围不更改真实／脱敏队列入口、旧 8602 实例、生产权限或部署。纯合成门禁仍可能阻断效应；不能将演示诊断当成临床有效性证据。
