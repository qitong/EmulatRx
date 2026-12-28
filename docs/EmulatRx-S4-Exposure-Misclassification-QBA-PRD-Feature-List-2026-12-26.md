# EmulatRx-S4 · 时间零点治疗暴露错分 QBA/PBA（Item 518）

批准卡：`EmulatRx-0104-S4-EXPOSURE-MISCLASS-QBA`；基线 `origin/main@af61ab93`，包含 PR 61。启曈于 12 月 22 日选择 A，并于 12 月 26 日补定总误差规则。本卡只适用完全合成的时间零点二分类治疗暴露与预指定 `t_star` 二分类结局；输出是方法学敏感性实验，不是患者证据、临床效果或因果确认。

## 研究量与输入

目标量为 `t_star` 时未加权边际粗风险比。输入 `observed_counts` 是观测暴露 `E*` 与结局 `Y` 的四个原始整数频数 `y1_e1/y1_e0/y0_e1/y0_e0`，`N` 就是四格之和；不另填样本量或 ESS，不接受加权表、患者行或脱敏患者数据。`schemas/tte-exposure-misclassification-v1.schema.json` 禁止未声明键，每格必须为正整数。`data_mode=synthetic_only`、`t_star>0`、`seed`、`mc_iterations`、兼容比例阈值、四轴 QBA 网格、四个 Se/Sp 先验和相关结构均必须显式填写，无默认先验或门槛。

每个结局层分别使用矩阵 `[[Se_y, 1-Sp_y], [1-Se_y, Sp_y]]` 反解真实暴露频数。任一网格层 `Se+Sp<=1` 在静态验证拒绝；反解负频数或无定义风险的格点标 `INCOMPATIBLE_WITH_OBSERVED_TABLE`，效应字段为 `null`，不截断频数。兼容格点输出校正四格、暴露组风险、边际粗 RR/RD，以及相对观测方向的翻转。SVG 以 Se 双元组为列、Sp 双元组为行，绿/红/灰分别为方向保持/翻转/不兼容。

PBA 的四个边缘先验分别为梯形或 Beta；结局层间关系须指定 `non_differential`、`correlated_differential`（显式 `rho_se/rho_sp`，高斯 Copula）或 `independent_differential`。每层先验解析均值及支持上界的 Se+Sp 必须大于 1。按显式先验生成 `M=mc_iterations` 组参数，固定观测四格反解并拒绝不兼容参数；对每个兼容参数，再从观测四格概率 `n/N` 抽取一个 `Multinomial(N,n/N)` 四格并重新反解，以传播观测联合频数的抽样误差。分别发布系统偏倚区间及 RR/RD 总误差 95% 模拟区间，保留 `RR_total_95_si` 和 `RD_total_95_si` 别名。模拟区间依赖预指定先验和抽样模型，不宣称名义临床置信覆盖。

## 门禁、冻结引用与回滚

缺先验、相关参数、兼容比例下限、静态非信息性网格或先验，以及额外 ESS/加权表，均在生成运行目录前以 CLI 2 / REST 422 拒绝；非合成来源为 REST 403。PBA 先对固定表，再对多项抽样后的有效反解独立核对 `compatible_draw_fraction >= min_compatible_draw_fraction` 与 `compatible_draws >= 5`。比例不足报 `INSUFFICIENT_COMPATIBLE_PBA_DRAWS`，比例达标而有效数不足五报 `INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT`；门禁失败只保留聚合诊断及红灯报告，不发布区间 JSON/SVG。公开剔除计数 `<5` 遮蔽，五次仅是分位数非退化底线，不能证明尾部分位数稳定。

可选 `upstream_run_id` 仅引用同租户、已通过的纯合成静态 TTE/CCW；若有 `frozen_design.json`，校验冻结摘要并在 S4 状态、清单、总报告保留 `frozen_protocol_sha256` 和版本。S4 的四格仍由本协议显式提供，不与上游自动核对；上游历史工件始终只读，失败时零修改。`EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA=0` 独立关闭 S4 运行及现有 S4 读取：CLI 2、REST 503、MCP 工具错误，不影响 S3 开关。

## 原子 Feature List

| ID | 实现 | 可审验结果 |
| --- | --- | --- |
| S4-01 | 严格 Schema 与合成边界 | 四格原始整数、N 推导、缺项和额外权重/ESS 拒绝，零目录。 |
| S4-02 | 分层矩阵反解与 QBA SVG | 兼容格点 RR/RD/方向翻转，不兼容格点 null、颜色确定。 |
| S4-03 | 显式先验与多项 PBA | 三种相关结构、固定表与总误差区间、两个独立兼容门禁。 |
| S4-04 | CLI、REST、MCP | `validate-exposure-misclassification-protocol`、`run-exposure-misclassification-qba`、`POST /api/v1/tte/exposure-misclassification-qba`、`run_exposure_misclassification_qba` 和只读 Schema 资源。 |
| S4-05 | 报告、冻结与隔离 | 总报告引用冻结摘要；范围 A SHA-256 清单；阻断只留诊断；硬锁与软链核验。 |
| S4-06 | 独立回滚与验收 | `SYN-EXP-QBA-01..03`、四项 CI、Docker ARM64 CLI/MCP 冒烟。 |

## SYN-EXP-QBA-01..03

- `01`：固定真值正反解 RR 误差不超过 `0.015`；非差异与相关差异各 `R=200` 纯合成重复，RR/RD 总误差区间经验覆盖率均在 `[0.900,0.990]`。
- `02`：静态缺项、非信息性网格/先验、非合成与加权输入失败关闭；负频数格点 null；运行时比例门禁和有效数 0/4/5 边界分开诊断，阻断零效应区间。
- `03`：固定种子及对象键乱序 JSON/SVG SHA-256 一致；CLI/REST/MCP 同构；独立开关回滚；上游冻结摘要保留且历史工件不改。

CI 使用 `validate`、`tte-foundation`、`arm64-image`、`service` 同一 HEAD；只交付待审 Draft PR，不合并或部署。异构终审由协调者安排。
