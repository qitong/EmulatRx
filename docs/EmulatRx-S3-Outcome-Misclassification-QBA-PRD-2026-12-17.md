# EmulatRx-S3 · 主结局测量错分 QBA/PBA（纯合成首版）

批准范围：Item #439 / #449；仅限主评估时间点 `t_star` 的双臂二分类累计发生事件。理论依据为 Fox, Lash & Greenland, *International Journal of Epidemiology* 2005;34:1370–1379, DOI `10.1093/ije/dyi184`，以及 Lash、Fox 与 Fink 的定量偏倚分析框架。本模块不分析治疗暴露错分，不接触真实或脱敏患者行数据，不生成临床疗效或因果确证结论。

## 输入契约

`schemas/tte-misclassification-v1.schema.json` 和 `examples/tte_misclassification_v1.json` 给出严格协议。`data_mode` 必须为 `synthetic_only`；`t_star > 0`；`observed_risks.treated/control` 均在 `(0,1)`；`effective_sample_sizes.treated/control` 均为正。输入只能是聚合风险与有效样本量。所有对象禁止未声明属性；递归公开扫描拒绝行级字段和所有 `SYN-*/SIM-*` 个体令牌。

`qba_grid` 必须显式列出四个 Se/Sp 轴，不提供任何默认临床范围。任一双臂组合含 `Se+Sp<=1` 即在协议层拒绝。每轴最多 20 点、总格点不超过 50,000。`pba_priors` 必须分别为四个参数给出梯形 `{family,min,mode_low,mode_high,max}` 或 Beta `{family,alpha,beta}`。梯形端点满足 `0<=min<=mode_low<=mode_high<=max<=1` 且 `max>min`；Beta 两形状参数有限且正。各臂先验支撑上界与解析均值之和均须 `>1`。梯形解析均值按批准规格的精确公式计算，Beta 均值为 `alpha/(alpha+beta)`。

`arm_correlation_mode` 必选：`non_differential` 要求两臂先验相同且每次抽样值完全相同；`correlated_differential` 必填 `rho_se` 和 `rho_sp`，取值 `[0,1)`，以二元高斯 Copula 和精确边缘逆 CDF 抽样；`independent_differential` 显式表示两相关系数为零，不允许携带 `rho_*` 键。`min_compatible_draw_fraction` 必填 `(0,1]`，无默认值。`seed` 必填 `0..4294967295`，`mc_iterations` 可省略，预设为 10,000，合法范围 1,000–50,000。

若提供同租户 `upstream_run_id`，仅接受已通过门禁的纯合成 `synthetic_tte` 运行；从该运行预指定 `t_star` 的 `arm_cif_summaries` 读取双臂 `cif_primary`，从 `ess_diagnostics.by_arm` 读取有效样本量。协议可省略这两个聚合字段；若显式提供，必须与上游逐值一致。上游阻断立即报 `UPSTREAM_GATE_BLOCKED`，不创建 S3 运行或校正效应。所有上游文件读取持有租户锁并逐段拒绝软链。

## 数学输出和门禁

QBA 每格计算 `p_corr=(p_obs-(1-Sp))/(Se+Sp-1)`，输出双臂风险、RR、RD 和相对观测效应跨越 `RR=1` / `RD=0` 的翻转状态。若 `1-Sp>p_obs`、`p_obs>Se`、校正风险越界或对照校正风险为零，则整格标 `INCOMPATIBLE_WITH_OBSERVED_RISK`，效应字段为 `null`，绝不截断风险伪造结果。SVG 的二维布局为列 `(Se_treated,Se_control)`、行 `(Sp_treated,Sp_control)`，仅使用十六进制颜色：绿为同向，红为翻转，灰为不兼容。

PBA 先按批准先验和臂间相关模式抽样；每次若任一臂 `Se+Sp<=1`，记 `discarded_noninformative_draws`；若反解风险不在 `(0,1)`，记 `discarded_risk_incompatible_draws`。这是运行期单次抽样拒绝，不改变协议合法性。计算 `compatible_draw_fraction=n_compatible/M`；低于显式下限时以 `INSUFFICIENT_COMPATIBLE_PBA_DRAWS` 阻断，只发布兼容率、剔除诊断和红灯报告，零 QBA/PBA 校正效应产物。公开计数 `<5` 遮蔽。

通过后分别发布 `systematic_bias_interval_95` 和 `total_error_simulation_interval_95`，后者对每次兼容抽样在校正 logit 尺度叠加由观测二项风险和双臂有效样本量推导的随机误差，因此在 Se/Sp 趋于 1 的窄先验极限衔接原始 logit-Wald 抽样区间。另给 `RR_total_95_si`、`RD_total_95_si` 和保持观测方向比例。先验及相关结构是研究者预指定的假设，不可用模拟区间宣称错分已被证实消除。

## 多端入口与运行包

| 表面 | 入口 | 行为 |
| --- | --- | --- |
| CLI | `validate-misclassification-protocol --protocol <json>`；`run-misclassification-qba --protocol <json> --out <new-dir> [--upstream-run-dir <dir> | --upstream-estimates-json <json> --upstream-diagnostics-json <json>]` | 静态非法退出 2 且零输出目录；运行期门禁退出 3，保留聚合诊断。 |
| REST/Web | `POST /api/v1/tte/misclassification-qba`，JSON `{protocol, upstream_run_id?}`；`GET /runs/{run_id}/report`、`/executive-dossier`、`/artifacts/{name}`；范围 A 清单与 ACK | 绑定租户的 Bearer 或受限 Basic；上游同租户检查与 `_tenant_lock`、`_assert_run_artifact_contained` 软链防御。 |
| MCP | `run_outcome_misclassification_qba`；只读 `emulatrx://schemas/tte-misclassification-v1`；通用运行状态、摘要、清单、导出与 ACK | HTTP Bearer 和本地 stdio 共用注册；23 个规范工具、6 个兼容别名、10 项只读资源。 |

S3 自身运行包包含 `misclassification_qba.json`、`misclassification_qba.svg`、`clinician_executive_dossier.html`、`run_manifest.json` 与状态；阻断包仅含聚合诊断、红灯总报告与清单。绑定上游且通过时，还在上游纯合成运行包内登记 QBA JSON/SVG，原子刷新一页式总报告第二章敏感性节及 `preview_manifest.json`/`run_manifest.json` SHA-256 映射；范围 A 清单随之更新。`EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA=0` 关闭新运行及 S3 产物读取，CLI 退出 2，REST 503，MCP 返回 `OUTCOME_MISCLASSIFICATION_QBA_DISABLED`。

## SYN-S3 验收

- `SYN-S3-01`：20 万例每臂合成错分观测风险在真实参数格点反解潜藏风险，绝对差不超过 `0.015`；合法宽 Beta 尾部非信息性抽样仅运行期剔除；`non_differential` 和 `rho=0.80 correlated_differential` 各 200 次先验预测重复模拟，真实 `log(RR)` 与 `RD` 的总误差 95% 区间经验覆盖率均在 `[0.900,0.990]`；误设独立相关导致 RD 区间平均宽度至少增加 5%。
- `SYN-S3-02`：缺失先验、相关系数或兼容率下限，以及静态非信息性网格/先验均以 2/422 零写盘；局部不可能风险格点为 `null`；运行期兼容率不足或上游门禁阻断以 3/blocked 失败关闭，零模拟区间。
- `SYN-S3-03`：同种子 JSON/SVG 字节级 SHA-256 一致；所有公开产物无主体令牌，SVG 用纯十六进制色；软链替换 403；开关关闭 503/退出 2；独立和上游联动运行均通过合成卷核验与范围 A 摘要检查。

回归命令：`OPENBLAS_NUM_THREADS=1 /tmp/emulatrx-pr49-r2-venv/bin/python -m unittest tests.test_outcome_misclassification_qba -v`。本分支仅交付待审 Draft PR；不合并、不部署，不触碰旧 `8602` 或共享主机。
