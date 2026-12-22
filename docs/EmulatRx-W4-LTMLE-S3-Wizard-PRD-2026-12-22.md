# EmulatRx-W4 · LTMLE 对照与结局错分体检向导 PRD / Feature List

一句话：五步向导第 3–5 步加入 L4 LTMLE 与同协议 g-formula 对照，第 5 步加入内置静态 SYN 聚合样表的 S3 QBA/PBA 体检。仅供完全合成方法学教学。

批准卡：`EmulatRx-1228-W4-LTMLE-S3-WIZARD`；2026-12-22 final approve 回读 `msg_01MAEFZGN7AJPFJX68PSY78G7B`。基线 `origin/main@e531b3e9`，已含 PR #55/#57。此卡不修改 L4/S3 估计公式、不扩大 `user_cohort` 授权、不部署。

## Feature List

| ID | 入口与输入 | 输出 / 失败关闭 | 验收 |
| --- | --- | --- | --- |
| W4-F1 | 五步向导第 3 步选择 L4；第 4 步显式填写动态阈值、自然病程校准阈值和 `positivity_gate.max_cumulative_ipw`；`POST /api/v1/tte/wizard-longitudinal/ltmle/run-synthetic` | 第 5 步 LTMLE 与同协议 g-formula 边际风险曲线、受试者聚类 EIC 95% CI、估计器差异及非唯一归因提示；`exit 3` 仅诊断，隐藏估计与曲线，灰化对标徽章 | SYN-W4-01/02 |
| W4-F2 | 第 5 步 S3 抽屉；`POST /api/v1/tte/wizard-misclassification/run-synthetic`；内置静态 SYN 聚合风险 `0.15/0.10`、ESS 各 `2000`、`t*=365`，或显式绑定已通过的同租户 `synthetic_tte` 运行；研究者显式填写 QBA 四轴网格、PBA 四先验（梯形/Beta）、臂间相关结构、相关参数和兼容率门槛 | 通过态呈现 QBA 热力 SVG、PBA 总误差区间与一页式总报告；绑定上游时复用 S3 原子刷新上游总报告与范围 A SHA-256 清单；比例不足与比例达标但兼容抽样 `<5` 为两类 HTTP 409 / `exit 3`，仅诊断无区间 | SYN-W4-01/02 |
| W4-F3 | Web Basic 或命名空间 Bearer；共享 W3 `synthetic_only` 适配器 | `user_cohort`/外部会话 403、任意层 `raw_records` 422，均零新运行目录；W3、L4、S3 三开关分别独立 503 回滚 | SYN-W4-03 |
| W4-F4 | 六步引导技能第 3、5、6 站与功能/API 概览 MD + 离线 HTML | 同步入口、门禁、估计边界、归档与 ACK 说明；不新增 MCP 工具 | SYN-W4-01..03 |

## 使用边界

- L4 与 S3 面板是两个独立合成教学分析。S3 内置静态聚合样表不使用 L4 纵向输出作为上游；可显式绑定既有纯合成 `synthetic_tte` 静态运行，不能绑定五步 `simulated_cohort` 或把 S3 区间当成 L4 估计的错分校正结果。
- L4 两估计器分歧不能唯一归因于单一模型失配，须核查自然病程、动态正值性和累积权重。EIC 聚类 95% CI 的名义覆盖率依赖合成设定。
- S3 兼容抽样 `>=5` 仅是非退化分位数的最低底线，不证明 2.5%/97.5% 尾部分位数稳定。研究者必须自行预设先验与 `min_compatible_draw_fraction`；不提供默认临床阈值。
- 通过态工件沿用既有 S3/L4 租户锁、软链核验和范围 A 清单。禁用功能开关即时停止新运行与相应工件读取。

## 验收矩阵

- `SYN-W4-01`：内置 `SYN-*` L4 和静态聚合 S3 正例，曲线/EIC CI、QBA SVG/PBA 区间、总报告及 SHA-256 清单一致。
- `SYN-W4-02`：L4 缺权重上限、S3 缺先验或兼容率门槛为 HTTP 422；L4 动态支撑与 S3 两类兼容门禁为 `exit 3`/S3 HTTP 409，红灯和估计抑制。
- `SYN-W4-03`：非合成/逐行拒绝且零落盘；三个独立开关分别回滚。`emulatrx_tte/ltmle.py` 和 `emulatrx_tte/misclassification_qba.py` 零差异。
