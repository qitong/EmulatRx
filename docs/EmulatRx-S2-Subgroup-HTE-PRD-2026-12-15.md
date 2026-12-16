# EmulatRx-S2 · 预设亚组效应异质性森林图

一眼摘要：首版仅接受 `synthetic_only` 且全行主体主键为 `SYN-*` 的队列。
一眼摘要：协议最多预声明 3 项亚组，每层独立重拟合重叠加权，单臂 ESS ≥ 30 且层内 max|SMD| < 0.10 才显示效应。
一眼摘要：主尺度为预设时点 `RR_CIF(t*)`；交互检验附 Holm–Bonferroni 校正，结果仅用于探索性假设生成。

## 协议与运行入口

`tte-protocol-v1` 可选 `prespecified_subgroups`，每项须给出 `variable`、`label`、`kind`（`binary`、`categorical` 或 `continuous_cutpoint`）。连续亚组必须给出固定数值 `cutpoint`，或严格递增的 1–3 个固定 `cutpoints`；不提供数据中位数、分位数或遍历全部列的接口。变量必须存在于协议 `covariates`，每个入模协变量必须显式声明整数 `assessed_day_offset <= 0`。亚组变量、列元信息中的正时间偏移，治疗、事件、随访、删失、NCO 与主体标识角色均被拒绝。一个变量最多四个互斥层；四项亚组直接触发 `TOO_MANY_SUBGROUPS`。

CLI：`python -m emulatrx_tte subgroup-hte --protocol protocol.json --cohort synth.csv --out-dir result --seed 42`。该入口先复核整体 OW 诊断门禁；`exit 3` 不发布亚组结果。`run-synthetic` 在协议声明亚组且上游整体门禁通过时自动加入 `subgroup_hte.json`、`subgroup_hte.svg` 和一页式临床总报告。`EMULATRX_ENABLE_SUBGROUP_HTE=0` 独立跳过自动产物，按需 CLI 返回 `SUBGROUP_HTE_DISABLED`（`exit 2`）。

预览服务的合成运行同样仅在整体门禁通过时生成两项工件。MCP `analyze_prespecified_subgroup_hte(run_id, seed=None, bootstrap_iterations=None)` 在同租户共享读锁内读取已完成 `synthetic_tte` 运行的协议与筛选后的 `screen/eligible_cohort.csv`，默认沿用运行的种子和有效 bootstrap 次数，确定性回传聚合结果；所有路径逐段检查符号链接与目录边界。`get_tte_artifact_manifest` 和 `export_tte_artifact` 通过范围 A 白名单返回两项工件的精确字节数与 SHA-256。关闭回滚开关后，MCP 按需调用和工件读取返回 `SUBGROUP_HTE_DISABLED`。

## 估计量与单层熔断

全人群 max|SMD| < 0.10 只能保证边际平衡，亚组内方向相反的混杂可相互抵消。对每个预声明亚组层单独拟合逻辑倾向模型；二元或类别分层变量在层内为常数，连续切点变量则保留层内剩余变异。治疗臂 OW 为 `1-e(X)`，对照臂为 `e(X)`。记录两臂 Kish ESS、全部适用基线协变量的 OW 后最大绝对 SMD 与零方差列。ESS 门限为 `max(30, protocol.min_ess_ratio × 层内原始单臂人数)`，不得降低 30；单臂人数小于 5 时 ESS 也掩码。观测性 landmark 分析只纳入 landmark 后仍未发生事件或删失的风险集，并以 landmark 日为 CIF 起点。

每层还需满足 max|SMD| < 0.10、无倾向评分分离、两臂在 `t*` 内均有主结局风险。`t*` 固定取协议已排序的 `followup.horizon_days` 首项，不按数据搜索时点。风险使用既有加权 Aalen–Johansen 估计器；观察时间先在 `t*` 行政截断，晚发事件记作删失，绝不回填。任何门禁失败后该层 `SUBGROUP_GATE_BLOCKED`、红灯与结构化原因码保留，RR/RD 及置信区间均为 `null`，SVG 不画该行的点和横线。原始分臂人数或 `t*` 内事件数 `<5` 时写作 `"<5"`。

通过层的主估计量为 `CIF_treated(t*) / CIF_control(t*)`，并附风险差。固定种子的个体级 Bootstrap 每次重新拟合该层倾向模型，再估计 CIF，得到 log RR 方差与 95% 区间。至少两层通过时，用逆方差 Cochran Q（两层时与双侧乘积交互 Wald Z 等价）生成 `p_interaction`；不足两层为 `null`。对有效的至多三项 p 值按单调 step-down Holm–Bonferroni 算 `p_interaction_holm`，并标注有效检验数 `M`。

## 隐私、回滚与解释边界

公开 JSON、SVG、HTML 不含逐行数组或 `SYN-*` / `SIM-*` 主体标识。渲染前递归扫描禁用键和标识符；SVG 动态文字 XML 转义，颜色为固定十六进制，零脚本、事件属性和外链，相同输入及种子逐字节一致。整体门禁未通过时不输出效应森林图；NCO 残余混杂红灯时，一页式总报告置灰阳性亚组方向一致性解读。

> 探索性预设亚组效应异质性分析（协议预声明上限 3 项，层内独立重拟合重叠加权 OW，附 Holm-Bonferroni 多重比较校正提示）：亚组森林图与交互检验 p 值仅用于先验假设生成与方向一致性核查，绝不构成确证性亚组临床疗效证据或个体化处方依据。
