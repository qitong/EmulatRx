# EmulatRx-S1 Slice 1：未测混杂纯解析 Ding & VanderWeele 二维临界翻转等高线矩阵 PRD & Feature List

- **日期**：2026-12-14
- **关联议题**：`Refs #32`（`EmulatRx-S1` 拆分子范围 `S1-Slice 1`；保留 `Issue #32` 承载待方法学口径拍板的 `S1-Slice 2`）
- **交付产物**：纯解析敏感性引擎 `emulatrx_tte/tipping_point.py`、运行工件 `tipping_point_contour.json` 与 `tipping_point_contour.svg`、CLI 子命令 `tipping-contour`、紧凑摘要字段 `tipping_point_sensitivity`、离线 HTML 报告（`report.html` / `dualmode_report.html` / `ccw_preview_report.html` / `clinician_executive_dossier.html`）内联二维等高线卡片
- **冻结与防冲突红线**：`v1-codebase.ipynb`、`environment.yml`、`emulatrx_tte/{evalue,ccw,competing_risks,weighting}.py` 保持 **0 字节改动**（只读复用 `emulatrx_tte/evalue.py` 交叉核验对角线标量解）；`emulatrx_preview/tte_runner.py` 留存时长常量（`86400/100/60`）与 `cleanup()` 保持 **0 改动**；严禁接触真实患者数据与任何远端共享主机。

---

## 一、临床痛点与 `S1-Slice 1 / Slice 2` 范围切分

在既有目标试验模拟（TTE）结果中，未测混杂敏感性分析仅输出单一对角线标量 **E-value**（默认假定未测混杂因素 $U$ 与治疗分配的关联强度 $RR_{UD}$ 恰好等于其与结局发生的关联强度 $RR_{UY}$）。然而真实临床场景中的残余混杂往往呈现高度不对称结构（例如：适应证混杂特征强决定医生处方选择 $RR_{UD} \gg RR_{UY}$，或脆弱/基因预后因子强决定结局风险 $RR_{UY} \gg RR_{UD}$）。单一标量容易被临床读者误读为「只要单一维度关联低于 E-value 即安全」或被误作「无未测混杂证明」。

按照最小正交切片治理原则，将 `Issue #32` 拆分为两个严格边界隔离的子范围：

1. **本次唯一交付范围：`S1-Slice 1`（无模型假设纯解析二维临界翻转等高线矩阵）**
   - 仅依赖 Ding & VanderWeele (*Epidemiology* 2016; *Ann Intern Med* 2017) 无模型假设二维偏倚因子（Bounding Factor）精确闭式解，绘制将观测比率点估计与 95% 置信区间近零界推向无效线（$RR = 1.0$）所需的 $(RR_{UD}, RR_{UY})$ 双曲线边界、渐近线、对称对角线锚点及可推翻阴影区；
   - 显式处理 95% CI 跨越 `1.0` 与点估计位于 `1.0` 的退化情形，严禁绘制误导性双曲线；
   - 显式声明 `measured_covariate_benchmarks_included = False`，不引入任何回归/倾向模型重拟合假设。
2. **明确剥离并挂起待审范围：`S1-Slice 2`（已测协变量经验标尺卡 / Leave-One-Out 参考坐标）**
   - **本次绝对禁止实现或预埋**：留一法（Leave-One-Out）已测协变量坐标投射、连续协变量 IQR / SD 分位折算尺度、多分类独热合并折算口径、含竞争风险/时变 IPCW 下的协变量偏关联映射函数或任何隐藏开关；
   - 上述经验标尺对连续变量尺度化与模型设定高度敏感，须待后续专项方法学口径拍板后另行立项审阅。

---

## 二、Feature List 与核心数学/安全契约

### F1. 纯解析 Ding & VanderWeele 二维偏倚因子闭式解与对角线精确等价（`emulatrx_tte/tipping_point.py`）
1. **对称风险比尺度折算**：
   - 输入正比率估计 $RR_{\text{obs}} > 0$（如指定随访时点累计发生率比 `RR_CIF` 或 `RR`）：若 $RR_{\text{obs}} \ge 1$，取 $RR^* = RR_{\text{obs}}$；若 $0 < RR_{\text{obs}} < 1$，取 $RR^* = 1 / RR_{\text{obs}}$。
2. **二维偏倚因子与临界翻转双曲线**：
   - 偏倚因子恒等式：$BF(RR_{UD}, RR_{UY}) = \dfrac{RR_{UD} \cdot RR_{UY}}{RR_{UD} + RR_{UY} - 1}$（$RR_{UD} \ge 1, RR_{UY} \ge 1$）；
   - 当 $RR^* > 1$ 时，临界翻转双曲线闭式解为：
     $$RR_{UY}(RR_{UD}; RR^*) = \frac{RR^* \cdot (RR_{UD} - 1)}{RR_{UD} - RR^*}, \quad RR_{UD} > RR^*$$
     全部采样点强制校验 $|BF(RR_{UD}, RR_{UY}) - RR^*| < 10^{-9}$；
   - 对称对角线 $RR_{UD} = RR_{UY} = E = RR^* + \sqrt{RR^*(RR^* - 1)}$ 只读调用 `emulatrx_tte.evalue.compute_evalue` 交叉核验，强制相对误差 `< 1e-6`（IEEE-754 双精度实测 `< 1e-12`）。
3. **95% CI 翻转线与跨 `1.0` 退化标注**：
   - 当 `ci_low <= 1.0 <= ci_high` 时：标记 `ci_crosses_null = True`、`evalue_ci_limit = 1.0`、`rr_star_ci = 1.0`、`ci_curve_points = []`，**严禁在 SVG 中绘制 CI 翻转双曲线**，并在 JSON 与 SVG/HTML 醒目提示：「当前 95% 置信区间已包含无效值 1.0（统计上未排除空效应），无需额外未测混杂即可跨越无效线（CI E-value = 1.0）。」
   - 当 `ci_high < 1.0`（$RR^*_{\text{ci}} = 1 / \text{ci\_high}$）或 `ci_low > 1.0`（$RR^*_{\text{ci}} = \text{ci\_low}$）时：同时绘制点估计实线双曲线与 95% CI 虚线双曲线及两枚对角线 E-value 锚点；
   - 当 `rr == 1.0` 时：标记 `point_at_null = True`、`point_curve_points = []`，不绘制点估计双曲线并显式提示点估计已位于无效线。

### F2. 失败关闭（Fail-Closed）、隐私防泄漏与防 XSS 内联 SVG
1. **输入契约失败关闭（`ContractError` / CLI `exit 2` / `HTTP 422`）**：
   - 拒绝布尔值、非数值、`NaN`/`Inf`、`rr <= 0`、`ci_low <= 0`、`ci_high <= 0`、`ci_low > ci_high`、单侧残缺 CI 或 `rr` 越出 `[ci_low, ci_high]`；
   - 拒绝风险差 `RD` 等非比率尺度或缺失比率估计（`UNSUPPORTED_TIPPING_MEASURE` / `MISSING_RATIO_ESTIMATE`）；
   - 全量有界迭代扫描所有嵌套输入，遇到 `rows`、`records`、`patients`、`ipd`、`subject_id`、`synthetic_case_id` 等逐行/主体键立即抛 `ContractError("ROW_LEVEL_DATA_PROHIBITED", ...)`。
2. **上游诊断门禁失败关闭（`exit 3` 零渲染）**：
   - 当上游倾向重叠、有效样本量或协变量均衡门禁未通过（`exit_code == 3` / `gate_status == "blocked"` / `state == "blocked"`）时：**100% 失败关闭，生成的二维翻转等高线 SVG 文件与内联 `<svg>` 数量严格为 `0`**；CLI `tipping-contour --run-dir <blocked_dir>` 以退出码 `3` 终止且零文件写出。
3. **零外链防 XSS 确定性 `<svg>` 与强制反误读声明**：
   - 纯 Python 标准库确定性拼装（零时间戳/随机数、零外部 CDN/字体/脚本/图片、颜色经严格 `#RGB`/`#RRGGBB` 十六进制白名单过滤杜绝 `url(...)` 注入，全部动态文本经 `html.escape(..., quote=True)` 转义）；
   - 全链路（JSON、CLI、MCP `get_tte_result_summary`、SVG 图注、离线 HTML 报告）统一携带强制反误读声明：「高 E-value 绝不证明不存在未测混杂，仅表示将当前观测比率关联推向无效线（RR = 1.0）所需的最小未测混杂关联强度数学下界，不构成真实临床因果疗效证据；当前仅输出无模型假设的纯解析 Ding & VanderWeele 二维临界翻转等高线（S1-Slice 1），不含已测协变量经验标尺。」

### F3. 多入口衔接、范围 A 清单兼容与独立回滚开关
1. **CLI 子命令 `python -m emulatrx_tte tipping-contour`**：
   - 支持直接标量模式（`--rr <float> [--ci-low <float> --ci-high <float>] [--measure-type RR_CIF|RR] [--measure-label <str>] [--horizon-days <float>]`）与运行目录只读提取模式（`--run-dir <path>`）；
   - 支持 `--out-json <path>` 与 `--out-svg <path>` 非覆盖原子写出（已存在则报 `OUTPUT_EXISTS` 并 `exit 2`；省略 `--out-json` 时向 `stdout` 输出结构化 JSON）。
2. **运行产物包、离线 HTML 报告、MCP 范围 A 与 `:8614` 纯合成硬锁联动**：
   - 门禁通过且含有效正比率估计的运行自动产出 `tipping_point_contour.json` 与 `tipping_point_contour.svg`，登记进 `run_manifest.json`、`preview_manifest.json`、MCP 范围 A `get_tte_artifact_manifest` / `export_tte_artifact` / `acknowledge_tte_handback` 白名单、Web 产物只读下载白名单与 `isolation_guard.py` 纯合成卷核验；
   - `estimates.json` / `ccw_estimates.json` 与 MCP `get_tte_result_summary` 新增紧凑字段 `tipping_point_sensitivity`（仅含标量解析指标、反误读声明与工件文件名引用，不塞入大段 SVG 字符串）；
   - `report.html`、`dualmode_report.html`、`ccw_preview_report.html` 与 `clinician_executive_dossier.html` 第二章 `2.4` 节内联嵌入 A4 打印友好的二维翻转等高线卡片（后续执行 `benchmark_rct_and_negative_control` 原子刷新总报告时完整保留该卡片且边车与清单 SHA-256 自洽）。
3. **独立回滚开关 `EMULATRX_ENABLE_TIPPING_CONTOUR`（默认 `"1"`）**：
   - 采用仓库统一严格布尔解析；设为 `"0"` / `"false"` / `"no"` / `"off"` 时，CLI `tipping-contour` 与按需工件读取显式报 `TIPPING_CONTOUR_FEATURE_DISABLED`（CLI `exit 2` / `HTTP 503`），运行管道、HTML 报告、一页式总报告与 MCP 结果摘要自动跳过二维翻转等高线生成，实现一键零风险回退。
