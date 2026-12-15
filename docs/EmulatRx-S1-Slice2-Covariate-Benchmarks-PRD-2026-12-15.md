# EmulatRx-S1 Slice 2：未测混杂二维临界翻转等高线叠加已测基线协变量条件偏关联标尺卡 PRD & Feature List

### 一眼摘要
- **一句话**：在 `PR #45`（`S1-Slice 1`）无模型假设纯解析 Ding & VanderWeele (2016) 二维临界翻转等高线矩阵之上，按 2026-12-15 拍板方法学口径（`Item #368` / `e4274`）完整交付 **已测基线协变量条件偏关联经验标尺卡（`EmulatRx-S1 Slice 2`，闭环 `qitong/EmulatRx#32`）**，统一连续协变量为观测四分位距 `IQR`（`P75 vs P25`）、二元协变量为 `1 vs 0`，并全链路嵌入 Cinelli & Hazlett 共线性防误读警示。
- **输入 → 输出**：门禁已通过（`gate_passed == True`）的静态/地标 TTE 或双侧宽限期 CCW 运行目录，或 CLI 标量/协变量汇总 JSON/合成队列协议输入 → 纯解析双曲线 **逐点零漂移（`< 1e-12`）** 的 `tipping_point_contour.json` 与 `tipping_point_contour.svg`（含 `measured_covariate_benchmarks_included`、`benchmark_method="conditional_partial_association_iqr"`、`measured_covariate_benchmarks`、`skipped_covariates`、`collinearity_warning`）、`run_manifest.json` 范围 A SHA-256 及 `clinician_executive_dossier.html` 第 `2.4` 节协变量标尺对照表（上游 `exit 3` 门禁阻断时 100% 零渲染、零标尺）。
- **验收与边界**：全仓离线回归与 `scripts/test_no_secrets.py` 全部通过（含 `SYN-*` 纯解析零漂移、二元+连续 IQR 强混杂正例、95% CI 跨 `1.0` 边界例、零方差/零 IQR/共线重复/完全分离反例、`exit 3` 阻断与 `EMULATRX_ENABLE_TIPPING_CONTOUR=0` 反例、防逐行/防 `SYN-*` 主体 ID 泄露与纯十六进制防 XSS SVG 安全反例）；`emulatrx_preview/{tte_runner,retention_dryrun,app,isolation_guard}.py`、`v1-codebase.ipynb`、`environment.yml`、`emulatrx_tte/{evalue,ccw}.py` **0 字节改动**。

- **日期**：2026-12-15
- **关联议题**：`Closes #32`（`PR #45` `S1-Slice 1` + 本次 `S1-Slice 2` 完整交付 `qitong/EmulatRx#32`）
- **方法学拍板依据**：`Item #368`（`e4274`）——「条件偏关联标尺 + 连续变量统一 IQR 跨度」
- **交付产物**：`emulatrx_tte/tipping_point.py` 条件偏关联标尺引擎与 SVG/HTML 叠加卡、CLI `tipping-contour` 扩展（`emulatrx_tte/__main__.py` / `emulatrx_tte/cli.py`）、一页式临床总报告 `2.4` 节集成（`emulatrx_tte/executive_dossier.py`）、`SYN-*` 正反验收测试套件（`tests/test_tipping_point_contour.py` / `tests/test_tipping_point_benchmarks.py`）

---

## 一、临床背景与方法学口径（为什么采用条件偏关联 + 连续变量统一 IQR）

在 `S1-Slice 1` 交付纯解析 $(RR_{UD}, RR_{UY})$ 双曲线边界后，临床审阅者面对“需要 $RR_{UD} \ge 2.3$ 且 $RR_{UY} \ge 2.3$ 的未测混杂才能推翻结论”时，最核心的临床直觉追问是：**“在本研究队列中，$2.3$ 倍的混杂强度究竟有多大？相当于年龄、合并症或基线器官功能标志物的几倍关联强度？”**

为严防传统裸单变量留一法或异质标准差尺度带来的统计误导，本切片严格锁定以下四项统计硬规格：

1. **纯解析曲线 100% 零退化铁律**：
   - 底层 Ding & VanderWeele (2016) 点估计双曲线、95% CI 近零界双曲线、渐近线、绘轴域 `axis_domain` 及对称对角线 E-value 锚点（相对 `emulatrx_tte/evalue.py` 误差 `< 1e-12`）**完全独立于协变量标尺计算**；无论是否传入协变量标尺或协变量是否超量程（超量程点自动标记 `clipped_to_axis_domain = true` 并贴边标注精确值），纯解析曲线坐标逐点恒等。
2. **仅限 `time_zero` / `landmark_day` 及之前的基线已入模协变量**：
   - 标尺只接受协议中显式列出的已入模基线协变量，且每项基线协变量必须显式携带非布尔整数 `assessed_day_offset <= 0` 的测定时间元数据（缺少 `assessed_day_offset`、非整数或 `> 0` 一律失败关闭）。协议省略 `covariates` 或给出空列表时失败关闭（`measured_covariate_benchmarks_included=false`，`benchmark_unavailable_reason=NO_EXPLICIT_MODELED_BASELINE_COVARIATES`），绝不从 CSV 任意数值列自动推断。
   - 严禁将随访时长、事件结局、宽限期后时变协变量、倾向权重、`future_*` / 随访列，或任何受试者标识列及其别名（`subject_id`、`subject_identifier`、`patient_id`、`patient_identifier`、`record_id`、`mrn`、`subject_code`、`synthetic_case_id` 等）纳入标尺计算（违例立即以 `ROW_LEVEL_DATA_PROHIBITED` 或 `POST_TIME_ZERO_COVARIATE_PROHIBITED` 失败关闭）。
   - `outcomes.competing_event_codes` 必须为严格整数列表且每项 `>= 2`（严禁将右删失码 `0` 或主要事件码 `1` 误配为竞争事件码，违例以 `ValueError` / `INVALID_OUTCOMES` 失败关闭）。
3. **统一对比跨度与条件偏关联风险比投射（`conditional_partial_association_iqr`）**：
   - **二元基线协变量**（取值集合 `{0, 1}`）：固定对比 `1 vs 0`（`contrast_type = "binary_1_vs_0"`）；
   - **连续基线协变量**：统一按观测分布四分位距 **IQR（`P75 vs P25`）** 标准化对比（`contrast_type = "continuous_iqr_p75_vs_p25"`，仅输出汇总标量 `p25`、`p75`、`iqr_span`，零逐行个体值输出）；
   - **条件暴露关联 $RR_{CD,j}$**：基于仓库既有确定性科学栈（`numpy` / `scipy` 精确 Newton-Raphson）拟合多变量条件暴露逻辑斯蒂模型 $P(T = 1 \mid X_j, X_{-j})$，按标准化边际回收（g-computation）折算对比跨度下的条件风险比（避免常见暴露下用优势比 OR 夸大风险比 RR），若为负向关联（$\widehat{RR}^{\text{raw}}_{CD,j} < 1$）取倒数投射至第一象限 $[1, \infty)$ 并显式保留 `raw_rr_cd` 与 `raw_direction_cd`；
   - **条件结局关联 $RR_{CY,j}$**：给定治疗 $T$ 与其余基线协变量 $X_{-j}$，在主要结局累计发生率（CIF）尺度上标准化。生存队列先拟合主要事件（`event == 1`）的多变量 Breslow 原因特异 Cox；当 $t^*$ 之前出现竞争事件（`event == 2` 或其他非主要事件）时，再拟合竞争事件的原因特异 Cox，并按观测到的主要事件时点 $t_k \le t^*$ 计算
     $$\mathrm{CIF}_1(t^*\mid X)=\sum_{t_k\le t^*} S(t_k-\mid X)\,\mathrm{d}\Lambda_1(t_k\mid X),$$
     其中整体无事件生存为右连续累积风险的左极限
     $$S(t_k-\mid X)=\exp\bigl(-(\Lambda_1(t_k-)e^{\eta_1}+\Lambda_2(t_k-)e^{\eta_2})\bigr),\quad t<t_k.$$
     竞争事件在 $t^*$ 前计数为 0 时，该式退化为 $1-\exp(-\Lambda_1(t^*)e^{\eta_1})$。若 $t^*$ 前主要事件数为 0，则 $\Lambda_1(t^*)$ 严格保持 0，`RR_CY` 以 `NO_EVENTS_BY_HORIZON` 跳过，绝不改用 $t^*$ 之后的事件时间或 $\exp(\beta)$。二元结局模式采用多变量逻辑斯蒂风险比折算。结果折返至 $[1, \infty)$ 并记录 `raw_rr_cy`、`raw_direction_cy`、`rr_cy_scale`、`rr_cy_standardization` 与隐含偏倚因子 $BF(RR_{CD,j}, RR_{CY,j})$。
4. **强制 Cinelli & Hazlett (2020) 共线性防误读警示**：
   - 在 JSON（`collinearity_warning`）、SVG 图注、HTML 卡片与一页式临床总报告第 `2.4` 节中强制显式标注中文警示：
     > 「已测协变量标尺采用条件偏关联估算（连续变量按 P75 vs P25 四分位距对比），仅作相对量级直觉参考；高度共线性协变量的条件关联可能被其他变量分摊低估（Cinelli & Hazlett 批评），绝不构成未测混杂强度上界或因果无混杂证明。」

---

## 二、Feature List 与安全/失败关闭契约

### F1. 退化、共线性与完全分离失败关闭隔离（`skipped_covariates`）
1. 对零方差常数列、连续变量 `IQR == 0`（`P75 == P25`）列，绝不崩溃或输出伪坐标，自动归入 `skipped_covariates` 并标记 `reason_code = "ZERO_VARIANCE_OR_ZERO_IQR"`。
2. 对与既有基线协变量/治疗变量高度共线或线性冗余（顺序正交投影残差方差比 `< 1e-5`）、暴露/主要结局/竞争事件 $2 \times 2$ 零格准完全分离、一维超平面完全分离或无惩罚多变量海森矩阵奇异/发散列（严禁对分离的竞争风险 Cox 静默退回有偏惩罚拟合），自动隔离至 `skipped_covariates` 并标记 `reason_code = "COLLINEAR_OR_SEPARATED"`，其余合法基线协变量继续在良态子空间上正常输出条件偏关联标尺。
3. 对缺失、非数值或数值非有限（`NaN` / `Inf`）列，归入 `skipped_covariates` 并标记 `reason_code = "NON_FINITE_ESTIMATE"`。
4. 当请求的评估时点 $t^*$ 之前主要结局事件数为 0 时，地平线基线累积风险严格为 0，对应协变量以 `reason_code = "NO_EVENTS_BY_HORIZON"` 跳过；不得用 $t^*$ 之后的事件时间填补基线风险，也不得用 $\exp(\beta)$ 代替未定义的风险比。若因此不再剩下可估计协变量，则 `measured_covariate_benchmarks_included = false`。
5. 若全部候选协变量均退化，优雅回退为 `measured_covariate_benchmarks_included = false`、`measured_covariate_benchmarks = []`，完整保留纯解析翻转双曲线与全部跳过原因码。

### F2. 门禁阻断、95% CI 跨 `1.0`、隐私防泄露与防 XSS 内联 SVG
1. **上游诊断门禁阻断（`exit 3`）100% 零渲染**：当上游均衡/重叠/有效样本量门禁未通过（`exit 3` / `gate_status == "blocked"`）时，既不渲染二维翻转等高线，也不计算或渲染任何协变量标尺（磁盘与报告中 SVG 及标尺表数量严格为 `0`）。
2. **95% CI 跨 `1.0` 退化兼容**：当 `ci_low <= 1.0 <= ci_high` 时保留 `CI E-value = 1.0` 退化警示框且绝不绘制误导性 CI 双曲线，同时正常保留点估计翻转双曲线与已测基线协变量标尺点。
3. **零逐行数据与零主体 ID 泄露**：递归拦截 `rows`、`records`、`patients`、`ipd`、`subject_id`、`synthetic_case_id` 等字段及任何非空后缀 `SYN-*` / `SIM-*` 受试者标识串，包括纯字母与分隔符前缀记号（如 `SYN-ABC`、`SIM-ALPHA`、`SYN-_ABC`、`SYN--ABC`；大小写不敏感，`ROW_LEVEL_DATA_PROHIBITED`）。JSON、SVG 与一页式总报告（`assert_no_dossier_row_level_data`）在渲染前均执行该扫描。
4. **纯十六进制调色板与 XML/HTML 严格转义**：SVG 全部颜色属性强制通过 `#RGB` / `#RRGGBB` 正则白名单（拦截 `url(...)` / `rgb(...)`），协变量名、标签、对比跨度与跳过原因全量经 `html.escape(..., quote=True)` 转义，无外链、无脚本。
5. **独立回滚开关复用**：`EMULATRX_ENABLE_TIPPING_CONTOUR=0` 一键同时关闭二维翻转等高线与基线协变量标尺的计算、落盘与报告内联。

### F3. 多入口衔接（运行流水线 / CLI / 范围 A 清单 / 一页式临床总报告）
1. **静态/地标 TTE 与双侧宽限期 CCW 自动落盘**：门禁通过且开关开启时自动写入含条件标尺的 `tipping_point_contour.json` 与 `tipping_point_contour.svg`，同步更新 `estimates.json` / `ccw_estimates.json` 中的轻量摘要 `tipping_point_sensitivity` 及 `run_manifest.json` / `preview_manifest.json` 范围 A SHA-256。
2. **CLI `tipping-contour` 向后兼容扩展**：保留无标尺标量调用（`--rr`）与 `--run-dir` 提取模式 100% 兼容，新增可选 `--benchmarks-json <path>`、`--cohort <csv> --protocol <json>` 与 `--no-benchmarks`（在 `EMULATRX_SYNTHETIC_INSTANCE_ONLY=1` 纯合成硬锁实例下对 `--cohort` 强制校验全行 `SYN-*` 标识）。
3. **一页式临床总报告第 `2.4` 节**：`clinician_executive_dossier.html`（以及 `report.html` / `dualmode_report.html` / `ccw_preview_report.html`）同步内联叠加标尺点的二维等高线 SVG、协变量标尺明细表（协变量名、对比跨度、$RR_{CD}$、$RR_{CY}$、隐含偏倚因子 $BF$）、退化跳过说明与 Cinelli & Hazlett 共线性警示，并与公开 RCT 汇总结果对标原子刷新及阴性对照（NCO）红灯警示 100% 兼容。
