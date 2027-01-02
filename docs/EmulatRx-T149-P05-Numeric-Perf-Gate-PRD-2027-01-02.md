一眼摘要：修复多项/二元重叠加权准分离截断梯度失配（无截断稳定 log-sum-exp，解析梯度误差降至 < 1e-6），并为核心估计器补齐优化器收敛诊断采集与门禁边界。
一眼摘要：严格遵守纯合成 SYN-* 与零统计口径改写（不引入 Firth/Ridge 改变 OW 有限样本均衡），健康基线队列逐字节/数值零漂移，配套单线程确定性热路径性能基准脚本。
一眼摘要：已按启曈正式确认的选项 A（2027-01-02 19:19 CST，Plannotator msg_01MBB20C83AZH4C76VHM7CCZ2N / q-947d2468）默认启用失败关闭阻断（exit 3 / OPTIMIZER_CONVERGENCE_FAILED，零效应落盘、保留失败诊断），并保留应急回滚开关 EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0（红灯告警 + optimizer_converged=false）。

# EmulatRx-T149-P05 · 核心估计器数值收敛门禁、准分离 log-sum-exp 精确梯度与确定性热路径基准（PRD & Feature List）

- **关联 Issue / 候选 ID**：`qitong/EmulatRx#72`（`EmulatRx-T149-P05-NUMERIC-PERF-GATE`）
- **基线**：`origin/main@dc43dd1d0c83545cb64482c39c932fa13db7fa37`（含 `#68` 安全/CI 防孤儿、`#69` 序贯删失 IPCW 修复及 `#70` GAP-02 取消/超时/SVG 生命周期统一）
- **方法拍板确认**：启曈已于 `2027-01-02 19:19 CST`（Plannotator `msg_01MBB20C83AZH4C76VHM7CCZ2N`，回复 `q-947d2468`）正式确认 **选项 A：阻断效应输出，保留失败诊断**（`exit 3` / `OPTIMIZER_CONVERGENCE_FAILED`），同时保留应急回滚开关 `EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0`（降级为显式 `RuntimeWarning` + `optimizer_converged=false` 诊断与 HTML 红灯横幅，绝不静默伪装成功）。策略逻辑集中于 `emulatrx_tte/_convergence.py`。

---

## 1. 数学稳定性修复与不变量证明

### 1.1 准分离截断梯度失配修复（`emulatrx_tte/weighting.py`）
- **历史缺陷**：原实现在目标函数中硬截断 `logits[:, 1:] = np.clip(X_aug @ B.T, -35.0, 35.0)`，但解析梯度 `(probs[:, 1:] - Y[:, 1:]).T @ X_aug` 未对越界样本乘以截断导数 `0`，导致准分离 3 臂 `N=120` 夹具（`max|η| > 35`）下解析梯度与中心有限差分最大绝对误差高达 `24.52`。
- **修复方案（零口径改写）**：
  - 多项路径（`multinomial_logistic_nll_and_grad`）：移除硬截断，使用无截断稳定 `scipy.special.logsumexp` 计算负对数似然 $\sum_{i=1}^n (\operatorname{lse}_i - \eta_{i, A_i})$ 与完全匹配的解析梯度 $(P_{:,1:} - Y_{:,1:})^T X_{\text{aug}}$；准分离夹具梯度误差由 `~24.5` 降至 `< 1e-6`（实测 `10^-9 ~ 10^-7` 量级）。
  - 二元路径（`binary_logistic_nll_and_grad`）：采用分段无抵消稳定形式 $\eta \ge 0 \Rightarrow \operatorname{logaddexp}(0,-\eta)+(1-y)\eta$，$\eta < 0 \Rightarrow \operatorname{logaddexp}(0,\eta)-y\eta$，保持精确无惩罚 MLE 得分方程 $X_{\text{aug}}^T (y - \hat{p}) = 0$（确保 Li et al. 2018 重叠加权有限样本精确均衡），严禁引入 Firth/Ridge 惩罚。
- **BFGS 浮点线搜索精度下界与健康零漂移保障**：
  - 在大样本无归一化求和目标下，当每权重平均梯度范数 $\|\nabla L(\beta)\|_\infty / \sum w_i$ 已降至 $\sqrt{2\epsilon_{\text{mach}}} \approx 2 \times 10^{-8} < \text{gtol}=10^{-7}$ 时，二次下降量 $\Delta f < \epsilon_{\text{mach}} f$ 会使 SciPy `BFGS` 报 `status=2`（`precision loss`）。
  - `sequential_trials._logistic_fit` 在健康非分离路径原样保留基线无缩放 BFGS 目标、梯度与容差（`np.logaddexp(0, z) @ w - (y * z) @ w`，`gtol=1e-7, maxiter=300`），仅当 `status=2` 且消息确为 `precision loss`、`0 < nit < maxiter`、参数/目标/梯度全有限、无完全分离且独立重算的每权重梯度范数 $\le \text{gtol}$ 时只读认定其已达浮点线搜索最优下界（绝不改写 `fit.x`），既保证健康队列相对 `origin/main@dc43dd1d` 逐字节零漂移，又对 `maxiter=1`、非零梯度 `status=2`、完全分离及 `NaN/Inf` 严格失败关闭。
- **与拟合终点无关、对任意正列尺度与极小相对间隔严格不变的双层完全线性分离证书（Albert & Anderson 1984 / Konis / HiGHS + Decimal-60）**：
  - 仅检查优化器返回系数 $\hat{\beta}$ 会在极小尺度（如 $\pm 10^{-8}$、$\pm 10^{-10}$）下因梯度低于容差而绕过；有界系数 LP（$|w|\le 1$ 最大化 $m$）在小相对正间隔（如 `[-1, 0, 1e-10, 1]`）下会因 $m^* = 5\times 10^{-11}$ 低于求解器容差而漏检。
  - `emulatrx_tte/_convergence.py` 采用双层精确只读证书 + 零误报硬核验：
    1. **第二层（精确 1D 单变量分离直检，$O(np)$ 优先运行）**：对每列做精确 IEEE-754 类区间极值检查（二元 `max(x_0) < min(x_1)` 或反向；多分类按有序互不相交区间构造显式分段线性 softmax 分离超平面），彻底消除 float64 全精度范围内极小相对间隔（如 `[-1e-8, 0, 1e-18, 1e-8]`）的求解器容差盲区；
    2. **弱对偶非分离快路径**：在标准化矩阵 $Z$ 上通过只读牛顿精化构造内点对偶概率向量，当弱对偶上界 $m_{\text{upper}} < 10^{-13}$ 时 $O(np^2)$ 零误差证明不可分离（健康 LTMLE/序贯 0 次 LP 调用，绝不改写 `fit.x`）；
    3. **第一层（多变量无界系数固定间隔 $\ge 1.0$ 最小 $L_1$ 范数 LP，`method="highs"`）**：取消 $|w|\le 1$ 束缚，自然求解多变量极小相对间隔（$10^{-10}\sim 10^{-12}$）的放大分离超平面；
    4. **零误报硬证书**：无论第一层还是第二层，宣布分离前均将候选超平面映射回原始矩阵 $X$ 并以 60 位高精度 `decimal.Decimal` 逐行核验严格不等式（$\min_i \text{margin}_i > 0$），确保任何重叠数据（如对照 `0` vs 治疗 `0, -1e-10, -1e-8`）100% 返回 `False` 绝不误杀。
  - 同步覆盖 `gformula.py`（二元与多分类）及 `sequential_trials.py`（加权二元），`weighting.py` 已有先验列标准化覆盖。
- **零漂移 SHA-256 锚点与运行环境绑定说明**：
  - 浮点 JSON 产物的绝对 SHA-256 摘要随 Python / NumPy / SciPy / BLAS 版本绑定（例如 macOS Python 3.10.13 / NumPy 2.2.6 / SciPy 1.15.3、本机 Python 3.14 与 CI Linux Python 3.11 / NumPy 1.26.0 / SciPy 1.15.1 各自拥有确定性摘要）。
  - 权威零漂移验收口径为：**同一单线程运行时环境（`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`）下，PR HEAD 与原样 `origin/main@dc43dd1d` 在健康队列上的全部产物逐字节（0-byte / 0-ULP）SHA-256 完全一致**；该不变量已在 `tests/test_tte_numeric_convergence.py` 中自动化校验并在固定依赖镜像的 CI 中持续守卫。

---

## 2. 收敛诊断契约、退出码与可逆策略边界

| 场景 / 策略模式 | 触发条件 | CLI 退出码 | 落盘产物约束 | 结构化诊断字段 |
| --- | --- | --- | --- | --- |
| 健康非分离收敛 | `res.success == True`、参数与梯度全有限、无完全分离 | `0` | 与改动前逐字节/数值零漂移 | 保持既有健康产物格式不变 |
| **选项 A（启曈已确认默认，`msg_01MBB20C83AZH4C76VHM7CCZ2N`）**<br>`EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=1` | `res.success == False`、`maxiter` 耗尽、完全线性分离或出现 `NaN/Inf` | **`3`** (`GateBlockedError`) | **零效应落盘**：不写 `weighted_cohort.csv` / `estimates.json` / `gformula_estimates.json` / `gformula_cif_curves.svg` / `sequential_estimates.json` / `sequential_cif_comparison.svg`；仅留聚合诊断与阻断报告 | `error_code="OPTIMIZER_CONVERGENCE_FAILED"`, `optimizer_converged=false`, `nit`, `grad_norm`, `grad_norm_finite`, `param_norm`, `optimizer_status`, `optimizer_message`, `policy_mode` |
| **应急回滚模式（选项 B 降级）**<br>`EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0` | 同上非收敛触发 | 不因收敛门禁抛错 | 允许继续输出，但**绝不静默伪装成功**；HTML 报告插入醒目红灯横幅 | 触发显式 `RuntimeWarning`，诊断/结果显式记录 `optimizer_converged=false` 与 `optimizer_convergence_warnings` 完整明细 |
| 非法环境变量 / 非 `SYN-*` 输入 | `EMULATRX_STRICT_OPTIMIZER_CONVERGENCE` 非法布尔串或非合成标识 | **`2`** (`ContractError`) | 失败关闭，零目录创建 | `INVALID_CONVERGENCE_POLICY_FLAG` / 既有合成硬锁错误码 |

---

## 3. 确定性热路径性能基准（`scripts/tte_numeric_perf_bench.py`）

- 与 `PR #59` CI 分片（`scripts/tte_ci_shards.py`）完全正交，不重复分片与取消/超时测试。
- 导入 NumPy/SciPy 前强制锁定 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 并在 JSON 报告中回显线程环境与运行时信息。
- 固定纯合成 `SYN-*` 种子覆盖三条核心热路径：`weighting_3arm_generalized_overlap`（含 3 臂准分离梯度精度核验）、`gformula_longitudinal_fit_and_sim`、`sequential_trials_stacked_estimate`，输出各工作负载 wall-time（ms）、总耗时、进程峰值 RSS（MiB，兼容 macOS 字节与 Linux KiB 单位）与 Python 峰值分配（MiB），并扫描防止任何 `SYN-*` 行级标识泄漏。
- 默认不硬编码跨机器脆弱绝对墙钟阈值；当显式提供 `--budget-json` 或 `--max-total-wall-ms` / `--max-peak-rss-mib` 且超预算时，返回退出码 `3` 与结构化 `status="budget_exceeded"` 及逐项可解释 `violations`。

---

## 4. 原子 Feature List 与写入面边界

| ID | 交付模块 | 可审验结果 |
| --- | --- | --- |
| P05-01 | `emulatrx_tte/_convergence.py` | 单一策略边界（选项 A 默认阻断 + `EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0` 应急回滚告警）、JSON 安全（无 NaN/Inf）诊断模型与双层只读完全分离证书（精确 1D 直检 + 弱对偶牛顿快路径 + 无界固定间隔 $\ge 1.0$ 最小 $L_1$ HiGHS LP + 60 位 `Decimal` 原矩阵硬验证）。 |
| P05-02 | `emulatrx_tte/weighting.py` + `diagnostics.py` + `subgroup_hte.py` + `tests/test_wizard_benchmark_drawer.py`（重锚 `weighting.py` 冻结哈希） | 无截断稳定 log-sum-exp 目标与精确解析梯度（准分离误差 `< 1e-6`）、完全分离与非有限收敛门禁、健康队列零漂移；二元/多分类 Newton 严格保持原终判 `orig_tol = max(tol, 1e-14*n)` / `orig_gtol = max(gtol, 1e-13*n)` 不变，仅在 `trigger_tol = max(orig_tol, 1e-12*n)` 触发带（或步长 `<= 1e-12`）启用 `math.fsum` 精确梯度复算与牛顿抛光以消除大样本 BLAS `dgemv` ULP 2-周期震荡（`A2-FINDING-01`）；`subgroup_hte` 主拟合与 bootstrap 重拟合均不静默吞掉优化器失败（默认选项 A 严格模式阻断该子组并置空效应/CI、保留 `<5` 遮蔽与完整 `bootstrap_optimizer_failure_count` / 诊断；`env=0` 回滚保留 80% 放行但仍完整留痕计数、诊断与告警）；其余 6 个冻结文件零改动。 |
| P05-03 | `emulatrx_tte/gformula.py` + `sequential_trials.py` | `_fit`/`_multinomial_fit`（`L-BFGS-B` + 只读 HiGHS LP 尺度不变分离证书 + 健康基线逐字节零漂移）与 `_logistic_fit`（原样基线无缩放 `BFGS` 逐字节零漂移 + 只读 KKT 精度下界校验 + HiGHS LP 尺度不变分离证书）全覆盖收敛门禁；不改 `gformula.py` `<svg>` 行，原样保留 `#69` 删失 IPCW 修复与 `#70` 原子发布。 |
| P05-04 | `scripts/tte_numeric_perf_bench.py` | 单线程确定性耗时/峰值 RSS JSON 基准与可配置预算超限可解释失败诊断。 |
| P05-05 | `tests/test_tte_numeric_convergence.py` + `scripts/tte_ci_shards.py` | `SYN-NUM-01..04` 全矩阵验收通过，`tte_ci_shards.py inventory` 0 孤儿测试。 |

### 范围外（严格不触碰）
- **零侵入并行 PR 写入面**：不修改 `emulatrx_preview/app.py`、`mcp_tools.py`、`tte_runner.py`、`dualmode_views.py` 与 `gformula.py` `<svg>` 行。
- **不夹带安全/披露债务与大重构**：不捆绑 `EMX-P1-7/10/11`，不引入惩罚 MLE，不拆分 `tte_runner.py`。
- **交付停点**：仅交付待审 **Draft PR**，不转 Ready、不合并、不部署、不触碰共享宿主机 `:8602`/`:8614` 或真实/脱敏患者数据。

---

## 5. 纯合成验收清单（`SYN-NUM-01..04`）

- **`SYN-NUM-01`（正例）**：3 臂 `N=120` 准分离夹具解析梯度与中心有限差分误差 `< 1e-6`（原截断实现 `> 10`）；二元仅截距 `N=100`（50/50）精确 $\hat{p}=0.5, \hat{\beta}=0, \sum(T-\hat{p})=0$；健康 `SYN-*` 静态/L2/L3/L4 回归零漂移且可复现。
- **`SYN-NUM-02`（边界）**：`scripts/tte_numeric_perf_bench.py` 单线程结构化 JSON 输出有效耗时与峰值 RSS，且注入低预算夹具确定性触发 `exit 3` 与可解释 `violations`。
- **`SYN-NUM-03`（反例/门禁）**：完全分离 `SYN-SEP-*`、`maxiter=1` 强迫 `res.success == False` 及注入 `NaN/Inf` 在三处估计器（含 CLI）下确定性返回 `exit 3`（`OPTIMIZER_CONVERGENCE_FAILED`）且零效应落盘；非 `SYN-*` 输入沿用既有 `exit 2` 硬拦截。
- **`SYN-NUM-04`（可逆降级与防孤儿）**：`EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0` 触发显式告警并在诊断与 HTML 报告中标记 `optimizer_converged=false`（绝不静默伪装成功）；`scripts/tte_ci_shards.py inventory` 通过且 0 孤儿测试。
