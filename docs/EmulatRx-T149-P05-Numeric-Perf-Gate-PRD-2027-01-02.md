一眼摘要：修复多项/二元重叠加权准分离截断梯度失配（无截断稳定 log-sum-exp，解析梯度误差降至 < 1e-6），并为核心估计器补齐优化器收敛诊断采集与门禁边界。
一眼摘要：严格遵守纯合成 SYN-* 与零统计口径改写（不引入 Firth/Ridge 改变 OW 有限样本均衡），健康基线队列逐字节/数值零漂移，配套单线程确定性热路径性能基准脚本。
一眼摘要：默认阻断策略（exit 3 / OPTIMIZER_CONVERGENCE_FAILED）仅为可逆试验假设（推荐试验假设 A，非本人最终选型，待原周审线程/Item 726 启曈明确定案），可通过单点策略开关 EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0 无痛切换至选项 B 红灯告警降级模式。

# EmulatRx-T149-P05 · 核心估计器数值收敛门禁、准分离 log-sum-exp 精确梯度与确定性热路径基准（PRD & Feature List）

- **关联 Issue / 候选 ID**：`qitong/EmulatRx#72`（`EmulatRx-T149-P05-NUMERIC-PERF-GATE`）
- **基线**：`origin/main@827dd1c4be3e9df49e888f72ab7494c38f17f01d`（含 `#68` 安全/CI 防孤儿与 `#69` 序贯删失 IPCW 修复）
- **治理口径声明（强制）**：关于 `res.success == False` 时的最终输出处置（**选项 A**：`exit 3` 失败关闭阻断效应落盘 vs **选项 B**：保留输出并强制红灯告警横幅与 `optimizer_converged=false`），**原周审线程 / Item 726 尚未形成本人最终选型**。本交付将选项 A 定位为**可逆试验假设（`推荐试验假设 A，非本人最终选型，待原周审线程/Item 726 启曈明确定案`）**，并将全部输出策略解耦于单一边界模块 `emulatrx_tte/_convergence.py`；若最终定案为选项 B，仅需翻转 `DEFAULT_STRICT_OPTIMIZER_CONVERGENCE = False` 一行常量即可完成切换，无需重写任何估计算法。

---

## 1. 数学稳定性修复与不变量证明

### 1.1 准分离截断梯度失配修复（`emulatrx_tte/weighting.py`）
- **历史缺陷**：原实现在目标函数中硬截断 `logits[:, 1:] = np.clip(X_aug @ B.T, -35.0, 35.0)`，但解析梯度 `(probs[:, 1:] - Y[:, 1:]).T @ X_aug` 未对越界样本乘以截断导数 `0`，导致准分离 3 臂 `N=120` 夹具（`max|η| > 35`）下解析梯度与中心有限差分最大绝对误差高达 `24.52`。
- **修复方案（零口径改写）**：
  - 多项路径（`multinomial_logistic_nll_and_grad`）：移除硬截断，使用无截断稳定 `scipy.special.logsumexp` 计算负对数似然 $\sum_{i=1}^n (\operatorname{lse}_i - \eta_{i, A_i})$ 与完全匹配的解析梯度 $(P_{:,1:} - Y_{:,1:})^T X_{\text{aug}}$；准分离夹具梯度误差由 `~24.5` 降至 `< 1e-6`（实测 `10^-9 ~ 10^-7` 量级）。
  - 二元路径（`binary_logistic_nll_and_grad`）：采用分段无抵消稳定形式 $\eta \ge 0 \Rightarrow \operatorname{logaddexp}(0,-\eta)+(1-y)\eta$，$\eta < 0 \Rightarrow \operatorname{logaddexp}(0,\eta)-y\eta$，保持精确无惩罚 MLE 得分方程 $X_{\text{aug}}^T (y - \hat{p}) = 0$（确保 Li et al. 2018 重叠加权有限样本精确均衡），严禁引入 Firth/Ridge 惩罚。
- **BFGS 浮点线搜索精度瓶颈与无偏精化**：
  - 在大样本无归一化求和目标下，当梯度范数已低至 $10^{-10}$ 时，目标函数二次下降量 $\Delta f < \epsilon_{\text{mach}} f$ 会使 SciPy `BFGS` 报 `status=2`（`precision loss`）。
  - `sequential_trials._logistic_fit` 改用等价常数缩放的加权平均负对数似然（最小化点完全一致，零惩罚）；对真正已处于健康内点二次收敛域内的 `status=2`（要求非完全分离、全有限、`nit < maxiter`、均值梯度范数 $\le 10^{-4}$），执行精确牛顿步精化直至满足梯度阈值，使健康队列 100% 达标收敛、零误杀且保持既有 `SYN-*` 回归零漂移。
- **完全线性分离精确判据（Albert & Anderson 1984）**：
  - 二元：$(2 y_i - 1)\eta_i > 0\ \forall i$（两类均存在）$\iff$ 存在严格分离超平面，无惩罚 MLE 无有限解。
  - 多项：$\eta_{i, A_i} > \max_{k \ne A_i} \eta_{i, k}\ \forall i$（至少两臂存在）$\iff$ 存在严格分离超平面，无有限 MLE。
  - 该充要定理不会对非分离强混杂队列（如现有 `dgp_extreme` 测试夹具）产生任何误报。

---

## 2. 收敛诊断契约、退出码与可逆策略边界

| 场景 / 策略模式 | 触发条件 | CLI 退出码 | 落盘产物约束 | 结构化诊断字段 |
| --- | --- | --- | --- | --- |
| 健康非分离收敛 | `res.success == True`、参数与梯度全有限、无完全分离 | `0` | 与改动前逐字节/数值零漂移 | 保持既有健康产物格式不变 |
| **选项 A（可逆试验假设默认）**<br>`EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=1` | `res.success == False`、`maxiter` 耗尽、完全线性分离或出现 `NaN/Inf` | **`3`** (`GateBlockedError`) | **零效应落盘**：不写 `weighted_cohort.csv` / `estimates.json` / `gformula_estimates.json` / `gformula_cif_curves.svg` / `sequential_estimates.json` / `sequential_cif_comparison.svg`；仅留聚合诊断与阻断报告 | `error_code="OPTIMIZER_CONVERGENCE_FAILED"`, `optimizer_converged=false`, `nit`, `grad_norm`, `grad_norm_finite`, `param_norm`, `optimizer_status`, `optimizer_message`, `policy_mode` |
| **选项 B（应急回滚 / 可切换降级模式）**<br>`EMULATRX_STRICT_OPTIMIZER_CONVERGENCE=0` | 同上非收敛触发 | 不因收敛门禁抛错 | 允许继续输出，但**绝不静默伪装成功**；HTML 报告插入醒目红灯横幅 | 触发显式 `RuntimeWarning`，诊断/结果显式记录 `optimizer_converged=false` 与 `optimizer_convergence_warnings` 完整明细 |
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
| P05-01 | `emulatrx_tte/_convergence.py` | 单一可逆策略边界（选项 A 试验假设默认 ↔ 选项 B 红灯告警降级），JSON 安全（无 NaN/Inf）诊断模型。 |
| P05-02 | `emulatrx_tte/weighting.py` + `diagnostics.py` + `subgroup_hte.py` | 无截断稳定 log-sum-exp 目标与精确解析梯度（准分离误差 `< 1e-6`）、完全分离与非有限收敛门禁、健康队列零漂移。 |
| P05-03 | `emulatrx_tte/gformula.py` + `sequential_trials.py` | `_fit`/`_multinomial_fit`（`L-BFGS-B`）与 `_logistic_fit`（`BFGS` 均值缩放+牛顿精化）全覆盖收敛门禁；不改 `gformula.py` `<svg>` 行，原样保留 `#69` 删失 IPCW 修复。 |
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
