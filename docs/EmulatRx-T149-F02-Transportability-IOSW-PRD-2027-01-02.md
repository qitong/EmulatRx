# EmulatRx-T149-F02 · 纯合成目标人群外推可迁移性加权（IOSW / OR / DR）与源–目标正性重叠门禁 PRD

> **一眼摘要**
> - **一句话**：新增完全合成（`SYN-S1-*` / `SYN-S0-*`）目标人群外推可迁移性模块，严格门禁通过后并排输出原源样本 ATE 与 **IOSW + 结果回归（OR）+ 双重稳健（DR）** 三种外推估计，并在任意零重叠亚群或权重/ESS 越界时硬阻断（`exit 3`）且明确列出缺少参照的人群。
> - **输入 → 输出**：输入协议 JSON（显式声明 `data_mode="synthetic_only"`、$t_0$ 前效应修饰协变量、`min_ess_transport`、`max_transport_weight`、`target_sampling_design`、`source_treatment_weighting`、种子与 Bootstrap 次数，无任何软件默认临床门槛）及两套纯合成队列（源 `SYN-S1-*`、目标 `SYN-S0-*` 或内置纯合成夹具）→ 输出源–目标协变量重叠/正性诊断、Kish `ESS_transport`、四估计并排 JSON、纯十六进制 SVG、独立零外链中文 HTML 报告与 Scope-A `SHA-256` 清单。
> - **验收与边界**：严格落实 `q-12cc05fb`（零重叠强制 `exit 3` 阻断并列出缺少参照亚群，绝不自动裁切改写 estimand）与 `q-7717d291`（首版并排交付 IOSW + OR + DR）；`target_sampling_design="unknown"` 强制隐藏“目标总体 ATE”而仅显示“两合成样本重加权对比”；强制双层可交换性红框警示；纯合成验证仅核验算法算术，非真实患者数据、非临床疗效或外推有效性证明。

## 1. 背景、批准口径与一手文献锚点

- **批准单**：`qitong/EmulatRx#74`（`EmulatRx-T149-F02-TRANSPORT-IOSW`，`approved`），代码基线 `origin/main@dc43dd1d`。
- **启曈拍板方法学规则**（Plannotator `msg_01MBB20CAP70JE5BCHD27KJJSC`）：
  1. `q-12cc05fb`（源队列零覆盖的目标亚群）：**停止输出总体估计，列出缺少参照的人群** — 严格失败关闭 `exit 3`（`TRANSPORT_POSITIVITY_VIOLATION`），逐条列出所有 `source_n=0` 或源队列缺任一治疗臂参照的目标亚群及人数，严禁自动裁切并冒充目标总体 ATE。
  2. `q-7717d291`（重叠充分时）：**首版并排展示三种结果** — 并排呈现 **IOSW + Outcome Regression（OR）+ Doubly Robust（DR / Augmented IOSW）** 以及原源样本参照 ATE/RD。
- **一手方法学文献**：
  - Westreich et al., *Am J Epidemiol* 2017（DOI `10.1093/aje/kwx164`, PMID `28535275`）：IOSW 原方法（基于 RCT，观察性 TTE 须额外满足源内条件可交换性）。
  - Dahabreh et al., *Statistics in Medicine* 2020（DOI `10.1002/sim.8426`, PMID `32253789`）：OR / IOW / DR 可迁移性估计器对比与教程。
  - Dahabreh et al., *Am J Epidemiol* 2020（DOI `10.1093/aje/kwaa270`, PMID `33324969`）：Nested / Non-nested 目标抽样设计与识别口径。

## 2. 数学口径、最小算例 B 与防误读约束

### 2.1 输入与静态契约（`exit 2` / HTTP `403` / `422`，零落盘）

- **纯合成硬边界**：`data_mode` 恒为 `"synthetic_only"`；外部输入队列须满足源样本全部主体标识匹配 `^SYN-S1-[A-Za-z0-9_-]+$`、目标样本全部主体标识匹配 `^SYN-S0-[A-Za-z0-9_-]+$`。拒绝 `user_cohort`、非 `SYN-*` 主体 ID、PII 列及协议内任何逐行数组（`raw_records` / `rows` / `patients`）。
- **仅允许 $t_0$ 前效应修饰协变量**：每个协变量必须显式提供 `assessed_day_offset <= 0`；CSV 内任何 `*__assessed_day_offset` / `*_assessed_day_offset` 列若存在 `> 0` 或含 `post_t0_*` / `future_*` / `lead_*` / `next_*` 命名，立即以 `POST_TIME_ZERO_COVARIATE_PROHIBITED`（`exit 2` / HTTP `422`）阻断。
- **零软件默认门禁参数**：`min_ess_transport`、`max_transport_weight`、`target_sampling_design`、`source_treatment_weighting`、`outcome_horizon_days`、`seed`、`bootstrap_iterations` 均必须在协议中显式声明；缺失任一门禁参数即返回 `MISSING_TRANSPORT_GATE_PARAMETER`（`exit 2` / HTTP `422`）。

### 2.2 正性重叠门禁与 Kish `ESS_transport`（`exit 3` / HTTP `409`）

1. **零重叠亚群逐条核查**：对每个离散协变量及其联合层枚举目标样本（$S=0$）中出现的所有亚群；若某亚群满足 `target_n > 0` 且源样本 `source_n == 0`（或源样本缺任一治疗臂参照 `source_treated_n == 0` / `source_control_n == 0`），以及连续协变量目标取值越出源样本支撑区间 `[source_min, source_max]`，记录至 `missing_reference_subgroups` 并以 `TRANSPORT_POSITIVITY_VIOLATION`（`exit 3`）阻断。
2. **抽样概率模型与 Kish `ESS_transport`**：复用 `emulatrx_tte/weighting.py:fit_binary_logistic_mle` 拟合 $\hat{p}_S(X) = \widehat{P}(S=1 \mid X)$，计算稳定化逆抽样比值权重 $w_S(X) = \frac{1-\hat{p}_S(X)}{\hat{p}_S(X)} \cdot \frac{N_1}{N_0}$（当 $N_1=N_0$ 时恒等于原始逆比值权重 $\frac{1-\hat{p}_S(X)}{\hat{p}_S(X)}$），并复用 `emulatrx_tte/weighting.py:kish_ess` 计算 `ESS_transport`。
3. **协议门禁阻断**：若存在零重叠亚群或数值正性违背（`TRANSPORT_POSITIVITY_VIOLATION`），或 `ESS_transport < protocol.min_ess_transport` / `max(w_S) > protocol.max_transport_weight`（`TRANSPORT_ESS_OR_WEIGHT_BLOCKED`），强制 `exit 3`，仅写出 `transportability_diagnostics.json` 与红灯 `transportability_report.html`，**严禁写出 `transportability_estimates.json`、SVG 或任何外推点估计**。

### 2.3 三估计并排（IOSW / OR / DR）与算例 B 基准

门禁通过后并排输出：
- **原源样本参照**：源粗 RD/RR 与源内结果回归标准化 RD。
- **IOSW**：`source_treatment_weighting="none"` 采用 Westreich (2017) 纯逆抽样比值加权；`"iptw"` 对观察性混杂源队列叠加 $\hat{e}_a(X)^{-1}$ 逆概率治疗权重。
- **OR（Outcome Regression）**：在源队列按治疗臂 $A=1/0$ 分别拟合 Logistic 结局模型 $\hat{g}_a(X)$（完整保留 $A \times X$ 效应修饰交互）并在目标人群 $S=0$ 协变量分布上标准化。
- **DR（Doubly Robust / Augmented IOSW）**：按 Dahabreh (2020) 规范化增广方程将 OR 预测与 $w_S(X)/\hat{e}_a(X)$ 残差加权结合，并采用按 $S$ 分层的确定性非参数 Bootstrap 计算 95% 置信区间。
- **算例 B 独立复算锚点**（`seed=20261227`, $N_1=400, N_0=400$, 设计 $P(X=1|S=1)=0.20$ 实现 `0.240`, 设计 $P(X=1|S=0)=0.70$ 实现 `0.675`, $\Delta(0)=-0.04, \Delta(1)=-0.16$）：
  - 理论真值：源 ATE `-0.064`，目标 ATE `-0.124`；
  - 复算结果：源粗 RD `-0.058056`，权重 $w(0)=0.427632, w(1)=2.812500$，Kish `ESS_transport = 196.327`，IOSW RD `-0.129599`（误差 `-0.005599`），OR RD `-0.128358`，DR RD `-0.128358`；
  - 零重叠反例：目标 $X=2$ 人数 `130`、源 $X=2$ 人数 `0` → `exit 3`（`TRANSPORT_POSITIVITY_VIOLATION`），零外推点估计。

### 2.4 目标抽样口径标签与双层可交换性红框警示

- **目标抽样口径标签**：当 `target_sampling_design == "unknown"` 时，**强制隐藏并禁止输出“目标总体 ATE”标签**，在 JSON、SVG 与 HTML 中统一仅标注 **“两合成样本重加权对比”**。
- **双层可交换性红框警示**：所有离线报告顶部固定置顶红框警示，明确声明：（1）观察性源 TTE 内部条件可交换性并非由 RCT 随机化保证；（2）源–目标给定已测 $X$ 的条件可迁移性无法排除未测效应修饰因子；（3）纯合成算术复算绝不证明真实临床外推有效性。

## 3. 入口、隔离与独立回滚开关

| 入口 | 命令 / 路由 / 工具 | 安全与失败关闭契约 |
| --- | --- | --- |
| CLI (`emulatrx_tte.cli` / `__main__`) | `validate-transportability-protocol --protocol <json>`；`synth-transportability --protocol <json> --out <dir>`；`transportability`（别名 `transport-iosw`）`--protocol <json> --out <dir> [--source-cohort <csv>] [--target-cohort <csv>]` | 静态违规/非合成/post-$t_0$/缺门禁/`OUTPUT_EXISTS` → `exit 2` 零写盘；正性或 ESS/权重阻断 → `exit 3` 仅诊断与红灯报告。 |
| REST / Web | `POST /api/v1/tte/transportability/run-synthetic`（强制 `_check_same_origin` CSRF 校验，跨源返回 `403 ORIGIN_MISMATCH`）；专用只读路由 `GET /api/v1/tte/transportability/runs/{run_id}`（及 `/report`、`/manifest`、`/artifacts/{name}`）；通用多态路由 `/runs/{run_id}`、`/report`、`/executive-dossier`、`/artifacts/{name}`、`/api/runs/{run_id}/manifest` | 绑定租户鉴权；非合成 `403`；协议/post-$t_0$/缺门禁/逐行键 `422`；门禁阻断 `409`；回滚关闭 `503`（专用路由与 `transportability_*` 工件名在校验 `run_id` 前即拦截，共享多态 `run_id` 路由按 `kind` 隔离以避免误伤非迁移性运行）；Scope-A 清单零逐行数据导出。 |
| MCP (HTTP & stdio) | 规范工具 `run_transportability_iosw`（注册于 `emulatrx_tte/mcp_server.py` 与 `emulatrx_preview/mcp_tools.py`）；只读资源 `emulatrx://schemas/tte-transportability-v1` | 与 REST 共用 `synthetic_only` 边界、租户锁、`isolation_guard` 卷核验及独立回滚开关（`export_tte_artifact`/`read_tte_artifact` 对 `transportability_*` 工件名在 `run_id` 解析前拦截；通用多态读取按 `kind` 隔离）。 |
| 回滚开关 | `EMULATRX_ENABLE_TRANSPORTABILITY=0`（默认 `1`，严格布尔解析） | 即时关闭所有可迁移性 CLI 子命令（在读文件前 `exit 2`）、专用 REST POST/GET 路由与 `transportability_*` 工件读取（在解析请求体或 `run_id` 前 `HTTP 503`）、MCP 工具及已有 `transportability_iosw` 运行读取（`TRANSPORTABILITY_DISABLED`），同时不影响非迁移性运行正常读取。 |

## 4. 原子 Feature List 与验收矩阵（`SYN-TRN-01..04`）

| ID | 交付项 | 验收标准 |
| --- | --- | --- |
| F02-01 | 严格 Schema 与纯合成/$t_0$ 前/零默认门禁校验 | `schemas/tte-transportability-v1.schema.json` + `validate_transportability_protocol`，静态违规零落盘。 |
| F02-02 | 正性重叠诊断与 `exit 3` 硬阻断 | 枚举全部 `missing_reference_subgroups`，零重叠或 ESS/权重越界严格 `exit 3` 且零外推点估计。 |
| F02-03 | IOSW + OR + DR 三估计并排引擎 | 复现算例 B（`-0.129599` / `ESS=196.327`）与 OR/DR 并排对照及观察性混杂 `iptw` 路径。 |
| F02-04 | 确定性 SVG + 零外链离线报告 + 口径标签 + 红框警示 | `unknown` 隐藏“目标总体 ATE”仅显“两合成样本重加权对比”；双层可交换性红框；重跑 `SHA-256` 恒等。 |
| F02-05 | CLI + REST (CSRF) + MCP + Scope-A + `isolation_guard` + 回滚 | 三端同构、跨源 `403`、Scope-A 零逐行导出、`EMULATRX_ENABLE_TRANSPORTABILITY=0` 即时关闭。 |
| F02-06 | 测试矩阵与 CI 零孤儿注册 | `tests/test_transportability.py` 注册至 `scripts/tte_ci_shards.py`（0 orphans）与 `preview-service.yml`（9/9 CI 全绿）。 |

- **`SYN-TRN-01`（正例）**：复现算例 B（目标真值 `-0.124`、源粗 RD `-0.058056`、IOSW `-0.129599`、权重 `0.427632`/`2.812500`、`ESS_transport=196.327`）、OR/DR 并排一致，重跑 JSON/HTML `SHA-256` 逐字节恒等。
- **`SYN-TRN-02`（边界例）**：`target_sampling_design="unknown"` 隐藏“目标总体 ATE”并仅标注“两合成样本重加权对比”；协议 `min_ess_transport` / `max_transport_weight` 越界干净触发 `exit 3`（`TRANSPORT_ESS_OR_WEIGHT_BLOCKED`）。
- **`SYN-TRN-03`（反例/门禁）**：零重叠反例（目标 `X=2` `130` 人、源 `0` 人）确定性 `exit 3`（`TRANSPORT_POSITIVITY_VIOLATION`）、显式列出 `X=2`（`target_n=130, source_n=0`）且零外推点估计；$t_0$ 后协变量、缺门禁参数、跨源 CSRF `403` 及非 `SYN-*` / `user_cohort` 全部失败关闭且零写盘。
- **`SYN-TRN-04`（回滚与零孤儿门禁）**：`EMULATRX_ENABLE_TRANSPORTABILITY=0` 返回 CLI `exit 2` / REST `HTTP 503` / MCP Error；`scripts/tte_ci_shards.py inventory` 通过且 0 孤儿测试文件。
