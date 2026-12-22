一句话：保留 S3 PBA 至少 5 个兼容蒙特卡洛抽样的输出底线，并把兼容比例不足与抽样数不足分开诊断。
输入 → 输出：纯合成双臂聚合风险、有效样本量及预设 Se/Sp 先验 → 可区分原因码的门禁诊断；仅门禁通过时输出 PBA 区间。
验收与边界：SYN-PBA-LIMIT-01..03、固定种子 R=200 覆盖率回归和双 CI 工作流通过；仅 `synthetic_only`，不放宽 5 抽样底线、不改变估计目标或 `user_cohort` 授权。

# EmulatRx-1221 S3 PBA 兼容抽样门槛分层诊断 PRD

## 批准溯源与范围

- `cardId: EmulatRx-1221-PBA-LIMIT`；启曈于 2026-12-21 在 Plannotator 线程 `msg_01M977H7XJSNPN5VCRJ5CHW3SH` 回复 `msg_01MABBY0RMH30EKSGPD7XF4R2D`，批准**选项 A**。
- 批准批次：`weekly-demand-2026-12-21-frozen-v1.json`；SHA-256：`e39bc8bcad32bb1dd412241bd702b8e14b91d54beb1b4b2be895fb92cecd60af`。
- 承接合同对齐 [Draft PR #55](https://github.com/qitong/EmulatRx/pull/55) 的冻结提交 `19231f847eec3297fe8f3aeebced9b504cfd6a92`。本卡只提交待审 Draft PR，不合并、不部署、不触碰远程共享主机。
- 冻结文件：`emulatrx_tte/ccw.py`、`emulatrx_preview/retention_dryrun.py`、`v1-codebase.ipynb`、`environment.yml`，均须保持 0 字节差异。

## 方法学边界

PBA 在 `t_star` 二分类主要结局的预设 Se/Sp 先验和臂间相关结构下抽样，筛掉 `Se+Sp<=1` 或校正风险不在 `(0,1)` 的抽样。设 `total_draws=M`、`compatible_draws=n`、兼容比例 `n/M`。先检查 `n/M >= min_compatible_draw_fraction`，再检查 `n >= min_compatible_draws_floor = 5`。比例未达标时保留原机器码 `INSUFFICIENT_COMPATIBLE_PBA_DRAWS`；比例达标但 `n<5` 时使用 `INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT`。`n=0` 由 `all_draws_rejected=true` 单独标识。任一阻断均为运行期 `exit 3` / REST `409`，仅输出聚合诊断与红灯报告；不输出 PBA 区间 JSON 或 SVG。

`compatible_draws >= 5` **仅是防止退化分位数输出的最低样本数底线**，不能单独证明 2.5%/97.5% 尾部分位数稳定或名义覆盖率达标。通过门禁的结果和诊断元信息均携带 `interval_limitation`，总报告同步显示此声明。既有 `R=200` 固定种子覆盖率核验是特定合成设定下的回归检查，不应泛化为所有方案的覆盖率保证。QBA/PBA 公式、先验、门槛和因果估计目标不变；只接受 `synthetic_only` 聚合输入，不使用患者行数据或扩大 `user_cohort` 权限。

## Feature List

| Feature | 输入与输出 | 验收 |
| --- | --- | --- |
| F1 分层比例门禁 | `total_draws`、`compatible_draws`、`compatible_draw_fraction`、`min_compatible_draw_fraction`、`fraction_gate_passed`、原因码和文字；`n=0` 标识全拒绝 | `<` 阻断，`==` 与 `>` 通过比例检查；阻断无区间工件 |
| F2 五抽样数底线 | `min_compatible_draws_floor=5`、`draw_count_floor_passed`；比例达标且 `n<5` 单独原因码 | 0、4 阻断；5 且其余门禁通过时输出区间 |
| F3 入口与报告同步 | CLI `exit 3` JSON、REST `409`、MCP 工具、运行状态/摘要及一页式报告使用同一聚合诊断 | 错误码可程序化区分；阻断报告不含效应区间 |
| F4 统计局限披露 | 通过结果、诊断元信息及离线报告显示 `>=5` 的限定含义 | 不将五抽样底线写成尾部分位数稳定或名义覆盖率保证 |
| F5 概览与专项测试 | 更新 Markdown 和离线 HTML 概览；双工作流执行 `tests/test_outcome_misclassification_qba.py` | `SYN-PBA-LIMIT-01..03` 和既有 `R=200` 测试通过 |

## 验收矩阵

| ID | 场景 | 必须成立 |
| --- | --- | --- |
| `SYN-PBA-LIMIT-01` | 确定性夹具生成 0、4、5 个兼容抽样 | 0 比例阻断、4 比例达标但数量阻断、5 有条件放行；CLI/REST/MCP 原因和产物一致 |
| `SYN-PBA-LIMIT-02` | 在 `n>=5` 下构造比例 `< / == / >` 门槛 | `<` 阻断且无区间工件；`==`、`>` 放行；既有固定种子 `R=200` 覆盖率测试通过 |
| `SYN-PBA-LIMIT-03` | 选项 A 不变量及披露 | 常量为 5；校正公式与区间计算行为未放宽；通过结果与报告带局限性声明 |

提交前执行专项及受影响回归、`git diff --check`、冻结文件零差异和无密钥检查。Draft PR 必须保留批准溯源，且同一 HEAD 的 `validate`、`tte-foundation`、`arm64-image`、`service` 均为 `SUCCESS` 后回报。
