# EmulatRx-1221-CONTRACT · 纯合成入口、文档与 CI 契约对齐 PRD

## 批准与范围

- `cardId: EmulatRx-1221-CONTRACT`
- 批准来源：2026-12-21 Plannotator 线程 `msg_01M977H7XJSNPN5VCRJ5CHW3SH`，启曈回复 `msg_01MABBY0RMH30EKSGPD7XF4R2D`。
- 冻结批次：`weekly-demand-2026-12-21-frozen-v1.json`；`SHA-256: e39bc8bcad32bb1dd412241bd702b8e14b91d54beb1b4b2be895fb92cecd60af`。
- 基线：`origin/main@8bbeae3aabf8496c0c8575a402f72e0ed1d13565`；仅交付待审 Draft PR。
- 数据：仅 `synthetic_only` 和 `SYN-*` 合成教学输入。

## Feature List

| 功能 | 模块 / 文件 | 入口及错误码契约 | 验收 |
| --- | --- | --- | --- |
| F1 实际入口与概览同步 | `docs/FEATURE_API_OVERVIEW.md`、`.html`；`emulatrx_preview/mcp_tools.py`、`app.py` 与 `emulatrx_tte/__main__.py` 作为核对源 | L2/L3/L4/W3/S3 的 CLI、REST、MCP 名称与必填参数、功能开关一致；23 个规范 MCP 工具、6 个别名、10 项资源；离线 HTML 零外链 | SYN-CONTRACT-01 |
| F2 S3 已存在输出拒绝 | `emulatrx_tte/misclassification_qba.py`、CLI `run-misclassification-qba` | 已存在目录、普通文件或软链均 `OUTPUT_EXISTS`；CLI JSON 错误及 `exit 2`；既有字节不变 | SYN-CONTRACT-02 |
| F3 W3 拒绝与双官方样例 | `emulatrx_preview/wizard_longitudinal.py`、W3 PRD、引导 Skill | 任意层 `raw_records` 为 HTTP `422 ROW_LEVEL_DATA_PROHIBITED`；外部会话、非 `synthetic_only` 为 HTTP `403 WIZARD_LONGITUDINAL_SYNTHETIC_ONLY`；W3 关闭为 `503 WIZARD_LONGITUDINAL_DISABLED`，拒绝零新增运行目录 | SYN-CONTRACT-01、02 |
| F4 S3 两层 CI | `.github/workflows/synthetic-contract.yml`、`preview-service.yml` | `tte-foundation` 显式执行 S3 单测，`service` 保留 S3 Web/REST/MCP 及新增契约测试 | SYN-CONTRACT-03 |
| F5 专项正反验收 | `tests/test_contract_alignment_1221.py` | 注册表/CLI/文档、L2/L3 官方样例、开关关闭、S3 防覆盖、W3 逐行拒绝、CI 矩阵 | SYN-CONTRACT-01..03 |

## 非目标、验收与回滚

不修改因果估计目标、统计内核、`user_cohort` 授权或 S3 现行 `<5` 抽样门槛。`emulatrx_tte/ccw.py`、`emulatrx_preview/retention_dryrun.py`、`v1-codebase.ipynb`、`environment.yml` 保持零差异。不合并、不部署、不触碰远程共享主机。回滚方式为关闭对应功能开关（`EMULATRX_ENABLE_WIZARD_LONGITUDINAL=0`、`EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA=0`），或在审阅前关闭 Draft PR 并撤回分支；不改变已存在运行工件。

本地验收包括专项测试、全仓 `unittest discover -s tests -v`、`scripts/test_no_secrets.py`、`git diff --check` 与冻结文件零差异。远程验收要求同一精确 HEAD 的 `validate`、`tte-foundation`、`arm64-image`、`service` 四项 GitHub Actions 作业全部成功。
