# `qitong/EmulatRx` 功能与核心 API 概览（Feature & API Overview）

- **当前施工基线（2026-12-28）**：`origin/main` 为 [`b50574c5`](https://github.com/qitong/EmulatRx/commit/b50574c5faaf9707734d1c50c21118829767331f)，已含 PR #41、PR #58–#61、PR #66（S4）与 PR #67（`T142-GAP-04` 发布契约）。本 Draft PR #70（Issue #64 / `T142-GAP-02`）融合上述已合入能力，仍未合入或部署。
- **离线自包含 HTML 版本**：同目录同步维护零外链中文离线概览页 [`docs/FEATURE_API_OVERVIEW.html`](FEATURE_API_OVERVIEW.html)。
- **定位说明**：大模型（DeepSeek / 阿里云百炼 DashScope / 标准 OpenAI 兼容接口，未挂载密钥时 100% 自动降级为本地确定性规则引擎）仅用于解析临床想法 PICO、解读严格脱敏的表级汇总画像（**铁律：绝不向外部模型发送任何一行患者记录、个体 ID 或非白名单原始分类值**）与候选目标 RCT 排序说明；底层五维 PICO-T 对齐硬上限、倾向加权门禁、竞争风险生存估计与 P1 双侧宽限期分臂 IPCW-CCW（`emulatrx_tte.ccw`，已于 `a9f98790` 合入 `main`）100% 由确定性 `emulatrx_tte` 引擎计算。

---

## 1. 仓库能力矩阵（历史基座与本 PR 增量）

| 归属与状态 | 模块 / 能力 | 核心交付物与功能边界 |
| --- | --- | --- |
| **`main` 已合入（`a9f98790`）** | `emulatrx_demo`（#1/#2/#3 → PR #4/#5/#6） | 零第三方依赖合成模板契约校验（`validate`）、固定种子虚拟病例生成（`demo`）与公开 `ClinicalTrials.gov` 12 键双 SHA-256 来源收据（`metadata`） |
| **`main` 已合入（`a9f98790`）** | `emulatrx_tte` 静态/地标竞争风险基座（#8/#9 → PR #10/#14） | 七要素方案校验（`emulatrx_tte.validate-protocol`）、合成竞争风险队列（`emulatrx_tte.synth`）、重叠加权/IPTW 门禁（`emulatrx_tte.diagnose`，退出码 `3` 阻断）、加权 Aalen–Johansen 双 CIF / Fine–Gray `sHR` / 原因特异 Cox `csHR` / `RR_CIF` E-value（`emulatrx_tte.estimate`、`emulatrx_tte.run-synthetic`）及 `skills/emulatrx-tte/SKILL.md` |
| **`main` 已合入（`a9f98790`）** | `emulatrx_tte.ccw` P1 双侧宽限期 CCW（#17 → PR #18） | `tte-ccw-v1` 协议校验（`validate-ccw`）、延迟启动合成队列与反事实真值（`synth-ccw`）、对称双侧克隆 + 分臂独立 IPCW（基线依从或 `X_tv` 逐期启动风险率乘积）+ 分位数感知截尾/截尾前极值门禁 + 患者主键聚类重拟合 Bootstrap + 中文 SVG 报告（`run-ccw-synthetic`），并将遗留缺陷函数 `emulation_utils.adjust_immortal_time_bias` 收口为 `RuntimeError` |
| **`main` 已合入（`a9f98790`）** | 私网合成预览容器基座（PR #13） | ARM64 确定性容器构建（`Dockerfile.preview`）、HTTP Basic 与 MCP Bearer 凭证隔离、非文本域合成表单与分页/打印报告基座 |
| **`main@004508de` 已合入** | 双入口五步单焦点工作台 + 五维 PICO-T 对齐门禁 + 双轨 TTE | 「自有脱敏队列 / 临床研究想法」双入口（含 4 套内置样表：心肾心衰、KEYNOTE-189 免疫肺癌、CAROLINA 糖尿病心血管、FLAURA EGFR 肺癌）、实时 `ClinicalTrials.gov` 检索 + 五维 PICO-T 对齐硬上限与 `422` 确认门禁、25 MB 流式上传保护、三层脱敏 LLM 辅助、会话一键物理擦除，以及 `user_cohort` 真项目 / `simulated_cohort` 无数据模拟预演全链路 Web + REST + CLI + MCP 支持 |
| **`main` 已合入（PR #40；Issue #30 / Item #180）** | 确定性中文《研究设计方案》导出 + MCP `render_tte_protocol_document` + 6 步引导 Skill | 双协议（`tte-protocol-v1` / `tte-ccw-v1`）零幻觉纯 Python 渲染 `protocol_document.md/.html`（含 CLI `render-protocol`、全运行管道及 `exit 3` 阻断包自动内置、`EMULATRX_ENABLE_PROTOCOL_DOC` 回滚开关、`ROW_LEVEL_DATA_PROHIBITED` 逐行记录硬拦截）、`#30` 第 6 阶段只读资源（`emulatrx://schemas/tte-benchmark-v1`、`emulatrx://guides/multiuser-upload-and-stages`）及 `skills/emulatrx-tte-guided/SKILL.md` |
| **`main` 已合入（PR #42；Item #192）** | 服务端纯合成硬锁（`EMULATRX_SYNTHETIC_INSTANCE_ONLY=1`）+ 启动零删盘 + `:8614` 旧卷隔离预检 | 外部队列上传/票据/MCP 文件与文本摄入/自由备注全入口 `403 SYNTHETIC_INSTANCE_ONLY`（CLI `exit 2`）零字节落盘、内置 4 套样表确定性全行 `SYN-*` 主键、启动 `cleanup(startup=True)` 零 `rmtree`/零 `unlink`、`/opt/emulatrx-preview` 路径/软链/污染卷启动硬拒入、`compose.synthetic-isolated.yaml` 与 `scripts/preflight_synthetic_isolated_preview.py` |
| **`main` 已合入（PR #53/#54）** | W3 纯合成双纵向向导与 S3 主结局错分 QBA/PBA | W3 经 REST 接入 L2/L3 官方纯合成样例；S3 提供 CLI、REST、MCP 聚合风险分析与 `EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA` 回滚开关。 |
| **`main` 已合入（PR #58）** | W4 纯合成 L4 LTMLE 对照与 S3 错分向导面板 | 第 3–5 步新增 L4 LTMLE 纯合成面板（`POST /api/v1/tte/wizard-longitudinal/ltmle/run-synthetic`）与第 5 步 S3 静态聚合抽屉（`POST /api/v1/tte/wizard-misclassification/run-synthetic`），复用独立回滚开关与纯合成硬拒绝边界。 |
| **`main` 已合入（PR #59）** | 纯合成性能预算、取消生命周期与 CI 四分片精确一次核验 | 新增 `POST /api/dual-runs/{run_id}/cancel` 取消与截至时间窗硬预算（`tests/test_tte_perf_budget.py`），以及 `scripts/tte_ci_shards.py`（`tte-inventory` + 4 分片 `tte-shard` + `tte-foundation` 零漏测/零重测核验）。 |
| **`main` 已合入（PR #60）** | 预设阴性对照短长风险窗（`NCO-TIME`）与可比性收据 | 已锁定 `run_id` 对标携带 NCO 时须显式提交时间列、`t0=0` 与 1–4 个风险时间窗，产出独立窗诊断与不可比徽章抑制，原全期/任一窗红灯保持最高优先级。 |
| **`main` 已合入（PR #61；`af61ab93`）** | 首次效应前方案锁版与确定性时间零点 SVG | 新增 `POST /api/v1/tte/designs/{preflight,freeze,run}` 与对应 3 个 MCP 工具（`diagnose_synthetic_design_preflight`、`freeze_synthetic_design`、`run_frozen_synthetic_design`），强制五项设计声明与人工确认后不可变锁版并渲染 `time_zero.svg`。 |
| **`main` 已合入（PR #66；`9c1dbed9`）** | S4 时间零点治疗暴露错分 QBA/PBA | 完全合成未加权四格频数、结局分层 Se/Sp 反解与 PBA 多项抽样；CLI、REST、MCP、只读 schema、独立开关及 S4 测试均沿用已合入契约。 |
| **`main` 已合入（PR #67；Issue #65 / `T142-GAP-04`）** | `:8614` 纯合成隔离发布闭环契约（代码契约） | ARM64 制品留存延长至 `14` 天；新增鉴权版本核证 `GET /api/version` 及 `GET /api/workbench/bootstrap` 的 `code_commit`/`tte_dependency_commit`（`/healthz` 严格零泄露，未注入时确定性返回 `"unknown"`）；`compose.synthetic-isolated.yaml` 移除隐式 `build:` 并固定 `pull_policy: never`；纯合成实例缺省 `EMULATRX_RUNS_DIR` 严格对齐 `/data/tte`；`scripts/preflight_synthetic_isolated_preview.py` 新增强制 `--current-sha` 与安全命令转义的 `rollback-preflight` 旧 SHA 回切预检及 compose/Dockerfile/preflight 默认路径一致性校验。**已合入 `main`，未部署。** |

---

## 2. 鉴权、密钥挂载与网络/数据隔离边界

1. **Web 界面与 REST API 鉴权**：
   - 采用 HTTP Basic 鉴权（`preview:<WEB_PASSWORD>`，由只读密钥文件 `EMULATRX_WEB_PASSWORD_FILE` 注入，部署规范对应 `EMULATRX_PREVIEW_USER` / `EMULATRX_PREVIEW_PASS`）与 `Origin`/`Host` 同源校验；`ymadmin` 私网部署仅监听 Tailscale 私网地址 `100.121.92.1:8602`（本机 SSH 隧道 `127.0.0.1:18602`），零公网暴露；仅 `/healthz` 为无状态存活探针。
2. **MCP 端点独立鉴权（`/mcp`）**：
   - 采用独立 `Authorization: Bearer <MCP_TOKEN>`（由 `EMULATRX_MCP_TOKEN_FILE` 注入，只绑定命名空间 `default`）。可选 `EMULATRX_MCP_USER_TOKENS_FILE`（UTF-8 JSON，建议 `0400`，例如 `/run/secrets/mcp_user_tokens.json`）把每位同事的令牌固定到 `/data/tte/users/<user>/`，形如 `{"zhangsan": "<token>", "lisi": "<token>"}`。键必须匹配 `^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$`（`users` 保留；`default` 仅在文件里显式出现时允许），令牌为 32–256 个可打印 ASCII、两两不同，且不得等于 Web 密码或共享 `MCP_TOKEN`。用户令牌文件存在时可以不设共享令牌文件，两者也可以同时提供。启动时用 `secrets.compare_digest` 比对全部令牌，命中后仍继续比完，避免提前返回。
   - 省略 `X-EmulatRx-User` 时进入令牌绑定的命名空间。头若出现，必须与该令牌一致，否则 `403 USER_NAMESPACE_MISMATCH`（例如 lisi 的令牌携带 `X-EmulatRx-User: zhangsan`）。共享 `MCP_TOKEN` 只能进入 `default`。共享 Web Basic（`preview:<WEB_PASSWORD>`）同样只能进入 `default`，不能读取、导出或删除任何命名用户目录。`/api/*` 与 `/runs/*` 接受对应用户的 Bearer 或 Web Basic；`/mcp` 只接受 Bearer。生产与预览容器不要打开默认关闭的 `EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER`。
3. **LLM 网关只读密钥与三层外发隐私红线**：
   - `emulatrx_tte/llm_assist.py` 按优先级读取只读挂载文件 `EMULATRX_LLM_API_KEY_FILE=/run/secrets/llm_api_key`（`0400`，容器非特权用户 `UID 10001`）> `EMULATRX_LLM_API_KEY` > `OPENAI_API_KEY`；未挂载密钥或网络异常时 100% 自动回退本地确定性规则引擎，任何接口与日志零密钥回显。
   - 外发载荷严格执行三层隔离（`system` 提示词 / `cohort_outbound_context` 白名单表头汇总与匿名 `CATEGORY_LEVEL_*` 占位符 / `public_reference_context` 公开试验元数据），经 `sanitize_profile_for_llm` 与 `assert_llm_payload_privacy_safe` 双重校验，**确保个体患者行记录与非白名单单元格值 0 外发**。
4. **会话级隔离存储与一键物理清除**：
   - 共享令牌或 Web Basic 未携带用户头时仍落在历史单用户目录 `sessions/<session_id>/` 与 `<runs>/<run_id>/`（`0700`）。用户令牌绑定的命名用户写入 `users/<user_namespace>/sessions/` 与 `users/<user_namespace>/runs/`，跨用户读取或删除返回 `SESSION_NOT_FOUND` / `RUN_NOT_FOUND`。用别人的令牌或共享 Web Basic 冒充该用户返回 `403 USER_NAMESPACE_MISMATCH`。
   - 调用 `DELETE /api/cohorts/{session_id}`（或 `DELETE /api/sessions/{session_id}`、MCP `delete_cohort_session`）只擦除**当前用户命名空间**内的会话与派生运行；`session_meta.json` 损坏时仍扫描该用户自己的 `status.json`。删除后再次读取返回 `404`。
   - 单次上传票据把 `user_namespace` 写进票据。`POST /api/sessions/upload-ticket/{ticket_id}` 不要求用户头，消费票据时仍写入签发者的目录。

---

## 3. 全量调用入口总表（Web 路由、REST API、CLI、Python SDK 与 MCP 工具）

| 入口层 | 具体路由 / 命令 / 函数 | 鉴权要求 | 核心输入 | 主要返回产物 |
| --- | --- | --- | --- | --- |
| **Web 页面** | `GET /`、`GET /protocol/new`、`POST /validate`、`POST /runs`、`GET /runs/{run_id}`、`GET /runs/{run_id}/report[?download=1]`、`GET /runs/{run_id}/artifacts/{name:path}` | HTTP Basic | 浏览器交互、五步单焦点双轨向导或合成教学表单 | 双轨五步工作台、五维 PICO-T 徽章卡片、Step-After CIF / Love Plot / 重叠图 HTML 报告与附件下载 |
| **健康探针** | `GET /healthz` | 免鉴权（仅存活状态） | 无 | `{"status": "ok", "service": "emulatrx-dualmode-tte-workbench", "synthetic_instance_only": false\|true, "startup_purge_disabled": true\|false}` |
| **REST · 初始化、版本核证与样表** | `GET /api/workbench/bootstrap`、`GET /api/version`（PR #67 新增，已合入 `main`）、`GET /api/samples/{sample_id}/download` | HTTP Basic 或绑定命名空间 Bearer（未鉴权 `401`） | `sample_id`（`cardiorenal_sglt2i`、`oncology_io_nsclc`、`t2dm_cv_carolina`、`nsclc_egfr_flaura`） | LLM 模式状态、4 套内置样表元数据/CSV 字节流、4 组临床想法预设，以及带鉴权保护的确定性 `code_commit` / `tte_dependency_commit` 版本核证字段（未注入时为 `"unknown"`；`/healthz` 严禁返回） |
| **REST · 会话上传与清除** | `POST /api/sessions/upload`、`POST /api/sessions/{id}/note`、`GET\|DELETE /api/cohorts/{id}`（同义路由 `/api/sessions/{id}`） | HTTP Basic | `multipart/form-data` CSV/TSV（≤25 MB，`64 KiB` 分块流式读取）或 JSON `sample_id` | `session_id`、脱敏 `CohortProfile`、领域线索 `interpretation`、`default_mapping`；`DELETE` 返回物理擦除文件与运行清单 |
| **REST · 想法与四维检索** | `POST /api/idea/parse`、`POST /api/rcts/search`、`POST /api/rcts/draft` | HTTP Basic | 中文临床想法或检索词、`condition` / `intervention` / `comparator` / `outcome`（自动持久化至会话并在 Step 2→3→4 传递）、`session_id`、可选确认标记 | 结构化 PICO、带 `dimension_audit` 四维胶囊与硬上限评分的候选 RCT 列表、对齐后的映射/七要素方案草稿 |
| **REST · 双轨异步运行与设计锁版** | `POST /api/dual-runs`、`POST /api/v1/projects/user-cohort/runs`、`POST /api/v1/projects/simulated/runs`、`GET /api/dual-runs/{run_id}`、`POST /api/dual-runs/{run_id}/cancel`（PR #59）、`POST /api/v1/tte/designs/{preflight,freeze,run}`（PR #61） | HTTP Basic 或绑定命名空间 Bearer | `session_id` + `mapping`（或 `pico` + `sim_config`）+ `target_rct` + 可选覆写与偏离确认标记；或设计锁版 `design_id` + `protocol` + 五项 `design_declarations` | `202 Accepted`（`run_id`、`status_url`、`report_url`），完成后返回诊断、双 CIF、五量并列表、恢复对比表与渲染 HTML；支持合成任务取消及首次效应前不可变锁版与 `time_zero.svg` |
| **MCP 工具集** | `POST /mcp` 与 `python -m emulatrx_tte mcp-serve`（stdio）共用 28 个规范工具：`parse_research_idea`、`ingest_cohort_session`、`delete_cohort_session`、`search_target_rcts`、`audit_target_rct_alignment`、`draft_tte_protocol`、`render_tte_protocol_document`、`validate_tte_protocol`、`validate_ccw_protocol`、`diagnose_tte_feasibility`、`diagnose_synthetic_design_preflight`、`freeze_synthetic_design`、`run_frozen_synthetic_design`、`run_static_or_landmark_tte`、`run_grace_period_ccw`、`run_sequential_target_trials`、`run_gformula_synthetic`、`run_ltmle_synthetic`、`run_outcome_misclassification_qba`、`run_exposure_misclassification_qba`、`cancel_synthetic_run`、`get_tte_run_status`、`get_tte_artifact_manifest`、`acknowledge_tte_handback`、`get_tte_result_summary`、`analyze_prespecified_subgroup_hte`、`export_tte_artifact`。原第 23 个工具 `benchmark_rct_and_negative_control` 的执行受 `EMULATRX_ENABLE_BENCHMARKING` 开关控制。兼容别名：`profile_cohort_session`、`start_user_cohort_tte`、`start_simulated_rct_tte`、`start_synthetic_tte`、`get_tte_run`、`read_tte_artifact`。只读资源（11 项）：`emulatrx://schemas/tte-protocol-v1`、`emulatrx://schemas/tte-ccw-v1`、`emulatrx://schemas/tte-benchmark-v1`、`emulatrx://schemas/tte-sequential-v1`、`emulatrx://schemas/tte-gformula-v1`、`emulatrx://schemas/tte-ltmle-v1`、`emulatrx://schemas/tte-misclassification-v1`、`emulatrx://schemas/tte-exposure-misclassification-v1`、`emulatrx://samples/catalog`、`emulatrx://guide/error-and-gate-codes`、`emulatrx://guides/multiuser-upload-and-stages` | `Bearer <MCP_TOKEN>`（HTTP）；stdio 为本地进程 | JSON-RPC `tools/list` / `tools/call` / `resources/list` / `resources/read` | `render_tte_protocol_document` 输出确定性中文方案；`get_tte_artifact_manifest` 与 `acknowledge_tte_handback` 支持可核验回传；门禁通过时 `get_tte_result_summary` 返回三阶证据梯队，阻断时省略点估计但保留方案书 |
| **确定性 CLI & SDK** | `python -m emulatrx_tte validate-protocol \| render-protocol \| export-clinical-summary \| export-executive-dossier \| synth \| diagnose \| estimate \| run-synthetic \| run-simulated \| run-user-cohort \| validate-ccw \| synth-ccw \| run-ccw-synthetic \| mcp-serve \| benchmark-rct`；`python -m emulatrx_demo validate \| demo \| metadata` | 本地进程（零网络/零密钥，`metadata` 与显式 `allow_live` 除外） | 协议 JSON / 脱敏队列 CSV + 映射 JSON / `--run-dir` / `--seed` / `--out <new_dir_or_html>`；`benchmark-rct` 接受 `--synthetic-demo` 或 TTE/对齐 JSON 与 `NCT` | 原子发布的规范化协议、`protocol_document.md`、`protocol_document.html`、一页式合并离线中文临床总报告 `clinician_executive_dossier.html`、纳排瀑布、平衡诊断、CIF 曲线、`estimates.json`、`benchmark_report.json`、`benchmark_report.html` 与 SHA-256 `run_manifest.json` |
| **REST · 公开结果对标** | `POST /api/v1/tte/benchmark` | HTTP Basic；`EMULATRX_ENABLE_BENCHMARKING=0` 时 `503` | `run_id` 或 `tte_result` + `alignment_audit` + `nct_id`，可选 `negative_control_outcome_col` 与带引用的 `curated_published_summary`；拒绝个体行记录 | 研究层面对标报告。`ipd_used=false`。数值接近不是因果或疗效证据 |

---

## 4. 显式 Fail-Closed 错误码与退出码边界

| 层级 | 状态码 / 退出码 | 稳定错误码（Error Code） | 触发条件与强制阻断行为 |
| --- | --- | --- | --- |
| **CLI / 统计引擎** | 退出码 `0` | — | 协议契约与全部统计门禁通过，同级临时目录写齐全部产物与 `run_manifest.json` 后原子重命名发布 |
| **CLI / 统计引擎** | 退出码 `2` | `INVALID_JSON`、`MISSING_TIME_ZERO`、`POST_TIME_ZERO_ELIGIBILITY`、`POST_LANDMARK_COVARIATE_LEAK`、`NON_SYNTHETIC_COHORT_REJECTED`、`UNSUPPORTED_EVALUE_MEASURE`、`MISSING_USER_COHORT_INGEST_MANIFEST`、`OUTPUT_EXISTS` 等 | 协议结构/时间零点穿越/非 `SYN-*` 合成主键/目标目录已存在等契约违例：**立即终止且不发布任何目标目录** |
| **CLI / 统计引擎** | 退出码 `3` | `POSITIVITY_VIOLATION`、`ESS_RATIO_BELOW_MIN`、`SMD_EXCEEDS_MAX`、`ZERO_RISK_SET`、CCW `UNCENSORED_BELOW_MIN` / `PRE_TRUNCATION_WEIGHT_EXCEEDED` / `EXCESSIVE_WEIGHT_TRUNCATION` / `MAX_WEIGHT_EXCEEDED` / `POST_GRACE_SMD_EXCEEDS_MAX`、`UPSTREAM_GATE_NOT_PASSED` | 统计正值性、有效样本量、残余失衡或截尾前极值违背方案门禁：**仅发布中文设计方案书（`protocol_document.md/.html`）与诊断流失证据包，100% 拒绝产出加权生存点估计（`estimates.json` / `ccw_estimates.json`）** |
| **方案与总报告守卫** | CLI `2` / MCP Error / HTTP `503` | `ROW_LEVEL_DATA_PROHIBITED`、`PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED`、`CONFLICTING_TARGET_RCT_IDS`、`UNVERIFIABLE_TARGET_RCT`、`PROTOCOL_DOC_FEATURE_DISABLED`、`EXECUTIVE_DOSSIER_FEATURE_DISABLED` | 方案书与一页式临床总报告渲染全量扫描嵌套字段，检出逐行记录、超出复杂度上限、多处 `nct_id` 冲突、目标 RCT 无法经权威目录核验，或通过 `EMULATRX_ENABLE_PROTOCOL_DOC=0` / `EMULATRX_ENABLE_EXECUTIVE_DOSSIER=0` 关闭接口时立即失败关闭 |
| **HTTP / MCP 服务** | `401`（及 `403` 主机保护） | `authentication required` | 未携带凭证、密码/Token 错误，或用 Web Basic 访问 `/mcp`、用 MCP Bearer 访问未开放 Bearer 的页面路由时立即拦截 |
| **HTTP / MCP 服务** | `403` | `SYNTHETIC_INSTANCE_ONLY`（及 `INVALID_HOST_HEADER`） | `EMULATRX_SYNTHETIC_INSTANCE_ONLY=1` 激活时，拒绝任何外部 CSV/TSV/`.xlsx` 上传、上传票据签发与消费、MCP `file_path`/`csv_text`/`csv_base64` 摄入、自由文本会话备注、未校验的非 `SYN-*` 会话/运行及伪造 `tte.medinc.cn`/`:8600`/`:8602` `Host` 头，确保 **0 字节外部队列落盘**（CLI 对应退出码 `2`） |
| **HTTP / MCP 服务** | `403` | `USER_NAMESPACE_MISMATCH` | 令牌或 Web Basic 绑定的命名空间与 `X-EmulatRx-User` 不一致。共享 `MCP_TOKEN` 与共享 Web Basic 只能进入 `default`；lisi 的令牌不能读取 zhangsan 的目录 |
| **HTTP / MCP 服务** | `404` | `SESSION_NOT_FOUND` / `RUN_NOT_FOUND` / `ARTIFACT_NOT_FOUND` | 访问未知、过期或已通过一键物理清除擦除的会话、派生运行及产物路径时返回 `404` |
| **HTTP / MCP 服务** | `413` | `COHORT_FILE_TOO_LARGE` | 上传请求头或 `64 KiB` 流式分块读取累计超过 `25 MB` 上限时立即中断读取并清理缓冲 |
| **HTTP / MCP 服务** | `400` | `PRIVACY_VIOLATION_BLOCKED`、`ORIGIN_MISMATCH`、`INVALID_MAPPING` 等 | 发送前隐私拦截器检出个体 ID/敏感词泄漏风险、跨源请求或非法字段参数时阻断请求 |
| **HTTP / MCP 服务** | `422` | `ARM_MISMATCH_CONFIRMATION_REQUIRED` | 目标 RCT 双臂与研究干预/对照不一致（如 `NCT06642272` 同类互比、缺联合背景药、单臂/`0` 分组或匿名 `0/1` 队列未声明通用名）且未传 `confirm_arm_mismatch=true` |
| **HTTP / MCP 服务** | `422` | `PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED` | 双臂药物虽匹配但四维 PICO-T 任一维度偏离——健康受试者/药代试验（如 `NCT00842556` 上限 `0.20`）、缺失核心合并症如心衰（上限 `0.55`，含 `Exclusion Criteria` 陷阱拦截）、主要终点为血酮/HbA1c 等短期替代指标（如 `NCT03959501` 上限 `0.48`）或随访窗过短——且未传 `confirm_protocol_mismatch=true` |
| **HTTP / MCP 服务** | `400` | `INVALID_USER_NAMESPACE` | `X-EmulatRx-User` / `X-WorkBuddy-User` 含路径片段、空白、控制字符或超过 63 字符；头重复或两个别名冲突；头已出现但值为空（含 HTTP/1.1 剥掉可选空白后的空字节）。头完全省略才使用令牌绑定的命名空间 |
| **HTTP / MCP 服务** | `429` | `BUSY` | 执行池 `EMULATRX_MAX_CONCURRENT_RUNS`（默认 `8`，范围 1–32）在 `EMULATRX_SLOT_WAIT_SECONDS`（默认 `60`）内仍无空闲槽位时拒绝。`run_static_or_landmark_tte` 与 `run_grace_period_ccw` 共用该池 |
| **对标 / 阴性对照** | CLI `0` 或 `2`；HTTP `400` / `404` / `503` | `BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION`、`BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH`、`BENCHMARK_BLOCKED_UPSTREAM_DIAGNOSTIC_FAILED`、`BENCHMARK_SCALE_MISMATCH`、`NEGATIVE_CONTROL_BIAS_DETECTED`、`BENCHMARKING_FEATURE_DISABLED`、`IPD_NOT_ACCEPTED`、`RUN_NOT_FOUND` | 无公开 `resultsSection`、方案/终点未对齐、上游门禁未过、效应尺度不一致、阴性对照显著偏离，或功能开关关闭。`POST /api/v1/tte/benchmark` 与 MCP `benchmark_rct_and_negative_control` 只在调用者绑定的 `user_namespace` 内解析 `run_id` 及阴性对照权重；跨用户返回 `404` / `RUN_NOT_FOUND`。任何数值接近都保持 `numerical_proximity_proves_causality=false` 与 `clinical_efficacy_claim_prohibited=true`。详见 [`docs/tte-benchmark-v1.md`](tte-benchmark-v1.md) |

---

## 5. 自动化测试矩阵、执行命令与覆盖边界（White-Box Oracle & Black-Box CI Matrix）

所有 GitHub Actions 工作流在 `pull_request` 与 `push: branches: [main]` 双事件下自动触发，全仓本地一键发现命令为：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_*.py' -v
```

| CI 作业（工作流文件） | 精确执行命令 | 测试性质与核心验证内容 |
| --- | --- | --- |
| **`validate`**<br>(`.github/workflows/synthetic-contract.yml`) | `python -m unittest discover -s tests -p 'test_demo_contract.py' -v`<br>`python -m unittest discover -s tests -p 'test_synthetic_demo.py' -v`<br>`python -m unittest discover -s tests -p 'test_public_metadata.py' -v` | **标准库契约与公开来源收据套件（26 项：`test_demo_contract.py` 11 + `test_synthetic_demo.py` 7 + `test_public_metadata.py` 8）**：零第三方依赖验证固定五字段模板契约、原子防覆写、逐字节确定性及 `ClinicalTrials.gov` 模拟 HTTP 12 键收据边界 |
| **`tte-foundation`**<br>(`.github/workflows/synthetic-contract.yml`) | `scripts/tte_ci_shards.py inventory` → 4 路矩阵 `tte-shard[0..3]` → `scripts/tte_ci_shards.py verify`（覆盖 `test_tte_*.py`、`test_subgroup_hte.py`、`test_outcome_misclassification_qba.py`、`test_exposure_misclassification_qba.py`、`test_contract_alignment_1221.py`、`test_wizard_w4.py`、`test_nco_time_windows.py`；含 PR #59 `test_tte_perf_budget.py` 与PR #67 `test_tte_release_kit_gap04.py`） | **科学计算与纯合成契约四分片精确一次校验**：包含 L2/L3/L4/S3/S4/W4/NCO-TIME/性能取消预算，以及已合入 PR #67 的 `:8614` 发布契约静态与单测核验。 |
| **`service`**<br>(`.github/workflows/preview-service.yml`) | `test_subgroup_hte.py`、`test_preview_service.py`、`test_dualmode_workbench.py`、`test_wizard_ccw*.py`、`test_wizard_longitudinal.py`、`test_wizard_w4.py`、`test_design_freeze.py`、`test_mcp_agent_suite.py`、`test_tte_benchmarking.py`、`test_tte_gformula.py`、`test_tte_ltmle.py`、`test_tte_sequential_trials.py`、`test_outcome_misclassification_qba.py`、`test_exposure_misclassification_qba.py`、`test_contract_alignment_1221.py`、`test_wizard_benchmark_drawer.py`、`test_nco_time_windows.py`、`test_mcp_multiuser_concurrency.py`、`test_mcp_handback_scope_a.py`、`test_protocol_doc_and_guided_mcp.py`、`test_synthetic_instance_hardlock.py`、`test_tte_release_kit_gap04.py`（PR #67 新增）、`test_executive_dossier.py`、`test_tipping_point_contour.py`（均 `unittest discover -s tests -p ... -v`） | Web/REST/MCP 入口、开关、W3/W4/S4/NCO-TIME/Design-Freeze、纯合成硬锁与已合入 PR #67 发布契约全量回归。 |
| **`arm64-image`**<br>(`.github/workflows/preview-service.yml`) | ARM64 构建（注入 `--build-arg CODE_COMMIT` 与 `TTE_DEPENDENCY_COMMIT`）；容器内 `run-synthetic`、`run-ccw-synthetic`、`synth-sequential` / `run-sequential`、`validate-misclassification-protocol` / `run-misclassification-qba`、`validate-exposure-misclassification-protocol` / `run-exposure-misclassification-qba`；真实容器 HTTP/MCP 黑盒；制品 `emulatrx-preview-arm64` 留存 `retention-days: 14`（PR #67 调整） | 验证镜像架构与精确提交、`/healthz` 零提交泄露、鉴权 `GET /api/version` 与 `GET /api/workbench/bootstrap` 返回精确 `COMMIT_SHA`、28 个规范 MCP 工具与 11 项资源、鉴权隔离、合成样例及纯合成硬锁。 |

`service` 作业还逐项执行 `test_subgroup_hte.py`、`test_wizard_longitudinal.py`（W3）、`test_tte_sequential_trials.py`（L2）、`test_tte_gformula.py`（L3）、`test_tte_ltmle.py`（L4）、`test_outcome_misclassification_qba.py`（S3）、`test_contract_alignment_1221.py`，并保留 `test_tipping_point_contour.py`、`test_wizard_benchmark_drawer.py` 等现行入口测试；其精确矩阵以 `.github/workflows/preview-service.yml` 为准。`validate` 只运行三个标准库合成模板与公开元数据套件。

- **CI 隔离原则与线上最小实机边界**：
  - CI 100% 使用确定性合成队列（`SYN-*` 或固定种子医院/肿瘤表头合成样表）、公开注册试验 `NCT*` 静态 JSON 夹具与本地 `127.0.0.1` 回环模拟大模型网关，**绝不依赖外网稳定性、绝不在 CI 存放真实大模型 API Key、绝不触碰任何真实患者个体数据（IPD）**。
  - `ymadmin` 私网部署保留最小实机冒烟核验收据：核对精确 OCI 镜像摘要、`127.0.0.1:18602/healthz`（及关联服务端口）存活、`/run/secrets/llm_api_key` 只读挂载权限（`0400`）与一键镜像回滚命令。

---

## 6. 主要 Branch 与关键 PR / Issue 状态（`2026-12-28`）

| Git 分支 / 追踪项 | 基线 / 范围 | 状态 |
| --- | --- | --- |
| `main` | `b50574c5faaf9707734d1c50c21118829767331f`；已含 L2/L3/L4/W3/W4/S3/S4、SYN-PERF、NCO-TIME、首次效应前设计锁版 T0 图、中文方案导出与纯合成硬锁 | **已合入基线** |
| `qitong/emulatrx-mcp-handback-a` | PR #41（`155f40c`，2026-12-09）：完整回传范围 A 与可核验工件清单/ACK 契约 | 已合入 `main`（代码已合入基线；共享主机部署与留存策略由独立治理审批） |
| `qitong/emulatrx-w4-ltmle-s3-wizard` | PR #58（`963a2310`）：W4 LTMLE 与 S3 纯合成向导面板 | 已合入 `main` |
| `qitong/emulatrx-perf-bootstrap-budget` | PR #59（`158fb0e8`）：CI 四分片精确一次校验、Bootstrap 预算与纯合成取消 | 已合入 `main` |
| `qitong/emulatrx-nco-time` | PR #60（`8ccb5554`）：预设 NCO 风险时间窗收据与可比性门禁 | 已合入 `main` |
| `qitong/emulatrx-design-freeze-t0` | PR #61（`af61ab93`）：首次效应前方案锁版与确定性时间零点 SVG | 已合入 `main` |
| `qitong/emulatrx-t148-gap04-release-kit`（PR #67 / Issue #65 / `T142-GAP-04`） | `:8614` 发布闭环排雷（14 天 ARM64 制品留存、鉴权版本核证、无隐式 `build:` compose、旧 SHA 回切预检与文档同步） | **已合入 `main`，未部署** |
| Issue #62（`EMX-FIX-20261228-P0-1`） | 序贯目标试验删失加权偏移与 NCO 时间窗告警覆写修复 | **在途未合入（待 PR 审阅合并）** |
| Issue #63（`EMX-FIX-20261228-P0-2`） | 票据上传流式大小上限、中文 PII 硬阻断与 CI 全量测试防漏护栏 | **在途未合入（待 PR 审阅合并）** |
| Issue #64（`T142-GAP-02`） | 纵向与错分敏感性纯合成任务纳入统一并发槽位与三端取消生命周期 | **在途未合入（待 PR 审阅合并）** |

`v1-codebase.ipynb`、`environment.yml` 与 `emulatrx_tte/ccw.py` 数学公式保持冻结；不触碰冻结保全中的 `ymadmin` 私网预览实例。
---

## 7. 五步可视化向导与秒级预检（Issue #19）

工作台 `GET /` 与 `GET /dual` 使用同一单焦点五步向导，一次只展开当前步：

1. **选择起点与队列**：脱敏 CSV/TSV 或 CAROLINA / FLAURA 样表，或两行研究想法。
2. **锁定对标 RCT**：候选卡片上的五维 PICO-T 信号；双臂或方案偏离仍须显式确认。
3. **时间轴与角色映射**：基线窗、t₀、地标窗与随访窗，以及治疗、时间、终点、协变量槽位。
4. **秒级均衡预检**：`POST /api/v1/tte/diagnose-preflight` 返回纳排漏斗、加权前/后 `|SMD|` 与 `gate_passed`，不跑生存 bootstrap。
5. **三阶去偏结果看板与目标 RCT 对标/阴性对照体检抽屉（Issue #28 / EmulatRx-W2）**：粗分析 → 1:1 PSM / sIPTW → 完整 TTE，展示 `what_tte_controlled_beyond_psm`；静态/地标运行产出 `run_id` 后同屏挂载可折叠的「目标 RCT 公开结果对标与阴性对照体检抽屉」（`emulatrx_preview/wizard_benchmark_ui.js` + `emulatrx_preview/wizard_benchmark.py`，直接复用 `POST /api/v1/tte/benchmark`）：
   - **回滚开关与适用域**：`GET /api/workbench/bootstrap` 注入 `benchmarking_enabled`（读取 `EMULATRX_ENABLE_BENCHMARKING`，默认开启）；设为 `0/false/off/no` 时首页 HTML 与 bootstrap 彻底隐藏对标抽屉，接口返回 `503 BENCHMARKING_FEATURE_DISABLED`。合成宽限期 CCW 模式（`grace_period_ccw`）隐藏主抽屉并提示仅适用于绑定目标 `NCT` 的静态/地标运行，严禁跨模式串用 `run_id`。
   - **输入控件、严格二元 NCO 门禁、持久化角色强锁定与诚实失败关闭**：自动带入第 2 步锁定的 `NCT########`；阴性对照结局列（NCO）下拉选择器**严格剔除**主治疗列、主生存时间列、主结局事件列、主体 ID 列、本次运行已选入 PS 加权模型的全部基线协变量（含独热编码源列）以及所有非二元 `{0,1}` 列，并对普通非 `nco_*` 二元候选列明确提示「仅限方案预指定、与主结局共享潜在未测混杂且不受研究治疗因果影响的二元结局变量，禁止拿普通基线特征事后充当阴性对照」（服务端对重叠列硬拦截返回 `400 NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE`；携带 `run_id` 时严格白名单构造下游入参并从持久化加权产物强锁定规范治疗/结局/权重列，对请求体传入 `treatment_col`/`weight_col`/`weights`/`outcome_col`/`time_col`/`id_col`/`weighted_cohort` 等任何角色覆盖键硬拦截返回 `400 RUN_ROLE_OVERRIDE_PROHIBITED`；同租户显式传入与 `run_id` 不匹配的 `session_id` 返回 `400 RUN_SESSION_MISMATCH`，跨租户仍保持 `404` 零存在性泄露；REST 边界对顶层及任意嵌套 `rows`/`data_rows`/`patients`/`ipd`/`records` 等个体行容器执行全量迭代扫描并返回 `400 IPD_NOT_ACCEPTED`）。内置干净 CAROLINA 样表 `t2dm_cv_carolina` 附带满足零治疗因果效应的干净二元列 `nco_clean_dental_visit`，新增纯合成 `SYN-*` 阳性对照样表 `t2dm_cv_carolina_hidden_u` 按严格拓扑因果顺序生成前驱未测衰弱因子 $U$（$U \to T, U \to Y, U \to \text{NCO}$ 且 `NCO(do(T=1)) === NCO(do(T=0))`），均兼容 PR #42 `SYN-*` 硬锁。当目标 `NCT` 无公开 `resultsSection` 且未提供发表汇总时，诚实展示「该注册试验无公开结构化结果摘要，不可直接对标」（0 一致性徽章），并引导展开附必填期刊/DOI/PMID 出处（`source_citation`）的 `curated_published_summary` 折叠表单（全程 `ipd_used=false`）。
   - **三大卡片与 NCO 联动熔断硬规则**：卡片 A 展示 `NCT`、来源模式、文献出处、`SHA-256` 来源收据、`ipd_used: false` 与常驻免责声明「生态级外部参照探索（`ipd_used=false`）：研究层面数值接近目标 RCT 绝不证明无未测混杂、因果有效性或监管等效」；卡片 B 渲染共同基线特征 `|SMD_approx|` 水平偏移条与 RCT-DUPLICATE 三项对标指标（显著性方向一致性、95% 预测区间/目标 CI 落入性、标准化差异 `Z_diff`）；卡片 C 展示 NCO 加权效应、95% CI、`p` 值与红/黄/绿风险灯号——**一旦阴性对照检出残余混杂（`residual_confounding_alert=true` / `NEGATIVE_CONTROL_BIAS_DETECTED`），立即亮起红色残余混杂告警横幅，并将卡片 B 上的“一致性”徽章强制置灰为「因阴性对照检出残余混杂，一致性徽章已失效置灰」**。
   - **跨步导航与重跑竞态丢弃及安全防护**：前端维护单调递增 `benchmarkReqSeq`（含 `AbortController`）并与 `goStep(1..4)`、`invalidateDownstream` 及 `pollDualRun` 联动——只要离开第 5 步返回第 1–4 步、切换模式、更换队列/RCT、修改时间窗/协变量或重跑新 `run_id`，立即递增序号并 `abort()` 在途请求、清空旧 DOM，且在响应落盘前同时校验 `currentStep === 5` 与当前激活 `run_id`，100% 丢弃晚到的旧请求响应；精准承接 `BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH`、`BENCHMARK_BLOCKED_UPSTREAM_DIAGNOSTIC_FAILED`、`BENCHMARK_SCALE_MISMATCH`、`NEGATIVE_CONTROL_OVERLAPS_MODEL_COVARIATE`、`RUN_ROLE_OVERRIDE_PROHIBITED`、`RUN_SESSION_MISMATCH`、`IPD_NOT_ACCEPTED` 结构化中文阻断说明；所有动态字段经 `escHtml` 转义，外链经 `safeRecordHref` 仅放行 `http(s)://`。回归测试：`tests/test_wizard_benchmark_drawer.py`，设计规范见 `docs/EmulatRx-W2-Wizard-Benchmark-Drawer-PRD-2026-12-09.md`。

`diagnose-preflight` 与 `POST /api/v1/tte/run`（以及 `POST /api/v1/projects/user-cohort/runs`、`POST /api/v1/projects/simulated/runs`）使用同一套 `verify_and_enrich_target_rct` 门禁。未确认的双臂偏离返回 `422 ARM_MISMATCH_CONFIRMATION_REQUIRED`，未确认的 PICO-T 偏离返回 `422 PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED`。`gate_passed=false` 时界面不放行最终估计。第 3 步的 `landmark_time` 与 `horizon` 会进入预检和正式运行：负的地标、非正的随访时点、非有限数，或 `landmark_time >= min(horizons)` 返回 `400 INVALID_TIMELINE_WINDOW`。未知会话在 `POST /api/v1/tte/diagnose-preflight` 上返回 `404 SESSION_NOT_FOUND`。预检通过 `get_session` 只解析当前用户命名空间里的会话。

鉴权、`Content-Security-Policy`、`X-Content-Type-Options: nosniff` 保持不变。`record_url` 只允许 `http://` 与 `https://` 两种方案（服务端 `safe_record_href`、浏览器 `safeRecordHref`）；`javascript:`、`data:` 等其他方案改为 `#`。

---

## 8. WorkBuddy 多用户 MCP（`X-EmulatRx-User`、并发池、`.xlsx`）

完整接入说明见 [`docs/WORKBUDDY_MCP_SETUP.html`](WORKBUDDY_MCP_SETUP.html)。

| 机制 | 行为 |
| --- | --- |
| 用户令牌 | `EMULATRX_MCP_USER_TOKENS_FILE` 的 JSON（`{"zhangsan": "<token>", "lisi": "<token>"}`）把 Bearer 绑定到 `/data/tte/users/<user>/`。省略用户头即进入该命名空间。可选 `X-EmulatRx-User: zhangsan` 必须与令牌一致，冒充他人为 `403 USER_NAMESPACE_MISMATCH`。共享 `MCP_TOKEN` 与 Web Basic 只能进入 `default`。显式空头或纯空白头为 `400 INVALID_USER_NAMESPACE` |
| 用户头 | 已认证请求读取 `X-EmulatRx-User`；该头缺失时才接受 `X-WorkBuddy-User`。正则 `^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$`，拒绝 `.` / `..` 路径段、重复头和空字节。头完全省略才沿用凭证绑定的命名空间 |
| 物理目录 | `default` 保持 `<runs>/sessions` 与 `<runs>/<run_id>`。命名用户使用 `<runs>/users/<user_namespace>/{sessions,runs}`，目录模式 `0700`，解析后必须仍在 runs 根目录内 |
| 上传票据 | `issue_upload_ticket` 把 `user_namespace` 写入票据。无头 `curl -F file=@cohort.xlsx` 仍落到签发者目录 |
| 并发 | `EMULATRX_MAX_CONCURRENT_RUNS` 默认 `8`；`EMULATRX_SLOT_WAIT_SECONDS` 默认 `60`。每用户会话上限 60、运行上限 100，互不挤占 |
| 表格 | `requirements-preview.txt` 固定 `openpyxl==3.1.5`。`.xlsx` 与 CSV/TSV 走同一 `ingest_cohort_session` → `run_static_or_landmark_tte` → `get_tte_result_summary` 路径，并写出 `dualmode_report.html` |
| 对标隔离 | `POST /api/v1/tte/benchmark` 与 MCP `benchmark_rct_and_negative_control` 通过 `runner.get(run_id)` 读取运行；阴性对照权重走同一命名空间的运行目录。lisi 不能对标 zhangsan 的 `run_id`，得到 `RUN_NOT_FOUND` / `404` |
| stdio | `python -m emulatrx_tte mcp-serve --user-namespace <slug>`，也可用环境变量 `EMULATRX_DEFAULT_USER_NAMESPACE` |

## EmulatRx-E1：五步向导合成宽限期 CCW 总体实验台（Issue #27，已合入 main）

本节描述 `origin/main@004508de` 之上的 `qitong/emulatrx-e1-wizard-ccw` 扩展。五步向导仅在 `simulated_cohort` 中提供 `synthetic_only` 纯合成入口；第 3 步配置宽限期 `[0,g]`、期别步长、随访终点、固定种子与零效应/保护效应预设，第 4 步显示双克隆删失人数、分臂稳定化 IPCW 权重和门禁，第 5 步在门禁通过时显示朴素 vs 双侧 CCW CIF SVG 与粗分析 → 1:1 PSM → CCW 三阶对比。所有结果均为 `SYN-*` 教学数据，非真实患者数据、非临床疗效证据。单主体双克隆路径见下一节 `EmulatRx-E2`。

| 入口 / 开关 | 输入与行为 | 返回 / 拦截 |
| --- | --- | --- |
| `POST /api/v1/tte/ccw/run-synthetic` | Web Basic 或命名空间绑定 Bearer；JSON 可含 `source_mode=synthetic_only`、`scenario=null_effect\|protective_effect`、`grace_period_days`（默认 60）、`period_length_days`（默认 10）、`max_followup_days`（默认 180）、`evaluation_horizons_days`、`cases`（300–3000，默认 1800）、`bootstrap_iterations`（10–200，默认 40）、`seed`（默认 20261130）及 `diagnostic_gates`。复用已审计 `run_ccw_synthetic_pipeline()`；不改动 CCW 数学公式。 | HTTP 200：`run_id`、`gate_status`、`attrition`、`diagnostics`；门禁通过时附 `ccw_estimates`、`clinical_comparison_ladder`、`curves` 与报告链接。 |
| `EMULATRX_ENABLE_WIZARD_CCW` | 默认开启；设为 `0`、`false`、`off` 或 `no` 时隐藏页面入口，并在 `/api/workbench/bootstrap` 返回 `wizard_ccw_enabled=false`。 | 端点 HTTP 503 `WIZARD_CCW_FEATURE_DISABLED`。 |
| 合成与时间窗门禁 | 拒绝 `user_cohort` 会话、上传行或非 `SYN-*` 标识；校验 `0<g<H`、正期别步长与各时点整除关系。 | HTTP 400 `SYNTHETIC_ONLY_VIOLATION`、`INVALID_TIMELINE_WINDOW`；样本/种子超限为 `INVALID_SIMULATION_BOUNDS`。 |
| 诊断失败关闭 | `exit_code=3`，包括 `PRE_TRUNCATION_WEIGHT_EXCEEDED`、`ESS_RATIO_BELOW_MIN`、`UNCENSORED_BELOW_MIN`、`POST_GRACE_SMD_EXCEEDS_MAX`。 | 仍返回删失人数、权重及失败原因；`ccw_estimates`、`clinical_comparison_ladder`、`curves` 全部为 `null`，页面强制红灯阻断。 |

独立回归：`tests/test_wizard_ccw.py`（2 个完全合成正例、4 个反例），由 `Synthetic preview service` 工作流执行；`Synthetic template contract` 保持原有 CCW 数学回归。详细设计见 [EmulatRx-E PRD](EmulatRx-E-Wizard-CCW-PRD-2026-11-30.md) 与 [Feature List](EmulatRx-E-Feature-List-2026-11-30.md)。

## EmulatRx-E2：单个 `SYN-*` 双克隆路径时间轴（Issue #27 剩余范围）

只在 `simulated_cohort` 的合成宽限期 CCW 运行上提供只读单主体视图。轨迹来自该次运行落盘后再次调用 `clone_and_censor()` 的克隆行；门禁通过时才附带同一次协议上的分臂期别 IPCW 权重。`emulatrx_tte/ccw.py` 的估计量公式不改。响应始终带 `synthetic_only: true`、`non_counterfactual_notice` 与 `effect_estimates_omitted: true`。声明原文是：「synthetic_only 纯合成教学演示：单主体克隆时间轴仅用于解释 CCW 的对称克隆与人工删失计算机制，绝不输出个体反事实效果（ITE）、个体生存预测或临床治疗建议」。

| 入口 / 开关 | 输入与行为 | 返回 / 拦截 |
| --- | --- | --- |
| `GET /api/v1/tte/ccw/{run_id}/subjects` | 当前用户命名空间内的 `grace_period_ccw` + `synthetic_only` 运行。可选查询 `protocol_sha256` 必须与 `run_manifest.json` 一致。 | HTTP 200：四类命运原型（早期事件、宽限期内启动、宽限期末未启动、行政右删失）、`gate_status` 与防误读声明。不含效应点估计。 |
| `GET /api/v1/tte/ccw/{run_id}/subjects/{subject_id}` | `subject_id` 必须匹配 `^SYN-[0-9]{6,}$`。别名：`GET /api/v1/tte/ccw/runs/{run_id}/subject-trajectories?subject_id=`。 | HTTP 200：`initiation_day`、`duration_day`、`event_code` 与双克隆的 `T_clone`、`event_clone`、`artificial_censored`、`censor_period`、`last_uncensored_period`。门禁通过时可含 `stabilized_ipcw`，并标注「仅反映计算权重，非个体疗效」。 |
| `EMULATRX_ENABLE_WIZARD_CCW=0` | 与总体实验台同一回滚开关。 | 上述只读端点 HTTP 503 `WIZARD_CCW_FEATURE_DISABLED`，页面不渲染单主体入口。 |
| 来源与隔离 | 非 `SYN-*`（如 `PAT-001`）、`source_mode=user_cohort`、`project_mode=user_cohort` 或 `session_id`。其他用户的 `run_id`。未登录。 | HTTP 422 `SYNTHETIC_ONLY_VIOLATION`；跨用户 HTTP 404 `RUN_NOT_FOUND`；未登录 HTTP 401。 |
| 缺失与来源错配 | `SYN-999999` 不在该次运行中；`protocol_sha256` 与清单不一致；轨迹哈希与清单不一致。非法宽限期仍由运行端点拒绝。 | HTTP 404 `SUBJECT_TRAJECTORY_NOT_FOUND` 或 `RUN_NOT_FOUND`；HTTP 422 `PROTOCOL_SHA256_MISMATCH`。运行端点对非法宽限期返回 HTTP 400/422 `INVALID_TIMELINE_WINDOW`。前端不绘制时间轴。 |
| 权重门禁失败 | 例如 `PRE_TRUNCATION_WEIGHT_EXCEEDED`（`gate_status=blocked`）。 | 只返回原始观测与删失事实。响应不含 `stabilized_ipcw`、`ccw_estimates`、`curves` 或任何效应点估计。 |

第 4 步与第 5 步只在合成 CCW 模式展示四类命运筛选、`SYN-*` 点选和双泳道 SVG（原始观测、策略 1、策略 0），并提供「返回总体诊断与对比曲线」。切回 `user_cohort` 时面板保持隐藏，脚本在非合成模式下直接返回。动态文本经 `escHtml` 转义。回归：`tests/test_wizard_ccw_single_subject.py`。

## MCP 完整回传范围 A（2026-12-04）

Agent 在上传前自行保留原输入。`get_tte_artifact_manifest(run_id)` / `GET /api/runs/{run_id}/manifest` 列出全部获准工件的字节数、SHA-256、媒体类型及 16 KiB 分块提示；有效 run 的聚合对标与阴性对照结果落盘为 `benchmark_result.json` 并加入清单。`user_cohort` 的原始上传表、`standardized_cohort.csv`、`weighted_cohort.csv` 始终不在导出白名单。导出在同租户锁内只读一次工件并从同一快照计算完整哈希与分块；非 UTF-8 文本为 `ARTIFACT_NOT_TEXT`，非法 JSON 为 `ARTIFACT_NOT_JSON`。

`export_tte_artifact(mode="text")` 超过 200000 字符时返回 `truncated=true`、原文总字符数、实际返回字符及字节数、警告和 `recommended_mode="base64_chunk"`；分块模式支持 `offset` 续传、`eof` 与完整文件 SHA-256。Agent 重组并保存后调用 `acknowledge_tte_handback` / `POST /api/runs/{run_id}/handback-ack`，传当前 `manifest_sha256`、`client_saved_confirmed=true`，可附逐件 `verified_artifacts`。ACK 是 Agent 声明；字节数与 SHA-256 是可核验证据。服务端不会把读取行为当成收妥。

`get_tte_run_status`、遗留 `get_tte_run` 的完整/压缩分支与 REST 状态接口同时返回计算 `state`（`queued/running/completed/blocked/failed/interrupted`）和 `handback_state`（`not_ready/pending_ack/acked/not_applicable`），以及清单摘要、工件数量、总字节数和 ACK 收据；HTML 运行页只展示安全转义的状态。清单变化会使旧 ACK 失效；同摘要重试幂等。ACK 字段类型错误为 HTTP 400，未保存为 422，未就绪/失败运行与摘要冲突为 409。仅合入范围 A 不等同于 20–30 分钟会话可靠，也不代表恢复 `ymadmin` 预览；4h 留存规则仍待启曈亲审。

在 PR #42 的纯合成实例硬锁下，新增的 `benchmark_result.json` 与 `handback_ack.json` 作为运行后侧车文件须通过聚合/收据内容校验才能通过卷核验；ACK 的自由文本 `client_note` 在该实例返回 `403 SYNTHETIC_INSTANCE_ONLY`，避免把未审文本写入纯合成卷。普通实例仍沿用范围 A 的 ACK 契约。

## EmulatRx-M3 & Item #180：确定性中文研究方案导出、MCP 方案生成接口与六步引导技能（Issue #30，已合入 PR #40）

围绕单研究问题 / 单脱敏队列闭环，把机器契约协议（`tte-protocol-v1` 静态/地标与 `tte-ccw-v1` 双侧宽限期 CCW）1:1 确定性转译为临床可读五章中文《TTE 临床研究设计方案》（零大模型调用、零幻觉、离线自包含零外链 HTML），并配套研究者 6 站必停硬检查点引导技能：

| 入口 / 开关 / 技能 | 输入与行为 | 返回 / 安全边界 |
| --- | --- | --- |
| `emulatrx_tte/protocol_doc.py` & CLI `render-protocol` | 接收协议 JSON、可选 `ingest_manifest.json`（表级汇总元数据）与 `target_rct.json`，输出五章中文方案（目标 RCT 溯源与按真实确认标志区分的偏离声明/未确认警示、七要素对照表、协变量与防时间穿越锁、Fail-Closed 门禁、方法学免责与 `protocol_sha256`）。 | 原子写出 `protocol_document.md`、`protocol_document.html`、`normalized_protocol.json`、`run_manifest.json`；全量迭代扫描所有嵌套字段，任何逐行患者记录键触发 `ROW_LEVEL_DATA_PROHIBITED`、复杂度超限触发 `PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED`（`exit 2`）；HTML 全量 `html.escape(..., quote=True)` 转义。 |
| 运行导出包内置方案书与统一清单 | `run-synthetic`、`run-simulated`、`run-user-cohort`、`run-ccw-synthetic` 及 Web/MCP 运行器自动写出方案书、离线 `report.html`（门禁通过时）与统一根级 `run_manifest.json`，并注册入 `available_artifacts`、`export_tte_artifact` 与 Web 下载路由。 | 门禁通过时第 6 站全套产物均可拉回且 SHA-256 与统一 `run_manifest.json["output_sha256"]` 逐字节一致；`exit 3`（`gate_status="blocked"`）阻断时保留 `protocol_document.md/.html` 与统一 `run_manifest.json`，但严格不生成 `estimates.json` / `ccw_estimates.json`；跨租户读取返回 `404 RUN_NOT_FOUND`。 |
| MCP `render_tte_protocol_document` & `EMULATRX_ENABLE_PROTOCOL_DOC` | 支持跑前模式（显式 `protocol` 路径与 `design_mode` 起草路径只要存在目标 RCT，均强制从规范化协议派生双臂与四维 PICO-T 输入并执行 `verify_and_enrich_target_rct` 确认门禁）与跑后归档模式（传同命名空间 `run_id`）。 | 返回 `markdown`、`html`、双 SHA-256 与 `normalized_protocol`。`EMULATRX_ENABLE_PROTOCOL_DOC=0` 时以 `PROTOCOL_DOC_FEATURE_DISABLED` 失败关闭。 |
| `#30` 只读 MCP 资源 & 6 步引导 Skill | 新增 `emulatrx://schemas/tte-benchmark-v1` 与 `emulatrx://guides/multiuser-upload-and-stages`；新建 [`skills/emulatrx-tte-guided/SKILL.md`](../skills/emulatrx-tte-guided/SKILL.md) 并互链 [`skills/emulatrx-tte/SKILL.md`](../skills/emulatrx-tte/SKILL.md)。 | 规定第 1–6 站状态机、严禁聊天框贴 IPD、第 3 站中文方案必停确认硬检查点、第 5 站三阶去偏梯队及第 6 站本地全量 SHA-256 归档。回归：`tests/test_protocol_doc_and_guided_mcp.py`。 |

## Item #192：独立预览实例服务端纯合成硬锁、启动零删盘与旧卷隔离预检（已合入 PR #42）

详见专题契约文档 [`docs/EmulatRx-Synthetic-Isolated-Preview-Hardlock-PRD-2026-12-04.md`](EmulatRx-Synthetic-Isolated-Preview-Hardlock-PRD-2026-12-04.md)。

| 模块 / 开关 / 工具 | 输入与行为 | 返回 / 安全与治理边界 |
| --- | --- | --- |
| `EMULATRX_SYNTHETIC_INSTANCE_ONLY`（默认 `"0"`） | 严格布尔解析（非法值启动抛 `RuntimeError`）。设为 `"1"` 时全栈拦截外部文件上传、单次票据、MCP 文件/文本/Base64 摄入与自由文本备注；`SAMPLE_COHORT_SPECS` 5 套内置样表与 `simulated_cohort` 全行输出 `SYN-*` 主键，仅放行内置 `SYN-*` 样表、`simulated_cohort`、`synthetic_only` 与向导 `E1`/`E2` CCW。 | Web/REST 返回 `HTTP 403 SYNTHETIC_INSTANCE_ONLY`（`POST /api/sessions/upload-ticket/{id}` 未鉴权 `401`、已鉴权 `403`），MCP 抛 `ContractError("SYNTHETIC_INSTANCE_ONLY")`，CLI `ingest-cohort` / `run-user-cohort` 退出码 `2`，全程 **0 字节落盘**。 |
| `EMULATRX_DISABLE_STARTUP_PURGE`（默认 `"1"`） | `TTERunner.__init__` 与 `cleanup(startup=True)` 执行 `_mark_interrupted_on_startup()`，仅把 `queued`/`running` 标为 `interrupted`。 | 启动/重启/升级/回滚阶段 **0 次 `shutil.rmtree`、0 次 `unlink`**。`RETENTION_SECONDS = 86400`、`MAX_RUNS_PER_USER = 100`、`MAX_SESSIONS_PER_USER = 60` 与非启动 `cleanup(startup=False)` 保持不变（`Item #185` 待审边界）。 |
| 旧卷与环境隔离守卫（`emulatrx_preview/isolation_guard.py`） | 纯合成模式下在创建任何目录前只读校验：禁入 `/opt/emulatrx-preview`（含父子/软链/inode 重叠）、禁挂载 `EMULATRX_MCP_USER_TOKENS_FILE` / `EMULATRX_MCP_ALLOWED_INGEST_DIR` / `EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER=1`、禁绑定 `tte.medinc.cn` / `:8600` / `:8602`、禁入非空 `users/` 或非合成残留卷。 | 任一违例立即抛 `RuntimeError("SYNTHETIC_ISOLATION_VIOLATION: ...")` 或 `RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: ...")`，对磁盘零写入零删除。 |
| [`compose.synthetic-isolated.yaml`](../compose.synthetic-isolated.yaml) & [`scripts/preflight_synthetic_isolated_preview.py`](../scripts/preflight_synthetic_isolated_preview.py) | 独立项目 `emulatrx-synth-8614`（默认 `127.0.0.1:8614`，卷 `/opt/emulatrx-synth-preview-8614/data`）；标准库 CLI 支持 `--mode preflight`、`--mode postcheck`（`lstat` 零漂移校验）与 `--mode print-rollback`。 | 违例或旧卷 `mtime`/`ino` 漂移返回退出码 `2`；一键回滚 `docker compose -p emulatrx-synth-8614 -f compose.synthetic-isolated.yaml down --remove-orphans`。`Item #176` `ymadmin` 冻结继续生效。回归：`tests/test_synthetic_instance_hardlock.py`。 |

## EmulatRx-M1a：外部医生一页式合并离线临床总报告（Issue #29，已合入 PR #43）

详见专题契约文档 [`docs/EmulatRx-M1a-Executive-Dossier-PRD-2026-12-09.md`](EmulatRx-M1a-Executive-Dossier-PRD-2026-12-09.md)。

| 模块 / 开关 / 接口 | 输入与行为 | 返回 / 安全与治理边界 |
| --- | --- | --- |
| `emulatrx_tte/executive_dossier.py` & CLI `export-clinical-summary`（别名 `export-executive-dossier`） | 从静态/地标（`user_cohort` / `simulated_cohort` / `synthetic_only`）或合成宽限期 CCW（`tte-ccw-v1`）运行目录确定性生成自包含零外链 A4 打印总报告 `clinician_executive_dossier.html`（固定四章：7 要素方案 + 纳排漏斗 + 内联 Love Plot SVG；三阶去偏对比梯队 + 加权 CIF 阶梯曲线 SVG；目标 RCT 公开结果对标收据 + 阴性对照残余混杂卡；可复现审计收据 + 产物 SHA-256 清单）。 | 目标已存在返回 `exit 2` `OUTPUT_EXISTS`；上游门禁阻断（`exit 3`）时置顶红灯阻断横幅并 **100% 隐藏第三阶效应点估计与加权生存曲线**；阴性对照检出残余混杂（`NEGATIVE_CONTROL_BIAS_DETECTED`）时置顶红色残余混杂警示横幅并强制置灰/撤销“对标一致”正向徽章；夹带逐行患者记录抛 `ROW_LEVEL_DATA_PROHIBITED`；全部 HTML 与内联 `<svg>` 动态文本经 `html.escape(..., quote=True)` 转义。 |
| 对标自动原子刷新、Web 下载与 MCP 范围 A 联动 | 运行完成自动落盘 `clinician_executive_dossier.html` 并写入 `run_manifest.json` / `preview_manifest.json` 与范围 A 白名单；后续对该 `run_id` 执行 `POST /api/v1/tte/benchmark` 或 MCP `benchmark_rct_and_negative_control` 时，同租户锁内持久化 `benchmark_result.json` 并原子刷新总报告与清单哈希。 | MCP `export_tte_artifact` 支持 `clinician_executive_dossier.html`（及兼容别名 `clinical_summary_report.html`）的 `text` / `base64_chunk` 导出与刷新后重新幂等 `acknowledge_tte_handback`；Web `/runs/{run_id}/artifacts/clinician_executive_dossier.html` 与 `/api/v1/tte/runs/{run_id}/executive-dossier` 严格遵守跨租户 `404 RUN_NOT_FOUND` 与 `EMULATRX_SYNTHETIC_INSTANCE_ONLY` 校验。 |
| `EMULATRX_ENABLE_EXECUTIVE_DOSSIER`（默认 `"1"`） | 独立回滚开关；设为 `0` / `false` / `off` / `no` 时管道跳过写出总报告文件。 | 按需 CLI / MCP / HTTP 接口返回 `ContractError("EXECUTIVE_DOSSIER_FEATURE_DISABLED")` / `HTTP 503`。回归：`tests/test_executive_dossier.py`。 |

## EmulatRx-S1 Slice 1 + Slice 2：未测混杂 Ding & VanderWeele 二维临界翻转等高线与基线协变量条件偏关联标尺（Issue #32，完整交付）

详见专题契约文档 [`docs/EmulatRx-S1-Slice1-Tipping-Contour-PRD-2026-12-14.md`](EmulatRx-S1-Slice1-Tipping-Contour-PRD-2026-12-14.md) 与 [`docs/EmulatRx-S1-Slice2-Covariate-Benchmarks-PRD-2026-12-15.md`](EmulatRx-S1-Slice2-Covariate-Benchmarks-PRD-2026-12-15.md)（按 `Item #368` 方法学拍板口径交付条件偏关联标尺 + 连续变量统一 `P75 vs P25` IQR 跨度，纯解析双曲线保持 100% 零漂移）。

| 模块 / 开关 / 接口 | 输入与行为 | 返回 / 安全与治理边界 |
| --- | --- | --- |
| `emulatrx_tte/tipping_point.py` & CLI `tipping-contour`（`emulatrx_tte/cli.py`） | 支持直接标量模式（`--rr`、可选 `--ci-low` / `--ci-high`、`--measure-type`、`--measure-label`、`--horizon-days`）、运行目录只读提取模式（`--run-dir`，可选 `--no-benchmarks`）以及可选已测标尺接入（`--benchmarks-json <path>` 或 `--cohort <csv> --protocol <json>`）；按 Ding & VanderWeele (2016) 无模型假设闭式双曲线 $RR_{UY} = RR^*(RR_{UD}-1)/(RR_{UD}-RR^*)$ 输出结构化 JSON 与离线零外链 SVG（只读复用 `emulatrx_tte/evalue.py` 校验对角线相对误差 `< 1e-6`，实测 `< 1e-12`），并叠加基线协变量条件偏关联标尺（二元 `1 vs 0`、连续 `P75 vs P25` IQR，`benchmark_method="conditional_partial_association_iqr"`）。竞争风险下 `RR_CY` 是主要事件 CIF：校验 `competing_event_codes` 均为 `>= 2` 严格整数（绝不把右删失 `0` 或主事件 `1` 当竞争事件），对 `event == 1` 与竞争事件分别拟合无惩罚原因特异 Cox，按 $t_k\le t^*$ 累加 $S(t_k-\mid X)\,\mathrm{d}\Lambda_1(t_k\mid X)$，其中 $S(t_k-\mid X)=\exp(-(\Lambda_1(t_k-)e^{\eta_1}+\Lambda_2(t_k-)e^{\eta_2}))$ 且累积风险取严格左极限；竞争事件计数为 0 时退化为 $1-\exp(-\Lambda_1(t^*)e^{\eta_1})$。该口径写入 JSON 的 `rr_cy_scale` / `rr_cy_standardization`。协议未给出显式基线协变量列表时失败关闭（不从 CSV 列推断），且每项基线协变量必须显式提供 `assessed_day_offset <= 0`。 | 目标已存在报 `OUTPUT_EXISTS`（`exit 2`）；95% CI 跨 `1.0` 时标记 `ci_crosses_null=true`、`evalue_ci_limit=1.0` 且**严禁绘制误导性 CI 双曲线**（保留点估计线与已测标尺）；零方差、`IQR == 0`、暴露/主事件/竞争事件高度共线或零格/准完全分离、非有限协变量或 $t^*$ 前无主要事件自动隔离入 `skipped_covariates`（`ZERO_VARIANCE_OR_ZERO_IQR` / `COLLINEAR_OR_SEPARATED` / `NON_FINITE_ESTIMATE` / `NO_EVENTS_BY_HORIZON`；地平线累积风险保持 0，不用更晚的事件时间或 `exp(beta)` 填补），全退化时优雅回退 `measured_covariate_benchmarks_included=false`；夹带逐行患者记录、含纯字母或分隔符前缀记号在内的 `SYN-*` / `SIM-*` 主体 ID（如 `SYN-ABC`、`SYN-_ABC`、`SYN--ABC`）、标识符别名（`subject_identifier` / `record_id` / `mrn` 等）、缺失或 `> 0` 的 `assessed_day_offset`、非法 `competing_event_codes` 或 `time_zero` 后随访列均失败关闭；上游门禁阻断（`exit 3`）时返回 `exit 3` 且 **0 文件写出**。 |
| 运行产物包、离线 HTML 报告与 MCP 范围 A 联动 | 门禁通过且含有效正比率估计（静态/地标 `rr_cif_primary` 或合成宽限期 CCW `ccw_rr_cif_event1`）时自动落盘含条件标尺与 `collinearity_warning` 的 `tipping_point_contour.json` 与 `tipping_point_contour.svg`，登记入 `run_manifest.json` / `preview_manifest.json`、范围 A `get_tte_artifact_manifest` / `export_tte_artifact` 白名单及 `isolation_guard.py` 纯合成核验；`estimates.json` 与 MCP `get_tte_result_summary` 附带紧凑摘要 `tipping_point_sensitivity`。 | `report.html`、`dualmode_report.html`、`ccw_preview_report.html` 与 `clinician_executive_dossier.html` 第二章 `2.4` 节同步展示二维翻转等高线 SVG、基线协变量条件偏关联标尺对照表（协变量名、对比跨度、$RR_{CD}$、$RR_{CY}$、隐含偏倚因子 $BF$）及强制 **Cinelli & Hazlett 共线性防误读警示**；门禁未过（`exit 3`）时 **渲染翻转等高线 SVG 与协变量标尺数量严格为 `0`**；公开 RCT 对标刷新总报告与 NCO 红灯警示下完整保留第 `2.4` 节且清单 SHA-256 与 `acknowledge_tte_handback` 100% 自洽。 |
| `EMULATRX_ENABLE_TIPPING_CONTOUR`（默认 `"1"`） | 独立回滚开关（严格布尔解析）；设为 `0` / `false` / `off` / `no` 时运行管道、HTML 报告、一页式总报告与 MCP 摘要自动跳过二维翻转等高线与基线协变量标尺生成。 | 按需 CLI `tipping-contour`、直接标尺估算 API 与工件导出显式返回 `ContractError("TIPPING_CONTOUR_FEATURE_DISABLED")`（CLI `exit 2` / `HTTP 503`）。回归：`tests/test_tipping_point_contour.py`、`tests/test_tipping_point_benchmarks.py`。 |

## EmulatRx-S2：预设亚组效应异质性森林图（Issue #33，已合入 main）

详见 [EmulatRx-S2 专题 PRD](EmulatRx-S2-Subgroup-HTE-PRD-2026-12-15.md)。首版严格 `synthetic_only`，每行主体 ID 必须满足 `SYN-*`。`prespecified_subgroups` 最多 3 项；每项变量必须在协议 `covariates` 中显式声明且 `assessed_day_offset <= 0`，连续亚组切点必须事前固定，每项 2–4 个互斥层。无自动列扫描和事后最优切点接口。

| 入口 / 产物 / 回滚 | 行为与门禁 |
| --- | --- |
| CLI `python -m emulatrx_tte subgroup-hte --protocol ... --cohort ... --out-dir ... [--seed 42]` | 先验证整体诊断门禁；每层独立重拟合 OW，单臂 ESS ≥30、层内 max\|SMD\|<0.10、正值性与 `t*` 内主结局可估才输出 RR_CIF/RD，否则单行红灯熔断并隐藏全部效应数值。 |
| `run-synthetic`、`subgroup_hte.json`、`subgroup_hte.svg`、`clinician_executive_dossier.html` | 整体门禁通过且协议有预声明时生成确定性离线森林图；逆方差交互 Q/Wald p 与 Holm 校正均作探索性提示，NCO 红灯置灰阳性解读；范围 A 清单登记 SHA-256。 |
| MCP `analyze_prespecified_subgroup_hte(run_id, seed=None, bootstrap_iterations=None)`、`get_tte_artifact_manifest`、`export_tte_artifact` | 共享读锁内读取同租户已完成且整体门禁通过的 `synthetic_tte` 筛选队列；默认沿用运行种子与 bootstrap 次数，逐段阻断符号链接；回传仅聚合 HTE，工件范围 A 清单提供字节数与 SHA-256，回滚开关关闭时拒绝按需分析与工件读取。 |
| `EMULATRX_ENABLE_SUBGROUP_HTE`（默认 `1`） | 独立严格布尔回滚；设为 `0` 时跳过自动工件与报告小节，按需调用返回 `SUBGROUP_HTE_DISABLED`。 |

## EmulatRx-M1b Slice 2：168h（7 天）滚动终态留存自动清理、`B2` 持久化 UTC 时间戳与 `120/80` 硬上限 `HTTP 429`（Issue #31 / Item #371）

详见专题契约文档 [`docs/EmulatRx-M1b-Slice2-Runtime-Retention-PRD-2026-12-15.md`](EmulatRx-M1b-Slice2-Runtime-Retention-PRD-2026-12-15.md)。

| 模块 / 开关 / 接口 | 输入与行为 | 返回 / 安全与治理边界 |
| --- | --- | --- |
| `EMULATRX_RETENTION_SECONDS`（运行态默认 `"604800"` = 168h / 7 天）& `EMULATRX_RETENTION_DRY_RUN`（默认 `"0"`） | 服务运行态与 [`compose.preview.yaml`](../compose.preview.yaml) 默认开启 168 小时滚动到期自动清理，并由 `app.py` `lifespan` 每 `EMULATRX_RETENTION_SWEEP_INTERVAL_SECONDS`（默认 `3600s` = 1 小时，`<=0` 禁用）后台按租户异步巡检；彻底移除 5 处请求写路径跨租户同步 `cleanup()` 与全部 `ignore_errors=True`。`EMULATRX_DISABLE_STARTUP_PURGE="1"` 默认保持启动零删盘。 | 7 天窗口内（含已显式 `acked` 的终态运行，除非触发 `>100` 软配额淘汰）`_path` / `_session_path` 全程在线可读可导出，动态硬天花板 `hard_ceiling_seconds = 691200`（192h）杜绝 24h 误删；`EMULATRX_RETENTION_DRY_RUN=1` 或 `EMULATRX_RETENTION_PAUSED=1`（含热控文件）立即零删盘止血；`retention_dryrun.py` 独立只读 CLI 未传参时保留 `14400s`（4h）回退与 0 删除 AST 不变量。 |
| `B2` 持久化 UTC 时间戳 & 600s 过期票据回收 | 终态 `status.json` 强制具备合法 `queued_utc` 与单调 `finished_utc`（启动恢复与 30m 在途超时转 `interrupted` 均落盘双时间戳，读/导出/对标刷新绝不滑动时钟）；`session_meta.json` 强制具备合法 `created_utc`、`updated_utc`、`last_referenced_utc`；`issue_upload_ticket` 推迟至消费票据时再创建会话目录。 | 正常模式与 Dry-Run 对任一必填 UTC 缺失、畸形或时钟漂移 `>60s` 的目录一律 `FAIL_CLOSED_SKIP`（零 `st_mtime` 回退）；本机维护 CLI [`scripts/retention_cleanup.py`](../scripts/retention_cleanup.py)（零 HTTP/MCP 暴露）在非合成硬锁模式下支持显式 `--purge-legacy-missing-timestamps` 仅清理无损坏 JSON/无畸形时间戳的历史无时间戳超期目录；超 `600s` 未消费 `upload_tickets/*.json` 经审计安全回收。 |
| 单租户 `120 run / 80 session` 受保护硬上限 & 同租户双锁 / 独立卷外 `0600` 零 PII 审计 | 软配额（`100 run / 60 session`）100% 豁免 `<=30m` 在途、`<=4h` `pending_ack` 与被引用会话（超 4h 未确认 `pending_ack` 与已 `acked` 运行在 `<=100` 配额内保留满 168h，超 `100` 时按最老 `finished_utc` 参与软配额淘汰）；同租户并发由 `threading.RLock` + 卷外 `EMULATRX_RETENTION_LOCK_DIR` `fcntl.flock` 双锁保护（全程覆盖分块读取、Web `result_view`/`report_view` 多文件渲染、产物与总报告下载）；独立卷外 `0700` `EMULATRX_AUDIT_DIR`（`:8602` 默认 `/var/lib/emulatrx-retention-audit`，独立宿主挂载 `${EMULATRX_HOST_AUDIT_DIR:-/opt/emulatrx-preview/retention-audit}`，严禁与 `EMULATRX_RUNS_DIR` 重叠）自动生成/校验 `0600` `.audit_salt` 并按日滚动 30 天 `0600` 零 PII JSONL 审计。 | 单租户受保护对象达 `120 run` 或 `80 session` 时，Web `POST /runs`、REST 新建接口与 MCP 工具统一返回 `HTTP 429 QUOTA_EXHAUSTED_PROTECTED`（附 `Retry-After` 与预计最早释放 UTC，零跨租户影响）；盐/审计重叠或写失败、锁超时或检出软链立即 `0` 删除失败关闭；已淘汰运行 Web 路由干净返回 `HTTP 404`（绝不 `500`）；兼容 `:8602` 与 `:8614` `verify_volume_blank_or_synthetic` 回滚零污染。回归：`tests/test_tte_retention_runtime_slice2.py`。 |

## Synthetic sequential target trials (L2)

### Section 3 · 入口、鉴权与产物

| 入口 | 调用方式 | 鉴权与边界 |
| --- | --- | --- |
| CLI | `python -m emulatrx_tte validate-sequential-protocol --protocol <json>`；`synth-sequential --protocol <json> [--seed <int>] [--cases <int>] --out <csv>`；`run-sequential --protocol <json> --cohort <csv> --out <new-directory>` | 本地命令；协议与队列错误 `exit 2`，统计门禁 `exit 3`。只接收 `data_mode: synthetic_only`、12 种 ID 别名均为 `SYN-*` 的合成数据。 |
| REST | `POST /api/v1/tte/sequential/run-synthetic`，JSON 包含 `protocol`、可选 `seed` / `cases` / `cohort_csv`；`GET /runs/{run_id}`、`GET /runs/{run_id}/report[?download=1]`、`GET /runs/{run_id}/artifacts/{name:path}` | 浏览器 Web 路由使用 HTTP Basic；REST API 接受绑定用户命名空间的 `Authorization: Bearer <token>` 与可选匹配的 `X-EmulatRx-User`，也接受受限于 `default` 命名空间的 Web Basic。用户令牌不能读取其他租户。报告和下载始终按租户锁读取并核验完整路径段不含软链。 |
| MCP | stdio：`python -m emulatrx_tte mcp-serve`；HTTP：`POST /mcp` 的 `run_sequential_target_trials`、`run_gformula_synthetic`、`run_ltmle_synthetic`、`run_outcome_misclassification_qba`、`run_exposure_misclassification_qba`、`get_tte_run_status`、`get_tte_result_summary`、`get_tte_artifact_manifest`、`export_tte_artifact`、`acknowledge_tte_handback` | HTTP MCP 只接受 Bearer；`X-EmulatRx-User` 必须匹配凭证绑定命名空间。stdio 为本地进程。只读协议资源 `emulatrx://schemas/tte-sequential-v1` 同时在两种传输注册。当前共 **28 个规范工具、6 个兼容别名、11 项只读资源**；L2 运行工具受 `EMULATRX_ENABLE_SEQUENTIAL_TRIALS` 控制。 |

成功运行将 `sequential_diagnostics.json`、`sequential_estimates.json`、`sequential_cif_comparison.svg`、`sequential_report.html` 纳入 Scope-A `run_manifest.json` SHA-256 白名单；客户端核对每个字节数与摘要后执行 ACK。统计门禁阻断时只发布聚合诊断与红灯报告，`get_tte_result_summary` 的 `estimates` 为 `null`，且不写反事实曲线或效应估计。关闭 `EMULATRX_ENABLE_SEQUENTIAL_TRIALS=0` 时，运行、摘要、导出、清单、ACK、Web 报告与下载均返回机器码 `SEQUENTIAL_TRIALS_DISABLED`。

### Section 4 · 失败关闭与统计方法

协议要求 `outcome.surveillance_dependency` 显式选择 `hard_clinical_event` 或 `visit_detected_asymptomatic`。后者还须显式给出 `(1,3]` 的 `max_visit_rate_ratio`，系统无默认临床阈值。对源表先按 `(subject_id, period)` 确定性排序，再要求每名主体从第 0 期开始连续观测，禁止未声明事件码、同一期事件与删失并存、终末事件后续记录，以及任意未来测量偏移。每个候选起点重验在险、洗脱与资格；可选 ITT 或按方案人工删失，后者以当前决策前时变协变量拟合依从与失访 IPCW 分母，以起点协变量拟合稳定化分子。竞争事件使用原因特定离散风险递推主结局 CIF；三阶比较包括粗“曾经用药”时间偏倚反例、单起点与未聚类参照，主区间采用跨受试者聚类的联合估计方程并传播倾向、IPCW 与标准化不确定性。完整主体分块 Bootstrap 与至少 200 次 Monte Carlo 覆盖率测试用于校准。

| 边界 | 稳定机器码 | 行为 |
| --- | --- | --- |
| CLI `exit 2` / HTTP `403` | `SEQUENTIAL_TRIALS_SYNTHETIC_ONLY` | 协议非合成模式或任一主体 ID 别名含非 `SYN-*` 值，零文件。 |
| CLI `exit 2` / HTTP `422` | `MISSING_PRESPECIFIED_SURVEILLANCE_GATE`、`FUTURE_COVARIATE_IN_ELIGIBILITY`、`INVALID_SEQUENTIAL_PROTOCOL`、`INVALID_SEQUENTIAL_COHORT`、`ROW_LEVEL_DATA_PROHIBITED` | 缺临床阈值、未来协变量、无效协议、断裂/非法纵向历史或协议/公开产物含主体令牌与逐行键，零效应文件。 |
| CLI `exit 2` / HTTP `503` | `SEQUENTIAL_TRIALS_DISABLED` | 功能开关关闭；既有运行的报告、摘要、清单与下载同样不可读。 |
| CLI `exit 3` / 运行状态 `blocked` | `SEQUENTIAL_POSITIVITY_VIOLATION`、`SEQUENTIAL_SPARSE_EFFECTIVE_SAMPLE`、`SEQUENTIAL_INSUFFICIENT_EVENTS`、`WEIGHT_EXPLOSION_BLOCKED`、`COVARIATE_IMBALANCE_BLOCKED`、`SURVEILLANCE_BIAS_UNIDENTIFIABLE_OR_EXCEEDED`、`SEQUENTIAL_INFERENCE_UNSTABLE` | 只发布已有聚合诊断和熔断报告。默认双臂主体级 ESS ≥30、主事件 ≥10、正值性 `1e-4`、原始稳定化权重 ≤20、超过软上限比例 ≤2%、`|SMD|` ≤0.10。无症状检测依赖终点按预指定整体检测率比硬阻断；硬临床终点检测强度比 >1.25 亮警示徽章。 |

公开 `period_diagnostics` 同步遮蔽 `<5` 的计数与 ESS，并按确定性最小同伴计数进行互补遮蔽，使总数相减不能恢复单个稀疏单元。SVG 只使用十六进制色值，全部 JSON、SVG、HTML 产物均先执行递归主体令牌与逐行键扫描。

## EmulatRx-L3 · 合成纵向参数化 g-formula

仅接受 `synthetic_only` 与全部主体 ID 别名均为 `SYN-*` 的 person-period CSV。每项研究必须显式预指定 `calibration_gate.max_abs_natural_course_cif_residual`，合法域 `(0,0.15]`，无默认值。自然病程在 `t=1..K` 每期接受 IPCW Aalen–Johansen 校准；动态策略逐期接受遵循人数、条件概率与生存加权连续指标外推门禁。通过后展示朴素基线分析、传统时变回归与参数化 g-formula 策略 CIF/RD/RR 及受试者整群重拟合 Bootstrap 95% CI。完全合成方法学演示不构成临床处方依据；参数模型设定与 g-null 悖论仍限制解释。

| 入口 | 命令或路由 | 鉴权、回滚与产物 |
| --- | --- | --- |
| CLI | `python -m emulatrx_tte validate-gformula-protocol --protocol <json>`；`synth-gformula --protocol <json> [--seed <int>] [--cases <int>] --out <csv>`；`run-gformula --protocol <json> --cohort <csv> --out <directory>` | 本地进程；协议或队列错误 `exit 2`，统计门禁 `exit 3`。`EMULATRX_ENABLE_GFORMULA=1` 默认开启，设为 `0` 返回 `GFORMULA_DISABLED`。 |
| REST / Web | `POST /api/v1/tte/gformula/run-synthetic`（`protocol`，可选 `seed`、`cases`、`cohort_csv`）；`GET /runs/{run_id}`、`GET /runs/{run_id}/report[?download=1]`、`GET /api/v1/tte/runs/{run_id}/executive-dossier[?download=1]`、`GET /runs/{run_id}/artifacts/{name:path}`、Scope-A `GET /api/runs/{run_id}/manifest` | Web 使用 HTTP Basic；REST 接受绑定用户命名空间的 Bearer 与匹配的 `X-EmulatRx-User`，或限 default 的 Basic。租户锁和软链包含性检查覆盖读取。开关为 `0` 时运行、摘要、报告、清单、下载返回 HTTP `503`。 |
| stdio / HTTP MCP | 本地 `python -m emulatrx_tte mcp-serve` / Bearer `POST /mcp`：`run_gformula_synthetic`、`run_ltmle_synthetic`、`run_outcome_misclassification_qba`、`run_exposure_misclassification_qba`、`get_tte_run_status`、`get_tte_result_summary`、`get_tte_artifact_manifest`、`export_tte_artifact`、`acknowledge_tte_handback`；只读资源 `emulatrx://schemas/tte-gformula-v1` | 两种传输共用 28 个规范工具 + 6 个兼容别名 = 34 个工具、11 项只读资源。阻断摘要的 `estimates=null`。 |

| 边界 | 机器码 | 行为 |
| --- | --- | --- |
| CLI `exit 2` / HTTP `503` | `GFORMULA_DISABLED` | 热回滚关闭运行及全部读取入口。 |
| CLI `exit 2` / HTTP `403` | `GFORMULA_SYNTHETIC_ONLY` | 非合成模式或任一主体 ID 别名非 `SYN-*`，零落盘。 |
| CLI `exit 2` / HTTP `422` | `MISSING_PRESPECIFIED_CALIBRATION_THRESHOLD`、`FUTURE_COVARIATE_PROHIBITED`、`ROW_LEVEL_DATA_PROHIBITED`、`INVALID_GFORMULA_PROTOCOL`、`INVALID_GFORMULA_COHORT` | 缺省或非法校准阈值、未来协变量、逐行数据/主体令牌、非法方案与纵向历史一律失败关闭。 |
| CLI `exit 3` / blocked | `NATURAL_COURSE_MISCALIBRATION_BLOCKED`、`DYNAMIC_POSITIVITY_OR_EXTRAPOLATION_BLOCKED` | 仅输出聚合自然病程或支撑诊断及红灯报告，不输出策略估计和曲线。 |

通过的聚合产物为 `gformula_natural_course.json`、`gformula_estimates.json`、`gformula_cif_curves.svg`、`gformula_report.html`，Scope-A `run_manifest.json` 列出 SHA-256。任一 `<5` 计数触发同一期双单元、总数、唯一主体数与逐期遵循人数运行级一致遮蔽；公开 JSON/SVG/HTML 递归扫描 `SYN-*` / `SIM-*` 主体令牌。


## EmulatRx-S3 · 主结局 t* 测量错分 QBA/PBA

仅接受 `synthetic_only` 双臂聚合风险、有效样本量和显式指定的四参数 Se/Sp 网格及先验；不接触患者行数据。QBA 逐格反解风险并诚实标记 `INCOMPATIBLE_WITH_OBSERVED_RISK`；PBA 用梯形或 Beta 先验、非差异/高斯 Copula 正相关/独立差异三种臂间结构传播系统误差和有效样本量随机误差。`min_compatible_draw_fraction` 必填，无默认临床范围。比例 `compatible_draw_fraction < min_compatible_draw_fraction` 与比例达标但 `compatible_draws < min_compatible_draws_floor = 5` 分别阻断；`compatible_draws = 0` 另有 `all_draws_rejected=true`。`>=5` 仅是防止退化分位数输出的最低样本数底线，不能单独证明 2.5%/97.5% 尾部分位数稳定或名义覆盖率达标。详见 [`S3 PRD`](EmulatRx-S3-Outcome-Misclassification-QBA-PRD-2026-12-17.md) 与 [`1221 分层诊断 PRD`](EmulatRx-1221-S3-PBA-Limit-Diagnostics-PRD-2026-12-21.md)。

| 入口 | 命令、路由或资源 | 错误与产物 |
| --- | --- | --- |
| CLI | `validate-misclassification-protocol --protocol <json>`；`run-misclassification-qba --protocol <json> --out <dir> [--upstream-run-dir <dir> | --upstream-estimates-json <json> --upstream-diagnostics-json <json>]` | 静态协议错误 `exit 2` 零落盘；兼容比例不足、比例达标但抽样数 `<5` 或上游门禁阻断 `exit 3`，只留聚合诊断与红灯报告。 |
| REST / Web | `POST /api/v1/tte/misclassification-qba`；`GET /runs/{run_id}/report`、`/executive-dossier`、`/artifacts/{name}`；范围 A 清单与 ACK | 绑定租户的 Bearer 或 default Basic；上游 `run_id` 只解析同租户、已通过门禁的合成 TTE。QBA JSON/SVG、总报告与 SHA-256 清单；绑定上游时同步刷新上游总报告第二章敏感性节。 |
| MCP | `run_outcome_misclassification_qba`、`emulatrx://schemas/tte-misclassification-v1`；通用状态、摘要、清单、导出、ACK | 当前共 **28 个规范工具、6 个兼容别名、34 个工具、11 项只读资源**，HTTP 与 stdio 同构。 |

| 边界 | 稳定机器码 | 行为 |
| --- | --- | --- |
| `exit 2` / HTTP `403` | `MISCLASSIFICATION_QBA_SYNTHETIC_ONLY`、`PATH_TRAVERSAL_BLOCKED` | 非合成上游或软链路径拒绝，零 QBA 文件。 |
| `exit 2` / HTTP `422` | `INVALID_MISCLASSIFICATION_PROTOCOL`、`UPSTREAM_AGGREGATE_MISMATCH`、`ROW_LEVEL_DATA_PROHIBITED` | 缺先验/相关参数/兼容率下限、非信息性 QBA 格点或先验解析均值、输入与上游聚合不符、行级字段或个体令牌。 |
| `exit 3` / HTTP `409` | `INSUFFICIENT_COMPATIBLE_PBA_DRAWS`、`INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT`、`UPSTREAM_GATE_BLOCKED` | 前者为比例 `<` 方案门槛，后者为比例已达标但有效兼容抽样数 `<5`；诊断含总抽样数、实际兼容数、比例、门槛、原因码、全拒绝标识和统计局限说明。两类 PBA 阻断均无区间 JSON/SVG；上游阻断零新运行。 |
| `exit 2` | `OUTPUT_EXISTS` | `--out` 目录、普通文件或软链已存在时拒绝覆盖，既有工件字节不变。 |
| `exit 2` / HTTP `503` / MCP Error | `OUTCOME_MISCLASSIFICATION_QBA_DISABLED` | `EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA=0` 关闭运行与 S3 产物读取。 |

CI：`tte-foundation` 与 `service` 均显式执行 `tests/test_outcome_misclassification_qba.py`；容器 CLI 冒烟使用 `examples/tte_misclassification_v1.json`。所有 QBA JSON、纯十六进制 SVG 和离线 HTML 均递归扫描 `SYN-*/SIM-*` 令牌；公开剔除计数 `<5` 遮蔽。

## EmulatRx-S4 · 时间零点治疗暴露错分 QBA/PBA

仅完全合成、未加权 `Y×E*` 四格原始整数频数，`N` 为四格之和，目标为 `t_star` 边际粗 RR；加权表和另填 ESS 拒绝。结局分层显式 Se/Sp 网格与先验、三种显式相关结构必填。QBA 分层矩阵反解，负频数格点为 `INCOMPATIBLE_WITH_OBSERVED_TABLE`，翻转 SVG 绿/红/灰可复现。PBA 从观测联合频数的 `Multinomial(N,n/N)` 传播抽样误差；分别给系统偏倚和 RR/RD 总误差模拟区间。固定表和多项抽样后均检查兼容比例及有效兼容数 `>=5`，失败只给诊断与红灯总报告。仅引用同租户通过的合成上游冻结摘要，不修改上游历史工件。详见 [S4 PRD / Feature List](EmulatRx-S4-Exposure-Misclassification-QBA-PRD-Feature-List-2026-12-26.md)。

| 入口 | 命令、路由或资源 | 失败关闭 |
| --- | --- | --- |
| CLI | `validate-exposure-misclassification-protocol --protocol <json>`；`run-exposure-misclassification-qba --protocol <json> --out <new-dir>` | 静态错误 exit 2 零目录；兼容门禁 exit 3 仅诊断。 |
| REST / Web | `POST /api/v1/tte/exposure-misclassification-qba` (`protocol`, 可选 `upstream_run_id`)；通用报告、总报告、工件、清单 | 非合成 403；非法契约 422；门禁 409；开关关闭 503。 |
| HTTP / stdio MCP | `run_exposure_misclassification_qba`；`emulatrx://schemas/tte-exposure-misclassification-v1` | 与 REST 共用合成边界和独立开关；当前 28 个规范工具、6 个别名、11 项只读资源。 |

`SYN-EXP-QBA-01..03` 覆盖固定真值反解、两种模式各 R=200 覆盖率、独立比例/抽样数门禁、固定种子与乱序字节稳定、CLI/REST/MCP 拒绝与回滚、冻结引用；`tte-foundation` 与 `service` 执行 `tests/test_exposure_misclassification_qba.py`，`arm64-image` 验证容器 CLI 与工具/资源注册。纯合成报告不是临床疗效证据。

## EmulatRx-L4 · 合成纵向 LTMLE 与 g-formula 并排对照

规范工具 27 个、兼容别名 6 个、总工具 33 个；只读资源 11 项。CLI：`validate-ltmle-protocol`、`synth-ltmle`、`run-ltmle`。REST：`POST /api/v1/tte/ltmle/run-synthetic`。MCP：`run_ltmle_synthetic`，只读 Schema：`emulatrx://schemas/tte-ltmle-v1`。输入必须为 `synthetic_only`，`positivity_gate.max_cumulative_ipw` 必填且无默认。动态支撑或截尾前权重越界时 `exit 3`，只写支撑诊断和报告。`EMULATRX_ENABLE_LTMLE=0` 返回 `LTMLE_DISABLED`。比较卡同时给出逐策略 LTMLE 与 g-formula 风险及自然病程校准状态；估计分歧不能唯一归因。CI 包含 `tests/test_tte_ltmle.py`。

## EmulatRx-W3 · 五步向导双纵向纯合成实验台

第 3–5 步支持 L2 序贯目标试验与 L3 参数化 g-formula。`POST /api/v1/tte/wizard-longitudinal/{sequential|gformula}/run-synthetic` 接受 Web Basic 或命名空间绑定 Bearer 鉴权；上传 `user_cohort` 会话、非合成来源及外部队列返回 `403 WIZARD_LONGITUDINAL_SYNTHETIC_ONLY`；任意层 `raw_records` 返回 `422 ROW_LEVEL_DATA_PROHIBITED`；拒绝时运行根目录零新增运行目录。缺失研究者预设的检出阈值或校准阈值返回 HTTP 422；`exit 3` 只发布首屏门禁诊断，对标徽章置灰。`EMULATRX_ENABLE_WIZARD_LONGITUDINAL=0` 返回 `503 WIZARD_LONGITUDINAL_DISABLED`，底层 `EMULATRX_ENABLE_SEQUENTIAL_TRIALS=0` / `EMULATRX_ENABLE_GFORMULA=0` 分别返回 `503 SEQUENTIAL_TRIALS_DISABLED` / `503 GFORMULA_DISABLED`。通过态下载沿用原引擎报告、租户锁和范围 A SHA-256 清单。CI：`tests/test_wizard_longitudinal.py`。

## EmulatRx-W4 · L4 对照与 S3 体检接入五步向导

第 3–5 步新增 L4 纯合成面板：研究者显式输入 `calibration_gate.max_abs_natural_course_cif_residual` 与 `positivity_gate.max_cumulative_ipw`，调用 `POST /api/v1/tte/wizard-longitudinal/ltmle/run-synthetic`，显示 LTMLE 与同协议 g-formula 边际风险曲线、受试者聚类 EIC 95% CI、逐期支撑诊断与“分歧不能唯一归因”提示。第 5 步 S3 抽屉独立使用内置静态 SYN 聚合样表（`t*=365`、观察风险 `0.15/0.10`、有效样本量各 `2000`），要求显式填写 QBA 四轴网格、梯形/Beta PBA 四先验、臂间相关结构及 `min_compatible_draw_fraction`，调用 `POST /api/v1/tte/wizard-misclassification/run-synthetic`。通过后呈现 QBA 热力 SVG、PBA 总误差区间及 S3 一页式总报告和范围 A SHA-256 清单；若显式提供同租户已通过的纯合成 `synthetic_tte` 静态 `upstream_run_id`，原有 S3 事务还原子刷新上游总报告与清单。五步模拟预演 `run_id` 不适用。S3 静态样表不得解释为 L4 纵向估计的错分校正。

两入口均沿用 W3 `synthetic_only` 边界：`user_cohort`/外部会话 `403 WIZARD_LONGITUDINAL_SYNTHETIC_ONLY`，任意层 `raw_records` 为 `422 ROW_LEVEL_DATA_PROHIBITED`，拒绝零新增运行目录。缺失 L4 权重上限或 S3 先验/兼容率门槛为 HTTP 422。L4 动态支撑或权重阻断返回 `gate_status=blocked`、`exit_code=3`，不输出估计与曲线；S3 兼容比例不足 `INSUFFICIENT_COMPATIBLE_PBA_DRAWS` 与比例达标但抽样数 `<5` `INSUFFICIENT_COMPATIBLE_PBA_DRAW_COUNT` 分别为 HTTP 409、`exit_code=3`，无 PBA 区间。两者均首屏红灯、对标徽章置灰。`EMULATRX_ENABLE_WIZARD_LONGITUDINAL=0`、`EMULATRX_ENABLE_LTMLE=0`、`EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA=0` 可独立回滚；不新增 MCP 工具或统计阈值。详见 [W4 PRD / Feature List](EmulatRx-W4-LTMLE-S3-Wizard-PRD-2026-12-22.md)。

## EmulatRx-NCO-TIME · 预设阴性对照短长窗与可比性收据

第 5 步 REST `POST /api/v1/tte/benchmark` 或 MCP `benchmark_rct_and_negative_control` 的已锁定 `run_id` 若指定 NCO，须显式提交 NCO 时间列、`negative_control_t0_day: 0` 及 1–4 个 `{label,start_day,end_day}` 闭区间；无默认窗口。服务端用运行的标准化方案锁定主结局 `[地标+1, 最长随访终点]`，拒绝缺窗、非正时间、窗口重叠/越期、t0 冲突与角色覆盖，REST HTTP 400 / MCP 工具错误含原因码且失败请求零新产物。页面卡片 C 和离线 `clinician_executive_dossier.html` 独立显示 `[1,14]`、`[15,90]` 等预设窗口的加权聚合诊断，以及治疗/NCO/时间角色、t0、主窗口和稳定运行 SHA-256 收据；边界 14/15 日各归所属窗。任一臂事件 `<5` 沿用稀疏无结论。窗口与主结局不完全相同即写明“时间窗不可比，不宜直接外推至主结局全随访期”，并抑制正向一致性徽章；匹配且未告警仍不证明无未测残余偏倚。原全期或任一窗口的 NCO 红灯保持最高优先级，切窗不能消除。详见 [NCO-TIME PRD / Feature List](EmulatRx-NCO-Time-Windows-PRD-Feature-List-2026-12-25.md)；验收 `SYN-NCO-TIME-01..03`。

## EmulatRx-T149-F02 · 纯合成目标人群外推可迁移性加权（IOSW / OR / DR）与源–目标正性重叠门禁

仅完全合成（`synthetic_only`；源 `SYN-S1-*`、目标 `SYN-S0-*`）与 $t_0$ 前效应修饰协变量（`assessed_day_offset <= 0`）。协议必须显式声明 `min_ess_transport`、`max_transport_weight` 与 `target_sampling_design`（零软件默认门禁）。存在任意零重叠目标亚群（含源样本 `source_n=0`、缺治疗臂参照或连续变量越界）或 `ESS_transport` / 权重越界时强制 `exit 3`（`TRANSPORT_POSITIVITY_VIOLATION` / `TRANSPORT_ESS_OR_WEIGHT_BLOCKED`），逐条列出缺少参照的目标人群，严禁自动裁切且零外推点估计输出；重叠与门禁通过后并排展示原源样本 ATE/RD 与 **IOSW + OR + DR** 三估计及 95% Bootstrap 区间。`target_sampling_design="unknown"` 强制隐藏“目标总体 ATE”标签而仅显示“两合成样本重加权对比”。报告置顶双层可交换性红框警示。详见 [F02 PRD](EmulatRx-T149-F02-Transportability-IOSW-PRD-2027-01-02.md)。

| 入口 | 命令、路由或资源 | 失败关闭 |
| --- | --- | --- |
| CLI | `validate-transportability-protocol --protocol <json>`；`synth-transportability --protocol <json> --out <new-dir>`；`transportability`（别名 `transport-iosw`）`--protocol <json> --out <new-dir> [--source-cohort <csv> --target-cohort <csv>]` | 静态错误/非合成/post-$t_0$/缺门禁/`OUTPUT_EXISTS` → `exit 2` 零写盘；零重叠或 ESS/权重门禁 → `exit 3` 仅诊断与红灯报告。 |
| REST / Web | `POST /api/v1/tte/transportability/run-synthetic`（强制 `_check_same_origin` 跨源 `403 ORIGIN_MISMATCH`）；通用报告、总报告、工件与 Scope-A 清单（零逐行数据导出） | 非合成 `403`；非法协议/post-$t_0$/缺门禁/逐行键 `422`；门禁阻断 `409`；回滚关闭 `503`。 |
| HTTP / stdio MCP | `run_transportability_iosw`；`emulatrx://schemas/tte-transportability-v1` | 与 REST 共用合成边界及 `EMULATRX_ENABLE_TRANSPORTABILITY=0` 独立回滚开关；当前 29 个规范工具、6 个别名、35 个工具、12 项只读资源。 |

`SYN-TRN-01..04` 覆盖算例 B 复现（目标真值 `-0.124`、IOSW `-0.129599`、`ESS_transport=196.327`、OR/DR 一致与重跑 `SHA-256` 恒等）、`unknown` 口径隐藏与 ESS/权重门禁、零重叠反例（`X=2` `target_n=130, source_n=0`）`exit 3` 硬阻断与跨源 CSRF `403`、以及 `EMULATRX_ENABLE_TRANSPORTABILITY=0` 回滚与 CI 零孤儿核验；`tte-foundation` 与 `service` 执行 `tests/test_transportability.py`，`arm64-image` 验证容器 CLI 与工具/资源注册。

## EmulatRx-1221-CONTRACT · 实际注册表与必填输入（同步至 `main@dc43dd1d`）

下表以 `origin/main@dc43dd1d` 与本 PR 融合后的 `emulatrx_tte/__main__.py`、`emulatrx_preview/app.py`、`emulatrx_preview/mcp_tools.py` 为准；HTTP 与 stdio MCP 共用注册函数。功能开关关闭时工具仍在 `tools/list` 中，但调用按下表失败关闭。当前为 **29 个规范工具、6 个兼容别名、35 个工具、12 项只读资源**。

| 模块 | CLI 子命令（必填选项） | REST / MCP（必填字段） | 环境开关与拒绝码 |
| --- | --- | --- | --- |
| L2 | `validate-sequential-protocol` (`--protocol`); `synth-sequential` (`--protocol`, `--out`); `run-sequential` (`--protocol`, `--cohort`, `--out`) | `POST /api/v1/tte/sequential/run-synthetic` / `run_sequential_target_trials` (`protocol`) | `EMULATRX_ENABLE_SEQUENTIAL_TRIALS=0` → `SEQUENTIAL_TRIALS_DISABLED` |
| L3 | `validate-gformula-protocol` (`--protocol`); `synth-gformula` (`--protocol`, `--out`); `run-gformula` (`--protocol`, `--cohort`, `--out`) | `POST /api/v1/tte/gformula/run-synthetic` / `run_gformula_synthetic` (`protocol`) | `EMULATRX_ENABLE_GFORMULA=0` → `GFORMULA_DISABLED` |
| L4 | `validate-ltmle-protocol` (`--protocol`); `synth-ltmle` (`--protocol`, `--out`); `run-ltmle` (`--protocol`, `--cohort`, `--out`) | `POST /api/v1/tte/ltmle/run-synthetic` / `run_ltmle_synthetic` (`protocol`) | `EMULATRX_ENABLE_LTMLE=0` → `LTMLE_DISABLED` |
| S3 | `validate-misclassification-protocol` (`--protocol`); `run-misclassification-qba` (`--protocol`, `--out`) | `POST /api/v1/tte/misclassification-qba` / `run_outcome_misclassification_qba` (`protocol`) | `EMULATRX_ENABLE_OUTCOME_MISCLASSIFICATION_QBA=0` → `OUTCOME_MISCLASSIFICATION_QBA_DISABLED`; 已存在 `--out` → `OUTPUT_EXISTS` / `exit 2` |
| S4 | `validate-exposure-misclassification-protocol` (`--protocol`); `run-exposure-misclassification-qba` (`--protocol`, `--out`) | `POST /api/v1/tte/exposure-misclassification-qba` / `run_exposure_misclassification_qba` (`protocol`) | `EMULATRX_ENABLE_EXPOSURE_MISCLASSIFICATION_QBA=0` → `EXPOSURE_MISCLASSIFICATION_QBA_DISABLED`; 加权表/ESS → HTTP 422 |
| F02 | `validate-transportability-protocol` (`--protocol`); `synth-transportability` (`--protocol`, `--out`); `transportability` (`--protocol`, `--out`) | `POST /api/v1/tte/transportability/run-synthetic` / `run_transportability_iosw` (`protocol`) | `EMULATRX_ENABLE_TRANSPORTABILITY=0` → `TRANSPORTABILITY_DISABLED`; 零重叠 → `exit 3` `TRANSPORT_POSITIVITY_VIOLATION` |
| W3 | 无独立 CLI；调用 L2/L3 引擎子命令 | `POST /api/v1/tte/wizard-longitudinal/{method}/run-synthetic` (`protocol`)；无独立 MCP 向导工具 | `EMULATRX_ENABLE_WIZARD_LONGITUDINAL=0` → `WIZARD_LONGITUDINAL_DISABLED`；`raw_records` → `422 ROW_LEVEL_DATA_PROHIBITED`；外部会话 → `403 WIZARD_LONGITUDINAL_SYNTHETIC_ONLY` |
| W4 | 无独立 CLI/MCP；调用 L4 与 S3 现有引擎 | `POST /api/v1/tte/wizard-longitudinal/ltmle/run-synthetic`、`POST /api/v1/tte/wizard-misclassification/run-synthetic`（均 `protocol`） | W3/L4/S3 各自功能开关独立 503；非合成 403、逐行 422、S3 抽样阻断 409 |

29 个规范 MCP 工具：`parse_research_idea`、`ingest_cohort_session`、`delete_cohort_session`、`search_target_rcts`、`audit_target_rct_alignment`、`draft_tte_protocol`、`render_tte_protocol_document`、`validate_tte_protocol`、`validate_ccw_protocol`、`diagnose_tte_feasibility`、`diagnose_synthetic_design_preflight`、`freeze_synthetic_design`、`run_frozen_synthetic_design`、`run_static_or_landmark_tte`、`run_grace_period_ccw`、`run_sequential_target_trials`、`run_gformula_synthetic`、`run_ltmle_synthetic`、`run_outcome_misclassification_qba`、`run_exposure_misclassification_qba`、`run_transportability_iosw`、`cancel_synthetic_run`、`get_tte_run_status`、`get_tte_artifact_manifest`、`acknowledge_tte_handback`、`get_tte_result_summary`、`analyze_prespecified_subgroup_hte`、`export_tte_artifact`、`benchmark_rct_and_negative_control`。六个兼容别名为 `profile_cohort_session`、`start_user_cohort_tte`、`start_simulated_rct_tte`、`start_synthetic_tte`、`get_tte_run`、`read_tte_artifact`。

`SYN-CONTRACT-01..03` 使用 `tests/test_contract_alignment_1221.py` 核对该清单、两份概览、官方 L2/L3 纵向样例及四作业 CI。

## EmulatRx-1228-DESIGN-FREEZE-T0-SVG · 首次效应前方案锁版与时间零点图

| 范围 | 入口与输出 | 拒绝／版本契约 |
| --- | --- | --- |
| 内置 `SYN-*` 静态 TTE 与 CCW 诊断预检 | REST `POST /api/v1/tte/designs/preflight`；MCP `diagnose_synthetic_design_preflight`。输入稳定 `design_id`、`protocol`、五项研究者 `design_declarations`、`seed`、`cases`；输出纳排、ESS、均衡与 `preflight_id`，无效应。 | 缺任一目标试验选择理据、目标／模拟 ITT、PP 声明为 `MISSING_DESIGN_DECLARATION` 并列出 `fields`；基线后资格为 `POST_TIME_ZERO_ELIGIBILITY` / HTTP 422。 |
| 人工确认与不可变锁版 | REST `POST /api/v1/tte/designs/freeze`；MCP `freeze_synthetic_design`。输入通过门禁的 `preflight_id` 与 `human_confirmed: true`；输出 `frozen_protocol_sha256`、版本、父摘要和字段差异。 | 未确认或门禁阻断不写冻结记录；同版本重试幂等；已发起效应后修改只追加 `post_hoc_amendment` 修订版。 |
| 锁版效应运行 | REST `POST /api/v1/tte/designs/run`；MCP `run_frozen_synthetic_design`。只收 `design_id`、`frozen_protocol_sha256`、可选 Bootstrap 次数；从服务器冻结版本生成运行。 | 状态、根级 `normalized_protocol.json`、`frozen_design.json`、`time_zero.svg`、方案书、临床总报告、范围 A 清单和根级 manifest 共享摘要；NCO 刷新继续引用该运行原版本。 |

时间轴 SVG 的回看／洗脱／资格窗只取研究者显式声明，另显示 `t0`、地标／宽限期、治疗分配、随访起止、目标试验选择理据与四项 ITT／PP 声明；无宽限时省略宽限条，无 NCT 时标“假想目标试验（未对标既有注册 RCT）”。未知原始测量时间戳按“研究者声明（未核原始测量时间戳）”标注。该锁版契约属于上述新工作流；既有旧接口保持原契约。详见 [PRD / Feature List](EmulatRx-1228-Design-Freeze-T0-SVG-PRD-Feature-List-2026-12-26.md)。

## SYN-PERF（PR #59，已合入 `main`）· 纯合成性能预算、取消与 CI 四分片精确一次校验

- **运行截止预算与取消生命周期**：新增 `POST /api/dual-runs/{run_id}/cancel`，在纯合成异步运行阶段强制执行截至时间预算直至产物原子发布，防止失控任务长期占用槽位；回归见 `tests/test_tte_perf_budget.py`。
- **CI 四分片精确一次核验**：`scripts/tte_ci_shards.py` 在 `tte-inventory` 阶段冻结串行测试 ID 清单，`tte-shard[0..3]` 各自校验 HEAD 与发现集合一致性，`tte-foundation` 校验并集零遗漏、零重复。

## T142-GAP-04（已合入 PR #67 · Issue #65）· `:8614` 发布闭环排雷契约

> **状态声明**：本节代码能力已通过 PR #67 合入 `main@b50574c5`，尚未部署至共享主机；本任务严禁触碰或部署 `:8602` / `:8614`。PR #41（`155f40c`）已于 2026-12-09 合入 `main`（共享主机部署独立治理）。

| 契约维度 | 变更文件与入口 | 验收标准与安全边界 |
| --- | --- | --- |
| **ARM64 镜像制品 14 天留存** | `.github/workflows/preview-service.yml` | `emulatrx-preview-arm64`（`.tar.gz` + `.sha256`）的 `retention-days` 由 `2` 调至 `14`，满足跨周发布与回滚窗口；构建阶段继续严格注入 `--build-arg CODE_COMMIT` 与 `TTE_DEPENDENCY_COMMIT` 并在容器黑盒中核验。 |
| **带鉴权版本核证字段** | `emulatrx_preview/app.py`（`GET /api/version`、`GET /api/workbench/bootstrap`） | 未鉴权请求返回 `401`；`GET /healthz` 保持 4 键存活契约且 **0 泄露** `code_commit`/`tte_dependency_commit`；Web Basic 或 Bearer 鉴权后返回确定性 `code_commit` 与 `tte_dependency_commit`，环境变量未设置或非合法提交哈希时确定性回退为 `"unknown"`（绝不泄露本地路径或 `"development checkout"`）。 |
| **不可变 Compose 与路径一致性** | `compose.synthetic-isolated.yaml`、`Dockerfile.preview`、`emulatrx_preview/app.py`、`emulatrx_preview/isolation_guard.py` | 移除 `compose.synthetic-isolated.yaml` 隐式 `build:` 块，固定 `image: emulatrx-preview:${EMULATRX_CODE_COMMIT:?...}` 与 `pull_policy: never`；纯合成实例（`EMULATRX_SYNTHETIC_INSTANCE_ONLY=1`）缺省 `EMULATRX_RUNS_DIR` 时在 `app.py` 中严格对齐 `DEFAULT_CONTAINER_RUNS_DIR`（`/data/tte`），绝不静默回落 `/tmp`；宿主目录 `/opt/emulatrx-synth-preview-8614`（`data` / `secrets`）、容器 `EMULATRX_RUNS_DIR=/data/tte` 与 `EMULATRX_OFFLINE_RCT_CATALOG` 默认值三处严格一致。 |
| **旧 SHA 回切预检与版本后验** | `scripts/preflight_synthetic_isolated_preview.py`（`--mode rollback-preflight` / `print-rollback --rollback-target-sha --current-sha` / `postcheck --version-url`） | `rollback-preflight` 与带 `--rollback-target-sha` 的 `print-rollback` 均强制要求 40 位小写十六进制 `--current-sha`（省略报 `MISSING_CURRENT_SHA`、同 SHA 报 `ROLLBACK_TARGET_EQUALS_CURRENT_SHA`）；`--bind-ip` 经 `ipaddress.ip_address` 校验，所有输出命令参数经 `shlex.join` 安全转义并附结构化 `post_rollback_verify_argv`；校验不可变 compose 无 `build:`、可选校验离线 `.tar.gz` + `.sha256`、只读复核已有纯合成卷（零删盘零写盘），并支持 `postcheck` 鉴权核验线上 `code_commit` 与 `/healthz` 零泄露。回归：`tests/test_tte_release_kit_gap04.py`。 |
