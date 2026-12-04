# EmulatRx 独立纯合成预览实例硬锁、启动零删盘与旧卷隔离预检契约（PRD · 2026-12-04 · Item #192）

## 1. 一眼摘要与严格职责边界

- **一句话定位**：为未来经审批的独立纯合成预览实例（端口 `:8614`、独立数据目录 `/opt/emulatrx-synth-preview-8614`）提供**服务端硬锁关闭一切外部队列上传入口**、**启动/重启/回滚阶段零删盘（Startup Zero-Purge）**与**旧卷物理隔离只读预检/后验工具**。
- **输入 → 输出**：
  - 开关 `EMULATRX_SYNTHETIC_INSTANCE_ONLY=1` 启用后，所有外部文件上传、单次上传票据、MCP 本地文件/CSV 文本/Base64 摄入、自由文本临床备注及未经验证的 `user_cohort` 会话/运行一律触发 `SYNTHETIC_INSTANCE_ONLY`（Web/REST `HTTP 403`、MCP `ContractError`、CLI 退出码 `2`）且 **0 字节落盘**；仅放行 4 套内置确定性 `SYN-*` 合成样表（`SAMPLE_COHORT_SPECS`）、无数据模拟预演（`simulated_cohort`，`SYN-*`）、经典合成基准（`synthetic_only`，`SYN-*`）与五步向导合成宽限期 CCW 实验台（`E1` + `E2` `SYN-*`）。
  - 开关 `EMULATRX_DISABLE_STARTUP_PURGE`（默认 `"1"`）消除模块导入与容器启动时的任何 `shutil.rmtree` / `Path.unlink` 删除调用，启动阶段仅将 `queued`/`running` 状态的未完结运行标记为 `interrupted`。
- **治理红线与未决边界（严禁越权）**：
  1. **`Item #176` 冻结继续有效**：本 PR 仅交付仓库代码、Compose 模板、只读预检脚本与离线自动化测试；**绝不触碰、连接或重启 `ymadmin` / `spark-e420`**，未经项目负责人（启曈）本人审阅拍板，`:8602` 与 `:8614` 均不得在 `ymadmin` 启动。
  2. **`Item #185` 留存策略完全不动**：`RETENTION_SECONDS = 86400`（24 小时）、`MAX_RUNS_PER_USER = 100`、`MAX_SESSIONS_PER_USER = 60` 以及运行期非启动 `cleanup(startup=False)` 行为保持原样（不引入 4 小时 TTL、`pending_ack`、在途配额豁免或后台定时清理守护进程，待启曈对 `Item #185` 亲自拍板后另行实施）。
  3. **冻结文件零改动**：`emulatrx_tte/ccw.py`、`v1-codebase.ipynb`、`environment.yml` 保持 0 字节差异。

---

## 2. 环境变量严格布尔解析与启动隔离门禁

所有新增布尔开关统一由 `emulatrx_tte._common.parse_strict_bool_env` 严格解析（大小写不敏感）：
- 真值集合：`{"1", "true", "yes", "on"}`
- 假值集合：`{"0", "false", "no", "off"}`
- 未设置或空字符串：取文档默认值
- **其他任意字符串（如 `"2"`、`"maybe"`、`"invalid"`）**：立即抛出 `RuntimeError("SYNTHETIC_ISOLATION_VIOLATION: ...")` 失败关闭，指明具体违规变量名。

| 环境变量 | 默认值 | 行为与强制约束 |
| --- | --- | --- |
| `EMULATRX_SYNTHETIC_INSTANCE_ONLY` | `"0"` (`False`) | 设为 `"1"` 时激活服务端纯合成实例硬锁，关闭全部外部数据摄入入口并强制内置样表与模拟队列全行输出 `SYN-*` 主键。未设置时 100% 保持原有双轨行为。 |
| `EMULATRX_DISABLE_STARTUP_PURGE` | `"1"` (`True`) | 默认开启启动零删盘：`TTERunner.__init__` 与 `cleanup(startup=True)` 执行 **0 次 `shutil.rmtree`、0 次 `unlink`**，仅把 `queued`/`running` 运行更新为 `interrupted`。在 `EMULATRX_SYNTHETIC_INSTANCE_ONLY=1` 下若显式设为假值，启动直接抛 `RuntimeError`。 |
| `EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME` | 跟随 `EMULATRX_SYNTHETIC_INSTANCE_ONLY` | 为真时，在创建任何目录前以**纯只读方式**扫描 `EMULATRX_RUNS_DIR`：拒绝符号链接、非空 `users/` 或 `upload_tickets/`、未知顶层文件/目录、未经验证的会话或外部 `user_cohort` 运行（抛 `RuntimeError("SYNTHETIC_VOLUME_CONTAMINATION: ...")`）。 |
| `EMULATRX_FORBIDDEN_LEGACY_ROOTS` | 恒含 `/opt/emulatrx-preview` | 冒号分隔附加禁入路径；`/opt/emulatrx-preview` 为硬编码不可移除项。候选根目录与任一禁入路径存在字面、符号链接前缀、解析后路径或 `(st_dev, st_ino)` 父子/相等重叠时，在触碰文件系统前立即抛 `RuntimeError("SYNTHETIC_ISOLATION_VIOLATION: ...")`。 |

此外，当 `EMULATRX_SYNTHETIC_INSTANCE_ONLY=1` 时，`validate_synthetic_instance_env` 在模块导入与 `TTERunner.__init__` 双重拦截以下违规配置：
- `EMULATRX_MCP_USER_TOKENS_FILE` 非空（禁止挂载外部 `tte1`–`tte10` 多租户令牌）；
- `EMULATRX_MCP_ALLOWED_INGEST_DIR` 非空（禁止服务端本地目录摄入）；
- `EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER` 为真（禁止未绑定命名空间头越权）；
- `EMULATRX_ALLOWED_HOSTS` 含 `tte.medinc.cn`、`:8600`（GigaTIME）或 `:8602`（冻结旧实例端口）。同时 `AuthenticationGate` 在所有非 `/healthz` HTTP 请求上对 `Host` 请求头执行同源白名单强校验（伪造 `Host: tte.medinc.cn` 立即返回 `HTTP 403 INVALID_HOST_HEADER`）。

---

## 3. 全入口 `SYNTHETIC_INSTANCE_ONLY` 失败关闭矩阵

| 入口层 | 被拦截操作（`EMULATRX_SYNTHETIC_INSTANCE_ONLY=1`） | 阻断响应与磁盘副作用 | 允许的纯合成路径 |
| --- | --- | --- | --- |
| **Web / REST 上传与票据** | `POST /api/sessions/upload`（`multipart/form-data` CSV/TSV/`.xlsx`、原始 `text/csv`、含非空 `user_note` 或额外字段的 JSON）；`POST /api/sessions/upload-ticket/{id}`（未登录 `401`，已登录 `403`，不读流）；`POST /api/sessions/{sid}/note` | `HTTP 403` `{"code": "SYNTHETIC_INSTANCE_ONLY", "error_code": "SYNTHETIC_INSTANCE_ONLY", ...}`；**0 字节落盘** | `POST /api/sessions/upload` 提交 `{"sample_id": "<4套内置样表或别名>"}`（自动生成全行 `SYN-*` CSV 并写入 `synthetic_builtin_verified=true`）及 `DELETE /api/cohorts/{sid}` |
| **Web / REST 下游读取与运行** | 磁盘预置或被篡改的非 `SYN-*` / 缺 `synthetic_builtin_verified` 会话或运行访问 `GET /api/cohorts/{sid}`、`POST /api/rcts/search`、`POST /api/rcts/draft`、`POST /api/v1/tte/diagnose-preflight`、`POST /api/v1/tte/run`、`POST /api/v1/projects/user-cohort/runs`、`POST /api/v1/tte/benchmark`、`GET /api/dual-runs/{id}` | `HTTP 403` `SYNTHETIC_INSTANCE_ONLY` | 已校验内置 `SYN-*` 样表全链路（检索、起草、预检、运行、公开结果对标、删除 → `404`）、`simulated_cohort`（`SYN-*`）、经典 `/runs`（`SYN-*`）与向导 `E1`/`E2` CCW（`SYN-*`） |
| **MCP（HTTP `/mcp` & `stdio`）** | `ingest_cohort_session` / `profile_cohort_session` 传 `issue_upload_ticket=true`、`file_path`、`csv_text`、`csv_base64` 或 `user_note`；未校验会话调用 `search_target_rcts`、`diagnose_tte_feasibility`、`run_static_or_landmark_tte(project_mode="user_cohort")`、`start_user_cohort_tte`、`render_tte_protocol_document` | 确定性 `ContractError("SYNTHETIC_INSTANCE_ONLY", ...)`；**0 字节落盘** | `ingest_cohort_session(sample_id=...)`、`simulated_cohort`、`synthetic_benchmark`、`run_grace_period_ccw`、`benchmark_rct_and_negative_control`、`delete_cohort_session` |
| **CLI (`python -m emulatrx_tte`)** | `ingest-cohort`、`run-user-cohort`、`diagnose`、`estimate`、`render-protocol`、`benchmark-rct` 传入外部非 `SYN-*` CSV 或未经校验的 `ingest_manifest`；`mcp-serve` 传 `--allow-ingest-dir` 或非 `default` `--user-namespace` | 退出码 `2`（`SYNTHETIC_INSTANCE_ONLY`）或启动 `RuntimeError`；目标输出目录 **0 创建** | `run-synthetic`、`run-simulated`（`SYN-*`）、`run-ccw-synthetic`、内置 `SYN-*` 样表闭环 |

### 内置 4 套样表在 `force_syn_ids=True` 下的确定性主键格式
- `cardiorenal_sglt2i`：`SYN-HOSP-2023-0001` .. `SYN-HOSP-2023-1500`
- `oncology_io_nsclc`：`SYN-ONC-880001` .. `SYN-ONC-881200`
- `t2dm_cv_carolina`：`SYN-HOSP-2024-0001` .. `SYN-HOSP-2024-1400`
- `nsclc_egfr_flaura`：`SYN-ONC-890001` .. `SYN-ONC-891200`
> 当 `EMULATRX_SYNTHETIC_INSTANCE_ONLY` 未设置或为 `"0"` 时，默认保持历史 `Hosp-*` / `ONC-*` 字节流逐字节不变，确保既有全仓测试 100% 零改动兼容。

---

## 4. 独立 Compose 模板、只读预检/后验 CLI 与一键回滚

### 4.1 独立编排模板 [`compose.synthetic-isolated.yaml`](../compose.synthetic-isolated.yaml)
- 独立 Compose 项目名 `emulatrx-synth-8614`、容器名 `emulatrx-synth-preview-8614`、独立桥接网络 `synth_isolated_net`；
- 默认监听 `${EMULATRX_SYNTH_BIND_IP:-127.0.0.1}:${EMULATRX_SYNTH_PORT:-8614}:8000`；
- 独立卷 `/opt/emulatrx-synth-preview-8614/data:/data` 与独立密钥 `/opt/emulatrx-synth-preview-8614/secrets/{web_password,mcp_token}`；
- 固化 `EMULATRX_SYNTHETIC_INSTANCE_ONLY="1"`、`EMULATRX_DISABLE_STARTUP_PURGE="1"`、`EMULATRX_REQUIRE_BLANK_OR_SYNTHETIC_VOLUME="1"`、`EMULATRX_FORBIDDEN_LEGACY_ROOTS="/opt/emulatrx-preview"`，**不挂载 `EMULATRX_MCP_USER_TOKENS_FILE`、不挂载外部大模型 API Key、不触碰 `/opt/emulatrx-preview`**。

### 4.2 只读预检、后验零漂移核验与一键回滚命令（仅供未来冻结解除且人工审批后使用）

```bash
# 1. 启动前只读预检（核验 8614 端口未占用且非 8600/8601/8602、新旧目录及 secrets 目录无任何路径/硬链 inode 重叠或软链、
#    synth_secrets_dir 不含 mcp_user_tokens.json/llm_api_key、EMULATRX_FORBIDDEN_LEGACY_ROOTS 全路径隔离、
#    目标数据目录为空、Host 白名单不含 tte.medinc.cn/:8600/:8602，并记录旧 root/data/secrets 只读 lstat 基线）
python3 scripts/preflight_synthetic_isolated_preview.py \
  --mode preflight \
  --port 8614 \
  --bind-ip 127.0.0.1 \
  --synth-root /opt/emulatrx-synth-preview-8614 \
  --synth-secrets-dir /opt/emulatrx-synth-preview-8614/secrets \
  --legacy-root /opt/emulatrx-preview \
  --allowed-hosts "127.0.0.1:8614" \
  --out-baseline /tmp/emulatrx-synth-8614-baseline.json

# 2. 启动后 / 演练后零漂移核验（比对旧 root/data/secrets 目录 st_dev/st_ino/st_mode/st_mtime_ns/st_ctime_ns 零变化、
#    复核独立密钥软链/硬链隔离，并可选核验 8614 与 GigaTIME 8600 存活探针）
python3 scripts/preflight_synthetic_isolated_preview.py \
  --mode postcheck \
  --baseline /tmp/emulatrx-synth-8614-baseline.json \
  --healthz-url http://127.0.0.1:8614/healthz \
  --gigatime-healthz-url http://127.0.0.1:8600/healthz

# 3. 打印并执行单命令无损回滚（仅拆除 emulatrx-synth-8614 项目容器与独立网络，绝不触碰 /opt/emulatrx-preview）
python3 scripts/preflight_synthetic_isolated_preview.py --mode print-rollback --baseline /tmp/emulatrx-synth-8614-baseline.json
docker compose -p emulatrx-synth-8614 -f compose.synthetic-isolated.yaml down --remove-orphans
```
