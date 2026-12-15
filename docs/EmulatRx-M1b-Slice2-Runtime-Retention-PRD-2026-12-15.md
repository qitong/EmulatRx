# EmulatRx-M1b Slice 2：168h（7 天）滚动终态留存自动清理、`B2` 持久化 UTC 时间戳与 `120/80` 受保护硬上限 `HTTP 429`（`Refs #31` / `Item #371`）

- **日期**：2026-12-15
- **关联议题**：`qitong/EmulatRx#31`（多租户终态留存治理、`B2` 持久化 UTC 时间戳、卷外锁与零 PII 审计先写后删）
- **基线提交**：`origin/main@1434b85845baa26cf241312bba2a39f1016ecbf2`（已合入 PR #41 范围 A、PR #42 纯合成硬锁与默认启动零删盘、PR #45 `S1-Slice 1` 与 PR #46 `M1b-Slice 1` 纯只读 Dry-Run 巡检器）
- **策略更新来源**：启曈于 `Item #185`、`Item #200`（`120 run / 80 session`、`HTTP 429 QUOTA_EXHAUSTED_PROTECTED`）、`Item #368` 及 2026-12-15 `Item #371` 核定 **168 小时（7 天，`604800s`）滚动自动删除默认启用（`EMULATRX_RETENTION_DRY_RUN=0`）+ 每小时后台巡检 + `:8602` 演示环境兼容**。

---

## 1. 核心运行态规格与默认安全边界

### 1.1 168 小时（7 天）滚动留存窗口与防 24 小时误淘汰
1. **服务运行态默认留存窗口**：`emulatrx_preview/tte_runner.py`（`DEFAULT_RUNTIME_RETENTION_SECONDS = 604800`）与 `compose.preview.yaml` 默认 `EMULATRX_RETENTION_SECONDS="604800"`（168 小时 = 7 天）。在整段 168 小时留存窗口内，在线状态查询、产物下载与分块导出（`_path` / `_session_path`）全程可读（即便已显式调用 `acknowledge_tte_handback` 收妥，亦保留满 168 小时而不提前按 TTL 淘汰，仅在单租户总运行数超 `100` 软配额时方可参与软配额淘汰），不再因 24 小时 `st_mtime` 或早期 ACK 提前报 `404`。
2. **保留 `PR #46` 独立只读 CLI 4h 回退**：`emulatrx_preview/retention_dryrun.py` 与 `scripts/retention_dryrun.py` 维持纯只读零删盘（0 处 `rmtree`/`unlink`/`remove`/`rmdir` AST 调用），在未传入 `retention_seconds` 参数且未设置 `EMULATRX_RETENTION_SECONDS` 时继续回退 `DEFAULT_RETENTION_SECONDS = 14400`（4 小时），保障 `tests/test_tte_retention_dryrun_slice1.py` 13 项既有门禁 100% 不变。
3. **动态硬天花板防冲突**：未显式指定 `EMULATRX_RETENTION_HARD_CEILING_SECONDS` 时，自动按 `hard_ceiling_seconds = 86400 if retention_seconds <= 14400 else max(86400, retention_seconds + 86400)` 计算（`168h` 下为 `691200s` = 192 小时 / 8 天；`4h` 参数化测试下仍为 `86400s` = 24 小时），绝不在 168h 模式下于第 24 小时提前强制淘汰。

### 1.2 默认开启 168h 到期自动清理 + 每小时后台异步巡检 + 启动零删盘
1. **运行态开关矩阵**：
   - `EMULATRX_RETENTION_DRY_RUN`：运行态与 `compose.preview.yaml` 默认 `"0"`（`False`，第 8 天自动物理回收已满 168h 的终态对象）；显式设为 `"1"` / `"true"`（或热控文件 `{"dry_run": true}` 单向降级）或遇到非法布尔值时立即进入零删盘 Dry-Run；
   - `EMULATRX_RETENTION_PAUSED`：支持环境变量或 `EMULATRX_RETENTION_CONTROL_FILE` 热读取止血，暂停态下物理删除次数严格为 `0`；
   - `EMULATRX_DISABLE_STARTUP_PURGE`：继续默认 `"1"`（导入模块、容器启动、重启或回滚阶段 **0 次 `rmtree`/`unlink`**，仅将残留 `queued`/`running`/`adopting` 标记为 `interrupted` 并落盘 `finished_utc`）。
2. **移除请求写路径跨租户同步清理**：彻底移除 `save_session_cohort`、`adopt_ccw_directory`、`start`、`start_simulated_cohort`、`start_user_cohort` 等 5 处用户请求写路径中的全局 `self.cleanup()`，以及全部 `shutil.rmtree(..., ignore_errors=True)` 静默吞异常调用。
3. **每小时后台守护巡检**：在 `emulatrx_preview/app.py` 的 `lifespan` 中按 `EMULATRX_RETENTION_SWEEP_INTERVAL_SECONDS`（默认 `3600` 秒 = 1 小时；设为 `<= 0` 时关闭后台循环以供确定性单测使用）异步执行分租户持锁留存清理；在途 `queued`/`running`/`adopting` 任务 100% 受保护绝不删除。
4. **零公网清理管理面暴露**：不新增任何 HTTP 或 MCP 清理路由；受控本机维护统一经由 `scripts/retention_cleanup.py`（CLI 默认 `--dry-run`，显式 `--apply` 执行审计清理，并在非合成硬锁模式下支持显式一次性开关 `--purge-legacy-missing-timestamps` 清理升级前无损坏 JSON、无畸形/倒退时间戳且 `st_mtime >= retention_seconds` 的历史无时间戳演示目录；`EMULATRX_SYNTHETIC_INSTANCE_ONLY=1` 下严格禁用该开关并失败关闭）。

---

## 2. `B2` 持久化 UTC 时间戳契约（正常模式零 `st_mtime` 回退）

1. **运行态 `status.json`**：
   - 入队时持久化写入严格秒级 ISO-8601 UTC 字段 `queued_utc` 与 `started_utc`；
   - 运行完成/阻断/失败、启动恢复 `_mark_interrupted_namespace` 或在途超 30 分钟（`1800s`）超时转 `interrupted` 时，单调原子落盘 `finished_utc`（`>= queued_utc`）；
   - 在线状态读取、分块导出与第 5 步公开 RCT 对标刷新（`record_benchmark_artifact`）**绝不滑动 `finished_utc`**；对标刷新变更 `manifest_sha256` 后旧 ACK 自动回退 `pending_ack`。
2. **会话态 `session_meta.json` 与单次上传票据**：
   - 新建会话写入 `created_utc`、`updated_utc`、`last_referenced_utc`；更新备注、`save_session_pico_overrides` 及 `start_user_cohort` / `adopt_ccw_directory` 绑定 `run_id` 时原子刷新 `last_referenced_utc`；
   - `issue_upload_ticket` 仅签发 `0600` `upload_tickets/<ticket>.json`（含 `created_utc`、`expires_utc`、`expires_at`、`user_namespace`），**不再预先创建无 `session_meta.json` 的空 `sessions/<session_id>` 目录**；未消费超 `600s` 的过期票据纳入零 PII 审计回收（`EXPIRED_UPLOAD_TICKET_ORPHAN`）。
3. **缺时间戳失败关闭**：正常运行态与 Dry-Run 下，终态运行必须同时具备合法 `queued_utc` 与 `finished_utc`（`finished_utc >= queued_utc`），会话必须同时具备合法 `created_utc`、`updated_utc` 与 `last_referenced_utc`（`>= created_utc`）；任一必填持久化 UTC 字段缺失、畸形、未来时钟漂移 `> 60s` 或时间倒退的目录一律 `FAIL_CLOSED_SKIP`（零 `st_mtime` 猜测回退、零删除）。

---

## 3. 软配额保护豁免与 `120 run / 80 session` 硬上限 `HTTP 429`

- **软配额（`100 run / 60 session`）**：仅在同租户可删候选池（`KEEP_WITHIN_TTL` / 已收妥或无引用对象）中按最老持久时间戳淘汰，100% 豁免 `<30m` 在途运行、`<4h` `pending_ack` 运行及被受保护运行引用的会话。
- **单租户受保护对象硬上限（`120 run / 80 session`）**：当单租户受保护运行 `>= 120` 或受保护会话（含有效未消费票据）`>= 80` 时，该租户的新建运行与新建会话/签发票据请求在 Web 表单（`POST /runs`）、REST（`POST /api/v1/tte/run`、`POST /api/sessions/upload`）与 MCP（`run_static_or_landmark_tte`、`ingest_cohort_session`）全入口以 **`HTTP 429` / `ContractError("QUOTA_EXHAUSTED_PROTECTED")`** 失败关闭，返回预计最早保护释放 UTC（`expected_earliest_release_utc`）、`Retry-After` 秒数与中文排障指引（零 PII、零路径、零半成品目录、零跨租户影响）。

---

## 4. 同租户双锁、卷外开箱即用 `0600` 零 PII 审计与 `:8602` / `:8614` 双环境兼容

1. **同租户双锁（`threading.RLock` + 卷外 `fcntl.flock`）**：
   - 跨进程锁文件严格置于卷外 `EMULATRX_RETENTION_LOCK_DIR`（默认 `/tmp/emulatrx-retention-locks`，按 `sha256(runs_realpath + namespace).lock` 隔离，绝不在 `EMULATRX_RUNS_DIR` 内写 `.flock`）；
   - 补齐 `get`、`get_session`、`read_artifact_snapshot`、`read_artifact`、Web HTML 报告页渲染（`show_run` / `result_view`、`show_report`、`show_cohort`、`api_get_dual_run`、CCW 单主体轨迹页）、Web 产物下载（`read_artifact_bytes`）与临床总报告路由（`read_executive_dossier_html`）的同租户共享锁保护，彻底消除读删竞态半截文件或 `FileNotFoundError` `HTTP 500`；已淘汰对象统一干净返回 `HTTP 404`，锁获取超时立即 `LOCK_ACQUISITION_TIMEOUT` 停删（`0` 删除）。
2. **开箱即用 `0600` 零 PII 审计先写后删（fail-closed）**：
   - 审计目录 `EMULATRX_AUDIT_DIR` 严格置于 `EMULATRX_RUNS_DIR` 卷外（严禁指向 `<runs>/_audit` 或任何与 `EMULATRX_RUNS_DIR` 重叠路径；`compose.preview.yaml` 独立挂载 `${EMULATRX_HOST_AUDIT_DIR:-/opt/emulatrx-preview/retention-audit}:/var/lib/emulatrx-retention-audit` 并设为 `/var/lib/emulatrx-retention-audit`，未配置时为 `/tmp/emulatrx-retention-audit/<runs_hash>`，权限 `0700`），按日滚动 `retention_events-YYYY-MM-DD.jsonl`（权限 `0600`，30 天留存）；
   - 若显式配置 `EMULATRX_AUDIT_SALT_FILE`，严格校验非软链、`0400`/`0600` 私密权限与 `32..256` 可打印 ASCII 长度，不合规立即 `AUDIT_SALT_INVALID` 停删；若未显式配置 `EMULATRX_AUDIT_SALT_FILE`，自动在 `0700` `EMULATRX_AUDIT_DIR` 内原子持久化/复用 `0600` 32 字节随机十六进制 `.audit_salt`；
   - 任何物理 `rmtree`/`unlink` 或 `30m` 超时中断写状态前，必须先完成严格 7 字段白名单（`event_utc`、`policy_version`、`event_code`、`reason_code`、`tenant_hash`、`object_hash`、`object_type`）`0600` JSONL 追加与 `os.fsync`——审计或盐异常时 **100% 停删（`0` 次物理删除）**。
3. **`:8602` 与 `:8614` 兼容守卫**：
   - `EMULATRX_SYNTHETIC_INSTANCE_ONLY=0` 且未显式设置 `EMULATRX_FORBIDDEN_LEGACY_ROOTS` 时（标准 `:8602` `compose.preview.yaml` 演示部署），放行 `/opt/emulatrx-preview/data` 挂载路径；
   - `EMULATRX_SYNTHETIC_INSTANCE_ONLY=1`（`:8614` 纯合成隔离实例）或显式设置 `EMULATRX_FORBIDDEN_LEGACY_ROOTS` 时，严格拦截 `/opt/emulatrx-preview` 重叠/软链，且卷外锁 + 卷外审计保障 `verify_volume_blank_or_synthetic` 与旧镜像回滚 100% 零 `SYNTHETIC_VOLUME_CONTAMINATION` 污染。

---

## 5. 验收测试矩阵

- `tests/test_tte_retention_runtime_slice2.py`（12 项假时钟正反、边界、并发与 Web/REST/MCP 集成验收测试，同时兼容无 Web 依赖的 `tte-foundation` 科学计算 CI 与完整 `service` CI）
- `tests/test_tte_retention_dryrun_slice1.py`（`PR #46` 全部 13 项只读 Dry-Run 与 AST 零删除不变量回归）
