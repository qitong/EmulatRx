# EmulatRx-M1b Slice 1：会话 4 小时留存零写入只读巡检工具与 10 组 `SYN-*` 假时钟验证 PRD & Feature List

- **日期**：2026-12-14
- **关联议题**：`Refs #31`（`EmulatRx-M1b` 拆分子范围 `M1b-Slice 1`；保留 `Issue #31` 承载待另行授权的 `M1b-Slice 2` 运行态物理删除与 `B2` 写路径改造）
- **交付产物**：纯标准库只读零写入评估模块与 CLI `emulatrx_preview/retention_dryrun.py`、本机受控维护脚本 `scripts/retention_dryrun.py`、10 组 `SYN-*` 完全合成假时钟测试套件 `tests/test_tte_retention_dryrun_slice1.py`
- **冻结与零冲突红线**：仓库全部既有跟踪文件保持 **0 字节改动**（不动 `emulatrx_preview/tte_runner.py` 留存常量 `86400/100/60`、5 处写路径与 `cleanup()`；不动 `emulatrx_preview/app.py` 与 `emulatrx_preview/mcp_tools.py`，**零 Web HTTP 路由与零 MCP 工具暴露**）；全模块 AST 静态校验 `rmtree` / `unlink` / `remove` / `rmdir` 物理删除调用数严格等于 **`0`**；严禁触碰真实患者数据、冻结旧卷 `/opt/emulatrx-preview` 与任何远端共享宿主机。

---

## 一、治理背景与 `M1b-Slice 1 / Slice 2` 严格边界切分

外部试用会话 `TTL = 4h` 自动留存治理（`qitong/EmulatRx#31`）已完成 `8+3` 项策略参数书面确认，但因涉及脱敏队列运行目录物理擦除与多租户并发配额边界（`change_class = framework`），必须在任何运行态删盘逻辑接入之前，先建立**对数据卷 100% 零写入、零副作用、可跨周期对账且通过全矩阵假时钟正反验证**的离线只读 Dry-Run 巡检能力。

按最小风险正交切片原则，将 `EmulatRx-M1b` 切分为两个严格隔离的实施阶段：

1. **本次唯一交付范围：`M1b-Slice 1`（零删盘纯只读 4h 留存 Dry-Run 评估器、本机 CLI 与合成假时钟验收）**
   - 仅新增独立只读模块 `emulatrx_preview/retention_dryrun.py` 与本机脚本 `scripts/retention_dryrun.py`，输出符合 `emulatrx-retention-dryrun-report-v1` 契约的全长 `64-hex` 加盐零 PII 巡检报告；
   - **硬禁用 `--apply` 物理删除模式**：CLI 必须显式传入 `--dry-run`；凡传入 `--apply` 或未传 `--dry-run`，立即以退出码 `2`（`APPLY_MODE_NOT_ENABLED_IN_SLICE1`）拒绝且 `0` 字节写盘；
   - 纯标准库自包含实现，在仅安装基础科学栈（无 `fastapi` / `starlette` / `mcp`）的 `tte-foundation` CI 环境与完整 `preview-service` 环境中均 100% 独立导入运行。
2. **明确剥离并挂起待审范围：`M1b-Slice 2`（运行态物理删除、`B2` 写路径时间戳补齐与跨进程并发锁）**
   - **本次绝对禁止实现或触碰**：
     - 任何物理擦除调用（`shutil.rmtree`、`os.unlink`、`Path.unlink`）及运行态定时/触发式真删；
     - `emulatrx_preview/tte_runner.py` 5 处用户写路径单租户配额改造、`120 run / 80 session` 运行时 `HTTP 429 QUOTA_EXHAUSTED_PROTECTED` 写入拦截；
     - `B2` 持久化写盘补齐（新建入队同写 `status.queued_utc`、启动/超时中断补写 `status.finished_utc`、会话写入 `session_meta.created_utc` / `last_referenced_utc`、`issue_upload_ticket` 消除无元数据预建空会话目录）；
     - 跨进程 `fcntl.flock` 卷外锁目录（`EMULATRX_RETENTION_LOCK_DIR`）与真删前 `0600` `_audit/retention_events.jsonl` 追加轮转写盘；
   - 上述 `M1b-Slice 2` 改造以及上线前 `>= 24h` 连续观察（`0/0/0/0/0` 准出）、启曈本人手动卷外快照逐字节恢复校验与手动切换开关均保留在 `Issue #31` 后续专项审批中执行。

---

## 二、Feature List 与核心安全契约

### F1. 数据卷严格零写入（Zero-Write Invariant）与旧卷 / 报告落点四步硬守卫
1. **`runs_dir` 严格零写入**：
   - 对 `--runs-dir`（默认读取 `EMULATRX_RUNS_DIR`）仅执行纯只读 `os.lstat`、`os.scandir`（`followlinks=False`）与常规文件只读打开；**`0` 次 `mkdir`、`0` 次 `chmod`、`0` 次 `utime`、`0` 次 `os.replace`、`0` 个锁文件或 `_audit` 目录创建**；
   - 巡检前后 `runs_dir` 全树每一路径的 `(rel_path, st_dev, st_ino, st_mode, st_size, st_mtime_ns, sha256)` 100% 恒等（`summary.actual_deleted_count == 0`、`summary.actual_bytes_written_to_runs_dir == 0`），且执行后通过 `verify_volume_blank_or_synthetic` 零污染校验。
2. **无条件旧卷禁入与软链失败关闭**：
   - 扫描前无条件校验 `runs_dir` 与 `/opt/emulatrx-preview` 及 `EMULATRX_FORBIDDEN_LEGACY_ROOTS` 在词法路径、中间软链映射、`realpath` 与 `(st_dev, st_ino)` 上双向零重叠，并拒绝非系统根软链段（违例退出码 `2`：`FORBIDDEN_LEGACY_ROOT_OVERLAP` / `RUNS_DIR_SYMLINK_BLOCKED`）；
   - 遍历 `runs`、`sessions`、`upload_tickets` 及其子树时发现任何顶层或目录内部符号链接，**`0` 次 `unlink`**，立即记 `decision="FAIL_CLOSED_BLOCK"`、`reason_code="SYMLINK_DETECTED_FAIL_CLOSED"`、`fail_closed_anomalies += 1`、`gate_verdict="FAIL_CLOSED_BLOCKED"`。
3. **`--report-out <path>` 与公开 API `write_dryrun_report_exclusive` 四步隔离及 `0600` 独占新建（退出码 `2`，`0` 字节越界落盘）**：
   - (a) 逐段软链与路径长度校验（拒绝非字符串、含 NUL `\x00`、超长路径组件 `ENAMETOOLONG` 及任何非 `/var`、`/tmp`、`/etc` 系统根严格祖先别名的软链或循环软链，`REPORT_OUT_INVALID` / `REPORT_OUT_SYMLINK_BLOCKED`）；
   - (b) 无论通过 CLI `--report-out` 还是直接调用公开 Python API `write_dryrun_report_exclusive` / `validate_report_out_path`，在 `os.open` 前均无条件解析有效数据卷路径（优先取显式 `runs_dir`，未传时读取 `env` / `os.environ["EMULATRX_RUNS_DIR"]`；若显式 `runs_dir` 与环境变量 `EMULATRX_RUNS_DIR` 均缺失或空白，立即以无链静态异常 `RUNS_DIR_REQUIRED` 失败关闭，`0` 次 `os.open`；若两者同时提供且指向不同目录，则对**两者**同时执行词法、软链映射、`realpath` 与 `(st_dev, st_ino)` 双向零重叠校验，`REPORT_OUT_OVERLAPS_RUNS_DIR`）；
   - (c) 与 `/opt/emulatrx-preview` 及 `EMULATRX_FORBIDDEN_LEGACY_ROOTS` 双向零重叠（`FORBIDDEN_LEGACY_ROOT_OVERLAP`）；
   - (d) 父目录必须已存在（绝不隐式 `mkdir -p`），目标若已存在抛 `OUTPUT_EXISTS`；直接以 `os.open(out_path, O_WRONLY | O_CREAT | O_EXCL, 0o600)` + `fsync` 独占写入（零临时文件、零 `unlink`）。

### F2. 严格命名空间边界、确定性时钟与 `8+3` 判龄 / 配额 / 失败关闭规则
1. **显式命名空间选择与硬锁兼容**：
   - CLI 强制二选一：`--namespace <ns>` 或 `--all-namespaces`（严禁将空串折叠为 `"default"`）；`<ns>` 原始匹配 `^[A-Za-z0-9][A-Za-z0-9._-]{0,62}\Z`（不作 `strip()`）且禁取保留名 `{"users", "sessions", "upload_tickets", "_audit"}`，违例退出码 `2`（`INVALID_USER_NAMESPACE`）；
   - 当 `EMULATRX_SYNTHETIC_INSTANCE_ONLY=1` 时，非 `"default"` 的 `--namespace` 以退出码 `2`（`SYNTHETIC_INSTANCE_ONLY`）阻断。
2. **确定性假时钟注入与零 `st_mtime` 回退**：
   - 支持 Python API `now_utc` 与 CLI `--now-utc <ISO-8601-Z>` 注入确定性 UTC 假时钟（`clock_source="injected_fake_clock"` vs `"system_utc"`）；
   - **在途运行（`queued` / `running` / `adopting`）**：有序读取严格带 UTC 时区的 `status.queued_utc -> status.started_utc`；`<= 1800s`（30m）为 `KEEP_PROTECTED`（`PROTECTED_INFLIGHT_UNDER_30M`），`> 1800s` 为 `WOULD_MARK_INTERRUPTED`（`INFLIGHT_TIMEOUT_30M_WOULD_INTERRUPT`，磁盘 `status.json` 0 改动）；
   - **终态运行（`completed` / `blocked` / `failed` / `interrupted`）**：强制锚定 `status.finished_utc`（缺失、非严格 UTC ISO-8601、早于入队/启动时刻或未来漂移 `> 60s` 一律 `FAIL_CLOSED_SKIP`：`MISSING_OR_INVALID_TERMINAL_TIMESTAMP` / `TIMESTAMP_CLOCK_SKEW_OR_FUTURE`，**严禁回退使用目录 `st_mtime`**）；
   - **范围 A 清单与显式 ACK 联动**：只读重算当前获准工件清单 `manifest_sha256` 并核验 `handback_ack.json` 收据签名与清单一致性——对标刷新（如写入 `benchmark_result.json` 并原子刷新 `clinician_executive_dossier.html` / `run_manifest.json`）变更 `manifest_sha256` 后自动回退为 `pending_ack`，分块读取绝不隐式置 `acked`；`> 86400s`（24h 硬天花板）标 `WOULD_FORCE_EVICT_24H`（`HARD_CAP_24H_FORCED_EVICTION`）；`pending_ack` 在 `<= 14400s`（4h）内 `KEEP_PROTECTED`（`PROTECTED_PENDING_ACK_UNDER_4H`）、超 4h 转 `WOULD_EVICT_TTL`（`EXPIRED_4H_TERMINAL_TTL`）；显式 `acked` 即入可删候选池（`WOULD_EVICT_TTL` / `ACKED_ELIGIBLE_FOR_EVICTION`）并给出 `estimated_reclaim_utc`；
   - **会话（`sessions/<sid>`）双向同租户引用保护**：被同租户任一受保护 run（`status.session_id == sid` 或 `session_meta.run_ids` 含该受保护 run）引用时无条件 `KEEP_PROTECTED`（`PROTECTED_REFERENCED_BY_ACTIVE_OR_UNACKED_RUN`）；未受引用时按 `max(last_referenced_utc, updated_utc, created_utc, 同租户关联终态 run finished_utc)` 判 4h / 24h，缺失 `session_meta.json` 或无合法持久化 UTC 时间戳一律 `FAIL_CLOSED_SKIP`（`MISSING_OR_INVALID_SESSION_TIMESTAMP`，零 `st_mtime` 回退）；
   - **单租户软配额（`100 run / 60 session`）与受保护硬上限（`120 run / 80 session`）**：超软配额时仅从同租户非受保护 `KEEP_WITHIN_TTL` 可删池按确定性时间从老到新补标 `WOULD_EVICT_SOFT_QUOTA`（`SOFT_QUOTA_EVICTABLE_OLDEST`），受保护对象 100% 豁免（`protected_eviction_candidates == 0`）；受保护对象达 `120 / 80` 时置位 `protected_runs_at_or_above_hard_cap` / `protected_sessions_at_or_above_hard_cap` 并统计 `quota_exhausted_protected_namespaces`；
   - **过期未消费上传票据（`upload_tickets/*.json`）**：只读解析 `expires_utc` / `expires_at` 与租户归属，超期票据记 `WOULD_EVICT_TTL`（`EXPIRED_UPLOAD_TICKET_ORPHAN`，`0` 次 `unlink`）。

### F3. 全长 `64-hex` 加盐零 PII 报告契约与热重载紧急止血
1. **盐值校验与零 PII / 零路径输出**：
   - 配置 `EMULATRX_AUDIT_SALT_FILE`（或 `--audit-salt-file`）时强制校验非软链、权限 `0400`/`0600`（零组/其他位）、单行 `32..256` 可打印 ASCII，违例退出码 `2`（`AUDIT_SALT_INVALID`）；未配置时使用进程内一次性 `secrets.token_hex(32)` 内存盐（`salt_mode="ephemeral_dry_run"`，0 写盘）；
   - 输出 JSON 仅含全长 `64-hex` `tenant_hash` / `object_hash` 与白名单枚举，内置序列化自检硬拦截任何 `/` 路径字符与 `SYN-` 主体标识，确保原始租户名、原始 `run_id` / `session_id` / `ticket_id`、文件名与自由文本备注出现次数严格为 **`0`**。
2. **热读取 `EMULATRX_RETENTION_PAUSED` 与 `EMULATRX_RETENTION_CONTROL_FILE` 的两层失败关闭契约**：
   - **第一层（路径契约异常 → 抛无链静态 `RetentionDryRunError`）**：当 `EMULATRX_RETENTION_CONTROL_FILE` 显式存在且为非字符串、全空白串、含 NUL `\x00`、含超长路径组件（`ENAMETOOLONG`）、含任何软链段或循环软链、指向目录等非普通文件，或与 `/opt/emulatrx-preview` / `EMULATRX_FORBIDDEN_LEGACY_ROOTS` 重叠时，与其余路径入口一致直接抛出无链式上下文（`from None`）的静态 `RetentionDryRunError`（`CONTROL_FILE_PATH_INVALID` 或 `FORBIDDEN_LEGACY_ROOT_OVERLAP`），零哨兵与零路径泄露；
   - **第二层（合法普通文件路径上的读取/内容损坏 → 热止血 `retention_paused = true`）**：当 `EMULATRX_RETENTION_CONTROL_FILE` 路径本身是卷外合法非软链普通文件路径，但文件缺失（`FileNotFoundError`）、无权限读取（`PermissionError`）、超长字节、JSON 损坏或布尔字段值非法（如 `{"paused": "maybe"}`）时，严格按规格书第 3.2 节热止血规则返回 `(True, True, ["RETENTION_PAUSED_INVALID_CONTROL_FILE_FAIL_CLOSED"])`，令 `evaluate_retention_dryrun` 输出 `status="paused"`、`retention_paused=True`、`gate_verdict="FAIL_CLOSED_BLOCKED"`（`actual_deleted_count == 0`）。

### F4. `SYN-*` 完全合成离线假时钟验收套件（`tests/test_tte_retention_dryrun_slice1.py`）
- 完整覆盖 `SYN-POS-1..3`、`SYN-BND-1..3`、`SYN-NEG-1..7` 共 13 组确定性假时钟正反测试（含 PR #43/#44/#45 对标与二维翻转等高线工件清单联动致旧 ACK 回退 `pending_ack`、101/61 软配额保护豁免与 120/80 硬上限标记、全量已存在持久化 UTC 时间戳格式/未来漂移/倒序校验与零 `st_mtime` 回退、被受保护运行引用的缺元数据会话失败关闭阻断、逐段中间目录软链与不可读权限 `OSError` 失败关闭阻断、上传票据显式 `user_namespace` 校验、Python API 循环软链/NUL/超长路径及 `write_dryrun_report_exclusive` 环境变量数据卷隔离与零异常链泄露、热止血两层契约与纯合成卷零污染、多线程+多子进程只读并发及 AST 零物理删除静态断言），并由 `tte-foundation` CI（`test_tte_*.py`）自动发现执行。
