# EmulatRx MCP 完整回传：范围 A 契约 PRD

日期：2026-12-04。实施边界：本 PR 只建立可核验的完整回传与显式收妥契约。

## 契约与信任边界

- Agent 在上传前自行保留原输入。服务端不把 `sessions/<sid>/raw/*`、`standardized_cohort.csv` 或 `weighted_cohort.csv` 扩入 `user_cohort` 导出白名单。
- 服务端对全部获准分析工件返回规范清单、完整字节数、完整 SHA-256、媒体类型及 16 KiB 分块提示。内联对标与阴性对照的聚合 JSON 若与有效 run 关联，也须落盘并列入清单。
- Agent 逐件下载、重组、核对大小和 SHA-256 并持久保存后，显式调用幂等 ACK。ACK 是 Agent 的单方声明；字节数与 SHA-256 是可核验证据。服务端绝不根据读取行为猜测 Agent 已保存。
- 计算状态 `state` 为 `queued/running/completed/blocked/failed/interrupted`；回传状态 `handback_state` 为 `not_ready/pending_ack/acked/not_applicable`，两者独立。运行中为 `not_ready`，失败或中断为 `not_applicable`，完成或门禁阻断且没有匹配当前清单的 ACK 为 `pending_ack`。

## 接口

- `get_tte_artifact_manifest(run_id)` / `GET /api/runs/{run_id}/manifest`：仅完成或门禁阻断可用；逐件包含 `name,size_bytes,sha256,media_type,chunk_limit_bytes,required_chunks`，并返回 `artifact_count,total_bytes,manifest_sha256,evidence_note`。摘要覆盖 `run_id,user_namespace,state,gate_status` 和按名称排序的逐件三元组，使用 UTF-8 排序紧凑 JSON。
- `export_tte_artifact(...,mode="base64_chunk",offset,limit)`：同租户锁内只读一次获准工件，基于同一快照计算字节数、完整哈希和最多 16384 字节的分块，可用 `next_offset` 续传直至 `eof`。`mode="text"` 超 200000 字符时显式标记截断；非 UTF-8 文本为 `ARTIFACT_NOT_TEXT`，非法 UTF-8/JSON 为 `ARTIFACT_NOT_JSON`，均提示改用分块模式。
- `acknowledge_tte_handback` / `POST /api/runs/{run_id}/handback-ack`：要求非空字符串 `manifest_sha256`、`client_saved_confirmed is True`、可选 `client_note` 必须为不超过 1000 字符的字符串；若提供 `verified_artifacts`，必须与清单逐件一致。成功写入 0600 原子 ACK 文件；同租户、同 run、同摘要合法重试返回原收据和时间。清单后续变更使旧 ACK 失效并回到 `pending_ack`。
- `get_tte_run_status`、遗留 `get_tte_run` 的完整/压缩分支、`GET /api/dual-runs/{run_id}` 均同时显示计算状态、回传状态、清单摘要与 ACK 收据；HTML 运行页只显示安全转义后的回传状态。不存在或跨租户为 404；未就绪、失败/中断与清单摘要冲突为 409；未确认保存和逐件核验失败为 422；请求字段类型错误（`INVALID_MANIFEST_SHA256`、`INVALID_CLIENT_NOTE`）为 400。新增 MCP 错误 detail 带 `[CODE]` 前缀。

## 非目标与发布门槛

本 PR 不修改 24h 留存、100 run / 60 session 配额及 `cleanup()` 删除策略。仅合入范围 A 不能宣称 20–30 分钟会话已可靠，也不能恢复 `ymadmin` 预览；必须待高影响留存规则 PRD 获启曈亲审、另行实施并验证后再评估。
