# Feature List：`EmulatRx-E` 原子功能清单与验收映射（2026-11-30）

- **关联 PRD**：`docs/EmulatRx-E-Wizard-CCW-PRD-2026-11-30.md`
- **关联议题**：[Issue #27](https://github.com/qitong/EmulatRx/issues/27)
- **分支与基线**：`qitong/emulatrx-e1-wizard-ccw`（切自 `origin/main` @ `004508de46d0408468edb915dc7ef4a14a24ea51`）
- **实施范围锁**：本 PR **仅实施 `EmulatRx-E1`（`8–12 h`, `synthetic_only`）**；`EmulatRx-E2`（单主体 `SYN-*` 双克隆路径可视化，`+6–9 h`）单列于第 2 节暂缓清单，本 PR **零代码实现**。

---

## 1. `EmulatRx-E1` 本 PR 交付原子功能清单（`8–12 h`，`change_class = extension`，`synthetic_only`）

### 1.1 后端只读/合成桥接与安全门禁（零修改 `emulatrx_tte/ccw.py` 数学公式）

| Feature ID | 模块 / 文件 | 原子功能描述 | 错误码 / 状态契约 | 对应单测验收项 |
| --- | --- | --- | --- | --- |
| `E1-BE-01` | `emulatrx_preview/wizard_ccw.py`, `emulatrx_preview/app.py` | 独立环境变量回滚开关 `EMULATRX_ENABLE_WIZARD_CCW`（默认开启；设为 `0`/`false`/`off`/`no` 时隐藏向导入口并阻断 API） | 关闭时 HTTP `503` + `WIZARD_CCW_FEATURE_DISABLED` | `test_wizard_ccw.py::test_negative_4_rollback_switch_and_frozen_files` |
| `E1-BE-02` | `emulatrx_preview/wizard_ccw.py`, `emulatrx_preview/app.py` | 新增向导专用合成宽限期 CCW 端点 `POST /api/v1/tte/ccw/run-synthetic`，接入既有 Web Basic / User Bearer 鉴权、CSRF 同源校验、`runner.execution_slot()` 与 `runner.adopt_ccw_directory()` 命名空间隔离 | 通过时 HTTP `200`（含 `run_id`, `gate_status`, 产物摘要） | `test_wizard_ccw.py::test_positive_1_null_effect_immortal_time_debiasing` |
| `E1-BE-03` | `emulatrx_preview/wizard_ccw.py` | `synthetic_only` 与 `SYN-*` 强制门禁：显式拒绝 `source_mode != "synthetic_only"`、`project_mode != "synthetic_only"`、任何 `session_id`、上传队列载荷或非 `SYN-*` 编号 | 违规返回 HTTP `400` + `SYNTHETIC_ONLY_VIOLATION` | `test_wizard_ccw.py::test_negative_2_real_data_and_non_syn_boundary_blocked` |
| `E1-BE-04` | `emulatrx_preview/wizard_ccw.py` | 宽限期与离散时间网格门禁：校验 `period_length_days > 0`、`0 < grace_period_days < max_followup_days`、评估时点递增且全部被 `period_length_days` 整除；受控约束 `cases`（默认 `1800`）与 `bootstrap_iterations`（默认 `40`） | 非法窗口返回 HTTP `400` + `INVALID_TIMELINE_WINDOW` | `test_wizard_ccw.py::test_negative_1_invalid_grace_period_and_grid_blocked` |
| `E1-BE-05` | `emulatrx_preview/wizard_ccw.py`, `emulatrx_preview/app.py` | 诊断门禁失败关闭（Fail-Closed，`exit_code == 3`）：当触发 `PRE_TRUNCATION_WEIGHT_EXCEEDED` / `ESS_RATIO_BELOW_MIN` / `UNCENSORED_BELOW_MIN` / `POST_GRACE_SMD_EXCEEDS_MAX` 时，API 强制令 `ccw_estimates = null`、`curves = null`、`clinical_comparison_ladder = null`，且 `/runs/{run_id}` 与 `/runs/{run_id}/report` 渲染无点估计红灯阻断诊断视图 | `gate_status == "blocked"`, `ccw_estimates is None` | `test_wizard_ccw.py::test_negative_3_extreme_weight_gate_fail_closed` |

### 1.2 前端五步单焦点可视化向导接入（仅限 `simulated_cohort` 模式）

| Feature ID | 模块 / 文件 | 原子功能描述 | 交互与安全约束 | 对应单测验收项 |
| --- | --- | --- | --- | --- |
| `E1-FE-01` | `emulatrx_preview/dualmode_views.py`, `emulatrx_preview/app.py` | 在 `simulated_cohort` 模式下提供「🧪 合成宽限期 CCW 不朽时间偏倚实验台（`synthetic_only`）」入口切换卡；切换到 `user_cohort` 模式时强制隐藏并复位，严禁对真实队列开放 | `user_cohort` 零入口暴露；受 `wizard_ccw_enabled` 控制 | `test_wizard_ccw.py::test_negative_2_real_data_and_non_syn_boundary_blocked`, `test_negative_4_rollback_switch_and_frozen_files` |
| `E1-FE-02` | `emulatrx_preview/dualmode_views.py` | **第 3 步（协议与宽限期设计）**：提供宽限期 `[0, g]` 滑块与数值框、步长 `Δ`、随访终点、评估时点、场景选择（「零效应检验不朽时间假阳性 `HR=1.0`」/「保护效应验证无偏恢复」）、种子 `seed`、门禁阈值与动态双克隆窗口 SVG；非法宽限期即时红框阻断并锁定第 4/5 步 | 前端即时校验整除与 `0 < g < H` | `test_wizard_ccw.py::test_positive_1_null_effect_immortal_time_debiasing`, `test_negative_1_invalid_grace_period_and_grid_blocked` |
| `E1-FE-03` | `emulatrx_preview/dualmode_views.py` | **第 4 步（双克隆删失与权重门禁诊断）**：渲染 `N → 2N` 双克隆未删失人数漏斗、共享早期事件计数、分臂稳定化 IPCW 权重分位数表、`t=g+` 加权前后 `|SMD|` Love Plot SVG 以及截尾前最大权重 / ESS / 宽限期后 `|SMD|` / 最小未删失人数门禁灯号 | 数据直接取自后端 `ccw_attrition` 与 `ccw_diagnostics` | `test_wizard_ccw.py::test_positive_1_null_effect_immortal_time_debiasing`, `test_negative_3_extreme_weight_gate_fail_closed` |
| `E1-FE-04` | `emulatrx_preview/dualmode_views.py` | **第 5 步（曲线对比、三阶阶梯与 Fail-Closed 横幅）**：常驻醒目 `synthetic_only` 非真实患者/非临床证据横幅；门禁通过时并排渲染「朴素不朽时间假阳性 vs 双侧 CCW 校正 CIF 阶梯 SVG」与三阶对比卡（① 朴素粗分析 → ② 1:1 PSM 残留偏倚 → ③ 双侧 CCW 校正与白话归因）；门禁未通过时渲染红灯阻断横幅且零效应点估计；全动态文本 HTML/XSS 转义 | 零裸 HTML 注入；阻断态零点估计渲染 | `test_wizard_ccw.py::test_positive_2_protective_effect_and_xss_escaping`, `test_negative_3_extreme_weight_gate_fail_closed` |

### 1.3 测试、CI 与文档同步

| Feature ID | 模块 / 文件 | 原子功能描述 | 验收标准 |
| --- | --- | --- | --- |
| `E1-QA-01` | `tests/test_wizard_ccw.py`, `.github/workflows/preview-service.yml` | 新增独立合成测试套件覆盖全部 2 条正例 + 4 条反例，并接入 `.github/workflows/preview-service.yml` 确保 Draft PR 上双工作流自动执行并通过 | 本地全量 `unittest` + GitHub Actions 双工作流全绿 |
| `E1-DOC-01` | `docs/EmulatRx-E-Wizard-CCW-PRD-2026-11-30.md`, `docs/EmulatRx-E-Feature-List-2026-11-30.md` | 落盘 `E1`/`E2` 拆卡 PRD（含真实函数与行号核查、防 ITE 误读文案草案、各自正反验收）与原子 Feature List | 文件落盘于项目 `docs/` 目录 |
| `E1-DOC-02` | `docs/FEATURE_API_OVERVIEW.md`, `docs/FEATURE_API_OVERVIEW.html` | 同步补充 `POST /api/v1/tte/ccw/run-synthetic`、`EMULATRX_ENABLE_WIZARD_CCW` 开关、错误码与 `test_wizard_ccw.py` CI 映射（明确标注 `EmulatRx-E1` 范围） | Markdown 与离线自包含 HTML 内容一致且无外链资源 |

---

## 2. `EmulatRx-E2` 暂缓实现清单（独立增量 `+6–9 h`，本 PR 零代码实现）

| Deferred ID | 拟议模块 | 暂缓功能描述 | 拆卡原因与前置依赖 | 本 PR 状态 |
| --- | --- | --- | --- | --- |
| `E2-DEF-01` | `emulatrx_tte/ccw.py`（只读轨迹导出层） | 从 `clone_and_censor()`（`L1583-1613`）与 `_fit_arm_specific_ipcw_and_aj()`（`L1877-2127`；`R0:L2015`、`W0:L2061`）导出代表性 `SYN-*` 个体双克隆行与期别 `(k, R_k, W_k)` 至 `ccw_subject_trajectories.json`，并写入 `run_manifest.json` `output_sha256` | 当前 `run_grace_period_ccw()` 在 `L3319` 丢弃 `clones_df`（`_`），磁盘无个体轨迹真源（预计 `2.5–3.5 h`） | **暂缓（仅 PRD 规范）** |
| `E2-DEF-02` | `emulatrx_preview/dualmode_views.py`, `app.py` | 只读查询路由与双泳道 `SYN-*` SVG 时间轴组件（切换早期共享事件 / 宽限期内启动 / 逾期未启动三类原型，展示人工删失时刻与期别 IPCW 气泡） | 需新建双泳道个体时间轴交互与无障碍 SVG（预计 `2.5–3.5 h`） | **暂缓（仅 PRD 规范）** |
| `E2-DEF-03` | `emulatrx_preview/dualmode_views.py`, `tests/` | 防个体反事实 / 防 ITE 误读强制安全横幅、禁止单主体疗效差值计算及 `E2-P1..N2` 合成正反单测 | 需启曈先拍板防误读措辞与开放粒度（预计 `1.0–2.0 h`） | **暂缓（仅 PRD 规范）** |

### 待启曈确认清单（`EmulatRx-E2` 启动门禁）
- [ ] **确认 1（开放粒度）**：`E2` 仅展示后端自动遴选的 3 类典型 `SYN-*` 教学原型，还是允许在合成样本前 50 例内自由检索切换？
- [ ] **确认 2（防误读安全文案）**：PRD `4.2` 节「单主体双克隆机制示意声明（非个体疗效预测 / 非 ITE）」横幅措辞及「禁止计算单主体结局差值」硬约束是否通过？
- [ ] **确认 3（门禁阻断联动）**：当总体 CCW 触发阳性/权重门禁阻断（`exit_code == 3`）时，`E2` 单主体泳道是仅保留未加权克隆/删失时刻示意，还是随总体估算一并红灯折叠？
- [ ] **确认 4（排期优先级）**：在 `EmulatRx-E1` 合入后，是否按独立 `+6–9 h` 工时排入 `EmulatRx-E2`？
