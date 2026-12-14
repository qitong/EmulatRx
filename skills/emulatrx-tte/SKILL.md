---
name: emulatrx-tte
description: Run deterministic Target Trial Emulation (TTE) protocol validation, Chinese clinical study design protocol rendering (`render-protocol` / `render_tte_protocol_document`), ClinicalTrials.gov target RCT matching, privacy-safe user cohort ingestion (`user_cohort`), target-RCT simulated cohort rehearsal (`simulated_cohort`), synthetic competing-risks benchmarking (`synthetic_only`), overlap/IPTW diagnostic gating, weighted competing-risks survival analysis (Aalen-Johansen CIF, Fine-Gray sHR, cause-specific Cox csHR, horizon RD/RR_CIF, E-values), bilateral grace-period Clone-Censor-Weight (CCW) immortal-time bias correction (`validate-ccw`, `synth-ccw`, `run-ccw-synthetic`), and study-level public RCT benchmarking (`benchmark-rct` / `benchmark_rct_and_negative_control`) via `python -m emulatrx_tte` or the Dual-Mode Web/MCP Workbench.
---

# `emulatrx-tte` External Agent Execution Contract

Deterministic Python CLI, SDK (`emulatrx_tte`), and Web/MCP Dual-Mode Workbench (`emulatrx_preview`) for seven-element Target Trial Emulation (TTE) and `tte-ccw-v1` grace-period Clone–Censor–Weight (CCW) protocol checking, deterministic Chinese clinical study design protocol export (`protocol_document.md` / `protocol_document.html`), `ClinicalTrials.gov` target RCT matching, propensity/overlap/IPCW diagnostic gating, immortal-time bias correction, weighted competing-risks survival analysis, and public study-level RCT benchmarking.

> **Interactive Researcher Workflow**: When guiding a clinical researcher or trainee through an interactive single-question / single-cohort MCP session with mandatory protocol sign-off checkpoints, load and follow [`skills/emulatrx-tte-guided/SKILL.md`](../emulatrx-tte-guided/SKILL.md).

## 1. Non-Negotiable Provenance, Privacy & Claim Guardrails

Every run explicitly locks one of three `source_mode` (`project_mode`) contracts:

1. **`"synthetic_only"` (default CLI benchmark & `tte-ccw-v1` grace-period CCW)**:
   - Accepts only seeded synthetic cohorts (`SYN-000001..`) across `run-synthetic`, `validate-ccw`, `synth-ccw`, and `run-ccw-synthetic`. Rejects any non-`SYN-*` subject ID (`NON_SYNTHETIC_COHORT_REJECTED`).
   - Enforces `prohibited_claims`: `非真实患者数据`, `非临床疗效证据`, `非因果实证证明`.
2. **`"simulated_cohort"` (no-data target-RCT feasibility rehearsal)**:
   - Aligns treatment arms and follow-up horizons with a matched `ClinicalTrials.gov` target RCT (`emulatrx_tte/rct_matcher.py`), generates a virtual confounded cohort (`SIM-000001..`), and outputs **🟣《目标试验模拟（无数据模拟预演项目）可行性报告》** including a DGP truth vs weighted estimate recovery table (`simulation_recovery_table`).
   - Must never be cited as clinical efficacy or safety evidence.
3. **`"user_cohort"` (de-identified owned-cohort real TTE project)**:
   - Ingests de-identified `.csv` / `.tsv` cohorts via `emulatrx_tte/cohort_ingest.py`, producing a verified `ingest_manifest.json` (recording `input_sha256`, `standardized_cohort_sha256`, column mapping, time unit conversion to days, categorical one-hot encoding, zero-variance/collinear covariate protection, and step-by-step attrition waterfall).
   - Outputs **🟢《真实队列目标试验模拟（真项目）分析报告》**, explicitly stating the four observational causal identification assumptions (`Consistency`, `Conditional Exchangeability / No Unmeasured Confounding`, `Positivity`, `Conditional Non-Informative Censoring`) and residual unmeasured confounding limitations.
   - **Strict LLM Privacy Redline**: Whenever optional LLM assistance (`emulatrx_tte/llm_assist.py`) is enabled, outbound payloads are scrubbed by `sanitize_profile_for_llm` + `assert_llm_payload_privacy_safe` to contain **only column names, inferred types, missingness rates, deduplicated short category labels (<= 20 non-ID labels), and aggregate quantiles/means/SDs — NEVER a single individual patient record or subject ID**. When no LLM key is set, 100% of steps fall back deterministically without error.
4. **Zero hardcoded clinical thresholds & atomic non-overwrite staging**:
   - Read gate thresholds (`max_abs_smd`, `min_ess_ratio`, `positivity_epsilon`, or CCW `max_post_grace_smd`, `max_stabilized_weight`, `min_uncensored_subjects_per_clone`) and evaluation horizons from the validated protocol JSON, pass `--seed` and `--bootstrap-iterations` explicitly, and always pass a **new, non-existent** `--out` directory (`OUTPUT_EXISTS` exits `2`).

## 2. Workflow & CLI Subcommands

Run from the repository root with Python 3.10+ and scientific dependencies (`numpy`, `scipy`, `pandas`, `scikit-learn`, `lifelines`).

### Option A: Single-Command End-to-End Synthetic Benchmark (`run-synthetic`, `source_mode="synthetic_only"`)

```bash
python -m emulatrx_tte run-synthetic \
  --protocol examples/tte_competing_risk_v1.json \
  --seed 42 \
  --cases 800 \
  --weight-method overlap \
  --bootstrap-iterations 200 \
  --out /tmp/tte-run-synthetic
```

### Option B: Owned-Cohort Real TTE Project (`run-user-cohort`, `source_mode="user_cohort"`)

```bash
python -m emulatrx_tte run-user-cohort \
  --cohort /path/to/deidentified_cohort.csv \
  --mapping /path/to/column_mapping.json \
  [--target-rct /path/to/target_rct.json] \
  --weight-method overlap \
  --seed 42 \
  --bootstrap-iterations 100 \
  --out /tmp/tte-user-cohort-run
```

### Option C: No-Data Target-RCT Simulated Rehearsal (`run-simulated`, `source_mode="simulated_cohort"`)

```bash
python -m emulatrx_tte run-simulated \
  --protocol /path/to/simulated_protocol.json \
  [--dgp-params /path/to/sim_dgp.json] \
  --seed 42 \
  --cases 1500 \
  --weight-method overlap \
  --bootstrap-iterations 100 \
  --out /tmp/tte-simulated-run
```

### Option D: Stepwise Staged Pipeline (`validate-protocol` → `synth` → `diagnose` → `estimate`)

```bash
python -m emulatrx_tte validate-protocol \
  --protocol examples/tte_competing_risk_v1.json \
  --out /tmp/tte-step1-protocol

python -m emulatrx_tte synth \
  --protocol /tmp/tte-step1-protocol/normalized_protocol.json \
  --seed 42 --cases 800 \
  --out /tmp/tte-step2-synth

python -m emulatrx_tte diagnose \
  --protocol /tmp/tte-step1-protocol/normalized_protocol.json \
  --cohort /tmp/tte-step2-synth/cohort.csv \
  --weight-method overlap \
  --out /tmp/tte-step3-diagnose

python -m emulatrx_tte estimate \
  --protocol /tmp/tte-step1-protocol/normalized_protocol.json \
  --diagnostics-dir /tmp/tte-step3-diagnose \
  --seed 42 --bootstrap-iterations 200 \
  --censoring-ipcw none \
  --out /tmp/tte-step4-estimate
```

**Completion criterion**: Process exits `0`, `run_manifest.json` exists in `--out`, and every file in `output_sha256` matches its on-disk SHA-256 digest. End-to-end pipelines (`run-synthetic`, `run-simulated`, `run-user-cohort`, `run-ccw-synthetic`) automatically emit `protocol_document.md`, offline self-contained `protocol_document.html`, and the one-page merged offline clinician executive dossier `clinician_executive_dossier.html` into the bundle — **including on `exit 3` diagnostic-gate-blocked runs** (where `clinician_executive_dossier.html` displays a top red gate-blocked banner and 100% omits Tier-3 point estimates, while strictly omitting `estimates.json` / `ccw_estimates.json`).

### Option D2: Standalone Deterministic Chinese Study Design Protocol Export (`render-protocol`) & One-Page Clinician Executive Dossier Export (`export-clinical-summary`)

Render a 5-chapter Chinese《TTE 临床研究设计方案》(`protocol_document.md` + offline `protocol_document.html` + `normalized_protocol.json` + `run_manifest.json`) from either `tte-protocol-v1` or `tte-ccw-v1` without running survival estimation or reading row-level IPD (`ROW_LEVEL_DATA_PROHIBITED` fails closed on any row-level patient arrays):

```bash
python -m emulatrx_tte render-protocol \
  --protocol examples/tte_competing_risk_v1.json \
  [--ingest-manifest /path/to/ingest_manifest.json] \
  [--target-rct /path/to/target_rct.json] \
  --out /tmp/tte-protocol-doc

# Export or re-export a self-contained A4-printable one-page Chinese clinician executive dossier HTML
# (alias: export-executive-dossier; controlled by EMULATRX_ENABLE_EXECUTIVE_DOSSIER, default 1)
python -m emulatrx_tte export-clinical-summary \
  --run-dir /tmp/tte-run-synthetic \
  [--benchmark-json /tmp/tte-benchmark-demo/benchmark_report.json] \
  --out /tmp/clinician_executive_dossier.html

# Compute model-free analytical Ding & VanderWeele 2D (RR_UD, RR_UY) tipping-point contour JSON/SVG
# (S1-Slice 1 only, zero measured-covariate benchmarks; controlled by EMULATRX_ENABLE_TIPPING_CONTOUR, default 1)
python -m emulatrx_tte tipping-contour \
  --rr 0.70 --ci-low 0.58 --ci-high 0.84 \
  [--measure-label "RR_CIF (365d)"] [--horizon-days 365] \
  --out-json /tmp/tipping_point_contour.json \
  --out-svg /tmp/tipping_point_contour.svg

# Or extract read-only from a finished run directory (exits 3 with zero SVG output when upstream gate is blocked)
python -m emulatrx_tte tipping-contour \
  --run-dir /tmp/tte-run-synthetic \
  --out-json /tmp/run_tipping.json \
  --out-svg /tmp/run_tipping.svg
```

### Option E: Bilateral Grace-Period Clone–Censor–Weight (`validate-ccw` / `synth-ccw` / `run-ccw-synthetic`)

Use when treatment initiation occurs within a post-baseline grace window $[0, g]$ (`schemas/tte-ccw-v1.schema.json`) to eliminate immortal-time bias without discarding early $\le g$ events:

```bash
# Validate tte-ccw-v1 protocol JSON (divisible time grid Δ, anti-time-travel covariate rules)
python -m emulatrx_tte validate-ccw \
  --protocol examples/tte_grace_period_ccw_v1.json \
  --out /tmp/ccw-step1-protocol

# Generate seeded synthetic delayed-initiation cohort + counterfactual truth
python -m emulatrx_tte synth-ccw \
  --protocol examples/tte_grace_period_ccw_v1.json \
  --seed 42 \
  --cases 2500 \
  --out /tmp/ccw-step2-synth

# End-to-end bilateral CCW + subject-cluster bootstrap + Chinese SVG preview report
python -m emulatrx_tte run-ccw-synthetic \
  --protocol examples/tte_grace_period_ccw_v1.json \
  --seed 42 \
  --cases 2500 \
  --bootstrap-iterations 200 \
  --out /tmp/ccw-run-synthetic
```

- Baseline-only Strategy 1 uses an unpenalized grace-boundary adherence logistic fit on $T_i > g$, while declared `time_varying_covariates` (`X_tv`) use pooled per-period pre-decision initiation hazards under a no-treatment-confounder-feedback boundary ([`docs/tte-ccw-v1.md`](../../docs/tte-ccw-v1.md)).
- Never call legacy `emulation_utils.adjust_immortal_time_bias` (disabled with `RuntimeError` due to missing grace-period censoring and pooled Cox censoring defects).
- On exit code `3` (`UNCENSORED_BELOW_MIN`, `PRE_TRUNCATION_WEIGHT_EXCEEDED`, `EXCESSIVE_WEIGHT_TRUNCATION`, `MAX_WEIGHT_EXCEEDED`, `ESS_RATIO_BELOW_MIN`, `POST_GRACE_SMD_EXCEEDS_MAX`), `run-ccw-synthetic` writes `ccw_diagnostics.json`, `ccw_attrition.json`, and `run_manifest.json` while **100% omitting** `ccw_estimates.json`. Optional `diagnostic_gates` truncation controls (`max_pre_truncation_weight` defaulting to `max_stabilized_weight`, `min_truncation_quantile_span` defaulting to `0.80`, and `max_truncated_weight_fraction` defaulting to `min(1.0, q_low + (1.0 - q_high) + 0.05)` when `truncate_quantiles` is enabled) are resolved and audited as `effective_*` fields in `ccw_diagnostics.json`.
- Always report `ccw_rd_event1` (`subject_cluster_bootstrap_with_ipcw_refit` 95% CI) alongside `naive_immortal_time_comparison` (`naive_rd` and `immortal_time_bias_rd_inflation = naive_rd - ccw_rd`) and the four mandatory causal identification assumptions.

### Option F: Published-result benchmark and negative-control probe (`benchmark-rct`)

Use only after a TTE gate has passed and PICO-T alignment is exact. Study-level public aggregates only (`ipd_used: false`). Set `EMULATRX_ENABLE_BENCHMARKING=0` to disable the CLI, `POST /api/v1/tte/benchmark` (HTTP 503), and MCP `benchmark_rct_and_negative_control`.

```bash
python -m emulatrx_tte benchmark-rct \
  --synthetic-demo hidden_bias \
  --nct-id NCT01243424 \
  --output-dir /tmp/tte-benchmark-demo
```

Fail-closed codes: `BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION`, `BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH`, `BENCHMARK_BLOCKED_UPSTREAM_DIAGNOSTIC_FAILED`, `BENCHMARK_SCALE_MISMATCH`, `NEGATIVE_CONTROL_BIAS_DETECTED`, `BENCHMARKING_FEATURE_DISABLED`. Every report sets `numerical_proximity_proves_causality` false and `clinical_efficacy_claim_prohibited` true. Contract: [`docs/tte-benchmark-v1.md`](../../docs/tte-benchmark-v1.md).

## 3. Exit Codes & Fail-Closed Gate Rules

| Exit Code | Meaning | Required Agent Action |
| --- | --- | --- |
| `0` | Contract & diagnostic gates passed; full artifacts + `run_manifest.json` atomically published | Parse `estimates.json` / `ccw_estimates.json`, `audit_report.md`, `curves/*.csv`, and verify `run_manifest.json` |
| `2` | `ContractError` (schema violation, `MISSING_TIME_ZERO`, `INVALID_TIME_ZERO`, `POST_TIME_ZERO_ELIGIBILITY`, `POST_LANDMARK_COVARIATE_LEAK`, `INVALID_STRATEGIES`, `UNHANDLED_COMPETING_EVENT`, `UNSUPPORTED_EVALUE_MEASURE`, `MISSING_USER_COHORT_INGEST_MANIFEST`, `PRIVACY_VIOLATION_BLOCKED`, `OUTPUT_EXISTS`, `BENCHMARKING_FEATURE_DISABLED`, `IPD_NOT_ACCEPTED`, etc.) | Stop immediately; inspect the error code + `Hint:` on `stderr` and fix protocol/mapping/arguments before retrying into a new `--out` directory |
| `3` | Statistical / upstream gate blocked (`POSITIVITY_VIOLATION`, `ESS_RATIO_BELOW_MIN`, `SMD_EXCEEDS_MAX`, `ZERO_RISK_SET`, `UNCENSORED_BELOW_MIN`, `PRE_TRUNCATION_WEIGHT_EXCEEDED`, `EXCESSIVE_WEIGHT_TRUNCATION`, `MAX_WEIGHT_EXCEEDED`, `POST_GRACE_SMD_EXCEEDS_MAX`, `UPSTREAM_GATE_NOT_PASSED`, `MISSING_WEIGHTED_COHORT`, `MANIFEST_INTEGRITY_MISMATCH`, `PROTOCOL_DIAGNOSTICS_MISMATCH`, `INGEST_LINEAGE_MISMATCH`) | **Fail closed**: report the diagnostic gate failure from `diagnostics_summary.json` / `ccw_diagnostics.json` / `stderr`. Never fabricate survival estimates, never bypass `diagnose`, and never copy an unverified `weighted_cohort.csv` |

## 4. Mandatory Side-by-Side Competing-Risks Interpretation Rules

When reporting `estimates.json` (`co_presented_comparison_table`) or `audit_report.md`:

1. **Co-present all five core quantities together**: Always report Fine–Gray `sHR` (primary), primary cause-specific `csHR_1`, competing mortality `csHR_2`, primary cumulative incidence `CIF_1(t)` (`RD_1(t)`, `RR_CIF_1(t)`), and competing cumulative incidence `CIF_2(t)` (`RD_2(t)`) side by side relative to reference arm `treatment_strategies[0]`.
2. **Guard against competing-mortality `sHR < 1` misinterpretation**: If competing mortality is elevated (`csHR_2 > 1`, `RD_2(t) > 0`), subjects in the active arm die of the competing cause earlier and remain in the Fine–Gray subdistribution risk set via IPCW weights $\hat{G}(t^-)/\hat{G}(T_i^-)$, depressing `CIF_1(t)` and yielding `sHR < 1` even when primary biological hazard is unchanged (`csHR_1 ≈ 1`). Check `methodological_warnings.competing_mortality_divergence_alert`.
3. **State hazard-ratio selection bias (Hernán 2010)**: Note that `csHR_1` and `csHR_2` condition on remaining event-free up to $t^-$ and remain subject to built-in post-baseline selection bias; anchor absolute magnitude on explicit horizon `RD_1(t)` and `RR_CIF_1(t)`.
4. **Enforce E-value competing-risks boundaries**: Report sensitivity E-values strictly from horizon `RR_CIF_1(t)` (`evalue_rr_cif_point` and `evalue_rr_cif_ci_limit`). Never apply single-event E-value conversions to `sHR`, and never convert competing-risks `csHR` / `HR` when cumulative incidence `> 0.15`.
5. **State censoring & bootstrap variance scope**: When `--censoring-ipcw none` is used, report the arm-conditional independent right-censoring assumption; note that CIF/`RD`/`RR_CIF` bootstrap CIs hold Stage-1 baseline propensity weights fixed (`baseline_propensity_weights: "fixed"`).

For full CLI flags, JSON field schemas, Web/MCP endpoints, and Python SDK signatures, read [`docs/tte-cli-and-agent-contract-v1.md`](../../docs/tte-cli-and-agent-contract-v1.md), [`docs/tte-ccw-v1.md`](../../docs/tte-ccw-v1.md), [`docs/MCP_AGENT_API_DESIGN.html`](../../docs/MCP_AGENT_API_DESIGN.html), and [`docs/FEATURE_API_OVERVIEW.md`](../../docs/FEATURE_API_OVERVIEW.md).

## 5. Agent MCP Suite, Multi-Tenant Upload Tickets & 3-Tier Evidence Ladder

`python -m emulatrx_tte mcp-serve [--runs-dir DIR] [--allow-ingest-dir DIR] [--user-namespace SLUG]` and authenticated `POST /mcp` expose the same **17 core tools**, 6 legacy aliases, and **6 read-only resources** (for interactive 6-station researcher guidance with hard checkpoints, see [`skills/emulatrx-tte-guided/SKILL.md`](../emulatrx-tte-guided/SKILL.md)). The registered 18th tool, `benchmark_rct_and_negative_control`, is execution-gated by `EMULATRX_ENABLE_BENCHMARKING`.

Canonical core tools (17): `parse_research_idea`, `ingest_cohort_session`, `delete_cohort_session`, `search_target_rcts`, `audit_target_rct_alignment`, `draft_tte_protocol`, `render_tte_protocol_document`, `validate_tte_protocol`, `validate_ccw_protocol`, `diagnose_tte_feasibility`, `run_static_or_landmark_tte`, `run_grace_period_ccw`, `get_tte_run_status`, `get_tte_artifact_manifest`, `acknowledge_tte_handback`, `get_tte_result_summary`, `export_tte_artifact`.

Legacy aliases that still resolve (6): `profile_cohort_session`, `start_user_cohort_tte`, `start_simulated_rct_tte`, `start_synthetic_tte`, `get_tte_run`, `read_tte_artifact`.

Read-only resources (6): `emulatrx://schemas/tte-protocol-v1`, `emulatrx://schemas/tte-ccw-v1`, `emulatrx://schemas/tte-benchmark-v1`, `emulatrx://samples/catalog`, `emulatrx://guide/error-and-gate-codes`, `emulatrx://guides/multiuser-upload-and-stages`.

- **Pre-run & post-run Chinese protocol rendering (`render_tte_protocol_document`)**:
  - Pre-run drafting mode: pass `protocol` (`tte-protocol-v1` or `tte-ccw-v1`) OR `design_mode` (`"static" | "landmark" | "grace_period_ccw"`) + `nct_id` / `target_rct` / `session_id` / `pico` / `confirm_*_mismatch` (reusing the exact 4D PICO-T & dual-arm mismatch confirmation gates).
  - Post-run archival mode: pass `run_id` (strictly scoped to the caller's `X-EmulatRx-User` namespace; cross-tenant calls fail closed with `RUN_NOT_FOUND`). Controlled by rollback switch `EMULATRX_ENABLE_PROTOCOL_DOC` (default `1`; `0`/`false` raises `PROTOCOL_DOC_FEATURE_DISABLED`).
- **WorkBuddy multi-tenant `.xlsx`/`.csv`/`.tsv` single-use ticket upload**:
  1. Call `ingest_cohort_session(issue_upload_ticket=True, filename="cohort.xlsx")` with personal `Bearer <USER_TOKEN>` (bound via `EMULATRX_MCP_USER_TOKENS_FILE` to `users/<user_namespace>/` `0700`);
  2. Upload out-of-band within 600s: `curl -X POST "https://<MCP_HOST>/api/sessions/upload-ticket/<ticket_id>" -F "file=@./cohort.xlsx"` (never paste row-level patient records into chat);
  3. Call `ingest_cohort_session(session_id="<session_id>")` to inspect the de-identified column profile, and after run completion (and optional `benchmark_rct_and_negative_control`, which atomically refreshes `clinician_executive_dossier.html` and the Scope-A manifest) pull `clinician_executive_dossier.html` (alias `clinical_summary_report.html`), `tipping_point_contour.json` and `tipping_point_contour.svg` (emitted on passed runs with positive ratio estimates; S1-Slice 1 pure analytical 2D Ding & VanderWeele contour), `protocol_document.md`, `protocol_document.html`, `dualmode_report.html`/`report.html`, `audit_report.md`, `estimates.json`, `cif_curves.csv`, and `run_manifest.json` via `export_tte_artifact` and confirm via `acknowledge_tte_handback`.

When `gate_status == "passed"`, `get_tte_result_summary` includes `clinical_comparison_ladder` (`tier_1_unadjusted_crude`, `tier_2_conventional_ps` with `psm_1to1` and `simple_iptw`, `tier_3_target_trial_emulation`), `what_tte_controlled_beyond_psm` (`headline_progression_zh`, `baseline_confounders_controlled`, `extra_tte_controls`, `clinician_takeaway_zh`), and compact `tipping_point_sensitivity` (`slice: "S1-Slice-1"`, `evalue_point`, `ci_crosses_null`, `evalue_ci_limit`, `measured_covariate_benchmarks_included: false`, mandatory anti-misinterpretation `disclaimer`, and contour artifact references). When the gate is blocked, omit tier-3, `tipping_point_sensitivity`, every tipping-point SVG, and every other point estimate, returning `diagnostics`, `remediation_hints`, and `estimates_omitted_reason` (while `protocol_document.md` and `protocol_document.html` remain exportable for protocol audit).

Run `python -m unittest discover -s tests -v` for the full local suite; the `service` CI job also runs `test_mcp_handback_scope_a.py` for manifest, chunk, and ACK boundaries. Test counts are reported by the runner rather than frozen in this skill.
