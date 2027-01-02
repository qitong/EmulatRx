"""Shared MCP tool and resource registry for stdio and Streamable HTTP."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import tempfile
import time

from emulatrx_tte import (
    SOURCE_MODE_SIMULATED_COHORT,
    SOURCE_MODE_SYNTHETIC_ONLY,
    SOURCE_MODE_USER_COHORT,
    build_simulated_protocol_and_dgp,
    fetch_rct_by_nct,
    generate_sample_cohort_csv_bytes,
    get_llm_status,
    parse_research_idea_pico,
    recommend_column_mapping,
    search_candidate_rcts,
    verify_and_enrich_target_rct,
)
from emulatrx_tte._common import (
    ContractError,
    MAX_USER_COHORT_BYTES,
    is_gformula_enabled,
    is_ltmle_enabled,
    is_sequential_trials_enabled,
    is_transportability_enabled,
)
from emulatrx_tte.ccw import run_ccw_synthetic_pipeline, validate_ccw_protocol_dict
from emulatrx_tte.cohort_ingest import detect_missing_clinical_semantics, ingest_user_cohort
from emulatrx_tte.diagnostics import diagnose_cohort
from emulatrx_tte.executive_dossier import (
    EXECUTIVE_DOSSIER_ALIASES,
    EXECUTIVE_DOSSIER_FILENAME,
    assert_executive_dossier_enabled,
)
from emulatrx_tte.llm_assist import extract_untrusted_Note_forbidden_tokens
from emulatrx_tte.mcp_server import register_subgroup_hte_tool, register_transportability_tool
from emulatrx_tte.protocol import validate_protocol_dict
from emulatrx_tte.protocol_doc import (
    _normalize_any_protocol,
    assert_no_row_level_data,
    assert_protocol_doc_enabled,
    render_protocol_documents,
)
from emulatrx_tte.rct_matcher import (
    CLINICAL_OUTCOME_DOMAINS,
    GENERIC_OPAQUE_OUTCOME_WORDS,
    POPULATION_DOMAIN_TAXONOMY,
    SURROGATE_OUTCOME_DOMAINS,
    audit_study_pico4d_alignment,
    classify_outcome_domains,
    extract_condition_domains,
    normalize_intervention_spec,
)
from emulatrx_tte.sample_cohorts import SAMPLE_COHORT_SPECS, SAMPLE_ID_ALIASES, builtin_syn_sample_digests
from emulatrx_tte.synthetic import generate_synthetic_cohort
from emulatrx_tte.subgroup_hte import assert_subgroup_hte_enabled
from emulatrx_tte.tipping_point import (
    TIPPING_CONTOUR_ARTIFACTS,
    TIPPING_CONTOUR_JSON_FILENAME,
    TIPPING_CONTOUR_SVG_FILENAME,
    assert_tipping_contour_enabled,
    is_tipping_contour_enabled,
)
from .isolation_guard import is_synthetic_instance_only, verify_synthetic_run_dir
from .design_freeze import freeze as _freeze_synthetic_design, preflight as _preflight_synthetic_design, run_frozen as _run_frozen_synthetic_design

ROOT = Path(__file__).resolve().parents[1]
CSV_TEXT_LIMIT = 512 * 1024
CANONICAL_TOOLS = (
    "parse_research_idea",
    "ingest_cohort_session",
    "delete_cohort_session",
    "search_target_rcts",
    "audit_target_rct_alignment",
    "draft_tte_protocol",
    "render_tte_protocol_document",
    "validate_tte_protocol",
    "validate_ccw_protocol",
    "diagnose_tte_feasibility",
    "diagnose_synthetic_design_preflight",
    "freeze_synthetic_design",
    "run_frozen_synthetic_design",
    "run_static_or_landmark_tte",
    "run_grace_period_ccw",
    "run_sequential_target_trials",
    "run_outcome_misclassification_qba",
    "run_exposure_misclassification_qba",
    "run_transportability_iosw",
    "run_gformula_synthetic",
    "run_ltmle_synthetic",
    "cancel_synthetic_run",
    "get_tte_run_status",
    "get_tte_artifact_manifest",
    "acknowledge_tte_handback",
    "get_tte_result_summary",
    "analyze_prespecified_subgroup_hte",
    "export_tte_artifact",
    "benchmark_rct_and_negative_control",
)
LEGACY_TOOL_ALIASES = (
    "profile_cohort_session",
    "start_user_cohort_tte",
    "start_simulated_rct_tte",
    "start_synthetic_tte",
    "get_tte_run",
    "read_tte_artifact",
)
RESOURCE_URIS = (
    "emulatrx://schemas/tte-protocol-v1",
    "emulatrx://schemas/tte-ccw-v1",
    "emulatrx://schemas/tte-benchmark-v1",
    "emulatrx://schemas/tte-sequential-v1",
    "emulatrx://schemas/tte-gformula-v1",
    "emulatrx://schemas/tte-ltmle-v1",
    "emulatrx://schemas/tte-misclassification-v1",
    "emulatrx://schemas/tte-exposure-misclassification-v1",
    "emulatrx://schemas/tte-transportability-v1",
    "emulatrx://samples/catalog",
    "emulatrx://guide/error-and-gate-codes",
    "emulatrx://guides/multiuser-upload-and-stages",
)


def _read_repo_text(*parts: str) -> str:
    path = ROOT.joinpath(*parts)
    return path.read_text(encoding="utf-8")


def _session_view(saved: dict) -> dict:
    profile = saved["profile"]
    semantics = detect_missing_clinical_semantics_from_profile(profile)
    public_profile = {
        "filename": profile.get("filename"),
        "row_count": profile.get("row_count"),
        "column_count": profile.get("column_count"),
        "input_sha256": profile.get("input_sha256"),
        "candidate_treatment_columns": profile.get("candidate_treatment_columns"),
        "candidate_time_columns": profile.get("candidate_time_columns"),
        "candidate_outcome_columns": profile.get("candidate_outcome_columns"),
        "pii_columns_quarantined": semantics["pii_columns_quarantined"],
    }
    interpretation = saved.get("interpretation") or {}
    meta = saved.get("meta") or {}
    return {
        "session_id": saved["session_id"],
        "user_namespace": saved.get("user_namespace") or meta.get("user_namespace") or "default",
        "profile": public_profile,
        "interpretation": {key: value for key, value in interpretation.items() if key != "sanitized_llm_payload"},
        "default_mapping": saved.get("default_mapping"),
        "inferred_pico": {
            "condition": interpretation.get("condition_query_en"),
            "intervention": interpretation.get("intervention_query_en"),
            "comparator": interpretation.get("comparator_query_en"),
            "outcome": interpretation.get("outcome_query_en") or interpretation.get("primary_outcome"),
        },
        "missing_clinical_semantics": semantics["missing_clinical_semantics"],
    }


def detect_missing_clinical_semantics_from_profile(profile: dict) -> dict:
    """Reuse the cohort semantic probe without re-reading row values."""
    import pandas as pd

    columns = profile.get("columns") or []
    frame = pd.DataFrame({str(column.get("name")): [] for column in columns}) if columns else pd.DataFrame()
    return detect_missing_clinical_semantics(frame, profile)


_STATIC_ESS_HINT = "有效样本量过低。减少极端权重协变量，或改用 overlap 并检查组别样本量。"
_CCW_ESS_HINT = "克隆后有效样本不足。延长随访或增大合成样本量后再预检。"


def _remediation(failures: list[dict], *, is_ccw: bool = False) -> list[dict]:
    """Map gate codes to Chinese hints. Static propensity ESS and CCW cloning ESS share a code but not a hint."""
    hints = {
        "POSITIVITY_VIOLATION": "缩小极不平衡的基线协变量，或放宽方案里的 positivity_epsilon 后再预检。",
        "ESS_RATIO_BELOW_MIN": _CCW_ESS_HINT if is_ccw else _STATIC_ESS_HINT,
        "SMD_EXCEEDS_MAX": "加权后仍有协变量 |SMD| 超门限。从方案里去掉该协变量或改用更能重叠的加权。",
        "POST_GRACE_SMD_EXCEEDS_MAX": "宽限期后克隆人群仍不平衡。检查时变协变量是否期后测量，或放宽 max_post_grace_smd。",
    }
    out = []
    for failure in failures or []:
        code = str(failure.get("code"))
        out.append({"code": code, "hint_zh": hints.get(code, "按诊断明细调整方案后重新预检，未过门禁不会输出点估计。"), "detail": failure.get("detail")})
    return out


def register_tools(mcp, runner, *, transport: str = "http", allow_ingest_dirs: list[Path] | None = None) -> None:
    """Register core TTE and subgroup tools, aliases, and resources for HTTP and stdio."""
    allowed = [path.resolve() for path in (allow_ingest_dirs or [])]
    register_subgroup_hte_tool(mcp, runner)
    register_transportability_tool(mcp, runner)

    def _resolve_file(file_path: str) -> Path:
        candidate = Path(file_path).expanduser().resolve()
        if transport != "stdio":
            if not allowed or not any(candidate == root or root in candidate.parents for root in allowed):
                raise ContractError("PATH_TRAVERSAL_BLOCKED", "PATH_TRAVERSAL_BLOCKED: file_path is outside the configured ingest directory")
        if not candidate.is_file():
            raise ContractError("COHORT_FILE_NOT_FOUND", "file_path does not exist")
        return candidate

    def _ingest(
        sample_id: str = "",
        csv_base64: str = "",
        csv_text: str = "",
        file_path: str = "",
        filename: str = "cohort.csv",
        user_note: str = "",
        session_id: str = "",
        issue_upload_ticket: bool = False,
    ) -> dict:
        if is_synthetic_instance_only():
            if (
                issue_upload_ticket
                or file_path.strip()
                or csv_text.strip()
                or csv_base64.strip()
                or user_note.strip()
            ):
                raise ContractError(
                    "SYNTHETIC_INSTANCE_ONLY",
                    "纯合成隔离实例已硬锁关闭外部文件路径、CSV 文本/Base64、单次上传票据与自由文本备注入口；请仅使用内置 SYN-* 样表或已验证合成会话。",
                )
            if session_id.strip() and not sample_id.strip():
                saved = runner.get_session(session_id.strip())
                return _session_view(saved)
            if sample_id.strip():
                raw_sid = sample_id.strip()
                canon_sid = SAMPLE_ID_ALIASES.get(raw_sid, raw_sid)
                if canon_sid not in SAMPLE_COHORT_SPECS:
                    raise ContractError("INVALID_SAMPLE_ID", f"Unknown sample_id: {raw_sid}")
                fname, raw = generate_sample_cohort_csv_bytes(canon_sid, force_syn_ids=True)
                saved = runner.save_session_cohort(
                    raw,
                    fname,
                    session_id=session_id.strip() or None,
                    user_note="",
                    sample_id=canon_sid,
                )
                return _session_view(saved)
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例要求提供内置样表 sample_id 或已核验 SYN-* 会话编号 session_id。",
            )
        if issue_upload_ticket:
            if transport == "stdio":
                raise ContractError("UPLOAD_TICKET_HTTP_ONLY", "issue_upload_ticket is only available on the HTTP MCP server")
            ticket = runner.issue_upload_ticket(filename)
            return {
                "issue_upload_ticket": True,
                "ticket_id": ticket["ticket_id"],
                "session_id": ticket["session_id"],
                "upload_url": f"/api/sessions/upload-ticket/{ticket['ticket_id']}",
                "expires_in_seconds": 600,
                "max_bytes": MAX_USER_COHORT_BYTES,
            }
        if session_id.strip() and not any((sample_id.strip(), csv_base64.strip(), csv_text.strip(), file_path.strip())):
            saved = runner.get_session(session_id.strip())
            return _session_view(saved)
        if sample_id.strip():
            fname, raw = generate_sample_cohort_csv_bytes(sample_id.strip())
        elif file_path.strip():
            path = _resolve_file(file_path.strip())
            raw = path.read_bytes()
            fname = filename if filename != "cohort.csv" else path.name
        elif csv_text.strip():
            raw = csv_text.encode("utf-8")
            if len(raw) > CSV_TEXT_LIMIT:
                raise ContractError("CSV_TEXT_TOO_LARGE", "csv_text exceeds 512 KiB; use file_path or an upload ticket")
            fname = filename
        elif csv_base64.strip():
            raw = base64.b64decode(csv_base64.encode("ascii"), validate=True)
            fname = filename
        else:
            raise ContractError("MISSING_COHORT_INPUT", "Provide file_path, csv_text, csv_base64, sample_id, session_id, or issue_upload_ticket")
        saved = runner.save_session_cohort(raw, fname, user_note=user_note, sample_id=sample_id.strip() or None)
        return _session_view(saved)

    def _wait(run_id: str, wait_seconds: float) -> dict:
        deadline = time.time() + max(0.0, float(wait_seconds))
        status = runner.get(run_id)
        while status.get("state") in ("queued", "running") and time.time() < deadline:
            time.sleep(0.1)
            status = runner.get(run_id)
        return status

    _GENERIC_CONDITION_STOPWORDS = frozenset(
        {
            "",
            "0",
            "1",
            "2",
            "study",
            "studies",
            "protocol",
            "protocols",
            "tte",
            "trial",
            "trials",
            "target",
            "emulation",
            "cohort",
            "cohorts",
            "patient",
            "patients",
            "subject",
            "subjects",
            "participant",
            "participants",
            "adult",
            "adults",
            "human",
            "humans",
            "population",
            "clinical",
            "observational",
            "synthetic",
            "simulated",
            "simulation",
            "rehearsal",
            "preview",
            "benchmark",
            "sample",
            "data",
            "dataset",
            "group",
            "groups",
            "arm",
            "arms",
            "active",
            "control",
            "comparator",
            "placebo",
            "treatment",
            "therapy",
            "baseline",
            "landmark",
            "grace",
            "ccw",
            "with",
            "disease",
            "syndrome",
            "test",
            "demo",
            "example",
            "unknown",
            "unspecified",
            "none",
            "na",
            "研究",
            "方案",
            "目标试验",
            "目标试验模拟",
            "模拟",
            "模拟预演",
            "预演",
            "队列",
            "患者",
            "受试者",
            "人群",
            "成人",
            "合并",
            "临床",
            "合成",
            "教学",
            "示例",
            "测试",
            "基线",
            "地标",
            "宽限期",
            "未指定",
            "未知",
        }
    )

    _GENERIC_OUTCOME_STOPWORDS = GENERIC_OPAQUE_OUTCOME_WORDS | frozenset(
        {
            "study",
            "studies",
            "protocol",
            "protocols",
            "tte",
            "trial",
            "trials",
            "cohort",
            "cohorts",
            "primary_event",
            "competing_event",
            "event_code",
            "duration_day",
            "time_day",
            "time_to_event",
            "survival",
            "analysis",
            "emulation",
            "simulated",
            "simulation",
            "synthetic",
            "rehearsal",
            "preview",
            "benchmark",
            "secondary",
            "rate",
            "change",
            "level",
            "baseline",
            "risk",
            "incidence",
            "composite",
            "first",
            "occurrence",
            "test",
            "demo",
            "example",
            "unknown",
            "unspecified",
            "none",
            "na",
            "研究",
            "方案",
            "目标试验",
            "目标试验模拟",
            "终点",
            "主要终点",
            "主要结局",
            "随访",
            "时间",
            "发生率",
            "风险",
            "基线",
            "复合",
            "模拟",
            "队列",
            "测试",
            "示例",
            "未指定",
            "未知",
        }
    )

    def _clean_substantive_condition(raw_text: str) -> str:
        text = (raw_text or "").strip()
        if not text:
            return ""
        if extract_condition_domains(text):
            return text
        tokens = [
            tok
            for tok in re.findall(r"[A-Za-z]{4,}|[\u4e00-\u9fff]{2,}", text)
            if tok.lower() not in _GENERIC_CONDITION_STOPWORDS
            and not tok.isdigit()
            and not normalize_intervention_spec(tok)["has_specific_agent"]
        ]
        return " ".join(tokens) if tokens else ""

    def _clean_substantive_outcome(raw_text: str) -> str:
        text = (raw_text or "").strip()
        if not text:
            return ""
        clin_doms, surr_doms = classify_outcome_domains(text)
        if clin_doms or surr_doms:
            return text
        tokens = [
            tok
            for tok in re.findall(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2,}", text)
            if tok.lower() not in _GENERIC_OUTCOME_STOPWORDS
            and not tok.isdigit()
            and not normalize_intervention_spec(tok)["has_specific_agent"]
        ]
        return " ".join(tokens) if tokens else ""

    def _resolve_authoritative_target_rct(
        nct_id: str = "",
        target_rct: dict | None = None,
        protocol_rct: dict | None = None,
    ) -> dict | None:
        if target_rct is not None and not isinstance(target_rct, dict):
            raise ContractError("INVALID_TYPE", "INVALID_TYPE: target_rct must be a JSON object when provided")
        arg_nct = nct_id.strip().upper()
        rct_nct = str(target_rct.get("nct_id") or "").strip().upper() if isinstance(target_rct, dict) else ""
        proto_nct = str(protocol_rct.get("nct_id") or "").strip().upper() if isinstance(protocol_rct, dict) else ""

        if isinstance(target_rct, dict) and len(target_rct) > 0 and not rct_nct:
            raise ContractError(
                "UNVERIFIABLE_TARGET_RCT",
                "UNVERIFIABLE_TARGET_RCT: custom target_rct dictionary without a verifiable NCT######## identifier is rejected.",
            )

        provided = [item for item in (arg_nct, rct_nct, proto_nct) if item]
        if not provided:
            return None
        for item in provided:
            if not re.fullmatch(r"NCT[0-9]{8}", item):
                raise ContractError("INVALID_NCT_ID", f"INVALID_NCT_ID: '{item}' must match NCT########.")
        if len(set(provided)) > 1:
            raise ContractError(
                "CONFLICTING_TARGET_RCT_IDS",
                f"CONFLICTING_TARGET_RCT_IDS: conflicting target RCT identifiers supplied across arguments/protocol: {sorted(set(provided))}",
            )

        resolved_nct = provided[0]
        try:
            authoritative = fetch_rct_by_nct(resolved_nct)
        except ContractError as exc:
            raise ContractError(
                "UNVERIFIABLE_TARGET_RCT",
                f"UNVERIFIABLE_TARGET_RCT: target RCT '{resolved_nct}' could not be verified against ClinicalTrials.gov API v2 or the curated catalog ({exc.code}: {exc}).",
            ) from exc
        if not isinstance(authoritative, dict) or not authoritative.get("nct_id"):
            raise ContractError(
                "UNVERIFIABLE_TARGET_RCT",
                f"UNVERIFIABLE_TARGET_RCT: target RCT '{resolved_nct}' returned no verifiable registry metadata.",
            )
        return dict(authoritative)

    def _verify_target_rct_with_substantive_picot(
        authoritative_rct: dict,
        *,
        intervention: str,
        comparator: str,
        target_condition: str,
        target_outcome: str,
        target_followup_days: float | None,
        project_mode: str,
        confirm_arm_mismatch: bool,
        confirm_protocol_mismatch: bool,
        require_followup: bool = True,
    ) -> dict:
        subst_cond = _clean_substantive_condition(target_condition)
        subst_out = _clean_substantive_outcome(target_outcome)
        enriched = verify_and_enrich_target_rct(
            authoritative_rct,
            intervention=intervention,
            comparator=comparator,
            target_condition=subst_cond,
            target_outcome=subst_out,
            target_followup_days=target_followup_days,
            project_mode=project_mode,
            confirm_arm_mismatch=bool(confirm_arm_mismatch),
            confirm_protocol_mismatch=bool(confirm_protocol_mismatch),
        )
        assert enriched is not None

        missing_dims: list[str] = []
        if not subst_cond:
            missing_dims.append("目标疾病/人群（condition）缺失或无可识别临床适应证语义")
        if not subst_out:
            missing_dims.append("主要终点（outcome）缺失或无可识别临床结局语义")
        if require_followup and (target_followup_days is None or float(target_followup_days) <= 0.0):
            missing_dims.append("目标随访时间窗（followup_days）缺失")

        if missing_dims:
            missing_txt = "；".join(missing_dims)
            if not bool(confirm_protocol_mismatch):
                raise ContractError(
                    "PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED",
                    (
                        f"PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED: 引用目标 RCT（{authoritative_rct['nct_id']}）时无法完成四维 PICO-T 对齐核验："
                        f"{missing_txt}。请补充明确的疾病人群与主要临床终点语义，或显式传 confirm_protocol_mismatch=true 仅将其作为局部方案参考框架。"
                    ),
                )
            sem_warn = (
                f"四维 PICO-T 关键语义缺失参考声明（研究者已显式确认 confirm_protocol_mismatch=true）："
                f"对标注册试验 {authoritative_rct['nct_id']} 时存在未指明维度（{missing_txt}），"
                "已强制降级为 protocol_mismatch_reference，仅作局部方案参考框架，绝不可宣称四维完全对齐（protocol_aligned）。"
            )
            enriched = dict(enriched)
            if enriched.get("overall_alignment_status") in (None, "", "protocol_aligned"):
                enriched["overall_alignment_status"] = "protocol_mismatch_reference"
            enriched["is_recommended"] = False
            enriched["requires_protocol_confirmation"] = True
            existing_pw = str(enriched.get("protocol_alignment_warning") or "").strip()
            enriched["protocol_alignment_warning"] = f"{existing_pw}；{sem_warn}" if existing_pw else sem_warn

        return enriched

    def _load_target(nct_id: str = "", target_rct: dict | None = None) -> dict | None:
        return _resolve_authoritative_target_rct(nct_id=nct_id, target_rct=target_rct)

    @mcp.tool(description="Parse a clinical research idea into PICO and ClinicalTrials.gov query terms.")
    def parse_research_idea(
        idea_text: str,
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
    ) -> dict:
        pico = parse_research_idea_pico(idea_text, explicit_comparator=comparator.strip())
        if condition.strip():
            pico["condition_query_en"] = condition.strip()
        if intervention.strip():
            pico["intervention_query_en"] = intervention.strip()
        if comparator.strip():
            pico["comparator_query_en"] = comparator.strip()
            pico["comparator_explicit"] = True
        if outcome.strip():
            pico["primary_outcome"] = outcome.strip()
        return {
            "pico": pico,
            "comparator_explicit": bool(pico.get("comparator_explicit")),
            "ctgov_queries": {
                "query": pico.get("search_query_en", ""),
                "condition": pico.get("condition_query_en", ""),
                "intervention": pico.get("intervention_query_en", ""),
                "comparator": pico.get("comparator_query_en", ""),
                "outcome": pico.get("primary_outcome", ""),
            },
        }

    @mcp.tool(description="Ingest a de-identified cohort from a local file, a small csv_text table, a sample, an existing session, or an HTTP upload ticket.")
    def ingest_cohort_session(
        sample_id: str = "",
        csv_base64: str = "",
        csv_text: str = "",
        file_path: str = "",
        filename: str = "cohort.csv",
        user_note: str = "",
        session_id: str = "",
        issue_upload_ticket: bool = False,
    ) -> dict:
        return _ingest(sample_id, csv_base64, csv_text, file_path, filename, user_note, session_id, issue_upload_ticket)

    @mcp.tool(description="Legacy alias of ingest_cohort_session.")
    def profile_cohort_session(
        sample_id: str = "",
        csv_base64: str = "",
        filename: str = "cohort.csv",
        user_note: str = "",
        csv_text: str = "",
        file_path: str = "",
        session_id: str = "",
    ) -> dict:
        return _ingest(sample_id, csv_base64, csv_text, file_path, filename, user_note, session_id, False)

    @mcp.tool(description="Physically delete a cohort session and every derived run.")
    def delete_cohort_session(session_id: str) -> dict:
        return runner.delete_session(session_id)

    @mcp.tool(description="Search ClinicalTrials.gov API v2, with an explicit offline catalog fallback and five-dimension alignment caps.")
    def search_target_rcts(
        query: str = "",
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
        idea_text: str = "",
        session_id: str = "",
        project_mode: str = "",
        target_followup_days: float = 0,
        max_results: int = 5,
    ) -> dict:
        pico = None
        ctx_summary = None
        sid = session_id.strip()
        cond_in, intr_in, comp_in, out_in = condition.strip(), intervention.strip(), comparator.strip(), outcome.strip()
        if sid and any((cond_in, intr_in, comp_in, out_in)):
            runner.save_session_pico_overrides(sid, condition=cond_in, intervention=intr_in, comparator=comp_in, outcome=out_in)
        if idea_text.strip():
            pico = parse_research_idea_pico(idea_text, explicit_comparator=comp_in)
            query = query or pico["search_query_en"]
            condition = cond_in or pico["condition_query_en"]
            intervention = intr_in or pico["intervention_query_en"]
            comparator = comp_in or pico.get("comparator_query_en", "")
            outcome = out_in or pico.get("primary_outcome", "")
            ctx_summary = pico
        elif sid:
            try:
                sess = runner.get_session(sid)
                interp = sess["interpretation"]
                meta = sess.get("meta") or {}
                ctx_summary = interp
                query = query or interp.get("search_query_en", "")
                condition = cond_in or str(meta.get("override_condition") or interp.get("condition_query_en", ""))
                intervention = intr_in or str(meta.get("override_intervention") or interp.get("intervention_query_en", ""))
                comparator = comp_in or str(meta.get("override_comparator") or interp.get("comparator_query_en", ""))
                outcome = out_in or str(meta.get("override_outcome") or interp.get("outcome_query_en", ""))
            except ContractError as exc:
                if exc.code == "SYNTHETIC_INSTANCE_ONLY":
                    raise
                pass
        forbidden_list = list(runner.get_session_forbidden_values(sid)) if sid else []
        if sid:
            for token in extract_untrusted_Note_forbidden_tokens(f"{query} {condition} {intervention} {comparator} {outcome}"):
                if token not in forbidden_list:
                    forbidden_list.append(token)
        mode = project_mode.strip() or (SOURCE_MODE_USER_COHORT if sid else SOURCE_MODE_SIMULATED_COHORT)
        res = search_candidate_rcts(
            query,
            condition=condition,
            intervention=intervention,
            comparator=comparator,
            outcome=outcome,
            project_mode=mode,
            context_summary=ctx_summary,
            max_results=max(1, min(int(max_results), 8)),
            forbidden_values=tuple(forbidden_list),
            target_followup_days=float(target_followup_days) if target_followup_days else None,
        )
        return {"pico": pico, "llm_status": get_llm_status(), **res}

    @mcp.tool(description="Fetch one NCT record and return the five-dimension PICO-T alignment audit.")
    def audit_target_rct_alignment(
        nct_id: str = "",
        target_rct: dict | None = None,
        session_id: str = "",
        pico: dict | None = None,
        project_mode: str = "",
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
        target_followup_days: float = 0,
    ) -> dict:
        study = _load_target(nct_id, target_rct)
        if study is None:
            raise ContractError("MISSING_TARGET_RCT", "Provide nct_id or target_rct")
        ctx = pico or {}
        if session_id.strip():
            sess = runner.get_session(session_id.strip())
            interp = sess.get("interpretation") or {}
            ctx = {**interp, **ctx}
        audit = audit_study_pico4d_alignment(
            study,
            intervention=intervention or str(ctx.get("intervention_query_en") or ""),
            comparator=comparator or str(ctx.get("comparator_query_en") or ""),
            target_condition=condition or str(ctx.get("condition_query_en") or ""),
            target_outcome=outcome or str(ctx.get("primary_outcome") or ctx.get("outcome_query_en") or ""),
            target_followup_days=float(target_followup_days) if target_followup_days else None,
            project_mode=project_mode or (SOURCE_MODE_USER_COHORT if session_id.strip() else SOURCE_MODE_SIMULATED_COHORT),
        )
        dims = audit.get("dimension_audit") or {}
        return {
            "nct_id": study.get("nct_id"),
            "target_rct": {**study, **audit},
            "design_suitability": (dims.get("design") or {}).get("status", audit.get("design_suitability")),
            "population_alignment": (dims.get("population") or {}).get("status", audit.get("population_alignment")),
            "arm_alignment_status": audit.get("arm_alignment_status"),
            "outcome_alignment": (dims.get("outcome") or {}).get("status", audit.get("outcome_alignment")),
            "followup_alignment": (dims.get("followup") or {}).get("status", audit.get("followup_alignment")),
            "overall_alignment_status": audit.get("overall_alignment_status"),
            "requires_confirmation": bool(audit.get("requires_mismatch_confirmation")),
            "required_confirmation_flag": (
                "confirm_arm_mismatch"
                if audit.get("requires_mismatch_confirmation")
                or audit.get("arm_alignment_status") not in (None, "exact_dual_arm", "single_intervention_matched", "unspecified", "aligned")
                else "confirm_protocol_mismatch"
            ),
            "divergence_explanation_zh": audit.get("protocol_alignment_warning") or audit.get("arm_alignment_warning") or "",
        }

    def _draft_protocol_internal(
        *,
        design_mode: str = "static",
        target_rct: dict | None = None,
        nct_id: str = "",
        session_id: str = "",
        pico: dict | None = None,
        mapping_overrides: dict | None = None,
        confirm_arm_mismatch: bool = False,
        confirm_protocol_mismatch: bool = False,
        project_mode: str = "",
    ) -> tuple[dict, dict | None]:
        if design_mode not in ("static", "landmark", "grace_period_ccw"):
            raise ContractError(
                "INVALID_DESIGN_MODE",
                "design_mode must be 'static', 'landmark', or 'grace_period_ccw'",
            )
        study = _load_target(nct_id, target_rct)
        mode = project_mode or (SOURCE_MODE_USER_COHORT if session_id.strip() else SOURCE_MODE_SIMULATED_COHORT)
        ctx = dict(pico or {})
        mapping = dict(mapping_overrides or {})
        if session_id.strip():
            sess = runner.get_session(session_id.strip())
            mapping = {**sess["default_mapping"], **mapping}
            meta = sess.get("meta") or {}
            interp = dict(sess.get("interpretation") or {})
            if meta.get("override_condition"):
                interp["condition_query_en"] = meta["override_condition"]
            if meta.get("override_intervention"):
                interp["intervention_query_en"] = meta["override_intervention"]
            if meta.get("override_comparator"):
                interp["comparator_query_en"] = meta["override_comparator"]
            if meta.get("override_outcome"):
                interp["outcome_query_en"] = meta["override_outcome"]
            if meta.get("override_target_followup_days") is not None:
                interp["target_followup_days"] = meta["override_target_followup_days"]
            ctx = {**interp, **ctx}
        if study is not None:
            raw_draft_fu = ctx.get("target_followup_days")
            draft_fu = float(raw_draft_fu) if isinstance(raw_draft_fu, (int, float)) and float(raw_draft_fu) > 0 else None
            study = _verify_target_rct_with_substantive_picot(
                study,
                intervention=str(
                    ctx.get("intervention_query_en")
                    or ctx.get("intervention")
                    or ctx.get("active_arm_label")
                    or mapping.get("active_value")
                    or ""
                ),
                comparator=str(
                    ctx.get("comparator_query_en")
                    or ctx.get("comparator")
                    or ctx.get("comparator_arm_label")
                    or mapping.get("comparator_value")
                    or ""
                ),
                target_condition=str(
                    ctx.get("condition_query_en")
                    or ctx.get("condition")
                    or ctx.get("population")
                    or ""
                ),
                target_outcome=str(
                    ctx.get("primary_outcome")
                    or ctx.get("outcome_query_en")
                    or ctx.get("outcome")
                    or ""
                ),
                target_followup_days=draft_fu,
                project_mode=mode,
                confirm_arm_mismatch=bool(confirm_arm_mismatch),
                confirm_protocol_mismatch=bool(confirm_protocol_mismatch),
                require_followup=False,
            )
        if design_mode == "grace_period_ccw":
            protocol = json.loads(_read_repo_text("examples", "tte_grace_period_ccw_v1.json"))
            title_hint = ctx.get("intervention_query_en") or ctx.get("intervention") or ctx.get("search_query_en")
            if title_hint:
                protocol["study_title"] = f"宽限期 CCW 草案：{title_hint}"
            normalized = validate_ccw_protocol_dict(protocol)
            return (
                {
                    "protocol_draft": normalized,
                    "column_mapping": mapping,
                    "design_mode": design_mode,
                    "schema": "tte-ccw-v1",
                },
                study,
            )
        protocol, _dgp = build_simulated_protocol_and_dgp(
            target_rct=study,
            pico=ctx,
            sim_config={"weight_method": mapping.get("weight_method", "overlap")},
        )
        if design_mode == "landmark":
            protocol["time_zero"]["landmark_day"] = int(protocol["time_zero"].get("landmark_day") or 30)
            protocol["assignment_mode"] = "observational_landmark"
        if mode in (SOURCE_MODE_USER_COHORT, SOURCE_MODE_SYNTHETIC_ONLY):
            protocol["project_mode"] = mode
        normalized = validate_protocol_dict(protocol)
        return (
            {
                "protocol_draft": normalized,
                "column_mapping": mapping,
                "design_mode": design_mode,
                "schema": "tte-protocol-v1",
            },
            study,
        )

    @mcp.tool(description="Draft an inspectable static, landmark, or grace-period CCW protocol. Unconfirmed PICO-T mismatch fails closed.")
    def draft_tte_protocol(
        design_mode: str = "static",
        target_rct: dict | None = None,
        nct_id: str = "",
        session_id: str = "",
        pico: dict | None = None,
        mapping_overrides: dict | None = None,
        confirm_arm_mismatch: bool = False,
        confirm_protocol_mismatch: bool = False,
        project_mode: str = "",
    ) -> dict:
        drafted, _study = _draft_protocol_internal(
            design_mode=design_mode,
            target_rct=target_rct,
            nct_id=nct_id,
            session_id=session_id,
            pico=pico,
            mapping_overrides=mapping_overrides,
            confirm_arm_mismatch=confirm_arm_mismatch,
            confirm_protocol_mismatch=confirm_protocol_mismatch,
            project_mode=project_mode,
        )
        return drafted

    @mcp.tool(
        description=(
            "Deterministically render a Chinese clinical TTE study design protocol (Markdown and/or self-contained offline HTML) "
            "before execution (from protocol dict or draft_tte_protocol parameters, enforcing 4D PICO-T / arm mismatch confirmation) "
            "or after execution (from run_id inside the caller's isolated user_namespace). Rejects row-level patient data."
        )
    )
    def render_tte_protocol_document(
        protocol: dict | None = None,
        run_id: str = "",
        design_mode: str = "static",
        target_rct: dict | None = None,
        nct_id: str = "",
        session_id: str = "",
        pico: dict | None = None,
        mapping_overrides: dict | None = None,
        ingest_manifest: dict | None = None,
        confirm_arm_mismatch: bool = False,
        confirm_protocol_mismatch: bool = False,
        project_mode: str = "",
        output_format: str = "both",
    ) -> dict:
        import hashlib

        assert_protocol_doc_enabled()
        fmt = str(output_format or "both").strip().lower()
        if fmt not in ("both", "markdown", "html"):
            raise ContractError("INVALID_OUTPUT_FORMAT", "output_format must be 'both', 'markdown', or 'html'")

        for arg_name, arg_val in (
            ("protocol", protocol),
            ("target_rct", target_rct),
            ("pico", pico),
            ("mapping_overrides", mapping_overrides),
            ("ingest_manifest", ingest_manifest),
        ):
            if arg_val is not None:
                assert_no_row_level_data(arg_val, context=arg_name)

        rid = run_id.strip()
        if is_synthetic_instance_only() and ingest_manifest is not None and not rid:
            allowed_shas = {sha for _f, sha in builtin_syn_sample_digests().values()}
            if not isinstance(ingest_manifest, dict) or str(ingest_manifest.get("input_sha256") or "") not in allowed_shas:
                raise ContractError(
                    "SYNTHETIC_INSTANCE_ONLY",
                    "纯合成隔离实例拒绝渲染未经内置 SYN-* 样表校验的外部 ingest_manifest。",
                )
        if rid:
            run_view = runner.get(rid)
            run_dir = runner._path(rid)
            proto_candidates = (
                run_dir / "bundle" / "normalized_protocol.json",
                run_dir / "protocol_check" / "normalized_protocol.json",
                run_dir / "normalized_protocol.json",
                run_dir / "protocol.json",
            )
            proto_dict = run_view.get("normalized_protocol")
            if not isinstance(proto_dict, dict):
                for p_cand in proto_candidates:
                    if os.path.lexists(p_cand):
                        runner._assert_run_artifact_contained(run_dir, p_cand)
                        if p_cand.is_file():
                            proto_dict = json.loads(p_cand.read_text(encoding="utf-8"))
                            break
            if not isinstance(proto_dict, dict):
                raise ContractError("PROTOCOL_NOT_READY", "Run has not materialized normalized_protocol.json yet")

            ing_path = run_dir / "bundle" / "ingest_manifest.json"
            if os.path.lexists(ing_path):
                runner._assert_run_artifact_contained(run_dir, ing_path)
            eff_ingest = (
                json.loads(ing_path.read_text(encoding="utf-8"))
                if ing_path.is_file() and not ing_path.is_symlink()
                else ingest_manifest
            )
            status_disk = runner._status(run_dir)
            rct_path = run_dir / "target_rct.json"
            if os.path.lexists(rct_path):
                runner._assert_run_artifact_contained(run_dir, rct_path)
            eff_rct = (
                json.loads(rct_path.read_text(encoding="utf-8"))
                if rct_path.is_file() and not rct_path.is_symlink()
                else (run_view.get("target_rct") if isinstance(run_view.get("target_rct"), dict) else None)
            )
            bundle = render_protocol_documents(
                proto_dict,
                ingest_manifest=eff_ingest,
                target_rct=eff_rct,
                confirm_arm_mismatch=bool(status_disk.get("confirm_arm_mismatch") is True),
                confirm_protocol_mismatch=bool(status_disk.get("confirm_protocol_mismatch") is True),
            )
            md_disk = run_dir / "protocol_document.md"
            html_disk = run_dir / "protocol_document.html"
            if os.path.lexists(md_disk):
                runner._assert_run_artifact_contained(run_dir, md_disk)
                if md_disk.is_file():
                    md_raw = md_disk.read_bytes()
                    bundle["markdown"] = md_raw.decode("utf-8")
                    bundle["markdown_sha256"] = hashlib.sha256(md_raw).hexdigest()
            if os.path.lexists(html_disk):
                runner._assert_run_artifact_contained(run_dir, html_disk)
                if html_disk.is_file():
                    html_raw = html_disk.read_bytes()
                    bundle["html"] = html_raw.decode("utf-8")
                    bundle["html_sha256"] = hashlib.sha256(html_raw).hexdigest()
        elif protocol is not None:
            schema, _design_norm, _src_norm, norm_proto = _normalize_any_protocol(protocol)
            proto_rct = (
                norm_proto.get("target_rct")
                if schema == "tte-protocol-v1" and isinstance(norm_proto.get("target_rct"), dict)
                else None
            )
            eff_rct = _resolve_authoritative_target_rct(
                nct_id=nct_id,
                target_rct=target_rct,
                protocol_rct=proto_rct,
            )

            if eff_rct is not None:
                ctx = dict(pico or {})
                ing_col_map = (
                    dict(ingest_manifest["column_mapping"])
                    if isinstance(ingest_manifest, dict) and isinstance(ingest_manifest.get("column_mapping"), dict)
                    else {}
                )
                mapping = {**ing_col_map, **dict(mapping_overrides or {})}
                if session_id.strip():
                    sess = runner.get_session(session_id.strip())
                    mapping = {**sess["default_mapping"], **mapping}
                    meta = sess.get("meta") or {}
                    interp = dict(sess.get("interpretation") or {})
                    if meta.get("override_condition"):
                        interp["condition_query_en"] = meta["override_condition"]
                    if meta.get("override_intervention"):
                        interp["intervention_query_en"] = meta["override_intervention"]
                    if meta.get("override_comparator"):
                        interp["comparator_query_en"] = meta["override_comparator"]
                    if meta.get("override_outcome"):
                        interp["outcome_query_en"] = meta["override_outcome"]
                    if meta.get("override_target_followup_days") is not None:
                        interp["target_followup_days"] = meta["override_target_followup_days"]
                    ctx = {**interp, **ctx}

                if schema == "tte-protocol-v1":
                    comp_s = norm_proto["treatment_strategies"][0]
                    act_list = norm_proto["treatment_strategies"][1:]
                    proto_comp = " ".join(
                        str(x).strip() for x in (comp_s.get("label", ""), comp_s.get("description", "")) if str(x).strip()
                    ).strip()
                    proto_intr = " / ".join(
                        " ".join(str(x).strip() for x in (s.get("label", ""), s.get("description", "")) if str(x).strip()).strip()
                        for s in act_list
                    ).strip()
                    proto_fu = max(float(h) for h in norm_proto["followup"]["horizon_days"])
                    elig_descs = [
                        str(c.get("description") or "")
                        for c in (
                            *norm_proto["eligibility"]["inclusion_criteria"],
                            *norm_proto["eligibility"]["exclusion_criteria"],
                        )
                    ]
                    cov_descs = [str(c.get("description") or "") for c in norm_proto.get("covariates") or []]
                    proto_cond_blob = " ".join(
                        [norm_proto["study_title"], str(norm_proto["time_zero"].get("description") or ""), *elig_descs, *cov_descs]
                    )
                    proto_out_blob = " ".join(
                        [norm_proto["study_title"], str(mapping.get("outcome_column") or mapping.get("event_col") or "")]
                    )
                else:
                    act_s = norm_proto["treatment_strategies"]["initiate_within_grace"]
                    comp_s = norm_proto["treatment_strategies"]["never_initiate_within_grace"]
                    proto_intr = str(act_s.get("description") or "").strip()
                    proto_comp = str(comp_s.get("description") or "").strip()
                    proto_fu = float(norm_proto["grace_period_spec"]["max_followup_days"])
                    elig_descs = [
                        str(x)
                        for x in (
                            norm_proto["eligibility"].get("inclusion_criteria", [])
                            + norm_proto["eligibility"].get("exclusion_criteria", [])
                        )
                    ]
                    cov_descs = [
                        str(c.get("description") or "")
                        for c in (norm_proto.get("covariates") or {}).get("baseline_covariates", [])
                    ]
                    proto_cond_blob = " ".join([norm_proto["study_title"], *elig_descs, *cov_descs])
                    proto_out_blob = " ".join(
                        [norm_proto["study_title"], str(norm_proto["outcomes"].get("primary_outcome_description") or "")]
                    )

                _pop_canon = {dom_id: trigs[0] for dom_id, _, trigs in POPULATION_DOMAIN_TAXONOMY}
                _clin_canon = {cid: trigs[0] for cid, _, trigs in CLINICAL_OUTCOME_DOMAINS}
                _surr_canon = {sid: trigs[0] for sid, _, trigs in SURROGATE_OUTCOME_DOMAINS}

                cond_doms = extract_condition_domains(proto_cond_blob)
                derived_cond = " ".join(_pop_canon[d] for d in sorted(cond_doms) if d in _pop_canon)
                out_clin, out_surr = classify_outcome_domains(proto_out_blob)
                derived_out = " ".join(
                    [
                        *(_clin_canon[d] for d in sorted(out_clin) if d in _clin_canon),
                        *(_surr_canon[d] for d in sorted(out_surr) if d in _surr_canon),
                    ]
                )

                explicit_cond = _clean_substantive_condition(
                    str(ctx.get("condition_query_en") or ctx.get("condition") or ctx.get("population") or "")
                )
                explicit_out = _clean_substantive_outcome(
                    str(ctx.get("primary_outcome") or ctx.get("outcome_query_en") or ctx.get("outcome") or "")
                )
                eff_intr = str(
                    ctx.get("intervention_query_en")
                    or ctx.get("intervention")
                    or ctx.get("active_arm_label")
                    or mapping.get("active_value")
                    or proto_intr
                ).strip()
                eff_comp = str(
                    ctx.get("comparator_query_en")
                    or ctx.get("comparator")
                    or ctx.get("comparator_arm_label")
                    or mapping.get("comparator_value")
                    or proto_comp
                ).strip()
                eff_cond = explicit_cond or derived_cond
                eff_out = explicit_out or derived_out
                raw_fu = ctx.get("target_followup_days")
                eff_fu = float(raw_fu) if isinstance(raw_fu, (int, float)) and float(raw_fu) > 0 else proto_fu

                eff_rct = _verify_target_rct_with_substantive_picot(
                    eff_rct,
                    intervention=eff_intr,
                    comparator=eff_comp,
                    target_condition=eff_cond,
                    target_outcome=eff_out,
                    target_followup_days=eff_fu,
                    project_mode=SOURCE_MODE_USER_COHORT,
                    confirm_arm_mismatch=bool(confirm_arm_mismatch),
                    confirm_protocol_mismatch=bool(confirm_protocol_mismatch),
                    require_followup=True,
                )
                if schema == "tte-protocol-v1":
                    po0 = (eff_rct.get("primary_outcomes") or [{}])[0]
                    trct_updated: dict = {
                        "nct_id": str(eff_rct["nct_id"]),
                        "brief_title": str(eff_rct.get("brief_title") or eff_rct["nct_id"]),
                        "record_url": str(eff_rct.get("record_url") or f"https://clinicaltrials.gov/study/{eff_rct['nct_id']}"),
                        "source": str(eff_rct.get("source") or "clinicaltrials_gov_api_v2"),
                        "receipt_sha256": str(eff_rct.get("receipt_sha256") or ""),
                        "primary_outcome_measure": str(po0.get("measure") or ""),
                        "primary_outcome_timeframe": str(po0.get("timeFrame") or ""),
                    }
                    for warn_k in (
                        "arm_alignment_status",
                        "arm_alignment_warning",
                        "overall_alignment_status",
                        "protocol_alignment_warning",
                    ):
                        if eff_rct.get(warn_k):
                            trct_updated[warn_k] = str(eff_rct[warn_k])
                    norm_proto = {**norm_proto, "target_rct": trct_updated}

            bundle = render_protocol_documents(
                norm_proto,
                ingest_manifest=ingest_manifest,
                target_rct=eff_rct,
                confirm_arm_mismatch=bool(confirm_arm_mismatch),
                confirm_protocol_mismatch=bool(confirm_protocol_mismatch),
            )
        else:
            drafted, enriched_study = _draft_protocol_internal(
                design_mode=design_mode,
                target_rct=target_rct,
                nct_id=nct_id,
                session_id=session_id,
                pico=pico,
                mapping_overrides=mapping_overrides,
                confirm_arm_mismatch=confirm_arm_mismatch,
                confirm_protocol_mismatch=confirm_protocol_mismatch,
                project_mode=project_mode,
            )
            bundle = render_protocol_documents(
                drafted["protocol_draft"],
                ingest_manifest=ingest_manifest,
                target_rct=enriched_study,
                confirm_arm_mismatch=bool(confirm_arm_mismatch),
                confirm_protocol_mismatch=bool(confirm_protocol_mismatch),
            )

        return {
            "schema": bundle["schema"],
            "design_mode": bundle["design_mode"],
            "source_mode": bundle["source_mode"],
            "study_title": bundle["study_title"],
            "protocol_sha256": bundle["protocol_sha256"],
            "output_format": fmt,
            "markdown": bundle["markdown"] if fmt in ("markdown", "both") else None,
            "html": bundle["html"] if fmt in ("html", "both") else None,
            "markdown_sha256": bundle["markdown_sha256"],
            "html_sha256": bundle["html_sha256"],
            "normalized_protocol": bundle["normalized_protocol"],
            "run_id": rid or None,
            "user_namespace": runner._namespace(),
        }

    @mcp.tool(description="Validate and normalize a seven-element static or landmark TTE protocol.")
    def validate_tte_protocol(protocol: dict, session_id: str = "") -> dict:
        normalized = validate_protocol_dict(protocol)
        checked = runner.validate(normalized)
        return {
            "valid": True,
            "status": "valid",
            "violations": [],
            "source_mode": checked.get("project_mode", checked.get("source_mode", "synthetic_only")),
            "normalized_protocol": checked,
            "session_id": session_id or None,
        }

    @mcp.tool(description="Validate a tte-ccw-v1 bilateral grace-period protocol.")
    def validate_ccw_protocol(ccw_protocol: dict) -> dict:
        try:
            normalized = validate_ccw_protocol_dict(ccw_protocol)
        except ContractError as exc:
            return {"valid": False, "violations": [{"code": exc.code, "message": str(exc)}]}
        grace = float(normalized["grace_period_spec"]["grace_period_days"])
        delta = float(normalized["grace_period_spec"]["period_length_days"])
        return {
            "valid": True,
            "violations": [],
            "normalized_protocol": normalized,
            "person_period_grid": {"m_g": int(round(grace / delta)), "K": int(round(float(normalized["grace_period_spec"]["max_followup_days"]) / delta))},
            "no_treatment_confounder_feedback_boundary_zh": "期前时变协变量只使用决策前测量；存在治疗-混杂反馈时，本 P1 引擎的分臂 IPCW 不再识别边际策略效应。",
        }

    @mcp.tool(description="Run eligibility, weighting, ESS, and balance gates without the survival bootstrap.")
    def diagnose_tte_feasibility(
        protocol: dict | None = None,
        session_id: str = "",
        column_mapping: dict | None = None,
        sim_config: dict | None = None,
        project_mode: str = "",
    ) -> dict:
        cfg = sim_config or {}
        with tempfile.TemporaryDirectory(prefix="emulatrx-diagnose-") as tmp:
            work = Path(tmp)
            if session_id.strip():
                sess = runner.get_session(session_id.strip())
                mapping = {**(sess.get("default_mapping") or {}), **(column_mapping or {})}
                ingest_user_cohort(sess["cohort_path"], mapping, out_dir=work / "ingest")
                protocol_path = work / "ingest" / "normalized_protocol.json"
                cohort_path = work / "ingest" / "standardized_cohort.csv"
            else:
                draft = protocol
                if draft is None:
                    draft, dgp = build_simulated_protocol_and_dgp(sim_config=cfg)
                    (work / "dgp.json").write_text(json.dumps(dgp), encoding="utf-8")
                else:
                    dgp = None
                normalized = validate_protocol_dict(draft)
                protocol_path = work / "protocol.json"
                protocol_path.write_text(json.dumps(normalized), encoding="utf-8")
                generate_synthetic_cohort(
                    protocol_path,
                    seed=int(cfg.get("seed", 1)),
                    cases=int(cfg.get("cases", 400)),
                    out_dir=work / "synth",
                    dgp_params_path=(work / "dgp.json") if dgp is not None else None,
                    id_prefix="SYN" if is_synthetic_instance_only() else ("SIM" if project_mode == SOURCE_MODE_SIMULATED_COHORT or normalized.get("project_mode") == SOURCE_MODE_SIMULATED_COHORT else "SYN"),
                )
                cohort_path = work / "synth" / "cohort.csv"
            summary, code = diagnose_cohort(
                protocol_path,
                cohort_path,
                weight_method=str((column_mapping or cfg).get("weight_method") or "overlap"),
                out_dir=work / "diag",
            )
            attrition_path = work / "diag" / "attrition_table.csv"
            balance_path = work / "diag" / "balance_diagnostics.csv"
            import csv

            waterfall = list(csv.DictReader(attrition_path.read_text(encoding="utf-8").splitlines()))
            smd_table = list(csv.DictReader(balance_path.read_text(encoding="utf-8").splitlines()))
        return {
            "gate_status": "passed" if code == 0 else "blocked",
            "waterfall": waterfall,
            "smd_table": smd_table,
            "weight_summary": {
                "weight_method": summary.get("weight_method"),
                "ess_diagnostics": summary.get("ess_diagnostics"),
                "max_abs_smd_unweighted": summary.get("max_abs_smd_unweighted"),
                "max_abs_smd_weighted": summary.get("max_abs_smd_weighted"),
                "propensity_diagnostics": summary.get("propensity_diagnostics"),
            },
            "remediation_hints": _remediation(summary.get("gate_failures") or []),
            "diagnostics": summary,
        }

    @mcp.tool(description="Diagnostic-only preflight for a built-in SYN design; returns a server receipt without effect estimates.")
    def diagnose_synthetic_design_preflight(
        protocol: dict, design_declarations: dict, design_id: str = "", seed: int = 42, cases: int = 800,
    ) -> dict:
        payload = {"protocol": protocol, "design_declarations": design_declarations, "seed": seed, "cases": cases}
        if design_id:
            payload["design_id"] = design_id
        return _preflight_synthetic_design(runner, payload)

    @mcp.tool(description="Human-confirm a passed SYN preflight and append an immutable frozen design version.")
    def freeze_synthetic_design(preflight_id: str, human_confirmed: bool) -> dict:
        return _freeze_synthetic_design(runner, {"preflight_id": preflight_id, "human_confirmed": human_confirmed})

    @mcp.tool(description="Start a SYN effect run from a server-owned frozen design digest only.")
    def run_frozen_synthetic_design(design_id: str, frozen_protocol_sha256: str, bootstrap_iterations: int = 20) -> dict:
        return _run_frozen_synthetic_design(runner, {
            "design_id": design_id, "frozen_protocol_sha256": frozen_protocol_sha256,
            "bootstrap_iterations": bootstrap_iterations,
        })

    @mcp.tool(description="Run static or landmark TTE for a user cohort, a simulated cohort, or the synthetic benchmark.")
    def run_static_or_landmark_tte(
        project_mode: str = "synthetic_benchmark",
        protocol: dict | None = None,
        session_id: str = "",
        column_mapping: dict | None = None,
        nct_id: str = "",
        target_rct: dict | None = None,
        idea_text: str = "",
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
        cases: int = 800,
        seed: int = 42,
        bootstrap_iterations: int = 20,
        weight_method: str = "overlap",
        confounding_strength: str = "medium",
        effect_direction: str = "protective_moderate",
        competing_rate_level: str = "medium",
        confirm_arm_mismatch: bool = False,
        confirm_protocol_mismatch: bool = False,
        wait_seconds: float = 5.0,
    ) -> dict:
        mode = project_mode
        if mode in ("synthetic_benchmark", "synthetic_only"):
            if protocol is None:
                raise ContractError("MISSING_PROTOCOL", "synthetic runs require protocol")
            started = runner.start(protocol, cases=int(cases), seed=int(seed), bootstrap_iterations=int(bootstrap_iterations), weight_method=weight_method)
        elif mode in (SOURCE_MODE_SIMULATED_COHORT, "simulated_cohort"):
            pico = parse_research_idea_pico(idea_text, explicit_comparator=comparator.strip()) if idea_text.strip() else None
            study = _load_target(nct_id, target_rct)
            started = runner.start_simulated_cohort(
                target_rct=study,
                pico=pico,
                idea_text=idea_text,
                condition=condition,
                intervention=intervention,
                comparator=comparator,
                outcome=outcome,
                sim_config={
                    "cases": int(cases),
                    "confounding_strength": confounding_strength,
                    "effect_direction": effect_direction,
                    "competing_rate_level": competing_rate_level,
                    "weight_method": weight_method,
                    "seed": int(seed),
                    "bootstrap_iterations": int(bootstrap_iterations),
                },
                confirm_arm_mismatch=confirm_arm_mismatch,
                confirm_protocol_mismatch=confirm_protocol_mismatch,
            )
        else:
            if not session_id.strip():
                raise ContractError("MISSING_SESSION", "user_cohort runs require session_id")
            sess = runner.get_session(session_id.strip())
            study = _load_target(nct_id, target_rct)
            mapping = column_mapping or recommend_column_mapping(sess["profile"], target_rct=study)
            started = runner.start_user_cohort(
                session_id.strip(),
                mapping,
                target_rct=study,
                seed=int(seed),
                bootstrap_iterations=int(bootstrap_iterations),
                weight_method=weight_method,
                condition_override=condition,
                intervention_override=intervention,
                comparator_override=comparator,
                outcome_override=outcome,
                confirm_arm_mismatch=confirm_arm_mismatch,
                confirm_protocol_mismatch=confirm_protocol_mismatch,
            )
        status = _wait(started["run_id"], wait_seconds)
        return {"run_id": started["run_id"], "state": status.get("state"), "gate_status": status.get("gate_status"), "project_mode": status.get("project_mode"), "status": status}

    @mcp.tool(description="Legacy alias: start a synthetic benchmark run.")
    def start_synthetic_tte(protocol: dict, cases: int = 2000, seed: int = 42, bootstrap_iterations: int = 100) -> dict:
        return runner.start(protocol, cases=cases, seed=seed, bootstrap_iterations=bootstrap_iterations)

    @mcp.tool(description="Legacy alias: start a no-data simulated target-RCT rehearsal.")
    def start_simulated_rct_tte(
        nct_id: str = "",
        idea_text: str = "",
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
        cases: int = 1200,
        confounding_strength: str = "medium",
        effect_direction: str = "protective_moderate",
        competing_rate_level: str = "medium",
        weight_method: str = "overlap",
        seed: int = 42,
        bootstrap_iterations: int = 80,
        confirm_arm_mismatch: bool = False,
        confirm_protocol_mismatch: bool = False,
    ) -> dict:
        return run_static_or_landmark_tte(
            project_mode="simulated_cohort",
            nct_id=nct_id,
            idea_text=idea_text,
            condition=condition,
            intervention=intervention,
            comparator=comparator,
            outcome=outcome,
            cases=cases,
            confounding_strength=confounding_strength,
            effect_direction=effect_direction,
            competing_rate_level=competing_rate_level,
            weight_method=weight_method,
            seed=seed,
            bootstrap_iterations=bootstrap_iterations,
            confirm_arm_mismatch=confirm_arm_mismatch,
            confirm_protocol_mismatch=confirm_protocol_mismatch,
            wait_seconds=0,
        )

    @mcp.tool(description="Legacy alias: start an owned-cohort TTE run.")
    def start_user_cohort_tte(
        session_id: str,
        mapping: dict | None = None,
        nct_id: str = "",
        condition: str = "",
        intervention: str = "",
        comparator: str = "",
        outcome: str = "",
        weight_method: str = "overlap",
        seed: int = 42,
        bootstrap_iterations: int = 80,
        confirm_arm_mismatch: bool = False,
        confirm_protocol_mismatch: bool = False,
    ) -> dict:
        return run_static_or_landmark_tte(
            project_mode="user_cohort",
            session_id=session_id,
            column_mapping=mapping,
            nct_id=nct_id,
            condition=condition,
            intervention=intervention,
            comparator=comparator,
            outcome=outcome,
            weight_method=weight_method,
            seed=seed,
            bootstrap_iterations=bootstrap_iterations,
            confirm_arm_mismatch=confirm_arm_mismatch,
            confirm_protocol_mismatch=confirm_protocol_mismatch,
            wait_seconds=0,
        )

    @mcp.tool(description="Run a synthetic bilateral grace-period clone-censor-weight analysis and persist the run directory.")
    def run_grace_period_ccw(
        ccw_protocol: dict | None = None,
        synthetic_scenario: str = "null_effect",
        seed: int = 42,
        cases: int = 800,
        bootstrap_replicates: int = 20,
        session_id: str = "",
    ) -> dict:
        protocol = ccw_protocol or json.loads(_read_repo_text("examples", "tte_grace_period_ccw_v1.json"))
        dgp = {"true_log_hr_event1": 0.0, "true_log_hr_event2": 0.0} if synthetic_scenario == "null_effect" else (
            {"true_log_hr_event1": -0.45, "true_log_hr_event2": 0.0} if synthetic_scenario == "protective_effect" else None
        )
        if synthetic_scenario not in ("null_effect", "protective_effect", "custom") and ccw_protocol is None:
            raise ContractError("INVALID_CCW_SCENARIO", "synthetic_scenario must be null_effect, protective_effect, or custom")
        with runner.execution_slot(), tempfile.TemporaryDirectory(prefix="emulatrx-ccw-") as tmp:
            out = Path(tmp) / "out"
            result, code = run_ccw_synthetic_pipeline(
                protocol,
                seed=int(seed),
                n_cases=int(cases),
                out_dir=out,
                bootstrap_iterations=int(bootstrap_replicates),
                dgp_params=dgp,
            )
            status = runner.adopt_ccw_directory(
                out,
                gate_status="passed" if code == 0 else "blocked",
                seed=int(seed),
                case_count=int(cases),
                session_id=session_id or None,
            )
        return {"run_id": status["run_id"], "gate_status": status["gate_status"], "state": status["state"], "run_type": "grace_period_ccw", "engine_status": result.get("status")}

    @mcp.tool(description="Run synthetic-only sequential target trials and persist aggregate artifacts.")
    def run_sequential_target_trials(protocol: dict, seed: int = 42, cases: int = 500, cohort_csv: str | None = None, wait: bool = True) -> dict:
        return runner.run_sequential_synthetic(protocol, seed=seed, cases=cases, cohort_csv=cohort_csv, wait=wait)

    @mcp.tool(description="Run synthetic-only t* primary-outcome misclassification QBA/PBA from aggregate risks, explicit priors and arm correlation.")
    def run_outcome_misclassification_qba(protocol: dict, upstream_run_id: str | None = None, wait: bool = True) -> dict:
        return runner.run_outcome_misclassification_qba(protocol, upstream_run_id=upstream_run_id, wait=wait)

    @mcp.tool(description="Run synthetic-only time-zero binary exposure misclassification QBA/PBA from unweighted 2x2 integer counts and outcome-stratified Se/Sp priors.")
    def run_exposure_misclassification_qba(protocol: dict, upstream_run_id: str | None = None) -> dict:
        return runner.run_exposure_misclassification_qba(protocol, upstream_run_id=upstream_run_id)

    @mcp.tool(description="Run synthetic-only longitudinal parametric g-formula and persist aggregate artifacts.")
    def run_gformula_synthetic(protocol: dict, seed: int = 42, cases: int = 500, cohort_csv: str | None = None, wait: bool = True) -> dict:
        return runner.run_gformula_synthetic(protocol, seed=seed, cases=cases, cohort_csv=cohort_csv, wait=wait)

    @mcp.tool(description="Run synthetic-only longitudinal LTMLE and g-formula contrast.")
    def run_ltmle_synthetic(protocol: dict, seed: int = 42, cases: int = 500, cohort_csv: str | None = None, wait: bool = True) -> dict:
        return runner.run_ltmle_synthetic(protocol, seed=seed, cases=cases, cohort_csv=cohort_csv, wait=wait)

    @mcp.tool(description="Request idempotent cancellation of an in-flight synthetic_only run scoped to the caller's tenant namespace.")
    def cancel_synthetic_run(run_id: str) -> dict:
        return runner.cancel_synthetic(run_id)

    def _status_payload(run_id: str) -> dict:
        status = runner.get(run_id)
        state = status.get("state")
        mapped = {"completed": "completed", "blocked": "gate_blocked", "failed": "failed", "queued": "running", "running": "running"}.get(state, state)
        return {
            "run_id": run_id,
            "user_namespace": status.get("user_namespace") or "default",
            "state": state,
            "status": mapped,
            "gate_status": status.get("gate_status"),
            "project_mode": status.get("project_mode"),
            "kind": status.get("kind"),
            "artifacts": status.get("available_artifacts", runner.artifacts(run_id) if state in ("completed", "blocked") else []),
            "error": status.get("error"),
            **runner.get_handback_status(run_id),
        }

    @mcp.tool(description="Read run lifecycle, gate status, and artifact names.")
    def get_tte_run_status(run_id: str) -> dict:
        return _status_payload(run_id)

    def _sequential_read_guard(run_id: str) -> None:
        root = runner._path(run_id)
        status = verify_synthetic_run_dir(root) if is_synthetic_instance_only() else runner._status(root)
        if status.get("kind") == "ltmle" and not is_ltmle_enabled():
            raise ContractError("LTMLE_DISABLED", "LTMLE_DISABLED: module disabled")
        if status.get("kind") == "gformula" and not is_gformula_enabled():
            raise ContractError("GFORMULA_DISABLED", "GFORMULA_DISABLED: module disabled")
        if status.get("kind") == "sequential_trials" and not is_sequential_trials_enabled():
            raise ContractError("SEQUENTIAL_TRIALS_DISABLED", "SEQUENTIAL_TRIALS_DISABLED: Sequential trials are disabled")
        if status.get("kind") == "transportability_iosw" and not is_transportability_enabled():
            raise ContractError("TRANSPORTABILITY_DISABLED", "TRANSPORTABILITY_DISABLED: Target-population transportability module is disabled")

    @mcp.tool(description="List every allowed run artifact with its full byte count and SHA-256 for Agent verification.")
    def get_tte_artifact_manifest(run_id: str) -> dict:
        _sequential_read_guard(run_id)
        return runner.artifact_manifest(run_id)

    @mcp.tool(description="Declare that the Agent saved and verified a complete manifest; retries are idempotent.")
    def acknowledge_tte_handback(run_id: str, manifest_sha256: str, client_saved_confirmed: bool, verified_artifacts: list[dict] | None = None, client_note: str = "") -> dict:
        _sequential_read_guard(run_id)
        return runner.acknowledge_handback(run_id, manifest_sha256=manifest_sha256, client_saved_confirmed=client_saved_confirmed, verified_artifacts=verified_artifacts, client_note=client_note)

    @mcp.tool(description="Legacy alias of get_tte_run_status that also returns the bounded run payload.")
    def get_tte_run(run_id: str) -> dict:
        result = {**runner.get(run_id), **runner.get_handback_status(run_id)}
        if len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > 32 * 1024:
            compact = {
                "run_id": result["run_id"],
                "state": result["state"],
                "project_mode": result.get("project_mode"),
                "gate_status": result.get("gate_status"),
                "cohort_rows": result.get("cohort_rows"),
                "eligible_rows": result.get("eligible_rows"),
                "available_artifacts": result.get("available_artifacts", []),
                **{key: result[key] for key in ("handback_state", "manifest_sha256", "artifact_count", "total_artifact_bytes", "handback_ack")},
                "truncated": True,
                "hint": "Read specific artifacts with read_tte_artifact",
            }
            if isinstance(result.get("estimates"), dict):
                compact["co_presented_comparison_table"] = result["estimates"].get("co_presented_comparison_table", [])
                compact["source_mode"] = result["estimates"].get("source_mode")
                compact["report_badge"] = result["estimates"].get("report_badge")
                if is_tipping_contour_enabled() and result["estimates"].get("tipping_point_sensitivity") is not None:
                    compact["tipping_point_sensitivity"] = result["estimates"].get("tipping_point_sensitivity")
            return compact
        return result

    def _estimates_path(run_id: str) -> tuple[Path, str]:
        root = runner._path(run_id)
        status = verify_synthetic_run_dir(root) if is_synthetic_instance_only() else runner._status(root)
        kind = status.get("kind")
        if kind == "grace_period_ccw":
            return root / "ccw_estimates.json", "grace_period_ccw"
        if kind == "synthetic_tte":
            return root / "estimates" / "estimates.json", "static_or_landmark"
        if kind == "gformula":
            _sequential_read_guard(run_id)
            return root / "gformula_estimates.json", "gformula"
        if kind == "ltmle":
            _sequential_read_guard(run_id)
            return root / "ltmle_estimates.json", "ltmle"
        if kind == "sequential_trials":
            _sequential_read_guard(run_id)
            return root / "sequential_estimates.json", "sequential_trials"
        if kind == "transportability_iosw":
            _sequential_read_guard(run_id)
            return root / "transportability_estimates.json", "transportability_iosw"
        return root / "bundle" / "estimates.json", "static_or_landmark"

    @mcp.tool(description="Return the clinician-facing 3-tier summary. Blocked runs omit point estimates.")
    def get_tte_result_summary(run_id: str) -> dict:
        root = runner._path(run_id)
        status = verify_synthetic_run_dir(root) if is_synthetic_instance_only() else runner._status(root)
        kind = status.get("kind")
        if kind in ("outcome_misclassification_qba", "exposure_misclassification_qba", "transportability_iosw"):
            return runner.get(run_id)
        if kind == "ltmle":
            _sequential_read_guard(run_id)
            diagnostics_path=runner._assert_run_artifact_contained(root,root/'ltmle_diagnostics.json')
            diagnostics=json.loads(diagnostics_path.read_text(encoding='utf-8')) if diagnostics_path.is_file() else {}
            estimates_path=runner._assert_run_artifact_contained(root,root/'ltmle_estimates.json')
            passed=status.get('gate_status')=='passed' and estimates_path.is_file()
            estimates=json.loads(estimates_path.read_text(encoding='utf-8')) if passed else None
            return {'run_id':run_id,'user_namespace':status.get('user_namespace') or 'default','run_type':'ltmle','project_mode':SOURCE_MODE_SYNTHETIC_ONLY,'gate_status':'passed' if passed else 'blocked','diagnostics':diagnostics,'estimates':estimates,'methodology_notes':diagnostics.get('limitations')}
        if kind == "gformula":
            _sequential_read_guard(run_id)
            diagnostics_path=runner._assert_run_artifact_contained(root,root/'gformula_natural_course.json')
            diagnostics=json.loads(diagnostics_path.read_text(encoding='utf-8')) if diagnostics_path.is_file() else {}
            estimates_path=runner._assert_run_artifact_contained(root,root/'gformula_estimates.json')
            passed=status.get('gate_status')=='passed' and estimates_path.is_file()
            estimates=json.loads(estimates_path.read_text(encoding='utf-8')) if passed else None
            return {'run_id':run_id,'user_namespace':status.get('user_namespace') or 'default','run_type':'gformula','project_mode':SOURCE_MODE_SYNTHETIC_ONLY,'gate_status':'passed' if passed else 'blocked','diagnostics':diagnostics,'estimates':estimates,'comparison_tiers':estimates.get('comparison_tiers') if passed else None,'methodology_notes':'Synthetic-only parametric g-formula; not clinical evidence.'}
        if kind == "sequential_trials":
            _sequential_read_guard(run_id)
            diagnostics_path = runner._assert_run_artifact_contained(root, root / "sequential_diagnostics.json")
            diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8")) if diagnostics_path.is_file() else {}
            estimates_path = runner._assert_run_artifact_contained(root, root / "sequential_estimates.json")
            passed = status.get("gate_status") == "passed" and estimates_path.is_file()
            estimates = json.loads(estimates_path.read_text(encoding="utf-8")) if passed else None
            return {"run_id": run_id, "user_namespace": status.get("user_namespace") or "default",
                    "run_type": "sequential_trials", "project_mode": SOURCE_MODE_SYNTHETIC_ONLY,
                    "gate_status": "passed" if passed else "blocked", "diagnostics": diagnostics,
                    "estimates": estimates, "comparison_tiers": estimates.get("comparison_tiers") if estimates else None,
                    "surveillance_diagnostics": diagnostics.get("surveillance_diagnostics"),
                    "methodology_notes": "Synthetic-only sequential target trials; subject-clustered joint-score sandwich inference and period-aligned surveillance gates."}
        project_mode = status.get("project_mode") or SOURCE_MODE_SYNTHETIC_ONLY
        run_type = "grace_period_ccw" if kind == "grace_period_ccw" else "static_or_landmark"
        if project_mode == SOURCE_MODE_USER_COHORT:
            notice = "user_cohort 是观察性目标试验模拟，结论受一致性、条件可交换、正值性和条件独立删失约束，不是随机对照试验证据。"
        else:
            notice = "simulated_cohort / synthetic_only 是非真实患者数据、非临床疗效证据，只用于方法学演示和方案预演。"
        gate = status.get("gate_status")
        estimate_path, _run_type = _estimates_path(run_id)
        if gate != "passed" or not estimate_path.is_file():
            diagnostics_path = (
                root / "ccw_diagnostics.json"
                if kind == "grace_period_ccw"
                else root / "diagnostics" / "diagnostics_summary.json"
            )
            if not diagnostics_path.is_file():
                diagnostics_path = root / "bundle" / "diagnostics_summary.json"
            diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8")) if diagnostics_path.is_file() else {}
            failures = diagnostics.get("gate_failures") or []
            return {
                "run_id": run_id,
                "user_namespace": status.get("user_namespace") or "default",
                "run_type": run_type,
                "project_mode": project_mode,
                "evidence_boundary_notice": notice,
                "gate_status": gate or "blocked",
                "diagnostics": diagnostics,
                "remediation_hints": _remediation(failures, is_ccw=kind == "grace_period_ccw"),
                "estimates_omitted_reason": "gate_status is not passed; tier-3 and other point estimates are omitted",
                "clinical_comparison_ladder": None,
                "what_tte_controlled_beyond_psm": None,
                "tipping_point_sensitivity": None,
            }
        estimates = json.loads(estimate_path.read_text(encoding="utf-8"))
        horizons = estimates.get("horizon_estimates") or estimates.get("co_presented_comparison_table") or []
        return {
            "run_id": run_id,
            "user_namespace": status.get("user_namespace") or "default",
            "run_type": run_type,
            "project_mode": project_mode,
            "evidence_boundary_notice": notice,
            "gate_status": "passed",
            "clinical_comparison_ladder": estimates.get("clinical_comparison_ladder"),
            "what_tte_controlled_beyond_psm": estimates.get("what_tte_controlled_beyond_psm"),
            "tipping_point_sensitivity": (
                estimates.get("tipping_point_sensitivity") if is_tipping_contour_enabled() else None
            ),
            "horizon_estimates": horizons,
            "hazard_ratios": estimates.get("contrasts") or estimates.get("naive_immortal_time_comparison"),
            "waterfall": estimates.get("waterfall"),
            "diagnostics": {"weight_method": estimates.get("weight_method"), "weighting_scheme": (estimates.get("clinical_comparison_ladder") or {}).get("tier_3_target_trial_emulation", {}) and (estimates.get("clinical_comparison_ladder") or {}).get("tier_3_target_trial_emulation", {}).get("weighting_scheme")},
            "causal_assumptions": estimates.get("causal_assumptions") or estimates.get("identification_assumptions"),
        }

    def _artifact_file(run_id: str, artifact_name: str) -> Path:
        aliases = {
            "report.html": "ccw_preview_report.html",
            "estimates.json": "ccw_estimates.json",
            "cif_curves.csv": "curves/ccw_cif_curves.csv",
            "clinical_summary_report.html": EXECUTIVE_DOSSIER_FILENAME,
        }
        root = runner._path(run_id)
        status = verify_synthetic_run_dir(root) if is_synthetic_instance_only() else runner._status(root)
        if status.get("kind") == "sequential_trials": _sequential_read_guard(run_id)
        err_code = "SYNTHETIC_INSTANCE_ONLY" if is_synthetic_instance_only() else "PATH_TRAVERSAL_BLOCKED"
        if (
            not isinstance(artifact_name, str)
            or not artifact_name
            or artifact_name.startswith("/")
            or any(p in ("", ".", "..") for p in Path(artifact_name).parts)
        ):
            raise ContractError(err_code, "invalid artifact path")
        if artifact_name in EXECUTIVE_DOSSIER_ALIASES:
            assert_executive_dossier_enabled()
        if artifact_name in TIPPING_CONTOUR_ARTIFACTS:
            assert_tipping_contour_enabled()
        if artifact_name in ("subgroup_hte.json", "subgroup_hte.svg"):
            assert_subgroup_hte_enabled()
            if (status.get("kind") != "synthetic_tte"
                    or status.get("project_mode") != SOURCE_MODE_SYNTHETIC_ONLY):
                raise ContractError("SUBGROUP_HTE_SYNTHETIC_ONLY", "SUBGROUP_HTE_SYNTHETIC_ONLY: Subgroup artifacts require a synthetic_tte run")
            if status.get("state") != "completed" or status.get("gate_status") != "passed":
                raise ContractError("SUBGROUP_GATE_BLOCKED", "SUBGROUP_GATE_BLOCKED: Overall TTE gate did not pass")
        if status.get("state") not in ("completed", "blocked"):
            raise ContractError("ARTIFACT_NOT_FOUND", "ARTIFACT_NOT_FOUND: artifact is unavailable while run is not terminal")
        name = EXECUTIVE_DOSSIER_FILENAME if artifact_name in EXECUTIVE_DOSSIER_ALIASES else artifact_name
        if status.get("kind") == "grace_period_ccw" and name in aliases and not (root / name).is_file():
            name = aliases[name]
        if status.get("kind") != "grace_period_ccw" and name in (
            EXECUTIVE_DOSSIER_FILENAME,
            TIPPING_CONTOUR_JSON_FILENAME,
            TIPPING_CONTOUR_SVG_FILENAME,
            "subgroup_hte.json",
            "subgroup_hte.svg",
            "report.html",
            "dualmode_report.html",
            "protocol_document.md",
            "protocol_document.html",
            "audit_report.md",
            "estimates.json",
            "run_manifest.json",
            "cif_curves.csv",
        ):
            bundle = root / "bundle"
            estimates = root / "estimates"
            for folder in (root, bundle, estimates):
                if os.path.lexists(folder):
                    if folder != root:
                        runner._assert_run_artifact_contained(root, folder)
                candidate = folder / name
                if os.path.lexists(candidate):
                    resolved_cand = runner._assert_run_artifact_contained(root, candidate)
                    if resolved_cand.is_file():
                        return resolved_cand
            if name == "report.html" and os.path.lexists(root / "dualmode_report.html"):
                resolved_dm = runner._assert_run_artifact_contained(root, root / "dualmode_report.html")
                if resolved_dm.is_file():
                    return resolved_dm
            if name == "cif_curves.csv":
                curves: list[Path] = []
                for cdir in (bundle / "curves", estimates / "curves"):
                    if os.path.lexists(cdir):
                        runner._assert_run_artifact_contained(root, cdir)
                        if cdir.is_dir():
                            curves = sorted(cdir.glob("*.csv"))
                            break
                if not curves:
                    raise ContractError("ARTIFACT_NOT_FOUND", "ARTIFACT_NOT_FOUND: cif curves are unavailable")
                return runner._assert_run_artifact_contained(root, curves[0])
        return runner.artifact_path(run_id, name)

    @mcp.tool(description="Export a run artifact as text, parsed JSON, or a base64 chunk with its SHA-256.")
    def export_tte_artifact(run_id: str, artifact_name: str, mode: str = "text", offset: int = 0, limit: int = 16384) -> dict:
        from emulatrx_tte.transportability import assert_transportability_enabled, is_transportability_artifact_name
        if is_transportability_artifact_name(artifact_name):
            assert_transportability_enabled()
        _sequential_read_guard(run_id)
        path = _artifact_file(run_id, artifact_name)
        name = str(path.relative_to(runner._path(run_id)))
        return runner.read_artifact_snapshot(run_id, name, artifact_name=artifact_name, mode=mode, offset=offset, limit=limit)

    @mcp.tool(description="Legacy alias: read an artifact as a base64 chunk of at most 16 KiB.")
    def read_tte_artifact(run_id: str, name: str, offset: int = 0, limit: int = 16384) -> dict:
        from emulatrx_tte.transportability import assert_transportability_enabled, is_transportability_artifact_name
        if is_transportability_artifact_name(name):
            assert_transportability_enabled()
        _sequential_read_guard(run_id)
        return runner.read_artifact(run_id, name, offset=offset, limit=limit)

    @mcp.resource("emulatrx://schemas/tte-protocol-v1", mime_type="application/schema+json")
    def tte_protocol_schema() -> str:
        return _read_repo_text("schemas", "tte-protocol-v1.schema.json")

    @mcp.resource("emulatrx://schemas/tte-ccw-v1", mime_type="application/schema+json")
    def tte_ccw_schema() -> str:
        return _read_repo_text("schemas", "tte-ccw-v1.schema.json")

    @mcp.resource("emulatrx://schemas/tte-benchmark-v1", mime_type="application/schema+json")
    def tte_benchmark_schema() -> str:
        return _read_repo_text("schemas", "tte-benchmark-v1.schema.json")

    @mcp.resource("emulatrx://schemas/tte-sequential-v1", mime_type="application/schema+json")
    def tte_sequential_schema() -> str:
        return _read_repo_text("schemas", "tte-sequential-v1.schema.json")

    @mcp.resource("emulatrx://schemas/tte-gformula-v1", mime_type="application/schema+json")
    def tte_gformula_schema() -> str:
        return _read_repo_text("schemas", "tte-gformula-v1.schema.json")

    @mcp.resource("emulatrx://schemas/tte-ltmle-v1", mime_type="application/schema+json")
    def tte_ltmle_schema() -> str:
        return _read_repo_text("schemas", "tte-ltmle-v1.schema.json")

    @mcp.resource("emulatrx://schemas/tte-misclassification-v1", mime_type="application/schema+json")
    def tte_misclassification_schema() -> str:
        return _read_repo_text("schemas", "tte-misclassification-v1.schema.json")

    @mcp.resource("emulatrx://schemas/tte-exposure-misclassification-v1", mime_type="application/schema+json")
    def tte_exposure_misclassification_schema() -> str:
        return _read_repo_text("schemas", "tte-exposure-misclassification-v1.schema.json")

    @mcp.resource("emulatrx://schemas/tte-transportability-v1", mime_type="application/schema+json")
    def tte_transportability_schema() -> str:
        return _read_repo_text("schemas", "tte-transportability-v1.schema.json")

    @mcp.resource("emulatrx://samples/catalog", mime_type="application/json")
    def sample_catalog() -> str:
        from emulatrx_tte.sample_cohorts import SAMPLE_COHORT_SPECS, SAMPLE_ID_ALIASES

        catalog = {
            "samples": [
                {"sample_id": key, "title_zh": spec.get("title_zh"), "filename": spec.get("filename")}
                for key, spec in SAMPLE_COHORT_SPECS.items()
            ],
            "aliases": SAMPLE_ID_ALIASES,
            "ccw_scenarios": ["null_effect", "protective_effect"],
        }
        return json.dumps(catalog, ensure_ascii=False)

    @mcp.resource("emulatrx://guide/error-and-gate-codes", mime_type="text/plain")
    def error_guide() -> str:
        return (
            "EmulatRx gate and error codes\n"
            "HTTP 401: Web Basic and MCP Bearer are different credentials.\n"
            "HTTP 403 SYNTHETIC_INSTANCE_ONLY: isolated pure-synthetic instance (EMULATRX_SYNTHETIC_INSTANCE_ONLY=1) rejects external cohort uploads, upload tickets, file_path/csv_text/csv_base64 ingest, free-text session notes, and non-SYN-* sessions/runs fail-closed with zero bytes written to disk.\n"
            "HTTP 403 USER_NAMESPACE_MISMATCH: personal Bearer token and X-EmulatRx-User do not match.\n"
            "HTTP 413 COHORT_FILE_TOO_LARGE: cohort upload exceeds 25 MB.\n"
            "HTTP 422 ARM_MISMATCH_CONFIRMATION_REQUIRED: arm mismatch needs confirm_arm_mismatch.\n"
            "HTTP 422 PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED: PICO-T mismatch or missing condition/outcome semantics needs confirm_protocol_mismatch.\n"
            "CONFLICTING_TARGET_RCT_IDS / UNVERIFIABLE_TARGET_RCT: conflicting NCT IDs or target RCT records that cannot be verified against ClinicalTrials.gov / curated catalog are rejected fail-closed.\n"
            "ROW_LEVEL_DATA_PROHIBITED: protocol document rendering rejects any row-level patient arrays (rows/records/patients/ipd).\n"
            "PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED: protocol document rendering rejects payloads exceeding nesting depth, node count, or byte scan caps.\n"
            "PROTOCOL_DOC_FEATURE_DISABLED: EMULATRX_ENABLE_PROTOCOL_DOC=0 disables render_tte_protocol_document.\n"
            "EXECUTIVE_DOSSIER_FEATURE_DISABLED: EMULATRX_ENABLE_EXECUTIVE_DOSSIER=0 disables clinician_executive_dossier.html export.\n"
            "TIPPING_CONTOUR_FEATURE_DISABLED: EMULATRX_ENABLE_TIPPING_CONTOUR=0 disables 2D Ding & VanderWeele tipping-point contour JSON/SVG generation and tipping-contour CLI.\n"
            "Exit 2: protocol contract violation. Fix the protocol and write to a new output directory.\n"
            "Exit 3 POSITIVITY_VIOLATION / ESS_RATIO_BELOW_MIN / SMD_EXCEEDS_MAX / POST_GRACE_SMD_EXCEEDS_MAX: diagnostic gate blocked. Do not report point estimates.\n"
            "Exit 3 TRANSPORT_POSITIVITY_VIOLATION / TRANSPORT_ESS_OR_WEIGHT_BLOCKED: synthetic transportability zero-overlap or ESS/weight gate blocked. Zero transported estimates emitted; missing-reference subgroups are explicitly listed. TRANSPORTABILITY_DISABLED when EMULATRX_ENABLE_TRANSPORTABILITY=0.\n"
            "PATH_TRAVERSAL_BLOCKED: HTTP file_path must stay inside EMULATRX_MCP_ALLOWED_INGEST_DIR.\n"
            "UPLOAD_TICKET_EXPIRED / UPLOAD_TICKET_INVALID: tickets are single-use and live for 600 seconds.\n"
            "BENCHMARK_UNAVAILABLE_NO_RESULTS_SECTION / BENCHMARK_BLOCKED_PROTOCOL_OR_ENDPOINT_MISMATCH / "
            "BENCHMARK_SCALE_MISMATCH / NEGATIVE_CONTROL_BIAS_DETECTED: public-result benchmarking is fail-closed. "
            "Numerical proximity never proves causality. BENCHMARKING_FEATURE_DISABLED when EMULATRX_ENABLE_BENCHMARKING=0.\n"
        )

    @mcp.resource("emulatrx://guides/multiuser-upload-and-stages", mime_type="text/markdown")
    def multiuser_upload_and_stages_guide() -> str:
        return (
            "# EmulatRx 多人并发隔离、单次票据直传与六阶段全链路指南\n\n"
            "## 1. WorkBuddy 多人并发个人 Bearer Token 与 `0700` 命名空间强绑定\n"
            "- 服务端通过 `EMULATRX_MCP_USER_TOKENS_FILE` 将每位研究者的个人 `Bearer <USER_TOKEN>` 强绑定至独立命名空间 `users/<user_namespace>/{sessions,runs}`（目录权限 `0700`）。\n"
            "- 省略 `X-EmulatRx-User` 请求头时自动进入个人令牌绑定的命名空间；若显式传入 `X-EmulatRx-User`（或兼容头 `X-WorkBuddy-User`），其值必须与令牌绑定身份完全一致，否则立即返回 `403 USER_NAMESPACE_MISMATCH` 防冒用。\n"
            "- 传入空头、纯空白、包含路径片段（`..` / `/`）或超长（>63 字符）的命名空间头一律在进入工具前返回 `400 INVALID_USER_NAMESPACE`。\n"
            "- 跨租户访问他人的 `session_id` 或 `run_id`（含读取结果、导出产物、`render_tte_protocol_document(run_id=...)` 与 `benchmark_rct_and_negative_control(run_id=...)`）严格返回 `SESSION_NOT_FOUND` / `RUN_NOT_FOUND`（HTTP `404`）。\n\n"
            "## 2. `issue_upload_ticket` 单次 600 秒表格票据直传生命周期（支持 `.xlsx` / `.csv` / `.tsv`）\n"
            "- **严禁在对话窗口直接粘贴患者逐行记录**。自有脱敏队列（<= 25 MB，<= 50,000 行）推荐通过单次上传票据直传：\n"
            "  1. 调用 `ingest_cohort_session(issue_upload_ticket=True, filename=\"cohort.xlsx\")`，获取绑定当前 `user_namespace` 的一次性 `ticket_id`、`session_id` 与相对路径 `/api/sessions/upload-ticket/<ticket_id>`（有效期 `600` 秒）；\n"
            "  2. 客户端在本地终端执行 `curl -X POST https://<MCP_HOST>/api/sessions/upload-ticket/<ticket_id> -F \"file=@./cohort.xlsx\"` 完成流式上传（票据本身即单次凭证，无需附带 Web Basic 密码或用户头，消费后立即失效，重复使用返回 `UPLOAD_TICKET_INVALID`）；\n"
            "  3. 调用 `ingest_cohort_session(session_id=\"<session_id>\")` 读取零个体行泄漏的表级脱敏画像 `profile` 与推荐列映射 `default_mapping`。\n\n"
            "## 3. 第 1–6 阶段完整 MCP 工具链与硬检查点\n"
            "1. **第 1 阶段 · 起点建档**：无数据临床想法调用 `parse_research_idea`（走 `simulated_cohort` / `synthetic_only`）；自有脱敏表格走 `ingest_cohort_session(issue_upload_ticket=True)` → `profile_cohort_session` / `ingest_cohort_session`。\n"
            "2. **第 2 阶段 · 锚定目标 RCT 与四维体检**：调用 `search_target_rcts` 与 `audit_target_rct_alignment` 核查设计、人群、双臂、终点与随访窗；遇双臂或四维偏离（`422 ARM_MISMATCH_CONFIRMATION_REQUIRED` / `PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED`）须经研究者明确拍板确认后方可传 `confirm_arm_mismatch=True` / `confirm_protocol_mismatch=True`。\n"
            "3. **第 3 阶段 · 审阅锁定中文《研究设计方案》（必停硬检查点）**：调用 `draft_tte_protocol` + `render_tte_protocol_document`（及 `validate_tte_protocol` / `validate_ccw_protocol`）生成确定性中文五章七要素方案书（`.md` / `.html`），**必须请研究者确认时间零点 t0、地标/宽限期窗口、混杂控制变量与阻断门禁阈值后，才允许进入计算阶段**。\n"
            "4. **第 4 阶段 · 秒级纳排与均衡预检**：调用 `diagnose_tte_feasibility` 检查纳排漏斗、Kish ESS 与加权后 `|SMD|`；若 `gate_status == \"blocked\"`，必须退回第 3 阶段调整方案，严禁强行解读点估计。\n"
            "5. **第 5 阶段 · 正式模拟与三阶去偏梯队**：调用 `run_static_or_landmark_tte` 或合成 `run_grace_period_ccw`，轮询 `get_tte_run_status` 后通过 `get_tte_result_summary` 按「① 未校正粗分析 → ② 常规 1:1 PSM / 简单 IPTW → ③ 完整 TTE + 额外受控偏倚归因」三阶梯队汇报，并附 `RR_CIF` E-value 与四大识别假设边界。\n"
            "6. **第 6 阶段 · 公开结果对标、阴性对照与本地全量归档**：可选调用 `benchmark_rct_and_negative_control` 对标公开研究级汇总结果（强制 `ipd_used=false`，且 `numerical_proximity_proves_causality=false`：数值接近绝不证明无混杂或因果有效；对标完成后系统自动原子刷新一页式临床总报告 `clinician_executive_dossier.html` 与范围 A 回传清单）；最后调用 `export_tte_artifact` 将 `clinician_executive_dossier.html`（兼容别名 `clinical_summary_report.html`）、`tipping_point_contour.json`、`tipping_point_contour.svg`（门禁通过且具备正比率效应时产出纯解析二维临界翻转等高线，S1-Slice 1）、`protocol_document.md`、`protocol_document.html`、`dualmode_report.html`/`report.html`、`audit_report.md`、`estimates.json`、`cif_curves.csv` 与 `run_manifest.json`（含全量 SHA-256 校验值）拉回本地工作目录归档并执行 `acknowledge_tte_handback`，按需调用 `delete_cohort_session` 物理擦除云端会话。\n\n"
            "## 4. 关键失败关闭（Fail-Closed）与功能回滚开关\n"
            "- `exit 3` / `gate_status == \"blocked\"`：自动保留 `protocol_document.md/.html`、`clinician_executive_dossier.html`（置顶红灯阻断横幅并隐藏全部第三阶点估计与二维翻转等高线）与诊断表供复盘，但 100% 省略 `estimates.json` / `ccw_estimates.json`、`tipping_point_contour.json` 与 `tipping_point_contour.svg`（零翻转图渲染）。\n"
            "- `ROW_LEVEL_DATA_PROHIBITED` / `PROTOCOL_PAYLOAD_COMPLEXITY_EXCEEDED`：`render_tte_protocol_document`、`executive_dossier` 与 `tipping_point` 全量扫描所有嵌套字段，严禁接收任何含 `rows`/`records`/`patients`/`ipd`/`subject_id` 的逐行数据载荷，超出复杂度上限立即失败关闭。\n"
            "- 回滚开关：`EMULATRX_ENABLE_PROTOCOL_DOC=0` 关闭方案渲染接口（`PROTOCOL_DOC_FEATURE_DISABLED`）；`EMULATRX_ENABLE_EXECUTIVE_DOSSIER=0` 关闭一页式总报告生成与导出（`EXECUTIVE_DOSSIER_FEATURE_DISABLED`）；`EMULATRX_ENABLE_TIPPING_CONTOUR=0` 关闭二维临界翻转等高线生成与导出（`TIPPING_CONTOUR_FEATURE_DISABLED`）；`EMULATRX_ENABLE_BENCHMARKING=0` 关闭第 6 阶段对标接口（`BENCHMARKING_FEATURE_DISABLED`）。\n"
        )

    register_benchmark_tools(mcp, runner)


def load_run_weights(runner, run_id: str):
    """Read server-side analysis weights. Row-level values stay in-process and are not returned."""
    import pandas as pd

    path = runner._path(run_id)
    if is_synthetic_instance_only():
        verify_synthetic_run_dir(path)
    for relative in ("diagnostics/weighted_cohort.csv", "bundle/weighted_cohort.csv"):
        candidate = path / relative
        if not os.path.lexists(candidate):
            continue
        resolved = runner._assert_run_artifact_contained(path, candidate)
        if not resolved.is_file():
            continue
        frame = pd.read_csv(resolved)
        for column in ("analysis_weight", "normalized_weight", "raw_weight"):
            if column in frame.columns:
                return frame, frame[column].to_numpy(dtype=float)
    return None, None


def benchmark_from_payload(payload: dict, runner) -> dict:
    from emulatrx_tte.benchmarking import benchmarking_disabled_payload, execute_benchmark_request, is_benchmarking_enabled

    if not is_benchmarking_enabled():
        return benchmarking_disabled_payload()
    run_record = None
    cohort = None
    weights = None
    run_id = str(payload.get("run_id") or "").strip()
    if run_id and any(payload.get(key) is not None and payload.get(key) != "" for key in (
        "negative_control_outcome_col", "negative_control_time_col",
        "negative_control_t0_day", "negative_control_risk_windows",
    )):
        if not str(payload.get("negative_control_outcome_col") or "").strip():
            raise ContractError("NCO_OUTCOME_COLUMN_REQUIRED", "必须预设 NCO 结局列。")
        # The MCP locked-run NCO path must share REST's role lock, window
        # validation, receipt, red-alert preservation and artifact transaction.
        from .wizard_benchmark import execute_rest_benchmark

        return execute_rest_benchmark(payload, runner)
    if run_id:
        with runner._tenant_lock(runner._namespace(), shared=False):  # noqa: SLF001
            run_record = runner.get(run_id)
            if run_record.get("state") in ("queued", "running"):
                raise ContractError("HANDBACK_RUN_NOT_READY", "[HANDBACK_RUN_NOT_READY] run is not ready for benchmarking")
            if run_record.get("state") not in ("completed", "blocked"):
                raise ContractError("HANDBACK_RUN_FAILED", "[HANDBACK_RUN_FAILED] failed or interrupted run cannot be benchmarked")
            from .wizard_benchmark import _load_prior_benchmark_report, _preserve_prior_red_nco_alert

            previous = _load_prior_benchmark_report(runner, run_id)
            run_record = {key: value for key, value in run_record.items() if key != "sample_cases"}
            # Persisted run state is authoritative. Drop caller overrides before they can
            # upgrade gate_passed, alignment, or a synthetic demo pasted next to run_id.
            payload = {
                key: value
                for key, value in payload.items()
                if key not in {"tte_result", "alignment_audit", "synthetic_demo"}
            }
            if payload.get("negative_control_outcome_col"):
                cohort, weights = load_run_weights(runner, run_id)
            result = execute_benchmark_request(payload, run_record=run_record, cohort=cohort, weights=weights)
            result = _preserve_prior_red_nco_alert(result, previous, nco_requested=False)
            runner.record_benchmark_artifact(run_id, result)
            return result
    from .wizard_benchmark import _sanitize_report_nco_small_cells

    return _sanitize_report_nco_small_cells(
        execute_benchmark_request(payload, run_record=run_record, cohort=cohort, weights=weights)
    )


def register_benchmark_tools(mcp, runner) -> None:
    @mcp.tool(
        description=(
            "Benchmark a completed TTE run against public study-level RCT aggregates and an optional "
            "prespecified negative control. Numerical proximity never proves causality or clinical efficacy. "
            "For locked run_id NCO, explicitly supply the NCO time column, t0 day 0, and risk windows. "
            "ipd_used is always false. Returns BENCHMARKING_FEATURE_DISABLED when the rollback switch is off."
        )
    )
    def benchmark_rct_and_negative_control(
        nct_id: str = "NCT01243424",
        run_id: str = "",
        tte_result: dict | None = None,
        alignment_audit: dict | None = None,
        negative_control_outcome_col: str = "",
        negative_control_time_col: str = "",
        negative_control_t0_day: int | None = None,
        negative_control_risk_windows: list[dict] | None = None,
        curated_published_summary: dict | None = None,
        synthetic_demo: str = "",
        n: int = 2500,
        seed: int = 20261125,
        confirm_protocol_mismatch: bool = False,
        confirm_arm_mismatch: bool = False,
    ) -> dict:
        payload = {
            "nct_id": nct_id,
            "run_id": run_id,
            "tte_result": tte_result,
            "alignment_audit": alignment_audit,
            "negative_control_outcome_col": negative_control_outcome_col or None,
            "negative_control_time_col": negative_control_time_col or None,
            "negative_control_t0_day": negative_control_t0_day,
            "negative_control_risk_windows": negative_control_risk_windows,
            "curated_published_summary": curated_published_summary,
            "synthetic_demo": synthetic_demo or None,
            "n": n,
            "seed": seed,
            "confirm_protocol_mismatch": confirm_protocol_mismatch,
            "confirm_arm_mismatch": confirm_arm_mismatch,
        }
        return benchmark_from_payload(payload, runner)

    # FastMCP 1.30 silently drops undeclared arguments. Intercept role-spoof
    # keys before its argument model discards them, without advertising unsafe
    # role or row-level fields in the MCP tool schema.
    from pydantic import model_validator

    registered = mcp._tool_manager.get_tool("benchmark_rct_and_negative_control")  # noqa: SLF001
    if registered is None:
        raise RuntimeError("benchmark MCP tool registration failed")
    argument_model = registered.fn_metadata.arg_model

    class _LockedBenchmarkArguments(argument_model):
        @model_validator(mode="before")
        @classmethod
        def _reject_locked_role_override(cls, values):
            if isinstance(values, dict) and str(values.get("run_id") or "").strip():
                forbidden = set(values) & {
                    "treatment_col", "treatment_column", "weight_col", "weight_column", "weights",
                    "outcome_col", "outcome_column", "time_col", "time_column", "id_col", "id_column",
                    "weighted_cohort", "standardized_cohort", "cohort", "horizon_time",
                }
                if forbidden:
                    raise ContractError("RUN_ROLE_OVERRIDE_PROHIBITED", "已锁定运行的角色不可覆盖。")
            return values

    registered.fn_metadata.arg_model = _LockedBenchmarkArguments
