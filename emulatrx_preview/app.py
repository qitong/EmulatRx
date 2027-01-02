"""Private browser, REST API, and MCP entry points for the Dual-Mode TTE Workbench & legacy synthetic benchmark."""

from __future__ import annotations

import asyncio
import base64
import contextlib
from contextlib import asynccontextmanager
import html
import json
import math
import os
from pathlib import Path
import re
import secrets
from urllib.parse import parse_qs, urlsplit

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException
from starlette.requests import Request as StarletteRequest
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Mount, Route

from emulatrx_tte import (
    CLINICAL_IDEA_PRESETS,
    SAMPLE_COHORT_SPECS,
    SOURCE_MODE_SIMULATED_COHORT,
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
from emulatrx_tte._common import ContractError, GateBlockedError, MAX_USER_COHORT_BYTES
from emulatrx_tte.benchmarking import benchmarking_disabled_payload, interpretive_guardrail, is_benchmarking_enabled
from emulatrx_tte.executive_dossier import (
    EXECUTIVE_DOSSIER_FILENAME,
    assert_executive_dossier_enabled,
    render_executive_dossier_from_run_dir,
)
from emulatrx_tte.cohort_ingest import apply_timeline_window
from emulatrx_tte.llm_assist import extract_untrusted_Note_forbidden_tokens
from .dualmode_views import render_dualmode_run_view, workbench_home_view
from .design_freeze import freeze as freeze_synthetic_design, preflight as preflight_synthetic_design, run_frozen as run_frozen_synthetic_design
from .isolation_guard import (
    DEFAULT_CONTAINER_DATA_DIR,
    DEFAULT_CONTAINER_RUNS_DIR,
    DEFAULT_OFFLINE_RCT_CATALOG,
    DEFAULT_SYNTH_ISOLATED_DATA_DIR,
    DEFAULT_SYNTH_ISOLATED_ROOT,
    DEFAULT_SYNTH_ISOLATED_SECRETS_DIR,
    is_retention_dry_run_enabled,
    is_startup_purge_disabled,
    is_synthetic_instance_only,
    validate_synthetic_instance_env,
    verify_synthetic_run_dir,
)
from .mcp_tools import benchmark_from_payload, detect_missing_clinical_semantics_from_profile, register_tools
from .retention_dryrun import resolve_retention_window_parameters
from .tte_runner import DEFAULT_RUNTIME_RETENTION_SECONDS, TTERunner
from .user_context import CURRENT_USER_NAMESPACE, InvalidUserNamespace, USER_NAMESPACE_RE, presented_user_namespace
from .tte_views import cohort_view, form, report_view, result_view, review_view
from .web_protocol import FIELD_NAMES, FormError, protocol_from_fields
from .ccw_subject_trajectories import (
    NON_COUNTERFACTUAL_NOTICE,
    assert_requested_provenance,
    load_trajectory_document,
    reject_non_synthetic_request,
    subject_detail_payload,
    subject_index_payload,
)
from .wizard_benchmark import execute_rest_benchmark
from .wizard_ccw import (
    execute_wizard_ccw_synthetic,
    is_wizard_ccw_enabled,
    render_ccw_run_or_blocked_html,
    wizard_ccw_disabled_payload,
)
from .wizard_longitudinal import (
    execute_wizard_longitudinal,
    execute_wizard_misclassification,
    get_wizard_longitudinal_result,
    get_wizard_misclassification_result,
    start_wizard_longitudinal,
    start_wizard_misclassification,
)
from emulatrx_tte._common import is_wizard_longitudinal_enabled


UPLOAD_READ_CHUNK_BYTES = 65536
MAX_MULTIPART_OVERHEAD_BYTES = 128 * 1024
_UPLOAD_TICKET_PATH = re.compile(r"^/api/sessions/upload-ticket/[A-Za-z0-9_-]{16,128}\Z")


class _UploadTooLargeError(MultiPartException):
    """Raised when an incoming multipart cohort upload exceeds the 25 MB limit.

    Inherits from ``MultiPartException`` so every Starlette version (including
    releases whose ``MultiPartParser.parse()`` closes spooled files only inside
    ``except MultiPartException:``) deterministically closes all created
    ``SpooledTemporaryFile`` handles before propagating HTTP 413.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        Exception.__init__(self, message)


def _public_interpretation(interp: dict) -> dict:
    return {k: v for k, v in interp.items() if k != "sanitized_llm_payload"}


def _contract_error_json(exc: ContractError, *, extra: dict | None = None) -> JSONResponse:
    if exc.code in ("SYNTHETIC_INSTANCE_ONLY", "SEQUENTIAL_TRIALS_SYNTHETIC_ONLY", "GFORMULA_SYNTHETIC_ONLY", "LTMLE_SYNTHETIC_ONLY", "PATH_TRAVERSAL_BLOCKED", "SUBGROUP_HTE_SYNTHETIC_ONLY", "WIZARD_LONGITUDINAL_SYNTHETIC_ONLY", "ORIGIN_MISMATCH", "RUN_CANCEL_UNSUPPORTED"):
        status_http = 403
    elif exc.code in ("MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "EXPOSURE_MISCLASSIFICATION_QBA_SYNTHETIC_ONLY", "TRANSPORTABILITY_SYNTHETIC_ONLY"):
        status_http = 403
    elif exc.code in (
        "ARM_MISMATCH_CONFIRMATION_REQUIRED",
        "PROTOCOL_MISMATCH_CONFIRMATION_REQUIRED",
        "INVALID_TIPPING_INPUT",
        "UNSUPPORTED_TIPPING_MEASURE",
        "MISSING_RATIO_ESTIMATE",
        "ROW_LEVEL_DATA_PROHIBITED",
        "PII_COLUMN_PROHIBITED",
        "INVALID_MISCLASSIFICATION_PROTOCOL",
        "INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL",
        "INVALID_TRANSPORTABILITY_PROTOCOL",
        "INVALID_TRANSPORTABILITY_COHORT",
        "MISSING_TRANSPORT_GATE_PARAMETER",
        "POST_TIME_ZERO_COVARIATE_PROHIBITED",
        "UPSTREAM_AGGREGATE_MISMATCH",
        "UPSTREAM_AGGREGATE_UNAVAILABLE",
        "MISSING_PRESPECIFIED_SURVEILLANCE_GATE",
        "FUTURE_COVARIATE_IN_ELIGIBILITY",
        "INVALID_SEQUENTIAL_PROTOCOL",
        "INVALID_SEQUENTIAL_COHORT", "INVALID_GFORMULA_PROTOCOL", "INVALID_GFORMULA_COHORT", "INVALID_LTMLE_PROTOCOL", "INVALID_LTMLE_COHORT", "MISSING_PRESPECIFIED_CUMULATIVE_IPW_BOUND", "FUTURE_COVARIATE_PROHIBITED", "MISSING_PRESPECIFIED_CALIBRATION_THRESHOLD",
        "TOO_MANY_SUBGROUPS", "DUPLICATE_PRESPECIFIED_SUBGROUP", "INVALID_SUBGROUP_CARDINALITY",
        "UNSPECIFIED_SUBGROUP_CUTPOINT", "POST_TIME_ZERO_SUBGROUP", "UNDECLARED_BASELINE_COVARIATE",
        "INVALID_SUBGROUP_ROLE",
        "POST_TIME_ZERO_ELIGIBILITY", "MISSING_DESIGN_DECLARATION", "INVALID_DESIGN_WINDOW",
        "HUMAN_CONFIRMATION_REQUIRED", "DESIGN_FREEZE_SYNTHETIC_ONLY",
    ):
        status_http = 422
    elif exc.code in ("DESIGN_PREFLIGHT_BLOCKED", "DESIGN_VERSION_CONFLICT", "DESIGN_NOT_FROZEN", "RUN_CANCELLED", "RUN_CANCEL_UNAVAILABLE"):
        status_http = 409
    elif exc.code == "RUN_TIMEOUT":
        status_http = 504
    elif exc.code in ("GFORMULA_DISABLED", "LTMLE_DISABLED", "OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", "TRANSPORTABILITY_DISABLED"):
        status_http = 503
    elif exc.code == "COHORT_FILE_TOO_LARGE":
        status_http = 413
    elif exc.code in ("BUSY", "QUOTA_EXHAUSTED_PROTECTED"):
        status_http = 429
    elif exc.code in (
        "EXECUTIVE_DOSSIER_FEATURE_DISABLED",
        "PROTOCOL_DOC_FEATURE_DISABLED",
        "BENCHMARKING_FEATURE_DISABLED",
        "WIZARD_CCW_FEATURE_DISABLED",
        "WIZARD_LONGITUDINAL_DISABLED",
        "TIPPING_CONTOUR_FEATURE_DISABLED",
        "SEQUENTIAL_TRIALS_DISABLED",
        "SUBGROUP_HTE_DISABLED",
    ):
        status_http = 503
    elif exc.code == "SESSION_NOT_FOUND":
        status_http = 404
    elif exc.code in ("RUN_NOT_FOUND", "INVALID_RUN_ID"):
        status_http = 404
    elif exc.code in ("HANDBACK_RUN_NOT_READY", "HANDBACK_RUN_FAILED", "HANDBACK_MANIFEST_MISMATCH"):
        status_http = 409
    elif exc.code.startswith("HANDBACK_"):
        status_http = 422
    else:
        status_http = 400
    msg = str(exc)
    err_text = msg if msg.startswith(f"{exc.code}:") else f"{exc.code}: {msg}"
    merged_extra = {**(getattr(exc, "extra", None) or {}), **(extra or {})}
    resp_headers = {"Cache-Control": "no-store"}
    if status_http == 429 and isinstance(merged_extra.get("retry_after_seconds"), int):
        resp_headers["Retry-After"] = str(merged_extra["retry_after_seconds"])
    return JSONResponse(
        {"error": err_text, "code": exc.code, "error_code": exc.code, **merged_extra},
        status_code=status_http,
        headers=resp_headers,
    )


NOTICE = (
    "双轨数据与证据边界：🟢 自有队列真项目（user_cohort）按会话私网隔离并支持一键物理清除，发往外部大模型的请求仅含表级汇总统计、严禁外发任何个体患者行记录，结果受观察性因果识别四大前提约束；"
    "🟣 无数据模拟预演（simulated_cohort）与合成基准（synthetic_only）均为非真实患者数据、非临床疗效证据。"
)
DEFAULT_PROTOCOL = json.loads(
    (Path(__file__).resolve().parents[1] / "examples" / "tte_preview_v1.json").read_text(encoding="utf-8")
)
UNKNOWN_COMMIT_PLACEHOLDER = "unknown"
_BUILD_COMMIT_RE = re.compile(r"\A[0-9a-fA-F]{7,64}\Z")


def _resolve_build_commit(env_var: str, *, env: dict[str, str] | None = None) -> str:
    """Resolve a deterministic build/dependency commit identifier without leaking local paths."""
    src = env if env is not None else os.environ
    raw = src.get(env_var)
    if not isinstance(raw, str):
        return UNKNOWN_COMMIT_PLACEHOLDER
    cleaned = raw.strip()
    if _BUILD_COMMIT_RE.fullmatch(cleaned):
        return cleaned.lower()
    return UNKNOWN_COMMIT_PLACEHOLDER


def build_version_info(*, env: dict[str, str] | None = None) -> dict[str, str]:
    """Return deterministic version verification fields for authenticated endpoints."""
    return {
        "code_commit": _resolve_build_commit("EMULATRX_CODE_COMMIT", env=env),
        "tte_dependency_commit": _resolve_build_commit("EMULATRX_TTE_DEPENDENCY_COMMIT", env=env),
    }


DEFAULT_LOCAL_RUNS_DIR = "/tmp/emulatrx-tte-preview-runs"


def resolve_app_runs_dir(*, env: dict[str, str] | None = None) -> str:
    """Resolve runs root, aligning synthetic-only mode to DEFAULT_CONTAINER_RUNS_DIR (/data/tte)."""
    src = env if env is not None else os.environ
    raw = src.get("EMULATRX_RUNS_DIR")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if is_synthetic_instance_only(env=src):
        return DEFAULT_CONTAINER_RUNS_DIR
    return DEFAULT_LOCAL_RUNS_DIR


CODE_COMMIT = _resolve_build_commit("EMULATRX_CODE_COMMIT")
DEPENDENCY_COMMIT = _resolve_build_commit("EMULATRX_TTE_DEPENDENCY_COMMIT")
validate_synthetic_instance_env()
runner = TTERunner(resolve_app_runs_dir())


def _is_token_material(value) -> bool:
    return isinstance(value, str) and 32 <= len(value) <= 256 and all(32 <= ord(ch) <= 126 for ch in value)


def _read_secret(name, *, required=True):
    path = os.environ.get(name)
    if not path:
        if required:
            raise RuntimeError(f"{name} is required")
        return None
    value = Path(path).read_text(encoding="utf-8").strip()
    if not _is_token_material(value):
        raise RuntimeError(f"{name} must contain 32..256 printable ASCII characters")
    return value


def _load_mcp_user_tokens() -> dict[str, str]:
    """Load ``EMULATRX_MCP_USER_TOKENS_FILE`` when it is set.

    Keys are user namespaces. ``default`` is accepted only because it appears
    explicitly in the file. ``users`` is reserved for the parent directory.
    Token values are pairwise-distinct printable ASCII and must not match the
    web password or the shared MCP token (checked after both are loaded).
    """
    path = os.environ.get("EMULATRX_MCP_USER_TOKENS_FILE")
    if not path:
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"EMULATRX_MCP_USER_TOKENS_FILE is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("EMULATRX_MCP_USER_TOKENS_FILE must be a JSON object of namespace to token")
    tokens: dict[str, str] = {}
    for key, value in payload.items():
        if (
            not isinstance(key, str)
            or key == "users"
            or USER_NAMESPACE_RE.fullmatch(key) is None
        ):
            raise RuntimeError(
                "EMULATRX_MCP_USER_TOKENS_FILE keys must match "
                "^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$ and must not be the reserved namespace 'users' "
                "('default' is allowed only when it is an explicit key)"
            )
        if not _is_token_material(value):
            raise RuntimeError(
                f"EMULATRX_MCP_USER_TOKENS_FILE token for {key!r} must be 32..256 printable ASCII characters"
            )
        if value in tokens.values():
            raise RuntimeError("EMULATRX_MCP_USER_TOKENS_FILE tokens must be pairwise distinct")
        tokens[key] = value
    return tokens


WEB_PASSWORD = _read_secret("EMULATRX_WEB_PASSWORD_FILE")
MCP_USER_TOKENS = _load_mcp_user_tokens()
MCP_TOKEN = _read_secret("EMULATRX_MCP_TOKEN_FILE", required=not bool(MCP_USER_TOKENS))
if MCP_TOKEN is not None and secrets.compare_digest(WEB_PASSWORD, MCP_TOKEN):
    raise RuntimeError("web and MCP credentials must differ")
for _bound_ns, _user_token in MCP_USER_TOKENS.items():
    if secrets.compare_digest(_user_token, WEB_PASSWORD):
        raise RuntimeError(f"per-user MCP token for {_bound_ns!r} must not equal the web password")
    if MCP_TOKEN is not None and secrets.compare_digest(_user_token, MCP_TOKEN):
        raise RuntimeError(f"per-user MCP token for {_bound_ns!r} must not equal EMULATRX_MCP_TOKEN_FILE")

# kind is "user" (bound to that map key) or "shared" (EMULATRX_MCP_TOKEN_FILE, namespace "default" only).
_BEARER_ROWS = tuple((ns, token, "user") for ns, token in MCP_USER_TOKENS.items())
if MCP_TOKEN is not None:
    _BEARER_ROWS = (*_BEARER_ROWS, ("default", MCP_TOKEN, "shared"))

allowed_hosts = [
    item.strip()
    for item in os.environ.get("EMULATRX_ALLOWED_HOSTS", "localhost:8000").split(",")
    if item.strip()
]
if not allowed_hosts:
    raise RuntimeError("EMULATRX_ALLOWED_HOSTS must not be empty")
validate_synthetic_instance_env(allowed_hosts=allowed_hosts)
ALLOWED_HOSTS = tuple(allowed_hosts)
_ALLOWED_HOSTS_LOWER = frozenset(item.lower() for item in ALLOWED_HOSTS)

mcp = FastMCP(
    "EmulatRx Dual-Mode TTE Workbench",
    instructions=NOTICE,
    stateless_http=True,
    json_response=True,
    max_request_body_size=2 * 1024 * 1024,
    transport_security=TransportSecuritySettings(
        allowed_hosts=allowed_hosts,
        allowed_origins=[f"https://{host}" for host in allowed_hosts]
        + [f"http://{host}" for host in allowed_hosts],
    ),
)


# MCP tools and resources are registered once and shared with `python -m emulatrx_tte mcp-serve`.
_allow_ingest = [
    Path(item).expanduser().resolve()
    for item in os.environ.get("EMULATRX_MCP_ALLOWED_INGEST_DIR", "").split(os.pathsep)
    if item.strip()
]
register_tools(mcp, runner, transport="http", allow_ingest_dirs=_allow_ingest)


# ----------------------------------------------------------------------
# HTML Layout & Origin Helpers
# ----------------------------------------------------------------------


def page(body, status=200, refresh=False, title="EmulatRx · 目标试验模拟（TTE）双轨工作台"):
    refresh_tag = '<meta http-equiv="refresh" content="2">' if refresh else ""
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">{refresh_tag}
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>:root{{--ink:#18332f;--muted:#536965;--line:#d5dfd9;--paper:#fbfaf6;--accent:#176b5e;--soft:#e9f3ee;--warn:#fff1d7}}
*{{box-sizing:border-box}}body{{font:16px/1.65 'PingFang SC','Noto Sans CJK SC','Source Han Sans SC',sans-serif;background:#eef2ef;color:var(--ink);margin:0}}
main{{max-width:1180px;margin:22px auto;padding:clamp(18px,3vw,40px);background:var(--paper);border:1px solid var(--line);box-shadow:0 8px 28px #18332f12}}
h1,h2,h3{{font-family:'Noto Serif CJK SC','Songti SC',serif;line-height:1.35}}h1{{margin:0 0 6px;font-size:1.82rem}}h2{{margin:32px 0 14px;font-size:1.48rem;border-bottom:1px solid var(--line);padding-bottom:8px}}h3{{margin:18px 0 8px;font-size:1.14rem}}
p{{max-width:86ch}}.eyebrow{{font-size:.78rem;letter-spacing:.1em;color:var(--accent);font-weight:700}}
.notice{{background:var(--warn);border-left:5px solid #a26416;padding:12px 16px;margin:16px 0;font-size:.92rem}}.error,.field-error{{background:#fff0ec;color:#912b1d;border-left:4px solid #ae4937;padding:10px 14px}}.field-error{{margin:8px 0;font-size:.9rem}}
.hero{{padding:28px 30px;background:#e8f2ec;border-left:6px solid var(--accent)}}.hero h2{{border:0;margin:0 0 12px;font-size:2rem}}.hero p{{font-size:1.08rem}}.hero-warning{{font-weight:700}}
.flow-intro{{margin:24px 0}}.metric-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:16px 0}}.metric-grid>div{{border:1px solid var(--line);background:#fff;padding:13px 15px;border-radius:5px}}.metric-grid strong{{display:block;font:700 1.28rem/1.3 'Noto Serif CJK SC','Songti SC',serif;color:var(--accent)}}.metric-grid span{{display:block;color:var(--muted);font-size:.84rem;margin-top:4px}}
fieldset{{border:1px solid var(--line);border-radius:6px;margin:16px 0;padding:18px 20px;background:#fff}}legend{{font-weight:700;color:var(--accent);font-size:1.06rem;padding:0 8px}}fieldset p{{margin:4px 0 12px;color:var(--muted)}}.field-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr));gap:14px}}.control{{display:block;font-weight:650}}.control span,.control small{{display:block}}.control small{{font-weight:400;font-size:.82rem;color:var(--muted);line-height:1.45;margin:4px 0 7px}}
input,select{{font:inherit;width:100%;border:1px solid #a9bcb3;border-radius:4px;padding:8px 10px;background:#fff;color:var(--ink)}}input:focus-visible,select:focus-visible,button:focus-visible,a:focus-visible,summary:focus-visible{{outline:3px solid #e1a44b;outline-offset:2px}}
.actions{{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0}}button,.primary-link{{display:inline-block;font:700 .96rem/1.3 inherit;background:var(--accent);color:white;border:1px solid var(--accent);border-radius:4px;padding:10px 18px;cursor:pointer;text-decoration:none}}button:hover,.primary-link:hover{{background:#12574c;color:#fff}}button.secondary{{background:#fff;color:var(--accent)}}button.secondary:hover{{background:var(--soft)}}
pre{{white-space:pre-wrap;word-break:break-word;background:#eef2ef;padding:14px;max-height:550px;overflow:auto;font-size:.82rem}}details{{border:1px solid var(--line);border-radius:5px;background:#fff;margin:14px 0;padding:10px 14px}}summary{{cursor:pointer;font-weight:700;color:var(--accent)}}
.scroll{{overflow:auto;max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:.88rem}}td,th{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}th{{background:#eef3ef}}.variable-list{{columns:2;line-height:1.8}}
figure{{display:inline-block;vertical-align:top;max-width:48.5%;min-width:320px;margin:8px 1% 8px 0}}figure svg{{width:100%;height:auto;background:#f8faf8}}figcaption{{font-weight:700;margin-bottom:6px}}.bar{{background:var(--accent);height:12px;min-width:2px}}.legend{{font-size:.8rem;margin-top:6px}}a{{color:#125e53}}code{{font-size:.82rem;word-break:break-all}}
.run-overview{{background:#f3f7f3;border-top:4px solid var(--accent);padding:4px 18px 16px}}.run-overview h2{{margin-top:18px}}.run-overview nav{{padding:10px 0;border-top:1px solid var(--line)}}.key-result{{padding:14px 18px;background:var(--soft);font-weight:650}}
@media(max-width:700px){{main{{margin:0;padding:16px}}.hero{{padding:20px}}.hero h2{{font-size:1.55rem}}.variable-list{{columns:1}}figure{{min-width:100%;max-width:100%}}}}
@media print{{body{{background:white;color:#111}}main{{border:0;box-shadow:none;max-width:none;margin:0;padding:0}}.notice{{background:white;border:1px solid #aaa}}.actions,.run-overview nav,.print-hide,.wb-topbar,.stepper{{display:none!important}}details{{border:0;padding:0}}details>summary{{display:none}}details>*{{display:block}}figure{{break-inside:avoid}}.scroll{{overflow:visible}}table{{font-size:9pt}}td,th{{white-space:normal;padding:4px}}}}
</style></head><body><main>
<h1>EmulatRx · 目标试验模拟（TTE）双轨研究工作台</h1><div class="notice"><strong>方法学与数据隐私边界：</strong>{html.escape(NOTICE)}</div>
<details class="version-note print-hide"><summary>代码版本与确定性统计引擎来源</summary><p>底层加权门禁与竞争风险生存估计 100% 由确定性 <code>emulatrx_tte</code> 计算；服务构建提交 <code>{html.escape(_resolve_build_commit("EMULATRX_CODE_COMMIT"))}</code>，依赖引擎提交 <code>{html.escape(_resolve_build_commit("EMULATRX_TTE_DEPENDENCY_COMMIT"))}</code>。</p></details>{body}</main></body></html>"""
    return HTMLResponse(
        document,
        status_code=status,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _normalize_origin_tuple(scheme: str, host: str, port: int | None) -> tuple[str, str, int]:
    norm_scheme = str(scheme or "").strip().lower()
    if norm_scheme not in ("http", "https"):
        raise ContractError("ORIGIN_MISMATCH", "request origin scheme must be http or https")
    norm_host = str(host or "").strip().lower().rstrip(".")
    if not norm_host:
        raise ContractError("ORIGIN_MISMATCH", "request origin is missing host")
    norm_port = port if port is not None else (443 if norm_scheme == "https" else 80)
    return (norm_scheme, norm_host, norm_port)


def _expected_request_origin(request) -> tuple[str, str, int]:
    req_scheme = (request.scope.get("scheme") or request.url.scheme or "").strip().lower()
    host_header = (request.headers.get("host") or "").strip()
    if not host_header:
        raise ContractError("ORIGIN_MISMATCH", "missing Host header for same-origin verification")
    try:
        parsed_host = urlsplit(f"{req_scheme}://{host_header}")
        host_port = parsed_host.port
    except ValueError as exc:
        raise ContractError("ORIGIN_MISMATCH", "malformed Host header for same-origin verification") from exc
    if (
        not parsed_host.hostname
        or parsed_host.path
        or parsed_host.query
        or parsed_host.fragment
        or parsed_host.username is not None
        or parsed_host.password is not None
    ):
        raise ContractError("ORIGIN_MISMATCH", "malformed Host header for same-origin verification")
    return _normalize_origin_tuple(req_scheme, parsed_host.hostname, host_port)


def _check_same_origin(request):
    origin = request.headers.get("origin")
    if origin is not None:
        origin_str = origin.strip()
        if not origin_str or origin_str.lower() == "null":
            raise ContractError("ORIGIN_MISMATCH", "request origin does not match expected scheme, host, and port")
        try:
            parsed_origin = urlsplit(origin_str)
            origin_port = parsed_origin.port
        except ValueError as exc:
            raise ContractError("ORIGIN_MISMATCH", "request origin is malformed") from exc
        if (
            parsed_origin.scheme.lower() not in ("http", "https")
            or not parsed_origin.hostname
            or parsed_origin.path not in ("", "/")
            or parsed_origin.query
            or parsed_origin.fragment
            or parsed_origin.username is not None
            or parsed_origin.password is not None
        ):
            raise ContractError("ORIGIN_MISMATCH", "request origin does not match expected scheme, host, and port")
        origin_tuple = _normalize_origin_tuple(parsed_origin.scheme, parsed_origin.hostname, origin_port)
        if origin_tuple != _expected_request_origin(request):
            raise ContractError("ORIGIN_MISMATCH", "request origin does not match expected scheme, host, and port")
        return

    referer = request.headers.get("referer")
    if referer is not None:
        ref_str = referer.strip()
        if not ref_str or ref_str.lower() == "null":
            raise ContractError("ORIGIN_MISMATCH", "request referer does not match expected scheme, host, and port")
        try:
            parsed_ref = urlsplit(ref_str)
            ref_port = parsed_ref.port
        except ValueError as exc:
            raise ContractError("ORIGIN_MISMATCH", "request referer is malformed") from exc
        if (
            parsed_ref.scheme.lower() not in ("http", "https")
            or not parsed_ref.hostname
            or parsed_ref.username is not None
            or parsed_ref.password is not None
        ):
            raise ContractError("ORIGIN_MISMATCH", "request referer does not match expected scheme, host, and port")
        ref_tuple = _normalize_origin_tuple(parsed_ref.scheme, parsed_ref.hostname, ref_port)
        if ref_tuple != _expected_request_origin(request):
            raise ContractError("ORIGIN_MISMATCH", "request referer does not match expected scheme, host, and port")


async def _read_json_body(request, max_bytes=256 * 1024):
    _check_same_origin(request)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > max_bytes:
            raise ContractError("INPUT_TOO_LARGE", "JSON request exceeds size limit")
        body.extend(chunk)
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError("INVALID_JSON", f"invalid JSON payload: {exc}") from exc
    if not isinstance(data, dict):
        raise ContractError("INVALID_TYPE", "JSON body must be an object")
    return data


async def _form_fields(request):
    _check_same_origin(request)
    if request.headers.get("content-type", "").split(";", 1)[0].lower() != "application/x-www-form-urlencoded":
        raise ContractError("INVALID_MEDIA_TYPE", "only the fixed form is accepted")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 64 * 1024:
            raise ContractError("INPUT_TOO_LARGE", "form exceeds 64 KiB")
        body.extend(chunk)
    fields = parse_qs(body.decode("utf-8"), strict_parsing=True, keep_blank_values=True)
    if set(fields) != FIELD_NAMES or any(len(values) != 1 for values in fields.values()):
        raise ContractError("INVALID_FORM", "unexpected or missing form field")
    return {key: values[0] for key, values in fields.items()}


def _protocol_from_form(fields):
    protocol, settings = protocol_from_fields(fields, DEFAULT_PROTOCOL)
    return runner.validate(protocol), settings


# ----------------------------------------------------------------------
# Dual-Mode Workbench REST API Endpoints
# ----------------------------------------------------------------------


async def api_workbench_bootstrap(request):
    eff_ttl, _eff_pa, _eff_hc = resolve_retention_window_parameters(
        default_retention_seconds=DEFAULT_RUNTIME_RETENTION_SECONDS,
    )
    version_info = build_version_info()
    return JSONResponse(
        {
            "llm_status": get_llm_status(),
            "samples": list(SAMPLE_COHORT_SPECS.values()),
            "ideas": list(CLINICAL_IDEA_PRESETS),
            "wizard_ccw_enabled": is_wizard_ccw_enabled(),
            "benchmarking_enabled": is_benchmarking_enabled(),
            "synthetic_instance_only": is_synthetic_instance_only(),
            "startup_purge_disabled": is_startup_purge_disabled(),
            "retention_dry_run": is_retention_dry_run_enabled(),
            "retention_seconds": eff_ttl,
            "code_commit": version_info["code_commit"],
            "tte_dependency_commit": version_info["tte_dependency_commit"],
        },
        headers={"Cache-Control": "no-store"},
    )


async def api_version(request):
    version_info = build_version_info()
    return JSONResponse(
        {
            "service": "emulatrx-dualmode-tte-workbench",
            "code_commit": version_info["code_commit"],
            "tte_dependency_commit": version_info["tte_dependency_commit"],
            "synthetic_instance_only": is_synthetic_instance_only(),
            "startup_purge_disabled": is_startup_purge_disabled(),
        },
        headers={"Cache-Control": "no-store"},
    )


async def api_download_sample(request):
    sample_id = request.path_params["sample_id"]
    try:
        filename, raw = generate_sample_cohort_csv_bytes(
            sample_id,
            force_syn_ids=True if is_synthetic_instance_only() else None,
        )
    except ValueError:
        return JSONResponse({"error": "未知的样表编号"}, status_code=404)
    return Response(
        raw,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


def _parse_content_length(request) -> int | None:
    raw = request.headers.get("content-length")
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdecimal():
        raise ContractError("INVALID_CONTENT_LENGTH", "请求头 Content-Length 格式无效、为负数或非整型。")
    return int(cleaned)


async def _parse_bounded_multipart_form(request):
    """Parse multipart form under a 25 MB + 128 KiB wire-byte ceiling with deterministic spooled-file cleanup."""
    seen_wire_bytes = 0
    too_large_msg: str | None = None

    async def bounded_receive():
        nonlocal seen_wire_bytes, too_large_msg
        message = await request.receive()
        if message.get("type") == "http.request":
            chunk_bytes = message.get("body", b"") or b""
            seen_wire_bytes += len(chunk_bytes)
            if seen_wire_bytes > MAX_USER_COHORT_BYTES + MAX_MULTIPART_OVERHEAD_BYTES:
                too_large_msg = "流式上传数据超过 25 MB 上限，已立即中止接收。"
                raise _UploadTooLargeError(too_large_msg)
        return message

    bounded_req = StarletteRequest(request.scope, receive=bounded_receive)
    try:
        return await bounded_req.form(max_files=1, max_fields=6, max_part_size=64 * 1024)
    except (MultiPartException, StarletteHTTPException) as exc:
        if too_large_msg is not None:
            raise _UploadTooLargeError(too_large_msg) from exc
        if isinstance(exc, MultiPartException):
            raise
        raise MultiPartException(str(exc.detail)) from exc


async def api_upload_with_ticket(request):
    """Single-use ticket stream. Authentication is the unguessable ticket, not Web Basic."""
    try:
        if is_synthetic_instance_only():
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例已硬锁关闭外部文件与上传票据入口；请仅使用内置 SYN-* 合成样表或无数据模拟预演。",
            )
        cl_int = _parse_content_length(request)
        ctype = request.headers.get("content-type", "").lower()
        is_multipart = ctype.startswith("multipart/form-data")
        if cl_int is not None:
            max_cl = MAX_USER_COHORT_BYTES + MAX_MULTIPART_OVERHEAD_BYTES if is_multipart else MAX_USER_COHORT_BYTES
            if cl_int > max_cl:
                raise _UploadTooLargeError("上传请求超过 25 MB 上限（Content-Length 超限），已拒绝接收。")
        upload_name = None
        if is_multipart:
            form_data = await _parse_bounded_multipart_form(request)
            try:
                upload = form_data.get("file")
                if upload is None:
                    upload = next((value for value in form_data.values() if hasattr(value, "read")), None)
                if upload is None or not hasattr(upload, "read"):
                    raise ContractError("UPLOAD_TICKET_INVALID", "multipart upload requires a file field")
                buf = bytearray()
                try:
                    while True:
                        chunk = await upload.read(UPLOAD_READ_CHUNK_BYTES)
                        if not chunk:
                            break
                        if len(buf) + len(chunk) > MAX_USER_COHORT_BYTES:
                            raise _UploadTooLargeError("上传队列文件超过 25 MB 上限，已中止读取并清理临时缓冲。")
                        buf.extend(chunk)
                finally:
                    close = getattr(upload, "close", None)
                    if close is not None:
                        closed = close()
                        if hasattr(closed, "__await__"):
                            await closed
                raw = bytes(buf)
                upload_name = getattr(upload, "filename", None) or None
            finally:
                await form_data.close()
        else:
            seen_wire_bytes = 0
            body = bytearray()
            async for chunk in request.stream():
                seen_wire_bytes += len(chunk)
                if seen_wire_bytes > MAX_USER_COHORT_BYTES or len(body) + len(chunk) > MAX_USER_COHORT_BYTES:
                    raise _UploadTooLargeError("上传数据文件超过 25 MB 限制。")
                body.extend(chunk)
            raw = bytes(body)
        if len(raw) > MAX_USER_COHORT_BYTES:
            raise _UploadTooLargeError("上传数据文件超过 25 MB 限制。")
        saved = runner.consume_upload_ticket(request.path_params["ticket_id"], raw, filename=upload_name)
        from .mcp_tools import _session_view

        return JSONResponse(_session_view(saved), headers={"Cache-Control": "no-store"})
    except _UploadTooLargeError as exc:
        return JSONResponse(
            {"error": f"COHORT_FILE_TOO_LARGE: {exc}", "code": "COHORT_FILE_TOO_LARGE", "error_code": "COHORT_FILE_TOO_LARGE"},
            status_code=413,
            headers={"Cache-Control": "no-store"},
        )
    except MultiPartException as exc:
        return JSONResponse(
            {"error": f"INVALID_MULTIPART: {exc.message}", "code": "INVALID_MULTIPART", "error_code": "INVALID_MULTIPART"},
            status_code=400,
            headers={"Cache-Control": "no-store"},
        )
    except ContractError as exc:
        return _contract_error_json(exc)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400, headers={"Cache-Control": "no-store"})


async def api_upload_or_load_session(request):
    try:
        _check_same_origin(request)
        synth_only = is_synthetic_instance_only()
        ctype = request.headers.get("content-type", "").lower()
        media_type = ctype.split(";", 1)[0].strip()

        if synth_only and media_type != "application/json":
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例已硬锁关闭外部文件上传入口；请仅通过内置 SYN-* 合成样表或无数据模拟预演开展实验。",
            )

        cl_int = _parse_content_length(request)
        if cl_int is not None and cl_int > MAX_USER_COHORT_BYTES + MAX_MULTIPART_OVERHEAD_BYTES:
            raise _UploadTooLargeError("上传请求超过 25 MB 上限（Content-Length 超限），已拒绝接收。")

        if ctype.startswith("application/json"):
            from emulatrx_tte.sample_cohorts import SAMPLE_ID_ALIASES

            payload = await _read_json_body(request, max_bytes=16 * 1024 if synth_only else 256 * 1024)
            if synth_only:
                extra_keys = sorted(set(payload.keys()) - {"sample_id", "session_id", "user_note"})
                if extra_keys or str(payload.get("user_note") or "").strip():
                    raise ContractError(
                        "SYNTHETIC_INSTANCE_ONLY",
                        "纯合成隔离实例仅接受内置样表编号 sample_id（可选 session_id），禁止提交自由文本备注或额外字段。",
                    )
            raw_sample_id = str(payload.get("sample_id", "")).strip()
            sample_id = SAMPLE_ID_ALIASES.get(raw_sample_id, raw_sample_id)
            if sample_id not in SAMPLE_COHORT_SPECS:
                raise ContractError("INVALID_SAMPLE_ID", f"未知的内置样表编号：{raw_sample_id}")
            filename, raw = generate_sample_cohort_csv_bytes(
                sample_id,
                force_syn_ids=True if synth_only else None,
            )
            saved = runner.save_session_cohort(
                raw,
                filename,
                session_id=payload.get("session_id"),
                user_note="" if synth_only else str(payload.get("user_note", "")),
                sample_id=sample_id,
            )
        elif ctype.startswith("multipart/form-data"):
            form_data = await _parse_bounded_multipart_form(request)
            try:
                upload = form_data.get("file")
                if upload is None or not hasattr(upload, "read"):
                    raise ContractError("MISSING_FILE", "请选择要上传的 CSV / TSV 队列文件。")
                buf = bytearray()
                try:
                    while True:
                        chunk = await upload.read(UPLOAD_READ_CHUNK_BYTES)
                        if not chunk:
                            break
                        if len(buf) + len(chunk) > MAX_USER_COHORT_BYTES:
                            raise _UploadTooLargeError("上传队列文件超过 25 MB 上限，已中止读取并清理临时缓冲。")
                        buf.extend(chunk)
                finally:
                    await upload.close()
                raw = bytes(buf)
                filename = getattr(upload, "filename", None) or "uploaded_cohort.csv"
                user_note = str(form_data.get("user_note") or "")
                session_id = str(form_data.get("session_id") or "") or None
            finally:
                await form_data.close()
            saved = runner.save_session_cohort(raw, filename, session_id=session_id, user_note=user_note)
        else:
            raise ContractError("UNSUPPORTED_CONTENT_TYPE", "请通过文件上传表单或样表载入接口提交。")

        semantics = detect_missing_clinical_semantics_from_profile(saved["profile"])
        return JSONResponse(
            {
                "session_id": saved["session_id"],
                "profile": saved["profile"],
                "interpretation": _public_interpretation(saved["interpretation"]),
                "default_mapping": saved["default_mapping"],
                "missing_clinical_semantics": semantics.get("missing_clinical_semantics") or [],
                "llm_status": get_llm_status(),
            },
            headers={"Cache-Control": "no-store"},
        )
    except _UploadTooLargeError as exc:
        return JSONResponse(
            {"error": f"COHORT_FILE_TOO_LARGE: {exc}", "code": "COHORT_FILE_TOO_LARGE", "error_code": "COHORT_FILE_TOO_LARGE"},
            status_code=413,
            headers={"Cache-Control": "no-store"},
        )
    except MultiPartException as exc:
        return JSONResponse(
            {"error": f"INVALID_MULTIPART: {exc.message}", "code": "INVALID_MULTIPART", "error_code": "INVALID_MULTIPART"},
            status_code=400,
            headers={"Cache-Control": "no-store"},
        )
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_update_session_note(request):
    try:
        if is_synthetic_instance_only():
            _check_same_origin(request)
            raise ContractError(
                "SYNTHETIC_INSTANCE_ONLY",
                "纯合成隔离实例禁止写入自由文本会话备注。",
            )
        payload = await _read_json_body(request, max_bytes=16 * 1024)
        res = runner.update_session_note(request.path_params["session_id"], str(payload.get("user_note", "")))
        res["interpretation"] = _public_interpretation(res["interpretation"])
        return JSONResponse(res, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "SESSION_NOT_FOUND: SESSION_NOT_FOUND", "code": "SESSION_NOT_FOUND", "error_code": "SESSION_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )


async def api_get_session(request):
    try:
        sess = runner.get_session(request.path_params["session_id"])
    except ContractError as exc:
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "SESSION_NOT_FOUND: SESSION_NOT_FOUND", "code": "SESSION_NOT_FOUND", "error_code": "SESSION_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        {
            "session_id": sess["session_id"],
            "profile": sess["profile"],
            "interpretation": _public_interpretation(sess["interpretation"]),
            "default_mapping": sess["default_mapping"],
        },
        headers={"Cache-Control": "no-store"},
    )


async def api_delete_session(request):
    try:
        _check_same_origin(request)
        res = runner.delete_session(request.path_params["session_id"])
        return JSONResponse(res, status_code=200, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        if exc.code in ("SYNTHETIC_INSTANCE_ONLY", "ORIGIN_MISMATCH"):
            status_http = 403
        elif exc.code == "SESSION_NOT_FOUND":
            status_http = 404
        else:
            status_http = 400
        return JSONResponse(
            {"error": f"{exc.code}: {exc}", "code": exc.code, "error_code": exc.code, "session_deleted": False},
            status_code=status_http,
            headers={"Cache-Control": "no-store"},
        )
    except (OSError, RuntimeError) as exc:
        return JSONResponse(
            {"error": f"SESSION_WIPE_FAILED: {exc}", "code": "SESSION_WIPE_FAILED", "session_deleted": False},
            status_code=500,
            headers={"Cache-Control": "no-store"},
        )


async def api_parse_idea(request):
    try:
        payload = await _read_json_body(request, max_bytes=32 * 1024)
        pico = parse_research_idea_pico(
            str(payload.get("idea_text", "")),
            explicit_comparator=str(payload.get("comparator", "")),
        )
        return JSONResponse({"pico": pico, "llm_status": get_llm_status()}, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_search_rcts(request):
    try:
        payload = await _read_json_body(request, max_bytes=64 * 1024)
        session_id = str(payload.get("session_id", "")).strip()
        project_mode = str(payload.get("project_mode", "")).strip() or (
            SOURCE_MODE_USER_COHORT if session_id else ""
        )
        cond_in = str(payload.get("condition", "")).strip()
        intr_in = str(payload.get("intervention", "")).strip()
        comp_in = str(payload.get("comparator", "")).strip()
        out_in = str(payload.get("outcome", "")).strip()
        fu_in = float(payload["target_followup_days"]) if isinstance(payload.get("target_followup_days"), (int, float)) else None
        if session_id and (any((cond_in, intr_in, comp_in, out_in)) or fu_in is not None):
            runner.save_session_pico_overrides(
                session_id,
                condition=cond_in,
                intervention=intr_in,
                comparator=comp_in,
                outcome=out_in,
                target_followup_days=fu_in,
            )

        forbidden_list = list(runner.get_session_forbidden_values(session_id)) if session_id else []
        ctx_summary = payload.get("context_summary") if isinstance(payload.get("context_summary"), dict) else None
        sess_for_search = None
        if session_id:
            try:
                sess_for_search = runner.get_session(session_id)
                if ctx_summary is None:
                    ctx_summary = sess_for_search["interpretation"]
                else:
                    merged_ctx = dict(sess_for_search["interpretation"])
                    merged_ctx.update({k: v for k, v in ctx_summary.items() if v not in (None, "")})
                    ctx_summary = merged_ctx
            except ContractError as exc:
                if exc.code == "SYNTHETIC_INSTANCE_ONLY":
                    raise
                sess_for_search = None
        if session_id or project_mode == SOURCE_MODE_USER_COHORT:
            raw_probe = " ".join(
                [
                    str(payload.get("query", "")),
                    cond_in,
                    intr_in,
                    comp_in,
                    out_in,
                    json.dumps(ctx_summary or {}, ensure_ascii=False),
                ]
            )
            for tok in extract_untrusted_Note_forbidden_tokens(raw_probe):
                if tok not in forbidden_list:
                    forbidden_list.append(tok)
        res = search_candidate_rcts(
            str(payload.get("query", "")),
            condition=cond_in,
            intervention=intr_in,
            comparator=comp_in,
            outcome=out_in,
            target_followup_days=fu_in,
            project_mode=project_mode,
            context_summary=ctx_summary,
            max_results=int(payload.get("max_results", 6)),
            forbidden_values=tuple(forbidden_list),
        )
        return JSONResponse(res, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_draft_mapping_or_protocol(request):
    try:
        payload = await _read_json_body(request, max_bytes=128 * 1024)
        pmode = str(payload.get("project_mode", ""))
        target_rct = payload.get("target_rct") if isinstance(payload.get("target_rct"), dict) else None
        if not target_rct and str(payload.get("nct_id", "")).strip():
            target_rct = fetch_rct_by_nct(str(payload["nct_id"]).strip())
        confirm_arm = bool(payload.get("confirm_arm_mismatch") is True)
        confirm_proto = bool(payload.get("confirm_protocol_mismatch") is True)
        cond_ovr = str(payload.get("condition", "")).strip()
        intr_ovr = str(payload.get("intervention", "")).strip()
        comp_ovr = str(payload.get("comparator", "")).strip()
        out_ovr = str(payload.get("outcome", "")).strip()
        fu_ovr = float(payload["target_followup_days"]) if isinstance(payload.get("target_followup_days"), (int, float)) else None

        if pmode == SOURCE_MODE_USER_COHORT:
            session_id = str(payload.get("session_id", ""))
            if any((cond_ovr, intr_ovr, comp_ovr, out_ovr)) or fu_ovr is not None:
                runner.save_session_pico_overrides(
                    session_id,
                    condition=cond_ovr,
                    intervention=intr_ovr,
                    comparator=comp_ovr,
                    outcome=out_ovr,
                    target_followup_days=fu_ovr,
                )
            sess = runner.get_session(session_id)
            mapping = recommend_column_mapping(sess["profile"], target_rct=target_rct)
            if target_rct:
                pctx = runner.resolve_user_cohort_pico_context(
                    sess,
                    mapping,
                    condition_override=cond_ovr,
                    intervention_override=intr_ovr,
                    comparator_override=comp_ovr,
                    outcome_override=out_ovr,
                    target_followup_days_override=fu_ovr,
                )
                target_rct = verify_and_enrich_target_rct(
                    target_rct,
                    intervention=pctx["intervention"],
                    comparator=pctx["comparator"],
                    target_condition=pctx["target_condition"],
                    target_outcome=pctx["target_outcome"],
                    target_followup_days=pctx["target_followup_days"],
                    project_mode=SOURCE_MODE_USER_COHORT,
                    confirm_arm_mismatch=confirm_arm,
                    confirm_protocol_mismatch=confirm_proto,
                )
            return JSONResponse(
                {"project_mode": pmode, "mapping": mapping, "target_rct": target_rct, "pico_context": pctx if target_rct else None},
                headers={"Cache-Control": "no-store"},
            )
        if pmode == SOURCE_MODE_SIMULATED_COHORT:
            pico = payload.get("pico") if isinstance(payload.get("pico"), dict) else None
            sim_cfg = dict(payload.get("sim_config")) if isinstance(payload.get("sim_config"), dict) else {}
            if intr_ovr:
                sim_cfg.setdefault("intervention", intr_ovr)
            if comp_ovr:
                sim_cfg.setdefault("comparator", comp_ovr)
            proto_in = payload.get("protocol") if isinstance(payload.get("protocol"), dict) else None
            eff_pico, sim_intr, sim_comp = runner.resolve_simulated_effective_pico(
                pico=pico,
                idea_text=str(payload.get("idea_text", "")),
                condition=cond_ovr,
                intervention=intr_ovr,
                comparator=comp_ovr,
                outcome=out_ovr,
                sim_config=sim_cfg,
                protocol=proto_in,
                target_rct=target_rct,
            )
            if target_rct:
                target_rct = verify_and_enrich_target_rct(
                    target_rct,
                    intervention=sim_intr,
                    comparator=sim_comp,
                    target_condition=str((eff_pico or {}).get("condition_query_en") or "").strip(),
                    target_outcome=str((eff_pico or {}).get("outcome_query_en") or (eff_pico or {}).get("primary_outcome") or "").strip(),
                    target_followup_days=fu_ovr,
                    project_mode=SOURCE_MODE_SIMULATED_COHORT,
                    confirm_arm_mismatch=confirm_arm,
                    confirm_protocol_mismatch=confirm_proto,
                )
            proto, dgp = build_simulated_protocol_and_dgp(
                target_rct=target_rct,
                pico=eff_pico,
                sim_config=sim_cfg,
            )
            return JSONResponse(
                {"project_mode": pmode, "protocol": proto, "dgp_preview": dgp, "target_rct": target_rct},
                headers={"Cache-Control": "no-store"},
            )
        raise ContractError("UNSUPPORTED_SOURCE_MODE", f"Unsupported project_mode: {pmode}")
    except ContractError as exc:
        return _contract_error_json(exc)


async def _launch_dual_run_payload(payload: dict, forced_mode: str | None = None) -> JSONResponse:
    pmode = forced_mode or str(payload.get("project_mode", ""))
    target_rct = payload.get("target_rct") if isinstance(payload.get("target_rct"), dict) else None
    if not target_rct and str(payload.get("nct_id", "")).strip():
        target_rct = fetch_rct_by_nct(str(payload["nct_id"]).strip())
    confirm_arm = bool(payload.get("confirm_arm_mismatch") is True)
    confirm_proto = bool(payload.get("confirm_protocol_mismatch") is True)
    cond_ovr = str(payload.get("condition", "")).strip()
    intr_ovr = str(payload.get("intervention", "")).strip()
    comp_ovr = str(payload.get("comparator", "")).strip()
    out_ovr = str(payload.get("outcome", "")).strip()
    fu_ovr = float(payload["target_followup_days"]) if isinstance(payload.get("target_followup_days"), (int, float)) else None

    if pmode == SOURCE_MODE_USER_COHORT:
        session_id = str(payload.get("session_id", ""))
        if any((cond_ovr, intr_ovr, comp_ovr, out_ovr)) or fu_ovr is not None:
            runner.save_session_pico_overrides(
                session_id,
                condition=cond_ovr,
                intervention=intr_ovr,
                comparator=comp_ovr,
                outcome=out_ovr,
                target_followup_days=fu_ovr,
            )
        sess = runner.get_session(session_id)
        mapping = payload.get("mapping")
        if mapping is None:
            mapping = recommend_column_mapping(sess["profile"], target_rct=target_rct)
        if not isinstance(mapping, dict):
            raise ContractError("INVALID_MAPPING", "mapping must be an object")
        mapping = dict(mapping)
        apply_timeline_window(mapping, {key: payload[key] for key in ("landmark_time", "landmark_days", "landmark_day", "horizons", "horizon_days", "horizon") if key in payload})
        status = runner.start_user_cohort(
            session_id,
            mapping,
            target_rct=target_rct,
            condition_override=cond_ovr,
            intervention_override=intr_ovr,
            comparator_override=comp_ovr,
            outcome_override=out_ovr,
            target_followup_days_override=fu_ovr,
            confirm_arm_mismatch=confirm_arm,
            confirm_protocol_mismatch=confirm_proto,
        )
    elif pmode == SOURCE_MODE_SIMULATED_COHORT:
        pico = payload.get("pico") if isinstance(payload.get("pico"), dict) else None
        idea_txt = str(payload.get("idea_text", ""))
        proto_in = payload.get("protocol") if isinstance(payload.get("protocol"), dict) else None
        sim_config = dict(payload.get("sim_config")) if isinstance(payload.get("sim_config"), dict) else {}
        if intr_ovr:
            sim_config["intervention"] = intr_ovr
        if comp_ovr:
            sim_config["comparator"] = comp_ovr
        apply_timeline_window(sim_config, {key: payload[key] for key in ("landmark_time", "landmark_days", "landmark_day", "horizons", "horizon_days", "horizon") if key in payload})
        status = runner.start_simulated_cohort(
            target_rct=target_rct,
            pico=pico,
            idea_text=idea_txt,
            condition=cond_ovr,
            intervention=intr_ovr,
            comparator=comp_ovr,
            outcome=out_ovr,
            protocol=proto_in,
            sim_config=sim_config,
            confirm_arm_mismatch=confirm_arm,
            confirm_protocol_mismatch=confirm_proto,
        )
    else:
        raise ContractError("UNSUPPORTED_SOURCE_MODE", f"Unsupported project_mode: {pmode}")
    return JSONResponse(
        {
            **status,
            "status_url": f"/api/dual-runs/{status['run_id']}",
            "view_url": f"/runs/{status['run_id']}",
            "report_url": f"/runs/{status['run_id']}/report",
        },
        status_code=202,
        headers={"Cache-Control": "no-store"},
    )


async def api_diagnose_preflight(request):
    try:
        payload = await _read_json_body(request, max_bytes=256 * 1024)
        return JSONResponse(runner.diagnose_preflight(payload), headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_design_preflight(request):
    try:
        payload = await _read_json_body(request, max_bytes=128 * 1024)
        return JSONResponse(preflight_synthetic_design(runner, payload), headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_design_freeze(request):
    try:
        payload = await _read_json_body(request, max_bytes=4096)
        return JSONResponse(freeze_synthetic_design(runner, payload), headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_design_run(request):
    try:
        payload = await _read_json_body(request, max_bytes=4096)
        result = run_frozen_synthetic_design(runner, payload)
        return JSONResponse(result, status_code=202 if result["state"] in ("queued", "running") else 200,
                            headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_start_dual_run(request):
    try:
        payload = await _read_json_body(request, max_bytes=128 * 1024)
        return await _launch_dual_run_payload(payload)
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_start_v1_user_cohort_run(request):
    try:
        payload = await _read_json_body(request, max_bytes=128 * 1024)
        return await _launch_dual_run_payload(payload, forced_mode=SOURCE_MODE_USER_COHORT)
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_start_v1_simulated_run(request):
    try:
        payload = await _read_json_body(request, max_bytes=128 * 1024)
        return await _launch_dual_run_payload(payload, forced_mode=SOURCE_MODE_SIMULATED_COHORT)
    except ContractError as exc:
        return _contract_error_json(exc)


def _ccw_report_html(run_id: str) -> str | None:
    """Read a published CCW report under shared tenant lock when the dual-mode renderer has no protocol payload."""
    try:
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            path = runner._path(run_id, user_namespace=ns) / "ccw_preview_report.html"
            if path.is_symlink() or not path.is_file():
                return None
            return path.read_text(encoding="utf-8")
    except (ContractError, OSError, UnicodeError):
        return None


def _render_dualmode_or_ccw(result: dict, *, standalone_report: bool = False) -> str:
    kind = result.get("run_kind") or result.get("kind")
    if kind == "grace_period_ccw" or "normalized_protocol" not in result:
        try:
            return render_dualmode_run_view(result, runner.root, standalone_report=standalone_report)
        except KeyError:
            run_id_str = str(result.get("run_id") or "")
            report = _ccw_report_html(run_id_str)
            if report is not None:
                return report
            if kind == "grace_period_ccw" and run_id_str:
                try:
                    return render_ccw_run_or_blocked_html(
                        runner._path(run_id_str),
                        result,
                        standalone_report=standalone_report,
                    )
                except (ContractError, OSError, ValueError):
                    pass
            return f"<p>运行状态：{html.escape(str(result.get('state') or ''))}</p>"
    return render_dualmode_run_view(result, runner.root, standalone_report=standalone_report)


async def api_get_dual_run(request):
    run_id = request.path_params["run_id"]
    try:
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            result = runner.get(run_id)
            out = dict(result)
            out.update(runner.get_handback_status(run_id))
            if result.get("state") not in ("queued", "running") and result.get("kind") not in ("synthetic_tte", "transportability_iosw"):
                kind = result.get("run_kind") or result.get("kind")
                if kind == "grace_period_ccw" or "normalized_protocol" not in result:
                    try:
                        out["rendered_html"] = render_dualmode_run_view(result, runner.root)
                    except KeyError:
                        report = _ccw_report_html(run_id)
                        if report is not None:
                            out["report_html"] = report
                else:
                    out["rendered_html"] = render_dualmode_run_view(result, runner.root)
    except ContractError as exc:
        if exc.code in ("SYNTHETIC_INSTANCE_ONLY", "PATH_TRAVERSAL_BLOCKED", "TRANSPORTABILITY_DISABLED"):
            return _contract_error_json(exc)
        return JSONResponse({"error": "运行不存在或已清除。"}, status_code=404)
    except (OSError, ValueError, KeyError):
        return JSONResponse({"error": "运行不存在或已清除。"}, status_code=404)
    return JSONResponse(out, headers={"Cache-Control": "no-store"})


async def api_cancel_synthetic_run(request):
    try:
        _check_same_origin(request)
        return JSONResponse(
            runner.cancel_synthetic(request.path_params["run_id"]),
            status_code=202,
            headers={"Cache-Control": "no-store"},
        )
    except ContractError as exc:
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "RUN_NOT_FOUND: 运行不存在或已清除。", "code": "RUN_NOT_FOUND", "error_code": "RUN_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )


async def api_get_artifact_manifest(request):
    try:
        return JSONResponse(runner.artifact_manifest(request.path_params["run_id"]), headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "RUN_NOT_FOUND: 运行不存在或已清除。", "code": "RUN_NOT_FOUND", "error_code": "RUN_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )


async def api_acknowledge_handback(request):
    try:
        payload = await _read_json_body(request, max_bytes=128 * 1024)
        return JSONResponse(
            runner.acknowledge_handback(
                request.path_params["run_id"],
                manifest_sha256=payload.get("manifest_sha256"),
                client_saved_confirmed=payload.get("client_saved_confirmed"),
                verified_artifacts=payload.get("verified_artifacts"),
                client_note=payload.get("client_note", ""),
            ),
            headers={"Cache-Control": "no-store"},
        )
    except ContractError as exc:
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "RUN_NOT_FOUND: 运行不存在或已清除。", "code": "RUN_NOT_FOUND", "error_code": "RUN_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )


# ----------------------------------------------------------------------
# Browser Pages (Workbench Home + Dual-Mode & Legacy Run/Report Views)
# ----------------------------------------------------------------------


async def home(request):
    return page(
        workbench_home_view(
            wizard_ccw_enabled=is_wizard_ccw_enabled(),
            wizard_longitudinal_enabled=is_wizard_longitudinal_enabled(),
            benchmarking_enabled=is_benchmarking_enabled(),
            synthetic_instance_only=is_synthetic_instance_only(),
            startup_purge_disabled=is_startup_purge_disabled(),
        )
    )


_SUBJECT_ERROR_STATUS = {
    "RUN_NOT_FOUND": 404,
    "INVALID_RUN_ID": 404,
    "SUBJECT_TRAJECTORY_NOT_FOUND": 404,
    "PROTOCOL_SHA256_MISMATCH": 422,
    "SYNTHETIC_ONLY_VIOLATION": 422,
    "SYNTHETIC_INSTANCE_ONLY": 403,
    "PATH_TRAVERSAL_BLOCKED": 422,
    "CCW_TRAJECTORY_SOURCE_MISSING": 404,
    "CCW_TRAJECTORY_DRIFT": 422,
}


def _subject_trajectory_error(exc: ContractError) -> JSONResponse:
    status_http = _SUBJECT_ERROR_STATUS.get(exc.code, 422)
    return JSONResponse(
        {
            "error": f"{exc.code}: {exc}",
            "code": exc.code,
            "error_code": exc.code,
            "synthetic_only": True,
            "non_counterfactual_notice": NON_COUNTERFACTUAL_NOTICE,
            "effect_estimates_omitted": True,
        },
        status_code=status_http,
        headers={"Cache-Control": "no-store"},
    )


def _ccw_run_dir_for_subject_view(run_id: str) -> Path:
    try:
        run_dir = runner._path(run_id)  # noqa: SLF001 - namespace-scoped containment
    except ContractError:
        raise
    if is_synthetic_instance_only():
        verify_synthetic_run_dir(run_dir)
    status_path = run_dir / "status.json"
    if status_path.is_symlink() or not status_path.is_file():
        raise ContractError("RUN_NOT_FOUND", "运行不存在或已清除。")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("kind") != "grace_period_ccw" or status.get("project_mode") != "synthetic_only":
        raise ContractError("SYNTHETIC_ONLY_VIOLATION", "单主体克隆时间轴只接受 synthetic_only 合成 CCW 运行。")
    if str(status.get("user_namespace") or "default") != runner._namespace():  # noqa: SLF001
        raise ContractError("RUN_NOT_FOUND", "运行不存在或已清除。")
    return run_dir


def _subject_view_document(request, subject_id: str | None):
    if not is_wizard_ccw_enabled():
        raise ContractError("WIZARD_CCW_FEATURE_DISABLED", "五步向导合成宽限期 CCW 实验台当前已关闭。")
    query = {key: request.query_params[key] for key in request.query_params.keys()}
    reject_non_synthetic_request(query=query, subject_id=subject_id)
    ns = runner._namespace()  # noqa: SLF001
    with runner._tenant_lock(ns, shared=True):  # noqa: SLF001
        try:
            run_dir = _ccw_run_dir_for_subject_view(request.path_params["run_id"])
            document = load_trajectory_document(run_dir)
        except FileNotFoundError as exc:
            raise ContractError("RUN_NOT_FOUND", "运行不存在或已清除。") from exc
        assert_requested_provenance(document, query.get("protocol_sha256"))
        return document


async def api_v1_tte_ccw_subjects(request):
    if not is_wizard_ccw_enabled():
        return JSONResponse(wizard_ccw_disabled_payload(), status_code=503, headers={"Cache-Control": "no-store"})
    try:
        document = _subject_view_document(request, None)
        return JSONResponse(subject_index_payload(document), headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        if exc.code == "WIZARD_CCW_FEATURE_DISABLED":
            return JSONResponse(wizard_ccw_disabled_payload(), status_code=503, headers={"Cache-Control": "no-store"})
        return _subject_trajectory_error(exc)


async def api_v1_tte_ccw_subject_detail(request):
    if not is_wizard_ccw_enabled():
        return JSONResponse(wizard_ccw_disabled_payload(), status_code=503, headers={"Cache-Control": "no-store"})
    try:
        subject_id = request.path_params["subject_id"]
        document = _subject_view_document(request, subject_id)
        return JSONResponse(subject_detail_payload(document, subject_id), headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        if exc.code == "WIZARD_CCW_FEATURE_DISABLED":
            return JSONResponse(wizard_ccw_disabled_payload(), status_code=503, headers={"Cache-Control": "no-store"})
        return _subject_trajectory_error(exc)


async def api_v1_tte_ccw_subject_trajectories(request):
    """PRD alias: ``GET /api/v1/tte/ccw/runs/{run_id}/subject-trajectories``."""
    if not is_wizard_ccw_enabled():
        return JSONResponse(wizard_ccw_disabled_payload(), status_code=503, headers={"Cache-Control": "no-store"})
    subject_id = request.query_params.get("subject_id")
    try:
        document = _subject_view_document(request, subject_id if subject_id else None)
        payload = subject_detail_payload(document, subject_id) if subject_id else subject_index_payload(document)
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        if exc.code == "WIZARD_CCW_FEATURE_DISABLED":
            return JSONResponse(wizard_ccw_disabled_payload(), status_code=503, headers={"Cache-Control": "no-store"})
        return _subject_trajectory_error(exc)


async def api_v1_tte_ccw_run_synthetic(request):
    if not is_wizard_ccw_enabled():
        return JSONResponse(
            wizard_ccw_disabled_payload(),
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )
    try:
        payload = await _read_json_body(request, max_bytes=64 * 1024)
        response_data = execute_wizard_ccw_synthetic(payload, runner)
        return JSONResponse(response_data, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_v1_tte_ltmle_run_synthetic(request):
    try:
        payload=await _read_json_body(request,max_bytes=2_100_000)
        if not isinstance(payload,dict):raise ContractError("INVALID_LTMLE_PROTOCOL","INVALID_LTMLE_PROTOCOL: object required")
        async_mode = request.query_params.get("async") == "1"
        result = runner.run_ltmle_synthetic(payload.get('protocol'),seed=payload.get('seed',42),cases=payload.get('cases',500),cohort_csv=payload.get('cohort_csv'),wait=not async_mode)
        if async_mode:
            rid = result["run_id"]
            return JSONResponse({**result, "status_url": f"/api/dual-runs/{rid}", "cancel_url": f"/api/v1/tte/runs/{rid}/cancel"}, status_code=202, headers={'Cache-Control':'no-store'})
        return JSONResponse(result,headers={'Cache-Control':'no-store'})
    except ContractError as exc:return _contract_error_json(exc)

async def api_v1_tte_gformula_run_synthetic(request):
    try:
        payload=await _read_json_body(request,max_bytes=2_100_000)
        if not isinstance(payload,dict):raise ContractError("INVALID_GFORMULA_PROTOCOL","INVALID_GFORMULA_PROTOCOL: object required")
        async_mode = request.query_params.get("async") == "1"
        result = runner.run_gformula_synthetic(payload.get('protocol'),seed=payload.get('seed',42),cases=payload.get('cases',500),cohort_csv=payload.get('cohort_csv'),wait=not async_mode)
        if async_mode:
            rid = result["run_id"]
            return JSONResponse({**result, "status_url": f"/api/dual-runs/{rid}", "cancel_url": f"/api/v1/tte/runs/{rid}/cancel"}, status_code=202, headers={'Cache-Control':'no-store'})
        return JSONResponse(result,headers={'Cache-Control':'no-store'})
    except ContractError as exc:return _contract_error_json(exc)

async def api_v1_tte_misclassification_qba(request):
    try:
        from emulatrx_tte.misclassification_qba import _safe_public
        payload = await _read_json_body(request, max_bytes=65536)
        _safe_public(payload)
        if set(payload) - {"protocol", "upstream_run_id"} or "protocol" not in payload:
            raise ContractError("INVALID_MISCLASSIFICATION_PROTOCOL", "request requires protocol and optional upstream_run_id only")
        async_mode = request.query_params.get("async") == "1"
        result = runner.run_outcome_misclassification_qba(payload["protocol"], upstream_run_id=payload.get("upstream_run_id"), wait=not async_mode)
        if async_mode:
            rid = result["run_id"]
            return JSONResponse({**result, "status_url": f"/api/dual-runs/{rid}", "cancel_url": f"/api/v1/tte/runs/{rid}/cancel"}, status_code=202, headers={"Cache-Control": "no-store"})
        return JSONResponse(result, status_code=409 if result.get("gate_status") == "blocked" else 200,
                            headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)
    except GateBlockedError as exc:
        return JSONResponse({"error_code": exc.code, "gate_status": "blocked"}, status_code=409,
                            headers={"Cache-Control": "no-store"})


async def api_v1_tte_exposure_misclassification_qba(request):
    try:
        from emulatrx_tte.misclassification_qba import _safe_public
        payload = await _read_json_body(request, max_bytes=65536)
        _safe_public(payload)
        if not isinstance(payload, dict) or set(payload) - {"protocol", "upstream_run_id"} or "protocol" not in payload:
            raise ContractError("INVALID_EXPOSURE_MISCLASSIFICATION_PROTOCOL", "request requires protocol and optional upstream_run_id only")
        result = runner.run_exposure_misclassification_qba(payload["protocol"], upstream_run_id=payload.get("upstream_run_id"))
        return JSONResponse(result, status_code=409 if result.get("gate_status") == "blocked" else 200,
                            headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)
    except GateBlockedError as exc:
        return JSONResponse({"error_code": exc.code, "gate_status": "blocked"}, status_code=409,
                            headers={"Cache-Control": "no-store"})


async def api_v1_tte_transportability_run_synthetic(request):
    try:
        from emulatrx_tte.transportability import assert_transportability_enabled
        _check_same_origin(request)
        assert_transportability_enabled()
        payload = await _read_json_body(request, max_bytes=4_500_000)
        if not isinstance(payload, dict):
            raise ContractError("INVALID_TRANSPORTABILITY_PROTOCOL", "request body must be an object")
        if payload.get("data_mode") not in (None, "synthetic_only"):
            raise ContractError("TRANSPORTABILITY_SYNTHETIC_ONLY", "data_mode must be synthetic_only")
        forbidden_row_keys = {"raw_records", "rows", "records", "patients", "subjects", "ipd"}
        if set(payload) & forbidden_row_keys:
            raise ContractError("ROW_LEVEL_DATA_PROHIBITED", "row-level JSON arrays are prohibited")
        allowed_keys = {"protocol", "source_cohort_csv", "target_cohort_csv", "data_mode"}
        if set(payload) - allowed_keys or "protocol" not in payload:
            raise ContractError(
                "INVALID_TRANSPORTABILITY_PROTOCOL",
                "request requires protocol and optional source_cohort_csv/target_cohort_csv only",
            )
        result = runner.run_transportability_iosw(
            payload["protocol"],
            source_cohort_csv=payload.get("source_cohort_csv"),
            target_cohort_csv=payload.get("target_cohort_csv"),
        )
        return JSONResponse(
            result,
            status_code=409 if result.get("gate_status") == "blocked" else 200,
            headers={"Cache-Control": "no-store"},
        )
    except ContractError as exc:
        return _contract_error_json(exc)
    except GateBlockedError as exc:
        return JSONResponse(
            {
                "error_code": exc.code,
                "gate_status": "blocked",
                "diagnostics": getattr(exc, "diagnostics", None),
            },
            status_code=409,
            headers={"Cache-Control": "no-store"},
        )


async def api_v1_tte_transportability_get_run(request):
    try:
        from emulatrx_tte.transportability import assert_transportability_enabled
        assert_transportability_enabled()
        run_id = request.path_params["run_id"]
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            result = runner.get(run_id)
        if result.get("kind") != "transportability_iosw":
            raise ContractError("RUN_NOT_FOUND", "Run not found for transportability")
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "RUN_NOT_FOUND: 运行不存在或已清除。", "code": "RUN_NOT_FOUND", "error_code": "RUN_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )


async def api_v1_tte_transportability_get_report(request):
    try:
        from emulatrx_tte.transportability import assert_transportability_enabled
        assert_transportability_enabled()
        run_id = request.path_params["run_id"]
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            result = runner.get(run_id)
            if result.get("kind") != "transportability_iosw":
                raise ContractError("RUN_NOT_FOUND", "Run not found for transportability")
            if result.get("state") not in ("completed", "blocked"):
                raise ContractError("HANDBACK_RUN_NOT_READY", "报告尚未生成。")
            root = runner._path(run_id, user_namespace=ns)
            report = runner._assert_run_artifact_contained(root, root / "transportability_report.html")
            if not report.is_file():
                raise ContractError("ARTIFACT_NOT_FOUND", "报告不存在或已过期。")
            raw = report.read_bytes()
        response = Response(raw, media_type="text/html", headers={"Cache-Control": "no-store"})
        if request.query_params.get("download") == "1":
            response.headers["Content-Disposition"] = f'attachment; filename="emulatrx-transportability-iosw-{run_id}.html"'
        return response
    except ContractError as exc:
        if exc.code == "ARTIFACT_NOT_FOUND":
            return JSONResponse(
                {"error": "ARTIFACT_NOT_FOUND: 报告不存在或已过期。", "code": "ARTIFACT_NOT_FOUND", "error_code": "ARTIFACT_NOT_FOUND"},
                status_code=404,
                headers={"Cache-Control": "no-store"},
            )
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "RUN_NOT_FOUND: 运行不存在或已清除。", "code": "RUN_NOT_FOUND", "error_code": "RUN_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )


async def api_v1_tte_transportability_get_manifest(request):
    try:
        from emulatrx_tte.transportability import assert_transportability_enabled
        assert_transportability_enabled()
        run_id = request.path_params["run_id"]
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            result = runner.get(run_id)
            if result.get("kind") != "transportability_iosw":
                raise ContractError("RUN_NOT_FOUND", "Run not found for transportability")
            manifest = runner.artifact_manifest(run_id)
        return JSONResponse(manifest, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "RUN_NOT_FOUND: 运行不存在或已清除。", "code": "RUN_NOT_FOUND", "error_code": "RUN_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )


async def api_v1_tte_transportability_get_artifact(request):
    try:
        from emulatrx_tte.transportability import assert_transportability_enabled
        assert_transportability_enabled()
        run_id = request.path_params["run_id"]
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            result = runner.get(run_id)
            if result.get("kind") != "transportability_iosw":
                raise ContractError("RUN_NOT_FOUND", "Run not found for transportability")
            raw_bytes, filename, media_type = runner.read_artifact_bytes(
                run_id,
                request.path_params["name"],
            )
    except ContractError as exc:
        if exc.code == "ARTIFACT_NOT_FOUND":
            return JSONResponse(
                {"error": "ARTIFACT_NOT_FOUND: 产物不存在或不可访问。", "code": "ARTIFACT_NOT_FOUND", "error_code": "ARTIFACT_NOT_FOUND"},
                status_code=404,
                headers={"Cache-Control": "no-store"},
            )
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse(
            {"error": "RUN_NOT_FOUND: 运行不存在或已清除。", "code": "RUN_NOT_FOUND", "error_code": "RUN_NOT_FOUND"},
            status_code=404,
            headers={"Cache-Control": "no-store"},
        )
    return Response(
        raw_bytes,
        media_type=media_type,
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


async def api_v1_tte_sequential_run_synthetic(request):
    try:
        payload = await _read_json_body(request, max_bytes=2_100_000)
        if not isinstance(payload, dict):
            raise ContractError("INVALID_SEQUENTIAL_PROTOCOL", "request body must be an object")
        from emulatrx_tte._common import is_sequential_trials_enabled
        if not is_sequential_trials_enabled():
            raise ContractError("SEQUENTIAL_TRIALS_DISABLED", "Sequential trials are disabled")
        async_mode = request.query_params.get("async") == "1"
        result = runner.run_sequential_synthetic(payload.get("protocol"), seed=payload.get("seed", 42), cases=payload.get("cases", 500), cohort_csv=payload.get("cohort_csv"), wait=not async_mode)
        if async_mode:
            rid = result["run_id"]
            return JSONResponse({**result, "status_url": f"/api/dual-runs/{rid}", "cancel_url": f"/api/v1/tte/runs/{rid}/cancel"}, status_code=202, headers={"Cache-Control": "no-store"})
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_v1_tte_wizard_longitudinal(request):
    try:
        payload = await _read_json_body(request, max_bytes=2_100_000)
        if request.query_params.get("async") == "1":
            started = start_wizard_longitudinal(payload, runner, request.path_params["method"])
            return JSONResponse(started, status_code=202, headers={"Cache-Control": "no-store"})
        result = execute_wizard_longitudinal(payload, runner, request.path_params["method"])
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_v1_tte_wizard_longitudinal_status(request):
    try:
        result = get_wizard_longitudinal_result(
            request.path_params["run_id"],
            runner,
            request.path_params["method"],
        )
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_v1_tte_wizard_misclassification(request):
    try:
        payload = await _read_json_body(request, max_bytes=65536)
        if request.query_params.get("async") == "1":
            started = start_wizard_misclassification(payload, runner)
            return JSONResponse(started, status_code=202, headers={"Cache-Control": "no-store"})
        result = execute_wizard_misclassification(payload, runner)
        return JSONResponse(result, status_code=409 if not result["gate_passed"] else 200,
                            headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)
    except GateBlockedError as exc:
        return JSONResponse({"error_code": exc.code, "gate_status": "blocked", "gate_passed": False,
                             "exit_code": 3, "benchmark_badges_enabled": False}, status_code=409,
                            headers={"Cache-Control": "no-store"})


async def api_v1_tte_wizard_misclassification_status(request):
    try:
        result = get_wizard_misclassification_result(request.path_params["run_id"], runner)
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc)


async def api_v1_tte_benchmark(request):
    if not is_benchmarking_enabled():
        return JSONResponse(
            benchmarking_disabled_payload(),
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )
    try:
        payload = await _read_json_body(request)
        report = execute_rest_benchmark(payload, runner)
        return JSONResponse(report, headers={"Cache-Control": "no-store"})
    except ContractError as exc:
        return _contract_error_json(exc, extra={"interpretive_guardrail": interpretive_guardrail()})
    except FileNotFoundError:
        return _contract_error_json(
            ContractError("RUN_NOT_FOUND", "RUN_NOT_FOUND"),
            extra={"interpretive_guardrail": interpretive_guardrail()},
        )


async def new_protocol(request):
    return page(form(DEFAULT_PROTOCOL))


async def edit_protocol(request):
    try:
        fields = await _form_fields(request)
        return page(form(DEFAULT_PROTOCOL, values=fields))
    except (ContractError, ValueError, UnicodeError) as exc:
        detail = f"{exc.code}: {exc}" if isinstance(exc, ContractError) else str(exc)
        err_status = 403 if isinstance(exc, ContractError) and exc.code == "ORIGIN_MISMATCH" else 400
        return page(form(DEFAULT_PROTOCOL, errors={"study_title": detail}), status=err_status)


async def validate_form(request):
    fields = {}
    try:
        fields = await _form_fields(request)
        normalized, settings = _protocol_from_form(fields)
        return page(review_view(fields, normalized, settings))
    except (ContractError, FormError, ValueError, UnicodeError) as exc:
        field = exc.field if isinstance(exc, FormError) else "study_title"
        detail = f"{exc.code}: {exc}" if isinstance(exc, ContractError) else str(exc)
        err_status = 403 if isinstance(exc, ContractError) and exc.code == "ORIGIN_MISMATCH" else 400
        return page(form(DEFAULT_PROTOCOL, values=fields, errors={field: detail}), status=err_status)


async def create_run(request):
    fields = {}
    try:
        fields = await _form_fields(request)
        protocol, settings = _protocol_from_form(fields)
        run = runner.start(protocol, **settings)
        return RedirectResponse(f"/runs/{run['run_id']}", status_code=303)
    except (ContractError, FormError, ValueError, UnicodeError) as exc:
        field = exc.field if isinstance(exc, FormError) else "study_title"
        detail = f"{exc.code}: {exc}" if isinstance(exc, ContractError) else str(exc)
        if isinstance(exc, ContractError) and exc.code == "ORIGIN_MISMATCH":
            err_status = 403
        elif isinstance(exc, ContractError) and exc.code in ("BUSY", "QUOTA_EXHAUSTED_PROTECTED"):
            err_status = 429
        else:
            err_status = 400
        return page(form(DEFAULT_PROTOCOL, values=fields, errors={field: detail}), status=err_status)


async def show_run(request):
    run_id = request.path_params["run_id"]
    try:
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            result = runner.get(run_id)
            handback = runner.get_handback_status(run_id)
            run_parent = runner._path(run_id, user_namespace=ns).parent
            is_running = result["state"] in ("queued", "running")
            handback_banner = f"<p class='eyebrow'>回传收妥状态：<code>{html.escape(handback['handback_state'])}</code></p>"
            if result.get("kind") == "ltmle":
                from emulatrx_tte._common import is_ltmle_enabled
                if not is_ltmle_enabled():return _contract_error_json(ContractError("LTMLE_DISABLED","LTMLE_DISABLED: module disabled"))
                if is_running or result["state"] in ("failed", "interrupted"):
                    return page(handback_banner + result_view(result, run_parent), refresh=is_running)
                root=runner._path(run_id,user_namespace=ns)
                report=runner._assert_run_artifact_contained(root,root/'ltmle_report.html')
                if not report.is_file():return page("报告不存在或已过期。",status=404)
                response=Response(report.read_bytes(),media_type='text/html',headers={'Cache-Control':'no-store'})
                if request.query_params.get('download')=='1':response.headers['Content-Disposition']=f'attachment; filename="emulatrx-ltmle-report-{run_id}.html"'
                return response
            if result.get("kind") == "gformula":
                from emulatrx_tte._common import is_gformula_enabled
                if not is_gformula_enabled():return _contract_error_json(ContractError("GFORMULA_DISABLED","GFORMULA_DISABLED: module disabled"))
                if is_running or result["state"] in ("failed", "interrupted"):
                    return page(handback_banner + result_view(result, run_parent), refresh=is_running)
                root=runner._path(run_id,user_namespace=ns)
                report=runner._assert_run_artifact_contained(root,root/'gformula_report.html')
                if not report.is_file():return page("报告不存在或已过期。",status=404)
                response=Response(report.read_bytes(),media_type='text/html',headers={'Cache-Control':'no-store'})
                if request.query_params.get('download')=='1':response.headers['Content-Disposition']=f'attachment; filename="emulatrx-gformula-report-{run_id}.html"'
                return response
            if result.get("kind") == "sequential_trials":
                from emulatrx_tte._common import is_sequential_trials_enabled
                if not is_sequential_trials_enabled():
                    return _contract_error_json(ContractError("SEQUENTIAL_TRIALS_DISABLED", "SEQUENTIAL_TRIALS_DISABLED: Sequential trials are disabled"))
                if is_running or result["state"] in ("failed", "interrupted"):
                    return page(handback_banner + result_view(result, run_parent), refresh=is_running)
                root = runner._path(run_id, user_namespace=ns)
                report = runner._assert_run_artifact_contained(root, root / "sequential_report.html")
                if not report.is_file(): return page("运行报告不存在。", status=404)
                return Response(report.read_bytes(), media_type="text/html", headers={"Cache-Control": "no-store"})
            if result.get("kind") == "outcome_misclassification_qba":
                if is_running or result["state"] in ("failed", "interrupted"):
                    return page(handback_banner + result_view(result, run_parent), refresh=is_running)
                root = runner._path(run_id, user_namespace=ns)
                report = runner._assert_run_artifact_contained(root, root / "clinician_executive_dossier.html")
                return Response(report.read_bytes(), media_type="text/html", headers={"Cache-Control": "no-store"})
            if result.get("kind") == "exposure_misclassification_qba":
                root = runner._path(run_id, user_namespace=ns)
                report = runner._assert_run_artifact_contained(root, root / "clinician_executive_dossier.html")
                return Response(report.read_bytes(), media_type="text/html", headers={"Cache-Control": "no-store"})
            if result.get("kind") == "transportability_iosw":
                root = runner._path(run_id, user_namespace=ns)
                report = runner._assert_run_artifact_contained(root, root / "transportability_report.html")
                return Response(report.read_bytes(), media_type="text/html", headers={"Cache-Control": "no-store"})
            if result.get("kind", "synthetic_tte") != "synthetic_tte":
                rendered_body = handback_banner + _render_dualmode_or_ccw(result)
            else:
                rendered_body = handback_banner + result_view(result, run_parent)
    except ContractError as exc:
        if exc.code in ("SYNTHETIC_INSTANCE_ONLY", "PATH_TRAVERSAL_BLOCKED", "SEQUENTIAL_TRIALS_DISABLED", "GFORMULA_DISABLED", "LTMLE_DISABLED", "OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", "TRANSPORTABILITY_DISABLED"):
            return _contract_error_json(exc)
        return page("运行不存在或已过期。", status=404)
    except (OSError, ValueError, KeyError):
        return page("运行不存在或已过期。", status=404)
    return page(rendered_body, refresh=is_running)


async def show_cohort(request):
    try:
        run_id = request.path_params["run_id"]
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            result = runner.get(run_id)
            if result["state"] not in ("completed", "blocked"):
                return page("队列尚未生成。", status=409)
            runner.artifact_path(run_id, "cohort/cohort.csv")
            run_parent = runner._path(run_id, user_namespace=ns).parent
            raw_page = request.query_params.get("page", "1")
            if not raw_page.isascii() or not raw_page.isdecimal():
                raise ValueError("invalid page")
            page_number = int(raw_page)
            return page(cohort_view(result, run_parent, page_number))
    except ContractError as exc:
        if exc.code in ("SYNTHETIC_INSTANCE_ONLY", "PATH_TRAVERSAL_BLOCKED"):
            return _contract_error_json(exc)
        return page("队列页不存在。", status=404)
    except (OSError, ValueError, KeyError):
        return page("队列页不存在。", status=404)


async def show_report(request):
    run_id = request.path_params["run_id"]
    try:
        ns = runner._namespace()
        with runner._tenant_lock(ns, shared=True):
            result = runner.get(run_id)
            if result["state"] not in ("completed", "blocked"):
                return page("报告尚未生成。", status=409)
            if result.get("kind") == "ltmle":
                from emulatrx_tte._common import is_ltmle_enabled
                if not is_ltmle_enabled():return _contract_error_json(ContractError("LTMLE_DISABLED","LTMLE_DISABLED: module disabled"))
                root=runner._path(run_id,user_namespace=ns)
                report=runner._assert_run_artifact_contained(root,root/'ltmle_report.html')
                if not report.is_file():return page("报告不存在或已过期。",status=404)
                response=Response(report.read_bytes(),media_type='text/html',headers={'Cache-Control':'no-store'})
                if request.query_params.get('download')=='1':response.headers['Content-Disposition']=f'attachment; filename="emulatrx-ltmle-report-{run_id}.html"'
                return response
            if result.get("kind") == "gformula":
                from emulatrx_tte._common import is_gformula_enabled
                if not is_gformula_enabled():return _contract_error_json(ContractError("GFORMULA_DISABLED","GFORMULA_DISABLED: module disabled"))
                root=runner._path(run_id,user_namespace=ns)
                report=runner._assert_run_artifact_contained(root,root/'gformula_report.html')
                if not report.is_file():return page("报告不存在或已过期。",status=404)
                response=Response(report.read_bytes(),media_type='text/html',headers={'Cache-Control':'no-store'})
                if request.query_params.get('download')=='1':response.headers['Content-Disposition']=f'attachment; filename="emulatrx-gformula-report-{run_id}.html"'
                return response
            if result.get("kind") == "sequential_trials":
                from emulatrx_tte._common import is_sequential_trials_enabled
                if not is_sequential_trials_enabled():
                    return _contract_error_json(ContractError("SEQUENTIAL_TRIALS_DISABLED", "SEQUENTIAL_TRIALS_DISABLED: Sequential trials are disabled"))
                root = runner._path(run_id, user_namespace=ns)
                report = runner._assert_run_artifact_contained(root, root / "sequential_report.html")
                if not report.is_file(): return page("报告不存在或已过期。", status=404)
                response = Response(report.read_bytes(), media_type="text/html", headers={"Cache-Control": "no-store"})
                if request.query_params.get("download") == "1":
                    response.headers["Content-Disposition"] = f'attachment; filename="emulatrx-sequential-report-{run_id}.html"'
                return response
            if result.get("kind") == "outcome_misclassification_qba":
                root = runner._path(run_id, user_namespace=ns)
                report = runner._assert_run_artifact_contained(root, root / "clinician_executive_dossier.html")
                response = Response(report.read_bytes(), media_type="text/html", headers={"Cache-Control": "no-store"})
                if request.query_params.get("download") == "1":
                    response.headers["Content-Disposition"] = f'attachment; filename="emulatrx-misclassification-qba-{run_id}.html"'
                return response
            if result.get("kind") == "exposure_misclassification_qba":
                root = runner._path(run_id, user_namespace=ns)
                report = runner._assert_run_artifact_contained(root, root / "clinician_executive_dossier.html")
                response = Response(report.read_bytes(), media_type="text/html", headers={"Cache-Control": "no-store"})
                if request.query_params.get("download") == "1":
                    response.headers["Content-Disposition"] = f'attachment; filename="emulatrx-exposure-misclassification-qba-{run_id}.html"'
                return response
            if result.get("kind") == "transportability_iosw":
                root = runner._path(run_id, user_namespace=ns)
                report = runner._assert_run_artifact_contained(root, root / "transportability_report.html")
                response = Response(report.read_bytes(), media_type="text/html", headers={"Cache-Control": "no-store"})
                if request.query_params.get("download") == "1":
                    response.headers["Content-Disposition"] = f'attachment; filename="emulatrx-transportability-iosw-{run_id}.html"'
                return response
            run_parent = runner._path(run_id, user_namespace=ns).parent
            if result.get("kind", "synthetic_tte") != "synthetic_tte":
                pmode = result.get("project_mode", "dual")
                title_prefix = (
                    "真实队列目标试验模拟（真项目）分析报告"
                    if pmode == SOURCE_MODE_USER_COHORT
                    else "目标试验模拟（无数据模拟预演项目）可行性报告"
                )
                rendered_html = _render_dualmode_or_ccw(result, standalone_report=True)
                response = page(
                    rendered_html,
                    title=f"EmulatRx · {title_prefix}",
                )
                if request.query_params.get("download") == "1":
                    slug = "user-cohort-report" if pmode == SOURCE_MODE_USER_COHORT else "simulated-rehearsal-report"
                    response.headers["Content-Disposition"] = f'attachment; filename="emulatrx-{slug}-{result["run_id"]}.html"'
                return response

            rendered_html = report_view(result, run_parent)
            response = page(rendered_html)
            if request.query_params.get("download") == "1":
                response.headers["Content-Disposition"] = f'attachment; filename="emulatrx-synthetic-report-{result["run_id"]}.html"'
            return response
    except ContractError as exc:
        if exc.code in ("SYNTHETIC_INSTANCE_ONLY", "PATH_TRAVERSAL_BLOCKED", "SEQUENTIAL_TRIALS_DISABLED", "GFORMULA_DISABLED", "LTMLE_DISABLED", "OUTCOME_MISCLASSIFICATION_QBA_DISABLED", "EXPOSURE_MISCLASSIFICATION_QBA_DISABLED", "TRANSPORTABILITY_DISABLED"):
            return _contract_error_json(exc)
        return page("报告不存在或已过期。", status=404)
    except (OSError, ValueError, KeyError):
        return page("报告不存在或已过期。", status=404)


async def download_artifact(request):
    try:
        from emulatrx_tte.transportability import assert_transportability_enabled, is_transportability_artifact_name
        if is_transportability_artifact_name(request.path_params.get("name")):
            assert_transportability_enabled()
        raw_bytes, filename, media_type = runner.read_artifact_bytes(
            request.path_params["run_id"],
            request.path_params["name"],
        )
    except ContractError as exc:
        if exc.code in (
            "SYNTHETIC_INSTANCE_ONLY",
            "PATH_TRAVERSAL_BLOCKED",
            "EXECUTIVE_DOSSIER_FEATURE_DISABLED",
            "TIPPING_CONTOUR_FEATURE_DISABLED",
            "SEQUENTIAL_TRIALS_DISABLED",
            "GFORMULA_DISABLED", "LTMLE_DISABLED",
            "OUTCOME_MISCLASSIFICATION_QBA_DISABLED",
            "EXPOSURE_MISCLASSIFICATION_QBA_DISABLED",
            "TRANSPORTABILITY_DISABLED",
            "SUBGROUP_HTE_DISABLED",
        ):
            return _contract_error_json(exc)
        return page("产物不存在或不可访问。", status=404)
    except (OSError, ValueError, KeyError):
        return page("产物不存在或不可访问。", status=404)
    return Response(
        raw_bytes,
        media_type=media_type,
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


async def show_executive_dossier(request):
    try:
        run_id=request.path_params['run_id'];ns=runner._namespace()
        with runner._tenant_lock(ns,shared=True):
            status=runner.get(run_id)
            if status.get('kind')=='ltmle':
                from emulatrx_tte._common import is_ltmle_enabled
                if not is_ltmle_enabled():return _contract_error_json(ContractError('LTMLE_DISABLED','LTMLE_DISABLED: module disabled'))
                root=runner._path(run_id,user_namespace=ns);report=runner._assert_run_artifact_contained(root,root/'ltmle_report.html')
                if not report.is_file():return page('报告不存在。',status=404)
                response=Response(report.read_bytes(),media_type='text/html',headers={'Cache-Control':'no-store'})
                if request.query_params.get('download')=='1':response.headers['Content-Disposition']='attachment; filename="clinician_executive_dossier.html"'
                return response
            if status.get('kind')=='gformula':
                from emulatrx_tte._common import is_gformula_enabled
                if not is_gformula_enabled():return _contract_error_json(ContractError('GFORMULA_DISABLED','GFORMULA_DISABLED: module disabled'))
                root=runner._path(run_id,user_namespace=ns);report=runner._assert_run_artifact_contained(root,root/'gformula_report.html')
                if not report.is_file():return page('报告不存在。',status=404)
                response=Response(report.read_bytes(),media_type='text/html',headers={'Cache-Control':'no-store'})
                if request.query_params.get('download')=='1':response.headers['Content-Disposition']='attachment; filename="clinician_executive_dossier.html"'
                return response
        run_id = request.path_params["run_id"]
        html_text = runner.read_executive_dossier_html(run_id)
        headers = {"Cache-Control": "no-store"}
        if request.query_params.get("download") == "1":
            headers["Content-Disposition"] = f'attachment; filename="clinician_executive_dossier-{run_id[:8]}.html"'
        return HTMLResponse(html_text, headers=headers)
    except ContractError as exc:
        return _contract_error_json(exc)
    except (OSError, ValueError, KeyError):
        return JSONResponse({"error": "运行不存在或已清除。", "code": "RUN_NOT_FOUND", "error_code": "RUN_NOT_FOUND"}, status_code=404)


async def health(request):
    return JSONResponse(
        {
            "status": "ok",
            "service": "emulatrx-dualmode-tte-workbench",
            "synthetic_instance_only": is_synthetic_instance_only(),
            "startup_purge_disabled": is_startup_purge_disabled(),
        }
    )


mcp_app = mcp.streamable_http_app()


def resolve_retention_sweep_interval_seconds(env: dict[str, str] | None = None) -> float:
    """Resolve periodic background retention sweep interval (default 3600s = 1h; <=0 disables loop)."""
    src = env if env is not None else os.environ
    raw = src.get("EMULATRX_RETENTION_SWEEP_INTERVAL_SECONDS")
    if raw is None or str(raw).strip() == "":
        return 3600.0
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return 3600.0
    if val <= 0.0 or not math.isfinite(val):
        return 0.0
    return max(0.05, min(86400.0, val))


async def _periodic_retention_sweep_loop(interval_seconds: float, stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            break
        except asyncio.TimeoutError:
            pass
        if stop_event.is_set():
            break
        try:
            await asyncio.to_thread(runner.cleanup)
        except Exception:
            # Fail closed on audit/lock errors (0 deletions performed); keep service & next hourly sweep alive.
            pass


@asynccontextmanager
async def lifespan(app):
    interval = resolve_retention_sweep_interval_seconds()
    stop_event = asyncio.Event()
    sweep_task: asyncio.Task | None = None
    async with mcp.session_manager.run():
        if interval > 0.0:
            sweep_task = asyncio.create_task(
                _periodic_retention_sweep_loop(interval, stop_event),
                name="emulatrx-retention-hourly-sweep",
            )
        try:
            yield
        finally:
            stop_event.set()
            if sweep_task is not None:
                sweep_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await sweep_task


inner = Starlette(
    routes=[
        Route("/healthz", health),
        Route("/", home),
        Route("/dual", home),
        Route("/api/version", api_version),
        Route("/api/workbench/bootstrap", api_workbench_bootstrap),
        Route("/api/samples/{sample_id}/download", api_download_sample),
        Route("/api/sessions/upload", api_upload_or_load_session, methods=["POST"]),
        Route("/api/sessions/upload-ticket/{ticket_id}", api_upload_with_ticket, methods=["POST"]),
        Route("/api/sessions/{session_id}/note", api_update_session_note, methods=["POST"]),
        Route("/api/sessions/{session_id}", api_get_session, methods=["GET"]),
        Route("/api/sessions/{session_id}", api_delete_session, methods=["DELETE"]),
        Route("/api/cohorts/{session_id}", api_get_session, methods=["GET"]),
        Route("/api/cohorts/{session_id}", api_delete_session, methods=["DELETE"]),
        Route("/api/idea/parse", api_parse_idea, methods=["POST"]),
        Route("/api/rcts/search", api_search_rcts, methods=["POST"]),
        Route("/api/rcts/draft", api_draft_mapping_or_protocol, methods=["POST"]),
        Route("/api/v1/tte/diagnose-preflight", api_diagnose_preflight, methods=["POST"]),
        Route("/api/v1/tte/designs/preflight", api_design_preflight, methods=["POST"]),
        Route("/api/v1/tte/designs/freeze", api_design_freeze, methods=["POST"]),
        Route("/api/v1/tte/designs/run", api_design_run, methods=["POST"]),
        Route("/api/v1/tte/run", api_start_dual_run, methods=["POST"]),
        Route("/api/dual-runs", api_start_dual_run, methods=["POST"]),
        Route("/api/dual-runs/{run_id}", api_get_dual_run),
        Route("/api/dual-runs/{run_id}/cancel", api_cancel_synthetic_run, methods=["POST"]),
        Route("/api/v1/tte/runs/{run_id}/cancel", api_cancel_synthetic_run, methods=["POST"]),
        Route("/api/runs/{run_id}/manifest", api_get_artifact_manifest, methods=["GET"]),
        Route("/api/runs/{run_id}/handback-ack", api_acknowledge_handback, methods=["POST"]),
        Route("/api/v1/projects/user-cohort/runs", api_start_v1_user_cohort_run, methods=["POST"]),
        Route("/api/v1/projects/simulated/runs", api_start_v1_simulated_run, methods=["POST"]),
        Route("/api/v1/tte/benchmark", api_v1_tte_benchmark, methods=["POST"]),
        Route("/api/v1/tte/runs/{run_id}/executive-dossier", show_executive_dossier, methods=["GET"]),
        Route("/api/v1/tte/ccw/run-synthetic", api_v1_tte_ccw_run_synthetic, methods=["POST"]),
        Route("/api/v1/tte/gformula/run-synthetic", api_v1_tte_gformula_run_synthetic, methods=["POST"]),
        Route("/api/v1/tte/ltmle/run-synthetic", api_v1_tte_ltmle_run_synthetic, methods=["POST"]),
        Route("/api/v1/tte/misclassification-qba", api_v1_tte_misclassification_qba, methods=["POST"]),
        Route("/api/v1/tte/exposure-misclassification-qba", api_v1_tte_exposure_misclassification_qba, methods=["POST"]),
        Route("/api/v1/tte/transportability/run-synthetic", api_v1_tte_transportability_run_synthetic, methods=["POST"]),
        Route("/api/v1/tte/transportability/runs/{run_id}", api_v1_tte_transportability_get_run, methods=["GET"]),
        Route("/api/v1/tte/transportability/runs/{run_id}/report", api_v1_tte_transportability_get_report, methods=["GET"]),
        Route("/api/v1/tte/transportability/runs/{run_id}/manifest", api_v1_tte_transportability_get_manifest, methods=["GET"]),
        Route("/api/v1/tte/transportability/runs/{run_id}/artifacts/{name:path}", api_v1_tte_transportability_get_artifact, methods=["GET"]),
        Route("/api/v1/tte/sequential/run-synthetic", api_v1_tte_sequential_run_synthetic, methods=["POST"]),
        Route("/api/v1/tte/wizard-longitudinal/{method}/run-synthetic", api_v1_tte_wizard_longitudinal, methods=["POST"]),
        Route("/api/v1/tte/wizard-longitudinal/{method}/runs/{run_id}", api_v1_tte_wizard_longitudinal_status, methods=["GET"]),
        Route("/api/v1/tte/wizard-misclassification/run-synthetic", api_v1_tte_wizard_misclassification, methods=["POST"]),
        Route("/api/v1/tte/wizard-misclassification/runs/{run_id}", api_v1_tte_wizard_misclassification_status, methods=["GET"]),
        Route("/api/v1/tte/ccw/runs/{run_id}/subject-trajectories", api_v1_tte_ccw_subject_trajectories, methods=["GET"]),
        Route("/api/v1/tte/ccw/{run_id}/subjects/{subject_id}", api_v1_tte_ccw_subject_detail, methods=["GET"]),
        Route("/api/v1/tte/ccw/{run_id}/subjects", api_v1_tte_ccw_subjects, methods=["GET"]),
        Route("/protocol/new", new_protocol),
        Route("/protocol/edit", edit_protocol, methods=["POST"]),
        Route("/validate", validate_form, methods=["POST"]),
        Route("/runs", create_run, methods=["POST"]),
        Route("/runs/{run_id}/cohort", show_cohort),
        Route("/runs/{run_id}/report", show_report),
        Route("/runs/{run_id}/executive-dossier", show_executive_dossier),
        Route("/runs/{run_id}", show_run),
        Route("/runs/{run_id}/artifacts/{name:path}", download_artifact),
        Mount("/", app=mcp_app),
    ],
    lifespan=lifespan,
)


class _UserNamespaceMismatch(Exception):
    """Credential and ``X-EmulatRx-User`` name different namespaces."""


def _fixed_digest_equal(presented: bytes, expected: str) -> bool:
    """Compare a presented bearer secret to one stored token without returning early on length."""
    expected_b = expected.encode("ascii")
    same_length = len(presented) == len(expected_b)
    left = presented[:256].ljust(256, b"\x00")
    right = expected_b[:256].ljust(256, b"\x00")
    return bool(secrets.compare_digest(left, right) and same_length)


def _match_bearer(authorization: bytes) -> tuple[str, str] | None:
    """Return ``(kind, bound_namespace)`` after comparing every configured bearer token.

    The scan does not stop at the first hit, so a match against an earlier
    colleague does not shorten the comparison work. ``kind`` is ``user`` for
    ``EMULATRX_MCP_USER_TOKENS_FILE`` and ``shared`` for ``EMULATRX_MCP_TOKEN_FILE``.
    """
    prefix = b"Bearer "
    prefix_ok = len(authorization) >= len(prefix) and secrets.compare_digest(authorization[: len(prefix)], prefix)
    presented = authorization[len(prefix) :] if prefix_ok else b""
    found: tuple[str, str] | None = None
    for namespace, token, kind in _BEARER_ROWS:
        matched = _fixed_digest_equal(presented, token)
        if prefix_ok and matched and found is None:
            found = (kind, namespace)
    return found


def _basic_password_ok(authorization: bytes) -> bool:
    scheme = b""
    user = ""
    password = ""
    try:
        scheme, encoded = authorization.split(b" ", 1)
        decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
        user, password = decoded.split(":", 1)
    except (ValueError, UnicodeError):
        pass
    password_ok = secrets.compare_digest(password, WEB_PASSWORD)
    return bool(password_ok and scheme.lower() == b"basic" and user == "preview")


def _accepts_user_bearer(path: str) -> bool:
    return path.startswith("/api/") or path == "/runs" or path.startswith("/runs/")


def _trust_unbound_user_header() -> bool:
    # Default off. Production and the preview container must not set this:
    # it lets the shared MCP token select a namespace it is not bound to.
    return os.environ.get("EMULATRX_DEV_TRUST_UNBOUND_USER_HEADER") == "1"


def _namespace_for_credential(raw_headers, bound_ns: str, *, allow_unbound_header: bool) -> str:
    presented = presented_user_namespace(raw_headers)
    if presented is None:
        return bound_ns
    if presented == bound_ns or allow_unbound_header:
        return presented
    raise _UserNamespaceMismatch


def _invalid_namespace_response(exc: InvalidUserNamespace) -> JSONResponse:
    return JSONResponse(
        {
            "error": str(exc),
            "code": "INVALID_USER_NAMESPACE",
            "error_code": "INVALID_USER_NAMESPACE",
        },
        status_code=400,
        headers={"Cache-Control": "no-store"},
    )


def _namespace_mismatch_response() -> JSONResponse:
    return JSONResponse(
        {
            "error": "USER_NAMESPACE_MISMATCH: token is bound to a different user namespace",
            "code": "USER_NAMESPACE_MISMATCH",
            "error_code": "USER_NAMESPACE_MISMATCH",
        },
        status_code=403,
        headers={"Cache-Control": "no-store"},
    )


def _unauthorized(challenge: bytes) -> JSONResponse:
    return JSONResponse(
        {"error": "authentication required"},
        status_code=401,
        headers={"WWW-Authenticate": challenge.decode("ascii"), "Cache-Control": "no-store"},
    )


def _invalid_host_response(detail: str, *, status_code: int = 403) -> JSONResponse:
    return JSONResponse(
        {
            "error": f"INVALID_HOST_HEADER: {detail}",
            "code": "INVALID_HOST_HEADER",
            "error_code": "INVALID_HOST_HEADER",
        },
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )


class AuthenticationGate:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path") or ""
        if scope["type"] != "http" or path == "/healthz":
            return await self.app(scope, receive, send)
        synth_only = is_synthetic_instance_only()
        if not synth_only and _UPLOAD_TICKET_PATH.fullmatch(path):
            return await self.app(scope, receive, send)
        raw_headers = list(scope.get("headers") or [])
        if synth_only:
            host_values = [value for key, value in raw_headers if key.lower() == b"host"]
            if len(host_values) != 1:
                return await _invalid_host_response("missing or duplicate Host header", status_code=400)(
                    scope, receive, send
                )
            try:
                host_str = host_values[0].decode("latin-1").strip().lower()
            except UnicodeError:
                return await _invalid_host_response("malformed Host header", status_code=400)(
                    scope, receive, send
                )
            env_allowed = {
                item.strip().lower()
                for item in os.environ.get("EMULATRX_ALLOWED_HOSTS", "").split(",")
                if item.strip()
            } or _ALLOWED_HOSTS_LOWER
            if (
                not host_str
                or "tte.medinc.cn" in host_str
                or host_str.endswith((":8600", ":8602"))
                or host_str not in env_allowed
            ):
                return await _invalid_host_response(
                    f"host {host_str!r} is not permitted on this synthetic-only instance",
                    status_code=403,
                )(scope, receive, send)
        authorization = b""
        for key, value in raw_headers:
            if key.lower() == b"authorization":
                authorization = value
                break
        bearer = _match_bearer(authorization)
        is_mcp = path.startswith("/mcp")
        if is_mcp:
            if bearer is None:
                return await _unauthorized(b"Bearer")(scope, receive, send)
            kind, bound_ns = bearer
            allow_unbound = kind == "shared" and _trust_unbound_user_header()
        else:
            basic_ok = _basic_password_ok(authorization)
            if bearer is not None and _accepts_user_bearer(path):
                kind, bound_ns = bearer
                allow_unbound = kind == "shared" and _trust_unbound_user_header()
            elif basic_ok:
                kind, bound_ns = "basic", "default"
                allow_unbound = False
            else:
                return await _unauthorized(b'Basic realm="EmulatRx synthetic TTE preview"')(scope, receive, send)
        try:
            namespace = _namespace_for_credential(raw_headers, bound_ns, allow_unbound_header=allow_unbound)
        except InvalidUserNamespace as exc:
            return await _invalid_namespace_response(exc)(scope, receive, send)
        except _UserNamespaceMismatch:
            return await _namespace_mismatch_response()(scope, receive, send)
        token = CURRENT_USER_NAMESPACE.set(namespace)
        try:
            return await self.app(scope, receive, send)
        finally:
            CURRENT_USER_NAMESPACE.reset(token)


app = AuthenticationGate(inner)
