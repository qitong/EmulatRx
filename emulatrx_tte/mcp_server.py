"""Synthetic sequential trial MCP registration shared by stdio and HTTP entry points."""
from __future__ import annotations

from pathlib import Path
from mcp.server.fastmcp import FastMCP

from emulatrx_preview.mcp_tools import register_tools
from emulatrx_preview.tte_runner import TTERunner


def make_stdio_server(runs_dir: Path, *, allow_ingest_dirs: list[Path] | None = None) -> FastMCP:
    server = FastMCP("EmulatRx TTE", stateless_http=True, json_response=True)
    register_tools(server, TTERunner(runs_dir), transport="stdio", allow_ingest_dirs=allow_ingest_dirs)
    return server
