#!/usr/bin/env python3
"""Controlled local maintenance CLI wrapper for zero-write 4-hour retention dry-run (EmulatRx-M1b Slice 1).

Paired with ``scripts/preflight_synthetic_isolated_preview.py``: exposes zero HTTP routes and zero MCP tools,
executes zero physical deletions (``--apply`` is rejected with exit code ``2``), and performs strictly read-only
``os.lstat`` / ``os.scandir`` inspection on ``--runs-dir``.
"""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from emulatrx_preview.retention_dryrun import main


if __name__ == "__main__":
    sys.exit(main())
