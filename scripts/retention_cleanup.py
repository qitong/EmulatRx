#!/usr/bin/env python3
"""Controlled local retention maintenance CLI wrapper (EmulatRx-M1b Slice 2, Refs #31).

Defaults to zero-write ``--dry-run`` on CLI unless ``--apply`` is explicitly supplied; honors
``EMULATRX_RETENTION_DRY_RUN``, ``EMULATRX_RETENTION_PAUSED``, ``EMULATRX_RETENTION_SECONDS``
(runtime default ``604800`` = 168h / 7 days), and ``--purge-legacy-missing-timestamps``.
Never exposed over public HTTP or MCP routes.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _emit_static_import_error() -> int:
    payload = {
        "status": "blocked",
        "error_code": "INTERNAL_CLEANUP_ERROR",
        "detail": "INTERNAL_CLEANUP_ERROR: unexpected failure during controlled local retention maintenance.",
    }
    sys.stderr.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stderr.flush()
    return 2


def main(argv: list[str] | None = None, *, env: dict[str, str] | None = None) -> int:
    try:
        from emulatrx_preview.tte_runner import retention_cleanup_cli_main
    except Exception:
        return _emit_static_import_error()
    return retention_cleanup_cli_main(argv=argv, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
