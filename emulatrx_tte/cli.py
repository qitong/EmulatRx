"""Importable CLI module alias for ``emulatrx_tte`` (``python -m emulatrx_tte.cli`` / ``emulatrx_tte.cli.main``)."""

from __future__ import annotations

import sys

from .__main__ import main
from .tipping_point import tipping_contour_command
from .transportability import transportability_command

__all__ = [
    "main",
    "tipping_contour_command",
    "transportability_command",
]

if __name__ == "__main__":
    sys.exit(main())
