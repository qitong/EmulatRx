"""Importable CLI alias, including the read-only compare-frozen-designs command."""

from __future__ import annotations

import sys

from .__main__ import main
from .scenario_compare import compare_frozen_run_dirs
from .tipping_point import tipping_contour_command

__all__ = [
    "main",
    "compare_frozen_run_dirs",
    "tipping_contour_command",
]

if __name__ == "__main__":
    sys.exit(main())
