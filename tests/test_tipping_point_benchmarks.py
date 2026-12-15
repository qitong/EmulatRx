"""Dedicated test runner module for EmulatRx-S1 Slice 2 measured-covariate conditional partial-association benchmarks."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_tipping_point_contour import TippingPointCovariateBenchmarksSlice2Tests  # noqa: E402

__all__ = ["TippingPointCovariateBenchmarksSlice2Tests"]

if __name__ == "__main__":
    unittest.main()
