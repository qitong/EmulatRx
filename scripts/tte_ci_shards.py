"""Inventory, execute and reconcile the complete synthetic tte-foundation suite.

The inventory artifact is the serial test-ID snapshot. Every shard repeats
discovery at its checked-out HEAD before running a deterministic partition.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PATTERNS = (
    "test_tte_*.py",
    "test_subgroup_hte.py",
    "test_outcome_misclassification_qba.py",
    "test_exposure_misclassification_qba.py",
    "test_contract_alignment_1221.py",
    "test_wizard_w4.py",
    "test_nco_time_windows.py",
)
SHARD_COUNT = 4


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def discover_ids():
    loader = unittest.TestLoader()
    ids = []
    for pattern in PATTERNS:
        selected = [test.id() for test in _flatten(loader.discover("tests", pattern=pattern))]
        if not selected:
            raise ValueError(f"no tests discovered for {pattern}")
        ids.extend(selected)
    if not ids or len(ids) != len(set(ids)) or any("_FailedTest" in item for item in ids):
        raise ValueError("test inventory is empty, duplicated or failed discovery")
    if not any(item.endswith(".test_syn_l4_01_eic_coverage_r200") for item in ids):
        raise ValueError("L4 R=200 coverage calibration is missing")
    return sorted(ids)


def head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def assigned(ids, shard):
    """Spread sorted test IDs evenly across all runners."""
    return ids[shard::SHARD_COUNT]


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def inventory(path):
    ids = discover_ids()
    result = {"head": head(), "patterns": PATTERNS, "shard_count": SHARD_COUNT, "test_ids": ids}
    write_json(path, result)
    print(f"Serial inventory: {len(ids)} unique tests at {result['head']}")


class RecordingResult(unittest.TextTestResult):
    def startTest(self, test):
        self.executed.append(test.id())
        super().startTest(test)


def run(inventory_path, result_path, shard):
    baseline = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    current = discover_ids()
    if baseline["head"] != head() or baseline["test_ids"] != current or baseline["shard_count"] != SHARD_COUNT:
        raise ValueError("shard discovery or HEAD differs from serial inventory")
    ids = current if shard is None else assigned(current, shard)
    if not ids:
        raise ValueError("empty test shard")

    class Factory(RecordingResult):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.executed = []

    suite = unittest.TestLoader().loadTestsFromNames(ids)
    started_epoch = time.time()
    start = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2, resultclass=Factory).run(suite)
    seconds = time.monotonic() - start
    finished_epoch = time.time()
    payload = {"head": head(), "shard": shard, "expected_ids": ids,
               "executed_ids": result.executed, "tests_run": result.testsRun,
               "failures": len(result.failures), "errors": len(result.errors),
               "seconds": round(seconds, 3), "started_epoch": started_epoch,
               "finished_epoch": finished_epoch, "passed": result.wasSuccessful()}
    write_json(result_path, payload)
    print(f"Test run: {len(result.executed)} IDs, {seconds:.3f}s, passed={result.wasSuccessful()}")
    if not result.wasSuccessful() or Counter(result.executed) != Counter(ids):
        raise SystemExit(1)


def verify(inventory_path, results_dir, report_path):
    baseline = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    expected = baseline["test_ids"]
    if not expected or len(expected) != len(set(expected)) or baseline["shard_count"] != SHARD_COUNT:
        raise ValueError("serial inventory is empty, duplicated or has the wrong shard count")
    rows = []
    for shard in range(SHARD_COUNT):
        files = list(Path(results_dir).rglob(f"shard-{shard}.json"))
        if len(files) != 1:
            raise ValueError(f"shard {shard}: expected exactly one receipt, got {len(files)}")
        row = json.loads(files[0].read_text(encoding="utf-8"))
        if row["head"] != baseline["head"] or row["shard"] != shard or not row["passed"]:
            raise ValueError(f"shard {shard}: HEAD, index or pass status invalid")
        shard_ids = assigned(expected, shard)
        if Counter(row["expected_ids"]) != Counter(shard_ids) or Counter(row["executed_ids"]) != Counter(shard_ids):
            raise ValueError(f"shard {shard}: missing or duplicate test ID")
        if row["tests_run"] != len(shard_ids) or row["failures"] or row["errors"]:
            raise ValueError(f"shard {shard}: test count or result invalid")
        rows.append(row)
    observed = [item for row in rows for item in row["executed_ids"]]
    if Counter(observed) != Counter(expected):
        raise ValueError("shard union differs from serial inventory")
    report = {"head": baseline["head"], "test_count": len(expected),
              "shard_test_counts": [row["tests_run"] for row in rows],
              "shard_seconds": [row["seconds"] for row in rows],
              "slowest_shard_seconds": max(row["seconds"] for row in rows),
              "complete_exactly_once": True}
    if all("started_epoch" in row and "finished_epoch" in row for row in rows):
        report["aggregate_wall_seconds"] = round(
            max(row["finished_epoch"] for row in rows) - min(row["started_epoch"] for row in rows), 3)
    write_json(report_path, report)
    print(json.dumps(report, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory").add_argument("path")
    runner = sub.add_parser("run")
    runner.add_argument("inventory")
    runner.add_argument("result")
    runner.add_argument("--shard", type=int, choices=range(SHARD_COUNT))
    verifier = sub.add_parser("verify")
    verifier.add_argument("inventory")
    verifier.add_argument("results_dir")
    verifier.add_argument("report")
    args = parser.parse_args()
    if args.command == "inventory":
        inventory(args.path)
    elif args.command == "run":
        run(args.inventory, args.result, args.shard)
    else:
        verify(args.inventory, args.results_dir, args.report)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        print(f"TTE_SHARD_INTEGRITY_FAILURE: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
