"""Inventory, execute and reconcile the complete synthetic tte-foundation suite.

The inventory artifact is the serial test-ID snapshot. Every shard repeats
discovery at its checked-out HEAD before running a deterministic partition.
"""

from __future__ import annotations

import argparse
from collections import Counter
import fnmatch
import json
import os
from pathlib import Path
import re
import shlex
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
    "test_contract_alignment_1221.py",
    "test_wizard_w4.py",
    "test_nco_time_windows.py",
    "test_tipping_point_benchmarks.py",
)
SHARD_COUNT = 4
_IGNORED_TEST_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache"})
_BLOCK_SCALAR_HEADER_RE = re.compile(r"^[|>][+-]?\d*(?:\s+#.*)?$")
_YAML_KEY_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:(.*)$")
_DISABLED_IF_RE = re.compile(r"^(?:\$\{\{\s*)?false(?:\s*\}\})?$", re.IGNORECASE)


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def _unquote_yaml_scalar(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    return text


def _extract_workflow_run_scripts(yaml_text: str) -> list[str]:
    """Extract ONLY executable `jobs.<job>.steps[*].run` shell scripts from a GitHub Actions workflow YAML.

    Ignores `name:`, `with:`, `env:`, non-`run` block scalars, YAML comments, and `if: false` jobs/steps.
    """
    lines = yaml_text.splitlines()
    n = len(lines)
    idx = 0
    in_jobs = False
    jobs_indent = -1
    current_job_indent = -1
    current_job_disabled = False
    in_steps = False
    steps_indent = -1
    step_item_indent = -1
    step_disabled = False
    step_runs: list[str] = []
    collected: list[str] = []

    def _flush_step() -> None:
        nonlocal step_runs, step_disabled
        if not current_job_disabled and not step_disabled:
            collected.extend(step_runs)
        step_runs = []
        step_disabled = False

    def _consume_block_scalar(start_idx: int, parent_indent: int) -> tuple[str, int]:
        block_lines: list[str] = []
        cursor = start_idx
        while cursor < n:
            raw_line = lines[cursor]
            if not raw_line.strip():
                block_lines.append("")
                cursor += 1
                continue
            cur_indent = len(raw_line) - len(raw_line.lstrip(" "))
            if cur_indent <= parent_indent:
                break
            block_lines.append(raw_line)
            cursor += 1
        non_empty = [ln for ln in block_lines if ln.strip()]
        if not non_empty:
            return "", cursor
        min_ind = min(len(ln) - len(ln.lstrip(" ")) for ln in non_empty)
        stripped = [ln[min_ind:] if len(ln) >= min_ind else "" for ln in block_lines]
        return "\n".join(stripped), cursor

    while idx < n:
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))

        if not in_jobs:
            m_top = _YAML_KEY_RE.match(stripped)
            if indent == 0 and m_top and m_top.group(1) == "jobs":
                in_jobs = True
                jobs_indent = indent
            elif m_top and _BLOCK_SCALAR_HEADER_RE.match(m_top.group(2).strip()):
                _, idx = _consume_block_scalar(idx + 1, indent)
                continue
            idx += 1
            continue

        if indent <= jobs_indent:
            _flush_step()
            in_jobs = False
            in_steps = False
            current_job_indent = -1
            current_job_disabled = False
            continue

        if current_job_indent == -1 or indent <= current_job_indent:
            _flush_step()
            in_steps = False
            step_item_indent = -1
            m_job = _YAML_KEY_RE.match(stripped)
            if m_job:
                current_job_indent = indent
                current_job_disabled = False
            idx += 1
            continue

        if in_steps and indent <= steps_indent and not (indent == steps_indent and stripped.startswith("- ")):
            _flush_step()
            in_steps = False
            step_item_indent = -1

        if not in_steps:
            m_key = _YAML_KEY_RE.match(stripped)
            if m_key:
                key, rest = m_key.group(1), m_key.group(2).strip()
                if key == "steps":
                    in_steps = True
                    steps_indent = indent
                    step_item_indent = -1
                elif key == "if" and _DISABLED_IF_RE.match(_unquote_yaml_scalar(rest)):
                    current_job_disabled = True
                elif _BLOCK_SCALAR_HEADER_RE.match(rest):
                    _, idx = _consume_block_scalar(idx + 1, indent)
                    continue
            idx += 1
            continue

        # Inside a job's `steps:` list
        is_new_step = stripped.startswith("- ") or stripped == "-"
        if is_new_step and (step_item_indent == -1 or indent == step_item_indent):
            _flush_step()
            step_item_indent = indent
            after_dash = stripped[1:].lstrip(" ")
            key_indent = indent + (len(stripped) - len(after_dash)) if after_dash else indent + 2
            m_step_key = _YAML_KEY_RE.match(after_dash)
            if m_step_key:
                skey, srest = m_step_key.group(1), m_step_key.group(2).strip()
                if _BLOCK_SCALAR_HEADER_RE.match(srest):
                    block_text, idx = _consume_block_scalar(idx + 1, step_item_indent)
                    if skey == "run":
                        step_runs.append(block_text)
                    continue
                if skey == "run" and srest:
                    step_runs.append(_unquote_yaml_scalar(srest))
                elif skey == "if" and _DISABLED_IF_RE.match(_unquote_yaml_scalar(srest)):
                    step_disabled = True
            idx += 1
            continue

        if step_item_indent != -1 and indent > step_item_indent:
            # Only direct keys of the step mapping (not nested `with:` / `env:` keys)
            m_sub = _YAML_KEY_RE.match(stripped)
            if m_sub:
                skey, srest = m_sub.group(1), m_sub.group(2).strip()
                is_direct_step_key = indent <= step_item_indent + 4
                if _BLOCK_SCALAR_HEADER_RE.match(srest):
                    block_text, idx = _consume_block_scalar(idx + 1, indent)
                    if is_direct_step_key and skey == "run":
                        step_runs.append(block_text)
                    continue
                if is_direct_step_key and skey == "run" and srest:
                    step_runs.append(_unquote_yaml_scalar(srest))
                elif is_direct_step_key and skey == "if" and _DISABLED_IF_RE.match(_unquote_yaml_scalar(srest)):
                    step_disabled = True
                elif is_direct_step_key and skey in ("with", "env"):
                    # Consume nested mapping so nested keys named `run:` inside `with:`/`env:` are ignored
                    _, idx = _consume_block_scalar(idx + 1, indent)
                    continue
            idx += 1
            continue

        idx += 1

    _flush_step()
    return collected


def _parse_unittest_targets_from_script(script: str) -> list[tuple[str, str]]:
    """Extract executable unittest coverage specs ``(kind_or_start_dir, pattern_or_relpath)`` from a shell script."""
    targets: list[tuple[str, str]] = []
    # Join backslash-continued lines, then split on newlines and shell command separators (`&&`, `||`, `;`)
    joined = re.sub(r"\\\n", " ", script)
    for raw_line in joined.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        for segment in re.split(r"\s*(?:&&|\|\||;)\s*", line):
            seg = segment.strip()
            if not seg or seg.startswith("#") or "unittest" not in seg:
                continue
            try:
                tokens = shlex.split(seg, comments=True)
            except ValueError:
                continue
            try:
                u_idx = tokens.index("unittest")
            except ValueError:
                continue
            if u_idx == 0 or tokens[u_idx - 1] != "-m":
                continue
            rest = tokens[u_idx + 1 :]
            if not rest:
                continue
            if rest[0] == "discover":
                start_dir = "."
                pattern = "test*.py"
                i = 1
                while i < len(rest):
                    tok = rest[i]
                    if tok in ("-s", "--start-directory") and i + 1 < len(rest):
                        start_dir = rest[i + 1]
                        i += 2
                    elif tok.startswith("--start-directory="):
                        start_dir = tok.split("=", 1)[1]
                        i += 1
                    elif tok in ("-p", "--pattern") and i + 1 < len(rest):
                        pattern = rest[i + 1]
                        i += 2
                    elif tok.startswith("--pattern="):
                        pattern = tok.split("=", 1)[1]
                        i += 1
                    else:
                        i += 1
                norm_start = Path(start_dir).as_posix().rstrip("/")
                targets.append((norm_start, pattern))
            else:
                for tok in rest:
                    if tok.startswith("-"):
                        continue
                    if tok.startswith("tests/") and tok.endswith(".py"):
                        targets.append(("exact", tok[len("tests/") :]))
                    elif tok.startswith("tests."):
                        parts = tok.split(".")[1:]
                        # Strip class/method suffix if present (module segments are lowercase test_*)
                        mod_parts = []
                        for part in parts:
                            mod_parts.append(part)
                            if part.startswith("test_"):
                                break
                        if mod_parts and mod_parts[-1].startswith("test_"):
                            targets.append(("exact", "/".join(mod_parts) + ".py"))
    return targets


def workflow_test_targets(workflows_dir: Path | None = None) -> tuple[tuple[str, str], ...]:
    """Return executable unittest targets parsed strictly from `jobs.*.steps[*].run` across `.github/workflows/*.yml`."""
    wf_root = Path(workflows_dir) if workflows_dir is not None else ROOT / ".github" / "workflows"
    if not wf_root.is_dir():
        return ()
    found: list[tuple[str, str]] = []
    for path in sorted(wf_root.iterdir()):
        if path.suffix.lower() not in (".yml", ".yaml") or not path.is_file():
            continue
        for script in _extract_workflow_run_scripts(path.read_text(encoding="utf-8")):
            for target in _parse_unittest_targets_from_script(script):
                if target not in found:
                    found.append(target)
    return tuple(found)


def workflow_test_patterns(workflows_dir: Path | None = None) -> tuple[str, ...]:
    """Return executable unittest filename patterns from active GitHub Actions `steps[*].run` commands."""
    out: list[str] = []
    for _start, pat in workflow_test_targets(workflows_dir):
        if pat not in out:
            out.append(pat)
    return tuple(out)


def discover_all_test_files(tests_dir: Path | None = None) -> list[str]:
    """Recursively enumerate all `test_*.py` files under `tests/` as POSIX paths relative to `tests/`."""
    tdir = Path(tests_dir) if tests_dir is not None else ROOT / "tests"
    if not tdir.is_dir():
        return []
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(tdir, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _IGNORED_TEST_DIRS and not d.startswith(".")
        )
        cur = Path(dirpath)
        for fname in sorted(filenames):
            if fnmatch.fnmatch(fname, "test_*.py") and (cur / fname).is_file():
                found.append((cur / fname).relative_to(tdir).as_posix())
    return sorted(found)


def _discover_target_covers_file(tdir: Path, start_dir: str, pattern: str, rel_posix: str) -> bool:
    """Return True iff `unittest discover -s <start_dir> -p <pattern>` genuinely discovers `tdir / rel_posix`."""
    if start_dir == "exact":
        return rel_posix == pattern
    rel_path = Path(rel_posix)
    if start_dir in ("tests", "./tests"):
        sub_parts = rel_path.parts
        base_dir = tdir
    elif start_dir.startswith("tests/"):
        prefix = start_dir[len("tests/") :].strip("/")
        prefix_parts = Path(prefix).parts
        if rel_path.parts[: len(prefix_parts)] != prefix_parts:
            return False
        sub_parts = rel_path.parts[len(prefix_parts) :]
        base_dir = tdir / prefix
    else:
        return False
    if not sub_parts:
        return False
    fname = sub_parts[-1]
    if not fnmatch.fnmatch(fname, pattern):
        return False
    # Python unittest.discover ONLY descends into subdirectories containing __init__.py
    cursor = base_dir
    for dirname in sub_parts[:-1]:
        cursor = cursor / dirname
        if not (cursor / "__init__.py").is_file():
            return False
    return True


def assert_no_orphan_test_files(
    tests_dir: Path | None = None,
    workflows_dir: Path | None = None,
    patterns: tuple[str, ...] = PATTERNS,
) -> list[str]:
    """Fail closed if any recursive `tests/**/test_*.py` file is omitted from both CI shards and executable workflow `run:` steps."""
    tdir = Path(tests_dir) if tests_dir is not None else ROOT / "tests"
    all_test_files = discover_all_test_files(tdir)
    if not all_test_files:
        raise ValueError(f"TTE_CI_ORPHAN_TEST_DETECTED: no test_*.py files found in {tdir}")
    allowed_targets: list[tuple[str, str]] = [("tests", pat) for pat in patterns]
    allowed_targets.extend(workflow_test_targets(workflows_dir))
    orphans = [
        rel_posix
        for rel_posix in all_test_files
        if not any(_discover_target_covers_file(tdir, start, pat, rel_posix) for start, pat in allowed_targets)
    ]
    if orphans:
        raise ValueError(
            "TTE_CI_ORPHAN_TEST_DETECTED: Following test files are omitted from CI shards "
            f"PATTERNS and executable .github/workflows run steps: {orphans}"
        )
    return all_test_files


def discover_ids():
    tests_dir = ROOT / "tests"
    workflows_dir = ROOT / ".github" / "workflows"
    all_test_files = assert_no_orphan_test_files(tests_dir=tests_dir, workflows_dir=workflows_dir)
    wf_targets = workflow_test_targets(workflows_dir)
    loader = unittest.TestLoader()
    ids = []
    discovered_files: set[str] = set()
    resolved_tdir = tests_dir.resolve()
    for pattern in PATTERNS:
        discovered = list(_flatten(loader.discover(str(tests_dir), pattern=pattern, top_level_dir=str(tests_dir))))
        selected = [test.id() for test in discovered]
        if not selected:
            raise ValueError(f"no tests discovered for {pattern}")
        for test in discovered:
            mod = sys.modules.get(test.__class__.__module__)
            mod_file = getattr(mod, "__file__", None)
            if mod_file:
                try:
                    discovered_files.add(Path(mod_file).resolve().relative_to(resolved_tdir).as_posix())
                except ValueError:
                    pass
        ids.extend(selected)
    # Verify every file relying exclusively on PATTERNS actually produced >=1 discovered test ID
    shard_only_files = [
        rel
        for rel in all_test_files
        if any(_discover_target_covers_file(tests_dir, "tests", pat, rel) for pat in PATTERNS)
        and not any(_discover_target_covers_file(tests_dir, start, pat, rel) for start, pat in wf_targets)
    ]
    unexecuted_shard_files = [rel for rel in shard_only_files if rel not in discovered_files]
    if unexecuted_shard_files:
        raise ValueError(
            "TTE_CI_ORPHAN_TEST_DETECTED: Shard-matched test files yielded zero discovered tests: "
            f"{unexecuted_shard_files}"
        )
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
