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
    "test_exposure_misclassification_qba.py",
    "test_contract_alignment_1221.py",
    "test_wizard_w4.py",
    "test_nco_time_windows.py",
    "test_tipping_point_benchmarks.py",
)
SHARD_COUNT = 4
_IGNORED_TEST_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache"})
_BLOCK_SCALAR_HEADER_RE = re.compile(r"^[|>][+-]?\d*(?:\s+#.*)?$")
_YAML_KEY_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:(.*)$")
_DISABLED_IF_RE = re.compile(r"^(?:\$\{\{\s*)?(?:false|0|!\s*true)(?:\s*\}\})?$", re.IGNORECASE)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.IGNORECASE)
_HEREDOC_START_RE = re.compile(r"<<-?\s*(?:'([^']+)'|\"([^\"]+)\"|([A-Za-z0-9_.-]+))")
_PYTHON_VAL_FLAGS = frozenset({"-W", "-X", "-c"})
_PYTHON_NOARG_FLAGS = frozenset({"-u", "-B", "-E", "-s", "-S", "-O", "-OO", "-I", "-v", "-q", "-P", "-b", "-bb"})


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def _strip_yaml_inline_comment(raw: str) -> str:
    """Strip an unquoted YAML inline `# ...` comment (preceded by whitespace or at start)."""
    text = raw.strip()
    if not text:
        return ""
    in_single = False
    in_double = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "#" and (i == 0 or text[i - 1] in (" ", "\t")):
            return text[:i].rstrip()
        i += 1
    return text.rstrip()


def _unquote_yaml_scalar(raw: str) -> str:
    text = _strip_yaml_inline_comment(raw)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        inner = text[1:-1]
        if text[0] == "'":
            return inner.replace("''", "'")
        return inner
    return text


def _is_statically_disabled_if(raw_value: object) -> bool:
    if raw_value is False or raw_value == 0 or raw_value is None:
        return True
    if raw_value is True:
        return False
    unquoted = _unquote_yaml_scalar(str(raw_value)).strip()
    return unquoted == "" or bool(_DISABLED_IF_RE.match(unquoted))


def _extract_workflow_run_scripts_pyyaml(yaml_text: str) -> list[str] | None:
    """Parse workflow YAML via PyYAML when installed, returning None if PyYAML is unavailable."""
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        return None
    doc = yaml.safe_load(yaml_text)
    if not isinstance(doc, dict):
        return []
    jobs_map = doc.get("jobs")
    if not isinstance(jobs_map, dict):
        return []
    collected: list[str] = []
    for job_cfg in jobs_map.values():
        if not isinstance(job_cfg, dict):
            continue
        if "if" in job_cfg and _is_statically_disabled_if(job_cfg["if"]):
            continue
        steps = job_cfg.get("steps")
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, dict):
                continue
            if "if" in step and _is_statically_disabled_if(step["if"]):
                continue
            run_val = step.get("run")
            if isinstance(run_val, str) and run_val.strip():
                collected.append(run_val)
    return collected


def _extract_workflow_run_scripts_stdlib(yaml_text: str) -> list[str]:
    """Pure-stdlib two-phase order-independent extractor for `jobs.<job>.steps[*].run`."""
    lines = yaml_text.splitlines()
    n = len(lines)
    idx = 0
    in_jobs = False
    jobs_indent = -1
    job_indent = -1
    jobs: list[dict] = []
    current_job: dict | None = None
    in_steps = False
    steps_indent = -1
    step_item_indent = -1
    step_key_indent = -1
    current_step: dict | None = None

    def _consume_indented_block(start_idx: int, parent_indent: int) -> tuple[str, int]:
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
                job_indent = -1
            elif m_top and _BLOCK_SCALAR_HEADER_RE.match(m_top.group(2).strip()):
                _, idx = _consume_indented_block(idx + 1, indent)
                continue
            idx += 1
            continue

        if indent <= jobs_indent:
            in_jobs = False
            in_steps = False
            current_job = None
            current_step = None
            step_item_indent = -1
            step_key_indent = -1
            continue

        if job_indent == -1 or indent <= job_indent:
            in_steps = False
            current_step = None
            step_item_indent = -1
            step_key_indent = -1
            m_job = _YAML_KEY_RE.match(stripped)
            if m_job:
                job_indent = indent
                current_job = {"name": m_job.group(1), "disabled": False, "steps": []}
                jobs.append(current_job)
            idx += 1
            continue

        if current_job is None:
            idx += 1
            continue

        # Leaving `steps:` back to a sibling job-level key (e.g. job-level `if: false` placed AFTER `steps:`)
        if in_steps and indent <= steps_indent and not (indent == steps_indent and (stripped.startswith("- ") or stripped == "-")):
            in_steps = False
            current_step = None
            step_item_indent = -1
            step_key_indent = -1

        if not in_steps:
            m_key = _YAML_KEY_RE.match(stripped)
            if m_key:
                key, rest = m_key.group(1), m_key.group(2).strip()
                if key == "steps":
                    in_steps = True
                    steps_indent = indent
                    step_item_indent = -1
                    step_key_indent = -1
                    current_step = None
                elif key == "if":
                    if _BLOCK_SCALAR_HEADER_RE.match(rest):
                        block_text, idx = _consume_indented_block(idx + 1, indent)
                        if _is_statically_disabled_if(block_text):
                            current_job["disabled"] = True
                        continue
                    if _is_statically_disabled_if(rest):
                        current_job["disabled"] = True
                elif _BLOCK_SCALAR_HEADER_RE.match(rest) or rest == "":
                    # Consume block scalars or nested job mappings (env/strategy/defaults/permissions) safely
                    _, idx = _consume_indented_block(idx + 1, indent)
                    continue
            idx += 1
            continue

        # Inside `steps:` sequence
        is_dash = stripped.startswith("- ") or stripped == "-"
        if is_dash and (step_item_indent == -1 or indent == step_item_indent):
            step_item_indent = indent
            current_step = {"disabled": False, "runs": []}
            current_job["steps"].append(current_step)
            if stripped == "-":
                step_key_indent = -1
                idx += 1
                continue
            after_dash = stripped[1:].lstrip(" ")
            step_key_indent = indent + (len(stripped) - len(after_dash))
            m_step_key = _YAML_KEY_RE.match(after_dash)
            if m_step_key:
                skey, srest = m_step_key.group(1), m_step_key.group(2).strip()
                if _BLOCK_SCALAR_HEADER_RE.match(srest):
                    # Stop precisely at `step_key_indent` so a trailing sibling `if: false` is NEVER swallowed!
                    block_text, idx = _consume_indented_block(idx + 1, step_key_indent)
                    if skey == "run":
                        current_step["runs"].append(block_text)
                    elif skey == "if" and _is_statically_disabled_if(block_text):
                        current_step["disabled"] = True
                    continue
                if skey == "run" and srest:
                    current_step["runs"].append(_unquote_yaml_scalar(srest))
                elif skey == "if":
                    if _is_statically_disabled_if(srest):
                        current_step["disabled"] = True
                elif srest == "":
                    _, idx = _consume_indented_block(idx + 1, step_key_indent)
                    continue
            idx += 1
            continue

        if current_step is not None and step_item_indent != -1 and indent > step_item_indent:
            if step_key_indent == -1:
                step_key_indent = indent
            if indent == step_key_indent:
                m_sub = _YAML_KEY_RE.match(stripped)
                if m_sub:
                    skey, srest = m_sub.group(1), m_sub.group(2).strip()
                    if _BLOCK_SCALAR_HEADER_RE.match(srest):
                        block_text, idx = _consume_indented_block(idx + 1, step_key_indent)
                        if skey == "run":
                            current_step["runs"].append(block_text)
                        elif skey == "if" and _is_statically_disabled_if(block_text):
                            current_step["disabled"] = True
                        continue
                    if skey == "run" and srest:
                        current_step["runs"].append(_unquote_yaml_scalar(srest))
                    elif skey == "if":
                        if _is_statically_disabled_if(srest):
                            current_step["disabled"] = True
                    elif srest == "":
                        _, idx = _consume_indented_block(idx + 1, step_key_indent)
                        continue
            idx += 1
            continue

        idx += 1

    # Phase 2: emit `run` scripts ONLY for enabled jobs and enabled steps (independent of YAML key order)
    collected: list[str] = []
    for job in jobs:
        if job["disabled"]:
            continue
        for step in job["steps"]:
            if step["disabled"]:
                continue
            collected.extend(step["runs"])
    return collected


def _extract_workflow_run_scripts(yaml_text: str) -> list[str]:
    """Extract ONLY executable `jobs.<job>.steps[*].run` shell scripts from a GitHub Actions workflow YAML.

    Uses PyYAML `safe_load` when available and falls back to the hardened pure-stdlib two-phase
    YAML parser (which strips unquoted inline `# ...` comments and handles arbitrary key order).
    """
    parsed = _extract_workflow_run_scripts_pyyaml(yaml_text)
    if parsed is not None:
        return parsed
    return _extract_workflow_run_scripts_stdlib(yaml_text)


def _strip_heredoc_bodies(script: str) -> list[str]:
    """Return non-heredoc lines from a shell script, skipping embedded heredoc bodies."""
    out: list[str] = []
    heredoc_delim: str | None = None
    strip_tabs = False
    for raw_line in script.splitlines():
        if heredoc_delim is not None:
            candidate = raw_line.lstrip("\t") if strip_tabs else raw_line
            if candidate.strip() == heredoc_delim:
                heredoc_delim = None
                strip_tabs = False
            continue
        out.append(raw_line)
        m_hd = _HEREDOC_START_RE.search(raw_line)
        if m_hd and not raw_line.lstrip().startswith("#"):
            heredoc_delim = m_hd.group(1) or m_hd.group(2) or m_hd.group(3)
            strip_tabs = "<<-" in raw_line
    return out


def _extract_python_unittest_args(tokens: list[str]) -> list[str] | None:
    """Return tokens after `-m unittest` ONLY if the command actually executes Python `-m unittest`."""
    pos = 0
    n = len(tokens)
    while pos < n and _ENV_ASSIGN_RE.match(tokens[pos]):
        pos += 1
    if pos < n and Path(tokens[pos]).name == "env":
        pos += 1
        while pos < n and (tokens[pos].startswith("-") or _ENV_ASSIGN_RE.match(tokens[pos])):
            pos += 1
    if pos >= n:
        return None
    cmd = Path(tokens[pos]).name
    if cmd == "uv" and pos + 1 < n and tokens[pos + 1] == "run":
        pos += 2
        while pos < n and tokens[pos].startswith("-"):
            flag = tokens[pos]
            pos += 2 if flag in ("--python", "-p", "--with", "--directory", "-C") else 1
        if pos >= n:
            return None
        cmd = Path(tokens[pos]).name
    if not _PYTHON_BIN_RE.fullmatch(cmd):
        return None
    pos += 1
    while pos < n:
        tok = tokens[pos]
        if tok == "-m":
            if pos + 1 < n and tokens[pos + 1] == "unittest":
                return tokens[pos + 2 :]
            return None
        if tok in _PYTHON_VAL_FLAGS:
            if tok == "-c":
                return None
            pos += 2
            continue
        if tok in _PYTHON_NOARG_FLAGS or (tok.startswith("-") and not tok.startswith("--") and len(tok) > 1 and all(f"-{ch}" in _PYTHON_NOARG_FLAGS for ch in tok[1:])):
            pos += 1
            continue
        return None
    return None


def _parse_unittest_targets_from_script(script: str) -> list[tuple[str, str]]:
    """Extract executable unittest coverage specs ``(kind_or_start_dir, pattern_or_relpath)`` from a shell script."""
    targets: list[tuple[str, str]] = []
    # Strip heredoc bodies, then join backslash-continued lines and split on shell command separators
    clean_text = "\n".join(_strip_heredoc_bodies(script))
    joined = re.sub(r"\\\n", " ", clean_text)
    for raw_line in joined.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        for segment in re.split(r"\s*(?:&&|\|\||;|\|)\s*", line):
            seg = segment.strip()
            if not seg or seg.startswith("#") or "unittest" not in seg:
                continue
            try:
                tokens = shlex.split(seg, comments=True)
            except ValueError:
                continue
            rest = _extract_python_unittest_args(tokens)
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
    if not any(item.startswith("test_tte_numeric_convergence.") for item in ids):
        raise ValueError("numeric convergence acceptance suite (SYN-NUM-01..04) is missing")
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
