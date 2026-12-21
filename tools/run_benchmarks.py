#!/usr/bin/env python3
"""Unified benchmark orchestrator for StatOxide (Rust Layer-1 & Python macro suites).

Zero-dependency stdlib Python 3.11+ script that runs Rust and/or Python benchmark
suites with fair thread pinning, captures reproducible hardware/rival metadata,
writes unified JSON + Markdown reports, and optionally enforces timing-regression
and numerical-accuracy guards against a baseline JSON report.

Usage:
    python3 tools/run_benchmarks.py --layer all --quick --threads 4
    python3 tools/run_benchmarks.py --layer rust --quick --filter linalg
    python3 tools/run_benchmarks.py --layer py --threads 4
    python3 tools/run_benchmarks.py --layer all --quick --compare baseline.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS_PATH = REPO_ROOT / "py-statoxide" / "benches" / "harness.py"
DEFAULT_JSON_OUT = Path("target/benches/latest.json")
DEFAULT_MD_OUT = Path("target/benches/latest.md")

RE_BENCH_JSON_PREFIX = "BENCH_JSON:"
RE_DENSE_LINE = re.compile(
    r"^(?P<name>\S+)\s+(?P<us>[0-9eE.+\-]+)\s+us"
    r"(?:\s+max_abs_diff=(?P<err>[0-9eE.+\-a-zA-Z]+))?\s*$"
)
RE_MISSING_MOD = re.compile(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]")


def _load_harness_module() -> Any:
    """Dynamically load `py-statoxide/benches/harness.py` without external deps."""
    spec = importlib.util.spec_from_file_location("statoxide_bench_harness", HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load benchmark harness at {HARNESS_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


HARNESS = _load_harness_module()
BenchRecord = HARNESS.BenchRecord


def _git_metadata(repo_root: Path) -> tuple[str, bool]:
    sha = "unknown"
    dirty = False
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if status.returncode == 0:
            dirty = bool(status.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return sha, dirty


def _probe_available_rivals(repo_root: Path) -> dict[str, Any]:
    """Probe rival libraries inside `py-statoxide`'s `uv` environment, with local fallback."""
    probe_code = (
        "import importlib.util, json, pathlib, sys; "
        "p = pathlib.Path('py-statoxide/benches/harness.py').resolve(); "
        "spec = importlib.util.spec_from_file_location('_so_harness', p); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules[spec.name] = mod; "
        "spec.loader.exec_module(mod); "
        "print(json.dumps(mod.detect_rivals()))"
    )
    cmd = ["uv", "run", "--project", "py-statoxide", "--no-sync", "python", "-c", probe_code]
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            last_line = proc.stdout.strip().splitlines()[-1]
            data = json.loads(last_line)
            if isinstance(data, dict) and "python" in data and "cli" in data:
                return data
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    return HARNESS.detect_rivals()


def _parse_float(val: Any) -> tuple[float | None, bool]:
    """Return `(finite_float_or_None, was_non_finite)`."""
    if val is None:
        return None, False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None, True
    if not math.isfinite(f):
        return None, True
    return f, False


def _matches_filter(substr: str | None, *fields: str) -> bool:
    if not substr:
        return True
    needle = substr.lower()
    return any(needle in field.lower() for field in fields)


def discover_rust_benches(repo_root: Path) -> list[tuple[str, str]]:
    """Discover `(crate, bench_name)` pairs for `harness = false` `[[bench]]` targets.

    Excludes `so-py` (PyO3 cdylib) and skips default `libtest` targets (`harness = true`)
    so Cargo does not pass `--json`/`--quick` to crates without custom Layer-1 bench harnesses.
    """
    targets: list[tuple[str, str]] = []
    crates_dir = repo_root / "crates"
    if not crates_dir.is_dir():
        return targets

    for cargo_toml in sorted(crates_dir.glob("*/Cargo.toml")):
        with cargo_toml.open("rb") as fh:
            manifest = tomllib.load(fh)
        pkg_name = str(manifest.get("package", {}).get("name", cargo_toml.parent.name))
        if pkg_name == "so-py":
            continue
        for entry in manifest.get("bench", []):
            if not isinstance(entry, dict):
                continue
            if entry.get("harness", True) is not False:
                continue
            bench_name = str(entry.get("name", "")).strip()
            if bench_name:
                targets.append((pkg_name, bench_name))
    return targets


def run_rust_layer(
    repo_root: Path,
    *,
    quick: bool,
    threads: int,
    filter_substr: str | None,
) -> tuple[list[Any], bool]:
    """Execute Rust Layer-1 benchmarks via `cargo bench` and parse `BENCH_JSON:` lines."""
    discovered = discover_rust_benches(repo_root)
    if not discovered:
        return (
            [
                BenchRecord(
                    layer="rust",
                    domain="workspace",
                    workload="rust_bench_discovery",
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="skipped",
                    notes="no harness=false [[bench]] targets declared under crates/*/Cargo.toml",
                )
            ],
            True,
        )

    selected = discovered
    forward_case_filter = filter_substr
    if filter_substr:
        needle = filter_substr.lower()
        target_matches = [
            (crate, bench)
            for crate, bench in discovered
            if needle in crate.lower() or needle in bench.lower()
        ]
        if target_matches:
            selected = target_matches
            forward_case_filter = None

    cmd = ["cargo", "bench"]
    seen_crates: set[str] = set()
    for crate, _bench in selected:
        if crate not in seen_crates:
            seen_crates.add(crate)
            cmd.extend(["-p", crate])
    for _crate, bench in selected:
        cmd.extend(["--bench", bench])
    cmd.extend(["--", "--json"])
    if quick:
        cmd.append("--quick")
    if forward_case_filter:
        cmd.extend(["--filter", forward_case_filter])

    env = HARNESS.pinned_thread_env(threads)
    env["CARGO_BUILD_JOBS"] = "4"

    sys.stderr.write(f"[rust] running: {' '.join(cmd)}\n")
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        rec = BenchRecord(
            layer="rust",
            domain="workspace",
            workload="cargo_bench",
            library="statoxide",
            n_threads=threads,
            median_us=None,
            iqr_us=None,
            min_us=None,
            peak_rss_kib=None,
            max_abs_err=None,
            rel_err=None,
            status="failed",
            notes=f"failed to invoke cargo: {exc}",
        )
        return [rec], False

    records: list[Any] = []
    had_error = proc.returncode != 0

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith(RE_BENCH_JSON_PREFIX):
            continue
        json_part = line[len(RE_BENCH_JSON_PREFIX) :].strip()
        try:
            obj = json.loads(json_part)
        except json.JSONDecodeError as exc:
            had_error = True
            records.append(
                BenchRecord(
                    layer="rust",
                    domain="workspace",
                    workload="invalid_bench_json",
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes=f"malformed BENCH_JSON line: {exc}",
                )
            )
            continue

        crate = str(obj.get("crate", "unknown"))
        bench_name = str(obj.get("bench", "")).strip()
        case_name = str(obj.get("name", "unnamed"))
        workload = f"{bench_name}/{case_name}" if bench_name else case_name

        if not _matches_filter(filter_substr, crate, bench_name, case_name, workload):
            continue

        median_us, bad_med = _parse_float(obj.get("median_us"))
        iqr_us, _ = _parse_float(obj.get("iqr_us"))
        min_us, _ = _parse_float(obj.get("min_us"))
        max_abs_err, bad_err = _parse_float(obj.get("max_abs_err"))
        rel_err, bad_rel = _parse_float(obj.get("rel_err"))
        peak_rss = obj.get("peak_rss_kib")
        peak_rss_kib = int(peak_rss) if isinstance(peak_rss, (int, float)) else None
        n_thr = int(obj.get("threads", threads))
        iters = obj.get("iters")

        notes_parts: list[str] = []
        if iters is not None:
            notes_parts.append(f"iters={iters}")
        status = "ok"
        if bad_med or bad_err or bad_rel:
            status = "failed"
            had_error = True
            notes_parts.append("non-finite timing or error metric")

        records.append(
            BenchRecord(
                layer="rust",
                domain=crate,
                workload=workload,
                library="statoxide",
                n_threads=n_thr,
                median_us=median_us,
                iqr_us=iqr_us,
                min_us=min_us,
                peak_rss_kib=peak_rss_kib,
                max_abs_err=max_abs_err,
                rel_err=rel_err,
                status=status,
                notes="; ".join(notes_parts),
            )
        )

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        excerpt = err_tail[-1][:160] if err_tail else f"exit code {proc.returncode}"
        records.append(
            BenchRecord(
                layer="rust",
                domain="workspace",
                workload="cargo_bench_exit",
                library="statoxide",
                n_threads=threads,
                median_us=None,
                iqr_us=None,
                min_us=None,
                peak_rss_kib=None,
                max_abs_err=None,
                rel_err=None,
                status="failed",
                notes=f"cargo bench exited with {proc.returncode}: {excerpt}",
            )
        )

    return records, not had_error


def _run_py_dense_products(
    repo_root: Path,
    *,
    threads: int,
    filter_substr: str | None,
) -> tuple[list[Any], bool]:
    script = repo_root / "py-statoxide" / "benches" / "bench_dense_products.py"
    if not script.is_file():
        return (
            [
                BenchRecord(
                    layer="py",
                    domain="dense_products",
                    workload="bench_dense_products",
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes=f"missing script: {script.relative_to(repo_root).as_posix()}",
                )
            ],
            False,
        )

    rel_script = script.relative_to(repo_root).as_posix()
    cmd = [
        "uv",
        "run",
        "--project",
        "py-statoxide",
        "--no-sync",
        "python",
        rel_script,
    ]
    env = HARNESS.pinned_thread_env(threads)
    sys.stderr.write(f"[py] running: {' '.join(cmd)}\n")
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return (
            [
                BenchRecord(
                    layer="py",
                    domain="dense_products",
                    workload="bench_dense_products",
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes=f"failed to launch uv/python: {exc}",
                )
            ],
            False,
        )

    if proc.returncode != 0:
        missing = RE_MISSING_MOD.search(proc.stderr or "")
        if missing and missing.group(1) != "statoxide":
            return (
                [
                    BenchRecord(
                        layer="py",
                        domain="dense_products",
                        workload="bench_dense_products",
                        library="statoxide",
                        n_threads=threads,
                        median_us=None,
                        iqr_us=None,
                        min_us=None,
                        peak_rss_kib=None,
                        max_abs_err=None,
                        rel_err=None,
                        status="skipped",
                        notes=f"missing optional dependency: {missing.group(1)}",
                    )
                ],
                True,
            )
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        excerpt = tail[-1][:160] if tail else f"exit code {proc.returncode}"
        return (
            [
                BenchRecord(
                    layer="py",
                    domain="dense_products",
                    workload="bench_dense_products",
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes=f"exit {proc.returncode}: {excerpt}",
                )
            ],
            False,
        )

    records: list[Any] = []
    ok = True
    for raw_line in proc.stdout.splitlines():
        match = RE_DENSE_LINE.match(raw_line.strip())
        if not match:
            continue
        name = match.group("name")
        if not _matches_filter(filter_substr, "dense_products", name, "statoxide"):
            continue
        med_us, bad_med = _parse_float(match.group("us"))
        err_val, bad_err = _parse_float(match.group("err"))
        status = "ok"
        notes = ""
        if bad_med or bad_err:
            status = "failed"
            ok = False
            notes = "non-finite metric"
        records.append(
            BenchRecord(
                layer="py",
                domain="dense_products",
                workload=name,
                library="statoxide",
                n_threads=threads,
                median_us=med_us,
                iqr_us=None,
                min_us=None,
                peak_rss_kib=None,
                max_abs_err=err_val,
                rel_err=None,
                status=status,
                notes=notes,
            )
        )
    return records, ok


def _run_py_wave_scripts(
    repo_root: Path,
    *,
    threads: int,
    filter_substr: str | None,
) -> tuple[list[Any], bool]:
    benches_dir = repo_root / "py-statoxide" / "benches"
    scripts = sorted(
        set(benches_dir.glob("bench_wave*.py")) | set(benches_dir.glob("bench_rivals_*.py"))
    )
    if not scripts:
        return (
            [
                BenchRecord(
                    layer="py",
                    domain="waves",
                    workload="bench_wave_discovery",
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="skipped",
                    notes="no py-statoxide/benches/bench_wave*.py or bench_rivals_*.py scripts found",
                )
            ],
            True,
        )

    env = HARNESS.pinned_thread_env(threads)
    records: list[Any] = []
    overall_ok = True

    for script in scripts:
        domain = script.stem.removeprefix("bench_")
        rel_script = script.relative_to(repo_root).as_posix()
        cmd = [
            "uv",
            "run",
            "--project",
            "py-statoxide",
            "--no-sync",
            "python",
            rel_script,
            "--json",
        ]
        sys.stderr.write(f"[py] running: {' '.join(cmd)}\n")
        try:
            proc = subprocess.run(
                cmd,
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            overall_ok = False
            records.append(
                BenchRecord(
                    layer="py",
                    domain=domain,
                    workload=script.name,
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes=f"failed to launch uv/python: {exc}",
                )
            )
            continue

        if proc.returncode != 0:
            missing = RE_MISSING_MOD.search(proc.stderr or "")
            if missing and missing.group(1) != "statoxide":
                if _matches_filter(filter_substr, domain, script.name, missing.group(1)):
                    records.append(
                        BenchRecord(
                            layer="py",
                            domain=domain,
                            workload=script.name,
                            library="statoxide",
                            n_threads=threads,
                            median_us=None,
                            iqr_us=None,
                            min_us=None,
                            peak_rss_kib=None,
                            max_abs_err=None,
                            rel_err=None,
                            status="skipped",
                            notes=f"missing optional rival: {missing.group(1)}",
                        )
                    )
                continue

            overall_ok = False
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            excerpt = tail[-1][:160] if tail else f"exit code {proc.returncode}"
            records.append(
                BenchRecord(
                    layer="py",
                    domain=domain,
                    workload=script.name,
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes=f"exit {proc.returncode}: {excerpt}",
                )
            )
            continue

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            overall_ok = False
            records.append(
                BenchRecord(
                    layer="py",
                    domain=domain,
                    workload=script.name,
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes=f"invalid JSON output from {script.name}: {exc}",
                )
            )
            continue

        for row in payload.get("results", []):
            workload = str(row.get("workload", "unnamed"))
            oracle_name = str(row.get("oracle_name", "oracle"))
            if not _matches_filter(filter_substr, domain, workload, oracle_name, "statoxide"):
                continue

            so_ms, bad_so = _parse_float(row.get("statoxide_ms"))
            or_ms, _ = _parse_float(row.get("oracle_ms"))
            speedup, _ = _parse_float(row.get("speedup"))
            max_diff, bad_diff = _parse_float(row.get("max_abs_diff"))
            note = str(row.get("note", "")).strip()

            note_parts: list[str] = [f"oracle={oracle_name}"]
            if speedup is not None:
                note_parts.append(f"speedup={speedup:.2f}x")
            if note:
                note_parts.append(note)

            if so_ms is None:
                so_status = "skipped"
                so_us = None
            elif bad_so or (bad_diff and row.get("max_abs_diff") is not None):
                so_status = "skipped" if bad_so else "failed"
                if so_status == "failed":
                    overall_ok = False
                so_us = None if bad_so else so_ms * 1_000.0
            else:
                so_status = "ok"
                so_us = so_ms * 1_000.0

            records.append(
                BenchRecord(
                    layer="py",
                    domain=domain,
                    workload=workload,
                    library="statoxide",
                    n_threads=threads,
                    median_us=so_us,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=max_diff,
                    rel_err=None,
                    status=so_status,
                    notes="; ".join(note_parts),
                )
            )

            if or_ms is not None:
                records.append(
                    BenchRecord(
                        layer="py",
                        domain=domain,
                        workload=workload,
                        library=oracle_name,
                        n_threads=threads,
                        median_us=or_ms * 1_000.0,
                        iqr_us=None,
                        min_us=None,
                        peak_rss_kib=None,
                        max_abs_err=None,
                        rel_err=None,
                        status="ok",
                        notes="rival reference",
                    )
                )

    return records, overall_ok


def run_py_layer(
    repo_root: Path,
    *,
    quick: bool,
    threads: int,
    filter_substr: str | None,
) -> tuple[list[Any], bool]:
    """Execute Python benchmark workloads (quick dense smoke or full wave suite)."""
    if quick:
        return _run_py_dense_products(repo_root, threads=threads, filter_substr=filter_substr)
    return _run_py_wave_scripts(repo_root, threads=threads, filter_substr=filter_substr)


def compare_with_baseline(
    records: list[Any],
    baseline_path: Path,
    *,
    max_regression_pct: float,
    max_abs_err_limit: float | None,
) -> dict[str, Any]:
    """Compare current records against a baseline JSON report for timing & accuracy regressions."""
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_map: dict[tuple[str, str, str, str], Any] = {}
    for item in baseline_data.get("results", []):
        rec = BenchRecord.from_dict(item)
        key = (rec.layer, rec.domain, rec.workload, rec.library)
        base_map[key] = rec

    deltas: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    accuracy_violations: list[dict[str, Any]] = []

    for rec in records:
        if rec.status != "ok":
            continue
        key = (rec.layer, rec.domain, rec.workload, rec.library)
        base = base_map.get(key)

        # Explicit absolute error ceiling guard applies even without a baseline entry.
        if (
            max_abs_err_limit is not None
            and rec.max_abs_err is not None
            and rec.max_abs_err > max_abs_err_limit
        ):
            accuracy_violations.append(
                {
                    "layer": rec.layer,
                    "domain": rec.domain,
                    "workload": rec.workload,
                    "library": rec.library,
                    "current_max_abs_err": rec.max_abs_err,
                    "limit": max_abs_err_limit,
                    "reason": "exceeds --max-abs-err limit",
                }
            )

        if base is None or base.status != "ok":
            continue

        pct_change: float | None = None
        if base.median_us is not None and base.median_us > 0.0 and rec.median_us is not None:
            pct_change = ((rec.median_us - base.median_us) / base.median_us) * 100.0

        delta_row = {
            "layer": rec.layer,
            "domain": rec.domain,
            "workload": rec.workload,
            "library": rec.library,
            "baseline_median_us": base.median_us,
            "current_median_us": rec.median_us,
            "pct_change": round(pct_change, 2) if pct_change is not None else None,
            "baseline_max_abs_err": base.max_abs_err,
            "current_max_abs_err": rec.max_abs_err,
        }
        deltas.append(delta_row)

        if (
            rec.library == "statoxide"
            and pct_change is not None
            and pct_change > max_regression_pct
        ):
            regressions.append(delta_row)

        if (
            rec.library == "statoxide"
            and base.max_abs_err is not None
            and rec.max_abs_err is not None
        ):
            err_threshold = max(base.max_abs_err * 10.0, 1e-8)
            if rec.max_abs_err > err_threshold and rec.max_abs_err > base.max_abs_err:
                accuracy_violations.append(
                    {
                        "layer": rec.layer,
                        "domain": rec.domain,
                        "workload": rec.workload,
                        "library": rec.library,
                        "baseline_max_abs_err": base.max_abs_err,
                        "current_max_abs_err": rec.max_abs_err,
                        "threshold": err_threshold,
                        "reason": "accuracy degraded >10x vs baseline",
                    }
                )

    return {
        "baseline_file": baseline_path.name,
        "max_regression_pct": max_regression_pct,
        "max_abs_err_limit": max_abs_err_limit,
        "matched_count": len(deltas),
        "regressions": regressions,
        "accuracy_violations": accuracy_violations,
        "deltas": deltas,
        "ok": len(regressions) == 0 and len(accuracy_violations) == 0,
    }


def render_markdown_report(metadata: dict[str, Any], records: list[Any]) -> str:
    """Render reproducible metadata, rivals, results, and optional comparison as Markdown."""
    rivals = metadata.get("available_rivals", {})
    py_rivals = rivals.get("python", {})
    cli_rivals = rivals.get("cli", {})
    installed_py = [
        f"{name} ({info['version'] or 'unknown'})"
        for name, info in py_rivals.items()
        if info.get("available")
    ]
    installed_cli = [
        f"{name} ({info['version'] or 'present'})"
        for name, info in cli_rivals.items()
        if info.get("available")
    ]

    summary = metadata["summary"]
    lines: list[str] = [
        "# StatOxide Benchmark Report",
        "",
        f"- **Timestamp (UTC):** `{metadata['timestamp_utc']}`",
        f"- **Git SHA:** `{metadata['git_sha']}`"
        + (" *(dirty working tree)*" if metadata.get("git_dirty") else ""),
        f"- **Platform:** `{metadata['platform']}` (`{metadata['cpu_count']}` CPUs)",
        (
            f"- **Layer / Mode:** `{metadata['layer']}` "
            f"(`{'quick' if metadata['quick'] else 'full'}`, threads=`{metadata['threads']}`)"
        ),
        (
            f"- **Summary:** total=`{summary['total']}`, ok=`{summary['ok']}`, "
            f"skipped=`{summary['skipped']}`, failed=`{summary['failed']}`, "
            f"wall=`{summary['duration_s']:.2f}s`"
        ),
        f"- **Python Rivals Detected:** {', '.join(installed_py) if installed_py else 'none'}",
        f"- **External CLIs Detected:** {', '.join(installed_cli) if installed_cli else 'none'}",
        "",
    ]

    if records:
        lines.append(HARNESS.format_markdown_table(records, title="Benchmark Results").rstrip())
    else:
        lines.append("## Benchmark Results")
        lines.append("")
        lines.append("_No benchmark records matched the requested layer/filter._")

    comp = metadata.get("comparison")
    if comp is not None:
        lines.extend(
            [
                "",
                "## Baseline Comparison",
                "",
                f"- **Baseline:** `{comp['baseline_file']}`",
                f"- **Max Regression Threshold:** `{comp['max_regression_pct']:.1f}%`",
                f"- **Matched Workloads:** `{comp['matched_count']}`",
                f"- **Timing Regressions:** `{len(comp['regressions'])}`",
                f"- **Accuracy Violations:** `{len(comp['accuracy_violations'])}`",
                f"- **Comparison Status:** `{'PASS' if comp['ok'] else 'FAIL'}`",
            ]
        )
        if comp["deltas"]:
            lines.extend(
                [
                    "",
                    (
                        "| Layer | Domain | Workload | Library | Baseline (us) | "
                        "Current (us) | Delta (%) |"
                    ),
                    "| --- | --- | --- | --- | ---: | ---: | ---: |",
                ]
            )
            for row in comp["deltas"]:
                base_s = (
                    f"{row['baseline_median_us']:,.2f}"
                    if row["baseline_median_us"] is not None
                    else "-"
                )
                curr_s = (
                    f"{row['current_median_us']:,.2f}"
                    if row["current_median_us"] is not None
                    else "-"
                )
                pct_s = f"{row['pct_change']:+.2f}%" if row["pct_change"] is not None else "-"
                lines.append(
                    f"| {row['layer']} | {row['domain']} | {row['workload']} | "
                    f"{row['library']} | {base_s} | {curr_s} | {pct_s} |"
                )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Rust & Python benchmark orchestrator for StatOxide."
    )
    parser.add_argument(
        "--layer",
        choices=("rust", "py", "all"),
        default="all",
        help="Benchmark layer to execute (default: all).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast smoke workloads (Rust --quick and Python bench_dense_products.py).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Pinned thread count across Rayon/OpenMP/BLAS/Numba (default: 4).",
    )
    parser.add_argument(
        "--filter",
        dest="filter_substr",
        default=None,
        help="Run or report only workloads matching this substring.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help=f"Output JSON report path (default: {DEFAULT_JSON_OUT.as_posix()}).",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=DEFAULT_MD_OUT,
        help=f"Output Markdown report path (default: {DEFAULT_MD_OUT.as_posix()}).",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional baseline JSON report for timing and accuracy regression checks.",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=25.0,
        help="Maximum allowed median_us slowdown percentage vs baseline (default: 25.0).",
    )
    parser.add_argument(
        "--max-abs-err",
        type=float,
        default=None,
        help="Optional absolute accuracy error ceiling enforced across all ok records.",
    )
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.max_regression_pct < 0.0:
        parser.error("--max-regression-pct must be >= 0.0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()

    git_sha, git_dirty = _git_metadata(REPO_ROOT)
    rivals = _probe_available_rivals(REPO_ROOT)

    records: list[Any] = []
    run_ok = True

    if args.layer in ("rust", "all"):
        rust_recs, rust_ok = run_rust_layer(
            REPO_ROOT,
            quick=args.quick,
            threads=args.threads,
            filter_substr=args.filter_substr,
        )
        records.extend(rust_recs)
        run_ok = run_ok and rust_ok

    if args.layer in ("py", "all"):
        py_recs, py_ok = run_py_layer(
            REPO_ROOT,
            quick=args.quick,
            threads=args.threads,
            filter_substr=args.filter_substr,
        )
        records.extend(py_recs)
        run_ok = run_ok and py_ok

    # Enforce explicit --max-abs-err even when --compare is not supplied.
    standalone_err_violations: list[dict[str, Any]] = []
    if args.max_abs_err is not None and args.compare is None:
        for rec in records:
            if (
                rec.status == "ok"
                and rec.max_abs_err is not None
                and rec.max_abs_err > args.max_abs_err
            ):
                standalone_err_violations.append(
                    {
                        "layer": rec.layer,
                        "domain": rec.domain,
                        "workload": rec.workload,
                        "library": rec.library,
                        "current_max_abs_err": rec.max_abs_err,
                        "limit": args.max_abs_err,
                    }
                )

    comparison: dict[str, Any] | None = None
    if args.compare is not None:
        baseline_path = (
            args.compare if args.compare.is_absolute() else (REPO_ROOT / args.compare)
        )
        if not baseline_path.is_file():
            sys.stderr.write(f"error: baseline JSON file not found: {baseline_path}\n")
            return 2
        comparison = compare_with_baseline(
            records,
            baseline_path,
            max_regression_pct=args.max_regression_pct,
            max_abs_err_limit=args.max_abs_err,
        )

    duration_s = round(time.monotonic() - t0, 3)
    summary = {
        "total": len(records),
        "ok": sum(1 for r in records if r.status == "ok"),
        "skipped": sum(1 for r in records if r.status == "skipped"),
        "failed": sum(1 for r in records if r.status == "failed"),
        "duration_s": duration_s,
    }

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "threads": args.threads,
        "layer": args.layer,
        "quick": args.quick,
        "filter": args.filter_substr,
        "available_rivals": rivals,
        "summary": summary,
    }
    if comparison is not None:
        metadata["comparison"] = comparison
    elif standalone_err_violations:
        metadata["accuracy_violations"] = standalone_err_violations

    json_out = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    HARNESS.write_records_json(json_out, records, metadata=metadata)

    md_text = render_markdown_report(metadata, records)
    md_out = args.markdown if args.markdown.is_absolute() else (REPO_ROOT / args.markdown)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md_text, encoding="utf-8")

    json_disp = (
        json_out.relative_to(REPO_ROOT).as_posix()
        if json_out.is_relative_to(REPO_ROOT)
        else str(json_out)
    )
    md_disp = (
        md_out.relative_to(REPO_ROOT).as_posix()
        if md_out.is_relative_to(REPO_ROOT)
        else str(md_out)
    )
    sys.stdout.write(md_text)
    sys.stderr.write(f"Wrote JSON report -> {json_disp}\nWrote Markdown report -> {md_disp}\n")

    if not run_ok or summary["failed"] > 0:
        return 1
    if standalone_err_violations:
        sys.stderr.write(
            f"accuracy guard FAILED: {len(standalone_err_violations)} record(s) exceeded "
            f"--max-abs-err={args.max_abs_err}\n"
        )
        return 1
    if comparison is not None and not comparison["ok"]:
        sys.stderr.write(
            f"regression/accuracy comparison FAILED: "
            f"{len(comparison['regressions'])} timing regression(s), "
            f"{len(comparison['accuracy_violations'])} accuracy violation(s)\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
