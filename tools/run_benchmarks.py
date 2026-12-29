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
HARNESS_PATH = REPO_ROOT / "benches" / "harness.py"
DEFAULT_JSON_OUT = Path("target/benches/latest.json")
DEFAULT_MD_OUT = Path("target/benches/latest.md")

RE_BENCH_JSON_PREFIX = "BENCH_JSON:"
RE_DENSE_LINE = re.compile(
    r"^(?P<name>\S+)\s+(?P<us>[0-9eE.+\-]+)\s+us"
    r"(?:\s+max_abs_diff=(?P<err>[0-9eE.+\-a-zA-Z]+))?\s*$"
)
RE_MISSING_MOD = re.compile(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]")
RE_HOME_PATH = re.compile(
    r"/(?:home|Users)/[A-Za-z0-9._-]+/|[A-Za-z]:[/\\]Users[/\\][A-Za-z0-9._-]+[/\\]",
    re.IGNORECASE,
)
RE_HOST_SPECIFIC_RUSTFLAGS = re.compile(
    r"target-cpu\s*=|\+(?:avx|avx2|avx512|fma|sse4|neon|sve)", re.IGNORECASE
)


def _load_harness_module() -> Any:
    """Dynamically load `benches/harness.py` without external deps."""
    spec = importlib.util.spec_from_file_location("statoxide_bench_harness", HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load benchmark harness at {HARNESS_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


HARNESS = _load_harness_module()
BenchRecord = HARNESS.BenchRecord


def _sanitize_oss_text(text: str) -> str:
    """Strip any local user home-directory prefixes from emitted metadata strings."""
    return RE_HOME_PATH.sub("<redacted>/", text)


def _uv_subprocess_env(repo_root: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Prepare subprocess env for `uv run --project benches`, honoring `UV_PROJECT_ENVIRONMENT`."""
    env = dict(os.environ if base_env is None else base_env)
    raw_override = env.get("UV_PROJECT_ENVIRONMENT", "").strip()
    if raw_override:
        p = Path(raw_override)
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        env["UV_PROJECT_ENVIRONMENT"] = str(p)
    return env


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


def _collect_hardware_metadata() -> dict[str, Any]:
    """Collect OSS-clean hardware specs (CPU model, physical/logical cores, RAM, OS/arch)."""
    cpu_model = "unknown"
    physical_cores: int | None = None
    ram_total_gib: float | None = None

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="replace")
            for key in ("model name", "Hardware", "Processor"):
                for line in text.splitlines():
                    if ":" in line:
                        lhs, rhs = line.split(":", 1)
                        if lhs.strip().lower() == key.lower() and rhs.strip():
                            cpu_model = rhs.strip()
                            break
                if cpu_model != "unknown":
                    break

            core_pairs: set[tuple[str, str]] = set()
            cur_phys: str | None = None
            cur_core: str | None = None
            fallback_cores: int | None = None
            for line in [*text.splitlines(), ""]:
                if not line.strip():
                    if cur_phys is not None and cur_core is not None:
                        core_pairs.add((cur_phys, cur_core))
                    cur_phys = None
                    cur_core = None
                    continue
                if ":" in line:
                    lhs, rhs = line.split(":", 1)
                    k = lhs.strip().lower()
                    v = rhs.strip()
                    if k == "physical id":
                        cur_phys = v
                    elif k == "core id":
                        cur_core = v
                    elif k == "cpu cores" and v.isdigit() and fallback_cores is None:
                        fallback_cores = int(v)
            if core_pairs:
                physical_cores = len(core_pairs)
            elif fallback_cores is not None:
                physical_cores = fallback_cores
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                cpu_model = proc.stdout.strip()
            p_cores = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if p_cores.returncode == 0 and p_cores.stdout.strip().isdigit():
                physical_cores = int(p_cores.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            pass
    elif sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    cpu_model = val.strip()
        except OSError:
            pass
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_total_gib = round(stat.ullTotalPhys / (1024.0**3), 2)
        except (AttributeError, OSError):
            pass
        try:
            p_cores = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if p_cores.returncode == 0 and p_cores.stdout.strip().isdigit():
                physical_cores = int(p_cores.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            pass

    if cpu_model == "unknown":
        proc_name = platform.processor().strip()
        if proc_name:
            cpu_model = proc_name

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        ram_total_gib = round(int(parts[1]) / (1024.0 * 1024.0), 2)
                    break
        except OSError:
            pass

    return {
        "cpu_model": _sanitize_oss_text(cpu_model),
        "physical_cores": physical_cores,
        "logical_cores": os.cpu_count(),
        "ram_total_gib": ram_total_gib,
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
    }


def _collect_toolchain_metadata(
    repo_root: Path,
    *,
    threads: int,
    py_env_version: str | None,
) -> dict[str, Any]:
    """Collect OSS-clean toolchain, build profile, RUSTFLAGS portability, and thread metadata."""
    rustc_version = "unknown"
    try:
        proc = subprocess.run(
            ["rustc", "--version"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            rustc_version = proc.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.TimeoutExpired):
        pass

    statoxide_version = "unknown"
    build_profile = "release"
    cargo_toml = repo_root / "Cargo.toml"
    if cargo_toml.is_file():
        try:
            manifest = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
            statoxide_version = str(
                manifest.get("workspace", {}).get("package", {}).get("version", "unknown")
            )
            rel_prof = manifest.get("profile", {}).get("release", {})
            if isinstance(rel_prof, dict) and rel_prof:
                opts = ", ".join(f"{k}={v}" for k, v in sorted(rel_prof.items()))
                build_profile = f"release ({opts})"
        except (OSError, tomllib.TOMLDecodeError):
            pass

    raw_rustflags = os.environ.get("RUSTFLAGS", "").strip()
    if not raw_rustflags:
        rustflags_display = "portable (unset)"
        portable_build = True
    else:
        rustflags_display = _sanitize_oss_text(raw_rustflags)
        portable_build = not bool(RE_HOST_SPECIFIC_RUSTFLAGS.search(raw_rustflags))

    return {
        "statoxide_version": statoxide_version,
        "rustc_version": rustc_version,
        "build_profile": build_profile,
        "rustflags": rustflags_display,
        "portable_build": portable_build,
        "python_version": py_env_version or platform.python_version(),
        "symmetric_thread_budget": threads,
        "pinned_thread_env_vars": list(HARNESS.THREAD_ENV_VARS),
    }


def _probe_available_rivals(repo_root: Path) -> tuple[dict[str, Any], str | None]:
    """Probe rival libraries inside `benches`'s `uv` environment, with local fallback."""
    probe_code = (
        "import importlib.util, json, pathlib, platform, sys; "
        "p = pathlib.Path('benches/harness.py').resolve(); "
        "spec = importlib.util.spec_from_file_location('_so_harness', p); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules[spec.name] = mod; "
        "spec.loader.exec_module(mod); "
        "print(json.dumps({'rivals': mod.detect_rivals(), "
        "'python_version': platform.python_version()}))"
    )
    cmd = ["uv", "run", "--project", "benches", "--no-sync", "python", "-c", probe_code]
    env = _uv_subprocess_env(repo_root)
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            last_line = proc.stdout.strip().splitlines()[-1]
            data = json.loads(last_line)
            if isinstance(data, dict) and isinstance(data.get("rivals"), dict):
                rivals = data["rivals"]
                if "python" in rivals and "cli" in rivals:
                    py_ver = data.get("python_version")
                    return rivals, str(py_ver) if py_ver else None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    return HARNESS.detect_rivals(), None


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


def _so_bench_binary_path(repo_root: Path) -> Path:
    """Resolve the release `so-bench` executable path, honoring `CARGO_TARGET_DIR`."""
    raw_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if raw_target:
        target_dir = Path(raw_target)
        if not target_dir.is_absolute():
            target_dir = repo_root / target_dir
    else:
        target_dir = repo_root / "target"
    exe = "so-bench.exe" if os.name == "nt" else "so-bench"
    return target_dir / "release" / exe


def run_rust_layer(
    repo_root: Path,
    *,
    quick: bool,
    threads: int,
    filter_substr: str | None,
) -> tuple[list[Any], bool]:
    """Build and run the unified pure-Rust `crates/so-bench` binary and parse `BENCH_JSON:`."""
    env = HARNESS.pinned_thread_env(threads)
    env["CARGO_BUILD_JOBS"] = "4"

    build_cmd = ["cargo", "build", "--release", "-p", "so-bench"]
    sys.stderr.write(f"[rust] building: {' '.join(build_cmd)}\n")
    try:
        build_proc = subprocess.run(
            build_cmd,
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
                    layer="rust",
                    domain="so-bench",
                    workload="cargo_build",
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
            ],
            False,
        )

    if build_proc.returncode != 0:
        err_tail = (build_proc.stderr or build_proc.stdout or "").strip().splitlines()
        excerpt = err_tail[-1][:160] if err_tail else f"exit code {build_proc.returncode}"
        return (
            [
                BenchRecord(
                    layer="rust",
                    domain="so-bench",
                    workload="cargo_build",
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes=f"cargo build -p so-bench exited with {build_proc.returncode}: {excerpt}",
                )
            ],
            False,
        )

    bin_path = _so_bench_binary_path(repo_root)
    if not bin_path.is_file():
        return (
            [
                BenchRecord(
                    layer="rust",
                    domain="so-bench",
                    workload="so_bench_binary",
                    library="statoxide",
                    n_threads=threads,
                    median_us=None,
                    iqr_us=None,
                    min_us=None,
                    peak_rss_kib=None,
                    max_abs_err=None,
                    rel_err=None,
                    status="failed",
                    notes="compiled so-bench release binary not found after cargo build",
                )
            ],
            False,
        )

    run_cmd = [str(bin_path), "--suite", "all", "--threads", str(threads), "--json"]
    if quick:
        run_cmd.append("--quick")
    if filter_substr:
        run_cmd.extend(["--filter", filter_substr])

    disp_bin = (
        bin_path.relative_to(repo_root).as_posix()
        if bin_path.is_relative_to(repo_root)
        else bin_path.name
    )
    sys.stderr.write(f"[rust] running: {' '.join([disp_bin, *run_cmd[1:]])}\n")
    try:
        proc = subprocess.run(
            run_cmd,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        rec = BenchRecord(
            layer="rust",
            domain="so-bench",
            workload="so_bench_exec",
            library="statoxide",
            n_threads=threads,
            median_us=None,
            iqr_us=None,
            min_us=None,
            peak_rss_kib=None,
            max_abs_err=None,
            rel_err=None,
            status="failed",
            notes=f"failed to execute so-bench binary: {exc}",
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
                    domain="so-bench",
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
                domain="so-bench",
                workload="so_bench_exit",
                library="statoxide",
                n_threads=threads,
                median_us=None,
                iqr_us=None,
                min_us=None,
                peak_rss_kib=None,
                max_abs_err=None,
                rel_err=None,
                status="failed",
                notes=f"so-bench exited with {proc.returncode}: {excerpt}",
            )
        )

    return records, not had_error


def _run_py_dense_products(
    repo_root: Path,
    *,
    threads: int,
    filter_substr: str | None,
) -> tuple[list[Any], bool]:
    script = repo_root / "benches" / "bench_dense_products.py"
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
        "benches",
        "--no-sync",
        "python",
        rel_script,
    ]
    env = _uv_subprocess_env(repo_root, HARNESS.pinned_thread_env(threads))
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
    benches_dir = repo_root / "benches"
    scripts = sorted(
        p for p in benches_dir.glob("bench_*.py") if p.name != "bench_dense_products.py"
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
                    notes="no benches/bench_*.py rival/wave scripts found",
                )
            ],
            True,
        )

    if filter_substr:
        matched_scripts = [
            s
            for s in scripts
            if _matches_filter(filter_substr, s.stem.removeprefix("bench_"), s.stem, s.name)
        ]
        if matched_scripts:
            scripts = matched_scripts

    env = _uv_subprocess_env(repo_root, HARNESS.pinned_thread_env(threads))
    records: list[Any] = []
    overall_ok = True

    for script in scripts:
        domain = script.stem.removeprefix("bench_")
        rel_script = script.relative_to(repo_root).as_posix()
        cmd = [
            "uv",
            "run",
            "--project",
            "benches",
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
            if not _matches_filter(
                filter_substr,
                domain,
                script.stem,
                script.name,
                workload,
                oracle_name,
                "statoxide",
            ):
                continue

            so_ms, bad_so = _parse_float(row.get("statoxide_ms"))
            so_iqr_ms, _ = _parse_float(row.get("statoxide_iqr_ms"))
            so_min_ms, _ = _parse_float(row.get("statoxide_min_ms"))
            or_ms, _ = _parse_float(row.get("oracle_ms"))
            or_iqr_ms, _ = _parse_float(row.get("oracle_iqr_ms"))
            or_min_ms, _ = _parse_float(row.get("oracle_min_ms"))
            speedup, _ = _parse_float(row.get("speedup"))
            max_diff, bad_diff = _parse_float(row.get("max_abs_diff"))
            so_rss = row.get("statoxide_peak_rss_kib")
            so_rss_kib = int(so_rss) if isinstance(so_rss, (int, float)) else None
            or_rss = row.get("oracle_peak_rss_kib")
            or_rss_kib = int(or_rss) if isinstance(or_rss, (int, float)) else None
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
                    iqr_us=so_iqr_ms * 1_000.0 if so_iqr_ms is not None else None,
                    min_us=so_min_ms * 1_000.0 if so_min_ms is not None else None,
                    peak_rss_kib=so_rss_kib,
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
                        iqr_us=or_iqr_ms * 1_000.0 if or_iqr_ms is not None else None,
                        min_us=or_min_ms * 1_000.0 if or_min_ms is not None else None,
                        peak_rss_kib=or_rss_kib,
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
    hw = metadata.get("hardware", {})
    tc = metadata.get("toolchain", {})
    phys_cores = hw.get("physical_cores")
    log_cores = hw.get("logical_cores", metadata.get("cpu_count"))
    cores_desc = (
        f"{phys_cores} physical / {log_cores} logical cores"
        if phys_cores is not None
        else f"{log_cores} logical cores"
    )
    ram_gib = hw.get("ram_total_gib")
    ram_desc = f"{ram_gib:.2f} GiB" if isinstance(ram_gib, (int, float)) else "unknown"
    os_desc = f"{hw.get('os', metadata.get('platform', 'unknown'))} ({hw.get('arch', metadata.get('machine', 'unknown'))})"
    portable_tag = "portable" if tc.get("portable_build", True) else "NON-PORTABLE"

    lines: list[str] = [
        "# StatOxide Benchmark Report",
        "",
        f"- **Timestamp (UTC):** `{metadata['timestamp_utc']}`",
        f"- **StatOxide / Git:** `v{tc.get('statoxide_version', 'unknown')}` @ `{metadata['git_sha']}`"
        + (" *(dirty working tree)*" if metadata.get("git_dirty") else ""),
        f"- **Hardware:** `{hw.get('cpu_model', 'unknown')}` | `{cores_desc}` | RAM `{ram_desc}` | `{os_desc}`",
        (
            f"- **Toolchain & Build Profile:** `{tc.get('rustc_version', 'unknown')}` | "
            f"`{tc.get('build_profile', 'release')}` | "
            f"RUSTFLAGS=`{tc.get('rustflags', 'portable (unset)')}` (`{portable_tag}`) | "
            f"Python `{tc.get('python_version', metadata.get('python_version', 'unknown'))}`"
        ),
        (
            f"- **Symmetric Thread Budget & Mode:** `{metadata['threads']}` thread(s) "
            "(pinned across Rayon/OpenMP/OpenBLAS/MKL/vecLib/Numba) | "
            f"layer=`{metadata['layer']}` (`{'quick' if metadata['quick'] else 'full'}`)"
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
    rivals, py_env_version = _probe_available_rivals(REPO_ROOT)
    hardware = _collect_hardware_metadata()
    toolchain = _collect_toolchain_metadata(
        REPO_ROOT, threads=args.threads, py_env_version=py_env_version
    )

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
        "hardware": hardware,
        "toolchain": toolchain,
        "platform": hardware["os"],
        "machine": hardware["arch"],
        "python_version": toolchain["python_version"],
        "cpu_count": hardware["logical_cores"],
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
