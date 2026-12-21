"""Reusable benchmark harness for StatOxide Python macro & accuracy suites.

Provides stdlib-only primitives for fair, reproducible benchmarking:
- Thread-pinning environment helpers (`RAYON_NUM_THREADS`, BLAS/OpenMP/Numba)
- High-resolution warmup + median/IQR/min timer (`time.perf_counter_ns`)
- Peak RSS (`VmHWM` on Linux, `resource.getrusage` fallback)
- Structured `BenchRecord` schema with JSON serialization and Markdown table formatting
- Fast optional rival library and external CLI availability detection
"""

from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

THREAD_ENV_VARS: tuple[str, ...] = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)

PYTHON_RIVALS: tuple[str, ...] = (
    "numpy",
    "scipy",
    "statsmodels",
    "linearmodels",
    "pyfixest",
    "arch",
    "statsforecast",
    "lifelines",
    "sksurv",
    "sklearn",
    "lightgbm",
    "xgboost",
    "doubleml",
    "econml",
    "dowhy",
    "pymc",
    "nutpie",
    "arviz",
    "pyhdfe",
    "clarabel",
    "mpmath",
    "patsy",
)

PYTHON_RIVAL_DIST_NAMES: dict[str, str] = {
    "sklearn": "scikit-learn",
    "sksurv": "scikit-survival",
}

CLI_RIVALS: tuple[str, ...] = (
    "Rscript",
    "julia",
    "nvidia-smi",
)


@dataclass(frozen=True)
class TimingStats:
    """Summary timing statistics in microseconds."""

    median_us: float
    iqr_us: float
    min_us: float
    max_us: float
    repeats: int
    inner_iters: int
    samples_us: tuple[float, ...]


@dataclass
class BenchRecord:
    """Unified benchmark record across Rust micro-benches and Python macro-benches."""

    layer: str
    domain: str
    workload: str
    library: str
    n_threads: int
    median_us: float | None
    iqr_us: float | None
    min_us: float | None
    peak_rss_kib: int | None
    max_abs_err: float | None
    rel_err: float | None
    status: str = "ok"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a strict JSON-compatible dictionary (non-finite floats -> None)."""
        raw = asdict(self)
        for key in ("median_us", "iqr_us", "min_us", "max_abs_err", "rel_err"):
            val = raw[key]
            if isinstance(val, float) and not math.isfinite(val):
                raw[key] = None
        return raw

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchRecord:
        """Reconstruct a `BenchRecord` from a serialized mapping."""
        return cls(
            layer=str(data["layer"]),
            domain=str(data["domain"]),
            workload=str(data["workload"]),
            library=str(data["library"]),
            n_threads=int(data["n_threads"]),
            median_us=_opt_float(data.get("median_us")),
            iqr_us=_opt_float(data.get("iqr_us")),
            min_us=_opt_float(data.get("min_us")),
            peak_rss_kib=_opt_int(data.get("peak_rss_kib")),
            max_abs_err=_opt_float(data.get("max_abs_err")),
            rel_err=_opt_float(data.get("rel_err")),
            status=str(data.get("status", "ok")),
            notes=str(data.get("notes", "")),
        )


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    return int(val)


def pinned_thread_env(
    n_threads: int,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a subprocess environment dict with all thread pools pinned to `n_threads`."""
    if n_threads < 1:
        raise ValueError(f"n_threads must be >= 1, got {n_threads}")
    env = dict(os.environ if base_env is None else base_env)
    val = str(n_threads)
    for var in THREAD_ENV_VARS:
        env[var] = val
    return env


def apply_thread_pinning(n_threads: int) -> dict[str, str]:
    """Pin all supported thread-pool environment variables in the current process.

    Call before importing native extensions (`statoxide`, `numpy`, `scipy`, etc.)
    so BLAS, OpenMP, Numba, and Rayon thread pools honor the requested cap.
    """
    if n_threads < 1:
        raise ValueError(f"n_threads must be >= 1, got {n_threads}")
    val = str(n_threads)
    applied: dict[str, str] = {}
    for var in THREAD_ENV_VARS:
        os.environ[var] = val
        applied[var] = val
    return applied


def _linear_percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0.0 <= pct <= 1.0) on non-empty sorted data."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("cannot compute percentile of empty sequence")
    if n == 1:
        return sorted_vals[0]
    pos = pct * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def measure_us(
    fn: Callable[[], T],
    *,
    warmup: int = 2,
    repeats: int = 9,
    inner_iters: int = 1,
    gc_collect: bool = True,
) -> tuple[TimingStats, T]:
    """Time `fn` with high-resolution `perf_counter_ns` and return `(TimingStats, last_result)`."""
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if inner_iters < 1:
        raise ValueError(f"inner_iters must be >= 1, got {inner_iters}")

    last: Any = None
    for _ in range(warmup):
        last = fn()

    if gc_collect:
        gc.collect()

    samples: list[float] = []
    for _ in range(repeats):
        start_ns = time.perf_counter_ns()
        for _ in range(inner_iters):
            last = fn()
        elapsed_ns = time.perf_counter_ns() - start_ns
        samples.append(elapsed_ns / (inner_iters * 1_000.0))

    ordered = sorted(samples)
    median_us = _linear_percentile(ordered, 0.50)
    q25 = _linear_percentile(ordered, 0.25)
    q75 = _linear_percentile(ordered, 0.75)
    stats = TimingStats(
        median_us=median_us,
        iqr_us=q75 - q25,
        min_us=ordered[0],
        max_us=ordered[-1],
        repeats=repeats,
        inner_iters=inner_iters,
        samples_us=tuple(samples),
    )
    return stats, last


def read_peak_rss_kib() -> int | None:
    """Read peak resident set size in KiB (`VmHWM` on Linux, `resource.getrusage` fallback)."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1])
        except OSError:
            pass

    try:
        import resource
    except ImportError:
        return None

    try:
        maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (OSError, ValueError):
        return None

    if maxrss <= 0:
        return None
    if sys.platform == "darwin":
        return maxrss // 1024
    return maxrss


def _probe_cli_version(cmd: str, path: str) -> tuple[bool, str | None]:
    """Probe a short single-line version string for an external CLI tool.

    Returns `(runnable, version_string)` so broken binaries or headless GPU tools
    that exit non-zero are not falsely reported as available.
    """
    probe_args: dict[str, list[str]] = {
        "Rscript": [path, "--version"],
        "julia": [path, "--version"],
        "nvidia-smi": [path, "--query-gpu=name,driver_version", "--format=csv,noheader"],
    }
    argv = probe_args.get(cmd, [path, "--version"])
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False, None

    if proc.returncode != 0:
        return False, None

    output = (proc.stdout or proc.stderr or "").strip()
    if not output:
        return True, None
    first_line = output.splitlines()[0].strip()
    return True, first_line[:120]


def detect_rivals(*, probe_cli_versions: bool = True) -> dict[str, dict[str, dict[str, Any]]]:
    """Detect optional Python rival packages and external statistical/GPU CLIs.

    Uses `importlib.util.find_spec` and `importlib.metadata` so detection does not
    eagerly import heavy native or JIT libraries.
    """
    python_info: dict[str, dict[str, Any]] = {}
    for pkg in PYTHON_RIVALS:
        dist_name = PYTHON_RIVAL_DIST_NAMES.get(pkg, pkg)
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            python_info[dist_name] = {"available": False, "version": None}
            continue
        version: str | None = None
        try:
            version = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        python_info[dist_name] = {"available": True, "version": version}

    cli_info: dict[str, dict[str, Any]] = {}
    for cmd in CLI_RIVALS:
        resolved = shutil.which(cmd)
        if resolved is None:
            cli_info[cmd] = {"available": False, "version": None}
            continue
        if probe_cli_versions:
            runnable, ver = _probe_cli_version(cmd, resolved)
            cli_info[cmd] = {"available": runnable, "version": ver}
        else:
            cli_info[cmd] = {"available": True, "version": None}

    return {"python": python_info, "cli": cli_info}


def records_to_json(
    records: Sequence[BenchRecord],
    *,
    metadata: Mapping[str, Any] | None = None,
    indent: int = 2,
) -> str:
    """Serialize benchmark records (and optional top-level metadata) to JSON."""
    payload: dict[str, Any] = {}
    if metadata is not None:
        payload.update(metadata)
    payload["results"] = [rec.to_dict() for rec in records]
    return json.dumps(payload, indent=indent, allow_nan=False) + "\n"


def write_records_json(
    path: Path,
    records: Sequence[BenchRecord],
    *,
    metadata: Mapping[str, Any] | None = None,
    indent: int = 2,
) -> None:
    """Write benchmark records JSON to `path`, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        records_to_json(records, metadata=metadata, indent=indent),
        encoding="utf-8",
    )


def _fmt_us(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    if val >= 10_000.0:
        return f"{val:,.1f}"
    return f"{val:,.2f}"


def _fmt_err(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    if val == 0.0:
        return "0"
    return f"{val:.2e}"


def _fmt_int(val: int | None) -> str:
    if val is None:
        return "-"
    return f"{val:,}"


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def format_markdown_table(
    records: Sequence[BenchRecord],
    *,
    title: str | None = None,
) -> str:
    """Format a sequence of `BenchRecord` entries as a GitHub-Flavored Markdown table."""
    lines: list[str] = []
    if title:
        lines.append(f"## {title}")
        lines.append("")
    lines.append(
        "| Layer | Domain | Workload | Library | Threads | Median (us) | IQR (us) | "
        "Min (us) | Peak RSS (KiB) | Max Abs Err | Rel Err | Status | Notes |"
    )
    lines.append(
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"
    )
    for rec in records:
        lines.append(
            f"| {_escape_md(rec.layer)} "
            f"| {_escape_md(rec.domain)} "
            f"| {_escape_md(rec.workload)} "
            f"| {_escape_md(rec.library)} "
            f"| {rec.n_threads} "
            f"| {_fmt_us(rec.median_us)} "
            f"| {_fmt_us(rec.iqr_us)} "
            f"| {_fmt_us(rec.min_us)} "
            f"| {_fmt_int(rec.peak_rss_kib)} "
            f"| {_fmt_err(rec.max_abs_err)} "
            f"| {_fmt_err(rec.rel_err)} "
            f"| {_escape_md(rec.status)} "
            f"| {_escape_md(rec.notes)} |"
        )
    return "\n".join(lines) + "\n"


__all__ = [
    "CLI_RIVALS",
    "PYTHON_RIVALS",
    "THREAD_ENV_VARS",
    "BenchRecord",
    "TimingStats",
    "apply_thread_pinning",
    "detect_rivals",
    "format_markdown_table",
    "measure_us",
    "pinned_thread_env",
    "read_peak_rss_kib",
    "records_to_json",
    "write_records_json",
]
