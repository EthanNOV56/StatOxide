"""Layer-2 mature-rival paired benchmarks for StatOxide 0.9.0 Track 2 — Wave B1 (GAM/BAM + LMM/GLMM).

Pairs Wave B1 `statoxide.reg` workloads head-to-head against live R `mgcv 1.9.4`,
`lme4 2.1.0`, and `glmmTMB 1.1.15.2` on identical data and matched thread budgets:
  1. `fit_gam` Thin-Plate REML vs R `mgcv::gam(..., method="REML")`
  2. `fit_bam(discrete=True)` vs R `mgcv::bam(..., discrete=TRUE)`
  3. `fit_lmm` AR(1) structured REML vs R `glmmTMB::glmmTMB(..., ar1(...))`
  4. `fit_glmm` Binomial AGHQ vs R `lme4::glmer(..., nAGQ=7)`
  5. `fit_glmm` ZINB2 Laplace vs R `glmmTMB::glmmTMB(..., ziformula=~1, family=nbinom2())`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track2_b1_gam_glmm.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track2_b1_gam_glmm.py --threads 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _load_harness() -> Any:
    harness_path = Path(__file__).resolve().with_name("harness.py")
    spec = importlib.util.spec_from_file_location("statoxide_bench_harness", harness_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load benchmark harness at {harness_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_cli_threads(argv: list[str]) -> int | None:
    for i, tok in enumerate(argv):
        if tok == "--threads" and i + 1 < len(argv):
            try:
                val = int(argv[i + 1])
                if val >= 1:
                    return val
            except ValueError:
                return None
        elif tok.startswith("--threads="):
            try:
                val = int(tok.split("=", 1)[1])
                if val >= 1:
                    return val
            except ValueError:
                return None
    return None


HARNESS = _load_harness()
_CLI_THREADS = _extract_cli_threads(sys.argv[1:])
if _CLI_THREADS is not None:
    HARNESS.apply_thread_pinning(_CLI_THREADS)
    N_THREADS = _CLI_THREADS
else:
    _default_thr = int(os.environ.get("RAYON_NUM_THREADS", "4"))
    for _env_var in HARNESS.THREAD_ENV_VARS:
        os.environ.setdefault(_env_var, str(_default_thr))
    N_THREADS = _default_thr

import numpy as np
import pandas as pd
from statoxide.reg import fit_bam, fit_gam, fit_glmm, fit_lmm, parse_gam_formula

import statoxide as so

RSCRIPT_BIN = shutil.which("Rscript")


@dataclass
class BenchRow:
    workload: str
    oracle_name: str
    statoxide_ms: float | None
    oracle_ms: float | None
    speedup: float | None
    max_abs_diff: float | None
    note: str = ""


def _time_py(fn: Callable[[], Any], *, warmup: int, repeats: int) -> tuple[float, Any]:
    stats, out = HARNESS.measure_us(fn, warmup=warmup, repeats=repeats)
    return float(stats.median_us) / 1000.0, out


def _time_r_in_process(
    r_libs: str,
    r_setup: str,
    r_bench_expr: str,
    r_extract_expr: str,
    df: pd.DataFrame,
    *,
    warmup: int,
    repeats: int,
) -> tuple[float | None, dict[str, Any] | None]:
    if RSCRIPT_BIN is None:
        return None, None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "data.csv"
        df.to_csv(csv_path, index=False)
        script_path = tmp / "bench.R"
        script_path.write_text(
            f"suppressPackageStartupMessages({{library(jsonlite); {r_libs}}})\n"
            f'df <- read.csv("{csv_path.as_posix()}")\n'
            f"{r_setup}\n"
            f"for (._w in seq_len({warmup})) {{ ._res <- ({r_bench_expr}) }}\n"
            f"._times <- numeric({repeats})\n"
            f"for (._i in seq_len({repeats})) {{\n"
            f"  ._t0 <- proc.time()[[3]]\n"
            f"  ._res <- ({r_bench_expr})\n"
            f"  ._times[._i] <- (proc.time()[[3]] - ._t0) * 1000.0\n"
            f"}}\n"
            f"._out <- list(median_ms = median(._times), payload = ({r_extract_expr}))\n"
            "cat(toJSON(._out, auto_unbox = TRUE, digits = NA))\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [RSCRIPT_BIN, "--vanilla", script_path.as_posix()],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None, {"error": proc.stderr.strip()[:200]}
        parsed = json.loads(proc.stdout)
        return float(parsed["median_ms"]), parsed["payload"]


def _bench_gam_bam(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    _ = parse_gam_formula("y ~ tp(x0, k=10) + tp(x1, k=10)")
    rng = np.random.default_rng(20260910)
    n_gam = 2000 if quick else 5000
    x0 = rng.uniform(0.0, 1.0, size=n_gam)
    x1 = rng.uniform(0.0, 1.0, size=n_gam)
    y = 1.0 + np.sin(2.0 * np.pi * x0) + 0.6 * np.cos(2.0 * np.pi * x1) + rng.normal(scale=0.35, size=n_gam)
    x_mat = np.column_stack([x0, x1])
    terms = [
        {"basis": "tp", "cols": [0], "k": 10},
        {"basis": "tp", "cols": [1], "k": 10},
    ]
    df_gam = pd.DataFrame({"y": y, "x0": x0, "x1": x1})

    so_gam_ms, so_gam = _time_py(
        lambda: fit_gam(x_mat, y, smooth_terms=terms, method="reml"),
        warmup=warmup,
        repeats=repeats,
    )
    r_gam_ms, r_gam = _time_r_in_process(
        "library(mgcv)",
        "",
        'gam(y ~ s(x0, bs = "tp", k = 10) + s(x1, bs = "tp", k = 10), data = df, method = "REML")',
        "list(edf = as.numeric(sum(._res$edf)))",
        df_gam,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_gam = abs(so_gam.edf_total - float(r_gam["edf"])) if r_gam and "edf" in r_gam else None

    # BAM discrete
    n_bam = 10_000 if quick else 50_000
    xb0 = rng.uniform(0.0, 1.0, size=n_bam)
    xb1 = rng.uniform(0.0, 1.0, size=n_bam)
    yb = 1.0 + np.sin(2.0 * np.pi * xb0) + 0.5 * (xb1 - 0.5) ** 2 + rng.normal(scale=0.35, size=n_bam)
    xb_mat = np.column_stack([xb0, xb1])
    df_bam = pd.DataFrame({"y": yb, "x0": xb0, "x1": xb1})

    so_bam_ms, so_bam = _time_py(
        lambda: fit_bam(xb_mat, yb, smooth_terms=terms, method="reml", discrete=True, n_discrete_bins=200),
        warmup=warmup,
        repeats=repeats,
    )
    r_bam_ms, r_bam = _time_r_in_process(
        "library(mgcv)",
        "",
        f'bam(y ~ s(x0, bs = "tp", k = 10) + s(x1, bs = "tp", k = 10), data = df, discrete = TRUE, nthreads = {N_THREADS})',
        "list(edf = as.numeric(sum(._res$edf)))",
        df_bam,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_bam = abs(so_bam.edf_total - float(r_bam["edf"])) if r_bam and "edf" in r_bam else None

    return [
        BenchRow(
            f"fit_gam TP REML (n={n_gam}, 2 smooths)",
            "R mgcv::gam (REML)",
            so_gam_ms,
            r_gam_ms,
            (r_gam_ms / so_gam_ms) if r_gam_ms else None,
            diff_gam,
        ),
        BenchRow(
            f"fit_bam discrete (n={n_bam}, 2 smooths)",
            "R mgcv::bam (discrete)",
            so_bam_ms,
            r_bam_ms,
            (r_bam_ms / so_bam_ms) if r_bam_ms else None,
            diff_bam,
        ),
    ]


def _bench_lmm_glmm(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    rng = np.random.default_rng(20260911)
    n_groups = 60 if quick else 150
    q = 4
    n = n_groups * q
    groups = np.repeat(np.arange(n_groups, dtype=np.int64), q)
    t_idx = np.tile(np.arange(q, dtype=np.int64), n_groups)
    z_ind = np.eye(q)[t_idx]
    x1 = rng.normal(size=n)
    x = np.column_stack([np.ones(n), x1])
    cov_ar1 = 1.0 * (0.6 ** np.abs(np.subtract.outer(np.arange(q), np.arange(q))))
    b = rng.multivariate_normal(np.zeros(q), cov_ar1, size=n_groups)
    y_lmm = x @ np.array([1.5, 0.9]) + np.sum(z_ind * b[groups], axis=1) + rng.normal(scale=0.5, size=n)
    df_lmm = pd.DataFrame({"y": y_lmm, "x1": x1, "grp": groups, "t": t_idx})

    so_lmm_ms, so_lmm = _time_py(
        lambda: fit_lmm(x, y_lmm, z_ind, groups, reml=True, cov_structure="ar1"),
        warmup=warmup,
        repeats=repeats,
    )
    r_lmm_ms, r_lmm = _time_r_in_process(
        "library(glmmTMB)",
        "df$grp <- factor(df$grp); df$tf <- factor(df$t)",
        "glmmTMB(y ~ x1 + ar1(0 + tf | grp), data = df, REML = TRUE)",
        "list(beta = as.numeric(fixef(._res)$cond))",
        df_lmm,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_lmm = (
        float(np.max(np.abs(so_lmm.beta - np.asarray(r_lmm["beta"]))))
        if r_lmm and "beta" in r_lmm
        else None
    )

    # Binomial AGHQ GLMM & ZINB2 GLMM
    n_g2 = 40 if quick else 120
    per_g = 15
    n2 = n_g2 * per_g
    gr2 = np.repeat(np.arange(n_g2, dtype=np.int64), per_g)
    xg1 = rng.normal(size=n2)
    xg = np.column_stack([np.ones(n2), xg1])
    u2 = rng.normal(0.0, 0.7, size=n_g2)
    y_bin = (rng.uniform(size=n2) < 1.0 / (1.0 + np.exp(-(-0.1 + 0.8 * xg1 + u2[gr2])))).astype(np.float64)
    mu_nb = np.exp(0.7 + 0.4 * xg1 + u2[gr2])
    y_nb = rng.negative_binomial(2.0, 2.0 / (2.0 + mu_nb)).astype(np.float64)
    y_zinb = np.where(rng.uniform(size=n2) < 0.25, 0.0, y_nb)
    zi_x = np.ones((n2, 1))
    df_g = pd.DataFrame({"x1": xg1, "grp": gr2, "y_bin": y_bin, "y_zinb": y_zinb})

    so_agq_ms, so_agq = _time_py(
        lambda: fit_glmm(xg, y_bin, gr2, family="binomial", n_agq=7, approx="aghq"),
        warmup=warmup,
        repeats=repeats,
    )
    r_agq_ms, r_agq = _time_r_in_process(
        "library(lme4)",
        "df$grp <- factor(df$grp)",
        "glmer(y_bin ~ x1 + (1 | grp), data = df, family = binomial(), nAGQ = 7)",
        "list(beta = as.numeric(fixef(._res)))",
        df_g,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_agq = (
        float(np.max(np.abs(so_agq.beta - np.asarray(r_agq["beta"]))))
        if r_agq and "beta" in r_agq
        else None
    )

    so_zinb_ms, so_zinb = _time_py(
        lambda: fit_glmm(xg, y_zinb, gr2, family="negbin2", zi_x=zi_x),
        warmup=warmup,
        repeats=repeats,
    )
    r_zinb_ms, r_zinb = _time_r_in_process(
        "library(glmmTMB)",
        "df$grp <- factor(df$grp)",
        "glmmTMB(y_zinb ~ x1 + (1 | grp), ziformula = ~1, data = df, family = nbinom2())",
        "list(beta = as.numeric(fixef(._res)$cond))",
        df_g,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_zinb = (
        float(np.max(np.abs(so_zinb.beta - np.asarray(r_zinb["beta"]))))
        if r_zinb and "beta" in r_zinb
        else None
    )

    return [
        BenchRow(
            f"fit_lmm AR(1) REML (n={n}, G={n_groups})",
            "R glmmTMB (ar1)",
            so_lmm_ms,
            r_lmm_ms,
            (r_lmm_ms / so_lmm_ms) if r_lmm_ms else None,
            diff_lmm,
        ),
        BenchRow(
            f"fit_glmm Binomial AGHQ-7 (n={n2}, G={n_g2})",
            "R lme4::glmer (nAGQ=7)",
            so_agq_ms,
            r_agq_ms,
            (r_agq_ms / so_agq_ms) if r_agq_ms else None,
            diff_agq,
        ),
        BenchRow(
            f"fit_glmm ZINB2 Laplace (n={n2}, G={n_g2})",
            "R glmmTMB (ZINB2)",
            so_zinb_ms,
            r_zinb_ms,
            (r_zinb_ms / so_zinb_ms) if r_zinb_ms else None,
            diff_zinb,
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StatOxide Track 2 Wave B1 (GAM/BAM/GLMM) benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run reduced quick sizes")
    parser.add_argument("--threads", type=int, default=N_THREADS, help="Thread count")
    parser.add_argument("--filter", type=str, default=None, help="Substring workload filter")
    parser.add_argument("--json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    warmup = 1 if args.quick else 2
    repeats = 3 if args.quick else 7

    suites: list[tuple[str, Callable[[bool, int, int], list[BenchRow]]]] = [
        ("gam_bam", _bench_gam_bam),
        ("lmm_glmm", _bench_lmm_glmm),
    ]

    rows: list[BenchRow] = []
    for key, fn in suites:
        if args.filter and args.filter.lower() not in key.lower():
            continue
        rows.extend(fn(args.quick, warmup, repeats))

    print(
        f"\nStatOxide {so.__version__} Track 2 Wave B1 (GAM/BAM/GLMM) Benchmarks "
        f"[threads={args.threads}, quick={args.quick}]"
    )
    print(f"{'Workload':44s} {'Rival':24s} {'SO ms':>9s} {'Rival ms':>10s} {'Speedup':>9s} {'MaxDiff':>11s}")
    print("-" * 112)
    for r in rows:
        so_s = f"{r.statoxide_ms:9.3f}" if r.statoxide_ms is not None else "      n/a"
        or_s = f"{r.oracle_ms:10.3f}" if r.oracle_ms is not None else "       n/a"
        sp_s = f"{r.speedup:8.2f}x" if r.speedup is not None else "      n/a"
        df_s = f"{r.max_abs_diff:11.3e}" if r.max_abs_diff is not None else "        n/a"
        print(f"{r.workload:44s} {r.oracle_name:24s} {so_s} {or_s} {sp_s} {df_s}")

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "version": so.__version__,
                    "threads": args.threads,
                    "quick": args.quick,
                    "rows": [asdict(r) for r in rows],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
