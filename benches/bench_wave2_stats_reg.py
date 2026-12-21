"""Wave 2 stats & regression speed benchmarks: StatOxide (`--release`) vs SciPy / statsmodels / sklearn.

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    uv run --project benches --no-sync python benches/bench_wave2_stats_reg.py

Workloads:
  1. `kendall_tau` (N = 100,000) vs `scipy.stats.kendalltau`
  2. `mann_whitney_u` (N = 100,000 total: 50k vs 50k) vs `scipy.stats.mannwhitneyu`
  3. `kde1d_eval` FFT (N = 100,000, M = 512 grid) vs `scipy.stats.gaussian_kde`
  4. `fit_ols` + `HC3` and 2-way cluster (N = 50,000, p = 20) vs `statsmodels.OLS`
  5. `fit_glm` Binomial Logit (N = 50,000, p = 15) vs `statsmodels.GLM`
  6. `fit_lmm` REML (N = 10,000, 200 groups, random intercept) vs `statsmodels.MixedLM`
  7. `lowess` (N = 5,000, frac = 0.2, iters = 3) vs `statsmodels.nonparametric.lowess`
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm
from scipy import stats as sp_stats
from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess
from statsmodels.regression.mixed_linear_model import MixedLM

import statoxide as so


@dataclass
class BenchRow:
    workload: str
    oracle_name: str
    statoxide_ms: float
    oracle_ms: float
    speedup: float
    max_abs_diff: float
    note: str = ""


def _median_ms(fn: Callable[[], Any], *, warmup: int = 1, repeats: int = 5) -> tuple[float, Any]:
    last: Any = None
    for _ in range(warmup):
        last = fn()
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times_ms)), last


def bench_kendall_tau_100k(rng: np.random.Generator) -> BenchRow:
    n = 100_000
    x = rng.normal(size=n)
    y = 0.4 * x + rng.normal(size=n)

    t_so, r_so = _median_ms(
        lambda: so.stats.kendall_tau(x, y, variant="b", alternative="two-sided"),
        warmup=1,
        repeats=5,
    )
    t_or, r_sp = _median_ms(
        lambda: sp_stats.kendalltau(x, y, variant="b", alternative="two-sided"),
        warmup=1,
        repeats=5,
    )
    diff = max(
        abs(r_so["statistic"] - float(r_sp.statistic)),
        abs(r_so["p_value"] - float(r_sp.pvalue)),
    )
    return BenchRow(
        workload="stats.kendall_tau (N=100,000)",
        oracle_name="scipy.stats.kendalltau",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=float(diff),
        note="Knight O(n log n) merge-sort inversions",
    )


def bench_mann_whitney_100k(rng: np.random.Generator) -> BenchRow:
    n_half = 50_000
    x = rng.normal(0.0, 1.0, size=n_half)
    y = rng.normal(0.05, 1.0, size=n_half)

    t_so, r_so = _median_ms(
        lambda: so.stats.mann_whitney_u(x, y, alternative="two-sided", continuity=True),
        warmup=2,
        repeats=7,
    )
    t_or, r_sp = _median_ms(
        lambda: sp_stats.mannwhitneyu(
            x, y, alternative="two-sided", use_continuity=True, method="asymptotic"
        ),
        warmup=2,
        repeats=7,
    )
    diff = max(
        abs(r_so["statistic"] - float(r_sp.statistic)),
        abs(r_so["p_value"] - float(r_sp.pvalue)),
    )
    return BenchRow(
        workload="stats.mann_whitney_u (N=100,000: 50k+50k)",
        oracle_name="scipy.stats.mannwhitneyu",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=float(diff),
        note="pooled tie-aware ranking + asymptotic",
    )


def bench_kde1d_fft_100k(rng: np.random.Generator) -> BenchRow:
    n = 100_000
    x = np.concatenate([rng.normal(-1.5, 0.8, size=n // 2), rng.normal(2.0, 1.2, size=n // 2)])
    lo, hi, m = -5.0, 6.0, 512
    grid = np.linspace(lo, hi, m)

    t_so, r_so = _median_ms(
        lambda: so.stats.kde1d_eval(
            x, kernel="gaussian", bw="scott", method="fft", grid_min=lo, grid_max=hi, n_grid=m
        ),
        warmup=2,
        repeats=7,
    )
    t_or, r_sp = _median_ms(
        lambda: sp_stats.gaussian_kde(x, bw_method="scott")(grid),
        warmup=1,
        repeats=3,
    )
    diff = float(np.max(np.abs(r_so["density"] - r_sp)))
    return BenchRow(
        workload="stats.kde1d_eval FFT (N=100,000, M=512)",
        oracle_name="scipy.stats.gaussian_kde",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note="O(N + M log M) FFT vs O(N*M) direct",
    )


def bench_ols_50k(rng: np.random.Generator) -> list[BenchRow]:
    n, p = 50_000, 20
    X = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    beta_true = rng.normal(size=p)
    y = X @ beta_true + rng.normal(scale=1.5, size=n)
    cl1 = rng.integers(0, 250, size=n, dtype=np.int64)
    cl2 = rng.integers(0, 50, size=n, dtype=np.int64)
    cl_mat = np.column_stack([cl1, cl2])

    t_so_hc3, r_so_hc3 = _median_ms(
        lambda: so.reg.fit_ols(X, y, vcov_kind="hc3"),
        warmup=1,
        repeats=5,
    )
    t_or_hc3, r_sm_hc3 = _median_ms(
        lambda: sm.OLS(y, X).fit(cov_type="HC3"),
        warmup=1,
        repeats=5,
    )
    diff_hc3 = float(
        max(
            np.max(np.abs(r_so_hc3["coefficients"] - r_sm_hc3.params)),
            np.max(np.abs(r_so_hc3["std_errors"] - r_sm_hc3.bse)),
        )
    )

    t_so_cl2, r_so_cl2 = _median_ms(
        lambda: so.reg.fit_ols(X, y, vcov_kind="clustered", clusters=[cl1, cl2], clip_psd=False),
        warmup=1,
        repeats=5,
    )
    t_or_cl2, r_sm_cl2 = _median_ms(
        lambda: sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl_mat}),
        warmup=1,
        repeats=5,
    )
    diff_cl2 = float(
        max(
            np.max(np.abs(r_so_cl2["coefficients"] - r_sm_cl2.params)),
            np.max(np.abs(r_so_cl2["std_errors"] - r_sm_cl2.bse)),
        )
    )

    return [
        BenchRow(
            workload="reg.fit_ols + HC3 (N=50,000, p=20)",
            oracle_name="statsmodels.OLS (HC3)",
            statoxide_ms=t_so_hc3,
            oracle_ms=t_or_hc3,
            speedup=t_or_hc3 / t_so_hc3,
            max_abs_diff=diff_hc3,
            note="ColPivQR + leverage HC3 + VIF + Cook",
        ),
        BenchRow(
            workload="reg.fit_ols + 2-way cluster (N=50,000, p=20)",
            oracle_name="statsmodels.OLS (2-way CL)",
            statoxide_ms=t_so_cl2,
            oracle_ms=t_or_cl2,
            speedup=t_or_cl2 / t_so_cl2,
            max_abs_diff=diff_cl2,
            note="250x50 CGM inclusion-exclusion",
        ),
    ]


def bench_glm_logit_50k(rng: np.random.Generator) -> BenchRow:
    n, p = 50_000, 15
    X = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    beta_true = rng.normal(scale=0.35, size=p)
    eta = X @ beta_true
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_glm(X, y, family="binomial", link="logit", compute_ame=False),
        warmup=1,
        repeats=5,
    )
    t_or, r_sm = _median_ms(
        lambda: sm.GLM(y, X, family=sm.families.Binomial()).fit(),
        warmup=1,
        repeats=5,
    )
    diff = float(np.max(np.abs(r_so["coefficients"] - r_sm.params)))
    return BenchRow(
        workload="reg.fit_glm Binomial Logit (N=50,000, p=15)",
        oracle_name="statsmodels.GLM (Binomial)",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note=f"QR step-halving IRLS iters={r_so['iterations']}",
    )


def bench_lmm_reml_10k(rng: np.random.Generator) -> BenchRow:
    n_groups, m = 200, 50
    n = n_groups * m
    groups = np.repeat(np.arange(n_groups, dtype=np.int64), m)
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 4))])
    Z = np.ones((n, 1))
    b0 = rng.normal(scale=1.1, size=n_groups)
    beta_true = np.array([1.0, 2.0, -1.5, 0.7, -0.4])
    y = X @ beta_true + b0[groups] + rng.normal(scale=0.8, size=n)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_lmm(X, y, Z, groups, reml=True),
        warmup=1,
        repeats=5,
    )
    t_or, r_sm = _median_ms(
        lambda: MixedLM(y, X, groups=groups).fit(reml=True, method="powell"),
        warmup=1,
        repeats=5,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["beta"] - r_sm.fe_params)),
            abs(r_so["sigma2"] - float(r_sm.scale)),
        )
    )
    return BenchRow(
        workload="reg.fit_lmm REML (N=10,000, 200 grps, RI)",
        oracle_name="statsmodels.MixedLM (REML)",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note="Bates profiled Cholesky REML",
    )


def bench_lowess_5k(rng: np.random.Generator) -> list[BenchRow]:
    n = 5_000
    x = np.linspace(0.0, 4.0 * np.pi, n)
    y = np.sin(x) + 0.3 * np.cos(2.0 * x) + rng.normal(scale=0.2, size=n)

    t_so, r_so = _median_ms(
        lambda: so.reg.lowess(x, y, frac=0.2, iters=3, degree=1),
        warmup=1,
        repeats=5,
    )
    t_or_exact, r_sm_exact = _median_ms(
        lambda: sm_lowess(y, x, frac=0.2, it=3, delta=0.0, return_sorted=False),
        warmup=1,
        repeats=3,
    )
    diff = float(np.max(np.abs(r_so["fitted"] - r_sm_exact)))
    return [
        BenchRow(
            workload="reg.lowess (N=5,000, frac=0.2, it=3, exact)",
            oracle_name="statsmodels.lowess (delta=0)",
            statoxide_ms=t_so,
            oracle_ms=t_or_exact,
            speedup=t_or_exact / t_so,
            max_abs_diff=diff,
            note="exact every-point local linear smooth",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 2 StatOxide vs mature-ecosystem benchmarks.")
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    rng = np.random.default_rng(202604)
    rows: list[BenchRow] = [
        bench_kendall_tau_100k(rng),
        bench_mann_whitney_100k(rng),
        bench_kde1d_fft_100k(rng),
        *bench_ols_50k(rng),
        bench_glm_logit_50k(rng),
        bench_lmm_reml_10k(rng),
        *bench_lowess_5k(rng),
    ]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "sklearn": sklearn.__version__,
    }

    if args.json:
        print(json.dumps({"meta": meta, "results": [asdict(r) for r in rows]}, indent=2))
        return

    print("Wave 2 Stats & Regression Benchmark Suite (release build)")
    print(
        f"statoxide={meta['statoxide']} | scipy={meta['scipy']} | "
        f"statsmodels={meta['statsmodels']} | sklearn={meta['sklearn']} | "
        f"Python {meta['python']} ({meta['machine']})"
    )
    print()
    header = (
        f"| {'Workload':<46} | {'Oracle':<28} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = (
        f"| {'-' * 46} | {'-' * 28} | {'-' * 14}:| "
        f"{'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    )
    print(header)
    print(sep)
    for r in rows:
        print(
            f"| {r.workload:<46} | {r.oracle_name:<28} | {r.statoxide_ms:14.3f} | "
            f"{r.oracle_ms:11.3f} | {r.speedup:7.2f}x | {r.max_abs_diff:10.2e} | {r.note} |"
        )


if __name__ == "__main__":
    main()
