"""Wave 1 kernel speed benchmarks: StatOxide (`--release`) vs SciPy / pyhdfe / statsmodels / sklearn.

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    uv run --project benches --no-sync python benches/bench_wave1_kernel.py

Workloads:
  1. 100k-element vectorized special functions (`norm_ppf`, `gammainc`, `betainc`, `owens_t`) vs SciPy
  2. 2-way HDFE demeaning (N = 50,000, 2,000 firms x 50 periods, 5 columns) vs `pyhdfe`
  3. Pentadiagonal HP-filter (N = 100,000, lambda = 1600) vs `statsmodels.hpfilter`
  4. Quantile Regression (N = 500, 5,000, 20,000, p = 10, tau = 0.5) via Portnoy-Koenker
     O(n p^2 + p^3) Schur-complement IPM vs `statsmodels.QuantReg`
  5. ElasticNet Coordinate Descent (N = 5,000, p = 50, lam = 0.05, alpha = 0.5) vs `sklearn`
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
import pyhdfe
import scipy
import scipy.special as sc
import sklearn
import statsmodels
from sklearn.linear_model import ElasticNet as SklearnElasticNet
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tsa.filters.hp_filter import hpfilter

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


def _median_ms(fn: Callable[[], Any], *, warmup: int = 2, repeats: int = 7) -> tuple[float, Any]:
    last: Any = None
    for _ in range(warmup):
        last = fn()
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times_ms)), last


def _hp_lower_bands(n: int, lam: float) -> list[np.ndarray]:
    d0 = np.full(n, 1.0 + 6.0 * lam, dtype=np.float64)
    d0[0] = 1.0 + lam
    d0[n - 1] = 1.0 + lam
    d0[1] = 1.0 + 5.0 * lam
    d0[n - 2] = 1.0 + 5.0 * lam

    d1 = np.full(n - 1, -4.0 * lam, dtype=np.float64)
    d1[0] = -2.0 * lam
    d1[n - 2] = -2.0 * lam

    d2 = np.full(n - 2, lam, dtype=np.float64)
    return [d0, d1, d2]


def bench_special_100k(rng: np.random.Generator) -> list[BenchRow]:
    n = 100_000
    rows: list[BenchRow] = []

    p = rng.uniform(1e-6, 1.0 - 1e-6, size=n)
    t_so, v_so = _median_ms(lambda: so.special.norm_ppf(p), warmup=3, repeats=9)
    t_or, v_or = _median_ms(lambda: sc.ndtri(p), warmup=3, repeats=9)
    rows.append(
        BenchRow(
            workload="special.norm_ppf (100k)",
            oracle_name="scipy.special.ndtri",
            statoxide_ms=t_so,
            oracle_ms=t_or,
            speedup=t_or / t_so,
            max_abs_diff=float(np.max(np.abs(v_so - v_or))),
        )
    )

    a_g = rng.uniform(0.5, 25.0, size=n)
    x_g = rng.uniform(0.1, 40.0, size=n)
    t_so, v_so = _median_ms(lambda: so.special.gammainc(a_g, x_g), warmup=2, repeats=7)
    t_or, v_or = _median_ms(lambda: sc.gammainc(a_g, x_g), warmup=2, repeats=7)
    rows.append(
        BenchRow(
            workload="special.gammainc (100k)",
            oracle_name="scipy.special.gammainc",
            statoxide_ms=t_so,
            oracle_ms=t_or,
            speedup=t_or / t_so,
            max_abs_diff=float(np.max(np.abs(v_so - v_or))),
        )
    )

    a_b = rng.uniform(0.5, 20.0, size=n)
    b_b = rng.uniform(0.5, 20.0, size=n)
    x_b = rng.uniform(0.01, 0.99, size=n)
    t_so, v_so = _median_ms(lambda: so.special.betainc(a_b, b_b, x_b), warmup=2, repeats=7)
    t_or, v_or = _median_ms(lambda: sc.betainc(a_b, b_b, x_b), warmup=2, repeats=7)
    rows.append(
        BenchRow(
            workload="special.betainc (100k)",
            oracle_name="scipy.special.betainc",
            statoxide_ms=t_so,
            oracle_ms=t_or,
            speedup=t_or / t_so,
            max_abs_diff=float(np.max(np.abs(v_so - v_or))),
        )
    )

    h_o = rng.uniform(-3.0, 3.0, size=n)
    a_o = rng.uniform(-3.0, 3.0, size=n)
    t_so, v_so = _median_ms(lambda: so.special.owens_t(h_o, a_o), warmup=2, repeats=7)
    t_or, v_or = _median_ms(lambda: sc.owens_t(h_o, a_o), warmup=2, repeats=7)
    rows.append(
        BenchRow(
            workload="special.owens_t (100k)",
            oracle_name="scipy.special.owens_t",
            statoxide_ms=t_so,
            oracle_ms=t_or,
            speedup=t_or / t_so,
            max_abs_diff=float(np.max(np.abs(v_so - v_or))),
        )
    )
    return rows


def bench_hdfe_2way(rng: np.random.Generator) -> list[BenchRow]:
    n, n_firms, n_periods, k = 50_000, 2_000, 50, 5
    firms = rng.integers(0, n_firms, size=n, dtype=np.int64)
    periods = rng.integers(0, n_periods, size=n, dtype=np.int64)
    ids = np.column_stack([firms, periods])
    x = rng.normal(size=(n, k))

    def run_so() -> dict[str, Any]:
        return so.linalg.hdfe_demean(x, [firms, periods], drop_singletons=True, tol=1e-10)

    def run_pyhdfe_e2e() -> np.ndarray:
        alg = pyhdfe.create(ids, drop_singletons=True, options={"tol": 1e-10})
        return alg.residualize(x)

    t_so, res_so = _median_ms(run_so, warmup=1, repeats=5)
    t_or_e2e, res_or = _median_ms(run_pyhdfe_e2e, warmup=1, repeats=5)

    # Also measure pyhdfe residualize-only (excluding graph/singleton setup)
    alg_cached = pyhdfe.create(ids, drop_singletons=True, options={"tol": 1e-10})
    t_or_res, _ = _median_ms(lambda: alg_cached.residualize(x), warmup=1, repeats=5)

    diff = float(np.max(np.abs(res_so["demeaned"] - res_or)))
    return [
        BenchRow(
            workload="linalg.hdfe_demean 2-way (50k x 5, 2000x50)",
            oracle_name="pyhdfe (create + residualize)",
            statoxide_ms=t_so,
            oracle_ms=t_or_e2e,
            speedup=t_or_e2e / t_so,
            max_abs_diff=diff,
            note=f"so iters={res_so['iterations']}, active={res_so['n_active']}",
        ),
        BenchRow(
            workload="linalg.hdfe_demean 2-way (vs cached pyhdfe)",
            oracle_name="pyhdfe (residualize only)",
            statoxide_ms=t_so,
            oracle_ms=t_or_res,
            speedup=t_or_res / t_so,
            max_abs_diff=diff,
            note="so includes full setup + singleton prune each call",
        ),
    ]


def bench_hp_filter_100k(rng: np.random.Generator) -> list[BenchRow]:
    n, lam = 100_000, 1600.0
    t = np.arange(n, dtype=np.float64)
    y = 0.001 * t + 2.0 * np.sin(2.0 * np.pi * t / 40.0) + rng.normal(0.0, 0.5, size=n)

    def run_so_e2e() -> np.ndarray:
        return so.linalg.solve_banded_spd(_hp_lower_bands(n, lam), y)

    bands_cached = _hp_lower_bands(n, lam)
    t_so_e2e, trend_so = _median_ms(run_so_e2e, warmup=2, repeats=7)
    t_so_solve, _ = _median_ms(
        lambda: so.linalg.solve_banded_spd(bands_cached, y), warmup=2, repeats=7
    )
    t_or, (_, trend_sm) = _median_ms(lambda: hpfilter(y, lamb=lam), warmup=2, repeats=7)

    diff = float(np.max(np.abs(trend_so - trend_sm)))
    return [
        BenchRow(
            workload="linalg.solve_banded_spd HP-filter (100k, e2e)",
            oracle_name="statsmodels.hpfilter",
            statoxide_ms=t_so_e2e,
            oracle_ms=t_or,
            speedup=t_or / t_so_e2e,
            max_abs_diff=diff,
            note="includes Python band construction",
        ),
        BenchRow(
            workload="linalg.solve_banded_spd HP-filter (100k, solve)",
            oracle_name="statsmodels.hpfilter",
            statoxide_ms=t_so_solve,
            oracle_ms=t_or,
            speedup=t_or / t_so_solve,
            max_abs_diff=diff,
            note="pre-built lower bands",
        ),
    ]


def bench_quantile_regression(rng: np.random.Generator) -> list[BenchRow]:
    rows: list[BenchRow] = []
    p = 10
    for n, repeats in ((500, 7), (5_000, 7), (20_000, 5)):
        x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
        beta_true = rng.normal(size=p)
        y = x @ beta_true + rng.standard_t(df=4, size=n)

        t_so, r_so = _median_ms(
            lambda x_=x, y_=y: so.optim.solve_quantile_lp(x_, y_, 0.5, tol=1e-8),
            warmup=2,
            repeats=repeats,
        )
        t_or, r_sm = _median_ms(
            lambda x_=x, y_=y: QuantReg(y_, x_).fit(q=0.5, p_tol=1e-8, max_iter=5000),
            warmup=2,
            repeats=repeats,
        )
        diff = float(np.max(np.abs(r_so["coef"] - r_sm.params)))
        rows.append(
            BenchRow(
                workload=f"optim.solve_quantile_lp (N={n:,}, p={p}, tau=0.5)",
                oracle_name="statsmodels.QuantReg (IRLS)",
                statoxide_ms=t_so,
                oracle_ms=t_or,
                speedup=t_or / t_so,
                max_abs_diff=diff,
                note=f"Portnoy-Koenker Schur IPM iters={r_so['iterations']}",
            )
        )
    return rows


def bench_elastic_net_5k(rng: np.random.Generator) -> list[BenchRow]:
    n, p = 5_000, 50
    x = rng.normal(size=(n, p))
    beta_true = np.zeros(p)
    beta_true[:10] = rng.normal(scale=2.0, size=10)
    y = 1.5 + x @ beta_true + rng.normal(0.0, 1.0, size=n)

    lam, alpha, tol = 0.05, 0.5, 1e-8

    def run_so() -> dict[str, Any]:
        return so.optim.solve_elastic_net_cd(
            x,
            y,
            lam=lam,
            alpha=alpha,
            standardize=False,
            fit_intercept=True,
            tol=tol,
            max_iter=50_000,
        )

    def run_sk() -> SklearnElasticNet:
        return SklearnElasticNet(
            alpha=lam,
            l1_ratio=alpha,
            fit_intercept=True,
            tol=tol,
            max_iter=50_000,
        ).fit(x, y)

    x_f = np.asfortranarray(x)
    t_so, r_so = _median_ms(run_so, warmup=2, repeats=7)
    t_or, r_sk = _median_ms(run_sk, warmup=2, repeats=7)
    t_so_f, r_so_f = _median_ms(
        lambda: so.optim.solve_elastic_net_cd(
            x_f,
            y,
            lam=lam,
            alpha=alpha,
            standardize=False,
            fit_intercept=True,
            tol=tol,
            max_iter=50_000,
        ),
        warmup=2,
        repeats=7,
    )
    t_or_f, r_sk_f = _median_ms(
        lambda: SklearnElasticNet(
            alpha=lam,
            l1_ratio=alpha,
            fit_intercept=True,
            tol=tol,
            max_iter=50_000,
        ).fit(x_f, y),
        warmup=2,
        repeats=7,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["coef"] - r_sk.coef_)),
            abs(r_so["intercept"] - float(r_sk.intercept_)),
        )
    )
    diff_f = float(
        max(
            np.max(np.abs(r_so_f["coef"] - r_sk_f.coef_)),
            abs(r_so_f["intercept"] - float(r_sk_f.intercept_)),
        )
    )
    return [
        BenchRow(
            workload="optim.solve_elastic_net_cd (5k x 50, C-order)",
            oracle_name="sklearn.ElasticNet (C-order)",
            statoxide_ms=t_so,
            oracle_ms=t_or,
            speedup=t_or / t_so,
            max_abs_diff=diff,
            note=f"so iters={r_so['iterations']}, sk iters={r_sk.n_iter_}",
        ),
        BenchRow(
            workload="optim.solve_elastic_net_cd (5k x 50, F-order)",
            oracle_name="sklearn.ElasticNet (F-order)",
            statoxide_ms=t_so_f,
            oracle_ms=t_or_f,
            speedup=t_or_f / t_so_f,
            max_abs_diff=diff_f,
            note=f"so iters={r_so_f['iterations']}, sk iters={r_sk_f.n_iter_}",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1 StatOxide vs mature-ecosystem benchmarks.")
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    rng = np.random.default_rng(202604)
    rows: list[BenchRow] = []
    rows.extend(bench_special_100k(rng))
    rows.extend(bench_hdfe_2way(rng))
    rows.extend(bench_hp_filter_100k(rng))
    rows.extend(bench_quantile_regression(rng))
    rows.extend(bench_elastic_net_5k(rng))

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "pyhdfe": pyhdfe.__version__,
        "sklearn": sklearn.__version__,
    }

    if args.json:
        print(json.dumps({"meta": meta, "results": [asdict(r) for r in rows]}, indent=2))
        return

    print("Wave 1 Kernel Benchmark Suite (release build)")
    print(
        f"statoxide={meta['statoxide']} | scipy={meta['scipy']} | "
        f"pyhdfe={meta['pyhdfe']} | statsmodels={meta['statsmodels']} | "
        f"sklearn={meta['sklearn']} | Python {meta['python']} ({meta['machine']})"
    )
    print()
    header = (
        f"| {'Workload':<48} | {'Oracle':<30} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = (
        f"| {'-' * 48} | {'-' * 30} | {'-' * 14}:| "
        f"{'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    )
    print(header)
    print(sep)
    for r in rows:
        so_s = f"{r.statoxide_ms:14.3f}" if np.isfinite(r.statoxide_ms) else f"{'SKIPPED':>14}"
        sp_s = f"{r.speedup:7.2f}x" if np.isfinite(r.speedup) else f"{'N/A':>8}"
        df_s = f"{r.max_abs_diff:10.2e}" if np.isfinite(r.max_abs_diff) else f"{'N/A':>10}"
        print(
            f"| {r.workload:<48} | {r.oracle_name:<30} | {so_s} | "
            f"{r.oracle_ms:11.3f} | {sp_s} | {df_s} | {r.note} |"
        )


if __name__ == "__main__":
    main()
