"""Wave 3 panel & time-series speed benchmarks: StatOxide (`--release`) vs linearmodels / statsmodels / arch.

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    uv run --project benches --no-sync python benches/bench_wave3_panel_tsa.py

Workloads:
  1. `panel.fit_fe_ols` 2-way FE + 2-way cluster (N = 50,000: 2,000 entities x 25 periods, 10 regressors) vs `linearmodels.PanelOLS`
  2. `panel.fit_iv` 2SLS + clustered SEs (N = 50,000, p = 10, l = 4) vs `linearmodels.IV2SLS`
  3. `tsa.fit_garch` GARCH(1,1)-t (T = 5,000) vs `arch.arch_model`
  4. `tsa.fit_arima` ARMA(2,1) Kalman MLE (T = 2,000) vs `statsmodels.SARIMAX`
  5. `tsa.fit_var` VAR(4) (T = 5,000, K = 5) + OIRF vs `statsmodels.VAR`
  6. `tsa.stl_decompose` (T = 10,000, period = 12) vs `statsmodels.STL`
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

import arch
import linearmodels
import numpy as np
import pandas as pd
import statsmodels
from arch import arch_model
from linearmodels.iv import IV2SLS
from linearmodels.panel import PanelOLS
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.vector_ar.var_model import VAR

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


def bench_fe_ols_50k(rng: np.random.Generator) -> BenchRow:
    n_ent, n_t, p = 2_000, 25, 10
    n = n_ent * n_t
    ent = np.repeat(np.arange(n_ent), n_t)
    tim = np.tile(np.arange(n_t), n_ent)
    alpha_i = rng.normal(0.0, 2.0, size=n_ent)[ent]
    gamma_t = rng.normal(0.0, 1.5, size=n_t)[tim]
    X = rng.normal(size=(n, p))
    X[:, 0] += 0.3 * alpha_i
    beta_true = np.linspace(0.5, 2.0, p)
    y = X @ beta_true + alpha_i + gamma_t + rng.normal(0.0, 1.0, size=n)

    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(X, columns=cols)
    df["y"] = y
    df["ent"] = ent
    df["tim"] = tim
    df = df.set_index(["ent", "tim"])

    t_so, r_so = _median_ms(
        lambda: so.panel.fit_fe_ols(
            y,
            X,
            [ent, tim],
            vcov="clustered",
            clusters=[ent, tim],
            nested_fe_dof_adjust=False,
        ),
        warmup=1,
        repeats=5,
    )
    t_or, r_lm = _median_ms(
        lambda: PanelOLS(df["y"], df[cols], entity_effects=True, time_effects=True).fit(
            cov_type="clustered",
            cluster_entity=True,
            cluster_time=True,
            group_debias=True,
            debiased=True,
        ),
        warmup=1,
        repeats=5,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_lm.params.values)),
            np.max(np.abs(r_so["std_errors"] - r_lm.std_errors.values)),
        )
    )
    return BenchRow(
        workload="panel.fit_fe_ols 2-way FE+2-way CL (N=50k,p=10)",
        oracle_name="linearmodels.PanelOLS",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note="2,000x25 panel, HDFE CG + CGM 2-way cluster",
    )


def bench_iv_2sls_50k(rng: np.random.Generator) -> BenchRow:
    n, k_exog, _k_endog, l_excl = 50_000, 9, 1, 4
    clusters = np.repeat(np.arange(500), n // 500)
    exog = np.column_stack([np.ones(n), rng.normal(size=(n, k_exog - 1))])
    z_excl = rng.normal(size=(n, l_excl))
    eps = rng.normal(size=n)
    endog = (z_excl @ np.array([0.7, -0.5, 0.4, 0.3]) + 0.5 * eps + rng.normal(0.0, 0.8, size=n))[:, None]
    y = exog @ np.linspace(0.5, 1.5, k_exog) + 2.0 * endog[:, 0] + eps

    t_so, r_so = _median_ms(
        lambda: so.panel.fit_iv(
            y,
            endog,
            z_excl,
            exog,
            estimator="2sls",
            vcov="clustered",
            clusters=clusters,
            small_sample=True,
        ),
        warmup=1,
        repeats=5,
    )
    t_or, r_lm = _median_ms(
        lambda: IV2SLS(y, exog, endog, z_excl).fit(
            cov_type="clustered", clusters=clusters, debiased=True
        ),
        warmup=1,
        repeats=5,
    )
    diff = float(np.max(np.abs(r_so["coefficients"] - r_lm.params.values)))
    return BenchRow(
        workload="panel.fit_iv 2SLS+cluster (N=50k,p=10,l=4)",
        oracle_name="linearmodels.IV2SLS",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note="500 clusters, full weak-IV/Sargan/WH diags",
    )


def bench_garch_t_5k(rng: np.random.Generator) -> BenchRow:
    t_len = 5_000
    h = np.zeros(t_len)
    eps = np.zeros(t_len)
    h[0] = 1.0
    for t in range(t_len):
        if t > 0:
            h[t] = 0.04 + 0.09 * eps[t - 1] ** 2 + 0.87 * h[t - 1]
        eps[t] = np.sqrt(h[t]) * (rng.standard_t(7.0) / np.sqrt(7.0 / 5.0))
    ret = 0.03 + eps

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_garch(ret, mean="constant", vol="garch", p=1, q=1, dist="student_t"),
        warmup=1,
        repeats=5,
    )
    t_or, r_ar = _median_ms(
        lambda: arch_model(ret, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off"),
        warmup=1,
        repeats=5,
    )
    diff = float(np.max(np.abs(r_so["params"] - r_ar.params.values)))
    return BenchRow(
        workload="tsa.fit_garch GARCH(1,1)-t (T=5,000)",
        oracle_name="arch.arch_model",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note="Student-t MLE + Bollerslev-Wooldridge QML SE",
    )


def bench_arima_21_2k(rng: np.random.Generator) -> BenchRow:
    t_len = 2_000
    eps = rng.normal(0.0, 1.0, size=t_len)
    y = np.zeros(t_len)
    for t in range(2, t_len):
        y[t] = 0.7 * y[t - 1] - 0.25 * y[t - 2] + eps[t] + 0.45 * eps[t - 1]

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_arima(y, order=(2, 0, 1), include_constant=False),
        warmup=1,
        repeats=3,
    )
    t_or, r_sm = _median_ms(
        lambda: SARIMAX(y, order=(2, 0, 1), trend="n").fit(disp=False),
        warmup=1,
        repeats=3,
    )
    diff = float(abs(r_so["log_likelihood"] - r_sm.llf))
    return BenchRow(
        workload="tsa.fit_arima ARMA(2,1) Kalman MLE (T=2,000)",
        oracle_name="statsmodels.SARIMAX",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note="exact state-space Kalman MLE (llf diff)",
    )


def bench_var4_5k(rng: np.random.Generator) -> BenchRow:
    t_len, k = 5_000, 5
    a1 = 0.35 * np.eye(k) + 0.04 * np.ones((k, k))
    a2 = -0.10 * np.eye(k)
    y = np.zeros((t_len, k))
    cov = 0.8 * np.eye(k) + 0.2 * np.ones((k, k))
    chol = np.linalg.cholesky(cov)
    shocks = rng.normal(size=(t_len, k)) @ chol.T
    for t in range(2, t_len):
        y[t] = a1 @ y[t - 1] + a2 @ y[t - 2] + shocks[t]

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_var(y, lags=4, trend="c", irf_steps=12),
        warmup=1,
        repeats=5,
    )

    def _run_sm_var() -> Any:
        fit = VAR(y).fit(4, trend="c")
        return fit, fit.irf(12).orth_irfs

    t_or, (r_sm, sm_oirf) = _median_ms(_run_sm_var, warmup=1, repeats=5)
    diff = float(
        max(
            np.max(np.abs(r_so["coefs_ar"] - r_sm.coefs)),
            np.max(np.abs(r_so["oirf"]["responses"] - sm_oirf)),
        )
    )
    return BenchRow(
        workload="tsa.fit_var VAR(4)+OIRF (T=5,000,K=5)",
        oracle_name="statsmodels.VAR",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note="OLS + companion stability + 12-step OIRF",
    )


def bench_stl_10k(rng: np.random.Generator) -> BenchRow:
    t_len = 10_000
    t_idx = np.arange(t_len, dtype=float)
    y = 10.0 + 0.005 * t_idx + 2.5 * np.sin(2.0 * np.pi * t_idx / 12.0) + rng.normal(0.0, 0.4, size=t_len)

    t_so, r_so = _median_ms(
        lambda: so.tsa.stl_decompose(y, period=12, seasonal=7, robust=False),
        warmup=1,
        repeats=5,
    )
    t_or, r_sm = _median_ms(
        lambda: STL(y, period=12, seasonal=7, robust=False).fit(),
        warmup=1,
        repeats=5,
    )
    diff = float(np.max(np.abs(r_so["trend"] - r_sm.trend)))
    return BenchRow(
        workload="tsa.stl_decompose (T=10,000, period=12)",
        oracle_name="statsmodels.STL",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=diff,
        note="exact Cleveland STL (non-robust)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 StatOxide vs mature-ecosystem benchmarks.")
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    rng = np.random.default_rng(202605)
    rows: list[BenchRow] = [
        bench_fe_ols_50k(rng),
        bench_iv_2sls_50k(rng),
        bench_garch_t_5k(rng),
        bench_arima_21_2k(rng),
        bench_var4_5k(rng),
        bench_stl_10k(rng),
    ]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "linearmodels": linearmodels.__version__,
        "statsmodels": statsmodels.__version__,
        "arch": arch.__version__,
    }

    if args.json:
        print(json.dumps({"meta": meta, "results": [asdict(r) for r in rows]}, indent=2))
        return

    print("Wave 3 Panel & Time-Series Benchmark Suite (release build)")
    print(
        f"statoxide={meta['statoxide']} | linearmodels={meta['linearmodels']} | "
        f"statsmodels={meta['statsmodels']} | arch={meta['arch']} | "
        f"Python {meta['python']} ({meta['machine']})"
    )
    print()
    header = (
        f"| {'Workload':<47} | {'Oracle':<22} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = (
        f"| {'-' * 47} | {'-' * 22} | {'-' * 14}:| "
        f"{'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    )
    print(header)
    print(sep)
    for r in rows:
        print(
            f"| {r.workload:<47} | {r.oracle_name:<22} | {r.statoxide_ms:14.3f} | "
            f"{r.oracle_ms:11.3f} | {r.speedup:7.2f}x | {r.max_abs_diff:10.2e} | {r.note} |"
        )


if __name__ == "__main__":
    main()
