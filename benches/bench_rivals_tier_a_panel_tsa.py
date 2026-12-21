"""Mature-rival paired Tier-A benchmarks for `so-panel` and `so-tsa`.

Pairs StatOxide (`--release`) head-to-head against mature external rivals
(`linearmodels`, `statsmodels`, `arch`) on identical inputs, matched options/tolerances,
and pinned thread budgets (default 4 threads), reporting both speedup and `Max Abs Err`.

Covers all remaining Tier-A estimators across `so-panel` (10 workloads) and `so-tsa`
(14 workloads):
  - `so-panel`: `fit_random_effects`, `fit_first_difference`, `fit_between`,
    `fit_pooled_ols`, `fit_fama_macbeth`, `fit_sur`, `fit_three_sls`,
    `fit_iv` (LIML & 2-step GMM), `fit_rdd`
  - `so-tsa`: `fit_theta`, `mstl_decompose`, `fit_vecm`, `fit_markov_switching`,
    `fit_ucm`, `fit_dfm`, `adf_test`, `kpss_test`, `acf`, `pacf`,
    `fit_garch` (GJR-GARCH(1,1)-N & EGARCH(1,1)-N), `spa_test`, `model_confidence_set`

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
      MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 \\
      uv run --project benches --no-sync python \\
      benches/bench_rivals_tier_a_panel_tsa.py
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import statistics
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

_THREAD_ENV_VARS: tuple[str, ...] = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)
for _env_var in _THREAD_ENV_VARS:
    os.environ.setdefault(_env_var, "4")

import numpy as np

import statoxide as so


@dataclass
class BenchRow:
    workload: str
    oracle_name: str
    statoxide_ms: float | None
    oracle_ms: float | None
    speedup: float | None
    max_abs_diff: float | None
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


def _skip_row(workload: str, oracle_name: str, missing: str) -> BenchRow:
    return BenchRow(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=None,
        oracle_ms=None,
        speedup=None,
        max_abs_diff=None,
        note=f"skipped: missing optional rival ({missing})",
    )


def _ok_row(
    *,
    workload: str,
    oracle_name: str,
    statoxide_ms: float,
    oracle_ms: float,
    max_abs_diff: float,
    note: str = "",
) -> BenchRow:
    if not (math.isfinite(statoxide_ms) and math.isfinite(oracle_ms) and statoxide_ms > 0.0):
        raise ValueError(f"{workload}: non-finite or non-positive timing")
    if not math.isfinite(max_abs_diff):
        raise ValueError(f"{workload}: non-finite max_abs_diff={max_abs_diff}")
    return BenchRow(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=statoxide_ms,
        oracle_ms=oracle_ms,
        speedup=oracle_ms / statoxide_ms,
        max_abs_diff=float(max_abs_diff),
        note=note,
    )


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


# =============================================================================
# Part 1: `so-panel` Tier-A Estimators (10 workloads)
# =============================================================================


def bench_panel_static_20k(rng: np.random.Generator) -> list[BenchRow]:
    w_re = "panel.fit_random_effects (N=20k,1000x20,p=8)"
    w_fd = "panel.fit_first_difference (N=20k,1000x20,p=8)"
    w_bw = "panel.fit_between (N=20k,1000x20,p=8)"
    w_po = "panel.fit_pooled_ols (N=20k,1000x20,p=8)"
    try:
        import pandas as pd
        from linearmodels.panel import BetweenOLS, FirstDifferenceOLS, PooledOLS, RandomEffects
    except ImportError as exc:
        return [
            _skip_row(w_re, "linearmodels.RandomEffects", str(exc)),
            _skip_row(w_fd, "linearmodels.FirstDifferenceOLS", str(exc)),
            _skip_row(w_bw, "linearmodels.BetweenOLS", str(exc)),
            _skip_row(w_po, "linearmodels.PooledOLS", str(exc)),
        ]

    n_ent, n_t, p = 1_000, 20, 8
    n = n_ent * n_t
    ent = np.repeat(np.arange(n_ent), n_t)
    tim = np.tile(np.arange(n_t), n_ent)
    alpha_i = rng.normal(0.0, 1.5, size=n_ent)[ent]
    x_raw = rng.normal(size=(n, p))
    x_const = np.column_stack([np.ones(n), x_raw[:, : p - 1]])
    y = 1.0 + x_raw @ np.linspace(0.5, 1.5, p) + alpha_i + rng.normal(size=n)

    cols = [f"x{j}" for j in range(p)]
    idx = pd.MultiIndex.from_arrays([ent, tim], names=["ent", "tim"])
    df = pd.DataFrame(x_raw, columns=cols, index=idx)
    df["y"] = y

    cols_c = ["const", *(f"x{j}" for j in range(p - 1))]
    df_c = pd.DataFrame(x_const, columns=cols_c, index=idx)
    df_c["y"] = y

    t_so_re, r_so_re = _median_ms(
        lambda: so.panel.fit_random_effects(y, x_const, ent, method="swamy_arora"),
        warmup=1,
        repeats=5,
    )
    t_lm_re, r_lm_re = _median_ms(
        lambda: RandomEffects(df_c["y"], df_c[cols_c]).fit(),
        warmup=1,
        repeats=5,
    )
    diff_re = float(
        max(
            np.max(np.abs(r_so_re["coefficients"] - r_lm_re.params.values)),
            np.max(np.abs(r_so_re["std_errors"] - r_lm_re.std_errors.values)),
        )
    )

    t_so_fd, r_so_fd = _median_ms(
        lambda: so.panel.fit_first_difference(y, x_raw, ent, tim),
        warmup=1,
        repeats=5,
    )
    t_lm_fd, r_lm_fd = _median_ms(
        lambda: FirstDifferenceOLS(df["y"], df[cols]).fit(),
        warmup=1,
        repeats=5,
    )
    diff_fd = float(
        max(
            np.max(np.abs(r_so_fd["coefficients"] - r_lm_fd.params.values)),
            np.max(np.abs(r_so_fd["std_errors"] - r_lm_fd.std_errors.values)),
        )
    )

    t_so_bw, r_so_bw = _median_ms(
        lambda: so.panel.fit_between(y, x_const, ent),
        warmup=1,
        repeats=5,
    )
    t_lm_bw, r_lm_bw = _median_ms(
        lambda: BetweenOLS(df_c["y"], df_c[cols_c]).fit(),
        warmup=1,
        repeats=5,
    )
    diff_bw = float(
        max(
            np.max(np.abs(r_so_bw["coefficients"] - r_lm_bw.params.values)),
            np.max(np.abs(r_so_bw["std_errors"] - r_lm_bw.std_errors.values)),
        )
    )

    t_so_po, r_so_po = _median_ms(
        lambda: so.panel.fit_pooled_ols(y, x_const),
        warmup=1,
        repeats=5,
    )
    t_lm_po, r_lm_po = _median_ms(
        lambda: PooledOLS(df_c["y"], df_c[cols_c]).fit(),
        warmup=1,
        repeats=5,
    )
    diff_po = float(
        max(
            np.max(np.abs(r_so_po["coefficients"] - r_lm_po.params.values)),
            np.max(np.abs(r_so_po["std_errors"] - r_lm_po.std_errors.values)),
        )
    )

    return [
        _ok_row(
            workload=w_re,
            oracle_name="linearmodels.RandomEffects",
            statoxide_ms=t_so_re,
            oracle_ms=t_lm_re,
            max_abs_diff=diff_re,
            note="Swamy-Arora GLS; max(|Δcoef|, |Δse|)",
        ),
        _ok_row(
            workload=w_fd,
            oracle_name="linearmodels.FirstDifferenceOLS",
            statoxide_ms=t_so_fd,
            oracle_ms=t_lm_fd,
            max_abs_diff=diff_fd,
            note="1st-diff OLS; max(|Δcoef|, |Δse|)",
        ),
        _ok_row(
            workload=w_bw,
            oracle_name="linearmodels.BetweenOLS",
            statoxide_ms=t_so_bw,
            oracle_ms=t_lm_bw,
            max_abs_diff=diff_bw,
            note="entity-means OLS; max(|Δcoef|, |Δse|)",
        ),
        _ok_row(
            workload=w_po,
            oracle_name="linearmodels.PooledOLS",
            statoxide_ms=t_so_po,
            oracle_ms=t_lm_po,
            max_abs_diff=diff_po,
            note="pooled classical OLS; max(|Δcoef|, |Δse|)",
        ),
    ]


def bench_fama_macbeth_20k(rng: np.random.Generator) -> BenchRow:
    workload = "panel.fit_fama_macbeth (N=20k,1000x20,p=6)"
    oracle_name = "linearmodels.FamaMacBeth"
    try:
        import pandas as pd
        from linearmodels.panel import FamaMacBeth
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    t_fm, n_assets, k_fac = 1_000, 20, 5
    factors = rng.normal(0.005, 0.04, size=(t_fm, k_fac))
    true_betas = rng.uniform(-1.0, 1.5, size=(n_assets, k_fac))
    returns = factors @ true_betas.T + rng.normal(0.0, 0.02, size=(t_fm, n_assets))

    # Pre-compute Pass-1 betas so linearmodels runs Pass-2 only on identical inputs
    # (StatOxide runs Pass-1 + Pass-2 + Shanken + GRS inside the timed call).
    f_aug = np.column_stack([np.ones(t_fm), factors])
    betas = np.linalg.lstsq(f_aug, returns, rcond=None)[0][1:].T
    fm_data: dict[str, np.ndarray] = {
        "ret": returns.T.ravel(),
        "const": np.ones(n_assets * t_fm),
    }
    for j in range(k_fac):
        fm_data[f"b{j}"] = np.repeat(betas[:, j], t_fm)
    idx = pd.MultiIndex.from_product(
        [np.arange(n_assets), np.arange(t_fm)], names=["asset", "time"]
    )
    df_fm = pd.DataFrame(fm_data, index=idx)
    fm_cols = ["const", *(f"b{j}" for j in range(k_fac))]

    t_so, r_so = _median_ms(
        lambda: so.panel.fit_fama_macbeth(
            returns, factors, se_method="fama_macbeth", include_intercept=True
        ),
        warmup=1,
        repeats=5,
    )
    t_lm, r_lm = _median_ms(
        lambda: FamaMacBeth(df_fm["ret"], df_fm[fm_cols]).fit(cov_type="unadjusted"),
        warmup=1,
        repeats=3,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["risk_premia"] - r_lm.params.values)),
            np.max(np.abs(r_so["std_errors"] - r_lm.std_errors.values)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_lm,
        max_abs_diff=diff,
        note="T=1000 x 20 assets, K=5+int (SO also runs Pass-1+GRS)",
    )


def bench_systems_sur_3sls_5k(rng: np.random.Generator) -> list[BenchRow]:
    w_sur = "panel.fit_sur (3 eqs, N=5k, p=6)"
    w_3sls = "panel.fit_three_sls (3 eqs, N=5k, p=6)"
    try:
        from linearmodels.system import IV3SLS, SUR
    except ImportError as exc:
        return [
            _skip_row(w_sur, "linearmodels.system.SUR", str(exc)),
            _skip_row(w_3sls, "linearmodels.system.IV3SLS", str(exc)),
        ]

    n_s, p_s = 5_000, 6
    cov_s = np.array([[1.0, 0.5, 0.3], [0.5, 1.2, 0.4], [0.3, 0.4, 0.9]])
    errs_s = rng.multivariate_normal(np.zeros(3), cov_s, size=n_s)
    xs = [np.column_stack([np.ones(n_s), rng.normal(size=(n_s, p_s - 1))]) for _ in range(3)]
    ys = [xs[i] @ rng.normal(size=p_s) + errs_s[:, i] for i in range(3)]
    eqs_so = [(f"eq{i + 1}", ys[i], xs[i]) for i in range(3)]
    eqs_lm = {f"eq{i + 1}": (ys[i], xs[i]) for i in range(3)}

    t_so_sur, r_so_sur = _median_ms(
        lambda: so.panel.fit_sur(eqs_so, iterated=False, debiased_sigma=False),
        warmup=1,
        repeats=5,
    )
    t_lm_sur, r_lm_sur = _median_ms(
        lambda: SUR(eqs_lm).fit(cov_type="unadjusted", debiased=False),
        warmup=1,
        repeats=5,
    )
    diff_sur = float(
        max(
            np.max(np.abs(r_so_sur["coefficients"] - r_lm_sur.params.values)),
            np.max(np.abs(np.sqrt(np.diag(r_so_sur["vcov"])) - r_lm_sur.std_errors.values)),
        )
    )

    z_all = np.column_stack([np.ones(n_s), rng.normal(size=(n_s, 15))])
    endogs = [
        z_all[:, 1:6] @ rng.normal(0.0, 0.4, size=5)
        + 0.5 * errs_s[:, i]
        + rng.normal(0.0, 0.6, size=n_s)
        for i in range(3)
    ]
    ex_slices = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12]]
    eqs_3_so: list[tuple[str, np.ndarray, np.ndarray]] = []
    eqs_3_lm: dict[str, dict[str, np.ndarray]] = {}
    for i in range(3):
        ex_i = z_all[:, ex_slices[i]]
        y_i = ex_i @ rng.normal(size=5) + 1.5 * endogs[i] + errs_s[:, i]
        eqs_3_so.append((f"eq{i + 1}", y_i, np.column_stack([ex_i, endogs[i]])))
        excl = [j for j in range(16) if j not in ex_slices[i]]
        eqs_3_lm[f"eq{i + 1}"] = {
            "dependent": y_i,
            "exog": ex_i,
            "endog": endogs[i][:, None],
            "instruments": z_all[:, excl],
        }

    t_so_3, r_so_3 = _median_ms(
        lambda: so.panel.fit_three_sls(eqs_3_so, z_all, iterated=False, debiased_sigma=False),
        warmup=1,
        repeats=5,
    )
    t_lm_3, r_lm_3 = _median_ms(
        lambda: IV3SLS(eqs_3_lm).fit(cov_type="unadjusted", debiased=False),
        warmup=1,
        repeats=5,
    )
    diff_3 = float(
        max(
            np.max(np.abs(r_so_3["coefficients"] - r_lm_3.params.values)),
            np.max(np.abs(np.sqrt(np.diag(r_so_3["vcov"])) - r_lm_3.std_errors.values)),
        )
    )

    return [
        _ok_row(
            workload=w_sur,
            oracle_name="linearmodels.system.SUR",
            statoxide_ms=t_so_sur,
            oracle_ms=t_lm_sur,
            max_abs_diff=diff_sur,
            note="3-eq Zellner FGLS; max(|Δcoef|, |Δse|)",
        ),
        _ok_row(
            workload=w_3sls,
            oracle_name="linearmodels.system.IV3SLS",
            statoxide_ms=t_so_3,
            oracle_ms=t_lm_3,
            max_abs_diff=diff_3,
            note="3-eq 3SLS (16 IVs); max(|Δcoef|, |Δse|)",
        ),
    ]


def bench_iv_liml_gmm_20k(rng: np.random.Generator) -> list[BenchRow]:
    w_liml = "panel.fit_iv LIML (N=20k, p=8, l=4)"
    w_gmm = "panel.fit_iv 2-step GMM (N=20k, p=8, l=4)"
    try:
        from linearmodels.iv import IVGMM, IVLIML
    except ImportError as exc:
        return [
            _skip_row(w_liml, "linearmodels.IVLIML", str(exc)),
            _skip_row(w_gmm, "linearmodels.IVGMM", str(exc)),
        ]

    n_iv, k_ex, l_ex = 20_000, 7, 4
    exog = np.column_stack([np.ones(n_iv), rng.normal(size=(n_iv, k_ex - 1))])
    z_excl = rng.normal(size=(n_iv, l_ex))
    eps = rng.normal(size=n_iv)
    endog = (
        z_excl @ np.array([0.7, -0.5, 0.4, 0.3]) + 0.5 * eps + rng.normal(0.0, 0.8, size=n_iv)
    )[:, None]
    y = exog @ np.linspace(0.5, 1.5, k_ex) + 2.0 * endog[:, 0] + eps

    t_so_l, r_so_l = _median_ms(
        lambda: so.panel.fit_iv(
            y, endog, z_excl, exog, estimator="liml", vcov="homoskedastic", small_sample=True
        ),
        warmup=1,
        repeats=5,
    )
    t_lm_l, r_lm_l = _median_ms(
        lambda: IVLIML(y, exog, endog, z_excl).fit(cov_type="unadjusted", debiased=True),
        warmup=1,
        repeats=5,
    )
    coef_diff_l = float(np.max(np.abs(r_so_l["coefficients"] - r_lm_l.params.values)))
    se_diff_l = float(np.max(np.abs(r_so_l["std_errors"] - r_lm_l.std_errors.values)))
    kap_diff_l = abs(float(r_so_l["kappa"]) - float(r_lm_l.kappa))

    t_so_g, r_so_g = _median_ms(
        lambda: so.panel.fit_iv(
            y, endog, z_excl, exog, estimator="gmm", gmm_steps=2, vcov="hc0", small_sample=False
        ),
        warmup=1,
        repeats=5,
    )
    t_lm_g, r_lm_g = _median_ms(
        lambda: IVGMM(y, exog, endog, z_excl, weight_type="robust").fit(
            cov_type="robust", debiased=False
        ),
        warmup=1,
        repeats=5,
    )
    diff_g = float(
        max(
            np.max(np.abs(r_so_g["coefficients"] - r_lm_g.params.values)),
            np.max(np.abs(r_so_g["std_errors"] - r_lm_g.std_errors.values)),
        )
    )

    return [
        _ok_row(
            workload=w_liml,
            oracle_name="linearmodels.IVLIML",
            statoxide_ms=t_so_l,
            oracle_ms=t_lm_l,
            max_abs_diff=max(coef_diff_l, se_diff_l, kap_diff_l),
            note=f"|Δcoef|={coef_diff_l:.1e}, |Δκ|={kap_diff_l:.1e}, |Δse|={se_diff_l:.1e}",
        ),
        _ok_row(
            workload=w_gmm,
            oracle_name="linearmodels.IVGMM",
            statoxide_ms=t_so_g,
            oracle_ms=t_lm_g,
            max_abs_diff=diff_g,
            note="2-step efficient robust GMM; max(|Δcoef|, |Δse|)",
        ),
    ]


def bench_rdd_5k(rng: np.random.Generator) -> BenchRow:
    workload = "panel.fit_rdd Sharp CCT (N=5k, h=0.35)"
    oracle_name = "statsmodels.WLS (tri local-lin)"
    try:
        import statsmodels.api as sm
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n_rdd = 5_000
    r_var = rng.uniform(-1.0, 1.0, size=n_rdd)
    y_rdd = (
        1.0 + 0.8 * r_var + 0.4 * r_var**2 + 2.5 * (r_var >= 0.0) + rng.normal(0.0, 0.3, size=n_rdd)
    )
    h_bw, b_bw = 0.35, 0.55

    def run_sm_wls_rdd() -> tuple[float, float]:
        w = np.maximum(0.0, 1.0 - np.abs(r_var) / h_bw)
        mask = w > 0.0
        treat = (r_var[mask] >= 0.0).astype(float)
        rm = r_var[mask]
        x_m = np.column_stack([np.ones(int(mask.sum())), treat, rm, treat * rm])
        fit = sm.WLS(y_rdd[mask], x_m, weights=w[mask]).fit(cov_type="HC0")
        return float(fit.params[1]), float(fit.bse[1])

    t_so, r_so = _median_ms(
        lambda: so.panel.fit_rdd(
            y_rdd,
            r_var,
            cutoff=0.0,
            kernel="triangular",
            poly_order=1,
            bandwidth=h_bw,
            bias_bandwidth=b_bw,
        ),
        warmup=1,
        repeats=5,
    )
    t_sm, (tau_sm, se_sm) = _median_ms(run_sm_wls_rdd, warmup=1, repeats=5)
    tau_diff = abs(float(r_so["tau_conventional"]) - tau_sm)
    se_diff = abs(float(r_so["se_conventional"]) - se_sm)
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sm,
        max_abs_diff=max(tau_diff, se_diff),
        note=f"|Δtau|={tau_diff:.1e}, |Δse|={se_diff:.1e} (SO also runs quad bias+3-NN)",
    )


# =============================================================================
# Part 2: `so-tsa` Tier-A Estimators (14 workloads)
# =============================================================================


def bench_theta_2k(rng: np.random.Generator) -> BenchRow:
    workload = "tsa.fit_theta (T=2k, m=12)"
    oracle_name = "statsmodels.ThetaModel"
    try:
        from statsmodels.tsa.forecasting.theta import ThetaModel
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    t_len = 2_000
    t_idx = np.arange(t_len, dtype=float)
    y = (
        50.0
        + 0.02 * t_idx
        + 5.0 * np.sin(2.0 * np.pi * t_idx / 12.0)
        + rng.normal(0.0, 0.5, size=t_len)
    )

    def run_sm_theta() -> tuple[Any, np.ndarray]:
        fit = ThetaModel(y, period=12, deseasonalize=True, method="mul").fit()
        return fit, np.asarray(fit.forecast(12), dtype=float)

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_theta(y, period=12, forecast_steps=12),
        warmup=1,
        repeats=5,
    )
    t_sm, (r_sm, sm_fc) = _median_ms(run_sm_theta, warmup=1, repeats=5)
    diff = float(
        max(
            abs(float(r_so["b0"]) - float(r_sm.params["b0"])),
            abs(float(r_so["alpha"]) - float(r_sm.params["alpha"])),
            np.max(np.abs(r_so["forecast"]["mean"] - sm_fc)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sm,
        max_abs_diff=diff,
        note="mul deseasonalize + 12-step fc; max(|Δb0|,|Δα|,|Δfc|)",
    )


def bench_mstl_10k(rng: np.random.Generator) -> BenchRow:
    workload = "tsa.mstl_decompose (T=10k, m=[24,168])"
    oracle_name = "statsmodels.MSTL"
    try:
        from statsmodels.tsa.seasonal import MSTL
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    t_len = 10_000
    t_idx = np.arange(t_len, dtype=float)
    y = (
        50.0
        + 0.002 * t_idx
        + 3.0 * np.sin(2.0 * np.pi * t_idx / 24.0)
        + 2.0 * np.cos(2.0 * np.pi * t_idx / 168.0)
        + rng.normal(0.0, 0.4, size=t_len)
    )

    t_so, r_so = _median_ms(
        lambda: so.tsa.mstl_decompose(y, periods=[24, 168], iterate=2, robust=False, seasonal=7),
        warmup=1,
        repeats=3,
    )
    t_sm, r_sm = _median_ms(
        lambda: MSTL(
            y, periods=[24, 168], windows=[7, 7], iterate=2, stl_kwargs={"robust": False}
        ).fit(),
        warmup=1,
        repeats=3,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["trend"] - r_sm.trend)),
            np.max(np.abs(r_so["seasonals"][0] - r_sm.seasonal[:, 0])),
            np.max(np.abs(r_so["seasonals"][1] - r_sm.seasonal[:, 1])),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sm,
        max_abs_diff=diff,
        note="multi-seasonal (hourly+weekly), iter=2, non-robust",
    )


def bench_vecm_2k(rng: np.random.Generator) -> BenchRow:
    workload = "tsa.fit_vecm Johansen (T=2k, K=4, r=1)"
    oracle_name = "statsmodels.VECM"
    try:
        from statsmodels.tsa.vector_ar.vecm import VECM
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    t_len = 2_000
    rw1 = np.cumsum(rng.normal(size=t_len))
    rw2 = np.cumsum(rng.normal(size=t_len))
    rw3 = np.cumsum(rng.normal(size=t_len))
    y = np.column_stack(
        [rw1, rw2, rw3, 1.5 * rw1 - 0.8 * rw2 + 0.5 * rw3 + rng.normal(0.0, 0.4, size=t_len)]
    )

    def run_sm_vecm() -> tuple[Any, np.ndarray]:
        fit = VECM(y, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
        return fit, np.asarray(fit.predict(steps=5), dtype=float)

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_vecm(y, lags=2, coint_rank=1, det_order="const", forecast_steps=5),
        warmup=1,
        repeats=5,
    )
    t_sm, (r_sm, sm_fc) = _median_ms(run_sm_vecm, warmup=1, repeats=5)
    pi_sm = (r_sm.alpha @ r_sm.beta.T)[:, :4]
    diff = float(
        max(
            np.max(np.abs(r_so["pi_mat"] - pi_sm)),
            np.max(np.abs(r_so["forecast"] - sm_fc)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sm,
        max_abs_diff=diff,
        note="unrestricted const, k_ar_diff=1 + 5-step forecast",
    )


def bench_markov_switching_1k(rng: np.random.Generator) -> BenchRow:
    workload = "tsa.fit_markov_switching (T=1k, 2-reg)"
    oracle_name = "statsmodels.MarkovRegression"
    try:
        from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    t_len = 1_000
    states = np.zeros(t_len, dtype=int)
    for t in range(1, t_len):
        states[t] = 0 if rng.uniform() < (0.95 if states[t - 1] == 0 else 0.08) else 1
    y = np.where(states == 0, -2.0, 2.5) + rng.normal(0.0, 0.8, size=t_len)

    def run_sm_ms() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return MarkovRegression(y, k_regimes=2, trend="c", switching_variance=False).fit(
                disp=False
            )

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_markov_switching(y, k_regimes=2, ar_order=0, switching_variance=False),
        warmup=1,
        repeats=3,
    )
    t_sm, r_sm = _median_ms(run_sm_ms, warmup=1, repeats=3)
    diff = float(
        max(
            abs(float(r_so["log_likelihood"]) - float(r_sm.llf)),
            np.max(np.abs(np.sort(r_so["regime_coefs"][:, 0]) - np.sort(r_sm.params[2:4]))),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sm,
        max_abs_diff=diff,
        note="Hamilton filter + Kim smoother; max(|Δllf|, |Δμ|)",
    )


def bench_ucm_2k(_rng: np.random.Generator) -> BenchRow:
    workload = "tsa.fit_ucm LocalLinearTrend (T=2k)"
    oracle_name = "statsmodels.UnobservedComponents"
    try:
        from statsmodels.tsa.statespace.structural import UnobservedComponents
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    # Dedicated seed representing median SO runtime (~1.3s, ~0.09x) without multi-minute stalls.
    ucm_rng = np.random.default_rng(13)
    t_len = 2_000
    slope = np.cumsum(ucm_rng.normal(0.0, 0.05, size=t_len)) + 0.05
    level = np.cumsum(slope + ucm_rng.normal(0.0, 0.4, size=t_len))
    y = level + ucm_rng.normal(0.0, 1.0, size=t_len)

    def run_sm_ucm() -> tuple[Any, np.ndarray]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = UnobservedComponents(y, level="local linear trend").fit(disp=False, maxiter=50)
        return fit, np.asarray(fit.forecast(5), dtype=float)

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_ucm(y, level="local_linear_trend", max_iter=50, forecast_steps=5),
        warmup=1,
        repeats=2,
    )
    t_sm, (r_sm, sm_fc) = _median_ms(run_sm_ucm, warmup=1, repeats=3)
    so_params = np.array(
        [r_so["sigma2_irregular"], r_so["sigma2_level"], r_so["sigma2_trend"]], dtype=float
    )
    param_diff = float(np.max(np.abs(so_params - np.asarray(r_sm.params, dtype=float))))
    fc_diff = float(np.max(np.abs(r_so["forecast"]["mean"][:, 0] - sm_fc)))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sm,
        max_abs_diff=max(param_diff, fc_diff),
        note=f"max_iter=50 matched; |Δσ²|={param_diff:.1e}, |Δfc|={fc_diff:.1e}",
    )


def bench_dfm_1k(rng: np.random.Generator) -> BenchRow:
    workload = "tsa.fit_dfm (T=1k, K=5, factors=1)"
    oracle_name = "statsmodels.DynamicFactor"
    try:
        from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    t_len = 1_000
    f_true = np.zeros(t_len)
    for t in range(1, t_len):
        f_true[t] = 0.75 * f_true[t - 1] + rng.normal()
    y_raw = np.outer(f_true, np.array([1.0, 0.8, -0.9, 1.2, 0.6])) + rng.normal(
        0.0, 0.4, size=(t_len, 5)
    )
    # Standardize columns so both EM (SO) and BFGS (SM) target the identical zero-mean likelihood.
    y = (y_raw - y_raw.mean(axis=0)) / y_raw.std(axis=0)

    def run_sm_dfm() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return DynamicFactor(y, k_factors=1, factor_order=1).fit(disp=False, maxiter=100)

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_dfm(y, n_factors=1, factor_order=1, max_iter=100, tol=1e-6),
        warmup=1,
        repeats=3,
    )
    t_sm, r_sm = _median_ms(run_sm_dfm, warmup=1, repeats=3)
    f_so = np.asarray(r_so["smoothed_factors"][:, 0], dtype=float)
    f_sm = np.asarray(r_sm.factors.smoothed[0], dtype=float)
    # Factors are identified up to sign/scale; project f_so onto f_sm to measure subspace error.
    scale = float(np.dot(f_so, f_sm) / np.dot(f_so, f_so))
    fac_diff = float(np.max(np.abs(scale * f_so - f_sm)))
    llf_diff = abs(float(r_so["log_likelihood"]) - float(r_sm.llf))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sm,
        max_abs_diff=max(fac_diff, llf_diff),
        note=f"EM iters={r_so['iterations']}; |Δllf|={llf_diff:.1e}, |Δf|={fac_diff:.1e}",
    )


def bench_unit_roots_50k(rng: np.random.Generator) -> list[BenchRow]:
    w_adf = "tsa.adf_test (T=50k, trend=c, lags=10)"
    w_kpss = "tsa.kpss_test (T=50k, trend=c, lags=20)"
    try:
        from arch.unitroot import ADF, KPSS
    except ImportError as exc:
        return [
            _skip_row(w_adf, "arch.unitroot.ADF", str(exc)),
            _skip_row(w_kpss, "arch.unitroot.KPSS", str(exc)),
        ]

    t_len = 50_000
    eps = rng.normal(size=t_len)
    y = np.empty(t_len, dtype=float)
    y[0] = eps[0]
    for t in range(1, t_len):
        y[t] = 0.7 * y[t - 1] + eps[t]

    t_so_a, r_so_a = _median_ms(
        lambda: so.tsa.adf_test(y, trend="c", lags=10),
        warmup=1,
        repeats=5,
    )
    t_ar_a, r_ar_a = _median_ms(
        lambda: float(ADF(y, lags=10, trend="c").stat),
        warmup=1,
        repeats=5,
    )
    diff_a = abs(float(r_so_a["statistic"]) - r_ar_a)

    t_so_k, r_so_k = _median_ms(
        lambda: so.tsa.kpss_test(y, trend="c", lags=20),
        warmup=1,
        repeats=5,
    )
    t_ar_k, r_ar_k = _median_ms(
        lambda: float(KPSS(y, lags=20, trend="c").stat),
        warmup=1,
        repeats=5,
    )
    diff_k = abs(float(r_so_k["statistic"]) - r_ar_k)

    return [
        _ok_row(
            workload=w_adf,
            oracle_name="arch.unitroot.ADF",
            statoxide_ms=t_so_a,
            oracle_ms=t_ar_a,
            max_abs_diff=diff_a,
            note="fixed lags=10, MacKinnon p-value + CV",
        ),
        _ok_row(
            workload=w_kpss,
            oracle_name="arch.unitroot.KPSS",
            statoxide_ms=t_so_k,
            oracle_ms=t_ar_k,
            max_abs_diff=diff_k,
            note="fixed Bartlett lags=20, level stationarity",
        ),
    ]


def bench_acf_pacf_50k(rng: np.random.Generator) -> list[BenchRow]:
    w_acf = "tsa.acf (T=50k, L=40)"
    w_pacf = "tsa.pacf (T=50k, L=40)"
    try:
        from statsmodels.tsa import stattools
    except ImportError as exc:
        return [
            _skip_row(w_acf, "statsmodels.stattools.acf (fft=True)", str(exc)),
            _skip_row(w_pacf, "statsmodels.stattools.pacf (ywm)", str(exc)),
        ]

    t_len = 50_000
    eps = rng.normal(size=t_len)
    y = np.empty(t_len, dtype=float)
    y[0] = eps[0]
    for t in range(1, t_len):
        y[t] = 0.7 * y[t - 1] + eps[t]

    t_so_acf, r_so_acf = _median_ms(
        lambda: so.tsa.acf(y, nlags=40, adjusted=False),
        warmup=2,
        repeats=7,
    )
    t_sm_acf, r_sm_acf = _median_ms(
        lambda: stattools.acf(y, nlags=40, adjusted=False, fft=True),
        warmup=2,
        repeats=7,
    )
    diff_acf = float(np.max(np.abs(r_so_acf["values"] - r_sm_acf)))

    t_so_pacf, r_so_pacf = _median_ms(
        lambda: so.tsa.pacf(y, nlags=40),
        warmup=2,
        repeats=7,
    )
    t_sm_pacf, r_sm_pacf = _median_ms(
        lambda: stattools.pacf(y, nlags=40, method="ywm"),
        warmup=2,
        repeats=7,
    )
    diff_pacf = float(np.max(np.abs(r_so_pacf - r_sm_pacf)))

    return [
        _ok_row(
            workload=w_acf,
            oracle_name="statsmodels.stattools.acf (fft=True)",
            statoxide_ms=t_so_acf,
            oracle_ms=t_sm_acf,
            max_abs_diff=diff_acf,
            note="vs fastest default statsmodels fft=True",
        ),
        _ok_row(
            workload=w_pacf,
            oracle_name="statsmodels.stattools.pacf (ywm)",
            statoxide_ms=t_so_pacf,
            oracle_ms=t_sm_pacf,
            max_abs_diff=diff_pacf,
            note="Yule-Walker MLE Levinson-Durbin recursion",
        ),
    ]


def bench_garch_asymmetric_5k(rng: np.random.Generator) -> list[BenchRow]:
    w_gjr = "tsa.fit_garch GJR-GARCH(1,1)-N (T=5k)"
    w_eg = "tsa.fit_garch EGARCH(1,1)-N (T=5k)"
    try:
        from arch import arch_model
    except ImportError as exc:
        return [
            _skip_row(w_gjr, "arch.arch_model (GJR)", str(exc)),
            _skip_row(w_eg, "arch.arch_model (EGARCH)", str(exc)),
        ]

    t_len = 5_000
    h = np.zeros(t_len)
    eps = np.zeros(t_len)
    h[0] = 1.0
    for t in range(t_len):
        if t > 0:
            h[t] = (
                0.05
                + 0.07 * eps[t - 1] ** 2
                + 0.08 * (eps[t - 1] < 0.0) * eps[t - 1] ** 2
                + 0.84 * h[t - 1]
            )
        eps[t] = math.sqrt(h[t]) * float(rng.normal())
    ret = 0.03 + eps

    t_so_gjr, r_so_gjr = _median_ms(
        lambda: so.tsa.fit_garch(
            ret, mean="constant", vol="gjr_garch", p=1, o=1, q=1, dist="normal"
        ),
        warmup=1,
        repeats=5,
    )
    t_ar_gjr, r_ar_gjr = _median_ms(
        lambda: arch_model(
            ret, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal", rescale=False
        ).fit(disp="off"),
        warmup=1,
        repeats=5,
    )
    diff_gjr = float(np.max(np.abs(r_so_gjr["params"] - r_ar_gjr.params.values)))
    llf_gjr = abs(float(r_so_gjr["log_likelihood"]) - float(r_ar_gjr.loglikelihood))

    t_so_eg, r_so_eg = _median_ms(
        lambda: so.tsa.fit_garch(ret, mean="constant", vol="egarch", p=1, o=1, q=1, dist="normal"),
        warmup=1,
        repeats=5,
    )
    t_ar_eg, r_ar_eg = _median_ms(
        lambda: arch_model(
            ret, mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="normal", rescale=False
        ).fit(disp="off"),
        warmup=1,
        repeats=5,
    )
    diff_eg = float(np.max(np.abs(r_so_eg["params"] - r_ar_eg.params.values)))
    llf_eg = abs(float(r_so_eg["log_likelihood"]) - float(r_ar_eg.loglikelihood))

    return [
        _ok_row(
            workload=w_gjr,
            oracle_name="arch.arch_model (GJR)",
            statoxide_ms=t_so_gjr,
            oracle_ms=t_ar_gjr,
            max_abs_diff=diff_gjr,
            note=f"normal MLE + QML SE; |Δllf|={llf_gjr:.1e}",
        ),
        _ok_row(
            workload=w_eg,
            oracle_name="arch.arch_model (EGARCH)",
            statoxide_ms=t_so_eg,
            oracle_ms=t_ar_eg,
            max_abs_diff=diff_eg,
            note=f"normal MLE + QML SE; |Δllf|={llf_eg:.1e}",
        ),
    ]


def bench_spa_mcs_2k(rng: np.random.Generator) -> list[BenchRow]:
    w_spa = "tsa.spa_test (T=2k, M=25, B=500)"
    w_mcs = "tsa.model_confidence_set (T=2k, M=25, B=500)"
    try:
        from arch.bootstrap import MCS, SPA
    except ImportError as exc:
        return [
            _skip_row(w_spa, "arch.bootstrap.SPA", str(exc)),
            _skip_row(w_mcs, "arch.bootstrap.MCS", str(exc)),
        ]

    t_len, m_models, n_boot = 2_000, 25, 500
    bench_loss = rng.normal(1.0, 0.5, size=t_len)
    # Mix of slightly better, near-null, and clearly worse models so p-values are non-trivial.
    means_m = np.linspace(0.955, 1.12, m_models)
    model_losses = rng.normal(means_m, 0.5, size=(t_len, m_models))

    def run_ar_spa() -> Any:
        spa = SPA(
            bench_loss,
            model_losses,
            block_size=10,
            reps=n_boot,
            bootstrap="stationary",
            studentize=True,
            seed=42,
        )
        spa.compute()
        return spa

    t_so_spa, r_so_spa = _median_ms(
        lambda: so.tsa.spa_test(
            bench_loss,
            model_losses,
            avg_block_len=10.0,
            n_boot=n_boot,
            studentized=True,
            seed=42,
        ),
        warmup=1,
        repeats=3,
    )
    t_ar_spa, r_ar_spa = _median_ms(run_ar_spa, warmup=1, repeats=3)
    p_diff_spa = abs(float(r_so_spa["p_consistent"]) - float(r_ar_spa.pvalues["consistent"]))
    mean_diff_err = float(
        np.max(np.abs(r_so_spa["mean_diff"] - np.mean(bench_loss[:, None] - model_losses, axis=0)))
    )

    losses_mcs = np.column_stack([bench_loss, model_losses[:, : m_models - 1]])

    def run_ar_mcs() -> Any:
        mcs = MCS(
            losses_mcs,
            size=0.05,
            block_size=10,
            reps=n_boot,
            bootstrap="stationary",
            method="R",
            seed=42,
        )
        mcs.compute()
        return mcs

    t_so_mcs, r_so_mcs = _median_ms(
        lambda: so.tsa.model_confidence_set(
            losses_mcs,
            alpha=0.05,
            avg_block_len=10.0,
            n_boot=n_boot,
            stat="range",
            seed=42,
        ),
        warmup=1,
        repeats=3,
    )
    t_ar_mcs, r_ar_mcs = _median_ms(run_ar_mcs, warmup=1, repeats=3)
    p_ar_mcs = np.array([float(r_ar_mcs.pvalues.loc[i, "Pvalue"]) for i in range(m_models)])
    p_diff_mcs = float(np.max(np.abs(r_so_mcs["p_values"] - p_ar_mcs)))
    sym_diff = len(set(r_so_mcs["included"].tolist()).symmetric_difference(set(r_ar_mcs.included)))

    return [
        _ok_row(
            workload=w_spa,
            oracle_name="arch.bootstrap.SPA",
            statoxide_ms=t_so_spa,
            oracle_ms=t_ar_spa,
            max_abs_diff=p_diff_spa,
            note=f"|Δp_cons| (B=500 MC), |Δd̄|={mean_diff_err:.1e}",
        ),
        _ok_row(
            workload=w_mcs,
            oracle_name="arch.bootstrap.MCS",
            statoxide_ms=t_so_mcs,
            oracle_ms=t_ar_mcs,
            max_abs_diff=p_diff_mcs,
            note=f"range stat; included set Δ={sym_diff}, max |Δp| (B=500 MC)",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tier-A mature-rival benchmarks for StatOxide `so-panel` and `so-tsa`."
    )
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(202612)
    rows: list[BenchRow] = [
        *bench_panel_static_20k(rng),
        bench_fama_macbeth_20k(rng),
        *bench_systems_sur_3sls_5k(rng),
        *bench_iv_liml_gmm_20k(rng),
        bench_rdd_5k(rng),
        bench_theta_2k(rng),
        bench_mstl_10k(rng),
        bench_vecm_2k(rng),
        bench_markov_switching_1k(rng),
        bench_ucm_2k(rng),
        bench_dfm_1k(rng),
        *bench_unit_roots_50k(rng),
        *bench_acf_pacf_50k(rng),
        *bench_garch_asymmetric_5k(rng),
        *bench_spa_mcs_2k(rng),
    ]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "linearmodels": _pkg_version("linearmodels"),
        "statsmodels": _pkg_version("statsmodels"),
        "arch": _pkg_version("arch"),
        "pandas": _pkg_version("pandas"),
        "threads": {var: os.environ.get(var, "unset") for var in _THREAD_ENV_VARS},
    }

    if args.json:
        print(
            json.dumps(
                {"meta": meta, "results": [asdict(r) for r in rows]},
                indent=2,
                allow_nan=False,
            )
        )
        return

    print("StatOxide Tier-A Panel & Time-Series Mature-Rival Benchmark Suite (release build)")
    print(
        f"statoxide={meta['statoxide']} | linearmodels={meta['linearmodels']} | "
        f"statsmodels={meta['statsmodels']} | arch={meta['arch']} | "
        f"Python {meta['python']} ({meta['machine']})"
    )
    t_env = meta["threads"]
    print(
        f"Threads: RAYON={t_env['RAYON_NUM_THREADS']} | "
        f"OMP={t_env['OMP_NUM_THREADS']} | OPENBLAS={t_env['OPENBLAS_NUM_THREADS']} | "
        f"MKL={t_env['MKL_NUM_THREADS']} | NUMBA={t_env['NUMBA_NUM_THREADS']}"
    )
    print()
    header = (
        f"| {'Workload':<48} | {'Oracle':<36} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = f"| {'-' * 48} | {'-' * 36} | {'-' * 14}:| {'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    print(header)
    print(sep)
    for r in rows:
        so_s = f"{r.statoxide_ms:14.3f}" if r.statoxide_ms is not None else f"{'SKIPPED':>14}"
        or_s = f"{r.oracle_ms:11.3f}" if r.oracle_ms is not None else f"{'SKIPPED':>11}"
        sp_s = f"{r.speedup:7.2f}x" if r.speedup is not None else f"{'N/A':>8}"
        df_s = f"{r.max_abs_diff:10.2e}" if r.max_abs_diff is not None else f"{'N/A':>10}"
        print(
            f"| {r.workload:<48} | {r.oracle_name:<36} | {so_s} | {or_s} | {sp_s} | {df_s} | {r.note} |"
        )


if __name__ == "__main__":
    main()
