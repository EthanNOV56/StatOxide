"""Mature-rival paired cross-ecosystem benchmarks closing StatOxide rival-coverage gaps.

Pairs StatOxide (`--release`) head-to-head against mature external rivals (`scipy`,
`statsmodels`, `patsy`, `scikit-learn`, `lifelines`) on identical inputs, tolerances,
and pinned thread budgets (default 4 threads), reporting both speedup and `Max Abs Err`.

Covers:
  - Previously 0% rival-bench domains: `dist`, `formula`, `infer`
  - All 4 self-regression-only symbols promoted to mature-rival pairing:
    `multivar.fit_randomized_pca`, `tsa.kalman_filter`, `tsa.kalman_smoother`,
    `causal.fit_matching`
  - High-value unbenchmarked core estimators: Poisson GLM, Ridge (C & F order),
    Pearson/Spearman correlation, Weibull AFT, ETS(A,A,A), exact PCA

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
      uv run --project benches --no-sync python benches/bench_rivals_gaps.py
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


def _get_field(obj: Any, key: str) -> Any:
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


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
# 1. Distributions (`so.dist` vs `scipy.stats`) — closes 0% `dist` gap
# =============================================================================


def bench_dist_continuous_100k(rng: np.random.Generator) -> list[BenchRow]:
    w_dens = "dist.eval_continuous 4-fam density+CDF (100k)"
    w_quant = "dist.eval_continuous student_t ppf+isf (100k)"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        return [
            _skip_row(w_dens, "scipy.stats.{norm,t,gamma,beta}", str(exc)),
            _skip_row(w_quant, "scipy.stats.t.{ppf,isf}", str(exc)),
        ]

    n = 100_000
    specs = [
        (
            "normal",
            {"mu": 0.5, "sigma": 1.5},
            sp_stats.norm(loc=0.5, scale=1.5),
            rng.normal(0.5, 1.5, size=n),
        ),
        (
            "student_t",
            {"df": 5.0},
            sp_stats.t(df=5.0),
            rng.standard_t(5.0, size=n),
        ),
        (
            "gamma",
            {"shape": 2.5, "rate": 1.5},
            sp_stats.gamma(a=2.5, scale=1.0 / 1.5),
            rng.gamma(2.5, 1.0 / 1.5, size=n),
        ),
        (
            "beta",
            {"alpha": 2.3, "beta": 4.1},
            sp_stats.beta(a=2.3, b=4.1),
            rng.beta(2.3, 4.1, size=n),
        ),
    ]

    def run_so_dens() -> list[dict[str, Any]]:
        return [so.dist.eval_continuous(nm, pr, xv) for nm, pr, _, xv in specs]

    def run_sp_dens() -> list[tuple[np.ndarray, ...]]:
        return [
            (d.pdf(xv), d.logpdf(xv), d.cdf(xv), d.sf(xv), d.logcdf(xv), d.logsf(xv))
            for _, _, d, xv in specs
        ]

    t_so_d, out_so_d = _median_ms(run_so_dens, warmup=1, repeats=5)
    t_sp_d, out_sp_d = _median_ms(run_sp_dens, warmup=1, repeats=5)

    max_diff_d = 0.0
    keys = ("pdf", "log_pdf", "cdf", "sf", "log_cdf", "log_sf")
    for res_so, res_sp in zip(out_so_d, out_sp_d, strict=True):
        for k, arr_sp in zip(keys, res_sp, strict=True):
            arr_so = res_so[k]
            finite = np.isfinite(arr_so) & np.isfinite(arr_sp)
            if np.any(finite):
                max_diff_d = max(max_diff_d, float(np.max(np.abs(arr_so[finite] - arr_sp[finite]))))

    probs = rng.uniform(1e-4, 1.0 - 1e-4, size=n)
    empty_x = np.empty(0, dtype=np.float64)
    d_t = sp_stats.t(df=5.0)

    t_so_q, out_so_q = _median_ms(
        lambda: so.dist.eval_continuous("student_t", {"df": 5.0}, empty_x, probs),
        warmup=1,
        repeats=5,
    )
    t_sp_q, (sp_ppf, sp_isf) = _median_ms(
        lambda: (d_t.ppf(probs), d_t.isf(probs)),
        warmup=1,
        repeats=5,
    )
    max_diff_q = float(
        max(
            np.max(np.abs(out_so_q["ppf"] - sp_ppf)),
            np.max(np.abs(out_so_q["isf"] - sp_isf)),
        )
    )

    return [
        _ok_row(
            workload=w_dens,
            oracle_name="scipy.stats.{norm,t,gamma,beta}",
            statoxide_ms=t_so_d,
            oracle_ms=t_sp_d,
            max_abs_diff=max_diff_d,
            note="all 6 fns (pdf/log_pdf/cdf/sf/log_cdf/log_sf) x 4 fams",
        ),
        _ok_row(
            workload=w_quant,
            oracle_name="scipy.stats.t.{ppf,isf}",
            statoxide_ms=t_so_q,
            oracle_ms=t_sp_q,
            max_abs_diff=max_diff_q,
            note="student_t(df=5) exact ppf + isf on 100k probs",
        ),
    ]


# =============================================================================
# 2. Formulas (`so.formula` vs `patsy`) — closes 0% `formula` gap
# =============================================================================


def bench_formula_20k(rng: np.random.Generator) -> BenchRow:
    workload = "formula.materialize_formula (N=20k, inter+bs)"
    oracle_name = "patsy.dmatrix"
    try:
        import pandas as pd
        import patsy
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n = 20_000
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "cat": rng.choice(["A", "B", "C", "D"], size=n),
        }
    )

    t_so, (_, x_so, cols_so, _, _) = _median_ms(
        lambda: so.formula.materialize_formula("~ x1 * cat + bs(x2, df=5)", df),
        warmup=1,
        repeats=5,
    )
    t_or, x_pt = _median_ms(
        lambda: patsy.dmatrix("x1 * C(cat) + bs(x2, df=5)", df, return_type="matrix"),
        warmup=1,
        repeats=5,
    )

    pt_idx = {name: i for i, name in enumerate(x_pt.design_info.column_names)}
    col_map = {
        "(Intercept)": "Intercept",
        "x1": "x1",
        "cat[T.B]": "C(cat)[T.B]",
        "cat[T.C]": "C(cat)[T.C]",
        "cat[T.D]": "C(cat)[T.D]",
        "x1:cat[T.B]": "x1:C(cat)[T.B]",
        "x1:cat[T.C]": "x1:C(cat)[T.C]",
        "x1:cat[T.D]": "x1:C(cat)[T.D]",
        **{f"bs(x2, 5)[{i + 1}]": f"bs(x2, df=5)[{i}]" for i in range(5)},
    }
    x_pt_arr = np.asarray(x_pt, dtype=np.float64)
    x_pt_aligned = np.column_stack([x_pt_arr[:, pt_idx[col_map[c]]] for c in cols_so])
    diff = float(np.max(np.abs(x_so - x_pt_aligned)))

    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="Wilkinson x1*cat + cubic B-spline(df=5), 13 cols",
    )


# =============================================================================
# 3. Self-Regression-Only Promotions (#65) -> Mature-Rival Paired
# =============================================================================


def bench_randomized_pca_5k(rng: np.random.Generator) -> BenchRow:
    workload = "multivar.fit_randomized_pca (5k x 64, k=10)"
    oracle_name = "sklearn.PCA (randomized)"
    try:
        from sklearn.decomposition import PCA
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p, k = 5_000, 64, 10
    factors = rng.normal(size=(n, k))
    loadings = rng.normal(size=(k, p)) * np.linspace(3.0, 1.0, k)[:, None]
    x = np.ascontiguousarray(factors @ loadings + rng.normal(0.0, 0.5, size=(n, p)))

    t_so, r_so = _median_ms(
        lambda: so.multivar.fit_randomized_pca(
            x, n_components=k, n_oversamples=10, n_iter=4, seed=42
        ),
        warmup=1,
        repeats=5,
    )
    t_or, r_sk = _median_ms(
        lambda: PCA(
            n_components=k,
            svd_solver="randomized",
            iterated_power=4,
            n_oversamples=10,
            random_state=42,
        ).fit(x),
        warmup=1,
        repeats=5,
    )
    diff = float(
        max(
            np.max(np.abs(_get_field(r_so, "singular_values") - r_sk.singular_values_)),
            np.max(np.abs(_get_field(r_so, "explained_variance") - r_sk.explained_variance_)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="HMT rSVD (n_iter=4, oversamples=10), sv+ev diff",
    )


def bench_kalman_local_level_2k(rng: np.random.Generator) -> list[BenchRow]:
    w_filt = "tsa.kalman_filter local-level (T=2,000)"
    w_smth = "tsa.kalman_smoother local-level (T=2,000)"
    try:
        from statsmodels.tsa.statespace.structural import UnobservedComponents
    except ImportError as exc:
        return [
            _skip_row(w_filt, "statsmodels.UnobservedComponents.filter", str(exc)),
            _skip_row(w_smth, "statsmodels.UnobservedComponents.smooth", str(exc)),
        ]

    t_len = 2_000
    s2_obs, s2_lvl, kappa = 1.0, 0.25, 1e6
    y = np.cumsum(rng.normal(0.0, math.sqrt(s2_lvl), size=t_len)) + rng.normal(
        0.0, math.sqrt(s2_obs), size=t_len
    )
    y_mat = y[:, None].copy()
    z = np.array([[1.0]])
    t_mat = np.array([[1.0]])
    r_mat = np.array([[1.0]])
    q_mat = np.array([[s2_lvl]])
    h_mat = np.array([[s2_obs]])

    uc_mod = UnobservedComponents(
        y,
        level="local level",
        initialization="approximate_diffuse",
        initial_variance=kappa,
        loglikelihood_burn=0,
    )

    t_so_f, kf_so = _median_ms(
        lambda: so.tsa.kalman_filter(
            y_mat, z, t_mat, r_mat, q_mat, h_mat, init="diffuse", diffuse_kappa=kappa
        ),
        warmup=2,
        repeats=7,
    )
    t_or_f, uc_f = _median_ms(
        lambda: uc_mod.filter([s2_obs, s2_lvl]),
        warmup=2,
        repeats=7,
    )
    diff_f = float(
        max(
            abs(kf_so["log_likelihood"] - float(uc_f.llf)),
            np.max(np.abs(kf_so["filtered_states"][:, 0] - uc_f.filtered_state[0])),
        )
    )

    t_so_s, ks_so = _median_ms(
        lambda: so.tsa.kalman_smoother(
            y_mat, z, t_mat, r_mat, q_mat, h_mat, init="diffuse", diffuse_kappa=kappa
        ),
        warmup=2,
        repeats=7,
    )
    t_or_s, uc_s = _median_ms(
        lambda: uc_mod.smooth([s2_obs, s2_lvl]),
        warmup=2,
        repeats=7,
    )
    diff_s = float(
        max(
            abs(ks_so["filter"]["log_likelihood"] - float(uc_s.llf)),
            np.max(np.abs(ks_so["smoothed_states"][:, 0] - uc_s.smoothed_state[0])),
        )
    )

    return [
        _ok_row(
            workload=w_filt,
            oracle_name="statsmodels.UnobservedComponents.filter",
            statoxide_ms=t_so_f,
            oracle_ms=t_or_f,
            max_abs_diff=diff_f,
            note="pre-built UCM.filter; max(|Δllf|, |Δfiltered_state|)",
        ),
        _ok_row(
            workload=w_smth,
            oracle_name="statsmodels.UnobservedComponents.smooth",
            statoxide_ms=t_so_s,
            oracle_ms=t_or_s,
            max_abs_diff=diff_s,
            note="pre-built UCM.smooth; max(|Δllf|, |Δsmoothed_state|)",
        ),
    ]


def bench_causal_matching_2k(rng: np.random.Generator) -> BenchRow:
    workload = "causal.fit_matching 2-NN ATE (N=2k, p=5)"
    oracle_name = "sklearn.NearestNeighbors"
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 2_000, 5
    x = rng.normal(size=(n, p))
    ps = 1.0 / (1.0 + np.exp(-(0.5 * x[:, 0] - 0.4 * x[:, 1])))
    d = (rng.uniform(size=n) < ps).astype(float)
    y = 2.0 * d + 1.2 * x[:, 0] - 0.8 * x[:, 1] + rng.normal(0.0, 0.5, size=n)

    def run_sk_matching() -> float:
        xs = x / x.std(axis=0, ddof=1)
        idx1 = np.where(d == 1.0)[0]
        idx0 = np.where(d == 0.0)[0]
        nn0 = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(xs[idx0])
        nn1 = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(xs[idx1])
        _, i0_for_1 = nn0.kneighbors(xs[idx1])
        _, i1_for_0 = nn1.kneighbors(xs[idx0])
        s1 = float(np.sum(y[idx1] - y[idx0][i0_for_1].mean(axis=1)))
        s0 = float(np.sum(y[idx1][i1_for_0].mean(axis=1) - y[idx0]))
        return (s1 + s0) / n

    t_so, r_so = _median_ms(
        lambda: so.causal.fit_matching(
            y, d, x, k=2, metric="euclidean", estimand="ate", bias_adjust=False
        ),
        warmup=1,
        repeats=5,
    )
    t_or, ate_sk = _median_ms(run_sk_matching, warmup=1, repeats=5)
    diff = abs(float(r_so["estimate"]) - float(ate_sk))

    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="standardized Euclidean 2-NN ATE (SO also computes AI SE)",
    )


# =============================================================================
# 4. High-Value Unbenchmarked Core Estimators across Domains
# =============================================================================


def bench_glm_poisson_50k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_glm Poisson Log (N=50k, p=15)"
    oracle_name = "statsmodels.GLM (Poisson)"
    try:
        import statsmodels.api as sm
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 50_000, 15
    x = np.column_stack([np.ones(n), rng.normal(scale=0.5, size=(n, p - 1))])
    beta_true = rng.normal(scale=0.2, size=p)
    beta_true[0] = 0.5
    y = rng.poisson(np.exp(x @ beta_true)).astype(float)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_glm(x, y, family="poisson", link="log", compute_ame=False),
        warmup=1,
        repeats=5,
    )
    t_or, r_sm = _median_ms(
        lambda: sm.GLM(y, x, family=sm.families.Poisson()).fit(),
        warmup=1,
        repeats=5,
    )
    diff = float(np.max(np.abs(r_so.coefficients - r_sm.params)))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note=f"IRLS iters={r_so.iterations}, coef max diff",
    )


def bench_ridge_10k_dual_layout(rng: np.random.Generator) -> list[BenchRow]:
    w_c = "reg.fit_ridge (N=10k, p=50, C-order)"
    w_f = "reg.fit_ridge (N=10k, p=50, F-order)"
    try:
        from sklearn.linear_model import Ridge
    except ImportError as exc:
        return [
            _skip_row(w_c, "sklearn.Ridge (C-order)", str(exc)),
            _skip_row(w_f, "sklearn.Ridge (F-order)", str(exc)),
        ]

    n, p = 10_000, 50
    x_c = np.ascontiguousarray(rng.normal(size=(n, p)))
    x_f = np.asfortranarray(x_c)
    y = 1.5 + x_c @ rng.normal(size=p) + rng.normal(size=n)
    lam = 10.0

    t_so_c, r_so_c = _median_ms(
        lambda: so.reg.fit_ridge(x_c, y, lam=lam, fit_intercept=True),
        warmup=1,
        repeats=5,
    )
    t_sk_c, r_sk_c = _median_ms(
        lambda: Ridge(alpha=lam, fit_intercept=True).fit(x_c, y),
        warmup=1,
        repeats=5,
    )
    diff_c = float(
        max(
            np.max(np.abs(r_so_c["coefficients"] - r_sk_c.coef_)),
            abs(float(r_so_c["intercept"]) - float(r_sk_c.intercept_)),
        )
    )

    t_so_f, r_so_f = _median_ms(
        lambda: so.reg.fit_ridge(x_f, y, lam=lam, fit_intercept=True),
        warmup=1,
        repeats=5,
    )
    t_sk_f, r_sk_f = _median_ms(
        lambda: Ridge(alpha=lam, fit_intercept=True).fit(x_f, y),
        warmup=1,
        repeats=5,
    )
    diff_f = float(
        max(
            np.max(np.abs(r_so_f["coefficients"] - r_sk_f.coef_)),
            abs(float(r_so_f["intercept"]) - float(r_sk_f.intercept_)),
        )
    )

    return [
        _ok_row(
            workload=w_c,
            oracle_name="sklearn.Ridge (C-order)",
            statoxide_ms=t_so_c,
            oracle_ms=t_sk_c,
            max_abs_diff=diff_c,
            note="SO SVD + GCV/LOOCV/df vs sklearn Cholesky",
        ),
        _ok_row(
            workload=w_f,
            oracle_name="sklearn.Ridge (F-order)",
            statoxide_ms=t_so_f,
            oracle_ms=t_sk_f,
            max_abs_diff=diff_f,
            note="SO SVD + GCV/LOOCV/df vs sklearn Cholesky",
        ),
    ]


def bench_correlations_100k(rng: np.random.Generator) -> list[BenchRow]:
    w_p = "stats.pearson_r (N=100,000)"
    w_s = "stats.spearman_r (N=100,000)"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        return [
            _skip_row(w_p, "scipy.stats.pearsonr", str(exc)),
            _skip_row(w_s, "scipy.stats.spearmanr", str(exc)),
        ]

    n = 100_000
    x = rng.normal(size=n)
    y = 0.6 * x + rng.normal(size=n)

    t_so_p, r_so_p = _median_ms(
        lambda: so.stats.pearson_r(x, y, alternative="two-sided"),
        warmup=2,
        repeats=7,
    )
    t_sp_p, r_sp_p = _median_ms(
        lambda: sp_stats.pearsonr(x, y, alternative="two-sided"),
        warmup=2,
        repeats=7,
    )
    diff_p = float(
        max(
            abs(float(r_so_p["statistic"]) - float(r_sp_p.statistic)),
            abs(float(r_so_p["p_value"]) - float(r_sp_p.pvalue)),
        )
    )

    t_so_s, r_so_s = _median_ms(
        lambda: so.stats.spearman_r(x, y, alternative="two-sided"),
        warmup=2,
        repeats=7,
    )
    t_sp_s, r_sp_s = _median_ms(
        lambda: sp_stats.spearmanr(x, y, alternative="two-sided"),
        warmup=2,
        repeats=7,
    )
    diff_s = float(
        max(
            abs(float(r_so_s["statistic"]) - float(r_sp_s.statistic)),
            abs(float(r_so_s["p_value"]) - float(r_sp_s.pvalue)),
        )
    )

    return [
        _ok_row(
            workload=w_p,
            oracle_name="scipy.stats.pearsonr",
            statoxide_ms=t_so_p,
            oracle_ms=t_sp_p,
            max_abs_diff=diff_p,
            note="r + exact two-sided p-value + Fisher CI",
        ),
        _ok_row(
            workload=w_s,
            oracle_name="scipy.stats.spearmanr",
            statoxide_ms=t_so_s,
            oracle_ms=t_sp_s,
            max_abs_diff=diff_s,
            note="tie-aware ranking + exact t-approx p-value",
        ),
    ]


def bench_aft_weibull_10k(rng: np.random.Generator) -> BenchRow:
    workload = "survival.fit_aft Weibull (N=10k, p=8)"
    oracle_name = "lifelines.WeibullAFTFitter"
    try:
        import pandas as pd
        from lifelines import WeibullAFTFitter
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 10_000, 8
    x = rng.normal(size=(n, p))
    beta_true = np.linspace(-0.3, 0.3, p)
    t_surv = np.exp(1.2 + x @ beta_true) * (rng.exponential(1.0, size=n) ** 0.7)
    e_surv = (rng.uniform(size=n) < 0.75).astype(float)
    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(x, columns=cols)
    df["T"] = t_surv
    df["E"] = e_surv

    t_so, r_so = _median_ms(
        lambda: so.survival.fit_aft(t_surv, e_surv, x, family="weibull"),
        warmup=1,
        repeats=5,
    )
    t_or, r_ll = _median_ms(
        lambda: WeibullAFTFitter().fit(df, duration_col="T", event_col="E"),
        warmup=1,
        repeats=5,
    )

    ll_int = float(r_ll.params_.loc[("lambda_", "Intercept")])
    ll_coef = np.array([float(r_ll.params_.loc[("lambda_", c)]) for c in cols])
    ll_scale = float(math.exp(-float(r_ll.params_.loc[("rho_", "Intercept")])))
    diff = float(
        max(
            abs(float(r_so.intercept) - ll_int),
            np.max(np.abs(r_so.coef - ll_coef)),
            abs(float(r_so.scale) - ll_scale),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="Weibull AFT MLE; max(|Δint|, |Δcoef|, |Δscale|)",
    )


def bench_ets_2k(rng: np.random.Generator) -> BenchRow:
    workload = "tsa.fit_ets AAA (T=2,000, m=12)"
    oracle_name = "statsmodels.ETSModel"
    try:
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    t_len = 2_000
    t_idx = np.arange(t_len, dtype=np.float64)
    y = (
        20.0
        + 0.02 * t_idx
        + 4.0 * np.sin(2.0 * np.pi * t_idx / 12.0)
        + rng.normal(0.0, 0.5, size=t_len)
    )

    def run_sm_ets() -> tuple[Any, np.ndarray]:
        fit = ETSModel(y, error="add", trend="add", seasonal="add", seasonal_periods=12).fit(
            disp=False
        )
        return fit, np.asarray(fit.forecast(12), dtype=np.float64)

    t_so, r_so = _median_ms(
        lambda: so.tsa.fit_ets(
            y,
            error="additive",
            trend="additive",
            seasonal="additive",
            period=12,
            forecast_steps=12,
        ),
        warmup=1,
        repeats=3,
    )
    t_or, (r_sm, sm_fc) = _median_ms(run_sm_ets, warmup=1, repeats=3)

    fc_diff = float(np.max(np.abs(r_so["forecast"]["mean"] - sm_fc)))
    llf_diff = abs(float(r_so["log_likelihood"]) - float(r_sm.llf))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=fc_diff,
        note=f"12-step forecast max diff (|Δllf|={llf_diff:.2e})",
    )


def bench_infer_hac_50k(rng: np.random.Generator) -> BenchRow:
    workload = "infer HAC mean test (N=50k, L=10)"
    oracle_name = "statsmodels.OLS (HAC)"
    try:
        import statsmodels.api as sm
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n = 50_000
    eps = rng.normal(size=n)
    y = np.empty(n, dtype=np.float64)
    y[0] = eps[0]
    for i in range(1, n):
        y[i] = 0.6 * y[i - 1] + eps[i]
    y += 1.5
    ids = np.arange(n, dtype=np.int64)
    ones = np.ones((n, 1), dtype=np.float64)

    t_so, inf_so = _median_ms(
        lambda: (
            so.infer.sample_from_ids(ids, time_ids=ids)
            .mean_values(y)
            .infer("hac", lags=10, kernel="bartlett")
        ),
        warmup=2,
        repeats=7,
    )
    t_or, res_sm = _median_ms(
        lambda: sm.OLS(y, ones).fit(
            cov_type="HAC", cov_kwds={"maxlags": 10, "use_correction": False}
        ),
        warmup=2,
        repeats=7,
    )
    if inf_so.std_error is None:
        raise ValueError("infer HAC returned std_error=None")
    diff = float(
        max(
            abs(float(inf_so.estimate) - float(res_sm.params[0])),
            abs(float(inf_so.std_error) - float(res_sm.bse[0])),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="end-to-end sample_from_ids + mean_values + NW(10)",
    )


def bench_pca_exact_5k(rng: np.random.Generator) -> BenchRow:
    workload = "multivar.fit_pca exact (N=5k, p=50)"
    oracle_name = "sklearn.PCA (full)"
    try:
        from sklearn.decomposition import PCA
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 5_000, 50
    x = np.ascontiguousarray(rng.normal(size=(n, p)))

    t_so, r_so = _median_ms(
        lambda: so.multivar.fit_pca(x, n_components=p),
        warmup=1,
        repeats=5,
    )
    t_or, r_sk = _median_ms(
        lambda: PCA(n_components=p, svd_solver="full").fit(x),
        warmup=1,
        repeats=5,
    )
    diff = float(
        max(
            np.max(np.abs(_get_field(r_so, "singular_values") - r_sk.singular_values_)),
            np.max(np.abs(_get_field(r_so, "explained_variance") - r_sk.explained_variance_)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="full exact SVD; max(|Δsv|, |Δexplained_var|)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="StatOxide mature-rival cross-ecosystem benchmarks closing rival-coverage gaps."
    )
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(202612)
    rows: list[BenchRow] = [
        *bench_dist_continuous_100k(rng),
        bench_formula_20k(rng),
        bench_randomized_pca_5k(rng),
        *bench_kalman_local_level_2k(rng),
        bench_causal_matching_2k(rng),
        bench_glm_poisson_50k(rng),
        *bench_ridge_10k_dual_layout(rng),
        *bench_correlations_100k(rng),
        bench_aft_weibull_10k(rng),
        bench_ets_2k(rng),
        bench_infer_hac_50k(rng),
        bench_pca_exact_5k(rng),
    ]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": _pkg_version("scipy"),
        "statsmodels": _pkg_version("statsmodels"),
        "patsy": _pkg_version("patsy"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "lifelines": _pkg_version("lifelines"),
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

    print("StatOxide Rival-Gap Cross-Ecosystem Benchmark Suite (release build)")
    print(
        f"statoxide={meta['statoxide']} | scipy={meta['scipy']} | "
        f"statsmodels={meta['statsmodels']} | patsy={meta['patsy']} | "
        f"sklearn={meta['scikit_learn']} | lifelines={meta['lifelines']} | "
        f"Python {meta['python']} ({meta['machine']})"
    )
    t_env = meta["threads"]
    print(
        f"Threads: RAYON={t_env['RAYON_NUM_THREADS']} | "
        f"OMP={t_env['OMP_NUM_THREADS']} | OPENBLAS={t_env['OPENBLAS_NUM_THREADS']}"
    )
    print()
    header = (
        f"| {'Workload':<46} | {'Oracle':<39} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = f"| {'-' * 46} | {'-' * 39} | {'-' * 14}:| {'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    print(header)
    print(sep)
    for r in rows:
        so_s = f"{r.statoxide_ms:14.3f}" if r.statoxide_ms is not None else f"{'SKIPPED':>14}"
        or_s = f"{r.oracle_ms:11.3f}" if r.oracle_ms is not None else f"{'SKIPPED':>11}"
        sp_s = f"{r.speedup:7.2f}x" if r.speedup is not None else f"{'N/A':>8}"
        df_s = f"{r.max_abs_diff:10.2e}" if r.max_abs_diff is not None else f"{'N/A':>10}"
        print(
            f"| {r.workload:<46} | {r.oracle_name:<39} | {so_s} | {or_s} | {sp_s} | {df_s} | {r.note} |"
        )


if __name__ == "__main__":
    main()
