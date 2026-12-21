"""Tier-A mature-rival paired benchmarks for `so-multivar` and `so-survival`.

Pairs StatOxide (`--release`) head-to-head against mature external rivals
(`scikit-learn`, `scipy`, `statsmodels`, `lifelines`, and live `Rscript` `survival`)
on identical inputs, matched tolerances/options, and pinned thread budgets
(default 4 threads), reporting both speedup and `Max Abs Err`.

Covers:
  - `so-multivar` Tier-A estimators (13 workloads across 12 symbols):
    `fit_factor_analysis`, `fit_fast_ica`, `fit_pls` (PLS2), `fit_cca`,
    `fit_lda`, `fit_qda`, `oas_cov` (C-order & F-order), `graphical_lasso`,
    `fit_gev`, `fit_gpd`, `manova`, `hotelling_t2_2samp`
  - `so-survival` Tier-A estimators (9 workloads across 7 symbols):
    `nelson_aalen`, `logrank_test`, `fit_cox_ph` (Breslow vs R & Stratified vs lifelines),
    `fit_cox_time_varying`, `fit_aft` (LogNormal & LogLogistic),
    `aalen_johansen`, `fit_fine_gray` (vs R `survival::finegray` + `coxph`)

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
      MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 \\
      uv run --project benches --no-sync python \\
      benches/bench_rivals_tier_a_multivar_surv.py --json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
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


@lru_cache(maxsize=1)
def _r_survival_version() -> str | None:
    if shutil.which("Rscript") is None:
        return None
    try:
        proc = subprocess.run(
            [
                "Rscript",
                "--vanilla",
                "-e",
                (
                    'if (requireNamespace("survival", quietly=TRUE)) '
                    'cat(as.character(packageVersion("survival")))'
                ),
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
            env=os.environ.copy(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    ver = proc.stdout.strip()
    return ver if proc.returncode == 0 and ver else None


# =============================================================================
# 1. `so-multivar` Tier-A Benchmarks (vs `scikit-learn`, `scipy`, `statsmodels`)
# =============================================================================


def bench_factor_analysis_5k(rng: np.random.Generator) -> BenchRow:
    workload = "multivar.fit_factor_analysis (N=5k, p=20, k=4)"
    oracle_name = "sklearn.FactorAnalysis"
    try:
        from sklearn.decomposition import FactorAnalysis
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p, k = 5_000, 20, 4
    factors = rng.normal(size=(n, k))
    loadings = rng.normal(0.0, 0.7, size=(p, k))
    x_raw = factors @ loadings.T + rng.normal(0.0, 0.5, size=(n, p))
    x_std = np.ascontiguousarray((x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0, ddof=0))

    t_so, r_so = _median_ms(
        lambda: so.multivar.fit_factor_analysis(
            x_std, n_factors=k, method="ml", rotation="none", max_iter=500, tol=1e-6
        ),
        warmup=1,
        repeats=5,
    )
    t_or, r_sk = _median_ms(
        lambda: FactorAnalysis(
            n_components=k, tol=1e-6, max_iter=500, svd_method="lapack", random_state=42
        ).fit(x_std),
        warmup=1,
        repeats=5,
    )
    if not r_so["converged"]:
        raise RuntimeError(f"{workload}: StatOxide factor analysis did not converge")

    common_so = r_so["loadings"] @ r_so["loadings"].T
    common_sk = r_sk.components_.T @ r_sk.components_
    diff = float(
        max(
            np.max(np.abs(r_so["uniquenesses"] - r_sk.noise_variance_)),
            np.max(np.abs(common_so - common_sk)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note=f"ML unrotated (SO {r_so['iterations']} it vs SK {r_sk.n_iter_} it); max|Δψ,ΔLL^T|",
    )


def bench_fast_ica_5k(rng: np.random.Generator) -> BenchRow:
    workload = "multivar.fit_fast_ica (N=5k, p=12, k=6)"
    oracle_name = "sklearn.FastICA"
    try:
        from scipy.optimize import linear_sum_assignment
        from sklearn.decomposition import FastICA
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p, k = 5_000, 12, 6
    t = np.linspace(0.0, 20.0, n)
    s_true = np.column_stack(
        [
            np.sin(2.0 * t),
            np.sign(np.sin(3.0 * t)),
            2.0 * ((t * 1.3) % 1.0) - 1.0,
            rng.laplace(size=n),
            rng.uniform(-1.0, 1.0, size=n),
            rng.exponential(1.0, size=n) - 1.0,
        ]
    )
    s_true = (s_true - s_true.mean(axis=0)) / s_true.std(axis=0)
    mixing = rng.normal(size=(p, k))
    x = np.ascontiguousarray(s_true @ mixing.T + rng.normal(0.0, 0.05, size=(n, p)))

    t_so, r_so = _median_ms(
        lambda: so.multivar.fit_fast_ica(
            x,
            n_components=k,
            algorithm="parallel",
            fun="logcosh",
            whiten=True,
            max_iter=200,
            tol=1e-4,
            seed=42,
        ),
        warmup=1,
        repeats=5,
    )
    t_or, r_sk = _median_ms(
        lambda: FastICA(
            n_components=k,
            algorithm="parallel",
            fun="logcosh",
            whiten="unit-variance",
            max_iter=200,
            tol=1e-4,
            random_state=42,
        ).fit(x),
        warmup=1,
        repeats=5,
    )
    if not r_so["converged"]:
        raise RuntimeError(f"{workload}: StatOxide FastICA did not converge")

    s_so = r_so["sources"]
    s_sk = r_sk.transform(x)
    abs_corr = np.abs(np.corrcoef(s_so.T, s_sk.T)[:k, k:])
    row_ind, col_ind = linear_sum_assignment(-abs_corr)
    diff = float(np.max(1.0 - abs_corr[row_ind, col_ind]))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="parallel logcosh; bijective max(1 - |corr(S_so, S_sk)|)",
    )


def bench_pls2_5k(rng: np.random.Generator) -> BenchRow:
    workload = "multivar.fit_pls PLS2 (N=5k, p=30, q=5, k=4)"
    oracle_name = "sklearn.PLSRegression"
    try:
        from sklearn.cross_decomposition import PLSRegression
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p, q, k = 5_000, 30, 5, 4
    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    y = np.ascontiguousarray(x @ rng.normal(size=(p, q)) + rng.normal(0.0, 0.5, size=(n, q)))

    # Match exact NIPALS stopping criterion: SO checks ||Δw||_2 < 1e-6 vs sklearn ||Δw||_2^2 < 1e-12
    t_so, r_so = _median_ms(
        lambda: so.multivar.fit_pls(x, y, n_components=k, scale=True, max_iter=500, tol=1e-6),
        warmup=1,
        repeats=5,
    )
    t_or, r_sk = _median_ms(
        lambda: PLSRegression(n_components=k, scale=True, max_iter=500, tol=1e-12).fit(x, y),
        warmup=1,
        repeats=5,
    )
    diff = float(np.max(np.abs(r_so["coef"] - r_sk.coef_.T)))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="NIPALS matched tol (||Δw||_2<1e-6 == ||Δw||_2^2<1e-12); max|Δcoef|",
    )


def bench_cca_5k(rng: np.random.Generator) -> BenchRow:
    workload = "multivar.fit_cca (N=5k, p=12, q=12, k=4)"
    oracle_name = "sklearn.CCA"
    try:
        from sklearn.cross_decomposition import CCA
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p, q, k = 5_000, 12, 12, 4
    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    qx, _ = np.linalg.qr(rng.normal(size=(p, k)))
    qy, _ = np.linalg.qr(rng.normal(size=(q, k)))
    w_xy = qx @ np.diag([2.0, 1.2, 0.7, 0.4]) @ qy.T
    y = np.ascontiguousarray(x @ w_xy + rng.normal(0.0, 0.7, size=(n, q)))

    t_so, r_so = _median_ms(
        lambda: so.multivar.fit_cca(x, y, n_components=k),
        warmup=1,
        repeats=5,
    )
    t_or, r_sk = _median_ms(
        lambda: CCA(n_components=k, max_iter=500, tol=1e-10).fit(x, y),
        warmup=1,
        repeats=5,
    )
    u_sk, v_sk = r_sk.transform(x, y)
    sk_cc = np.array([abs(np.corrcoef(u_sk[:, i], v_sk[:, i])[0, 1]) for i in range(k)])
    diff = float(np.max(np.abs(r_so["canonical_correlations"] - sk_cc)))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="SO exact QR-SVD vs sklearn NIPALS; max|Δcanonical_corr|",
    )


def bench_lda_qda_10k(rng: np.random.Generator) -> list[BenchRow]:
    w_lda = "multivar.fit_lda (N=10k, p=20, K=4)"
    w_qda = "multivar.fit_qda (N=10k, p=20, K=4)"
    try:
        from sklearn.discriminant_analysis import (
            LinearDiscriminantAnalysis,
            QuadraticDiscriminantAnalysis,
        )
    except ImportError as exc:
        return [
            _skip_row(w_lda, "sklearn.LDA", str(exc)),
            _skip_row(w_qda, "sklearn.QDA", str(exc)),
        ]

    n, p, n_cls = 10_000, 20, 4
    y = np.repeat(np.arange(n_cls, dtype=np.int64), n // n_cls)
    centers = rng.normal(0.0, 2.0, size=(n_cls, p))
    x = np.ascontiguousarray(
        np.vstack(
            [rng.normal(centers[c], 1.0 + 0.1 * c, size=(n // n_cls, p)) for c in range(n_cls)]
        )
    )
    x_te = np.ascontiguousarray(rng.normal(0.0, 2.0, size=(500, p)))

    def run_sk_lda() -> tuple[np.ndarray, np.ndarray]:
        mdl = LinearDiscriminantAnalysis(solver="svd").fit(x, y)
        return mdl.predict(x_te), mdl.predict_proba(x_te)

    def run_sk_qda() -> tuple[np.ndarray, np.ndarray]:
        mdl = QuadraticDiscriminantAnalysis().fit(x, y)
        return mdl.predict(x_te), mdl.predict_proba(x_te)

    t_so_l, r_so_l = _median_ms(
        lambda: so.multivar.fit_lda(x, y, x_new=x_te),
        warmup=1,
        repeats=7,
    )
    t_sk_l, (pred_sk_l, prob_sk_l) = _median_ms(run_sk_lda, warmup=1, repeats=7)
    diff_l = float(np.max(np.abs(r_so_l["probabilities"] - prob_sk_l)))
    match_l = float(np.mean(r_so_l["predictions"] == pred_sk_l)) * 100.0

    t_so_q, r_so_q = _median_ms(
        lambda: so.multivar.fit_qda(x, y, x_new=x_te),
        warmup=1,
        repeats=7,
    )
    t_sk_q, (pred_sk_q, prob_sk_q) = _median_ms(run_sk_qda, warmup=1, repeats=7)
    diff_q = float(np.max(np.abs(r_so_q["probabilities"] - prob_sk_q)))
    match_q = float(np.mean(r_so_q["predictions"] == pred_sk_q)) * 100.0

    return [
        _ok_row(
            workload=w_lda,
            oracle_name="sklearn.LDA",
            statoxide_ms=t_so_l,
            oracle_ms=t_sk_l,
            max_abs_diff=diff_l,
            note=f"unbiased 1/(N-K) vs sklearn 1/N cov; pred match={match_l:.1f}%",
        ),
        _ok_row(
            workload=w_qda,
            oracle_name="sklearn.QDA",
            statoxide_ms=t_so_q,
            oracle_ms=t_sk_q,
            max_abs_diff=diff_q,
            note=f"unbiased 1/(n_k-1) vs sklearn 1/n_k cov; pred match={match_q:.1f}%",
        ),
    ]


def bench_oas_10k_dual_layout(rng: np.random.Generator) -> list[BenchRow]:
    w_c = "multivar.oas_cov (N=10k, p=30, C-order)"
    w_f = "multivar.oas_cov (N=10k, p=30, F-order)"
    try:
        from sklearn.covariance import OAS
    except ImportError as exc:
        return [
            _skip_row(w_c, "sklearn.OAS (C-order)", str(exc)),
            _skip_row(w_f, "sklearn.OAS (F-order)", str(exc)),
        ]

    n, p = 10_000, 30
    chol = np.linalg.cholesky(0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p))))
    x_c = np.ascontiguousarray(rng.normal(size=(n, p)) @ chol.T)
    x_f = np.asfortranarray(x_c)

    t_so_c, r_so_c = _median_ms(lambda: so.multivar.oas_cov(x_c), warmup=1, repeats=7)
    t_sk_c, r_sk_c = _median_ms(lambda: OAS().fit(x_c), warmup=1, repeats=7)
    diff_c = float(
        max(
            abs(r_so_c["shrinkage"] - r_sk_c.shrinkage_),
            np.max(np.abs(r_so_c["covariance"] - r_sk_c.covariance_)),
        )
    )

    t_so_f, r_so_f = _median_ms(lambda: so.multivar.oas_cov(x_f), warmup=1, repeats=7)
    t_sk_f, r_sk_f = _median_ms(lambda: OAS().fit(x_f), warmup=1, repeats=7)
    diff_f = float(
        max(
            abs(r_so_f["shrinkage"] - r_sk_f.shrinkage_),
            np.max(np.abs(r_so_f["covariance"] - r_sk_f.covariance_)),
        )
    )

    return [
        _ok_row(
            workload=w_c,
            oracle_name="sklearn.OAS (C-order)",
            statoxide_ms=t_so_c,
            oracle_ms=t_sk_c,
            max_abs_diff=diff_c,
            note="exact Chen Eq.23 (2/p term) vs sklearn; max(|Δρ|, |Δcov|)",
        ),
        _ok_row(
            workload=w_f,
            oracle_name="sklearn.OAS (F-order)",
            statoxide_ms=t_so_f,
            oracle_ms=t_sk_f,
            max_abs_diff=diff_f,
            note="exact Chen Eq.23 (2/p term) vs sklearn; max(|Δρ|, |Δcov|)",
        ),
    ]


def bench_graphical_lasso_2k(rng: np.random.Generator) -> BenchRow:
    workload = "multivar.graphical_lasso (N=2k, p=30)"
    oracle_name = "sklearn.GraphicalLasso"
    try:
        from sklearn.covariance import GraphicalLasso
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 2_000, 30
    prec_true = np.eye(p)
    for i in range(p - 1):
        prec_true[i, i + 1] = prec_true[i + 1, i] = 0.35
    x = np.ascontiguousarray(rng.multivariate_normal(np.zeros(p), np.linalg.inv(prec_true), size=n))
    xc = x - x.mean(axis=0)
    s_mle = np.ascontiguousarray((xc.T @ xc) / n)
    alpha = 0.20

    t_so, r_so = _median_ms(
        lambda: so.multivar.graphical_lasso(s_mle, alpha=alpha, max_iter=200, tol=1e-5),
        warmup=1,
        repeats=7,
    )
    t_or, r_sk = _median_ms(
        lambda: GraphicalLasso(
            alpha=alpha, covariance="precomputed", mode="cd", max_iter=200, tol=1e-5
        ).fit(s_mle),
        warmup=1,
        repeats=7,
    )
    if not r_so["converged"]:
        raise RuntimeError(f"{workload}: StatOxide GraphicalLasso did not converge")

    diff = float(np.max(np.abs(r_so["precision"] - r_sk.precision_)))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note=f"precomputed S (alpha={alpha}, tol=1e-5, SO gap={r_so['dual_gap']:.1e}); max|ΔΘ|",
    )


def bench_evt_gev_gpd_10k() -> list[BenchRow]:
    w_gev = "multivar.fit_gev MLE (N=10k)"
    w_gpd = "multivar.fit_gpd MLE (N=10k)"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        return [
            _skip_row(w_gev, "scipy.stats.genextreme.fit", str(exc)),
            _skip_row(w_gpd, "scipy.stats.genpareto.fit", str(exc)),
        ]

    n = 10_000
    x_gev = np.ascontiguousarray(
        sp_stats.genextreme.rvs(c=-0.15, loc=10.0, scale=2.5, size=n, random_state=42)
    )
    x_gpd = np.ascontiguousarray(
        sp_stats.genpareto.rvs(c=0.20, loc=0.0, scale=1.5, size=n, random_state=42)
    )

    t_so_gev, r_so_gev = _median_ms(
        lambda: so.multivar.fit_gev(x_gev, method="mle"),
        warmup=1,
        repeats=5,
    )
    t_sp_gev, (c_sp, loc_sp, scale_sp) = _median_ms(
        lambda: sp_stats.genextreme.fit(x_gev),
        warmup=1,
        repeats=5,
    )
    if not r_so_gev["converged"]:
        raise RuntimeError(f"{w_gev}: StatOxide GEV MLE did not converge")
    diff_gev = float(
        max(
            abs(r_so_gev["shape"] - (-float(c_sp))),
            abs(r_so_gev["loc"] - float(loc_sp)),
            abs(r_so_gev["scale"] - float(scale_sp)),
        )
    )

    t_so_gpd, r_so_gpd = _median_ms(
        lambda: so.multivar.fit_gpd(x_gpd, threshold=0.0, method="mle"),
        warmup=1,
        repeats=5,
    )
    t_sp_gpd, (c_gp, _, scale_gp) = _median_ms(
        lambda: sp_stats.genpareto.fit(x_gpd, floc=0.0),
        warmup=1,
        repeats=5,
    )
    if not r_so_gpd["converged"]:
        raise RuntimeError(f"{w_gpd}: StatOxide GPD MLE did not converge")
    diff_gpd = float(
        max(
            abs(r_so_gpd["shape"] - float(c_gp)),
            abs(r_so_gpd["scale"] - float(scale_gp)),
        )
    )

    return [
        _ok_row(
            workload=w_gev,
            oracle_name="scipy.stats.genextreme.fit",
            statoxide_ms=t_so_gev,
            oracle_ms=t_sp_gev,
            max_abs_diff=diff_gev,
            note="GEV MLE (SciPy c=-xi); max(|Δξ|, |Δμ|, |Δσ|)",
        ),
        _ok_row(
            workload=w_gpd,
            oracle_name="scipy.stats.genpareto.fit",
            statoxide_ms=t_so_gpd,
            oracle_ms=t_sp_gpd,
            max_abs_diff=diff_gpd,
            note="GPD POT MLE (floc=0); max(|Δξ|, |Δσ|)",
        ),
    ]


def bench_manova_and_hotelling_10k(rng: np.random.Generator) -> list[BenchRow]:
    w_mv = "multivar.manova (N=10k, p=15, K=3)"
    w_ht = "multivar.hotelling_t2_2samp (N=10k, p=15)"
    try:
        from statsmodels.multivariate.manova import MANOVA
        from statsmodels.stats.multivariate import test_mvmean_2indep
    except ImportError as exc:
        return [
            _skip_row(w_mv, "statsmodels.MANOVA", str(exc)),
            _skip_row(w_ht, "statsmodels.test_mvmean_2indep", str(exc)),
        ]

    n, p, n_grp = 10_000, 15, 3
    groups = np.repeat(np.arange(n_grp, dtype=np.int64), n // n_grp + 1)[:n]
    x_mv = np.ascontiguousarray(rng.normal(size=(n, p)) + 0.15 * groups[:, None])
    exog_mv = np.column_stack(
        [np.ones(n), (groups == 1).astype(float), (groups == 2).astype(float)]
    )
    hyp_l = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    t_so_mv, r_so_mv = _median_ms(
        lambda: so.multivar.manova(x_mv, groups),
        warmup=1,
        repeats=7,
    )
    t_sm_mv, r_sm_mv = _median_ms(
        lambda: MANOVA(x_mv, exog_mv).mv_test(hypotheses=[("g", hyp_l, None)]),
        warmup=1,
        repeats=7,
    )
    sm_tbl = r_sm_mv["g"]["stat"]
    diff_mv = float(
        max(
            abs(r_so_mv["wilks"]["value"] - float(sm_tbl.loc["Wilks' lambda", "Value"])),
            abs(r_so_mv["pillai"]["value"] - float(sm_tbl.loc["Pillai's trace", "Value"])),
            abs(
                r_so_mv["hotelling_lawley"]["value"]
                - float(sm_tbl.loc["Hotelling-Lawley trace", "Value"])
            ),
            abs(r_so_mv["roy"]["value"] - float(sm_tbl.loc["Roy's greatest root", "Value"])),
        )
    )

    x_h1 = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(5_000, p)))
    x_h2 = np.ascontiguousarray(rng.normal(0.08, 1.0, size=(5_000, p)))

    t_so_ht, r_so_ht = _median_ms(
        lambda: so.multivar.hotelling_t2_2samp(x_h1, x_h2),
        warmup=1,
        repeats=7,
    )
    t_sm_ht, r_sm_ht = _median_ms(
        lambda: test_mvmean_2indep(x_h1, x_h2),
        warmup=1,
        repeats=7,
    )
    diff_ht = float(
        max(
            abs(r_so_ht["t2_stat"] - float(r_sm_ht.t2)),
            abs(r_so_ht["f_stat"] - float(r_sm_ht.statistic)),
            abs(r_so_ht["p_value"] - float(r_sm_ht.pvalue)),
        )
    )

    return [
        _ok_row(
            workload=w_mv,
            oracle_name="statsmodels.MANOVA",
            statoxide_ms=t_so_mv,
            oracle_ms=t_sm_mv,
            max_abs_diff=diff_mv,
            note="raw-array MANOVA (no patsy); max diff across all 4 stats",
        ),
        _ok_row(
            workload=w_ht,
            oracle_name="statsmodels.test_mvmean_2indep",
            statoxide_ms=t_so_ht,
            oracle_ms=t_sm_ht,
            max_abs_diff=diff_ht,
            note="5k vs 5k two-sample Hotelling T^2; max(|ΔT2|, |ΔF|, |Δp|)",
        ),
    ]


# =============================================================================
# 2. `so-survival` Tier-A Benchmarks (vs `lifelines` & live R `survival`)
# =============================================================================


def bench_nelson_aalen_and_logrank_100k(rng: np.random.Generator) -> list[BenchRow]:
    w_na = "survival.nelson_aalen (N=100k)"
    w_lr = "survival.logrank_test (N=100k)"
    try:
        from lifelines import NelsonAalenFitter
        from lifelines.statistics import logrank_test as ll_logrank_test
    except ImportError as exc:
        return [
            _skip_row(w_na, "lifelines.NelsonAalenFitter", str(exc)),
            _skip_row(w_lr, "lifelines.logrank_test", str(exc)),
        ]

    n = 100_000
    t_na = np.round(rng.exponential(scale=3.0, size=n) * 100.0) / 100.0 + 0.01
    e_na = (rng.uniform(size=n) < 0.70).astype(float)

    t_so_na, r_so_na = _median_ms(
        lambda: so.survival.nelson_aalen(t_na, e_na),
        warmup=1,
        repeats=5,
    )
    t_ll_na, r_ll_na = _median_ms(
        lambda: NelsonAalenFitter(nelson_aalen_smoothing=False).fit(t_na, event_observed=e_na),
        warmup=1,
        repeats=5,
    )
    ll_ch = r_ll_na.cumulative_hazard_.reindex(r_so_na["timeline"]).to_numpy().ravel()
    diff_na = float(np.max(np.abs(r_so_na["cum_hazard"] - ll_ch)))

    g_lr = (rng.uniform(size=n) < 0.5).astype(np.int64)
    t_lr = (
        np.round(rng.exponential(scale=np.where(g_lr == 1, 3.5, 2.5), size=n) * 100.0) / 100.0
        + 0.01
    )
    e_lr = (rng.uniform(size=n) < 0.72).astype(float)
    m0, m1 = g_lr == 0, g_lr == 1
    t0_lr, t1_lr, e0_lr, e1_lr = t_lr[m0], t_lr[m1], e_lr[m0], e_lr[m1]

    t_so_lr, r_so_lr = _median_ms(
        lambda: so.survival.logrank_test(t_lr, e_lr, g_lr, weight="logrank"),
        warmup=1,
        repeats=5,
    )
    t_ll_lr, r_ll_lr = _median_ms(
        lambda: ll_logrank_test(t0_lr, t1_lr, e0_lr, e1_lr),
        warmup=1,
        repeats=5,
    )
    diff_lr = float(
        max(
            abs(r_so_lr["statistic"] - float(r_ll_lr.test_statistic)),
            abs(r_so_lr["p_value"] - float(r_ll_lr.p_value)),
        )
    )

    return [
        _ok_row(
            workload=w_na,
            oracle_name="lifelines.NelsonAalenFitter",
            statoxide_ms=t_so_na,
            oracle_ms=t_ll_na,
            max_abs_diff=diff_na,
            note="unsmoothed cumulative hazard + variance + CI",
        ),
        _ok_row(
            workload=w_lr,
            oracle_name="lifelines.logrank_test",
            statoxide_ms=t_so_lr,
            oracle_ms=t_ll_lr,
            max_abs_diff=diff_lr,
            note="pre-split lifelines inputs; max(|Δstat|, |Δp_value|)",
        ),
    ]


def bench_cox_ph_breslow_and_stratified_20k(rng: np.random.Generator) -> list[BenchRow]:
    w_br = "survival.fit_cox_ph Breslow (N=20k, p=10)"
    w_st = "survival.fit_cox_ph Stratified (N=20k, p=10)"

    n, p = 20_000, 10
    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    beta_true = np.linspace(-0.4, 0.4, p)
    t_surv = (
        np.round(rng.exponential(scale=np.exp(-(x @ beta_true)), size=n) * 200.0) / 200.0 + 0.005
    )
    e_surv = (rng.uniform(size=n) < 0.72).astype(float)
    strata = (np.arange(n) % 4).astype(np.int64)
    cols = [f"x{j}" for j in range(p)]

    rows: list[BenchRow] = []

    # 1. Breslow vs live R `survival::coxph(..., ties="breslow")` (pure R fit time)
    r_ver = _r_survival_version()
    try:
        import pandas as pd
    except ImportError as exc:
        pd = None
        pd_err = str(exc)
    else:
        pd_err = ""

    if r_ver is None:
        rows.append(_skip_row(w_br, "R survival::coxph (breslow)", "Rscript/survival"))
    elif pd is None:
        rows.append(_skip_row(w_br, "R survival::coxph (breslow)", pd_err))
    else:
        t_so_br, r_so_br = _median_ms(
            lambda: so.survival.fit_cox_ph(t_surv, e_surv, x, ties="breslow", tol=1e-9),
            warmup=1,
            repeats=5,
        )
        if not r_so_br["converged"]:
            raise RuntimeError(f"{w_br}: StatOxide Breslow Cox PH did not converge")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            df_r = pd.DataFrame(x, columns=cols)
            df_r["T"] = t_surv
            df_r["E"] = e_surv
            csv_path = td_path / "cox_breslow.csv"
            df_r.to_csv(csv_path, index=False)
            script_path = td_path / "bench_cox_breslow.R"
            script_path.write_text(
                """
library(survival)
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
ctrl <- coxph.control(eps = 1e-9, iter.max = 100)
fml <- as.formula(paste("Surv(T, E) ~", paste(paste0("x", 0:9), collapse = " + ")))
fit <- coxph(fml, data = d, ties = "breslow", control = ctrl)
times <- numeric(5)
for (i in 1:5) {
  t0 <- as.numeric(Sys.time())
  fit <- coxph(fml, data = d, ties = "breslow", control = ctrl)
  times[i] <- (as.numeric(Sys.time()) - t0) * 1000.0
}
cat(sprintf(
  '{"ms":%.6f,"coef":[%s]}\n',
  median(times),
  paste(sprintf("%.17g", as.numeric(coef(fit))), collapse = ",")
))
""",
                encoding="utf-8",
            )
            proc = subprocess.run(
                ["Rscript", "--vanilla", str(script_path), str(csv_path)],
                capture_output=True,
                text=True,
                timeout=60.0,
                check=True,
                env=os.environ.copy(),
            )
            r_out = json.loads(proc.stdout)

        diff_br = float(np.max(np.abs(r_so_br["coef"] - np.asarray(r_out["coef"], dtype=float))))
        rows.append(
            _ok_row(
                workload=w_br,
                oracle_name="R survival::coxph (breslow)",
                statoxide_ms=t_so_br,
                oracle_ms=float(r_out["ms"]),
                max_abs_diff=diff_br,
                note=f"pure R coxph() median of 5 (R survival {r_ver}); max|Δcoef|",
            )
        )

    # 2. Stratified Efron vs `lifelines.CoxPHFitter(strata=...)`
    try:
        import pandas as pd_ll
        from lifelines import CoxPHFitter
    except ImportError as exc:
        rows.append(_skip_row(w_st, "lifelines.CoxPHFitter (strata)", str(exc)))
    else:
        df_st = pd_ll.DataFrame(x, columns=cols)
        df_st["T"] = t_surv
        df_st["E"] = e_surv
        df_st["strata"] = strata

        t_so_st, r_so_st = _median_ms(
            lambda: so.survival.fit_cox_ph(
                t_surv, e_surv, x, ties="efron", strata=strata, tol=1e-9
            ),
            warmup=1,
            repeats=3,
        )
        t_ll_st, r_ll_st = _median_ms(
            lambda: CoxPHFitter().fit(df_st, duration_col="T", event_col="E", strata=["strata"]),
            warmup=1,
            repeats=3,
        )
        if not r_so_st["converged"]:
            raise RuntimeError(f"{w_st}: StatOxide Stratified Cox PH did not converge")
        diff_st = float(np.max(np.abs(r_so_st["coef"] - r_ll_st.params_.to_numpy())))
        rows.append(
            _ok_row(
                workload=w_st,
                oracle_name="lifelines.CoxPHFitter (strata)",
                statoxide_ms=t_so_st,
                oracle_ms=t_ll_st,
                max_abs_diff=diff_st,
                note="4 balanced strata, Efron ties; max|Δcoef|",
            )
        )

    return rows


def bench_cox_time_varying_10k(rng: np.random.Generator) -> BenchRow:
    workload = "survival.fit_cox_time_varying (N=10k iv, p=6)"
    oracle_name = "lifelines.CoxTimeVaryingFitter"
    try:
        import pandas as pd
        from lifelines import CoxTimeVaryingFitter
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n_subj, n_per, p = 2_500, 4, 6
    n_iv = n_subj * n_per
    ids = np.repeat(np.arange(n_subj, dtype=np.int64), n_per)
    dts = rng.exponential(0.8, size=(n_subj, n_per)) + 0.05
    stops = np.cumsum(dts, axis=1)
    starts = np.hstack([np.zeros((n_subj, 1)), stops[:, :-1]])
    x = np.ascontiguousarray(rng.normal(size=(n_iv, p)))
    events = np.zeros((n_subj, n_per), dtype=float)
    events[:, -1] = (rng.uniform(size=n_subj) < 0.72).astype(float)

    start_arr = np.ascontiguousarray(starts.ravel())
    stop_arr = np.ascontiguousarray(stops.ravel())
    event_arr = np.ascontiguousarray(events.ravel())

    df_tv = pd.DataFrame(x, columns=[f"x{j}" for j in range(p)])
    df_tv["id"] = ids
    df_tv["start"] = start_arr
    df_tv["stop"] = stop_arr
    df_tv["event"] = event_arr

    t_so, r_so = _median_ms(
        lambda: so.survival.fit_cox_time_varying(
            start_arr, stop_arr, event_arr, x, ties="efron", tol=1e-9
        ),
        warmup=1,
        repeats=3,
    )
    t_ll, r_ll = _median_ms(
        lambda: CoxTimeVaryingFitter().fit(
            df_tv, id_col="id", start_col="start", stop_col="stop", event_col="event"
        ),
        warmup=1,
        repeats=3,
    )
    if not r_so["converged"]:
        raise RuntimeError(f"{workload}: StatOxide time-varying Cox did not converge")

    diff = float(np.max(np.abs(r_so["coef"] - r_ll.params_.to_numpy())))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_ll,
        max_abs_diff=diff,
        note="Andersen-Gill counting process (2.5k subj x 4 iv, Efron); max|Δcoef|",
    )


def bench_aft_lognormal_loglogistic_10k(rng: np.random.Generator) -> list[BenchRow]:
    w_ln = "survival.fit_aft LogNormal (N=10k, p=8)"
    w_ll = "survival.fit_aft LogLogistic (N=10k, p=8)"
    try:
        import pandas as pd
        from lifelines import LogLogisticAFTFitter, LogNormalAFTFitter
    except ImportError as exc:
        return [
            _skip_row(w_ln, "lifelines.LogNormalAFTFitter", str(exc)),
            _skip_row(w_ll, "lifelines.LogLogisticAFTFitter", str(exc)),
        ]

    n, p = 10_000, 8
    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    beta_true = np.linspace(-0.3, 0.3, p)
    t_surv = np.exp(1.2 + x @ beta_true + 0.65 * rng.normal(size=n))
    e_surv = (rng.uniform(size=n) < 0.75).astype(float)
    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(x, columns=cols)
    df["T"] = t_surv
    df["E"] = e_surv

    t_so_ln, r_so_ln = _median_ms(
        lambda: so.survival.fit_aft(t_surv, e_surv, x, family="lognormal"),
        warmup=1,
        repeats=3,
    )
    t_ll_ln, r_ll_ln = _median_ms(
        lambda: LogNormalAFTFitter().fit(df, duration_col="T", event_col="E"),
        warmup=1,
        repeats=3,
    )
    if not r_so_ln["converged"]:
        raise RuntimeError(f"{w_ln}: StatOxide LogNormal AFT did not converge")

    ln_int = float(r_ll_ln.params_.loc[("mu_", "Intercept")])
    ln_coef = np.array([float(r_ll_ln.params_.loc[("mu_", c)]) for c in cols])
    ln_scale = float(math.exp(float(r_ll_ln.params_.loc[("sigma_", "Intercept")])))
    diff_ln = float(
        max(
            abs(float(r_so_ln["intercept"]) - ln_int),
            np.max(np.abs(r_so_ln["coef"] - ln_coef)),
            abs(float(r_so_ln["scale"]) - ln_scale),
        )
    )

    t_so_ll, r_so_ll = _median_ms(
        lambda: so.survival.fit_aft(t_surv, e_surv, x, family="loglogistic"),
        warmup=1,
        repeats=3,
    )
    t_ll_ll, r_ll_ll = _median_ms(
        lambda: LogLogisticAFTFitter().fit(df, duration_col="T", event_col="E"),
        warmup=1,
        repeats=3,
    )
    if not r_so_ll["converged"]:
        raise RuntimeError(f"{w_ll}: StatOxide LogLogistic AFT did not converge")

    ll_int = float(r_ll_ll.params_.loc[("alpha_", "Intercept")])
    ll_coef = np.array([float(r_ll_ll.params_.loc[("alpha_", c)]) for c in cols])
    ll_scale = float(math.exp(-float(r_ll_ll.params_.loc[("beta_", "Intercept")])))
    diff_ll = float(
        max(
            abs(float(r_so_ll["intercept"]) - ll_int),
            np.max(np.abs(r_so_ll["coef"] - ll_coef)),
            abs(float(r_so_ll["scale"]) - ll_scale),
        )
    )

    return [
        _ok_row(
            workload=w_ln,
            oracle_name="lifelines.LogNormalAFTFitter",
            statoxide_ms=t_so_ln,
            oracle_ms=t_ll_ln,
            max_abs_diff=diff_ln,
            note="LogNormal AFT MLE; max(|Δint|, |Δcoef|, |Δscale|)",
        ),
        _ok_row(
            workload=w_ll,
            oracle_name="lifelines.LogLogisticAFTFitter",
            statoxide_ms=t_so_ll,
            oracle_ms=t_ll_ll,
            max_abs_diff=diff_ll,
            note="LogLogistic AFT MLE; max(|Δint|, |Δcoef|, |Δscale|)",
        ),
    ]


def bench_aalen_johansen_20k(rng: np.random.Generator) -> BenchRow:
    workload = "survival.aalen_johansen (N=20k)"
    oracle_name = "lifelines.AalenJohansenFitter"
    try:
        from lifelines import AalenJohansenFitter
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n = 20_000
    # Continuous untied times so lifelines does not inject random tie-breaking jitter
    t_aj = rng.exponential(scale=3.0, size=n) + 0.01
    e_aj = rng.choice([0, 1, 2], size=n, p=[0.28, 0.42, 0.30]).astype(np.int64)

    t_so, r_so = _median_ms(
        lambda: so.survival.aalen_johansen(t_aj, e_aj, event_of_interest=1),
        warmup=1,
        repeats=3,
    )
    t_ll, r_ll = _median_ms(
        lambda: AalenJohansenFitter(calculate_variance=True).fit(t_aj, e_aj, event_of_interest=1),
        warmup=1,
        repeats=3,
    )
    idx_ll = r_ll.cumulative_density_.index.to_numpy()
    vals_ll = r_ll.cumulative_density_.to_numpy().ravel()
    pos = np.searchsorted(idx_ll, r_so["timeline"], side="right") - 1
    ll_cif = np.where(pos >= 0, vals_ll[np.maximum(pos, 0)], 0.0)
    diff = float(np.max(np.abs(r_so["cif"] - ll_cif)))

    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_ll,
        max_abs_diff=diff,
        note="untied competing-risk CIF + variance (zero jitter); max|ΔCIF|",
    )


def bench_fine_gray_3k(rng: np.random.Generator) -> BenchRow:
    workload = "survival.fit_fine_gray (N=3k, p=5)"
    oracle_name = "R survival::finegray+coxph"
    r_ver = _r_survival_version()
    if r_ver is None:
        return _skip_row(workload, oracle_name, "Rscript/survival")
    try:
        import pandas as pd
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 3_000, 5
    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    # Strictly untied times for exact Fine-Gray partial-likelihood identity vs R finegray()
    t_fg = rng.exponential(scale=np.exp(-(0.3 * x[:, 0] - 0.25 * x[:, 1])), size=n) + 0.01
    e_fg = rng.choice([0, 1, 2], size=n, p=[0.30, 0.40, 0.30]).astype(np.int64)

    t_so, r_so = _median_ms(
        lambda: so.survival.fit_fine_gray(t_fg, e_fg, x, event_of_interest=1, tol=1e-9),
        warmup=1,
        repeats=5,
    )
    if not r_so["converged"]:
        raise RuntimeError(f"{workload}: StatOxide Fine-Gray did not converge")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        df_fg = pd.DataFrame(x, columns=[f"x{j}" for j in range(p)])
        df_fg["time"] = t_fg
        df_fg["event"] = e_fg
        csv_path = td_path / "fg.csv"
        df_fg.to_csv(csv_path, index=False)
        script_path = td_path / "bench_fg.R"
        script_path.write_text(
            """
library(survival)
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
d$id <- seq_len(nrow(d))
d$status <- factor(d$event, levels = c(0, 1, 2), labels = c("censor", "c1", "c2"))
ctrl <- coxph.control(eps = 1e-9, iter.max = 100)
run_once <- function() {
  fgd <- finegray(Surv(time, status) ~ x0 + x1 + x2 + x3 + x4 + id, data = d, etype = "c1")
  coxph(Surv(fgstart, fgstop, fgstatus) ~ x0 + x1 + x2 + x3 + x4, data = fgd, weights = fgwt,
        ties = "breslow", cluster = id, control = ctrl)
}
fit <- run_once()
times <- numeric(3)
for (i in 1:3) {
  t0 <- as.numeric(Sys.time())
  fit <- run_once()
  times[i] <- (as.numeric(Sys.time()) - t0) * 1000.0
}
cat(sprintf(
  '{"ms":%.6f,"coef":[%s]}\n',
  median(times),
  paste(sprintf("%.17g", as.numeric(coef(fit))), collapse = ",")
))
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["Rscript", "--vanilla", str(script_path), str(csv_path)],
            capture_output=True,
            text=True,
            timeout=60.0,
            check=True,
            env=os.environ.copy(),
        )
        r_out = json.loads(proc.stdout)

    diff = float(np.max(np.abs(r_so["coef"] - np.asarray(r_out["coef"], dtype=float))))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=float(r_out["ms"]),
        max_abs_diff=diff,
        note=f"pure R finegray+coxph median of 3 (R survival {r_ver}); max|Δcoef|",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tier-A mature-rival benchmarks for StatOxide `so-multivar` and `so-survival`."
    )
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(202612)
    rows: list[BenchRow] = [
        bench_factor_analysis_5k(rng),
        bench_fast_ica_5k(rng),
        bench_pls2_5k(rng),
        bench_cca_5k(rng),
        *bench_lda_qda_10k(rng),
        *bench_oas_10k_dual_layout(rng),
        bench_graphical_lasso_2k(rng),
        *bench_evt_gev_gpd_10k(),
        *bench_manova_and_hotelling_10k(rng),
        *bench_nelson_aalen_and_logrank_100k(rng),
        *bench_cox_ph_breslow_and_stratified_20k(rng),
        bench_cox_time_varying_10k(rng),
        *bench_aft_lognormal_loglogistic_10k(rng),
        bench_aalen_johansen_20k(rng),
        bench_fine_gray_3k(rng),
    ]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": _pkg_version("scipy"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "statsmodels": _pkg_version("statsmodels"),
        "lifelines": _pkg_version("lifelines"),
        "r_survival": _r_survival_version(),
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

    print("StatOxide Tier-A Multivar & Survival Rival Benchmark Suite (release build)")
    print(
        f"statoxide={meta['statoxide']} | sklearn={meta['scikit_learn']} | "
        f"scipy={meta['scipy']} | statsmodels={meta['statsmodels']} | "
        f"lifelines={meta['lifelines']} | R survival={meta['r_survival']} | "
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
        f"| {'Workload':<48} | {'Oracle':<32} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = f"| {'-' * 48} | {'-' * 32} | {'-' * 14}:| {'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    print(header)
    print(sep)
    for r in rows:
        so_s = f"{r.statoxide_ms:14.3f}" if r.statoxide_ms is not None else f"{'SKIPPED':>14}"
        or_s = f"{r.oracle_ms:11.3f}" if r.oracle_ms is not None else f"{'SKIPPED':>11}"
        sp_s = f"{r.speedup:7.2f}x" if r.speedup is not None else f"{'N/A':>8}"
        df_s = f"{r.max_abs_diff:10.2e}" if r.max_abs_diff is not None else f"{'N/A':>10}"
        print(
            f"| {r.workload:<48} | {r.oracle_name:<32} | {so_s} | {or_s} | {sp_s} | {df_s} | {r.note} |"
        )


if __name__ == "__main__":
    main()
