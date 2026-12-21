"""Tier-A mature-rival paired benchmarks for learners, causal, bayes, linalg, and optim.

Closes remaining Tier-A mature-rival paired benchmark gaps across `so-learners`,
`so-causal`, `so-bayes`, `so-linalg`, and `so-optim`, pairing every workload
head-to-head against a mature external rival (`scikit-learn`, `lightgbm`, `econml`,
`doubleml`, `pymc`, `arviz`, `scipy`, `clarabel`) on identical inputs, tolerances,
and pinned thread budgets, reporting both wall-clock speedup and `max_abs_diff`.

Covers:
  - `learners`: `fit_hist_gbdt_classifier` (vs sklearn & LightGBM),
    `fit_random_forest_classifier` (vs sklearn), `fit_decision_tree_regressor` &
    `fit_decision_tree_classifier` (vs sklearn), `fit_grf_regression_forest` &
    `fit_grf_causal_forest` (vs EconML GRF), `fit_penalized_logit_learner` (vs sklearn)
  - `causal`: `fit_dml_pliv` & `fit_dml_iivm` (vs DoubleML), `fit_dr_learner`,
    `fit_t_learner`, `fit_x_learner` (vs EconML)
  - `bayes`: `ModelBuilder` + `fit_advi` (vs PyMC ADVI), `fit_laplace` (vs SciPy BFGS
    + analytic Hessian covariance), `r_hat` & `ess_tail` (vs ArviZ), `waic` (vs SciPy
    `logsumexp` vectorized Watanabe WAIC; ArviZ 1.3 removed `az.waic`)
  - `linalg`: `col_piv_qr_ls`, `svd`, `cholesky_solve`, `sym_eig` — BOTH C-order
    (`RowMajor`) and F-order (`ColMajor`) inputs vs `scipy.linalg`
  - `optim`: `solve_lp` (vs SciPy HiGHS), `solve_qp` (vs Clarabel)

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \\
      RAYON_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \\
      uv run --project benches --no-sync python \\
      benches/bench_rivals_tier_a_causal_learners_bayes.py --threads 4
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import json
import logging
import math
import os
import platform
import statistics
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_THREAD_ENV_VARS: tuple[str, ...] = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _extract_cli_threads(argv: list[str]) -> int | None:
    """Read `--threads N` / `--threads=N` before importing native extensions."""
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


_CLI_THREADS = _extract_cli_threads(sys.argv[1:])
if _CLI_THREADS is not None:
    for _env_var in _THREAD_ENV_VARS:
        os.environ[_env_var] = str(_CLI_THREADS)
else:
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


def _expit(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


# =============================================================================
# 1. ML Learners (`so.learners` vs sklearn / LightGBM / EconML GRF)
# =============================================================================


def bench_hist_gbdt_classifier(
    rng: np.random.Generator, *, threads: int, quick: bool
) -> list[BenchRow]:
    n, p, n_trees = (4_000, 15, 40) if quick else (20_000, 20, 100)
    n_te = 500 if quick else 1_000
    repeats = 2 if quick else 3
    tag = f"({n // 1000}k, p={p}, {n_trees}t)"
    w_name = f"learners.fit_hist_gbdt_clf {tag}"

    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    logits = 1.5 * np.sin(x[:, 0]) + 1.2 * x[:, 1] - 0.9 * x[:, 2] + 0.6 * x[:, 3] * x[:, 4]
    y = (rng.uniform(size=n) < _expit(logits)).astype(np.float64)
    y_int = y.astype(np.int64)

    x_te = np.ascontiguousarray(rng.normal(size=(n_te, p)))
    logits_te = (
        1.5 * np.sin(x_te[:, 0])
        + 1.2 * x_te[:, 1]
        - 0.9 * x_te[:, 2]
        + 0.6 * x_te[:, 3] * x_te[:, 4]
    )
    y_te = (rng.uniform(size=n_te) < _expit(logits_te)).astype(np.int64)

    t_so, m_so = _median_ms(
        lambda: so.learners.fit_hist_gbdt_classifier(
            x,
            y,
            n_estimators=n_trees,
            learning_rate=0.1,
            max_leaves=31,
            min_samples_leaf=20,
            l2_reg=1.0,
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    p_so = m_so.predict_proba(x_te)

    rows: list[BenchRow] = []
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import roc_auc_score
    except ImportError as exc:
        rows.append(_skip_row(w_name, "sklearn.HistGBDTClassifier", str(exc)))
    else:
        t_sk, m_sk = _median_ms(
            lambda: HistGradientBoostingClassifier(
                max_iter=n_trees,
                learning_rate=0.1,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=42,
            ).fit(x, y_int),
            warmup=1,
            repeats=repeats,
        )
        auc_so = float(roc_auc_score(y_te, p_so))
        auc_sk = float(roc_auc_score(y_te, m_sk.predict_proba(x_te)[:, 1]))
        rows.append(
            _ok_row(
                workload=w_name,
                oracle_name="sklearn.HistGBDTClassifier",
                statoxide_ms=t_so,
                oracle_ms=t_sk,
                max_abs_diff=abs(auc_so - auc_sk),
                note=f"|ΔAUC|; AUC={auc_so:.4f} vs {auc_sk:.4f}",
            )
        )

    try:
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
    except ImportError as exc:
        rows.append(_skip_row(w_name, "lightgbm.LGBMClassifier", str(exc)))
    else:
        t_lgb, m_lgb = _median_ms(
            lambda: lgb.LGBMClassifier(
                n_estimators=n_trees,
                learning_rate=0.1,
                num_leaves=31,
                min_child_samples=20,
                reg_lambda=1.0,
                n_jobs=threads,
                verbose=-1,
                random_state=42,
            ).fit(x, y_int),
            warmup=1,
            repeats=repeats,
        )
        auc_so = float(roc_auc_score(y_te, p_so))
        auc_lgb = float(roc_auc_score(y_te, m_lgb.predict_proba(x_te)[:, 1]))
        rows.append(
            _ok_row(
                workload=w_name,
                oracle_name=f"lightgbm.LGBMClf (n_jobs={threads})",
                statoxide_ms=t_so,
                oracle_ms=t_lgb,
                max_abs_diff=abs(auc_so - auc_lgb),
                note=f"|ΔAUC|; AUC={auc_so:.4f} vs {auc_lgb:.4f}",
            )
        )
    return rows


def bench_rf_classifier(rng: np.random.Generator, *, threads: int, quick: bool) -> BenchRow:
    n, p, n_trees = (1_500, 10, 40) if quick else (5_000, 15, 100)
    mf = 4 if quick else 5
    repeats = 2 if quick else 3
    workload = f"learners.fit_rf_clf ({n / 1000:.1f}k, p={p}, {n_trees}t)"
    oracle_name = f"sklearn.RFClassifier (n_jobs={threads})"
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import roc_auc_score
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    y = (
        rng.uniform(size=n) < _expit(1.6 * np.sin(x[:, 0]) + 1.1 * x[:, 1] - 0.9 * x[:, 2])
    ).astype(np.float64)
    y_int = y.astype(np.int64)
    x_te = np.ascontiguousarray(rng.normal(size=(500, p)))
    y_te = (
        rng.uniform(size=500)
        < _expit(1.6 * np.sin(x_te[:, 0]) + 1.1 * x_te[:, 1] - 0.9 * x_te[:, 2])
    ).astype(np.int64)

    t_so, m_so = _median_ms(
        lambda: so.learners.fit_random_forest_classifier(
            x,
            y,
            n_trees=n_trees,
            criterion="gini",
            min_samples_leaf=5,
            max_features=mf,
            honesty=False,
            sample_fraction=0.632,
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    t_sk, m_sk = _median_ms(
        lambda: RandomForestClassifier(
            n_estimators=n_trees,
            criterion="gini",
            min_samples_leaf=5,
            max_features=mf,
            n_jobs=threads,
            random_state=42,
        ).fit(x, y_int),
        warmup=1,
        repeats=repeats,
    )

    auc_so = float(roc_auc_score(y_te, m_so.predict_proba(x_te)))
    auc_sk = float(roc_auc_score(y_te, m_sk.predict_proba(x_te)[:, 1]))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sk,
        max_abs_diff=abs(auc_so - auc_sk),
        note=f"|ΔAUC|; Breiman mf={mf}, AUC={auc_so:.4f} vs {auc_sk:.4f}",
    )


def bench_cart_trees(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n, p, depth = (4_000, 10, 6) if quick else (20_000, 15, 8)
    repeats = 3 if quick else 5
    w_reg = f"learners.fit_cart_reg ({n // 1000}k, p={p}, d={depth})"
    w_clf = f"learners.fit_cart_clf ({n // 1000}k, p={p}, d={depth})"
    try:
        from sklearn.metrics import roc_auc_score
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    except ImportError as exc:
        return [
            _skip_row(w_reg, "sklearn.DecisionTreeRegressor", str(exc)),
            _skip_row(w_clf, "sklearn.DecisionTreeClassifier", str(exc)),
        ]

    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    y_reg = 2.0 * np.sin(x[:, 0]) + 1.5 * x[:, 1] - x[:, 2] + rng.normal(0.0, 0.5, size=n)
    y_clf = (rng.uniform(size=n) < _expit(1.5 * x[:, 0] - 1.2 * x[:, 1] + 0.8 * x[:, 2])).astype(
        np.float64
    )
    y_clf_int = y_clf.astype(np.int64)

    x_te = np.ascontiguousarray(rng.normal(size=(500, p)))
    y_reg_te = (
        2.0 * np.sin(x_te[:, 0]) + 1.5 * x_te[:, 1] - x_te[:, 2] + rng.normal(0.0, 0.5, size=500)
    )
    y_clf_te = (
        rng.uniform(size=500) < _expit(1.5 * x_te[:, 0] - 1.2 * x_te[:, 1] + 0.8 * x_te[:, 2])
    ).astype(np.int64)

    t_so_r, m_so_r = _median_ms(
        lambda: so.learners.fit_decision_tree_regressor(
            x, y_reg, max_depth=depth, min_samples_leaf=10, seed=42
        ),
        warmup=1,
        repeats=repeats,
    )
    t_sk_r, m_sk_r = _median_ms(
        lambda: DecisionTreeRegressor(max_depth=depth, min_samples_leaf=10, random_state=42).fit(
            x, y_reg
        ),
        warmup=1,
        repeats=repeats,
    )
    pred_so_r = m_so_r.predict(x_te)
    pred_sk_r = m_sk_r.predict(x_te)
    diff_r = float(np.max(np.abs(pred_so_r - pred_sk_r)))
    rmse_so_r = float(np.sqrt(np.mean((y_reg_te - pred_so_r) ** 2)))
    rmse_sk_r = float(np.sqrt(np.mean((y_reg_te - pred_sk_r) ** 2)))

    t_so_c, m_so_c = _median_ms(
        lambda: so.learners.fit_decision_tree_classifier(
            x, y_clf, criterion="gini", max_depth=depth, min_samples_leaf=10, seed=42
        ),
        warmup=1,
        repeats=repeats,
    )
    t_sk_c, m_sk_c = _median_ms(
        lambda: DecisionTreeClassifier(
            criterion="gini", max_depth=depth, min_samples_leaf=10, random_state=42
        ).fit(x, y_clf_int),
        warmup=1,
        repeats=repeats,
    )
    prob_so_c = m_so_c.predict_proba(x_te)
    prob_sk_c = m_sk_c.predict_proba(x_te)[:, 1]
    diff_c = float(np.max(np.abs(prob_so_c - prob_sk_c)))
    exact_c = int(np.sum(np.abs(prob_so_c - prob_sk_c) <= 1e-11))
    auc_so_c = float(roc_auc_score(y_clf_te, prob_so_c))
    auc_sk_c = float(roc_auc_score(y_clf_te, prob_sk_c))

    return [
        _ok_row(
            workload=w_reg,
            oracle_name="sklearn.DecisionTreeRegressor",
            statoxide_ms=t_so_r,
            oracle_ms=t_sk_r,
            max_abs_diff=diff_r,
            note=f"max |Δpred|; leaves={m_so_r.n_leaves} vs {m_sk_r.get_n_leaves()}, "
            f"RMSE={rmse_so_r:.3f} vs {rmse_sk_r:.3f}",
        ),
        _ok_row(
            workload=w_clf,
            oracle_name="sklearn.DecisionTreeClassifier",
            statoxide_ms=t_so_c,
            oracle_ms=t_sk_c,
            max_abs_diff=diff_c,
            note=f"max |Δproba| ({exact_c}/{len(prob_so_c)} <=1e-11); "
            f"leaves={m_so_c.n_leaves} vs {m_sk_c.get_n_leaves()}, "
            f"AUC={auc_so_c:.4f} vs {auc_sk_c:.4f}",
        ),
    ]


def bench_grf_forests(rng: np.random.Generator, *, threads: int, quick: bool) -> list[BenchRow]:
    n, p, n_trees = (800, 6, 40) if quick else (2_000, 8, 100)
    num_groups = n_trees // 4  # matches EconML default subforest_size=4
    repeats = 2 if quick else 3
    w_reg = f"learners.fit_grf_regression ({n / 1000:.1f}k, p={p}, {n_trees}t)"
    w_cf = f"learners.fit_grf_causal ({n / 1000:.1f}k, p={p}, {n_trees}t)"
    try:
        from econml.grf import CausalForest, RegressionForest
    except ImportError as exc:
        return [
            _skip_row(w_reg, "econml.grf.RegressionForest", str(exc)),
            _skip_row(w_cf, "econml.grf.CausalForest", str(exc)),
        ]

    x = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(n, p)))
    x_te = np.ascontiguousarray(rng.uniform(-0.85, 0.85, size=(200, p)))

    # 1. GRF Regression Forest
    f_true = 2.0 * x[:, 0] + np.cos(np.pi * x[:, 1])
    f_te = 2.0 * x_te[:, 0] + np.cos(np.pi * x_te[:, 1])
    y_reg = f_true + rng.normal(0.0, 0.5, size=n)

    t_so_r, m_so_r = _median_ms(
        lambda: so.learners.fit_grf_regression_forest(
            x,
            y_reg,
            n_trees=n_trees,
            sample_fraction=0.5,
            honesty=True,
            honesty_fraction=0.5,
            min_node_size=5,
            num_groups=num_groups,
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    t_em_r, m_em_r = _median_ms(
        lambda: RegressionForest(
            n_estimators=n_trees,
            min_samples_leaf=5,
            max_samples=0.5,
            honest=True,
            inference=True,
            subforest_size=4,
            n_jobs=threads,
            random_state=42,
        ).fit(x, y_reg),
        warmup=1,
        repeats=repeats,
    )
    p_so_r = m_so_r.predict_point(x_te)
    p_em_r = m_em_r.predict(x_te).ravel()
    rmse_so_r = float(np.sqrt(np.mean((p_so_r - f_te) ** 2)))
    rmse_em_r = float(np.sqrt(np.mean((p_em_r - f_te) ** 2)))
    corr_r = float(np.corrcoef(p_so_r, p_em_r)[0, 1])

    # 2. GRF Causal Forest (randomized treatment, pre-centered 1-forest vs 1-forest)
    w_bin = (rng.uniform(size=n) < 0.5).astype(np.float64)
    tau_tr = 1.5 + 1.2 * x[:, 0] - 0.6 * x[:, 1]
    tau_te = 1.5 + 1.2 * x_te[:, 0] - 0.6 * x_te[:, 1]
    y_cf = 1.0 + 0.8 * x[:, 2] + tau_tr * w_bin + rng.normal(0.0, 0.5, size=n)
    y_hat = np.full(n, float(np.mean(y_cf)), dtype=np.float64)
    w_hat = np.full(n, 0.5, dtype=np.float64)

    t_so_c, m_so_c = _median_ms(
        lambda: so.learners.fit_grf_causal_forest(
            x,
            y_cf,
            w_bin,
            y_hat=y_hat,
            w_hat=w_hat,
            n_trees=n_trees,
            sample_fraction=0.5,
            honesty=True,
            honesty_fraction=0.5,
            min_node_size=5,
            num_groups=num_groups,
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    t_em_c, m_em_c = _median_ms(
        lambda: CausalForest(
            n_estimators=n_trees,
            min_samples_leaf=5,
            max_samples=0.5,
            honest=True,
            inference=True,
            subforest_size=4,
            n_jobs=threads,
            random_state=42,
        ).fit(x, w_bin, y_cf),
        warmup=1,
        repeats=repeats,
    )
    p_so_c = m_so_c.predict_point(x_te)
    p_em_c = m_em_c.predict(x_te).ravel()
    rmse_so_c = float(np.sqrt(np.mean((p_so_c - tau_te) ** 2)))
    rmse_em_c = float(np.sqrt(np.mean((p_em_c - tau_te) ** 2)))
    corr_c = float(np.corrcoef(p_so_c, p_em_c)[0, 1])

    return [
        _ok_row(
            workload=w_reg,
            oracle_name=f"econml.grf.RegressionForest (j={threads})",
            statoxide_ms=t_so_r,
            oracle_ms=t_em_r,
            max_abs_diff=abs(rmse_so_r - rmse_em_r),
            note=f"|ΔRMSE|; {rmse_so_r:.3f} vs {rmse_em_r:.3f}, r={corr_r:.4f}",
        ),
        _ok_row(
            workload=w_cf,
            oracle_name=f"econml.grf.CausalForest (j={threads})",
            statoxide_ms=t_so_c,
            oracle_ms=t_em_c,
            max_abs_diff=abs(rmse_so_c - rmse_em_c),
            note=f"|ΔCATE-RMSE| (1-forest pre-centered); {rmse_so_c:.3f} vs {rmse_em_c:.3f}, "
            f"r={corr_c:.4f}",
        ),
    ]


def bench_penalized_logit(rng: np.random.Generator, *, quick: bool) -> BenchRow:
    n, p = (5_000, 20) if quick else (20_000, 30)
    repeats = 3 if quick else 5
    lam, tol = 1e-3, 1e-8
    workload = f"learners.fit_penalized_logit ({n // 1000}k, p={p}, L2)"
    oracle_name = "sklearn.LogisticRegression (LBFGS)"
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    beta_true = np.zeros(p)
    beta_true[:8] = rng.normal(scale=0.6, size=8)
    y = (rng.uniform(size=n) < _expit(-0.2 + x @ beta_true)).astype(np.float64)
    y_int = y.astype(np.int64)
    c_sk = 1.0 / (n * lam)

    t_so, m_so = _median_ms(
        lambda: so.learners.fit_penalized_logit_learner(
            x, y, lam=lam, alpha=0.0, fit_intercept=True, tol=tol, max_iter=500
        ),
        warmup=1,
        repeats=repeats,
    )
    t_sk, m_sk = _median_ms(
        lambda: LogisticRegression(C=c_sk, tol=tol, max_iter=500, solver="lbfgs").fit(x, y_int),
        warmup=1,
        repeats=repeats,
    )
    diff = float(
        max(
            np.max(np.abs(m_so.coef - m_sk.coef_[0])),
            abs(float(m_so.intercept) - float(m_sk.intercept_[0])),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sk,
        max_abs_diff=diff,
        note=f"C=1/(n*lam), tol={tol:.0e}, iters={m_so.iterations} vs {int(m_sk.n_iter_[0])}",
    )


# =============================================================================
# 2. Causal Inference (`so.causal` vs DoubleML / EconML)
# =============================================================================


def bench_dml_pliv_iivm(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n, p, n_folds = (1_500, 10, 3) if quick else (5_000, 15, 5)
    repeats = 2 if quick else 5
    w_pliv = f"causal.fit_dml_pliv ({n / 1000:.1f}k, p={p}, {n_folds}-fold)"
    w_iivm = f"causal.fit_dml_iivm ({n / 1000:.1f}k, p={p}, {n_folds}-fold)"
    try:
        import doubleml as dml
        import pandas as pd
        from sklearn.linear_model import LogisticRegression, Ridge
    except ImportError as exc:
        return [
            _skip_row(w_pliv, "doubleml.DoubleMLPLIV (Ridge)", str(exc)),
            _skip_row(w_iivm, "doubleml.DoubleMLIIVM (R/Log)", str(exc)),
        ]

    # 1. PLIV (continuous instrument & treatment)
    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    z_cont = 0.5 * x[:, 0] + rng.normal(0.0, 1.0, size=n)
    u_conf = rng.normal(0.0, 0.7, size=n)
    d_cont = 0.9 * z_cont + 0.4 * x[:, 1] + 0.6 * u_conf + rng.normal(0.0, 0.5, size=n)
    y_pliv = (
        1.8 * d_cont
        + 1.2 * x[:, 0]
        - 0.8 * x[:, 1]
        + 0.5 * x[:, 2]
        + u_conf
        + rng.normal(0.0, 0.5, size=n)
    )
    df_pliv = pd.DataFrame(x, columns=[f"x{j}" for j in range(p)])
    df_pliv["y"], df_pliv["d"], df_pliv["z"] = y_pliv, d_cont, z_cont
    dml_pliv_data = dml.DoubleMLData(df_pliv, y_col="y", d_cols="d", z_cols="z")

    t_so_pliv, r_so_pliv = _median_ms(
        lambda: so.causal.fit_dml_pliv(
            y_pliv,
            d_cont,
            z_cont,
            x,
            ml_l={"kind": "ridge", "alpha": 1.0},
            ml_m={"kind": "ridge", "alpha": 1.0},
            ml_r={"kind": "ridge", "alpha": 1.0},
            n_folds=n_folds,
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    t_or_pliv, r_or_pliv = _median_ms(
        lambda: dml.DoubleMLPLIV(
            dml_pliv_data,
            ml_l=Ridge(alpha=1.0),
            ml_m=Ridge(alpha=1.0),
            ml_r=Ridge(alpha=1.0),
            n_folds=n_folds,
        ).fit(),
        warmup=1,
        repeats=repeats,
    )
    diff_pliv = abs(float(r_so_pliv["coef"][0]) - float(r_or_pliv.coef[0]))
    se_diff_pliv = abs(float(r_so_pliv["se"][0]) - float(r_or_pliv.se[0]))

    # 2. IIVM (binary instrument & binary treatment)
    z_bin = (rng.uniform(size=n) < _expit(0.4 * x[:, 0] - 0.3 * x[:, 1])).astype(np.float64)
    d_bin = (
        (0.9 * z_bin + 0.3 * x[:, 1] + 0.5 * u_conf + rng.normal(0.0, 0.4, size=n)) > 0.4
    ).astype(np.float64)
    y_iivm = 2.2 * d_bin + 0.8 * x[:, 0] - 0.5 * x[:, 1] + u_conf + rng.normal(0.0, 0.5, size=n)
    df_iivm = pd.DataFrame(x, columns=[f"x{j}" for j in range(p)])
    df_iivm["y"], df_iivm["d"], df_iivm["z"] = y_iivm, d_bin, z_bin
    dml_iivm_data = dml.DoubleMLData(df_iivm, y_col="y", d_cols="d", z_cols="z")
    n_train = n * (n_folds - 1) / n_folds

    t_so_iivm, r_so_iivm = _median_ms(
        lambda: so.causal.fit_dml_iivm(
            y_iivm,
            d_bin,
            z_bin,
            x,
            ml_g={"kind": "ridge", "alpha": 1.0},
            ml_m={"kind": "logit", "lambda": 1.0 / n_train},
            ml_r={"kind": "logit", "lambda": 1.0 / n_train},
            n_folds=n_folds,
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    t_or_iivm, r_or_iivm = _median_ms(
        lambda: dml.DoubleMLIIVM(
            dml_iivm_data,
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0),
            ml_r=LogisticRegression(C=1.0),
            n_folds=n_folds,
        ).fit(),
        warmup=1,
        repeats=repeats,
    )
    diff_iivm = abs(float(r_so_iivm["coef"][0]) - float(r_or_iivm.coef[0]))
    se_diff_iivm = abs(float(r_so_iivm["se"][0]) - float(r_or_iivm.se[0]))

    return [
        _ok_row(
            workload=w_pliv,
            oracle_name="doubleml.DoubleMLPLIV (Ridge)",
            statoxide_ms=t_so_pliv,
            oracle_ms=t_or_pliv,
            max_abs_diff=diff_pliv,
            note=f"|Δcoef| (|ΔSE|={se_diff_pliv:.2e}); pure-Rust Ridge x3",
        ),
        _ok_row(
            workload=w_iivm,
            oracle_name="doubleml.DoubleMLIIVM (R/Log)",
            statoxide_ms=t_so_iivm,
            oracle_ms=t_or_iivm,
            max_abs_diff=diff_iivm,
            note=f"|ΔLATE| (|ΔSE|={se_diff_iivm:.2e}); pure-Rust Ridge+Logit",
        ),
    ]


def bench_dr_and_metalearners(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_dr, p_dr, n_folds = (1_500, 8, 3) if quick else (5_000, 12, 5)
    n_m, p_m = (2_500, 12) if quick else (10_000, 20)
    repeats = 2 if quick else 5
    w_dr = f"causal.fit_dr_learner ({n_dr / 1000:.1f}k, p={p_dr}, {n_folds}-fold)"
    w_t = f"causal.fit_t_learner ({n_m / 1000:.1f}k, p={p_m})"
    w_x = f"causal.fit_x_learner ({n_m / 1000:.1f}k, p={p_m})"
    try:
        from econml.dr import DRLearner
        from econml.metalearners import TLearner, XLearner
        from econml.sklearn_extensions.linear_model import StatsModelsLinearRegression
        from sklearn.linear_model import LogisticRegression, Ridge
    except ImportError as exc:
        return [
            _skip_row(w_dr, "econml.dr.DRLearner", str(exc)),
            _skip_row(w_t, "econml.metalearners.TLearner", str(exc)),
            _skip_row(w_x, "econml.metalearners.XLearner", str(exc)),
        ]

    # 1. DR-Learner
    x_dr = np.ascontiguousarray(rng.normal(size=(n_dr, p_dr)))
    d_dr = (rng.uniform(size=n_dr) < _expit(0.5 * x_dr[:, 0] - 0.4 * x_dr[:, 1])).astype(np.float64)
    tau_dr = 1.5 + 0.9 * x_dr[:, 0] - 0.6 * x_dr[:, 1]
    y_dr = tau_dr * d_dr + 1.0 * x_dr[:, 0] - 0.5 * x_dr[:, 1] + rng.normal(0.0, 0.6, size=n_dr)
    x_dr_te = np.ascontiguousarray(rng.normal(size=(200, p_dr)))
    n_tr_dr = n_dr * (n_folds - 1) / n_folds

    t_so_dr, m_so_dr = _median_ms(
        lambda: so.causal.fit_dr_learner(
            y_dr,
            d_dr,
            x_dr,
            ml_y={"kind": "ridge", "alpha": 1.0},
            ml_m={"kind": "logit", "lambda": 1.0 / n_tr_dr},
            final_model="linear",
            n_folds=n_folds,
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    t_em_dr, m_em_dr = _median_ms(
        lambda: DRLearner(
            model_propensity=LogisticRegression(C=1.0),
            model_regression=Ridge(alpha=1.0),
            model_final=StatsModelsLinearRegression(),
            cv=n_folds,
            random_state=42,
        ).fit(y_dr, d_dr, X=x_dr),
        warmup=1,
        repeats=repeats,
    )
    eff_so_dr = m_so_dr.effect(x_dr_te)
    eff_em_dr = m_em_dr.effect(x_dr_te)
    ate_diff_dr = abs(float(m_so_dr.ate) - float(m_em_dr.ate(x_dr)))
    cate_diff_dr = float(np.max(np.abs(eff_so_dr - eff_em_dr)))

    # 2. T-Learner & X-Learner
    x_m = np.ascontiguousarray(rng.normal(size=(n_m, p_m)))
    d_m = (rng.uniform(size=n_m) < _expit(0.5 * x_m[:, 0] - 0.4 * x_m[:, 1])).astype(np.float64)
    tau_m = 1.5 + 0.9 * x_m[:, 0] - 0.6 * x_m[:, 1]
    y_m = tau_m * d_m + 1.0 * x_m[:, 0] - 0.5 * x_m[:, 1] + rng.normal(0.0, 0.6, size=n_m)
    x_m_te = np.ascontiguousarray(rng.normal(size=(200, p_m)))

    t_so_t, m_so_t = _median_ms(
        lambda: so.causal.fit_t_learner(
            y_m,
            d_m,
            x_m,
            ml_0={"kind": "ridge", "alpha": 1.0},
            ml_1={"kind": "ridge", "alpha": 1.0},
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    t_em_t, m_em_t = _median_ms(
        lambda: TLearner(models=Ridge(alpha=1.0)).fit(y_m, d_m, X=x_m),
        warmup=1,
        repeats=repeats,
    )
    diff_t = float(np.max(np.abs(m_so_t.effect(x_m_te) - m_em_t.effect(x_m_te))))

    t_so_x, m_so_x = _median_ms(
        lambda: so.causal.fit_x_learner(
            y_m,
            d_m,
            x_m,
            ml_0={"kind": "ridge", "alpha": 1.0},
            ml_1={"kind": "ridge", "alpha": 1.0},
            cate_0={"kind": "ridge", "alpha": 1.0},
            cate_1={"kind": "ridge", "alpha": 1.0},
            ml_m={"kind": "logit", "lambda": 1.0 / n_m},
            seed=42,
        ),
        warmup=1,
        repeats=repeats,
    )
    t_em_x, m_em_x = _median_ms(
        lambda: XLearner(
            models=Ridge(alpha=1.0),
            cate_models=Ridge(alpha=1.0),
            propensity_model=LogisticRegression(C=1.0),
        ).fit(y_m, d_m, X=x_m),
        warmup=1,
        repeats=repeats,
    )
    diff_x = float(np.max(np.abs(m_so_x.effect(x_m_te) - m_em_x.effect(x_m_te))))

    return [
        _ok_row(
            workload=w_dr,
            oracle_name="econml.dr.DRLearner",
            statoxide_ms=t_so_dr,
            oracle_ms=t_em_dr,
            max_abs_diff=cate_diff_dr,
            note=f"max |ΔCATE| (|ΔATE|={ate_diff_dr:.2e}); Ridge+Logit+Linear",
        ),
        _ok_row(
            workload=w_t,
            oracle_name="econml.metalearners.TLearner",
            statoxide_ms=t_so_t,
            oracle_ms=t_em_t,
            max_abs_diff=diff_t,
            note="max |ΔCATE|; pure-Rust Ridge vs sklearn Ridge",
        ),
        _ok_row(
            workload=w_x,
            oracle_name="econml.metalearners.XLearner",
            statoxide_ms=t_so_x,
            oracle_ms=t_em_x,
            max_abs_diff=diff_x,
            note="max |ΔCATE|; pure-Rust Ridge+Logit vs sklearn",
        ),
    ]


# =============================================================================
# 3. Bayesian Inference & Diagnostics (`so.bayes` vs PyMC / SciPy / ArviZ)
# =============================================================================


def bench_bayes_advi(rng: np.random.Generator, *, quick: bool) -> BenchRow:
    n, p = (200, 3) if quick else (500, 5)
    n_iter = 1_000 if quick else 2_000
    n_draws = 500 if quick else 1_000
    repeats_so = 2 if quick else 3
    repeats_pm = 1 if quick else 2
    workload = f"bayes.fit_advi LinReg (N={n}, p={p}, {n_iter}it)"
    oracle_name = "pymc.fit (ADVI, Adam)"
    try:
        import pymc as pm
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    beta_true = np.linspace(1.2, -0.8, p)
    y = 0.7 + x @ beta_true + rng.normal(0.0, 0.9, size=n)

    def run_so() -> dict[str, Any]:
        mb = so.bayes.ModelBuilder()
        a_v = mb.normal("intercept", 0.0, 5.0)
        b_v = mb.normal_vec("beta", p, 0.0, 3.0)
        s_v = mb.half_normal("sigma", 3.0)
        mb.observe_linear_normal("y", x, b_v, s_v, y, intercept=a_v)
        # tol=1e-12 keeps full n_iter budget matching PyMC's fixed n_iter run.
        return mb.compile().fit_advi(
            mode="mean_field",
            n_iter=n_iter,
            n_mc_samples=4,
            lr=0.05,
            n_draws=n_draws,
            tol=1e-12,
            seed=42,
        )

    def run_pm() -> Any:
        logging.getLogger("pymc").setLevel(logging.ERROR)
        with contextlib.redirect_stdout(io.StringIO()), pm.Model():
            pa = pm.Normal("intercept", 0.0, 5.0)
            pb = pm.Normal("beta", 0.0, 3.0, shape=p)
            ps = pm.HalfNormal("sigma", 3.0)
            pm.Normal("y", mu=pa + pm.math.dot(x, pb), sigma=ps, observed=y)
            approx = pm.fit(
                n=n_iter,
                method="advi",
                obj_optimizer=pm.adam(learning_rate=0.05),
                obj_n_mc=4,
                random_seed=42,
                progressbar=False,
            )
            return approx.sample(n_draws, random_seed=42)

    t_so, res_so = _median_ms(run_so, warmup=1, repeats=repeats_so)
    # 1 warmup call warms PyTensor's C cache in full mode; skip warmup in --quick to stay fast.
    t_pm, id_pm = _median_ms(run_pm, warmup=0 if quick else 1, repeats=repeats_pm)

    post_so = res_so["idata"].posterior()
    diffs = [
        abs(float(np.mean(post_so["intercept"])) - float(id_pm.posterior["intercept"].mean())),
        abs(float(np.mean(post_so["sigma"])) - float(id_pm.posterior["sigma"].mean())),
    ] + [
        abs(
            float(np.mean(post_so[f"beta[{j}]"]))
            - float(id_pm.posterior["beta"].values[:, :, j].mean())
        )
        for j in range(p)
    ]
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_pm,
        max_abs_diff=float(max(diffs)),
        note=f"max |Δpost_mean|; fixed {n_iter} Adam(lr=0.05, mc=4) iters + {n_draws} draws",
    )


def bench_bayes_laplace(rng: np.random.Generator, *, quick: bool) -> BenchRow:
    n, p = (300, 5) if quick else (1_000, 8)
    n_draws = 500 if quick else 1_000
    repeats = 3 if quick else 5
    workload = f"bayes.fit_laplace LogReg (N={n}, p={p})"
    oracle_name = "scipy.optimize.minimize (BFGS+Hess)"
    try:
        from scipy import linalg as sla
        from scipy import optimize as sopt
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    beta_true = np.linspace(0.9, -0.7, p)
    y = (rng.uniform(size=n) < _expit(-0.2 + x @ beta_true)).astype(np.float64)
    x_aug = np.column_stack([np.ones(n, dtype=np.float64), x])
    prior_prec = np.concatenate([[1.0 / 25.0], np.full(p, 1.0 / 6.25)])

    def run_so() -> dict[str, Any]:
        mb = so.bayes.ModelBuilder()
        a_v = mb.normal("intercept", 0.0, 5.0)
        b_v = mb.normal_vec("beta", p, 0.0, 2.5)
        mb.observe_linear_bernoulli_logit("y", x, b_v, y, intercept=a_v)
        return mb.compile().fit_laplace(n_draws=n_draws, max_iter=500, grad_tol=1e-9, seed=42)

    def run_sp() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def neg_logp_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = x_aug @ theta
            nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
            prior_pen = 0.5 * float(np.sum(prior_prec * (theta**2)))
            probs = _expit(eta)
            grad = x_aug.T @ (probs - y) + prior_prec * theta
            return nll + prior_pen, grad

        res = sopt.minimize(
            neg_logp_and_grad,
            np.zeros(p + 1, dtype=np.float64),
            method="BFGS",
            jac=True,
            options={"gtol": 1e-9, "maxiter": 500},
        )
        map_est = res.x
        p_hat = _expit(x_aug @ map_est)
        w_h = p_hat * (1.0 - p_hat)
        hess = (x_aug * w_h[:, None]).T @ x_aug
        hess[np.diag_indices(p + 1)] += prior_prec
        c_fac = sla.cho_factor(hess, lower=True)
        cov = sla.cho_solve(c_fac, np.eye(p + 1, dtype=np.float64))
        std = np.sqrt(np.diag(cov))
        draw_rng = np.random.default_rng(42)
        draws = draw_rng.multivariate_normal(map_est, cov, size=n_draws)
        return map_est, std, draws

    t_so, r_so = _median_ms(run_so, warmup=1, repeats=repeats)
    t_sp, (map_sp, std_sp, _) = _median_ms(run_sp, warmup=1, repeats=repeats)

    diff = float(
        max(
            np.max(np.abs(r_so["map_unconstrained"] - map_sp)),
            np.max(np.abs(r_so["std_unconstrained"] - std_sp)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sp,
        max_abs_diff=diff,
        note=f"max(|ΔMAP|, |ΔSD|); grad_tol=1e-9, {n_draws} MVN draws",
    )


def bench_bayes_diagnostics(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_chains = 4
    n_draws, n_vars = (500, 100) if quick else (2_000, 500)
    repeats = 3 if quick else 5
    tag = f"({n_chains}x{n_draws}x{n_vars})"
    w_rhat = f"bayes.r_hat {tag}"
    w_ess = f"bayes.ess_tail {tag}"
    w_waic = f"bayes.waic {tag}"

    draws = rng.normal(size=(n_chains, n_draws, n_vars))
    for t in range(1, n_draws):
        draws[:, t, :] = 0.4 * draws[:, t - 1, :] + math.sqrt(0.84) * draws[:, t, :]
    draws_per_var = [np.ascontiguousarray(draws[:, :, j]) for j in range(n_vars)]

    rows: list[BenchRow] = []
    try:
        import arviz as az
    except ImportError as exc:
        rows.append(_skip_row(w_rhat, "arviz.rhat", str(exc)))
        rows.append(_skip_row(w_ess, "arviz.ess(method='tail')", str(exc)))
    else:
        dt_dr = az.from_dict({"posterior": {"theta": draws}})

        t_so_rh, r_so_rh = _median_ms(
            lambda: np.array([so.bayes.r_hat(arr) for arr in draws_per_var]),
            warmup=1,
            repeats=repeats,
        )
        t_az_rh, r_az_rh = _median_ms(
            lambda: az.rhat(dt_dr)["theta"].values,
            warmup=1,
            repeats=repeats,
        )
        unclamped = r_az_rh >= 1.0
        unclamped_diff = (
            float(np.max(np.abs(r_so_rh[unclamped] - r_az_rh[unclamped])))
            if np.any(unclamped)
            else 0.0
        )
        n_clamped = int(np.sum(~unclamped))
        rows.append(
            _ok_row(
                workload=w_rhat,
                oracle_name="arviz.rhat",
                statoxide_ms=t_so_rh,
                oracle_ms=t_az_rh,
                max_abs_diff=float(np.max(np.abs(r_so_rh - r_az_rh))),
                note=f"SO clamps >=1.0 ({n_clamped} clamped; non-clamped max diff={unclamped_diff:.1e})",
            )
        )

        t_so_et, r_so_et = _median_ms(
            lambda: np.array([so.bayes.ess_tail(arr) for arr in draws_per_var]),
            warmup=1,
            repeats=repeats,
        )
        t_az_et, r_az_et = _median_ms(
            lambda: az.ess(dt_dr, method="tail", prob=(0.05, 0.95))["theta"].values,
            warmup=1,
            repeats=repeats,
        )
        rel_diff_et = float(np.max(np.abs(r_so_et - r_az_et) / np.maximum(r_az_et, 1.0)))
        rows.append(
            _ok_row(
                workload=w_ess,
                oracle_name="arviz.ess(method='tail')",
                statoxide_ms=t_so_et,
                oracle_ms=t_az_et,
                max_abs_diff=rel_diff_et,
                note="prob=(0.05,0.95) tail-ESS (max rel diff)",
            )
        )

    # WAIC: ArviZ 1.3.x removed `az.waic`, so pair against SciPy `logsumexp` Watanabe WAIC.
    try:
        from scipy.special import logsumexp
    except ImportError as exc:
        rows.append(_skip_row(w_waic, "scipy.special.logsumexp WAIC", str(exc)))
    else:
        y_obs = rng.normal(0.0, 1.0, size=n_vars)
        mu_dr = rng.normal(0.0, 0.12, size=(n_chains, n_draws))
        ll = np.ascontiguousarray(
            -0.5 * math.log(2.0 * math.pi) - 0.5 * (y_obs[None, None, :] - mu_dr[:, :, None]) ** 2
        )

        def run_scipy_waic() -> tuple[float, float, float]:
            ll_flat = ll.reshape(-1, n_vars)
            s_tot = ll_flat.shape[0]
            lppd_i = logsumexp(ll_flat, axis=0) - math.log(s_tot)
            p_waic_i = np.var(ll_flat, axis=0, ddof=1)
            elpd_i = lppd_i - p_waic_i
            return (
                float(np.sum(elpd_i)),
                float(np.sum(p_waic_i)),
                float(math.sqrt(n_vars * float(np.var(elpd_i, ddof=1)))),
            )

        t_so_w, r_so_w = _median_ms(lambda: so.bayes.waic(ll), warmup=1, repeats=repeats)
        t_sp_w, (elpd_sp, p_sp, se_sp) = _median_ms(run_scipy_waic, warmup=1, repeats=repeats)
        diff_w = float(
            max(
                abs(float(r_so_w["elpd_waic"]) - elpd_sp),
                abs(float(r_so_w["p_waic"]) - p_sp),
                abs(float(r_so_w["se"]) - se_sp),
            )
        )
        rows.append(
            _ok_row(
                workload=w_waic,
                oracle_name="scipy.logsumexp WAIC (az 1.3 no waic)",
                statoxide_ms=t_so_w,
                oracle_ms=t_sp_w,
                max_abs_diff=diff_w,
                note="Watanabe WAIC; max(|Δelpd|, |Δp_waic|, |Δse|)",
            )
        )

    return rows


# =============================================================================
# 4. Linear Algebra (`so.linalg` C-order & F-order vs `scipy.linalg`)
# =============================================================================


def bench_linalg_dual_layout(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_qr, p_qr = (1_000, 32) if quick else (5_000, 64)
    m_svd, n_svd = (200, 80) if quick else (500, 150)
    n_chol = 200 if quick else 500
    n_eig = 150 if quick else 400
    repeats = 3 if quick else 7

    try:
        from scipy import linalg as sla
    except ImportError as exc:
        return [
            _skip_row(f"linalg.col_piv_qr_ls ({n_qr}x{p_qr}, C)", "scipy.linalg.lstsq", str(exc)),
            _skip_row(f"linalg.col_piv_qr_ls ({n_qr}x{p_qr}, F)", "scipy.linalg.lstsq", str(exc)),
            _skip_row(f"linalg.svd ({m_svd}x{n_svd}, C)", "scipy.linalg.svd", str(exc)),
            _skip_row(f"linalg.svd ({m_svd}x{n_svd}, F)", "scipy.linalg.svd", str(exc)),
            _skip_row(f"linalg.cholesky_solve ({n_chol}, C)", "scipy.linalg.cho_solve", str(exc)),
            _skip_row(f"linalg.cholesky_solve ({n_chol}, F)", "scipy.linalg.cho_solve", str(exc)),
            _skip_row(f"linalg.sym_eig ({n_eig}, C)", "scipy.linalg.eigh", str(exc)),
            _skip_row(f"linalg.sym_eig ({n_eig}, F)", "scipy.linalg.eigh", str(exc)),
        ]

    rows: list[BenchRow] = []

    # 1. Column-pivoted QR least squares (C-order & F-order)
    x_qr_c = np.ascontiguousarray(rng.normal(size=(n_qr, p_qr)))
    x_qr_f = np.asfortranarray(x_qr_c)
    y_qr = x_qr_c @ rng.normal(size=p_qr) + rng.normal(scale=0.5, size=n_qr)
    for order_tag, mat in (("C-order", x_qr_c), ("F-order", x_qr_f)):
        t_so, r_so = _median_ms(
            lambda m_=mat: so.linalg.col_piv_qr_ls(m_, y_qr), warmup=1, repeats=repeats
        )
        t_sp, r_sp = _median_ms(
            lambda m_=mat: sla.lstsq(m_, y_qr, lapack_driver="gelsy"), warmup=1, repeats=repeats
        )
        rows.append(
            _ok_row(
                workload=f"linalg.col_piv_qr_ls ({n_qr}x{p_qr}, {order_tag})",
                oracle_name=f"scipy.linalg.lstsq(gelsy, {order_tag})",
                statoxide_ms=t_so,
                oracle_ms=t_sp,
                max_abs_diff=float(np.max(np.abs(r_so["beta"] - r_sp[0]))),
                note="SO also computes hat_diag + xtx_pinv",
            )
        )

    # 2. Thin SVD (C-order & F-order)
    a_svd_c = np.ascontiguousarray(rng.normal(size=(m_svd, n_svd)))
    a_svd_f = np.asfortranarray(a_svd_c)
    for order_tag, mat in (("C-order", a_svd_c), ("F-order", a_svd_f)):
        t_so, r_so = _median_ms(lambda m_=mat: so.linalg.svd(m_), warmup=1, repeats=repeats)
        t_sp, r_sp = _median_ms(
            lambda m_=mat: sla.svd(m_, full_matrices=False), warmup=1, repeats=repeats
        )
        rows.append(
            _ok_row(
                workload=f"linalg.svd ({m_svd}x{n_svd}, {order_tag})",
                oracle_name=f"scipy.linalg.svd ({order_tag})",
                statoxide_ms=t_so,
                oracle_ms=t_sp,
                max_abs_diff=float(np.max(np.abs(r_so["s"] - r_sp[1]))),
                note="thin SVD singular value max diff",
            )
        )

    # 3. Cholesky solve (C-order & F-order)
    g_raw = rng.normal(size=(n_chol + 100, n_chol))
    spd_c = np.ascontiguousarray(g_raw.T @ g_raw / n_chol + 2.0 * np.eye(n_chol))
    spd_f = np.asfortranarray(spd_c)
    rhs = rng.normal(size=n_chol)
    for order_tag, mat in (("C-order", spd_c), ("F-order", spd_f)):
        t_so, x_so = _median_ms(
            lambda m_=mat: so.linalg.cholesky_solve(m_, rhs), warmup=1, repeats=repeats
        )
        t_sp, x_sp = _median_ms(
            lambda m_=mat: sla.cho_solve(sla.cho_factor(m_, lower=True), rhs),
            warmup=1,
            repeats=repeats,
        )
        rows.append(
            _ok_row(
                workload=f"linalg.cholesky_solve ({n_chol}x{n_chol}, {order_tag})",
                oracle_name=f"scipy.linalg.cho_solve ({order_tag})",
                statoxide_ms=t_so,
                oracle_ms=t_sp,
                max_abs_diff=float(np.max(np.abs(x_so - x_sp))),
                note="factor + triangular solve max |Δx|",
            )
        )

    # 4. Symmetric eigendecomposition (C-order & F-order)
    e_raw = rng.normal(size=(n_eig, n_eig))
    sym_c = np.ascontiguousarray(0.5 * (e_raw + e_raw.T))
    sym_f = np.asfortranarray(sym_c)
    for order_tag, mat in (("C-order", sym_c), ("F-order", sym_f)):
        t_so, (ev_so, _) = _median_ms(
            lambda m_=mat: so.linalg.sym_eig(m_), warmup=1, repeats=repeats
        )
        t_sp, (ev_sp, _) = _median_ms(lambda m_=mat: sla.eigh(m_), warmup=1, repeats=repeats)
        rows.append(
            _ok_row(
                workload=f"linalg.sym_eig ({n_eig}x{n_eig}, {order_tag})",
                oracle_name=f"scipy.linalg.eigh ({order_tag})",
                statoxide_ms=t_so,
                oracle_ms=t_sp,
                max_abs_diff=float(np.max(np.abs(ev_so - ev_sp))),
                note="full symmetric eigendecomp max |Δλ|",
            )
        )

    return rows


# =============================================================================
# 5. Optimization (`so.optim`: `solve_lp` vs HiGHS, `solve_qp` vs Clarabel)
# =============================================================================


def bench_optim_lp_qp(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    m_lp, n_orig = (30, 60) if quick else (80, 160)
    n_qp, m_cap = (40, 10) if quick else (100, 20)
    repeats = 3 if quick else 5
    tol = 1e-10
    rows: list[BenchRow] = []

    # 1. Standard-form LP (`so.optim.solve_lp` vs SciPy HiGHS)
    w_lp = f"optim.solve_lp ({m_lp}x{n_orig + m_lp})"
    try:
        from scipy import optimize as sopt
    except ImportError as exc:
        rows.append(_skip_row(w_lp, "scipy.optimize.linprog(highs)", str(exc)))
    else:
        a_orig = rng.uniform(0.1, 2.0, size=(m_lp, n_orig))
        x_feas = rng.uniform(0.2, 1.5, size=n_orig)
        s_feas = rng.uniform(0.2, 1.5, size=m_lp)
        b_lp = a_orig @ x_feas + s_feas
        a_lp = np.ascontiguousarray(np.hstack([a_orig, np.eye(m_lp)]))
        c_lp = np.concatenate([-rng.uniform(1.0, 10.0, size=n_orig), np.zeros(m_lp)])

        t_so_lp, r_so_lp = _median_ms(
            lambda: so.optim.solve_lp(c_lp, a_lp, b_lp, tol=tol), warmup=1, repeats=repeats
        )
        t_hi_lp, r_hi_lp = _median_ms(
            lambda: sopt.linprog(c_lp, A_eq=a_lp, b_eq=b_lp, bounds=(0.0, None), method="highs"),
            warmup=1,
            repeats=repeats,
        )
        if not (r_so_lp["converged"] and r_hi_lp.success):
            raise RuntimeError(f"{w_lp}: solver did not converge")
        diff_lp = float(
            max(
                abs(float(r_so_lp["objective"]) - float(r_hi_lp.fun)),
                float(np.max(np.abs(r_so_lp["x"] - r_hi_lp.x))),
            )
        )
        rows.append(
            _ok_row(
                workload=w_lp,
                oracle_name="scipy.optimize.linprog(highs)",
                statoxide_ms=t_so_lp,
                oracle_ms=t_hi_lp,
                max_abs_diff=diff_lp,
                note=f"tol={tol:.0e}, iters={r_so_lp['iterations']}; max(|Δobj|, |Δx|)",
            )
        )

    # 2. Convex constrained QP (`so.optim.solve_qp` vs Clarabel)
    w_qp = f"optim.solve_qp (n={n_qp}, 1eq+{n_qp + m_cap}ineq)"
    try:
        import clarabel
        from scipy import sparse as sp
    except ImportError as exc:
        rows.append(_skip_row(w_qp, "clarabel.DefaultSolver", str(exc)))
    else:
        fac = rng.normal(size=(n_qp + 50, n_qp))
        h_qp = np.ascontiguousarray(fac.T @ fac / (n_qp + 50) + 0.5 * np.eye(n_qp))
        c_qp = rng.normal(size=n_qp)
        a_eq = np.ones((1, n_qp), dtype=np.float64)
        b_eq = np.array([1.0], dtype=np.float64)
        g_in = np.ascontiguousarray(
            np.vstack([-np.eye(n_qp), rng.uniform(0.0, 1.0, size=(m_cap, n_qp))])
        )
        h_in = np.concatenate([np.zeros(n_qp), np.full(m_cap, 0.8)])

        # Pre-build Clarabel CSC structures so Clarabel is timed on solver work only.
        h_cl = sp.csc_matrix(np.triu(h_qp))
        a_cl = sp.csc_matrix(np.vstack([a_eq, g_in]))
        b_cl = np.concatenate([b_eq, h_in])
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(h_in))]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = tol
        settings.tol_gap_rel = tol
        settings.tol_feas = tol

        t_so_qp, r_so_qp = _median_ms(
            lambda: so.optim.solve_qp(
                h_qp, c_qp, a_eq=a_eq, b_eq=b_eq, g_ineq=g_in, h_ineq=h_in, tol=tol
            ),
            warmup=1,
            repeats=repeats,
        )
        t_cl_qp, sol_cl = _median_ms(
            lambda: clarabel.DefaultSolver(h_cl, c_qp, a_cl, b_cl, cones, settings).solve(),
            warmup=1,
            repeats=repeats,
        )
        if not r_so_qp["converged"]:
            raise RuntimeError(f"{w_qp}: StatOxide solve_qp did not converge")
        diff_qp = float(
            max(
                abs(float(r_so_qp["objective"]) - float(sol_cl.obj_val)),
                float(np.max(np.abs(r_so_qp["x"] - np.asarray(sol_cl.x, dtype=np.float64)))),
            )
        )
        rows.append(
            _ok_row(
                workload=w_qp,
                oracle_name="clarabel.DefaultSolver",
                statoxide_ms=t_so_qp,
                oracle_ms=t_cl_qp,
                max_abs_diff=diff_qp,
                note=f"pre-built CSC, tol={tol:.0e}, iters={r_so_qp['iterations']}; "
                "max(|Δobj|, |Δx|)",
            )
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Tier-A mature-rival paired benchmarks for learners, causal, bayes, linalg, and optim."
        )
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run smaller workloads and fewer repeats (~10-15s smoke run).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("RAYON_NUM_THREADS", "4")),
        help="Pinned thread budget across Rayon, OpenMP, BLAS, and rival n_jobs (default: 4).",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON results to stdout ('-' or bare --json) or write to the given file path.",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Optional case-insensitive substring filter applied to workload names.",
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    threads = max(1, int(args.threads))
    quick = bool(args.quick)
    rng = np.random.default_rng(20261221)

    rows: list[BenchRow] = [
        *bench_hist_gbdt_classifier(rng, threads=threads, quick=quick),
        bench_rf_classifier(rng, threads=threads, quick=quick),
        *bench_cart_trees(rng, quick=quick),
        *bench_grf_forests(rng, threads=threads, quick=quick),
        bench_penalized_logit(rng, quick=quick),
        *bench_dml_pliv_iivm(rng, quick=quick),
        *bench_dr_and_metalearners(rng, quick=quick),
        bench_bayes_advi(rng, quick=quick),
        bench_bayes_laplace(rng, quick=quick),
        *bench_bayes_diagnostics(rng, quick=quick),
        *bench_linalg_dual_layout(rng, quick=quick),
        *bench_optim_lp_qp(rng, quick=quick),
    ]

    if args.filter:
        needle = args.filter.lower()
        rows = [r for r in rows if needle in r.workload.lower() or needle in r.oracle_name.lower()]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "quick": quick,
        "threads_requested": threads,
        "numpy": np.__version__,
        "scipy": _pkg_version("scipy"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "lightgbm": _pkg_version("lightgbm"),
        "doubleml": _pkg_version("doubleml"),
        "econml": _pkg_version("econml"),
        "pymc": _pkg_version("pymc"),
        "arviz": _pkg_version("arviz"),
        "clarabel": _pkg_version("clarabel"),
        "threads": {var: os.environ.get(var, "unset") for var in _THREAD_ENV_VARS},
    }

    if args.json is not None:
        payload = json.dumps(
            {"meta": meta, "results": [asdict(r) for r in rows]},
            indent=2,
            allow_nan=False,
        )
        if args.json == "-":
            print(payload)
        else:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")
        return

    mode_str = "quick" if quick else "full"
    print(
        f"StatOxide Tier-A Rival Benchmark Suite (learners/causal/bayes/linalg/optim, {mode_str})"
    )
    print(
        f"statoxide={meta['statoxide']} | scipy={meta['scipy']} | sklearn={meta['scikit_learn']} | "
        f"lightgbm={meta['lightgbm']} | doubleml={meta['doubleml']} | econml={meta['econml']} | "
        f"pymc={meta['pymc']} | arviz={meta['arviz']} | clarabel={meta['clarabel']}"
    )
    t_env = meta["threads"]
    print(
        f"Threads: RAYON={t_env['RAYON_NUM_THREADS']} | OMP={t_env['OMP_NUM_THREADS']} | "
        f"OPENBLAS={t_env['OPENBLAS_NUM_THREADS']} | MKL={t_env['MKL_NUM_THREADS']}"
    )
    print()
    header = (
        f"| {'Workload':<48} | {'Oracle':<39} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = f"| {'-' * 48} | {'-' * 39} | {'-' * 14}:| {'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    print(header)
    print(sep)
    for r in rows:
        so_s = f"{r.statoxide_ms:14.3f}" if r.statoxide_ms is not None else f"{'SKIPPED':>14}"
        or_s = f"{r.oracle_ms:11.3f}" if r.oracle_ms is not None else f"{'SKIPPED':>11}"
        sp_s = f"{r.speedup:7.2f}x" if r.speedup is not None else f"{'N/A':>8}"
        df_s = f"{r.max_abs_diff:10.2e}" if r.max_abs_diff is not None else f"{'N/A':>10}"
        print(
            f"| {r.workload:<48} | {r.oracle_name:<39} | {so_s} | {or_s} | {sp_s} | {df_s} | {r.note} |"
        )


if __name__ == "__main__":
    main()
