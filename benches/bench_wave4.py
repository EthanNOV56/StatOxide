"""Wave 4 ML learners & causal inference speed benchmarks: StatOxide (`--release`) vs
scikit-learn / LightGBM / DoubleML / EconML.

Run after `just build` (`maturin develop --release`) and `just sync-oracles` under an apples-to-apples 4-thread budget:
    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
      uv run --project benches --no-sync python benches/bench_wave4.py

Workloads:
  1. `learners.fit_hist_gbdt_regressor` vs `sklearn.HistGradientBoostingRegressor`
     & `lightgbm.LGBMRegressor` (N = 20,000, p = 20, 100 trees)
  2. `learners.fit_random_forest_regressor` vs `sklearn.RandomForestRegressor`
     (N = 5,000, p = 15, 100 trees)
  3. `causal.fit_dml_plr` (pure-Rust Ridge & HistGBDT) vs `doubleml.DoubleMLPLR`
     (Ridge & LGBMRegressor) (N = 5,000, p = 20, 5 folds)
  4. `causal.fit_dml_irm` (pure-Rust Ridge/Logit) vs `doubleml.DoubleMLIRM`
     (Ridge/LogisticRegression) (N = 5,000, p = 15, 5 folds)
  5. `causal.fit_linear_dml` vs `econml.dml.LinearDML` (N = 5,000, p = 15, 5 folds)
  6. `causal.fit_causal_forest_dml` vs `econml.dml.CausalForestDML`
     (Ridge & GBDT/LGBM nuisances, N = 2,000, p = 10, 100 trees)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import doubleml as dml
import econml
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from econml.dml import CausalForestDML, LinearDML
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

import statoxide as so

_N_JOBS = max(1, int(os.environ.get("RAYON_NUM_THREADS", "4")))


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


def bench_hist_gbdt_20k(rng: np.random.Generator) -> list[BenchRow]:
    n, p = 20_000, 20
    X = rng.normal(size=(n, p))
    y = (
        2.0 * np.sin(X[:, 0])
        + 1.5 * X[:, 1]
        - X[:, 2]
        + 0.5 * X[:, 3] * X[:, 4]
        + rng.normal(0.0, 0.5, size=n)
    )
    X_te = rng.normal(size=(1000, p))
    y_te = (
        2.0 * np.sin(X_te[:, 0])
        + 1.5 * X_te[:, 1]
        - X_te[:, 2]
        + 0.5 * X_te[:, 3] * X_te[:, 4]
        + rng.normal(0.0, 0.5, size=1000)
    )

    t_so, m_so = _median_ms(
        lambda: so.learners.fit_hist_gbdt_regressor(
            X,
            y,
            n_estimators=100,
            learning_rate=0.1,
            max_leaves=31,
            min_samples_leaf=20,
            seed=42,
        ),
        warmup=1,
        repeats=3,
    )
    t_sk, m_sk = _median_ms(
        lambda: HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.1,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=42,
        ).fit(X, y),
        warmup=1,
        repeats=3,
    )
    t_lgb, m_lgb = _median_ms(
        lambda: lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.1,
            num_leaves=31,
            min_child_samples=20,
            n_jobs=_N_JOBS,
            verbose=-1,
            random_state=42,
        ).fit(X, y),
        warmup=1,
        repeats=3,
    )

    rmse_so = float(np.sqrt(np.mean((y_te - m_so.predict(X_te)) ** 2)))
    rmse_sk = float(np.sqrt(np.mean((y_te - m_sk.predict(X_te)) ** 2)))
    rmse_lgb = float(np.sqrt(np.mean((y_te - m_lgb.predict(X_te)) ** 2)))

    return [
        BenchRow(
            workload="learners.fit_hist_gbdt_reg (20k, p=20, 100t)",
            oracle_name="sklearn.HistGBDT",
            statoxide_ms=t_so,
            oracle_ms=t_sk,
            speedup=t_sk / t_so,
            max_abs_diff=abs(rmse_so - rmse_sk),
            note=f"|ΔRMSE|; RMSE={rmse_so:.3f} vs {rmse_sk:.3f}",
        ),
        BenchRow(
            workload="learners.fit_hist_gbdt_reg (20k, p=20, 100t)",
            oracle_name="lightgbm.LGBMReg",
            statoxide_ms=t_so,
            oracle_ms=t_lgb,
            speedup=t_lgb / t_so,
            max_abs_diff=abs(rmse_so - rmse_lgb),
            note=f"|ΔRMSE|; RMSE={rmse_so:.3f} vs {rmse_lgb:.3f}",
        ),
    ]


def bench_random_forest_5k(rng: np.random.Generator) -> list[BenchRow]:
    n, p = 5_000, 15
    X = rng.normal(size=(n, p))
    y = 2.0 * np.sin(X[:, 0]) + 1.5 * X[:, 1] - X[:, 2] + rng.normal(0.0, 0.5, size=n)
    X_te = rng.normal(size=(500, p))
    y_te = 2.0 * np.sin(X_te[:, 0]) + 1.5 * X_te[:, 1] - X_te[:, 2] + rng.normal(0.0, 0.5, size=500)

    t_so_b, m_so_b = _median_ms(
        lambda: so.learners.fit_random_forest_regressor(
            X,
            y,
            n_trees=100,
            honesty=False,
            sample_fraction=0.632,
            min_samples_leaf=5,
            max_features=5,
            seed=42,
        ),
        warmup=1,
        repeats=3,
    )
    t_so_h, m_so_h = _median_ms(
        lambda: so.learners.fit_random_forest_regressor(
            X,
            y,
            n_trees=100,
            honesty=True,
            sample_fraction=0.5,
            min_samples_leaf=5,
            max_features=5,
            seed=42,
        ),
        warmup=1,
        repeats=3,
    )
    t_sk, m_sk = _median_ms(
        lambda: RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            max_features=5,
            n_jobs=_N_JOBS,
            random_state=42,
        ).fit(X, y),
        warmup=1,
        repeats=3,
    )

    rmse_b = float(np.sqrt(np.mean((y_te - m_so_b.predict(X_te)) ** 2)))
    rmse_h = float(np.sqrt(np.mean((y_te - m_so_h.predict(X_te)) ** 2)))
    rmse_sk = float(np.sqrt(np.mean((y_te - m_sk.predict(X_te)) ** 2)))

    return [
        BenchRow(
            workload="learners.fit_rf_reg Breiman (5k, p=15, 100t)",
            oracle_name=f"sklearn.RF (n_jobs={_N_JOBS})",
            statoxide_ms=t_so_b,
            oracle_ms=t_sk,
            speedup=t_sk / t_so_b,
            max_abs_diff=abs(rmse_b - rmse_sk),
            note=f"|ΔRMSE|; mf=5, RMSE={rmse_b:.3f} vs {rmse_sk:.3f}",
        ),
        BenchRow(
            workload="learners.fit_rf_reg Honest (5k, p=15, 100t)",
            oracle_name=f"sklearn.RF (n_jobs={_N_JOBS})",
            statoxide_ms=t_so_h,
            oracle_ms=t_sk,
            speedup=t_sk / t_so_h,
            max_abs_diff=abs(rmse_h - rmse_sk),
            note=f"|ΔRMSE|; Athey-Imbens 50% split, RMSE={rmse_h:.3f}",
        ),
    ]


def bench_dml_plr_5k(rng: np.random.Generator) -> list[BenchRow]:
    n, p = 5_000, 20
    X = rng.normal(size=(n, p))
    D = 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 1.0, size=n)
    Y = 2.0 * D + 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * np.sin(X[:, 2]) + rng.normal(0.0, 0.8, n)
    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["d"] = D
    df["y"] = Y
    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d")

    t_so_r, r_so_r = _median_ms(
        lambda: so.causal.fit_dml_plr(
            Y,
            D,
            X,
            ml_l={"kind": "ridge", "alpha": 1.0},
            ml_m={"kind": "ridge", "alpha": 1.0},
            n_folds=5,
            seed=42,
        ),
        warmup=1,
        repeats=5,
    )
    t_or_r, r_or_r = _median_ms(
        lambda: dml.DoubleMLPLR(
            dml_data, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=5
        ).fit(),
        warmup=1,
        repeats=5,
    )

    t_so_g, r_so_g = _median_ms(
        lambda: so.causal.fit_dml_plr(Y, D, X, ml_l="gbdt", ml_m="gbdt", n_folds=5, seed=42),
        warmup=1,
        repeats=3,
    )
    t_or_g, r_or_g = _median_ms(
        lambda: dml.DoubleMLPLR(
            dml_data,
            ml_l=lgb.LGBMRegressor(
                n_estimators=100,
                num_leaves=31,
                min_child_samples=20,
                n_jobs=_N_JOBS,
                verbose=-1,
                random_state=42,
            ),
            ml_m=lgb.LGBMRegressor(
                n_estimators=100,
                num_leaves=31,
                min_child_samples=20,
                n_jobs=_N_JOBS,
                verbose=-1,
                random_state=42,
            ),
            n_folds=5,
        ).fit(),
        warmup=1,
        repeats=3,
    )

    return [
        BenchRow(
            workload="causal.fit_dml_plr Ridge (5k, p=20, 5-fold)",
            oracle_name="doubleml.PLR (Ridge)",
            statoxide_ms=t_so_r,
            oracle_ms=t_or_r,
            speedup=t_or_r / t_so_r,
            max_abs_diff=abs(float(r_so_r["coef"][0]) - float(r_or_r.coef[0])),
            note="pure-Rust SVD Ridge(α=1) vs sklearn Ridge",
        ),
        BenchRow(
            workload="causal.fit_dml_plr GBDT (5k, p=20, 5-fold)",
            oracle_name="doubleml.PLR (LGBM)",
            statoxide_ms=t_so_g,
            oracle_ms=t_or_g,
            speedup=t_or_g / t_so_g,
            max_abs_diff=abs(float(r_so_g["coef"][0]) - float(r_or_g.coef[0])),
            note="100-tree HistGBDT x 10 cross-fit models",
        ),
    ]


def bench_dml_irm_5k(rng: np.random.Generator) -> BenchRow:
    n, p = 5_000, 15
    X = rng.normal(size=(n, p))
    D = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] - 0.4 * X[:, 1])))).astype(float)
    Y = 2.0 * D + 1.2 * X[:, 0] - 0.7 * X[:, 1] + rng.normal(0.0, 0.8, size=n)
    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)])
    df["d"] = D
    df["y"] = Y
    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d")

    t_so, r_so = _median_ms(
        lambda: so.causal.fit_dml_irm(
            Y,
            D,
            X,
            ml_g={"kind": "ridge", "alpha": 1.0},
            ml_m={"kind": "logit", "lambda": 1.0 / (0.8 * n)},
            n_folds=5,
            seed=42,
        ),
        warmup=1,
        repeats=5,
    )
    t_or, r_or = _median_ms(
        lambda: dml.DoubleMLIRM(
            dml_data, ml_g=Ridge(alpha=1.0), ml_m=LogisticRegression(C=1.0), n_folds=5
        ).fit(),
        warmup=1,
        repeats=5,
    )

    return BenchRow(
        workload="causal.fit_dml_irm (5k, p=15, 5-fold)",
        oracle_name="doubleml.IRM (R/Log)",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=abs(float(r_so["coef"][0]) - float(r_or.coef[0])),
        note="pure-Rust Ridge + L2 Logit vs sklearn",
    )


def bench_linear_dml_5k(rng: np.random.Generator) -> BenchRow:
    n, p = 5_000, 15
    X_all = rng.normal(size=(n, p))
    X_het, W_ctrl = X_all[:, :5], X_all[:, 5:]
    D = 0.5 * X_all[:, 0] - 0.3 * X_all[:, 5] + rng.normal(0.0, 1.0, size=n)
    Y = (1.5 + 0.8 * X_het[:, 0] - 0.5 * X_het[:, 1]) * D + X_all[:, 2] + rng.normal(0.0, 0.8, n)

    t_so, r_so = _median_ms(
        lambda: so.causal.fit_linear_dml(
            Y,
            D,
            X_het,
            w=W_ctrl,
            ml_y={"kind": "ridge", "alpha": 1.0},
            ml_t={"kind": "ridge", "alpha": 1.0},
            n_folds=5,
            seed=42,
        ),
        warmup=1,
        repeats=5,
    )
    t_or, r_or = _median_ms(
        lambda: LinearDML(
            model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), cv=5, random_state=42
        ).fit(Y, D, X=X_het, W=W_ctrl),
        warmup=1,
        repeats=5,
    )

    coef_diff = float(
        max(abs(r_so.intercept - float(r_or.intercept_)), np.max(np.abs(r_so.coef - r_or.coef_)))
    )
    return BenchRow(
        workload="causal.fit_linear_dml (5k, p=15, 5-fold)",
        oracle_name="econml.LinearDML",
        statoxide_ms=t_so,
        oracle_ms=t_or,
        speedup=t_or / t_so,
        max_abs_diff=coef_diff,
        note="max |Δ(intercept, coef)|, 5 CATE + 10 W",
    )


def bench_causal_forest_dml_2k(rng: np.random.Generator) -> list[BenchRow]:
    n, p = 2_000, 10
    X = rng.uniform(-1.0, 1.0, size=(n, p))
    D = 0.4 * X[:, 0] + rng.normal(0.0, 1.0, size=n)
    tau = 2.0 * np.sin(np.pi * X[:, 0]) + 1.0 * (X[:, 1] > 0.0).astype(float)
    Y = tau * D + X[:, 2] - 0.5 * X[:, 3] + rng.normal(0.0, 0.5, size=n)
    X_te = rng.uniform(-0.9, 0.9, size=(200, p))
    tau_te = 2.0 * np.sin(np.pi * X_te[:, 0]) + 1.0 * (X_te[:, 1] > 0.0).astype(float)

    t_so_r, m_so_r = _median_ms(
        lambda: so.causal.fit_causal_forest_dml(
            Y,
            D,
            X,
            ml_y={"kind": "ridge", "alpha": 1.0},
            ml_t={"kind": "ridge", "alpha": 1.0},
            n_trees=100,
            n_folds=5,
            seed=42,
        ),
        warmup=1,
        repeats=3,
    )
    t_or_r, m_or_r = _median_ms(
        lambda: CausalForestDML(
            model_y=Ridge(alpha=1.0),
            model_t=Ridge(alpha=1.0),
            n_estimators=100,
            cv=5,
            n_jobs=_N_JOBS,
            random_state=42,
        ).fit(Y, D, X=X),
        warmup=1,
        repeats=3,
    )

    t_so_g, m_so_g = _median_ms(
        lambda: so.causal.fit_causal_forest_dml(
            Y, D, X, ml_y="gbdt", ml_t="gbdt", n_trees=100, n_folds=5, seed=42
        ),
        warmup=1,
        repeats=3,
    )
    t_or_g, m_or_g = _median_ms(
        lambda: CausalForestDML(
            model_y=lgb.LGBMRegressor(
                n_estimators=100,
                num_leaves=31,
                min_child_samples=20,
                n_jobs=_N_JOBS,
                verbose=-1,
                random_state=42,
            ),
            model_t=lgb.LGBMRegressor(
                n_estimators=100,
                num_leaves=31,
                min_child_samples=20,
                n_jobs=_N_JOBS,
                verbose=-1,
                random_state=42,
            ),
            n_estimators=100,
            cv=5,
            n_jobs=_N_JOBS,
            random_state=42,
        ).fit(Y, D, X=X),
        warmup=1,
        repeats=3,
    )

    rmse_so_r = float(np.sqrt(np.mean((m_so_r.effect(X_te) - tau_te) ** 2)))
    rmse_or_r = float(np.sqrt(np.mean((m_or_r.effect(X_te) - tau_te) ** 2)))
    rmse_so_g = float(np.sqrt(np.mean((m_so_g.effect(X_te) - tau_te) ** 2)))
    rmse_or_g = float(np.sqrt(np.mean((m_or_g.effect(X_te) - tau_te) ** 2)))

    return [
        BenchRow(
            workload="causal.fit_cf_dml Ridge (2k, p=10, 100t)",
            oracle_name="econml.CF-DML (Ridge)",
            statoxide_ms=t_so_r,
            oracle_ms=t_or_r,
            speedup=t_or_r / t_so_r,
            max_abs_diff=abs(rmse_so_r - rmse_or_r),
            note=f"|ΔCATE-RMSE|; {rmse_so_r:.3f} vs {rmse_or_r:.3f}",
        ),
        BenchRow(
            workload="causal.fit_cf_dml GBDT (2k, p=10, 100t)",
            oracle_name="econml.CF-DML (LGBM)",
            statoxide_ms=t_so_g,
            oracle_ms=t_or_g,
            speedup=t_or_g / t_so_g,
            max_abs_diff=abs(rmse_so_g - rmse_or_g),
            note=f"|ΔCATE-RMSE|; {rmse_so_g:.3f} vs {rmse_or_g:.3f}",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 4 StatOxide vs mature-ecosystem benchmarks.")
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(202606)
    rows: list[BenchRow] = [
        *bench_hist_gbdt_20k(rng),
        *bench_random_forest_5k(rng),
        *bench_dml_plr_5k(rng),
        bench_dml_irm_5k(rng),
        bench_linear_dml_5k(rng),
        *bench_causal_forest_dml_2k(rng),
    ]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "doubleml": dml.__version__,
        "econml": econml.__version__,
        "threads": {
            "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS", "unset"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        },
    }

    if args.json:
        print(json.dumps({"meta": meta, "results": [asdict(r) for r in rows]}, indent=2))
        return

    print("Wave 4 ML Learners & Causal Inference Benchmark Suite (release build)")
    print(
        f"statoxide={meta['statoxide']} | sklearn={meta['scikit_learn']} | "
        f"lightgbm={meta['lightgbm']} | doubleml={meta['doubleml']} | "
        f"econml={meta['econml']} | Python {meta['python']} ({meta['machine']})"
    )
    t_env = meta["threads"]
    print(
        f"Threads: RAYON={t_env['RAYON_NUM_THREADS']} | "
        f"OMP={t_env['OMP_NUM_THREADS']} | OPENBLAS={t_env['OPENBLAS_NUM_THREADS']}"
    )
    print()
    header = (
        f"| {'Workload':<45} | {'Oracle':<22} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Diff':>10} | Notes |"
    )
    sep = f"| {'-' * 45} | {'-' * 22} | {'-' * 14}:| {'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    print(header)
    print(sep)
    for r in rows:
        print(
            f"| {r.workload:<45} | {r.oracle_name:<22} | {r.statoxide_ms:14.3f} | "
            f"{r.oracle_ms:11.3f} | {r.speedup:7.2f}x | {r.max_abs_diff:10.2e} | {r.note} |"
        )


if __name__ == "__main__":
    main()
