"""Hardcore compiled rivals & big-data Python-surface benchmark suite for StatOxide.

Pits StatOxide's Python surface (`so-py`, portable `--release` build) head-to-head
against compiled Python/Rust/C++ statistical & ML rivals on identical inputs,
matched convergence tolerances, matched outputs, and symmetric pinned thread budgets
(`1T` and `4T` across Rayon, OpenMP, OpenBLAS, MKL, vecLib, and Numba):

  1. Big-Data HDFE Econometrics (`so.panel.fit_fe_ols` vs `pyfixest` Rust `within`
     LSMR & Rust MAP, and `linearmodels.PanelOLS`):
     - `hdfe_2way_500k`: N=500,000 unbalanced 2-way FE (10,000 x 60 grid), p=8, cluster SE
     - `hdfe_2way_1m`: N=1,000,000 unbalanced 2-way FE (20,000 x 50), p=8, cluster SE
  2. Big-Data Histogram GBDT (`so.learners.fit_hist_gbdt_{regressor,classifier}` vs
     `xgboost` hist, `lightgbm`, and `sklearn.HistGradientBoosting*`):
     - `gbdt_reg_200k`: N=200,000, p=30, 100 trees, max_depth=6, max_leaves=63
     - `gbdt_clf_200k`: N=200,000, p=30, 100 trees, max_depth=6, max_leaves=63
  3. Batch Time-Series Forecasting (`so.tsa.fit_theta`, `so.tsa.fit_ets` vs
     `statsforecast` `AutoTheta`, `Theta`, and `AutoETS(model="AAA")`, reporting both
     warm steady-state AND cold Numba JIT compilation wall time):
     - `batch_theta_200`: S=200 series x T=200 (m=12, h=12)
     - `batch_ets_200`: S=200 series x T=200 (m=12, h=12, AAA)
  4. Big-Data Survival Analysis (`so.survival.fit_cox_ph`, `concordance_index`,
     `kaplan_meier` vs `scikit-survival` and `lifelines`):
     - `cox_ph_200k`: N=200,000, p=10 Breslow Cox PH
     - `cindex_200k`: N=200,000 Harrell's C-index
     - `km_500k`: N=500,000 Kaplan-Meier survival curve
  5. Hardcore Bayesian NUTS (`so.bayes.ModelBuilder` + `sample_nuts` vs `nutpie`
     compiled Rust NUTS and `PyMC` native NUTS, reporting compile vs sample wall
     time, Bulk/Tail ESS/s, R-hat, and posterior mean `Max Abs Err`):
     - `nuts_logreg_d20`: N=1,000, D=20 (+ intercept), 4 chains x (500 warmup + 500 draws)
     - `nuts_logreg_d100`: N=1,000, D=100 (+ intercept), 4 chains x (500 warmup + 500 draws)
  6. Large-Scale Dense Regression C-order & F-order (`so.reg.fit_glm` Logit,
     `fit_ridge`, `fit_ols` vs `statsmodels` and `scikit-learn`):
     - `glm_logit_200k`: N=200,000, p=20 Binomial Logit (C-order & F-order)
     - `ridge_200k`: N=200,000, p=50 Ridge (C-order & F-order)
     - `ols_200k`: N=200,000, p=50 OLS (C-order & F-order)

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_rivals_hardcore_scale.py --threads 4
    python3 tools/run_benchmarks.py --layer py --filter bench_rivals_hardcore_scale --threads 4
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.metadata
import io
import json
import logging
import math
import os
import platform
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
import pandas as pd

import statoxide as so


@dataclass(frozen=True)
class TimedRun:
    """Timing + RSS summary for a single benchmarked callable."""

    median_ms: float
    iqr_ms: float
    min_ms: float
    peak_rss_kib: int | None
    delta_rss_mib: float | None


@dataclass
class BenchRow:
    """JSON-compatible benchmark row consumed by `tools/run_benchmarks.py`."""

    workload: str
    oracle_name: str
    statoxide_ms: float | None
    oracle_ms: float | None
    speedup: float | None
    max_abs_diff: float | None
    note: str = ""
    statoxide_iqr_ms: float | None = None
    statoxide_min_ms: float | None = None
    oracle_iqr_ms: float | None = None
    oracle_min_ms: float | None = None
    statoxide_peak_rss_kib: int | None = None
    oracle_peak_rss_kib: int | None = None


def _read_proc_status_kib(field: str) -> int | None:
    """Read a KiB memory counter (`VmHWM` or `VmRSS`) from `/proc/self/status`."""
    proc_status = Path("/proc/self/status")
    prefix = f"{field}:"
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith(prefix):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1])
        except OSError:
            pass
    if field == "VmHWM":
        try:
            import resource

            maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if maxrss > 0:
                return maxrss // 1024 if sys.platform == "darwin" else maxrss
        except (ImportError, OSError, ValueError):
            pass
    return None


def _linear_percentile(sorted_vals: list[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = pct * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _measure_ms(
    fn: Callable[[], Any],
    *,
    warmup: int = 1,
    repeats: int = 3,
    silence_stdout: bool = False,
) -> tuple[TimedRun, Any]:
    """Time `fn` with `perf_counter_ns` and capture process VmHWM + delta VmRSS."""

    def _call() -> Any:
        if silence_stdout:
            with contextlib.redirect_stdout(io.StringIO()):
                return fn()
        return fn()

    last: Any = None
    for _ in range(warmup):
        last = _call()

    gc.collect()
    rss_before = _read_proc_status_kib("VmRSS")

    samples_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        last = _call()
        samples_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    rss_after = _read_proc_status_kib("VmRSS")
    hwm_kib = _read_proc_status_kib("VmHWM")
    delta_mib = (
        (rss_after - rss_before) / 1024.0
        if (rss_before is not None and rss_after is not None)
        else None
    )

    ordered = sorted(samples_ms)
    med = _linear_percentile(ordered, 0.50)
    iqr = _linear_percentile(ordered, 0.75) - _linear_percentile(ordered, 0.25)
    return (
        TimedRun(
            median_ms=med,
            iqr_ms=iqr,
            min_ms=ordered[0],
            peak_rss_kib=hwm_kib,
            delta_rss_mib=delta_mib,
        ),
        last,
    )


def _fmt_rss_note(so_t: TimedRun, or_t: TimedRun) -> str:
    parts: list[str] = []
    if so_t.delta_rss_mib is not None and or_t.delta_rss_mib is not None:
        parts.append(f"dRSS={so_t.delta_rss_mib:+.1f}/{or_t.delta_rss_mib:+.1f}MiB")
    if so_t.peak_rss_kib is not None and or_t.peak_rss_kib is not None:
        parts.append(f"HWM={so_t.peak_rss_kib / 1024.0:.0f}/{or_t.peak_rss_kib / 1024.0:.0f}MiB")
    return ", ".join(parts)


def _ok_row(
    *,
    workload: str,
    oracle_name: str,
    so_t: TimedRun,
    or_t: TimedRun,
    max_abs_diff: float,
    note: str = "",
) -> BenchRow:
    if not (
        math.isfinite(so_t.median_ms)
        and math.isfinite(or_t.median_ms)
        and so_t.median_ms > 0.0
        and or_t.median_ms > 0.0
    ):
        raise ValueError(f"{workload}: non-finite or non-positive timing")
    if not math.isfinite(max_abs_diff):
        raise ValueError(f"{workload}: non-finite max_abs_diff={max_abs_diff}")
    rss_note = _fmt_rss_note(so_t, or_t)
    full_note = f"{note}; {rss_note}" if (note and rss_note) else (note or rss_note)
    return BenchRow(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=so_t.median_ms,
        oracle_ms=or_t.median_ms,
        speedup=or_t.median_ms / so_t.median_ms,
        max_abs_diff=float(max_abs_diff),
        note=full_note,
        statoxide_iqr_ms=so_t.iqr_ms,
        statoxide_min_ms=so_t.min_ms,
        oracle_iqr_ms=or_t.iqr_ms,
        oracle_min_ms=or_t.min_ms,
        statoxide_peak_rss_kib=so_t.peak_rss_kib,
        oracle_peak_rss_kib=or_t.peak_rss_kib,
    )


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _expit(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


# =============================================================================
# 1. Big-Data HDFE Econometrics (`so.panel.fit_fe_ols` vs pyfixest & linearmodels)
# =============================================================================


def _bench_hdfe_500k(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    import pyfixest as pf
    from linearmodels.panel import PanelOLS

    if quick:
        n_ent, n_t, n, p = 1_000, 25, 15_000, 8
        repeats = 2
        lm_warmup, lm_repeats = 1, 2
        w500 = "hdfe_2way_500k [quick:15k, 1kx25, p=8]"
    else:
        n_ent, n_t, n, p = 10_000, 60, 500_000, 8
        repeats = 3
        lm_warmup, lm_repeats = 0, 1
        w500 = "hdfe_2way_500k (N=500k, 10kx60 unbal, p=8, CRV1)"

    keep = rng.choice(n_ent * n_t, size=n, replace=False)
    keep.sort()
    fe1 = (keep // n_t).astype(np.int64)
    fe2 = (keep % n_t).astype(np.int64)
    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    beta_true = np.linspace(0.5, -0.5, p)
    y = (
        x @ beta_true
        + rng.normal(0.0, 1.5, size=n_ent)[fe1]
        + rng.normal(0.0, 0.5, size=n_t)[fe2]
        + rng.normal(size=n)
    )
    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(x, columns=cols)
    df["y"] = y
    df["fe1"] = fe1
    df["fe2"] = fe2
    fml = "y ~ " + " + ".join(cols) + " | fe1 + fe2"

    rows: list[BenchRow] = []

    t_so, r_so = _measure_ms(
        lambda: so.panel.fit_fe_ols(
            y,
            x,
            fe_groups=[fe1, fe2],
            vcov="cluster",
            clusters=fe1,
            hdfe_tol=1e-8,
        ),
        warmup=1,
        repeats=repeats,
    )

    dm_lsmr = pf.LsmrDemeaner(fixef_atol=1e-8, fixef_btol=1e-8)
    t_pf_lsmr, r_pf_lsmr = _measure_ms(
        lambda: pf.feols(fml, data=df, vcov={"CRV1": "fe1"}, copy_data=False, demeaner=dm_lsmr),
        warmup=1,
        repeats=repeats,
        silence_stdout=True,
    )
    diff_pf_lsmr = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_pf_lsmr.coef().values)),
            np.max(np.abs(r_so["std_errors"] - r_pf_lsmr.se().values)),
        )
    )
    rows.append(
        _ok_row(
            workload=w500,
            oracle_name="pyfixest.feols (Rust within-LSMR)",
            so_t=t_so,
            or_t=t_pf_lsmr,
            max_abs_diff=diff_pf_lsmr,
            note="tol=1e-8, copy_data=False; max(|d_coef|,|d_se|)",
        )
    )

    dm_map = pf.MapDemeaner(backend="rust", fixef_tol=1e-8)
    t_pf_map, r_pf_map = _measure_ms(
        lambda: pf.feols(fml, data=df, vcov={"CRV1": "fe1"}, copy_data=False, demeaner=dm_map),
        warmup=1,
        repeats=repeats,
        silence_stdout=True,
    )
    diff_pf_map = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_pf_map.coef().values)),
            np.max(np.abs(r_so["std_errors"] - r_pf_map.se().values)),
        )
    )
    rows.append(
        _ok_row(
            workload=w500,
            oracle_name="pyfixest.feols (Rust MAP)",
            so_t=t_so,
            or_t=t_pf_map,
            max_abs_diff=diff_pf_map,
            note="tol=1e-8, copy_data=False; max(|d_coef|,|d_se|)",
        )
    )

    df_lm = df.set_index(["fe1", "fe2"])
    t_lm, r_lm = _measure_ms(
        lambda: PanelOLS(
            df_lm["y"],
            df_lm[cols],
            entity_effects=True,
            time_effects=True,
        ).fit(cov_type="clustered", cluster_entity=True),
        warmup=lm_warmup,
        repeats=lm_repeats,
        silence_stdout=True,
    )
    lm_coef_diff = float(np.max(np.abs(r_so["coefficients"] - r_lm.params.values)))
    lm_se_diff = float(np.max(np.abs(r_so["std_errors"] - r_lm.std_errors.values)))
    rows.append(
        _ok_row(
            workload=w500,
            oracle_name="linearmodels.PanelOLS (2-way FE)",
            so_t=t_so,
            or_t=t_lm,
            max_abs_diff=max(lm_coef_diff, lm_se_diff),
            note=f"d_coef={lm_coef_diff:.2e}, d_se={lm_se_diff:.2e} (nested-FE SSC)",
        )
    )
    return rows


def _bench_hdfe_1m(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    import pyfixest as pf

    if quick:
        n_ent, n_t, n, p = 1_500, 25, 20_000, 8
        repeats = 2
        w1m = "hdfe_2way_1m [quick:20k, 1.5kx25, p=8]"
    else:
        n_ent, n_t, n, p = 20_000, 50, 1_000_000, 8
        repeats = 3
        w1m = "hdfe_2way_1m (N=1M, 20kx50 unbal, p=8, CRV1)"

    fe1 = rng.integers(0, n_ent, size=n, dtype=np.int64)
    span = max(1, n_t - 20)
    fe2 = (fe1 % min(20, n_t) + rng.integers(0, span, size=n, dtype=np.int64)) % n_t
    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    y = (
        x @ np.linspace(0.5, -0.5, p)
        + rng.normal(0.0, 1.5, size=n_ent)[fe1]
        + rng.normal(0.0, 0.5, size=n_t)[fe2]
        + rng.normal(size=n)
    )
    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(x, columns=cols)
    df["y"] = y
    df["fe1"] = fe1
    df["fe2"] = fe2
    fml = "y ~ " + " + ".join(cols) + " | fe1 + fe2"

    rows: list[BenchRow] = []

    t_so, r_so = _measure_ms(
        lambda: so.panel.fit_fe_ols(
            y,
            x,
            fe_groups=[fe1, fe2],
            vcov="cluster",
            clusters=fe1,
            hdfe_tol=1e-8,
        ),
        warmup=1,
        repeats=repeats,
    )

    dm_lsmr = pf.LsmrDemeaner(fixef_atol=1e-8, fixef_btol=1e-8)
    t_pf_lsmr, r_pf_lsmr = _measure_ms(
        lambda: pf.feols(fml, data=df, vcov={"CRV1": "fe1"}, copy_data=False, demeaner=dm_lsmr),
        warmup=1,
        repeats=repeats,
        silence_stdout=True,
    )
    diff_lsmr = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_pf_lsmr.coef().values)),
            np.max(np.abs(r_so["std_errors"] - r_pf_lsmr.se().values)),
        )
    )
    rows.append(
        _ok_row(
            workload=w1m,
            oracle_name="pyfixest.feols (Rust within-LSMR)",
            so_t=t_so,
            or_t=t_pf_lsmr,
            max_abs_diff=diff_lsmr,
            note="tol=1e-8, copy_data=False; max(|d_coef|,|d_se|)",
        )
    )

    dm_map = pf.MapDemeaner(backend="rust", fixef_tol=1e-8)
    t_pf_map, r_pf_map = _measure_ms(
        lambda: pf.feols(fml, data=df, vcov={"CRV1": "fe1"}, copy_data=False, demeaner=dm_map),
        warmup=1,
        repeats=repeats,
        silence_stdout=True,
    )
    diff_map = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_pf_map.coef().values)),
            np.max(np.abs(r_so["std_errors"] - r_pf_map.se().values)),
        )
    )
    rows.append(
        _ok_row(
            workload=w1m,
            oracle_name="pyfixest.feols (Rust MAP)",
            so_t=t_so,
            or_t=t_pf_map,
            max_abs_diff=diff_map,
            note="tol=1e-8, copy_data=False; max(|d_coef|,|d_se|)",
        )
    )
    return rows


def bench_hdfe_scale(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    rows = _bench_hdfe_500k(rng, quick=quick)
    gc.collect()
    rows.extend(_bench_hdfe_1m(rng, quick=quick))
    gc.collect()
    return rows


# =============================================================================
# 2. Big-Data GBDT (`so.learners` vs xgboost, lightgbm, sklearn)
# =============================================================================


def bench_gbdt_scale(rng: np.random.Generator, *, threads: int, quick: bool) -> list[BenchRow]:
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import log_loss, roc_auc_score

    if quick:
        n, p, n_trees, n_te = 5_000, 20, 25, 1_000
        warmup, repeats = 0, 2
        w_reg = "gbdt_reg_200k [quick:5k, p=20, 25t, d=6]"
        w_clf = "gbdt_clf_200k [quick:5k, p=20, 25t, d=6]"
    else:
        n, p, n_trees, n_te = 200_000, 30, 100, 10_000
        warmup, repeats = 1, 3
        w_reg = "gbdt_reg_200k (N=200k, p=30, 100t, d=6)"
        w_clf = "gbdt_clf_200k (N=200k, p=30, 100t, d=6)"

    x = np.ascontiguousarray(rng.normal(size=(n, p)))
    y_reg = (
        2.0 * np.sin(x[:, 0])
        + 1.5 * x[:, 1] * x[:, 2]
        - x[:, 3] ** 2
        + 0.5 * x[:, 4]
        + rng.normal(0.0, 0.5, size=n)
    )
    logits = 1.5 * np.sin(x[:, 0]) + 1.2 * x[:, 1] - 0.9 * x[:, 2] + 0.6 * x[:, 3] * x[:, 4]
    y_clf = (rng.uniform(size=n) < _expit(logits)).astype(np.float64)
    y_clf_i = y_clf.astype(np.int64)

    x_te = np.ascontiguousarray(rng.normal(size=(n_te, p)))
    y_reg_te = (
        2.0 * np.sin(x_te[:, 0])
        + 1.5 * x_te[:, 1] * x_te[:, 2]
        - x_te[:, 3] ** 2
        + 0.5 * x_te[:, 4]
        + rng.normal(0.0, 0.5, size=n_te)
    )
    logits_te = (
        1.5 * np.sin(x_te[:, 0])
        + 1.2 * x_te[:, 1]
        - 0.9 * x_te[:, 2]
        + 0.6 * x_te[:, 3] * x_te[:, 4]
    )
    y_clf_te = (rng.uniform(size=n_te) < _expit(logits_te)).astype(np.int64)

    rows: list[BenchRow] = []

    # 2a. GBDT Regressor
    t_so_reg, m_so_reg = _measure_ms(
        lambda: so.learners.fit_hist_gbdt_regressor(
            x,
            y_reg,
            n_estimators=n_trees,
            learning_rate=0.1,
            max_depth=6,
            max_leaves=63,
            min_samples_leaf=20,
            l2_reg=1.0,
            max_bins=255,
            seed=42,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    rmse_so = float(np.sqrt(np.mean((m_so_reg.predict(x_te) - y_reg_te) ** 2)))

    t_xgb_reg, m_xgb_reg = _measure_ms(
        lambda: xgb.XGBRegressor(
            n_estimators=n_trees,
            learning_rate=0.1,
            max_depth=6,
            max_bin=256,
            reg_lambda=1.0,
            min_child_weight=20.0,
            tree_method="hist",
            n_jobs=threads,
            random_state=42,
            verbosity=0,
        ).fit(x, y_reg),
        warmup=warmup,
        repeats=repeats,
    )
    rmse_xgb = float(np.sqrt(np.mean((m_xgb_reg.predict(x_te) - y_reg_te) ** 2)))
    rows.append(
        _ok_row(
            workload=w_reg,
            oracle_name="xgboost.XGBRegressor(hist)",
            so_t=t_so_reg,
            or_t=t_xgb_reg,
            max_abs_diff=abs(rmse_so - rmse_xgb),
            note=f"|dRMSE|; RMSE={rmse_so:.4f} vs {rmse_xgb:.4f}",
        )
    )

    t_lgb_reg, m_lgb_reg = _measure_ms(
        lambda: lgb.LGBMRegressor(
            n_estimators=n_trees,
            learning_rate=0.1,
            max_depth=6,
            num_leaves=63,
            min_child_samples=20,
            reg_lambda=1.0,
            max_bin=255,
            n_jobs=threads,
            random_state=42,
            verbosity=-1,
        ).fit(x, y_reg),
        warmup=warmup,
        repeats=repeats,
    )
    rmse_lgb = float(np.sqrt(np.mean((m_lgb_reg.predict(x_te) - y_reg_te) ** 2)))
    rows.append(
        _ok_row(
            workload=w_reg,
            oracle_name="lightgbm.LGBMRegressor",
            so_t=t_so_reg,
            or_t=t_lgb_reg,
            max_abs_diff=abs(rmse_so - rmse_lgb),
            note=f"|dRMSE|; RMSE={rmse_so:.4f} vs {rmse_lgb:.4f}",
        )
    )

    t_sk_reg, m_sk_reg = _measure_ms(
        lambda: HistGradientBoostingRegressor(
            max_iter=n_trees,
            learning_rate=0.1,
            max_depth=6,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=1.0,
            max_bins=255,
            early_stopping=False,
            random_state=42,
        ).fit(x, y_reg),
        warmup=warmup,
        repeats=repeats,
    )
    rmse_sk = float(np.sqrt(np.mean((m_sk_reg.predict(x_te) - y_reg_te) ** 2)))
    rows.append(
        _ok_row(
            workload=w_reg,
            oracle_name="sklearn.HistGBDTRegressor",
            so_t=t_so_reg,
            or_t=t_sk_reg,
            max_abs_diff=abs(rmse_so - rmse_sk),
            note=f"|dRMSE|; RMSE={rmse_so:.4f} vs {rmse_sk:.4f}",
        )
    )

    # 2b. GBDT Classifier
    t_so_clf, m_so_clf = _measure_ms(
        lambda: so.learners.fit_hist_gbdt_classifier(
            x,
            y_clf,
            n_estimators=n_trees,
            learning_rate=0.1,
            max_depth=6,
            max_leaves=63,
            min_samples_leaf=20,
            l2_reg=1.0,
            max_bins=255,
            seed=42,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    p_so = np.clip(m_so_clf.predict_proba(x_te), 1e-12, 1.0 - 1e-12)
    auc_so = float(roc_auc_score(y_clf_te, p_so))
    ll_so = float(log_loss(y_clf_te, p_so))

    t_xgb_clf, m_xgb_clf = _measure_ms(
        lambda: xgb.XGBClassifier(
            n_estimators=n_trees,
            learning_rate=0.1,
            max_depth=6,
            max_bin=256,
            reg_lambda=1.0,
            min_child_weight=5.0,
            tree_method="hist",
            n_jobs=threads,
            random_state=42,
            verbosity=0,
        ).fit(x, y_clf_i),
        warmup=warmup,
        repeats=repeats,
    )
    p_xgb = np.clip(m_xgb_clf.predict_proba(x_te)[:, 1], 1e-12, 1.0 - 1e-12)
    auc_xgb = float(roc_auc_score(y_clf_te, p_xgb))
    ll_xgb = float(log_loss(y_clf_te, p_xgb))
    rows.append(
        _ok_row(
            workload=w_clf,
            oracle_name="xgboost.XGBClassifier(hist)",
            so_t=t_so_clf,
            or_t=t_xgb_clf,
            max_abs_diff=abs(auc_so - auc_xgb),
            note=f"|dAUC|; AUC={auc_so:.4f}/{auc_xgb:.4f}, LogLoss={ll_so:.4f}/{ll_xgb:.4f}",
        )
    )

    t_lgb_clf, m_lgb_clf = _measure_ms(
        lambda: lgb.LGBMClassifier(
            n_estimators=n_trees,
            learning_rate=0.1,
            max_depth=6,
            num_leaves=63,
            min_child_samples=20,
            reg_lambda=1.0,
            max_bin=255,
            n_jobs=threads,
            random_state=42,
            verbosity=-1,
        ).fit(x, y_clf_i),
        warmup=warmup,
        repeats=repeats,
    )
    p_lgb = np.clip(m_lgb_clf.predict_proba(x_te)[:, 1], 1e-12, 1.0 - 1e-12)
    auc_lgb = float(roc_auc_score(y_clf_te, p_lgb))
    ll_lgb = float(log_loss(y_clf_te, p_lgb))
    rows.append(
        _ok_row(
            workload=w_clf,
            oracle_name="lightgbm.LGBMClassifier",
            so_t=t_so_clf,
            or_t=t_lgb_clf,
            max_abs_diff=abs(auc_so - auc_lgb),
            note=f"|dAUC|; AUC={auc_so:.4f}/{auc_lgb:.4f}, LogLoss={ll_so:.4f}/{ll_lgb:.4f}",
        )
    )

    t_sk_clf, m_sk_clf = _measure_ms(
        lambda: HistGradientBoostingClassifier(
            max_iter=n_trees,
            learning_rate=0.1,
            max_depth=6,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=1.0,
            max_bins=255,
            early_stopping=False,
            random_state=42,
        ).fit(x, y_clf_i),
        warmup=warmup,
        repeats=repeats,
    )
    p_sk = np.clip(m_sk_clf.predict_proba(x_te)[:, 1], 1e-12, 1.0 - 1e-12)
    auc_sk = float(roc_auc_score(y_clf_te, p_sk))
    ll_sk = float(log_loss(y_clf_te, p_sk))
    rows.append(
        _ok_row(
            workload=w_clf,
            oracle_name="sklearn.HistGBDTClassifier",
            so_t=t_so_clf,
            or_t=t_sk_clf,
            max_abs_diff=abs(auc_so - auc_sk),
            note=f"|dAUC|; AUC={auc_so:.4f}/{auc_sk:.4f}, LogLoss={ll_so:.4f}/{ll_sk:.4f}",
        )
    )

    return rows


# =============================================================================
# 3. Batch Time-Series Forecasting (`so.tsa` vs `statsforecast`)
# =============================================================================


def _align_statsforecast_preds(
    fc_df: pd.DataFrame,
    col: str,
    n_series: int,
    horizon: int,
) -> np.ndarray:
    """Extract `(n_series, horizon)` matrix in `s0..s{S-1}` order from StatsForecast output."""
    out = np.empty((n_series, horizon), dtype=np.float64)
    grouped = fc_df.groupby("unique_id", sort=False)
    for i in range(n_series):
        sub = grouped.get_group(f"s{i}").sort_values("ds")
        out[i, :] = sub[col].to_numpy(dtype=np.float64)
    return out


def bench_batch_tsa(rng: np.random.Generator, *, threads: int, quick: bool) -> list[BenchRow]:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, AutoTheta, Theta

    m, h = 12, 12
    if quick:
        n_series, t_len = 16, 120
        so_repeats, sf_repeats = 3, 1
        w_theta = "batch_theta_200 [quick:S=16, T=120, m=12]"
        w_ets = "batch_ets_200 [quick:S=16, T=120, m=12]"
    else:
        n_series, t_len = 200, 200
        so_repeats, sf_repeats = 5, 3
        w_theta = "batch_theta_200 (S=200, T=200, m=12, h=12)"
        w_ets = "batch_ets_200 (S=200, T=200, m=12, h=12, AAA)"

    t_idx = np.arange(t_len, dtype=np.float64)
    season = 5.0 * np.sin(2.0 * np.pi * t_idx / m)
    series = [
        np.ascontiguousarray(
            100.0
            + rng.uniform(0.05, 0.2) * t_idx
            + rng.uniform(0.8, 1.2) * season
            + rng.normal(0.0, 1.0, size=t_len)
        )
        for _ in range(n_series)
    ]
    df = pd.DataFrame(
        {
            "unique_id": np.repeat([f"s{i}" for i in range(n_series)], t_len),
            "ds": np.tile(np.arange(1, t_len + 1, dtype=np.int64), n_series),
            "y": np.concatenate(series),
        }
    )

    rows: list[BenchRow] = []

    # 3a. Batch Theta (so.tsa.fit_theta Python loop vs StatsForecast AutoTheta & classic Theta)
    t_so_th, r_so_th = _measure_ms(
        lambda: [so.tsa.fit_theta(y, period=m, forecast_steps=h) for y in series],
        warmup=1,
        repeats=so_repeats,
    )
    so_th_mat = np.vstack(
        [np.asarray(res["forecast"]["mean"], dtype=np.float64) for res in r_so_th]
    )

    t_sf_ath_cold, _ = _measure_ms(
        lambda: StatsForecast(
            models=[AutoTheta(season_length=m)],
            freq=1,
            n_jobs=threads,
        ).forecast(df=df, h=h),
        warmup=0,
        repeats=1,
        silence_stdout=True,
    )
    t_sf_ath_warm, fc_ath = _measure_ms(
        lambda: StatsForecast(
            models=[AutoTheta(season_length=m)],
            freq=1,
            n_jobs=threads,
        ).forecast(df=df, h=h),
        warmup=0,
        repeats=sf_repeats,
        silence_stdout=True,
    )
    sf_ath_mat = _align_statsforecast_preds(fc_ath, "AutoTheta", n_series, h)
    abs_ath = np.abs(so_th_mat - sf_ath_mat)
    rel_ath_pct = float(np.mean(abs_ath / np.maximum(np.abs(sf_ath_mat), 1e-12)) * 100.0)
    rows.append(
        _ok_row(
            workload=w_theta,
            oracle_name="statsforecast.AutoTheta(m=12)",
            so_t=t_so_th,
            or_t=t_sf_ath_warm,
            max_abs_diff=float(np.max(abs_ath)),
            note=(
                f"warm steady-state (cold+JIT={t_sf_ath_cold.median_ms:.1f}ms); "
                f"med_diff={float(np.median(abs_ath)):.3f}, mean_rel={rel_ath_pct:.2f}% "
                "(AutoTheta searches 4 models vs SO classic Theta)"
            ),
        )
    )

    t_sf_th_cold, _ = _measure_ms(
        lambda: StatsForecast(
            models=[Theta(season_length=m)],
            freq=1,
            n_jobs=threads,
        ).forecast(df=df, h=h),
        warmup=0,
        repeats=1,
        silence_stdout=True,
    )
    t_sf_th_warm, fc_th = _measure_ms(
        lambda: StatsForecast(
            models=[Theta(season_length=m)],
            freq=1,
            n_jobs=threads,
        ).forecast(df=df, h=h),
        warmup=0,
        repeats=sf_repeats,
        silence_stdout=True,
    )
    sf_th_mat = _align_statsforecast_preds(fc_th, "Theta", n_series, h)
    abs_th = np.abs(so_th_mat - sf_th_mat)
    rel_th_pct = float(np.mean(abs_th / np.maximum(np.abs(sf_th_mat), 1e-12)) * 100.0)
    rows.append(
        _ok_row(
            workload=w_theta,
            oracle_name="statsforecast.Theta(m=12)",
            so_t=t_so_th,
            or_t=t_sf_th_warm,
            max_abs_diff=float(np.max(abs_th)),
            note=(
                f"warm steady-state (cold+JIT={t_sf_th_cold.median_ms:.1f}ms); "
                f"med_diff={float(np.median(abs_th)):.3f}, mean_rel={rel_th_pct:.2f}% (1:1 classic)"
            ),
        )
    )

    # 3b. Batch ETS(AAA)
    t_so_ets, r_so_ets = _measure_ms(
        lambda: [
            so.tsa.fit_ets(
                y,
                error="additive",
                trend="additive",
                seasonal="additive",
                period=m,
                forecast_steps=h,
            )
            for y in series
        ],
        warmup=1,
        repeats=so_repeats,
    )
    so_ets_mat = np.vstack(
        [np.asarray(res["forecast"]["mean"], dtype=np.float64) for res in r_so_ets]
    )

    t_sf_ets_cold, _ = _measure_ms(
        lambda: StatsForecast(
            models=[AutoETS(season_length=m, model="AAA")],
            freq=1,
            n_jobs=threads,
        ).forecast(df=df, h=h),
        warmup=0,
        repeats=1,
        silence_stdout=True,
    )
    t_sf_ets_warm, fc_ets = _measure_ms(
        lambda: StatsForecast(
            models=[AutoETS(season_length=m, model="AAA")],
            freq=1,
            n_jobs=threads,
        ).forecast(df=df, h=h),
        warmup=0,
        repeats=sf_repeats,
        silence_stdout=True,
    )
    sf_ets_mat = _align_statsforecast_preds(fc_ets, "AutoETS", n_series, h)
    abs_ets = np.abs(so_ets_mat - sf_ets_mat)
    rel_ets_pct = float(np.mean(abs_ets / np.maximum(np.abs(sf_ets_mat), 1e-12)) * 100.0)
    rows.append(
        _ok_row(
            workload=w_ets,
            oracle_name="statsforecast.AutoETS(AAA,m=12)",
            so_t=t_so_ets,
            or_t=t_sf_ets_warm,
            max_abs_diff=float(np.max(abs_ets)),
            note=(
                f"warm steady-state (cold+JIT={t_sf_ets_cold.median_ms:.1f}ms); "
                f"med_diff={float(np.median(abs_ets)):.3f}, mean_rel={rel_ets_pct:.2f}%"
            ),
        )
    )

    return rows


# =============================================================================
# 4. Big-Data Survival (`so.survival` vs `scikit-survival` & `lifelines`)
# =============================================================================


def _bench_cox_and_cindex(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index as ll_cindex
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored

    rows: list[BenchRow] = []

    if quick:
        n_cox, p_cox = 8_000, 10
        so_rep, sk_warm, sk_rep, ll_warm, ll_rep = 2, 1, 2, 1, 2
        w_cox = "cox_ph_200k [quick:8k, p=10, breslow]"
        n_ci = 3_000
        ci_so_rep, ci_sk_warm, ci_sk_rep, ci_ll_rep = 3, 1, 2, 2
        w_ci = "cindex_200k [quick:3k]"
    else:
        n_cox, p_cox = 200_000, 10
        so_rep, sk_warm, sk_rep, ll_warm, ll_rep = 3, 1, 2, 0, 1
        w_cox = "cox_ph_200k (N=200k, p=10, breslow)"
        n_ci = 200_000
        ci_so_rep, ci_sk_warm, ci_sk_rep, ci_ll_rep = 5, 0, 1, 3
        w_ci = "cindex_200k (N=200k)"

    x_cox = np.ascontiguousarray(rng.normal(size=(n_cox, p_cox)))
    beta_cox = rng.normal(0.0, 0.2, size=p_cox)
    t_cox = rng.exponential(np.exp(-(x_cox @ beta_cox)))
    e_cox_b = rng.uniform(size=n_cox) < 0.7
    e_cox_f = e_cox_b.astype(np.float64)

    y_sk = np.empty(n_cox, dtype=[("event", bool), ("time", np.float64)])
    y_sk["event"] = e_cox_b
    y_sk["time"] = t_cox

    df_ll = pd.DataFrame(x_cox, columns=[f"x{j}" for j in range(p_cox)])
    df_ll["T"] = t_cox
    df_ll["E"] = e_cox_b.astype(np.int64)

    t_so_cox, r_so_cox = _measure_ms(
        lambda: so.survival.fit_cox_ph(t_cox, e_cox_f, x_cox, ties="breslow", tol=1e-9),
        warmup=1,
        repeats=so_rep,
    )
    so_coef = np.asarray(r_so_cox["coef"], dtype=np.float64)

    t_sk_cox, r_sk_cox = _measure_ms(
        lambda: CoxPHSurvivalAnalysis(alpha=0.0, ties="breslow", tol=1e-9, n_iter=100).fit(
            x_cox, y_sk
        ),
        warmup=sk_warm,
        repeats=sk_rep,
    )
    rows.append(
        _ok_row(
            workload=w_cox,
            oracle_name="sksurv.CoxPHSurvivalAnalysis(breslow)",
            so_t=t_so_cox,
            or_t=t_sk_cox,
            max_abs_diff=float(np.max(np.abs(so_coef - r_sk_cox.coef_))),
            note="alpha=0.0, tol=1e-9; max|d_coef|",
        )
    )

    t_ll_cox, r_ll_cox = _measure_ms(
        lambda: CoxPHFitter().fit(df_ll, duration_col="T", event_col="E"),
        warmup=ll_warm,
        repeats=ll_rep,
    )
    rows.append(
        _ok_row(
            workload=w_cox,
            oracle_name="lifelines.CoxPHFitter",
            so_t=t_so_cox,
            or_t=t_ll_cox,
            max_abs_diff=float(np.max(np.abs(so_coef - r_ll_cox.params_.to_numpy()))),
            note="continuous times (no ties); max|d_coef|",
        )
    )

    # Harrell's C-index
    t_ci = t_cox[:n_ci]
    e_ci_b = e_cox_b[:n_ci]
    e_ci_f = e_cox_f[:n_ci]
    risk_ci = rng.normal(size=n_ci)
    surv_score_ci = -risk_ci

    t_so_ci, c_so = _measure_ms(
        lambda: so.survival.concordance_index(t_ci, e_ci_f, surv_score_ci),
        warmup=1,
        repeats=ci_so_rep,
    )
    t_sk_ci, c_sk_tup = _measure_ms(
        lambda: concordance_index_censored(e_ci_b, t_ci, risk_ci, tied_tol=0.0),
        warmup=ci_sk_warm,
        repeats=ci_sk_rep,
    )
    rows.append(
        _ok_row(
            workload=w_ci,
            oracle_name="sksurv.concordance_index_censored",
            so_t=t_so_ci,
            or_t=t_sk_ci,
            max_abs_diff=abs(float(c_so) - float(c_sk_tup[0])),
            note="tied_tol=0.0; SO O(N log N) Fenwick vs sksurv O(N^2) Cython",
        )
    )

    t_ll_ci, c_ll = _measure_ms(
        lambda: ll_cindex(t_ci, surv_score_ci, e_ci_b),
        warmup=1,
        repeats=ci_ll_rep,
    )
    rows.append(
        _ok_row(
            workload=w_ci,
            oracle_name="lifelines.concordance_index",
            so_t=t_so_ci,
            or_t=t_ll_ci,
            max_abs_diff=abs(float(c_so) - float(c_ll)),
            note="O(N log N) tree vs SO O(N log N) Fenwick",
        )
    )
    return rows


def _bench_km(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    from lifelines import KaplanMeierFitter
    from sksurv.nonparametric import kaplan_meier_estimator

    if quick:
        n_km = 15_000
        km_rep = 3
        w_km = "km_500k [quick:15k]"
    else:
        n_km = 500_000
        km_rep = 5
        w_km = "km_500k (N=500k)"

    t_km = rng.exponential(1.0, size=n_km)
    e_km_b = rng.uniform(size=n_km) < 0.7
    e_km_f = e_km_b.astype(np.float64)

    rows: list[BenchRow] = []
    t_so_km, r_so_km = _measure_ms(
        lambda: so.survival.kaplan_meier(t_km, e_km_f),
        warmup=1,
        repeats=km_rep,
    )
    so_times = np.asarray(r_so_km["timeline"], dtype=np.float64)
    so_surv = np.asarray(r_so_km["survival"], dtype=np.float64)

    t_sk_km, (sk_times, sk_surv) = _measure_ms(
        lambda: kaplan_meier_estimator(e_km_b, t_km),
        warmup=1,
        repeats=km_rep,
    )
    idx_sk = np.searchsorted(sk_times, so_times)
    diff_sk_km = float(np.max(np.abs(so_surv - sk_surv[idx_sk])))
    rows.append(
        _ok_row(
            workload=w_km,
            oracle_name="sksurv.kaplan_meier_estimator",
            so_t=t_so_km,
            or_t=t_sk_km,
            max_abs_diff=diff_sk_km,
            note="max|dS(t)| across all unique times",
        )
    )

    t_ll_km, r_ll_km = _measure_ms(
        lambda: KaplanMeierFitter().fit(t_km, e_km_b),
        warmup=1,
        repeats=km_rep,
    )
    ll_times = r_ll_km.survival_function_.index.to_numpy(dtype=np.float64)
    ll_surv = r_ll_km.survival_function_["KM_estimate"].to_numpy(dtype=np.float64)
    idx_ll = np.searchsorted(ll_times, so_times)
    diff_ll_km = float(np.max(np.abs(so_surv - ll_surv[idx_ll])))
    rows.append(
        _ok_row(
            workload=w_km,
            oracle_name="lifelines.KaplanMeierFitter",
            so_t=t_so_km,
            or_t=t_ll_km,
            max_abs_diff=diff_ll_km,
            note="max|dS(t)| across all unique times",
        )
    )
    return rows


def bench_survival_scale(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    rows = _bench_cox_and_cindex(rng, quick=quick)
    gc.collect()
    rows.extend(_bench_km(rng, quick=quick))
    gc.collect()
    return rows


# =============================================================================
# 5. Hardcore Bayesian NUTS (`so.bayes` vs `nutpie` Rust NUTS & `PyMC`)
# =============================================================================


def _compute_nuts_ess_stats(
    draws_3d: np.ndarray,
    sample_ms: float,
) -> dict[str, float]:
    """Compute split-rank Bulk/Tail ESS, ESS/s, max R-hat, and max MCSE on `(C, S, P)` draws."""
    n_params = draws_3d.shape[2]
    bulks = [float(so.bayes.ess_bulk(draws_3d[:, :, j])) for j in range(n_params)]
    tails = [float(so.bayes.ess_tail(draws_3d[:, :, j])) for j in range(n_params)]
    rhats = [float(so.bayes.r_hat(draws_3d[:, :, j])) for j in range(n_params)]
    mcses = [float(so.bayes.mcse_mean(draws_3d[:, :, j])) for j in range(n_params)]
    sec = sample_ms / 1000.0
    return {
        "min_bulk_ess": min(bulks),
        "med_bulk_ess": float(np.median(bulks)),
        "min_tail_ess": min(tails),
        "med_tail_ess": float(np.median(tails)),
        "min_bulk_ess_s": min(bulks) / sec,
        "med_bulk_ess_s": float(np.median(bulks)) / sec,
        "min_tail_ess_s": min(tails) / sec,
        "med_tail_ess_s": float(np.median(tails)) / sec,
        "max_rhat": max(rhats),
        "max_mcse": max(mcses),
    }


def _extract_pymc_posterior_3d(trace: Any) -> np.ndarray:
    a = np.asarray(trace.posterior["intercept"], dtype=np.float64)
    b = np.asarray(trace.posterior["beta"], dtype=np.float64)
    return np.concatenate([a[:, :, None], b], axis=2)


def _build_so_logreg(x: np.ndarray, y: np.ndarray, d: int) -> Any:
    mb = so.bayes.ModelBuilder()
    alpha = mb.normal("intercept", 0.0, 5.0)
    beta = mb.normal_vec("beta", d, 0.0, 2.5)
    mb.observe_linear_bernoulli_logit("y", x, beta, y, intercept=alpha)
    return mb.compile()


def _build_nutpie_logreg(
    pm: Any, nutpie: Any, x: np.ndarray, y: np.ndarray, d: int
) -> tuple[Any, Any]:
    with pm.Model() as model:
        a = pm.Normal("intercept", mu=0.0, sigma=5.0)
        b = pm.Normal("beta", mu=0.0, sigma=2.5, shape=d)
        pm.Bernoulli("y", logit_p=a + pm.math.dot(x, b), observed=y)
    compiled = nutpie.compile_pymc_model(model)
    return model, compiled


def bench_bayes_nuts_scale(
    rng: np.random.Generator, *, threads: int, quick: bool
) -> list[BenchRow]:
    import nutpie
    import pymc as pm

    for logger_name in ("pymc", "pytensor", "nutpie", "arviz"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)

    rows: list[BenchRow] = []

    specs = (
        [
            ("nuts_logreg_d20 [quick:250, D=8, 2x120]", 250, 8, 2, 120, 120, 1, True),
            ("nuts_logreg_d100 [quick:250, D=20, 2x120]", 250, 20, 2, 120, 120, 1, False),
        ]
        if quick
        else [
            (
                "nuts_logreg_d20 (N=1k, D=20, 4x(500+500))",
                1_000,
                20,
                4,
                500,
                500,
                3,
                True,
            ),
            (
                "nuts_logreg_d100 (N=1k, D=100, 4x(500+500))",
                1_000,
                100,
                4,
                500,
                500,
                2,
                False,
            ),
        ]
    )

    for w_name, n, d, n_chains, n_warmup, n_draws, sample_repeats, include_pymc_native in specs:
        scale = 1.0 / math.sqrt(d) if d >= 50 else 1.0
        x = np.ascontiguousarray(rng.normal(size=(n, d)) * scale)
        beta_true = rng.normal(0.0, 0.3 if d < 50 else 0.5, size=d)
        logits = 0.2 + x @ beta_true
        y = (rng.uniform(size=n) < _expit(logits)).astype(np.float64)

        t_so_compile, compiled_so = _measure_ms(
            lambda x_=x, y_=y, d_=d: _build_so_logreg(x_, y_, d_),
            warmup=0,
            repeats=1,
        )
        t_so_sample, idata_so = _measure_ms(
            lambda cm=compiled_so, nd=n_draws, nw=n_warmup, nc=n_chains: cm.sample_nuts(
                n_draws=nd,
                n_warmup=nw,
                n_chains=nc,
                target_accept=0.8,
                compute_log_lik=False,
                seed=42,
            ),
            warmup=0,
            repeats=sample_repeats,
        )
        so_draws = np.asarray(idata_so.posterior_array(), dtype=np.float64)
        so_means = so_draws.mean(axis=(0, 1))
        so_ess = _compute_nuts_ess_stats(so_draws, t_so_sample.median_ms)

        t_np_compile, (pm_model, compiled_np) = _measure_ms(
            lambda x_=x, y_=y, d_=d: _build_nutpie_logreg(pm, nutpie, x_, y_, d_),
            warmup=0,
            repeats=1,
            silence_stdout=True,
        )
        t_np_sample, trace_np = _measure_ms(
            lambda cm=compiled_np, nd=n_draws, nw=n_warmup, nc=n_chains: nutpie.sample(
                cm,
                draws=nd,
                tune=nw,
                chains=nc,
                cores=min(threads, nc),
                target_accept=0.8,
                seed=42,
                progress_bar=False,
            ),
            warmup=0,
            repeats=sample_repeats,
            silence_stdout=True,
        )
        np_draws = _extract_pymc_posterior_3d(trace_np)
        np_means = np_draws.mean(axis=(0, 1))
        np_ess = _compute_nuts_ess_stats(np_draws, t_np_sample.median_ms)
        mean_diff_np = float(np.max(np.abs(so_means - np_means)))

        so_total_ms = t_so_compile.median_ms + t_so_sample.median_ms
        np_total_ms = t_np_compile.median_ms + t_np_sample.median_ms
        rows.append(
            _ok_row(
                workload=w_name,
                oracle_name="nutpie.sample (Rust NUTS)",
                so_t=t_so_sample,
                or_t=t_np_sample,
                max_abs_diff=mean_diff_np,
                note=(
                    f"sample_only (compile={t_so_compile.median_ms:.1f}/"
                    f"{t_np_compile.median_ms:.0f}ms, "
                    f"total={so_total_ms:.0f}/{np_total_ms:.0f}ms); "
                    f"BulkESS/s(med)={so_ess['med_bulk_ess_s']:.0f}/"
                    f"{np_ess['med_bulk_ess_s']:.0f} "
                    f"(min={so_ess['min_bulk_ess_s']:.0f}/{np_ess['min_bulk_ess_s']:.0f}); "
                    f"TailESS/s(med)={so_ess['med_tail_ess_s']:.0f}/"
                    f"{np_ess['med_tail_ess_s']:.0f}; "
                    f"maxRhat={so_ess['max_rhat']:.3f}/{np_ess['max_rhat']:.3f}; "
                    f"maxMCSE={max(so_ess['max_mcse'], np_ess['max_mcse']):.4f}"
                ),
            )
        )

        if include_pymc_native:
            t_pm_sample, trace_pm = _measure_ms(
                lambda m_=pm_model, nd=n_draws, nw=n_warmup, nc=n_chains: pm.sample(
                    draws=nd,
                    tune=nw,
                    chains=nc,
                    cores=min(threads, nc),
                    target_accept=0.8,
                    random_seed=42,
                    nuts_sampler="pymc",
                    progressbar=False,
                    compute_convergence_checks=False,
                    model=m_,
                ),
                warmup=0,
                repeats=1,
                silence_stdout=True,
            )
            pm_draws = _extract_pymc_posterior_3d(trace_pm)
            pm_means = pm_draws.mean(axis=(0, 1))
            pm_ess = _compute_nuts_ess_stats(pm_draws, t_pm_sample.median_ms)
            mean_diff_pm = float(np.max(np.abs(so_means - pm_means)))
            rows.append(
                _ok_row(
                    workload=w_name,
                    oracle_name="pymc.sample (nuts_sampler=pymc)",
                    so_t=t_so_sample,
                    or_t=t_pm_sample,
                    max_abs_diff=mean_diff_pm,
                    note=(
                        f"BulkESS/s(med)={so_ess['med_bulk_ess_s']:.0f}/"
                        f"{pm_ess['med_bulk_ess_s']:.0f}; "
                        f"TailESS/s(med)={so_ess['med_tail_ess_s']:.0f}/"
                        f"{pm_ess['med_tail_ess_s']:.0f}; "
                        f"maxRhat={so_ess['max_rhat']:.3f}/{pm_ess['max_rhat']:.3f}"
                    ),
                )
            )

    return rows


# =============================================================================
# 6. Large-Scale Dense Regression C-order & F-order (`so.reg` vs sm/sklearn)
# =============================================================================


def _bench_glm_logit_dual(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    import statsmodels.api as sm
    from sklearn.linear_model import LogisticRegression

    if quick:
        n, p_l, rep_glm, tag = 15_000, 20, 2, "[quick:15k]"
    else:
        n, p_l, rep_glm, tag = 200_000, 20, 3, "(N=200k)"

    xc_l = np.ascontiguousarray(rng.normal(size=(n, p_l)))
    xf_l = np.asfortranarray(xc_l)
    xc_l_int = np.ascontiguousarray(np.column_stack([np.ones(n), xc_l]))
    xf_l_int = np.asfortranarray(xc_l_int)
    beta_l = rng.normal(0.0, 0.3, size=p_l)
    y_bin = (rng.uniform(size=n) < _expit(0.2 + xc_l @ beta_l)).astype(np.float64)
    y_bin_i = y_bin.astype(np.int64)

    rows: list[BenchRow] = []
    for order_tag, xm_int, xm_no_int in (
        ("C-order", xc_l_int, xc_l),
        ("F-order", xf_l_int, xf_l),
    ):
        w_glm = f"glm_logit_200k {tag} p={p_l} [{order_tag}]"
        t_so_glm, r_so_glm = _measure_ms(
            lambda x_=xm_int: so.reg.fit_glm(
                x_, y_bin, family="binomial", link="logit", compute_ame=False
            ),
            warmup=1,
            repeats=rep_glm,
        )
        so_coef = np.asarray(r_so_glm["coefficients"], dtype=np.float64)

        t_sm_glm, r_sm_glm = _measure_ms(
            lambda x_=xm_int: sm.GLM(y_bin, x_, family=sm.families.Binomial()).fit(tol=1e-10),
            warmup=1,
            repeats=rep_glm,
        )
        diff_sm = float(
            max(
                np.max(np.abs(so_coef - r_sm_glm.params)),
                np.max(np.abs(r_so_glm["std_errors"] - r_sm_glm.bse)),
            )
        )
        rows.append(
            _ok_row(
                workload=w_glm,
                oracle_name="statsmodels.GLM(Binomial)",
                so_t=t_so_glm,
                or_t=t_sm_glm,
                max_abs_diff=diff_sm,
                note="compute_ame=False, tol=1e-10; max(|d_coef|,|d_se|)",
            )
        )

        t_sk_glm, r_sk_glm = _measure_ms(
            lambda x_=xm_no_int: LogisticRegression(
                C=1e9, tol=1e-8, max_iter=100, solver="lbfgs"
            ).fit(x_, y_bin_i),
            warmup=1,
            repeats=rep_glm,
        )
        sk_coef = np.concatenate([[float(r_sk_glm.intercept_[0])], r_sk_glm.coef_[0]])
        rows.append(
            _ok_row(
                workload=w_glm,
                oracle_name="sklearn.LogisticRegression(C=1e9)",
                so_t=t_so_glm,
                or_t=t_sk_glm,
                max_abs_diff=float(np.max(np.abs(so_coef - sk_coef))),
                note="solver=lbfgs, tol=1e-8; max|d_coef| (SO also computes SE/vcov)",
            )
        )
    return rows


def _bench_ridge_ols_dual(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    import statsmodels.api as sm
    from sklearn.linear_model import LinearRegression, Ridge

    if quick:
        n, p_r, rep_ridge, rep_ols, tag = 15_000, 50, 2, 2, "[quick:15k]"
    else:
        n, p_r, rep_ridge, rep_ols, tag = 200_000, 50, 5, 3, "(N=200k)"

    xc_r = np.ascontiguousarray(rng.normal(size=(n, p_r)))
    xf_r = np.asfortranarray(xc_r)
    xc_r_int = np.ascontiguousarray(np.column_stack([np.ones(n), xc_r]))
    xf_r_int = np.asfortranarray(xc_r_int)
    y_r = 1.5 + xc_r @ rng.normal(0.0, 0.5, size=p_r) + rng.normal(size=n)
    lam = 10.0

    rows: list[BenchRow] = []
    for order_tag, xm_no_int, xm_int in (
        ("C-order", xc_r, xc_r_int),
        ("F-order", xf_r, xf_r_int),
    ):
        w_ridge = f"ridge_200k {tag} p={p_r} [{order_tag}]"
        t_so_r, r_so_r = _measure_ms(
            lambda x_=xm_no_int: so.reg.fit_ridge(x_, y_r, lam=lam, fit_intercept=True),
            warmup=1,
            repeats=rep_ridge,
        )
        t_sk_r, r_sk_r = _measure_ms(
            lambda x_=xm_no_int: Ridge(alpha=lam, fit_intercept=True, solver="cholesky").fit(
                x_, y_r
            ),
            warmup=1,
            repeats=rep_ridge,
        )
        diff_ridge = float(
            max(
                abs(float(r_so_r["intercept"]) - float(r_sk_r.intercept_)),
                float(np.max(np.abs(r_so_r["coefficients"] - r_sk_r.coef_))),
            )
        )
        rows.append(
            _ok_row(
                workload=w_ridge,
                oracle_name="sklearn.Ridge(cholesky)",
                so_t=t_so_r,
                or_t=t_sk_r,
                max_abs_diff=diff_ridge,
                note=f"lam={lam}, fit_intercept=True; max(|d_int|,|d_coef|)",
            )
        )

        w_ols = f"ols_200k {tag} p={p_r} [{order_tag}]"
        t_so_o, r_so_o = _measure_ms(
            lambda x_=xm_int: so.reg.fit_ols(x_, y_r),
            warmup=1,
            repeats=rep_ols,
        )
        so_ols_coef = np.asarray(r_so_o["coefficients"], dtype=np.float64)

        t_sm_o, r_sm_o = _measure_ms(
            lambda x_=xm_int: sm.OLS(y_r, x_).fit(),
            warmup=1,
            repeats=rep_ols,
        )
        diff_sm_ols = float(
            max(
                np.max(np.abs(so_ols_coef - r_sm_o.params)),
                np.max(np.abs(r_so_o["std_errors"] - r_sm_o.bse)),
            )
        )
        rows.append(
            _ok_row(
                workload=w_ols,
                oracle_name="statsmodels.OLS",
                so_t=t_so_o,
                or_t=t_sm_o,
                max_abs_diff=diff_sm_ols,
                note="QR vs SVD; max(|d_coef|,|d_se|)",
            )
        )

        t_sk_o, r_sk_o = _measure_ms(
            lambda x_=xm_no_int: LinearRegression(fit_intercept=True).fit(x_, y_r),
            warmup=1,
            repeats=rep_ols,
        )
        sk_ols_coef = np.concatenate([[float(r_sk_o.intercept_)], r_sk_o.coef_])
        rows.append(
            _ok_row(
                workload=w_ols,
                oracle_name="sklearn.LinearRegression",
                so_t=t_so_o,
                or_t=t_sk_o,
                max_abs_diff=float(np.max(np.abs(so_ols_coef - sk_ols_coef))),
                note="LAPACK dgelsd vs SO QR+inference; max|d_coef|",
            )
        )
    return rows


def bench_dense_reg_scale(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    rows = _bench_glm_logit_dual(rng, quick=quick)
    gc.collect()
    rows.extend(_bench_ridge_ols_dual(rng, quick=quick))
    gc.collect()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Hardcore compiled rivals & big-data Python-surface benchmark suite for StatOxide."
        )
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run compact sizes (~5-15s smoke run).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("RAYON_NUM_THREADS", "4")),
        help="Pinned symmetric thread budget across Rayon/OpenMP/BLAS/Numba/rivals (default: 4).",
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
        help="Optional case-insensitive substring filter applied to workload or oracle names.",
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    threads = max(1, int(args.threads))
    quick = bool(args.quick)
    rng = np.random.default_rng(20261221)

    rows: list[BenchRow] = [
        *bench_hdfe_scale(rng, quick=quick),
        *bench_gbdt_scale(rng, threads=threads, quick=quick),
        *bench_batch_tsa(rng, threads=threads, quick=quick),
        *bench_survival_scale(rng, quick=quick),
        *bench_bayes_nuts_scale(rng, threads=threads, quick=quick),
        *bench_dense_reg_scale(rng, quick=quick),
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
        "peak_rss_kib": _read_proc_status_kib("VmHWM"),
        "numpy": np.__version__,
        "pyfixest": _pkg_version("pyfixest"),
        "linearmodels": _pkg_version("linearmodels"),
        "xgboost": _pkg_version("xgboost"),
        "lightgbm": _pkg_version("lightgbm"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "statsforecast": _pkg_version("statsforecast"),
        "scikit_survival": _pkg_version("scikit-survival"),
        "lifelines": _pkg_version("lifelines"),
        "nutpie": _pkg_version("nutpie"),
        "pymc": _pkg_version("pymc"),
        "arviz": _pkg_version("arviz"),
        "statsmodels": _pkg_version("statsmodels"),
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
    print(f"StatOxide Hardcore Compiled Rivals & Big-Data Scale Suite ({mode_str}, {threads}T)")
    print(
        f"statoxide={meta['statoxide']} | pyfixest={meta['pyfixest']} | "
        f"xgboost={meta['xgboost']} | lightgbm={meta['lightgbm']} | "
        f"statsforecast={meta['statsforecast']} | nutpie={meta['nutpie']} | "
        f"sksurv={meta['scikit_survival']} | pymc={meta['pymc']} | "
        f"linearmodels={meta['linearmodels']} | lifelines={meta['lifelines']} | "
        f"sklearn={meta['scikit_learn']} | statsmodels={meta['statsmodels']}"
    )
    t_env = meta["threads"]
    print(
        f"Threads: RAYON={t_env['RAYON_NUM_THREADS']} | OMP={t_env['OMP_NUM_THREADS']} | "
        f"OPENBLAS={t_env['OPENBLAS_NUM_THREADS']} | MKL={t_env['MKL_NUM_THREADS']} | "
        f"NUMBA={t_env['NUMBA_NUM_THREADS']}"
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
