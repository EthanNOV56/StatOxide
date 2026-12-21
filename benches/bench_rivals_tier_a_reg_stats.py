"""Tier-A mature-rival cross-ecosystem benchmarks for `so-reg` and `so-stats`.

Pairs StatOxide (`--release`) head-to-head against mature external rivals
(`statsmodels`, `scipy`, `scikit-learn`, and live `Rscript` `MASS`/`mgcv`) on
identical inputs, matched tolerances/options, and pinned thread budgets (default
4 threads), reporting both speedup and `Max Abs Err`.

Covers all remaining Tier-A rival-paired benchmark workloads across:
  - `so-reg`: `fit_gee`, `fit_mnlogit`, `fit_ordered`, `fit_negbin`, `fit_zip`,
    `fit_rlm`, `fit_mm`, `fit_glmm`, `fit_gam` (fixed-lambda vs `GLMGam` & GCV vs
    R `mgcv`), `fit_beta_reg`, `fit_rolling_ols`, `fit_recursive_ls`,
    `fit_elastic_net` (single-lambda C/F-order vs `ElasticNet`),
    `fit_elastic_net_path` (20-lambda warm-started C/F-order vs `enet_path`),
    and `fit_elastic_net_cv` (20-lambda 5-fold C/F-order vs `ElasticNetCV`)
  - `so-stats`: `anova_oneway`, `tukey_hsd`, `ks_2samp`, `kruskal_wallis`,
    `adjust_pvalues` (BH), `meta_analysis` (DL), and `shapiro_wilk`

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
      MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 \\
      uv run --project benches --no-sync python \\
      benches/bench_rivals_tier_a_reg_stats.py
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


def _rscript_version() -> str | None:
    rscript = shutil.which("Rscript")
    if not rscript:
        return None
    try:
        proc = subprocess.run(
            [rscript, "--version"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        out = (proc.stderr or proc.stdout or "").strip()
        return out.splitlines()[0] if out else "available"
    except (OSError, subprocess.TimeoutExpired):
        return None


def _run_r_bench(r_code: str, *, timeout: float = 60.0) -> dict[str, Any] | None:
    """Execute an R benchmark snippet via `Rscript` and return parsed JSON from its final line."""
    rscript = shutil.which("Rscript")
    if not rscript:
        return None
    proc = subprocess.run(
        [rscript, "--vanilla", "-e", r_code],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        if "MISSING_R_PKG" in (proc.stdout + proc.stderr):
            return None
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = tail[-1] if tail else f"exit code {proc.returncode}"
        raise RuntimeError(f"Rscript benchmark failed: {msg}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("Rscript benchmark produced empty output")
    return dict(json.loads(lines[-1]))


# =============================================================================
# 1. `so-reg` Tier-A Mature-Rival Benchmarks
# =============================================================================


def bench_gee_10k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_gee Gauss Exch (N=10k, 500 cl, p=8)"
    oracle_name = "statsmodels.GEE (Gauss/Exch)"
    try:
        import statsmodels.api as sm
        from statsmodels.genmod.cov_struct import Exchangeable
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n_clusters, m_per_cluster, p = 500, 20, 8
    n = n_clusters * m_per_cluster
    groups = np.repeat(np.arange(n_clusters, dtype=np.int64), m_per_cluster)
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    beta_true = rng.normal(scale=0.5, size=p)
    cluster_eff = np.repeat(rng.normal(scale=0.8, size=n_clusters), m_per_cluster)
    y = x @ beta_true + cluster_eff + rng.normal(scale=0.6, size=n)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_gee(x, y, groups, family="gaussian", corr_kind="exchangeable", tol=1e-8),
        warmup=1,
        repeats=5,
    )
    t_or, r_sm = _median_ms(
        lambda: sm.GEE(
            y, x, groups=groups, family=sm.families.Gaussian(), cov_struct=Exchangeable()
        ).fit(ctol=1e-8),
        warmup=1,
        repeats=5,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_sm.params)),
            np.max(np.abs(r_so["std_errors"] - r_sm.bse)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="max(|Δbeta|, |Δrobust_SE|); tol=1e-8",
    )


def bench_mnlogit_10k(_rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_mnlogit 3-class (N=10k, p=8)"
    oracle_name = "statsmodels.MNLogit"
    try:
        from statsmodels.discrete.discrete_model import MNLogit
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    rng = np.random.default_rng(1000)
    n, p, k_classes = 10_000, 8, 3
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    b_true = rng.normal(scale=0.35, size=(k_classes - 1, p))
    logits = np.column_stack([np.zeros(n), x @ b_true[0], x @ b_true[1]])
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    cdf = np.cumsum(probs, axis=1)
    y = (rng.uniform(size=n)[:, None] > cdf).sum(axis=1).astype(np.int64)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_mnlogit(x, y, n_classes=k_classes),
        warmup=1,
        repeats=5,
    )
    t_or, r_sm = _median_ms(
        lambda: MNLogit(y, x).fit(disp=False),
        warmup=1,
        repeats=5,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_sm.params.T)),
            np.max(np.abs(r_so["std_errors"] - r_sm.bse.T)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="3-class Newton-Raphson MLE; max(|Δcoef|, |ΔSE|)",
    )


def bench_ordered_logit_5k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_ordered logit 4-lvl (N=5k, p=6)"
    oracle_name = "statsmodels.OrderedModel (logit)"
    try:
        from statsmodels.miscmodels.ordinal_model import OrderedModel
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 5_000, 6
    x = rng.normal(size=(n, p))
    beta_true = np.array([0.8, -0.6, 0.5, -0.4, 0.3, -0.2])
    y_lat = x @ beta_true + rng.logistic(size=n)
    y = np.digitize(y_lat, bins=[-1.0, 0.0, 1.0]).astype(np.int64)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_ordered(x, y, link="logit"),
        warmup=1,
        repeats=3,
    )
    t_or, r_sm = _median_ms(
        lambda: OrderedModel(y, x, distr="logit").fit(method="bfgs", disp=False),
        warmup=1,
        repeats=3,
    )
    sm_cuts = r_sm.model.transform_threshold_params(r_sm.params[p:])[1:-1]
    diff = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_sm.params[:p])),
            np.max(np.abs(r_so["cutpoints"] - sm_cuts)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="4-level cumulative logit; max(|Δbeta|, |Δcutpoints|)",
    )


def bench_negbin_10k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_negbin NB2 (N=10k, p=8)"
    oracle_name = "statsmodels.NegativeBinomial"
    try:
        from statsmodels.discrete.discrete_model import NegativeBinomial
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 10_000, 8
    x = np.column_stack([np.ones(n), rng.normal(scale=0.5, size=(n, p - 1))])
    beta_true = np.array([0.6, 0.4, -0.3, 0.25, -0.2, 0.15, -0.1, 0.2])
    mu = np.exp(x @ beta_true)
    r_param = 1.0 / 0.5
    y = rng.negative_binomial(r_param, r_param / (r_param + mu)).astype(np.float64)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_negbin(x, y),
        warmup=1,
        repeats=3,
    )
    t_or, r_sm = _median_ms(
        lambda: NegativeBinomial(y, x).fit(disp=False),
        warmup=1,
        repeats=3,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_sm.params[:-1])),
            abs(float(r_so["alpha"]) - float(r_sm.params[-1])),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="NB2 joint MLE; max(|Δbeta|, |Δalpha|)",
    )


def bench_zip_5k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_zip (N=5k, p=6)"
    oracle_name = "statsmodels.ZeroInflatedPoisson"
    try:
        from statsmodels.discrete.count_model import ZeroInflatedPoisson
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 5_000, 6
    x = np.column_stack([np.ones(n), rng.normal(scale=0.5, size=(n, p - 1))])
    b_cnt = np.array([0.8, 0.35, -0.25, 0.2, -0.15, 0.1])
    b_inf = np.array([-0.8, 0.4, -0.3, 0.2, -0.15, 0.1])
    p0 = 1.0 / (1.0 + np.exp(-(x @ b_inf)))
    y = np.where(rng.uniform(size=n) < p0, 0.0, rng.poisson(np.exp(x @ b_cnt))).astype(np.float64)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_zip(x, y, x_inflate=x),
        warmup=1,
        repeats=3,
    )
    t_or, r_sm = _median_ms(
        lambda: ZeroInflatedPoisson(y, x, exog_infl=x, inflation="logit").fit(
            method="bfgs", maxiter=500, disp=False
        ),
        warmup=1,
        repeats=3,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["inflate_coefs"] - r_sm.params[:p])),
            np.max(np.abs(r_so["count_coefs"] - r_sm.params[p:])),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="ZIP MLE (count + logit inflate); max(|Δinf|, |Δcnt|)",
    )


def bench_rlm_20k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_rlm HuberT H1 (N=20k, p=10)"
    oracle_name = "statsmodels.RLM (HuberT)"
    try:
        import statsmodels.api as sm
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 20_000, 10
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    beta_true = rng.normal(size=p)
    y = x @ beta_true + rng.normal(scale=1.0, size=n)
    out_idx = rng.choice(n, size=n // 10, replace=False)
    y[out_idx] += rng.choice([-12.0, 12.0], size=len(out_idx))

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_rlm(x, y, norm="huber", cov_type="h1", scale_estimator="mad", tol=1e-8),
        warmup=1,
        repeats=5,
    )
    t_or, r_sm = _median_ms(
        lambda: sm.RLM(y, x, M=sm.robust.norms.HuberT(t=1.345)).fit(cov="H1", tol=1e-8),
        warmup=1,
        repeats=5,
    )
    diff = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_sm.params)),
            np.max(np.abs(r_so["std_errors"] - r_sm.bse)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="HuberT(1.345) IRLS + MAD scale + H1 SE; 10% outliers",
    )


def bench_mm_2k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_mm MM-est (N=2k, p=6)"
    oracle_name = "R MASS::rlm (method=MM)"
    if not shutil.which("Rscript"):
        return _skip_row(workload, oracle_name, "Rscript")

    n, p = 2_000, 6
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    beta_true = np.array([1.0, 2.0, -1.5, 0.8, -0.6, 0.4])
    y = x @ beta_true + rng.normal(scale=0.8, size=n)
    out_idx = rng.choice(n, size=n // 10, replace=False)
    y[out_idx] += rng.choice([-15.0, 15.0], size=len(out_idx))

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "mm_data.csv"
        header = "y," + ",".join(f"x{j}" for j in range(1, p))
        np.savetxt(
            csv_path, np.column_stack([y, x[:, 1:]]), delimiter=",", header=header, comments=""
        )
        rhs = " + ".join(f"x{j}" for j in range(1, p))
        r_code = (
            'if (!requireNamespace("MASS", quietly = TRUE)) { cat("MISSING_R_PKG\\n"); quit(status=1) }\n'
            "suppressMessages(library(MASS))\n"
            f'df <- read.csv("{csv_path.as_posix()}")\n'
            f'set.seed(42); fit <- rlm(y ~ {rhs}, data = df, method = "MM", maxit = 200)\n'
            "times <- numeric(3)\n"
            "for (k in 1:3) {\n"
            "  set.seed(42)\n"
            "  t0 <- as.numeric(Sys.time())\n"
            f'  fit <- rlm(y ~ {rhs}, data = df, method = "MM", maxit = 200)\n'
            "  times[k] <- (as.numeric(Sys.time()) - t0) * 1000.0\n"
            "}\n"
            'cat(sprintf(\'{"median_ms": %.6f, "coef": [%s]}\\n\', '
            'median(times), paste(sprintf("%.15g", coef(fit)), collapse = ",")))\n'
        )
        r_res = _run_r_bench(r_code)
    if r_res is None:
        return _skip_row(workload, oracle_name, "R package MASS")

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_mm(x, y, seed=42),
        warmup=1,
        repeats=3,
    )
    diff = float(np.max(np.abs(r_so["coefficients"] - np.asarray(r_res["coef"], dtype=np.float64))))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=float(r_res["median_ms"]),
        max_abs_diff=diff,
        note="S-init + Tukey biweight M-step (in-R median, seed=42)",
    )


def bench_glmm_2k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_glmm Binom RI (N=2k, 40 grp, p=4)"
    oracle_name = "statsmodels.BinomialBayesMixedGLM (VB)"
    try:
        from scipy import sparse
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n_groups, m_per_group, p = 40, 50, 4
    n = n_groups * m_per_group
    groups = np.repeat(np.arange(n_groups, dtype=np.int64), m_per_group)
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    u_re = rng.normal(scale=0.7, size=n_groups)
    beta_true = np.array([0.2, 0.8, -0.6, 0.4])
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(x @ beta_true + u_re[groups])))).astype(
        np.float64
    )
    z_vc = sparse.csc_matrix((np.ones(n), (np.arange(n), groups)), shape=(n, n_groups))
    ident = np.zeros(n_groups, dtype=np.int64)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_glmm(x, y, groups, family="binomial", n_agq=1),
        warmup=1,
        repeats=3,
    )
    t_or, r_sm = _median_ms(
        lambda: BinomialBayesMixedGLM(y, x, z_vc, ident, vcp_p=2.0, fe_p=10.0).fit_vb(),
        warmup=1,
        repeats=3,
    )
    beta_diff = float(np.max(np.abs(r_so["beta"] - r_sm.fe_mean)))
    tau_diff = abs(float(r_so["tau"]) - math.exp(float(r_sm.vcp_mean[0])))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=beta_diff,
        note=f"SO Laplace MLE (n_agq=1) vs SM VB; |Δtau|={tau_diff:.2e}",
    )


def bench_gam_5k(rng: np.random.Generator) -> list[BenchRow]:
    w_sm = "reg.fit_gam P-spline fixed-lam (N=5k, 3 sm)"
    w_mgcv = "reg.fit_gam P-spline GCV (N=5k, 3 sm)"

    n = 5_000
    x1 = rng.uniform(0.0, 1.0, size=n)
    x2 = rng.uniform(0.0, 1.0, size=n)
    x3 = rng.uniform(0.0, 1.0, size=n)
    y = (
        1.0
        + np.sin(2.0 * np.pi * x1)
        + 1.5 * (x2 - 0.5) ** 2
        - 0.8 * np.cos(np.pi * x3)
        + rng.normal(scale=0.3, size=n)
    )
    rows: list[BenchRow] = []

    # Fixed-penalty P-spline PIRLS vs statsmodels GLMGam (BSplines, matched penalty norm)
    try:
        from statsmodels.gam.api import BSplines, GLMGam

        x_mat = np.column_stack([x1, x2, x3])
        exog_int = np.ones((n, 1), dtype=np.float64)

        def run_sm_gam() -> Any:
            bs = BSplines(x_mat, df=[10, 10, 10], degree=[3, 3, 3])
            return GLMGam(y, exog=exog_int, smoother=bs, alpha=[1e-4, 1e-4, 1e-4]).fit()

        t_so_f, r_so_f = _median_ms(
            lambda: so.reg.fit_gam(
                [x1, x2, x3],
                y,
                family="gaussian",
                n_basis=10,
                degree=3,
                lambdas=[0.1, 0.1, 0.1],
            ),
            warmup=1,
            repeats=5,
        )
        t_sm_f, r_sm_f = _median_ms(run_sm_gam, warmup=1, repeats=5)
        diff_f = float(np.max(np.abs(r_so_f["fitted"] - r_sm_f.fittedvalues)))
        rmse_f = float(np.sqrt(np.mean((r_so_f["fitted"] - r_sm_f.fittedvalues) ** 2)))
        rows.append(
            _ok_row(
                workload=w_sm,
                oracle_name="statsmodels.GLMGam (BSplines)",
                statoxide_ms=t_so_f,
                oracle_ms=t_sm_f,
                max_abs_diff=diff_f,
                note=f"matched pen scale (D2^T D2 vs ∫B''^2); RMSE={rmse_f:.2e}",
            )
        )
    except ImportError as exc:
        rows.append(_skip_row(w_sm, "statsmodels.GLMGam (BSplines)", str(exc)))

    # Automatic GCV smoothing-parameter selection vs live R mgcv::gam(bs="ps", method="GCV.Cp")
    if not shutil.which("Rscript"):
        rows.append(_skip_row(w_mgcv, 'R mgcv::gam (bs="ps", GCV)', "Rscript"))
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "gam_data.csv"
            np.savetxt(
                csv_path,
                np.column_stack([y, x1, x2, x3]),
                delimiter=",",
                header="y,x1,x2,x3",
                comments="",
            )
            r_code = (
                'if (!requireNamespace("mgcv", quietly = TRUE)) { cat("MISSING_R_PKG\\n"); quit(status=1) }\n'
                "suppressMessages(library(mgcv))\n"
                f'df <- read.csv("{csv_path.as_posix()}")\n'
                'fml <- y ~ s(x1, bs = "ps", k = 10) + s(x2, bs = "ps", k = 10) + s(x3, bs = "ps", k = 10)\n'
                'm <- gam(fml, data = df, method = "GCV.Cp")\n'
                "times <- numeric(3)\n"
                "for (i in 1:3) {\n"
                "  t0 <- as.numeric(Sys.time())\n"
                '  m <- gam(fml, data = df, method = "GCV.Cp")\n'
                "  times[i] <- (as.numeric(Sys.time()) - t0) * 1000.0\n"
                "}\n"
                'cat(sprintf(\'{"median_ms": %.6f, "fitted": [%s]}\\n\', '
                'median(times), paste(sprintf("%.12g", fitted(m)), collapse = ",")))\n'
            )
            r_res = _run_r_bench(r_code)
        if r_res is None:
            rows.append(_skip_row(w_mgcv, 'R mgcv::gam (bs="ps", GCV)', "R package mgcv"))
        else:
            t_so_g, r_so_g = _median_ms(
                lambda: so.reg.fit_gam([x1, x2, x3], y, family="gaussian", n_basis=10, degree=3),
                warmup=1,
                repeats=3,
            )
            r_fit = np.asarray(r_res["fitted"], dtype=np.float64)
            diff_g = float(np.max(np.abs(r_so_g["fitted"] - r_fit)))
            rmse_g = float(np.sqrt(np.mean((r_so_g["fitted"] - r_fit) ** 2)))
            rows.append(
                _ok_row(
                    workload=w_mgcv,
                    oracle_name='R mgcv::gam (bs="ps", GCV)',
                    statoxide_ms=t_so_g,
                    oracle_ms=float(r_res["median_ms"]),
                    max_abs_diff=diff_g,
                    note=f"auto GCV 3-smooth P-spline; RMSE={rmse_g:.2e}",
                )
            )

    return rows


def bench_beta_reg_5k(rng: np.random.Generator) -> BenchRow:
    workload = "reg.fit_beta_reg logit (N=5k, p=6)"
    oracle_name = "statsmodels.BetaModel"
    try:
        import statsmodels.api as sm
        from statsmodels.othermod.betareg import BetaModel
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    n, p = 5_000, 6
    x = np.column_stack([np.ones(n), rng.normal(scale=0.5, size=(n, p - 1))])
    beta_true = np.array([0.2, 0.5, -0.4, 0.3, -0.25, 0.2])
    mu = 1.0 / (1.0 + np.exp(-(x @ beta_true)))
    phi_true = 15.0
    y = np.clip(rng.beta(mu * phi_true, (1.0 - mu) * phi_true), 1e-6, 1.0 - 1e-6)

    t_so, r_so = _median_ms(
        lambda: so.reg.fit_beta_reg(x, y, link="logit", tol=1e-8),
        warmup=1,
        repeats=5,
    )
    t_or, r_sm = _median_ms(
        lambda: BetaModel(y, x, link=sm.families.links.Logit()).fit(),
        warmup=1,
        repeats=5,
    )
    phi_sm = math.exp(float(r_sm.params[-1]))
    diff = float(
        max(
            np.max(np.abs(r_so["coefficients"] - r_sm.params[:-1])),
            abs(float(r_so["phi"]) - phi_sm),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="Ferrari-Cribari-Neto logit MLE; max(|Δbeta|, |Δphi|)",
    )


def bench_rolling_and_recursive_ols_20k(rng: np.random.Generator) -> list[BenchRow]:
    w_roll = "reg.fit_rolling_ols (T=20k, p=6, W=250)"
    w_rec = "reg.fit_recursive_ls (T=20k, p=6)"
    try:
        from statsmodels.regression.recursive_ls import RecursiveLS
        from statsmodels.regression.rolling import RollingOLS
    except ImportError as exc:
        return [
            _skip_row(w_roll, "statsmodels.RollingOLS", str(exc)),
            _skip_row(w_rec, "statsmodels.RecursiveLS", str(exc)),
        ]

    t_len, p, window = 20_000, 6, 250
    x = np.column_stack([np.ones(t_len), rng.normal(size=(t_len, p - 1))])
    y = x @ rng.normal(size=p) + rng.normal(size=t_len)

    t_so_r, r_so_r = _median_ms(
        lambda: so.reg.fit_rolling_ols(x, y, window=window),
        warmup=1,
        repeats=3,
    )
    t_sm_r, r_sm_r = _median_ms(
        lambda: RollingOLS(y, x, window=window).fit(),
        warmup=1,
        repeats=3,
    )
    valid = ~np.isnan(r_sm_r.params[:, 0])
    diff_r = float(
        max(
            np.max(np.abs(r_so_r["params"] - r_sm_r.params[valid])),
            np.max(np.abs(r_so_r["std_errors"] - r_sm_r.bse[valid])),
            np.max(np.abs(r_so_r["r_squared"] - r_sm_r.rsquared[valid])),
        )
    )

    t_so_c, r_so_c = _median_ms(
        lambda: so.reg.fit_recursive_ls(x, y),
        warmup=1,
        repeats=3,
    )
    t_sm_c, r_sm_c = _median_ms(
        lambda: RecursiveLS(y, x).fit(),
        warmup=1,
        repeats=3,
    )
    diff_c = float(
        max(
            np.max(np.abs(r_so_c["params"][1:] - r_sm_c.recursive_coefficients.filtered.T[p:])),
            np.max(np.abs(r_so_c["cusum_squares"] - r_sm_c.cusum_squares)),
        )
    )

    return [
        _ok_row(
            workload=w_roll,
            oracle_name="statsmodels.RollingOLS",
            statoxide_ms=t_so_r,
            oracle_ms=t_sm_r,
            max_abs_diff=diff_r,
            note="max(|Δparams|, |ΔSE|, |ΔR2|) over 19,751 windows",
        ),
        _ok_row(
            workload=w_rec,
            oracle_name="statsmodels.RecursiveLS",
            statoxide_ms=t_so_c,
            oracle_ms=t_sm_c,
            max_abs_diff=diff_c,
            note="Plackett/Kalman recursion; max(|Δparams|, |ΔCUSUM-sq|)",
        ),
    ]


def bench_elastic_net_5k_dual_layout(rng: np.random.Generator) -> list[BenchRow]:
    w_single_c = "reg.fit_elastic_net 1-lam (5k x 40, C)"
    w_single_f = "reg.fit_elastic_net 1-lam (5k x 40, F)"
    w_path_c = "reg.fit_elastic_net_path 20-lam (5k x 40, C)"
    w_path_f = "reg.fit_elastic_net_path 20-lam (5k x 40, F)"
    w_cv_c = "reg.fit_elastic_net_cv 20-lam 5f (5k x 40, C)"
    w_cv_f = "reg.fit_elastic_net_cv 20-lam 5f (5k x 40, F)"
    try:
        from sklearn.linear_model import ElasticNet, ElasticNetCV, enet_path
    except ImportError as exc:
        return [
            _skip_row(w_single_c, "sklearn.ElasticNet (C-order)", str(exc)),
            _skip_row(w_single_f, "sklearn.ElasticNet (F-order)", str(exc)),
            _skip_row(w_path_c, "sklearn.enet_path (C-order)", str(exc)),
            _skip_row(w_path_f, "sklearn.enet_path (F-order)", str(exc)),
            _skip_row(w_cv_c, "sklearn.ElasticNetCV (C-order)", str(exc)),
            _skip_row(w_cv_f, "sklearn.ElasticNetCV (F-order)", str(exc)),
        ]

    n, p = 5_000, 40
    x_raw = rng.normal(size=(n, p))
    beta_true = np.zeros(p, dtype=np.float64)
    beta_true[:8] = np.linspace(1.5, -1.2, 8)
    y_raw = 1.0 + x_raw @ beta_true + rng.normal(scale=1.0, size=n)
    lams = np.geomspace(1.0, 0.02, 20)

    x_c = np.ascontiguousarray(x_raw)
    x_f = np.asfortranarray(x_raw)
    xc_cent = np.ascontiguousarray(x_raw - x_raw.mean(axis=0))
    xf_cent = np.asfortranarray(xc_cent)
    y_cent = np.ascontiguousarray(y_raw - y_raw.mean())

    rows: list[BenchRow] = []

    # 1. Single-lambda `fit_elastic_net` vs `sklearn.ElasticNet` (C & F)
    for w_name, or_name, x_mat in (
        (w_single_c, "sklearn.ElasticNet (C-order)", x_c),
        (w_single_f, "sklearn.ElasticNet (F-order)", x_f),
    ):
        t_so, r_so = _median_ms(
            lambda xm=x_mat: so.reg.fit_elastic_net(
                xm, y_raw, lam=0.05, alpha=0.5, fit_intercept=True, tol=1e-8
            ),
            warmup=1,
            repeats=5,
        )
        t_sk, r_sk = _median_ms(
            lambda xm=x_mat: ElasticNet(alpha=0.05, l1_ratio=0.5, fit_intercept=True, tol=1e-8).fit(
                xm, y_raw
            ),
            warmup=1,
            repeats=5,
        )
        diff = float(
            max(
                np.max(np.abs(r_so["coefficients"] - r_sk.coef_)),
                abs(float(r_so["intercept"]) - float(r_sk.intercept_)),
            )
        )
        rows.append(
            _ok_row(
                workload=w_name,
                oracle_name=or_name,
                statoxide_ms=t_so,
                oracle_ms=t_sk,
                max_abs_diff=diff,
                note="single-lambda Gram CD vs sklearn.ElasticNet; max(|Δcoef|, |Δint|)",
            )
        )

    # 2. Warm-started 20-lambda `fit_elastic_net_path` vs `sklearn.enet_path` (C & F)
    for w_name, or_name, x_mat in (
        (w_path_c, "sklearn.enet_path (C-order)", xc_cent),
        (w_path_f, "sklearn.enet_path (F-order)", xf_cent),
    ):
        t_so, r_so = _median_ms(
            lambda xm=x_mat: so.reg.fit_elastic_net_path(
                xm, y_cent, lambdas=lams, alpha=0.5, fit_intercept=False, tol=1e-8
            ),
            warmup=1,
            repeats=5,
        )
        t_sk, (_, sk_coefs, _) = _median_ms(
            lambda xm=x_mat: enet_path(xm, y_cent, l1_ratio=0.5, alphas=lams, tol=1e-8),
            warmup=1,
            repeats=5,
        )
        so_coefs = r_so["coefficients"].T
        diff = float(np.max(np.abs(so_coefs - sk_coefs)))
        rows.append(
            _ok_row(
                workload=w_name,
                oracle_name=or_name,
                statoxide_ms=t_so,
                oracle_ms=t_sk,
                max_abs_diff=diff,
                note="warm-started Rust path (Gram CD + strong rules) vs enet_path",
            )
        )

    # 3. Warm-started 20-lambda 5-fold CV (`fit_elastic_net_cv`) vs `sklearn.ElasticNetCV` (C & F)
    for w_name, or_name, x_mat in (
        (w_cv_c, "sklearn.ElasticNetCV (C-order)", x_c),
        (w_cv_f, "sklearn.ElasticNetCV (F-order)", x_f),
    ):
        t_so, r_so = _median_ms(
            lambda xm=x_mat: so.reg.fit_elastic_net_cv(
                xm, y_raw, lambdas=lams, alpha=0.5, n_folds=5, seed=42, fit_intercept=True, tol=1e-8
            ),
            warmup=1,
            repeats=5,
        )
        t_sk, r_sk = _median_ms(
            lambda xm=x_mat: ElasticNetCV(
                l1_ratio=0.5, alphas=lams, cv=5, fit_intercept=True, tol=1e-8, random_state=42
            ).fit(xm, y_raw),
            warmup=1,
            repeats=5,
        )
        diff = float(
            max(
                np.max(np.abs(r_so["coef_min"] - r_sk.coef_)),
                abs(float(r_so["intercept_min"]) - float(r_sk.intercept_)),
            )
        )
        rows.append(
            _ok_row(
                workload=w_name,
                oracle_name=or_name,
                statoxide_ms=t_so,
                oracle_ms=t_sk,
                max_abs_diff=diff,
                note="warm-started Rust CD path x 5 folds; max(|Δcoef|, |Δint|)",
            )
        )

    return rows


# =============================================================================
# 2. `so-stats` Tier-A Mature-Rival Benchmarks
# =============================================================================


def bench_anova_and_tukey_50k(rng: np.random.Generator) -> list[BenchRow]:
    w_anova = "stats.anova_oneway (K=10, N=50k)"
    w_tukey = "stats.tukey_hsd (K=10, N=50k)"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        return [
            _skip_row(w_anova, "scipy.stats.f_oneway", str(exc)),
            _skip_row(w_tukey, "scipy.stats.tukey_hsd", str(exc)),
        ]

    groups = [rng.normal(0.05 * k, 1.0, size=5_000) for k in range(10)]

    t_so_a, r_so_a = _median_ms(lambda: so.stats.anova_oneway(groups), warmup=2, repeats=7)
    t_sp_a, r_sp_a = _median_ms(lambda: sp_stats.f_oneway(*groups), warmup=2, repeats=7)
    diff_a = float(
        max(
            abs(float(r_so_a["statistic"]) - float(r_sp_a.statistic)),
            abs(float(r_so_a["p_value"]) - float(r_sp_a.pvalue)),
        )
    )

    def run_sp_tukey() -> tuple[Any, Any]:
        res = sp_stats.tukey_hsd(*groups)
        ci = res.confidence_interval(confidence_level=0.95)
        return res, ci

    t_so_t, r_so_t = _median_ms(lambda: so.stats.tukey_hsd(groups, alpha=0.05), warmup=1, repeats=3)
    t_sp_t, (r_sp_t, sp_ci) = _median_ms(run_sp_tukey, warmup=1, repeats=3)
    diff_t = 0.0
    for row in r_so_t:
        i, j = int(row["group_i"]), int(row["group_j"])
        diff_t = max(
            diff_t,
            abs(float(row["mean_diff"]) - float(r_sp_t.statistic[i, j])),
            abs(float(row["p_value"]) - float(r_sp_t.pvalue[i, j])),
            abs(float(row["conf_int"]["lower"]) - float(sp_ci.low[i, j])),
            abs(float(row["conf_int"]["upper"]) - float(sp_ci.high[i, j])),
        )

    return [
        _ok_row(
            workload=w_anova,
            oracle_name="scipy.stats.f_oneway",
            statoxide_ms=t_so_a,
            oracle_ms=t_sp_a,
            max_abs_diff=diff_a,
            note="10 groups x 5k; max(|ΔF|, |Δp|)",
        ),
        _ok_row(
            workload=w_tukey,
            oracle_name="scipy.stats.tukey_hsd",
            statoxide_ms=t_so_t,
            oracle_ms=t_sp_t,
            max_abs_diff=diff_t,
            note="all 45 pairs (mean_diff, p_value, 95% CI)",
        ),
    ]


def bench_ks_2samp_100k(rng: np.random.Generator) -> BenchRow:
    workload = "stats.ks_2samp (N=50k+50k)"
    oracle_name = "scipy.stats.ks_2samp (asymp)"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    x = rng.normal(0.0, 1.0, size=50_000)
    y = rng.normal(0.02, 1.05, size=50_000)

    t_so, r_so = _median_ms(
        lambda: so.stats.ks_2samp(x, y, alternative="two-sided"),
        warmup=2,
        repeats=7,
    )
    t_sp, r_sp = _median_ms(
        lambda: sp_stats.ks_2samp(x, y, alternative="two-sided", method="asymp"),
        warmup=2,
        repeats=7,
    )
    diff = float(
        max(
            abs(float(r_so["statistic"]) - float(r_sp.statistic)),
            abs(float(r_so["p_value"]) - float(r_sp.pvalue)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sp,
        max_abs_diff=diff,
        note="two-sided ECDF supremum + Kolmogorov asymptotic p",
    )


def bench_kruskal_wallis_100k(rng: np.random.Generator) -> BenchRow:
    workload = "stats.kruskal_wallis (K=10, N=100k)"
    oracle_name = "scipy.stats.kruskal"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    groups = [rng.normal(0.02 * k, 1.0, size=10_000) for k in range(10)]

    t_so, r_so = _median_ms(lambda: so.stats.kruskal_wallis(groups), warmup=2, repeats=7)
    t_sp, r_sp = _median_ms(lambda: sp_stats.kruskal(*groups), warmup=2, repeats=7)
    diff = float(
        max(
            abs(float(r_so["statistic"]) - float(r_sp.statistic)),
            abs(float(r_so["p_value"]) - float(r_sp.pvalue)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sp,
        max_abs_diff=diff,
        note="10 groups x 10k pooled tie-corrected rank H-test",
    )


def bench_bh_adjust_100k(rng: np.random.Generator) -> BenchRow:
    workload = "stats.adjust_pvalues BH (M=100k)"
    oracle_name = "scipy.stats.false_discovery_control"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    pvals = np.concatenate([rng.beta(0.3, 5.0, size=10_000), rng.uniform(0.0, 1.0, size=90_000)])
    rng.shuffle(pvals)

    t_so, r_so = _median_ms(
        lambda: so.stats.adjust_pvalues(pvals, alpha=0.05, method="bh"),
        warmup=2,
        repeats=7,
    )
    t_sp, r_sp = _median_ms(
        lambda: sp_stats.false_discovery_control(pvals, method="bh"),
        warmup=2,
        repeats=7,
    )
    diff = float(np.max(np.abs(r_so["adjusted_pvalues"] - r_sp)))
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sp,
        max_abs_diff=diff,
        note="Benjamini-Hochberg FDR step-up adjustment (100k p-vals)",
    )


def bench_meta_analysis_200(rng: np.random.Generator) -> BenchRow:
    workload = "stats.meta_analysis DL (K=200)"
    oracle_name = "statsmodels.combine_effects (DL)"
    try:
        from statsmodels.stats.meta_analysis import combine_effects
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    eff = rng.normal(0.4, 0.55, size=200)
    var = rng.uniform(0.02, 0.18, size=200)

    t_so, r_so = _median_ms(
        lambda: so.stats.meta_analysis(eff, var, method="dl", alpha=0.05),
        warmup=2,
        repeats=7,
    )
    t_or, r_sm = _median_ms(
        lambda: combine_effects(eff, var, method_re="dl", alpha=0.05),
        warmup=2,
        repeats=7,
    )
    diff = float(
        max(
            abs(float(r_so["effect"]) - float(r_sm.mean_effect_re)),
            abs(float(r_so["std_error"]) - float(r_sm.sd_eff_w_re)),
            abs(float(r_so["tau2"]) - float(r_sm.tau2)),
            abs(float(r_so["q_stat"]) - float(r_sm.q)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_or,
        max_abs_diff=diff,
        note="DerSimonian-Laird random-effects (tau2>0); max(|Δeff|,|ΔSE|,|Δtau2|,|ΔQ|)",
    )


def bench_shapiro_wilk_4k(rng: np.random.Generator) -> BenchRow:
    workload = "stats.shapiro_wilk (N=4k)"
    oracle_name = "scipy.stats.shapiro"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    x = rng.normal(0.0, 1.0, size=4_000)

    t_so, r_so = _median_ms(lambda: so.stats.shapiro_wilk(x), warmup=2, repeats=7)
    t_sp, r_sp = _median_ms(lambda: sp_stats.shapiro(x), warmup=2, repeats=7)
    diff = float(
        max(
            abs(float(r_so["statistic"]) - float(r_sp.statistic)),
            abs(float(r_so["p_value"]) - float(r_sp.pvalue)),
        )
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=t_so,
        oracle_ms=t_sp,
        max_abs_diff=diff,
        note="Royston AS R94 W-statistic + p-value",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tier-A mature-rival benchmarks for StatOxide `so-reg` and `so-stats`."
    )
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(202612)
    rows: list[BenchRow] = [
        bench_gee_10k(rng),
        bench_mnlogit_10k(rng),
        bench_ordered_logit_5k(rng),
        bench_negbin_10k(rng),
        bench_zip_5k(rng),
        bench_rlm_20k(rng),
        bench_mm_2k(rng),
        bench_glmm_2k(rng),
        *bench_gam_5k(rng),
        bench_beta_reg_5k(rng),
        *bench_rolling_and_recursive_ols_20k(rng),
        *bench_elastic_net_5k_dual_layout(rng),
        *bench_anova_and_tukey_50k(rng),
        bench_ks_2samp_100k(rng),
        bench_kruskal_wallis_100k(rng),
        bench_bh_adjust_100k(rng),
        bench_meta_analysis_200(rng),
        bench_shapiro_wilk_4k(rng),
    ]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": _pkg_version("scipy"),
        "statsmodels": _pkg_version("statsmodels"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "rscript": _rscript_version(),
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

    print("StatOxide Tier-A Mature-Rival Benchmark Suite (`so-reg` & `so-stats`)")
    print(
        f"statoxide={meta['statoxide']} | scipy={meta['scipy']} | "
        f"statsmodels={meta['statsmodels']} | sklearn={meta['scikit_learn']} | "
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
