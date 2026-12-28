"""Wave 5 speed benchmarks: StatOxide (`--release`) vs lifelines / scikit-learn / PyMC / ArviZ.

Run after `just build` (`maturin develop --release`) and `just sync-oracles`:
    RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
        uv run --project benches --no-sync python benches/bench_wave5.py

Workloads:
  1. `survival.fit_cox_ph` vs `lifelines.CoxPHFitter` (N = 20,000, p = 10)
  2. `survival.kaplan_meier` vs `lifelines.KaplanMeierFitter` (N = 100,000)
  3. `survival.concordance_index` (O(n log n) Fenwick) vs `lifelines.utils.concordance_index` (N = 50,000)
  4. `multivar.ledoit_wolf_cov` & `multivar.fit_gmm` vs `scikit-learn` (N = 10,000, p = 30)
  5. `bayes` (`with Model() as m:` NUTS, 4 chains x 1000 warmup + 1000 draws) vs `pymc` NUTS
     on Bayesian Linear Regression (N = 500, p = 5), Bayesian Logistic Regression (N = 500, p = 5),
     and Non-Centered Hierarchical Eight Schools — reporting BOTH total wall-time AND sampling-only time
  6. `bayes.psis_loo` & `bayes.ess_bulk` vs `arviz` (4 chains x 2000 draws x 500 obs/params)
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

import arviz as az
import lifelines
import numpy as np
import pandas as pd
import pymc as pm
import sklearn
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index as ll_concordance_index
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture

import statoxide as so
from statoxide.bayes_dsl import Model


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


# =============================================================================
# 1-3. Survival Analysis Benchmarks (`so.survival` vs `lifelines`)
# =============================================================================


def bench_cox_ph_20k(rng: np.random.Generator) -> BenchRow:
    n, p = 20_000, 10
    X = rng.normal(size=(n, p))
    beta_true = np.linspace(-0.4, 0.4, p)
    t_surv = rng.exponential(scale=np.exp(-(X @ beta_true)), size=n) + 1e-3
    e_surv = (rng.uniform(size=n) < 0.72).astype(float)

    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(X, columns=cols)
    df["T"] = t_surv
    df["E"] = e_surv

    t_so, r_so = _median_ms(
        lambda: so.survival.fit_cox_ph(t_surv, e_surv, X, ties="efron", tol=1e-9),
        warmup=1,
        repeats=5,
    )
    t_ll, r_ll = _median_ms(
        lambda: CoxPHFitter().fit(df, duration_col="T", event_col="E"),
        warmup=1,
        repeats=5,
    )
    diff = float(np.max(np.abs(r_so.coef - r_ll.params_.to_numpy())))
    return BenchRow(
        workload="survival.fit_cox_ph Efron (N=20k, p=10)",
        oracle_name="lifelines.CoxPHFitter",
        statoxide_ms=t_so,
        oracle_ms=t_ll,
        speedup=t_ll / t_so,
        max_abs_diff=diff,
        note="Full Efron Newton-Raphson + basehaz + concordance",
    )


def bench_kaplan_meier_100k(rng: np.random.Generator) -> BenchRow:
    n = 100_000
    t_surv = np.round(rng.exponential(scale=3.0, size=n) * 100.0) / 100.0 + 0.01
    e_surv = (rng.uniform(size=n) < 0.70).astype(float)

    t_so, r_so = _median_ms(
        lambda: so.survival.kaplan_meier(t_surv, e_surv, ci_method="loglog"),
        warmup=1,
        repeats=5,
    )
    t_ll, r_ll = _median_ms(
        lambda: KaplanMeierFitter().fit(t_surv, event_observed=e_surv),
        warmup=1,
        repeats=5,
    )
    ll_s = r_ll.survival_function_.reindex(r_so["timeline"]).to_numpy().ravel()
    diff = float(np.max(np.abs(r_so["survival"] - ll_s)))
    return BenchRow(
        workload="survival.kaplan_meier (N=100k)",
        oracle_name="lifelines.KaplanMeierFitter",
        statoxide_ms=t_so,
        oracle_ms=t_ll,
        speedup=t_ll / t_so,
        max_abs_diff=diff,
        note="KM curve + Greenwood SE + log-log CI + median",
    )


def bench_concordance_index_50k(rng: np.random.Generator) -> BenchRow:
    n = 50_000
    scores = rng.normal(size=n)
    t_surv = rng.exponential(scale=np.exp(0.5 * scores), size=n) + 1e-3
    e_surv = (rng.uniform(size=n) < 0.75).astype(float)

    t_so, c_so = _median_ms(
        lambda: so.survival.concordance_index(t_surv, e_surv, scores),
        warmup=1,
        repeats=5,
    )
    t_ll, c_ll = _median_ms(
        lambda: float(ll_concordance_index(t_surv, scores, e_surv)),
        warmup=1,
        repeats=5,
    )
    return BenchRow(
        workload="survival.concordance_index (N=50k)",
        oracle_name="lifelines.concordance_index",
        statoxide_ms=t_so,
        oracle_ms=t_ll,
        speedup=t_ll / t_so,
        max_abs_diff=abs(float(c_so) - float(c_ll)),
        note="O(n log n) Fenwick tree exact tie-aware C-index",
    )


# =============================================================================
# 4. Multivariate Benchmarks (`so.multivar` vs `scikit-learn`)
# =============================================================================


def bench_ledoit_wolf_10k_30(rng: np.random.Generator) -> BenchRow:
    n, p = 10_000, 30
    chol = np.linalg.cholesky(0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p))))
    X = rng.normal(size=(n, p)) @ chol.T

    t_so, r_so = _median_ms(lambda: so.multivar.ledoit_wolf_cov(X), warmup=1, repeats=7)
    t_sk, r_sk = _median_ms(lambda: LedoitWolf().fit(X), warmup=1, repeats=7)
    diff = float(
        max(
            abs(r_so["shrinkage"] - r_sk.shrinkage_),
            np.max(np.abs(r_so["covariance"] - r_sk.covariance_)),
        )
    )
    return BenchRow(
        workload="multivar.ledoit_wolf_cov (N=10k, p=30)",
        oracle_name="sklearn.LedoitWolf",
        statoxide_ms=t_so,
        oracle_ms=t_sk,
        speedup=t_sk / t_so,
        max_abs_diff=diff,
        note="Exact analytical O(n p^2) optimal shrinkage",
    )


def bench_gmm_10k_30(rng: np.random.Generator) -> BenchRow:
    n_per, k_comp, p = 3_334, 3, 30
    centers = np.zeros((k_comp, p))
    centers[0, :5] = -3.0
    centers[1, :5] = 3.0
    centers[2, 5:10] = 3.0
    X = np.vstack([rng.normal(loc=centers[c], scale=1.0, size=(n_per, p)) for c in range(k_comp)])[
        :10_000
    ]

    t_so, r_so = _median_ms(
        lambda: so.multivar.fit_gmm(
            X, n_components=k_comp, cov_type="full", tol=1e-4, max_iter=100, n_init=1, seed=42
        ),
        warmup=1,
        repeats=3,
    )
    t_sk, r_sk = _median_ms(
        lambda: GaussianMixture(
            n_components=k_comp,
            covariance_type="full",
            tol=1e-4,
            max_iter=100,
            n_init=1,
            random_state=42,
        ).fit(X),
        warmup=1,
        repeats=3,
    )
    sk_ll = float(r_sk.score(X) * len(X))
    diff = abs(float(r_so["log_likelihood"]) - sk_ll)
    return BenchRow(
        workload="multivar.fit_gmm full K=3 (N=10k, p=30)",
        oracle_name="sklearn.GaussianMixture",
        statoxide_ms=t_so,
        oracle_ms=t_sk,
        speedup=t_sk / t_so,
        max_abs_diff=diff,
        note=f"EM full-cov (SO {r_so['iterations']} iters vs SK {r_sk.n_iter_} iters)",
    )


# =============================================================================
# 5. Bayesian PPL & NUTS Benchmarks (`so.bayes` vs `pymc` 6.5.0)
# =============================================================================


def _bench_nuts_pair(
    *,
    label: str,
    build_so: Callable[[], Model],
    build_pm: Callable[[], pm.Model],
    compare_fn: Callable[[Any, Any], float],
    target_accept: float = 0.8,
    repeats_so: int = 3,
    repeats_pm: int = 2,
) -> tuple[BenchRow, BenchRow]:
    """Measure BOTH total wall-time (build + compile + sample) AND sampling-only time."""
    # Warmup StatOxide
    m_warm = build_so()
    m_warm.sample_nuts(
        n_draws=1000,
        n_warmup=1000,
        n_chains=4,
        target_accept=target_accept,
        compute_log_lik=False,
        seed=42,
    )

    so_wall_list: list[float] = []
    so_samp_list: list[float] = []
    id_so_last: Any = None
    for rep in range(repeats_so):
        t0 = time.perf_counter()
        m = build_so()
        compiled = m.compile()
        t_samp0 = time.perf_counter()
        id_so_last = compiled.sample_nuts(
            n_draws=1000,
            n_warmup=1000,
            n_chains=4,
            target_accept=target_accept,
            compute_log_lik=False,
            seed=42 + rep,
        )
        t_end = time.perf_counter()
        so_wall_list.append((t_end - t0) * 1000.0)
        so_samp_list.append((t_end - t_samp0) * 1000.0)

    pm_wall_list: list[float] = []
    pm_samp_list: list[float] = []
    id_pm_last: Any = None
    n_cores = min(4, max(1, int(os.environ.get("RAYON_NUM_THREADS", "4"))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rep in range(repeats_pm):
            t0 = time.perf_counter()
            with build_pm():
                id_pm_last = pm.sample(
                    draws=1000,
                    tune=1000,
                    chains=4,
                    cores=n_cores,
                    target_accept=target_accept,
                    random_seed=42 + rep,
                    nuts_sampler="pymc",
                    progressbar=False,
                )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            pm_wall_list.append(wall_ms)
            samp_s = id_pm_last.sample_stats.attrs.get("sampling_time")
            pm_samp_list.append(float(samp_s) * 1000.0 if samp_s is not None else wall_ms)

    so_wall = float(statistics.median(so_wall_list))
    so_samp = float(statistics.median(so_samp_list))
    pm_wall = float(statistics.median(pm_wall_list))
    pm_samp = float(statistics.median(pm_samp_list))
    diff = compare_fn(id_so_last, id_pm_last)

    row_wall = BenchRow(
        workload=f"bayes NUTS {label} [total wall]",
        oracle_name="pymc.sample (wall)",
        statoxide_ms=so_wall,
        oracle_ms=pm_wall,
        speedup=pm_wall / so_wall,
        max_abs_diff=diff,
        note="4x(1000+1000) build+compile+NUTS (compute_log_lik=False)",
    )
    row_samp = BenchRow(
        workload=f"bayes NUTS {label} [sampling-only]",
        oracle_name="pymc.sample (sampling)",
        statoxide_ms=so_samp,
        oracle_ms=pm_samp,
        speedup=pm_samp / so_samp,
        max_abs_diff=diff,
        note="4x(1000+1000) compiled NUTS sampling only",
    )
    return row_wall, row_samp


def bench_bayes_linreg(rng: np.random.Generator) -> tuple[BenchRow, BenchRow]:
    n, p = 500, 5
    X = rng.normal(size=(n, p))
    beta_true = np.array([1.2, -0.9, 0.6, -0.4, 0.8])
    y = 0.7 + X @ beta_true + rng.normal(0.0, 0.9, size=n)

    def build_so() -> Model:
        with Model() as m:
            a = m.normal("intercept", 0.0, 5.0)
            b = m.normal_vec("beta", p, 0.0, 3.0)
            s = m.half_normal("sigma", 3.0)
            m.observe_linear_normal("y", X, b, s, y, intercept=a)
        return m

    def build_pm() -> pm.Model:
        with pm.Model() as m:
            a = pm.Normal("intercept", 0.0, 5.0)
            b = pm.Normal("beta", 0.0, 3.0, shape=p)
            s = pm.HalfNormal("sigma", 3.0)
            pm.Normal("y", mu=a + pm.math.dot(X, b), sigma=s, observed=y)
        return m

    def compare(id_so: Any, id_pm: Any) -> float:
        post = id_so.posterior()
        diffs = [
            abs(float(np.mean(post["intercept"])) - float(id_pm.posterior["intercept"].mean())),
            abs(float(np.mean(post["sigma"])) - float(id_pm.posterior["sigma"].mean())),
        ] + [
            abs(
                float(np.mean(post[f"beta[{j}]"]))
                - float(id_pm.posterior["beta"].values[:, :, j].mean())
            )
            for j in range(p)
        ]
        return float(max(diffs))

    return _bench_nuts_pair(
        label="LinReg (N=500,p=5)", build_so=build_so, build_pm=build_pm, compare_fn=compare
    )


def bench_bayes_logreg(rng: np.random.Generator) -> tuple[BenchRow, BenchRow]:
    n, p = 500, 5
    X = rng.normal(size=(n, p))
    beta_true = np.array([0.9, -0.7, 0.5, -0.3, 0.6])
    logits = -0.2 + X @ beta_true
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(float)

    def build_so() -> Model:
        with Model() as m:
            a = m.normal("intercept", 0.0, 5.0)
            b = m.normal_vec("beta", p, 0.0, 2.5)
            m.observe_linear_bernoulli_logit("y", X, b, y, intercept=a)
        return m

    def build_pm() -> pm.Model:
        with pm.Model() as m:
            a = pm.Normal("intercept", 0.0, 5.0)
            b = pm.Normal("beta", 0.0, 2.5, shape=p)
            pm.Bernoulli("y", logit_p=a + pm.math.dot(X, b), observed=y)
        return m

    def compare(id_so: Any, id_pm: Any) -> float:
        post = id_so.posterior()
        diffs = [
            abs(float(np.mean(post["intercept"])) - float(id_pm.posterior["intercept"].mean()))
        ] + [
            abs(
                float(np.mean(post[f"beta[{j}]"]))
                - float(id_pm.posterior["beta"].values[:, :, j].mean())
            )
            for j in range(p)
        ]
        return float(max(diffs))

    return _bench_nuts_pair(
        label="LogReg (N=500,p=5)", build_so=build_so, build_pm=build_pm, compare_fn=compare
    )


def bench_bayes_eight_schools() -> tuple[BenchRow, BenchRow]:
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

    def build_so() -> Model:
        with Model() as m:
            mu = m.normal("mu", 0.0, 5.0)
            tau = m.half_cauchy("tau", 5.0)
            z = m.normal_vec("z", 8, 0.0, 1.0)
            thetas = [m.deterministic(f"theta[{j}]", mu + tau * z[j]) for j in range(8)]
            m.observe_normal_known_sd("y", thetas, sigma, y)
        return m

    def build_pm() -> pm.Model:
        with pm.Model() as m:
            mu = pm.Normal("mu", 0.0, 5.0)
            tau = pm.HalfCauchy("tau", 5.0)
            z = pm.Normal("z", 0.0, 1.0, shape=8)
            theta = pm.Deterministic("theta", mu + tau * z)
            pm.Normal("y", mu=theta, sigma=sigma, observed=y)
        return m

    def compare(id_so: Any, id_pm: Any) -> float:
        post = id_so.posterior()
        diffs = [
            abs(float(np.mean(post["mu"])) - float(id_pm.posterior["mu"].mean())),
            abs(float(np.mean(post["tau"])) - float(id_pm.posterior["tau"].mean())),
        ] + [
            abs(
                float(np.mean(post[f"theta[{j}]"]))
                - float(id_pm.posterior["theta"].values[:, :, j].mean())
            )
            for j in range(8)
        ]
        return float(max(diffs))

    return _bench_nuts_pair(
        label="Eight Schools (NC)",
        build_so=build_so,
        build_pm=build_pm,
        compare_fn=compare,
        target_accept=0.9,
    )


# =============================================================================
# 6. ArviZ Diagnostics Benchmarks (`so.bayes` vs `arviz` 1.3.x)
# =============================================================================


def bench_arviz_diagnostics(rng: np.random.Generator) -> tuple[BenchRow, BenchRow]:
    n_chains, n_draws, n_obs = 4, 2000, 500
    y = rng.normal(0.0, 1.0, size=n_obs)
    mu = rng.normal(0.0, 0.12, size=(n_chains, n_draws))
    ll = -0.5 * np.log(2.0 * np.pi) - 0.5 * (y[None, None, :] - mu[:, :, None]) ** 2
    # Autocorrelated (4, 2000, 500) draws for bulk-ESS batch comparison
    draws = rng.normal(size=(n_chains, n_draws, n_obs))
    for t in range(1, n_draws):
        draws[:, t, :] = 0.4 * draws[:, t - 1, :] + np.sqrt(0.84) * draws[:, t, :]

    dt_ll = az.from_dict({"posterior": {"mu": mu}, "log_likelihood": {"y": ll}})
    dt_dr = az.from_dict({"posterior": {"theta": draws}})

    # PSIS-LOO
    t_so_loo, r_so_loo = _median_ms(lambda: so.bayes.psis_loo(ll), warmup=1, repeats=5)
    t_az_loo, r_az_loo = _median_ms(lambda: az.loo(dt_ll, pointwise=True), warmup=1, repeats=5)
    row_loo = BenchRow(
        workload="bayes.psis_loo (4x2000x500)",
        oracle_name="arviz.loo",
        statoxide_ms=t_so_loo,
        oracle_ms=t_az_loo,
        speedup=t_az_loo / t_so_loo,
        max_abs_diff=abs(float(r_so_loo["elpd_loo"]) - float(r_az_loo.elpd)),
        note="Zhang-Stephens GPD tail smoothing + per-obs FFT r_eff",
    )

    # Bulk-ESS across all 500 parameters
    draws_per_param = [np.ascontiguousarray(draws[:, :, j]) for j in range(n_obs)]
    t_so_ess, r_so_ess = _median_ms(
        lambda: np.array([so.bayes.ess_bulk(arr) for arr in draws_per_param]),
        warmup=1,
        repeats=5,
    )
    t_az_ess, r_az_ess = _median_ms(
        lambda: az.ess(dt_dr, method="bulk")["theta"].values,
        warmup=1,
        repeats=5,
    )
    rel_diff = float(np.max(np.abs(r_so_ess - r_az_ess) / np.maximum(r_az_ess, 1.0)))
    row_ess = BenchRow(
        workload="bayes.ess_bulk (4x2000x500 params)",
        oracle_name="arviz.ess(method='bulk')",
        statoxide_ms=t_so_ess,
        oracle_ms=t_az_ess,
        speedup=t_az_ess / t_so_ess,
        max_abs_diff=rel_diff,
        note="Blom rank-norm + FFT autocov + Geyer IPS/IMS (max rel diff)",
    )
    return row_loo, row_ess


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 5 StatOxide --release speed benchmarks")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    args = parser.parse_args()

    rng = np.random.default_rng(2026)
    rows: list[BenchRow] = [
        bench_cox_ph_20k(rng),
        bench_kaplan_meier_100k(rng),
        bench_concordance_index_50k(rng),
        bench_ledoit_wolf_10k_30(rng),
        bench_gmm_10k_30(rng),
    ]
    rows.extend(bench_bayes_linreg(rng))
    rows.extend(bench_bayes_logreg(rng))
    rows.extend(bench_bayes_eight_schools())
    rows.extend(bench_arviz_diagnostics(rng))

    if args.json:
        payload = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "statoxide": so.__version__,
            "lifelines": lifelines.__version__,
            "sklearn": sklearn.__version__,
            "pymc": pm.__version__,
            "arviz": az.__version__,
            "results": [asdict(r) for r in rows],
        }
        print(json.dumps(payload, indent=2))
        return

    print(
        f"StatOxide {so.__version__} (--release) Wave 5 Benchmarks | "
        f"Python {platform.python_version()} | lifelines {lifelines.__version__} | "
        f"sklearn {sklearn.__version__} | pymc {pm.__version__} | arviz {az.__version__}"
    )
    print("-" * 128)
    print(
        f"{'Workload':<46} {'Oracle':<28} {'SO (ms)':>10} {'Oracle (ms)':>12} "
        f"{'Speedup':>9} {'Max Diff':>11}  Notes"
    )
    print("-" * 128)
    for r in rows:
        print(
            f"{r.workload:<46} {r.oracle_name:<28} {r.statoxide_ms:>10.3f} {r.oracle_ms:>12.3f} "
            f"{r.speedup:>8.2f}x {r.max_abs_diff:>11.3e}  {r.note}"
        )
    print("-" * 128)


if __name__ == "__main__":
    main()
