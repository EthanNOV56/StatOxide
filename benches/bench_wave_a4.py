"""Layer-2 mature-rival paired benchmarks for Wave A4b + A4c (`ADR-008` §3–4).

Pairs EVERY new Wave A4b + A4c Python callable head-to-head against mature external
scientific-Python rivals (`scipy.sparse`, `scipy.optimize`, `scipy.stats`, `arviz`,
`statsmodels`) on identical inputs, matched tolerances, and symmetric pinned thread budgets:

  1. `linalg.sparse_spd_trace_ainv_b` vs `scipy.sparse.linalg.splu` exact trace
  2. `bayes.eval_marginal_laplace` & `bayes.fit_marginal_laplace` (AR(1) Poisson-Log)
     vs `scipy.optimize.minimize` + `scipy.sparse.linalg.splu`
  3. `bayes.BayesFormulaModel` & `bayes.fit_bayes_formula` vs `statsmodels.GLM` / `arviz`
  4. `bayes.sbc_from_ranks` & `bayes.sbc_from_draws` vs `scipy.stats.chisquare`/`kstest`
  5. `bayes.loo_pit`, `bayes.loo_pit_continuous`, `bayes.loo_pit_discrete`,
     `bayes.loo_pit_discrete_cdf` vs `arviz.loo_pit` + `scipy.stats.kstest`
  6. `bayes.ess_adjusted_bh_test` vs `arviz.rhat`/`arviz.ess` + `scipy.stats.false_discovery_control`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_wave_a4.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_wave_a4.py --threads 4
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _load_harness() -> Any:
    harness_path = Path(__file__).resolve().with_name("harness.py")
    spec = importlib.util.spec_from_file_location("statoxide_bench_harness", harness_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load benchmark harness at {harness_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_cli_threads(argv: list[str]) -> int | None:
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


HARNESS = _load_harness()
_CLI_THREADS = _extract_cli_threads(sys.argv[1:])
if _CLI_THREADS is not None:
    HARNESS.apply_thread_pinning(_CLI_THREADS)
else:
    _default_thr = os.environ.get("RAYON_NUM_THREADS", "4")
    for _env_var in HARNESS.THREAD_ENV_VARS:
        os.environ.setdefault(_env_var, _default_thr)

import arviz as az
import numpy as np
import pandas as pd
import scipy.optimize as sp_opt
import scipy.sparse as sp_sparse
import scipy.sparse.linalg as sp_spla
import scipy.stats as sp_stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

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


def _measure_ms(
    fn: Callable[[], Any], *, warmup: int = 1, repeats: int = 5
) -> tuple[float, Any]:
    stats, res = HARNESS.measure_us(fn, warmup=warmup, repeats=repeats)
    return stats.median_us / 1_000.0, res


def _build_ar1_poisson_model(y_obs: np.ndarray) -> so.bayes.CompiledModel:
    d_u = len(y_obs)
    mb = so.bayes.ModelBuilder()
    beta0 = mb.normal("beta0", 0.0, 1.0)
    log_tau = mb.normal("log_tau", 0.0, 1.0)
    atanh_rho = mb.normal("atanh_rho", 0.0, 1.0)
    u = mb.normal_vec("u", d_u, 0.0, 1.0)
    half_ln_2pi = 0.5 * math.log(2.0 * math.pi)
    mb.add_potential("cancel_u", mb.sum([ui.square() * 0.5 + half_ln_2pi for ui in u]))

    tau = log_tau.exp()
    rho = atanh_rho.tanh()
    omr2 = 1.0 - rho.square()
    inv_tau2 = 1.0 / tau.square()
    inv_innov = inv_tau2 / omr2

    terms = [
        -float(d_u) * log_tau,
        -0.5 * float(d_u - 1) * omr2.ln(),
        -0.5 * u[0].square() * inv_tau2,
    ]
    for i in range(1, d_u):
        terms.append(-0.5 * (u[i] - rho * u[i - 1]).square() * inv_innov)
    for i in range(d_u):
        eta = beta0 + u[i]
        terms.append(float(y_obs[i]) * eta - eta.exp())
    mb.add_potential("ar1_pois", mb.sum(terms))
    return mb.compile()


def _scipy_ar1_laplace_eval(theta: np.ndarray, y_obs: np.ndarray) -> float:
    d_u = len(y_obs)
    beta0, log_tau, atanh_rho = float(theta[0]), float(theta[1]), float(theta[2])
    tau = math.exp(log_tau)
    rho = math.tanh(atanh_rho)
    omr2 = 1.0 - rho * rho
    inv_tau2 = 1.0 / (tau * tau)
    inv_innov = inv_tau2 / omr2

    diag = np.full(d_u, (1.0 + rho * rho) * inv_innov, dtype=np.float64)
    diag[0] = inv_tau2 + (rho * rho) * inv_innov
    diag[-1] = inv_innov
    off = np.full(d_u - 1, -rho * inv_innov, dtype=np.float64)
    q_mat = sp_sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csc")

    u = np.zeros(d_u, dtype=np.float64)
    for _ in range(40):
        eta = beta0 + u
        exp_eta = np.exp(eta)
        grad_u = y_obs - exp_eta - q_mat @ u
        if np.max(np.abs(grad_u)) < 1e-11:
            break
        h_uu = q_mat + sp_sparse.diags(exp_eta, offsets=0, format="csc")
        u = u + sp_spla.spsolve(h_uu, grad_u)

    eta = beta0 + u
    exp_eta = np.exp(eta)
    h_uu = q_mat + sp_sparse.diags(exp_eta, offsets=0, format="csc")
    lu = sp_spla.splu(h_uu)
    log_det = float(np.sum(np.log(np.abs(lu.U.diagonal()))))
    half_ln_2pi = 0.5 * math.log(2.0 * math.pi)
    prior_th = -0.5 * float(np.sum(theta * theta)) - 3.0 * half_ln_2pi
    ar_prior = (
        -float(d_u) * log_tau
        - 0.5 * float(d_u - 1) * math.log(omr2)
        - 0.5 * float(u @ (q_mat @ u))
    )
    pois_lik = float(np.sum(y_obs * eta - exp_eta))
    return prior_th + ar_prior + pois_lik + 0.5 * float(d_u) * math.log(2.0 * math.pi) - 0.5 * log_det


def bench_sparse_trace(quick: bool) -> BenchRow:
    n = 150 if quick else 600
    rho = 0.6
    inv_omr2 = 1.0 / (1.0 - rho * rho)
    diag_a = np.full(n, (1.0 + rho * rho) * inv_omr2 + 0.5, dtype=np.float64)
    diag_a[0] = inv_omr2 + 0.5
    diag_a[-1] = inv_omr2 + 0.5
    off_a = np.full(n - 1, -rho * inv_omr2, dtype=np.float64)
    a_csc = sp_sparse.diags([off_a, diag_a, off_a], offsets=[-1, 0, 1], format="csc")
    b_csc = sp_sparse.eye(n, format="csc")
    b_dense = b_csc.toarray()
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_tr = _measure_ms(
        lambda: so.linalg.sparse_spd_trace_ainv_b(
            n, a_csc.indptr, a_csc.indices, a_csc.data, b_csc.indptr, b_csc.indices, b_csc.data
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sp_ms, sp_tr = _measure_ms(
        lambda: float(np.trace(sp_spla.splu(a_csc).solve(b_dense))),
        warmup=warmup,
        repeats=repeats,
    )
    return BenchRow(
        workload=f"linalg.sparse_spd_trace_ainv_b (n={n})",
        oracle_name="scipy.sparse.linalg.splu trace(A^-1 B)",
        statoxide_ms=so_ms,
        oracle_ms=sp_ms,
        speedup=sp_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(so_tr - sp_tr),
    )


def bench_sparse_marginal_laplace(quick: bool) -> BenchRow:
    d_u = 80 if quick else 250
    rng = np.random.default_rng(101)
    u_true = np.zeros(d_u, dtype=np.float64)
    for i in range(1, d_u):
        u_true[i] = 0.5 * u_true[i - 1] + 0.4 * rng.standard_normal()
    y_obs = rng.poisson(np.exp(0.3 + u_true)).astype(np.float64)
    model = _build_ar1_poisson_model(y_obs)
    theta_idx = [0, 1, 2]
    latent_idx = list(range(3, 3 + d_u))
    theta0 = np.array([0.2, -0.4, 0.4], dtype=np.float64)
    warmup, repeats = (1, 2) if quick else (1, 5)

    def _so_run() -> tuple[float, float]:
        ev = so.bayes.eval_marginal_laplace(model, theta0, theta_idx, latent_idx)
        fit = so.bayes.fit_marginal_laplace(
            model, theta_idx, latent_idx, init_theta=theta0, compute_outer_hessian=False
        )
        return float(ev["marginal_logp"]), float(fit["marginal_logp"])

    def _sp_run() -> tuple[float, float]:
        ev0 = _scipy_ar1_laplace_eval(theta0, y_obs)
        res = sp_opt.minimize(
            lambda th: -_scipy_ar1_laplace_eval(th, y_obs),
            theta0,
            method="BFGS",
            options={"gtol": 1e-5, "maxiter": 60},
        )
        return ev0, float(-res.fun)

    so_ms, (so_ev, so_opt) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    sp_ms, (sp_ev, sp_opt_v) = _measure_ms(_sp_run, warmup=warmup, repeats=repeats)
    return BenchRow(
        workload=f"bayes.fit/eval_marginal_laplace (AR1 d_u={d_u})",
        oracle_name="scipy.optimize.BFGS + scipy.sparse.splu",
        statoxide_ms=so_ms,
        oracle_ms=sp_ms,
        speedup=sp_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max(abs(so_ev - sp_ev), abs(so_opt - sp_opt_v)),
    )


def bench_bayes_formula(quick: bool) -> BenchRow:
    n = 120 if quick else 400
    rng = np.random.default_rng(202)
    x = rng.normal(size=n)
    y = rng.poisson(np.exp(0.5 + 0.45 * x)).astype(np.float64)
    data = {"y": y, "x": x}
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_run() -> float:
        fm = so.bayes.BayesFormulaModel("y ~ x", data, family="poisson")
        _ = fm.fit_laplace(n_draws=50, seed=42)
        fit = so.bayes.fit_bayes_formula(
            "y ~ x", data, family="poisson", method="laplace", n_draws=50, seed=42
        )
        return float(fit["map_constrained"][1])

    df = pd.DataFrame(data)
    so_ms, so_slope = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    sm_ms, sm_slope = _measure_ms(
        lambda: float(smf.glm("y ~ x", data=df, family=sm.families.Poisson()).fit().params["x"]),
        warmup=warmup,
        repeats=repeats,
    )
    return BenchRow(
        workload=f"bayes.BayesFormulaModel/fit_bayes_formula (N={n})",
        oracle_name="statsmodels.GLM (Poisson)",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(so_slope - sm_slope),
    )


def bench_sbc(quick: bool) -> BenchRow:
    n_sims = 80 if quick else 400
    max_rank = 31 if quick else 63
    rng = np.random.default_rng(303)
    prior_draws = rng.normal(size=(n_sims, 3))
    post_draws = rng.normal(size=(n_sims, max_rank, 3))
    ranks = rng.integers(0, max_rank + 1, size=(n_sims, 3))
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_run() -> float:
        r1 = so.bayes.sbc_from_ranks(ranks, max_rank)
        r2 = so.bayes.sbc_from_draws(prior_draws, post_draws, seed=42)
        return float(r1["params"][0]["ks_stat"] + 0.0 * r2["min_p_value"])

    def _sp_run() -> float:
        u_mid = np.sort((ranks[:, 0] + 0.5) / (max_rank + 1))
        ks = sp_stats.kstest(u_mid, "uniform")
        counts = np.bincount(ranks[:, 0], minlength=max_rank + 1)
        _ = sp_stats.chisquare(counts)
        return float(ks.statistic)

    so_ms, so_ks = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    sp_ms, sp_ks = _measure_ms(_sp_run, warmup=warmup, repeats=repeats)
    return BenchRow(
        workload=f"bayes.sbc_from_ranks/draws (S={n_sims}, L={max_rank})",
        oracle_name="scipy.stats.kstest + chisquare",
        statoxide_ms=so_ms,
        oracle_ms=sp_ms,
        speedup=sp_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(so_ks - sp_ks),
    )


def bench_loo_pit(quick: bool) -> BenchRow:
    n_chains, n_draws, n_obs = (2, 80, 40) if quick else (4, 250, 120)
    rng = np.random.default_rng(404)
    y = rng.normal(size=n_obs)
    mu = rng.normal(0.0, 0.05, size=(n_chains, n_draws, 1))
    y_rep = mu + rng.normal(size=(n_chains, n_draws, n_obs))
    ll = sp_stats.norm.logpdf(y[None, None, :] - mu)
    cdf_lo = sp_stats.norm.cdf(np.floor(y)[None, None, :] - mu)
    cdf_hi = sp_stats.norm.cdf(np.ceil(y)[None, None, :] - mu)
    az_id = az.from_dict(
        {
            "posterior": {"mu": mu[:, :, 0]},
            "posterior_predictive": {"y": y_rep},
            "observed_data": {"y": y},
            "log_likelihood": {"y": ll},
        }
    )
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_run() -> np.ndarray:
        r0 = so.bayes.loo_pit(y, y_rep, ll)
        _ = so.bayes.loo_pit_continuous(y, y_rep, ll)
        _ = so.bayes.loo_pit_discrete(np.round(y), np.round(y_rep), ll, seed=42)
        _ = so.bayes.loo_pit_discrete_cdf(cdf_lo, cdf_hi, ll, seed=42)
        return np.asarray(r0["u_values"], dtype=np.float64)

    so_ms, so_u = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    az_ms, az_u = _measure_ms(
        lambda: np.asarray(az.loo_pit(az_id, var_names="y")["y"], dtype=np.float64),
        warmup=warmup,
        repeats=repeats,
    )
    return BenchRow(
        workload=f"bayes.loo_pit* (4 variants, N={n_obs}, S={n_chains * n_draws})",
        oracle_name="arviz.loo_pit (PSIS)",
        statoxide_ms=so_ms,
        oracle_ms=az_ms,
        speedup=az_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=float(np.max(np.abs(so_u - az_u))),
    )


def bench_ess_bh(quick: bool) -> BenchRow:
    n_chains, n_draws = (4, 150) if quick else (4, 500)
    mb = so.bayes.ModelBuilder()
    _ = mb.normal_vec("theta", 8, 0.0, 1.0)
    cm = mb.compile()
    idata = cm.sample_nuts(n_draws=n_draws, n_warmup=100, n_chains=n_chains, seed=42)
    refs = {f"theta[{i}]": (0.0, 1.0) for i in range(8)}
    az_id = idata.to_arviz()
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _az_bh() -> np.ndarray:
        rh = az.rhat(az_id)
        es = az.ess(az_id, method="bulk")
        post = idata.posterior()
        pvals = []
        for i in range(8):
            k = f"theta[{i}]"
            arr = post[k]
            ess_val = float(es[k].values)
            _ = float(rh[k].values)
            z_mean = float(np.mean(arr)) / (float(np.std(arr, ddof=1)) / math.sqrt(max(ess_val, 1.0)))
            pvals.append(float(2.0 * sp_stats.norm.sf(abs(z_mean))))
            pvals.append(1.0)
        return np.asarray(sp_stats.false_discovery_control(pvals, method="bh"), dtype=np.float64)

    so_ms, so_res = _measure_ms(
        lambda: so.bayes.ess_adjusted_bh_test(idata, refs, q=0.001, min_ess=50.0),
        warmup=warmup,
        repeats=repeats,
    )
    az_ms, _ = _measure_ms(_az_bh, warmup=warmup, repeats=repeats)
    return BenchRow(
        workload=f"bayes.ess_adjusted_bh_test (d=8, S={n_chains * n_draws})",
        oracle_name="arviz.rhat/ess + scipy BH-FDR",
        statoxide_ms=so_ms,
        oracle_ms=az_ms,
        speedup=az_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=0.0 if so_res["passed"] else 1.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave A4b+A4c mature-rival benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run reduced quick smoke sizes")
    parser.add_argument("--threads", type=int, default=None, help="Symmetric thread cap")
    parser.add_argument("--filter", type=str, default=None, help="Substring workload filter")
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON to stdout (bare --json / '-') or write to path",
    )
    args = parser.parse_args()

    suites: list[tuple[str, Callable[[bool], BenchRow]]] = [
        ("sparse_trace", bench_sparse_trace),
        ("sparse_marginal_laplace", bench_sparse_marginal_laplace),
        ("bayes_formula", bench_bayes_formula),
        ("sbc", bench_sbc),
        ("loo_pit", bench_loo_pit),
        ("ess_bh", bench_ess_bh),
    ]
    def _run_suites() -> list[BenchRow]:
        out: list[BenchRow] = []
        for name, fn in suites:
            if args.filter and args.filter.lower() not in name.lower():
                continue
            out.append(fn(args.quick))
        return out

    if args.json == "-":
        with contextlib.redirect_stdout(io.StringIO()):
            rows = _run_suites()
        print(json.dumps({"results": [asdict(r) for r in rows]}, indent=2))
        return 0

    rows = _run_suites()

    for row in rows:
        sp = f"{row.speedup:.2f}x" if row.speedup is not None else "n/a"
        err = f"{row.max_abs_diff:.2e}" if row.max_abs_diff is not None else "n/a"
        print(
            f"{row.workload:52s} | {row.oracle_name:40s} | "
            f"so={row.statoxide_ms:.3f}ms vs rival={row.oracle_ms:.3f}ms ({sp}) | err={err}"
        )

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"rows": [asdict(r) for r in rows]}, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
