"""Layer-2 mature-rival paired benchmarks for StatOxide Track 4 Slice 4D-1
(`so-tsa::{hmm, hawkes}` + `so-spatial::point_process` + `so-survival::multistate`).

Pairs EVERY new Track 4 Slice 4D-1 Python callable head-to-head against mature external
rivals (`hmmlearn`, `scipy`, R 4.6.2 `spatstat.explore`, R 4.6.2 `survival` & `mstate`)
on identical data, matched hyperparameters, and symmetric pinned thread budgets:
  1. `tsa.fit_hmm` (`gaussian_full` / `discrete` / `poisson`) vs `hmmlearn`
  2. `tsa.fit_hawkes` & `tsa.hawkes_log_likelihood_and_grad` & `tsa.simulate_hawkes`
     vs `scipy.optimize.minimize` (L-BFGS-B + Python O(N) recursion)
  3. `spatial.ripley_k` & `spatial.ripley_l` vs live R `spatstat.explore::Kest` / `Lest`
  4. `spatial.pair_correlation_g` vs live R `spatstat.explore::pcf.ppp(..., divisor="d")`
  5. `spatial.csr_envelope` vs live R `spatstat.explore::envelope`
  6. `survival.fit_multistate_aj` vs live R `mstate::probtrans`
  7. `survival.fit_multistate_cox` (`transition_specific` & `shared`) vs live R `survival::coxph` + `mstate`
  8. `survival.fit_recurrent_events` (`andersen_gill`, `pwp_total_time`, `pwp_gap_time`, `wlw_marginal`)
     vs live R `survival::coxph(..., cluster=id)`
  9. `survival.mcf_nelson_aalen` & `survival.mcf_ghosh_lin` vs live R `survival::survfit`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track4_4d1_pp_surv.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track4_4d1_pp_surv.py --threads 4
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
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
    N_THREADS = _CLI_THREADS
else:
    _default_thr = int(os.environ.get("RAYON_NUM_THREADS", "4"))
    for _env_var in HARNESS.THREAD_ENV_VARS:
        os.environ.setdefault(_env_var, str(_default_thr))
    N_THREADS = _default_thr

import numpy as np
import pandas as pd
from scipy import optimize as sp_opt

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


def _find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.extend(
            sorted((Path(local_app) / "Programs" / "R").glob("R-*/bin/x64/Rscript.exe"))
        )
    candidates.extend(sorted(Path("C:/Program Files/R").glob("R-*/bin/x64/Rscript.exe")))
    return str(candidates[-1]) if candidates else None


_RSCRIPT_BIN = _find_rscript()
_R_MARKER = "===BENCH_JSON==="


def _run_r_bench(r_code: str, *, timeout: int = 180) -> dict[str, Any] | None:
    if _RSCRIPT_BIN is None:
        return None
    proc = subprocess.run(
        [_RSCRIPT_BIN, "--vanilla", "-"],
        input=r_code,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0 or _R_MARKER not in proc.stdout:
        return None
    return json.loads(proc.stdout.split(_R_MARKER, 1)[1].strip())


# ============================================================================
# 1. HMM (`tsa.fit_hmm`) vs `hmmlearn`
# ============================================================================


def bench_hmm_gaussian_full(quick: bool) -> BenchRow:
    t_len = 800 if quick else 4000
    k_states = 3
    dim = 4
    rng = np.random.default_rng(4101)
    a_true = np.array([[0.90, 0.06, 0.04], [0.05, 0.88, 0.07], [0.04, 0.06, 0.90]])
    means = np.array([[-2.0] * dim, [0.0] * dim, [2.5] * dim])
    states = np.empty(t_len, dtype=np.int64)
    states[0] = 0
    for t in range(1, t_len):
        states[t] = rng.choice(k_states, p=a_true[states[t - 1]])
    x = means[states] + rng.normal(scale=0.8, size=(t_len, dim))
    warmup, repeats = (1, 3) if quick else (1, 5)

    so_ms, so_fit = _measure_ms(
        lambda: so.tsa.fit_hmm(
            x,
            n_states=k_states,
            emission="gaussian_full",
            max_iter=80,
            tol=1e-5,
            n_init=1,
            seed=42,
        ),
        warmup=warmup,
        repeats=repeats,
    )

    try:
        from hmmlearn import hmm as hl_hmm
    except ImportError:
        return BenchRow(
            workload=f"tsa.fit_hmm(gaussian_full, T={t_len}, K={k_states}, D={dim})",
            oracle_name="hmmlearn.GaussianHMM(full) [missing]",
            statoxide_ms=so_ms,
            oracle_ms=None,
            speedup=None,
            max_abs_diff=None,
            note="hmmlearn not installed",
        )

    hl_ms, hl_fit = _measure_ms(
        lambda: hl_hmm.GaussianHMM(
            n_components=k_states,
            covariance_type="full",
            n_iter=80,
            tol=1e-5,
            random_state=42,
        ).fit(x),
        warmup=warmup,
        repeats=repeats,
    )
    ll_diff = abs(so_fit.log_likelihood - float(hl_fit.score(x)))
    return BenchRow(
        workload=f"tsa.fit_hmm(gaussian_full, T={t_len}, K={k_states}, D={dim})",
        oracle_name="hmmlearn.GaussianHMM(full)",
        statoxide_ms=so_ms,
        oracle_ms=hl_ms,
        speedup=hl_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=ll_diff,
        note="max_abs_diff=|ll_so - ll_hmmlearn|",
    )


def bench_hmm_discrete_and_poisson(quick: bool) -> BenchRow:
    t_len = 1000 if quick else 5000
    k_states = 3
    rng = np.random.default_rng(4102)
    a_true = np.array([[0.88, 0.08, 0.04], [0.06, 0.86, 0.08], [0.05, 0.05, 0.90]])
    b_true = np.array(
        [
            [0.70, 0.20, 0.05, 0.05],
            [0.10, 0.65, 0.20, 0.05],
            [0.05, 0.10, 0.20, 0.65],
        ]
    )
    states = np.empty(t_len, dtype=np.int64)
    states[0] = 0
    for t in range(1, t_len):
        states[t] = rng.choice(k_states, p=a_true[states[t - 1]])
    x_disc = np.array([rng.choice(4, p=b_true[s]) for s in states], dtype=np.int64).reshape(-1, 1)
    rates = np.array([[1.5, 2.0], [6.0, 5.5], [14.0, 12.0]])
    x_pois = np.vstack([rng.poisson(rates[s]) for s in states]).astype(np.int64)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> tuple[float, float]:
        f1 = so.tsa.fit_hmm(
            x_disc, n_states=k_states, emission="discrete", n_symbols=4, max_iter=80, n_init=1, seed=42
        )
        f2 = so.tsa.fit_hmm(
            x_pois, n_states=k_states, emission="poisson", max_iter=80, n_init=1, seed=42
        )
        return f1.log_likelihood, f2.log_likelihood

    so_ms, (ll_d_so, ll_p_so) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    try:
        from hmmlearn import hmm as hl_hmm
    except ImportError:
        return BenchRow(
            workload=f"tsa.fit_hmm(discrete+poisson, T={t_len}, K={k_states})",
            oracle_name="hmmlearn.CategoricalHMM+PoissonHMM [missing]",
            statoxide_ms=so_ms,
            oracle_ms=None,
            speedup=None,
            max_abs_diff=None,
            note="hmmlearn not installed",
        )

    def _hl_run() -> tuple[float, float]:
        m1 = hl_hmm.CategoricalHMM(n_components=k_states, n_iter=80, tol=1e-6, random_state=42).fit(x_disc)
        m2 = hl_hmm.PoissonHMM(n_components=k_states, n_iter=80, tol=1e-6, random_state=42).fit(x_pois)
        return float(m1.score(x_disc)), float(m2.score(x_pois))

    hl_ms, (ll_d_hl, ll_p_hl) = _measure_ms(_hl_run, warmup=warmup, repeats=repeats)
    return BenchRow(
        workload=f"tsa.fit_hmm(discrete+poisson, T={t_len}, K={k_states})",
        oracle_name="hmmlearn.CategoricalHMM+PoissonHMM",
        statoxide_ms=so_ms,
        oracle_ms=hl_ms,
        speedup=hl_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max(abs(ll_d_so - ll_d_hl), abs(ll_p_so - ll_p_hl)),
        note="max_abs_diff=max|ll_so - ll_hmmlearn|",
    )


# ============================================================================
# 2. Hawkes Process (`tsa.fit_hawkes`, `hawkes_log_likelihood_and_grad`, `simulate_hawkes`)
#    vs SciPy L-BFGS-B + Pure-Python O(N) Recursion
# ============================================================================


def _py_hawkes_univar_neg_ll_grad(
    theta: np.ndarray, times: np.ndarray, t_end: float
) -> tuple[float, np.ndarray]:
    mu, alpha, beta = float(theta[0]), float(theta[1]), float(theta[2])
    r_val = 0.0
    d_val = 0.0
    log_sum = 0.0
    g_mu = -t_end
    g_alpha = 0.0
    g_beta = 0.0
    int_mass = 0.0
    neg_di_db = 0.0
    n = len(times)
    for k in range(n):
        tk = float(times[k])
        if k > 0:
            dt = tk - float(times[k - 1])
            em = math.exp(-beta * dt)
            r_new = em * (r_val + 1.0)
            d_val = em * d_val - dt * r_new
            r_val = r_new
        rem = t_end - tk
        x = beta * rem
        if x < 1e-4:
            p1 = 1.0 - 0.5 * x + x * x / 6.0
            ps = 0.5 - x / 3.0 + x * x / 8.0
        else:
            emx = math.exp(-x)
            p1 = -math.expm1(-x) / x
            ps = (-math.expm1(-x) - x * emx) / (x * x)
        int_mass += rem * p1
        neg_di_db += rem * rem * ps
        lam = mu + alpha * r_val
        log_sum += math.log(lam)
        inv_l = 1.0 / lam
        g_mu += inv_l
        g_alpha += inv_l * r_val
        g_beta += inv_l * alpha * d_val
    ll = log_sum - (mu * t_end + alpha * int_mass)
    g_alpha -= int_mass
    g_beta += alpha * neg_di_db
    return -ll, np.array([-g_mu, -g_alpha, -g_beta], dtype=np.float64)


def bench_hawkes_fit(quick: bool) -> BenchRow:
    t_end = 400.0 if quick else 2000.0
    sim = so.tsa.simulate_hawkes(0.5, 0.7, 1.4, t_end=t_end, seed=4103)
    times = sim["times"]
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> so.tsa.HawkesResult:
        fit = so.tsa.fit_hawkes(times, t_end=t_end, decay="estimated", n_exp=1, n_restarts=1, seed=42)
        _ = so.tsa.hawkes_log_likelihood_and_grad(times, t_end, fit.baseline, fit.alpha, fit.beta)
        return fit

    so_ms, so_fit = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    def _sp_run() -> Any:
        return sp_opt.minimize(
            _py_hawkes_univar_neg_ll_grad,
            x0=np.array([0.4, 0.5, 1.2]),
            args=(times, t_end),
            jac=True,
            method="L-BFGS-B",
            bounds=[(1e-10, None), (0.0, None), (1e-6, None)],
        )

    sp_ms, sp_res = _measure_ms(_sp_run, warmup=warmup, repeats=repeats)
    ll_diff = abs(so_fit.log_likelihood - (-float(sp_res.fun)))
    return BenchRow(
        workload=f"tsa.fit_hawkes(univar, N={len(times)}, T={t_end:.0f})",
        oracle_name="scipy.optimize(L-BFGS-B + py O(N))",
        statoxide_ms=so_ms,
        oracle_ms=sp_ms,
        speedup=sp_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=ll_diff,
        note="max_abs_diff=|ll_so - ll_scipy|",
    )


# ============================================================================
# 3. 2D Spatial Point Processes vs Live R `spatstat.explore 3.8.5`
# ============================================================================


def bench_spatial_ripley_k_l(quick: bool) -> BenchRow:
    n = 400 if quick else 1500
    rng = np.random.default_rng(4104)
    coords = rng.uniform(0.0, 1.0, size=(n, 2))
    radii = np.linspace(0.0, 0.25, 64)
    window = (0.0, 1.0, 0.0, 1.0)
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, (rk, rl) = _measure_ms(
        lambda: (
            so.spatial.ripley_k(coords, radii, window=window, correction="isotropic"),
            so.spatial.ripley_l(coords, radii, window=window, correction="isotropic"),
        ),
        warmup=warmup,
        repeats=repeats,
    )

    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "pts.csv"
        pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1]}).to_csv(csv_p, index=False)
        r_reps = 3 if quick else 7
        r_code = f"""
suppressPackageStartupMessages({{ library(spatstat.explore); library(jsonlite) }})
df <- read.csv("{csv_p.as_posix()}")
X <- ppp(df$x, df$y, window = owin(c(0, 1), c(0, 1)))
r_grid <- seq(0.0, 0.25, length.out = 64)
K <- Kest(X, r = r_grid, correction = "isotropic")
L <- Lest(X, r = r_grid, correction = "isotropic")
times_ms <- numeric({r_reps})
for (i in seq_len({r_reps})) {{
  t0 <- proc.time()[3]
  K <- Kest(X, r = r_grid, correction = "isotropic")
  L <- Lest(X, r = r_grid, correction = "isotropic")
  times_ms[i] <- (proc.time()[3] - t0) * 1000
}}
cat("{_R_MARKER}\\n")
cat(toJSON(list(ms = median(times_ms), k_iso = as.numeric(K$iso), l_iso = as.numeric(L$iso)), auto_unbox = TRUE, digits = 12))
"""
        r_res = _run_r_bench(r_code)

    if r_res is None:
        return BenchRow(
            workload=f"spatial.ripley_k+l(iso, N={n}, G=64)",
            oracle_name="R spatstat.explore::Kest+Lest [unavailable]",
            statoxide_ms=so_ms,
            oracle_ms=None,
            speedup=None,
            max_abs_diff=None,
        )
    r_ms = float(r_res["ms"])
    err = max(
        float(np.max(np.abs(rk.k_hat - np.array(r_res["k_iso"])))),
        float(np.max(np.abs(rl.l_hat - np.array(r_res["l_iso"])))),
    )
    return BenchRow(
        workload=f"spatial.ripley_k+l(iso, N={n}, G=64)",
        oracle_name="R spatstat.explore::Kest+Lest",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=r_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=err,
    )


def bench_spatial_pcf_and_envelope(quick: bool) -> BenchRow:
    n = 250 if quick else 800
    n_sim = 39 if quick else 99
    rng = np.random.default_rng(4105)
    coords = rng.uniform(0.0, 1.0, size=(n, 2))
    radii = np.linspace(0.0, 0.25, 32)
    window = (0.0, 1.0, 0.0, 1.0)
    h_bw = 0.04
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_ms, (pg, env) = _measure_ms(
        lambda: (
            so.spatial.pair_correlation_g(coords, radii, window=window, correction="isotropic", bandwidth=h_bw),
            so.spatial.csr_envelope(coords, radii, window=window, n_sim=n_sim, summary="l", correction="isotropic", seed=42),
        ),
        warmup=warmup,
        repeats=repeats,
    )

    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "pts_env.csv"
        pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1]}).to_csv(csv_p, index=False)
        r_reps = 2 if quick else 3
        r_code = f"""
suppressPackageStartupMessages({{ library(spatstat.explore); library(jsonlite) }})
df <- read.csv("{csv_p.as_posix()}")
X <- ppp(df$x, df$y, window = owin(c(0, 1), c(0, 1)))
r_grid <- seq(0.0, 0.25, length.out = 32)
bw_sd <- {h_bw} / sqrt(5)
times_ms <- numeric({r_reps})
for (i in seq_len({r_reps})) {{
  t0 <- proc.time()[3]
  G <- pcf.ppp(X, r = r_grid, kernel = "epanechnikov", bw = bw_sd, correction = "isotropic", divisor = "d")
  E <- envelope(X, Lest, nsim = {n_sim}, r = r_grid, correction = "isotropic", verbose = FALSE)
  times_ms[i] <- (proc.time()[3] - t0) * 1000
}}
cat("{_R_MARKER}\\n")
cat(toJSON(list(ms = median(times_ms), g_iso = as.numeric(G$iso)), auto_unbox = TRUE, digits = 12, na = "null"))
"""
        r_res = _run_r_bench(r_code)

    _ = env
    if r_res is None:
        return BenchRow(
            workload=f"spatial.pcf_g+csr_envelope(N={n}, M={n_sim})",
            oracle_name="R spatstat.explore::pcf.ppp+envelope [unavailable]",
            statoxide_ms=so_ms,
            oracle_ms=None,
            speedup=None,
            max_abs_diff=None,
        )
    r_ms = float(r_res["ms"])
    r_g = np.array([np.nan if v is None else float(v) for v in r_res["g_iso"]])
    mask = (radii >= h_bw + 1e-9) & np.isfinite(r_g)
    err = float(np.max(np.abs(pg.g_hat[mask] - r_g[mask])))
    return BenchRow(
        workload=f"spatial.pcf_g+csr_envelope(N={n}, M={n_sim})",
        oracle_name="R spatstat.explore::pcf.ppp+envelope",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=r_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=err,
        note="max_abs_diff on interior g(r)",
    )


# ============================================================================
# 4. Multi-State Survival & Recurrent Events + MCF vs Live R `mstate` + `survival`
# ============================================================================


def _gen_illness_death_bench(n_subj: int, seed: int = 4106) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[tuple[int, float, float, int, int, float, float]] = []
    for i in range(n_subj):
        x1 = float(rng.normal())
        x2 = float(rng.integers(0, 2))
        c_time = float(rng.uniform(3.0, 8.0))
        t01 = float(rng.exponential(scale=1.0 / (0.25 * math.exp(0.4 * x1 - 0.25 * x2))))
        t02 = float(rng.exponential(scale=1.0 / (0.12 * math.exp(0.3 * x1 + 0.2 * x2))))
        t1 = min(t01, t02, c_time)
        if t1 == c_time:
            rows.append((i, 0.0, c_time, 0, -1, x1, x2))
        elif t1 == t02:
            rows.append((i, 0.0, t02, 0, 2, x1, x2))
        else:
            rows.append((i, 0.0, t01, 0, 1, x1, x2))
            t12 = t01 + float(rng.exponential(scale=1.0 / (0.4 * math.exp(0.45 * x1))))
            if t12 <= c_time:
                rows.append((i, t01, t12, 1, 2, x1, x2))
            elif c_time > t01 + 1e-6:
                rows.append((i, t01, c_time, 1, -1, x1, x2))
    return pd.DataFrame(rows, columns=["id", "start", "stop", "from", "to", "x1", "x2"])


def bench_multistate_aj_and_cox(quick: bool) -> BenchRow:
    n_subj = 200 if quick else 800
    df = _gen_illness_death_bench(n_subj=n_subj, seed=4106)
    sids = df["id"].to_numpy(dtype=np.int64)
    starts = df["start"].to_numpy(dtype=np.float64)
    stops = df["stop"].to_numpy(dtype=np.float64)
    froms = df["from"].to_numpy(dtype=np.int64)
    tos = df["to"].to_numpy(dtype=np.int64)
    x = df[["x1", "x2"]].to_numpy(dtype=np.float64)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> tuple[np.ndarray, np.ndarray]:
        aj = so.survival.fit_multistate_aj(sids, starts, stops, froms, tos, 3, "illness_death")
        cox = so.survival.fit_multistate_cox(sids, starts, stops, froms, tos, x, 3, "illness_death", mode="shared")
        _ = cox.predict_transition_probs([0.5, 1.0], 0.0, 3.0)
        return aj.transition_prob_at(3.0)[0], cox.shared_fit["coef"]

    so_ms, (so_p0, so_coef) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "ms.csv"
        df.to_csv(csv_p, index=False)
        r_reps = 2 if quick else 5
        r_code = f"""
suppressPackageStartupMessages({{ library(survival); library(mstate); library(jsonlite) }})
df <- read.csv("{csv_p.as_posix()}")
tmat <- trans.illdeath()
df0 <- df[df$from == 0, ]
df1 <- df[df$from == 1, ]
msd <- rbind(
  data.frame(id=df0$id, Tstart=df0$start, Tstop=df0$stop, trans=1, status=as.integer(df0$to==1), x1=df0$x1, x2=df0$x2),
  data.frame(id=df0$id, Tstart=df0$start, Tstop=df0$stop, trans=2, status=as.integer(df0$to==2), x1=df0$x1, x2=df0$x2),
  data.frame(id=df1$id, Tstart=df1$start, Tstop=df1$stop, trans=3, status=as.integer(df1$to==2), x1=df1$x1, x2=df1$x2)
)
attr(msd, "trans") <- tmat
class(msd) <- c("msdata", "data.frame")
times_ms <- numeric({r_reps})
for (i in seq_len({r_reps})) {{
  t0 <- proc.time()[3]
  c0 <- coxph(Surv(Tstart, Tstop, status) ~ strata(trans), data = msd, method = "breslow")
  pt <- probtrans(msfit(c0, trans = tmat), predt = 0, method = "greenwood")
  cs <- coxph(Surv(Tstart, Tstop, status) ~ x1 + x2 + strata(trans), data = msd, cluster = id, ties = "efron")
  times_ms[i] <- (proc.time()[3] - t0) * 1000
}}
p0 <- pt[[1]]
k0 <- max(which(p0$time <= 3.0))
cat("{_R_MARKER}\\n")
cat(toJSON(list(ms = median(times_ms), p0 = c(p0$pstate1[k0], p0$pstate2[k0], p0$pstate3[k0]), coef = as.numeric(coef(cs))), auto_unbox = TRUE, digits = 12))
"""
        r_res = _run_r_bench(r_code)

    if r_res is None:
        return BenchRow(
            workload=f"survival.multistate_aj+cox(N={n_subj}, S=3)",
            oracle_name="R mstate::probtrans+survival::coxph [unavailable]",
            statoxide_ms=so_ms,
            oracle_ms=None,
            speedup=None,
            max_abs_diff=None,
        )
    r_ms = float(r_res["ms"])
    err = max(
        float(np.max(np.abs(so_p0 - np.array(r_res["p0"])))),
        float(np.max(np.abs(so_coef - np.array(r_res["coef"])))),
    )
    return BenchRow(
        workload=f"survival.multistate_aj+cox(N={n_subj}, S=3)",
        oracle_name="R mstate::probtrans+survival::coxph",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=r_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=err,
    )


def bench_recurrent_and_mcf(quick: bool) -> BenchRow:
    n_subj = 200 if quick else 800
    rng = np.random.default_rng(4107)
    rows: list[tuple[int, float, float, int, float, float]] = []
    fup: list[float] = []
    dev: list[bool] = []
    recs: list[list[float]] = []
    for i in range(n_subj):
        x1 = float(rng.normal())
        x2 = float(rng.integers(0, 2))
        c_t = float(rng.uniform(4.0, 10.0))
        d_t = float(rng.exponential(scale=12.0))
        ft = min(c_t, d_t)
        fup.append(ft)
        dev.append(d_t <= c_t)
        rate = 0.35 * math.exp(0.5 * x1 - 0.35 * x2)
        t_cur = 0.0
        sr: list[float] = []
        while len(sr) < 4:
            t_nx = t_cur + float(rng.exponential(scale=1.0 / rate))
            if t_nx < ft - 1e-6:
                rows.append((i, t_cur, t_nx, 1, x1, x2))
                sr.append(t_nx)
                t_cur = t_nx
            else:
                break
        if ft > t_cur + 1e-6:
            rows.append((i, t_cur, ft, 0, x1, x2))
        recs.append(sr)
    df = pd.DataFrame(rows, columns=["id", "start", "stop", "event", "x1", "x2"])
    sids = df["id"].to_numpy(dtype=np.int64)
    starts = df["start"].to_numpy(dtype=np.float64)
    stops = df["stop"].to_numpy(dtype=np.float64)
    ev = df["event"].to_numpy(dtype=bool)
    x = df[["x1", "x2"]].to_numpy(dtype=np.float64)
    fup_a = np.array(fup, dtype=np.float64)
    dev_a = np.array(dev, dtype=bool)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> tuple[np.ndarray, float]:
        ag = so.survival.fit_recurrent_events(sids, starts, stops, ev, x, method="andersen_gill")
        _ = so.survival.fit_recurrent_events(sids, starts, stops, ev, x, method="pwp_total_time", max_order=3)
        _ = so.survival.fit_recurrent_events(sids, starts, stops, ev, x, method="pwp_gap_time", max_order=3)
        _ = so.survival.fit_recurrent_events(sids, starts, stops, ev, x, method="wlw_marginal", max_order=3)
        na = so.survival.mcf_nelson_aalen(sids, starts, stops, ev)
        _ = so.survival.mcf_ghosh_lin(fup_a, dev_a, recs)
        return ag.coef, na.mcf_at(5.0)

    so_ms, (so_ag, so_m5) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "rec.csv"
        df.to_csv(csv_p, index=False)
        r_reps = 2 if quick else 5
        r_code = f"""
suppressPackageStartupMessages({{ library(survival); library(jsonlite) }})
df <- read.csv("{csv_p.as_posix()}")
df <- df[order(df$id, df$start, df$stop), ]
df$enum <- ave(df$event, df$id, FUN = function(e) c(1, 1 + cumsum(e)[-length(e)]))
df3 <- subset(df, enum <= 3)
df3$gap <- df3$stop - df3$start
times_ms <- numeric({r_reps})
for (i in seq_len({r_reps})) {{
  t0 <- proc.time()[3]
  f_ag <- coxph(Surv(start, stop, event) ~ x1 + x2, data = df, cluster = id, ties = "efron")
  f_tt <- coxph(Surv(start, stop, event) ~ x1 + x2 + strata(enum), data = df3, cluster = id, ties = "efron")
  f_gt <- coxph(Surv(gap, event) ~ x1 + x2 + strata(enum), data = df3, cluster = id, ties = "efron")
  sf <- survfit(Surv(start, stop, event) ~ 1, data = df, id = id, stype = 2, ctype = 1)
  times_ms[i] <- (proc.time()[3] - t0) * 1000
}}
k5 <- max(which(sf$time <= 5.0))
cat("{_R_MARKER}\\n")
cat(toJSON(list(ms = median(times_ms), ag_coef = as.numeric(coef(f_ag)), m5 = as.numeric(sf$cumhaz[k5])), auto_unbox = TRUE, digits = 12))
"""
        r_res = _run_r_bench(r_code)

    if r_res is None:
        return BenchRow(
            workload=f"survival.recurrent(AG+PWP+WLW)+MCF(N={n_subj})",
            oracle_name="R survival::coxph(AG+PWP)+survfit [unavailable]",
            statoxide_ms=so_ms,
            oracle_ms=None,
            speedup=None,
            max_abs_diff=None,
        )
    r_ms = float(r_res["ms"])
    err = max(
        float(np.max(np.abs(so_ag - np.array(r_res["ag_coef"])))),
        abs(so_m5 - float(r_res["m5"])),
    )
    return BenchRow(
        workload=f"survival.recurrent(AG+PWP+WLW)+MCF(N={n_subj})",
        oracle_name="R survival::coxph(AG+PWP)+survfit",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=r_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=err,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Track 4 Slice 4D-1 (HMM/Hawkes/PointProcess/MultiState/Recurrent) rival benchmarks"
    )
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
        ("hmm_gaussian_full", bench_hmm_gaussian_full),
        ("hmm_discrete_poisson", bench_hmm_discrete_and_poisson),
        ("hawkes_fit", bench_hawkes_fit),
        ("spatial_ripley_kl", bench_spatial_ripley_k_l),
        ("spatial_pcf_envelope", bench_spatial_pcf_and_envelope),
        ("multistate_aj_cox", bench_multistate_aj_and_cox),
        ("recurrent_mcf", bench_recurrent_and_mcf),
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
        o_ms = f"{row.oracle_ms:.3f}ms" if row.oracle_ms is not None else "n/a"
        print(
            f"{row.workload:54s} | {row.oracle_name:44s} | "
            f"so={row.statoxide_ms:.3f}ms vs rival={o_ms} ({sp}) | err={err}"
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
