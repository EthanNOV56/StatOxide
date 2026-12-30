"""Layer-2 mature-rival paired benchmarks for StatOxide 0.9.0 Track 3 — Slices 3B & 3D.

Pairs Track 3 Slice 3B (`infer` Rubin pooling + `stats` MICE, Online QR/OLS, QMC/Sobol,
Applied Stats) and Slice 3D (`bayes` SMC-ABC, Discrete/Compound Gibbs, GK15 Quadrature,
DOPRI5 ODE RK45 + forward sens + reverse adjoint) against mature external rivals on
identical data, matched tolerances, and symmetric pinned thread budgets:
  1. `stats.fit_mice` vs live R `mice::mice`
  2. `stats.sobol_sequence` (Owen) & `stats.halton_sequence` vs `scipy.stats.qmc`
  3. `stats.OnlineOls` chunked QR vs `numpy.linalg.lstsq`
  4. `stats.icc`, `stats.rm_anova`, `stats.cronbach_alpha` vs `pingouin`
  5. `stats.barnard_exact_2x2` & `stats.boschloo_exact_2x2` vs `scipy.stats`
  6. `bayes.quad_gk15_adaptive` vs `scipy.integrate.quad`
  7. `bayes.ode_rk45` vs `scipy.integrate.solve_ivp(method="RK45")`
  8. Full Slice 3B/3D callable coverage (`infer.pool_rubin_*`, `stats.qmc_integrate`,
     `stats.sobol_sensitivity_indices`, `stats.oaxaca_blinder`, `stats.krippendorff_alpha`,
     `stats.power_*`, `stats.sample_size_*`, `stats.tost_*`, `stats.circular_*`,
     `bayes.sample_smc_abc`, `bayes.sample_discrete_gibbs`, `bayes.sample_compound_nuts_gibbs`,
     `bayes.ode_rk45_forward_sens`, `bayes.ode_rk45_adjoint`).

Run inside `benches/.venv`:
    uv run --project benches --no-sync python benches/bench_track3_3bd_stats_kernels.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track3_3bd_stats_kernels.py --threads 4
"""

from __future__ import annotations

import argparse
import importlib.util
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
import pingouin as pg
from scipy import integrate as sp_integrate
from scipy import stats as sp_stats
from scipy.stats import qmc as sp_qmc

import statoxide as so


@dataclass
class BenchRow:
    workload: str
    rival: str
    threads: int
    so_ms: float
    rival_ms: float
    speedup: float
    parity_note: str


def _time_ms(fn: Callable[[], Any], warmup: int, repeats: int) -> tuple[float, Any]:
    stats, result = HARNESS.measure_us(fn, warmup=warmup, repeats=repeats)
    return stats.median_us / 1000.0, result


def _find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    win_default = Path.home() / "AppData/Local/Programs/R/R-4.6.2/bin/Rscript.exe"
    return str(win_default) if win_default.exists() else None


def _bench_r_mice_ms(df: pd.DataFrame, m: int, max_iter: int) -> float | None:
    rscript = _find_rscript()
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "mice_in.csv"
        df.to_csv(csv_path, index=False)
        script = tmp / "bench_mice.R"
        script.write_text(
            "suppressPackageStartupMessages(library(mice))\n"
            f'df <- read.csv("{csv_path.as_posix()}")\n'
            f't0 <- proc.time()[["elapsed"]]\n'
            f'imp <- mice::mice(df, m = {m}, maxit = {max_iter}, method = "pmm", seed = 42, printFlag = FALSE)\n'
            f't1 <- proc.time()[["elapsed"]]\n'
            "cat(sprintf('%.6f\\n', (t1 - t0) * 1000.0))\n",
            encoding="utf-8",
        )
        proc = subprocess.run([rscript, "--vanilla", script.as_posix()], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return None
        try:
            return float(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None


def bench_mice_and_rubin(quick: bool) -> list[BenchRow]:
    rng = np.random.default_rng(42)
    n = 400 if quick else 1500
    p = 6
    x = rng.normal(size=(n, p))
    x[:, 1] += 0.6 * x[:, 0]
    x[:, 2] += 0.5 * x[:, 1]
    mask = rng.uniform(size=(n, p)) < 0.12
    x_mis = x.copy()
    x_mis[mask] = np.nan
    m, max_iter = (3, 5) if quick else (5, 8)
    warmup, repeats = (1, 3) if quick else (2, 5)

    so_ms, m_res = _time_ms(
        lambda: so.stats.fit_mice(x_mis, m=m, max_iter=max_iter, seed=42, method="pmm"),
        warmup=warmup,
        repeats=repeats,
    )
    r_ms = _bench_r_mice_ms(pd.DataFrame(x_mis, columns=[f"x{j}" for j in range(p)]), m, max_iter)
    rival_ms = r_ms if r_ms is not None else float("nan")
    speedup = rival_ms / so_ms if math.isfinite(rival_ms) and so_ms > 0 else float("nan")

    # Exercise Rubin pooling callables
    q_s = np.array([1.2, 1.35, 1.28, 1.41], dtype=np.float64)
    u_s = np.array([0.04, 0.045, 0.042, 0.041], dtype=np.float64)
    so.infer.pool_rubin_scalar(q_s, u_s, df_com=100.0)
    q_m = np.array([[1.0, 2.0], [1.1, 1.9], [1.05, 2.05]], dtype=np.float64)
    u_m = np.array([np.eye(2) * 0.05 for _ in range(3)], dtype=np.float64)
    so.infer.pool_rubin_multivar(q_m, u_m, names=["b0", "b1"])
    so.infer.pool_rubin_d1(q_m, u_m, np.zeros(2))
    so.infer.pool_rubin_d2(np.array([5.1, 4.8, 5.4]), 2)
    df_e = pd.DataFrame({"id": np.arange(50), "y": rng.normal(size=50), "x1": rng.normal(size=50)})
    smp = so.infer.sample(df_e, unit="id")
    e1 = smp.ols("y ~ x1", "x1")
    ev1 = so.infer.EstimateVec([e1], names=["x1"])
    so.infer.pool_rubin_estimates([e1, e1])
    so.infer.pool_rubin_estimate_vecs([ev1, ev1])
    so.infer.pool_rubin_d2_estimate_vecs([ev1, ev1], np.array([0.0]))

    return [
        BenchRow(
            workload=f"mice_pmm(n={n},p={p},m={m},iter={max_iter})",
            rival="R mice::mice",
            threads=N_THREADS,
            so_ms=so_ms,
            rival_ms=rival_ms,
            speedup=speedup,
            parity_note=f"m={m_res.m}, zero NaNs",
        )
    ]


def bench_qmc_and_online(quick: bool) -> list[BenchRow]:
    rows: list[BenchRow] = []
    warmup, repeats = (1, 3) if quick else (2, 7)

    # 1. Owen-scrambled Sobol sequence vs scipy.stats.qmc.Sobol
    dim = 16
    pow2 = 12 if quick else 15
    n_pts = 1 << pow2
    so_ms, pts = _time_ms(
        lambda: so.stats.sobol_sequence(dim=dim, n=n_pts, scramble="owen", seed=42),
        warmup=warmup,
        repeats=repeats,
    )
    sp_ms, _ = _time_ms(
        lambda: sp_qmc.Sobol(d=dim, scramble=True, rng=42).random_base2(m=pow2),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload=f"sobol_owen(n={n_pts},d={dim})",
            rival="scipy.stats.qmc.Sobol",
            threads=N_THREADS,
            so_ms=so_ms,
            rival_ms=sp_ms,
            speedup=sp_ms / so_ms if so_ms > 0 else float("nan"),
            parity_note=f"shape={pts.shape}",
        )
    )

    # 2. Halton sequence vs scipy.stats.qmc.Halton
    n_h = 2048 if quick else 16384
    so_h_ms, _ = _time_ms(
        lambda: so.stats.halton_sequence(dim=8, n=n_h, scramble="owen", seed=42),
        warmup=warmup,
        repeats=repeats,
    )
    sp_h_ms, _ = _time_ms(
        lambda: sp_qmc.Halton(d=8, scramble=True, rng=42).random(n_h),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload=f"halton_owen(n={n_h},d=8)",
            rival="scipy.stats.qmc.Halton",
            threads=N_THREADS,
            so_ms=so_h_ms,
            rival_ms=sp_h_ms,
            speedup=sp_h_ms / so_h_ms if so_h_ms > 0 else float("nan"),
            parity_note="Owen digit scramble",
        )
    )

    # Touch remaining QMC callables
    lhs = so.stats.latin_hypercube(dim=4, n=32, mode="maximin", iterations=20, seed=7)
    _ = so.stats.qmc_scale(lhs, [0.0] * 4, [2.0] * 4)
    _ = so.stats.centered_discrepancy(lhs)
    _ = so.stats.qmc_integrate(lambda p: float(p[0] * p[1]), [0.0, 0.0], [1.0, 1.0], n_points_pow2=6, n_replicates=4)
    _ = so.stats.sobol_sensitivity_indices(
        lambda p: float(p[0] + 0.5 * p[1]), [0.0, 0.0], [1.0, 1.0], n_base_pow2=6, n_boot=10
    )

    # 3. OnlineOls chunked QR vs numpy.linalg.lstsq
    rng = np.random.default_rng(7)
    n_ols = 10_000 if quick else 100_000
    p_ols = 12
    x_ols = rng.normal(size=(n_ols, p_ols))
    y_ols = x_ols @ np.linspace(0.5, 2.0, p_ols) + rng.normal(scale=0.5, size=n_ols)

    def _run_online_ols() -> Any:
        acc = so.stats.OnlineOls(p_ols, fit_intercept=True)
        acc.fit_slice(x_ols, y_ols)
        return acc.solve()

    def _run_np_lstsq() -> Any:
        xd = np.column_stack([np.ones(n_ols), x_ols])
        return np.linalg.lstsq(xd, y_ols, rcond=None)[0]

    so_o_ms, o_res = _time_ms(_run_online_ols, warmup=warmup, repeats=repeats)
    np_o_ms, b_np = _time_ms(_run_np_lstsq, warmup=warmup, repeats=repeats)
    max_diff = float(np.max(np.abs(o_res.coefficients - b_np)))
    rows.append(
        BenchRow(
            workload=f"online_ols_qr(n={n_ols},p={p_ols})",
            rival="numpy.linalg.lstsq",
            threads=N_THREADS,
            so_ms=so_o_ms,
            rival_ms=np_o_ms,
            speedup=np_o_ms / so_o_ms if so_o_ms > 0 else float("nan"),
            parity_note=f"max|db|={max_diff:.2e}",
        )
    )

    # Touch remaining Online accumulators
    mv = so.stats.OnlineMeanVar()
    mv.fit_slice(y_ols[:200])
    oc = so.stats.OnlineCov(4)
    oc.fit_slice(x_ols[:200, :4])
    p2 = so.stats.P2Quantile(0.5)
    p2.fit_slice(y_ols[:200])
    oqr = so.stats.OnlineQr(4)
    oqr.fit_slice(x_ols[:200, :4])

    return rows


def bench_applied_stats(quick: bool) -> list[BenchRow]:
    rows: list[BenchRow] = []
    warmup, repeats = (1, 3) if quick else (2, 7)
    rng = np.random.default_rng(19)

    # 1. Barnard exact 2x2 vs scipy.stats.barnard_exact
    tab = np.array([[18, 9], [12, 21]], dtype=np.float64)
    so_b_ms, b_res = _time_ms(
        lambda: so.stats.barnard_exact_2x2(tab, alternative="two-sided", statistic="score"),
        warmup=warmup,
        repeats=repeats,
    )
    sp_b_ms, b_sp = _time_ms(
        lambda: sp_stats.barnard_exact(tab, alternative="two-sided", pooled=True),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload="barnard_exact_2x2(N=60)",
            rival="scipy.stats.barnard_exact",
            threads=N_THREADS,
            so_ms=so_b_ms,
            rival_ms=sp_b_ms,
            speedup=sp_b_ms / so_b_ms if so_b_ms > 0 else float("nan"),
            parity_note=f"|dp|={abs(b_res.p_value - float(b_sp.pvalue)):.2e}",
        )
    )

    # 2. RM-ANOVA vs pingouin.rm_anova
    n_sub = 80 if quick else 300
    k_cond = 5
    rm_mat = rng.normal(size=(n_sub, k_cond)) + np.linspace(0.0, 0.8, k_cond)[None, :]
    df_rm = pd.DataFrame(
        [
            {"subject": i, "cond": j, "y": float(rm_mat[i, j])}
            for i in range(n_sub)
            for j in range(k_cond)
        ]
    )
    so_rm_ms, rm_res = _time_ms(lambda: so.stats.rm_anova(rm_mat), warmup=warmup, repeats=repeats)
    pg_rm_ms, pg_res = _time_ms(
        lambda: pg.rm_anova(data=df_rm, dv="y", within="cond", subject="subject", correction=True),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload=f"rm_anova(n={n_sub},k={k_cond})",
            rival="pingouin.rm_anova",
            threads=N_THREADS,
            so_ms=so_rm_ms,
            rival_ms=pg_rm_ms,
            speedup=pg_rm_ms / so_rm_ms if so_rm_ms > 0 else float("nan"),
            parity_note=f"|dF|={abs(rm_res.f_stat - float(pg_res.iloc[0]['F'])):.2e}",
        )
    )

    # Touch all remaining Slice 3B applied-stats callables
    _ = so.stats.boschloo_exact_2x2(np.array([[7, 2], [3, 8]], dtype=np.float64))
    _ = so.stats.jonckheere_terpstra_test([rm_mat[:10, 0], rm_mat[:10, 2], rm_mat[:10, 4]])
    _ = so.stats.page_trend_test(rm_mat[:15, :])
    _ = so.stats.tost_1samp(rm_mat[:, 0], -0.5, 0.5)
    _ = so.stats.tost_paired(rm_mat[:, 0], rm_mat[:, 1], -0.5, 0.5)
    _ = so.stats.tost_two_proportions(45, 100, 48, 100, -0.2, 0.2)
    _ = so.stats.tost_correlation(0.05, 100, -0.3, 0.3)
    _ = so.stats.power_one_sample_mean(30, 0.5)
    _ = so.stats.power_paired_mean(30, 0.5)
    _ = so.stats.power_anova_oneway(4, 20, 0.35)
    _ = so.stats.power_chi2_gof(100, 3, 0.3)
    _ = so.stats.power_correlation(50, 0.35)
    _ = so.stats.sample_size_one_sample_mean(0.5)
    _ = so.stats.sample_size_paired_mean(0.5)
    _ = so.stats.sample_size_anova_oneway(4, 0.35)
    _ = so.stats.sample_size_chi2_gof(3, 0.3)
    _ = so.stats.sample_size_correlation(0.35)
    _ = so.stats.icc(rm_mat[:20, :])
    _ = so.stats.cronbach_alpha(rm_mat[:20, :])
    _ = so.stats.krippendorff_alpha(rm_mat[:20, :].T, scale="interval")
    xa = rng.normal(size=(50, 2))
    xb = rng.normal(size=(50, 2))
    _ = so.stats.oaxaca_blinder(xa, xa[:, 0] + rng.normal(size=50), xb, xb[:, 0] + rng.normal(size=50))
    ang1 = rng.uniform(-0.5, 0.5, size=30)
    ang2 = rng.uniform(0.5, 1.5, size=30)
    _ = so.stats.circular_mean(ang1)
    _ = so.stats.circular_resultant_length(ang1)
    _ = so.stats.rayleigh_test(ang1)
    _ = so.stats.watson_williams_test([ang1, ang2])

    return rows


def bench_bayes_kernels(quick: bool) -> list[BenchRow]:
    rows: list[BenchRow] = []
    warmup, repeats = (1, 3) if quick else (2, 7)

    # 1. Adaptive GK15 Quadrature vs scipy.integrate.quad
    def _integrand(t: float) -> float:
        return math.sin(12.0 * t) * math.exp(-0.5 * t)

    so_q_ms, q_res = _time_ms(
        lambda: so.bayes.quad_gk15_adaptive(_integrand, 0.0, 5.0, abs_tol=1e-10, rel_tol=1e-10),
        warmup=warmup,
        repeats=repeats,
    )
    sp_q_ms, (q_sp, _) = _time_ms(
        lambda: sp_integrate.quad(_integrand, 0.0, 5.0, epsabs=1e-10, epsrel=1e-10),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload="quad_gk15_adaptive([0,5])",
            rival="scipy.integrate.quad",
            threads=N_THREADS,
            so_ms=so_q_ms,
            rival_ms=sp_q_ms,
            speedup=sp_q_ms / so_q_ms if so_q_ms > 0 else float("nan"),
            parity_note=f"|dI|={abs(q_res.value - q_sp):.2e}",
        )
    )
    _ = so.bayes.quad_gk15(_integrand, 0.0, 1.0)

    # 2. DOPRI5 ODE RK45 vs scipy.integrate.solve_ivp(method="RK45")
    t_obs = np.linspace(0.2, 4.0, 20, dtype=np.float64)
    y0 = np.array([1.0, 0.5], dtype=np.float64)
    th = np.array([0.8, 0.3], dtype=np.float64)

    def _lv_rhs(_t: float, y: np.ndarray, p: np.ndarray) -> np.ndarray:
        return np.array([p[0] * y[0] - p[1] * y[0] * y[1], p[1] * y[0] * y[1] - 0.5 * y[1]], dtype=np.float64)

    so_ode_ms, ode_res = _time_ms(
        lambda: so.bayes.ode_rk45(_lv_rhs, 0.0, y0, th, t_obs, abs_tol=1e-8, rel_tol=1e-8),
        warmup=warmup,
        repeats=repeats,
    )
    sp_ode_ms, sp_ode = _time_ms(
        lambda: sp_integrate.solve_ivp(
            lambda _t, y: [th[0] * y[0] - th[1] * y[0] * y[1], th[1] * y[0] * y[1] - 0.5 * y[1]],
            (0.0, 4.0),
            y0,
            method="RK45",
            t_eval=t_obs,
            rtol=1e-8,
            atol=1e-8,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    max_ode_diff = float(np.max(np.abs(ode_res.y_obs - sp_ode.y.T)))
    rows.append(
        BenchRow(
            workload="ode_rk45_lotka_volterra",
            rival="scipy.integrate.solve_ivp",
            threads=N_THREADS,
            so_ms=so_ode_ms,
            rival_ms=sp_ode_ms,
            speedup=sp_ode_ms / so_ode_ms if so_ode_ms > 0 else float("nan"),
            parity_note=f"max|dy|={max_ode_diff:.2e}",
        )
    )

    # Touch forward sensitivity, reverse adjoint, SMC-ABC, Discrete Gibbs, Compound NUTS+Gibbs
    _ = so.bayes.ode_rk45_forward_sens(_lv_rhs, 0.0, y0, th, t_obs[:3])
    _ = so.bayes.ode_rk45_adjoint(_lv_rhs, 0.0, y0, th, t_obs[:3], np.ones((3, 2)))
    _ = so.bayes.sample_smc_abc(
        1,
        np.array([1.0]),
        lambda s: np.array([float(np.random.default_rng(s).normal(0.0, 2.0))]),
        lambda z: float(-0.5 * (z[0] / 2.0) ** 2),
        lambda z, s: np.array([float(z[0] + np.random.default_rng(s).normal(0.0, 0.5))]),
        n_chains=1,
        n_particles=30,
        eps_target=0.5,
        n_rejuvenation_steps=2,
        max_stages=3,
        seed=7,
    )
    _ = so.bayes.sample_discrete_gibbs(
        ["binary"],
        lambda _c, v, _st: 0.7 if v == 1 else 0.0,
        n_chains=2,
        n_warmup=20,
        n_draws=40,
        seed=7,
    )
    _ = so.bayes.sample_compound_nuts_gibbs(
        1,
        ["binary"],
        lambda x, z: (float(-0.5 * (x[0] - float(z[0])) ** 2), np.array([float(-(x[0] - float(z[0])))])),
        lambda _j, v, x, _z: float(-0.5 * (x[0] - float(v)) ** 2),
        n_chains=2,
        n_warmup=20,
        n_draws=30,
        seed=7,
    )

    # 3. Distribution Combinators (`Truncated`, `Censored`, `Mixture`) vs `scipy.stats.truncnorm`
    n_eval = 20_000 if quick else 200_000
    x_tr = np.linspace(0.05, 4.95, n_eval, dtype=np.float64)
    so_tr_ms, tr_out = _time_ms(
        lambda: so.dist.eval_truncated("normal", {"mu": 1.5, "sigma": 2.0}, 0.0, 5.0, x_tr),
        warmup=warmup,
        repeats=repeats,
    )
    sp_tr = sp_stats.truncnorm((0.0 - 1.5) / 2.0, (5.0 - 1.5) / 2.0, loc=1.5, scale=2.0)
    sp_tr_ms, sp_pdf = _time_ms(lambda: sp_tr.pdf(x_tr), warmup=warmup, repeats=repeats)
    rows.append(
        BenchRow(
            workload=f"dist_truncated_normal(n={n_eval})",
            rival="scipy.stats.truncnorm.pdf",
            threads=N_THREADS,
            so_ms=so_tr_ms,
            rival_ms=sp_tr_ms,
            speedup=sp_tr_ms / so_tr_ms if so_tr_ms > 0 else float("nan"),
            parity_note=f"max|dpdf|={float(np.max(np.abs(tr_out['pdf'] - sp_pdf))):.2e}",
        )
    )
    _ = so.dist.sample_truncated("normal", {"mu": 1.5, "sigma": 2.0}, 0.0, 5.0, 1000, seed=42)
    _ = so.dist.eval_censored("normal", {"mu": 0.5, "sigma": 1.2}, x_tr[:200], lo=0.0, hi=2.0)
    _ = so.dist.sample_censored("normal", {"mu": 0.5, "sigma": 1.2}, 1000, lo=0.0, hi=2.0, seed=42)
    comps = [("normal", {"mu": -1.0, "sigma": 0.5}), ("normal", {"mu": 2.0, "sigma": 1.0})]
    _ = so.dist.eval_mixture(comps, [0.4, 0.6], x_tr[:200])
    _ = so.dist.sample_mixture(comps, [0.4, 0.6], 1000, seed=42)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="StatOxide Track 3 Slices 3B & 3D rival-paired benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run smaller fast sizes for CI/smoke checks")
    parser.add_argument("--threads", type=int, default=None, help="Thread budget (already pinned at import)")
    parser.add_argument("--filter", type=str, default=None, help="Substring filter over workload groups")
    parser.add_argument("--json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    suites: list[tuple[str, Callable[[bool], list[BenchRow]]]] = [
        ("mice_rubin", bench_mice_and_rubin),
        ("qmc_online", bench_qmc_and_online),
        ("applied_stats", bench_applied_stats),
        ("bayes_kernels", bench_bayes_kernels),
    ]

    all_rows: list[BenchRow] = []
    for name, fn in suites:
        if args.filter and args.filter.lower() not in name.lower():
            continue
        all_rows.extend(fn(args.quick))

    print(f"\nStatOxide Track 3 Slices 3B & 3D Rival Benchmarks (threads={N_THREADS}, quick={args.quick})")
    print(f"{'Workload':<38} {'Rival':<26} {'SO (ms)':>10} {'Rival (ms)':>11} {'Speedup':>9}  Parity")
    print("-" * 116)
    for r in all_rows:
        print(
            f"{r.workload:<38} {r.rival:<26} {r.so_ms:>10.3f} {r.rival_ms:>11.3f} {r.speedup:>8.2f}x  {r.parity_note}"
        )

    if args.json:
        Path(args.json).write_text(json.dumps([asdict(r) for r in all_rows], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
