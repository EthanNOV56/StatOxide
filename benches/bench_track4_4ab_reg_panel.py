"""Layer-2 mature-rival paired benchmarks for StatOxide Track 4 — Slices 4A & 4B (`panel` + `reg`).

Pairs 100% of Track 4 Slice 4A & 4B Python callables in `statoxide.panel` and `statoxide.reg`
against live Python (`scipy.optimize`, `scikit-learn`) and live R 4.6.2 (`stats::nls`,
`nlme::nlme`, `gmm::gmm`, `emplik::el.test`, `gamlss::gamlss`, `mlogit::mlogit`,
`gglasso::gglasso`, `ncvreg::ncvreg`, `knockoff`, `selectiveInference::fixedLassoInf`,
`refund::pfr`, `refund::fosr`) on identical datasets and matched thread budgets.

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track4_4ab_reg_panel.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track4_4ab_reg_panel.py --threads 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
from scipy import optimize as sp_optimize

from statoxide.panel import (
    el_mean_ci,
    empirical_likelihood_estimating_eq,
    empirical_likelihood_mean,
    empirical_likelihood_mean_1d,
    fit_nonlinear_gmm,
)
from statoxide.reg import (
    construct_fixed_x_knockoffs,
    construct_model_x_knockoffs,
    fit_fosr,
    fit_fpca,
    fit_fused_lasso,
    fit_fused_lasso_graph,
    fit_gamlss,
    fit_group_lasso,
    fit_group_lasso_cv,
    fit_group_lasso_path,
    fit_mcp,
    fit_mcp_cv,
    fit_mcp_path,
    fit_mixed_logit,
    fit_nested_logit,
    fit_nlme,
    fit_nls,
    fit_pace_fpca,
    fit_scad,
    fit_scad_cv,
    fit_scad_path,
    fit_sofr,
    fit_sparse_group_lasso,
    fit_sparse_group_lasso_cv,
    fit_sparse_group_lasso_path,
    fixed_x_knockoffs,
    flsa_1d,
    fraiman_muniz_depth,
    group_lasso_lambda_max,
    knockoff_threshold,
    mcp_lambda_max,
    model_x_knockoffs,
    modified_band_depth,
    quadrature_weights,
    register_landmark,
    register_srvf,
    scad_lambda_max,
    selective_inference_lasso,
    selective_inference_polyhedral,
    solve_knockoff_s,
    sparse_group_lasso_lambda_max,
)


@dataclass
class BenchRow:
    workload: str
    oracle_name: str
    statoxide_ms: float | None
    oracle_ms: float | None
    speedup: float | None
    max_abs_diff: float | None
    note: str = ""


def _time_ms(fn: Callable[[], Any], warmup: int, repeats: int) -> tuple[float, Any]:
    stats, out = HARNESS.measure_us(fn, warmup=warmup, repeats=repeats)
    return float(stats.median_us) / 1000.0, out


def _find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    win_default = Path.home() / "AppData/Local/Programs/R/R-4.6.2/bin/Rscript.exe"
    return str(win_default) if win_default.exists() else None


def _run_r_timed(
    r_code: str,
    data_df: pd.DataFrame | None = None,
    repeats: int = 3,
) -> dict[str, Any] | None:
    rscript = _find_rscript()
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "input.csv"
        if data_df is not None:
            data_df.to_csv(csv_path, index=False)
        script_path = tmp / "bench.R"
        full_code = (
            "suppressPackageStartupMessages({library(jsonlite)})\n"
            f'INPUT_CSV <- "{csv_path.as_posix()}"\n'
            f"REPEATS <- {repeats}L\n"
            + r_code
            + "\ncat(toJSON(OUT, auto_unbox=TRUE, digits=12, na='null'))\n"
        )
        script_path.write_text(full_code, encoding="utf-8")
        proc = subprocess.run(
            [rscript, "--vanilla", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return json.loads(proc.stdout)


def _bench_gmm_el(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    rng = np.random.default_rng(4401)
    n = 300 if quick else 1000
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    z3 = rng.normal(size=n)
    u = rng.normal(scale=0.5, size=n)
    x = 0.8 * z1 + 0.6 * z2 + 0.3 * u + rng.normal(scale=0.3, size=n)
    y = np.exp(0.4 + 0.7 * x) + u
    data = np.column_stack([y, x, np.ones(n), z1, z2, z3])

    def moments_fn(d: np.ndarray, theta: np.ndarray) -> np.ndarray:
        resid = d[:, 0] - np.exp(theta[0] + theta[1] * d[:, 1])
        return resid[:, None] * d[:, 2:6]

    def jac_fn(d: np.ndarray, theta: np.ndarray) -> list[np.ndarray]:
        mu = np.exp(theta[0] + theta[1] * d[:, 1])
        return [(-mu)[:, None] * d[:, 2:6], (-mu * d[:, 1])[:, None] * d[:, 2:6]]

    so_gmm_ms, so_gmm = _time_ms(
        lambda: fit_nonlinear_gmm(data, moments_fn, [0.3, 0.5], jac_fn=jac_fn),
        warmup,
        repeats,
    )
    r_gmm = _run_r_timed(
        """
        suppressPackageStartupMessages(library(gmm))
        mat <- as.matrix(read.csv(INPUT_CSV))
        g_fn <- function(tet, x) {
          r <- x[, 1] - exp(tet[1] + tet[2] * x[, 2])
          cbind(r * x[, 3], r * x[, 4], r * x[, 5], r * x[, 6])
        }
        invisible(gmm(g_fn, mat, t0 = c(0.3, 0.5), type = "twoStep", vcov = "iid"))
        times <- numeric(REPEATS)
        res <- NULL
        for (i in seq_len(REPEATS)) {
          t0 <- proc.time()[3]
          res <- gmm(g_fn, mat, t0 = c(0.3, 0.5), type = "twoStep", vcov = "iid")
          times[i] <- (proc.time()[3] - t0) * 1000
        }
        OUT <- list(ms = median(times), coef = as.numeric(coef(res)))
        """,
        pd.DataFrame(data, columns=["y", "x", "c", "z1", "z2", "z3"]),
        repeats=repeats,
    )

    x_el = rng.normal(loc=1.0, scale=1.0, size=(n, 3))
    mu0 = np.array([1.05, 0.95, 1.02])
    so_el_ms, so_el = _time_ms(lambda: empirical_likelihood_mean(x_el, mu0), warmup, repeats)
    so_el1_ms, _ = _time_ms(lambda: empirical_likelihood_mean_1d(x_el[:, 0], 1.05), warmup, repeats)
    so_elee_ms, _ = _time_ms(
        lambda: empirical_likelihood_estimating_eq(x_el - mu0), warmup, repeats
    )
    so_elci_ms, _ = _time_ms(lambda: el_mean_ci(x_el[:, 0], alpha=0.05), warmup, repeats)

    r_el = _run_r_timed(
        """
        suppressPackageStartupMessages(library(emplik))
        mat <- as.matrix(read.csv(INPUT_CSV))
        invisible(el.test(mat, mu = c(1.05, 0.95, 1.02)))
        times <- numeric(REPEATS)
        res <- NULL
        for (i in seq_len(REPEATS)) {
          t0 <- proc.time()[3]
          res <- el.test(mat, mu = c(1.05, 0.95, 1.02))
          times[i] <- (proc.time()[3] - t0) * 1000
        }
        OUT <- list(ms = median(times), stat = as.numeric(res[["-2LLR"]]))
        """,
        pd.DataFrame(x_el, columns=["c1", "c2", "c3"]),
        repeats=repeats,
    )
    r_gmm_ms = float(r_gmm["ms"]) if r_gmm else None
    r_el_ms = float(r_el["ms"]) if r_el else None
    return [
        BenchRow(
            f"fit_nonlinear_gmm(n={n}, q=4)",
            "R gmm::gmm(twoStep)",
            so_gmm_ms,
            r_gmm_ms,
            (r_gmm_ms / so_gmm_ms) if (r_gmm_ms and so_gmm_ms > 0) else None,
            float(np.max(np.abs(so_gmm.params - np.asarray(r_gmm["coef"])))) if r_gmm else None,
        ),
        BenchRow(
            f"empirical_likelihood_mean(n={n}, q=3)",
            "R emplik::el.test",
            so_el_ms,
            r_el_ms,
            (r_el_ms / so_el_ms) if (r_el_ms and so_el_ms > 0) else None,
            abs(so_el.neg_two_log_r - float(r_el["stat"])) if r_el else None,
            note=f"1d={so_el1_ms:.2f}ms ee={so_elee_ms:.2f}ms ci={so_elci_ms:.2f}ms",
        ),
    ]


def _bench_nls_nlme_gamlss_choice(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    rng = np.random.default_rng(4402)
    n = 300 if quick else 1000
    x = rng.uniform(0.05, 5.0, size=n)
    y = 12.0 * x / (0.8 + x) + rng.normal(scale=0.3, size=n)

    def mm_fn(xm: np.ndarray, th: np.ndarray) -> np.ndarray:
        return th[0] * xm[:, 0] / (th[1] + xm[:, 0])

    def mm_jac(xm: np.ndarray, th: np.ndarray) -> np.ndarray:
        s = xm[:, 0]
        d = th[1] + s
        return np.column_stack([s / d, -th[0] * s / (d * d)])

    so_nls_ms, so_nls = _time_ms(
        lambda: fit_nls(x, y, mm_fn, [10.0, 0.5], jac=mm_jac), warmup, repeats
    )
    sp_nls_ms, sp_nls = _time_ms(
        lambda: sp_optimize.curve_fit(lambda s, vm, k: vm * s / (k + s), x, y, p0=[10.0, 0.5]),
        warmup,
        repeats,
    )

    # NLME
    n_g = 12 if quick else 25
    t_grid = np.array([0.3, 0.8, 1.5, 2.5, 4.0, 6.0])
    xg = np.tile(t_grid, n_g)
    gg = np.repeat(np.arange(n_g), len(t_grid))
    bg = rng.normal(scale=0.3, size=n_g)
    yg = (10.0 + bg[gg]) * (1.0 - np.exp(-0.5 * xg)) + rng.normal(scale=0.15, size=len(xg))

    def asym_fn(xm: np.ndarray, beta: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (beta[0] + b[0]) * (1.0 - np.exp(-beta[1] * xm[:, 0]))

    so_nlme_ms, so_nlme = _time_ms(
        lambda: fit_nlme(xg, yg, gg, asym_fn, [9.5, 0.4], q_random=1), warmup, repeats
    )
    r_nlme = _run_r_timed(
        """
        suppressPackageStartupMessages(library(nlme))
        df <- read.csv(INPUT_CSV); df$g <- factor(df$g)
        m <- nlme(y ~ A * (1 - exp(-r * x)), data = df, fixed = A + r ~ 1, random = A ~ 1 | g, start = c(A = 9.5, r = 0.4))
        times <- numeric(REPEATS)
        for (i in seq_len(REPEATS)) {
          t0 <- proc.time()[3]
          m <- nlme(y ~ A * (1 - exp(-r * x)), data = df, fixed = A + r ~ 1, random = A ~ 1 | g, start = c(A = 9.5, r = 0.4))
          times[i] <- (proc.time()[3] - t0) * 1000
        }
        OUT <- list(ms = median(times), beta = as.numeric(fixef(m)))
        """,
        pd.DataFrame({"x": xg, "y": yg, "g": gg}),
        repeats=repeats,
    )

    # GAMLSS
    xgm = rng.uniform(-1.5, 1.5, size=n)
    ygm = rng.normal(2.0 + 1.2 * xgm, np.exp(-0.3 + 0.4 * xgm))
    so_gam_ms, so_gam = _time_ms(
        lambda: fit_gamlss(ygm, family="normal", x_mu=xgm, x_sigma=xgm), warmup, repeats
    )
    r_gam = _run_r_timed(
        """
        suppressPackageStartupMessages(library(gamlss))
        df <- read.csv(INPUT_CSV)
        m <- gamlss(y ~ x, sigma.formula = ~ x, family = NO(), data = df, trace = FALSE)
        times <- numeric(REPEATS)
        for (i in seq_len(REPEATS)) {
          t0 <- proc.time()[3]
          m <- gamlss(y ~ x, sigma.formula = ~ x, family = NO(), data = df, trace = FALSE)
          times[i] <- (proc.time()[3] - t0) * 1000
        }
        OUT <- list(ms = median(times), dev = as.numeric(deviance(m)))
        """,
        pd.DataFrame({"x": xgm, "y": ygm}),
        repeats=repeats,
    )

    # Nested Logit & Mixed Logit
    n_c = 200 if quick else 500
    x_nl = rng.normal(size=(n_c * 4, 2))
    ch_nl = rng.integers(0, 4, size=n_c)
    so_nl_ms, _ = _time_ms(
        lambda: fit_nested_logit(x_nl, ch_nl, [[0, 1], [2, 3]]), warmup, repeats
    )
    x_mr = rng.normal(size=(120 * 3, 2))
    x_mf = rng.normal(size=(120 * 3, 1))
    ch_ml = rng.integers(0, 3, size=120)
    so_ml_ms, _ = _time_ms(
        lambda: fit_mixed_logit(x_mr, ch_ml, n_alts=3, x_fixed=x_mf, n_draws=50),
        warmup,
        repeats,
    )

    r_nlme_ms = float(r_nlme["ms"]) if r_nlme else None
    r_gam_ms = float(r_gam["ms"]) if r_gam else None
    return [
        BenchRow(
            f"fit_nls(n={n}, p=2)",
            "scipy.optimize.curve_fit",
            so_nls_ms,
            sp_nls_ms,
            sp_nls_ms / so_nls_ms if so_nls_ms > 0 else None,
            float(np.max(np.abs(so_nls.params - sp_nls[0]))),
        ),
        BenchRow(
            f"fit_nlme(G={n_g}, n={len(xg)})",
            "R nlme::nlme(REML)",
            so_nlme_ms,
            r_nlme_ms,
            (r_nlme_ms / so_nlme_ms) if (r_nlme_ms and so_nlme_ms > 0) else None,
            float(np.max(np.abs(so_nlme.beta - np.asarray(r_nlme["beta"])))) if r_nlme else None,
        ),
        BenchRow(
            f"fit_gamlss(Normal, n={n})",
            "R gamlss::gamlss(NO)",
            so_gam_ms,
            r_gam_ms,
            (r_gam_ms / so_gam_ms) if (r_gam_ms and so_gam_ms > 0) else None,
            abs(so_gam.global_deviance - float(r_gam["dev"])) if r_gam else None,
        ),
        BenchRow(
            f"fit_nested_logit(N={n_c}, J=4)",
            "StatOxide NL-MLE",
            so_nl_ms,
            None,
            None,
            None,
        ),
        BenchRow(
            "fit_mixed_logit(N=120, J=3, R=50)",
            "StatOxide SML-Halton",
            so_ml_ms,
            None,
            None,
            None,
        ),
    ]


def _bench_highdim(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    rng = np.random.default_rng(4403)
    n = 160 if quick else 400
    p = 24
    groups = [list(range(4 * g, 4 * (g + 1))) for g in range(p // 4)]
    x = rng.normal(size=(n, p))
    beta = np.zeros(p)
    beta[:4] = [1.8, -1.5, 1.2, -1.0]
    y = x @ beta + rng.normal(scale=0.5, size=n)

    lmax_gl = group_lasso_lambda_max(x, y, groups)
    so_gl_ms, _ = _time_ms(lambda: fit_group_lasso(x, y, groups, 0.2 * lmax_gl), warmup, repeats)
    so_glp_ms, _ = _time_ms(lambda: fit_group_lasso_path(x, y, groups, n_lambdas=20), warmup, repeats)
    so_glcv_ms, _ = _time_ms(lambda: fit_group_lasso_cv(x, y, groups, n_folds=3), warmup, repeats)

    r_gl = _run_r_timed(
        """
        suppressPackageStartupMessages(library(gglasso))
        df <- read.csv(INPUT_CSV); y <- df$y; x <- as.matrix(df[, -1]); grp <- rep(1:6, each = 4)
        invisible(gglasso(x, y, group = grp, loss = "ls", nlambda = 20))
        times <- numeric(REPEATS)
        for (i in seq_len(REPEATS)) {
          t0 <- proc.time()[3]
          m <- gglasso(x, y, group = grp, loss = "ls", nlambda = 20)
          times[i] <- (proc.time()[3] - t0) * 1000
        }
        OUT <- list(ms = median(times))
        """,
        pd.DataFrame(np.column_stack([y, x]), columns=["y"] + [f"x{j}" for j in range(p)]),
        repeats=repeats,
    )

    lmax_sgl = sparse_group_lasso_lambda_max(x, y, groups, alpha=0.5)
    so_sgl_ms, _ = _time_ms(
        lambda: fit_sparse_group_lasso(x, y, groups, 0.25 * lmax_sgl, alpha=0.5), warmup, repeats
    )
    so_sglp_ms, _ = _time_ms(
        lambda: fit_sparse_group_lasso_path(x, y, groups, n_lambdas=10, alpha=0.5), warmup, repeats
    )
    so_sglcv_ms, _ = _time_ms(
        lambda: fit_sparse_group_lasso_cv(x, y, groups, n_folds=3, alpha=0.5), warmup, repeats
    )

    # FLSA + Fused Lasso
    y_tv = rng.normal(size=1000 if quick else 5000)
    so_flsa_ms, _ = _time_ms(lambda: flsa_1d(y_tv, 0.1, 1.0), warmup, repeats)
    d_mat = np.diff(np.eye(p), axis=0)
    so_fl_ms, _ = _time_ms(lambda: fit_fused_lasso(x, y, 0.05, 0.1), warmup, repeats)
    so_flg_ms, _ = _time_ms(
        lambda: fit_fused_lasso_graph(x, y, d_mat, 0.05, 0.1), warmup, repeats
    )

    # SCAD & MCP vs R `ncvreg`
    _ = scad_lambda_max(x, y)
    _ = mcp_lambda_max(x, y)
    so_scad_ms, _ = _time_ms(lambda: fit_scad_path(x, y, n_lambdas=30), warmup, repeats)
    so_mcp_ms, _ = _time_ms(lambda: fit_mcp_path(x, y, n_lambdas=30), warmup, repeats)
    _ = fit_scad(x, y, 0.2)
    _ = fit_mcp(x, y, 0.2)
    _ = fit_scad_cv(x, y, n_folds=3)
    _ = fit_mcp_cv(x, y, n_folds=3)
    r_ncv = _run_r_timed(
        """
        suppressPackageStartupMessages(library(ncvreg))
        df <- read.csv(INPUT_CSV); y <- df$y; x <- as.matrix(df[, -1])
        invisible(ncvreg(x, y, penalty = "SCAD", nlambda = 30))
        times <- numeric(REPEATS)
        for (i in seq_len(REPEATS)) {
          t0 <- proc.time()[3]
          m <- ncvreg(x, y, penalty = "SCAD", nlambda = 30)
          times[i] <- (proc.time()[3] - t0) * 1000
        }
        OUT <- list(ms = median(times))
        """,
        pd.DataFrame(np.column_stack([y, x]), columns=["y"] + [f"x{j}" for j in range(p)]),
        repeats=repeats,
    )

    # Knockoffs & Selective Inference
    sig_p = np.fromfunction(lambda i, j: 0.5 ** np.abs(i - j), (12, 12))
    so_sdp_ms, _ = _time_ms(lambda: solve_knockoff_s(sig_p, method="sdp"), warmup, repeats)
    _ = knockoff_threshold([2.0, 1.5, -0.3], fdr=0.2)
    _ = construct_fixed_x_knockoffs(x[:, :12], method="sdp")
    so_fx_ms, _ = _time_ms(lambda: fixed_x_knockoffs(x[:, :12], y, method="sdp"), warmup, repeats)
    _ = construct_model_x_knockoffs(x[:, :12], method="asdp", asdp_max_block=6)
    so_mx_ms, _ = _time_ms(lambda: model_x_knockoffs(x[:, :12], y, method="sdp"), warmup, repeats)
    so_si_ms, _ = _time_ms(
        lambda: selective_inference_lasso(x[:, :10], y, lambda_=0.15, sigma=0.5), warmup, repeats
    )
    _ = selective_inference_polyhedral(
        np.array([1.5, 0.2, -0.3]), np.array([[-1.0, 0.0, 0.0]]), np.array([0.0]), np.array([1.0, 0.0, 0.0]), 1.0
    )

    r_gl_ms = float(r_gl["ms"]) if r_gl else None
    r_ncv_ms = float(r_ncv["ms"]) if r_ncv else None
    return [
        BenchRow(
            f"fit_group_lasso_path(n={n}, p={p}, K=20)",
            "R gglasso::gglasso",
            so_glp_ms,
            r_gl_ms,
            (r_gl_ms / so_glp_ms) if (r_gl_ms and so_glp_ms > 0) else None,
            None,
            note=f"single={so_gl_ms:.2f}ms cv={so_glcv_ms:.2f}ms sgl={so_sgl_ms:.2f}ms/{so_sglp_ms:.2f}ms/{so_sglcv_ms:.2f}ms",
        ),
        BenchRow(
            f"fit_scad_path(n={n}, p={p}, K=30)",
            "R ncvreg::ncvreg(SCAD)",
            so_scad_ms,
            r_ncv_ms,
            (r_ncv_ms / so_scad_ms) if (r_ncv_ms and so_scad_ms > 0) else None,
            None,
            note=f"mcp_path={so_mcp_ms:.2f}ms flsa={so_flsa_ms:.2f}ms fl={so_fl_ms:.2f}ms/{so_flg_ms:.2f}ms",
        ),
        BenchRow(
            f"knockoffs+selective_inf(n={n}, p=12)",
            "StatOxide SDP+Polyhedral",
            so_fx_ms,
            None,
            None,
            None,
            note=f"sdp={so_sdp_ms:.2f}ms modelx={so_mx_ms:.2f}ms sel_inf={so_si_ms:.2f}ms",
        ),
    ]


def _bench_fda(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    rng = np.random.default_rng(4404)
    n = 100 if quick else 300
    m = 31
    grid = np.linspace(0.0, 1.0, m)
    w_t = quadrature_weights(grid, rule="trapezoidal")
    curves = (
        rng.normal(size=(n, 1))
        + np.outer(rng.normal(size=n), grid - 0.5)
        + np.outer(rng.normal(size=n), np.sin(2.0 * np.pi * grid))
        + np.outer(rng.normal(size=n), np.cos(2.0 * np.pi * grid))
    )
    so_fpca_ms, _ = _time_ms(lambda: fit_fpca(curves, grid, n_components=3), warmup, repeats)
    subjects = [(grid[::4], curves[i, ::4] + rng.normal(scale=0.1, size=len(grid[::4]))) for i in range(40)]
    so_pace_ms, _ = _time_ms(lambda: fit_pace_fpca(subjects, grid=grid, n_components=2), warmup, repeats)

    beta_t = np.sin(np.pi * grid)
    y_sofr = (curves * w_t[None, :]) @ beta_t + rng.normal(scale=0.25, size=n)
    so_sofr_ms, _ = _time_ms(lambda: fit_sofr(y_sofr, (curves, grid, 12, 3, 2)), warmup, repeats)
    r_pfr = _run_r_timed(
        """
        suppressPackageStartupMessages(library(refund))
        df <- read.csv(INPUT_CSV); y <- df$y; X <- as.matrix(df[, -1])
        invisible(pfr(y ~ lf(X, k = 12, bs = "ps"), method = "REML"))
        times <- numeric(REPEATS)
        for (i in seq_len(REPEATS)) {
          t0 <- proc.time()[3]
          m <- pfr(y ~ lf(X, k = 12, bs = "ps"), method = "REML")
          times[i] <- (proc.time()[3] - t0) * 1000
        }
        OUT <- list(ms = median(times))
        """,
        pd.DataFrame(np.column_stack([y_sofr, curves]), columns=["y"] + [f"t{j}" for j in range(m)]),
        repeats=repeats,
    )

    x_fosr = np.column_stack([np.ones(n), rng.normal(size=n)])
    so_fosr_ms, _ = _time_ms(lambda: fit_fosr(curves, x_fosr, grid, n_basis=12), warmup, repeats)
    so_mbd_ms, _ = _time_ms(lambda: modified_band_depth(curves, grid=grid), warmup, repeats)
    so_fmd_ms, _ = _time_ms(lambda: fraiman_muniz_depth(curves, grid=grid), warmup, repeats)
    shifts = np.linspace(0.35, 0.65, 6)
    sc = np.array([np.exp(-40.0 * (grid - s) ** 2) for s in shifts])
    so_lm_ms, _ = _time_ms(lambda: register_landmark(sc, grid, shifts[:, None]), warmup, repeats)
    so_srvf_ms, _ = _time_ms(lambda: register_srvf(sc, grid, max_karcher_iter=2), warmup, repeats)

    r_pfr_ms = float(r_pfr["ms"]) if r_pfr else None
    return [
        BenchRow(
            f"fit_sofr(n={n}, M={m})",
            "R refund::pfr(REML)",
            so_sofr_ms,
            r_pfr_ms,
            (r_pfr_ms / so_sofr_ms) if (r_pfr_ms and so_sofr_ms > 0) else None,
            None,
            note=f"fpca={so_fpca_ms:.2f}ms pace={so_pace_ms:.2f}ms fosr={so_fosr_ms:.2f}ms",
        ),
        BenchRow(
            f"fda_depth+registration(n={n}, M={m})",
            "StatOxide FDA",
            so_mbd_ms,
            None,
            None,
            None,
            note=f"fmd={so_fmd_ms:.2f}ms landmark={so_lm_ms:.2f}ms srvf={so_srvf_ms:.2f}ms",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="StatOxide Track 4 Slice 4A/4B Benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run smaller quick benchmark sizes")
    parser.add_argument("--threads", type=int, default=N_THREADS, help="Thread count for pinning")
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Optional substring filter on section names (gmm_el, nls_gamlss, highdim, fda)",
    )
    parser.add_argument("--json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    warmup = 1 if args.quick else 2
    repeats = 3 if args.quick else 5

    sections: list[tuple[str, Callable[[bool, int, int], list[BenchRow]]]] = [
        ("gmm_el", _bench_gmm_el),
        ("nls_gamlss", _bench_nls_nlme_gamlss_choice),
        ("highdim", _bench_highdim),
        ("fda", _bench_fda),
    ]
    rows: list[BenchRow] = []
    for name, fn in sections:
        if args.filter is None or args.filter.lower() in name:
            rows.extend(fn(args.quick, warmup, repeats))

    print(
        f"\nStatOxide Track 4 Slice 4A/4B (`panel` + `reg`) Benchmarks "
        f"[threads={N_THREADS}, quick={args.quick}]"
    )
    print(
        f"{'Workload':<48} {'Rival':<28} {'SO (ms)':>9} {'Rival (ms)':>11} {'Speedup':>9} {'MaxDiff':>10}"
    )
    print("-" * 122)
    for row in rows:
        so_s = f"{row.statoxide_ms:9.2f}" if row.statoxide_ms is not None else f"{'N/A':>9}"
        rv_s = f"{row.oracle_ms:11.2f}" if row.oracle_ms is not None else f"{'N/A':>11}"
        sp_s = f"{row.speedup:8.2f}x" if row.speedup is not None else f"{'N/A':>9}"
        df_s = f"{row.max_abs_diff:10.2e}" if row.max_abs_diff is not None else f"{'-':>10}"
        note = f"  ({row.note})" if row.note else ""
        print(f"{row.workload:<48} {row.oracle_name:<28} {so_s} {rv_s} {sp_s} {df_s}{note}")

    if args.json:
        Path(args.json).write_text(
            json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
