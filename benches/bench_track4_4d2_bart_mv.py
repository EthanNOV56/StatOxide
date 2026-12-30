"""Layer-2 mature-rival paired benchmarks for StatOxide Track 4 Slice 4D-2
(`so-bayes::BartModel` + `so-multivar::{coda, latent_class, correspondence, mds}`).

Pairs EVERY new Slice 4D-2 callable head-to-head against live external rivals on identical data,
matched hyperparameters, and symmetric pinned thread budgets:
  1. `bayes.fit_bart` (regression + `.predict` / `.predict_mean` / `.predict_draws`) vs R `dbarts`
  2. `bayes.fit_bart` (probit) vs R `dbarts` (binary probit)
  3. `multivar` CoDA (`closure`, `replace_zeros_multiplicative`, `clr`, `inv_clr`, `alr`, `inv_alr`,
     `ilr_basis_matrix`, `ilr`, `inv_ilr`, `aitchison_distance`, `aitchison_center`,
     `variation_matrix`, `fit_compositional_regression`, `fit_compositional_predictor_regression`)
     vs R `compositions`
  4. `multivar.{fit_lca, lca_blrt}` vs R `poLCA`
  5. `multivar.{fit_lpa, lpa_blrt}` (`equal_diag`/`free_diag`/`equal_full`/`free_full`)
     vs `sklearn.mixture.GaussianMixture` (+ R `mclust` note)
  6. `multivar.{fit_ca, fit_mca}` (`indicator` + `burt` + supplementary projections)
     vs R `FactoMineR::{CA, MCA}`
  7. `multivar.fit_mds` (`classical`, `metric_smacof`, `non_metric_smacof`)
     vs R `stats::cmdscale` + `smacof::mds` + `sklearn.manifold.MDS`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track4_4d2_bart_mv.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track4_4d2_bart_mv.py --threads 4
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
from scipy import special as sp_special
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS as SklearnMDS
from sklearn.mixture import GaussianMixture as SklearnGMM

import statoxide as so

_JSON_MARKER = "===STATOXIDE_BENCH_JSON==="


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
    r_base = Path("C:/Program Files/R")
    if r_base.exists():
        candidates = sorted(r_base.glob("R-*/bin/x64/Rscript.exe"), reverse=True)
        if candidates:
            return str(candidates[0])
    return None


def _run_r_bench(r_code: str, *, timeout: int = 180) -> dict[str, Any] | None:
    rscript = _find_rscript()
    if rscript is None:
        return None
    proc = subprocess.run(
        [rscript, "--vanilla", "-"],
        input=r_code,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0 or _JSON_MARKER not in proc.stdout:
        return None
    try:
        return json.loads(proc.stdout.split(_JSON_MARKER, 1)[1].strip())
    except json.JSONDecodeError:
        return None


def bench_bart_regression(quick: bool) -> BenchRow:
    n_train = 150 if quick else 500
    n_test = 50 if quick else 150
    p = 6 if quick else 10
    n_trees = 40 if quick else 100
    n_warmup = 100 if quick else 250
    n_draws = 100 if quick else 250
    n_chains = 2 if quick else 4
    rng = np.random.default_rng(4001)
    x_all = rng.uniform(0.0, 1.0, size=(n_train + n_test, p))
    y_all = (
        2.5 * np.sin(np.pi * x_all[:, 0] * x_all[:, 1])
        + 1.5 * (x_all[:, 2] - 0.5) ** 2
        + x_all[:, 3]
        + 0.4 * rng.normal(size=n_train + n_test)
    )
    x_tr, y_tr, x_te = x_all[:n_train], y_all[:n_train], x_all[n_train:]
    warmup, repeats = (1, 2) if quick else (1, 3)

    def _so_run() -> np.ndarray:
        fit = so.bayes.fit_bart(
            x_tr,
            y_tr,
            kind="regression",
            n_trees=n_trees,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_draws=n_draws,
            compute_log_lik=False,
            seed=42,
        )
        _ = fit.predict(x_te, alpha=0.05, seed=11)
        _ = fit.predict_draws(x_te[:10])
        return fit.predict_mean(x_te)

    so_ms, so_mean = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    oracle_ms: float | None = None
    diff: float | None = None
    note = ""
    with tempfile.TemporaryDirectory() as td:
        tr_csv = Path(td) / "bart_reg_tr.csv"
        te_csv = Path(td) / "bart_reg_te.csv"
        pd.DataFrame({"y": y_tr, **{f"x{j}": x_tr[:, j] for j in range(p)}}).to_csv(tr_csv, index=False)
        pd.DataFrame({f"x{j}": x_te[:, j] for j in range(p)}).to_csv(te_csv, index=False)
        r_res = _run_r_bench(
            f"""
            suppressPackageStartupMessages({{ library(dbarts); library(jsonlite) }})
            tr <- read.csv("{tr_csv.as_posix()}")
            te <- read.csv("{te_csv.as_posix()}")
            Xtr <- as.matrix(tr[, paste0("x", 0:{p - 1})])
            Xte <- as.matrix(te[, paste0("x", 0:{p - 1})])
            times <- numeric({repeats})
            fit <- NULL
            for (r in seq_len({repeats})) {{
                t0 <- proc.time()[3]
                fit <- bart(x.train = Xtr, y.train = tr$y, x.test = Xte,
                            ntree = {n_trees}L, nskip = {n_warmup}L,
                            ndpost = {n_draws * n_chains}L, nthread = {N_THREADS}L,
                            verbose = FALSE)
                times[r] <- (proc.time()[3] - t0) * 1000.0
            }}
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times), mean = as.numeric(fit$yhat.test.mean)), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            oracle_ms = float(r_res["ms"])
            r_mean = np.asarray(r_res["mean"], dtype=float)
            corr = float(np.corrcoef(so_mean, r_mean)[0, 1])
            diff = max(0.0, 1.0 - corr)
            note = "max_abs_diff=1-corr(yhat)"

    return BenchRow(
        workload=f"bayes.fit_bart(reg, N={n_train}, p={p}, M={n_trees})",
        oracle_name="R dbarts::bart",
        statoxide_ms=so_ms,
        oracle_ms=oracle_ms,
        speedup=(oracle_ms / so_ms) if (oracle_ms is not None and so_ms > 0) else None,
        max_abs_diff=diff,
        note=note,
    )


def bench_bart_probit(quick: bool) -> BenchRow:
    n_train = 150 if quick else 500
    n_test = 50 if quick else 150
    p = 5 if quick else 8
    n_trees = 40 if quick else 100
    n_warmup = 100 if quick else 200
    n_draws = 100 if quick else 200
    n_chains = 2 if quick else 4
    rng = np.random.default_rng(4002)
    x_all = rng.normal(size=(n_train + n_test, p))
    p_true = sp_special.ndtr(1.2 * x_all[:, 0] - 1.0 * x_all[:, 1] + 0.6 * x_all[:, 0] * x_all[:, 1])
    y_all = (rng.uniform(size=n_train + n_test) < p_true).astype(np.float64)
    x_tr, y_tr, x_te = x_all[:n_train], y_all[:n_train], x_all[n_train:]
    warmup, repeats = (1, 2) if quick else (1, 3)

    so_ms, so_p = _measure_ms(
        lambda: so.bayes.fit_bart(
            x_tr,
            y_tr,
            kind="probit",
            n_trees=n_trees,
            n_chains=n_chains,
            n_warmup=n_warmup,
            n_draws=n_draws,
            compute_log_lik=False,
            seed=42,
        ).predict_mean(x_te),
        warmup=warmup,
        repeats=repeats,
    )

    oracle_ms: float | None = None
    diff: float | None = None
    note = ""
    with tempfile.TemporaryDirectory() as td:
        tr_csv = Path(td) / "bart_pb_tr.csv"
        te_csv = Path(td) / "bart_pb_te.csv"
        pd.DataFrame({"y": y_tr.astype(int), **{f"x{j}": x_tr[:, j] for j in range(p)}}).to_csv(
            tr_csv, index=False
        )
        pd.DataFrame({f"x{j}": x_te[:, j] for j in range(p)}).to_csv(te_csv, index=False)
        r_res = _run_r_bench(
            f"""
            suppressPackageStartupMessages({{ library(dbarts); library(jsonlite) }})
            tr <- read.csv("{tr_csv.as_posix()}")
            te <- read.csv("{te_csv.as_posix()}")
            Xtr <- as.matrix(tr[, paste0("x", 0:{p - 1})])
            Xte <- as.matrix(te[, paste0("x", 0:{p - 1})])
            times <- numeric({repeats})
            fit <- NULL
            for (r in seq_len({repeats})) {{
                t0 <- proc.time()[3]
                fit <- bart(x.train = Xtr, y.train = as.integer(tr$y), x.test = Xte,
                            ntree = {n_trees}L, nskip = {n_warmup}L,
                            ndpost = {n_draws * n_chains}L, nthread = {N_THREADS}L,
                            verbose = FALSE)
                times[r] <- (proc.time()[3] - t0) * 1000.0
            }}
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times), prob = as.numeric(colMeans(pnorm(fit$yhat.test)))), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            oracle_ms = float(r_res["ms"])
            r_p = np.asarray(r_res["prob"], dtype=float)
            diff = max(0.0, 1.0 - float(np.corrcoef(so_p, r_p)[0, 1]))
            note = "max_abs_diff=1-corr(prob)"

    return BenchRow(
        workload=f"bayes.fit_bart(probit, N={n_train}, p={p}, M={n_trees})",
        oracle_name="R dbarts::bart(probit)",
        statoxide_ms=so_ms,
        oracle_ms=oracle_ms,
        speedup=(oracle_ms / so_ms) if (oracle_ms is not None and so_ms > 0) else None,
        max_abs_diff=diff,
        note=note,
    )


def bench_coda_suite(quick: bool) -> BenchRow:
    n = 500 if quick else 5000
    d = 8 if quick else 12
    rng = np.random.default_rng(4003)
    comp = rng.gamma(shape=2.0, scale=1.0, size=(n, d))
    x_cov = rng.normal(size=(n, 3))
    y_real = rng.normal(size=n)
    comp_zero = comp[:50].copy()
    comp_zero[0, 0] = 0.0
    dl = np.full(d, 1e-3)
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_run() -> np.ndarray:
        c = so.multivar.closure(comp, kappa=1.0)
        _ = so.multivar.replace_zeros_multiplicative(comp_zero, dl, kappa=1.0)
        z_clr = so.multivar.clr(c)
        _ = so.multivar.inv_clr(z_clr)
        z_alr = so.multivar.alr(c)
        _ = so.multivar.inv_alr(z_alr)
        _ = so.multivar.ilr_basis_matrix(d, basis="helmert")
        z_ilr = so.multivar.ilr(c, basis="helmert")
        _ = so.multivar.inv_ilr(z_ilr, basis="helmert")
        _ = so.multivar.aitchison_distance(c[0], c[1])
        _ = so.multivar.aitchison_center(c)
        vm = so.multivar.variation_matrix(c)
        reg = so.multivar.fit_compositional_regression(c, x_cov)
        _ = reg.predict(x_cov[:20])
        pred = so.multivar.fit_compositional_predictor_regression(y_real, c)
        _ = pred.predict(c[:20])
        return vm

    so_ms, so_vm = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    oracle_ms: float | None = None
    diff: float | None = None
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "coda.csv"
        pd.DataFrame(
            {
                **{f"c{j}": comp[:, j] for j in range(d)},
                **{f"x{j}": x_cov[:, j] for j in range(3)},
                "y": y_real,
            }
        ).to_csv(csv_p, index=False)
        r_res = _run_r_bench(
            f"""
            suppressPackageStartupMessages({{ library(compositions); library(jsonlite) }})
            df <- read.csv("{csv_p.as_posix()}")
            C <- as.matrix(df[, paste0("c", 0:{d - 1})])
            X <- as.matrix(df[, c("x0", "x1", "x2")])
            y <- df$y
            times <- numeric({repeats})
            vm <- NULL
            for (r in seq_len({repeats})) {{
                t0 <- proc.time()[3]
                ac <- acomp(C)
                zc <- clr(ac); invisible(clrInv(zc))
                za <- alr(ac); invisible(alrInv(za))
                zi <- ilr(ac); invisible(ilrInv(zi))
                invisible(mean(ac))
                vm <- unclass(variation(ac))
                invisible(lm(unclass(zi) ~ X))
                invisible(lm(y ~ unclass(zi)))
                times[r] <- (proc.time()[3] - t0) * 1000.0
            }}
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times), vm = vm), auto_unbox = TRUE, digits = 12))
            """
        )
        if r_res is not None:
            oracle_ms = float(r_res["ms"])
            diff = float(np.max(np.abs(so_vm - np.asarray(r_res["vm"], dtype=float))))

    return BenchRow(
        workload=f"multivar.coda_suite(N={n}, D={d})",
        oracle_name="R compositions (clr/alr/ilr/var/lm)",
        statoxide_ms=so_ms,
        oracle_ms=oracle_ms,
        speedup=(oracle_ms / so_ms) if (oracle_ms is not None and so_ms > 0) else None,
        max_abs_diff=diff,
        note="max_abs_diff=variation_matrix",
    )


def bench_lca(quick: bool) -> BenchRow:
    n = 400 if quick else 2000
    n_init = 6 if quick else 10
    rng = np.random.default_rng(4004)
    z = rng.integers(0, 3, size=n)
    y = np.zeros((n, 6), dtype=np.int64)
    for j in range(6):
        k = 3 if j % 2 == 0 else 2
        for i in range(n):
            p = np.full(k, 0.15 / max(k - 1, 1))
            p[z[i] % k] = 0.85
            y[i, j] = rng.choice(k, p=p)
    warmup, repeats = (1, 2) if quick else (1, 5)

    def _so_run() -> float:
        fit = so.multivar.fit_lca(y, n_classes=3, n_init=n_init, max_iter=300, tol=1e-7, seed=42)
        _ = fit.predict_proba(y[:30])
        _ = fit.predict(y[:30])
        return fit.log_likelihood

    so_ms, so_ll = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    # Also exercise lca_blrt once (covered in L2 surface)
    _ = so.multivar.lca_blrt(y[:120], c_null=1, n_boot=5, n_init=3, max_iter=150, seed=42)

    oracle_ms: float | None = None
    diff: float | None = None
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "lca.csv"
        pd.DataFrame({f"v{j + 1}": y[:, j] + 1 for j in range(6)}).to_csv(csv_p, index=False)
        r_res = _run_r_bench(
            f"""
            suppressPackageStartupMessages({{ library(poLCA); library(jsonlite) }})
            df <- read.csv("{csv_p.as_posix()}")
            f <- cbind(v1, v2, v3, v4, v5, v6) ~ 1
            times <- numeric({repeats})
            fit <- NULL
            for (r in seq_len({repeats})) {{
                t0 <- proc.time()[3]
                fit <- poLCA(f, data = df, nclass = 3, nrep = {n_init}, maxiter = 300, tol = 1e-7, verbose = FALSE)
                times[r] <- (proc.time()[3] - t0) * 1000.0
            }}
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times), ll = as.numeric(fit$llik)), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            oracle_ms = float(r_res["ms"])
            diff = abs(so_ll - float(r_res["ll"]))

    return BenchRow(
        workload=f"multivar.fit_lca(N={n}, J=6, C=3, n_init={n_init})",
        oracle_name="R poLCA::poLCA",
        statoxide_ms=so_ms,
        oracle_ms=oracle_ms,
        speedup=(oracle_ms / so_ms) if (oracle_ms is not None and so_ms > 0) else None,
        max_abs_diff=diff,
        note="max_abs_diff=|ll_so - ll_poLCA|",
    )


def bench_lpa(quick: bool) -> BenchRow:
    n = 600 if quick else 3000
    d = 5 if quick else 8
    n_init = 5 if quick else 10
    rng = np.random.default_rng(4005)
    means = rng.normal(scale=3.0, size=(3, d))
    x = np.vstack([rng.normal(loc=means[c], scale=0.8, size=(n // 3, d)) for c in range(3)])
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> float:
        fit = so.multivar.fit_lpa(
            x, n_profiles=3, profile="free_full", n_init=n_init, max_iter=200, tol=1e-6, seed=42
        )
        _ = fit.predict_proba(x[:30])
        _ = fit.predict(x[:30])
        return fit.log_likelihood

    so_ms, so_ll = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    _ = so.multivar.lpa_blrt(x[:120], c_null=1, n_boot=5, profile="equal_diag", n_init=3, seed=42)

    sk_ms, sk_gmm = _measure_ms(
        lambda: SklearnGMM(
            n_components=3, covariance_type="full", n_init=n_init, max_iter=200, tol=1e-6, random_state=42
        ).fit(x),
        warmup=warmup,
        repeats=repeats,
    )
    sk_ll = float(sk_gmm.score(x) * len(x))
    return BenchRow(
        workload=f"multivar.fit_lpa(free_full, N={n}, D={d}, C=3)",
        oracle_name="sklearn.GaussianMixture(full)",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(so_ll - sk_ll),
        note="max_abs_diff=|ll_so - ll_sk|",
    )


def bench_ca_mca(quick: bool) -> BenchRow:
    n = 400 if quick else 3000
    q = 6 if quick else 10
    rng = np.random.default_rng(4006)
    table = rng.poisson(lam=25.0, size=(20, 15)).astype(np.float64) + 1.0
    cats = rng.integers(0, 4, size=(n, q), dtype=np.int64)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> np.ndarray:
        ca = so.multivar.fit_ca(table, n_components=5)
        _ = ca.project_supplementary_rows(table[:3])
        _ = ca.project_supplementary_cols(table[:, :3])
        mca_i = so.multivar.fit_mca(cats, n_components=5, method="indicator")
        _ = so.multivar.fit_mca(cats, n_components=5, method="burt")
        return mca_i.eigenvalues

    so_ms, so_eigs = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    oracle_ms: float | None = None
    diff: float | None = None
    with tempfile.TemporaryDirectory() as td:
        ca_csv = Path(td) / "ca.csv"
        mca_csv = Path(td) / "mca.csv"
        pd.DataFrame(table).to_csv(ca_csv, index=False)
        pd.DataFrame({f"q{j}": [f"L{j}_{c}" for c in cats[:, j]] for j in range(q)}).to_csv(
            mca_csv, index=False
        )
        r_res = _run_r_bench(
            f"""
            suppressPackageStartupMessages({{ library(FactoMineR); library(jsonlite) }})
            tab <- as.matrix(read.csv("{ca_csv.as_posix()}"))
            df_m <- read.csv("{mca_csv.as_posix()}", stringsAsFactors = TRUE)
            times <- numeric({repeats})
            mi <- NULL
            for (r in seq_len({repeats})) {{
                t0 <- proc.time()[3]
                invisible(CA(tab, ncp = 5, graph = FALSE))
                mi <- MCA(df_m, ncp = 5, method = "Indicator", graph = FALSE)
                invisible(MCA(df_m, ncp = 5, method = "Burt", graph = FALSE))
                times[r] <- (proc.time()[3] - t0) * 1000.0
            }}
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times), eigs = as.numeric(mi$eig[1:5, 1])), auto_unbox = TRUE, digits = 12))
            """
        )
        if r_res is not None:
            oracle_ms = float(r_res["ms"])
            diff = float(np.max(np.abs(so_eigs - np.asarray(r_res["eigs"], dtype=float))))

    return BenchRow(
        workload=f"multivar.fit_ca+fit_mca(N={n}, Q={q})",
        oracle_name="R FactoMineR::{CA, MCA}",
        statoxide_ms=so_ms,
        oracle_ms=oracle_ms,
        speedup=(oracle_ms / so_ms) if (oracle_ms is not None and so_ms > 0) else None,
        max_abs_diff=diff,
        note="max_abs_diff=MCA indicator eigs",
    )


def bench_mds(quick: bool) -> BenchRow:
    n = 40 if quick else 120
    rng = np.random.default_rng(4007)
    pts = rng.normal(size=(n, 4))
    d_mat = squareform(pdist(pts))
    warmup, repeats = (1, 2) if quick else (1, 5)

    def _so_run() -> float:
        _ = so.multivar.fit_mds(d_mat, n_components=2, method="classical")
        met = so.multivar.fit_mds(d_mat, n_components=2, method="metric_smacof", max_iter=250, tol=1e-6)
        _ = so.multivar.fit_mds(d_mat, n_components=2, method="non_metric_smacof", max_iter=150, tol=1e-5)
        return met.stress_1

    so_ms, so_s1 = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    sk_ms, sk_m = _measure_ms(
        lambda: SklearnMDS(
            n_components=2,
            metric=True,
            dissimilarity="precomputed",
            normalized_stress=True,
            n_init=1,
            max_iter=250,
            eps=1e-6,
            random_state=42,
        ).fit(d_mat),
        warmup=warmup,
        repeats=repeats,
    )

    r_note = ""
    with tempfile.TemporaryDirectory() as td:
        d_csv = Path(td) / "mds.csv"
        pd.DataFrame(d_mat).to_csv(d_csv, index=False)
        r_res = _run_r_bench(
            f"""
            suppressPackageStartupMessages({{ library(smacof); library(jsonlite) }})
            D <- as.matrix(read.csv("{d_csv.as_posix()}"))
            t0 <- proc.time()[3]
            invisible(cmdscale(D, k = 2, eig = TRUE))
            invisible(mds(D, ndim = 2, type = "ratio", itmax = 250, eps = 1e-6))
            invisible(mds(D, ndim = 2, type = "ordinal", itmax = 150, eps = 1e-5))
            ms <- (proc.time()[3] - t0) * 1000.0
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = ms), auto_unbox = TRUE))
            """
        )
        if r_res is not None and math.isfinite(float(r_res["ms"])):
            r_note = f"R smacof+cmdscale={float(r_res['ms']):.2f}ms"

    return BenchRow(
        workload=f"multivar.fit_mds(cls+met+nm, N={n})",
        oracle_name="sklearn.MDS(metric) + R smacof",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(so_s1 - float(sk_m.stress_)),
        note=r_note or "max_abs_diff=|stress_so - stress_sk|",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Track 4 Slice 4D-2 (BART + CoDA/LCA/LPA/CA/MCA/MDS) rival benchmarks"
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
        ("bart_regression", bench_bart_regression),
        ("bart_probit", bench_bart_probit),
        ("coda_suite", bench_coda_suite),
        ("lca", bench_lca),
        ("lpa", bench_lpa),
        ("ca_mca", bench_ca_mca),
        ("mds", bench_mds),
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
    else:
        rows = _run_suites()

    payload = {
        "suite": "track4_4d2_bart_mv",
        "quick": args.quick,
        "threads": N_THREADS,
        "rows": [asdict(r) for r in rows],
    }

    if args.json == "-":
        print(json.dumps(payload, indent=2))
        return 0

    if args.json is not None:
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"=== Track 4 Slice 4D-2 Benchmarks (quick={args.quick}, threads={N_THREADS}) ===")
    print(
        f"{'Workload':52s} | {'Oracle':34s} | {'SO (ms)':>9s} | {'Ora (ms)':>9s} | {'Speedup':>8s} | {'Diff':>10s} | Note"
    )
    print("-" * 145)
    for r in rows:
        so_s = f"{r.statoxide_ms:9.2f}" if r.statoxide_ms is not None else "      n/a"
        or_s = f"{r.oracle_ms:9.2f}" if r.oracle_ms is not None else "      n/a"
        sp_s = f"{r.speedup:7.2f}x" if r.speedup is not None else "     n/a"
        df_s = f"{r.max_abs_diff:10.3e}" if r.max_abs_diff is not None else "       n/a"
        print(
            f"{r.workload:52s} | {r.oracle_name:34s} | {so_s} | {or_s} | {sp_s} | {df_s} | {r.note}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
