"""Layer-2 mature-rival paired benchmarks for StatOxide 0.9.0 Track 3 Slice 3C
(Wave C4 Part 2: `so-survival` RSF/Coxnet/Turnbull + `so-multivar` SEM WLSMV/FIML & MIRT).

Pairs every Slice 3C workload head-to-head against mature external rivals on identical data,
matched hyperparameters, and symmetric pinned thread budgets:
  1. `survival.fit_rsf` vs `scikit-survival.RandomSurvivalForest` (+ R `randomForestSRC` note)
  2. `survival.fit_coxnet` & `cv_coxnet` vs R `glmnet` (`family="cox"`)
  3. `survival.fit_turnbull` vs R `icenReg::ic_np`
  4. `multivar.fit_sem_fiml` & `fit_sem_wlsmv` vs R `lavaan`
  5. `multivar.fit_mirt` (2PL + 2D) vs R `mirt`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track3_3c_surv_mirt.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track3_3c_surv_mirt.py --threads 4
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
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
from scipy import optimize as sp_opt
from scipy import special as sp_special
from scipy import stats as sp_stats
from sksurv.ensemble import RandomSurvivalForest as SkSurvRSF
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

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


def _run_r_bench_json(r_code: str, *, timeout: int = 180) -> dict[str, Any] | None:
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
    payload = proc.stdout.split(_JSON_MARKER, 1)[1].strip()
    return json.loads(payload)


def bench_rsf(quick: bool) -> BenchRow:
    n = 600 if quick else 3000
    p = 10 if quick else 20
    n_trees = 40 if quick else 100
    rng = np.random.default_rng(3301)
    x = rng.normal(size=(n, p))
    lin = 0.8 * x[:, 0] - 0.7 * x[:, 1] + 0.4 * x[:, 2]
    t_true = rng.exponential(scale=np.exp(-lin))
    c_time = rng.exponential(scale=2.5, size=n)
    time = np.minimum(t_true, c_time) + 1e-3
    event = t_true <= c_time
    y_sk = Surv.from_arrays(event=event, time=time)
    warmup, repeats = (1, 3) if quick else (1, 5)

    so_ms, so_fit = _measure_ms(
        lambda: so.survival.fit_rsf(
            time,
            event,
            x,
            n_trees=n_trees,
            min_node_size=15,
            split_rule="logrank",
            split_search="quantile",
            n_split=32,
            seed=42,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sk_ms, sk_fit = _measure_ms(
        lambda: SkSurvRSF(
            n_estimators=n_trees,
            min_samples_leaf=15,
            random_state=42,
            n_jobs=N_THREADS,
        ).fit(x, y_sk),
        warmup=warmup,
        repeats=repeats,
    )
    c_so = float(concordance_index_censored(event, time, so_fit.predict_risk(x))[0])
    c_sk = float(concordance_index_censored(event, time, sk_fit.predict(x))[0])

    # Also measure R randomForestSRC timing note
    note = "max_abs_diff=|C_so - C_sk|"
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "rsf.csv"
        pd.DataFrame({"time": time, "event": event.astype(int), **{f"x{j}": x[:, j] for j in range(p)}}).to_csv(
            csv_p, index=False
        )
        r_res = _run_r_bench_json(
            f"""
            suppressPackageStartupMessages({{ library(randomForestSRC); library(jsonlite) }})
            options(rf.cores = {N_THREADS})
            df <- read.csv("{csv_p.as_posix()}")
            invisible(rfsrc(Surv(time, event) ~ ., data = df, ntree = {n_trees}, nodesize = 15, nsplit = 32))
            times_ms <- replicate({repeats}, {{
                t0 <- proc.time()[3]
                invisible(rfsrc(Surv(time, event) ~ ., data = df, ntree = {n_trees}, nodesize = 15, nsplit = 32))
                (proc.time()[3] - t0) * 1000
            }})
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times_ms)), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            note = f"R randomForestSRC={float(r_res['ms']):.2f}ms; {note}"

    return BenchRow(
        workload=f"survival.fit_rsf(N={n}, p={p}, T={n_trees})",
        oracle_name="sksurv.RandomSurvivalForest",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(c_so - c_sk),
        note=note,
    )


def bench_coxnet(quick: bool) -> BenchRow:
    n = 800 if quick else 5000
    p = 20 if quick else 50
    n_lam = 30 if quick else 50
    rng = np.random.default_rng(3302)
    x = rng.normal(size=(n, p))
    beta = np.zeros(p)
    beta[:5] = [0.7, -0.6, 0.5, -0.4, 0.35]
    t_true = rng.exponential(scale=np.exp(-(x @ beta)))
    c_time = rng.exponential(scale=2.5, size=n)
    time = np.minimum(t_true, c_time) + 1e-3
    event = t_true <= c_time
    warmup, repeats = (1, 3) if quick else (1, 5)

    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "coxnet.csv"
        pd.DataFrame({"time": time, "event": event.astype(int), **{f"x{j}": x[:, j] for j in range(p)}}).to_csv(
            csv_p, index=False
        )
        r_res = _run_r_bench_json(
            f"""
            suppressPackageStartupMessages({{ library(glmnet); library(survival); library(jsonlite) }})
            df <- read.csv("{csv_p.as_posix()}")
            X <- as.matrix(df[, paste0("x", 0:{p - 1})])
            y <- Surv(df$time, df$event)
            fit0 <- glmnet(X, y, family = "cox", alpha = 1.0, nlambda = {n_lam}, standardize = TRUE)
            lams <- as.numeric(fit0$lambda)
            times_ms <- replicate({repeats}, {{
                t0 <- proc.time()[3]
                invisible(glmnet(X, y, family = "cox", alpha = 1.0, lambda = lams, standardize = TRUE))
                invisible(cv.glmnet(X, y, family = "cox", alpha = 1.0, lambda = lams, nfolds = 5, grouped = TRUE))
                (proc.time()[3] - t0) * 1000
            }})
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times_ms), lambdas = lams, beta_mid = as.numeric(fit0$beta[, {n_lam // 2}])), auto_unbox = TRUE))
            """
        )

    lams = np.asarray(r_res["lambdas"], dtype=np.float64) if r_res is not None else None

    def _so_run() -> Any:
        fit = so.survival.fit_coxnet(time, event, x, l1_ratio=1.0, n_lambdas=n_lam, lambdas=lams)
        _ = so.survival.cv_coxnet(time, event, x, n_folds=5, l1_ratio=1.0, n_lambdas=n_lam, lambdas=lams)
        return fit

    so_ms, so_fit = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    r_ms = float(r_res["ms"]) if r_res is not None else None
    err = (
        float(np.max(np.abs(so_fit.coefficients_at((n_lam // 2) - 1) - np.asarray(r_res["beta_mid"], dtype=float))))
        if r_res is not None
        else None
    )
    return BenchRow(
        workload=f"survival.fit_coxnet+cv(N={n}, p={p}, L={n_lam})",
        oracle_name="R glmnet + cv.glmnet(cox)",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
    )


def bench_turnbull(quick: bool) -> BenchRow:
    n = 500 if quick else 3000
    rng = np.random.default_rng(3303)
    t_true = rng.weibull(1.4, size=n) * 4.0
    grid = np.linspace(0.25, 8.0, 20)
    idx = np.searchsorted(grid, t_true)
    left = np.where(idx == 0, 0.0, grid[np.minimum(idx - 1, len(grid) - 1)])
    right = np.where(idx >= len(grid), np.inf, grid[np.minimum(idx, len(grid) - 1)])
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_fit = _measure_ms(
        lambda: so.survival.fit_turnbull(left, right, max_iter=500, tol=1e-9, use_icm=True),
        warmup=warmup,
        repeats=repeats,
    )

    r_ms: float | None = None
    err: float | None = None
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "tb.csv"
        pd.DataFrame({"left": left, "right": right}).to_csv(csv_p, index=False)
        r_res = _run_r_bench_json(
            f"""
            suppressPackageStartupMessages({{ library(icenReg); library(jsonlite) }})
            df <- read.csv("{csv_p.as_posix()}")
            fit0 <- ic_np(cbind(left, right) ~ 0, data = df)
            times_ms <- replicate({repeats}, {{
                t0 <- proc.time()[3]
                invisible(ic_np(cbind(left, right) ~ 0, data = df))
                (proc.time()[3] - t0) * 1000
            }})
            sc <- getSCurves(fit0)
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times_ms), s_med = as.numeric(sc$S_curves$baseline[ceiling(length(sc$S_curves$baseline)/2)]), t_med = as.numeric(sc$Tbull_ints[ceiling(nrow(sc$Tbull_ints)/2), 2])), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            r_ms = float(r_res["ms"])
            err = abs(so_fit.survival_at(float(r_res["t_med"])) - float(r_res["s_med"]))

    return BenchRow(
        workload=f"survival.fit_turnbull(N={n}, G=20)",
        oracle_name="R icenReg::ic_np",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
    )


def bench_sem_fiml_wlsmv(quick: bool) -> BenchRow:
    n = 400 if quick else 2000
    rng = np.random.default_rng(3304)
    f = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.45], [0.45, 1.0]], size=n)
    x_cont = np.column_stack(
        [
            f[:, 0:1] * np.array([[0.8, 0.75, 0.7, 0.72]]) + rng.normal(scale=0.6, size=(n, 4)),
            f[:, 1:2] * np.array([[0.8, 0.75, 0.7, 0.68]]) + rng.normal(scale=0.6, size=(n, 4)),
        ]
    )
    cols = [f"x{j + 1}" for j in range(8)]
    mod = "f1 =~ x1 + x2 + x3 + x4\nf2 =~ x5 + x6 + x7 + x8\nf1 ~~ f2"

    x_miss = x_cont.copy()
    mask = rng.uniform(size=x_miss.shape) < 0.12
    mask[np.all(mask, axis=1), 0] = False
    x_miss[mask] = np.nan
    x_ord = np.column_stack([np.digitize(x_cont[:, j], [-0.7, 0.0, 0.7]) for j in range(8)]).astype(np.float64)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> tuple[Any, Any]:
        f_fit = so.multivar.fit_sem_fiml(mod, x_miss, var_names=cols, std_lv=True)
        w_fit = so.multivar.fit_sem_wlsmv(mod, x_ord, var_names=cols, std_lv=True)
        return f_fit, w_fit

    so_ms, (so_f, so_w) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    r_ms: float | None = None
    err: float | None = None
    with tempfile.TemporaryDirectory() as td:
        f_csv = Path(td) / "fiml.csv"
        o_csv = Path(td) / "ord.csv"
        pd.DataFrame(x_miss, columns=cols).to_csv(f_csv, index=False)
        pd.DataFrame(x_ord.astype(int), columns=cols).to_csv(o_csv, index=False)
        r_res = _run_r_bench_json(
            f"""
            suppressPackageStartupMessages({{ library(lavaan); library(jsonlite) }})
            mod <- "f1 =~ x1 + x2 + x3 + x4
                    f2 =~ x5 + x6 + x7 + x8
                    f1 ~~ f2"
            df_f <- read.csv("{f_csv.as_posix()}")
            df_o <- read.csv("{o_csv.as_posix()}")
            ff0 <- cfa(mod, data = df_f, missing = "fiml", std.lv = TRUE)
            fw0 <- cfa(mod, data = df_o, ordered = TRUE, estimator = "WLSMV", std.lv = TRUE)
            times_ms <- replicate({repeats}, {{
                t0 <- proc.time()[3]
                invisible(cfa(mod, data = df_f, missing = "fiml", std.lv = TRUE))
                invisible(cfa(mod, data = df_o, ordered = TRUE, estimator = "WLSMV", std.lv = TRUE))
                (proc.time()[3] - t0) * 1000
            }})
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times_ms), cfi_f = as.numeric(fitMeasures(ff0, "cfi")), cfi_w = as.numeric(fitMeasures(fw0, "cfi.scaled"))), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            r_ms = float(r_res["ms"])
            err = max(abs(so_f.sem_fit.cfi - float(r_res["cfi_f"])), abs(so_w.sem_fit.cfi - float(r_res["cfi_w"])))

    return BenchRow(
        workload=f"multivar.fit_sem_fiml+wlsmv(N={n}, p=8)",
        oracle_name="R lavaan (FIML + WLSMV)",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
        note="max_abs_diff=max|CFI_so - CFI_lavaan|",
    )


def bench_mirt(quick: bool) -> BenchRow:
    n = 400 if quick else 2000
    j_items = 10 if quick else 20
    rng = np.random.default_rng(3305)
    th = rng.normal(size=n)
    a = np.linspace(0.8, 1.8, j_items)
    d = np.linspace(-1.2, 1.2, j_items)
    resp = (rng.uniform(size=(n, j_items)) < sp_special.expit(th[:, None] * a[None, :] + d[None, :])).astype(
        np.float64
    )
    warmup, repeats = (1, 3) if quick else (1, 5)

    so_ms, so_fit = _measure_ms(
        lambda: so.multivar.fit_mirt(resp, n_factors=1, item_types="2pl", algorithm="em", n_quad=21, tol=1e-5),
        warmup=warmup,
        repeats=repeats,
    )

    r_ms: float | None = None
    err: float | None = None
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "mirt.csv"
        pd.DataFrame(resp.astype(int), columns=[f"i{j}" for j in range(j_items)]).to_csv(csv_p, index=False)
        r_res = _run_r_bench_json(
            f"""
            suppressPackageStartupMessages({{ library(mirt); library(jsonlite) }})
            df <- read.csv("{csv_p.as_posix()}")
            fit0 <- mirt(df, 1, itemtype = "2PL", quadpts = 21, TOL = 1e-5, verbose = FALSE)
            times_ms <- replicate({repeats}, {{
                t0 <- proc.time()[3]
                invisible(mirt(df, 1, itemtype = "2PL", quadpts = 21, TOL = 1e-5, verbose = FALSE))
                (proc.time()[3] - t0) * 1000
            }})
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times_ms), ll = as.numeric(logLik(fit0))), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            r_ms = float(r_res["ms"])
            err = abs(so_fit.log_likelihood - float(r_res["ll"]))

    return BenchRow(
        workload=f"multivar.fit_mirt(2PL, N={n}, J={j_items})",
        oracle_name="R mirt (EM 2PL)",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
        note="max_abs_diff=|logLik_so - logLik_mirt|",
    )


def bench_frailty_aalen_cure_calib(quick: bool) -> BenchRow:
    n = 240 if quick else 800
    n_clusters = 24 if quick else 40
    rng = np.random.default_rng(3306)
    clusters = np.repeat(np.arange(n_clusters, dtype=np.int64), n // n_clusters)
    n = len(clusters)
    x = rng.normal(size=(n, 2))
    z_f = rng.gamma(shape=1.5, scale=1.0 / 1.5, size=n_clusters)
    rate = z_f[clusters] * np.exp(0.6 * x[:, 0] - 0.5 * x[:, 1])
    t_true = rng.exponential(scale=1.0 / rate)
    c_time = rng.exponential(scale=2.5, size=n)
    time = np.minimum(t_true, c_time) + 1e-3
    event = t_true <= c_time
    s_pred = np.clip(np.exp(-np.exp(0.6 * x[:, 0] - 0.5 * x[:, 1]) * 1.0), 1e-6, 1.0 - 1e-6)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> tuple[Any, Any, Any, Any]:
        fr = so.survival.fit_shared_frailty_cox(time, event, x, clusters, dist="gamma")
        aa = so.survival.fit_aalen_additive(time, event, x, weight_kind="variance_inverse")
        cu = so.survival.fit_mixture_cure(time, event, x[:, :1], x[:, :1], latency="weibull", max_iter=150)
        ca = so.survival.survival_calibration(time, event, s_pred, horizon=1.0, method="natural_spline")
        return fr, aa, cu, ca

    so_ms, (so_fr, _, _, so_ca) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    # Scipy Weibull cure + R survival::coxph(frailty) + aareg + calibration slope
    log_t = np.log(time)

    def _cure_nll(params: np.ndarray) -> float:
        g0, g1, b0, b1, ls = params
        s = float(np.exp(np.clip(ls, -8.0, 8.0)))
        pi = sp_special.expit(g0 + g1 * x[:, 0])
        r = (log_t - (b0 + b1 * x[:, 0])) / s
        er = np.exp(np.clip(r, -500.0, 500.0))
        ll_e = np.log(np.clip(pi, 1e-300, 1.0)) - ls - log_t + r - er
        ll_c = np.log(np.clip(1.0 - pi + pi * np.exp(-er), 1e-300, 1.0))
        return -float(np.sum(np.where(event, ll_e, ll_c)))

    sp_ms, _ = _measure_ms(
        lambda: sp_opt.minimize(_cure_nll, np.array([0.5, 0.0, 0.0, 0.0, 0.0]), method="BFGS"),
        warmup=1,
        repeats=repeats,
    )
    r_ms: float | None = None
    err: float | None = None
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "surv_ext.csv"
        eta = np.log(-np.log(s_pred))
        pd.DataFrame(
            {"time": time, "event": event.astype(int), "x0": x[:, 0], "x1": x[:, 1], "cl": clusters, "eta": eta}
        ).to_csv(csv_p, index=False)
        r_res = _run_r_bench_json(
            f"""
            suppressPackageStartupMessages({{ library(survival); library(jsonlite) }})
            df <- read.csv("{csv_p.as_posix()}")
            f0 <- coxph(Surv(time, event) ~ x0 + x1 + frailty(cl, distribution = "gamma"), data = df, ties = "breslow")
            c0 <- coxph(Surv(time, event) ~ eta, data = df, ties = "breslow")
            times_ms <- replicate({repeats}, {{
                t0 <- proc.time()[3]
                invisible(coxph(Surv(time, event) ~ x0 + x1 + frailty(cl, distribution = "gamma"), data = df, ties = "breslow"))
                invisible(aareg(Surv(time, event) ~ x0 + x1, data = df))
                invisible(coxph(Surv(time, event) ~ eta, data = df, ties = "breslow"))
                (proc.time()[3] - t0) * 1000
            }})
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times_ms), fr_coef = as.numeric(coef(f0)), slope = as.numeric(coef(c0)[1])), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            r_ms = float(r_res["ms"]) + sp_ms
            err = max(
                float(np.max(np.abs(so_fr.coef - np.asarray(r_res["fr_coef"], dtype=float)))),
                abs(so_ca.slope - float(r_res["slope"])),
            )

    return BenchRow(
        workload=f"survival.frailty+aalen+cure+calib(N={n})",
        oracle_name="R survival(coxph+aareg) + scipy MLE",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
    )


def bench_polychoric_and_dif(quick: bool) -> BenchRow:
    n = 300 if quick else 1000
    rng = np.random.default_rng(3307)
    cov = np.array(
        [
            [1.0, 0.6, 0.4, -0.3],
            [0.6, 1.0, 0.5, -0.2],
            [0.4, 0.5, 1.0, 0.35],
            [-0.3, -0.2, 0.35, 1.0],
        ]
    )
    z = rng.multivariate_normal(np.zeros(4), cov, size=n)
    y_ord = np.column_stack([np.digitize(z[:, j], [-0.7, 0.0, 0.7]) for j in range(4)]).astype(np.float64)
    b0, b1 = z[:, 0] > 0.0, z[:, 1] > 0.0

    # Binary IRT responses for DIF
    n_dif = 200 if quick else 500
    focal = np.arange(n_dif) >= (n_dif // 2)
    th = rng.normal(size=n_dif)
    resp = (rng.uniform(size=(n_dif, 6)) < sp_special.expit(1.1 * th[:, None])).astype(np.float64)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> tuple[float, Any]:
        bvn = so.multivar.bivariate_normal_cdf(0.5, -0.4, 0.65)
        _ = so.multivar.polychoric_corr(y_ord[:, 0].astype(np.int64), y_ord[:, 1].astype(np.int64))
        _ = so.multivar.tetrachoric_corr(b0, b1, zero_add=0.5)
        _ = so.multivar.polyserial_corr(z[:, 0], y_ord[:, 1].astype(np.int64))
        pm = so.multivar.polychoric_matrix(y_ord, zero_add=0.5)
        _ = so.multivar.mantel_haenszel_dif(resp, focal)
        _ = so.multivar.lr_dif(resp, focal, dif_type="uniform", n_quad=9, max_iter=30)
        return bvn, pm

    so_ms, (so_bvn, so_pm) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    sp_bvn = float(sp_stats.multivariate_normal.cdf([0.5, -0.4], mean=[0.0, 0.0], cov=[[1.0, 0.65], [0.65, 1.0]]))

    r_ms: float | None = None
    err: float | None = abs(so_bvn - sp_bvn)
    with tempfile.TemporaryDirectory() as td:
        p_csv = Path(td) / "poly.csv"
        d_csv = Path(td) / "dif.csv"
        pd.DataFrame(y_ord.astype(int), columns=["y0", "y1", "y2", "y3"]).to_csv(p_csv, index=False)
        pd.DataFrame(resp.astype(int), columns=[f"i{j}" for j in range(6)]).to_csv(d_csv, index=False)
        r_res = _run_r_bench_json(
            f"""
            suppressPackageStartupMessages({{ library(lavaan); library(mirt); library(jsonlite) }})
            dp <- read.csv("{p_csv.as_posix()}")
            dd <- read.csv("{d_csv.as_posix()}")
            grp <- ifelse(seq_len(nrow(dd)) > nrow(dd)/2, "F", "R")
            R0 <- lavCor(dp, ordered = names(dp), output = "cor")
            times_ms <- replicate({repeats}, {{
                t0 <- proc.time()[3]
                invisible(lavCor(dp, ordered = names(dp), output = "cor"))
                mg <- multipleGroup(dd, 1, group = grp, invariance = c("slopes", "intercepts", "free_means", "free_var"), quadpts = 9, TOL = 1e-4, verbose = FALSE)
                invisible(DIF(mg, which.par = "d", items2test = 1:6, verbose = FALSE))
                (proc.time()[3] - t0) * 1000
            }})
            cat("{_JSON_MARKER}\\n")
            cat(toJSON(list(ms = median(times_ms), r01 = as.numeric(R0[1, 2])), auto_unbox = TRUE))
            """
        )
        if r_res is not None:
            r_ms = float(r_res["ms"])
            err = max(err, abs(float(so_pm.corr[0, 1]) - float(r_res["r01"])))

    return BenchRow(
        workload=f"multivar.polychoric+bvn+dif(N={n})",
        oracle_name="R lavaan::lavCor + mirt::DIF + scipy",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 3 Slice 3C Survival & MIRT rival benchmarks")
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
        ("rsf", bench_rsf),
        ("coxnet", bench_coxnet),
        ("turnbull", bench_turnbull),
        ("sem_fiml_wlsmv", bench_sem_fiml_wlsmv),
        ("mirt", bench_mirt),
        ("frailty_aalen_cure_calib", bench_frailty_aalen_cure_calib),
        ("polychoric_dif", bench_polychoric_and_dif),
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
        oms = f"{row.oracle_ms:.3f}ms" if row.oracle_ms is not None else "n/a"
        sms = f"{row.statoxide_ms:.3f}ms" if row.statoxide_ms is not None else "n/a"
        print(
            f"{row.workload:46s} | {row.oracle_name:30s} | "
            f"so={sms} vs rival={oms} ({sp}) | err={err}"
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
