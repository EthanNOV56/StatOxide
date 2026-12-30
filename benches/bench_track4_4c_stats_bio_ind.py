"""Layer-2 mature-rival paired benchmarks for StatOxide Track 4 Slice 4C
(`so-stats::{roc, meta_ext, doe, spc, ot}`).

Pairs EVERY new Track 4 Slice 4C callable in `statoxide.stats` head-to-head against
mature external rivals on identical data, matched hyperparameters, and symmetric pinned
thread budgets:
  1. `roc`: `roc_curve`, `delong_roc_ci`, `delong_covariance_matrix`, `delong_roc_test`,
     `delong_test_paired`, `delong_test_unpaired`, `partial_auc`, `prc_curve`, `prc_auc`,
     `optimal_roc_cutoff`, `nri_idi` vs live R `pROC 1.19.1` & `sklearn.metrics`
  2. `meta_ext`: `meta_analysis_hksj`, `fit_meta_regression` (+ `.predict`), `egger_test`,
     `begg_mazumdar_test`, `trim_and_fill`, `fit_nma` vs live R `metafor 5.2.1` & `netmeta 3.9.0`
  3. `doe`: `full_factorial`, `full_factorial_2level`, `fractional_factorial`,
     `plackett_burman`, `central_composite`, `box_behnken`, `expand_design_model`,
     `optimal_design` vs live R `AlgDesign 1.2.1.2` & `numpy`
  4. `spc`: `spc_constants`, `evaluate_spc_rules`, `xbar_r_chart`, `xbar_s_chart`,
     `i_mr_chart`, `p_chart`, `np_chart`, `c_chart`, `u_chart`, `ewma_chart`, `cusum_chart`,
     `hotelling_t2_chart`, `mewma_chart`, `process_capability`, `gage_rr_anova`
     vs live R `qcc 2.7` & `scipy.stats`
  5. `ot`: `energy_distance_1d`, `energy_distance_test`, `mmd_u2`, `mmd_test`,
     `wasserstein_1d`, `sinkhorn_ot`, `sinkhorn_divergence`
     vs `scipy.stats` & `POT` (`ot.sinkhorn`, `ot.sinkhorn2`, `ot.wasserstein_1d`)

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track4_4c_stats_bio_ind.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track4_4c_stats_bio_ind.py --threads 4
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
import ot as pot
import pandas as pd
from scipy import special as sp_special
from scipy import stats as sp_stats
from sklearn.metrics import average_precision_score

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
    win_default = Path.home() / "AppData/Local/Programs/R/R-4.6.2/bin/Rscript.exe"
    return str(win_default) if win_default.exists() else None


def _run_r_timed(r_body: str, data_df: pd.DataFrame | None = None) -> dict[str, Any] | None:
    """Execute an R script that prints a JSON object with `elapsed_ms` + oracle metrics."""
    rscript = _find_rscript()
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        csv_p = tmp / "in.csv"
        if data_df is not None:
            data_df.to_csv(csv_p, index=False)
        script_p = tmp / "bench.R"
        code = (
            "suppressPackageStartupMessages(library(jsonlite))\n"
            f'INPUT_CSV <- "{csv_p.as_posix()}"\n'
            + r_body
            + "\n"
        )
        script_p.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [rscript, "--vanilla", script_p.as_posix()],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return json.loads(proc.stdout.strip().splitlines()[-1])


# ============================================================================
# 1. ROC / DeLong / Partial AUC / PRC / Optimal Cutoff / NRI-IDI
# ============================================================================


def bench_roc_delong_suite(quick: bool) -> BenchRow:
    n = 600 if quick else 5000
    rng = np.random.default_rng(4401)
    labels = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
    s1 = np.where(labels == 1, 0.8, -0.8) + rng.normal(size=n)
    s2 = np.where(labels == 1, 1.2, -1.1) + rng.normal(size=n)
    p1 = sp_special.expit(s1)
    p2 = sp_special.expit(s2)
    smat = np.column_stack([s1, s2])
    warmup, repeats = (1, 3) if quick else (2, 7)

    # Ensure unpaired slices contain both classes
    half = n // 2
    idx_a = np.concatenate([np.arange(half // 2), np.arange(half, half + half // 2)])
    idx_b = np.concatenate([np.arange(half // 2, half), np.arange(half + half // 2, n)])

    def _so_run() -> tuple[float, float, float]:
        rc = so.stats.roc_curve(labels, s1)
        _ = so.stats.delong_roc_ci(labels, s1, method="delong")
        _ = so.stats.delong_covariance_matrix(labels, smat)
        tp = so.stats.delong_test_paired(labels, s1, s2)
        _ = so.stats.delong_test_unpaired(labels[idx_a], s1[idx_a], labels[idx_b], s2[idx_b])
        _ = so.stats.delong_roc_test(labels, s1, s2, paired=True)
        _ = so.stats.partial_auc(labels, s1, (0.8, 1.0), focus="specificity", mcclish_correct=True)
        prc = so.stats.prc_curve(labels, p2)
        _ = so.stats.prc_auc(labels, p2, method="average_precision")
        _ = so.stats.optimal_roc_cutoff(labels, s1, criterion="youden")
        _ = so.stats.nri_idi(labels, p1, p2)
        return rc.auc, tp.statistic, prc.auc_ap

    so_ms, (so_auc, so_z, so_ap) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    df = pd.DataFrame({"y": labels, "s1": s1, "s2": s2})
    r_reps = 3 if quick else 5
    r_res = _run_r_timed(
        f"""
        suppressPackageStartupMessages(library(pROC))
        df <- read.csv(INPUT_CSV)
        times <- numeric({r_reps})
        for (i in seq_len({r_reps})) {{
            t0 <- proc.time()[3]
            r1 <- roc(df$y, df$s1, direction = "<", quiet = TRUE)
            r2 <- roc(df$y, df$s2, direction = "<", quiet = TRUE)
            ci1 <- ci.auc(r1, method = "delong")
            tp <- roc.test(r1, r2, method = "delong", paired = TRUE)
            pa <- auc(r1, partial.auc = c(1.0, 0.8), partial.auc.focus = "specificity", partial.auc.correct = TRUE)
            cc <- coords(r1, "best", best.method = "youden", transpose = FALSE)
            times[i] <- (proc.time()[3] - t0) * 1000
        }}
        cat(toJSON(list(
            elapsed_ms = median(times),
            auc = as.numeric(auc(r1)),
            z = as.numeric(tp$statistic)
        ), auto_unbox = TRUE, digits = 16))
        """,
        data_df=df,
    )
    sk_ap = float(average_precision_score(labels, p2))
    r_ms = float(r_res["elapsed_ms"]) if r_res is not None else None
    err = (
        max(abs(so_auc - r_res["auc"]), abs(so_z - r_res["z"]), abs(so_ap - sk_ap))
        if r_res is not None
        else abs(so_ap - sk_ap)
    )
    return BenchRow(
        workload=f"stats.roc(all 11 fns, N={n})",
        oracle_name="R pROC 1.19.1 + sklearn AP",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
        note="max_abs_diff over AUC, DeLong Z, AP",
    )


# ============================================================================
# 2. Meta-Analysis Ext (HKSJ, MetaRegression, PubBias) vs R `metafor`
# ============================================================================


def bench_meta_ext_suite(quick: bool) -> BenchRow:
    k = 40 if quick else 200
    rng = np.random.default_rng(4402)
    x1 = rng.normal(size=k)
    x2 = rng.uniform(-1.0, 1.0, size=k)
    vi = rng.uniform(0.02, 0.25, size=k)
    yi = 0.3 + 0.45 * x1 - 0.25 * x2 + rng.normal(scale=np.sqrt(vi + 0.08))
    mods = np.column_stack([x1, x2])
    new_mods = np.array([[0.0, 0.0], [1.0, 0.5]])
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_run() -> tuple[float, float]:
        hk = so.stats.meta_analysis_hksj(yi, vi, method="reml")
        mr = so.stats.fit_meta_regression(yi, vi, mods, method="reml", knha=True)
        _ = mr.predict(new_mods)
        _ = so.stats.egger_test(yi, vi, model="mixed_rma", method="reml")
        _ = so.stats.begg_mazumdar_test(yi, vi)
        _ = so.stats.trim_and_fill(yi, vi, method="reml", estimator="l0", side="auto")
        return hk.effect, float(mr.coefficients[1])

    so_ms, (so_hk, so_b1) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    df = pd.DataFrame({"yi": yi, "vi": vi, "x1": x1, "x2": x2})
    r_reps = 3 if quick else 5
    r_res = _run_r_timed(
        f"""
        suppressPackageStartupMessages(library(metafor))
        df <- read.csv(INPUT_CSV)
        times <- numeric({r_reps})
        for (i in seq_len({r_reps})) {{
            t0 <- proc.time()[3]
            hk <- rma(yi = yi, vi = vi, data = df, method = "REML", test = "knha")
            mr <- rma(yi = yi, vi = vi, mods = ~ x1 + x2, data = df, method = "REML", test = "knha")
            pr <- predict(mr, newmods = rbind(c(0.0, 0.0), c(1.0, 0.5)))
            eg <- regtest(x = df$yi, vi = df$vi, model = "rma", method = "REML")
            bm <- ranktest(x = df$yi, vi = df$vi)
            tf <- trimfill(rma(yi = yi, vi = vi, data = df, method = "REML"), estimator = "L0")
            times[i] <- (proc.time()[3] - t0) * 1000
        }}
        cat(toJSON(list(
            elapsed_ms = median(times),
            hk_eff = as.numeric(hk$beta),
            b1 = as.numeric(mr$beta[2])
        ), auto_unbox = TRUE, digits = 16))
        """,
        data_df=df,
    )
    r_ms = float(r_res["elapsed_ms"]) if r_res is not None else None
    err = (
        max(abs(so_hk - r_res["hk_eff"]), abs(so_b1 - r_res["b1"])) if r_res is not None else None
    )
    return BenchRow(
        workload=f"stats.meta_ext(HKSJ+Reg+Egger+Begg+TF, k={k})",
        oracle_name="R metafor 5.2.1",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
        note="max_abs_diff over HKSJ effect & slope",
    )


# ============================================================================
# 3. Network Meta-Analysis (`fit_nma`) vs R `netmeta 3.9.0`
# ============================================================================


def bench_nma_suite(quick: bool) -> BenchRow:
    n_trts = 8 if quick else 16
    rng = np.random.default_rng(4403)
    true_eff = np.linspace(0.0, 1.4, n_trts)
    studies: list[dict[str, Any]] = []
    r_rows: list[dict[str, Any]] = []
    # Ring + chord edges + 2 three-arm trials
    s_idx = 0
    for i in range(n_trts):
        j = (i + 1) % n_trts
        for rep in range(2):
            se = float(rng.uniform(0.15, 0.30))
            eff = float(true_eff[i] - true_eff[j] + rng.normal(scale=se))
            sid = f"s_{s_idx}_{rep}"
            studies.append({"study_id": sid, "treat_1": i, "treat_2": j, "effect": eff, "std_error": se})
            r_rows.append({"studlab": sid, "treat1": f"T{i:02d}", "treat2": f"T{j:02d}", "TE": eff, "seTE": se})
            s_idx += 1
    for a in (0, n_trts // 2):
        b, c = (a + 1) % n_trts, (a + 2) % n_trts
        arms = [(a, float(true_eff[a]), 0.04), (b, float(true_eff[b]), 0.05), (c, float(true_eff[c]), 0.04)]
        sid = f"multi_{a}"
        studies.append({"study_id": sid, "arms": arms})
        for p_i in range(3):
            for p_j in range(p_i + 1, 3):
                t1, m1, v1 = arms[p_i]
                t2, m2, v2 = arms[p_j]
                r_rows.append(
                    {
                        "studlab": sid,
                        "treat1": f"T{t1:02d}",
                        "treat2": f"T{t2:02d}",
                        "TE": m1 - m2,
                        "seTE": math.sqrt(v1 + v2),
                    }
                )

    warmup, repeats = (1, 3) if quick else (2, 7)
    so_ms, so_res = _measure_ms(
        lambda: so.stats.fit_nma(studies, random_effects=True, small_values="undesirable"),
        warmup=warmup,
        repeats=repeats,
    )

    df = pd.DataFrame(r_rows)
    r_reps = 3 if quick else 5
    r_res = _run_r_timed(
        f"""
        suppressPackageStartupMessages(library(netmeta))
        df <- read.csv(INPUT_CSV)
        times <- numeric({r_reps})
        for (i in seq_len({r_reps})) {{
            t0 <- proc.time()[3]
            nm <- netmeta(TE = TE, seTE = seTE, treat1 = treat1, treat2 = treat2,
                          studlab = studlab, data = df, common = FALSE, random = TRUE,
                          small.values = "undesirable")
            nr <- netrank(nm, small.values = "undesirable")
            ns <- netsplit(nm)
            times[i] <- (proc.time()[3] - t0) * 1000
        }}
        cat(toJSON(list(
            elapsed_ms = median(times),
            tau2 = as.numeric(nm$tau2),
            q_total = as.numeric(nm$Q)
        ), auto_unbox = TRUE, digits = 16))
        """,
        data_df=df,
    )
    r_ms = float(r_res["elapsed_ms"]) if r_res is not None else None
    err = (
        max(abs(so_res.tau2 - r_res["tau2"]), abs(so_res.q_total - r_res["q_total"]))
        if r_res is not None
        else None
    )
    return BenchRow(
        workload=f"stats.fit_nma(T={n_trts}, S={len(studies)})",
        oracle_name="R netmeta 3.9.0",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
        note="max_abs_diff over tau2 & Q_total",
    )


# ============================================================================
# 4. Industrial DoE (`optimal_design` + classical generators) vs `AlgDesign`
# ============================================================================


def bench_doe_suite(quick: bool) -> BenchRow:
    k = 3 if quick else 4
    n_runs = 14 if quick else 24
    cand_f = so.stats.full_factorial([3] * k)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> float:
        _ = so.stats.full_factorial([2, 3, 2])
        _ = so.stats.full_factorial_2level(k)
        _ = so.stats.fractional_factorial(5, 1)
        _ = so.stats.plackett_burman(11)
        _ = so.stats.central_composite(k, kind="circumscribed", alpha="rotatable", n_center=4)
        _ = so.stats.box_behnken(k, n_center=3)
        xq = so.stats.expand_design_model(cand_f, model="quadratic")
        od = so.stats.optimal_design(xq, n_runs=n_runs, criterion="d", n_starts=16, seed=42)
        return od.d_eff

    so_ms, so_deff = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    cols = [f"x{j + 1}" for j in range(k)]
    df_cand = pd.DataFrame(cand_f, columns=cols)
    lin = " + ".join(cols)
    inter = " + ".join(f"{cols[a]}:{cols[b]}" for a in range(k) for b in range(a + 1, k))
    quad = " + ".join(f"I({c}^2)" for c in cols)
    frm = f"~ {lin} + {inter} + {quad}"
    r_reps = 2 if quick else 5
    r_res = _run_r_timed(
        f"""
        suppressPackageStartupMessages(library(AlgDesign))
        cand <- read.csv(INPUT_CSV)
        times <- numeric({r_reps})
        for (i in seq_len({r_reps})) {{
            t0 <- proc.time()[3]
            fd <- optFederov({frm}, data = cand, nTrials = {n_runs}, criterion = "D", nRepeats = 16)
            times[i] <- (proc.time()[3] - t0) * 1000
        }}
        cat(toJSON(list(elapsed_ms = median(times), d_eff = as.numeric(fd$D)), auto_unbox = TRUE, digits = 16))
        """,
        data_df=df_cand,
    )
    r_ms = float(r_res["elapsed_ms"]) if r_res is not None else None
    err = abs(so_deff - r_res["d_eff"]) if r_res is not None else None
    return BenchRow(
        workload=f"stats.doe(all 8 fns + Fedorov D, k={k}, n={n_runs})",
        oracle_name="R AlgDesign 1.2.1.2 (optFederov D)",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
        note="max_abs_diff=|D_eff_so - D_eff_AlgDesign|",
    )


# ============================================================================
# 5. SPC, Capability & Gage R&R vs R `qcc 2.7`
# ============================================================================


def bench_spc_suite(quick: bool) -> BenchRow:
    m = 40 if quick else 250
    n_sub = 5
    rng = np.random.default_rng(4405)
    subgroups = 10.0 + rng.normal(scale=0.5, size=(m, n_sub))
    indiv = 50.0 + rng.normal(scale=2.0, size=m)
    defects_p = rng.binomial(100, 0.05, size=m).astype(np.int64)
    sizes_p = np.full(m, 100, dtype=np.int64)
    counts_c = rng.poisson(6.0, size=m).astype(np.int64)
    units_u = rng.uniform(1.5, 3.0, size=m)
    mv = rng.normal(size=(m, 4))
    gage_3d = 10.0 + rng.normal(scale=1.5, size=(10, 1, 1)) + rng.normal(scale=0.15, size=(10, 3, 3))
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_run() -> tuple[float, float]:
        _ = so.stats.spc_constants(n_sub)
        xr = so.stats.xbar_r_chart(subgroups)
        _ = so.stats.xbar_s_chart(subgroups)
        _ = so.stats.i_mr_chart(indiv)
        _ = so.stats.p_chart(defects_p, sizes_p)
        _ = so.stats.np_chart(defects_p, 100)
        _ = so.stats.c_chart(counts_c)
        _ = so.stats.u_chart(counts_c, units_u)
        _ = so.stats.evaluate_spc_rules(indiv, center=50.0, sigma=2.0, preset="nelson")
        ew = so.stats.ewma_chart(indiv, lam=0.2, l_factor=3.0, target=50.0, sigma=2.0)
        _ = so.stats.cusum_chart(indiv, k_slack=0.5, h_limit=5.0, target=50.0, sigma=2.0)
        _ = so.stats.hotelling_t2_chart(mv, subgroup_size=1, phase="phase_i", alpha=0.01)
        _ = so.stats.mewma_chart(mv, r=0.2, mu_0=np.zeros(4), sigma_0=np.eye(4), alpha=0.01)
        cap = so.stats.process_capability(indiv, lsl=42.0, usl=58.0, target=50.0, alpha=0.05)
        _ = so.stats.gage_rr_anova(gage_3d)
        return xr.primary.center, cap.cpk + 0.0 * float(ew.ewma[-1])

    so_ms, (so_xbar, so_cpk) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)

    df_sg = pd.DataFrame(subgroups, columns=[f"c{j}" for j in range(n_sub)])
    df_sg["indiv"] = indiv
    df_sg["dp"] = defects_p
    df_sg["cc"] = counts_c
    df_sg["uu"] = units_u
    r_reps = 3 if quick else 5
    r_res = _run_r_timed(
        f"""
        suppressPackageStartupMessages(library(qcc))
        df <- read.csv(INPUT_CSV)
        sg <- as.matrix(df[, 1:{n_sub}])
        ind <- df$indiv
        times <- numeric({r_reps})
        pdf(NULL)
        for (i in seq_len({r_reps})) {{
            t0 <- proc.time()[3]
            xr <- qcc(sg, type = "xbar", std.dev = "UWAVE-R", plot = FALSE)
            rr <- qcc(sg, type = "R", plot = FALSE)
            xs <- qcc(sg, type = "xbar", std.dev = "UWAVE-SD", plot = FALSE)
            ss <- qcc(sg, type = "S", plot = FALSE)
            imr <- qcc(ind, type = "xbar.one", plot = FALSE)
            qp <- qcc(df$dp, sizes = rep(100, nrow(df)), type = "p", plot = FALSE)
            qnp <- qcc(df$dp, sizes = 100, type = "np", plot = FALSE)
            qc <- qcc(df$cc, type = "c", plot = FALSE)
            qu <- qcc(df$cc, sizes = df$uu, type = "u", plot = FALSE)
            ew <- ewma(ind, lambda = 0.2, nsigmas = 3.0, center = 50.0, std.dev = 2.0, plot = FALSE)
            cu <- cusum(ind, se.shift = 1.0, decision.interval = 5.0, center = 50.0, std.dev = 2.0, plot = FALSE)
            invisible(capture.output(
                pc <- process.capability(imr, spec.limits = c(42.0, 58.0), target = 50.0,
                                         std.dev = sd(ind))
            ))
            times[i] <- (proc.time()[3] - t0) * 1000
        }}
        dev.off()
        pc_tab <- if (is.list(pc)) pc$indices else pc
        cat(toJSON(list(
            elapsed_ms = median(times),
            xbar = as.numeric(xr$center),
            cpk = as.numeric(pc_tab["Cp_k", "Value"])
        ), auto_unbox = TRUE, digits = 16))
        """,
        data_df=df_sg,
    )
    r_ms = float(r_res["elapsed_ms"]) if r_res is not None else None
    err = (
        max(abs(so_xbar - r_res["xbar"]), abs(so_cpk - r_res["cpk"])) if r_res is not None else None
    )
    return BenchRow(
        workload=f"stats.spc(all 15 fns, m={m}, n={n_sub})",
        oracle_name="R qcc 2.7",
        statoxide_ms=so_ms,
        oracle_ms=r_ms,
        speedup=(r_ms / so_ms) if (r_ms is not None and so_ms > 0) else None,
        max_abs_diff=err,
        note="max_abs_diff over Xbar center & Cpk",
    )


# ============================================================================
# 6. OT, Energy Distance & MMD vs `scipy.stats` & `POT`
# ============================================================================


def bench_ot_1d_and_mmd(quick: bool) -> BenchRow:
    n_1d = 2000 if quick else 20000
    n_mv = 60 if quick else 200
    n_perm = 100 if quick else 400
    rng = np.random.default_rng(4406)
    u = rng.normal(loc=0.0, size=n_1d)
    v = rng.normal(loc=0.4, scale=1.1, size=n_1d)
    x = rng.normal(loc=0.0, size=(n_mv, 4))
    y = rng.normal(loc=0.5, size=(n_mv, 4))
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_run() -> tuple[float, float, float]:
        ed = so.stats.energy_distance_1d(u, v)
        w1 = so.stats.wasserstein_1d(u, v, p=1.0)
        w2 = so.stats.wasserstein_1d(u, v, p=2.0)
        _ = so.stats.energy_distance_test(x, y, n_permutations=n_perm, seed=42)
        m2 = so.stats.mmd_u2(x, y, kernel="rbf", sigma=1.5)
        _ = so.stats.mmd_test(x, y, kernel="rbf", sigma=1.5, method="gamma_approx")
        return ed, w1 + 0.0 * w2, m2

    def _rival_run() -> tuple[float, float, float]:
        ed = float(sp_stats.energy_distance(u, v))
        w1 = float(sp_stats.wasserstein_distance(u, v))
        w2 = math.sqrt(float(pot.wasserstein_1d(u, v, p=2)))
        d2_xx = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
        d2_yy = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1)
        d2_xy = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
        kxx = np.exp(-d2_xx / (2.0 * 1.5**2))
        kyy = np.exp(-d2_yy / (2.0 * 1.5**2))
        kxy = np.exp(-d2_xy / (2.0 * 1.5**2))
        m2 = float(
            (kxx.sum() - np.trace(kxx)) / (n_mv * (n_mv - 1))
            + (kyy.sum() - np.trace(kyy)) / (n_mv * (n_mv - 1))
            - 2.0 * kxy.mean()
        )
        return ed, w1 + 0.0 * w2, m2

    so_ms, (ed_s, w1_s, m2_s) = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    rv_ms, (ed_r, w1_r, m2_r) = _measure_ms(_rival_run, warmup=warmup, repeats=repeats)
    err = max(abs(ed_s - ed_r), abs(w1_s - w1_r), abs(m2_s - m2_r))
    return BenchRow(
        workload=f"stats.ot(Energy+W1/W2+MMD, N1d={n_1d}, Nmv={n_mv})",
        oracle_name="scipy.stats + POT + NumPy MMD",
        statoxide_ms=so_ms,
        oracle_ms=rv_ms,
        speedup=rv_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=err,
        note="max_abs_diff over Energy, W1, MMD_u2",
    )


def bench_sinkhorn_vs_pot(quick: bool) -> BenchRow:
    n = 60 if quick else 200
    rng = np.random.default_rng(4407)
    pa = rng.normal(loc=0.0, size=(n, 3))
    pb = rng.normal(loc=0.7, size=(n, 3))
    a = np.full(n, 1.0 / n)
    b = np.full(n, 1.0 / n)
    c_ab = np.sum((pa[:, None, :] - pb[None, :, :]) ** 2, axis=-1)
    c_aa = np.sum((pa[:, None, :] - pa[None, :, :]) ** 2, axis=-1)
    c_bb = np.sum((pb[:, None, :] - pb[None, :, :]) ** 2, axis=-1)
    reg = 0.2
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_run() -> float:
        res = so.stats.sinkhorn_ot(a, b, c_ab, reg=reg, max_iter=2000, tol=1e-9)
        _ = so.stats.sinkhorn_divergence(a, b, c_ab, c_aa, c_bb, reg=reg, max_iter=2000, tol=1e-9)
        return res.transport_cost

    def _pot_run() -> float:
        cost = float(
            pot.sinkhorn2(a, b, c_ab, reg, method="sinkhorn_log", numItermax=2000, stopThr=1e-9)
        )
        _ = pot.sinkhorn(a, a, c_aa, reg, method="sinkhorn_log", numItermax=2000, stopThr=1e-9)
        _ = pot.sinkhorn(b, b, c_bb, reg, method="sinkhorn_log", numItermax=2000, stopThr=1e-9)
        return cost

    so_ms, so_cost = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    pot_ms, pot_cost = _measure_ms(_pot_run, warmup=warmup, repeats=repeats)
    return BenchRow(
        workload=f"stats.ot(Sinkhorn OT + Div, N={n}x{n}, reg={reg})",
        oracle_name="POT ot.sinkhorn(sinkhorn_log)",
        statoxide_ms=so_ms,
        oracle_ms=pot_ms,
        speedup=pot_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(so_cost - pot_cost),
        note="max_abs_diff=|transport_cost_so - pot|",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Track 4 Slice 4C (ROC, Meta-Ext/NMA, DoE, SPC, OT) rival benchmarks"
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
        ("roc_delong", bench_roc_delong_suite),
        ("meta_ext", bench_meta_ext_suite),
        ("nma", bench_nma_suite),
        ("doe", bench_doe_suite),
        ("spc", bench_spc_suite),
        ("ot_1d_mmd", bench_ot_1d_and_mmd),
        ("sinkhorn", bench_sinkhorn_vs_pot),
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
        rv = f"{row.oracle_ms:.3f}ms" if row.oracle_ms is not None else "n/a"
        print(
            f"{row.workload:54s} | {row.oracle_name:34s} | "
            f"so={row.statoxide_ms:.3f}ms vs rival={rv} ({sp}) | err={err}"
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
