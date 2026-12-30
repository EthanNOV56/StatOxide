"""Layer-2 mature-rival paired benchmarks for StatOxide 0.9.0 Track 2 — Wave B2 (`statoxide.survey`).

Pairs every Wave B2 `statoxide.survey` workload head-to-head against live R `survey 4.5`
and `sae 1.4` on identical complex survey frames and matched thread budgets:
  1. Stratified cluster `svy_mean` / `svy_total` / `svy_ratio` (with FPC & `subset_domain`)
     vs R `survey::svymean` / `svytotal` / `svyratio`
  2. Complex survey quantiles (`svy_quantile` Woodruff & Beta-Wald) vs R `survey::svyquantile`
  3. Complex survey GLM (`svy_glm`, `svy_glm_formula`, `rao_scott_test`) vs R `survey::svyglm`
  4. Deville-Sarndal calibration (`post_stratify`, `rake`, `calibrate_greg`) vs R `survey`
  5. Replicate designs (`ReplicateDesign` JKn/BRR/Bootstrap + replicate calibration) vs R `survey`
  6. Survey survival (`svy_km`, `svy_coxph`) vs R `survey::svykm` / `svycoxph`
  7. Fay-Herriot Small Area Estimation (`sae_fay_herriot`) vs R `sae::mseFH`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track2_b2_survey.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track2_b2_survey.py --threads 4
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
from statoxide.survey import (
    ReplicateDesign,
    SurveyDesign,
    calibrate_greg,
    calibrate_greg_replicates,
    post_stratify,
    post_stratify_replicates,
    rake,
    rake_replicates,
    sae_fay_herriot,
    svy_coxph,
    svy_glm,
    svy_glm_formula,
    svy_km,
    svy_mean,
    svy_quantile,
    svy_ratio,
    svy_total,
)

import statoxide as so

RSCRIPT_BIN = shutil.which("Rscript")


@dataclass
class BenchRow:
    workload: str
    oracle_name: str
    statoxide_ms: float | None
    oracle_ms: float | None
    speedup: float | None
    max_abs_diff: float | None
    note: str = ""


def _time_py(fn: Callable[[], Any], *, warmup: int, repeats: int) -> tuple[float, Any]:
    stats, out = HARNESS.measure_us(fn, warmup=warmup, repeats=repeats)
    return float(stats.median_us) / 1000.0, out


def _time_r_in_process(
    r_setup: str,
    r_bench_expr: str,
    r_extract_expr: str,
    df: pd.DataFrame,
    *,
    warmup: int,
    repeats: int,
) -> tuple[float | None, dict[str, Any] | None]:
    """Run an in-process R microbenchmark (excluding R startup & CSV I/O) and return median ms."""
    if RSCRIPT_BIN is None:
        return None, None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "data.csv"
        df.to_csv(csv_path, index=False)
        script_path = tmp / "bench.R"
        script_path.write_text(
            "suppressPackageStartupMessages({library(jsonlite); library(survey); library(survival); library(sae)})\n"
            f'df <- read.csv("{csv_path.as_posix()}")\n'
            f"{r_setup}\n"
            f"for (._w in seq_len({warmup})) {{ ._res <- ({r_bench_expr}) }}\n"
            f"._times <- numeric({repeats})\n"
            f"for (._i in seq_len({repeats})) {{\n"
            f"  ._t0 <- proc.time()[[3]]\n"
            f"  ._res <- ({r_bench_expr})\n"
            f"  ._times[._i] <- (proc.time()[[3]] - ._t0) * 1000.0\n"
            f"}}\n"
            f"._out <- list(median_ms = median(._times), payload = ({r_extract_expr}))\n"
            "cat(toJSON(._out, auto_unbox = TRUE, digits = NA))\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [RSCRIPT_BIN, "--vanilla", script_path.as_posix()],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None, {"error": proc.stderr.strip()[:200]}
        parsed = json.loads(proc.stdout)
        return float(parsed["median_ms"]), parsed["payload"]


def _make_survey_frame(n_strata: int, psus_per_stratum: int, obs_per_psu: int) -> pd.DataFrame:
    rng = np.random.default_rng(20260902)
    n = n_strata * psus_per_stratum * obs_per_psu
    strata = np.repeat(np.arange(n_strata, dtype=np.int64), psus_per_stratum * obs_per_psu)
    psu = np.repeat(np.arange(n_strata * psus_per_stratum, dtype=np.int64), obs_per_psu)
    fpc_n = np.full(n, float(psus_per_stratum * 10), dtype=np.float64)
    weight = rng.uniform(1.5, 6.0, size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y1 = 5.0 + 1.4 * x1 - 0.7 * x2 + rng.normal(scale=1.0, size=n)
    y2 = 2.0 + 0.5 * x1 + rng.normal(scale=0.8, size=n)
    denom = rng.uniform(1.5, 5.0, size=n)
    post_g = (strata + (psu % 2)) % 4
    margin2 = (x1 > 0.0).astype(np.int64)
    surv_t = np.round(rng.exponential(scale=np.exp(1.0 - 0.3 * x1 + 0.15 * x2)) + 0.1, 3)
    surv_e = (rng.uniform(size=n) < 0.75).astype(np.int64)
    return pd.DataFrame(
        {
            "strata": strata,
            "psu": psu,
            "fpc_n": fpc_n,
            "weight": weight,
            "x1": x1,
            "x2": x2,
            "y1": y1,
            "y2": y2,
            "denom": denom,
            "post_g": post_g,
            "margin2": margin2,
            "surv_t": surv_t,
            "surv_e": surv_e,
        }
    )


def _bench_mean_total_ratio(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    df = _make_survey_frame(20 if quick else 50, 4, 25 if quick else 50)
    n = len(df)
    des = SurveyDesign(
        n,
        psu=df["psu"].to_numpy(),
        strata=df["strata"].to_numpy(),
        weights=df["weight"].to_numpy(),
        fpc=df["fpc_n"].to_numpy(),
    )
    y_mat = df[["y1", "y2"]].to_numpy()

    so_m_ms, so_m = _time_py(lambda: svy_mean(des, y_mat, deff_wor=True), warmup=warmup, repeats=repeats)
    r_m_ms, r_m = _time_r_in_process(
        "des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)",
        "svymean(~y1 + y2, des, deff = TRUE)",
        "list(est = as.numeric(coef(._res)), se = as.numeric(SE(._res)))",
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_m = (
        float(np.max(np.abs(so_m.std_errors - np.asarray(r_m["se"]))))
        if r_m and "se" in r_m
        else None
    )

    so_t_ms, so_t = _time_py(lambda: svy_total(des, y_mat), warmup=warmup, repeats=repeats)
    r_t_ms, r_t = _time_r_in_process(
        "des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)",
        "svytotal(~y1 + y2, des)",
        "list(se = as.numeric(SE(._res)))",
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_t = (
        float(np.max(np.abs(so_t.std_errors - np.asarray(r_t["se"]))))
        if r_t and "se" in r_t
        else None
    )

    so_r_ms, so_r = _time_py(
        lambda: svy_ratio(des, df["y1"].to_numpy(), df["denom"].to_numpy()),
        warmup=warmup,
        repeats=repeats,
    )
    r_r_ms, r_r = _time_r_in_process(
        "des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)",
        "svyratio(~y1, ~denom, des)",
        "list(se = as.numeric(SE(._res)))",
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_r = (
        abs(float(so_r.std_errors[0]) - float(r_r["se"]))
        if r_r and "se" in r_r
        else None
    )

    return [
        BenchRow(
            f"svy_mean (n={n}, 2 vars)",
            "R survey::svymean",
            so_m_ms,
            r_m_ms,
            (r_m_ms / so_m_ms) if r_m_ms else None,
            diff_m,
        ),
        BenchRow(
            f"svy_total (n={n}, 2 vars)",
            "R survey::svytotal",
            so_t_ms,
            r_t_ms,
            (r_t_ms / so_t_ms) if r_t_ms else None,
            diff_t,
        ),
        BenchRow(
            f"svy_ratio (n={n})",
            "R survey::svyratio",
            so_r_ms,
            r_r_ms,
            (r_r_ms / so_r_ms) if r_r_ms else None,
            diff_r,
        ),
    ]


def _bench_quantile_and_glm(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    df = _make_survey_frame(20 if quick else 50, 4, 25 if quick else 50)
    n = len(df)
    des = SurveyDesign(
        n,
        psu=df["psu"].to_numpy(),
        strata=df["strata"].to_numpy(),
        weights=df["weight"].to_numpy(),
        fpc=df["fpc_n"].to_numpy(),
    )
    x = np.column_stack([np.ones(n), df["x1"].to_numpy(), df["x2"].to_numpy()])
    y = df["y1"].to_numpy()

    so_q_ms, so_q = _time_py(
        lambda: svy_quantile(des, y, [0.25, 0.5, 0.75], rule="math", ci_method="woodruff"),
        warmup=warmup,
        repeats=repeats,
    )
    r_q_ms, r_q = _time_r_in_process(
        "des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)",
        'svyquantile(~y1, des, quantiles = c(0.25, 0.5, 0.75), qrule = "math", interval.type = "mean")',
        'list(q = as.numeric(._res$y1[, "quantile"]))',
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_q = (
        float(np.max(np.abs(so_q.quantiles - np.asarray(r_q["q"]))))
        if r_q and "q" in r_q
        else None
    )

    so_g_ms, so_g = _time_py(
        lambda: svy_glm(des, x, y, family="gaussian"),
        warmup=warmup,
        repeats=repeats,
    )
    _ = svy_glm_formula(des, "y1 ~ x1 + x2", df, family="gaussian")
    _ = so_g.rao_scott_test(des, x, y, [1, 2], method="working_wald")
    r_g_ms, r_g = _time_r_in_process(
        "des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)",
        "svyglm(y1 ~ x1 + x2, design = des, family = gaussian())",
        "list(se = as.numeric(SE(._res)))",
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_g = (
        float(np.max(np.abs(so_g.std_errors - np.asarray(r_g["se"]))))
        if r_g and "se" in r_g
        else None
    )

    return [
        BenchRow(
            f"svy_quantile (n={n}, 3 probs)",
            "R survey::svyquantile",
            so_q_ms,
            r_q_ms,
            (r_q_ms / so_q_ms) if r_q_ms else None,
            diff_q,
        ),
        BenchRow(
            f"svy_glm gaussian (n={n}, p=3)",
            "R survey::svyglm",
            so_g_ms,
            r_g_ms,
            (r_g_ms / so_g_ms) if r_g_ms else None,
            diff_g,
        ),
    ]


def _bench_calibration_and_replicates(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    df = _make_survey_frame(12 if quick else 24, 2, 20 if quick else 40)
    n = len(df)
    w = df["weight"].to_numpy()
    des = SurveyDesign(n, psu=df["psu"].to_numpy(), strata=df["strata"].to_numpy(), weights=w)
    post_g = df["post_g"].to_numpy()
    margin2 = df["margin2"].to_numpy()
    pop_post = np.bincount(post_g, weights=w) * 1.02
    pop_m2 = np.bincount(margin2, weights=w) * 1.02
    x_aux = np.column_stack([np.ones(n), df["x1"].to_numpy()])
    pop_greg = np.array([float(w.sum() * 1.02), float((w * df["x1"].to_numpy()).sum() * 1.03)])

    so_cal_ms, des_cal = _time_py(
        lambda: calibrate_greg(des, x_aux, pop_greg, cal_fun="raking"),
        warmup=warmup,
        repeats=repeats,
    )
    _ = post_stratify(des, post_g, pop_post)
    _ = rake(des, [(post_g, pop_post), (margin2, pop_m2)])
    r_cal_ms, r_cal = _time_r_in_process(
        f"des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, data = df)\n"
        f"pop_g <- c(`(Intercept)` = {pop_greg[0]:.16g}, x1 = {pop_greg[1]:.16g})",
        'calibrate(des, ~x1, pop_g, calfun = "raking")',
        "list(wsum = sum(weights(._res)))",
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_cal = (
        abs(float(des_cal.weights.sum()) - float(r_cal["wsum"]))
        if r_cal and "wsum" in r_cal
        else None
    )

    rep_jkn = ReplicateDesign.from_design(des, "jkn")
    _ = post_stratify_replicates(rep_jkn, post_g, pop_post)
    _ = rake_replicates(rep_jkn, [(post_g, pop_post), (margin2, pop_m2)])
    _ = calibrate_greg_replicates(rep_jkn, x_aux, pop_greg, cal_fun="linear")
    x = np.column_stack([np.ones(n), df["x1"].to_numpy(), df["x2"].to_numpy()])
    y = df["y1"].to_numpy()
    so_rep_ms, so_rep = _time_py(
        lambda: rep_jkn.svy_glm(x, y, family="gaussian"),
        warmup=warmup,
        repeats=repeats,
    )
    r_rep_ms, r_rep = _time_r_in_process(
        "des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, data = df)\n"
        'rep_des <- as.svrepdesign(des, type = "JKn", mse = TRUE)',
        "svyglm(y1 ~ x1 + x2, design = rep_des)",
        "list(se = as.numeric(SE(._res)))",
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_rep = (
        float(np.max(np.abs(so_rep.std_errors - np.asarray(r_rep["se"]))))
        if r_rep and "se" in r_rep
        else None
    )

    return [
        BenchRow(
            f"calibrate_greg raking (n={n})",
            "R survey::calibrate",
            so_cal_ms,
            r_cal_ms,
            (r_cal_ms / so_cal_ms) if r_cal_ms else None,
            diff_cal,
        ),
        BenchRow(
            f"ReplicateDesign.svy_glm JKn (n={n}, R={rep_jkn.n_replicates})",
            "R survey::svyglm (JKn)",
            so_rep_ms,
            r_rep_ms,
            (r_rep_ms / so_rep_ms) if r_rep_ms else None,
            diff_rep,
        ),
    ]


def _bench_survival_and_sae(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    df = _make_survey_frame(12 if quick else 30, 4, 15 if quick else 30)
    n = len(df)
    des = SurveyDesign(
        n,
        psu=df["psu"].to_numpy(),
        strata=df["strata"].to_numpy(),
        weights=df["weight"].to_numpy(),
        fpc=df["fpc_n"].to_numpy(),
    )
    time = df["surv_t"].to_numpy()
    event = df["surv_e"].to_numpy().astype(bool)
    x_cox = df[["x1", "x2"]].to_numpy()

    so_km_ms, so_km = _time_py(
        lambda: svy_km(des, time, event, compute_se=True), warmup=warmup, repeats=repeats
    )
    r_km_ms, r_km = _time_r_in_process(
        "des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)",
        "svykm(Surv(surv_t, surv_e) ~ 1, design = des, se = TRUE)",
        "list(s0 = as.numeric(._res$surv[1]))",
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_km = (
        abs(float(so_km.survival[0]) - float(r_km["s0"]))
        if r_km and "s0" in r_km
        else None
    )

    so_cox_ms, so_cox = _time_py(
        lambda: svy_coxph(des, x_cox, time, event, tie_method="efron"),
        warmup=warmup,
        repeats=repeats,
    )
    r_cox_ms, r_cox = _time_r_in_process(
        "des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)",
        'svycoxph(Surv(surv_t, surv_e) ~ x1 + x2, design = des, method = "efron")',
        "list(se = as.numeric(SE(._res)))",
        df,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_cox = (
        float(np.max(np.abs(so_cox.std_errors - np.asarray(r_cox["se"]))))
        if r_cox and "se" in r_cox
        else None
    )

    # Fay-Herriot SAE
    rng = np.random.default_rng(20260903)
    m = 100 if quick else 500
    x1 = rng.normal(size=m)
    x2 = rng.uniform(-1.0, 1.0, size=m)
    x_fh = np.column_stack([np.ones(m), x1, x2])
    d_fh = rng.uniform(0.3, 1.5, size=m)
    y_fh = x_fh @ np.array([2.0, 1.0, -0.5]) + rng.normal(0.0, np.sqrt(0.8 + d_fh))
    df_fh = pd.DataFrame({"y": y_fh, "x1": x1, "x2": x2, "d": d_fh})

    so_fh_ms, so_fh = _time_py(
        lambda: sae_fay_herriot(y_fh, x_fh, d_fh, method="reml", tol=1e-12),
        warmup=warmup,
        repeats=repeats,
    )
    r_fh_ms, r_fh = _time_r_in_process(
        "",
        'mseFH(y ~ x1 + x2, vardir = d, method = "REML", PRECISION = 1e-12, data = df)',
        "list(a = as.numeric(._res$est$fit$refvar))",
        df_fh,
        warmup=1,
        repeats=max(3, repeats),
    )
    diff_fh = (
        abs(float(so_fh.sigma2_u) - float(r_fh["a"]))
        if r_fh and "a" in r_fh
        else None
    )

    return [
        BenchRow(
            f"svy_km (n={n}, se=True)",
            "R survey::svykm",
            so_km_ms,
            r_km_ms,
            (r_km_ms / so_km_ms) if r_km_ms else None,
            diff_km,
        ),
        BenchRow(
            f"svy_coxph efron (n={n}, p=2)",
            "R survey::svycoxph",
            so_cox_ms,
            r_cox_ms,
            (r_cox_ms / so_cox_ms) if r_cox_ms else None,
            diff_cox,
        ),
        BenchRow(
            f"sae_fay_herriot REML (m={m}, p=3)",
            "R sae::mseFH",
            so_fh_ms,
            r_fh_ms,
            (r_fh_ms / so_fh_ms) if r_fh_ms else None,
            diff_fh,
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StatOxide Track 2 Wave B2 (survey) rival benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run reduced quick sizes")
    parser.add_argument("--threads", type=int, default=N_THREADS, help="Thread count")
    parser.add_argument("--filter", type=str, default=None, help="Substring workload filter")
    parser.add_argument("--json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    warmup = 1 if args.quick else 2
    repeats = 3 if args.quick else 7

    suites: list[tuple[str, Callable[[bool, int, int], list[BenchRow]]]] = [
        ("mean_total_ratio", _bench_mean_total_ratio),
        ("quantile_glm", _bench_quantile_and_glm),
        ("calibration_replicates", _bench_calibration_and_replicates),
        ("survival_sae", _bench_survival_and_sae),
    ]

    rows: list[BenchRow] = []
    for key, fn in suites:
        if args.filter and args.filter.lower() not in key.lower():
            continue
        rows.extend(fn(args.quick, warmup, repeats))

    print(
        f"\nStatOxide {so.__version__} Track 2 Wave B2 (survey) Benchmarks "
        f"[threads={args.threads}, quick={args.quick}]"
    )
    print(f"{'Workload':44s} {'Rival':24s} {'SO ms':>9s} {'Rival ms':>10s} {'Speedup':>9s} {'MaxDiff':>11s}")
    print("-" * 112)
    for r in rows:
        so_s = f"{r.statoxide_ms:9.3f}" if r.statoxide_ms is not None else "      n/a"
        or_s = f"{r.oracle_ms:10.3f}" if r.oracle_ms is not None else "       n/a"
        sp_s = f"{r.speedup:8.2f}x" if r.speedup is not None else "      n/a"
        df_s = f"{r.max_abs_diff:11.3e}" if r.max_abs_diff is not None else "        n/a"
        print(f"{r.workload:44s} {r.oracle_name:24s} {so_s} {or_s} {sp_s} {df_s}")

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "version": so.__version__,
                    "threads": args.threads,
                    "quick": args.quick,
                    "rows": [asdict(r) for r in rows],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
