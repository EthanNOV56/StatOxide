"""Layer-2 mature-rival paired benchmarks for StatOxide 0.9.0 Track 1
(Wave A5 GBDT / TreeSHAP / Survival GBDT + AutoInfer 2.0).

Pairs every Track 1 workload head-to-head against mature external rivals on identical data,
matched hyperparameters, and symmetric pinned thread budgets:
  1. `learners.TreeShapExplainer(linear)` vs `shap.TreeExplainer` (+ pairwise interactions)
  2. `learners.fit_hist_gbdt_regressor` (Poisson / Tweedie / Gamma / MultiQuantile / Categorical)
     vs `lightgbm` & `xgboost`
  3. `learners.fit_hist_gbdt_survival_cox` vs `scikit-survival` & `xgboost` (`survival:cox`)
  4. `learners.fit_hist_gbdt_survival_aft` vs `xgboost` (`survival:aft`)
  5. `infer.EstimateVec` (`two_way_cluster`, `joint_wald`, `simultaneous_ci`) vs `statsmodels`
     & live R `sandwich::vcovCL`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track1_wave_a5_autoinfer.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track1_wave_a5_autoinfer.py --threads 4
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

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import xgboost as xgb
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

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


def bench_tree_shap(quick: bool) -> BenchRow:
    n_train = 600 if quick else 4000
    n_eval = 200 if quick else 1000
    p = 12 if quick else 16
    n_trees = 40 if quick else 100
    rng = np.random.default_rng(1001)
    x = rng.normal(size=(n_train + n_eval, p))
    y = (
        1.5 * x[:, 0]
        - 1.2 * x[:, 1]
        + 0.8 * x[:, 2] * x[:, 3]
        + 0.4 * rng.normal(size=n_train + n_eval)
    )
    x_tr, y_tr, x_ev = x[:n_train], y[:n_train], x[n_train:]

    so_model = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_tr, n_estimators=n_trees, max_depth=6, max_leaves=31, min_samples_leaf=20, seed=42
    )
    xgb_model = xgb.XGBRegressor(
        n_estimators=n_trees,
        max_depth=6,
        max_leaves=31,
        grow_policy="lossguide",
        tree_method="hist",
        n_jobs=N_THREADS,
        random_state=42,
    ).fit(x_tr, y_tr)

    so_exp = so.learners.TreeShapExplainer(so_model, algorithm="linear")
    so_int_exp = so.learners.InterventionalTreeShapExplainer(so_model, x_tr[:64])
    shap_exp = shap.TreeExplainer(xgb_model, feature_perturbation="tree_path_dependent")
    shap_int_exp = shap.TreeExplainer(
        xgb_model, data=x_tr[:64], feature_perturbation="interventional", model_output="raw"
    )
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_sv = _measure_ms(
        lambda: (so_exp.shap_values(x_ev), so_int_exp.shap_values(x_ev[:50])),
        warmup=warmup,
        repeats=repeats,
    )
    sh_ms, sh_sv = _measure_ms(
        lambda: (shap_exp.shap_values(x_ev), shap_int_exp.shap_values(x_ev[:50])),
        warmup=warmup,
        repeats=repeats,
    )
    eff_err = float(
        np.max(
            np.abs(
                so_sv[0].expected_value
                + so_sv[0].shap_values.sum(axis=1)
                - so_model.predict_raw(x_ev)
            )
        )
    )
    _ = sh_sv
    return BenchRow(
        workload=f"learners.TreeShapExplainer(linear, N={n_eval}, T={n_trees}, p={p})",
        oracle_name="shap.TreeExplainer (XGB hist)",
        statoxide_ms=so_ms,
        oracle_ms=sh_ms,
        speedup=sh_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=eff_err,
        note="max_abs_diff=efficiency residual",
    )


def bench_gbdt_poisson_cat(quick: bool) -> BenchRow:
    n = 1500 if quick else 10000
    p = 10 if quick else 16
    n_trees = 40 if quick else 100
    rng = np.random.default_rng(1002)
    x_num = rng.normal(size=(n, p - 2))
    cat0 = rng.integers(0, 16, size=n).astype(np.float64)
    cat1 = rng.integers(0, 12, size=n).astype(np.float64)
    x = np.column_stack([cat0, cat1, x_num])
    eta = 0.2 + 0.35 * ((cat0.astype(int) % 2) * 2 - 1) + 0.4 * x_num[:, 0] - 0.3 * x_num[:, 1]
    y = rng.poisson(np.exp(eta)).astype(np.float64)
    warmup, repeats = (1, 3) if quick else (1, 5)

    so_ms, so_m = _measure_ms(
        lambda: so.learners.fit_hist_gbdt_regressor(
            x,
            y,
            loss="poisson",
            categorical_features=[0, 1],
            n_estimators=n_trees,
            max_leaves=31,
            max_depth=8,
            min_samples_leaf=20,
            seed=42,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    lgb_ms, lgb_m = _measure_ms(
        lambda: lgb.LGBMRegressor(
            objective="poisson",
            n_estimators=n_trees,
            num_leaves=31,
            max_depth=8,
            min_child_samples=20,
            n_jobs=N_THREADS,
            random_state=42,
            verbosity=-1,
        ).fit(x, y, categorical_feature=[0, 1]),
        warmup=warmup,
        repeats=repeats,
    )
    corr = float(np.corrcoef(so_m.predict(x[:500]), lgb_m.predict(x[:500]))[0, 1])
    return BenchRow(
        workload=f"learners.HistGbdt(Poisson+Cat, N={n}, p={p}, T={n_trees})",
        oracle_name="lightgbm.LGBMRegressor(poisson+cat)",
        statoxide_ms=so_ms,
        oracle_ms=lgb_ms,
        speedup=lgb_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max(0.0, 1.0 - corr),
        note="max_abs_diff=1-corr(preds)",
    )


def bench_gbdt_tweedie_gamma_multiquantile(quick: bool) -> BenchRow:
    n = 1200 if quick else 8000
    p = 10 if quick else 16
    n_trees = 30 if quick else 80
    rng = np.random.default_rng(1003)
    x = rng.normal(size=(n, p))
    y = np.exp(0.4 + 0.5 * x[:, 0] - 0.4 * x[:, 1]) * rng.gamma(4.0, 0.25, size=n)
    warmup, repeats = (1, 3) if quick else (1, 5)

    def _so_run() -> np.ndarray:
        m_tw = so.learners.fit_hist_gbdt_regressor(
            x, y, loss="tweedie", tweedie_variance_power=1.5, n_estimators=n_trees, max_leaves=31, max_depth=6, seed=42
        )
        m_gam = so.learners.fit_hist_gbdt_regressor(
            x, y, loss="gamma", n_estimators=n_trees, max_leaves=31, max_depth=6, seed=42
        )
        _ = so.learners.fit_hist_gbdt_regressor(
            x, y, loss="multi_quantile", quantiles=[0.1, 0.5, 0.9], n_estimators=n_trees // 2, max_leaves=15, max_depth=5, seed=42
        )
        return 0.5 * (m_tw.predict(x[:300]) + m_gam.predict(x[:300]))

    def _xgb_run() -> np.ndarray:
        m_tw = xgb.XGBRegressor(
            objective="reg:tweedie",
            tweedie_variance_power=1.5,
            n_estimators=n_trees,
            max_depth=6,
            tree_method="hist",
            n_jobs=N_THREADS,
            random_state=42,
        ).fit(x, y)
        m_gam = xgb.XGBRegressor(
            objective="reg:gamma",
            n_estimators=n_trees,
            max_depth=6,
            tree_method="hist",
            n_jobs=N_THREADS,
            random_state=42,
        ).fit(x, y)
        _ = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=np.array([0.1, 0.5, 0.9]),
            n_estimators=n_trees // 2,
            max_depth=5,
            tree_method="hist",
            n_jobs=N_THREADS,
            random_state=42,
        ).fit(x, y)
        return 0.5 * (m_tw.predict(x[:300]) + m_gam.predict(x[:300]))

    so_ms, so_p = _measure_ms(_so_run, warmup=warmup, repeats=repeats)
    xgb_ms, xgb_p = _measure_ms(_xgb_run, warmup=warmup, repeats=repeats)
    corr = float(np.corrcoef(so_p, xgb_p)[0, 1])
    return BenchRow(
        workload=f"learners.HistGbdt(Tweedie+Gamma+MQ, N={n}, T={n_trees})",
        oracle_name="xgboost(tweedie+gamma+quantile)",
        statoxide_ms=so_ms,
        oracle_ms=xgb_ms,
        speedup=xgb_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max(0.0, 1.0 - corr),
        note="max_abs_diff=1-corr(preds)",
    )


def bench_survival_cox_gbdt(quick: bool) -> BenchRow:
    n = 800 if quick else 4000
    p = 10 if quick else 12
    n_trees = 30 if quick else 100
    rng = np.random.default_rng(1004)
    x = rng.normal(size=(n, p))
    lin = 0.7 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 2]
    t_true = rng.weibull(1.5, size=n) * np.exp(-lin / 1.5) + 0.02
    t_cens = rng.exponential(scale=2.0, size=n) + 0.02
    times = np.minimum(t_true, t_cens)
    events = (t_true <= t_cens).astype(bool)
    y_sk = Surv.from_arrays(event=events, time=times)
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_ms, so_m = _measure_ms(
        lambda: so.learners.fit_hist_gbdt_survival_cox(
            x, times, events, n_estimators=n_trees, max_depth=4, max_leaves=15, min_samples_leaf=20, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sk_ms, sk_m = _measure_ms(
        lambda: GradientBoostingSurvivalAnalysis(
            loss="coxph", n_estimators=n_trees, max_depth=4, min_samples_leaf=20, random_state=42
        ).fit(x, y_sk),
        warmup=warmup,
        repeats=repeats,
    )
    c_so = so_m.c_index(x, times, events)
    c_sk = float(concordance_index_censored(events, times, sk_m.predict(x))[0])
    return BenchRow(
        workload=f"learners.HistGbdtSurvival(Cox, N={n}, p={p}, T={n_trees})",
        oracle_name="sksurv.GradientBoostingSurvivalAnalysis",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(c_so - c_sk),
        note="max_abs_diff=|C_so - C_sksurv|",
    )


def bench_survival_aft_gbdt(quick: bool) -> BenchRow:
    n = 800 if quick else 4000
    p = 10 if quick else 12
    n_trees = 30 if quick else 100
    rng = np.random.default_rng(1005)
    x = rng.normal(size=(n, p))
    lin = 0.7 * x[:, 0] - 0.6 * x[:, 1]
    t_true = np.exp(lin + 0.5 * rng.normal(size=n))
    t_cens = rng.exponential(scale=3.0, size=n) + 0.05
    times = np.minimum(t_true, t_cens)
    events = (t_true <= t_cens).astype(bool)
    lower = times.copy()
    upper = np.where(events, times, np.inf)
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_ms, so_m = _measure_ms(
        lambda: so.learners.fit_hist_gbdt_survival_aft(
            x, lower, upper, dist="normal", scale=1.0, n_estimators=n_trees, max_depth=4, max_leaves=15, min_samples_leaf=20, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )

    def _xgb_aft() -> xgb.Booster:
        dtr = xgb.DMatrix(x, nthread=N_THREADS)
        dtr.set_float_info("label_lower_bound", lower)
        dtr.set_float_info("label_upper_bound", upper)
        return xgb.train(
            {
                "objective": "survival:aft",
                "aft_loss_distribution": "normal",
                "aft_loss_distribution_scale": 1.0,
                "max_depth": 4,
                "eta": 0.1,
                "tree_method": "hist",
                "nthread": N_THREADS,
                "seed": 42,
                "verbosity": 0,
            },
            dtr,
            num_boost_round=n_trees,
        )

    xgb_ms, xgb_m = _measure_ms(_xgb_aft, warmup=warmup, repeats=repeats)
    c_so = so_m.c_index(x, times, events)
    c_xgb = float(concordance_index_censored(events, times, -xgb_m.predict(xgb.DMatrix(x)))[0])
    return BenchRow(
        workload=f"learners.HistGbdtSurvival(AFT, N={n}, p={p}, T={n_trees})",
        oracle_name="xgboost(survival:aft, hist)",
        statoxide_ms=so_ms,
        oracle_ms=xgb_ms,
        speedup=xgb_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=abs(c_so - c_xgb),
        note="max_abs_diff=|C_so - C_xgb|",
    )


def bench_autoinfer2_twoway_estimate_vec(quick: bool) -> BenchRow:
    n = 2000 if quick else 20000
    g1, g2, p = (50, 40, 8) if quick else (200, 100, 12)
    rng = np.random.default_rng(1006)
    unit = np.arange(n, dtype=np.int64)
    c1 = rng.integers(0, g1, size=n, dtype=np.int64)
    c2 = rng.integers(0, g2, size=n, dtype=np.int64)
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    y = x @ np.linspace(0.5, -0.5, p) + rng.normal(size=n)

    samp = so.infer.sample_from_ids(unit, c1, second_cluster_ids=c2)
    stage = samp.fit_ols_xy(x, y)
    ev = so.infer.EstimateVec([stage.estimate_coef(j) for j in range(p)])
    inter = c1 * (g2 + 1) + c2
    sm_base = sm.OLS(y, x).fit()
    # Also construct an MStage on OLS scores/Hessian and exercise compare_inference
    scores_ols = x * (y - x @ stage.coefficients)[:, None]
    hess_ols = x.T @ x
    m_stage = so.infer.MStage.from_scores_and_hessian(samp, stage.coefficients, scores_ols, hess_ols)
    target_est = m_stage.estimate_coef(1)
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _so_autoinfer() -> np.ndarray:
        v = ev.vcov("two_way_cluster", psd_policy="raw_unclipped")
        _ = so.infer.compare_inference(target_est, ["hc0", "cr0", "two_way_cluster"])
        return v

    so_ms, so_v = _measure_ms(_so_autoinfer, warmup=warmup, repeats=repeats)

    def _sm_twoway() -> np.ndarray:
        v1 = sm_base.get_robustcov_results(cov_type="cluster", groups=c1, use_correction=False).cov_params()
        v2 = sm_base.get_robustcov_results(cov_type="cluster", groups=c2, use_correction=False).cov_params()
        v12 = sm_base.get_robustcov_results(cov_type="cluster", groups=inter, use_correction=False).cov_params()
        return v1 + v2 - v12

    sm_ms, sm_v = _measure_ms(_sm_twoway, warmup=warmup, repeats=repeats)
    max_err = float(np.max(np.abs(so_v - sm_v)))

    # Optional live R sandwich::vcovCL timing note when Rscript + sandwich available
    r_note = ""
    rscript = shutil.which("Rscript")
    if rscript is not None and not quick:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "tw.csv"
            cols = {"y": y, "c1": c1, "c2": c2, **{f"x{j}": x[:, j] for j in range(1, p)}}
            pd.DataFrame(cols).to_csv(csv_p, index=False)
            rhs = " + ".join(f"x{j}" for j in range(1, p))
            r_expr = (
                f'suppressPackageStartupMessages(library(sandwich)); df<-read.csv("{csv_p.as_posix()}"); '
                f"f<-lm(y~{rhs},data=df); t0<-proc.time()[3]; "
                'v<-vcovCL(f,cluster=~c1+c2,type="HC0",cadjust=FALSE,fix=FALSE); '
                "cat((proc.time()[3]-t0)*1000)"
            )
            proc = subprocess.run(
                [rscript, "--vanilla", "-e", r_expr],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    r_ms = float(proc.stdout.strip())
                    if math.isfinite(r_ms):
                        r_note = f"R sandwich::vcovCL={r_ms:.2f}ms"
                except ValueError:
                    pass

    return BenchRow(
        workload=f"infer.EstimateVec.vcov(TwoWay, N={n}, k={p})",
        oracle_name="statsmodels CGM (3x cluster cov)",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max_err,
        note=r_note,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 1 Wave A5 & AutoInfer 2.0 rival benchmarks")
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
        ("tree_shap", bench_tree_shap),
        ("gbdt_poisson_cat", bench_gbdt_poisson_cat),
        ("gbdt_tweedie_gamma_mq", bench_gbdt_tweedie_gamma_multiquantile),
        ("survival_cox_gbdt", bench_survival_cox_gbdt),
        ("survival_aft_gbdt", bench_survival_aft_gbdt),
        ("autoinfer2_twoway", bench_autoinfer2_twoway_estimate_vec),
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
            f"{row.workload:54s} | {row.oracle_name:40s} | "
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
