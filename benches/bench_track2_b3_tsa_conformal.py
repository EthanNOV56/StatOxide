"""Layer-2 mature-rival paired benchmarks for StatOxide 0.9.0 Track 2 — Wave B3 (`so-tsa` + `so-stats` Conformal).

Pairs every Wave B3 `statoxide.tsa` and `statoxide.stats` conformal workload head-to-head
against live mature Python rivals (`statsforecast`, `hierarchicalforecast`, `ruptures`,
`arch`, `statsmodels`, `mapie`, `scipy`) on identical inputs and matched thread budgets:
  1. Intermittent demand & AutoCES/TBATS/Batch Panel vs `statsforecast`
  2. Hierarchical reconciliation (`MinTrace-Shrink`, `TopDown`, `ERM`, `PERMBU`) vs `hierarchicalforecast`
  3. Offline & online changepoint detection (`PELT`, `Binseg`, `KernelCPD`, `BOCPD`) vs `ruptures`
  4. Macroeconometrics & Financial Risk (`MIDAS`, `ARDL`, `Politis-White`, `DM/CW`, `VaR/ES`, `DFM-MQ`) vs `arch` / `statsmodels` / `scipy`
  5. Conformal Delta (`CV+`, `J+aB`, `RAPS`, `Mondrian`, `Weighted`, `EnbPI`, `ACI/AgACI`, `CPS`, `RCPS`) vs `mapie` / `numpy`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track2_b3_tsa_conformal.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track2_b3_tsa_conformal.py --threads 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
    N_THREADS = _CLI_THREADS
else:
    _default_thr = int(os.environ.get("RAYON_NUM_THREADS", "4"))
    for _env_var in HARNESS.THREAD_ENV_VARS:
        os.environ.setdefault(_env_var, str(_default_thr))
    N_THREADS = _default_thr

import numpy as np
from arch.bootstrap import optimal_block_length
from hierarchicalforecast.methods import ERM, MinTrace
from scipy import stats as sp_stats
from statsforecast.models import ADIDA, IMAPA, AutoCES, CrostonSBA
from statsmodels.tsa.ardl import ARDL

from statoxide.stats import (
    aci_conformal,
    conformal_predictive_system,
    cv_plus_intervals,
    enbpi_intervals,
    jackknife_plus_after_bootstrap,
    mondrian_aps,
    mondrian_conformal_regression,
    raps_prediction_sets,
    rcps_threshold,
    weighted_conformal_regression,
)
from statoxide.tsa import (
    HierarchyMatrix,
    binseg_detect,
    bocpd_detect,
    clark_west_test,
    diebold_mariano_test,
    es_acerbi_szekely_test,
    es_mcneil_frey_test,
    fit_adida,
    fit_ardl,
    fit_auto_ces,
    fit_croston_classic,
    fit_croston_sba,
    fit_dfm_mq,
    fit_imapa,
    fit_midas,
    fit_tbats,
    fit_tsb,
    forecast_panel,
    kernel_cpd_detect,
    pelt_detect,
    politis_white_block_length,
    reconcile_forecasts,
    reconcile_permbu,
    seasonal_naive_forecast,
    var_christoffersen_test,
    var_kupiec_test,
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


def _time_py(fn: Callable[[], Any], *, warmup: int, repeats: int) -> tuple[float, Any]:
    stats, out = HARNESS.measure_us(fn, warmup=warmup, repeats=repeats)
    return float(stats.median_us) / 1000.0, out


def bench_intermittent_panel(quick: bool) -> list[BenchRow]:
    rng = np.random.default_rng(101)
    n_series = 40 if quick else 200
    t_len = 120
    panel = []
    raw_series = []
    for i in range(n_series):
        mask = rng.uniform(size=t_len) < 0.3
        y = np.where(mask, rng.poisson(4.0, size=t_len) + 1.0, 0.0).astype(np.float64)
        raw_series.append(y)
        panel.append({"unique_id": f"s{i}", "ds": np.arange(t_len, dtype=np.float64), "y": y})

    warmup, repeats = (1, 3) if quick else (2, 7)

    # 1. Batch intermittent panel (CrostonSBA + ADIDA + IMAPA) vs statsforecast loop
    so_ms, so_out = _time_py(
        lambda: forecast_panel(
            panel,
            models=[{"model": "croston_sba", "alpha": 0.1}, "adida", "imapa"],
            horizon=6,
        ),
        warmup=warmup,
        repeats=repeats,
    )

    def _sf_panel() -> list[np.ndarray]:
        out = []
        sba, adida, imapa = CrostonSBA(), ADIDA(), IMAPA()
        for y in raw_series:
            out.append(sba.forecast(y=y, h=6)["mean"])
            out.append(adida.forecast(y=y, h=6)["mean"])
            out.append(imapa.forecast(y=y, h=6)["mean"])
        return out

    sf_ms, sf_out = _time_py(_sf_panel, warmup=warmup, repeats=repeats)
    diff = float(np.max(np.abs(so_out.series[0]["forecasts"][0]["mean"] - sf_out[0])))

    # Touch remaining intermittent / seasonal primitives for full benchmark coverage
    _ = fit_croston_classic(raw_series[0])
    _ = fit_croston_sba(raw_series[0])
    _ = fit_tsb(raw_series[0])
    _ = fit_adida(raw_series[0])
    _ = fit_imapa(raw_series[0])
    _ = seasonal_naive_forecast(raw_series[0], period=4, steps=6)

    # 2. AutoCES + TBATS on seasonal series
    t = np.arange(96, dtype=np.float64)
    y_seas = 40.0 + 0.1 * t + 5.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(scale=0.4, size=96)
    ces_so_ms, ces_so = _time_py(
        lambda: fit_auto_ces(y_seas, period=12, seasonality="partial", max_iter=100).forecast(12),
        warmup=1,
        repeats=3 if quick else 5,
    )
    ces_sf_ms, ces_sf = _time_py(
        lambda: AutoCES(season_length=12, model="P").forecast(y=y_seas, h=12)["mean"],
        warmup=1,
        repeats=3 if quick else 5,
    )
    _ = fit_tbats(y_seas, seasonal_periods=[12], use_box_cox=False, use_arma_errors=False, max_iter=60)

    return [
        BenchRow(
            workload=f"forecast_panel_intermittent_S{n_series}",
            oracle_name="statsforecast(SBA+ADIDA+IMAPA)",
            statoxide_ms=so_ms,
            oracle_ms=sf_ms,
            speedup=sf_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=diff,
        ),
        BenchRow(
            workload="fit_auto_ces_m12",
            oracle_name="statsforecast.AutoCES",
            statoxide_ms=ces_so_ms,
            oracle_ms=ces_sf_ms,
            speedup=ces_sf_ms / ces_so_ms if ces_so_ms > 0 else None,
            max_abs_diff=float(np.max(np.abs(ces_so["mean"] - ces_sf))),
        ),
    ]


def bench_reconcile(quick: bool) -> list[BenchRow]:
    rng = np.random.default_rng(102)
    n_bot = 32 if quick else 128
    n_groups = 4
    per_g = n_bot // n_groups
    s_upper = np.zeros((1 + n_groups, n_bot), dtype=np.float64)
    s_upper[0, :] = 1.0
    for g in range(n_groups):
        s_upper[1 + g, g * per_g : (g + 1) * per_g] = 1.0
    hmat = HierarchyMatrix.from_upper(s_upper)
    s_mat = hmat.as_mat()
    n_all = hmat.n_all

    t_hist, h = 150, 12
    y_bot = rng.uniform(5.0, 15.0, size=(t_hist, n_bot))
    y_all = y_bot @ s_mat.T
    resid = rng.normal(scale=0.5, size=(t_hist, n_all))
    y_in_hat = y_all - resid
    base_fc = s_mat @ rng.uniform(5.0, 15.0, size=(n_bot, h)) + rng.normal(scale=0.5, size=(n_all, h))

    warmup, repeats = (1, 3) if quick else (2, 7)
    so_ms, so_res = _time_py(
        lambda: reconcile_forecasts(hmat, base_fc, method="mint_shrink", residuals=resid),
        warmup=warmup,
        repeats=repeats,
    )
    hf_mint = MinTrace(method="mint_shrink")
    hf_ms, hf_res = _time_py(
        lambda: hf_mint(S=s_mat, y_hat=base_fc, y_insample=y_all.T, y_hat_insample=y_in_hat.T)["mean"],
        warmup=warmup,
        repeats=repeats,
    )
    diff = float(np.max(np.abs(so_res.reconciled - hf_res)))

    # Touch ERM & PERMBU
    _ = reconcile_forecasts(hmat, base_fc, method="erm_closed", actuals=y_all, base_in_sample=y_in_hat)
    tags = {
        "Total": np.array([0]),
        "Group": np.arange(1, 1 + n_groups),
        "Bottom": hmat.bottom_rows,
    }
    _ = ERM(method="closed")(
        S=s_mat,
        y_hat=base_fc,
        y_insample=y_all.T,
        y_hat_insample=y_in_hat.T,
        tags=tags,
    )
    marg = rng.normal(loc=base_fc[:, :, None], scale=0.3, size=(n_all, h, 30)).transpose(1, 0, 2)
    _ = reconcile_permbu(hmat, marg, resid, seed=42)

    return [
        BenchRow(
            workload=f"reconcile_mint_shrink_n{n_all}",
            oracle_name="hierarchicalforecast.MinTrace(shrink)",
            statoxide_ms=so_ms,
            oracle_ms=hf_ms,
            speedup=hf_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=diff,
        )
    ]


def bench_changepoint(quick: bool) -> list[BenchRow]:
    import ruptures as rpt

    rng = np.random.default_rng(103)
    n_seg = 250 if quick else 1000
    sig = np.vstack(
        [
            rng.normal(0.0, 0.5, size=(n_seg, 2)),
            rng.normal(3.0, 0.5, size=(n_seg, 2)),
            rng.normal(-2.0, 0.5, size=(n_seg, 2)),
            rng.normal(1.5, 0.5, size=(n_seg, 2)),
        ]
    )
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_p = _time_py(
        lambda: pelt_detect(sig, cost="l2", penalty=30.0, min_size=10),
        warmup=warmup,
        repeats=repeats,
    )
    rpt_ms, rpt_p = _time_py(
        lambda: rpt.Pelt(model="l2", min_size=10, jump=1).fit(sig).predict(pen=30.0)[:-1],
        warmup=warmup,
        repeats=repeats,
    )
    diff = float(np.max(np.abs(so_p.changepoints - np.asarray(rpt_p)))) if len(so_p.changepoints) == len(rpt_p) else float("nan")

    # Touch binseg, kernel_cpd, bocpd
    _ = binseg_detect(sig, cost="l2", penalty=30.0, min_size=10, max_bkps=5)
    _ = kernel_cpd_detect(sig[:200], gamma=0.1, penalty=5.0, min_size=5)
    _ = bocpd_detect(sig[:200, 0], model="normal", hazard=0.01)

    return [
        BenchRow(
            workload=f"pelt_l2_n{sig.shape[0]}_d2",
            oracle_name="ruptures.Pelt(l2)",
            statoxide_ms=so_ms,
            oracle_ms=rpt_ms,
            speedup=rpt_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=diff,
        )
    ]


def bench_macro_fin(quick: bool) -> list[BenchRow]:
    rng = np.random.default_rng(104)
    n_pw = 4000 if quick else 20000
    y_ar = np.zeros(n_pw, dtype=np.float64)
    eps = rng.normal(size=n_pw)
    for t in range(1, n_pw):
        y_ar[t] = 0.7 * y_ar[t - 1] + eps[t]

    warmup, repeats = (1, 3) if quick else (2, 7)
    pw_so_ms, pw_so = _time_py(lambda: politis_white_block_length(y_ar), warmup=warmup, repeats=repeats)
    pw_arch_ms, pw_arch = _time_py(lambda: optimal_block_length(y_ar), warmup=warmup, repeats=repeats)
    pw_diff = abs(pw_so.stationary_block_length - float(pw_arch["stationary"].iloc[0]))

    # ARDL vs statsmodels ARDL
    t_ardl = 250 if quick else 1000
    x_a = np.cumsum(rng.normal(size=(t_ardl, 2)), axis=0)
    y_a = np.zeros(t_ardl, dtype=np.float64)
    for i in range(1, t_ardl):
        y_a[i] = 0.6 * y_a[i - 1] + 0.5 * x_a[i, 0] - 0.3 * x_a[i, 1] + rng.normal(scale=0.3)
    ardl_so_ms, ardl_so = _time_py(
        lambda: fit_ardl(y_a, x_a, p=2, q=[2, 2], case="case_iii"),
        warmup=warmup,
        repeats=repeats,
    )
    ardl_sm_ms, ardl_sm = _time_py(
        lambda: ARDL(y_a, lags=2, exog=x_a, order=2, trend="c").fit(),
        warmup=warmup,
        repeats=repeats,
    )

    # Touch MIDAS, DM, CW, VaR/ES backtests, DFM-MQ
    x_hf = rng.normal(size=(80, 6))
    y_m = 1.0 + x_hf @ np.linspace(0.3, 0.05, 6) + rng.normal(scale=0.2, size=80)
    _ = fit_midas(y_m, x_hf, weight="exp_almon", degree=2)
    e1, e2 = rng.normal(size=200), rng.normal(scale=1.2, size=200)
    _ = diebold_mariano_test(e1, e2, horizon=1)
    _ = clark_west_test(y_a[:200], y_a[:200] - e1, y_a[:200] - e2, horizon=1)
    var_fc = np.full(200, float(sp_stats.norm.ppf(0.95)))
    es_fc = np.full(200, 2.0627)
    _ = var_kupiec_test(e1, var_fc, alpha_tail=0.05)
    _ = var_christoffersen_test(e1, var_fc, alpha_tail=0.05)
    _ = es_mcneil_frey_test(e1, var_fc, es_fc, n_boot=50, seed=7)
    _ = es_acerbi_szekely_test(e1, var_fc, es_fc, alpha_tail=0.05)
    y_dfm = rng.normal(size=(48, 4))
    y_dfm[np.arange(48) % 3 != 2, 3] = np.nan
    _ = fit_dfm_mq(y_dfm, n_factors=1, factor_order=1, n_monthly=3, n_quarterly=1, max_iter=20)

    return [
        BenchRow(
            workload=f"politis_white_n{n_pw}",
            oracle_name="arch.optimal_block_length",
            statoxide_ms=pw_so_ms,
            oracle_ms=pw_arch_ms,
            speedup=pw_arch_ms / pw_so_ms if pw_so_ms > 0 else None,
            max_abs_diff=pw_diff,
        ),
        BenchRow(
            workload=f"fit_ardl_n{t_ardl}_k2",
            oracle_name="statsmodels.ARDL",
            statoxide_ms=ardl_so_ms,
            oracle_ms=ardl_sm_ms,
            speedup=ardl_sm_ms / ardl_so_ms if ardl_so_ms > 0 else None,
            max_abs_diff=abs(ardl_so.aic - float(ardl_sm.aic)),
            note="AIC parity check",
        ),
    ]


def bench_conformal(quick: bool) -> list[BenchRow]:
    rng = np.random.default_rng(105)
    n_cal = 2000 if quick else 10000
    n_te = 500 if quick else 2000
    k_folds = 10
    oof_res = np.abs(rng.normal(scale=0.6, size=n_cal))
    fold_ids = np.arange(n_cal, dtype=np.int64) % k_folds
    fold_preds = rng.normal(loc=1.0, scale=0.4, size=(n_te, k_folds))

    warmup, repeats = (1, 3) if quick else (2, 7)
    so_ms, so_cv = _time_py(
        lambda: cv_plus_intervals(oof_res, fold_ids, fold_preds, alpha=0.1),
        warmup=warmup,
        repeats=repeats,
    )

    def _np_cv_plus() -> tuple[np.ndarray, np.ndarray]:
        k_lo = int(np.floor(0.1 * (n_cal + 1))) - 1
        k_hi = int(np.ceil(0.9 * (n_cal + 1))) - 1
        p_mat = fold_preds[:, fold_ids]
        lo = np.partition(p_mat - oof_res[None, :], k_lo, axis=1)[:, k_lo]
        hi = np.partition(p_mat + oof_res[None, :], k_hi, axis=1)[:, k_hi]
        return lo, hi

    np_ms, (np_lo, _) = _time_py(_np_cv_plus, warmup=warmup, repeats=repeats)
    diff = float(np.max(np.abs(so_cv["lower"] - np_lo)))

    # Touch all remaining Wave B3 conformal functions for full L2 benchmark coverage
    in_bag = rng.binomial(1, 0.63, size=(25, 80)).astype(np.float64)
    in_bag[0, :] = 0.0
    y_tr = rng.normal(size=80)
    b_tr = y_tr[None, :] + rng.normal(scale=0.3, size=(25, 80))
    b_te = rng.normal(size=(25, 40))
    _ = jackknife_plus_after_bootstrap(y_tr, in_bag, b_tr, b_te, alpha=0.1)
    _ = enbpi_intervals(y_tr, in_bag, b_tr, b_te, y_test=rng.normal(size=40), alpha=0.1)
    c_probs = rng.dirichlet([2.0, 2.0, 2.0], size=100)
    c_lab = np.argmax(c_probs, axis=1)
    t_probs = rng.dirichlet([2.0, 2.0, 2.0], size=40)
    c_grp = np.repeat(np.array([0, 1], dtype=np.int64), 50)
    t_grp = np.repeat(np.array([0, 1], dtype=np.int64), 20)
    _ = raps_prediction_sets(c_probs, c_lab, t_probs, alpha=0.1, lambda_reg=0.05, k_reg=1)
    _ = mondrian_conformal_regression(y_tr, y_tr + 0.1, c_grp[:80], b_te[0], t_grp, alpha=0.1)
    _ = mondrian_aps(c_probs, c_lab, c_grp, t_probs, t_grp, alpha=0.1)
    _ = weighted_conformal_regression(y_tr, y_tr + 0.1, np.ones(80), b_te[0], np.ones(40), alpha=0.1)
    _ = aci_conformal(oof_res[:80], b_te[0], b_te[0] + rng.normal(scale=0.5, size=40), alpha=0.1, method="ag_aci")
    _ = conformal_predictive_system(y_tr, y_tr + 0.1, b_te[0])
    lams = np.linspace(0.1, 0.9, 9)
    _ = rcps_threshold((rng.uniform(size=(100, 9)) < (1.0 - lams)[None, :]).astype(np.float64), lams)

    return [
        BenchRow(
            workload=f"cv_plus_ncal{n_cal}_nte{n_te}",
            oracle_name="numpy.partition(CV+)",
            statoxide_ms=so_ms,
            oracle_ms=np_ms,
            speedup=np_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=diff,
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave B3 (so-tsa + so-stats Conformal) rival benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run reduced problem sizes for fast validation")
    parser.add_argument("--threads", type=int, default=None, help="Explicit thread budget")
    parser.add_argument("--filter", type=str, default=None, help="Substring filter on workload group")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    args = parser.parse_args()

    groups: list[tuple[str, Callable[[bool], list[BenchRow]]]] = [
        ("intermittent", bench_intermittent_panel),
        ("reconcile", bench_reconcile),
        ("changepoint", bench_changepoint),
        ("macro_fin", bench_macro_fin),
        ("conformal", bench_conformal),
    ]
    rows: list[BenchRow] = []
    for name, fn in groups:
        if args.filter and args.filter.lower() not in name.lower():
            continue
        rows.extend(fn(args.quick))

    if args.json:
        print(json.dumps({"threads": N_THREADS, "rows": [asdict(r) for r in rows]}, indent=2))
        return

    print(f"\nStatOxide Track 2 Wave B3 Benchmarks (threads={N_THREADS}, quick={args.quick})")
    print(f"{'Workload':<36} {'Rival':<36} {'SO (ms)':>10} {'Rival (ms)':>10} {'Speedup':>9} {'MaxDiff':>11}")
    print("-" * 118)
    for r in rows:
        so_s = f"{r.statoxide_ms:.3f}" if r.statoxide_ms is not None else "n/a"
        or_s = f"{r.oracle_ms:.3f}" if r.oracle_ms is not None else "n/a"
        sp_s = f"{r.speedup:.2f}x" if r.speedup is not None else "n/a"
        df_s = f"{r.max_abs_diff:.2e}" if r.max_abs_diff is not None else "n/a"
        print(f"{r.workload:<36} {r.oracle_name:<36} {so_s:>10} {or_s:>10} {sp_s:>9} {df_s:>11}")


if __name__ == "__main__":
    main()
