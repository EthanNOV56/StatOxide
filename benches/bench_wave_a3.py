"""Layer-2 mature-rival paired benchmarks for Wave A3 (ADR-007 `fixest` / `pyfixest` parity).

Pairs EVERY new Wave A3 Python callable in `statoxide.panel` and `statoxide.formula`
head-to-head against mature external rivals (`pyfixest`, `statsmodels`, `scipy.stats`) on
identical inputs, matched tolerances, and symmetric pinned thread budgets (`1T` / `4T`):

  1. `formula.parse_multi` vs Python stepwise expansion + `pyfixest` formula expansion
  2. `panel.fit_fe_poisson` vs `pyfixest.fepois` & `statsmodels.GLM(Poisson)`
  3. `panel.fit_fe_poisson_formula` vs `pyfixest.fepois`
  4. `panel.fit_fe_glm` (2-way FE Logit) vs `statsmodels.GLM(Binomial)`
  5. `panel.fit_fe_glm_formula` (2-way FE Logit) vs `statsmodels.GLM(Binomial)`
  6. `panel.fit_fe_negbin` vs `statsmodels.NegativeBinomial`
  7. `panel.fit_fe_negbin_formula` vs `statsmodels.NegativeBinomial`
  8. `panel.fit_feols_multi` vs `pyfixest.feols` multi-estimation
  9. `panel.fit_feglm_multi` vs `statsmodels.GLM` multi-spec loop
 10. `panel.fit_fepois_multi` vs `pyfixest.fepois` multi-estimation
 11. `panel.fit_fenegbin_multi` vs `statsmodels.NegativeBinomial` multi-spec loop
 12. `panel.ritest_feols` vs `pyfixest.feols` FWL / permutation loop
 13. `panel.ritest_ols` vs `statsmodels.OLS` / `scipy.stats.permutation_test`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_wave_a3.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_wave_a3.py --threads 4
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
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
else:
    _default_thr = os.environ.get("RAYON_NUM_THREADS", "4")
    for _env_var in HARNESS.THREAD_ENV_VARS:
        os.environ.setdefault(_env_var, _default_thr)

import numpy as np
import pandas as pd
import pyfixest as pf
import scipy.stats as sp_stats
import statsmodels.api as sm
from pyfixest.estimation.formula.parse import DefaultFormulaParser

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


def _make_count_panel(n_firms: int, n_years: int, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_firms * n_years
    firm = np.repeat(np.arange(n_firms, dtype=np.int64), n_years)
    year = np.tile(np.arange(n_years, dtype=np.int64), n_firms)
    fe_f = rng.normal(0.0, 0.35, size=n_firms)
    fe_t = rng.normal(0.0, 0.25, size=n_years)
    x1 = rng.normal(0.0, 0.8, size=n) + 0.15 * fe_f[firm]
    x2 = rng.normal(0.0, 0.8, size=n)
    x3 = rng.normal(0.0, 0.8, size=n)
    eta = np.clip(0.8 + fe_f[firm] + fe_t[year] + 0.4 * x1 - 0.3 * x2 + 0.2 * x3, -2.5, 2.5)
    mu = np.exp(eta)
    y_pois = rng.poisson(mu).astype(np.float64)
    # Overdispersed NB2 counts (theta ~ 2.0)
    gamma_rate = rng.gamma(shape=2.0, scale=mu / 2.0)
    y_nb = rng.poisson(gamma_rate).astype(np.float64)
    prob = 1.0 / (1.0 + np.exp(-0.5 * (fe_f[firm] + fe_t[year] + 0.6 * x1 - 0.5 * x2)))
    y_bin = (rng.uniform(size=n) < prob).astype(np.float64)
    y_lin1 = 1.5 + fe_f[firm] + fe_t[year] + 1.2 * x1 - 0.8 * x2 + 0.4 * x3 + rng.normal(0.0, 0.5, size=n)
    y_lin2 = -0.5 + 0.5 * fe_f[firm] - fe_t[year] - 0.6 * x1 + 0.9 * x2 - 0.3 * x3 + rng.normal(0.0, 0.5, size=n)
    return pd.DataFrame(
        {
            "firm": firm,
            "year": year,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "y_pois": y_pois,
            "y_nb": y_nb,
            "y_bin": y_bin,
            "y1": y_lin1,
            "y2": y_lin2,
        }
    )


def _fe_dummies(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    parts = [df[cols]]
    parts.append(pd.get_dummies(df["firm"], prefix="f", dtype=float))
    parts.append(pd.get_dummies(df["year"], prefix="t", drop_first=True, dtype=float))
    return pd.concat(parts, axis=1)


def bench_parse_multi(quick: bool) -> BenchRow:
    fml = "y1 + y2 ~ x1 + sw0(x2, x3) | csw0(firm, year)"
    n_rep = 20 if quick else 100
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_res = _measure_ms(
        lambda: [so.formula.parse_multi(fml) for _ in range(n_rep)][-1],
        warmup=warmup,
        repeats=repeats,
    )
    pf_parser = DefaultFormulaParser()
    pf_ms, _pf_res = _measure_ms(
        lambda: [pf_parser.parse(fml) for _ in range(n_rep)][-1],
        warmup=warmup,
        repeats=repeats,
    )
    diff = float(abs(len(so_res["formulas"]) - 18))
    return BenchRow(
        workload=f"formula.parse_multi (18 specs x{n_rep})",
        oracle_name="pyfixest.DefaultFormulaParser",
        statoxide_ms=so_ms,
        oracle_ms=pf_ms,
        speedup=pf_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def bench_fe_poisson(quick: bool) -> list[BenchRow]:
    n_firms, n_years = (40, 10) if quick else (200, 15)
    df = _make_count_panel(n_firms, n_years, seed=101)
    x = df[["x1", "x2"]].to_numpy()
    y = df["y_pois"].to_numpy()
    firm = df["firm"].to_numpy()
    year = df["year"].to_numpy()
    warmup, repeats = (1, 3) if quick else (2, 5)

    so_m_ms, so_m = _measure_ms(
        lambda: so.panel.fit_fe_poisson(y, x, fe_groups=[firm, year], vcov="hc1"),
        warmup=warmup,
        repeats=repeats,
    )
    so_f_ms, so_f = _measure_ms(
        lambda: so.panel.fit_fe_poisson_formula("y_pois ~ x1 + x2 | firm + year", df, vcov="hc1"),
        warmup=warmup,
        repeats=repeats,
    )
    pf_ms, pf_fit = _measure_ms(
        lambda: pf.fepois("y_pois ~ x1 + x2 | firm + year", data=df, vcov="hetero"),
        warmup=warmup,
        repeats=repeats,
    )
    pf_coef = pf_fit.coef().to_numpy()
    return [
        BenchRow(
            workload=f"panel.fit_fe_poisson ({n_firms}x{n_years})",
            oracle_name="pyfixest.fepois",
            statoxide_ms=so_m_ms,
            oracle_ms=pf_ms,
            speedup=pf_ms / so_m_ms if so_m_ms > 0 else None,
            max_abs_diff=float(np.max(np.abs(so_m.coefficients - pf_coef))),
        ),
        BenchRow(
            workload=f"panel.fit_fe_poisson_formula ({n_firms}x{n_years})",
            oracle_name="pyfixest.fepois",
            statoxide_ms=so_f_ms,
            oracle_ms=pf_ms,
            speedup=pf_ms / so_f_ms if so_f_ms > 0 else None,
            max_abs_diff=float(np.max(np.abs(so_f.coefficients - pf_coef))),
        ),
    ]


def bench_fe_glm_logit(quick: bool) -> list[BenchRow]:
    n_firms, n_years = (18, 12) if quick else (40, 15)
    df = _make_count_panel(n_firms, n_years, seed=102)
    x = df[["x1", "x2"]].to_numpy()
    y = df["y_bin"].to_numpy()
    firm = df["firm"].to_numpy()
    year = df["year"].to_numpy()
    warmup, repeats = (1, 3) if quick else (1, 5)

    so_m_ms, so_m = _measure_ms(
        lambda: so.panel.fit_fe_glm(y, x, fe_groups=[firm, year], family="binomial", link="logit"),
        warmup=warmup,
        repeats=repeats,
    )
    so_f_ms, so_f = _measure_ms(
        lambda: so.panel.fit_fe_glm_formula("y_bin ~ x1 + x2 | firm + year", df, family="binomial", link="logit"),
        warmup=warmup,
        repeats=repeats,
    )

    active_df = df.iloc[np.where(so_m.active_mask)[0]].copy()
    x_dm = _fe_dummies(active_df, ["x1", "x2"])
    sm_ms, sm_fit = _measure_ms(
        lambda: sm.GLM(active_df["y_bin"], x_dm, family=sm.families.Binomial()).fit(tol=1e-10),
        warmup=warmup,
        repeats=repeats,
    )
    sm_coef = sm_fit.params.to_numpy()[:2]
    return [
        BenchRow(
            workload=f"panel.fit_fe_glm (Logit {n_firms}x{n_years})",
            oracle_name="statsmodels.GLM(Binomial)",
            statoxide_ms=so_m_ms,
            oracle_ms=sm_ms,
            speedup=sm_ms / so_m_ms if so_m_ms > 0 else None,
            max_abs_diff=float(np.max(np.abs(so_m.coefficients - sm_coef))),
        ),
        BenchRow(
            workload=f"panel.fit_fe_glm_formula (Logit {n_firms}x{n_years})",
            oracle_name="statsmodels.GLM(Binomial)",
            statoxide_ms=so_f_ms,
            oracle_ms=sm_ms,
            speedup=sm_ms / so_f_ms if so_f_ms > 0 else None,
            max_abs_diff=float(np.max(np.abs(so_f.coefficients - sm_coef))),
        ),
    ]


def bench_fe_negbin(quick: bool) -> list[BenchRow]:
    n_firms, n_years = (14, 10) if quick else (30, 12)
    df = _make_count_panel(n_firms, n_years, seed=103)
    x = df[["x1", "x2"]].to_numpy()
    y = df["y_nb"].to_numpy()
    firm = df["firm"].to_numpy()
    year = df["year"].to_numpy()
    warmup, repeats = (1, 2) if quick else (1, 4)

    so_m_ms, so_m = _measure_ms(
        lambda: so.panel.fit_fe_negbin(y, x, fe_groups=[firm, year]),
        warmup=warmup,
        repeats=repeats,
    )
    so_f_ms, so_f = _measure_ms(
        lambda: so.panel.fit_fe_negbin_formula("y_nb ~ x1 + x2 | firm + year", df),
        warmup=warmup,
        repeats=repeats,
    )

    active_df = df.iloc[np.where(so_m.active_mask)[0]].copy()
    x_dm = _fe_dummies(active_df, ["x1", "x2"])
    sm_ms, sm_fit = _measure_ms(
        lambda: sm.NegativeBinomial(active_df["y_nb"], x_dm).fit(disp=False, maxiter=200),
        warmup=warmup,
        repeats=repeats,
    )
    sm_coef = sm_fit.params.to_numpy()[:2]
    return [
        BenchRow(
            workload=f"panel.fit_fe_negbin ({n_firms}x{n_years})",
            oracle_name="statsmodels.NegativeBinomial",
            statoxide_ms=so_m_ms,
            oracle_ms=sm_ms,
            speedup=sm_ms / so_m_ms if so_m_ms > 0 else None,
            max_abs_diff=float(np.max(np.abs(so_m.coefficients - sm_coef))),
        ),
        BenchRow(
            workload=f"panel.fit_fe_negbin_formula ({n_firms}x{n_years})",
            oracle_name="statsmodels.NegativeBinomial",
            statoxide_ms=so_f_ms,
            oracle_ms=sm_ms,
            speedup=sm_ms / so_f_ms if so_f_ms > 0 else None,
            max_abs_diff=float(np.max(np.abs(so_f.coefficients - sm_coef))),
        ),
    ]


def bench_fixest_multi(quick: bool) -> list[BenchRow]:
    n_firms, n_years = (25, 10) if quick else (120, 12)
    df = _make_count_panel(n_firms, n_years, seed=104)
    warmup, repeats = (1, 2) if quick else (1, 5)

    # 1. fit_feols_multi vs pyfixest.feols multi-estimation
    fml_ols = "sw(y1, y2) ~ x1 + sw0(x2, x3) | csw0(firm, year)"
    so_ols_ms, so_ols = _measure_ms(
        lambda: so.panel.fit_feols_multi(fml_ols, df, vcov="hc1"),
        warmup=warmup,
        repeats=repeats,
    )
    pf_ols_ms, pf_ols = _measure_ms(
        lambda: pf.feols(fml_ols, data=df, vcov="hetero"),
        warmup=warmup,
        repeats=repeats,
    )
    # Compare the full 2-way FE y2 ~ x1 + x3 model (last model)
    pf_last = pf_ols.fetch_model(len(so_ols) - 1)
    diff_ols = float(np.max(np.abs(so_ols[-1].coefficients - pf_last.coef().to_numpy())))

    # 2. fit_fepois_multi vs pyfixest.fepois multi-estimation
    fml_pois = "y_pois ~ x1 + sw0(x2) | firm + year"
    so_pois_ms, so_pois = _measure_ms(
        lambda: so.panel.fit_fepois_multi(fml_pois, df, vcov="hc1"),
        warmup=warmup,
        repeats=repeats,
    )
    pf_pois_ms, pf_pois = _measure_ms(
        lambda: pf.fepois(fml_pois, data=df, vcov="hetero"),
        warmup=warmup,
        repeats=repeats,
    )
    diff_pois = float(np.max(np.abs(so_pois[1].coefficients - pf_pois.fetch_model(1).coef().to_numpy())))

    # 3. fit_feglm_multi vs statsmodels.GLM loop
    df_small = _make_count_panel(12 if quick else 24, 10, seed=105)
    so_glm_ms, so_glm = _measure_ms(
        lambda: so.panel.fit_feglm_multi("y_bin ~ x1 + sw0(x2) | firm + year", df_small, family="binomial", link="logit"),
        warmup=warmup,
        repeats=repeats,
    )

    def _sm_glm_loop() -> Any:
        out = []
        for idx, cols in enumerate([["x1"], ["x1", "x2"]]):
            act = df_small.iloc[np.where(so_glm[idx].active_mask)[0]]
            out.append(sm.GLM(act["y_bin"], _fe_dummies(act, cols), family=sm.families.Binomial()).fit(tol=1e-10))
        return out

    sm_glm_ms, sm_glms = _measure_ms(_sm_glm_loop, warmup=warmup, repeats=repeats)
    diff_glm = float(np.max(np.abs(so_glm[1].coefficients - sm_glms[1].params.to_numpy()[:2])))

    # 4. fit_fenegbin_multi vs statsmodels.NegativeBinomial loop
    so_nb_ms, so_nb = _measure_ms(
        lambda: so.panel.fit_fenegbin_multi("y_nb ~ x1 + sw0(x2) | firm + year", df_small),
        warmup=warmup,
        repeats=repeats,
    )

    def _sm_nb_loop() -> Any:
        out = []
        for idx, cols in enumerate([["x1"], ["x1", "x2"]]):
            act = df_small.iloc[np.where(so_nb[idx].active_mask)[0]]
            out.append(sm.NegativeBinomial(act["y_nb"], _fe_dummies(act, cols)).fit(disp=False, maxiter=200))
        return out

    sm_nb_ms, sm_nbs = _measure_ms(_sm_nb_loop, warmup=warmup, repeats=repeats)
    diff_nb = float(np.max(np.abs(so_nb[1].coefficients - sm_nbs[1].params.to_numpy()[:2])))

    return [
        BenchRow(
            workload=f"panel.fit_feols_multi (18 models, {n_firms}x{n_years})",
            oracle_name="pyfixest.feols (multi)",
            statoxide_ms=so_ols_ms,
            oracle_ms=pf_ols_ms,
            speedup=pf_ols_ms / so_ols_ms if so_ols_ms > 0 else None,
            max_abs_diff=diff_ols,
        ),
        BenchRow(
            workload=f"panel.fit_fepois_multi (2 models, {n_firms}x{n_years})",
            oracle_name="pyfixest.fepois (multi)",
            statoxide_ms=so_pois_ms,
            oracle_ms=pf_pois_ms,
            speedup=pf_pois_ms / so_pois_ms if so_pois_ms > 0 else None,
            max_abs_diff=diff_pois,
        ),
        BenchRow(
            workload="panel.fit_feglm_multi (Logit 2 models)",
            oracle_name="statsmodels.GLM (loop)",
            statoxide_ms=so_glm_ms,
            oracle_ms=sm_glm_ms,
            speedup=sm_glm_ms / so_glm_ms if so_glm_ms > 0 else None,
            max_abs_diff=diff_glm,
        ),
        BenchRow(
            workload="panel.fit_fenegbin_multi (NB2 2 models)",
            oracle_name="statsmodels.NegativeBinomial (loop)",
            statoxide_ms=so_nb_ms,
            oracle_ms=sm_nb_ms,
            speedup=sm_nb_ms / so_nb_ms if so_nb_ms > 0 else None,
            max_abs_diff=diff_nb,
        ),
    ]


def bench_ritest(quick: bool) -> list[BenchRow]:
    n_firms, n_years = (20, 8) if quick else (80, 12)
    n_reps = 99 if quick else 499
    df = _make_count_panel(n_firms, n_years, seed=106)
    y = df["y1"].to_numpy()
    x_fe = df[["x1", "x2"]].to_numpy()
    x_ols = np.column_stack([np.ones(len(y)), x_fe])
    firm = df["firm"].to_numpy()
    year = df["year"].to_numpy()
    warmup, repeats = (1, 3) if quick else (1, 5)

    # 1. ritest_feols vs pyfixest.feols.ritest
    so_fe_ms, so_fe = _measure_ms(
        lambda: so.panel.ritest_feols(
            y, x_fe, fe_groups=[firm, year], target_col=0, n_reps=n_reps, seed=42, stat_kind="coef"
        ),
        warmup=warmup,
        repeats=repeats,
    )
    pf_base = pf.feols("y1 ~ x1 + x2 | firm + year", data=df)
    pf_ri_ms, _ = _measure_ms(
        lambda: pf_base.ritest(resampvar="x1", reps=n_reps, rng=np.random.default_rng(42)),
        warmup=warmup,
        repeats=repeats,
    )
    diff_fe = float(abs(so_fe.observed_coef - pf_base.coef()["x1"]))

    # 2. ritest_ols vs scipy.stats.permutation_test / statsmodels OLS
    so_ols_ms, so_ols = _measure_ms(
        lambda: so.panel.ritest_ols(
            y, x_ols, target_col=1, n_reps=n_reps, seed=42, stat_kind="coef"
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sm_ols = sm.OLS(y, x_ols).fit()
    sp_ms, _ = _measure_ms(
        lambda: sp_stats.permutation_test(
            (df["x1"].to_numpy(), y),
            lambda a, b: float(np.cov(a, b, ddof=1)[0, 1] / np.var(a, ddof=1)),
            permutation_type="pairings",
            n_resamples=n_reps,
            random_state=42,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    diff_ols = float(abs(so_ols.observed_coef - sm_ols.params[1]))

    return [
        BenchRow(
            workload=f"panel.ritest_feols (B={n_reps}, {n_firms}x{n_years})",
            oracle_name="pyfixest.Feols.ritest",
            statoxide_ms=so_fe_ms,
            oracle_ms=pf_ri_ms,
            speedup=pf_ri_ms / so_fe_ms if so_fe_ms > 0 else None,
            max_abs_diff=diff_fe,
        ),
        BenchRow(
            workload=f"panel.ritest_ols (B={n_reps}, N={len(y)})",
            oracle_name="scipy.stats.permutation_test",
            statoxide_ms=so_ols_ms,
            oracle_ms=sp_ms,
            speedup=sp_ms / so_ols_ms if so_ols_ms > 0 else None,
            max_abs_diff=diff_ols,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave A3 fixest/pyfixest rival benchmarks")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run")
    parser.add_argument("--threads", type=int, default=None, help="Symmetric thread budget")
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON to stdout (bare --json / '-') or write to path",
    )
    args = parser.parse_args()

    def _run_all() -> list[BenchRow]:
        out: list[BenchRow] = [bench_parse_multi(args.quick)]
        out.extend(bench_fe_poisson(args.quick))
        out.extend(bench_fe_glm_logit(args.quick))
        out.extend(bench_fe_negbin(args.quick))
        out.extend(bench_fixest_multi(args.quick))
        out.extend(bench_ritest(args.quick))
        return out

    if args.json == "-":
        with contextlib.redirect_stdout(io.StringIO()):
            rows = _run_all()
        print(json.dumps({"results": [asdict(r) for r in rows]}, indent=2))
        return

    rows = _run_all()

    print(f"{'Workload':<48} {'Rival':<32} {'SO (ms)':>9} {'Rival (ms)':>10} {'Speedup':>9} {'MaxDiff':>10}")
    print("-" * 124)
    for r in rows:
        sp = f"{r.speedup:8.2f}x" if r.speedup is not None else "      n/a"
        md = f"{r.max_abs_diff:10.2e}" if r.max_abs_diff is not None else "       n/a"
        so_s = f"{r.statoxide_ms:9.3f}" if r.statoxide_ms is not None else "      n/a"
        or_s = f"{r.oracle_ms:10.3f}" if r.oracle_ms is not None else "       n/a"
        print(f"{r.workload:<48} {r.oracle_name:<32} {so_s} {or_s} {sp} {md}")

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"results": [asdict(r) for r in rows]}, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
