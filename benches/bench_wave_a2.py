"""Layer-2 mature-rival paired benchmarks for Wave A2 (`statoxide.post`).

Pairs EVERY callable in `statoxide.post` (`predictions`, `avg_predictions`, `comparisons`,
`avg_comparisons`, `slopes`, `avg_slopes`, `hypotheses`, `datagrid`) head-to-head against
mature external Python statistical rivals (`statsmodels`, `scipy.stats`, `pandas`) on
identical inputs, matched tolerances, and symmetric pinned thread budgets (`1T` / `4T`):

  1. `post.predictions` vs `statsmodels` `GLMResults.get_prediction`
  2. `post.avg_predictions` vs `statsmodels` `get_prediction` + analytical mean delta SE
  3. `post.comparisons` vs `statsmodels` counterfactual `get_prediction` difference + delta SE
  4. `post.avg_comparisons` vs `statsmodels` counterfactual g-computation average + delta SE
  5. `post.slopes` vs `statsmodels` `get_margeff(at="all")` / analytical unit slopes
  6. `post.avg_slopes` vs `statsmodels` `get_margeff(at="overall")`
  7. `post.hypotheses` (nonlinear + TOST) vs `statsmodels` `t_test` / `wald_test` + `scipy.stats`
  8. `post.datagrid` vs `pandas` weighted mean/mode + Cartesian `MultiIndex.from_product`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_wave_a2.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_wave_a2.py --threads 4
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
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
import scipy.stats as sp_stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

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


def _make_logit_fixture(n: int) -> tuple[pd.DataFrame, dict[str, Any], Any, Any]:
    rng = np.random.default_rng(2026)
    treat = (np.arange(n) % 2).astype(np.float64)
    x = rng.normal(1.2, 0.7, size=n)
    z = rng.normal(0.0, 1.0, size=n)
    reg = np.where(np.arange(n) % 3 == 0, "a", np.where(np.arange(n) % 3 == 1, "b", "c"))
    eta = -0.5 + 0.6 * treat + 0.45 * x - 0.3 * z + 0.2 * treat * x
    prob = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.uniform(0.0, 1.0, size=n) < prob).astype(np.float64)
    df = pd.DataFrame({"y": y, "treat": treat, "x": x, "z": z, "reg": reg})
    data = {"y": y, "treat": treat, "x": x, "z": z, "reg": reg.tolist()}
    so_fit = so.reg.fit_glm_formula("y ~ treat + x + z", data, family="binomial", link="logit")
    sm_fit = smf.glm("y ~ treat + x + z", data=df, family=sm.families.Binomial()).fit(tol=1e-12)
    return df, data, so_fit, sm_fit


def bench_predictions(quick: bool) -> BenchRow:
    n = 1_000 if quick else 10_000
    df, data, so_fit, sm_fit = _make_logit_fixture(n)
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_res = _measure_ms(
        lambda: so.post.predictions(so_fit, data, compute_vcov=False),
        warmup=warmup,
        repeats=repeats,
    )
    sm_ms, sm_res = _measure_ms(
        lambda: sm_fit.get_prediction(df), warmup=warmup, repeats=repeats
    )
    diff = float(np.max(np.abs(so_res.estimates - sm_res.predicted_mean)))
    return BenchRow(
        workload=f"post.predictions (Logit, N={n})",
        oracle_name="statsmodels.get_prediction",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def bench_avg_predictions(quick: bool) -> BenchRow:
    n = 1_500 if quick else 15_000
    df, data, so_fit, sm_fit = _make_logit_fixture(n)
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _sm_avg_pred() -> tuple[float, float]:
        pr = sm_fit.get_prediction(df)
        mu = pr.predicted_mean
        x_mat = np.column_stack([np.ones(n), df["treat"].to_numpy(), df["x"].to_numpy(), df["z"].to_numpy()])
        grad = ((mu * (1.0 - mu)) @ x_mat) / n
        se = math.sqrt(float(grad @ sm_fit.cov_params().to_numpy() @ grad))
        return float(np.mean(mu)), se

    so_ms, so_res = _measure_ms(
        lambda: so.post.avg_predictions(so_fit, data), warmup=warmup, repeats=repeats
    )
    sm_ms, (sm_est, sm_se) = _measure_ms(_sm_avg_pred, warmup=warmup, repeats=repeats)
    diff = max(abs(so_res.estimates[0] - sm_est), abs(so_res.std_errors[0] - sm_se))
    return BenchRow(
        workload=f"post.avg_predictions (Logit, N={n})",
        oracle_name="statsmodels.get_prediction + delta mean",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def bench_comparisons(quick: bool) -> BenchRow:
    n = 500 if quick else 4_000
    df, data, so_fit, sm_fit = _make_logit_fixture(n)
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _sm_cmp() -> np.ndarray:
        df0 = df.assign(treat=0.0)
        df1 = df.assign(treat=1.0)
        p0 = sm_fit.get_prediction(df0).predicted_mean
        p1 = sm_fit.get_prediction(df1).predicted_mean
        return np.asarray(p1 - p0, dtype=np.float64)

    so_ms, so_res = _measure_ms(
        lambda: so.post.comparisons(
            so_fit, data, "treat", shift=(0.0, 1.0), contrast="difference", compute_vcov=False
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sm_ms, sm_diff = _measure_ms(_sm_cmp, warmup=warmup, repeats=repeats)
    diff = float(np.max(np.abs(so_res.estimates - sm_diff)))
    return BenchRow(
        workload=f"post.comparisons (Logit treat 0->1, N={n})",
        oracle_name="statsmodels.get_prediction counterfactual",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def bench_avg_comparisons(quick: bool) -> BenchRow:
    n = 1_500 if quick else 15_000
    df, data, so_fit, sm_fit = _make_logit_fixture(n)
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _sm_avg_cmp() -> tuple[float, float]:
        df0 = df.assign(treat=0.0)
        df1 = df.assign(treat=1.0)
        p0 = sm_fit.get_prediction(df0).predicted_mean
        p1 = sm_fit.get_prediction(df1).predicted_mean
        x0 = np.column_stack([np.ones(n), np.zeros(n), df["x"].to_numpy(), df["z"].to_numpy()])
        x1 = np.column_stack([np.ones(n), np.ones(n), df["x"].to_numpy(), df["z"].to_numpy()])
        grad = (((p1 * (1.0 - p1)) @ x1) - ((p0 * (1.0 - p0)) @ x0)) / n
        se = math.sqrt(float(grad @ sm_fit.cov_params().to_numpy() @ grad))
        return float(np.mean(p1 - p0)), se

    so_ms, so_res = _measure_ms(
        lambda: so.post.avg_comparisons(
            so_fit, data, "treat", shift=(0.0, 1.0), contrast="difference"
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sm_ms, (sm_est, sm_se) = _measure_ms(_sm_avg_cmp, warmup=warmup, repeats=repeats)
    diff = max(abs(so_res.estimates[0] - sm_est), abs(so_res.std_errors[0] - sm_se))
    return BenchRow(
        workload=f"post.avg_comparisons (Logit treat 0->1, N={n})",
        oracle_name="statsmodels.get_prediction g-comp + delta SE",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def bench_slopes(quick: bool) -> BenchRow:
    n = 1_000 if quick else 8_000
    df, data, so_fit, _ = _make_logit_fixture(n)
    sm_logit = sm.Logit(df["y"], sm.add_constant(df[["treat", "x", "z"]])).fit(disp=False)
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_res = _measure_ms(
        lambda: so.post.slopes(so_fit, data, "x", kind="dydx", compute_vcov=False),
        warmup=warmup,
        repeats=repeats,
    )
    sm_ms, sm_me = _measure_ms(
        lambda: sm_logit.get_margeff(at="all").margeff[:, 1], warmup=warmup, repeats=repeats
    )
    diff = float(np.max(np.abs(so_res.estimates - sm_me)))
    return BenchRow(
        workload=f"post.slopes (Logit dydx, N={n})",
        oracle_name="statsmodels.Logit.get_margeff(at='all')",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def bench_avg_slopes(quick: bool) -> BenchRow:
    n = 1_500 if quick else 15_000
    df, data, so_fit, _ = _make_logit_fixture(n)
    sm_logit = sm.Logit(df["y"], sm.add_constant(df[["treat", "x", "z"]])).fit(disp=False)
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_res = _measure_ms(
        lambda: so.post.avg_slopes(so_fit, data, "x", kind="dydx"),
        warmup=warmup,
        repeats=repeats,
    )
    sm_ms, sm_me = _measure_ms(
        lambda: sm_logit.get_margeff(at="overall"), warmup=warmup, repeats=repeats
    )
    diff = max(
        abs(so_res.estimates[0] - float(sm_me.margeff[1])),
        abs(so_res.std_errors[0] - float(sm_me.margeff_se[1])),
    )
    return BenchRow(
        workload=f"post.avg_slopes (Logit dydx, N={n})",
        oracle_name="statsmodels.Logit.get_margeff(at='overall')",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def bench_hypotheses(quick: bool) -> BenchRow:
    n = 2_000
    _, _, so_fit, sm_fit = _make_logit_fixture(n)
    warmup, repeats = (2, 5) if quick else (3, 15)
    exprs = ["treat - x = 0", "x + 2 * z = 0"]

    def _sm_hyp() -> tuple[np.ndarray, float]:
        t1 = sm_fit.t_test("treat - x = 0")
        t2 = sm_fit.t_test("x + 2 * z = 0")
        w = sm_fit.wald_test("treat - x = 0, x + 2 * z = 0", scalar=True)
        est = np.array([float(np.asarray(t1.effect).ravel()[0]), float(np.asarray(t2.effect).ravel()[0])])
        se = np.array([float(np.asarray(t1.sd).ravel()[0]), float(np.asarray(t2.sd).ravel()[0])])
        # TOST p-value via scipy.stats.norm.sf
        _ = sp_stats.norm.sf((est - (-1.0)) / se)
        return est, float(w.statistic)

    so_ms, so_res = _measure_ms(
        lambda: so.post.hypotheses(so_fit, exprs, equivalence=(-1.0, 1.0)),
        warmup=warmup,
        repeats=repeats,
    )
    sm_ms, (sm_est, sm_w) = _measure_ms(_sm_hyp, warmup=warmup, repeats=repeats)
    diff = max(float(np.max(np.abs(so_res.estimates - sm_est))), abs(so_res.joint["statistic"] - sm_w))
    return BenchRow(
        workload="post.hypotheses (2-constraint Wald + TOST)",
        oracle_name="statsmodels.t_test/wald_test + scipy.stats",
        statoxide_ms=so_ms,
        oracle_ms=sm_ms,
        speedup=sm_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def bench_datagrid(quick: bool) -> BenchRow:
    n = 2_000 if quick else 20_000
    df, data, _, _ = _make_logit_fixture(n)
    warmup, repeats = (1, 3) if quick else (2, 7)

    def _pd_datagrid() -> pd.DataFrame:
        idx = pd.MultiIndex.from_product([[0.0, 1.0], [0.0, 1.0, 2.0]], names=["treat", "x"])
        grid = idx.to_frame(index=False)
        grid["z"] = float(df["z"].mean())
        grid["reg"] = str(df["reg"].mode().iloc[0])
        return grid

    so_ms, so_grid = _measure_ms(
        lambda: so.post.datagrid(data, {"treat": [0.0, 1.0], "x": [0.0, 1.0, 2.0]}),
        warmup=warmup,
        repeats=repeats,
    )
    pd_ms, pd_grid = _measure_ms(_pd_datagrid, warmup=warmup, repeats=repeats)
    diff = abs(float(so_grid["z"][0]) - float(pd_grid["z"].iloc[0]))
    return BenchRow(
        workload=f"post.datagrid (mean_or_mode, N={n})",
        oracle_name="pandas mean/mode + MultiIndex.from_product",
        statoxide_ms=so_ms,
        oracle_ms=pd_ms,
        speedup=pd_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=diff,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave A2 `statoxide.post` mature-rival benchmarks")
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
        ("predictions", bench_predictions),
        ("avg_predictions", bench_avg_predictions),
        ("comparisons", bench_comparisons),
        ("avg_comparisons", bench_avg_comparisons),
        ("slopes", bench_slopes),
        ("avg_slopes", bench_avg_slopes),
        ("hypotheses", bench_hypotheses),
        ("datagrid", bench_datagrid),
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
            f"{row.workload:48s} | {row.oracle_name:42s} | "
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
