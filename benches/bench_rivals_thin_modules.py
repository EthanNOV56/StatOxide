"""Layer-2 mature-rival paired benchmarks for thin-coverage StatOxide modules.

Expands rival-paired Layer-2 benchmark coverage across `linalg`, `optim`, `stats`,
`special`, `infer`, `reg` (sandwich), `dist`, and `formula` head-to-head against
mature external rivals (`scipy`, `statsmodels`, `patsy`, vectorized `numpy`) on
identical inputs, matched tolerances, and symmetric pinned thread budgets (`1T`/`4T`):

  - `linalg`: `lu_solve` (`400x400`, C/F-order) vs `scipy.linalg.solve`;
    `solve_banded_spd` (`N=20k, bw=3`) vs `scipy.linalg.solveh_banded`
  - `optim`: `minimize_lbfgs_b` (`d=10` box Rosenbrock) vs `scipy.optimize.minimize(L-BFGS-B)`;
    `minimize_trust_region_ncg` (`d=16` quartic+SPD) vs `scipy.optimize.minimize(trust-ncg)`
  - `stats`: `distance_correlation` (`N=1k`) vs `scipy.spatial.distance.cdist`;
    `t_test_ind(equal_var=False)` (`N=100k`) vs `scipy.stats.ttest_ind`;
    `anderson_darling_normal` (`N=50k`) vs `scipy.stats.anderson`;
    `levene_test` (`4x25k`) vs `scipy.stats.levene`;
    `romano_wolf_stepdown` (`B=2000, M=20`) vs vectorized `numpy`
  - `special`: `norm_ppf` (`N=100k`, backed by `norm_ppf_slice`), `gammainc`,
    `betainc`, `bessel_j0`, `bessel_jn` (`N=50k`) vs `scipy.special`
  - `reg` / `infer`: `reg.compute_sandwich_vcov` (HC3, `10kx10`) vs `statsmodels`;
    `infer.sample_from_ids` + `ols_xy` + `infer("cr0")` (`10kx10`) vs `statsmodels`;
    `infer.hac_mean_test` (`N=50k`, Bartlett lags=8) vs `statsmodels`;
    `infer` cluster `ResamplingPlan.ols_xy` (`N=2k, 50 clusters, B=200`) vs `numpy`
  - `dist`: `eval_continuous` (`normal`, `student_t`, `gamma`, `N=100k`) vs `scipy.stats`
  - `formula`: `bspline_basis` (`N=50k, df=8, degree=3`) vs `patsy.dmatrix`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_rivals_thin_modules.py --threads 1
    uv run --project benches --no-sync python benches/bench_rivals_thin_modules.py --threads 4
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import sys
import warnings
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
_EXTRA_THREAD_VARS: tuple[str, ...] = (*HARNESS.THREAD_ENV_VARS, "NUMEXPR_NUM_THREADS")
_CLI_THREADS = _extract_cli_threads(sys.argv[1:])
if _CLI_THREADS is not None:
    HARNESS.apply_thread_pinning(_CLI_THREADS)
    os.environ["NUMEXPR_NUM_THREADS"] = str(_CLI_THREADS)
else:
    _default_thr = os.environ.get("RAYON_NUM_THREADS", "4")
    for _env_var in _EXTRA_THREAD_VARS:
        os.environ.setdefault(_env_var, _default_thr)

import numpy as np

import statoxide as so


@dataclass
class BenchRow:
    workload: str
    oracle_name: str
    statoxide_ms: float | None
    oracle_ms: float | None
    speedup: float | None
    max_abs_diff: float | None
    statoxide_iqr_ms: float | None = None
    statoxide_min_ms: float | None = None
    oracle_iqr_ms: float | None = None
    oracle_min_ms: float | None = None
    statoxide_peak_rss_kib: int | None = None
    oracle_peak_rss_kib: int | None = None
    note: str = ""


def _measure_ms(
    fn: Callable[[], Any],
    *,
    warmup: int = 2,
    repeats: int = 7,
    inner_iters: int = 1,
) -> tuple[float, float, float, int | None, Any]:
    stats, last = HARNESS.measure_us(
        fn, warmup=warmup, repeats=repeats, inner_iters=inner_iters, gc_collect=True
    )
    rss = HARNESS.read_peak_rss_kib()
    return (
        stats.median_us / 1_000.0,
        stats.iqr_us / 1_000.0,
        stats.min_us / 1_000.0,
        rss,
        last,
    )


def _skip_row(workload: str, oracle_name: str, missing: str) -> BenchRow:
    return BenchRow(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=None,
        oracle_ms=None,
        speedup=None,
        max_abs_diff=None,
        note=f"skipped: missing optional rival ({missing})",
    )


def _ok_row(
    *,
    workload: str,
    oracle_name: str,
    so_stats: tuple[float, float, float, int | None],
    or_stats: tuple[float, float, float, int | None],
    max_abs_diff: float,
    note: str = "",
) -> BenchRow:
    so_med, so_iqr, so_min, so_rss = so_stats
    or_med, or_iqr, or_min, or_rss = or_stats
    if not (math.isfinite(so_med) and math.isfinite(or_med) and so_med > 0.0):
        raise ValueError(f"{workload}: non-finite or non-positive timing")
    if not math.isfinite(max_abs_diff):
        raise ValueError(f"{workload}: non-finite max_abs_diff={max_abs_diff}")
    return BenchRow(
        workload=workload,
        oracle_name=oracle_name,
        statoxide_ms=so_med,
        oracle_ms=or_med,
        speedup=or_med / so_med,
        max_abs_diff=float(max_abs_diff),
        statoxide_iqr_ms=so_iqr,
        statoxide_min_ms=so_min,
        oracle_iqr_ms=or_iqr,
        oracle_min_ms=or_min,
        statoxide_peak_rss_kib=so_rss,
        oracle_peak_rss_kib=or_rss,
        note=note,
    )


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


# =============================================================================
# 1. Linalg (`lu_solve`, `solve_banded_spd`)
# =============================================================================


def bench_linalg_thin(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_lu = 200 if quick else 400
    n_band, bw = (5_000, 3) if quick else (20_000, 3)
    repeats = 5 if quick else 9
    try:
        from scipy import linalg as sla
    except ImportError as exc:
        return [
            _skip_row(f"linalg.lu_solve ({n_lu}x{n_lu}, C-order)", "scipy.linalg.solve", str(exc)),
            _skip_row(
                f"linalg.solve_banded_spd (N={n_band},bw={bw})",
                "scipy.linalg.solveh_banded",
                str(exc),
            ),
        ]

    rows: list[BenchRow] = []
    a_c = np.ascontiguousarray(rng.standard_normal((n_lu, n_lu)) + 4.0 * np.eye(n_lu))
    a_f = np.asfortranarray(a_c)
    rhs = np.ascontiguousarray(rng.standard_normal(n_lu))
    for order_tag, mat in (("C-order", a_c), ("F-order", a_f)):
        so_med, so_iqr, so_min, so_rss, x_so = _measure_ms(
            lambda m_=mat: so.linalg.lu_solve(m_, rhs), warmup=2, repeats=repeats
        )
        or_med, or_iqr, or_min, or_rss, x_sp = _measure_ms(
            lambda m_=mat: sla.solve(m_, rhs), warmup=2, repeats=repeats
        )
        rows.append(
            _ok_row(
                workload=f"linalg.lu_solve ({n_lu}x{n_lu}, {order_tag})",
                oracle_name=f"scipy.linalg.solve ({order_tag})",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=float(np.max(np.abs(x_so - x_sp))),
                note="max|Δx|",
            )
        )

    ab_lower = np.zeros((bw + 1, n_band), dtype=np.float64)
    row_abs_sum = np.zeros(n_band, dtype=np.float64)
    for k in range(1, bw + 1):
        vals = rng.uniform(-0.4, 0.4, size=n_band - k)
        ab_lower[k, : n_band - k] = vals
        row_abs_sum[: n_band - k] += np.abs(vals)
        row_abs_sum[k:] += np.abs(vals)
    ab_lower[0, :] = row_abs_sum + 2.0
    rhs_b = np.ascontiguousarray(rng.standard_normal(n_band))
    inner_b = 3 if quick else 5

    so_med, so_iqr, so_min, so_rss, xb_so = _measure_ms(
        lambda: so.linalg.solve_banded_spd(ab_lower, rhs_b),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_b,
    )
    or_med, or_iqr, or_min, or_rss, xb_sp = _measure_ms(
        lambda: sla.solveh_banded(ab_lower, rhs_b, lower=True),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_b,
    )
    rows.append(
        _ok_row(
            workload=f"linalg.solve_banded_spd (N={n_band // 1000}k,bw={bw})",
            oracle_name="scipy.linalg.solveh_banded(lower=True)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(xb_so - xb_sp))),
            note=f"inner={inner_b}; max|Δx|",
        )
    )
    return rows


# =============================================================================
# 2. Optim (`minimize_lbfgs_b`, `minimize_trust_region_ncg`)
# =============================================================================


def bench_optim_thin(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    d_lb = 6 if quick else 10
    d_tr = 10 if quick else 16
    repeats = 3 if quick else 7
    try:
        from scipy import optimize as sopt
    except ImportError as exc:
        return [
            _skip_row(f"optim.minimize_lbfgs_b (d={d_lb})", "scipy.optimize(L-BFGS-B)", str(exc)),
            _skip_row(
                f"optim.minimize_trust_region_ncg (d={d_tr})", "scipy.optimize(trust-ncg)", str(exc)
            ),
        ]

    rows: list[BenchRow] = []

    # 2a. Box-constrained Rosenbrock (L-BFGS-B)
    x0_lb = np.full(d_lb, 0.25, dtype=np.float64)
    lo = np.full(d_lb, -1.5, dtype=np.float64)
    hi = np.full(d_lb, 0.85, dtype=np.float64)
    bounds = list(zip(lo.tolist(), hi.tolist(), strict=True))

    def rosen_f(x: np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64)
        return float(np.sum(100.0 * (arr[1:] - arr[:-1] ** 2) ** 2 + (1.0 - arr[:-1]) ** 2))

    def rosen_g(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        g = np.zeros_like(arr)
        g[:-1] += -400.0 * arr[:-1] * (arr[1:] - arr[:-1] ** 2) - 2.0 * (1.0 - arr[:-1])
        g[1:] += 200.0 * (arr[1:] - arr[:-1] ** 2)
        return g

    so_med, so_iqr, so_min, so_rss, r_so = _measure_ms(
        lambda: so.optim.minimize_lbfgs_b(
            rosen_f, x0_lb, lower=lo, upper=hi, grad=rosen_g, tol=1e-9, max_iter=500
        ),
        warmup=1,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, r_sp = _measure_ms(
        lambda: sopt.minimize(
            rosen_f,
            x0_lb,
            method="L-BFGS-B",
            jac=rosen_g,
            bounds=bounds,
            options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 500},
        ),
        warmup=1,
        repeats=repeats,
    )
    rows.append(
        _ok_row(
            workload=f"optim.minimize_lbfgs_b (Rosenbrock d={d_lb})",
            oracle_name="scipy.optimize.minimize(L-BFGS-B)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(np.asarray(r_so["x"]) - r_sp.x))),
            note=f"Python callbacks; iters={r_so['iterations']} vs {r_sp.nit}",
        )
    )

    # 2b. Smooth strongly convex quartic+quadratic (Trust-NCG with analytic HVP)
    fac = rng.standard_normal((2 * d_tr, d_tr))
    h_mat = np.ascontiguousarray(fac.T @ fac / (2 * d_tr) + 0.5 * np.eye(d_tr))
    c_vec = rng.standard_normal(d_tr)
    x0_tr = np.zeros(d_tr, dtype=np.float64)

    def q_f(x: np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64)
        return float(0.5 * arr @ (h_mat @ arr) + c_vec @ arr + 0.05 * np.sum(arr**4))

    def q_g(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return h_mat @ arr + c_vec + 0.2 * (arr**3)

    def q_hvp(x: np.ndarray, p: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        pv = np.asarray(p, dtype=np.float64)
        return h_mat @ pv + 0.6 * (arr**2) * pv

    so_med, so_iqr, so_min, so_rss, r_so2 = _measure_ms(
        lambda: so.optim.minimize_trust_region_ncg(q_f, q_g, q_hvp, x0_tr, tol=1e-9, max_iter=200),
        warmup=1,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, r_sp2 = _measure_ms(
        lambda: sopt.minimize(
            q_f,
            x0_tr,
            method="trust-ncg",
            jac=q_g,
            hessp=q_hvp,
            options={"gtol": 1e-9, "maxiter": 200},
        ),
        warmup=1,
        repeats=repeats,
    )
    rows.append(
        _ok_row(
            workload=f"optim.minimize_trust_region_ncg (quartic d={d_tr})",
            oracle_name="scipy.optimize.minimize(trust-ncg)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(np.asarray(r_so2["x"]) - r_sp2.x))),
            note=f"Python callbacks; iters={r_so2['iterations']} vs {r_sp2.nit}",
        )
    )
    return rows


# =============================================================================
# 3. Stats (`distance_correlation`, Welch `t_test_ind`, `anderson_darling_normal`,
#           `levene_test`, `romano_wolf_stepdown`)
# =============================================================================


def bench_stats_thin(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_dc = 400 if quick else 1_000
    n_t = 25_000 if quick else 100_000
    n_ad = 15_000 if quick else 50_000
    n_lev = 8_000 if quick else 25_000
    b_rw, m_rw = (600, 12) if quick else (2_000, 20)
    repeats = 5 if quick else 9
    rows: list[BenchRow] = []

    try:
        from scipy import stats as sstats
        from scipy.spatial.distance import cdist
    except ImportError as exc:
        return [_skip_row("stats.thin_suite", "scipy.stats", str(exc))]

    # 3a. Distance correlation
    xd = rng.standard_normal(n_dc)
    yd = 0.6 * xd + 0.3 * (xd**2) + rng.standard_normal(n_dc) * 0.5

    def scipy_dcor(x: np.ndarray, y: np.ndarray) -> float:
        a = cdist(x[:, None], x[:, None], metric="euclidean")
        b = cdist(y[:, None], y[:, None], metric="euclidean")
        a_c = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
        b_c = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
        dcov2 = float(np.mean(a_c * b_c))
        dvar_x = float(np.mean(a_c * a_c))
        dvar_y = float(np.mean(b_c * b_c))
        return math.sqrt(max(dcov2, 0.0) / math.sqrt(dvar_x * dvar_y))

    so_med, so_iqr, so_min, so_rss, dc_so = _measure_ms(
        lambda: so.stats.distance_correlation(xd, yd), warmup=1, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, dc_sp = _measure_ms(
        lambda: scipy_dcor(xd, yd), warmup=1, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"stats.distance_correlation (N={n_dc})",
            oracle_name="scipy.spatial.cdist dCor",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=abs(float(dc_so) - float(dc_sp)),
            note=f"dCor={dc_so:.6f}",
        )
    )

    # 3b. Welch two-sample t-test
    xt = rng.standard_normal(n_t)
    yt = rng.standard_normal(n_t) * 1.4 + 0.05
    inner_t = 5 if quick else 10
    so_med, so_iqr, so_min, so_rss, wt_so = _measure_ms(
        lambda: so.stats.t_test_ind(xt, yt, equal_var=False),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_t,
    )
    or_med, or_iqr, or_min, or_rss, wt_sp = _measure_ms(
        lambda: sstats.ttest_ind(xt, yt, equal_var=False),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_t,
    )
    rows.append(
        _ok_row(
            workload=f"stats.t_test_ind (Welch, N={n_t // 1000}k)",
            oracle_name="scipy.stats.ttest_ind(equal_var=False)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=max(
                abs(float(wt_so["statistic"]) - float(wt_sp.statistic)),
                abs(float(wt_so["p_value"]) - float(wt_sp.pvalue)),
            ),
            note=f"inner={inner_t}; max(|Δt|, |Δp|)",
        )
    )

    # 3c. Anderson-Darling normality test
    x_ad = rng.standard_normal(n_ad)
    so_med, so_iqr, so_min, so_rss, ad_so = _measure_ms(
        lambda: so.stats.anderson_darling_normal(x_ad), warmup=2, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, ad_sp = _measure_ms(
        lambda: sstats.anderson(x_ad, dist="norm"), warmup=2, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"stats.anderson_darling_normal (N={n_ad // 1000}k)",
            oracle_name="scipy.stats.anderson(norm)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=abs(float(ad_so["statistic"]) - float(ad_sp.statistic)),
            note=f"A2={ad_so['statistic']:.6f}",
        )
    )

    # 3d. Levene median-centered test (4 groups)
    groups = [rng.standard_normal(n_lev) * (1.0 + 0.1 * g) for g in range(4)]
    so_med, so_iqr, so_min, so_rss, lv_so = _measure_ms(
        lambda: so.stats.levene_test(groups, center="median"), warmup=2, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, lv_sp = _measure_ms(
        lambda: sstats.levene(*groups, center="median"), warmup=2, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"stats.levene_test (4x{n_lev // 1000}k, median)",
            oracle_name="scipy.stats.levene(center='median')",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=max(
                abs(float(lv_so["statistic"]) - float(lv_sp.statistic)),
                abs(float(lv_so["p_value"]) - float(lv_sp.pvalue)),
            ),
            note="max(|ΔF|, |Δp|)",
        )
    )

    # 3e. Romano-Wolf stepdown multiple testing
    t_obs = np.abs(rng.standard_normal(m_rw)) + 0.5
    t_boot = np.ascontiguousarray(np.abs(rng.standard_normal((b_rw, m_rw))))

    def numpy_rw(obs: np.ndarray, boot: np.ndarray) -> np.ndarray:
        order = np.argsort(-obs)
        out = np.empty(len(obs), dtype=np.float64)
        prev = 0.0
        n_b = float(boot.shape[0])
        for s in range(len(obs)):
            max_b = np.max(boot[:, order[s:]], axis=1)
            p = (1.0 + float(np.sum(max_b >= obs[order[s]]))) / (n_b + 1.0)
            prev = max(prev, p)
            out[order[s]] = prev
        return out

    so_med, so_iqr, so_min, so_rss, rw_so = _measure_ms(
        lambda: so.stats.romano_wolf_stepdown(t_obs, t_boot), warmup=2, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, rw_np = _measure_ms(
        lambda: numpy_rw(t_obs, t_boot), warmup=2, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"stats.romano_wolf_stepdown (B={b_rw},M={m_rw})",
            oracle_name="numpy Romano-Wolf stepdown",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(rw_so - rw_np))),
            note="max|Δp_adj|",
        )
    )

    return rows


# =============================================================================
# 4. Special (`norm_ppf`, `gammainc`, `betainc`, `bessel_j0`, `bessel_jn`)
# =============================================================================


def bench_special_thin(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_ppf = 25_000 if quick else 100_000
    n_sp = 15_000 if quick else 50_000
    repeats = 5 if quick else 9
    try:
        from scipy import special as ssp
    except ImportError as exc:
        return [_skip_row("special.thin_suite", "scipy.special", str(exc))]

    rows: list[BenchRow] = []

    p_arr = np.ascontiguousarray(rng.uniform(1e-6, 1.0 - 1e-6, size=n_ppf))
    so_med, so_iqr, so_min, so_rss, z_so = _measure_ms(
        lambda: so.special.norm_ppf(p_arr), warmup=2, repeats=repeats, inner_iters=5
    )
    or_med, or_iqr, or_min, or_rss, z_sp = _measure_ms(
        lambda: ssp.ndtri(p_arr), warmup=2, repeats=repeats, inner_iters=5
    )
    rows.append(
        _ok_row(
            workload=f"special.norm_ppf (N={n_ppf // 1000}k, norm_ppf_slice)",
            oracle_name="scipy.special.ndtri",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(z_so - z_sp))),
            note="vectorized slice path (inner=5)",
        )
    )

    a_g = np.ascontiguousarray(rng.uniform(0.5, 10.0, size=n_sp))
    x_g = np.ascontiguousarray(rng.uniform(0.1, 15.0, size=n_sp))
    so_med, so_iqr, so_min, so_rss, g_so = _measure_ms(
        lambda: so.special.gammainc(a_g, x_g), warmup=2, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, g_sp = _measure_ms(
        lambda: ssp.gammainc(a_g, x_g), warmup=2, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"special.gammainc (N={n_sp // 1000}k)",
            oracle_name="scipy.special.gammainc",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(g_so - g_sp))),
            note="regularized lower incomplete gamma",
        )
    )

    a_b = np.ascontiguousarray(rng.uniform(0.5, 8.0, size=n_sp))
    b_b = np.ascontiguousarray(rng.uniform(0.5, 8.0, size=n_sp))
    x_b = np.ascontiguousarray(rng.uniform(0.01, 0.99, size=n_sp))
    so_med, so_iqr, so_min, so_rss, bi_so = _measure_ms(
        lambda: so.special.betainc(a_b, b_b, x_b), warmup=2, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, bi_sp = _measure_ms(
        lambda: ssp.betainc(a_b, b_b, x_b), warmup=2, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"special.betainc (N={n_sp // 1000}k)",
            oracle_name="scipy.special.betainc",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(bi_so - bi_sp))),
            note="regularized incomplete beta",
        )
    )

    x_j = np.ascontiguousarray(rng.uniform(0.0, 25.0, size=n_sp))
    so_med, so_iqr, so_min, so_rss, j0_so = _measure_ms(
        lambda: so.special.bessel_j0(x_j), warmup=2, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, j0_sp = _measure_ms(
        lambda: ssp.j0(x_j), warmup=2, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"special.bessel_j0 (N={n_sp // 1000}k)",
            oracle_name="scipy.special.j0",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(j0_so - j0_sp))),
            note="Bessel J_0",
        )
    )

    so_med, so_iqr, so_min, so_rss, jn_so = _measure_ms(
        lambda: so.special.bessel_jn(3, x_j), warmup=2, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, jn_sp = _measure_ms(
        lambda: ssp.jv(3, x_j), warmup=2, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"special.bessel_jn (n=3, N={n_sp // 1000}k)",
            oracle_name="scipy.special.jv(3, x)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(jn_so - jn_sp))),
            note="Bessel J_3",
        )
    )
    return rows


# =============================================================================
# 5. Reg Sandwich & Infer (`compute_sandwich_vcov`, `sample_from_ids`,
#    `hac_mean_test`, cluster `ResamplingPlan`)
# =============================================================================


def bench_infer_and_sandwich(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_sw, p_sw, n_cl = (4_000, 10, 50) if quick else (10_000, 10, 100)
    n_hac = 15_000 if quick else 50_000
    n_bt, p_bt, n_cl_bt, n_rep = (1_000, 4, 40, 100) if quick else (2_000, 5, 50, 200)
    repeats = 3 if quick else 7
    rows: list[BenchRow] = []

    try:
        import statsmodels.api as sm
        import statsmodels.stats.sandwich_covariance as sm_sw
    except ImportError as exc:
        return [_skip_row("infer.thin_suite", "statsmodels", str(exc))]

    # 5a. Standalone HC3 sandwich VCOV (`reg.compute_sandwich_vcov`)
    x_sw = np.ascontiguousarray(
        np.column_stack([np.ones(n_sw), rng.standard_normal((n_sw, p_sw - 1))])
    )
    y_sw = x_sw @ rng.standard_normal(p_sw) + rng.standard_normal(n_sw)
    sm_ols_base = sm.OLS(y_sw, x_sw).fit()
    resid_sw = np.ascontiguousarray(sm_ols_base.resid)

    so_med, so_iqr, so_min, so_rss, hc3_so = _measure_ms(
        lambda: so.reg.compute_sandwich_vcov(x_sw, resid_sw, vcov_kind="hc3"),
        warmup=2,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, hc3_sm = _measure_ms(
        lambda: sm_sw.cov_hc3(sm_ols_base), warmup=2, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"reg.compute_sandwich_vcov (HC3, {n_sw // 1000}kx{p_sw})",
            oracle_name="statsmodels.sandwich.cov_hc3",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(hc3_so - hc3_sm))),
            note="HC3 covariance matrix max|Δvcov|",
        )
    )

    # 5b. Composable `infer.sample_from_ids` + `ols_xy` + `infer("cr0")`
    unit_ids = np.arange(n_sw, dtype=np.int64)
    cluster_ids = np.repeat(np.arange(n_cl, dtype=np.int64), n_sw // n_cl)
    so_med, so_iqr, so_min, so_rss, cr_so = _measure_ms(
        lambda: so.infer.sample_from_ids(unit_ids, cluster_ids=cluster_ids)
        .ols_xy(x_sw, y_sw, 1)
        .infer("cr0"),
        warmup=2,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, cr_sm = _measure_ms(
        lambda: sm.OLS(y_sw, x_sw).fit(
            cov_type="cluster", cov_kwds={"groups": cluster_ids, "use_correction": False}
        ),
        warmup=2,
        repeats=repeats,
    )
    rows.append(
        _ok_row(
            workload=f"infer.sample_from_ids+ols_xy (CR0, {n_sw // 1000}kx{p_sw})",
            oracle_name="statsmodels.OLS(cluster, use_corr=False)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=max(
                abs(float(cr_so.estimate) - float(cr_sm.params[1])),
                abs(float(cr_so.std_error) - float(cr_sm.bse[1])),
            ),
            note="CR0 slope + SE parity",
        )
    )

    # 5c. `infer.hac_mean_test` vs statsmodels HAC on intercept-only OLS
    x_hac = np.ascontiguousarray(rng.standard_normal(n_hac) + 0.15)
    ones_hac = np.ones((n_hac, 1), dtype=np.float64)
    so_med, so_iqr, so_min, so_rss, hm_so = _measure_ms(
        lambda: so.infer.hac_mean_test(x_hac, kernel="bartlett", lags=8, small_sample_adjust=False),
        warmup=2,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, hm_sm = _measure_ms(
        lambda: sm.OLS(x_hac, ones_hac).fit(
            cov_type="HAC", cov_kwds={"maxlags": 8, "use_correction": False}
        ),
        warmup=2,
        repeats=repeats,
    )
    rows.append(
        _ok_row(
            workload=f"infer.hac_mean_test (N={n_hac // 1000}k, lags=8)",
            oracle_name="statsmodels.OLS(1, HAC lags=8)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=max(
                abs(float(hm_so["mean"]) - float(hm_sm.params[0])),
                abs(float(hm_so["se"]) - float(hm_sm.bse[0])),
            ),
            note="mean + Bartlett HAC SE",
        )
    )

    # 5d. `infer` cluster bootstrap (`ResamplingPlan.ols_xy`) vs NumPy cluster bootstrap
    x_bt = np.ascontiguousarray(
        np.column_stack([np.ones(n_bt), rng.standard_normal((n_bt, p_bt - 1))])
    )
    y_bt = x_bt @ rng.standard_normal(p_bt) + rng.standard_normal(n_bt)
    u_bt = np.arange(n_bt, dtype=np.int64)
    cl_bt = np.repeat(np.arange(n_cl_bt, dtype=np.int64), n_bt // n_cl_bt)
    smp_bt = so.infer.sample_from_ids(u_bt, cluster_ids=cl_bt)

    def run_so_cluster_boot() -> Any:
        plan = smp_bt.resampling_plan("cluster", n_replicates=n_rep, seed=42)
        return plan.ols_xy(x_bt, y_bt, 1)

    cl_size = n_bt // n_cl_bt
    x_blocks = x_bt.reshape(n_cl_bt, cl_size, p_bt)
    y_blocks = y_bt.reshape(n_cl_bt, cl_size)
    xtx_blocks = np.einsum("gni,gnj->gij", x_blocks, x_blocks)
    xty_blocks = np.einsum("gni,gn->gi", x_blocks, y_blocks)

    def run_numpy_cluster_boot() -> tuple[float, float]:
        r_loc = np.random.default_rng(42)
        draws = r_loc.integers(0, n_cl_bt, size=(n_rep, n_cl_bt))
        counts = np.zeros((n_rep, n_cl_bt), dtype=np.float64)
        for b in range(n_rep):
            counts[b] = np.bincount(draws[b], minlength=n_cl_bt)
        xtx_b = np.einsum("bg,gij->bij", counts, xtx_blocks)
        xty_b = np.einsum("bg,gi->bi", counts, xty_blocks)
        betas = np.linalg.solve(xtx_b, xty_b[..., None])[..., 0]
        full_beta = np.linalg.solve(xtx_blocks.sum(axis=0), xty_blocks.sum(axis=0))
        return float(full_beta[1]), float(np.std(betas[:, 1], ddof=1))

    so_med, so_iqr, so_min, so_rss, cb_so = _measure_ms(
        run_so_cluster_boot, warmup=1, repeats=repeats
    )
    or_med, or_iqr, or_min, or_rss, (beta_np, se_np) = _measure_ms(
        run_numpy_cluster_boot, warmup=1, repeats=repeats
    )
    rows.append(
        _ok_row(
            workload=f"infer.ResamplingPlan(cluster OLS, N={n_bt},B={n_rep})",
            oracle_name="numpy sufficient-stat cluster boot",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=abs(float(cb_so.estimate) - beta_np),
            note=f"point exact |Δβ|; SE={cb_so.std_error:.4f} vs {se_np:.4f} (diff RNG)",
        )
    )
    return rows


# =============================================================================
# 6. Dist (`eval_continuous`: Normal CDF, Student-t CDF, Gamma log-PDF)
# =============================================================================


def bench_dist_thin(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n = 25_000 if quick else 100_000
    repeats = 5 if quick else 9
    try:
        from scipy import stats as sstats
    except ImportError as exc:
        return [_skip_row("dist.eval_continuous", "scipy.stats", str(exc))]

    rows: list[BenchRow] = []
    x_norm = np.ascontiguousarray(rng.standard_normal(n))
    x_pos = np.ascontiguousarray(rng.uniform(0.05, 12.0, size=n))

    # Normal CDF (+ pdf/log_pdf/sf in StatOxide)
    so_med, so_iqr, so_min, so_rss, dn_so = _measure_ms(
        lambda: so.dist.eval_continuous("normal", {"mu": 0.0, "sigma": 1.0}, x_norm),
        warmup=2,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, dn_sp = _measure_ms(
        lambda: (sstats.norm.cdf(x_norm), sstats.norm.logpdf(x_norm)),
        warmup=2,
        repeats=repeats,
    )
    rows.append(
        _ok_row(
            workload=f"dist.eval_continuous (normal, N={n // 1000}k)",
            oracle_name="scipy.stats.norm (cdf+logpdf)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=max(
                float(np.max(np.abs(dn_so["cdf"] - dn_sp[0]))),
                float(np.max(np.abs(dn_so["log_pdf"] - dn_sp[1]))),
            ),
            note="SO also computes pdf+sf",
        )
    )

    # Student-t CDF (df=5)
    so_med, so_iqr, so_min, so_rss, dt_so = _measure_ms(
        lambda: so.dist.eval_continuous("student_t", {"df": 5.0}, x_norm),
        warmup=2,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, dt_sp = _measure_ms(
        lambda: (sstats.t.cdf(x_norm, df=5.0), sstats.t.logpdf(x_norm, df=5.0)),
        warmup=2,
        repeats=repeats,
    )
    rows.append(
        _ok_row(
            workload=f"dist.eval_continuous (student_t df=5, N={n // 1000}k)",
            oracle_name="scipy.stats.t (cdf+logpdf)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=max(
                float(np.max(np.abs(dt_so["cdf"] - dt_sp[0]))),
                float(np.max(np.abs(dt_so["log_pdf"] - dt_sp[1]))),
            ),
            note="SO also computes pdf+sf",
        )
    )

    # Gamma log-PDF & CDF (shape=3.0, rate=1.5 => scale=1/1.5)
    so_med, so_iqr, so_min, so_rss, dg_so = _measure_ms(
        lambda: so.dist.eval_continuous("gamma", {"shape": 3.0, "rate": 1.5}, x_pos),
        warmup=2,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, dg_sp = _measure_ms(
        lambda: (
            sstats.gamma.cdf(x_pos, a=3.0, scale=1.0 / 1.5),
            sstats.gamma.logpdf(x_pos, a=3.0, scale=1.0 / 1.5),
        ),
        warmup=2,
        repeats=repeats,
    )
    rows.append(
        _ok_row(
            workload=f"dist.eval_continuous (gamma, N={n // 1000}k)",
            oracle_name="scipy.stats.gamma (cdf+logpdf)",
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=max(
                float(np.max(np.abs(dg_so["cdf"] - dg_sp[0]))),
                float(np.max(np.abs(dg_so["log_pdf"] - dg_sp[1]))),
            ),
            note="SO also computes pdf+sf",
        )
    )
    return rows


# =============================================================================
# 7. Formula (`bspline_basis` vs `patsy`)
# =============================================================================


def bench_formula_thin(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n = 15_000 if quick else 50_000
    df, degree = 8, 3
    repeats = 5 if quick else 9
    workload = f"formula.bspline_basis (N={n // 1000}k, df={df}, d={degree})"
    oracle_name = "patsy.dmatrix(bs(x, df=8, degree=3))"
    try:
        import patsy
    except ImportError as exc:
        return [_skip_row(workload, oracle_name, str(exc))]

    x = np.ascontiguousarray(rng.uniform(0.0, 10.0, size=n))
    data = {"x": x}
    so_med, so_iqr, so_min, so_rss, bs_so = _measure_ms(
        lambda: so.formula.bspline_basis(x, df=df, degree=degree, include_intercept=False),
        warmup=2,
        repeats=repeats,
    )
    or_med, or_iqr, or_min, or_rss, bs_pt = _measure_ms(
        lambda: np.asarray(patsy.dmatrix(f"bs(x, df={df}, degree={degree}) - 1", data)),
        warmup=2,
        repeats=repeats,
    )
    return [
        _ok_row(
            workload=workload,
            oracle_name=oracle_name,
            so_stats=(so_med, so_iqr, so_min, so_rss),
            or_stats=(or_med, or_iqr, or_min, or_rss),
            max_abs_diff=float(np.max(np.abs(bs_so - bs_pt))),
            note="cubic B-spline basis max|ΔB|",
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Layer-2 mature-rival benchmarks for thin-coverage StatOxide modules."
    )
    parser.add_argument("--quick", action="store_true", help="Run smaller smoke workloads.")
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("RAYON_NUM_THREADS", "4")),
        help="Pinned thread budget across Rayon, OpenMP, BLAS, and Numba (default: 4).",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON results to stdout ('-' or bare --json) or write to the given file path.",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Optional case-insensitive substring filter applied to workload/oracle names.",
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    threads = max(1, int(args.threads))
    quick = bool(args.quick)
    rng = np.random.default_rng(20261227)

    rows: list[BenchRow] = [
        *bench_linalg_thin(rng, quick=quick),
        *bench_optim_thin(rng, quick=quick),
        *bench_stats_thin(rng, quick=quick),
        *bench_special_thin(rng, quick=quick),
        *bench_infer_and_sandwich(rng, quick=quick),
        *bench_dist_thin(rng, quick=quick),
        *bench_formula_thin(rng, quick=quick),
    ]

    if args.filter:
        needle = args.filter.lower()
        rows = [r for r in rows if needle in r.workload.lower() or needle in r.oracle_name.lower()]

    meta = {
        "statoxide": so.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "quick": quick,
        "threads_requested": threads,
        "numpy": np.__version__,
        "scipy": _pkg_version("scipy"),
        "statsmodels": _pkg_version("statsmodels"),
        "patsy": _pkg_version("patsy"),
        "threads": {var: os.environ.get(var, "unset") for var in _EXTRA_THREAD_VARS},
    }

    if args.json is not None:
        payload = json.dumps(
            {"meta": meta, "results": [asdict(r) for r in rows]},
            indent=2,
            allow_nan=False,
        )
        if args.json == "-":
            print(payload)
        else:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")
        return

    mode_str = "quick" if quick else "full"
    print(f"StatOxide Thin-Module Rival Benchmark Suite ({mode_str})")
    print(
        f"statoxide={meta['statoxide']} | scipy={meta['scipy']} | "
        f"statsmodels={meta['statsmodels']} | patsy={meta['patsy']}"
    )
    t_env = meta["threads"]
    print(
        f"Threads: RAYON={t_env['RAYON_NUM_THREADS']} | OMP={t_env['OMP_NUM_THREADS']} | "
        f"OPENBLAS={t_env['OPENBLAS_NUM_THREADS']} | MKL={t_env['MKL_NUM_THREADS']}"
    )
    print()
    header = (
        f"| {'Workload':<56} | {'Oracle':<40} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = f"| {'-' * 56} | {'-' * 40} | {'-' * 14}:| {'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    print(header)
    print(sep)
    for r in rows:
        so_s = f"{r.statoxide_ms:14.3f}" if r.statoxide_ms is not None else f"{'SKIPPED':>14}"
        or_s = f"{r.oracle_ms:11.3f}" if r.oracle_ms is not None else f"{'SKIPPED':>11}"
        sp_s = f"{r.speedup:7.2f}x" if r.speedup is not None else f"{'N/A':>8}"
        df_s = f"{r.max_abs_diff:10.2e}" if r.max_abs_diff is not None else f"{'N/A':>10}"
        print(
            f"| {r.workload:<56} | {r.oracle_name:<40} | {so_s} | {or_s} | {sp_s} | {df_s} | {r.note} |"
        )


if __name__ == "__main__":
    main()
