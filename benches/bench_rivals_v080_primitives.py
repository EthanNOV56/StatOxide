"""Layer-2 mature-rival paired benchmarks for StatOxide v0.8.0 Stage 1B/1C Tier-A primitives.

Pairs every newly landed Stage 1B/1C Tier-A primitive head-to-head against a mature
external rival (`clarabel`, `scipy`, `scikit-learn`, `statsmodels`, vectorized `numpy`)
on identical inputs, matched tolerances, both C-order (`RowMajor`) and F-order
(`ColMajor`) memory layouts where applicable, and symmetric pinned thread budgets
(`1T` and `4T` across Rayon, OpenMP, OpenBLAS, MKL, vecLib, Numba, and NumExpr):

  1. `optim.solve_woodbury_admm_qp` (`N=200, K=10, M=10`, C/F-order) vs
     `clarabel.DefaultSolver` epigraph-split conic QP
  2. `optim.solve_log_barrier_qp` (`N=64`, C/F-order) vs
     `scipy.optimize.minimize(..., method="trust-ncg")` log-space solver
  3. `tsa.cscv_overfitting_test` (`T=1020, N=32, S=12`, C/F-order, `studentized`) vs
     vectorized `numpy` direct-slice CSCV reference (zero shared Chan helpers)
  4. `stats.r2_oos` (`N=100k`) vs `sklearn.metrics.r2_score`
  5. `linalg.sym_eig_participation_ratio` (`400x400`, C/F-order) vs `scipy.linalg.eigh`
  6. `linalg.shrink_off_diagonal` (`400x400`, C/F-order) vs `numpy`
  7. `linalg.low_rank_plus_diag_matvec` & `low_rank_plus_diag_quad_form`
     (vector `diag`, `N=2000, K=16`, C/F-order) vs factored $O(NK)$ `numpy`
  8. `multivar.fit_pca` (`5000x32`, `center=False, scale=True` vs `scipy.linalg.svd`
     and `center=True, scale=True` vs `sklearn.decomposition.PCA`, C/F-order)
  9. `reg.fit_ols(..., vcov_kind="hac", small_sample_correction=True)` (`10k x 10`,
     C/F-order) vs `statsmodels.OLS(..., cov_type="HAC", use_correction=True)`
  10. `etable` (6-model OLS publication table, console & LaTeX) vs
     `statsmodels.iolib.summary2.summary_col`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_rivals_v080_primitives.py --threads 1
    uv run --project benches --no-sync python benches/bench_rivals_v080_primitives.py --threads 4
    python3 tools/run_benchmarks.py --layer py --filter v080_primitives --threads 4
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import itertools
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
    """Read `--threads N` / `--threads=N` before importing native extensions."""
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
# 1. Woodbury ADMM QP (`so.optim.solve_woodbury_admm_qp` vs `clarabel`)
# =============================================================================


def bench_woodbury_admm_qp(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n, k, m = (80, 6, 6) if quick else (200, 10, 10)
    repeats = 3 if quick else 7
    tol = 1e-7

    try:
        import clarabel
        from scipy import sparse as sp
    except ImportError as exc:
        return [
            _skip_row(
                f"optim.solve_woodbury_admm_qp (N={n},K={k},M={m}, C-order)",
                "clarabel.DefaultSolver (epigraph)",
                str(exc),
            ),
            _skip_row(
                f"optim.solve_woodbury_admm_qp (N={n},K={k},M={m}, F-order)",
                "clarabel.DefaultSolver (epigraph)",
                str(exc),
            ),
        ]

    d_q = rng.uniform(0.25, 1.5, size=n).astype(np.float64)
    b_c = np.ascontiguousarray(0.30 * rng.standard_normal((k, n)), dtype=np.float64)
    b_f = np.asfortranarray(b_c)
    gamma = 1.4
    c = rng.standard_normal(n).astype(np.float64)
    lam_vec = (0.04 * (1.0 + 0.5 * rng.uniform(size=n))).astype(np.float64)
    x0 = np.full(n, 1.0 / n, dtype=np.float64)
    lb = np.full(n, -0.05, dtype=np.float64)
    ub = np.full(n, 0.15, dtype=np.float64)

    a_c = np.ascontiguousarray(0.35 * rng.standard_normal((m, n)), dtype=np.float64)
    a_c[0, :] = 1.0
    a_f = np.asfortranarray(a_c)
    ax0 = a_c @ x0
    a_lo = (ax0 - 0.25).astype(np.float64)
    a_hi = (ax0 + 0.25).astype(np.float64)
    a_lo[0] = 1.0
    a_hi[0] = 1.0

    # Pre-build Clarabel epigraph-split conic QP (x, u^+, u^-) outside timer for fairness.
    q_dense = np.diag(d_q) + gamma * (b_c.T @ b_c)
    p_mat = sp.block_diag([sp.triu(q_dense), sp.csc_matrix((2 * n, 2 * n))], format="csc")
    q_vec = np.concatenate([c, lam_vec, lam_vec])

    eq_rows = [
        np.hstack([np.eye(n), -np.eye(n), np.eye(n)]),
        np.hstack([a_c[0:1], np.zeros((1, 2 * n))]),
    ]
    eq_rhs = [x0, np.array([1.0], dtype=np.float64)]

    ineq_rows = [
        np.hstack([np.zeros((2 * n, n)), -np.eye(2 * n)]),
        np.hstack([np.eye(n), np.zeros((n, 2 * n))]),
        np.hstack([-np.eye(n), np.zeros((n, 2 * n))]),
        np.hstack([a_c[1:], np.zeros((m - 1, 2 * n))]),
        np.hstack([-a_c[1:], np.zeros((m - 1, 2 * n))]),
    ]
    ineq_rhs = [np.zeros(2 * n), ub, -lb, a_hi[1:], -a_lo[1:]]

    a_cl = sp.csc_matrix(np.vstack([*eq_rows, *ineq_rows]))
    b_cl = np.concatenate([*eq_rhs, *ineq_rhs])
    cones = [
        clarabel.ZeroConeT(n + 1),
        clarabel.NonnegativeConeT(len(b_cl) - (n + 1)),
    ]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol

    or_med, or_iqr, or_min, or_rss, sol_cl = _measure_ms(
        lambda: clarabel.DefaultSolver(p_mat, q_vec, a_cl, b_cl, cones, settings).solve(),
        warmup=1,
        repeats=repeats,
    )
    if not str(sol_cl.status).endswith("Solved"):
        raise RuntimeError(f"Clarabel failed on woodbury_admm_qp: {sol_cl.status}")
    x_cl = np.asarray(sol_cl.x[:n], dtype=np.float64)
    obj_cl = float(0.5 * x_cl @ (q_dense @ x_cl) + c @ x_cl + np.sum(lam_vec * np.abs(x_cl - x0)))

    rows: list[BenchRow] = []
    for order_tag, b_in, a_in in (("C-order", b_c, a_c), ("F-order", b_f, a_f)):
        so_med, so_iqr, so_min, so_rss, res_so = _measure_ms(
            lambda b_=b_in, a_=a_in: so.optim.solve_woodbury_admm_qp(
                d_q,
                c,
                low_rank_b=b_,
                gamma=gamma,
                l1_weight=lam_vec,
                l1_center=x0,
                lb=lb,
                ub=ub,
                a_mat=a_,
                a_lo=a_lo,
                a_hi=a_hi,
                tol=tol,
                max_iter=2000,
            ),
            warmup=1,
            repeats=repeats,
        )
        if not res_so["converged"]:
            raise RuntimeError(f"StatOxide solve_woodbury_admm_qp ({order_tag}) did not converge")
        x_diff = float(np.max(np.abs(res_so["x"] - x_cl)))
        obj_rel = abs(float(res_so["objective"]) - obj_cl) / max(1.0, abs(obj_cl))
        rows.append(
            _ok_row(
                workload=f"optim.solve_woodbury_admm_qp (N={n},K={k},M={m}, {order_tag})",
                oracle_name="clarabel.DefaultSolver (epigraph)",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=max(x_diff, obj_rel),
                note=f"tol={tol:.0e}, iters={res_so['iterations']}; "
                f"max|Δx|={x_diff:.2e}, rel|Δobj|={obj_rel:.2e}",
            )
        )
    return rows


# =============================================================================
# 2. Log-Barrier QP (`so.optim.solve_log_barrier_qp` vs SciPy trust-ncg)
# =============================================================================


def bench_log_barrier_qp(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n = 32 if quick else 64
    repeats = 5 if quick else 9
    tol = 1e-10

    try:
        from scipy import optimize as sopt
    except ImportError as exc:
        return [
            _skip_row(
                f"optim.solve_log_barrier_qp (N={n}, C-order)",
                "scipy.optimize.minimize(trust-ncg)",
                str(exc),
            ),
            _skip_row(
                f"optim.solve_log_barrier_qp (N={n}, F-order)",
                "scipy.optimize.minimize(trust-ncg)",
                str(exc),
            ),
        ]

    fac = rng.standard_normal((2 * n, n))
    q_c = np.ascontiguousarray(fac.T @ fac / (2 * n) + 0.25 * np.eye(n), dtype=np.float64)
    q_c = 0.5 * (q_c + q_c.T)
    q_f = np.asfortranarray(q_c)
    b_raw = rng.uniform(0.5, 2.5, size=n).astype(np.float64)
    b = b_raw / np.sum(b_raw)

    def run_scipy_log_barrier(q_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z0 = 0.5 * np.log(b / np.diag(q_mat))

        def obj(z: np.ndarray) -> float:
            y = np.exp(z)
            return float(0.5 * y @ (q_mat @ y) - b @ z)

        def grad(z: np.ndarray) -> np.ndarray:
            y = np.exp(z)
            return y * (q_mat @ y) - b

        def hess(z: np.ndarray) -> np.ndarray:
            y = np.exp(z)
            qy = q_mat @ y
            return (y[:, None] * q_mat * y[None, :]) + np.diag(y * qy)

        res = sopt.minimize(
            obj, z0, method="trust-ncg", jac=grad, hess=hess, options={"gtol": tol, "maxiter": 500}
        )
        if not res.success:
            raise RuntimeError(f"SciPy trust-ncg failed: {res.message}")
        y = np.exp(res.x)
        return y, y / np.sum(y)

    rows: list[BenchRow] = []
    for order_tag, q_in in (("C-order", q_c), ("F-order", q_f)):
        so_med, so_iqr, so_min, so_rss, res_so = _measure_ms(
            lambda q_=q_in: so.optim.solve_log_barrier_qp(q_, b, tol=tol),
            warmup=2,
            repeats=repeats,
        )
        or_med, or_iqr, or_min, or_rss, (y_sp, w_sp) = _measure_ms(
            lambda q_=q_in: run_scipy_log_barrier(q_),
            warmup=2,
            repeats=repeats,
        )
        if not res_so["converged"]:
            raise RuntimeError(f"StatOxide solve_log_barrier_qp ({order_tag}) did not converge")
        w_diff = float(np.max(np.abs(res_so["weights"] - w_sp)))
        y_diff = float(np.max(np.abs(res_so["y"] - y_sp)))
        rows.append(
            _ok_row(
                workload=f"optim.solve_log_barrier_qp (N={n}, {order_tag})",
                oracle_name="scipy.optimize.minimize(trust-ncg)",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=max(w_diff, y_diff),
                note=f"tol={tol:.0e}, iters={res_so['iterations']}; "
                f"max|Δw|={w_diff:.2e}, max|Δy|={y_diff:.2e}",
            )
        )
    return rows


# =============================================================================
# 3. CSCV Overfitting Test (`so.tsa.cscv_overfitting_test` vs vectorized NumPy)
# =============================================================================


def _numpy_cscv_direct_slice(
    scores: np.ndarray,
    *,
    n_blocks: int,
    ddof: int = 1,
    oos_threshold: float = 0.0,
) -> dict[str, Any]:
    """Independent vectorized NumPy direct-slice CSCV reference (no Chan block stats)."""
    t_len, n_models = scores.shape
    block_len = t_len // n_blocks
    half = n_blocks // 2
    m_half = half * block_len
    blocks = scores[: n_blocks * block_len].reshape(n_blocks, block_len, n_models)
    all_idx = set(range(n_blocks))

    pairs = [
        (j_set, tuple(sorted(all_idx - set(j_set))))
        for rest in itertools.combinations(range(1, n_blocks), half - 1)
        for j_set in ((0, *rest),)
    ]
    n_comb = 2 * len(pairs)
    logits = np.empty(n_comb, dtype=np.float64)
    is_win = np.empty(n_comb, dtype=np.float64)
    oos_win = np.empty(n_comb, dtype=np.float64)
    p_acc = 0.0
    loss_cnt = 0

    pos = 0
    for j_set, j_bar in pairs:
        sub_j = blocks[list(j_set)].reshape(m_half, n_models)
        sub_jb = blocks[list(j_bar)].reshape(m_half, n_models)
        r_j = sub_j.mean(axis=0) / sub_j.std(axis=0, ddof=ddof)
        r_jb = sub_jb.mean(axis=0) / sub_jb.std(axis=0, ddof=ddof)

        for r_is, r_oos in ((r_j, r_jb), (r_jb, r_j)):
            n_star = int(np.argmax(r_is))
            v_oos = float(r_oos[n_star])
            n_lt = int(np.sum(r_oos < v_oos))
            n_eq = int(np.sum(r_oos == v_oos))
            n_gt = int(np.sum(r_oos > v_oos))
            u = 2 * n_lt + n_eq + 1
            v = 2 * n_gt + n_eq + 1
            if u == v:
                lam = 0.0
                p_acc += 0.5
            elif u > v:
                lam = math.log(u / v)
            else:
                lam = -math.log(v / u)
                p_acc += 1.0
            loss_cnt += int(v_oos < oos_threshold)
            logits[pos] = lam
            is_win[pos] = float(r_is[n_star])
            oos_win[pos] = v_oos
            pos += 1

    dx = is_win - is_win.mean()
    dy = oos_win - oos_win.mean()
    slope = float(np.dot(dx, dy) / np.dot(dx, dx))
    return {
        "p_overfit": p_acc / n_comb,
        "logit_mean": float(logits.mean()),
        "degradation_slope": slope,
        "prob_oos_below_threshold": loss_cnt / n_comb,
        "logits": logits,
    }


def bench_cscv_overfitting_test(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    t_len, n_models, n_blocks = (500, 16, 10) if quick else (1020, 32, 12)
    repeats = 3 if quick else 7

    scores_c = np.ascontiguousarray(rng.standard_normal((t_len, n_models)), dtype=np.float64)
    scores_f = np.asfortranarray(scores_c)

    rows: list[BenchRow] = []
    for order_tag, mat in (("C-order", scores_c), ("F-order", scores_f)):
        so_med, so_iqr, so_min, so_rss, res_so = _measure_ms(
            lambda m_=mat: so.tsa.cscv_overfitting_test(
                m_, n_blocks=n_blocks, metric="studentized", ddof=1
            ),
            warmup=2,
            repeats=repeats,
        )
        or_med, or_iqr, or_min, or_rss, res_np = _measure_ms(
            lambda m_=mat: _numpy_cscv_direct_slice(m_, n_blocks=n_blocks, ddof=1),
            warmup=1,
            repeats=repeats,
        )
        diff = float(
            max(
                abs(float(res_so["p_overfit"]) - float(res_np["p_overfit"])),
                abs(float(res_so["logit_mean"]) - float(res_np["logit_mean"])),
                abs(float(res_so["degradation_slope"]) - float(res_np["degradation_slope"])),
                float(np.max(np.abs(res_so["logits"] - res_np["logits"]))),
            )
        )
        rows.append(
            _ok_row(
                workload=f"tsa.cscv_overfitting_test (T={t_len},N={n_models},S={n_blocks}, {order_tag})",
                oracle_name="numpy direct-slice CSCV (studentized)",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=diff,
                note=f"C={res_so['n_combinations']} splits, PBO={res_so['p_overfit']:.4f}; "
                "max(|ΔPBO|, |Δlogit|, |Δslope|)",
            )
        )
    return rows


# =============================================================================
# 4. Out-of-Sample R^2 (`so.stats.r2_oos` vs `sklearn.metrics.r2_score`)
# =============================================================================


def bench_r2_oos(rng: np.random.Generator, *, quick: bool) -> BenchRow:
    n = 25_000 if quick else 100_000
    repeats = 5 if quick else 9
    inner_iters = 5 if quick else 10
    workload = f"stats.r2_oos (N={n // 1000}k)"
    oracle_name = "sklearn.metrics.r2_score"
    try:
        from sklearn.metrics import r2_score
    except ImportError as exc:
        return _skip_row(workload, oracle_name, str(exc))

    y_true = np.ascontiguousarray(rng.standard_normal(n) * 3.0 + 1.5, dtype=np.float64)
    y_pred = np.ascontiguousarray(y_true + rng.standard_normal(n) * 0.7, dtype=np.float64)

    so_med, so_iqr, so_min, so_rss, r2_so = _measure_ms(
        lambda: so.stats.r2_oos(y_true, y_pred, zero_benchmark=False),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_iters,
    )
    or_med, or_iqr, or_min, or_rss, r2_sk = _measure_ms(
        lambda: float(r2_score(y_true, y_pred)),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_iters,
    )
    return _ok_row(
        workload=workload,
        oracle_name=oracle_name,
        so_stats=(so_med, so_iqr, so_min, so_rss),
        or_stats=(or_med, or_iqr, or_min, or_rss),
        max_abs_diff=abs(float(r2_so) - float(r2_sk)),
        note=f"R2={r2_so:.6f}, mean benchmark (inner={inner_iters})",
    )


# =============================================================================
# 5. Linear Algebra Primitives (`so.linalg` vs `scipy.linalg` / `numpy`)
# =============================================================================


def bench_linalg_primitives(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_mat = 200 if quick else 400
    n_lr, k_lr = (800, 8) if quick else (2000, 16)
    repeats = 5 if quick else 9
    rows: list[BenchRow] = []

    # 5a. sym_eig_participation_ratio (400x400, C-order & F-order) vs scipy.linalg.eigh
    raw = rng.standard_normal((n_mat, n_mat))
    sym_c = np.ascontiguousarray(0.5 * (raw + raw.T) / math.sqrt(n_mat) + 1.5 * np.eye(n_mat))
    sym_f = np.asfortranarray(sym_c)
    try:
        from scipy import linalg as sla
    except ImportError as exc:
        rows.append(
            _skip_row(
                f"linalg.sym_eig_participation_ratio ({n_mat}x{n_mat}, C-order)",
                "scipy.linalg.eigh(eigvals_only)",
                str(exc),
            )
        )
        rows.append(
            _skip_row(
                f"linalg.sym_eig_participation_ratio ({n_mat}x{n_mat}, F-order)",
                "scipy.linalg.eigh(eigvals_only)",
                str(exc),
            )
        )
    else:

        def scipy_pr(a: np.ndarray) -> float:
            vals = sla.eigh(a, eigvals_only=True)
            pos = vals[vals > 0.0]
            return float((np.sum(pos) ** 2) / np.sum(pos**2))

        for order_tag, mat in (("C-order", sym_c), ("F-order", sym_f)):
            so_med, so_iqr, so_min, so_rss, pr_so = _measure_ms(
                lambda m_=mat: so.linalg.sym_eig_participation_ratio(m_),
                warmup=2,
                repeats=repeats,
            )
            or_med, or_iqr, or_min, or_rss, pr_sp = _measure_ms(
                lambda m_=mat: scipy_pr(m_),
                warmup=2,
                repeats=repeats,
            )
            rows.append(
                _ok_row(
                    workload=f"linalg.sym_eig_participation_ratio ({n_mat}x{n_mat}, {order_tag})",
                    oracle_name=f"scipy.linalg.eigh(eigvals_only, {order_tag})",
                    so_stats=(so_med, so_iqr, so_min, so_rss),
                    or_stats=(or_med, or_iqr, or_min, or_rss),
                    max_abs_diff=abs(float(pr_so) - float(pr_sp)),
                    note=f"PR={pr_so:.4f}",
                )
            )

    # 5b. shrink_off_diagonal (400x400, C-order & F-order) vs NumPy
    shrinkage = 0.35

    def numpy_shrink(a: np.ndarray) -> np.ndarray:
        out = a * (1.0 - shrinkage)
        np.fill_diagonal(out, np.diag(a))
        return out

    inner_sh = 5 if quick else 10
    for order_tag, mat in (("C-order", sym_c), ("F-order", sym_f)):
        so_med, so_iqr, so_min, so_rss, sh_so = _measure_ms(
            lambda m_=mat: so.linalg.shrink_off_diagonal(m_, shrinkage),
            warmup=2,
            repeats=repeats,
            inner_iters=inner_sh,
        )
        or_med, or_iqr, or_min, or_rss, sh_np = _measure_ms(
            lambda m_=mat: numpy_shrink(m_),
            warmup=2,
            repeats=repeats,
            inner_iters=inner_sh,
        )
        rows.append(
            _ok_row(
                workload=f"linalg.shrink_off_diagonal ({n_mat}x{n_mat}, {order_tag})",
                oracle_name=f"numpy off-diag shrink ({order_tag})",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=float(np.max(np.abs(sh_so - sh_np))),
                note=f"shrinkage={shrinkage} (inner={inner_sh})",
            )
        )

    # 5c. low_rank_plus_diag_matvec & quad_form (vector diag, N=2000, K=16, C/F-order) vs NumPy
    b_lr_c = np.ascontiguousarray(rng.standard_normal((k_lr, n_lr)), dtype=np.float64)
    b_lr_f = np.asfortranarray(b_lr_c)
    diag_vec = rng.uniform(0.25, 4.0, size=n_lr).astype(np.float64)
    v_lr = rng.standard_normal(n_lr).astype(np.float64)
    alpha = 1.75
    inner_lr = 10 if quick else 25

    for order_tag, b_in in (("C-order", b_lr_c), ("F-order", b_lr_f)):
        so_med, so_iqr, so_min, so_rss, mv_so = _measure_ms(
            lambda b_=b_in: so.linalg.low_rank_plus_diag_matvec(alpha, b_, diag_vec, v_lr),
            warmup=2,
            repeats=repeats,
            inner_iters=inner_lr,
        )
        or_med, or_iqr, or_min, or_rss, mv_np = _measure_ms(
            lambda b_=b_in: alpha * (b_.T @ (b_ @ v_lr)) + diag_vec * v_lr,
            warmup=2,
            repeats=repeats,
            inner_iters=inner_lr,
        )
        rows.append(
            _ok_row(
                workload=f"linalg.low_rank_plus_diag_matvec (N={n_lr},K={k_lr}, {order_tag})",
                oracle_name=f"numpy factored O(NK) ({order_tag})",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=float(np.max(np.abs(mv_so - mv_np))),
                note=f"vector diag (inner={inner_lr})",
            )
        )

        so_med, so_iqr, so_min, so_rss, qf_so = _measure_ms(
            lambda b_=b_in: so.linalg.low_rank_plus_diag_quad_form(alpha, b_, diag_vec, v_lr),
            warmup=2,
            repeats=repeats,
            inner_iters=inner_lr,
        )

        def numpy_qf(b_: np.ndarray) -> float:
            bv = b_ @ v_lr
            return float(alpha * np.dot(bv, bv) + np.dot(v_lr * v_lr, diag_vec))

        or_med, or_iqr, or_min, or_rss, qf_np = _measure_ms(
            lambda b_=b_in: numpy_qf(b_),
            warmup=2,
            repeats=repeats,
            inner_iters=inner_lr,
        )
        rows.append(
            _ok_row(
                workload=f"linalg.low_rank_plus_diag_quad_form (N={n_lr},K={k_lr}, {order_tag})",
                oracle_name=f"numpy factored O(NK) ({order_tag})",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=abs(float(qf_so) - float(qf_np)),
                note=f"vector diag (inner={inner_lr})",
            )
        )

    return rows


# =============================================================================
# 6. PCA (`center=False/True, scale=True`) & OLS HAC (`small_sample_correction`)
# =============================================================================


def bench_pca_and_ols_hac(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n_pca, p_pca, k_pca = (2_000, 16, 8) if quick else (5_000, 32, 10)
    n_ols, p_ols, hac_lags = (4_000, 10, 8) if quick else (10_000, 10, 8)
    repeats = 3 if quick else 7
    rows: list[BenchRow] = []

    # 6a. multivar.fit_pca (5000x32): center=False, scale=True vs scipy.linalg.svd
    #     AND center=True, scale=True vs sklearn.decomposition.PCA
    x_pca_c = np.ascontiguousarray(
        rng.standard_normal((n_pca, p_pca)) + np.linspace(-3.0, 3.0, p_pca)[None, :],
        dtype=np.float64,
    )
    x_pca_f = np.asfortranarray(x_pca_c)

    try:
        from scipy import linalg as sla
    except ImportError as exc:
        rows.append(
            _skip_row(
                f"multivar.fit_pca ({n_pca}x{p_pca}, center=False,scale=True, C-order)",
                "scipy.linalg.svd (RMS-scaled)",
                str(exc),
            )
        )
    else:

        def scipy_uncentered_scaled_pca(x: np.ndarray) -> np.ndarray:
            rms = np.sqrt(np.sum(x * x, axis=0) / (x.shape[0] - 1))
            _, s, _ = sla.svd(x / rms, full_matrices=False)
            return s[:k_pca]

        for order_tag, mat in (("C-order", x_pca_c), ("F-order", x_pca_f)):
            so_med, so_iqr, so_min, so_rss, res_so = _measure_ms(
                lambda m_=mat: so.multivar.fit_pca(
                    m_, n_components=k_pca, center=False, scale=True
                ),
                warmup=1,
                repeats=repeats,
            )
            or_med, or_iqr, or_min, or_rss, s_sp = _measure_ms(
                lambda m_=mat: scipy_uncentered_scaled_pca(m_),
                warmup=1,
                repeats=repeats,
            )
            rows.append(
                _ok_row(
                    workload=(
                        f"multivar.fit_pca ({n_pca}x{p_pca}, center=False,scale=True, {order_tag})"
                    ),
                    oracle_name=f"scipy.linalg.svd (RMS-scaled, {order_tag})",
                    so_stats=(so_med, so_iqr, so_min, so_rss),
                    or_stats=(or_med, or_iqr, or_min, or_rss),
                    max_abs_diff=float(np.max(np.abs(res_so.singular_values - s_sp))),
                    note=f"k={k_pca}; max|Δsingular_values|",
                )
            )

    try:
        from sklearn.decomposition import PCA
    except ImportError as exc:
        rows.append(
            _skip_row(
                f"multivar.fit_pca ({n_pca}x{p_pca}, center=True,scale=True, C-order)",
                "sklearn.decomposition.PCA (ddof=1 scale)",
                str(exc),
            )
        )
    else:

        def sklearn_scaled_pca(x: np.ndarray) -> Any:
            sd = np.std(x, axis=0, ddof=1)
            return PCA(n_components=k_pca, svd_solver="full").fit(x / sd)

        for order_tag, mat in (("C-order", x_pca_c), ("F-order", x_pca_f)):
            so_med, so_iqr, so_min, so_rss, res_so = _measure_ms(
                lambda m_=mat: so.multivar.fit_pca(m_, n_components=k_pca, center=True, scale=True),
                warmup=1,
                repeats=repeats,
            )
            or_med, or_iqr, or_min, or_rss, sk_fit = _measure_ms(
                lambda m_=mat: sklearn_scaled_pca(m_),
                warmup=1,
                repeats=repeats,
            )
            diff_s = float(np.max(np.abs(res_so.singular_values - sk_fit.singular_values_)))
            diff_ev = float(np.max(np.abs(res_so.explained_variance - sk_fit.explained_variance_)))
            rows.append(
                _ok_row(
                    workload=(
                        f"multivar.fit_pca ({n_pca}x{p_pca}, center=True,scale=True, {order_tag})"
                    ),
                    oracle_name=f"sklearn.decomposition.PCA ({order_tag})",
                    so_stats=(so_med, so_iqr, so_min, so_rss),
                    or_stats=(or_med, or_iqr, or_min, or_rss),
                    max_abs_diff=max(diff_s, diff_ev),
                    note=f"k={k_pca}; max(|Δs|, |Δexpl_var|)",
                )
            )

    # 6b. reg.fit_ols(..., vcov_kind="hac", small_sample_correction=True) vs statsmodels
    x_ols_c = np.ascontiguousarray(
        np.column_stack([np.ones(n_ols), rng.standard_normal((n_ols, p_ols - 1))]),
        dtype=np.float64,
    )
    x_ols_f = np.asfortranarray(x_ols_c)
    beta = rng.standard_normal(p_ols)
    innov = rng.standard_normal(n_ols)
    eps = np.empty(n_ols, dtype=np.float64)
    prev = 0.0
    for t in range(n_ols):
        prev = 0.6 * prev + float(innov[t])
        eps[t] = prev
    y_ols = np.ascontiguousarray(x_ols_c @ beta + eps, dtype=np.float64)

    try:
        import statsmodels.api as sm
    except ImportError as exc:
        rows.append(
            _skip_row(
                f"reg.fit_ols ({n_ols // 1000}kx{p_ols}, HAC+SSC, C-order)",
                "statsmodels.OLS(HAC, use_correction=True)",
                str(exc),
            )
        )
    else:
        for order_tag, mat in (("C-order", x_ols_c), ("F-order", x_ols_f)):
            so_med, so_iqr, so_min, so_rss, res_so = _measure_ms(
                lambda m_=mat: so.reg.fit_ols(
                    m_,
                    y_ols,
                    vcov_kind="hac",
                    hac_lags=hac_lags,
                    hac_kernel="bartlett",
                    small_sample_correction=True,
                ),
                warmup=2,
                repeats=repeats,
            )
            or_med, or_iqr, or_min, or_rss, res_sm = _measure_ms(
                lambda m_=mat: sm.OLS(y_ols, m_).fit(
                    cov_type="HAC",
                    cov_kwds={"maxlags": hac_lags, "use_correction": True},
                    use_t=True,
                ),
                warmup=2,
                repeats=repeats,
            )
            vcov_diff = float(np.max(np.abs(res_so.vcov() - res_sm.cov_params())))
            se_diff = float(np.max(np.abs(res_so.std_errors - res_sm.bse)))
            rows.append(
                _ok_row(
                    workload=f"reg.fit_ols ({n_ols // 1000}kx{p_ols}, HAC+SSC, {order_tag})",
                    oracle_name=f"statsmodels.OLS(HAC, SSC=True, {order_tag})",
                    so_stats=(so_med, so_iqr, so_min, so_rss),
                    or_stats=(or_med, or_iqr, or_min, or_rss),
                    max_abs_diff=max(vcov_diff, se_diff),
                    note=f"lags={hac_lags}, bartlett; max|Δvcov|={vcov_diff:.2e}, max|Δse|={se_diff:.2e}",
                )
            )

    return rows


# =============================================================================
# 7. Multi-Model Publication Table (`so.etable` vs `statsmodels.summary_col`)
# =============================================================================


def bench_etable(rng: np.random.Generator, *, quick: bool) -> list[BenchRow]:
    n = 400 if quick else 1_000
    p_max = 10
    n_models = 6
    repeats = 5 if quick else 9
    inner_iters = 5 if quick else 20
    workload_console = f"etable ({n_models} OLS models, console)"
    workload_latex = f"etable ({n_models} OLS models, latex)"
    oracle_name = "statsmodels.iolib.summary2.summary_col"

    try:
        import statsmodels.api as sm
        from statsmodels.iolib.summary2 import summary_col
    except ImportError as exc:
        return [
            _skip_row(workload_console, oracle_name, str(exc)),
            _skip_row(workload_latex, oracle_name, str(exc)),
        ]

    x_full = rng.standard_normal((n, p_max))
    beta = np.linspace(1.5, -1.2, p_max)
    y = 0.75 + x_full @ beta + 0.5 * rng.standard_normal(n)

    so_models = []
    sm_models = []
    names = [f"({m + 1})" for m in range(n_models)]
    for m in range(n_models):
        k = 3 + m
        cols = ["(Intercept)", *(f"x{j + 1}" for j in range(k))]
        x_m = np.ascontiguousarray(np.column_stack([np.ones(n), x_full[:, :k]]), dtype=np.float64)
        so_models.append(so.reg.fit_ols(x_m, y, col_names=cols))
        sm_models.append(sm.OLS(y, x_m).fit())

    info_dict = {
        "Observations": lambda r: f"{int(r.nobs)}",
        "R2": lambda r: f"{r.rsquared:.4f}",
    }

    so_c_med, so_c_iqr, so_c_min, so_c_rss, out_so_c = _measure_ms(
        lambda: so.etable(
            so_models,
            names=names,
            title="Model Comparison",
            fmt="console",
            stars="econometrics",
            digits=4,
        ),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_iters,
    )
    or_c_med, or_c_iqr, or_c_min, or_c_rss, out_sm_c = _measure_ms(
        lambda: summary_col(
            sm_models,
            model_names=names,
            stars=True,
            float_format="%0.4f",
            info_dict=info_dict,
        ).as_text(),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_iters,
    )

    so_l_med, so_l_iqr, so_l_min, so_l_rss, out_so_l = _measure_ms(
        lambda: so.etable(
            so_models,
            names=names,
            title="Model Comparison",
            fmt="latex",
            stars="econometrics",
            digits=4,
        ),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_iters,
    )
    or_l_med, or_l_iqr, or_l_min, or_l_rss, out_sm_l = _measure_ms(
        lambda: summary_col(
            sm_models,
            model_names=names,
            stars=True,
            float_format="%0.4f",
            info_dict=info_dict,
        ).as_latex(),
        warmup=2,
        repeats=repeats,
        inner_iters=inner_iters,
    )

    # Verify numerical agreement of underlying coefficients & SEs rendered into both tables.
    max_diff = 0.0
    for m_so, m_sm in zip(so_models, sm_models, strict=True):
        max_diff = max(
            max_diff,
            float(np.max(np.abs(m_so.coefficients - m_sm.params))),
            float(np.max(np.abs(m_so.std_errors - m_sm.bse))),
        )
    if not out_so_c or not out_sm_c or "\\toprule" not in out_so_l or not out_sm_l:
        raise RuntimeError("etable benchmark produced empty or malformed table output")

    return [
        _ok_row(
            workload=workload_console,
            oracle_name=f"{oracle_name} (text)",
            so_stats=(so_c_med, so_c_iqr, so_c_min, so_c_rss),
            or_stats=(or_c_med, or_c_iqr, or_c_min, or_c_rss),
            max_abs_diff=max_diff,
            note=f"inner={inner_iters}; bytes so={len(out_so_c)} vs sm={len(out_sm_c)}",
        ),
        _ok_row(
            workload=workload_latex,
            oracle_name=f"{oracle_name} (latex)",
            so_stats=(so_l_med, so_l_iqr, so_l_min, so_l_rss),
            or_stats=(or_l_med, or_l_iqr, or_l_min, or_l_rss),
            max_abs_diff=max_diff,
            note=f"inner={inner_iters}; bytes so={len(out_so_l)} vs sm={len(out_sm_l)}",
        ),
    ]


def bench_a1c_weighted_mean_and_aft_formula(
    rng: np.random.Generator, *, quick: bool
) -> list[BenchRow]:
    """Mature-rival pairs for Wave A1c callables (`weighted_mean_estimate`, `fit_aft_formula`)."""
    rows: list[BenchRow] = []
    repeats = 3 if quick else 5

    # 1. `infer.weighted_mean_estimate` (Sampling HC0/CR0) vs `statsmodels.WLS` intercept-only
    n_wm = 2_000 if quick else 20_000
    n_cl = 40 if quick else 200
    w_wm_label = f"infer.weighted_mean_estimate Sampling HC0+CR0 (N={n_wm:,})"
    try:
        import statsmodels.api as sm
    except ImportError as exc:
        rows.append(_skip_row(w_wm_label, "statsmodels.WLS (HC0+cluster)", str(exc)))
    else:
        ids = np.arange(1, n_wm + 1, dtype=np.int64)
        clusters = (np.arange(n_wm, dtype=np.int64) % n_cl).astype(np.int64)
        y_wm = 2.5 + 0.3 * (clusters % 7) + rng.standard_normal(n_wm)
        w_wm = 0.5 + 2.0 * rng.uniform(size=n_wm)
        ones = np.ones((n_wm, 1), dtype=np.float64)
        samp = so.infer.sample_from_ids(ids, cluster_ids=clusters)

        def _run_so_wm() -> tuple[float, float, float]:
            est = so.infer.weighted_mean_estimate(samp, y_wm, weights=w_wm, weight_type="sampling")
            inf_hc0 = est.infer(vcov="hc0")
            inf_cr0 = est.infer(vcov="cr0")
            return float(est.value), float(inf_hc0.std_error), float(inf_cr0.std_error)

        def _run_sm_wm() -> tuple[float, float, float]:
            # statsmodels.WLS(cov_type="HC0") computes (X'WX)^-1 (X'W diag(e^2) W X) (X'WX)^-1
            # = sum_i (w_i / W1)^2 (y_i - mu_w)^2, exact Hájek Taylor variance.
            m = sm.WLS(y_wm, ones, weights=w_wm)
            r_hc0 = m.fit(cov_type="HC0")
            r_cr0 = m.fit(
                cov_type="cluster",
                cov_kwds={"groups": clusters, "use_correction": False},
            )
            return float(r_hc0.params[0]), float(r_hc0.bse[0]), float(r_cr0.bse[0])

        so_med, so_iqr, so_min, so_rss, (so_mu, so_hc0, so_cr0) = _measure_ms(
            _run_so_wm,
            warmup=1,
            repeats=repeats,
        )
        or_med, or_iqr, or_min, or_rss, (sm_mu, sm_hc0, sm_cr0) = _measure_ms(
            _run_sm_wm,
            warmup=1,
            repeats=repeats,
        )
        diff_wm = float(max(abs(so_mu - sm_mu), abs(so_hc0 - sm_hc0), abs(so_cr0 - sm_cr0)))
        rows.append(
            _ok_row(
                workload=w_wm_label,
                oracle_name="statsmodels.WLS (HC0+cluster)",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=diff_wm,
                note="max(|Δmean|, |ΔHC0|, |ΔCR0|)",
            )
        )

    # 2. `survival.fit_aft_formula` Weibull vs `lifelines.WeibullAFTFitter`
    n_aft = 1_500 if quick else 8_000
    w_aft_label = f"survival.fit_aft_formula Weibull (N={n_aft:,}, p=5)"
    try:
        import pandas as pd
        from lifelines import WeibullAFTFitter
    except ImportError as exc:
        rows.append(_skip_row(w_aft_label, "lifelines.WeibullAFTFitter", str(exc)))
    else:
        x_aft = rng.standard_normal((n_aft, 5))
        beta_aft = np.array([0.35, -0.25, 0.20, -0.15, 0.10])
        t_aft = np.exp(1.2 + x_aft @ beta_aft) * (rng.exponential(1.0, size=n_aft) ** 0.7)
        e_aft = (rng.uniform(size=n_aft) < 0.75).astype(np.float64)
        cols_aft = [f"x{j}" for j in range(5)]
        df_aft = pd.DataFrame(x_aft, columns=cols_aft)
        df_aft["T"] = t_aft
        df_aft["E"] = e_aft
        fml_aft = " + ".join(cols_aft)

        so_med, so_iqr, so_min, so_rss, r_so_aft = _measure_ms(
            lambda: so.survival.fit_aft_formula(
                fml_aft, df_aft, time_col="T", event_col="E", family="weibull"
            ),
            warmup=1,
            repeats=repeats,
        )
        or_med, or_iqr, or_min, or_rss, r_ll_aft = _measure_ms(
            lambda: WeibullAFTFitter().fit(df_aft, duration_col="T", event_col="E"),
            warmup=1,
            repeats=repeats,
        )
        ll_int = float(r_ll_aft.params_.loc[("lambda_", "Intercept")])
        ll_coef = np.array([float(r_ll_aft.params_.loc[("lambda_", c)]) for c in cols_aft])
        ll_scale = float(math.exp(-float(r_ll_aft.params_.loc[("rho_", "Intercept")])))
        diff_aft = float(
            max(
                abs(float(r_so_aft.intercept) - ll_int),
                float(np.max(np.abs(r_so_aft.coef - ll_coef))),
                abs(float(r_so_aft.scale) - ll_scale),
            )
        )
        rows.append(
            _ok_row(
                workload=w_aft_label,
                oracle_name="lifelines.WeibullAFTFitter",
                so_stats=(so_med, so_iqr, so_min, so_rss),
                or_stats=(or_med, or_iqr, or_min, or_rss),
                max_abs_diff=diff_aft,
                note="formula Weibull AFT MLE; max(|Δint|, |Δcoef|, |Δscale|)",
            )
        )

    return rows


def bench_a4a_walnuts_and_mclmc(
    rng: np.random.Generator, *, threads: int, quick: bool
) -> list[BenchRow]:
    """Mature-rival pairs for Wave A4a Bayesian samplers (`sample_walnuts`, `sample_mclmc`)."""
    rows: list[BenchRow] = []
    repeats = 2 if quick else 3

    # 1. `bayes.sample_walnuts` (10-D Neal's Funnel) vs `scipy.stats.norm` analytic marginal
    #    (paired head-to-head against `nutpie.sample` when available, else `scipy.stats.norm`)
    n_chains_w = 2 if quick else 4
    n_warmup_w = 150 if quick else 350
    n_draws_w = 150 if quick else 350
    w_walnuts = f"bayes.sample_walnuts Neal's Funnel 10-D ({n_chains_w}x({n_warmup_w}+{n_draws_w}))"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        rows.append(_skip_row(w_walnuts, "scipy.stats.norm / nutpie", str(exc)))
    else:
        mb_f = so.bayes.ModelBuilder()
        v_var = mb_f.normal("v", 0.0, 3.0)
        mb_f.normal_vec("x", 9, 0.0, (v_var * 0.5).exp())
        cm_f = mb_f.compile()

        so_med, so_iqr, so_min, so_rss, id_w = _measure_ms(
            lambda: so.bayes.sample_walnuts(
                cm_f,
                n_draws=n_draws_w,
                n_warmup=n_warmup_w,
                n_chains=n_chains_w,
                max_treedepth=8,
                max_halving_level=9,
                micro_energy_tol=0.5,
                mass_matrix="fisher_diag",
                compute_log_lik=False,
                seed=808,
            ),
            warmup=1,
            repeats=repeats,
        )
        v_flat = np.asarray(id_w.posterior()["v"], dtype=np.float64).ravel()
        n_div = int(id_w.sample_stats()["n_divergences"])
        v_ref = sp_stats.norm(loc=0.0, scale=3.0)

        try:
            import logging

            import nutpie
            import pymc as pm

            for logger_name in ("pymc", "pytensor", "nutpie", "arviz"):
                logging.getLogger(logger_name).setLevel(logging.ERROR)

            with pm.Model() as pm_funnel:
                pm_v = pm.Normal("v", mu=0.0, sigma=3.0)
                pm.Normal("x", mu=0.0, sigma=pm.math.exp(0.5 * pm_v), shape=9)
            compiled_np = nutpie.compile_pymc_model(pm_funnel)

            or_med, or_iqr, or_min, or_rss, trace_np = _measure_ms(
                lambda: nutpie.sample(
                    compiled_np,
                    draws=n_draws_w,
                    tune=n_warmup_w,
                    chains=n_chains_w,
                    cores=min(threads, n_chains_w),
                    seed=808,
                    progress_bar=False,
                ),
                warmup=0,
                repeats=repeats,
            )
            np_v = np.asarray(trace_np.posterior["v"].values, dtype=np.float64).ravel()
            err_so = max(
                abs(float(np.mean(v_flat)) - float(v_ref.mean())),
                abs(float(np.std(v_flat, ddof=1)) - float(v_ref.std())),
            )
            err_np = max(
                abs(float(np.mean(np_v)) - float(v_ref.mean())),
                abs(float(np.std(np_v, ddof=1)) - float(v_ref.std())),
            )
            rows.append(
                _ok_row(
                    workload=w_walnuts,
                    oracle_name="nutpie.sample + scipy.stats.norm(0, 3)",
                    so_stats=(so_med, so_iqr, so_min, so_rss),
                    or_stats=(or_med, or_iqr, or_min, or_rss),
                    max_abs_diff=err_so,
                    note=f"so_div={n_div}, err_vs_analytic so={err_so:.3f} vs nutpie={err_np:.3f}",
                )
            )
        except ImportError:
            total_draws = n_chains_w * n_draws_w
            or_med, or_iqr, or_min, or_rss, v_sp = _measure_ms(
                lambda: v_ref.rvs(size=total_draws, random_state=808),
                warmup=1,
                repeats=repeats,
            )
            err_so = max(
                abs(float(np.mean(v_flat)) - float(v_ref.mean())),
                abs(float(np.std(v_flat, ddof=1)) - float(v_ref.std())),
            )
            rows.append(
                _ok_row(
                    workload=w_walnuts,
                    oracle_name="scipy.stats.norm(0, 3) analytic",
                    so_stats=(so_med, so_iqr, so_min, so_rss),
                    or_stats=(or_med, or_iqr, or_min, or_rss),
                    max_abs_diff=err_so,
                    note=f"so_div={n_div}, n_sp={len(v_sp)}; max(|Δmean|, |Δsd|) vs N(0,3)",
                )
            )

    # 2. `bayes.sample_mclmc` (Anisotropic 16-D Gaussian) vs `scipy.stats.multivariate_normal`
    #    (paired head-to-head against `nutpie.sample` when available, else `scipy.stats`)
    dim_m = 16
    n_chains_m = 2 if quick else 4
    n_warmup_m = 400 if quick else 800
    n_draws_m = 600 if quick else 1_200
    w_mclmc = f"bayes.sample_mclmc Anisotropic {dim_m}-D Gaussian ({n_chains_m}x({n_warmup_m}+{n_draws_m}))"
    try:
        from scipy import stats as sp_stats
    except ImportError as exc:
        rows.append(_skip_row(w_mclmc, "scipy.stats.multivariate_normal / nutpie", str(exc)))
    else:
        mus_m = np.linspace(-1.5, 1.5, dim_m, dtype=np.float64)
        sds_m = np.geomspace(0.25, 4.0, dim_m, dtype=np.float64)
        mb_m = so.bayes.ModelBuilder()
        for j in range(dim_m):
            mb_m.normal(f"z{j}", float(mus_m[j]), float(sds_m[j]))
        cm_m = mb_m.compile()

        so_med, so_iqr, so_min, so_rss, id_m = _measure_ms(
            lambda: so.bayes.sample_mclmc(
                cm_m,
                n_draws=n_draws_m,
                n_warmup=n_warmup_m,
                n_chains=n_chains_m,
                compute_log_lik=False,
                seed=909,
            ),
            warmup=1,
            repeats=repeats,
        )
        m_arr = np.asarray(id_m.posterior_array(), dtype=np.float64)
        m_means = m_arr.mean(axis=(0, 1))
        m_sds = m_arr.std(axis=(0, 1), ddof=1)
        rel_err_m = float(
            max(
                np.max(np.abs(m_means - mus_m) / sds_m),
                np.max(np.abs(m_sds - sds_m) / sds_m),
            )
        )
        diag_m = id_m.mclmc_diagnostics()
        max_eevpd_obs = float(np.max(diag_m["eevpd"])) if diag_m is not None else float("nan")

        try:
            import logging

            import nutpie
            import pymc as pm

            for logger_name in ("pymc", "pytensor", "nutpie", "arviz"):
                logging.getLogger(logger_name).setLevel(logging.ERROR)

            with pm.Model() as pm_gauss:
                pm.Normal("z", mu=mus_m, sigma=sds_m, shape=dim_m)
            compiled_np_g = nutpie.compile_pymc_model(pm_gauss)

            or_med, or_iqr, or_min, or_rss, trace_np_g = _measure_ms(
                lambda: nutpie.sample(
                    compiled_np_g,
                    draws=n_draws_m,
                    tune=n_warmup_m,
                    chains=n_chains_m,
                    cores=min(threads, n_chains_m),
                    seed=909,
                    progress_bar=False,
                ),
                warmup=0,
                repeats=repeats,
            )
            np_arr = np.asarray(trace_np_g.posterior["z"].values, dtype=np.float64)
            np_rel_err = float(
                max(
                    np.max(np.abs(np_arr.mean(axis=(0, 1)) - mus_m) / sds_m),
                    np.max(np.abs(np_arr.std(axis=(0, 1), ddof=1) - sds_m) / sds_m),
                )
            )
            rows.append(
                _ok_row(
                    workload=w_mclmc,
                    oracle_name="nutpie.sample + scipy.stats analytic",
                    so_stats=(so_med, so_iqr, so_min, so_rss),
                    or_stats=(or_med, or_iqr, or_min, or_rss),
                    max_abs_diff=rel_err_m,
                    note=(
                        f"unadjusted=True, max_eevpd={max_eevpd_obs:.2e}; "
                        f"rel_err so={rel_err_m:.3f} vs nutpie={np_rel_err:.3f}"
                    ),
                )
            )
        except ImportError:
            mvn = sp_stats.multivariate_normal(mean=mus_m, cov=np.diag(sds_m**2))
            or_med, or_iqr, or_min, or_rss, _ = _measure_ms(
                lambda: mvn.rvs(size=n_chains_m * n_draws_m, random_state=909),
                warmup=1,
                repeats=repeats,
            )
            rows.append(
                _ok_row(
                    workload=w_mclmc,
                    oracle_name="scipy.stats.multivariate_normal analytic",
                    so_stats=(so_med, so_iqr, so_min, so_rss),
                    or_stats=(or_med, or_iqr, or_min, or_rss),
                    max_abs_diff=rel_err_m,
                    note=f"unadjusted=True, max_eevpd={max_eevpd_obs:.2e}; max rel moment err",
                )
            )

    _ = rng
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Layer-2 mature-rival paired benchmarks for v0.8.0 Stage 1B/1C Tier-A primitives."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run smaller workloads and fewer repeats for fast smoke verification.",
    )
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
    rng = np.random.default_rng(20261226)

    rows: list[BenchRow] = [
        *bench_woodbury_admm_qp(rng, quick=quick),
        *bench_log_barrier_qp(rng, quick=quick),
        *bench_cscv_overfitting_test(rng, quick=quick),
        bench_r2_oos(rng, quick=quick),
        *bench_linalg_primitives(rng, quick=quick),
        *bench_pca_and_ols_hac(rng, quick=quick),
        *bench_etable(rng, quick=quick),
        *bench_a1c_weighted_mean_and_aft_formula(rng, quick=quick),
        *bench_a4a_walnuts_and_mclmc(rng, threads=threads, quick=quick),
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
        "scikit_learn": _pkg_version("scikit-learn"),
        "statsmodels": _pkg_version("statsmodels"),
        "clarabel": _pkg_version("clarabel"),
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
    print(f"StatOxide v0.8.0 Stage 1B/1C Primitives Rival Benchmark Suite ({mode_str})")
    print(
        f"statoxide={meta['statoxide']} | scipy={meta['scipy']} | sklearn={meta['scikit_learn']} | "
        f"statsmodels={meta['statsmodels']} | clarabel={meta['clarabel']}"
    )
    t_env = meta["threads"]
    print(
        f"Threads: RAYON={t_env['RAYON_NUM_THREADS']} | OMP={t_env['OMP_NUM_THREADS']} | "
        f"OPENBLAS={t_env['OPENBLAS_NUM_THREADS']} | MKL={t_env['MKL_NUM_THREADS']}"
    )
    print()
    header = (
        f"| {'Workload':<64} | {'Oracle':<43} | {'StatOxide (ms)':>14} | "
        f"{'Oracle (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10} | Notes |"
    )
    sep = f"| {'-' * 64} | {'-' * 43} | {'-' * 14}:| {'-' * 11}:| {'-' * 8}:| {'-' * 10}:| ----- |"
    print(header)
    print(sep)
    for r in rows:
        so_s = f"{r.statoxide_ms:14.3f}" if r.statoxide_ms is not None else f"{'SKIPPED':>14}"
        or_s = f"{r.oracle_ms:11.3f}" if r.oracle_ms is not None else f"{'SKIPPED':>11}"
        sp_s = f"{r.speedup:7.2f}x" if r.speedup is not None else f"{'N/A':>8}"
        df_s = f"{r.max_abs_diff:10.2e}" if r.max_abs_diff is not None else f"{'N/A':>10}"
        print(
            f"| {r.workload:<64} | {r.oracle_name:<43} | {so_s} | {or_s} | {sp_s} | {df_s} | {r.note} |"
        )


if __name__ == "__main__":
    main()
