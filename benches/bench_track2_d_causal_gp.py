"""Layer-2 mature-rival paired benchmarks for StatOxide 0.9.0 Track 2 — Slice 2D
(Wave B4 `so-learners` Isotonic + `so-causal` DoubleML+/EconML+,
Wave C2 `so-bayes` Composable GP, and Wave C3 `so-causal` Discovery & `DoWhy.gcm`).

Pairs every Slice 2D workload head-to-head against mature external rivals on identical
data, matched hyperparameters, and symmetric pinned thread budgets:
  - `learners`: `fit_isotonic`, `fit_isotonic_calibrator` vs `sklearn.isotonic.IsotonicRegression`
  - `bayes`: `fit_exact_gp` / `exact_gp_lml_and_grad`, `fit_hsgp` / `hsgp_spectral_density` /
    `hsgp_rq_spectral_density_quad`, `fit_quasiseparable_gp1d` / `quasiseparable_gp1d_lml_and_grad`
    / `MarkovKernel1d`, `fit_sparse_gp` / `sparse_gp_objective_and_grad` vs
    `sklearn.gaussian_process.GaussianProcessRegressor` + `scipy.special`
  - `causal` (Wave B4): `process_propensity`, `fit_dml_lplr`, `fit_dml_plpr`, `fit_dml_pq`,
    `fit_dml_lpq`, `fit_dml_cvar`, `fit_dml_qte`, `fit_dml_apos`, `fit_dml_did_multi`,
    `fit_ortho_iv`, `fit_dynamic_dml`, `score_r_loss` vs `doubleml` (`0.11.5`) & `econml` (`0.17.1`)
  - `causal` (Wave C3): `ci_test`, `discover_pc`, `discover_fci`, `discover_ges`,
    `discover_direct_lingam`, `discover_dagma`, `varsortability`, `structural_hamming_distance`,
    `skeleton_f1`, `orientation_f1`, `StructuralCausalModel`, `attribute_anomalies`,
    `distribution_change_attribution`, `intrinsic_causal_influence` vs `causal-learn` & `dowhy.gcm`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track2_d_causal_gp.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track2_d_causal_gp.py --threads 4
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
    N_THREADS = _CLI_THREADS
else:
    _default_thr = int(os.environ.get("RAYON_NUM_THREADS", "4"))
    for _env_var in HARNESS.THREAD_ENV_VARS:
        os.environ.setdefault(_env_var, str(_default_thr))
    N_THREADS = _default_thr

import doubleml as dml
import networkx as nx
import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.FCI import fci as cl_fci
from causallearn.search.ConstraintBased.PC import pc as cl_pc
from causallearn.search.FCMBased import lingam as cl_lingam
from causallearn.search.ScoreBased.GES import ges as cl_ges
from causallearn.utils.KCI.KCI import KCI_CInd
from doubleml.did import DoubleMLDIDMulti
from dowhy import gcm
from econml.iv.dml import OrthoIV as EconOrthoIV
from econml.panel.dml import DynamicDML as EconDynamicDML
from econml.score import RScorer as EconRScorer
from scipy import special as sp_special
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as SkConstant
from sklearn.gaussian_process.kernels import Matern as SkMatern
from sklearn.isotonic import IsotonicRegression as SkIsotonic
from sklearn.linear_model import LogisticRegression, Ridge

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


# ---------------------------------------------------------------------------
# Wave B4: Isotonic Regression & Probability Calibration
# ---------------------------------------------------------------------------


def bench_isotonic(quick: bool) -> BenchRow:
    n = 10_000 if quick else 100_000
    rng = np.random.default_rng(2401)
    x = rng.uniform(-5.0, 5.0, size=n)
    y = np.tanh(x) + 0.5 * rng.normal(size=n)
    w = rng.uniform(0.5, 2.5, size=n)
    x_q = np.linspace(-5.0, 5.0, 200)
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_pred = _measure_ms(
        lambda: so.learners.fit_isotonic(x, y, direction="increasing", weights=w).predict(x_q),
        warmup=warmup,
        repeats=repeats,
    )
    sk_ms, sk_pred = _measure_ms(
        lambda: SkIsotonic(increasing=True, out_of_bounds="clip")
        .fit(x, y, sample_weight=w)
        .predict(x_q),
        warmup=warmup,
        repeats=repeats,
    )
    max_err = float(np.max(np.abs(so_pred - sk_pred)))
    return BenchRow(
        workload=f"learners.fit_isotonic(N={n})",
        oracle_name="sklearn.IsotonicRegression",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max_err,
        note="max_abs_diff=predict(x_q) parity",
    )


def bench_isotonic_calibrator(quick: bool) -> BenchRow:
    n = 10_000 if quick else 100_000
    rng = np.random.default_rng(24011)
    scores = rng.normal(size=n)
    probs_true = 1.0 / (1.0 + np.exp(-1.5 * scores))
    y = rng.binomial(1, probs_true).astype(np.float64)
    q = np.linspace(-3.0, 3.0, 100)
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_cal = _measure_ms(
        lambda: so.learners.fit_isotonic_calibrator(scores, y).calibrate_unclipped(q),
        warmup=warmup,
        repeats=repeats,
    )
    sk_ms, sk_cal = _measure_ms(
        lambda: SkIsotonic(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        .fit(scores, y)
        .predict(q),
        warmup=warmup,
        repeats=repeats,
    )
    max_err = float(np.max(np.abs(so_cal - sk_cal)))
    return BenchRow(
        workload=f"learners.fit_isotonic_calibrator(N={n})",
        oracle_name="sklearn.IsotonicRegression[0,1]",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max_err,
        note="max_abs_diff=calibrate_unclipped parity",
    )


# ---------------------------------------------------------------------------
# Wave C2: Composable Gaussian Processes (Exact, HSGP, 1D Markov, Sparse)
# ---------------------------------------------------------------------------


def bench_exact_gp(quick: bool) -> BenchRow:
    n = 120 if quick else 400
    rng = np.random.default_rng(2402)
    x = rng.uniform(-3.0, 3.0, size=(n, 2))
    y = np.sin(x[:, 0]) + 0.5 * np.cos(x[:, 1]) + 0.1 * rng.normal(size=n)
    x_q = rng.uniform(-3.0, 3.0, size=(50, 2))
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_k = so.bayes.GpKernel.matern52(1.0).scale(1.0)
    sk_k = SkConstant(1.0, (1e-4, 1e4)) * SkMatern(1.0, (1e-4, 1e4), nu=2.5)

    so_ms, so_fit = _measure_ms(
        lambda: so.bayes.fit_exact_gp(
            x,
            y,
            kernel=so_k,
            noise_variance=0.05,
            optimize_hyperparams=True,
            optimize_noise=False,
            max_iter=60,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sk_ms, sk_fit = _measure_ms(
        lambda: GaussianProcessRegressor(
            kernel=sk_k, alpha=0.05, n_restarts_optimizer=0, random_state=42
        ).fit(x, y),
        warmup=warmup,
        repeats=repeats,
    )
    lml_eval = so.bayes.exact_gp_lml_and_grad(x, y, so_fit.kernel, noise_variance=0.05)
    lml_diff = abs(
        float(lml_eval["log_marginal_likelihood"]) - float(sk_fit.log_marginal_likelihood_value_)
    )
    _ = so_fit.predict(x_q)
    return BenchRow(
        workload=f"bayes.fit_exact_gp(Matern52, N={n}, d=2)",
        oracle_name="sklearn.GaussianProcessRegressor",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=lml_diff,
        note="max_abs_diff=|LML_so - LML_sk|",
    )


def bench_hsgp(quick: bool) -> BenchRow:
    n = 300 if quick else 1_200
    rng = np.random.default_rng(24021)
    x = rng.uniform(-3.0, 3.0, size=(n, 1))
    y = np.sin(1.4 * x[:, 0]) + 0.2 * rng.normal(size=n)
    x_q = np.linspace(-2.5, 2.5, 40).reshape(-1, 1)
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_ms, so_fit = _measure_ms(
        lambda: so.bayes.fit_hsgp(
            x,
            y,
            kernel="matern52",
            n_basis=[24],
            boundary_factors=[1.5],
            noise_variance=0.04,
            optimize_hyperparams=True,
            optimize_noise=False,
            max_iter=60,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sk_k = SkConstant(1.0, (1e-4, 1e4)) * SkMatern(1.0, (1e-4, 1e4), nu=2.5)
    sk_ms, sk_fit = _measure_ms(
        lambda: GaussianProcessRegressor(
            kernel=sk_k, alpha=0.04, n_restarts_optimizer=0, random_state=42
        ).fit(x, y),
        warmup=warmup,
        repeats=repeats,
    )
    # Cross-check spectral density APIs against scipy closed form
    s_rbf = so.bayes.hsgp_spectral_density("rbf", [0.8], 1.5, [1.2])
    s_rq = so.bayes.hsgp_rq_spectral_density_quad([0.8], 1.5, [1.2], 2.0)
    s_rbf_ref = 1.5 * np.sqrt(2.0 * np.pi) * 1.2 * np.exp(-0.5 * (1.2 * 0.8) ** 2)
    assert np.isfinite(s_rq) and abs(s_rbf - s_rbf_ref) < 1e-12
    _ = sp_special.gamma(2.5)
    mean_diff = float(np.max(np.abs(so_fit.predict(x_q)["mean"] - sk_fit.predict(x_q))))
    return BenchRow(
        workload=f"bayes.fit_hsgp(Matern52, N={n}, M=24)",
        oracle_name="sklearn.GaussianProcessRegressor",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=mean_diff,
        note="max_abs_diff=posterior mean vs exact GP",
    )


def bench_quasiseparable_gp1d(quick: bool) -> BenchRow:
    n = 300 if quick else 1_200
    rng = np.random.default_rng(24022)
    t = np.sort(rng.uniform(-4.0, 4.0, size=n))
    y = np.sin(t) + 0.15 * rng.normal(size=n)
    t_q = np.linspace(-3.5, 3.5, 40)
    warmup, repeats = (1, 2) if quick else (1, 5)

    mk = so.bayes.MarkovKernel1d.matern52(1.0, 1.0)
    so_ms, so_fit = _measure_ms(
        lambda: so.bayes.fit_quasiseparable_gp1d(
            t,
            y,
            kernel=mk,
            noise_variance=0.0225,
            optimize_hyperparams=True,
            optimize_noise=False,
            max_iter=60,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sk_k = SkConstant(1.0, (1e-4, 1e4)) * SkMatern(1.0, (1e-4, 1e4), nu=2.5)
    sk_ms, sk_fit = _measure_ms(
        lambda: GaussianProcessRegressor(
            kernel=sk_k, alpha=0.0225, n_restarts_optimizer=0, random_state=42
        ).fit(t.reshape(-1, 1), y),
        warmup=warmup,
        repeats=repeats,
    )
    lml_q = so.bayes.quasiseparable_gp1d_lml_and_grad(t, y, so_fit.kernel, noise_variance=0.0225)
    mean_diff = float(
        np.max(np.abs(so_fit.predict(t_q)["mean"] - sk_fit.predict(t_q.reshape(-1, 1))))
    )
    assert np.isfinite(float(lml_q["log_marginal_likelihood"]))
    return BenchRow(
        workload=f"bayes.fit_quasiseparable_gp1d(Matern52, N={n})",
        oracle_name="sklearn.GaussianProcessRegressor",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=mean_diff,
        note="O(N) Markov SDE vs O(N^3) exact GP",
    )


def bench_sparse_gp(quick: bool) -> BenchRow:
    n = 300 if quick else 1_200
    m = 32 if quick else 64
    rng = np.random.default_rng(24023)
    x = rng.uniform(-3.0, 3.0, size=(n, 2))
    y = np.sin(x[:, 0]) + 0.4 * np.cos(x[:, 1]) + 0.15 * rng.normal(size=n)
    x_q = rng.uniform(-2.5, 2.5, size=(40, 2))
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_k = so.bayes.GpKernel.matern52(1.0).scale(1.0)
    so_ms, so_fit = _measure_ms(
        lambda: so.bayes.fit_sparse_gp(
            x,
            y,
            kernel=so_k,
            method="vfe",
            n_inducing=m,
            noise_variance=0.0225,
            optimize_hyperparams=True,
            optimize_noise=False,
            max_iter=50,
            seed=42,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    sk_k = SkConstant(1.0, (1e-4, 1e4)) * SkMatern(1.0, (1e-4, 1e4), nu=2.5)
    sk_ms, sk_fit = _measure_ms(
        lambda: GaussianProcessRegressor(
            kernel=sk_k, alpha=0.0225, n_restarts_optimizer=0, random_state=42
        ).fit(x, y),
        warmup=warmup,
        repeats=repeats,
    )
    obj_g = so.bayes.sparse_gp_objective_and_grad(
        x, so_fit.inducing_points, y, so_fit.kernel, noise_variance=0.0225, method="vfe"
    )
    assert np.isfinite(float(obj_g["objective"]))
    mean_diff = float(np.max(np.abs(so_fit.predict(x_q)["mean"] - sk_fit.predict(x_q))))
    return BenchRow(
        workload=f"bayes.fit_sparse_gp(VFE, N={n}, M={m}, d=2)",
        oracle_name="sklearn.GaussianProcessRegressor",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=mean_diff,
        note="O(NM^2) VFE vs O(N^3) exact GP",
    )


# ---------------------------------------------------------------------------
# Wave B4: Propensity Processing, DoubleML+ & EconML+
# ---------------------------------------------------------------------------


def bench_propensity(quick: bool) -> BenchRow:
    n = 10_000 if quick else 80_000
    rng = np.random.default_rng(24029)
    e_raw = np.clip(rng.beta(2.0, 2.0, size=n), 1e-4, 1.0 - 1e-4)
    d = rng.binomial(1, e_raw).astype(np.float64)
    warmup, repeats = (1, 3) if quick else (2, 7)

    so_ms, so_res = _measure_ms(
        lambda: so.causal.process_propensity(e_raw, d, calibration="isotonic", clip=0.01),
        warmup=warmup,
        repeats=repeats,
    )
    sk_ms, sk_cal = _measure_ms(
        lambda: np.clip(
            SkIsotonic(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
            .fit(e_raw, d)
            .predict(e_raw),
            0.01,
            0.99,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    max_err = float(np.max(np.abs(so_res.processed - sk_cal)))
    return BenchRow(
        workload=f"causal.process_propensity(isotonic, N={n})",
        oracle_name="sklearn.IsotonicRegression+clip",
        statoxide_ms=so_ms,
        oracle_ms=sk_ms,
        speedup=sk_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max_err,
        note="max_abs_diff=calibrated+clipped propensity",
    )


def bench_dml_apos(quick: bool) -> BenchRow:
    n = 1_500 if quick else 8_000
    p = 6 if quick else 10
    rng = np.random.default_rng(2403)
    x = rng.normal(size=(n, p))
    logits = np.column_stack([np.zeros(n), 0.4 * x[:, 0], -0.4 * x[:, 1]])
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    d = np.array([rng.choice(3, p=probs[i]) for i in range(n)], dtype=np.int64)
    y = (
        np.array([1.0, 2.5, 4.0])[d]
        + 0.7 * x[:, 0]
        - 0.5 * x[:, 1]
        + rng.normal(scale=0.6, size=n)
    )

    df = pd.DataFrame({f"x{j}": x[:, j] for j in range(p)})
    df["y"] = y
    df["d"] = d
    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=[f"x{j}" for j in range(p)])
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_ms, so_res = _measure_ms(
        lambda: so.causal.fit_dml_apos(
            y,
            d,
            x,
            levels=[0, 1, 2],
            ml_g="ridge",
            ml_m="logit",
            n_folds=3,
            normalize_ipw=True,
            seed=42,
        ),
        warmup=warmup,
        repeats=repeats,
    )
    dml_ms, dml_res = _measure_ms(
        lambda: dml.DoubleMLAPOS(
            dml_data,
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(max_iter=200),
            treatment_levels=[0, 1, 2],
            n_folds=3,
            normalize_ipw=True,
        ).fit(),
        warmup=warmup,
        repeats=repeats,
    )
    max_err = float(np.max(np.abs(so_res.coef - dml_res.coef)))
    return BenchRow(
        workload=f"causal.fit_dml_apos(K=3, N={n}, p={p})",
        oracle_name="doubleml.DoubleMLAPOS",
        statoxide_ms=so_ms,
        oracle_ms=dml_ms,
        speedup=dml_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max_err,
        note="max_abs_diff=max|APO_so - APO_dml|",
    )


def bench_dml_lplr_plpr(quick: bool) -> list[BenchRow]:
    rows: list[BenchRow] = []
    warmup, repeats = (1, 2) if quick else (1, 4)

    # 1) LPLR
    n = 1_000 if quick else 4_000
    p = 5
    rng = np.random.default_rng(24031)
    x = rng.normal(size=(n, p))
    d = 0.5 * x[:, 0] + rng.normal(size=n)
    prob = 1.0 / (1.0 + np.exp(-(0.8 * d + 0.4 * x[:, 0] - 0.3 * x[:, 1])))
    y = rng.binomial(1, prob).astype(np.float64)
    df = pd.DataFrame({f"x{j}": x[:, j] for j in range(p)})
    df["y"], df["d"] = y, d
    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=[f"x{j}" for j in range(p)])

    so_ms, so_lplr = _measure_ms(
        lambda: so.causal.fit_dml_lplr(y, d, x, n_folds=3, n_folds_inner=3, seed=42),
        warmup=warmup,
        repeats=repeats,
    )
    dml_ms, dml_lplr = _measure_ms(
        lambda: dml.DoubleMLLPLR(
            dml_data,
            ml_M=LogisticRegression(max_iter=200),
            ml_t=Ridge(alpha=1.0),
            ml_m=Ridge(alpha=1.0),
            ml_a=Ridge(alpha=1.0),
            n_folds=3,
            n_folds_inner=3,
        ).fit(),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload=f"causal.fit_dml_lplr(N={n}, p={p})",
            oracle_name="doubleml.DoubleMLLPLR",
            statoxide_ms=so_ms,
            oracle_ms=dml_ms,
            speedup=dml_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=abs(so_lplr.estimate - float(dml_lplr.coef[0])),
            note="max_abs_diff=|theta_so - theta_dml|",
        )
    )

    # 2) PLPR
    n_u = 250 if quick else 1_000
    t_per = 4
    rng_p = np.random.default_rng(24032)
    u_ids = np.repeat(np.arange(n_u, dtype=np.int64), t_per)
    t_ids = np.tile(np.arange(t_per, dtype=np.int64), n_u)
    fe = np.repeat(rng_p.normal(size=n_u), t_per)
    xp = rng_p.normal(size=(n_u * t_per, 3))
    dp = 0.4 * xp[:, 0] + rng_p.normal(size=n_u * t_per)
    yp = 1.5 * dp + 0.6 * xp[:, 0] + fe + rng_p.normal(scale=0.5, size=n_u * t_per)
    dfp = pd.DataFrame(
        {"id": u_ids, "t": t_ids, "y": yp, "d": dp, "x0": xp[:, 0], "x1": xp[:, 1], "x2": xp[:, 2]}
    )
    pdata = dml.DoubleMLPanelData(
        dfp, y_col="y", d_cols="d", id_col="id", t_col="t", x_cols=["x0", "x1", "x2"], static_panel=True
    )
    so_ms, so_plpr = _measure_ms(
        lambda: so.causal.fit_dml_plpr(
            yp, dp, xp, u_ids, t_ids, transform="fd_exact", n_folds=3, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )
    dml_ms, dml_plpr = _measure_ms(
        lambda: dml.DoubleMLPLPR(
            pdata, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), approach="fd_exact", n_folds=3
        ).fit(),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload=f"causal.fit_dml_plpr(U={n_u}, T={t_per})",
            oracle_name="doubleml.DoubleMLPLPR",
            statoxide_ms=so_ms,
            oracle_ms=dml_ms,
            speedup=dml_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=abs(so_plpr.estimate - float(dml_plpr.coef[0])),
            note="max_abs_diff=|theta_so - theta_dml|",
        )
    )
    return rows


def bench_dml_quantiles_and_did(quick: bool) -> list[BenchRow]:
    rows: list[BenchRow] = []
    warmup, repeats = (1, 2) if quick else (1, 4)

    # 1) PQ / LPQ / CVaR / QTE
    n = 1_200 if quick else 5_000
    rng = np.random.default_rng(24033)
    x = rng.normal(size=(n, 4))
    z = rng.binomial(1, 0.5, size=n).astype(np.float64)
    p_d = 1.0 / (1.0 + np.exp(-(1.2 * (z - 0.5) + 0.3 * x[:, 0])))
    d = rng.binomial(1, p_d).astype(np.float64)
    y = 2.0 * d + 0.5 * x[:, 0] + rng.normal(size=n)
    df = pd.DataFrame({f"x{j}": x[:, j] for j in range(4)})
    df["y"], df["d"], df["z"] = y, d, z
    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=[f"x{j}" for j in range(4)])
    dml_iv = dml.DoubleMLData(
        df, y_col="y", d_cols="d", z_cols="z", x_cols=[f"x{j}" for j in range(4)]
    )

    so_ms, so_q = _measure_ms(
        lambda: (
            so.causal.fit_dml_pq(y, d, x, quantile=0.5, treatment_level=1, n_folds=3, seed=42),
            so.causal.fit_dml_lpq(y, d, z, x, quantile=0.5, treatment_level=1, n_folds=3, seed=42),
            so.causal.fit_dml_cvar(y, d, x, quantile=0.5, treatment_level=1, n_folds=3, seed=42),
            so.causal.fit_dml_qte(y, d, x, quantiles=[0.25, 0.5, 0.75], n_folds=3, seed=42),
        ),
        warmup=warmup,
        repeats=repeats,
    )
    dml_ms, dml_q = _measure_ms(
        lambda: (
            dml.DoubleMLPQ(
                dml_data,
                ml_g=LogisticRegression(max_iter=200),
                ml_m=LogisticRegression(max_iter=200),
                quantile=0.5,
                treatment=1,
                n_folds=3,
            ).fit(),
            dml.DoubleMLLPQ(
                dml_iv,
                ml_g=LogisticRegression(max_iter=200),
                ml_m=LogisticRegression(max_iter=200),
                quantile=0.5,
                treatment=1,
                n_folds=3,
            ).fit(),
            dml.DoubleMLCVAR(
                dml_data,
                ml_g=Ridge(alpha=1.0),
                ml_m=LogisticRegression(max_iter=200),
                quantile=0.5,
                treatment=1,
                n_folds=3,
            ).fit(),
            dml.DoubleMLQTE(
                dml_data,
                ml_g=LogisticRegression(max_iter=200),
                ml_m=LogisticRegression(max_iter=200),
                quantiles=[0.25, 0.5, 0.75],
                n_folds=3,
            ).fit(),
        ),
        warmup=warmup,
        repeats=repeats,
    )
    qte_err = float(np.max(np.abs(so_q[3].coef - dml_q[3].coef)))
    rows.append(
        BenchRow(
            workload=f"causal.fit_dml_pq/lpq/cvar/qte(N={n})",
            oracle_name="doubleml.PQ+LPQ+CVAR+QTE",
            statoxide_ms=so_ms,
            oracle_ms=dml_ms,
            speedup=dml_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=qte_err,
            note="max_abs_diff=QTE vector diff",
        )
    )

    # 2) Staggered DiD Multi
    n_u = 300 if quick else 1_200
    rng_d = np.random.default_rng(24034)
    x_did = rng_d.normal(size=(n_u, 2))
    cohorts_arr = rng_d.choice([1, 2, 0], size=n_u, p=[0.35, 0.35, 0.30])
    cohorts_so: list[int | None] = [None if c == 0 else int(c) for c in cohorts_arr]
    y_mat = np.zeros((n_u, 3), dtype=np.float64)
    u_fe = rng_d.normal(scale=0.5, size=n_u)
    for t_idx in range(3):
        att = np.where((cohorts_arr > 0) & (t_idx >= cohorts_arr), 1.5, 0.0)
        y_mat[:, t_idx] = u_fe + 0.4 * t_idx + 0.5 * x_did[:, 0] + att + rng_d.normal(scale=0.4, size=n_u)
    long_rows = [
        {
            "id": i,
            "t": t_idx,
            "d": np.inf if cohorts_arr[i] == 0 else float(cohorts_arr[i]),
            "y": y_mat[i, t_idx],
            "x0": x_did[i, 0],
            "x1": x_did[i, 1],
        }
        for i in range(n_u)
        for t_idx in range(3)
    ]
    did_data = dml.DoubleMLPanelData(
        pd.DataFrame(long_rows), y_col="y", d_cols="d", id_col="id", t_col="t", x_cols=["x0", "x1"]
    )
    so_ms, so_did = _measure_ms(
        lambda: so.causal.fit_dml_did_multi(
            y_mat, [0, 1, 2], cohorts_so, x_did, n_folds=3, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )
    dml_ms, dml_did = _measure_ms(
        lambda: DoubleMLDIDMulti(
            did_data, ml_g=Ridge(alpha=1.0), ml_m=LogisticRegression(max_iter=200), n_folds=3
        ).fit(),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload=f"causal.fit_dml_did_multi(U={n_u}, T=3)",
            oracle_name="doubleml.DoubleMLDIDMulti",
            statoxide_ms=so_ms,
            oracle_ms=dml_ms,
            speedup=dml_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=abs(float(np.mean(so_did.coef)) - float(np.mean(dml_did.coef))),
            note="mean ATT(g,t) diff",
        )
    )
    return rows


def bench_econml_ext(quick: bool) -> list[BenchRow]:
    rows: list[BenchRow] = []
    warmup, repeats = (1, 2) if quick else (1, 4)

    # 1) OrthoIV
    n = 1_200 if quick else 5_000
    rng = np.random.default_rng(24035)
    x_het = rng.normal(size=(n, 2))
    w_ctrl = rng.normal(size=(n, 3))
    z = rng.normal(size=(n, 1))
    u = rng.normal(size=n)
    t = 0.8 * z[:, 0] + 0.3 * w_ctrl[:, 0] + 0.5 * u + rng.normal(scale=0.5, size=n)
    y = (1.5 + 0.8 * x_het[:, 0]) * t + 0.4 * w_ctrl[:, 0] + 0.5 * u + rng.normal(scale=0.5, size=n)

    so_ms, so_iv = _measure_ms(
        lambda: so.causal.fit_ortho_iv(y, t, z, x_het, w_ctrl=w_ctrl, n_folds=3, seed=42),
        warmup=warmup,
        repeats=repeats,
    )
    ec_ms, ec_iv = _measure_ms(
        lambda: EconOrthoIV(
            model_y_xw=Ridge(alpha=1.0),
            model_t_xw=Ridge(alpha=1.0),
            model_z_xw=Ridge(alpha=1.0),
            cv=3,
            random_state=42,
        ).fit(y, t, Z=z, X=x_het, W=w_ctrl),
        warmup=warmup,
        repeats=repeats,
    )
    eff_diff = float(np.max(np.abs(so_iv.effect(x_het[:20]).ravel() - ec_iv.effect(x_het[:20]).ravel())))
    rows.append(
        BenchRow(
            workload=f"causal.fit_ortho_iv(N={n})",
            oracle_name="econml.OrthoIV",
            statoxide_ms=so_ms,
            oracle_ms=ec_ms,
            speedup=ec_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=eff_diff,
            note="max|CATE_so - CATE_econml|",
        )
    )

    # 2) DynamicDML
    n_u = 400 if quick else 1_500
    rng_d = np.random.default_rng(24036)
    x0 = rng_d.normal(size=(n_u, 2))
    t0 = 0.4 * x0[:, 0] + rng_d.normal(size=n_u)
    x1 = 0.5 * x0 + 0.4 * t0[:, None] + rng_d.normal(size=(n_u, 2))
    t1 = 0.4 * x1[:, 0] + 0.3 * t0 + rng_d.normal(size=n_u)
    y_fin = 1.2 * t0 + 2.0 * t1 + 0.5 * x0[:, 0] + rng_d.normal(scale=0.5, size=n_u)
    groups = np.repeat(np.arange(n_u), 2)
    y_ec = np.repeat(y_fin, 2)
    t_ec = np.empty(2 * n_u)
    t_ec[0::2], t_ec[1::2] = t0, t1
    x_ec = np.empty((2 * n_u, 2))
    x_ec[0::2], x_ec[1::2] = x0, x1

    so_ms, so_dyn = _measure_ms(
        lambda: so.causal.fit_dynamic_dml(
            y_fin, [t0, t1], [x0, x1], fit_intercept=True, n_folds=3, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )
    ec_ms, ec_dyn = _measure_ms(
        lambda: EconDynamicDML(
            model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), cv=3, random_state=42
        ).fit(y_ec, t_ec, X=None, W=x_ec, groups=groups),
        warmup=warmup,
        repeats=repeats,
    )
    ec_eff = float(ec_dyn.effect(T0=np.zeros((1, 2)), T1=np.array([[1.0, 0.0]]))[0])
    so_eff = float(np.mean(so_dyn.period_effect(0, x0)))
    rows.append(
        BenchRow(
            workload=f"causal.fit_dynamic_dml(U={n_u}, T=2)",
            oracle_name="econml.DynamicDML",
            statoxide_ms=so_ms,
            oracle_ms=ec_ms,
            speedup=ec_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=abs(so_eff - ec_eff),
            note="period-0 ATE diff",
        )
    )

    # 3) RScorer
    tau_good = 1.5 + 0.8 * x_het[:, 0]
    tau_bad = np.zeros(n)

    class _ConstModel:
        def __init__(self, vals: np.ndarray) -> None:
            self._vals = vals

        def effect(self, _x: np.ndarray) -> np.ndarray:
            return self._vals

        def const_marginal_effect(self, x: np.ndarray) -> np.ndarray:
            return self.effect(x)

    so_ms, so_rs = _measure_ms(
        lambda: so.causal.score_r_loss(
            y, t, x_het, {"good": tau_good, "bad": tau_bad}, n_folds=3, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )

    def _run_econ_rscorer() -> Any:
        sc = EconRScorer(
            model_y=Ridge(alpha=1.0),
            model_t=Ridge(alpha=1.0),
            discrete_treatment=False,
            cv=3,
            random_state=42,
        )
        sc.fit(y, t, X=x_het)
        return sc.score(_ConstModel(tau_good)), sc.score(_ConstModel(tau_bad))

    ec_ms, ec_rs = _measure_ms(_run_econ_rscorer, warmup=warmup, repeats=repeats)
    rows.append(
        BenchRow(
            workload=f"causal.score_r_loss(N={n}, M=2)",
            oracle_name="econml.RScorer",
            statoxide_ms=so_ms,
            oracle_ms=ec_ms,
            speedup=ec_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=abs(float(so_rs.scores[0]) - float(ec_rs[0])),
            note="good-model R-score diff",
        )
    )
    return rows


# ---------------------------------------------------------------------------
# Wave C3: Causal Discovery & DoWhy.gcm
# ---------------------------------------------------------------------------


def bench_pc_discovery(quick: bool) -> BenchRow:
    n = 1_000 if quick else 5_000
    d = 8 if quick else 15
    rng = np.random.default_rng(2404)
    data = np.zeros((n, d), dtype=np.float64)
    data[:, 0] = rng.normal(size=n)
    for j in range(1, d):
        parent = max(0, j - 1)
        data[:, j] = 0.7 * data[:, parent] + rng.normal(scale=0.7, size=n)
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_ms, so_pc = _measure_ms(
        lambda: so.causal.discover_pc(data, ci_test="fisher_z", alpha=0.01),
        warmup=warmup,
        repeats=repeats,
    )
    cl_ms, cl_res = _measure_ms(
        lambda: cl_pc(data, alpha=0.01, indep_test="fisherz", stable=True, show_progress=False),
        warmup=warmup,
        repeats=repeats,
    )
    cl_skel = ((cl_res.G.graph != 0) | (cl_res.G.graph.T != 0)).astype(np.int64)
    f1 = so.causal.skeleton_f1(so_pc, cl_skel)
    _ = so.causal.structural_hamming_distance(so_pc, cl_skel)
    _ = so.causal.orientation_f1(so_pc, cl_skel)
    _ = so.causal.varsortability(data, so_pc)
    return BenchRow(
        workload=f"causal.discover_pc(FisherZ, d={d}, N={n})",
        oracle_name="causal-learn.pc(fisherz)",
        statoxide_ms=so_ms,
        oracle_ms=cl_ms,
        speedup=cl_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=max(0.0, 1.0 - f1),
        note="max_abs_diff=1-skeleton_f1",
    )


def bench_fci_ges_dagma_kci(quick: bool) -> list[BenchRow]:
    rows: list[BenchRow] = []
    warmup, repeats = (1, 2) if quick else (1, 4)

    n = 600 if quick else 2_000
    d = 5
    rng = np.random.default_rng(24041)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = 0.8 * x0 + 0.8 * x1 + rng.normal(size=n)
    x3 = 0.9 * x2 + rng.normal(size=n)
    x4 = 0.7 * x3 + rng.normal(size=n)
    data = np.column_stack([x0, x1, x2, x3, x4])
    truth = np.zeros((d, d), dtype=np.int64)
    truth[0, 2] = truth[1, 2] = truth[2, 3] = truth[3, 4] = 1

    # 1) FCI
    so_ms, so_fci = _measure_ms(
        lambda: so.causal.discover_fci(data, ci_test="fisher_z", alpha=0.01),
        warmup=warmup,
        repeats=repeats,
    )
    cl_ms, cl_fci_res = _measure_ms(
        lambda: cl_fci(data, independence_test_method="fisherz", alpha=0.01, verbose=False),
        warmup=warmup,
        repeats=repeats,
    )
    cl_g = cl_fci_res[0].graph
    cl_skel = ((cl_g != 0) | (cl_g.T != 0)).astype(np.int64)
    rows.append(
        BenchRow(
            workload=f"causal.discover_fci(FisherZ, d={d}, N={n})",
            oracle_name="causal-learn.fci(fisherz)",
            statoxide_ms=so_ms,
            oracle_ms=cl_ms,
            speedup=cl_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=max(0.0, 1.0 - so.causal.skeleton_f1(so_fci, cl_skel)),
            note="1-skeleton_f1",
        )
    )

    # 2) GES + DAGMA
    so_ms, (so_ges, so_dagma) = _measure_ms(
        lambda: (
            so.causal.discover_ges(data, score="bic"),
            so.causal.discover_dagma(data, lambda1=0.02, w_threshold=0.3),
        ),
        warmup=warmup,
        repeats=repeats,
    )
    cl_ms, cl_ges_res = _measure_ms(
        lambda: cl_ges(data, score_func="local_score_BIC"),
        warmup=warmup,
        repeats=repeats,
    )
    shd = so.causal.structural_hamming_distance(so_dagma, truth)
    _ = cl_ges_res["G"].graph
    rows.append(
        BenchRow(
            workload=f"causal.discover_ges+dagma(d={d}, N={n})",
            oracle_name="causal-learn.ges(BIC)",
            statoxide_ms=so_ms,
            oracle_ms=cl_ms,
            speedup=cl_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=float(shd) + max(0.0, 1.0 - so.causal.skeleton_f1(so_ges, truth)),
            note="DAGMA SHD + (1-GES_f1)",
        )
    )

    # 3) KCI conditional independence test
    n_kci = 120 if quick else 250
    xk = data[:n_kci, :3]
    so_ms, so_kci = _measure_ms(
        lambda: so.causal.ci_test(xk, 0, 1, cond=[2], test="kci"),
        warmup=warmup,
        repeats=repeats,
    )
    cl_ms, cl_kci = _measure_ms(
        lambda: KCI_CInd().compute_pvalue(xk[:, 0:1], xk[:, 1:2], xk[:, 2:3]),
        warmup=warmup,
        repeats=repeats,
    )
    rows.append(
        BenchRow(
            workload=f"causal.ci_test(kci, N={n_kci})",
            oracle_name="causal-learn.KCI_CInd",
            statoxide_ms=so_ms,
            oracle_ms=cl_ms,
            speedup=cl_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=abs(float(so_kci["p_value"]) - float(cl_kci[0])),
            note="|p_so - p_cl|",
        )
    )
    return rows


def bench_direct_lingam(quick: bool) -> BenchRow:
    n = 800 if quick else 3_000
    d = 6 if quick else 10
    rng = np.random.default_rng(2405)
    data = np.zeros((n, d), dtype=np.float64)
    data[:, 0] = rng.laplace(size=n)
    for j in range(1, d):
        data[:, j] = 0.75 * data[:, j - 1] + rng.laplace(scale=0.6, size=n)
    warmup, repeats = (1, 2) if quick else (1, 5)

    so_ms, so_dl = _measure_ms(
        lambda: so.causal.discover_direct_lingam(data, weight_threshold=0.1),
        warmup=warmup,
        repeats=repeats,
    )
    cl_ms, cl_dl = _measure_ms(
        lambda: cl_lingam.DirectLiNGAM().fit(data),
        warmup=warmup,
        repeats=repeats,
    )
    order_mismatch = 0.0 if so_dl.causal_order == list(cl_dl.causal_order_) else 1.0
    return BenchRow(
        workload=f"causal.discover_direct_lingam(d={d}, N={n})",
        oracle_name="causal-learn.DirectLiNGAM",
        statoxide_ms=so_ms,
        oracle_ms=cl_ms,
        speedup=cl_ms / so_ms if so_ms > 0 else None,
        max_abs_diff=order_mismatch,
        note="max_abs_diff=0 iff causal_order exact match",
    )


def bench_gcm_suite(quick: bool) -> list[BenchRow]:
    rows: list[BenchRow] = []
    n = 400 if quick else 1_500
    n_bg = 600 if quick else 2_000
    rng = np.random.default_rng(2406)
    x0 = rng.normal(size=n)
    x1 = 1.2 * x0 + rng.normal(scale=0.5, size=n)
    x2 = 1.5 * x1 - 0.4 * x0 + rng.normal(scale=0.5, size=n)
    y = 2.0 * x2 + 0.5 * x1 + rng.normal(scale=0.4, size=n)
    cols = ["X0", "X1", "X2", "Y"]
    data = np.column_stack([x0, x1, x2, y])
    anom_row = np.array([0.0, 0.0, 8.0, 16.0])

    # Shifted dataset for distribution change
    x0_new = rng.normal(size=n)
    x1_new = 1.2 * x0_new + 3.0 + rng.normal(scale=0.5, size=n)
    x2_new = 1.5 * x1_new - 0.4 * x0_new + rng.normal(scale=0.5, size=n)
    y_new = 2.0 * x2_new + 0.5 * x1_new + rng.normal(scale=0.4, size=n)
    data_new = np.column_stack([x0_new, x1_new, x2_new, y_new])

    edges = [("X0", "X1"), ("X1", "X2"), ("X0", "X2"), ("X2", "Y"), ("X1", "Y")]
    g = so.causal.CausalGraph(edges)
    so_scm = so.causal.StructuralCausalModel(g)
    so_scm.fit(data, cols)
    so_scm_new = so.causal.StructuralCausalModel(g)
    so_scm_new.fit(data_new, cols)

    df_gcm = pd.DataFrame(data, columns=cols)
    df_gcm_new = pd.DataFrame(data_new, columns=cols)
    df_anom = pd.DataFrame([anom_row], columns=cols)
    nx_g = nx.DiGraph(edges)
    dw_scm = gcm.InvertibleStructuralCausalModel(nx_g)
    dw_scm.set_causal_mechanism("X0", gcm.EmpiricalDistribution())
    for node in ("X1", "X2", "Y"):
        dw_scm.set_causal_mechanism(node, gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()))
    gcm.fit(dw_scm, df_gcm)
    warmup, repeats = (1, 2) if quick else (1, 4)

    # 1) Anomaly attribution
    so_ms, so_att = _measure_ms(
        lambda: so.causal.attribute_anomalies(
            so_scm, "Y", anom_row, cols, scorer="median_cdf_quantile", n_background=n_bg, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )
    dw_ms, dw_att = _measure_ms(
        lambda: gcm.attribute_anomalies(dw_scm, "Y", df_anom, num_distribution_samples=n_bg),
        warmup=warmup,
        repeats=repeats,
    )
    so_top = max(so_att.attributions, key=lambda k: so_att.attributions[k])
    dw_top = max(dw_att, key=lambda k: float(dw_att[k][0]))
    rows.append(
        BenchRow(
            workload=f"causal.attribute_anomalies(d=4, B={n_bg})",
            oracle_name="dowhy.gcm.attribute_anomalies",
            statoxide_ms=so_ms,
            oracle_ms=dw_ms,
            speedup=dw_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=0.0 if so_top == dw_top else 1.0,
            note=f"top_node so={so_top} vs dowhy={dw_top}",
        )
    )

    # 2) Distribution change attribution
    so_ms, so_dc = _measure_ms(
        lambda: so.causal.distribution_change_attribution(
            so_scm, so_scm_new, "Y", metric="mean_diff", n_samples=n_bg, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )
    dw_ms, dw_dc = _measure_ms(
        lambda: gcm.distribution_change(
            dw_scm, df_gcm, df_gcm_new, "Y", difference_estimation_func=lambda a, b: float(np.mean(b) - np.mean(a))
        ),
        warmup=warmup,
        repeats=repeats,
    )
    so_dc_top = max(so_dc.attributions, key=lambda k: abs(so_dc.attributions[k]))
    dw_dc_top = max(dw_dc, key=lambda k: abs(float(dw_dc[k])))
    rows.append(
        BenchRow(
            workload=f"causal.distribution_change_attribution(d=4, B={n_bg})",
            oracle_name="dowhy.gcm.distribution_change",
            statoxide_ms=so_ms,
            oracle_ms=dw_ms,
            speedup=dw_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=0.0 if so_dc_top == dw_dc_top else 1.0,
            note=f"top_node so={so_dc_top} vs dowhy={dw_dc_top}",
        )
    )

    # 3) Intrinsic causal influence
    so_ms, so_ici = _measure_ms(
        lambda: so.causal.intrinsic_causal_influence(
            so_scm, "Y", metric="variance", n_base=80 if quick else 200, n_rand=40 if quick else 100, seed=42
        ),
        warmup=warmup,
        repeats=repeats,
    )
    dw_ms, dw_ici = _measure_ms(
        lambda: gcm.intrinsic_causal_influence(dw_scm, "Y", num_samples_randomization=400),
        warmup=warmup,
        repeats=repeats,
    )
    so_sum = sum(so_ici.attributions.values())
    dw_sum = sum(float(v) for v in dw_ici.values())
    rows.append(
        BenchRow(
            workload="causal.intrinsic_causal_influence(d=4)",
            oracle_name="dowhy.gcm.intrinsic_causal_influence",
            statoxide_ms=so_ms,
            oracle_ms=dw_ms,
            speedup=dw_ms / so_ms if so_ms > 0 else None,
            max_abs_diff=abs(so_sum - dw_sum) / max(abs(dw_sum), 1.0),
            note="relative total-variance diff",
        )
    )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 2 Slice 2D Causal & GP rival benchmarks")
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

    suites: list[tuple[str, Callable[[bool], BenchRow | list[BenchRow]]]] = [
        ("isotonic", bench_isotonic),
        ("isotonic_calibrator", bench_isotonic_calibrator),
        ("exact_gp", bench_exact_gp),
        ("hsgp", bench_hsgp),
        ("quasiseparable_gp1d", bench_quasiseparable_gp1d),
        ("sparse_gp", bench_sparse_gp),
        ("propensity", bench_propensity),
        ("dml_apos", bench_dml_apos),
        ("dml_lplr_plpr", bench_dml_lplr_plpr),
        ("dml_quantiles_did", bench_dml_quantiles_and_did),
        ("econml_ext", bench_econml_ext),
        ("pc_discovery", bench_pc_discovery),
        ("fci_ges_dagma_kci", bench_fci_ges_dagma_kci),
        ("direct_lingam", bench_direct_lingam),
        ("gcm_suite", bench_gcm_suite),
    ]

    def _run_suites() -> list[BenchRow]:
        out: list[BenchRow] = []
        for name, fn in suites:
            if args.filter and args.filter.lower() not in name.lower():
                continue
            res = fn(args.quick)
            if isinstance(res, list):
                out.extend(res)
            else:
                out.append(res)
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
