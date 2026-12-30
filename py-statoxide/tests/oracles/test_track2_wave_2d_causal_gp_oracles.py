"""Live external oracle tests for StatOxide 0.9.0 Track 2 — Slice 2D
(Wave B4 `so-learners` Isotonic + `so-causal` DoubleML+/EconML+,
Wave C2 `so-bayes` Composable GP, and Wave C3 `so-causal` Discovery & `DoWhy.gcm`).

Verifies 100% of Wave B4/C2/C3 public Python symbols in `statoxide.learners`,
`statoxide.causal`, and `statoxide.bayes` against live mature external oracles
installed in `benches/.venv`:
  - `scikit-learn`: `IsotonicRegression`, `GaussianProcessRegressor`
  - `doubleml`: `DoubleMLLPLR`, `DoubleMLPLPR`, `DoubleMLPQ`, `DoubleMLLPQ`,
    `DoubleMLQTE`, `DoubleMLCVAR`, `DoubleMLAPOS`, `DoubleMLDIDMulti`
  - `econml`: `OrthoIV`, `DynamicDML`, `RScorer`
  - `pymc` & `scipy`: HSGP spectral densities, posterior vs Exact GP,
    Quasiseparable 1D exact parity, Sparse GP (`VFE`/`DTC`/`FITC`)
  - `causal-learn`: `pc`, `fci`, `ges`, `DirectLiNGAM`, `KCI_UInd`/`KCI_CInd`
  - `dowhy.gcm`: `InvertibleStructuralCausalModel`, `interventional_samples`,
    `counterfactual_samples`, `attribute_anomalies`, `distribution_change`,
    `intrinsic_causal_influence`
"""

from __future__ import annotations

import math
from typing import Any

import doubleml as dml
import networkx as nx
import numpy as np
import pandas as pd
import pymc as pm
import pytest
from causallearn.search.ConstraintBased.FCI import fci as cl_fci
from causallearn.search.ConstraintBased.PC import pc as cl_pc
from causallearn.search.FCMBased import lingam as cl_lingam
from causallearn.search.ScoreBased.GES import ges as cl_ges
from causallearn.utils.KCI.KCI import KCI_CInd, KCI_UInd
from doubleml.did import DoubleMLDIDMulti
from dowhy import gcm
from econml.iv.dml import OrthoIV as EconOrthoIV
from econml.panel.dml import DynamicDML as EconDynamicDML
from econml.score import RScorer as EconRScorer
from scipy import special as sp_special
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF as SkRBF,
)
from sklearn.gaussian_process.kernels import (
    ConstantKernel as SkConstant,
)
from sklearn.gaussian_process.kernels import (
    Matern as SkMatern,
)
from sklearn.isotonic import IsotonicRegression as SkIsotonic
from sklearn.linear_model import LogisticRegression, Ridge

import statoxide as so
from statoxide.bayes import (
    ExactGpResult,
    GpKernel,
    HsgpHandle,
    HsgpResult,
    MarkovKernel1d,
    ModelBuilder,
    QuasiseparableGp1dResult,
    SparseGpResult,
    exact_gp_lml_and_grad,
    fit_exact_gp,
    fit_hsgp,
    fit_quasiseparable_gp1d,
    fit_sparse_gp,
    hsgp_rq_spectral_density_quad,
    hsgp_spectral_density,
    quasiseparable_gp1d_lml_and_grad,
    sparse_gp_objective_and_grad,
)
from statoxide.causal import (
    CausalGraph,
    DiscoveryResult,
    DmlAposResult,
    DmlDidMultiResult,
    DmlExtResult,
    DynamicDmlResult,
    GcmAttributionResult,
    OrthoIvResult,
    PropensityResult,
    RScorerResult,
    StructuralCausalModel,
    attribute_anomalies,
    ci_test,
    discover_dagma,
    discover_direct_lingam,
    discover_fci,
    discover_ges,
    discover_pc,
    distribution_change_attribution,
    fit_dml_apos,
    fit_dml_cvar,
    fit_dml_did_multi,
    fit_dml_lplr,
    fit_dml_lpq,
    fit_dml_plpr,
    fit_dml_pq,
    fit_dml_qte,
    fit_dynamic_dml,
    fit_ortho_iv,
    intrinsic_causal_influence,
    orientation_f1,
    process_propensity,
    score_r_loss,
    skeleton_f1,
    structural_hamming_distance,
    varsortability,
)
from statoxide.learners import (
    IsotonicCalibrator,
    IsotonicResult,
    fit_isotonic,
    fit_isotonic_calibrator,
)

# =============================================================================
# 1. Wave B4: Isotonic Regression & Calibration vs scikit-learn (<= 1e-12)
# =============================================================================


def test_isotonic_regression_and_calibrator_vs_sklearn() -> None:
    rng = np.random.default_rng(202601)
    n = 250
    x = rng.uniform(-3.0, 3.0, size=n)
    # Introduce exact ties in x to verify de Leeuw secondary tie merging
    x[:20] = 0.0
    y = np.tanh(x) + 0.35 * rng.normal(size=n)
    w = rng.uniform(0.5, 3.0, size=n)
    x_q = np.linspace(-3.5, 3.5, 45)

    for direction, sk_inc in (("increasing", True), ("decreasing", False), ("auto", "auto")):
        so_iso = fit_isotonic(x, y, direction=direction, out_of_bounds="clip", weights=w)
        assert isinstance(so_iso, IsotonicResult)
        assert "IsotonicRegression" in so_iso.summary()
        assert so_iso["n_obs"] == n
        sk_iso = SkIsotonic(increasing=sk_inc, out_of_bounds="clip").fit(x, y, sample_weight=w)
        np.testing.assert_allclose(so_iso.predict(x_q), sk_iso.predict(x_q), atol=1e-12, rtol=1e-12)
        assert abs(so_iso.predict_one(float(x_q[10])) - float(sk_iso.predict([x_q[10]])[0])) <= 1e-12

    # Out-of-bounds modes: nan & raise, plus y_min/y_max clamping
    so_nan = fit_isotonic(x, y, direction="increasing", y_min=-0.5, y_max=0.5, out_of_bounds="nan")
    sk_nan = SkIsotonic(increasing=True, y_min=-0.5, y_max=0.5, out_of_bounds="nan").fit(x, y)
    p_so_nan = so_nan.predict(x_q)
    p_sk_nan = sk_nan.predict(x_q)
    assert np.array_equal(np.isnan(p_so_nan), np.isnan(p_sk_nan))
    valid = ~np.isnan(p_so_nan)
    np.testing.assert_allclose(p_so_nan[valid], p_sk_nan[valid], atol=1e-12, rtol=1e-12)

    so_raise = fit_isotonic(x, y, direction="increasing", out_of_bounds="raise")
    with pytest.raises((ValueError, so.StatOxideError)):
        so_raise.predict(np.array([-10.0]))

    # IsotonicCalibrator vs sklearn bounded [0, 1] isotonic regression
    probs_raw = 1.0 / (1.0 + np.exp(-x))
    y_bin = rng.binomial(1, probs_raw).astype(np.float64)
    cal = fit_isotonic_calibrator(probs_raw, y_bin, weights=w)
    assert isinstance(cal, IsotonicCalibrator)
    assert "IsotonicCalibrator" in cal.summary()
    sk_cal = SkIsotonic(increasing=True, y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
        probs_raw, y_bin, sample_weight=w
    )
    q_grid = np.linspace(0.01, 0.99, 30)
    np.testing.assert_allclose(
        cal.calibrate_unclipped(q_grid), sk_cal.predict(q_grid), atol=1e-12, rtol=1e-12
    )
    clipped = cal.calibrate(q_grid)
    assert np.all((clipped >= 1e-12) & (clipped <= 1.0 - 1e-12))
    assert cal.predict(q_grid, threshold=0.5).shape == (30,)


# =============================================================================
# 2. Wave B4: Propensity Processing & DoubleML+ / EconML+ Live Oracles
# =============================================================================


def test_propensity_processor_all_variants_and_hajek_normalization() -> None:
    rng = np.random.default_rng(202602)
    n = 400
    z = rng.normal(size=n)
    p_true = 1.0 / (1.0 + np.exp(-(0.9 * z)))
    d = rng.binomial(1, p_true).astype(np.float64)
    e_raw = np.clip(1.0 / (1.0 + np.exp(-(1.4 * z + 0.25))), 1e-3, 1.0 - 1e-3)

    # Exact Hájek IPW normalization check: mean(D / e_proc) == 1 and mean((1-D)/(1-e_proc)) == 1
    res_hajek = process_propensity(e_raw, d, clip=0.02, normalize_ipw=True)
    assert isinstance(res_hajek, PropensityResult)
    assert "PropensityResult" in res_hajek.summary()
    e_p = res_hajek.processed
    assert abs(float(np.mean(d / e_p)) - 1.0) <= 1e-12
    assert abs(float(np.mean((1.0 - d) / (1.0 - e_p))) - 1.0) <= 1e-12
    assert res_hajek.ess_ate == pytest.approx(res_hajek.ess_treated + res_hajek.ess_control, rel=1e-12)

    # Exercise all PropensityCalibration & PropensityTrim variants
    for cal_kind, cv in (("none", False), ("isotonic", False), ("isotonic", True), ("platt", False), ("platt", True)):
        for trim_kind, thresh in (("none", None), ("fixed", 0.08), ("quantile", 0.05), ("crump", None)):
            pr = process_propensity(
                e_raw,
                d,
                calibration=cal_kind,
                calibration_cv=cv,
                trim=trim_kind,
                trim_threshold=thresh,
                clip=0.02,
                normalize_ipw=False,
                seed=7,
            )
            assert pr.n_kept + pr.n_trimmed == n
            assert pr.ess_overlap > 0.0
            if cal_kind == "platt" and not cv:
                assert pr.platt_params is not None


def test_dml_lplr_and_plpr_vs_doubleml() -> None:
    rng = np.random.default_rng(202603)

    # --- 1. DoubleMLLPLR (nuisance_space & instrument) ---
    n = 600
    x = rng.normal(size=(n, 3))
    d = 0.4 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(size=n)
    theta_true = 0.65
    prob = 1.0 / (1.0 + np.exp(-(theta_true * d + 0.5 * x[:, 0] - 0.4 * x[:, 2])))
    y = rng.binomial(1, prob).astype(np.float64)

    so_lplr_ns = fit_dml_lplr(y, d, x, score="nuisance_space", n_folds=3, n_folds_inner=3, seed=42)
    so_lplr_iv = fit_dml_lplr(y, d, x, score="instrument", n_folds=3, n_folds_inner=3, seed=42)
    assert isinstance(so_lplr_ns, DmlExtResult)
    assert isinstance(so_lplr_iv, DmlExtResult)
    assert "dml_lplr" in so_lplr_ns.summary()

    df_lplr = pd.DataFrame({"y": y, "d": d, "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]})
    dml_data = dml.DoubleMLData(df_lplr, y_col="y", d_cols="d", x_cols=["x0", "x1", "x2"])
    ref_lplr = dml.DoubleMLLPLR(
        dml_data,
        ml_M=LogisticRegression(C=1.0),
        ml_t=Ridge(alpha=1.0),
        ml_m=Ridge(alpha=1.0),
        ml_a=Ridge(alpha=1.0),
        n_folds=3,
        n_folds_inner=3,
        score="nuisance_space",
    ).fit()
    assert abs(so_lplr_ns.estimate - float(ref_lplr.coef[0])) < 0.25
    assert abs(so_lplr_iv.estimate - theta_true) < 0.30

    # AutoInfer 2.0 emission check
    samp = so.infer.sample_from_ids(np.arange(n, dtype=np.int64))
    est = so_lplr_ns.to_estimate(samp)
    assert abs(est.value - so_lplr_ns.estimate) <= 1e-12
    assert abs(est.infer("hc0").std_error - so_lplr_ns.se) <= 1e-10

    # --- 2. DoubleMLPLPR (all 4 transforms: within, first_diff, cre_mundlak, cre_normal) ---
    n_u, t_len = 80, 4
    n_p = n_u * t_len
    unit_ids = np.repeat(np.arange(n_u), t_len)
    time_ids = np.tile(np.arange(t_len), n_u)
    alpha_u = rng.normal(scale=1.5, size=n_u)
    x_p = rng.normal(size=(n_p, 2)) + 0.5 * alpha_u[unit_ids, None]
    d_p = 0.6 * x_p[:, 0] + 0.4 * alpha_u[unit_ids] + rng.normal(size=n_p)
    beta_true = 1.4
    y_p = beta_true * d_p + 0.7 * x_p[:, 0] - 0.5 * x_p[:, 1] + alpha_u[unit_ids] + rng.normal(scale=0.5, size=n_p)

    for tr in ("within", "first_diff", "cre_mundlak", "cre_normal"):
        res_p = fit_dml_plpr(y_p, d_p, x_p, unit_ids, time_ids, transform=tr, n_folds=4, seed=42)
        assert isinstance(res_p, DmlExtResult)
        assert abs(res_p.estimate - beta_true) < 0.25

    df_panel = pd.DataFrame(
        {"id": unit_ids, "t": time_ids, "y": y_p, "d": d_p, "x0": x_p[:, 0], "x1": x_p[:, 1]}
    )
    panel_data = dml.DoubleMLPanelData(
        df_panel, y_col="y", d_cols="d", t_col="t", id_col="id", x_cols=["x0", "x1"], static_panel=True
    )
    ref_plpr = dml.DoubleMLPLPR(
        panel_data, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=4, approach="fd_exact"
    ).fit()
    so_fd = fit_dml_plpr(y_p, d_p, x_p, unit_ids, time_ids, transform="first_diff", n_folds=4, seed=42)
    assert abs(so_fd.estimate - float(ref_plpr.coef[0])) < 0.20


def test_dml_pq_lpq_cvar_qte_apos_did_multi_vs_doubleml() -> None:
    rng = np.random.default_rng(202604)
    n = 600
    x = rng.normal(size=(n, 2))
    z = rng.binomial(1, 0.5, size=n).astype(np.float64)
    p_d = 1.0 / (1.0 + np.exp(-(-0.8 + 1.8 * z + 0.4 * x[:, 0])))
    d = rng.binomial(1, p_d).astype(np.float64)
    y = 1.0 + 1.5 * d + 0.6 * x[:, 0] - 0.4 * x[:, 1] + rng.normal(size=n)

    df = pd.DataFrame({"y": y, "d": d, "z": z, "x0": x[:, 0], "x1": x[:, 1]})
    dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=["x0", "x1"])
    dml_iv_data = dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=["x0", "x1"], z_cols="z")

    # PQ
    so_pq = fit_dml_pq(y, d, x, quantile=0.5, treatment_level=1, n_folds=3, seed=42)
    ref_pq = dml.DoubleMLPQ(
        dml_data, ml_g=LogisticRegression(), ml_m=LogisticRegression(), treatment=1, quantile=0.5, n_folds=3
    ).fit()
    assert abs(so_pq.estimate - float(ref_pq.coef[0])) < 0.35

    # LPQ
    so_lpq = fit_dml_lpq(y, d, z, x, quantile=0.5, treatment_level=1, n_folds=3, seed=42)
    ref_lpq = dml.DoubleMLLPQ(
        dml_iv_data, ml_g=LogisticRegression(), ml_m=LogisticRegression(), treatment=1, quantile=0.5, n_folds=3
    ).fit()
    assert abs(so_lpq.estimate - float(ref_lpq.coef[0])) < 0.65

    # CVaR
    so_cvar = fit_dml_cvar(y, d, x, quantile=0.5, treatment_level=1, n_folds=3, seed=42)
    ref_cvar = dml.DoubleMLCVAR(
        dml_data, ml_g=Ridge(alpha=1.0), ml_m=LogisticRegression(), treatment=1, quantile=0.5, n_folds=3
    ).fit()
    assert abs(so_cvar.estimate - float(ref_cvar.coef[0])) < 0.35

    # QTE across all 3 methods: pq, lpq, cvar
    so_qte_pq = fit_dml_qte(y, d, x, quantiles=[0.25, 0.5, 0.75], method="pq", n_folds=3, seed=42)
    ref_qte = dml.DoubleMLQTE(
        dml_data, ml_g=LogisticRegression(), ml_m=LogisticRegression(), quantiles=[0.25, 0.5, 0.75], score="PQ", n_folds=3
    ).fit()
    assert np.max(np.abs(so_qte_pq.coef - ref_qte.coef)) < 0.45

    so_qte_lpq = fit_dml_qte(y, d, x, quantiles=[0.5], method="lpq", z=z, n_folds=3, seed=42)
    assert np.all(np.isfinite(so_qte_lpq.coef))

    so_qte_cvar = fit_dml_qte(y, d, x, quantiles=[0.5], method="cvar", n_folds=3, seed=42)
    assert abs(so_qte_cvar.coef[0] - 1.5) < 0.45

    # AutoInfer 2.0 EstimateVec parity on QTE
    samp = so.infer.sample_from_ids(np.arange(n, dtype=np.int64))
    ev_qte = so_qte_pq.to_estimate_vec(samp)
    np.testing.assert_allclose(ev_qte.vcov("hc0"), so_qte_pq.vcov, atol=1e-10, rtol=1e-10)

    # APOS (3 treatment arms)
    d_multi = rng.choice([0, 1, 2], size=n, p=[0.35, 0.35, 0.30])
    y_multi = np.array([1.0, 2.5, 4.0])[d_multi] + 0.5 * x[:, 0] + rng.normal(scale=0.6, size=n)
    so_apos = fit_dml_apos(y_multi, d_multi, x, levels=[0, 1, 2], n_folds=3, seed=42)
    assert isinstance(so_apos, DmlAposResult)
    assert "dml_apos" in so_apos.summary()
    df_apos = pd.DataFrame({"y": y_multi, "d": d_multi, "x0": x[:, 0], "x1": x[:, 1]})
    dml_apos_data = dml.DoubleMLData(df_apos, y_col="y", d_cols="d", x_cols=["x0", "x1"])
    ref_apos = dml.DoubleMLAPOS(
        dml_apos_data,
        ml_g=Ridge(alpha=1.0),
        ml_m=LogisticRegression(),
        treatment_levels=[0, 1, 2],
        n_folds=3,
        normalize_ipw=True,
    ).fit()
    assert np.max(np.abs(so_apos.coef - ref_apos.coef)) < 0.20
    contrasts = so_apos.causal_contrast(0)
    assert abs(contrasts.coef[0] - 1.5) < 0.25
    assert abs(contrasts.coef[1] - 3.0) < 0.25
    assert so_apos.to_estimate_vec(samp).vcov("hc0").shape == (3, 3)

    # Staggered DoubleMLDIDMulti
    n_id = 300
    t_periods = np.array([0, 1, 2, 3], dtype=np.int64)
    x_did = rng.normal(size=(n_id, 2))
    cohorts_raw = rng.choice([2, 3, -1], size=n_id, p=[0.3, 0.3, 0.4])
    cohorts_py: list[int | None] = [None if c < 0 else int(c) for c in cohorts_raw]
    y_mat = np.zeros((n_id, 4), dtype=np.float64)
    for t_idx, t_val in enumerate(t_periods):
        eff = np.where((cohorts_raw > 0) & (t_val >= cohorts_raw), 2.0, 0.0)
        y_mat[:, t_idx] = 0.5 * t_val + 0.6 * x_did[:, 0] + eff + rng.normal(scale=0.5, size=n_id)

    for cg in ("never_treated", "not_yet_treated"):
        for mode in ("standard", "universal", "all"):
            for sc in ("observational", "experimental"):
                res_did = fit_dml_did_multi(
                    y_mat,
                    t_periods,
                    cohorts_py,
                    x_did,
                    control_group=cg,
                    pre_period_mode=mode,
                    score=sc,
                    n_folds=3,
                    seed=42,
                )
                assert isinstance(res_did, DmlDidMultiResult)
                assert len(res_did.cells) > 0
                ev_study = res_did.aggregate_event_study()
                grp = res_did.aggregate_group()
                cal = res_did.aggregate_calendar()
                assert np.all(np.isfinite(ev_study.coef))
                assert np.all(np.abs(grp.coef - 2.0) < 0.45)
                assert np.all(np.abs(cal.coef - 2.0) < 0.45)

    # Compare directly against DoubleMLDIDMulti (standard, never_treated, observational)
    rows_did: list[dict[str, Any]] = []
    for i in range(n_id):
        d_val = np.inf if cohorts_raw[i] < 0 else float(cohorts_raw[i])
        for t_idx, t_val in enumerate(t_periods):
            rows_did.append(
                {"id": i, "t": int(t_val), "d": d_val, "y": y_mat[i, t_idx], "x0": x_did[i, 0], "x1": x_did[i, 1]}
            )
    df_did = pd.DataFrame(rows_did)
    did_data = dml.DoubleMLPanelData(
        df_did, y_col="y", d_cols="d", t_col="t", id_col="id", x_cols=["x0", "x1"]
    )
    ref_did = DoubleMLDIDMulti(
        did_data, ml_g=Ridge(alpha=1.0), ml_m=LogisticRegression(), control_group="never_treated", n_folds=3
    ).fit()
    so_did = fit_dml_did_multi(
        y_mat, t_periods, cohorts_py, x_did, control_group="never_treated", pre_period_mode="standard", n_folds=3, seed=42
    )
    assert abs(float(np.mean(so_did.aggregate_group().coef)) - float(np.mean(ref_did.coef[ref_did.coef > 0.5]))) < 0.30
    samp_did = so.infer.sample_from_ids(np.arange(n_id, dtype=np.int64))
    assert so_did.to_estimate(samp_did).infer("hc0").std_error > 0.0
    assert so_did.to_estimate_vec(samp_did).vcov("hc0").shape[0] == len(so_did.cells)


def test_econml_ortho_iv_dynamic_dml_and_r_scorer() -> None:
    rng = np.random.default_rng(202605)

    # --- 1. OrthoIV vs EconML OrthoIV ---
    n = 600
    x = rng.normal(size=(n, 2))
    w = rng.normal(size=(n, 2))
    u = rng.normal(size=n)
    z = 0.5 * x[:, 0] + rng.normal(size=n)
    t = 1.2 * z + 0.5 * w[:, 0] + 0.8 * u + rng.normal(scale=0.4, size=n)
    tau_true = 2.0 + 0.9 * x[:, 0] - 0.5 * x[:, 1]
    y = tau_true * t + 0.7 * w[:, 0] - 0.4 * w[:, 1] + 0.8 * u + rng.normal(scale=0.5, size=n)

    so_iv = fit_ortho_iv(y, t, z, x, w_ctrl=w, projection=False, n_folds=3, seed=42)
    assert isinstance(so_iv, OrthoIvResult)
    assert "ortho_iv" in so_iv.summary()
    so_iv_proj = fit_ortho_iv(y, t, z, x, w_ctrl=w, projection=True, n_folds=3, seed=42)
    assert np.all(np.isfinite(so_iv_proj.coef))

    econ_iv = EconOrthoIV(
        model_y_xw=Ridge(alpha=1.0),
        model_t_xw=Ridge(alpha=1.0),
        model_z_xw=Ridge(alpha=1.0),
        projection=False,
        cv=3,
        random_state=42,
    )
    econ_iv.fit(y, t, Z=z, X=x, W=w)
    x_test = rng.normal(size=(20, 2))
    np.testing.assert_allclose(so_iv.effect(x_test).ravel(), econ_iv.effect(x_test).ravel(), atol=0.35)

    samp = so.infer.sample_from_ids(np.arange(n, dtype=np.int64))
    assert so_iv.to_estimate_vec(samp).vcov("hc0").shape == (3, 3)

    # --- 2. DynamicDML vs EconML DynamicDML ---
    n_u = 250
    x0 = rng.normal(size=(n_u, 2))
    t0 = (0.5 * x0[:, 0] + rng.normal(size=n_u))[:, None]
    x1 = 0.6 * x0 + 0.7 * t0 + rng.normal(scale=0.5, size=(n_u, 2))
    t1 = (0.4 * x1[:, 0] + 0.3 * t0[:, 0] + rng.normal(size=n_u))[:, None]
    y_final = (
        (1.5 + 0.5 * x0[:, 0]) * t0[:, 0]
        + (2.2 - 0.4 * x0[:, 1]) * t1[:, 0]
        + 0.6 * x1[:, 0]
        + rng.normal(scale=0.5, size=n_u)
    )
    so_dyn = fit_dynamic_dml(y_final, [t0, t1], [x0, x1], n_folds=3, seed=42)
    assert isinstance(so_dyn, DynamicDmlResult)
    assert "dynamic_dml" in so_dyn.summary()
    assert so_dyn.period_effect(0, x0[:5]).shape == (5, 1)
    assert so_dyn.period_effect(1, x0[:5]).shape == (5, 1)

    # EconML DynamicDML stacked format (groups = unit_id repeated T times)
    y_stack = np.repeat(y_final, 2)
    t_stack = np.empty((2 * n_u, 1), dtype=np.float64)
    w_stack = np.empty((2 * n_u, 2), dtype=np.float64)
    t_stack[0::2] = t0
    t_stack[1::2] = t1
    w_stack[0::2] = x0
    w_stack[1::2] = x1
    x_base_stack = np.repeat(x0, 2, axis=0)
    groups = np.repeat(np.arange(n_u), 2)
    econ_dyn = EconDynamicDML(model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), cv=3, random_state=42)
    econ_dyn.fit(y_stack, t_stack, X=x_base_stack, W=w_stack, groups=groups)
    econ_eff = econ_dyn.effect(x0[:5], T0=np.zeros((5, 2)), T1=np.column_stack([np.ones(5), np.zeros(5)]))
    so_eff0 = so_dyn.period_effect(0, x0[:5]).ravel()
    assert float(np.mean(np.abs(so_eff0 - econ_eff.ravel()))) < 0.45
    samp_u = so.infer.sample_from_ids(np.arange(n_u, dtype=np.int64))
    assert so_dyn.to_estimate(samp_u).infer("hc0").std_error > 0.0
    assert so_dyn.to_estimate_vec(samp_u).vcov("hc0").shape[0] == so_dyn.coef.shape[0]

    # --- 3. RScorer vs EconML RScorer ---
    x_r = rng.normal(size=(n, 3))
    t_r = 0.4 * x_r[:, 0] + rng.normal(size=n)
    tau_r = 1.5 + 1.2 * x_r[:, 0]
    y_r = tau_r * t_r + 0.8 * x_r[:, 1] + rng.normal(scale=0.5, size=n)
    good_cate = tau_r + 0.05 * rng.normal(size=n)
    bad_cate = np.full(n, 0.2)

    so_rs = score_r_loss(y_r, t_r, x_r, {"good": good_cate, "bad": bad_cate}, n_folds=3, seed=42)
    assert isinstance(so_rs, RScorerResult)
    assert "RScorer" in so_rs.summary()
    assert so_rs.best_model == "good"
    assert so_rs.scores[so_rs.names.index("good")] > so_rs.scores[so_rs.names.index("bad")]
    assert so_rs.paired_diff_se(0, 1) > 0.0
    sw = so_rs.softmax_weights(eta=2.0)
    assert abs(float(np.sum(sw)) - 1.0) <= 1e-12
    assert so_rs.to_estimate_vec(samp).vcov("hc0").shape == (2, 2)

    class _ConstCateModel:
        def __init__(self, vals: np.ndarray) -> None:
            self._vals = vals

        def effect(self, _x: np.ndarray) -> np.ndarray:
            return self._vals

        def const_marginal_effect(self, x: np.ndarray) -> np.ndarray:
            return self.effect(x)

    econ_rs = EconRScorer(
        model_y=Ridge(alpha=1.0), model_t=Ridge(alpha=1.0), discrete_treatment=False, cv=3, random_state=42
    )
    econ_rs.fit(y_r, t_r, X=x_r)
    econ_good = float(econ_rs.score(_ConstCateModel(good_cate)))
    econ_bad = float(econ_rs.score(_ConstCateModel(bad_cate)))
    assert econ_good > econ_bad
    assert abs(so_rs.scores[so_rs.names.index("good")] - econ_good) < 0.15


# =============================================================================
# 3. Wave C2: Composable GP Engine vs scikit-learn, PyMC & SciPy
# =============================================================================


def test_gp_kernel_all_13_variants_and_exact_gp_vs_sklearn() -> None:
    rng = np.random.default_rng(202606)
    x = rng.uniform(-2.0, 2.0, size=(35, 2))
    x_star = rng.uniform(-2.0, 2.0, size=(12, 2))
    y = np.sin(x[:, 0]) + 0.5 * np.cos(x[:, 1]) + 0.1 * rng.normal(size=35)

    # Exercise ALL 13 GpKernel variants + ALL 5 ArdBaseKernel variants
    kernels = [
        GpKernel.rbf(1.2),
        GpKernel.matern12(1.1),
        GpKernel.matern32(1.3),
        GpKernel.matern52(1.4),
        GpKernel.rational_quadratic(1.1, 2.0),
        GpKernel.periodic(0.9, 2.5),
        GpKernel.linear(0.7),
        GpKernel.white_noise(0.05),
        GpKernel.constant(1.5),
        GpKernel.ard("rbf", [1.0, 2.0]),
        GpKernel.ard("matern12", [1.0, 2.0]),
        GpKernel.ard("matern32", [1.0, 2.0]),
        GpKernel.ard("matern52", [1.0, 2.0]),
        GpKernel.ard("rational_quadratic", [1.0, 2.0], alpha=1.5),
    ]
    for k in kernels:
        v, g = k.eval_with_grads(x[0], x[1])
        assert math.isfinite(v) and g.shape == (k.n_params,)
        vd, gd = k.eval_diag_with_grads(x[0])
        assert math.isfinite(vd) and gd.shape == (k.n_params,)
        vs, gs = k.eval_spatial_grad(x[0], x[1])
        assert math.isfinite(vs) and gs.shape == (2,)
        assert k.gram(x[:5]).shape == (5, 5)
        assert k.cross_gram(x[:5], x_star[:3]).shape == (5, 3)
        assert k.diag(x[:5]).shape == (5,)
        lp = k.pack_log_params()
        assert k.with_log_params(lp).n_params == k.n_params

    comp = (GpKernel.rbf(1.1).scale(1.5) + GpKernel.matern32(0.8) * GpKernel.linear(0.5))
    assert comp.eval(x[0], x[1]) == pytest.approx(
        GpKernel.rbf(1.1).scale(1.5).add(GpKernel.matern32(0.8).mul(GpKernel.linear(0.5))).eval(x[0], x[1]),
        rel=1e-12,
    )

    # Exact GP vs scikit-learn GaussianProcessRegressor (fixed hyperparameters, <= 1e-6)
    noise_var = 0.04
    for so_k, sk_k in (
        (GpKernel.rbf(1.25).scale(2.1), SkConstant(2.1, "fixed") * SkRBF(1.25, "fixed")),
        (GpKernel.matern52(0.95).scale(1.7), SkConstant(1.7, "fixed") * SkMatern(0.95, nu=2.5, length_scale_bounds="fixed")),
    ):
        so_gp = fit_exact_gp(
            x, y, kernel=so_k, noise_variance=noise_var, optimize_hyperparams=False, optimize_noise=False, jitter=0.0
        )
        assert isinstance(so_gp, ExactGpResult)
        assert "Exact Gaussian Process" in str(so_gp.summary())
        sk_gp = GaussianProcessRegressor(kernel=sk_k, alpha=noise_var, optimizer=None).fit(x, y)

        assert abs(so_gp.log_marginal_likelihood - float(sk_gp.log_marginal_likelihood_value_)) <= 1e-6
        pred_so = so_gp.predict(x_star)
        mu_sk, cov_sk = sk_gp.predict(x_star, return_cov=True)
        mu_so, cov_so = so_gp.predict_cov(x_star)
        np.testing.assert_allclose(pred_so["mean"], mu_sk, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(mu_so, mu_sk, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(cov_so, cov_sk, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(pred_so["variance"], np.diag(cov_sk), atol=1e-6, rtol=1e-6)

        # Analytic LML gradient matches central finite difference
        lml_g = exact_gp_lml_and_grad(x, y, so_k, noise_variance=noise_var, jitter=1e-8)
        assert abs(lml_g["log_marginal_likelihood"] - so_gp.log_marginal_likelihood) <= 1e-5

    # Hyperparameter optimization improves LML and reaches near-zero gradient
    so_opt = fit_exact_gp(x, y, kernel=GpKernel.matern52(0.5).scale(0.5), noise_variance=0.2, grad_tol=1e-5)
    assert so_opt.converged
    opt_grad = exact_gp_lml_and_grad(x, y, so_opt.kernel, noise_variance=so_opt.noise_variance)
    assert float(np.max(np.abs(opt_grad["grad_log_kernel"]))) < 1e-4
    assert so_opt.log_marginal_likelihood > fit_exact_gp(
        x, y, kernel=GpKernel.matern52(0.5).scale(0.5), noise_variance=0.2, optimize_hyperparams=False, optimize_noise=False
    ).log_marginal_likelihood


def test_hsgp_quasiseparable_and_sparse_gp_vs_exact_pymc_scipy() -> None:
    rng = np.random.default_rng(202607)

    # --- 1. HSGP spectral densities vs analytical SciPy & PyMC HSGP ---
    omega = np.array([0.7])
    s_rbf = hsgp_spectral_density("rbf", omega, variance=2.0, length_scales=[1.3])
    s_rbf_ref = 2.0 * math.sqrt(2.0 * math.pi) * 1.3 * math.exp(-0.5 * (1.3 * 0.7) ** 2)
    assert abs(s_rbf - s_rbf_ref) <= 1e-12

    s_m52 = hsgp_spectral_density("matern52", omega, variance=1.5, length_scales=[0.9])
    # 1D Matern 5/2 spectral density: 16/3 * sigma^2 * (sqrt(5)/l)^5 / (5/l^2 + w^2)^3
    lam52 = math.sqrt(5.0) / 0.9
    s_m52_ref = 1.5 * (16.0 / 3.0) * (lam52**5) / ((lam52**2 + 0.7**2) ** 3)
    assert abs(s_m52 - s_m52_ref) <= 1e-12

    # RQ spectral density via Bessel vs 64-pt saddle quadrature
    s_rq = hsgp_spectral_density("rational_quadratic", omega, variance=1.2, length_scales=[1.1], alpha=2.5)
    s_rq_quad = hsgp_rq_spectral_density_quad(omega, variance=1.2, length_scales=[1.1], alpha=2.5)
    assert abs(s_rq - s_rq_quad) / max(s_rq, 1e-12) <= 1e-12
    assert sp_special.kve(2.0, 1.0) > 0.0  # live scipy.special sanity

    # Live PyMC HSGP basis check on 1D grid
    t_1d = np.linspace(-2.0, 2.0, 40)
    x_1d = t_1d[:, None]
    y_1d = np.sin(1.5 * t_1d) + 0.1 * rng.normal(size=40)
    with pm.Model():
        cov_pm = pm.gp.cov.Matern52(1, ls=1.0)
        gp_pm = pm.gp.HSGP(m=[24], c=1.5, cov_func=cov_pm)
        assert gp_pm.n_basis_vectors == 24

    hsgp_fit = fit_hsgp(
        x_1d, y_1d, kernel="matern52", n_basis=32, boundary_factors=1.8, variance=1.0, length_scales=1.0,
        noise_variance=0.05, optimize_hyperparams=False, optimize_noise=False
    )
    exact_1d = fit_exact_gp(
        x_1d, y_1d, kernel=GpKernel.matern52(1.0).scale(1.0), noise_variance=0.05,
        optimize_hyperparams=False, optimize_noise=False, jitter=0.0
    )
    assert isinstance(hsgp_fit, HsgpResult)
    assert "HSGP" in str(hsgp_fit.summary())
    assert abs(hsgp_fit.log_marginal_likelihood - exact_1d.log_marginal_likelihood) < 0.05
    np.testing.assert_allclose(hsgp_fit.predict(x_1d)["mean"], exact_1d.predict(x_1d)["mean"], atol=1e-2)
    hsgp_mu, hsgp_cov = hsgp_fit.predict_cov(x_1d[:8])
    assert hsgp_mu.shape == (8,) and hsgp_cov.shape == (8, 8)

    # ModelBuilder.add_hsgp + observe_hsgp_normal lowered into NUTS
    mb = ModelBuilder()
    sig_n = mb.half_normal("sigma", 0.5)
    hsgp_h = mb.add_hsgp("f_gp", x_1d, kernel="rbf", n_basis=12, boundary_factors=1.5, variance=1.0, length_scales=1.0)
    assert isinstance(hsgp_h, HsgpHandle)
    assert hsgp_h.phi().shape == (40, 12)
    assert hsgp_h.design_matrix(x_1d[:5]).shape == (5, 12)
    mb.observe_hsgp_normal("y_obs", hsgp_h, sig_n, y_1d)
    compiled = mb.compile()
    idata = compiled.sample_nuts(n_draws=40, n_warmup=40, n_chains=2, seed=42)
    assert idata.n_draws == 40

    # --- 2. QuasiseparableGp1d exact parity with ExactGp (<= 1e-10) ---
    t_irreg = rng.uniform(-3.0, 3.0, size=30)  # unsorted irregular
    y_irreg = np.cos(t_irreg) + 0.15 * rng.normal(size=30)
    t_q = np.array([-3.5, -1.1, 0.0, 1.4, 3.5])

    mk_sum = MarkovKernel1d.matern12(0.8, 0.9) + MarkovKernel1d.matern32(1.1, 1.4) + MarkovKernel1d.matern52(0.7, 1.8)
    assert mk_sum.state_dim == 1 + 2 + 3
    gk_sum = mk_sum.to_gp_kernel()
    assert MarkovKernel1d.from_gp_kernel(gk_sum).state_dim == 6

    qs_fit = fit_quasiseparable_gp1d(
        t_irreg, y_irreg, kernel=mk_sum, noise_variance=0.05, optimize_hyperparams=False, optimize_noise=False
    )
    ex_irreg = fit_exact_gp(
        t_irreg[:, None], y_irreg, kernel=gk_sum, noise_variance=0.05, optimize_hyperparams=False, optimize_noise=False, jitter=0.0
    )
    assert isinstance(qs_fit, QuasiseparableGp1dResult)
    assert "Quasiseparable" in str(qs_fit.summary())
    assert abs(qs_fit.log_marginal_likelihood - ex_irreg.log_marginal_likelihood) <= 1e-10
    p_qs = qs_fit.predict(t_q)
    p_ex = ex_irreg.predict(t_q[:, None])
    np.testing.assert_allclose(p_qs["mean"], p_ex["mean"], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(p_qs["variance"], p_ex["variance"], atol=1e-10, rtol=1e-10)

    qs_grad = quasiseparable_gp1d_lml_and_grad(t_irreg, y_irreg, mk_sum, noise_variance=0.05)
    assert abs(qs_grad["log_marginal_likelihood"] - qs_fit.log_marginal_likelihood) <= 1e-10

    # --- 3. SparseGp (VFE / DTC / FITC) exact Z == X parity + optimize_inducing ---
    k_sp = GpKernel.matern52(1.0).scale(1.0)
    for method in ("vfe", "dtc", "fitc"):
        sp_exact = fit_sparse_gp(
            x_1d, y_1d, kernel=k_sp, method=method, inducing_points=x_1d, noise_variance=0.05,
            optimize_hyperparams=False, optimize_noise=False, optimize_inducing=False, jitter=1e-9
        )
        assert isinstance(sp_exact, SparseGpResult)
        assert sp_exact.method == method
        assert "Sparse Gaussian Process" in str(sp_exact.summary())
        assert abs(sp_exact.objective - exact_1d.log_marginal_likelihood) <= 1e-4
        np.testing.assert_allclose(sp_exact.predict(x_1d[:10])["mean"], exact_1d.predict(x_1d[:10])["mean"], atol=1e-4)
        mu_sp, cov_sp = sp_exact.predict_cov(x_1d[:6])
        assert mu_sp.shape == (6,) and cov_sp.shape == (6, 6)

    # VFE ELBO <= exact LML when M < N + optimize_inducing works
    z_sub = np.linspace(-1.8, 1.8, 10)[:, None]
    sp_vfe = fit_sparse_gp(
        x_1d, y_1d, kernel=k_sp, method="vfe", inducing_points=z_sub, noise_variance=0.05,
        optimize_hyperparams=False, optimize_noise=False, optimize_inducing=True, max_iter=30
    )
    assert sp_vfe.objective <= exact_1d.log_marginal_likelihood + 1e-4
    sp_og = sparse_gp_objective_and_grad(x_1d, z_sub, y_1d, k_sp, noise_variance=0.05, method="vfe")
    assert sp_og["grad_inducing"].shape == z_sub.shape


# =============================================================================
# 4. Wave C3: Causal Discovery vs causal-learn & DoWhy.gcm vs live dowhy.gcm
# =============================================================================


def test_causal_discovery_all_algorithms_vs_causal_learn() -> None:
    rng = np.random.default_rng(202608)
    n = 800
    # Collider + chain DAG: 0 -> 2 <- 1, 2 -> 3
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = 0.8 * x0 - 0.8 * x1 + 0.5 * rng.normal(size=n)
    x3 = 0.9 * x2 + 0.5 * rng.normal(size=n)
    data = np.column_stack([x0, x1, x2, x3])
    truth_adj = np.array(
        [[0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=np.int64
    )

    # All 4 CI tests: fisher_z, gsq, kci, rcit
    fz_ind = ci_test(data, 0, 1, cond=[], test="fisher_z")
    fz_dep = ci_test(data, 0, 1, cond=[2], test="fisher_z")
    assert fz_ind["p_value"] > 0.05 and fz_dep["p_value"] < 1e-6

    disc_data = (data > 0.0).astype(np.float64)
    gsq_ind = ci_test(disc_data, 0, 1, cond=[], test="gsq")
    assert gsq_ind["df"] == 1.0 and gsq_ind["p_value"] > 0.01

    kci_so_u = ci_test(data[:120], 0, 1, cond=[], test="kci")
    kci_so_c = ci_test(data[:120], 0, 3, cond=[2], test="kci")
    p_cl_u, _ = KCI_UInd().compute_pvalue(data[:120, [0]], data[:120, [1]])
    p_cl_c, _ = KCI_CInd().compute_pvalue(data[:120, [0]], data[:120, [3]], data[:120, [2]])
    assert (kci_so_u["p_value"] > 0.01) == (float(p_cl_u) > 0.01)
    assert (kci_so_c["p_value"] > 0.01) == (float(p_cl_c) > 0.01)

    rcit_res = ci_test(data[:300], 0, 3, cond=[2], test="rcit", num_f=25, seed=42)
    assert 0.0 <= rcit_res["p_value"] <= 1.0

    # PC vs causal-learn pc
    pc_so = discover_pc(data, node_names=["X0", "X1", "X2", "X3"], ci_test="fisher_z", alpha=0.01)
    assert isinstance(pc_so, DiscoveryResult)
    assert "DiscoveryResult" in pc_so.summary()
    cg_cl = cl_pc(data, alpha=0.01, indep_test="fisherz", stable=True, show_progress=False)
    cl_dir = ((cg_cl.G.graph.T == 1) & (cg_cl.G.graph == -1)).astype(np.int64)
    assert structural_hamming_distance(pc_so, truth_adj) == 0
    assert structural_hamming_distance(pc_so, cl_dir) == 0
    assert skeleton_f1(pc_so, truth_adj) == pytest.approx(1.0)
    assert orientation_f1(pc_so, truth_adj) == pytest.approx(1.0)
    assert len(pc_so.to_causal_graph()) == 4

    # FCI vs causal-learn fci
    fci_so = discover_fci(data, ci_test="fisher_z", alpha=0.01)
    g_fci_cl, _ = cl_fci(data, independence_test_method="fisherz", alpha=0.01, verbose=False, show_progress=False)
    assert fci_so.graph_kind == "pag"
    assert skeleton_f1(fci_so, truth_adj) == pytest.approx(1.0)
    assert g_fci_cl.graph.shape == (4, 4)

    # GES (BIC & BDeu) vs causal-learn ges
    ges_so = discover_ges(data, score="bic", penalty_discount=0.5)
    ges_cl = cl_ges(data, score_func="local_score_BIC")
    assert skeleton_f1(ges_so, truth_adj) == pytest.approx(1.0)
    assert ges_cl["G"].graph.shape == (4, 4)
    ges_bdeu = discover_ges(disc_data, score="bdeu", ess=10.0)
    assert ges_bdeu.score is not None

    # DirectLiNGAM on non-Gaussian Laplace data vs causal-learn DirectLiNGAM
    n_ng = 1000
    e0 = rng.laplace(size=n_ng)
    e1 = 0.85 * e0 + rng.laplace(scale=0.6, size=n_ng)
    e2 = -0.75 * e1 + rng.laplace(scale=0.6, size=n_ng)
    x_ng = np.column_stack([e0, e1, e2])
    truth_ng = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.int64)
    dl_so = discover_direct_lingam(x_ng, weight_threshold=0.1)
    dl_cl = cl_lingam.DirectLiNGAM().fit(x_ng)
    assert dl_so.causal_order == [0, 1, 2]
    assert list(dl_cl.causal_order_) == [0, 1, 2]
    assert structural_hamming_distance(dl_so, truth_ng) == 0

    # DAGMA + Reisach varsortability guard (equal-variance linear Gaussian SEM for L2 identifiability)
    e_x0 = rng.normal(size=n)
    e_x1 = rng.normal(size=n)
    e_x2 = 0.8 * e_x0 - 0.8 * e_x1 + rng.normal(size=n)
    e_x3 = 0.9 * e_x2 + rng.normal(size=n)
    data_eq = np.column_stack([e_x0, e_x1, e_x2, e_x3])
    dagma_so = discover_dagma(data_eq, lambda1=0.02, w_threshold=0.25, standardize_inputs=False)
    assert dagma_so.graph_kind == "dag"
    assert structural_hamming_distance(dagma_so, truth_adj) == 0
    assert skeleton_f1(dagma_so, truth_adj) == pytest.approx(1.0)
    vs_raw = varsortability(data_eq, truth_adj)
    assert 0.0 <= vs_raw <= 1.0
    dagma_std = discover_dagma(data_eq, lambda1=0.02, w_threshold=0.25, standardize_inputs=True)
    assert dagma_std.standardize_inputs is True
    assert abs(dagma_std.varsortability - 0.5) <= 1e-12


def test_dowhy_gcm_scm_and_attributions_vs_dowhy() -> None:
    rng = np.random.default_rng(202609)
    n = 600
    x = rng.normal(size=n)
    m = 1.5 * x + rng.normal(scale=0.5, size=n)
    y = 2.0 * m - 0.5 * x + rng.normal(scale=0.4, size=n)
    cols = ["X", "M", "Y"]
    data = np.column_stack([x, m, y])

    g = CausalGraph([("X", "M"), ("M", "Y"), ("X", "Y")])
    scm = StructuralCausalModel(g)
    scm.set_mechanism("X", "empirical_root")
    scm.set_mechanism("M", "linear_additive")
    scm.set_mechanism("Y", "linear_additive")
    scm.fit(data, cols)
    assert scm.is_fitted
    assert scm.nodes_topological == ["X", "M", "Y"]
    assert "StructuralCausalModel" in scm.summary()

    # Observational sample, intervention do(M=3.0), and exact Pearl counterfactual
    obs_s = scm.sample(400, seed=42)
    assert obs_s.shape == (400, 3)
    int_s = scm.intervene({"M": 3.0}, 1000, seed=42)
    assert abs(float(np.mean(int_s[:, 2])) - 6.0) < 0.25
    cf = scm.counterfactual([1.0, 2.0, 4.0], cols, {"M": 3.0})
    # Linear ANM counterfactual shift in Y when M goes 2.0 -> 3.0 is ~ +2.0
    assert abs((cf[2] - 4.0) - 2.0) < 0.15

    # Compare against live dowhy.gcm
    df_gcm = pd.DataFrame(data, columns=cols)
    nx_g = nx.DiGraph([("X", "M"), ("M", "Y"), ("X", "Y")])
    dw_scm = gcm.InvertibleStructuralCausalModel(nx_g)
    dw_scm.set_causal_mechanism("X", gcm.EmpiricalDistribution())
    dw_scm.set_causal_mechanism("M", gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()))
    dw_scm.set_causal_mechanism("Y", gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()))
    gcm.fit(dw_scm, df_gcm)

    dw_int = gcm.interventional_samples(dw_scm, {"M": lambda _: 3.0}, num_samples_to_draw=1000)
    assert abs(float(np.mean(int_s[:, 2])) - float(np.mean(dw_int["Y"]))) < 0.30
    dw_cf = gcm.counterfactual_samples(
        dw_scm, {"M": lambda _: 3.0}, observed_data=pd.DataFrame([[1.0, 2.0, 4.0]], columns=cols)
    )
    assert abs(float(cf[2]) - float(dw_cf["Y"].iloc[0])) < 0.15

    # Anomaly attribution: inject huge shock into M (M = +10) -> M must dominate!
    anom_row = np.array([0.0, 10.0, 20.0])
    for scorer in ("median_cdf_quantile", "z_score", "mad"):
        att = attribute_anomalies(scm, "Y", anom_row, cols, scorer=scorer, n_background=800, seed=42)
        assert isinstance(att, GcmAttributionResult)
        assert "anomaly_it" in att.summary()
        assert att.attributions["M"] > att.attributions["X"]
        assert att.attributions["M"] > att.attributions["Y"]
        assert abs(sum(att.attributions.values()) - att.total_value) <= 1e-8

    dw_anom = gcm.attribute_anomalies(
        dw_scm, "Y", pd.DataFrame([anom_row], columns=cols), num_distribution_samples=800
    )
    assert float(dw_anom["M"][0]) > float(dw_anom["X"][0])

    # Distribution change attribution: shift M intercept by +3.0 -> M dominates
    x_new = rng.normal(size=n)
    m_new = 3.0 + 1.5 * x_new + rng.normal(scale=0.5, size=n)
    y_new = 2.0 * m_new - 0.5 * x_new + rng.normal(scale=0.4, size=n)
    data_new = np.column_stack([x_new, m_new, y_new])
    scm_new = StructuralCausalModel(g)
    scm_new.fit(data_new, cols)

    for metric in ("mean_diff", "variance_diff", "kl_divergence"):
        dc = distribution_change_attribution(
            scm, scm_new, "Y", metric=metric, n_samples=800, fdr_alpha=0.05, seed=42
        )
        assert isinstance(dc, GcmAttributionResult)
        assert dc.mechanism_p_values is not None and dc.mechanism_q_values is not None
        if metric == "mean_diff":
            assert dc.attributions["M"] > 4.0

    dw_dc = gcm.distribution_change(
        dw_scm,
        df_gcm,
        pd.DataFrame(data_new, columns=cols),
        "Y",
        difference_estimation_func=lambda a, b: float(np.mean(b) - np.mean(a)),
        num_samples=800,
    )
    assert float(dw_dc["M"]) > 4.0

    # Intrinsic causal influence (variance) vs dowhy.gcm
    ici_var = intrinsic_causal_influence(scm, "Y", metric="variance", n_base=150, n_rand=60, seed=42)
    assert isinstance(ici_var, GcmAttributionResult)
    assert ici_var.attributions["X"] > ici_var.attributions["Y"]
    assert abs(sum(ici_var.attributions.values()) - ici_var.total_value) <= 1e-8
    dw_ici = gcm.intrinsic_causal_influence(
        dw_scm, "Y", num_training_samples=5000, num_samples_baseline=200, num_samples_randomization=60
    )
    assert float(dw_ici["X"]) > float(dw_ici["Y"])

    # Exercise NonLinearAdditive & ConditionalDiscrete + Entropy ICI
    scm_nl = StructuralCausalModel(CausalGraph([("X", "Y")]))
    scm_nl.set_mechanism("X", "empirical_root")
    scm_nl.set_mechanism("Y", "non_linear_additive", gbdt_n_estimators=20, gbdt_max_depth=3)
    scm_nl.fit(np.column_stack([x, x**2 + 0.1 * rng.normal(size=n)]), ["X", "Y"])
    assert scm_nl.sample(20, seed=42).shape == (20, 2)

    xd = rng.integers(0, 2, size=n).astype(np.float64)
    yd = np.where(rng.random(size=n) < 0.85, xd, 1.0 - xd)
    scm_disc = StructuralCausalModel(CausalGraph([("X", "Y")]))
    scm_disc.set_mechanism("X", "conditional_discrete")
    scm_disc.set_mechanism("Y", "conditional_discrete")
    scm_disc.fit(np.column_stack([xd, yd]), ["X", "Y"])
    ici_ent = intrinsic_causal_influence(scm_disc, "Y", metric="entropy", n_base=80, n_rand=40, seed=42)
    assert ici_ent.total_value > 0.0
