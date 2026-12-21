"""Independent external-ecosystem oracle tests closing full `so.infer` & `so.bayes` surface coverage.

Every test cross-checks StatOxide's composable inference (`statoxide.infer`) and Bayesian
handle classes (`statoxide.bayes.{Var, CompiledModel, InferenceData}`) against mature external
scientific-Python ecosystems:
  - `statsmodels` (`OLS` HC0 & uncorrected cluster CR0, `GLM(Binomial)`, LSDV fixed effects,
    `tsa.stattools.acf`)
  - `scipy` (`scipy.stats.norm`, `scipy.stats.bootstrap`)
  - `arviz` (`rhat`, `ess(bulk/tail)`, `mcse(mean/sd)`, `hdi`)
  - `lifelines` (`CoxPHFitter`, `CoxTimeVaryingFitter`)

All cluster checks disable finite-sample adjustments (`use_correction=False`) and use normal
two-sided references to match `so-infer`'s documented raw HC0 and uncorrected CR0 contract.
"""

from __future__ import annotations

import math
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sp_stats
from statsmodels.tsa.stattools import acf as sm_acf

import statoxide as so

pytestmark = pytest.mark.oracle


def _stacked_two_stage_ols_residual_mean_se(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    n_root: int,
    clusters: np.ndarray | None = None,
) -> tuple[float, float]:
    """Independent Murphy-Topel / Newey-McFadden two-stage residual-mean influence SE.

    Uses `statsmodels.OLS` for the first-stage coefficients and computes the exact stacked
    first-order influence function for theta = mean_{i in eval}(y_eval_i - x_eval_i' beta_hat)
    without calling any `statoxide` routine.
    """
    sm_res = sm.OLS(y_fit, x_fit).fit()
    beta = np.asarray(sm_res.params, dtype=np.float64)
    resid1 = np.asarray(sm_res.resid, dtype=np.float64)

    n_fit = len(fit_idx)
    n_eval = len(eval_idx)
    pred_eval = x_eval @ beta
    resid2 = y_eval - pred_eval
    est = float(np.mean(resid2))

    # First-stage score contributions: beta_hat - beta = (X_fit' X_fit)^{-1} X_fit' resid1
    xtx_inv = np.linalg.inv(x_fit.T @ x_fit)
    psi_beta = np.zeros((n_root, x_fit.shape[1]), dtype=np.float64)
    psi_beta[fit_idx, :] = (x_fit * resid1[:, None]) @ xtx_inv.T

    # Direct second-stage residual-mean score plus pullback -(mean X_eval)' psi_beta
    x_eval_bar = np.mean(x_eval, axis=0)
    psi_total = np.zeros(n_root, dtype=np.float64)
    psi_total[eval_idx] += (resid2 - est) / n_eval
    psi_total -= psi_beta @ x_eval_bar
    assert n_fit == len(y_fit)

    if clusters is None:
        se = float(math.sqrt(float(np.sum(psi_total**2))))
    else:
        uniq = np.unique(clusters)
        cl_sums = np.array([np.sum(psi_total[clusters == c]) for c in uniq], dtype=np.float64)
        se = float(math.sqrt(float(np.sum(cl_sums**2))))
    return est, se


def _stacked_two_stage_logit_residual_mean_se(
    x_fit: np.ndarray,
    d_fit: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    n_root: int,
) -> tuple[float, float]:
    """Independent two-stage GLM(Binomial) residual-mean SE from `statsmodels.GLM`."""
    glm_res = sm.GLM(d_fit, x_fit, family=sm.families.Binomial()).fit()
    beta = np.asarray(glm_res.params, dtype=np.float64)
    p_fit = np.asarray(glm_res.mu, dtype=np.float64)
    p_eval = 1.0 / (1.0 + np.exp(-(x_eval @ beta)))

    n_eval = len(eval_idx)
    resid2 = y_eval - p_eval
    est = float(np.mean(resid2))

    # Canonical logit Hessian H = X_fit' diag(p(1-p)) X_fit, score s_i = x_i (d_i - p_i)
    w_fit = p_fit * (1.0 - p_fit)
    hess_inv = np.linalg.inv((x_fit * w_fit[:, None]).T @ x_fit)
    psi_beta = np.zeros((n_root, x_fit.shape[1]), dtype=np.float64)
    psi_beta[fit_idx, :] = (x_fit * (d_fit - p_fit)[:, None]) @ hess_inv.T

    # d/dbeta mean(y_eval - expit(x_eval' beta)) = -mean(p_eval (1 - p_eval) x_eval)
    grad_eval = np.mean((p_eval * (1.0 - p_eval))[:, None] * x_eval, axis=0)
    psi_total = np.zeros(n_root, dtype=np.float64)
    psi_total[eval_idx] += (resid2 - est) / n_eval
    psi_total -= psi_beta @ grad_eval
    se = float(math.sqrt(float(np.sum(psi_total**2))))
    return est, se


# ============================================================================
# 1. OlsStage, GeneratedColumn, residual_mean_values, Inference, ConfInt
# ============================================================================


def test_infer_ols_stage_and_residual_mean_values_vs_statsmodels_and_scipy() -> None:
    """Verify `OlsStage`, `GeneratedColumn`, `residual_mean_values`, `Inference`, `ConfInt`."""
    rng = np.random.default_rng(202601)
    n = 160
    unit_ids = np.arange(100, 100 + n, dtype=np.int64)
    clusters = np.repeat(np.arange(1, 21, dtype=np.int64), n // 20)
    x1 = rng.normal(size=n)
    x2 = 0.4 * x1 + rng.normal(size=n)
    x_mat = np.column_stack([np.ones(n), x1, x2])
    y1 = 1.2 + 2.0 * x1 - 0.8 * x2 + (0.5 + 0.3 * np.abs(x1)) * rng.normal(size=n)
    y2 = 0.7 + 1.5 * x1 - 0.5 * x2 + 0.4 * (y1 - (1.2 + 2.0 * x1 - 0.8 * x2)) + rng.normal(size=n)

    df = pd.DataFrame({"id": unit_ids, "cl": clusters, "x1": x1, "x2": x2, "y1": y1, "y2": y2})
    samp = so.infer.sample(df, unit="id", cluster="cl")

    # Formula stage + xy stage (both C-order and F-order)
    stage_f = samp.fit_ols("y1 ~ x1 + x2")
    stage_xy_c = samp.fit_ols_xy(np.ascontiguousarray(x_mat), y1, label="ols_xy_c")
    stage_xy_f = samp.fit_ols_xy(np.asfortranarray(x_mat), y1, label="ols_xy_f")

    assert isinstance(stage_f, so.infer.OlsStage)
    assert isinstance(stage_xy_c, so.infer.OlsStage)
    assert stage_f.same_stage(stage_f)
    assert not stage_f.same_stage(stage_xy_c)
    np.testing.assert_allclose(
        stage_f.coefficients, stage_xy_c.coefficients, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        stage_xy_c.coefficients, stage_xy_f.coefficients, rtol=1e-12, atol=1e-12
    )

    # External oracle: statsmodels OLS HC0 & uncorrected cluster CR0
    sm_hc0 = sm.OLS(y1, x_mat).fit(cov_type="HC0")
    sm_cr0 = sm.OLS(y1, x_mat).fit(
        cov_type="cluster", cov_kwds={"groups": clusters, "use_correction": False}
    )

    coefs_hc0 = stage_xy_c.infer_coefs("hc0", alpha=0.05)
    coefs_cr0 = stage_xy_c.infer_coefs("cr0", alpha=0.05)
    assert len(coefs_hc0) == 3
    for j, (inf_h, inf_c) in enumerate(zip(coefs_hc0, coefs_cr0, strict=True)):
        assert isinstance(inf_h, so.infer.Inference)
        assert isinstance(inf_c, so.infer.Inference)
        assert isinstance(inf_h.conf_int, so.infer.ConfInt)
        assert math.isclose(inf_h.estimate, float(sm_hc0.params[j]), rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(inf_h.std_error, float(sm_hc0.bse[j]), rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(inf_c.std_error, float(sm_cr0.bse[j]), rel_tol=1e-11, abs_tol=1e-11)

        z_exp = float(sm_hc0.params[j] / sm_hc0.bse[j])
        p_exp = float(2.0 * sp_stats.norm.sf(abs(z_exp)))
        z_crit = float(sp_stats.norm.ppf(0.975))
        assert math.isclose(inf_h.statistic, z_exp, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(inf_h.p_value, p_exp, rel_tol=1e-10, abs_tol=1e-12)
        lo, hi = inf_h.conf_int.as_tuple()
        assert math.isclose(lo, inf_h.estimate - z_crit * inf_h.std_error, rel_tol=1e-11)
        assert math.isclose(hi, inf_h.estimate + z_crit * inf_h.std_error, rel_tol=1e-11)
        assert math.isclose(inf_h.half_width, z_crit * inf_h.std_error, rel_tol=1e-11)

    # Linear contrast inference vs statsmodels covariance matrix (columns = contrast vectors)
    contrasts = np.array([[0.0, 1.0, -1.0], [1.0, 0.5, 0.25]], dtype=np.float64)
    c_infs = stage_xy_c.infer_contrasts(contrasts.T, vcov="hc0", alpha=0.05)
    c_est_single = stage_xy_c.estimate_contrast(contrasts[0])
    c_term = stage_f.estimate_term("x1")
    c_idx = stage_xy_c.estimate_coef(1)
    assert math.isclose(c_term.value, c_idx.value, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(c_est_single.value, c_infs[0].estimate, rel_tol=1e-12)
    cov_sm = np.asarray(sm_hc0.cov_params(), dtype=np.float64)
    for k, inf_k in enumerate(c_infs):
        vec = contrasts[k]
        exp_val = float(vec @ sm_hc0.params)
        exp_se = float(math.sqrt(float(vec @ cov_sm @ vec)))
        assert math.isclose(inf_k.estimate, exp_val, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(inf_k.std_error, exp_se, rel_tol=1e-11, abs_tol=1e-11)

    # GeneratedColumn + so.infer.residual_mean_values (full sample & overlapping subset)
    pred_full = stage_xy_c.predict(samp, x_mat)
    pred_tbl = stage_f.predict_table(samp)
    assert isinstance(pred_full, so.infer.GeneratedColumn)
    assert isinstance(pred_tbl, so.infer.GeneratedColumn)
    np.testing.assert_allclose(pred_full.values, sm_hc0.fittedvalues, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_tbl.values, pred_full.values, rtol=1e-12, atol=1e-12)

    rm_mod = so.infer.residual_mean_values(pred_full, y2)
    rm_meth = pred_full.residual_mean_values(y2)
    assert math.isclose(rm_mod.value, rm_meth.value, rel_tol=1e-13, abs_tol=1e-13)

    all_idx = np.arange(n, dtype=np.int64)
    exp_est_h, exp_se_h = _stacked_two_stage_ols_residual_mean_se(
        x_mat, y1, x_mat, y2, all_idx, all_idx, n, clusters=None
    )
    _, exp_se_c = _stacked_two_stage_ols_residual_mean_se(
        x_mat, y1, x_mat, y2, all_idx, all_idx, n, clusters=clusters
    )
    inf_rm_h = rm_mod.infer("hc0")
    inf_rm_c = rm_meth.infer("cr0")
    assert math.isclose(inf_rm_h.estimate, exp_est_h, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(inf_rm_h.std_error, exp_se_h, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(inf_rm_c.std_error, exp_se_c, rel_tol=1e-11, abs_tol=1e-11)

    # Partially overlapping train/eval subsamples (non-trivial two-stage pullback!)
    fit_mask = np.arange(n) < 120
    eval_mask = np.arange(n) >= 40
    fit_idx = np.nonzero(fit_mask)[0]
    eval_idx = np.nonzero(eval_mask)[0]
    samp_fit = samp.filter(fit_mask)
    samp_eval = samp.filter(eval_mask)

    stage_sub = samp_fit.fit_ols_xy(x_mat[fit_idx], y1[fit_idx], label="ols_sub")
    pred_sub = stage_sub.predict(samp_eval, x_mat[eval_idx])
    rm_sub = so.infer.residual_mean_values(pred_sub, y2[eval_idx])
    exp_sub_est, exp_sub_se = _stacked_two_stage_ols_residual_mean_se(
        x_mat[fit_idx], y1[fit_idx], x_mat[eval_idx], y2[eval_idx], fit_idx, eval_idx, n
    )
    inf_sub = rm_sub.infer("hc0")
    assert math.isclose(inf_sub.estimate, exp_sub_est, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(inf_sub.std_error, exp_sub_se, rel_tol=1e-11, abs_tol=1e-11)

    # Adversarial checks: NaN rejection and exact collinearity rejection
    y_nan = y1.copy()
    y_nan[7] = np.nan
    with pytest.raises(so.StatOxideError):
        samp.fit_ols_xy(x_mat, y_nan)
    x_collinear = np.column_stack([x_mat, x_mat[:, 1] + 2.0 * x_mat[:, 2]])
    with pytest.raises(so.StatOxideError):
        samp.fit_ols_xy(x_collinear, y1)


# ============================================================================
# 2. LogitStage + GeneratedColumn Pullback vs statsmodels.GLM(Binomial)
# ============================================================================


def test_infer_logit_stage_and_generated_residual_mean_vs_statsmodels_glm() -> None:
    """Verify `LogitStage`, `infer_coefs`, `infer_contrasts`, and logit pullback vs statsmodels."""
    rng = np.random.default_rng(202602)
    n = 240
    unit_ids = np.arange(n, dtype=np.int64)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x_mat = np.column_stack([np.ones(n), x1, x2])
    logits = -0.2 + 0.9 * x1 - 0.7 * x2
    probs_true = 1.0 / (1.0 + np.exp(-logits))
    d_bin = (rng.uniform(size=n) < probs_true).astype(np.float64)
    y_out = 0.3 + 0.6 * d_bin + 0.4 * x1 + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"id": unit_ids, "x1": x1, "x2": x2, "d": d_bin, "y": y_out})
    samp = so.infer.sample(df, unit="id")

    stage_f = samp.fit_logit("d ~ x1 + x2")
    stage_xy_c = samp.fit_logit_xy(np.ascontiguousarray(x_mat), d_bin, label="logit_c")
    stage_xy_f = samp.fit_logit_xy(np.asfortranarray(x_mat), d_bin, label="logit_f")

    assert isinstance(stage_f, so.infer.LogitStage)
    assert isinstance(stage_xy_c, so.infer.LogitStage)
    assert stage_f.same_stage(stage_f)
    assert not stage_f.same_stage(stage_xy_c)
    np.testing.assert_allclose(
        stage_f.coefficients, stage_xy_c.coefficients, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        stage_xy_c.coefficients, stage_xy_f.coefficients, rtol=1e-10, atol=1e-10
    )

    sm_glm = sm.GLM(d_bin, x_mat, family=sm.families.Binomial()).fit(cov_type="HC0")
    infs = stage_xy_c.infer_coefs("hc0")
    for j, inf_j in enumerate(infs):
        assert isinstance(inf_j, so.infer.Inference)
        assert math.isclose(inf_j.estimate, float(sm_glm.params[j]), rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(inf_j.std_error, float(sm_glm.bse[j]), rel_tol=1e-9, abs_tol=1e-9)

    contrast = np.array([0.0, 1.0, 1.0], dtype=np.float64)
    c_inf = stage_xy_c.infer_contrasts(contrast[:, None], vcov="hc0")[0]
    cov_sm = np.asarray(sm_glm.cov_params(), dtype=np.float64)
    assert math.isclose(c_inf.estimate, float(contrast @ sm_glm.params), rel_tol=1e-9)
    assert math.isclose(
        c_inf.std_error, math.sqrt(float(contrast @ cov_sm @ contrast)), rel_tol=1e-9
    )
    assert math.isclose(stage_f.estimate_term("x1").value, stage_xy_c.estimate_coef(1).value)

    # Two-stage generated probability residual mean with exact logistic pullback
    pred_p = stage_xy_c.predict(samp, x_mat)
    assert isinstance(pred_p, so.infer.GeneratedColumn)
    np.testing.assert_allclose(pred_p.values, sm_glm.mu, rtol=1e-9, atol=1e-9)

    rm = so.infer.residual_mean_values(pred_p, y_out)
    idx_all = np.arange(n, dtype=np.int64)
    exp_est, exp_se = _stacked_two_stage_logit_residual_mean_se(
        x_mat, d_bin, x_mat, y_out, idx_all, idx_all, n
    )
    inf_rm = rm.infer("hc0")
    assert math.isclose(inf_rm.estimate, exp_est, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(inf_rm.std_error, exp_se, rel_tol=1e-9, abs_tol=1e-9)

    # Adversarial check: NaN rejected
    x_bad = x_mat.copy()
    x_bad[3, 1] = np.nan
    with pytest.raises(so.StatOxideError):
        samp.fit_logit_xy(x_bad, d_bin)


# ============================================================================
# 3. Explanation, LeafInfo, DenominatorCheck, Underflow & Adversarial Checks
# ============================================================================


def test_infer_explanation_leaf_info_denominator_check_and_adversarial_vs_scipy() -> None:
    """Verify `Explanation`, `LeafInfo`, `DenominatorCheck`, underflow, shifts, and scales."""
    rng = np.random.default_rng(202603)
    n = 120
    ids = np.arange(n, dtype=np.int64)
    cl = np.repeat(np.arange(12, dtype=np.int64), n // 12)
    samp = so.infer.sample_from_ids(ids, cl)

    a = 4.0 + rng.normal(scale=0.6, size=n)
    b_stable = 2.0 + 0.3 * (a - 4.0) + rng.normal(scale=0.25, size=n)
    b_unstable = 0.02 + rng.normal(scale=1.0, size=n)

    est_a = samp.mean_values(a)
    est_bs = samp.mean_values(b_stable)
    est_bu = samp.mean_values(b_unstable)

    assert est_a.same_identity(est_a)
    assert not est_a.same_identity(est_bs)
    ratio_ok = est_a / est_bs
    ratio_bad = est_a / est_bu

    expl_ok = ratio_ok.explain("hc0", alpha=0.05)
    assert isinstance(expl_ok, so.infer.Explanation)
    assert expl_ok.n_root == n
    assert len(expl_ok.leaves) == 2
    for leaf in expl_ok.leaves:
        assert isinstance(leaf, so.infer.LeafInfo)
        assert leaf.selected_count == n
        assert leaf.active_clusters == 12
        assert not leaf.all_zero_contributions

    assert len(expl_ok.denominator_checks) == 1
    dc_ok = expl_ok.denominator_checks[0]
    assert isinstance(dc_ok, so.infer.DenominatorCheck)
    assert dc_ok.stable is True
    # Exact delta-method ratio SE via SciPy/NumPy influence functions
    psi_a = (a - np.mean(a)) / n
    psi_b = (b_stable - np.mean(b_stable)) / n
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b_stable))
    psi_ratio = (psi_a - (mean_a / mean_b) * psi_b) / mean_b
    exp_ratio_se = float(math.sqrt(float(np.sum(psi_ratio**2))))
    inf_ok = ratio_ok.infer("hc0", alpha=0.05)
    assert math.isclose(inf_ok.estimate, mean_a / mean_b, rel_tol=1e-12)
    assert math.isclose(inf_ok.std_error, exp_ratio_se, rel_tol=1e-11)

    # DenominatorCheck threshold matches exact z_{1 - alpha/2} * se_b
    se_b_exp = float(math.sqrt(float(np.sum(psi_b**2))))
    assert math.isclose(dc_ok.value, mean_b, rel_tol=1e-12)
    assert math.isclose(dc_ok.std_error, se_b_exp, rel_tol=1e-11)
    assert math.isclose(dc_ok.threshold, float(sp_stats.norm.ppf(0.975)) * se_b_exp, rel_tol=1e-9)

    ev_report = expl_ok.to_evidence_report()
    assert isinstance(ev_report, dict)
    assert isinstance(expl_ok.to_dict(), dict)

    # Unstable near-zero denominator triggers DenominatorCheck.stable == False
    expl_bad = ratio_bad.explain("hc0", alpha=0.05)
    inf_bad = ratio_bad.infer("hc0", alpha=0.05)
    assert len(expl_bad.denominator_checks) == 1
    assert isinstance(expl_bad.denominator_checks[0], so.infer.DenominatorCheck)
    assert expl_bad.denominator_checks[0].stable is False
    assert inf_bad.status != "ok"

    # CR0 restriction & numerical uncertainty propagation on LeafInfo
    est_rest = est_a.with_cr0_restriction("single_effective_cluster", 1)
    assert est_rest.leaves[0].cr0_restriction_reason == "single_effective_cluster"
    assert est_rest.leaves[0].cr0_effective_clusters == 1
    est_unc = est_a.with_cr0_numerical_uncertainty("ill_conditioned_subblock")
    assert est_unc.leaves[0].cr0_restriction_reason == "ill_conditioned_subblock"

    # Extreme z-statistic p-value underflow matches scipy.stats.norm.logsf
    y_huge_z = 500.0 + rng.normal(scale=0.01, size=n)
    inf_uz = samp.mean_values(y_huge_z).infer("hc0", null=0.0)
    assert inf_uz.p_value_underflow is True
    exp_log_p = float(math.log(2.0) + sp_stats.norm.logsf(abs(inf_uz.statistic)))
    assert math.isclose(inf_uz.log_p_value, exp_log_p, rel_tol=1e-10, abs_tol=1e-10)

    # Adversarial scale equivariance (1e-8 and 1e8) + +1e7 shift invariance
    for scale in (1e-8, 1e8):
        inf_sc = samp.mean_values(a * scale).infer("hc0")
        inf_base = est_a.infer("hc0")
        assert math.isclose(inf_sc.estimate / scale, inf_base.estimate, rel_tol=1e-11)
        assert math.isclose(inf_sc.std_error / scale, inf_base.std_error, rel_tol=1e-11)

    shift = 1e7
    diff_base = (samp.mean_values(a) - samp.mean_values(b_stable)).infer("hc0")
    diff_shift = (samp.mean_values(a + shift) - samp.mean_values(b_stable + shift)).infer("hc0")
    assert math.isclose(diff_shift.estimate, diff_base.estimate, rel_tol=1e-8, abs_tol=1e-8)
    assert math.isclose(diff_shift.std_error, diff_base.std_error, rel_tol=1e-8, abs_tol=1e-8)

    # Single-cluster sample refuses CR0 inference with typed StatOxideError
    samp_one_cl = so.infer.sample_from_ids(ids, np.ones(n, dtype=np.int64))
    with pytest.raises(so.StatOxideError):
        samp_one_cl.mean_values(a).infer("cr0")

    # Non-finite rejection
    bad = a.copy()
    bad[0] = np.inf
    with pytest.raises(so.StatOxideError):
        samp.mean_values(bad)


# ============================================================================
# 4. ResamplingPlan & BootstrapEstimate vs SciPy Bootstrap & statsmodels
# ============================================================================


def test_infer_resampling_plan_and_bootstrap_estimate_vs_scipy_and_statsmodels() -> None:
    """Verify `ResamplingPlan` & `BootstrapEstimate` across schemes & estimators."""
    rng = np.random.default_rng(202604)
    n = 120
    ids = np.arange(n, dtype=np.int64)
    clusters = np.repeat(np.arange(20, dtype=np.int64), n // 20)
    time_idx = np.arange(n, dtype=np.int64)

    x = rng.normal(size=n)
    y1 = 1.5 + 2.0 * x + rng.normal(scale=0.8, size=n)
    y2 = y1 + 0.6 + rng.normal(scale=0.25, size=n)

    # AR(1) series for block-bootstrap autocorrelation verification
    ar1 = np.empty(n, dtype=np.float64)
    ar1[0] = rng.normal()
    for t in range(1, n):
        ar1[t] = 0.7 * ar1[t - 1] + rng.normal(scale=0.5)

    df = pd.DataFrame(
        {"id": ids, "cl": clusters, "t": time_idx, "x": x, "y1": y1, "y2": y2, "ar1": ar1}
    )
    samp = so.infer.sample(df, unit="id", cluster="cl", time="t")

    plan_iid = samp.resampling_plan("iid", n_replicates=1000, seed=123)
    plan_iid2 = samp.resampling_plan("iid", n_replicates=1000, seed=456)
    plan_cl = samp.resampling_plan("cluster", n_replicates=400, seed=123)
    plan_mb = samp.resampling_plan("moving_block", n_replicates=600, seed=123, block_length=6)
    plan_cb = samp.resampling_plan("circular_block", n_replicates=300, seed=123, block_length=6)
    plan_sb = samp.resampling_plan(
        "stationary_block", n_replicates=300, seed=123, avg_block_len=6.0
    )

    for pl in (plan_iid, plan_cl, plan_mb, plan_cb, plan_sb):
        assert isinstance(pl, so.infer.ResamplingPlan)
    assert plan_iid.same_plan(plan_iid)
    assert not plan_iid.same_plan(plan_iid2)
    assert plan_cl.n_clusters == 20

    # Mean & paired difference vs SciPy `scipy.stats.bootstrap`
    b_y1 = plan_iid.mean("y1")
    b_y1_val = plan_iid.mean_values(y1)
    b_y2 = plan_iid.mean("y2")
    assert isinstance(b_y1, so.infer.BootstrapEstimate)
    assert b_y1.same_plan(b_y2)
    assert math.isclose(b_y1.estimate, float(np.mean(y1)), rel_tol=1e-12)
    assert math.isclose(b_y1.estimate, b_y1_val.estimate, rel_tol=1e-12)

    sp_boot = sp_stats.bootstrap(
        (y1,),
        np.mean,
        n_resamples=2000,
        method="BCa",
        confidence_level=0.95,
        random_state=np.random.default_rng(77),
    )
    ci_bca = b_y1.ci("bca", 0.95)
    ci_pct = b_y1.ci("percentile", 0.95)
    ci_basic = b_y1.ci("basic", 0.95)
    ci_norm = b_y1.ci("normal", 0.95)
    ci_nbc = b_y1.ci("normal_bias_corrected", 0.95)
    for ci_obj in (ci_bca, ci_pct, ci_basic, ci_norm, ci_nbc):
        assert isinstance(ci_obj, so.infer.ConfInt)
        assert ci_obj.lower < b_y1.estimate < ci_obj.upper

    # Monte Carlo agreement with SciPy bootstrap SE & BCa endpoints
    assert abs(b_y1.std_error - float(sp_boot.standard_error)) < 0.03 * max(1.0, b_y1.std_error)
    assert abs(ci_bca.lower - float(sp_boot.confidence_interval.low)) < 0.08
    assert abs(ci_bca.upper - float(sp_boot.confidence_interval.high)) < 0.08

    # Paired bootstrap difference captures positive covariance between y2 and y1
    b_diff = b_y2 - b_y1
    sp_diff = sp_stats.bootstrap(
        (y2 - y1,),
        np.mean,
        n_resamples=2000,
        method="percentile",
        random_state=np.random.default_rng(78),
    )
    assert math.isclose(b_diff.estimate, float(np.mean(y2 - y1)), rel_tol=1e-12)
    assert b_diff.std_error < 0.5 * math.hypot(b_y1.std_error, b_y2.std_error)
    assert abs(b_diff.std_error - float(sp_diff.standard_error)) < 0.02

    # SD, Sharpe, ACF, and OLS bootstrap point estimates vs NumPy / statsmodels
    b_sd = plan_iid.sd("y1")
    b_sd_v = plan_iid.sd_values(y1)
    assert math.isclose(b_sd.estimate, float(np.std(y1, ddof=1)), rel_tol=1e-12)
    assert math.isclose(b_sd.estimate, b_sd_v.estimate, rel_tol=1e-12)

    # Sharpe requires a 1D TimeBlock resampling plan (refuses IidUnits)
    with pytest.raises(so.StatOxideError):
        plan_iid.sharpe("y1", risk_free=0.1, periods_per_year=12.0)
    b_sh = plan_mb.sharpe("y1", risk_free=0.1, periods_per_year=12.0)
    b_sh_v = plan_mb.sharpe_values(y1, risk_free=0.1, periods_per_year=12.0)
    exp_sharpe = ((float(np.mean(y1)) - 0.1) / float(np.std(y1, ddof=1))) * math.sqrt(12.0)
    assert math.isclose(b_sh.estimate, exp_sharpe, rel_tol=1e-12)
    assert math.isclose(b_sh.estimate, b_sh_v.estimate, rel_tol=1e-12)

    b_acf = plan_mb.acf("ar1", lag=1)
    b_acf_v = plan_mb.acf_values(ar1, lag=1)
    # Exact Kunsch/Politis-Romano blocks-of-blocks symmetric lag-tuple ACF + statsmodels agreement
    y_a, y_b = ar1[:-1], ar1[1:]
    w_bar = 0.5 * float(np.mean(y_a + y_b))
    exp_bob_acf1 = float(
        np.sum((y_a - w_bar) * (y_b - w_bar))
        / (0.5 * np.sum((y_a - w_bar) ** 2 + (y_b - w_bar) ** 2))
    )
    sm_acf1 = float(sm_acf(ar1, nlags=1, adjusted=True, fft=False)[1])
    assert math.isclose(b_acf.estimate, exp_bob_acf1, rel_tol=1e-12)
    assert abs(b_acf.estimate - sm_acf1) < 0.01
    assert math.isclose(b_acf.estimate, b_acf_v.estimate, rel_tol=1e-12)

    # Moving-block bootstrap SE on positive AR(1) exceeds i.i.d. SE and tracks statsmodels HAC SE
    b_ar1_iid = plan_iid.mean("ar1")
    b_ar1_mb = plan_mb.mean("ar1")
    sm_hac = sm.OLS(ar1, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    assert b_ar1_mb.std_error > 1.3 * b_ar1_iid.std_error
    assert abs(b_ar1_mb.std_error - float(sm_hac.bse[0])) / float(sm_hac.bse[0]) < 0.25

    # Bootstrap OLS (formula & xy) vs statsmodels OLS
    x_mat = np.column_stack([np.ones(n), x])
    sm_ols = sm.OLS(y1, x_mat).fit(cov_type="HC0")
    b_ols_f = plan_iid.ols("y1 ~ x", term="x")
    b_ols_xy = plan_iid.ols_xy(x_mat, y1, term_index=1)
    assert math.isclose(b_ols_f.estimate, float(sm_ols.params[1]), rel_tol=1e-12)
    assert math.isclose(b_ols_xy.estimate, float(sm_ols.params[1]), rel_tol=1e-12)
    assert abs(b_ols_xy.std_error - float(sm_ols.bse[1])) / float(sm_ols.bse[1]) < 0.20

    # Panel moving-block resampling plan on balanced panel
    n_p, t_p = 10, 8
    p_df = pd.DataFrame(
        {
            "u": np.arange(n_p * t_p, dtype=np.int64),
            "g": np.repeat(np.arange(n_p, dtype=np.int64), t_p),
            "t": np.tile(np.arange(t_p, dtype=np.int64), n_p),
            "v": rng.normal(size=n_p * t_p),
        }
    )
    p_samp = so.infer.sample(p_df, unit="u", cluster="g", time="t")
    plan_pmb = p_samp.resampling_plan(
        "panel_moving_block", n_replicates=200, seed=7, block_length=2
    )
    assert isinstance(plan_pmb, so.infer.ResamplingPlan)
    b_pmb = plan_pmb.mean("v")
    assert math.isclose(b_pmb.estimate, float(np.mean(p_df["v"])), rel_tol=1e-12)
    assert isinstance(b_pmb.evidence("percentile", 0.95), dict)

    # Adversarial checks: degenerate constant series, mismatched plan arithmetic, NaN
    b_const = plan_iid.mean_values(np.full(n, 3.5))
    assert b_const.status == "degenerate"
    assert b_const.ci("bca", 0.95) is None

    with pytest.raises(so.StatOxideError):
        _ = b_y1 - plan_iid2.mean("y1")
    y_nan = y1.copy()
    y_nan[4] = np.nan
    with pytest.raises(so.StatOxideError):
        plan_iid.mean_values(y_nan)


# ============================================================================
# 5. PosteriorEstimate & bayes.{Var, CompiledModel, InferenceData} vs ArviZ
# ============================================================================


def test_infer_posterior_estimate_and_bayes_handles_vs_arviz_and_scipy() -> None:
    """Verify `PosteriorEstimate`, `Var`, `CompiledModel`, `InferenceData` vs ArviZ & conjugate."""
    az = pytest.importorskip("arviz")

    # Exact conjugate Normal-Normal two-group model:
    # mu0 ~ N(0, 5^2), mu1 ~ N(0, 5^2), y0 ~ N(mu0, 1^2), y1 ~ N(mu1, 1^2)
    rng = np.random.default_rng(202605)
    y0 = rng.normal(loc=1.5, scale=1.0, size=30)
    y1 = rng.normal(loc=2.8, scale=1.0, size=30)
    prior_sd = 5.0
    obs_sd = 1.0

    mb = so.bayes.ModelBuilder()
    mu0 = mb.normal("mu0", 0.0, prior_sd)
    mu1 = mb.normal("mu1", 0.0, prior_sd)
    diff_var = mb.deterministic("diff_var", mu1 - mu0)
    assert isinstance(mu0, so.bayes.Var)
    assert isinstance(diff_var, so.bayes.Var)
    mb.observe_normal("y0", mu0, obs_sd, y0)
    mb.observe_normal("y1", mu1, obs_sd, y1)

    model = mb.compile()
    assert isinstance(model, so.bayes.CompiledModel)

    # Exact logp + gradient verification vs SciPy norm.logpdf
    z_test = np.array([1.2, 2.4], dtype=np.float64)
    logp, grad = model.eval_logp_and_grad(z_test)
    exp_logp = float(
        sp_stats.norm.logpdf(z_test[0], 0.0, prior_sd)
        + sp_stats.norm.logpdf(z_test[1], 0.0, prior_sd)
        + np.sum(sp_stats.norm.logpdf(y0, z_test[0], obs_sd))
        + np.sum(sp_stats.norm.logpdf(y1, z_test[1], obs_sd))
    )
    exp_grad = np.array(
        [
            -z_test[0] / (prior_sd**2) + float(np.sum(y0 - z_test[0])) / (obs_sd**2),
            -z_test[1] / (prior_sd**2) + float(np.sum(y1 - z_test[1])) / (obs_sd**2),
        ],
        dtype=np.float64,
    )
    assert math.isclose(logp, exp_logp, rel_tol=1e-11, abs_tol=1e-11)
    np.testing.assert_allclose(grad, exp_grad, rtol=1e-11, atol=1e-11)

    idata = model.sample_nuts(n_draws=400, n_warmup=300, n_chains=4, seed=42)
    assert isinstance(idata, so.bayes.InferenceData)
    assert idata.n_chains == 4
    assert idata.n_draws == 400

    pe0 = idata.posterior_estimate("mu0")
    pe1 = idata.posterior_estimate("mu1")
    assert isinstance(pe0, so.infer.PosteriorEstimate)
    assert isinstance(pe1, so.infer.PosteriorEstimate)
    assert pe0.same_plan(pe1)

    # Exact conjugate analytical posterior mean & SD
    post_var = 1.0 / (1.0 / (prior_sd**2) + len(y0) / (obs_sd**2))
    post_sd = math.sqrt(post_var)
    post_mean0 = post_var * float(np.sum(y0)) / (obs_sd**2)
    post_mean1 = post_var * float(np.sum(y1)) / (obs_sd**2)
    assert abs(pe0.mean - post_mean0) < 0.05
    assert abs(pe1.mean - post_mean1) < 0.05
    assert abs(pe0.sd - post_sd) < 0.04

    # Live ArviZ diagnostic parity on derived paired PosteriorEstimate (pe1 - pe0)
    pe_diff = pe1 - pe0
    assert isinstance(pe_diff, so.infer.PosteriorEstimate)
    draws = np.asarray(pe_diff.draws, dtype=np.float64)
    assert draws.shape == (4, 400)
    az_idata = az.from_dict({"posterior": {"x": draws}})

    az_rhat = float(az.rhat(az_idata)["x"].item())
    az_ess_bulk = float(az.ess(az_idata, method="bulk")["x"].item())
    az_ess_tail = float(az.ess(az_idata, method="tail")["x"].item())
    az_mcse_mean = float(az.mcse(az_idata, method="mean")["x"].item())
    az_mcse_sd = float(az.mcse(az_idata, method="sd")["x"].item())
    az_hdi = np.asarray(az.hdi(draws.ravel(), prob=0.94), dtype=np.float64)

    assert math.isclose(pe_diff.r_hat(), max(az_rhat, 1.0), rel_tol=1e-4, abs_tol=1e-4)
    # Cross-check non-trivial R-hat > 1.05 against ArviZ to < 1e-4
    shifted_chains = draws.copy()
    shifted_chains[0] += 0.35
    az_shifted = az.from_dict({"posterior": {"x": shifted_chains}})
    assert math.isclose(
        so.bayes.r_hat(shifted_chains),
        float(az.rhat(az_shifted)["x"].item()),
        rel_tol=1e-4,
        abs_tol=1e-4,
    )
    assert math.isclose(pe_diff.ess_bulk(), az_ess_bulk, rel_tol=2e-2, abs_tol=5.0)
    assert math.isclose(pe_diff.ess_tail(), az_ess_tail, rel_tol=8e-2, abs_tol=10.0)
    assert math.isclose(pe_diff.mcse_mean(), az_mcse_mean, rel_tol=3e-2, abs_tol=1e-4)
    assert math.isclose(pe_diff.mcse_sd(), az_mcse_sd, rel_tol=4e-2, abs_tol=1e-4)

    ci_hdi = pe_diff.credible_interval("hdi", 0.94)
    ci_eti = pe_diff.credible_interval("equal_tailed", 0.95)
    assert isinstance(ci_hdi, so.infer.ConfInt)
    assert isinstance(ci_eti, so.infer.ConfInt)
    assert abs(ci_hdi.lower - float(az_hdi[0])) < 0.02
    assert abs(ci_hdi.upper - float(az_hdi[1])) < 0.02
    assert math.isclose(ci_eti.lower, float(np.quantile(draws, 0.025)), rel_tol=1e-3, abs_tol=1e-2)
    assert math.isclose(ci_eti.upper, float(np.quantile(draws, 0.975)), rel_tol=1e-3, abs_tol=1e-2)
    assert isinstance(pe_diff.evidence("equal_tailed", 0.95), dict)

    # Mismatched InferenceData plans refuse cross-plan arithmetic
    idata2 = model.sample_nuts(n_draws=200, n_warmup=150, n_chains=4, seed=99)
    with pytest.raises(so.StatOxideError):
        _ = pe1 - idata2.posterior_estimate("mu0")


# ============================================================================
# 6. PreparedFeOls & Sample.fe_ols / fe_ols_xy vs statsmodels LSDV
# ============================================================================


def test_infer_prepared_fe_ols_and_fe_ols_vs_statsmodels_lsdv() -> None:
    """Verify `PreparedFeOls` (`prepare_fe_ols_xy`, `estimate_outcome*`) & `fe_ols` vs LSDV."""
    rng = np.random.default_rng(202606)
    n_firms, n_years = 15, 6
    n = n_firms * n_years
    firm_id = np.repeat(np.arange(n_firms, dtype=np.int64), n_years)
    year_id = np.tile(np.arange(n_years, dtype=np.int64), n_firms)
    ids = np.arange(n, dtype=np.int64)

    x1 = rng.normal(size=n)
    x2 = 0.3 * x1 + rng.normal(size=n)
    x_mat = np.column_stack([x1, x2])
    firm_eff = rng.normal(scale=1.5, size=n_firms)
    year_eff = rng.normal(scale=0.8, size=n_years)
    eps1 = rng.normal(scale=0.7, size=n)
    eps2 = 0.5 * eps1 + rng.normal(scale=0.5, size=n)
    y1 = 1.8 * x1 - 0.9 * x2 + firm_eff[firm_id] + year_eff[year_id] + eps1
    y2 = 1.2 * x1 + 0.4 * x2 + 0.5 * firm_eff[firm_id] - year_eff[year_id] + eps2

    df = pd.DataFrame(
        {"id": ids, "firm": firm_id, "year": year_id, "x1": x1, "x2": x2, "y1": y1, "y2": y2}
    )
    samp = so.infer.sample(df, unit="id", cluster="firm")

    fe_groups = np.column_stack([firm_id, year_id])
    prep_c = samp.prepare_fe_ols_xy(np.ascontiguousarray(x_mat), fe_groups)
    prep_f = samp.prepare_fe_ols_xy(np.asfortranarray(x_mat), fe_groups)
    assert isinstance(prep_c, so.infer.PreparedFeOls)
    assert prep_c.n_obs == n
    assert prep_c.n_obs_input == n
    assert prep_c.n_singletons_dropped == 0
    assert prep_c.n_features == 2
    assert prep_c.rank == 2

    est1_prep = prep_c.estimate_outcome(y1, target_col=0)
    est1_f = prep_f.estimate_outcome(y1, target_col=0)
    ests_all = prep_c.estimate_outcome_all(y1)
    est1_direct = samp.fe_ols_xy(y1, x_mat, fe_groups, target_col=0)
    est1_formula = samp.fe_ols("y1 ~ x1 + x2 | firm + year", term="x1")
    est2_prep = prep_c.estimate_outcome(y2, target_col=0)

    assert len(ests_all) == 2
    assert math.isclose(est1_prep.value, est1_f.value, rel_tol=1e-12)
    assert math.isclose(est1_prep.value, ests_all[0].value, rel_tol=1e-12)
    assert math.isclose(est1_prep.value, est1_direct.value, rel_tol=1e-12)
    assert math.isclose(est1_prep.value, est1_formula.value, rel_tol=1e-12)

    # Independent statsmodels LSDV oracle (explicit dummies for firm + year, drop 1 year)
    d_firm = pd.get_dummies(firm_id, drop_first=False, dtype=float).to_numpy()
    d_year = pd.get_dummies(year_id, drop_first=True, dtype=float).to_numpy()
    x_lsdv = np.column_stack([x_mat, d_firm, d_year])

    sm1_hc0 = sm.OLS(y1, x_lsdv).fit(cov_type="HC0")
    sm1_cr0 = sm.OLS(y1, x_lsdv).fit(
        cov_type="cluster", cov_kwds={"groups": firm_id, "use_correction": False}
    )
    inf1_hc0 = est1_prep.infer("hc0")
    inf1_cr0 = est1_prep.infer("cr0")
    assert math.isclose(inf1_hc0.estimate, float(sm1_hc0.params[0]), rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(inf1_hc0.std_error, float(sm1_hc0.bse[0]), rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(inf1_cr0.std_error, float(sm1_cr0.bse[0]), rel_tol=1e-10, abs_tol=1e-10)

    # Paired cross-outcome difference SE (y2 - y1) matches LSDV on (y2 - y1)!
    sm_diff_cr0 = sm.OLS(y2 - y1, x_lsdv).fit(
        cov_type="cluster", cov_kwds={"groups": firm_id, "use_correction": False}
    )
    inf_diff = (est2_prep - est1_prep).infer("cr0")
    assert math.isclose(inf_diff.estimate, float(sm_diff_cr0.params[0]), rel_tol=1e-10)
    assert math.isclose(inf_diff.std_error, float(sm_diff_cr0.bse[0]), rel_tol=1e-10)

    # Adversarial NaN rejection
    y_bad = y1.copy()
    y_bad[5] = np.nan
    with pytest.raises(so.StatOxideError):
        prep_c.estimate_outcome(y_bad, target_col=0)


# ============================================================================
# 7. Sample.cox_ph, cox_ph_formula & cox_time_varying vs lifelines
# ============================================================================


def test_infer_cox_ph_and_cox_time_varying_vs_lifelines() -> None:
    """Verify `Sample.cox_ph`, `cox_ph_formula`, and `cox_time_varying` vs `lifelines`."""
    lifelines = pytest.importorskip("lifelines")

    rng = np.random.default_rng(202607)
    n = 150
    ids = np.arange(n, dtype=np.int64)
    cl = np.repeat(np.arange(15, dtype=np.int64), n // 15)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x_mat = np.column_stack([x1, x2])
    rate = np.exp(0.6 * x1 - 0.4 * x2)
    raw_t = rng.exponential(scale=1.0 / rate)
    cens_t = rng.exponential(scale=1.8, size=n)
    duration = np.minimum(raw_t, cens_t)
    event = (raw_t <= cens_t).astype(np.float64)

    df = pd.DataFrame(
        {"id": ids, "cl": cl, "duration": duration, "event": event, "x1": x1, "x2": x2}
    )
    samp = so.infer.sample(df, unit="id", cluster="cl")

    est_xy_c = samp.cox_ph(duration, event, np.ascontiguousarray(x_mat), target_col=0, ties="efron")
    est_xy_f = samp.cox_ph(duration, event, np.asfortranarray(x_mat), target_col=0, ties="efron")
    est_form = samp.cox_ph_formula("x1 + x2", "duration", "event", term="x1", ties="efron")
    est_x2 = samp.cox_ph(duration, event, x_mat, target_col=1, ties="efron")

    assert math.isclose(est_xy_c.value, est_xy_f.value, rel_tol=1e-11)
    assert math.isclose(est_xy_c.value, est_form.value, rel_tol=1e-11)

    cph = lifelines.CoxPHFitter()
    cph.fit(
        df[["duration", "event", "x1", "x2"]],
        duration_col="duration",
        event_col="event",
        robust=True,
    )
    inf_hc0 = est_xy_c.infer("hc0")
    assert math.isclose(inf_hc0.estimate, float(cph.params_["x1"]), rel_tol=1e-7, abs_tol=1e-7)
    assert math.isclose(
        inf_hc0.std_error, float(cph.standard_errors_["x1"]), rel_tol=1e-5, abs_tol=1e-5
    )

    # Paired difference (beta_1 - beta_2) vs live R `survival::coxph(..., robust=TRUE)`
    inf_diff = (est_xy_c - est_x2).infer("hc0")
    assert math.isclose(
        inf_diff.estimate, float(cph.params_["x1"] - cph.params_["x2"]), rel_tol=1e-7
    )
    assert inf_diff.std_error > 0.0
    if shutil.which("Rscript") is not None:
        r_script = """
if (!requireNamespace("survival", quietly = TRUE)) quit(status = 0)
lines <- readLines("stdin", warn = FALSE)
d <- read.csv(text = paste(lines, collapse = "\\n"))
fit <- survival::coxph(survival::Surv(duration, event) ~ x1 + x2, data = d, ties = "efron", robust = TRUE)
cvec <- c(1, -1)
cat(sprintf("%.17g\\n", sqrt(as.numeric(t(cvec) %*% fit$var %*% cvec))))
"""
        proc = subprocess.run(
            ["Rscript", "--vanilla", "-e", r_script],
            input=df[["duration", "event", "x1", "x2"]].to_csv(index=False),
            text=True,
            capture_output=True,
            check=True,
        )
        if proc.stdout.strip():
            r_diff_se = float(proc.stdout.strip())
            assert math.isclose(inf_diff.std_error, r_diff_se, rel_tol=1e-11, abs_tol=1e-11)

    # Time-varying Cox PH vs lifelines.CoxTimeVaryingFitter
    rows = []
    for subj in range(60):
        t_mid = float(rng.uniform(0.3, 1.2))
        t_end = t_mid + float(rng.uniform(0.3, 1.5))
        z_a = float(rng.normal())
        z_b = float(rng.normal())
        ev_end = 1.0 if rng.uniform() < 0.7 else 0.0
        rows.append((subj, 0.0, t_mid, 0.0, z_a, z_b))
        rows.append((subj, t_mid, t_end, ev_end, z_a + 0.4, z_b - 0.2))
    tv_df = pd.DataFrame(rows, columns=["subj", "start", "stop", "event", "z1", "z2"])
    tv_samp = so.infer.sample_from_ids(np.arange(len(tv_df), dtype=np.int64))
    est_tv = tv_samp.cox_time_varying(
        tv_df["start"].to_numpy(),
        tv_df["stop"].to_numpy(),
        tv_df["event"].to_numpy(),
        tv_df[["z1", "z2"]].to_numpy(),
        tv_df["subj"].to_numpy(dtype=np.int64),
        target_col=0,
        ties="efron",
    )
    ctv = lifelines.CoxTimeVaryingFitter()
    ctv.fit(tv_df, id_col="subj", start_col="start", stop_col="stop", event_col="event")
    assert math.isclose(est_tv.value, float(ctv.params_["z1"]), rel_tol=1e-6, abs_tol=1e-6)
    assert est_tv.infer("hc0").std_error > 0.0

    # Adversarial NaN rejection
    dur_bad = duration.copy()
    dur_bad[2] = np.nan
    with pytest.raises(so.StatOxideError):
        samp.cox_ph(dur_bad, event, x_mat, target_col=0)
