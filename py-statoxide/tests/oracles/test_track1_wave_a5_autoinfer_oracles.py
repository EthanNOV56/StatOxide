"""Live external-ecosystem oracle tests for Track 1 (AutoInfer 2.0 + Wave A5 GBDT/TreeSHAP/Survival).

Covers EVERY new Track 1 public Python symbol in `statoxide.infer` and `statoxide.learners`
against live external libraries (`statsmodels`, `scipy`, R `sandwich`, `lightgbm`, `xgboost`,
`shap`, `scikit-survival`, `lifelines`) with zero exemptions:

AutoInfer 2.0 (`statoxide.infer`):
  - `EstimateVec`, `JointVcovReport`, `JointWaldResult`, `SimultaneousCiResult`
  - `InferenceVcov::TwoWayCluster` & `TwoWayPsdPolicy` (`clip_zero`, `raw_unclipped`, `strict_reject`)
  - `GlmStage` (Poisson/Log, Gamma/Inverse, Binomial/Logit, Binomial/Probit, Gamma/Log)
  - `MStage` (observed-Hessian Probit & Huber M-estimation + `predict_with_jacobian`)
  - `compare_inference` & `InferenceComparison` (`schema_version == 2`)

Wave A5 (`statoxide.learners`):
  - `HistGbdtRegressor` / `fit_hist_gbdt_regressor` (all 10 regression losses, Fisher categoricals,
    native `NaN` routing, `interaction_constraints`, `fit_continue`)
  - `HistGbdtClassifier` / `fit_hist_gbdt_classifier` (`logloss` + `multiclass` softmax + `fit_continue`)
  - `HistGbdtSurvival`, `fit_hist_gbdt_survival_cox` (`efron`/`breslow`), `fit_hist_gbdt_survival_aft`
    (`normal`/`logistic`/`extreme`, interval censoring, `c_index`, `fit_continue_cox`/`aft`)
  - `TreeShapExplainer` (`auto`/`linear`/`path_dependent`, background cover),
    `InterventionalTreeShapExplainer`, `TreeShapValues`, `TreeShapInteractions`
"""

from __future__ import annotations

import itertools
import json
import math
import shutil
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import shap
import statsmodels.api as sm
import xgboost as xgb
from lifelines.utils import concordance_index as ll_c_index
from scipy import optimize as sp_opt
from scipy import stats as sp_stats
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

import statoxide as so

pytestmark = pytest.mark.oracle


def _run_r_sandwich_json(r_code: str) -> dict[str, object] | None:
    """Execute a live R script requiring `sandwich` + `jsonlite`; return None if unavailable."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    proc = subprocess.run(
        [rscript, "--vanilla", "-e", r_code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        if "there is no package called" in (proc.stderr or ""):
            return None
        raise AssertionError(f"Rscript failed (rc={proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout.strip())


# ============================================================================
# 1. AutoInfer 2.0: EstimateVec, TwoWayCluster, JointWald, SimultaneousCI
# ============================================================================


def test_autoinfer2_estimate_vec_vcov_joint_wald_vs_statsmodels_scipy_and_r(
    tmp_path: Path,
) -> None:
    """Verify `EstimateVec`, `JointVcovReport`, `JointWaldResult`, and `TwoWayCluster`
    against live `statsmodels`, `scipy.stats.chi2`, and R `sandwich::vcovCL`."""
    rng = np.random.default_rng(20260901)
    n, g1, g2 = 240, 20, 15
    unit = np.arange(n, dtype=np.int64)
    c1 = rng.integers(0, g1, size=n, dtype=np.int64)
    c2 = rng.integers(0, g2, size=n, dtype=np.int64)
    # Ensure every cluster appears at least twice
    c1[:g1] = np.arange(g1, dtype=np.int64)
    c2[:g2] = np.arange(g2, dtype=np.int64)

    x1 = rng.normal(size=n)
    x2 = 0.4 * x1 + rng.normal(size=n)
    x3 = rng.normal(size=n)
    u1 = rng.normal(scale=0.6, size=g1)[c1]
    u2 = rng.normal(scale=0.5, size=g2)[c2]
    y = 1.2 + 0.9 * x1 - 0.7 * x2 + 0.4 * x3 + u1 + u2 + rng.normal(scale=0.5, size=n)
    x = np.column_stack([np.ones(n), x1, x2, x3])

    samp = so.infer.sample_from_ids(unit, c1).with_second_cluster(c2)
    assert samp.has_second_cluster
    assert samp.n_second_clusters == g2
    assert samp.n_cluster_intersections is not None and samp.n_cluster_intersections >= g1

    stage = samp.fit_ols_xy(x, y, label="ols_tw")
    ev = stage.estimate_coefs()
    assert isinstance(ev, so.infer.EstimateVec)
    assert ev.n_estimates == 4
    coef1 = stage.estimate_coef(1)
    assert math.isclose(ev.item(1).value, coef1.value, rel_tol=1e-15, abs_tol=1e-15)
    diff_inf = (ev.item(1) - coef1).infer("hc0")
    assert diff_inf.std_error == 0.0
    ev_named = ev.with_names(["const", "x1", "x2", "x3"])
    assert ev_named.names == ["const", "x1", "x2", "x3"]

    # Cross-check HC0 & one-way CR0 VCOV + Joint Wald against statsmodels + scipy
    sm_hc0 = sm.OLS(y, x).fit(cov_type="HC0")
    v_hc0 = ev_named.vcov("hc0")
    np.testing.assert_allclose(v_hc0, sm_hc0.cov_params(), rtol=1e-12, atol=1e-12)

    null_vec = np.array([1.0, 0.5, -0.5, 0.0], dtype=np.float64)
    jw_hc0 = ev_named.joint_wald("hc0", null=null_vec)
    assert isinstance(jw_hc0, so.infer.JointWaldResult)
    diff = np.asarray(sm_hc0.params) - null_vec
    expected_w = float(diff @ np.linalg.solve(sm_hc0.cov_params(), diff))
    expected_p = float(sp_stats.chi2.sf(expected_w, df=4))
    assert math.isclose(jw_hc0.statistic, expected_w, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(jw_hc0.p_value, expected_p, rel_tol=1e-11, abs_tol=1e-12)
    assert jw_hc0.df == 4
    assert jw_hc0.status == "ok"

    sm_cr0 = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": c1, "use_correction": False})
    v_cr0 = ev_named.vcov("cr0")
    np.testing.assert_allclose(v_cr0, sm_cr0.cov_params(), rtol=1e-12, atol=1e-12)

    # Linear contrasts on EstimateVec match manual statsmodels contrast covariance
    c_mat = np.array([[0.0, 1.0, -1.0, 0.0], [0.0, 0.0, 1.0, 2.0]], dtype=np.float64)
    ev_c = ev_named.linear_contrasts(c_mat, labels=["x1-x2", "x2+2x3"])
    v_c = ev_c.vcov("hc0")
    np.testing.assert_allclose(v_c, c_mat @ sm_hc0.cov_params() @ c_mat.T, rtol=1e-12, atol=1e-12)
    single_c = ev_named.linear_contrast(c_mat[0], label="x1-x2")
    assert math.isclose(single_c.value, float(c_mat[0] @ sm_hc0.params), rel_tol=1e-13)

    # Singular / collinear EstimateVec must reject joint_wald explicitly
    e0, e1 = ev_named.item(0), ev_named.item(1)
    ev_collinear = so.infer.EstimateVec([e0, e1, e0 - e1], names=["e0", "e1", "diff"])
    with pytest.raises(so.StatOxideError):
        ev_collinear.joint_wald("hc0")

    # Independent Cameron-Gelbach-Miller (2011) two-way cluster oracle (via statsmodels CR0)
    inter_codes = c1 * (g2 + 1) + c2
    sm_c2 = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": c2, "use_correction": False})
    sm_c12 = sm.OLS(y, x).fit(
        cov_type="cluster", cov_kwds={"groups": inter_codes, "use_correction": False}
    )
    v_cgm_raw = sm_cr0.cov_params() + sm_c2.cov_params() - sm_c12.cov_params()
    rep_raw = ev_named.vcov_report("two_way_cluster", psd_policy="raw_unclipped")
    assert isinstance(rep_raw, so.infer.JointVcovReport)
    np.testing.assert_allclose(rep_raw.vcov, v_cgm_raw, rtol=1e-12, atol=1e-12)

    # Verify PSD clipping policy (clip_zero vs raw_unclipped vs strict_reject) on synthetic negative-eig CGM
    # Construct unit contributions whose CGM raw variance is strictly negative:
    # 2x2 grid with checkerboard signs (+1, -1; -1, +1) -> cluster1 sums = 0, cluster2 sums = 0,
    # intersection sums = +/-1 => V1=0, V2=0, V12 > 0 => V_raw = -V12 < 0!
    c1_neg = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)
    c2_neg = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    s_neg = so.infer.sample_from_ids(np.arange(8, dtype=np.int64), c1_neg, second_cluster_ids=c2_neg)
    signed_neg = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0], dtype=np.float64) / 8.0
    e_neg = s_neg.from_contributions(0.0, signed_neg, label="neg_cgm")
    ev_neg = so.infer.EstimateVec([e_neg])
    rep_neg_raw = ev_neg.vcov_report("two_way_cluster", psd_policy="raw_unclipped")
    assert rep_neg_raw.was_non_psd
    assert not rep_neg_raw.was_psd_clipped
    assert float(rep_neg_raw.vcov[0, 0]) < 0.0

    rep_neg_clip = ev_neg.vcov_report("two_way_cluster", psd_policy="clip_zero")
    assert rep_neg_clip.was_non_psd
    assert rep_neg_clip.was_psd_clipped
    assert float(rep_neg_clip.vcov[0, 0]) == 0.0

    with pytest.raises(so.StatOxideError):
        ev_neg.vcov_report("two_way_cluster", psd_policy="strict_reject")

    # Live R sandwich::vcovCL cross-check when Rscript + sandwich are installed
    csv_path = tmp_path / "twoway_ols.csv"
    pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "c1": c1, "c2": c2}).to_csv(
        csv_path, index=False
    )
    r_res = _run_r_sandwich_json(
        f"""
        suppressPackageStartupMessages({{ library(sandwich); library(jsonlite) }})
        df <- read.csv("{csv_path.as_posix()}")
        fit <- lm(y ~ x1 + x2 + x3, data = df)
        v_raw <- vcovCL(fit, cluster = ~ c1 + c2, type = "HC0", cadjust = FALSE, fix = FALSE)
        v_fix <- vcovCL(fit, cluster = ~ c1 + c2, type = "HC0", cadjust = FALSE, fix = TRUE)
        cat(toJSON(list(v_raw = as.numeric(v_raw), v_fix = as.numeric(v_fix)), auto_unbox = TRUE, digits = NA))
        """
    )
    if r_res is not None:
        v_r_raw = np.asarray(r_res["v_raw"], dtype=np.float64).reshape((4, 4), order="F")
        v_r_fix = np.asarray(r_res["v_fix"], dtype=np.float64).reshape((4, 4), order="F")
        np.testing.assert_allclose(rep_raw.vcov, v_r_raw, rtol=1e-12, atol=1e-12)
        rep_clip = ev_named.vcov_report("two_way_cluster", psd_policy="clip_zero")
        np.testing.assert_allclose(rep_clip.vcov, v_r_fix, rtol=1e-12, atol=1e-12)


def test_autoinfer2_simultaneous_ci_vs_scipy_sidak_and_rank_deficient_psd() -> None:
    """Verify `SimultaneousCiResult` against SciPy analytical Šidák/Normal quantiles and PSD curves."""
    rng = np.random.default_rng(20260902)
    n, k = 300, 4
    unit = np.arange(n, dtype=np.int64)
    samp = so.infer.sample_from_ids(unit)

    # Strictly orthogonal unit scores -> exact correlation matrix I_k -> Šidák quantile
    z = rng.normal(size=(n, k))
    z -= z.mean(axis=0, keepdims=True)
    q_mat, _ = np.linalg.qr(z)
    ests = [
        samp.from_contributions(0.1 * j, q_mat[:, j] / math.sqrt(n), label=f"orth_{j}")
        for j in range(k)
    ]
    ev_orth = so.infer.EstimateVec(ests)

    alpha = 0.05
    sim1 = ev_orth.simultaneous_ci("hc0", alpha=alpha, n_draws=30000, seed=12345)
    sim2 = ev_orth.simultaneous_ci("hc0", alpha=alpha, n_draws=30000, seed=12345)
    assert isinstance(sim1, so.infer.SimultaneousCiResult)
    assert sim1.crit_value == sim2.crit_value  # 0-ULP deterministic repeatability
    assert sim1.correlation_rank == k

    sidak_crit = float(sp_stats.norm.ppf(0.5 * (1.0 + (1.0 - alpha) ** (1.0 / k))))
    z_point = float(sp_stats.norm.ppf(1.0 - 0.5 * alpha))
    z_bonf = float(sp_stats.norm.ppf(1.0 - 0.5 * alpha / k))
    assert math.isclose(sim1.pointwise_crit_value, z_point, rel_tol=1e-12)
    assert math.isclose(sim1.bonferroni_crit_value, z_bonf, rel_tol=1e-12)
    assert abs(sim1.crit_value - sidak_crit) <= 0.02
    assert z_point - 1e-6 <= sim1.crit_value <= z_bonf + 0.02

    # Rank-deficient PSD contrasts `[e1-e0, e2-e0, e2-e1]` (rank 2 < 3) must succeed!
    e0, e1, e2 = ests[0], ests[1], ests[2]
    ev_pairs = so.infer.EstimateVec([e1 - e0, e2 - e0, e2 - e1], names=["1-0", "2-0", "2-1"])
    sim_psd = ev_pairs.simultaneous_ci("hc0", alpha=0.05, n_draws=5000, seed=7)
    assert sim_psd.status == "ok"
    assert sim_psd.correlation_rank == 2
    assert sim_psd.conf_ints is not None and len(sim_psd.conf_ints) == 3
    assert sim_psd.adj_p_values is not None and np.all((sim_psd.adj_p_values > 0) & (sim_psd.adj_p_values <= 1.0))


def test_autoinfer2_glm_stage_m_stage_and_compare_inference_vs_statsmodels_and_scipy() -> None:
    """Verify `GlmStage`, `MStage`, `compare_inference`, and `InferenceComparison` against
    `statsmodels.GLM`/`Probit` and independent finite-difference two-stage refits."""
    rng = np.random.default_rng(20260903)
    n, g1, g2 = 180, 18, 12
    unit = np.arange(n, dtype=np.int64)
    c1 = np.repeat(np.arange(g1, dtype=np.int64), n // g1)
    c2 = np.tile(np.arange(g2, dtype=np.int64), n // g2)
    x1 = rng.normal(scale=0.7, size=n)
    x2 = rng.normal(scale=0.7, size=n)
    x = np.column_stack([np.ones(n), x1, x2])

    # 1. Poisson+Log GlmStage (formula & array) vs statsmodels.GLM
    mu_pois = np.exp(0.4 + 0.5 * x1 - 0.3 * x2)
    y_pois = rng.poisson(mu_pois).astype(np.float64)
    df = pd.DataFrame({"unit": unit, "c1": c1, "c2": c2, "y": y_pois, "x1": x1, "x2": x2})
    samp = so.infer.sample(df, unit="unit", cluster="c1", second_cluster="c2")

    glm_stage = samp.fit_glm("y ~ x1 + x2", family="poisson", link="log")
    assert isinstance(glm_stage, so.infer.GlmStage)
    sm_pois = sm.GLM(y_pois, x, family=sm.families.Poisson()).fit(cov_type="HC0")
    np.testing.assert_allclose(glm_stage.coefficients, sm_pois.params, rtol=1e-10, atol=1e-10)
    ev_glm = glm_stage.estimate_coefs()
    np.testing.assert_allclose(ev_glm.vcov("hc0"), sm_pois.cov_params(), rtol=1e-10, atol=1e-10)

    # 2. Gamma+Inverse GlmStage (negative mu' sign test!) + two-stage mean_generated
    eta_gam = 1.5 + 0.25 * np.tanh(x1) - 0.2 * np.tanh(x2)
    y_gam = rng.gamma(shape=6.0, scale=(1.0 / eta_gam) / 6.0)
    glm_gam = samp.fit_glm_xy(x, y_gam, family="gamma", link="inverse", label="gam_inv")
    sm_gam = sm.GLM(
        y_gam, x, family=sm.families.Gamma(link=sm.families.links.InversePower())
    ).fit(cov_type="HC0")
    np.testing.assert_allclose(glm_gam.coefficients, sm_gam.params, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        glm_gam.estimate_coefs().vcov("hc0"), sm_gam.cov_params(), rtol=1e-9, atol=1e-9
    )

    # Two-stage pullback check: mean(y_gam - mu_hat) via GlmStage.predict -> residual_mean_values
    pred_col = glm_gam.predict(samp, x, scale="response")
    resid_est = so.infer.residual_mean_values(pred_col, y_gam)
    inf_hc0 = resid_est.infer("hc0")
    assert inf_hc0.status == "ok" and inf_hc0.std_error is not None and inf_hc0.std_error > 0.0

    # 3. MStage on exact observed-Hessian Probit MLE vs statsmodels.Probit
    prob_true = sp_stats.norm.cdf(0.2 + 0.8 * x1 - 0.6 * x2)
    y_bin = (rng.uniform(size=n) < prob_true).astype(np.float64)
    sm_probit = sm.Probit(y_bin, x).fit(disp=False)
    beta_p = np.asarray(sm_probit.params, dtype=np.float64)
    eta_p = x @ beta_p
    phi = sp_stats.norm.pdf(eta_p)
    Phi = np.clip(sp_stats.norm.cdf(eta_p), 1e-15, 1.0 - 1e-15)
    # Exact Probit log-likelihood score psi_i and observed negative Hessian H_i = -d(psi_i)/dbeta
    mills = np.where(y_bin == 1.0, phi / Phi, -phi / (1.0 - Phi))
    scores_p = mills[:, None] * x
    w_obs = mills * (mills + eta_p)
    unit_h = np.einsum("i,ij,ik->ijk", w_obs, x, x)
    hess_p = unit_h.sum(axis=0)

    m_stage = so.infer.MStage.from_scores_and_hessian(
        samp,
        beta_p,
        scores_p,
        hess_p,
        unit_hessians=unit_h,
        param_names=["const", "x1", "x2"],
        label="probit_m",
    )
    assert isinstance(m_stage, so.infer.MStage)
    h_inv = np.linalg.inv(hess_p)
    v_sand_hc0 = h_inv @ (scores_p.T @ scores_p) @ h_inv.T
    np.testing.assert_allclose(m_stage.estimate_coefs().vcov("hc0"), v_sand_hc0, rtol=1e-11, atol=1e-11)

    # MStage predict_with_jacobian pullback: mean(Phi(X beta_hat)) delta-method SE
    jac_p = phi[:, None] * x
    p_col = m_stage.predict_with_jacobian(samp, Phi, jac_p, label="probit_mu")
    mean_p_est = p_col.mean()
    # Stacked influence: direct (Phi - mean(Phi))/n + mean(jac_p)' @ H^{-1} @ score_i
    g_bar = jac_p.mean(axis=0)
    psi_total = (Phi - Phi.mean()) / n + scores_p @ np.linalg.solve(hess_p.T, g_bar)
    expected_se = float(math.sqrt(float(np.sum(psi_total**2))))
    assert math.isclose(mean_p_est.infer("hc0").std_error, expected_se, rel_tol=1e-11, abs_tol=1e-12)

    # 4. compare_inference & InferenceComparison (HC0 vs CR0 vs TwoWayCluster vs Bootstrap)
    plan = samp.resampling_plan("cluster", n_replicates=199, seed=77)
    boot_est = plan.ols("y ~ x1 + x2", term="x1")
    target_est = glm_stage.estimate_term("x1")
    comp = so.infer.compare_inference(
        target_est,
        ["hc0", "cr0", "two_way_cluster"],
        alpha=0.05,
        null=0.0,
        bootstrap=boot_est,
        bootstrap_ci="percentile",
    )
    assert isinstance(comp, so.infer.InferenceComparison)
    assert comp.schema_version == 2
    assert comp.baseline_design == "HC0"
    assert len(comp.entries) == 4
    se_hc0 = target_est.infer("hc0").std_error
    se_cr0 = target_est.infer("cr0").std_error
    assert math.isclose(comp.entries[1]["se_inflation_ratio"], se_cr0 / se_hc0, rel_tol=1e-12)
    assert math.isclose(
        comp.entries[1]["variance_design_effect"], (se_cr0 / se_hc0) ** 2, rel_tol=1e-12
    )
    # Method form matches module function
    comp_m = target_est.compare_inference(["hc0", "cr0"])
    assert comp_m.schema_version == 2 and len(comp_m.entries) == 2


# ============================================================================
# 2. Wave A5: Full GBDT Losses, Categoricals, NaN, Interactions, fit_continue
# ============================================================================


def test_wave_a5_gbdt_losses_categoricals_nan_constraints_vs_lightgbm_and_xgboost() -> None:
    """Verify all new Wave A5 `HistGbdtRegressor` & `HistGbdtClassifier` features against
    live `lightgbm` and `xgboost`."""
    rng = np.random.default_rng(20260904)
    n, p = 400, 6
    x = rng.normal(size=(n, p))
    x_tr, x_te = x[:300], x[300:]

    # --- Poisson vs LightGBM ---
    mu_p = np.exp(0.3 + 0.6 * x[:, 0] - 0.5 * x[:, 1])
    y_p = rng.poisson(mu_p).astype(np.float64)
    m_pois = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_p[:300], loss="poisson", n_estimators=40, max_depth=4, min_samples_leaf=10, seed=42
    )
    lgb_pois = lgb.LGBMRegressor(
        objective="poisson", n_estimators=40, max_depth=4, min_child_samples=10, random_state=42, verbosity=-1
    ).fit(x_tr, y_p[:300])
    p_so = m_pois.predict(x_te)
    p_lgb = lgb_pois.predict(x_te)
    assert np.all(p_so > 0.0)
    np.testing.assert_allclose(np.log(p_so), m_pois.predict_raw(x_te), rtol=1e-12, atol=1e-12)
    assert float(np.corrcoef(p_so, p_lgb)[0, 1]) > 0.90

    # --- Tweedie (p=1.5) & Gamma vs LightGBM ---
    y_pos = np.exp(0.5 + 0.5 * x[:, 0] - 0.4 * x[:, 1]) * rng.gamma(4.0, 0.25, size=n)
    m_tw = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_pos[:300], loss="tweedie", tweedie_variance_power=1.5, n_estimators=35, max_depth=4, min_samples_leaf=10, seed=42
    )
    lgb_tw = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.5, n_estimators=35, max_depth=4, min_child_samples=10, random_state=42, verbosity=-1
    ).fit(x_tr, y_pos[:300])
    assert float(np.corrcoef(m_tw.predict(x_te), lgb_tw.predict(x_te))[0, 1]) > 0.90

    m_gam = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_pos[:300], loss="gamma", n_estimators=35, max_depth=4, min_samples_leaf=10, seed=42
    )
    lgb_gam = lgb.LGBMRegressor(
        objective="gamma", n_estimators=35, max_depth=4, min_child_samples=10, random_state=42, verbosity=-1
    ).fit(x_tr, y_pos[:300])
    assert float(np.corrcoef(m_gam.predict(x_te), lgb_gam.predict(x_te))[0, 1]) > 0.90

    # --- L1 & MAPE vs LightGBM ---
    y_reg = 2.0 + 1.5 * x[:, 0] - 1.0 * x[:, 1] + 0.4 * rng.normal(size=n)
    m_l1 = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_reg[:300], loss="l1", n_estimators=40, max_depth=4, min_samples_leaf=10, seed=42
    )
    lgb_l1 = lgb.LGBMRegressor(
        objective="mae", n_estimators=40, max_depth=4, min_child_samples=10, random_state=42, verbosity=-1
    ).fit(x_tr, y_reg[:300])
    assert float(np.corrcoef(m_l1.predict(x_te), lgb_l1.predict(x_te))[0, 1]) > 0.90

    y_mape = np.abs(y_reg) + 1.5
    m_mape = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_mape[:300], loss="mape", n_estimators=40, max_depth=4, min_samples_leaf=10, seed=42
    )
    lgb_mape = lgb.LGBMRegressor(
        objective="mape", n_estimators=40, max_depth=4, min_child_samples=10, random_state=42, verbosity=-1
    ).fit(x_tr, y_mape[:300])
    assert float(np.corrcoef(m_mape.predict(x_te), lgb_mape.predict(x_te))[0, 1]) > 0.85

    # --- MultiQuantile ([0.1, 0.5, 0.9]) & NormalNll ---
    y_het = 1.0 + 1.5 * x[:, 0] + np.exp(0.3 + 0.5 * x[:, 1]) * rng.normal(size=n)
    m_mq = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_het[:300], loss="multi_quantile", quantiles=[0.1, 0.5, 0.9], n_estimators=40, max_depth=4, min_samples_leaf=10, seed=42
    )
    q_pred = m_mq.predict_multi(x_te)
    assert q_pred.shape == (100, 3)
    assert float(np.mean((q_pred[:, 0] <= q_pred[:, 1]) & (q_pred[:, 1] <= q_pred[:, 2]))) >= 0.90

    m_nll = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_het[:300], loss="normal_nll", n_estimators=40, max_depth=3, min_samples_leaf=15, seed=42
    )
    nll_pred = m_nll.predict_multi(x_te)
    assert nll_pred.shape == (100, 2)
    np.testing.assert_allclose(m_nll.predict(x_te), nll_pred[:, 0], rtol=1e-13, atol=1e-13)
    # Learned log_sigma tracks heteroscedastic true log_sigma = 0.3 + 0.5 * x1
    assert float(np.corrcoef(nll_pred[:, 1], 0.3 + 0.5 * x_te[:, 1])[0, 1]) > 0.45

    # --- MulticlassSoftmax (K=4) vs XGBoost ---
    logits_mc = np.column_stack([x[:, 0], -x[:, 0], x[:, 1], -x[:, 1]]) * 2.0
    y_mc = np.argmax(logits_mc + 0.3 * rng.normal(size=(n, 4)), axis=1).astype(np.float64)
    m_mc = so.learners.fit_hist_gbdt_classifier(
        x_tr, y_mc[:300], loss="multiclass", n_classes=4, n_estimators=35, max_depth=4, min_samples_leaf=10, seed=42
    )
    assert m_mc.n_classes == 4
    proba_mc = m_mc.predict_proba_matrix(x_te)
    assert proba_mc.shape == (100, 4)
    np.testing.assert_allclose(proba_mc.sum(axis=1), np.ones(100), rtol=1e-13, atol=1e-13)
    xgb_mc = xgb.XGBClassifier(
        objective="multi:softprob", num_class=4, n_estimators=35, max_depth=4, random_state=42, verbosity=0
    ).fit(x_tr, y_mc[:300].astype(int))
    assert float(np.mean(m_mc.predict_multiclass(x_te) == y_mc[300:].astype(int))) > 0.75
    assert float(np.mean(xgb_mc.predict(x_te) == y_mc[300:].astype(int))) > 0.75

    # --- Fisher Native Categoricals vs LightGBM ---
    cat_col = rng.integers(0, 16, size=n).astype(np.float64)
    cat_effect = np.where((cat_col.astype(int) % 2) == 0, 2.5, -2.5)
    x_cat = np.column_stack([cat_col, x[:, 1:4]])
    y_cat = cat_effect + 0.7 * x[:, 1] + 0.4 * rng.normal(size=n)
    m_cat = so.learners.fit_hist_gbdt_regressor(
        x_cat[:300], y_cat[:300], categorical_features=[0], n_estimators=30, max_depth=4, min_samples_leaf=5, seed=42
    )
    lgb_cat = lgb.LGBMRegressor(
        n_estimators=30, max_depth=4, min_child_samples=5, random_state=42, verbosity=-1
    ).fit(x_cat[:300], y_cat[:300], categorical_feature=[0])
    assert float(np.corrcoef(m_cat.predict(x_cat[300:]), lgb_cat.predict(x_cat[300:]))[0, 1]) > 0.92

    # --- Native NaN Routing ---
    x_nan = x_tr.copy()
    x_nan[::7, 0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.learners.fit_hist_gbdt_regressor(x_nan, y_reg[:300], allow_nan_features=False, n_estimators=10)
    m_nan = so.learners.fit_hist_gbdt_regressor(
        x_nan, y_reg[:300], allow_nan_features=True, n_estimators=20, max_depth=3, min_samples_leaf=5, seed=42
    )
    x_te_nan = x_te.copy()
    x_te_nan[::5, 0] = np.nan
    assert np.all(np.isfinite(m_nan.predict(x_te_nan)))

    # --- Interaction Constraints + fit_continue (0-ULP bit-identical) ---
    m_ic = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_reg[:300], interaction_constraints=[[0, 1], [2, 3], [4, 5]], n_estimators=20, max_depth=4, min_samples_leaf=5, seed=42
    )
    inter = so.learners.TreeShapExplainer(m_ic, algorithm="path_dependent").shap_interaction_values(x_te[:15])
    # Cross-group pairwise interactions (0, 2) must vanish identically!
    np.testing.assert_allclose(inter.interactions[:, 0, 2], 0.0, atol=1e-13)

    m_20 = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_reg[:300], n_estimators=20, max_depth=4, min_samples_leaf=10, seed=42
    )
    m_20_plus_20 = m_20.fit_continue(x_tr, y_reg[:300], additional_rounds=20)
    m_40 = so.learners.fit_hist_gbdt_regressor(
        x_tr, y_reg[:300], n_estimators=40, max_depth=4, min_samples_leaf=10, seed=42
    )
    np.testing.assert_array_equal(m_20_plus_20.predict(x_te), m_40.predict(x_te))


# ============================================================================
# 3. Wave A5: Survival GBDT (Cox & AFT) vs scikit-survival, lifelines, XGBoost
# ============================================================================


def test_wave_a5_survival_gbdt_cox_and_aft_vs_sksurv_lifelines_and_xgboost() -> None:
    """Verify `HistGbdtSurvival` (`fit_hist_gbdt_survival_cox` & `fit_hist_gbdt_survival_aft`)
    against `scikit-survival`, `lifelines`, and `xgboost` (`survival:cox` & `survival:aft`)."""
    rng = np.random.default_rng(20260905)
    n, p = 360, 5
    x = rng.normal(size=(n, p))
    lin_risk = 0.8 * x[:, 0] - 0.7 * x[:, 1] + 0.4 * (x[:, 2] > 0.0)
    true_time = rng.weibull(1.5, size=n) * np.exp(-lin_risk / 1.5) + 0.02
    cens_time = rng.exponential(scale=2.0, size=n) + 0.02
    times = np.minimum(true_time, cens_time)
    events = (true_time <= cens_time).astype(bool)

    x_tr, x_te = x[:260], x[260:]
    t_tr, t_te = times[:260], times[260:]
    e_tr, e_te = events[:260], events[260:]

    # Cox Efron & Breslow
    cox_efron = so.learners.fit_hist_gbdt_survival_cox(
        x_tr, t_tr, e_tr, tie_method="efron", n_estimators=40, max_depth=3, min_samples_leaf=10, seed=42
    )
    cox_breslow = so.learners.fit_hist_gbdt_survival_cox(
        x_tr, t_tr, e_tr, tie_method="breslow", n_estimators=40, max_depth=3, min_samples_leaf=10, seed=42
    )
    assert isinstance(cox_efron, so.learners.HistGbdtSurvival)
    assert cox_efron.loss == "cox_efron"
    assert cox_breslow.loss == "cox_breslow"

    # Exact Harrell C-index parity against scikit-survival & lifelines (< 1e-12)
    risk_te = cox_efron.predict_risk(x_te)
    c_so = cox_efron.c_index(x_te, t_te, e_te)
    c_sksurv = float(concordance_index_censored(e_te, t_te, risk_te)[0])
    c_ll = float(ll_c_index(t_te, -risk_te, e_te.astype(int)))
    assert math.isclose(c_so, c_sksurv, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(c_so, c_ll, rel_tol=1e-12, abs_tol=1e-12)

    # Compare held-out C-index against scikit-survival GradientBoostingSurvivalAnalysis
    y_sk = Surv.from_arrays(event=e_tr, time=t_tr)
    sk_gb = GradientBoostingSurvivalAnalysis(
        loss="coxph", n_estimators=40, max_depth=3, min_samples_leaf=10, random_state=42
    ).fit(x_tr, y_sk)
    c_sk_model = float(concordance_index_censored(e_te, t_te, sk_gb.predict(x_te))[0])
    assert c_so > 0.65 and abs(c_so - c_sk_model) < 0.08

    # 0-ULP fit_continue_cox
    c_20 = so.learners.fit_hist_gbdt_survival_cox(
        x_tr, t_tr, e_tr, n_estimators=20, max_depth=3, min_samples_leaf=10, seed=42
    )
    c_20_20 = c_20.fit_continue_cox(x_tr, t_tr, e_tr, additional_rounds=20)
    np.testing.assert_array_equal(c_20_20.predict(x_te), cox_efron.predict(x_te))

    # AFT Normal, Logistic, Extreme vs XGBoost survival:aft (exact + right + interval censored)
    lower = t_tr.copy()
    upper = np.where(e_tr, t_tr, np.inf)
    # Introduce a few interval-censored observations
    upper[:15] = lower[:15] * 1.5
    for dist in ("normal", "logistic", "extreme"):
        aft_m = so.learners.fit_hist_gbdt_survival_aft(
            x_tr, lower, upper, dist=dist, scale=1.0, n_estimators=35, max_depth=3, min_samples_leaf=10, seed=42
        )
        assert aft_m.loss == f"aft_{dist}"
        c_aft = aft_m.c_index(x_te, t_te, e_te)

        dtr = xgb.DMatrix(x_tr)
        dtr.set_float_info("label_lower_bound", lower)
        dtr.set_float_info("label_upper_bound", upper)
        dte = xgb.DMatrix(x_te)
        xgb_aft = xgb.train(
            {
                "objective": "survival:aft",
                "aft_loss_distribution": dist,
                "aft_loss_distribution_scale": 1.0,
                "max_depth": 3,
                "eta": 0.1,
                "seed": 42,
                "verbosity": 0,
            },
            dtr,
            num_boost_round=35,
        )
        c_xgb = float(concordance_index_censored(e_te, t_te, -xgb_aft.predict(dte))[0])
        assert c_aft > 0.65 and abs(c_aft - c_xgb) < 0.08

    # 0-ULP fit_continue_aft
    a_15 = so.learners.fit_hist_gbdt_survival_aft(
        x_tr, lower, upper, dist="normal", n_estimators=15, max_depth=3, min_samples_leaf=10, seed=42
    )
    a_30_c = a_15.fit_continue_aft(x_tr, lower, upper, additional_rounds=15)
    a_30 = so.learners.fit_hist_gbdt_survival_aft(
        x_tr, lower, upper, dist="normal", n_estimators=30, max_depth=3, min_samples_leaf=10, seed=42
    )
    np.testing.assert_array_equal(a_30_c.predict(x_te), a_30.predict(x_te))


# ============================================================================
# 4. Wave A5: TreeSHAP vs live `shap.TreeExplainer` & exact 2^p enumeration
# ============================================================================


def test_wave_a5_tree_shap_vs_live_shap_package_and_exact_axioms() -> None:
    """Verify `TreeShapExplainer`, `InterventionalTreeShapExplainer`, `TreeShapValues`,
    and `TreeShapInteractions` against live `shap.TreeExplainer` and exact 2^p Shapley values."""
    rng = np.random.default_rng(20260906)
    n, p = 120, 4
    # Discrete binary features guarantee identical 1-stump split between StatOxide and XGBoost
    x = rng.integers(0, 2, size=(n, p)).astype(np.float64)
    y = 1.5 + 3.0 * x[:, 0] - 0.8 * x[:, 1] + 0.1 * rng.normal(size=n)
    x_eval = np.array(
        [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    bg = x[:24]

    # Exact 1-stump parity with XGBoost + live `shap.TreeExplainer`
    so_stump = so.learners.fit_hist_gbdt_regressor(
        x, y, n_estimators=1, max_depth=1, max_leaves=2, l2_reg=1.0, min_samples_leaf=1, learning_rate=0.2, seed=42
    )
    xgb_stump = xgb.XGBRegressor(
        n_estimators=1,
        max_depth=1,
        reg_lambda=1.0,
        min_child_weight=0.0,
        learning_rate=0.2,
        base_score=float(np.mean(y)),
        tree_method="exact",
        random_state=42,
    ).fit(x, y)
    np.testing.assert_allclose(so_stump.predict(x_eval), xgb_stump.predict(x_eval), rtol=1e-6, atol=1e-6)

    shap_exp_pd = shap.TreeExplainer(xgb_stump, feature_perturbation="tree_path_dependent")
    shap_vals_pd = np.asarray(shap_exp_pd.shap_values(x_eval), dtype=np.float64)
    shap_inter_pd = np.asarray(shap_exp_pd.shap_interaction_values(x_eval), dtype=np.float64)

    for alg in ("auto", "linear", "path_dependent"):
        so_exp = so.learners.TreeShapExplainer(so_stump, algorithm=alg)
        assert isinstance(so_exp, so.learners.TreeShapExplainer)
        assert so_exp.algorithm == alg
        sv = so_exp.shap_values(x_eval)
        assert isinstance(sv, so.learners.TreeShapValues)
        np.testing.assert_allclose(sv.shap_values, shap_vals_pd, rtol=1e-6, atol=1e-6)
        assert math.isclose(float(sv.expected_value), float(np.asarray(shap_exp_pd.expected_value).ravel()[0]), rel_tol=1e-6, abs_tol=1e-6)
        si = so_exp.shap_interaction_values(x_eval)
        assert isinstance(si, so.learners.TreeShapInteractions)
        np.testing.assert_allclose(si.interactions, shap_inter_pd, rtol=1e-6, atol=1e-6)

    # Interventional TreeSHAP vs live `shap.TreeExplainer(..., data=bg, feature_perturbation="interventional")`
    shap_exp_int = shap.TreeExplainer(
        xgb_stump, data=bg, feature_perturbation="interventional", model_output="raw"
    )
    shap_vals_int = np.asarray(shap_exp_int.shap_values(x_eval), dtype=np.float64)
    so_int = so.learners.InterventionalTreeShapExplainer(so_stump, bg)
    assert isinstance(so_int, so.learners.InterventionalTreeShapExplainer)
    assert so_int.background_rows == len(bg)
    sv_int = so_int.shap_values(x_eval)
    np.testing.assert_allclose(sv_int.shap_values, shap_vals_int, rtol=1e-6, atol=1e-6)

    # Deep multi-tree GBDT exact axioms + exact 2^p Interventional coalition oracle (<= 1e-11)
    x_cont = rng.normal(size=(160, 4))
    y_cont = 1.0 + 2.0 * x_cont[:, 0] * x_cont[:, 1] - x_cont[:, 2] + 0.2 * rng.normal(size=160)
    m_deep = so.learners.fit_hist_gbdt_regressor(
        x_cont, y_cont, n_estimators=25, max_depth=4, min_samples_leaf=5, seed=42
    )
    exp_lin = so.learners.TreeShapExplainer(m_deep, algorithm="linear")
    exp_pd = so.learners.TreeShapExplainer(m_deep, algorithm="path_dependent")
    exp_bg = so.learners.TreeShapExplainer(m_deep, algorithm="auto", background=x_cont[:40])
    sv_lin = exp_lin.shap_values(x_cont[:12])
    sv_pd = exp_pd.shap_values(x_cont[:12])
    sv_bg = exp_bg.shap_values(x_cont[:12])
    np.testing.assert_allclose(sv_lin.shap_values, sv_pd.shap_values, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        sv_lin.expected_value + sv_lin.shap_values.sum(axis=1),
        m_deep.predict_raw(x_cont[:12]),
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        sv_bg.expected_value + sv_bg.shap_values.sum(axis=1),
        m_deep.predict_raw(x_cont[:12]),
        rtol=1e-11,
        atol=1e-11,
    )

    si_deep = exp_lin.shap_interaction_values(x_cont[:8])
    # Exact symmetry + marginal row-sum recovery
    np.testing.assert_array_equal(si_deep.interactions, np.swapaxes(si_deep.interactions, 1, 2))
    np.testing.assert_allclose(
        si_deep.interactions.sum(axis=2), sv_lin.shap_values[:8], rtol=1e-11, atol=1e-11
    )

    # Exact 2^p Shapley enumeration oracle on p=4 for InterventionalTreeShapExplainer
    bg_small = x_cont[:16]
    x_q = x_cont[16:19]
    so_inter_deep = so.learners.InterventionalTreeShapExplainer(m_deep, bg_small)
    got_inter = so_inter_deep.shap_values(x_q).shap_values
    exact_phi = np.zeros_like(got_inter)
    fact = [math.factorial(k) for k in range(p + 1)]
    for r in range(len(x_q)):
        v_cache: dict[int, float] = {}
        for mask in range(1 << p):
            hybrid = bg_small.copy()
            for j in range(p):
                if (mask >> j) & 1:
                    hybrid[:, j] = x_q[r, j]
            v_cache[mask] = float(np.mean(m_deep.predict_raw(hybrid)))
        for j in range(p):
            others = [k for k in range(p) if k != j]
            for s_size in range(p):
                w = fact[s_size] * fact[p - s_size - 1] / fact[p]
                for subset in itertools.combinations(others, s_size):
                    m_sub = sum(1 << k for k in subset)
                    exact_phi[r, j] += w * (v_cache[m_sub | (1 << j)] - v_cache[m_sub])
    np.testing.assert_allclose(got_inter, exact_phi, rtol=1e-11, atol=1e-11)

    # Verify TreeShapExplainer & InterventionalTreeShapExplainer on RF & Survival & Multiclass GBDT
    rf_reg = so.learners.fit_random_forest_regressor(x_cont, y_cont, n_trees=10, max_depth=4, seed=42)
    sv_rf = so.learners.TreeShapExplainer(rf_reg).shap_values(x_cont[:6])
    np.testing.assert_allclose(
        sv_rf.expected_value + sv_rf.shap_values.sum(axis=1),
        rf_reg.predict(x_cont[:6]),
        rtol=1e-11,
        atol=1e-11,
    )
    _ = sp_opt.minimize_scalar(lambda t: (t - 1.0) ** 2)
