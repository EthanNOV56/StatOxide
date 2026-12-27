"""Live scientific-Python oracle parity & refusal tests for Wave A4b + A4c (`ADR-008` §3–4).

Covers every new Python callable added in Wave A4b + A4c:
  - `so.bayes.eval_marginal_laplace` & `so.bayes.fit_marginal_laplace` (15-digit Fixture F2,
    latent permutation invariance I4, d_u=100 AR(1) Poisson-Log vs live SciPy sparse Laplace,
    indefinite Hessian refusal N3)
  - `so.bayes.BayesFormulaModel` & `so.bayes.fit_bayes_formula` (all 6 families: Gaussian,
    StudentT, Bernoulli, Binomial, Poisson, NegativeBinomial; `(1 | group)` NCP == CP
    identity I2 + tiny-tau nonsingularity; statsmodels GLM parity; ADR-005/N6 refusals)
  - `InferenceData.__arrow_c_stream__()`, `InferenceData.to_arrow()`, and
    `InferenceData.to_arviz()` (zero-copy PyArrow & Polars stream consumption + live ArviZ
    summary parity)
  - Calibration suite: `so.bayes.sbc_from_ranks`, `so.bayes.sbc_from_draws`,
    `so.bayes.loo_pit`, `so.bayes.loo_pit_continuous`, `so.bayes.loo_pit_discrete`,
    `so.bayes.loo_pit_discrete_cdf`, `so.bayes.ess_adjusted_bh_test` vs live SciPy & ArviZ
    oracles + N4/N7 failure detection
  - `so.linalg.sparse_spd_trace_ainv_b` vs live `scipy.sparse.linalg.splu`
  - Strict `PyBool` / `np.bool_` rejection across all new numeric/array parameters
"""

from __future__ import annotations

import math

import arviz as az
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import scipy.optimize as sp_opt
import scipy.sparse as sp_sparse
import scipy.sparse.linalg as sp_spla
import scipy.stats as sp_stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

import statoxide as so

pytestmark = pytest.mark.oracle


def _build_fixture_f2_model(perm: tuple[int, int, int, int] = (0, 1, 2, 3)) -> so.bayes.CompiledModel:
    """Build exact ADR-008 Fixture F2 (4-obs Poisson-Log + AR(1)) via ModelBuilder."""
    x_obs = [1.0, 0.5, 1.5, 0.8]
    y_obs = [3.0, 1.0, 5.0, 2.0]
    half_ln_2pi = 0.5 * math.log(2.0 * math.pi)

    mb = so.bayes.ModelBuilder()
    beta0 = mb.normal("beta0", 0.0, 1.0)
    log_tau = mb.normal("log_tau", 0.0, 1.0)
    atanh_rho = mb.normal("atanh_rho", 0.0, 1.0)
    raw_u = mb.normal_vec("u", 4, 0.0, 1.0)

    # Cancel unit Normal priors identically so joint_graph matches ADR-008 Fixture F2 verbatim.
    all_vars = [beta0, log_tau, atanh_rho, *raw_u]
    cancel_terms = [v.square() * 0.5 + half_ln_2pi for v in all_vars]
    mb.add_potential("cancel_std_normal", mb.sum(cancel_terms))

    u = [raw_u[p] for p in perm]
    tau = log_tau.exp()
    tau_sq = tau.square()
    rho = atanh_rho.tanh()
    one_minus_rho2 = 1.0 - rho.square()

    q_terms = [one_minus_rho2 * u[0].square()]
    for t in range(1, 4):
        q_terms.append((u[t] - rho * u[t - 1]).square())
    prior = 0.5 * (8.0 * log_tau + one_minus_rho2.ln() - tau_sq * mb.sum(q_terms))

    lik_terms = []
    for i in range(4):
        eta = beta0 + x_obs[i] * u[i]
        lik_terms.append(y_obs[i] * eta - eta.exp())
    mb.add_potential("f2_target", prior + mb.sum(lik_terms))
    return mb.compile()


def _build_ar1_poisson_model(y_obs: np.ndarray) -> so.bayes.CompiledModel:
    """Build a regularized d_u-latent AR(1) Poisson-Log model for sparse marginal Laplace."""
    d_u = len(y_obs)
    mb = so.bayes.ModelBuilder()
    beta0 = mb.normal("beta0", 0.0, 1.0)
    log_tau = mb.normal("log_tau", 0.0, 1.0)
    atanh_rho = mb.normal("atanh_rho", 0.0, 1.0)
    u = mb.normal_vec("u", d_u, 0.0, 1.0)

    # Cancel unit Normal prior on u so u follows exact stationary AR(1)(tau, rho).
    half_ln_2pi = 0.5 * math.log(2.0 * math.pi)
    mb.add_potential("cancel_u", mb.sum([ui.square() * 0.5 + half_ln_2pi for ui in u]))

    tau = log_tau.exp()
    rho = atanh_rho.tanh()
    omr2 = 1.0 - rho.square()
    inv_tau2 = 1.0 / tau.square()
    inv_innov = inv_tau2 / omr2

    ar_terms = [
        -float(d_u) * log_tau,
        -0.5 * float(d_u - 1) * omr2.ln(),
        -0.5 * u[0].square() * inv_tau2,
    ]
    for i in range(1, d_u):
        ar_terms.append(-0.5 * (u[i] - rho * u[i - 1]).square() * inv_innov)
    for i in range(d_u):
        eta = beta0 + u[i]
        ar_terms.append(float(y_obs[i]) * eta - eta.exp())
    mb.add_potential("ar1_poisson", mb.sum(ar_terms))
    return mb.compile()


def _scipy_ar1_poisson_laplace(
    theta: np.ndarray, y_obs: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """Independent SciPy sparse-LU Laplace marginal log-likelihood oracle for AR(1) Poisson-Log."""
    d_u = len(y_obs)
    beta0, log_tau, atanh_rho = float(theta[0]), float(theta[1]), float(theta[2])
    tau = math.exp(log_tau)
    rho = math.tanh(atanh_rho)
    omr2 = 1.0 - rho * rho
    inv_tau2 = 1.0 / (tau * tau)
    inv_innov = inv_tau2 / omr2

    # Build AR(1) precision matrix Q in CSC format.
    diag = np.full(d_u, (1.0 + rho * rho) * inv_innov, dtype=np.float64)
    diag[0] = inv_tau2 + (rho * rho) * inv_innov
    diag[-1] = inv_innov
    off = np.full(d_u - 1, -rho * inv_innov, dtype=np.float64)
    q_mat = sp_sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csc")

    # Inner Newton solve for u_hat = argmax_u ell(theta, u)
    u = np.zeros(d_u, dtype=np.float64)
    for _ in range(50):
        eta = beta0 + u
        exp_eta = np.exp(eta)
        grad_u = y_obs - exp_eta - q_mat @ u
        if np.max(np.abs(grad_u)) < 1e-12:
            break
        h_uu = q_mat + sp_sparse.diags(exp_eta, offsets=0, format="csc")
        step = sp_spla.spsolve(h_uu, grad_u)
        u = u + step

    eta = beta0 + u
    exp_eta = np.exp(eta)
    h_uu = q_mat + sp_sparse.diags(exp_eta, offsets=0, format="csc")
    lu = sp_spla.splu(h_uu)
    log_det = float(np.sum(np.log(np.abs(lu.U.diagonal()))))

    # Include the three N(0, 1) priors on theta (matching ModelBuilder).
    half_ln_2pi = 0.5 * math.log(2.0 * math.pi)
    prior_theta = -0.5 * float(np.sum(theta * theta)) - 3.0 * half_ln_2pi
    ar_prior = (
        -float(d_u) * log_tau
        - 0.5 * float(d_u - 1) * math.log(omr2)
        - 0.5 * float(u @ (q_mat @ u))
    )
    pois_lik = float(np.sum(y_obs * eta - exp_eta))
    joint_logp = prior_theta + ar_prior + pois_lik
    marginal_logp = joint_logp + 0.5 * float(d_u) * math.log(2.0 * math.pi) - 0.5 * log_det
    return marginal_logp, u, log_det


def test_sparse_laplace_fixture_f2_and_permutation_invariance_i4() -> None:
    """Verify exact 15-digit ADR-008 Fixture F2 and latent permutation invariance I4."""
    theta = np.array([0.4, 0.25, 0.5], dtype=np.float64)
    expected_u_hat = np.array(
        [
            0.48227699711619034,
            0.27764175563254082,
            0.71538374887606881,
            0.3461849655201764,
        ],
        dtype=np.float64,
    )
    expected_log_det = 5.7273697865386049
    expected_tilde_ell = 2.6984119388121760
    expected_grad = np.array(
        [0.29442704215860865, 1.4370440910766746, -0.39137531730035436],
        dtype=np.float64,
    )

    m_id = _build_fixture_f2_model((0, 1, 2, 3))
    ev = so.bayes.eval_marginal_laplace(m_id, theta, [0, 1, 2], [3, 4, 5, 6])
    assert ev["n_colors"] == 3
    np.testing.assert_allclose(ev["u_hat"], expected_u_hat, rtol=1e-11, atol=1e-11)
    assert abs(ev["log_det_h_uu"] - expected_log_det) < 1e-11
    assert abs(ev["marginal_logp"] - expected_tilde_ell) < 1e-11
    np.testing.assert_allclose(ev["grad_theta"], expected_grad, rtol=1e-11, atol=1e-11)

    # Also verify method form on CompiledModel and latent permutation invariance I4
    m_perm = _build_fixture_f2_model((2, 0, 3, 1))
    ev_p = m_perm.eval_marginal_laplace(theta, [0, 1, 2], [3, 4, 5, 6])
    assert abs(ev_p["log_det_h_uu"] - ev["log_det_h_uu"]) < 1e-13
    assert abs(ev_p["marginal_logp"] - ev["marginal_logp"]) < 1e-13
    np.testing.assert_allclose(ev_p["grad_theta"], ev["grad_theta"], rtol=1e-13, atol=1e-13)


def test_sparse_laplace_ar1_du100_vs_scipy_oracle() -> None:
    """Verify fit_marginal_laplace & eval_marginal_laplace on d_u=100 AR(1) vs SciPy."""
    rng = np.random.default_rng(2026)
    d_u = 100
    u_true = np.zeros(d_u, dtype=np.float64)
    rho_true, tau_true = 0.55, 0.5
    innov = tau_true * math.sqrt(1.0 - rho_true**2)
    u_true[0] = tau_true * rng.standard_normal()
    for i in range(1, d_u):
        u_true[i] = rho_true * u_true[i - 1] + innov * rng.standard_normal()
    y_obs = rng.poisson(np.exp(0.35 + u_true)).astype(np.float64)

    model = _build_ar1_poisson_model(y_obs)
    theta_idx = [0, 1, 2]
    latent_idx = list(range(3, 3 + d_u))

    theta_probe = np.array([0.2, -0.5, 0.45], dtype=np.float64)
    ev = so.bayes.eval_marginal_laplace(model, theta_probe, theta_idx, latent_idx)
    sp_lp, sp_u, sp_ld = _scipy_ar1_poisson_laplace(theta_probe, y_obs)
    assert ev["n_colors"] <= 4
    assert abs(ev["marginal_logp"] - sp_lp) < 1e-10
    assert abs(ev["log_det_h_uu"] - sp_ld) < 1e-10
    np.testing.assert_allclose(ev["u_hat"], sp_u, rtol=1e-9, atol=1e-9)

    fit = so.bayes.fit_marginal_laplace(
        model,
        theta_idx,
        latent_idx,
        init_theta=theta_probe,
        outer_grad_tol=1e-6,
    )
    assert fit["outer_converged"] is True
    assert fit["n_colors"] <= 4
    assert np.max(np.abs(fit["grad_theta"])) < 1e-6
    assert fit["theta_cov"].shape == (3, 3)
    assert np.all(fit["theta_se"] > 0.0)
    assert np.all(fit["u_marginal_var"] >= fit["u_conditional_var"] - 1e-12)

    sp_opt_res = sp_opt.minimize(
        lambda th: -_scipy_ar1_poisson_laplace(th, y_obs)[0],
        theta_probe,
        method="BFGS",
        options={"gtol": 1e-6},
    )
    assert abs(fit["marginal_logp"] - (-sp_opt_res.fun)) < 1e-7
    np.testing.assert_allclose(fit["theta_hat"], sp_opt_res.x, rtol=1e-4, atol=1e-4)


def test_sparse_laplace_indefinite_hessian_refusal_n3() -> None:
    """ADR-008 N3: indefinite/non-concave latent Hessian must fail with typed error."""
    mb = so.bayes.ModelBuilder()
    th = mb.normal("theta", 0.0, 1.0)
    u = mb.normal_vec("u", 2, 0.0, 1.0)
    # Add convex +2 * u^2 dominating -0.5 * u^2 so -nabla^2_uu ell is negative definite.
    mb.add_potential("indef", th * u[0] + 2.0 * u[0].square() + 2.0 * u[1].square())
    cm = mb.compile()
    with pytest.raises((ValueError, RuntimeError)):
        so.bayes.fit_marginal_laplace(cm, [0], [1, 2])


def test_bayes_formula_model_six_families_ncp_cp_and_statsmodels_oracle() -> None:
    """Verify BayesFormulaModel & fit_bayes_formula across all 6 families + NCP == CP (I2)."""
    rng = np.random.default_rng(77)
    n_groups = 6
    per_group = 10
    n = n_groups * per_group
    x = rng.normal(0.0, 1.0, size=n)
    groups = [f"g{i // per_group}" for i in range(n)]
    g_eff = np.repeat(rng.normal(0.0, 0.6, size=n_groups), per_group)

    # 1. Gaussian + (1 | g): verify NCP == CP marginal Laplace identity I2 + tiny tau
    y_gauss = 1.2 + 1.8 * x + g_eff + rng.normal(0.0, 0.5, size=n)
    data_gauss = {"y": y_gauss, "x": x, "g": groups}
    fm_ncp = so.bayes.BayesFormulaModel(
        "y ~ x + (1 | g)", data_gauss, family="gaussian", random_effects_param="non_centered"
    )
    fm_cp = so.bayes.BayesFormulaModel(
        "y ~ x + (1 | g)", data_gauss, family="gaussian", random_effects_param="centered"
    )
    assert fm_ncp.family == "gaussian"
    assert fm_ncp.random_effects_param == "non_centered"
    assert fm_ncp.n_obs == n
    assert len(fm_ncp.u_indices) == n_groups
    assert len(fm_ncp.random_effect_blocks) == 1

    theta_probe = np.zeros(len(fm_ncp.theta_indices), dtype=np.float64)
    ev_ncp = fm_ncp.eval_marginal_laplace(theta_probe)
    ev_cp = fm_cp.eval_marginal_laplace(theta_probe)
    assert abs(ev_ncp["marginal_logp"] - ev_cp["marginal_logp"]) < 1e-9

    # Tiny tau (log_tau = -34.5 -> tau ~ 1e-15): NCP stays nonsingular & finite!
    theta_tiny = theta_probe.copy()
    theta_tiny[-1] = -34.5
    ev_tiny = fm_ncp.eval_marginal_laplace(theta_tiny)
    assert math.isfinite(ev_tiny["marginal_logp"])
    assert math.isfinite(ev_tiny["log_det_h_uu"])

    # Compare Gaussian fixed-effect fit_bayes_formula (NUTS) against statsmodels OLS
    fit_g = so.bayes.fit_bayes_formula(
        "y ~ x",
        data_gauss,
        family="gaussian",
        method="nuts",
        n_draws=250,
        n_warmup=250,
        n_chains=2,
        seed=42,
    )
    sm_ols = smf.ols("y ~ x", data=pd.DataFrame(data_gauss)).fit()
    summ_map = {row["name"]: row["mean"] for row in fit_g["summary"]}
    assert abs(summ_map["x"] - float(sm_ols.params["x"])) < 0.25
    assert abs(summ_map["(Intercept)"] - float(sm_ols.params["Intercept"])) < 0.25
    ll_eval = fit_g["model"].eval_pointwise_log_lik(fit_g["idata"])
    y_rep = fit_g["model"].sample_posterior_predictive(fit_g["idata"], seed=42)
    assert ll_eval.shape == (2, 250, n)
    assert y_rep.shape == (2, 250, n)

    # 2. Student-t family
    y_t = 0.5 + 1.1 * x + rng.standard_t(df=5.0, size=n) * 0.6
    fit_t = so.bayes.fit_bayes_formula(
        "y ~ x", {"y": y_t, "x": x}, family="student_t", method="laplace", n_draws=100, seed=7
    )
    assert fit_t["converged"] is True
    assert fit_t["model"].family == "student_t"

    # 3. Bernoulli family vs statsmodels GLM Binomial
    prob_b = 1.0 / (1.0 + np.exp(-(0.3 + 1.4 * x)))
    y_bern = (rng.uniform(size=n) < prob_b).astype(np.float64)
    fit_b = so.bayes.fit_bayes_formula(
        "y ~ x", {"y": y_bern, "x": x}, family="bernoulli", method="laplace", n_draws=100, seed=7
    )
    sm_bin = smf.glm("y ~ x", data=pd.DataFrame({"y": y_bern, "x": x}), family=sm.families.Binomial()).fit()
    assert fit_b["converged"] is True
    assert abs(fit_b["map_constrained"][1] - float(sm_bin.params["x"])) < 0.4

    # 4. Binomial family with binomial_trials_col
    trials = np.full(n, 10, dtype=np.int64)
    y_binom = rng.binomial(trials, prob_b).astype(np.float64)
    fm_binom = so.bayes.BayesFormulaModel(
        "y ~ x",
        {"y": y_binom, "x": x, "n_trials": trials},
        family="binomial",
        binomial_trials_col="n_trials",
    )
    assert fm_binom.family == "binomial"
    assert fm_binom.binomial_trials is not None
    id_binom = fm_binom.sample_nuts(n_draws=80, n_warmup=80, n_chains=2, seed=11)
    assert id_binom.log_likelihood() is not None
    assert id_binom.log_likelihood().shape == (2, 80, n)

    # 5. Poisson family vs statsmodels GLM Poisson
    y_pois = rng.poisson(np.exp(0.6 + 0.5 * x)).astype(np.float64)
    fit_p = so.bayes.fit_bayes_formula(
        "y ~ x", {"y": y_pois, "x": x}, family="poisson", method="laplace", n_draws=100, seed=7
    )
    sm_pois = smf.glm("y ~ x", data=pd.DataFrame({"y": y_pois, "x": x}), family=sm.families.Poisson()).fit()
    assert fit_p["converged"] is True
    assert abs(fit_p["map_constrained"][1] - float(sm_pois.params["x"])) < 0.25

    # 6. NegativeBinomial family
    mu_nb = np.exp(0.8 + 0.4 * x)
    phi_nb = 3.0
    p_nb = phi_nb / (phi_nb + mu_nb)
    y_nb = rng.negative_binomial(phi_nb, p_nb).astype(np.float64)
    fm_nb = so.bayes.BayesFormulaModel(
        "y ~ x", {"y": y_nb, "x": x}, family="negative_binomial"
    )
    fit_nb = fm_nb.fit_laplace(n_draws=80, seed=13)
    assert fit_nb["converged"] is True


def test_inference_data_zero_copy_arrow_and_arviz_oracle() -> None:
    """Verify InferenceData.__arrow_c_stream__, to_arrow(), Polars zero-copy, and to_arviz()."""
    rng = np.random.default_rng(123)
    x = rng.normal(size=40)
    y = 1.0 + 2.0 * x + 0.5 * rng.normal(size=40)
    res = so.bayes.fit_bayes_formula(
        "y ~ x",
        {"y": y, "x": x},
        family="gaussian",
        method="nuts",
        n_draws=120,
        n_warmup=120,
        n_chains=2,
        seed=42,
    )
    idata = res["idata"]

    # 1. Zero-copy Arrow C Stream via PyArrow & Polars
    pa_tbl = idata.to_arrow()
    assert isinstance(pa_tbl, pa.Table)
    assert pa_tbl.num_rows == idata.n_chains * idata.n_draws
    assert pa_tbl.column_names[:2] == ["chain", "draw"]
    assert pa_tbl.column_names[2:] == idata.param_names

    pl_df = pl.DataFrame(idata)
    assert isinstance(pl_df, pl.DataFrame)
    assert pl_df.height == idata.n_chains * idata.n_draws
    assert pl_df.columns[:2] == ["chain", "draw"]
    assert pl_df.columns[2:] == idata.param_names
    post = idata.posterior()
    for pname in idata.param_names:
        expected_flat = post[pname].reshape(-1)
        np.testing.assert_array_equal(pa_tbl[pname].to_numpy(), expected_flat)
        np.testing.assert_array_equal(pl_df[pname].to_numpy(), expected_flat)

    with pytest.raises(NotImplementedError):
        idata.__arrow_c_stream__(requested_schema=pa.schema([]))

    # 2. Direct ArviZ conversion & summary parity (ArviZ 1.x DataTree or 0.x InferenceData)
    az_id = idata.to_arviz()
    groups = az_id.groups() if callable(az_id.groups) else az_id.groups
    group_names = {g.lstrip("/") for g in groups}
    assert {"posterior", "sample_stats", "log_likelihood"}.issubset(group_names)
    az_summ = az.summary(az_id, ci_prob=0.94)
    so_summ = {row["name"]: row for row in idata.summary(hdi_prob=0.94)}
    for pname in idata.param_names:
        np.testing.assert_allclose(
            so_summ[pname]["mean"], float(az_summ.loc[pname, "mean"]), rtol=1e-2, atol=1e-2
        )
        np.testing.assert_allclose(
            so_summ[pname]["r_hat"], float(az_summ.loc[pname, "r_hat"]), rtol=0.05, atol=0.05
        )


def test_calibration_suite_sbc_loopit_bh_vs_scipy_and_arviz_oracles() -> None:
    """Verify SBC, LOO-PIT (continuous/discrete/CDF), and ESS-BH vs SciPy/ArviZ + N4/N7."""
    rng = np.random.default_rng(2026)

    # 1. SBC calibrated uniform ranks vs misspecified biased ranks (N7)
    n_sims, max_rank = 120, 31
    cal_ranks = rng.integers(0, max_rank + 1, size=(n_sims, 2))
    sbc_cal = so.bayes.sbc_from_ranks(cal_ranks, max_rank, param_names=["a", "b"], alpha=0.05)
    assert sbc_cal["n_sims"] == n_sims
    assert sbc_cal["max_rank"] == max_rank
    assert len(sbc_cal["params"]) == 2
    assert sbc_cal["passed"] is True

    # Independent SciPy KS check on mid-bin uniformized ranks
    u_mid = np.sort((cal_ranks[:, 0] + 0.5) / (max_rank + 1))
    ks_ref = sp_stats.kstest(u_mid, "uniform")
    assert abs(sbc_cal["params"][0]["ks_stat"] - float(ks_ref.statistic)) < 1e-12

    # sbc_from_draws calibrated conjugate Normal-Normal vs overdispersed misspecified (N7)
    prior_draws = rng.normal(0.0, 1.0, size=(n_sims, 1))
    post_good = np.zeros((n_sims, max_rank, 1), dtype=np.float64)
    post_bad = np.zeros((n_sims, max_rank, 1), dtype=np.float64)
    for s in range(n_sims):
        y_sim = prior_draws[s, 0] + rng.normal(0.0, 1.0)
        post_good[s, :, 0] = rng.normal(0.5 * y_sim, math.sqrt(0.5), size=max_rank)
        # Misspecified underdispersed posterior (SD 3x too narrow) -> U-shaped ranks (N7)
        post_bad[s, :, 0] = rng.normal(0.5 * y_sim, math.sqrt(0.5) / 3.5, size=max_rank)

    sbc_good = so.bayes.sbc_from_draws(prior_draws, post_good, param_names=["mu"], seed=42)
    sbc_bad = so.bayes.sbc_from_draws(prior_draws, post_bad, param_names=["mu"], seed=42)
    assert sbc_good["passed"] is True
    assert sbc_bad["min_p_value"] < 0.001
    assert sbc_bad["passed"] is False

    # 2. LOO-PIT continuous, discrete, and analytical discrete CDF vs ArviZ & N7
    n_chains, n_draws, n_obs = 2, 120, 60
    y = rng.normal(0.0, 1.0, size=n_obs)
    mu_draws = rng.normal(0.0, 0.05, size=(n_chains, n_draws, 1))
    y_rep = mu_draws + rng.normal(0.0, 1.0, size=(n_chains, n_draws, n_obs))
    log_lik = sp_stats.norm.logpdf(y[None, None, :] - mu_draws)

    lp_direct = so.bayes.loo_pit(y, y_rep, log_lik, discrete=False, alpha=0.05)
    lp_cont = so.bayes.loo_pit_continuous(y, y_rep, log_lik, alpha=0.05)
    np.testing.assert_array_equal(lp_direct["u_values"], lp_cont["u_values"])
    assert lp_cont["pass_simultaneous_envelope"] is True

    # Compare against live ArviZ loo_pit
    az_lp_data = az.from_dict(
        {
            "posterior": {"mu": mu_draws[:, :, 0]},
            "posterior_predictive": {"y": y_rep},
            "observed_data": {"y": y},
            "log_likelihood": {"y": log_lik},
        }
    )
    az_u_ds = az.loo_pit(az_lp_data, var_names="y")
    az_u = np.asarray(az_u_ds["y"] if hasattr(az_u_ds, "__getitem__") else az_u_ds, dtype=np.float64)
    np.testing.assert_allclose(lp_cont["u_values"], az_u, atol=0.08)

    # Misspecified overdispersed model -> LOO-PIT N7 failure (ecdf_p_value < 0.001)
    y_over = rng.normal(0.0, 3.5, size=n_obs)
    ll_over = sp_stats.norm.logpdf(y_over[None, None, :] - mu_draws)
    lp_bad = so.bayes.loo_pit_continuous(y_over, y_rep, ll_over, alpha=0.05)
    assert lp_bad["ecdf_p_value"] < 0.001

    # Discrete LOO-PIT + analytical discrete CDF LOO-PIT
    lam = 4.0
    y_cnt = rng.poisson(lam, size=n_obs).astype(np.float64)
    lam_draws = np.exp(math.log(lam) + rng.normal(0.0, 0.02, size=(n_chains, n_draws, 1)))
    y_rep_cnt = rng.poisson(lam_draws, size=(n_chains, n_draws, n_obs)).astype(np.float64)
    ll_cnt = sp_stats.poisson.logpmf(y_cnt[None, None, :], lam_draws)
    lp_disc = so.bayes.loo_pit_discrete(y_cnt, y_rep_cnt, ll_cnt, seed=99, alpha=0.05)
    assert np.all((lp_disc["u_values"] >= 0.0) & (lp_disc["u_values"] <= 1.0))

    cdf_lo = np.where(y_cnt[None, None, :] > 0, sp_stats.poisson.cdf(y_cnt[None, None, :] - 1, lam_draws), 0.0)
    cdf_hi = sp_stats.poisson.cdf(y_cnt[None, None, :], lam_draws)
    lp_cdf = so.bayes.loo_pit_discrete_cdf(cdf_lo, cdf_hi, ll_cnt, seed=99, alpha=0.05)
    assert lp_cdf["pass_simultaneous_envelope"] is True

    # 3. ESS-adjusted BH calibration test (calibrated PASS vs biased FAIL N4 + from_draws)
    mb = so.bayes.ModelBuilder()
    _ = mb.normal("a", 0.0, 1.0)
    _ = mb.normal("b", 2.0, 0.5)
    cm = mb.compile()
    id_cand = cm.sample_nuts(n_draws=300, n_warmup=200, n_chains=4, seed=42)
    id_ref = cm.sample_nuts(n_draws=500, n_warmup=200, n_chains=4, seed=99)

    bh_ok = so.bayes.ess_adjusted_bh_test(
        id_cand, {"a": (0.0, 1.0), "b": (2.0, 0.5)}, q=0.001, max_r_hat=1.05, min_ess=100.0
    )
    assert bh_ok["passed"] is True
    assert bh_ok["bh_rejected"] == 0

    # Verify against reference InferenceData path (`ess_adjusted_bh_test_from_draws`)
    bh_ref_ok = so.bayes.ess_adjusted_bh_test(id_cand, id_ref, q=0.001, max_r_hat=1.05, min_ess=100.0)
    assert bh_ref_ok["passed"] is True

    # Verify exact z-score -> two-sided p-value against SciPy norm.sf
    p_scipy = 2.0 * sp_stats.norm.sf(np.abs(bh_ok["z_scores"]))
    np.testing.assert_allclose(bh_ok["p_values"], p_scipy, rtol=1e-11, atol=1e-14)

    # ADR-008 N4: biased reference -> MUST fail BH calibration
    bh_biased = so.bayes.ess_adjusted_bh_test(
        id_cand, {"a": (1.5, 1.0), "b": (2.0, 0.5)}, q=0.001, max_r_hat=1.05, min_ess=100.0
    )
    assert bh_biased["passed"] is False
    assert bh_biased["bh_rejected"] >= 1
    assert any(f["kind"] == "bh_rejected" for f in bh_biased["failures"])


def test_sparse_spd_trace_ainv_b_vs_scipy_oracle() -> None:
    """Verify statoxide.linalg.sparse_spd_trace_ainv_b against live scipy.sparse.linalg.splu."""
    n = 40
    rho = 0.55
    inv_omr2 = 1.0 / (1.0 - rho * rho)
    diag_a = np.full(n, (1.0 + rho * rho) * inv_omr2 + 0.5, dtype=np.float64)
    diag_a[0] = inv_omr2 + 0.5
    diag_a[-1] = inv_omr2 + 0.5
    off_a = np.full(n - 1, -rho * inv_omr2, dtype=np.float64)
    a_csc = sp_sparse.diags([off_a, diag_a, off_a], offsets=[-1, 0, 1], format="csc")

    diag_b = np.linspace(1.0, 2.0, n)
    off_b = np.full(n - 1, 0.25, dtype=np.float64)
    b_csc = sp_sparse.diags([off_b, diag_b, off_b], offsets=[-1, 0, 1], format="csc")

    got = so.linalg.sparse_spd_trace_ainv_b(
        n,
        a_csc.indptr,
        a_csc.indices,
        a_csc.data,
        b_csc.indptr,
        b_csc.indices,
        b_csc.data,
    )
    a_inv_b = sp_spla.spsolve(a_csc, b_csc.toarray())
    expected = float(np.trace(a_inv_b))
    assert abs(got - expected) < 1e-11


def test_wave_a4bc_pybool_rejection_and_n6_hygiene() -> None:
    """Verify strict PyBool/np.bool_ rejection across all new APIs + ADR-008 N6 data hygiene."""
    data_ok = {"y": np.array([1.0, 2.0, 3.0, 4.0, 5.0]), "x": np.array([0.0, 1.0, 2.0, 3.0, 4.0])}

    # N6: MissingPolicy::Propagate refused
    with pytest.raises((so.StatOxideError, ValueError)):
        so.bayes.BayesFormulaModel("y ~ x", data_ok, missing="propagate")

    # N6: ±Inf rejected even under missing="omit"
    with pytest.raises((so.StatOxideError, ValueError)):
        so.bayes.BayesFormulaModel(
            "y ~ x",
            {"y": np.array([1.0, np.inf, 3.0, 4.0, 5.0]), "x": data_ok["x"]},
            missing="omit",
        )

    # N6: lossy i64 > 2^53 refused
    with pytest.raises((so.StatOxideError, ValueError)):
        so.bayes.BayesFormulaModel(
            "y ~ x",
            {"y": data_ok["y"], "x": np.array([0, 1, 2, 3, (1 << 53) + 1], dtype=np.int64)},
        )

    # N6: negative Poisson counts & out-of-range Bernoulli outcomes refused
    with pytest.raises((so.StatOxideError, ValueError)):
        so.bayes.BayesFormulaModel(
            "y ~ x",
            {"y": np.array([-1.0, 1.0, 2.0, 3.0, 4.0]), "x": data_ok["x"]},
            family="poisson",
        )
    with pytest.raises((so.StatOxideError, ValueError)):
        so.bayes.BayesFormulaModel(
            "y ~ x",
            {"y": np.array([0.0, 1.0, 2.0, 0.0, 1.0]), "x": data_ok["x"]},
            family="bernoulli",
        )

    # Strict PyBool / np.bool_ rejection across new functions
    for bad_bool in (True, np.bool_(True)):
        with pytest.raises(TypeError):
            so.bayes.BayesFormulaModel("y ~ x", data_ok, prior_scale_multiplier=bad_bool)
        with pytest.raises(TypeError):
            so.bayes.sbc_from_ranks([[0], [1]], max_rank=bad_bool)
        with pytest.raises(TypeError):
            so.bayes.sbc_from_ranks([[0], [1]], max_rank=5, alpha=bad_bool)
        with pytest.raises(TypeError):
            so.bayes.sbc_from_draws(np.array([0.1, 0.2]), np.ones((2, 4)), seed=bad_bool)
        with pytest.raises(TypeError):
            so.bayes.loo_pit_continuous(
                np.array([0.1, 0.2]), np.ones((2, 4, 2)), np.zeros((2, 4, 2)), alpha=bad_bool
            )
        with pytest.raises(TypeError):
            so.bayes.loo_pit_discrete(
                np.array([0.0, 1.0]), np.ones((2, 4, 2)), np.zeros((2, 4, 2)), seed=bad_bool
            )
        with pytest.raises(TypeError):
            so.bayes.loo_pit_discrete_cdf(
                np.zeros((2, 4, 2)), np.ones((2, 4, 2)), np.zeros((2, 4, 2)), seed=bad_bool
            )
        with pytest.raises(TypeError):
            so.linalg.sparse_spd_trace_ainv_b(
                bad_bool, [0, 1], [0], [1.0], [0, 1], [0], [1.0]
            )

    m_f2 = _build_fixture_f2_model()
    for bad_bool in (True, np.bool_(True)):
        with pytest.raises(TypeError):
            so.bayes.eval_marginal_laplace(
                m_f2, [0.4, 0.25, 0.5], [0, 1, 2], [3, 4, 5, 6], inner_max_iter=bad_bool
            )
        with pytest.raises(TypeError):
            so.bayes.fit_marginal_laplace(
                m_f2, [0, 1, 2], [3, 4, 5, 6], outer_max_iter=bad_bool
            )


def test_phase_c_round1_regressions_s1_to_s4() -> None:
    """Permanent regression tests for Phase C Round 1 findings S1–S4."""
    import gc

    # S1: Unconsumed Arrow C Stream PyCapsule GC & repeated zero-copy consumption
    mb = so.bayes.ModelBuilder()
    _ = mb.normal("alpha", 0.0, 1.0)
    _ = mb.normal("beta", 1.0, 0.5)
    idata = mb.compile().sample_nuts(n_draws=25, n_warmup=25, n_chains=2, seed=7)
    unconsumed = idata.__arrow_c_stream__()
    del unconsumed
    gc.collect()
    tbl1 = pa.table(idata)
    tbl2 = idata.to_arrow()
    df_pl = pl.DataFrame(idata)
    assert tbl1.equals(tbl2)
    assert df_pl.height == 50
    np.testing.assert_array_equal(df_pl["alpha"].to_numpy(), idata.posterior()["alpha"].reshape(-1))

    # S2: sparse_spd_trace_ainv_b must reject bool sequences, ndarray[bool], and scalar bool/int
    with pytest.raises(TypeError):
        so.linalg.sparse_spd_trace_ainv_b(1, [False, True], [False], [True], [False, True], [False], [True])
    with pytest.raises(TypeError):
        so.linalg.sparse_spd_trace_ainv_b(1, [0, 1], True, [2.0], [0, 1], False, [3.0])
    with pytest.raises(TypeError):
        so.linalg.sparse_spd_trace_ainv_b(
            1, [0, 1], [0], [True], [0, 1], [0], [1.0]
        )
    with pytest.raises(TypeError):
        so.linalg.sparse_spd_trace_ainv_b(
            1,
            np.array([False, True]),
            np.array([0]),
            np.array([1.0]),
            np.array([0, 1]),
            np.array([0]),
            np.array([1.0]),
        )
    with pytest.raises(TypeError):
        so.linalg.sparse_spd_trace_ainv_b(1, [0, 1], 0, [2.0], [0, 1], [0], [3.0])

    # S3a: Nested bool lists must be rejected in sbc_from_draws & all loo_pit* entrypoints
    with pytest.raises(TypeError):
        so.bayes.sbc_from_draws([[True], [False]], [[[True], [False]], [[False], [True]]])
    with pytest.raises(TypeError):
        so.bayes.loo_pit(
            [0.2, 0.5], [[[True, False], [False, True]]], [[[0.0, 0.0], [0.0, 0.0]]]
        )
    with pytest.raises(TypeError):
        so.bayes.loo_pit_continuous(
            [0.2, 0.5], [[[True, False], [False, True]]], [[[0.0, 0.0], [0.0, 0.0]]]
        )
    with pytest.raises(TypeError):
        so.bayes.loo_pit_discrete(
            [0.0, 1.0], [[[True, False], [False, True]]], [[[0.0, 0.0], [0.0, 0.0]]]
        )
    with pytest.raises(TypeError):
        so.bayes.loo_pit_discrete_cdf(
            [[[False, False], [False, False]]],
            [[[True, True], [True, True]]],
            [[[0.0, 0.0], [0.0, 0.0]]],
        )

    # S3b: Truthy non-booleans (e.g. "false", 1) rejected on strict bool config flags
    data_ok = {"y": np.array([1.0, 2.0, 3.0, 4.0, 5.0]), "x": np.array([0.0, 1.0, 2.0, 3.0, 4.0])}
    with pytest.raises(TypeError):
        so.bayes.BayesFormulaModel("y ~ x", data_ok, center_predictors="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        so.bayes.BayesFormulaModel("y ~ x", data_ok, center_predictors=1)  # type: ignore[arg-type]
    fm = so.bayes.BayesFormulaModel("y ~ x", data_ok)
    with pytest.raises(TypeError):
        fm.sample_nuts(n_draws=10, n_warmup=10, n_chains=2, compute_log_lik="false")  # type: ignore[arg-type]
    m_f2 = _build_fixture_f2_model()
    with pytest.raises(TypeError):
        so.bayes.fit_marginal_laplace(
            m_f2, [0, 1, 2], [3, 4, 5, 6], compute_outer_hessian="false"  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        so.bayes.loo_pit(
            np.array([0.1, 0.2]),
            np.ones((2, 4, 2)),
            np.zeros((2, 4, 2)),
            discrete="false",  # type: ignore[arg-type]
        )

    # S3c: fit_bayes_formula validates mass_matrix/max_rank/hdi_prob even when method != nuts
    with pytest.raises(ValueError):
        so.bayes.fit_bayes_formula("y ~ x", data_ok, method="laplace", mass_matrix="bogus")
    with pytest.raises(ValueError):
        so.bayes.fit_bayes_formula(
            "y ~ x", data_ok, method="laplace", mass_matrix="low_rank", max_rank=0
        )
    with pytest.raises(ValueError):
        so.bayes.fit_bayes_formula("y ~ x", data_ok, method="laplace", hdi_prob=1.5)

    # S4: Reserved parameter names "chain" / "draw" rejected cleanly in Arrow & ArviZ export
    for reserved in ("chain", "draw"):
        mb_r = so.bayes.ModelBuilder()
        _ = mb_r.normal(reserved, 0.0, 1.0)
        id_r = mb_r.compile().sample_nuts(n_draws=10, n_warmup=10, n_chains=2, seed=5)
        with pytest.raises(ValueError, match=reserved):
            id_r.__arrow_c_stream__()
        with pytest.raises(ValueError, match=reserved):
            id_r.to_arrow()
        with pytest.raises(ValueError, match=reserved):
            id_r.to_arviz()
        # Direct posterior() access still works cleanly
        assert reserved in id_r.posterior()

