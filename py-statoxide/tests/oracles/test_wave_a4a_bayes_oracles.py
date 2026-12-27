"""Live ecosystem & analytic oracle tests for Wave A4a `so-bayes` Python bindings.

Validates:
  1. `MassMatrixKind::FisherDiag` ("fisher_diag") and `MassMatrixKind::LowRank`
     ("low_rank", `max_rank=...`) in `CompiledModel.sample_nuts`, `sample_hmc`,
     and Bayesian regression presets against exact conjugate Gaussian posteriors
     (`scipy.linalg` / `scipy.stats`) and independent `scipy.optimize` Laplace oracles.
  2. `so.bayes.sample_walnuts` and `CompiledModel.sample_walnuts` on 10-D Neal's
     Funnel against exact analytic `scipy.stats.norm(0, 3)` marginals (zero
     divergences, `r_hat < 1.05`, `mclmc_diagnostics() is None`).
  3. `so.bayes.sample_mclmc` and `CompiledModel.sample_mclmc` on an anisotropic
     10-D Gaussian against exact `scipy.stats.norm` moments, inspecting
     `InferenceData.mclmc_diagnostics()` (`unadjusted=True`, `eevpd`, `l_adapted`,
     `step_size`), plus mandatory `dim < 2` (`N1`) and `max_eevpd` (`N2`) refusals.
  4. Strict `bool` / `np.bool_` rejection on integer/rank/seed parameters and
     `max_rank` validation.
  5. `1T == 4T` (`RAYON_NUM_THREADS=1` vs `4`) bit-for-bit determinism across
     `FisherDiag` NUTS, `LowRank` NUTS, `sample_walnuts`, and `sample_mclmc`.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import special as sp_special
from scipy import stats as sp_stats

import statoxide as so

pytestmark = pytest.mark.oracle


def _build_correlated_linear_gaussian_model(
    n: int = 120, p: int = 4, sigma_obs: float = 0.75, prior_sd: float = 2.0, seed: int = 2026
) -> tuple[so.bayes.CompiledModel, np.ndarray, np.ndarray]:
    """Build correlated conjugate linear-Gaussian model with exact analytic posterior."""
    rng = np.random.default_rng(seed)
    idx = np.arange(p)
    cov_x = 0.8 ** np.abs(idx[:, None] - idx[None, :])
    scales = np.array([0.25, 0.8, 2.0, 4.5][:p], dtype=np.float64)
    chol_x = sla.cholesky(cov_x, lower=True)
    x = (rng.standard_normal((n, p)) @ chol_x.T) * scales[None, :]
    beta_true = np.array([1.2, -0.7, 0.4, -0.25][:p], dtype=np.float64)
    y = x @ beta_true + sigma_obs * rng.standard_normal(n)

    # Exact conjugate posterior: beta | y ~ N(post_mean, post_cov)
    inv_sigma2 = 1.0 / (sigma_obs * sigma_obs)
    prec = np.eye(p) / (prior_sd * prior_sd) + inv_sigma2 * (x.T @ x)
    post_cov = sla.inv(prec)
    post_mean = post_cov @ (inv_sigma2 * (x.T @ y))
    post_sd = np.sqrt(np.diag(post_cov))

    mb = so.bayes.ModelBuilder()
    beta = mb.normal_vec("beta", p, 0.0, prior_sd)
    mb.observe_linear_normal("y", x, beta, sigma_obs, y)
    return mb.compile(), post_mean, post_sd


def _build_neals_funnel_10d() -> so.bayes.CompiledModel:
    """Canonical 10-D Neal's Funnel: v ~ N(0, 3), x_0..8 | v ~ N(0, exp(v / 2))."""
    mb = so.bayes.ModelBuilder()
    v = mb.normal("v", 0.0, 3.0)
    sigma_x = (v * 0.5).exp()
    mb.normal_vec("x", 9, 0.0, sigma_x)
    return mb.compile()


def _build_anisotropic_gaussian_10d() -> tuple[so.bayes.CompiledModel, np.ndarray, np.ndarray]:
    """Anisotropic 10-D independent Gaussian with known means and SDs spanning 16x."""
    mus = np.linspace(-2.0, 2.5, 10, dtype=np.float64)
    sds = np.geomspace(0.25, 4.0, 10, dtype=np.float64)
    mb = so.bayes.ModelBuilder()
    for j in range(10):
        mb.normal(f"z{j}", float(mus[j]), float(sds[j]))
    return mb.compile(), mus, sds


# =============================================================================
# 1. FisherDiag & LowRank NUTS / HMC & Presets vs Analytic / SciPy Oracles
# =============================================================================


@pytest.mark.parametrize(
    ("mass_matrix", "max_rank"),
    [
        ("fisher_diag", None),
        ("low_rank", 4),
    ],
)
def test_fisher_diag_and_low_rank_nuts_correlated_gaussian_analytic(
    mass_matrix: str, max_rank: int | None
) -> None:
    cm, post_mean, post_sd = _build_correlated_linear_gaussian_model()
    idata = cm.sample_nuts(
        n_draws=600,
        n_warmup=500,
        n_chains=4,
        mass_matrix=mass_matrix,
        max_rank=max_rank,
        compute_log_lik=False,
        seed=101,
    )
    assert idata.mclmc_diagnostics() is None
    stats = idata.sample_stats()
    assert int(stats["n_divergences"]) == 0

    post = idata.posterior()
    for j in range(4):
        chains = post[f"beta[{j}]"]
        assert chains.shape == (4, 600)
        assert so.bayes.r_hat(chains) < 1.05
        # Compare against exact scipy.stats.norm marginal posterior
        ref = sp_stats.norm(loc=float(post_mean[j]), scale=float(post_sd[j]))
        mean_err = abs(float(np.mean(chains)) - float(ref.mean()))
        sd_err = abs(float(np.std(chains, ddof=1)) - float(ref.std()))
        assert mean_err < 0.12 * float(ref.std())
        assert sd_err < 0.15 * float(ref.std())


def test_fisher_diag_and_low_rank_hmc_and_logistic_preset_vs_scipy_laplace() -> None:
    rng = np.random.default_rng(777)
    n, p = 260, 4
    idx = np.arange(p)
    chol = sla.cholesky(0.65 ** np.abs(idx[:, None] - idx[None, :]), lower=True)
    x = rng.standard_normal((n, p)) @ chol.T
    beta_true = np.array([0.8, -0.6, 0.5, -0.4], dtype=np.float64)
    logits = 0.3 + x @ beta_true
    y = (rng.uniform(size=n) < sp_special.expit(logits)).astype(np.float64)

    # Independent SciPy BFGS MAP + inverse Hessian Laplace reference
    x_design = np.column_stack([np.ones(n), x])
    prior_prec = np.diag([1.0 / 25.0, *([1.0 / 6.25] * p)])

    def neg_logp(theta: np.ndarray) -> float:
        eta = x_design @ theta
        ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        lp = -0.5 * float(theta @ (prior_prec @ theta))
        return -(ll + lp)

    def neg_grad(theta: np.ndarray) -> np.ndarray:
        eta = x_design @ theta
        prob = sp_special.expit(eta)
        g_ll = x_design.T @ (y - prob)
        g_lp = -(prior_prec @ theta)
        return -(g_ll + g_lp)

    opt = sopt.minimize(neg_logp, np.zeros(p + 1), jac=neg_grad, method="BFGS")
    assert opt.success
    theta_map = opt.x
    p_hat = sp_special.expit(x_design @ theta_map)
    hess = x_design.T @ ((p_hat * (1.0 - p_hat))[:, None] * x_design) + prior_prec
    laplace_sd = np.sqrt(np.diag(sla.inv(hess)))

    for mm, mr in (("fisher_diag", None), ("low_rank", 4)):
        res = so.bayes.bayesian_logistic_regression(
            x,
            y,
            fit_intercept=True,
            beta_prior_sd=2.5,
            intercept_prior_sd=5.0,
            n_draws=400,
            n_warmup=400,
            n_chains=4,
            mass_matrix=mm,
            max_rank=mr,
            seed=202,
        )
        assert int(res["n_divergences"]) == 0
        assert res["idata"].mclmc_diagnostics() is None
        summary = {row["name"]: row for row in res["summary"]}
        names = ["intercept", *(f"beta[{j}]" for j in range(p))]
        for k, name in enumerate(names):
            assert summary[name]["r_hat"] < 1.05
            assert abs(summary[name]["mean"] - float(theta_map[k])) < 0.35 * float(laplace_sd[k])
            assert abs(summary[name]["sd"] - float(laplace_sd[k])) < 0.35 * float(laplace_sd[k])

    # Exercise HMC with low_rank as well
    cm, post_mean, post_sd = _build_correlated_linear_gaussian_model(n=80, p=3, seed=55)
    id_hmc = cm.sample_hmc(
        n_draws=300,
        n_warmup=300,
        n_chains=2,
        n_leapfrog=10,
        mass_matrix="low_rank",
        max_rank=3,
        compute_log_lik=False,
        seed=55,
    )
    assert id_hmc.mclmc_diagnostics() is None
    post_hmc = id_hmc.posterior()
    for j in range(3):
        assert abs(float(np.mean(post_hmc[f"beta[{j}]"])) - float(post_mean[j])) < 0.25 * float(
            post_sd[j]
        )


# =============================================================================
# 2. WALNUTS on 10-D Neal's Funnel vs Exact Analytic Marginal
# =============================================================================


def test_sample_walnuts_neals_funnel_10d_analytic_oracle() -> None:
    cm = _build_neals_funnel_10d()

    # Module-level entrypoint
    id_mod = so.bayes.sample_walnuts(
        cm,
        n_draws=1500,
        n_warmup=500,
        n_chains=4,
        target_accept=0.85,
        max_treedepth=9,
        max_halving_level=9,
        micro_energy_tol=0.5,
        mass_matrix="fisher_diag",
        compute_log_lik=False,
        seed=2026,
    )
    # CompiledModel method entrypoint must be bit-identical for identical config & seed
    id_meth = cm.sample_walnuts(
        n_draws=1500,
        n_warmup=500,
        n_chains=4,
        target_accept=0.85,
        max_treedepth=9,
        max_halving_level=9,
        micro_energy_tol=0.5,
        mass_matrix="fisher_diag",
        compute_log_lik=False,
        seed=2026,
    )
    assert np.array_equal(id_mod.posterior_array(), id_meth.posterior_array())
    assert id_mod.mclmc_diagnostics() is None
    assert int(id_mod.sample_stats()["n_divergences"]) == 0

    v_chains = id_mod.posterior()["v"]
    assert v_chains.shape == (4, 1500)
    assert so.bayes.r_hat(v_chains) < 1.05

    # Exact marginal v ~ N(0, 3^2) via scipy.stats.norm
    v_ref = sp_stats.norm(loc=0.0, scale=3.0)
    v_flat = v_chains.ravel()
    assert abs(float(np.mean(v_flat)) - float(v_ref.mean())) < 0.55
    assert abs(float(np.std(v_flat, ddof=1)) - float(v_ref.std())) < 0.55
    q10, q50, q90 = np.quantile(v_flat, [0.1, 0.5, 0.9])
    ref_q10, ref_q50, ref_q90 = v_ref.ppf([0.1, 0.5, 0.9])
    assert abs(float(q10) - float(ref_q10)) < 0.8
    assert abs(float(q50) - float(ref_q50)) < 0.6
    assert abs(float(q90) - float(ref_q90)) < 0.8

    # Also verify low_rank mass_matrix works cleanly in sample_walnuts
    id_lr = so.bayes.sample_walnuts(
        cm,
        n_draws=120,
        n_warmup=150,
        n_chains=2,
        mass_matrix="low_rank",
        max_rank=4,
        compute_log_lik=False,
        seed=809,
    )
    assert id_lr.posterior()["v"].shape == (2, 120)
    assert int(id_lr.sample_stats()["n_divergences"]) == 0


# =============================================================================
# 3. MCLMC on Anisotropic 10-D Gaussian + dim < 2 / max_eevpd Refusals
# =============================================================================


def test_sample_mclmc_anisotropic_10d_gaussian_and_refusals() -> None:
    cm, mus, sds = _build_anisotropic_gaussian_10d()

    id_mod = so.bayes.sample_mclmc(
        cm,
        n_draws=1200,
        n_warmup=1000,
        n_chains=4,
        target_eevpd=5e-4,
        max_eevpd=0.05,
        adapt_mass_matrix=True,
        compute_log_lik=False,
        seed=909,
    )
    id_meth = cm.sample_mclmc(
        n_draws=1200,
        n_warmup=1000,
        n_chains=4,
        target_eevpd=5e-4,
        max_eevpd=0.05,
        adapt_mass_matrix=True,
        compute_log_lik=False,
        seed=909,
    )
    assert np.array_equal(id_mod.posterior_array(), id_meth.posterior_array())

    diag = id_mod.mclmc_diagnostics()
    assert diag is not None
    assert diag["unadjusted"] is True
    assert diag["eevpd"].shape == (4,)
    assert diag["l_adapted"].shape == (4,)
    assert diag["step_size"].shape == (4,)
    assert np.all(np.isfinite(diag["eevpd"])) and np.all(diag["eevpd"] <= 0.05)
    assert np.all(np.isfinite(diag["l_adapted"])) and np.all(diag["l_adapted"] > 0.0)
    assert np.all(np.isfinite(diag["step_size"])) and np.all(diag["step_size"] > 0.0)

    post = id_mod.posterior()
    for j in range(10):
        chains = post[f"z{j}"]
        assert chains.shape == (4, 1200)
        assert so.bayes.r_hat(chains) < 1.05
        ref = sp_stats.norm(loc=float(mus[j]), scale=float(sds[j]))
        mean_err = abs(float(np.mean(chains)) - float(ref.mean()))
        sd_err = abs(float(np.std(chains, ddof=1)) - float(ref.std()))
        assert mean_err < 0.18 * float(ref.std())
        assert sd_err < 0.18 * float(ref.std())

    # N1 refusal: dim < 2 must fail explicitly with StatOxideError
    mb1 = so.bayes.ModelBuilder()
    mb1.normal("z0", 0.0, 1.0)
    cm1 = mb1.compile()
    with pytest.raises(so.StatOxideError):
        so.bayes.sample_mclmc(cm1, n_draws=50, n_warmup=50, n_chains=2, compute_log_lik=False)
    with pytest.raises(so.StatOxideError):
        cm1.sample_mclmc(n_draws=50, n_warmup=50, n_chains=2, compute_log_lik=False)

    # N2 refusal: post-warmup eevpd > max_eevpd must fail explicitly with StatOxideError
    with pytest.raises(so.StatOxideError):
        so.bayes.sample_mclmc(
            cm,
            n_draws=100,
            n_warmup=0,
            n_chains=2,
            init_step_size=2.5,
            max_eevpd=1e-18,
            adapt_mass_matrix=False,
            compute_log_lik=False,
            seed=910,
        )


# =============================================================================
# 4. PyBool Rejection & Mass-Matrix / max_rank Validation
# =============================================================================


def test_wave_a4a_default_mass_matrix_is_fisher_diag() -> None:
    """S1 regression: default mass_matrix across NUTS/HMC/presets matches `fisher_diag`."""
    cm, _, _ = _build_correlated_linear_gaussian_model(n=60, p=3, seed=314)
    id_default = cm.sample_nuts(
        n_draws=40, n_warmup=60, n_chains=2, compute_log_lik=False, seed=101
    )
    id_fisher = cm.sample_nuts(
        n_draws=40,
        n_warmup=60,
        n_chains=2,
        mass_matrix="fisher_diag",
        compute_log_lik=False,
        seed=101,
    )
    id_diag = cm.sample_nuts(
        n_draws=40,
        n_warmup=60,
        n_chains=2,
        mass_matrix="diagonal",
        compute_log_lik=False,
        seed=101,
    )
    assert np.array_equal(id_default.posterior_array(), id_fisher.posterior_array())
    assert not np.array_equal(id_default.posterior_array(), id_diag.posterior_array())

    # HMC default == fisher_diag
    hmc_def = cm.sample_hmc(
        n_draws=30, n_warmup=50, n_chains=2, n_leapfrog=5, compute_log_lik=False, seed=102
    )
    hmc_fd = cm.sample_hmc(
        n_draws=30,
        n_warmup=50,
        n_chains=2,
        n_leapfrog=5,
        mass_matrix="fisher_diag",
        compute_log_lik=False,
        seed=102,
    )
    assert np.array_equal(hmc_def.posterior_array(), hmc_fd.posterior_array())

    # Presets default == fisher_diag
    rng = np.random.default_rng(123)
    x = rng.standard_normal((40, 2))
    y_lin = 0.5 + 1.2 * x[:, 0] - 0.8 * x[:, 1] + 0.3 * rng.standard_normal(40)
    y_bin = (y_lin > 0.5).astype(np.float64)
    r_lin_def = so.bayes.bayesian_linear_regression(
        x, y_lin, n_draws=30, n_warmup=40, n_chains=2, seed=103
    )
    r_lin_fd = so.bayes.bayesian_linear_regression(
        x, y_lin, n_draws=30, n_warmup=40, n_chains=2, mass_matrix="fisher_diag", seed=103
    )
    assert np.array_equal(
        r_lin_def["idata"].posterior_array(), r_lin_fd["idata"].posterior_array()
    )

    r_log_def = so.bayes.bayesian_logistic_regression(
        x, y_bin, n_draws=30, n_warmup=40, n_chains=2, seed=104
    )
    r_log_fd = so.bayes.bayesian_logistic_regression(
        x, y_bin, n_draws=30, n_warmup=40, n_chains=2, mass_matrix="fisher_diag", seed=104
    )
    assert np.array_equal(
        r_log_def["idata"].posterior_array(), r_log_fd["idata"].posterior_array()
    )

    y_8 = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    s_8 = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
    r_h_def = so.bayes.fit_hierarchical_normal(
        y_8, s_8, n_draws=30, n_warmup=40, n_chains=2, seed=105
    )
    r_h_fd = so.bayes.fit_hierarchical_normal(
        y_8, s_8, n_draws=30, n_warmup=40, n_chains=2, mass_matrix="fisher_diag", seed=105
    )
    assert np.array_equal(
        r_h_def["idata"].posterior_array(), r_h_fd["idata"].posterior_array()
    )


def test_wave_a4a_bool_rejection_and_mass_matrix_validation() -> None:
    mb = so.bayes.ModelBuilder()
    mb.normal_vec("z", 3, 0.0, 1.0)
    cm = mb.compile()

    for bad_bool in (True, False, np.bool_(True)):
        with pytest.raises(TypeError):
            cm.sample_nuts(n_draws=bad_bool, n_warmup=10, n_chains=1, compute_log_lik=False)
        with pytest.raises(TypeError):
            cm.sample_nuts(
                n_draws=10,
                n_warmup=10,
                n_chains=1,
                mass_matrix="low_rank",
                max_rank=bad_bool,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            cm.sample_nuts(
                n_draws=10,
                n_warmup=10,
                n_chains=1,
                target_accept=bad_bool,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            cm.sample_nuts(
                n_draws=10,
                n_warmup=10,
                n_chains=1,
                init_step_size=bad_bool,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            so.bayes.sample_walnuts(
                cm,
                n_draws=10,
                n_warmup=10,
                n_chains=1,
                max_halving_level=bad_bool,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            so.bayes.sample_walnuts(
                cm, n_draws=10, n_warmup=10, n_chains=1, seed=bad_bool, compute_log_lik=False
            )
        with pytest.raises(TypeError):
            so.bayes.sample_walnuts(
                cm,
                n_draws=10,
                n_warmup=10,
                n_chains=1,
                micro_energy_tol=bad_bool,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            so.bayes.sample_walnuts(
                cm,
                n_draws=10,
                n_warmup=10,
                n_chains=1,
                max_delta_h=bad_bool,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            so.bayes.sample_walnuts(
                cm,
                n_draws=10,
                n_warmup=10,
                n_chains=1,
                init_step_size=bad_bool,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            so.bayes.sample_mclmc(
                cm, n_draws=10, n_warmup=10, n_chains=bad_bool, compute_log_lik=False
            )
        with pytest.raises(TypeError):
            so.bayes.sample_mclmc(
                cm, n_draws=10, n_warmup=10, n_chains=1, seed=bad_bool, compute_log_lik=False
            )
        with pytest.raises(TypeError):
            so.bayes.sample_mclmc(
                cm,
                n_draws=5,
                n_warmup=5,
                n_chains=1,
                target_eevpd=bad_bool,
                max_eevpd=2.0,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            so.bayes.sample_mclmc(
                cm,
                n_draws=5,
                n_warmup=5,
                n_chains=1,
                init_step_size=bad_bool,
                max_eevpd=10.0,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            so.bayes.sample_mclmc(
                cm,
                n_draws=5,
                n_warmup=5,
                n_chains=1,
                init_l=bad_bool,
                max_eevpd=10.0,
                compute_log_lik=False,
            )
        with pytest.raises(TypeError):
            so.bayes.sample_mclmc(
                cm,
                n_draws=5,
                n_warmup=5,
                n_chains=1,
                init_radius=bad_bool,
                max_eevpd=10.0,
                compute_log_lik=False,
            )

    # S2 regression: bool sequences & bool NumPy arrays rejected on `init`
    for bad_init in (
        [True, False, True],
        [0.0, np.bool_(True), 1.0],
        np.array([True, False, True], dtype=bool),
        np.array([True, False, True, False, True], dtype=bool)[::2],
    ):
        with pytest.raises(TypeError):
            so.bayes.sample_walnuts(
                cm, n_draws=5, n_warmup=5, n_chains=1, init=bad_init, compute_log_lik=False
            )
        with pytest.raises(TypeError):
            so.bayes.sample_mclmc(
                cm, n_draws=5, n_warmup=5, n_chains=1, init=bad_init, compute_log_lik=False
            )
        with pytest.raises(TypeError):
            cm.sample_nuts(
                n_draws=5, n_warmup=5, n_chains=1, init=bad_init, compute_log_lik=False
            )

    # S2 regression: preset float params reject bool
    rng = np.random.default_rng(7)
    x_p = rng.standard_normal((20, 2))
    y_p = rng.standard_normal(20)
    with pytest.raises(TypeError):
        so.bayes.bayesian_linear_regression(
            x_p, y_p, beta_prior_sd=True, n_draws=10, n_warmup=10, n_chains=1
        )
    with pytest.raises(TypeError):
        so.bayes.bayesian_logistic_regression(
            x_p, (y_p > 0).astype(float), hdi_prob=True, n_draws=10, n_warmup=10, n_chains=1
        )

    # max_rank validation
    with pytest.raises(ValueError, match="max_rank"):
        cm.sample_nuts(
            n_draws=10,
            n_warmup=10,
            n_chains=1,
            mass_matrix="low_rank",
            max_rank=0,
            compute_log_lik=False,
        )
    with pytest.raises(ValueError, match="max_rank"):
        cm.sample_nuts(
            n_draws=10,
            n_warmup=10,
            n_chains=1,
            mass_matrix="fisher_diag",
            max_rank=4,
            compute_log_lik=False,
        )
    with pytest.raises(ValueError, match="invalid mass_matrix"):
        so.bayes.sample_walnuts(
            cm,
            n_draws=10,
            n_warmup=10,
            n_chains=1,
            mass_matrix="bogus",
            compute_log_lik=False,
        )


# =============================================================================
# 5. I3: 1T == 4T Bit-Determinism (FisherDiag, LowRank, WALNUTS, MCLMC)
# =============================================================================


def test_wave_a4a_1t_4t_bit_determinism() -> None:
    script = """
import json
import numpy as np
import statoxide as so

mb = so.bayes.ModelBuilder()
v = mb.normal("v", 0.0, 1.5)
mb.normal_vec("x", 4, v, 0.8)
cm = mb.compile()

id_fd = cm.sample_nuts(
    n_draws=40, n_warmup=60, n_chains=4, mass_matrix="fisher_diag", compute_log_lik=False, seed=42
)
id_lr = cm.sample_nuts(
    n_draws=40, n_warmup=60, n_chains=4, mass_matrix="low_rank", max_rank=3, compute_log_lik=False, seed=43
)
id_w = so.bayes.sample_walnuts(
    cm, n_draws=40, n_warmup=60, n_chains=4, mass_matrix="fisher_diag", compute_log_lik=False, seed=44
)
id_m = so.bayes.sample_mclmc(
    cm, n_draws=80, n_warmup=100, n_chains=4, compute_log_lik=False, seed=45
)
diag = id_m.mclmc_diagnostics()
payload = {
    "fd": id_fd.posterior_array().tobytes().hex(),
    "lr": id_lr.posterior_array().tobytes().hex(),
    "walnuts": id_w.posterior_array().tobytes().hex(),
    "mclmc": id_m.posterior_array().tobytes().hex(),
    "eevpd": diag["eevpd"].tobytes().hex(),
    "l_adapted": diag["l_adapted"].tobytes().hex(),
    "step_size": diag["step_size"].tobytes().hex(),
}
print(json.dumps(payload))
"""

    def _run(threads: int) -> str:
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = str(threads)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        return proc.stdout.strip()

    out_1t = _run(1)
    out_4t = _run(4)
    assert out_1t == out_4t
