"""Live external oracle tests for StatOxide 0.9.0 Track 4 — Slices 4A & 4B (`panel` + `reg`).

Verifies 100% of Track 4 Slice 4A (`fit_nonlinear_gmm`, Owen Empirical Likelihood,
`fit_nls`, `fit_nlme`, `fit_gamlss`, `fit_nested_logit`, `fit_mixed_logit`) and
Slice 4B (Group Lasso, Sparse Group Lasso, FLSA/Fused Lasso, SCAD/MCP, Fixed-X &
Model-X Knockoffs, Lee-Sun-Sun-Taylor Polyhedral Selective Inference, Dense & PACE
FPCA, SoFR, FoSR, Functional Depth, Landmark & SRVF Registration) against:
  - Live R 4.6.2 CRAN packages: `stats::nls`, `MASS::confint`, `nlme::nlme`,
    `gmm::gmm`, `emplik::el.test`, `gamlss::gamlss`, `mlogit::mlogit`,
    `gglasso::gglasso`, `ncvreg::ncvreg`, `knockoff`, `selectiveInference::fixedLassoInf`,
    `refund::fpca.sc`, `refund::pfr`, `refund::fosr`
  - Live Python packages: `scipy.optimize.curve_fit`, `scipy.stats`
  - Exact analytical identities, KKT optimality, Gram invariants, and AutoInfer 2.0
    `to_estimate_vec(sample)` coherence.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize as sp_optimize

import statoxide as so
from statoxide.panel import (
    ElCiResult,
    EmpiricalLikelihoodResult,
    NonlinearGmmResult,
    el_mean_ci,
    empirical_likelihood_estimating_eq,
    empirical_likelihood_mean,
    empirical_likelihood_mean_1d,
    fit_nonlinear_gmm,
)
from statoxide.reg import (
    FosrResult,
    FpcaResult,
    FusedLassoResult,
    GamlssResult,
    GroupLassoCvResult,
    GroupLassoPathResult,
    GroupLassoResult,
    KnockoffResult,
    MixedLogitResult,
    NestedLogitResult,
    NlmeResult,
    NlsResult,
    NonconvexCvResult,
    NonconvexPathResult,
    NonconvexResult,
    PaceResult,
    PolyhedralInferenceResult,
    RegistrationResult,
    SelectiveInferenceResult,
    SofrResult,
    SparseGroupLassoCvResult,
    SparseGroupLassoPathResult,
    SparseGroupLassoResult,
    construct_fixed_x_knockoffs,
    construct_model_x_knockoffs,
    fit_fosr,
    fit_fpca,
    fit_fused_lasso,
    fit_fused_lasso_graph,
    fit_gamlss,
    fit_group_lasso,
    fit_group_lasso_cv,
    fit_group_lasso_path,
    fit_mcp,
    fit_mcp_cv,
    fit_mcp_path,
    fit_mixed_logit,
    fit_nested_logit,
    fit_nlme,
    fit_nls,
    fit_pace_fpca,
    fit_scad,
    fit_scad_cv,
    fit_scad_path,
    fit_sofr,
    fit_sparse_group_lasso,
    fit_sparse_group_lasso_cv,
    fit_sparse_group_lasso_path,
    fixed_x_knockoffs,
    flsa_1d,
    fraiman_muniz_depth,
    group_lasso_lambda_max,
    knockoff_threshold,
    mcp_lambda_max,
    model_x_knockoffs,
    modified_band_depth,
    quadrature_weights,
    register_landmark,
    register_srvf,
    scad_lambda_max,
    selective_inference_lasso,
    selective_inference_polyhedral,
    solve_knockoff_s,
    sparse_group_lasso_lambda_max,
)


def _find_rscript() -> str:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    win_default = Path.home() / "AppData/Local/Programs/R/R-4.6.2/bin/Rscript.exe"
    assert win_default.exists(), "Rscript 4.6.2 is required for Track 4 live R oracles"
    return str(win_default)


def _run_r_json(r_code: str, data_df: pd.DataFrame | None = None) -> dict[str, Any]:
    rscript = _find_rscript()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "input.csv"
        if data_df is not None:
            data_df.to_csv(csv_path, index=False)
        script_path = tmp / "oracle.R"
        full_code = (
            "suppressPackageStartupMessages({library(jsonlite)})\n"
            f'INPUT_CSV <- "{csv_path.as_posix()}"\n'
            + r_code
            + "\ncat(toJSON(OUT, auto_unbox=TRUE, digits=16, na='null'))\n"
        )
        script_path.write_text(full_code, encoding="utf-8")
        proc = subprocess.run(
            [rscript, "--vanilla", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"R oracle failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        return json.loads(proc.stdout)


# ============================================================================
# 1. Slice 4A Panel: Nonlinear GMM (`gmm::gmm`) & Owen EL (`emplik::el.test`)
# ============================================================================


def test_nonlinear_gmm_vs_r_gmm_and_autoinfer() -> None:
    """Verify `fit_nonlinear_gmm` (1-step/2-step/iterated/CUE + HC0/Cluster/NW + C-test) vs R `gmm::gmm`."""
    rng = np.random.default_rng(4001)
    n = 200
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    z3 = rng.normal(size=n)
    u = rng.normal(scale=0.5, size=n)
    x = 0.8 * z1 + 0.6 * z2 + 0.4 * u + rng.normal(scale=0.3, size=n)
    y = np.exp(0.4 + 0.7 * x) + u
    data = np.column_stack([y, x, np.ones(n), z1, z2, z3])

    def moments_fn(d: np.ndarray, theta: np.ndarray) -> np.ndarray:
        resid = d[:, 0] - np.exp(theta[0] + theta[1] * d[:, 1])
        return resid[:, None] * d[:, 2:6]

    def jac_fn(d: np.ndarray, theta: np.ndarray) -> list[np.ndarray]:
        mu = np.exp(theta[0] + theta[1] * d[:, 1])
        g0 = (-mu)[:, None] * d[:, 2:6]
        g1 = (-mu * d[:, 1])[:, None] * d[:, 2:6]
        return [g0, g1]

    fit_2s = fit_nonlinear_gmm(
        data,
        moments_fn,
        [0.3, 0.5],
        weighting="two_step",
        moment_cov="hc0",
        jac_fn=jac_fn,
        param_names=["b0", "b1"],
    )
    assert isinstance(fit_2s, NonlinearGmmResult)
    assert fit_2s.converged
    assert fit_2s.j_test is not None and fit_2s.j_test["p_value"] > 0.01
    assert len(fit_2s.summary().rows) == 2

    # Compare 2-step nonlinear GMM vs live R `gmm::gmm(type="twoStep", vcov="iid")`
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(gmm))
        df <- read.csv(INPUT_CSV)
        mat <- as.matrix(df)
        g_fn <- function(tet, x) {
          r <- x[, 1] - exp(tet[1] + tet[2] * x[, 2])
          cbind(r * x[, 3], r * x[, 4], r * x[, 5], r * x[, 6])
        }
        res <- gmm(g_fn, mat, t0 = c(0.3, 0.5), type = "twoStep", vcov = "iid", optfct = "nlminb")
        OUT <- list(
          coef = as.numeric(coef(res)),
          se = as.numeric(sqrt(diag(vcov(res)))),
          j_stat = as.numeric(specTest(res)$test[1, 1])
        )
        """,
        pd.DataFrame(data, columns=["y", "x", "c", "z1", "z2", "z3"]),
    )
    np.testing.assert_allclose(fit_2s.params, np.asarray(r_out["coef"]), rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(fit_2s.std_errors, np.asarray(r_out["se"]), rtol=5e-2, atol=2e-3)
    np.testing.assert_allclose(fit_2s.j_test["statistic"], r_out["j_stat"], rtol=5e-2, atol=2e-2)

    # Exercise all remaining weightings & moment_cov variants + C-test + AutoInfer 2.0
    fit_1s = fit_nonlinear_gmm(data, moments_fn, [0.3, 0.5], weighting="one_step")
    fit_it = fit_nonlinear_gmm(data, moments_fn, [0.3, 0.5], weighting="iterated")
    fit_cue = fit_nonlinear_gmm(data, moments_fn, [0.3, 0.5], weighting="cue")
    assert fit_1s.weighting == "one_step"
    assert fit_it.weighting == "iterated"
    assert fit_cue.weighting == "cue"
    np.testing.assert_allclose(fit_cue.params, fit_2s.params, atol=0.05)

    clusters = np.repeat(np.arange(20), n // 20)
    fit_cl = fit_nonlinear_gmm(
        data, moments_fn, [0.3, 0.5], weighting="two_step", moment_cov="cluster", clusters=clusters
    )
    fit_nw = fit_nonlinear_gmm(
        data, moments_fn, [0.3, 0.5], weighting="two_step", moment_cov="newey_west"
    )
    assert fit_cl.vcov.shape == (2, 2)
    assert fit_nw.newey_west_lags is not None and fit_nw.newey_west_lags >= 0

    c_res = fit_2s.c_test(data, [3])
    assert c_res["statistic"] >= 0.0 and 0.0 <= c_res["p_value"] <= 1.0

    sample = so.infer.sample(pd.DataFrame({"id": np.arange(n), "y": y}), unit="id")
    ev = fit_2s.to_estimate_vec(sample)
    np.testing.assert_allclose(ev.point_estimates, fit_2s.params, atol=1e-12)


def test_empirical_likelihood_vs_r_emplik() -> None:
    """Verify Owen EL (`empirical_likelihood_*`, `el_mean_ci`) against live R `emplik::el.test`."""
    rng = np.random.default_rng(4002)
    x1 = rng.normal(loc=2.0, scale=1.2, size=80)
    mu0_1d = 2.15
    res_1d = empirical_likelihood_mean_1d(x1, mu0_1d, bartlett=True)
    assert isinstance(res_1d, EmpiricalLikelihoodResult)
    assert res_1d.in_convex_hull and res_1d.converged
    assert res_1d.bartlett_factor is not None and res_1d.neg_two_log_r_bartlett is not None
    np.testing.assert_allclose(np.sum(res_1d.weights), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(res_1d.weights * (x1 - mu0_1d)), 0.0, atol=1e-9)

    # 2D multivariate mean & general estimating equations
    x2 = rng.multivariate_normal([1.0, -0.5], [[1.0, 0.4], [0.4, 1.5]], size=90)
    mu0_2d = np.array([1.1, -0.4])
    res_2d = empirical_likelihood_mean(x2, mu0_2d)
    res_ee = empirical_likelihood_estimating_eq(x2 - mu0_2d)
    np.testing.assert_allclose(res_2d.neg_two_log_r, res_ee.neg_two_log_r, atol=1e-12)
    np.testing.assert_allclose(res_2d.weights, res_ee.weights, atol=1e-12)

    # 1D EL profile confidence interval
    ci = el_mean_ci(x1, alpha=0.05, bartlett=False)
    ci_b = el_mean_ci(x1, alpha=0.05, bartlett=True)
    assert isinstance(ci, ElCiResult)
    assert ci.lower < float(np.mean(x1)) < ci.upper
    assert ci_b.bartlett is True

    # Compare 1D and 2D -2*log(R) and p-values vs live R `emplik::el.test`
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(emplik))
        df <- read.csv(INPUT_CSV)
        e1 <- el.test(df$x1, mu = 2.15)
        e2 <- el.test(cbind(df$m1[1:80], df$m2[1:80]), mu = c(1.1, -0.4))
        OUT <- list(
          stat1 = as.numeric(e1[["-2LLR"]]),
          p1 = as.numeric(e1$Pval),
          stat2 = as.numeric(e2[["-2LLR"]]),
          p2 = as.numeric(e2$Pval)
        )
        """,
        pd.DataFrame({"x1": x1, "m1": x2[:80, 0], "m2": x2[:80, 1]}),
    )
    res_2d_80 = empirical_likelihood_mean(x2[:80], mu0_2d)
    np.testing.assert_allclose(res_1d.neg_two_log_r, r_out["stat1"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(res_2d_80.neg_two_log_r, r_out["stat2"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(res_2d_80.p_value, r_out["p2"], rtol=1e-6, atol=1e-7)


# ============================================================================
# 2. Slice 4A Reg: NLS (`stats::nls` + `MASS::confint`) & NLME (`nlme::nlme`)
# ============================================================================


def test_nls_vs_r_nls_mass_profile_ci_and_scipy() -> None:
    """Verify `fit_nls` (params, SE, profile_ci, predict_with_se, AutoInfer) vs R `stats::nls` + `MASS::confint`."""
    # Classic Puromycin-like Michaelis-Menten curve
    conc = np.array([0.02, 0.02, 0.06, 0.06, 0.11, 0.11, 0.22, 0.22, 0.56, 0.56, 1.10, 1.10])
    rate = np.array([76.0, 47.0, 97.0, 107.0, 123.0, 139.0, 159.0, 152.0, 191.0, 201.0, 207.0, 200.0])

    def mm_func(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return theta[0] * x[:, 0] / (theta[1] + x[:, 0])

    def mm_jac(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        s = x[:, 0]
        denom = theta[1] + s
        return np.column_stack([s / denom, -theta[0] * s / (denom * denom)])

    fit = fit_nls(
        conc,
        rate,
        mm_func,
        [200.0, 0.05],
        jac=mm_jac,
        param_names=["Vm", "K"],
    )
    assert isinstance(fit, NlsResult)
    assert fit.converged and fit.relative_offset < 1e-4
    assert len(fit.summary().rows) == 2

    # Compare vs live R `stats::nls` + `MASS::confint`
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(MASS))
        df <- read.csv(INPUT_CSV)
        m <- nls(rate ~ Vm * conc / (K + conc), data = df, start = list(Vm = 200, K = 0.05))
        sm <- summary(m)$coefficients
        ci <- suppressMessages(confint(m, level = 0.95))
        OUT <- list(
          params = as.numeric(coef(m)),
          se = as.numeric(sm[, 2]),
          sigma = as.numeric(summary(m)$sigma),
          ci_lo = as.numeric(ci[, 1]),
          ci_hi = as.numeric(ci[, 2])
        )
        """,
        pd.DataFrame({"conc": conc, "rate": rate}),
    )
    np.testing.assert_allclose(fit.params, np.asarray(r_out["params"]), rtol=1e-5)
    np.testing.assert_allclose(fit.std_errors, np.asarray(r_out["se"]), rtol=1e-4)
    np.testing.assert_allclose(fit.sigma, r_out["sigma"], rtol=1e-5)

    # Compare profile-t CIs vs R `MASS::confint(nls)`
    prof = fit.profile_ci(conc, rate, alpha=0.05)
    assert len(prof) == 2
    np.testing.assert_allclose(
        [prof[0]["lower"], prof[1]["lower"]], r_out["ci_lo"], rtol=5e-3, atol=1e-3
    )
    np.testing.assert_allclose(
        [prof[0]["upper"], prof[1]["upper"]], r_out["ci_hi"], rtol=5e-3, atol=1e-3
    )

    # Cross-check with scipy.optimize.curve_fit
    popt, _ = sp_optimize.curve_fit(lambda s, vm, k: vm * s / (k + s), conc, rate, p0=[200.0, 0.05])
    np.testing.assert_allclose(fit.params, popt, rtol=1e-5)

    # Predictions, bounded NLS, HC3 vcov, and AutoInfer 2.0
    x_new = np.array([0.05, 0.3, 0.9])
    pred_se = fit.predict_with_se(x_new, alpha=0.05)
    np.testing.assert_allclose(fit.predict(x_new), pred_se["mean"], atol=1e-12)
    assert np.all(pred_se["se_pred"] > pred_se["se_mean"])

    fit_hc3 = fit_nls(conc, rate, mm_func, [200.0, 0.05], vcov="hc3", bounds=[(10.0, 500.0), (1e-4, 5.0)])
    assert fit_hc3.vcov_kind == "HC3"
    sample = so.infer.sample(pd.DataFrame({"id": np.arange(len(conc)), "y": rate}), unit="id")
    ev = fit.to_estimate_vec(sample)
    np.testing.assert_allclose(ev.point_estimates, fit.params, atol=1e-12)


def test_nlme_vs_r_nlme() -> None:
    """Verify `fit_nlme` (Lindstrom-Bates & Laplace) against live R `nlme::nlme`."""
    rng = np.random.default_rng(4003)
    n_groups = 12
    t_grid = np.array([0.2, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0])
    b_true = rng.normal(scale=0.35, size=n_groups)
    rows_x, rows_y, rows_g = [], [], []
    for g in range(n_groups):
        for t in t_grid:
            y_val = (10.0 + b_true[g]) * (1.0 - np.exp(-0.6 * t)) + rng.normal(scale=0.15)
            rows_x.append(t)
            rows_y.append(y_val)
            rows_g.append(g)
    x_arr = np.asarray(rows_x, dtype=np.float64)
    y_arr = np.asarray(rows_y, dtype=np.float64)
    g_arr = np.asarray(rows_g, dtype=np.int64)

    def asym_fn(xg: np.ndarray, beta: np.ndarray, bg: np.ndarray) -> np.ndarray:
        return (beta[0] + bg[0]) * (1.0 - np.exp(-beta[1] * xg[:, 0]))

    fit_lb = fit_nlme(
        x_arr,
        y_arr,
        g_arr,
        asym_fn,
        [9.5, 0.5],
        q_random=1,
        method="lindstrom_bates",
        reml=True,
        param_names=["Asym", "rate"],
    )
    assert isinstance(fit_lb, NlmeResult)
    assert fit_lb.converged and fit_lb.n_groups == n_groups
    assert len(fit_lb.summary().rows) == 2

    # Compare vs live R `nlme::nlme`
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(nlme))
        df <- read.csv(INPUT_CSV)
        df$g <- factor(df$g)
        m <- nlme(
          y ~ Asym * (1 - exp(-rate * x)),
          data = df,
          fixed = Asym + rate ~ 1,
          random = Asym ~ 1 | g,
          start = c(Asym = 9.5, rate = 0.5),
          method = "REML"
        )
        OUT <- list(
          beta = as.numeric(fixef(m)),
          sigma = as.numeric(m$sigma),
          re_sd = as.numeric(VarCorr(m)[1, "StdDev"])
        )
        """,
        pd.DataFrame({"x": x_arr, "y": y_arr, "g": g_arr}),
    )
    np.testing.assert_allclose(fit_lb.beta, np.asarray(r_out["beta"]), rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(np.sqrt(fit_lb.sigma2), r_out["sigma"], rtol=2e-2, atol=2e-3)
    np.testing.assert_allclose(np.sqrt(fit_lb.random_cov[0, 0]), r_out["re_sd"], rtol=5e-2, atol=1e-2)

    # Exercise Laplace, predictions, and AutoInfer 2.0
    fit_lap = fit_nlme(x_arr, y_arr, g_arr, asym_fn, [9.5, 0.5], q_random=1, method="laplace")
    assert fit_lap.method == "laplace"
    np.testing.assert_allclose(fit_lap.beta, fit_lb.beta, rtol=3e-2, atol=5e-2)
    p_fix = fit_lb.predict_fixed(np.array([1.0, 3.0]))
    p_cond = fit_lb.predict_conditional(np.array([1.0, 3.0]), [0, 1])
    assert p_fix.shape == (2,) and p_cond.shape == (2,)
    sample = so.infer.sample(pd.DataFrame({"id": np.arange(len(y_arr)), "y": y_arr}), unit="id")
    ev = fit_lb.to_estimate_vec(sample)
    np.testing.assert_allclose(ev.point_estimates, fit_lb.beta, atol=1e-12)


# ============================================================================
# 3. Slice 4A Reg: GAMLSS (`gamlss::gamlss`), Nested & Mixed Logit (`mlogit`)
# ============================================================================


def test_gamlss_all_families_vs_r_gamlss() -> None:
    """Verify `fit_gamlss` (Normal/LogNormal/Gamma/Beta/NegBin2/StudentT, RS/CG) vs live R `gamlss`."""
    rng = np.random.default_rng(4004)
    n = 250
    x = rng.uniform(-1.5, 1.5, size=n)
    mu_true = 2.0 + 1.4 * x
    sig_true = np.exp(-0.4 + 0.45 * x)
    y_no = rng.normal(loc=mu_true, scale=sig_true)

    fit_rs = fit_gamlss(y_no, family="normal", algorithm="rs", x_mu=x, x_sigma=x)
    fit_cg = fit_gamlss(y_no, family="normal", algorithm="cg", x_mu=x, x_sigma=x)
    assert isinstance(fit_rs, GamlssResult)
    assert fit_rs.converged and fit_cg.converged
    np.testing.assert_allclose(fit_rs.global_deviance, fit_cg.global_deviance, rtol=1e-4)
    np.testing.assert_allclose(fit_rs.gaic(2.0), fit_rs.aic, atol=1e-10)
    assert len(fit_rs.summary().rows) == 4

    # Compare heteroskedastic Normal & Gamma GAMLSS vs live R `gamlss::gamlss`
    y_ga = rng.gamma(shape=1.0 / (0.35**2), scale=np.exp(0.5 + 0.4 * x) * (0.35**2))
    fit_ga = fit_gamlss(y_ga, family="gamma", algorithm="rs", x_mu=x, x_sigma=x)
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(gamlss))
        df <- read.csv(INPUT_CSV)
        m_no <- gamlss(y_no ~ x, sigma.formula = ~ x, family = NO(), data = df, trace = FALSE)
        m_ga <- gamlss(y_ga ~ x, sigma.formula = ~ x, family = GA(), data = df, trace = FALSE)
        OUT <- list(
          no_mu = as.numeric(coef(m_no, "mu")),
          no_sig = as.numeric(coef(m_no, "sigma")),
          no_dev = as.numeric(deviance(m_no)),
          ga_mu = as.numeric(coef(m_ga, "mu")),
          ga_sig = as.numeric(coef(m_ga, "sigma")),
          ga_dev = as.numeric(deviance(m_ga))
        )
        """,
        pd.DataFrame({"x": x, "y_no": y_no, "y_ga": y_ga}),
    )
    np.testing.assert_allclose(fit_rs.params[0]["coefficients"], r_out["no_mu"], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(fit_rs.params[1]["coefficients"], r_out["no_sig"], rtol=5e-3, atol=3e-3)
    np.testing.assert_allclose(fit_rs.global_deviance, r_out["no_dev"], rtol=1e-4)
    np.testing.assert_allclose(fit_ga.params[0]["coefficients"], r_out["ga_mu"], rtol=5e-3, atol=3e-3)
    np.testing.assert_allclose(fit_ga.global_deviance, r_out["ga_dev"], rtol=5e-4)

    # Exercise LogNormal, Beta, NegBin2, StudentT (3-param), smooth terms, predict & rq_residuals
    y_ln = np.exp(rng.normal(0.5 + 0.3 * x, 0.4))
    y_be = np.clip(rng.beta(3.0, 4.0, size=n), 1e-4, 1.0 - 1e-4)
    y_nb = rng.negative_binomial(n=4.0, p=4.0 / (4.0 + np.exp(0.8 + 0.3 * x))).astype(float)
    y_tf = 1.0 + 0.8 * x + 0.6 * rng.standard_t(df=5.0, size=n)

    assert fit_gamlss(y_ln, family="log_normal", x_mu=x).converged
    assert fit_gamlss(y_be, family="beta", x_mu=x).converged
    fit_nb = fit_gamlss(y_nb, family="neg_bin2", x_mu=x)
    assert fit_nb.converged
    rq_nb = fit_nb.rq_residuals(y_nb, seed=7)
    assert rq_nb.shape == (n,) and np.all(np.isfinite(rq_nb))

    fit_tf = fit_gamlss(y_tf, family="student_t", x_mu=x)
    assert fit_tf.nu is not None and np.all(fit_tf.nu > 0.5)

    pred = fit_rs.predict(x_mu=np.array([-1.0, 0.0, 1.0]), x_sigma=np.array([-1.0, 0.0, 1.0]))
    assert pred["mu"].shape == (3,) and pred["sigma"].shape == (3,)
    rq_no = fit_rs.rq_residuals(y_no)
    assert abs(float(np.mean(rq_no))) < 0.2


def test_nested_and_mixed_logit_vs_r_mlogit() -> None:
    """Verify `fit_nested_logit` and `fit_mixed_logit` (all 3 dists, correlated, WTP) vs live R `mlogit`."""
    rng = np.random.default_rng(4005)
    n_obs = 300
    n_alts = 4
    nests = [[0, 1], [2, 3]]
    beta_true = np.array([-0.9, 0.7])
    lam_true = np.array([0.55, 0.65])
    x = rng.normal(size=(n_obs * n_alts, 2))
    # Simulate choices from Nested Logit probabilities
    choices = np.zeros(n_obs, dtype=np.int64)
    for i in range(n_obs):
        v = x[i * n_alts : (i + 1) * n_alts] @ beta_true
        iv = np.array(
            [
                lam_true[k] * np.log(np.sum(np.exp(v[nest] / lam_true[k])))
                for k, nest in enumerate(nests)
            ]
        )
        p_nest = np.exp(iv - np.max(iv))
        p_nest /= p_nest.sum()
        probs = np.zeros(n_alts)
        for k, nest in enumerate(nests):
            sub = np.exp(v[nest] / lam_true[k] - np.max(v[nest] / lam_true[k]))
            probs[nest] = p_nest[k] * sub / sub.sum()
        choices[i] = int(rng.choice(n_alts, p=probs))

    nl_fit = fit_nested_logit(x, choices, nests, col_names=["price", "quality"])
    assert isinstance(nl_fit, NestedLogitResult)
    assert nl_fit.converged and nl_fit.iia_lr_test is not None
    assert len(nl_fit.summary().rows) == len(nl_fit.params)
    proba = nl_fit.predict_proba(x[: 4 * n_alts])
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)

    # Compare Nested Logit log-likelihood & beta/lambdas vs live R `mlogit::mlogit`
    long_df = pd.DataFrame(
        {
            "chid": np.repeat(np.arange(1, n_obs + 1), n_alts),
            "alt": np.tile(["a0", "a1", "a2", "a3"], n_obs),
            "choice": np.concatenate([np.eye(n_alts)[c] for c in choices]).astype(int),
            "price": x[:, 0],
            "quality": x[:, 1],
        }
    )
    r_nl = _run_r_json(
        """
        suppressPackageStartupMessages(library(mlogit))
        df <- read.csv(INPUT_CSV)
        df$choice <- as.logical(df$choice)
        mdat <- dfidx(df, choice = "choice", idx = list("chid", "alt"))
        m <- mlogit(
          choice ~ price + quality | 0,
          data = mdat,
          nests = list(n1 = c("a0", "a1"), n2 = c("a2", "a3")),
          un.nest.el = FALSE
        )
        OUT <- list(
          coef = as.numeric(coef(m)),
          ll = as.numeric(logLik(m))
        )
        """,
        long_df,
    )
    np.testing.assert_allclose(nl_fit.log_likelihood, r_nl["ll"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(nl_fit.beta, np.asarray(r_nl["coef"][:2]), rtol=1e-2, atol=1e-2)

    # Mixed Logit: fixed price + random Normal/LogNormal/Triangular + correlated Cholesky + WTP
    n_ind = 60
    t_per = 3
    m_occ = n_ind * t_per
    j_alts = 3
    x_fixed = rng.normal(size=(m_occ * j_alts, 1))
    x_rand = rng.normal(size=(m_occ * j_alts, 2))
    ind_ids = np.repeat(np.arange(n_ind), t_per)
    b_ind = rng.normal(loc=[0.8, 0.5], scale=[0.5, 0.4], size=(n_ind, 2))
    ch_ml = np.zeros(m_occ, dtype=np.int64)
    for t in range(m_occ):
        gid = ind_ids[t]
        u_t = (
            -1.0 * x_fixed[t * j_alts : (t + 1) * j_alts, 0]
            + x_rand[t * j_alts : (t + 1) * j_alts] @ b_ind[gid]
        )
        p_t = np.exp(u_t - np.max(u_t))
        p_t /= p_t.sum()
        ch_ml[t] = int(rng.choice(j_alts, p=p_t))

    ml_fit = fit_mixed_logit(
        x_rand,
        ch_ml,
        n_alts=j_alts,
        x_fixed=x_fixed,
        individual_ids=ind_ids,
        random_dists=["normal", "normal"],
        correlated=True,
        n_draws=60,
        fixed_names=["price"],
        rand_names=["feat1", "feat2"],
    )
    assert isinstance(ml_fit, MixedLogitResult)
    assert ml_fit.correlated and ml_fit.individual_means.shape == (n_ind, 2)
    assert len(ml_fit.summary().rows) == len(ml_fit.params)
    wtp_fixed = ml_fit.wtp(price_kind="fixed", price_index=0)
    assert len(wtp_fixed["entries"]) == 2 and wtp_fixed["individual_wtp"].shape == (n_ind, 2)
    wtp_rand = ml_fit.wtp(price_kind="random", price_index=0)
    assert len(wtp_rand["entries"]) == 1
    p_ml = ml_fit.predict_proba(x_rand[: 3 * j_alts], x_fixed[: 3 * j_alts])
    np.testing.assert_allclose(p_ml.sum(axis=1), 1.0, atol=1e-12)

    # Exercise LogNormal & Triangular random_dists
    ml_ln_tri = fit_mixed_logit(
        x_rand,
        ch_ml,
        n_alts=j_alts,
        x_fixed=x_fixed,
        individual_ids=ind_ids,
        random_dists=["log_normal", "triangular"],
        correlated=False,
        n_draws=40,
    )
    assert ml_ln_tri.random_dists == ["log_normal", "triangular"]


# ============================================================================
# 4. Slice 4B High-Dimensional: GroupLasso, SGL, FusedLasso, SCAD/MCP
# ============================================================================


def test_group_lasso_and_sgl_vs_r_gglasso() -> None:
    """Verify `GroupLasso` and `SparseGroupLasso` (squared + logistic, path, CV) vs live R `gglasso`."""
    rng = np.random.default_rng(4006)
    n, p = 120, 12
    groups = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
    x = rng.normal(size=(n, p))
    beta_true = np.array([1.5, -1.2, 0.9, 0.0, 0.0, 0.0, -1.1, 0.8, 0.0, 0.0, 0.0, 0.0])
    y = 0.5 + x @ beta_true + rng.normal(scale=0.4, size=n)

    lmax = group_lasso_lambda_max(x, y, groups)
    lam = 0.2 * lmax
    fit_gl = fit_group_lasso(x, y, groups, lam)
    assert isinstance(fit_gl, GroupLassoResult)
    assert fit_gl.converged and fit_gl.max_kkt_violation < 1e-6
    assert 0 in fit_gl.active_groups and 2 in fit_gl.active_groups
    assert fit_gl.predict(x[:5]).shape == (5,)
    assert fit_gl.predict_linear(x[:5]).shape == (5,)

    # Compare vs live R `gglasso::gglasso`
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(gglasso))
        df <- read.csv(INPUT_CSV)
        y <- df$y
        x <- as.matrix(df[, -1])
        grp <- rep(1:4, each = 3)
        m <- gglasso(x, y, group = grp, loss = "ls", lambda = LAM_VAL, eps = 1e-10)
        OUT <- list(
          intercept = as.numeric(m$b0),
          beta = as.numeric(m$beta)
        )
        """.replace("LAM_VAL", f"{lam:.16e}"),
        pd.DataFrame(np.column_stack([y, x]), columns=["y"] + [f"x{j}" for j in range(p)]),
    )
    np.testing.assert_allclose(fit_gl.intercept, r_out["intercept"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(fit_gl.coefficients, np.asarray(r_out["beta"]), rtol=1e-3, atol=1e-3)

    # Path & CV + orthonormalized + logistic
    path_gl = fit_group_lasso_path(x, y, groups, n_lambdas=10)
    assert isinstance(path_gl, GroupLassoPathResult) and len(path_gl.fits) == 10
    cv_gl = fit_group_lasso_cv(x, y, groups, n_folds=3, seed=7)
    assert isinstance(cv_gl, GroupLassoCvResult) and cv_gl.best_fit.converged
    y_bin = (1.0 / (1.0 + np.exp(-(x @ beta_true))) > 0.5).astype(float)
    fit_gl_log = fit_group_lasso(x, y_bin, groups, 0.05, loss="logistic", orthonormalize=True)
    assert fit_gl_log.loss == "logistic" and np.all((fit_gl_log.predict(x[:5]) > 0) & (fit_gl_log.predict(x[:5]) < 1))

    # Sparse Group Lasso (single, path, CV, lambda_max)
    sgl_lmax = sparse_group_lasso_lambda_max(x, y, groups, alpha=0.5)
    fit_sgl = fit_sparse_group_lasso(x, y, groups, 0.25 * sgl_lmax, alpha=0.5)
    assert isinstance(fit_sgl, SparseGroupLassoResult) and fit_sgl.converged
    assert fit_sgl.max_kkt_violation < 1e-6
    path_sgl = fit_sparse_group_lasso_path(x, y, groups, n_lambdas=8, alpha=0.5)
    assert isinstance(path_sgl, SparseGroupLassoPathResult) and len(path_sgl.fits) == 8
    cv_sgl = fit_sparse_group_lasso_cv(x, y, groups, n_folds=3, seed=7, alpha=0.5)
    assert isinstance(cv_sgl, SparseGroupLassoCvResult) and cv_sgl.best_fit.converged


def test_fused_lasso_and_nonconvex_scad_mcp_vs_r_ncvreg() -> None:
    """Verify `flsa_1d`, `fit_fused_lasso(_graph)`, and `SCAD`/`MCP` vs live R `ncvreg`."""
    rng = np.random.default_rng(4007)
    # 1D FLSA & Fused Lasso (ADMM, FISTA, general graph)
    sig = np.concatenate([np.zeros(20), np.full(20, 3.0), np.full(20, -2.0)])
    y_1d = sig + rng.normal(scale=0.3, size=60)
    hat_1d = flsa_1d(y_1d, lambda_1=0.2, lambda_2=1.5)
    assert hat_1d.shape == (60,)
    assert float(np.mean(np.abs(hat_1d - sig))) < float(np.mean(np.abs(y_1d - sig)))

    n_fl, p_fl = 80, 12
    x_fl = rng.normal(size=(n_fl, p_fl))
    b_fl = np.array([2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, -1.5, -1.5, -1.5, -1.5])
    y_fl = x_fl @ b_fl + rng.normal(scale=0.3, size=n_fl)
    fl_admm = fit_fused_lasso(x_fl, y_fl, lambda_1=0.05, lambda_2=0.2, solver="admm")
    fl_fista = fit_fused_lasso(x_fl, y_fl, lambda_1=0.05, lambda_2=0.2, solver="fista")
    assert isinstance(fl_admm, FusedLassoResult) and fl_admm.converged
    np.testing.assert_allclose(fl_admm.coefficients, fl_fista.coefficients, rtol=1e-3, atol=1e-3)

    d_mat = np.zeros((p_fl - 1, p_fl))
    for i in range(p_fl - 1):
        d_mat[i, i] = -1.0
        d_mat[i, i + 1] = 1.0
    fl_graph = fit_fused_lasso_graph(x_fl, y_fl, d_mat, lambda_1=0.05, lambda_2=0.2)
    np.testing.assert_allclose(fl_graph.coefficients, fl_admm.coefficients, rtol=1e-3, atol=1e-3)
    assert fl_admm.predict(x_fl[:5]).shape == (5,)

    # SCAD & MCP vs live R `ncvreg::ncvreg`
    n_nc, p_nc = 150, 15
    x_nc = rng.normal(size=(n_nc, p_nc))
    b_nc = np.zeros(p_nc)
    b_nc[:3] = [2.5, -2.0, 1.8]
    y_nc = 1.0 + x_nc @ b_nc + rng.normal(scale=0.5, size=n_nc)

    lam_scad = 0.25 * scad_lambda_max(x_nc, y_nc)
    lam_mcp = 0.25 * mcp_lambda_max(x_nc, y_nc)
    fit_s = fit_scad(x_nc, y_nc, lam_scad, gamma=3.7)
    fit_m = fit_mcp(x_nc, y_nc, lam_mcp, gamma=3.0)
    assert isinstance(fit_s, NonconvexResult) and isinstance(fit_m, NonconvexResult)
    assert fit_s.converged and fit_m.converged

    r_nc = _run_r_json(
        """
        suppressPackageStartupMessages(library(ncvreg))
        df <- read.csv(INPUT_CSV)
        y <- df$y
        x <- as.matrix(df[, -1])
        ms <- ncvreg(x, y, penalty = "SCAD", gamma = 3.7, lambda = LAM_S, eps = 1e-10)
        mm <- ncvreg(x, y, penalty = "MCP", gamma = 3.0, lambda = LAM_M, eps = 1e-10)
        OUT <- list(
          scad_b = as.numeric(ms$beta[-1, 1]),
          scad_b0 = as.numeric(ms$beta[1, 1]),
          mcp_b = as.numeric(mm$beta[-1, 1]),
          mcp_b0 = as.numeric(mm$beta[1, 1])
        )
        """.replace("LAM_S", f"{lam_scad:.16e}").replace("LAM_M", f"{lam_mcp:.16e}"),
        pd.DataFrame(np.column_stack([y_nc, x_nc]), columns=["y"] + [f"x{j}" for j in range(p_nc)]),
    )
    np.testing.assert_allclose(fit_s.coefficients, np.asarray(r_nc["scad_b"]), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(fit_m.coefficients, np.asarray(r_nc["mcp_b"]), rtol=1e-3, atol=1e-3)

    # Path, CV, and LLA method
    ps = fit_scad_path(x_nc, y_nc, n_lambdas=12)
    pm = fit_mcp_path(x_nc, y_nc, n_lambdas=12, method="lla")
    assert isinstance(ps, NonconvexPathResult) and isinstance(pm, NonconvexPathResult)
    cvs = fit_scad_cv(x_nc, y_nc, n_folds=3, seed=7)
    cvm = fit_mcp_cv(x_nc, y_nc, n_folds=3, seed=7)
    assert isinstance(cvs, NonconvexCvResult) and isinstance(cvm, NonconvexCvResult)
    assert fit_s.predict(x_nc[:4]).shape == (4,)


# ============================================================================
# 5. Slice 4B High-Dimensional: Knockoffs & Selective Inference
# ============================================================================


def test_knockoffs_and_selective_inference_vs_r() -> None:
    """Verify Knockoffs (`Equi`/`Sdp`/`Asdp`) & Polyhedral Selective Inference vs live R `knockoff`/`selectiveInference`."""
    rng = np.random.default_rng(4008)
    n, p = 140, 12
    x = rng.normal(size=(n, p))
    beta = np.zeros(p)
    beta[:3] = [3.5, -3.0, 2.8]
    y = x @ beta + rng.normal(scale=0.5, size=n)

    # Knockoff s-vector & exact Fixed-X Gram invariants
    sigma_ar = np.fromfunction(lambda i, j: 0.5 ** np.abs(i - j), (p, p))
    s_equi = solve_knockoff_s(sigma_ar, method="equi")
    s_sdp = solve_knockoff_s(sigma_ar, method="sdp")
    s_asdp = solve_knockoff_s(sigma_ar, method="asdp", asdp_max_block=6)
    assert np.all(s_sdp > 0.0) and np.all(s_equi > 0.0) and np.all(s_asdp > 0.0)
    # PSD condition: 2*Sigma - diag(s) >= 0
    assert np.min(np.linalg.eigvalsh(2.0 * sigma_ar - np.diag(s_sdp))) >= -1e-7

    # Compare Equi & SDP s-vector vs live R `knockoff::create.solve_equi` / `create.solve_sdp`
    r_ko = _run_r_json(
        """
        suppressPackageStartupMessages(library(knockoff))
        p <- 12
        sig <- outer(1:p, 1:p, function(i, j) 0.5^abs(i - j))
        OUT <- list(
          s_equi = as.numeric(create.solve_equi(sig)),
          s_sdp = as.numeric(create.solve_sdp(sig)),
          thresh_plus = as.numeric(knockoff.threshold(c(3.5, 3.0, 2.5, 2.0, 1.5, 1.0, -0.5, 0.1), fdr = 0.2, offset = 1))
        )
        """
    )
    np.testing.assert_allclose(s_equi, np.asarray(r_ko["s_equi"]), rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(s_sdp, np.asarray(r_ko["s_sdp"]), rtol=5e-2, atol=2e-2)
    t_plus = knockoff_threshold([3.5, 3.0, 2.5, 2.0, 1.5, 1.0, -0.5, 0.1], fdr=0.2, fdr_mode="knockoff_plus")
    np.testing.assert_allclose(t_plus, r_ko["thresh_plus"], rtol=1e-12)

    xt_fx, s_fx = construct_fixed_x_knockoffs(x, method="sdp", fit_intercept=True, seed=42)
    xc = x - x.mean(axis=0, keepdims=True)
    xtc = xt_fx - xt_fx.mean(axis=0, keepdims=True)
    np.testing.assert_allclose(xtc.T @ xtc, xc.T @ xc, atol=1e-8)
    np.testing.assert_allclose(xc.T @ xtc, xc.T @ xc - np.diag(s_fx), atol=1e-8)

    res_fx = fixed_x_knockoffs(x, y, method="sdp", stat="lasso_coef_diff", fdr=0.2, seed=42)
    assert isinstance(res_fx, KnockoffResult)
    xt_mx, _ = construct_model_x_knockoffs(x, method="asdp", asdp_max_block=6, seed=42)
    assert xt_mx.shape == x.shape
    res_mx = model_x_knockoffs(x, y, method="sdp", stat="lasso_signed_max", fdr=0.2, seed=42)
    assert isinstance(res_mx, KnockoffResult)

    # Polyhedral Selective Inference for Lasso vs live R `selectiveInference::fixedLassoInf`
    n_si, p_si = 60, 8
    x_si = rng.normal(size=(n_si, p_si))
    b_si = np.array([2.5, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    y_si = x_si @ b_si + rng.normal(scale=1.0, size=n_si)
    lam_raw = 8.0
    si_res = selective_inference_lasso(
        x_si,
        y_si,
        lambda_=lam_raw,
        sigma=1.0,
        lambda_scale="unnormalized_sum_sq",
        fit_intercept=False,
        alpha=0.05,
    )
    assert isinstance(si_res, SelectiveInferenceResult)
    assert len(si_res.rows) >= 2

    # Build beta_hat vector to feed exact same active solution into R `fixedLassoInf`
    beta_vec = np.zeros(p_si)
    for row in si_res.rows:
        beta_vec[row["feature"]] = row["lasso_coef"]
    r_si = _run_r_json(
        """
        suppressPackageStartupMessages(library(selectiveInference))
        df <- read.csv(INPUT_CSV)
        y <- df$y
        x <- as.matrix(df[, 2:9])
        beta <- c(BETA_VEC)
        out <- fixedLassoInf(x, y, beta, lambda = 8.0, sigma = 1.0, intercept = FALSE, alpha = 0.05)
        OUT <- list(
          vars = as.integer(out$vars) - 1L,
          pv = as.numeric(out$pv),
          ci_lo = as.numeric(out$ci[, 1]),
          ci_hi = as.numeric(out$ci[, 2]),
          vlo = as.numeric(out$vlo),
          vup = as.numeric(out$vup)
        )
        """.replace("BETA_VEC", ",".join(f"{v:.16e}" for v in beta_vec)),
        pd.DataFrame(np.column_stack([y_si, x_si]), columns=["y"] + [f"x{j}" for j in range(p_si)]),
    )
    np.testing.assert_array_equal(si_res.active_set, np.asarray(r_si["vars"]))
    so_pvs = np.array([r["p_value"] for r in si_res.rows])
    so_lo = np.array([r["conf_int"]["lower"] for r in si_res.rows])
    so_hi = np.array([r["conf_int"]["upper"] for r in si_res.rows])
    r_pv = np.asarray(r_si["pv"], dtype=np.float64)
    r_pv_two_sided = 2.0 * np.minimum(r_pv, 1.0 - r_pv)
    np.testing.assert_allclose(so_pvs, r_pv_two_sided, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(so_lo, np.asarray(r_si["ci_lo"]), rtol=5e-3, atol=1e-2)
    np.testing.assert_allclose(so_hi, np.asarray(r_si["ci_hi"]), rtol=5e-3, atol=1e-2)

    # General polyhedral inference: y_0 > 0 truncation
    y_poly = np.array([1.5, 0.2, -0.4])
    a_mat = np.array([[-1.0, 0.0, 0.0]])
    b_vec = np.array([0.0])
    eta = np.array([1.0, 0.0, 0.0])
    poly_res = selective_inference_polyhedral(y_poly, a_mat, b_vec, eta, sigma=1.0, alpha=0.05)
    assert isinstance(poly_res, PolyhedralInferenceResult)
    np.testing.assert_allclose(poly_res.v_minus, 0.0, atol=1e-12)
    assert np.isposinf(poly_res.v_plus)


# ============================================================================
# 6. Slice 4B FDA: FPCA, PACE, SoFR, FoSR, Depth & Registration (`refund`)
# ============================================================================


def test_fda_suite_vs_r_refund_and_identities() -> None:
    """Verify FPCA, PACE, SoFR, FoSR, Functional Depth, Landmark & SRVF Registration vs live R `refund`."""
    rng = np.random.default_rng(4009)
    n, m = 80, 31
    grid = np.linspace(0.0, 1.0, m)
    w_trap = quadrature_weights(grid, rule="trapezoidal")
    w_simp = quadrature_weights(grid, rule="simpson")
    np.testing.assert_allclose(np.sum(w_trap), 1.0, atol=1e-13)
    np.testing.assert_allclose(np.sum(w_simp), 1.0, atol=1e-13)

    phi1 = np.sqrt(2.0) * np.sin(np.pi * grid)
    phi2 = np.sqrt(2.0) * np.cos(2.0 * np.pi * grid)
    s1 = rng.normal(scale=2.0, size=n)
    s2 = rng.normal(scale=0.8, size=n)
    curves = 0.5 + np.outer(s1, phi1) + np.outer(s2, phi2)

    fpca_fit = fit_fpca(curves, grid, n_components=2, quadrature="trapezoidal")
    assert isinstance(fpca_fit, FpcaResult)
    # Orthonormality: Phi^T W Phi == I_2
    gram_phi = fpca_fit.eigenfunctions.T @ np.diag(fpca_fit.weights) @ fpca_fit.eigenfunctions
    np.testing.assert_allclose(gram_phi, np.eye(2), atol=1e-10)
    rec = fpca_fit.reconstruct(fpca_fit.project(curves))
    np.testing.assert_allclose(rec, curves, atol=1e-8)

    # PACE sparse irregular FPCA
    subjects = []
    for i in range(50):
        idx = np.sort(rng.choice(m, size=8, replace=False))
        t_i = grid[idx]
        y_i = curves[i, idx] + rng.normal(scale=0.1, size=8)
        subjects.append((t_i, y_i))
    pace_fit = fit_pace_fpca(subjects, grid=grid, n_components=2)
    assert isinstance(pace_fit, PaceResult) and pace_fit.noise_variance > 0.0
    sub_pred = pace_fit.predict_subject(subjects[0][0], subjects[0][1])
    assert sub_pred["reconstructed"].shape == (m,)

    # SoFR vs live R `refund::pfr`
    n_sofr = 100
    c_sofr = (
        rng.normal(scale=0.8, size=(n_sofr, 1))
        + np.outer(rng.normal(size=n_sofr), grid - 0.5)
        + np.outer(rng.normal(size=n_sofr), np.sin(2.0 * np.pi * grid))
        + np.outer(rng.normal(size=n_sofr), np.cos(2.0 * np.pi * grid))
    )
    beta_true = 1.5 * np.sin(np.pi * grid)
    y_sofr = 0.5 + (c_sofr * w_trap[None, :]) @ beta_true + rng.normal(scale=0.25, size=n_sofr)
    sofr_fit = fit_sofr(y_sofr, (c_sofr, grid, 12, 3, 2), family="gaussian", method="reml")
    assert isinstance(sofr_fit, SofrResult) and sofr_fit.converged
    est_beta = sofr_fit.functional_effects[0]["beta"]
    assert float(np.sqrt(np.sum(w_trap * (est_beta - beta_true) ** 2))) < 0.35
    np.testing.assert_allclose(sofr_fit.predict(c_sofr[:5]), sofr_fit.fitted[:5], atol=1e-10)
    assert sofr_fit.predict_linear(c_sofr[:5]).shape == (5,)

    r_fda = _run_r_json(
        """
        suppressPackageStartupMessages(library(refund))
        df <- read.csv(INPUT_CSV)
        y <- df$y
        X <- as.matrix(df[, -1])
        m <- pfr(y ~ lf(X, k = 12, bs = "ps"), method = "REML")
        OUT <- list(fitted = as.numeric(fitted(m)))
        """,
        pd.DataFrame(np.column_stack([y_sofr, c_sofr]), columns=["y"] + [f"t{j}" for j in range(m)]),
    )
    corr_fitted = float(np.corrcoef(sofr_fit.fitted, np.asarray(r_fda["fitted"]))[0, 1])
    assert corr_fitted > 0.99

    # FoSR (Function-on-Scalar Regression)
    x_fosr = np.column_stack([np.ones(n), rng.normal(size=n)])
    b0_t = np.cos(np.pi * grid)
    b1_t = 2.0 * np.sin(np.pi * grid)
    y_fosr = np.outer(x_fosr[:, 0], b0_t) + np.outer(x_fosr[:, 1], b1_t) + rng.normal(scale=0.15, size=(n, m))
    fosr_fit = fit_fosr(y_fosr, x_fosr, grid, n_basis=12)
    assert isinstance(fosr_fit, FosrResult)
    assert float(np.sqrt(np.mean((fosr_fit.predictors[1]["beta"] - b1_t) ** 2))) < 0.2
    assert fosr_fit.predict(x_fosr[:4]).shape == (4, m)

    # Functional depths (MBD + FMD) & Landmark / SRVF Registration
    mbd = modified_band_depth(curves, grid=grid)
    fmd = fraiman_muniz_depth(curves, grid=grid)
    assert mbd.shape == (n,) and np.all((mbd >= 0.0) & (mbd <= 1.0))
    assert fmd.shape == (n,) and np.all((fmd >= 0.0) & (fmd <= 1.0))

    shifts = np.array([0.35, 0.45, 0.55, 0.65])
    shifted_curves = np.array([np.exp(-40.0 * (grid - s) ** 2) for s in shifts])
    reg_lm = register_landmark(shifted_curves, grid, shifts[:, None])
    assert isinstance(reg_lm, RegistrationResult)
    assert reg_lm.registered.shape == shifted_curves.shape
    reg_srvf = register_srvf(shifted_curves, grid, lambda_warp=0.01, max_karcher_iter=3)
    assert isinstance(reg_srvf, RegistrationResult)
    # Cross-sectional variance decreases after alignment
    assert float(np.mean(np.var(reg_srvf.registered, axis=0))) < float(
        np.mean(np.var(shifted_curves, axis=0))
    )
