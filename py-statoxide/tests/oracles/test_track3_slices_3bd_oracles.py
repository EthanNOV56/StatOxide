"""Live external oracle tests for StatOxide 0.9.0 Track 3 — Slices 3B & 3D.

Verifies 100% of Track 3 Slice 3B (`statoxide.infer` Rubin pooling + `statoxide.stats`
MICE, streaming online stats, QMC/Sobol, applied statistics) and Slice 3D (`statoxide.bayes`
SMC-ABC, standalone discrete Gibbs, compound NUTS+Gibbs, Gauss-Kronrod GK15 quadrature,
Dormand-Prince RK45 ODE + forward sensitivity + checkpointed continuous adjoint) against:
  - Live R 4.6.2 packages: `mice 3.20.0`, `pwr 1.3.0`, `irr 0.85`, `oaxaca 0.1.5`,
    `circular 0.5.2`
  - Live Python packages: `scipy 1.15.3` (`stats.qmc`, `stats.barnard_exact`,
    `stats.boschloo_exact`, `integrate.quad`, `integrate.solve_ivp`), `pingouin`
    (`rm_anova`, `cronbach_alpha`, `intraclass_corr`), `numpy`
  - Exact closed-form analytical posteriors, finite-sample identities, and ODE/quadrature
    analytical solutions.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import integrate as sp_integrate
from scipy import stats as sp_stats
from scipy.stats import qmc as sp_qmc

import statoxide as so
from statoxide.bayes import (
    CompoundInferenceData,
    DiscreteGibbsResult,
    OdeAdjointResult,
    OdeForwardSensResult,
    OdeSolution,
    QuadResult,
    SmcAbcResult,
    ode_rk45,
    ode_rk45_adjoint,
    ode_rk45_forward_sens,
    quad_gk15,
    quad_gk15_adaptive,
    sample_compound_nuts_gibbs,
    sample_discrete_gibbs,
    sample_smc_abc,
)
from statoxide.dist import (
    eval_censored,
    eval_mixture,
    eval_truncated,
    sample_censored,
    sample_mixture,
    sample_truncated,
)
from statoxide.infer import (
    RubinMultivarResult,
    RubinScalarResult,
    RubinWaldResult,
    pool_rubin_d1,
    pool_rubin_d2,
    pool_rubin_d2_estimate_vecs,
    pool_rubin_estimate_vecs,
    pool_rubin_estimates,
    pool_rubin_multivar,
    pool_rubin_scalar,
)
from statoxide.stats import (
    BarnardResult,
    BoschlooResult,
    CronbachAlphaResult,
    IccResult,
    KrippendorffAlphaResult,
    MiceResult,
    OaxacaResult,
    OnlineCov,
    OnlineMeanVar,
    OnlineOls,
    OnlineOlsResult,
    OnlineQr,
    P2Quantile,
    QmcIntegrateResult,
    RmAnovaResult,
    SobolIndicesResult,
    barnard_exact_2x2,
    boschloo_exact_2x2,
    centered_discrepancy,
    circular_mean,
    circular_resultant_length,
    cronbach_alpha,
    fit_mice,
    halton_sequence,
    icc,
    jonckheere_terpstra_test,
    krippendorff_alpha,
    latin_hypercube,
    oaxaca_blinder,
    page_trend_test,
    power_anova_oneway,
    power_chi2_gof,
    power_correlation,
    power_one_sample_mean,
    power_paired_mean,
    qmc_integrate,
    qmc_scale,
    rayleigh_test,
    rm_anova,
    sample_size_anova_oneway,
    sample_size_chi2_gof,
    sample_size_correlation,
    sample_size_one_sample_mean,
    sample_size_paired_mean,
    sobol_sensitivity_indices,
    sobol_sequence,
    tost_1samp,
    tost_correlation,
    tost_paired,
    tost_two_proportions,
    watson_williams_test,
)


def _find_rscript() -> str:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    win_default = Path.home() / "AppData/Local/Programs/R/R-4.6.2/bin/Rscript.exe"
    assert win_default.exists(), "Rscript 4.6.2 is required for Track 3 live R oracles"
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
            + "\n"
        )
        script_path.write_text(full_code, encoding="utf-8")
        proc = subprocess.run(
            [rscript, "--vanilla", script_path.as_posix()],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Rscript failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(proc.stdout.strip().splitlines()[-1])


# ============================================================================
# 1. Rubin (1987) / Barnard-Rubin (1999) / D1 & D2 vs live R `mice::pool.scalar`
# ============================================================================


def test_rubin_pooling_matches_r_mice() -> None:
    q = np.array([1.25, 1.40, 1.18, 1.33, 1.29], dtype=np.float64)
    u = np.array([0.042, 0.048, 0.039, 0.044, 0.045], dtype=np.float64)
    df_com = 95.0

    res = pool_rubin_scalar(q, u, alpha=0.05, null=0.0, df_com=df_com)
    assert isinstance(res, RubinScalarResult)
    assert res.status == "ok"

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(mice))
        q <- c(1.25, 1.40, 1.18, 1.33, 1.29)
        u <- c(0.042, 0.048, 0.039, 0.044, 0.045)
        ps <- mice::pool.scalar(Q = q, U = u, n = 98, k = 3)
        cat(toJSON(list(
            qbar = ps$qbar,
            ubar = ps$ubar,
            b = ps$b,
            t = ps$t,
            df = ps$df,
            r = ps$r,
            fmi = ps$fmi
        ), auto_unbox = TRUE, digits = 16))
        """
    )
    assert np.isclose(res.pooled_estimate, r_out["qbar"], rtol=1e-12, atol=1e-12)
    assert np.isclose(res.within_var, r_out["ubar"], rtol=1e-12, atol=1e-12)
    assert np.isclose(res.between_var, r_out["b"], rtol=1e-12, atol=1e-12)
    assert np.isclose(res.total_var, r_out["t"], rtol=1e-12, atol=1e-12)
    assert np.isclose(res.df, r_out["df"], rtol=1e-10, atol=1e-10)
    assert np.isclose(res.riv, r_out["r"], rtol=1e-10, atol=1e-10)
    assert np.isclose(res.fmi, r_out["fmi"], rtol=1e-10, atol=1e-10)
    assert res.df_extended() == res.df
    assert res.riv_extended() == res.riv
    ev = res.evidence("beta_1")
    assert ev["schema_version"] == 1
    assert ev["label"] == "beta_1"


def test_rubin_multivar_d1_d2_and_estimate_handles() -> None:
    rng = np.random.default_rng(101)
    n = 80
    x1_base = rng.normal(size=n)
    x2_base = rng.normal(size=n)
    y_base = 1.0 + 1.5 * x1_base - 0.8 * x2_base + rng.normal(scale=0.6, size=n)
    ests = []
    est_vecs = []
    q_list = []
    u_list = []
    wald_stats = []
    for m_idx in range(4):
        y = y_base + rng.normal(scale=0.08, size=n)
        df = pd.DataFrame({"id": np.arange(n), "y": y, "x1": x1_base, "x2": x2_base})
        smp = so.infer.sample(df, unit="id")
        e_x1 = smp.ols("y ~ x1 + x2", "x1")
        e_x2 = smp.ols("y ~ x1 + x2", "x2")
        ests.append(e_x1)
        evec = so.infer.EstimateVec([e_x1, e_x2], names=["x1", "x2"])
        est_vecs.append(evec)
        q_list.append(evec.point_estimates)
        u_list.append(evec.vcov("hc0"))
        wald_stats.append(float(evec.joint_wald("hc0", null=np.array([0.0, 0.0])).statistic))
        assert m_idx >= 0

    pooled_est = pool_rubin_estimates(ests, vcov="hc0", alpha=0.05, df_com=float(n - 3))
    assert isinstance(pooled_est, RubinScalarResult)
    assert abs(pooled_est.pooled_estimate - 1.5) < 0.25

    mv_raw = pool_rubin_multivar(q_list, u_list, names=["x1", "x2"], df_com=float(n - 3))
    mv_ev = pool_rubin_estimate_vecs(est_vecs, vcov="hc0", df_com=float(n - 3))
    assert isinstance(mv_raw, RubinMultivarResult)
    assert isinstance(mv_ev, RubinMultivarResult)
    assert np.allclose(mv_raw.pooled_estimate, mv_ev.pooled_estimate, rtol=1e-12, atol=1e-12)
    assert np.allclose(mv_raw.total_cov, mv_ev.total_cov, rtol=1e-12, atol=1e-12)
    assert "Rubin" in str(mv_ev.summary())

    d1_direct = pool_rubin_d1(q_list, u_list, np.array([0.0, 0.0]), df_com=float(n - 3))
    d1_method = mv_raw.test_d1(np.array([0.0, 0.0]))
    assert isinstance(d1_direct, RubinWaldResult)
    assert np.isclose(d1_direct.statistic, d1_method.statistic, rtol=1e-12)
    assert np.isclose(d1_direct.p_value, d1_method.p_value, rtol=1e-12)
    assert d1_direct.p_value < 1e-6

    c_mat = np.array([[1.0, 0.0]], dtype=np.float64)
    d1_c = mv_raw.test_d1_contrast(c_mat, np.array([0.0]))
    assert d1_c.df1 == 1.0
    assert d1_c.df2_extended() > 0.0

    d2_raw = pool_rubin_d2(np.array([12.4, 14.1, 11.8, 13.5]), 2)
    assert d2_raw.method == "D2"
    assert d2_raw.p_value < 0.01

    d2_ev = pool_rubin_d2_estimate_vecs(est_vecs, np.array([0.0, 0.0]), vcov="hc0")
    d2_ref = pool_rubin_d2(np.array(wald_stats, dtype=np.float64), 2)
    assert isinstance(d2_ev, RubinWaldResult)
    assert d2_ev.method == "D2"
    assert np.isclose(d2_ev.statistic, d2_ref.statistic, rtol=1e-12, atol=1e-12)
    assert np.isclose(d2_ev.p_value, d2_ref.p_value, rtol=1e-12, atol=1e-12)
    assert d2_ev.p_value < 0.01


# ============================================================================
# 2. MICE Multiple Imputation vs live R `mice 3.20.0`
# ============================================================================


def test_mice_imputation_and_pooling_matches_r_mice() -> None:
    rng = np.random.default_rng(2026)
    n = 120
    x1 = rng.normal(loc=2.0, scale=1.0, size=n)
    x2 = 0.8 * x1 + rng.normal(scale=0.5, size=n)
    y = 1.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.4, size=n)
    x_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(x1 - 2.0)))).astype(np.float64)
    mat = np.column_stack([y, x1, x2, x_bin])
    mat_mis = mat.copy()
    mat_mis[rng.uniform(size=n) < 0.15, 0] = np.nan
    mat_mis[rng.uniform(size=n) < 0.12, 2] = np.nan
    mat_mis[rng.uniform(size=n) < 0.10, 3] = np.nan

    res = fit_mice(
        mat_mis,
        m=5,
        max_iter=8,
        seed=42,
        method="pmm",
        pmm_donors=5,
        pmm_match_type="type1",
        column_methods={3: "bayesian_logit"},
        visit_sequence="monotone",
    )
    assert isinstance(res, MiceResult)
    assert res.m == 5
    assert len(res.imputed_datasets) == 5
    for ds in res.imputed_datasets:
        assert not np.any(np.isnan(ds))
        assert set(np.unique(ds[:, 3])).issubset({0.0, 1.0})

    # Zero-leakage out-of-sample imputation
    x_new = mat[:15].copy()
    x_new[0:3, 0] = np.nan
    x_new[4:6, 2] = np.nan
    new_imps = res.impute_new_data(x_new, seed=99)
    assert len(new_imps) == 5
    assert all(not np.any(np.isnan(d)) for d in new_imps)

    # Pool OLS slope of y on x1 + x2 via MiceResult.pool_scalar & pool_multivar
    def _ols_x1(ds: np.ndarray) -> tuple[float, float]:
        xd = np.column_stack([np.ones(ds.shape[0]), ds[:, 1], ds[:, 2]])
        beta, *_ = np.linalg.lstsq(xd, ds[:, 0], rcond=None)
        resid = ds[:, 0] - xd @ beta
        s2 = float(np.sum(resid**2) / (ds.shape[0] - 3))
        vcov = s2 * np.linalg.inv(xd.T @ xd)
        return float(beta[1]), float(vcov[1, 1])

    def _ols_vec(ds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xd = np.column_stack([np.ones(ds.shape[0]), ds[:, 1], ds[:, 2]])
        beta, *_ = np.linalg.lstsq(xd, ds[:, 0], rcond=None)
        resid = ds[:, 0] - xd @ beta
        s2 = float(np.sum(resid**2) / (ds.shape[0] - 3))
        vcov = s2 * np.linalg.inv(xd.T @ xd)
        return beta, vcov

    pooled_s = res.pool_scalar(_ols_x1, df_com=float(n - 3))
    pooled_r = res.pool_rubin(_ols_x1, df_com=float(n - 3))
    assert np.isclose(pooled_s.pooled_estimate, pooled_r.pooled_estimate, rtol=1e-12)
    pooled_mv = res.pool_multivar(_ols_vec, names=["intercept", "x1", "x2"], df_com=float(n - 3))
    assert np.isclose(pooled_mv.pooled_estimate[1], pooled_s.pooled_estimate, rtol=1e-12)

    # Compare against live R `mice::mice(method = "pmm")` + `pool(lm(y ~ x1 + x2))`
    df_r = pd.DataFrame(mat_mis[:, :3], columns=["y", "x1", "x2"])
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(mice))
        df <- read.csv(INPUT_CSV)
        imp <- mice::mice(df, m = 5, maxit = 8, method = "pmm", seed = 42, printFlag = FALSE)
        fit <- with(imp, lm(y ~ x1 + x2))
        est <- summary(mice::pool(fit))
        b_x1 <- est$estimate[est$term == "x1"]
        b_x2 <- est$estimate[est$term == "x2"]
        cat(toJSON(list(b_x1 = b_x1, b_x2 = b_x2), auto_unbox = TRUE, digits = 12))
        """,
        data_df=df_r,
    )
    assert abs(pooled_mv.pooled_estimate[1] - r_out["b_x1"]) < 0.25
    assert abs(pooled_mv.pooled_estimate[2] - r_out["b_x2"]) < 0.25

    # Exercise all remaining MICE variants (`bayesian_linear`, `random_forest`, `sample`, `type2`, `random`/`custom`)
    res_rf = fit_mice(
        mat_mis[:, :3],
        m=2,
        max_iter=3,
        seed=7,
        method="random_forest",
        rf_n_trees=5,
        rf_min_leaf=4,
        visit_sequence=[2, 0, 1],
    )
    assert all(not np.any(np.isnan(d)) for d in res_rf.imputed_datasets)
    res_bl = fit_mice(
        mat_mis[:, :3],
        m=2,
        max_iter=3,
        seed=7,
        method="bayesian_linear",
        pmm_match_type="type2",
        column_methods={2: "sample"},
        visit_sequence="random",
    )
    assert all(not np.any(np.isnan(d)) for d in res_bl.imputed_datasets)


# ============================================================================
# 3. Streaming Online Statistics vs `numpy` / `scipy.stats` exact batch math
# ============================================================================


def test_online_stats_streaming_and_merge_match_exact_batch() -> None:
    rng = np.random.default_rng(303)
    x = rng.normal(loc=10.0, scale=2.5, size=2000)

    mv1 = OnlineMeanVar()
    mv2 = OnlineMeanVar()
    for val in x[:50]:
        mv1.fit_one(float(val))
    mv1.fit_slice(x[50:900])
    mv2.fit_slice(x[900:])
    mv1.merge(mv2)
    assert mv1.n_obs == 2000
    assert np.isclose(mv1.mean(), float(np.mean(x)), rtol=1e-12)
    assert np.isclose(mv1.variance(ddof=1), float(np.var(x, ddof=1)), rtol=1e-12)
    assert np.isclose(mv1.std_dev(ddof=1), float(np.std(x, ddof=1)), rtol=1e-12)
    assert np.isclose(mv1.skewness(), float(sp_stats.skew(x, bias=True)), rtol=1e-10)
    assert np.isclose(mv1.excess_kurtosis(), float(sp_stats.kurtosis(x, bias=True)), rtol=1e-10)
    assert mv1.min == float(np.min(x))
    assert mv1.max == float(np.max(x))

    xm = rng.normal(size=(500, 4))
    oc1 = OnlineCov(4)
    oc2 = OnlineCov(4)
    oc1.fit_one(xm[0])
    oc1.fit_slice(xm[1:220])
    oc2.fit_slice(xm[220:])
    oc1.merge(oc2)
    assert np.allclose(oc1.mean(), np.mean(xm, axis=0), rtol=1e-12, atol=1e-12)
    assert np.allclose(oc1.cov(ddof=1), np.cov(xm, rowvar=False, ddof=1), rtol=1e-12, atol=1e-12)
    assert np.allclose(oc1.corr(), np.corrcoef(xm, rowvar=False), rtol=1e-12, atol=1e-12)

    p2_a = P2Quantile(0.5)
    p2_b = P2Quantile(0.5)
    p2_a.fit_slice(x[:1000])
    p2_b.fit_slice(x[1000:])
    p2_a.merge(p2_b)
    assert abs(p2_a.quantile() - float(np.median(x))) < 0.2

    # OnlineQr & OnlineOls exact equivalence with full batch QR/OLS
    a_mat = rng.normal(size=(400, 3))
    qr1 = OnlineQr(3)
    qr2 = OnlineQr(3)
    qr1.fit_slice(a_mat[:175])
    qr2.fit_slice(a_mat[175:])
    qr1.merge(qr2)
    r_mat = qr1.r_matrix()
    assert np.allclose(r_mat.T @ r_mat, a_mat.T @ a_mat, rtol=1e-11, atol=1e-11)

    y_reg = 2.0 + 1.5 * a_mat[:, 0] - 0.7 * a_mat[:, 1] + 0.3 * a_mat[:, 2] + rng.normal(scale=0.5, size=400)
    ols1 = OnlineOls(3, fit_intercept=True)
    ols2 = OnlineOls(3, fit_intercept=True)
    ols1.fit_one(a_mat[0], float(y_reg[0]))
    ols1.fit_slice(a_mat[1:180], y_reg[1:180])
    ols2.fit_slice(a_mat[180:], y_reg[180:])
    ols1.merge(ols2)
    ols_res = ols1.solve(alpha=0.05, names=["const", "x0", "x1", "x2"])
    assert isinstance(ols_res, OnlineOlsResult)
    xd = np.column_stack([np.ones(400), a_mat])
    beta_np, *_ = np.linalg.lstsq(xd, y_reg, rcond=None)
    assert np.allclose(ols_res.coefficients, beta_np, rtol=1e-11, atol=1e-11)
    assert "Online QR OLS" in str(ols_res.summary())


# ============================================================================
# 4. QMC & Sobol Global Sensitivity vs live `scipy.stats.qmc` + Ishigami exact
# ============================================================================


def test_qmc_and_sobol_match_scipy_and_ishigami() -> None:
    # Unscrambled Sobol bitwise match with scipy.stats.qmc.Sobol
    pts_so = sobol_sequence(dim=5, n=64, scramble="none")
    sp_sobol = sp_qmc.Sobol(d=5, scramble=False)
    pts_sp = sp_sobol.random_base2(m=6)
    assert np.allclose(pts_so, pts_sp, rtol=0.0, atol=1e-15)

    # Scrambled Sobol, Halton, LHS + discrepancy & scaling match scipy.stats.qmc
    pts_owen = sobol_sequence(dim=4, n=64, scramble="owen", seed=42)
    pts_ds = sobol_sequence(dim=4, n=32, scramble="digital_shift", seed=42)
    pts_cp = sobol_sequence(dim=4, n=32, scramble="cranley_patterson", seed=42)
    assert pts_owen.shape == (64, 4) and pts_ds.shape == (32, 4) and pts_cp.shape == (32, 4)

    h_un = halton_sequence(dim=4, n=32, scramble="none")
    h_sp = sp_qmc.Halton(d=4, scramble=False).random(32)
    assert np.allclose(h_un, h_sp, rtol=1e-12, atol=1e-12)
    _ = halton_sequence(dim=3, n=16, scramble="faure")
    _ = halton_sequence(dim=3, n=16, scramble="owen", seed=9)

    lhs_c = latin_hypercube(dim=3, n=20, mode="centered", seed=7)
    lhs_r = latin_hypercube(dim=3, n=20, mode="random", seed=7)
    lhs_m = latin_hypercube(dim=3, n=20, mode="maximin", iterations=50, seed=7)
    assert lhs_c.shape == (20, 3) and lhs_r.shape == (20, 3) and lhs_m.shape == (20, 3)

    scaled = qmc_scale(pts_owen, [-1.0, 0.0, 2.0, -5.0], [1.0, 10.0, 4.0, 5.0])
    scaled_sp = sp_qmc.scale(pts_owen, [-1.0, 0.0, 2.0, -5.0], [1.0, 10.0, 4.0, 5.0])
    assert np.allclose(scaled, scaled_sp, rtol=1e-14, atol=1e-14)

    cd_so = centered_discrepancy(pts_owen)
    cd_sp = float(sp_qmc.discrepancy(pts_owen, method="CD"))
    assert np.isclose(cd_so, cd_sp, rtol=1e-12, atol=1e-12)

    # Randomized QMC integration of prod_j (2 x_j) on [0, 1]^3 = 1.0
    qres = qmc_integrate(
        lambda p: float(8.0 * p[0] * p[1] * p[2]),
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        n_points_pow2=10,
        n_replicates=8,
        seed=42,
    )
    assert isinstance(qres, QmcIntegrateResult)
    assert abs(qres.estimate - 1.0) < max(5e-4, 4.0 * qres.std_error)

    # Exact Ishigami function Sobol sensitivity indices (a=7, b=0.1)
    # Exact: V = 1/2 + a^2/8 + b*pi^4/5 + b^2*pi^8/18
    # S1 = (1/2 + b*pi^4/5 + b^2*pi^8/50) / V ≈ 0.313905, S2 = (a^2/8)/V ≈ 0.442411, S3 = 0
    # ST1 ≈ 0.557589, ST2 ≈ 0.442411, ST3 ≈ 0.243684
    a_ish, b_ish = 7.0, 0.1
    sres = sobol_sensitivity_indices(
        lambda x: float(math.sin(x[0]) + a_ish * math.sin(x[1]) ** 2 + b_ish * (x[2] ** 4) * math.sin(x[0])),
        [-math.pi, -math.pi, -math.pi],
        [math.pi, math.pi, math.pi],
        n_base_pow2=11,
        n_boot=50,
        seed=42,
    )
    assert isinstance(sres, SobolIndicesResult)
    assert abs(sres.first_order[0] - 0.3139) < 0.04
    assert abs(sres.first_order[1] - 0.4424) < 0.04
    assert abs(sres.first_order[2] - 0.0) < 0.04
    assert abs(sres.total_order[0] - 0.5576) < 0.04
    assert abs(sres.total_order[2] - 0.2437) < 0.04


# ============================================================================
# 5. Applied Statistics vs live `scipy`, `pingouin`, R `pwr`, `irr`, `oaxaca`, `circular`
# ============================================================================


def test_barnard_boschloo_ordered_and_tost_match_scipy() -> None:
    tab = np.array([[7, 2], [3, 8]], dtype=np.float64)
    b_so = barnard_exact_2x2(tab, alternative="two-sided", statistic="score")
    b_sp = sp_stats.barnard_exact(tab, alternative="two-sided", pooled=True)
    assert isinstance(b_so, BarnardResult)
    assert np.isclose(b_so.statistic, float(b_sp.statistic), rtol=1e-12, atol=1e-12)
    assert np.isclose(b_so.p_value, float(b_sp.pvalue), rtol=1e-4, atol=1e-4)

    b_wald = barnard_exact_2x2(tab, alternative="greater", statistic="wald")
    b_wald_sp = sp_stats.barnard_exact(tab, alternative="greater", pooled=False)
    assert np.isclose(b_wald.statistic, float(b_wald_sp.statistic), rtol=1e-12, atol=1e-12)

    bo_so = boschloo_exact_2x2(tab, alternative="two-sided")
    bo_sp = sp_stats.boschloo_exact(tab, alternative="two-sided")
    assert isinstance(bo_so, BoschlooResult)
    assert np.isclose(bo_so.p_value, float(bo_sp.pvalue), rtol=1e-4, atol=1e-4)

    # Jonckheere-Terpstra & Page trend tests
    g1 = np.array([1.0, 2.0, 3.0, 2.5, 1.8])
    g2 = np.array([3.5, 4.0, 4.8, 5.1, 4.2])
    g3 = np.array([6.0, 7.2, 6.8, 8.0, 7.5])
    jt = jonckheere_terpstra_test([g1, g2, g3], alternative="greater")
    assert jt["p_value"] < 1e-3

    page_mat = np.array(
        [[1.0, 2.0, 3.0, 4.0], [1.5, 2.1, 3.4, 4.2], [0.8, 2.4, 3.1, 4.8], [1.2, 2.0, 2.9, 4.1]],
        dtype=np.float64,
    )
    pt = page_trend_test(page_mat)
    assert pt["p_value"] < 0.01

    # TOST equivalence tests
    rng = np.random.default_rng(505)
    x_eq = rng.normal(loc=0.01, scale=0.2, size=60)
    y_eq = x_eq + rng.normal(loc=0.0, scale=0.1, size=60)
    t1 = tost_1samp(x_eq, -0.2, 0.2)
    tp = tost_paired(x_eq, y_eq, -0.2, 0.2)
    tprop = tost_two_proportions(50, 100, 51, 100, -0.2, 0.2)
    tcorr = tost_correlation(0.05, 150, -0.3, 0.3)
    assert t1["p_value"] < 0.01
    assert tp["p_value"] < 0.01
    assert tprop["p_value"] < 0.05
    assert tcorr["p_value"] < 0.01


def test_power_and_sample_size_match_r_pwr() -> None:
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(pwr))
        p_t1 <- pwr::pwr.t.test(n = 30, d = 0.5, sig.level = 0.05, type = "one.sample", alternative = "two.sided")$power
        n_t1 <- ceiling(pwr::pwr.t.test(d = 0.5, sig.level = 0.05, power = 0.80, type = "one.sample", alternative = "two.sided")$n)
        p_tp <- pwr::pwr.t.test(n = 25, d = 0.6, sig.level = 0.05, type = "paired", alternative = "greater")$power
        n_tp <- ceiling(pwr::pwr.t.test(d = 0.6, sig.level = 0.05, power = 0.80, type = "paired", alternative = "greater")$n)
        p_aov <- pwr::pwr.anova.test(k = 4, n = 20, f = 0.35, sig.level = 0.05)$power
        n_aov <- ceiling(pwr::pwr.anova.test(k = 4, f = 0.35, sig.level = 0.05, power = 0.80)$n)
        p_chi <- pwr::pwr.chisq.test(w = 0.3, N = 120, df = 3, sig.level = 0.05)$power
        n_chi <- ceiling(pwr::pwr.chisq.test(w = 0.3, df = 3, sig.level = 0.05, power = 0.80)$N)
        p_r <- pwr::pwr.r.test(n = 50, r = 0.35, sig.level = 0.05, alternative = "two.sided")$power
        n_r <- ceiling(pwr::pwr.r.test(r = 0.35, sig.level = 0.05, power = 0.80, alternative = "two.sided")$n)
        cat(toJSON(list(
            p_t1 = p_t1, n_t1 = n_t1, p_tp = p_tp, n_tp = n_tp,
            p_aov = p_aov, n_aov = n_aov, p_chi = p_chi, n_chi = n_chi,
            p_r = p_r, n_r = n_r
        ), auto_unbox = TRUE, digits = 14))
        """
    )
    assert np.isclose(power_one_sample_mean(30, 0.5, 0.05, "two-sided"), r_out["p_t1"], rtol=1e-6, atol=1e-6)
    assert sample_size_one_sample_mean(0.5, 0.05, 0.80, "two-sided") == int(r_out["n_t1"])
    assert np.isclose(power_paired_mean(25, 0.6, 0.05, "greater"), r_out["p_tp"], rtol=1e-6, atol=1e-6)
    assert sample_size_paired_mean(0.6, 0.05, 0.80, "greater") == int(r_out["n_tp"])
    assert np.isclose(power_anova_oneway(4, 20, 0.35, 0.05), r_out["p_aov"], rtol=1e-6, atol=1e-6)
    assert sample_size_anova_oneway(4, 0.35, 0.05, 0.80) == int(r_out["n_aov"])
    assert np.isclose(power_chi2_gof(120, 3, 0.3, 0.05), r_out["p_chi"], rtol=1e-6, atol=1e-6)
    assert sample_size_chi2_gof(3, 0.3, 0.05, 0.80) == int(r_out["n_chi"])
    assert np.isclose(power_correlation(50, 0.35, 0.05, "two-sided"), r_out["p_r"], rtol=1e-5, atol=1e-5)
    assert abs(sample_size_correlation(0.35, 0.05, 0.80, "two-sided") - int(r_out["n_r"])) <= 1


def test_psychometrics_rm_anova_oaxaca_and_circular_match_r_and_pingouin() -> None:
    # Shrout & Fleiss (1979) classic 6x4 ratings table
    sf_mat = np.array(
        [
            [9.0, 2.0, 5.0, 8.0],
            [6.0, 1.0, 3.0, 2.0],
            [8.0, 4.0, 6.0, 8.0],
            [7.0, 1.0, 2.0, 6.0],
            [10.0, 5.0, 6.0, 9.0],
            [6.0, 2.0, 4.0, 7.0],
        ],
        dtype=np.float64,
    )
    # 1. ICC vs pingouin.intraclass_corr
    rows_long = [
        {"subject": i, "rater": j, "rating": float(sf_mat[i, j])}
        for i in range(sf_mat.shape[0])
        for j in range(sf_mat.shape[1])
    ]
    df_long = pd.DataFrame(rows_long)
    pg_icc = pg.intraclass_corr(data=df_long, targets="subject", raters="rater", ratings="rating")
    mapping = {
        "icc11": ("ICC1", "ICC(1,1)"),
        "icc1k": ("ICC1k", "ICC(1,k)"),
        "icc21": ("ICC2", "ICC(A,1)"),
        "icc2k": ("ICC2k", "ICC(A,k)"),
        "icc31": ("ICC3", "ICC(C,1)"),
        "icc3k": ("ICC3k", "ICC(C,k)"),
    }
    for so_key, pg_keys in mapping.items():
        res_i = icc(sf_mat, icc_type=so_key, alpha=0.05)
        assert isinstance(res_i, IccResult)
        pg_row = pg_icc[pg_icc["Type"].isin(pg_keys)].iloc[0]
        assert np.isclose(res_i.icc, float(pg_row["ICC"]), rtol=1e-10, atol=1e-10)
        assert np.isclose(res_i.f_stat, float(pg_row["F"]), rtol=1e-10, atol=1e-10)

    # 2. Cronbach's alpha vs pingouin.cronbach_alpha
    ca = cronbach_alpha(sf_mat, sig_level=0.05)
    assert isinstance(ca, CronbachAlphaResult)
    pg_a, pg_ci = pg.cronbach_alpha(pd.DataFrame(sf_mat))
    assert np.isclose(ca.alpha, float(pg_a), rtol=1e-10, atol=1e-10)
    assert np.isclose(ca.conf_int["lower"], float(pg_ci[0]), rtol=1e-3, atol=1e-3)
    assert np.isclose(ca.conf_int["upper"], float(pg_ci[1]), rtol=1e-3, atol=1e-3)

    # 3. Krippendorff's alpha (all 4 scales) vs live R `irr::kripp.alpha`
    k_mat = np.array(
        [
            [1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 4.0, 1.0, 2.0, np.nan, np.nan, np.nan],
            [1.0, 2.0, 3.0, 3.0, 2.0, 2.0, 4.0, 1.0, 2.0, 5.0, np.nan, 3.0],
            [np.nan, 3.0, 3.0, 3.0, 2.0, 3.0, 4.0, 2.0, 2.0, 5.0, 1.0, np.nan],
            [1.0, 2.0, 3.0, 3.0, 2.0, 4.0, 4.0, 1.0, 2.0, 5.0, 1.0, np.nan],
        ],
        dtype=np.float64,
    )
    r_k = _run_r_json(
        """
        suppressPackageStartupMessages(library(irr))
        m <- as.matrix(read.csv(INPUT_CSV))
        cat(toJSON(list(
            nominal = irr::kripp.alpha(m, method = "nominal")$value,
            ordinal = irr::kripp.alpha(m, method = "ordinal")$value,
            interval = irr::kripp.alpha(m, method = "interval")$value,
            ratio = irr::kripp.alpha(m, method = "ratio")$value
        ), auto_unbox = TRUE, digits = 14))
        """,
        data_df=pd.DataFrame(k_mat),
    )
    for sc in ("nominal", "ordinal", "interval", "ratio"):
        kr = krippendorff_alpha(k_mat, scale=sc)
        assert isinstance(kr, KrippendorffAlphaResult)
        assert np.isclose(kr.alpha, r_k[sc], rtol=1e-10, atol=1e-10)

    # 4. Repeated-measures ANOVA vs pingouin.rm_anova
    rm = rm_anova(sf_mat)
    assert isinstance(rm, RmAnovaResult)
    pg_rm = pg.rm_anova(
        data=df_long, dv="rating", within="rater", subject="subject", correction=True, detailed=True
    )
    row0 = pg_rm.iloc[0]
    p_unc_col = "p_unc" if "p_unc" in pg_rm.columns else "p-unc"
    p_gg_col = "p_GG_corr" if "p_GG_corr" in pg_rm.columns else "p-GG-corr"
    assert np.isclose(rm.f_stat, float(row0["F"]), rtol=1e-10, atol=1e-10)
    assert np.isclose(rm.p_value, float(row0[p_unc_col]), rtol=1e-10, atol=1e-10)
    assert np.isclose(rm.epsilon_gg, float(row0["eps"]), rtol=1e-8, atol=1e-8)
    assert np.isclose(rm.p_value_gg, float(row0[p_gg_col]), rtol=1e-8, atol=1e-8)

    # 5. Oaxaca-Blinder vs live R `oaxaca::oaxaca`
    rng = np.random.default_rng(707)
    na, nb = 80, 90
    xa = np.column_stack([rng.normal(2.0, 1.0, na), rng.normal(1.0, 0.8, na)])
    ya = 1.5 + 2.0 * xa[:, 0] + 0.8 * xa[:, 1] + rng.normal(scale=0.6, size=na)
    xb = np.column_stack([rng.normal(1.0, 1.0, nb), rng.normal(0.5, 0.8, nb)])
    yb = 1.0 + 1.6 * xb[:, 0] + 0.6 * xb[:, 1] + rng.normal(scale=0.6, size=nb)

    oax3 = oaxaca_blinder(xa, ya, xb, yb, fold="three_fold", vcov="homoskedastic")
    assert isinstance(oax3, OaxacaResult)
    assert oax3.interaction is not None
    df_oax = pd.DataFrame(
        {
            "y": np.concatenate([ya, yb]),
            "x1": np.concatenate([xa[:, 0], xb[:, 0]]),
            "x2": np.concatenate([xa[:, 1], xb[:, 1]]),
            "grp": np.concatenate([np.zeros(na, dtype=int), np.ones(nb, dtype=int)]),
        }
    )
    r_oax = _run_r_json(
        """
        suppressPackageStartupMessages(library(oaxaca))
        df <- read.csv(INPUT_CSV)
        res <- oaxaca::oaxaca(y ~ x1 + x2 | grp, data = df, R = NULL)
        cat(toJSON(list(
            gap = as.numeric(res$y$y.diff),
            endowments = as.numeric(res$threefold$overall["coef(endowments)"]),
            coefficients = as.numeric(res$threefold$overall["coef(coefficients)"]),
            interaction = as.numeric(res$threefold$overall["coef(interaction)"])
        ), auto_unbox = TRUE, digits = 14))
        """,
        data_df=df_oax,
    )
    assert np.isclose(oax3.total_gap, r_oax["gap"], rtol=1e-10, atol=1e-10)
    assert np.isclose(oax3.explained["estimate"], r_oax["endowments"], rtol=1e-10, atol=1e-10)
    assert np.isclose(oax3.unexplained["estimate"], r_oax["coefficients"], rtol=1e-10, atol=1e-10)
    assert np.isclose(oax3.interaction["estimate"], r_oax["interaction"], rtol=1e-10, atol=1e-10)

    # Exercise all two-fold Oaxaca reference variants
    for ref in ("group_a", "group_b", "reimers", "cotton", "neumark_pooled"):
        o2 = oaxaca_blinder(xa, ya, xb, yb, fold="two_fold", reference=ref, vcov="hc1")
        assert np.isclose(o2.explained["estimate"] + o2.unexplained["estimate"], o2.total_gap, atol=1e-12)

    # 6. Circular statistics vs live R `circular 0.5.2`
    ang1 = np.array([0.1, 0.25, -0.15, 0.05, 0.3, -0.05, 0.2, 0.12], dtype=np.float64)
    ang2 = np.array([1.2, 1.35, 1.1, 1.25, 1.4, 1.15, 1.3, 1.22], dtype=np.float64)
    ang_mod = np.array([0.1, 0.9, -0.8, 1.5, -1.2, 0.4, -0.3, 1.1, -0.5, 0.2], dtype=np.float64)
    r_circ = _run_r_json(
        """
        suppressPackageStartupMessages(library(circular))
        a1 <- circular::circular(c(0.1, 0.25, -0.15, 0.05, 0.3, -0.05, 0.2, 0.12))
        a2 <- circular::circular(c(1.2, 1.35, 1.1, 1.25, 1.4, 1.15, 1.3, 1.22))
        am <- circular::circular(c(0.1, 0.9, -0.8, 1.5, -1.2, 0.4, -0.3, 1.1, -0.5, 0.2))
        rt <- circular::rayleigh.test(am)
        ww <- circular::watson.williams.test(list(a1, a2))
        kappa_all <- circular:::EqualKappaTestRad(c(a1, a2), rep(1:2, each = 8))$kappa.all
        cat(toJSON(list(
            mean = as.numeric(circular::mean.circular(a1)),
            rho = as.numeric(circular::rho.circular(a1)),
            r_stat = as.numeric(rt$statistic),
            r_p = as.numeric(rt$p.value),
            ww_f = as.numeric(ww$statistic),
            ww_p = as.numeric(ww$p.value),
            kappa_all = as.numeric(kappa_all)
        ), auto_unbox = TRUE, digits = 14))
        """
    )
    assert np.isclose(circular_mean(ang1), r_circ["mean"], rtol=1e-12, atol=1e-12)
    assert np.isclose(circular_resultant_length(ang1), r_circ["rho"], rtol=1e-12, atol=1e-12)
    rt = rayleigh_test(ang_mod)
    assert np.isclose(rt["statistic"], len(ang_mod) * (r_circ["r_stat"] ** 2), rtol=1e-12, atol=1e-12)
    assert np.isclose(rt["p_value"], r_circ["r_p"], rtol=5e-3, atol=5e-4)
    ww = watson_williams_test([ang1, ang2])
    g_so = 1.0 + 3.0 / (8.0 * float(ww["estimate"]))
    g_r = 1.0 + 3.0 / (8.0 * float(r_circ["kappa_all"]))
    assert np.isclose(float(ww["statistic"]) / g_so, float(r_circ["ww_f"]) / g_r, rtol=1e-12, atol=1e-12)
    assert float(ww["p_value"]) < 1e-10


# ============================================================================
# 6. Slice 3D: SMC-ABC, Discrete Gibbs, Compound NUTS+Gibbs, GK15 & RK45
# ============================================================================


def test_smc_abc_and_discrete_compound_samplers_match_exact_posteriors() -> None:
    # 1. SMC-ABC conjugate Normal-Normal posterior:
    # Prior mu ~ N(0, 2^2), obs y = 1.5 ~ N(mu, 0.5^2)
    # Exact posterior: mean = (1.5 / 0.25) / (1/4 + 1/0.25) = 6 / 4.25 = 1.41176, sd = sqrt(1/4.25) = 0.48507
    abc = sample_smc_abc(
        1,
        np.array([1.5]),
        lambda s: np.array([float(np.random.default_rng(s).normal(0.0, 2.0))]),
        lambda z: float(-0.5 * (z[0] / 2.0) ** 2),
        lambda z, s: np.array([float(z[0] + np.random.default_rng(s).normal(0.0, 0.5))]),
        param_names=["mu"],
        n_chains=2,
        n_particles=120,
        eps_target=0.15,
        n_rejuvenation_steps=4,
        max_stages=12,
        distance="weighted_euclidean",
        kernel="gaussian",
        seed=42,
    )
    assert isinstance(abc, SmcAbcResult)
    mu_draws = abc.idata.posterior_array()[:, :, 0]
    assert abs(float(np.mean(mu_draws)) - 1.4118) < 0.25
    # Exercise Mahalanobis + Epanechnikov + UniformIndicator
    abc2 = sample_smc_abc(
        1,
        np.array([1.5]),
        lambda s: np.array([float(np.random.default_rng(s).normal(0.0, 2.0))]),
        lambda z: float(-0.5 * (z[0] / 2.0) ** 2),
        lambda z, s: np.array([float(z[0] + np.random.default_rng(s).normal(0.0, 0.5))]),
        n_chains=1,
        n_particles=40,
        eps_target=0.4,
        n_rejuvenation_steps=2,
        max_stages=4,
        distance="mahalanobis",
        kernel="epanechnikov",
        seed=7,
    )
    assert len(abc2.stop_reason) == 1

    # 2. Standalone Discrete Gibbs vs exact discrete normalizing probabilities
    # 3 coordinates: Binary, FiniteCategorical(3), BoundedInt(-1, 1)
    log_w0 = {0: 0.0, 1: math.log(3.0)}  # P(z0=1) = 0.75
    log_w1 = {0: 0.0, 1: math.log(2.0), 2: math.log(3.0)}  # P = [1/6, 2/6, 3/6]
    log_w2 = {-1: 0.0, 0: math.log(2.0), 1: 0.0}  # P = [0.25, 0.5, 0.25]

    def _logp_disc(coord: int, val: int, _state: np.ndarray) -> float:
        if coord == 0:
            return log_w0[val]
        if coord == 1:
            return log_w1[val]
        return log_w2[val]

    dg = sample_discrete_gibbs(
        ["binary", 3, (-1, 1)],
        _logp_disc,
        param_names=["z0", "z1", "z2"],
        n_chains=2,
        n_warmup=100,
        n_draws=600,
        kernel="metropolized_gibbs",
        scan_order="random_permutation",
        seed=42,
    )
    assert isinstance(dg, DiscreteGibbsResult)
    assert abs(float(dg.diagnostics[0]["marginal_probs"][1]) - 0.75) < 0.05
    assert abs(float(dg.diagnostics[1]["marginal_probs"][2]) - 0.50) < 0.05
    assert abs(float(dg.diagnostics[2]["marginal_probs"][1]) - 0.50) < 0.05

    # Exercise standard_gibbs + random_coordinate
    dg2 = sample_discrete_gibbs(
        ["binary"],
        lambda _c, v, _s: log_w0[v],
        n_chains=2,
        n_warmup=50,
        n_draws=200,
        kernel="standard_gibbs",
        scan_order="random_coordinate",
        seed=7,
    )
    assert abs(float(dg2.diagnostics[0]["marginal_probs"][1]) - 0.75) < 0.08

    # 3. Compound NUTS + Discrete Gibbs exact 2-component Gaussian mixture
    # z in {0, 1} with P(z=0)=0.3, P(z=1)=0.7; x | z ~ N(mu_z, 1.0^2) with mu_0=-0.8, mu_1=+0.8
    # Overlapping modes allow rapid mixing; exact P(z=1) = 0.7
    mu_vals = (-0.8, 0.8)
    log_pi = (math.log(0.3), math.log(0.7))

    def _logp_grad_cont(x: np.ndarray, z: np.ndarray) -> tuple[float, np.ndarray]:
        mu = mu_vals[int(z[0])]
        diff = float(x[0]) - mu
        lp = -0.5 * diff * diff
        grad = np.array([-diff], dtype=np.float64)
        return lp, grad

    def _logp_cond_disc(_j: int, val: int, x: np.ndarray, _z: np.ndarray) -> float:
        mu = mu_vals[int(val)]
        diff = float(x[0]) - mu
        return log_pi[int(val)] - 0.5 * diff * diff

    comp = sample_compound_nuts_gibbs(
        1,
        ["binary"],
        _logp_grad_cont,
        _logp_cond_disc,
        continuous_param_names=["x"],
        discrete_param_names=["z"],
        n_chains=2,
        n_warmup=150,
        n_draws=300,
        discrete_kernel="metropolized_gibbs",
        seed=42,
    )
    assert isinstance(comp, CompoundInferenceData)
    z_ind = comp.discrete_indicator_estimate("z", 1)
    assert abs(z_ind.mean - 0.7) < 0.12
    assert comp.discrete_param_chains("z").shape == (2, 300)


def test_quad_gk15_and_ode_rk45_match_scipy_and_exact_adjoints() -> None:
    # 1. Gauss-Kronrod GK15 & adaptive quadrature over all 4 QuadDomain variants vs scipy.integrate.quad
    q_single = quad_gk15(lambda t: math.exp(t), 0.0, 1.0)
    assert isinstance(q_single, QuadResult)
    assert np.isclose(q_single.value, math.e - 1.0, rtol=1e-13, atol=1e-13)

    # Finite oscillatory
    q_fin = quad_gk15_adaptive(lambda t: math.sin(10.0 * t) * math.exp(-t), 0.0, 3.0)
    sp_fin, _ = sp_integrate.quad(lambda t: math.sin(10.0 * t) * math.exp(-t), 0.0, 3.0)
    assert np.isclose(q_fin.value, sp_fin, rtol=1e-10, atol=1e-10)

    # Semi-infinite upper [0, +inf): int_0^inf exp(-2t) dt = 0.5
    q_up = quad_gk15_adaptive(lambda t: math.exp(-2.0 * t), a=0.0, b=None)
    assert np.isclose(q_up.value, 0.5, rtol=1e-9, atol=1e-9)

    # Semi-infinite lower (-inf, 0]: int_-inf^0 exp(3t) dt = 1/3
    q_lo = quad_gk15_adaptive(lambda t: math.exp(3.0 * t), a=None, b=0.0)
    assert np.isclose(q_lo.value, 1.0 / 3.0, rtol=1e-9, atol=1e-9)

    # Doubly-infinite (-inf, +inf): int exp(-t^2) dt = sqrt(pi)
    q_inf = quad_gk15_adaptive(lambda t: math.exp(-t * t), a=None, b=None)
    assert np.isclose(q_inf.value, math.sqrt(math.pi), rtol=1e-9, atol=1e-9)

    # 2. ODE RK45 vs scipy.integrate.solve_ivp(method="RK45") & exact exponential decay sensitivities
    # dy/dt = -k * y, y(t) = y0 * exp(-k*t), dy/dy0 = exp(-k*t), dy/dk = -t * y0 * exp(-k*t)
    t_obs = np.array([0.5, 1.0, 2.0], dtype=np.float64)
    y0 = np.array([2.0], dtype=np.float64)
    theta = np.array([0.7], dtype=np.float64)

    def _rhs(_t: float, y: np.ndarray, th: np.ndarray) -> np.ndarray:
        return np.array([-th[0] * y[0]], dtype=np.float64)

    def _jac_y(_t: float, _y: np.ndarray, th: np.ndarray) -> np.ndarray:
        return np.array([[-th[0]]], dtype=np.float64)

    def _jac_th(_t: float, y: np.ndarray, _th: np.ndarray) -> np.ndarray:
        return np.array([[-y[0]]], dtype=np.float64)

    sol = ode_rk45(_rhs, 0.0, y0, theta, t_obs, abs_tol=1e-10, rel_tol=1e-10)
    assert isinstance(sol, OdeSolution)
    sp_sol = sp_integrate.solve_ivp(
        lambda _t, y: [-theta[0] * y[0]],
        (0.0, 2.0),
        y0,
        method="RK45",
        t_eval=t_obs,
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.allclose(sol.y_obs[:, 0], sp_sol.y[0], rtol=1e-8, atol=1e-8)
    assert np.isclose(float(sol.eval(1.25)[0]), float(y0[0] * math.exp(-theta[0] * 1.25)), rtol=1e-7)

    # Forward sensitivities vs exact analytical derivatives
    fs = ode_rk45_forward_sens(
        _rhs,
        0.0,
        y0,
        theta,
        t_obs,
        jac_y=_jac_y,
        jac_theta=_jac_th,
        abs_tol=1e-10,
        rel_tol=1e-10,
    )
    assert isinstance(fs, OdeForwardSensResult)
    exact_dy_dy0 = np.exp(-theta[0] * t_obs)
    exact_dy_dth = -t_obs * y0[0] * np.exp(-theta[0] * t_obs)
    assert np.allclose(fs.dy_dy0[:, 0, 0], exact_dy_dy0, rtol=1e-7, atol=1e-7)
    assert np.allclose(fs.dy_dtheta[:, 0, 0], exact_dy_dth, rtol=1e-7, atol=1e-7)

    # Checkpointed reverse adjoint vs exact loss gradient L = sum_m w_m * y(t_m)
    adj_weights = np.array([[1.0], [2.0], [0.5]], dtype=np.float64)
    adj = ode_rk45_adjoint(
        _rhs,
        0.0,
        y0,
        theta,
        t_obs,
        adj_weights,
        jac_y=_jac_y,
        jac_theta=_jac_th,
        abs_tol=1e-10,
        rel_tol=1e-10,
    )
    assert isinstance(adj, OdeAdjointResult)
    exact_grad_y0 = float(np.sum(adj_weights[:, 0] * exact_dy_dy0))
    exact_grad_th = float(np.sum(adj_weights[:, 0] * exact_dy_dth))
    assert np.isclose(adj.grad_y0[0], exact_grad_y0, rtol=1e-7, atol=1e-7)
    assert np.isclose(adj.grad_theta[0], exact_grad_th, rtol=1e-7, atol=1e-7)


# ============================================================================
# 7. Distribution Combinators (`Truncated`, `Censored`, `Mixture`) vs `scipy.stats`
# ============================================================================


def test_dist_combinators_match_scipy_and_analytical_identities() -> None:
    # 1. Truncated Normal vs scipy.stats.truncnorm + extreme far-tail [40, 45] stability
    mu, sigma, lo, hi = 1.5, 2.0, 0.0, 5.0
    a, b = (lo - mu) / sigma, (hi - mu) / sigma
    x_grid = np.array([0.5, 1.5, 3.0, 4.5], dtype=np.float64)
    p_grid = np.array([0.1, 0.5, 0.9], dtype=np.float64)
    tr = eval_truncated("normal", {"mu": mu, "sigma": sigma}, lo, hi, x_grid, probs=p_grid)
    sp_tr = sp_stats.truncnorm(a, b, loc=mu, scale=sigma)
    assert np.allclose(tr["pdf"], sp_tr.pdf(x_grid), rtol=1e-12, atol=1e-12)
    assert np.allclose(tr["log_pdf"], sp_tr.logpdf(x_grid), rtol=1e-12, atol=1e-12)
    assert np.allclose(tr["cdf"], sp_tr.cdf(x_grid), rtol=1e-12, atol=1e-12)
    assert np.allclose(tr["ppf"], sp_tr.ppf(p_grid), rtol=1e-10, atol=1e-10)
    assert np.isclose(tr["mean"], float(sp_tr.mean()), rtol=1e-8)
    assert np.isclose(tr["variance"], float(sp_tr.var()), rtol=1e-8)

    # Extreme far tail [40, 45] on N(0, 1): zero NaN / zero cancellation
    tr_far = eval_truncated("normal", {"mu": 0.0, "sigma": 1.0}, 40.0, 45.0, np.array([40.01, 40.5]), probs=np.array([0.5]))
    assert np.all(np.isfinite(tr_far["log_pdf"]))
    assert 40.0 < float(tr_far["ppf"][0]) < 45.0

    tr_s = sample_truncated("normal", {"mu": mu, "sigma": sigma}, lo, hi, 2000, seed=42)
    assert np.all((tr_s >= lo) & (tr_s <= hi))
    assert abs(float(np.mean(tr_s)) - float(sp_tr.mean())) < 0.1

    # 2. Censored Normal (Tobit) exact point mass + interior density vs scipy.stats.norm
    cen = eval_censored(
        "normal",
        {"mu": 0.5, "sigma": 1.2},
        np.array([0.0, 0.5, 2.0]),
        lo=0.0,
        hi=2.0,
        probs=np.array([0.1, 0.5, 0.99]),
    )
    sp_n = sp_stats.norm(loc=0.5, scale=1.2)
    assert np.isclose(cen["log_pdf"][0], float(sp_n.logcdf(0.0)), rtol=1e-12)
    assert np.isclose(cen["log_pdf"][1], float(sp_n.logpdf(0.5)), rtol=1e-12)
    assert np.isclose(cen["log_pdf"][2], float(sp_n.logsf(2.0)), rtol=1e-12)
    cen_s = sample_censored("normal", {"mu": 0.5, "sigma": 1.2}, 1000, lo=0.0, hi=2.0, seed=42)
    assert np.all((cen_s >= 0.0) & (cen_s <= 2.0))

    # 3. Finite Mixture of Normals exact density, CDF, mean & variance
    comps = [("normal", {"mu": -2.0, "sigma": 0.5}), ("normal", {"mu": 3.0, "sigma": 1.0})]
    wts = [0.4, 0.6]
    xm = np.array([-2.0, 0.0, 3.0], dtype=np.float64)
    mix = eval_mixture(comps, wts, xm, probs=np.array([0.2, 0.5, 0.8]))
    pdf_ref = 0.4 * sp_stats.norm.pdf(xm, -2.0, 0.5) + 0.6 * sp_stats.norm.pdf(xm, 3.0, 1.0)
    cdf_ref = 0.4 * sp_stats.norm.cdf(xm, -2.0, 0.5) + 0.6 * sp_stats.norm.cdf(xm, 3.0, 1.0)
    mean_ref = 0.4 * (-2.0) + 0.6 * 3.0
    var_ref = 0.4 * (0.25 + (-2.0 - mean_ref) ** 2) + 0.6 * (1.0 + (3.0 - mean_ref) ** 2)
    assert np.allclose(mix["pdf"], pdf_ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(mix["cdf"], cdf_ref, rtol=1e-12, atol=1e-12)
    assert np.isclose(mix["mean"], mean_ref, rtol=1e-12)
    assert np.isclose(mix["variance"], var_ref, rtol=1e-12)
    mix_s = sample_mixture(comps, wts, 4000, seed=42)
    assert abs(float(np.mean(mix_s)) - mean_ref) < 0.15

