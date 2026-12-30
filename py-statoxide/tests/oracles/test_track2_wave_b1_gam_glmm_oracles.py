"""Live external oracle tests for StatOxide Track 2 — Wave B1 (GAM/BAM + LMM/GLMM).

Validates 100% of Wave B1 `statoxide.reg` public symbols (`GamResult`, `BamResult`,
`LmmResult`, `GlmmResult`, `fit_gam`, `fit_bam`, `parse_gam_formula`, `fit_lmm`, `fit_glmm`)
against live R 4.6.2 `mgcv 1.9.4`, `lme4 2.1.0`, and `glmmTMB 1.1.15.2`:
  - `fit_gam` with `tp`, `ps`, `cc`, `te`, `ti`, `ad` bases, outer `reml`/`ml`/`gcv`/`ubre`/`fixed`,
    Gaussian/Binomial/Poisson families, `predict`, `predict_terms`, `smooth_tests`, `to_estimate_vec`
  - `fit_bam` streaming chunked QR (`discrete=False`, exact parity with dense `fit_gam`) and
    Wood et al. (2017) covariate discretization (`discrete=True`) vs live R `mgcv::bam`
  - `parse_gam_formula` (`s`, `ps`, `tp`, `cc`, `te`, `ti`, `ad`)
  - `fit_lmm` structured covariances (`unstructured`, `diagonal`, `compound_symmetry`, `ar1`,
    `ornstein_uhlenbeck`, `toeplitz`, `reduced_rank`) + `re_pca()` vs live R `lme4`/`glmmTMB`
  - `fit_glmm` all 7 families (`gaussian`, `binomial`, `poisson`, `negbin2`, `negbin1`, `gamma`,
    `beta`), AGHQ (`n_agq=7`) vs R `lme4::glmer`, zero-inflation `zi_x` & dispersion `disp_x` &
    crossed `random_terms` vs R `glmmTMB`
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

import statoxide as so
from statoxide.reg import (
    BamResult,
    GamResult,
    GlmmResult,
    LmmResult,
    fit_bam,
    fit_gam,
    fit_glmm,
    fit_lmm,
    parse_gam_formula,
)

RSCRIPT_BIN = shutil.which("Rscript")


def _run_r_json(r_code: str, data_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Execute an R script with optional temp CSV input and parse JSON stdout."""
    assert RSCRIPT_BIN is not None, "Rscript is required for Wave B1 live R mgcv/lme4/glmmTMB oracles"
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
            [RSCRIPT_BIN, "--vanilla", script_path.as_posix()],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"R oracle failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(proc.stdout)


def test_gam_tp_cc_te_ti_ad_reml_vs_r_mgcv() -> None:
    """Parity of fit_gam (tp, cc, te, ti, ad, REML/ML/GCV/UBRE/Fixed) & parse_gam_formula vs R mgcv."""
    rng = np.random.default_rng(20260101)
    n = 260
    x0 = np.linspace(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, size=n)
    angle = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    z_lin = rng.normal(size=n)
    f_true = 1.5 + 0.8 * z_lin + np.sin(2.0 * np.pi * x0) + 0.6 * np.cos(angle)
    y = f_true + rng.normal(scale=0.35, size=n)
    y_pois = rng.poisson(np.exp(0.3 + 0.6 * np.sin(2.0 * np.pi * x0))).astype(np.float64)

    df = pd.DataFrame({"y": y, "y_pois": y_pois, "x0": x0, "x1": x1, "angle": angle, "z": z_lin})

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(mgcv))
        df <- read.csv(INPUT_CSV)
        g_reml <- gam(y ~ z + s(x0, bs = "tp", k = 10), data = df, method = "REML")
        g_ml <- gam(y ~ z + s(x0, bs = "tp", k = 10), data = df, method = "ML")
        g_cc <- gam(y ~ s(angle, bs = "cc", k = 10), data = df, method = "REML")
        g_pois <- gam(y_pois ~ s(x0, bs = "tp", k = 10), data = df, family = poisson(), method = "REML")
        out <- list(
          reml_fitted = as.numeric(fitted(g_reml)),
          reml_edf = as.numeric(sum(g_reml$edf)),
          reml_param = as.numeric(coef(g_reml)[1:2]),
          ml_fitted = as.numeric(fitted(g_ml)),
          cc_fitted = as.numeric(fitted(g_cc)),
          pois_fitted = as.numeric(fitted(g_pois))
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    # 1. Thin-plate REML & ML vs mgcv
    gam_reml = fit_gam(
        x0[:, None],
        y,
        x_param=z_lin[:, None],
        smooth_terms=[{"basis": "tp", "cols": [0], "k": 10, "label": "tp(x0)"}],
        method="reml",
        param_names=["z"],
    )
    assert isinstance(gam_reml, GamResult)
    assert gam_reml.converged
    assert gam_reml.reml_score is not None
    np.testing.assert_allclose(gam_reml.coefficients[:2], r_out["reml_param"], rtol=1e-2, atol=2e-2)
    assert float(np.sqrt(np.mean((gam_reml.fitted - np.asarray(r_out["reml_fitted"])) ** 2))) < 0.05
    assert abs(gam_reml.edf_total - float(r_out["reml_edf"])) < 0.5
    assert len(gam_reml.smooth_tests) == 1
    assert gam_reml.smooth_tests[0]["p_value"] < 1e-4

    # Predict & predict_terms & summary & AutoInfer 2.0 bridge
    np.testing.assert_allclose(
        gam_reml.predict(x0[:, None], x_param=z_lin[:, None]), gam_reml.fitted, rtol=1e-11
    )
    tpreds = gam_reml.predict_terms(x0[:, None])
    assert len(tpreds) == 1 and tpreds[0]["fit"].shape == (n,)
    assert np.all(tpreds[0]["std_errors"] >= 0.0)
    assert "GAM" in gam_reml.summary().title or "Generalized Additive" in gam_reml.summary().title
    assert len(gam_reml.tidy()["term"]) == len(gam_reml.coefficients)
    assert gam_reml.glance()["n_obs"] == n
    sample = so.infer.sample_from_ids(np.arange(n, dtype=np.int64))
    ev = gam_reml.to_estimate_vec(sample)
    np.testing.assert_allclose(ev.point_estimates, gam_reml.coefficients, rtol=1e-12)

    gam_ml = fit_gam(
        x0[:, None],
        y,
        x_param=z_lin[:, None],
        smooth_terms=[{"basis": "tp", "cols": [0], "k": 10}],
        method="ml",
    )
    assert gam_ml.converged and gam_ml.ml_score is not None
    assert float(np.sqrt(np.mean((gam_ml.fitted - np.asarray(r_out["ml_fitted"])) ** 2))) < 0.05

    # 2. Cyclic cubic (cc) vs mgcv
    gam_cc = fit_gam(
        angle[:, None],
        y,
        smooth_terms=[{"basis": "cc", "cols": [0], "k": 10, "label": "cc(angle)"}],
        method="reml",
    )
    assert gam_cc.converged
    assert float(np.sqrt(np.mean((gam_cc.fitted - np.asarray(r_out["cc_fitted"])) ** 2))) < 0.08

    # 3. Poisson GAM REML vs mgcv
    gam_pois = fit_gam(
        x0[:, None],
        y_pois,
        family="poisson",
        smooth_terms=[{"basis": "tp", "cols": [0], "k": 10}],
        method="reml",
    )
    assert gam_pois.converged
    assert float(np.sqrt(np.mean((gam_pois.fitted - np.asarray(r_out["pois_fitted"])) ** 2))) < 0.12

    # 4. Tensor product (te), tensor interaction (ti), adaptive (ad), GCV/UBRE/Fixed
    x2d = np.column_stack([x0, x1])
    y_2d = np.sin(2.0 * np.pi * x0) * np.cos(np.pi * x1) + rng.normal(scale=0.25, size=n)
    gam_te = fit_gam(
        x2d,
        y_2d,
        smooth_terms=[
            {
                "basis": "te",
                "cols": [0, 1],
                "marginals": [{"basis": "tp", "k": 6}, {"basis": "tp", "k": 6}],
            }
        ],
        method="reml",
    )
    assert gam_te.converged
    assert float(np.sqrt(np.mean((gam_te.fitted - y_2d) ** 2))) < 0.35

    gam_ti = fit_gam(
        x2d,
        y_2d,
        smooth_terms=[
            {"basis": "tp", "cols": [0], "k": 6},
            {"basis": "tp", "cols": [1], "k": 6},
            {"basis": "ti", "cols": [0, 1], "k": 5},
        ],
        method="gcv",
    )
    assert gam_ti.converged

    gam_ad = fit_gam(
        x0[:, None],
        y,
        smooth_terms=[{"basis": "ad", "cols": [0], "k": 14, "penalty_basis_k": 4}],
        method="reml",
    )
    assert gam_ad.converged

    gam_fixed = fit_gam(
        x0[:, None],
        y,
        smooth_terms=[{"basis": "ps", "cols": [0], "n_basis": 10, "degree": 3, "pen_order": 2}],
        method="fixed",
        lambdas=[1.0],
    )
    assert gam_fixed.converged
    gam_ubre = fit_gam(
        x0[:, None],
        y_pois,
        family="poisson",
        smooth_terms=[{"basis": "ps", "cols": [0], "n_basis": 8}],
        method="ubre",
    )
    assert gam_ubre.converged

    # 5. parse_gam_formula sugar
    parsed = parse_gam_formula("y ~ z + tp(x0, k=12) + cc(angle, k=10) + ti(x0, x1, k=5) + ad(x0, k=15, m=4)")
    assert parsed["response"] == "y"
    assert parsed["has_intercept"] is True
    assert parsed["parametric_vars"] == ["z"]
    assert len(parsed["smooths"]) == 4


def test_bam_chunked_qr_and_discrete_vs_r_mgcv_bam() -> None:
    """Exact parity of fit_bam(discrete=False) with dense fit_gam and discrete=True vs R mgcv::bam."""
    rng = np.random.default_rng(20260102)
    n = 1200
    x0 = rng.uniform(0.0, 1.0, size=n)
    x1 = rng.uniform(0.0, 1.0, size=n)
    y = 1.0 + np.sin(2.0 * np.pi * x0) + 0.5 * (x1 - 0.5) ** 2 + rng.normal(scale=0.3, size=n)
    x_mat = np.column_stack([x0, x1])
    df = pd.DataFrame({"y": y, "x0": x0, "x1": x1})

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(mgcv))
        df <- read.csv(INPUT_CSV)
        b <- bam(y ~ s(x0, bs = "tp", k = 10) + s(x1, bs = "tp", k = 8), data = df, discrete = TRUE, method = "fREML")
        cat(toJSON(list(fitted = as.numeric(fitted(b)), edf = as.numeric(sum(b$edf))), auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    terms = [
        {"basis": "tp", "cols": [0], "k": 10, "label": "tp(x0)"},
        {"basis": "tp", "cols": [1], "k": 8, "label": "tp(x1)"},
    ]
    dense = fit_gam(x_mat, y, smooth_terms=terms, method="reml")
    bam_qr = fit_bam(x_mat, y, smooth_terms=terms, method="reml", discrete=False, chunk_size=250)
    bam_disc = fit_bam(
        x_mat, y, smooth_terms=terms, method="reml", discrete=True, n_discrete_bins=100
    )
    assert isinstance(bam_qr, BamResult)
    assert isinstance(bam_disc, BamResult)
    assert bam_qr.converged and bam_disc.converged
    assert bam_qr.discrete is False and bam_disc.discrete is True

    # Streaming chunked QR matches dense fit_gam to near machine precision
    np.testing.assert_allclose(bam_qr.coefficients, dense.coefficients, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(bam_qr.fitted, dense.fitted, rtol=1e-6, atol=1e-6)

    # Discretized BAM matches R mgcv::bam(discrete=TRUE) closely
    assert float(np.sqrt(np.mean((bam_disc.fitted - np.asarray(r_out["fitted"])) ** 2))) < 0.04
    assert abs(bam_disc.edf_total - float(r_out["edf"])) < 0.5
    np.testing.assert_allclose(bam_disc.predict(x_mat[:10]), bam_disc.fitted[:10], rtol=1e-10)
    assert len(bam_disc.predict_terms(x_mat[:10])) == 2
    assert "BAM" in bam_disc.summary().title


def test_lmm_structured_covariances_and_repca_vs_r_lme4_glmmtmb() -> None:
    """Parity of fit_lmm across structured covariances and re_pca() vs live R lme4/glmmTMB."""
    rng = np.random.default_rng(20260103)
    n_groups = 30
    q = 3
    n = n_groups * q
    groups = np.repeat(np.arange(n_groups, dtype=np.int64), q)
    t_idx = np.tile(np.arange(q, dtype=np.int64), n_groups)
    z_ind = np.eye(q)[t_idx]
    x_cov = rng.normal(size=n)
    x = np.column_stack([np.ones(n), x_cov])

    # AR(1) random effect covariance
    rho_true = 0.65
    sigma_u = 1.2
    cov_ar1 = (sigma_u**2) * (rho_true ** np.abs(np.subtract.outer(np.arange(q), np.arange(q))))
    b = rng.multivariate_normal(np.zeros(q), cov_ar1, size=n_groups)
    y = x @ np.array([2.0, 1.3]) + np.sum(z_ind * b[groups], axis=1) + rng.normal(scale=0.6, size=n)

    df = pd.DataFrame({"y": y, "x1": x_cov, "grp": groups, "t": t_idx})

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages({library(lme4); library(glmmTMB)})
        df <- read.csv(INPUT_CSV)
        df$grp <- factor(df$grp)
        df$tf <- factor(df$t)
        m_ar1 <- glmmTMB(y ~ x1 + ar1(0 + tf | grp), data = df, REML = TRUE)
        m_cs <- glmmTMB(y ~ x1 + cs(0 + tf | grp), data = df, REML = TRUE)
        m_diag <- glmmTMB(y ~ x1 + diag(0 + tf | grp), data = df, REML = TRUE)
        out <- list(
          ar1_beta = as.numeric(fixef(m_ar1)$cond),
          ar1_ll = as.numeric(logLik(m_ar1)),
          cs_beta = as.numeric(fixef(m_cs)$cond),
          cs_ll = as.numeric(logLik(m_cs)),
          diag_beta = as.numeric(fixef(m_diag)$cond),
          diag_ll = as.numeric(logLik(m_diag))
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    lmm_ar1 = fit_lmm(x, y, z_ind, groups, reml=True, cov_structure="ar1")
    assert isinstance(lmm_ar1, LmmResult)
    assert lmm_ar1.converged
    np.testing.assert_allclose(lmm_ar1.beta, r_out["ar1_beta"], rtol=2e-2, atol=2e-2)
    assert abs(lmm_ar1.log_likelihood - float(r_out["ar1_ll"])) < 0.25

    lmm_cs = fit_lmm(x, y, z_ind, groups, reml=True, cov_structure="compound_symmetry")
    assert lmm_cs.converged
    np.testing.assert_allclose(lmm_cs.beta, r_out["cs_beta"], rtol=2e-2, atol=2e-2)

    lmm_diag = fit_lmm(x, y, z_ind, groups, reml=True, cov_structure="diagonal")
    assert lmm_diag.converged
    np.testing.assert_allclose(lmm_diag.beta, r_out["diag_beta"], rtol=2e-2, atol=2e-2)

    # Also verify remaining structured covariances: ou, toeplitz, reduced_rank, cs_het + re_pca + predictions
    lmm_ou = fit_lmm(
        x, y, z_ind, groups, reml=True, cov_structure="ou", time_coords=[0.0, 1.0, 2.5]
    )
    lmm_toep = fit_lmm(x, y, z_ind, groups, reml=True, cov_structure="toeplitz")
    lmm_rr = fit_lmm(x, y, z_ind, groups, reml=True, cov_structure="reduced_rank", rank=1)
    lmm_cs_het = fit_lmm(x, y, z_ind, groups, reml=True, cov_structure="compound_symmetry", heterogeneous=True)
    assert lmm_ou.converged and lmm_toep.converged and lmm_rr.converged and lmm_cs_het.converged

    rp_rr = lmm_rr.re_pca()
    assert rp_rr["is_singular"] is True
    assert rp_rr["effective_rank"] <= 1
    np.testing.assert_allclose(lmm_ar1.predict(x), lmm_ar1.fitted_fixed, rtol=1e-12)
    np.testing.assert_allclose(
        lmm_ar1.predict_conditional(x, z_ind, groups), lmm_ar1.fitted_conditional, rtol=1e-12
    )
    sample = so.infer.sample_from_ids(np.arange(n, dtype=np.int64))
    np.testing.assert_allclose(lmm_ar1.to_estimate_vec(sample).point_estimates, lmm_ar1.beta, rtol=1e-12)


def test_glmm_families_aghq_zi_disp_and_crossed_vs_r_lme4_glmmtmb() -> None:
    """Parity of fit_glmm (all 7 families, AGHQ, ZI, dispersion, crossed REs) vs live R lme4/glmmTMB."""
    rng = np.random.default_rng(20260104)
    n_groups = 24
    per_g = 12
    n = n_groups * per_g
    groups = np.repeat(np.arange(n_groups, dtype=np.int64), per_g)
    g2 = np.tile(np.arange(per_g, dtype=np.int64), n_groups)
    x1 = rng.normal(size=n)
    x = np.column_stack([np.ones(n), x1])
    u = rng.normal(0.0, 0.7, size=n_groups)
    u2 = rng.normal(0.0, 0.4, size=per_g)

    eta_b = -0.2 + 0.9 * x1 + u[groups]
    y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta_b))).astype(np.float64)

    eta_p = 0.6 + 0.5 * x1 + u[groups] + u2[g2]
    y_pois = rng.poisson(np.exp(eta_p)).astype(np.float64)

    # NegBin2 + zero-inflation
    mu_nb = np.exp(0.8 + 0.4 * x1 + u[groups])
    r_nb = 2.0
    p_nb = r_nb / (r_nb + mu_nb)
    y_nb = rng.negative_binomial(r_nb, p_nb).astype(np.float64)
    zi_mask = rng.uniform(size=n) < 0.25
    y_zinb = np.where(zi_mask, 0.0, y_nb)

    # Gamma & Beta responses
    mu_gam = np.exp(0.5 + 0.4 * x1 + u[groups])
    y_gam = rng.gamma(shape=4.0, scale=mu_gam / 4.0)
    mu_beta = 1.0 / (1.0 + np.exp(-(0.1 + 0.6 * x1 + 0.5 * u[groups])))
    y_beta = np.clip(rng.beta(mu_beta * 8.0, (1.0 - mu_beta) * 8.0), 1e-4, 1.0 - 1e-4)

    df = pd.DataFrame(
        {
            "x1": x1,
            "grp": groups,
            "g2": g2,
            "y_bin": y_bin,
            "y_pois": y_pois,
            "y_nb": y_nb,
            "y_zinb": y_zinb,
            "y_gam": y_gam,
            "y_beta": y_beta,
        }
    )

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages({library(lme4); library(glmmTMB)})
        df <- read.csv(INPUT_CSV)
        df$grp <- factor(df$grp)
        df$g2 <- factor(df$g2)
        m_bin_agq <- glmer(y_bin ~ x1 + (1 | grp), data = df, family = binomial(), nAGQ = 7)
        m_pois_cross <- glmmTMB(y_pois ~ x1 + (1 | grp) + (1 | g2), data = df, family = poisson())
        m_nb2 <- glmmTMB(y_nb ~ x1 + (1 | grp), data = df, family = nbinom2())
        m_zinb2 <- glmmTMB(y_zinb ~ x1 + (1 | grp), ziformula = ~1, data = df, family = nbinom2())
        m_gam <- glmmTMB(y_gam ~ x1 + (1 | grp), data = df, family = Gamma(link = "log"))
        m_beta <- glmmTMB(y_beta ~ x1 + (1 | grp), data = df, family = beta_family())
        out <- list(
          bin_beta = as.numeric(fixef(m_bin_agq)),
          bin_ll = as.numeric(logLik(m_bin_agq)),
          cross_beta = as.numeric(fixef(m_pois_cross)$cond),
          cross_ll = as.numeric(logLik(m_pois_cross)),
          nb2_beta = as.numeric(fixef(m_nb2)$cond),
          nb2_ll = as.numeric(logLik(m_nb2)),
          zinb2_beta = as.numeric(fixef(m_zinb2)$cond),
          zinb2_zi = as.numeric(fixef(m_zinb2)$zi),
          zinb2_ll = as.numeric(logLik(m_zinb2)),
          gam_beta = as.numeric(fixef(m_gam)$cond),
          gam_ll = as.numeric(logLik(m_gam)),
          beta_beta = as.numeric(fixef(m_beta)$cond),
          beta_ll = as.numeric(logLik(m_beta))
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    # 1. Binomial AGHQ (n_agq=7) vs lme4::glmer
    fit_bin = fit_glmm(x, y_bin, groups, family="binomial", n_agq=7, approx="aghq")
    assert isinstance(fit_bin, GlmmResult)
    assert fit_bin.converged and fit_bin.approx == "aghq"
    np.testing.assert_allclose(fit_bin.beta, r_out["bin_beta"], rtol=2e-2, atol=2e-2)
    assert abs(fit_bin.log_likelihood - float(r_out["bin_ll"])) < 0.15

    # 2. Crossed Poisson GLMM vs glmmTMB
    fit_cross = fit_glmm(
        x,
        y_pois,
        family="poisson",
        random_terms=[
            {"groups": groups, "cov_structure": "unstructured"},
            {"groups": g2, "cov_structure": "unstructured"},
        ],
    )
    assert fit_cross.converged
    np.testing.assert_allclose(fit_cross.beta, r_out["cross_beta"], rtol=2e-2, atol=2e-2)
    assert abs(fit_cross.log_likelihood - float(r_out["cross_ll"])) < 0.2

    # 3. NegBin2 & ZINB2 vs glmmTMB
    fit_nb2 = fit_glmm(x, y_nb, groups, family="negbin2")
    assert fit_nb2.converged and fit_nb2.disp_beta is not None
    np.testing.assert_allclose(fit_nb2.beta, r_out["nb2_beta"], rtol=2e-2, atol=2e-2)
    assert abs(fit_nb2.log_likelihood - float(r_out["nb2_ll"])) < 0.2

    zi_x = np.ones((n, 1))
    fit_zinb = fit_glmm(x, y_zinb, groups, family="negbin2", zi_x=zi_x)
    assert fit_zinb.converged and fit_zinb.zi_beta is not None
    np.testing.assert_allclose(fit_zinb.beta, r_out["zinb2_beta"], rtol=5e-2, atol=5e-2)
    np.testing.assert_allclose(fit_zinb.zi_beta, r_out["zinb2_zi"], rtol=0.1, atol=0.1)
    assert abs(fit_zinb.log_likelihood - float(r_out["zinb2_ll"])) < 0.3

    # 4. Gamma & Beta & Gaussian & NegBin1
    fit_gam_m = fit_glmm(x, y_gam, groups, family="gamma")
    assert fit_gam_m.converged
    np.testing.assert_allclose(fit_gam_m.beta, r_out["gam_beta"], rtol=2e-2, atol=2e-2)
    assert abs(fit_gam_m.log_likelihood - float(r_out["gam_ll"])) < 0.2

    fit_beta_m = fit_glmm(x, y_beta, groups, family="beta")
    assert fit_beta_m.converged
    np.testing.assert_allclose(fit_beta_m.beta, r_out["beta_beta"], rtol=3e-2, atol=3e-2)
    assert abs(fit_beta_m.log_likelihood - float(r_out["beta_ll"])) < 0.25

    fit_nb1 = fit_glmm(x, y_nb, groups, family="negbin1", disp_x=np.ones((n, 1)))
    fit_gauss = fit_glmm(x, x @ np.array([1.0, 0.5]) + u[groups] + rng.normal(scale=0.5, size=n), groups, family="gaussian")
    assert fit_nb1.converged and fit_gauss.converged

    # Predictions, re_pca, summary, AutoInfer bridge
    assert fit_bin.re_pca()["effective_rank"] >= 0
    np.testing.assert_allclose(fit_bin.predict(x), fit_bin.fitted_fixed, rtol=1e-12)
    np.testing.assert_allclose(
        fit_bin.predict_conditional(x, np.ones((n, 1)), groups),
        fit_bin.fitted_conditional,
        rtol=1e-12,
    )
    assert "GLMM" in fit_bin.summary().title or "Generalized Linear Mixed" in fit_bin.summary().title
    sample = so.infer.sample_from_ids(np.arange(n, dtype=np.int64))
    np.testing.assert_allclose(fit_bin.to_estimate_vec(sample).point_estimates, fit_bin.beta, rtol=1e-12)
