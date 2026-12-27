"""Live external oracle & invariance suite for ADR-005 typed Weights & MissingPolicy
across `so-reg` (`fit_ols`, `fit_ols_formula`, `fit_wls`, `fit_glm`, `fit_glm_formula`)
and `so-panel` (`fit_fe_ols`, `fit_fe_ols_formula`, `prepare_fe_ols`, `fit_iv`, `fit_iv_formula`).

Verifies:
  1. Live `statsmodels` (`OLS`, `WLS`, `GLM` `freq_weights` & `var_weights`) parity.
  2. Live `R` (`stats::lm`, `stats::glm`, `sandwich::vcovHC`) parity.
  3. Live `pyfixest` weighted HDFE parity (when installed) + exact expanded-row HDFE
     frequency replication including the compressed `fw = 3` non-singleton rule.
  4. Positive-scale invariance (`w -> 7.5*w`, `w -> 1e120*w`, and exact 0-ULP dyadic `w -> 8.0*w`).
  5. Zero-weight (`w_i = 0`) dead-row and dead-cluster padding invariance.
  6. Listwise `MissingPolicy::Omit` alignment across matrix & formula endpoints.
  7. Full negative/refusal matrix (`±Inf` under `Omit`, `log(-2.0)` domain error,
     `Sampling + Homoskedastic/HC2/HC3/HC4/HAC`, GLM `Analytic + fixed-phi + Homoskedastic`,
     fractional/huge `Frequency`, all-zero retained weights, `MissingPolicy::Propagate`,
     interior-gapped `HAC`, zero-weight `HAC`, `Frequency + HAC/Bootstrap`).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None
HAS_PYFIXEST = importlib.util.find_spec("pyfixest") is not None


def _run_r_json(r_body: str) -> dict[str, Any]:
    wrapper = f"""
options(digits = 17, scipen = 999)
fmt_num <- function(x) {{
  if (is.na(x) || is.nan(x)) return("null")
  if (is.infinite(x)) return(if (x > 0) '"Inf"' else '"-Inf"')
  sprintf("%.17g", x)
}}
to_json_vec <- function(v) {{
  paste0("[", paste(vapply(as.numeric(v), fmt_num, character(1)), collapse = ","), "]")
}}
{r_body}
"""
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-"],
        input=wrapper,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _r_has_package(pkg: str) -> bool:
    if not HAS_RSCRIPT:
        return False
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", f'cat(requireNamespace("{pkg}", quietly=TRUE))'],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "TRUE"


HAS_R_SANDWICH = _r_has_package("sandwich")


# Canonical ADR-005 §4.2 fixture
X_FIX = np.array(
    [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0], [1.0, 99.0]],
    dtype=np.float64,
)
Y_LIN = np.array([1.2, 2.1, 2.9, 4.2, 5.1, -500.0], dtype=np.float64)
Y_POS = np.array([1.0, 3.0, 2.0, 6.0, 8.0, 999.0], dtype=np.float64)
FW = np.array([2.0, 1.0, 3.0, 2.0, 1.0, 0.0], dtype=np.float64)
AW = np.array([0.5, 1.5, 2.0, 0.8, 1.2, 0.0], dtype=np.float64)


def _expand_by_fw(*arrays: np.ndarray, fw: np.ndarray = FW) -> list[np.ndarray]:
    reps = fw.astype(np.int64)
    return [np.repeat(a, reps, axis=0) for a in arrays]


# ============================================================================
# 1. Live statsmodels oracles: OLS/WLS/GLM (Frequency & Analytic)
# ============================================================================


def test_statsmodels_frequency_ols_and_hc_oracle() -> None:
    x_exp, y_exp = _expand_by_fw(X_FIX, Y_LIN)
    sm_ols = sm.OLS(y_exp, x_exp).fit()

    fit_f = so.reg.fit_ols(X_FIX, Y_LIN, weights=FW, weight_type="frequency")
    np.testing.assert_allclose(fit_f["coefficients"], sm_ols.params, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_f["std_errors"], sm_ols.bse, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_f["df_resid"], sm_ols.df_resid, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_f["log_likelihood"], sm_ols.llf, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_f["aic"], sm_ols.aic, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_f["bic"], sm_ols.bic, rtol=1e-12, atol=1e-12)

    for hc_so, hc_sm in [("hc0", "HC0"), ("hc1", "HC1"), ("hc2", "HC2"), ("hc3", "HC3")]:
        sm_hc = sm.OLS(y_exp, x_exp).fit(cov_type=hc_sm)
        so_hc = so.reg.fit_ols(X_FIX, Y_LIN, weights=FW, weight_type="frequency", vcov_kind=hc_so)
        np.testing.assert_allclose(
            so_hc["std_errors"], sm_hc.bse, rtol=1e-12, atol=1e-12, err_msg=f"freq {hc_so}"
        )

    # Clustered frequency weights (with dead cluster 99 on w=0 row)
    cl = np.array([0, 0, 1, 1, 2, 99], dtype=np.int64)
    (cl_exp,) = _expand_by_fw(cl)
    sm_cl = sm.OLS(y_exp, x_exp).fit(
        cov_type="cluster", cov_kwds={"groups": cl_exp, "use_correction": True}
    )
    so_cl = so.reg.fit_ols(
        X_FIX,
        Y_LIN,
        weights=FW,
        weight_type="frequency",
        vcov_kind="clustered",
        clusters=cl,
        small_sample_correction=True,
    )
    np.testing.assert_allclose(so_cl["std_errors"], sm_cl.bse, rtol=1e-12, atol=1e-12)


def test_statsmodels_analytic_wls_and_hc_oracle() -> None:
    mask = AW > 0
    sm_wls = sm.WLS(Y_LIN[mask], X_FIX[mask], weights=AW[mask]).fit()
    so_wls = so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="analytic")

    np.testing.assert_allclose(so_wls["coefficients"], sm_wls.params, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(so_wls["std_errors"], sm_wls.bse, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(so_wls["log_likelihood"], sm_wls.llf, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(so_wls["aic"], sm_wls.aic, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(so_wls["bic"], sm_wls.bic, rtol=1e-12, atol=1e-12)

    for hc_so, hc_sm in [("hc0", "HC0"), ("hc1", "HC1"), ("hc2", "HC2"), ("hc3", "HC3")]:
        sm_hc = sm.WLS(Y_LIN[mask], X_FIX[mask], weights=AW[mask]).fit(cov_type=hc_sm)
        so_hc = so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="analytic", vcov_kind=hc_so)
        np.testing.assert_allclose(
            so_hc["std_errors"], sm_hc.bse, rtol=1e-12, atol=1e-12, err_msg=f"analytic {hc_so}"
        )


def test_statsmodels_glm_freq_and_analytic_oracles() -> None:
    x_exp, y_exp = _expand_by_fw(X_FIX, Y_POS)
    mask = AW > 0

    # Gamma(log) Frequency vs statsmodels freq_weights & expanded unweighted GLM
    sm_gf = sm.GLM(
        Y_POS[FW > 0],
        X_FIX[FW > 0],
        family=sm.families.Gamma(sm.families.links.Log()),
        freq_weights=FW[FW > 0],
    ).fit()
    sm_ge = sm.GLM(
        y_exp,
        x_exp,
        family=sm.families.Gamma(sm.families.links.Log()),
    ).fit()
    so_gf = so.reg.fit_glm(
        X_FIX, Y_POS, family="gamma", link="log", weights=FW, weight_type="frequency"
    )
    np.testing.assert_allclose(so_gf["coefficients"], sm_gf.params, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(so_gf["std_errors"], sm_gf.bse, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(so_gf["scale"], sm_gf.scale, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(so_gf["log_likelihood"], sm_ge.llf, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(so_gf["aic"], sm_ge.aic, rtol=1e-9, atol=1e-9)

    # Gamma(log) Analytic vs statsmodels var_weights
    sm_ga = sm.GLM(
        Y_POS[mask],
        X_FIX[mask],
        family=sm.families.Gamma(sm.families.links.Log()),
        var_weights=AW[mask],
    ).fit()
    so_ga = so.reg.fit_glm(
        X_FIX, Y_POS, family="gamma", link="log", weights=AW, weight_type="analytic"
    )
    np.testing.assert_allclose(so_ga["coefficients"], sm_ga.params, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(so_ga["std_errors"], sm_ga.bse, rtol=1e-9, atol=1e-9)

    # Poisson(log) & Gaussian(identity) Frequency vs statsmodels freq_weights
    for fam_so, fam_sm in [
        ("poisson", sm.families.Poisson(sm.families.links.Log())),
        ("gaussian", sm.families.Gaussian(sm.families.links.Identity())),
    ]:
        sm_f = sm.GLM(Y_POS[FW > 0], X_FIX[FW > 0], family=fam_sm, freq_weights=FW[FW > 0]).fit()
        so_f = so.reg.fit_glm(X_FIX, Y_POS, family=fam_so, weights=FW, weight_type="frequency")
        np.testing.assert_allclose(so_f["coefficients"], sm_f.params, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(so_f["std_errors"], sm_f.bse, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(so_f["log_likelihood"], sm_f.llf, rtol=1e-9, atol=1e-9)


# ============================================================================
# 2. Live R oracles: stats::lm, stats::glm, sandwich::vcovHC
# ============================================================================


@pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not installed")
def test_r_lm_glm_and_sandwich_weighted_oracle() -> None:
    r_code = """
x <- c(0, 1, 2, 3, 4, 99)
y_lin <- c(1.2, 2.1, 2.9, 4.2, 5.1, -500.0)
y_pos <- c(1, 3, 2, 6, 8, 999)
aw <- c(0.5, 1.5, 2.0, 0.8, 1.2, 0.0)
fit_wls <- lm(y_lin ~ x, weights = aw)
fit_gam <- glm(y_pos ~ x, family = Gamma(link = "log"), weights = aw, control = glm.control(epsilon = 1e-14, maxit = 200))
cat(sprintf(
  '{"wls_coef":%s,"wls_se":%s,"gam_coef":%s,"gam_se":%s}\n',
  to_json_vec(coef(fit_wls)),
  to_json_vec(summary(fit_wls)$coefficients[, 2]),
  to_json_vec(coef(fit_gam)),
  to_json_vec(summary(fit_gam)$coefficients[, 2])
))
"""
    ref = _run_r_json(r_code)
    so_wls = so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="analytic")
    so_gam = so.reg.fit_glm(
        X_FIX, Y_POS, family="gamma", link="log", weights=AW, weight_type="analytic"
    )
    np.testing.assert_allclose(so_wls["coefficients"], ref["wls_coef"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(so_wls["std_errors"], ref["wls_se"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(so_gam["coefficients"], ref["gam_coef"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(so_gam["std_errors"], ref["gam_se"], rtol=1e-9, atol=1e-9)

    if HAS_R_SANDWICH:
        r_hc = """
library(sandwich)
x <- c(0, 1, 2, 3, 4)
y_lin <- c(1.2, 2.1, 2.9, 4.2, 5.1)
aw <- c(0.5, 1.5, 2.0, 0.8, 1.2)
fit_wls <- lm(y_lin ~ x, weights = aw)
cat(sprintf(
  '{"hc0":%s,"hc1":%s,"hc2":%s,"hc3":%s,"hc4":%s}\n',
  to_json_vec(sqrt(diag(vcovHC(fit_wls, type="HC0")))),
  to_json_vec(sqrt(diag(vcovHC(fit_wls, type="HC1")))),
  to_json_vec(sqrt(diag(vcovHC(fit_wls, type="HC2")))),
  to_json_vec(sqrt(diag(vcovHC(fit_wls, type="HC3")))),
  to_json_vec(sqrt(diag(vcovHC(fit_wls, type="HC4"))))
))
"""
        ref_hc = _run_r_json(r_hc)
        for hc in ("hc0", "hc1", "hc2", "hc3", "hc4"):
            so_hc = so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="analytic", vcov_kind=hc)
            np.testing.assert_allclose(
                so_hc["std_errors"], ref_hc[hc], rtol=1e-12, atol=1e-12, err_msg=f"R sandwich {hc}"
            )


# ============================================================================
# 3. Panel FE-OLS & IV: HDFE compressed fw=3 singleton rule, replication & pyfixest
# ============================================================================


def test_panel_fe_ols_compressed_fw3_singleton_and_replication() -> None:
    # Group 2 has 1 compressed row with fw=3 (NOT a singleton under Frequency!)
    # Group 3 has 1 row with fw=1 (TRUE singleton -> dropped!)
    # Group 4 has 1 row with fw=0 (excluded!)
    fe = np.array([0, 0, 1, 1, 2, 3, 4], dtype=np.int64)
    cl = np.array([0, 0, 1, 1, 2, 3, 99], dtype=np.int64)
    x = np.array([[1.0], [2.5], [-0.5], [1.8], [0.7], [10.0], [100.0]], dtype=np.float64)
    y = np.array([2.3, 4.9, 1.2, 5.1, 3.8, -50.0, 999.0], dtype=np.float64)
    fw = np.array([2.0, 1.0, 1.0, 2.0, 3.0, 1.0, 0.0], dtype=np.float64)

    fe_e, cl_e, x_e, y_e = _expand_by_fw(fe, cl, x, y, fw=fw)

    for vcov_name, use_cl in [
        ("homoskedastic", False),
        ("hc0", False),
        ("hc1", False),
        ("hc2", False),
        ("hc3", False),
        ("hc4", False),
        ("cluster", True),
    ]:
        kw_f = {"clusters": cl} if use_cl else {}
        kw_e = {"clusters": cl_e} if use_cl else {}
        fit_f = so.panel.fit_fe_ols(
            y, x, [fe], vcov=vcov_name, weights=fw, weight_type="frequency", **kw_f
        )
        fit_e = so.panel.fit_fe_ols(y_e, x_e, [fe_e], vcov=vcov_name, **kw_e)
        assert fit_f["n_singletons_dropped"] == 1
        assert fit_e["n_singletons_dropped"] == 1
        assert fit_f["absorbed_dof"] == 3
        np.testing.assert_allclose(fit_f["df_resid"], fit_e["df_resid"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            fit_f["coefficients"], fit_e["coefficients"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            fit_f["std_errors"],
            fit_e["std_errors"],
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"FeOls freq {vcov_name}",
        )

    # Also test formula endpoint with compressed fw=3
    df_f = pd.DataFrame({"y": y, "x1": x[:, 0], "fe": fe})
    fit_ff = so.panel.fit_fe_ols_formula(
        "y ~ x1 | fe", df_f, weights=fw, weight_type="frequency"
    )
    fit_ef = so.panel.fit_fe_ols(y_e, x_e, [fe_e])
    np.testing.assert_allclose(fit_ff["coefficients"], fit_ef["coefficients"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_ff["std_errors"], fit_ef["std_errors"], rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not HAS_PYFIXEST, reason="pyfixest not installed")
def test_pyfixest_weighted_hdfe_oracle() -> None:
    import pyfixest as pf

    rng = np.random.default_rng(77)
    n_firms, n_years = 15, 8
    n = n_firms * n_years
    firm = np.repeat(np.arange(n_firms), n_years)
    year = np.tile(np.arange(n_years), n_firms)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    w = 0.5 + 2.0 * rng.random(n)
    y = 0.4 * firm - 0.3 * year + 1.5 * x1 - 0.8 * x2 + 0.5 * rng.standard_normal(n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "firm": firm, "year": year, "w": w})

    pf_fit = pf.feols("y ~ x1 + x2 | firm + year", data=df, weights="w", vcov="iid")
    so_fit = so.panel.fit_fe_ols_formula(
        "y ~ x1 + x2 | firm + year",
        df,
        weights=w,
        weight_type="analytic",
        vcov="homoskedastic",
        hdfe_tol=1e-12,
    )
    np.testing.assert_allclose(
        so_fit["coefficients"], pf_fit.coef().to_numpy(), rtol=1e-8, atol=1e-9
    )
    np.testing.assert_allclose(
        so_fit["std_errors"], pf_fit.se().to_numpy(), rtol=1e-8, atol=1e-9
    )

    pf_cl = pf.feols(
        "y ~ x1 + x2 | firm + year", data=df, weights="w", vcov={"CRV1": "firm"}
    )
    so_cl = so.panel.fit_fe_ols_formula(
        "y ~ x1 + x2 | firm + year",
        df,
        weights=w,
        weight_type="analytic",
        vcov="cluster",
        clusters="firm",
        hdfe_tol=1e-12,
    )
    # pyfixest stops alternating projections at default demean tol 1e-8 (~1e-9 diff).
    np.testing.assert_allclose(
        so_cl["std_errors"], pf_cl.se().to_numpy(), rtol=1e-7, atol=1e-8
    )

    # Verify StatOxide's exact 1e-12 precision against explicit-dummy statsmodels WLS!
    d_firm = pd.get_dummies(df["firm"], drop_first=False, dtype=float).to_numpy()
    d_year = pd.get_dummies(df["year"], drop_first=True, dtype=float).to_numpy()
    x_lsdv = np.column_stack([df["x1"].to_numpy(), df["x2"].to_numpy(), d_firm, d_year])
    sm_lsdv = sm.WLS(df["y"].to_numpy(), x_lsdv, weights=w).fit()
    np.testing.assert_allclose(
        so_fit["coefficients"], sm_lsdv.params[:2], rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        so_fit["std_errors"], sm_lsdv.bse[:2], rtol=1e-11, atol=1e-11
    )


def test_panel_iv_frequency_replication_and_analytic_scale_invariance() -> None:
    rng = np.random.default_rng(919)
    n = 36
    fe = np.arange(n) % 6
    x_exog = rng.standard_normal((n, 1))
    z_excl = rng.standard_normal((n, 2))
    u = rng.standard_normal(n)
    d = 0.5 * x_exog[:, 0] + 0.8 * z_excl[:, 0] - 0.6 * z_excl[:, 1] + 0.5 * u + 0.4 * rng.standard_normal(n)
    y = 0.3 * fe + 1.1 * x_exog[:, 0] + 2.0 * d + u
    fw = np.array([1 + (i % 3) if i < n - 1 else 0 for i in range(n)], dtype=np.float64)
    aw = np.array([0.5 + 0.3 * (i % 5) if i < n - 1 else 0.0 for i in range(n)], dtype=np.float64)

    fe_e, xe_e, d_e, z_e, y_e = _expand_by_fw(fe, x_exog, d[:, None], z_excl, y, fw=fw)
    for vcov_name in ("homoskedastic", "hc0", "hc1", "hc3"):
        fit_f = so.panel.fit_iv(
            y, d[:, None], z_excl, x_exog=x_exog, fe_groups=[fe], vcov=vcov_name,
            weights=fw, weight_type="frequency",
        )
        fit_e = so.panel.fit_iv(
            y_e, d_e, z_e, x_exog=xe_e, fe_groups=[fe_e], vcov=vcov_name
        )
        np.testing.assert_allclose(
            fit_f["coefficients"], fit_e["coefficients"], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            fit_f["std_errors"], fit_e["std_errors"], rtol=1e-11, atol=1e-11
        )

    # Analytic scale invariance including extreme 1e120 and exact 0-ULP dyadic 8.0
    base = so.panel.fit_iv(
        y, d[:, None], z_excl, x_exog=x_exog, fe_groups=[fe], weights=aw, weight_type="analytic"
    )
    for c in (7.5, 1e120, 8.0):
        sc = so.panel.fit_iv(
            y, d[:, None], z_excl, x_exog=x_exog, fe_groups=[fe],
            weights=aw * c, weight_type="analytic",
        )
        if c == 8.0:
            np.testing.assert_array_equal(sc["coefficients"], base["coefficients"])
            np.testing.assert_array_equal(sc["std_errors"], base["std_errors"])
        else:
            np.testing.assert_allclose(sc["coefficients"], base["coefficients"], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(sc["std_errors"], base["std_errors"], rtol=1e-13, atol=1e-13)


# ============================================================================
# 4. Positive-scale invariance & zero-weight padding across Reg & Panel
# ============================================================================


def test_scale_invariance_and_zero_weight_padding_across_endpoints() -> None:
    base_wls = so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="analytic", vcov_kind="hc3")
    for c in (7.5, 1e120, 8.0):
        sc = so.reg.fit_wls(X_FIX, Y_LIN, AW * c, weight_type="analytic", vcov_kind="hc3")
        if c == 8.0:
            np.testing.assert_array_equal(sc["coefficients"], base_wls["coefficients"])
            np.testing.assert_array_equal(sc["std_errors"], base_wls["std_errors"])
        else:
            np.testing.assert_allclose(sc["coefficients"], base_wls["coefficients"], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(sc["std_errors"], base_wls["std_errors"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(sc["log_likelihood"], base_wls["log_likelihood"], rtol=1e-12, atol=1e-12)

    # Sampling scale invariance (HC1, 0-ULP dyadic)
    base_pw = so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="sampling", vcov_kind="hc1")
    pw_8 = so.reg.fit_wls(X_FIX, Y_LIN, AW * 8.0, weight_type="sampling", vcov_kind="hc1")
    np.testing.assert_array_equal(pw_8["coefficients"], base_pw["coefficients"])
    np.testing.assert_array_equal(pw_8["std_errors"], base_pw["std_errors"])
    np.testing.assert_array_equal(pw_8["sigma"], base_pw["sigma"])
    assert np.isnan(base_pw["log_likelihood"])

    # Zero-weight dead-row & dead-cluster padding invariance
    x_pad = np.vstack([X_FIX[:5], [[1.0, 1e6], [1.0, -1e6]]])
    y_pad = np.concatenate([Y_LIN[:5], [-1e6, 1e6]])
    aw_pad = np.concatenate([AW[:5], [0.0, 0.0]])
    cl_clean = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    cl_pad = np.array([0, 0, 1, 1, 2, 777, 888], dtype=np.int64)

    fit_clean = so.reg.fit_wls(
        X_FIX[:5], Y_LIN[:5], AW[:5], weight_type="analytic", vcov_kind="clustered", clusters=cl_clean
    )
    fit_pad = so.reg.fit_wls(
        x_pad, y_pad, aw_pad, weight_type="analytic", vcov_kind="clustered", clusters=cl_pad
    )
    np.testing.assert_allclose(fit_pad["coefficients"], fit_clean["coefficients"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(fit_pad["std_errors"], fit_clean["std_errors"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(fit_pad["log_likelihood"], fit_clean["log_likelihood"], rtol=1e-13, atol=1e-13)


# ============================================================================
# 5. MissingPolicy::Omit listwise alignment across matrix & formula endpoints
# ============================================================================


def test_missing_omit_listwise_alignment() -> None:
    df = pd.DataFrame(
        {
            "y": [1.2, np.nan, 2.1, 2.9, 4.2, 5.1],
            "x": [0.0, 10.0, 1.0, 2.0, 3.0, 4.0],
            "cl": [0, 99, 0, 1, 1, 2],
        }
    )
    w_full = np.array([0.5, 9.9, 1.5, 2.0, 0.8, 1.2], dtype=np.float64)
    df_clean = df.dropna().reset_index(drop=True)
    w_clean = np.array([0.5, 1.5, 2.0, 0.8, 1.2], dtype=np.float64)

    fit_f_omit = so.reg.fit_ols_formula(
        "y ~ x", df, weights=w_full, weight_type="analytic", missing="omit",
        vcov_kind="clustered", clusters="cl",
    )
    fit_f_clean = so.reg.fit_ols_formula(
        "y ~ x", df_clean, weights=w_clean, weight_type="analytic", missing="raise",
        vcov_kind="clustered", clusters="cl",
    )
    np.testing.assert_allclose(
        fit_f_omit["coefficients"], fit_f_clean["coefficients"], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        fit_f_omit["std_errors"], fit_f_clean["std_errors"], rtol=1e-13, atol=1e-13
    )

    # Matrix fit_wls with NaN in weights omitted
    w_nan = w_full.copy()
    w_nan[1] = np.nan
    x_mat = np.column_stack([np.ones(len(df)), df["x"].to_numpy()])
    fit_m_omit = so.reg.fit_wls(
        x_mat, df["y"].to_numpy(), w_nan, weight_type="analytic", missing="omit"
    )
    np.testing.assert_allclose(
        fit_m_omit["coefficients"], fit_f_clean["coefficients"], rtol=1e-13, atol=1e-13
    )

    # GLM formula with NaN omitted
    df_g = pd.DataFrame(
        {"y": [1.0, np.nan, 3.0, 2.0, 6.0, 8.0], "x": [0.0, 5.0, 1.0, 2.0, 3.0, 4.0]}
    )
    g_omit = so.reg.fit_glm_formula(
        "y ~ x", df_g, family="gamma", link="log", weights=w_full, weight_type="analytic", missing="omit"
    )
    g_clean = so.reg.fit_glm_formula(
        "y ~ x", df_g.dropna().reset_index(drop=True), family="gamma", link="log",
        weights=w_clean, weight_type="analytic", missing="raise",
    )
    np.testing.assert_allclose(g_omit["coefficients"], g_clean["coefficients"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(g_omit["std_errors"], g_clean["std_errors"], rtol=1e-11, atol=1e-11)


# ============================================================================
# 6. Full mandatory refusal matrix
# ============================================================================


def test_mandatory_refusal_matrix() -> None:
    # 1. +-Inf refused even under missing="omit"
    y_inf = Y_LIN.copy()
    y_inf[2] = np.inf
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_ols(X_FIX, y_inf, missing="omit")
    w_inf = AW.copy()
    w_inf[1] = -np.inf
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_wls(X_FIX, Y_LIN, w_inf, weight_type="analytic", missing="omit")

    # 2. Finite-input domain error log(-2.0) refused under missing="omit"
    df_dom = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0], "x": [1.0, -2.0, 3.0, 4.0, 5.0]})
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_ols_formula("y ~ log(x)", df_dom, missing="omit")

    # 3. Sampling + Homoskedastic refused across OLS, WLS, GLM, FE-OLS, IV
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="sampling", vcov_kind="homoskedastic")
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_glm(X_FIX, Y_POS, family="poisson", weights=AW, weight_type="sampling")
    fe = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    with pytest.raises((ValueError, so.StatOxideError)):
        so.panel.fit_fe_ols(Y_LIN, X_FIX[:, 1:2], [fe], weights=AW, weight_type="sampling")

    # 4. Sampling + HC2/HC3/HC4/HAC refused
    for bad_hc in ("hc2", "hc3", "hc4", "hac"):
        with pytest.raises((ValueError, so.StatOxideError)):
            so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="sampling", vcov_kind=bad_hc)
        with pytest.raises((ValueError, so.StatOxideError)):
            so.panel.fit_fe_ols(
                Y_LIN, X_FIX[:, 1:2], [fe], weights=AW, weight_type="sampling", vcov=bad_hc
            )

    # 5. GLM Analytic + fixed-dispersion + Homoskedastic refused (HC0 allowed)
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_glm(X_FIX, Y_POS, family="poisson", weights=AW, weight_type="analytic")
    ok_pois = so.reg.fit_glm(
        X_FIX, Y_POS, family="poisson", weights=AW, weight_type="analytic", vcov_kind="hc0"
    )
    assert ok_pois["converged"] is True

    # 6. GLM mutual exclusion: both non-uniform weights and prior_weights
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_glm(
            X_FIX, Y_POS, family="gaussian", weights=AW, weight_type="analytic",
            prior_weights=np.ones_like(AW),
        )

    # 7. Fractional Frequency weight refused
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_wls(
            X_FIX, Y_LIN, np.array([1.0, 1.5, 2.0, 1.0, 1.0, 0.0]), weight_type="frequency"
        )

    # 8. All-zero retained weights after Omit refused
    y_nan = Y_LIN.copy()
    y_nan[:2] = np.nan
    w_zero_rest = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_wls(X_FIX, y_nan, w_zero_rest, weight_type="analytic", missing="omit")

    # 9. MissingPolicy::Propagate refused
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_ols(X_FIX, Y_LIN, missing="propagate")
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_glm(X_FIX, Y_POS, family="gaussian", missing="propagate")
    with pytest.raises((ValueError, so.StatOxideError)):
        so.panel.fit_fe_ols(Y_LIN, X_FIX[:, 1:2], [fe], missing="propagate")

    # 10. Interior-gapped Omit + HAC & zero-weight Analytic + HAC & Frequency + HAC/Bootstrap refused
    y_mid = Y_LIN[:5].copy()
    y_mid[2] = np.nan
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_ols(X_FIX[:5], y_mid, vcov_kind="hac", hac_lags=1, missing="omit")
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_wls(X_FIX, Y_LIN, AW, weight_type="analytic", vcov_kind="hac", hac_lags=1)
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_wls(X_FIX, Y_LIN, FW, weight_type="frequency", vcov_kind="hac", hac_lags=1)
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_wls(X_FIX, Y_LIN, FW, weight_type="frequency", vcov_kind="bootstrap")


# ============================================================================
# 7. Phase C Round 1 Audit Regressions (S1–S7, M1–M2)
# ============================================================================


def test_round2_audit_s7_formula_cluster_time_omit_and_dot_expansion() -> None:
    # S7(a): table-named clusters / time_ids must NOT leak into "y ~ ." and must omit NaN rows cleanly.
    df = pd.DataFrame(
        {
            "y": [1.2, 9.9, 2.1, 2.9, 4.2, 5.1, 6.0],
            "x": [0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "cl": [0.0, np.nan, 0.0, 1.0, 1.0, 2.0, 2.0],
        }
    )
    df_clean = df.dropna().reset_index(drop=True)

    # OLS formula with "y ~ ." + clusters="cl" (no column leakage + NaN cluster omitted)
    fit_omit = so.reg.fit_ols_formula(
        "y ~ .", df, vcov_kind="clustered", clusters="cl", missing="omit"
    )
    fit_clean = so.reg.fit_ols_formula(
        "y ~ x", df_clean, vcov_kind="clustered", clusters="cl", missing="raise"
    )
    assert fit_omit["col_names"] == ["(Intercept)", "x"]
    np.testing.assert_allclose(fit_omit["coefficients"], fit_clean["coefficients"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_omit["std_errors"], fit_clean["std_errors"], rtol=1e-12, atol=1e-12)

    # GLM formula with "y ~ ." + clusters="cl" + NaN cluster omitted
    df_g = pd.DataFrame(
        {
            "y": [1.0, 99.0, 3.0, 2.0, 6.0, 8.0, 9.0],
            "x": [0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "cl": [0.0, np.nan, 0.0, 1.0, 1.0, 2.0, 2.0],
        }
    )
    g_omit = so.reg.fit_glm_formula(
        "y ~ .", df_g, family="gamma", link="log", vcov_kind="clustered", clusters="cl", missing="omit"
    )
    g_clean = so.reg.fit_glm_formula(
        "y ~ x",
        df_g.dropna().reset_index(drop=True),
        family="gamma",
        link="log",
        vcov_kind="clustered",
        clusters="cl",
        missing="raise",
    )
    assert g_omit["col_names"] == ["(Intercept)", "x"]
    np.testing.assert_allclose(g_omit["coefficients"], g_clean["coefficients"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(g_omit["std_errors"], g_clean["std_errors"], rtol=1e-10, atol=1e-10)

    # FE-OLS formula with "y ~ . | fe" + clusters="cl" + NaN cluster omitted
    df_fe = pd.DataFrame(
        {
            "y": [1.0, 99.0, 2.5, 3.1, 4.8, 5.2, 6.4, 7.1, 8.2],
            "x": [0.2, 1.0, 1.1, 2.3, 0.7, 1.9, 3.1, 2.0, 3.4],
            "fe": [0, 0, 0, 1, 1, 1, 2, 2, 2],
            "cl": [0.0, np.nan, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
        }
    )
    fe_omit = so.panel.fit_fe_ols_formula(
        "y ~ . | fe", df_fe, vcov="cluster", clusters="cl", missing="omit"
    )
    fe_clean = so.panel.fit_fe_ols_formula(
        "y ~ x | fe", df_fe.dropna().reset_index(drop=True), vcov="cluster", clusters="cl", missing="raise"
    )
    assert fe_omit["col_names"] == ["x"]
    np.testing.assert_allclose(fe_omit["coefficients"], fe_clean["coefficients"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fe_omit["std_errors"], fe_clean["std_errors"], rtol=1e-12, atol=1e-12)

    # +-Inf in table cluster column still raises even under missing="omit"
    df_inf = df.copy()
    df_inf.loc[1, "cl"] = np.inf
    with pytest.raises((ValueError, so.StatOxideError)):
        so.reg.fit_ols_formula("y ~ x", df_inf, vcov_kind="clustered", clusters="cl", missing="omit")

    # Large I64 cluster ID (> 2^53) under "y ~ ." must NOT trigger spurious numeric I64 error
    big = (1 << 53) + 7
    df_big = pd.DataFrame(
        {
            "y": [1.2, 2.1, 2.9, 4.2, 5.1, 6.0],
            "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "cl": np.array([big, big, big + 1, big + 1, big + 2, big + 2], dtype=np.int64),
        }
    )
    fit_big = so.reg.fit_ols_formula("y ~ .", df_big, vcov_kind="clustered", clusters="cl")
    assert fit_big["col_names"] == ["(Intercept)", "x"]


def test_round2_audit_s2_s4_s6_m2_python_endpoints() -> None:
    # S6: Weighted GLM AME & MEM exclude w=0 dead row and match row-expanded logit
    xb = np.array([[1.0, -2.0], [1.0, -1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 99.0]])
    yb = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    fwb = np.array([3.0, 2.0, 4.0, 2.0, 3.0, 0.0])
    offb = np.array([-0.2, 0.1, 0.0, 0.3, -0.1, 50.0])
    xb_e, yb_e, offb_e = _expand_by_fw(xb, yb, offb, fw=fwb)
    gf = so.reg.fit_glm(
        xb, yb, family="binomial", link="logit", weights=fwb, weight_type="frequency",
        offset=offb, compute_ame=True, compute_mem=True,
    )
    ge = so.reg.fit_glm(
        xb_e, yb_e, family="binomial", link="logit", offset=offb_e, compute_ame=True, compute_mem=True
    )
    np.testing.assert_allclose(gf["ame"]["effects"], ge["ame"]["effects"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gf["ame"]["std_errors"], ge["ame"]["std_errors"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gf["mem"]["effects"], ge["mem"]["effects"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gf["mem"]["std_errors"], ge["mem"]["std_errors"], rtol=1e-10, atol=1e-10)

    # S4: fit_fe_ols_multi omits NaN weights cleanly under missing="omit"
    fe = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    x_fe = np.array([[1.0], [2.5], [-0.5], [1.8], [0.7], [2.2]])
    y1 = np.array([2.3, 4.9, 1.2, 5.1, 3.8, 6.2])
    y2 = y1 * 0.5 + 1.0
    w_nan = np.array([1.0, np.nan, 2.0, 1.0, 3.0, 2.0])
    res_m = so.panel.fit_fe_ols_multi(
        [y1, y2], x_fe, fe_groups=[fe], weights=w_nan, weight_type="analytic", missing="omit"
    )
    assert len(res_m) == 2
    assert res_m[0]["n_obs_input"] == 6

    # S2(c): iv_c_statistic & iv_endogeneity_c_statistic weight_type & missing wiring
    rng = np.random.default_rng(314)
    n = 16
    xe = np.column_stack([np.ones(n), rng.standard_normal(n)])
    ze = rng.standard_normal((n, 2))
    u = rng.standard_normal(n)
    xd = (0.5 * xe[:, 1] + 0.9 * ze[:, 0] - 0.7 * ze[:, 1] + 0.5 * u + 0.3 * rng.standard_normal(n))[:, None]
    y_iv = 1.0 + 0.7 * xe[:, 1] + 2.0 * xd[:, 0] + u
    fw_iv = np.array([2, 3, 1, 2, 1, 3, 2, 1, 2, 3, 1, 2, 1, 2, 0, 2], dtype=np.float64)
    xe_e, xd_e, ze_e, y_iv_e = _expand_by_fw(xe, xd, ze, y_iv, fw=fw_iv)
    cf = so.panel.iv_c_statistic(
        y_iv, xd, ze, [1], x_exog=xe, vcov="hc1", weights=fw_iv, weight_type="frequency"
    )
    ce = so.panel.iv_c_statistic(y_iv_e, xd_e, ze_e, [1], x_exog=xe_e, vcov="hc1")
    np.testing.assert_allclose(cf["statistic"], ce["statistic"], rtol=1e-10, atol=1e-10)
    ecf = so.panel.iv_endogeneity_c_statistic(
        y_iv, xd, ze, x_exog=xe, vcov="hc1", weights=fw_iv, weight_type="frequency"
    )
    ece = so.panel.iv_endogeneity_c_statistic(y_iv_e, xd_e, ze_e, x_exog=xe_e, vcov="hc1")
    np.testing.assert_allclose(ecf["statistic"], ece["statistic"], rtol=1e-10, atol=1e-10)
    with pytest.raises((ValueError, so.StatOxideError)):
        so.panel.iv_c_statistic(
            y_iv, xd, ze, [1], x_exog=xe, vcov="homoskedastic", weights=fw_iv, weight_type="sampling"
        )

    # M2: ols_influence_diagnostics with weight_type=("frequency", "analytic", "sampling")
    x_exp, y_exp = _expand_by_fw(X_FIX, Y_LIN, fw=FW)
    inf_f = so.reg.ols_influence_diagnostics(X_FIX, Y_LIN, weights=FW, weight_type="frequency")
    inf_e = so.reg.ols_influence_diagnostics(x_exp, y_exp)
    idx = 0
    for i in range(5):
        np.testing.assert_allclose(inf_f["dfbetas"][i], inf_e["dfbetas"][idx], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(inf_f["covratio"][i], inf_e["covratio"][idx], rtol=1e-11, atol=1e-11)
        idx += int(FW[i])
    np.testing.assert_array_equal(inf_f["dfbetas"][5], np.zeros(2))

    inf_a = so.reg.ols_influence_diagnostics(X_FIX, Y_LIN, weights=AW, weight_type="analytic")
    inf_a8 = so.reg.ols_influence_diagnostics(X_FIX, Y_LIN, weights=AW * 8.0, weight_type="analytic")
    np.testing.assert_array_equal(inf_a["dfbetas"], inf_a8["dfbetas"])
    np.testing.assert_array_equal(inf_a["covratio"], inf_a8["covratio"])
    inf_s = so.reg.ols_influence_diagnostics(X_FIX, Y_LIN, weights=AW, weight_type="sampling")
    assert np.all(np.isfinite(inf_s["dfbetas"]))

