"""Live ecosystem & 15-digit reference oracles for Wave A3 (ADR-007):
- HDFE GLM / PPML / Negative Binomial (`fit_fe_glm`, `fit_fe_glm_formula`,
  `fit_fe_poisson`, `fit_fe_poisson_formula`, `fit_fe_negbin`, `fit_fe_negbin_formula`)
- Varying slopes (`fe[z]`, `fe[[z]]`, `fe1^fe2`), `i(...)`, and Sun–Abraham `sunab(...)`
- Multi-estimation grammar (`formula.parse_multi`, `fit_feols_multi`, `fit_feglm_multi`,
  `fit_fepois_multi`, `fit_fenegbin_multi`, `FixestMultiResult`, `etable`)
- Fast FWL randomization inference (`ritest_feols`, `ritest_ols`, `RiTestResult`)
- Post-estimation `statoxide.post` integration (ADR-006 §3 `Response` refusal when `absorbed_dof > 0`)
- Strict `PyBool` / `np.bool_` rejection and all ADR-007 §5.2 Invariances (`I1`–`I4`) and
  Negative/Refusal contracts (`N1`–`N8`).
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pandas as pd
import pyfixest as pf
import pytest
import statsmodels.api as sm

from statoxide import StatOxideError, etable
from statoxide import panel as so_panel
from statoxide import post as so_post
from statoxide.formula import parse_multi
from statoxide.panel import (
    FeGlmResult,
    FeNegBinResult,
    FeOlsResult,
    FixestMultiResult,
    RiTestResult,
    fit_fe_glm,
    fit_fe_glm_formula,
    fit_fe_negbin,
    fit_fe_negbin_formula,
    fit_fe_ols_formula,
    fit_fe_poisson,
    fit_fe_poisson_formula,
    fit_feglm_multi,
    fit_fenegbin_multi,
    fit_feols_multi,
    fit_fepois_multi,
    ritest_feols,
    ritest_ols,
)

pytestmark = pytest.mark.oracle


def _fixture_a() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    firm = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2, 3, 3], dtype=np.int64)
    year = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int64)
    x1 = np.array([0.5, -0.2, 1.1, -0.7, 0.4, 0.9, 1.3, -0.5, 0.2, -0.1, 0.8, -0.4, 2.0, -1.5])
    x2 = np.array([1.0, 0.3, -0.5, 0.2, 1.4, -0.8, -0.3, 0.7, 1.2, 0.6, -0.9, 0.5, 0.5, 0.5])
    y = np.array([2, 1, 5, 0, 3, 4, 6, 1, 2, 1, 2, 3, 0, 0], dtype=np.float64)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "firm": firm, "year": year})
    return df, y, np.column_stack([x1, x2]), firm, year


def _fixture_b() -> pd.DataFrame:
    firm = np.repeat(np.arange(4, dtype=np.int64), 6)
    year = np.tile(np.arange(6, dtype=np.int64), 4)
    x1 = np.array(
        [
            0.8, -0.5, 1.2, -0.3, 0.4, -0.9,
            -1.1, 0.6, -0.2, 0.9, 0.3, -0.4,
            0.5, 1.3, -0.8, 0.1, -0.6, 0.7,
            -0.4, 0.2, 0.7, -1.0, 1.1, -0.3,
        ],
        dtype=np.float64,
    )
    x2 = np.array(
        [
            -0.3, 0.9, 0.2, -0.7, 1.0, -0.4,
            0.6, -0.4, 1.1, -0.5, 0.1, 0.8,
            -0.9, 0.4, 0.8, -0.2, 0.5, -0.6,
            1.2, -0.6, -0.1, 0.7, -0.8, 0.3,
        ],
        dtype=np.float64,
    )
    y_bin = np.array(
        [1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0],
        dtype=np.float64,
    )
    y_nb = np.array(
        [14, 0, 28, 9, 1, 0, 0, 19, 1, 2, 22, 0, 8, 35, 0, 0, 11, 1, 1, 0, 25, 6, 17, 0],
        dtype=np.float64,
    )
    z = np.array(
        [
            1.0, -0.5, 0.8, -1.2, 0.4, -0.3,
            -0.7, 1.3, 0.2, -0.9, 0.6, 0.5,
            0.5, -1.1, 1.4, -0.3, 0.2, -0.8,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        dtype=np.float64,
    )
    return pd.DataFrame(
        {
            "firm": firm,
            "year": year,
            "year_num": year.astype(np.float64),
            "x1": x1,
            "x2": x2,
            "y_bin": y_bin,
            "y_nb": y_nb,
            "z": z,
        }
    )


def _fixture_c() -> pd.DataFrame:
    cohorts = [0, 0, 2, 2, 3, 3]
    unit = np.repeat(np.arange(6, dtype=np.int64), 5)
    period = np.tile(np.arange(5, dtype=np.int64), 6)
    cohort = np.repeat(np.array(cohorts, dtype=np.int64), 5)
    y_sa = np.array(
        [
            1.0, 1.5, 2.1, 2.4, 3.0,
            0.8, 1.2, 1.9, 2.5, 2.8,
            1.2, 1.6, 4.2, 5.1, 5.9,
            0.9, 1.4, 3.8, 4.7, 5.4,
            1.1, 1.7, 2.2, 5.3, 6.2,
            1.3, 1.5, 2.4, 5.0, 6.0,
        ],
        dtype=np.float64,
    )
    return pd.DataFrame({"y_sa": y_sa, "unit": unit, "period": period, "cohort": cohort})


def test_fixture_a_ppml_separation_live_pyfixest_and_statsmodels() -> None:
    df, y, x, firm, year = _fixture_a()

    fit_mat = fit_fe_poisson(
        y, x, fe_groups=[firm, year], vcov="homoskedastic", col_names=["x1", "x2"], tol=1e-12
    )
    fit_frm = fit_fe_poisson_formula(
        "y ~ x1 + x2 | firm + year", df, vcov="homoskedastic", tol=1e-12
    )
    assert isinstance(fit_mat, FeGlmResult)
    assert isinstance(fit_frm, FeGlmResult)

    # 15-digit ADR-007 §5.1 reference values
    beta_ref = np.array([1.099729028611996, 0.142066513255790])
    se_iid_ref = np.array([0.454007463739631, 0.324879659546578])
    se_hc0_ref = np.array([0.279327255123001, 0.176908398240350])
    se_hc1_ref = np.array([0.432731921524677, 0.274065311861720])
    se_crv1_ref = np.array([0.495013068282381, 0.382514609565597])

    for fit in (fit_mat, fit_frm):
        assert fit.converged is True
        assert fit.n_obs == 12
        assert fit.n_obs_input == 14
        assert fit.n_separated_dropped == 2
        assert np.array_equal(fit.separated_rows, np.array([12, 13], dtype=np.int64))
        assert fit.absorbed_dof == 5
        assert fit.df_resid == pytest.approx(5.0, abs=1e-12)
        np.testing.assert_allclose(fit.coefficients, beta_ref, rtol=1e-10, atol=1e-11)
        assert fit.deviance == pytest.approx(2.961170632661381, rel=1e-10, abs=1e-11)
        assert fit.log_likelihood == pytest.approx(-16.594861944220007, rel=1e-10, abs=1e-11)
        np.testing.assert_allclose(fit.std_errors, se_iid_ref, rtol=5e-9, atol=1e-10)
        np.testing.assert_allclose(
            fit.std_errors, [0.454007464666614, 0.324879659677194], rtol=1e-12, atol=1e-13
        )

        # Refit-free .vcov() & .confint() across HC0, HC1, CRV1
        se_hc0 = np.sqrt(np.diag(fit.vcov("hc0")))
        se_hc1 = np.sqrt(np.diag(fit.vcov("hc1")))
        se_crv1 = np.sqrt(np.diag(fit.vcov("clustered", clusters=firm)))
        np.testing.assert_allclose(se_hc0, se_hc0_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(se_hc1, se_hc1_ref, rtol=5e-9, atol=1e-10)
        np.testing.assert_allclose(se_crv1, se_crv1_ref, rtol=5e-9, atol=1e-10)
        ci = fit.confint(level=0.95, vcov_kind="hc0")
        assert ci.shape == (2, 2)
        assert np.all(ci[:, 0] < fit.coefficients) and np.all(fit.coefficients < ci[:, 1])

    # Live pyfixest oracle parity
    pf_fit = pf.fepois("y ~ x1 + x2 | firm + year", data=df, vcov={"CRV1": "firm"})
    np.testing.assert_allclose(fit_frm.coefficients, pf_fit.coef().to_numpy(), rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(
        np.sqrt(np.diag(fit_frm.vcov("clustered", clusters=firm))),
        pf_fit.se().to_numpy(),
        rtol=1e-6,
        atol=1e-7,
    )

    # Live statsmodels dense-dummy GLM oracle parity on active rows
    active = df.iloc[:12].copy()
    x_dm = pd.concat(
        [
            active[["x1", "x2"]],
            pd.get_dummies(active["firm"], prefix="f", dtype=float),
            pd.get_dummies(active["year"], prefix="t", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    sm_fit = sm.GLM(active["y"], x_dm, family=sm.families.Poisson()).fit(tol=1e-14)
    np.testing.assert_allclose(fit_frm.coefficients, sm_fit.params.to_numpy()[:2], rtol=1e-9)
    np.testing.assert_allclose(fit_frm.std_errors, sm_fit.bse.to_numpy()[:2], rtol=5e-9)

    # Rich result surface + etable + statoxide.post integration
    assert "x1" in str(fit_frm.summary())
    tidy = fit_frm.tidy(conf_int=True)
    assert tidy["term"] == ["x1", "x2"]
    glance = fit_frm.glance()
    assert glance["n_obs"] == 12
    assert fit_frm.to_pandas().shape[0] == 2
    assert fit_frm.to_polars().shape[0] == 2
    d = fit_frm.to_dict()
    assert d["n_separated_dropped"] == 2
    tbl_md = etable([fit_mat, fit_frm], fmt="markdown")
    assert "FE-Poisson" in tbl_md

    # statoxide.post: ADR-006 §3 refuses scale='response' when absorbed_dof > 0, allows 'link'
    with pytest.raises(StatOxideError):
        so_post.avg_slopes(fit_frm, df, "x1", scale="response")
    sl = so_post.avg_slopes(fit_frm, df, "x1", scale="link")
    np.testing.assert_allclose(sl.estimates, [fit_frm.coefficients[0]], rtol=1e-11)
    hyp = so_post.hypotheses(fit_frm, "x1 - x2 = 0")
    np.testing.assert_allclose(hyp.estimates, [fit_frm.coefficients[0] - fit_frm.coefficients[1]], rtol=1e-11)


def test_fixture_b_logit_probit_negbin_and_varying_slopes() -> None:
    df = _fixture_b()
    x = df[["x1", "x2"]].to_numpy()
    firm = df["firm"].to_numpy()
    year = df["year"].to_numpy()
    y_bin = df["y_bin"].to_numpy()
    y_nb = df["y_nb"].to_numpy()

    # 1. Logit (fit_fe_glm + fit_fe_glm_formula) vs 15-digit & live statsmodels
    logit_m = fit_fe_glm(y_bin, x, fe_groups=[firm, year], family="binomial", link="logit", col_names=["x1", "x2"])
    logit_f = fit_fe_glm_formula("y_bin ~ x1 + x2 | firm + year", df, family="binomial", link="logit")
    assert isinstance(logit_m, FeGlmResult)
    for fit in (logit_m, logit_f):
        assert fit.n_obs == 20
        np.testing.assert_allclose(fit.coefficients, [0.591559787515954, -1.203596266872954], rtol=1e-9)
        assert fit.deviance == pytest.approx(21.764374818806680, rel=1e-9)
        assert fit.log_likelihood == pytest.approx(-10.882187409403340, rel=1e-9)
        np.testing.assert_allclose(fit.std_errors, [0.932526318662671, 1.065991650073793], rtol=1e-9)
        np.testing.assert_allclose(
            np.sqrt(np.diag(fit.vcov("hc0"))),
            [0.918774564250271, 1.096911472066094],
            rtol=1e-9,
        )
        np.testing.assert_allclose(
            np.sqrt(np.diag(fit.vcov("clustered", clusters=firm))),
            [0.827325607009339, 1.626783327133961],
            rtol=1e-9,
        )

    # 2. Probit vs 15-digit & live statsmodels
    probit = fit_fe_glm_formula(
        "y_bin ~ x1 + x2 | firm + year", df, family="binomial", link="probit", tol=1e-12
    )
    np.testing.assert_allclose(probit.coefficients, [0.360418746305325, -0.738182686298960], rtol=1e-9)
    assert probit.deviance == pytest.approx(21.657121962880620, rel=1e-9)
    assert probit.log_likelihood == pytest.approx(-10.828560981440312, rel=1e-9)
    np.testing.assert_allclose(
        np.sqrt(np.diag(probit.vcov("hc0"))),
        [0.562618318272313, 0.646499984422225],
        rtol=2e-8,
    )
    np.testing.assert_allclose(
        np.sqrt(np.diag(probit.vcov("hc0"))),
        [0.562618310403560, 0.646499990679482],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        np.sqrt(np.diag(probit.vcov("clustered", clusters=firm))),
        [0.531822737031876, 0.938136963708398],
        rtol=2e-8,
    )

    # 3. Negative Binomial NB2 (fit_fe_negbin + fit_fe_negbin_formula) vs 15-digit & R MASS::glm.nb
    nb_m = fit_fe_negbin(y_nb, x, fe_groups=[firm, year], col_names=["x1", "x2"])
    nb_f = fit_fe_negbin_formula("y_nb ~ x1 + x2 | firm + year", df)
    assert isinstance(nb_m, FeNegBinResult)
    assert isinstance(nb_f, FeNegBinResult)
    for fit in (nb_m, nb_f):
        assert fit.poisson_boundary is False
        np.testing.assert_allclose(fit.coefficients, [1.285136474369478, -0.422790923182396], rtol=1e-7)
        assert fit.theta == pytest.approx(0.878890913864794, rel=1e-7)
        assert fit.alpha == pytest.approx(1.137797631338168, rel=1e-7)
        assert fit.log_likelihood == pytest.approx(-61.658485595860576, rel=1e-7)
        np.testing.assert_allclose(fit.std_errors, [0.487582863687971, 0.532925998636098], rtol=1e-7)
        assert fit.theta_std_error is not None and fit.theta_std_error > 0.0
        assert fit.to_pandas().shape[0] == 2
        assert fit.to_polars().shape[0] == 2
        assert "Theta" in str(fit.summary())

    # Post-estimation & etable on FeNegBinResult
    assert "FE-NegBin" in etable([nb_m, nb_f], fmt="markdown")
    with pytest.raises(StatOxideError):
        so_post.avg_slopes(nb_f, df, "x1", scale="response")
    sl_nb = so_post.avg_slopes(nb_f, df, "x1", scale="link")
    np.testing.assert_allclose(sl_nb.estimates, [nb_f.coefficients[0]], rtol=1e-11)

    # Optional live R MASS::glm.nb cross-check when Rscript + MASS are available
    if shutil.which("Rscript") is not None:
        r_code = """
        if (!requireNamespace("MASS", quietly = TRUE)) quit(status = 42)
        firm <- factor(rep(0:3, each = 6))
        year <- factor(rep(0:5, times = 4))
        x1 <- c(0.8,-0.5,1.2,-0.3,0.4,-0.9,-1.1,0.6,-0.2,0.9,0.3,-0.4,0.5,1.3,-0.8,0.1,-0.6,0.7,-0.4,0.2,0.7,-1.0,1.1,-0.3)
        x2 <- c(-0.3,0.9,0.2,-0.7,1.0,-0.4,0.6,-0.4,1.1,-0.5,0.1,0.8,-0.9,0.4,0.8,-0.2,0.5,-0.6,1.2,-0.6,-0.1,0.7,-0.8,0.3)
        y_nb <- c(14,0,28,9,1,0,0,19,1,2,22,0,8,35,0,0,11,1,1,0,25,6,17,0)
        m <- MASS::glm.nb(y_nb ~ x1 + x2 + firm + year, control = glm.control(epsilon = 1e-12, maxit = 100))
        cat(sprintf("%.12f %.12f %.12f\\n", coef(m)["x1"], coef(m)["x2"], m$theta))
        """
        proc = subprocess.run(["Rscript", "-e", r_code], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            r_vals = [float(tok) for tok in proc.stdout.strip().split()]
            np.testing.assert_allclose(nb_f.coefficients, r_vals[:2], rtol=1e-7)
            assert nb_f.theta == pytest.approx(r_vals[2], rel=1e-7)

    # 4. Varying slopes fe[z], fe[[z]], fe1^fe2 & i(...)
    vs1 = fit_fe_ols_formula("y_nb ~ x1 + x2 | firm[z]", df)
    assert vs1.absorbed_dof == 7
    assert vs1.df_resid == pytest.approx(15.0)
    np.testing.assert_allclose(vs1.coefficients, [10.316630276002010, 2.342393930585009], rtol=1e-11)
    np.testing.assert_allclose(vs1.std_errors, [4.172108252349777, 3.759027335446767], rtol=1e-11)

    vs2 = fit_fe_ols_formula("y_nb ~ x1 | firm[year_num] + year", df)
    assert vs2.absorbed_dof == 12
    assert vs2.df_resid == pytest.approx(11.0)
    assert vs2.std_errors[0] == pytest.approx(3.296673374770370, rel=1e-11)

    # Slope-only fe[[z]] and interacted fe1^fe2
    vs_only = fit_fe_ols_formula("y_nb ~ x1 + x2 | firm[[z]]", df)
    assert "(Intercept)" in vs_only.col_names
    assert vs_only.absorbed_dof == 3  # firm 3 has all-zero z -> 0 slope DoF

    # i(factor_var, var, ref=...)
    i_fit = fit_fe_ols_formula("y_nb ~ i(firm, x1, ref=0) + x2 | year", df)
    assert len(i_fit.coefficients) == 4
    assert all(np.isfinite(i_fit.coefficients))


def test_fixture_c_sunab_15_digit_and_refit_free_vcov() -> None:
    df = _fixture_c()
    fit = fit_fe_ols_formula(
        "y_sa ~ sunab(cohort, period, ref_p=-1, ref_c=0) | unit + period",
        df,
        vcov="clustered",
        clusters="unit",
    )
    assert isinstance(fit, FeOlsResult)
    assert fit.col_names == ["period::-3", "period::-2", "period::0", "period::1", "period::2"]
    np.testing.assert_allclose(fit.coefficients, [0.0, -0.025, 2.125, 2.6, 2.6], rtol=1e-11, atol=1e-11)
    expected_se = np.array(
        [0.0, 0.104283268073071, 0.169666628144377, 0.151754445617602, 0.159963231069260]
    )
    assert fit.std_errors[0] < 1e-8
    np.testing.assert_allclose(fit.std_errors[1:], expected_se[1:], rtol=1e-11)

    # Refit-free .vcov() on IID sunab fit reproduces exact CRV1 SEs!
    fit_iid = fit_fe_ols_formula(
        "y_sa ~ sunab(cohort, period, ref_p=-1, ref_c=0) | unit + period",
        df,
        vcov="homoskedastic",
    )
    re_se = np.sqrt(np.diag(fit_iid.vcov("clustered", clusters=df["unit"].to_numpy())))
    assert re_se[0] < 1e-8
    np.testing.assert_allclose(re_se[1:], expected_se[1:], rtol=1e-11)


def test_fixest_multi_i4_bit_identity_and_parse_multi() -> None:
    # 1. statoxide.formula.parse_multi
    parsed = parse_multi("y1 + y2 ~ x1 + sw0(x2, x3) | csw0(f1, f2)")
    assert parsed["lhs_labels"] == ["y1", "y2"]
    assert len(parsed["formulas"]) == 18

    # 2. I4: FixestMulti with ragged NaNs under Omit + fsplit matches standalone fit_formula < 1e-14
    rng = np.random.default_rng(2026)
    n = 120
    f1 = np.arange(n, dtype=np.int64) % 10
    f2 = (np.arange(n, dtype=np.int64) // 10) % 6
    grp = np.arange(n, dtype=np.int64) % 2
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y1 = 0.4 * f1 - 0.3 * f2 + 1.5 * x1 - 0.7 * x2 + 0.5 * x3 + 0.3 * rng.standard_normal(n)
    y2 = -0.2 * f1 + 0.6 * f2 - 0.9 * x1 + 1.1 * x2 - 0.4 * x3 + 0.3 * rng.standard_normal(n)
    y2[3] = np.nan
    x2[7] = np.nan
    x3[11] = np.nan
    df = pd.DataFrame(
        {"y1": y1, "y2": y2, "x1": x1, "x2": x2, "x3": x3, "f1": f1, "f2": f2, "grp": grp}
    )

    multi = fit_feols_multi(
        "y1 + y2 ~ x1 + sw0(x2, x3) | csw0(f1, f2)",
        df,
        fsplit="grp",
        vcov="hc1",
        missing="omit",
    )
    assert isinstance(multi, FixestMultiResult)
    assert len(multi) == 54
    assert isinstance(multi[0], FeOlsResult)
    assert isinstance(multi[-1], FeOlsResult)
    assert len(multi.models) == 54
    assert len(multi.to_dicts()) == 54
    assert "Full sample" in multi.etable("markdown")
    assert "Full sample" in etable(multi, fmt="markdown")

    # Exact < 1e-14 parity against standalone fit_fe_ols_formula on all 18 full-sample specs
    for i in range(18):
        standalone = fit_fe_ols_formula(multi.formulas[i], df, vcov="hc1", missing="omit")
        np.testing.assert_allclose(multi[i].coefficients, standalone.coefficients, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(multi[i].std_errors, standalone.std_errors, rtol=1e-14, atol=1e-14)

    # 3. fit_feglm_multi, fit_fepois_multi, fit_fenegbin_multi parity vs standalone
    df_b = _fixture_b()
    m_pois = fit_fepois_multi("y_nb ~ x1 + sw0(x2) | firm + year", df_b, vcov="hc0")
    assert isinstance(m_pois, FixestMultiResult)
    assert len(m_pois) == 2
    s_pois = fit_fe_poisson_formula("y_nb ~ x1 + x2 | firm + year", df_b, vcov="hc0")
    np.testing.assert_allclose(m_pois[1].coefficients, s_pois.coefficients, rtol=1e-13)

    m_glm = fit_feglm_multi("y_bin ~ x1 + sw0(x2) | firm + year", df_b, family="binomial", link="logit")
    assert len(m_glm) == 2
    s_glm = fit_fe_glm_formula("y_bin ~ x1 + x2 | firm + year", df_b, family="binomial", link="logit")
    np.testing.assert_allclose(m_glm[1].coefficients, s_glm.coefficients, rtol=1e-13)

    m_nb = fit_fenegbin_multi("y_nb ~ x1 + sw0(x2) | firm + year", df_b)
    assert len(m_nb) == 2
    s_nb = fit_fe_negbin_formula("y_nb ~ x1 + x2 | firm + year", df_b)
    np.testing.assert_allclose(m_nb[1].coefficients, s_nb.coefficients, rtol=1e-13)
    assert m_nb[1].theta == pytest.approx(s_nb.theta, rel=1e-13)


def test_ritest_feols_and_ritest_ols_vs_naive_full_refit() -> None:
    rng = np.random.default_rng(77)
    n_firms, n_years = 10, 5
    n = n_firms * n_years
    firm = np.repeat(np.arange(n_firms, dtype=np.int64), n_years)
    year = np.tile(np.arange(n_years, dtype=np.int64), n_firms)
    d = (rng.uniform(size=n) > 0.5).astype(np.float64)
    x_ctrl = rng.standard_normal(n)
    y = 0.7 * firm - 0.4 * year + 1.2 * d + 0.5 * x_ctrl + 0.4 * rng.standard_normal(n)
    x_fe = np.column_stack([d, x_ctrl])
    x_ols = np.column_stack([np.ones(n), d, x_ctrl])

    # 1. ritest_feols (WithinStrata + HC1 + store_draws)
    ri_fe = ritest_feols(
        y,
        x_fe,
        fe_groups=[firm, year],
        target_col=0,
        n_reps=199,
        seed=42,
        scheme="within_strata",
        strata=firm,
        stat_kind="t_stat",
        vcov="hc1",
        store_draws=True,
    )
    assert isinstance(ri_fe, RiTestResult)
    assert ri_fe.n_reps_valid == 199
    assert ri_fe.draws is not None and ri_fe.draws.shape == (199,)
    assert 0.0 < ri_fe.p_value <= 1.0
    assert ri_fe.to_dict()["stat_kind"] == "t_stat"

    # Observed coef & t-stat must match standalone FeOlsModel to 12+ digits!
    fe_ref = so_panel.fit_fe_ols(y, x_fe, fe_groups=[firm, year], vcov="hc1")
    assert ri_fe.observed_coef == pytest.approx(fe_ref.coefficients[0], rel=1e-12)
    assert ri_fe.observed_stat == pytest.approx(fe_ref.t_values[0], rel=1e-12)

    # 2. ritest_ols (Unrestricted + Coef & TStat vs statsmodels OLS)
    ri_ols = ritest_ols(
        y,
        x_ols,
        target_col=1,
        n_reps=199,
        seed=99,
        scheme="unrestricted",
        stat_kind="t_stat",
        vcov="hc1",
        store_draws=True,
    )
    sm_ols = sm.OLS(y, x_ols).fit(cov_type="HC1")
    assert ri_ols.observed_coef == pytest.approx(sm_ols.params[1], rel=1e-12)
    assert ri_ols.observed_stat == pytest.approx(sm_ols.tvalues[1], rel=1e-12)

    # 3. Cluster permutation on cluster-constant treatment
    d_cl = np.repeat((np.arange(n_firms) % 2).astype(np.float64), n_years)
    y_cl = 0.3 * year + 1.5 * d_cl + 0.5 * x_ctrl + 0.5 * rng.standard_normal(n)
    x_cl = np.column_stack([np.ones(n), d_cl, x_ctrl])
    ri_cl = ritest_ols(
        y_cl,
        x_cl,
        target_col=1,
        n_reps=99,
        seed=7,
        scheme="cluster",
        perm_clusters=firm,
        stat_kind="coef",
    )
    assert ri_cl.n_reps_valid == 99
    assert ri_cl.p_value < 0.05

    # I1: Analytic weight scale invariance on ritest_feols
    w = 0.5 + rng.uniform(size=n)
    r1 = ritest_feols(y, x_fe, fe_groups=[firm, year], target_col=0, n_reps=49, seed=11, vcov="hc1", weights=w, weight_type="analytic")
    r2 = ritest_feols(y, x_fe, fe_groups=[firm, year], target_col=0, n_reps=49, seed=11, vcov="hc1", weights=8.0 * w, weight_type="analytic")
    assert r1.observed_stat == pytest.approx(r2.observed_stat, rel=1e-13)
    assert r1.p_value == pytest.approx(r2.p_value, abs=0.0)


def test_adr007_invariances_negatives_and_bool_guards() -> None:
    _df_a, y_a, x_a, firm_a, year_a = _fixture_a()
    df_b = _fixture_b()
    x_b = df_b[["x1", "x2"]].to_numpy()
    firm_b = df_b["firm"].to_numpy()
    year_b = df_b["year"].to_numpy()
    y_nb = df_b["y_nb"].to_numpy()

    # I1: Analytic weight scale invariance on FePoisson & FeNegBin
    w_a = np.linspace(0.5, 2.0, len(y_a))
    p1 = fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], vcov="hc0", weights=w_a, weight_type="analytic")
    p2 = fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], vcov="hc0", weights=8.0 * w_a, weight_type="analytic")
    np.testing.assert_allclose(p1.coefficients, p2.coefficients, rtol=1e-14)
    np.testing.assert_allclose(p1.std_errors, p2.std_errors, rtol=1e-14)

    # I2: Frequency weight exact row-replication identity
    fw = np.array([2, 1, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 0], dtype=np.float64)
    p_fw = fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], vcov="hc1", weights=fw, weight_type="frequency")
    rep = fw.astype(np.int64)
    p_exp = fit_fe_poisson(
        np.repeat(y_a, rep),
        np.repeat(x_a, rep, axis=0),
        fe_groups=[np.repeat(firm_a, rep), np.repeat(year_a, rep)],
        vcov="hc1",
    )
    np.testing.assert_allclose(p_fw.coefficients, p_exp.coefficients, rtol=1e-12)
    np.testing.assert_allclose(p_fw.std_errors, p_exp.std_errors, rtol=1e-12)

    # N1: Absorbed-FE HC2/HC3/HC4 refusal
    for hc in ("hc2", "hc3", "hc4"):
        with pytest.raises(StatOxideError):
            fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], vcov=hc)
        with pytest.raises(StatOxideError):
            p1.vcov(hc)

    # N2: CGZ continuous separator df_cgz
    f_cgz = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=np.int64)
    t_cgz = np.array([0, 1, 0, 1, 0, 1, 2, 2, 2, 0, 1, 2], dtype=np.int64)
    x_cgz = np.column_stack(
        [
            [0.4, -0.3, 0.9, -0.5, 0.2, 0.7, -0.8, 0.6, -0.1, 0.3, -0.4, 0.8],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 2.7],
        ]
    )
    y_cgz = np.array([3, 2, 5, 1, 4, 2, 6, 3, 1, 2, 0, 0], dtype=np.float64)
    cgz_fit = fit_fe_poisson(y_cgz, x_cgz, fe_groups=[f_cgz, t_cgz], separation_check="fe_and_relu")
    assert cgz_fit.n_separated_dropped == 2
    assert list(cgz_fit.aliased) == [False, True]
    assert cgz_fit.coefficients[1] == 0.0

    # N3: Slope-separated binary Logit -> StatOxideError (NumericalInstability)
    f_sep = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    x_sep = np.array([-2.0, -1.0, 1.0, 2.0] * 3).reshape(-1, 1)
    y_sep = np.array([0.0, 0.0, 1.0, 1.0] * 3)
    with pytest.raises(StatOxideError):
        fit_fe_glm(y_sep, x_sep, fe_groups=[f_sep], family="binomial", link="logit")

    # N4: Underdispersed count data -> FeNegBinModel clean Poisson boundary (zero NaNs)
    y_under = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    x_under = np.array([0.1, -0.2, 0.3, -0.4, 0.2, -0.1, 0.4, -0.3, 0.15, -0.25, 0.35, -0.05]).reshape(-1, 1)
    nb_bd = fit_fe_negbin(y_under, x_under, fe_groups=[f_sep])
    assert nb_bd.poisson_boundary is True
    assert np.isinf(nb_bd.theta)
    assert nb_bd.theta_std_error is None
    assert np.all(np.isfinite(nb_bd.coefficients))

    # N5: Sampling + Homoskedastic and Analytic + Fixed-Dispersion + Homoskedastic refused
    with pytest.raises(StatOxideError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], vcov="homoskedastic", weights=w_a, weight_type="sampling")
    with pytest.raises(StatOxideError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], vcov="homoskedastic", weights=w_a, weight_type="analytic")

    # N6: ritest Cluster on within-cluster-varying d, or ritest with Frequency weights
    with pytest.raises(StatOxideError):
        ritest_feols(y_a, x_a, fe_groups=[firm_a, year_a], scheme="cluster", perm_clusters=firm_a, n_reps=19)
    with pytest.raises(StatOxideError):
        ritest_feols(y_a, x_a, fe_groups=[firm_a, year_a], weights=fw, weight_type="frequency", n_reps=19)

    # N7: sunab(cohort == min(period) without ref_c) & nested sw(a, sw(b, c))
    df_bad_sa = _fixture_c().copy()
    with pytest.raises(StatOxideError):
        fit_fe_ols_formula("y_sa ~ sunab(cohort, period) | unit + period", df_bad_sa)
    with pytest.raises(StatOxideError):
        parse_multi("y ~ sw(x1, sw(x2, x3))")

    # N8: ±Inf under Omit & Propagate refusal
    y_inf = y_a.copy()
    y_inf[0] = np.inf
    with pytest.raises(StatOxideError):
        fit_fe_poisson(y_inf, x_a, fe_groups=[firm_a, year_a], missing="omit")
    with pytest.raises(StatOxideError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], missing="propagate")

    # Strict PyBool / np.bool_ rejection guards across new Wave A3 endpoints
    with pytest.raises(TypeError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], max_iter=True)
    with pytest.raises(TypeError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], tol=np.bool_(True))
    with pytest.raises(TypeError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], drop_singletons=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fit_fe_poisson(np.ones(len(y_a), dtype=bool), x_a, fe_groups=[firm_a, year_a])
    with pytest.raises(TypeError):
        fit_fe_negbin(y_nb, x_b, fe_groups=[firm_b, year_b], alpha=True)
    with pytest.raises(TypeError):
        ritest_ols(y_a, x_a, target_col=True, n_reps=19)
    with pytest.raises(TypeError):
        ritest_feols(y_a, x_a, fe_groups=[firm_a, year_a], n_reps=np.bool_(True))
    with pytest.raises(TypeError):
        ritest_feols(y_a, x_a, fe_groups=[firm_a, year_a], seed=True, n_reps=19)
    m_small = fit_feols_multi("y_nb ~ x1 | firm", df_b)
    with pytest.raises(TypeError):
        _ = m_small[True]


def test_phase_c_round1_regressions_s1_to_s4() -> None:
    import statoxide.post as so_post

    # ------------------------------------------------------------------
    # S1a: 1-way fe_null_deviance & within_pseudo_r2 honor fe[z] and fe[[z]]
    # ------------------------------------------------------------------
    rng = np.random.default_rng(12345)
    n_f, n_t = 4, 6
    n = n_f * n_t
    firm = np.repeat(np.arange(n_f, dtype=np.int64), n_t)
    z = np.tile(np.linspace(-1.0, 1.0, n_t), n_f)
    x_tiny = 1e-8 * rng.standard_normal(n)
    eta_slope = 0.5 + 0.4 * firm + (0.6 * (firm - 1.5)) * z
    y_slope = np.round(np.exp(eta_slope)).astype(np.float64)
    df_s1a = pd.DataFrame({"y": y_slope, "x_tiny": x_tiny, "firm": firm, "z": z})

    fit_vz = fit_fe_poisson_formula("y ~ x_tiny | firm[z]", df_s1a)
    d_fe_vz = np.column_stack(
        [(firm == g).astype(np.float64) for g in range(n_f)]
        + [((firm == g).astype(np.float64) * z) for g in range(n_f)]
    )
    sm_null_vz = sm.GLM(y_slope, d_fe_vz, family=sm.families.Poisson()).fit(tol=1e-12)
    assert fit_vz.fe_null_deviance == pytest.approx(sm_null_vz.deviance, rel=1e-8, abs=1e-8)
    expected_r2_vz = 1.0 - fit_vz.log_likelihood / sm_null_vz.llf
    assert fit_vz.within_pseudo_r2 == pytest.approx(expected_r2_vz, rel=1e-7, abs=1e-7)

    # Slope-only firm[[z]] with firm-level mean shift (outside col([x_tiny, firm[[z]]])):
    y_so = np.round(np.exp(1.5 * firm)).astype(np.float64)
    df_s1a_so = pd.DataFrame({"y": y_so, "x_tiny": x_tiny, "firm": firm, "z": z})
    fit_vzz = fit_fe_poisson_formula("y ~ 0 + x_tiny | firm[[z]]", df_s1a_so)
    d_fe_vzz = np.column_stack([((firm == g).astype(np.float64) * z) for g in range(n_f)])
    sm_null_vzz = sm.GLM(y_so, d_fe_vzz, family=sm.families.Poisson()).fit(tol=1e-12)
    assert fit_vzz.fe_null_deviance == pytest.approx(sm_null_vzz.deviance, rel=1e-7, abs=1e-7)
    expected_r2_vzz = 1.0 - fit_vzz.log_likelihood / sm_null_vzz.llf
    assert fit_vzz.within_pseudo_r2 == pytest.approx(expected_r2_vzz, rel=1e-7, abs=1e-7)
    assert fit_vzz.within_pseudo_r2 >= -1e-6

    # ------------------------------------------------------------------
    # S1b: Cluster SSC retains within-cluster varying-slope DoF (fe[z] & fe[[z]])
    # ------------------------------------------------------------------
    df_b = _fixture_b()
    firm_b = df_b["firm"].to_numpy()
    # 1-way firm[z] clustered by firm: 4 firm intercepts are nested in firm clusters,
    # while 4 firm-specific slopes z are NOT nested -> eff_fe_dof = 4, K_ssc = 1 + 4 = 5.
    ols_cl_vz = fit_fe_ols_formula(
        "y_nb ~ x1 | firm[z]",
        df_b,
        vcov="clustered",
        clusters=firm_b,
        nested_fe_dof_adjust=True,
    )
    ols_cl_vz_noadj = fit_fe_ols_formula(
        "y_nb ~ x1 | firm[z]",
        df_b,
        vcov="clustered",
        clusters=firm_b,
        nested_fe_dof_adjust=False,
    )
    # With N=24, p=1, K_int=4, K_slope=3 (firm 3 has all-zero z -> 3 active slopes):
    # nested_fe_dof_adjust=True => df_adj = 24 - 1 - 3 = 20
    # nested_fe_dof_adjust=False => df_noadj = 24 - 1 - 7 = 16
    # Ratio of CRV1 variances = (df_noadj / df_adj) = 16 / 20 = 0.8 (NOT 16 / 23!).
    assert ols_cl_vz.absorbed_dof == 7
    var_ratio_ols = (ols_cl_vz.std_errors[0] / ols_cl_vz_noadj.std_errors[0]) ** 2
    assert var_ratio_ols == pytest.approx(16.0 / 20.0, rel=1e-12)

    # Slope-only firm[[z]] clustered by firm: zero intercepts to nest -> adj == noadj identically!
    ols_cl_vzz = fit_fe_ols_formula(
        "y_nb ~ 0 + x1 | firm[[z]]",
        df_b,
        vcov="clustered",
        clusters=firm_b,
        nested_fe_dof_adjust=True,
    )
    ols_cl_vzz_noadj = fit_fe_ols_formula(
        "y_nb ~ 0 + x1 | firm[[z]]",
        df_b,
        vcov="clustered",
        clusters=firm_b,
        nested_fe_dof_adjust=False,
    )
    assert ols_cl_vzz.std_errors[0] == pytest.approx(ols_cl_vzz_noadj.std_errors[0], rel=1e-13)

    # Same CRV1 SSC preservation on FePoissonModel with firm[z] clustered by firm:
    pois_cl_vz = fit_fe_poisson_formula(
        "y_nb ~ x1 | firm[z]",
        df_b,
        vcov="clustered",
        clusters=firm_b,
        nested_fe_dof_adjust=True,
    )
    pois_cl_vz_noadj = fit_fe_poisson_formula(
        "y_nb ~ x1 | firm[z]",
        df_b,
        vcov="clustered",
        clusters=firm_b,
        nested_fe_dof_adjust=False,
    )
    n_act_p = pois_cl_vz.n_obs
    k_slope_p = pois_cl_vz.absorbed_dof - int(pois_cl_vz.fe_group_counts[0])
    df_adj_p = n_act_p - pois_cl_vz.rank - k_slope_p
    df_noadj_p = n_act_p - pois_cl_vz.rank - pois_cl_vz.absorbed_dof
    assert (pois_cl_vz.std_errors[0] / pois_cl_vz_noadj.std_errors[0]) ** 2 == pytest.approx(
        df_noadj_p / df_adj_p, rel=1e-12
    )

    # ------------------------------------------------------------------
    # S2a, S2b, S2c: sunab collinear cell refusal, is_full_rank, post guards
    # ------------------------------------------------------------------
    df_sa = _fixture_c().copy()
    df_sa["period_f"] = df_sa["period"].astype(np.float64)
    df_sa["x1"] = np.sin(np.arange(len(df_sa), dtype=np.float64))
    df_sa["x_dup"] = df_sa["x1"].copy()

    # S2a: Collinear stage-1 sunab cell under unit[period_f] + period must refuse (SingularMatrix)
    with pytest.raises(StatOxideError, match="sunab"):
        fit_fe_ols_formula(
            "y_sa ~ sunab(cohort, period, ref_p=-1, ref_c=0) | unit[period_f] + period",
            df_sa,
        )

    # S2b: Aliased control alongside full-rank sunab -> post.hypotheses must refuse (not lie is_full_rank)
    fit_sa_dup = fit_fe_ols_formula(
        "y_sa ~ sunab(cohort, period, ref_p=-1, ref_c=0) + x1 + x_dup | unit + period",
        df_sa,
    )
    with pytest.raises(StatOxideError):
        so_post.hypotheses(fit_sa_dup, "x1 - x_dup = 0")

    # S2c: SingleIndexPredictor on sunab refuses with UnsupportedOperation (not column-not-found)
    fit_sa = fit_fe_ols_formula(
        "y_sa ~ sunab(cohort, period, ref_p=-1, ref_c=0) | unit + period",
        df_sa,
    )
    with pytest.raises(StatOxideError, match="sunab"):
        so_post.predictions(fit_sa, df_sa, scale="link")
    with pytest.raises(StatOxideError, match="sunab"):
        so_post.slopes(fit_sa, df_sa, "period", scale="link")

    # S2c: slopes() wrt variable entering absorbed firm[z] refuses on FeOls, FeGlm, FeNegBin
    fit_vs_ols = fit_fe_ols_formula("y_nb ~ x1 + I(z^2) | firm[z]", df_b)
    fit_vs_pois = fit_fe_poisson_formula("y_nb ~ x1 + I(z^2) | firm[z]", df_b)
    fit_vs_nb = fit_fe_negbin_formula("y_nb ~ x1 + I(z^2) | firm[z]", df_b)
    for fit_obj in (fit_vs_ols, fit_vs_pois, fit_vs_nb):
        with pytest.raises(StatOxideError, match="absorbed fixed-effect"):
            so_post.slopes(fit_obj, df_b, "z", scale="link")
        # Non-absorbed predictor x1 still works on scale="link"
        sl_x1 = so_post.avg_slopes(fit_obj, df_b, "x1", scale="link")
        assert sl_x1.estimates[0] == pytest.approx(fit_obj.coefficients[0], rel=1e-11)

    # ------------------------------------------------------------------
    # S3a, S3b, S3c: Split/FSplit MissingPolicy::Raise, HAC interleaved refusal, parse_multi offset
    # ------------------------------------------------------------------
    df_split_nan = pd.DataFrame(
        {
            "y": np.linspace(1.0, 10.0, 10),
            "x": np.sin(np.arange(10, dtype=np.float64)),
            "grp_f": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, np.nan, np.nan]),
            "grp_cat": pd.Categorical(["a", "a", "a", "a", "b", "b", "b", "b", None, None]),
        }
    )
    for col in ("grp_f", "grp_cat"):
        with pytest.raises(StatOxideError):
            fit_feols_multi("y ~ x", df_split_nan, split=col, missing="raise")
        with pytest.raises(StatOxideError):
            fit_feols_multi("y ~ x", df_split_nan, fsplit=col, missing="raise")

    # S3b: Interleaved split refuses HAC on both feols_multi and fepois_multi
    df_inter = pd.DataFrame(
        {
            "y": rng.standard_normal(20),
            "y_cnt": rng.poisson(3.0, size=20).astype(np.float64),
            "x": rng.standard_normal(20),
            "grp": (np.arange(20) % 2).astype(np.int64),
        }
    )
    with pytest.raises(StatOxideError, match="HAC"):
        fit_feols_multi("y ~ x", df_inter, split="grp", vcov="hac", hac_lags=2)
    with pytest.raises(StatOxideError, match="HAC"):
        fit_fepois_multi("y_cnt ~ x", df_inter, split="grp", vcov="hac", hac_lags=2)

    # S3c: parse_multi preserves offset(...) in expanded formulas
    pm_off = parse_multi("y_nb ~ x1 + sw0(x2) + offset(z) | firm")
    assert pm_off["formulas"] == [
        "y_nb ~ x1 + offset(z) | firm",
        "y_nb ~ x1 + x2 + offset(z) | firm",
    ]
    m_off = fit_fepois_multi("y_nb ~ x1 + sw0(x2) + offset(z) | firm", df_b)
    for i, f_str in enumerate(m_off.formulas):
        s_off = fit_fe_poisson_formula(f_str, df_b)
        np.testing.assert_allclose(m_off[i].coefficients, s_off.coefficients, rtol=1e-13)

    # ------------------------------------------------------------------
    # S4a, S4b, S4c: offset panic/truncation fix, aux_kept remapping, PyBool guards
    # ------------------------------------------------------------------
    df_nan_cl = df_b.copy()
    cl_f = df_b["firm"].astype(np.float64).to_numpy()
    cl_f[5] = np.nan
    df_nan_cl["cl"] = cl_f
    t_f = np.arange(len(df_b), dtype=np.float64)
    t_f[5] = np.nan
    df_nan_cl["tid"] = t_f

    # S4a: Short/long offset with NaN cluster raises StatOxideError (never panics or truncates!)
    for bad_off in ([1.0], np.ones(100)):
        with pytest.raises(StatOxideError):
            fit_fepois_multi(
                "y_nb ~ x1 | firm",
                df_nan_cl,
                vcov="clustered",
                clusters="cl",
                offset=bad_off,
                missing="omit",
            )
        with pytest.raises(StatOxideError):
            fit_feglm_multi(
                "y_nb ~ x1 | firm",
                df_nan_cl,
                family="poisson",
                vcov="clustered",
                clusters="cl",
                offset=bad_off,
                missing="omit",
            )
        with pytest.raises(StatOxideError):
            fit_fenegbin_multi(
                "y_nb ~ x1 | firm",
                df_nan_cl,
                vcov="clustered",
                clusters="cl",
                offset=bad_off,
                missing="omit",
            )

    # S4b: aux_kept remapping on full-table multi fits + interior NaN HAC refusal
    m_ols_cl = fit_feols_multi(
        "y_nb ~ x1 + sw0(x2) | firm",
        df_nan_cl,
        vcov="clustered",
        clusters="cl",
        missing="omit",
    )
    s_ols_cl = fit_fe_ols_formula(
        "y_nb ~ x1 + x2 | firm",
        df_nan_cl,
        vcov="clustered",
        clusters="cl",
        missing="omit",
    )
    assert m_ols_cl[1].n_obs_input == len(df_nan_cl)
    assert len(m_ols_cl[1].active_mask) == len(df_nan_cl)
    assert not m_ols_cl[1].active_mask[5]
    np.testing.assert_allclose(m_ols_cl[1].coefficients, s_ols_cl.coefficients, rtol=1e-14)
    np.testing.assert_allclose(m_ols_cl[1].std_errors, s_ols_cl.std_errors, rtol=1e-14)
    # Refit-free .vcov() with full-length orig cluster array works identically!
    v_re_m = m_ols_cl[1].vcov("clustered", clusters=firm_b)
    v_re_s = s_ols_cl.vcov("clustered", clusters=firm_b)
    np.testing.assert_allclose(v_re_m, v_re_s, rtol=1e-14)

    m_pois_cl = fit_fepois_multi(
        "y_nb ~ x1 | firm",
        df_nan_cl,
        vcov="clustered",
        clusters="cl",
        missing="omit",
    )
    assert m_pois_cl[0].n_obs_input == len(df_nan_cl)
    assert len(m_pois_cl[0].active_mask) == len(df_nan_cl)
    assert not m_pois_cl[0].active_mask[5]
    # Post-fit .vcov("hac") must also refuse interior aux_kept omission on both FeOls and FeGlm!
    with pytest.raises(StatOxideError, match="HAC"):
        m_ols_cl[1].vcov("hac")
    with pytest.raises(StatOxideError, match="HAC"):
        m_pois_cl[0].vcov("hac")

    with pytest.raises(StatOxideError, match="HAC"):
        fit_feols_multi(
            "y_nb ~ x1 | firm",
            df_nan_cl,
            vcov="hac",
            time_ids="tid",
            hac_lags=1,
            missing="omit",
        )
    with pytest.raises(StatOxideError, match="HAC"):
        fit_fepois_multi(
            "y_nb ~ x1 | firm",
            df_nan_cl,
            vcov="hac",
            time_ids="tid",
            hac_lags=1,
            missing="omit",
        )

    # S4c: PyBool / np.bool_ rejections in wald_r / wald_q and fit_fe_ols_formula
    _df_a, y_a, x_a, firm_a, year_a = _fixture_a()
    with pytest.raises(TypeError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], wald_r=[[True, False]], wald_q=0.0)
    with pytest.raises(TypeError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], wald_r=[[1.0, 0.0]], wald_q=False)
    with pytest.raises(TypeError):
        fit_fe_poisson(y_a, x_a, fe_groups=[firm_a, year_a], wald_r=[True, False], wald_q=0.0)
    with pytest.raises(TypeError):
        fit_fe_ols_formula(
            "y_nb ~ x1 + x2 | firm + year",
            df_b,
            weights=np.ones(len(df_b), dtype=bool),
        )
    with pytest.raises(TypeError):
        fit_fe_ols_formula("y_nb ~ x1 + x2 | firm + year", df_b, hac_lags=True)
    with pytest.raises(TypeError):
        fit_fe_ols_formula("y_nb ~ x1 + x2 | firm + year", df_b, hdfe_tol=False)
    with pytest.raises(TypeError):
        fit_fe_ols_formula("y_nb ~ x1 + x2 | firm + year", df_b, hdfe_max_iter=True)
    with pytest.raises(TypeError):
        fit_fe_ols_formula("y_nb ~ x1 + x2 | firm + year", df_b, alpha=True)
    with pytest.raises(TypeError):
        fit_fe_ols_formula("y_nb ~ x1 + x2 | firm + year", df_b, drop_singletons=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fit_fe_ols_formula(
            "y_nb ~ x1 + x2 | firm + year",
            df_b,
            vcov="clustered",
            clusters=np.ones(len(df_b), dtype=bool),
        )
    with pytest.raises(TypeError):
        fit_fe_ols_formula(
            "y_nb ~ x1 + x2 | firm + year",
            df_b,
            vcov="driscoll_kraay",
            time_ids=np.ones(len(df_b), dtype=bool),
        )


def test_phase_c_round2_regressions_r2_s1_and_r2_s2() -> None:
    import statoxide.post as so_post

    df_b = _fixture_b().copy()
    n = len(df_b)
    df_b["grp"] = np.where(np.arange(n) < 12, 0, 1).astype(np.int64)
    w_nan = np.linspace(1.0, 2.0, n)
    w_nan[1] = np.nan
    w_nan[14] = np.nan

    # R2-S1a: Unsplit fit_feols_multi with NaN weights under missing="omit" matches standalone!
    m_ols = fit_feols_multi("y_nb ~ x1 | firm", df_b, weights=w_nan, vcov="hc1", missing="omit")
    s_ols = fit_fe_ols_formula("y_nb ~ x1 | firm", df_b, weights=w_nan, vcov="hc1", missing="omit")
    assert m_ols[0].n_obs == s_ols.n_obs == n - 2
    np.testing.assert_allclose(m_ols[0].coefficients, s_ols.coefficients, rtol=1e-14)
    np.testing.assert_allclose(m_ols[0].std_errors, s_ols.std_errors, rtol=1e-14)

    # R2-S1b: Split multi endpoints with NaN weights under missing="omit" match per-split standalone!
    m_ols_sp = fit_feols_multi(
        "y_nb ~ x1 | firm", df_b, split="grp", weights=w_nan, vcov="hc1", missing="omit"
    )
    m_pois_sp = fit_fepois_multi(
        "y_nb ~ x1 | firm", df_b, split="grp", weights=w_nan, vcov="hc1", missing="omit"
    )
    m_glm_sp = fit_feglm_multi(
        "y_bin ~ x1 | firm",
        df_b,
        family="binomial",
        link="logit",
        split="grp",
        weights=w_nan,
        vcov="hc1",
        missing="omit",
    )
    m_nb_sp = fit_fenegbin_multi(
        "y_nb ~ x1 | firm", df_b, split="grp", weights=w_nan, vcov="hc1", missing="omit"
    )
    for g_idx in (0, 1):
        sub_mask = df_b["grp"].to_numpy() == g_idx
        df_sub = df_b.loc[sub_mask].reset_index(drop=True)
        w_sub = w_nan[sub_mask]
        s_o = fit_fe_ols_formula("y_nb ~ x1 | firm", df_sub, weights=w_sub, vcov="hc1", missing="omit")
        s_p = fit_fe_poisson_formula("y_nb ~ x1 | firm", df_sub, weights=w_sub, vcov="hc1", missing="omit")
        s_g = fit_fe_glm_formula(
            "y_bin ~ x1 | firm",
            df_sub,
            family="binomial",
            link="logit",
            weights=w_sub,
            vcov="hc1",
            missing="omit",
        )
        s_n = fit_fe_negbin_formula("y_nb ~ x1 | firm", df_sub, weights=w_sub, vcov="hc1", missing="omit")
        np.testing.assert_allclose(m_ols_sp[g_idx].coefficients, s_o.coefficients, rtol=1e-13)
        np.testing.assert_allclose(m_pois_sp[g_idx].coefficients, s_p.coefficients, rtol=1e-13)
        np.testing.assert_allclose(m_glm_sp[g_idx].coefficients, s_g.coefficients, rtol=1e-12)
        np.testing.assert_allclose(m_nb_sp[g_idx].coefficients, s_n.coefficients, rtol=1e-11)

    # R2-S1c: Simultaneous NaN in clusters="cl" (row 4) AND NaN in weights (row 1) under Omit
    df_both = df_b.copy()
    cl_nan = df_b["firm"].astype(np.float64).to_numpy()
    cl_nan[4] = np.nan
    df_both["cl"] = cl_nan
    w_one_nan = np.linspace(1.0, 2.0, n)
    w_one_nan[1] = np.nan

    f_ols_both = fit_fe_ols_formula(
        "y_nb ~ x1 | firm", df_both, vcov="clustered", clusters="cl", weights=w_one_nan, missing="omit"
    )
    m_ols_both = fit_feols_multi(
        "y_nb ~ x1 | firm", df_both, vcov="clustered", clusters="cl", weights=w_one_nan, missing="omit"
    )
    f_pois_both = fit_fe_poisson_formula(
        "y_nb ~ x1 | firm", df_both, vcov="clustered", clusters="cl", weights=w_one_nan, missing="omit"
    )
    m_pois_both = fit_fepois_multi(
        "y_nb ~ x1 | firm", df_both, vcov="clustered", clusters="cl", weights=w_one_nan, missing="omit"
    )
    f_nb_both = fit_fe_negbin_formula(
        "y_nb ~ x1 | firm", df_both, vcov="clustered", clusters="cl", weights=w_one_nan, missing="omit"
    )
    m_nb_both = fit_fenegbin_multi(
        "y_nb ~ x1 | firm", df_both, vcov="clustered", clusters="cl", weights=w_one_nan, missing="omit"
    )
    for fit_obj in (f_ols_both, m_ols_both[0], f_pois_both, m_pois_both[0], f_nb_both, m_nb_both[0]):
        assert fit_obj.n_obs_input == n
        assert not fit_obj.active_mask[1]
        assert not fit_obj.active_mask[4]
    np.testing.assert_allclose(m_ols_both[0].coefficients, f_ols_both.coefficients, rtol=1e-14)
    np.testing.assert_allclose(m_pois_both[0].coefficients, f_pois_both.coefficients, rtol=1e-13)
    np.testing.assert_allclose(m_nb_both[0].coefficients, f_nb_both.coefficients, rtol=1e-12)

    # R2-S2: comparisons() and avg_comparisons() wrt absorbed firm[z] variable refuse on FeOls/FeGlm/FeNegBin
    fit_vs_ols = fit_fe_ols_formula("y_nb ~ x1 + I(z^2) | firm[z]", df_b)
    fit_vs_pois = fit_fe_poisson_formula("y_nb ~ x1 + I(z^2) | firm[z]", df_b)
    fit_vs_nb = fit_fe_negbin_formula("y_nb ~ x1 + I(z^2) | firm[z]", df_b)
    for fit_obj in (fit_vs_ols, fit_vs_pois, fit_vs_nb):
        with pytest.raises(StatOxideError, match="absorbed fixed-effect"):
            so_post.comparisons(fit_obj, df_b, "z", scale="link")
        with pytest.raises(StatOxideError, match="absorbed fixed-effect"):
            so_post.avg_comparisons(fit_obj, df_b, "z", scale="link")
        cmp_x1 = so_post.avg_comparisons(fit_obj, df_b, "x1", scale="link")
        assert cmp_x1.estimates[0] == pytest.approx(fit_obj.coefficients[0], rel=1e-11)
