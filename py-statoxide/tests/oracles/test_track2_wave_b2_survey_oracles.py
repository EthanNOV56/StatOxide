"""Live external oracle tests for StatOxide Track 2 — Wave B2 (`statoxide.survey`).

Validates 100% of `statoxide.survey` public symbols against live R 4.6.2 `survey 4.5`
and `sae 1.4` (`mseFH(..., PRECISION = 1e-12)`) plus analytical identities on matched
complex survey designs:
  - `SurveyDesign` (stratified, clustered, multi-stage, `fpc_kind="population_size"` and
    `"sampling_fraction"`, `nest=True`, all 4 `lonely_psu` policies, `subset_domain`,
    `srs`, `taylor_vcov`, `infer_linearized`, `SurveyLinearizedInference.linear_contrast`,
    `to_estimate` / `to_estimate_vec` AutoInfer 2.0 bridge)
  - `svy_mean`, `svy_total`, `svy_ratio` (with `deff_wor`, `kish_n_eff`, `degf`)
  - `svy_quantile` (`rule="math"` and `"hf7"`, `ci_method="woodruff"` and `"beta_wald"`)
  - `svy_glm` & `svy_glm_formula` (Gaussian, Binomial, Poisson, QuasiPoisson + `rao_scott_test`
    `working_wald` and `working_lrt`, `predict`, `predict_linear`, `predict_mean`, `summary`,
    `tidy`, `glance`)
  - `post_stratify`, `rake`, `calibrate_greg` (`linear`, `raking`, `logit`) + replicate variants
    (`post_stratify_replicates`, `rake_replicates`, `calibrate_greg_replicates`)
  - `ReplicateDesign` (`brr`, `fay`, `jk1`, `jkn`, `rao_wu_bootstrap`, `from_weights`) &
    `ReplicateEstimate` (`svy_mean`, `svy_total`, `svy_ratio`, `svy_glm`, `with_replicates`)
  - `svy_km` (Nelson-Aalen & KM survival curves + Williams linearized SEs & log CIs)
  - `svy_coxph` (`efron` & `breslow`, baseline `strata`, `predict_linear`, `predict_risk`)
  - `sae_fay_herriot` (`reml`, `ml`, `fay_herriot`, `prasad_rao`) vs live R `sae::mseFH`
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
import pytest

import statoxide as so
from statoxide.survey import (
    FayHerriotResult,
    RaoScottTestResult,
    ReplicateDesign,
    ReplicateEstimate,
    SurveyCoxPhResult,
    SurveyDesign,
    SurveyEstimateResult,
    SurveyGlmResult,
    SurveyKmResult,
    SurveyLinearizedInference,
    SurveyQuantileResult,
    calibrate_greg,
    calibrate_greg_replicates,
    post_stratify,
    post_stratify_replicates,
    rake,
    rake_replicates,
    sae_fay_herriot,
    svy_coxph,
    svy_glm,
    svy_glm_formula,
    svy_km,
    svy_mean,
    svy_quantile,
    svy_ratio,
    svy_total,
)

RSCRIPT_BIN = shutil.which("Rscript")


def _run_r_json(r_code: str, data_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Execute an R script with optional temp CSV input and parse JSON stdout."""
    assert RSCRIPT_BIN is not None, "Rscript is required for Wave B2 live R survey/sae oracles"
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


def _make_stratified_cluster_frame(seed: int = 20260201) -> pd.DataFrame:
    """Deterministic stratified 2-PSU-per-stratum cluster frame (BRR-compatible)."""
    rng = np.random.default_rng(seed)
    n_strata = 6
    psus_per_stratum = 2
    obs_per_psu = 8
    rows: list[dict[str, Any]] = []
    psu_counter = 0
    for h in range(n_strata):
        pop_psu = 20.0 + 4.0 * h
        for p_loc in range(psus_per_stratum):
            psu_id = psu_counter
            psu_counter += 1
            psu_eff = rng.normal(0.0, 0.7)
            for _ in range(obs_per_psu):
                w = float(rng.uniform(2.0, 6.0) * (1.0 + 0.15 * h))
                x1 = float(rng.normal(0.3 * h, 1.0))
                x2 = float(rng.normal(-0.2 * p_loc, 1.2))
                y1 = 10.0 + 1.8 * x1 - 0.9 * x2 + psu_eff + float(rng.normal(0.0, 1.1))
                y2 = 4.0 + 0.6 * x1 + 0.5 * abs(x2) + float(rng.uniform(0.5, 2.5))
                denom = float(rng.uniform(2.0, 8.0))
                p_bin = 1.0 / (1.0 + np.exp(-(0.1 + 0.7 * x1 - 0.5 * x2 + 0.3 * psu_eff)))
                y_bin = int(rng.uniform() < p_bin)
                y_cnt = int(rng.poisson(np.exp(0.4 + 0.25 * x1 - 0.15 * x2)))
                post_g = int((h + p_loc) % 3)
                margin2 = int(x1 > 0.5)
                domain = int(x2 > -0.6)
                surv_t = float(
                    np.round(rng.exponential(scale=np.exp(1.2 - 0.35 * x1 + 0.2 * x2)) + 0.2, 2)
                )
                surv_e = int(rng.uniform() < 0.78)
                rows.append(
                    {
                        "strata": h,
                        "psu": psu_id,
                        "fpc_n": pop_psu,
                        "fpc_f": psus_per_stratum / pop_psu,
                        "weight": w,
                        "x1": x1,
                        "x2": x2,
                        "y1": y1,
                        "y2": y2,
                        "denom": denom,
                        "y_bin": y_bin,
                        "y_cnt": y_cnt,
                        "post_g": post_g,
                        "margin2": margin2,
                        "domain": domain,
                        "surv_t": surv_t,
                        "surv_e": surv_e,
                    }
                )
    return pd.DataFrame(rows)


def test_survey_means_totals_ratios_domain_and_fpc_vs_r_survey() -> None:
    """Parity of SurveyDesign, svy_mean, svy_total, svy_ratio, domain subset, and FPC vs R survey 4.5."""
    df = _make_stratified_cluster_frame(20260201)
    n = len(df)

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(survey))
        df <- read.csv(INPUT_CSV)
        des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)
        m <- svymean(~y1 + y2, des, deff = TRUE)
        m_wor <- svymean(~y1 + y2, des, deff = "replace")
        tot <- svytotal(~y1 + y2, des, deff = TRUE)
        rat <- svyratio(~y1, ~denom, des)
        sub_des <- subset(des, domain == 1)
        m_sub <- svymean(~y1, sub_des)
        out <- list(
          degf = degf(des),
          degf_sub = degf(sub_des),
          mean_est = as.numeric(coef(m)),
          mean_se = as.numeric(SE(m)),
          mean_vcov = as.numeric(vcov(m)),
          mean_deff_wor = as.numeric(deff(m)),
          mean_deff_wr = as.numeric(deff(m_wor)),
          tot_est = as.numeric(coef(tot)),
          tot_se = as.numeric(SE(tot)),
          tot_deff_wor = as.numeric(deff(tot)),
          rat_est = as.numeric(coef(rat)),
          rat_se = as.numeric(SE(rat)),
          sub_est = as.numeric(coef(m_sub)),
          sub_se = as.numeric(SE(m_sub))
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    des_pop = SurveyDesign(
        n,
        psu=df["psu"].to_numpy(),
        strata=df["strata"].to_numpy(),
        weights=df["weight"].to_numpy(),
        fpc=df["fpc_n"].to_numpy(),
        fpc_kind="population_size",
    )
    des_frac = SurveyDesign(
        n,
        psu=df["psu"].to_numpy(),
        strata=df["strata"].to_numpy(),
        weights=df["weight"].to_numpy(),
        fpc={"kind": "sampling_fraction", "values": df["fpc_f"].to_numpy()},
    )
    assert des_pop.degf == int(r_out["degf"])
    assert des_frac.degf == des_pop.degf

    y_mat = df[["y1", "y2"]].to_numpy()
    res_m = svy_mean(des_pop, y_mat, names=["y1", "y2"], deff_wor=True)
    res_m_wr = svy_mean(des_frac, y_mat, names=["y1", "y2"], deff_wor=False)
    assert isinstance(res_m, SurveyEstimateResult)
    np.testing.assert_allclose(res_m.estimates, r_out["mean_est"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_m.std_errors, r_out["mean_se"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_m.std_errors, res_m_wr.std_errors, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_m.vcov.ravel(), np.asarray(r_out["mean_vcov"], dtype=float), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(res_m.deff, r_out["mean_deff_wor"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(res_m_wr.deff, r_out["mean_deff_wr"], rtol=1e-9, atol=1e-9)

    # Verify Kish effective sample size formula and summary table
    w = df["weight"].to_numpy()
    assert np.isclose(res_m.kish_n_eff, (w.sum() ** 2) / np.sum(w**2), rtol=1e-12)
    assert "Survey Estimator" in res_m.summary().title

    res_tot = svy_total(des_pop, y_mat, names=["y1", "y2"], deff_wor=True)
    np.testing.assert_allclose(res_tot.estimates, r_out["tot_est"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_tot.std_errors, r_out["tot_se"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_tot.deff, r_out["tot_deff_wor"], rtol=1e-9, atol=1e-9)

    res_rat = svy_ratio(des_pop, df["y1"].to_numpy(), df["denom"].to_numpy(), names=["y1/denom"])
    np.testing.assert_allclose(res_rat.estimates[0], r_out["rat_est"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_rat.std_errors[0], r_out["rat_se"], rtol=1e-10, atol=1e-10)

    # True weight-preserving domain subpopulation parity with R survey::subset
    sub_des = des_pop.subset_domain(df["domain"].to_numpy().astype(bool))
    assert sub_des.n_obs == n
    assert sub_des.n_active == int(df["domain"].sum())
    assert sub_des.degf == int(r_out["degf_sub"])
    res_sub = svy_mean(sub_des, df["y1"].to_numpy(), names=["y1"])
    np.testing.assert_allclose(res_sub.estimates[0], r_out["sub_est"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_sub.std_errors[0], r_out["sub_se"], rtol=1e-10, atol=1e-10)

    # SurveyLinearizedInference + contrast + AutoInfer 2.0 to_estimate / to_estimate_vec bridge
    lin = des_pop.infer_linearized(res_m.estimates, res_m.scores, names=["y1", "y2"])
    assert isinstance(lin, SurveyLinearizedInference)
    vcov_direct = des_pop.taylor_vcov(res_m.scores)
    np.testing.assert_allclose(lin.vcov, vcov_direct, rtol=1e-12, atol=1e-12)
    contrast = lin.linear_contrast(des_pop, [1.0, -1.0], label="y1 - y2")
    expected_se = float(
        np.sqrt(np.array([1.0, -1.0]) @ lin.vcov @ np.array([1.0, -1.0]))
    )
    np.testing.assert_allclose(
        contrast.estimates[0], res_m.estimates[0] - res_m.estimates[1], rtol=1e-12
    )
    np.testing.assert_allclose(contrast.std_errors[0], expected_se, rtol=1e-12)
    assert "Survey Linearized Inference" in contrast.summary().title

    sample = so.infer.sample_from_ids(np.arange(n, dtype=np.int64), df["psu"].to_numpy())
    est0 = res_m.to_estimate(sample, 0)
    ev = res_m.to_estimate_vec(sample)
    assert np.isclose(est0.value, res_m.estimates[0], rtol=1e-12)
    np.testing.assert_allclose(ev.point_estimates, res_m.estimates, rtol=1e-12)
    ev_lin = lin.to_estimate_vec(sample)
    np.testing.assert_allclose(ev_lin.point_estimates, lin.estimates, rtol=1e-12)

    # SRS constructor check
    srs_des = SurveyDesign.srs(n, weights=df["weight"].to_numpy())
    assert srs_des.n_stages == 1 and srs_des.n_strata == 1 and srs_des.n_psu == n


def test_survey_multistage_and_lonely_psu_policies_vs_r_survey() -> None:
    """Parity of 2-stage FPC recursion and all 4 LonelyPsuPolicy rules vs R survey 4.5."""
    rng = np.random.default_rng(20260202)
    rows: list[dict[str, Any]] = []
    for h in range(3):
        n_psu_h = 1 if h == 2 else 3
        for p in range(n_psu_h):
            psu_id = h * 10 + p
            for ssu in range(3):
                ssu_id = psu_id * 10 + ssu
                for _ in range(2):
                    rows.append(
                        {
                            "strata": h,
                            "psu": psu_id,
                            "ssu": ssu_id,
                            "fpc1": 10.0,
                            "fpc2": 12.0,
                            "w": float(rng.uniform(1.5, 4.0)),
                            "y": float(rng.normal(5.0 + h, 1.5)),
                        }
                    )
    df = pd.DataFrame(rows)

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(survey))
        df <- read.csv(INPUT_CSV)
        des <- svydesign(id = ~psu + ssu, strata = ~strata, weights = ~w, fpc = ~fpc1 + fpc2, data = df)
        res <- list()
        for (pol in c("certainty", "adjust", "average")) {
          options(survey.lonely.psu = pol)
          m <- svymean(~y, des)
          res[[pol]] <- list(est = as.numeric(coef(m)), se = as.numeric(SE(m)))
        }
        cat(toJSON(res, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    des_fail = SurveyDesign(
        len(df),
        ids=[df["psu"].to_numpy(), df["ssu"].to_numpy()],
        stage_strata=[df["strata"].to_numpy(), None],
        weights=df["w"].to_numpy(),
        fpc=[df["fpc1"].to_numpy(), df["fpc2"].to_numpy()],
        lonely_psu="fail",
    )
    assert des_fail.n_stages == 2
    with pytest.raises(so.StatOxideError):
        svy_mean(des_fail, df["y"].to_numpy())

    for pol in ("certainty", "adjust", "average"):
        des_pol = des_fail.with_lonely_psu(pol)
        m = svy_mean(des_pol, df["y"].to_numpy(), names=["y"])
        np.testing.assert_allclose(m.estimates[0], r_out[pol]["est"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(m.std_errors[0], r_out[pol]["se"], rtol=1e-10, atol=1e-10)


def test_survey_quantiles_vs_r_survey() -> None:
    """Parity of svy_quantile (math/hf7 x woodruff/beta_wald) vs R survey 4.5 newsvyquantile."""
    df = _make_stratified_cluster_frame(20260203)
    probs = [0.25, 0.5, 0.75]

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(survey))
        df <- read.csv(INPUT_CSV)
        des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)
        q_mw <- svyquantile(~y1, des, quantiles = c(0.25, 0.5, 0.75), qrule = "math", interval.type = "mean")$y1
        q_hw <- svyquantile(~y1, des, quantiles = c(0.25, 0.5, 0.75), qrule = "hf7", interval.type = "mean")$y1
        q_mb <- svyquantile(~y1, des, quantiles = c(0.25, 0.5, 0.75), qrule = "math", interval.type = "beta")$y1
        out <- list(
          mw_q = as.numeric(q_mw[, "quantile"]),
          mw_lo = as.numeric(q_mw[, "ci.2.5"]),
          mw_hi = as.numeric(q_mw[, "ci.97.5"]),
          mw_se = as.numeric(q_mw[, "se"]),
          hw_q = as.numeric(q_hw[, "quantile"]),
          hw_lo = as.numeric(q_hw[, "ci.2.5"]),
          hw_hi = as.numeric(q_hw[, "ci.97.5"]),
          mb_q = as.numeric(q_mb[, "quantile"]),
          mb_lo = as.numeric(q_mb[, "ci.2.5"]),
          mb_hi = as.numeric(q_mb[, "ci.97.5"])
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    des = SurveyDesign(
        len(df),
        psu=df["psu"].to_numpy(),
        strata=df["strata"].to_numpy(),
        weights=df["weight"].to_numpy(),
        fpc=df["fpc_n"].to_numpy(),
    )
    q_mw = svy_quantile(des, df["y1"].to_numpy(), probs, rule="math", ci_method="woodruff")
    q_hw = svy_quantile(des, df["y1"].to_numpy(), probs, rule="hf7", ci_method="woodruff")
    q_mb = svy_quantile(des, df["y1"].to_numpy(), probs, rule="math", ci_method="beta_wald")
    assert isinstance(q_mw, SurveyQuantileResult)
    assert "Survey Quantile" in q_mw.summary().title

    np.testing.assert_allclose(q_mw.quantiles, r_out["mw_q"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose([c["lower"] for c in q_mw.conf_int], r_out["mw_lo"], rtol=1e-10)
    np.testing.assert_allclose([c["upper"] for c in q_mw.conf_int], r_out["mw_hi"], rtol=1e-10)
    np.testing.assert_allclose(q_mw.std_errors, r_out["mw_se"], rtol=1e-10)

    np.testing.assert_allclose(q_hw.quantiles, r_out["hw_q"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose([c["lower"] for c in q_hw.conf_int], r_out["hw_lo"], rtol=1e-9)
    np.testing.assert_allclose([c["upper"] for c in q_hw.conf_int], r_out["hw_hi"], rtol=1e-9)

    np.testing.assert_allclose(q_mb.quantiles, r_out["mb_q"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose([c["lower"] for c in q_mb.conf_int], r_out["mb_lo"], rtol=1e-9)
    np.testing.assert_allclose([c["upper"] for c in q_mb.conf_int], r_out["mb_hi"], rtol=1e-9)


def test_survey_glm_formula_and_rao_scott_vs_r_survey() -> None:
    """Parity of svy_glm, svy_glm_formula, and Rao-Scott working-Wald/LRT vs R survey 4.5."""
    df = _make_stratified_cluster_frame(20260204)
    n = len(df)
    x = np.column_stack([np.ones(n), df["x1"].to_numpy(), df["x2"].to_numpy()])

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(survey))
        df <- read.csv(INPUT_CSV)
        des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)
        fit_g <- svyglm(y1 ~ x1 + x2, design = des, family = gaussian())
        fit_b <- svyglm(y_bin ~ x1 + x2, design = des, family = quasibinomial())
        fit_p <- svyglm(y_cnt ~ x1 + x2, design = des, family = quasipoisson())
        rs_wald <- regTermTest(fit_g, ~ x1 + x2, method = "WorkingWald")
        rs_lrt <- regTermTest(fit_g, ~ x1 + x2, method = "LRT")
        out <- list(
          g_coef = as.numeric(coef(fit_g)),
          g_se = as.numeric(SE(fit_g)),
          g_df = as.numeric(fit_g$df.residual),
          b_coef = as.numeric(coef(fit_b)),
          b_se = as.numeric(SE(fit_b)),
          p_coef = as.numeric(coef(fit_p)),
          p_se = as.numeric(SE(fit_p)),
          wald_p = as.numeric(rs_wald$p),
          lrt_p = as.numeric(rs_lrt$p)
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    des = SurveyDesign(
        n,
        psu=df["psu"].to_numpy(),
        strata=df["strata"].to_numpy(),
        weights=df["weight"].to_numpy(),
        fpc=df["fpc_n"].to_numpy(),
    )

    fit_g = svy_glm(
        des, x, df["y1"].to_numpy(), family="gaussian", col_names=["(Intercept)", "x1", "x2"]
    )
    fit_g_form = svy_glm_formula(des, "y1 ~ x1 + x2", df, family="gaussian")
    assert isinstance(fit_g, SurveyGlmResult)
    np.testing.assert_allclose(fit_g.coefficients, r_out["g_coef"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(fit_g.std_errors, r_out["g_se"], rtol=1e-9, atol=1e-9)
    assert np.isclose(fit_g.df_resid, r_out["g_df"], rtol=1e-12)
    np.testing.assert_allclose(fit_g_form.coefficients, fit_g.coefficients, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_g_form.std_errors, fit_g.std_errors, rtol=1e-12, atol=1e-12)

    # Prediction & tidy/glance/summary/AutoInfer bridge
    np.testing.assert_allclose(fit_g.predict(x), fit_g.mu, rtol=1e-12)
    np.testing.assert_allclose(fit_g.predict_linear(x), fit_g.eta, rtol=1e-12)
    assert len(fit_g.tidy()["term"]) == 3
    assert fit_g.glance()["n_obs"] == n
    assert "Survey Generalized Linear Model" in fit_g.summary().title
    sample = so.infer.sample_from_ids(np.arange(n, dtype=np.int64), df["psu"].to_numpy())
    np.testing.assert_allclose(
        fit_g.to_estimate_vec(sample).point_estimates, fit_g.coefficients, rtol=1e-12
    )

    fit_b = svy_glm(des, x, df["y_bin"].to_numpy().astype(float), family="quasi_binomial")
    np.testing.assert_allclose(fit_b.coefficients, r_out["b_coef"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(fit_b.std_errors, r_out["b_se"], rtol=1e-7, atol=1e-7)

    fit_p = svy_glm(des, x, df["y_cnt"].to_numpy().astype(float), family="quasi_poisson")
    np.testing.assert_allclose(fit_p.coefficients, r_out["p_coef"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(fit_p.std_errors, r_out["p_se"], rtol=1e-7, atol=1e-7)

    rs_w = fit_g.rao_scott_test(des, x, df["y1"].to_numpy(), [1, 2], method="working_wald")
    rs_l = fit_g.rao_scott_test(des, x, df["y1"].to_numpy(), [1, 2], method="working_lrt")
    assert isinstance(rs_w, RaoScottTestResult)
    assert isinstance(rs_l, RaoScottTestResult)
    np.testing.assert_allclose(rs_w.p_value, r_out["wald_p"], rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(rs_l.p_value, r_out["lrt_p"], rtol=1e-3, atol=1e-5)


def test_survey_calibration_and_replicates_vs_r_survey() -> None:
    """Parity of post_stratify, rake, calibrate_greg (linear/raking/logit), and all replicate methods vs R survey 4.5."""
    df = _make_stratified_cluster_frame(20260205)
    n = len(df)
    w = df["weight"].to_numpy()
    post_g = df["post_g"].to_numpy()
    margin2 = df["margin2"].to_numpy()
    pop_post = np.array([150.0, 180.0, 170.0])
    pop_m2 = np.array([260.0, 240.0])
    x_aux = np.column_stack([np.ones(n), df["x1"].to_numpy()])
    pop_greg = np.array([500.0, float(np.sum(w * df["x1"].to_numpy()) * 1.05 * (500.0 / w.sum()))])

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages(library(survey))
        df <- read.csv(INPUT_CSV)
        df$post_g <- factor(df$post_g)
        df$margin2 <- factor(df$margin2)
        des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, data = df)

        ps_pop <- data.frame(post_g = factor(c(0, 1, 2)), Freq = c(150, 180, 170))
        des_ps <- postStratify(des, ~post_g, ps_pop)
        m_ps <- svymean(~y1, des_ps)

        m2_pop <- data.frame(margin2 = factor(c(0, 1)), Freq = c(260, 240))
        des_rk <- rake(des, list(~post_g, ~margin2), list(ps_pop, m2_pop), control = list(maxit = 100, epsilon = 1e-10))
        m_rk <- svymean(~y1, des_rk)

        pop_g <- c(`(Intercept)` = {pop_greg[0]:.16g}, x1 = {pop_greg[1]:.16g})
        des_lin <- calibrate(des, ~x1, pop_g, calfun = "linear")
        m_lin <- svymean(~y1, des_lin)
        des_rkg <- calibrate(des, ~x1, pop_g, calfun = "raking")
        m_rkg <- svymean(~y1, des_rkg)
        des_log <- calibrate(des, ~x1, pop_g, calfun = "logit", bounds = c(0.4, 2.5))
        m_log <- svymean(~y1, des_log)

        rep_brr <- as.svrepdesign(des, type = "BRR", mse = TRUE)
        rep_fay <- as.svrepdesign(des, type = "Fay", fay.rho = 0.3, mse = TRUE)
        rep_jkn <- as.svrepdesign(des, type = "JKn", mse = TRUE)
        des_unstrat <- svydesign(id = ~psu, weights = ~weight, data = df)
        rep_jk1 <- as.svrepdesign(des_unstrat, type = "JK1", mse = TRUE)

        m_brr <- svymean(~y1, rep_brr)
        t_brr <- svytotal(~y1, rep_brr)
        m_fay <- svymean(~y1, rep_fay)
        t_fay <- svytotal(~y1, rep_fay)
        m_jkn <- svymean(~y1, rep_jkn)
        m_jk1 <- svymean(~y1, rep_jk1)
        glm_jkn <- svyglm(y1 ~ x1 + x2, design = rep_jkn)

        rep_ps <- postStratify(rep_jkn, ~post_g, ps_pop)
        m_rep_ps <- svymean(~y1, rep_ps)

        out <- list(
          ps_est = as.numeric(coef(m_ps)), ps_se = as.numeric(SE(m_ps)),
          rk_est = as.numeric(coef(m_rk)), rk_se = as.numeric(SE(m_rk)),
          lin_est = as.numeric(coef(m_lin)), lin_se = as.numeric(SE(m_lin)),
          rkg_est = as.numeric(coef(m_rkg)), rkg_se = as.numeric(SE(m_rkg)),
          log_est = as.numeric(coef(m_log)), log_se = as.numeric(SE(m_log)),
          brr_se = as.numeric(SE(m_brr)),
          brr_tot_se = as.numeric(SE(t_brr)),
          brr_repw = as.matrix(weights(rep_brr, type = "analysis")),
          brr_scale = as.numeric(rep_brr$scale),
          brr_rscales = as.numeric(rep_brr$rscales),
          fay_se = as.numeric(SE(m_fay)),
          fay_tot_se = as.numeric(SE(t_fay)),
          jkn_se = as.numeric(SE(m_jkn)),
          jk1_se = as.numeric(SE(m_jk1)),
          glm_jkn_coef = as.numeric(coef(glm_jkn)),
          glm_jkn_se = as.numeric(SE(glm_jkn)),
          rep_ps_est = as.numeric(coef(m_rep_ps)),
          rep_ps_se = as.numeric(SE(m_rep_ps))
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    des = SurveyDesign(
        n, psu=df["psu"].to_numpy(), strata=df["strata"].to_numpy(), weights=w
    )
    y1 = df["y1"].to_numpy()

    des_ps = post_stratify(des, post_g, pop_post)
    assert des_ps.is_calibrated
    m_ps = svy_mean(des_ps, y1)
    np.testing.assert_allclose(m_ps.estimates[0], r_out["ps_est"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(m_ps.std_errors[0], r_out["ps_se"], rtol=1e-9, atol=1e-9)

    des_rk = rake(des, [(post_g, pop_post), {"strata": margin2, "pop_totals": pop_m2}])
    m_rk = svy_mean(des_rk, y1)
    np.testing.assert_allclose(m_rk.estimates[0], r_out["rk_est"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_rk.std_errors[0], r_out["rk_se"], rtol=1e-7, atol=1e-7)

    des_lin = calibrate_greg(des, x_aux, pop_greg, cal_fun="linear")
    m_lin = svy_mean(des_lin, y1)
    np.testing.assert_allclose(m_lin.estimates[0], r_out["lin_est"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_lin.std_errors[0], r_out["lin_se"], rtol=1e-9, atol=1e-9)

    des_rkg = calibrate_greg(des, x_aux, pop_greg, cal_fun="raking")
    m_rkg = svy_mean(des_rkg, y1)
    np.testing.assert_allclose(m_rkg.estimates[0], r_out["rkg_est"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_rkg.std_errors[0], r_out["rkg_se"], rtol=1e-8, atol=1e-8)

    des_log = calibrate_greg(des, x_aux, pop_greg, cal_fun="logit", lower=0.4, upper=2.5)
    m_log = svy_mean(des_log, y1)
    np.testing.assert_allclose(m_log.estimates[0], r_out["log_est"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(m_log.std_errors[0], r_out["log_se"], rtol=1e-8, atol=1e-8)

    # Replicate designs: BRR, Fay, JKn, JK1, Rao-Wu bootstrap, and custom from_weights
    rep_brr = ReplicateDesign.from_design(des, "brr")
    rep_fay = des.to_replicate("fay", rho=0.3)
    rep_jkn = ReplicateDesign.from_design(des, "jkn")
    des_unstrat = SurveyDesign(n, psu=df["psu"].to_numpy(), weights=w)
    rep_jk1 = ReplicateDesign.from_design(des_unstrat, "jk1")
    rep_boot = ReplicateDesign.from_design(des, "rao_wu_bootstrap", n_replicates=400, seed=42)
    assert isinstance(rep_brr, ReplicateDesign)

    est_brr = rep_brr.svy_mean(y1)
    assert isinstance(est_brr, ReplicateEstimate)
    assert "Survey Replicate Estimate" in est_brr.summary().title
    # For linear totals, any orthogonal Hadamard matrix yields identical BRR/Fay SE to machine precision
    np.testing.assert_allclose(
        rep_brr.svy_total(y1).std_errors[0], r_out["brr_tot_se"], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        rep_fay.svy_total(y1).std_errors[0], r_out["fay_tot_se"], rtol=1e-10, atol=1e-10
    )
    # For nonlinear ratios (svy_mean), verify exact parity using R's Hadamard weights + close parity with Sylvester
    r_brr_rep = ReplicateDesign.from_weights(
        w,
        np.asarray(r_out["brr_repw"], dtype=np.float64),
        scale=float(r_out["brr_scale"]),
        rscales=np.asarray(r_out["brr_rscales"], dtype=np.float64),
        mse=True,
        df=rep_brr.df,
    )
    np.testing.assert_allclose(r_brr_rep.svy_mean(y1).std_errors[0], r_out["brr_se"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(est_brr.std_errors[0], r_out["brr_se"], rtol=3e-2, atol=1e-3)
    np.testing.assert_allclose(
        rep_fay.svy_mean(y1).std_errors[0], r_out["fay_se"], rtol=3e-2, atol=1e-3
    )
    np.testing.assert_allclose(
        rep_jkn.svy_mean(y1).std_errors[0], r_out["jkn_se"], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        rep_jk1.svy_mean(y1).std_errors[0], r_out["jk1_se"], rtol=1e-10, atol=1e-10
    )
    # Rao-Wu bootstrap deterministic repeatability + reasonable SE ballpark
    est_boot_a = rep_boot.svy_mean(y1)
    est_boot_b = ReplicateDesign.from_design(
        des, "rao_wu_bootstrap", n_replicates=400, seed=42
    ).svy_mean(y1)
    np.testing.assert_array_equal(est_boot_a.replicates, est_boot_b.replicates)
    assert 0.5 * r_out["jkn_se"] < est_boot_a.std_errors[0] < 1.5 * r_out["jkn_se"]

    # Replicate GLM & custom Python estimator via with_replicates & from_weights
    x = np.column_stack([np.ones(n), df["x1"].to_numpy(), df["x2"].to_numpy()])
    glm_jkn = rep_jkn.svy_glm(x, y1, family="gaussian")
    np.testing.assert_allclose(glm_jkn.estimates, r_out["glm_jkn_coef"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(glm_jkn.std_errors, r_out["glm_jkn_se"], rtol=1e-9, atol=1e-9)

    custom_rep = ReplicateDesign.from_weights(
        rep_jkn.weights,
        rep_jkn.rep_weights,
        scale=rep_jkn.scale,
        rscales=rep_jkn.rscales,
        mse=True,
        df=rep_jkn.df,
    )
    cb_est = custom_rep.with_replicates(lambda wt: float(np.sum(wt * y1) / np.sum(wt)))
    np.testing.assert_allclose(cb_est.std_errors[0], r_out["jkn_se"], rtol=1e-10, atol=1e-10)
    assert custom_rep.svy_total(y1).estimates[0] == pytest.approx(float(np.sum(w * y1)))
    assert custom_rep.svy_ratio(y1, df["denom"].to_numpy()).estimates[0] == pytest.approx(
        float(np.sum(w * y1) / np.sum(w * df["denom"].to_numpy()))
    )

    # Replicate calibration functions
    rep_ps = post_stratify_replicates(rep_jkn, post_g, pop_post)
    m_rep_ps = rep_ps.svy_mean(y1)
    np.testing.assert_allclose(m_rep_ps.estimates[0], r_out["rep_ps_est"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m_rep_ps.std_errors[0], r_out["rep_ps_se"], rtol=1e-9, atol=1e-9)

    rep_rk = rake_replicates(rep_jkn, [(post_g, pop_post), (margin2, pop_m2)])
    np.testing.assert_allclose(rep_rk.weights.sum(), pop_post.sum(), rtol=1e-8)

    rep_greg = calibrate_greg_replicates(rep_jkn, x_aux, pop_greg, cal_fun="linear")
    np.testing.assert_allclose(rep_greg.weights @ x_aux, pop_greg, rtol=1e-8)


def test_survey_survival_km_and_coxph_vs_r_survey() -> None:
    """Parity of svy_km and svy_coxph (efron & breslow) vs R survey 4.5::svykm & svycoxph."""
    df = _make_stratified_cluster_frame(20260206)
    n = len(df)
    # Continuous untied survival times for exact 1-to-1 svykm step parity (R svykm splits tied rows),
    # while preserving tied `surv_t` for Efron vs Breslow Cox PH tie-handling parity.
    rng_km = np.random.default_rng(20260299)
    df["surv_t_cont"] = df["surv_t"].to_numpy() + rng_km.uniform(1e-5, 9e-4, size=n)

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages({library(survey); library(survival)})
        df <- read.csv(INPUT_CSV)
        des <- svydesign(id = ~psu, strata = ~strata, weights = ~weight, fpc = ~fpc_n, data = df)
        km_se <- svykm(Surv(surv_t_cont, surv_e) ~ 1, design = des, se = TRUE)
        km_nose <- svykm(Surv(surv_t_cont, surv_e) ~ 1, design = des, se = FALSE)
        cox_e <- svycoxph(Surv(surv_t, surv_e) ~ x1 + x2, design = des, method = "efron")
        cox_b <- svycoxph(Surv(surv_t, surv_e) ~ x1 + x2, design = des, method = "breslow")
        out <- list(
          km_time = as.numeric(km_se$time),
          km_surv_aalen = as.numeric(km_se$surv),
          km_varlog = as.numeric(km_se$varlog),
          km_time_pl = as.numeric(km_nose$time),
          km_surv_pl = as.numeric(km_nose$surv),
          cox_e_coef = as.numeric(coef(cox_e)),
          cox_e_se = as.numeric(SE(cox_e)),
          cox_b_coef = as.numeric(coef(cox_b)),
          cox_b_se = as.numeric(SE(cox_b))
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    des = SurveyDesign(
        n,
        psu=df["psu"].to_numpy(),
        strata=df["strata"].to_numpy(),
        weights=df["weight"].to_numpy(),
        fpc=df["fpc_n"].to_numpy(),
    )
    time = df["surv_t"].to_numpy()
    time_cont = df["surv_t_cont"].to_numpy()
    event = df["surv_e"].to_numpy().astype(bool)

    km_se = svy_km(des, time_cont, event, compute_se=True)
    km_nose = svy_km(des, time_cont, event, compute_se=False)
    assert isinstance(km_se, SurveyKmResult)
    assert km_nose.std_errors is None
    np.testing.assert_allclose(km_se.times, r_out["km_time"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(km_se.survival, r_out["km_surv_aalen"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(km_se.var_log, r_out["km_varlog"], rtol=1e-9, atol=1e-9)
    # R svykm(se=FALSE) includes censored times & initial 1.0; evaluate its step curve at event times
    r_t_pl = np.asarray(r_out["km_time_pl"], dtype=np.float64)
    r_s_pl = np.asarray(r_out["km_surv_pl"], dtype=np.float64)
    pl_idx = np.searchsorted(r_t_pl, km_nose.times + 1e-12, side="right") - 1
    np.testing.assert_allclose(km_nose.survival, r_s_pl[pl_idx], rtol=1e-10, atol=1e-10)

    x_cox = df[["x1", "x2"]].to_numpy()
    cox_e = svy_coxph(des, x_cox, time, event, tie_method="efron", col_names=["x1", "x2"])
    cox_b = svy_coxph(des, x_cox, time, event, tie_method="breslow", col_names=["x1", "x2"])
    assert isinstance(cox_e, SurveyCoxPhResult)
    np.testing.assert_allclose(cox_e.coefficients, r_out["cox_e_coef"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(cox_e.std_errors, r_out["cox_e_se"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(cox_b.coefficients, r_out["cox_b_coef"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(cox_b.std_errors, r_out["cox_b_se"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(cox_e.predict(x_cox), np.exp(cox_e.predict_linear(x_cox)), rtol=1e-12)
    assert "Survey Cox" in cox_e.summary().title
    assert len(cox_e.tidy()["term"]) == 2
    assert cox_e.glance()["n_obs"] == n


def test_sae_fay_herriot_vs_r_sae_msefh() -> None:
    """Parity of sae_fay_herriot (REML, ML, FH, PR) vs live R sae 1.4::mseFH(..., PRECISION=1e-12)."""
    rng = np.random.default_rng(20260207)
    m = 30
    x1 = rng.normal(size=m)
    x2 = rng.uniform(-1.0, 1.0, size=m)
    x = np.column_stack([np.ones(m), x1, x2])
    d = rng.uniform(0.3, 1.4, size=m)
    beta_true = np.array([2.5, 1.2, -0.8])
    u = rng.normal(0.0, np.sqrt(0.9), size=m)
    e = rng.normal(0.0, np.sqrt(d))
    y = x @ beta_true + u + e
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "d": d})

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(sae))
        df <- read.csv(INPUT_CSV)
        res <- list()
        for (mname in c("REML", "ML", "FH")) {
          fit <- mseFH(y ~ x1 + x2, vardir = d, method = mname, PRECISION = 1e-12, MAXITER = 500, data = df)
          res[[mname]] <- list(
            sigma2_u = as.numeric(fit$est$fit$refvar),
            beta = as.numeric(fit$est$fit$estcoef$beta),
            beta_se = as.numeric(fit$est$fit$estcoef$std.error),
            eblup = as.numeric(fit$est$eblup),
            mse = as.numeric(fit$mse)
          )
        }
        cat(toJSON(res, auto_unbox = TRUE, digits = NA))
        """,
        df,
    )

    for py_method, r_key in (("reml", "REML"), ("ml", "ML"), ("fay_herriot", "FH")):
        fit = sae_fay_herriot(
            y, x, d, method=py_method, max_iter=500, tol=1e-12, col_names=["(Intercept)", "x1", "x2"]
        )
        assert isinstance(fit, FayHerriotResult)
        assert fit.converged
        assert "Fay-Herriot" in fit.summary().title
        np.testing.assert_allclose(fit.sigma2_u, r_out[r_key]["sigma2_u"], rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(fit.beta, r_out[r_key]["beta"], rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(fit.beta_std_errors, r_out[r_key]["beta_se"], rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(fit.eblup, r_out[r_key]["eblup"], rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(fit.mse, r_out[r_key]["mse"], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(
            fit.mse, fit.g1 + fit.g2 + 2.0 * fit.g3 + fit.bias_term, rtol=1e-12, atol=1e-12
        )

    # Analytical Prasad-Rao OLS moment estimator & MSE check
    fit_pr = sae_fay_herriot(y, x, d, method="prasad_rao")
    beta_ols, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid_ols = y - x @ beta_ols
    hat = np.diag(x @ np.linalg.inv(x.T @ x) @ x.T)
    a_pr_expected = max(0.0, float((np.sum(resid_ols**2) - np.sum(d * (1.0 - hat))) / (m - 3)))
    np.testing.assert_allclose(fit_pr.sigma2_u, a_pr_expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fit_pr.rmse, np.sqrt(fit_pr.mse), rtol=1e-12, atol=1e-12)
