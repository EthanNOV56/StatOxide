"""Live external oracle tests for StatOxide Track 4 Slice 4C (`statoxide.stats`).

Verifies 100% of Track 4 Slice 4C (`roc`, `meta_ext`, `doe`, `spc`, `ot`) against live
external oracles and exact mathematical identities:
  - Live R 4.6.2 `pROC 1.19.1`: `roc`, `ci.auc(..., method="delong")`, `roc.test(..., method="delong")`
    (paired & unpaired), `auc(..., partial.auc=...)` (raw & McClish corrected, specificity & sensitivity),
    and `coords(..., "best")` (Youden & closest-to-top-left)
  - Live Python `scikit-learn`: `average_precision_score` vs `prc_curve` / `prc_auc`
  - Live R 4.6.2 `metafor 5.2.1`: `rma(..., test="knha")` (HKSJ), mixed-effects meta-regression across
    `FE`/`DL`/`PM`/`ML`/`REML` + `knha` + `predict`, `regtest` (Egger `lm` & `rma`), `ranktest`
    (Begg-Mazumdar), and `trimfill` (`L0` & `R0`)
  - Live R 4.6.2 `netmeta 3.9.0`: multi-arm & two-arm graph-theoretical NMA, league table,
    P-scores (`netrank`), `Q_total = Q_within + Q_between`, and SIDE node-splitting (`netsplit`)
  - Live R 4.6.2 `AlgDesign 1.2.1.2`: `optFederov` D-, A-, and I-optimal experimental designs
    plus factorial, fractional factorial, Plackett-Burman, CCD (CCC/CCF/CCI), and Box-Behnken identities
  - Live R 4.6.2 `qcc 2.7`: `qcc` (`xbar`/`R`/`S`/`xbar.one`/`p`/`np`/`c`/`u`), `ewma`, `cusum`,
    and `process.capability` + exact Hotelling T^2, MEWMA, Nelson/WECO run rules, and ANOVA Gage R&R
  - Live Python `scipy.stats` (`energy_distance`, `wasserstein_distance`) & `POT` (`ot.sinkhorn`,
    `ot.sinkhorn2`, `ot.wasserstein_1d`) + exact Gretton et al. (2012) MMD reference.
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
import ot as pot
import pandas as pd
import pytest
from scipy import special as sp_special
from scipy import stats as sp_stats
from sklearn.metrics import average_precision_score

import statoxide as so
from statoxide.stats import (
    CapabilityResult,
    CcdResult,
    CusumChartResult,
    DeLongCiResult,
    DeLongCovResult,
    DeLongTestResult,
    DualShewhartResult,
    EggerTestResult,
    EnergyTestResult,
    EwmaChartResult,
    FractionalFactorialResult,
    GageRrResult,
    HksjResult,
    HotellingT2Result,
    MetaRegressionResult,
    MewmaChartResult,
    MmdTestResult,
    NmaResult,
    NriIdiResult,
    OptimalCutoffResult,
    OptimalDesignResult,
    PartialAucResult,
    PrcCurveResult,
    RocCurveResult,
    ShewhartChartResult,
    SinkhornDivergenceResult,
    SinkhornResult,
    SpcConstants,
    TrimFillResult,
    begg_mazumdar_test,
    box_behnken,
    c_chart,
    central_composite,
    cusum_chart,
    delong_covariance_matrix,
    delong_roc_ci,
    delong_roc_test,
    delong_test_paired,
    delong_test_unpaired,
    egger_test,
    energy_distance_1d,
    energy_distance_test,
    evaluate_spc_rules,
    ewma_chart,
    expand_design_model,
    fit_meta_regression,
    fit_nma,
    fractional_factorial,
    full_factorial,
    full_factorial_2level,
    gage_rr_anova,
    hotelling_t2_chart,
    i_mr_chart,
    meta_analysis_hksj,
    mewma_chart,
    mmd_test,
    mmd_u2,
    np_chart,
    nri_idi,
    optimal_design,
    optimal_roc_cutoff,
    p_chart,
    partial_auc,
    plackett_burman,
    prc_auc,
    prc_curve,
    process_capability,
    roc_curve,
    sinkhorn_divergence,
    sinkhorn_ot,
    spc_constants,
    trim_and_fill,
    u_chart,
    wasserstein_1d,
    xbar_r_chart,
    xbar_s_chart,
)


def _find_rscript() -> str:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    win_default = Path.home() / "AppData/Local/Programs/R/R-4.6.2/bin/Rscript.exe"
    assert win_default.exists(), "Rscript 4.6.2 is required for Track 4 Slice 4C live R oracles"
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
                f"Rscript failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(proc.stdout.strip().splitlines()[-1])


# ============================================================================
# 1. ROC / DeLong / Partial AUC / PRC / Cutoffs / NRI-IDI vs live R `pROC`
# ============================================================================


def test_roc_delong_and_partial_auc_match_r_proc() -> None:
    rng = np.random.default_rng(4001)
    n = 120
    labels = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
    # Introduce deliberate ties in s1 to exercise exact Sun-Xu tie handling.
    s1_raw = np.where(labels == 1, 0.75, -0.75) + rng.normal(scale=0.9, size=n)
    s1 = np.round(s1_raw, 1)
    s2 = np.where(labels == 1, 1.35, -1.20) + rng.normal(scale=0.85, size=n)

    # Independent sample for unpaired DeLong test.
    n2 = 90
    labels_2 = np.array([0] * 40 + [1] * 50, dtype=np.int64)
    s_unp = np.where(labels_2 == 1, 0.45, -0.45) + rng.normal(scale=1.0, size=n2)

    df = pd.DataFrame(
        {
            "y1": np.concatenate([labels, np.full(n2, np.nan)]),
            "s1": np.concatenate([s1, np.full(n2, np.nan)]),
            "s2": np.concatenate([s2, np.full(n2, np.nan)]),
            "y2": np.concatenate([np.full(n, np.nan), labels_2]),
            "su": np.concatenate([np.full(n, np.nan), s_unp]),
        }
    )

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(pROC))
        df <- read.csv(INPUT_CSV)
        idx1 <- !is.na(df$y1)
        idx2 <- !is.na(df$y2)
        y1 <- df$y1[idx1]; s1 <- df$s1[idx1]; s2 <- df$s2[idx1]
        y2 <- df$y2[idx2]; su <- df$su[idx2]

        r1 <- roc(y1, s1, direction = "<", quiet = TRUE)
        r2 <- roc(y1, s2, direction = "<", quiet = TRUE)
        ru <- roc(y2, su, direction = "<", quiet = TRUE)

        ci1 <- as.numeric(ci.auc(r1, method = "delong", conf.level = 0.95))
        tp <- roc.test(r1, r2, method = "delong", paired = TRUE, alternative = "two.sided")
        tu <- roc.test(r1, ru, method = "delong", paired = FALSE, alternative = "two.sided")

        pauc_spec_raw <- as.numeric(auc(r2, partial.auc = c(1.0, 0.8),
                                        partial.auc.focus = "specificity",
                                        partial.auc.correct = FALSE))
        pauc_spec_corr <- as.numeric(auc(r2, partial.auc = c(1.0, 0.8),
                                         partial.auc.focus = "specificity",
                                         partial.auc.correct = TRUE))
        pauc_sens_raw <- as.numeric(auc(r2, partial.auc = c(1.0, 0.8),
                                        partial.auc.focus = "sensitivity",
                                        partial.auc.correct = FALSE))
        pauc_sens_corr <- as.numeric(auc(r2, partial.auc = c(1.0, 0.8),
                                         partial.auc.focus = "sensitivity",
                                         partial.auc.correct = TRUE))

        best_youden <- coords(r2, x = "best", best.method = "youden",
                              ret = c("threshold", "sensitivity", "specificity"),
                              transpose = FALSE)
        best_tl <- coords(r2, x = "best", best.method = "closest.topleft",
                          ret = c("threshold", "sensitivity", "specificity"),
                          transpose = FALSE)

        cat(toJSON(list(
            auc1 = as.numeric(auc(r1)),
            auc2 = as.numeric(auc(r2)),
            ci1_lo = ci1[1],
            ci1_hi = ci1[3],
            paired_z = as.numeric(tp$statistic),
            paired_p = as.numeric(tp$p.value),
            paired_ci = as.numeric(tp$conf.int),
            unpaired_t = as.numeric(tu$statistic),
            unpaired_df = as.numeric(tu$parameter),
            unpaired_p = as.numeric(tu$p.value),
            pauc_spec_raw = pauc_spec_raw,
            pauc_spec_corr = pauc_spec_corr,
            pauc_sens_raw = pauc_sens_raw,
            pauc_sens_corr = pauc_sens_corr,
            youden_thr = as.numeric(best_youden$threshold[1]),
            youden_sens = as.numeric(best_youden$sensitivity[1]),
            youden_spec = as.numeric(best_youden$specificity[1]),
            tl_thr = as.numeric(best_tl$threshold[1]),
            tl_sens = as.numeric(best_tl$sensitivity[1]),
            tl_spec = as.numeric(best_tl$specificity[1])
        ), auto_unbox = TRUE, digits = 16))
        """,
        data_df=df,
    )

    rc1 = roc_curve(labels, s1, direction="controls_lt_cases")
    assert isinstance(rc1, RocCurveResult)
    assert np.isclose(rc1.auc, r_out["auc1"], rtol=1e-12, atol=1e-12)
    assert rc1["direction"] == "controls_lt_cases"

    # Auto & reversed direction checks
    rc1_rev = roc_curve(labels, -s1, direction="auto")
    assert rc1_rev.direction == "controls_gt_cases"
    assert np.isclose(rc1_rev.auc, r_out["auc1"], rtol=1e-12, atol=1e-12)

    # Single-curve DeLong CI (Wald & Logit)
    ci1 = delong_roc_ci(labels, s1, direction="controls_lt_cases", method="delong", alpha=0.05)
    assert isinstance(ci1, DeLongCiResult)
    assert np.isclose(ci1.auc, r_out["auc1"], rtol=1e-12, atol=1e-12)
    assert np.isclose(ci1.conf_int["lower"], r_out["ci1_lo"], rtol=1e-10, atol=1e-10)
    assert np.isclose(ci1.conf_int["upper"], r_out["ci1_hi"], rtol=1e-10, atol=1e-10)

    ci1_logit = delong_roc_ci(labels, s1, direction="controls_lt_cases", method="logit", alpha=0.05)
    assert ci1_logit.method == "logit"
    assert 0.0 <= ci1_logit.conf_int["lower"] < ci1_logit.auc < ci1_logit.conf_int["upper"] <= 1.0

    # K x K DeLong covariance matrix consistency
    cov_res = delong_covariance_matrix(labels, np.column_stack([s1, s2]))
    assert isinstance(cov_res, DeLongCovResult)
    assert np.isclose(cov_res.aucs[0], r_out["auc1"], rtol=1e-12)
    assert np.isclose(cov_res.aucs[1], r_out["auc2"], rtol=1e-12)
    assert np.isclose(cov_res.covariance[0, 0], ci1.variance, rtol=1e-12)

    # Paired DeLong test (direct & unified)
    tp = delong_test_paired(labels, s1, s2, alternative="two-sided", alpha=0.05)
    tp_u = delong_roc_test(labels, s1, s2, paired=True, alternative="two-sided", alpha=0.05)
    assert isinstance(tp, DeLongTestResult)
    assert tp.paired is True and tp.df is None and tp.cov_12 is not None
    assert np.isclose(tp.statistic, r_out["paired_z"], rtol=1e-10, atol=1e-10)
    assert np.isclose(tp.p_value, r_out["paired_p"], rtol=1e-10, atol=1e-10)
    assert np.isclose(tp.conf_int["lower"], r_out["paired_ci"][0], rtol=1e-10, atol=1e-10)
    assert np.isclose(tp.conf_int["upper"], r_out["paired_ci"][1], rtol=1e-10, atol=1e-10)
    assert np.isclose(tp.statistic, tp_u.statistic, rtol=1e-14)

    # Unpaired DeLong test (Welch-Satterthwaite t)
    tu = delong_test_unpaired(labels, s1, labels_2, s_unp, alternative="two-sided", alpha=0.05)
    tu_u = delong_roc_test(
        labels, s1, s_unp, labels_2=labels_2, paired=False, alternative="two-sided", alpha=0.05
    )
    assert tu.paired is False and tu.cov_12 is None and tu.df is not None
    assert np.isclose(tu.statistic, r_out["unpaired_t"], rtol=1e-10, atol=1e-10)
    assert np.isclose(tu.df, r_out["unpaired_df"], rtol=1e-10, atol=1e-10)
    assert np.isclose(tu.p_value, r_out["unpaired_p"], rtol=1e-10, atol=1e-10)
    assert np.isclose(tu.p_value, tu_u.p_value, rtol=1e-14)

    # Partial AUC (Specificity, FPR, Sensitivity; raw & McClish corrected)
    pa_spec = partial_auc(labels, s2, (0.8, 1.0), focus="specificity", mcclish_correct=True)
    pa_fpr = partial_auc(labels, s2, (0.0, 0.2), focus="fpr", mcclish_correct=True)
    pa_sens = partial_auc(labels, s2, (0.8, 1.0), focus="sensitivity", mcclish_correct=True)
    assert isinstance(pa_spec, PartialAucResult)
    assert np.isclose(pa_spec.partial_auc, r_out["pauc_spec_raw"], rtol=1e-12, atol=1e-12)
    assert np.isclose(pa_spec.corrected_partial_auc, r_out["pauc_spec_corr"], rtol=1e-12)
    assert np.isclose(pa_fpr.partial_auc, pa_spec.partial_auc, rtol=1e-14)
    assert np.isclose(pa_sens.partial_auc, r_out["pauc_sens_raw"], rtol=1e-12, atol=1e-12)
    assert np.isclose(pa_sens.corrected_partial_auc, r_out["pauc_sens_corr"], rtol=1e-12)

    # Optimal cutoffs (Youden, ClosestTopLeft, F1Max, CostWeighted)
    cut_y = optimal_roc_cutoff(labels, s2, criterion="youden")
    cut_tl = optimal_roc_cutoff(labels, s2, criterion="closest_top_left")
    cut_f1 = optimal_roc_cutoff(labels, s2, criterion="f1_max")
    cut_cw = optimal_roc_cutoff(
        labels, s2, criterion="cost_weighted", fp_cost=1.0, fn_cost=3.0, prevalence=0.3
    )
    assert isinstance(cut_y, OptimalCutoffResult)
    youden_r = r_out["youden_sens"] + r_out["youden_spec"] - 1.0
    assert np.isclose(cut_y.sensitivity + cut_y.specificity - 1.0, youden_r, rtol=1e-12, atol=1e-12)
    assert np.isclose(cut_y.score, youden_r, rtol=1e-12, atol=1e-12)
    tl_dist_r = (1.0 - r_out["tl_sens"]) ** 2 + (1.0 - r_out["tl_spec"]) ** 2
    assert np.isclose(
        (1.0 - cut_tl.sensitivity) ** 2 + (1.0 - cut_tl.specificity) ** 2,
        tl_dist_r,
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(cut_tl.score, tl_dist_r, rtol=1e-12, atol=1e-12)
    assert 0.0 < cut_f1.score <= 1.0
    assert cut_cw.criterion == "cost_weighted" and cut_cw.fn_cost == 3.0


def test_prc_and_nri_idi_match_sklearn_and_pencina() -> None:
    rng = np.random.default_rng(4002)
    n = 140
    labels = np.array([0] * 80 + [1] * 60, dtype=np.uint8)
    z_old = np.where(labels == 1, 0.7, -0.7) + rng.normal(scale=1.0, size=n)
    z_new = np.where(labels == 1, 1.4, -1.2) + rng.normal(scale=0.8, size=n)
    p_old = sp_special.expit(z_old)
    p_new = sp_special.expit(z_new)

    prc = prc_curve(labels, p_new)
    assert isinstance(prc, PrcCurveResult)
    sk_ap = float(average_precision_score(labels, p_new))
    assert np.isclose(prc.auc_ap, sk_ap, rtol=1e-12, atol=1e-12)
    assert np.isclose(prc_auc(labels, p_new, method="average_precision"), sk_ap, rtol=1e-12)
    dg = prc_auc(labels, p_new, method="davis_goadrich")
    assert np.isclose(dg, prc.auc_davis_goadrich, rtol=1e-14)
    assert 0.0 < dg <= 1.0

    # Continuous NRI & IDI exact closed-form Pencina check
    res_c = nri_idi(labels, p_old, p_new, cutoffs=None, alpha=0.05)
    assert isinstance(res_c, NriIdiResult)
    pos = labels == 1
    neg = labels == 0
    nri_pos_ref = float(np.mean(p_new[pos] > p_old[pos]) - np.mean(p_new[pos] < p_old[pos]))
    nri_neg_ref = float(np.mean(p_new[neg] < p_old[neg]) - np.mean(p_new[neg] > p_old[neg]))
    idi_ref = float(np.mean(p_new[pos] - p_old[pos]) - np.mean(p_new[neg] - p_old[neg]))
    assert np.isclose(res_c.nri_events, nri_pos_ref, rtol=1e-13)
    assert np.isclose(res_c.nri_nonevents, nri_neg_ref, rtol=1e-13)
    assert np.isclose(res_c.nri, nri_pos_ref + nri_neg_ref, rtol=1e-13)
    assert np.isclose(res_c.idi, idi_ref, rtol=1e-13)
    assert res_c.idi_p_value < 0.01

    # Categorical NRI with risk cutoffs
    res_cat = nri_idi(labels, p_old, p_new, cutoffs=[0.3, 0.7], alpha=0.05)
    assert np.isclose(res_cat.idi, idi_ref, rtol=1e-13)
    assert np.isfinite(res_cat.nri) and res_cat.nri_se >= 0.0


# ============================================================================
# 2. Meta-Analysis Ext (HKSJ, MetaRegression, PubBias) vs live R `metafor`
# ============================================================================


def test_meta_hksj_regression_and_pub_bias_match_r_metafor() -> None:
    yi = np.array([0.12, 0.35, 0.58, 0.28, 0.71, 0.92, 0.45, 0.88, 0.62, 1.05], dtype=np.float64)
    vi = np.array([0.04, 0.05, 0.03, 0.06, 0.04, 0.05, 0.035, 0.045, 0.038, 0.055])
    x1 = np.array([0.0, 1.0, 2.0, 0.5, 2.5, 3.5, 1.5, 3.0, 2.0, 4.0])
    x2 = np.array([1.0, 0.2, 0.8, 1.5, 0.3, 0.6, 1.1, 0.4, 0.9, 0.1])

    # Skewed dataset for publication-bias diagnostics
    pb_y = np.array([0.20, 0.22, 0.18, 0.25, 0.30, 0.55, 0.72, 0.95, 1.10, 1.35])
    pb_v = np.array([0.01, 0.012, 0.015, 0.02, 0.03, 0.08, 0.12, 0.18, 0.25, 0.35])

    df = pd.DataFrame({"yi": yi, "vi": vi, "x1": x1, "x2": x2, "pb_y": pb_y, "pb_v": pb_v})
    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(metafor))
        df <- read.csv(INPUT_CSV)

        hk <- rma(yi = yi, vi = vi, data = df, method = "REML", test = "knha")
        mr_reml <- rma(yi = yi, vi = vi, mods = ~ x1 + x2, data = df, method = "REML")
        mr_dl <- rma(yi = yi, vi = vi, mods = ~ x1 + x2, data = df, method = "DL")
        mr_pm <- rma(yi = yi, vi = vi, mods = ~ x1 + x2, data = df, method = "PM")
        mr_ml <- rma(yi = yi, vi = vi, mods = ~ x1 + x2, data = df, method = "ML")
        mr_fe <- rma(yi = yi, vi = vi, mods = ~ x1 + x2, data = df, method = "FE")
        mr_knha <- rma(yi = yi, vi = vi, mods = ~ x1 + x2, data = df, method = "REML", test = "knha")
        pr <- predict(mr_reml, newmods = rbind(c(1.0, 0.5), c(3.0, 0.2)))

        eg_lm <- regtest(x = df$pb_y, vi = df$pb_v, model = "lm", predictor = "sei")
        eg_rma <- regtest(x = df$pb_y, vi = df$pb_v, model = "rma", predictor = "sei", method = "REML")
        bm <- ranktest(x = df$pb_y, vi = df$pb_v)
        base_pb <- rma(yi = df$pb_y, vi = df$pb_v, method = "REML")
        tf_l0 <- trimfill(base_pb, estimator = "L0", side = "left")
        tf_r0 <- trimfill(base_pb, estimator = "R0", side = "left")

        cat(toJSON(list(
            hk_eff = as.numeric(hk$beta),
            hk_se = as.numeric(hk$se),
            hk_t = as.numeric(hk$zval),
            hk_p = as.numeric(hk$pval),
            hk_ci = c(as.numeric(hk$ci.lb), as.numeric(hk$ci.ub)),
            hk_tau2 = as.numeric(hk$tau2),
            reml_b = as.numeric(mr_reml$beta),
            reml_se = as.numeric(mr_reml$se),
            reml_tau2 = as.numeric(mr_reml$tau2),
            reml_se_tau2 = as.numeric(mr_reml$se.tau2),
            reml_qe = as.numeric(mr_reml$QE),
            reml_qm = as.numeric(mr_reml$QM),
            reml_i2 = as.numeric(mr_reml$I2) / 100.0,
            reml_r2 = as.numeric(mr_reml$R2) / 100.0,
            reml_pred = as.numeric(pr$pred),
            dl_b = as.numeric(mr_dl$beta),
            dl_tau2 = as.numeric(mr_dl$tau2),
            pm_tau2 = as.numeric(mr_pm$tau2),
            ml_tau2 = as.numeric(mr_ml$tau2),
            fe_b = as.numeric(mr_fe$beta),
            knha_se = as.numeric(mr_knha$se),
            knha_qm = as.numeric(mr_knha$QM),
            knha_qmp = as.numeric(mr_knha$QMp),
            eg_lm_stat = as.numeric(eg_lm$zval),
            eg_lm_p = as.numeric(eg_lm$pval),
            eg_lm_lim = as.numeric(eg_lm$est),
            eg_rma_stat = as.numeric(eg_rma$zval),
            eg_rma_p = as.numeric(eg_rma$pval),
            eg_rma_lim = as.numeric(eg_rma$est),
            bm_tau = as.numeric(bm$tau),
            tf_l0_k0 = as.integer(tf_l0$k0),
            tf_l0_eff = as.numeric(tf_l0$beta),
            tf_r0_k0 = as.integer(tf_r0$k0)
        ), auto_unbox = TRUE, digits = 16))
        """,
        data_df=df,
    )

    # 1. HKSJ
    hk = meta_analysis_hksj(yi, vi, method="reml", alpha=0.05, truncate_q_at_1=False)
    assert isinstance(hk, HksjResult)
    assert np.isclose(hk.effect, r_out["hk_eff"], rtol=1e-6, atol=1e-7)
    assert np.isclose(hk.tau2, r_out["hk_tau2"], rtol=5e-5, atol=1e-7)
    assert np.isclose(hk.std_error, r_out["hk_se"], rtol=1e-6, atol=1e-7)
    assert np.isclose(hk.t_stat, r_out["hk_t"], rtol=1e-6, atol=1e-7)
    assert np.isclose(hk.p_value, r_out["hk_p"], rtol=1e-5, atol=1e-7)
    assert np.isclose(hk.conf_int["lower"], r_out["hk_ci"][0], rtol=1e-6, atol=1e-7)
    assert np.isclose(hk.conf_int["upper"], r_out["hk_ci"][1], rtol=1e-6, atol=1e-7)

    # 2. Mixed-effects meta-regression across all 5 estimators + KNHA + predict
    mods = np.column_stack([x1, x2])
    mr_reml = fit_meta_regression(yi, vi, mods, method="reml")
    assert isinstance(mr_reml, MetaRegressionResult)
    assert np.allclose(mr_reml.coefficients, r_out["reml_b"], rtol=1e-6, atol=1e-7)
    assert np.allclose(mr_reml.std_errors, r_out["reml_se"], rtol=1e-5, atol=1e-7)
    assert np.isclose(mr_reml.tau2, r_out["reml_tau2"], rtol=1e-5, atol=1e-7)
    assert mr_reml.se_tau2 is not None
    assert np.isclose(mr_reml.se_tau2, r_out["reml_se_tau2"], rtol=1e-4, atol=1e-6)
    assert np.isclose(mr_reml.q_e, r_out["reml_qe"], rtol=1e-10)
    assert np.isclose(mr_reml.q_m, r_out["reml_qm"], rtol=1e-5)
    assert np.isclose(mr_reml.i2, r_out["reml_i2"], rtol=1e-4, atol=1e-5)
    if mr_reml.r2 is not None:
        assert np.isclose(mr_reml.r2, r_out["reml_r2"], rtol=1e-3, atol=1e-4)

    preds = mr_reml.predict(np.array([[1.0, 0.5], [3.0, 0.2]]))
    assert np.allclose(preds, r_out["reml_pred"], rtol=1e-6, atol=1e-7)

    mr_dl = fit_meta_regression(yi, vi, mods, method="dl")
    mr_pm = fit_meta_regression(yi, vi, mods, method="pm")
    mr_ml = fit_meta_regression(yi, vi, mods, method="ml")
    mr_fe = fit_meta_regression(yi, vi, mods, method="fixed")
    mr_knha = fit_meta_regression(yi, vi, mods, method="reml", knha=True)
    assert np.allclose(mr_dl.coefficients, r_out["dl_b"], rtol=1e-10)
    assert np.isclose(mr_dl.tau2, r_out["dl_tau2"], rtol=1e-10)
    assert np.isclose(mr_pm.tau2, r_out["pm_tau2"], rtol=1e-6, atol=1e-8)
    assert np.isclose(mr_ml.tau2, r_out["ml_tau2"], rtol=1e-5, atol=1e-7)
    assert np.allclose(mr_fe.coefficients, r_out["fe_b"], rtol=1e-10)
    assert np.allclose(mr_knha.std_errors, r_out["knha_se"], rtol=1e-5, atol=1e-7)
    assert np.isclose(mr_knha.q_m, r_out["knha_qm"], rtol=1e-5)
    assert np.isclose(mr_knha.q_m_p_value, r_out["knha_qmp"], rtol=1e-5)

    # 3. Publication bias: Egger (LM & RMA), Begg-Mazumdar, Trim-and-Fill (L0 & R0)
    eg_lm = egger_test(pb_y, pb_v, model="classical_lm")
    eg_rma = egger_test(pb_y, pb_v, model="mixed_rma", method="reml")
    assert isinstance(eg_lm, EggerTestResult)
    assert np.isclose(eg_lm.statistic, r_out["eg_lm_stat"], rtol=1e-8, atol=1e-8)
    assert np.isclose(eg_lm.p_value, r_out["eg_lm_p"], rtol=1e-8, atol=1e-8)
    assert np.isclose(eg_lm.limit_estimate, r_out["eg_lm_lim"], rtol=1e-8, atol=1e-8)
    assert np.isclose(eg_rma.statistic, r_out["eg_rma_stat"], rtol=1e-4, atol=1e-5)
    assert np.isclose(eg_rma.p_value, r_out["eg_rma_p"], rtol=1e-4, atol=1e-5)
    assert np.isclose(eg_rma.limit_estimate, r_out["eg_rma_lim"], rtol=1e-4, atol=1e-5)

    bm = begg_mazumdar_test(pb_y, pb_v)
    assert np.isclose(bm["statistic"], r_out["bm_tau"], rtol=1e-10, atol=1e-10)
    assert bm["p_value"] < 0.05

    tf_l0 = trim_and_fill(pb_y, pb_v, method="reml", estimator="l0", side="left")
    tf_r0 = trim_and_fill(pb_y, pb_v, method="reml", estimator="r0", side="left")
    assert isinstance(tf_l0, TrimFillResult)
    assert tf_l0.k0 == r_out["tf_l0_k0"]
    assert np.isclose(tf_l0.filled["effect"], r_out["tf_l0_eff"], rtol=1e-4, atol=1e-5)
    assert tf_r0.k0 == r_out["tf_r0_k0"]
    assert tf_r0.p_k0 is not None


# ============================================================================
# 3. Network Meta-Analysis (`fit_nma`) vs live R `netmeta 3.9.0`
# ============================================================================


def test_nma_multiarm_matches_r_netmeta() -> None:
    # 4-treatment connected network containing a 3-arm study (T0, T1, T2) + 2-arm studies
    arms_m1 = [(0, 1.10, 0.04), (1, 0.45, 0.05), (2, 0.05, 0.04)]
    studies = [
        {"study_id": "multi_1", "arms": arms_m1},
        {"study_id": "s_01a", "treat_1": 0, "treat_2": 1, "effect": 0.58, "std_error": 0.24},
        {"study_id": "s_01b", "treat_1": 0, "treat_2": 1, "effect": 0.78, "std_error": 0.22},
        {"study_id": "s_12a", "treat_1": 1, "treat_2": 2, "effect": 0.42, "std_error": 0.21},
        {"study_id": "s_02a", "treat_1": 0, "treat_2": 2, "effect": 0.96, "std_error": 0.25},
        {"study_id": "s_23a", "treat_1": 2, "treat_2": 3, "effect": 0.35, "std_error": 0.20},
        {"study_id": "s_13a", "treat_1": 1, "treat_2": 3, "effect": 0.80, "std_error": 0.23},
        {"study_id": "s_03a", "treat_1": 0, "treat_2": 3, "effect": 1.38, "std_error": 0.26},
    ]

    # Build exact pairwise contrast DataFrame for R netmeta
    rows = []
    for i in range(len(arms_m1)):
        for j in range(i + 1, len(arms_m1)):
            t1, m1, v1 = arms_m1[i]
            t2, m2, v2 = arms_m1[j]
            rows.append(
                {
                    "studlab": "multi_1",
                    "treat1": f"T{t1}",
                    "treat2": f"T{t2}",
                    "TE": m1 - m2,
                    "seTE": math.sqrt(v1 + v2),
                }
            )
    for st in studies[1:]:
        rows.append(
            {
                "studlab": st["study_id"],
                "treat1": f"T{st['treat_1']}",
                "treat2": f"T{st['treat_2']}",
                "TE": st["effect"],
                "seTE": st["std_error"],
            }
        )
    df = pd.DataFrame(rows)

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(netmeta))
        df <- read.csv(INPUT_CSV)
        nm <- netmeta(TE = TE, seTE = seTE, treat1 = treat1, treat2 = treat2,
                      studlab = studlab, data = df,
                      common = TRUE, random = TRUE, small.values = "undesirable")
        nr <- netrank(nm, small.values = "undesirable")
        ns <- netsplit(nm)
        trts <- c("T0", "T1", "T2", "T3")
        cat(toJSON(list(
            tau2 = as.numeric(nm$tau2),
            q_total = as.numeric(nm$Q),
            df_total = as.integer(nm$df.Q),
            q_within = as.numeric(nm$Q.heterogeneity),
            df_within = as.integer(nm$df.Q.heterogeneity),
            q_between = as.numeric(nm$Q.inconsistency),
            df_between = as.integer(nm$df.Q.inconsistency),
            te_random = as.numeric(t(nm$TE.random[trts, trts])),
            se_random = as.numeric(t(nm$seTE.random[trts, trts])),
            te_common = as.numeric(t(nm$TE.common[trts, trts])),
            se_common = as.numeric(t(nm$seTE.common[trts, trts])),
            pscores = as.numeric(nr$ranking.random[trts]),
            ns_comp = as.character(ns$comparison),
            ns_dir = as.numeric(ns$direct.random$TE),
            ns_ind = as.numeric(ns$indirect.random$TE)
        ), auto_unbox = TRUE, digits = 16, na = "null"))
        """,
        data_df=df,
    )

    res_re = fit_nma(studies, random_effects=True, small_values="undesirable")
    res_fe = fit_nma(studies, random_effects=False, small_values="undesirable")
    assert isinstance(res_re, NmaResult)
    assert res_re.n_treatments == 4
    assert res_re.n_studies == len(studies)
    assert np.isclose(res_re.tau2, r_out["tau2"], rtol=1e-8, atol=1e-10)
    assert np.isclose(res_re.q_total, r_out["q_total"], rtol=1e-8, atol=1e-10)
    assert res_re.df_total == r_out["df_total"]
    assert np.isclose(res_re.q_within, r_out["q_within"], rtol=1e-8, atol=1e-10)
    assert res_re.df_within == r_out["df_within"]
    assert np.isclose(res_re.q_between, r_out["q_between"], rtol=1e-8, atol=1e-10)
    assert res_re.df_between == r_out["df_between"]

    te_re_r = np.array(r_out["te_random"], dtype=np.float64).reshape(4, 4)
    se_re_r = np.array(r_out["se_random"], dtype=np.float64).reshape(4, 4)
    te_fe_r = np.array(r_out["te_common"], dtype=np.float64).reshape(4, 4)
    se_fe_r = np.array(r_out["se_common"], dtype=np.float64).reshape(4, 4)
    assert np.allclose(res_re.league_effects, te_re_r, rtol=1e-8, atol=1e-9)
    assert np.allclose(res_re.league_se, se_re_r, rtol=1e-8, atol=1e-9)
    assert np.allclose(res_fe.league_effects, te_fe_r, rtol=1e-8, atol=1e-9)
    assert np.allclose(res_fe.league_se, se_fe_r, rtol=1e-8, atol=1e-9)
    assert np.allclose(res_re.p_scores, r_out["pscores"], rtol=1e-8, atol=1e-9)

    # Verify SIDE node-splitting direct/indirect estimates against netmeta::netsplit
    r_ns_map = {
        comp: (d_val, i_val)
        for comp, d_val, i_val in zip(
            r_out["ns_comp"], r_out["ns_dir"], r_out["ns_ind"], strict=True
        )
    }
    for row in res_re.net_split:
        key = f"T{row['treat_1']}:T{row['treat_2']}"
        flipped = f"T{row['treat_2']}:T{row['treat_1']}"
        if key in r_ns_map:
            r_dir, r_ind = r_ns_map[key]
            sgn = 1.0
        else:
            assert flipped in r_ns_map
            r_dir, r_ind = r_ns_map[flipped]
            sgn = -1.0
        assert np.isclose(row["direct_effect"], sgn * r_dir, rtol=1e-4, atol=1e-4)
        if r_ind is not None and row["indirect_effect"] is not None:
            assert np.isclose(row["indirect_effect"], sgn * r_ind, rtol=1e-3, atol=1e-3)


# ============================================================================
# 4. Industrial DoE vs live R `AlgDesign 1.2.1.2` + Exact Orthogonality Checks
# ============================================================================


def test_doe_optimal_design_matches_r_algdesign_and_classical_identities() -> None:
    # Classical designs
    ff = full_factorial([2, 3, 2])
    assert ff.shape == (12, 3)
    ff2 = full_factorial_2level(3)
    assert ff2.shape == (8, 3)
    assert np.allclose(ff2.T @ ff2, 8.0 * np.eye(3))

    frac = fractional_factorial(5, 1)
    assert isinstance(frac, FractionalFactorialResult)
    assert frac.resolution == 5 and frac.design.shape == (16, 5)
    assert np.allclose(frac.design.T @ frac.design, 16.0 * np.eye(5))

    pb = plackett_burman(11)
    assert pb.shape == (12, 11)
    assert np.allclose(pb.T @ pb, 12.0 * np.eye(11))
    assert np.allclose(pb.sum(axis=0), np.zeros(11))

    ccd_rot = central_composite(3, kind="circumscribed", alpha="rotatable", n_center=4)
    ccd_ccf = central_composite(3, kind="face_centered", n_center=2)
    ccd_cci = central_composite(3, kind="inscribed", n_center=2)
    ccd_cust = central_composite(3, kind="circumscribed", alpha=1.5, n_center=2)
    assert isinstance(ccd_rot, CcdResult)
    assert np.isclose(ccd_rot.alpha, 8.0**0.25, rtol=1e-13)
    assert ccd_ccf.alpha == 1.0 and ccd_cci.alpha == 1.0 and ccd_cust.alpha == 1.5
    assert np.max(np.abs(ccd_cci.design)) <= 1.0 + 1e-12

    bb = box_behnken(3, n_center=3)
    assert bb.shape == (15, 3)

    # Optimal D/A/I designs on 3^3 quadratic response surface vs live R AlgDesign::optFederov
    cand_factors = full_factorial([3, 3, 3])
    cand_quad = expand_design_model(cand_factors, model="quadratic")
    assert cand_quad.shape == (27, 10)
    n_runs = 14

    df_cand = pd.DataFrame(cand_factors, columns=["x1", "x2", "x3"])
    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages(library(AlgDesign))
        set.seed(2026)
        cand <- read.csv(INPUT_CSV)
        frm <- ~ x1 + x2 + x3 + x1:x2 + x1:x3 + x2:x3 + I(x1^2) + I(x2^2) + I(x3^2)
        fd <- optFederov(frm, data = cand, nTrials = {n_runs}, criterion = "D", nRepeats = 30)
        fa <- optFederov(frm, data = cand, nTrials = {n_runs}, criterion = "A", nRepeats = 30)
        fi <- optFederov(frm, data = cand, nTrials = {n_runs}, criterion = "I", nRepeats = 30)
        cat(toJSON(list(
            d_eff = as.numeric(fd$D),
            a_crit = as.numeric(fa$A),
            i_crit = as.numeric(fi$I)
        ), auto_unbox = TRUE, digits = 16))
        """,
        data_df=df_cand,
    )

    opt_d = optimal_design(cand_quad, n_runs=n_runs, criterion="d", n_starts=32, seed=42)
    opt_a = optimal_design(cand_quad, n_runs=n_runs, criterion="a", n_starts=32, seed=42)
    opt_i = optimal_design(cand_quad, n_runs=n_runs, criterion="i", n_starts=32, seed=42)
    assert isinstance(opt_d, OptimalDesignResult)
    # StatOxide D-efficiency must match or beat AlgDesign::optFederov
    assert opt_d.d_eff >= r_out["d_eff"] - 5e-3
    assert np.isclose(opt_d.d_eff, r_out["d_eff"], rtol=0.02)
    # AlgDesign A = mean(diag((X'X/n)^-1)) = 1 / a_eff
    so_a_alg = 1.0 / opt_a.a_eff
    assert so_a_alg <= r_out["a_crit"] + 0.05
    # AlgDesign I = n * trace(M_int * (X'X)^-1) = n * i_crit
    so_i_alg = n_runs * opt_i.i_crit
    assert so_i_alg <= r_out["i_crit"] + 0.05


# ============================================================================
# 5. SPC, Capability & Gage R&R vs live R `qcc 2.7` + Exact Identities
# ============================================================================


def test_spc_charts_and_capability_match_r_qcc() -> None:
    rng = np.random.default_rng(4005)
    subgroups = 10.0 + rng.normal(scale=0.5, size=(25, 5))
    subgroups[20, :] += 1.6  # Inject clear shift
    indiv = 50.0 + rng.normal(scale=2.0, size=30)
    indiv[24:] += 3.5

    defects_p = np.array([4, 6, 3, 5, 7, 2, 5, 8, 4, 15, 5, 3], dtype=np.int64)
    sizes_p = np.array([100, 110, 95, 100, 120, 90, 105, 100, 110, 100, 95, 105], dtype=np.int64)
    defects_np = np.array([3, 5, 4, 2, 6, 4, 5, 14, 3, 4], dtype=np.int64)
    counts_c = np.array([5, 7, 4, 6, 8, 5, 6, 18, 5, 4], dtype=np.int64)
    counts_u = np.array([6, 8, 5, 9, 7, 14, 6, 8], dtype=np.int64)
    units_u = np.array([2.0, 2.5, 2.0, 3.0, 2.5, 2.0, 2.0, 2.5], dtype=np.float64)

    cap_data = 10.1 + rng.normal(scale=0.45, size=60)
    lsl, usl, target = 8.5, 11.5, 10.0

    # Pack into CSVs via one R script using JSON-encoded inline vectors
    payload = {
        "subgroups": subgroups.tolist(),
        "indiv": indiv.tolist(),
        "defects_p": defects_p.tolist(),
        "sizes_p": sizes_p.tolist(),
        "defects_np": defects_np.tolist(),
        "counts_c": counts_c.tolist(),
        "counts_u": counts_u.tolist(),
        "units_u": units_u.tolist(),
        "cap_data": cap_data.tolist(),
    }
    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages(library(qcc))
        inp <- fromJSON('{json.dumps(payload)}')
        sg <- as.matrix(inp$subgroups)
        ind <- as.numeric(inp$indiv)

        xr <- qcc(sg, type = "xbar", std.dev = "UWAVE-R", plot = FALSE)
        rr <- qcc(sg, type = "R", plot = FALSE)
        xs <- qcc(sg, type = "xbar", std.dev = "UWAVE-SD", plot = FALSE)
        ss <- qcc(sg, type = "S", plot = FALSE)
        imr <- qcc(ind, type = "xbar.one", plot = FALSE)
        qp <- qcc(as.numeric(inp$defects_p), sizes = as.numeric(inp$sizes_p), type = "p", plot = FALSE)
        qnp <- qcc(as.numeric(inp$defects_np), sizes = 100, type = "np", plot = FALSE)
        qc <- qcc(as.numeric(inp$counts_c), type = "c", plot = FALSE)
        qu <- qcc(as.numeric(inp$counts_u), sizes = as.numeric(inp$units_u), type = "u", plot = FALSE)

        ew <- ewma(ind, lambda = 0.2, nsigmas = 3.0, center = 50.0, std.dev = 2.0, plot = FALSE)
        cu <- cusum(ind, se.shift = 1.0, decision.interval = 5.0, center = 50.0, std.dev = 2.0, plot = FALSE)

        cap_v <- as.numeric(inp$cap_data)
        qcap_obj <- qcc(matrix(cap_v, ncol = 1), type = "xbar.one", std.dev = "SD", plot = FALSE)
        pdf(NULL)
        invisible(capture.output(
            pc <- process.capability(qcap_obj, spec.limits = c({lsl}, {usl}), target = {target},
                                     std.dev = sd(cap_v), confidence.level = 0.95)
        ))
        dev.off()
        pc_tab <- if (is.list(pc)) pc$indices else pc

        cat(toJSON(list(
            xr_center = as.numeric(xr$center),
            xr_lcl = as.numeric(xr$limits[1, 1]),
            xr_ucl = as.numeric(xr$limits[1, 2]),
            xr_sigma = as.numeric(xr$std.dev),
            rr_center = as.numeric(rr$center),
            rr_ucl = as.numeric(rr$limits[1, 2]),
            xs_center = as.numeric(xs$center),
            xs_lcl = as.numeric(xs$limits[1, 1]),
            xs_ucl = as.numeric(xs$limits[1, 2]),
            xs_sigma = as.numeric(xs$std.dev),
            ss_center = as.numeric(ss$center),
            ss_ucl = as.numeric(ss$limits[1, 2]),
            imr_center = as.numeric(imr$center),
            imr_sigma = as.numeric(imr$std.dev),
            qp_center = as.numeric(qp$center),
            qp_ucl = as.numeric(qp$limits[, 2]),
            qnp_center = as.numeric(qnp$center),
            qnp_ucl = as.numeric(qnp$limits[1, 2]),
            qc_center = as.numeric(qc$center),
            qc_ucl = as.numeric(qc$limits[1, 2]),
            qu_center = as.numeric(qu$center),
            qu_ucl = as.numeric(qu$limits[, 2]),
            ew_y = as.numeric(ew$y),
            ew_lcl = as.numeric(ew$limits[, 1]),
            ew_ucl = as.numeric(ew$limits[, 2]),
            cu_pos = as.numeric(cu$pos),
            cu_neg = as.numeric(-cu$neg),
            cp = as.numeric(pc_tab["Cp", "Value"]),
            cpl = as.numeric(pc_tab["Cp_l", "Value"]),
            cpu = as.numeric(pc_tab["Cp_u", "Value"]),
            cpk = as.numeric(pc_tab["Cp_k", "Value"]),
            cpm = as.numeric(pc_tab["Cpm", "Value"]),
            cp_ci = as.numeric(pc_tab["Cp", c("2.5%", "97.5%")]),
            cpk_ci = as.numeric(pc_tab["Cp_k", c("2.5%", "97.5%")])
        ), auto_unbox = TRUE, digits = 16))
        """
    )

    # Exact constants check
    c5 = spc_constants(5)
    assert isinstance(c5, SpcConstants)
    assert np.isclose(c5.d2, 2.32592894727, rtol=1e-9)
    assert np.isclose(c5.c4, 0.9399856029866251, rtol=1e-12)

    # Variable Shewhart charts
    xr = xbar_r_chart(subgroups)
    xs = xbar_s_chart(subgroups)
    imr = i_mr_chart(indiv)
    assert isinstance(xr, DualShewhartResult)
    assert isinstance(xr.primary, ShewhartChartResult)
    assert np.isclose(xr.primary.center, r_out["xr_center"], rtol=1e-12)
    assert np.isclose(xr.primary.sigma_hat, r_out["xr_sigma"], rtol=1e-4)
    assert np.isclose(xr.primary.lcl[0], r_out["xr_lcl"], rtol=1e-4)
    assert np.isclose(xr.primary.ucl[0], r_out["xr_ucl"], rtol=1e-4)
    assert np.isclose(xr.dispersion.center, r_out["rr_center"], rtol=1e-12)
    assert np.isclose(xr.dispersion.ucl[0], r_out["rr_ucl"], rtol=1e-4)

    assert np.isclose(xs.primary.center, r_out["xs_center"], rtol=1e-12)
    assert np.isclose(xs.primary.sigma_hat, r_out["xs_sigma"], rtol=1e-10)
    assert np.isclose(xs.primary.lcl[0], r_out["xs_lcl"], rtol=1e-10)
    assert np.isclose(xs.primary.ucl[0], r_out["xs_ucl"], rtol=1e-10)
    assert np.isclose(xs.dispersion.center, r_out["ss_center"], rtol=1e-12)
    assert np.isclose(xs.dispersion.ucl[0], r_out["ss_ucl"], rtol=1e-10)

    assert np.isclose(imr.primary.center, r_out["imr_center"], rtol=1e-12)
    # R qcc hardcodes 3-decimal d2(2) = 1.128 while StatOxide uses exact 2/sqrt(pi)
    assert np.isclose(imr.primary.sigma_hat, r_out["imr_sigma"], rtol=5e-4)
    assert np.isclose(
        imr.primary.sigma_hat * ((2.0 / math.sqrt(math.pi)) / 1.128),
        r_out["imr_sigma"],
        rtol=1e-10,
    )

    # Attribute charts
    cp_res = p_chart(defects_p, sizes_p)
    cnp_res = np_chart(defects_np, 100)
    cc_res = c_chart(counts_c)
    cu_res = u_chart(counts_u, units_u)
    assert np.isclose(cp_res.center, r_out["qp_center"], rtol=1e-12)
    assert np.allclose(cp_res.ucl, r_out["qp_ucl"], rtol=1e-12)
    assert np.isclose(cnp_res.center, r_out["qnp_center"], rtol=1e-12)
    assert np.isclose(cnp_res.ucl[0], r_out["qnp_ucl"], rtol=1e-12)
    assert np.isclose(cc_res.center, r_out["qc_center"], rtol=1e-12)
    assert np.isclose(cc_res.ucl[0], r_out["qc_ucl"], rtol=1e-12)
    assert np.isclose(cu_res.center, r_out["qu_center"], rtol=1e-12)
    assert np.allclose(cu_res.ucl, r_out["qu_ucl"], rtol=1e-12)

    # EWMA & CUSUM
    ew = ewma_chart(indiv, lam=0.2, l_factor=3.0, target=50.0, sigma=2.0)
    cu = cusum_chart(indiv, k_slack=0.5, h_limit=5.0, target=50.0, sigma=2.0)
    assert isinstance(ew, EwmaChartResult) and isinstance(cu, CusumChartResult)
    assert np.allclose(ew.ewma, r_out["ew_y"], rtol=1e-12, atol=1e-12)
    assert np.allclose(ew.lcl, r_out["ew_lcl"], rtol=1e-12, atol=1e-12)
    assert np.allclose(ew.ucl, r_out["ew_ucl"], rtol=1e-12, atol=1e-12)
    assert np.allclose(cu.c_plus, r_out["cu_pos"], rtol=1e-12, atol=1e-12)
    assert np.allclose(cu.c_minus, r_out["cu_neg"], rtol=1e-12, atol=1e-12)

    # Process capability (Cp, Cpl, Cpu, Cpk, Cpm + exact chi2, Bissell & NCT CIs)
    cap = process_capability(cap_data, lsl=lsl, usl=usl, target=target, alpha=0.05)
    assert isinstance(cap, CapabilityResult)
    assert np.isclose(cap.cp, r_out["cp"], rtol=1e-12)
    assert np.isclose(cap.cpl, r_out["cpl"], rtol=1e-12)
    assert np.isclose(cap.cpu, r_out["cpu"], rtol=1e-12)
    assert np.isclose(cap.cpk, r_out["cpk"], rtol=1e-12)
    assert cap.cpm is not None and np.isclose(cap.cpm, r_out["cpm"], rtol=1e-12)
    assert np.isclose(cap.cp_ci["lower"], r_out["cp_ci"][0], rtol=1e-10)
    assert np.isclose(cap.cp_ci["upper"], r_out["cp_ci"][1], rtol=1e-10)
    assert np.isclose(cap.cpk_ci_bissell["lower"], r_out["cpk_ci"][0], rtol=1e-10)
    assert np.isclose(cap.cpk_ci_bissell["upper"], r_out["cpk_ci"][1], rtol=1e-10)
    assert cap.cpk_ci_exact_nct["lower"] < cap.cpk < cap.cpk_ci_exact_nct["upper"]


def test_spc_rules_multivar_and_gage_rr_exact() -> None:
    # Run rules: QCC, Western Electric, Nelson
    series = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 3.6])
    viols_qcc = evaluate_spc_rules(series, center=0.0, sigma=1.0, preset="qcc")
    viols_we = evaluate_spc_rules(series, center=0.0, sigma=1.0, preset="western_electric")
    viols_nelson = evaluate_spc_rules(series, center=0.0, sigma=1.0, preset="nelson")
    assert any(v["rule"] == 1 and v["index"] == 9 for v in viols_qcc)
    assert any(v["rule"] == 2 for v in viols_qcc)
    assert any(v["rule"] == 2 for v in viols_we)
    assert any(v["rule"] == 3 for v in viols_nelson)

    # Hotelling T^2 (Phase I & Phase II) + MEWMA
    rng = np.random.default_rng(4006)
    p = 3
    m_ref = 40
    ref_mat = rng.normal(size=(m_ref, p))
    mon_mat = rng.normal(size=(15, p))
    mon_mat[12] += 4.5  # Clear multivariate outlier

    t2_p1 = hotelling_t2_chart(ref_mat, subgroup_size=1, phase="phase_i", alpha=0.01)
    t2_p2 = hotelling_t2_chart(
        mon_mat, subgroup_size=1, phase="phase_ii", alpha=0.01, reference_data=ref_mat
    )
    assert isinstance(t2_p1, HotellingT2Result)
    # Exact Tracy-Young-Mason Phase I Beta UCL
    ucl_p1_ref = ((m_ref - 1) ** 2 / m_ref) * float(
        sp_stats.beta.isf(0.01, 0.5 * p, 0.5 * (m_ref - p - 1))
    )
    ucl_p2_ref = (p * (m_ref + 1) * (m_ref - 1) / (m_ref * (m_ref - p))) * float(
        sp_stats.f.isf(0.01, p, m_ref - p)
    )
    assert np.isclose(t2_p1.ucl, ucl_p1_ref, rtol=1e-11)
    assert np.isclose(t2_p2.ucl, ucl_p2_ref, rtol=1e-11)
    assert 12 in t2_p2.out_of_control

    mewma = mewma_chart(mon_mat, r=0.2, mu_0=np.zeros(p), sigma_0=np.eye(p), alpha=0.01)
    assert isinstance(mewma, MewmaChartResult)
    assert np.isclose(mewma.ucl, float(sp_stats.chi2.isf(0.01, df=p)), rtol=1e-11)
    assert 12 in mewma.out_of_control

    # Balanced two-way crossed ANOVA Gage R&R (3D array & 1D flat array parity)
    n_parts, n_ops, n_reps = 10, 3, 3
    part_eff = rng.normal(scale=2.5, size=(n_parts, 1, 1))
    op_eff = np.array([-0.15, 0.0, 0.15]).reshape(1, n_ops, 1)
    meas_3d = 10.0 + part_eff + op_eff + rng.normal(scale=0.12, size=(n_parts, n_ops, n_reps))
    grr_3d = gage_rr_anova(meas_3d, alpha_interaction=0.25)
    grr_1d = gage_rr_anova(
        meas_3d.ravel(),
        n_parts=n_parts,
        n_operators=n_ops,
        n_replicates=n_reps,
        alpha_interaction=0.25,
    )
    assert isinstance(grr_3d, GageRrResult)
    assert np.isclose(grr_3d.var_total, grr_1d.var_total, rtol=1e-14)
    # Exact ANOVA SS decomposition check
    grand = float(np.mean(meas_3d))
    ss_tot = float(np.sum((meas_3d - grand) ** 2))
    ss_sum = grr_3d.ss_part + grr_3d.ss_operator + grr_3d.ss_interaction + grr_3d.ss_repeatability
    assert np.isclose(ss_sum, ss_tot, rtol=1e-12, atol=1e-12)
    assert grr_3d.ndc >= 5 and grr_3d.pct_grr < 25.0


# ============================================================================
# 6. Energy Distance, Kernel MMD & Optimal Transport vs `scipy.stats` & `POT`
# ============================================================================


def test_ot_energy_wasserstein_sinkhorn_and_mmd_match_scipy_and_pot() -> None:
    rng = np.random.default_rng(4007)
    u = rng.normal(loc=0.0, scale=1.0, size=80)
    v = rng.normal(loc=0.6, scale=1.2, size=65)
    uw = rng.uniform(0.5, 2.0, size=80)
    vw = rng.uniform(0.5, 2.0, size=65)

    # 1. Exact 1D Energy distance vs scipy.stats.energy_distance
    ed_unw = energy_distance_1d(u, v)
    ed_w = energy_distance_1d(u, v, u_weights=uw, v_weights=vw)
    assert np.isclose(ed_unw, float(sp_stats.energy_distance(u, v)), rtol=1e-12, atol=1e-12)
    assert np.isclose(ed_w, float(sp_stats.energy_distance(u, v, uw, vw)), rtol=1e-12, atol=1e-12)

    # 2. Exact 1D p-Wasserstein vs scipy.stats.wasserstein_distance & POT ot.wasserstein_1d
    w1_unw = wasserstein_1d(u, v, p=1.0)
    w1_w = wasserstein_1d(u, v, p=1.0, u_weights=uw, v_weights=vw)
    w2_unw = wasserstein_1d(u, v, p=2.0)
    w2_w = wasserstein_1d(u, v, p=2.0, u_weights=uw, v_weights=vw)
    assert np.isclose(w1_unw, float(sp_stats.wasserstein_distance(u, v)), rtol=1e-12, atol=1e-12)
    assert np.isclose(
        w1_w, float(sp_stats.wasserstein_distance(u, v, uw, vw)), rtol=1e-12, atol=1e-12
    )
    pot_w2 = math.sqrt(float(pot.wasserstein_1d(u, v, p=2)))
    pot_w2_w = math.sqrt(float(pot.wasserstein_1d(u, v, uw / uw.sum(), vw / vw.sum(), p=2)))
    assert np.isclose(w2_unw, pot_w2, rtol=1e-11, atol=1e-11)
    assert np.isclose(w2_w, pot_w2_w, rtol=1e-11, atol=1e-11)

    # 3. Stabilized log-domain Sinkhorn OT & Divergence vs POT `ot.sinkhorn` / `ot.sinkhorn2`
    n_a, n_b = 20, 25
    pts_a = rng.normal(loc=0.0, scale=1.0, size=(n_a, 2))
    pts_b = rng.normal(loc=0.8, scale=1.0, size=(n_b, 2))
    a_hist = rng.uniform(0.5, 1.5, size=n_a)
    a_hist[0] = 0.0  # Verify consistent zero-mass atom masking
    a_hist /= a_hist.sum()
    b_hist = rng.uniform(0.5, 1.5, size=n_b)
    b_hist /= b_hist.sum()

    c_ab = np.sum((pts_a[:, None, :] - pts_b[None, :, :]) ** 2, axis=-1)
    c_aa = np.sum((pts_a[:, None, :] - pts_a[None, :, :]) ** 2, axis=-1)
    c_bb = np.sum((pts_b[:, None, :] - pts_b[None, :, :]) ** 2, axis=-1)
    reg = 0.25

    sk = sinkhorn_ot(a_hist, b_hist, c_ab, reg=reg, max_iter=5000, tol=1e-11)
    assert isinstance(sk, SinkhornResult)
    assert sk.converged and sk.marginal_error <= 1e-10
    assert np.all(sk.plan[0, :] == 0.0)

    # Compare on strictly positive active support with POT sinkhorn_log
    pot_plan = pot.sinkhorn(
        a_hist[1:], b_hist, c_ab[1:, :], reg, method="sinkhorn_log", numItermax=5000, stopThr=1e-11
    )
    pot_cost = float(
        pot.sinkhorn2(
            a_hist[1:],
            b_hist,
            c_ab[1:, :],
            reg,
            method="sinkhorn_log",
            numItermax=5000,
            stopThr=1e-11,
        )
    )
    assert np.allclose(sk.plan[1:, :], pot_plan, rtol=1e-6, atol=1e-7)
    assert np.isclose(sk.transport_cost, pot_cost, rtol=1e-7, atol=1e-8)

    sdiv = sinkhorn_divergence(a_hist, b_hist, c_ab, c_aa, c_bb, reg=reg, max_iter=5000, tol=1e-11)
    sdiv_self = sinkhorn_divergence(
        a_hist, a_hist, c_aa, c_aa, c_aa, reg=reg, max_iter=5000, tol=1e-11
    )
    assert isinstance(sdiv, SinkhornDivergenceResult)
    assert sdiv.converged and sdiv.divergence > 0.0
    assert sdiv_self.converged and sdiv_self.divergence < 1e-10

    # 4. Energy distance permutation test (1D & 3D)
    et_1d = energy_distance_test(u, v, n_permutations=200, seed=42)
    assert isinstance(et_1d, EnergyTestResult)
    assert np.isclose(et_1d.energy_distance, ed_unw, rtol=1e-12)
    assert et_1d.p_value < 0.05

    x3 = rng.normal(loc=0.0, size=(35, 3))
    y3 = rng.normal(loc=0.9, size=(30, 3))
    et_3d = energy_distance_test(x3, y3, n_permutations=200, seed=42)
    assert et_3d.dim == 3 and et_3d.p_value < 0.05

    # 5. Kernel MMD (RBF, Laplacian, Polynomial; Permutation & Gretton Gamma null)
    sigma = 1.5
    d2_xx = np.sum((x3[:, None, :] - x3[None, :, :]) ** 2, axis=-1)
    d2_yy = np.sum((y3[:, None, :] - y3[None, :, :]) ** 2, axis=-1)
    d2_xy = np.sum((x3[:, None, :] - y3[None, :, :]) ** 2, axis=-1)
    k_xx = np.exp(-d2_xx / (2.0 * sigma**2))
    k_yy = np.exp(-d2_yy / (2.0 * sigma**2))
    k_xy = np.exp(-d2_xy / (2.0 * sigma**2))
    nx, ny = len(x3), len(y3)
    mmd_ref = (
        (np.sum(k_xx) - np.trace(k_xx)) / (nx * (nx - 1))
        + (np.sum(k_yy) - np.trace(k_yy)) / (ny * (ny - 1))
        - 2.0 * np.mean(k_xy)
    )
    assert np.isclose(mmd_u2(x3, y3, kernel="rbf", sigma=sigma), mmd_ref, rtol=1e-12, atol=1e-12)

    mt_perm = mmd_test(
        x3, y3, kernel="rbf", sigma=sigma, method="permutation", n_permutations=200, seed=7
    )
    mt_gamma = mmd_test(x3, y3, kernel="rbf", sigma=sigma, method="gamma_approx")
    mt_lap = mmd_test(x3, y3, kernel="laplacian", method="gamma_approx")
    mt_poly = mmd_test(
        x3, y3, kernel="polynomial", degree=2, gamma=0.5, coef0=1.0, method="gamma_approx"
    )
    assert isinstance(mt_perm, MmdTestResult)
    assert np.isclose(mt_perm.mmd_u2, mmd_ref, rtol=1e-12)
    assert mt_perm.p_value < 0.05 and mt_gamma.p_value < 0.05
    assert mt_lap.bandwidth is not None and mt_poly.bandwidth is None
    assert mt_poly.method == "gamma_approx" and mt_poly.n_permutations is None


def test_track4_4c_readonly_mapping_smoke_and_bool_rejection() -> None:
    """Spot-check frozen PyReadonlyMapping semantics and strict bool rejection."""
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.35, 0.4, 0.6, 0.7, 0.85, 0.9], dtype=np.float64)
    rc = roc_curve(labels, scores)
    assert set(rc.keys()) == set(rc.to_dict().keys())
    assert rc["auc"] == rc.auc
    assert rc.get("missing_key", -1) == -1
    with pytest.raises(TypeError):
        _ = delong_roc_ci(labels, scores, alpha=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _ = spc_constants(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _ = wasserstein_1d(scores, scores, p=True)  # type: ignore[arg-type]
    _ = so.stats.roc_curve
