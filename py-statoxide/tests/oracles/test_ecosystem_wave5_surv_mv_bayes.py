"""Wave 5 mature-ecosystem absorbed tests for `so-survival`, `so-multivar`, and `so-bayes`.

Absorbs classic datasets, vignettes, edge cases, and missing option/API parity tests from:
  - `lifelines` datasets (`lung`, `rossi`, `gbsg2`, `waltons`, `stanford_heart_transplants`,
    `larynx`, `recur`, `leukemia`) & estimators (`CoxPHFitter`, `CoxTimeVaryingFitter`,
    `WeibullAFTFitter`, `LogNormalAFTFitter`, `proportional_hazard_test`, `logrank_test`)
  - Live R (`survival`: `aml`, `mgus2`, `survfit`, `coxph`, `cox.zph`, `survreg`, `finegray`,
    Therneau & Grambsch `validate.R` analytical benchmarks; `MASS::gehan`; `stats::manova`,
    `stats::prcomp`, `stats::factanal`; `datasets::USArrests`, `datasets::ability.cov`)
  - `scikit-learn` (`iris`, `wine`, `PCA`, `SparsePCA`, `LinearDiscriminantAnalysis`,
    `QuadraticDiscriminantAnalysis`, `GaussianMixture`)
  - `statsmodels.multivariate` (`MANOVA`, SAS Wolf-Skull; `CanCorr`, SAS Fitness Club) &
    `statsmodels.GLM` (Poisson-offset equivalence for Piecewise Exponential AFT)
  - `scipy` (`stats`, `special`) exact analytical formulas (Tipping-Bishop PPCA, Hotelling T^2,
    Box's M, Mardia, Henze-Zirkler, Student-t & Joe copulas, Hosking-Wallis PWM, Coles EVT
    delta-method return-level SEs, MRL, Hill, Pickands, noncentral chi-square RMSEA CI)
  - `pymc` & `arviz` (`bayesian_linear_regression`, compiled `logp`/`dlogp`, `compare`,
    all MCMC/SMC/predictive engines, `InferenceData`, `ModelBuilder`, all PPL priors,
    likelihoods, and `Var` autodiff algebra)
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import arviz as az
import lifelines.datasets as lld
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import statsmodels.api as sm
from lifelines import (
    CoxPHFitter,
    CoxTimeVaryingFitter,
    LogNormalAFTFitter,
    WeibullAFTFitter,
)
from lifelines.statistics import (
    logrank_test as ll_logrank_test,
)
from lifelines.statistics import (
    proportional_hazard_test as ll_proportional_hazard_test,
)
from scipy import stats as sp_stats
from scipy.special import expit, gammaln, logit, logsumexp
from sklearn import datasets as sk_datasets
from sklearn.decomposition import PCA, SparsePCA
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from statsmodels.multivariate.cancorr import CanCorr
from statsmodels.multivariate.manova import MANOVA

import statoxide as so
from statoxide.bayes_dsl import Model

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None


def _r_has_package(pkg: str) -> bool:
    if not HAS_RSCRIPT:
        return False
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", f'cat(requireNamespace("{pkg}", quietly=TRUE))'],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "TRUE"


HAS_R_SURVIVAL = _r_has_package("survival")
HAS_R_MASS = _r_has_package("MASS")


def _run_r_json(
    tmp_path: Path,
    r_body: str,
    datasets: dict[str, pd.DataFrame] | None = None,
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    """Execute an R oracle script reading optional temp CSVs and returning JSON on stdout."""
    for name, df in (datasets or {}).items():
        df.to_csv(tmp_path / f"{name}.csv", index=False)

    script_path = tmp_path / "oracle_wave5.R"
    wrapper = f"""
args <- commandArgs(trailingOnly = TRUE)
data_dir <- args[1]
options(digits = 17, scipen = 999)

fmt_num <- function(x) {{
  if (is.na(x) || is.nan(x)) return("null")
  if (is.infinite(x)) return(if (x > 0) '"Inf"' else '"-Inf"')
  sprintf("%.17g", as.numeric(x))
}}
to_json_vec <- function(v) {{
  paste0("[", paste(vapply(as.numeric(v), fmt_num, character(1)), collapse = ","), "]")
}}
to_json_str_vec <- function(v) {{
  paste0("[", paste(sprintf('"%s"', as.character(v)), collapse = ","), "]")
}}
to_json_mat <- function(m) {{
  m <- as.matrix(m)
  rows <- vapply(seq_len(nrow(m)), function(i) to_json_vec(m[i, ]), character(1))
  paste0("[", paste(rows, collapse = ","), "]")
}}

{r_body}
"""
    script_path.write_text(wrapper, encoding="utf-8")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(script_path), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return json.loads(proc.stdout)


def _assert_close(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    label: str = "",
) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


def _central_fd_grad(model: Model, z: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute central finite-difference gradient of `model.eval_logp` at unconstrained `z`."""
    grad = np.zeros_like(z, dtype=float)
    for i in range(len(z)):
        zp = z.copy()
        zm = z.copy()
        zp[i] += eps
        zm[i] -= eps
        grad[i] = (model.eval_logp(zp) - model.eval_logp(zm)) / (2.0 * eps)
    return grad


# =============================================================================
# A. Survival Analysis (`so.survival` vs `lifelines`, live R `survival`/`MASS`)
# =============================================================================


def test_survival_fleming_harrington_unweighted_weighted_and_eval_times_vs_r(
    tmp_path: Path,
) -> None:
    # 1. Classic lifelines leukemia (small tied) and rossi (heavily tied) datasets
    df_leuk = lld.load_leukemia()
    t_l = df_leuk["t"].to_numpy(dtype=float)
    e_l = df_leuk["status"].to_numpy(dtype=float)
    eval_l = np.array([0.0, 6.0, 12.0, 25.0, 40.0])
    fh_l = so.survival.fleming_harrington(t_l, e_l, eval_times=eval_l)
    assert fh_l["survival_at"].shape == eval_l.shape
    _assert_close(fh_l["survival_at"][0], 1.0, rtol=1e-14, atol=1e-14)
    assert np.all(np.diff(fh_l["survival_at"]) <= 1e-14)

    df_rossi = lld.load_rossi()
    t_r = df_rossi["week"].to_numpy(dtype=float)
    e_r = df_rossi["arrest"].to_numpy(dtype=float)
    w_r = 1.0 + (np.arange(len(t_r)) % 3) * 0.5
    eval_r = np.array([0.5, 10.0, 26.0, 52.0])

    fh_r = so.survival.fleming_harrington(t_r, e_r, eval_times=eval_r)
    fh_rw = so.survival.fleming_harrington(t_r, e_r, weights=w_r, eval_times=eval_r)
    _assert_close(
        fh_r["survival"],
        np.exp(-fh_r["cum_hazard"]),
        rtol=1e-13,
        atol=1e-13,
        label="FH S(t) == exp(-H_FH(t))",
    )
    _assert_close(
        fh_rw["survival"],
        np.exp(-fh_rw["cum_hazard"]),
        rtol=1e-13,
        atol=1e-13,
        label="Weighted FH S(t) == exp(-H_FH(t))",
    )
    assert np.all((fh_r["ci_lower"] >= 0.0) & (fh_r["ci_lower"] <= fh_r["cum_hazard"] + 1e-12))
    assert np.all(fh_r["ci_upper"] >= fh_r["cum_hazard"] - 1e-12)

    # Live R survival::survfit(stype=2, ctype=2) == Fleming-Harrington tie-adjusted estimator
    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
dl <- read.csv(file.path(data_dir, "leuk.csv"))
dr <- read.csv(file.path(data_dir, "rossi.csv"))
sf_l <- survfit(Surv(t, status) ~ 1, data = dl, stype = 2, ctype = 2)
sf_r <- survfit(Surv(week, arrest) ~ 1, data = dr, stype = 2, ctype = 2)
sf_rw <- survfit(Surv(week, arrest) ~ 1, data = dr, weights = w, stype = 2, ctype = 2)
cat(sprintf(
  '{"lt":%s,"ls":%s,"lh":%s,"rt":%s,"rs":%s,"rh":%s,"rws":%s,"rwh":%s}\n',
  to_json_vec(sf_l$time),
  to_json_vec(sf_l$surv),
  to_json_vec(sf_l$cumhaz),
  to_json_vec(sf_r$time),
  to_json_vec(sf_r$surv),
  to_json_vec(sf_r$cumhaz),
  to_json_vec(sf_rw$surv),
  to_json_vec(sf_rw$cumhaz)
))
""",
            {
                "leuk": df_leuk[["t", "status"]],
                "rossi": pd.DataFrame({"week": t_r, "arrest": e_r, "w": w_r}),
            },
        )
        idx_l = np.searchsorted(np.asarray(r_res["lt"]), fh_l["timeline"])
        _assert_close(
            fh_l["survival"],
            np.asarray(r_res["ls"])[idx_l],
            rtol=1e-12,
            atol=1e-12,
            label="FH leuk",
        )
        _assert_close(fh_l["cum_hazard"], np.asarray(r_res["lh"])[idx_l], rtol=1e-12, atol=1e-12)

        idx_r = np.searchsorted(np.asarray(r_res["rt"]), fh_r["timeline"])
        _assert_close(
            fh_r["survival"],
            np.asarray(r_res["rs"])[idx_r],
            rtol=1e-12,
            atol=1e-12,
            label="FH rossi tied surv",
        )
        _assert_close(fh_r["cum_hazard"], np.asarray(r_res["rh"])[idx_r], rtol=1e-12, atol=1e-12)
        _assert_close(
            fh_rw["survival"],
            np.asarray(r_res["rws"])[idx_r],
            rtol=1e-12,
            atol=1e-12,
            label="FH rossi weighted surv",
        )
        _assert_close(fh_rw["cum_hazard"], np.asarray(r_res["rwh"])[idx_r], rtol=1e-12, atol=1e-12)


def test_survival_royston_parmar_df1_aft_equivalence_and_spline_flexibility() -> None:
    df_rossi = lld.load_rossi()
    t_r = df_rossi["week"].to_numpy(dtype=float)
    e_r = df_rossi["arrest"].to_numpy(dtype=float)
    X_r = df_rossi[["fin", "age", "prio"]].to_numpy(dtype=float)
    X_pred = X_r[:4]
    t_pred = np.array([5.0, 15.0, 30.0, 50.0])

    # 1. Exact mathematical equivalence at df=1:
    #    hazard == Weibull AFT, odds == LogLogistic AFT, normal == LogNormal AFT
    for rp_scale, aft_family in (
        ("hazard", "weibull"),
        ("odds", "loglogistic"),
        ("normal", "lognormal"),
    ):
        rp1 = so.survival.fit_royston_parmar(
            t_r, e_r, X_r, df=1, scale=rp_scale, predict_x=X_pred, predict_times=t_pred
        )
        aft = so.survival.fit_aft(
            t_r, e_r, X_r, family=aft_family, predict_x=X_pred, predict_times=t_pred
        )
        assert rp1["converged"] and aft["converged"]
        _assert_close(
            rp1["log_likelihood"],
            aft["log_likelihood"],
            rtol=1e-10,
            atol=1e-10,
            label=f"RP(df=1,{rp_scale}) LL == AFT({aft_family})",
        )
        _assert_close(
            rp1["predicted_survival"],
            aft["predicted_survival"],
            rtol=1e-8,
            atol=1e-8,
            label=f"RP(df=1,{rp_scale}) surv == AFT({aft_family})",
        )

    # 2. Spline flexibility (df=1,2,3) across all 3 scales on gbsg2:
    #    monotone survival, non-negative hazard, h(t) == -d/dt log S(t), and LR dominance
    df_gbsg = lld.load_gbsg2()
    t_g = df_gbsg["time"].to_numpy(dtype=float)
    e_g = df_gbsg["cens"].to_numpy(dtype=float)
    X_g = df_gbsg[["age", "tsize", "pnodes"]].to_numpy(dtype=float)
    X_g = (X_g - X_g.mean(axis=0)) / X_g.std(axis=0)
    eps = 1e-4
    t_check = np.array([400.0, 1000.0])
    t_fd = np.concatenate([t_check, t_check - eps, t_check + eps])

    for rp_scale in ("hazard", "odds", "normal"):
        lls = {}
        for df_k in (1, 2, 3, 4):
            rp = so.survival.fit_royston_parmar(
                t_g, e_g, X_g, df=df_k, scale=rp_scale, predict_x=X_g[:3], predict_times=t_fd
            )
            assert rp["converged"]
            lls[df_k] = rp["log_likelihood"]
            S = rp["predicted_survival"]
            H = rp["predicted_hazard"]
            assert np.all((S[:, :2] > 0.0) & (S[:, :2] < 1.0))
            assert np.all(S[:, 1] <= S[:, 0] + 1e-12)
            assert np.all(H[:, :2] > 0.0)
            fd_haz = -(np.log(S[:, 4:6]) - np.log(S[:, 2:4])) / (2.0 * eps)
            _assert_close(
                H[:, :2],
                fd_haz,
                rtol=1e-6,
                atol=1e-8,
                label=f"RP({rp_scale}, df={df_k}) h(t) == -dlogS/dt",
            )
        # Strictly nested pairs: df=1 nests in all df>=2; df=2 ({50%}) nests in df=4 ({25%,50%,75%})
        assert lls[2] >= lls[1] - 1e-5
        assert lls[3] >= lls[1] - 1e-5
        assert lls[4] >= lls[2] - 1e-5


def test_survival_kaplan_meier_ci_methods_weights_eval_times_and_median_ci_vs_r(
    tmp_path: Path,
) -> None:
    df_rossi = lld.load_rossi()
    t_r = df_rossi["week"].to_numpy(dtype=float)
    e_r = df_rossi["arrest"].to_numpy(dtype=float)
    w_r = 1.0 + (np.arange(len(t_r)) % 3) * 0.5
    eval_r = np.array([0.0, 12.0, 26.5, 52.0, 100.0])

    km_lin = so.survival.kaplan_meier(t_r, e_r, ci_method="linear", eval_times=eval_r)
    km_log = so.survival.kaplan_meier(t_r, e_r, ci_method="log")
    km_w = so.survival.kaplan_meier(t_r, e_r, weights=w_r, ci_method="loglog")

    # Right-continuous step evaluation check
    _assert_close(km_lin["survival_at"][0], 1.0, rtol=1e-14, atol=1e-14)
    idx_26 = np.searchsorted(km_lin["timeline"], 26.5, side="right") - 1
    _assert_close(km_lin["survival_at"][2], km_lin["survival"][idx_26], rtol=1e-14, atol=1e-14)
    _assert_close(km_lin["survival_at"][-1], km_lin["survival"][-1], rtol=1e-14, atol=1e-14)

    # Lifelines waltons & lung datasets
    df_wal = lld.load_waltons()
    t_w = df_wal["T"].to_numpy(dtype=float)
    e_w = df_wal["E"].to_numpy(dtype=float)
    g_w = (df_wal["group"] == "miR-137").astype(int).to_numpy()
    km_wal = so.survival.kaplan_meier(t_w, e_w, ci_method="loglog")
    lr_wal_so = so.survival.logrank_test(t_w, e_w, g_w)
    m0, m1 = g_w == 0, g_w == 1
    lr_wal_ll = ll_logrank_test(t_w[m0], t_w[m1], e_w[m0], e_w[m1])
    _assert_close(lr_wal_so["statistic"], lr_wal_ll.test_statistic, rtol=1e-11, atol=1e-11)
    _assert_close(lr_wal_so["p_value"], lr_wal_ll.p_value, rtol=1e-11, atol=1e-11)

    df_lung = lld.load_lung()[["time", "status"]].dropna()
    t_lu = df_lung["time"].to_numpy(dtype=float)
    e_lu = df_lung["status"].to_numpy(dtype=float)
    km_lu = so.survival.kaplan_meier(t_lu, e_lu, ci_method="loglog")

    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
dr <- read.csv(file.path(data_dir, "rossi.csv"))
dw <- read.csv(file.path(data_dir, "waltons.csv"))
dl <- read.csv(file.path(data_dir, "lung.csv"))
km_pl <- survfit(Surv(week, arrest) ~ 1, data = dr, conf.type = "plain")
km_lg <- survfit(Surv(week, arrest) ~ 1, data = dr, conf.type = "log")
km_w  <- survfit(Surv(week, arrest) ~ 1, data = dr, weights = w, robust = FALSE)
km_aml <- survfit(Surv(time, status) ~ 1, data = aml, conf.type = "log-log")
km_wal <- survfit(Surv(T, E) ~ 1, data = dw, conf.type = "log-log")
km_lu  <- survfit(Surv(time, status) ~ 1, data = dl, conf.type = "log-log")
cat(sprintf(
  '{"t":%s,"pl_lo":%s,"pl_hi":%s,"lg_lo":%s,"lg_hi":%s,"w_s":%s,"w_se":%s,"aml_t":%s,"aml_e":%s,"aml_med":%s,"wal_med":%s,"lu_med":%s}\n',
  to_json_vec(km_pl$time),
  to_json_vec(km_pl$lower),
  to_json_vec(km_pl$upper),
  to_json_vec(km_lg$lower),
  to_json_vec(km_lg$upper),
  to_json_vec(km_w$surv),
  to_json_vec(km_w$surv * km_w$std.err),
  to_json_vec(aml$time),
  to_json_vec(aml$status),
  to_json_vec(summary(km_aml)$table[c("median", "0.95LCL", "0.95UCL")]),
  to_json_vec(summary(km_wal)$table[c("median", "0.95LCL", "0.95UCL")]),
  to_json_vec(summary(km_lu)$table[c("median", "0.95LCL", "0.95UCL")])
))
""",
            {
                "rossi": pd.DataFrame({"week": t_r, "arrest": e_r, "w": w_r}),
                "waltons": pd.DataFrame({"T": t_w, "E": e_w}),
                "lung": pd.DataFrame({"time": t_lu, "status": e_lu}),
            },
        )
        idx = np.searchsorted(np.asarray(r_res["t"]), km_lin["timeline"])
        _assert_close(
            km_lin["ci_lower"], np.asarray(r_res["pl_lo"])[idx], rtol=1e-11, atol=1e-11, label="pl"
        )
        _assert_close(km_lin["ci_upper"], np.asarray(r_res["pl_hi"])[idx], rtol=1e-11, atol=1e-11)
        _assert_close(
            km_log["ci_lower"], np.asarray(r_res["lg_lo"])[idx], rtol=1e-11, atol=1e-11, label="lg"
        )
        _assert_close(km_log["ci_upper"], np.asarray(r_res["lg_hi"])[idx], rtol=1e-11, atol=1e-11)
        _assert_close(
            km_w["survival"], np.asarray(r_res["w_s"])[idx], rtol=1e-12, atol=1e-12, label="w surv"
        )
        _assert_close(
            km_w["std_err"], np.asarray(r_res["w_se"])[idx], rtol=1e-12, atol=1e-12, label="w SE"
        )

        # Brookmeyer-Crowley median & median CI on survival::aml, waltons, and lung
        km_aml = so.survival.kaplan_meier(
            np.asarray(r_res["aml_t"], float), np.asarray(r_res["aml_e"], float)
        )
        for lbl, km_obj, r_med in (
            ("aml", km_aml, r_res["aml_med"]),
            ("waltons", km_wal, r_res["wal_med"]),
            ("lung", km_lu, r_res["lu_med"]),
        ):
            _assert_close(km_obj["median"], r_med[0], rtol=1e-12, atol=1e-12, label=f"{lbl} med")
            _assert_close(
                km_obj["median_ci_lower"], r_med[1], rtol=1e-12, atol=1e-12, label=f"{lbl} med lo"
            )
            _assert_close(
                km_obj["median_ci_upper"], r_med[2], rtol=1e-12, atol=1e-12, label=f"{lbl} med hi"
            )


def test_survival_cox_ph_exact_ties_weights_clusters_residuals_and_predictions_vs_r(
    tmp_path: Path,
) -> None:
    # 1. Therneau & Grambsch (`survival/doc/validate.R`) exact analytical test1 Breslow benchmark
    t1 = np.array([1.0, 1.0, 6.0, 6.0, 8.0, 9.0])
    e1 = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    x1 = np.array([[1.0], [1.0], [1.0], [0.0], [0.0], [0.0]])
    cox_t1 = so.survival.fit_cox_ph(t1, e1, x1, ties="breslow", tol=1e-13)
    r_ex = (3.0 + np.sqrt(33.0)) / 2.0
    beta_ex = np.log(r_ex)
    ll_ex = 2.0 * beta_ex - (np.log(3.0 * r_ex + 3.0) + 2.0 * np.log(r_ex + 3.0))
    h_ex = r_ex / (r_ex + 1.0) ** 2 + 6.0 * r_ex / (r_ex + 3.0) ** 2
    temp1 = 1.0 / (3.0 * r_ex + 3.0)
    temp2 = 2.0 / (r_ex + 3.0) + temp1
    mart_ex = e1 - np.array([r_ex, r_ex, r_ex, 1.0, 1.0, 1.0]) * np.array(
        [temp1, temp1, temp2, temp2, temp2, 1.0 + temp2]
    )
    _assert_close(cox_t1["coef"][0], beta_ex, rtol=1e-13, atol=1e-13, label="validate.R beta")
    _assert_close(cox_t1["log_likelihood"], ll_ex, rtol=1e-13, atol=1e-13, label="validate.R ll")
    _assert_close(cox_t1["naive_se"][0], 1.0 / np.sqrt(h_ex), rtol=1e-13, atol=1e-13)
    _assert_close(cox_t1["martingale_residuals"], mart_ex, rtol=1e-13, atol=1e-13)

    # 2. Rossi & Larynx datasets: exact ties, weights, clusters, residuals, survival predictions
    df_rossi = lld.load_rossi()
    t_r = df_rossi["week"].to_numpy(dtype=float)
    e_r = df_rossi["arrest"].to_numpy(dtype=float)
    X_r = df_rossi[["fin", "age", "prio"]].to_numpy(dtype=float)
    w_r = 1.0 + (np.arange(len(t_r)) % 3) * 0.5
    cl_r = np.arange(len(t_r)) % 40

    cox_ex = so.survival.fit_cox_ph(t_r, e_r, X_r, ties="exact", tol=1e-12)
    cox_w = so.survival.fit_cox_ph(t_r, e_r, X_r, ties="efron", weights=w_r, tol=1e-12)
    cox_cl = so.survival.fit_cox_ph(t_r, e_r, X_r, ties="efron", clusters=cl_r, robust=True)
    assert cox_ex["converged"] and cox_w["converged"] and cox_cl["converged"]

    df_lar = lld.load_larynx()
    cox_lar = so.survival.fit_cox_ph(
        df_lar["time"].to_numpy(float),
        df_lar["death"].to_numpy(float),
        df_lar[["age", "Stage_II", "Stage_III", "Stage_IV"]].to_numpy(float),
        ties="exact",
        tol=1e-12,
    )
    assert cox_lar["converged"]

    if HAS_R_SURVIVAL and HAS_R_MASS:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
library(MASS)
dr <- read.csv(file.path(data_dir, "rossi.csv"))
dl <- read.csv(file.path(data_dir, "larynx.csv"))
ctrl <- coxph.control(eps = 1e-12, toler.chol = 1e-14)
f_gehan <- coxph(Surv(time, cens) ~ I(treat == "6-MP"), data = gehan, ties = "exact", control = ctrl)
f_aml   <- coxph(Surv(time, status) ~ I(x == "Nonmaintained"), data = aml, ties = "exact", control = ctrl)
f_rex   <- coxph(Surv(week, arrest) ~ fin + age + prio, data = dr, ties = "exact", control = ctrl)
f_lar   <- coxph(Surv(time, death) ~ age + Stage_II + Stage_III + Stage_IV, data = dl, ties = "exact", control = ctrl)
f_rw    <- coxph(Surv(week, arrest) ~ fin + age + prio, data = dr, weights = w, ties = "efron", robust = FALSE, control = ctrl)
f_rcl   <- coxph(Surv(week, arrest) ~ fin + age + prio, data = dr, cluster = cl, ties = "efron", control = ctrl)
f_ref   <- coxph(Surv(week, arrest) ~ fin + age + prio, data = dr, ties = "efron", control = ctrl)
sf_p    <- survfit(f_ref, newdata = dr[1:4, ])
cat(sprintf(
  '{"gt":%s,"ge":%s,"gx":%s,"gc":%s,"gse":%s,"gll":%s,"at":%s,"ae":%s,"ax":%s,"ac":%s,"ase":%s,"all":%s,"rexc":%s,"rexse":%s,"rexll":%s,"larc":%s,"rwc":%s,"rwse":%s,"rwll":%s,"rclc":%s,"rclse":%s,"mart":%s,"dev":%s,"pt":%s,"ps":%s}\n',
  to_json_vec(gehan$time),
  to_json_vec(gehan$cens),
  to_json_vec(as.numeric(gehan$treat == "6-MP")),
  to_json_vec(coef(f_gehan)),
  to_json_vec(sqrt(diag(vcov(f_gehan)))),
  to_json_vec(f_gehan$loglik),
  to_json_vec(aml$time),
  to_json_vec(aml$status),
  to_json_vec(as.numeric(aml$x == "Nonmaintained")),
  to_json_vec(coef(f_aml)),
  to_json_vec(sqrt(diag(vcov(f_aml)))),
  to_json_vec(f_aml$loglik),
  to_json_vec(coef(f_rex)),
  to_json_vec(sqrt(diag(vcov(f_rex)))),
  to_json_vec(f_rex$loglik),
  to_json_vec(coef(f_lar)),
  to_json_vec(coef(f_rw)),
  to_json_vec(sqrt(diag(vcov(f_rw)))),
  to_json_vec(f_rw$loglik),
  to_json_vec(coef(f_rcl)),
  to_json_vec(sqrt(diag(vcov(f_rcl)))),
  to_json_vec(residuals(f_ref, type = "martingale")),
  to_json_vec(residuals(f_ref, type = "deviance")),
  to_json_vec(sf_p$time),
  to_json_mat(sf_p$surv)
))
""",
            {
                "rossi": pd.DataFrame(
                    {
                        "week": t_r,
                        "arrest": e_r,
                        "fin": X_r[:, 0],
                        "age": X_r[:, 1],
                        "prio": X_r[:, 2],
                        "w": w_r,
                        "cl": cl_r,
                    }
                ),
                "larynx": df_lar,
            },
        )

        # Heavily-tied exact Cox on MASS::gehan, survival::aml, rossi, larynx
        g_so = so.survival.fit_cox_ph(
            r_res["gt"], r_res["ge"], np.asarray(r_res["gx"])[:, None], ties="exact", tol=1e-12
        )
        _assert_close(g_so["coef"], r_res["gc"], rtol=1e-11, atol=1e-11, label="gehan exact coef")
        _assert_close(g_so["naive_se"], r_res["gse"], rtol=1e-11, atol=1e-11)
        _assert_close(g_so["log_likelihood"], r_res["gll"][1], rtol=1e-11, atol=1e-11)

        a_so = so.survival.fit_cox_ph(
            r_res["at"], r_res["ae"], np.asarray(r_res["ax"])[:, None], ties="exact", tol=1e-12
        )
        _assert_close(a_so["coef"], r_res["ac"], rtol=1e-11, atol=1e-11, label="aml exact coef")
        _assert_close(a_so["naive_se"], r_res["ase"], rtol=1e-11, atol=1e-11)
        _assert_close(a_so["log_likelihood"], r_res["all"][1], rtol=1e-11, atol=1e-11)

        _assert_close(cox_ex["coef"], r_res["rexc"], rtol=1e-11, atol=1e-11, label="rossi exact")
        _assert_close(cox_ex["naive_se"], r_res["rexse"], rtol=1e-11, atol=1e-11)
        _assert_close(cox_ex["log_likelihood"], r_res["rexll"][1], rtol=1e-11, atol=1e-11)
        _assert_close(cox_lar["coef"], r_res["larc"], rtol=1e-11, atol=1e-11, label="larynx exact")

        # Weights & clusters
        _assert_close(cox_w["coef"], r_res["rwc"], rtol=1e-11, atol=1e-11, label="rossi weights")
        _assert_close(cox_w["naive_se"], r_res["rwse"], rtol=1e-11, atol=1e-11)
        _assert_close(cox_w["log_likelihood"], r_res["rwll"][1], rtol=1e-11, atol=1e-11)
        _assert_close(cox_cl["coef"], r_res["rclc"], rtol=1e-11, atol=1e-11, label="rossi cluster")
        _assert_close(cox_cl["robust_se"], r_res["rclse"], rtol=1e-11, atol=1e-11)

        # Martingale/Deviance residuals & survival predictions
        pred_t = np.asarray(r_res["pt"], dtype=float)
        cox_pred = so.survival.fit_cox_ph(
            t_r, e_r, X_r, ties="efron", tol=1e-12, predict_x=X_r[:4], predict_times=pred_t
        )
        _assert_close(
            cox_pred["martingale_residuals"], r_res["mart"], rtol=1e-11, atol=1e-11, label="mart"
        )
        _assert_close(
            cox_pred["deviance_residuals"], r_res["dev"], rtol=1e-11, atol=1e-11, label="dev"
        )
        _assert_close(
            cox_pred["predicted_survival"],
            np.asarray(r_res["ps"], dtype=float).T,
            rtol=1e-11,
            atol=1e-11,
            label="Cox predicted_survival vs R survfit",
        )
        # predicted_partial_hazard is centered exp((X - x_mean) @ coef), matching lifelines & R risk
        _assert_close(
            cox_pred["predicted_partial_hazard"],
            np.exp((X_r[:4] - cox_pred["x_mean"]) @ cox_pred["coef"]),
            rtol=1e-13,
            atol=1e-13,
        )


def test_survival_cox_ph_penalizer_elasticnet_and_time_varying_classic_datasets() -> None:
    # 1. Ridge, ElasticNet, and Lasso Cox PH vs lifelines.CoxPHFitter on standardized rossi
    df_rossi = lld.load_rossi()[["week", "arrest", "fin", "age", "prio"]].copy()
    t_r = df_rossi["week"].to_numpy(dtype=float)
    e_r = df_rossi["arrest"].to_numpy(dtype=float)
    X_raw = df_rossi[["fin", "age", "prio"]].to_numpy(dtype=float)
    # Match lifelines internal sample-SD (ddof=1) standardization and n-scaled penalty objective
    X_std = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0, ddof=1)
    df_std = pd.DataFrame(
        {"week": t_r, "arrest": e_r, "fin": X_std[:, 0], "age": X_std[:, 1], "prio": X_std[:, 2]}
    )
    n_obs = len(t_r)

    for pen_ll, l1 in ((0.1, 0.0), (0.05, 0.5), (0.08, 1.0)):
        c_so = so.survival.fit_cox_ph(
            t_r, e_r, X_std, ties="efron", penalizer=n_obs * pen_ll, l1_ratio=l1, tol=1e-12
        )
        c_ll = CoxPHFitter(penalizer=pen_ll, l1_ratio=l1).fit(
            df_std, duration_col="week", event_col="arrest"
        )
        assert c_so["converged"]
        _assert_close(
            c_so["coef"],
            c_ll.params_.to_numpy(),
            rtol=5e-3,
            atol=5e-4,
            label=f"Cox penalizer={pen_ll} l1={l1} vs lifelines",
        )
        if l1 == 1.0:
            # Pure Lasso produces exact sparsity on weak covariate `fin`
            assert abs(c_so["coef"][0]) == 0.0

    # 2. Classic Crowley & Hu (1977) Stanford Heart Transplants time-varying Cox vs lifelines
    df_sh = lld.load_stanford_heart_transplants()
    tv_sh = so.survival.fit_cox_time_varying(
        df_sh["start"].to_numpy(float),
        df_sh["stop"].to_numpy(float),
        df_sh["event"].to_numpy(float),
        df_sh[["age", "year", "surgery", "transplant"]].to_numpy(float),
        ties="efron",
        clusters=df_sh["id"].to_numpy(int),
        robust=True,
        tol=1e-12,
    )
    ctv_sh = CoxTimeVaryingFitter().fit(
        df_sh, id_col="id", start_col="start", stop_col="stop", event_col="event"
    )
    assert tv_sh["converged"]
    _assert_close(
        tv_sh["coef"], ctv_sh.params_.to_numpy(), rtol=1e-10, atol=1e-10, label="Stanford TV"
    )

    # 3. Classic Kleinbaum & Klein `recur` recurrent-event dataset (n=1296) vs lifelines
    df_rec = lld.load_recur()
    tv_rec = so.survival.fit_cox_time_varying(
        df_rec["TIME0"].to_numpy(float),
        df_rec["TIME1"].to_numpy(float),
        df_rec["CENSOR"].to_numpy(float),
        df_rec[["AGE", "TREAT"]].to_numpy(float),
        ties="efron",
        clusters=df_rec["ID"].to_numpy(int),
        robust=True,
        tol=1e-12,
    )
    ctv_rec = CoxTimeVaryingFitter().fit(
        df_rec[["ID", "AGE", "TREAT", "TIME0", "TIME1", "CENSOR"]],
        id_col="ID",
        start_col="TIME0",
        stop_col="TIME1",
        event_col="CENSOR",
    )
    assert tv_rec["converged"]
    _assert_close(
        tv_rec["coef"], ctv_rec.params_.to_numpy(), rtol=1e-10, atol=1e-10, label="Recur TV"
    )


def test_survival_cox_zph_rank_log_and_stratified_vs_lifelines_and_r(tmp_path: Path) -> None:
    df_rossi = lld.load_rossi()[["week", "arrest", "fin", "age", "prio"]]
    t_r = df_rossi["week"].to_numpy(dtype=float)
    e_r = df_rossi["arrest"].to_numpy(dtype=float)
    X_r = df_rossi[["fin", "age", "prio"]].to_numpy(dtype=float)
    strata_r = df_rossi["fin"].to_numpy(dtype=int)

    # 1. transform="log" exact match vs lifelines proportional_hazard_test
    cph_ll = CoxPHFitter().fit(
        df_rossi, duration_col="week", event_col="arrest", fit_options={"precision": 1e-13}
    )
    zph_log_so = so.survival.cox_zph_test(t_r, e_r, X_r, ties="efron", transform="log")
    zph_log_ll = ll_proportional_hazard_test(cph_ll, df_rossi, time_transform="log")
    # cox_zph_test uses default CoxConfig.tol=1e-9 internally (~2e-8 on chisq quadratic form)
    _assert_close(
        [c["chisq"] for c in zph_log_so["covariates"]],
        np.asarray(zph_log_ll.test_statistic),
        rtol=1e-7,
        atol=1e-7,
        label="ZPH log vs lifelines",
    )
    _assert_close(
        [c["p_value"] for c in zph_log_so["covariates"]],
        np.asarray(zph_log_ll.p_value),
        rtol=1e-7,
        atol=1e-7,
    )

    # 2. transform="rank" on untied uncensored data (where event-time rank == all-time rank)
    rng = np.random.default_rng(202651)
    n_u = 100
    X_u = rng.normal(size=(n_u, 2))
    t_u = rng.exponential(scale=np.exp(-(0.5 * X_u[:, 0] - 0.4 * X_u[:, 1])), size=n_u) + 0.05
    e_u = np.ones(n_u)
    df_u = pd.DataFrame({"T": t_u, "E": e_u, "x0": X_u[:, 0], "x1": X_u[:, 1]})
    cph_u = CoxPHFitter().fit(
        df_u, duration_col="T", event_col="E", fit_options={"precision": 1e-13}
    )
    zph_rk_so = so.survival.cox_zph_test(t_u, e_u, X_u, ties="efron", transform="rank")
    zph_rk_ll = ll_proportional_hazard_test(cph_u, df_u, time_transform="rank")
    _assert_close(
        [c["chisq"] for c in zph_rk_so["covariates"]],
        np.asarray(zph_rk_ll.test_statistic),
        rtol=1e-7,
        atol=1e-7,
        label="ZPH rank untied vs lifelines",
    )

    # 3. Stratified ZPH & R cox.zph(transform="rank"|"log") consistency
    zph_st_so = so.survival.cox_zph_test(
        t_r, e_r, X_r[:, 1:], ties="efron", transform="km", strata=strata_r
    )
    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
dr <- read.csv(file.path(data_dir, "rossi.csv"))
du <- read.csv(file.path(data_dir, "untied.csv"))
f_r  <- coxph(Surv(week, arrest) ~ fin + age + prio, data = dr, ties = "efron")
f_st <- coxph(Surv(week, arrest) ~ age + prio + strata(fin), data = dr, ties = "efron")
f_u  <- coxph(Surv(T, E) ~ x0 + x1, data = du, ties = "efron")
z_lg <- cox.zph(f_r, transform = "log")
z_st <- cox.zph(f_st, transform = "km")
z_rk <- cox.zph(f_u, transform = "rank")
cat(sprintf(
  '{"lg_p":%s,"st_p":%s,"rk_p":%s}\n',
  to_json_vec(z_lg$table[, "p"]),
  to_json_vec(z_st$table[, "p"]),
  to_json_vec(z_rk$table[, "p"])
))
""",
            {"rossi": df_rossi, "untied": df_u},
        )
        # Age shows strong non-proportionality on rossi in both R survival 3.x and StatOxide
        assert zph_log_so["covariates"][1]["p_value"] < 0.01 and r_res["lg_p"][1] < 0.01
        assert zph_st_so["covariates"][0]["p_value"] < 0.02 and r_res["st_p"][0] < 0.02
        # Under PH-satisfying untied DGP, both SO and R agree on non-rejection for transform="rank"
        assert zph_rk_so["global_p_value"] > 0.05 and r_res["rk_p"][-1] > 0.05


def test_survival_aft_exponential_gengamma_piecewise_and_options_vs_r_and_glm(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(202652)
    n = 200
    X = rng.normal(size=(n, 2))
    t_sim = np.exp(0.8 + 0.5 * X[:, 0] - 0.4 * X[:, 1] + 0.6 * rng.normal(size=n))
    e_sim = (rng.uniform(size=n) < 0.78).astype(float)
    w_sim = 1.0 + (np.arange(n) % 4) * 0.25
    X_new = np.array([[0.0, 0.0], [1.0, -0.5], [-0.8, 0.9]])
    t_grid = np.array([0.5, 2.0, 5.0])

    # 1. Exponential (with & without intercept) and weighted Weibull vs live R survival::survreg
    aft_exp = so.survival.fit_aft(
        t_sim, e_sim, X, family="exponential", predict_x=X_new, predict_times=t_grid
    )
    aft_exp_ni = so.survival.fit_aft(t_sim, e_sim, X, family="exponential", fit_intercept=False)
    aft_wb_w = so.survival.fit_aft(t_sim, e_sim, X, family="weibull", weights=w_sim)
    aft_wb_0 = so.survival.fit_aft(
        t_sim, e_sim, X, family="weibull", predict_x=X_new, predict_times=t_grid
    )
    aft_wb_ridge = so.survival.fit_aft(t_sim, e_sim, X, family="weibull", ridge=5.0)
    assert (
        aft_exp["converged"]
        and aft_exp_ni["converged"]
        and aft_wb_w["converged"]
        and aft_wb_ridge["converged"]
    )
    assert aft_exp_ni["intercept"] is None
    assert np.linalg.norm(aft_wb_ridge["coef"]) < np.linalg.norm(aft_wb_0["coef"])

    # Exact closed-form analytical AFT predictions (median, expectation, survival)
    eta_e = aft_exp["intercept"] + X_new @ aft_exp["coef"]
    _assert_close(aft_exp["predicted_median"], np.exp(eta_e) * np.log(2.0), rtol=1e-12, atol=1e-12)
    _assert_close(aft_exp["predicted_expectation"], np.exp(eta_e), rtol=1e-12, atol=1e-12)
    _assert_close(
        aft_exp["predicted_survival"],
        np.exp(-t_grid[None, :] / np.exp(eta_e[:, None])),
        rtol=1e-12,
        atol=1e-12,
    )
    eta_w = aft_wb_0["intercept"] + X_new @ aft_wb_0["coef"]
    sw = aft_wb_0["scale"]
    _assert_close(
        aft_wb_0["predicted_median"], np.exp(eta_w) * (np.log(2.0) ** sw), rtol=1e-12, atol=1e-12
    )
    _assert_close(
        aft_wb_0["predicted_expectation"],
        np.exp(eta_w) * np.exp(gammaln(1.0 + sw)),
        rtol=1e-12,
        atol=1e-12,
    )

    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "aft.csv"))
f_exp <- survreg(Surv(t, e) ~ x0 + x1, data = d, dist = "exponential")
f_ni  <- survreg(Surv(t, e) ~ x0 + x1 - 1, data = d, dist = "exponential")
f_wbw <- survreg(Surv(t, e) ~ x0 + x1, data = d, weights = w, dist = "weibull")
cat(sprintf(
  '{"exp_c":%s,"exp_ll":%s,"ni_c":%s,"ni_ll":%s,"wbw_c":%s,"wbw_s":%s,"wbw_ll":%s}\n',
  to_json_vec(coef(f_exp)),
  fmt_num(f_exp$loglik[2]),
  to_json_vec(coef(f_ni)),
  fmt_num(f_ni$loglik[2]),
  to_json_vec(coef(f_wbw)),
  fmt_num(f_wbw$scale),
  fmt_num(f_wbw$loglik[2])
))
""",
            {
                "aft": pd.DataFrame(
                    {"t": t_sim, "e": e_sim, "x0": X[:, 0], "x1": X[:, 1], "w": w_sim}
                )
            },
        )
        _assert_close(aft_exp["intercept"], r_res["exp_c"][0], rtol=1e-9, atol=1e-9)
        _assert_close(aft_exp["coef"], r_res["exp_c"][1:], rtol=1e-9, atol=1e-9)
        _assert_close(aft_exp["log_likelihood"], r_res["exp_ll"], rtol=1e-10, atol=1e-10)
        _assert_close(aft_exp_ni["coef"], r_res["ni_c"], rtol=1e-9, atol=1e-9)
        _assert_close(aft_exp_ni["log_likelihood"], r_res["ni_ll"], rtol=1e-10, atol=1e-10)
        _assert_close(aft_wb_w["intercept"], r_res["wbw_c"][0], rtol=1e-9, atol=1e-9)
        _assert_close(aft_wb_w["coef"], r_res["wbw_c"][1:], rtol=1e-9, atol=1e-9)
        _assert_close(aft_wb_w["scale"], r_res["wbw_s"], rtol=1e-9, atol=1e-9)
        _assert_close(aft_wb_w["log_likelihood"], r_res["wbw_ll"], rtol=1e-10, atol=1e-10)

    # 2. Piecewise Exponential exact Poisson-offset GLM equivalence
    knots = [1.5, 4.0]
    aft_pw = so.survival.fit_aft(
        t_sim,
        e_sim,
        X,
        family="piecewise_exponential",
        knots=knots,
        predict_x=X_new,
        predict_times=t_grid,
    )
    assert aft_pw["converged"]
    bounds = [0.0, *knots, np.inf]
    rows = []
    for i in range(n):
        ti, ei = t_sim[i], e_sim[i]
        for j in range(len(bounds) - 1):
            lo_b, hi_b = bounds[j], bounds[j + 1]
            if ti > lo_b:
                expo = min(ti, hi_b) - lo_b
                d_ij = 1.0 if (ei == 1.0 and ti <= hi_b) else 0.0
                rows.append((d_ij, np.log(expo), j, X[i, 0], X[i, 1]))
    df_pw = pd.DataFrame(rows, columns=["d", "log_expo", "iv", "x0", "x1"])
    X_glm = np.column_stack(
        [
            (df_pw["iv"] == 0).to_numpy(float),
            (df_pw["iv"] == 1).to_numpy(float),
            (df_pw["iv"] == 2).to_numpy(float),
            df_pw["x0"].to_numpy(float),
            df_pw["x1"].to_numpy(float),
        ]
    )
    glm_pw = sm.GLM(
        df_pw["d"].to_numpy(float),
        X_glm,
        family=sm.families.Poisson(),
        offset=df_pw["log_expo"].to_numpy(float),
    ).fit()
    _assert_close(
        aft_pw["piecewise_log_hazards"],
        glm_pw.params[:3],
        rtol=1e-9,
        atol=1e-9,
        label="Piecewise exp log hazards vs Poisson GLM",
    )
    # AFT sign convention: log(T) = X beta => hazard = h_0(t) * exp(-X beta)
    _assert_close(
        aft_pw["coef"],
        -glm_pw.params[3:],
        rtol=1e-9,
        atol=1e-9,
        label="Piecewise exp AFT coef == -PH Poisson GLM coef",
    )

    # 3. Generalized Gamma special-case parity (Weibull q=1, LogNormal q=0) & LR dominance on rossi
    n_big = 1200
    X_big = rng.normal(size=(n_big, 2))
    t_wb_big = np.exp(
        1.0 + 0.5 * X_big[:, 0] - 0.3 * X_big[:, 1] + 0.6 * np.log(rng.exponential(1.0, n_big))
    )
    e_big = np.ones(n_big)
    a_wb_b = so.survival.fit_aft(t_wb_big, e_big, X_big, family="weibull")
    a_gg_wb = so.survival.fit_aft(t_wb_big, e_big, X_big, family="generalized_gamma")
    assert a_gg_wb["converged"]
    assert abs(a_gg_wb["shape"] - 1.0) < 0.20
    _assert_close(a_gg_wb["coef"], a_wb_b["coef"], rtol=0.03, atol=0.02)
    assert a_gg_wb["log_likelihood"] >= a_wb_b["log_likelihood"] - 1e-6

    t_ln_big = np.exp(1.0 + 0.5 * X_big[:, 0] - 0.3 * X_big[:, 1] + 0.6 * rng.normal(size=n_big))
    a_ln_b = so.survival.fit_aft(t_ln_big, e_big, X_big, family="lognormal")
    a_gg_ln = so.survival.fit_aft(t_ln_big, e_big, X_big, family="generalized_gamma")
    assert abs(a_gg_ln["shape"]) < 0.25
    _assert_close(a_gg_ln["coef"], a_ln_b["coef"], rtol=0.03, atol=0.02)
    assert a_gg_ln["log_likelihood"] >= a_ln_b["log_likelihood"] - 1e-6

    df_rossi = lld.load_rossi()
    t_r = df_rossi["week"].to_numpy(float)
    e_r = df_rossi["arrest"].to_numpy(float)
    X_r = df_rossi[["fin", "age", "prio"]].to_numpy(float)
    gg_r = so.survival.fit_aft(t_r, e_r, X_r, family="generalized_gamma")
    wb_r = so.survival.fit_aft(t_r, e_r, X_r, family="weibull")
    ln_r = so.survival.fit_aft(t_r, e_r, X_r, family="lognormal")
    assert gg_r["converged"]
    assert gg_r["log_likelihood"] >= max(wb_r["log_likelihood"], ln_r["log_likelihood"]) - 1e-5


def test_survival_aft_left_and_interval_censoring_vs_r_and_lifelines(tmp_path: Path) -> None:
    rng = np.random.default_rng(202653)
    n = 180
    X = rng.normal(size=(n, 2))
    t_true = np.exp(0.9 + 0.5 * X[:, 0] - 0.35 * X[:, 1] + 0.55 * rng.normal(size=n))

    # 1. Mixed exact / right / left / interval censoring vs R survival::survreg(type="interval2")
    lo_t = np.zeros(n)
    hi_t = np.zeros(n)
    for i in range(n):
        kind = i % 4
        if kind == 0:  # exact
            lo_t[i] = t_true[i]
            hi_t[i] = t_true[i]
        elif kind == 1:  # right-censored
            lo_t[i] = t_true[i] * 0.7
            hi_t[i] = np.inf
        elif kind == 2:  # left-censored
            lo_t[i] = 0.0
            hi_t[i] = t_true[i] * 1.3
        else:  # interval-censored
            lo_t[i] = t_true[i] * 0.75
            hi_t[i] = t_true[i] * 1.25

    fits = {
        fam: so.survival.fit_aft(x=X, family=fam, lower_time=lo_t, upper_time=hi_t)
        for fam in ("weibull", "exponential", "lognormal", "loglogistic")
    }
    for fam, fit in fits.items():
        assert fit["converged"], f"Interval AFT {fam} did not converge"

    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "ic.csv"))
l_r <- ifelse(d$lo <= 0, NA, d$lo)
u_r <- ifelse(is.infinite(d$hi), NA, d$hi)
parts <- character()
for (fam in c("weibull", "exponential", "lognormal", "loglogistic")) {
  sr <- survreg(Surv(l_r, u_r, type = "interval2") ~ x0 + x1, data = d, dist = fam)
  parts <- c(parts, sprintf(
    '"%s":{"int":%s,"coef":%s,"scale":%s,"ll":%s}',
    fam,
    fmt_num(coef(sr)[1]),
    to_json_vec(coef(sr)[2:3]),
    fmt_num(sr$scale),
    fmt_num(sr$loglik[2])
  ))
}
cat(paste0("{", paste(parts, collapse = ","), "}\n"))
""",
            {"ic": pd.DataFrame({"lo": lo_t, "hi": hi_t, "x0": X[:, 0], "x1": X[:, 1]})},
        )
        for fam in ("weibull", "exponential", "lognormal", "loglogistic"):
            ref = r_res[fam]
            _assert_close(fits[fam]["intercept"], ref["int"], rtol=1e-7, atol=1e-7, label=fam)
            _assert_close(fits[fam]["coef"], ref["coef"], rtol=1e-7, atol=1e-7, label=f"{fam} c")
            _assert_close(fits[fam]["scale"], ref["scale"], rtol=1e-7, atol=1e-7, label=f"{fam} s")
            _assert_close(fits[fam]["log_likelihood"], ref["ll"], rtol=1e-9, atol=1e-9)

    # 2. Pure left-censoring & interval-censoring parity vs lifelines
    ev_left = (rng.uniform(size=n) < 0.7).astype(float)
    df_left = pd.DataFrame({"T": t_true, "E": ev_left, "x0": X[:, 0], "x1": X[:, 1]})
    ln_ll = LogNormalAFTFitter().fit_left_censoring(df_left, duration_col="T", event_col="E")
    ln_so = so.survival.fit_aft(
        x=X, family="lognormal", lower_time=np.where(ev_left == 1.0, t_true, 0.0), upper_time=t_true
    )
    _assert_close(ln_so["log_likelihood"], ln_ll.log_likelihood_, rtol=1e-7, atol=1e-7)
    _assert_close(
        ln_so["coef"],
        [float(ln_ll.params_.loc[("mu_", "x0")]), float(ln_ll.params_.loc[("mu_", "x1")])],
        rtol=1e-4,
        atol=1e-4,
    )

    lo_i = np.where(np.arange(n) % 3 == 0, t_true, t_true * 0.8)
    hi_i = np.where(
        np.arange(n) % 3 == 0, t_true, np.where(np.arange(n) % 3 == 1, np.inf, t_true * 1.25)
    )
    df_int = pd.DataFrame({"lo": lo_i, "hi": hi_i, "x0": X[:, 0], "x1": X[:, 1]})
    wb_ll = WeibullAFTFitter().fit_interval_censoring(
        df_int, lower_bound_col="lo", upper_bound_col="hi"
    )
    wb_so = so.survival.fit_aft(x=X, family="weibull", lower_time=lo_i, upper_time=hi_i)
    _assert_close(wb_so["log_likelihood"], wb_ll.log_likelihood_, rtol=1e-7, atol=1e-7)
    _assert_close(
        wb_so["coef"],
        [float(wb_ll.params_.loc[("lambda_", "x0")]), float(wb_ll.params_.loc[("lambda_", "x1")])],
        rtol=1e-4,
        atol=1e-4,
    )


def test_survival_fine_gray_mgus2_ties_penalizer_and_cif_predictions_vs_r(
    tmp_path: Path,
) -> None:
    if not HAS_R_SURVIVAL:
        pytest.skip("R survival package required for mgus2 Fine-Gray oracle")

    # Classic Mayo Clinic MGUS2 competing risks dataset from R `survival/doc/compete.R`
    r_res = _run_r_json(
        tmp_path,
        """
library(survival)
d <- mgus2[complete.cases(mgus2[, c("age", "sex", "mspike", "futime", "ptime", "pstat", "death")]), ]
d <- d[1:350, ]
d$etime <- ifelse(d$pstat == 0, d$futime, d$ptime)
d$etime <- ifelse(d$etime <= 0, 0.5, d$etime)
d$ev_num <- ifelse(d$pstat == 0, 2L * d$death, 1L)
d$status <- factor(d$ev_num, levels = 0:2, labels = c("censor", "pcm", "death"))
d$male <- as.numeric(d$sex == "M")
fgd <- finegray(Surv(etime, status) ~ age + male + mspike + id, data = d, etype = "pcm")
fit <- coxph(Surv(fgstart, fgstop, fgstatus) ~ age + male + mspike, data = fgd, weights = fgwt,
             ties = "breslow", cluster = id,
             control = coxph.control(eps = 1e-12, toler.chol = 1e-14))
nd <- data.frame(age = c(60, 75), male = c(0, 1), mspike = c(1.0, 1.8))
sf <- survfit(fit, newdata = nd)
cat(sprintf(
  '{"etime":%s,"ev":%s,"age":%s,"male":%s,"mspike":%s,"coef":%s,"naive_se":%s,"ll":%s,"cif_t":%s,"cif_m":%s}\n',
  to_json_vec(d$etime),
  to_json_vec(d$ev_num),
  to_json_vec(d$age),
  to_json_vec(d$male),
  to_json_vec(d$mspike),
  to_json_vec(coef(fit)),
  to_json_vec(sqrt(diag(fit$naive.var))),
  to_json_vec(fit$loglik),
  to_json_vec(sf$time),
  to_json_mat(1 - sf$surv)
))
""",
    )
    t_mg = np.asarray(r_res["etime"], dtype=float)
    e_mg = np.asarray(r_res["ev"], dtype=int)
    X_mg = np.column_stack([r_res["age"], r_res["male"], r_res["mspike"]])
    assert len(t_mg) - len(np.unique(t_mg)) > 100  # Confirm substantial ties

    nd = np.array([[60.0, 0.0, 1.0], [75.0, 1.0, 1.8]])
    pred_times = np.array([24.0, 60.0, 120.0, 180.0])
    fg_so = so.survival.fit_fine_gray(
        t_mg, e_mg, X_mg, event_of_interest=1, tol=1e-12, predict_x=nd, predict_times=pred_times
    )
    assert fg_so["converged"]
    # Tied competing/censoring boundary convention produces ~3e-4 coefficient difference vs finegray()
    _assert_close(fg_so["coef"], r_res["coef"], rtol=5e-3, atol=5e-4, label="FG mgus2 coef")
    _assert_close(
        np.sqrt(np.diag(fg_so["naive_vcov"])),
        r_res["naive_se"],
        rtol=5e-3,
        atol=5e-4,
        label="FG mgus2 naive SE",
    )

    r_cif_t = np.asarray(r_res["cif_t"], dtype=float)
    r_cif_m = np.asarray(r_res["cif_m"], dtype=float)
    r_cif_at = np.zeros((2, len(pred_times)))
    for j, tj in enumerate(pred_times):
        idx = np.searchsorted(r_cif_t, tj, side="right") - 1
        r_cif_at[:, j] = r_cif_m[idx, :] if idx >= 0 else 0.0
    _assert_close(fg_so["predicted_cif"], r_cif_at, rtol=5e-3, atol=5e-4, label="FG mgus2 CIF")
    assert np.all(np.diff(fg_so["predicted_cif"], axis=1) >= -1e-12)

    # Penalizer (L2 Ridge & ElasticNet exact sparsity)
    fg_ridge = so.survival.fit_fine_gray(
        t_mg, e_mg, X_mg, event_of_interest=1, penalizer=5.0, l1_ratio=0.0, tol=1e-12
    )
    fg_en = so.survival.fit_fine_gray(
        t_mg, e_mg, X_mg, event_of_interest=1, penalizer=5.0, l1_ratio=0.5, tol=1e-12
    )
    assert fg_ridge["converged"] and fg_en["converged"]
    assert np.linalg.norm(fg_ridge["coef"]) < np.linalg.norm(fg_so["coef"])
    assert abs(fg_en["coef"][1]) == 0.0  # ElasticNet shrinks weak `male` effect to exact zero


def test_survival_censored_ipcw_metrics_exact_formulas_on_lung_and_rossi() -> None:
    # NCCTG Lung Cancer dataset: genuine censoring throughout follow-up (G(300) ~ 0.75 < 1)
    df_lung = lld.load_lung()[["time", "status", "age", "sex", "ph.ecog"]].dropna()
    t = df_lung["time"].to_numpy(dtype=float)
    e = df_lung["status"].to_numpy(dtype=float)
    X = df_lung[["age", "sex", "ph.ecog"]].to_numpy(dtype=float)
    eval_grid = np.array([150.0, 300.0, 500.0])

    cox = so.survival.fit_cox_ph(t, e, X, ties="efron", predict_x=X, predict_times=eval_grid)
    risk = cox["predicted_linear_predictor"]
    surv_mat = cox["predicted_survival"]

    km_g = so.survival.kaplan_meier(t, 1.0 - e)

    def g_right(val: float) -> float:
        idx = np.searchsorted(km_g["timeline"], val, side="right") - 1
        return 1.0 if idx < 0 else float(km_g["survival"][idx])

    def g_left(val: float) -> float:
        idx = np.searchsorted(km_g["timeline"], val, side="left") - 1
        return 1.0 if idx < 0 else float(km_g["survival"][idx])

    assert 0.5 < g_right(300.0) < 0.85  # Confirm genuine non-trivial censoring weights

    # 1. Exact Uno et al. (2011) IPCW C-index using G(T_i^-)^2
    tau_c = 500.0
    num = den = 0.0
    for i in range(len(t)):
        if e[i] == 1.0 and t[i] < tau_c:
            gi = g_left(t[i])
            if gi <= 0.0:
                continue
            wi = 1.0 / (gi * gi)
            for j in range(len(t)):
                if t[j] > t[i]:
                    den += wi
                    if risk[i] > risk[j]:
                        num += wi
                    elif risk[i] == risk[j]:
                        num += 0.5 * wi
    uno_so = so.survival.uno_c_index(t, e, t, e, risk, tau=tau_c)
    _assert_close(uno_so, num / den, rtol=1e-12, atol=1e-12, label="Censored Uno C-index exact")

    # 2. Exact Graf et al. (1999) IPCW Brier score & Integrated Brier Score across eval_grid
    brier_exact = []
    brier_so = []
    for k_idx, tau_k in enumerate(eval_grid):
        s_k = surv_mat[:, k_idx]
        g_tau = g_right(float(tau_k))
        tot = 0.0
        for i in range(len(t)):
            if t[i] <= tau_k and e[i] == 1.0:
                gi = g_left(t[i])
                if gi > 0.0:
                    tot += ((0.0 - s_k[i]) ** 2) / gi
            elif t[i] > tau_k and g_tau > 0.0:
                tot += ((1.0 - s_k[i]) ** 2) / g_tau
        b_ref = tot / len(t)
        b_cur = so.survival.ipcw_brier_score(t, e, t, e, s_k, float(tau_k))
        brier_exact.append(b_ref)
        brier_so.append(b_cur)
    _assert_close(brier_so, brier_exact, rtol=1e-12, atol=1e-12, label="Censored IPCW Brier exact")

    ibs_so = so.survival.integrated_brier_score(t, e, t, e, surv_mat, eval_grid)
    ibs_ref = float(np.trapezoid(brier_exact, eval_grid) / (eval_grid[-1] - eval_grid[0]))
    _assert_close(ibs_so, ibs_ref, rtol=1e-12, atol=1e-12, label="Censored IBS exact")

    # 3. Exact Hung-Chiang (2010) / Uno (2007) IPCW time-dependent ROC-AUC at tau=300
    tau_auc = 300.0
    num_a = den_a = 0.0
    for i in range(len(t)):
        if e[i] == 1.0 and t[i] <= tau_auc:
            gi = g_left(t[i])
            if gi <= 0.0:
                continue
            wi = 1.0 / gi
            for j in range(len(t)):
                if t[j] > tau_auc:
                    den_a += wi
                    if risk[i] > risk[j]:
                        num_a += wi
                    elif risk[i] == risk[j]:
                        num_a += 0.5 * wi
    auc_so = so.survival.time_dependent_auc(t, e, t, e, risk, eval_time=tau_auc)
    _assert_close(auc_so, num_a / den_a, rtol=1e-12, atol=1e-12, label="Censored TD-AUC exact")

    # 4. Also verify on censored rossi dataset
    df_r = lld.load_rossi()
    tr, er = df_r["week"].to_numpy(float), df_r["arrest"].to_numpy(float)
    Xr = df_r[["fin", "age", "prio"]].to_numpy(float)
    cox_r = so.survival.fit_cox_ph(tr, er, Xr, predict_x=Xr, predict_times=[20.0, 40.0])
    assert 0.55 < so.survival.uno_c_index(tr, er, tr, er, cox_r["predicted_linear_predictor"]) < 0.9
    assert (
        0.0
        < so.survival.integrated_brier_score(
            tr, er, tr, er, cox_r["predicted_survival"], [20.0, 40.0]
        )
        < 0.25
    )


def test_survival_bug_aft_generalized_gamma_interval_censoring_overflow() -> None:
    rng = np.random.default_rng(3)
    t = rng.exponential(2.0, 80) + 0.1
    _ = rng.uniform(size=80)
    X = rng.normal(size=(80, 2))
    lo = np.where(np.arange(80) % 3 == 0, t, np.where(np.arange(80) % 3 == 1, t * 0.7, 0.0))
    hi = np.where(np.arange(80) % 3 == 0, t, np.where(np.arange(80) % 3 == 1, np.inf, t * 1.3))
    res = so.survival.fit_aft(x=X, family="generalized_gamma", lower_time=lo, upper_time=hi)
    assert res["converged"] and np.isfinite(res["log_likelihood"])


def test_survival_bug_aft_generalized_gamma_lognormal_converged_flag() -> None:
    rng = np.random.default_rng(1002)
    X = rng.normal(size=(800, 2))
    t = np.exp(1.0 + 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.6 * rng.normal(size=800))
    res = so.survival.fit_aft(t, np.ones(800), X, family="generalized_gamma")
    assert res["converged"]


def test_survival_bug_cox_zph_test_ignores_custom_coef() -> None:
    rng = np.random.default_rng(999)
    t = rng.exponential(2.0, 80) + 0.1
    e = (rng.uniform(size=80) < 0.8).astype(float)
    X = rng.normal(size=(80, 2))
    z_mle = so.survival.cox_zph_test(t, e, X)
    z_custom = so.survival.cox_zph_test(t, e, X, coef=[5.0, -5.0])
    assert abs(z_mle["global_stat"] - z_custom["global_stat"]) > 1e-3


# =============================================================================
# B. Multivariate, SEM, Copulas & EVT (`so.multivar` vs `sklearn`, `scipy`, `sm`, R)
# =============================================================================


def test_multivar_probabilistic_pca_and_sparse_pca_vs_exact_and_sklearn() -> None:
    iris = sk_datasets.load_iris()
    X_iris = iris.data
    n, p = X_iris.shape
    k = 2

    # 1. Probabilistic PCA exact Tipping & Bishop (1999) closed-form MLE & sklearn PCA.score parity
    ppca = so.multivar.fit_probabilistic_pca(X_iris, n_components=k)
    Xc = X_iris - X_iris.mean(axis=0)
    S_mle = (Xc.T @ Xc) / n
    eigvals, eigvecs = np.linalg.eigh(S_mle)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    sigma2_ref = float(np.mean(eigvals[k:]))
    W_ref = eigvecs[:, :k] @ np.diag(np.sqrt(eigvals[:k] - sigma2_ref))
    C_ref = W_ref @ W_ref.T + sigma2_ref * np.eye(p)
    ll_ref = float(
        np.sum(sp_stats.multivariate_normal.logpdf(X_iris, mean=X_iris.mean(axis=0), cov=C_ref))
    )

    _assert_close(ppca["noise_variance"], sigma2_ref, rtol=1e-12, atol=1e-12, label="PPCA sigma2")
    _assert_close(ppca["covariance"], C_ref, rtol=1e-12, atol=1e-12, label="PPCA C=WW^T+s2I")
    _assert_close(
        ppca["w_loadings"] @ ppca["w_loadings"].T + ppca["noise_variance"] * np.eye(p),
        C_ref,
        rtol=1e-12,
        atol=1e-12,
    )
    _assert_close(ppca["log_likelihood"], ll_ref, rtol=1e-11, atol=1e-11, label="PPCA exact LL")
    # sklearn PCA.score() uses (n-1) sample covariance vs MLE 1/n, agreeing within O(1/n)
    pca_sk = PCA(n_components=k, svd_solver="full").fit(X_iris)
    _assert_close(ppca["log_likelihood"], pca_sk.score(X_iris) * n, rtol=1e-3, atol=0.02)

    # 2. Sparse PCA on standardized wine dataset
    X_wine = StandardScaler().fit_transform(sk_datasets.load_wine().data)
    pca_w = so.multivar.fit_pca(X_wine, n_components=3)
    spca_0 = so.multivar.fit_sparse_pca(X_wine, n_components=3, alpha=0.0, max_iter=200)
    spca_lo = so.multivar.fit_sparse_pca(X_wine, n_components=3, alpha=0.05, max_iter=150)
    spca_hi = so.multivar.fit_sparse_pca(X_wine, n_components=3, alpha=1.2, max_iter=150)

    _assert_close(
        spca_0["explained_variance_ratio"],
        pca_w["explained_variance_ratio"],
        rtol=1e-4,
        atol=1e-4,
        label="SparsePCA(alpha=0) matches PCA explained variance",
    )
    zeros_lo = int(np.sum(np.abs(spca_lo["components"]) < 1e-8))
    zeros_hi = int(np.sum(np.abs(spca_hi["components"]) < 1e-8))
    assert zeros_hi > zeros_lo > 0
    assert np.all(spca_lo["adjusted_explained_variance"] >= 0.0)

    # Verify sparsity direction matches sklearn SparsePCA on wine
    sk_spca = SparsePCA(n_components=3, alpha=1.2, random_state=42).fit(X_wine)
    assert int(np.sum(np.abs(sk_spca.components_) < 1e-8)) > 0


def test_multivar_pca_scale_and_center_options_vs_sklearn_and_r(tmp_path: Path) -> None:
    iris = sk_datasets.load_iris().data
    pca_sc = so.multivar.fit_pca(iris, n_components=4, center=True, scale=True)
    # StatOxide scale=True divides by sample SD (ddof=1), matching R prcomp(scale.=TRUE)
    iris_std1 = (iris - iris.mean(axis=0)) / iris.std(axis=0, ddof=1)
    pca_sk = PCA(n_components=4, svd_solver="full").fit(iris_std1)
    _assert_close(pca_sc["explained_variance"], pca_sk.explained_variance_, rtol=1e-12, atol=1e-12)
    _assert_close(pca_sc["singular_values"], pca_sk.singular_values_, rtol=1e-12, atol=1e-12)

    pca_uc = so.multivar.fit_pca(iris, center=False)
    assert pca_uc["center"] is False
    _s_uc = np.linalg.svd(iris, full_matrices=False, compute_uv=False)
    _assert_close(pca_uc["singular_values"], _s_uc, rtol=1e-12, atol=1e-12)
    _assert_close(pca_uc["mean"], np.zeros(iris.shape[1]), rtol=0.0, atol=0.0)

    if HAS_RSCRIPT:
        r_res = _run_r_json(
            tmp_path,
            """
pr <- prcomp(USArrests, center = TRUE, scale. = TRUE)
cat(sprintf(
  '{"usa":%s,"sdev":%s,"rot":%s}\n',
  to_json_mat(as.matrix(USArrests)),
  to_json_vec(pr$sdev),
  to_json_mat(pr$rotation)
))
""",
        )
        X_usa = np.asarray(r_res["usa"], dtype=float)
        pca_usa = so.multivar.fit_pca(X_usa, scale=True)
        _assert_close(
            np.sqrt(pca_usa["explained_variance"]),
            r_res["sdev"],
            rtol=1e-12,
            atol=1e-12,
            label="PCA(scale=True) vs R prcomp(USArrests)",
        )
        # Eigenvectors match up to column sign flips
        rot_r = np.asarray(r_res["rot"], dtype=float)
        for j in range(4):
            _assert_close(
                np.abs(pca_usa["components"][:, j]),
                np.abs(rot_r[:, j]),
                rtol=1e-11,
                atol=1e-11,
                label=f"USArrests PC{j + 1}",
            )


def test_multivar_hotelling_t2_and_manova_vs_r_and_statsmodels(tmp_path: Path) -> None:
    iris = sk_datasets.load_iris()
    X_iris, y_iris = iris.data, iris.target
    X0, X1 = X_iris[y_iris == 0], X_iris[y_iris == 1]

    # 1. One-sample & Two-sample Hotelling's T^2 exact Mahalanobis formulas
    mu0 = np.array([5.0, 3.4, 1.5, 0.25])
    h1 = so.multivar.hotelling_t2_1samp(X0, mu0)
    n0, p = X0.shape
    d1 = X0.mean(axis=0) - mu0
    S0 = np.cov(X0, rowvar=False, ddof=1)
    t2_1 = n0 * float(d1 @ np.linalg.solve(S0, d1))
    f_1 = t2_1 * (n0 - p) / (p * (n0 - 1))
    _assert_close(h1["t2_stat"], t2_1, rtol=1e-12, atol=1e-12, label="Hotelling 1samp T2")
    _assert_close(h1["f_stat"], f_1, rtol=1e-12, atol=1e-12)
    _assert_close(h1["p_value"], float(sp_stats.f.sf(f_1, p, n0 - p)), rtol=1e-12, atol=1e-12)
    _assert_close(h1["mean_diff"], d1, rtol=1e-13, atol=1e-13)

    h2 = so.multivar.hotelling_t2_2samp(X0, X1)
    n1 = len(X1)
    Sp = ((n0 - 1) * S0 + (n1 - 1) * np.cov(X1, rowvar=False, ddof=1)) / (n0 + n1 - 2)
    d2 = X0.mean(axis=0) - X1.mean(axis=0)
    t2_2 = (n0 * n1 / (n0 + n1)) * float(d2 @ np.linalg.solve(Sp, d2))
    f_2 = t2_2 * (n0 + n1 - p - 1) / (p * (n0 + n1 - 2))
    _assert_close(h2["t2_stat"], t2_2, rtol=1e-12, atol=1e-12, label="Hotelling 2samp T2")
    _assert_close(h2["f_stat"], f_2, rtol=1e-12, atol=1e-12)
    _assert_close(
        h2["p_value"], float(sp_stats.f.sf(f_2, p, n0 + n1 - p - 1)), rtol=1e-12, atol=1e-15
    )

    # 2. One-way MANOVA on Iris vs statsmodels AND live R stats::manova (ALL 4 test stats!)
    mv_iris = so.multivar.manova(X_iris, y_iris)
    df_iris = pd.DataFrame(X_iris, columns=["sl", "sw", "pl", "pw"])
    df_iris["sp"] = y_iris.astype(str)
    sm_iris = MANOVA.from_formula("sl + sw + pl + pw ~ sp", data=df_iris).mv_test()["sp"]["stat"]
    for so_k, sm_k in (
        ("wilks", "Wilks' lambda"),
        ("pillai", "Pillai's trace"),
        ("roy", "Roy's greatest root"),
    ):
        _assert_close(
            mv_iris[so_k]["value"], sm_iris.loc[sm_k, "Value"], rtol=1e-11, atol=1e-11, label=so_k
        )
        _assert_close(mv_iris[so_k]["f_stat"], sm_iris.loc[sm_k, "F Value"], rtol=1e-10, atol=1e-10)
        _assert_close(mv_iris[so_k]["df1"], sm_iris.loc[sm_k, "Num DF"], rtol=1e-12, atol=1e-12)
        _assert_close(mv_iris[so_k]["df2"], sm_iris.loc[sm_k, "Den DF"], rtol=1e-10, atol=1e-10)
    _assert_close(
        mv_iris["hotelling_lawley"]["value"],
        sm_iris.loc["Hotelling-Lawley trace", "Value"],
        rtol=1e-11,
        atol=1e-11,
    )

    if HAS_RSCRIPT:
        r_mv = _run_r_json(
            tmp_path,
            """
m <- manova(as.matrix(iris[, 1:4]) ~ iris$Species)
cat(sprintf(
  '{"wilks":%s,"pillai":%s,"hl":%s,"roy":%s}\n',
  to_json_vec(summary(m, test = "Wilks")$stats[1, 2:6]),
  to_json_vec(summary(m, test = "Pillai")$stats[1, 2:6]),
  to_json_vec(summary(m, test = "Hotelling-Lawley")$stats[1, 2:6]),
  to_json_vec(summary(m, test = "Roy")$stats[1, 2:6])
))
""",
        )
        for so_k, r_k in (
            ("wilks", "wilks"),
            ("pillai", "pillai"),
            ("hotelling_lawley", "hl"),
            ("roy", "roy"),
        ):
            r_row = r_mv[r_k]
            _assert_close(mv_iris[so_k]["value"], r_row[0], rtol=1e-11, atol=1e-11, label=r_k)
            _assert_close(
                mv_iris[so_k]["f_stat"], r_row[1], rtol=1e-10, atol=1e-10, label=f"F {r_k}"
            )
            _assert_close(mv_iris[so_k]["df1"], r_row[2], rtol=1e-12, atol=1e-12)
            _assert_close(mv_iris[so_k]["df2"], r_row[3], rtol=1e-10, atol=1e-10)

    # 3. Classic SAS Wolf-Skull dataset from `statsmodels.multivariate.tests.test_manova`
    wolf = np.array(
        [
            [2.068, 2.070, 1.580],
            [2.068, 2.074, 1.602],
            [2.090, 2.090, 1.613],
            [2.097, 2.093, 1.613],
            [2.117, 2.125, 1.663],
            [2.140, 2.146, 1.681],
            [2.045, 2.054, 1.580],
            [2.076, 2.088, 1.602],
            [2.090, 2.093, 1.643],
            [2.111, 2.114, 1.643],
            [2.093, 2.098, 1.653],
            [2.100, 2.106, 1.623],
            [2.104, 2.101, 1.653],
        ]
    )
    wolf_g = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    mv_wolf = so.multivar.manova(wolf, wolf_g)
    _assert_close(mv_wolf["wilks"]["value"], 0.60143661, rtol=1e-7, atol=1e-7)
    _assert_close(mv_wolf["pillai"]["value"], 0.44702843, rtol=1e-7, atol=1e-7)
    _assert_close(mv_wolf["hotelling_lawley"]["value"], 0.58210348, rtol=1e-7, atol=1e-7)
    _assert_close(mv_wolf["roy"]["value"], 0.35530890, rtol=1e-7, atol=1e-7)


def test_multivar_box_m_mardia_and_henze_zirkler_tests() -> None:
    iris = sk_datasets.load_iris()
    X_iris, y_iris = iris.data, iris.target

    # 1. Box's M test: both (x, groups) and list-of-group-matrices interfaces + exact Box (1949)
    bm_g = so.multivar.box_m_test(X_iris, y_iris)
    bm_l = so.multivar.box_m_test([X_iris[y_iris == g] for g in range(3)])
    _assert_close(bm_g["m_stat"], bm_l["m_stat"], rtol=0.0, atol=0.0)
    _assert_close(bm_g["f_stat"], bm_l["f_stat"], rtol=0.0, atol=0.0)

    k_g, p_g = 3, 4
    dfs = [int(np.sum(y_iris == g)) - 1 for g in range(3)]
    S_list = [np.cov(X_iris[y_iris == g], rowvar=False, ddof=1) for g in range(3)]
    df_tot = sum(dfs)
    S_pool = sum(dfi * Si for dfi, Si in zip(dfs, S_list, strict=True)) / df_tot
    m_ref = df_tot * np.linalg.slogdet(S_pool)[1] - sum(
        dfi * np.linalg.slogdet(Si)[1] for dfi, Si in zip(dfs, S_list, strict=True)
    )
    c1 = (
        (2 * p_g**2 + 3 * p_g - 1)
        / (6 * (p_g + 1) * (k_g - 1))
        * (sum(1.0 / d for d in dfs) - 1.0 / df_tot)
    )
    c2 = (
        (p_g - 1)
        * (p_g + 2)
        / (6 * (k_g - 1))
        * (sum(1.0 / (d**2) for d in dfs) - 1.0 / (df_tot**2))
    )
    f_df1 = 0.5 * p_g * (p_g + 1) * (k_g - 1)
    chi2_ref = m_ref * (1.0 - c1)
    f_df2 = (f_df1 + 2.0) / abs(c2 - c1**2)
    b_val = (1.0 - c1 - f_df1 / f_df2) / f_df1
    f_ref = m_ref * b_val
    _assert_close(bm_g["m_stat"], m_ref, rtol=1e-12, atol=1e-12, label="Box M exact")
    _assert_close(bm_g["chi2_stat"], chi2_ref, rtol=1e-12, atol=1e-12)
    _assert_close(bm_g["df"], f_df1, rtol=1e-12, atol=1e-12)
    _assert_close(bm_g["p_value"], float(sp_stats.chi2.sf(chi2_ref, f_df1)), rtol=1e-11, atol=1e-15)
    _assert_close(bm_g["f_stat"], f_ref, rtol=1e-11, atol=1e-11, label="Box M F approx")
    _assert_close(bm_g["f_df2"], f_df2, rtol=1e-11, atol=1e-11)
    _assert_close(
        bm_g["f_p_value"], float(sp_stats.f.sf(f_ref, f_df1, f_df2)), rtol=1e-11, atol=1e-15
    )

    # 2. Mardia (1970) skewness & kurtosis exact formulas on Iris Setosa
    X0 = X_iris[y_iris == 0]
    n0, p0 = X0.shape
    md = so.multivar.mardia_normality_test(X0)
    X0c = X0 - X0.mean(axis=0)
    S0_mle = (X0c.T @ X0c) / n0
    D_mat = X0c @ np.linalg.solve(S0_mle, X0c.T)
    b1p = float(np.mean(D_mat**3))
    b2p = float(np.mean(np.diag(D_mat) ** 2))
    skew_df = p0 * (p0 + 1) * (p0 + 2) / 6.0
    skew_chi2 = (n0 / 6.0) * b1p
    kurt_z = (b2p - p0 * (p0 + 2)) / np.sqrt(8.0 * p0 * (p0 + 2) / n0)
    _assert_close(md["skewness"], b1p, rtol=1e-12, atol=1e-12, label="Mardia b1p")
    _assert_close(md["skewness_chi2"], skew_chi2, rtol=1e-12, atol=1e-12)
    _assert_close(md["skewness_df"], skew_df, rtol=1e-12, atol=1e-12)
    _assert_close(
        md["skewness_p_value"], float(sp_stats.chi2.sf(skew_chi2, skew_df)), rtol=1e-11, atol=1e-12
    )
    _assert_close(md["kurtosis"], b2p, rtol=1e-12, atol=1e-12, label="Mardia b2p")
    _assert_close(md["kurtosis_z"], kurt_z, rtol=1e-12, atol=1e-12)
    _assert_close(
        md["kurtosis_p_value"],
        float(2.0 * sp_stats.norm.sf(abs(kurt_z))),
        rtol=1e-11,
        atol=1e-12,
    )

    # 3. Henze-Zirkler (1990) exact formula on Iris Setosa + MVN null vs non-normal power
    hz = so.multivar.henze_zirkler_test(X0)
    beta_hz = (1.0 / np.sqrt(2.0)) * ((2 * p0 + 1) * n0 / 4.0) ** (1.0 / (p0 + 4))
    d_diag = np.diag(D_mat)
    d_pair = d_diag[:, None] + d_diag[None, :] - 2.0 * D_mat
    t_beta = (
        (1.0 / n0) * np.sum(np.exp(-0.5 * (beta_hz**2) * d_pair))
        - 2.0
        * ((1.0 + beta_hz**2) ** (-0.5 * p0))
        * np.sum(np.exp(-0.5 * (beta_hz**2 / (1.0 + beta_hz**2)) * d_diag))
        + n0 * ((1.0 + 2.0 * beta_hz**2) ** (-0.5 * p0))
    )
    _assert_close(hz["beta"], beta_hz, rtol=1e-13, atol=1e-13, label="HZ beta")
    _assert_close(hz["statistic"], t_beta, rtol=1e-12, atol=1e-12, label="HZ T_beta")
    p_hz_ref = float(sp_stats.norm.sf((np.log(t_beta) - hz["lognorm_mu"]) / hz["lognorm_sigma"]))
    _assert_close(hz["p_value"], p_hz_ref, rtol=1e-12, atol=1e-12, label="HZ lognormal p")

    # Null calibration on clean MVN vs strong power against exponential/skewed data
    rng = np.random.default_rng(202654)
    X_mvn = rng.normal(size=(250, 4))
    X_exp = rng.exponential(scale=1.0, size=(250, 4))
    md_mvn = so.multivar.mardia_normality_test(X_mvn)
    hz_mvn = so.multivar.henze_zirkler_test(X_mvn)
    md_exp = so.multivar.mardia_normality_test(X_exp)
    hz_exp = so.multivar.henze_zirkler_test(X_exp)
    assert md_mvn["skewness_p_value"] > 0.05 and md_mvn["kurtosis_p_value"] > 0.05
    assert hz_mvn["p_value"] > 0.05
    assert md_exp["skewness_p_value"] < 1e-10 and hz_exp["p_value"] < 1e-10


def test_multivar_factor_analysis_methods_rotations_scores_vs_r(tmp_path: Path) -> None:
    if not HAS_RSCRIPT:
        pytest.skip("Rscript required for ability.cov and stats::factanal oracle")

    # Construct exact sample with covariance == R datasets::ability.cov$cov
    r_res = _run_r_json(
        tmp_path,
        """
set.seed(42)
L <- chol(ability.cov$cov)
n <- 600
Z <- scale(matrix(rnorm(n * 6), nrow = n), center = TRUE, scale = FALSE)
X_ab <- Z %*% solve(chol(cov(Z))) %*% L
f_none_reg <- factanal(X_ab, factors = 2, rotation = "none", scores = "regression")
f_none_bar <- factanal(X_ab, factors = 2, rotation = "none", scores = "Bartlett")
f_vm <- factanal(X_ab, factors = 2, rotation = "varimax", scores = "regression")
f_pm <- factanal(X_ab, factors = 2, rotation = "promax", scores = "Bartlett")
cat(sprintf(
  '{"X":%s,"u":%s,"L_none":%s,"s_reg":%s,"s_bar":%s,"L_vm":%s,"L_pm":%s}\n',
  to_json_mat(X_ab),
  to_json_vec(f_none_reg$uniquenesses),
  to_json_mat(unclass(f_none_reg$loadings)),
  to_json_mat(f_none_reg$scores[1:12, ]),
  to_json_mat(f_none_bar$scores[1:12, ]),
  to_json_mat(unclass(f_vm$loadings)),
  to_json_mat(unclass(f_pm$loadings))
))
""",
    )
    X_ab = np.asarray(r_res["X"], dtype=float)
    L_r_none = np.asarray(r_res["L_none"], dtype=float)

    # 1. ML unrotated + regression & Bartlett factor scores vs R stats::factanal
    fa_reg = so.multivar.fit_factor_analysis(
        X_ab, n_factors=2, method="ml", rotation="none", score_method="regression"
    )
    fa_bar = so.multivar.fit_factor_analysis(
        X_ab, n_factors=2, method="ml", rotation="none", score_method="bartlett"
    )
    assert fa_reg["converged"] and fa_bar["converged"]
    _assert_close(fa_reg["uniquenesses"], r_res["u"], rtol=1e-4, atol=1e-4, label="FA ML uniq")
    signs = [
        1.0 if np.dot(fa_reg["loadings"][:, j], L_r_none[:, j]) >= 0 else -1.0 for j in range(2)
    ]
    _assert_close(
        fa_reg["scores"][:12] * signs,
        r_res["s_reg"],
        rtol=2e-3,
        atol=5e-4,
        label="FA regression scores vs R",
    )
    _assert_close(
        fa_bar["scores"][:12] * signs,
        r_res["s_bar"],
        rtol=2e-3,
        atol=5e-4,
        label="FA Bartlett scores vs R",
    )

    # 2. Varimax (orthogonal) & Promax (oblique) vs R stats::factanal
    fa_vm = so.multivar.fit_factor_analysis(X_ab, n_factors=2, method="ml", rotation="varimax")
    fa_pm = so.multivar.fit_factor_analysis(
        X_ab, n_factors=2, method="ml", rotation="promax", score_method="bartlett"
    )
    _assert_close(fa_vm["factor_corr"], np.eye(2), rtol=1e-12, atol=1e-12)
    assert abs(fa_pm["factor_corr"][0, 1]) > 0.30  # Promax oblique correlation between factors
    for lbl, L_so, L_ref in (
        ("varimax", fa_vm["loadings"], np.asarray(r_res["L_vm"], dtype=float)),
        ("promax", fa_pm["loadings"], np.asarray(r_res["L_pm"], dtype=float)),
    ):
        # Match columns up to permutation and sign
        best_err = np.inf
        for perm in ((0, 1), (1, 0)):
            L_p = L_so[:, perm]
            s_p = [1.0 if np.dot(L_p[:, j], L_ref[:, j]) >= 0 else -1.0 for j in range(2)]
            best_err = min(best_err, float(np.max(np.abs(L_p * s_p - L_ref))))
        assert best_err < 5e-3, f"FA {lbl} loading mismatch vs R: {best_err}"

    # 3. PAF + Oblimin and MinRes + Varimax extraction methods
    fa_paf = so.multivar.fit_factor_analysis(
        X_ab, n_factors=2, method="paf", rotation="oblimin", score_method="regression"
    )
    fa_mr = so.multivar.fit_factor_analysis(
        X_ab, n_factors=2, method="minres", rotation="varimax", score_method="bartlett"
    )
    assert fa_paf["method"] == "paf" and fa_paf["rotation"] == "oblimin"
    assert fa_mr["method"] == "minres" and fa_mr["converged"]
    assert abs(fa_paf["factor_corr"][0, 1]) > 0.25
    # Communalities + uniquenesses == 1 on correlation matrix
    _assert_close(fa_paf["communalities"] + fa_paf["uniquenesses"], np.ones(6), rtol=1e-12)
    _assert_close(fa_mr["communalities"] + fa_mr["uniquenesses"], np.ones(6), rtol=1e-12)
    _assert_close(fa_mr["uniquenesses"], r_res["u"], rtol=0.15, atol=0.05)


def test_multivar_cca_regularized_and_sas_fitness_club_vs_statsmodels() -> None:
    # 1. Classic SAS Fitness Club dataset from `statsmodels.multivariate.tests.test_cancorr`
    fitness = np.array(
        [
            [191, 36, 50, 5, 162, 60],
            [189, 37, 52, 2, 110, 60],
            [193, 38, 58, 12, 101, 101],
            [162, 35, 62, 12, 105, 37],
            [189, 35, 46, 13, 155, 58],
            [182, 36, 56, 4, 101, 42],
            [211, 38, 56, 8, 101, 38],
            [167, 34, 60, 6, 125, 40],
            [176, 31, 74, 15, 200, 40],
            [154, 33, 56, 17, 251, 250],
            [169, 34, 50, 17, 120, 38],
            [166, 33, 52, 13, 210, 115],
            [154, 34, 64, 14, 215, 105],
            [247, 46, 50, 1, 50, 50],
            [193, 36, 46, 6, 70, 31],
            [202, 37, 62, 12, 210, 120],
            [176, 37, 54, 4, 60, 25],
            [157, 32, 52, 11, 230, 80],
            [156, 33, 54, 15, 225, 73],
            [138, 33, 68, 2, 110, 43],
        ],
        dtype=float,
    )
    X_f, Y_f = fitness[:, :3], fitness[:, 3:]
    cca_f = so.multivar.fit_cca(X_f, Y_f, n_components=3)
    sm_cc = CanCorr(Y_f, X_f)
    sm_test = sm_cc.corr_test()
    _assert_close(cca_f["canonical_correlations"], sm_cc.cancorr, rtol=1e-11, atol=1e-11)
    _assert_close(
        cca_f["tests"][0]["wilks_lambda"],
        sm_test.stats_mv.loc["Wilks' lambda", "Value"],
        rtol=1e-10,
        atol=1e-10,
        label="SAS Fitness Club Wilks Lambda",
    )

    # 2. Regularized CCA (reg_x, reg_y) exact ridge-whitened SVD identity (ddof=1)
    rng = np.random.default_rng(202655)
    n = 120
    X_r = rng.normal(size=(n, 4))
    Y_r = X_r[:, :3] @ np.array(
        [[0.8, -0.2, 0.1], [0.1, 0.7, -0.3], [-0.2, 0.2, 0.6]]
    ) + rng.normal(0.0, 0.4, size=(n, 3))
    reg_x, reg_y = 0.25, 0.5
    cca_reg = so.multivar.fit_cca(X_r, Y_r, n_components=3, reg_x=reg_x, reg_y=reg_y)
    cca_0 = so.multivar.fit_cca(X_r, Y_r, n_components=3, reg_x=0.0, reg_y=0.0)

    Xc, Yc = X_r - X_r.mean(axis=0), Y_r - Y_r.mean(axis=0)
    Sxx = (Xc.T @ Xc) / (n - 1) + reg_x * np.eye(4)
    Syy = (Yc.T @ Yc) / (n - 1) + reg_y * np.eye(3)
    Sxy = (Xc.T @ Yc) / (n - 1)
    Lx, Ly = np.linalg.cholesky(Sxx), np.linalg.cholesky(Syy)
    sv_exact = np.linalg.svd(np.linalg.solve(Lx, Sxy) @ np.linalg.inv(Ly).T, compute_uv=False)
    _assert_close(
        cca_reg["canonical_correlations"],
        sv_exact,
        rtol=1e-12,
        atol=1e-12,
        label="Regularized CCA exact ridge-whitened SVD",
    )
    assert np.all(cca_reg["canonical_correlations"] < cca_0["canonical_correlations"])


def test_multivar_lda_shrinkage_qda_reg_and_gmm_cov_types_vs_sklearn() -> None:
    iris = sk_datasets.load_iris()
    X_iris, y_iris = iris.data, iris.target
    X_wine, y_wine = sk_datasets.load_wine(return_X_y=True)

    # 1. Regularized LDA (shrinkage) vs sklearn LinearDiscriminantAnalysis(solver="lsqr")
    lda_so = so.multivar.fit_lda(X_iris, y_iris, x_new=X_iris[:15], shrinkage=0.3)
    lda_sk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.3, store_covariance=True).fit(
        X_iris, y_iris
    )
    assert np.array_equal(lda_so["predictions"], lda_sk.predict(X_iris[:15]))
    _assert_close(
        lda_so["covariance"],
        lda_sk.covariance_ * (len(y_iris) / (len(y_iris) - 3)),
        rtol=1e-12,
        atol=1e-12,
        label="LDA shrinkage unbiased vs sklearn MLE cov",
    )
    _assert_close(lda_so["probabilities"], lda_sk.predict_proba(X_iris[:15]), rtol=1e-3, atol=1e-3)

    # Also test high-dimensional wine with shrinkage=0.5
    lda_w_so = so.multivar.fit_lda(X_wine, y_wine, x_new=X_wine[::10], shrinkage=0.5)
    lda_w_sk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.5).fit(X_wine, y_wine)
    assert np.mean(lda_w_so["predictions"] == lda_w_sk.predict(X_wine[::10])) >= 0.94

    # 2. Regularized QDA (reg_param) vs sklearn QuadraticDiscriminantAnalysis
    qda_so = so.multivar.fit_qda(X_iris, y_iris, x_new=X_iris[:15], reg_param=0.25)
    qda_sk = QuadraticDiscriminantAnalysis(reg_param=0.25).fit(X_iris, y_iris)
    assert np.array_equal(qda_so["predictions"], qda_sk.predict(X_iris[:15]))
    _assert_close(qda_so["probabilities"], qda_sk.predict_proba(X_iris[:15]), rtol=1e-3, atol=1e-4)

    # 3. GMM across cov_type="tied", "diag", "spherical" with x_new vs sklearn GaussianMixture
    rng = np.random.default_rng(202656)
    X_g = np.vstack(
        [
            rng.normal([-4.0, 0.0, 0.0], 0.8, size=(80, 3)),
            rng.normal([4.0, -3.0, 2.0], 0.9, size=(80, 3)),
            rng.normal([0.0, 4.0, -3.0], 0.75, size=(80, 3)),
        ]
    )
    X_g_new = rng.normal(0.0, 2.5, size=(20, 3))
    for ct in ("tied", "diag", "spherical"):
        g_so = so.multivar.fit_gmm(
            X_g,
            n_components=3,
            cov_type=ct,
            tol=1e-9,
            n_init=5,
            seed=42,
            reg_covar=1e-6,
            x_new=X_g_new,
        )
        g_sk = GaussianMixture(
            n_components=3, covariance_type=ct, tol=1e-9, n_init=5, random_state=42, reg_covar=1e-6
        ).fit(X_g)
        assert g_so["converged"] and g_so["cov_type"] == ct
        sk_ll = float(g_sk.score(X_g) * len(X_g))
        _assert_close(g_so["log_likelihood"], sk_ll, rtol=1e-7, atol=1e-6, label=f"GMM {ct} LL")
        _assert_close(
            np.sum(g_so["sample_log_likelihood"]), g_so["log_likelihood"], rtol=1e-12, atol=1e-12
        )
        assert g_so["new_labels"].shape == (20,)
        assert g_so["new_responsibilities"].shape == (20, 3)
        _assert_close(np.sum(g_so["new_responsibilities"], axis=1), np.ones(20), rtol=1e-12)
        assert g_so["icl"] >= g_so["bic"] - 1e-10


def test_multivar_sem_estimators_std_lv_sample_cov_fixed_mi_and_rmsea_ci(
    tmp_path: Path,
) -> None:
    if HAS_RSCRIPT:
        r_ab = _run_r_json(
            tmp_path,
            """
cat(sprintf(
  '{"cov":%s,"n":%s,"names":%s}\n',
  to_json_mat(ability.cov$cov),
  fmt_num(ability.cov$n.obs),
  to_json_str_vec(colnames(ability.cov$cov))
))
""",
        )
        S_ab = np.asarray(r_ab["cov"], dtype=float)
        n_ab = int(r_ab["n"])
        names = list(r_ab["names"])
    else:
        # Fallback correlation-structured covariance if Rscript is unavailable
        rng = np.random.default_rng(202657)
        n_ab = 112
        L = np.array([[0.7, 0.4], [0.2, 0.7], [0.2, 0.85], [0.1, 0.5], [0.9, 0.1], [0.8, 0.1]])
        S_ab = L @ L.T + np.diag([0.35, 0.45, 0.25, 0.7, 0.15, 0.35]) + 0.01 * np.eye(6)
        _ = rng
        names = ["general", "picture", "blocks", "maze", "reading", "vocab"]

    d_sd = np.sqrt(np.diag(S_ab))
    R_ab = S_ab / np.outer(d_sd, d_sd)
    formula = (
        "verbal =~ general + reading + vocab\n"
        "nonverbal =~ picture + blocks + maze\n"
        "verbal ~~ nonverbal"
    )

    # 1. ML, GLS, ULS, DWLS from sample_cov + n_obs
    s_ml = so.multivar.fit_sem(
        formula, sample_cov=R_ab, n_obs=n_ab, var_names=names, estimator="ml", se="expected"
    )
    s_obs = so.multivar.fit_sem(
        formula, sample_cov=R_ab, n_obs=n_ab, var_names=names, estimator="ml", se="observed"
    )
    s_gls = so.multivar.fit_sem(
        formula, sample_cov=R_ab, n_obs=n_ab, var_names=names, estimator="gls", se="expected"
    )
    s_uls = so.multivar.fit_sem(
        formula, sample_cov=R_ab, n_obs=n_ab, var_names=names, estimator="uls", se="expected"
    )
    s_dwls = so.multivar.fit_sem(
        formula, sample_cov=R_ab, n_obs=n_ab, var_names=names, estimator="dwls", se="expected"
    )
    assert all(s["converged"] for s in (s_ml, s_obs, s_gls, s_uls, s_dwls))
    assert s_ml["df"] == 8 and s_obs["se"] == "observed"

    # Exact GLS & ULS discrepancy formulas
    diff_gls = (s_gls["sample_cov"] - s_gls["implied_cov"]) @ np.linalg.inv(s_gls["sample_cov"])
    _assert_close(
        s_gls["discrepancy"], 0.5 * float(np.trace(diff_gls @ diff_gls)), rtol=1e-11, atol=1e-11
    )
    diff_uls = s_uls["sample_cov"] - s_uls["implied_cov"]
    _assert_close(
        s_uls["discrepancy"], 0.5 * float(np.trace(diff_uls @ diff_uls)), rtol=1e-11, atol=1e-11
    )
    # Observed vs Expected SEs are close under ML
    _assert_close(s_obs["chi2"], s_ml["chi2"], rtol=1e-11, atol=1e-11)
    se_exp = np.array([r["se"] for r in s_ml["params"] if r["free"]])
    se_obs = np.array([r["se"] for r in s_obs["params"] if r["free"]])
    assert np.all(se_obs > 0.0)
    _assert_close(se_obs, se_exp, rtol=0.25, atol=0.02)

    # 2. std_lv=True fixes latent variances to 1.0 with invariant chi2 & implied_cov
    s_std = so.multivar.fit_sem(
        formula, sample_cov=R_ab, n_obs=n_ab, var_names=names, estimator="ml", std_lv=True
    )
    assert s_std["converged"]
    _assert_close(s_std["chi2"], s_ml["chi2"], rtol=1e-9, atol=1e-9)
    _assert_close(s_std["implied_cov"], s_ml["implied_cov"], rtol=1e-7, atol=1e-7)
    lv_vars = [
        r
        for r in s_std["params"]
        if r["op"] == "~~" and r["lhs"] == r["rhs"] in ("verbal", "nonverbal")
    ]
    assert len(lv_vars) == 2 and all(
        not r["free"] and abs(r["estimate"] - 1.0) < 1e-12 for r in lv_vars
    )

    # 3. Fixed parameter constraint increases df by 1 and holds estimate fixed
    formula_fix = (
        "verbal =~ 1*general + 0.8*reading + vocab\n"
        "nonverbal =~ picture + blocks + maze\n"
        "verbal ~~ nonverbal"
    )
    s_fix = so.multivar.fit_sem(
        formula_fix, sample_cov=R_ab, n_obs=n_ab, var_names=names, estimator="ml"
    )
    assert s_fix["converged"] and s_fix["df"] == 9
    fixed_row = next(r for r in s_fix["params"] if r["lhs"] == "verbal" and r["rhs"] == "reading")
    assert not fixed_row["free"] and abs(fixed_row["estimate"] - 0.8) < 1e-12

    # 4. Exact 90% RMSEA CI via noncentral chi-square inversion
    chi2_obs, df_m = s_ml["chi2"], s_ml["df"]
    lam_lo = df_m * (n_ab - 1) * (s_ml["rmsea_ci_lower"] ** 2)
    lam_hi = df_m * (n_ab - 1) * (s_ml["rmsea_ci_upper"] ** 2)
    if s_ml["rmsea_ci_lower"] > 0.0:
        _assert_close(sp_stats.ncx2.cdf(chi2_obs, df_m, lam_lo), 0.95, rtol=1e-8, atol=1e-8)
    _assert_close(sp_stats.ncx2.cdf(chi2_obs, df_m, lam_hi), 0.05, rtol=1e-8, atol=1e-8)

    # 5. Modification Indices detect omitted cross-loading `nonverbal =~ general` on ability.cov
    top_mi = max(s_ml["modification_indices"], key=lambda m: m["mi"])
    assert top_mi["mi"] > 10.0
    s_freed = so.multivar.fit_sem(
        formula + f"\n{top_mi['lhs']} {top_mi['op']} {top_mi['rhs']}",
        sample_cov=R_ab,
        n_obs=n_ab,
        var_names=names,
        estimator="ml",
    )
    assert s_freed["converged"] and (s_ml["chi2"] - s_freed["chi2"]) > 10.0


def test_multivar_copulas_student_t_joe_indep_itau_and_c_d_vines() -> None:
    rng = np.random.default_rng(202658)
    d_c = 3
    df_true = 5.0
    corr_true = np.array([[1.0, 0.72, 0.42], [0.72, 1.0, 0.62], [0.42, 0.62, 1.0]])
    g_z = rng.multivariate_normal(np.zeros(d_c), corr_true, size=700)
    t_samp = g_z / np.sqrt(rng.chisquare(df_true, size=700)[:, None] / df_true)
    u_mat = so.multivar.pseudo_observations(t_samp)

    # 1. Multivariate Student-t copula exact log-likelihood, parameter recovery, and sampling
    tcop = so.multivar.fit_student_t_copula(u_mat, n_samples=150, seed=42)
    nu_f, R_f = tcop["df"], tcop["corr"]
    qt = sp_stats.t.ppf(u_mat, df=nu_f)
    _, logdet_r = np.linalg.slogdet(R_f)
    quad = np.einsum("ij,jk,ik->i", qt, np.linalg.inv(R_f), qt)
    log_mv_t = (
        gammaln(0.5 * (nu_f + d_c))
        - gammaln(0.5 * nu_f)
        - 0.5 * d_c * np.log(nu_f * np.pi)
        - 0.5 * logdet_r
        - 0.5 * (nu_f + d_c) * np.log1p(quad / nu_f)
    )
    ll_t_exact = float(np.sum(log_mv_t - np.sum(sp_stats.t.logpdf(qt, df=nu_f), axis=1)))
    _assert_close(tcop["log_likelihood"], ll_t_exact, rtol=1e-10, atol=1e-10, label="t-copula LL")
    assert 2.5 < nu_f < 12.0
    _assert_close(R_f, corr_true, rtol=0.12, atol=0.08)
    assert tcop["samples"].shape == (150, 3)
    assert np.all((tcop["samples"] > 0.0) & (tcop["samples"] < 1.0))

    # 2. Bivariate copulas: independence, student_t, joe with method="mle" AND "itau"
    u, v = u_mat[:, 0], u_mat[:, 1]
    emp_tau = float(sp_stats.kendalltau(u, v).statistic)

    for meth in ("mle", "itau"):
        bc_ind = so.multivar.fit_bivariate_copula(u, v, family="independence", method=meth)
        _assert_close(bc_ind["log_likelihood"], 0.0, rtol=0.0, atol=1e-14)
        _assert_close(bc_ind["kendall_tau"], 0.0, rtol=0.0, atol=1e-14)

        bc_t = so.multivar.fit_bivariate_copula(u, v, family="student_t", method=meth)
        rho_t, df_t = bc_t["params"]["rho"], bc_t["params"]["df"]
        _assert_close(bc_t["kendall_tau"], (2.0 / np.pi) * np.arcsin(rho_t), rtol=1e-11)
        td_t = float(
            2.0
            * sp_stats.t.cdf(-np.sqrt((df_t + 1.0) * (1.0 - rho_t) / (1.0 + rho_t)), df=df_t + 1)
        )
        _assert_close(bc_t["tail_dep_lower"], td_t, rtol=1e-11, atol=1e-11)
        _assert_close(bc_t["tail_dep_upper"], td_t, rtol=1e-11, atol=1e-11)
        if meth == "itau":
            _assert_close(bc_t["kendall_tau"], emp_tau, rtol=1e-6, atol=1e-6)

        bc_joe = so.multivar.fit_bivariate_copula(u, v, family="joe", method=meth)
        th_j = bc_joe["params"]["theta"]
        ub, vb = 1.0 - u, 1.0 - v
        a_j = ub**th_j + vb**th_j - (ub**th_j) * (vb**th_j)
        ll_joe = float(
            np.sum(
                (1.0 / th_j - 2.0) * np.log(a_j)
                + (th_j - 1.0) * (np.log(ub) + np.log(vb))
                + np.log(th_j - 1.0 + a_j)
            )
        )
        _assert_close(bc_joe["log_likelihood"], ll_joe, rtol=1e-10, atol=1e-10, label="Joe LL")
        _assert_close(bc_joe["tail_dep_lower"], 0.0, rtol=0.0, atol=1e-14)
        _assert_close(bc_joe["tail_dep_upper"], 2.0 - 2.0 ** (1.0 / th_j), rtol=1e-12)
        if meth == "itau":
            _assert_close(bc_joe["kendall_tau"], emp_tau, rtol=1e-4, atol=1e-4)

    # 3. C-Vine & D-Vine copulas with criterion="bic"
    for struct in ("c_vine", "d_vine"):
        vn = so.multivar.fit_vine_copula(
            u_mat, structure=struct, criterion="bic", n_samples=120, seed=42
        )
        assert vn["structure"] == struct and vn["criterion"] == "bic"
        _assert_close(
            vn["bic"],
            np.log(len(u_mat)) * vn["n_params"] - 2.0 * vn["log_likelihood"],
            rtol=1e-10,
        )
        assert vn["samples"].shape == (120, 3)
        assert np.all((vn["samples"] > 0.0) & (vn["samples"] < 1.0))


def test_multivar_evt_pwm_return_levels_mrl_hill_and_pickands() -> None:
    rng = np.random.default_rng(202659)

    # 1. GEV PWM exact unbiased transcendental equation + MLE delta-method return-level SE & CI
    gev_x = sp_stats.genextreme.rvs(c=-0.15, loc=10.0, scale=2.5, size=500, random_state=42)
    gev_pwm = so.multivar.fit_gev(gev_x, method="pwm", return_periods=[10.0, 50.0, 100.0])
    xs = np.sort(gev_x)
    m = len(xs)
    j = np.arange(m, dtype=float)
    b0 = float(np.mean(xs))
    b1 = float(np.mean(xs * j / (m - 1.0)))
    b2 = float(np.mean(xs * j * (j - 1.0) / ((m - 1.0) * (m - 2.0))))
    k_fit = -gev_pwm["shape"]
    _assert_close(
        (3.0 * b2 - b0) / (2.0 * b1 - b0),
        (1.0 - 3.0 ** (-k_fit)) / (1.0 - 2.0 ** (-k_fit)),
        rtol=1e-11,
        atol=1e-11,
        label="GEV PWM exact transcendental eq",
    )
    g1k = float(np.exp(gammaln(1.0 + k_fit)))
    sig_pwm = (2.0 * b1 - b0) * k_fit / (g1k * (1.0 - 2.0 ** (-k_fit)))
    mu_pwm = b0 + sig_pwm * (g1k - 1.0) / k_fit
    _assert_close(gev_pwm["scale"], sig_pwm, rtol=1e-11, atol=1e-11)
    _assert_close(gev_pwm["loc"], mu_pwm, rtol=1e-11, atol=1e-11)

    gev_mle = so.multivar.fit_gev(gev_x, method="mle", return_periods=[50.0])
    rl_gev = gev_mle["return_levels"][0]
    mu_g, sig_g, xi_g = gev_mle["loc"], gev_mle["scale"], gev_mle["shape"]
    yp = -np.log(1.0 - 1.0 / 50.0)
    zp_exact = mu_g - (sig_g / xi_g) * (1.0 - yp ** (-xi_g))
    grad_z = np.array(
        [
            1.0,
            -(1.0 - yp ** (-xi_g)) / xi_g,
            (sig_g / (xi_g**2)) * (1.0 - yp ** (-xi_g))
            - (sig_g / xi_g) * (yp ** (-xi_g)) * np.log(yp),
        ]
    )
    se_gev_exact = float(np.sqrt(grad_z @ gev_mle["vcov"] @ grad_z))
    z_crit = float(sp_stats.norm.ppf(0.975))
    _assert_close(rl_gev["level"], zp_exact, rtol=1e-12, atol=1e-12, label="GEV RL level")
    _assert_close(rl_gev["std_err"], se_gev_exact, rtol=1e-12, atol=1e-12, label="GEV RL SE")
    _assert_close(rl_gev["ci_lower"], zp_exact - z_crit * se_gev_exact, rtol=1e-12)
    _assert_close(rl_gev["ci_upper"], zp_exact + z_crit * se_gev_exact, rtol=1e-12)

    # 2. GPD PWM exact Hosking-Wallis unbiased formula + Coles Eq. (4.15) 3-param RL SE
    gpd_exc = sp_stats.genpareto.rvs(c=0.20, loc=0.0, scale=1.5, size=500, random_state=42)
    u_thr = 3.0
    gpd_x = np.concatenate([rng.uniform(0.0, u_thr, size=300), u_thr + gpd_exc])
    gpd_pwm = so.multivar.fit_gpd(gpd_x, threshold=u_thr, method="pwm", return_periods=[10.0, 50.0])
    ys = np.sort(gpd_exc)
    ny = len(ys)
    a0 = float(np.mean(ys))
    a1 = float(np.mean(ys * (1.0 - np.arange(ny, dtype=float) / (ny - 1.0))))
    xi_gpd_ref = 2.0 - a0 / (a0 - 2.0 * a1)
    sig_gpd_ref = 2.0 * a0 * a1 / (a0 - 2.0 * a1)
    _assert_close(gpd_pwm["scale"], sig_gpd_ref, rtol=1e-12, atol=1e-12, label="GPD PWM scale")
    _assert_close(gpd_pwm["shape"], xi_gpd_ref, rtol=1e-12, atol=1e-12, label="GPD PWM shape")

    gpd_mle = so.multivar.fit_gpd(gpd_x, threshold=u_thr, method="mle", return_periods=[50.0])
    rl_gpd = gpd_mle["return_levels"][0]
    sig_m, xi_m, zeta = gpd_mle["scale"], gpd_mle["shape"], gpd_mle["exceed_rate"]
    m_p = 50.0
    a_m = m_p * zeta
    xm_exact = u_thr + (sig_m / xi_m) * (a_m**xi_m - 1.0)
    grad_g = np.array(
        [
            (a_m**xi_m - 1.0) / xi_m,
            (sig_m / xi_m) * (a_m**xi_m) * np.log(a_m) - (sig_m / (xi_m**2)) * (a_m**xi_m - 1.0),
        ]
    )
    d_zeta = sig_m * (m_p**xi_m) * (zeta ** (xi_m - 1.0))
    se_gpd_exact = float(
        np.sqrt(grad_g @ gpd_mle["vcov"] @ grad_g + (d_zeta**2) * zeta * (1.0 - zeta) / len(gpd_x))
    )
    _assert_close(rl_gpd["level"], xm_exact, rtol=1e-12, atol=1e-12, label="GPD RL level")
    _assert_close(rl_gpd["std_err"], se_gpd_exact, rtol=1e-11, atol=1e-11, label="GPD RL 3p SE")

    # 3. Mean Residual Life, Hill (1975), and Pickands (1975) exact closed-form formulas
    x_par = (1.0 - rng.uniform(size=2000)) ** (-1.0 / 2.5)  # Pareto(alpha=2.5 => gamma=0.4)
    thr_grid = np.array([1.2, 1.5, 2.0, 2.5])
    mrl = so.multivar.mean_residual_life(x_par, thr_grid)
    me_ref = np.array([np.mean(x_par[x_par > u] - u) for u in thr_grid])
    se_ref = np.array(
        [np.std(x_par[x_par > u] - u, ddof=1) / np.sqrt(np.sum(x_par > u)) for u in thr_grid]
    )
    _assert_close(mrl["mean_excess"], me_ref, rtol=1e-12, atol=1e-12, label="MRL mean excess")
    _assert_close(mrl["std_err"], se_ref, rtol=1e-12, atol=1e-12, label="MRL SE")
    assert np.all(np.diff(mrl["mean_excess"]) > 0.0)  # Heavy-tailed Pareto has increasing MRL

    k_h = 200
    hill = so.multivar.hill_estimator(x_par, k=k_h)
    xs_desc = np.sort(x_par)[::-1]
    gamma_h = float(np.mean(np.log(xs_desc[:k_h] / xs_desc[k_h])))
    _assert_close(hill["gamma"], gamma_h, rtol=1e-13, atol=1e-13, label="Hill gamma")
    _assert_close(hill["tail_alpha"], 1.0 / gamma_h, rtol=1e-13, atol=1e-13)
    _assert_close(hill["std_err"], gamma_h / np.sqrt(k_h), rtol=1e-13, atol=1e-13)
    assert abs(hill["gamma"] - 0.4) < 0.08

    k_p = 150
    pick = so.multivar.pickands_estimator(x_par, k=k_p)
    gamma_p = float(
        np.log(
            (xs_desc[k_p - 1] - xs_desc[2 * k_p - 1])
            / (xs_desc[2 * k_p - 1] - xs_desc[4 * k_p - 1])
        )
        / np.log(2.0)
    )
    _assert_close(pick["gamma"], gamma_p, rtol=1e-13, atol=1e-13, label="Pickands gamma")
    # Also verify Pickands captures negative tail index on bounded Uniform(0, 1) (gamma = -1)
    x_unif = rng.uniform(0.0, 1.0, size=2000)
    pick_u = so.multivar.pickands_estimator(x_unif, k=120)
    assert -1.5 < pick_u["gamma"] < -0.5


def test_multivar_bug_factor_analysis_ignores_max_iter() -> None:
    X_iris = sk_datasets.load_iris().data
    fa = so.multivar.fit_factor_analysis(X_iris, n_factors=2, method="paf", max_iter=1)
    assert fa["iterations"] <= 1


# =============================================================================
# C. Bayesian PPL, Presets, Samplers & Diagnostics (`so.bayes` vs `pymc` & `arviz`)
# =============================================================================


def test_bayes_linear_regression_preset_priors_and_mass_matrices_vs_pymc() -> None:
    rng = np.random.default_rng(202660)
    n, p = 120, 2
    X = rng.normal(size=(n, p))
    y = 0.7 + X @ np.array([1.4, -0.9]) + rng.normal(0.0, 0.85, size=n)

    # 1. HalfCauchy sigma_prior + dense mass_matrix vs live PyMC
    res_hc = so.bayes.bayesian_linear_regression(
        X,
        y,
        fit_intercept=True,
        beta_prior_sd=3.0,
        intercept_prior_sd=5.0,
        sigma_prior="half_cauchy",
        sigma_prior_scale=2.5,
        n_draws=600,
        n_warmup=500,
        n_chains=2,
        mass_matrix="dense",
        seed=42,
    )
    assert res_hc["n_divergences"] == 0
    assert np.all(res_hc["bfmi"] > 0.3)
    assert "elpd_loo" in res_hc["psis_loo"] and "elpd_waic" in res_hc["waic"]

    with pm.Model():
        pm_a = pm.Normal("intercept", 0.0, 5.0)
        pm_b = pm.Normal("beta", 0.0, 3.0, shape=p)
        pm_s = pm.HalfCauchy("sigma", 2.5)
        pm.Normal("y", mu=pm_a + pm.math.dot(X, pm_b), sigma=pm_s, observed=y)
        id_pm = pm.sample(
            draws=600,
            tune=500,
            chains=2,
            cores=2,
            random_seed=42,
            progressbar=False,
            compile_kwargs={"mode": "FAST_COMPILE"},
        )

    summ_hc = {r["name"]: r for r in res_hc["summary"]}
    pm_pairs = [
        ("intercept", id_pm.posterior["intercept"].values),
        ("beta[0]", id_pm.posterior["beta"].values[:, :, 0]),
        ("beta[1]", id_pm.posterior["beta"].values[:, :, 1]),
        ("sigma", id_pm.posterior["sigma"].values),
    ]
    for name, pm_arr in pm_pairs:
        row = summ_hc[name]
        assert row["r_hat"] < 1.02, f"R-hat too high for {name}"
        assert abs(row["mean"] - float(np.mean(pm_arr))) < max(0.035, 5.0 * row["mcse_mean"]), name
        assert abs(row["sd"] - float(np.std(pm_arr, ddof=1))) < max(0.03, 5.0 * row["mcse_sd"]), (
            name
        )

    # 2. HalfNormal sigma_prior + unit mass_matrix + fit_intercept=False
    y_ni = X @ np.array([1.4, -0.9]) + rng.normal(0.0, 0.85, size=n)
    res_ni = so.bayes.bayesian_linear_regression(
        X,
        y_ni,
        fit_intercept=False,
        sigma_prior="half_normal",
        sigma_prior_scale=3.0,
        n_draws=500,
        n_warmup=400,
        n_chains=2,
        mass_matrix="unit",
        seed=42,
    )
    assert res_ni["n_divergences"] == 0
    names_ni = [r["name"] for r in res_ni["summary"]]
    assert "intercept" not in names_ni
    assert all(r["r_hat"] < 1.02 for r in res_ni["summary"])


def test_bayes_factor_and_savage_dickey_bf_exact_conjugate() -> None:
    # 1. Exact conjugate Normal-Normal marginal likelihood ratio:
    #    M0: mu = 0; M1: mu ~ N(0, s0^2), y_i ~ N(mu, sigma^2)
    rng = np.random.default_rng(202661)
    n, s0, sigma = 40, 2.0, 1.2
    y = rng.normal(loc=0.55, scale=sigma, size=n)

    log_z_0 = float(np.sum(sp_stats.norm.logpdf(y, loc=0.0, scale=sigma)))
    logdet_c = (n - 1) * np.log(sigma**2) + np.log(sigma**2 + n * s0**2)
    quad_c = float(
        np.sum(y**2) / sigma**2 - (s0**2 / (sigma**2 * (sigma**2 + n * s0**2))) * (np.sum(y) ** 2)
    )
    log_z_1 = float(-0.5 * (n * np.log(2.0 * np.pi) + logdet_c + quad_c))

    bf = so.bayes.bayes_factor(log_z_1, log_z_0)
    _assert_close(bf["log_bf_10"], log_z_1 - log_z_0, rtol=1e-13, atol=1e-13)
    _assert_close(bf["bf_10"], np.exp(log_z_1 - log_z_0), rtol=1e-12, atol=1e-12)
    _assert_close(bf["bf_01"], np.exp(log_z_0 - log_z_1), rtol=1e-12, atol=1e-12)
    assert isinstance(bf["evidence"], str) and len(bf["evidence"]) > 0

    # Verify Kass-Raftery symmetry on equal & reversed evidence
    bf_eq = so.bayes.bayes_factor(-5.0, -5.0)
    _assert_close(bf_eq["bf_10"], 1.0, rtol=1e-14)
    bf_rev = so.bayes.bayes_factor(-15.0, -10.0)
    _assert_close(bf_rev["bf_10"] * bf_rev["bf_01"], 1.0, rtol=1e-14)

    # 2. Savage-Dickey density ratio == exact analytical conjugate BF_10 = p(0) / p(0 | y)
    post_var = 1.0 / (1.0 / s0**2 + n / sigma**2)
    post_sd = float(np.sqrt(post_var))
    post_mean = float(post_var * (np.sum(y) / sigma**2))
    prior_at_0 = float(sp_stats.norm.pdf(0.0, loc=0.0, scale=s0))
    exact_post_at_0 = float(sp_stats.norm.pdf(0.0, loc=post_mean, scale=post_sd))
    exact_bf10 = prior_at_0 / exact_post_at_0
    _assert_close(exact_bf10, bf["bf_10"], rtol=1e-11, atol=1e-11, label="Analytic SD == Z1/Z0")

    post_draws = rng.normal(loc=post_mean, scale=post_sd, size=25000)
    sd_res = so.bayes.savage_dickey_bf(post_draws, prior_at_0, null_value=0.0)
    _assert_close(sd_res["null_value"], 0.0, rtol=0.0, atol=0.0)
    _assert_close(sd_res["prior_density"], prior_at_0, rtol=1e-14)
    _assert_close(sd_res["posterior_density"], exact_post_at_0, rtol=0.08, atol=0.02)
    _assert_close(sd_res["bf_10"], exact_bf10, rtol=0.10, atol=0.10)
    _assert_close(sd_res["log_bf_10"], np.log(sd_res["bf_10"]), rtol=1e-12)
    _assert_close(sd_res["bf_10"] * sd_res["bf_01"], 1.0, rtol=1e-12)


def test_bayes_all_samplers_centered_hierarchical_and_predictive_checks() -> None:
    rng = np.random.default_rng(202662)
    n, mu0, s0, sigma = 40, 0.0, 3.0, 1.2
    y = rng.normal(loc=2.5, scale=sigma, size=n)

    post_var = 1.0 / (1.0 / s0**2 + n / sigma**2)
    post_sd = float(np.sqrt(post_var))
    post_mean = float(post_var * (mu0 / s0**2 + np.sum(y) / sigma**2))
    logdet_c = (n - 1) * np.log(sigma**2) + np.log(sigma**2 + n * s0**2)
    quad_c = float(
        np.sum((y - mu0) ** 2) / sigma**2
        - (s0**2 / (sigma**2 * (sigma**2 + n * s0**2))) * (np.sum(y - mu0) ** 2)
    )
    exact_log_z = float(-0.5 * (n * np.log(2.0 * np.pi) + logdet_c + quad_c))

    # 1. HMC, Slice, Metropolis, NUTS (unit & dense), SMC(kernel="hmc"), Prior & Posterior Predictive
    with Model() as m:
        mu = m.normal("mu", mu0, s0)
        m.observe_normal("y", mu, sigma, y)
        # Non-resonant n_leapfrog=7 avoids 1D static-HMC periodic U-turn resonance
        id_hmc = m.sample_hmc(n_draws=600, n_warmup=400, n_chains=2, n_leapfrog=7, seed=42)
        id_slc = m.sample_slice(n_draws=500, n_warmup=250, n_chains=2, seed=42)
        id_mh = m.sample_metropolis(n_draws=900, n_warmup=600, n_chains=2, seed=42)
        id_nu = m.sample_nuts(n_draws=600, n_warmup=400, n_chains=2, mass_matrix="unit", seed=42)
        id_nd = m.sample_nuts(n_draws=600, n_warmup=400, n_chains=2, mass_matrix="dense", seed=42)
        smc_hmc = m.sample_smc(n_particles=700, n_chains=2, kernel="hmc", n_steps=3, seed=42)
        pp_prior = m.sample_prior_predictive(n_draws=1500, seed=42)
        pp_post = m.sample_posterior_predictive(id_nu, seed=42)

    for label, idt in (
        ("HMC", id_hmc),
        ("Slice", id_slc),
        ("Metropolis", id_mh),
        ("NUTS-unit", id_nu),
        ("NUTS-dense", id_nd),
    ):
        row = idt.summary()[0]
        assert row["r_hat"] < 1.02, f"{label} r_hat={row['r_hat']}"
        assert abs(row["mean"] - post_mean) < max(0.03, 5.0 * row["mcse_mean"]), label
        assert abs(row["sd"] - post_sd) < 0.03, label

    # SMC with HMC rejuvenation kernel recovers log marginal likelihood & posterior mean
    assert abs(smc_hmc["log_marginal_likelihood"] - exact_log_z) < 0.30
    assert abs(float(np.mean(smc_hmc["idata"].posterior()["mu"])) - post_mean) < 0.04

    # Exact prior predictive (mean=mu0, sd=sqrt(s0^2 + sigma^2)) & posterior predictive checks
    assert pp_prior["obs_draws"].shape == (1500, n)
    assert abs(float(np.mean(pp_prior["obs_draws"])) - mu0) < 0.25
    assert abs(float(np.std(pp_prior["obs_draws"])) - np.sqrt(s0**2 + sigma**2)) < 0.20
    assert pp_post["obs_draws"].shape == (1200, n)
    assert abs(float(np.mean(pp_post["obs_draws"])) - post_mean) < 0.08
    assert abs(float(np.std(pp_post["obs_draws"])) - np.sqrt(sigma**2 + post_var)) < 0.06

    # 2. Centered hierarchical Normal model vs non-centered on strong-signal groups
    y_h = np.array([15.0, 2.0, -8.0, 10.0, -5.0, 20.0])
    s_h = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
    h_cen = so.bayes.fit_hierarchical_normal(
        y_h, s_h, centered=True, n_draws=600, n_warmup=500, n_chains=2, target_accept=0.9, seed=42
    )
    h_nc = so.bayes.fit_hierarchical_normal(
        y_h, s_h, centered=False, n_draws=600, n_warmup=500, n_chains=2, target_accept=0.9, seed=42
    )
    assert h_cen["n_divergences"] <= 2 and h_nc["n_divergences"] == 0
    assert all(r["r_hat"] < 1.02 for r in h_cen["summary"])
    map_c = {r["name"]: r for r in h_cen["summary"]}
    map_n = {r["name"]: r for r in h_nc["summary"]}
    for name in ("mu", "tau", "theta[0]", "theta[2]", "theta[5]"):
        assert abs(map_c[name]["mean"] - map_n[name]["mean"]) < max(
            0.5, 6.0 * (map_c[name]["mcse_mean"] + map_n[name]["mcse_mean"])
        ), name


def test_bayes_compare_models_pseudo_bma_and_idata_surface_vs_arviz() -> None:
    rng = np.random.default_rng(202663)

    # 1. compare_models(method="pseudo_bma" & "pseudo_bma_bb") vs arviz.compare
    ll_a = np.zeros((4, 400, 60))
    ll_b = np.zeros((4, 400, 60))
    ll_a[:, :, :35] = rng.normal(-0.8, 0.2, size=(4, 400, 35))
    ll_a[:, :, 35:] = rng.normal(-1.6, 0.2, size=(4, 400, 25))
    ll_b[:, :, :35] = rng.normal(-1.6, 0.2, size=(4, 400, 35))
    ll_b[:, :, 35:] = rng.normal(-0.8, 0.2, size=(4, 400, 25))
    dt_a = az.from_dict(
        {"posterior": {"x": rng.normal(size=(4, 400))}, "log_likelihood": {"y": ll_a}}
    )
    dt_b = az.from_dict(
        {"posterior": {"x": rng.normal(size=(4, 400))}, "log_likelihood": {"y": ll_b}}
    )

    cmp_pbma = so.bayes.compare_models({"mA": ll_a, "mB": ll_b}, method="pseudo_bma")
    az_pbma = az.compare({"mA": dt_a, "mB": dt_b}, method="pseudo-BMA", round_to=6)
    w_pbma = {r["name"]: r["weight"] for r in cmp_pbma["rows"]}
    for name in ("mA", "mB"):
        _assert_close(w_pbma[name], float(az_pbma.loc[name, "weight"]), rtol=1e-3, atol=1e-3)

    cmp_bb = so.bayes.compare_models(
        {"mA": ll_a, "mB": ll_b}, method="pseudo_bma_bb", n_boot=2000, seed=42
    )
    az_bb = az.compare({"mA": dt_a, "mB": dt_b}, method="BB-pseudo-BMA", round_to=6)
    w_bb = {r["name"]: r["weight"] for r in cmp_bb["rows"]}
    _assert_close(sum(w_bb.values()), 1.0, rtol=1e-12)
    for name in ("mA", "mB"):
        _assert_close(w_bb[name], float(az_bb.loc[name, "weight"]), rtol=0.10, atol=0.05)

    # 2. Model.current(), direct ModelBuilder, InferenceData surface & compare_models(InferenceData)
    with pytest.raises(RuntimeError, match="No active"):
        Model.current()

    y_obs = rng.normal(1.0, 1.0, size=25)
    with Model() as m1:
        assert Model.current() is m1
        mu1 = m1.normal("mu", 0.0, 3.0)
        m1.observe_normal("y", mu1, 1.0, y_obs)
        id1 = m1.sample_nuts(n_draws=300, n_warmup=200, n_chains=2, seed=42)

    mb2 = so.bayes.ModelBuilder()
    mu2 = mb2.normal("mu", 0.0, 3.0)
    sig2 = mb2.half_normal("sig", 2.0)
    mb2.observe_normal("y", mu2, sig2, y_obs)
    cm2 = mb2.compile()
    assert cm2.unconstrained_dim == 2 and cm2.n_obs == 25
    id2 = cm2.sample_nuts(n_draws=300, n_warmup=200, n_chains=2, seed=42)

    assert id2.n_chains == 2 and id2.n_draws == 300 and id2.n_warmup == 200
    assert id2.unconstrained_dim == 2 and id2.param_names == ["mu", "sig"]
    assert id2.posterior_array().shape == (2, 300, 2)
    assert id2.unconstrained_array().shape == (2, 300, 2)
    assert id2.log_likelihood().shape == (2, 300, 25)
    # Constrained sigma == exp(unconstrained log_sigma)
    _assert_close(
        id2.posterior_array()[:, :, 1], np.exp(id2.unconstrained_array()[:, :, 1]), rtol=1e-13
    )
    # InferenceData.waic() & bfmi() match standalone functions identically
    _assert_close(
        id2.waic()["elpd_waic"],
        so.bayes.waic(id2.log_likelihood())["elpd_waic"],
        rtol=1e-13,
        atol=1e-13,
    )
    _assert_close(id2.bfmi(), so.bayes.bfmi(id2.sample_stats()["energy"]), rtol=1e-13, atol=1e-13)

    cmp_id = so.bayes.compare_models({"fixed_sd": id1, "est_sd": id2}, method="stacking")
    assert len(cmp_id["rows"]) == 2
    _assert_close(sum(r["weight"] for r in cmp_id["rows"]), 1.0, rtol=1e-10)


def test_bayes_eval_logp_and_grad_vs_pymc_and_finite_differences() -> None:
    rng = np.random.default_rng(202664)

    # 1. Exact parity against live PyMC compiled logp & dlogp to < 1e-10!
    X_lr = rng.normal(size=(30, 2))
    y_lr = 0.5 + X_lr @ np.array([1.2, -0.8]) + rng.normal(0.0, 0.7, size=30)
    with Model() as m_so:
        a_so = m_so.normal("a", 0.0, 3.0)
        b_so = m_so.normal_vec("b", 2, 0.0, 2.0)
        s_so = m_so.half_normal("s", 2.0)
        m_so.observe_linear_normal("y", X_lr, b_so, s_so, y_lr, intercept=a_so)
    with pm.Model() as m_pm:
        pm_a = pm.Normal("a", 0.0, 3.0)
        pm_b = pm.Normal("b", 0.0, 2.0, shape=2)
        pm_s = pm.HalfNormal("s", 2.0)
        pm.Normal("y", mu=pm_a + pm.math.dot(X_lr, pm_b), sigma=pm_s, observed=y_lr)

    z_lr = np.array([0.4, 1.1, -0.7, -0.3])
    lp_so, g_so = m_so.eval_logp_and_grad(z_lr)
    _assert_close(lp_so, m_so.eval_logp(z_lr), rtol=1e-14, atol=1e-14)
    sig_lr = float(np.exp(z_lr[3]))
    lp_scipy = float(
        sp_stats.norm.logpdf(z_lr[0], loc=0.0, scale=3.0)
        + sp_stats.norm.logpdf(z_lr[1:3], loc=0.0, scale=2.0).sum()
        + sp_stats.halfnorm.logpdf(sig_lr, scale=2.0)
        + z_lr[3]
        + sp_stats.norm.logpdf(y_lr, loc=z_lr[0] + X_lr @ z_lr[1:3], scale=sig_lr).sum()
    )
    _assert_close(lp_so, lp_scipy, rtol=1e-13, atol=1e-13, label="Linear-Normal logp vs SciPy")
    pt = {"a": z_lr[0], "b": z_lr[1:3], "s_log__": z_lr[3]}
    lp_pm = float(m_pm.compile_logp(mode="FAST_COMPILE")(pt))
    g_pm = np.asarray(m_pm.compile_dlogp(mode="FAST_COMPILE")(pt), dtype=float).ravel()
    # PyMC 6.3.x evaluates Normal/HalfNormal log-constants (e.g. ln 2) in float32 (~2e-9/term),
    # while gradients match to 1e-12; relax only PyMC logp tolerance on PyMC < 6.5.
    pymc_ver = tuple(int(part) for part in pm.__version__.split(".")[:2])
    pymc_lp_tol = 1e-7 if pymc_ver < (6, 5) else 1e-10
    _assert_close(
        lp_so, lp_pm, rtol=pymc_lp_tol, atol=pymc_lp_tol, label="Linear-Normal logp vs PyMC"
    )
    _assert_close(g_so, g_pm, rtol=1e-11, atol=1e-11, label="Linear-Normal dlogp vs PyMC")

    # 2. ALL 10 scalar priors: exact analytical logpdf + bijector Jacobian & FD gradient
    with Model() as m_pr:
        m_pr.student_t("st", 4.0, 1.0, 2.0)
        m_pr.cauchy("ca", -0.5, 1.5)
        m_pr.half_cauchy("hc", 2.5)
        m_pr.exponential("ex", 1.7)
        m_pr.gamma("ga", 3.0, 2.0)
        m_pr.inverse_gamma("ig", 3.5, 2.5)
        m_pr.beta("be", 2.0, 5.0)
        m_pr.log_normal("ln", 0.3, 0.8)
        m_pr.uniform("un", -2.0, 3.0)
        m_pr.laplace("la", 0.2, 1.3)

    z_pr = np.array([0.5, -0.4, 0.3, -0.2, 0.6, -0.1, 0.4, -0.3, 0.2, 0.7])
    lp_pr, g_pr = m_pr.eval_logp_and_grad(z_pr)
    c_pr = m_pr.constrain_draw(z_pr)
    x_hc, x_ex, x_ga, x_ig = np.exp(z_pr[2]), np.exp(z_pr[3]), np.exp(z_pr[4]), np.exp(z_pr[5])
    x_be, x_ln = float(expit(z_pr[6])), float(np.exp(z_pr[7]))
    p_un = float(expit(z_pr[8]))
    x_un = -2.0 + 5.0 * p_un
    _assert_close(
        c_pr,
        [z_pr[0], z_pr[1], x_hc, x_ex, x_ga, x_ig, x_be, x_ln, x_un, z_pr[9]],
        rtol=1e-13,
        atol=1e-13,
        label="Scalar priors constrain_draw",
    )
    exact_lp_pr = (
        sp_stats.t.logpdf(z_pr[0], df=4.0, loc=1.0, scale=2.0)
        + sp_stats.cauchy.logpdf(z_pr[1], loc=-0.5, scale=1.5)
        + (sp_stats.halfcauchy.logpdf(x_hc, scale=2.5) + z_pr[2])
        + (sp_stats.expon.logpdf(x_ex, scale=1.0 / 1.7) + z_pr[3])
        + (sp_stats.gamma.logpdf(x_ga, a=3.0, scale=1.0 / 2.0) + z_pr[4])
        + (sp_stats.invgamma.logpdf(x_ig, a=3.5, scale=2.5) + z_pr[5])
        + (sp_stats.beta.logpdf(x_be, 2.0, 5.0) + np.log(x_be) + np.log(1.0 - x_be))
        + (sp_stats.lognorm.logpdf(x_ln, s=0.8, scale=np.exp(0.3)) + z_pr[7])
        + (np.log(p_un) + np.log(1.0 - p_un))
        + sp_stats.laplace.logpdf(z_pr[9], loc=0.2, scale=1.3)
    )
    _assert_close(lp_pr, exact_lp_pr, rtol=1e-12, atol=1e-12, label="All 10 scalar priors logp")
    _assert_close(
        g_pr, _central_fd_grad(m_pr, z_pr), rtol=1e-7, atol=1e-7, label="Scalar priors FD"
    )

    # 3. Vector & structured priors: ordered_normal, *_vec, dirichlet, lkj_cholesky
    with Model() as m_vec:
        m_vec.ordered_normal("ord", 3, 0.0, 2.0)
        m_vec.half_normal_vec("hnv", 2, 1.5)
        m_vec.student_t_vec("stv", 2, 5.0, 0.0, 1.0)
        m_vec.exponential_vec("exv", 2, 2.0)
        m_vec.gamma_vec("gav", 2, 2.0, 1.5)
        m_vec.beta_vec("bev", 2, 2.0, 3.0)
        m_vec.dirichlet("dir", [2.0, 3.0, 4.0])
        m_vec.lkj_cholesky("lkj", 3, 2.5)
    z_vec = rng.normal(0.0, 0.35, size=m_vec.compile().unconstrained_dim)
    _, g_vec = m_vec.eval_logp_and_grad(z_vec)
    _assert_close(
        g_vec, _central_fd_grad(m_vec, z_vec), rtol=1e-7, atol=1e-7, label="Vec priors FD"
    )

    # Exact ordered_normal & LKJ Cholesky logp + Jacobian verification
    with Model() as m_ord:
        m_ord.ordered_normal("o", 3, 1.0, 2.0)
    z_ord = np.array([0.4, -0.3, 0.5])
    c_ord = m_ord.constrain_draw(z_ord)
    assert np.all(np.diff(c_ord) > 0.0)
    _assert_close(
        m_ord.eval_logp(z_ord),
        float(np.sum(sp_stats.norm.logpdf(c_ord, 1.0, 2.0)) + z_ord[1] + z_ord[2]),
        rtol=1e-12,
        atol=1e-12,
    )

    with Model() as m_lkj:
        m_lkj.lkj_cholesky("L", 3, 2.5)
    z1_l, z2_l = np.array([0.2, -0.3, 0.4]), np.array([-0.4, 0.5, -0.2])
    c1_l, c2_l = m_lkj.constrain_draw(z1_l), m_lkj.constrain_draw(z2_l)
    L1 = np.array([[c1_l[0], 0.0, 0.0], [c1_l[1], c1_l[2], 0.0], [c1_l[3], c1_l[4], c1_l[5]]])
    _assert_close(
        np.diag(L1 @ L1.T), np.ones(3), rtol=1e-13, atol=1e-13, label="LKJ unit corr diag"
    )

    def _lkj_log_jac(zv: np.ndarray) -> float:
        eps_j = 1e-7
        jac = np.zeros((3, 3))
        for j_i in range(3):
            zp, zm = zv.copy(), zv.copy()
            zp[j_i] += eps_j
            zm[j_i] -= eps_j
            jac[:, j_i] = (
                m_lkj.constrain_draw(zp)[[1, 3, 4]] - m_lkj.constrain_draw(zm)[[1, 3, 4]]
            ) / (2.0 * eps_j)
        return float(np.log(abs(np.linalg.det(jac))))

    eta_l = 2.5
    lkj_kern = lambda c: (
        (3 - 2 + 2 * eta_l - 2) * np.log(c[2]) + (3 - 3 + 2 * eta_l - 2) * np.log(c[5])
    )
    _assert_close(
        m_lkj.eval_logp(z1_l) - m_lkj.eval_logp(z2_l),
        (lkj_kern(c1_l) + _lkj_log_jac(z1_l)) - (lkj_kern(c2_l) + _lkj_log_jac(z2_l)),
        rtol=1e-8,
        atol=1e-8,
        label="LKJ Cholesky exact density + Jacobian",
    )


def test_bayes_all_likelihoods_var_algebra_and_conjugate_posteriors() -> None:
    rng = np.random.default_rng(202665)

    # 1. ALL observed likelihood families + add_potential reverse-mode gradient vs central FD
    X_s = np.array([[1.0, -0.5], [-0.3, 0.8], [0.4, 0.2]])
    with Model() as m_lik:
        mu = m_lik.normal("mu", 0.0, 2.0)
        sig = m_lik.half_normal("sig", 2.0)
        p_pr = m_lik.beta("p", 2.0, 2.0)
        lp_b = m_lik.normal("lp", 0.0, 2.0)
        lr = m_lik.normal("lr", 0.5, 1.0)
        rate = m_lik.gamma("rate", 2.0, 1.0)
        sh = m_lik.gamma("sh", 3.0, 1.0)
        a_b = m_lik.gamma("ab", 2.0, 1.0)
        b_b = m_lik.gamma("bb", 2.0, 1.0)
        probs = m_lik.dirichlet("probs", [1.5, 2.0, 2.5])
        beta_v = m_lik.normal_vec("beta", 2, 0.0, 2.0)
        m_lik.observe_normal_known_sd("y_ksd", mu, [0.5, 0.8, 1.1], [0.2, -0.3, 0.7])
        m_lik.observe_binomial("y_bin", 10, p_pr, 6)
        m_lik.observe_bernoulli("y_bern", p_pr, [1.0, 0.0, 1.0, 1.0])
        m_lik.observe_bernoulli_logit("y_bl", lp_b, [0.0, 1.0, 1.0])
        m_lik.observe_linear_bernoulli_logit("y_lbl", X_s, beta_v, [1.0, 0.0, 1.0], intercept=mu)
        m_lik.observe_poisson_log("y_pl", lr, [1.0, 3.0, 2.0])
        m_lik.observe_linear_poisson_log("y_lpl", X_s, beta_v, [2.0, 1.0, 4.0], intercept=mu)
        m_lik.observe_student_t("y_st", 4.0, mu, sig, [0.5, -1.2, 2.1])
        m_lik.observe_exponential("y_exp", rate, [0.4, 1.2, 0.9])
        m_lik.observe_gamma("y_gam", sh, rate, [0.8, 1.5, 2.2])
        m_lik.observe_beta("y_bet", a_b, b_b, [0.2, 0.5, 0.75])
        m_lik.observe_multinomial("y_mul", probs, [3, 5, 2])
        m_lik.add_potential("pot", -0.25 * mu.square())

    z_lik = rng.normal(0.0, 0.3, size=m_lik.compile().unconstrained_dim)
    _, g_lik = m_lik.eval_logp_and_grad(z_lik)
    _assert_close(g_lik, _central_fd_grad(m_lik, z_lik), rtol=1e-6, atol=1e-6, label="All liks FD")

    # 2. ALL Var operations & graph algebra exact deterministic value & reverse-mode gradient
    with Model() as m_var:
        x = m_var.normal("x", 0.0, 2.0)
        y = m_var.normal("y", 0.0, 2.0)
        c = m_var.constant(1.5)
        e1 = (x + y) * 2.0 - (3.0 - x) / (y.square() + c) + (-x)
        e2 = (
            x.exp()
            + y.abs().ln_1p()
            + (x.square() + 1.0).sqrt()
            + x.tanh()
            + y.expit()
            + x.softplus()
        )
        e3 = y.expit().logit() + (x.softplus() + 1.0).lgamma() + (x.exp()).ln()
        e4 = (
            m_var.dot([x, y], [0.7, -1.3])
            + m_var.linear_combination([2.0, -0.5], [x, y])
            + m_var.sum([x, y, c])
            + m_var.logsumexp([x, y])
        )
        det = m_var.deterministic("total", e1 + e2 + e3 + e4)
        m_var.add_potential("pot", -0.01 * det.square())

    z_v = np.array([0.45, -0.65])
    _, g_v = m_var.eval_logp_and_grad(z_v)
    c_v = m_var.constrain_draw(z_v)
    xv, yv, cv = 0.45, -0.65, 1.5
    det_ref = (
        (xv + yv) * 2.0
        - (3.0 - xv) / (yv**2 + cv)
        + (-xv)
        + np.exp(xv)
        + np.log1p(abs(yv))
        + np.sqrt(xv**2 + 1.0)
        + np.tanh(xv)
        + float(expit(yv))
        + float(np.logaddexp(0.0, xv))
        + float(logit(expit(yv)))
        + float(gammaln(np.logaddexp(0.0, xv) + 1.0))
        + xv
        + (0.7 * xv - 1.3 * yv)
        + (2.0 * xv - 0.5 * yv)
        + (xv + yv + cv)
        + float(logsumexp([xv, yv]))
    )
    _assert_close(c_v[2], det_ref, rtol=1e-12, atol=1e-12, label="Var algebra deterministic")
    _assert_close(g_v, _central_fd_grad(m_var, z_v), rtol=1e-7, atol=1e-7, label="Var algebra FD")

    # 3. Exact conjugate posterior sampling: Beta-Binomial, Gamma-Poisson, Dirichlet-Multinomial
    with Model() as m_bb:
        p_b = m_bb.beta("p", 2.0, 3.0)
        m_bb.observe_binomial("y", 20, p_b, 14)
        id_bb = m_bb.sample_nuts(n_draws=700, n_warmup=400, n_chains=2, seed=42)
    s_bb = id_bb.summary()[0]
    assert s_bb["r_hat"] < 1.02
    assert abs(s_bb["mean"] - 16.0 / 25.0) < max(0.015, 5.0 * s_bb["mcse_mean"])
    assert abs(s_bb["sd"] - np.sqrt(16.0 * 9.0 / (625.0 * 26.0))) < 0.015

    y_pois = np.array([3.0, 5.0, 4.0, 2.0, 6.0, 4.0, 3.0, 5.0])
    with Model() as m_gp:
        lam = m_gp.gamma("lam", 2.0, 1.0)
        m_gp.observe_poisson_log("y", lam.ln(), y_pois)
        id_gp = m_gp.sample_nuts(n_draws=700, n_warmup=400, n_chains=2, seed=42)
    s_gp = id_gp.summary()[0]
    a_gp, b_gp = 2.0 + float(np.sum(y_pois)), 1.0 + len(y_pois)
    assert s_gp["r_hat"] < 1.02
    assert abs(s_gp["mean"] - a_gp / b_gp) < max(0.08, 5.0 * s_gp["mcse_mean"])
    assert abs(s_gp["sd"] - np.sqrt(a_gp) / b_gp) < 0.06

    counts_dm = [12, 5, 8]
    with Model() as m_dm:
        pr_dm = m_dm.dirichlet("pr", [2.0, 2.0, 2.0])
        m_dm.observe_multinomial("y", pr_dm, counts_dm)
        id_dm = m_dm.sample_nuts(n_draws=700, n_warmup=400, n_chains=2, seed=42)
    a_dm = np.array([14.0, 7.0, 10.0])
    dm_means = a_dm / np.sum(a_dm)
    dm_sds = np.sqrt(dm_means * (1.0 - dm_means) / (np.sum(a_dm) + 1.0))
    for k_i, row in enumerate(id_dm.summary()):
        assert row["r_hat"] < 1.02
        assert abs(row["mean"] - dm_means[k_i]) < max(0.02, 5.0 * row["mcse_mean"])
        assert abs(row["sd"] - dm_sds[k_i]) < 0.02
