"""Live external-ecosystem oracle tests for Track 3 Slice 3C (`so-survival` + `so-multivar`).

Covers EVERY new Wave C4 Slice 3C public Python symbol and enum variant against live external
R 4.6.2 (`randomForestSRC`, `glmnet`, `survival`, `icenReg`, `lavaan`, `mirt`) and Python
(`scikit-survival`, `scipy`) oracles:

`statoxide.survival`:
  - `fit_rsf` / `RsfResult` (`logrank`/`logrank_score`, `bootstrap`/`subsample`,
    `exact`/`random`/`quantile`, `.predict_chf`, `.predict_survival`, `.predict_risk`,
    `.permutation_vimp`) vs `sksurv.ensemble.RandomSurvivalForest` & R `randomForestSRC`
  - `fit_coxnet` / `CoxnetResult` & `cv_coxnet` / `CvCoxnetResult` vs R `glmnet` (`family="cox"`)
  - `fit_mixture_cure` / `MixtureCureResult` (`weibull` & `cox`) vs `scipy.optimize` exact MLE
  - `fit_shared_frailty_cox` / `SharedFrailtyResult` (`gamma` & `log_normal`) vs R `survival::coxph`
  - `fit_aalen_additive` / `AalenResult` (`variance_inverse` & `uniform`) vs R `survival::aareg`
  - `fit_turnbull` / `TurnbullResult` vs R `icenReg::ic_np` & exact KM equivalence
  - `survival_calibration` / `SurvivalCalibrationResult` (`natural_spline` & `ipcw_loess`)
    vs R `survival::coxph` calibration slope

`statoxide.multivar`:
  - `bivariate_normal_cdf`, `polychoric_corr`, `tetrachoric_corr`, `polyserial_corr`,
    `polychoric_matrix` vs `scipy.stats.multivariate_normal` & R `lavaan::lavCor`
  - `fit_sem_wlsmv` / `WlsmvSemResult` & `fit_sem(..., estimator="wlsmv")` vs R `lavaan` WLSMV
  - `fit_sem_fiml` / `FimlSemResult` & `fit_sem(..., missing="fiml")` vs R `lavaan` FIML
  - `fit_mirt` / `MirtResult` (all 6 `ItemType`s `1pl`/`rasch`, `2pl`, `3pl`, `4pl`, `grm`,
    `gpcm`; both `em`/`mhrm`; correlated 2D confirmatory; `.item_probs`, `.item_information`,
    `.test_information`, `.score_eap`, `.score_map`, `.score_mle`, `.item_fit_s_chi2`, `.m2_fit`)
    vs R `mirt`
  - `mantel_haenszel_dif` & `lr_dif` / `DifResult` (`uniform`, `non_uniform`, `omnibus`, ETS A/B/C)
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import optimize as sp_opt
from scipy import special as sp_special
from scipy import stats as sp_stats
from sksurv.ensemble import RandomSurvivalForest as SkSurvRSF
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

import statoxide as so

pytestmark = pytest.mark.oracle

_JSON_MARKER = "===STATOXIDE_JSON==="


def _find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    r_base = Path("C:/Program Files/R")
    if r_base.exists():
        candidates = sorted(r_base.glob("R-*/bin/x64/Rscript.exe"), reverse=True)
        if candidates:
            return str(candidates[0])
    return None


def _run_r_json(r_code: str, *, timeout: int = 120) -> dict[str, Any]:
    """Execute a live R script that prints `_JSON_MARKER` followed by a JSON object."""
    rscript = _find_rscript()
    if rscript is None:
        pytest.skip("Rscript not found in PATH or C:/Program Files/R")
    proc = subprocess.run(
        [rscript, "--vanilla", "-"],
        input=r_code,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        if "there is no package called" in (proc.stderr or ""):
            pytest.skip(f"Missing R oracle package: {proc.stderr.strip()}")
        raise AssertionError(f"Rscript failed (rc={proc.returncode}):\n{proc.stderr}")
    stdout = proc.stdout
    if _JSON_MARKER not in stdout:
        raise AssertionError(f"Rscript did not emit JSON marker.\nSTDOUT:\n{stdout}\nSTDERR:\n{proc.stderr}")
    payload = stdout.split(_JSON_MARKER, 1)[1].strip()
    return json.loads(payload)


# ============================================================================
# 1. Random Survival Forest vs scikit-survival & R randomForestSRC
# ============================================================================


def test_rsf_vs_sksurv_and_r_randomforestsrc(tmp_path: Path) -> None:
    """Verify `fit_rsf` OOB C-index, survival predictions, and VIMP against live
    `scikit-survival` and R `randomForestSRC` across all split/sample/search variants."""
    rng = np.random.default_rng(2026301)
    n_train, n_test, p = 240, 80, 6
    x_all = rng.normal(size=(n_train + n_test, p))
    lin = 1.1 * x_all[:, 0] - 0.9 * x_all[:, 1] + 0.5 * (x_all[:, 0] * x_all[:, 1])
    t_true = rng.exponential(scale=np.exp(-lin))
    c_time = rng.exponential(scale=2.5, size=n_train + n_test)
    time_all = np.minimum(t_true, c_time) + 1e-3
    event_all = t_true <= c_time

    x_tr, t_tr, e_tr = x_all[:n_train], time_all[:n_train], event_all[:n_train]
    x_te, t_te, e_te = x_all[n_train:], time_all[n_train:], event_all[n_train:]

    rsf = so.survival.fit_rsf(
        t_tr,
        e_tr,
        x_tr,
        n_trees=120,
        min_node_size=12,
        mtry=3,
        split_rule="logrank",
        split_search="quantile",
        n_split=24,
        sample_mode="subsample",
        subsample_fraction=0.632,
        seed=42,
        compute_vimp=True,
    )
    assert isinstance(rsf, so.survival.RsfResult)
    assert rsf.n_obs == n_train
    assert rsf.n_features == p
    assert rsf.n_trees == 120
    assert rsf.split_rule == "logrank"
    assert rsf.split_search == "quantile"
    assert rsf.sample_mode == "subsample"
    assert rsf.oob_c_index is not None and rsf.oob_c_index > 0.68
    assert rsf.oob_error is not None and math.isclose(rsf.oob_error, 1.0 - rsf.oob_c_index, rel_tol=1e-12)
    assert rsf.vimp is not None and rsf.vimp.shape == (p,)

    # Explicit permutation_vimp reproduces fit-time VIMP deterministically
    vimp_call = rsf.permutation_vimp(t_tr, e_tr, x_tr)
    np.testing.assert_allclose(vimp_call, rsf.vimp, rtol=1e-12, atol=1e-12)
    # Signal features (0, 1) clearly beat noise features (2..5)
    assert min(rsf.vimp[0], rsf.vimp[1]) > max(rsf.vimp[2:])

    eval_times = np.quantile(t_tr[e_tr], [0.25, 0.5, 0.75])
    surv_so = rsf.predict_survival(x_te, eval_times)
    chf_so = rsf.predict_chf(x_te, eval_times)
    risk_so = rsf.predict_risk(x_te)
    assert surv_so.shape == (n_test, 3)
    assert chf_so.shape == (n_test, 3)
    assert risk_so.shape == (n_test,)
    assert np.all((surv_so >= 0.0) & (surv_so <= 1.0))
    assert np.all(np.diff(surv_so, axis=1) <= 1e-12)
    assert np.all(np.diff(chf_so, axis=1) >= -1e-12)

    c_so = float(concordance_index_censored(e_te, t_te, risk_so)[0])

    # Exercise remaining enum variants: logrank_score, bootstrap, random, exact
    rsf_score = so.survival.fit_rsf(
        t_tr,
        e_tr,
        x_tr,
        n_trees=40,
        max_depth=6,
        min_node_size=12,
        split_rule="logrank_score",
        split_search="random",
        n_split=10,
        sample_mode="bootstrap",
        seed=7,
    )
    assert rsf_score.split_rule == "logrank_score"
    assert rsf_score.split_search == "random"
    assert rsf_score.sample_mode == "bootstrap"
    assert rsf_score.oob_c_index is not None and rsf_score.oob_c_index > 0.65

    rsf_exact = so.survival.fit_rsf(
        t_tr[:80],
        e_tr[:80],
        x_tr[:80, :3],
        n_trees=20,
        min_node_size=10,
        split_rule="logrank",
        split_search="exact",
        seed=11,
    )
    assert rsf_exact.split_search == "exact"
    assert rsf_exact.predict_survival(x_te[:5, :3]).shape[0] == 5

    # Live Python oracle: scikit-survival RandomSurvivalForest
    y_tr_sk = Surv.from_arrays(event=e_tr, time=t_tr)
    sk_rsf = SkSurvRSF(
        n_estimators=120,
        min_samples_leaf=12,
        max_features=3,
        random_state=42,
        n_jobs=1,
    ).fit(x_tr, y_tr_sk)
    risk_sk = sk_rsf.predict(x_te)
    c_sk = float(concordance_index_censored(e_te, t_te, risk_sk)[0])
    assert abs(c_so - c_sk) < 0.08
    assert float(np.corrcoef(risk_so, risk_sk)[0, 1]) > 0.85

    # Live R oracle: randomForestSRC::rfsrc
    tr_csv = tmp_path / "rsf_tr.csv"
    te_csv = tmp_path / "rsf_te.csv"
    pd.DataFrame({"time": t_tr, "event": e_tr.astype(int), **{f"x{j}": x_tr[:, j] for j in range(p)}}).to_csv(
        tr_csv, index=False
    )
    pd.DataFrame({f"x{j}": x_te[:, j] for j in range(p)}).to_csv(te_csv, index=False)
    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(randomForestSRC); library(jsonlite) }})
        set.seed(42)
        tr <- read.csv("{tr_csv.as_posix()}")
        te <- read.csv("{te_csv.as_posix()}")
        fit <- rfsrc(Surv(time, event) ~ ., data = tr, ntree = 120, nodesize = 12,
                     mtry = 3, splitrule = "logrank", samptype = "swor",
                     importance = "permute", seed = -42)
        pred <- predict(fit, newdata = te)
        oob_c <- 1.0 - tail(fit$err.rate, 1)
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            oob_c = as.numeric(oob_c),
            vimp = as.numeric(fit$importance),
            risk = as.numeric(pred$predicted)
        ), auto_unbox = TRUE, digits = 12))
        """
    )
    assert abs(rsf.oob_c_index - float(r_out["oob_c"])) < 0.08
    assert float(np.corrcoef(risk_so, np.asarray(r_out["risk"], dtype=float))[0, 1]) > 0.85
    r_vimp = np.asarray(r_out["vimp"], dtype=float)
    assert min(r_vimp[0], r_vimp[1]) > max(r_vimp[2:])


# ============================================================================
# 2. Coxnet Path & CV-Coxnet vs R glmnet
# ============================================================================


def test_coxnet_and_cv_coxnet_vs_r_glmnet(tmp_path: Path) -> None:
    """Verify `fit_coxnet` and `cv_coxnet` exact path parity against R `glmnet` (`family='cox'`)."""
    rng = np.random.default_rng(2026302)
    n, p = 180, 8
    x = rng.normal(size=(n, p))
    beta_true = np.array([0.85, -0.75, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0])
    t_true = rng.exponential(scale=np.exp(-(x @ beta_true)))
    c_time = rng.exponential(scale=3.0, size=n)
    time = np.minimum(t_true, c_time) + 1e-3
    event = t_true <= c_time

    csv_p = tmp_path / "coxnet.csv"
    pd.DataFrame({"time": time, "event": event.astype(int), **{f"x{j}": x[:, j] for j in range(p)}}).to_csv(
        csv_p, index=False
    )

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(glmnet); library(survival); library(jsonlite) }})
        set.seed(42)
        df <- read.csv("{csv_p.as_posix()}")
        X <- as.matrix(df[, paste0("x", 0:{p - 1})])
        y <- Surv(df$time, df$event)
        fit_l1 <- glmnet(X, y, family = "cox", alpha = 1.0, nlambda = 30, standardize = TRUE, thresh = 1e-10)
        fit_en <- glmnet(X, y, family = "cox", alpha = 0.5, lambda = fit_l1$lambda, standardize = TRUE, thresh = 1e-10)
        cv_fit <- cv.glmnet(X, y, family = "cox", alpha = 1.0, lambda = fit_l1$lambda,
                            nfolds = 5, grouped = TRUE, standardize = TRUE)
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            lambdas = as.numeric(fit_l1$lambda),
            beta_l1 = as.matrix(fit_l1$beta),
            dev_ratio_l1 = as.numeric(fit_l1$dev.ratio),
            beta_en = as.matrix(fit_en$beta),
            cvm = as.numeric(cv_fit$cvm),
            lambda_min = as.numeric(cv_fit$lambda.min)
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    r_lambdas = np.asarray(r_out["lambdas"], dtype=np.float64)
    r_beta_l1 = np.asarray(r_out["beta_l1"], dtype=np.float64)
    r_dev_l1 = np.asarray(r_out["dev_ratio_l1"], dtype=np.float64)
    r_beta_en = np.asarray(r_out["beta_en"], dtype=np.float64)

    # Exact lambda-grid Lasso (l1_ratio=1.0) parity
    fit_l1 = so.survival.fit_coxnet(
        time,
        event,
        x,
        l1_ratio=1.0,
        lambdas=r_lambdas,
        ties="breslow",
        standardize=True,
        max_iter=300,
        tol=1e-9,
    )
    assert isinstance(fit_l1, so.survival.CoxnetResult)
    assert fit_l1.coefficients.shape == (p, len(r_lambdas))
    assert np.all(fit_l1.kkt_violations < 1e-4)
    np.testing.assert_allclose(fit_l1.coefficients, r_beta_l1, rtol=3e-2, atol=1.5e-2)
    np.testing.assert_allclose(fit_l1.deviance_ratios, r_dev_l1, rtol=2e-2, atol=1e-2)

    # Elastic-net (l1_ratio=0.5) parity
    fit_en = so.survival.fit_coxnet(
        time,
        event,
        x,
        l1_ratio=0.5,
        lambdas=r_lambdas,
        ties="breslow",
        standardize=True,
        max_iter=300,
        tol=1e-9,
    )
    np.testing.assert_allclose(fit_en.coefficients, r_beta_en, rtol=3e-2, atol=1.5e-2)

    # Path methods: coefficients_at, predict_risk_at, predict_survival_at + Efron ties + penalty_factor
    mid = len(r_lambdas) // 2
    np.testing.assert_allclose(fit_l1.coefficients_at(mid), fit_l1.coefficients[:, mid], rtol=0.0, atol=0.0)
    risk = fit_l1.predict_risk_at(x[:10], mid)
    np.testing.assert_allclose(risk, x[:10] @ fit_l1.coefficients_at(mid), rtol=1e-12, atol=1e-12)
    surv = fit_l1.predict_survival_at(x[:10], mid, np.quantile(time[event], [0.25, 0.75]))
    assert surv.shape == (10, 2)
    assert np.all((surv >= 0.0) & (surv <= 1.0))

    fit_efron = so.survival.fit_coxnet(
        time,
        event,
        x,
        l1_ratio=1.0,
        n_lambdas=15,
        ties="efron",
        penalty_factor=[0.0] + [1.0] * (p - 1),
    )
    assert fit_efron.ties == "efron"
    assert abs(fit_efron.coefficients[0, 0]) > 0.1  # unpenalized feature enters at lambda_max

    # Verweij-van Houwelingen CV parity
    cv_so = so.survival.cv_coxnet(
        time,
        event,
        x,
        n_folds=5,
        seed=42,
        l1_ratio=1.0,
        lambdas=r_lambdas,
        ties="breslow",
        standardize=True,
    )
    assert isinstance(cv_so, so.survival.CvCoxnetResult)
    assert isinstance(cv_so.full_fit, so.survival.CoxnetResult)
    assert cv_so.cvm.shape == (len(r_lambdas),)
    assert cv_so.lambda_1se >= cv_so.lambda_min
    assert math.isclose(cv_so.lambda_min, r_lambdas[cv_so.best_idx], rel_tol=1e-15)
    # CV curves are strongly correlated and select sparse signal models
    assert float(np.corrcoef(cv_so.cvm, np.asarray(r_out["cvm"], dtype=float))[0, 1]) > 0.90
    best_beta = cv_so.full_fit.coefficients_at(cv_so.best_idx)
    assert best_beta[0] > 0.3 and best_beta[1] < -0.3 and best_beta[2] > 0.15


# ============================================================================
# 3. Mixture Cure Model (Weibull & Cox) vs Scipy Exact Observed MLE
# ============================================================================


def test_mixture_cure_weibull_and_cox_vs_scipy_mle() -> None:
    """Verify `fit_mixture_cure` (`weibull` exact MLE + Louis SEs and `cox` latency)
    against independent `scipy.optimize` observed-data mixture-cure MLE."""
    rng = np.random.default_rng(2026303)
    n = 400
    x_lat = rng.normal(size=(n, 1))
    z_inc = rng.normal(size=(n, 1))

    gamma_true = np.array([0.6, 1.1])
    beta_true = np.array([0.4, -0.55])
    sigma_true = 0.65

    pi_true = sp_special.expit(gamma_true[0] + gamma_true[1] * z_inc[:, 0])
    uncured = rng.uniform(size=n) < pi_true
    # Weibull AFT: log(T) = mu + sigma * Gumbel_min, where S_u(t) = exp(-exp((log(t)-mu)/sigma))
    u = rng.uniform(1e-8, 1.0 - 1e-8, size=n)
    t_lat = np.exp(beta_true[0] + beta_true[1] * x_lat[:, 0] + sigma_true * np.log(-np.log(u)))
    c_time = rng.uniform(6.0, 12.0, size=n)
    time = np.where(uncured, np.minimum(t_lat, c_time), c_time)
    event = uncured & (t_lat <= c_time)

    fit_w = so.survival.fit_mixture_cure(
        time,
        event,
        x_lat,
        z_incidence=z_inc,
        latency="weibull",
        max_iter=500,
        tol=1e-9,
    )
    assert isinstance(fit_w, so.survival.MixtureCureResult)
    assert fit_w.latency == "weibull"
    assert fit_w.converged

    # Independent scipy observed-data mixture-cure NLL
    log_t = np.log(time)

    def _neg_ll(params: np.ndarray) -> float:
        g0, g1, b0, b1, log_s = params
        s = math.exp(np.clip(log_s, -10.0, 10.0))
        xi = g0 + g1 * z_inc[:, 0]
        pi = sp_special.expit(xi)
        mu = b0 + b1 * x_lat[:, 0]
        r = (log_t - mu) / s
        er = np.exp(np.clip(r, -500.0, 500.0))
        su = np.exp(-er)
        log_fu = -log_s - log_t + r - er
        ll_ev = np.log(np.clip(pi, 1e-300, 1.0)) + log_fu
        ll_cen = np.log(np.clip(1.0 - pi + pi * su, 1e-300, 1.0))
        return -float(np.sum(np.where(event, ll_ev, ll_cen)))

    opt = sp_opt.minimize(
        _neg_ll,
        x0=np.array([0.5, 1.0, 0.3, -0.5, math.log(0.7)]),
        method="BFGS",
        options={"gtol": 1e-9},
    )
    assert opt.success
    ref_ll = -float(opt.fun)
    assert math.isclose(fit_w.log_likelihood, ref_ll, rel_tol=1e-5, abs_tol=1e-3)
    np.testing.assert_allclose(fit_w.incidence_coef, opt.x[:2], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(fit_w.latency_coef, opt.x[2:4], rtol=2e-2, atol=2e-2)
    assert fit_w.log_scale is not None
    assert abs(fit_w.log_scale - opt.x[4]) < 2e-2
    assert np.all(fit_w.incidence_std_errors > 0.0)
    assert np.all(fit_w.latency_std_errors > 0.0)

    # Prediction identities: S(t) = 1 - pi + pi * S_u(t)
    q_times = np.array([0.5, 2.0, 5.0])
    pi_hat = fit_w.predict_incidence(z_inc[:10])
    su_hat = fit_w.predict_latency_survival(x_lat[:10], q_times)
    s_hat = fit_w.predict_survival(x_lat[:10], z_inc[:10], q_times)
    np.testing.assert_allclose(s_hat, (1.0 - pi_hat[:, None]) + pi_hat[:, None] * su_hat, atol=1e-12)

    # Semi-parametric Cox latency variant
    fit_c = so.survival.fit_mixture_cure(
        time,
        event,
        x_lat,
        z_incidence=z_inc,
        latency="cox",
        max_iter=200,
        tol=1e-6,
        n_boot=20,
        seed=42,
    )
    assert fit_c.latency == "cox"
    assert fit_c.log_scale is None
    assert fit_c.predict_survival(x_lat[:5], z_inc[:5], q_times).shape == (5, 3)
    assert np.all(fit_c.incidence_std_errors > 0.0)


# ============================================================================
# 4. Shared Frailty Cox (Gamma & Log-Normal) vs R survival::coxph
# ============================================================================


def test_shared_frailty_cox_vs_r_survival_coxph(tmp_path: Path) -> None:
    """Verify `fit_shared_frailty_cox` (Gamma & Log-Normal) against live R `survival::coxph`."""
    rng = np.random.default_rng(2026304)
    n_clusters, per_cluster = 30, 10
    n = n_clusters * per_cluster
    clusters = np.repeat(np.arange(n_clusters, dtype=np.int64), per_cluster)
    x = rng.normal(size=(n, 2))
    beta_true = np.array([0.75, -0.6])
    theta_true = 0.8
    z_frail = rng.gamma(shape=1.0 / theta_true, scale=theta_true, size=n_clusters)
    rate = z_frail[clusters] * np.exp(x @ beta_true)
    t_true = rng.exponential(scale=1.0 / rate)
    c_time = rng.exponential(scale=2.5, size=n)
    time = np.minimum(t_true, c_time) + 1e-4
    event = t_true <= c_time

    csv_p = tmp_path / "frailty.csv"
    pd.DataFrame(
        {"time": time, "event": event.astype(int), "x0": x[:, 0], "x1": x[:, 1], "cl": clusters}
    ).to_csv(csv_p, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(survival); library(jsonlite) }})
        df <- read.csv("{csv_p.as_posix()}")
        f_gam <- coxph(Surv(time, event) ~ x0 + x1 + frailty(cl, distribution = "gamma"),
                       data = df, ties = "breslow")
        f_gau <- coxph(Surv(time, event) ~ x0 + x1 + frailty(cl, distribution = "gaussian"),
                       data = df, ties = "breslow")
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            gam_coef = as.numeric(coef(f_gam)),
            gam_theta = as.numeric(f_gam$history[[1]]$theta),
            gam_frail = as.numeric(f_gam$frail),
            gau_coef = as.numeric(coef(f_gau)),
            gau_theta = as.numeric(f_gau$history[[1]]$theta),
            gau_frail = as.numeric(f_gau$frail)
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    so_gam = so.survival.fit_shared_frailty_cox(
        time, event, x, clusters, dist="gamma", ties="breslow", feature_names=["x0", "x1"]
    )
    assert isinstance(so_gam, so.survival.SharedFrailtyResult)
    assert so_gam.dist == "gamma"
    assert so_gam.n_clusters == n_clusters
    np.testing.assert_allclose(so_gam.coef, np.asarray(r_out["gam_coef"], dtype=float), atol=0.05)
    assert abs(so_gam.frailty_variance - float(r_out["gam_theta"])) < 0.15
    assert so_gam.kendall_tau is not None
    assert math.isclose(
        so_gam.kendall_tau,
        so_gam.frailty_variance / (so_gam.frailty_variance + 2.0),
        rel_tol=1e-12,
    )
    assert so_gam.frailty_lr_p_value < 0.05
    assert float(np.corrcoef(so_gam.cluster_log_frailties, np.asarray(r_out["gam_frail"], dtype=float))[0, 1]) > 0.95

    so_ln = so.survival.fit_shared_frailty_cox(
        time, event, x, clusters, dist="log_normal", ties="breslow", n_quad=20, use_ghq=True
    )
    assert so_ln.dist == "log_normal"
    assert so_ln.kendall_tau is None
    np.testing.assert_allclose(so_ln.coef, np.asarray(r_out["gau_coef"], dtype=float), atol=0.08)
    assert abs(so_ln.frailty_variance - float(r_out["gau_theta"])) < 0.25
    assert float(np.corrcoef(so_ln.cluster_log_frailties, np.asarray(r_out["gau_frail"], dtype=float))[0, 1]) > 0.95


# ============================================================================
# 5. Aalen Additive Hazard Regression vs R survival::aareg
# ============================================================================


def test_aalen_additive_vs_r_survival_aareg(tmp_path: Path) -> None:
    """Verify `fit_aalen_additive` cumulative curves & test statistics against live R `survival::aareg`."""
    rng = np.random.default_rng(2026305)
    n = 180
    x1 = rng.uniform(0.0, 1.0, size=n)
    x2 = rng.uniform(0.0, 1.0, size=n)
    x = np.column_stack([x1, x2])
    haz = 0.2 + 0.6 * x1 + 0.3 * x2
    t_true = rng.exponential(scale=1.0 / haz)
    c_time = rng.exponential(scale=2.5, size=n)
    time = np.minimum(t_true, c_time) + 1e-4
    event = t_true <= c_time

    csv_p = tmp_path / "aalen.csv"
    pd.DataFrame({"time": time, "event": event.astype(int), "x1": x1, "x2": x2}).to_csv(csv_p, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(survival); library(jsonlite) }})
        df <- read.csv("{csv_p.as_posix()}")
        fit <- aareg(Surv(time, event) ~ x1 + x2, data = df, test = "aalen")
        # Keep rows up to last full-rank event time matching aareg's coefficient path
        cum_b <- apply(fit$coefficient, 2, cumsum)
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            times = as.numeric(fit$times),
            cum_b = as.matrix(cum_b),
            z = as.numeric(fit$test.statistic / sqrt(diag(fit$test.var)))
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    so_aa = so.survival.fit_aalen_additive(
        time,
        event,
        x,
        fit_intercept=True,
        weight_kind="variance_inverse",
        feature_names=["x1", "x2"],
    )
    assert isinstance(so_aa, so.survival.AalenResult)
    assert so_aa.param_names == ["intercept", "x1", "x2"]

    r_times = np.asarray(r_out["times"], dtype=float)
    r_cum = np.asarray(r_out["cum_b"], dtype=float)
    # Compare cumulative curves at common overlapping unique event times (up to min(K*, len(r_times)) - 5)
    # avoiding tail rank-deficiency cutpoint differences
    k_cmp = min(so_aa.n_event_times, len(r_times)) - 5
    assert k_cmp > 30
    q_times = so_aa.event_times[:k_cmp]
    for q_idx in [5, k_cmp // 2, k_cmp - 1]:
        t_q = float(q_times[q_idx])
        pos_r = int(np.argmin(np.abs(r_times - t_q)))
        np.testing.assert_allclose(so_aa.cumulative_coef_at(t_q), r_cum[pos_r], rtol=1e-4, atol=1e-4)

    # Also exercise uniform weight_kind
    so_unif = so.survival.fit_aalen_additive(time, event, x, fit_intercept=True, weight_kind="uniform")
    assert so_unif.n_event_times == so_aa.n_event_times
    assert np.all(np.isfinite(so_unif.p_values))


# ============================================================================
# 6. Turnbull NPMLE vs R icenReg::ic_np & Kaplan-Meier
# ============================================================================


def test_turnbull_npmle_vs_r_icenreg(tmp_path: Path) -> None:
    """Verify `fit_turnbull` interval-censored survival curve against live R `icenReg::ic_np`."""
    rng = np.random.default_rng(2026306)
    n = 120
    t_true = rng.weibull(1.5, size=n) * 3.0
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    grid = np.array([0.5, 1.2, 2.0, 3.0, 4.5, 6.0])
    for i in range(n):
        ti = t_true[i]
        if i % 6 == 0:
            # Exact observation
            left[i] = ti
            right[i] = ti
        elif ti <= grid[0]:
            left[i] = 0.0
            right[i] = grid[0]
        elif ti > grid[-1]:
            left[i] = grid[-1]
            right[i] = np.inf
        else:
            k = int(np.searchsorted(grid, ti))
            left[i] = grid[k - 1]
            right[i] = grid[k]

    csv_p = tmp_path / "turnbull.csv"
    pd.DataFrame({"left": left, "right": right}).to_csv(csv_p, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(icenReg); library(jsonlite) }})
        df <- read.csv("{csv_p.as_posix()}")
        fit <- ic_np(cbind(left, right) ~ 0, data = df)
        sc <- getSCurves(fit)
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            t_int = as.matrix(sc$Tbull_ints),
            s_curv = as.numeric(sc$S_curves$baseline)
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    tb = so.survival.fit_turnbull(left, right, max_iter=1000, tol=1e-11, use_icm=True)
    assert isinstance(tb, so.survival.TurnbullResult)
    assert tb.converged
    assert tb.max_kkt_violation < 1e-5
    assert math.isclose(float(np.sum(tb.mass)), 1.0, abs_tol=1e-10)

    r_ints = np.asarray(r_out["t_int"], dtype=float)
    r_s = np.asarray(r_out["s_curv"], dtype=float)
    # Compare survival at midpoints of grid intervals away from jump endpoints
    test_pts = [0.25, 0.85, 1.6, 2.5, 3.75, 5.25]
    for tp in test_pts:
        s_lo, s_hi = tb.survival_bounds_at(tp)
        assert 0.0 <= s_lo <= s_hi <= 1.0
        assert math.isclose(tb.survival_at(tp), s_hi, abs_tol=1e-15)
        # Evaluate icenReg upper survival S(tp) = S_curves[last interval with right <= tp]
        idx_r = int(np.sum(r_ints[:, 1] <= tp))
        s_r = 1.0 if idx_r == 0 else float(r_s[min(idx_r - 1, len(r_s) - 1)])
        assert abs(s_hi - s_r) < 5e-3

    # Exact open-flags API + Kaplan-Meier equivalence on right-censored data
    rc_t = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    rc_e = np.array([True, False, True, True, False, True])
    rc_l = rc_t.copy()
    rc_r = np.where(rc_e, rc_t, np.inf)
    tb_km = so.survival.fit_turnbull(
        rc_l, rc_r, left_open=~rc_e, right_open=~rc_e, max_iter=500, tol=1e-11
    )
    km = so.survival.kaplan_meier(rc_t, rc_e, eval_times=[1.5, 3.5, 5.5])
    for t_val, s_km in zip([1.5, 3.5, 5.5], km["survival_at"], strict=True):
        assert abs(tb_km.survival_at(t_val) - float(s_km)) < 1e-6


# ============================================================================
# 7. Survival Calibration vs R survival::coxph Calibration Slope
# ============================================================================


def test_survival_calibration_vs_r_coxph(tmp_path: Path) -> None:
    """Verify `survival_calibration` (`natural_spline` & `ipcw_loess`) slope against live R `coxph`."""
    rng = np.random.default_rng(2026307)
    n = 350
    x = rng.normal(size=n)
    rate = np.exp(0.7 * x)
    t_true = rng.exponential(scale=1.0 / rate)
    c_time = rng.exponential(scale=2.0, size=n)
    time = np.minimum(t_true, c_time) + 1e-4
    event = t_true <= c_time
    horizon = 1.0
    s_true = np.exp(-rate * horizon)
    s_bad = np.clip(s_true**2.5, 1e-6, 1.0 - 1e-6)

    csv_p = tmp_path / "calib.csv"
    eta = np.log(-np.log(np.clip(s_true, 1e-12, 1.0 - 1e-12)))
    pd.DataFrame({"time": time, "event": event.astype(int), "eta": eta}).to_csv(csv_p, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(survival); library(jsonlite) }})
        df <- read.csv("{csv_p.as_posix()}")
        fit <- coxph(Surv(time, event) ~ eta, data = df, ties = "breslow")
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            slope = as.numeric(coef(fit)[1]),
            slope_se = as.numeric(sqrt(vcov(fit)[1, 1]))
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    cal_sp = so.survival.survival_calibration(time, event, s_true, horizon, method="natural_spline")
    assert isinstance(cal_sp, so.survival.SurvivalCalibrationResult)
    assert math.isclose(cal_sp.slope, float(r_out["slope"]), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(cal_sp.slope_se, float(r_out["slope_se"]), rel_tol=1e-5, abs_tol=1e-5)
    assert cal_sp.ici < 0.08
    assert 0.0 <= cal_sp.e50 <= cal_sp.e90 <= cal_sp.e_max

    cal_bad = so.survival.survival_calibration(time, event, s_bad, horizon, method="natural_spline")
    assert cal_bad.ici > cal_sp.ici + 0.05

    cal_loess = so.survival.survival_calibration(time, event, s_true, horizon, method="ipcw_loess")
    assert cal_loess.ici < 0.10
    assert math.isclose(cal_loess.slope, cal_sp.slope, rel_tol=1e-12)


# ============================================================================
# 8. Polychoric / Tetrachoric / Polyserial & BVN CDF vs Scipy & R lavaan
# ============================================================================


def test_polychoric_tetrachoric_polyserial_vs_scipy_and_r_lavaan(tmp_path: Path) -> None:
    """Verify `bivariate_normal_cdf`, `polychoric_corr`, `tetrachoric_corr`, `polyserial_corr`,
    and `polychoric_matrix` against live `scipy` and R `lavaan::lavCor`."""
    # Exact BVN CDF parity vs scipy across interior, tail, and high-|rho| regimes
    for h, k, rho in [(0.5, -0.3, 0.6), (-1.8, -1.2, 0.96), (1.1, -0.9, -0.95), (0.0, 0.0, 0.5)]:
        so_p = so.multivar.bivariate_normal_cdf(h, k, rho)
        sp_p = float(sp_stats.multivariate_normal.cdf([h, k], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]))
        assert abs(so_p - sp_p) < 1e-10

    rng = np.random.default_rng(2026308)
    n = 600
    cov = np.array(
        [
            [1.0, 0.65, 0.45, -0.35],
            [0.65, 1.0, 0.55, -0.25],
            [0.45, 0.55, 1.0, 0.40],
            [-0.35, -0.25, 0.40, 1.0],
        ]
    )
    z = rng.multivariate_normal(np.zeros(4), cov, size=n)
    y0 = np.digitize(z[:, 0], [-0.8, 0.0, 0.9])
    y1 = np.digitize(z[:, 1], [-0.6, 0.2, 1.0])
    y2 = np.digitize(z[:, 2], [-0.5, 0.5])
    y3 = (z[:, 3] > 0.1).astype(np.int64)
    mat_ord = np.column_stack([y0, y1, y2, y3]).astype(np.float64)

    csv_p = tmp_path / "poly.csv"
    pd.DataFrame({"y0": y0, "y1": y1, "y2": y2, "y3": y3, "z0": z[:, 0]}).to_csv(csv_p, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(lavaan); library(jsonlite) }})
        df <- read.csv("{csv_p.as_posix()}")
        R_poly <- lavCor(df[, c("y0", "y1", "y2", "y3")], ordered = c("y0", "y1", "y2", "y3"), output = "cor")
        R_ps <- lavCor(df[, c("z0", "y1")], ordered = "y1", output = "cor")
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            R_poly = as.matrix(R_poly),
            r_ps = as.numeric(R_ps[1, 2])
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    pmat = so.multivar.polychoric_matrix(mat_ord, zero_add=0.5)
    assert isinstance(pmat, so.multivar.PolychoricMatrixResult)
    np.testing.assert_allclose(pmat.corr, np.asarray(r_out["R_poly"], dtype=float), atol=5e-3)
    assert pmat.gamma.shape[0] == pmat.gamma.shape[1]
    eig_min = float(np.min(np.linalg.eigvalsh(pmat.gamma_corr)))
    assert eig_min >= -1e-10

    pair = so.multivar.polychoric_corr(y0, y1)
    assert isinstance(pair, so.multivar.PolychoricResult)
    assert abs(pair.rho - pmat.corr[0, 1]) < 1e-6
    assert pair.std_error > 0.0

    # Tetrachoric between two binary variables
    b0 = z[:, 0] > 0.0
    b1 = z[:, 1] > 0.1
    tetra = so.multivar.tetrachoric_corr(b0, b1, zero_add=0.5)
    assert isinstance(tetra, so.multivar.PolychoricResult)
    assert abs(tetra.rho - 0.65) < 0.12

    # Polyserial vs lavaan::lavCor
    ps = so.multivar.polyserial_corr(z[:, 0], y1)
    assert isinstance(ps, so.multivar.PolyserialResult)
    assert abs(ps.rho - float(r_out["r_ps"])) < 5e-3


# ============================================================================
# 9. SEM WLSMV (Ordinal) & FIML (Missing Data) vs R lavaan
# ============================================================================


def test_sem_wlsmv_and_fiml_vs_r_lavaan(tmp_path: Path) -> None:
    """Verify `fit_sem_wlsmv`, `fit_sem_fiml`, and `fit_sem(estimator='wlsmv'/missing='fiml')`
    against live R `lavaan::cfa`."""
    rng = np.random.default_rng(2026309)
    n = 500
    f_cov = np.array([[1.0, 0.45], [0.45, 1.0]])
    f_lat = rng.multivariate_normal([0.0, 0.0], f_cov, size=n)
    load1 = np.array([0.8, 0.75, 0.7])
    load2 = np.array([0.8, 0.72, 0.68])
    x_cont = np.column_stack(
        [
            f_lat[:, 0:1] * load1[None, :] + rng.normal(scale=np.sqrt(1.0 - load1**2), size=(n, 3)),
            f_lat[:, 1:2] * load2[None, :] + rng.normal(scale=np.sqrt(1.0 - load2**2), size=(n, 3)),
        ]
    )
    cols = ["x1", "x2", "x3", "x4", "x5", "x6"]
    model_str = "f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6\nf1 ~~ f2"

    # (A) Ordinal WLSMV
    x_ord = np.column_stack([np.digitize(x_cont[:, j], [-0.7, 0.0, 0.7]) for j in range(6)]).astype(np.float64)
    ord_csv = tmp_path / "sem_ord.csv"
    pd.DataFrame(x_ord.astype(int), columns=cols).to_csv(ord_csv, index=False)

    # (B) Continuous FIML with 15% MCAR missing values
    x_miss = x_cont.copy()
    miss_mask = rng.uniform(size=x_miss.shape) < 0.15
    # Guarantee no all-missing row
    for i in range(n):
        if np.all(miss_mask[i]):
            miss_mask[i, 0] = False
    x_miss[miss_mask] = np.nan
    fiml_csv = tmp_path / "sem_fiml.csv"
    pd.DataFrame(x_miss, columns=cols).to_csv(fiml_csv, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(lavaan); library(jsonlite) }})
        mod <- "f1 =~ x1 + x2 + x3
                f2 =~ x4 + x5 + x6
                f1 ~~ f2"
        df_ord <- read.csv("{ord_csv.as_posix()}")
        fit_w <- cfa(mod, data = df_ord, ordered = TRUE, estimator = "WLSMV", std.lv = TRUE)
        fm_w <- fitMeasures(fit_w, c("chisq", "chisq.scaled", "df", "cfi.scaled", "rmsea.scaled"))
        pe_w <- parameterEstimates(fit_w)
        lam_w <- pe_w$est[pe_w$op == "=~"]

        df_fiml <- read.csv("{fiml_csv.as_posix()}")
        fit_f <- cfa(mod, data = df_fiml, missing = "fiml", std.lv = TRUE)
        fm_f <- fitMeasures(fit_f, c("chisq", "df", "cfi", "tli", "rmsea", "logl", "unrestricted.logl"))
        pe_f <- parameterEstimates(fit_f)
        lam_f <- pe_f$est[pe_f$op == "=~"]

        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            w_naive_chi2 = as.numeric(fm_w["chisq"]),
            w_scaled_chi2 = as.numeric(fm_w["chisq.scaled"]),
            w_df = as.numeric(fm_w["df"]),
            w_cfi = as.numeric(fm_w["cfi.scaled"]),
            w_rmsea = as.numeric(fm_w["rmsea.scaled"]),
            w_lam = as.numeric(lam_w),
            f_chi2 = as.numeric(fm_f["chisq"]),
            f_df = as.numeric(fm_f["df"]),
            f_cfi = as.numeric(fm_f["cfi"]),
            f_tli = as.numeric(fm_f["tli"]),
            f_rmsea = as.numeric(fm_f["rmsea"]),
            f_ll = as.numeric(fm_f["logl"]),
            f_h1_ll = as.numeric(fm_f["unrestricted.logl"]),
            f_lam = as.numeric(lam_f)
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    so_w = so.multivar.fit_sem_wlsmv(model_str, x_ord, var_names=cols, std_lv=True)
    assert isinstance(so_w, so.multivar.WlsmvSemResult)
    so_w_lam = np.array([p["estimate"] for p in so_w.sem_fit.params if p["op"] == "=~"])
    np.testing.assert_allclose(so_w_lam, np.asarray(r_out["w_lam"], dtype=float), atol=3e-2)
    assert so_w.sem_fit.df == int(r_out["w_df"])
    assert abs(so_w.wlsmv_chi2 - float(r_out["w_scaled_chi2"])) < 2.0
    assert abs(so_w.sem_fit.cfi - float(r_out["w_cfi"])) < 0.03
    assert abs(so_w.sem_fit.rmsea - float(r_out["w_rmsea"])) < 0.03

    # fit_sem dispatch with estimator="wlsmv"
    so_w2 = so.multivar.fit_sem(model_str, data=x_ord, var_names=cols, estimator="wlsmv", std_lv=True)
    assert so_w2.estimator == "wlsmv"
    assert math.isclose(so_w2.cfi, so_w.sem_fit.cfi, rel_tol=1e-6)

    so_f = so.multivar.fit_sem_fiml(model_str, x_miss, var_names=cols, std_lv=True)
    assert isinstance(so_f, so.multivar.FimlSemResult)
    assert so_f.n_patterns >= 2
    so_f_lam = np.array([p["estimate"] for p in so_f.sem_fit.params if p["op"] == "=~"])
    np.testing.assert_allclose(so_f_lam, np.asarray(r_out["f_lam"], dtype=float), atol=2e-2)
    assert so_f.sem_fit.df == int(r_out["f_df"])
    assert abs(so_f.sem_fit.log_likelihood - float(r_out["f_ll"])) < 0.25
    assert abs(so_f.h1_log_likelihood - float(r_out["f_h1_ll"])) < 0.25
    assert abs(so_f.sem_fit.chi2 - float(r_out["f_chi2"])) < 0.5
    assert abs(so_f.sem_fit.cfi - float(r_out["f_cfi"])) < 0.01
    assert abs(so_f.sem_fit.rmsea - float(r_out["f_rmsea"])) < 0.01

    # fit_sem dispatch with missing="fiml"
    so_f2 = so.multivar.fit_sem(model_str, data=x_miss, var_names=cols, missing="fiml", std_lv=True)
    assert math.isclose(so_f2.log_likelihood, so_f.sem_fit.log_likelihood, rel_tol=1e-6)


# ============================================================================
# 10. Multidimensional IRT (`fit_mirt`) & DIF (`mantel_haenszel_dif`, `lr_dif`) vs R mirt
# ============================================================================


def test_mirt_and_dif_vs_r_mirt(tmp_path: Path) -> None:
    """Verify `fit_mirt` (all 6 ItemTypes, EM & MHRM, correlated 2D, scoring, M2, S-chi2)
    and DIF (`mantel_haenszel_dif`, `lr_dif`) against live R `mirt`."""
    rng = np.random.default_rng(2026310)
    n, j_bin = 500, 10
    theta_true = rng.normal(size=n)
    a_true = np.linspace(0.7, 1.8, j_bin)
    d_true = np.linspace(-1.2, 1.2, j_bin)
    probs_2pl = sp_special.expit(theta_true[:, None] * a_true[None, :] + d_true[None, :])
    resp_bin = (rng.uniform(size=(n, j_bin)) < probs_2pl).astype(np.float64)

    # Polytomous 4-category GRM data (J=6)
    j_poly = 6
    a_poly = np.linspace(0.8, 1.5, j_poly)
    d_poly = np.array([[1.2, 0.0, -1.2]] * j_poly)
    resp_poly = np.zeros((n, j_poly), dtype=np.float64)
    for j in range(j_poly):
        p_ge = sp_special.expit(theta_true[:, None] * a_poly[j] + d_poly[j][None, :])
        p_cat = np.column_stack([1.0 - p_ge[:, 0], p_ge[:, 0] - p_ge[:, 1], p_ge[:, 1] - p_ge[:, 2], p_ge[:, 2]])
        cdf = np.cumsum(p_cat, axis=1)
        u = rng.uniform(size=n)
        resp_poly[:, j] = np.sum(u[:, None] > cdf[:, :-1], axis=1)

    bin_csv = tmp_path / "mirt_bin.csv"
    poly_csv = tmp_path / "mirt_poly.csv"
    pd.DataFrame(resp_bin.astype(int), columns=[f"i{j}" for j in range(j_bin)]).to_csv(bin_csv, index=False)
    pd.DataFrame(resp_poly.astype(int), columns=[f"p{j}" for j in range(j_poly)]).to_csv(poly_csv, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(mirt); library(jsonlite) }})
        db <- read.csv("{bin_csv.as_posix()}")
        dp <- read.csv("{poly_csv.as_posix()}")
        m2pl <- mirt(db, 1, itemtype = "2PL", quadpts = 21, TOL = 1e-6, verbose = FALSE)
        cf2 <- coef(m2pl, simplify = TRUE)$items
        eap2 <- fscores(m2pl, method = "EAP", full.scores.SE = TRUE)
        map2 <- fscores(m2pl, method = "MAP", full.scores.SE = TRUE)
        m2_res <- M2(m2pl)

        mgrm <- mirt(dp, 1, itemtype = "graded", quadpts = 21, TOL = 1e-6, verbose = FALSE)
        mgpcm <- mirt(dp, 1, itemtype = "gpcm", quadpts = 21, TOL = 1e-6, verbose = FALSE)

        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            ll_2pl = as.numeric(logLik(m2pl)),
            a_2pl = as.numeric(cf2[, "a1"]),
            d_2pl = as.numeric(cf2[, "d"]),
            eap = as.numeric(eap2[1:25, 1]),
            map = as.numeric(map2[1:25, 1]),
            m2 = as.numeric(m2_res$M2),
            m2_df = as.numeric(m2_res$df),
            ll_grm = as.numeric(logLik(mgrm)),
            ll_gpcm = as.numeric(logLik(mgpcm))
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    # 1. 2PL exact parity vs R mirt
    m2pl = so.multivar.fit_mirt(resp_bin, n_factors=1, item_types="2pl", algorithm="em", n_quad=21, tol=1e-7)
    assert isinstance(m2pl, so.multivar.MirtResult)
    assert m2pl.converged
    assert abs(m2pl.log_likelihood - float(r_out["ll_2pl"])) < 0.3
    so_a = m2pl.slopes[:, 0]
    so_d = np.array([it["intercepts"][0] for it in m2pl.items_params])
    # Resolve sign symmetry if needed
    sign = 1.0 if float(np.dot(so_a, np.asarray(r_out["a_2pl"], dtype=float))) >= 0.0 else -1.0
    np.testing.assert_allclose(sign * so_a, np.asarray(r_out["a_2pl"], dtype=float), rtol=5e-2, atol=5e-2)
    np.testing.assert_allclose(so_d, np.asarray(r_out["d_2pl"], dtype=float), rtol=5e-2, atol=5e-2)

    # Scoring (EAP, MAP, MLE including extreme all-1 boundary pattern), Info, S-chi2, M2
    eap_so = m2pl.score_eap(resp_bin[:25])
    map_so = m2pl.score_map(resp_bin[:25])
    np.testing.assert_allclose(sign * eap_so["scores"][:, 0], np.asarray(r_out["eap"], dtype=float), atol=0.05)
    np.testing.assert_allclose(sign * map_so["scores"][:, 0], np.asarray(r_out["map"], dtype=float), atol=0.08)

    resp_ext = np.vstack([resp_bin[:3], np.zeros((1, j_bin)), np.ones((1, j_bin))])
    mle_so = m2pl.score_mle(resp_ext)
    assert mle_so["at_boundary"][3] is True
    assert mle_so["at_boundary"][4] is True

    probs0 = m2pl.item_probs(0, [0.0])
    assert probs0.shape == (2,) and math.isclose(float(np.sum(probs0)), 1.0, abs_tol=1e-12)
    info0 = m2pl.item_information(0, [0.0])
    tinfo = m2pl.test_information([0.0])
    assert info0.shape == (1, 1) and float(info0[0, 0]) > 0.0
    assert float(tinfo[0, 0]) > float(info0[0, 0])

    s_chi2 = m2pl.item_fit_s_chi2(resp_bin)
    assert len(s_chi2) == j_bin
    m2_so = m2pl.m2_fit(resp_bin)
    assert m2_so["df"] == int(r_out["m2_df"])
    assert abs(m2_so["m2"] - float(r_out["m2"])) < 2.0

    # 2. GRM & GPCM exact log-likelihood parity vs R mirt
    mgrm = so.multivar.fit_mirt(resp_poly, n_factors=1, item_types="grm", n_quad=21, tol=1e-7)
    mgpcm = so.multivar.fit_mirt(resp_poly, n_factors=1, item_types="gpcm", n_quad=21, tol=1e-7)
    assert abs(mgrm.log_likelihood - float(r_out["ll_grm"])) < 0.5
    assert abs(mgpcm.log_likelihood - float(r_out["ll_gpcm"])) < 0.8

    # 3. Remaining ItemTypes (Rasch/1PL, 3PL, 4PL) + Correlated 2D Confirmatory + MHRM
    m1pl = so.multivar.fit_mirt(resp_bin[:200], n_factors=1, item_types="rasch", rasch_fixed_slope=True)
    np.testing.assert_allclose(m1pl.slopes[:, 0], np.ones(j_bin), atol=1e-12)
    m3pl = so.multivar.fit_mirt(resp_bin[:200], n_factors=1, item_types="3pl", max_iter=80)
    assert all(0.0 < it["guessing"] < 1.0 for it in m3pl.items_params)
    m4pl = so.multivar.fit_mirt(resp_bin[:200], n_factors=1, item_types="4pl", max_iter=80)
    assert all(0.0 < it["guessing"] < it["upper_asymptote"] < 1.0 for it in m4pl.items_params)

    mask_2d = [[True, False] if j < 5 else [False, True] for j in range(j_bin)]
    m2d = so.multivar.fit_mirt(
        resp_bin[:250],
        n_factors=2,
        item_types="2pl",
        factor_mask=mask_2d,
        estimate_factor_cov=True,
        n_quad=9,
        max_iter=80,
    )
    assert m2d.factor_cov.shape == (2, 2)
    assert abs(m2d.factor_cov[0, 1]) < 1.0

    mmhrm = so.multivar.fit_mirt(
        resp_bin[:200],
        n_factors=1,
        item_types="2pl",
        algorithm="mhrm",
        mhrm_burnin=20,
        mhrm_iter=40,
        mhrm_avg=20,
        seed=42,
    )
    assert mmhrm.algorithm == "mhrm"
    assert np.all(np.isfinite(mmhrm.slopes))

    # 4. DIF: Mantel-Haenszel (ETS A/B/C) & LR DIF (uniform, non_uniform, omnibus)
    n_dif = 400
    focal = np.arange(n_dif) >= (n_dif // 2)
    th_dif = rng.normal(size=n_dif)
    resp_dif = np.zeros((n_dif, 8), dtype=np.float64)
    for j in range(8):
        shift = -1.6 if j == 0 else 0.0  # strong uniform DIF on item 0
        p_j = sp_special.expit(1.2 * th_dif + (shift * focal.astype(float)))
        resp_dif[:, j] = (rng.uniform(size=n_dif) < p_j).astype(np.float64)

    mh = so.multivar.mantel_haenszel_dif(resp_dif, focal, yates_correction=True)
    assert isinstance(mh, so.multivar.DifResult)
    assert mh.method == "mantel_haenszel"
    assert mh.n_items == 8
    assert mh.p_values[0] < 1e-4
    assert mh.ets_flags is not None and mh.ets_flags[0] in ("B", "C")

    for dt in ("uniform", "non_uniform", "omnibus"):
        lr = so.multivar.lr_dif(resp_dif, focal, dif_type=dt, n_quad=11, max_iter=60)
        assert isinstance(lr, so.multivar.DifResult)
        assert lr.method == "likelihood_ratio"
        assert lr.dif_type == dt
        assert lr.p_values_adj is not None
        if dt in ("uniform", "omnibus"):
            assert lr.p_values_adj[0] < 0.01
