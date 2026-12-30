"""Live external-ecosystem oracle tests for Track 4 Slice 4D-2 (`so-bayes::BartModel`
+ `so-multivar::{coda, latent_class, correspondence, mds}`).

Covers EVERY new Slice 4D-2 public Python symbol, method, and enum variant against live
R 4.6.2 (`dbarts 0.9.34`, `compositions 2.0.9`, `poLCA 1.6.0.2`, `mclust`, `FactoMineR 2.18`,
`smacof 2.1.7`, `MASS 7.3.66`, `stats::cmdscale`) and Python (`scikit-learn 1.9.1`):

`statoxide.bayes`:
  - `fit_bart` / `BartResult` (`regression` & `probit`, `.predict()`, `.predict_mean()`,
    `.predict_draws()`, `.idata`, `.vip`, `.sigma_mean`, `psis_loo`/`waic` integration)
    vs live R `dbarts::bart`

`statoxide.multivar`:
  - CoDA: `closure`, `replace_zeros_multiplicative`, `clr`, `inv_clr`, `alr`, `inv_alr`,
    `ilr_basis_matrix`, `ilr`, `inv_ilr` (`helmert` & custom `sbp`), `aitchison_distance`,
    `aitchison_center`, `variation_matrix`, `fit_compositional_regression` /
    `CompositionalRegressionResult`, `fit_compositional_predictor_regression` /
    `CompositionalPredictorResult` vs live R `compositions` & `stats::lm`
  - Latent Class / Profile: `fit_lca` / `LcaResult`, `lca_blrt` / `BlrtResult`, `fit_lpa` /
    `LpaResult` (all 4 `LpaCovProfile`s `equal_diag`, `free_diag`, `equal_full`, `free_full`),
    `lpa_blrt` vs live R `poLCA`, `mclust`, and `sklearn.mixture.GaussianMixture`
  - Correspondence Analysis: `fit_ca` / `CaResult` (`.project_supplementary_rows()`,
    `.project_supplementary_cols()`), `fit_mca` / `McaResult` (`indicator` & `burt`,
    Benzecri & Greenacre adjusted inertias) vs live R `FactoMineR::{CA, MCA}`
  - MDS: `fit_mds` / `MdsResult` (`classical`, `metric_smacof`, `non_metric_smacof`,
    `primary` & `secondary` tie handling, weighted & missing-NaN handling, `.disparities`)
    vs live R `stats::cmdscale`, `smacof::mds`, `MASS::isoMDS`, and `sklearn.manifold.MDS`
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import special as sp_special
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS as SklearnMDS
from sklearn.mixture import GaussianMixture as SklearnGMM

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
        raise AssertionError(
            f"Rscript did not emit JSON marker.\nSTDOUT:\n{stdout}\nSTDERR:\n{proc.stderr}"
        )
    payload = stdout.split(_JSON_MARKER, 1)[1].strip()
    return json.loads(payload)


def _assert_mapping_handle(handle: object) -> None:
    """Quick readonly-mapping contract check on a frozen Slice 4D-2 handle."""
    d = handle.to_dict()  # type: ignore[attr-defined]
    assert isinstance(d, dict) and len(d) > 0
    assert isinstance(handle, Mapping)
    assert not isinstance(handle, dict)
    assert len(handle) == len(d)  # type: ignore[arg-type]
    assert list(handle) == list(d.keys())  # type: ignore[call-overload]
    first_key = next(iter(d.keys()))
    assert first_key in handle  # type: ignore[operator]
    assert handle.get("__missing__", 999) == 999  # type: ignore[attr-defined]
    with pytest.raises(KeyError):
        _ = handle["__missing__"]  # type: ignore[index]


# ============================================================================
# 1. BART Regression vs Live R dbarts::bart
# ============================================================================


def test_bart_regression_vs_r_dbarts(tmp_path: Path) -> None:
    """Verify `fit_bart(kind='regression')` posterior mean, noise SD, VIP, credible/predictive
    coverage, and PSIS-LOO/WAIC integration against live R `dbarts::bart`."""
    rng = np.random.default_rng(2026401)
    n_train, n_test, p = 180, 60, 6
    x_all = rng.uniform(0.0, 1.0, size=(n_train + n_test, p))
    f_true = (
        2.5 * np.sin(np.pi * x_all[:, 0] * x_all[:, 1])
        + 2.0 * (x_all[:, 2] - 0.5) ** 2
        + 1.5 * x_all[:, 3]
    )
    sigma_true = 0.45
    y_all = f_true + rng.normal(scale=sigma_true, size=n_train + n_test)

    x_tr, y_tr = x_all[:n_train], y_all[:n_train]
    x_te, f_te, y_te = x_all[n_train:], f_true[n_train:], y_all[n_train:]

    fit = so.bayes.fit_bart(
        x_tr,
        y_tr,
        kind="regression",
        n_trees=50,
        n_chains=2,
        n_warmup=250,
        n_draws=250,
        thin=1,
        alpha=0.95,
        beta=2.0,
        k=2.0,
        nu=3.0,
        q=0.90,
        numcut=60,
        min_leaf_obs=5,
        compute_log_lik=True,
        seed=42,
    )
    assert isinstance(fit, so.bayes.BartResult)
    _assert_mapping_handle(fit)
    assert fit.kind == "regression"
    assert fit.n_obs == n_train
    assert fit.n_features == p
    assert fit.n_trees == 50
    assert fit.n_chains == 2
    assert fit.n_draws == 250
    assert not fit.constant_y
    assert fit.vip.shape == (p,)
    assert fit.accept_rate.shape == (2,)
    assert fit.f_hat_train.shape == (n_train,)
    assert fit.sigma_draws.shape == (500,)
    assert math.isclose(fit.sigma_mean, float(np.mean(fit.sigma_draws)), rel_tol=1e-12)
    assert 0.20 < fit.sigma_mean < 0.90

    # ArviZ-grade InferenceData + PSIS-LOO / WAIC integration
    idata = fit.idata
    assert isinstance(idata, so.bayes.InferenceData)
    assert idata.n_chains == 2 and idata.n_draws == 250
    ll = idata.log_likelihood()
    assert ll is not None and ll.shape == (2, 250, n_train)
    loo = so.bayes.psis_loo(ll)
    waic = so.bayes.waic(ll)
    assert math.isfinite(loo["elpd_loo"]) and math.isfinite(waic["elpd_waic"])

    # Predictive methods
    pred_mean = fit.predict_mean(x_te)
    pred_draws = fit.predict_draws(x_te)
    pred = fit.predict(x_te, alpha=0.05, seed=123)
    assert pred_mean.shape == (n_test,)
    assert pred_draws.shape == (500, n_test)
    np.testing.assert_allclose(pred_mean, pred_draws.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred["mean"], pred_mean, rtol=1e-12, atol=1e-12)
    assert np.all(pred["credible_lower"] <= pred["mean"] + 1e-12)
    assert np.all(pred["mean"] <= pred["credible_upper"] + 1e-12)
    assert np.all(pred["pred_lower"] <= pred["credible_lower"] + 0.15)
    assert np.all(pred["pred_upper"] >= pred["credible_upper"] - 0.15)

    # Posterior predictive interval coverage on held-out noisy y_te
    pred_cov = float(np.mean((y_te >= pred["pred_lower"]) & (y_te <= pred["pred_upper"])))
    assert pred_cov >= 0.80, f"BART 95% predictive coverage too low: {pred_cov:.3f}"

    # Signal features (0..3) dominate noise features (4..5) in VIP
    assert float(fit.vip[:4].sum()) > float(fit.vip[4:].sum())

    # Constant-y edge case guard
    const_fit = so.bayes.fit_bart(
        x_tr[:30],
        np.full(30, 3.25),
        kind="regression",
        n_trees=10,
        n_chains=1,
        n_warmup=10,
        n_draws=20,
        seed=7,
    )
    assert const_fit.constant_y
    np.testing.assert_allclose(const_fit.predict_mean(x_te[:5]), 3.25, atol=1e-12)

    # Live R oracle: dbarts::bart
    tr_csv = tmp_path / "bart_reg_tr.csv"
    te_csv = tmp_path / "bart_reg_te.csv"
    pd.DataFrame({"y": y_tr, **{f"x{j}": x_tr[:, j] for j in range(p)}}).to_csv(tr_csv, index=False)
    pd.DataFrame({f"x{j}": x_te[:, j] for j in range(p)}).to_csv(te_csv, index=False)
    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(dbarts); library(jsonlite) }})
        set.seed(42)
        tr <- read.csv("{tr_csv.as_posix()}")
        te <- read.csv("{te_csv.as_posix()}")
        Xtr <- as.matrix(tr[, paste0("x", 0:{p - 1})])
        Xte <- as.matrix(te[, paste0("x", 0:{p - 1})])
        fit <- bart(x.train = Xtr, y.train = tr$y, x.test = Xte,
                    ntree = 50L, nskip = 250L, ndpost = 500L, k = 2.0,
                    sigdf = 3, sigquant = 0.90, verbose = FALSE)
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            yhat_test_mean = as.numeric(fit$yhat.test.mean),
            sigma_mean = mean(fit$sigma)
        ), auto_unbox = TRUE, digits = 12))
        """
    )
    r_mean = np.asarray(r_out["yhat_test_mean"], dtype=float)
    r_sigma = float(r_out["sigma_mean"])
    corr_so_r = float(np.corrcoef(pred_mean, r_mean)[0, 1])
    rmse_so = float(np.sqrt(np.mean((pred_mean - f_te) ** 2)))
    rmse_r = float(np.sqrt(np.mean((r_mean - f_te) ** 2)))
    assert corr_so_r > 0.90, f"BART regression corr vs dbarts too low: {corr_so_r:.3f}"
    assert rmse_so < 0.50 and abs(rmse_so - rmse_r) < 0.25
    assert abs(fit.sigma_mean - r_sigma) < 0.25


# ============================================================================
# 2. BART Probit Classification vs Live R dbarts::bart
# ============================================================================


def test_bart_probit_vs_r_dbarts(tmp_path: Path) -> None:
    """Verify `fit_bart(kind='probit')` posterior class probabilities & calibration
    against live R `dbarts::bart` binary probit."""
    rng = np.random.default_rng(2026402)
    n_train, n_test, p = 200, 60, 4
    x_all = rng.normal(size=(n_train + n_test, p))
    eta = 1.4 * x_all[:, 0] - 1.2 * x_all[:, 1] + 0.9 * np.tanh(x_all[:, 0] * x_all[:, 1])
    p_true = sp_special.ndtr(eta)
    y_all = (rng.uniform(size=n_train + n_test) < p_true).astype(np.float64)

    x_tr, y_tr = x_all[:n_train], y_all[:n_train]
    x_te, p_te = x_all[n_train:], p_true[n_train:]

    fit = so.bayes.fit_bart(
        x_tr,
        y_tr,
        kind="probit",
        n_trees=40,
        n_chains=2,
        n_warmup=200,
        n_draws=250,
        k=2.0,
        numcut=50,
        min_leaf_obs=5,
        seed=77,
    )
    assert isinstance(fit, so.bayes.BartResult)
    assert fit.kind == "probit"
    pred = fit.predict(x_te, alpha=0.05, seed=99)
    p_so = pred["mean"]
    assert p_so.shape == (n_test,)
    assert np.all((p_so > 0.0) & (p_so < 1.0))
    assert np.all(np.isfinite(pred["latent_mean"]))
    assert np.all(pred["credible_lower"] <= p_so + 1e-12)
    assert np.all(p_so <= pred["credible_upper"] + 1e-12)

    tr_csv = tmp_path / "bart_probit_tr.csv"
    te_csv = tmp_path / "bart_probit_te.csv"
    pd.DataFrame({"y": y_tr.astype(int), **{f"x{j}": x_tr[:, j] for j in range(p)}}).to_csv(
        tr_csv, index=False
    )
    pd.DataFrame({f"x{j}": x_te[:, j] for j in range(p)}).to_csv(te_csv, index=False)
    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(dbarts); library(jsonlite) }})
        set.seed(77)
        tr <- read.csv("{tr_csv.as_posix()}")
        te <- read.csv("{te_csv.as_posix()}")
        Xtr <- as.matrix(tr[, paste0("x", 0:{p - 1})])
        Xte <- as.matrix(te[, paste0("x", 0:{p - 1})])
        fit <- bart(x.train = Xtr, y.train = as.integer(tr$y), x.test = Xte,
                    ntree = 40L, nskip = 200L, ndpost = 500L, k = 2.0, verbose = FALSE)
        p_hat <- colMeans(pnorm(fit$yhat.test))
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(p_hat = as.numeric(p_hat)), auto_unbox = TRUE, digits = 12))
        """
    )
    p_r = np.asarray(r_out["p_hat"], dtype=float)
    corr_so_r = float(np.corrcoef(p_so, p_r)[0, 1])
    brier_so = float(np.mean((p_so - p_te) ** 2))
    brier_r = float(np.mean((p_r - p_te) ** 2))
    assert corr_so_r > 0.88, f"BART probit corr vs dbarts too low: {corr_so_r:.3f}"
    assert brier_so < 0.05 and abs(brier_so - brier_r) < 0.03


# ============================================================================
# 3. Compositional Data Analysis (CoDA) vs Live R compositions
# ============================================================================


def test_coda_transforms_geometry_and_regression_vs_r_compositions(tmp_path: Path) -> None:
    """Verify all CoDA transforms (`closure`, `replace_zeros_multiplicative`, `clr`, `alr`,
    `ilr` Helmert & custom SBP), Aitchison geometry, and simplex regressions against live
    R `compositions 2.0.9`."""
    rng = np.random.default_rng(2026403)
    n, d = 40, 4
    raw = rng.gamma(shape=2.5, scale=1.0, size=(n, d))
    x_cov = rng.normal(size=(n, 2))
    # Generate response y from CLR of raw + noise
    clr_raw = np.log(raw) - np.log(raw).mean(axis=1, keepdims=True)
    y_real = 2.5 + 1.2 * clr_raw[:, 0] - 0.8 * clr_raw[:, 1] + 0.4 * clr_raw[:, 2] + rng.normal(
        scale=0.3, size=n
    )

    comp_csv = tmp_path / "coda.csv"
    pd.DataFrame(
        {
            **{f"c{j}": raw[:, j] for j in range(d)},
            "x0": x_cov[:, 0],
            "x1": x_cov[:, 1],
            "y": y_real,
        }
    ).to_csv(comp_csv, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(compositions); library(jsonlite) }})
        df <- read.csv("{comp_csv.as_posix()}")
        C <- as.matrix(df[, paste0("c", 0:{d - 1})])
        X <- as.matrix(df[, c("x0", "x1")])
        y <- df$y
        ac <- acomp(C)
        V <- unclass(ilr(ac))
        fit_resp <- lm(V ~ X)
        fit_pred <- lm(y ~ V)
        psi <- ilrBase(D = {d})
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            clo = unclass(clo(C, total = 100.0)),
            clr = unclass(clr(ac)),
            alr_last = unclass(alr(ac, ivar = {d})),
            alr_2 = unclass(alr(ac, ivar = 2)),
            psi = unclass(t(psi)),
            ilr = V,
            center = as.numeric(unclass(mean(ac))),
            variation = unclass(variation(ac)),
            d01 = as.numeric(dist(unclass(clr(ac[1:2, ])))),
            resp_coef = unname(coef(fit_resp)),
            pred_coef = as.numeric(coef(fit_pred)),
            pred_r2 = summary(fit_pred)$r.squared,
            pred_sigma = summary(fit_pred)$sigma
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    # 1. Closure & multiplicative zero replacement
    clo_so = so.multivar.closure(raw, kappa=100.0)
    np.testing.assert_allclose(clo_so, np.asarray(r_out["clo"]), rtol=1e-12, atol=1e-12)

    raw_zero = raw[:6].copy()
    raw_zero[0, 1] = 0.0
    raw_zero[2, 0] = 0.0
    raw_zero[2, 3] = 0.0
    dl = np.array([0.01, 0.02, 0.015, 0.005])
    rep = so.multivar.replace_zeros_multiplicative(raw_zero, dl, kappa=1.0)
    assert np.all(rep > 0.0)
    np.testing.assert_allclose(rep.sum(axis=1), 1.0, atol=1e-12)
    assert math.isclose(rep[0, 1], 0.02, rel_tol=1e-12)
    assert math.isclose(rep[2, 0], 0.01, rel_tol=1e-12)
    assert math.isclose(rep[2, 3], 0.005, rel_tol=1e-12)

    # 2. CLR / inv_clr
    clr_so = so.multivar.clr(raw)
    np.testing.assert_allclose(clr_so, np.asarray(r_out["clr"]), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(so.multivar.inv_clr(clr_so, kappa=100.0), clo_so, rtol=1e-11)

    # 3. ALR / inv_alr (default last & explicit ref_idx=1 matching R ivar=2)
    alr_last_so = so.multivar.alr(raw)
    alr_1_so = so.multivar.alr(raw, ref_idx=1)
    np.testing.assert_allclose(alr_last_so, np.asarray(r_out["alr_last"]), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(alr_1_so, np.asarray(r_out["alr_2"]), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        so.multivar.inv_alr(alr_last_so, kappa=100.0), clo_so, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        so.multivar.inv_alr(alr_1_so, ref_idx=1, kappa=100.0), clo_so, rtol=1e-11, atol=1e-11
    )

    # 4. ILR Helmert vs R compositions::ilrBase + custom SBP basis
    psi_so = so.multivar.ilr_basis_matrix(d, basis="helmert")
    np.testing.assert_allclose(psi_so, np.asarray(r_out["psi"]), rtol=1e-12, atol=1e-12)
    ilr_so = so.multivar.ilr(raw, basis="helmert")
    np.testing.assert_allclose(ilr_so, np.asarray(r_out["ilr"]), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        so.multivar.inv_ilr(ilr_so, basis="helmert", kappa=100.0), clo_so, rtol=1e-11
    )

    sbp = np.array([[1, 1, -1, -1], [1, -1, 0, 0], [0, 0, 1, -1]], dtype=np.int8)
    psi_sbp = so.multivar.ilr_basis_matrix(d, basis="sbp", sbp=sbp)
    np.testing.assert_allclose(psi_sbp @ psi_sbp.T, np.eye(d - 1), atol=1e-12)
    np.testing.assert_allclose(psi_sbp.sum(axis=1), 0.0, atol=1e-12)
    ilr_sbp = so.multivar.ilr(raw, basis="sbp", sbp=sbp)
    np.testing.assert_allclose(
        so.multivar.inv_ilr(ilr_sbp, basis="sbp", sbp=sbp, kappa=100.0), clo_so, rtol=1e-11
    )

    # 5. Aitchison distance, center & variation matrix
    d01_so = so.multivar.aitchison_distance(raw[0], raw[1])
    assert math.isclose(d01_so, float(r_out["d01"]), rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(d01_so, float(np.linalg.norm(ilr_sbp[0] - ilr_sbp[1])), rel_tol=1e-11)
    center_so = so.multivar.aitchison_center(raw, kappa=1.0)
    np.testing.assert_allclose(center_so, np.asarray(r_out["center"]), rtol=1e-11, atol=1e-11)
    var_so = so.multivar.variation_matrix(raw)
    np.testing.assert_allclose(var_so, np.asarray(r_out["variation"]), rtol=1e-11, atol=1e-11)

    # 6. Simplex-response compositional regression (Helmert vs R + SBP basis invariance)
    reg_h = so.multivar.fit_compositional_regression(raw, x_cov, basis="helmert", kappa=1.0)
    reg_s = so.multivar.fit_compositional_regression(raw, x_cov, basis="sbp", sbp=sbp, kappa=1.0)
    assert isinstance(reg_h, so.multivar.CompositionalRegressionResult)
    _assert_mapping_handle(reg_h)
    np.testing.assert_allclose(reg_h.ilr_coef, np.asarray(r_out["resp_coef"]), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(reg_h.clr_coef, reg_s.clr_coef, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(reg_h.fitted_comp, reg_s.fitted_comp, rtol=1e-11, atol=1e-11)
    assert math.isclose(reg_h.r_squared_aitchison, reg_s.r_squared_aitchison, rel_tol=1e-11)
    np.testing.assert_allclose(reg_h.predict(x_cov[:5]), reg_h.fitted_comp[:5], rtol=1e-11)

    # 7. Compositional-predictor regression (Helmert vs R + SBP basis invariance)
    pred_h = so.multivar.fit_compositional_predictor_regression(y_real, raw, basis="helmert")
    pred_s = so.multivar.fit_compositional_predictor_regression(y_real, raw, basis="sbp", sbp=sbp)
    assert isinstance(pred_h, so.multivar.CompositionalPredictorResult)
    _assert_mapping_handle(pred_h)
    r_pcoef = np.asarray(r_out["pred_coef"], dtype=float)
    assert math.isclose(pred_h.intercept, r_pcoef[0], rel_tol=1e-10, abs_tol=1e-10)
    np.testing.assert_allclose(pred_h.ilr_coef, r_pcoef[1:], rtol=1e-10, atol=1e-10)
    assert math.isclose(pred_h.r_squared, float(r_out["pred_r2"]), rel_tol=1e-10)
    assert math.isclose(pred_h.sigma, float(r_out["pred_sigma"]), rel_tol=1e-10)
    # Exact basis invariance of CLR slopes & SEs
    assert math.isclose(pred_h.intercept, pred_s.intercept, rel_tol=1e-11)
    np.testing.assert_allclose(pred_h.clr_coef, pred_s.clr_coef, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(pred_h.clr_std_errors, pred_s.clr_std_errors, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(pred_h.clr_coef.sum(), 0.0, atol=1e-11)
    np.testing.assert_allclose(pred_h.predict(raw[:5]), pred_h.fitted[:5], rtol=1e-11)


# ============================================================================
# 4. Latent Class Analysis (LCA + BLRT) vs Live R poLCA
# ============================================================================


def test_lca_and_blrt_vs_r_polca(tmp_path: Path) -> None:
    """Verify `fit_lca` and `lca_blrt` against live R `poLCA 1.6.0.2`."""
    rng = np.random.default_rng(2026404)
    n = 320
    # Two well-separated latent classes across 5 polytomous items [2, 3, 2, 3, 2]
    z = (rng.uniform(size=n) < 0.42).astype(int)
    probs = [
        np.array([[0.88, 0.12], [0.15, 0.85]]),
        np.array([[0.75, 0.15, 0.10], [0.10, 0.20, 0.70]]),
        np.array([[0.85, 0.15], [0.20, 0.80]]),
        np.array([[0.70, 0.20, 0.10], [0.12, 0.18, 0.70]]),
        np.array([[0.82, 0.18], [0.18, 0.82]]),
    ]
    y = np.zeros((n, 5), dtype=np.int64)
    for j, pmat in enumerate(probs):
        for i in range(n):
            y[i, j] = rng.choice(pmat.shape[1], p=pmat[z[i]])

    fit = so.multivar.fit_lca(
        y, n_classes=2, n_categories=[2, 3, 2, 3, 2], n_init=12, max_iter=500, tol=1e-9, seed=42
    )
    assert isinstance(fit, so.multivar.LcaResult)
    _assert_mapping_handle(fit)
    assert fit.converged
    assert fit.n_classes == 2 and fit.n_items == 5
    assert fit.responsibilities.shape == (n, 2)
    np.testing.assert_allclose(fit.responsibilities.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(fit.predict_proba(y[:15]), fit.responsibilities[:15], atol=1e-12)
    np.testing.assert_array_equal(fit.predict(y[:15]), fit.predicted_class[:15])

    csv_p = tmp_path / "lca.csv"
    # R poLCA expects 1-based positive integer manifest categories
    pd.DataFrame({f"v{j + 1}": y[:, j] + 1 for j in range(5)}).to_csv(csv_p, index=False)
    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(poLCA); library(jsonlite) }})
        set.seed(42)
        df <- read.csv("{csv_p.as_posix()}")
        f <- cbind(v1, v2, v3, v4, v5) ~ 1
        fit <- poLCA(f, data = df, nclass = 2, nrep = 10, maxiter = 1000, tol = 1e-10, verbose = FALSE)
        ord <- order(fit$P, decreasing = TRUE)
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            llik = as.numeric(fit$llik),
            aic = as.numeric(fit$aic),
            bic = as.numeric(fit$bic),
            Gsq = as.numeric(fit$Gsq),
            Chisq = as.numeric(fit$Chisq),
            npar = as.integer(fit$npar),
            P = as.numeric(fit$P[ord]),
            v1_probs = unname(fit$probs$v1[ord, , drop = FALSE])
        ), auto_unbox = TRUE, digits = 12))
        """
    )
    assert fit.n_params == int(r_out["npar"])
    assert math.isclose(fit.log_likelihood, float(r_out["llik"]), rel_tol=1e-4, abs_tol=1e-3)
    assert math.isclose(fit.aic, float(r_out["aic"]), rel_tol=1e-4, abs_tol=2e-3)
    assert math.isclose(fit.bic, float(r_out["bic"]), rel_tol=1e-4, abs_tol=2e-3)
    assert math.isclose(fit.g2_stat, float(r_out["Gsq"]), rel_tol=1e-3, abs_tol=1e-2)
    assert math.isclose(fit.pearson_chi2, float(r_out["Chisq"]), rel_tol=1e-3, abs_tol=5e-2)
    np.testing.assert_allclose(fit.class_probs, np.asarray(r_out["P"]), atol=1e-2)
    np.testing.assert_allclose(fit.item_probs[0], np.asarray(r_out["v1_probs"]), atol=1e-2)

    # Parametric BLRT: strongly rejects H0: 1 class in favor of 2 classes
    blrt = so.multivar.lca_blrt(y, c_null=1, n_boot=25, n_init=6, max_iter=300, tol=1e-7, seed=42)
    assert isinstance(blrt, so.multivar.BlrtResult)
    _assert_mapping_handle(blrt)
    assert blrt.c_null == 1 and blrt.c_alt == 2 and blrt.n_boot == 25
    assert blrt.lr_stat > 50.0
    assert blrt.p_value <= 0.10
    assert blrt.boot_lr_stats.shape == (25,)


# ============================================================================
# 5. Latent Profile Analysis (LPA + BLRT) vs Live R mclust & sklearn GMM
# ============================================================================


def test_lpa_and_blrt_vs_r_mclust_and_sklearn(tmp_path: Path) -> None:
    """Verify `fit_lpa` across all 4 covariance profiles (`equal_diag`, `free_diag`,
    `equal_full`, `free_full`) and `lpa_blrt` against live R `mclust` and `sklearn` GMM."""
    rng = np.random.default_rng(2026405)
    n_per = 100
    c1 = rng.multivariate_normal([0.0, 0.0, 0.0], [[0.6, 0.25, 0.0], [0.25, 0.6, 0.0], [0.0, 0.0, 0.5]], size=n_per)
    c2 = rng.multivariate_normal([3.5, -2.5, 2.0], [[1.1, -0.35, 0.1], [-0.35, 0.9, 0.0], [0.1, 0.0, 0.8]], size=n_per)
    c3 = rng.multivariate_normal([-3.0, 3.0, -2.5], [[0.5, 0.1, -0.15], [0.1, 0.7, 0.2], [-0.15, 0.2, 0.6]], size=n_per)
    x = np.vstack([c1, c2, c3])

    csv_p = tmp_path / "lpa.csv"
    pd.DataFrame(x, columns=["x0", "x1", "x2"]).to_csv(csv_p, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(mclust); library(jsonlite) }})
        X <- as.matrix(read.csv("{csv_p.as_posix()}"))
        models <- c("EEI", "VVI", "EEE", "VVV")
        res <- list()
        for (m in models) {{
            fit <- Mclust(X, G = 3, modelNames = m, verbose = FALSE)
            res[[m]] <- list(
                loglik = as.numeric(fit$loglik),
                bic = as.numeric(-fit$bic),
                df = as.integer(fit$df)
            )
        }}
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(res, auto_unbox = TRUE, digits = 12))
        """
    )

    profile_map = [
        ("equal_diag", "EEI"),
        ("free_diag", "VVI"),
        ("equal_full", "EEE"),
        ("free_full", "VVV"),
    ]
    for so_prof, mc_name in profile_map:
        fit = so.multivar.fit_lpa(
            x, n_profiles=3, profile=so_prof, reg_covar=1e-6, n_init=12, max_iter=300, tol=1e-7, seed=42
        )
        assert isinstance(fit, so.multivar.LpaResult)
        if so_prof == "equal_diag":
            _assert_mapping_handle(fit)
        assert fit.profile == so_prof
        assert fit.converged
        assert fit.means.shape == (3, 3)
        assert fit.covariances.shape == (3, 3, 3)
        assert fit.n_params == int(r_out[mc_name]["df"])
        assert math.isclose(fit.log_likelihood, float(r_out[mc_name]["loglik"]), rel_tol=2e-3, abs_tol=1.0)
        assert math.isclose(fit.bic, float(r_out[mc_name]["bic"]), rel_tol=2e-3, abs_tol=2.0)
        assert fit.entropy > 0.90
        np.testing.assert_allclose(fit.predict_proba(x[:10]), fit.responsibilities[:10], atol=1e-12)
        np.testing.assert_array_equal(fit.predict(x[:10]), fit.predicted_profile[:10])

    # Cross-check free_full against sklearn.mixture.GaussianMixture
    sk_gmm = SklearnGMM(n_components=3, covariance_type="full", n_init=10, random_state=42).fit(x)
    so_vvv = so.multivar.fit_lpa(x, n_profiles=3, profile="free_full", n_init=12, seed=42)
    assert math.isclose(so_vvv.log_likelihood, float(sk_gmm.score(x) * len(x)), rel_tol=1e-3, abs_tol=0.5)
    assert math.isclose(so_vvv.bic, float(sk_gmm.bic(x)), rel_tol=1e-3, abs_tol=1.0)

    # Parametric BLRT on 2-cluster subset: strongly rejects H0: 1 profile vs 2 profiles
    x_two = np.vstack([c1[:60], c2[:60]])
    blrt = so.multivar.lpa_blrt(
        x_two, c_null=1, n_boot=20, profile="equal_diag", n_init=5, max_iter=200, tol=1e-6, seed=42
    )
    assert isinstance(blrt, so.multivar.BlrtResult)
    assert blrt.c_null == 1 and blrt.c_alt == 2 and blrt.n_boot == 20
    assert blrt.lr_stat > 50.0
    assert blrt.p_value <= 0.10


# ============================================================================
# 6. Correspondence Analysis (CA & MCA) vs Live R FactoMineR
# ============================================================================


def test_ca_and_mca_vs_r_factominer(tmp_path: Path) -> None:
    """Verify `fit_ca` (with supplementary rows & cols) and `fit_mca` (`indicator` & `burt`
    plus Benzecri/Greenacre inertia) against live R `FactoMineR 2.18`."""
    # --- Simple CA ---
    table = np.array(
        [
            [68.0, 119.0, 26.0, 7.0],
            [15.0, 54.0, 14.0, 10.0],
            [5.0, 29.0, 14.0, 16.0],
            [20.0, 84.0, 17.0, 94.0],
            [11.0, 42.0, 28.0, 35.0],
        ]
    )
    sup_rows = np.array([[10.0, 20.0, 5.0, 15.0], [30.0, 10.0, 8.0, 2.0]])
    sup_cols = np.array([[12.0, 5.0], [8.0, 14.0], [3.0, 9.0], [18.0, 22.0], [7.0, 11.0]])

    ca = so.multivar.fit_ca(table, n_components=2)
    assert isinstance(ca, so.multivar.CaResult)
    _assert_mapping_handle(ca)
    sup_r_so = ca.project_supplementary_rows(sup_rows)
    sup_c_so = ca.project_supplementary_cols(sup_cols)
    assert sup_r_so.shape == (2, 2) and sup_c_so.shape == (2, 2)

    ca_csv = tmp_path / "ca.csv"
    full_tab = np.zeros((7, 6))
    full_tab[:5, :4] = table
    full_tab[5:, :4] = sup_rows
    full_tab[:5, 4:] = sup_cols
    pd.DataFrame(full_tab, columns=[f"c{j}" for j in range(6)]).to_csv(ca_csv, index=False)

    # --- Multiple CA ---
    rng = np.random.default_rng(2026406)
    n_mca = 120
    g = rng.integers(0, 3, size=n_mca)
    v0 = np.where(rng.uniform(size=n_mca) < 0.75, g, rng.integers(0, 3, size=n_mca))
    v1 = np.where(rng.uniform(size=n_mca) < 0.70, (g + 1) % 3, rng.integers(0, 3, size=n_mca))
    v2 = np.where(rng.uniform(size=n_mca) < 0.75, (g > 0).astype(int), rng.integers(0, 2, size=n_mca))
    v3 = np.where(rng.uniform(size=n_mca) < 0.65, g, rng.integers(0, 4, size=n_mca))
    cats = np.column_stack([v0, v1, v2, v3]).astype(np.int64)
    mca_csv = tmp_path / "mca.csv"
    pd.DataFrame({f"q{j}": [f"L{j}_{c}" for c in cats[:, j]] for j in range(4)}).to_csv(
        mca_csv, index=False
    )

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(FactoMineR); library(jsonlite) }})
        # CA
        tab <- as.matrix(read.csv("{ca_csv.as_posix()}"))
        ca_fit <- CA(tab, ncp = 2, row.sup = 6:7, col.sup = 5:6, graph = FALSE)
        chi <- chisq.test(tab[1:5, 1:4])
        # MCA
        df_m <- read.csv("{mca_csv.as_posix()}", stringsAsFactors = TRUE)
        mca_ind <- MCA(df_m, ncp = 3, method = "Indicator", graph = FALSE)
        mca_burt <- MCA(df_m, ncp = 3, method = "Burt", graph = FALSE)
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            ca_eig = as.numeric(ca_fit$eig[1:2, 1]),
            ca_total_inertia = as.numeric(chi$statistic) / sum(tab[1:5, 1:4]),
            ca_chi2 = as.numeric(chi$statistic),
            ca_p = as.numeric(chi$p.value),
            ca_row_coord = unname(ca_fit$row$coord),
            ca_col_coord = unname(ca_fit$col$coord),
            ca_row_cos2 = unname(ca_fit$row$cos2),
            ca_col_cos2 = unname(ca_fit$col$cos2),
            ca_row_contrib = unname(ca_fit$row$contrib),
            ca_col_contrib = unname(ca_fit$col$contrib),
            ca_row_sup = unname(ca_fit$row.sup$coord),
            ca_col_sup = unname(ca_fit$col.sup$coord),
            mca_ind_eig = as.numeric(mca_ind$eig[1:3, 1]),
            mca_ind_var_coord = unname(mca_ind$var$coord),
            mca_ind_var_cos2 = unname(mca_ind$var$cos2),
            mca_ind_var_contrib = unname(mca_ind$var$contrib),
            mca_burt_eig = as.numeric(mca_burt$eig[1:3, 1])
        ), auto_unbox = TRUE, digits = 14))
        """
    )

    np.testing.assert_allclose(ca.eigenvalues, np.asarray(r_out["ca_eig"]), rtol=1e-9, atol=1e-9)
    assert math.isclose(ca.total_inertia, float(r_out["ca_total_inertia"]), rel_tol=1e-9)
    assert math.isclose(ca.chi2_stat, float(r_out["ca_chi2"]), rel_tol=1e-9)
    assert math.isclose(ca.chi2_p_value, float(r_out["ca_p"]), rel_tol=1e-9, abs_tol=1e-12)
    np.testing.assert_allclose(np.abs(ca.row_principal_coords), np.abs(np.asarray(r_out["ca_row_coord"])), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(np.abs(ca.col_principal_coords), np.abs(np.asarray(r_out["ca_col_coord"])), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(ca.row_cos2, np.asarray(r_out["ca_row_cos2"]), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(ca.col_cos2, np.asarray(r_out["ca_col_cos2"]), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(100.0 * ca.row_contrib, np.asarray(r_out["ca_row_contrib"]), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(100.0 * ca.col_contrib, np.asarray(r_out["ca_col_contrib"]), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(np.abs(sup_r_so), np.abs(np.asarray(r_out["ca_row_sup"])), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(np.abs(sup_c_so), np.abs(np.asarray(r_out["ca_col_sup"])), rtol=1e-8, atol=1e-8)

    # MCA Indicator & Burt
    mca_ind = so.multivar.fit_mca(cats, n_components=3, method="indicator")
    mca_burt = so.multivar.fit_mca(cats, n_components=3, method="burt")
    assert isinstance(mca_ind, so.multivar.McaResult)
    _assert_mapping_handle(mca_ind)
    assert mca_ind.method == "indicator" and mca_burt.method == "burt"
    np.testing.assert_allclose(mca_ind.eigenvalues, np.asarray(r_out["mca_ind_eig"]), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(mca_burt.eigenvalues, np.asarray(r_out["mca_burt_eig"]), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(mca_burt.eigenvalues, mca_ind.eigenvalues ** 2, rtol=1e-11)
    np.testing.assert_allclose(np.abs(mca_ind.col_principal_coords), np.abs(np.asarray(r_out["mca_ind_var_coord"])), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(mca_ind.col_cos2, np.asarray(r_out["mca_ind_var_cos2"]), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(100.0 * mca_ind.col_contrib, np.asarray(r_out["mca_ind_var_contrib"]), rtol=1e-7, atol=1e-7)
    assert mca_ind.greenacre_total_inertia > 0.0
    assert float(np.sum(mca_ind.benzecri_inertia_ratio)) <= 1.0 + 1e-12


# ============================================================================
# 7. Multidimensional Scaling (Classical, Metric & Non-Metric SMACOF)
#    vs Live R stats::cmdscale, smacof::mds, MASS::isoMDS & sklearn MDS
# ============================================================================


def test_mds_all_methods_vs_r_cmdscale_smacof_mass_and_sklearn(tmp_path: Path) -> None:
    """Verify `fit_mds` across `classical`, `metric_smacof`, and `non_metric_smacof`
    (`primary` & `secondary` ties, weights, and missing NaNs) against live R `cmdscale`,
    `smacof::mds`, `MASS::isoMDS`, and `sklearn.manifold.MDS`."""
    rng = np.random.default_rng(2026407)
    n = 18
    pts = rng.normal(size=(n, 3))
    pts[:, 2] *= 0.35
    d_euc = squareform(pdist(pts))
    # Monotone nonlinear distortion with intentional ties for primary vs secondary tie tests
    d_mono = np.round(d_euc ** 1.35 + 0.15 * d_euc, decimals=1)
    np.fill_diagonal(d_mono, 0.0)
    d_mono = 0.5 * (d_mono + d_mono.T)

    d_euc_csv = tmp_path / "mds_euc.csv"
    d_mono_csv = tmp_path / "mds_mono.csv"
    pd.DataFrame(d_euc).to_csv(d_euc_csv, index=False)
    pd.DataFrame(d_mono).to_csv(d_mono_csv, index=False)

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{ library(smacof); library(MASS); library(jsonlite) }})
        D <- as.matrix(read.csv("{d_euc_csv.as_posix()}"))
        Dm <- as.matrix(read.csv("{d_mono_csv.as_posix()}"))
        cm <- cmdscale(D, k = 2, eig = TRUE)
        sm_rat <- mds(D, ndim = 2, type = "ratio", eps = 1e-10, itmax = 1000)
        sm_ord_p <- mds(Dm, ndim = 2, type = "ordinal", ties = "primary", eps = 1e-9, itmax = 1000)
        sm_ord_s <- mds(Dm, ndim = 2, type = "ordinal", ties = "secondary", eps = 1e-9, itmax = 1000)
        iso <- isoMDS(Dm + 1e-6 * (row(Dm) != col(Dm)), k = 2, trace = FALSE)
        cat("{_JSON_MARKER}\\n")
        cat(toJSON(list(
            cm_eig = as.numeric(cm$eig),
            cm_gof = as.numeric(cm$GOF),
            cm_dist = as.numeric(dist(cm$points)),
            sm_rat_stress = as.numeric(sm_rat$stress),
            sm_ord_p_stress = as.numeric(sm_ord_p$stress),
            sm_ord_s_stress = as.numeric(sm_ord_s$stress),
            iso_stress = as.numeric(iso$stress) / 100.0
        ), auto_unbox = TRUE, digits = 12))
        """
    )

    # 1. Classical Torgerson MDS vs R stats::cmdscale
    m_cls = so.multivar.fit_mds(d_euc, n_components=2, method="classical")
    assert isinstance(m_cls, so.multivar.MdsResult)
    _assert_mapping_handle(m_cls)
    assert m_cls.method == "classical"
    assert m_cls.disparities is None
    assert m_cls.eigenvalues is not None
    np.testing.assert_allclose(m_cls.eigenvalues, np.asarray(r_out["cm_eig"]), rtol=1e-9, atol=1e-9)
    assert m_cls.gof_1 is not None and math.isclose(m_cls.gof_1, float(r_out["cm_gof"][0]), rel_tol=1e-9)
    assert m_cls.gof_2 is not None and math.isclose(m_cls.gof_2, float(r_out["cm_gof"][1]), rel_tol=1e-9)
    np.testing.assert_allclose(pdist(m_cls.coords), np.asarray(r_out["cm_dist"]), rtol=1e-9, atol=1e-9)

    # 2. Metric SMACOF vs R smacof::mds(type="ratio") & sklearn.manifold.MDS
    m_met = so.multivar.fit_mds(
        d_euc, n_components=2, method="metric_smacof", n_init=3, max_iter=1000, tol=1e-10, seed=42
    )
    assert m_met.method == "metric_smacof"
    assert m_met.disparities is not None and m_met.disparities.shape == (n, n)
    assert np.all(np.diff(m_met.stress_history) <= 1e-12)
    assert math.isclose(m_met.stress_1, float(r_out["sm_rat_stress"]), rel_tol=2e-2, abs_tol=2e-3)

    sk_mds = SklearnMDS(
        n_components=2,
        metric=True,
        dissimilarity="precomputed",
        normalized_stress=True,
        n_init=4,
        max_iter=500,
        eps=1e-9,
        random_state=42,
    ).fit(d_euc)
    assert math.isclose(m_met.stress_1, float(sk_mds.stress_), rel_tol=3e-2, abs_tol=3e-3)

    # Weighted Metric SMACOF + missing NaN entry
    w = np.ones((n, n))
    np.fill_diagonal(w, 0.0)
    w[0, 1] = w[1, 0] = 3.0
    d_nan = d_euc.copy()
    d_nan[2, 3] = d_nan[3, 2] = np.nan
    m_w = so.multivar.fit_mds(
        d_nan, n_components=2, method="metric_smacof", weights=w, max_iter=400, tol=1e-8, seed=42
    )
    assert np.all(np.isfinite(m_w.coords))
    assert np.all(np.diff(m_w.stress_history) <= 1e-12)

    # 3. Non-Metric SMACOF (primary & secondary ties) vs R smacof::mds(type="ordinal") & MASS::isoMDS
    m_nm_p = so.multivar.fit_mds(
        d_mono,
        n_components=2,
        method="non_metric_smacof",
        tie_handling="primary",
        n_init=3,
        max_iter=800,
        tol=1e-9,
        seed=42,
    )
    m_nm_s = so.multivar.fit_mds(
        d_mono,
        n_components=2,
        method="non_metric_smacof",
        tie_handling="secondary",
        n_init=3,
        max_iter=800,
        tol=1e-9,
        seed=42,
    )
    assert m_nm_p.method == "non_metric_smacof"
    assert m_nm_p.disparities is not None and m_nm_s.disparities is not None
    # Provably monotone Stress-1 descent at every iteration
    assert np.all(np.diff(m_nm_p.stress_history) <= 1e-12)
    assert np.all(np.diff(m_nm_s.stress_history) <= 1e-12)
    # Close to R smacof ordinal & MASS::isoMDS stress
    assert abs(m_nm_p.stress_1 - float(r_out["sm_ord_p_stress"])) < 0.03
    assert abs(m_nm_s.stress_1 - float(r_out["sm_ord_s_stress"])) < 0.03
    assert abs(m_nm_p.stress_1 - float(r_out["iso_stress"])) < 0.04
    # Secondary tie constraint: equal dissimilarities receive equal disparities
    iu, ju = np.triu_indices(n, k=1)
    dm_vals = d_mono[iu, ju]
    disp_s_vals = m_nm_s.disparities[iu, ju]
    for val in np.unique(dm_vals):
        mask = dm_vals == val
        if np.sum(mask) >= 2:
            assert np.ptp(disp_s_vals[mask]) < 1e-9
