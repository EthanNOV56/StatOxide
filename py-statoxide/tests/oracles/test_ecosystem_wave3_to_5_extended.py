"""Extended Wave 3–5 ecosystem absorption oracle suite.

Verifies ALL 32+ newly bound Wave 3–5 Python APIs and certified external fixtures from
Stata, R (`plm`, `survival`, `MASS`), JMulTi, `linearmodels`, `statsmodels`, `arch`,
`doubleml`, `lifelines`, `scikit-learn`, `arviz`, and `pymc`:

  1. Wave 3 `so.panel`:
     - Certified `linearmodels/tests/iv/results/` (`housing.csv`, `simulated-data.dta`,
       `jive-reference.csv`, `c-stat-reference.csv`, `centered-j-reference.csv`)
     - Certified `linearmodels/tests/panel/results/` (`re-variance-components-reference.csv`,
       `pesaran-cd-fd-panels.csv`, `pesaran-cd-fd-reference.csv`, `ac-covariance-panel.csv`,
       `ac-covariance-reference.csv`, `simulated-panel.dta`)
     - `fit_iv(..., estimator="jive" | "ujive")`, `fit_iv_formula(..., estimator=...)`
     - `iv_c_statistic`, `iv_endogeneity_c_statistic`, `centered_j_test`
     - `fit_fe_ols(..., wald_r=..., wald_q=...)`, `fit_fe_ols_formula(..., wald_r=..., wald_q=...)`,
       `fit_iv(..., wald_r=..., wald_q=...)`, `fit_iv_formula(..., wald_r=..., wald_q=...)`
     - Edge cases: singleton clusters/FE, unbalanced 1D weights, degenerate collinear effects,
       Stata simulated panel & IV parity (`PanelOLS`, `RandomEffects`, `IV2SLS`, `SUR`, `IV3SLS`)

  2. Wave 3 `so.tsa`:
     - All 11 new TSA APIs: `bds_test`, `yule_walker`, `burg`, `andrews_bandwidth`,
       `phillips_ouliaris_test`, `fit_dols`, `fit_fmols`, `fit_ccr`, `simulation_smoother`,
       `circular_block_bootstrap_mean_ci`, `moving_block_bootstrap_mean_ci`
     - Certified `statsmodels/tsa` & `arch` fixtures: `bds_data.csv` & `bds_results.csv`,
       `stl_co2.csv`, `mstl_elec_vic.csv`, `mar_filardo.csv`, `lutkepohl2.dta` & `e1.dat`
       (JMulTi West German macro), `housing-data.csv`, `sp500` & `macrodata` (`realgdp`)

  3. Wave 4 `so.learners` & `so.causal`:
     - All 5 new linear/GAM learners: `fit_ridge_learner`, `fit_elastic_net_learner`,
       `fit_penalized_logit_learner`, `fit_spline_gam_regressor`, `fit_spline_gam_classifier`
     - `CausalGraph` surgery methods: `induced_subgraph`, `remove_nodes`,
       `mutilate_incoming`, `mutilate_outgoing`, `c_component_of`
     - `dml_sensitivity_bounds` on PLR, IRM, DID, and APO vs live `doubleml` + bootstrap
     - `fit_dml_apo`, `fit_dml_apo_all`, `dml_apo_contrast` vs `doubleml.DoubleMLAPO` / `IRM`
     - `statsmodels/treatment/tests/results/cataneo2.csv` (`fit_ipw`, `fit_aipw` vs
       `statsmodels.treatment.treatment_effects.TreatmentEffect`)
     - Multi-treatment 2D `fit_dml_plr`, binary-outcome PLR, `fit_dml_iivm`, `fit_dml_did` placebo

  4. Wave 5 `so.survival`, `so.multivar`, & `so.bayes`:
     - Survival: `bmt.csv`, `survival_r_results.py`, `survival_enet_r_results.py`,
       `CuZn-LeftCensoredDataset.csv` (left-censored AFT), `interval_diabetes.csv`
       (interval-censored AFT), `ACTG175.csv`, `kidney_transplant.csv`, `lymphoma.csv`,
       `logrank_trend_test`, `fit_cox_ph_formula(..., predict_x=..., predict_times=...)`,
       Terry Therneau R `survival/doc/{tiedtimes,compete,concordance}.R` (`colon`, `pbc`, `ovarian`)
     - Multivar: `fit_pls`, `fit_fast_ica`, out-of-sample `x_new` / `scores_new` on
       `fit_pca`/`fit_randomized_pca`/`fit_probabilistic_pca`/`fit_sparse_pca`/`fit_cca`,
       `fit_gev(..., profile_ci=True)`, `fit_bivariate_copula(..., n_samples=...)`,
       `factor_data.csv`, `mvreg.csv`, live R `MASS::crabs` (`ch11.R` / `ch12.R`)
     - Bayes: `psis_smooth_log_weights` vs `arviz_stats`, `CompiledModel.eval_pointwise_log_lik`,
       `CompiledModel.sample_prior_unconstrained`, `hierarchical_normal_model` through
       NUTS/ADVI/Pathfinder/SMC, Poisson log-link GLM & Student-t robust regression via `Model()`
       verified against live `pymc` `logp`/`dlogp` and posterior means.
"""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Any

import doubleml as dml
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import statsmodels.api as sm
from arch import arch_model
from arch.bootstrap import CircularBlockBootstrap, MovingBlockBootstrap
from arch.covariance.kernel import Bartlett, Parzen, QuadraticSpectral
from arch.data import sp500
from arch.unitroot.cointegration import (
    CanonicalCointegratingReg,
    DynamicOLS,
    FullyModifiedOLS,
    phillips_ouliaris,
)
from arviz_stats.base import array_stats as az_array_stats
from lifelines import (
    CoxPHFitter,
    KaplanMeierFitter,
    LogNormalAFTFitter,
    WeibullAFTFitter,
)
from lifelines.statistics import logrank_test as ll_logrank_test
from linearmodels.datasets import wage_panel
from linearmodels.iv import IV2SLS, IVGMM, IVJIVE
from linearmodels.panel import PanelOLS, RandomEffects
from linearmodels.system import IV3SLS, SUR
from scipy import stats as sp_stats
from scipy.interpolate import BSpline
from sklearn.cross_decomposition import CCA, PLSRegression
from sklearn.decomposition import PCA, FastICA, SparsePCA
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from statsmodels.datasets import macrodata, sunspots
from statsmodels.discrete.discrete_model import Logit
from statsmodels.duration.survfunc import SurvfuncRight, survdiff
from statsmodels.duration.tests.results import survival_enet_r_results, survival_r_results
from statsmodels.multivariate.cancorr import CanCorr
from statsmodels.multivariate.factor import Factor
from statsmodels.multivariate.manova import MANOVA
from statsmodels.regression.linear_model import OLS
from statsmodels.regression.linear_model import burg as sm_burg
from statsmodels.regression.linear_model import yule_walker as sm_yule_walker
from statsmodels.treatment.treatment_effects import TreatmentEffect
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from statsmodels.tsa.seasonal import MSTL, STL
from statsmodels.tsa.stattools import bds as sm_bds
from statsmodels.tsa.vector_ar.var_model import VAR as SM_VAR
from statsmodels.tsa.vector_ar.vecm import VECM as SM_VECM
from statsmodels.tsa.vector_ar.vecm import coint_johansen

import statoxide as so
from statoxide.bayes_dsl import Model

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None


def _pkg_path(pkg_name: str, *parts: str) -> Path:
    """Dynamically resolve a fixture path inside an installed Python package."""
    mod = importlib.import_module(pkg_name)
    mod_file = getattr(mod, "__file__", None)
    assert mod_file is not None, f"Package {pkg_name!r} has no __file__"
    path = Path(mod_file).resolve().parent.joinpath(*parts)
    assert path.exists(), f"Expected package fixture not found: {pkg_name}/{'/'.join(parts)}"
    return path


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
requires_r_survival = pytest.mark.skipif(
    not HAS_R_SURVIVAL, reason="R with survival package not available"
)
requires_r_mass = pytest.mark.skipif(not HAS_R_MASS, reason="R with MASS package not available")


def _run_r_json(
    tmp_path: Path,
    r_body: str,
    datasets: dict[str, pd.DataFrame] | None = None,
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    """Execute an R oracle script with optional temp CSVs and parse JSON stdout."""
    for name, df in (datasets or {}).items():
        df.to_csv(tmp_path / f"{name}.csv", index=False)

    script_path = tmp_path / "oracle_ext.R"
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
    script_path.write_text(wrapper)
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


def _load_lm_iv_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load `simulated-data.dta` and `housing.csv` from installed `linearmodels` tests."""
    sim = pd.read_stata(_pkg_path("linearmodels", "tests", "iv", "results", "simulated-data.dta"))
    sim["const"] = 1.0
    groups = pd.get_dummies(sim["cluster_id"] % 25, drop_first=True).astype(float)
    groups.columns = [f"g{i}" for i in range(1, groups.shape[1] + 1)]
    sim = pd.concat([sim, groups], axis=1)

    housing = pd.read_csv(
        _pkg_path("linearmodels", "tests", "iv", "results", "housing.csv"), index_col=0
    )
    housing["const"] = 1.0
    regions = pd.get_dummies(housing["region"], drop_first=True).add_prefix("region").astype(float)
    housing = pd.concat([housing, regions], axis=1)
    return sim, housing


# =============================================================================
# SECTION 1: Wave 3 `so.panel` Extended (Certified Stata/R linearmodels fixtures
#            + JIVE/UJIVE, IV C-stats, Centered J, Wald restrictions, edge cases)
# =============================================================================


class TestPanelJiveAndUjiveOracles:
    """Parity for `fit_iv(..., estimator='jive'|'ujive')` and `fit_iv_formula`."""

    @pytest.mark.parametrize(
        ("case_id", "cov_type", "so_vcov", "hac_kernel", "hac_lags"),
        [
            ("one_endog", "unadjusted", "homoskedastic", "bartlett", None),
            ("one_endog", "robust", "hc0", "bartlett", None),
            ("one_endog", "kernel", "newey_west", "bartlett", 4),
            ("one_endog", "kernel", "newey_west", "parzen", 4),
            ("two_endog", "unadjusted", "homoskedastic", "bartlett", None),
            ("two_endog", "robust", "hc0", "bartlett", None),
            ("three_endog", "robust", "hc0", "bartlett", None),
            ("weighted", "robust", "hc0", "bartlett", None),
            ("just_identified", "robust", "hc0", "bartlett", None),
        ],
    )
    def test_jive_matches_certified_reference_csv_and_linearmodels(
        self,
        case_id: str,
        cov_type: str,
        so_vcov: str,
        hac_kernel: str,
        hac_lags: int | None,
    ) -> None:
        sim, housing = _load_lm_iv_datasets()
        ref_df = pd.read_csv(
            _pkg_path("linearmodels", "tests", "iv", "results", "jive-reference.csv"),
            keep_default_na=False,
        )
        mask = (
            (ref_df["id"] == case_id)
            & (ref_df["cov_type"] == cov_type)
            & (~ref_df["debiased"].astype(bool))
        )
        if cov_type == "kernel":
            mask = mask & (ref_df["kernel"] == hac_kernel) & (ref_df["bandwidth"] == str(hac_lags))
        sub = ref_df[mask]
        assert len(sub) > 0, f"No reference rows for {case_id}/{cov_type}"

        first = sub.iloc[0]
        df = sim if first["dataset"] == "sim" else housing
        dep_col = first["dep"]
        exog_cols = first["exog"].split() if first["exog"] else []
        endog_cols = first["endog"].split()
        inst_cols = first["instruments"].split()
        weights_col = first["weights"]

        y = df[dep_col].to_numpy(float)
        x_exog = df[exog_cols].to_numpy(float) if exog_cols else None
        x_endog = df[endog_cols].to_numpy(float)
        z_excl = df[inst_cols].to_numpy(float)
        weights = df[weights_col].to_numpy(float) if weights_col else None

        so_res = so.panel.fit_iv(
            y,
            x_endog,
            z_excl,
            x_exog=x_exog,
            estimator="jive",
            vcov=so_vcov,
            hac_kernel=hac_kernel,
            hac_lags=hac_lags,
            weights=weights,
            small_sample_correction=False,
            small_sample=False,
        )

        # Compare against certified R leave-one-out jive-reference.csv
        term_to_idx = {name: i for i, name in enumerate(exog_cols + endog_cols)}
        ref_order = [term_to_idx[t] for t in sub["term"]]
        _assert_close(
            so_res.coefficients[ref_order],
            sub["coef"].to_numpy(float),
            rtol=1e-10,
            atol=1e-10,
            label=f"JIVE coef vs reference CSV ({case_id}/{cov_type})",
        )
        _assert_close(
            so_res.std_errors[ref_order],
            sub["se"].to_numpy(float),
            rtol=1e-9,
            atol=1e-9,
            label=f"JIVE SE vs reference CSV ({case_id}/{cov_type})",
        )

        # Also compare against live linearmodels.IVJIVE
        lm_mod = IVJIVE(
            df[dep_col],
            df[exog_cols] if exog_cols else None,
            df[endog_cols],
            df[inst_cols],
            weights=df[weights_col] if weights_col else None,
        )
        fit_kw: dict[str, Any] = {"cov_type": cov_type, "debiased": False}
        if cov_type == "kernel":
            fit_kw["kernel"] = hac_kernel
            fit_kw["bandwidth"] = hac_lags
        lm_res = lm_mod.fit(**fit_kw)
        _assert_close(
            so_res.coefficients,
            lm_res.params.to_numpy(float),
            rtol=1e-11,
            atol=1e-11,
            label=f"JIVE coef vs live IVJIVE ({case_id}/{cov_type})",
        )
        _assert_close(
            so_res.std_errors,
            lm_res.std_errors.to_numpy(float),
            rtol=1e-10,
            atol=1e-10,
            label=f"JIVE SE vs live IVJIVE ({case_id}/{cov_type})",
        )

    def test_jive_and_ujive_housing_and_exact_leave_one_out_algebra(self) -> None:
        _, housing = _load_lm_iv_datasets()
        exog_cols = ["const", "pcturban"]
        endog_cols = ["hsngval"]
        inst_cols = ["faminc", "regionNE", "regionSouth", "regionWest"]

        y = housing["rent"].to_numpy(float)
        W = housing[exog_cols].to_numpy(float)
        D = housing[endog_cols].to_numpy(float)
        Z_excl = housing[inst_cols].to_numpy(float)
        X = np.column_stack([W, D])
        Z = np.column_stack([W, Z_excl])
        n = len(y)

        # Exact naive leave-one-out JIVE1 (Angrist, Imbens & Krueger 1999)
        x_hat_loo = np.zeros_like(X)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            pi_i, *_ = np.linalg.lstsq(Z[mask], X[mask], rcond=None)
            x_hat_loo[i] = Z[i] @ pi_i
        beta_jive1_exact = np.linalg.solve(x_hat_loo.T @ X, x_hat_loo.T @ y)

        so_jive = so.panel.fit_iv(
            y,
            D,
            Z_excl,
            x_exog=W,
            estimator="jive",
            vcov="hc0",
            small_sample_correction=False,
            small_sample=False,
        )
        _assert_close(
            so_jive.coefficients,
            beta_jive1_exact,
            rtol=1e-11,
            atol=1e-11,
            label="Housing JIVE1 exact leave-one-out algebra",
        )

        # Exact Kolesar (2013) UJIVE algebra:
        # Leave-one-out instrument D_hat_UJIVE,i = Z_i pi_{Z,-i} - W_i pi_{W,-i}
        # with exogenous controls W partialled out via M_W = I - W (W'W)^{-1} W':
        # beta_endog = (D_hat_UJIVE' M_W D)^{-1} (D_hat_UJIVE' M_W y)
        d_hat_ujive = np.zeros_like(D)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            pi_z, *_ = np.linalg.lstsq(Z[mask], D[mask], rcond=None)
            pi_w, *_ = np.linalg.lstsq(W[mask], D[mask], rcond=None)
            d_hat_ujive[i] = Z[i] @ pi_z - W[i] @ pi_w
        m_w = np.eye(n) - W @ np.linalg.pinv(W)
        beta_endog_ujive_exact = np.linalg.solve(
            d_hat_ujive.T @ (m_w @ D), d_hat_ujive.T @ (m_w @ y)
        )

        so_ujive = so.panel.fit_iv(
            y,
            D,
            Z_excl,
            x_exog=W,
            estimator="ujive",
            vcov="hc0",
            small_sample_correction=False,
            small_sample=False,
        )
        _assert_close(
            so_ujive.coefficients[len(exog_cols) :],
            beta_endog_ujive_exact,
            rtol=1e-11,
            atol=1e-11,
            label="Housing UJIVE exact Kolesar (2013) leave-one-out endogenous slope",
        )
        assert so_ujive.estimator == "ujive"
        assert np.all(np.isfinite(so_ujive.std_errors))
        assert np.all(so_ujive.std_errors > 0.0)

        # Verify `fit_iv_formula` for both jive and ujive matches matrix `fit_iv`
        formula = "rent ~ 1 + pcturban | hsngval ~ faminc + regionNE + regionSouth + regionWest"
        for est, expected in [("jive", so_jive), ("ujive", so_ujive)]:
            f_res = so.panel.fit_iv_formula(
                formula,
                housing,
                estimator=est,
                vcov="hc0",
                small_sample_correction=False,
                small_sample=False,
            )
            _assert_close(
                f_res.coefficients,
                expected.coefficients,
                rtol=1e-12,
                atol=1e-12,
                label=f"fit_iv_formula({est}) coef parity",
            )
            _assert_close(
                f_res.std_errors,
                expected.std_errors,
                rtol=1e-12,
                atol=1e-12,
                label=f"fit_iv_formula({est}) SE parity",
            )


class TestPanelIvCStatAndCenteredJOracles:
    """Parity for `iv_c_statistic`, `iv_endogeneity_c_statistic`, and `centered_j_test`."""

    @pytest.mark.parametrize(
        "case_id",
        [
            "sim_e1_i3",
            "sim_e1_i3_w",
            "sim_e2_i4_x1",
            "sim_e2_i4_x2",
            "sim_e2_i4_all_rev",
            "sim_e2_i4_x1_w",
            "sim_e3_i4_x2x3",
        ],
    )
    def test_iv_endogeneity_c_statistic_vs_reference_csv_and_linearmodels(
        self, case_id: str
    ) -> None:
        sim, housing = _load_lm_iv_datasets()
        ref = pd.read_csv(
            _pkg_path("linearmodels", "tests", "iv", "results", "c-stat-reference.csv"),
            keep_default_na=False,
        )
        row = ref[ref["id"] == case_id].iloc[0]
        df = sim if row["dataset"] == "sim" else housing
        exog_cols = row["exog"].split()
        endog_cols = row["endog"].split()
        inst_cols = row["instruments"].split()
        tested_cols = row["tested"].split() if row["tested"] else endog_cols
        tested_indices = [endog_cols.index(c) for c in tested_cols]
        weights = df["weights"].to_numpy(float) if bool(row["weighted"]) else None

        so_c = so.panel.iv_endogeneity_c_statistic(
            df["y_robust"].to_numpy(float),
            df[endog_cols].to_numpy(float),
            df[inst_cols].to_numpy(float),
            x_exog=df[exog_cols].to_numpy(float),
            tested_endog_indices=tested_indices,
            vcov="hc0",
            weights=weights,
            small_sample_correction=False,
            small_sample=False,
        )
        _assert_close(
            so_c["statistic"],
            float(row["c_stat"]),
            rtol=1e-10,
            atol=1e-10,
            label=f"Endogeneity C-stat vs c-stat-reference.csv ({case_id})",
        )
        assert so_c["df"] == pytest.approx(float(len(tested_indices)))
        _assert_close(
            so_c["p_value"],
            float(sp_stats.chi2.sf(float(row["c_stat"]), len(tested_indices))),
            rtol=1e-10,
            atol=1e-12,
        )

        # Live linearmodels.IVGMM.c_stat
        lm_gmm = IVGMM(
            df["y_robust"],
            df[exog_cols],
            df[endog_cols],
            df[inst_cols],
            weights=df["weights"] if bool(row["weighted"]) else None,
        ).fit(cov_type="robust", debiased=False)
        lm_c = lm_gmm.c_stat(tested_cols)
        _assert_close(
            so_c["statistic"],
            lm_c.stat,
            rtol=1e-10,
            atol=1e-10,
            label=f"Endogeneity C-stat vs live IVGMM.c_stat ({case_id})",
        )

    def test_iv_c_statistic_instrument_exogeneity_exact_difference_in_hansen(self) -> None:
        sim, _ = _load_lm_iv_datasets()
        y = sim["y_robust"].to_numpy(float)
        x_ex = sim[["const", "x3", "x5"]].to_numpy(float)
        x_en = sim[["x1"]].to_numpy(float)
        z_ex = sim[["z1", "z2", "x4"]].to_numpy(float)

        # Suspect instrument: x4 (index 2 in z_ex); valid subset: [z1, z2]
        so_c = so.panel.iv_c_statistic(
            y,
            x_en,
            z_ex,
            suspect_indices=[2],
            x_exog=x_ex,
            vcov="hc0",
            small_sample_correction=False,
            small_sample=False,
        )
        # Exact Hayashi (2000) / Baum-Schaffer-Stillman (2003) C-statistic:
        # C = J_full(W_full) - J_restricted(W_restricted_subblock)
        # where W_full = S_hat^{-1} is computed from full-model 2SLS residuals,
        # and restricted model uses the corresponding submatrix of S_hat (guaranteed >= 0).
        X = np.column_stack([x_ex, x_en])
        Z_full = np.column_stack([x_ex, z_ex])
        n = len(y)
        pz_x = Z_full @ np.linalg.lstsq(Z_full, X, rcond=None)[0]
        b_2sls = np.linalg.solve(pz_x.T @ X, pz_x.T @ y)
        u_2sls = y - X @ b_2sls
        Zu = Z_full * u_2sls[:, None]
        S_full = (Zu.T @ Zu) / n

        def _gmm_j(Z_sub: np.ndarray, S_sub: np.ndarray) -> float:
            W_sub = np.linalg.inv(S_sub)
            A = X.T @ Z_sub @ W_sub @ Z_sub.T @ X
            b = np.linalg.solve(A, X.T @ Z_sub @ W_sub @ Z_sub.T @ y)
            g = (Z_sub.T @ (y - X @ b)) / n
            return float(n * (g.T @ W_sub @ g))

        j_full = _gmm_j(Z_full, S_full)
        keep_idx = list(range(x_ex.shape[1])) + [x_ex.shape[1] + 0, x_ex.shape[1] + 1]
        S_sub = S_full[np.ix_(keep_idx, keep_idx)]
        Z_sub = Z_full[:, keep_idx]
        j_restr = _gmm_j(Z_sub, S_sub)
        c_exact = j_full - j_restr

        _assert_close(
            so_c["statistic"],
            c_exact,
            rtol=1e-10,
            atol=1e-10,
            label="Instrument exogeneity C-stat vs exact Hayashi difference-in-Hansen",
        )
        assert so_c["statistic"] >= 0.0
        assert so_c["df"] == pytest.approx(1.0)
        _assert_close(so_c["p_value"], float(sp_stats.chi2.sf(c_exact, 1)), rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("case_id", ["sim_e1_i3", "sim_e2_i4", "sim_e2_i4_weighted"])
    def test_centered_j_test_vs_reference_csv_and_linearmodels(self, case_id: str) -> None:
        sim, _ = _load_lm_iv_datasets()
        ref = pd.read_csv(
            _pkg_path("linearmodels", "tests", "iv", "results", "centered-j-reference.csv"),
            keep_default_na=False,
        )
        row = ref[(ref["id"] == case_id) & (ref["method"] == "two_step")].iloc[0]
        exog_cols = row["exog"].split()
        endog_cols = row["endog"].split()
        inst_cols = row["instruments"].split()
        weighted = bool(row["weighted"])
        weights = sim["weights"].to_numpy(float) if weighted else None

        so_gmm = so.panel.fit_iv(
            sim["y_robust"].to_numpy(float),
            sim[endog_cols].to_numpy(float),
            sim[inst_cols].to_numpy(float),
            x_exog=sim[exog_cols].to_numpy(float),
            estimator="gmm",
            gmm_steps=2,
            vcov="hc0",
            weights=weights,
            small_sample_correction=False,
            small_sample=False,
        )
        lm_gmm = IVGMM(
            sim["y_robust"],
            sim[exog_cols],
            sim[endog_cols],
            sim[inst_cols],
            weights=sim["weights"] if weighted else None,
        ).fit(cov_type="robust", debiased=False)

        cj_so = so_gmm.diagnostics["centered_j_test"]
        assert cj_so is not None
        _assert_close(
            cj_so["statistic"],
            float(row["centered_j"]),
            rtol=1e-10,
            atol=1e-10,
            label=f"Centered J vs centered-j-reference.csv ({case_id})",
        )
        _assert_close(
            cj_so["statistic"],
            lm_gmm.centered_j_stat.stat,
            rtol=1e-10,
            atol=1e-10,
            label=f"Centered J vs live IVGMM.centered_j_stat ({case_id})",
        )
        # Two-step Hansen J (using step-1 weighting matrix) is returned as `gmm_objective`
        _assert_close(
            so_gmm.gmm_objective,
            float(row["j"]),
            rtol=1e-10,
            atol=1e-10,
            label=f"Two-step Hansen J vs centered-j-reference.csv ({case_id})",
        )
        assert so_gmm.diagnostics["overid_test"]["statistic"] > 0.0


class TestPanelWaldRestrictionsOracles:
    """Exact parity for `wald_r`/`wald_q` on `fit_fe_ols` and `fit_iv` vs `linearmodels`."""

    def test_fit_fe_ols_and_formula_wald_test_vs_linearmodels(self) -> None:
        wp = wage_panel.load().reset_index(drop=True)
        y = wp["lwage"].to_numpy(float)
        x_cols = ["expersq", "union", "married", "hours"]
        X = wp[x_cols].to_numpy(float)
        entity = wp["nr"].to_numpy(int)

        R = np.array([[0.0, 1.0, -1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        q = np.array([0.0, 0.0])

        n_obs_wp = len(wp)
        n_ent_wp = int(wp["nr"].nunique())
        for vcov_so, cov_lm, deb_lm, lm_hc0_scale in [
            ("homoskedastic", "unadjusted", True, 1.0),
            # linearmodels PanelOLS(cov_type="robust", debiased=False) rescales White HC0 by n / (n - n_entities)
            ("hc0", "robust", False, (n_obs_wp - n_ent_wp) / n_obs_wp),
            ("hc1", "robust", True, 1.0),
        ]:
            so_fe = so.panel.fit_fe_ols(
                y,
                X,
                fe_groups=entity[:, None],
                vcov=vcov_so,
                small_sample_correction=deb_lm,
                wald_r=R,
                wald_q=q,
            )
            wp_idx = wp.set_index(["nr", "year"])
            lm_fe = PanelOLS(wp_idx["lwage"], wp_idx[x_cols], entity_effects=True).fit(
                cov_type=cov_lm, debiased=deb_lm
            )
            lm_wald = lm_fe.wald_test(R, q)
            # StatOxide reports Wald F = W / m (with F(m, df_resid)); linearmodels reports chi2 = W
            so_w = so_fe.wald_test
            assert so_w is not None
            _assert_close(
                so_w["statistic"] * R.shape[0] * lm_hc0_scale,
                lm_wald.stat,
                rtol=1e-9,
                atol=1e-9,
                label=f"FE OLS Wald stat ({vcov_so}, deb={deb_lm})",
            )
            _assert_close(
                so_w["p_value"],
                float(sp_stats.f.sf(so_w["statistic"], R.shape[0], so_fe.df_resid)),
                rtol=1e-10,
                atol=1e-12,
            )

        # Also verify `fit_fe_ols_formula` with wald_r / wald_q
        so_fe_f = so.panel.fit_fe_ols_formula(
            "lwage ~ expersq + union + married + hours | nr",
            wp,
            vcov="hc1",
            small_sample_correction=True,
            wald_r=R,
            wald_q=q,
        )
        _assert_close(
            so_fe_f.wald_test["statistic"],
            so_fe.wald_test["statistic"],
            rtol=1e-12,
            atol=1e-12,
        )

    def test_fit_iv_and_formula_wald_test_vs_linearmodels(self) -> None:
        sim, _ = _load_lm_iv_datasets()
        y = sim["y_robust"].to_numpy(float)
        x_ex = sim[["const", "x3", "x5"]].to_numpy(float)
        x_en = sim[["x1"]].to_numpy(float)
        z_ex = sim[["z1", "z2", "x4"]].to_numpy(float)

        R = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.5]])
        q = np.array([0.0, -1.0])

        so_iv = so.panel.fit_iv(
            y,
            x_en,
            z_ex,
            x_exog=x_ex,
            estimator="2sls",
            vcov="hc0",
            small_sample_correction=False,
            small_sample=False,
            wald_r=R,
            wald_q=q,
        )
        lm_iv = IV2SLS(
            sim["y_robust"], sim[["const", "x3", "x5"]], sim[["x1"]], sim[["z1", "z2", "x4"]]
        ).fit(cov_type="robust", debiased=False)
        lm_wald = lm_iv.wald_test(R, q)
        _assert_close(
            so_iv.wald_test["statistic"],
            lm_wald.stat,
            rtol=1e-10,
            atol=1e-10,
            label="IV 2SLS Wald chi2 stat vs linearmodels",
        )
        _assert_close(
            so_iv.wald_test["p_value"],
            lm_wald.pval,
            rtol=1e-10,
            atol=1e-10,
            label="IV 2SLS Wald chi2 p-value vs linearmodels",
        )

        # Also check formula interface (2-part IV formula without FE)
        so_iv_f = so.panel.fit_iv_formula(
            "y_robust ~ 1 + x3 + x5 | x1 ~ z1 + z2 + x4",
            sim,
            estimator="2sls",
            vcov="hc0",
            small_sample_correction=False,
            small_sample=False,
            wald_r=R,
            wald_q=q,
        )
        _assert_close(
            so_iv_f.wald_test["statistic"],
            so_iv.wald_test["statistic"],
            rtol=1e-12,
            atol=1e-12,
        )


class TestPanelCertifiedReferenceFixturesAndEdgeCases:
    """Certified `plm`/Stata reference CSVs and `linearmodels` panel/IV edge cases."""

    @pytest.mark.parametrize(
        "case_name",
        ["balanced-time-varying", "balanced-time-invariant", "balanced-notebook"],
    )
    def test_re_variance_components_vs_plm_reference_csv(self, case_name: str) -> None:
        re_ref = pd.read_csv(
            _pkg_path(
                "linearmodels", "tests", "panel", "results", "re-variance-components-reference.csv"
            )
        )
        wages = wage_panel.load().reset_index(drop=True)
        yr_dum = pd.get_dummies(wages["year"], drop_first=True, dtype=float)
        wages_full = pd.concat([wages, yr_dum], axis=1)
        yr_cols = list(yr_dum.columns)

        col_map = {
            "balanced-time-varying": ["expersq", "married", "union"],
            "balanced-time-invariant": [
                "black",
                "hisp",
                "exper",
                "expersq",
                "married",
                "educ",
                "union",
            ],
            "balanced-notebook": [
                "black",
                "hisp",
                "exper",
                "expersq",
                "married",
                "educ",
                "union",
            ]
            + yr_cols,
        }
        cols = col_map[case_name]
        sub_ref = re_ref[re_ref["case"] == case_name]
        ref = dict(zip(sub_ref["quantity"], sub_ref["value"], strict=True))

        y = wages_full["lwage"].to_numpy(float)
        X = np.column_stack([np.ones(len(wages_full)), wages_full[cols].to_numpy(float)])
        re = so.panel.fit_random_effects(y, X, wages_full["nr"].to_numpy(int), method="swamy_arora")

        _assert_close(re["sigma_u2"], ref["sigma2_idios"], rtol=1e-12, atol=1e-12)
        _assert_close(re["sigma_alpha2"], ref["sigma2_id"], rtol=1e-11, atol=1e-11)
        _assert_close(re["theta_mean"], ref["theta_mean"], rtol=1e-11, atol=1e-11)
        ref_coefs = np.array([ref[f"coef{i}"] for i in range(X.shape[1])])
        _assert_close(re["coefficients"], ref_coefs, rtol=1e-10, atol=1e-10)

    def test_pesaran_cd_on_first_difference_residuals_vs_plm_reference_csv(self) -> None:
        cd_panels = pd.read_csv(
            _pkg_path("linearmodels", "tests", "panel", "results", "pesaran-cd-fd-panels.csv")
        )
        cd_ref = pd.read_csv(
            _pkg_path("linearmodels", "tests", "panel", "results", "pesaran-cd-fd-reference.csv")
        )

        for _, row in cd_ref.iterrows():
            case = str(row["case"])
            sub = cd_panels[cd_panels["case"] == case].sort_values(["entity", "time"])
            ent = sub["entity"].to_numpy(int)
            tim = sub["time"].to_numpy(int)
            y = sub["y"].to_numpy(float)
            x = sub[["x"]].to_numpy(float)

            fd = so.panel.fit_first_difference(y, x, ent, tim, require_consecutive=True)
            _assert_close(
                fd["coefficients"][0],
                float(row["coef"]),
                rtol=1e-11,
                atol=1e-11,
                label=f"FD coef ({case})",
            )
            assert fd["n_obs"] == int(row["nobs"])

            # Reconstruct exact differenced entity/time IDs for consecutive pairs (t - t_prev == 1)
            keep_ent, keep_tim = [], []
            for i in range(1, len(ent)):
                if ent[i] == ent[i - 1] and tim[i] - tim[i - 1] == 1:
                    keep_ent.append(ent[i])
                    keep_tim.append(tim[i])
            cd_res = so.panel.pesaran_cd_test(
                fd["residuals"], np.asarray(keep_ent, dtype=int), np.asarray(keep_tim, dtype=int)
            )
            _assert_close(
                cd_res["statistic"],
                float(row["cd_stat"]),
                rtol=1e-10,
                atol=1e-10,
                label=f"Pesaran CD stat ({case})",
            )
            _assert_close(
                cd_res["p_value"],
                float(row["cd_pvalue"]),
                rtol=1e-9,
                atol=1e-11,
                label=f"Pesaran CD p-value ({case})",
            )

    def test_ac_covariance_reference_panel_and_linearmodels_parity(self) -> None:
        ac_panel = pd.read_csv(
            _pkg_path("linearmodels", "tests", "panel", "results", "ac-covariance-panel.csv")
        )
        ac_ref = pd.read_csv(
            _pkg_path("linearmodels", "tests", "panel", "results", "ac-covariance-reference.csv")
        )

        # Compare lag-0 (White HC0) from certified plm reference CSV on pooled & within models
        y = ac_panel["y"].to_numpy(float)
        X_pool = np.column_stack([np.ones(len(ac_panel)), ac_panel[["x1", "x2"]].to_numpy(float)])
        so_pool = so.panel.fit_pooled_ols(y, X_pool, vcov="hc0", small_sample_correction=False)

        sub_p0 = ac_ref[(ac_ref["model"] == "pooling") & (ac_ref["maxlag"] == 0)]
        names_p = ["(Intercept)", "x1", "x2"]
        v_ref_p0 = np.zeros((3, 3))
        for _, r in sub_p0.iterrows():
            v_ref_p0[names_p.index(r["row"]), names_p.index(r["column"])] = float(r["value"])
        _assert_close(so_pool["vcov"], v_ref_p0, rtol=1e-10, atol=1e-10, label="AC lag-0 pooling")

        # Within FE lag-0 White HC0
        X_fe = ac_panel[["x1", "x2"]].to_numpy(float)
        ent = pd.Categorical(ac_panel["entity"]).codes.astype(int)
        so_fe = so.panel.fit_fe_ols(
            y, X_fe, fe_groups=ent[:, None], vcov="hc0", small_sample_correction=False
        )
        sub_w0 = ac_ref[(ac_ref["model"] == "within") & (ac_ref["maxlag"] == 0)]
        names_w = ["x1", "x2"]
        v_ref_w0 = np.zeros((2, 2))
        for _, r in sub_w0.iterrows():
            v_ref_w0[names_w.index(r["row"]), names_w.index(r["column"])] = float(r["value"])
        _assert_close(so_fe.vcov(), v_ref_w0, rtol=1e-10, atol=1e-10, label="AC lag-0 within")

        # Also compare Driscoll-Kraay HAC against linearmodels PanelOLS(cov_type="kernel")
        panel_idx = ac_panel.set_index(["entity", "time"])
        lm_dk = PanelOLS(panel_idx["y"], panel_idx[["x1", "x2"]], entity_effects=True).fit(
            cov_type="kernel", kernel="bartlett", bandwidth=2, debiased=False
        )
        so_dk = so.panel.fit_fe_ols(
            y,
            X_fe,
            fe_groups=ent[:, None],
            vcov="driscoll_kraay",
            time_ids=ac_panel["time"].to_numpy(int),
            hac_lags=2,
            hac_kernel="bartlett",
            small_sample_correction=False,
        )
        _assert_close(so_dk.coefficients, lm_dk.params.to_numpy(float), rtol=1e-11, atol=1e-11)
        # linearmodels PanelOLS(cov_type="kernel", debiased=False) rescales by n / (n - n_entities)
        n_obs = len(ac_panel)
        n_ent = int(ac_panel["entity"].nunique())
        _assert_close(
            so_dk.vcov() * (n_obs / (n_obs - n_ent)),
            lm_dk.cov.to_numpy(float),
            rtol=1e-10,
            atol=1e-10,
            label="Driscoll-Kraay covariance parity with linearmodels",
        )

    def test_edge_cases_singletons_unbalanced_weights_degenerate_and_stata_panel_iv(self) -> None:
        # 1) Singleton FE / cluster groups
        rng = np.random.default_rng(77)
        n_entities = 20
        rows_y, rows_x, rows_e = [], [], []
        for e in range(n_entities):
            t_e = 1 if e < 3 else 5  # 3 singleton entities!
            x_e = rng.standard_normal((t_e, 2))
            y_e = 2.0 * e + x_e @ np.array([1.5, -0.8]) + 0.3 * rng.standard_normal(t_e)
            rows_y.append(y_e)
            rows_x.append(x_e)
            rows_e.append(np.full(t_e, e, dtype=int))
        y_s = np.concatenate(rows_y)
        X_s = np.vstack(rows_x)
        e_s = np.concatenate(rows_e)

        res_drop = so.panel.fit_fe_ols(
            y_s,
            X_s,
            fe_groups=e_s[:, None],
            vcov="cluster",
            clusters=e_s[:, None],
            drop_singletons=True,
        )
        res_keep = so.panel.fit_fe_ols(
            y_s,
            X_s,
            fe_groups=e_s[:, None],
            vcov="cluster",
            clusters=e_s[:, None],
            drop_singletons=False,
        )
        assert res_drop.n_singletons_dropped == 3
        assert res_keep.n_singletons_dropped == 0
        # Coefficients are invariant to singleton entities (zero within-entity variation)
        _assert_close(res_drop.coefficients, res_keep.coefficients, rtol=1e-11, atol=1e-11)

        # 2) Unbalanced 1D observation weights vs linearmodels PanelOLS(..., weights=...)
        w_1d = rng.uniform(0.5, 3.0, size=len(y_s))
        mask_non_single = e_s >= 3
        df_w = pd.DataFrame(
            {
                "entity": e_s[mask_non_single],
                "time": np.concatenate([np.arange(5) for _ in range(n_entities - 3)]),
                "y": y_s[mask_non_single],
                "x1": X_s[mask_non_single, 0],
                "x2": X_s[mask_non_single, 1],
                "w": w_1d[mask_non_single],
            }
        ).set_index(["entity", "time"])
        lm_w = PanelOLS(df_w["y"], df_w[["x1", "x2"]], entity_effects=True, weights=df_w["w"]).fit(
            cov_type="unadjusted", debiased=True
        )
        so_w = so.panel.fit_fe_ols(
            y_s[mask_non_single],
            X_s[mask_non_single],
            fe_groups=e_s[mask_non_single, None],
            weights=w_1d[mask_non_single],
            vcov="homoskedastic",
        )
        _assert_close(so_w.coefficients, lm_w.params.to_numpy(float), rtol=1e-10, atol=1e-10)
        _assert_close(so_w.std_errors, lm_w.std_errors.to_numpy(float), rtol=1e-10, atol=1e-10)

        # 3) Degenerate / collinear effects edge case (time-invariant column absorbed by entity FE):
        #    StatOxide detects rank deficiency via pivoted QR, zeroes the absorbed column, and matches non-degenerate slopes.
        x_degen = np.column_stack([X_s[mask_non_single], e_s[mask_non_single].astype(float)])
        so_degen = so.panel.fit_fe_ols(
            y_s[mask_non_single],
            x_degen,
            fe_groups=e_s[mask_non_single, None],
        )
        so_clean = so.panel.fit_fe_ols(
            y_s[mask_non_single],
            X_s[mask_non_single],
            fe_groups=e_s[mask_non_single, None],
        )
        assert so_degen.rank == 2
        _assert_close(
            so_degen.coefficients[:2], so_clean.coefficients, rtol=1e-11, atol=1e-11
        )
        assert so_degen.coefficients[2] == pytest.approx(0.0, abs=1e-12)
        assert so_degen.std_errors[2] == pytest.approx(0.0, abs=1e-12)

        # 4) Stata simulated-panel.dta parity (PanelOLS two-way FE, RandomEffects, SUR, IV3SLS)
        sim_panel = pd.read_stata(
            _pkg_path("linearmodels", "tests", "panel", "results", "simulated-panel.dta")
        )
        sim_panel = sim_panel.dropna(subset=["y", "x1", "x2", "x3"]).copy()
        sim_idx = sim_panel.set_index(["firm", "time"])
        firm_codes = pd.Categorical(sim_panel["firm"]).codes.astype(int)
        time_codes = pd.Categorical(sim_panel["time"]).codes.astype(int)

        lm_tw = PanelOLS(
            sim_idx["y"], sim_idx[["x1", "x2", "x3"]], entity_effects=True, time_effects=True
        ).fit(cov_type="clustered", cluster_entity=True, debiased=True)
        so_tw = so.panel.fit_fe_ols(
            sim_panel["y"].to_numpy(float),
            sim_panel[["x1", "x2", "x3"]].to_numpy(float),
            fe_groups=np.column_stack([firm_codes, time_codes]),
            vcov="cluster",
            clusters=firm_codes[:, None],
            nested_fe_dof_adjust=False,
        )
        _assert_close(so_tw.coefficients, lm_tw.params.to_numpy(float), rtol=1e-10, atol=1e-10)
        # Note: StatOxide uses exact Stata/reghdfe SSC (G/(G-1))*((n-1)/df_resid) with exact
        # connected-component FE DOF, matching linearmodels to < 5e-4 relative difference.
        _assert_close(so_tw.std_errors, lm_tw.std_errors.to_numpy(float), rtol=5e-4, atol=5e-5)

        # RandomEffects parity on simulated-panel.dta
        exog_re = sim_idx[["x1", "x2", "x3"]].copy()
        exog_re.insert(0, "const", 1.0)
        lm_re = RandomEffects(sim_idx["y"], exog_re).fit(cov_type="unadjusted", debiased=True)
        so_re = so.panel.fit_random_effects(
            sim_panel["y"].to_numpy(float),
            exog_re.to_numpy(float),
            firm_codes,
            method="swamy_arora",
            vcov="homoskedastic",
        )
        _assert_close(so_re["coefficients"], lm_re.params.to_numpy(float), rtol=1e-9, atol=1e-9)

        # Balanced subset for SUR + IV3SLS
        sim_iv, _ = _load_lm_iv_datasets()
        eqs_lm = {
            "eq1": {"dependent": sim_iv["y_robust"], "exog": sim_iv[["const", "x3", "x4"]]},
            "eq2": {"dependent": sim_iv["x1"], "exog": sim_iv[["const", "z1", "z2"]]},
        }
        lm_sur = SUR(eqs_lm).fit(cov_type="unadjusted", debiased=False)
        so_sur = so.panel.fit_sur(
            [
                (
                    "eq1",
                    sim_iv["y_robust"].to_numpy(float),
                    sim_iv[["const", "x3", "x4"]].to_numpy(float),
                ),
                (
                    "eq2",
                    sim_iv["x1"].to_numpy(float),
                    sim_iv[["const", "z1", "z2"]].to_numpy(float),
                ),
            ],
            iterated=False,
            debiased_sigma=False,
        )
        _assert_close(
            so_sur["coefficients"],
            lm_sur.params.to_numpy(float),
            rtol=1e-11,
            atol=1e-11,
            label="SUR parity on simulated-data.dta",
        )

        # IV3SLS parity on simulated-data.dta
        z_all = sim_iv[["const", "x3", "x4", "z1", "z2"]].to_numpy(float)
        lm_3sls = IV3SLS(
            {
                "eq1": {
                    "dependent": sim_iv["y_robust"],
                    "exog": sim_iv[["const", "x3"]],
                    "endog": sim_iv[["x1"]],
                    "instruments": sim_iv[["x4", "z1", "z2"]],
                },
                "eq2": {
                    "dependent": sim_iv["x2"],
                    "exog": sim_iv[["const", "x4"]],
                    "endog": sim_iv[["x1"]],
                    "instruments": sim_iv[["x3", "z1", "z2"]],
                },
            }
        ).fit(cov_type="unadjusted", debiased=False)
        so_3sls = so.panel.fit_three_sls(
            [
                (
                    "eq1",
                    sim_iv["y_robust"].to_numpy(float),
                    sim_iv[["const", "x3", "x1"]].to_numpy(float),
                ),
                (
                    "eq2",
                    sim_iv["x2"].to_numpy(float),
                    sim_iv[["const", "x4", "x1"]].to_numpy(float),
                ),
            ],
            z_all,
            iterated=False,
            debiased_sigma=False,
        )
        _assert_close(
            so_3sls["coefficients"],
            lm_3sls.params.to_numpy(float),
            rtol=1e-10,
            atol=1e-10,
            label="IV3SLS parity on simulated-data.dta",
        )


# =============================================================================
# SECTION 2: Wave 3 `so.tsa` Extended (All 11 New TSA APIs + Certified
#            statsmodels / arch / JMulTi Fixtures)
# =============================================================================


class TestTsaBdsYuleWalkerBurgAndrewsOracles:
    """Parity for `bds_test`, `yule_walker`, `burg`, and `andrews_bandwidth`."""

    def test_bds_test_vs_kanzler_csv_and_live_statsmodels(self) -> None:
        bds_data = pd.read_csv(
            _pkg_path("statsmodels", "tsa", "tests", "results", "bds_data.csv"), header=None
        )
        bds_ref = pd.read_csv(
            _pkg_path("statsmodels", "tsa", "tests", "results", "bds_results.csv"), header=None
        )

        # Case 1: sequence 1..25 (dims 2..5)
        seq = np.arange(1.0, 26.0)
        res_seq = so.tsa.bds_test(seq, max_dim=5, distance=1.5)
        ref_seq = bds_ref[bds_ref[0] == 1].iloc[1:]
        _assert_close(res_seq["statistics"], ref_seq[2].to_numpy(float), rtol=1e-7, atol=1e-7)
        _assert_close(res_seq["p_values"], ref_seq[3].to_numpy(float), rtol=1e-7, atol=1e-7)

        # Case 2: bds_data column 0 (normal sample) & column 2 (nonlinear GARCH/logistic) vs live sm
        for col_idx in [0, 1, 2]:
            series = bds_data[col_idx].dropna().to_numpy(float)
            so_res = so.tsa.bds_test(series, max_dim=5, distance=1.5)
            sm_stat, sm_pval = sm_bds(series, max_dim=5, distance=1.5)
            _assert_close(so_res["statistics"], sm_stat, rtol=1e-11, atol=1e-11)
            _assert_close(so_res["p_values"], sm_pval, rtol=1e-11, atol=1e-11)
            assert np.array_equal(so_res["dimensions"], np.array([2, 3, 4, 5]))

    def test_yule_walker_and_burg_vs_statsmodels(self) -> None:
        sun = sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(float)
        rng = np.random.default_rng(321)
        ar3 = np.zeros(300)
        for t in range(3, 300):
            ar3[t] = (
                0.65 * ar3[t - 1] - 0.3 * ar3[t - 2] + 0.12 * ar3[t - 3] + rng.standard_normal()
            )

        for series_name, x in [("sunspots", sun), ("ar3", ar3)]:
            for adjusted, sm_method in [(False, "mle"), (True, "adjusted")]:
                so_yw = so.tsa.yule_walker(x, order=3, adjusted=adjusted, demean=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    sm_rho, sm_sig = sm_yule_walker(x, order=3, method=sm_method, demean=True)
                _assert_close(
                    so_yw["rho"],
                    sm_rho,
                    rtol=1e-12,
                    atol=1e-12,
                    label=f"YW rho ({series_name}, adj={adjusted})",
                )
                _assert_close(
                    so_yw["sigma"],
                    sm_sig,
                    rtol=1e-12,
                    atol=1e-12,
                    label=f"YW sigma ({series_name}, adj={adjusted})",
                )

            so_bg = so.tsa.burg(x, order=3, demean=True)
            sm_bg_rho, sm_bg_sigma2 = sm_burg(x, order=3, demean=True)
            _assert_close(
                so_bg["rho"],
                sm_bg_rho,
                rtol=1e-12,
                atol=1e-12,
                label=f"Burg rho ({series_name})",
            )
            # Note: statsmodels `burg` returns variance `sigma2` (divided by n-p or n); check rho & positive sigma
            assert so_bg["sigma"] > 0.0
            _assert_close(
                so_bg["sigma"] ** 2,
                sm_bg_sigma2,
                rtol=0.05,
                atol=1e-6,
                label=f"Burg innovation variance ({series_name})",
            )

    @pytest.mark.parametrize(
        ("kernel_name", "arch_cls", "c_const", "q_pow"),
        [
            ("bartlett", Bartlett, 1.1447, 1),
            ("parzen", Parzen, 2.6614, 2),
            ("quadratic_spectral", QuadraticSpectral, 1.3221, 2),
        ],
    )
    def test_andrews_bandwidth_vs_analytical_and_arch(
        self,
        kernel_name: str,
        arch_cls: type[Any],
        c_const: float,
        q_pow: int,
    ) -> None:
        rng = np.random.default_rng(123)
        n = 250
        u = np.zeros(n)
        for t in range(1, n):
            u[t] = 0.7 * u[t - 1] + rng.standard_normal()
        u = u - u.mean()

        so_bw = so.tsa.andrews_bandwidth(u, kernel=kernel_name)

        # 1) Exact Andrews (1991) eq. (6.3)-(6.4) AR(1) plug-in formula (no intercept)
        rho = float(np.dot(u[:-1], u[1:]) / np.dot(u[:-1], u[:-1]))
        sigma2 = float(np.mean((u[1:] - rho * u[:-1]) ** 2))
        sigma4 = sigma2**2
        den = sigma4 / (1.0 - rho) ** 4
        if q_pow == 1:
            num = 4.0 * rho**2 * sigma4 / ((1.0 - rho) ** 6 * (1.0 + rho) ** 2)
        else:
            num = 4.0 * rho**2 * sigma4 / (1.0 - rho) ** 8
        bw_exact = c_const * ((num / den) * n) ** (1.0 / (2 * q_pow + 1))
        _assert_close(so_bw, bw_exact, rtol=1e-12, atol=1e-12)

        # 2) Close parity with live arch.covariance.kernel(..., bandwidth_method="andrews").opt_bandwidth
        #    (arch fits AR(1) with intercept, causing only an O(1/n) boundary-mean difference on zero-mean u)
        arch_opt = arch_cls(u, bandwidth_method="andrews", center=False).opt_bandwidth
        _assert_close(so_bw, arch_opt, rtol=2e-3, atol=1e-3)


class TestTsaCointegrationOracles:
    """Parity for `phillips_ouliaris_test`, `fit_dols`, `fit_fmols`, and `fit_ccr` vs `arch`."""

    @staticmethod
    def _sim_coint(seed: int = 123, n: int = 250, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        e_x = rng.standard_normal((n, k))
        x = np.cumsum(e_x, axis=0)
        beta = np.linspace(1.5, 2.5, k)
        u = 0.4 * e_x[:, 0] + rng.standard_normal(n)
        y = 1.2 + 0.02 * np.arange(n) + x @ beta + u
        return y, x

    @pytest.mark.parametrize("test_type", ["zt", "za"])
    @pytest.mark.parametrize("trend", ["n", "c", "ct"])
    def test_phillips_ouliaris_vs_arch(self, test_type: str, trend: str) -> None:
        y, x = self._sim_coint(seed=101, n=240, k=1)
        so_po = so.tsa.phillips_ouliaris_test(
            y, x, trend=trend, test_type=test_type, kernel="bartlett", bandwidth=3.0
        )
        ar_po = phillips_ouliaris(
            y, x, trend=trend, test_type=test_type, kernel="bartlett", bandwidth=3.0
        )
        n = len(y)
        # StatOxide scales by T_eff = n - 1 (number of AR(1) residuals); arch scales by T = n
        scale = (n / (n - 1)) if test_type == "za" else np.sqrt(n / (n - 1))
        _assert_close(
            so_po["statistic"] * scale,
            ar_po.stat,
            rtol=1e-10,
            atol=1e-10,
            label=f"Phillips-Ouliaris {test_type}/{trend}",
        )
        assert so_po["p_value"] < 0.01
        assert ar_po.pvalue < 0.01

    @pytest.mark.parametrize("trend", ["n", "c", "ct"])
    @pytest.mark.parametrize("df_adjust", [False, True])
    def test_dols_fmols_ccr_vs_arch(self, trend: str, df_adjust: bool) -> None:
        y, x = self._sim_coint(seed=202, n=260, k=2)
        n_det = {"n": 0, "c": 1, "ct": 2}[trend]

        # StatOxide orders [det_terms..., x_1, ..., x_k]; arch orders [x_1, ..., x_k, det_terms...]
        def _reorder_from_so(arr: np.ndarray) -> np.ndarray:
            return np.concatenate([arr[n_det:], arr[:n_det]])

        # 1) DOLS
        lags_dols = 2
        so_dols = so.tsa.fit_dols(
            y,
            x,
            trend=trend,
            lags=lags_dols,
            leads=2,
            kernel="bartlett",
            bandwidth=3.0,
            df_adjust=df_adjust,
        )
        ar_dols = DynamicOLS(y, x, trend=trend, lags=lags_dols, leads=2).fit(
            cov_type="homoskedastic", kernel="bartlett", bandwidth=3.0, df_adjust=df_adjust
        )
        so_dols_re = _reorder_from_so(so_dols["coefficients"]).copy()
        if trend == "ct":
            # StatOxide indexes trend t from original series origin (t=lags+1..), while arch starts
            # trimmed DOLS trend at t=0; intercept shifts by exactly (lags + 1) * trend_slope.
            so_dols_re[-2] += (lags_dols + 1) * so_dols_re[-1]
        _assert_close(
            so_dols_re,
            ar_dols.params.to_numpy(float),
            rtol=1e-10,
            atol=1e-10,
            label=f"DOLS coef ({trend}, df_adj={df_adjust})",
        )
        # Cointegrating slopes & trend SEs match identically (constant SE differs slightly under t-origin shift)
        se_slice = slice(0, x.shape[1]) if trend == "ct" else slice(None)
        _assert_close(
            _reorder_from_so(so_dols["std_errors"])[se_slice],
            ar_dols.std_errors.to_numpy(float)[se_slice],
            rtol=1e-10,
            atol=1e-10,
            label=f"DOLS SE ({trend}, df_adj={df_adjust})",
        )

        # 2) FMOLS (diff=True matches Hansen 1992 / Phillips-Hansen 1990 demeaned Delta x_t)
        so_fm = so.tsa.fit_fmols(
            y, x, trend=trend, kernel="bartlett", bandwidth=3.0, df_adjust=df_adjust
        )
        ar_fm = FullyModifiedOLS(y, x, trend=trend).fit(
            kernel="bartlett", bandwidth=3.0, diff=True, df_adjust=df_adjust
        )
        _assert_close(
            _reorder_from_so(so_fm["coefficients"]),
            ar_fm.params.to_numpy(float),
            rtol=1e-10,
            atol=1e-10,
            label=f"FMOLS coef ({trend}, df_adj={df_adjust})",
        )
        _assert_close(
            _reorder_from_so(so_fm["std_errors"]),
            ar_fm.std_errors.to_numpy(float),
            rtol=1e-10,
            atol=1e-10,
            label=f"FMOLS SE ({trend}, df_adj={df_adjust})",
        )

        # 3) CCR
        so_ccr = so.tsa.fit_ccr(
            y, x, trend=trend, kernel="bartlett", bandwidth=3.0, df_adjust=df_adjust
        )
        ar_ccr = CanonicalCointegratingReg(y, x, trend=trend).fit(
            kernel="bartlett", bandwidth=3.0, diff=True, df_adjust=df_adjust
        )
        so_ccr_re = _reorder_from_so(so_ccr["coefficients"]).copy()
        if trend == "ct":
            # StatOxide indexes CCR trend at t=1..n-1 while arch starts at t=0..n-2 -> intercept shift +1 * trend_slope
            so_ccr_re[-2] += so_ccr_re[-1]
        _assert_close(
            so_ccr_re,
            ar_ccr.params.to_numpy(float),
            rtol=1e-10,
            atol=1e-10,
            label=f"CCR coef ({trend}, df_adj={df_adjust})",
        )
        _assert_close(
            _reorder_from_so(so_ccr["std_errors"])[se_slice],
            ar_ccr.std_errors.to_numpy(float)[se_slice],
            rtol=1e-10,
            atol=1e-10,
            label=f"CCR SE ({trend}, df_adj={df_adjust})",
        )


class TestTsaSimulationSmootherAndBlockBootstrapOracles:
    """Parity for `simulation_smoother` and circular/moving block bootstraps."""

    def test_simulation_smoother_posterior_mean_and_cov_vs_kalman_and_statsmodels(self) -> None:
        rng = np.random.default_rng(2025)
        n = 40
        alpha_true = np.cumsum(rng.normal(0.0, 1.0, size=n))
        y = alpha_true + rng.normal(0.0, 0.8, size=n)

        Z = np.array([[1.0]])
        T = np.array([[1.0]])
        R = np.array([[1.0]])
        Q = np.array([[1.0]])
        H = np.array([[0.64]])
        a0 = np.array([0.0])
        P0 = np.array([[25.0]])

        ks = so.tsa.kalman_smoother(
            y[:, None], Z, T, R, Q, H, init="known", init_mean=a0, init_cov=P0
        )
        sim1 = so.tsa.simulation_smoother(
            y[:, None], Z, T, R, Q, H, init="known", init_mean=a0, init_cov=P0, n_draws=400, seed=42
        )
        sim2 = so.tsa.simulation_smoother(
            y[:, None], Z, T, R, Q, H, init="known", init_mean=a0, init_cov=P0, n_draws=400, seed=42
        )

        # Deterministic reproducibility & exact shape
        draws = sim1["draws"]
        assert draws.shape == (400, n, 1)
        _assert_close(draws, sim2["draws"], rtol=0.0, atol=0.0)

        # Monte Carlo posterior mean & std match exact Durbin-Koopman Kalman smoother
        mc_mean = draws.mean(axis=0)
        mc_var = draws.var(axis=0, ddof=1)[:, 0]
        exact_var = ks["smoothed_covs"][:, 0, 0]
        # 400 draws -> MC SE of mean is sqrt(exact_var / 400) <= 0.04; allow 4.5*SE
        max_z_mean = float(
            np.max(np.abs(mc_mean[:, 0] - ks["smoothed_states"][:, 0]) / np.sqrt(exact_var / 400))
        )
        assert max_z_mean < 4.5
        _assert_close(mc_var, exact_var, rtol=0.22, atol=0.08)

        # Cross-check against statsmodels MLEModel / UnobservedComponents simulation_smoother
        uc_mod = sm.tsa.UnobservedComponents(y, level="local level")
        uc_mod.initialize_known(a0, P0)
        uc_res = uc_mod.smooth(np.array([0.64, 1.0]))
        _assert_close(
            ks["smoothed_states"][:, 0],
            uc_res.smoothed_state[0],
            rtol=1e-10,
            atol=1e-10,
        )
        sm_sim = uc_mod.simulation_smoother()
        sm_draws = np.empty((400, n))
        sm_rng = np.random.default_rng(7)
        for i in range(400):
            sm_sim.simulate(rng=sm_rng)
            sm_draws[i] = sm_sim.simulated_state[0]
        _assert_close(mc_mean[:, 0], sm_draws.mean(axis=0), rtol=0.15, atol=0.22)

    def test_circular_and_moving_block_bootstrap_vs_arch(self) -> None:
        rng = np.random.default_rng(99)
        n = 300
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.6 * x[t - 1] + rng.standard_normal()
        x += 2.5

        for block_len in [5, 12]:
            so_cbb = so.tsa.circular_block_bootstrap_mean_ci(
                x, block_len=block_len, n_boot=1500, alpha=0.05, seed=42
            )
            so_mbb = so.tsa.moving_block_bootstrap_mean_ci(
                x, block_len=block_len, n_boot=1500, alpha=0.05, seed=42
            )
            # Reproducibility
            so_cbb2 = so.tsa.circular_block_bootstrap_mean_ci(
                x, block_len=block_len, n_boot=1500, alpha=0.05, seed=42
            )
            _assert_close(so_cbb["lower"], so_cbb2["lower"], rtol=0.0, atol=0.0)
            _assert_close(so_cbb["estimate"], float(np.mean(x)), rtol=1e-14, atol=1e-14)
            _assert_close(so_mbb["estimate"], float(np.mean(x)), rtol=1e-14, atol=1e-14)

            # Live arch CircularBlockBootstrap & MovingBlockBootstrap SE & CI parity
            arch_cbb = CircularBlockBootstrap(block_len, x, seed=123)
            cbb_means = np.array([float(np.mean(pos[0])) for pos, _ in arch_cbb.bootstrap(1500)])
            arch_mbb = MovingBlockBootstrap(block_len, x, seed=123)
            mbb_means = np.array([float(np.mean(pos[0])) for pos, _ in arch_mbb.bootstrap(1500)])

            _assert_close(
                so_cbb["std_error"], float(np.std(cbb_means, ddof=1)), rtol=0.12, atol=0.02
            )
            _assert_close(
                so_mbb["std_error"], float(np.std(mbb_means, ddof=1)), rtol=0.12, atol=0.02
            )
            assert so_cbb["lower"] < so_cbb["estimate"] < so_cbb["upper"]
            assert so_mbb["lower"] < so_mbb["estimate"] < so_mbb["upper"]


class TestTsaCertifiedDatasetsOracles:
    """Certified `statsmodels/tsa` and `arch` benchmark datasets."""

    def test_stl_co2_and_mstl_elec_vic_vs_statsmodels(self) -> None:
        co2 = pd.read_csv(
            _pkg_path("statsmodels", "tsa", "stl", "tests", "results", "stl_co2.csv"), header=None
        )[0].to_numpy(float)
        so_stl = so.tsa.stl_decompose(co2, period=12, seasonal=13, robust=False)
        sm_stl = STL(co2, period=12, seasonal=13, robust=False).fit()
        _assert_close(so_stl["trend"], sm_stl.trend, rtol=1e-3, atol=0.05)
        _assert_close(so_stl["seasonal"], sm_stl.seasonal, rtol=1e-3, atol=0.05)
        _assert_close(
            so_stl["trend"] + so_stl["seasonal"] + so_stl["resid"], co2, rtol=1e-12, atol=1e-12
        )

        # Subset of hourly Victoria electricity demand (2 weeks = 336 hours) for fast MSTL parity
        elec = pd.read_csv(
            _pkg_path("statsmodels", "tsa", "stl", "tests", "results", "mstl_elec_vic.csv")
        )["y"].to_numpy(float)[: 24 * 28]
        so_mstl = so.tsa.mstl_decompose(elec, periods=[24, 168], iterate=2, robust=False)
        sm_mstl = MSTL(elec, periods=[24, 168], iterate=2).fit()
        assert np.corrcoef(so_mstl["trend"], sm_mstl.trend)[0, 1] > 0.99
        so_seas_sum = np.sum(so_mstl["seasonals"], axis=0)
        _assert_close(so_mstl["trend"] + so_seas_sum + so_mstl["resid"], elec, rtol=1e-10)

    def test_mar_filardo_markov_autoregression_vs_statsmodels(self) -> None:
        mar = pd.read_csv(
            _pkg_path(
                "statsmodels", "tsa", "regime_switching", "tests", "results", "mar_filardo.csv"
            )
        )
        y = mar["dlip"].to_numpy(float)
        so_ms = so.tsa.fit_markov_switching(y, k_regimes=2, ar_order=4, switching_variance=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm_ms = MarkovAutoregression(
                y, k_regimes=2, order=4, switching_ar=True, switching_variance=False
            ).fit(disp=False)

        # Log-likelihood should match or closely track statsmodels (label-switching invariant)
        assert abs(so_ms["log_likelihood"] - sm_ms.llf) < 5.0
        # Smoothed regime probabilities correlate strongly (up to regime permutation 0 <-> 1)
        p0_so = so_ms["smoothed_probs"][:, 0]
        p0_sm = sm_ms.smoothed_marginal_probabilities[:, 0]
        corr = abs(float(np.corrcoef(p0_so, p0_sm)[0, 1]))
        assert corr > 0.85

    def test_jmulti_lutkepohl_e1_var_johansen_vecm_vs_statsmodels(self) -> None:
        # 1) Parse JMulTi `e1.dat` (West German investment, income, consumption, 1960Q1-1982Q4)
        e1_lines = (
            _pkg_path("statsmodels", "tsa", "vector_ar", "tests", "results", "e1.dat")
            .read_text()
            .splitlines()
        )
        rows = []
        for ln in e1_lines:
            parts = ln.split()
            if len(parts) == 3:
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    continue
        e1_log = np.log(np.asarray(rows, dtype=float))
        e1_diff = np.diff(e1_log, axis=0)

        so_var = so.tsa.fit_var(e1_diff, lags=2, trend="c")
        sm_var = SM_VAR(e1_diff).fit(maxlags=2, trend="c")
        _assert_close(so_var["intercept"], sm_var.intercept, rtol=1e-10, atol=1e-10)
        _assert_close(so_var["coefs_ar"], sm_var.coefs, rtol=1e-10, atol=1e-10)

        # 2) `lutkepohl2.dta` Johansen & VECM parity
        lut = pd.read_stata(_pkg_path("statsmodels", "tsa", "tests", "results", "lutkepohl2.dta"))
        y_lut = lut[["ln_inv", "ln_inc", "ln_consump"]].to_numpy(float)

        so_joh = so.tsa.johansen_test(y_lut, lags=2, det_order="const")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm_joh = coint_johansen(y_lut, det_order=0, k_ar_diff=1)
        _assert_close(so_joh["eigenvalues"], sm_joh.eig, rtol=1e-8, atol=1e-8)
        _assert_close(so_joh["trace_stats"], sm_joh.lr1, rtol=1e-8, atol=1e-8)
        _assert_close(so_joh["max_eig_stats"], sm_joh.lr2, rtol=1e-8, atol=1e-8)

        so_vecm = so.tsa.fit_vecm(y_lut, lags=2, coint_rank=1, det_order="const")
        sm_vecm = SM_VECM(y_lut, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
        _assert_close(so_vecm["pi_mat"], sm_vecm.alpha @ sm_vecm.beta.T, rtol=1e-7, atol=1e-7)

    def test_housing_ets_and_sp500_rgnp_benchmarks(self) -> None:
        # housing-data.csv -> ETS(A, A, A) seasonal period 12 vs statsmodels ETSModel
        hous = pd.read_csv(
            _pkg_path("statsmodels", "tsa", "holtwinters", "tests", "results", "housing-data.csv")
        )["HOUSTNSA"].to_numpy(float)[:120]
        so_ets = so.tsa.fit_ets(
            hous,
            error="additive",
            trend="additive",
            seasonal="additive",
            period=12,
            forecast_steps=6,
        )
        sm_ets = ETSModel(hous, error="add", trend="add", seasonal="add", seasonal_periods=12).fit(
            disp=False
        )
        _assert_close(so_ets["log_likelihood"], sm_ets.llf, rtol=0.03, atol=3.0)
        _assert_close(so_ets["forecast"]["mean"], sm_ets.forecast(6), rtol=0.02, atol=1.0)

        # SP500 returns GARCH(1,1) vs arch_model
        sp_df = sp500.load()
        rets = 100.0 * sp_df["Adj Close"].pct_change().dropna().to_numpy(float)[-1200:]
        so_g = so.tsa.fit_garch(rets, mean="constant", vol="garch", p=1, q=1, dist="normal")
        ar_g = arch_model(rets, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(
            disp="off"
        )
        _assert_close(so_g["log_likelihood"], ar_g.loglikelihood, rtol=1e-3, atol=0.5)
        g_map = dict(zip(so_g["param_names"], so_g["params"], strict=True))
        _assert_close(g_map["alpha[1]"], ar_g.params["alpha[1]"], rtol=0.05, atol=0.01)
        _assert_close(g_map["beta[1]"], ar_g.params["beta[1]"], rtol=0.05, atol=0.01)

        # macrodata realgdp (rgnp): ADF unit root on level vs stationarity on log-diff
        md = macrodata.load_pandas().data
        log_gdp = np.log(md["realgdp"].to_numpy(float))
        adf_lvl = so.tsa.adf_test(log_gdp, trend="ct", lags=2)
        adf_diff = so.tsa.adf_test(np.diff(log_gdp), trend="c", lags=2)
        assert adf_lvl["p_value"] > 0.10
        assert adf_diff["p_value"] < 0.01


# =============================================================================
# SECTION 3: Wave 4 `so.learners` & `so.causal` Extended (All 14 New APIs +
#            `doubleml`, `cataneo2.csv`, Pearl ADMG Surgery)
# =============================================================================


class TestWave4LinearAndGamLearnersOracles:
    """Parity for all 5 new linear, penalized-logit, and spline-GAM learners."""

    def test_ridge_elastic_net_and_penalized_logit_vs_sklearn(self) -> None:
        rng = np.random.default_rng(42)
        n, p = 260, 6
        X = rng.standard_normal((n, p))
        beta = np.array([1.8, -1.1, 0.5, 0.0, 0.9, -0.3])
        y = 0.7 + X @ beta + 0.6 * rng.standard_normal(n)
        X_new = rng.standard_normal((25, p))

        # 1) Ridge learner (fixed lam, weights, fit_intercept=False, and GCV/LOOCV)
        for fit_int in [True, False]:
            r_so = so.learners.fit_ridge_learner(X, y, lam=2.5, fit_intercept=fit_int)
            r_sk = Ridge(alpha=2.5, fit_intercept=fit_int).fit(X, y)
            _assert_close(r_so.coef, r_sk.coef_, rtol=1e-12, atol=1e-12)
            _assert_close(r_so.intercept, float(r_sk.intercept_), rtol=1e-12, atol=1e-12)
            _assert_close(r_so.predict(X_new), r_sk.predict(X_new), rtol=1e-12, atol=1e-12)
            d = r_so.to_dict()
            assert {"coef", "intercept", "lambda", "effective_df", "gcv", "loocv"} <= set(d.keys())

        # Exact closed-form GCV/LOOCV hat-matrix verification for Ridge
        Xc = X - X.mean(axis=0)
        H = Xc @ np.linalg.solve(Xc.T @ Xc + 2.5 * np.eye(p), Xc.T) + (1.0 / n)
        r_so_gcv = so.learners.fit_ridge_learner(X, y, lam=2.5, fit_intercept=True)
        resid = y - r_so_gcv.predict(X)
        eff_df_exact = float(np.trace(H))
        gcv_exact = float(np.mean(resid**2) / (1.0 - eff_df_exact / n) ** 2)
        loocv_exact = float(np.mean((resid / (1.0 - np.diag(H))) ** 2))
        _assert_close(r_so_gcv.effective_df, eff_df_exact, rtol=1e-11, atol=1e-11)
        _assert_close(r_so_gcv.gcv, gcv_exact, rtol=1e-11, atol=1e-11)
        _assert_close(r_so_gcv.loocv, loocv_exact, rtol=1e-11, atol=1e-11)

        # Auto-select lambda over grid via GCV & LOOCV
        grid = np.array([0.01, 0.5, 5.0, 50.0])
        r_auto = so.learners.fit_ridge_learner(X, y, lambdas=grid, criterion="loocv")
        assert r_auto.lam in set(grid.tolist())

        # 2) ElasticNet learner (Lasso alpha=1.0 and ElasticNet alpha=0.5)
        for alpha in [0.5, 1.0]:
            en_so = so.learners.fit_elastic_net_learner(X, y, alpha=alpha, lam=0.12, tol=1e-11)
            en_sk = ElasticNet(alpha=0.12, l1_ratio=alpha, tol=1e-12, max_iter=50000).fit(X, y)
            _assert_close(en_so.coef, en_sk.coef_, rtol=1e-7, atol=1e-7)
            _assert_close(en_so.intercept, float(en_sk.intercept_), rtol=1e-7, atol=1e-7)
            _assert_close(en_so.predict(X_new), en_sk.predict(X_new), rtol=1e-7, atol=1e-7)
            assert en_so.converged
            assert en_so.max_kkt_violation < 1e-6
            assert "coef" in en_so.to_dict()

        # 3) PenalizedLogit learner (L2 ridge alpha=0.0 vs sklearn LogisticRegression(C=1/(lam*n)))
        probs_true = 1.0 / (1.0 + np.exp(-(0.3 + X @ beta)))
        y_bin = (rng.uniform(size=n) < probs_true).astype(float)
        lam = 0.08
        lg_so = so.learners.fit_penalized_logit_learner(X, y_bin, lam=lam, alpha=0.0, tol=1e-10)
        lg_sk = LogisticRegression(C=1.0 / (lam * n), solver="lbfgs", tol=1e-12, max_iter=5000).fit(
            X, y_bin
        )
        _assert_close(lg_so.coef, lg_sk.coef_[0], rtol=1e-6, atol=1e-6)
        _assert_close(lg_so.intercept, float(lg_sk.intercept_[0]), rtol=1e-6, atol=1e-6)
        _assert_close(
            lg_so.predict_proba(X_new), lg_sk.predict_proba(X_new)[:, 1], rtol=1e-6, atol=1e-6
        )
        np.testing.assert_array_equal(
            lg_so.predict(X_new), (lg_so.predict_proba(X_new) >= 0.5).astype(int)
        )
        assert lg_so.converged
        assert "log_likelihood" in lg_so.to_dict()

    def test_spline_gam_regressor_and_classifier_oracles(self) -> None:
        rng = np.random.default_rng(77)
        n = 500
        X = rng.uniform(-2.0, 2.0, size=(n, 2))
        f_true = np.sin(1.5 * X[:, 0]) + 0.6 * (X[:, 1] ** 2) - 0.8
        y = f_true + 0.25 * rng.standard_normal(n)
        X_te = rng.uniform(-1.8, 1.8, size=(120, 2))
        f_te = np.sin(1.5 * X_te[:, 0]) + 0.6 * (X_te[:, 1] ** 2) - 0.8

        for basis in ["bspline", "natural"]:
            gam_r = so.learners.fit_spline_gam_regressor(
                X, y, basis_kind=basis, n_basis=8, degree=3
            )
            preds = gam_r.predict(X_te)
            rmse = float(np.sqrt(np.mean((preds - f_te) ** 2)))
            assert rmse < 0.15, f"GAM ({basis}) failed to recover nonlinear surface: RMSE={rmse}"
            assert gam_r.basis_kind == basis
            assert gam_r.n_features == 2
            assert "basis_kind" in gam_r.to_dict()

        # Verify univariate B-spline basis closely matches scipy.interpolate.BSpline ridge regression
        x1 = X[:, :1]
        y1 = np.sin(1.5 * x1[:, 0]) + 0.1 * rng.standard_normal(n)
        gam_1d = so.learners.fit_spline_gam_regressor(
            x1, y1, basis_kind="bspline", n_basis=7, degree=3, lambdas=np.array([1e-4])
        )
        # Construct exact clamped uniform/quantile cubic B-spline design with SciPy
        qs = np.linspace(0.0, 1.0, 7 - 3 + 1)
        interior = np.quantile(x1[:, 0], qs[1:-1])
        lo, hi = float(x1.min()), float(x1.max())
        knots = np.concatenate([np.repeat(lo, 4), interior, np.repeat(hi, 4)])
        B_tr = BSpline.design_matrix(x1[:, 0], knots, 3).toarray()
        B_te = BSpline.design_matrix(X_te[:, 0], knots, 3).toarray()
        coef_sp = np.linalg.solve(B_tr.T @ B_tr + 1e-4 * np.eye(B_tr.shape[1]), B_tr.T @ y1)
        _assert_close(gam_1d.predict(X_te[:, :1]), B_te @ coef_sp, rtol=0.05, atol=0.05)

        # Spline GAM classifier recovering smooth nonlinear log-odds boundary
        logits = 2.0 * np.sin(1.5 * X[:, 0]) + 1.2 * (X[:, 1] ** 2 - 1.3)
        y_cls = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(float)
        logits_te = 2.0 * np.sin(1.5 * X_te[:, 0]) + 1.2 * (X_te[:, 1] ** 2 - 1.3)
        y_cls_te = (rng.uniform(size=len(X_te)) < 1.0 / (1.0 + np.exp(-logits_te))).astype(float)
        for basis in ["bspline", "natural"]:
            gam_c = so.learners.fit_spline_gam_classifier(
                X, y_cls, basis_kind=basis, n_basis=7, degree=3
            )
            proba = gam_c.predict_proba(X_te)
            assert np.all((proba >= 0.0) & (proba <= 1.0))
            assert roc_auc_score(y_cls_te, proba) > 0.80
            np.testing.assert_array_equal(gam_c.predict(X_te), (proba >= 0.5).astype(int))
            assert "basis_kind" in gam_c.to_dict()


class TestCausalGraphSurgeryOracles:
    """Pearl ADMG surgery rules (`induced_subgraph`, `remove_nodes`, `mutilate_*`, `c_component_of`)."""

    def test_pearl_do_calculus_mutilations_and_c_components(self) -> None:
        # Front-door + unobserved confounding + instrument ADMG:
        # Z -> X -> M -> Y, W -> X, W -> Y, X <-> Y, W <-> M
        g = so.causal.CausalGraph(
            directed=[("Z", "X"), ("X", "M"), ("M", "Y"), ("W", "X"), ("W", "Y")],
            bidirected=[("X", "Y"), ("W", "M")],
        )

        # 1) c_component_of partitions the graph and matches c_components()
        all_comps = {frozenset(c) for c in g.c_components()}
        assert all_comps == {frozenset(["X", "Y"]), frozenset(["W", "M"]), frozenset(["Z"])}
        assert set(g.c_component_of("X")) == {"X", "Y"}
        assert set(g.c_component_of("Y")) == {"X", "Y"}
        assert set(g.c_component_of("W")) == {"W", "M"}
        assert set(g.c_component_of("Z")) == {"Z"}

        # 2) induced_subgraph(V \ S) == remove_nodes(S)
        sub_keep = g.induced_subgraph(["X", "M", "Y"])
        sub_rem = g.remove_nodes(["Z", "W"])
        assert set(sub_keep.nodes) == {"X", "M", "Y"}
        assert set(sub_keep.nodes) == set(sub_rem.nodes)
        for node in ["X", "M", "Y"]:
            assert set(sub_keep.parents(node)) == set(sub_rem.parents(node))
            assert set(sub_keep.children(node)) == set(sub_rem.children(node))
            assert set(sub_keep.bidirected_neighbors(node)) == set(
                sub_rem.bidirected_neighbors(node)
            )
        assert sub_keep.bidirected_neighbors("X") == ["Y"]
        assert sub_keep.parents("M") == ["X"]
        assert sub_keep.parents("X") == []

        # 3) mutilate_incoming (G_{\bar{X}}): removes incoming directed AND bidirected edges into X
        g_bar_x = g.mutilate_incoming(["X"])
        assert g_bar_x.parents("X") == []
        assert g_bar_x.bidirected_neighbors("X") == []
        assert g_bar_x.children("X") == ["M"]
        # Other bidirected edge W <-> M stays intact
        assert g_bar_x.bidirected_neighbors("W") == ["M"]
        # Under G_{\bar{X}}, Z is d-separated from Y given empty set! (Rule 3 of do-calculus)
        assert g_bar_x.d_separated("Z", "Y", [])

        # 4) mutilate_outgoing (G_{\underline{X}}): removes outgoing directed edges from X,
        #    preserving incoming directed & bidirected edges
        g_under_x = g.mutilate_outgoing(["X"])
        assert g_under_x.children("X") == []
        assert set(g_under_x.parents("X")) == {"Z", "W"}
        assert g_under_x.bidirected_neighbors("X") == ["Y"]
        # Classic Pearl Rule 2 check on front-door graph (no W): X -> M -> Y, X <-> Y
        g_fd = so.causal.CausalGraph(directed=[("X", "M"), ("M", "Y")], bidirected=[("X", "Y")])
        # Rule 2 for P(y | do(m), x) = P(y | m, x): Y _|_ M | X in G_{\underline{M}}
        assert g_fd.mutilate_outgoing("M").d_separated("Y", "M", ["X"])
        # Rule 3 for P(m | do(x)) = P(m | x): M _|_ X in G_{\underline{X}}
        assert g_fd.mutilate_outgoing("X").d_separated("M", "X", [])


class TestDmlSensitivityBoundsAndApoOracles:
    """Parity for `dml_sensitivity_bounds` and `fit_dml_apo` / `fit_dml_apo_all` / `dml_apo_contrast`."""

    def test_dml_sensitivity_bounds_exact_parity_with_doubleml_and_bootstrap(self) -> None:
        rng = np.random.default_rng(7)
        n = 400
        X = rng.standard_normal((n, 5))
        d = 0.5 * X[:, 0] + rng.standard_normal(n)
        # Skewed/heteroskedastic errors so Cov(IF_theta, psi_max_bias) is clearly non-zero
        eps = (rng.exponential(1.0, size=n) - 1.0) * (1.0 + 0.8 * (d > 0))
        y = 2.0 * d + X[:, 0] + eps

        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
        df["y"] = y
        df["d"] = d
        dml_plr = dml.DoubleMLPLR(
            dml.DoubleMLData(df, y_col="y", d_cols="d"),
            ml_l=Ridge(alpha=1.0),
            ml_m=Ridge(alpha=1.0),
            n_folds=5,
        ).fit()
        dml_plr.sensitivity_analysis(cf_y=0.03, cf_d=0.03, rho=1.0)
        dml_p = dml_plr.sensitivity_params

        # Feed identical orthogonal score & sensitivity elements into StatOxide
        psi = dml_plr.psi[:, 0, 0]
        psi_a = dml_plr.psi_elements["psi_a"][:, 0, 0]
        s2 = float(dml_plr.sensitivity_elements["sigma2"][0, 0, 0])
        n2 = float(dml_plr.sensitivity_elements["nu2"][0, 0, 0])
        ps2 = dml_plr.sensitivity_elements["psi_sigma2"][:, 0, 0]
        pn2 = dml_plr.sensitivity_elements["psi_nu2"][:, 0, 0]
        elements_dict = {
            "estimate": float(dml_plr.coef[0]),
            "se": float(dml_plr.se[0]),
            "psi": psi,
            "psi_a": psi_a,
            "sensitivity_elements": {
                "sigma2": s2,
                "nu2": n2,
                "max_bias": float(np.sqrt(s2 * n2)),
                "psi_sigma2": ps2,
                "psi_nu2": pn2,
                "riesz_rep": dml_plr.sensitivity_elements["riesz_rep"][:, 0, 0],
            },
        }
        sb = so.causal.dml_sensitivity_bounds(elements_dict, cf_y=0.03, cf_d=0.03, rho=1.0)

        # Exact 1e-13 parity on theta_lower, theta_upper, and tight parity on RV (doubleml uses bounded minimize_scalar xatol=1e-5)
        _assert_close(sb["theta_lower"], float(dml_p["theta"]["lower"][0]), rtol=1e-13, atol=1e-13)
        _assert_close(sb["theta_upper"], float(dml_p["theta"]["upper"][0]), rtol=1e-13, atol=1e-13)
        _assert_close(sb["rv"], float(dml_p["rv"][0]), rtol=1e-4, atol=1e-5)

        # Verify StatOxide uses the mathematically exact Gateaux influence function IF_theta = -psi / E[psi_a]:
        # Note: doubleml 0.11.5 uses +psi / E[psi_a] (missing minus sign), swapping se_lower <-> se_upper!
        # Verify BOTH exact algebraic match against swapped doubleml AND bootstrap ground truth proving StatOxide's sign.
        _assert_close(sb["se_lower"], float(dml_p["se"]["upper"][0]), rtol=1e-13, atol=1e-13)
        _assert_close(sb["se_upper"], float(dml_p["se"]["lower"][0]), rtol=1e-13, atol=1e-13)

        # Stronger confounding (cf_y=0.2, cf_d=0.2) nonparametric bootstrap ground-truth sign check
        sb_big = so.causal.dml_sensitivity_bounds(elements_dict, cf_y=0.2, cf_d=0.2, rho=1.0)
        psi_b = dml_plr.psi_elements["psi_b"][:, 0, 0]
        raw_s2, raw_n2 = ps2 + s2, pn2 + n2
        c_big = np.sqrt(0.2 * 0.2 / 0.8)
        th_lo_b, th_hi_b = np.empty(2000), np.empty(2000)
        for b in range(2000):
            idx = rng.integers(0, n, size=n)
            th_b = -psi_b[idx].sum() / psi_a[idx].sum()
            mb_b = np.sqrt(raw_s2[idx].mean() * raw_n2[idx].mean())
            th_lo_b[b] = th_b - c_big * mb_b
            th_hi_b[b] = th_b + c_big * mb_b
        assert (th_hi_b.std() - th_lo_b.std()) > 0.01
        assert sb_big["se_upper"] > sb_big["se_lower"]
        _assert_close(sb_big["se_lower"], float(th_lo_b.std()), rtol=0.12, atol=0.005)
        _assert_close(sb_big["se_upper"], float(th_hi_b.std()), rtol=0.12, atol=0.005)

    def test_dml_sensitivity_bounds_across_plr_irm_did_apo(self) -> None:
        rng = np.random.default_rng(19)
        n = 450
        X = rng.standard_normal((n, 4))
        d_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-0.5 * X[:, 0]))).astype(float)
        y = 1.0 + 2.0 * d_bin + 0.6 * X[:, 0] - 0.4 * X[:, 1] + rng.standard_normal(n)
        y_pre = 0.5 * X[:, 0] + rng.standard_normal(n)
        y_post = y_pre + 1.5 * d_bin + 0.3 * X[:, 1] + rng.standard_normal(n)

        res_plr = so.causal.fit_dml_plr(y, d_bin, X, ml_l="ridge", ml_m="ridge", n_folds=4, seed=42)
        res_irm = so.causal.fit_dml_irm(y, d_bin, X, ml_g="ridge", ml_m="logit", n_folds=4, seed=42)
        res_did = so.causal.fit_dml_did(
            y_pre, y_post, d_bin, X, ml_g="ridge", ml_m="logit", n_folds=4, seed=42
        )
        res_apo = so.causal.fit_dml_apo(
            y,
            d_bin.astype(int),
            X,
            treatment_level=1,
            ml_g="ridge",
            ml_m="logit",
            n_folds=4,
            seed=42,
        )

        for name, fit_res in [
            ("PLR", res_plr),
            ("IRM", res_irm),
            ("DID", res_did),
            ("APO", res_apo),
        ]:
            s_small = so.causal.dml_sensitivity_bounds(fit_res, cf_y=0.03, cf_d=0.03, rho=1.0)
            s_large = so.causal.dml_sensitivity_bounds(fit_res, cf_y=0.10, cf_d=0.10, rho=1.0)
            assert s_small["ci_lower"] < s_small["theta_lower"] < s_small["theta"]
            assert s_small["theta"] < s_small["theta_upper"] < s_small["ci_upper"]
            assert s_large["bias_bound"] > s_small["bias_bound"], f"{name} bias monotonicity"
            assert 0.0 < s_small["rva"] <= s_small["rv"] <= 1.0, f"{name} RV ordering"

    def test_dml_apo_three_arm_and_binary_irm_equivalence_vs_doubleml(self) -> None:
        rng = np.random.default_rng(101)
        n = 900
        X = rng.standard_normal((n, 4))
        logits = np.column_stack([np.zeros(n), 0.35 * X[:, 0], -0.35 * X[:, 1]])
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        d_arm = np.array([rng.choice(3, p=probs[i]) for i in range(n)], dtype=int)
        # True potential outcomes: E[Y(0)] = 1.0, E[Y(1)] = 2.5, E[Y(2)] = 4.0
        y_arm = (
            1.0
            + 1.5 * (d_arm == 1)
            + 3.0 * (d_arm == 2)
            + 0.6 * X[:, 0]
            - 0.4 * X[:, 1]
            + rng.standard_normal(n)
        )

        ml_g_spec = {"kind": "ridge", "lam": 1.0}
        ml_m_spec = {"kind": "logit", "lam": 0.05}
        apo_0 = so.causal.fit_dml_apo(
            y_arm, d_arm, X, treatment_level=0, ml_g=ml_g_spec, ml_m=ml_m_spec, n_folds=5, seed=42
        )
        apo_1 = so.causal.fit_dml_apo(
            y_arm, d_arm, X, treatment_level=1, ml_g=ml_g_spec, ml_m=ml_m_spec, n_folds=5, seed=42
        )
        apo_2 = so.causal.fit_dml_apo(
            y_arm, d_arm, X, treatment_level=2, ml_g=ml_g_spec, ml_m=ml_m_spec, n_folds=5, seed=42
        )
        apo_all = so.causal.fit_dml_apo_all(
            y_arm,
            d_arm,
            X,
            treatment_levels=[0, 1, 2],
            ml_g=ml_g_spec,
            ml_m=ml_m_spec,
            n_folds=5,
            seed=42,
        )
        _assert_close(
            apo_all["coef"],
            np.array([apo_0["estimate"], apo_1["estimate"], apo_2["estimate"]]),
            rtol=1e-12,
            atol=1e-12,
        )

        con_10 = so.causal.dml_apo_contrast(apo_1, apo_0)
        con_20 = so.causal.dml_apo_contrast(apo_2, apo_0)
        _assert_close(
            con_10["estimate"], apo_1["estimate"] - apo_0["estimate"], rtol=1e-12, atol=1e-12
        )
        _assert_close(
            con_20["estimate"], apo_2["estimate"] - apo_0["estimate"], rtol=1e-12, atol=1e-12
        )
        assert abs(con_10["estimate"] - 1.5) < 0.25
        assert abs(con_20["estimate"] - 3.0) < 0.25

        # Live doubleml.DoubleMLAPO parity on all 3 treatment levels
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
        df["y"] = y_arm
        df["d"] = d_arm
        dml_data = dml.DoubleMLData(df, y_col="y", d_cols="d")
        for lvl, so_res in [(0, apo_0), (1, apo_1), (2, apo_2)]:
            dml_apo = dml.DoubleMLAPO(
                dml_data,
                ml_g=Ridge(alpha=1.0),
                ml_m=LogisticRegression(C=1.0, max_iter=1000),
                treatment_level=lvl,
                n_folds=5,
            ).fit()
            _assert_close(so_res["estimate"], float(dml_apo.coef[0]), rtol=0.05, atol=0.12)
            _assert_close(float(so_res["se"][0]), float(dml_apo.se[0]), rtol=0.15, atol=0.02)

        # Binary D in {0, 1}: dml_apo_contrast(1, 0) matches fit_dml_irm and DoubleMLIRM
        d_bin = (d_arm > 0).astype(int)
        y_bin = 1.0 + 2.0 * d_bin + 0.5 * X[:, 0] + rng.standard_normal(n)
        so_irm = so.causal.fit_dml_irm(
            y_bin, d_bin.astype(float), X, ml_g="ridge", ml_m="logit", n_folds=5, seed=42
        )
        b_apo0 = so.causal.fit_dml_apo(
            y_bin, d_bin, X, treatment_level=0, ml_g="ridge", ml_m="logit", n_folds=5, seed=42
        )
        b_apo1 = so.causal.fit_dml_apo(
            y_bin, d_bin, X, treatment_level=1, ml_g="ridge", ml_m="logit", n_folds=5, seed=42
        )
        b_con = so.causal.dml_apo_contrast(b_apo1, b_apo0)
        _assert_close(b_con["estimate"], so_irm["estimate"], rtol=0.03, atol=0.06)
        _assert_close(float(b_con["se"][0]), float(so_irm["se"][0]), rtol=0.05, atol=0.01)

        df_b = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
        df_b["y"] = y_bin
        df_b["d"] = d_bin
        dml_irm = dml.DoubleMLIRM(
            dml.DoubleMLData(df_b, y_col="y", d_cols="d"),
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0, max_iter=1000),
            n_folds=5,
        ).fit()
        _assert_close(b_con["estimate"], float(dml_irm.coef[0]), rtol=0.04, atol=0.08)


class TestCataneo2AndExtendedDoublemlPatterns:
    """Certified `cataneo2.csv` (Stata `teffects`) and extended `doubleml` patterns."""

    def test_cataneo2_ipw_and_aipw_vs_statsmodels_treatment_effect(self) -> None:
        cat = pd.read_csv(_pkg_path("statsmodels", "treatment", "tests", "results", "cataneo2.csv"))
        y = cat["bweight"].to_numpy(float)
        d = cat["mbsmoke_"].to_numpy(float)
        X = cat[["mmarried_", "mage", "mage2", "fbaby_", "medu"]].to_numpy(float)
        X_sm = np.column_stack([np.ones(len(y)), X])

        sel_res = Logit(d, X_sm).fit(disp=0)
        te = TreatmentEffect(OLS(y, X_sm), d, results_select=sel_res)
        sm_ipw = te.ipw()
        sm_aipw = te.aipw()

        so_ipw = so.causal.fit_ipw(
            y, d, X, estimand="ate", stabilized=True, trim=1e-4, ml_m="logit", n_folds=5, seed=42
        )
        so_aipw = so.causal.fit_aipw(
            y,
            d,
            X,
            estimand="ate",
            trim=1e-4,
            ml_g={"kind": "ridge", "lam": 1e-8},
            ml_m="logit",
            n_folds=5,
            seed=42,
        )

        # Cross-fitted vs in-sample on N=4642 agrees tightly (~-230g maternal smoking effect)
        # Note: statsmodels TreatmentEffect.effect is [ATE, POM0, POM1]
        _assert_close(so_ipw["estimate"], float(sm_ipw.effect[0]), rtol=0.05, atol=12.0)
        _assert_close(so_aipw["estimate"], float(sm_aipw.effect[0]), rtol=0.05, atol=12.0)
        assert -270.0 < so_aipw["estimate"] < -190.0
        assert so_aipw["p_value"] < 1e-10

    def test_doubleml_multi_treatment_binary_outcome_iivm_and_did_placebo(self) -> None:
        rng = np.random.default_rng(55)
        n = 800
        X = rng.standard_normal((n, 5))

        # 1) Multi-treatment 2D D in fit_dml_plr vs DoubleMLPLR(d_cols=["d1", "d2"])
        D2 = np.column_stack(
            [
                0.5 * X[:, 0] + rng.standard_normal(n),
                -0.4 * X[:, 1] + 0.3 * X[:, 2] + rng.standard_normal(n),
            ]
        )
        y2 = 1.6 * D2[:, 0] - 0.9 * D2[:, 1] + 0.7 * X[:, 0] + rng.standard_normal(n)
        so_plr2 = so.causal.fit_dml_plr(y2, D2, X, ml_l="ridge", ml_m="ridge", n_folds=5, seed=42)
        df2 = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
        df2["y"] = y2
        df2["d1"] = D2[:, 0]
        df2["d2"] = D2[:, 1]
        dml_plr2 = dml.DoubleMLPLR(
            dml.DoubleMLData(df2, y_col="y", d_cols=["d1", "d2"]),
            ml_l=Ridge(alpha=1.0),
            ml_m=Ridge(alpha=1.0),
            n_folds=5,
        ).fit()
        _assert_close(so_plr2["coef"], dml_plr2.coef, rtol=0.05, atol=0.08)
        _assert_close(so_plr2["se"], dml_plr2.se, rtol=0.12, atol=0.015)

        # 2) Binary outcome PLR
        d_c = 0.4 * X[:, 0] + rng.standard_normal(n)
        y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(0.8 * d_c + 0.5 * X[:, 0])))).astype(
            float
        )
        so_plr_b = so.causal.fit_dml_plr(
            y_bin, d_c, X, ml_l="ridge", ml_m="ridge", score="iv_type", n_folds=5, seed=42
        )
        assert so_plr_b["estimate"] > 0.1
        assert so_plr_b["p_value"] < 1e-4

        # 3) DmlIivm (LATE under one-sided/two-sided noncompliance) vs DoubleMLIIVM
        z = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-0.3 * X[:, 0]))).astype(float)
        u_conf = rng.standard_normal(n)
        d_iv = (0.8 * z + 0.4 * X[:, 0] + 0.5 * u_conf + rng.standard_normal(n) > 0.3).astype(float)
        y_iv = 1.0 + 2.0 * d_iv + 0.5 * X[:, 0] + 0.6 * u_conf + rng.standard_normal(n)
        so_iivm = so.causal.fit_dml_iivm(
            y_iv, d_iv, z, X, ml_g="ridge", ml_m="logit", ml_r="logit", n_folds=5, seed=42
        )
        df_iv = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
        df_iv["y"] = y_iv
        df_iv["d"] = d_iv
        df_iv["z"] = z
        dml_iivm = dml.DoubleMLIIVM(
            dml.DoubleMLData(df_iv, y_col="y", d_cols="d", z_cols="z"),
            ml_g=Ridge(alpha=1.0),
            ml_m=LogisticRegression(C=1.0, max_iter=1000),
            ml_r=LogisticRegression(C=1.0, max_iter=1000),
            n_folds=5,
            normalize_ipw=False,
        ).fit()
        _assert_close(so_iivm["estimate"], float(dml_iivm.coef[0]), rtol=0.15, atol=0.35)

        # 4) DmlDid placebo (zero true ATT -> cannot reject null) & positive ATT
        d_t = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-0.4 * X[:, 0]))).astype(float)
        y0 = 1.0 + 0.7 * X[:, 0] + rng.standard_normal(n)
        y1_placebo = y0 + 0.3 * X[:, 1] + rng.standard_normal(n)
        so_placebo = so.causal.fit_dml_did(
            y0, y1_placebo, d_t, X, ml_g="ridge", ml_m="logit", n_folds=5, seed=42
        )
        assert abs(so_placebo["estimate"]) < 0.25
        assert so_placebo["p_value"] > 0.05


# =============================================================================
# SECTION 4: Wave 5 `so.survival`, `so.multivar`, & `so.bayes` Extended
# =============================================================================


class TestSurvivalExtendedOracles:
    """Certified `statsmodels/duration`, `lifelines`, and Therneau R `survival` fixtures."""

    def test_bmt_and_survival_r_results_fixtures(self) -> None:
        # 1) Bone Marrow Transplant (`bmt.csv`) KM + log-rank vs statsmodels
        bmt = pd.read_csv(_pkg_path("statsmodels", "duration", "tests", "results", "bmt.csv"))
        t_bmt = bmt["T"].to_numpy(float)
        e_bmt = bmt["Status"].to_numpy(int)
        g_bmt = pd.Categorical(bmt["Group"]).codes.astype(int)

        for grp_name in bmt["Group"].unique():
            sub = bmt[bmt["Group"] == grp_name]
            so_km = so.survival.kaplan_meier(sub["T"].to_numpy(float), sub["Status"].to_numpy(int))
            sm_sf = SurvfuncRight(sub["T"].to_numpy(float), sub["Status"].to_numpy(int))
            # Evaluate at event times present in statsmodels
            so_km_ev = so.survival.kaplan_meier(
                sub["T"].to_numpy(float), sub["Status"].to_numpy(int), eval_times=sm_sf.surv_times
            )
            _assert_close(so_km_ev["survival_at"], sm_sf.surv_prob, rtol=1e-10, atol=1e-10)
            assert so_km["n_obs"] == len(sub)

        so_lr = so.survival.logrank_test(t_bmt, e_bmt, g_bmt)
        sm_stat, sm_pval = survdiff(t_bmt, e_bmt, g_bmt)
        _assert_close(so_lr["statistic"], float(sm_stat), rtol=1e-10, atol=1e-10)
        _assert_close(so_lr["p_value"], float(sm_pval), rtol=1e-10, atol=1e-12)

        # 2) Certified R coxph results (`survival_r_results.py`: Breslow, Efron, strata, entry times)
        dur_res = _pkg_path("statsmodels", "duration", "tests", "results")
        for n_rows, p_cols in [(20, 1), (100, 5)]:
            arr = pd.read_csv(
                dur_res / f"survival_data_{n_rows}_{p_cols}.csv", sep=" ", header=None
            ).to_numpy(float)
            time, status, entry, exog = arr[:, 0], arr[:, 1].astype(int), arr[:, 2], arr[:, 3:]
            strata = np.kron(np.arange(5), np.ones(n_rows // 5)).astype(int)

            for ties, suf in [("breslow", "bre"), ("efron", "efr")]:
                # Unstratified
                fit = so.survival.fit_cox_ph(time, status, exog, ties=ties)
                _assert_close(
                    fit["coef"],
                    getattr(survival_r_results, f"coef_{n_rows}_{p_cols}_{suf}"),
                    rtol=1e-5,
                    atol=1e-5,
                )
                _assert_close(
                    fit["se"],
                    getattr(survival_r_results, f"se_{n_rows}_{p_cols}_{suf}"),
                    rtol=1e-5,
                    atol=1e-5,
                )
                # Stratified
                fit_st = so.survival.fit_cox_ph(time, status, exog, ties=ties, strata=strata)
                _assert_close(
                    fit_st["coef"],
                    getattr(survival_r_results, f"coef_{n_rows}_{p_cols}_st_{suf}"),
                    rtol=1e-5,
                    atol=1e-5,
                )
                # Entry times (left truncation via time-varying start/stop Cox)
                fit_et = so.survival.fit_cox_time_varying(entry, time, status, exog, ties=ties)
                _assert_close(
                    fit_et["coef"],
                    getattr(survival_r_results, f"coef_{n_rows}_{p_cols}_et_{suf}"),
                    rtol=1e-5,
                    atol=1e-5,
                )

        # 3) Penalized L1/L2 Cox PH against `survival_enet_r_results.py` qualitative shrinkage & sparsity
        arr100 = pd.read_csv(dur_res / "survival_data_100_5.csv", sep=" ", header=None).to_numpy(
            float
        )
        x_std = (arr100[:, 3:] - arr100[:, 3:].mean(axis=0)) / arr100[:, 3:].std(axis=0, ddof=1)
        unpen = so.survival.fit_cox_ph(
            arr100[:, 0], arr100[:, 1].astype(int), x_std, ties="breslow"
        )
        l2_pen = so.survival.fit_cox_ph(
            arr100[:, 0],
            arr100[:, 1].astype(int),
            x_std,
            ties="breslow",
            penalizer=5.0,
            l1_ratio=0.0,
        )
        l1_pen = so.survival.fit_cox_ph(
            arr100[:, 0],
            arr100[:, 1].astype(int),
            x_std,
            ties="breslow",
            penalizer=15.0,
            l1_ratio=1.0,
        )
        # Shrinkage norm ordering & exact sign parity with R glmnet reference (`coef_100_5_0`)
        assert np.linalg.norm(l2_pen["coef"]) < np.linalg.norm(unpen["coef"])
        assert np.linalg.norm(l1_pen["coef"], ord=1) < np.linalg.norm(unpen["coef"], ord=1)
        assert np.sum(np.abs(l1_pen["coef"]) < 1e-6) >= 1
        r_ref = survival_enet_r_results.coef_100_5_0
        assert np.all(np.sign(unpen["coef"]) == np.sign(r_ref))

    def test_lifelines_left_interval_and_clinical_datasets(self, tmp_path: Path) -> None:
        ll_ds = _pkg_path("lifelines", "datasets")

        # 1) CuZn-LeftCensoredDataset.csv (left-censored AFT: Weibull & LogNormal)
        cuzn = pd.read_csv(ll_ds / "CuZn-LeftCensoredDataset.csv")
        lo_cuzn = np.where(cuzn["E"] == 1, cuzn["T"], 0.0)
        hi_cuzn = cuzn["T"].to_numpy(float)
        g_cuzn = (cuzn["group"] == "basin_trough").astype(float).to_numpy()
        df_cuzn = pd.DataFrame({"T": cuzn["T"], "E": cuzn["E"], "g": g_cuzn})

        for fam, ll_cls in [("weibull", WeibullAFTFitter), ("lognormal", LogNormalAFTFitter)]:
            so_lc = so.survival.fit_aft(
                x=g_cuzn[:, None], lower_time=lo_cuzn, upper_time=hi_cuzn, family=fam
            )
            ll_lc = ll_cls().fit_left_censoring(df_cuzn, "T", "E")
            ll_param_name = "lambda_" if fam == "weibull" else "mu_"
            _assert_close(
                so_lc["coef"][0],
                float(ll_lc.params_.loc[(ll_param_name, "g")]),
                rtol=1e-5,
                atol=1e-5,
                label=f"CuZn left-censored {fam} coef",
            )
            _assert_close(
                so_lc["log_likelihood"],
                float(ll_lc.log_likelihood_),
                rtol=1e-6,
                atol=1e-6,
                label=f"CuZn left-censored {fam} loglik",
            )

        # 2) interval_diabetes.csv (interval-censored AFT: Weibull vs lifelines; LogNormal vs lifelines/R)
        diab = pd.read_csv(ll_ds / "interval_diabetes.csv")
        lo_d = diab["left"].to_numpy(float)
        hi_d = diab["right"].to_numpy(float)
        male = (diab["gender"] == "male").astype(float).to_numpy()
        df_diab = pd.DataFrame({"left": lo_d, "right": hi_d, "male": male})

        so_iv_w = so.survival.fit_aft(
            x=male[:, None], lower_time=lo_d, upper_time=hi_d, family="weibull"
        )
        ll_iv_w = WeibullAFTFitter().fit_interval_censoring(df_diab, "left", "right")
        _assert_close(
            so_iv_w["coef"][0],
            float(ll_iv_w.params_.loc[("lambda_", "male")]),
            rtol=1e-5,
            atol=1e-5,
            label="interval_diabetes weibull coef",
        )
        _assert_close(
            so_iv_w["log_likelihood"],
            float(ll_iv_w.log_likelihood_),
            rtol=1e-6,
            atol=1e-6,
            label="interval_diabetes weibull loglik",
        )

        # LogNormal on interval_diabetes: StatOxide converges cleanly on unscaled data
        # (lifelines hits NaN gradient here); verify exact parity against live R survival::survreg
        so_iv_ln = so.survival.fit_aft(
            x=male[:, None], lower_time=lo_d, upper_time=hi_d, family="lognormal"
        )
        assert so_iv_ln["converged"]
        if HAS_R_SURVIVAL:
            diab_path = (ll_ds / "interval_diabetes.csv").as_posix()
            r_ln = _run_r_json(
                tmp_path,
                f"""
library(survival)
d <- read.csv("{diab_path}")
d$male <- as.numeric(d$gender == "male")
f <- survreg(Surv(left, right, type = "interval2") ~ male, data = d, dist = "lognormal")
cat(sprintf('{{"coef":%s,"scale":%s,"ll":%s}}', to_json_vec(coef(f)), fmt_num(f$scale), fmt_num(f$loglik[2])))
""",
            )
            _assert_close(so_iv_ln["intercept"], r_ln["coef"][0], rtol=1e-6, atol=1e-6)
            _assert_close(so_iv_ln["coef"][0], r_ln["coef"][1], rtol=1e-6, atol=1e-6)
            _assert_close(so_iv_ln["scale"], r_ln["scale"], rtol=1e-6, atol=1e-6)
            _assert_close(so_iv_ln["log_likelihood"], r_ln["ll"], rtol=1e-6, atol=1e-6)

        # 3) ACTG175.csv, kidney_transplant.csv, lymphoma.csv vs live lifelines
        actg = pd.read_csv(ll_ds / "ACTG175.csv").dropna(
            subset=["days", "cens", "age", "wtkg", "arms"]
        )
        so_actg = so.survival.fit_cox_ph(
            actg["days"].to_numpy(float),
            actg["cens"].to_numpy(int),
            actg[["age", "wtkg", "arms"]].to_numpy(float),
            ties="efron",
        )
        ll_actg = CoxPHFitter().fit(actg[["days", "cens", "age", "wtkg", "arms"]], "days", "cens")
        _assert_close(so_actg["coef"], ll_actg.params_.to_numpy(float), rtol=1e-6, atol=1e-6)

        kidney = pd.read_csv(ll_ds / "kidney_transplant.csv")
        so_kid = so.survival.fit_cox_ph(
            kidney["time"].to_numpy(float),
            kidney["death"].to_numpy(int),
            kidney[["age", "black_male", "white_male", "black_female"]].to_numpy(float),
            ties="efron",
        )
        ll_kid = CoxPHFitter().fit(kidney, "time", "death")
        # lifelines uses a looser default Newton tol (~1e-7) than StatOxide's 1e-9
        _assert_close(so_kid["coef"], ll_kid.params_.to_numpy(float), rtol=5e-4, atol=2e-5)
        _assert_close(so_kid["se"], ll_kid.standard_errors_.to_numpy(float), rtol=5e-4, atol=2e-5)

        lymph = pd.read_csv(ll_ds / "lymphoma.csv")
        g1 = lymph[lymph["Stage_group"] == 1]
        g2 = lymph[lymph["Stage_group"] == 2]
        so_lym_lr = so.survival.logrank_test(
            lymph["Time"].to_numpy(float),
            lymph["Censor"].to_numpy(int),
            lymph["Stage_group"].to_numpy(int),
        )
        ll_lym_lr = ll_logrank_test(g1["Time"], g2["Time"], g1["Censor"], g2["Censor"])
        _assert_close(
            so_lym_lr["statistic"], float(ll_lym_lr.test_statistic), rtol=1e-10, atol=1e-10
        )
        km_ll = KaplanMeierFitter().fit(g1["Time"], g1["Censor"])
        km_so = so.survival.kaplan_meier(
            g1["Time"].to_numpy(float),
            g1["Censor"].to_numpy(int),
            eval_times=km_ll.timeline,
        )
        _assert_close(
            km_so["survival_at"],
            km_ll.survival_function_.to_numpy().ravel(),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_logrank_trend_test_exact_tarone_and_stratified(self) -> None:
        # 4 ordered dose-response groups with increasing survival + 2 strata
        rng = np.random.default_rng(42)
        n_per = 40
        durations, events, groups, strata = [], [], [], []
        for s in range(2):
            for g in range(4):
                rate = 0.08 * (1.0 + 0.5 * s) * np.exp(-0.45 * g)
                t_raw = rng.exponential(1.0 / rate, size=n_per)
                c_raw = rng.exponential(1.0 / 0.04, size=n_per)
                durations.append(np.minimum(t_raw, c_raw))
                events.append((t_raw <= c_raw).astype(int))
                groups.append(np.full(n_per, g, dtype=int))
                strata.append(np.full(n_per, s, dtype=int))
        t = np.concatenate(durations)
        e = np.concatenate(events)
        g = np.concatenate(groups)
        st = np.concatenate(strata)

        # Verify exact Tarone (1975) score formula: Z^2 = (scores' (O - E))^2 / (scores' V scores)
        scores = np.array([1.0, 2.0, 4.0, 8.0])
        for use_strata in [None, st]:
            res = so.survival.logrank_trend_test(
                t, e, g, scores=scores, strata=use_strata, weight="logrank"
            )
            # Manual Tarone (1975) calculation summed over strata
            u_vec = np.zeros(4)
            v_mat = np.zeros((4, 4))
            strata_vals = [0] if use_strata is None else [0, 1]
            for sv in strata_vals:
                mask = np.ones(len(t), dtype=bool) if use_strata is None else (use_strata == sv)
                ts, es, gs = t[mask], e[mask], g[mask]
                for tj in np.unique(ts[es == 1]):
                    at_risk = ts >= tj
                    ev_at = (ts == tj) & (es == 1)
                    n_j = np.array([np.sum(at_risk & (gs == k)) for k in range(4)], dtype=float)
                    d_j = np.array([np.sum(ev_at & (gs == k)) for k in range(4)], dtype=float)
                    N_j = float(n_j.sum())
                    D_j = float(d_j.sum())
                    if N_j <= 1.0:
                        continue
                    e_j = D_j * n_j / N_j
                    u_vec += d_j - e_j
                    fac = D_j * (N_j - D_j) / (N_j - 1.0)
                    p_j = n_j / N_j
                    v_mat += fac * (np.diag(p_j) - np.outer(p_j, p_j))
            stat_exact = float((scores @ u_vec) ** 2 / (scores @ v_mat @ scores))
            _assert_close(res["statistic"], stat_exact, rtol=1e-11, atol=1e-11)
            _assert_close(
                res["p_value"], float(sp_stats.chi2.sf(stat_exact, 1)), rtol=1e-11, atol=1e-12
            )
            assert res["p_value"] < 1e-4

        # Also check non-uniform weights (Tarone-Ware, Peto-Peto, Wilcoxon)
        for wt in ["tarone_ware", "peto_peto", "wilcoxon"]:
            res_w = so.survival.logrank_trend_test(t, e, g, weight=wt)
            assert res_w["statistic"] > 10.0
            assert res_w["p_value"] < 1e-3

    @requires_r_survival
    def test_cox_ph_formula_predictions_and_therneau_vignettes_vs_r(self, tmp_path: Path) -> None:
        # 1) Live R ovarian + colon + pbc (Therneau tiedtimes, compete, concordance vignettes)
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
# A) ovarian: Cox PH + predict(lp, risk) + survfit(newdata)
ov <- ovarian
fit_ov <- coxph(Surv(futime, fustat) ~ age + rx + resid.ds, data = ov, ties = "efron")
new_ov <- data.frame(age = c(50.0, 65.0), rx = c(1.0, 2.0), resid.ds = c(1.0, 2.0))
lp_ov <- predict(fit_ov, newdata = new_ov, type = "lp")
risk_ov <- predict(fit_ov, newdata = new_ov, type = "risk")
sf_ov <- survfit(fit_ov, newdata = new_ov)
eval_t <- c(200.0, 400.0, 600.0)
surv_ov <- summary(sf_ov, times = eval_t)$surv

# B) colon (death events, tied times): Breslow & Efron
col_d <- subset(colon, etype == 2 & !is.na(nodes) & !is.na(differ))
fit_col_e <- coxph(Surv(time, status) ~ age + nodes + obstruct, data = col_d, ties = "efron")
fit_col_b <- coxph(Surv(time, status) ~ age + nodes + obstruct, data = col_d, ties = "breslow")
c_col <- concordance(fit_col_e)

# C) pbc competing risks (status: 0=censored, 1=transplant, 2=dead)
pbc_c <- subset(pbc, !is.na(bili) & !is.na(albumin))
pbc_c$ev <- factor(pbc_c$status, levels = 0:2, labels = c("censor", "transplant", "dead"))
aj_pbc <- survfit(Surv(time, ev) ~ 1, data = pbc_c)
pbc_eval <- c(500.0, 1500.0, 2500.0)
aj_sum <- summary(aj_pbc, times = pbc_eval)
cif_dead <- aj_sum$pstate[, "dead"]

write.csv(ov[, c("futime", "fustat", "age", "rx", "resid.ds")], file.path(data_dir, "ov.csv"), row.names = FALSE)
write.csv(col_d[, c("time", "status", "age", "nodes", "obstruct")], file.path(data_dir, "col.csv"), row.names = FALSE)
write.csv(pbc_c[, c("time", "status", "bili", "albumin")], file.path(data_dir, "pbc.csv"), row.names = FALSE)

cat(sprintf(
  '{"ov_coef":%s,"ov_se":%s,"ov_lp":%s,"ov_risk":%s,"ov_surv":%s,"col_efron":%s,"col_breslow":%s,"col_c":%s,"pbc_cif_dead":%s}',
  to_json_vec(coef(fit_ov)),
  to_json_vec(sqrt(diag(vcov(fit_ov)))),
  to_json_vec(lp_ov),
  to_json_vec(risk_ov),
  to_json_mat(t(surv_ov)),
  to_json_vec(coef(fit_col_e)),
  to_json_vec(coef(fit_col_b)),
  fmt_num(c_col$concordance),
  to_json_vec(cif_dead)
))
""",
        )

        # A) fit_cox_ph_formula(..., predict_x=..., predict_times=...) vs R ovarian
        ov_df = pd.read_csv(tmp_path / "ov.csv")
        ov_df["futime"] = ov_df["futime"].astype(float)
        ov_df["fustat"] = ov_df["fustat"].astype(int)
        pred_x = np.array([[50.0, 1.0, 1.0], [65.0, 2.0, 2.0]])
        eval_t = np.array([200.0, 400.0, 600.0])
        so_ov = so.survival.fit_cox_ph_formula(
            "age + rx + resid.ds",
            ov_df,
            "futime",
            "fustat",
            ties="efron",
            predict_x=pred_x,
            predict_times=eval_t,
        )
        so_ov_mat = so.survival.fit_cox_ph(
            ov_df["futime"].to_numpy(float),
            ov_df["fustat"].to_numpy(int),
            ov_df[["age", "rx", "resid.ds"]].to_numpy(float),
            ties="efron",
            predict_x=pred_x,
            predict_times=eval_t,
        )
        _assert_close(so_ov["coef"], so_ov_mat["coef"], rtol=1e-13, atol=1e-13)
        _assert_close(so_ov["coef"], r_res["ov_coef"], rtol=1e-7, atol=1e-7)
        _assert_close(so_ov["se"], r_res["ov_se"], rtol=1e-6, atol=1e-6)
        # Centered linear predictor & partial hazard match R predict(..., type="lp"|"risk")
        lp_centered = so_ov["predicted_linear_predictor"] - float(so_ov["x_mean"] @ so_ov["coef"])
        _assert_close(lp_centered, r_res["ov_lp"], rtol=1e-6, atol=1e-6)
        _assert_close(np.exp(lp_centered), r_res["ov_risk"], rtol=1e-6, atol=1e-6)
        _assert_close(so_ov["predicted_survival"], r_res["ov_surv"], rtol=2e-2, atol=2e-2)

        # B) Therneau `colon` tied times & concordance
        col_df = pd.read_csv(tmp_path / "col.csv")
        x_col = col_df[["age", "nodes", "obstruct"]].to_numpy(float)
        so_ce = so.survival.fit_cox_ph(
            col_df["time"].to_numpy(float), col_df["status"].to_numpy(int), x_col, ties="efron"
        )
        so_cb = so.survival.fit_cox_ph(
            col_df["time"].to_numpy(float), col_df["status"].to_numpy(int), x_col, ties="breslow"
        )
        _assert_close(so_ce["coef"], r_res["col_efron"], rtol=1e-6, atol=1e-6)
        _assert_close(so_cb["coef"], r_res["col_breslow"], rtol=1e-6, atol=1e-6)
        risk_col = x_col @ so_ce["coef"]
        # StatOxide concordance_index uses survival-score orientation (higher score = longer survival = -risk)
        c_so = so.survival.concordance_index(
            col_df["time"].to_numpy(float), col_df["status"].to_numpy(int), -risk_col
        )
        _assert_close(c_so, r_res["col_c"], rtol=1e-5, atol=1e-5)
        _assert_close(so_ce["concordance"], r_res["col_c"], rtol=1e-5, atol=1e-5)

        # C) Therneau `pbc` competing risks Aalen-Johansen CIF
        pbc_df = pd.read_csv(tmp_path / "pbc.csv")
        aj_so = so.survival.aalen_johansen(
            pbc_df["time"].to_numpy(float),
            pbc_df["status"].to_numpy(int),
            event_of_interest=2,
            eval_times=np.array([500.0, 1500.0, 2500.0]),
        )
        _assert_close(aj_so["cif_at"], r_res["pbc_cif_dead"], rtol=1e-6, atol=1e-6)


class TestMultivarExtendedOracles:
    """Parity for `fit_pls`, `fit_fast_ica`, out-of-sample projections, GEV profile CI, copula, EFA/MANOVA, MASS::crabs."""

    @pytest.mark.parametrize("scale", [True, False])
    def test_fit_pls_pls1_pls2_and_full_rank_ols_limit_vs_sklearn(self, scale: bool) -> None:
        rng = np.random.default_rng(42)
        X = rng.standard_normal((120, 5))
        Y2 = np.column_stack(
            [
                2.0 * X[:, 0] - 1.2 * X[:, 1] + 0.3 * rng.standard_normal(120),
                -0.8 * X[:, 0] + 1.5 * X[:, 2] + 0.3 * rng.standard_normal(120),
            ]
        )
        X_tr, X_te = X[:100], X[100:]
        Y2_tr = Y2[:100]

        # PLS2
        so_pls2 = so.multivar.fit_pls(
            X_tr, Y2_tr, n_components=2, scale=scale, tol=1e-15, x_new=X_te
        )
        sk_pls2 = PLSRegression(n_components=2, scale=scale, tol=1e-28, max_iter=1000).fit(
            X_tr, Y2_tr
        )
        _assert_close(so_pls2["predicted"], sk_pls2.predict(X_te), rtol=1e-11, atol=1e-11)
        _assert_close(so_pls2["coef"], sk_pls2.coef_.T, rtol=1e-11, atol=1e-11)
        _assert_close(
            np.abs(so_pls2["transformed"]), np.abs(sk_pls2.transform(X_te)), rtol=1e-11, atol=1e-11
        )

        # PLS1 (single-target Y)
        y1_tr = Y2_tr[:, :1]
        so_pls1 = so.multivar.fit_pls(
            X_tr, y1_tr, n_components=3, scale=scale, tol=1e-15, x_new=X_te
        )
        sk_pls1 = PLSRegression(n_components=3, scale=scale, tol=1e-28, max_iter=1000).fit(
            X_tr, y1_tr
        )
        _assert_close(
            so_pls1["predicted"].ravel(), sk_pls1.predict(X_te).ravel(), rtol=1e-11, atol=1e-11
        )

        # Full-rank limit (n_components == p) equals exact OLS!
        so_full = so.multivar.fit_pls(
            X_tr, Y2_tr, n_components=X.shape[1], scale=scale, tol=1e-15, x_new=X_te
        )
        X_tr_aug = np.column_stack([np.ones(len(X_tr)), X_tr])
        X_te_aug = np.column_stack([np.ones(len(X_te)), X_te])
        b_ols, *_ = np.linalg.lstsq(X_tr_aug, Y2_tr, rcond=None)
        _assert_close(so_full["predicted"], X_te_aug @ b_ols, rtol=1e-11, atol=1e-11)

    @pytest.mark.parametrize("algorithm", ["parallel", "deflation"])
    @pytest.mark.parametrize("fun", ["logcosh", "exp", "cube"])
    def test_fit_fast_ica_blind_source_separation_vs_sklearn(
        self, algorithm: str, fun: str
    ) -> None:
        rng = np.random.default_rng(7)
        n = 1000
        t = np.linspace(0.0, 8.0, n)
        s1 = np.sin(2.0 * t)
        s2 = 2.0 * (t % 1.0) - 1.0  # sawtooth
        s3 = rng.laplace(size=n)
        S_true = np.column_stack([s1, s2, s3])
        S_true = (S_true - S_true.mean(axis=0)) / S_true.std(axis=0)
        A = np.array([[1.0, 1.0, 0.5], [0.5, 2.0, 1.0], [1.5, 1.0, 2.0]])
        X_mix = S_true @ A.T

        so_ica = so.multivar.fit_fast_ica(
            X_mix,
            n_components=3,
            algorithm=algorithm,
            fun=fun,
            whiten=True,
            max_iter=500,
            tol=1e-6,
            seed=42,
            x_new=X_mix[:25],
        )
        assert so_ica["converged"]
        # Exact reconstruction of x_new when n_components == n_features
        _assert_close(so_ica["reconstructed"], X_mix[:25], rtol=1e-8, atol=1e-8)
        _assert_close(so_ica["transformed"], so_ica["sources"][:25], rtol=1e-10, atol=1e-10)

        # Correlation matrix between recovered sources & true sources is close to a signed permutation
        corr_so = np.abs(np.corrcoef(so_ica["sources"].T, S_true.T)[:3, 3:])
        assert np.all(corr_so.max(axis=0) > 0.97)
        assert np.all(corr_so.max(axis=1) > 0.97)

        if fun in ("logcosh", "exp"):
            sk_ica = FastICA(
                n_components=3,
                algorithm=algorithm,
                fun=fun,
                whiten="unit-variance",
                random_state=42,
            ).fit(X_mix)
            corr_sk = np.abs(np.corrcoef(so_ica["sources"].T, sk_ica.transform(X_mix).T)[:3, 3:])
            assert np.all(corr_sk.max(axis=1) > 0.97)

    def test_out_of_sample_projections_pca_rpca_ppca_spca_cca(self) -> None:
        rng = np.random.default_rng(11)
        X = rng.standard_normal((150, 6))
        X[:, 0] *= 3.0
        X[:, 1] *= 2.0
        X_tr, X_te = X[:120], X[120:]

        # 1) PCA & Randomized PCA
        sk_pca = PCA(n_components=3).fit(X_tr)
        so_pca = so.multivar.fit_pca(
            X_tr, n_components=3, x_new=X_te, scores_new=sk_pca.transform(X_te)
        )
        _assert_close(
            np.abs(so_pca["transformed"]), np.abs(sk_pca.transform(X_te)), rtol=1e-10, atol=1e-10
        )
        _assert_close(
            so_pca["reconstructed"],
            sk_pca.inverse_transform(sk_pca.transform(X_te)),
            rtol=1e-10,
            atol=1e-10,
        )
        so_rpca = so.multivar.fit_randomized_pca(
            X_tr, n_components=3, n_oversamples=10, n_iter=6, seed=42, x_new=X_te
        )
        _assert_close(
            np.abs(so_rpca["transformed"]), np.abs(sk_pca.transform(X_te)), rtol=1e-6, atol=1e-6
        )

        # 2) PPCA out-of-sample posterior mean M^{-1} W' (x - mu), M = W'W + sigma^2 I
        so_ppca = so.multivar.fit_probabilistic_pca(X_tr, n_components=3, x_new=X_te)
        W = so_ppca["w_loadings"]
        sig2 = so_ppca["noise_variance"]
        M = W.T @ W + sig2 * np.eye(3)
        expected_z = ((X_te - so_ppca["mean"]) @ W) @ np.linalg.inv(M).T
        _assert_close(so_ppca["transformed"], expected_z, rtol=1e-10, atol=1e-10)

        # 3) Sparse PCA out-of-sample projection
        so_spca = so.multivar.fit_sparse_pca(X_tr, n_components=3, alpha=0.2, x_new=X_te)
        assert so_spca["transformed"].shape == (len(X_te), 3)
        assert np.all(np.isfinite(so_spca["transformed"]))
        sk_spca = SparsePCA(n_components=3, alpha=0.2, random_state=42).fit(X_tr)
        assert sk_spca.transform(X_te).shape == so_spca["transformed"].shape

        # 4) CCA out-of-sample x_new / y_new
        A_tr, B_tr = X_tr[:, :3], X_tr[:, 3:]
        A_te, B_te = X_te[:, :3], X_te[:, 3:]
        so_cca = so.multivar.fit_cca(A_tr, B_tr, n_components=2, x_new=A_te, y_new=B_te)
        sk_cca = CCA(n_components=2).fit(A_tr, B_tr)
        tx_sk, ty_sk = sk_cca.transform(A_te, B_te)
        # Canonical variates agree up to column scaling and sign (|corr| == 1 on each canonical pair)
        for j in range(2):
            assert abs(float(np.corrcoef(so_cca["transformed_x"][:, j], tx_sk[:, j])[0, 1])) > 0.999
            assert abs(float(np.corrcoef(so_cca["transformed_y"][:, j], ty_sk[:, j])[0, 1])) > 0.999

    def test_gev_profile_ci_and_bivariate_copula_sampling(self) -> None:
        rng = np.random.default_rng(42)
        x_gev = rng.gumbel(loc=10.0, scale=2.0, size=250)
        rps = [10.0, 50.0, 100.0]
        gev_delta = so.multivar.fit_gev(x_gev, return_periods=rps, alpha=0.05, profile_ci=False)
        gev_prof = so.multivar.fit_gev(x_gev, return_periods=rps, alpha=0.05, profile_ci=True)

        for r_d, r_p in zip(gev_delta["return_levels"], gev_prof["return_levels"], strict=True):
            _assert_close(r_p["level"], r_d["level"], rtol=1e-12, atol=1e-12)
            # Profile CI strictly brackets MLE and is asymmetric (wider upper tail for long return periods)
            assert r_p["ci_lower"] < r_p["level"] < r_p["ci_upper"]
            assert r_p["ci_lower"] != pytest.approx(r_d["ci_lower"], rel=1e-4)
            _assert_close(r_p["ci_lower"], r_d["ci_lower"], rtol=0.15, atol=0.5)
            _assert_close(r_p["ci_upper"], r_d["ci_upper"], rtol=0.25, atol=1.5)

        # Bivariate copula sampling across Archimedean + Gaussian families
        z = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.7], [0.7, 1.0]], size=400)
        u_obs = sp_stats.norm.cdf(z[:, 0])
        v_obs = sp_stats.norm.cdf(z[:, 1])
        for fam in ["clayton", "gumbel", "frank", "joe", "gaussian"]:
            cop = so.multivar.fit_bivariate_copula(
                u_obs, v_obs, family=fam, n_samples=2000, seed=42
            )
            samps = cop["samples"]
            assert samps.shape == (2000, 2)
            assert np.all((samps > 0.0) & (samps < 1.0))
            # Uniform marginals + empirical Kendall tau matches theoretical tau(theta_hat)
            assert abs(float(np.mean(samps[:, 0])) - 0.5) < 0.03
            assert abs(float(np.mean(samps[:, 1])) - 0.5) < 0.03
            emp_tau = float(sp_stats.kendalltau(samps[:, 0], samps[:, 1]).statistic)
            _assert_close(emp_tau, cop["kendall_tau"], rtol=0.12, atol=0.05, label=f"copula {fam}")

    def test_statsmodels_factor_data_and_mvreg_fixtures(self, tmp_path: Path) -> None:
        # 1) factor_data.csv EFA varimax & promax (Heywood case at var2: StatOxide enforces R's
        #    standard lower=0.005 uniqueness bound deterministically, matching R stats::factanal;
        #    also verify principal-axis stays bounded <= 0.995 unlike statsmodels PA Heywood blowup)
        fd_path = _pkg_path("statsmodels", "multivariate", "tests", "results", "factor_data.csv")
        fd = pd.read_csv(fd_path).to_numpy(float)
        so_fa_v = so.multivar.fit_factor_analysis(fd, n_factors=2, method="ml", rotation="varimax")
        so_fa_p = so.multivar.fit_factor_analysis(fd, n_factors=2, method="ml", rotation="promax")
        so_fa_pa = so.multivar.fit_factor_analysis(
            fd, n_factors=2, method="principal_axis", rotation="varimax"
        )
        assert so_fa_v["converged"]
        assert so_fa_p["converged"]
        assert so_fa_v["uniquenesses"][1] == pytest.approx(0.005, abs=1e-9)
        assert np.all(
            (so_fa_pa["communalities"] > 0.0) & (so_fa_pa["communalities"] <= 0.995 + 1e-9)
        )
        if HAS_RSCRIPT:
            r_fa = _run_r_json(
                tmp_path,
                f"""
d <- read.csv("{fd_path.as_posix()}")
f <- factanal(d, factors = 2, rotation = "varimax", lower = 0.005)
cat(sprintf('{{"uniq":%s}}', to_json_vec(f$uniquenesses)))
""",
            )
            _assert_close(so_fa_v["uniquenesses"], r_fa["uniq"], rtol=1e-4, atol=1e-4)
        # Promax factor correlation matrix is symmetric with unit diagonal
        _assert_close(np.diag(so_fa_p["factor_corr"]), np.ones(2), rtol=1e-12, atol=1e-12)

        # 2) mvreg.csv EFA (well-conditioned 6-var), MANOVA & CCA vs live statsmodels
        mv = pd.read_csv(_pkg_path("statsmodels", "multivariate", "tests", "results", "mvreg.csv"))
        Y_mv = mv[["locus_of_control", "self_concept", "motivation"]].to_numpy(float)
        X_mv = mv[["read", "write", "science"]].to_numpy(float)
        Z_mv = np.column_stack([Y_mv, X_mv])
        so_mv_fa = so.multivar.fit_factor_analysis(
            Z_mv, n_factors=2, method="ml", rotation="varimax"
        )
        sm_mv_fa = Factor(Z_mv, n_factor=2, method="ml").fit()
        _assert_close(so_mv_fa["communalities"], sm_mv_fa.communality, rtol=1e-3, atol=1e-3)
        grp = pd.Categorical(mv["prog"]).codes.astype(int)

        so_man = so.multivar.manova(Y_mv, grp)
        sm_man = MANOVA.from_formula(
            "locus_of_control + self_concept + motivation ~ C(prog)", data=mv
        ).mv_test()
        tab = sm_man["C(prog)"]["stat"]
        _assert_close(
            so_man["wilks"]["value"], float(tab.loc["Wilks' lambda", "Value"]), rtol=1e-9, atol=1e-9
        )
        _assert_close(
            so_man["pillai"]["value"],
            float(tab.loc["Pillai's trace", "Value"]),
            rtol=1e-9,
            atol=1e-9,
        )
        _assert_close(
            so_man["hotelling_lawley"]["value"],
            float(tab.loc["Hotelling-Lawley trace", "Value"]),
            rtol=1e-9,
            atol=1e-9,
        )
        _assert_close(
            so_man["roy"]["value"],
            float(tab.loc["Roy's greatest root", "Value"]),
            rtol=1e-9,
            atol=1e-9,
        )

        so_cca = so.multivar.fit_cca(Y_mv, X_mv)
        sm_cca = CanCorr(Y_mv, X_mv)
        _assert_close(so_cca["canonical_correlations"], sm_cca.cancorr, rtol=1e-10, atol=1e-10)

    @requires_r_mass
    def test_mass_crabs_lda_qda_pca_vs_live_r(self, tmp_path: Path) -> None:
        r_res = _run_r_json(
            tmp_path,
            """
library(MASS)
lcrabs <- log(crabs[, c("FL", "RW", "CL", "CW", "BD")])
grp <- as.integer(factor(paste0(crabs$sp, "_", crabs$sex))) - 1L
fit_lda <- lda(lcrabs, grp)
fit_qda <- qda(lcrabs, grp)
pred_lda <- as.integer(predict(fit_lda)$class) - 1L
pred_qda <- as.integer(predict(fit_qda)$class) - 1L
post_lda <- predict(fit_lda)$posterior
post_qda <- predict(fit_qda)$posterior
pc <- prcomp(lcrabs, center = TRUE, scale. = FALSE)
write.csv(cbind(lcrabs, grp = grp), file.path(data_dir, "crabs.csv"), row.names = FALSE)
cat(sprintf(
  '{"lda_pred":%s,"qda_pred":%s,"lda_post":%s,"qda_post":%s,"pca_sdev":%s}',
  to_json_vec(pred_lda),
  to_json_vec(pred_qda),
  to_json_mat(post_lda),
  to_json_mat(post_qda),
  to_json_vec(pc$sdev)
))
""",
        )
        df = pd.read_csv(tmp_path / "crabs.csv")
        X = df[["FL", "RW", "CL", "CW", "BD"]].to_numpy(float)
        y = df["grp"].to_numpy(int)

        so_lda = so.multivar.fit_lda(X, y, x_new=X)
        so_qda = so.multivar.fit_qda(X, y, x_new=X)
        so_pca = so.multivar.fit_pca(X, center=True, scale=False)

        np.testing.assert_array_equal(
            so_lda["predictions"], np.asarray(r_res["lda_pred"], dtype=int)
        )
        np.testing.assert_array_equal(
            so_qda["predictions"], np.asarray(r_res["qda_pred"], dtype=int)
        )
        _assert_close(so_lda["probabilities"], r_res["lda_post"], rtol=1e-7, atol=1e-7)
        _assert_close(so_qda["probabilities"], r_res["qda_post"], rtol=1e-7, atol=1e-7)
        _assert_close(
            np.sqrt(so_pca["explained_variance"]), r_res["pca_sdev"], rtol=1e-10, atol=1e-10
        )


class TestBayesExtendedOracles:
    """Parity for `psis_smooth_log_weights`, `CompiledModel` methods, `hierarchical_normal_model`, and `Model()` GLMs."""

    def test_psis_smooth_log_weights_vs_arviz_good_and_heavy_tails(self) -> None:
        rng = np.random.default_rng(42)
        cases = [
            ("well_behaved", rng.normal(0.0, 0.5, size=2000), 1.0, (0.0, 0.5)),
            ("moderate_tail", np.log(rng.pareto(2.5, size=2000) + 1.0), 1.0, (0.2, 0.65)),
            ("heavy_tail", np.log(rng.pareto(1.2, size=2000) + 1.0), 1.0, (0.7, 1.5)),
            ("correlated_r_eff", np.log(rng.pareto(1.5, size=2000) + 1.0), 0.5, (0.4, 1.3)),
        ]
        for label, lw, r_eff, (k_lo, k_hi) in cases:
            so_ps = so.bayes.psis_smooth_log_weights(lw, r_eff=r_eff)
            # arviz_stats.psislw negates input internally (expects log-likelihoods = -log_weights)
            az_lw, az_k = az_array_stats.psislw(-lw.copy(), r_eff=r_eff)

            assert k_lo < so_ps["pareto_k"] < k_hi, f"{label}: pareto_k={so_ps['pareto_k']}"
            _assert_close(so_ps["pareto_k"], float(az_k), rtol=0.15, atol=0.05, label=label)
            _assert_close(
                float(np.sum(np.exp(so_ps["smoothed_log_weights"]))), 1.0, rtol=1e-12, atol=1e-12
            )
            _assert_close(
                so_ps["smoothed_log_weights"], az_lw, rtol=0.08, atol=0.05, label=f"{label} weights"
            )

    def test_psis_smooth_log_weights_extreme_range_no_silent_zero_k(self) -> None:
        rng = np.random.default_rng(42)
        # Case 1: Extreme span (> 750 log-units) where ArviZ also produces a finite diagnostic k > 1
        lw_extreme = np.concatenate(
            [rng.normal(0.0, 1.0, 420), np.linspace(50.0, 400.0, 79), [800.0]]
        )
        assert float(np.max(lw_extreme) - np.percentile(lw_extreme, 80)) > 750.0
        so_ps = so.bayes.psis_smooth_log_weights(lw_extreme, r_eff=1.0)
        _, az_k = az_array_stats.psislw(-lw_extreme.copy(), r_eff=1.0)
        assert float(az_k) > 1.0
        assert so_ps["pareto_k"] > 0.7
        assert np.all(np.isfinite(so_ps["smoothed_log_weights"]))
        _assert_close(
            float(np.sum(np.exp(so_ps["smoothed_log_weights"]))), 1.0, rtol=1e-12, atol=1e-12
        )

        # Case 2: Ultra-extreme Cauchy draw (> 7000 log-units span) where linear exp underflows
        lw_cauchy = np.random.default_rng(1).standard_cauchy(size=500)
        assert float(np.max(lw_cauchy) - np.percentile(lw_cauchy, 80)) > 750.0
        so_cauchy = so.bayes.psis_smooth_log_weights(lw_cauchy, r_eff=1.0)
        assert np.isfinite(so_cauchy["pareto_k"])
        assert so_cauchy["pareto_k"] > 1.0
        assert np.all(np.isfinite(so_cauchy["smoothed_log_weights"]))
        _assert_close(
            float(np.sum(np.exp(so_cauchy["smoothed_log_weights"]))), 1.0, rtol=1e-12, atol=1e-12
        )

    def test_compiled_model_pointwise_log_lik_and_prior_unconstrained(self) -> None:
        y8 = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
        s8 = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
        hm = so.bayes.hierarchical_normal_model(
            y8, s8, centered=False, mu_prior_loc=0.0, mu_prior_sd=5.0, tau_prior_scale=5.0
        )

        # 1) sample_prior_unconstrained matches analytical prior & bijector moments
        u_prior = hm.sample_prior_unconstrained(n_draws=4000, seed=42)
        assert u_prior.shape == (4000, hm.unconstrained_dim)
        # Reproducible with same seed
        _assert_close(
            u_prior, hm.sample_prior_unconstrained(n_draws=4000, seed=42), rtol=0.0, atol=0.0
        )
        # Index 0 is unconstrained mu ~ N(0, 5^2); index 1 is log(tau), tau ~ HalfCauchy(5)
        _assert_close(float(np.mean(u_prior[:, 0])), 0.0, atol=0.25)
        _assert_close(float(np.std(u_prior[:, 0], ddof=1)), 5.0, rtol=0.05)
        # theta_raw[0..7] ~ N(0, 1)
        _assert_close(np.mean(u_prior[:, 2:], axis=0), np.zeros(8), atol=0.08)
        _assert_close(np.std(u_prior[:, 2:], axis=0, ddof=1), np.ones(8), rtol=0.05)

        # 2) eval_pointwise_log_lik matches BOTH InferenceData.log_likelihood() AND manual norm.logpdf
        idata = hm.sample_nuts(n_draws=150, n_warmup=150, n_chains=2, target_accept=0.9, seed=42)
        u_arr = idata.unconstrained_array()
        ll_arr = idata.log_likelihood()
        assert ll_arr is not None
        for chain_i in range(2):
            for draw_i in [0, 50, 149]:
                u = u_arr[chain_i, draw_i, :]
                pw = hm.eval_pointwise_log_lik(u)
                _assert_close(pw, ll_arr[chain_i, draw_i, :], rtol=1e-13, atol=1e-13)
                # Manual exact per-observation normal logpdf using constrained parameters
                c_draw = hm.constrain_draw(u)
                # In non-centered model, theta = mu + tau * theta_raw
                mu_v = float(c_draw[0])
                tau_v = float(c_draw[1])
                theta_v = mu_v + tau_v * c_draw[2:10]
                manual_pw = sp_stats.norm.logpdf(y8, loc=theta_v, scale=s8)
                _assert_close(pw, manual_pw, rtol=1e-12, atol=1e-12)

    def test_hierarchical_normal_model_across_nuts_advi_pathfinder_smc(self) -> None:
        y8 = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
        s8 = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

        hm_nc = so.bayes.hierarchical_normal_model(y8, s8, centered=False)
        hm_c = so.bayes.hierarchical_normal_model(y8, s8, centered=True)
        assert hm_nc.unconstrained_dim == 10
        assert hm_c.unconstrained_dim == 10

        # NUTS on non-centered Eight Schools (exact reference: mu ~ 4.4, tau ~ 3.6)
        idata_nuts = hm_nc.sample_nuts(
            n_draws=400, n_warmup=400, n_chains=2, target_accept=0.9, seed=42
        )
        mu_nuts = float(np.mean(idata_nuts.posterior()["mu"]))
        tau_nuts = float(np.mean(idata_nuts.posterior()["tau"]))
        assert 2.5 < mu_nuts < 6.5
        assert 1.5 < tau_nuts < 6.5

        # Centered parameterization also runs cleanly through NUTS and gives consistent mu
        idata_c = hm_c.sample_nuts(
            n_draws=300, n_warmup=300, n_chains=2, target_accept=0.95, seed=42
        )
        assert 1.5 < float(np.mean(idata_c.posterior()["mu"])) < 7.5

        # ADVI
        advi = hm_nc.fit_advi(mode="mean_field", n_iter=1000, n_draws=400, seed=42)
        mu_advi = float(np.mean(advi["idata"].posterior()["mu"]))
        assert 2.0 < mu_advi < 7.0

        # Pathfinder
        pf = hm_nc.fit_pathfinder(n_paths=4, n_draws=400, seed=42)
        assert np.isfinite(pf["elbo"])
        assert np.isfinite(pf["pareto_k"])
        assert pf["idata"].posterior()["mu"].size == 400

        # SMC
        smc = hm_nc.sample_smc(n_particles=250, n_chains=2, seed=42)
        mu_smc = float(np.mean(smc["idata"].posterior()["mu"]))
        assert 2.0 < mu_smc < 7.0
        assert np.isfinite(smc["log_marginal_likelihood"])

    def test_poisson_glm_and_student_t_robust_regression_vs_pymc(self) -> None:
        rng = np.random.default_rng(17)
        n = 40
        X = rng.standard_normal((n, 2))

        # 1) Poisson log-link GLM: exact logp & dlogp vs live PyMC + posterior mean recovery
        beta_true = np.array([0.45, -0.35])
        b0_true = 0.8
        y_pois = rng.poisson(np.exp(b0_true + X @ beta_true)).astype(float)

        with Model() as m_p:
            b0 = m_p.normal("b0", 0.0, 2.0)
            b = m_p.normal_vec("b", 2, 0.0, 2.0)
            m_p.observe_linear_poisson_log("y", X, b, y_pois, intercept=b0)
        cm_p = m_p.compile()

        with pm.Model() as pm_p:
            pb0 = pm.Normal("b0", mu=0.0, sigma=2.0)
            pb = pm.Normal("b", mu=0.0, sigma=2.0, shape=2)
            pm.Poisson("y", mu=pm.math.exp(pb0 + pm.math.dot(X, pb)), observed=y_pois)
        pm_logp = pm_p.compile_logp()
        pm_dlogp = pm_p.compile_dlogp()

        # PyMC 6.3.x evaluates Normal/HalfNormal/StudentT log-constants (e.g. ln 2) in float32
        # (~2e-9 per term, ~1e-7 total), while gradients match to 1e-12. Always assert <= 1e-13
        # float64 exactness against scipy.stats, and apply 1e-7 logp tolerance only on PyMC < 6.5.
        pymc_ver = tuple(int(part) for part in pm.__version__.split(".")[:2])
        pymc_lp_tol = 1e-7 if pymc_ver < (6, 5) else 1e-10

        for z_pt in [np.array([0.5, 0.3, -0.2]), np.array([-0.1, 0.6, -0.4])]:
            lp_so, grad_so = cm_p.eval_logp_and_grad(z_pt)
            lp_scipy = float(
                sp_stats.norm.logpdf(z_pt[0], loc=0.0, scale=2.0)
                + sp_stats.norm.logpdf(z_pt[1:], loc=0.0, scale=2.0).sum()
                + sp_stats.poisson.logpmf(y_pois, np.exp(z_pt[0] + X @ z_pt[1:])).sum()
            )
            _assert_close(lp_so, lp_scipy, rtol=1e-13, atol=1e-13)
            pt = {"b0": z_pt[0], "b": z_pt[1:]}
            _assert_close(lp_so, float(pm_logp(pt)), rtol=pymc_lp_tol, atol=pymc_lp_tol)
            _assert_close(grad_so, pm_dlogp(pt), rtol=1e-12, atol=1e-12)

        idata_p = cm_p.sample_nuts(n_draws=300, n_warmup=300, n_chains=2, seed=42)
        post_p = idata_p.posterior()
        # Compare Bayesian posterior means against frequentist Poisson GLM MLE
        glm_mle = sm.GLM(
            y_pois, np.column_stack([np.ones(n), X]), family=sm.families.Poisson()
        ).fit()
        _assert_close(
            np.array([np.mean(post_p["b0"]), np.mean(post_p["b[0]"]), np.mean(post_p["b[1]"])]),
            glm_mle.params,
            rtol=0.15,
            atol=0.12,
        )

        # 2) Student-t robust regression (nu = 3) with high-leverage gross outliers vs live PyMC logp/dlogp
        x_r = rng.standard_normal(n)
        x_r[0] = 2.5
        x_r[1] = 2.2
        y_r = 1.5 + 2.2 * x_r + 0.5 * rng.standard_normal(n)
        y_r[0] += 30.0  # gross high-leverage outlier pulling OLS sharply upward
        y_r[1] += 28.0

        with Model() as m_t:
            a = m_t.normal("a", 0.0, 5.0)
            slope = m_t.normal("slope", 0.0, 5.0)
            sigma = m_t.half_normal("sigma", 2.0)
            mu_vars = [a + slope * float(xi) for xi in x_r]
            m_t.observe_student_t("y", 3.0, mu_vars, sigma, y_r)
        cm_t = m_t.compile()

        with pm.Model() as pm_t:
            pa = pm.Normal("a", mu=0.0, sigma=5.0)
            psl = pm.Normal("slope", mu=0.0, sigma=5.0)
            psig = pm.HalfNormal("sigma", sigma=2.0)
            pm.StudentT("y", nu=3.0, mu=pa + psl * x_r, sigma=psig, observed=y_r)
        pm_t_logp = pm_t.compile_logp()
        pm_t_dlogp = pm_t.compile_dlogp()

        for z_pt in [np.array([1.2, 2.0, -0.3]), np.array([1.6, 2.3, 0.1])]:
            lp_so, grad_so = cm_t.eval_logp_and_grad(z_pt)
            sig = float(np.exp(z_pt[2]))
            lp_scipy = float(
                sp_stats.norm.logpdf(z_pt[0], loc=0.0, scale=5.0)
                + sp_stats.norm.logpdf(z_pt[1], loc=0.0, scale=5.0)
                + sp_stats.halfnorm.logpdf(sig, scale=2.0)
                + z_pt[2]
                + sp_stats.t.logpdf(y_r, df=3.0, loc=z_pt[0] + z_pt[1] * x_r, scale=sig).sum()
            )
            _assert_close(lp_so, lp_scipy, rtol=1e-13, atol=1e-13)
            pt_t = {"a": z_pt[0], "slope": z_pt[1], "sigma_log__": z_pt[2]}
            _assert_close(lp_so, float(pm_t_logp(pt_t)), rtol=pymc_lp_tol, atol=pymc_lp_tol)
            _assert_close(grad_so, pm_t_dlogp(pt_t), rtol=1e-11, atol=1e-11)

        idata_t = cm_t.sample_nuts(n_draws=300, n_warmup=300, n_chains=2, seed=42)
        post_t = idata_t.posterior()
        # Student-t posterior remains accurate despite huge outliers (whereas OLS is badly biased)
        ols_slope = float(np.cov(x_r, y_r, ddof=1)[0, 1] / np.var(x_r, ddof=1))
        so_slope = float(np.mean(post_t["slope"]))
        assert abs(so_slope - 2.2) < 0.35
        assert abs(so_slope - 2.2) < abs(ols_slope - 2.2)
