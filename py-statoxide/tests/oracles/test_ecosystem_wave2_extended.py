"""Exhaustive Wave 2 Extended Ecosystem Oracle Suite (`so-stats` & `so-reg`).

Absorbs certified fixtures, reference results, and live-ecosystem parity for:
  - All 53 newly bound `statoxide.stats` APIs (29 Tier-A + 24 Tier-B) against
    `scipy.stats`, `scipy/stats/tests/data/studentized_range_mpmath_ref.json`,
    `statsmodels.stats` (`results_meta.py`, `proportion`, `inter_rater`,
    `contingency_tables`, `diagnostic`, `weightstats`), live R (`stats`, `MASS`),
    and exact mathematical oracles.
  - All 17 newly bound `statoxide.reg` APIs plus `x_new`/`wald_test`/`compute_mem`/
    `vcov_kind` upgrades against certified `statsmodels` R/Stata/SAS fixtures
    (`results_grunfeld_ols_robust_cluster.py`, `results_macro_ols_robust.py`,
    `results_rls_R.csv`, `results_rls_stata.csv`, `glmnet_r_results.py`,
    `lasso_data.csv`, `dietox.csv`, `pastes.csv`, `influence_measures_R.csv`,
    `stata_cancer_glm.csv`, `stata_lbw_glm.csv`, `stata_medpar1_glm.csv`,
    `inv_gaussian.csv`, `results_tweedie_aweights_nonrobust.csv`,
    `enet_binomial.csv`, `foodexpenditure.csv`, `results_betareg.py`,
    `ologit_ucla.csv`, `ships.csv`, `results_kernel_regression.csv`,
    `test_lowess_simple.csv`, `test_lowess_delta.csv`, `autos.csv`,
    `motorcycle.csv`, `logit_gam_mgcv.csv`), `scikit-learn`, and live R
    (`stats`, `MASS`, `nlme`, `mgcv`).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import pathlib
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy
import statsmodels
import statsmodels.api as sm
import statsmodels.sandbox.stats.runs as sm_runs
import statsmodels.stats.contingency_tables as sm_ct
import statsmodels.stats.descriptivestats as sm_desc
import statsmodels.stats.diagnostic as sm_diag
import statsmodels.stats.inter_rater as sm_ir
import statsmodels.stats.meta_analysis as sm_meta
import statsmodels.stats.proportion as sm_prop
import statsmodels.stats.sandwich_covariance as sm_sw
import statsmodels.stats.weightstats as sm_ws
from scipy import optimize as sp_opt
from scipy import stats as sp_stats
from scipy.special import expit, gammaln
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import MNLogit, NegativeBinomial
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.nonparametric.kernel_regression import KernelReg
from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.regression.recursive_ls import RecursiveLS
from statsmodels.regression.rolling import RollingOLS
from statsmodels.robust.norms import HuberT
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import OLSInfluence

import statoxide as so

pytestmark = pytest.mark.oracle


# =============================================================================
# Shared dynamic fixture discovery & live R helpers (OSS-clean: zero local paths)
# =============================================================================


def _scipy_root() -> pathlib.Path:
    return pathlib.Path(scipy.__file__).parent


def _sm_root() -> pathlib.Path:
    return pathlib.Path(statsmodels.__file__).parent


def _load_py_module(path: pathlib.Path, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_r_json(r_body: str) -> dict[str, Any]:
    """Execute an R snippet that prints a JSON object to stdout and parse it."""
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
to_json_mat <- function(m) {{
  rows <- apply(m, 1, to_json_vec)
  paste0("[", paste(rows, collapse = ","), "]")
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


def _r_vec(arr: np.ndarray | list[float]) -> str:
    return "c(" + ",".join(f"{float(v):.17g}" for v in arr) + ")"


def _assert_close(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    label: str = "",
) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


# =============================================================================
# PART 1: ALL 29 NEWLY BOUND TIER-A `so.stats` FUNCTIONS
# =============================================================================


class TestStatsTierAGoodnessOfFitAndParametric:
    """Tier-A GOF (`cramer_von_mises_1samp`, `ks_1samp`) & parametric/scale tests."""

    def test_cramer_von_mises_1samp_distributions_and_interfaces(self) -> None:
        rng = np.random.default_rng(1001)
        cases = [
            (
                "normal",
                rng.normal(2.0, 1.5, 60),
                {"mu": 2.0, "sigma": 1.5},
                sp_stats.norm(loc=2.0, scale=1.5).cdf,
            ),
            (
                "expon",
                rng.exponential(scale=2.5, size=60),
                {"scale": 2.5},
                sp_stats.expon(scale=2.5).cdf,
            ),
            (
                "gamma",
                rng.gamma(shape=3.0, scale=1.5, size=60),
                {"shape": 3.0, "scale": 1.5},
                sp_stats.gamma(a=3.0, scale=1.5).cdf,
            ),
            (
                "beta",
                rng.beta(2.0, 5.0, size=60),
                {"alpha": 2.0, "beta": 5.0},
                sp_stats.beta(2.0, 5.0).cdf,
            ),
            (
                "uniform",
                rng.uniform(-1.0, 3.0, size=60),
                {"low": -1.0, "high": 3.0},
                sp_stats.uniform(loc=-1.0, scale=4.0).cdf,
            ),
        ]
        for name, x, params, sp_cdf in cases:
            got = so.stats.cramer_von_mises_1samp(x, dist=name, params=params)
            ref = sp_stats.cramervonmises(x, sp_cdf)
            _assert_close(got["statistic"], ref.statistic, rtol=1e-12, atol=1e-12, label=name)
            # Csorgo-Faraway asymptotic series vs SciPy's exact Bessel-K approximation agree to ~5e-3
            _assert_close(got["p_value"], ref.pvalue, rtol=1e-2, atol=5e-3, label=f"{name} p")

        # Callable CDF & precomputed cdf_values must match named-dist identically.
        x_norm = cases[0][1]
        cdf_fn = cases[0][3]
        ref_norm = sp_stats.cramervonmises(x_norm, cdf_fn)
        got_cb = so.stats.cramer_von_mises_1samp(x_norm, dist=cdf_fn)
        got_cv = so.stats.cramer_von_mises_1samp(x_norm, cdf_values=cdf_fn(x_norm))
        _assert_close(got_cb["statistic"], ref_norm.statistic, rtol=1e-13, atol=1e-13)
        _assert_close(got_cv["statistic"], ref_norm.statistic, rtol=1e-13, atol=1e-13)
        _assert_close(got_cb["p_value"], got_cv["p_value"], rtol=1e-13, atol=1e-13)

    def test_ks_1samp_distributions_alternatives_and_interfaces(self) -> None:
        rng = np.random.default_rng(1002)
        cases = [
            (
                "normal",
                rng.normal(1.2, 0.8, 55),
                {"mu": 1.2, "sigma": 0.8},
                sp_stats.norm(1.2, 0.8).cdf,
            ),
            ("expon", rng.exponential(2.0, 55), {"scale": 2.0}, sp_stats.expon(scale=2.0).cdf),
            (
                "gamma",
                rng.gamma(2.5, 1.2, 55),
                {"shape": 2.5, "scale": 1.2},
                sp_stats.gamma(2.5, scale=1.2).cdf,
            ),
            (
                "beta",
                rng.beta(1.5, 3.0, 55),
                {"alpha": 1.5, "beta": 3.0},
                sp_stats.beta(1.5, 3.0).cdf,
            ),
            (
                "uniform",
                rng.uniform(0.0, 5.0, 55),
                {"low": 0.0, "high": 5.0},
                sp_stats.uniform(0.0, 5.0).cdf,
            ),
        ]
        for name, x, params, sp_cdf in cases:
            for alt in ("two-sided", "less", "greater"):
                got = so.stats.ks_1samp(x, dist=name, params=params, alternative=alt)
                ref = sp_stats.kstest(x, sp_cdf, alternative=alt)
                _assert_close(
                    got["statistic"], ref.statistic, rtol=1e-12, atol=1e-12, label=f"{name}/{alt}"
                )
                _assert_close(
                    got["p_value"], ref.pvalue, rtol=1e-7, atol=1e-10, label=f"{name}/{alt} p"
                )

        x_norm, cdf_fn = cases[0][1], cases[0][3]
        ref_norm = sp_stats.kstest(x_norm, cdf_fn)
        got_cb = so.stats.ks_1samp(x_norm, dist=cdf_fn)
        got_cv = so.stats.ks_1samp(x_norm, cdf_values=cdf_fn(x_norm))
        _assert_close(got_cb["statistic"], ref_norm.statistic, rtol=1e-13, atol=1e-13)
        _assert_close(got_cv["statistic"], ref_norm.statistic, rtol=1e-13, atol=1e-13)

    def test_fligner_killeen_vs_scipy_and_live_r(self) -> None:
        rng = np.random.default_rng(1003)
        g1 = rng.normal(0.0, 1.0, 22)
        g2 = rng.normal(1.0, 2.2, 26)
        g3 = rng.normal(-0.5, 0.7, 20)

        got = so.stats.fligner_killeen_test([g1, g2, g3], center="median")
        ref_sp = sp_stats.fligner(g1, g2, g3, center="median")
        _assert_close(got["statistic"], ref_sp.statistic, rtol=1e-12, atol=1e-12)
        _assert_close(got["p_value"], ref_sp.pvalue, rtol=1e-12, atol=1e-12)

        r_res = _run_r_json(
            f"""
            res <- fligner.test(list({_r_vec(g1)}, {_r_vec(g2)}, {_r_vec(g3)}))
            cat(sprintf('{{"stat": %s, "p": %s}}\\n',
                        fmt_num(res$statistic), fmt_num(res$p.value)))
            """
        )
        _assert_close(got["statistic"], r_res["stat"], rtol=1e-12, atol=1e-12)
        _assert_close(got["p_value"], r_res["p"], rtol=1e-12, atol=1e-12)

        # Documented scope: StatOxide enforces median-centering (matching R fligner.test).
        for unsupported in ("mean", "trimmed"):
            with pytest.raises(ValueError, match="center='median'"):
                so.stats.fligner_killeen_test([g1, g2, g3], center=unsupported)

    def test_f_test_var_vs_live_r(self) -> None:
        rng = np.random.default_rng(1004)
        x = rng.normal(0.0, 1.8, 28)
        y = rng.normal(1.0, 1.1, 34)
        for alt in ("two-sided", "less", "greater"):
            r_alt = "two.sided" if alt == "two-sided" else alt
            got = so.stats.f_test_var(x, y, alternative=alt)
            r_res = _run_r_json(
                f"""
                res <- var.test({_r_vec(x)}, {_r_vec(y)}, alternative = "{r_alt}")
                cat(sprintf('{{"stat": %s, "p": %s, "est": %s, "lo": %s, "hi": %s}}\\n',
                            fmt_num(res$statistic), fmt_num(res$p.value),
                            fmt_num(res$estimate), fmt_num(res$conf.int[1]),
                            fmt_num(res$conf.int[2])))
                """
            )
            _assert_close(got["statistic"], r_res["stat"], rtol=1e-12, atol=1e-12, label=alt)
            _assert_close(got["p_value"], r_res["p"], rtol=1e-12, atol=1e-12, label=alt)
            if alt == "two-sided" and got["conf_int"] is not None:
                _assert_close(got["conf_int"]["lower"], r_res["lo"], rtol=1e-11, atol=1e-11)
                _assert_close(got["conf_int"]["upper"], r_res["hi"], rtol=1e-11, atol=1e-11)

    def test_z_test_1samp_and_2samp_exact(self) -> None:
        rng = np.random.default_rng(1005)
        x = rng.normal(5.4, 2.0, 45)
        y = rng.normal(4.7, 1.5, 38)

        mu0, sigma = 5.0, 2.0
        z1_ref = (np.mean(x) - mu0) / (sigma / np.sqrt(len(x)))
        for alt, p_ref in [
            ("two-sided", 2.0 * sp_stats.norm.sf(abs(z1_ref))),
            ("greater", sp_stats.norm.sf(z1_ref)),
            ("less", sp_stats.norm.cdf(z1_ref)),
        ]:
            got = so.stats.z_test_1samp(x, popmean=mu0, sigma=sigma, alternative=alt)
            _assert_close(got["statistic"], z1_ref, rtol=1e-13, atol=1e-13)
            _assert_close(got["p_value"], p_ref, rtol=1e-13, atol=1e-13)
        got1 = so.stats.z_test_1samp(x, popmean=mu0, sigma=sigma)
        z_crit = sp_stats.norm.isf(0.025)
        se1 = sigma / np.sqrt(len(x))
        _assert_close(got1["conf_int"]["lower"], np.mean(x) - z_crit * se1, rtol=1e-12, atol=1e-12)
        _assert_close(got1["conf_int"]["upper"], np.mean(x) + z_crit * se1, rtol=1e-12, atol=1e-12)

        sx, sy, diff0 = 2.0, 1.5, 0.25
        se2 = np.sqrt(sx**2 / len(x) + sy**2 / len(y))
        z2_ref = ((np.mean(x) - np.mean(y)) - diff0) / se2
        for alt, p_ref in [
            ("two-sided", 2.0 * sp_stats.norm.sf(abs(z2_ref))),
            ("greater", sp_stats.norm.sf(z2_ref)),
            ("less", sp_stats.norm.cdf(z2_ref)),
        ]:
            got = so.stats.z_test_2samp(x, y, sx, sy, diff=diff0, alternative=alt)
            _assert_close(got["statistic"], z2_ref, rtol=1e-13, atol=1e-13)
            _assert_close(got["p_value"], p_ref, rtol=1e-13, atol=1e-13)
        got2 = so.stats.z_test_2samp(x, y, sx, sy, diff=diff0)
        est = np.mean(x) - np.mean(y)
        _assert_close(got2["estimate"], est, rtol=1e-13, atol=1e-13)
        _assert_close(got2["conf_int"]["lower"], est - z_crit * se2, rtol=1e-12, atol=1e-12)
        _assert_close(got2["conf_int"]["upper"], est + z_crit * se2, rtol=1e-12, atol=1e-12)

    def test_studentized_range_sf_all_scipy_mpmath_reference_cases(self) -> None:
        ref_path = _scipy_root() / "stats" / "tests" / "data" / "studentized_range_mpmath_ref.json"
        payload = json.loads(ref_path.read_text())
        cdf_cases = payload["cdf_data"]
        assert len(cdf_cases) == 72

        for case in cdf_cases:
            src = case["src_case"]
            q = float(src["q"])
            k = int(src["k"])
            df = float(src["v"])
            expected_sf = 1.0 - float(case["mp_result"])
            got_sf = so.stats.studentized_range_sf(q, k, df)
            _assert_close(
                got_sf,
                expected_sf,
                rtol=1e-8,
                atol=1e-10,
                label=f"studentized_range_sf(q={q}, k={k}, df={df})",
            )


class TestStatsTierANonparametricDescriptiveAndResampling:
    """Tier-A nonparametric tests, descriptive matrices, KDE-ND, and jackknife."""

    def test_mood_median_cochran_q_runs_and_sign_tests(self) -> None:
        rng = np.random.default_rng(1006)
        g1 = rng.normal(0.0, 1.0, 25)
        g2 = rng.normal(0.8, 1.2, 28)
        g3 = rng.normal(-0.5, 0.9, 24)

        mm_so = so.stats.mood_median_test([g1, g2, g3])
        mm_sp = sp_stats.median_test(g1, g2, g3, correction=False)
        _assert_close(mm_so["statistic"], mm_sp.statistic, rtol=1e-12, atol=1e-12)
        _assert_close(mm_so["p_value"], mm_sp.pvalue, rtol=1e-12, atol=1e-12)

        bin_tab = np.array(
            [
                [1, 0, 1, 0],
                [1, 1, 0, 1],
                [0, 0, 1, 0],
                [1, 0, 0, 0],
                [1, 1, 1, 1],
                [0, 1, 0, 0],
                [1, 0, 1, 1],
                [0, 0, 0, 0],
                [1, 1, 0, 0],
                [0, 1, 1, 0],
                [1, 0, 1, 0],
                [1, 1, 1, 0],
            ],
            dtype=float,
        )
        cq_so = so.stats.cochran_q(bin_tab)
        cq_sm = sm_ct.cochrans_q(bin_tab)
        _assert_close(cq_so["statistic"], cq_sm.statistic, rtol=1e-12, atol=1e-12)
        _assert_close(cq_so["p_value"], cq_sm.pvalue, rtol=1e-12, atol=1e-12)

        # Even-length array (no observation equals median): exact parity vs statsmodels
        rx_even = rng.normal(size=44)
        rt_even = so.stats.runs_test(rx_even, cutoff="median")
        rt_sm_z, rt_sm_p = sm_runs.runstest_1samp(rx_even, cutoff="median", correction=False)
        _assert_close(rt_even["statistic"], rt_sm_z, rtol=1e-12, atol=1e-12)
        _assert_close(rt_even["p_value"], rt_sm_p, rtol=1e-12, atol=1e-12)

        # Odd-length array: StatOxide follows NIST/R Wald-Wolfowitz convention (drops ties == med)
        rx = rng.normal(size=45)
        rt_odd = so.stats.runs_test(rx, cutoff="median")
        med = float(np.median(rx))
        signs = (rx[rx != med] > med).astype(int)
        n1, n2 = int(np.sum(signs == 1)), int(np.sum(signs == 0))
        n_runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
        mu_r = 1.0 + 2.0 * n1 * n2 / (n1 + n2)
        var_r = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
        z_ref = (n_runs - mu_r) / np.sqrt(var_r)
        _assert_close(rt_odd["statistic"], z_ref, rtol=1e-12, atol=1e-12)
        _assert_close(rt_odd["p_value"], 2.0 * sp_stats.norm.sf(abs(z_ref)), rtol=1e-12, atol=1e-12)

        # Sign test: 1-sample and paired, all 3 alternatives
        m0 = 0.15
        st_so = so.stats.sign_test(rx, m0=m0)
        _, st_sm_p = sm_desc.sign_test(rx, mu0=m0)
        n_pos = int(np.sum(rx > m0))
        n_eff = int(np.sum(rx != m0))
        _assert_close(st_so["statistic"], float(n_pos), rtol=0.0, atol=0.0)
        _assert_close(st_so["p_value"], st_sm_p, rtol=1e-12, atol=1e-12)
        for alt in ("two-sided", "less", "greater"):
            got_a = so.stats.sign_test(rx, m0=m0, alternative=alt)
            ref_a = sp_stats.binomtest(n_pos, n_eff, 0.5, alternative=alt).pvalue
            _assert_close(got_a["p_value"], ref_a, rtol=1e-12, atol=1e-12, label=alt)
        ry = rx - rng.normal(0.3, 0.5, len(rx))
        st_pair = so.stats.sign_test(rx, ry)
        st_diff = so.stats.sign_test(rx - ry, m0=0.0)
        _assert_close(st_pair["p_value"], st_diff["p_value"], rtol=1e-14, atol=1e-14)

    def test_corr_cov_partial_corr_ecdf_ranks_trimmed_winsorize_weighted(self) -> None:
        rng = np.random.default_rng(1007)
        mat = rng.normal(size=(80, 5))
        mat[:, 1] = 0.7 * mat[:, 0] - 0.4 * mat[:, 2] + 0.5 * rng.normal(size=80)

        _assert_close(so.stats.corr_matrix(mat), np.corrcoef(mat, rowvar=False), rtol=1e-13)
        _assert_close(so.stats.cov_matrix(mat, ddof=1), np.cov(mat, rowvar=False, ddof=1))
        _assert_close(so.stats.cov_matrix(mat, ddof=0), np.cov(mat, rowvar=False, ddof=0))

        # Exact partial correlation via Frisch-Waugh OLS residuals
        x, y, z = mat[:, 0], mat[:, 1], mat[:, 2:]
        z_int = sm.add_constant(z)
        rx = x - z_int @ np.linalg.lstsq(z_int, x, rcond=None)[0]
        ry = y - z_int @ np.linalg.lstsq(z_int, y, rcond=None)[0]
        r_exact = float(np.corrcoef(rx, ry)[0, 1])
        df_exact = len(x) - z.shape[1] - 2
        t_exact = r_exact * np.sqrt(df_exact / (1.0 - r_exact**2))
        for alt, p_exact in [
            ("two-sided", 2.0 * sp_stats.t.sf(abs(t_exact), df_exact)),
            ("greater", sp_stats.t.sf(t_exact, df_exact)),
            ("less", sp_stats.t.cdf(t_exact, df_exact)),
        ]:
            pc = so.stats.partial_correlation(x, y, z, alternative=alt)
            _assert_close(pc["statistic"], r_exact, rtol=1e-12, atol=1e-12, label=alt)
            _assert_close(pc["p_value"], p_exact, rtol=1e-12, atol=1e-12, label=alt)

        # ECDF with ties
        tied = np.array([3.0, 1.0, 2.0, 2.0, 5.0, 2.0, 1.0])
        ec = so.stats.ecdf(tied)
        sp_ec = sp_stats.ecdf(tied)
        _assert_close(ec["values"], sp_ec.cdf.quantiles, rtol=1e-15, atol=1e-15)
        _assert_close(ec["cdf"], sp_ec.cdf.probabilities, rtol=1e-15, atol=1e-15)

        # rank_data across all 5 tie-breaking methods
        for method in ("average", "min", "max", "dense", "ordinal"):
            _assert_close(
                so.stats.rank_data(tied, method=method),
                sp_stats.rankdata(tied, method=method),
                rtol=0.0,
                atol=0.0,
                label=method,
            )

        # trimmed_mean & winsorize
        samp = rng.normal(10.0, 3.0, 50)
        for prop in (0.0, 0.1, 0.2):
            _assert_close(
                so.stats.trimmed_mean(samp, prop),
                sp_stats.trim_mean(samp, prop),
                rtol=1e-13,
                atol=1e-13,
            )
        w_in = np.array([10.0, 1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0, 5.0])
        w_out = so.stats.winsorize(w_in, 0.1, 0.2)
        # 10% of 10 -> clamp bottom 1 to 2nd order stat (2.0); 20% -> clamp top 2 to 8th stat (8.0)
        expected_w = np.clip(w_in, 2.0, 8.0)
        _assert_close(w_out, expected_w, rtol=1e-15, atol=1e-15)

        # weighted_mean & weighted_variance (population ddof=0 & Kish reliability ddof=1)
        wt = rng.uniform(0.5, 4.0, len(samp))
        wmean_ref = float(np.average(samp, weights=wt))
        _assert_close(so.stats.weighted_mean(samp, wt), wmean_ref, rtol=1e-14, atol=1e-14)
        wsum = float(np.sum(wt))
        wsum2 = float(np.sum(wt**2))
        ss_w = float(np.sum(wt * (samp - wmean_ref) ** 2))
        _assert_close(so.stats.weighted_variance(samp, wt, ddof=0), ss_w / wsum, rtol=1e-13)
        _assert_close(
            so.stats.weighted_variance(samp, wt, ddof=1),
            ss_w / (wsum - wsum2 / wsum),
            rtol=1e-13,
        )

    def test_kde_nd_eval_2d_and_3d_vs_scipy_gaussian_kde(self) -> None:
        rng = np.random.default_rng(1008)
        for dim in (2, 3):
            cov = np.eye(dim) + 0.35 * (np.ones((dim, dim)) - np.eye(dim))
            data = rng.multivariate_normal(np.zeros(dim), cov, size=75)
            pts = rng.multivariate_normal(np.zeros(dim), cov, size=15)
            for bw in ("scott", "silverman", 0.65):
                got = so.stats.kde_nd_eval(data, pts, bw_method=bw)
                ref = sp_stats.gaussian_kde(data.T, bw_method=bw)
                _assert_close(
                    got["density"],
                    ref(pts.T),
                    rtol=1e-12,
                    atol=1e-14,
                    label=f"kde_{dim}d_{bw}",
                )
                assert got["dim"] == dim

    def test_jackknife_mean_exact(self) -> None:
        rng = np.random.default_rng(1009)
        x = rng.normal(3.5, 2.0, 35)
        n = len(x)
        jk = so.stats.jackknife_mean(x, alpha=0.05)
        mean_x = float(np.mean(x))
        se_x = float(np.std(x, ddof=1) / np.sqrt(n))
        loo_ref = (np.sum(x) - x) / (n - 1)
        _assert_close(jk["estimate"], mean_x, rtol=1e-14, atol=1e-14)
        _assert_close(jk["bias"], 0.0, rtol=0.0, atol=1e-13)
        _assert_close(jk["bias_corrected_estimate"], mean_x, rtol=1e-13, atol=1e-13)
        _assert_close(jk["std_error"], se_x, rtol=1e-13, atol=1e-13)
        _assert_close(jk["leave_one_out"], loo_ref, rtol=1e-13, atol=1e-13)
        # For the linear sample mean, pseudo-values equal the observations themselves.
        _assert_close(jk["pseudo_values"], x, rtol=1e-12, atol=1e-12)
        z = sp_stats.norm.isf(0.025)
        _assert_close(jk["conf_int"]["lower"], mean_x - z * se_x, rtol=1e-12, atol=1e-12)
        _assert_close(jk["conf_int"]["upper"], mean_x + z * se_x, rtol=1e-12, atol=1e-12)


class TestStatsTierAExperimentsAndConformal:
    """Tier-A power/sample size, ratio A/B, mSPRT stream, Jackknife+, and APS."""

    def test_power_and_sample_size_two_proportions(self) -> None:
        p1, p2, alpha = 0.12, 0.18, 0.05
        p_bar = 0.5 * (p1 + p2)
        se_null = np.sqrt(2.0 * p_bar * (1.0 - p_bar))
        se_alt = np.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))

        for alt in ("two-sided", "greater"):
            n_req = so.stats.sample_size_two_proportions(
                p1, p2, power=0.80, alpha=alpha, alternative=alt
            )
            pw_at_n = so.stats.power_two_proportions(p1, p2, n_req, alpha=alpha, alternative=alt)
            pw_prev = so.stats.power_two_proportions(
                p1, p2, n_req - 1, alpha=alpha, alternative=alt
            )
            assert pw_at_n >= 0.80
            assert pw_prev < 0.80

            # Verify exact pooled-null / unpooled-alt Fleiss normal power formula
            z_a = sp_stats.norm.isf(alpha / 2.0 if alt == "two-sided" else alpha)
            delta = abs(p2 - p1) if alt == "two-sided" else (p2 - p1)
            z_stat = (delta * np.sqrt(n_req) - z_a * se_null) / se_alt
            pw_exact = float(sp_stats.norm.cdf(z_stat))
            if alt == "two-sided":
                pw_exact += float(
                    sp_stats.norm.cdf((-delta * np.sqrt(n_req) - z_a * se_null) / se_alt)
                )
            _assert_close(pw_at_n, pw_exact, rtol=1e-5, atol=1e-5, label=alt)

    def test_sample_size_log_rank_schoenfeld_exact(self) -> None:
        for hr, power, alpha, prob_event, ratio in [
            (0.7, 0.8, 0.05, 1.0, 1.0),
            (0.65, 0.9, 0.05, 0.6, 1.5),
            (1.4, 0.85, 0.01, 0.75, 2.0),
        ]:
            got = so.stats.sample_size_log_rank(
                hr, power=power, alpha=alpha, prob_event=prob_event, ratio=ratio
            )
            z_a = sp_stats.norm.isf(alpha / 2.0)
            z_b = sp_stats.norm.isf(1.0 - power)
            p_trt = ratio / (1.0 + ratio)
            p_ctrl = 1.0 - p_trt
            d_exact = int(np.ceil((z_a + z_b) ** 2 / (p_trt * p_ctrl * np.log(hr) ** 2)))
            n_total_exact = int(np.ceil(d_exact / prob_event))
            assert got["required_events"] == d_exact
            assert got["total_sample_size"] == got["n_treatment"] + got["n_control"]
            assert got["total_sample_size"] >= n_total_exact

    def test_ratio_metric_ab_test_exact_delta_method(self) -> None:
        rng = np.random.default_rng(1010)
        nc, nt = 120, 140
        den_c = rng.gamma(8.0, 1.5, nc)
        num_c = 1.2 * den_c + rng.normal(0.0, 2.0, nc)
        den_t = rng.gamma(8.0, 1.5, nt)
        num_t = 1.35 * den_t + rng.normal(0.0, 2.0, nt)

        got = so.stats.ratio_metric_ab_test(num_c, den_c, num_t, den_t, alpha=0.05)

        def _ratio_and_var(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
            mx, my = float(np.mean(num)), float(np.mean(den))
            r = mx / my
            vx = float(np.var(num, ddof=1))
            vy = float(np.var(den, ddof=1))
            cxy = float(np.cov(num, den, ddof=1)[0, 1])
            var_r = (vx - 2.0 * r * cxy + (r**2) * vy) / (len(num) * my**2)
            return r, var_r

        rc, vc = _ratio_and_var(num_c, den_c)
        rt, vt = _ratio_and_var(num_t, den_t)
        se_exact = float(np.sqrt(vc + vt))
        diff_exact = rt - rc
        z_exact = diff_exact / se_exact
        p_exact = float(2.0 * sp_stats.norm.sf(abs(z_exact)))

        _assert_close(got["ratio_ctrl"], rc, rtol=1e-13, atol=1e-13)
        _assert_close(got["ratio_trt"], rt, rtol=1e-13, atol=1e-13)
        _assert_close(got["diff"], diff_exact, rtol=1e-13, atol=1e-13)
        _assert_close(got["rel_lift"], diff_exact / rc, rtol=1e-13, atol=1e-13)
        _assert_close(got["std_error"], se_exact, rtol=1e-12, atol=1e-12)
        _assert_close(got["test"]["statistic"], z_exact, rtol=1e-12, atol=1e-12)
        _assert_close(got["test"]["p_value"], p_exact, rtol=1e-12, atol=1e-12)

    def test_msprt_stream_consistency_with_msprt_normal(self) -> None:
        rng = np.random.default_rng(1011)
        diffs = rng.normal(0.45, 1.0, 40)
        sigma_sq, tau_sq, alpha = 1.0, 0.25, 0.05
        stream = so.stats.msprt_stream(diffs, sigma_sq=sigma_sq, tau_sq=tau_sq, alpha=alpha)
        assert len(stream) == len(diffs)

        running_min_p = 1.0
        for t in range(1, len(diffs) + 1):
            step = stream[t - 1]
            single = so.stats.msprt_normal(
                float(np.mean(diffs[:t])), sigma_sq, t, tau_sq, alpha=alpha
            )
            assert step["n"] == t
            _assert_close(step["diff_mean"], single["diff_mean"], rtol=1e-13, atol=1e-13)
            _assert_close(
                step["likelihood_ratio"], single["likelihood_ratio"], rtol=1e-12, atol=1e-12
            )
            running_min_p = min(running_min_p, single["always_valid_p"])
            _assert_close(step["always_valid_p"], running_min_p, rtol=1e-12, atol=1e-12)
            assert step["rejected"] == (running_min_p <= alpha)

    def test_jackknife_plus_intervals_exact_barber_2021_bounds(self) -> None:
        rng = np.random.default_rng(1012)
        n_train, n_test, alpha = 40, 8, 0.1
        resid_loo = np.abs(rng.normal(0.0, 1.0, n_train))
        pred_loo = rng.normal(10.0, 0.5, size=(n_test, n_train))

        got = so.stats.jackknife_plus_intervals(resid_loo, pred_loo, alpha=alpha)
        # Barber et al. (2021) Theorem 1:
        #   lower_j = floor(alpha * (n + 1))-th smallest of (pred_loo[j, i] - resid_loo[i])
        #   upper_j = ceil((1 - alpha) * (n + 1))-th smallest of (pred_loo[j, i] + resid_loo[i])
        k_lo = max(1, int(np.floor(alpha * (n_train + 1)))) - 1
        k_hi = min(n_train, int(np.ceil((1.0 - alpha) * (n_train + 1)))) - 1
        lo_ref = np.sort(pred_loo - resid_loo[None, :], axis=1)[:, k_lo]
        hi_ref = np.sort(pred_loo + resid_loo[None, :], axis=1)[:, k_hi]
        _assert_close(got["lower"], lo_ref, rtol=1e-13, atol=1e-13)
        _assert_close(got["upper"], hi_ref, rtol=1e-13, atol=1e-13)
        _assert_close(got["mean_width"], float(np.mean(hi_ref - lo_ref)), rtol=1e-13)

    def test_adaptive_prediction_sets_exact_and_coverage(self) -> None:
        rng = np.random.default_rng(1013)
        n_cal, n_test, n_cls, alpha = 400, 500, 5, 0.1
        logits_cal = rng.normal(0.0, 1.5, size=(n_cal, n_cls))
        probs_cal = np.exp(logits_cal) / np.exp(logits_cal).sum(axis=1, keepdims=True)
        labels_cal = np.array([rng.choice(n_cls, p=p) for p in probs_cal])

        logits_test = rng.normal(0.0, 1.5, size=(n_test, n_cls))
        probs_test = np.exp(logits_test) / np.exp(logits_test).sum(axis=1, keepdims=True)
        labels_test = np.array([rng.choice(n_cls, p=p) for p in probs_test])

        # Non-randomized APS: exact conformal score quantile verification
        aps_det = so.stats.adaptive_prediction_sets(
            probs_cal, labels_cal, probs_test, alpha=alpha, randomized=False
        )
        scores = []
        for i in range(n_cal):
            order = np.argsort(-probs_cal[i], kind="mergesort")
            pos = int(np.where(order == labels_cal[i])[0][0])
            scores.append(float(np.sum(probs_cal[i, order[: pos + 1]])))
        k = min(n_cal, int(np.ceil((n_cal + 1) * (1.0 - alpha)))) - 1
        q_ref = float(np.sort(scores)[k])
        _assert_close(aps_det["quantile"], q_ref, rtol=1e-12, atol=1e-12)
        cov_det = float(np.mean([labels_test[i] in aps_det["sets"][i] for i in range(n_test)]))
        assert cov_det >= 1.0 - alpha - 0.04

        # Randomized APS: exact reproducibility + tight marginal coverage
        aps_rand = so.stats.adaptive_prediction_sets(
            probs_cal, labels_cal, probs_test, alpha=alpha, randomized=True, seed=99
        )
        aps_rand2 = so.stats.adaptive_prediction_sets(
            probs_cal, labels_cal, probs_test, alpha=alpha, randomized=True, seed=99
        )
        assert aps_rand["sets"] == aps_rand2["sets"]
        cov_rand = float(np.mean([labels_test[i] in aps_rand["sets"][i] for i in range(n_test)]))
        assert 1.0 - alpha - 0.05 <= cov_rand <= 1.0 - alpha + 0.05


# =============================================================================
# PART 2: ALL 24 NEWLY BOUND TIER-B `so.stats` FUNCTIONS
# =============================================================================


class TestStatsTierBScaleGofAndMultipleComparisons:
    """Tier-B scale tests, 2-sample/k-sample GOF, composite GOF, and Dunnett."""

    def test_ansari_bradley_exact_and_tied_vs_scipy_and_r(self) -> None:
        rng = np.random.default_rng(2001)
        x = rng.normal(0.0, 1.0, 18)
        y = rng.normal(0.0, 2.2, 20)
        for alt in ("two-sided", "less", "greater"):
            got = so.stats.ansari_bradley_test(x, y, alternative=alt)
            ref = sp_stats.ansari(x, y, alternative=alt)
            _assert_close(got["statistic"], ref.statistic, rtol=1e-13, atol=1e-13, label=alt)
            _assert_close(got["p_value"], ref.pvalue, rtol=1e-7, atol=1e-8, label=alt)

        r_res = _run_r_json(
            f"""
            res <- ansari.test({_r_vec(x)}, {_r_vec(y)}, exact = TRUE)
            cat(sprintf('{{"stat": %s, "p": %s}}\\n',
                        fmt_num(res$statistic), fmt_num(res$p.value)))
            """
        )
        got2 = so.stats.ansari_bradley_test(x, y)
        _assert_close(got2["statistic"], r_res["stat"], rtol=1e-12, atol=1e-12)
        _assert_close(got2["p_value"], r_res["p"], rtol=1e-7, atol=1e-8)

        # Tied observations (asymptotic variance with tie correction)
        xt, yt = np.round(x, 1), np.round(y, 1)
        got_t = so.stats.ansari_bradley_test(xt, yt)
        ref_t = sp_stats.ansari(xt, yt)
        _assert_close(got_t["statistic"], ref_t.statistic, rtol=1e-12, atol=1e-12)
        _assert_close(got_t["p_value"], ref_t.pvalue, rtol=1e-12, atol=1e-12)

    def test_mood_scale_exact_and_tied_vs_scipy_and_r(self) -> None:
        rng = np.random.default_rng(2002)
        x = rng.normal(0.0, 1.0, 20)
        y = rng.normal(0.0, 2.0, 24)
        for alt in ("two-sided", "less", "greater"):
            got = so.stats.mood_scale_test(x, y, alternative=alt)
            ref = sp_stats.mood(x, y, alternative=alt)
            _assert_close(got["statistic"], ref.statistic, rtol=1e-13, atol=1e-13, label=alt)
            _assert_close(got["p_value"], ref.pvalue, rtol=1e-13, atol=1e-13, label=alt)

        r_res = _run_r_json(
            f"""
            res <- mood.test({_r_vec(x)}, {_r_vec(y)})
            cat(sprintf('{{"stat": %s, "p": %s}}\\n',
                        fmt_num(res$statistic), fmt_num(res$p.value)))
            """
        )
        got2 = so.stats.mood_scale_test(x, y)
        _assert_close(got2["statistic"], r_res["stat"], rtol=1e-12, atol=1e-12)
        _assert_close(got2["p_value"], r_res["p"], rtol=1e-12, atol=1e-12)

        xt, yt = np.round(x, 1), np.round(y, 1)
        got_t = so.stats.mood_scale_test(xt, yt)
        ref_t = sp_stats.mood(xt, yt)
        _assert_close(got_t["statistic"], ref_t.statistic, rtol=1e-12, atol=1e-12)
        _assert_close(got_t["p_value"], ref_t.pvalue, rtol=1e-12, atol=1e-12)

    def test_epps_singleton_bws_and_anderson_ksamp_vs_scipy(self) -> None:
        rng = np.random.default_rng(2003)
        x = rng.normal(0.0, 1.0, 25)
        y = rng.normal(0.5, 1.6, 28)

        # Epps-Singleton (default t and custom t)
        for t_grid in (None, [0.3, 0.9]):
            got_es = so.stats.epps_singleton_2samp(x, y, t=t_grid)
            ref_es = (
                sp_stats.epps_singleton_2samp(x, y)
                if t_grid is None
                else sp_stats.epps_singleton_2samp(x, y, t=t_grid)
            )
            _assert_close(got_es["statistic"], ref_es.statistic, rtol=1e-11, atol=1e-11)
            _assert_close(got_es["p_value"], ref_es.pvalue, rtol=1e-11, atol=1e-11)

        # Baumgartner-Weiss-Schindler: exact statistic across all 3 alternatives + MC permutation
        xs, ys = x[:6], y[:6]
        for alt in ("two-sided", "less", "greater"):
            got_bws = so.stats.bws_test(xs, ys, alternative=alt, n_resamples=9999, seed=42)
            ref_bws = sp_stats.bws_test(
                xs, ys, alternative=alt, method=sp_stats.PermutationMethod()
            )
            _assert_close(
                got_bws["statistic"], ref_bws.statistic, rtol=1e-12, atol=1e-12, label=alt
            )
            _assert_close(got_bws["p_value"], ref_bws.pvalue, rtol=0.05, atol=0.025, label=alt)
            got_bws_rep = so.stats.bws_test(xs, ys, alternative=alt, n_resamples=9999, seed=42)
            assert got_bws["p_value"] == got_bws_rep["p_value"]

        got_mc = so.stats.bws_test(x[:14], y[:14], n_resamples=3000, seed=42)
        ref_mc = sp_stats.bws_test(
            x[:14], y[:14], method=sp_stats.PermutationMethod(n_resamples=3000, rng=42)
        )
        _assert_close(got_mc["statistic"], ref_mc.statistic, rtol=1e-12, atol=1e-12)
        _assert_close(got_mc["p_value"], ref_mc.pvalue, rtol=0.15, atol=0.03)

        # Scholz-Stephens k-sample Anderson-Darling (`midrank=True` & `midrank=False`)
        g1 = rng.normal(0.0, 1.0, 20)
        g2 = rng.normal(0.4, 1.0, 22)
        g3 = rng.normal(-0.3, 1.2, 18)
        for midrank in (True, False):
            got_ak = so.stats.anderson_ksamp([g1, g2, g3], midrank=midrank)
            ref_ak = sp_stats.anderson_ksamp([g1, g2, g3], midrank=midrank)
            _assert_close(
                got_ak["statistic"], ref_ak.statistic, rtol=1e-12, atol=1e-12, label=str(midrank)
            )
            _assert_close(
                got_ak["p_value"], ref_ak.pvalue, rtol=1e-11, atol=1e-12, label=str(midrank)
            )
            _assert_close(got_ak["critical_values"], ref_ak.critical_values, rtol=1e-12)

    def test_anderson_darling_all_5_dists_and_lilliefors_vs_scipy_sm(self) -> None:
        rng = np.random.default_rng(2004)
        for d_so, d_sp in [
            ("normal", "norm"),
            ("expon", "expon"),
            ("logistic", "logistic"),
            ("gumbel_r", "gumbel_r"),
            ("gumbel_l", "gumbel_l"),
        ]:
            z = rng.exponential(2.0, 60) if d_so == "expon" else rng.normal(1.0, 2.0, 60)
            got = so.stats.anderson_darling_test(z, dist=d_so)
            if "method" in inspect.signature(sp_stats.anderson).parameters:
                ref = sp_stats.anderson(z, dist=d_sp, method="interpolate")
            else:
                ref = sp_stats.anderson(z, dist=d_sp)
            _assert_close(got["statistic"], ref.statistic, rtol=1e-8, atol=1e-9, label=d_so)
            assert 0.0 <= got["p_value"] <= 1.0

        z_norm = rng.normal(2.0, 3.0, 60)
        z_exp = rng.exponential(1.5, 60)
        for d_so, d_sm, arr in [("normal", "norm", z_norm), ("expon", "exp", z_exp)]:
            got_l = so.stats.lilliefors_test(arr, dist=d_so)
            ref_stat, ref_p = sm_diag.lilliefors(arr, dist=d_sm)
            _assert_close(got_l["statistic"], ref_stat, rtol=1e-12, atol=1e-12, label=d_so)
            # Dallal-Wilkinson / Stephens analytic approximation vs statsmodels MC table
            _assert_close(got_l["p_value"], ref_p, rtol=0.1, atol=0.02, label=f"lilliefors {d_so}")

    def test_dunnett_test_all_alternatives_vs_scipy(self) -> None:
        rng = np.random.default_rng(2005)
        ctrl = rng.normal(0.0, 1.0, 16)
        t1 = rng.normal(0.9, 1.0, 15)
        t2 = rng.normal(-0.5, 1.0, 17)
        t3 = rng.normal(1.3, 1.0, 14)

        for alt in ("two-sided", "less", "greater"):
            got = so.stats.dunnett_test([t1, t2, t3], ctrl, alternative=alt)
            ref = sp_stats.dunnett(t1, t2, t3, control=ctrl, alternative=alt, rng=42)
            _assert_close(got["statistics"], ref.statistic, rtol=1e-12, atol=1e-12, label=alt)
            # SciPy uses QMC integration with ~1e-4 precision; StatOxide uses deterministic quadrature
            _assert_close(got["p_values"], ref.pvalue, rtol=5e-3, atol=5e-4, label=f"dunnett {alt}")
            assert got["df"] == (len(ctrl) + len(t1) + len(t2) + len(t3) - 4)


class TestStatsTierBAssociationTransformsContingencyEntropyMeta:
    """Tier-B Somers' D, Chatterjee xi, Box-Cox/YJ, 2x2/props/TOST, entropy, kappa, meta."""

    def test_somers_d_and_chatterjee_xi(self) -> None:
        sx = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4], dtype=float)
        sy = np.array([1, 2, 1, 2, 3, 2, 3, 3, 2, 3, 4, 3], dtype=float)
        for alt in ("two-sided", "less", "greater"):
            got = so.stats.somers_d(sx, sy, alternative=alt)
            ref = sp_stats.somersd(sx, sy, alternative=alt)
            _assert_close(got["statistic"], ref.statistic, rtol=1e-12, atol=1e-12, label=alt)
            _assert_close(got["p_value"], ref.pvalue, rtol=1e-12, atol=1e-12, label=alt)

        # Exact Chatterjee (2021) rank correlation formula (untied & tied)
        rng = np.random.default_rng(2006)
        x = rng.uniform(-2.0, 2.0, 80)
        y = np.sin(2.5 * x) + 0.05 * rng.normal(size=80)
        got_xi = so.stats.chatterjee_xi(x, y)
        order = np.argsort(x)
        r = sp_stats.rankdata(y[order], method="max")
        l_rank = sp_stats.rankdata(-y[order], method="max")
        n = len(x)
        xi_exact = 1.0 - n * np.sum(np.abs(np.diff(r))) / (2.0 * np.sum(l_rank * (n - l_rank)))
        _assert_close(got_xi["statistic"], xi_exact, rtol=1e-13, atol=1e-13)
        # Untied asymptotic variance = 2 / (5 n)
        z_exact = xi_exact * np.sqrt(5.0 * n / 2.0)
        _assert_close(got_xi["p_value"], sp_stats.norm.sf(z_exact), rtol=1e-12, atol=1e-14)

        # Tied y: Chatterjee (2021) Theorem 2.2 tied variance
        yt = np.round(y, 1)
        got_xit = so.stats.chatterjee_xi(x, yt)
        rt = sp_stats.rankdata(yt[order], method="max")
        lt = sp_stats.rankdata(-yt[order], method="max")
        xit_exact = 1.0 - n * np.sum(np.abs(np.diff(rt))) / (2.0 * np.sum(lt * (n - lt)))
        _assert_close(got_xit["statistic"], xit_exact, rtol=1e-12, atol=1e-12)
        assert 0.0 <= got_xit["p_value"] <= 1.0

    def test_boxcox_and_yeojohnson_vs_scipy_and_mass(self) -> None:
        rng = np.random.default_rng(2007)
        xp = rng.gamma(2.2, 3.0, 90)
        for lam in (-1.0, 0.0, 0.35, 1.0, 2.0):
            _assert_close(
                so.stats.boxcox_llf(xp, lam),
                sp_stats.boxcox_llf(lam, xp),
                rtol=1e-12,
                atol=1e-12,
                label=f"bc_llf {lam}",
            )
        bc_so = so.stats.boxcox_transform(xp, alpha=0.05)
        bc_y, bc_lam, bc_ci = sp_stats.boxcox(xp, alpha=0.05)
        _assert_close(bc_so["lambda"], bc_lam, rtol=1e-6, atol=1e-7)
        _assert_close(bc_so["transformed"], bc_y, rtol=1e-6, atol=1e-6)
        _assert_close(bc_so["conf_int"]["lower"], bc_ci[0], rtol=1e-6, atol=1e-6)
        _assert_close(bc_so["conf_int"]["upper"], bc_ci[1], rtol=1e-6, atol=1e-6)

        # Fixed lambda transform
        bc_fixed = so.stats.boxcox_transform(xp, lmbda=0.0)
        _assert_close(bc_fixed["transformed"], np.log(xp), rtol=1e-14, atol=1e-14)

        # Cross-check MLE lambda against live R MASS::boxcox on intercept-only model
        r_bc = _run_r_json(
            f"""
            library(MASS)
            y <- {_r_vec(xp)}
            res <- boxcox(y ~ 1, lambda = seq(-2, 2, length.out = 4001), plotit = FALSE)
            lam_hat <- res$x[which.max(res$y)]
            cat(sprintf('{{"lam": %s}}\\n', fmt_num(lam_hat)))
            """
        )
        _assert_close(bc_so["lambda"], r_bc["lam"], rtol=1e-3, atol=2e-3)

        # Yeo-Johnson (handles negative, zero, and positive observations)
        xy = np.concatenate([rng.normal(0.0, 2.0, 88), [0.0, -3.5]])
        for lam in (-1.0, 0.0, 0.5, 1.0, 2.0):
            _assert_close(
                so.stats.yeojohnson_llf(xy, lam),
                sp_stats.yeojohnson_llf(lam, xy),
                rtol=1e-12,
                atol=1e-12,
                label=f"yj_llf {lam}",
            )
        yj_so = so.stats.yeojohnson_transform(xy)
        yj_y, yj_lam = sp_stats.yeojohnson(xy)
        _assert_close(yj_so["lambda"], yj_lam, rtol=1e-6, atol=1e-7)
        _assert_close(yj_so["transformed"], yj_y, rtol=1e-6, atol=1e-6)

    def test_odds_ratio_relative_risk_proportions_and_tost(self) -> None:
        tab = np.array([[24, 12], [7, 31]], dtype=int)
        or_so = so.stats.odds_ratio_2x2(tab, alpha=0.05)
        or_sp = sp_stats.contingency.odds_ratio(tab, kind="sample")
        or_ci = or_sp.confidence_interval(confidence_level=0.95)
        _assert_close(or_so["odds_ratio"], or_sp.statistic, rtol=1e-13, atol=1e-13)
        _assert_close(or_so["conf_int"]["lower"], or_ci.low, rtol=1e-12, atol=1e-12)
        _assert_close(or_so["conf_int"]["upper"], or_ci.high, rtol=1e-12, atol=1e-12)

        rr_so = so.stats.relative_risk_2x2(24, 36, 7, 38, alpha=0.05)
        rr_sp = sp_stats.contingency.relative_risk(24, 36, 7, 38)
        rr_ci = rr_sp.confidence_interval(confidence_level=0.95)
        _assert_close(rr_so["relative_risk"], rr_sp.relative_risk, rtol=1e-13, atol=1e-13)
        _assert_close(rr_so["conf_int"]["lower"], rr_ci.low, rtol=1e-12, atol=1e-12)
        _assert_close(rr_so["conf_int"]["upper"], rr_ci.high, rtol=1e-12, atol=1e-12)

        # proportion_confint across all 5 methods
        for method in ("normal", "wilson", "agresti_coull", "beta", "jeffreys"):
            ci_so = so.stats.proportion_confint(27, 100, alpha=0.05, method=method)
            lo_sm, hi_sm = sm_prop.proportion_confint(27, 100, alpha=0.05, method=method)
            _assert_close(ci_so["lower"], lo_sm, rtol=1e-12, atol=1e-12, label=f"{method} lo")
            _assert_close(ci_so["upper"], hi_sm, rtol=1e-12, atol=1e-12, label=f"{method} hi")

        # proportions_ztest 1-sample & 2-sample across all 3 alternatives
        for alt_so, alt_sm in [
            ("two-sided", "two-sided"),
            ("less", "smaller"),
            ("greater", "larger"),
        ]:
            z1_so = so.stats.proportions_ztest(27, 100, value=0.20, alternative=alt_so)
            z1_sm, p1_sm = sm_prop.proportions_ztest(27, 100, value=0.20, alternative=alt_sm)
            _assert_close(z1_so["statistic"], z1_sm, rtol=1e-13, atol=1e-13)
            _assert_close(z1_so["p_value"], p1_sm, rtol=1e-13, atol=1e-13)

            z2_so = so.stats.proportions_ztest([27, 19], [100, 110], alternative=alt_so)
            z2_sm, p2_sm = sm_prop.proportions_ztest([27, 19], [100, 110], alternative=alt_sm)
            _assert_close(z2_so["statistic"], z2_sm, rtol=1e-13, atol=1e-13)
            _assert_close(z2_so["p_value"], p2_sm, rtol=1e-13, atol=1e-13)

        # tost_ind (pooled & Welch)
        rng = np.random.default_rng(2008)
        x = rng.normal(0.1, 1.0, 35)
        y = rng.normal(0.0, 1.4, 40)
        for ev, uv in [(True, "pooled"), (False, "unequal")]:
            got_t = so.stats.tost_ind(x, y, -0.8, 0.8, equal_var=ev)
            p_sm, lo_sm, hi_sm = sm_ws.ttost_ind(x, y, -0.8, 0.8, usevar=uv)
            _assert_close(got_t["p_value"], p_sm, rtol=1e-12, atol=1e-12)
            _assert_close(got_t["lower_test"]["statistic"], lo_sm[0], rtol=1e-12, atol=1e-12)
            _assert_close(got_t["upper_test"]["statistic"], hi_sm[0], rtol=1e-12, atol=1e-12)

    def test_shannon_and_differential_entropy_vs_scipy(self) -> None:
        pk = np.array([0.1, 0.2, 0.35, 0.35])
        qk = np.array([0.25, 0.25, 0.25, 0.25])
        for base in (None, 2.0, 10.0):
            _assert_close(
                so.stats.shannon_entropy(pk, base=base),
                sp_stats.entropy(pk, base=base),
                rtol=1e-13,
                atol=1e-13,
            )
            _assert_close(
                so.stats.shannon_entropy(pk, qk, base=base),
                sp_stats.entropy(pk, qk, base=base),
                rtol=1e-13,
                atol=1e-13,
            )

        rng = np.random.default_rng(2009)
        x = rng.normal(0.0, 2.0, 90)
        for m_so, m_sp in [
            ("vasicek", "vasicek"),
            ("van_es", "van es"),
            ("ebrahimi", "ebrahimi"),
            ("correa", "correa"),
        ]:
            for win, base in [(None, None), (7, 2.0)]:
                got = so.stats.differential_entropy(x, method=m_so, window_length=win, base=base)
                sp_kwargs: dict[str, Any] = {"method": m_sp, "base": base}
                if win is not None:
                    sp_kwargs["window_length"] = win
                ref = sp_stats.differential_entropy(x, **sp_kwargs)
                _assert_close(got, ref, rtol=1e-13, atol=1e-13, label=f"{m_so}/{win}/{base}")

    def test_cohens_kappa_fleiss_kappa_and_meta_analysis(self) -> None:
        ktab = np.array([[22, 4, 1], [3, 19, 5], [1, 2, 16]], dtype=float)
        for w_so, w_sm in [("unweighted", None), ("linear", "linear"), ("quadratic", "quadratic")]:
            got = so.stats.cohens_kappa(ktab, weights=w_so)
            ref = sm_ir.cohens_kappa(ktab, wt=w_sm, return_results=True)
            _assert_close(got["kappa"], ref.kappa, rtol=1e-12, atol=1e-12, label=w_so)
            _assert_close(got["std_error"], ref.std_kappa, rtol=1e-12, atol=1e-12, label=w_so)
            _assert_close(got["std_error_null"], ref.std_kappa0, rtol=1e-12, atol=1e-12, label=w_so)

        ftab = np.array(
            [
                [0, 0, 0, 0, 14],
                [0, 2, 6, 4, 2],
                [0, 0, 3, 5, 6],
                [0, 3, 9, 2, 0],
                [2, 2, 8, 1, 1],
                [7, 7, 0, 0, 0],
                [3, 2, 6, 3, 0],
                [2, 5, 3, 2, 2],
                [6, 5, 2, 1, 0],
                [0, 2, 2, 3, 7],
            ],
            dtype=float,
        )
        fk_so = so.stats.fleiss_kappa(ftab)
        fk_sm = sm_ir.fleiss_kappa(ftab)
        _assert_close(fk_so["kappa"], fk_sm, rtol=1e-13, atol=1e-13)

        # Certified R metafor reference results loaded dynamically from statsmodels results_meta.py
        rm = _load_py_module(_sm_root() / "stats/tests/results/results_meta.py", "sm_results_meta")
        eff = np.asarray(rm.exk1_metafor.yi, dtype=float)
        var = np.asarray(rm.exk1_metafor.vi, dtype=float)

        for method, ref_metafor, sm_re in [
            ("fixed", rm.exk1_fe, "dl"),
            ("dl", rm.exk1_dl, "dl"),
            ("pm", rm.exk1_metafor, "iterated"),
        ]:
            got = so.stats.meta_analysis(eff, var, method=method, alpha=0.05)
            _assert_close(got["effect"], ref_metafor.b, rtol=1e-11, atol=1e-11, label=method)
            _assert_close(got["std_error"], ref_metafor.se, rtol=1e-11, atol=1e-11, label=method)
            _assert_close(
                got["conf_int"]["lower"], ref_metafor.ci_lb, rtol=1e-10, atol=1e-10, label=method
            )
            _assert_close(
                got["conf_int"]["upper"], ref_metafor.ci_ub, rtol=1e-10, atol=1e-10, label=method
            )
            _assert_close(got["q_stat"], ref_metafor.QE, rtol=1e-10, atol=1e-9, label=method)
            _assert_close(got["q_p_value"], ref_metafor.QEp, rtol=1e-10, atol=1e-11, label=method)
            expected_tau2 = 0.0 if method == "fixed" else float(ref_metafor.tau2)
            _assert_close(got["tau2"], expected_tau2, rtol=1e-10, atol=1e-11, label=method)

            # Cross-check against statsmodels combine_effects
            sm_res = sm_meta.combine_effects(eff, var, method_re=sm_re)
            ref_e = sm_res.mean_effect_fe if method == "fixed" else sm_res.mean_effect_re
            _assert_close(got["effect"], ref_e, rtol=1e-6, atol=1e-6, label=f"sm {method}")

        # Exact profile REML oracle for method='reml'
        def _neg_reml(tau2: float) -> float:
            w = 1.0 / (var + tau2)
            sw = float(np.sum(w))
            mu = float(np.sum(w * eff) / sw)
            return 0.5 * float(
                np.sum(np.log(var + tau2)) + np.log(sw) + np.sum(w * (eff - mu) ** 2)
            )

        opt = sp_opt.minimize_scalar(
            _neg_reml, bounds=(0.0, 20.0), method="bounded", options={"xatol": 1e-13}
        )
        got_reml = so.stats.meta_analysis(eff, var, method="reml")
        w_reml = 1.0 / (var + opt.x)
        eff_reml = float(np.sum(w_reml * eff) / np.sum(w_reml))
        se_reml = float(1.0 / np.sqrt(np.sum(w_reml)))
        _assert_close(got_reml["tau2"], opt.x, rtol=1e-7, atol=1e-7)
        _assert_close(got_reml["effect"], eff_reml, rtol=1e-8, atol=1e-8)
        _assert_close(got_reml["std_error"], se_reml, rtol=1e-8, atol=1e-8)


# =============================================================================
# PART 3: CERTIFIED `statsmodels/regression` FIXTURES & NEW LINEAR/PENALIZED APIS
# =============================================================================


class TestRegLinearCertifiedFixturesAndNewApis:
    """Grunfeld/Macro robust SEs, RLS, RollingOLS, RestrictedLS, glmnet, LMM, influence, ANOVA."""

    def test_grunfeld_cluster_and_macro_robust_certified_fixtures(self) -> None:
        gr_mod = _load_py_module(
            _sm_root() / "regression/tests/results/results_grunfeld_ols_robust_cluster.py",
            "sm_grunfeld_res",
        )
        dtapa = sm.datasets.grunfeld.load_pandas()
        y_g = dtapa.endog[:200].to_numpy(float)
        x_g = sm.add_constant(dtapa.exog[:200][["value", "capital"]], prepend=False).to_numpy(float)
        _, firm_id = np.unique(np.asarray(dtapa.exog[:200]["firm"]), return_inverse=True)

        fit_cl = so.reg.fit_ols(
            x_g, y_g, vcov_kind="clustered", clusters=firm_id, small_sample_correction=True
        )
        _assert_close(fit_cl["coefficients"], gr_mod.results_cluster.params, rtol=1e-6, atol=1e-6)
        _assert_close(fit_cl["std_errors"], gr_mod.results_cluster.bse, rtol=1e-6, atol=1e-6)

        fit_cl_lg = so.reg.fit_ols(
            x_g, y_g, vcov_kind="clustered", clusters=firm_id, small_sample_correction=False
        )
        _assert_close(
            fit_cl_lg["std_errors"], gr_mod.results_cluster_large.bse, rtol=1e-6, atol=1e-6
        )

        # Macrodata certified HC0, HC1, HC2, HC3, and HAC(4) Stata/ivreg2 fixtures
        mac_mod = _load_py_module(
            _sm_root() / "regression/tests/results/results_macro_ols_robust.py",
            "sm_macro_res",
        )
        d2 = sm.datasets.macrodata.load_pandas().data
        g_gdp = 400.0 * np.diff(np.log(d2["realgdp"].to_numpy(float)))
        g_inv = 400.0 * np.diff(np.log(d2["realinv"].to_numpy(float)))
        x_m = sm.add_constant(np.c_[g_gdp, d2["realint"].to_numpy(float)[:-1]], prepend=False)

        fit_hc0 = so.reg.fit_ols(x_m, g_inv, vcov_kind="hc0")
        fit_hc1 = so.reg.fit_ols(x_m, g_inv, vcov_kind="hc1")
        fit_hc2 = so.reg.fit_ols(x_m, g_inv, vcov_kind="hc2")
        fit_hc3 = so.reg.fit_ols(x_m, g_inv, vcov_kind="hc3")
        fit_hac = so.reg.fit_ols(x_m, g_inv, vcov_kind="hac", hac_lags=4)
        ols_sm = sm.OLS(g_inv, x_m).fit()

        _assert_close(fit_hc0["std_errors"], mac_mod.results_ivhc0_large.bse, rtol=1e-11)
        _assert_close(fit_hc1["std_errors"], mac_mod.results_ivhc0_small.bse, rtol=1e-11)
        _assert_close(fit_hc2["std_errors"], ols_sm.HC2_se, rtol=1e-12)
        _assert_close(fit_hc3["std_errors"], ols_sm.HC3_se, rtol=1e-12)
        _assert_close(fit_hac["std_errors"], mac_mod.results_ivhac4_large.bse, rtol=1e-11)

    def test_fit_recursive_ls_vs_r_stata_and_statsmodels(self) -> None:
        rls_r = pd.read_csv(_sm_root() / "regression/tests/results/results_rls_R.csv")
        rls_st = pd.read_csv(_sm_root() / "regression/tests/results/results_rls_stata.csv")
        d2 = sm.datasets.macrodata.load_pandas().data
        y = d2["cpi"].to_numpy(float)
        x = sm.add_constant(d2["m1"].to_numpy(float))

        got = so.reg.fit_recursive_ls(x, y)
        sm_rls = RecursiveLS(y, x).fit()

        assert got["start_index"] == 2
        # Recursive coefficients and residuals match certified R strucchange/quantreg CSV
        _assert_close(
            got["params"][1:],
            rls_r[["beta1", "beta2"]].to_numpy(float),
            rtol=1e-8,
            atol=1e-8,
        )
        _assert_close(
            got["recursive_residuals"],
            rls_r["rec_resid"].to_numpy(float),
            rtol=1e-8,
            atol=1e-8,
        )
        # Recursive residuals match certified Stata cusum6 CSV (from index 3 onward)
        _assert_close(
            got["recursive_residuals"][1:],
            rls_st["rr"].iloc[3:].to_numpy(float),
            rtol=1e-4,
            atol=1e-4,
        )
        # CUSUM-SQ matches statsmodels RecursiveLS to machine precision
        _assert_close(got["cusum_squares"], sm_rls.cusum_squares, rtol=1e-10, atol=1e-10)
        # Exact Brown-Durbin-Evans (1975) CUSUM using uncentered RMS sigma
        w = got["recursive_residuals"]
        sigma_bde = float(np.sqrt(np.mean(w**2)))
        _assert_close(got["cusum"], np.cumsum(w) / sigma_bde, rtol=1e-13, atol=1e-13)
        assert bool(got["cusum_rejects_5pct"]) == bool(
            np.any(
                (got["cusum"] > got["cusum_upper_5pct"]) | (got["cusum"] < got["cusum_lower_5pct"])
            )
        )

    def test_fit_rolling_ols_and_restricted_ls(self) -> None:
        d2 = sm.datasets.macrodata.load_pandas().data
        g_gdp = 400.0 * np.diff(np.log(d2["realgdp"].to_numpy(float)))
        g_inv = 400.0 * np.diff(np.log(d2["realinv"].to_numpy(float)))
        x = sm.add_constant(np.c_[g_gdp, d2["realint"].to_numpy(float)[:-1]])

        roll_so = so.reg.fit_rolling_ols(x, g_inv, window=40)
        roll_sm = RollingOLS(g_inv, x, window=40).fit()
        valid = ~np.isnan(roll_sm.params[:, 0])
        _assert_close(roll_so["params"], roll_sm.params[valid], rtol=1e-11, atol=1e-11)
        _assert_close(roll_so["std_errors"], roll_sm.bse[valid], rtol=1e-11, atol=1e-11)
        _assert_close(roll_so["r_squared"], roll_sm.rsquared[valid], rtol=1e-12, atol=1e-12)
        assert roll_so["window"] == 40

        # Restricted LS exact KKT linear equality constraints R * beta = q
        r_mat = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
        q_vec = np.array([3.5, -9.0])
        got_r = so.reg.fit_restricted_ls(x, g_inv, r_mat, q_vec)
        ols_u = so.reg.fit_ols(x, g_inv)
        xtx_i = np.linalg.inv(x.T @ x)
        b_u = ols_u["coefficients"]
        s_mat = r_mat @ xtx_i @ r_mat.T
        b_r_exact = b_u - xtx_i @ r_mat.T @ np.linalg.solve(s_mat, r_mat @ b_u - q_vec)
        _assert_close(got_r["coefficients"], b_r_exact, rtol=1e-12, atol=1e-12)
        _assert_close(r_mat @ got_r["coefficients"], q_vec, rtol=1e-13, atol=1e-13)
        f_exact = ((got_r["rss"] - ols_u["rss"]) / 2.0) / (ols_u["rss"] / (len(g_inv) - x.shape[1]))
        p_exact = float(sp_stats.f.sf(f_exact, 2, len(g_inv) - x.shape[1]))
        _assert_close(got_r["restriction_test"]["statistic"], f_exact, rtol=1e-12, atol=1e-12)
        _assert_close(got_r["restriction_test"]["p_value"], p_exact, rtol=1e-12, atol=1e-12)

    def test_fit_ridge_and_elastic_net_vs_glmnet_r_and_sklearn(self) -> None:
        glmnet_mod = _load_py_module(
            _sm_root() / "regression/tests/results/glmnet_r_results.py",
            "sm_glmnet_r",
        )
        lasso_data = np.loadtxt(
            _sm_root() / "regression/tests/results/lasso_data.csv", delimiter=","
        )

        # Verify all 18 certified R glmnet scenarios (L2, ElasticNet 0.5, Lasso 1.0)
        for idx in range(18):
            vec = getattr(glmnet_mod, f"rslt_{idx}")
            n, p = int(vec[0]), int(vec[1])
            l1_wt, lam = float(vec[2]), float(vec[3])
            ref_params = vec[4:].astype(float)

            y = lasso_data[:n, 0].copy()
            y = (y - y.mean()) / y.std(ddof=1)
            x = lasso_data[:n, 1 : p + 1].copy()
            x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
            x_new = x[:5]

            en_so = so.reg.fit_elastic_net(
                x, y, lam=lam, alpha=l1_wt, fit_intercept=False, tol=1e-12, x_new=x_new
            )
            assert en_so["converged"]
            assert en_so["max_kkt_violation"] < 1e-8
            # R glmnet reference matches to <= 5e-4 (ddof=0 vs ddof=1 internal standardization)
            _assert_close(
                en_so["coefficients"],
                ref_params,
                rtol=5e-3,
                atol=5e-4,
                label=f"glmnet rslt_{idx}",
            )
            _assert_close(en_so["predicted"], x_new @ en_so["coefficients"], rtol=1e-13, atol=1e-13)

            if l1_wt == 0.0:
                # Exact machine-precision parity vs sklearn Ridge at scaled penalty lam * n
                rg_so = so.reg.fit_ridge(x, y, lam=lam * n, fit_intercept=False, x_new=x_new)
                rg_sk = Ridge(alpha=lam * n, fit_intercept=False).fit(x, y)
                _assert_close(rg_so["coefficients"], rg_sk.coef_, rtol=1e-12, atol=1e-12)
                _assert_close(rg_so["predicted"], rg_sk.predict(x_new), rtol=1e-12, atol=1e-12)
                _assert_close(en_so["coefficients"], rg_sk.coef_, rtol=1e-10, atol=1e-10)
            else:
                sk_en = ElasticNet(
                    alpha=lam, l1_ratio=l1_wt, fit_intercept=False, tol=1e-13, max_iter=50000
                ).fit(x, y)
                _assert_close(en_so["coefficients"], sk_en.coef_, rtol=1e-8, atol=1e-8)

        # Non-negative ElasticNet with intercept
        y0 = lasso_data[:100, 0]
        x0 = lasso_data[:100, 1:5]
        en_nn = so.reg.fit_elastic_net(
            x0, y0, lam=0.5, alpha=0.5, fit_intercept=True, non_negative=True
        )
        assert np.all(en_nn["coefficients"] >= -1e-12)

    def test_dietox_and_pastes_lmm_vs_live_r_nlme(self) -> None:
        dietox = pd.read_csv(_sm_root() / "regression/tests/results/dietox.csv")
        x_d = sm.add_constant(dietox["Time"].to_numpy(float))
        y_d = dietox["Weight"].to_numpy(float)
        z_d = np.ones((len(y_d), 1))
        _, g_d = np.unique(dietox["Pig"].to_numpy(), return_inverse=True)

        for reml, r_method in [(True, "REML"), (False, "ML")]:
            got = so.reg.fit_lmm(x_d, y_d, z_d, g_d, reml=reml)
            r_res = _run_r_json(
                f"""
                library(nlme)
                df <- data.frame(
                  Weight = {_r_vec(y_d)},
                  Time = {_r_vec(dietox["Time"].to_numpy(float))},
                  Pig = factor({_r_vec(g_d)})
                )
                fit <- lme(Weight ~ Time, random = ~ 1 | Pig, data = df, method = "{r_method}")
                vc <- as.numeric(VarCorr(fit)[, "Variance"])
                cat(sprintf('{{"beta": %s, "se": %s, "tau2": %s, "sigma2": %s, "ll": %s}}\\n',
                            to_json_vec(fixef(fit)),
                            to_json_vec(sqrt(diag(vcov(fit)))),
                            fmt_num(vc[1]), fmt_num(vc[2]), fmt_num(as.numeric(logLik(fit)))))
                """
            )
            _assert_close(got["beta"], r_res["beta"], rtol=1e-5, atol=1e-5, label=r_method)
            _assert_close(got["std_errors"], r_res["se"], rtol=1e-5, atol=1e-5, label=r_method)
            _assert_close(got["random_cov"][0, 0], r_res["tau2"], rtol=1e-4, atol=1e-4)
            _assert_close(got["sigma2"], r_res["sigma2"], rtol=1e-4, atol=1e-4)
            _assert_close(got["log_likelihood"], r_res["ll"], rtol=1e-5, atol=1e-5)

        # pastes.csv random-intercept LMM vs live R nlme::lme
        pastes = pd.read_csv(_sm_root() / "regression/tests/results/pastes.csv")
        y_p = pastes["strength"].to_numpy(float)
        x_p = np.ones((len(y_p), 1))
        _, g_p = np.unique(pastes["sample"].to_numpy(), return_inverse=True)
        got_p = so.reg.fit_lmm(x_p, y_p, x_p, g_p, reml=True)
        r_p = _run_r_json(
            f"""
            library(nlme)
            df <- data.frame(y = {_r_vec(y_p)}, grp = factor({_r_vec(g_p)}))
            fit <- lme(y ~ 1, random = ~ 1 | grp, data = df, method = "REML")
            vc <- as.numeric(VarCorr(fit)[, "Variance"])
            cat(sprintf('{{"beta": %s, "tau2": %s, "sigma2": %s}}\\n',
                        to_json_vec(fixef(fit)), fmt_num(vc[1]), fmt_num(vc[2])))
            """
        )
        _assert_close(got_p["beta"], r_p["beta"], rtol=1e-6, atol=1e-6)
        _assert_close(got_p["random_cov"][0, 0], r_p["tau2"], rtol=1e-4, atol=1e-4)
        _assert_close(got_p["sigma2"], r_p["sigma2"], rtol=1e-4, atol=1e-4)

    def test_ols_influence_diagnostics_vs_certified_r_csv_and_sm(self) -> None:
        d = sm.datasets.macrodata.load_pandas().data.copy()
        d["gs_l_realinv"] = 400.0 * np.log(d["realinv"]).diff()
        d["gs_l_realgdp"] = 400.0 * np.log(d["realgdp"]).diff()
        d["lint"] = d["realint"].shift(1)
        d = d.dropna()
        y = d["gs_l_realinv"].to_numpy(float)
        x = sm.add_constant(d[["gs_l_realgdp", "lint"]]).to_numpy(float)

        got = so.reg.ols_influence_diagnostics(x, y)
        infl_r = pd.read_csv(
            _sm_root() / "stats/tests/results/influence_measures_R.csv", index_col=0
        ).to_numpy(float)
        infl_sm = OLSInfluence(sm.OLS(y, x).fit())

        _assert_close(got["dfbetas"], infl_r[:, :3], rtol=1e-11, atol=1e-11)
        _assert_close(got["dffits"], infl_r[:, 3], rtol=1e-11, atol=1e-11)
        _assert_close(got["covratio"], infl_r[:, 4], rtol=1e-11, atol=1e-11)
        _assert_close(got["cooks_distance"], infl_r[:, 5], rtol=1e-11, atol=1e-11)
        _assert_close(got["hat_diag"], infl_r[:, 6], rtol=1e-12, atol=1e-12)
        _assert_close(
            got["internally_studentized_residuals"],
            infl_sm.resid_studentized_internal,
            rtol=1e-12,
            atol=1e-12,
        )
        _assert_close(
            got["studentized_residuals"],
            infl_sm.resid_studentized_external,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_anova_lm_nested_vs_statsmodels_and_live_r(self) -> None:
        d = sm.datasets.macrodata.load_pandas().data.copy()
        d["y"] = 400.0 * np.log(d["realinv"]).diff()
        d["x1"] = 400.0 * np.log(d["realgdp"]).diff()
        d["x2"] = d["realint"].shift(1)
        d = d.dropna()
        y = d["y"].to_numpy(float)
        x1 = np.ones((len(y), 1))
        x2 = sm.add_constant(d[["x1"]]).to_numpy(float)
        x3 = sm.add_constant(d[["x1", "x2"]]).to_numpy(float)

        got = so.reg.anova_lm_nested([x1, x2, x3], y)
        sm_tab = anova_lm(sm.OLS(y, x1).fit(), sm.OLS(y, x2).fit(), sm.OLS(y, x3).fit())
        r_res = _run_r_json(
            f"""
            df <- data.frame(y = {_r_vec(y)}, x1 = {_r_vec(d["x1"].to_numpy(float))},
                             x2 = {_r_vec(d["x2"].to_numpy(float))})
            a <- anova(lm(y ~ 1, df), lm(y ~ x1, df), lm(y ~ x1 + x2, df))
            cat(sprintf('{{"rss": %s, "f": %s, "p": %s}}\\n',
                        to_json_vec(a$RSS), to_json_vec(a$F), to_json_vec(a[["Pr(>F)"]])))
            """
        )
        for i in range(3):
            _assert_close(got["rows"][i]["ssr"], sm_tab["ssr"].iloc[i], rtol=1e-11, atol=1e-11)
            _assert_close(got["rows"][i]["ssr"], r_res["rss"][i], rtol=1e-11, atol=1e-11)
        for i in (1, 2):
            _assert_close(
                got["rows"][i]["f_statistic"], sm_tab["F"].iloc[i], rtol=1e-11, atol=1e-11
            )
            _assert_close(got["rows"][i]["f_statistic"], r_res["f"][i], rtol=1e-11, atol=1e-11)
            _assert_close(got["rows"][i]["p_value"], r_res["p"][i], rtol=1e-10, atol=1e-15)

    def test_ols_wls_gls_and_quantreg_multi_upgrades(self) -> None:
        rng = np.random.default_rng(3001)
        n = 120
        x = sm.add_constant(rng.normal(size=(n, 3)))
        y = x @ np.array([1.5, 2.2, -0.8, 0.4]) + rng.normal(0.0, 1.2, n)
        x_new = x[:6]
        r_w = np.array([[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        q_w = np.array([1.0, 0.5])

        # fit_ols x_new prediction intervals + wald_test
        ols_so = so.reg.fit_ols(x, y, x_new=x_new, pred_alpha=0.05, wald_r=r_w, wald_q=q_w)
        ols_sm = sm.OLS(y, x).fit()
        sf = ols_sm.get_prediction(x_new).summary_frame(alpha=0.05)
        wt_sm = ols_sm.wald_test((r_w, q_w), scalar=True)
        _assert_close(ols_so["predictions"]["mean"], sf["mean"].to_numpy(), rtol=1e-12)
        _assert_close(ols_so["predictions"]["se_mean"], sf["mean_se"].to_numpy(), rtol=1e-12)
        _assert_close(ols_so["predictions"]["ci_lower"], sf["mean_ci_lower"].to_numpy(), rtol=1e-12)
        _assert_close(ols_so["predictions"]["ci_upper"], sf["mean_ci_upper"].to_numpy(), rtol=1e-12)
        _assert_close(ols_so["predictions"]["pi_lower"], sf["obs_ci_lower"].to_numpy(), rtol=1e-12)
        _assert_close(ols_so["predictions"]["pi_upper"], sf["obs_ci_upper"].to_numpy(), rtol=1e-12)
        _assert_close(ols_so["wald_test"]["statistic"], float(wt_sm.fvalue), rtol=1e-12)
        _assert_close(ols_so["wald_test"]["p_value"], float(wt_sm.pvalue), rtol=1e-12)

        # fit_ols_formula x_new (DataFrame) + wald_test
        df = pd.DataFrame({"y": y, "x1": x[:, 1], "x2": x[:, 2], "x3": x[:, 3]})
        ols_f = so.reg.fit_ols_formula(
            "y ~ x1 + x2 + x3", df, x_new=df.iloc[:6], wald_r=r_w, wald_q=q_w
        )
        _assert_close(ols_f["predictions"]["mean"], ols_so["predictions"]["mean"], rtol=1e-12)
        _assert_close(ols_f["wald_test"]["statistic"], ols_so["wald_test"]["statistic"], rtol=1e-12)

        # fit_wls with vcov_kind='hc3', 'clustered', and x_new
        w = rng.uniform(0.5, 3.0, n)
        cl = np.repeat(np.arange(15), 8)
        wls_hc3 = so.reg.fit_wls(x, y, w, vcov_kind="hc3", x_new=x_new)
        sm_wls_hc3 = sm.WLS(y, x, weights=w).fit(cov_type="HC3")
        _assert_close(wls_hc3["coefficients"], sm_wls_hc3.params, rtol=1e-12)
        _assert_close(wls_hc3["std_errors"], sm_wls_hc3.bse, rtol=1e-12)
        _assert_close(wls_hc3["predictions"]["mean"], sm_wls_hc3.predict(x_new), rtol=1e-12)

        wls_cl = so.reg.fit_wls(
            x, y, w, vcov_kind="clustered", clusters=cl, small_sample_correction=True
        )
        sm_wls_cl = sm.WLS(y, x, weights=w).fit(
            cov_type="cluster", cov_kwds={"groups": cl, "use_correction": True}
        )
        _assert_close(wls_cl["std_errors"], sm_wls_cl.bse, rtol=1e-12)

        # fit_gls homoskedastic + x_new parity
        idx = np.arange(n)
        sigma = 0.4 ** np.abs(idx[:, None] - idx[None, :])
        gls_so = so.reg.fit_gls(x, y, sigma, x_new=x_new)
        gls_sm = sm.GLS(y, x, sigma=sigma).fit()
        _assert_close(gls_so["coefficients"], gls_sm.params, rtol=1e-12)
        _assert_close(gls_so["std_errors"], gls_sm.bse, rtol=1e-12)
        _assert_close(gls_so["predictions"]["mean"], gls_sm.predict(x_new), rtol=1e-12)

        # fit_quantreg (single-tau x_new) & fit_quantreg_multi across multiple quantiles + x_new
        qr_single = so.reg.fit_quantreg(x, y, tau=0.5, x_new=x_new)
        taus = [0.2, 0.5, 0.8]
        qr_list = so.reg.fit_quantreg_multi(x, y, taus, x_new=x_new)
        assert len(qr_list) == len(taus)
        _assert_close(qr_single["coefficients"], qr_list[1]["coefficients"], rtol=1e-13, atol=1e-13)
        _assert_close(qr_single["predicted"], qr_list[1]["predicted"], rtol=1e-13, atol=1e-13)
        for fit_q in qr_list:
            sm_q = QuantReg(y, x).fit(q=fit_q["tau"], p_tol=1e-12)
            _assert_close(fit_q["coefficients"], sm_q.params, rtol=1e-4, atol=1e-4)
            _assert_close(fit_q["predicted"], sm_q.predict(x_new), rtol=1e-4, atol=1e-4)

    def test_fit_gls_hc3_and_clustered_vcov_parity(self) -> None:
        rng = np.random.default_rng(3002)
        n = 60
        x = sm.add_constant(rng.normal(size=(n, 2)))
        y = x @ np.array([1.0, 2.0, -0.5]) + rng.normal(0.0, 1.0, n)
        w = rng.uniform(0.5, 4.0, n)
        sigma_diag = np.diag(1.0 / w)
        cl = np.repeat(np.arange(10), 6)

        gls_hc3 = so.reg.fit_gls(x, y, sigma_diag, vcov_kind="hc3")
        sm_gls_hc3 = sm.GLS(y, x, sigma=sigma_diag).fit(cov_type="HC3")
        _assert_close(gls_hc3["std_errors"], sm_gls_hc3.bse, rtol=1e-10, atol=1e-10)

        gls_cl = so.reg.fit_gls(
            x, y, sigma_diag, vcov_kind="clustered", clusters=cl, small_sample_correction=True
        )
        sm_gls_cl = sm.GLS(y, x, sigma=sigma_diag).fit(
            cov_type="cluster", cov_kwds={"groups": cl, "use_correction": True}
        )
        _assert_close(gls_cl["std_errors"], sm_gls_cl.bse, rtol=1e-10, atol=1e-10)

        # Also verify non-diagonal AR(1) Sigma HC3 & clustered parity vs statsmodels.GLS
        idx = np.arange(n)
        sigma_ar1 = 0.4 ** np.abs(idx[:, None] - idx[None, :])
        gls_ar_hc3 = so.reg.fit_gls(x, y, sigma_ar1, vcov_kind="hc3")
        sm_ar_hc3 = sm.GLS(y, x, sigma=sigma_ar1).fit(cov_type="HC3")
        _assert_close(gls_ar_hc3["std_errors"], sm_ar_hc3.bse, rtol=1e-10, atol=1e-10)

        gls_ar_cl = so.reg.fit_gls(
            x, y, sigma_ar1, vcov_kind="clustered", clusters=cl, small_sample_correction=True
        )
        sm_ar_cl = sm.GLS(y, x, sigma=sigma_ar1).fit(
            cov_type="cluster", cov_kwds={"groups": cl, "use_correction": True}
        )
        _assert_close(gls_ar_cl["std_errors"], sm_ar_cl.bse, rtol=1e-10, atol=1e-10)


# =============================================================================
# PART 4: CERTIFIED `genmod`, `discrete`, `miscmodels`, `othermod` FIXTURES
# =============================================================================


class TestRegGlmDiscreteBetaAndHurdleFixtures:
    """Stata/R GLM CSVs, penalized logit, BetaReg, Hurdle, Ordered, ships, & x_new/MEM."""

    def test_certified_stata_and_r_glm_fixtures(self) -> None:
        gm = _sm_root() / "genmod/tests/results"

        # 1. stata_cancer_glm.csv (Gamma-Log + compute_mem + x_new)
        cancer = pd.read_csv(gm / "stata_cancer_glm.csv")
        dum = pd.get_dummies(
            pd.Series(cancer["drug"], dtype="category"), drop_first=True, dtype=float
        )
        x_can = sm.add_constant(
            np.column_stack((cancer["age"].to_numpy(float), dum.to_numpy(float))), prepend=False
        )
        y_can = cancer["studytime"].to_numpy(float)
        so_can = so.reg.fit_glm(
            x_can, y_can, family="gamma", link="log", compute_mem=True, x_new=x_can[:5]
        )
        sm_can = sm.GLM(y_can, x_can, family=sm.families.Gamma(link=sm.families.links.Log())).fit()
        _assert_close(so_can["coefficients"], sm_can.params, rtol=1e-8, atol=1e-8)
        _assert_close(so_can["std_errors"], sm_can.bse, rtol=1e-8, atol=1e-8)
        _assert_close(so_can["predicted_mean"], sm_can.predict(x_can[:5]), rtol=1e-8, atol=1e-8)
        # Exact MEM for log link: dE[y|x_bar]/dx_j = exp(x_bar' beta) * beta_j
        x_bar = np.mean(x_can, axis=0)
        mem_ref = float(np.exp(x_bar @ sm_can.params)) * sm_can.params
        _assert_close(so_can["mem"]["effects"], mem_ref, rtol=1e-8, atol=1e-8)

        # 2. stata_lbw_glm.csv (Binomial-Logit + fit_glm_formula + x_new + compute_mem)
        lbw = pd.read_csv(gm / "stata_lbw_glm.csv")
        lbw_df = pd.DataFrame(
            {
                "low": lbw["low"].to_numpy(float),
                "age": lbw["age"].to_numpy(float),
                "lwt": lbw["lwt"].to_numpy(float),
                "race_black": (lbw["race"] == "black").astype(float),
                "race_other": (lbw["race"] == "other").astype(float),
                "smoke": lbw["smoke"].to_numpy(float),
                "ptl": lbw["ptl"].to_numpy(float),
                "ht": lbw["ht"].to_numpy(float),
                "ui": lbw["ui"].to_numpy(float),
            }
        )
        x_lbw = sm.add_constant(lbw_df.drop(columns=["low"]).to_numpy(float))
        y_lbw = lbw_df["low"].to_numpy(float)
        so_lbw = so.reg.fit_glm(
            x_lbw, y_lbw, family="binomial", link="logit", compute_mem=True, x_new=x_lbw[:5]
        )
        sm_lbw = sm.GLM(y_lbw, x_lbw, family=sm.families.Binomial()).fit()
        _assert_close(so_lbw["coefficients"], sm_lbw.params, rtol=1e-11, atol=1e-11)
        _assert_close(so_lbw["predicted_mean"], sm_lbw.predict(x_lbw[:5]), rtol=1e-11, atol=1e-11)
        so_lbw_f = so.reg.fit_glm_formula(
            "low ~ age + lwt + race_black + race_other + smoke + ptl + ht + ui",
            lbw_df,
            family="binomial",
            compute_mem=True,
            x_new=lbw_df.iloc[:5],
        )
        _assert_close(so_lbw_f["predicted_mean"], so_lbw["predicted_mean"], rtol=1e-11, atol=1e-11)

        # 3. stata_medpar1_glm.csv (InverseGaussian-Log)
        medpar = pd.read_csv(gm / "stata_medpar1_glm.csv")
        dum_m = pd.get_dummies(medpar["admitype"], drop_first=True, dtype=float)
        x_mp = sm.add_constant(
            np.column_stack((medpar["codes"].to_numpy(float), dum_m.to_numpy(float))),
            prepend=False,
        )
        y_mp = medpar["los"].to_numpy(float)
        so_mp = so.reg.fit_glm(x_mp, y_mp, family="inverse_gaussian", link="log")
        sm_mp = sm.GLM(
            y_mp, x_mp, family=sm.families.InverseGaussian(link=sm.families.links.Log())
        ).fit()
        _assert_close(so_mp["coefficients"], sm_mp.params, rtol=1e-8, atol=1e-8)
        _assert_close(so_mp["std_errors"], sm_mp.bse, rtol=1e-8, atol=1e-8)

        # 4. inv_gaussian.csv (5000 obs canonical inverse-squared link)
        ig = pd.read_csv(gm / "inv_gaussian.csv").to_numpy(float)
        y_ig = ig[:5000, 0]
        x_ig = sm.add_constant(ig[:5000, 1:], prepend=False)
        so_ig = so.reg.fit_glm(x_ig, y_ig, family="inverse_gaussian")
        sm_ig = sm.GLM(y_ig, x_ig, family=sm.families.InverseGaussian()).fit()
        _assert_close(so_ig["coefficients"], sm_ig.params, rtol=1e-11, atol=1e-11)
        _assert_close(so_ig["deviance"], sm_ig.deviance, rtol=1e-11, atol=1e-11)

        # 5. results_tweedie_aweights_nonrobust.csv (6366 obs x 4 residual types vs R)
        rrw = _load_py_module(gm / "res_R_var_weight.py", "sm_res_r_var_weight")
        ref_tw = rrw.results_tweedie_aweights_nonrobust
        tw_csv = pd.read_csv(gm / "results_tweedie_aweights_nonrobust.csv").to_numpy(float)
        fair = sm.datasets.fair.load_pandas()
        y_tw = fair.endog.to_numpy(float)
        x_tw = sm.add_constant(fair.exog[["age", "yrs_married"]].to_numpy(float))
        aw = np.ones(len(y_tw))
        aw[::5] = 5.0
        aw[::13] = 3.0
        so_tw = so.reg.fit_glm(
            x_tw, y_tw, family="tweedie", link="log", tweedie_power=1.55, prior_weights=aw
        )
        _assert_close(so_tw["coefficients"], ref_tw.params, rtol=1e-8, atol=1e-8)
        _assert_close(so_tw["std_errors"], ref_tw.bse, rtol=1e-8, atol=1e-8)
        _assert_close(so_tw["deviance"], ref_tw.deviance, rtol=1e-8, atol=1e-5)
        _assert_close(y_tw - so_tw["mu"], tw_csv[:, 0], rtol=1e-6, atol=1e-6)
        _assert_close(so_tw["pearson_residuals"], tw_csv[:, 1], rtol=1e-6, atol=1e-6)
        _assert_close(so_tw["deviance_residuals"], tw_csv[:, 2], rtol=1e-6, atol=1e-6)
        _assert_close(so_tw["working_residuals"], tw_csv[:, 3], rtol=1e-6, atol=1e-6)

    def test_fit_penalized_logit_on_enet_binomial_vs_sklearn_and_kkt(self) -> None:
        eb = np.loadtxt(_sm_root() / "genmod/tests/results/enet_binomial.csv", delimiter=",")
        y, x = eb[:, 0], eb[:, 1:]
        n = len(y)
        lam = 0.05

        for alpha in (0.0, 0.5, 1.0):
            got = so.reg.fit_penalized_logit(
                x, y, lam=lam, alpha=alpha, fit_intercept=True, tol=1e-11, max_iter=500, x_new=x[:6]
            )
            assert got["converged"]
            sk = LogisticRegression(
                l1_ratio=alpha, C=1.0 / (n * lam), solver="saga", max_iter=30000, tol=1e-12
            ).fit(x, y)
            _assert_close(got["coefficients"], sk.coef_[0], rtol=1e-9, atol=1e-9, label=str(alpha))
            _assert_close(got["intercept"], float(sk.intercept_[0]), rtol=1e-9, atol=1e-9)
            _assert_close(
                got["predicted_proba"], sk.predict_proba(x[:6])[:, 1], rtol=1e-9, atol=1e-9
            )

            # Direct KKT optimality verification: grad_nll + lam*(1-alpha)*b + lam*alpha*s = 0
            p_hat = expit(got["intercept"] + x @ got["coefficients"])
            grad_b = x.T @ (p_hat - y) / n + lam * (1.0 - alpha) * got["coefficients"]
            grad_0 = float(np.mean(p_hat - y))
            assert abs(grad_0) < 1e-8
            for bj, gj in zip(got["coefficients"], grad_b, strict=True):
                if abs(bj) > 1e-10:
                    assert abs(gj + lam * alpha * np.sign(bj)) < 1e-7
                else:
                    assert abs(gj) <= lam * alpha + 1e-7

    def test_fit_beta_reg_on_foodexpenditure_and_results_betareg(self) -> None:
        om = _sm_root() / "othermod/tests/results"
        fe = pd.read_csv(om / "foodexpenditure.csv")
        y_fe = (fe["food"] / fe["income"]).to_numpy(float)
        x_fe = sm.add_constant(fe[["income", "persons"]].to_numpy(float))

        # Certified R betareg estimates for logit link from statsmodels/othermod/tests/test_beta.py
        r_logit_beta = np.array([-0.62254806, -0.01229884, 0.11846210])
        r_logit_se = np.array([0.223853539, 0.003035585, 0.035340667])
        r_logit_phi = 35.60975

        for lk_so, lk_sm in [
            ("logit", sm.families.links.Logit()),
            ("probit", sm.families.links.Probit()),
            ("cloglog", sm.families.links.CLogLog()),
        ]:
            got = so.reg.fit_beta_reg(x_fe, y_fe, link=lk_so, x_new=x_fe[:5])
            sm_b = BetaModel(y_fe, x_fe, link=lk_sm).fit()
            assert got["converged"]
            _assert_close(got["coefficients"], sm_b.params[:-1], rtol=1e-4, atol=1e-4, label=lk_so)
            _assert_close(got["phi"], float(np.exp(sm_b.params[-1])), rtol=1e-4, atol=1e-3)
            _assert_close(got["log_likelihood"], sm_b.llf, rtol=1e-8, atol=1e-8)
            _assert_close(got["predicted_mean"], sm_b.predict(x_fe[:5]), rtol=1e-5, atol=1e-5)
            if lk_so == "logit":
                _assert_close(got["coefficients"], r_logit_beta, rtol=1e-4, atol=1e-4)
                _assert_close(got["std_errors"], r_logit_se, rtol=1e-3, atol=1e-3)
                _assert_close(got["phi"], r_logit_phi, rtol=1e-4, atol=1e-2)

        # Also exercise results_betareg.py + methylation-test.csv (constant-precision BetaModel)
        rb_mod = _load_py_module(om / "results_betareg.py", "sm_results_betareg")
        meth_df = pd.read_csv(om / "methylation-test.csv")
        y_m = np.asarray(rb_mod.results_meth.y, dtype=float)
        _assert_close(y_m, meth_df["methylation"].to_numpy(float), rtol=1e-12, atol=1e-12)
        cpg_dum = pd.get_dummies(meth_df["CpG"], drop_first=True, dtype=float)
        x_m = sm.add_constant(
            np.column_stack(((meth_df["gender"] == "M").astype(float), cpg_dum.to_numpy(float)))
        )
        got_m = so.reg.fit_beta_reg(x_m, y_m, link="logit", x_new=x_m[:4])
        sm_m = BetaModel(y_m, x_m, link=sm.families.links.Logit()).fit()
        _assert_close(got_m["coefficients"], sm_m.params[:-1], rtol=1e-4, atol=1e-4)
        _assert_close(got_m["phi"], float(np.exp(sm_m.params[-1])), rtol=1e-4, atol=1e-2)
        _assert_close(got_m["predicted_mean"], sm_m.predict(x_m[:4]), rtol=1e-5, atol=1e-5)

    def test_fit_hurdle_poisson_vs_exact_two_part_mle(self) -> None:
        rng = np.random.default_rng(4001)
        n = 300
        x = sm.add_constant(rng.normal(size=(n, 2)))
        is_pos = rng.uniform(size=n) < expit(x @ np.array([0.4, 0.8, -0.5]))
        mu_true = np.exp(x @ np.array([0.5, 0.6, -0.3]))
        y = np.zeros(n)
        for i in range(n):
            if is_pos[i]:
                v = 0
                while v == 0:
                    v = int(rng.poisson(mu_true[i]))
                y[i] = float(v)

        got = so.reg.fit_hurdle(x, y, kind="poisson", x_new=x[:5])
        assert got["converged"]
        assert got["kind"] == "poisson"

        logit_pos = sm.Logit((y > 0).astype(float), x).fit(disp=False)
        x_pos, y_pos = x[y > 0], y[y > 0]

        def _neg_ztp(beta: np.ndarray) -> float:
            eta = x_pos @ beta
            mu = np.exp(eta)
            return float(-np.sum(y_pos * eta - mu - gammaln(y_pos + 1.0) - np.log(-np.expm1(-mu))))

        opt = sp_opt.minimize(_neg_ztp, np.zeros(3), method="BFGS", options={"gtol": 1e-12})
        _assert_close(got["zero_stage"]["coefficients"], logit_pos.params, rtol=1e-11, atol=1e-11)
        _assert_close(got["count_coefs"], opt.x, rtol=1e-6, atol=1e-6)
        _assert_close(got["log_likelihood"], logit_pos.llf - opt.fun, rtol=1e-10, atol=1e-10)
        p_new = expit(x[:5] @ logit_pos.params)
        mu_new = np.exp(x[:5] @ opt.x)
        _assert_close(got["predicted_mean"], p_new * mu_new / (-np.expm1(-mu_new)), rtol=1e-6)

    def test_fit_hurdle_negbin_vs_exact_two_part_mle(self) -> None:
        rng = np.random.default_rng(4002)
        n = 300
        x = sm.add_constant(rng.normal(size=(n, 2)))
        is_pos = rng.uniform(size=n) < expit(x @ np.array([0.4, 0.8, -0.5]))
        mu_true = np.exp(x @ np.array([0.5, 0.6, -0.3]))
        alpha_true = 0.6
        r_true = 1.0 / alpha_true
        y = np.zeros(n)
        for i in range(n):
            if is_pos[i]:
                v = 0
                while v == 0:
                    v = int(rng.negative_binomial(r_true, r_true / (r_true + mu_true[i])))
                y[i] = float(v)

        got = so.reg.fit_hurdle(x, y, kind="negbin", x_new=x[:5])
        assert got["converged"]
        assert got["log_likelihood"] < 0.0

        x_pos, y_pos = x[y > 0], y[y > 0]

        def _neg_ztnb(theta: np.ndarray) -> float:
            beta, log_a = theta[:3], theta[3]
            r = float(np.exp(-log_a))
            mu = np.exp(np.clip(x_pos @ beta, -25.0, 25.0))
            ll_nb = (
                gammaln(y_pos + r)
                - gammaln(r)
                - gammaln(y_pos + 1.0)
                - r * np.log1p(mu / r)
                + y_pos * np.log(mu / (r + mu))
            )
            log_p0 = -r * np.log1p(mu / r)
            return float(-np.sum(ll_nb - np.log(-np.expm1(log_p0))))

        opt = sp_opt.minimize(
            _neg_ztnb,
            np.array([0.5, 0.6, -0.3, np.log(0.6)]),
            method="BFGS",
            options={"gtol": 1e-10},
        )
        _assert_close(got["count_coefs"], opt.x[:3], rtol=1e-4, atol=1e-4)
        _assert_close(got["alpha"], float(np.exp(opt.x[3])), rtol=1e-3, atol=1e-3)

    def test_ologit_ucla_vs_statsmodels_and_live_r_polr(self) -> None:
        ol = pd.read_csv(_sm_root() / "miscmodels/tests/results/ologit_ucla.csv")
        y = ol["apply"].map({"unlikely": 0, "somewhat likely": 1, "very likely": 2}).to_numpy(int)
        x = ol[["pared", "public", "gpa"]].to_numpy(float)
        x_new = x[:6]

        for lk, r_meth in [("logit", "logistic"), ("probit", "probit")]:
            got = so.reg.fit_ordered(x, y, link=lk, x_new=x_new)
            sm_o = OrderedModel(y, x, distr=lk).fit(method="bfgs", disp=False)
            sm_cuts = sm_o.model.transform_threshold_params(sm_o.params[3:])[1:-1]
            _assert_close(got["coefficients"], sm_o.params[:3], rtol=1e-3, atol=1e-3, label=lk)
            _assert_close(got["cutpoints"], sm_cuts, rtol=1e-3, atol=1e-3, label=lk)
            _assert_close(got["predicted_proba"], sm_o.predict(x_new), rtol=1e-3, atol=1e-3)

            r_res = _run_r_json(
                f"""
                library(MASS)
                df <- data.frame(
                  y = ordered({_r_vec(y)}),
                  pared = {_r_vec(x[:, 0])},
                  public = {_r_vec(x[:, 1])},
                  gpa = {_r_vec(x[:, 2])}
                )
                fit <- polr(y ~ pared + public + gpa, data = df, method = "{r_meth}")
                cat(sprintf('{{"coef": %s, "zeta": %s, "ll": %s}}\\n',
                            to_json_vec(coef(fit)), to_json_vec(fit$zeta),
                            fmt_num(as.numeric(logLik(fit)))))
                """
            )
            _assert_close(got["coefficients"], r_res["coef"], rtol=5e-4, atol=5e-4, label=f"R {lk}")
            _assert_close(got["cutpoints"], r_res["zeta"], rtol=5e-4, atol=5e-4, label=f"R {lk}")
            _assert_close(got["log_likelihood"], r_res["ll"], rtol=1e-7, atol=1e-7)

    def test_ships_and_x_new_mem_upgrades_across_discrete_gee_rlm_mm(self) -> None:
        # 1. Certified ships.csv clustered Poisson GLM with exposure offset + x_new + offset_new
        ships = pd.read_csv(_sm_root() / "discrete/tests/results/ships.csv").dropna()
        y_sh = ships["accident"].to_numpy(float)
        x_sh = sm.add_constant(ships[["yr_con", "op_75_79"]].to_numpy(float), prepend=False)
        g_sh = ships["ship"].to_numpy(int)
        off_sh = np.log(ships["service"].to_numpy(float))
        so_sh = so.reg.fit_glm(
            x_sh,
            y_sh,
            family="poisson",
            link="log",
            offset=off_sh,
            vcov_kind="clustered",
            clusters=g_sh,
            x_new=x_sh[:5],
            offset_new=off_sh[:5],
        )
        sm_sh = sm.GLM(y_sh, x_sh, family=sm.families.Poisson(), offset=off_sh).fit(
            cov_type="cluster", cov_kwds={"groups": g_sh, "use_correction": True}
        )
        _assert_close(so_sh["coefficients"], sm_sh.params, rtol=1e-11, atol=1e-11)
        _assert_close(so_sh["std_errors"], sm_sh.bse, rtol=1e-11, atol=1e-11)
        _assert_close(
            so_sh["predicted_mean"],
            sm_sh.predict(x_sh[:5], offset=off_sh[:5]),
            rtol=1e-11,
            atol=1e-11,
        )

        # 2. x_new / compute_mem across logit, probit, mnlogit, negbin, zip, zinb, tobit, gee, rlm, mm
        rng = np.random.default_rng(4003)
        n = 220
        x = sm.add_constant(rng.normal(size=(n, 2)))
        x_new = x[:5]
        cl = np.repeat(np.arange(22), 10)

        y_bin = (rng.uniform(size=n) < expit(x @ np.array([-0.2, 1.1, -0.7]))).astype(float)
        lg_so = so.reg.fit_logit(x, y_bin, compute_mem=True, x_new=x_new)
        lg_sm = sm.Logit(y_bin, x).fit(disp=False)
        _assert_close(lg_so["mem"]["effects"][1:], lg_sm.get_margeff(at="mean").margeff, rtol=1e-11)
        _assert_close(lg_so["predicted_proba"], lg_sm.predict(x_new), rtol=1e-12)

        pr_so = so.reg.fit_probit(x, y_bin, compute_mem=True, x_new=x_new)
        pr_sm = sm.Probit(y_bin, x).fit(disp=False)
        _assert_close(pr_so["mem"]["effects"][1:], pr_sm.get_margeff(at="mean").margeff, rtol=1e-10)
        _assert_close(pr_so["predicted_proba"], pr_sm.predict(x_new), rtol=1e-10)

        logits = np.column_stack(
            [np.zeros(n), x @ np.array([0.2, 0.9, -0.4]), x @ np.array([-0.3, -0.6, 0.8])]
        )
        probs3 = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        y_mn = np.array([rng.choice(3, p=p) for p in probs3])
        mn_so = so.reg.fit_mnlogit(x, y_mn, x_new=x_new)
        mn_sm = MNLogit(y_mn, x).fit(disp=False)
        _assert_close(mn_so["predicted_proba"], mn_sm.predict(x_new), rtol=1e-8, atol=1e-8)

        mu_cnt = np.exp(x @ np.array([0.5, 0.4, -0.3]))
        y_nb = rng.negative_binomial(2.0, 2.0 / (2.0 + mu_cnt)).astype(float)
        nb_so = so.reg.fit_negbin(x, y_nb, x_new=x_new)
        nb_sm = NegativeBinomial(y_nb, x).fit(disp=False)
        _assert_close(nb_so["predicted_mean"], nb_sm.predict(x_new), rtol=1e-3, atol=1e-3)

        zi_mask = rng.uniform(size=n) < 0.25
        y_zip = np.where(zi_mask, 0.0, rng.poisson(mu_cnt).astype(float))
        zip_so = so.reg.fit_zip(x, y_zip, x_new=x_new)
        zip_sm = ZeroInflatedPoisson(y_zip, x, exog_infl=x).fit(
            method="bfgs", maxiter=500, disp=False
        )
        _assert_close(
            zip_so["predicted_mean"], zip_sm.predict(x_new, exog_infl=x_new), rtol=1e-3, atol=1e-3
        )

        y_zinb = np.where(zi_mask, 0.0, y_nb)
        zinb_so = so.reg.fit_zinb(x, y_zinb, x_new=x_new)
        zinb_sm = ZeroInflatedNegativeBinomialP(y_zinb, x, exog_infl=x).fit(
            method="bfgs", maxiter=500, disp=False
        )
        _assert_close(
            zinb_so["predicted_mean"],
            zinb_sm.predict(x_new, exog_infl=x_new),
            rtol=1e-3,
            atol=1e-3,
        )

        y_lin = x @ np.array([1.0, 1.5, -0.8]) + rng.normal(0.0, 1.0, n)
        y_tob = np.maximum(0.0, y_lin)
        tob_so = so.reg.fit_tobit(x, y_tob, lower_bound=0.0, x_new=x_new)
        _assert_close(tob_so["predicted_latent"], x_new @ tob_so["coefficients"], rtol=1e-13)

        gee_so = so.reg.fit_gee(
            x, y_lin, cl, family="gaussian", corr_kind="exchangeable", tol=1e-12, x_new=x_new
        )
        gee_sm = sm.GEE(
            y_lin, x, groups=cl, family=sm.families.Gaussian(), cov_struct=Exchangeable()
        ).fit()
        _assert_close(gee_so["predicted_mean"], gee_sm.predict(x_new), rtol=1e-9, atol=1e-9)

        rlm_so = so.reg.fit_rlm(x, y_lin, norm="huber", x_new=x_new)
        rlm_sm = sm.RLM(y_lin, x, M=HuberT()).fit()
        _assert_close(rlm_so["predicted"], rlm_sm.predict(x_new), rtol=1e-7, atol=1e-7)

        mm_so = so.reg.fit_mm(x, y_lin, x_new=x_new)
        _assert_close(mm_so["predicted"], x_new @ mm_so["coefficients"], rtol=1e-13)


# =============================================================================
# PART 5: NONPARAMETRIC, GAM, DIAGNOSTICS & LIVE R `MASS` PARITY
# =============================================================================


class TestRegNonparametricGamDiagnosticsAndMass:
    """KernelReg, LOWESS, GAM (`mgcv`), Chow/GQ/LRT/Delta/Sandwich, and R `MASS` scripts."""

    def test_fit_kernel_reg_vs_statsmodels_and_stata_csv(self) -> None:
        kr_df = pd.read_csv(
            _sm_root() / "nonparametric/tests/results/results_kernel_regression.csv"
        )
        raw_x = kr_df["service"].to_numpy(float)
        pos = raw_x >= 0
        x = np.log(raw_x[pos])
        y = kr_df["accident"].to_numpy(float)[pos]
        xg = np.linspace(x.min(), x.max(), 40)

        # Exact parity vs statsmodels KernelReg (Gaussian local_linear & nadaraya_watson)
        bw = 1.0
        ll_so = so.reg.fit_kernel_reg(
            x, y, x_eval=xg, kind="local_linear", kernel="gaussian", bandwidth=bw
        )
        ll_sm = KernelReg(y, x, var_type="c", reg_type="ll", bw=[bw]).fit(xg)[0]
        _assert_close(ll_so["predicted"], ll_sm, rtol=1e-11, atol=1e-11)

        nw_so = so.reg.fit_kernel_reg(
            x, y, x_eval=xg, kind="nadaraya_watson", kernel="gaussian", bandwidth=bw
        )
        nw_sm = KernelReg(y, x, var_type="c", reg_type="lc", bw=[bw]).fit(xg)[0]
        _assert_close(nw_so["predicted"], nw_sm, rtol=1e-11, atol=1e-11)

        # Exact parity vs certified Stata CSV (`s_gau`, `s_epa` at h=1.0)
        _assert_close(nw_so["predicted"], kr_df["s_gau"].to_numpy(float), rtol=1e-5, atol=1e-5)
        epa_so = so.reg.fit_kernel_reg(
            x, y, x_eval=xg, kind="nadaraya_watson", kernel="epanechnikov", bandwidth=1.0
        )
        _assert_close(epa_so["predicted"], kr_df["s_epan2"].to_numpy(float), rtol=1e-5, atol=1e-5)

        # LOO-CV automatic bandwidth selection for epanechnikov & tricube kernels
        for kern in ("epanechnikov", "tricube"):
            cv_fit = so.reg.fit_kernel_reg(x, y, x_eval=xg, kind="local_linear", kernel=kern)
            assert cv_fit["bandwidth"] > 0.0
            assert np.isfinite(cv_fit["loocv_mse"])
            assert cv_fit["predicted"].shape == xg.shape

    def test_lowess_exact_integer_span_vs_certified_fixtures(self) -> None:
        ls = pd.read_csv(_sm_root() / "nonparametric/tests/results/test_lowess_simple.csv")
        x_s, y_s = ls["x"].to_numpy(float), ls["y"].to_numpy(float)
        # Span = 13 (exact integer fraction 13/20) matches certified R/statsmodels fixture to 1e-13
        lo_s = so.reg.lowess(x_s, y_s, frac=13.0 / len(x_s), iters=3, degree=1)
        _assert_close(lo_s["fitted"], ls["out"].to_numpy(float), rtol=1e-12, atol=1e-12)

        ld = pd.read_csv(_sm_root() / "nonparametric/tests/results/test_lowess_delta.csv")
        x_d, y_d = ld["x"].to_numpy(float), ld["y"].to_numpy(float)
        # Span = 13 (exact integer fraction 13/133) matches certified R lowess(delta=0) to 1e-11
        lo_d = so.reg.lowess(x_d, y_d, frac=13.0 / len(x_d), iters=3, degree=1)
        _assert_close(lo_d["fitted"], ld["out_0"].to_numpy(float), rtol=1e-10, atol=1e-10)

        # Exact-integer span cross-check against statsmodels at frac=14/n
        sm_14 = sm_lowess(y_d, x_d, frac=14.0 / len(x_d), it=3, delta=0.0, return_sorted=False)
        lo_14 = so.reg.lowess(x_d, y_d, frac=14.0 / len(x_d), iters=3, degree=1)
        _assert_close(lo_14["fitted"], sm_14, rtol=1e-11, atol=1e-11)

    def test_lowess_non_integer_frac_matches_r_and_statsmodels(self) -> None:
        ls = pd.read_csv(_sm_root() / "nonparametric/tests/results/test_lowess_simple.csv")
        lo_s = so.reg.lowess(
            ls["x"].to_numpy(float), ls["y"].to_numpy(float), frac=2.0 / 3.0, iters=3, degree=1
        )
        _assert_close(lo_s["fitted"], ls["out"].to_numpy(float), rtol=1e-10, atol=1e-10)

        ld = pd.read_csv(_sm_root() / "nonparametric/tests/results/test_lowess_delta.csv")
        lo_d = so.reg.lowess(
            ld["x"].to_numpy(float), ld["y"].to_numpy(float), frac=0.1, iters=3, degree=1
        )
        _assert_close(lo_d["fitted"], ld["out_0"].to_numpy(float), rtol=1e-10, atol=1e-10)

    def test_gam_motorcycle_autos_and_logit_mgcv_vs_live_r(self) -> None:
        gm = _sm_root() / "gam/tests/results"

        # 1. motorcycle.csv (Gaussian GAM + x_new vs live R mgcv::gam)
        mc = pd.read_csv(gm / "motorcycle.csv")
        t_mc, y_mc = mc["times"].to_numpy(float), mc["accel"].to_numpy(float)
        gam_mc = so.reg.fit_gam([t_mc], y_mc, family="gaussian", n_basis=14, x_new=[t_mc[:8]])
        assert gam_mc["converged"]
        _assert_close(gam_mc["predicted"], gam_mc["fitted"][:8], rtol=1e-12, atol=1e-12)

        r_mc = _run_r_json(
            f"""
            library(mgcv)
            df <- data.frame(times = {_r_vec(t_mc)}, accel = {_r_vec(y_mc)})
            fit <- gam(accel ~ s(times, bs = "ps", k = 14), data = df, method = "GCV.Cp")
            cat(sprintf('{{"fitted": %s, "edf": %s}}\\n',
                        to_json_vec(fitted(fit)), fmt_num(sum(fit$edf))))
            """
        )
        r_fit_mc = np.asarray(r_mc["fitted"], dtype=float)
        assert float(np.corrcoef(gam_mc["fitted"], r_fit_mc)[0, 1]) > 0.995
        assert 5.0 < gam_mc["edf_total"] < 15.0

        # 2. autos.csv (2-smooth Gaussian GAM + x_new vs live R mgcv::gam)
        autos = pd.read_csv(gm / "autos.csv").dropna(subset=["city_mpg", "weight", "hp"])
        x1 = autos["weight"].to_numpy(float)
        x2 = autos["hp"].to_numpy(float)
        y_a = autos["city_mpg"].to_numpy(float)
        gam_a = so.reg.fit_gam([x1, x2], y_a, family="gaussian", n_basis=9, x_new=[x1[:6], x2[:6]])
        assert gam_a["converged"]
        _assert_close(gam_a["predicted"], gam_a["fitted"][:6], rtol=1e-12, atol=1e-12)

        r_au = _run_r_json(
            f"""
            library(mgcv)
            df <- data.frame(y = {_r_vec(y_a)}, x1 = {_r_vec(x1)}, x2 = {_r_vec(x2)})
            fit <- gam(y ~ s(x1, bs = "ps", k = 9) + s(x2, bs = "ps", k = 9),
                       data = df, method = "GCV.Cp")
            cat(sprintf('{{"fitted": %s}}\\n', to_json_vec(fitted(fit))))
            """
        )
        assert float(np.corrcoef(gam_a["fitted"], np.asarray(r_au["fitted"]))[0, 1]) > 0.99

        # 3. logit_gam_mgcv.csv (Binomial-Logit GAM + x_new vs certified mgcv y_est linear predictor)
        lg = pd.read_csv(gm / "logit_gam_mgcv.csv")
        x_lg, y_lg = lg["x"].to_numpy(float), lg["y"].to_numpy(float)
        gam_lg = so.reg.fit_gam(
            [x_lg], y_lg, family="binomial", link="logit", n_basis=12, x_new=[x_lg[:6]]
        )
        assert gam_lg["converged"]
        _assert_close(gam_lg["predicted"], gam_lg["fitted"][:6], rtol=1e-12, atol=1e-12)
        p_mgcv = expit(lg["y_est"].to_numpy(float))
        assert float(np.corrcoef(gam_lg["fitted"], p_mgcv)[0, 1]) > 0.985

    def test_chow_goldfeld_quandt_lrt_delta_method_and_sandwich_vcov(self) -> None:
        rng = np.random.default_rng(5001)
        n, p = 100, 3
        x = sm.add_constant(rng.normal(size=(n, p - 1)))
        y = x @ np.array([1.0, 2.0, -1.0]) + rng.normal(0.0, 0.5, n)
        y[50:] += 2.5 * x[50:, 1]

        # Chow test exact pooled-vs-split F formula
        ch = so.reg.chow_test(x, y, split_idx=50)
        rss_p = float(sm.OLS(y, x).fit().ssr)
        rss_1 = float(sm.OLS(y[:50], x[:50]).fit().ssr)
        rss_2 = float(sm.OLS(y[50:], x[50:]).fit().ssr)
        f_chow = ((rss_p - (rss_1 + rss_2)) / p) / ((rss_1 + rss_2) / (n - 2 * p))
        p_chow = float(sp_stats.f.sf(f_chow, p, n - 2 * p))
        _assert_close(ch["statistic"], f_chow, rtol=1e-12, atol=1e-12)
        _assert_close(ch["p_value"], p_chow, rtol=1e-12, atol=1e-12)

        # Goldfeld-Quandt vs statsmodels het_goldfeldquandt
        y_het = x @ np.array([1.0, 2.0, -1.0]) + rng.normal(0.0, np.linspace(0.5, 2.5, n))
        gq_so = so.reg.goldfeld_quandt_test(x, y_het, split_frac=0.5)
        gq_sm = sm_diag.het_goldfeldquandt(
            y_het, x, split=0.5, alternative="increasing", result_object=True
        )
        _assert_close(gq_so["statistic"], gq_sm.fval, rtol=1e-12, atol=1e-12)
        _assert_close(gq_so["p_value"], gq_sm.pval, rtol=1e-12, atol=1e-12)

        # Likelihood ratio test
        lrt = so.reg.likelihood_ratio_test(-120.0, -131.5, 4.0)
        _assert_close(lrt["statistic"], 23.0, rtol=1e-14, atol=1e-14)
        _assert_close(lrt["p_value"], float(sp_stats.chi2.sf(23.0, 4.0)), rtol=1e-13, atol=1e-13)

        # Delta method: both callable and direct Jacobian forms
        params = np.array([2.0, 3.0, -1.0])
        vcov = np.array([[0.04, 0.01, -0.005], [0.01, 0.09, 0.02], [-0.005, 0.02, 0.05]])
        j_mat = np.array([[1.0 / 3.0, -2.0 / 9.0, 0.0], [3.0, 2.0, 2.0 * (-1.0)]])
        g_vals = np.array([2.0 / 3.0, 6.0 + 1.0])
        v_ref = j_mat @ vcov @ j_mat.T
        se_ref = np.sqrt(np.diag(v_ref))

        dm_cb = so.reg.delta_method(
            params,
            vcov,
            lambda b: np.array([b[0] / b[1], b[0] * b[1] + b[2] ** 2]),
            lambda b: np.array([[1.0 / b[1], -b[0] / b[1] ** 2, 0.0], [b[1], b[0], 2.0 * b[2]]]),
            alpha=0.05,
        )
        dm_arr = so.reg.delta_method(g_vals, vcov, j_mat, alpha=0.05)
        for dm in (dm_cb, dm_arr):
            _assert_close(dm["estimates"], g_vals, rtol=1e-13, atol=1e-13)
            _assert_close(dm["vcov"], v_ref, rtol=1e-13, atol=1e-13)
            _assert_close(dm["std_errors"], se_ref, rtol=1e-13, atol=1e-13)
            _assert_close(dm["z_values"], g_vals / se_ref, rtol=1e-13, atol=1e-13)

        # compute_sandwich_vcov across HC0..HC4, HAC, and clustered
        ols_sm = sm.OLS(y_het, x).fit()
        resid = ols_sm.resid
        for kind, sm_fn in [
            ("hc0", sm_sw.cov_hc0),
            ("hc1", sm_sw.cov_hc1),
            ("hc2", sm_sw.cov_hc2),
            ("hc3", sm_sw.cov_hc3),
        ]:
            _assert_close(
                so.reg.compute_sandwich_vcov(x, resid, vcov_kind=kind),
                sm_fn(ols_sm),
                rtol=1e-12,
                atol=1e-12,
                label=kind,
            )
        # Exact Cribari-Neto HC4
        h = np.diag(x @ np.linalg.inv(x.T @ x) @ x.T)
        d4 = np.minimum(4.0, n * h / p)
        bread = np.linalg.inv(x.T @ x)
        xs = x * (resid / (1.0 - h) ** (0.5 * d4))[:, None]
        _assert_close(
            so.reg.compute_sandwich_vcov(x, resid, vcov_kind="hc4"),
            bread @ (xs.T @ xs) @ bread,
            rtol=1e-12,
            atol=1e-12,
        )
        _assert_close(
            so.reg.compute_sandwich_vcov(x, resid, vcov_kind="hac", hac_lags=3),
            sm_sw.cov_hac_simple(ols_sm, nlags=3, use_correction=False),
            rtol=1e-12,
            atol=1e-12,
        )
        cl = np.repeat(np.arange(10), 10)
        _assert_close(
            so.reg.compute_sandwich_vcov(
                x, resid, vcov_kind="clustered", clusters=cl, small_sample_correction=True
            ),
            sm_sw.cov_cluster(ols_sm, cl, use_correction=True),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_live_r_mass_classic_datasets_parity(self) -> None:
        """Venables & Ripley `MASS` datasets: hills, quine, housing, cpus, bacteria."""
        r_data = _run_r_json(
            """
            library(MASS)
            # 1. MASS::hills (OLS + Huber RLM)
            m_hills <- lm(time ~ dist + climb, data = hills)
            r_hills <- rlm(time ~ dist + climb, data = hills, psi = psi.huber, maxit = 100)
            # 2. MASS::quine (NB2 glm.nb)
            x_q <- model.matrix(~ Eth + Sex + Age + Lrn, data = quine)
            nb_q <- glm.nb(Days ~ Eth + Sex + Age + Lrn, data = quine)
            # 3. MASS::housing (Ordered Logit polr, expanded by Freq)
            h_idx <- rep(seq_len(nrow(housing)), housing$Freq)
            h_exp <- housing[h_idx, ]
            x_h <- model.matrix(~ Infl + Type + Cont, data = h_exp)[, -1]
            y_h <- as.integer(h_exp$Sat) - 1L
            p_h <- polr(Sat ~ Infl + Type + Cont, data = h_exp, method = "logistic")
            # 4. MASS::cpus (log-perf OLS with intercept so R computes centered R^2)
            m_c <- lm(log(perf) ~ syct + mmin + mmax + cach + chmin + chmax, data = cpus)
            x_c <- model.matrix(m_c)
            y_c <- log(cpus$perf)
            # 5. MASS::bacteria (Binomial GLM)
            x_b <- model.matrix(~ trt + week, data = bacteria)
            y_b <- as.numeric(bacteria$y == "y")
            g_b <- glm(y_b ~ x_b - 1, family = binomial)

            cat(sprintf(
              '{
                "hills_x": %s, "hills_y": %s, "hills_ols": %s, "hills_rlm": %s,
                "quine_x": %s, "quine_y": %s, "quine_coef": %s, "quine_alpha": %s,
                "housing_x": %s, "housing_y": %s, "housing_coef": %s, "housing_zeta": %s,
                "cpus_x": %s, "cpus_y": %s, "cpus_coef": %s, "cpus_r2": %s,
                "bact_x": %s, "bact_y": %s, "bact_coef": %s
              }\\n',
              to_json_mat(model.matrix(m_hills)), to_json_vec(hills$time),
              to_json_vec(coef(m_hills)), to_json_vec(coef(r_hills)),
              to_json_mat(x_q), to_json_vec(quine$Days),
              to_json_vec(coef(nb_q)), fmt_num(1.0 / nb_q$theta),
              to_json_mat(x_h), to_json_vec(y_h),
              to_json_vec(coef(p_h)), to_json_vec(p_h$zeta),
              to_json_mat(x_c), to_json_vec(y_c),
              to_json_vec(coef(m_c)), fmt_num(summary(m_c)$r.squared),
              to_json_mat(x_b), to_json_vec(y_b), to_json_vec(coef(g_b))
            ))
            """
        )

        # 1. MASS::hills -> OLS & Huber RLM
        x_hills = np.asarray(r_data["hills_x"], dtype=float)
        y_hills = np.asarray(r_data["hills_y"], dtype=float)
        ols_hills = so.reg.fit_ols(x_hills, y_hills)
        rlm_hills = so.reg.fit_rlm(x_hills, y_hills, norm="huber", scale_estimator="mad")
        _assert_close(ols_hills["coefficients"], r_data["hills_ols"], rtol=1e-11, atol=1e-11)
        _assert_close(rlm_hills["coefficients"], r_data["hills_rlm"], rtol=1e-4, atol=1e-4)

        # 2. MASS::quine -> NB2 Negative Binomial MLE
        x_q = np.asarray(r_data["quine_x"], dtype=float)
        y_q = np.asarray(r_data["quine_y"], dtype=float)
        nb_q = so.reg.fit_negbin(x_q, y_q)
        _assert_close(nb_q["coefficients"], r_data["quine_coef"], rtol=1e-4, atol=1e-4)
        _assert_close(nb_q["alpha"], r_data["quine_alpha"], rtol=1e-3, atol=1e-3)

        # 3. MASS::housing -> Ordered Logit (`polr`)
        x_h = np.asarray(r_data["housing_x"], dtype=float)
        y_h = np.asarray(r_data["housing_y"], dtype=int)
        ord_h = so.reg.fit_ordered(x_h, y_h, link="logit")
        _assert_close(ord_h["coefficients"], r_data["housing_coef"], rtol=1e-4, atol=1e-4)
        _assert_close(ord_h["cutpoints"], r_data["housing_zeta"], rtol=1e-4, atol=1e-4)

        # 4. MASS::cpus -> OLS
        x_c = np.asarray(r_data["cpus_x"], dtype=float)
        y_c = np.asarray(r_data["cpus_y"], dtype=float)
        ols_c = so.reg.fit_ols(x_c, y_c)
        _assert_close(ols_c["coefficients"], r_data["cpus_coef"], rtol=1e-10, atol=1e-10)
        _assert_close(ols_c["r_squared"], r_data["cpus_r2"], rtol=1e-11, atol=1e-11)

        # 5. MASS::bacteria -> Binomial Logistic GLM
        x_b = np.asarray(r_data["bact_x"], dtype=float)
        y_b = np.asarray(r_data["bact_y"], dtype=float)
        glm_b = so.reg.fit_glm(x_b, y_b, family="binomial", link="logit")
        _assert_close(glm_b["coefficients"], r_data["bact_coef"], rtol=1e-8, atol=1e-8)
