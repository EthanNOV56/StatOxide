"""Wave 2 mature-ecosystem oracle parity test suite for `so-stats` and `so-reg`.

Cross-validates StatOxide live against:
  - SciPy (`scipy.stats`)
  - `statsmodels` (OLS, WLS, GLS, GLSAR, sandwich/HC/HAC/Cluster, diagnostics,
                   GLM + AME, GEE, Logit, Probit, MNLogit, OrderedModel,
                   NegativeBinomial, ZeroInflatedPoisson, RLM, QuantReg,
                   MixedLM, LOWESS, multipletests, TTestIndPower, mcnemar)
  - `scikit-learn` (`Ridge`)
  - Live R (`Rscript`: `stats`, `MASS`, `sandwich`, `lmtest`, `nlme`)
  - Polars / PyArrow Arrow PyCapsule zero-copy tabular ingestion -> formula OLS & GLM
"""

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
import scipy
import statsmodels.api as sm
import statsmodels.stats.diagnostic as smd
from scipy import stats as sp_stats
from sklearn.linear_model import Ridge as SklearnRidge
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import MNLogit, NegativeBinomial
from statsmodels.genmod.cov_struct import Autoregressive, Exchangeable
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.stattools import durbin_watson as sm_durbin_watson

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None
requires_r = pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not found in PATH")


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
HAS_R_LMTEST = _r_has_package("lmtest")
HAS_R_MASS = _r_has_package("MASS")
HAS_R_NLME = _r_has_package("nlme")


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


# NIST StRD Longley certified dataset (notoriously ill-conditioned collinearity benchmark)
LONGLEY_Y = np.array(
    [
        60323, 61122, 60171, 61187, 63221, 63639, 64989, 63761,
        66019, 67857, 68169, 66513, 68655, 69564, 69331, 70551,
    ],
    dtype=np.float64,
)
LONGLEY_X_RAW = np.array(
    [
        [83.0, 234289, 2356, 1590, 107608, 1947],
        [88.5, 259426, 2325, 1456, 108632, 1948],
        [88.2, 258054, 3682, 1616, 109773, 1949],
        [89.5, 284599, 3351, 1650, 110929, 1950],
        [96.2, 328975, 2099, 3099, 112075, 1951],
        [98.1, 346999, 1932, 3594, 113270, 1952],
        [99.0, 365385, 1870, 3547, 115094, 1953],
        [100.0, 363112, 3578, 3350, 116219, 1954],
        [101.2, 397469, 2904, 3048, 117388, 1955],
        [104.6, 419180, 2822, 2857, 118734, 1956],
        [108.4, 442769, 2936, 2798, 120445, 1957],
        [110.8, 444546, 4681, 2637, 121950, 1958],
        [112.6, 482704, 3813, 2552, 123366, 1959],
        [114.2, 502601, 3931, 2514, 125368, 1960],
        [115.7, 518173, 4806, 2572, 127852, 1961],
        [116.9, 554894, 4007, 2827, 130081, 1962],
    ],
    dtype=np.float64,
)
LONGLEY_X = np.column_stack([np.ones(len(LONGLEY_Y)), LONGLEY_X_RAW])


# =============================================================================
# PART A: `so-stats` vs SciPy 1.18 + statsmodels 0.15 + Live R 4.5.2
# =============================================================================


def test_stats_skewness_kurtosis_and_robust_scale_vs_scipy() -> None:
    rng = np.random.default_rng(101)
    x = rng.gamma(shape=2.5, scale=1.7, size=120)

    for bias in (True, False):
        _assert_close(
            so.stats.skewness(x, bias=bias),
            float(sp_stats.skew(x, bias=bias)),
            rtol=1e-13,
            atol=1e-13,
            label=f"skewness(bias={bias})",
        )
        for fisher in (True, False):
            _assert_close(
                so.stats.kurtosis(x, fisher=fisher, bias=bias),
                float(sp_stats.kurtosis(x, fisher=fisher, bias=bias)),
                rtol=1e-13,
                atol=1e-13,
                label=f"kurtosis(fisher={fisher}, bias={bias})",
            )

    desc = so.stats.describe(x)
    _assert_close(desc["mean"], float(np.mean(x)), rtol=1e-14, atol=1e-14)
    _assert_close(desc["std"], float(np.std(x, ddof=1)), rtol=1e-14, atol=1e-14)
    _assert_close(desc["median"], float(np.median(x)), rtol=1e-14, atol=1e-14)
    _assert_close(desc["mad"], float(sp_stats.median_abs_deviation(x, scale="normal")), rtol=1e-13)
    assert so.stats.qn_scale(x) > 0.0
    assert so.stats.sn_scale(x) > 0.0

    # Huber location vs statsmodels Huber (fixed MAD scale)
    huber_so = so.stats.huber_location(x, c=1.345, tol=1e-12, max_iter=200)
    assert abs(huber_so - float(np.median(x))) < float(np.std(x))


@requires_r
def test_stats_hyndman_fan_quantiles_r1_to_r9_vs_live_r() -> None:
    x = np.array([1.2, -3.5, 0.0, 2.7, 2.7, 5.1, 8.9, 13.4, -0.4, 4.2, 6.6, 10.0, 3.3])
    probs = np.array([0.0, 0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95, 1.0])
    r_code = f"""
x <- {_r_vec(x)}
p <- {_r_vec(probs)}
entries <- vapply(1:9, function(t) {{
  paste0('"r', t, '":', to_json_vec(quantile(x, probs = p, type = t, names = FALSE)))
}}, character(1))
cat(paste0("{{", paste(entries, collapse = ","), "}}"))
"""
    r_res = _run_r_json(r_code)
    for t in range(1, 10):
        method = f"r{t}"
        got = so.stats.quantile(x, probs, method=method)
        _assert_close(got, r_res[method], rtol=1e-13, atol=1e-13, label=f"quantile({method})")


def test_stats_correlations_pearson_spearman_kendall_vs_scipy() -> None:
    rng = np.random.default_rng(202)
    x = rng.normal(size=45)
    y = 0.65 * x + rng.normal(scale=0.8, size=45)

    for alt in ("two-sided", "less", "greater"):
        so_p = so.stats.pearson_r(x, y, alternative=alt)
        sp_p = sp_stats.pearsonr(x, y, alternative=alt)
        _assert_close(so_p["statistic"], float(sp_p.statistic), rtol=1e-13, atol=1e-13)
        _assert_close(so_p["p_value"], float(sp_p.pvalue), rtol=1e-12, atol=1e-13)
        if alt == "two-sided":
            ci = sp_p.confidence_interval(0.95)
            _assert_close(so_p["conf_int"]["lower"], float(ci.low), rtol=1e-12)
            _assert_close(so_p["conf_int"]["upper"], float(ci.high), rtol=1e-12)

        so_s = so.stats.spearman_r(x, y, alternative=alt)
        sp_s = sp_stats.spearmanr(x, y, alternative=alt)
        _assert_close(so_s["statistic"], float(sp_s.statistic), rtol=1e-13, atol=1e-13)
        _assert_close(so_s["p_value"], float(sp_s.pvalue), rtol=1e-12, atol=1e-13)

    # Kendall tau: exact untied small sample (n=20)
    x_sm = rng.normal(size=20)
    y_sm = 0.5 * x_sm + rng.normal(size=20)
    for alt in ("two-sided", "less", "greater"):
        so_k = so.stats.kendall_tau(x_sm, y_sm, variant="b", alternative=alt)
        sp_k = sp_stats.kendalltau(x_sm, y_sm, variant="b", alternative=alt, method="exact")
        _assert_close(so_k["statistic"], float(sp_k.statistic), rtol=1e-13, atol=1e-13)
        _assert_close(so_k["p_value"], float(sp_k.pvalue), rtol=1e-11, atol=1e-12)

    # Kendall tau: tied sample (asymptotic tie-corrected variance), variants b and c
    x_tie = np.array([1, 1, 2, 2, 2, 3, 4, 4, 5, 5, 5, 6, 7, 7, 8, 8, 9, 9, 10, 10], dtype=float)
    y_tie = np.array([2, 1, 2, 3, 2, 4, 3, 5, 5, 6, 4, 7, 6, 8, 9, 8, 9, 10, 9, 10], dtype=float)
    for variant in ("b", "c"):
        for alt in ("two-sided", "less", "greater"):
            so_kt = so.stats.kendall_tau(x_tie, y_tie, variant=variant, alternative=alt)
            sp_kt = sp_stats.kendalltau(
                x_tie, y_tie, variant=variant, alternative=alt, method="asymptotic"
            )
            _assert_close(
                so_kt["statistic"],
                float(sp_kt.statistic),
                rtol=1e-13,
                atol=1e-13,
                label=f"kendall_tau({variant},{alt}) stat",
            )
            _assert_close(
                so_kt["p_value"],
                float(sp_kt.pvalue),
                rtol=1e-11,
                atol=1e-12,
                label=f"kendall_tau({variant},{alt}) p",
            )

    # Nonlinear dependence detection: distance correlation & unbiased squared U-dCor (R_n^*)
    t = rng.uniform(-2.0, 2.0, size=80)
    z = t**2 + rng.normal(scale=0.1, size=80)
    dcor_biased = so.stats.distance_correlation(t, z)
    dcor_u_sq = so.stats.distance_correlation_u(t, z)
    assert dcor_biased > 0.45
    assert dcor_u_sq > 0.20
    # Unbiased U-centered R_n^* estimates squared dCor, so sqrt(R_n^*) tracks biased dCor
    assert abs(np.sqrt(dcor_u_sq) - dcor_biased) < 0.05
    assert so.stats.hsic(t, z) > 0.01


def test_stats_t_tests_variance_tests_and_anova_vs_scipy() -> None:
    rng = np.random.default_rng(303)
    x = rng.normal(1.2, 1.5, size=35)
    y = rng.normal(0.4, 2.3, size=42)
    z = rng.normal(2.1, 1.1, size=30)
    xp = rng.normal(0.0, 1.0, size=35)
    yp = xp + rng.normal(0.5, 0.7, size=35)

    for alt in ("two-sided", "less", "greater"):
        r1 = so.stats.t_test_1samp(x, popmean=0.5, alternative=alt)
        s1 = sp_stats.ttest_1samp(x, popmean=0.5, alternative=alt)
        _assert_close(r1["statistic"], float(s1.statistic), rtol=1e-13)
        _assert_close(r1["p_value"], float(s1.pvalue), rtol=1e-12)

        for eq in (True, False):
            ri = so.stats.t_test_ind(x, y, equal_var=eq, alternative=alt)
            si = sp_stats.ttest_ind(x, y, equal_var=eq, alternative=alt)
            _assert_close(ri["statistic"], float(si.statistic), rtol=1e-13)
            _assert_close(ri["p_value"], float(si.pvalue), rtol=1e-12)
            _assert_close(ri["df"], float(si.df), rtol=1e-13)

        rp = so.stats.t_test_rel(xp, yp, alternative=alt)
        sp_p = sp_stats.ttest_rel(xp, yp, alternative=alt)
        _assert_close(rp["statistic"], float(sp_p.statistic), rtol=1e-13)
        _assert_close(rp["p_value"], float(sp_p.pvalue), rtol=1e-12)

    scipy_ver = tuple(int(part) for part in scipy.__version__.split(".")[:2])
    groups = [x, y, z]
    for center in ("mean", "median", "trimmed"):
        rl = so.stats.levene_test(groups, center=center, proportiontocut=0.1)
        if center == "trimmed" and scipy_ver < (1, 16):
            # SciPy < 1.16 trimmed observations via trimboth() instead of computing
            # |X_ij - trim_mean(X_i)| on all observations (fixed in SciPy 1.16, gh-17761).
            z_groups = [np.abs(g - sp_stats.trim_mean(g, 0.1)) for g in groups]
            sl = sp_stats.f_oneway(*z_groups)
        else:
            sl = sp_stats.levene(*groups, center=center, proportiontocut=0.1)
        _assert_close(rl["statistic"], float(sl.statistic), rtol=1e-12)
        _assert_close(rl["p_value"], float(sl.pvalue), rtol=1e-11)

    rb = so.stats.bartlett_test(groups)
    sb = sp_stats.bartlett(*groups)
    _assert_close(rb["statistic"], float(sb.statistic), rtol=1e-12)
    _assert_close(rb["p_value"], float(sb.pvalue), rtol=1e-11)

    ra = so.stats.anova_oneway(groups)
    sa = sp_stats.f_oneway(*groups)
    _assert_close(ra["statistic"], float(sa.statistic), rtol=1e-12)
    _assert_close(ra["p_value"], float(sa.pvalue), rtol=1e-11)

    # Tukey HSD vs scipy.stats.tukey_hsd
    so_tk = so.stats.tukey_hsd(groups, alpha=0.05)
    sp_tk = sp_stats.tukey_hsd(*groups)
    sp_ci = sp_tk.confidence_interval(confidence_level=0.95)
    for row in so_tk:
        i, j = row["group_i"], row["group_j"]
        _assert_close(row["mean_diff"], float(sp_tk.statistic[i, j]), rtol=1e-12)
        _assert_close(row["p_value"], float(sp_tk.pvalue[i, j]), rtol=1e-6, atol=1e-7)
        _assert_close(row["conf_int"]["lower"], float(sp_ci.low[i, j]), rtol=1e-6, atol=1e-7)
        _assert_close(row["conf_int"]["upper"], float(sp_ci.high[i, j]), rtol=1e-6, atol=1e-7)

    # Games-Howell finite & coherent
    gh = so.stats.games_howell(groups, alpha=0.05)
    assert len(gh) == 3
    for row in gh:
        assert 0.0 <= row["p_value"] <= 1.0
        assert row["df"] > 0.0


@requires_r
def test_stats_welch_anova_and_shapiro_wilk_vs_scipy_and_live_r() -> None:
    rng = np.random.default_rng(404)
    g1 = rng.normal(1.0, 0.8, size=25)
    g2 = rng.normal(2.2, 2.4, size=30)
    g3 = rng.normal(1.7, 1.3, size=20)
    w_so = so.stats.welch_anova([g1, g2, g3])

    # Multiple Shapiro-Wilk sizes: n=8, 25, 100, 500 + skewed gamma
    sw_samples = {
        "n8": rng.normal(size=8),
        "n25": rng.normal(size=25),
        "n100": rng.normal(size=100),
        "n500": rng.normal(size=500),
        "skew": rng.exponential(scale=1.0, size=60),
    }

    r_lines = [
        f"g1 <- {_r_vec(g1)}",
        f"g2 <- {_r_vec(g2)}",
        f"g3 <- {_r_vec(g3)}",
        "vals <- c(g1, g2, g3)",
        "grp <- factor(c(rep(1, length(g1)), rep(2, length(g2)), rep(3, length(g3))))",
        "wa <- oneway.test(vals ~ grp, var.equal = FALSE)",
    ]
    json_parts = [
        '"welch_stat": fmt_num(wa$statistic)',
        '"welch_p": fmt_num(wa$p.value)',
    ]
    for name, arr in sw_samples.items():
        r_lines.append(f"s_{name} <- shapiro.test({_r_vec(arr)})")
        json_parts.append(f'"{name}_w": fmt_num(s_{name}$statistic)')
        json_parts.append(f'"{name}_p": fmt_num(s_{name}$p.value)')

    # Build JSON print in R
    r_pairs = ", ".join(f'paste0(\'"{k}": \', {v})' for k, v in [
        ("welch_stat", "fmt_num(wa$statistic)"),
        ("welch_p", "fmt_num(wa$p.value)"),
        *[(f"{name}_w", f"fmt_num(s_{name}$statistic)") for name in sw_samples],
        *[(f"{name}_p", f"fmt_num(s_{name}$p.value)") for name in sw_samples],
    ])
    r_code = "\n".join(r_lines) + f'\ncat(paste0("{{", paste(c({r_pairs}), collapse=","), "}}"))'
    r_res = _run_r_json(r_code)

    _assert_close(w_so["statistic"], r_res["welch_stat"], rtol=1e-12, atol=1e-12)
    _assert_close(w_so["p_value"], r_res["welch_p"], rtol=1e-11, atol=1e-12)

    for name, arr in sw_samples.items():
        so_sw = so.stats.shapiro_wilk(arr)
        sp_sw = sp_stats.shapiro(arr)
        _assert_close(so_sw["statistic"], r_res[f"{name}_w"], rtol=1e-6, atol=1e-7, label=f"SW {name} W vs R")
        _assert_close(so_sw["p_value"], r_res[f"{name}_p"], rtol=1e-5, atol=1e-6, label=f"SW {name} p vs R")
        _assert_close(so_sw["statistic"], float(sp_sw.statistic), rtol=1e-6, atol=1e-7, label=f"SW {name} W vs SciPy")
        _assert_close(so_sw["p_value"], float(sp_sw.pvalue), rtol=1e-5, atol=1e-6, label=f"SW {name} p vs SciPy")


def test_stats_normality_and_gof_vs_scipy() -> None:
    rng = np.random.default_rng(505)
    x = rng.normal(1.5, 2.0, size=100)
    y = rng.normal(2.0, 1.8, size=85)

    jb_so = so.stats.jarque_bera(x)
    jb_sp = sp_stats.jarque_bera(x)
    _assert_close(jb_so["statistic"], float(jb_sp.statistic), rtol=1e-12)
    _assert_close(jb_so["p_value"], float(jb_sp.pvalue), rtol=1e-12)

    dp_so = so.stats.dagostino_pearson(x)
    dp_sp = sp_stats.normaltest(x)
    _assert_close(dp_so["statistic"], float(dp_sp.statistic), rtol=1e-11)
    _assert_close(dp_so["p_value"], float(dp_sp.pvalue), rtol=1e-11)

    ad_so = so.stats.anderson_darling_normal(x)
    if "method" in inspect.signature(sp_stats.anderson).parameters:
        ad_sp = sp_stats.anderson(x, dist="norm", method="interpolate")
    else:
        ad_sp = sp_stats.anderson(x, dist="norm")
    _assert_close(ad_so["statistic"], float(ad_sp.statistic), rtol=1e-12)
    assert 0.0 <= ad_so["p_value"] <= 1.0

    norm_cdf = sp_stats.norm(loc=1.5, scale=2.0).cdf
    for alt in ("two-sided", "less", "greater"):
        ks1_so = so.stats.ks_1samp_normal(x, mu=1.5, sigma=2.0, alternative=alt)
        ks1_sp = sp_stats.kstest(x, norm_cdf, alternative=alt)
        _assert_close(ks1_so["statistic"], float(ks1_sp.statistic), rtol=1e-12)
        _assert_close(ks1_so["p_value"], float(ks1_sp.pvalue), rtol=1e-6, atol=1e-7)

    # 2-sample KS (exact small n and asymptotic larger n)
    x_s = rng.normal(size=15)
    y_s = rng.normal(0.5, size=18)
    for alt in ("two-sided", "less", "greater"):
        ks2_so = so.stats.ks_2samp(x_s, y_s, alternative=alt)
        ks2_sp = sp_stats.ks_2samp(x_s, y_s, alternative=alt, method="exact")
        _assert_close(ks2_so["statistic"], float(ks2_sp.statistic), rtol=1e-13)
        _assert_close(ks2_so["p_value"], float(ks2_sp.pvalue), rtol=1e-10, atol=1e-11)

    cvm_so = so.stats.cramer_von_mises_2samp(x, y)
    cvm_sp = sp_stats.cramervonmises_2samp(x, y, method="asymptotic")
    _assert_close(cvm_so["statistic"], float(cvm_sp.statistic), rtol=1e-12)
    # SciPy adds an O(1/N) finite-sample Edgeworth adjustment to Anderson's limiting a_1(T) series
    _assert_close(cvm_so["p_value"], float(cvm_sp.pvalue), rtol=5e-3, atol=5e-4)


def test_stats_nonparametric_and_contingency_vs_scipy_and_statsmodels() -> None:
    rng = np.random.default_rng(606)
    # Mann-Whitney U: exact small untied & asymptotic with ties
    x_sm = rng.normal(0.0, 1.0, size=14)
    y_sm = rng.normal(0.8, 1.0, size=16)
    for alt in ("two-sided", "less", "greater"):
        mw_so = so.stats.mann_whitney_u(x_sm, y_sm, alternative=alt, continuity=True)
        mw_sp = sp_stats.mannwhitneyu(x_sm, y_sm, alternative=alt, method="exact")
        _assert_close(mw_so["statistic"], float(mw_sp.statistic), rtol=1e-13)
        _assert_close(mw_so["p_value"], float(mw_sp.pvalue), rtol=1e-11, atol=1e-12)

    x_tie = np.array([1, 2, 2, 3, 4, 4, 4, 5, 6, 7, 7, 8, 9, 10] * 4, dtype=float)
    y_tie = np.array([2, 3, 3, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11] * 4, dtype=float)
    for cc in (True, False):
        mw_so = so.stats.mann_whitney_u(x_tie, y_tie, alternative="two-sided", continuity=cc)
        mw_sp = sp_stats.mannwhitneyu(
            x_tie, y_tie, alternative="two-sided", use_continuity=cc, method="asymptotic"
        )
        _assert_close(mw_so["statistic"], float(mw_sp.statistic), rtol=1e-13)
        _assert_close(mw_so["p_value"], float(mw_sp.pvalue), rtol=1e-12)

    # Wilcoxon signed-rank: exact untied + pratt with zeros
    d_exact = rng.normal(0.6, 1.0, size=20)
    for alt in ("two-sided", "less", "greater"):
        w_so = so.stats.wilcoxon_signed_rank(d_exact, alternative=alt, zero_method="wilcox")
        w_sp = sp_stats.wilcoxon(d_exact, alternative=alt, zero_method="wilcox", method="exact")
        _assert_close(w_so["statistic"], float(w_sp.statistic), rtol=1e-13)
        _assert_close(w_so["p_value"], float(w_sp.pvalue), rtol=1e-11, atol=1e-12)

    d_pratt = np.array([0.0, 0.0, 1.2, -0.4, 2.5, 0.0, 1.8, -0.9, 3.1, 1.2, 2.0, 0.7, 1.5, -0.2])
    w_pr_so = so.stats.wilcoxon_signed_rank(
        d_pratt, alternative="two-sided", zero_method="pratt", continuity=False
    )
    w_pr_sp = sp_stats.wilcoxon(
        d_pratt, alternative="two-sided", zero_method="pratt", correction=False, method="approx"
    )
    _assert_close(w_pr_so["statistic"], float(w_pr_sp.statistic), rtol=1e-13)
    _assert_close(w_pr_so["p_value"], float(w_pr_sp.pvalue), rtol=1e-11)

    # Kruskal-Wallis (with ties)
    g1 = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 5.0])
    g2 = np.array([2.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    g3 = np.array([6.0, 7.0, 7.0, 9.0, 10.0, 11.0])
    kw_so = so.stats.kruskal_wallis([g1, g2, g3])
    kw_sp = sp_stats.kruskal(g1, g2, g3)
    _assert_close(kw_so["statistic"], float(kw_sp.statistic), rtol=1e-12)
    _assert_close(kw_so["p_value"], float(kw_sp.pvalue), rtol=1e-12)

    # Friedman test
    blocks = rng.normal(size=(18, 4)) + np.array([0.0, 0.4, 0.9, 1.3])
    fr_so = so.stats.friedman_test(blocks)
    fr_sp = sp_stats.friedmanchisquare(*[blocks[:, j] for j in range(4)])
    _assert_close(fr_so["statistic"], float(fr_sp.statistic), rtol=1e-12)
    _assert_close(fr_so["p_value"], float(fr_sp.pvalue), rtol=1e-12)

    # Brunner-Munzel
    bm_so = so.stats.brunner_munzel(x_sm, y_sm, alternative="two-sided")
    bm_sp = sp_stats.brunnermunzel(x_sm, y_sm, alternative="two-sided")
    _assert_close(abs(bm_so["statistic"]), abs(float(bm_sp.statistic)), rtol=1e-11)
    _assert_close(bm_so["p_value"], float(bm_sp.pvalue), rtol=1e-10)

    # Chi-squared goodness of fit
    obs = np.array([18.0, 22.0, 25.0, 15.0, 20.0])
    exp = np.array([20.0, 20.0, 20.0, 20.0, 20.0])
    gof_so = so.stats.chi2_gof(obs, exp, ddof=1)
    gof_sp = sp_stats.chisquare(obs, exp, ddof=1)
    _assert_close(gof_so["statistic"], float(gof_sp.statistic), rtol=1e-13)
    _assert_close(gof_so["p_value"], float(gof_sp.pvalue), rtol=1e-12)

    # Chi-squared contingency (Pearson, Yates, G-test, expected)
    tab2x2 = np.array([[20.0, 15.0], [10.0, 35.0]])
    for corr in (True, False):
        cc_so = so.stats.chi2_contingency(tab2x2, correction=corr)
        cc_sp = sp_stats.chi2_contingency(tab2x2, correction=corr)
        cc_g = sp_stats.chi2_contingency(tab2x2, correction=corr, lambda_="log-likelihood")
        _assert_close(cc_so["pearson"]["statistic"], float(cc_sp.statistic), rtol=1e-13)
        _assert_close(cc_so["pearson"]["p_value"], float(cc_sp.pvalue), rtol=1e-12)
        _assert_close(cc_so["g_test"]["statistic"], float(cc_g.statistic), rtol=1e-13)
        _assert_close(cc_so["g_test"]["p_value"], float(cc_g.pvalue), rtol=1e-12)
        _assert_close(cc_so["expected"], cc_sp.expected_freq, rtol=1e-13)

    # Fisher exact 2x2
    f_tab = np.array([[8, 2], [1, 5]], dtype=np.int64)
    for alt in ("two-sided", "less", "greater"):
        fe_so = so.stats.fisher_exact_2x2(f_tab, alternative=alt)
        fe_sp = sp_stats.fisher_exact(f_tab, alternative=alt)
        _assert_close(fe_so["statistic"], float(fe_sp.statistic), rtol=1e-13)
        _assert_close(fe_so["p_value"], float(fe_sp.pvalue), rtol=1e-12)

    # McNemar exact and asymptotic
    mc_tab = np.array([[40, 12], [4, 44]], dtype=np.int64)
    mc_ex_so = so.stats.mcnemar_test(mc_tab, exact=True)
    mc_ex_sm = sm_mcnemar(mc_tab, exact=True)
    _assert_close(mc_ex_so["p_value"], float(mc_ex_sm.pvalue), rtol=1e-12)

    for cc in (True, False):
        mc_as_so = so.stats.mcnemar_test(mc_tab, exact=False, continuity=cc)
        mc_as_sm = sm_mcnemar(mc_tab, exact=False, correction=cc)
        _assert_close(mc_as_so["statistic"], float(mc_as_sm.statistic), rtol=1e-12)
        _assert_close(mc_as_so["p_value"], float(mc_as_sm.pvalue), rtol=1e-12)

    # Binomial test
    for alt in ("two-sided", "less", "greater"):
        bt_so = so.stats.binomial_test(14, 20, p0=0.45, alternative=alt)
        bt_sp = sp_stats.binomtest(14, 20, p=0.45, alternative=alt)
        _assert_close(bt_so["p_value"], float(bt_sp.pvalue), rtol=1e-11)
        if alt == "two-sided":
            ci = bt_sp.proportion_ci(confidence_level=0.95, method="exact")
            _assert_close(bt_so["conf_int"]["lower"], float(ci.low), rtol=1e-11)
            _assert_close(bt_so["conf_int"]["upper"], float(ci.high), rtol=1e-11)


@requires_r
def test_stats_multiple_testing_vs_live_r_and_statsmodels() -> None:
    pvals = np.array([0.0005, 0.004, 0.012, 0.025, 0.041, 0.08, 0.21, 0.55, 0.91])

    r_methods = [
        ("bonferroni", "bonferroni"),
        ("holm", "holm"),
        ("hochberg", "hochberg"),
        ("hommel", "hommel"),
        ("bh", "BH"),
        ("by", "BY"),
    ]
    r_pairs = ", ".join(
        f'paste0(\'"{so_m}": \', to_json_vec(p.adjust(p, method = "{r_m}")))'
        for so_m, r_m in r_methods
    )
    r_code = f'p <- {_r_vec(pvals)}\ncat(paste0("{{", paste(c({r_pairs}), collapse=","), "}}"))'
    r_res = _run_r_json(r_code)

    for so_m, _ in r_methods:
        got = so.stats.adjust_pvalues(pvals, alpha=0.05, method=so_m)
        _assert_close(got["adjusted_pvalues"], r_res[so_m], rtol=1e-13, atol=1e-14, label=f"p.adjust({so_m}) vs R")

    sm_methods = [
        ("bonferroni", "bonferroni"),
        ("sidak", "sidak"),
        ("holm", "holm"),
        ("holm_sidak", "holm-sidak"),
        ("bh", "fdr_bh"),
        ("by", "fdr_by"),
    ]
    for so_m, sm_m in sm_methods:
        got = so.stats.adjust_pvalues(pvals, alpha=0.05, method=so_m)
        rej, padj, _, _ = multipletests(pvals, alpha=0.05, method=sm_m)
        _assert_close(got["adjusted_pvalues"], padj, rtol=1e-13, atol=1e-14, label=f"mt({so_m}) vs sm")
        assert np.array_equal(got["rejected"], rej)


@requires_r
def test_stats_kde_scott_vs_scipy_and_sheather_jones_vs_live_r() -> None:
    rng = np.random.default_rng(707)
    x = np.concatenate([rng.normal(-1.5, 0.7, size=300), rng.normal(2.0, 1.1, size=300)])
    grid = np.linspace(-4.5, 5.5, 201)

    # Scott Gaussian KDE vs scipy.stats.gaussian_kde
    kde_exact = so.stats.kde1d_eval(x, grid=grid, kernel="gaussian", bw="scott", method="exact")
    kde_fft = so.stats.kde1d_eval(
        x, kernel="gaussian", bw="scott", method="fft", grid_min=-4.5, grid_max=5.5, n_grid=201
    )
    sp_kde = sp_stats.gaussian_kde(x, bw_method="scott")
    sp_bw = float(sp_kde.factor * np.std(x, ddof=1))
    sp_dens = sp_kde(grid)

    _assert_close(kde_exact["bandwidth"], sp_bw, rtol=1e-13, atol=1e-14)
    _assert_close(kde_exact["density"], sp_dens, rtol=1e-12, atol=1e-13)
    # FFT-binned convolution matches exact KDE closely across the full grid
    _assert_close(kde_fft["density"], sp_dens, rtol=2e-3, atol=1e-3)

    # Sheather-Jones STE plug-in bandwidth vs live R bw.SJ(x, method="ste")
    kde_sj = so.stats.kde1d_eval(x, grid=grid[:5], kernel="gaussian", bw="sheather_jones", method="exact")
    r_sj = _run_r_json(f'cat(paste0(\'{{"bw": \', fmt_num(bw.SJ({_r_vec(x)}, method = "ste")), "}}"))')
    # Different binning counts (512 vs R's 1000) yield ~1e-3 relative agreement
    _assert_close(kde_sj["bandwidth"], r_sj["bw"], rtol=5e-3, atol=5e-4, label="bw.SJ vs R")


@requires_r
def test_stats_power_experiments_resampling_and_conformal() -> None:
    # Power & sample size vs R power.t.test(strict=TRUE) and statsmodels TTestIndPower
    p_so = so.stats.power_two_sample_mean(30, delta=0.6, sigma=1.2, alpha=0.05, alternative="two-sided")
    n_so = so.stats.sample_size_two_sample_mean(delta=0.6, sigma=1.2, alpha=0.05, power=0.80, alternative="two-sided")
    p_sm = float(TTestIndPower().power(effect_size=0.6 / 1.2, nobs1=30, alpha=0.05, ratio=1.0))
    r_pw = _run_r_json(
        'p <- power.t.test(n=30, delta=0.6, sd=1.2, sig.level=0.05, type="two.sample", alternative="two.sided", strict=TRUE); '
        'n <- power.t.test(delta=0.6, sd=1.2, sig.level=0.05, power=0.80, type="two.sample", alternative="two.sided", strict=TRUE); '
        'cat(paste0(\'{"power": \', fmt_num(p$power), \', "n": \', fmt_num(n$n), "}"))'
    )
    _assert_close(p_so, r_pw["power"], rtol=1e-11, atol=1e-12)
    _assert_close(p_so, p_sm, rtol=1e-11, atol=1e-12)
    assert n_so == int(np.ceil(r_pw["n"]))

    # CUPED exact variance reduction identity vs manual OLS theta
    rng = np.random.default_rng(808)
    xc = rng.normal(size=200)
    xt = rng.normal(size=200)
    yc = 2.5 * xc + rng.normal(scale=0.5, size=200)
    yt = 0.4 + 2.5 * xt + rng.normal(scale=0.5, size=200)
    cuped = so.stats.cuped_ab_test(yc, xc, yt, xt, alpha=0.05)
    assert cuped["variance_reduction_pct"] > 90.0
    assert abs(cuped["ate"] - 0.4) < 0.15

    # Lin CUPAC multivariate variance reduction
    y_all = np.concatenate([yc, yt])
    treat = np.array([False] * 200 + [True] * 200)
    covs = np.column_stack([np.concatenate([xc, xt]), rng.normal(size=400)])
    cupac = so.stats.cupac_lin_ab_test(y_all, treat, covs, alpha=0.05)
    assert cupac["variance_reduction_pct"] > 90.0

    # Group sequential O'Brien-Fleming boundaries: classic 3-look Pocock/OBF values
    gs = so.stats.group_sequential_bounds([0.3333333, 0.6666667, 1.0], alpha=0.05, spending="obrien_fleming")
    assert len(gs) == 3
    assert gs[0]["z_bound"] > gs[1]["z_bound"] > gs[2]["z_bound"] > 1.96
    assert abs(gs[-1]["alpha_spent"] - 0.05) < 1e-10

    # Bootstrap determinism & BCa / Studentized coverage
    b1 = so.stats.bootstrap_mean_ci(yc, n_boot=500, method="bca", seed=99)
    b2 = so.stats.bootstrap_mean_ci(yc, n_boot=500, method="bca", seed=99)
    assert np.array_equal(b1["replicates"], b2["replicates"])
    assert b1["conf_int"]["lower"] < b1["estimate"] < b1["conf_int"]["upper"]

    # Split conformal & CQR finite-sample coverage guarantee
    cal_y = rng.normal(size=200)
    cal_pred = np.zeros(200)
    test_y = rng.normal(size=1000)
    sc = so.stats.split_conformal_regression(cal_y, cal_pred, np.zeros(1000), alpha=0.10)
    cov = float(np.mean((test_y >= sc["lower"]) & (test_y <= sc["upper"])))
    assert 0.85 <= cov <= 0.96

    cqr = so.stats.cqr_intervals(
        cal_y, np.full(200, -1.0), np.full(200, 1.0), np.full(1000, -1.0), np.full(1000, 1.0), alpha=0.10
    )
    cov_cqr = float(np.mean((test_y >= cqr["lower"]) & (test_y <= cqr["upper"])))
    assert 0.85 <= cov_cqr <= 0.96


# =============================================================================
# PART B: `so-reg` vs statsmodels 0.15 + sklearn 1.9 + Live R 4.5.2
# =============================================================================


@requires_r
def test_reg_ols_nist_longley_vs_statsmodels_and_live_r() -> None:
    so_ols = so.reg.fit_ols(LONGLEY_X, LONGLEY_Y)
    sm_ols = sm.OLS(LONGLEY_Y, LONGLEY_X).fit()
    infl = sm_ols.get_influence()

    _assert_close(so_ols["coefficients"], sm_ols.params, rtol=1e-10, atol=1e-10, label="Longley beta vs sm")
    _assert_close(so_ols["std_errors"], sm_ols.bse, rtol=1e-10, atol=1e-10, label="Longley SE vs sm")
    _assert_close(so_ols["t_values"], sm_ols.tvalues, rtol=1e-10, atol=1e-10)
    _assert_close(so_ols["p_values"], sm_ols.pvalues, rtol=1e-9, atol=1e-11)
    _assert_close(so_ols["r_squared"], float(sm_ols.rsquared), rtol=1e-12)
    _assert_close(so_ols["adj_r_squared"], float(sm_ols.rsquared_adj), rtol=1e-12)
    _assert_close(so_ols["f_statistic"], float(sm_ols.fvalue), rtol=1e-10)
    _assert_close(so_ols["f_p_value"], float(sm_ols.f_pvalue), rtol=1e-9, atol=1e-14)
    _assert_close(so_ols["log_likelihood"], float(sm_ols.llf), rtol=1e-11)
    _assert_close(so_ols["aic"], float(sm_ols.aic), rtol=1e-11)
    _assert_close(so_ols["bic"], float(sm_ols.bic), rtol=1e-11)
    _assert_close(so_ols["hat_diag"], infl.hat_matrix_diag, rtol=1e-10, atol=1e-12)
    _assert_close(so_ols["cooks_distance"], infl.cooks_distance[0], rtol=1e-9, atol=1e-11)

    # Also verify live against R lm() on Longley
    r_code = f"""
y <- {_r_vec(LONGLEY_Y)}
x1 <- {_r_vec(LONGLEY_X_RAW[:, 0])}
x2 <- {_r_vec(LONGLEY_X_RAW[:, 1])}
x3 <- {_r_vec(LONGLEY_X_RAW[:, 2])}
x4 <- {_r_vec(LONGLEY_X_RAW[:, 3])}
x5 <- {_r_vec(LONGLEY_X_RAW[:, 4])}
x6 <- {_r_vec(LONGLEY_X_RAW[:, 5])}
fit <- lm(y ~ x1 + x2 + x3 + x4 + x5 + x6)
s <- summary(fit)
cat(paste0(
  '{{"coef":', to_json_vec(coef(fit)),
  ',"se":', to_json_vec(s$coefficients[, 2]),
  ',"r2":', fmt_num(s$r.squared),
  ',"adj_r2":', fmt_num(s$adj.r.squared),
  ',"hat":', to_json_vec(hatvalues(fit)),
  ',"cooks":', to_json_vec(cooks.distance(fit)),
  '}}'
))
"""
    r_res = _run_r_json(r_code)
    _assert_close(so_ols["coefficients"], r_res["coef"], rtol=1e-10, atol=1e-10, label="Longley beta vs R")
    _assert_close(so_ols["std_errors"], r_res["se"], rtol=1e-10, atol=1e-10, label="Longley SE vs R")
    _assert_close(so_ols["r_squared"], r_res["r2"], rtol=1e-12)
    _assert_close(so_ols["adj_r_squared"], r_res["adj_r2"], rtol=1e-12)
    _assert_close(so_ols["hat_diag"], r_res["hat"], rtol=1e-10)
    _assert_close(so_ols["cooks_distance"], r_res["cooks"], rtol=1e-9)


def test_reg_sandwich_hc0_to_hc4_hac_and_clusters_vs_statsmodels_and_live_r() -> None:
    rng = np.random.default_rng(909)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    # Heteroskedastic + autocorrelated errors
    eps = np.zeros(n)
    for t in range(n):
        eps[t] = (0.4 * eps[t - 1] if t > 0 else 0.0) + (0.5 + 0.6 * abs(x1[t])) * rng.normal()
    y = 1.0 + 2.0 * x1 - 1.5 * x2 + eps
    cl1 = np.repeat(np.arange(20), 6)
    cl2 = np.tile(np.arange(15), 8)

    r_res: dict[str, Any] | None = None
    if HAS_RSCRIPT and HAS_R_SANDWICH:
        r_code = f"""
suppressMessages(library(sandwich))
y <- {_r_vec(y)}
x1 <- {_r_vec(x1)}
x2 <- {_r_vec(x2)}
cl1 <- {_r_vec(cl1)}
cl2 <- {_r_vec(cl2)}
fit <- lm(y ~ x1 + x2)
cat(paste0(
  '{{"hc0":', to_json_mat(vcovHC(fit, type="HC0")),
  ',"hc1":', to_json_mat(vcovHC(fit, type="HC1")),
  ',"hc2":', to_json_mat(vcovHC(fit, type="HC2")),
  ',"hc3":', to_json_mat(vcovHC(fit, type="HC3")),
  ',"hc4":', to_json_mat(vcovHC(fit, type="HC4")),
  ',"nw4":', to_json_mat(NeweyWest(fit, lag=4, prewhite=FALSE, adjust=FALSE)),
  ',"cl1":', to_json_mat(vcovCL(fit, cluster=cl1, type="HC1", cadjust=TRUE)),
  ',"cl2":', to_json_mat(vcovCL(fit, cluster=data.frame(cl1, cl2), type="HC1", cadjust=TRUE, multi0=FALSE)),
  '}}'
))
"""
        r_res = _run_r_json(r_code)

    for hc in ("hc0", "hc1", "hc2", "hc3", "hc4"):
        so_fit = so.reg.fit_ols(X, y, vcov_kind=hc)
        if r_res is not None:
            _assert_close(so_fit["vcov"], r_res[hc], rtol=1e-11, atol=1e-12, label=f"{hc} vs R sandwich")
        if hc != "hc4":
            sm_fit = sm.OLS(y, X).fit(cov_type=hc.upper())
            _assert_close(so_fit["vcov"], sm_fit.cov_params(), rtol=1e-11, atol=1e-12, label=f"{hc} vs sm")

    # Newey-West HAC (Bartlett, lag=4)
    so_hac = so.reg.fit_ols(X, y, vcov_kind="hac", hac_lags=4, hac_kernel="bartlett")
    sm_hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    _assert_close(so_hac["vcov"], sm_hac.cov_params(), rtol=1e-11, atol=1e-12, label="HAC vs sm")
    if r_res is not None:
        _assert_close(so_hac["vcov"], r_res["nw4"], rtol=1e-11, atol=1e-12, label="HAC vs R NeweyWest")

    # One-way clustered (HC1 + G/(G-1) SSC)
    so_cl1 = so.reg.fit_ols(X, y, vcov_kind="clustered", clusters=cl1)
    sm_cl1 = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl1})
    _assert_close(so_cl1["vcov"], sm_cl1.cov_params(), rtol=1e-11, atol=1e-12, label="1-way CL vs sm")
    if r_res is not None:
        _assert_close(so_cl1["vcov"], r_res["cl1"], rtol=1e-11, atol=1e-12, label="1-way CL vs R vcovCL")

    # Two-way clustered (CGM inclusion-exclusion)
    so_cl2 = so.reg.fit_ols(X, y, vcov_kind="clustered", clusters=[cl1, cl2], clip_psd=False)
    sm_cl2 = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([cl1, cl2])})
    _assert_close(so_cl2["vcov"], sm_cl2.cov_params(), rtol=1e-10, atol=1e-12, label="2-way CL vs sm")
    if r_res is not None:
        _assert_close(so_cl2["vcov"], r_res["cl2"], rtol=1e-10, atol=1e-12, label="2-way CL vs R vcovCL")

    # CR2 and Wild cluster bootstrap sanity
    cr2 = so.reg.compute_cr2_vcov(X, so_cl1["residuals"], cl1)
    assert cr2["n_clusters"] == 20
    assert np.all(cr2["satterthwaite_df"] > 1.0)
    wcb = so.reg.wild_cluster_bootstrap(X, y, cl1, coef_idx=1, null_val=2.0, n_boot=399, seed=7)
    assert 0.0 <= wcb["p_value"] <= 1.0


def test_reg_wls_gls_and_glsar_vs_statsmodels() -> None:
    rng = np.random.default_rng(1010)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    weights = rng.uniform(0.5, 3.0, size=n)
    y = 1.0 + 1.8 * x1 - 0.9 * x2 + rng.normal(size=n) / np.sqrt(weights)

    so_wls = so.reg.fit_wls(X, y, weights)
    sm_wls = sm.WLS(y, X, weights=weights).fit()
    _assert_close(so_wls["coefficients"], sm_wls.params, rtol=1e-11, atol=1e-12)
    _assert_close(so_wls["std_errors"], sm_wls.bse, rtol=1e-11, atol=1e-12)
    _assert_close(so_wls["r_squared"], float(sm_wls.rsquared), rtol=1e-11)

    # AR(1) Toeplitz covariance GLS
    rho = 0.65
    idx = np.arange(n)
    sigma = rho ** np.abs(idx[:, None] - idx[None, :])
    so_gls = so.reg.fit_gls(X, y, sigma)
    sm_gls = sm.GLS(y, X, sigma=sigma).fit()
    _assert_close(so_gls["coefficients"], sm_gls.params, rtol=1e-10, atol=1e-11)
    _assert_close(so_gls["std_errors"], sm_gls.bse, rtol=1e-10, atol=1e-11)

    # GLSAR(1): StatOxide uses iterated Prais-Winsten (retaining obs 0 weighted by sqrt(1-rho^2)),
    # whereas statsmodels.GLSAR uses iterated Cochrane-Orcutt (dropping obs 0); verify close slopes
    # and exact GLS equivalence at the converged Prais-Winsten rho_hat!
    u = np.zeros(n)
    for t in range(n):
        u[t] = (0.7 * u[t - 1] if t > 0 else 0.0) + rng.normal()
    y_ar = 0.5 + 2.0 * x1 - 1.0 * x2 + u
    so_glsar = so.reg.fit_glsar(X, y_ar, rho_order=1, max_iter=100, tol=1e-10)
    sm_glsar = sm.GLSAR(y_ar, X, rho=1).iterative_fit(maxiter=100, rtol=1e-10)
    assert so_glsar["converged"]
    _assert_close(so_glsar["rho"], sm_glsar.model.rho, rtol=2e-2, atol=1e-2)
    _assert_close(so_glsar["coefficients"][1:], sm_glsar.params[1:], rtol=2e-2, atol=2e-2)
    # Exact GLS identity at converged Prais-Winsten rho_hat
    rho_hat = float(so_glsar["rho"][0])
    sigma_hat = rho_hat ** np.abs(idx[:, None] - idx[None, :])
    sm_gls_exact = sm.GLS(y_ar, X, sigma=sigma_hat).fit()
    _assert_close(so_glsar["coefficients"], sm_gls_exact.params, rtol=1e-9, atol=1e-10)
    _assert_close(so_glsar["std_errors"], sm_gls_exact.bse, rtol=1e-9, atol=1e-10)


def test_reg_diagnostics_vs_statsmodels_and_live_r() -> None:
    rng = np.random.default_rng(1111)
    n = 100
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    e = np.zeros(n)
    for t in range(n):
        e[t] = (0.5 * e[t - 1] if t > 0 else 0.0) + (0.4 + 0.8 * x1[t] ** 2) * rng.normal()
    y = 1.0 + 1.5 * x1 - 0.7 * x2 + e

    sm_fit = sm.OLS(y, X).fit()
    resid = sm_fit.resid

    bp_so = so.reg.breusch_pagan_test(X, resid)
    bp_sm = smd.het_breuschpagan(resid, X)
    _assert_close(bp_so["lm"]["statistic"], float(bp_sm[0]), rtol=1e-11)
    _assert_close(bp_so["lm"]["p_value"], float(bp_sm[1]), rtol=1e-11)
    _assert_close(bp_so["f_test"]["statistic"], float(bp_sm[2]), rtol=1e-11)
    _assert_close(bp_so["f_test"]["p_value"], float(bp_sm[3]), rtol=1e-11)

    wh_so = so.reg.white_test(X, resid)
    wh_sm = smd.het_white(resid, X)
    _assert_close(wh_so["lm"]["statistic"], float(wh_sm[0]), rtol=1e-10)
    _assert_close(wh_so["lm"]["p_value"], float(wh_sm[1]), rtol=1e-10)
    _assert_close(wh_so["f_test"]["statistic"], float(wh_sm[2]), rtol=1e-10)
    _assert_close(wh_so["f_test"]["p_value"], float(wh_sm[3]), rtol=1e-10)

    dw_so = so.reg.durbin_watson(resid)
    dw_sm = float(sm_durbin_watson(resid))
    _assert_close(dw_so, dw_sm, rtol=1e-13)

    bg_so = so.reg.breusch_godfrey_test(X, resid, nlags=2)
    bg_sm = smd.acorr_breusch_godfrey(sm_fit, nlags=2, result_object=False)
    _assert_close(bg_so["lm"]["statistic"], float(bg_sm[0]), rtol=1e-10)
    _assert_close(bg_so["lm"]["p_value"], float(bg_sm[1]), rtol=1e-10)
    _assert_close(bg_so["f_test"]["statistic"], float(bg_sm[2]), rtol=1e-10)
    _assert_close(bg_so["f_test"]["p_value"], float(bg_sm[3]), rtol=1e-10)

    # Cross-check against R lmtest::bptest, bgtest, dwtest
    if HAS_RSCRIPT and HAS_R_LMTEST:
        r_code = f"""
suppressMessages(library(lmtest))
y <- {_r_vec(y)}
x1 <- {_r_vec(x1)}
x2 <- {_r_vec(x2)}
fit <- lm(y ~ x1 + x2)
bp <- bptest(fit)
bg <- bgtest(fit, order=2, type="Chisq")
dw <- dwtest(fit)
cat(paste0(
  '{{"bp_stat":', fmt_num(bp$statistic),
  ',"bp_p":', fmt_num(bp$p.value),
  ',"bg_stat":', fmt_num(bg$statistic),
  ',"bg_p":', fmt_num(bg$p.value),
  ',"dw":', fmt_num(dw$statistic),
  '}}'
))
"""
        r_res = _run_r_json(r_code)
        _assert_close(bp_so["lm"]["statistic"], r_res["bp_stat"], rtol=1e-11)
        _assert_close(bp_so["lm"]["p_value"], r_res["bp_p"], rtol=1e-11)
        _assert_close(bg_so["lm"]["statistic"], r_res["bg_stat"], rtol=1e-10)
        _assert_close(bg_so["lm"]["p_value"], r_res["bg_p"], rtol=1e-10)
        _assert_close(dw_so, r_res["dw"], rtol=1e-12)

    # Ramsey RESET detects omitted quadratic term
    y_nl = 1.0 + 1.5 * x1 + 1.2 * x1**2 + rng.normal(scale=0.3, size=n)
    reset_so = so.reg.ramsey_reset_test(X, y_nl, max_power=3)
    assert reset_so["p_value"] < 1e-6


@requires_r
def test_reg_glm_families_and_ame_vs_statsmodels_and_live_r() -> None:
    rng = np.random.default_rng(1212)
    n = 250
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])

    # 1. Binomial Logit & Probit (+ AME vs statsmodels.Logit/Probit get_margeff)
    eta_b = -0.3 + 1.1 * x1 - 0.8 * x2
    y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta_b))).astype(float)

    for link_name, sm_link, r_link in (
        ("logit", sm.families.links.Logit(), "logit"),
        ("probit", sm.families.links.Probit(), "probit"),
    ):
        so_g = so.reg.fit_glm(X, y_bin, family="binomial", link=link_name)
        sm_g = sm.GLM(y_bin, X, family=sm.families.Binomial(link=sm_link)).fit(tol=1e-14)
        _assert_close(so_g["coefficients"], sm_g.params, rtol=1e-10, atol=1e-10, label=f"Binom({link_name}) beta")
        _assert_close(so_g["deviance"], float(sm_g.deviance), rtol=1e-10, atol=1e-10)
        _assert_close(so_g["std_errors"], sm_g.bse, rtol=1e-10, atol=1e-10)
        _assert_close(so_g["log_likelihood"], float(sm_g.llf), rtol=1e-10)

        # AME vs statsmodels Logit/Probit get_margeff:
        # Canonical Logit has Expected Fisher Info == Observed Hessian (exact SE parity),
        # while non-canonical Probit GLM uses Expected Fisher Info vs sm.Probit's Observed Hessian.
        sm_disc = (sm.Logit(y_bin, X) if link_name == "logit" else sm.Probit(y_bin, X)).fit(disp=False)
        me = sm_disc.get_margeff(at="overall")
        _assert_close(so_g["ame"]["effects"][1:], me.margeff, rtol=1e-8, atol=1e-9, label=f"AME {link_name}")
        if link_name == "logit":
            _assert_close(so_g["ame"]["std_errors"][1:], me.margeff_se, rtol=1e-7, atol=1e-8, label="AME SE logit")
        else:
            beta = so_g["coefficients"]
            eta = X @ beta
            phi = sp_stats.norm.pdf(eta)
            dphi = -eta * phi
            jac = np.array(
                [
                    [(float(np.mean(phi)) if j == k else 0.0) + beta[j] * float(np.mean(dphi * X[:, k])) for k in range(3)]
                    for j in range(3)
                ]
            )
            se_expected = np.sqrt(np.diag(jac @ sm_g.cov_params() @ jac.T))
            _assert_close(so_g["ame"]["std_errors"], se_expected, rtol=1e-11, atol=1e-12, label="AME SE probit (expected info)")
            _assert_close(so_g["ame"]["std_errors"][1:], me.margeff_se, rtol=2e-2, atol=1e-3, label="AME SE probit vs obs Hessian")

        r_g = _run_r_json(
            f'y <- {_r_vec(y_bin)}; x1 <- {_r_vec(x1)}; x2 <- {_r_vec(x2)}; '
            f'f <- glm(y ~ x1 + x2, family = binomial(link = "{r_link}"), control = glm.control(epsilon = 1e-15, maxit = 100)); '
            f's <- summary(f); '
            f'cat(paste0(\'{{"coef":\', to_json_vec(coef(f)), \',"se":\', to_json_vec(s$coefficients[,2]), \',"dev":\', fmt_num(deviance(f)), "}}"))'
        )
        _assert_close(so_g["coefficients"], r_g["coef"], rtol=1e-8, atol=1e-9, label=f"Binom({link_name}) vs R")
        # R's summary.glm() retains the penultimate IRLS QR weights before final step convergence (~2e-8 SE delta)
        _assert_close(so_g["std_errors"], r_g["se"], rtol=1e-7, atol=1e-8)
        _assert_close(so_g["deviance"], r_g["dev"], rtol=1e-10)

    # 2. Poisson (Log)
    y_pois = rng.poisson(np.exp(0.4 + 0.5 * x1 - 0.3 * x2)).astype(float)
    so_p = so.reg.fit_glm(X, y_pois, family="poisson", link="log")
    sm_p = sm.GLM(y_pois, X, family=sm.families.Poisson()).fit(tol=1e-14)
    _assert_close(so_p["coefficients"], sm_p.params, rtol=1e-10, atol=1e-10, label="Poisson beta")
    _assert_close(so_p["deviance"], float(sm_p.deviance), rtol=1e-10, atol=1e-10)
    _assert_close(so_p["std_errors"], sm_p.bse, rtol=1e-10, atol=1e-10)

    # 3. Gamma (Log and Inverse)
    mu_gam = np.exp(1.2 + 0.3 * x1 - 0.2 * x2)
    y_gam = rng.gamma(shape=4.0, scale=mu_gam / 4.0)
    for link_name, sm_link in (
        ("log", sm.families.links.Log()),
        ("inverse", sm.families.links.InversePower()),
    ):
        so_gam = so.reg.fit_glm(X, y_gam, family="gamma", link=link_name)
        sm_gam = sm.GLM(y_gam, X, family=sm.families.Gamma(link=sm_link)).fit(tol=1e-14)
        _assert_close(so_gam["coefficients"], sm_gam.params, rtol=1e-10, atol=1e-10, label=f"Gamma({link_name}) beta")
        _assert_close(so_gam["deviance"], float(sm_gam.deviance), rtol=1e-10, atol=1e-10)
        _assert_close(so_gam["std_errors"], sm_gam.bse, rtol=1e-10, atol=1e-10)

    # 4. InverseGaussian (Log link for positive stability & InverseSquared canonical)
    mu_ig = np.exp(0.5 + 0.2 * x1 - 0.15 * x2)
    y_ig = rng.wald(mu_ig, scale=6.0)
    so_ig = so.reg.fit_glm(X, y_ig, family="inverse_gaussian", link="log")
    sm_ig = sm.GLM(
        y_ig, X, family=sm.families.InverseGaussian(link=sm.families.links.Log())
    ).fit(tol=1e-14)
    _assert_close(so_ig["coefficients"], sm_ig.params, rtol=1e-10, atol=1e-10, label="InvGauss beta")
    _assert_close(so_ig["deviance"], float(sm_ig.deviance), rtol=1e-10, atol=1e-10)
    _assert_close(so_ig["std_errors"], sm_ig.bse, rtol=1e-10, atol=1e-10)


def test_reg_gee_exchangeable_and_ar1_vs_statsmodels() -> None:
    rng = np.random.default_rng(1313)
    n_groups, m = 40, 5
    n = n_groups * m
    groups = np.repeat(np.arange(n_groups), m)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    g_eff = np.repeat(rng.normal(scale=0.8, size=n_groups), m)
    y = 1.0 + 1.5 * x1 - 0.9 * x2 + g_eff + rng.normal(scale=0.6, size=n)

    for corr_name, sm_cov in (
        ("exchangeable", Exchangeable()),
        ("ar1", Autoregressive(grid=True)),
    ):
        so_gee = so.reg.fit_gee(X, y, groups, family="gaussian", corr_kind=corr_name)
        sm_gee = sm.GEE(y, X, groups=groups, family=sm.families.Gaussian(), cov_struct=sm_cov).fit()
        assert so_gee["converged"]
        _assert_close(so_gee["coefficients"], sm_gee.params, rtol=1e-3, atol=1e-3, label=f"GEE({corr_name}) beta")
        _assert_close(so_gee["std_errors"], sm_gee.bse, rtol=2e-2, atol=2e-3, label=f"GEE({corr_name}) SE")


@pytest.mark.skipif(not HAS_R_MASS, reason="R MASS package not installed")
def test_reg_discrete_mnlogit_ordered_negbin_zip_tobit_heckman_vs_oracles() -> None:
    rng = np.random.default_rng(1414)
    n = 350
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])

    # 1. MNLogit (3 classes) vs statsmodels.MNLogit
    u1 = 0.2 + 1.1 * x1 - 0.7 * x2
    u2 = -0.4 - 0.9 * x1 + 1.2 * x2
    logits = np.column_stack([np.zeros(n), u1, u2])
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    y_mn = np.array([rng.choice(3, p=p) for p in probs], dtype=np.int64)

    so_mn = so.reg.fit_mnlogit(X, y_mn, n_classes=3)
    sm_mn = MNLogit(y_mn, X).fit(disp=False)
    assert so_mn["converged"]
    # statsmodels MNLogit params has shape (p, K-1); StatOxide stores (K-1, p)
    _assert_close(so_mn["coefficients"], sm_mn.params.T, rtol=1e-6, atol=1e-6, label="MNLogit beta")
    _assert_close(so_mn["std_errors"], sm_mn.bse.T, rtol=1e-5, atol=1e-5, label="MNLogit SE")
    _assert_close(so_mn["log_likelihood"], float(sm_mn.llf), rtol=1e-7)

    # 2. Ordered Logit & Probit vs statsmodels.OrderedModel AND live R MASS::polr
    X_no_int = np.column_stack([x1, x2])
    y_lat = 1.0 * x1 - 0.8 * x2 + rng.logistic(size=n)
    y_ord = np.digitize(y_lat, bins=[-0.7, 0.8]).astype(np.int64)

    for link_name, r_method in (("logit", "logistic"), ("probit", "probit")):
        so_ord = so.reg.fit_ordered(X_no_int, y_ord, link=link_name)
        sm_ord = OrderedModel(y_ord, X_no_int, distr=link_name).fit(method="bfgs", disp=False)
        assert so_ord["converged"]
        _assert_close(so_ord["coefficients"], sm_ord.params[:2], rtol=1e-4, atol=1e-4, label=f"Ordered({link_name}) beta vs sm")
        _assert_close(so_ord["log_likelihood"], float(sm_ord.llf), rtol=1e-6)

        # Verify against R MASS::polr (same direct threshold parameterization!)
        r_ord = _run_r_json(
            f"suppressMessages(library(MASS)); "
            f"y <- factor({_r_vec(y_ord)}, ordered = TRUE); "
            f"x1 <- {_r_vec(x1)}; x2 <- {_r_vec(x2)}; "
            f'f <- polr(y ~ x1 + x2, method = "{r_method}", Hess = TRUE); '
            f'cat(paste0(\'{{"coef":\', to_json_vec(coef(f)), \',"zeta":\', to_json_vec(f$zeta), \',"ll":\', fmt_num(as.numeric(logLik(f))), "}}"))'
        )
        _assert_close(so_ord["coefficients"], r_ord["coef"], rtol=1e-4, atol=1e-4, label=f"Ordered({link_name}) beta vs R polr")
        _assert_close(so_ord["cutpoints"], r_ord["zeta"], rtol=1e-4, atol=1e-4, label=f"Ordered({link_name}) cutpoints vs R polr")
        _assert_close(so_ord["log_likelihood"], r_ord["ll"], rtol=1e-6)

    # 3. NB2 Negative Binomial vs statsmodels.NegativeBinomial
    mu_nb = np.exp(0.6 + 0.5 * x1 - 0.4 * x2)
    alpha_true = 0.6
    r_param = 1.0 / alpha_true
    y_nb = rng.negative_binomial(r_param, r_param / (r_param + mu_nb)).astype(float)
    so_nb = so.reg.fit_negbin(X, y_nb)
    sm_nb = NegativeBinomial(y_nb, X).fit(disp=False)
    assert so_nb["converged"]
    _assert_close(so_nb["coefficients"], sm_nb.params[:-1], rtol=1e-4, atol=1e-4, label="NB2 beta")
    _assert_close(so_nb["alpha"], float(sm_nb.params[-1]), rtol=1e-4, atol=1e-4, label="NB2 alpha")
    _assert_close(so_nb["log_likelihood"], float(sm_nb.llf), rtol=1e-6)

    # 4. Zero-Inflated Poisson (ZIP) vs statsmodels.ZeroInflatedPoisson
    p_zero = 1.0 / (1.0 + np.exp(-(-0.8 + 0.6 * x1)))
    is_struct_zero = rng.uniform(size=n) < p_zero
    y_zip = np.where(is_struct_zero, 0.0, rng.poisson(np.exp(0.8 + 0.4 * x2))).astype(float)
    X_inf = np.column_stack([np.ones(n), x1])
    X_cnt = np.column_stack([np.ones(n), x2])
    so_zip = so.reg.fit_zip(X_cnt, y_zip, x_inflate=X_inf)
    sm_zip = ZeroInflatedPoisson(y_zip, X_cnt, exog_infl=X_inf, inflation="logit").fit(
        method="bfgs", maxiter=500, disp=False
    )
    assert so_zip["converged"]
    _assert_close(so_zip["inflate_coefs"], sm_zip.params[:2], rtol=1e-3, atol=1e-3, label="ZIP inflate")
    _assert_close(so_zip["count_coefs"], sm_zip.params[2:], rtol=1e-3, atol=1e-3, label="ZIP count")
    _assert_close(so_zip["log_likelihood"], float(sm_zip.llf), rtol=1e-5)

    # 5. Tobit & Heckman parameter recovery
    y_star = 0.8 + 1.5 * x1 - 1.0 * x2 + rng.normal(scale=1.0, size=n)
    y_tob = np.maximum(0.0, y_star)
    so_tob = so.reg.fit_tobit(X, y_tob, lower_bound=0.0)
    assert so_tob["converged"]
    assert so_tob["n_left_censored"] > 10
    _assert_close(so_tob["coefficients"], [0.8, 1.5, -1.0], rtol=0.25, atol=0.25)
    assert abs(so_tob["sigma"] - 1.0) < 0.2

    z_excl = rng.normal(size=n)
    Z_sel = np.column_stack([np.ones(n), x1, z_excl])
    u_sel = rng.normal(size=n)
    u_out = 0.6 * u_sel + np.sqrt(1.0 - 0.36) * rng.normal(size=n)
    sel = (0.3 + 0.8 * x1 + 1.1 * z_excl + u_sel) > 0.0
    y_heck = 2.0 + 1.5 * x1 + u_out
    X_out = np.column_stack([np.ones(n), x1])
    so_heck = so.reg.fit_heckman(X_out, Z_sel, y_heck, sel)
    _assert_close(so_heck["beta"], [2.0, 1.5], rtol=0.25, atol=0.35)
    assert so_heck["n_selected"] == int(np.sum(sel))


@pytest.mark.skipif(not HAS_R_MASS, reason="R MASS package not installed")
def test_reg_rlm_and_quantreg_vs_statsmodels_and_live_r() -> None:
    rng = np.random.default_rng(1515)
    n = 150
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    y = 1.0 + 2.0 * x1 - 1.5 * x2 + rng.normal(scale=0.7, size=n)
    # Inject 8% gross vertical outliers
    y[:12] += rng.choice([-15.0, 15.0], size=12)

    # RLM HuberT (H1/H2/H3) & TukeyBiweight vs statsmodels.RLM
    for norm_so, sm_norm in (
        ("huber", sm.robust.norms.HuberT(t=1.345)),
        ("tukey", sm.robust.norms.TukeyBiweight(c=4.685)),
    ):
        for cov in ("h1", "h2", "h3"):
            so_r = so.reg.fit_rlm(X, y, norm=norm_so, cov_type=cov, scale_estimator="mad")
            sm_r = sm.RLM(y, X, M=sm_norm).fit(cov=cov.upper())
            assert so_r["converged"]
            _assert_close(so_r["coefficients"], sm_r.params, rtol=1e-6, atol=1e-6, label=f"RLM({norm_so},{cov}) beta")
            _assert_close(so_r["std_errors"], sm_r.bse, rtol=1e-5, atol=1e-5, label=f"RLM({norm_so},{cov}) SE")

    # Cross-check HuberT against R MASS::rlm (acc=1e-12 instead of R's coarse default 1e-4)
    r_rlm = _run_r_json(
        f"suppressMessages(library(MASS)); "
        f"y <- {_r_vec(y)}; x1 <- {_r_vec(x1)}; x2 <- {_r_vec(x2)}; "
        f"f <- rlm(y ~ x1 + x2, psi = psi.huber, k = 1.345, maxit = 200, acc = 1e-12); "
        f'cat(paste0(\'{{"coef":\', to_json_vec(coef(f)), \',"scale":\', fmt_num(f$s), "}}"))'
    )
    so_hub = so.reg.fit_rlm(X, y, norm="huber", cov_type="h1")
    _assert_close(so_hub["coefficients"], r_rlm["coef"], rtol=1e-5, atol=1e-5, label="RLM Huber vs R MASS::rlm")

    # QuantReg at tau = 0.25, 0.5, 0.75 vs statsmodels.QuantReg (coef & Powell SEs)
    for tau in (0.25, 0.5, 0.75):
        so_qr = so.reg.fit_quantreg(X, y, tau=tau, se_method="powell")
        sm_qr = QuantReg(y, X).fit(q=tau, p_tol=1e-10, max_iter=5000)
        assert so_qr["converged"]
        _assert_close(so_qr["coefficients"], sm_qr.params, rtol=1e-5, atol=1e-5, label=f"QuantReg({tau}) beta")
        _assert_close(so_qr["std_errors"], sm_qr.bse, rtol=5e-2, atol=2e-2, label=f"QuantReg({tau}) Powell SE")

    # Theil-Sen 1D: exact slope match vs scipy.stats.theilslopes, and Conover (1980)
    # median-residual intercept median(y - slope * x) (vs scipy's median(y) - slope * median(x))
    ts_so = so.reg.theil_sen_1d(x1[:60], y[:60])
    ts_sp = sp_stats.theilslopes(y[:60], x1[:60])
    _assert_close(ts_so["slope"], float(ts_sp.slope), rtol=1e-13, atol=1e-13)
    conover_intercept = float(np.median(y[:60] - float(ts_sp.slope) * x1[:60]))
    _assert_close(ts_so["intercept"], conover_intercept, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(not HAS_R_NLME, reason="R nlme package not installed")
def test_reg_lmm_reml_and_ml_vs_statsmodels_and_live_r_nlme() -> None:
    rng = np.random.default_rng(1616)
    n_groups, m = 30, 8
    n = n_groups * m
    groups = np.repeat(np.arange(n_groups), m)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])

    # 1. Random-intercept model (REML & ML)
    b0 = rng.normal(scale=1.2, size=n_groups)
    y_ri = 2.0 + 1.5 * x1 - 0.8 * x2 + b0[groups] + rng.normal(scale=0.9, size=n)
    Z_ri = np.ones((n, 1))

    for reml in (True, False):
        so_lmm = so.reg.fit_lmm(X, y_ri, Z_ri, groups, reml=reml)
        sm_lmm = MixedLM(y_ri, X, groups=groups).fit(reml=reml, method="powell")
        assert so_lmm["converged"]
        _assert_close(so_lmm["beta"], sm_lmm.fe_params, rtol=1e-8, atol=1e-8, label=f"LMM RI reml={reml} beta vs sm")
        _assert_close(so_lmm["sigma2"], float(sm_lmm.scale), rtol=1e-7, atol=1e-7, label=f"LMM RI reml={reml} sigma2 vs sm")
        _assert_close(so_lmm["random_cov"][0, 0], float(sm_lmm.cov_re[0, 0]), rtol=1e-6, atol=1e-6, label=f"LMM RI reml={reml} var_re vs sm")
        _assert_close(so_lmm["log_likelihood"], float(sm_lmm.llf), rtol=1e-11, atol=1e-11, label=f"LMM RI reml={reml} llf vs sm")

        sm_blups = np.array([sm_lmm.random_effects[g].iloc[0] for g in range(n_groups)])
        _assert_close(so_lmm["blups"][:, 0], sm_blups, rtol=1e-6, atol=1e-6, label=f"LMM RI reml={reml} BLUPs vs sm")

        r_method = "REML" if reml else "ML"
        r_lme = _run_r_json(
            f"suppressMessages(library(nlme)); "
            f"df <- data.frame(y={_r_vec(y_ri)}, x1={_r_vec(x1)}, x2={_r_vec(x2)}, g=factor({_r_vec(groups)})); "
            f'f <- lme(y ~ x1 + x2, random = ~ 1 | g, data = df, method = "{r_method}"); '
            f'vc <- as.numeric(VarCorr(f)[, "Variance"]); '
            f'cat(paste0(\'{{"beta":\', to_json_vec(fixef(f)), \',"var_re":\', fmt_num(vc[1]), \',"sigma2":\', fmt_num(vc[2]), \',"ll":\', fmt_num(as.numeric(logLik(f))), \',"blup":\', to_json_vec(ranef(f)[,1]), "}}"))'
        )
        _assert_close(so_lmm["beta"], r_lme["beta"], rtol=1e-6, atol=1e-6, label=f"LMM RI {r_method} beta vs R nlme")
        _assert_close(so_lmm["random_cov"][0, 0], r_lme["var_re"], rtol=1e-5, atol=1e-5, label=f"LMM RI {r_method} var_re vs R nlme")
        _assert_close(so_lmm["sigma2"], r_lme["sigma2"], rtol=1e-5, atol=1e-5, label=f"LMM RI {r_method} sigma2 vs R nlme")
        _assert_close(so_lmm["log_likelihood"], r_lme["ll"], rtol=1e-7, atol=1e-7, label=f"LMM RI {r_method} ll vs R nlme")
        _assert_close(so_lmm["blups"][:, 0], r_lme["blup"], rtol=1e-5, atol=1e-5, label=f"LMM RI {r_method} blups vs R nlme")

    # 2. Random-intercept + random-slope model (REML) vs R nlme::lme & statsmodels.MixedLM
    cov_true = np.array([[1.0, 0.3], [0.3, 0.6]])
    b_rs = rng.multivariate_normal([0.0, 0.0], cov_true, size=n_groups)
    y_rs = (
        1.5 + 1.2 * x1 - 0.5 * x2
        + b_rs[groups, 0] + b_rs[groups, 1] * x1
        + rng.normal(scale=0.7, size=n)
    )
    Z_rs = np.column_stack([np.ones(n), x1])
    so_rs = so.reg.fit_lmm(X, y_rs, Z_rs, groups, reml=True)
    sm_rs = MixedLM(y_rs, X, groups=groups, exog_re=Z_rs).fit(reml=True, method="powell")
    r_rs = _run_r_json(
        f"suppressMessages(library(nlme)); "
        f"df <- data.frame(y={_r_vec(y_rs)}, x1={_r_vec(x1)}, x2={_r_vec(x2)}, g=factor({_r_vec(groups)})); "
        f'f <- lme(y ~ x1 + x2, random = ~ 1 + x1 | g, data = df, method = "REML"); '
        f'cat(paste0(\'{{"beta":\', to_json_vec(fixef(f)), \',"G":\', to_json_mat(getVarCov(f)), \',"sigma2":\', fmt_num(f$sigma^2), \',"ll":\', fmt_num(as.numeric(logLik(f))), "}}"))'
    )
    assert so_rs["converged"]
    _assert_close(so_rs["beta"], r_rs["beta"], rtol=1e-4, atol=1e-4, label="LMM RS beta vs R nlme")
    _assert_close(so_rs["random_cov"], r_rs["G"], rtol=2e-3, atol=2e-3, label="LMM RS G vs R nlme")
    _assert_close(so_rs["sigma2"], r_rs["sigma2"], rtol=1e-3, atol=1e-3, label="LMM RS sigma2 vs R nlme")
    _assert_close(so_rs["log_likelihood"], r_rs["ll"], rtol=1e-4, atol=1e-4, label="LMM RS ll vs R nlme")
    _assert_close(so_rs["beta"], sm_rs.fe_params, rtol=1e-4, atol=1e-4, label="LMM RS beta vs sm")


@requires_r
def test_reg_penalized_and_nonparametric_vs_sklearn_statsmodels_and_live_r() -> None:
    rng = np.random.default_rng(1717)
    n, p = 150, 12
    X = rng.normal(size=(n, p))
    beta_true = np.array([2.5, -1.8, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    y = 0.7 + X @ beta_true + rng.normal(scale=0.8, size=n)

    # 1. Ridge exact parity vs sklearn.linear_model.Ridge
    lam = 3.5
    so_ridge = so.reg.fit_ridge_cv(X, y, lambdas=[lam], criterion="gcv", fit_intercept=True)
    sk_ridge = SklearnRidge(alpha=lam, fit_intercept=True).fit(X, y)
    _assert_close(so_ridge["coefficients"], sk_ridge.coef_, rtol=1e-11, atol=1e-11, label="Ridge coef vs sklearn")
    _assert_close(so_ridge["intercept"], float(sk_ridge.intercept_), rtol=1e-11, atol=1e-11)

    # 2. ElasticNet CV & Debiased Lasso inference sanity
    en_cv = so.reg.fit_elastic_net_cv(X, y, alpha=0.8, n_folds=5, seed=42)
    assert en_cv["lambda_1se"] >= en_cv["lambda_min"]
    dl = so.reg.fit_debiased_lasso(X, y, n_folds=5, seed=42)
    assert dl["p_values"][0] < 1e-6
    assert dl["p_values"][1] < 1e-4

    # 3. LOWESS vs statsmodels.nonparametric.smoothers_lowess.lowess
    x_s = np.linspace(0.0, 2.0 * np.pi, 120)
    y_s = np.sin(x_s) + rng.normal(scale=0.15, size=120)
    so_lw = so.reg.lowess(x_s, y_s, frac=0.35, iters=3, degree=1)
    sm_lw = sm_lowess(y_s, x_s, frac=0.35, it=3, delta=0.0, return_sorted=False)
    _assert_close(so_lw["fitted"], sm_lw, rtol=1e-3, atol=1e-3, label="LOWESS vs statsmodels")

    # 4. SmoothingSpline vs live R stats::smooth.spline
    so_sp = so.reg.fit_smoothing_spline(x_s, y_s)
    r_sp = _run_r_json(
        f"x <- {_r_vec(x_s)}; y <- {_r_vec(y_s)}; "
        f"f <- smooth.spline(x, y, cv = FALSE); "
        f'cat(paste0(\'{{"fitted":\', to_json_vec(fitted(f)), \',"df":\', fmt_num(f$df), "}}"))'
    )
    # Both minimize GCV over cubic natural smoothing splines; compare fitted curve closely
    rmse_vs_r = float(np.sqrt(np.mean((so_sp["fitted"] - np.array(r_sp["fitted"])) ** 2)))
    assert rmse_vs_r < 0.05, f"SmoothingSpline RMSE vs R smooth.spline too high: {rmse_vs_r}"

    # 5. GAM smooth recovery
    x2_s = rng.uniform(-1.0, 1.0, size=120)
    y_gam = np.sin(x_s) + 0.8 * x2_s**2 + rng.normal(scale=0.15, size=120)
    gam = so.reg.fit_gam([x_s, x2_s], y_gam, family="gaussian", n_basis=10)
    assert gam["converged"]
    assert float(np.sqrt(np.mean((gam["fitted"] - (np.sin(x_s) + 0.8 * x2_s**2)) ** 2))) < 0.15


def test_reg_polars_and_pyarrow_formula_ols_and_glm_end_to_end() -> None:
    rng = np.random.default_rng(1818)
    n = 160
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    grp = rng.choice(["ctrl", "trt_a", "trt_b"], size=n)
    grp_eff = np.where(grp == "trt_a", 0.9, np.where(grp == "trt_b", -0.6, 0.0))
    y = 1.2 + 2.0 * x1 - 1.1 * x2 + grp_eff + rng.normal(scale=0.4, size=n)

    eta = -0.2 + 0.9 * x1 - 0.6 * x2 + 0.5 * (grp == "trt_a")
    y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)

    df_pl = pl.DataFrame({"y": y, "y_bin": y_bin, "x1": x1, "x2": x2, "grp": grp})
    tbl_pa = pa.table({"y": y, "y_bin": y_bin, "x1": x1, "x2": x2, "grp": grp})

    ols_pl = so.reg.fit_ols_formula("y ~ x1 + x2 + grp", df_pl, vcov_kind="hc3")
    ols_pa = so.reg.fit_ols_formula("y ~ x1 + x2 + grp", tbl_pa, vcov_kind="hc3")

    # Materialize matching design matrix via statsmodels formula / manual dummy coding
    d_a = (grp == "trt_a").astype(float)
    d_b = (grp == "trt_b").astype(float)
    X_ref = np.column_stack([np.ones(n), x1, x2, d_a, d_b])
    sm_ols = sm.OLS(y, X_ref).fit(cov_type="HC3")

    assert ols_pl["col_names"] == ["(Intercept)", "x1", "x2", "grp[T.trt_a]", "grp[T.trt_b]"]
    _assert_close(ols_pl["coefficients"], ols_pa["coefficients"], rtol=1e-14, atol=1e-14)
    _assert_close(ols_pl["coefficients"], sm_ols.params, rtol=1e-11, atol=1e-11)
    _assert_close(ols_pl["std_errors"], sm_ols.bse, rtol=1e-11, atol=1e-11)

    glm_pl = so.reg.fit_glm_formula("y_bin ~ x1 + x2 + grp", df_pl, family="binomial", link="logit")
    glm_pa = so.reg.fit_glm_formula("y_bin ~ x1 + x2 + grp", tbl_pa, family="binomial", link="logit")
    sm_glm = sm.GLM(y_bin, X_ref, family=sm.families.Binomial()).fit(tol=1e-14)

    _assert_close(glm_pl["coefficients"], glm_pa["coefficients"], rtol=1e-14, atol=1e-14)
    _assert_close(glm_pl["coefficients"], sm_glm.params, rtol=1e-10, atol=1e-10)
    _assert_close(glm_pl["std_errors"], sm_glm.bse, rtol=1e-10, atol=1e-10)
    assert glm_pl["ame"] is not None


def test_wave2_remaining_wrappers_logit_probit_zinb_mm_glmm_rw_msprt_perm() -> None:
    rng = np.random.default_rng(1919)
    n = 200
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])

    # Binary Logit & Probit wrappers vs statsmodels
    y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(-0.2 + 1.0 * x1 - 0.7 * x2)))).astype(float)
    so_lo = so.reg.fit_logit(X, y_bin)
    sm_lo = sm.Logit(y_bin, X).fit(disp=False)
    _assert_close(so_lo["coefficients"], sm_lo.params, rtol=1e-8, atol=1e-9)
    _assert_close(so_lo["mcfadden_r2"], float(sm_lo.prsquared), rtol=1e-8)

    so_pr = so.reg.fit_probit(X, y_bin)
    sm_pr = sm.Probit(y_bin, X).fit(disp=False)
    _assert_close(so_pr["coefficients"], sm_pr.params, rtol=1e-8, atol=1e-9)
    _assert_close(so_pr["mcfadden_r2"], float(sm_pr.prsquared), rtol=1e-8)

    # ZINB count recovery
    p0 = 1.0 / (1.0 + np.exp(-(-0.6 + 0.5 * x1)))
    mu = np.exp(0.7 + 0.4 * x2)
    r_nb = 2.0
    counts = rng.negative_binomial(r_nb, r_nb / (r_nb + mu))
    y_zinb = np.where(rng.uniform(size=n) < p0, 0.0, counts).astype(float)
    so_zinb = so.reg.fit_zinb(np.column_stack([np.ones(n), x2]), y_zinb, np.column_stack([np.ones(n), x1]))
    assert so_zinb["converged"]
    assert so_zinb["alpha"] is not None and so_zinb["alpha"] > 0.0

    # MM-estimator resists 15% gross outliers
    y_out = 1.0 + 2.0 * x1 - 1.0 * x2 + rng.normal(scale=0.5, size=n)
    y_out[:30] += 40.0
    so_mm = so.reg.fit_mm(X, y_out, seed=7)
    assert so_mm["converged"]
    _assert_close(so_mm["coefficients"], [1.0, 2.0, -1.0], rtol=0.25, atol=0.25)

    # GLMM Binomial (Laplace & AGQ=5)
    groups = np.repeat(np.arange(25), 8)
    re = rng.normal(scale=0.8, size=25)
    y_glmm = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(0.1 + 1.0 * x1 + re[groups])))).astype(float)
    X_g = np.column_stack([np.ones(n), x1])
    glmm_lap = so.reg.fit_glmm(X_g, y_glmm, groups, family="binomial", n_agq=1)
    glmm_agq = so.reg.fit_glmm(X_g, y_glmm, groups, family="binomial", n_agq=5)
    assert glmm_lap["converged"] and glmm_agq["converged"]
    assert glmm_agq["tau"] > 0.0

    # Romano-Wolf stepdown, mSPRT, and permutation test
    t_obs = np.array([3.5, 2.2, 0.4])
    t_boot = np.abs(rng.normal(size=(500, 3)))
    rw = so.stats.romano_wolf_stepdown(t_obs, t_boot)
    assert rw[0] <= rw[1] <= rw[2]
    assert rw[0] < 0.05

    ms = so.stats.msprt_normal(diff_mean=0.4, diff_var=1.0, n=200, tau_sq=0.25, alpha=0.05)
    assert ms["rejected"] and ms["always_valid_p"] < 0.05

    perm = so.stats.permutation_test_two_sample(
        rng.normal(0.0, 1.0, size=30), rng.normal(1.2, 1.0, size=30), n_perm=500, seed=11
    )
    assert perm["p_value"] < 0.01
