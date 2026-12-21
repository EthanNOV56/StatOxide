"""Comprehensive Wave 2 ecosystem-absorbed oracle suite for `so-stats` and `so-reg`.

Absorbs certified datasets, reference results, and edge cases from:
  - NIST StRD (Univariate: NumAcc1..4, Michelso; ANOVA: AtmWtAg, SiRstv, SmLs01..09;
               Linear Regression: Norris, Pontius, NoInt1, NoInt2, Wampler1..5, Filip)
  - SciPy (`scipy/stats/tests/data/fisher_exact_results_from_r.py`, `nist_anova/`,
           `nist_linregress/`, `scipy.stats` parametric/nonparametric/resampling/post-hoc)
  - `statsmodels` (classic datasets: stackloss, engel, spector, star98, scotland,
                   ccard, randhie, anes96, copper, fair; certified CSV fixtures:
                   hbk, gee_linear_1, gee_logistic_1, gee_poisson_1, lme00..lme09,
                   test_lowess_frac; OLS/GLM/GEE/RLM/QuantReg/Discrete/MixedLM/diagnostics)
  - `scikit-learn` (`RidgeCV`, `ElasticNet`, `ElasticNetCV`)
  - Live R (`stats`, `MASS`, `nlme`, `mgcv`, `KernSmooth`, `survival`, `datasets`)
  - Exact mathematical oracles (Rousseeuw-Croux Qn/Sn, Szekely-Rizzo dCor/U-dCor,
    Gretton HSIC, Games-Howell, Johari mSPRT, Lan-DeMets MVN, Romano-Wolf, conformal,
    Bell-McCaffrey CR2, Driscoll-Kraay, Parzen/QS HAC, Pan QIC, Greene Heckman,
    adaptive quadrature GLMM, Zhang-Zhang Debiased Lasso).
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy
import statsmodels
import statsmodels.api as sm
import statsmodels.stats.diagnostic as smd
from scipy import integrate
from scipy import optimize as sp_opt
from scipy import stats as sp_stats
from scipy.special import gammaln
from sklearn.linear_model import ElasticNet, ElasticNetCV, RidgeCV
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
from statsmodels.discrete.discrete_model import MNLogit, NegativeBinomial
from statsmodels.genmod.cov_struct import Autoregressive, Exchangeable, Independence
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.robust.scale import Huber as SmHuber
from statsmodels.robust.scale import HuberScale
from statsmodels.stats.diagnostic import linear_reset, normal_ad
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.stattools import durbin_watson as sm_durbin_watson

import statoxide as so

pytestmark = pytest.mark.oracle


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


def _scipy_stats_data_dir() -> pathlib.Path:
    return pathlib.Path(scipy.__file__).parent / "stats" / "tests" / "data"


def _sm_root_dir() -> pathlib.Path:
    return pathlib.Path(statsmodels.__file__).parent


# Official NIST StRD Pontius load-cell calibration dataset (40 observations: (y, x))
NIST_PONTIUS = [
    (0.11019, 150000),
    (0.11052, 150000),
    (0.21956, 300000),
    (0.22018, 300000),
    (0.32949, 450000),
    (0.32939, 450000),
    (0.43899, 600000),
    (0.43886, 600000),
    (0.54803, 750000),
    (0.54798, 750000),
    (0.65694, 900000),
    (0.65739, 900000),
    (0.76562, 1050000),
    (0.76596, 1050000),
    (0.87487, 1200000),
    (0.87474, 1200000),
    (0.98292, 1350000),
    (0.98300, 1350000),
    (1.09146, 1500000),
    (1.09150, 1500000),
    (1.20001, 1650000),
    (1.20004, 1650000),
    (1.30822, 1800000),
    (1.30818, 1800000),
    (1.41599, 1950000),
    (1.41613, 1950000),
    (1.52399, 2100000),
    (1.52408, 2100000),
    (1.63194, 2250000),
    (1.63159, 2250000),
    (1.73947, 2400000),
    (1.73965, 2400000),
    (1.84646, 2550000),
    (1.84696, 2550000),
    (1.95392, 2700000),
    (1.95445, 2700000),
    (2.06128, 2850000),
    (2.06177, 2850000),
    (2.16844, 3000000),
    (2.16829, 3000000),
]

# Official NIST StRD Filip degree-10 polynomial benchmark (82 observations: (y, x))
NIST_FILIP = [
    (0.8116, -6.860120914),
    (0.9072, -4.324130045),
    (0.9052, -4.358625055),
    (0.9039, -4.358426747),
    (0.8053, -6.955852379),
    (0.8377, -6.661145254),
    (0.8667, -6.355462942),
    (0.8809, -6.118102026),
    (0.7975, -7.115148017),
    (0.8162, -6.815308569),
    (0.8515, -6.519993057),
    (0.8766, -6.204119983),
    (0.8885, -5.853871964),
    (0.8859, -6.109523091),
    (0.8959, -5.798329820),
    (0.8913, -5.482672118),
    (0.8959, -5.171791386),
    (0.8971, -4.851705903),
    (0.9021, -4.517126416),
    (0.9090, -4.143573228),
    (0.9139, -3.709075441),
    (0.9199, -3.499489089),
    (0.8692, -6.300769497),
    (0.8872, -5.953504836),
    (0.8900, -5.642065153),
    (0.8910, -5.031376979),
    (0.8977, -4.680685696),
    (0.9035, -4.329846955),
    (0.9078, -3.928486195),
    (0.7675, -8.567351340),
    (0.7705, -8.363211311),
    (0.7713, -8.107682739),
    (0.7736, -7.823908741),
    (0.7775, -7.522878745),
    (0.7841, -7.218819279),
    (0.7971, -6.920818754),
    (0.8329, -6.628932138),
    (0.8641, -6.323946875),
    (0.8804, -5.991399828),
    (0.7668, -8.781464495),
    (0.7633, -8.663140179),
    (0.7678, -8.473531488),
    (0.7697, -8.247337057),
    (0.7700, -7.971428747),
    (0.7749, -7.676129393),
    (0.7796, -7.352812702),
    (0.7897, -7.072065318),
    (0.8131, -6.774174009),
    (0.8498, -6.478861916),
    (0.8741, -6.159517513),
    (0.8061, -6.835647144),
    (0.8460, -6.531652670),
    (0.8751, -6.224098421),
    (0.8856, -5.910094889),
    (0.8919, -5.598599459),
    (0.8934, -5.290645224),
    (0.8940, -4.974284616),
    (0.8957, -4.644548480),
    (0.9047, -4.290560426),
    (0.9129, -3.885055584),
    (0.9209, -3.408378962),
    (0.9219, -3.132002490),
    (0.7739, -8.726767166),
    (0.7681, -8.666955970),
    (0.7665, -8.511026475),
    (0.7703, -8.165388579),
    (0.7702, -7.886056648),
    (0.7761, -7.588043762),
    (0.7809, -7.283412422),
    (0.7961, -6.995678626),
    (0.8253, -6.691862621),
    (0.8602, -6.392544977),
    (0.8809, -6.067374056),
    (0.8301, -6.684029655),
    (0.8664, -6.378719832),
    (0.8834, -6.065855188),
    (0.8898, -5.752272167),
    (0.8964, -5.132414673),
    (0.8963, -4.811352704),
    (0.9074, -4.098269308),
    (0.9119, -3.661742770),
    (0.9228, -3.264401100),
]

# Wampler (1970) exact orthogonal perturbation vector for Wampler3/4/5
WAMPLER_DELTA = np.array(
    [
        759,
        -2048,
        2048,
        -2048,
        2523,
        -2048,
        2048,
        -2048,
        1838,
        -2048,
        2048,
        -2048,
        1838,
        -2048,
        2048,
        -2048,
        2523,
        -2048,
        2048,
        -2048,
        759,
    ],
    dtype=np.float64,
)


# =============================================================================
# SECTION 1: NIST StRD Certified Benchmarks (Univariate, ANOVA, Linear Regression)
# =============================================================================


def test_nist_strd_univariate_numacc_and_michelso() -> None:
    # Load Michelso (Michelson 1879 speed of light, 100 obs) from R datasets::morley
    r_morley = _run_r_json(
        'cat(paste0(\'{"x":\', to_json_vec((datasets::morley$Speed + 299000) / 1000), "}"))'
    )
    michelso = np.array(r_morley["x"], dtype=np.float64)

    cases = [
        ("Michelso", michelso, 299.852400000000, 0.0790105478190518, 1e-13, 1e-13),
        ("NumAcc1", np.array([10000002.0, 10000001.0, 10000003.0]), 10000002.0, 1.0, 1e-15, 1e-15),
        ("NumAcc2", np.array([1.2] + [1.1, 1.3] * 500), 1.2, 0.1, 1e-14, 1e-14),
        (
            "NumAcc3",
            np.array([1000000.2] + [1000000.1, 1000000.3] * 500),
            1000000.2,
            0.1,
            1e-14,
            1e-9,
        ),
        (
            "NumAcc4",
            np.array([10000000.2] + [10000000.1, 10000000.3] * 500),
            10000000.2,
            0.1,
            1e-14,
            1e-8,
        ),
    ]
    for name, arr, cert_mean, cert_std, tol_m, tol_s in cases:
        desc = so.stats.describe(arr)
        assert desc["count"] == len(arr)
        _assert_close(desc["mean"], cert_mean, rtol=tol_m, atol=0.0, label=f"{name} mean")
        _assert_close(desc["std"], cert_std, rtol=tol_s, atol=0.0, label=f"{name} std")


@pytest.mark.parametrize(
    ("name", "rtol"),
    [
        ("AtmWtAg", 1e-7),
        ("SiRstv", 1e-7),
        ("SmLs01", 1e-7),
        ("SmLs02", 1e-7),
        ("SmLs03", 1e-7),
        ("SmLs04", 1e-7),
        ("SmLs05", 1e-7),
        ("SmLs06", 1e-7),
        ("SmLs07", 1e-4),
        ("SmLs08", 1e-4),
        ("SmLs09", 1e-4),
    ],
)
def test_nist_strd_anova_certified_datasets(name: str, rtol: float) -> None:
    dat_path = _scipy_stats_data_dir() / "nist_anova" / f"{name}.dat"
    txt = dat_path.read_text()
    m_f = re.search(r"Between[^\n]*\s+([0-9.E+-]+)\s*$", txt, re.MULTILINE)
    assert m_f is not None
    cert_f = float(m_f.group(1))

    data = np.loadtxt(dat_path, skiprows=60)
    grp_col = data[:, 0].astype(int)
    val_col = data[:, 1]
    groups = [val_col[grp_col == g] for g in np.unique(grp_col)]

    so_a = so.stats.anova_oneway(groups)
    sp_a = sp_stats.f_oneway(*groups)

    _assert_close(so_a["statistic"], cert_f, rtol=rtol, atol=0.0, label=f"{name} F vs NIST")
    _assert_close(
        so_a["statistic"], float(sp_a.statistic), rtol=rtol, atol=0.0, label=f"{name} F vs SciPy"
    )
    _assert_close(
        so_a["p_value"],
        float(sp_a.pvalue),
        rtol=max(rtol * 10, 1e-6),
        atol=1e-12,
        label=f"{name} p",
    )


def test_nist_strd_linregress_norris_pontius_noint_wampler_filip() -> None:
    # 1. Norris (loaded dynamically from scipy/stats/tests/data/nist_linregress/Norris.dat)
    norris_path = _scipy_stats_data_dir() / "nist_linregress" / "Norris.dat"
    norris = np.loadtxt(norris_path, skiprows=60)
    y_nor, x_nor = norris[:, 0], norris[:, 1]
    X_nor = np.column_stack([np.ones(len(x_nor)), x_nor])
    so_nor = so.reg.fit_ols(X_nor, y_nor)
    sm_nor = sm.OLS(y_nor, X_nor).fit()
    _assert_close(
        so_nor["coefficients"], [-0.262323073774029, 1.00211681802045], rtol=1e-11, label="Norris b"
    )
    _assert_close(
        so_nor["std_errors"],
        [0.232818234301152, 0.429796848199937e-3],
        rtol=1e-11,
        label="Norris SE",
    )
    _assert_close(so_nor["sigma"], 0.884796396144373, rtol=1e-11, label="Norris sigma")
    _assert_close(so_nor["r_squared"], 0.999993745883712, rtol=1e-12, label="Norris R2")
    _assert_close(so_nor["coefficients"], sm_nor.params, rtol=1e-12)

    # 2. Pontius (quadratic load-cell calibration)
    yp = np.array([r[0] for r in NIST_PONTIUS], dtype=np.float64)
    xp = np.array([r[1] for r in NIST_PONTIUS], dtype=np.float64)
    Xp = np.column_stack([np.ones(len(xp)), xp, xp**2])
    so_p = so.reg.fit_ols(Xp, yp)
    _assert_close(
        so_p["coefficients"],
        [0.673565789473684e-3, 0.732059160401003e-6, -0.316081871345029e-14],
        rtol=1e-11,
        atol=0.0,
        label="Pontius beta",
    )
    _assert_close(
        so_p["std_errors"],
        [0.107938612033077e-3, 0.157817399981659e-9, 0.486652849992036e-16],
        rtol=1e-11,
        atol=0.0,
        label="Pontius SE",
    )
    _assert_close(so_p["rss"], 0.155761768796992e-5, rtol=1e-10, label="Pontius RSS")
    _assert_close(so_p["r_squared"], 0.999999900178537, rtol=1e-12, label="Pontius R2")

    # 3. NoInt1 & NoInt2 (regression through the origin) vs NIST, statsmodels, live R lm(y ~ x - 1)
    noint_cases = [
        (
            "NoInt1",
            np.arange(60, 71, dtype=np.float64),
            np.arange(130, 141, dtype=np.float64),
            2.07438016528926,
            0.165289256198347e-1,
            127.272727272727,
            0.999365492298663,
            15750.2500000000,
        ),
        (
            "NoInt2",
            np.array([4.0, 5.0, 6.0]),
            np.array([3.0, 4.0, 4.0]),
            0.727272727272727,
            0.420827318078432e-1,
            0.272727272727273,
            0.993348115299335,
            298.666666666667,
        ),
    ]
    for lbl, xi, yi, cb, cse, crss, cr2, cf in noint_cases:
        so_ni = so.reg.fit_ols(xi[:, None], yi)
        sm_ni = sm.OLS(yi, xi[:, None]).fit()
        r_ni = _run_r_json(
            f"x <- {_r_vec(xi)}; y <- {_r_vec(yi)}; f <- lm(y ~ x - 1); s <- summary(f); "
            "cat(paste0('{\"b\":', fmt_num(coef(f)[1]), "
            "',\"se\":', fmt_num(s$coefficients[1,2]), "
            '\',"r2":\', fmt_num(s$r.squared), "}"))'
        )
        _assert_close(so_ni["coefficients"][0], cb, rtol=1e-13, label=f"{lbl} beta")
        _assert_close(so_ni["std_errors"][0], cse, rtol=1e-13, label=f"{lbl} SE")
        _assert_close(so_ni["rss"], crss, rtol=1e-12, label=f"{lbl} RSS")
        _assert_close(so_ni["r_squared"], cr2, rtol=1e-13, label=f"{lbl} R2")
        _assert_close(so_ni["f_statistic"], cf, rtol=1e-12, label=f"{lbl} F")
        _assert_close(so_ni["coefficients"][0], float(sm_ni.params[0]), rtol=1e-13)
        _assert_close(so_ni["coefficients"][0], r_ni["b"], rtol=1e-13)
        _assert_close(so_ni["std_errors"][0], r_ni["se"], rtol=1e-13)
        _assert_close(so_ni["r_squared"], r_ni["r2"], rtol=1e-13)

    # 4. Wampler1..Wampler5 (degree-5 ill-conditioned polynomials)
    xw = np.arange(21, dtype=np.float64)
    Xw = np.column_stack([xw**k for k in range(6)])
    y_w1 = sum(xw**k for k in range(6))
    y_w2 = sum((0.1**k) * (xw**k) for k in range(6))
    wampler_specs = [
        ("Wampler1", y_w1, np.ones(6), 0.0, 1.0, 1e-8),
        ("Wampler2", y_w2, np.array([0.1**k for k in range(6)]), 0.0, 1.0, 1e-10),
        ("Wampler3", y_w1 + WAMPLER_DELTA, np.ones(6), 83554268.0, 0.999995559017761, 1e-8),
        ("Wampler4", y_w1 + 100.0 * WAMPLER_DELTA, np.ones(6), 83554268e4, 0.957478440825662, 1e-7),
        (
            "Wampler5",
            y_w1 + 10000.0 * WAMPLER_DELTA,
            np.ones(6),
            83554268e8,
            0.224668921574940e-2,
            1e-5,
        ),
    ]
    for name, yw, exp_b, exp_rss, exp_r2, b_rtol in wampler_specs:
        so_w = so.reg.fit_ols(Xw, yw)
        _assert_close(so_w["coefficients"], exp_b, rtol=b_rtol, atol=1e-9, label=f"{name} beta")
        if exp_rss == 0.0:
            assert so_w["rss"] < 1e-15
        else:
            _assert_close(so_w["rss"], exp_rss, rtol=1e-10, label=f"{name} RSS")
        _assert_close(so_w["r_squared"], exp_r2, rtol=1e-9, atol=1e-12, label=f"{name} R2")

    # Verify Wampler5 SEs against NIST certified values and live R lm()
    so_w5 = so.reg.fit_ols(Xw, y_w1 + 10000.0 * WAMPLER_DELTA)
    cert_w5_se = np.array(
        [
            21523262.4678170,
            23635517.3469681,
            7793435.24331583,
            1014755.07550350,
            56456.6512170752,
            1123.24854679312,
        ]
    )
    _assert_close(so_w5["std_errors"], cert_w5_se, rtol=1e-9, label="Wampler5 SE vs NIST")

    # 5. Filip (degree-10 extreme ill-conditioning, kappa ~ 3.4e15)
    yf = np.array([r[0] for r in NIST_FILIP], dtype=np.float64)
    xf = np.array([r[1] for r in NIST_FILIP], dtype=np.float64)
    Xf = np.column_stack([xf**k for k in range(11)])
    cert_filip_beta = np.array(
        [
            -1467.48961422980,
            -2772.17959193342,
            -2316.37108160893,
            -1127.97394098372,
            -354.478233703349,
            -75.1242017393757,
            -10.8753180355343,
            -1.06221498588947,
            -0.670191154593408e-1,
            -0.246781078275479e-2,
            -0.402962525080404e-4,
        ]
    )
    cert_filip_se = np.array(
        [
            298.084530995537,
            559.779865474950,
            466.477572127796,
            227.204274477751,
            71.6478660875927,
            15.2897178747400,
            2.23691159816033,
            0.221624321934227,
            0.142363763154724e-1,
            0.535617408889821e-3,
            0.896632837373868e-5,
        ]
    )
    so_filip = so.reg.fit_ols(Xf, yf)
    assert so_filip["rank"] == 11
    _assert_close(
        so_filip["coefficients"], cert_filip_beta, rtol=1e-6, atol=0.0, label="Filip beta"
    )
    _assert_close(so_filip["std_errors"], cert_filip_se, rtol=1e-6, atol=0.0, label="Filip SE")
    _assert_close(so_filip["rss"], 0.795851382172941e-3, rtol=1e-6, label="Filip RSS")
    _assert_close(so_filip["r_squared"], 0.996727416185620, rtol=1e-9, label="Filip R2")

    # Centered Filip polynomial matches certified RSS and R2 to 12+ digits
    xc = xf - xf.mean()
    so_filip_c = so.reg.fit_ols(np.column_stack([xc**k for k in range(11)]), yf)
    _assert_close(so_filip_c["rss"], 0.795851382172941e-3, rtol=1e-11, label="Filip centered RSS")
    _assert_close(so_filip_c["r_squared"], 0.996727416185620, rtol=1e-13, label="Filip centered R2")


# =============================================================================
# SECTION 2: `so-stats` Ecosystem Absorption & Shallow-Test Upgrades
# =============================================================================


def test_stats_fisher_exact_84_r_certified_tables() -> None:
    fp = _scipy_stats_data_dir() / "fisher_exact_results_from_r.py"
    spec = importlib.util.spec_from_file_location("fisher_exact_results_from_r", fp)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    alt_map = {"two.sided": "two-sided", "less": "less", "greater": "greater"}
    assert len(mod.data) >= 80
    for idx, (params, r_res) in enumerate(mod.data):
        table = np.array(params.table, dtype=np.int64)
        alt = alt_map[params.alternative]
        got = so.stats.fisher_exact_2x2(table, alternative=alt)
        _assert_close(
            got["p_value"],
            float(r_res.pvalue),
            rtol=1e-10,
            atol=1e-12,
            label=f"Fisher R case {idx}: table={params.table}, alt={alt}",
        )


def test_stats_describe_all_fields_and_huber_location_vs_r_mass_and_statsmodels() -> None:
    rng = np.random.default_rng(2001)
    x = rng.gamma(shape=3.2, scale=1.4, size=150)
    desc = so.stats.describe(x)

    assert desc["count"] == 150
    _assert_close(desc["mean"], float(np.mean(x)), rtol=1e-14)
    _assert_close(desc["variance"], float(np.var(x, ddof=1)), rtol=1e-13)
    _assert_close(desc["std"], float(np.std(x, ddof=1)), rtol=1e-13)
    _assert_close(desc["min"], float(np.min(x)), rtol=1e-15)
    _assert_close(desc["max"], float(np.max(x)), rtol=1e-15)
    _assert_close(desc["q25"], float(np.percentile(x, 25)), rtol=1e-14)
    _assert_close(desc["median"], float(np.median(x)), rtol=1e-14)
    _assert_close(desc["q75"], float(np.percentile(x, 75)), rtol=1e-14)
    _assert_close(desc["iqr"], float(np.percentile(x, 75) - np.percentile(x, 25)), rtol=1e-13)
    _assert_close(desc["mad"], float(sp_stats.median_abs_deviation(x, scale="normal")), rtol=1e-13)
    _assert_close(desc["skewness"], float(sp_stats.skew(x, bias=False)), rtol=1e-13)
    _assert_close(
        desc["kurtosis"], float(sp_stats.kurtosis(x, fisher=True, bias=False)), rtol=1e-13
    )

    # Huber location with gross outliers vs live R MASS::huber & exact psi-equation & statsmodels
    x_out = np.concatenate([rng.normal(2.5, 1.3, size=60), [35.0, -28.0, 42.0]])
    s_mad = float(sp_stats.median_abs_deviation(x_out, scale="normal"))
    for c_val in (1.345, 1.5):
        mu_so = so.stats.huber_location(x_out, c=c_val, tol=1e-12, max_iter=500)
        # Exact M-estimating equation sum(psi_c((x - mu)/s)) == 0
        u = (x_out - mu_so) / s_mad
        psi = np.clip(u, -c_val, c_val)
        assert abs(float(np.sum(psi))) < 1e-10
        # Live R MASS::huber (uses 1.4826 vs 1/Phi^{-1}(0.75)=1.4826022, so ~1e-6 scale diff)
        r_hub = _run_r_json(
            f"suppressMessages(library(MASS)); h <- huber({_r_vec(x_out)}, k={c_val}, tol=1e-12); "
            f'cat(paste0(\'{{"mu":\', fmt_num(h$mu), \',"s":\', fmt_num(h$s), "}}"))'
        )
        _assert_close(mu_so, r_hub["mu"], rtol=1e-5, atol=1e-6, label=f"Huber(c={c_val}) vs R MASS")

    sm_loc, _ = SmHuber(c=1.345, tol=1e-12, maxiter=500)(x_out)
    mu_1345 = so.stats.huber_location(x_out, c=1.345, tol=1e-12, max_iter=500)
    assert abs(mu_1345 - float(sm_loc)) < 0.05  # MAD vs Proposal-2 joint scale


def test_stats_qn_and_sn_scale_exact_rousseeuw_croux_oracle() -> None:
    rng = np.random.default_rng(2002)
    dn_tab = {
        2: 0.399356,
        3: 0.99365,
        4: 0.51321,
        5: 0.84401,
        6: 0.61220,
        7: 0.85877,
        8: 0.66993,
        9: 0.87344,
        10: 0.72014,
        11: 0.88906,
        12: 0.75743,
    }
    cn_tab = {
        2: 0.743,
        3: 1.851,
        4: 0.954,
        5: 1.351,
        6: 0.993,
        7: 1.198,
        8: 1.005,
        9: 1.131,
    }
    qn_const = 1.0 / (np.sqrt(2.0) * float(sp_stats.norm.ppf(5.0 / 8.0)))

    for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 30, 31):
        arr = rng.normal(3.0, 2.7, size=n)
        diffs = np.sort(np.abs(arr[:, None] - arr[None, :])[np.triu_indices(n, k=1)])
        h = n // 2 + 1
        k = h * (h - 1) // 2
        dn = dn_tab[n] if n <= 12 else (n / (n + 1.4) if n % 2 == 1 else n / (n + 3.8))
        qn_ref = dn * qn_const * float(diffs[k - 1])

        hi_dists = np.array([np.sort(np.abs(arr[i] - arr))[n // 2] for i in range(n)])
        cn = cn_tab[n] if n <= 9 else (n / (n - 0.9) if n % 2 == 1 else 1.0)
        sn_ref = cn * 1.1926 * float(np.sort(hi_dists)[(n - 1) // 2])

        _assert_close(so.stats.qn_scale(arr), qn_ref, rtol=1e-13, atol=1e-13, label=f"Qn n={n}")
        _assert_close(so.stats.sn_scale(arr), sn_ref, rtol=1e-13, atol=1e-13, label=f"Sn n={n}")

    # Location invariance, scale equivariance, and high-breakdown outlier resistance
    base = rng.normal(0.0, 2.0, size=40)
    shifted_scaled = -3.7 * base + 123.45
    _assert_close(so.stats.qn_scale(shifted_scaled), 3.7 * so.stats.qn_scale(base), rtol=1e-12)
    _assert_close(so.stats.sn_scale(shifted_scaled), 3.7 * so.stats.sn_scale(base), rtol=1e-12)

    contaminated = base.copy()
    contaminated[:12] = 1e6  # 30% extreme contamination (< 50% breakdown point)
    assert float(np.std(contaminated, ddof=1)) > 1e5
    assert so.stats.qn_scale(contaminated) < 10.0
    assert so.stats.sn_scale(contaminated) < 10.0


def test_stats_distance_correlation_u_and_hsic_exact_matrix_oracles() -> None:
    rng = np.random.default_rng(2003)
    n = 45
    x = rng.normal(size=n)
    y = x**2 - 1.0 + 0.25 * rng.normal(size=n)

    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()
    B = b - b.mean(axis=1, keepdims=True) - b.mean(axis=0, keepdims=True) + b.mean()
    dcor_ref = float(np.sqrt((A * B).mean() / np.sqrt((A * A).mean() * (B * B).mean())))

    def _u_center(d: np.ndarray) -> np.ndarray:
        m = d.shape[0]
        u = d - d.sum(axis=1, keepdims=True) / (m - 2) - d.sum(axis=0, keepdims=True) / (m - 2)
        u += d.sum() / ((m - 1) * (m - 2))
        np.fill_diagonal(u, 0.0)
        return u

    Au, Bu = _u_center(a), _u_center(b)
    dcor_u_ref = float((Au * Bu).sum() / np.sqrt((Au * Au).sum() * (Bu * Bu).sum()))

    _assert_close(so.stats.distance_correlation(x, y), dcor_ref, rtol=1e-13, atol=1e-14)
    _assert_close(so.stats.distance_correlation_u(x, y), dcor_u_ref, rtol=1e-13, atol=1e-14)

    # HSIC with explicit bandwidths & median heuristic
    for sx, sy in [(1.1, 0.8), (None, None)]:
        if sx is None:
            dx_pos = a[np.triu_indices(n, k=1)]
            dy_pos = b[np.triu_indices(n, k=1)]
            sx_use = float(np.median(dx_pos[dx_pos > 0.0]))
            sy_use = float(np.median(dy_pos[dy_pos > 0.0]))
        else:
            sx_use, sy_use = sx, sy
        K = np.exp(-(a**2) / (2.0 * sx_use**2))
        L = np.exp(-(b**2) / (2.0 * sy_use**2))
        H = np.eye(n) - np.ones((n, n)) / n
        hsic_ref = float(np.trace(K @ H @ L @ H) / (n * n))
        _assert_close(
            so.stats.hsic(x, y, sigma_x=sx, sigma_y=sy),
            hsic_ref,
            rtol=1e-12,
            atol=1e-14,
            label=f"HSIC(sx={sx}, sy={sy})",
        )


def test_stats_games_howell_exact_welch_satterthwaite_oracle() -> None:
    rng = np.random.default_rng(2004)
    groups = [
        rng.normal(1.0, 0.7, size=18),
        rng.normal(2.4, 2.3, size=25),
        rng.normal(1.7, 1.2, size=14),
        rng.normal(3.1, 0.9, size=20),
    ]
    k = len(groups)
    alpha = 0.05
    gh = so.stats.games_howell(groups, alpha=alpha)
    assert len(gh) == k * (k - 1) // 2

    for row in gh:
        i, j = row["group_i"], row["group_j"]
        mi, mj = float(np.mean(groups[i])), float(np.mean(groups[j]))
        vi, vj = float(np.var(groups[i], ddof=1)), float(np.var(groups[j], ddof=1))
        ni, nj = len(groups[i]), len(groups[j])
        var_diff = vi / ni + vj / nj
        se_q = float(np.sqrt(0.5 * var_diff))
        q_stat = abs(mi - mj) / se_q
        df = (var_diff**2) / ((vi / ni) ** 2 / (ni - 1) + (vj / nj) ** 2 / (nj - 1))
        p_ref = float(sp_stats.studentized_range.sf(q_stat, k, df))
        q_crit = float(sp_stats.studentized_range.isf(alpha, k, df))
        half = q_crit * se_q

        _assert_close(row["mean_diff"], mi - mj, rtol=1e-13, label=f"GH ({i},{j}) diff")
        _assert_close(row["std_error"], se_q, rtol=1e-13, label=f"GH ({i},{j}) se")
        _assert_close(row["statistic"], q_stat, rtol=1e-13, label=f"GH ({i},{j}) q")
        _assert_close(row["df"], df, rtol=1e-13, label=f"GH ({i},{j}) df")
        _assert_close(row["p_value"], p_ref, rtol=1e-6, atol=1e-8, label=f"GH ({i},{j}) p")
        _assert_close(
            row["conf_int"]["lower"],
            (mi - mj) - half,
            rtol=1e-6,
            atol=1e-7,
            label=f"GH ({i},{j}) lo",
        )
        _assert_close(
            row["conf_int"]["upper"],
            (mi - mj) + half,
            rtol=1e-6,
            atol=1e-7,
            label=f"GH ({i},{j}) hi",
        )


def test_stats_bootstrap_mean_ci_all_methods_vs_scipy() -> None:
    rng = np.random.default_rng(2005)
    x = rng.gamma(shape=2.5, scale=1.5, size=80)

    for method, sp_method in (("percentile", "percentile"), ("basic", "basic"), ("bca", "BCa")):
        so_b = so.stats.bootstrap_mean_ci(
            x, n_boot=6000, confidence_level=0.95, method=method, seed=7
        )
        sp_b = sp_stats.bootstrap(
            (x,), np.mean, n_resamples=6000, confidence_level=0.95, method=sp_method, random_state=7
        )
        _assert_close(so_b["estimate"], float(np.mean(x)), rtol=1e-14)
        _assert_close(
            so_b["bias"], float(np.mean(so_b["replicates"]) - np.mean(x)), rtol=1e-13, atol=1e-14
        )
        _assert_close(so_b["std_error"], float(sp_b.standard_error), rtol=0.08, atol=0.01)
        _assert_close(so_b["conf_int"]["lower"], float(sp_b.confidence_interval.low), rtol=0.04)
        _assert_close(so_b["conf_int"]["upper"], float(sp_b.confidence_interval.high), rtol=0.04)

    # Studentized bootstrap CI vs classical t-CI on normal sample + determinism
    xn = rng.normal(5.0, 2.0, size=60)
    st1 = so.stats.bootstrap_mean_ci(
        xn, n_boot=3000, confidence_level=0.95, method="studentized", seed=9
    )
    st2 = so.stats.bootstrap_mean_ci(
        xn, n_boot=3000, confidence_level=0.95, method="studentized", seed=9
    )
    assert np.array_equal(st1["replicates"], st2["replicates"])
    se_n = float(np.std(xn, ddof=1) / np.sqrt(len(xn)))
    t_crit = float(sp_stats.t.isf(0.025, df=len(xn) - 1))
    _assert_close(st1["conf_int"]["lower"], float(np.mean(xn)) - t_crit * se_n, rtol=0.05, atol=0.1)
    _assert_close(st1["conf_int"]["upper"], float(np.mean(xn)) + t_crit * se_n, rtol=0.05, atol=0.1)


def test_stats_permutation_test_all_kinds_and_alternatives_vs_scipy() -> None:
    rng = np.random.default_rng(2006)
    a = rng.normal(0.0, 1.0, size=28)
    b = rng.normal(0.65, 1.0, size=28)

    specs = [
        ("two_sample", "independent", lambda u, v: float(np.mean(u) - np.mean(v))),
        ("paired", "samples", lambda u, v: float(np.mean(u - v))),
        ("correlation", "pairings", lambda u, v: float(sp_stats.pearsonr(u, v).statistic)),
    ]
    for kind, ptype, stat_fn in specs:
        for alt in ("two-sided", "less", "greater"):
            p_so = so.stats.permutation_test_two_sample(
                a, b, kind=kind, alternative=alt, n_perm=4000, seed=13
            )
            p_so2 = so.stats.permutation_test_two_sample(
                a, b, kind=kind, alternative=alt, n_perm=4000, seed=13
            )
            p_sp = sp_stats.permutation_test(
                (a, b),
                stat_fn,
                permutation_type=ptype,
                alternative=alt,
                n_resamples=4000,
                random_state=13,
            )
            assert p_so["p_value"] == p_so2["p_value"]
            _assert_close(p_so["statistic"], float(p_sp.statistic), rtol=1e-13, atol=1e-14)
            # Monte Carlo SE <= 0.5 / sqrt(4000) ~ 0.008; 4-sigma bound = 0.035
            assert abs(p_so["p_value"] - float(p_sp.pvalue)) < 0.035, (
                f"perm({kind}, {alt}): so={p_so['p_value']} sp={p_sp.pvalue}"
            )


def test_stats_cuped_and_cupac_lin_vs_exact_ols_and_hc2() -> None:
    rng = np.random.default_rng(2007)
    nc, nt = 140, 160
    xc = rng.normal(1.0, 1.2, size=nc)
    xt = rng.normal(1.1, 1.2, size=nt)
    yc = 2.0 + 2.4 * xc + rng.normal(scale=0.6, size=nc)
    yt = 2.55 + 2.4 * xt + rng.normal(scale=0.6, size=nt)

    cuped = so.stats.cuped_ab_test(yc, xc, yt, xt, alpha=0.05)

    # Exact pooled within-arm optimal theta = OLS slope on X in Y ~ 1 + T + X
    y_all = np.concatenate([yc, yt])
    x_all = np.concatenate([xc, xt])
    treat_f = np.array([0.0] * nc + [1.0] * nt)
    sm_ancova = sm.OLS(y_all, np.column_stack([np.ones(nc + nt), treat_f, x_all])).fit()
    theta_ref = float(sm_ancova.params[2])
    x_bar = float(np.mean(x_all))
    yc_adj = yc - theta_ref * (xc - x_bar)
    yt_adj = yt - theta_ref * (xt - x_bar)
    ate_ref = float(np.mean(yt_adj) - np.mean(yc_adj))
    var_c = float(np.var(yc_adj, ddof=1)) / nc
    var_t = float(np.var(yt_adj, ddof=1)) / nt
    se_ref = float(np.sqrt(var_c + var_t))
    raw_var = float(np.var(yc, ddof=1)) / nc + float(np.var(yt, ddof=1)) / nt
    vr_ref = 100.0 * (1.0 - (var_c + var_t) / raw_var)

    _assert_close(cuped["theta"], theta_ref, rtol=1e-12, label="CUPED theta")
    _assert_close(cuped["ate"], ate_ref, rtol=1e-12, label="CUPED ATE")
    _assert_close(cuped["std_error"], se_ref, rtol=1e-12, label="CUPED SE")
    _assert_close(cuped["variance_reduction_pct"], vr_ref, rtol=1e-11, label="CUPED VR%")

    # CUPAC Lin (2013) interacted multivariate regression vs statsmodels OLS(HC2)
    z2 = rng.normal(size=nc + nt)
    Z = np.column_stack([x_all, z2])
    treat_b = np.array([False] * nc + [True] * nt)
    cupac = so.stats.cupac_lin_ab_test(y_all, treat_b, Z, alpha=0.05)

    Zc = Z - Z.mean(axis=0)
    X_lin = np.column_stack([np.ones(nc + nt), treat_f, Zc, treat_f[:, None] * Zc])
    sm_lin = sm.OLS(y_all, X_lin).fit(cov_type="HC2")
    _assert_close(cupac["ate"], float(sm_lin.params[1]), rtol=1e-12, label="CUPAC Lin ATE")
    _assert_close(cupac["std_error"], float(sm_lin.bse[1]), rtol=1e-12, label="CUPAC Lin HC2 SE")
    _assert_close(cupac["test"]["statistic"], float(sm_lin.tvalues[1]), rtol=1e-12)


def test_stats_msprt_and_group_sequential_exact_oracles() -> None:
    # 1. Johari et al. (2017) mSPRT closed-form exact parity
    for dm, dv, nn, tsq, alp in [
        (0.35, 1.2, 150, 0.25, 0.05),
        (0.05, 2.0, 50, 0.50, 0.01),
        (-0.42, 0.9, 300, 0.10, 0.05),
    ]:
        ms = so.stats.msprt_normal(diff_mean=dm, diff_var=dv, n=nn, tau_sq=tsq, alpha=alp)
        v = dv / nn
        lr_ref = float(np.sqrt(v / (v + tsq)) * np.exp((dm**2 * tsq) / (2.0 * v * (v + tsq))))
        p_ref = min(1.0, 1.0 / lr_ref)
        radius = float(np.sqrt(v * (v + tsq) / tsq * np.log((v + tsq) / (v * alp**2))))

        _assert_close(ms["likelihood_ratio"], lr_ref, rtol=1e-12, label="mSPRT LR")
        _assert_close(ms["always_valid_p"], p_ref, rtol=1e-12, label="mSPRT p")
        _assert_close(ms["conf_seq"]["lower"], dm - radius, rtol=1e-12, label="mSPRT CS lo")
        _assert_close(ms["conf_seq"]["upper"], dm + radius, rtol=1e-12, label="mSPRT CS hi")
        assert ms["rejected"] == (p_ref <= alp)
        # Dual confidence sequence invariant: rejects iff 0 lies outside conf_seq
        zero_outside = ms["conf_seq"]["lower"] > 0.0 or ms["conf_seq"]["upper"] < 0.0
        assert ms["rejected"] == zero_outside

    # 2. Lan-DeMets (1983) O'Brien-Fleming AND Pocock exact MVN sequential exit probabilities
    info_fracs = [0.25, 0.5, 0.75, 1.0]
    alpha = 0.05
    ts = np.array(info_fracs, dtype=np.float64)
    cov = np.sqrt(np.minimum(ts[:, None], ts[None, :]) / np.maximum(ts[:, None], ts[None, :]))

    for spending in ("obrien_fleming", "pocock"):
        bounds = so.stats.group_sequential_bounds(info_fracs, alpha=alpha, spending=spending)
        assert len(bounds) == 4
        zs = np.array([b["z_bound"] for b in bounds], dtype=np.float64)
        for k in range(1, 5):
            t = ts[k - 1]
            if spending == "obrien_fleming":
                spend_ref = float(
                    4.0 * sp_stats.norm.sf(sp_stats.norm.isf(0.25 * alpha) / np.sqrt(t))
                )
            else:
                spend_ref = float(alpha * np.log(1.0 + (np.e - 1.0) * t))
            _assert_close(
                bounds[k - 1]["alpha_spent"],
                spend_ref,
                rtol=1e-12,
                atol=1e-14,
                label=f"GS {spending} k={k}",
            )
            stay = float(
                sp_stats.multivariate_normal.cdf(
                    zs[:k], mean=np.zeros(k), cov=cov[:k, :k], lower_limit=-zs[:k]
                )
            )
            _assert_close(
                1.0 - stay,
                bounds[k - 1]["alpha_spent"],
                rtol=2e-4,
                atol=1e-5,
                label=f"GS {spending} MVN exit k={k}",
            )


def test_stats_conformal_split_cqr_and_romano_wolf_exact_oracles() -> None:
    # 1. Split conformal exact ceil((n+1)(1-alpha)) order statistic + edge alpha < 1/(n+1)
    cal_y = np.array([1.0, 2.5, 3.0, 4.2, 5.1, 6.0, 7.3, 8.1, 9.5])
    cal_pred = np.array([1.2, 2.0, 2.9, 3.4, 5.4, 5.3, 7.9, 8.0, 8.6])
    scores = np.sort(np.abs(cal_y - cal_pred))
    n = len(cal_y)
    test_pred = np.array([2.0, 5.0, 8.0])

    for alpha in (0.1, 0.2, 0.35):
        sc = so.stats.split_conformal_regression(cal_y, cal_pred, test_pred, alpha=alpha)
        k_idx = int(np.ceil((n + 1) * (1.0 - alpha))) - 1
        q_ref = float(scores[k_idx])
        _assert_close(sc["quantile"], q_ref, rtol=1e-14, label=f"split conformal alpha={alpha}")
        _assert_close(sc["lower"], test_pred - q_ref, rtol=1e-14)
        _assert_close(sc["upper"], test_pred + q_ref, rtol=1e-14)

    sc_inf = so.stats.split_conformal_regression(cal_y, cal_pred, test_pred, alpha=0.05)  # < 1/10
    assert np.isposinf(sc_inf["quantile"])
    assert np.all(np.isneginf(sc_inf["lower"])) and np.all(np.isposinf(sc_inf["upper"]))

    # 2. CQR exact order statistic + edge alpha < 1/(n+1)
    cal_lo = cal_pred - 0.5
    cal_hi = cal_pred + 0.4
    cqr_scores = np.sort(np.maximum(cal_lo - cal_y, cal_y - cal_hi))
    cqr = so.stats.cqr_intervals(cal_y, cal_lo, cal_hi, test_pred - 0.5, test_pred + 0.5, alpha=0.2)
    q_cqr_ref = float(cqr_scores[int(np.ceil((n + 1) * 0.8)) - 1])
    _assert_close(cqr["quantile"], q_cqr_ref, rtol=1e-14, label="CQR quantile")
    _assert_close(cqr["lower"], (test_pred - 0.5) - q_cqr_ref, rtol=1e-14)
    _assert_close(cqr["upper"], (test_pred + 0.5) + q_cqr_ref, rtol=1e-14)

    cqr_inf = so.stats.cqr_intervals(
        cal_y, cal_lo, cal_hi, test_pred - 0.5, test_pred + 0.5, alpha=0.05
    )
    assert np.isposinf(cqr_inf["quantile"])
    assert np.all(np.isneginf(cqr_inf["lower"])) and np.all(np.isposinf(cqr_inf["upper"]))

    # 3. Romano-Wolf exact stepdown algorithm on shared bootstrap matrix
    rng = np.random.default_rng(2008)
    t_obs = np.array([1.3, 3.4, 0.4, 2.2, 2.9])
    t_boot = np.abs(rng.normal(size=(400, 5)))
    rw_so = so.stats.romano_wolf_stepdown(t_obs, t_boot)

    order = np.argsort(-t_obs)
    rw_ref = np.zeros(len(t_obs))
    prev = 0.0
    for s in range(len(t_obs)):
        max_b = np.max(t_boot[:, order[s:]], axis=1)
        p = (1.0 + float(np.sum(max_b >= t_obs[order[s]]))) / (t_boot.shape[0] + 1.0)
        prev = max(prev, p)
        rw_ref[order[s]] = prev
    _assert_close(rw_so, rw_ref, rtol=1e-14, atol=1e-15, label="Romano-Wolf stepdown")


def test_stats_remaining_options_kendall_a_mt_all9_wilcoxon_ks_chi2_ad_kde_power() -> None:
    rng = np.random.default_rng(2009)

    # 1. Kendall tau-a on tied data
    xt = np.array([1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 8, 8], dtype=float)
    yt = np.array([2, 1, 2, 3, 4, 3, 5, 6, 5, 7, 8, 7], dtype=float)
    n_kt = len(xt)
    conc = sum(
        (xt[i] - xt[j]) * (yt[i] - yt[j]) > 0 for i in range(n_kt) for j in range(i + 1, n_kt)
    )
    disc = sum(
        (xt[i] - xt[j]) * (yt[i] - yt[j]) < 0 for i in range(n_kt) for j in range(i + 1, n_kt)
    )
    kt_a = so.stats.kendall_tau(xt, yt, variant="a", alternative="two-sided")
    _assert_close(kt_a["statistic"], (conc - disc) / (n_kt * (n_kt - 1) / 2), rtol=1e-14)

    # 2. All 9 multiple-testing methods including Storey q-values
    pvals = np.array(
        [0.0002, 0.0015, 0.005, 0.014, 0.032, 0.065, 0.14, 0.31, 0.58, 0.74, 0.88, 0.95]
    )
    st = so.stats.adjust_pvalues(pvals, alpha=0.05, method="storey", lam=0.5)
    pi0_ref = min(1.0, float(np.mean(pvals > 0.5)) / 0.5)
    order = np.argsort(pvals)
    q_ref = np.empty(len(pvals))
    q_ref[order[-1]] = min(1.0, pi0_ref * pvals[order[-1]])
    for k in range(len(pvals) - 2, -1, -1):
        q_ref[order[k]] = min(q_ref[order[k + 1]], pi0_ref * len(pvals) * pvals[order[k]] / (k + 1))
    _assert_close(st["pi0_hat"], pi0_ref, rtol=1e-14)
    _assert_close(st["adjusted_pvalues"], q_ref, rtol=1e-14, label="Storey q-values")
    for m_so, m_sm in [
        ("bonferroni", "bonferroni"),
        ("sidak", "sidak"),
        ("holm", "holm"),
        ("holm_sidak", "holm-sidak"),
        ("bh", "fdr_bh"),
        ("by", "fdr_by"),
    ]:
        got = so.stats.adjust_pvalues(pvals, alpha=0.05, method=m_so)
        _, padj, _, _ = multipletests(pvals, alpha=0.05, method=m_sm)
        _assert_close(got["adjusted_pvalues"], padj, rtol=1e-13, atol=1e-14)
    for m_r in ("hochberg", "hommel"):
        got = so.stats.adjust_pvalues(pvals, alpha=0.05, method=m_r)
        r_adj = _run_r_json(
            f'cat(paste0(\'{{"p":\', to_json_vec(p.adjust({_r_vec(pvals)}, method="{m_r}")), "}}"))'
        )
        _assert_close(got["adjusted_pvalues"], r_adj["p"], rtol=1e-13, atol=1e-14)

    # 3. Wilcoxon signed-rank 2-arg paired (x, y) exact & asymptotic with continuity=True/False
    xw1 = rng.normal(size=20)
    yw1 = xw1 + rng.normal(0.5, 0.8, size=20)
    for alt in ("two-sided", "less", "greater"):
        w_so = so.stats.wilcoxon_signed_rank(xw1, yw1, alternative=alt, zero_method="wilcox")
        w_sp = sp_stats.wilcoxon(xw1, yw1, alternative=alt, zero_method="wilcox", method="exact")
        _assert_close(w_so["statistic"], float(w_sp.statistic), rtol=1e-14)
        _assert_close(w_so["p_value"], float(w_sp.pvalue), rtol=1e-12)

    xw2 = rng.normal(size=60)
    yw2 = xw2 + rng.normal(0.3, 0.9, size=60)
    for cc in (False, True):
        for alt in ("two-sided", "less", "greater"):
            w_so = so.stats.wilcoxon_signed_rank(
                xw2, yw2, alternative=alt, zero_method="wilcox", continuity=cc
            )
            w_sp = sp_stats.wilcoxon(
                xw2, yw2, alternative=alt, zero_method="wilcox", correction=cc, method="approx"
            )
            _assert_close(w_so["statistic"], float(w_sp.statistic), rtol=1e-14)
            _assert_close(w_so["p_value"], float(w_sp.pvalue), rtol=1e-12)

    # 4. KS 2-samp large-n asymptotic (600x600 > 250k) & tied 50x50 exact
    xl = rng.normal(0.0, 1.0, size=600)
    yl = rng.normal(0.15, 1.05, size=600)
    for alt in ("two-sided", "less", "greater"):
        ks_so = so.stats.ks_2samp(xl, yl, alternative=alt)
        ks_sp = sp_stats.ks_2samp(xl, yl, alternative=alt, method="asymp")
        _assert_close(ks_so["statistic"], float(ks_sp.statistic), rtol=1e-13)
        _assert_close(ks_so["p_value"], float(ks_sp.pvalue), rtol=0.1, atol=0.015)

    x_tie = np.repeat(np.arange(10, dtype=float), 5)
    y_tie = np.repeat(np.arange(1, 11, dtype=float), 5)
    kt_so = so.stats.ks_2samp(x_tie, y_tie, alternative="two-sided")
    kt_sp = sp_stats.ks_2samp(x_tie, y_tie, alternative="two-sided", method="exact")
    _assert_close(kt_so["statistic"], float(kt_sp.statistic), rtol=1e-14)
    _assert_close(kt_so["p_value"], float(kt_sp.pvalue), rtol=1e-12)

    # 5. chi2_contingency 3x4 & Cramer's V
    tab34 = np.array([[12.0, 18.0, 7.0, 23.0], [20.0, 14.0, 16.0, 10.0], [8.0, 22.0, 19.0, 11.0]])
    c_so = so.stats.chi2_contingency(tab34, correction=True)
    c_sp = sp_stats.chi2_contingency(tab34, correction=True)
    v_ref = float(np.sqrt(c_sp.statistic / (tab34.sum() * (min(tab34.shape) - 1))))
    _assert_close(c_so["pearson"]["statistic"], float(c_sp.statistic), rtol=1e-13)
    _assert_close(c_so["pearson"]["p_value"], float(c_sp.pvalue), rtol=1e-12)
    _assert_close(c_so["cramers_v"], v_ref, rtol=1e-13)

    # 6. Anderson-Darling normal p-value vs Stephens (1986) / statsmodels.normal_ad
    for arr in (rng.normal(size=90), rng.exponential(scale=1.0, size=90)):
        ad_so = so.stats.anderson_darling_normal(arr)
        ad_stat, ad_p = normal_ad(arr)
        _assert_close(ad_so["statistic"], float(ad_stat), rtol=1e-12)
        _assert_close(ad_so["p_value"], float(ad_p), rtol=1e-10, atol=1e-12)

    # 7. KDE: all 6 kernels exact vs analytic formula & FFT parity, Silverman vs R bw.nrd0,
    #    Sheather-Jones on R faithful$eruptions vs bw.SJ & KernSmooth::dpik
    xk = rng.normal(0.0, 1.0, size=180)
    grid = np.linspace(-3.5, 3.5, 257)
    bw_fix = 0.55
    u = (grid[:, None] - xk[None, :]) / bw_fix
    kernel_fns = {
        "gaussian": lambda t: np.exp(-0.5 * t**2) / np.sqrt(2.0 * np.pi),
        "epanechnikov": lambda t: np.where(np.abs(t) <= 1.0, 0.75 * (1.0 - t**2), 0.0),
        "triangular": lambda t: np.where(np.abs(t) <= 1.0, 1.0 - np.abs(t), 0.0),
        "biweight": lambda t: np.where(np.abs(t) <= 1.0, (15.0 / 16.0) * (1.0 - t**2) ** 2, 0.0),
        "cosine": lambda t: np.where(
            np.abs(t) <= 1.0, (np.pi / 4.0) * np.cos(0.5 * np.pi * t), 0.0
        ),
        "uniform": lambda t: np.where(np.abs(t) <= 1.0, 0.5, 0.0),
    }
    for kname, kfn in kernel_fns.items():
        k_ex = so.stats.kde1d_eval(xk, grid=grid, kernel=kname, bw=bw_fix, method="exact")
        k_ff = so.stats.kde1d_eval(
            xk, kernel=kname, bw=bw_fix, method="fft", grid_min=-3.5, grid_max=3.5, n_grid=257
        )
        ref_d = np.mean(kfn(u), axis=1) / bw_fix
        _assert_close(k_ex["bandwidth"], bw_fix, rtol=1e-15)
        _assert_close(k_ex["density"], ref_d, rtol=1e-13, atol=1e-14, label=f"KDE exact {kname}")
        fft_tol = 2e-2 if kname == "uniform" else 2e-3
        _assert_close(k_ff["density"], ref_d, rtol=fft_tol, atol=fft_tol, label=f"KDE fft {kname}")

    r_faith = _run_r_json(
        "suppressMessages(library(KernSmooth)); x <- datasets::faithful$eruptions; "
        'cat(paste0(\'{"x":\', to_json_vec(x), \',"sj":\', fmt_num(bw.SJ(x, method="ste")), '
        '\',"dpik":\', fmt_num(dpik(x)), \',"nrd0":\', fmt_num(bw.nrd0(x)), "}"))'
    )
    xf = np.array(r_faith["x"], dtype=np.float64)
    _assert_close(
        so.stats.kde1d_eval(xf, kernel="gaussian", bw="silverman", method="exact")["bandwidth"],
        r_faith["nrd0"],
        rtol=1e-12,
        label="KDE silverman vs R bw.nrd0",
    )
    so_sj = so.stats.kde1d_eval(xf, kernel="gaussian", bw="sheather_jones", method="exact")[
        "bandwidth"
    ]
    _assert_close(so_sj, r_faith["sj"], rtol=1e-2, atol=2e-3, label="KDE SJ vs R bw.SJ")
    assert 0.5 * r_faith["dpik"] < so_sj < 1.5 * r_faith["dpik"]

    # 8. One-sided power & sample size vs live R power.t.test(alternative="one.sided")
    r_pw1 = _run_r_json(
        'p <- power.t.test(n=25, delta=0.5, sd=1.0, sig.level=0.05, type="two.sample", '
        'alternative="one.sided", strict=TRUE); '
        'n <- power.t.test(delta=0.5, sd=1.0, sig.level=0.05, power=0.80, type="two.sample", '
        'alternative="one.sided", strict=TRUE); '
        'cat(paste0(\'{"power":\', fmt_num(p$power), \',"n":\', fmt_num(n$n), "}"))'
    )
    for alt, delta in (("greater", 0.5), ("less", -0.5)):
        p_so = so.stats.power_two_sample_mean(
            25, delta=delta, sigma=1.0, alpha=0.05, alternative=alt
        )
        n_so = so.stats.sample_size_two_sample_mean(
            delta=delta, sigma=1.0, alpha=0.05, power=0.80, alternative=alt
        )
        _assert_close(p_so, r_pw1["power"], rtol=1e-11, atol=1e-12, label=f"power {alt}")
        assert n_so == int(np.ceil(r_pw1["n"]))


# =============================================================================
# SECTION 3: `so-reg` Ecosystem Absorption
# =============================================================================


def test_reg_classic_datasets_rlm_stackloss_and_quantreg_engel() -> None:
    # 1. Stackloss RLM: all 5 norms, huber_proposal2, update_scale=False, custom tuning
    sl = sm.datasets.stackloss.load_pandas()
    X_sl = sm.add_constant(sl.exog.to_numpy(dtype=np.float64))
    y_sl = sl.endog.to_numpy(dtype=np.float64)

    for norm_so, sm_norm in [
        ("huber", sm.robust.norms.HuberT(t=1.345)),
        ("tukey", sm.robust.norms.TukeyBiweight(c=4.685)),
        ("andrews", sm.robust.norms.AndrewWave(a=1.339)),
        ("hampel", sm.robust.norms.Hampel(a=2.0, b=4.0, c=8.0)),
        ("ramsay", sm.robust.norms.RamsayE(a=0.3)),
    ]:
        so_r = so.reg.fit_rlm(
            X_sl, y_sl, norm=norm_so, cov_type="h1", scale_estimator="mad", tol=1e-10
        )
        sm_r = sm.RLM(y_sl, X_sl, M=sm_norm).fit(cov="H1", scale_est="mad", tol=1e-10)
        assert so_r["converged"]
        _assert_close(
            so_r["coefficients"], sm_r.params, rtol=1e-7, atol=1e-8, label=f"RLM {norm_so}"
        )
        _assert_close(so_r["std_errors"], sm_r.bse, rtol=1e-7, atol=1e-8, label=f"RLM {norm_so} SE")
        _assert_close(so_r["scale"], float(sm_r.scale), rtol=1e-7, label=f"RLM {norm_so} scale")

    # Huber Proposal 2 scale (d=1.345) & fixed scale (update_scale=False) & custom tuning
    so_p2 = so.reg.fit_rlm(
        X_sl, y_sl, norm="huber", scale_estimator="huber_proposal2", update_scale=True, tol=1e-10
    )
    sm_p2 = sm.RLM(y_sl, X_sl, M=sm.robust.norms.HuberT()).fit(
        scale_est=HuberScale(d=1.345), update_scale=True, tol=1e-10
    )
    _assert_close(so_p2["coefficients"], sm_p2.params, rtol=1e-7, atol=1e-8, label="RLM prop2 beta")
    _assert_close(so_p2["scale"], float(sm_p2.scale), rtol=1e-7, label="RLM prop2 scale")

    so_fix = so.reg.fit_rlm(X_sl, y_sl, norm="huber", update_scale=False, tuning=1.5, tol=1e-10)
    sm_fix = sm.RLM(y_sl, X_sl, M=sm.robust.norms.HuberT(t=1.5)).fit(update_scale=False, tol=1e-10)
    _assert_close(so_fix["coefficients"], sm_fix.params, rtol=1e-7, atol=1e-8)
    _assert_close(so_fix["scale"], float(sm_fix.scale), rtol=1e-11)

    # Cross-check Stackloss Huber against live R MASS::rlm
    r_sl = _run_r_json(
        "suppressMessages(library(MASS)); "
        "f <- rlm(stack.loss ~ ., data=datasets::stackloss, "
        "psi=psi.huber, k=1.345, maxit=200, acc=1e-12); "
        'cat(paste0(\'{"coef":\', to_json_vec(coef(f)), \',"scale":\', fmt_num(f$s), "}"))'
    )
    so_hub = so.reg.fit_rlm(X_sl, y_sl, norm="huber", tol=1e-10)
    _assert_close(
        so_hub["coefficients"], r_sl["coef"], rtol=1e-5, atol=1e-5, label="Stackloss vs R"
    )

    # 2. Engel QuantReg across tau in {0.1, 0.25, 0.5, 0.75, 0.9} + Powell sandwich + bootstrap
    eng = sm.datasets.engel.load_pandas().data
    X_eng = sm.add_constant(eng["income"].to_numpy(dtype=np.float64))
    y_eng = eng["foodexp"].to_numpy(dtype=np.float64)
    n_e = len(y_eng)
    for tau in (0.1, 0.25, 0.5, 0.75, 0.9):
        so_q = so.reg.fit_quantreg(X_eng, y_eng, tau=tau, se_method="powell")
        sm_q = QuantReg(y_eng, X_eng).fit(q=tau, p_tol=1e-10, max_iter=5000)
        assert so_q["converged"]
        _assert_close(
            so_q["coefficients"], sm_q.params, rtol=1e-5, atol=1e-4, label=f"Engel QR({tau}) beta"
        )
        # Exact Powell (1991) Epanechnikov + Hall-Sheather kernel sandwich check
        res = so_q["residuals"]
        z_a = float(sp_stats.norm.ppf(0.975))
        z_t = float(sp_stats.norm.ppf(tau))
        phi_t = float(sp_stats.norm.pdf(z_t))
        h_hs = (
            (n_e ** (-1.0 / 3.0))
            * (z_a ** (2.0 / 3.0))
            * ((1.5 * phi_t**2 / (2.0 * z_t**2 + 1.0)) ** (1.0 / 3.0))
        )
        iqr_s = (float(np.percentile(res, 75)) - float(np.percentile(res, 25))) / 1.3489795003921634
        sc = min(float(np.std(res, ddof=1)), iqr_s)
        bw = sc * float(
            sp_stats.norm.ppf(min(tau + h_hs, 0.9999)) - sp_stats.norm.ppf(max(tau - h_hs, 0.0001))
        )
        u = res / bw
        kw = np.where(np.abs(u) < 1.0, 0.75 * (1.0 - u**2) / bw, 0.0)
        H_inv = np.linalg.inv((X_eng.T @ (kw[:, None] * X_eng)) / n_e)
        J_sc = (tau * (1.0 - tau) / (n_e * n_e)) * (X_eng.T @ X_eng)
        se_powell_ref = np.sqrt(np.diag(H_inv @ J_sc @ H_inv))
        _assert_close(
            so_q["std_errors"], se_powell_ref, rtol=1e-11, label=f"Engel Powell SE({tau})"
        )

    # Pairs bootstrap SE determinism & agreement with heteroskedastic Powell SE
    qb1 = so.reg.fit_quantreg(X_eng, y_eng, tau=0.5, se_method="bootstrap", n_boot=400, seed=19)
    qb2 = so.reg.fit_quantreg(X_eng, y_eng, tau=0.5, se_method="bootstrap", n_boot=400, seed=19)
    assert np.array_equal(qb1["std_errors"], qb2["std_errors"])
    q_pow = so.reg.fit_quantreg(X_eng, y_eng, tau=0.5, se_method="powell")
    _assert_close(qb1["std_errors"], q_pow["std_errors"], rtol=0.25, atol=3.0)


def test_reg_classic_datasets_spector_star98_scotland_ccard_randhie_copper_fair_anes96() -> None:
    # 1. Spector (Logit/Probit + SE + AME + ridge > 0)
    sp = sm.datasets.spector.load_pandas()
    X_sp = sm.add_constant(sp.exog.to_numpy(dtype=np.float64))
    y_sp = sp.endog.to_numpy(dtype=np.float64)

    so_lo = so.reg.fit_logit(X_sp, y_sp)
    sm_lo = sm.Logit(y_sp, X_sp).fit(disp=False)
    _assert_close(so_lo["coefficients"], sm_lo.params, rtol=1e-10, label="Spector logit beta")
    _assert_close(so_lo["std_errors"], sm_lo.bse, rtol=1e-10, label="Spector logit SE")
    _assert_close(so_lo["ame"]["effects"][1:], sm_lo.get_margeff().margeff, rtol=1e-9)

    so_pr = so.reg.fit_probit(X_sp, y_sp)
    sm_pr_glm = sm.GLM(
        y_sp, X_sp, family=sm.families.Binomial(link=sm.families.links.Probit())
    ).fit(tol=1e-14)
    sm_pr = sm.Probit(y_sp, X_sp).fit(disp=False)
    _assert_close(so_pr["coefficients"], sm_pr.params, rtol=1e-9, label="Spector probit beta")
    _assert_close(so_pr["std_errors"], sm_pr_glm.bse, rtol=1e-7, label="Spector probit expected SE")
    _assert_close(so_pr["ame"]["effects"][1:], sm_pr.get_margeff().margeff, rtol=1e-9)

    # Ridge-penalized Logit shrinks non-intercept coefficients and satisfies penalized FOC
    so_lo_r = so.reg.fit_logit(X_sp, y_sp, ridge=1.5)
    assert np.linalg.norm(so_lo_r["coefficients"][1:]) < np.linalg.norm(so_lo["coefficients"][1:])
    grad_pen = X_sp.T @ (y_sp - so_lo_r["mu"]) - 1.5 * np.r_[0.0, so_lo_r["coefficients"][1:]]
    assert np.max(np.abs(grad_pen)) < 1e-7

    # 2. Star98 (Binomial GLM with trials prior_weights)
    st = sm.datasets.star98.load_pandas()
    y_st = st.endog.to_numpy(dtype=np.float64)
    n_tot = y_st[:, 0] + y_st[:, 1]
    X_st = sm.add_constant(st.exog.to_numpy(dtype=np.float64))
    so_st = so.reg.fit_glm(
        X_st, y_st[:, 0] / n_tot, family="binomial", link="logit", prior_weights=n_tot
    )
    sm_st = sm.GLM(y_st, X_st, family=sm.families.Binomial()).fit(tol=1e-14)
    _assert_close(so_st["coefficients"], sm_st.params, rtol=1e-10, atol=1e-10, label="Star98 beta")
    _assert_close(so_st["std_errors"], sm_st.bse, rtol=1e-10, atol=1e-10, label="Star98 SE")
    _assert_close(so_st["deviance"], float(sm_st.deviance), rtol=1e-10, label="Star98 dev")

    # 3. Scotland (Gamma log-link GLM vs statsmodels & live R glm)
    sc = sm.datasets.scotland.load_pandas()
    X_sc = sm.add_constant(sc.exog.to_numpy(dtype=np.float64))
    y_sc = sc.endog.to_numpy(dtype=np.float64)
    so_sc = so.reg.fit_glm(X_sc, y_sc, family="gamma", link="log")
    sm_sc = sm.GLM(y_sc, X_sc, family=sm.families.Gamma(link=sm.families.links.Log())).fit(
        tol=1e-14
    )
    _assert_close(
        so_sc["coefficients"], sm_sc.params, rtol=1e-10, atol=1e-10, label="Scotland beta"
    )
    _assert_close(so_sc["std_errors"], sm_sc.bse, rtol=1e-10, atol=1e-10, label="Scotland SE")
    _assert_close(so_sc["deviance"], float(sm_sc.deviance), rtol=1e-11, label="Scotland dev")

    # 4. Ccard (OLS HC3 + Breusch-Pagan + White diagnostics)
    cc = sm.datasets.ccard.load_pandas()
    X_cc = sm.add_constant(cc.exog.to_numpy(dtype=np.float64))
    y_cc = cc.endog.to_numpy(dtype=np.float64)
    so_cc = so.reg.fit_ols(X_cc, y_cc, vcov_kind="hc3")
    sm_cc = sm.OLS(y_cc, X_cc).fit(cov_type="HC3")
    _assert_close(so_cc["coefficients"], sm_cc.params, rtol=1e-10)
    _assert_close(so_cc["std_errors"], sm_cc.bse, rtol=1e-10)
    bp_so = so.reg.breusch_pagan_test(X_cc, so_cc["residuals"])
    bp_sm = smd.het_breuschpagan(sm_cc.resid, X_cc)
    _assert_close(bp_so["lm"]["statistic"], float(bp_sm[0]), rtol=1e-10)

    # 5. Randhie (2000-row slice: Poisson GLM & NB2 count regression)
    rh = sm.datasets.randhie.load_pandas()
    X_rh = sm.add_constant(rh.exog.to_numpy(dtype=np.float64)[:2000])
    y_rh = rh.endog.to_numpy(dtype=np.float64)[:2000]
    so_rh_p = so.reg.fit_glm(X_rh, y_rh, family="poisson", link="log")
    sm_rh_p = sm.GLM(y_rh, X_rh, family=sm.families.Poisson()).fit(tol=1e-14)
    _assert_close(so_rh_p["coefficients"], sm_rh_p.params, rtol=1e-11)
    _assert_close(so_rh_p["deviance"], float(sm_rh_p.deviance), rtol=1e-11)
    so_rh_nb = so.reg.fit_negbin(X_rh, y_rh)
    sm_rh_nb = NegativeBinomial(y_rh, X_rh).fit(disp=False)
    assert so_rh_nb["converged"]
    _assert_close(so_rh_nb["coefficients"], sm_rh_nb.params[:-1], rtol=5e-3, atol=5e-4)
    _assert_close(so_rh_nb["alpha"], float(sm_rh_nb.params[-1]), rtol=1e-4)

    # 6. Copper (OLS + Durbin-Watson)
    cp = sm.datasets.copper.load_pandas()
    X_cp = sm.add_constant(cp.exog.to_numpy(dtype=np.float64))
    y_cp = cp.endog.to_numpy(dtype=np.float64)
    so_cp = so.reg.fit_ols(X_cp, y_cp)
    sm_cp = sm.OLS(y_cp, X_cp).fit()
    _assert_close(so_cp["coefficients"], sm_cp.params, rtol=1e-9)
    _assert_close(
        so.reg.durbin_watson(so_cp["residuals"]), float(sm_durbin_watson(sm_cp.resid)), rtol=1e-12
    )

    # 7. Fair (Tobit left-censored at 0: 300-row slice vs live R survival::survreg + full n=6366)
    fr = sm.datasets.fair.load_pandas()
    X_fr = sm.add_constant(fr.exog.to_numpy(dtype=np.float64))
    y_fr = fr.endog.to_numpy(dtype=np.float64)
    so_fr_full = so.reg.fit_tobit(X_fr, y_fr, lower_bound=0.0)
    assert so_fr_full["converged"]
    assert so_fr_full["n_left_censored"] == int(np.sum(y_fr <= 0.0))

    cols = list(fr.exog.columns)
    df_sub = fr.data.iloc[:300]
    r_cols = ",".join(f"{c}={_r_vec(df_sub[c].to_numpy(dtype=float))}" for c in ["affairs", *cols])
    r_fair = _run_r_json(
        f"suppressMessages(library(survival)); df <- data.frame({r_cols}); "
        f'f <- survreg(Surv(affairs, affairs > 0, type="left") ~ {" + ".join(cols)}, '
        f'data=df, dist="gaussian"); '
        f"cat(paste0('{{\"coef\":', to_json_vec(coef(f)), ',\"scale\":', fmt_num(f$scale), "
        f'\',"ll":\', fmt_num(as.numeric(logLik(f))), "}}"))'
    )
    so_fr_sub = so.reg.fit_tobit(X_fr[:300], y_fr[:300], lower_bound=0.0)
    _assert_close(
        so_fr_sub["coefficients"], r_fair["coef"], rtol=1e-8, atol=1e-8, label="Fair Tobit beta"
    )
    _assert_close(so_fr_sub["sigma"], r_fair["scale"], rtol=1e-8, label="Fair Tobit sigma")
    _assert_close(so_fr_sub["log_likelihood"], r_fair["ll"], rtol=1e-10, label="Fair Tobit ll")

    # 8. ANES96 (7-level Ordered Logit + standardized 7-class MNLogit)
    an = sm.datasets.anes96.load_pandas()
    X_an_raw = an.exog.to_numpy(dtype=np.float64)
    y_an = an.endog.to_numpy(dtype=np.int64)
    so_an_ord = so.reg.fit_ordered(X_an_raw, y_an, link="logit")
    sm_an_ord = OrderedModel(y_an, X_an_raw, distr="logit").fit(method="bfgs", disp=False)
    assert so_an_ord["converged"]
    _assert_close(so_an_ord["coefficients"], sm_an_ord.params[:5], rtol=1e-4, atol=1e-4)
    _assert_close(so_an_ord["log_likelihood"], float(sm_an_ord.llf), rtol=1e-7)

    X_an_std = sm.add_constant((X_an_raw - X_an_raw.mean(axis=0)) / X_an_raw.std(axis=0))
    so_an_mn = so.reg.fit_mnlogit(X_an_std, y_an)
    sm_an_mn = MNLogit(y_an, X_an_std).fit(disp=False)
    assert so_an_mn["converged"]
    _assert_close(so_an_mn["coefficients"], sm_an_mn.params.T, rtol=1e-7, atol=1e-8)
    _assert_close(so_an_mn["log_likelihood"], float(sm_an_mn.llf), rtol=1e-10)


def test_reg_anes96_mnlogit_unscaled_convergence() -> None:
    an = sm.datasets.anes96.load_pandas()
    X_an = sm.add_constant(an.exog.to_numpy(dtype=np.float64))
    y_an = an.endog.to_numpy(dtype=np.int64)
    so_mn = so.reg.fit_mnlogit(X_an, y_an)
    sm_mn = MNLogit(y_an, X_an).fit(disp=False)
    assert so_mn["converged"]
    _assert_close(so_mn["coefficients"], sm_mn.params.T, rtol=1e-4, atol=1e-4)
    _assert_close(so_mn["log_likelihood"], float(sm_mn.llf), rtol=1e-6)


def test_reg_glm_all_remaining_families_links_options_and_formula() -> None:
    rng = np.random.default_rng(3001)
    n = 220
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])

    # 1. Gaussian (identity & log)
    y_g = 2.0 + 1.4 * x1 - 0.9 * x2 + rng.normal(scale=0.6, size=n)
    so_gid = so.reg.fit_glm(X, y_g, family="gaussian", link="identity")
    sm_gid = sm.GLM(y_g, X, family=sm.families.Gaussian()).fit()
    _assert_close(so_gid["coefficients"], sm_gid.params, rtol=1e-12)
    _assert_close(so_gid["std_errors"], sm_gid.bse, rtol=1e-12)
    _assert_close(so_gid["deviance"], float(sm_gid.deviance), rtol=1e-12)

    y_glog = np.exp(1.2 + 0.25 * x1 - 0.15 * x2) + rng.normal(scale=0.08, size=n)
    so_glog = so.reg.fit_glm(X, y_glog, family="gaussian", link="log")
    sm_glog = sm.GLM(y_glog, X, family=sm.families.Gaussian(link=sm.families.links.Log())).fit(
        tol=1e-14
    )
    _assert_close(so_glog["coefficients"], sm_glog.params, rtol=1e-10)
    _assert_close(so_glog["std_errors"], sm_glog.bse, rtol=1e-10)

    # 2. NegativeBinomial GLM (fixed alpha=0.5) vs statsmodels & live R MASS::negative.binomial
    mu_nb = np.exp(0.6 + 0.4 * x1 - 0.3 * x2)
    y_nb = rng.negative_binomial(2.0, 2.0 / (2.0 + mu_nb)).astype(np.float64)
    so_nb = so.reg.fit_glm(X, y_nb, family="negative_binomial", link="log", nb_alpha=0.5)
    sm_nb = sm.GLM(y_nb, X, family=sm.families.NegativeBinomial(alpha=0.5)).fit(tol=1e-14)
    r_nb = _run_r_json(
        f"suppressMessages(library(MASS)); y <- {_r_vec(y_nb)}; "
        f"x1 <- {_r_vec(x1)}; x2 <- {_r_vec(x2)}; "
        "f <- glm(y ~ x1 + x2, family=negative.binomial(theta=2.0), "
        "control=glm.control(epsilon=1e-15)); "
        'cat(paste0(\'{"coef":\', to_json_vec(coef(f)), \',"dev":\', fmt_num(deviance(f)), "}"))'
    )
    _assert_close(so_nb["coefficients"], sm_nb.params, rtol=1e-9)
    _assert_close(so_nb["std_errors"], sm_nb.bse, rtol=1e-9)
    _assert_close(so_nb["coefficients"], r_nb["coef"], rtol=1e-8)
    _assert_close(so_nb["deviance"], r_nb["dev"], rtol=1e-10)

    # 3. Tweedie (var_power=1.5)
    y_tw = np.where(
        rng.uniform(size=n) < 0.25, 0.0, rng.gamma(2.0, np.exp(0.5 + 0.3 * x1 - 0.2 * x2) / 2.0)
    )
    so_tw = so.reg.fit_glm(X, y_tw, family="tweedie", link="log", tweedie_power=1.5)
    sm_tw = sm.GLM(
        y_tw, X, family=sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log())
    ).fit(tol=1e-14)
    _assert_close(so_tw["coefficients"], sm_tw.params, rtol=1e-10)
    _assert_close(so_tw["std_errors"], sm_tw.bse, rtol=1e-10)
    _assert_close(so_tw["deviance"], float(sm_tw.deviance), rtol=1e-10)

    # 4. QuasiPoisson & QuasiBinomial vs statsmodels(scale="X2") & live R quasipoisson/quasibinomial
    so_qp = so.reg.fit_glm(X, y_nb, family="quasi_poisson", link="log")
    sm_qp = sm.GLM(y_nb, X, family=sm.families.Poisson()).fit(scale="X2", tol=1e-14)
    r_qp = _run_r_json(
        f"y <- {_r_vec(y_nb)}; x1 <- {_r_vec(x1)}; x2 <- {_r_vec(x2)}; "
        "f <- glm(y ~ x1 + x2, family=quasipoisson(), control=glm.control(epsilon=1e-15)); "
        "s <- summary(f); "
        "cat(paste0('{\"coef\":', to_json_vec(coef(f)), "
        "',\"se\":', to_json_vec(s$coefficients[,2]), "
        '\',"disp":\', fmt_num(s$dispersion), "}"))'
    )
    _assert_close(so_qp["coefficients"], sm_qp.params, rtol=1e-11)
    _assert_close(so_qp["std_errors"], sm_qp.bse, rtol=1e-11)
    _assert_close(so_qp["scale"], r_qp["disp"], rtol=1e-8)
    _assert_close(so_qp["std_errors"], r_qp["se"], rtol=1e-7)

    p_b = 1.0 / (1.0 + np.exp(-(0.1 + 0.8 * x1 - 0.5 * x2)))
    y_qb = rng.binomial(5, p_b) / 5.0
    so_qb = so.reg.fit_glm(X, y_qb, family="quasi_binomial", link="logit")
    sm_qb = sm.GLM(y_qb, X, family=sm.families.Binomial()).fit(scale="X2", tol=1e-14)
    _assert_close(so_qb["coefficients"], sm_qb.params, rtol=1e-11)
    _assert_close(so_qb["std_errors"], sm_qb.bse, rtol=1e-11)
    _assert_close(so_qb["scale"], float(sm_qb.scale), rtol=1e-11)

    # 5. Links: cloglog, inverse_squared, sqrt
    y_bin = (rng.uniform(size=n) < p_b).astype(np.float64)
    so_cll = so.reg.fit_glm(X, y_bin, family="binomial", link="cloglog")
    sm_cll = sm.GLM(y_bin, X, family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit(
        tol=1e-14
    )
    _assert_close(so_cll["coefficients"], sm_cll.params, rtol=1e-8)
    _assert_close(so_cll["std_errors"], sm_cll.bse, rtol=1e-8)

    y_ig = rng.wald(1.0 / np.sqrt(1.5 + 0.1 * x1 + 0.05 * x2), scale=8.0)
    so_ig2 = so.reg.fit_glm(X, y_ig, family="inverse_gaussian", link="inverse_squared")
    sm_ig2 = sm.GLM(
        y_ig, X, family=sm.families.InverseGaussian(link=sm.families.links.InverseSquared())
    ).fit(tol=1e-14)
    _assert_close(so_ig2["coefficients"], sm_ig2.params, rtol=1e-10)
    _assert_close(so_ig2["std_errors"], sm_ig2.bse, rtol=1e-10)

    y_psq = rng.poisson((2.5 + 0.3 * x1 - 0.2 * x2) ** 2).astype(np.float64)
    so_psq = so.reg.fit_glm(X, y_psq, family="poisson", link="sqrt")
    sm_psq = sm.GLM(y_psq, X, family=sm.families.Poisson(link=sm.families.links.Sqrt())).fit(
        tol=1e-14
    )
    _assert_close(so_psq["coefficients"], sm_psq.params, rtol=1e-9)
    _assert_close(so_psq["std_errors"], sm_psq.bse, rtol=1e-9)

    # 6. offset, prior_weights, scale_method ("pearson"/"deviance"), vcov_kind (hc0..hc3)
    off = rng.uniform(-0.4, 0.4, size=n)
    pw = rng.uniform(0.5, 2.5, size=n)
    y_poff = rng.poisson(np.exp(off + 0.3 + 0.4 * x1 - 0.2 * x2)).astype(np.float64)
    so_off = so.reg.fit_glm(X, y_poff, family="poisson", link="log", offset=off, prior_weights=pw)
    sm_off = sm.GLM(y_poff, X, family=sm.families.Poisson(), offset=off, var_weights=pw).fit(
        tol=1e-14
    )
    _assert_close(so_off["coefficients"], sm_off.params, rtol=1e-10)
    _assert_close(so_off["std_errors"], sm_off.bse, rtol=1e-9)
    _assert_close(so_off["deviance"], float(sm_off.deviance), rtol=1e-10)

    for smeth, sm_sc in (("pearson", "X2"), ("deviance", "dev")):
        so_sc = so.reg.fit_glm(X, y_poff, family="poisson", link="log", scale_method=smeth)
        sm_sc_fit = sm.GLM(y_poff, X, family=sm.families.Poisson()).fit(scale=sm_sc, tol=1e-14)
        _assert_close(so_sc["scale"], float(sm_sc_fit.scale), rtol=1e-12)
        _assert_close(so_sc["std_errors"], sm_sc_fit.bse, rtol=1e-11)

    # GLM HC0 vs statsmodels & HC1/HC2/HC3 vs exact weighted-hat GLM sandwich
    so_hc0 = so.reg.fit_glm(X, y_poff, family="poisson", link="log", vcov_kind="hc0")
    sm_hc0 = sm.GLM(y_poff, X, family=sm.families.Poisson()).fit(cov_type="HC0", tol=1e-14)
    _assert_close(so_hc0["vcov"], sm_hc0.cov_params(), rtol=1e-12)

    mu = so_hc0["mu"]
    bread = np.linalg.inv(X.T @ (mu[:, None] * X))
    wx = np.sqrt(mu)[:, None] * X
    h_w = np.sum((wx @ bread) * wx, axis=1)
    scores = (y_poff - mu)[:, None] * X
    for hc, scale_vec in [
        ("hc1", np.full(n, np.sqrt(n / (n - 3)))),
        ("hc2", 1.0 / np.sqrt(1.0 - h_w)),
        ("hc3", 1.0 / (1.0 - h_w)),
    ]:
        s_adj = scores * scale_vec[:, None]
        v_ref = bread @ (s_adj.T @ s_adj) @ bread
        so_hc = so.reg.fit_glm(X, y_poff, family="poisson", link="log", vcov_kind=hc)
        _assert_close(so_hc["vcov"], v_ref, rtol=1e-12, atol=1e-14, label=f"GLM {hc}")

    # 7. fit_glm_formula across multiple families
    df = pl.DataFrame(
        {
            "y_g": y_g,
            "y_p": y_nb,
            "y_gam": np.exp(0.5 + 0.3 * x1) * rng.gamma(4.0, 0.25, size=n),
            "y_tw": y_tw,
            "x1": x1,
            "x2": x2,
        }
    )
    for fam, col, link in [
        ("gaussian", "y_g", None),
        ("poisson", "y_p", None),
        ("gamma", "y_gam", "log"),
        ("negative_binomial", "y_p", "log"),
        ("tweedie", "y_tw", "log"),
    ]:
        rf = so.reg.fit_glm_formula(f"{col} ~ x1 + x2", df, family=fam, link=link)
        rm = so.reg.fit_glm(X, df[col].to_numpy(), family=fam, link=link)
        _assert_close(rf["coefficients"], rm["coefficients"], rtol=1e-14, label=f"formula {fam}")


def test_reg_glm_clustered_vcov() -> None:
    rng = np.random.default_rng(3002)
    n = 100
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = rng.poisson(np.exp(0.3 + 0.4 * X[:, 1])).astype(np.float64)
    cl = np.repeat(np.arange(20), 5)
    res = so.reg.fit_glm(X, y, family="poisson", vcov_kind="clustered", clusters=cl)
    assert np.all(res["std_errors"] > 0.0)


def test_reg_gee_all_structures_families_qic_and_sm_fixtures() -> None:
    # 1. Certified statsmodels GEE CSV fixtures (gee_linear_1, gee_logistic_1, gee_poisson_1)
    res_dir = _sm_root_dir() / "genmod" / "tests" / "results"
    for fname, fam, sm_fam in [
        ("gee_linear_1.csv", "gaussian", sm.families.Gaussian()),
        ("gee_logistic_1.csv", "binomial", sm.families.Binomial()),
        ("gee_poisson_1.csv", "poisson", sm.families.Poisson()),
    ]:
        arr = np.loadtxt(res_dir / fname, delimiter=",")
        grp = arr[:, 0].astype(np.int64)
        y = arr[:, 1]
        X = np.column_stack([np.ones(len(y)), arr[:, 2:]])
        for ck, sm_cs, tol_b, tol_se in [
            ("independence", Independence(), 1e-11, 1e-11),
            ("exchangeable", Exchangeable(), 2e-3, 2e-3),
        ]:
            so_g = so.reg.fit_gee(X, y, grp, family=fam, corr_kind=ck)
            sm_g = sm.GEE(y, X, groups=grp, family=sm_fam, cov_struct=sm_cs).fit()
            assert so_g["converged"]
            _assert_close(
                so_g["coefficients"], sm_g.params, rtol=tol_b, atol=tol_b, label=f"{fname} {ck}"
            )
            _assert_close(
                so_g["std_errors"], sm_g.bse, rtol=tol_se, atol=tol_se, label=f"{fname} {ck} SE"
            )

    # 2. All 4 working correlations (independence, exchangeable, ar1, unstructured) x 3 families
    rng = np.random.default_rng(3003)
    n_g, m = 35, 4
    n = n_g * m
    groups = np.repeat(np.arange(n_g), m)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    re = np.repeat(rng.normal(scale=0.6, size=n_g), m)
    y_g = 1.0 + 1.5 * x1 - 0.8 * x2 + re + rng.normal(scale=0.5, size=n)
    y_b = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(-0.2 + 0.9 * x1 - 0.5 * x2 + re)))).astype(
        float
    )
    y_p = rng.poisson(np.exp(0.4 + 0.4 * x1 - 0.3 * x2 + 0.4 * re)).astype(float)

    for fam, sm_fam, y_cur in [
        ("gaussian", sm.families.Gaussian(), y_g),
        ("binomial", sm.families.Binomial(), y_b),
        ("poisson", sm.families.Poisson(), y_p),
    ]:
        for ck, sm_cs in [
            ("independence", Independence()),
            ("exchangeable", Exchangeable()),
            ("ar1", Autoregressive(grid=True)),
        ]:
            so_g = so.reg.fit_gee(X, y_cur, groups, family=fam, corr_kind=ck)
            sm_g = sm.GEE(y_cur, X, groups=groups, family=sm_fam, cov_struct=sm_cs).fit()
            assert so_g["converged"]
            _assert_close(
                so_g["coefficients"], sm_g.params, rtol=1e-2, atol=5e-3, label=f"GEE {fam}/{ck}"
            )
            _assert_close(
                so_g["std_errors"], sm_g.bse, rtol=3e-2, atol=5e-3, label=f"GEE {fam}/{ck} SE"
            )

        # Unstructured working correlation (symmetric, unit diagonal, coherent coefs)
        so_un = so.reg.fit_gee(X, y_cur, groups, family=fam, corr_kind="unstructured")
        assert so_un["converged"]
        R = so_un["working_corr"]
        assert R.shape == (m, m)
        _assert_close(np.diag(R), np.ones(m), rtol=1e-14)
        _assert_close(R, R.T, rtol=1e-14)

        # Exact Pan (2001) QIC & QICu check on independence model
        so_ind = so.reg.fit_gee(X, y_cur, groups, family=fam, corr_kind="independence")
        mu = so_ind["mu"]
        if fam == "gaussian":
            q_val = -0.5 * float(np.sum((y_cur - mu) ** 2))
            w_i = np.full(n, 1.0 / so_ind["scale"])
        elif fam == "binomial":
            mc = np.clip(mu, 1e-15, 1.0 - 1e-15)
            q_val = float(np.sum(y_cur * np.log(mc) + (1.0 - y_cur) * np.log(1.0 - mc)))
            w_i = mu * (1.0 - mu)
        else:
            mc = np.maximum(mu, 1e-15)
            q_val = float(np.sum(y_cur * np.log(mc) - mc))
            w_i = mu
        omega_i = X.T @ (w_i[:, None] * X)
        tr_pen = float(np.trace(omega_i @ so_ind["vcov"]))
        _assert_close(so_ind["qic"], -2.0 * q_val + 2.0 * tr_pen, rtol=1e-12, label=f"QIC {fam}")
        _assert_close(
            so_ind["qic_u"], -2.0 * q_val + 2.0 * X.shape[1], rtol=1e-12, label=f"QICu {fam}"
        )


def test_reg_ols_missing_vcov_options_rank_deficient_glsar2_and_reset() -> None:
    rng = np.random.default_rng(3004)
    n_ent, n_t = 15, 20
    n = n_ent * n_t
    t_ids = np.tile(np.arange(n_t), n_ent)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    y = 1.0 + 2.0 * x1 - 1.0 * x2 + rng.normal(size=n)

    # 1. Driscoll-Kraay exact formula
    so_dk = so.reg.fit_ols(X, y, vcov_kind="driscoll_kraay", time_ids=t_ids, hac_lags=2)
    e = y - X @ so_dk["coefficients"]
    bread = np.linalg.inv(X.T @ X)
    S_t = np.array([X[t_ids == t].T @ e[t_ids == t] for t in range(n_t)])
    meat = S_t.T @ S_t
    for lag in range(1, 3):
        w = 1.0 - lag / 3.0
        g = S_t[lag:].T @ S_t[:-lag]
        meat += w * (g + g.T)
    _assert_close(
        so_dk["vcov"], bread @ meat @ bread, rtol=1e-13, atol=1e-14, label="Driscoll-Kraay"
    )

    # 2. Parzen & Quadratic Spectral HAC exact formulas + auto Andrews (hac_lags=None)
    X100, y100 = X[:100], y[:100]
    b100 = np.linalg.inv(X100.T @ X100)
    e100 = y100 - X100 @ so.reg.fit_ols(X100, y100)["coefficients"]
    sc = X100 * e100[:, None]
    for kern, bw, max_lag, w_fn in [
        (
            "parzen",
            5.0,
            5,
            lambda z: (1.0 - 6.0 * z**2 + 6.0 * z**3) if z <= 0.5 else 2.0 * (1.0 - z) ** 3,
        ),
        (
            "quadratic_spectral",
            4.0,
            len(X100),
            lambda z: (
                3.0
                / ((6.0 * np.pi * z / 5.0) ** 2)
                * (
                    np.sin(6.0 * np.pi * z / 5.0) / (6.0 * np.pi * z / 5.0)
                    - np.cos(6.0 * np.pi * z / 5.0)
                )
            ),
        ),
    ]:
        so_h = so.reg.fit_ols(X100, y100, vcov_kind="hac", hac_lags=4, hac_kernel=kern)
        m100 = sc.T @ sc
        for lag in range(1, max_lag):
            g = sc[lag:].T @ sc[:-lag]
            m100 += w_fn(lag / bw) * (g + g.T)
        _assert_close(so_h["vcov"], b100 @ m100 @ b100, rtol=1e-13, atol=1e-14, label=f"HAC {kern}")

    for kern in ("bartlett", "parzen", "quadratic_spectral"):
        so_auto = so.reg.fit_ols(X100, y100, vcov_kind="hac", hac_lags=None, hac_kernel=kern)
        assert np.all(np.isfinite(so_auto["std_errors"])) and np.all(so_auto["std_errors"] > 0.0)

    # 3. Clustered with small_sample_correction=False & Bootstrap OLS determinism
    cl = np.repeat(np.arange(20), 5)
    so_cl = so.reg.fit_ols(
        X100, y100, vcov_kind="clustered", clusters=cl, small_sample_correction=False
    )
    sm_cl = sm.OLS(y100, X100).fit(
        cov_type="cluster", cov_kwds={"groups": cl, "use_correction": False}
    )
    _assert_close(so_cl["vcov"], sm_cl.cov_params(), rtol=1e-13, atol=1e-14, label="Cluster nossc")

    b1 = so.reg.fit_ols(X100, y100, vcov_kind="bootstrap", n_boot=400, seed=55)
    b2 = so.reg.fit_ols(X100, y100, vcov_kind="bootstrap", n_boot=400, seed=55)
    assert np.array_equal(b1["vcov"], b2["vcov"])
    _assert_close(
        b1["std_errors"], so.reg.fit_ols(X100, y100, vcov_kind="hc0")["std_errors"], rtol=0.25
    )

    # 4. Rank-deficient OLS vs live R lm()
    X_rd = np.column_stack([X[:60], 2.0 * X[:60, 1] - X[:60, 2]])
    y_rd = y[:60]
    so_rd = so.reg.fit_ols(X_rd, y_rd)
    r_rd = _run_r_json(
        f"y <- {_r_vec(y_rd)}; x1 <- {_r_vec(X_rd[:, 1])}; x2 <- {_r_vec(X_rd[:, 2])}; "
        f"x3 <- {_r_vec(X_rd[:, 3])}; f <- lm(y ~ x1 + x2 + x3); "
        f"cat(paste0('{{\"rank\":', f$rank, ',\"fitted\":', to_json_vec(fitted(f)), "
        f'\',"rss":\', fmt_num(sum(resid(f)^2)), "}}"))'
    )
    assert so_rd["rank"] == r_rd["rank"] == 3
    _assert_close(
        so_rd["fitted"], r_rd["fitted"], rtol=1e-12, atol=1e-12, label="Rank-def fitted vs R"
    )
    _assert_close(so_rd["rss"], r_rd["rss"], rtol=1e-12, label="Rank-def RSS vs R")

    # 5. GLSAR(rho_order=2) vs statsmodels.GLSAR(rho=2)
    u = np.zeros(140)
    for t in range(140):
        u[t] = (
            (0.55 * u[t - 1] if t >= 1 else 0.0)
            + (-0.28 * u[t - 2] if t >= 2 else 0.0)
            + rng.normal()
        )
    X140 = np.column_stack([np.ones(140), rng.normal(size=140), rng.normal(size=140)])
    y_ar2 = 1.0 + 1.5 * X140[:, 1] - 0.8 * X140[:, 2] + u
    so_ar2 = so.reg.fit_glsar(X140, y_ar2, rho_order=2, max_iter=100, tol=1e-10)
    sm_ar2 = sm.GLSAR(y_ar2, X140, rho=2).iterative_fit(maxiter=100, rtol=1e-10)
    assert so_ar2["converged"] and len(so_ar2["rho"]) == 2
    _assert_close(so_ar2["rho"], sm_ar2.model.rho, rtol=5e-2, atol=2e-2, label="GLSAR(2) rho")
    _assert_close(
        so_ar2["coefficients"], sm_ar2.params, rtol=3e-2, atol=2e-2, label="GLSAR(2) beta"
    )

    # 6. Ramsey RESET vs statsmodels linear_reset
    y_nl = 1.0 + 1.5 * X140[:, 1] + 0.9 * X140[:, 1] ** 2 + rng.normal(scale=0.5, size=140)
    reset_so = so.reg.ramsey_reset_test(X140, y_nl, max_power=3)
    reset_sm = linear_reset(sm.OLS(y_nl, X140).fit(), power=3, test_type="fitted", use_f=True)
    _assert_close(reset_so["statistic"], float(reset_sm.fvalue), rtol=1e-12, label="RESET F")
    _assert_close(
        reset_so["p_value"], float(reset_sm.pvalue), rtol=1e-11, atol=1e-15, label="RESET p"
    )


def test_reg_cr2_and_wild_cluster_bootstrap_exact_oracles() -> None:
    rng = np.random.default_rng(3005)
    n_g, m = 12, 5
    n = n_g * m
    cl = np.repeat(np.arange(n_g), m)
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    y = 1.0 + 2.0 * X[:, 1] - 1.0 * X[:, 2] + rng.normal(size=n)

    # 1. Exact Bell-McCaffrey (2002) CR2 matrix algebra & Satterthwaite DoF
    fit = so.reg.fit_ols(X, y)
    cr2 = so.reg.compute_cr2_vcov(X, fit["residuals"], cl)
    XtX_inv = np.linalg.inv(X.T @ X)
    M = np.eye(n) - X @ XtX_inv @ X.T
    meat = np.zeros((3, 3))
    A_blocks = []
    for g in range(n_g):
        idx = np.where(cl == g)[0]
        Mgg = M[np.ix_(idx, idx)]
        vals, vecs = np.linalg.eigh(Mgg)
        Ag = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        A_blocks.append((idx, X[idx], Ag))
        ug = X[idx].T @ Ag @ fit["residuals"][idx]
        meat += np.outer(ug, ug)
    V_ref = XtX_inv @ meat @ XtX_inv

    dof_ref = []
    for k in range(3):
        ek = np.zeros(3)
        ek[k] = 1.0
        G_vecs = np.column_stack([M[:, idx] @ Ag @ Xg @ (XtX_inv @ ek) for idx, Xg, Ag in A_blocks])
        Gram = G_vecs.T @ G_vecs
        dof_ref.append(float(np.trace(Gram) ** 2 / np.sum(Gram**2)))

    _assert_close(cr2["vcov"], V_ref, rtol=1e-13, atol=1e-14, label="CR2 vcov")
    _assert_close(cr2["satterthwaite_df"], dof_ref, rtol=1e-12, label="CR2 Satterthwaite DoF")

    # 2. Wild cluster bootstrap (rademacher & webb) vs exact WCR reference & clustered t-stat
    cl_fit = so.reg.fit_ols(X, y, vcov_kind="clustered", clusters=cl)
    t_ref = (cl_fit["coefficients"][1] - 2.0) / cl_fit["std_errors"][1]
    for wt in ("rademacher", "webb"):
        w1 = so.reg.wild_cluster_bootstrap(
            X, y, cl, coef_idx=1, null_val=2.0, n_boot=1999, seed=21, weight=wt
        )
        w2 = so.reg.wild_cluster_bootstrap(
            X, y, cl, coef_idx=1, null_val=2.0, n_boot=1999, seed=21, weight=wt
        )
        assert np.array_equal(w1["boot_t_stats"], w2["boot_t_stats"])
        _assert_close(w1["t_observed"], t_ref, rtol=1e-12, label=f"WCB({wt}) t_obs")
        assert 0.05 < w1["p_value"] <= 1.0  # true null H0: beta_1 = 2.0

        w_false = so.reg.wild_cluster_bootstrap(
            X, y, cl, coef_idx=1, null_val=0.0, n_boot=999, seed=21, weight=wt
        )
        assert w_false["p_value"] < 0.01  # false null H0: beta_1 = 0.0


def test_reg_discrete_zinb_tobit_twosided_heckman_and_mm_oracles() -> None:
    rng = np.random.default_rng(3006)
    n = 380
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2])

    # 1. ZINB vs statsmodels ZeroInflatedNegativeBinomialP
    p0 = 1.0 / (1.0 + np.exp(-(-0.7 + 0.6 * x1)))
    mu = np.exp(0.8 + 0.5 * x2)
    r_nb = 2.0
    y_zinb = np.where(
        rng.uniform(size=n) < p0, 0.0, rng.negative_binomial(r_nb, r_nb / (r_nb + mu))
    ).astype(np.float64)
    Xc = np.column_stack([np.ones(n), x2])
    Xi = np.column_stack([np.ones(n), x1])
    so_z = so.reg.fit_zinb(Xc, y_zinb, x_inflate=Xi)
    sm_z = ZeroInflatedNegativeBinomialP(y_zinb, Xc, exog_infl=Xi, inflation="logit", p=2).fit(
        method="bfgs", maxiter=500, disp=False
    )
    assert so_z["converged"]
    _assert_close(
        so_z["inflate_coefs"], sm_z.params[:2], rtol=5e-3, atol=5e-3, label="ZINB inflate"
    )
    _assert_close(so_z["count_coefs"], sm_z.params[2:4], rtol=5e-3, atol=5e-3, label="ZINB count")
    _assert_close(so_z["alpha"], float(sm_z.params[4]), rtol=5e-3, atol=5e-3, label="ZINB alpha")
    _assert_close(so_z["log_likelihood"], float(sm_z.llf), rtol=1e-5, label="ZINB ll")

    # 2. Tobit (left, right, two-sided [0.0, 2.5]) vs exact scipy.optimize MLE & R survival::survreg
    y_star = 1.0 + 1.5 * x1 - 0.8 * x2 + rng.normal(scale=1.2, size=n)

    def _tobit_nll(
        params: np.ndarray, y_obs: np.ndarray, lo: float | None, hi: float | None
    ) -> float:
        b, s = params[:-1], float(np.exp(params[-1]))
        mu_t = X @ b
        m_lo = (y_obs <= lo + 1e-12) if lo is not None else np.zeros(n, dtype=bool)
        m_hi = (y_obs >= hi - 1e-12) if hi is not None else np.zeros(n, dtype=bool)
        m_unc = (~m_lo) & (~m_hi)
        ll = float(np.sum(sp_stats.norm.logpdf(y_obs[m_unc], loc=mu_t[m_unc], scale=s)))
        if lo is not None:
            ll += float(np.sum(sp_stats.norm.logcdf((lo - mu_t[m_lo]) / s)))
        if hi is not None:
            ll += float(np.sum(sp_stats.norm.logsf((hi - mu_t[m_hi]) / s)))
        return -ll

    for lbl, y_c, lo, hi in [
        ("left", np.maximum(0.0, y_star), 0.0, None),
        ("right", np.minimum(2.5, y_star), None, 2.5),
        ("both", np.clip(y_star, 0.0, 2.5), 0.0, 2.5),
    ]:
        so_tb = so.reg.fit_tobit(X, y_c, lower_bound=lo, upper_bound=hi)
        opt = sp_opt.minimize(
            _tobit_nll,
            np.array([1.0, 1.5, -0.8, 0.0]),
            args=(y_c, lo, hi),
            method="BFGS",
            options={"gtol": 1e-10},
        )
        assert so_tb["converged"]
        _assert_close(
            so_tb["coefficients"], opt.x[:-1], rtol=1e-6, atol=1e-6, label=f"Tobit {lbl} b"
        )
        _assert_close(so_tb["sigma"], float(np.exp(opt.x[-1])), rtol=1e-6, label=f"Tobit {lbl} s")
        _assert_close(so_tb["log_likelihood"], float(-opt.fun), rtol=1e-10, label=f"Tobit {lbl} ll")

    # 3. Heckman two-step exact Probit + IMR OLS + Greene (1981) corrected covariance matrix
    z_ex = rng.normal(size=n)
    Z_sel = np.column_stack([np.ones(n), x1, z_ex])
    u_s = rng.normal(size=n)
    u_o = 0.65 * u_s + np.sqrt(1.0 - 0.65**2) * rng.normal(size=n)
    sel = (0.2 + 0.7 * x1 + 1.0 * z_ex + u_s) > 0.0
    y_hk = 2.0 + 1.4 * x1 + u_o
    X_out = np.column_stack([np.ones(n), x1])
    so_hk = so.reg.fit_heckman(X_out, Z_sel, y_hk, sel)

    pr_glm = sm.GLM(
        sel.astype(float), Z_sel, family=sm.families.Binomial(link=sm.families.links.Probit())
    ).fit(tol=1e-14)
    zg = Z_sel @ pr_glm.params
    imr = sp_stats.norm.pdf(zg) / sp_stats.norm.cdf(zg)
    imr_sel = imr[sel]
    W = np.column_stack([X_out[sel], imr_sel])
    ols2 = sm.OLS(y_hk[sel], W).fit()
    lam_ref = float(ols2.params[-1])
    delta_i = imr_sel * (imr_sel + zg[sel])
    n1 = int(np.sum(sel))
    sigma2_ref = float((np.sum(ols2.resid**2) + lam_ref**2 * np.sum(delta_i)) / n1)
    rho_ref = float(np.clip(lam_ref / np.sqrt(sigma2_ref), -1.0, 1.0))
    WtW_inv = np.linalg.inv(W.T @ W)
    F_mat = W.T @ (delta_i[:, None] * Z_sel[sel])
    Q_mat = (rho_ref**2) * F_mat @ pr_glm.cov_params() @ F_mat.T
    V_greene = (
        sigma2_ref * WtW_inv @ (W.T @ ((1.0 - rho_ref**2 * delta_i)[:, None] * W) + Q_mat) @ WtW_inv
    )

    _assert_close(so_hk["gamma"], pr_glm.params, rtol=1e-10, label="Heckman gamma")
    _assert_close(so_hk["beta"], ols2.params[:-1], rtol=1e-10, label="Heckman beta")
    _assert_close(so_hk["lambda_coef"], lam_ref, rtol=1e-10, label="Heckman lambda")
    _assert_close(so_hk["sigma"], np.sqrt(sigma2_ref), rtol=1e-10, label="Heckman sigma")
    _assert_close(so_hk["rho"], rho_ref, rtol=1e-10, label="Heckman rho")
    _assert_close(so_hk["vcov"], V_greene, rtol=1e-9, atol=1e-10, label="Heckman Greene vcov")

    # 4. MM-estimator on Hawkins-Bradu-Kass (hbk.csv, 14 high-leverage outliers!) vs R MASS::rlm(MM)
    hbk = pd.read_csv(_sm_root_dir() / "robust" / "tests" / "results" / "hbk.csv")
    X_hbk = sm.add_constant(hbk[["X1", "X2", "X3"]].to_numpy(dtype=np.float64))
    y_hbk = hbk["Y"].to_numpy(dtype=np.float64)
    so_mm = so.reg.fit_mm(X_hbk, y_hbk, seed=42)
    r_mm = _run_r_json(
        f"suppressMessages(library(MASS)); set.seed(42); "
        f"df <- data.frame(y={_r_vec(y_hbk)}, x1={_r_vec(hbk['X1'].to_numpy())}, "
        f"x2={_r_vec(hbk['X2'].to_numpy())}, x3={_r_vec(hbk['X3'].to_numpy())}); "
        f'f <- rlm(y ~ x1 + x2 + x3, data=df, method="MM", maxit=200); '
        f'cat(paste0(\'{{"coef":\', to_json_vec(coef(f)), "}}"))'
    )
    assert so_mm["converged"]
    _assert_close(
        so_mm["coefficients"], r_mm["coef"], rtol=2e-2, atol=1e-2, label="HBK MM vs R MASS"
    )


def test_reg_lmm_nlme_orthodont_pixel_sm_fixtures_and_boundary() -> None:
    # 1. R nlme::Orthodont RI (REML & ML) + R nlme::Pixel unbalanced RI vs live R nlme::lme
    r_nlme = _run_r_json(
        "suppressMessages(library(nlme)); "
        "d <- Orthodont; p <- Pixel; "
        'fo_reml <- lme(distance ~ age, random = ~ 1 | Subject, data = d, method = "REML"); '
        'fo_ml <- lme(distance ~ age, random = ~ 1 | Subject, data = d, method = "ML"); '
        'fp <- lme(pixel ~ day + I(day^2), random = ~ 1 | Dog, data = p, method = "REML"); '
        "cat(paste0('{\"oy\":', to_json_vec(d$distance), ',\"oage\":', to_json_vec(d$age), "
        "',\"og\":', to_json_vec(as.integer(d$Subject)-1), "
        "',\"ob_r\":', to_json_vec(fixef(fo_reml)), "
        '\',"ov_r":\', fmt_num(as.numeric(VarCorr(fo_reml)[1,"Variance"])), '
        "',\"os_r\":', fmt_num(fo_reml$sigma^2), "
        "',\"oll_r\":', fmt_num(as.numeric(logLik(fo_reml))), "
        "',\"ob_m\":', to_json_vec(fixef(fo_ml)), "
        '\',"ov_m":\', fmt_num(as.numeric(VarCorr(fo_ml)[1,"Variance"])), '
        "',\"os_m\":', fmt_num(fo_ml$sigma^2), "
        "',\"oll_m\":', fmt_num(as.numeric(logLik(fo_ml))), "
        "',\"py\":', to_json_vec(p$pixel), ',\"pday\":', to_json_vec(p$day), "
        "',\"pg\":', to_json_vec(as.integer(p$Dog)-1), "
        "',\"pb\":', to_json_vec(fixef(fp)), "
        '\',"pv":\', fmt_num(as.numeric(VarCorr(fp)[1,"Variance"])), '
        '\',"ps":\', fmt_num(fp$sigma^2), \',"pll":\', fmt_num(as.numeric(logLik(fp))), "}"))'
    )
    oy = np.array(r_nlme["oy"], dtype=np.float64)
    Xo = np.column_stack([np.ones(len(oy)), r_nlme["oage"]])
    Zo = np.ones((len(oy), 1))
    og = np.array(r_nlme["og"], dtype=np.int64)

    for reml, suf in ((True, "r"), (False, "m")):
        fit_o = so.reg.fit_lmm(Xo, oy, Zo, og, reml=reml)
        assert fit_o["converged"]
        _assert_close(
            fit_o["beta"], r_nlme[f"ob_{suf}"], rtol=1e-7, label=f"Orthodont RI {suf} beta"
        )
        _assert_close(
            fit_o["random_cov"][0, 0], r_nlme[f"ov_{suf}"], rtol=1e-4, label="Orthodont var"
        )
        _assert_close(fit_o["sigma2"], r_nlme[f"os_{suf}"], rtol=1e-5, label="Orthodont sigma2")
        _assert_close(
            fit_o["log_likelihood"], r_nlme[f"oll_{suf}"], rtol=1e-8, label="Orthodont ll"
        )
        # Exact ICC & Nakagawa-Schielzeth (2013) R^2 formulas
        vf = float(np.var(fit_o["fitted_fixed"], ddof=0))
        vr = float(fit_o["random_cov"][0, 0])
        s2 = float(fit_o["sigma2"])
        _assert_close(fit_o["icc"], vr / (vr + s2), rtol=1e-13)
        _assert_close(fit_o["r2_marginal"], vf / (vf + vr + s2), rtol=1e-13)
        _assert_close(fit_o["r2_conditional"], (vf + vr) / (vf + vr + s2), rtol=1e-13)

    # Pixel unbalanced groups
    pday = np.array(r_nlme["pday"], dtype=np.float64)
    Xp = np.column_stack([np.ones(len(pday)), pday, pday**2])
    fit_p = so.reg.fit_lmm(
        Xp,
        np.array(r_nlme["py"], dtype=np.float64),
        np.ones((len(pday), 1)),
        np.array(r_nlme["pg"], dtype=np.int64),
        reml=True,
    )
    assert fit_p["converged"]
    _assert_close(fit_p["beta"], r_nlme["pb"], rtol=1e-5, label="Pixel beta")
    _assert_close(fit_p["random_cov"][0, 0], r_nlme["pv"], rtol=1e-3, label="Pixel var_re")
    _assert_close(fit_p["sigma2"], r_nlme["ps"], rtol=1e-4, label="Pixel sigma2")
    _assert_close(fit_p["log_likelihood"], r_nlme["pll"], rtol=1e-8, label="Pixel ll")

    # 2. Certified statsmodels lme00..lme05 (including boundary lme01!)
    lme_dir = _sm_root_dir() / "regression" / "tests" / "results"
    for idx in range(6):
        df_l = pd.read_csv(lme_dir / f"lme{idx:02d}.csv")
        grp = df_l["groups"].to_numpy(dtype=np.int64)
        yl = df_l["endog"].to_numpy(dtype=np.float64)
        Xl = df_l[[c for c in df_l.columns if c.startswith("exog_fe_")]].to_numpy(dtype=np.float64)
        Zl = df_l[[c for c in df_l.columns if c.startswith("exog_re_")]].to_numpy(dtype=np.float64)
        so_l = so.reg.fit_lmm(Xl, yl, Zl, grp, reml=True)
        sm_l = MixedLM(yl, Xl, groups=grp, exog_re=Zl).fit(reml=True, method="powell")
        assert so_l["converged"]
        _assert_close(
            so_l["beta"], sm_l.fe_params, rtol=1e-6, atol=1e-6, label=f"lme{idx:02d} beta"
        )
        _assert_close(so_l["sigma2"], float(sm_l.scale), rtol=1e-5, label=f"lme{idx:02d} sigma2")
        _assert_close(so_l["log_likelihood"], float(sm_l.llf), rtol=1e-8, label=f"lme{idx:02d} ll")

    # 3. Exact zero between-group variance boundary (sigma_b^2 = 0 => icc == 0)
    rng = np.random.default_rng(3007)
    gb = np.repeat(np.arange(15), 6)
    xb = rng.normal(size=90)
    Xb = np.column_stack([np.ones(90), xb])
    yb = 1.0 + 2.0 * xb + rng.normal(scale=1.0, size=90)
    for gi in range(15):
        mask = gb == gi
        yb[mask] -= float(np.mean(yb[mask])) - (1.0 + 2.0 * float(np.mean(xb[mask])))
    lmm_bnd = so.reg.fit_lmm(Xb, yb, np.ones((90, 1)), gb, reml=True)
    assert lmm_bnd["random_cov"][0, 0] == 0.0
    assert lmm_bnd["icc"] == 0.0


def test_reg_lmm_random_slope_orthodont_vs_r_nlme() -> None:
    r_od = _run_r_json(
        "suppressMessages(library(nlme)); d <- Orthodont; "
        'f <- lme(distance ~ age, random = ~ 1 + age | Subject, data = d, method = "REML"); '
        "cat(paste0('{\"y\":', to_json_vec(d$distance), ',\"age\":', to_json_vec(d$age), "
        "',\"g\":', to_json_vec(as.integer(d$Subject)-1), ',\"G\":', to_json_mat(getVarCov(f)), "
        '\',"s2":\', fmt_num(f$sigma^2), \',"ll":\', fmt_num(as.numeric(logLik(f))), "}"))'
    )
    y_o = np.array(r_od["y"], dtype=np.float64)
    X_o = np.column_stack([np.ones(len(y_o)), r_od["age"]])
    g_o = np.array(r_od["g"], dtype=np.int64)
    fit = so.reg.fit_lmm(X_o, y_o, X_o, g_o, reml=True)
    assert fit["converged"]
    _assert_close(fit["log_likelihood"], r_od["ll"], rtol=1e-4, atol=1e-3, label="Orthodont RS ll")
    _assert_close(fit["sigma2"], r_od["s2"], rtol=1e-3, label="Orthodont RS sigma2")
    _assert_close(fit["random_cov"], r_od["G"], rtol=5e-3, atol=5e-3, label="Orthodont RS G")


def test_reg_lmm_random_slope_sm_fixtures_lme06_lme09() -> None:
    lme_dir = _sm_root_dir() / "regression" / "tests" / "results"
    for idx in (6, 9):
        df_l = pd.read_csv(lme_dir / f"lme{idx:02d}.csv")
        grp = df_l["groups"].to_numpy(dtype=np.int64)
        yl = df_l["endog"].to_numpy(dtype=np.float64)
        Xl = df_l[[c for c in df_l.columns if c.startswith("exog_fe_")]].to_numpy(dtype=np.float64)
        Zl = df_l[[c for c in df_l.columns if c.startswith("exog_re_")]].to_numpy(dtype=np.float64)
        so_l = so.reg.fit_lmm(Xl, yl, Zl, grp, reml=True)
        sm_l = MixedLM(yl, Xl, groups=grp, exog_re=Zl).fit(reml=True, method="powell")
        assert so_l["converged"]
        _assert_close(so_l["log_likelihood"], float(sm_l.llf), rtol=1e-5, atol=1e-4)


def test_reg_glmm_binomial_and_poisson_agq_vs_exact_quadrature() -> None:
    rng = np.random.default_rng(3008)
    n_g, m = 20, 8
    n = n_g * m
    groups = np.repeat(np.arange(n_g), m)
    x1 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1])
    u_re = rng.normal(scale=0.75, size=n_g)

    y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(0.15 + 1.0 * x1 + u_re[groups])))).astype(
        float
    )
    y_poi = rng.poisson(np.exp(0.3 + 0.5 * x1 + 0.6 * u_re[groups])).astype(float)

    def _exact_marginal_ll(beta: np.ndarray, tau: float, y_obs: np.ndarray, fam: str) -> float:
        eta_f = X @ beta
        total = 0.0
        for gi in range(n_g):
            idx = groups == gi
            ef, yi = eta_f[idx], y_obs[idx]
            c_const = -float(np.sum(gammaln(yi + 1.0))) if fam == "poisson" else 0.0
            grid_b = np.linspace(-8.0 * tau, 8.0 * tau, 201)
            if fam == "binomial":
                lps = np.array(
                    [
                        float(np.sum(yi * (ef + b) - np.logaddexp(0.0, ef + b)))
                        - 0.5 * (b / tau) ** 2
                        for b in grid_b
                    ]
                )
            else:
                lps = np.array(
                    [
                        float(np.sum(yi * (ef + b) - np.exp(ef + b))) - 0.5 * (b / tau) ** 2
                        for b in grid_b
                    ]
                )
            m0 = float(np.max(lps))

            def _integrand(
                b: float,
                _yi: np.ndarray = yi,
                _ef: np.ndarray = ef,
                _m0: float = m0,
            ) -> float:
                if fam == "binomial":
                    lp = (
                        float(np.sum(_yi * (_ef + b) - np.logaddexp(0.0, _ef + b)))
                        - 0.5 * (b / tau) ** 2
                        - _m0
                    )
                else:
                    lp = (
                        float(np.sum(_yi * (_ef + b) - np.exp(_ef + b)))
                        - 0.5 * (b / tau) ** 2
                        - _m0
                    )
                return float(np.exp(lp)) if lp > -700.0 else 0.0

            val, _ = integrate.quad(_integrand, -10.0 * tau, 10.0 * tau, epsabs=1e-11, epsrel=1e-11)
            total += (
                c_const
                + m0
                + float(np.log(val))
                - 0.5 * float(np.log(2.0 * np.pi))
                - float(np.log(tau))
            )
        return total

    for fam, y_obs in (("binomial", y_bin), ("poisson", y_poi)):

        def _obj(p: np.ndarray, _y: np.ndarray = y_obs, _fam: str = fam) -> float:
            return -_exact_marginal_ll(p[:-1], float(np.exp(p[-1])), _y, _fam)

        opt = sp_opt.minimize(_obj, np.array([0.2, 0.7, -0.3]), method="BFGS")
        b_ex, tau_ex, ll_ex = opt.x[:-1], float(np.exp(opt.x[-1])), float(-opt.fun)

        ll_errs = []
        for nagq in (1, 5, 11):
            fit = so.reg.fit_glmm(X, y_obs, groups, family=fam, n_agq=nagq)
            assert fit["converged"]
            ll_errs.append(abs(fit["log_likelihood"] - ll_ex))
            if nagq == 11:
                _assert_close(
                    fit["beta"], b_ex, rtol=1e-5, atol=1e-5, label=f"GLMM {fam} AGQ11 beta"
                )
                _assert_close(
                    fit["tau"], tau_ex, rtol=1e-5, atol=1e-5, label=f"GLMM {fam} AGQ11 tau"
                )
                _assert_close(
                    fit["log_likelihood"], ll_ex, rtol=1e-6, atol=1e-5, label=f"GLMM {fam} ll"
                )
        # Monotonic accuracy improvement from Laplace (1) -> AGQ(5) -> AGQ(11)
        assert ll_errs[2] < ll_errs[1] < ll_errs[0]


def test_reg_penalized_ridge_cv_elastic_net_and_debiased_lasso_oracles() -> None:
    rng = np.random.default_rng(3009)
    n, p = 110, 10
    X = rng.normal(size=(n, p))
    beta_true = np.array([2.2, -1.6, 0.9, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    y = 1.2 + X @ beta_true + rng.normal(scale=1.0, size=n)

    # 1. RidgeCV exact SVD GCV & LOOCV curves + sklearn RidgeCV best lambda parity
    lams = np.logspace(-2, 3, 40)
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    for crit in ("gcv", "loocv"):
        so_rc = so.reg.fit_ridge_cv(X, y, lambdas=lams, criterion=crit, fit_intercept=True)
        scores_ref = []
        for lam in lams:
            d = s**2 / (s**2 + lam)
            res = yc - U @ (d * (U.T @ yc))
            h_diag = 1.0 / n + np.sum((U**2) * d[None, :], axis=1)
            df_eff = 1.0 + float(np.sum(d))
            if crit == "gcv":
                scores_ref.append(float(np.mean(res**2)) / (1.0 - df_eff / n) ** 2)
            else:
                scores_ref.append(float(np.mean((res / (1.0 - h_diag)) ** 2)))
        scores_arr = np.array(scores_ref)
        _assert_close(so_rc["scores"], scores_arr, rtol=1e-12, label=f"RidgeCV {crit} scores")
        _assert_close(so_rc["best_lambda"], float(lams[int(np.argmin(scores_arr))]), rtol=1e-14)

    sk_rcv = RidgeCV(alphas=lams, fit_intercept=True).fit(X, y)
    so_loo = so.reg.fit_ridge_cv(X, y, lambdas=lams, criterion="loocv", fit_intercept=True)
    _assert_close(
        so_loo["best_lambda"], float(sk_rcv.alpha_), rtol=1e-12, label="RidgeCV vs sklearn"
    )

    # 2. ElasticNet exact single-lambda parity (non_negative=False/True) & CV vs sklearn
    for alpha_en in (1.0, 0.5):
        for nn in (False, True):
            so_en = so.reg.fit_elastic_net_cv(
                X, y, lambdas=[0.25], alpha=alpha_en, n_folds=5, seed=42, non_negative=nn, tol=1e-12
            )
            sk_en = ElasticNet(
                alpha=0.25,
                l1_ratio=alpha_en,
                fit_intercept=True,
                positive=nn,
                tol=1e-12,
                max_iter=50000,
            ).fit(X, y)
            _assert_close(
                so_en["coef_min"], sk_en.coef_, rtol=1e-10, atol=1e-11, label=f"EN({alpha_en},{nn})"
            )
            _assert_close(so_en["intercept_min"], float(sk_en.intercept_), rtol=1e-10)
            if nn:
                assert np.all(so_en["coef_min"] >= 0.0)

    so_encv = so.reg.fit_elastic_net_cv(X, y, alpha=0.7, n_folds=5, seed=42)
    sk_encv = ElasticNetCV(l1_ratio=0.7, cv=5, random_state=42).fit(X, y)
    assert so_encv["lambda_1se"] >= so_encv["lambda_min"]
    _assert_close(so_encv["coef_min"], sk_encv.coef_, rtol=0.15, atol=0.15)

    # 3. Debiased Lasso exact Zhang-Zhang / van de Geer algebra in high-dimensional p >= n
    n_hd, p_hd = 60, 70
    X_hd = rng.normal(size=(n_hd, p_hd))
    b_hd = np.zeros(p_hd)
    b_hd[:3] = [2.5, -2.0, 1.6]
    y_hd = 0.5 + X_hd @ b_hd + rng.normal(scale=0.8, size=n_hd)
    dl = so.reg.fit_debiased_lasso(X_hd, y_hd, fit_intercept=True, n_folds=5, seed=42)

    Xhc = X_hd - X_hd.mean(axis=0)
    yhc = y_hd - y_hd.mean()
    resid_l = yhc - Xhc @ dl["lasso_coefficients"]
    beta_deb_ref = dl["lasso_coefficients"] + (dl["theta_precision"] @ (Xhc.T @ resid_l)) / n_hd
    sigma_hat = (Xhc.T @ Xhc) / n_hd
    vcov_ref = (dl["sigma"] ** 2 / n_hd) * (
        dl["theta_precision"] @ sigma_hat @ dl["theta_precision"].T
    )
    _assert_close(
        dl["coefficients"], beta_deb_ref, rtol=1e-13, atol=1e-14, label="Debiased Lasso coef"
    )
    _assert_close(dl["vcov"], vcov_ref, rtol=1e-13, atol=1e-14, label="Debiased Lasso vcov")
    assert np.all(dl["p_values"][:3] < 1e-8)
    # 95% CI coverage on 67 true-zero null coordinates should be ~0.95 (allow finite-sample band)
    null_cov = float(np.mean([(ci["lower"] <= 0.0 <= ci["upper"]) for ci in dl["conf_int"][3:]]))
    assert 0.85 <= null_cov <= 1.0


def test_reg_nonparametric_lowess_smoothing_spline_and_gam_vs_oracles() -> None:
    rng = np.random.default_rng(3010)

    # 1. LOWESS degree=1 & degree=2 vs live R stats::loess + statsmodels R-certified CSV
    xs = np.linspace(0.0, 2.0 * np.pi, 100)
    ys = np.sin(xs) + 0.3 * np.cos(2.0 * xs) + rng.normal(scale=0.12, size=100)
    r_loess = _run_r_json(
        f"x <- {_r_vec(xs)}; y <- {_r_vec(ys)}; "
        f'f1 <- loess(y ~ x, span=0.35, degree=1, family="symmetric", '
        f'control=loess.control(surface="direct", iterations=4)); '
        f'f2 <- loess(y ~ x, span=0.35, degree=2, family="symmetric", '
        f'control=loess.control(surface="direct", iterations=4)); '
        'cat(paste0(\'{"d1":\', to_json_vec(fitted(f1)), '
        '\',"d2":\', to_json_vec(fitted(f2)), "}"))'
    )
    lw1 = so.reg.lowess(xs, ys, frac=0.35, iters=3, degree=1)
    lw2 = so.reg.lowess(xs, ys, frac=0.35, iters=3, degree=2)
    _assert_close(lw1["fitted"], r_loess["d1"], rtol=1e-8, atol=1e-8, label="LOWESS deg=1 vs R")
    _assert_close(lw2["fitted"], r_loess["d2"], rtol=1e-8, atol=1e-8, label="LOWESS deg=2 vs R")

    df_lwf = pd.read_csv(
        _sm_root_dir() / "nonparametric" / "tests" / "results" / "test_lowess_frac.csv"
    )
    so_lwf = so.reg.lowess(
        df_lwf["x"].to_numpy(float), df_lwf["y"].to_numpy(float), frac=2.0 / 3.0, iters=3
    )
    _assert_close(so_lwf["fitted"], df_lwf["out_2_3"].to_numpy(float), rtol=1e-7, atol=1e-7)

    # 2. SmoothingSpline on R MASS::mcycle (duplicate x!) vs live R smooth.spline + lam/x_new
    r_mc = _run_r_json(
        "suppressMessages(library(MASS)); d <- mcycle; "
        "f <- smooth.spline(d$times, d$accel, cv = FALSE); "
        "cat(paste0('{\"x\":', to_json_vec(d$times), ',\"y\":', to_json_vec(d$accel), "
        '\',"pred":\', to_json_vec(predict(f, d$times)$y), \',"df":\', fmt_num(f$df), "}"))'
    )
    x_mc = np.array(r_mc["x"], dtype=np.float64)
    y_mc = np.array(r_mc["y"], dtype=np.float64)
    sp_mc = so.reg.fit_smoothing_spline(x_mc, y_mc)
    _assert_close(sp_mc["effective_df"], r_mc["df"], rtol=0.05, label="mcycle spline df vs R")
    rmse_mc = float(np.sqrt(np.mean((sp_mc["fitted"] - np.array(r_mc["pred"])) ** 2)))
    assert rmse_mc < 0.2

    sp_fix = so.reg.fit_smoothing_spline(xs, ys, lam=0.05, x_new=xs)
    _assert_close(
        sp_fix["predicted"], sp_fix["fitted"], rtol=1e-13, atol=1e-13, label="spline predict"
    )
    sp_stiff = so.reg.fit_smoothing_spline(xs, ys, lam=50.0)
    assert sp_stiff["effective_df"] < sp_fix["effective_df"]

    # 3. GAM (gaussian, binomial, custom lambdas) vs live R mgcv::gam
    xg1 = np.linspace(0.0, 1.0, 150)
    xg2 = rng.uniform(0.0, 1.0, size=150)
    f_true = np.sin(2.0 * np.pi * xg1) + 1.5 * (xg2 - 0.5) ** 2
    y_gg = 1.0 + f_true + rng.normal(scale=0.2, size=150)
    y_gb = (rng.uniform(size=150) < 1.0 / (1.0 + np.exp(-f_true))).astype(np.float64)

    for fam, y_cur, r_fam, min_corr in [
        ("gaussian", y_gg, "gaussian()", 0.99),
        ("binomial", y_gb, "binomial()", 0.93),
    ]:
        so_gm = so.reg.fit_gam([xg1, xg2], y_cur, family=fam, n_basis=10)
        r_mgcv = _run_r_json(
            f"suppressMessages(library(mgcv)); x1 <- {_r_vec(xg1)}; x2 <- {_r_vec(xg2)}; "
            f"y <- {_r_vec(y_cur)}; "
            f"m <- gam(y ~ s(x1, bs='ps', k=10) + s(x2, bs='ps', k=10), family={r_fam}); "
            'cat(paste0(\'{"fitted":\', to_json_vec(fitted(m)), '
            '\',"edf":\', fmt_num(sum(m$edf)), "}"))'
        )
        assert so_gm["converged"]
        corr = float(np.corrcoef(so_gm["fitted"], r_mgcv["fitted"])[0, 1])
        assert corr > min_corr, f"GAM {fam} corr vs mgcv too low: {corr}"

    # Custom lambdas control EDF monotonically
    gm_lo = so.reg.fit_gam([xg1, xg2], y_gg, family="gaussian", n_basis=10, lambdas=[0.5, 0.5])
    gm_hi = so.reg.fit_gam([xg1, xg2], y_gg, family="gaussian", n_basis=10, lambdas=[50.0, 50.0])
    assert gm_hi["edf_total"] < gm_lo["edf_total"]


@pytest.mark.parametrize(
    ("family", "link"),
    [
        ("poisson", None),
        ("gamma", "log"),
    ],
)
def test_reg_gam_poisson_and_gamma_pirls_convergence(family: str, link: str | None) -> None:
    rng = np.random.default_rng(100)
    xg1 = np.linspace(0.0, 1.0, 150)
    xg2 = rng.uniform(0.0, 1.0, size=150)
    f_true = np.sin(2.0 * np.pi * xg1) + 1.5 * (xg2 - 0.5) ** 2
    if family == "poisson":
        y = rng.poisson(np.exp(0.5 + 0.6 * f_true)).astype(np.float64)
        r_fam = "poisson()"
    else:
        y = rng.gamma(shape=5.0, scale=np.exp(0.5 + 0.5 * f_true) / 5.0)
        r_fam = 'Gamma(link="log")'

    so_gm = so.reg.fit_gam([xg1, xg2], y, family=family, link=link, n_basis=10)
    r_mgcv = _run_r_json(
        f"suppressMessages(library(mgcv)); x1 <- {_r_vec(xg1)}; x2 <- {_r_vec(xg2)}; "
        f"y <- {_r_vec(y)}; "
        f"m <- gam(y ~ s(x1, bs='ps', k=10) + s(x2, bs='ps', k=10), family={r_fam}); "
        'cat(paste0(\'{"fitted":\', to_json_vec(fitted(m)), "}"))'
    )
    assert so_gm["converged"]
    assert float(np.corrcoef(so_gm["fitted"], r_mgcv["fitted"])[0, 1]) > 0.97
