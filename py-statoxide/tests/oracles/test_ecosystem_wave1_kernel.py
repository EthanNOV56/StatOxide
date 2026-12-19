"""Ecosystem-absorbed oracle parity test suite for Wave 1 StatOxide kernel crates.

Absorbs reference datasets, regression tests, and edge-case regimes from mature
statistical computing ecosystems (Boost via ``scipy.special.tests.data``, SciPy
``special``/``stats``/``linalg``/``optimize`` test suites, ``pyhdfe``, ``scikit-learn``,
``clarabel``, ``mpmath``, and live R ``stats``/``splines``) across all five Wave 1
kernel pillars:

  A. ``statoxide.special`` (``so-special``)
  B. ``statoxide.dist``    (``so-dist``)
  C. ``statoxide.linalg``  (``so-linalg``)
  D. ``statoxide.formula`` (``so-formula`` + Arrow/Pandas/Polars boundary)
  E. ``statoxide.optim``   (``so-optim``)
"""

from __future__ import annotations

import functools
import importlib.resources
import json
import shutil
import subprocess
from typing import Any

import clarabel
import mpmath as mp
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyhdfe
import pytest
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.sparse as sp
import scipy.special as sc
from scipy import stats
from sklearn.linear_model import ElasticNet as SklearnElasticNet

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None
requires_r = pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not found in PATH")


@functools.lru_cache(maxsize=4)
def _load_scipy_special_npz(filename: str) -> dict[str, np.ndarray]:
    """Dynamically load an installed SciPy ``special/tests/data/*.npz`` archive."""
    data_dir = importlib.resources.files("scipy.special.tests.data")
    with (
        importlib.resources.as_file(data_dir.joinpath(filename)) as path,
        np.load(path) as archive,
    ):
        return {key: np.array(archive[key], copy=True) for key in archive.files}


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
        ["Rscript", "--vanilla", "-e", wrapper],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _assert_close(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    label: str = "",
) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


# =============================================================================
# Pillar A: `so-special` (Boost/SciPy test data, SciPy regressions, mpmath, R)
# =============================================================================


@pytest.mark.parametrize(
    "dataset",
    [
        "test_gamma_data_ipp-near_0",
        "test_gamma_data_ipp-near_1",
        "test_gamma_data_ipp-near_2",
        "test_gamma_data_ipp-near_m10",
        "test_gamma_data_ipp-near_m55",
        "test_gamma_data_ipp-factorials",
    ],
)
def test_special_boost_lgamma(dataset: str) -> None:
    data = _load_scipy_special_npz("boost.npz")[dataset]
    x = data[:, 0]
    expected = data[:, 2]
    mask = np.isfinite(expected)
    _assert_close(
        so.special.lgamma(x[mask]),
        expected[mask],
        rtol=1e-13,
        atol=1e-13,
        label=f"Boost {dataset}",
    )


@pytest.mark.parametrize(
    ("dataset", "rtol", "atol"),
    [
        ("digamma_data_ipp-digamma_data", 1e-14, 1e-14),
        ("digamma_neg_data_ipp-digamma_neg_data", 1e-12, 1e-13),
        ("digamma_root_data_ipp-digamma_root_data", 1e-11, 1e-14),
        ("digamma_small_data_ipp-digamma_small_data", 1e-14, 1e-14),
    ],
)
def test_special_boost_digamma_and_gauss_special_values(
    dataset: str,
    rtol: float,
    atol: float,
) -> None:
    data = _load_scipy_special_npz("boost.npz")[dataset]
    _assert_close(
        so.special.digamma(data[:, 0]),
        data[:, 1],
        rtol=rtol,
        atol=atol,
        label=f"Boost {dataset}",
    )

    # Absorbed from scipy/special/tests/test_digamma.py::test_special_values (Gauss theorem)
    euler = 0.5772156649015328606
    gauss_cases = [
        (1.0, -euler),
        (0.5, -2.0 * np.log(2.0) - euler),
        (1.0 / 3.0, -np.pi / (2.0 * np.sqrt(3.0)) - 1.5 * np.log(3.0) - euler),
        (0.25, -np.pi / 2.0 - 3.0 * np.log(2.0) - euler),
        (1.0 / 6.0, -np.pi * np.sqrt(3.0) / 2.0 - 2.0 * np.log(2.0) - 1.5 * np.log(3.0) - euler),
        (
            0.125,
            -np.pi / 2.0
            - 4.0 * np.log(2.0)
            - (np.pi + np.log(2.0 + np.sqrt(2.0)) - np.log(2.0 - np.sqrt(2.0))) / np.sqrt(2.0)
            - euler,
        ),
    ]
    xs = np.array([c[0] for c in gauss_cases])
    expected = np.array([c[1] for c in gauss_cases])
    _assert_close(so.special.digamma(xs), expected, rtol=1e-14, atol=1e-14, label="Gauss digamma")


@pytest.mark.parametrize(
    "dataset",
    [
        "beta_exp_data_ipp-beta_exp_data",
        "beta_med_data_ipp-beta_med_data",
    ],
)
def test_special_boost_lbeta(dataset: str) -> None:
    data = _load_scipy_special_npz("boost.npz")[dataset]
    mask = np.isfinite(data[:, 2]) & (data[:, 2] > 0.0)
    expected = np.log(data[mask, 2])
    actual = so.special.lbeta(data[mask, 0], data[mask, 1])
    _assert_close(actual, expected, rtol=1e-13, atol=1e-13, label=f"Boost {dataset}")


def test_special_boost_and_local_gammainc_gammaincc() -> None:
    boost = _load_scipy_special_npz("boost.npz")
    local = _load_scipy_special_npz("local.npz")

    for ds, rtol in [
        ("igamma_small_data_ipp-igamma_small_data", 1e-13),
        ("igamma_med_data_ipp-igamma_med_data", 1e-12),
        ("igamma_int_data_ipp-igamma_int_data", 1e-12),
        ("igamma_big_data_ipp-igamma_big_data", 1e-11),
    ]:
        d = boost[ds]
        _assert_close(
            so.special.gammainc(d[:, 0], d[:, 1]),
            d[:, 5],
            rtol=rtol,
            atol=1e-300,
            label=f"gammainc {ds}",
        )

    for ds, rtol in [
        ("igamma_med_data_ipp-igamma_med_data", 1e-12),
        ("igamma_int_data_ipp-igamma_int_data", 1e-12),
        ("igamma_big_data_ipp-igamma_big_data", 1e-10),
    ]:
        d = boost[ds]
        _assert_close(
            so.special.gammaincc(d[:, 0], d[:, 1]),
            d[:, 3],
            rtol=rtol,
            atol=1e-300,
            label=f"gammaincc {ds}",
        )

    d_inc = local["gammainc"]
    _assert_close(
        so.special.gammainc(d_inc[:, 0], d_inc[:, 1]),
        d_inc[:, 2],
        rtol=1e-11,
        atol=1e-300,
        label="local.npz gammainc",
    )
    d_incc = local["gammaincc"]
    _assert_close(
        so.special.gammaincc(d_incc[:, 0], d_incc[:, 1]),
        d_incc[:, 2],
        rtol=1e-11,
        atol=1e-300,
        label="local.npz gammaincc",
    )


def test_special_boost_gammaincc_small_a_cancellation() -> None:
    d = _load_scipy_special_npz("boost.npz")["igamma_small_data_ipp-igamma_small_data"]
    _assert_close(
        so.special.gammaincc(d[:, 0], d[:, 1]),
        d[:, 3],
        rtol=1e-12,
        atol=1e-300,
        label="Boost igamma_small_data gammaincc",
    )
    _assert_close(
        so.special.gammaincc(1e-10, 1.0),
        sc.gammaincc(1e-10, 1.0),
        rtol=1e-12,
        atol=1e-300,
        label="SciPy gammaincc(1e-10, 1.0)",
    )


def test_special_boost_gammaincinv_gammainccinv() -> None:
    boost = _load_scipy_special_npz("boost.npz")
    for ds in (
        "gamma_inv_data_ipp-gamma_inv_data",
        "gamma_inv_big_data_ipp-gamma_inv_big_data",
    ):
        d = boost[ds]
        _assert_close(
            so.special.gammaincinv(d[:, 0], d[:, 1]),
            d[:, 2],
            rtol=1e-13,
            atol=1e-15,
            label=f"gammaincinv {ds}",
        )
        _assert_close(
            so.special.gammainccinv(d[:, 0], d[:, 1]),
            d[:, 3],
            rtol=1e-13,
            atol=1e-15,
            label=f"gammainccinv {ds}",
        )


def test_special_boost_gammaincinv_small_a() -> None:
    d = _load_scipy_special_npz("boost.npz")["gamma_inv_small_data_ipp-gamma_inv_small_data"]
    m_inv = d[:, 2] > 0.0
    _assert_close(
        so.special.gammaincinv(d[m_inv, 0], d[m_inv, 1]),
        d[m_inv, 2],
        rtol=1e-10,
        atol=1e-300,
        label="Boost gamma_inv_small_data gammaincinv",
    )
    m_cinv = d[:, 3] > 0.0
    _assert_close(
        so.special.gammainccinv(d[m_cinv, 0], d[m_cinv, 1]),
        d[m_cinv, 3],
        rtol=1e-10,
        atol=1e-300,
        label="Boost gamma_inv_small_data gammainccinv",
    )


@pytest.mark.parametrize(
    ("dataset", "rtol"),
    [
        ("ibeta_small_data_ipp-ibeta_small_data", 1e-12),
        ("ibeta_data_ipp-ibeta_data", 1e-12),
        ("ibeta_int_data_ipp-ibeta_int_data", 1e-12),
        ("ibeta_large_data_ipp-ibeta_large_data", 1e-9),
    ],
)
def test_special_boost_betainc_betaincc(dataset: str, rtol: float) -> None:
    d = _load_scipy_special_npz("boost.npz")[dataset]
    _assert_close(
        so.special.betainc(d[:, 0], d[:, 1], d[:, 2]),
        d[:, 5],
        rtol=rtol,
        atol=1e-300,
        label=f"betainc {dataset}",
    )
    _assert_close(
        so.special.betaincc(d[:, 0], d[:, 1], d[:, 2]),
        d[:, 6],
        rtol=rtol,
        atol=1e-300,
        label=f"betaincc {dataset}",
    )


def test_special_betaincinv_betainccinv_tails_and_scipy_tiny_y() -> None:
    # Absorbed from scipy/special/tests/test_basic.py::TestBetaInc::test_betaincinv_tiny_y
    # (Boost issue #961 regression cases down to p = 7.7e-307)
    tiny_cases = [
        (14.208308325339239, 14.208308325339239, 7.703145458496392e-307, 8.566004561846704e-23),
        (14.0, 14.5, 1e-280, 2.9343915006642424e-21),
        (3.5, 15.0, 4e-95, 1.3290751429289227e-28),
        (10.0, 1.25, 2e-234, 3.982659092143654e-24),
        (4.0, 99997.0, 5e-88, 3.309800566862242e-27),
    ]
    for a, b, y, ref in tiny_cases:
        _assert_close(
            so.special.betaincinv(a, b, y),
            ref,
            rtol=1e-13,
            atol=0.0,
            label=f"betaincinv_tiny_y({a},{b},{y})",
        )

    # Extreme tails across small (a,b=0.05) and large (a,b=500) balanced/moderate regimes
    ps = np.array([1e-100, 1e-30, 1e-15, 1e-6, 0.5, 1.0 - 1e-12])
    for a, b in [
        (0.05, 0.05),
        (0.05, 5.0),
        (5.0, 0.05),
        (2.5, 4.5),
        (500.0, 500.0),
        (500.0, 2.0),
        (2.0, 500.0),
    ]:
        ref_inv = sc.betaincinv(a, b, ps)
        act_inv = so.special.betaincinv(a, b, ps)
        # Skip subnormal/f64-underflow points where SciPy clamps at DBL_MIN (2.225e-308)
        m_repr = ref_inv > 1e-300
        _assert_close(
            act_inv[m_repr],
            ref_inv[m_repr],
            rtol=1e-10,
            atol=1e-300,
            label=f"betaincinv({a},{b})",
        )
        assert np.all(act_inv[~m_repr] <= 1e-300)

        ref_cinv = sc.betainccinv(a, b, ps)
        act_cinv = so.special.betainccinv(a, b, ps)
        m_crepr = ref_cinv > 1e-300
        _assert_close(
            act_cinv[m_crepr],
            ref_cinv[m_crepr],
            rtol=1e-9,
            atol=1e-300,
            label=f"betainccinv({a},{b})",
        )
        assert np.all(act_cinv[~m_crepr] <= 1e-300)


def test_special_boost_betaincinv_extreme_skew() -> None:
    d = _load_scipy_special_npz("boost.npz")["ibeta_inv_data_ipp-ibeta_inv_data"]
    m_i = d[:, 3] > 1e-300
    _assert_close(
        so.special.betaincinv(d[m_i, 0], d[m_i, 1], d[m_i, 2]),
        d[m_i, 3],
        rtol=1e-9,
        atol=1e-12,
        label="Boost ibeta_inv_data betaincinv",
    )
    m_ci = d[:, 4] > 1e-300
    _assert_close(
        so.special.betainccinv(d[m_ci, 0], d[m_ci, 1], d[m_ci, 2]),
        d[m_ci, 4],
        rtol=1e-9,
        atol=1e-12,
        label="Boost ibeta_inv_data betainccinv",
    )
    _assert_close(
        so.special.betaincinv(500.0, 0.05, 0.5),
        sc.betaincinv(500.0, 0.05, 0.5),
        rtol=1e-10,
        atol=1e-12,
        label="betaincinv(500, 0.05, 0.5)",
    )


def test_special_boost_erf_erfc_erfcx_erfinv_erfcinv() -> None:
    boost = _load_scipy_special_npz("boost.npz")
    for ds in (
        "erf_data_ipp-erf_data",
        "erf_large_data_ipp-erf_large_data",
        "erf_small_data_ipp-erf_small_data",
    ):
        d = boost[ds]
        _assert_close(so.special.erf(d[:, 0]), d[:, 1], rtol=1e-14, atol=1e-300, label=f"erf {ds}")
        _assert_close(
            so.special.erfc(d[:, 0]), d[:, 2], rtol=1e-14, atol=1e-300, label=f"erfc {ds}"
        )

    d_inv = boost["erf_inv_data_ipp-erf_inv_data"]
    _assert_close(so.special.erfinv(d_inv[:, 0]), d_inv[:, 1], rtol=1e-14, atol=1e-15)

    for ds in (
        "erfc_inv_data_ipp-erfc_inv_data",
        "erfc_inv_big_data_ipp-erfc_inv_big_data",
    ):
        d = boost[ds]
        m = (d[:, 0] > 0.0) & np.isfinite(d[:, 1])
        _assert_close(
            so.special.erfcinv(d[m, 0]),
            d[m, 1],
            rtol=1e-14,
            atol=1e-15,
            label=f"erfcinv {ds}",
        )

    # Absorbed from scipy/special/tests/test_erfinv.py::test_erfinv_asympt (gh-12758)
    x_tiny = np.array([1e-20, 1e-15, 1e-14, 1e-10, 1e-8, 0.9e-7, 1.1e-7, 1e-6])
    _assert_close(so.special.erfinv(x_tiny), sc.erfinv(x_tiny), rtol=1e-15, atol=0.0)
    _assert_close(so.special.erf(so.special.erfinv(x_tiny)), x_tiny, rtol=5e-15, atol=0.0)

    # Complement identity erfcinv(1 - x) == erfinv(x)
    grid = np.linspace(-0.99, 0.99, 101)
    _assert_close(so.special.erfcinv(1.0 - grid), so.special.erfinv(grid), rtol=1e-14, atol=1e-14)

    # Scaled complementary error function across negative and large positive arguments
    x_erfcx = np.array([-25.0, -10.0, -5.0, 0.0, 5.0, 50.0, 500.0, 1e6])
    _assert_close(so.special.erfcx(x_erfcx), sc.erfcx(x_erfcx), rtol=1e-13, atol=1e-300)


def test_special_log_ndtr_extreme_tails() -> None:
    # Deep negative tail down to x = -1e3
    x_neg = np.array([-1000.0, -500.0, -200.0, -100.0, -50.0, -37.0, -20.0, -10.0, -1.0, 0.0])
    _assert_close(
        so.special.log_ndtr(x_neg),
        sc.log_ndtr(x_neg),
        rtol=1e-13,
        atol=1e-14,
        label="log_ndtr negative extreme",
    )

    # Absorbed from scipy/special/tests/test_ndtr.py::TestLogNdtr (x in [8, 37.1] down to -1e-301)
    x_pos = np.array([8.001, 8.06, 8.5, 10.0, 12.0, 16.0, 20.3, 26.2, 30.9, 34.9, 37.1])
    _assert_close(
        so.special.log_ndtr(x_pos),
        sc.log_ndtr(x_pos),
        rtol=2e-13,
        atol=0.0,
        label="log_ndtr positive extreme (SciPy TestLogNdtr)",
    )


@pytest.mark.parametrize(
    "dataset",
    [
        "owens_t_ipp-owens_t",
        "owens_t_large_data_ipp-owens_t_large_data",
    ],
)
def test_special_boost_owens_t(dataset: str) -> None:
    d = _load_scipy_special_npz("boost.npz")[dataset]
    _assert_close(
        so.special.owens_t(d[:, 0], d[:, 1]),
        d[:, 2],
        rtol=1e-13,
        atol=1e-300,
        label=f"Boost {dataset}",
    )


def test_special_boost_bessel_and_negative_large_nu() -> None:
    boost = _load_scipy_special_npz("boost.npz")

    for ds in ("bessel_i_data_ipp-bessel_i_data", "bessel_i_int_data_ipp-bessel_i_int_data"):
        d = boost[ds]
        m = np.isfinite(d[:, 2])
        _assert_close(
            so.special.bessel_iv(d[m, 0], d[m, 1]),
            d[m, 2],
            rtol=1e-12,
            atol=1e-300,
            label=f"Boost {ds}",
        )

    for ds in ("bessel_k_data_ipp-bessel_k_data", "bessel_k_int_data_ipp-bessel_k_int_data"):
        d = boost[ds]
        m = np.isfinite(d[:, 2])
        _assert_close(
            so.special.bessel_kv(d[m, 0], d[m, 1]),
            d[m, 2],
            rtol=1e-12,
            atol=1e-300,
            label=f"Boost {ds}",
        )

    # Cross-check order-0 and order-1 integer slices against bessel_{i0,i1,k0,k1} & scaled forms
    d_i_int = boost["bessel_i_int_data_ipp-bessel_i_int_data"]
    for order, fn, sc_fn in [
        (0.0, so.special.bessel_i0, sc.i0),
        (1.0, so.special.bessel_i1, sc.i1),
    ]:
        xs = d_i_int[
            (d_i_int[:, 0] == order) & (d_i_int[:, 1] >= 0.0) & np.isfinite(d_i_int[:, 2])
        ][:, 1]
        if len(xs) > 0:
            _assert_close(fn(xs), sc_fn(xs), rtol=1e-13, atol=1e-300)

    d_k_int = boost["bessel_k_int_data_ipp-bessel_k_int_data"]
    for order, fn, sc_fn in [
        (0.0, so.special.bessel_k0, sc.k0),
        (1.0, so.special.bessel_k1, sc.k1),
    ]:
        xs = d_k_int[(d_k_int[:, 0] == order) & (d_k_int[:, 1] > 0.0) & np.isfinite(d_k_int[:, 2])][
            :, 1
        ]
        if len(xs) > 0:
            _assert_close(fn(xs), sc_fn(xs), rtol=1e-13, atol=1e-300)

    # Negative fractional/integer orders & large orders
    xs = np.array([0.5, 2.0, 10.0, 25.0])
    for nu in (-5.5, -3.0, -2.5, -1.5, -0.5, 15.0, 30.0, 50.0):
        _assert_close(
            so.special.bessel_iv(nu, xs),
            sc.iv(nu, xs),
            rtol=1e-12,
            atol=1e-300,
            label=f"bessel_iv(nu={nu})",
        )
        _assert_close(
            so.special.bessel_kv(nu, xs),
            sc.kv(nu, xs),
            rtol=1e-12,
            atol=1e-300,
            label=f"bessel_kv(nu={nu})",
        )

    # Absorbed from scipy/special/tests/test_basic.py::TestBessel
    assert so.special.bessel_kv(0.0, 1e19) == 0.0
    _assert_close(so.special.bessel_iv(-0.5, 1.0), 1.231200214592967, rtol=1e-14, atol=0.0)


def test_special_boost_nchisq_and_large_noncentral() -> None:
    boost = _load_scipy_special_npz("boost.npz")
    for ds in ("nccs_ipp-nccs", "nccs_big_ipp-nccs_big"):
        d = boost[ds]
        # Boost nccs columns: (df, nc, x, cdf, sf)
        _assert_close(
            so.special.nchisq_cdf(d[:, 2], d[:, 0], d[:, 1]),
            d[:, 3],
            rtol=1e-12,
            atol=1e-300,
            label=f"nchisq_cdf {ds}",
        )
        _assert_close(
            so.special.nchisq_sf(d[:, 2], d[:, 0], d[:, 1]),
            d[:, 4],
            rtol=1e-12,
            atol=1e-300,
            label=f"nchisq_sf {ds}",
        )

    # Large noncentrality (nc = 100, 500) for nchisq, nct (all 4 quadrants), and ncf
    for x, df, nc in [
        (120.0, 10.0, 100.0),
        (150.0, 5.0, 100.0),
        (450.0, 20.0, 500.0),
        (550.0, 20.0, 500.0),
        (600.0, 50.0, 500.0),
    ]:
        _assert_close(so.special.nchisq_cdf(x, df, nc), stats.ncx2.cdf(x, df, nc), rtol=1e-12)
        _assert_close(so.special.nchisq_sf(x, df, nc), stats.ncx2.sf(x, df, nc), rtol=1e-12)

    nct_cases = [
        (1.5, 5.0, 2.0),
        (-1.5, 5.0, 2.0),
        (1.5, 5.0, -2.0),
        (-1.5, 5.0, -2.0),
        (0.0, 5.0, 2.0),
        (0.0, 5.0, -2.0),
        (100.0, 10.0, 100.0),
        (120.0, 20.0, 100.0),
        (-100.0, 10.0, -100.0),
        (500.0, 30.0, 500.0),
        (-500.0, 30.0, -500.0),
        (50.0, 5.0, 100.0),
    ]
    for x, df, nc in nct_cases:
        _assert_close(
            so.special.nct_cdf(x, df, nc),
            stats.nct.cdf(x, df, nc),
            rtol=1e-11,
            atol=1e-13,
            label=f"nct_cdf({x},{df},{nc})",
        )

    ncf_cases = [
        (5.0, 2.0, 10.0, 100.0),
        (25.0, 5.0, 20.0, 100.0),
        (40.0, 10.0, 40.0, 500.0),
        (60.0, 15.0, 30.0, 500.0),
        (100.0, 10.0, 40.0, 500.0),
    ]
    for x, df1, df2, nc in ncf_cases:
        _assert_close(
            so.special.ncf_cdf(x, df1, df2, nc),
            stats.ncf.cdf(x, df1, df2, nc),
            rtol=1e-11,
            atol=1e-13,
            label=f"ncf_cdf({x},{df1},{df2},{nc})",
        )


def test_special_hyp1f1_scipy_regressions() -> None:
    # Absorbed from scipy/special/tests/test_hypergeometric.py::TestHyp1f1 and test_basic.py
    cases = [
        (0.01, 150.0, -4.0, 0.99973683897677527773, 1e-14),  # gh-3492
        (1.0, 5.0, 0.01, 1.0020033381011970966, 1e-14),  # gh-3593
        (50.0, 100.0, 0.01, 1.0050126452421463411, 1e-14),  # gh-3593
        (1.0, 0.3, -1e3, -7.011932249442947651455e-4, 1e-13),  # gh-14149
        (1.0, 0.3, -1e4, -7.001190321418937164734e-5, 1e-13),  # gh-14149
        (9.0, 8.5, -350.0, -5.224090831922378361082e-20, 1e-13),  # gh-17120
        (9.0, 8.5, -355.0, -4.595407159813368193322e-20, 1e-13),  # gh-17120
        (75.0, -123.5, 15.0, 3.425753920814889017493e6, 1e-13),
        (-10.0, 2.5, 2.5, 0.0365323664364104338721, 1e-12),  # boost#833
        (-1.0, -2.0, 2.0, 2.0, 1e-14),  # gh-11099
        (-1.0, -4.0, 10.0, 3.5, 1e-14),  # gh-11099
        (0.5, 1.5, -1000.0, 0.028024956081989643, 1e-13),  # gh-2282
        (100.0, 100.0, 0.89, 2.4351296512898745592, 1e-14),
        (-100.0, 100.0, 0.89, 0.40739062490768104667, 1e-14),
        (1.5, 100.0, 59.99, 3.8073513625965598107, 1e-14),
        (-1.5, 100.0, 59.99, 0.25099240047125826943, 1e-14),
        (-10.0, 1.0, 1.5, 0.41801777430943080357, 1e-13),
        (-25.0, 1.0, 1.5, 0.25114491646037839809, 1e-12),
        (-50.0, 1.0, 1.5, -0.25683643975194756115, 1e-10),
        (2.0, 5.0, 80.0, float(sc.hyp1f1(2.0, 5.0, 80.0)), 1e-13),
        (1.0, 2.0, -200.0, 0.005, 1e-14),
    ]
    for a, b, z, expected, rtol in cases:
        _assert_close(
            so.special.hyp1f1(a, b, z),
            expected,
            rtol=rtol,
            atol=0.0,
            label=f"hyp1f1({a},{b},{z})",
        )

    # gh-2957 continuity across exp(-709.78...) underflow threshold
    h1 = so.special.hyp1f1(0.5, 1.5, -709.7827128933)
    h2 = so.special.hyp1f1(0.5, 1.5, -709.7827128934)
    _assert_close(h1, h2, rtol=0.0, atol=1e-12, label="hyp1f1 gh-2957 continuity")
    _assert_close(h1, sc.hyp1f1(0.5, 1.5, -709.7827128933), rtol=1e-13, atol=0.0)


def test_special_hyp1f1_neg_z_kummer_polynomial_bug() -> None:
    cases = [
        (5.0, 2.0, -50.0),
        (5.0, 2.0, -100.0),
        (2.5, 1.5, -50.0),
        (3.0, 1.0, -80.0),
    ]
    for a, b, z in cases:
        _assert_close(
            so.special.hyp1f1(a, b, z),
            sc.hyp1f1(a, b, z),
            rtol=1e-11,
            atol=0.0,
            label=f"hyp1f1({a},{b},{z})",
        )


def test_special_hyp1f1_neg_int_edge_bugs() -> None:
    _assert_close(so.special.hyp1f1(-2.0, -2.0, 1.0), 2.5, rtol=1e-14, atol=1e-14)
    _assert_close(
        so.special.hyp1f1(-150.0, 1.0, 1.5),
        -0.173364795515420454496,
        rtol=1e-12,
        atol=0.0,
    )


def test_special_hyp2f1_near_one_large_neg_z_and_neg_params() -> None:
    cases = [
        # Near z = 1 (including c - a - b integer logarithmic cases)
        (0.5, 0.5, 1.5, 0.99),
        (0.5, 0.5, 1.5, 0.9999),
        (1.0, 2.0, 4.0, 0.99),
        (0.5, 1.5, 2.5, 0.999),
        (1.0, 1.0, 2.0, 0.99),
        (1.0, 2.0, 3.0, 0.999),
        (0.5, 0.5, 1.0, 0.99),
        (2.0, 2.0, 4.0, 0.95),
        (1.5, 2.5, 4.0, 0.99),
        # Large negative z (Pfaff / linear transformation regimes)
        (1.5, 2.5, 5.0, -5.0),
        (0.5, 1.0, 2.0, -10.0),
        (0.5, 0.5, 1.5, -20.0),
        (2.5, 3.5, 5.0, -50.0),
        (0.5, 1.5, 2.0, -100.0),
        (3.0, 4.0, 2.0, -5.0),
        # Negative integer & non-integer parameters
        (-2.0, 3.0, 4.0, 0.5),
        (-3.0, 1.5, 2.5, 0.9),
        (-1.5, 0.5, 2.5, 0.7),
        (-2.5, -1.5, 3.5, 0.9),
        (2.0, 3.0, 1.5, 0.8),
    ]
    for a, b, c, z in cases:
        _assert_close(
            so.special.hyp2f1(a, b, c, z),
            sc.hyp2f1(a, b, c, z),
            rtol=1e-12,
            atol=1e-14,
            label=f"hyp2f1({a},{b},{c},{z})",
        )


def test_special_hyp2f1_scipy_edge_bugs() -> None:
    _assert_close(so.special.hyp2f1(0.5, 0.2, -10.0, 0.0), 1.0, rtol=1e-14, atol=1e-14)
    _assert_close(
        so.special.hyp2f1(-102.1, -20.3, -80.8, -1.0),
        45143784.46783885,
        rtol=1e-10,
        atol=0.0,
    )


def test_special_lambert_w_branch_point_and_subnormals() -> None:
    # Near branch point x = -1/e + eps: verified against 50-digit mpmath
    # (note: StatOxide achieves ~3e-11 accuracy at eps=1e-12, outperforming SciPy's ~2e-6 error)
    e_inv = -np.exp(-1.0)
    with mp.workdps(50):
        for eps in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
            x = float(e_inv + eps)
            ref_w0 = float(mp.lambertw(mp.mpf(x), 0).real)
            ref_wm1 = float(mp.lambertw(mp.mpf(x), -1).real)
            _assert_close(
                so.special.lambert_w0(x),
                ref_w0,
                rtol=1e-10,
                atol=1e-10,
                label=f"lambert_w0(-1/e+{eps})",
            )
            _assert_close(
                so.special.lambert_wm1(x),
                ref_wm1,
                rtol=1e-10,
                atol=1e-10,
                label=f"lambert_wm1(-1/e+{eps})",
            )

    _assert_close(so.special.lambert_w0(e_inv), -1.0, rtol=1e-13, atol=1e-13)
    _assert_close(so.special.lambert_wm1(e_inv), -1.0, rtol=1e-13, atol=1e-13)

    x_large = np.array([1e6, 1e12, 1e50, 1e100])
    _assert_close(
        so.special.lambert_w0(x_large), sc.lambertw(x_large, k=0).real, rtol=1e-13, atol=1e-14
    )
    x_tiny_neg = np.array([-1e-20, -1e-50, -1e-100, -1e-200])
    _assert_close(
        so.special.lambert_wm1(x_tiny_neg),
        sc.lambertw(x_tiny_neg, k=-1).real,
        rtol=1e-13,
        atol=1e-14,
    )

    # Absorbed from scipy/special/tests/test_lambertw.py::test_lambertw_subnormal_k0 (gh-16291)
    for z in (1e-310, 1e-320, -1e-310):
        assert so.special.lambert_w0(z) == z


def test_special_polygamma_high_order_and_domain_edges() -> None:
    xs = np.array([0.1, 0.5, 1.0, 2.5, 10.0, 50.0, 200.0])
    for n in (5, 6):
        _assert_close(
            so.special.polygamma(n, xs),
            sc.polygamma(n, xs),
            rtol=1e-12,
            atol=1e-13,
            label=f"polygamma({n})",
        )

    # NaN / Inf / domain boundary discipline (absorbed from SciPy test_gammainc/erfinv/ndtr)
    assert np.isnan(so.special.lgamma(np.nan))
    assert np.isposinf(so.special.lgamma(np.inf))
    assert np.isposinf(so.special.lgamma(0.0))
    assert np.isposinf(so.special.lgamma(-1.0))
    assert np.isnan(so.special.digamma(np.nan))
    assert np.isnan(so.special.digamma(-2.0))
    assert so.special.erf(np.inf) == 1.0
    assert so.special.erf(-np.inf) == -1.0
    assert np.isnan(so.special.erf(np.nan))
    assert so.special.erfc(np.inf) == 0.0
    assert so.special.erfc(-np.inf) == 2.0
    assert np.isposinf(so.special.erfinv(1.0))
    assert np.isneginf(so.special.erfinv(-1.0))
    assert np.isnan(so.special.erfinv(1.5))
    assert np.isposinf(so.special.erfcinv(0.0))
    assert np.isneginf(so.special.erfcinv(2.0))
    assert np.isnan(so.special.erfcinv(-0.1))
    assert np.isneginf(so.special.norm_ppf(0.0))
    assert np.isposinf(so.special.norm_ppf(1.0))
    assert np.isnan(so.special.norm_ppf(-0.1))
    assert np.isposinf(so.special.norm_isf(0.0))
    assert np.isneginf(so.special.norm_isf(1.0))
    assert np.isneginf(so.special.log_ndtr(-np.inf))
    assert so.special.log_ndtr(np.inf) == 0.0
    assert np.isnan(so.special.lambert_w0(-0.5))
    assert np.isneginf(so.special.lambert_wm1(0.0))
    assert np.isnan(so.special.lambert_wm1(0.1))
    assert so.special.gammainc(1.0, 0.0) == 0.0
    assert so.special.gammainc(1.0, np.inf) == 1.0
    assert so.special.gammainc(np.inf, 1.0) == 0.0
    assert np.isnan(so.special.gammainc(1.0, -1.0))
    assert np.isnan(so.special.gammainc(-1.0, 1.0))
    assert so.special.gammaincc(1.0, 0.0) == 1.0
    assert so.special.gammaincc(1.0, np.inf) == 0.0
    assert so.special.gammaincc(np.inf, 1.0) == 1.0
    assert so.special.betainc(2.0, 3.0, 0.0) == 0.0
    assert so.special.betainc(2.0, 3.0, 1.0) == 1.0
    assert np.isposinf(so.special.bessel_k0(0.0))
    assert np.isnan(so.special.bessel_k0(-1.0))
    assert so.special.bessel_i0(0.0) == 1.0
    assert so.special.bessel_i1(0.0) == 0.0
    assert so.special.owens_t(np.inf, 1.0) == 0.0


def test_special_gammainc_inf_inf_indeterminate_bug() -> None:
    assert np.isnan(so.special.gammainc(np.inf, np.inf))
    assert np.isnan(so.special.gammaincc(np.inf, np.inf))


@requires_r
def test_special_high_order_and_large_nc_vs_live_r() -> None:
    # Note: R's `pt()` switches to a rough normal approximation for |ncp| > 37.62,
    # so we cross-check R `pt()` at |ncp| = 35 (within R's exact series domain),
    # while nc = 100, 500 are verified against SciPy/Boost above.
    r_data = _run_r_json(
        """
cat(sprintf(
  '{"psi5":%s,"psi6":%s,"ncx_cdf":%s,"ncx_sf":%s,"nct":%s,"log_ndtr_neg":%s}',
  to_json_vec(psigamma(c(0.5, 2.0, 10.0), deriv = 5)),
  to_json_vec(psigamma(c(0.5, 2.0, 10.0), deriv = 6)),
  to_json_vec(pchisq(c(120, 550), df = c(10, 20), ncp = c(100, 500))),
  to_json_vec(pchisq(c(120, 550), df = c(10, 20), ncp = c(100, 500), lower.tail = FALSE)),
  to_json_vec(pt(c(35, -35, 20), df = c(10, 10, 30), ncp = c(35, -35, 25))),
  to_json_vec(pnorm(c(-1000, -500, -100), log.p = TRUE))
))
"""
    )
    _assert_close(so.special.polygamma(5, [0.5, 2.0, 10.0]), r_data["psi5"], rtol=1e-12)
    _assert_close(so.special.polygamma(6, [0.5, 2.0, 10.0]), r_data["psi6"], rtol=1e-12)
    _assert_close(
        so.special.nchisq_cdf([120.0, 550.0], [10.0, 20.0], [100.0, 500.0]),
        r_data["ncx_cdf"],
        rtol=1e-11,
    )
    _assert_close(
        so.special.nchisq_sf([120.0, 550.0], [10.0, 20.0], [100.0, 500.0]),
        r_data["ncx_sf"],
        rtol=1e-11,
    )
    _assert_close(
        so.special.nct_cdf([35.0, -35.0, 20.0], [10.0, 10.0, 30.0], [35.0, -35.0, 25.0]),
        r_data["nct"],
        rtol=1e-11,
    )
    _assert_close(
        so.special.log_ndtr([-1000.0, -500.0, -100.0]),
        r_data["log_ndtr_neg"],
        rtol=1e-13,
    )


# =============================================================================
# Pillar B: `so-dist` (16 zero-oracle families, unverified fields, edge regimes)
# =============================================================================


ZERO_ORACLE_CONTINUOUS_SPECS: list[tuple[str, dict[str, Any], Any, list[float], float]] = [
    ("half_normal", {"sigma": 2.3}, stats.halfnorm(scale=2.3), [0.1, 1.5, 5.0], 1e-12),
    (
        "truncated_normal",
        {"mu": 1.0, "sigma": 2.0, "low": -1.5, "high": 4.0},
        stats.truncnorm((-1.5 - 1.0) / 2.0, (4.0 - 1.0) / 2.0, loc=1.0, scale=2.0),
        [-1.0, 1.0, 3.5],
        1e-12,
    ),
    (
        "truncated_normal",
        {"mu": 0.0, "sigma": 1.0, "low": 5.0, "high": 8.0},
        stats.truncnorm(5.0, 8.0, loc=0.0, scale=1.0),
        [5.1, 5.5, 7.0],
        1e-9,
    ),
    (
        "truncated_normal",
        {"mu": 0.0, "sigma": 1.0, "low": -10.0, "high": -6.0},
        stats.truncnorm(-10.0, -6.0, loc=0.0, scale=1.0),
        [-9.0, -7.0, -6.1],
        1e-9,
    ),
    (
        "uniform",
        {"low": -2.5, "high": 4.5},
        stats.uniform(loc=-2.5, scale=7.0),
        [-2.0, 1.0, 4.0],
        1e-13,
    ),
    ("exponential", {"rate": 2.5}, stats.expon(scale=1.0 / 2.5), [0.1, 0.5, 2.0], 1e-12),
    ("exponential", {"scale": 3.2}, stats.expon(scale=3.2), [0.2, 2.5, 8.0], 1e-12),
    (
        "beta_prime",
        {"alpha": 3.5, "beta": 5.5},
        stats.betaprime(a=3.5, b=5.5),
        [0.2, 1.0, 4.0],
        1e-12,
    ),
    (
        "gompertz",
        {"shape": 0.8, "scale": 1.5},
        stats.gompertz(c=0.8, scale=1.5),
        [0.2, 1.0, 3.0],
        1e-9,
    ),
    (
        "generalized_gamma",
        {"scale": 2.0, "d": 3.5, "p": 1.5},
        stats.gengamma(a=3.5 / 1.5, c=1.5, scale=2.0),
        [0.5, 2.0, 5.0],
        1e-12,
    ),
    (
        "generalized_gamma",
        {"a": 2.5, "c": 1.8, "scale": 1.5},
        stats.gengamma(a=2.5, c=1.8, scale=1.5),
        [0.5, 2.0, 5.0],
        1e-12,
    ),
]


@pytest.mark.parametrize(
    ("name", "params", "sc_dist", "xs", "tol"),
    ZERO_ORACLE_CONTINUOUS_SPECS,
    ids=[f"{s[0]}_{i}" for i, s in enumerate(ZERO_ORACLE_CONTINUOUS_SPECS)],
)
def test_dist_zero_oracle_continuous_7_families(
    name: str,
    params: dict[str, Any],
    sc_dist: Any,
    xs: list[float],
    tol: float,
) -> None:
    probs = np.array([0.01, 0.25, 0.5, 0.75, 0.99])
    x_arr = np.asarray(xs, dtype=np.float64)
    res = so.dist.eval_continuous(name, params, x_arr, probs)

    _assert_close(res["pdf"], sc_dist.pdf(x_arr), rtol=tol, atol=tol, label=f"{name} pdf")
    _assert_close(
        res["log_pdf"], sc_dist.logpdf(x_arr), rtol=tol, atol=tol, label=f"{name} log_pdf"
    )
    _assert_close(res["cdf"], sc_dist.cdf(x_arr), rtol=tol, atol=tol, label=f"{name} cdf")
    _assert_close(res["sf"], sc_dist.sf(x_arr), rtol=tol, atol=tol, label=f"{name} sf")
    _assert_close(
        res["log_cdf"], sc_dist.logcdf(x_arr), rtol=tol, atol=tol, label=f"{name} log_cdf"
    )
    _assert_close(res["log_sf"], sc_dist.logsf(x_arr), rtol=tol, atol=tol, label=f"{name} log_sf")
    _assert_close(res["ppf"], sc_dist.ppf(probs), rtol=tol, atol=tol, label=f"{name} ppf")
    _assert_close(res["isf"], sc_dist.isf(probs), rtol=tol, atol=tol, label=f"{name} isf")

    sc_m, sc_v, sc_s, sc_k = sc_dist.stats(moments="mvsk")
    if name == "truncated_normal":
        # SciPy 1.18.1 loses 8.1e-9 in the fourth standardized moment on
        # [-10, -6]. Integrate centered moments directly for all three cases.
        with mp.workdps(70):
            lo, hi = sc_dist.support()
            mu, sigma = mp.mpf(params["mu"]), mp.mpf(params["sigma"])

            def integral(center: mp.mpf, power: int) -> mp.mpf:
                return mp.quad(
                    lambda x: (x - center) ** power * mp.exp(-((x - mu) / sigma) ** 2 / 2),
                    [lo, hi],
                )

            mass = integral(mu, 0)
            mean = mu + integral(mu, 1) / mass
            sc_k = float(mass * integral(mean, 4) / integral(mean, 2) ** 2 - 3)
    for field, sc_val in [
        ("mean", float(sc_m)),
        ("variance", float(sc_v)),
        ("skewness", float(sc_s)),
        ("excess_kurtosis", float(sc_k)),
    ]:
        if np.isfinite(sc_val):
            assert res[field] is not None
            _assert_close(res[field], sc_val, rtol=tol, atol=tol, label=f"{name} {field}")
        else:
            assert res[field] is None

    if name == "beta_prime":
        # SciPy uses generic quadrature (~2e-12 error) for betaprime.entropy();
        # verify StatOxide against the exact analytic closed form to 1e-13.
        a_bp, b_bp = params["alpha"], params["beta"]
        exact_ent = float(
            sc.betaln(a_bp, b_bp)
            - (a_bp - 1.0) * sc.digamma(a_bp)
            - (b_bp + 1.0) * sc.digamma(b_bp)
            + (a_bp + b_bp) * sc.digamma(a_bp + b_bp)
        )
        _assert_close(res["entropy"], exact_ent, rtol=1e-13, atol=1e-13, label="beta_prime entropy")
    else:
        _assert_close(
            res["entropy"], float(sc_dist.entropy()), rtol=tol, atol=tol, label=f"{name} entropy"
        )
    sc_lo, sc_hi = sc_dist.support()
    _assert_close(res["support"][0], sc_lo, rtol=tol, atol=tol, label=f"{name} support[0]")
    _assert_close(res["support"][1], sc_hi, rtol=tol, atol=tol, label=f"{name} support[1]")


def test_dist_zero_oracle_discrete_5_families() -> None:
    probs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])

    # 1. discrete_uniform (inclusive [low, high] vs scipy.stats.randint [low, high+1))
    ks_du = np.array([-4, -3, 0, 5, 6], dtype=np.int64)
    sc_du = stats.randint(-3, 6)
    r_du = so.dist.eval_discrete("discrete_uniform", {"low": -3, "high": 5}, ks_du, probs)
    _assert_close(r_du["pmf"], sc_du.pmf(ks_du), rtol=1e-13, atol=1e-14)
    _assert_close(r_du["log_pmf"][1:4], sc_du.logpmf(ks_du[1:4]), rtol=1e-13, atol=1e-14)
    assert np.isneginf(r_du["log_pmf"][0]) and np.isneginf(r_du["log_pmf"][-1])
    _assert_close(r_du["cdf"], sc_du.cdf(ks_du), rtol=1e-13, atol=1e-14)
    _assert_close(r_du["sf"], sc_du.sf(ks_du), rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(r_du["ppf"], sc_du.ppf(probs).astype(np.int64))
    np.testing.assert_array_equal(r_du["isf"], sc_du.isf(probs).astype(np.int64))
    _assert_close(r_du["mean"], float(sc_du.mean()), rtol=1e-13)
    _assert_close(r_du["variance"], float(sc_du.var()), rtol=1e-13)
    _assert_close(r_du["entropy"], float(sc_du.entropy()), rtol=1e-13)
    assert r_du["support"] == (-3, 5)

    # 2. categorical
    p_cat = np.array([0.1, 0.25, 0.4, 0.15, 0.1])
    ks_cat = np.array([-1, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    sc_cat = stats.rv_discrete(values=(np.arange(len(p_cat)), p_cat))
    r_cat = so.dist.eval_discrete("categorical", {"probs": p_cat}, ks_cat, probs)
    _assert_close(r_cat["pmf"], sc_cat.pmf(ks_cat), rtol=1e-13, atol=1e-14)
    _assert_close(r_cat["log_pmf"][1:6], sc_cat.logpmf(ks_cat[1:6]), rtol=1e-13, atol=1e-14)
    assert np.isneginf(r_cat["log_pmf"][0]) and np.isneginf(r_cat["log_pmf"][-1])
    _assert_close(r_cat["cdf"], sc_cat.cdf(ks_cat), rtol=1e-13, atol=1e-14)
    _assert_close(r_cat["sf"], sc_cat.sf(ks_cat), rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(r_cat["ppf"], sc_cat.ppf(probs).astype(np.int64))
    np.testing.assert_array_equal(r_cat["isf"], sc_cat.isf(probs).astype(np.int64))
    _assert_close(r_cat["mean"], float(sc_cat.mean()), rtol=1e-13)
    _assert_close(r_cat["variance"], float(sc_cat.var()), rtol=1e-13)
    _assert_close(r_cat["entropy"], float(sc_cat.entropy()), rtol=1e-13)
    assert r_cat["support"] == (0, 4)

    # 3. zip (Zero-Inflated Poisson)
    pi_z, lam_z = 0.3, 3.5
    ks_z = np.array([-1, 0, 1, 2, 4, 8, 12], dtype=np.int64)
    po = stats.poisson(lam_z)
    r_zip = so.dist.eval_discrete("zip", {"pi": pi_z, "lambda": lam_z}, ks_z, probs)
    ref_pmf = np.where(
        ks_z < 0,
        0.0,
        np.where(ks_z == 0, pi_z + (1.0 - pi_z) * po.pmf(0), (1.0 - pi_z) * po.pmf(ks_z)),
    )
    ref_cdf = np.where(ks_z < 0, 0.0, pi_z + (1.0 - pi_z) * po.cdf(ks_z))
    ref_sf = np.where(ks_z < 0, 1.0, (1.0 - pi_z) * po.sf(ks_z))
    _assert_close(r_zip["pmf"], ref_pmf, rtol=1e-12, atol=1e-13)
    _assert_close(r_zip["log_pmf"][ks_z >= 0], np.log(ref_pmf[ks_z >= 0]), rtol=1e-12, atol=1e-13)
    assert np.isneginf(r_zip["log_pmf"][0])
    _assert_close(r_zip["cdf"], ref_cdf, rtol=1e-12, atol=1e-13)
    _assert_close(r_zip["sf"], ref_sf, rtol=1e-12, atol=1e-13)
    _assert_close(r_zip["mean"], (1.0 - pi_z) * lam_z, rtol=1e-13)
    _assert_close(r_zip["variance"], (1.0 - pi_z) * lam_z * (1.0 + pi_z * lam_z), rtol=1e-13)
    ks_all = np.arange(0, 80)
    pmf_all = np.where(ks_all == 0, pi_z + (1.0 - pi_z) * po.pmf(0), (1.0 - pi_z) * po.pmf(ks_all))
    ref_ent_zip = float(-np.sum(pmf_all[pmf_all > 0] * np.log(pmf_all[pmf_all > 0])))
    _assert_close(r_zip["entropy"], ref_ent_zip, rtol=1e-12)
    assert r_zip["support"] == (0, None)
    # Quantile monotonicity and exact inverse property
    for p_val, q_k in zip(probs, r_zip["ppf"], strict=True):
        c_at = pi_z + (1.0 - pi_z) * float(po.cdf(int(q_k)))
        assert c_at >= p_val - 1e-15
        if q_k > 0:
            assert pi_z + (1.0 - pi_z) * float(po.cdf(int(q_k) - 1)) < p_val

    # 4. zinb (both (pi, r, p) and (pi, mu, alpha) parameterizations)
    pi_nb, r_nb, p_nb = 0.25, 4.0, 0.4
    mu_nb = r_nb * (1.0 - p_nb) / p_nb
    alpha_nb = 1.0 / r_nb
    ks_nb = np.array([-1, 0, 1, 3, 6, 12, 20], dtype=np.int64)
    nb = stats.nbinom(r_nb, p_nb)
    ref_nb_pmf = np.where(
        ks_nb < 0,
        0.0,
        np.where(ks_nb == 0, pi_nb + (1.0 - pi_nb) * nb.pmf(0), (1.0 - pi_nb) * nb.pmf(ks_nb)),
    )
    ref_nb_cdf = np.where(ks_nb < 0, 0.0, pi_nb + (1.0 - pi_nb) * nb.cdf(ks_nb))
    ref_nb_sf = np.where(ks_nb < 0, 1.0, (1.0 - pi_nb) * nb.sf(ks_nb))
    for params_zinb in (
        {"pi": pi_nb, "r": r_nb, "p": p_nb},
        {"pi": pi_nb, "mu": mu_nb, "alpha": alpha_nb},
    ):
        rz = so.dist.eval_discrete("zinb", params_zinb, ks_nb, probs)
        _assert_close(rz["pmf"], ref_nb_pmf, rtol=1e-12, atol=1e-13)
        _assert_close(rz["log_pmf"][ks_nb >= 0], np.log(ref_nb_pmf[ks_nb >= 0]), rtol=1e-12)
        _assert_close(rz["cdf"], ref_nb_cdf, rtol=1e-12, atol=1e-13)
        _assert_close(rz["sf"], ref_nb_sf, rtol=1e-12, atol=1e-13)
        _assert_close(rz["mean"], (1.0 - pi_nb) * float(nb.mean()), rtol=1e-12)
        _assert_close(
            rz["variance"],
            (1.0 - pi_nb) * (float(nb.var()) + pi_nb * float(nb.mean()) ** 2),
            rtol=1e-12,
        )
        assert rz["support"] == (0, None)

    # 5. cmp (Conway-Maxwell-Poisson across under-/equi-/over-dispersed regimes vs mpmath)
    ks_cmp = np.array([0, 1, 2, 5, 10], dtype=np.int64)
    with mp.workdps(40):
        for lam_c, nu_c in ((3.0, 1.0), (2.5, 0.5), (4.0, 2.0), (1.5, 0.25)):
            terms = [mp.power(lam_c, j) / mp.power(mp.factorial(j), nu_c) for j in range(400)]
            z_norm = mp.fsum(terms)
            ref_pmf_c = np.array([float(terms[int(k)] / z_norm) for k in ks_cmp])
            ref_cdf_c = np.array([float(mp.fsum(terms[: int(k) + 1]) / z_norm) for k in ks_cmp])
            ref_sf_c = np.array([float(mp.fsum(terms[int(k) + 1 :]) / z_norm) for k in ks_cmp])
            ref_mean_c = float(mp.fsum([j * terms[j] for j in range(400)]) / z_norm)
            ref_var_c = float(
                mp.fsum([(j - ref_mean_c) ** 2 * terms[j] for j in range(400)]) / z_norm
            )
            ref_ent_c = float(-mp.fsum([(t / z_norm) * mp.log(t / z_norm) for t in terms if t > 0]))

            rc = so.dist.eval_discrete(
                "cmp", {"lambda": lam_c, "nu": nu_c}, ks_cmp, [0.1, 0.5, 0.9]
            )
            _assert_close(
                rc["pmf"], ref_pmf_c, rtol=1e-12, atol=1e-13, label=f"cmp({lam_c},{nu_c})"
            )
            _assert_close(rc["log_pmf"], np.log(ref_pmf_c), rtol=1e-12, atol=1e-13)
            _assert_close(rc["cdf"], ref_cdf_c, rtol=1e-12, atol=1e-13)
            _assert_close(rc["sf"], ref_sf_c, rtol=1e-12, atol=1e-13)
            _assert_close(rc["mean"], ref_mean_c, rtol=1e-12, atol=1e-13)
            _assert_close(rc["variance"], ref_var_c, rtol=1e-12, atol=1e-13)
            _assert_close(rc["entropy"], ref_ent_c, rtol=1e-12, atol=1e-13)
            assert rc["support"] == (0, None)


def test_dist_zero_oracle_multivariate_4_families() -> None:
    # 1. multinomial vs scipy.stats.multinomial
    p_m = np.array([0.2, 0.3, 0.1, 0.4])
    x_m = np.array([[2.0, 3.0, 1.0, 4.0], [0.0, 5.0, 0.0, 5.0]])
    sc_m = stats.multinomial(10, p_m)
    so_m = so.dist.eval_multivariate("multinomial", {"n": 10, "probs": p_m}, x_m)
    _assert_close(so_m["log_pdf"], sc_m.logpmf(x_m), rtol=1e-12, atol=1e-12)
    _assert_close(so_m["pdf"], sc_m.pmf(x_m), rtol=1e-12, atol=1e-12)
    _assert_close(so_m["mean"], sc_m.mean(), rtol=1e-13, atol=1e-13)
    _assert_close(so_m["cov"], sc_m.cov(), rtol=1e-12, atol=1e-12)
    _assert_close(so_m["entropy"], float(sc_m.entropy()), rtol=1e-12, atol=1e-12)
    # Out-of-support sum != n
    so_m_bad = so.dist.eval_multivariate(
        "multinomial", {"n": 10, "probs": p_m}, [1.0, 2.0, 3.0, 1.0]
    )
    assert np.isneginf(so_m_bad["log_pdf"]) and so_m_bad["pdf"] == 0.0

    # 2. matrix_normal vs scipy.stats.matrix_normal
    mean_mat = np.array([[1.0, -0.5, 2.0], [0.3, 1.2, -1.0]])
    row_cov = np.array([[2.0, 0.5], [0.5, 1.5]])
    col_cov = np.array([[1.8, -0.4, 0.2], [-0.4, 1.2, 0.3], [0.2, 0.3, 2.2]])
    x_mat = np.array([[0.8, 0.1, 1.5], [0.5, 0.9, -0.4]])
    sc_mn = stats.matrix_normal(mean=mean_mat, rowcov=row_cov, colcov=col_cov)
    so_mn = so.dist.eval_multivariate(
        "matrix_normal", {"mean": mean_mat, "row_cov": row_cov, "col_cov": col_cov}, x_mat
    )
    _assert_close(so_mn["log_pdf"], float(sc_mn.logpdf(x_mat)), rtol=1e-12, atol=1e-12)
    _assert_close(so_mn["pdf"], float(sc_mn.pdf(x_mat)), rtol=1e-12, atol=1e-12)
    _assert_close(so_mn["mean"], mean_mat, rtol=1e-13, atol=1e-13)
    _assert_close(so_mn["entropy"], float(sc_mn.entropy()), rtol=1e-12, atol=1e-12)
    # Row-major vec(X) covariance is U kron V
    _assert_close(so_mn["cov"], np.kron(row_cov, col_cov), rtol=1e-12, atol=1e-12)

    # 3 & 4. lkj_corr and lkj_cholesky (exact LKJ-2009 normalizer, Jacobian, Beta equivalence)
    for eta in (0.5, 1.0, 2.0, 4.5):
        # d = 2: exact equivalence to (r + 1)/2 ~ Beta(eta, eta)
        r_val = 0.37
        r2 = np.array([[1.0, r_val], [r_val, 1.0]])
        lp_r2 = so.dist.eval_multivariate("lkj_corr", {"dim": 2, "eta": eta}, r2)["log_pdf"]
        beta_lp = float(stats.beta(eta, eta).logpdf((r_val + 1.0) / 2.0) - np.log(2.0))
        _assert_close(lp_r2, beta_lp, rtol=1e-13, atol=1e-13, label=f"LKJ d=2 eta={eta}")

    # d = 3, eta = 1: uniform correlation volume is pi^2 / 2 => log_pdf == -log(pi^2 / 2)
    r3_uniform = np.array([[1.0, 0.4, -0.2], [0.4, 1.0, 0.3], [-0.2, 0.3, 1.0]])
    lp_u3 = so.dist.eval_multivariate("lkj_corr", {"dim": 3, "eta": 1.0}, r3_uniform)["log_pdf"]
    _assert_close(lp_u3, -np.log(np.pi**2 / 2.0), rtol=1e-13, atol=1e-13)

    # General d in {2, 3, 4} x eta in {0.5, 1.0, 2.5, 5.0}: corr, Cholesky 2D, Cholesky packed
    for d in (2, 3, 4):
        rng = np.random.default_rng(100 + d)
        a_mat = rng.normal(size=(d, d + 3))
        gram = a_mat @ a_mat.T + np.eye(d)
        inv_sd = np.diag(1.0 / np.sqrt(np.diag(gram)))
        r_mat = inv_sd @ gram @ inv_sd
        l_mat = np.linalg.cholesky(r_mat)
        packed = np.array([l_mat[i, j] for i in range(d) for j in range(i + 1)])
        log_det = float(np.linalg.slogdet(r_mat)[1])
        log_jac = sum((d - 1 - i) * np.log(l_mat[i, i]) for i in range(1, d))

        for eta in (0.5, 1.0, 2.5, 5.0):
            log_c = -0.25 * d * (d - 1) * np.log(np.pi) + sum(
                sc.gammaln(eta + 0.5 * (d - 1)) - sc.gammaln(eta + 0.5 * (d - 1 - i))
                for i in range(1, d)
            )
            exp_corr = log_c + (eta - 1.0) * log_det
            exp_chol = exp_corr + log_jac

            res_corr = so.dist.eval_multivariate("lkj_corr", {"dim": d, "eta": eta}, r_mat)
            res_chol = so.dist.eval_multivariate("lkj_cholesky", {"dim": d, "eta": eta}, l_mat)
            res_pack = so.dist.eval_multivariate("lkj_cholesky", {"dim": d, "eta": eta}, packed)
            _assert_close(res_corr["log_pdf"], exp_corr, rtol=1e-13, atol=1e-13)
            _assert_close(res_chol["log_pdf"], exp_chol, rtol=1e-13, atol=1e-13)
            _assert_close(res_pack["log_pdf"], exp_chol, rtol=1e-13, atol=1e-13)
            _assert_close(
                res_chol["log_pdf"] - res_corr["log_pdf"], log_jac, rtol=1e-13, atol=1e-13
            )

    # Non-SPD correlation matrix returns -inf
    r_bad = np.array([[1.0, 1.2], [1.2, 1.0]])
    assert np.isneginf(
        so.dist.eval_multivariate("lkj_corr", {"dim": 2, "eta": 2.0}, r_bad)["log_pdf"]
    )


def test_dist_unverified_continuous_and_discrete_fields_full_sweep() -> None:
    # Verify log_cdf, log_sf, skewness, excess_kurtosis, support across continuous families
    cont_specs: list[tuple[str, dict[str, Any], Any, list[float], float]] = [
        (
            "normal",
            {"mu": 1.5, "sigma": 2.25},
            stats.norm(loc=1.5, scale=2.25),
            [-2.0, 1.5, 4.2],
            1e-12,
        ),
        ("student_t", {"df": 5.0}, stats.t(df=5.0), [-2.5, 0.0, 1.8], 1e-12),
        (
            "noncentral_t",
            {"df": 8.0, "nc": 1.5},
            stats.nct(df=8.0, nc=1.5),
            [-1.0, 1.0, 3.5],
            1e-10,
        ),
        ("chi2", {"df": 6.0}, stats.chi2(df=6.0), [0.5, 4.0, 12.0], 1e-12),
        (
            "noncentral_chi2",
            {"df": 5.0, "nc": 3.0},
            stats.ncx2(df=5.0, nc=3.0),
            [1.0, 6.0, 15.0],
            1e-10,
        ),
        ("f", {"df1": 5.0, "df2": 12.0}, stats.f(dfn=5.0, dfd=12.0), [0.4, 1.2, 3.5], 1e-12),
        (
            "noncentral_f",
            {"df1": 4.0, "df2": 15.0, "nc": 3.0},
            stats.ncf(dfn=4.0, dfd=15.0, nc=3.0),
            [0.5, 2.0, 5.0],
            1e-10,
        ),
        (
            "gamma",
            {"shape": 2.5, "rate": 1.5},
            stats.gamma(a=2.5, scale=1.0 / 1.5),
            [0.4, 1.5, 4.0],
            1e-12,
        ),
        (
            "invgamma",
            {"shape": 5.0, "scale": 2.5},
            stats.invgamma(a=5.0, scale=2.5),
            [0.3, 0.8, 2.5],
            1e-12,
        ),
        ("beta", {"alpha": 2.3, "beta": 4.1}, stats.beta(a=2.3, b=4.1), [0.1, 0.4, 0.85], 1e-12),
        (
            "weibull",
            {"shape": 1.8, "scale": 2.5},
            stats.weibull_min(c=1.8, scale=2.5),
            [0.5, 2.0, 4.5],
            1e-12,
        ),
        (
            "loglogistic",
            {"shape": 5.5, "scale": 1.8},
            stats.fisk(c=5.5, scale=1.8),
            [0.5, 1.8, 4.0],
            1e-12,
        ),
        (
            "invgauss",
            {"mu": 2.0, "lambda": 3.5},
            stats.invgauss(mu=2.0 / 3.5, scale=3.5),
            [0.4, 1.5, 4.0],
            1e-11,
        ),
        (
            "skewnorm",
            {"loc": 0.5, "scale": 1.5, "alpha": 2.5},
            stats.skewnorm(a=2.5, loc=0.5, scale=1.5),
            [-0.5, 1.0, 3.0],
            1e-10,
        ),
        (
            "gev",
            {"loc": 1.0, "scale": 2.0, "shape": 0.15},
            stats.genextreme(c=-0.15, loc=1.0, scale=2.0),
            [-0.5, 1.5, 5.0],
            1e-12,
        ),
        (
            "gev",
            {"loc": 1.0, "scale": 2.0, "shape": -0.2},
            stats.genextreme(c=0.2, loc=1.0, scale=2.0),
            [-1.0, 1.0, 4.0],
            1e-12,
        ),
        (
            "gev",
            {"loc": 1.0, "scale": 2.0, "shape": 0.0},
            stats.genextreme(c=0.0, loc=1.0, scale=2.0),
            [-1.0, 1.0, 4.0],
            1e-12,
        ),
        (
            "gpd",
            {"loc": 0.5, "scale": 1.5, "shape": 0.15},
            stats.genpareto(c=0.15, loc=0.5, scale=1.5),
            [0.8, 2.0, 6.0],
            1e-12,
        ),
        (
            "gpd",
            {"loc": 0.5, "scale": 1.5, "shape": -0.25},
            stats.genpareto(c=-0.25, loc=0.5, scale=1.5),
            [0.8, 2.0, 5.0],
            1e-12,
        ),
        (
            "gpd",
            {"loc": 0.5, "scale": 1.5, "shape": 0.0},
            stats.genpareto(c=0.0, loc=0.5, scale=1.5),
            [0.8, 2.0, 5.0],
            1e-12,
        ),
        (
            "vonmises",
            {"mu": 0.4, "kappa": 2.5},
            stats.vonmises(kappa=2.5, loc=0.4),
            [-1.5, 0.4, 2.0],
            1e-11,
        ),
        (
            "laplace",
            {"loc": -0.5, "scale": 1.7},
            stats.laplace(loc=-0.5, scale=1.7),
            [-2.0, -0.5, 2.5],
            1e-12,
        ),
        (
            "logistic",
            {"loc": 1.0, "scale": 0.8},
            stats.logistic(loc=1.0, scale=0.8),
            [-1.0, 1.0, 3.0],
            1e-12,
        ),
        (
            "lognormal",
            {"mu": 0.5, "sigma": 0.7},
            stats.lognorm(s=0.7, scale=np.exp(0.5)),
            [0.5, 1.8, 5.0],
            1e-12,
        ),
        (
            "cauchy",
            {"loc": 0.3, "scale": 1.4},
            stats.cauchy(loc=0.3, scale=1.4),
            [-2.0, 0.3, 3.5],
            1e-12,
        ),
        (
            "pareto",
            {"scale": 1.5, "shape": 5.5},
            stats.pareto(b=5.5, scale=1.5),
            [1.8, 3.0, 7.0],
            1e-12,
        ),
        (
            "gumbel",
            {"loc": 0.5, "scale": 1.8},
            stats.gumbel_r(loc=0.5, scale=1.8),
            [-1.0, 1.0, 4.5],
            1e-12,
        ),
        ("rayleigh", {"scale": 2.2}, stats.rayleigh(scale=2.2), [0.5, 2.0, 5.0], 1e-12),
        (
            "ged",
            {"loc": 0.3, "scale": 1.4, "beta": 1.5},
            stats.gennorm(beta=1.5, loc=0.3, scale=1.4),
            [-1.5, 0.3, 2.2],
            1e-12,
        ),
    ]
    for name, params, sc_dist, xs, tol in cont_specs:
        x_arr = np.asarray(xs, dtype=np.float64)
        res = so.dist.eval_continuous(name, params, x_arr)
        _assert_close(
            res["log_cdf"], sc_dist.logcdf(x_arr), rtol=tol, atol=tol, label=f"{name} log_cdf"
        )
        _assert_close(
            res["log_sf"], sc_dist.logsf(x_arr), rtol=tol, atol=tol, label=f"{name} log_sf"
        )
        _, _, sc_skew, sc_kurt = sc_dist.stats(moments="mvsk")
        for field, ref in [("skewness", float(sc_skew)), ("excess_kurtosis", float(sc_kurt))]:
            if np.isfinite(ref):
                assert res[field] is not None
                _assert_close(res[field], ref, rtol=tol, atol=tol, label=f"{name} {field}")
            else:
                assert res[field] is None
        if name == "vonmises":
            # Documented circular-domain convention: StatOxide uses [mu - pi, mu + pi]
            _assert_close(res["support"], (params["mu"] - np.pi, params["mu"] + np.pi), rtol=1e-14)
        else:
            sc_lo, sc_hi = sc_dist.support()
            _assert_close(res["support"][0], sc_lo, rtol=tol, atol=tol, label=f"{name} sup0")
            _assert_close(res["support"][1], sc_hi, rtol=tol, atol=tol, label=f"{name} sup1")

    # Verify isf, entropy, support across all existing discrete families
    q_d = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    disc_specs: list[tuple[str, dict[str, Any], Any, list[int], tuple[int, int | None]]] = [
        ("bernoulli", {"p": 0.35}, stats.bernoulli(0.35), [0, 1], (0, 1)),
        ("binomial", {"n": 15, "p": 0.4}, stats.binom(15, 0.4), [0, 6, 15], (0, 15)),
        (
            "betabinom",
            {"n": 12, "alpha": 2.5, "beta": 3.5},
            stats.betabinom(12, 2.5, 3.5),
            [0, 5, 12],
            (0, 12),
        ),
        ("poisson", {"lambda": 4.2}, stats.poisson(4.2), [0, 4, 12], (0, None)),
        ("negbin", {"r": 4.5, "p": 0.35}, stats.nbinom(4.5, 0.35), [0, 8, 15], (0, None)),
        ("geometric", {"p": 0.3}, stats.geom(0.3), [1, 5, 10], (1, None)),
        (
            "hypergeom",
            {"population": 30, "successes": 11, "draws": 8},
            stats.hypergeom(M=30, n=11, N=8),
            [0, 4, 8],
            (0, 8),
        ),
        (
            "skellam",
            {"mu1": 4.5, "mu2": 2.5},
            stats.skellam(4.5, 2.5),
            [-4, 0, 6],
            (-(2**63), None),
        ),
        ("zipf", {"a": 3.5}, stats.zipf(3.5), [1, 2, 8], (1, None)),
    ]
    for name, params, sc_dist, ks, expected_sup in disc_specs:
        res = so.dist.eval_discrete(name, params, ks, q_d)
        np.testing.assert_array_equal(res["isf"], sc_dist.isf(q_d).astype(np.int64))
        assert res["support"] == expected_sup
        if name == "zipf":
            # SciPy's generic expect() fails to converge for Zipf entropy; use exact mpmath formula
            with mp.workdps(40):
                a_mp = mp.mpf("3.5")
                z_mp = mp.zeta(a_mp)
                ent_zipf = float(-a_mp * mp.diff(mp.zeta, a_mp) / z_mp + mp.log(z_mp))
            _assert_close(res["entropy"], ent_zipf, rtol=1e-13, atol=1e-13, label="zipf entropy")
        else:
            _assert_close(
                res["entropy"],
                float(sc_dist.entropy()),
                rtol=1e-10,
                atol=1e-10,
                label=f"{name} ent",
            )


def test_dist_extreme_tails_gev_gpd_invgauss_and_undefined_moments() -> None:
    # 1. Extreme ppf/isf at 1e-12 and 1 - 1e-12 on analytic-quantile distributions
    p_lo, p_hi = 1e-12, 1.0 - 1e-12
    tail_probs = np.array([p_lo, p_hi])
    analytic_specs = [
        ("normal", {"mu": 1.5, "sigma": 2.25}, stats.norm(loc=1.5, scale=2.25)),
        ("student_t", {"df": 5.0}, stats.t(df=5.0)),
        ("chi2", {"df": 6.0}, stats.chi2(df=6.0)),
        ("gamma", {"shape": 2.5, "rate": 1.5}, stats.gamma(a=2.5, scale=1.0 / 1.5)),
        ("beta", {"alpha": 2.3, "beta": 4.1}, stats.beta(a=2.3, b=4.1)),
        ("weibull", {"shape": 1.8, "scale": 2.5}, stats.weibull_min(c=1.8, scale=2.5)),
        ("laplace", {"loc": -0.5, "scale": 1.7}, stats.laplace(loc=-0.5, scale=1.7)),
        ("logistic", {"loc": 1.0, "scale": 0.8}, stats.logistic(loc=1.0, scale=0.8)),
        ("lognormal", {"mu": 0.5, "sigma": 0.7}, stats.lognorm(s=0.7, scale=np.exp(0.5))),
        ("cauchy", {"loc": 0.3, "scale": 1.4}, stats.cauchy(loc=0.3, scale=1.4)),
        ("pareto", {"scale": 1.5, "shape": 5.5}, stats.pareto(b=5.5, scale=1.5)),
        ("gumbel", {"loc": 0.5, "scale": 1.8}, stats.gumbel_r(loc=0.5, scale=1.8)),
        ("rayleigh", {"scale": 2.2}, stats.rayleigh(scale=2.2)),
        ("exponential", {"rate": 2.5}, stats.expon(scale=0.4)),
        ("uniform", {"low": -2.5, "high": 4.5}, stats.uniform(loc=-2.5, scale=7.0)),
        (
            "gev",
            {"loc": 1.0, "scale": 2.0, "shape": 0.15},
            stats.genextreme(c=-0.15, loc=1.0, scale=2.0),
        ),
        (
            "gpd",
            {"loc": 0.5, "scale": 1.5, "shape": 0.15},
            stats.genpareto(c=0.15, loc=0.5, scale=1.5),
        ),
    ]
    for name, params, scd in analytic_specs:
        r = so.dist.eval_continuous(name, params, [1.0], tail_probs)
        _assert_close(
            r["ppf"], scd.ppf(tail_probs), rtol=1e-10, atol=1e-12, label=f"{name} tail ppf"
        )
        _assert_close(
            r["isf"], scd.isf(tail_probs), rtol=1e-10, atol=1e-12, label=f"{name} tail isf"
        )

    # Families where StatOxide matches 50-digit mpmath to 15-16 digits while SciPy loses digits:
    with mp.workdps(50):
        p_lo_m, p_hi_m = mp.mpf("1e-12"), mp.mpf(p_hi)
        r_hn = so.dist.eval_continuous("half_normal", {"sigma": 2.3}, [1.0], tail_probs)
        _assert_close(
            r_hn["ppf"][0], float(mp.mpf("2.3") * mp.sqrt(2) * mp.erfinv(p_lo_m)), rtol=1e-14
        )
        _assert_close(
            r_hn["ppf"][1], float(mp.mpf("2.3") * mp.sqrt(2) * mp.erfinv(p_hi_m)), rtol=1e-14
        )
        _assert_close(
            r_hn["isf"][0], float(mp.mpf("2.3") * mp.sqrt(2) * mp.erfinv(1 - p_lo_m)), rtol=1e-14
        )

        r_ll = so.dist.eval_continuous(
            "loglogistic", {"shape": 5.5, "scale": 1.8}, [1.0], tail_probs
        )
        _assert_close(
            r_ll["ppf"][1],
            float(mp.mpf("1.8") * (p_hi_m / (1 - p_hi_m)) ** (1 / mp.mpf("5.5"))),
            rtol=1e-14,
        )

        f_isf_mp = float(
            mp.findroot(
                lambda x: (
                    mp.betainc(mp.mpf(6), mp.mpf("2.5"), 0, 12 / (12 + 5 * x), regularized=True)
                    - p_lo_m
                ),
                mp.mpf("372.56"),
            )
        )
        r_f = so.dist.eval_continuous("f", {"df1": 5.0, "df2": 12.0}, [1.0], [p_lo])
        _assert_close(r_f["isf"][0], f_isf_mp, rtol=1e-13)

        bp_isf_mp = float(
            mp.findroot(
                lambda x: (
                    mp.betainc(mp.mpf("5.5"), mp.mpf("3.5"), 0, 1 / (1 + x), regularized=True)
                    - p_lo_m
                ),
                mp.mpf("298.68"),
            )
        )
        r_bp = so.dist.eval_continuous("beta_prime", {"alpha": 3.5, "beta": 5.5}, [1.0], [p_lo])
        _assert_close(r_bp["isf"][0], bp_isf_mp, rtol=1e-13)

    # Deep-tail log_cdf / log_sf (where cdf/sf underflows or rounds to 1)
    for name, params, scd, xs in [
        ("normal", {"mu": 0.0, "sigma": 1.0}, stats.norm(), [-100.0, -40.0, 40.0, 100.0]),
        ("exponential", {"rate": 2.0}, stats.expon(scale=0.5), [1e-12, 1e-6, 50.0, 200.0]),
        (
            "gamma",
            {"shape": 3.0, "rate": 2.0},
            stats.gamma(a=3.0, scale=0.5),
            [1e-12, 1e-6, 40.0, 500.0],
        ),
        (
            "weibull",
            {"shape": 2.0, "scale": 1.5},
            stats.weibull_min(c=2.0, scale=1.5),
            [1e-12, 15.0, 100.0],
        ),
        ("logistic", {"loc": 0.0, "scale": 1.0}, stats.logistic(), [-50.0, -20.0, 20.0, 50.0]),
        ("laplace", {"loc": 0.0, "scale": 1.0}, stats.laplace(), [-50.0, -20.0, 20.0, 50.0]),
        ("gumbel", {"loc": 0.0, "scale": 1.0}, stats.gumbel_r(), [-5.0, -3.0, 30.0, 500.0]),
        ("cauchy", {"loc": 0.0, "scale": 1.0}, stats.cauchy(), [-1e6, -1e3, 1e3, 1e6]),
        ("student_t", {"df": 5.0}, stats.t(df=5.0), [-100.0, -20.0, 20.0, 100.0]),
        (
            "beta",
            {"alpha": 2.0, "beta": 5.0},
            stats.beta(2.0, 5.0),
            [1e-8, 1e-4, 1.0 - 1e-4, 1.0 - 1e-8],
        ),
    ]:
        r = so.dist.eval_continuous(name, params, xs)
        _assert_close(
            r["log_cdf"], scd.logcdf(xs), rtol=1e-10, atol=1e-12, label=f"{name} deep log_cdf"
        )
        _assert_close(
            r["log_sf"], scd.logsf(xs), rtol=1e-10, atol=1e-12, label=f"{name} deep log_sf"
        )

    # 2. GEV & GPD continuity near xi = 0 (+/- 1e-8, +/- 1e-10)
    for xi in (-1e-8, 1e-8, -1e-10, 1e-10):
        xs_gev = np.array([-1.0, 0.5, 2.0, 5.0])
        sc_gev = stats.genextreme(c=-xi, loc=1.0, scale=2.0)
        r_gev = so.dist.eval_continuous(
            "gev", {"loc": 1.0, "scale": 2.0, "shape": xi}, xs_gev, [1e-12, 0.5, p_hi]
        )
        _assert_close(r_gev["log_pdf"], sc_gev.logpdf(xs_gev), rtol=1e-7, atol=1e-9)
        _assert_close(r_gev["cdf"], sc_gev.cdf(xs_gev), rtol=1e-7, atol=1e-9)
        _assert_close(r_gev["ppf"], sc_gev.ppf([1e-12, 0.5, p_hi]), rtol=1e-7, atol=1e-9)
        _assert_close(r_gev["mean"], float(sc_gev.mean()), rtol=1e-6)
        _assert_close(r_gev["variance"], float(sc_gev.var()), rtol=1e-6)

        xs_gpd = np.array([0.8, 2.0, 6.0, 15.0])
        sc_gpd = stats.genpareto(c=xi, loc=0.5, scale=1.5)
        r_gpd = so.dist.eval_continuous(
            "gpd", {"loc": 0.5, "scale": 1.5, "shape": xi}, xs_gpd, [1e-12, 0.5, p_hi]
        )
        _assert_close(r_gpd["log_pdf"], sc_gpd.logpdf(xs_gpd), rtol=1e-7, atol=1e-9)
        _assert_close(r_gpd["cdf"], sc_gpd.cdf(xs_gpd), rtol=1e-7, atol=1e-9)
        _assert_close(r_gpd["ppf"], sc_gpd.ppf([1e-12, 0.5, p_hi]), rtol=1e-7, atol=1e-9)
        _assert_close(r_gpd["mean"], float(sc_gpd.mean()), rtol=1e-6)
        _assert_close(r_gpd["variance"], float(sc_gpd.var()), rtol=1e-6)

    # 3. invgauss overflow guard when 2 * lambda / mu > 700
    for mu, lam in ((1.0, 400.0), (0.5, 500.0), (2.0, 1000.0)):
        xs_ig = np.array([mu * 0.8, mu, mu * 1.2, mu * 1.5])
        sc_ig = stats.invgauss(mu=mu / lam, scale=lam)
        r_ig = so.dist.eval_continuous(
            "invgauss", {"mu": mu, "lambda": lam}, xs_ig, [0.05, 0.5, 0.95]
        )
        _assert_close(r_ig["pdf"], sc_ig.pdf(xs_ig), rtol=1e-10, atol=1e-12)
        _assert_close(r_ig["cdf"], sc_ig.cdf(xs_ig), rtol=1e-10, atol=1e-12)
        _assert_close(r_ig["sf"], sc_ig.sf(xs_ig), rtol=1e-10, atol=1e-12)
        _assert_close(r_ig["log_cdf"], sc_ig.logcdf(xs_ig), rtol=1e-10, atol=1e-12)
        _assert_close(r_ig["log_sf"], sc_ig.logsf(xs_ig), rtol=1e-10, atol=1e-12)
        _assert_close(r_ig["ppf"], sc_ig.ppf([0.05, 0.5, 0.95]), rtol=1e-10, atol=1e-12)

    # 4. Undefined / non-finite moments return None (student_t, pareto, invgamma)
    moment_existence = [
        ("student_t", {"df": 0.5}, (False, False, False, False)),
        ("student_t", {"df": 1.0}, (False, False, False, False)),
        ("student_t", {"df": 1.5}, (True, False, False, False)),
        ("student_t", {"df": 2.0}, (True, False, False, False)),
        ("student_t", {"df": 3.0}, (True, True, False, False)),
        ("student_t", {"df": 4.0}, (True, True, True, False)),
        ("pareto", {"scale": 1.0, "shape": 0.8}, (False, False, False, False)),
        ("pareto", {"scale": 1.0, "shape": 1.5}, (True, False, False, False)),
        ("pareto", {"scale": 1.0, "shape": 2.5}, (True, True, False, False)),
        ("pareto", {"scale": 1.0, "shape": 3.5}, (True, True, True, False)),
        ("invgamma", {"shape": 0.8, "scale": 1.0}, (False, False, False, False)),
        ("invgamma", {"shape": 1.5, "scale": 1.0}, (True, False, False, False)),
        ("invgamma", {"shape": 2.5, "scale": 1.0}, (True, True, False, False)),
        ("invgamma", {"shape": 3.5, "scale": 1.0}, (True, True, True, False)),
    ]
    for name, params, (has_m, has_v, has_s, has_k) in moment_existence:
        r = so.dist.eval_continuous(name, params, [2.0])
        assert (r["mean"] is not None) is has_m
        assert (r["variance"] is not None) is has_v
        assert (r["skewness"] is not None) is has_s
        assert (r["excess_kurtosis"] is not None) is has_k


def test_dist_numerical_quantile_upper_complement_tail_bug() -> None:
    p_hi = 1.0 - 1e-12
    one_minus_p = 1.0 - p_hi
    for name, params, scd in [
        ("noncentral_t", {"df": 8.0, "nc": 1.5}, stats.nct(df=8.0, nc=1.5)),
        ("noncentral_chi2", {"df": 5.0, "nc": 3.0}, stats.ncx2(df=5.0, nc=3.0)),
        (
            "noncentral_f",
            {"df1": 4.0, "df2": 15.0, "nc": 3.0},
            stats.ncf(dfn=4.0, dfd=15.0, nc=3.0),
        ),
        ("invgauss", {"mu": 2.0, "lambda": 3.5}, stats.invgauss(mu=2.0 / 3.5, scale=3.5)),
        (
            "skewnorm",
            {"loc": 0.5, "scale": 1.5, "alpha": 2.5},
            stats.skewnorm(a=2.5, loc=0.5, scale=1.5),
        ),
    ]:
        r = so.dist.eval_continuous(name, params, [1.0], [p_hi])
        sf_at_ppf = float(scd.sf(r["ppf"][0]))
        cdf_at_isf = float(scd.cdf(r["isf"][0]))
        assert abs(sf_at_ppf - one_minus_p) / one_minus_p < 1e-8, f"{name} ppf(1-1e-12)"
        assert abs(cdf_at_isf - one_minus_p) / one_minus_p < 1e-8, f"{name} isf(1-1e-12)"


def test_dist_pareto_and_truncnorm_deep_log_cdf_underflow_bug() -> None:
    r_par = so.dist.eval_continuous("pareto", {"scale": 1.5, "shape": 3.5}, [1e10, 1e50])
    sc_par = stats.pareto(b=3.5, scale=1.5)
    _assert_close(r_par["log_cdf"], sc_par.logcdf([1e10, 1e50]), rtol=1e-10, atol=0.0)

    r_tn = so.dist.eval_continuous(
        "truncated_normal", {"mu": 0.0, "sigma": 1.0, "low": 5.0, "high": 8.0}, [8.0 - 1e-10]
    )
    _assert_close(
        r_tn["log_cdf"][0], stats.truncnorm(5.0, 8.0).logcdf(8.0 - 1e-10), rtol=1e-6, atol=0.0
    )


@requires_r
def test_dist_new_families_cross_check_vs_live_r() -> None:
    r_data = _run_r_json(
        """
cat(sprintf(
  '{"dunif":%s,"dexp":%s,"pexp_log_sf":%s,"dmultinom":%s}',
  to_json_vec(dunif(c(-2.0, 1.0, 4.0), min = -2.5, max = 4.5)),
  to_json_vec(dexp(c(0.1, 0.5, 2.0), rate = 2.5)),
  to_json_vec(pexp(c(0.1, 50.0, 200.0), rate = 2.0, lower.tail = FALSE, log.p = TRUE)),
  to_json_vec(dmultinom(c(2, 3, 1, 4), prob = c(0.2, 0.3, 0.1, 0.4), log = TRUE))
))
"""
    )
    u = so.dist.eval_continuous("uniform", {"low": -2.5, "high": 4.5}, [-2.0, 1.0, 4.0])
    _assert_close(u["pdf"], r_data["dunif"], rtol=1e-13)
    e = so.dist.eval_continuous("exponential", {"rate": 2.5}, [0.1, 0.5, 2.0])
    _assert_close(e["pdf"], r_data["dexp"], rtol=1e-13)
    e2 = so.dist.eval_continuous("exponential", {"rate": 2.0}, [0.1, 50.0, 200.0])
    _assert_close(e2["log_sf"], r_data["pexp_log_sf"], rtol=1e-13)
    m = so.dist.eval_multivariate(
        "multinomial", {"n": 10, "probs": [0.2, 0.3, 0.1, 0.4]}, [2.0, 3.0, 1.0, 4.0]
    )
    _assert_close(m["log_pdf"], r_data["dmultinom"][0], rtol=1e-13)


# =============================================================================
# Pillar C: `so-linalg` (SciPy linalg, pyhdfe, live R `lm.fit`)
# =============================================================================


def test_linalg_col_piv_qr_ls_hilbert_wide_zero_col_and_custom_tol() -> None:
    rng = np.random.default_rng(2026)

    # 1. Severely ill-conditioned Hilbert matrices H_10 (cond ~ 1.6e13) and H_12 (cond ~ 1.7e16)
    for n in (10, 12):
        h_mat = sla.hilbert(n)
        y = h_mat @ np.ones(n, dtype=np.float64)
        res = so.linalg.col_piv_qr_ls(h_mat, y)
        b_sc, _, rank_sc, _ = sla.lstsq(h_mat, y)
        assert res["rank"] == rank_sc
        _assert_close(h_mat @ res["beta"], y, rtol=1e-12, atol=1e-13, label=f"Hilbert H_{n} fit")
        _assert_close(
            h_mat @ res["beta"], h_mat @ b_sc, rtol=1e-12, atol=1e-13, label=f"Hilbert H_{n} vs sc"
        )

    # 2. Wide underdetermined system (m < p): exact interpolation basic solution (nnz <= m)
    x_wide = rng.normal(size=(5, 12))
    y_wide = rng.normal(size=5)
    res_w = so.linalg.col_piv_qr_ls(x_wide, y_wide)
    assert res_w["rank"] == 5
    _assert_close(x_wide @ res_w["beta"], y_wide, rtol=1e-12, atol=1e-13, label="wide fit")
    _assert_close(res_w["hat_diag"], np.ones(5), rtol=1e-12, atol=1e-13, label="wide hat_diag")
    assert int(np.sum(np.abs(res_w["beta"]) > 1e-14)) <= 5

    # 3. Exact zero columns receive zero coefficients and preserve exact rank & fit
    x_zero = np.column_stack([np.ones(24), np.zeros(24), rng.normal(size=(24, 3)), np.zeros(24)])
    y_zero = x_zero @ np.array([1.5, 99.0, -2.0, 0.7, 3.0, -10.0]) + rng.normal(0.0, 0.1, 24)
    res_z = so.linalg.col_piv_qr_ls(x_zero, y_zero)
    b_z, _, rank_z, _ = sla.lstsq(x_zero, y_zero)
    assert res_z["rank"] == rank_z == 4
    assert res_z["beta"][1] == 0.0 and res_z["beta"][5] == 0.0
    _assert_close(x_zero @ res_z["beta"], x_zero @ b_z, rtol=1e-12, atol=1e-12)
    _assert_close(res_z["hat_diag"], np.diag(x_zero @ sla.pinv(x_zero)), rtol=1e-12, atol=1e-12)

    # 4. Custom tolerance rank truncation on controlled singular spectrum
    u_mat, _, vt_mat = np.linalg.svd(rng.normal(size=(30, 6)), full_matrices=False)
    x_spec = u_mat @ np.diag([10.0, 5.0, 1.0, 0.1, 1e-5, 1e-9]) @ vt_mat
    y_spec = rng.normal(size=30)
    for tol, expected_rank in [(None, 6), (1e-3, 4), (1e-7, 5), (1e-12, 6)]:
        r_tol = so.linalg.col_piv_qr_ls(x_spec, y_spec, tol=tol)
        _, _, sc_rank, _ = sla.lstsq(x_spec, y_spec, cond=tol)
        assert r_tol["rank"] == sc_rank == expected_rank


@requires_r
def test_linalg_col_piv_qr_ls_hilbert_and_zero_col_vs_live_r() -> None:
    r_data = _run_r_json(
        """
hilb <- function(n) 1 / (outer(seq_len(n), seq_len(n), "+") - 1)
H10 <- hilb(10); y10 <- H10 %*% rep(1, 10); f10 <- lm.fit(H10, y10)
H12 <- hilb(12); y12 <- H12 %*% rep(1, 12); f12 <- lm.fit(H12, y12)
X0 <- cbind(1, 0, seq_len(12), seq_len(12)^2, 0)
y0 <- 2.0 + 1.5 * X0[, 3] - 0.1 * X0[, 4]
f0 <- lm.fit(X0, y0)
cat(sprintf(
  '{"fit10":%s,"fit12":%s,"r0":%d,"fit0":%s}',
  to_json_vec(f10$fitted.values),
  to_json_vec(f12$fitted.values),
  f0$rank,
  to_json_vec(f0$fitted.values)
))
"""
    )
    h10 = sla.hilbert(10)
    r10 = so.linalg.col_piv_qr_ls(h10, h10 @ np.ones(10))
    _assert_close(h10 @ r10["beta"], r_data["fit10"], rtol=1e-9, atol=1e-10)

    h12 = sla.hilbert(12)
    r12 = so.linalg.col_piv_qr_ls(h12, h12 @ np.ones(12))
    _assert_close(h12 @ r12["beta"], r_data["fit12"], rtol=1e-7, atol=1e-8)

    t = np.arange(1.0, 13.0)
    x0 = np.column_stack([np.ones(12), np.zeros(12), t, t**2, np.zeros(12)])
    y0 = 2.0 + 1.5 * t - 0.1 * t**2
    r0 = so.linalg.col_piv_qr_ls(x0, y0)
    assert r0["rank"] == r_data["r0"] == 3
    _assert_close(x0 @ r0["beta"], r_data["fit0"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bw", [0, 1, 2, 3, 4])
def test_linalg_solve_banded_spd_bandwidths_vs_scipy(bw: int) -> None:
    rng = np.random.default_rng(700 + bw)
    n = 90
    dense = np.zeros((n, n), dtype=np.float64)
    for k in range(1, bw + 1):
        vals = rng.uniform(-0.5, 0.5, size=n - k)
        for i in range(n - k):
            dense[i + k, i] = vals[i]
            dense[i, i + k] = vals[i]
    np.fill_diagonal(dense, np.sum(np.abs(dense), axis=1) + 2.0)

    rhs = rng.normal(size=n)
    ab_lower = np.zeros((bw + 1, n), dtype=np.float64)
    bands_list = []
    for k in range(bw + 1):
        diag_k = np.diag(dense, -k)
        bands_list.append(diag_k)
        ab_lower[k, : n - k] = diag_k

    expected = sla.solveh_banded(ab_lower, rhs, lower=True)
    _assert_close(so.linalg.solve_banded_spd(bands_list, rhs), expected, rtol=1e-13, atol=1e-13)
    _assert_close(so.linalg.solve_banded_spd(ab_lower, rhs), expected, rtol=1e-13, atol=1e-13)

    # Non-SPD banded matrix must raise StatOxideError
    if bw == 1:
        with pytest.raises(so.StatOxideError):
            so.linalg.solve_banded_spd(
                [np.array([1.0, 1.0]), np.array([2.0])], np.array([1.0, 1.0])
            )


def test_linalg_hdfe_demean_advanced_topologies_vs_pyhdfe() -> None:
    rng = np.random.default_rng(9001)

    # 1. drop_singletons=False with singletons and 2 disconnected components
    firms = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4])
    years = np.array([0, 1, 2, 0, 1, 2, 0, 1, 0, 3, 3])
    x_ds = rng.normal(size=(len(firms), 3))
    alg_ds = pyhdfe.create(
        np.column_stack([firms, years]), drop_singletons=False, options={"tol": 1e-12}
    )
    py_ds = alg_ds.residualize(x_ds)
    so_ds = so.linalg.hdfe_demean(x_ds, [firms, years], drop_singletons=False, tol=1e-12)
    # Exact algebraic rank of full dummy matrix [D_firm, D_year]
    d_full = np.hstack([np.eye(5)[firms], np.eye(4)[years]])
    exact_resid = x_ds - d_full @ sla.lstsq(d_full, x_ds)[0]
    assert so_ds["n_active"] == len(firms)
    assert so_ds["n_singletons_dropped"] == 0
    assert so_ds["connected_components"] == 2
    assert so_ds["absorbed_dof"] == int(np.linalg.matrix_rank(d_full)) == 7
    _assert_close(so_ds["demeaned"], py_ds, rtol=1e-10, atol=1e-10, label="HDFE drop_singletons=F")
    _assert_close(so_ds["demeaned"], exact_resid, rtol=1e-10, atol=1e-10, label="HDFE exact proj")

    # 2. 4-way high-dimensional FE vs pyhdfe
    n4 = 400
    ids4 = np.column_stack(
        [
            rng.integers(0, 12, size=n4),
            rng.integers(0, 8, size=n4),
            rng.integers(0, 6, size=n4),
            rng.integers(0, 5, size=n4),
        ]
    )
    x4 = rng.normal(size=(n4, 3))
    alg4 = pyhdfe.create(ids4, drop_singletons=True, options={"tol": 1e-12})
    py4 = alg4.residualize(x4)
    so4 = so.linalg.hdfe_demean(x4, [ids4[:, j] for j in range(4)], drop_singletons=True, tol=1e-12)
    np.testing.assert_array_equal(so4["active_mask"], ~alg4.singleton_indices)
    assert so4["absorbed_dof"] == alg4.degrees
    _assert_close(so4["demeaned"], py4, rtol=1e-9, atol=1e-9, label="4-way HDFE")

    # 3. Weakly-connected bipartite graph (two dense 10x10 clusters linked by a 2-edge bridge)
    f_c0, y_c0 = np.meshgrid(np.arange(10), np.arange(10))
    f_c1, y_c1 = np.meshgrid(np.arange(10, 20), np.arange(10, 20))
    f_wc = np.concatenate([f_c0.ravel(), f_c1.ravel(), np.array([9, 10])])
    y_wc = np.concatenate([y_c0.ravel(), y_c1.ravel(), np.array([10, 9])])
    x_wc = rng.normal(size=(len(f_wc), 3))
    alg_wc = pyhdfe.create(
        np.column_stack([f_wc, y_wc]), drop_singletons=True, options={"tol": 1e-12}
    )
    py_wc = alg_wc.residualize(x_wc)
    so_wc = so.linalg.hdfe_demean(x_wc, [f_wc, y_wc], drop_singletons=True, tol=1e-12)
    assert so_wc["connected_components"] == 1
    assert so_wc["absorbed_dof"] == alg_wc.degrees == 39
    _assert_close(so_wc["demeaned"], py_wc, rtol=1e-9, atol=1e-9, label="weakly-connected HDFE")


# =============================================================================
# Pillar D: `so-formula` (live R `model.matrix`/`splines`/`poly` + Arrow boundary)
# =============================================================================


@requires_r
def test_formula_wilkinson_rogers_full_syntax_vs_live_r() -> None:
    data = {
        "y": np.array([1.2, 2.5, 0.8, 3.1, 4.4, 2.0, 5.2, 1.9, 3.7, 2.8, 4.9, 3.3]),
        "x1": np.array([1.5, 0.8, 0.2, 0.1, 0.5, 0.9, 1.2, 1.6, 2.0, 2.4, 2.9, 3.3]),
        "x2": np.array([0.4, 1.1, -0.7, 0.9, -1.2, 0.3, 1.8, -0.5, 0.6, -0.9, 1.4, 0.2]),
        "x3": np.array([-0.3, 0.5, 1.2, -0.8, 0.1, 0.7, -0.4, 1.5, -1.1, 0.2, 0.9, -0.6]),
        "a": ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
        "b": ["X", "Y", "X", "Y", "X", "Y", "X", "Y", "X", "Y", "X", "Y"],
        "c": ["P", "P", "Q", "Q", "P", "P", "Q", "Q", "P", "P", "Q", "Q"],
    }
    r_data = _run_r_json(
        """
df <- data.frame(
  y  = c(1.2, 2.5, 0.8, 3.1, 4.4, 2.0, 5.2, 1.9, 3.7, 2.8, 4.9, 3.3),
  x1 = c(1.5, 0.8, 0.2, 0.1, 0.5, 0.9, 1.2, 1.6, 2.0, 2.4, 2.9, 3.3),
  x2 = c(0.4, 1.1, -0.7, 0.9, -1.2, 0.3, 1.8, -0.5, 0.6, -0.9, 1.4, 0.2),
  x3 = c(-0.3, 0.5, 1.2, -0.8, 0.1, 0.7, -0.4, 1.5, -1.1, 0.2, 0.9, -0.6),
  a  = factor(c("A","A","A","A","B","B","B","B","C","C","C","C"), levels = c("A","B","C")),
  b  = factor(c("X","Y","X","Y","X","Y","X","Y","X","Y","X","Y"), levels = c("X","Y")),
  c  = factor(c("P","P","Q","Q","P","P","Q","Q","P","P","Q","Q"), levels = c("P","Q"))
)
out <- list(
  nest            = model.matrix(y ~ a / b, data = df),
  pow2_num        = model.matrix(y ~ (x1 + x2 + x3)^2, data = df),
  pow2_cat        = model.matrix(y ~ (a + b + c)^2, data = df),
  pow2_rem        = model.matrix(y ~ (x1 + x2 + x3)^2 - x1:x3, data = df),
  rem_main        = model.matrix(y ~ x1 + x2 - x1, data = df),
  dot             = model.matrix(y ~ ., data = df),
  dot_rem         = model.matrix(y ~ . - x1, data = df),
  dot_pow2        = model.matrix(y ~ .^2, data = df),
  inline_arith    = model.matrix(y ~ I(x1^2 + 2*x2), data = df),
  transforms      = model.matrix(y ~ log(x1) + exp(x2) + sqrt(x1) + abs(x2), data = df),
  scale_x2        = model.matrix(y ~ scale(x2), data = df),
  offset_x2       = model.matrix(y ~ x1 + offset(x2), data = df),
  onesided        = model.matrix(~ x1 + x2, data = df),
  noint_ab        = model.matrix(y ~ 0 + a + b, data = df),
  inter_no_main   = model.matrix(y ~ 1 + a:x1, data = df),
  inter_with_main = model.matrix(y ~ 1 + x1 + a:x1, data = df)
)
pairs <- mapply(function(k, v) sprintf('"%s":%s', k, to_json_mat(v)), names(out), out)
cat(paste0("{", paste(pairs, collapse = ","), "}"))
"""
    )

    formula_map = {
        "nest": "y ~ a / b",
        "pow2_num": "y ~ (x1 + x2 + x3)^2",
        "pow2_cat": "y ~ (a + b + c)^2",
        "pow2_rem": "y ~ (x1 + x2 + x3)^2 - x1:x3",
        "rem_main": "y ~ x1 + x2 - x1",
        "dot": "y ~ .",
        "dot_rem": "y ~ . - x1",
        "dot_pow2": "y ~ .^2",
        "inline_arith": "y ~ I(x1^2 + 2*x2)",
        "transforms": "y ~ log(x1) + exp(x2) + sqrt(x1) + abs(x2)",
        "scale_x2": "y ~ scale(x2)",
        "offset_x2": "y ~ x1 + offset(x2)",
        "onesided": "~ x1 + x2",
        "noint_ab": "y ~ 0 + a + b",
        "inter_no_main": "y ~ 1 + a:x1",
        "inter_with_main": "y ~ 1 + x1 + a:x1",
    }
    for key, formula in formula_map.items():
        y_out, x_out, _, _, _ = so.formula.materialize_formula(formula, data)
        if key == "onesided":
            assert y_out is None
        else:
            assert y_out is not None
        _assert_close(x_out, r_data[key], rtol=1e-12, atol=1e-12, label=formula)

    # center(x1) and backtick-quoted identifier with spaces
    data_bt = {**data, "my col": np.linspace(1.0, 12.0, 12)}
    _, x_ctr, cols_ctr, _, _ = so.formula.materialize_formula("y ~ center(x1) + `my col`", data_bt)
    assert cols_ctr == ["(Intercept)", "center(x1)", "my col"]
    _assert_close(x_ctr[:, 1], data["x1"] - np.mean(data["x1"]), rtol=1e-13, atol=1e-13)
    _assert_close(x_ctr[:, 2], data_bt["my col"], rtol=1e-13, atol=1e-13)


@requires_r
def test_formula_splines_and_poly_comprehensive_vs_live_r() -> None:
    # Skewed non-uniform x with repeated ties
    x = np.array(
        [-2.0, -1.5, -1.5, -0.4, 0.0, 0.0, 0.1, 0.35, 0.8, 1.2, 1.2, 2.5, 4.0, 7.5, 12.0, 20.0],
        dtype=np.float64,
    )
    r_x = ",".join(f"{v:.17g}" for v in x)
    r_data = _run_r_json(
        f"""
x <- c({r_x})
out <- list(
  bs_d1_f = splines::bs(x, df = 4, degree = 1, intercept = FALSE),
  bs_d1_t = splines::bs(x, df = 5, degree = 1, intercept = TRUE),
  bs_d2_f = splines::bs(x, df = 5, degree = 2, intercept = FALSE),
  bs_d2_t = splines::bs(x, df = 6, degree = 2, intercept = TRUE),
  bs_d3_f = splines::bs(x, df = 6, degree = 3, intercept = FALSE),
  bs_d3_t = splines::bs(x, df = 7, degree = 3, intercept = TRUE),
  ns_1_f  = splines::ns(x, df = 1, intercept = FALSE),
  ns_2_t  = splines::ns(x, df = 2, intercept = TRUE),
  ns_4_f  = splines::ns(x, df = 4, intercept = FALSE),
  ns_5_t  = splines::ns(x, df = 5, intercept = TRUE),
  po1_o = stats::poly(x, 1, raw = FALSE),
  po2_o = stats::poly(x, 2, raw = FALSE),
  po3_o = stats::poly(x, 3, raw = FALSE),
  po4_o = stats::poly(x, 4, raw = FALSE),
  po5_o = stats::poly(x, 5, raw = FALSE),
  po1_r = stats::poly(x, 1, raw = TRUE),
  po2_r = stats::poly(x, 2, raw = TRUE),
  po3_r = stats::poly(x, 3, raw = TRUE),
  po4_r = stats::poly(x, 4, raw = TRUE),
  po5_r = stats::poly(x, 5, raw = TRUE)
)
pairs <- mapply(function(k, v) sprintf('"%s":%s', k, to_json_mat(v)), names(out), out)
cat(paste0("{{", paste(pairs, collapse = ","), "}}"))
"""
    )

    for degree, df_no, df_yes in ((1, 4, 5), (2, 5, 6), (3, 6, 7)):
        b_no = so.formula.bspline_basis(x, df=df_no, degree=degree, include_intercept=False)
        b_yes = so.formula.bspline_basis(x, df=df_yes, degree=degree, include_intercept=True)
        _assert_close(b_no, r_data[f"bs_d{degree}_f"], rtol=1e-12, atol=1e-12)
        _assert_close(b_yes, r_data[f"bs_d{degree}_t"], rtol=1e-12, atol=1e-12)
        # Partition of unity when include_intercept=True
        _assert_close(np.sum(b_yes, axis=1), np.ones(len(x)), rtol=1e-13, atol=1e-13)

    for key, df, inc in (
        ("ns_1_f", 1, False),
        ("ns_2_t", 2, True),
        ("ns_4_f", 4, False),
        ("ns_5_t", 5, True),
    ):
        ns_mat = so.formula.natural_spline_basis(x, df=df, include_intercept=inc)
        _assert_close(ns_mat, r_data[key], rtol=1e-12, atol=1e-12, label=key)

    # Boundary-slope linearity check: for a cubic polynomial, the 4-point one-sided
    # difference gives the exact boundary second derivative f''(b0) = f''(b1) = 0,
    # and the boundary tangent matches R `predict(ns(...))` linear extrapolation.
    x_dense = np.linspace(0.0, 10.0, 201)
    h_step = x_dense[1] - x_dense[0]
    ns_dense = so.formula.natural_spline_basis(x_dense, df=5, include_intercept=True)
    left_d2 = (2.0 * ns_dense[0] - 5.0 * ns_dense[1] + 4.0 * ns_dense[2] - ns_dense[3]) / (
        h_step**2
    )
    right_d2 = (2.0 * ns_dense[-1] - 5.0 * ns_dense[-2] + 4.0 * ns_dense[-3] - ns_dense[-4]) / (
        h_step**2
    )
    assert np.max(np.abs(left_d2)) < 1e-11
    assert np.max(np.abs(right_d2)) < 1e-11
    r_extrap = _run_r_json(
        """
xd <- seq(0, 10, length.out = 201)
b  <- splines::ns(xd, df = 5, intercept = TRUE)
p0 <- predict(b, c(-1.0, 0.0, 10.0, 12.0))
cat(sprintf('{"pred":%s}', to_json_mat(p0)))
"""
    )
    r_pred = np.asarray(r_extrap["pred"], dtype=np.float64)
    # Left/right linear extrapolation slope from R predict(ns(...)) matches finite-diff boundary slope
    slope_l_r = r_pred[1] - r_pred[0]
    slope_r_r = (r_pred[3] - r_pred[2]) / 2.0
    slope_l_so = (ns_dense[1] - ns_dense[0]) / h_step
    slope_r_so = (ns_dense[-1] - ns_dense[-2]) / h_step
    _assert_close(slope_l_so, slope_l_r, rtol=1e-3, atol=1e-4, label="ns left boundary slope")
    _assert_close(slope_r_so, slope_r_r, rtol=1e-3, atol=1e-4, label="ns right boundary slope")

    for deg in range(1, 6):
        po_o = so.formula.poly_basis(x, degree=deg, raw=False)
        po_r = so.formula.poly_basis(x, degree=deg, raw=True)
        _assert_close(po_o, r_data[f"po{deg}_o"], rtol=1e-11, atol=1e-12, label=f"poly({deg}, F)")
        _assert_close(po_r, r_data[f"po{deg}_r"], rtol=1e-12, atol=1e-12, label=f"poly({deg}, T)")
        # Orthogonal polynomials have orthonormal columns & zero column means
        _assert_close(po_o.T @ po_o, np.eye(deg), rtol=1e-11, atol=1e-11)
        _assert_close(np.mean(po_o, axis=0), np.zeros(deg), rtol=1e-12, atol=1e-12)


def test_formula_tabular_arrow_polars_pandas_sliced_and_missing() -> None:
    raw = {
        "y": np.array([1.2, 2.5, 0.8, 3.1, 4.4, 2.0, 5.2, 1.9, 3.7, 2.8, 4.9, 3.3]),
        "x1": np.array([1.5, 0.8, 0.2, 0.1, 0.5, 0.9, 1.2, 1.6, 2.0, 2.4, 2.9, 3.3]),
        "x2": np.array([0.4, 1.1, -0.7, 0.9, -1.2, 0.3, 1.8, -0.5, 0.6, -0.9, 1.4, 0.2]),
        "a": ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
    }
    formula = "y ~ x1 * a + x2"

    # Full-table parity across dict, Pandas, Polars, PyArrow, and multi-chunk PyArrow
    y_ref, x_ref, cols_ref, _, kept_ref = so.formula.materialize_formula(formula, raw)
    pa_chunked = pa.concat_tables(
        [
            pa.table({k: v[:5] for k, v in raw.items()}),
            pa.table({k: v[5:] for k, v in raw.items()}),
        ]
    )
    for container in (pd.DataFrame(raw), pl.DataFrame(raw), pa.table(raw), pa_chunked):
        y_c, x_c, cols_c, _, kept_c = so.formula.materialize_formula(formula, container)
        assert cols_c == cols_ref
        assert kept_c == kept_ref
        np.testing.assert_array_equal(y_c, y_ref)
        np.testing.assert_array_equal(x_c, x_ref)

    # Non-zero-offset sliced tables across Pandas, Polars, and multi-chunk PyArrow
    y_pd, x_pd, cols_pd, _, _ = so.formula.materialize_formula(
        formula, pd.DataFrame(raw).iloc[2:10]
    )
    y_pl, x_pl, cols_pl, _, _ = so.formula.materialize_formula(
        formula, pl.DataFrame(raw).slice(2, 8)
    )
    y_pa, x_pa, cols_pa, _, _ = so.formula.materialize_formula(formula, pa_chunked.slice(2, 8))
    assert cols_pd == cols_pl == cols_pa
    np.testing.assert_array_equal(y_pd, y_pl)
    np.testing.assert_array_equal(y_pd, y_pa)
    np.testing.assert_array_equal(x_pd, x_pl)
    np.testing.assert_array_equal(x_pd, x_pa)
    assert y_pa.shape == (8,) and y_pa[0] == pytest.approx(0.8)

    # Missing-value policies: "omit", "raise", "propagate"
    d_miss = {
        "y": np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0]),
        "x1": np.array([10.0, 20.0, np.nan, 40.0, 50.0, 60.0]),
        "x2": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        "g": ["A", "B", "A", "B", "A", "B"],
    }
    y_om, x_om, _, _, kept_om = so.formula.materialize_formula(
        "y ~ x1 + x2 + g", d_miss, missing="omit"
    )
    assert kept_om == [0, 3, 4, 5]
    assert y_om.shape == (4,) and x_om.shape == (4, 4)
    assert np.all(np.isfinite(y_om)) and np.all(np.isfinite(x_om))

    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula("y ~ x1 + x2 + g", d_miss, missing="raise")

    y_pr, x_pr, _, _, kept_pr = so.formula.materialize_formula(
        "y ~ x1 + x2 + g", d_miss, missing="propagate"
    )
    assert kept_pr == [0, 1, 2, 3, 4, 5]
    assert np.isnan(y_pr[1]) and np.isnan(x_pr[2, 1])


# =============================================================================
# Pillar E: `so-optim` (ElasticNet CD, Convex QP, Quantile LP vs sklearn/clarabel/HiGHS)
# =============================================================================


def test_optim_elastic_net_standardize_weights_and_highdim_vs_sklearn() -> None:
    rng = np.random.default_rng(12345)
    n, p = 150, 12
    x = rng.normal(loc=5.0, scale=np.linspace(0.5, 5.0, p), size=(n, p))
    beta_true = np.array([1.5, -2.0, 0.0, 0.8, 0.0, -0.5, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0])
    y = 2.5 + x @ beta_true + rng.normal(0.0, 0.5, size=n)
    weights = rng.uniform(0.2, 3.0, size=n)

    # 1. Exact weighted population-SD standardization convention (glmnet-aligned)
    for fit_int in (True, False):
        for w_opt in (None, weights):
            res_so = so.optim.solve_elastic_net_cd(
                x,
                y,
                lam=0.2,
                alpha=0.5,
                standardize=True,
                fit_intercept=fit_int,
                weights=w_opt,
                tol=1e-12,
                max_iter=50_000,
            )
            assert res_so["converged"]
            w_norm = (w_opt / w_opt.sum()) if w_opt is not None else np.full(n, 1.0 / n)
            mu = (w_norm @ x) if fit_int else np.zeros(p)
            sd = np.sqrt(w_norm @ ((x - mu) ** 2))
            x_std = (x - mu) / sd
            sk = SklearnElasticNet(
                alpha=0.2, l1_ratio=0.5, fit_intercept=fit_int, tol=1e-12, max_iter=100_000
            ).fit(x_std, y, sample_weight=w_opt)
            coef_ref = sk.coef_ / sd
            int_ref = (float(sk.intercept_) - float(mu @ coef_ref)) if fit_int else 0.0
            _assert_close(res_so["coef"], coef_ref, rtol=1e-8, atol=1e-8)
            _assert_close(res_so["intercept"], int_ref, rtol=1e-8, atol=1e-8)

    # 2. Non-uniform sample weights with standardize=False, non_negative=True, fit_intercept=False
    for fit_int, non_neg in ((True, False), (True, True), (False, True)):
        res_w = so.optim.solve_elastic_net_cd(
            x,
            y,
            lam=0.15,
            alpha=0.6,
            standardize=False,
            fit_intercept=fit_int,
            non_negative=non_neg,
            weights=weights,
            tol=1e-12,
            max_iter=50_000,
        )
        assert res_w["converged"]
        sk_w = SklearnElasticNet(
            alpha=0.15,
            l1_ratio=0.6,
            fit_intercept=fit_int,
            positive=non_neg,
            tol=1e-12,
            max_iter=100_000,
        ).fit(x, y, sample_weight=weights)
        _assert_close(res_w["coef"], sk_w.coef_, rtol=1e-8, atol=1e-8)
        _assert_close(res_w["intercept"], float(sk_w.intercept_), rtol=1e-8, atol=1e-8)

    # 3. High-dimensional p > n (50 x 120) vs sklearn & explicit KKT stationarity
    n_hd, p_hd = 50, 120
    x_hd = rng.normal(size=(n_hd, p_hd))
    b_hd = np.zeros(p_hd)
    b_hd[:6] = [2.0, -1.5, 1.0, -0.8, 0.7, -1.2]
    y_hd = 1.0 + x_hd @ b_hd + rng.normal(0.0, 0.3, size=n_hd)
    lam_hd, alpha_hd = 0.2, 0.8
    res_hd = so.optim.solve_elastic_net_cd(
        x_hd,
        y_hd,
        lam=lam_hd,
        alpha=alpha_hd,
        standardize=False,
        fit_intercept=True,
        tol=1e-12,
        max_iter=100_000,
    )
    assert res_hd["converged"] and res_hd["max_kkt_violation"] < 1e-10
    sk_hd = SklearnElasticNet(
        alpha=lam_hd, l1_ratio=alpha_hd, fit_intercept=True, tol=1e-12, max_iter=100_000
    ).fit(x_hd, y_hd)
    _assert_close(res_hd["coef"], sk_hd.coef_, rtol=1e-7, atol=1e-7)
    _assert_close(res_hd["intercept"], float(sk_hd.intercept_), rtol=1e-7, atol=1e-7)

    # Independent subgradient KKT check: grad_loss + lam*(1-alpha)*beta + lam*alpha*s == 0
    resid = y_hd - res_hd["intercept"] - x_hd @ res_hd["coef"]
    grad = -(x_hd.T @ resid) / n_hd + lam_hd * (1.0 - alpha_hd) * res_hd["coef"]
    active = np.abs(res_hd["coef"]) > 1e-10
    _assert_close(
        grad[active] + lam_hd * alpha_hd * np.sign(res_hd["coef"][active]),
        0.0,
        rtol=0.0,
        atol=1e-9,
    )
    assert np.max(np.abs(grad[~active])) <= lam_hd * alpha_hd + 1e-9


def _solve_qp_clarabel(
    h_mat: np.ndarray,
    c_vec: np.ndarray,
    a_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
    g_ineq: np.ndarray | None,
    h_ineq: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    blocks = []
    rhs = []
    cones = []
    if a_eq is not None and b_eq is not None:
        blocks.append(a_eq)
        rhs.append(b_eq)
        cones.append(clarabel.ZeroConeT(len(b_eq)))
    if g_ineq is not None and h_ineq is not None:
        blocks.append(g_ineq)
        rhs.append(h_ineq)
        cones.append(clarabel.NonnegativeConeT(len(h_ineq)))
    a_all = sp.csc_matrix(np.vstack(blocks))
    b_all = np.concatenate(rhs)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-13
    settings.tol_gap_rel = 1e-13
    settings.tol_feas = 1e-13
    sol = clarabel.DefaultSolver(sp.csc_matrix(h_mat), c_vec, a_all, b_all, cones, settings).solve()
    return np.asarray(sol.x, dtype=np.float64), float(sol.obj_val)


def test_optim_solve_qp_regimes_vs_exact_slsqp_and_clarabel() -> None:
    rng = np.random.default_rng(7777)
    a_fac = rng.normal(size=(10, 6))
    h_pd = a_fac.T @ a_fac + np.eye(6)
    c_vec = rng.normal(size=6)

    # 1. Unconstrained PD QP -> exact H^{-1}(-c)
    r_unc = so.optim.solve_qp(h_pd, c_vec, tol=1e-12)
    assert r_unc["converged"]
    _assert_close(r_unc["x"], sla.solve(h_pd, -c_vec), rtol=1e-12, atol=1e-12)

    # 2. Equality-only QP -> exact KKT block linear solve
    a_eq = rng.normal(size=(2, 6))
    b_eq = rng.normal(size=2)
    r_eq = so.optim.solve_qp(h_pd, c_vec, a_eq=a_eq, b_eq=b_eq, tol=1e-12)
    assert r_eq["converged"]
    kkt_lhs = np.block([[h_pd, a_eq.T], [a_eq, np.zeros((2, 2))]])
    x_eq_ref = sla.solve(kkt_lhs, np.concatenate([-c_vec, b_eq]))[:6]
    _assert_close(r_eq["x"], x_eq_ref, rtol=1e-12, atol=1e-12)

    # 3. Inequality-only QP -> SLSQP & Clarabel + KKT checks
    g_in = np.vstack([-np.eye(6), np.ones((1, 6))])
    h_in = np.concatenate([np.zeros(6), [2.5]])
    r_in = so.optim.solve_qp(h_pd, c_vec, g_ineq=g_in, h_ineq=h_in, tol=1e-12)
    assert r_in["converged"]
    x_cl, obj_cl = _solve_qp_clarabel(h_pd, c_vec, None, None, g_in, h_in)
    _assert_close(r_in["x"], x_cl, rtol=1e-8, atol=1e-8)
    _assert_close(r_in["objective"], obj_cl, rtol=1e-10, atol=1e-10)
    res_sl = sopt.minimize(
        lambda x: float(0.5 * x @ h_pd @ x + c_vec @ x),
        x0=np.full(6, 0.2),
        jac=lambda x: h_pd @ x + c_vec,
        bounds=[(0.0, None)] * 6,
        constraints=[
            {"type": "ineq", "fun": lambda x: 2.5 - np.sum(x), "jac": lambda _: -np.ones(6)}
        ],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res_sl.success
    _assert_close(r_in["x"], res_sl.x, rtol=1e-7, atol=1e-7)

    # 4. PSD rank-deficient Hessian (rank 3 in R^6) on simplex vs Clarabel
    u_psd = rng.normal(size=(3, 6))
    h_psd = u_psd.T @ u_psd
    a_simp = np.ones((1, 6))
    b_simp = np.array([1.0])
    g_nonneg = -np.eye(6)
    h_nonneg = np.zeros(6)
    r_psd = so.optim.solve_qp(
        h_psd, c_vec, a_eq=a_simp, b_eq=b_simp, g_ineq=g_nonneg, h_ineq=h_nonneg, tol=1e-11
    )
    assert r_psd["converged"]
    x_psd_cl, obj_psd_cl = _solve_qp_clarabel(h_psd, c_vec, a_simp, b_simp, g_nonneg, h_nonneg)
    _assert_close(r_psd["objective"], obj_psd_cl, rtol=1e-8, atol=1e-9)
    _assert_close(r_psd["x"], x_psd_cl, rtol=1e-7, atol=1e-7)

    # 5. Ill-conditioned 1e8 spectral scaling QP vs Clarabel
    q_orth, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    h_ill = q_orth @ np.diag([1e8, 1e6, 1e4, 1e2, 1.0, 1.0]) @ q_orth.T
    c_ill = rng.normal(size=6) * 1e4
    r_ill = so.optim.solve_qp(
        h_ill, c_ill, a_eq=a_simp, b_eq=b_simp, g_ineq=g_nonneg, h_ineq=h_nonneg, tol=1e-10
    )
    assert r_ill["converged"]
    x_ill_cl, obj_ill_cl = _solve_qp_clarabel(h_ill, c_ill, a_simp, b_simp, g_nonneg, h_nonneg)
    _assert_close(r_ill["objective"], obj_ill_cl, rtol=1e-8, atol=1e-7)
    _assert_close(r_ill["x"], x_ill_cl, rtol=1e-7, atol=1e-7)


def _highs_quantile_lp(x: np.ndarray, y: np.ndarray, tau: float) -> tuple[np.ndarray, float]:
    n, p = x.shape
    c_lp = np.concatenate([np.zeros(2 * p), np.full(n, tau), np.full(n, 1.0 - tau)])
    a_lp = sp.hstack(
        [
            sp.csc_matrix(x),
            sp.csc_matrix(-x),
            sp.eye(n, format="csc"),
            -sp.eye(n, format="csc"),
        ],
        format="csc",
    )
    res = sopt.linprog(c_lp, A_eq=a_lp, b_eq=y, bounds=(0.0, None), method="highs")
    assert res.success
    return res.x[:p] - res.x[p : 2 * p], float(res.fun)


def test_optim_solve_quantile_lp_extreme_taus_ties_and_rank_def_vs_highs() -> None:
    rng = np.random.default_rng(314159)
    n, p = 200, 4
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    y = x @ np.array([1.0, -2.0, 0.5, 1.2]) + rng.standard_t(df=3, size=n)

    # 1. Extreme quantiles tau = 0.05 and tau = 0.95
    for tau in (0.05, 0.95):
        r_so = so.optim.solve_quantile_lp(x, y, tau, tol=1e-10)
        b_hi, loss_hi = _highs_quantile_lp(x, y, tau)
        assert r_so["converged"]
        _assert_close(r_so["coef"], b_hi, rtol=1e-8, atol=1e-8, label=f"QR tau={tau} coef")
        _assert_close(r_so["check_loss"], loss_hi, rtol=1e-9, atol=1e-9, label=f"QR tau={tau} loss")

    # 2. Heavily tied discrete y (non-unique primal faces -> verify exact optimal check loss)
    y_tied = np.round(y)
    r_tied = so.optim.solve_quantile_lp(x, y_tied, 0.5, tol=1e-10)
    _, loss_tied = _highs_quantile_lp(x, y_tied, 0.5)
    assert r_tied["converged"]
    _assert_close(r_tied["check_loss"], loss_tied, rtol=1e-8, atol=1e-8, label="QR tied y loss")
    resid_tied = y_tied - x @ r_tied["coef"]
    direct_loss = float(np.sum(resid_tied * (0.5 - (resid_tied < 0.0))))
    _assert_close(direct_loss, loss_tied, rtol=1e-8, atol=1e-8, label="QR tied y direct loss")

    # 3. Rank-deficient design X (exact collinear column -> verify exact optimal check loss)
    x_rd = np.column_stack([x, 2.0 * x[:, 1] - x[:, 2]])
    r_rd = so.optim.solve_quantile_lp(x_rd, y, 0.5, tol=1e-10)
    _, loss_rd = _highs_quantile_lp(x_rd, y, 0.5)
    assert r_rd["converged"]
    _assert_close(r_rd["check_loss"], loss_rd, rtol=1e-8, atol=1e-8, label="QR rank-def X loss")
