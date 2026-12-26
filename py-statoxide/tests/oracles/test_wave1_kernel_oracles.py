"""Wave 1 mature-ecosystem oracle parity test suite for StatOxide kernel crates.

Validates all five Wave 1 numerical pillars exposed through `statoxide`:
  A. `statoxide.special` (`so-special`) vs `scipy.special`, `scipy.stats`, and live R `stats`
  B. `statoxide.dist`    (`so-dist`)    vs `scipy.stats`, `arch.univariate`, and live R `stats`
  C. `statoxide.linalg`  (`so-linalg`)  vs `scipy.linalg`, `pyhdfe`, `statsmodels`, and live R `lm`
  D. `statoxide.formula` (`so-formula`) vs live R `model.matrix`, `splines::bs/ns`, `stats::poly`,
                                           and `contr.treatment/sum/helmert/poly`
  E. `statoxide.optim`   (`so-optim`)   vs `scipy.optimize` (HiGHS/SLSQP), `statsmodels.QuantReg`,
                                           and `sklearn.linear_model.ElasticNet`
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

import arch.univariate as arch_univ
import mpmath
import numpy as np
import pyhdfe
import pytest
import scipy
import scipy.integrate as spi
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.sparse as sp
import scipy.special as sc
from scipy import stats
from sklearn.linear_model import ElasticNet as SklearnElasticNet
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tsa.filters.hp_filter import hpfilter

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None
requires_r = pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not found in PATH")
_SCIPY_VERSION = tuple(int(part) for part in scipy.__version__.split(".")[:2])


def _mpmath_student_t_ppf(df: float, probs: np.ndarray) -> np.ndarray:
    """50-digit mpmath Student-t quantile reference (avoids SciPy < 1.16 Cephes stdtrit 2.5e-12 drift)."""
    with mpmath.workdps(50):
        nu = mpmath.mpf(df)
        half_nu = nu / 2
        half = mpmath.mpf("0.5")
        out = np.empty(len(probs), dtype=np.float64)
        for i, p_val in enumerate(probs):
            if p_val == 0.5:
                out[i] = 0.0
                continue
            neg = p_val < 0.5
            q = mpmath.mpf(p_val if neg else 1.0 - p_val)
            x0 = mpmath.mpf(abs(float(stats.t(df=df).ppf(float(q)))))
            root = mpmath.findroot(
                lambda x, target=q: half
                * mpmath.betainc(half_nu, half, 0, nu / (nu + x * x), regularized=True)
                - target,
                x0,
            )
            out[i] = float(-root if neg else root)
        return out


def _mpmath_hansen_skew_t_ppf(nu: float, lam: float, probs: np.ndarray) -> np.ndarray:
    """50-digit mpmath Hansen (1994) Eq. 10 skewed-t quantile reference."""
    with mpmath.workdps(50):
        nu_m = mpmath.mpf(nu)
        lam_m = mpmath.mpf(lam)
        c = mpmath.gamma((nu_m + 1) / 2) / (
            mpmath.sqrt(mpmath.pi * (nu_m - 2)) * mpmath.gamma(nu_m / 2)
        )
        a = 4 * lam_m * c * ((nu_m - 2) / (nu_m - 1))
        b = mpmath.sqrt(1 + 3 * lam_m * lam_m - a * a)
        scale_t = mpmath.sqrt((nu_m - 2) / nu_m)
        p0 = (1 - lam_m) / 2
        half_nu = nu_m / 2
        half = mpmath.mpf("0.5")
        out = np.empty(len(probs), dtype=np.float64)
        for i, p_val in enumerate(probs):
            p_m = mpmath.mpf(p_val)
            if p_m < p0:
                u = p_m / (1 - lam_m)
                coef = (1 - lam_m) / b
            else:
                u = (p_m + lam_m) / (1 + lam_m)
                coef = (1 + lam_m) / b
            if u == half:
                t_q = mpmath.mpf(0)
            else:
                neg = u < half
                q = u if neg else 1 - u
                x0 = mpmath.mpf(abs(float(stats.t(df=nu).ppf(float(q)))))
                root = mpmath.findroot(
                    lambda x, target=q: half
                    * mpmath.betainc(half_nu, half, 0, nu_m / (nu_m + x * x), regularized=True)
                    - target,
                    x0,
                )
                t_q = -root if neg else root
            out[i] = float(coef * scale_t * t_q - a / b)
        return out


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
# Pillar A: `so-special` vs `scipy.special` & live R (`1e-11` to `1e-14`)
# =============================================================================


def test_special_gamma_polygamma_and_beta_vs_scipy() -> None:
    xs = np.array([0.05, 0.25, 0.5, 1.0, 1.5, 2.5, 5.0, 12.7, 50.0, 150.0, 1000.0])
    _assert_close(so.special.lgamma(xs), sc.gammaln(xs), rtol=1e-13, atol=1e-13, label="lgamma")

    xs_dig = np.array([-3.7, -1.25, -0.3, 0.05, 0.5, 1.0, 2.5, 10.0, 100.0])
    _assert_close(
        so.special.digamma(xs_dig), sc.digamma(xs_dig), rtol=1e-13, atol=1e-13, label="digamma"
    )
    _assert_close(
        so.special.trigamma(xs), sc.polygamma(1, xs), rtol=1e-13, atol=1e-13, label="trigamma"
    )
    for n in (0, 1, 2, 3, 4):
        _assert_close(
            so.special.polygamma(n, xs),
            sc.polygamma(n, xs),
            rtol=1e-12,
            atol=1e-12,
            label=f"polygamma({n})",
        )

    a_vals = np.array([0.2, 0.5, 1.0, 2.5, 10.0, 100.0, 0.5])
    b_vals = np.array([0.3, 0.5, 3.0, 4.5, 20.0, 150.0, 50.0])
    _assert_close(
        so.special.lbeta(a_vals, b_vals),
        sc.betaln(a_vals, b_vals),
        rtol=1e-13,
        atol=1e-13,
        label="lbeta",
    )


def test_special_incomplete_gamma_and_extreme_tail_inverses_vs_scipy() -> None:
    cases = [
        (0.25, 0.1),
        (0.5, 0.5),
        (0.5, 5.0),
        (1.0, 2.0),
        (2.5, 1.0),
        (2.5, 10.0),
        (10.0, 5.0),
        (10.0, 20.0),
        (50.0, 45.0),
        (50.0, 75.0),
        (200.0, 190.0),
    ]
    a_arr = np.array([c[0] for c in cases])
    x_arr = np.array([c[1] for c in cases])
    _assert_close(
        so.special.gammainc(a_arr, x_arr),
        sc.gammainc(a_arr, x_arr),
        rtol=1e-12,
        atol=1e-14,
        label="gammainc",
    )
    _assert_close(
        so.special.gammaincc(a_arr, x_arr),
        sc.gammaincc(a_arr, x_arr),
        rtol=1e-12,
        atol=1e-14,
        label="gammaincc",
    )

    p_grid = np.array([1e-12, 1e-6, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-10])
    for a in (0.3, 0.5, 1.0, 2.5, 10.0, 50.0):
        _assert_close(
            so.special.gammaincinv(a, p_grid),
            sc.gammaincinv(a, p_grid),
            rtol=1e-12,
            atol=1e-13,
            label=f"gammaincinv(a={a})",
        )
        _assert_close(
            so.special.gammainccinv(a, p_grid),
            sc.gammainccinv(a, p_grid),
            rtol=1e-12,
            atol=1e-13,
            label=f"gammainccinv(a={a})",
        )

    # Extreme upper tail down to q = 1e-100
    q_extreme = np.array([1e-15, 1e-30, 1e-50, 1e-100])
    for a in (0.5, 2.5, 10.0, 50.0):
        _assert_close(
            so.special.gammainccinv(a, q_extreme),
            sc.gammainccinv(a, q_extreme),
            rtol=1e-12,
            atol=1e-12,
            label=f"gammainccinv extreme tail (a={a})",
        )


def test_special_incomplete_beta_and_inverses_vs_scipy() -> None:
    cases = [
        (0.5, 0.5, 0.2),
        (0.5, 0.5, 0.8),
        (1.0, 3.0, 0.25),
        (2.5, 4.5, 0.4),
        (5.0, 2.0, 0.7),
        (10.0, 10.0, 0.5),
        (20.0, 5.0, 0.85),
        (0.3, 15.0, 0.02),
        (50.0, 30.0, 0.6),
    ]
    a = np.array([c[0] for c in cases])
    b = np.array([c[1] for c in cases])
    x = np.array([c[2] for c in cases])
    _assert_close(
        so.special.betainc(a, b, x), sc.betainc(a, b, x), rtol=1e-12, atol=1e-14, label="betainc"
    )
    _assert_close(
        so.special.betaincc(a, b, x), sc.betaincc(a, b, x), rtol=1e-12, atol=1e-14, label="betaincc"
    )

    p_grid = np.array([1e-10, 1e-4, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0 - 1e-8])
    for av, bv in ((0.5, 0.5), (2.0, 5.0), (10.0, 3.0), (25.0, 25.0)):
        _assert_close(
            so.special.betaincinv(av, bv, p_grid),
            sc.betaincinv(av, bv, p_grid),
            rtol=1e-11,
            atol=1e-13,
            label=f"betaincinv({av},{bv})",
        )
        _assert_close(
            so.special.betainccinv(av, bv, p_grid),
            sc.betainccinv(av, bv, p_grid),
            rtol=1e-11,
            atol=1e-13,
            label=f"betainccinv({av},{bv})",
        )


def test_special_erf_normal_and_owens_t_vs_scipy() -> None:
    xs = np.array([-5.0, -2.5, -1.0, -0.1, 0.0, 0.1, 1.0, 2.5, 5.0])
    _assert_close(so.special.erf(xs), sc.erf(xs), rtol=1e-14, atol=1e-14, label="erf")
    _assert_close(so.special.erfc(xs), sc.erfc(xs), rtol=1e-13, atol=1e-14, label="erfc")

    xs_erfcx = np.array([-2.0, -0.5, 0.0, 0.5, 2.0, 10.0, 30.0, 100.0])
    _assert_close(
        so.special.erfcx(xs_erfcx), sc.erfcx(xs_erfcx), rtol=1e-13, atol=1e-14, label="erfcx"
    )

    ys_erf = np.array([-0.999999, -0.9, -0.5, 0.0, 0.5, 0.9, 0.999999])
    _assert_close(so.special.erfinv(ys_erf), sc.erfinv(ys_erf), rtol=1e-13, atol=1e-14)
    ys_erfc = np.array([1e-15, 1e-8, 0.01, 0.5, 1.0, 1.5, 1.999999])
    _assert_close(so.special.erfcinv(ys_erfc), sc.erfcinv(ys_erfc), rtol=1e-13, atol=1e-14)

    xs_norm = np.array([-8.0, -3.5, -1.96, 0.0, 1.96, 3.5, 8.0])
    _assert_close(so.special.norm_cdf(xs_norm), sc.ndtr(xs_norm), rtol=1e-13, atol=1e-14)
    _assert_close(so.special.norm_sf(xs_norm), sc.ndtr(-xs_norm), rtol=1e-13, atol=1e-14)

    xs_log = np.array([-50.0, -35.0, -20.0, -10.0, -3.0, 0.0, 3.0, 10.0, 30.0])
    _assert_close(
        so.special.log_ndtr(xs_log), sc.log_ndtr(xs_log), rtol=1e-13, atol=1e-13, label="log_ndtr"
    )

    ps = np.array([1e-15, 1e-8, 1e-4, 0.025, 0.5, 0.975, 1.0 - 1e-8, 1.0 - 1e-15])
    _assert_close(so.special.norm_ppf(ps), sc.ndtri(ps), rtol=1e-13, atol=1e-13, label="norm_ppf")
    _assert_close(so.special.norm_isf(ps), -sc.ndtri(ps), rtol=1e-13, atol=1e-13, label="norm_isf")

    h_vals = np.array([-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 5.0])
    a_vals = np.array([-4.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.5, 10.0])
    hh, aa = np.meshgrid(h_vals, a_vals)
    h_flat, a_flat = hh.ravel(), aa.ravel()
    _assert_close(
        so.special.owens_t(h_flat, a_flat),
        sc.owens_t(h_flat, a_flat),
        rtol=1e-12,
        atol=1e-14,
        label="owens_t",
    )


def test_special_bessel_and_lambert_w_vs_scipy() -> None:
    xs_mod = np.array([0.0, 0.1, 0.5, 1.5, 3.75, 8.0, 20.0])
    _assert_close(so.special.bessel_i0(xs_mod), sc.i0(xs_mod), rtol=1e-13, atol=1e-14)
    _assert_close(so.special.bessel_i1(xs_mod), sc.i1(xs_mod), rtol=1e-13, atol=1e-14)

    xs_scaled = np.array([0.0, 0.1, 1.0, 3.75, 10.0, 30.0, 100.0])
    _assert_close(so.special.bessel_i0e(xs_scaled), sc.i0e(xs_scaled), rtol=1e-13, atol=1e-14)
    _assert_close(so.special.bessel_i1e(xs_scaled), sc.i1e(xs_scaled), rtol=1e-13, atol=1e-14)

    xs_pos = np.array([0.05, 0.25, 1.0, 2.0, 5.0, 15.0, 40.0])
    _assert_close(so.special.bessel_k0(xs_pos), sc.k0(xs_pos), rtol=1e-13, atol=1e-14)
    _assert_close(so.special.bessel_k1(xs_pos), sc.k1(xs_pos), rtol=1e-13, atol=1e-14)
    xs_kscaled = np.array([0.05, 0.5, 2.0, 10.0, 30.0, 100.0])
    _assert_close(so.special.bessel_k0e(xs_kscaled), sc.k0e(xs_kscaled), rtol=1e-13, atol=1e-14)
    _assert_close(so.special.bessel_k1e(xs_kscaled), sc.k1e(xs_kscaled), rtol=1e-13, atol=1e-14)

    for nu in (0.0, 0.25, 0.5, 1.5, 2.5, 5.0, 10.0):
        x_iv = np.array([0.2, 1.0, 3.5, 10.0])
        _assert_close(
            so.special.bessel_iv(nu, x_iv),
            sc.iv(nu, x_iv),
            rtol=1e-11,
            atol=1e-13,
            label=f"bessel_iv(nu={nu})",
        )
        x_kv = np.array([0.2, 1.0, 3.5, 10.0])
        _assert_close(
            so.special.bessel_kv(nu, x_kv),
            sc.kv(nu, x_kv),
            rtol=1e-11,
            atol=1e-13,
            label=f"bessel_kv(nu={nu})",
        )

    x_w0 = np.array([-np.exp(-1.0) + 1e-6, -0.3, -0.1, 0.0, 0.5, 2.0, 20.0, 1e4])
    _assert_close(
        so.special.lambert_w0(x_w0),
        sc.lambertw(x_w0, k=0).real,
        rtol=1e-13,
        atol=1e-14,
        label="lambert_w0",
    )
    x_wm1 = np.array([-np.exp(-1.0) + 1e-6, -0.35, -0.2, -0.05, -1e-4, -1e-10])
    _assert_close(
        so.special.lambert_wm1(x_wm1),
        sc.lambertw(x_wm1, k=-1).real,
        rtol=1e-13,
        atol=1e-14,
        label="lambert_wm1",
    )


def test_special_noncentral_and_hypergeometric_vs_scipy() -> None:
    ncx_cases = [
        (0.5, 2.0, 1.0),
        (5.0, 4.0, 2.5),
        (15.0, 6.0, 10.0),
        (40.0, 10.0, 25.0),
        (3.0, 1.5, 0.5),
    ]
    for x, df, nc in ncx_cases:
        _assert_close(
            so.special.nchisq_cdf(x, df, nc),
            stats.ncx2.cdf(x, df, nc),
            rtol=1e-11,
            atol=1e-13,
            label=f"nchisq_cdf({x},{df},{nc})",
        )
        _assert_close(
            so.special.nchisq_sf(x, df, nc),
            stats.ncx2.sf(x, df, nc),
            rtol=1e-11,
            atol=1e-13,
            label=f"nchisq_sf({x},{df},{nc})",
        )

    nct_cases = [
        (-2.5, 5.0, 1.2),
        (0.0, 5.0, 1.2),
        (1.5, 5.0, 1.2),
        (3.5, 10.0, 2.5),
        (-1.5, 8.0, -2.0),
        (0.8, 25.0, 0.5),
    ]
    for x, df, nc in nct_cases:
        _assert_close(
            so.special.nct_cdf(x, df, nc),
            stats.nct.cdf(x, df, nc),
            rtol=1e-11,
            atol=1e-12,
            label=f"nct_cdf({x},{df},{nc})",
        )

    ncf_cases = [
        (0.5, 4.0, 10.0, 2.0),
        (2.5, 4.0, 10.0, 2.0),
        (5.0, 6.0, 20.0, 8.0),
        (1.2, 2.0, 15.0, 0.5),
        (3.0, 10.0, 30.0, 12.0),
    ]
    for x, df1, df2, nc in ncf_cases:
        _assert_close(
            so.special.ncf_cdf(x, df1, df2, nc),
            stats.ncf.cdf(x, df1, df2, nc),
            rtol=1e-11,
            atol=1e-12,
            label=f"ncf_cdf({x},{df1},{df2},{nc})",
        )

    hyp1f1_cases = [
        (0.5, 1.5, 0.0),
        (1.5, 2.5, 1.2),
        (2.0, 5.0, -3.0),
        (0.5, 2.0, 4.5),
        (3.0, 4.0, -1.5),
        (1.0, 3.0, 8.0),
    ]
    for a, b, z in hyp1f1_cases:
        _assert_close(
            so.special.hyp1f1(a, b, z),
            sc.hyp1f1(a, b, z),
            rtol=1e-11,
            atol=1e-13,
            label=f"hyp1f1({a},{b},{z})",
        )

    hyp2f1_cases = [
        (0.5, 1.0, 1.5, 0.25),
        (1.5, 2.0, 3.5, 0.5),
        (0.5, 0.5, 1.5, -0.5),
        (1.0, 2.0, 4.0, 0.85),
        (2.0, 3.0, 5.5, -1.5),
        (0.25, 0.75, 2.0, 0.9),
    ]
    for a, b, c, z in hyp2f1_cases:
        _assert_close(
            so.special.hyp2f1(a, b, c, z),
            sc.hyp2f1(a, b, c, z),
            rtol=1e-11,
            atol=1e-13,
            label=f"hyp2f1({a},{b},{c},{z})",
        )


def test_special_autocovariance_fft_vs_exact_numpy() -> None:
    rng = np.random.default_rng(2026)
    for n in (16, 64, 75, 97):
        x = rng.normal(loc=3.5, scale=2.0, size=n)
        xc = x - np.mean(x)
        expected = np.array([np.dot(xc[: n - h], xc[h:]) / n for h in range(n)], dtype=np.float64)
        actual = so.special.autocovariance_fft(x)
        _assert_close(actual, expected, rtol=1e-12, atol=1e-12, label=f"autocovariance_fft(n={n})")


@requires_r
def test_special_vs_live_r_stats() -> None:
    r_data = _run_r_json(
        """
cat(sprintf(
  paste0(
    '{',
    '"lgamma":%s,',
    '"digamma":%s,',
    '"trigamma":%s,',
    '"polygamma3":%s,',
    '"lbeta":%s,',
    '"gammainccinv_1e100":%s,',
    '"log_ndtr":%s,',
    '"nchisq_cdf":%s,',
    '"nct_cdf":%s,',
    '"ncf_cdf":%s',
    '}'
  ),
  to_json_vec(lgamma(c(0.5, 2.5, 12.7, 100.0))),
  to_json_vec(digamma(c(0.25, 1.0, 5.5, 50.0))),
  to_json_vec(trigamma(c(0.25, 1.0, 5.5, 50.0))),
  to_json_vec(psigamma(c(0.5, 2.0, 10.0), deriv = 3)),
  to_json_vec(lbeta(c(0.5, 2.5, 10.0), c(0.5, 4.5, 20.0))),
  to_json_vec(qgamma(1e-100, shape = c(0.5, 2.5, 10.0, 50.0), rate = 1, lower.tail = FALSE)),
  to_json_vec(pnorm(c(-50.0, -30.0, -10.0, -1.0, 2.0), log.p = TRUE)),
  to_json_vec(pchisq(c(5.0, 15.0, 40.0), df = c(4.0, 6.0, 10.0), ncp = c(2.5, 10.0, 25.0))),
  to_json_vec(pt(c(-2.5, 0.0, 1.5, 3.5, -1.5), df = c(5, 5, 5, 10, 8), ncp = c(1.2, 1.2, 1.2, 2.5, -2.0))),
  to_json_vec(pf(c(0.5, 2.5, 5.0, 3.0), df1 = c(4, 4, 6, 10), df2 = c(10, 10, 20, 30), ncp = c(2, 2, 8, 12)))
))
"""
    )
    _assert_close(so.special.lgamma([0.5, 2.5, 12.7, 100.0]), r_data["lgamma"], rtol=1e-13, atol=1e-13)
    _assert_close(so.special.digamma([0.25, 1.0, 5.5, 50.0]), r_data["digamma"], rtol=1e-13, atol=1e-13)
    _assert_close(
        so.special.trigamma([0.25, 1.0, 5.5, 50.0]), r_data["trigamma"], rtol=1e-13, atol=1e-13
    )
    _assert_close(
        so.special.polygamma(3, [0.5, 2.0, 10.0]), r_data["polygamma3"], rtol=1e-12, atol=1e-12
    )
    _assert_close(
        so.special.lbeta([0.5, 2.5, 10.0], [0.5, 4.5, 20.0]),
        r_data["lbeta"],
        rtol=1e-13,
        atol=1e-13,
    )
    _assert_close(
        so.special.gammainccinv([0.5, 2.5, 10.0, 50.0], 1e-100),
        r_data["gammainccinv_1e100"],
        rtol=1e-12,
        atol=1e-12,
        label="gammainccinv(q=1e-100) vs R",
    )
    _assert_close(
        so.special.log_ndtr([-50.0, -30.0, -10.0, -1.0, 2.0]),
        r_data["log_ndtr"],
        rtol=1e-13,
        atol=1e-13,
        label="log_ndtr vs R",
    )
    _assert_close(
        so.special.nchisq_cdf([5.0, 15.0, 40.0], [4.0, 6.0, 10.0], [2.5, 10.0, 25.0]),
        r_data["nchisq_cdf"],
        rtol=1e-11,
        atol=1e-12,
        label="nchisq_cdf vs R",
    )
    _assert_close(
        so.special.nct_cdf([-2.5, 0.0, 1.5, 3.5, -1.5], [5, 5, 5, 10, 8], [1.2, 1.2, 1.2, 2.5, -2.0]),
        r_data["nct_cdf"],
        rtol=1e-11,
        atol=1e-12,
        label="nct_cdf vs R",
    )
    # R's `pnbeta` truncates its noncentral-F series at ~4e-10, whereas StatOxide and
    # SciPy agree with the exact Poisson-Beta series to ~1e-16 (verified above).
    _assert_close(
        so.special.ncf_cdf([0.5, 2.5, 5.0, 3.0], [4, 4, 6, 10], [10, 10, 20, 30], [2, 2, 8, 12]),
        r_data["ncf_cdf"],
        rtol=1e-9,
        atol=1e-9,
        label="ncf_cdf vs R (R pnbeta truncation floor ~4e-10)",
    )


# =============================================================================
# Pillar B: `so-dist` vs `scipy.stats`, `arch.univariate`, & live R
# =============================================================================


CONTINUOUS_ORACLE_SPECS: list[tuple[str, dict[str, Any], Any, list[float], float, bool]] = [
    # (so_name, so_params, scipy_frozen, x_eval, tol, check_entropy)
    ("normal", {"mu": 1.5, "sigma": 2.25}, stats.norm(loc=1.5, scale=2.25), [-2.0, 1.5, 4.2], 1e-12, True),
    ("student_t", {"df": 5.0}, stats.t(df=5.0), [-2.5, 0.0, 1.8], 1e-12, True),
    ("noncentral_t", {"df": 8.0, "nc": 1.5}, stats.nct(df=8.0, nc=1.5), [-1.0, 1.0, 3.5], 1e-10, False),
    ("chi2", {"df": 6.0}, stats.chi2(df=6.0), [0.5, 4.0, 12.0], 1e-12, True),
    ("noncentral_chi2", {"df": 5.0, "nc": 3.0}, stats.ncx2(df=5.0, nc=3.0), [1.0, 6.0, 15.0], 1e-10, False),
    ("f", {"df1": 5.0, "df2": 12.0}, stats.f(dfn=5.0, dfd=12.0), [0.4, 1.2, 3.5], 1e-12, True),
    (
        "noncentral_f",
        {"df1": 4.0, "df2": 15.0, "nc": 3.0},
        stats.ncf(dfn=4.0, dfd=15.0, nc=3.0),
        [0.5, 2.0, 5.0],
        1e-10,
        False,
    ),
    ("gamma", {"shape": 2.5, "rate": 1.5}, stats.gamma(a=2.5, scale=1.0 / 1.5), [0.4, 1.5, 4.0], 1e-12, True),
    ("gamma", {"shape": 3.2, "scale": 2.0}, stats.gamma(a=3.2, scale=2.0), [1.0, 5.0, 12.0], 1e-12, True),
    ("invgamma", {"shape": 4.0, "scale": 2.5}, stats.invgamma(a=4.0, scale=2.5), [0.3, 0.8, 2.5], 1e-12, True),
    ("beta", {"alpha": 2.3, "beta": 4.1}, stats.beta(a=2.3, b=4.1), [0.1, 0.4, 0.85], 1e-12, True),
    ("weibull", {"shape": 1.8, "scale": 2.5}, stats.weibull_min(c=1.8, scale=2.5), [0.5, 2.0, 4.5], 1e-12, True),
    ("loglogistic", {"shape": 3.5, "scale": 1.8}, stats.fisk(c=3.5, scale=1.8), [0.5, 1.8, 4.0], 1e-12, True),
    # InverseGaussian: StatOxide(mu, lam) <-> scipy.stats.invgauss(mu=mu/lam, scale=lam)
    (
        "invgauss",
        {"mu": 2.0, "lambda": 3.5},
        stats.invgauss(mu=2.0 / 3.5, scale=3.5),
        [0.4, 1.5, 4.0],
        1e-11,
        True,
    ),
    (
        "skewnorm",
        {"loc": 0.5, "scale": 1.5, "alpha": 2.5},
        stats.skewnorm(a=2.5, loc=0.5, scale=1.5),
        [-0.5, 1.0, 3.0],
        1e-10,
        False,
    ),
    # GEV: StatOxide uses Coles (2001) sign xi; SciPy genextreme uses c = -xi
    (
        "gev",
        {"loc": 1.0, "scale": 2.0, "shape": 0.15},
        stats.genextreme(c=-0.15, loc=1.0, scale=2.0),
        [-0.5, 1.5, 5.0],
        1e-12,
        True,
    ),
    (
        "gev",
        {"loc": 1.0, "scale": 2.0, "shape": -0.2},
        stats.genextreme(c=0.2, loc=1.0, scale=2.0),
        [-1.0, 1.0, 4.0],
        1e-12,
        True,
    ),
    (
        "gev",
        {"loc": 1.0, "scale": 2.0, "shape": 0.0},
        stats.genextreme(c=0.0, loc=1.0, scale=2.0),
        [-1.0, 1.0, 4.0],
        1e-12,
        True,
    ),
    (
        "gpd",
        {"loc": 0.5, "scale": 1.5, "shape": 0.2},
        stats.genpareto(c=0.2, loc=0.5, scale=1.5),
        [0.8, 2.0, 6.0],
        1e-12,
        True,
    ),
    (
        "gpd",
        {"loc": 0.5, "scale": 1.5, "shape": -0.25},
        stats.genpareto(c=-0.25, loc=0.5, scale=1.5),
        [0.8, 2.0, 5.0],
        1e-12,
        True,
    ),
    (
        "gpd",
        {"loc": 0.5, "scale": 1.5, "shape": 0.0},
        stats.genpareto(c=0.0, loc=0.5, scale=1.5),
        [0.8, 2.0, 5.0],
        1e-12,
        True,
    ),
    (
        "vonmises",
        {"mu": 0.4, "kappa": 2.5},
        stats.vonmises(kappa=2.5, loc=0.4),
        [-1.5, 0.4, 2.0],
        1e-11,
        True,
    ),
    ("laplace", {"loc": -0.5, "scale": 1.7}, stats.laplace(loc=-0.5, scale=1.7), [-2.0, -0.5, 2.5], 1e-12, True),
    ("logistic", {"loc": 1.0, "scale": 0.8}, stats.logistic(loc=1.0, scale=0.8), [-1.0, 1.0, 3.0], 1e-12, True),
    # LogNormal: StatOxide(mu, sigma) <-> scipy.stats.lognorm(s=sigma, scale=exp(mu))
    (
        "lognormal",
        {"mu": 0.5, "sigma": 0.7},
        stats.lognorm(s=0.7, scale=np.exp(0.5)),
        [0.5, 1.8, 5.0],
        1e-12,
        True,
    ),
    ("cauchy", {"loc": 0.3, "scale": 1.4}, stats.cauchy(loc=0.3, scale=1.4), [-2.0, 0.3, 3.5], 1e-12, True),
    ("pareto", {"scale": 1.5, "shape": 3.5}, stats.pareto(b=3.5, scale=1.5), [1.8, 3.0, 7.0], 1e-12, True),
    ("gumbel", {"loc": 0.5, "scale": 1.8}, stats.gumbel_r(loc=0.5, scale=1.8), [-1.0, 1.0, 4.5], 1e-12, True),
    ("rayleigh", {"scale": 2.2}, stats.rayleigh(scale=2.2), [0.5, 2.0, 5.0], 1e-12, True),
    (
        "ged",
        {"loc": 0.3, "scale": 1.4, "beta": 1.5},
        stats.gennorm(beta=1.5, loc=0.3, scale=1.4),
        [-1.5, 0.3, 2.2],
        1e-12,
        True,
    ),
]


@pytest.mark.parametrize(
    ("name", "params", "sc_dist", "xs", "tol", "check_entropy"),
    CONTINUOUS_ORACLE_SPECS,
    ids=[f"{s[0]}_{i}" for i, s in enumerate(CONTINUOUS_ORACLE_SPECS)],
)
def test_dist_continuous_vs_scipy(
    name: str,
    params: dict[str, Any],
    sc_dist: Any,
    xs: list[float],
    tol: float,
    check_entropy: bool,
) -> None:
    probs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    x_arr = np.asarray(xs, dtype=np.float64)
    res = so.dist.eval_continuous(name, params, x_arr, probs)

    _assert_close(res["pdf"], sc_dist.pdf(x_arr), rtol=tol, atol=tol, label=f"{name} pdf")
    _assert_close(res["log_pdf"], sc_dist.logpdf(x_arr), rtol=tol, atol=tol, label=f"{name} log_pdf")
    _assert_close(res["cdf"], sc_dist.cdf(x_arr), rtol=tol, atol=tol, label=f"{name} cdf")
    _assert_close(res["sf"], sc_dist.sf(x_arr), rtol=tol, atol=tol, label=f"{name} sf")
    if name == "student_t" and _SCIPY_VERSION < (1, 16):
        # SciPy < 1.16 uses legacy Cephes `stdtrit` (~2.5e-12 error at df=5, p=0.25);
        # verify against exact 50-digit mpmath Student-t quantiles at full 1e-12 tolerance.
        ref_ppf = _mpmath_student_t_ppf(float(params["df"]), probs)
        ref_isf = -ref_ppf
    else:
        ref_ppf = sc_dist.ppf(probs)
        ref_isf = sc_dist.isf(probs)
    _assert_close(res["ppf"], ref_ppf, rtol=tol, atol=tol, label=f"{name} ppf")
    _assert_close(res["isf"], ref_isf, rtol=tol, atol=tol, label=f"{name} isf")

    sc_mean = float(sc_dist.mean())
    if np.isfinite(sc_mean):
        assert res["mean"] is not None
        _assert_close(res["mean"], sc_mean, rtol=tol, atol=tol, label=f"{name} mean")
    else:
        assert res["mean"] is None

    sc_var = float(sc_dist.var())
    if np.isfinite(sc_var):
        assert res["variance"] is not None
        _assert_close(res["variance"], sc_var, rtol=tol, atol=tol, label=f"{name} variance")
    else:
        assert res["variance"] is None

    if check_entropy:
        sc_ent = float(sc_dist.entropy())
        _assert_close(res["entropy"], sc_ent, rtol=tol, atol=tol, label=f"{name} entropy")
    else:
        assert np.isfinite(res["entropy"])


def test_dist_heavy_tail_numeric_entropy() -> None:
    """Verify full-support quantile-knot infinite-tail `numeric_entropy` to < 1e-11."""
    cases: list[tuple[str, dict[str, Any], Any, float, float]] = [
        (
            "invgauss",
            {"mu": 2.0, "lambda": 3.5},
            stats.invgauss(mu=2.0 / 3.5, scale=3.5),
            0.0,
            np.inf,
        ),
        (
            "noncentral_t",
            {"df": 8.0, "nc": 1.5},
            stats.nct(df=8.0, nc=1.5),
            -np.inf,
            np.inf,
        ),
        (
            "noncentral_f",
            {"df1": 4.0, "df2": 15.0, "nc": 3.0},
            stats.ncf(dfn=4.0, dfd=15.0, nc=3.0),
            0.0,
            np.inf,
        ),
        (
            "skewnorm",
            {"loc": 0.5, "scale": 1.5, "alpha": 2.5},
            stats.skewnorm(a=2.5, loc=0.5, scale=1.5),
            -np.inf,
            np.inf,
        ),
        (
            "noncentral_chi2",
            {"df": 5.0, "nc": 3.0},
            stats.ncx2(df=5.0, nc=3.0),
            0.0,
            np.inf,
        ),
    ]
    for name, params, sc_dist, lo, hi in cases:
        so_ent = so.dist.eval_continuous(name, params, [1.0])["entropy"]
        if name == "invgauss":
            ref_ent = float(sc_dist.entropy())
        else:
            ref_ent, _ = spi.quad(
                lambda x, d=sc_dist: -d.pdf(x) * d.logpdf(x) if d.pdf(x) > 0.0 else 0.0,
                lo,
                hi,
                epsabs=1e-13,
                epsrel=1e-13,
                limit=250,
            )
        _assert_close(so_ent, ref_ent, rtol=1e-11, atol=1e-11, label=f"{name} numeric_entropy")


def test_dist_financial_volatility_vs_arch() -> None:
    resids = np.array([-3.0, -1.2, -0.3, 0.0, 0.4, 1.5, 3.2], dtype=np.float64)
    sigma2 = np.ones_like(resids)
    probs = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], dtype=np.float64)

    # Hansen (1994) Skewed-t vs arch.univariate.SkewStudent
    arch_skt = arch_univ.SkewStudent()
    for nu, lam in ((5.0, -0.35), (6.5, 0.0), (12.0, 0.4)):
        arch_params = np.array([nu, lam], dtype=np.float64)
        res = so.dist.eval_continuous("hansen_skew_t", {"nu": nu, "lambda": lam}, resids, probs)
        _assert_close(
            res["log_pdf"],
            arch_skt.loglikelihood(arch_params, resids, sigma2, individual=True),
            rtol=1e-12,
            atol=1e-12,
            label=f"hansen_skew_t log_pdf ({nu},{lam})",
        )
        _assert_close(
            res["cdf"],
            arch_skt.cdf(resids, arch_params),
            rtol=1e-12,
            atol=1e-12,
            label=f"hansen_skew_t cdf ({nu},{lam})",
        )
        # `arch.univariate.SkewStudent.ppf` delegates to `scipy.stats.t.ppf`, which in
        # SciPy < 1.16 uses Cephes `stdtrit` (~3.2e-11 error at nu=6.5, p=0.05). Verify
        # against 50-digit mpmath Hansen (1994) Eq. 10 at full 1e-11 tolerance on SciPy < 1.16.
        ref_skt_ppf = (
            _mpmath_hansen_skew_t_ppf(nu, lam, probs)
            if _SCIPY_VERSION < (1, 16)
            else arch_skt.ppf(probs, arch_params)
        )
        _assert_close(
            res["ppf"],
            ref_skt_ppf,
            rtol=1e-11,
            atol=1e-11,
            label=f"hansen_skew_t ppf ({nu},{lam})",
        )
        assert abs(res["mean"]) < 1e-14
        assert abs(res["variance"] - 1.0) < 1e-14

    # Unit-variance GED vs arch.univariate.GeneralizedError (arch enforces nu >= 1.01)
    arch_ged = arch_univ.GeneralizedError()
    for beta in (1.05, 1.5, 2.0, 3.0):
        arch_params = np.array([beta], dtype=np.float64)
        res = so.dist.eval_continuous("ged", {"beta": beta, "unit_variance": True}, resids, probs)
        _assert_close(
            res["log_pdf"],
            arch_ged.loglikelihood(arch_params, resids, sigma2, individual=True),
            rtol=1e-12,
            atol=1e-12,
            label=f"ged unit_variance log_pdf (beta={beta})",
        )
        _assert_close(
            res["cdf"],
            arch_ged.cdf(resids, arch_params),
            rtol=1e-12,
            atol=1e-12,
            label=f"ged unit_variance cdf (beta={beta})",
        )
        _assert_close(
            res["ppf"],
            arch_ged.ppf(probs, arch_params),
            rtol=1e-11,
            atol=1e-11,
            label=f"ged unit_variance ppf (beta={beta})",
        )
        assert abs(res["mean"]) < 1e-14
        assert abs(res["variance"] - 1.0) < 1e-13

    # Exact unit-variance Laplace limit (beta = 1.0, unsupported by arch's nu >= 1.01 clamp)
    res_lap = so.dist.eval_continuous("ged", {"beta": 1.0, "unit_variance": True}, resids, probs)
    sc_lap = stats.laplace(loc=0.0, scale=1.0 / np.sqrt(2.0))
    _assert_close(res_lap["log_pdf"], sc_lap.logpdf(resids), rtol=1e-12, atol=1e-12)
    _assert_close(res_lap["cdf"], sc_lap.cdf(resids), rtol=1e-12, atol=1e-12)
    _assert_close(res_lap["ppf"], sc_lap.ppf(probs), rtol=1e-12, atol=1e-12)


DISCRETE_ORACLE_SPECS: list[tuple[str, dict[str, Any], Any, list[int], float]] = [
    ("bernoulli", {"p": 0.35}, stats.bernoulli(0.35), [0, 1], 1e-13),
    ("binomial", {"n": 15, "p": 0.4}, stats.binom(15, 0.4), [0, 3, 6, 10, 15], 1e-12),
    (
        "betabinom",
        {"n": 12, "alpha": 2.5, "beta": 3.5},
        stats.betabinom(12, 2.5, 3.5),
        [0, 2, 5, 9, 12],
        1e-12,
    ),
    ("poisson", {"lambda": 4.2}, stats.poisson(4.2), [0, 2, 4, 8, 12], 1e-12),
    ("negbin", {"r": 4.5, "p": 0.35}, stats.nbinom(4.5, 0.35), [0, 3, 8, 15], 1e-12),
    # NB2 mean-dispersion parameterization: r = 1/alpha, p = r/(r + mu)
    (
        "negbin",
        {"mu": 6.0, "alpha": 0.25},
        stats.nbinom(4.0, 4.0 / 10.0),
        [0, 3, 6, 12],
        1e-12,
    ),
    ("geometric", {"p": 0.3}, stats.geom(0.3), [1, 2, 5, 10], 1e-12),
    # Hypergeometric: StatOxide(population=M, successes=K, draws=N) <-> scipy.stats.hypergeom(M, K, N)
    (
        "hypergeom",
        {"population": 30, "successes": 11, "draws": 8},
        stats.hypergeom(M=30, n=11, N=8),
        [0, 2, 4, 6, 8],
        1e-12,
    ),
    ("skellam", {"mu1": 4.5, "mu2": 2.5}, stats.skellam(4.5, 2.5), [-4, -1, 0, 2, 6], 1e-11),
    ("zipf", {"a": 3.5}, stats.zipf(3.5), [1, 2, 4, 8], 1e-11),
]


@pytest.mark.parametrize(
    ("name", "params", "sc_dist", "ks", "tol"),
    DISCRETE_ORACLE_SPECS,
    ids=[f"{s[0]}_{i}" for i, s in enumerate(DISCRETE_ORACLE_SPECS)],
)
def test_dist_discrete_vs_scipy(
    name: str,
    params: dict[str, Any],
    sc_dist: Any,
    ks: list[int],
    tol: float,
) -> None:
    probs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    k_arr = np.asarray(ks, dtype=np.int64)
    res = so.dist.eval_discrete(name, params, k_arr, probs)

    _assert_close(res["pmf"], sc_dist.pmf(k_arr), rtol=tol, atol=tol, label=f"{name} pmf")
    _assert_close(res["log_pmf"], sc_dist.logpmf(k_arr), rtol=tol, atol=tol, label=f"{name} log_pmf")
    _assert_close(res["cdf"], sc_dist.cdf(k_arr), rtol=tol, atol=tol, label=f"{name} cdf")
    _assert_close(res["sf"], sc_dist.sf(k_arr), rtol=tol, atol=tol, label=f"{name} sf")
    np.testing.assert_array_equal(res["ppf"], sc_dist.ppf(probs).astype(np.int64))

    sc_mean = float(sc_dist.mean())
    if np.isfinite(sc_mean):
        _assert_close(res["mean"], sc_mean, rtol=tol, atol=tol, label=f"{name} mean")
    sc_var = float(sc_dist.var())
    if np.isfinite(sc_var):
        _assert_close(res["variance"], sc_var, rtol=tol, atol=tol, label=f"{name} variance")


def test_dist_multivariate_vs_scipy() -> None:
    mean = np.array([1.0, -0.5, 2.0])
    cov = np.array([[2.0, 0.6, -0.3], [0.6, 1.5, 0.4], [-0.3, 0.4, 1.8]])
    pts = np.array([[0.5, -0.2, 1.5], [2.0, 0.5, 0.0], [-1.0, -1.5, 3.0]])

    # MVN (cov and precision parameterizations)
    sc_mvn = stats.multivariate_normal(mean=mean, cov=cov)
    so_mvn = so.dist.eval_multivariate("mvn", {"mean": mean, "cov": cov}, pts)
    _assert_close(so_mvn["log_pdf"], sc_mvn.logpdf(pts), rtol=1e-12, atol=1e-12, label="mvn log_pdf")
    _assert_close(so_mvn["pdf"], sc_mvn.pdf(pts), rtol=1e-12, atol=1e-12, label="mvn pdf")
    _assert_close(so_mvn["mean"], mean, rtol=1e-14, atol=1e-14)
    _assert_close(so_mvn["cov"], cov, rtol=1e-13, atol=1e-13)
    _assert_close(so_mvn["entropy"], sc_mvn.entropy(), rtol=1e-12, atol=1e-12)

    so_mvn_prec = so.dist.eval_multivariate("mvn", {"mean": mean, "precision": sla.inv(cov)}, pts)
    _assert_close(so_mvn_prec["log_pdf"], sc_mvn.logpdf(pts), rtol=1e-12, atol=1e-12)

    # MVT
    df_t = 6.0
    sc_mvt = stats.multivariate_t(loc=mean, shape=cov, df=df_t)
    so_mvt = so.dist.eval_multivariate("mvt", {"loc": mean, "scale": cov, "df": df_t}, pts)
    _assert_close(so_mvt["log_pdf"], sc_mvt.logpdf(pts), rtol=1e-12, atol=1e-12, label="mvt log_pdf")
    _assert_close(so_mvt["pdf"], sc_mvt.pdf(pts), rtol=1e-12, atol=1e-12, label="mvt pdf")
    _assert_close(so_mvt["mean"], mean, rtol=1e-13, atol=1e-13)
    _assert_close(so_mvt["cov"], cov * (df_t / (df_t - 2.0)), rtol=1e-12, atol=1e-12)
    _assert_close(so_mvt["entropy"], sc_mvt.entropy(), rtol=1e-12, atol=1e-12)

    # Dirichlet
    alpha = np.array([2.5, 4.0, 1.5, 3.0])
    simplex_pt = np.array([0.2, 0.4, 0.1, 0.3])
    sc_dir = stats.dirichlet(alpha=alpha)
    so_dir = so.dist.eval_multivariate("dirichlet", {"alpha": alpha}, simplex_pt)
    _assert_close(so_dir["log_pdf"], sc_dir.logpdf(simplex_pt), rtol=1e-12, atol=1e-12)
    _assert_close(so_dir["pdf"], sc_dir.pdf(simplex_pt), rtol=1e-12, atol=1e-12)
    _assert_close(so_dir["mean"], sc_dir.mean(), rtol=1e-13, atol=1e-13)
    _assert_close(so_dir["cov"], sc_dir.cov(), rtol=1e-12, atol=1e-12)
    _assert_close(so_dir["entropy"], sc_dir.entropy(), rtol=1e-12, atol=1e-12)

    # Wishart
    df_w = 7.0
    scale_w = np.array([[2.0, 0.5, 0.2], [0.5, 1.5, -0.3], [0.2, -0.3, 1.2]])
    x_spd = np.array([[8.0, 1.5, 0.5], [1.5, 6.0, -1.0], [0.5, -1.0, 5.0]])
    sc_w = stats.wishart(df=df_w, scale=scale_w)
    so_w = so.dist.eval_multivariate("wishart", {"df": df_w, "scale": scale_w}, x_spd)
    _assert_close(so_w["log_pdf"], sc_w.logpdf(x_spd), rtol=1e-12, atol=1e-12, label="wishart log_pdf")
    _assert_close(so_w["pdf"], sc_w.pdf(x_spd), rtol=1e-12, atol=1e-12, label="wishart pdf")
    _assert_close(so_w["mean"], sc_w.mean(), rtol=1e-12, atol=1e-12)
    _assert_close(so_w["entropy"], sc_w.entropy(), rtol=1e-12, atol=1e-12)

    # Inverse-Wishart
    df_iw = 8.0
    sc_iw = stats.invwishart(df=df_iw, scale=scale_w)
    so_iw = so.dist.eval_multivariate("invwishart", {"df": df_iw, "scale": scale_w}, x_spd)
    _assert_close(
        so_iw["log_pdf"], sc_iw.logpdf(x_spd), rtol=1e-12, atol=1e-12, label="invwishart log_pdf"
    )
    _assert_close(so_iw["pdf"], sc_iw.pdf(x_spd), rtol=1e-12, atol=1e-12, label="invwishart pdf")
    _assert_close(so_iw["mean"], sc_iw.mean(), rtol=1e-12, atol=1e-12)


@requires_r
def test_dist_cross_check_vs_live_r() -> None:
    r_data = _run_r_json(
        """
cat(sprintf(
  '{"dgamma":%s,"pgamma":%s,"qgamma":%s,"dbeta":%s,"dweibull":%s,"dnbinom":%s,"dhyper":%s}',
  to_json_vec(dgamma(c(0.4, 1.5, 4.0), shape = 2.5, rate = 1.5)),
  to_json_vec(pgamma(c(0.4, 1.5, 4.0), shape = 2.5, rate = 1.5)),
  to_json_vec(qgamma(c(0.1, 0.5, 0.9), shape = 2.5, rate = 1.5)),
  to_json_vec(dbeta(c(0.1, 0.4, 0.85), shape1 = 2.3, shape2 = 4.1)),
  to_json_vec(dweibull(c(0.5, 2.0, 4.5), shape = 1.8, scale = 2.5)),
  to_json_vec(dnbinom(c(0, 3, 8, 15), size = 4.5, prob = 0.35)),
  to_json_vec(dhyper(c(0, 2, 4, 6, 8), m = 11, n = 19, k = 8))
))
"""
    )
    g = so.dist.eval_continuous("gamma", {"shape": 2.5, "rate": 1.5}, [0.4, 1.5, 4.0], [0.1, 0.5, 0.9])
    _assert_close(g["pdf"], r_data["dgamma"], rtol=1e-12, atol=1e-13)
    _assert_close(g["cdf"], r_data["pgamma"], rtol=1e-12, atol=1e-13)
    _assert_close(g["ppf"], r_data["qgamma"], rtol=1e-12, atol=1e-13)

    b = so.dist.eval_continuous("beta", {"alpha": 2.3, "beta": 4.1}, [0.1, 0.4, 0.85])
    _assert_close(b["pdf"], r_data["dbeta"], rtol=1e-12, atol=1e-13)

    w = so.dist.eval_continuous("weibull", {"shape": 1.8, "scale": 2.5}, [0.5, 2.0, 4.5])
    _assert_close(w["pdf"], r_data["dweibull"], rtol=1e-12, atol=1e-13)

    nb = so.dist.eval_discrete("negbin", {"r": 4.5, "p": 0.35}, [0, 3, 8, 15])
    _assert_close(nb["pmf"], r_data["dnbinom"], rtol=1e-12, atol=1e-13)

    hy = so.dist.eval_discrete(
        "hypergeom", {"population": 30, "successes": 11, "draws": 8}, [0, 2, 4, 6, 8]
    )
    _assert_close(hy["pmf"], r_data["dhyper"], rtol=1e-12, atol=1e-13)


# =============================================================================
# Pillar C: `so-linalg` vs `scipy.linalg`, `pyhdfe`, `statsmodels`, & live R
# =============================================================================


# Classic NIST StRD / R Longley (1967) ill-conditioned macroeconomic dataset (16 x 7)
_LONGLEY_X = np.array(
    [
        [1.0, 83.0, 234289.0, 2356.0, 1590.0, 107608.0, 1947.0],
        [1.0, 88.5, 259426.0, 2325.0, 1456.0, 108632.0, 1948.0],
        [1.0, 88.2, 258054.0, 3682.0, 1616.0, 109773.0, 1949.0],
        [1.0, 89.5, 284599.0, 3351.0, 1650.0, 110929.0, 1950.0],
        [1.0, 96.2, 328975.0, 2099.0, 3099.0, 112075.0, 1951.0],
        [1.0, 98.1, 346999.0, 1932.0, 3594.0, 113270.0, 1952.0],
        [1.0, 99.0, 365385.0, 1870.0, 3547.0, 115094.0, 1953.0],
        [1.0, 100.0, 363112.0, 3578.0, 3350.0, 116219.0, 1954.0],
        [1.0, 101.2, 397469.0, 2904.0, 3048.0, 117388.0, 1955.0],
        [1.0, 104.6, 419180.0, 2822.0, 2857.0, 118734.0, 1956.0],
        [1.0, 108.4, 442769.0, 2936.0, 2798.0, 120445.0, 1957.0],
        [1.0, 110.8, 444546.0, 4681.0, 2637.0, 121950.0, 1958.0],
        [1.0, 112.6, 482704.0, 3813.0, 2552.0, 123366.0, 1959.0],
        [1.0, 114.2, 502601.0, 3931.0, 2514.0, 125368.0, 1960.0],
        [1.0, 115.7, 518173.0, 4806.0, 2572.0, 127852.0, 1961.0],
        [1.0, 116.9, 554894.0, 4007.0, 2827.0, 130081.0, 1962.0],
    ],
    dtype=np.float64,
)
_LONGLEY_Y = np.array(
    [
        60323.0,
        61122.0,
        60171.0,
        61187.0,
        63221.0,
        63639.0,
        64989.0,
        63761.0,
        66019.0,
        67857.0,
        68169.0,
        66513.0,
        68655.0,
        69564.0,
        69331.0,
        70551.0,
    ],
    dtype=np.float64,
)


def test_linalg_col_piv_qr_ls_full_and_rank_deficient_vs_scipy() -> None:
    # 1. Full-rank ill-conditioned Longley design (cond ~ 4.8e9)
    res = so.linalg.col_piv_qr_ls(_LONGLEY_X, _LONGLEY_Y)
    beta_sc, _, rank_sc, _ = sla.lstsq(_LONGLEY_X, _LONGLEY_Y)
    assert res["rank"] == rank_sc == 7
    _assert_close(res["beta"], beta_sc, rtol=1e-7, atol=1e-7, label="Longley beta vs scipy")
    _assert_close(
        _LONGLEY_X @ res["beta"],
        _LONGLEY_X @ beta_sc,
        rtol=1e-11,
        atol=1e-9,
        label="Longley fitted values",
    )
    h_sc = np.diag(_LONGLEY_X @ sla.pinv(_LONGLEY_X))
    _assert_close(res["hat_diag"], h_sc, rtol=1e-9, atol=1e-10, label="Longley hat_diag")

    # On well-conditioned full-rank design, check tight 1e-12 parity on beta, hat_diag, xtx_pinv
    rng = np.random.default_rng(101)
    x_wc = np.column_stack([np.ones(40), rng.normal(size=(40, 4))])
    y_wc = x_wc @ np.array([2.0, -1.5, 0.7, 3.1, -0.4]) + rng.normal(0, 0.2, 40)
    res_wc = so.linalg.col_piv_qr_ls(x_wc, y_wc)
    beta_wc, _, rank_wc, _ = sla.lstsq(x_wc, y_wc)
    assert res_wc["rank"] == rank_wc == 5
    _assert_close(res_wc["beta"], beta_wc, rtol=1e-12, atol=1e-12)
    _assert_close(res_wc["hat_diag"], np.diag(x_wc @ sla.pinv(x_wc)), rtol=1e-12, atol=1e-12)
    _assert_close(res_wc["xtx_pinv"], sla.inv(x_wc.T @ x_wc), rtol=1e-12, atol=1e-12)

    # 2. Rank-deficient Longley-scale design: append exact collinear columns
    x_rd = np.column_stack(
        [
            x_wc,
            2.0 * x_wc[:, 1] - 0.5 * x_wc[:, 3],
            x_wc[:, 0] + x_wc[:, 2],
        ]
    )
    res_rd = so.linalg.col_piv_qr_ls(x_rd, y_wc)
    beta_rd, _, rank_rd, _ = sla.lstsq(x_rd, y_wc)
    assert res_rd["rank"] == rank_rd == 5
    _assert_close(
        x_rd @ res_rd["beta"], x_rd @ beta_rd, rtol=1e-12, atol=1e-12, label="rank-def fitted"
    )
    _assert_close(
        res_rd["hat_diag"],
        np.diag(x_rd @ sla.pinv(x_rd)),
        rtol=1e-12,
        atol=1e-12,
        label="rank-def hat_diag",
    )
    # Pivoted reflexive generalized inverse identities: G is symmetric, X^TX G X^TX = X^TX,
    # G X^TX G = G, and X G X^T == exact orthogonal projection H = X X^+.
    g = res_rd["xtx_pinv"]
    xtx = x_rd.T @ x_rd
    _assert_close(g, g.T, rtol=1e-12, atol=1e-12, label="g-inv symmetry")
    _assert_close(xtx @ g @ xtx, xtx, rtol=1e-11, atol=1e-11, label="g-inv identity 1")
    _assert_close(g @ xtx @ g, g, rtol=1e-11, atol=1e-11, label="g-inv identity 2")
    _assert_close(x_rd @ g @ x_rd.T, x_rd @ sla.pinv(x_rd), rtol=1e-11, atol=1e-11, label="X G X^T = H")


@requires_r
def test_linalg_col_piv_qr_ls_vs_live_r_lm() -> None:
    # Note: R's `datasets::longley` stores Employed/GNP/Unemployed/Armed.Forces/Population
    # divided by 1000 relative to NIST StRD Longley, so pass the exact NIST design matrix
    # directly into R's `lm()` to verify bit-aligned full-rank and rank-deficient parity.
    r_x = ",".join(f"{v:.17g}" for v in _LONGLEY_X.ravel())
    r_y = ",".join(f"{v:.17g}" for v in _LONGLEY_Y)
    r_data = _run_r_json(
        f"""
X <- matrix(c({r_x}), nrow = 16, ncol = 7, byrow = TRUE)
y <- c({r_y})
fit <- lm(y ~ X - 1)
X_rd <- cbind(X, 2.0 * X[, 2] - 0.5 * X[, 7])
fit_rd <- lm(y ~ X_rd - 1)
cat(sprintf(
  '{{"beta":%s,"fitted":%s,"hat":%s,"rank":%d,"rd_fitted":%s,"rd_hat":%s,"rd_rank":%d}}',
  to_json_vec(coef(fit)),
  to_json_vec(fitted(fit)),
  to_json_vec(hatvalues(fit)),
  fit$rank,
  to_json_vec(fitted(fit_rd)),
  to_json_vec(hatvalues(fit_rd)),
  fit_rd$rank
))
"""
    )
    res = so.linalg.col_piv_qr_ls(_LONGLEY_X, _LONGLEY_Y)
    assert res["rank"] == r_data["rank"] == 7
    _assert_close(res["beta"], r_data["beta"], rtol=1e-7, atol=1e-7, label="Longley beta vs R lm")
    _assert_close(
        _LONGLEY_X @ res["beta"],
        r_data["fitted"],
        rtol=1e-11,
        atol=1e-9,
        label="Longley fitted vs R lm",
    )
    _assert_close(res["hat_diag"], r_data["hat"], rtol=1e-9, atol=1e-10, label="Longley hat vs R")

    x_rd = np.column_stack([_LONGLEY_X, 2.0 * _LONGLEY_X[:, 1] - 0.5 * _LONGLEY_X[:, 6]])
    res_rd = so.linalg.col_piv_qr_ls(x_rd, _LONGLEY_Y)
    assert res_rd["rank"] == r_data["rd_rank"] == 7
    _assert_close(
        x_rd @ res_rd["beta"],
        r_data["rd_fitted"],
        rtol=1e-10,
        atol=1e-8,
        label="Longley rank-def fitted vs R lm",
    )
    _assert_close(
        res_rd["hat_diag"],
        r_data["rd_hat"],
        rtol=1e-9,
        atol=1e-10,
        label="Longley rank-def hat vs R lm",
    )


def test_linalg_svd_cholesky_symeig_lyapunov_vs_scipy() -> None:
    rng = np.random.default_rng(77)

    # svd_pinv: full-rank tall, wide, and rank-deficient
    a_tall = rng.normal(size=(12, 5))
    _assert_close(so.linalg.svd_pinv(a_tall), sla.pinv(a_tall), rtol=1e-12, atol=1e-12)
    a_wide = rng.normal(size=(4, 9))
    _assert_close(so.linalg.svd_pinv(a_wide), sla.pinv(a_wide), rtol=1e-12, atol=1e-12)
    a_rd = np.column_stack([a_tall[:, :3], a_tall[:, 0] - 2.0 * a_tall[:, 2]])
    _assert_close(so.linalg.svd_pinv(a_rd), sla.pinv(a_rd), rtol=1e-12, atol=1e-12)

    # cholesky_logdet (including large-scale SPD matrix whose det overflows f64)
    b = rng.normal(size=(8, 8))
    spd = b.T @ b + 2.0 * np.eye(8)
    sign, logdet_np = np.linalg.slogdet(spd)
    assert sign > 0
    _assert_close(so.linalg.cholesky_logdet(spd), logdet_np, rtol=1e-13, atol=1e-13)
    spd_huge = spd * 1e100
    _, logdet_huge = np.linalg.slogdet(spd_huge)
    _assert_close(so.linalg.cholesky_logdet(spd_huge), logdet_huge, rtol=1e-13, atol=1e-12)

    # sym_eig vs scipy.linalg.eigh
    evals_so, evecs_so = so.linalg.sym_eig(spd)
    evals_sc, evecs_sc = sla.eigh(spd)
    _assert_close(evals_so, evals_sc, rtol=1e-12, atol=1e-12, label="sym_eig eigenvalues")
    _assert_close(evecs_so.T @ evecs_so, np.eye(8), rtol=1e-12, atol=1e-12)
    _assert_close(evecs_so @ np.diag(evals_so) @ evecs_so.T, spd, rtol=1e-12, atol=1e-12)
    # Eigenvectors match up to column sign for distinct eigenvalues
    for j in range(8):
        dot = float(np.dot(evecs_so[:, j], evecs_sc[:, j]))
        _assert_close(abs(dot), 1.0, rtol=1e-12, atol=1e-12, label=f"sym_eig vector {j}")

    # solve_discrete_lyapunov: VAR(2) companion matrix (non-symmetric, spectral radius < 1)
    a_lyap = np.array(
        [
            [0.6, 0.15, -0.2, 0.05],
            [-0.1, 0.5, 0.05, -0.15],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    q_lyap = np.array(
        [
            [1.2, 0.3, 0.0, 0.0],
            [0.3, 0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    x_so = so.linalg.solve_discrete_lyapunov(a_lyap, q_lyap)
    x_sc = sla.solve_discrete_lyapunov(a_lyap, q_lyap)
    _assert_close(x_so, x_sc, rtol=1e-12, atol=1e-12, label="solve_discrete_lyapunov vs scipy")


def _hp_filter_lower_bands(n: int, lam: float) -> list[np.ndarray]:
    """Build lower bands [main, sub1, sub2] for pentadiagonal HP system I + lam * D2^T D2."""
    d0 = np.full(n, 1.0 + 6.0 * lam, dtype=np.float64)
    d0[0] = 1.0 + lam
    d0[n - 1] = 1.0 + lam
    d0[1] = 1.0 + 5.0 * lam
    d0[n - 2] = 1.0 + 5.0 * lam

    d1 = np.full(n - 1, -4.0 * lam, dtype=np.float64)
    d1[0] = -2.0 * lam
    d1[n - 2] = -2.0 * lam

    d2 = np.full(n - 2, lam, dtype=np.float64)
    return [d0, d1, d2]


def test_linalg_solve_banded_spd_hp_filter_vs_statsmodels() -> None:
    rng = np.random.default_rng(31415)
    n = 250
    t = np.arange(n, dtype=np.float64)
    y = 0.04 * t + 2.5 * np.sin(2.0 * np.pi * t / 32.0) + rng.normal(0.0, 0.5, size=n)

    for lam in (100.0, 1600.0, 14400.0):
        bands = _hp_filter_lower_bands(n, lam)
        trend_so = so.linalg.solve_banded_spd(bands, y)
        cycle_sm, trend_sm = hpfilter(y, lamb=lam)
        _assert_close(
            trend_so,
            trend_sm,
            rtol=1e-11,
            atol=1e-11,
            label=f"HP filter trend (lam={lam})",
        )
        _assert_close(
            y - trend_so,
            cycle_sm,
            rtol=1e-11,
            atol=1e-11,
            label=f"HP filter cycle (lam={lam})",
        )


def test_linalg_hdfe_demean_vs_pyhdfe() -> None:
    rng = np.random.default_rng(2025)

    # 1. 1-way FE
    n1 = 200
    g1 = rng.integers(0, 15, size=n1)
    x1 = rng.normal(size=(n1, 3))
    alg1 = pyhdfe.create(g1[:, None], drop_singletons=True)
    keep1 = ~alg1.singleton_indices
    py1 = alg1.residualize(x1)
    so1 = so.linalg.hdfe_demean(x1, [g1], drop_singletons=True, tol=1e-12)
    np.testing.assert_array_equal(so1["active_mask"], keep1)
    assert so1["absorbed_dof"] == alg1.degrees
    _assert_close(so1["demeaned"], py1, rtol=1e-10, atol=1e-10, label="1-way HDFE")

    # 2. 2-way FE with 2 disconnected components + cascading singletons
    # Component A: firms 0..7 x years 0..4 (dense)
    # Component B: firms 10..15 x years 10..13 (disconnected from A)
    # Cascading singletons: (99, 0) [singleton firm 99], (98, 98) [isolated],
    # plus (8, 97) [firm 8 has obs (8, 97) and (8, 96); year 97 only has (8, 97) -> drops ->
    # then firm 8 has only (8, 96) -> drops -> then year 96 drops!]
    firms_a = rng.integers(0, 8, size=120)
    years_a = rng.integers(0, 5, size=120)
    firms_b = rng.integers(10, 16, size=80)
    years_b = rng.integers(10, 14, size=80)
    firms = np.concatenate([firms_a, firms_b, np.array([99, 98, 8, 8])])
    years = np.concatenate([years_a, years_b, np.array([0, 98, 97, 96])])
    ids2 = np.column_stack([firms, years])
    x2 = rng.normal(size=(len(firms), 4))

    alg2 = pyhdfe.create(ids2, drop_singletons=True, options={"tol": 1e-12})
    keep2 = ~alg2.singleton_indices
    py2 = alg2.residualize(x2)
    so2 = so.linalg.hdfe_demean(x2, [firms, years], drop_singletons=True, tol=1e-12)
    np.testing.assert_array_equal(so2["active_mask"], keep2)
    assert so2["n_singletons_dropped"] == int(alg2.singletons)
    assert so2["n_singletons_dropped"] >= 4
    assert so2["connected_components"] == 2
    assert so2["absorbed_dof"] == alg2.degrees
    _assert_close(so2["demeaned"], py2, rtol=1e-9, atol=1e-9, label="2-way disconnected HDFE")

    # 3. 3-way weighted FE
    n3 = 300
    ids3 = np.column_stack(
        [
            rng.integers(0, 15, size=n3),
            rng.integers(0, 10, size=n3),
            rng.integers(0, 6, size=n3),
        ]
    )
    w3 = rng.uniform(0.5, 4.0, size=n3)
    x3 = rng.normal(size=(n3, 3))
    alg3 = pyhdfe.create(ids3, drop_singletons=True, options={"tol": 1e-12})
    keep3 = ~alg3.singleton_indices
    py3 = alg3.residualize(x3, weights=w3[:, None])
    so3 = so.linalg.hdfe_demean(
        x3,
        [ids3[:, 0], ids3[:, 1], ids3[:, 2]],
        weights=w3,
        drop_singletons=True,
        tol=1e-12,
    )
    np.testing.assert_array_equal(so3["active_mask"], keep3)
    assert so3["absorbed_dof"] == alg3.degrees
    _assert_close(so3["demeaned"], py3, rtol=1e-9, atol=1e-9, label="3-way weighted HDFE")


# =============================================================================
# Pillar D: `so-formula` vs LIVE R (`model.matrix`, `splines`, `poly`, `contr.*`)
# =============================================================================


@requires_r
def test_formula_interactions_and_contrasts_vs_live_r() -> None:
    y = np.array([1.2, 2.5, 0.8, 3.1, 4.4, 2.0, 5.2, 1.9, 3.7, 2.8, 4.9, 3.3], dtype=np.float64)
    x1 = np.array([-1.5, -0.8, -0.2, 0.1, 0.5, 0.9, 1.2, 1.6, 2.0, 2.4, 2.9, 3.3], dtype=np.float64)
    x2 = np.array([0.4, 1.1, -0.7, 0.9, -1.2, 0.3, 1.8, -0.5, 0.6, -0.9, 1.4, 0.2], dtype=np.float64)
    grp = ["A", "B", "C", "D", "A", "B", "C", "D", "A", "B", "C", "D"]
    data = {"y": y, "x1": x1, "x2": x2, "g": grp}

    r_data = _run_r_json(
        """
df <- data.frame(
  y  = c(1.2, 2.5, 0.8, 3.1, 4.4, 2.0, 5.2, 1.9, 3.7, 2.8, 4.9, 3.3),
  x1 = c(-1.5, -0.8, -0.2, 0.1, 0.5, 0.9, 1.2, 1.6, 2.0, 2.4, 2.9, 3.3),
  x2 = c(0.4, 1.1, -0.7, 0.9, -1.2, 0.3, 1.8, -0.5, 0.6, -0.9, 1.4, 0.2),
  g  = factor(c("A","B","C","D","A","B","C","D","A","B","C","D"), levels = c("A","B","C","D"))
)
m_inter <- model.matrix(~ x1 * x2, data = df)
m_treat <- model.matrix(~ g, data = df, contrasts.arg = list(g = contr.treatment(4)))
m_treat_ref1 <- model.matrix(~ g, data = df, contrasts.arg = list(g = contr.treatment(4, base = 2)))
m_sum <- model.matrix(~ g, data = df, contrasts.arg = list(g = contr.sum(4)))
m_helm <- model.matrix(~ g, data = df, contrasts.arg = list(g = contr.helmert(4)))
m_poly <- model.matrix(~ g, data = df, contrasts.arg = list(g = contr.poly(4)))
m_gx <- model.matrix(~ g * x1, data = df, contrasts.arg = list(g = contr.treatment(4)))
m_noint <- model.matrix(~ 0 + g + x1, data = df)
cat(sprintf(
  '{"inter":%s,"treat":%s,"treat_ref1":%s,"sum":%s,"helm":%s,"poly":%s,"gx":%s,"noint":%s}',
  to_json_mat(m_inter),
  to_json_mat(m_treat),
  to_json_mat(m_treat_ref1),
  to_json_mat(m_sum),
  to_json_mat(m_helm),
  to_json_mat(m_poly),
  to_json_mat(m_gx),
  to_json_mat(m_noint)
))
"""
    )

    _, x_inter, _, _, _ = so.formula.materialize_formula("y ~ x1 * x2", data)
    _assert_close(x_inter, r_data["inter"], rtol=1e-12, atol=1e-12, label="y ~ x1 * x2")

    _, x_treat, _, _, _ = so.formula.materialize_formula("y ~ C(g, Treatment)", data)
    _assert_close(x_treat, r_data["treat"], rtol=1e-12, atol=1e-12, label="contr.treatment")

    _, x_treat1, _, _, _ = so.formula.materialize_formula("y ~ C(g, Treatment, ref=1)", data)
    _assert_close(
        x_treat1, r_data["treat_ref1"], rtol=1e-12, atol=1e-12, label="contr.treatment(base=2)"
    )

    _, x_sum, _, _, _ = so.formula.materialize_formula("y ~ C(g, Sum)", data)
    _assert_close(x_sum, r_data["sum"], rtol=1e-12, atol=1e-12, label="contr.sum")

    _, x_helm, _, _, _ = so.formula.materialize_formula("y ~ C(g, Helmert)", data)
    _assert_close(x_helm, r_data["helm"], rtol=1e-12, atol=1e-12, label="contr.helmert")

    _, x_poly, _, _, _ = so.formula.materialize_formula("y ~ C(g, Poly)", data)
    _assert_close(x_poly, r_data["poly"], rtol=1e-12, atol=1e-12, label="contr.poly")

    _, x_gx, _, _, _ = so.formula.materialize_formula("y ~ g * x1", data)
    _assert_close(x_gx, r_data["gx"], rtol=1e-12, atol=1e-12, label="y ~ g * x1")

    _, x_noint, _, _, _ = so.formula.materialize_formula("y ~ 0 + g + x1", data)
    _assert_close(x_noint, r_data["noint"], rtol=1e-12, atol=1e-12, label="y ~ 0 + g + x1")


@requires_r
def test_formula_splines_and_poly_vs_live_r() -> None:
    x = np.array(
        [
            0.0,
            0.15,
            0.31,
            0.62,
            0.95,
            1.3,
            1.8,
            2.4,
            2.9,
            3.5,
            4.1,
            4.8,
            5.5,
            6.2,
            7.0,
            7.9,
            8.7,
            9.4,
            9.8,
            10.0,
        ],
        dtype=np.float64,
    )
    r_x = ",".join(f"{v:.17g}" for v in x)
    r_data = _run_r_json(
        f"""
x <- c({r_x})
bs_no_int <- splines::bs(x, df = 6, degree = 3, intercept = FALSE)
bs_int    <- splines::bs(x, df = 6, degree = 3, intercept = TRUE)
bs_quad   <- splines::bs(x, df = 5, degree = 2, intercept = FALSE)
ns_no_int <- splines::ns(x, df = 5, intercept = FALSE)
ns_int    <- splines::ns(x, df = 5, intercept = TRUE)
po_orth   <- stats::poly(x, 3, raw = FALSE)
po_raw    <- stats::poly(x, 3, raw = TRUE)
cat(sprintf(
  '{{"bs_no_int":%s,"bs_int":%s,"bs_quad":%s,"ns_no_int":%s,"ns_int":%s,"po_orth":%s,"po_raw":%s}}',
  to_json_mat(bs_no_int),
  to_json_mat(bs_int),
  to_json_mat(bs_quad),
  to_json_mat(ns_no_int),
  to_json_mat(ns_int),
  to_json_mat(po_orth),
  to_json_mat(po_raw)
))
"""
    )

    _assert_close(
        so.formula.bspline_basis(x, df=6, degree=3, include_intercept=False),
        r_data["bs_no_int"],
        rtol=1e-11,
        atol=1e-12,
        label="bs(df=6, deg=3, int=F)",
    )
    _assert_close(
        so.formula.bspline_basis(x, df=6, degree=3, include_intercept=True),
        r_data["bs_int"],
        rtol=1e-11,
        atol=1e-12,
        label="bs(df=6, deg=3, int=T)",
    )
    _assert_close(
        so.formula.bspline_basis(x, df=5, degree=2, include_intercept=False),
        r_data["bs_quad"],
        rtol=1e-11,
        atol=1e-12,
        label="bs(df=5, deg=2, int=F)",
    )
    _assert_close(
        so.formula.natural_spline_basis(x, df=5, include_intercept=False),
        r_data["ns_no_int"],
        rtol=1e-11,
        atol=1e-12,
        label="ns(df=5, int=F)",
    )
    _assert_close(
        so.formula.natural_spline_basis(x, df=5, include_intercept=True),
        r_data["ns_int"],
        rtol=1e-11,
        atol=1e-12,
        label="ns(df=5, int=T)",
    )
    _assert_close(
        so.formula.poly_basis(x, degree=3, raw=False),
        r_data["po_orth"],
        rtol=1e-11,
        atol=1e-12,
        label="poly(3, raw=F)",
    )
    _assert_close(
        so.formula.poly_basis(x, degree=3, raw=True),
        r_data["po_raw"],
        rtol=1e-11,
        atol=1e-12,
        label="poly(3, raw=T)",
    )

    # Also verify end-to-end inside `materialize_formula`
    data = {"y": np.sin(x), "x": x}
    _, x_mat, _, _, _ = so.formula.materialize_formula("y ~ bs(x, 6) + ns(x, 5) + poly(x, 3)", data)
    expected_mat = np.column_stack(
        [
            np.ones(len(x)),
            np.asarray(r_data["bs_no_int"]),
            np.asarray(r_data["ns_no_int"]),
            np.asarray(r_data["po_orth"]),
        ]
    )
    _assert_close(x_mat, expected_mat, rtol=1e-11, atol=1e-12, label="formula bs+ns+poly")


# =============================================================================
# Pillar E: `so-optim` vs `scipy.optimize`, `statsmodels.QuantReg`, `sklearn`
# =============================================================================


def test_optim_solve_lp_vs_scipy_highs() -> None:
    # Standard-form LP 1: multi-constraint production/resource allocation with slacks
    c1 = np.array([-5.0, -4.0, -3.0, 0.0, 0.0, 0.0], dtype=np.float64)
    a1 = np.array(
        [
            [2.0, 3.0, 1.0, 1.0, 0.0, 0.0],
            [4.0, 1.0, 2.0, 0.0, 1.0, 0.0],
            [3.0, 4.0, 2.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    b1 = np.array([5.0, 11.0, 8.0], dtype=np.float64)
    res_so = so.optim.solve_lp(c1, a1, b1, tol=1e-12)
    res_sc = sopt.linprog(c1, A_eq=a1, b_eq=b1, bounds=(0.0, None), method="highs")
    assert res_so["converged"] and res_sc.success
    _assert_close(res_so["objective"], res_sc.fun, rtol=1e-9, atol=1e-9, label="LP1 obj")
    _assert_close(res_so["x"], res_sc.x, rtol=1e-9, atol=1e-9, label="LP1 primal x")

    # Standard-form LP 2: larger randomly generated feasible bounded LP
    rng = np.random.default_rng(1234)
    m, n_orig = 12, 20
    a_orig = rng.uniform(0.1, 2.0, size=(m, n_orig))
    x_feas = rng.uniform(0.2, 1.5, size=n_orig)
    s_feas = rng.uniform(0.2, 1.5, size=m)
    b2 = a_orig @ x_feas + s_feas
    a2 = np.hstack([a_orig, np.eye(m)])
    c2 = np.concatenate([-rng.uniform(1.0, 10.0, size=n_orig), np.zeros(m)])

    res_so2 = so.optim.solve_lp(c2, a2, b2, tol=1e-12)
    res_sc2 = sopt.linprog(c2, A_eq=a2, b_eq=b2, bounds=(0.0, None), method="highs")
    assert res_so2["converged"] and res_sc2.success
    _assert_close(res_so2["objective"], res_sc2.fun, rtol=1e-9, atol=1e-9, label="LP2 obj")
    _assert_close(res_so2["x"], res_sc2.x, rtol=1e-8, atol=1e-8, label="LP2 primal x")


def test_optim_solve_quantile_lp_vs_statsmodels_quantreg() -> None:
    rng = np.random.default_rng(202601)
    n, p = 250, 4
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    beta_true = np.array([1.5, -2.0, 0.75, 1.25])
    # Heteroskedastic heavy-tailed noise so quantiles differ meaningfully
    noise = (1.0 + 0.4 * np.abs(x[:, 1])) * rng.standard_t(df=4, size=n)
    y = x @ beta_true + noise

    for tau in (0.25, 0.5, 0.75):
        res_so = so.optim.solve_quantile_lp(x, y, tau, tol=1e-11)
        res_sm = QuantReg(y, x).fit(q=tau, p_tol=1e-10, max_iter=5000)
        assert res_so["converged"]

        # Exact LP oracle via HiGHS: StatOxide Mehrotra IPM matches exact LP to ~1e-11,
        # whereas statsmodels QuantReg (IRLS with smoothing floor 1e-6) saturates near ~5e-7.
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
        res_hi = sopt.linprog(c_lp, A_eq=a_lp, b_eq=y, bounds=(0.0, None), method="highs")
        assert res_hi.success
        beta_hi = res_hi.x[:p] - res_hi.x[p : 2 * p]

        _assert_close(
            res_so["coef"],
            beta_hi,
            rtol=1e-9,
            atol=1e-9,
            label=f"Quantile LP coef vs exact HiGHS LP (tau={tau})",
        )
        _assert_close(
            res_so["coef"],
            res_sm.params,
            rtol=1e-6,
            atol=1e-6,
            label=f"Quantile LP coef vs statsmodels QuantReg IRLS (tau={tau})",
        )
        # Verify StatOxide check loss matches HiGHS to 1e-9 and is <= statsmodels IRLS loss
        resid_sm = y - x @ res_sm.params
        loss_sm = float(np.sum(resid_sm * (tau - (resid_sm < 0.0))))
        _assert_close(
            res_so["check_loss"],
            float(res_hi.fun),
            rtol=1e-9,
            atol=1e-9,
            label=f"Quantile LP check_loss vs HiGHS (tau={tau})",
        )
        assert res_so["check_loss"] <= loss_sm + 1e-10

    # Large-scale Portnoy-Koenker Schur-complement parity check (N = 2,000, p = 10)
    n_lg, p_lg = 2_000, 10
    x_lg = np.column_stack([np.ones(n_lg), rng.normal(size=(n_lg, p_lg - 1))])
    y_lg = x_lg @ rng.normal(size=p_lg) + rng.standard_t(df=4, size=n_lg)
    tau_lg = 0.5
    res_so_lg = so.optim.solve_quantile_lp(x_lg, y_lg, tau_lg, tol=1e-10)
    assert res_so_lg["converged"]

    c_lg = np.concatenate([np.zeros(2 * p_lg), np.full(n_lg, tau_lg), np.full(n_lg, 1.0 - tau_lg)])
    a_lg = sp.hstack(
        [
            sp.csc_matrix(x_lg),
            sp.csc_matrix(-x_lg),
            sp.eye(n_lg, format="csc"),
            -sp.eye(n_lg, format="csc"),
        ],
        format="csc",
    )
    res_hi_lg = sopt.linprog(c_lg, A_eq=a_lg, b_eq=y_lg, bounds=(0.0, None), method="highs")
    assert res_hi_lg.success
    beta_hi_lg = res_hi_lg.x[:p_lg] - res_hi_lg.x[p_lg : 2 * p_lg]
    _assert_close(
        res_so_lg["coef"],
        beta_hi_lg,
        rtol=1e-8,
        atol=1e-8,
        label="Quantile LP (N=2000, p=10) coef vs HiGHS",
    )
    _assert_close(
        res_so_lg["check_loss"],
        float(res_hi_lg.fun),
        rtol=1e-9,
        atol=1e-9,
        label="Quantile LP (N=2000, p=10) check_loss vs HiGHS",
    )

    res_sm_lg = QuantReg(y_lg, x_lg).fit(q=tau_lg, p_tol=1e-8, max_iter=5000)
    _assert_close(
        res_so_lg["coef"],
        res_sm_lg.params,
        rtol=1e-5,
        atol=1e-5,
        label="Quantile LP (N=2000, p=10) coef vs statsmodels QuantReg",
    )


def test_optim_solve_qp_synthetic_control_simplex_vs_scipy_slsqp() -> None:
    rng = np.random.default_rng(555)
    # Synthetic Control donor pool: T=30 pre-treatment periods, J=10 donor units
    t_pre, j_donors = 30, 10
    x0 = rng.normal(loc=10.0, scale=2.0, size=(t_pre, j_donors))
    w_true = np.array([0.35, 0.0, 0.25, 0.0, 0.15, 0.0, 0.25, 0.0, 0.0, 0.0])
    x1 = x0 @ w_true + rng.normal(0.0, 0.15, size=t_pre)

    # min 0.5 w^T (X0^T X0) w - (X0^T x1)^T w  s.t. 1^T w = 1, -w <= 0
    h_mat = x0.T @ x0
    c_vec = -(x0.T @ x1)
    a_eq = np.ones((1, j_donors), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    g_ineq = -np.eye(j_donors, dtype=np.float64)
    h_ineq = np.zeros(j_donors, dtype=np.float64)

    res_so = so.optim.solve_qp(h_mat, c_vec, a_eq, b_eq, g_ineq, h_ineq, tol=1e-12)
    assert res_so["converged"]

    def obj(w: np.ndarray) -> float:
        return float(0.5 * w @ h_mat @ w + c_vec @ w)

    def jac(w: np.ndarray) -> np.ndarray:
        return h_mat @ w + c_vec

    res_sc = sopt.minimize(
        obj,
        x0=np.full(j_donors, 1.0 / j_donors),
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, None)] * j_donors,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda _: np.ones(j_donors)}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    assert res_sc.success
    _assert_close(res_so["x"], res_sc.x, rtol=1e-7, atol=1e-7, label="Synthetic Control QP w")
    _assert_close(res_so["objective"], res_sc.fun, rtol=1e-9, atol=1e-9, label="Synthetic Control QP obj")
    assert abs(np.sum(res_so["x"]) - 1.0) < 1e-10
    assert np.all(res_so["x"] >= -1e-10)


def test_optim_solve_elastic_net_cd_vs_sklearn() -> None:
    rng = np.random.default_rng(888)
    n, p = 200, 15
    x = rng.normal(size=(n, p))
    beta_true = np.zeros(p)
    beta_true[:5] = [2.5, -1.8, 1.2, -0.9, 0.6]
    y = 3.0 + x @ beta_true + rng.normal(0.0, 0.5, size=n)

    cases = [
        # (lam, alpha, fit_intercept, non_negative)
        (0.05, 1.0, True, False),   # Pure Lasso
        (0.15, 0.5, True, False),   # ElasticNet
        (0.20, 0.25, True, False),  # Ridge-heavy ElasticNet
        (0.08, 0.7, False, False),  # No intercept
        (0.10, 0.8, True, True),    # Non-negative ElasticNet
    ]
    for lam, alpha, fit_int, non_neg in cases:
        res_so = so.optim.solve_elastic_net_cd(
            x,
            y,
            lam=lam,
            alpha=alpha,
            standardize=False,
            fit_intercept=fit_int,
            non_negative=non_neg,
            tol=1e-12,
            max_iter=50_000,
        )
        assert res_so["converged"]
        sk = SklearnElasticNet(
            alpha=lam,
            l1_ratio=alpha,
            fit_intercept=fit_int,
            positive=non_neg,
            tol=1e-12,
            max_iter=100_000,
        ).fit(x, y)
        _assert_close(
            res_so["coef"],
            sk.coef_,
            rtol=1e-7,
            atol=1e-7,
            label=f"ElasticNet coef (lam={lam}, alpha={alpha}, int={fit_int}, nn={non_neg})",
        )
        _assert_close(
            res_so["intercept"],
            float(sk.intercept_),
            rtol=1e-7,
            atol=1e-7,
            label=f"ElasticNet intercept (lam={lam}, alpha={alpha})",
        )

    # Pure Ridge (alpha=0.0): exact closed-form normal-equation oracle
    lam_r = 0.3
    res_ridge = so.optim.solve_elastic_net_cd(
        x, y, lam=lam_r, alpha=0.0, standardize=False, fit_intercept=True, tol=1e-12
    )
    assert res_ridge["converged"]
    xc = x - x.mean(axis=0)
    yc = y - y.mean()
    beta_ridge = sla.solve(xc.T @ xc / n + lam_r * np.eye(p), xc.T @ yc / n)
    int_ridge = float(y.mean() - x.mean(axis=0) @ beta_ridge)
    _assert_close(res_ridge["coef"], beta_ridge, rtol=1e-9, atol=1e-9, label="Ridge coef")
    _assert_close(res_ridge["intercept"], int_ridge, rtol=1e-9, atol=1e-9, label="Ridge intercept")
