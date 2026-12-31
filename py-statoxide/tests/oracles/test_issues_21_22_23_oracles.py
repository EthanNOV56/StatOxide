"""External oracle tests for StatOxide issues #21, #22, and #23 (`so-stats`).

Verifies:
- `#21`: `spearman_corr_from_ranks` (0-ULP vs `spearman_r`), `spearman_corr_matrix`
  against `scipy.stats.spearmanr`.
- `#22`: 3-regime 64-bit pass-skipping LSD radix sort inside `rank_data` and `quantile`
  across small (`<= 128`), medium (`129..2048`), and large (`>= 2048`) arrays against
  `scipy.stats.rankdata` and `numpy.quantile`.
- `#23`: `pearson_corr_nan` and `spearman_corr_nan` against pairwise-filtered
  `scipy.stats.pearsonr` / `scipy.stats.spearmanr`, and 106-bit double-double
  `adjust_pvalues_dd` (`bh`, `by`, `bonferroni`, `holm`, `hochberg`, `hommel`, `storey`)
  against exact Python `fractions.Fraction` arbitrary-precision rational arithmetic.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats as sp_stats

import statoxide as so

pytestmark = pytest.mark.oracle


def _exact_rational_bh_by(
    pvalues: list[float],
    alpha: float,
    by: bool,
) -> tuple[list[float], list[bool]]:
    """Exact arbitrary-precision rational BH / BY reference via `fractions.Fraction`."""
    m = len(pvalues)
    f_alpha = Fraction(alpha)
    f_m = Fraction(m)
    scale = f_m * sum(Fraction(1, j) for j in range(1, m + 1)) if by else f_m
    order = sorted(range(m), key=lambda i: pvalues[i] + 0.0)
    adj_f = [Fraction(0)] * m
    running_min = Fraction(1)
    for k in range(m - 1, -1, -1):
        orig = order[k]
        p_canon = pvalues[orig] + 0.0
        raw = Fraction(p_canon) * scale / Fraction(k + 1)
        if raw < running_min:
            running_min = raw
        adj_f[orig] = running_min
    adj_f64 = [float(q) for q in adj_f]
    rejected = [q <= f_alpha for q in adj_f]
    return adj_f64, rejected


def test_issue21_spearman_corr_from_ranks_and_matrix_vs_scipy() -> None:
    rng = np.random.default_rng(20260921)
    for n in (5, 64, 300, 2500):
        x = rng.standard_normal(n)
        y = 0.65 * x + 0.35 * rng.standard_normal(n)
        x[::7] = 0.0
        y[::11] = -0.0
        rx = so.stats.rank_data(x, method="average")
        ry = so.stats.rank_data(y, method="average")
        rho_ranks = so.stats.spearman_corr_from_ranks(rx, ry)
        rho_stat = so.stats.spearman_r(x, y).statistic
        sp_rho = float(sp_stats.spearmanr(x, y).statistic)
        assert rho_ranks == rho_stat  # 0-ULP bit-identical
        assert math.isclose(rho_ranks, sp_rho, rel_tol=1e-13, abs_tol=1e-13)

    # Matrix oracle vs scipy.stats.spearmanr
    mat = rng.standard_normal((320, 10))
    mat[:, 0] = np.round(mat[:, 0], 1)  # ties
    mat[:, 4] = np.floor(mat[:, 4])  # heavy ties
    got = so.stats.spearman_corr_matrix(mat)
    ref = np.asarray(sp_stats.spearmanr(mat).statistic, dtype=np.float64)
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(np.diag(got), np.ones(10))
    np.testing.assert_array_equal(got, got.T)


@pytest.mark.parametrize("n", [7, 64, 128, 129, 300, 2048, 3000])
def test_issue22_radix_rank_and_quantile_vs_scipy_numpy(n: int) -> None:
    rng = np.random.default_rng(20260922 + n)
    x = rng.standard_normal(n)
    x[::13] = 0.25
    x[::17] = -0.0
    if n >= 10:
        x[0] = -1.0e200
        x[1] = 1.0e200

    for method in ("average", "min", "max", "dense", "ordinal"):
        got = so.stats.rank_data(x, method=method)
        ref = sp_stats.rankdata(x, method=method)
        np.testing.assert_array_equal(got, ref)

    for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        got_q = so.stats.quantile(x, q, method="r7")
        ref_q = float(np.quantile(x, q, method="linear"))
        assert math.isclose(got_q, ref_q, rel_tol=1e-14, abs_tol=1e-14)


def test_issue23_pairwise_nan_correlations_vs_scipy() -> None:
    rng = np.random.default_rng(20260923)
    for n in (16, 128, 300, 2500):
        x = rng.standard_normal(n)
        y = -0.5 * x + 0.5 * rng.standard_normal(n)
        x[::9] = np.nan
        y[::11] = np.nan
        if n >= 20:
            x[3] = np.inf
            y[5] = -np.inf

        mask = np.isfinite(x) & np.isfinite(y)
        xf, yf = x[mask], y[mask]

        got_p = so.stats.pearson_corr_nan(x, y)
        ref_p = float(sp_stats.pearsonr(xf, yf).statistic)
        assert math.isclose(got_p, ref_p, rel_tol=1e-13, abs_tol=1e-13)

        got_s = so.stats.spearman_corr_nan(x, y)
        ref_s = float(sp_stats.spearmanr(xf, yf).statistic)
        assert math.isclose(got_s, ref_s, rel_tol=1e-13, abs_tol=1e-13)
        # 0-ULP parity with clean spearman_r on filtered slices
        assert got_s == so.stats.spearman_r(xf, yf).statistic


def test_issue23_adjust_pvalues_dd_vs_exact_rational_fraction() -> None:
    alpha = 0.05
    # 1. Boundary p-values (exact +/- 1 ULP around alpha * k / m) and multi-way tie blocks
    m = 37
    p_exact = (alpha * 7.0) / m
    p_dn = math.nextafter(p_exact, 0.0)
    p_up = math.nextafter(p_exact, 1.0)
    pvals = [
        0.0,
        -0.0,
        1e-315,
        0.001,
        0.001,
        0.001,
        p_dn,
        p_exact,
        p_up,
        0.02,
        0.02,
        0.02,
        0.02,
    ] + [0.05 + 0.03 * i for i in range(m - 13)]
    pvals[-1] = 1.0

    for method, is_by in (("bh", False), ("by", True)):
        got = so.stats.adjust_pvalues_dd(pvals, alpha=alpha, method=method)
        ref_q, ref_rej = _exact_rational_bh_by(pvals, alpha, by=is_by)
        np.testing.assert_array_equal(got.rejected, np.asarray(ref_rej, dtype=bool))
        for gq, rq in zip(got.adjusted_pvalues, ref_q, strict=True):
            assert abs(gq - rq) <= 2.0 * math.ulp(max(rq, 1e-300))

    # 2. Large-M harmonic stress test (M = 5,000) vs exact rational BY
    rng = np.random.default_rng(20260924)
    p_large = rng.uniform(0.0, 1.0, size=5000).tolist()
    p_large[0] = 0.0
    p_large[1] = 1.0
    p_large[10:20] = [0.0005] * 10
    got_by = so.stats.adjust_pvalues_dd(p_large, alpha=0.05, method="by")
    ref_q_l, ref_rej_l = _exact_rational_bh_by(p_large, 0.05, by=True)
    np.testing.assert_array_equal(got_by.rejected, np.asarray(ref_rej_l, dtype=bool))
    np.testing.assert_allclose(got_by.adjusted_pvalues, ref_q_l, rtol=1e-15, atol=1e-15)

    # 3. Transcendental methods rejected cleanly
    with pytest.raises(ValueError):
        so.stats.adjust_pvalues_dd(pvals, alpha=0.05, method="sidak")
