"""Live external oracle tests for `statoxide.tsa.cscv_overfitting_test` (GH #18b).

Validates exact parity (<= 1e-12) against an independent, unpruned direct
row-concatenation Python reference (zero shared Chan block statistics or
equilibration helpers) across `mean` and `studentized` metrics, exact and
subsampled modes, `RowMajor` (C-order) and `ColMajor` (F-order) layouts,
transformation invariances, odd/even-N symmetry, and explicit error contracts.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest

import statoxide as so

pytestmark = pytest.mark.oracle


def _quantile_type7(sorted_vals: list[float], p: float) -> float:
    c = len(sorted_vals)
    h = p * (c - 1)
    i = math.floor(h)
    g = h - i
    return sorted_vals[-1] if i >= c - 1 else (1.0 - g) * sorted_vals[i] + g * sorted_vals[i + 1]


def _cscv_direct_reference(
    scores: list[list[float]],
    n_blocks: int = 16,
    metric: str = "mean",
    ddof: int = 1,
    oos_threshold: float = 0.0,
) -> dict[str, Any]:
    """Independent direct row-concatenation textbook reference (no Chan/pruning)."""
    t_len, n_models = len(scores), len(scores[0])
    block_len, half = t_len // n_blocks, n_blocks // 2
    m_half = half * block_len

    def eval_half_direct(block_idxs: tuple[int, ...]) -> list[float]:
        rows = [scores[s * block_len + r] for s in block_idxs for r in range(block_len)]
        out: list[float] = []
        for n in range(n_models):
            col = [row[n] for row in rows]
            mu = math.fsum(col) / m_half
            if metric == "mean":
                out.append(mu)
            else:
                ss = math.fsum((v - mu) ** 2 for v in col)
                if ss <= 0.0:
                    raise ValueError(f"zero variance in column {n}")
                out.append(mu / math.sqrt(ss / (m_half - ddof)))
        return out

    all_b = set(range(n_blocks))
    logits: list[float] = []
    rel_ranks: list[float] = []
    is_win: list[float] = []
    oos_win: list[float] = []
    sel_models: list[int] = []
    p_acc = 0.0
    loss_cnt = 0

    for rest in itertools.combinations(range(1, n_blocks), half - 1):
        j_set = (0, *rest)
        j_bar = tuple(sorted(all_b - set(j_set)))
        r_j, r_jb = eval_half_direct(j_set), eval_half_direct(j_bar)
        for r_is, r_oos in ((r_j, r_jb), (r_jb, r_j)):
            n_star = max(range(n_models), key=lambda n: r_is[n])
            v_oos = r_oos[n_star]
            n_lt = sum(1 for v in r_oos if v < v_oos)
            n_eq = sum(1 for v in r_oos if v == v_oos)
            n_gt = sum(1 for v in r_oos if v > v_oos)
            u, v = 2 * n_lt + n_eq + 1, 2 * n_gt + n_eq + 1
            if u == v:
                lam = 0.0
                p_acc += 0.5
            elif u > v:
                lam = math.log(u / v)
            else:
                lam = -math.log(v / u)
                p_acc += 1.0
            loss_cnt += int(v_oos < oos_threshold)
            logits.append(lam)
            rel_ranks.append(u / (2.0 * (n_models + 1)))
            is_win.append(r_is[n_star])
            oos_win.append(v_oos)
            sel_models.append(n_star)

    c = len(logits)
    sl = sorted(logits)
    lm = math.fsum(logits) / c
    lsd = math.sqrt(math.fsum((z - lm) ** 2 for z in logits) / (c - 1))
    mx, my = math.fsum(is_win) / c, math.fsum(oos_win) / c
    dx, dy = [v - mx for v in is_win], [v - my for v in oos_win]
    max_x = max(abs(v) for v in is_win)
    noise_scale = max(1.0, max_x) if metric != "mean" else max_x
    if max(abs(d) for d in dx) <= 64.0 * 2.220446049250313e-16 * noise_scale:
        slope, intercept = 0.0, my
    else:
        slope = math.fsum(a * b for a, b in zip(dx, dy, strict=True)) / math.fsum(d * d for d in dx)
        intercept = my - slope * mx

    return {
        "p_overfit": p_acc / c,
        "logit_mean": lm,
        "logit_std": lsd,
        "logit_median": _quantile_type7(sl, 0.50),
        "logit_q05": _quantile_type7(sl, 0.05),
        "logit_q25": _quantile_type7(sl, 0.25),
        "logit_q75": _quantile_type7(sl, 0.75),
        "logit_q95": _quantile_type7(sl, 0.95),
        "degradation_slope": slope,
        "degradation_intercept": intercept,
        "prob_oos_below_threshold": loss_cnt / c,
        "logits": logits,
        "relative_ranks": rel_ranks,
        "selected_is_scores": is_win,
        "selected_oos_scores": oos_win,
        "selected_models": sel_models,
        "n_combinations": c,
    }


@pytest.mark.parametrize("n_blocks", [2, 4, 6, 8, 12])
@pytest.mark.parametrize(("metric", "ddof"), [("mean", 1), ("studentized", 0), ("studentized", 1)])
def test_cscv_exact_vs_direct_reference_both_layouts(n_blocks: int, metric: str, ddof: int) -> None:
    rng = np.random.default_rng(20260400 + n_blocks * 10 + ddof)
    t_len = n_blocks * 5
    n_models = 7
    scores_c = np.ascontiguousarray(rng.standard_normal((t_len, n_models)), dtype=np.float64)
    scores_f = np.asfortranarray(scores_c)
    tau = 0.05

    ref = _cscv_direct_reference(
        scores_c.tolist(),
        n_blocks=n_blocks,
        metric=metric,
        ddof=ddof,
        oos_threshold=tau,
    )

    res_c = so.tsa.cscv_overfitting_test(
        scores_c,
        n_blocks=n_blocks,
        metric=metric,
        ddof=ddof,
        oos_threshold=tau,
    )
    res_f = so.tsa.cscv_overfitting_test(
        scores_f,
        n_blocks=n_blocks,
        metric=metric,
        ddof=ddof,
        oos_threshold=tau,
    )

    # Exact RowMajor == ColMajor bitwise parity across all outputs.
    for key in (
        "p_overfit",
        "logit_mean",
        "logit_std",
        "logit_median",
        "logit_q05",
        "logit_q25",
        "logit_q75",
        "logit_q95",
        "degradation_slope",
        "degradation_intercept",
        "prob_oos_below_threshold",
        "n_combinations",
        "n_blocks",
        "block_len",
        "n_obs",
        "n_models",
        "subsampled",
        "oos_threshold",
    ):
        assert res_c[key] == res_f[key]
    for arr_key in (
        "logits",
        "relative_ranks",
        "selected_is_scores",
        "selected_oos_scores",
        "selected_models",
    ):
        np.testing.assert_array_equal(res_c[arr_key], res_f[arr_key])

    # Independent direct reference parity.
    assert res_c["subsampled"] is False
    assert res_c["n_combinations"] == ref["n_combinations"]
    assert res_c["n_blocks"] == n_blocks
    assert res_c["block_len"] == t_len // n_blocks
    assert res_c["n_obs"] == t_len
    assert res_c["n_models"] == n_models
    assert res_c["oos_threshold"] == tau
    assert res_c["p_overfit"] == ref["p_overfit"]
    assert res_c["prob_oos_below_threshold"] == ref["prob_oos_below_threshold"]
    np.testing.assert_array_equal(
        res_c["selected_models"], np.array(ref["selected_models"], dtype=np.int64)
    )

    for scalar_key in (
        "logit_mean",
        "logit_std",
        "logit_median",
        "logit_q05",
        "logit_q25",
        "logit_q75",
        "logit_q95",
        "degradation_slope",
        "degradation_intercept",
    ):
        assert abs(res_c[scalar_key] - ref[scalar_key]) <= 1e-12, f"{scalar_key} mismatch"

    for arr_key in ("logits", "relative_ranks", "selected_is_scores", "selected_oos_scores"):
        np.testing.assert_allclose(res_c[arr_key], np.array(ref[arr_key]), rtol=0.0, atol=1e-12)


def test_cscv_subsampled_even_odd_determinism_and_large_s() -> None:
    rng = np.random.default_rng(20260419)
    scores_c = np.ascontiguousarray(rng.standard_normal((160, 8)), dtype=np.float64)
    scores_f = np.asfortranarray(scores_c)

    exact = so.tsa.cscv_overfitting_test(scores_c, n_blocks=16, metric="studentized")
    assert exact["n_combinations"] == 12_870
    assert exact["subsampled"] is False

    for max_comb in (1000, 501):
        sub_c = so.tsa.cscv_overfitting_test(
            scores_c,
            n_blocks=16,
            metric="studentized",
            max_combinations=max_comb,
            seed=2026,
        )
        sub_f = so.tsa.cscv_overfitting_test(
            scores_f,
            n_blocks=16,
            metric="studentized",
            max_combinations=max_comb,
            seed=2026,
        )
        assert sub_c["subsampled"] is True
        assert sub_c["n_combinations"] == max_comb
        assert len(sub_c["logits"]) == max_comb
        assert sub_c["p_overfit"] == sub_f["p_overfit"]
        np.testing.assert_array_equal(sub_c["logits"], sub_f["logits"])
        assert abs(sub_c["p_overfit"] - exact["p_overfit"]) <= 0.05

    # S > 66 partial Fisher-Yates subsampling branch.
    scores_big = np.ascontiguousarray(rng.standard_normal((140, 4)), dtype=np.float64)
    sub_big = so.tsa.cscv_overfitting_test(
        scores_big, n_blocks=70, metric="mean", max_combinations=101, seed=99
    )
    assert sub_big["subsampled"] is True
    assert sub_big["n_combinations"] == 101
    assert len(sub_big["logits"]) == 101
    assert math.isfinite(sub_big["p_overfit"])


def test_cscv_scale_shift_permutation_and_symmetry_invariances() -> None:
    rng = np.random.default_rng(20260420)
    scores = np.ascontiguousarray(rng.standard_normal((96, 6)), dtype=np.float64)

    # Dyadic scale invariance across extreme exponents (2^-1000, 2^+950) under studentized.
    base_stud = so.tsa.cscv_overfitting_test(scores, n_blocks=8, metric="studentized")
    for scale in (math.ldexp(1.0, -1000), math.ldexp(1.0, 950)):
        res_s = so.tsa.cscv_overfitting_test(scores * scale, n_blocks=8, metric="studentized")
        assert res_s["p_overfit"] == base_stud["p_overfit"]
        np.testing.assert_array_equal(res_s["logits"], base_stud["logits"])
        assert res_s["degradation_slope"] == base_stud["degradation_slope"]

    # Common affine shift (+1e10) under mean (quantized to 2^-15 so 2.5 * x + 1e10 is
    # lossless in IEEE-754 f64 where ULP at 1e10 is 2^-19).
    scores_exact = np.round(scores * 32768.0) / 32768.0
    base_mean = so.tsa.cscv_overfitting_test(
        scores_exact, n_blocks=8, metric="mean", oos_threshold=0.0625
    )
    alpha, beta = 2.5, 1.0e10
    res_shift = so.tsa.cscv_overfitting_test(
        alpha * scores_exact + beta,
        n_blocks=8,
        metric="mean",
        oos_threshold=alpha * 0.0625 + beta,
    )
    assert res_shift["p_overfit"] == base_mean["p_overfit"]
    assert res_shift["prob_oos_below_threshold"] == base_mean["prob_oos_below_threshold"]
    np.testing.assert_allclose(res_shift["logits"], base_mean["logits"], rtol=0.0, atol=1e-12)
    assert abs(res_shift["degradation_slope"] - base_mean["degradation_slope"]) <= 1e-12

    # Column permutation invariance.
    perm = np.array([3, 5, 0, 4, 1, 2])
    inv_perm = np.argsort(perm)
    res_perm = so.tsa.cscv_overfitting_test(scores[:, perm], n_blocks=8, metric="studentized")
    assert abs(res_perm["p_overfit"] - base_stud["p_overfit"]) <= 1e-14
    np.testing.assert_allclose(res_perm["logits"], base_stud["logits"], rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(
        res_perm["selected_models"], inv_perm[base_stud["selected_models"]]
    )

    # Time-reversal invariance on sorted logits and scalar summaries.
    res_rev = so.tsa.cscv_overfitting_test(scores[::-1, :].copy(), n_blocks=8, metric="studentized")
    assert abs(res_rev["p_overfit"] - base_stud["p_overfit"]) <= 1e-12
    assert abs(res_rev["logit_mean"] - base_stud["logit_mean"]) <= 1e-12
    np.testing.assert_allclose(
        np.sort(res_rev["logits"]), np.sort(base_stud["logits"]), rtol=0.0, atol=1e-12
    )

    # Odd-N identical columns -> exact p_overfit == 0.5, logits == 0.0.
    ident = np.tile(np.arange(24, dtype=np.float64)[:, None], (1, 5))
    res_ident = so.tsa.cscv_overfitting_test(ident, n_blocks=6, metric="mean")
    assert res_ident["p_overfit"] == 0.5
    np.testing.assert_array_equal(res_ident["logits"], np.zeros(res_ident["n_combinations"]))

    # Non-contiguous strided 2D NumPy view (Array2F64::Owned fallback) matches contiguous bitwise.
    padded = np.full((2 * scores.shape[0] + 1, 2 * scores.shape[1] + 2), -999.0, dtype=np.float64)
    padded[: 2 * scores.shape[0] : 2, 1 : 2 * scores.shape[1] + 1 : 2] = scores
    strided_view = padded[: 2 * scores.shape[0] : 2, 1 : 2 * scores.shape[1] + 1 : 2]
    assert not strided_view.flags["C_CONTIGUOUS"]
    assert not strided_view.flags["F_CONTIGUOUS"]
    for metric_name, ref_res in (
        ("mean", so.tsa.cscv_overfitting_test(scores, n_blocks=8, metric="mean")),
        ("studentized", base_stud),
    ):
        res_view = so.tsa.cscv_overfitting_test(strided_view, n_blocks=8, metric=metric_name)
        assert res_view["p_overfit"] == ref_res["p_overfit"]
        assert res_view["degradation_slope"] == ref_res["degradation_slope"]
        np.testing.assert_array_equal(res_view["logits"], ref_res["logits"])


def test_cscv_mean_extreme_scales_subnormals_and_near_max_overflow() -> None:
    # Anti-persistent trap at small/subnormal scales must preserve degradation_slope == -1.0.
    signs = np.where(np.arange(32) < 16, 1.0, -1.0)[:, None]
    base_trap = np.ascontiguousarray(signs * np.arange(1, 33, dtype=np.float64)[None, :])
    for alpha in (1e-20, 1e-140, math.ldexp(1.0, -1000), math.ldexp(1.0, -1060)):
        res_trap = so.tsa.cscv_overfitting_test(base_trap * alpha, n_blocks=2, metric="mean")
        assert res_trap["p_overfit"] == 1.0
        assert abs(res_trap["degradation_slope"] - (-1.0)) <= 1e-12

    # Dyadic scale invariance across 2^-1000, deep subnormal 2^-1060, and 2^+950 under mean.
    rng = np.random.default_rng(20260422)
    raw = np.round(rng.standard_normal((64, 6)) * 16.0) / 16.0
    base = so.tsa.cscv_overfitting_test(raw, n_blocks=8, metric="mean")
    for exp in (-1000, -1060, 950):
        scaled = raw * math.ldexp(1.0, exp)
        res_s = so.tsa.cscv_overfitting_test(scaled, n_blocks=8, metric="mean")
        assert res_s["p_overfit"] == base["p_overfit"]
        assert abs(res_s["logit_mean"] - base["logit_mean"]) <= 1e-12
        assert abs(res_s["degradation_slope"] - base["degradation_slope"]) <= 1e-12
        assert math.isfinite(res_s["degradation_intercept"])

    # Near-f64::MAX block sum [1.2e308, 1.2e308, -1.2e308, -1.2e308] must not overflow.
    huge = np.array(
        [[1.0, 1.2e308], [2.0, 1.2e308], [3.0, -1.2e308], [4.0, -1.2e308]],
        dtype=np.float64,
    )
    res_huge = so.tsa.cscv_overfitting_test(huge, n_blocks=4, metric="mean", oos_threshold=0.0)
    assert res_huge["n_combinations"] == 6
    assert abs(res_huge["p_overfit"] - (1.0 / 3.0)) <= 1e-15
    assert abs(res_huge["prob_oos_below_threshold"] - (1.0 / 6.0)) <= 1e-15
    assert math.isfinite(res_huge["degradation_slope"])
    assert math.isfinite(res_huge["degradation_intercept"])
    assert np.all(np.isfinite(res_huge["selected_is_scores"]))
    assert np.all(np.isfinite(res_huge["selected_oos_scores"]))


def test_cscv_error_and_boundary_contracts() -> None:
    rng = np.random.default_rng(20260421)
    good = np.ascontiguousarray(rng.standard_normal((16, 3)), dtype=np.float64)

    # Non-finite matrix entry.
    for bad_val in (np.nan, np.inf, -np.inf):
        bad = good.copy()
        bad[3, 1] = bad_val
        with pytest.raises(so.StatOxideError):
            so.tsa.cscv_overfitting_test(bad, n_blocks=4)

    # Non-finite oos_threshold.
    for bad_tau in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(so.StatOxideError):
            so.tsa.cscv_overfitting_test(good, n_blocks=4, oos_threshold=bad_tau)

    # Fewer than 2 candidate models.
    with pytest.raises(so.StatOxideError):
        so.tsa.cscv_overfitting_test(good[:, :1], n_blocks=4)

    # Invalid block counts (0, 1, odd).
    for bad_s in (0, 1, 3, 5):
        with pytest.raises(so.StatOxideError):
            so.tsa.cscv_overfitting_test(good, n_blocks=bad_s)

    # Insufficient observations & non-divisible row count.
    with pytest.raises(so.StatOxideError):
        so.tsa.cscv_overfitting_test(good[:4], n_blocks=6)
    with pytest.raises(so.StatOxideError):
        so.tsa.cscv_overfitting_test(good[:14], n_blocks=4)

    # Invalid max_combinations & unbounded S >= 24.
    for bad_m in (0, 1, 10_000_001):
        with pytest.raises(so.StatOxideError):
            so.tsa.cscv_overfitting_test(good, n_blocks=4, max_combinations=bad_m)
    big = np.ascontiguousarray(rng.standard_normal((48, 2)), dtype=np.float64)
    with pytest.raises(so.StatOxideError):
        so.tsa.cscv_overfitting_test(big, n_blocks=24, max_combinations=None)

    # Global and half-split zero variance under studentized.
    const_col = good.copy()
    const_col[:, 0] = 2.5
    with pytest.raises(so.StatOxideError):
        so.tsa.cscv_overfitting_test(const_col, n_blocks=4, metric="studentized")

    half_const = good.copy()
    half_const[:8, 0] = 0.0
    half_const[8:, 0] = 1.0
    with pytest.raises(so.StatOxideError):
        so.tsa.cscv_overfitting_test(half_const, n_blocks=4, metric="studentized")

    # Unknown metric name -> ValueError.
    with pytest.raises(ValueError, match="invalid CSCV metric"):
        so.tsa.cscv_overfitting_test(good, n_blocks=4, metric="unknown_metric")
