"""Time dense-product workloads against an installed release build.

Run with --save-reference FILE.npz on the baseline and --compare-reference
FILE.npz on another build to report maximum absolute differences alongside
median microseconds per call. Choose a reference file outside the repository.
"""

import argparse
import gc
import statistics
import time
from operator import attrgetter, itemgetter
from pathlib import Path

import numpy as np

import statoxide as so


def workloads(state_sizes):
    rng = np.random.default_rng(709)
    n = 2000
    x = np.column_stack((np.ones(n), rng.normal(size=(n, 7))))
    y = x[:, 1] + rng.normal(size=n)
    bi = (y > 0.3).astype(float)
    g = np.repeat(np.arange(100), 20)
    xl = x[:, :3].copy()
    yl = y + rng.normal(size=100)[g]
    zl = np.ones((n, 1))
    coef = attrgetter("coefficients")
    yield "ols", 10, lambda: so.reg.fit_ols(x, y, vcov_kind="hc3"), coef
    yield (
        "logit",
        5,
        lambda: so.reg.fit_glm(x, bi, family="binomial", link="logit", compute_ame=False),
        coef,
    )
    yield (
        "reml",
        1,
        lambda: so.reg.fit_lmm(xl, yl, zl, g, reml=True),
        lambda r: np.append(r["beta"], r["sigma2"]),
    )

    z = rng.normal(size=(n, 3))
    d = (z[:, 0] + 0.4 * x[:, 1] + rng.normal(size=n))[:, None]
    yi = y + 2 * d[:, 0]
    yield (
        "iv",
        5,
        lambda: so.panel.fit_iv(
            yi, d, z, x, estimator="2sls", vcov="clustered", clusters=g, small_sample=True
        ),
        coef,
    )
    yield (
        "match",
        3,
        lambda: so.causal.fit_matching(y[:300], bi[:300], x[:300, 1:4], k=2),
        itemgetter("estimate"),
    )

    obs = rng.normal(size=(400, 1))
    for p in state_sizes:
        ident = np.eye(p)
        model = (obs, np.ones((1, p)), 0.7 * ident, ident, 0.2 * ident, np.ones((1, 1)))
        yield (
            f"filter{p}",
            5,
            lambda model=model: so.tsa.kalman_filter(*model, init="stationary"),
            itemgetter("filtered_states"),
        )
        yield (
            f"smooth{p}",
            3,
            lambda model=model: so.tsa.kalman_smoother(*model, init="stationary"),
            itemgetter("smoothed_states"),
        )

    v = rng.normal(size=(1500, 5))
    yield (
        "var",
        3,
        lambda: so.tsa.fit_var(v, lags=4, trend="c", irf_steps=12),
        attrgetter("coefs_ar"),
    )
    xp = rng.normal(size=(1000, 32))
    yield (
        "rpca",
        5,
        lambda: so.multivar.fit_randomized_pca(xp, 5, n_iter=2, seed=17),
        lambda r: np.abs(r["components"]),
    )
    times = rng.exponential(size=n)
    ev = (rng.uniform(size=n) < 0.7).astype(float)
    yield (
        "cox",
        3,
        lambda: so.survival.fit_cox_ph(times, ev, x[:, 1:], ties="efron", tol=1e-9),
        attrgetter("coef"),
    )


def median_us(count, run):
    gc.collect()
    samples = []
    for _ in range(9):
        start = time.perf_counter_ns()
        for _ in range(count):
            run()
        samples.append((time.perf_counter_ns() - start) / (count * 1e3))
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extended", action="store_true", help="also time Kalman models with 2, 3, 5 and 8 states"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save-reference", type=Path)
    mode.add_argument("--compare-reference", type=Path)
    args = parser.parse_args()
    save = args.save_reference
    if save and (
        save.suffix != ".npz" or save.resolve().is_relative_to(Path(__file__).resolve().parents[1])
    ):
        parser.error("choose a .npz file outside the repository")

    reference = {}
    if args.compare_reference:
        with np.load(args.compare_reference, allow_pickle=False) as archive:
            reference = dict(archive)
    outputs = {}
    state_sizes = (1, 2, 3, 4, 5, 8) if args.extended else (1, 4)
    for name, count, run, key in workloads(state_sizes):
        warmup = run()
        output = np.array(key(warmup), dtype=np.float64)
        if not np.isfinite(output).all():
            raise ValueError(f"{name} produced non-finite results")
        if save:
            outputs[name] = output
            continue
        diff = ""
        if args.compare_reference:
            ref = reference[name]
            if ref.shape != output.shape or not np.isfinite(ref).all():
                raise ValueError(f"invalid reference for {name}")
            diff = f" max_abs_diff={np.max(np.abs(output - ref)):.5g}"
        print(f"{name} {median_us(count, run):.3f} us{diff}", flush=True)
    if save:
        np.savez(save, **outputs)


if __name__ == "__main__":
    main()
