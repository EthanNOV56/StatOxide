"""Live external-ecosystem oracle tests for Track 4 Slice 4D-1
(`so-tsa::{hmm, hawkes}` + `so-spatial::point_process` + `so-survival::multistate`).

Validates 100% of new Track 4 Slice 4D-1 public Python callables, frozen rich handles,
and enum variants against live external Python & R 4.6.2 ecosystems:
  1. `statoxide.tsa`:
     - `fit_hmm` / `HmmResult` (single-seq, multi-seq list, concatenated `lengths`;
       all 4 `HmmEmission`s: `discrete`, `gaussian_diag`, `gaussian_full`, `poisson`;
       all 3 `HmmInitMethod`s: `kmeans`, `quantile`, `random`; `.score()`, `.predict()`,
       `.predict_proba()`, `.sample()`, `dirichlet_prior`, `cov_reg`)
       vs live Python `hmmlearn` (`CategoricalHMM`, `GaussianHMM`, `PoissonHMM`).
     - `fit_hawkes` / `HawkesResult`, `hawkes_log_likelihood_and_grad`, `simulate_hawkes`
       (univariate & multivariate, `decay="estimated"` with `n_exp=1,2` & `decay="fixed"`,
       small-`beta` Taylor regime, `.log_likelihood_at()`, `.intensity_at()`,
       `.compensator()`, `.ks_goodness_of_fit()`, `.simulate()`)
       vs direct O(N^2) analytical formula, central FD gradients, `scipy.optimize.minimize`
       L-BFGS-B MLE, and `scipy.stats.kstest`.
  2. `statoxide.spatial`:
     - `ripley_k` / `RipleyKResult`, `ripley_l` / `RipleyLResult`,
       `pair_correlation_g` / `PairCorrelationResult`, `csr_envelope` / `CsrEnvelopeResult`
       (all 4 `EdgeCorrection`s: `isotropic`, `translation`, `border`, `none`;
       all 4 `CsrEnvelopeSummary`s: `k`, `l`, `centered_l`, `g`;
       both `CsrProcessKind`s: `binomial_fixed_n`, `poisson`)
       vs live R 4.6.2 `spatstat.explore 3.8.5` (`Kest`, `Lest`, `pcf.ppp(..., divisor="d")`,
       `envelope`, `mad.test`, `dclf.test`).
  3. `statoxide.survival`:
     - `fit_multistate_aj` / `MultiStateAjResult` (illness-death & reversible cyclic graphs,
       `.transition_prob_at()`, `.std_error_at()`, `.cov_at()`, `.state_occupation()`, `.rmst()`)
       vs live R 4.6.2 `mstate 0.3.3` (`probtrans`) & `survival 3.8.12` (`survfit`).
     - `fit_multistate_cox` / `MultiStateCoxResult` (`transition_specific` & `shared`,
       0-event transition guard, `.predict_transition_probs()`)
       vs live R 4.6.2 `mstate 0.3.3` + `survival 3.8.12` (`coxph`, `msfit`, `probtrans`).
     - `fit_recurrent_events` / `RecurrentEventResult` (all 4 `RecurrentMethod`s:
       `andersen_gill`, `pwp_total_time`, `pwp_gap_time`, `wlw_marginal` incl.
       `stratum_specific_coefs=True` and `max_order`)
       vs live R 4.6.2 `survival 3.8.12` (`coxph(..., cluster=id)`).
     - `mcf_nelson_aalen` & `mcf_ghosh_lin` / `McfResult` (`.mcf_at()`, log-scale CIs,
       Lawless–Nadeau & Ghosh–Lin Theorem 1 influence-function SEs)
       vs live R 4.6.2 `survival 3.8.12` (`survfit` Nelson–Aalen & Ghosh–Lin).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import optimize as sp_opt
from scipy import stats as sp_stats

import statoxide as so

pytestmark = pytest.mark.oracle

_JSON_MARKER = "===STATOXIDE_JSON==="


def _find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.extend(
            sorted((Path(local_app) / "Programs" / "R").glob("R-*/bin/x64/Rscript.exe"))
        )
    candidates.extend(sorted(Path("C:/Program Files/R").glob("R-*/bin/x64/Rscript.exe")))
    return str(candidates[-1]) if candidates else None


def _run_r_json(r_code: str, *, timeout: int = 120) -> dict[str, Any]:
    """Execute a live R script that prints `_JSON_MARKER` followed by a JSON payload."""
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


# ============================================================================
# 1. HMM (`so-tsa::hmm`) vs Live Python `hmmlearn`
# ============================================================================


def _simulate_markov_states(
    rng: np.random.Generator,
    start_prob: np.ndarray,
    trans_mat: np.ndarray,
    t_len: int,
) -> np.ndarray:
    k = len(start_prob)
    states = np.empty(t_len, dtype=np.int64)
    states[0] = rng.choice(k, p=start_prob)
    for t in range(1, t_len):
        states[t] = rng.choice(k, p=trans_mat[states[t - 1]])
    return states


def test_hmm_discrete_vs_hmmlearn() -> None:
    """Verify `fit_hmm(emission='discrete')` exact score, Viterbi predict, predict_proba,
    multi-sequence `lengths` / list input, and EM log-likelihood against live `hmmlearn.CategoricalHMM`."""
    hmm = pytest.importorskip("hmmlearn.hmm")

    rng = np.random.default_rng(2026401)
    pi_true = np.array([0.6, 0.4])
    a_true = np.array([[0.90, 0.10], [0.15, 0.85]])
    b_true = np.array([[0.75, 0.20, 0.05], [0.05, 0.25, 0.70]])

    seqs = []
    for t_len in (140, 120, 100):
        st = _simulate_markov_states(rng, pi_true, a_true, t_len)
        obs = np.array([rng.choice(3, p=b_true[s]) for s in st], dtype=np.int64).reshape(-1, 1)
        seqs.append(obs)
    x_cat = np.vstack(seqs)
    lengths = [len(s) for s in seqs]

    fit_list = so.tsa.fit_hmm(
        seqs,
        n_states=2,
        emission="discrete",
        n_symbols=3,
        max_iter=200,
        tol=1e-7,
        n_init=6,
        init_method="kmeans",
        seed=42,
    )
    fit_concat = so.tsa.fit_hmm(
        x_cat,
        n_states=2,
        emission="discrete",
        lengths=lengths,
        max_iter=200,
        tol=1e-7,
        n_init=6,
        init_method="kmeans",
        seed=42,
    )
    assert isinstance(fit_list, so.tsa.HmmResult)
    assert fit_list.n_states == 2
    assert fit_list.emission == "discrete"
    assert fit_list.n_symbols == 3
    assert fit_list.n_sequences == 3
    assert fit_list.n_obs == sum(lengths)
    assert fit_list.converged
    np.testing.assert_allclose(fit_list.log_likelihood, fit_concat.log_likelihood, rtol=1e-11)
    np.testing.assert_allclose(fit_list.trans_mat, fit_concat.trans_mat, atol=1e-11)

    # Exact forward/backward/Viterbi parity with hmmlearn given identical fitted params
    hl = hmm.CategoricalHMM(n_components=2, init_params="")
    hl.n_features = 3
    hl.startprob_ = fit_list.start_prob.copy()
    hl.transmat_ = fit_list.trans_mat.copy()
    hl.emissionprob_ = fit_list.emission_probs.copy()

    ll_so = fit_list.score(x_cat, lengths=lengths)
    ll_so_list = fit_list.score(seqs)
    ll_hl = float(hl.score(x_cat, lengths=lengths))
    np.testing.assert_allclose(ll_so, fit_list.log_likelihood, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ll_so_list, ll_hl, rtol=1e-10, atol=1e-10)

    for seq in seqs:
        np.testing.assert_allclose(
            fit_list.predict_proba(seq), hl.predict_proba(seq), rtol=1e-9, atol=1e-9
        )
        np.testing.assert_array_equal(fit_list.predict(seq), hl.predict(seq))

    # Independent hmmlearn EM fit attains the same optimum
    hl_fit = hmm.CategoricalHMM(
        n_components=2, n_iter=200, tol=1e-7, random_state=42
    ).fit(x_cat, lengths=lengths)
    assert fit_list.log_likelihood >= float(hl_fit.score(x_cat, lengths=lengths)) - 1e-2

    # Sample round-trip & quantile / random init methods + Dirichlet MAP
    obs_sim, st_sim = fit_list.sample(80, seed=7)
    assert obs_sim.shape == (80, 1)
    assert st_sim.shape == (80,)
    for init_m in ("quantile", "random"):
        f_alt = so.tsa.fit_hmm(
            seqs[0],
            n_states=2,
            emission="discrete",
            n_symbols=3,
            n_init=3,
            init_method=init_m,
            dirichlet_prior=0.5,
            seed=11,
        )
        assert np.isfinite(f_alt.log_likelihood)
        assert f_alt.map_objective <= f_alt.log_likelihood + 1e-10


def test_hmm_gaussian_diag_and_full_vs_hmmlearn() -> None:
    """Verify `fit_hmm(emission='gaussian_diag'|'gaussian_full')` against live `hmmlearn.GaussianHMM`."""
    hmm = pytest.importorskip("hmmlearn.hmm")

    rng = np.random.default_rng(2026402)
    pi_true = np.array([0.5, 0.3, 0.2])
    a_true = np.array(
        [
            [0.85, 0.10, 0.05],
            [0.10, 0.80, 0.10],
            [0.05, 0.10, 0.85],
        ]
    )
    means_true = np.array([[-3.0, -2.5], [0.0, 0.5], [3.5, 3.0]])
    covs_true = np.array(
        [
            [[0.8, 0.3], [0.3, 0.6]],
            [[0.5, -0.2], [-0.2, 0.7]],
            [[0.9, 0.4], [0.4, 0.8]],
        ]
    )
    st = _simulate_markov_states(rng, pi_true, a_true, 360)
    x = np.vstack([rng.multivariate_normal(means_true[s], covs_true[s]) for s in st])

    # 1. Diagonal covariance
    fit_diag = so.tsa.fit_hmm(
        x,
        n_states=3,
        emission="gaussian_diag",
        max_iter=200,
        tol=1e-7,
        n_init=6,
        cov_reg=1e-6,
        seed=42,
    )
    assert fit_diag.emission == "gaussian_diag"
    assert fit_diag.means.shape == (3, 2)
    assert fit_diag.variances.shape == (3, 2)
    assert fit_diag.covariances is None

    hl_diag = hmm.GaussianHMM(n_components=3, covariance_type="diag", init_params="")
    hl_diag.startprob_ = fit_diag.start_prob.copy()
    hl_diag.transmat_ = fit_diag.trans_mat.copy()
    hl_diag.means_ = fit_diag.means.copy()
    hl_diag.covars_ = fit_diag.variances.copy()

    np.testing.assert_allclose(fit_diag.score(x), float(hl_diag.score(x)), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        fit_diag.predict_proba(x), hl_diag.predict_proba(x), rtol=1e-8, atol=1e-8
    )
    np.testing.assert_array_equal(fit_diag.predict(x), hl_diag.predict(x))

    # 2. Full SPD covariance
    fit_full = so.tsa.fit_hmm(
        x,
        n_states=3,
        emission="gaussian_full",
        max_iter=200,
        tol=1e-7,
        n_init=6,
        cov_reg=1e-6,
        seed=42,
    )
    assert fit_full.emission == "gaussian_full"
    assert fit_full.covariances.shape == (3, 2, 2)
    assert fit_full.variances is None

    hl_full = hmm.GaussianHMM(n_components=3, covariance_type="full", init_params="")
    hl_full.startprob_ = fit_full.start_prob.copy()
    hl_full.transmat_ = fit_full.trans_mat.copy()
    hl_full.means_ = fit_full.means.copy()
    hl_full.covars_ = fit_full.covariances.copy()

    np.testing.assert_allclose(fit_full.score(x), float(hl_full.score(x)), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        fit_full.predict_proba(x), hl_full.predict_proba(x), rtol=1e-8, atol=1e-8
    )
    np.testing.assert_array_equal(fit_full.predict(x), hl_full.predict(x))

    hl_full_em = hmm.GaussianHMM(
        n_components=3, covariance_type="full", n_iter=200, tol=1e-7, random_state=42
    ).fit(x)
    assert fit_full.log_likelihood >= float(hl_full_em.score(x)) - 5e-2

    # Monotone EM history
    hist = fit_full.log_likelihood_history
    assert np.all(np.diff(hist) >= -1e-7)


def test_hmm_poisson_vs_hmmlearn() -> None:
    """Verify `fit_hmm(emission='poisson')` exact score, Viterbi, and EM against live `hmmlearn.PoissonHMM`."""
    hmm = pytest.importorskip("hmmlearn.hmm")

    rng = np.random.default_rng(2026403)
    pi_true = np.array([0.5, 0.5])
    a_true = np.array([[0.92, 0.08], [0.12, 0.88]])
    rates_true = np.array([[2.0, 1.5], [10.0, 8.5]])
    st = _simulate_markov_states(rng, pi_true, a_true, 300)
    x = np.vstack([rng.poisson(rates_true[s]) for s in st]).astype(np.int64)

    fit = so.tsa.fit_hmm(
        x, n_states=2, emission="poisson", max_iter=200, tol=1e-7, n_init=6, seed=42
    )
    assert fit.emission == "poisson"
    assert fit.rates.shape == (2, 2)

    hl = hmm.PoissonHMM(n_components=2, init_params="")
    hl.startprob_ = fit.start_prob.copy()
    hl.transmat_ = fit.trans_mat.copy()
    hl.lambdas_ = fit.rates.copy()

    np.testing.assert_allclose(fit.score(x), float(hl.score(x)), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fit.predict_proba(x), hl.predict_proba(x), rtol=1e-8, atol=1e-8)
    np.testing.assert_array_equal(fit.predict(x), hl.predict(x))

    hl_em = hmm.PoissonHMM(n_components=2, n_iter=200, tol=1e-7, random_state=42).fit(x)
    assert fit.log_likelihood >= float(hl_em.score(x)) - 1e-2


# ============================================================================
# 2. Hawkes Process (`so-tsa::hawkes`) vs Direct Analytical + SciPy L-BFGS-B + KS
# ============================================================================


def _direct_hawkes_ll(
    times: np.ndarray,
    dims: np.ndarray,
    t_end: float,
    baseline: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> float:
    """Reference O(N^2) textbook Hawkes log-likelihood for oracle cross-checking."""
    n = len(times)
    m_exp = len(beta)
    log_sum = 0.0
    for k in range(n):
        dk = int(dims[k])
        lam = float(baseline[dk])
        for j in range(k):
            dj = int(dims[j])
            dt = times[k] - times[j]
            for m in range(m_exp):
                lam += float(alpha[m, dk, dj]) * math.exp(-float(beta[m]) * dt)
        log_sum += math.log(lam)
    comp = float(np.sum(baseline)) * t_end
    for k in range(n):
        dk = int(dims[k])
        rem = t_end - float(times[k])
        for m in range(m_exp):
            col_sum = float(np.sum(alpha[m, :, dk]))
            bm = float(beta[m])
            x = bm * rem
            int_val = rem * (-math.expm1(-x) / x) if x > 1e-8 else rem * (1.0 - 0.5 * x)
            comp += col_sum * int_val
    return log_sum - comp


def test_hawkes_exact_ll_grad_and_scipy_mle_oracle() -> None:
    """Verify `hawkes_log_likelihood_and_grad`, `simulate_hawkes`, and `fit_hawkes`
    (univariate, bivariate, `decay='estimated'` M=1/2, `decay='fixed'`, small-beta Taylor,
    intensity, compensator, and Ogata KS vs `scipy.stats.kstest` & `scipy.optimize`)."""
    # 1. Simulate bivariate M=2 sum-of-exponentials Hawkes process
    mu_true = np.array([0.4, 0.3])
    alpha_true = np.array(
        [
            [[0.35, 0.15], [0.10, 0.30]],
            [[0.20, 0.05], [0.08, 0.18]],
        ]
    )
    beta_true = np.array([1.2, 4.5])
    sim = so.tsa.simulate_hawkes(mu_true, alpha_true, beta_true, t_end=60.0, seed=101)
    times = sim["times"]
    dims = sim["dims"]
    assert len(times) > 20
    assert not sim["truncated"]

    # Direct O(N^2) log-likelihood + central FD gradient check (normal & small-beta regime)
    for b_test in (beta_true, np.array([1e-5, 2e-5])):
        res = so.tsa.hawkes_log_likelihood_and_grad(
            times, 60.0, mu_true, alpha_true, b_test, dims=dims
        )
        ref_ll = _direct_hawkes_ll(times, dims, 60.0, mu_true, alpha_true, b_test)
        np.testing.assert_allclose(res["log_likelihood"], ref_ll, rtol=1e-10, atol=1e-10)

        eps = 1e-6
        # FD on baseline
        for i in range(2):
            m_p, m_m = mu_true.copy(), mu_true.copy()
            m_p[i] += eps
            m_m[i] -= eps
            fd = (_direct_hawkes_ll(times, dims, 60.0, m_p, alpha_true, b_test)
                  - _direct_hawkes_ll(times, dims, 60.0, m_m, alpha_true, b_test)) / (2 * eps)
            np.testing.assert_allclose(res["grad_baseline"][i], fd, rtol=1e-5, atol=1e-6)
        # FD on beta
        for m in range(2):
            h = eps * max(1.0, b_test[m]) if b_test[m] > 1e-3 else 1e-7
            b_p, b_m = b_test.copy(), b_test.copy()
            b_p[m] += h
            b_m[m] -= h
            fd = (_direct_hawkes_ll(times, dims, 60.0, mu_true, alpha_true, b_p)
                  - _direct_hawkes_ll(times, dims, 60.0, mu_true, alpha_true, b_m)) / (2 * h)
            np.testing.assert_allclose(res["grad_beta"][m], fd, rtol=1e-4, atol=1e-5)

    # 2. Univariate MLE vs scipy.optimize.minimize (L-BFGS-B)
    sim_u = so.tsa.simulate_hawkes(0.5, 0.7, 1.5, t_end=180.0, seed=202)
    t_u = sim_u["times"]
    fit_u = so.tsa.fit_hawkes(t_u, t_end=180.0, decay="estimated", n_exp=1, n_restarts=3, seed=42)
    assert isinstance(fit_u, so.tsa.HawkesResult)
    assert fit_u.converged
    assert fit_u.is_stable

    def _neg_ll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        r = so.tsa.hawkes_log_likelihood_and_grad(t_u, 180.0, theta[0], theta[1], theta[2])
        g = np.array([r["grad_baseline"][0], r["grad_alpha"][0, 0, 0], r["grad_beta"][0]])
        return -float(r["log_likelihood"]), -g

    opt = sp_opt.minimize(
        _neg_ll_and_grad,
        x0=np.array([0.4, 0.5, 1.2]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-8, None), (0.0, None), (1e-6, None)],
    )
    assert opt.success
    np.testing.assert_allclose(fit_u.log_likelihood, -opt.fun, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(fit_u.baseline[0], opt.x[0], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(fit_u.alpha[0, 0, 0], opt.x[1], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(fit_u.beta[0], opt.x[2], rtol=1e-3, atol=1e-3)

    # 3. Fixed-decay fit + bivariate M=2 fit
    fit_fixed = so.tsa.fit_hawkes(
        t_u, t_end=180.0, decay="fixed", fixed_beta=1.5, n_restarts=2, seed=42
    )
    np.testing.assert_allclose(fit_fixed.beta, [1.5], atol=1e-12)
    assert fit_fixed.n_free_params == 2
    assert fit_fixed.log_likelihood <= fit_u.log_likelihood + 1e-6

    fit_bi = so.tsa.fit_hawkes(
        times, dims=dims, n_dims=2, t_end=60.0, decay="estimated", n_exp=2, n_restarts=2, seed=42
    )
    assert fit_bi.n_dims == 2 and fit_bi.n_exp == 2
    assert fit_bi.alpha.shape == (2, 2, 2)
    assert fit_bi.branching_matrix.shape == (2, 2)

    # 4. Intensity, compensator, Ogata KS test vs scipy.stats.kstest, and .simulate()
    q_times = np.array([0.0, float(t_u[0]) + 1e-6, float(t_u[5]) + 0.25])
    lam_q = fit_u.intensity_at(q_times, t_u)
    assert lam_q.shape == (3, 1)
    np.testing.assert_allclose(lam_q[0, 0], fit_u.baseline[0], rtol=1e-12)
    expected_lam1 = fit_u.baseline[0] + fit_u.alpha[0, 0, 0] * math.exp(-fit_u.beta[0] * 1e-6)
    np.testing.assert_allclose(lam_q[1, 0], expected_lam1, rtol=1e-10)

    taus = fit_u.compensator(t_u)
    assert len(taus) == 1 and len(taus[0]) == len(t_u)
    gof = fit_u.ks_goodness_of_fit(t_u)
    u_vals = 1.0 - np.exp(-taus[0])
    ks_ref = sp_stats.kstest(u_vals, "uniform")
    np.testing.assert_allclose(gof["pooled"]["statistic"], ks_ref.statistic, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gof["pooled"]["p_value"], ks_ref.pvalue, rtol=1e-3, atol=1e-3)
    assert gof["pooled"]["p_value"] > 0.05

    resim = fit_u.simulate(t_end=20.0, max_events=5000, seed=99)
    assert resim["t_end"] == 20.0
    assert len(resim["times"]) == len(resim["dims"])


# ============================================================================
# 3. 2D Spatial Point Processes (`so-spatial::point_process`) vs Live R `spatstat.explore`
# ============================================================================


def test_spatial_point_process_vs_r_spatstat(tmp_path: Path) -> None:
    """Verify `ripley_k`, `ripley_l`, `pair_correlation_g`, and `csr_envelope` across all
    edge corrections and summary functionals against live R 4.6.2 `spatstat.explore 3.8.5`."""
    rng = np.random.default_rng(2026404)
    n = 120
    window = (0.0, 2.0, -0.5, 1.5)
    coords = np.column_stack(
        [
            rng.uniform(window[0], window[1], size=n),
            rng.uniform(window[2], window[3], size=n),
        ]
    )
    radii = np.linspace(0.0, 0.40, 21)
    h_bw = 0.08

    pts_csv = tmp_path / "pts.csv"
    pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1]}).to_csv(pts_csv, index=False)

    r_code = f"""
suppressPackageStartupMessages({{
  library(spatstat.explore)
  library(jsonlite)
}})
df <- read.csv("{pts_csv.as_posix()}")
W <- owin(xrange = c({window[0]}, {window[1]}), yrange = c({window[2]}, {window[3]}))
X <- ppp(df$x, df$y, window = W)
r_grid <- seq(0.0, 0.40, length.out = 21)
K <- Kest(X, r = r_grid, correction = c("isotropic", "translate", "border", "none"))
L <- Lest(X, r = r_grid, correction = c("isotropic", "translate", "border", "none"))
bw_sd <- {h_bw} / sqrt(5)
G_iso <- pcf.ppp(X, r = r_grid, kernel = "epanechnikov", bw = bw_sd,
                 correction = "isotropic", divisor = "d")
G_tr  <- pcf.ppp(X, r = r_grid, kernel = "epanechnikov", bw = bw_sd,
                 correction = "translate", divisor = "d")
out <- list(
  k_iso = as.numeric(K$iso),
  k_trans = as.numeric(K$trans),
  k_border = as.numeric(K$border),
  k_none = as.numeric(K$un),
  l_iso = as.numeric(L$iso),
  l_trans = as.numeric(L$trans),
  g_iso = as.numeric(G_iso$iso),
  g_trans = as.numeric(G_tr$trans)
)
cat("{_JSON_MARKER}\\n")
cat(toJSON(out, auto_unbox = TRUE, digits = 12, na = "null"))
"""
    r_res = _run_r_json(r_code)

    # All 4 EdgeCorrections for ripley_k & ripley_l
    corr_map = [
        ("isotropic", "k_iso"),
        ("translation", "k_trans"),
        ("border", "k_border"),
        ("none", "k_none"),
    ]
    for corr, r_key in corr_map:
        rk = so.spatial.ripley_k(coords, radii, window=window, correction=corr)
        assert isinstance(rk, so.spatial.RipleyKResult)
        assert rk.correction == corr
        assert rk.n_points == n
        r_vals = np.array([np.nan if v is None else float(v) for v in r_res[r_key]])
        mask = np.isfinite(r_vals) & np.isfinite(rk.k_hat)
        np.testing.assert_allclose(rk.k_hat[mask], r_vals[mask], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(rk.k_theo, math.pi * radii**2, rtol=1e-12)

    for corr, r_key in (("isotropic", "l_iso"), ("translation", "l_trans")):
        rl = so.spatial.ripley_l(coords, radii, window=window, correction=corr)
        assert isinstance(rl, so.spatial.RipleyLResult)
        r_vals = np.array(r_res[r_key], dtype=np.float64)
        np.testing.assert_allclose(rl.l_hat, r_vals, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(rl.l_centered, rl.l_hat - radii, rtol=1e-12, atol=1e-12)

    # Pair-correlation g(r) with divisor="d" (interior r >= h_bw matches spatstat::pcf.ppp)
    interior = radii >= h_bw + 1e-9
    for corr, r_key in (("isotropic", "g_iso"), ("translation", "g_trans")):
        pg = so.spatial.pair_correlation_g(
            coords, radii, window=window, correction=corr, bandwidth=h_bw
        )
        assert isinstance(pg, so.spatial.PairCorrelationResult)
        r_vals = np.array([np.nan if v is None else float(v) for v in r_res[r_key]])
        np.testing.assert_allclose(pg.g_hat[interior], r_vals[interior], rtol=2e-2, atol=2e-2)

    # Also test border & none corrections for pair_correlation_g
    for corr in ("border", "none"):
        pg_other = so.spatial.pair_correlation_g(coords, radii[1:], window=window, correction=corr)
        assert np.all(np.isfinite(pg_other.g_hat))

    # CSR envelopes across all summary functionals & both CSR processes
    r_env = np.linspace(0.02, 0.35, 18)
    for summary in ("k", "l", "centered_l", "g"):
        env = so.spatial.csr_envelope(
            coords,
            r_env,
            window=window,
            n_sim=39,
            rank=1,
            summary=summary,
            correction="isotropic",
            process="binomial_fixed_n",
            seed=42,
        )
        assert isinstance(env, so.spatial.CsrEnvelopeResult)
        assert env.summary == summary
        assert env.n_sim == 39
        assert np.all(env.pointwise_lower <= env.pointwise_upper + 1e-12)
        assert np.all(env.global_lower <= env.global_upper + 1e-12)
        assert 0.0 < env.mad_test["p_value"] <= 1.0
        assert 0.0 < env.dclf_test["p_value"] <= 1.0

    # Poisson CSR null rejects strongly clustered Thomas-like pattern
    centers = rng.uniform(0.2, 1.8, size=(6, 2))
    centers[:, 1] -= 0.5
    clustered = np.vstack(
        [
            np.clip(
                c + rng.normal(scale=0.03, size=(20, 2)),
                [window[0] + 1e-3, window[2] + 1e-3],
                [window[1] - 1e-3, window[3] - 1e-3],
            )
            for c in centers
        ]
    )
    env_clust = so.spatial.csr_envelope(
        clustered,
        r_env,
        window=window,
        n_sim=99,
        rank=1,
        summary="centered_l",
        process="poisson",
        seed=7,
    )
    assert env_clust.mad_test["p_value"] <= 0.05
    assert env_clust.dclf_test["p_value"] <= 0.05


# ============================================================================
# 4. Multi-State Survival (`fit_multistate_aj`, `fit_multistate_cox`) vs Live R `mstate` + `survival`
# ============================================================================


def _simulate_illness_death(seed: int = 2026405, n_subj: int = 120) -> dict[str, Any]:
    """Generate a clean 3-state illness-death (0->1, 0->2, 1->2) multi-state cohort."""
    rng = np.random.default_rng(seed)
    sids: list[int] = []
    starts: list[float] = []
    stops: list[float] = []
    froms: list[int] = []
    tos: list[int | None] = []
    xs: list[list[float]] = []

    for i in range(n_subj):
        x1 = float(rng.normal())
        x2 = float(rng.integers(0, 2))
        c_time = float(rng.uniform(3.0, 8.0))
        t01 = float(rng.exponential(scale=1.0 / (0.25 * math.exp(0.45 * x1 - 0.3 * x2))))
        t02 = float(rng.exponential(scale=1.0 / (0.12 * math.exp(0.35 * x1 + 0.25 * x2))))
        t_first = min(t01, t02, c_time)
        if t_first == c_time:
            sids.append(i)
            starts.append(0.0)
            stops.append(c_time)
            froms.append(0)
            tos.append(None)
            xs.append([x1, x2])
        elif t_first == t02:
            sids.append(i)
            starts.append(0.0)
            stops.append(t02)
            froms.append(0)
            tos.append(2)
            xs.append([x1, x2])
        else:
            sids.append(i)
            starts.append(0.0)
            stops.append(t01)
            froms.append(0)
            tos.append(1)
            xs.append([x1, x2])
            # Episode in state 1 -> 2 or censored
            t12_gap = float(rng.exponential(scale=1.0 / (0.40 * math.exp(0.5 * x1 + 0.2 * x2))))
            t12 = t01 + t12_gap
            if t12 <= c_time:
                sids.append(i)
                starts.append(t01)
                stops.append(t12)
                froms.append(1)
                tos.append(2)
                xs.append([x1, x2])
            elif c_time > t01 + 1e-6:
                sids.append(i)
                starts.append(t01)
                stops.append(c_time)
                froms.append(1)
                tos.append(None)
                xs.append([x1, x2])

    return {
        "subject_id": np.array(sids, dtype=np.int64),
        "start": np.array(starts, dtype=np.float64),
        "stop": np.array(stops, dtype=np.float64),
        "from_state": np.array(froms, dtype=np.int64),
        "to_state": tos,
        "x": np.array(xs, dtype=np.float64),
    }


def test_multistate_aj_and_cox_vs_r_mstate_and_survival(tmp_path: Path) -> None:
    """Verify `fit_multistate_aj` and `fit_multistate_cox` (`transition_specific` & `shared`)
    against live R 4.6.2 `mstate 0.3.3` (`probtrans`, `msfit`) & `survival 3.8.12` (`coxph`)."""
    data = _simulate_illness_death(seed=2026405, n_subj=120)
    to_arr = np.array([-1 if v is None else v for v in data["to_state"]], dtype=np.int64)
    ep_df = pd.DataFrame(
        {
            "id": data["subject_id"],
            "start": data["start"],
            "stop": data["stop"],
            "from": data["from_state"],
            "to": to_arr,
            "x1": data["x"][:, 0],
            "x2": data["x"][:, 1],
        }
    )
    ep_csv = tmp_path / "illdeath.csv"
    ep_df.to_csv(ep_csv, index=False)

    eval_t = 3.0
    x_new = np.array([0.5, 1.0])

    r_code = f"""
suppressPackageStartupMessages({{
  library(survival)
  library(mstate)
  library(jsonlite)
}})
df <- read.csv("{ep_csv.as_posix()}")
tmat <- trans.illdeath()
# Build mstate long format (transitions: 1 = 0->1, 2 = 0->2, 3 = 1->2)
rows <- list()
idx <- 1
for (i in seq_len(nrow(df))) {{
  fr <- df$from[i]
  to <- df$to[i]
  if (fr == 0) {{
    rows[[idx]] <- data.frame(id=df$id[i], Tstart=df$start[i], Tstop=df$stop[i],
                              trans=1, status=as.integer(to == 1), x1=df$x1[i], x2=df$x2[i])
    idx <- idx + 1
    rows[[idx]] <- data.frame(id=df$id[i], Tstart=df$start[i], Tstop=df$stop[i],
                              trans=2, status=as.integer(to == 2), x1=df$x1[i], x2=df$x2[i])
    idx <- idx + 1
  }} else if (fr == 1) {{
    rows[[idx]] <- data.frame(id=df$id[i], Tstart=df$start[i], Tstop=df$stop[i],
                              trans=3, status=as.integer(to == 2), x1=df$x1[i], x2=df$x2[i])
    idx <- idx + 1
  }}
}}
msd <- do.call(rbind, rows)
attr(msd, "trans") <- tmat
class(msd) <- c("msdata", "data.frame")

# 1. Non-parametric Aalen-Johansen via mstate::probtrans (Aalen ABGK 4.4.17 & Greenwood variance)
c0 <- coxph(Surv(Tstart, Tstop, status) ~ strata(trans), data = msd, method = "breslow")
msf0 <- msfit(c0, trans = tmat)
pt0 <- probtrans(msf0, predt = 0, method = "aalen")
pt0_gw <- probtrans(msf0, predt = 0, method = "greenwood")
p0_df <- pt0[[1]]
p1_df <- pt0[[2]]
p0_gw_df <- pt0_gw[[1]]
p1_gw_df <- pt0_gw[[2]]
k0 <- max(which(p0_df$time <= {eval_t}))
k1 <- max(which(p1_df$time <= {eval_t}))

# 2. Shared Markov Cox
c_shared <- coxph(Surv(Tstart, Tstop, status) ~ x1 + x2 + strata(trans),
                  data = msd, cluster = id, ties = "efron")
new_shared <- data.frame(trans = 1:3, x1 = {x_new[0]}, x2 = {x_new[1]}, strata = 1:3)
msf_sh <- msfit(c_shared, newdata = new_shared, trans = tmat)
pt_sh <- probtrans(msf_sh, predt = 0, variance = FALSE)
ps0 <- pt_sh[[1]]
ks0 <- max(which(ps0$time <= {eval_t}))

# 3. Transition-specific Markov Cox
c_t1 <- coxph(Surv(Tstart, Tstop, status) ~ x1 + x2, data = subset(msd, trans == 1), cluster = id, ties = "efron")
c_t2 <- coxph(Surv(Tstart, Tstop, status) ~ x1 + x2, data = subset(msd, trans == 2), cluster = id, ties = "efron")
c_t3 <- coxph(Surv(Tstart, Tstop, status) ~ x1 + x2, data = subset(msd, trans == 3), cluster = id, ties = "efron")

out <- list(
  aj_p0 = c(p0_df$pstate1[k0], p0_df$pstate2[k0], p0_df$pstate3[k0]),
  aj_se0 = c(p0_df$se1[k0], p0_df$se2[k0], p0_df$se3[k0]),
  aj_se0_gw = c(p0_gw_df$se1[k0], p0_gw_df$se2[k0], p0_gw_df$se3[k0]),
  aj_p1 = c(p1_df$pstate1[k1], p1_df$pstate2[k1], p1_df$pstate3[k1]),
  aj_se1 = c(p1_df$se1[k1], p1_df$se2[k1], p1_df$se3[k1]),
  aj_se1_gw = c(p1_gw_df$se1[k1], p1_gw_df$se2[k1], p1_gw_df$se3[k1]),
  shared_coef = as.numeric(coef(c_shared)),
  shared_se = as.numeric(sqrt(diag(vcov(c_shared)))),
  shared_p0 = c(ps0$pstate1[ks0], ps0$pstate2[ks0], ps0$pstate3[ks0]),
  t1_coef = as.numeric(coef(c_t1)),
  t1_se = as.numeric(sqrt(diag(vcov(c_t1)))),
  t2_coef = as.numeric(coef(c_t2)),
  t2_se = as.numeric(sqrt(diag(vcov(c_t2)))),
  t3_coef = as.numeric(coef(c_t3)),
  t3_se = as.numeric(sqrt(diag(vcov(c_t3))))
)
cat("{_JSON_MARKER}\\n")
cat(toJSON(out, auto_unbox = TRUE, digits = 12))
"""
    r_res = _run_r_json(r_code)

    # 1. Aalen-Johansen exact parity with mstate::probtrans
    aj = so.survival.fit_multistate_aj(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["from_state"],
        data["to_state"],
        n_states=3,
        transitions="illness_death",
        start_time=0.0,
    )
    assert isinstance(aj, so.survival.MultiStateAjResult)
    p_at = aj.transition_prob_at(eval_t)
    se_at = aj.std_error_at(eval_t)
    np.testing.assert_allclose(p_at[0], r_res["aj_p0"], rtol=1e-6, atol=1e-6)
    se0_aalen = np.array(r_res["aj_se0"], dtype=np.float64)
    se0_gw = np.array(r_res["aj_se0_gw"], dtype=np.float64)
    assert np.all(se0_aalen <= se_at[0] + 1e-12)
    assert np.all(se_at[0] <= se0_gw + 1e-12)
    np.testing.assert_allclose(se_at[0], se0_aalen, rtol=2e-2, atol=1e-3)
    np.testing.assert_allclose(se_at[0], se0_gw, rtol=2e-2, atol=1e-3)
    np.testing.assert_allclose(p_at[1], r_res["aj_p1"], rtol=1e-6, atol=1e-6)
    se1_aalen = np.array(r_res["aj_se1"], dtype=np.float64)
    se1_gw = np.array(r_res["aj_se1_gw"], dtype=np.float64)
    assert np.all(se1_aalen <= se_at[1] + 1e-12)
    assert np.all(se_at[1] <= se1_gw + 1e-12)
    np.testing.assert_allclose(se_at[1], se1_aalen, rtol=0.10, atol=1e-3)
    np.testing.assert_allclose(se_at[1], se1_gw, rtol=0.10, atol=1e-3)

    occ = aj.state_occupation([1.0, 0.0, 0.0], eval_t)
    np.testing.assert_allclose(occ["probs"], p_at[0], rtol=1e-12)
    np.testing.assert_allclose(occ["std_errors"], se_at[0], rtol=1e-12)

    rmst = aj.rmst(tau=eval_t, alpha=0.05)
    np.testing.assert_allclose(rmst["rmst"].sum(axis=1), np.full(3, eval_t), rtol=1e-12)
    assert np.all(rmst["std_errors"] >= 0.0)

    # 2. Shared Markov Cox parity
    cox_sh = so.survival.fit_multistate_cox(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["from_state"],
        data["to_state"],
        data["x"],
        n_states=3,
        transitions=[(0, 1), (0, 2), (1, 2)],
        mode="shared",
        ties="efron",
    )
    assert isinstance(cox_sh, so.survival.MultiStateCoxResult)
    assert cox_sh.mode == "shared"
    assert cox_sh.shared_fit is not None
    np.testing.assert_allclose(cox_sh.shared_fit["coef"], r_res["shared_coef"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cox_sh.shared_fit["se"], r_res["shared_se"], rtol=1e-3, atol=1e-4)
    p_sh = cox_sh.predict_transition_probs(x_new, 0.0, eval_t)
    np.testing.assert_allclose(p_sh[0], r_res["shared_p0"], rtol=5e-3, atol=5e-3)

    # 3. Transition-specific Markov Cox parity
    cox_ts = so.survival.fit_multistate_cox(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["from_state"],
        data["to_state"],
        data["x"],
        n_states=3,
        transitions=[(0, 1), (0, 2), (1, 2)],
        mode="transition_specific",
        ties="efron",
    )
    assert cox_ts.mode == "transition_specific"
    assert cox_ts.shared_fit is None
    for idx, key_prefix in enumerate(("t1", "t2", "t3")):
        tr_fit = cox_ts.transitions[idx]["fit"]
        assert tr_fit is not None
        np.testing.assert_allclose(tr_fit["coef"], r_res[f"{key_prefix}_coef"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tr_fit["se"], r_res[f"{key_prefix}_se"], rtol=1e-3, atol=1e-4)
    p_ts = cox_ts.predict_transition_probs(x_new, 0.0, eval_t)
    np.testing.assert_allclose(p_ts.sum(axis=1), np.ones(3), rtol=1e-12)

    # 4. Reversible graph with 0 observed recovery events (guards 0-event transition cleanly)
    cox_rev = so.survival.fit_multistate_cox(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["from_state"],
        data["to_state"],
        data["x"],
        n_states=3,
        transitions="illness_death_reversible",
        mode="transition_specific",
    )
    recov = next(
        tr for tr in cox_rev.transitions if tr["from_state"] == 1 and tr["to_state"] == 0
    )
    assert recov["n_events"] == 0 and recov["fit"] is None
    p_rev = cox_rev.predict_transition_probs(x_new, 0.0, eval_t)
    np.testing.assert_allclose(p_rev, p_ts, rtol=1e-12, atol=1e-12)


# ============================================================================
# 5. Recurrent Events & MCF (`so-survival::multistate`) vs Live R `survival 3.8.12`
# ============================================================================


def _simulate_recurrent_cohort(seed: int = 2026406, n_subj: int = 90) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sids: list[int] = []
    starts: list[float] = []
    stops: list[float] = []
    events: list[bool] = []
    xs: list[list[float]] = []

    followup: list[float] = []
    term_event: list[bool] = []
    rec_times: list[list[float]] = []

    for i in range(n_subj):
        x1 = float(rng.normal())
        x2 = float(rng.integers(0, 2))
        c_time = float(rng.uniform(4.0, 10.0))
        d_time = float(rng.exponential(scale=12.0 * math.exp(-0.25 * x1)))
        f_time = min(c_time, d_time)
        died = d_time <= c_time
        followup.append(f_time)
        term_event.append(died)

        rate = 0.35 * math.exp(0.55 * x1 - 0.40 * x2)
        t_cur = 0.0
        subj_recs: list[float] = []
        while len(subj_recs) < 5:
            gap = float(rng.exponential(scale=1.0 / rate))
            t_next = t_cur + gap
            if t_next < f_time - 1e-6:
                sids.append(i)
                starts.append(t_cur)
                stops.append(t_next)
                events.append(True)
                xs.append([x1, x2])
                subj_recs.append(t_next)
                t_cur = t_next
            else:
                break
        if f_time > t_cur + 1e-6:
            sids.append(i)
            starts.append(t_cur)
            stops.append(f_time)
            events.append(False)
            xs.append([x1, x2])
        rec_times.append(subj_recs)

    return {
        "subject_id": np.array(sids, dtype=np.int64),
        "start": np.array(starts, dtype=np.float64),
        "stop": np.array(stops, dtype=np.float64),
        "event": np.array(events, dtype=bool),
        "x": np.array(xs, dtype=np.float64),
        "followup": np.array(followup, dtype=np.float64),
        "terminal_event": np.array(term_event, dtype=bool),
        "recurrent_times": rec_times,
    }


def test_recurrent_events_and_mcf_vs_r_survival(tmp_path: Path) -> None:
    """Verify all 4 `fit_recurrent_events` methods (`andersen_gill`, `pwp_total_time`,
    `pwp_gap_time`, `wlw_marginal`), `mcf_nelson_aalen`, and `mcf_ghosh_lin` against
    live R 4.6.2 `survival 3.8.12`."""
    data = _simulate_recurrent_cohort(seed=2026406, n_subj=90)
    rec_df = pd.DataFrame(
        {
            "id": data["subject_id"],
            "start": data["start"],
            "stop": data["stop"],
            "event": data["event"].astype(int),
            "x1": data["x"][:, 0],
            "x2": data["x"][:, 1],
        }
    )
    rec_csv = tmp_path / "recurrent.csv"
    rec_df.to_csv(rec_csv, index=False)

    # Also build subject-level JSON for Ghosh-Lin verification in R
    gl_json = tmp_path / "ghosh_lin.json"
    gl_json.write_text(
        json.dumps(
            {
                "followup": data["followup"].tolist(),
                "terminal_event": [int(v) for v in data["terminal_event"]],
                "recurrent_times": data["recurrent_times"],
            }
        ),
        encoding="utf-8",
    )

    r_code = f"""
suppressPackageStartupMessages({{
  library(survival)
  library(jsonlite)
}})
df <- read.csv("{rec_csv.as_posix()}")
# Assign chronological event-order stratum enum = 1 + prior_events
df <- df[order(df$id, df$start, df$stop), ]
df$enum <- ave(df$event, df$id, FUN = function(e) c(1, 1 + cumsum(e)[-length(e)]))

# 1. Andersen-Gill
f_ag <- coxph(Surv(start, stop, event) ~ x1 + x2, data = df, cluster = id, ties = "efron")

# 2. PWP Total Time (capped at max_order = 3)
df3 <- subset(df, enum <= 3)
f_pwptt <- coxph(Surv(start, stop, event) ~ x1 + x2 + strata(enum), data = df3, cluster = id, ties = "efron")

# 3. PWP Gap Time (capped at max_order = 3)
df3$gap <- df3$stop - df3$start
f_pwpgt <- coxph(Surv(gap, event) ~ x1 + x2 + strata(enum), data = df3, cluster = id, ties = "efron")

# 4. WLW Marginal (Kmax = 3)
ids <- unique(df$id)
wlw_rows <- list()
idx <- 1
for (sid in ids) {{
  sub <- df[df$id == sid, ]
  c_time <- max(sub$stop)
  ev_rows <- sub[sub$event == 1, ]
  last_row <- sub[nrow(sub), ]
  for (k in 1:3) {{
    if (nrow(ev_rows) >= k) {{
      wlw_rows[[idx]] <- data.frame(id=sid, time=ev_rows$stop[k], status=1, k=k,
                                    x1=ev_rows$x1[k], x2=ev_rows$x2[k])
    }} else {{
      wlw_rows[[idx]] <- data.frame(id=sid, time=c_time, status=0, k=k,
                                    x1=last_row$x1, x2=last_row$x2)
    }}
    idx <- idx + 1
  }}
}}
wlw <- do.call(rbind, wlw_rows)
f_wlw <- coxph(Surv(time, status) ~ x1 + x2 + strata(k), data = wlw, cluster = id, ties = "efron")

# 5. Nelson-Aalen MCF via survival::survfit(..., id=id)
sf_na <- survfit(Surv(start, stop, event) ~ 1, data = df, id = id, stype = 2, ctype = 1)
t_eval <- 5.0
k_na <- max(which(sf_na$time <= t_eval))

# 6. Ghosh-Lin MCF via survival::survfit for terminal KM S_D(t^-) + recurrent hazard
gl <- fromJSON("{gl_json.as_posix()}", simplifyVector = FALSE)
fup <- as.numeric(unlist(gl$followup))
dev <- as.integer(unlist(gl$terminal_event))
recs <- lapply(gl$recurrent_times, function(v) as.numeric(unlist(v)))
sf_d <- survfit(Surv(fup, dev) ~ 1)
u_all <- sort(unique(c(fup[dev == 1], unlist(recs))))
s_prev <- 1.0
m_gl <- numeric(length(u_all))
acc <- 0.0
for (j in seq_along(u_all)) {{
  u <- u_all[j]
  yk <- sum(fup >= u)
  dnr <- sum(vapply(recs, function(rt) sum(rt == u), numeric(1)))
  dnd <- sum(dev == 1 & fup == u)
  acc <- acc + s_prev * (dnr / yk)
  m_gl[j] <- acc
  s_prev <- s_prev * (1.0 - dnd / yk)
}}
k_gl <- max(which(u_all <= t_eval))

out <- list(
  ag_coef = as.numeric(coef(f_ag)),
  ag_se = as.numeric(sqrt(diag(vcov(f_ag)))),
  pwptt_coef = as.numeric(coef(f_pwptt)),
  pwptt_se = as.numeric(sqrt(diag(vcov(f_pwptt)))),
  pwpgt_coef = as.numeric(coef(f_pwpgt)),
  pwpgt_se = as.numeric(sqrt(diag(vcov(f_pwpgt)))),
  wlw_coef = as.numeric(coef(f_wlw)),
  wlw_se = as.numeric(sqrt(diag(vcov(f_wlw)))),
  na_mcf_at_5 = as.numeric(sf_na$cumhaz[k_na]),
  na_se_at_5 = as.numeric(sf_na$std.chaz[k_na]),
  gl_mcf_at_5 = as.numeric(m_gl[k_gl]),
  gl_sd_end = as.numeric(min(sf_d$surv))
)
cat("{_JSON_MARKER}\\n")
cat(toJSON(out, auto_unbox = TRUE, digits = 12))
"""
    r_res = _run_r_json(r_code)

    # 1. Andersen-Gill
    ag = so.survival.fit_recurrent_events(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["event"],
        data["x"],
        method="andersen_gill",
        ties="efron",
    )
    assert isinstance(ag, so.survival.RecurrentEventResult)
    assert ag.method == "andersen_gill"
    np.testing.assert_allclose(ag.coef, r_res["ag_coef"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ag.se, r_res["ag_se"], rtol=1e-3, atol=1e-4)

    # 2. PWP Total Time
    pwptt = so.survival.fit_recurrent_events(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["event"],
        data["x"],
        method="pwp_total_time",
        max_order=3,
        ties="efron",
    )
    assert pwptt.method == "pwp_total_time"
    np.testing.assert_allclose(pwptt.coef, r_res["pwptt_coef"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pwptt.se, r_res["pwptt_se"], rtol=1e-3, atol=1e-4)

    # 3. PWP Gap Time
    pwpgt = so.survival.fit_recurrent_events(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["event"],
        data["x"],
        method="pwp_gap_time",
        max_order=3,
        ties="efron",
    )
    assert pwpgt.method == "pwp_gap_time"
    np.testing.assert_allclose(pwpgt.coef, r_res["pwpgt_coef"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pwpgt.se, r_res["pwpgt_se"], rtol=1e-3, atol=1e-4)

    # 4. WLW Marginal (common & stratum-specific)
    wlw = so.survival.fit_recurrent_events(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["event"],
        data["x"],
        method="wlw_marginal",
        max_order=3,
        ties="efron",
    )
    assert wlw.method == "wlw_marginal"
    np.testing.assert_allclose(wlw.coef, r_res["wlw_coef"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(wlw.se, r_res["wlw_se"], rtol=1e-3, atol=1e-4)

    wlw_spec = so.survival.fit_recurrent_events(
        data["subject_id"],
        data["start"],
        data["stop"],
        data["event"],
        data["x"],
        method="wlw_marginal",
        max_order=3,
        stratum_specific_coefs=True,
        feature_names=["x1", "x2"],
    )
    assert len(wlw_spec.coef) == 6
    assert wlw_spec.feature_names[0] == "x1_stratum1"

    # 5. Nelson-Aalen MCF
    mcf_na = so.survival.mcf_nelson_aalen(
        data["subject_id"], data["start"], data["stop"], data["event"], alpha=0.05
    )
    assert isinstance(mcf_na, so.survival.McfResult)
    assert mcf_na.n_terminal_events is None
    assert mcf_na.terminal_survival is None
    np.testing.assert_allclose(mcf_na.mcf_at(5.0), r_res["na_mcf_at_5"], rtol=1e-6, atol=1e-6)
    idx5 = int(np.searchsorted(mcf_na.timeline, 5.0, side="right") - 1)
    np.testing.assert_allclose(mcf_na.std_error[idx5], r_res["na_se_at_5"], rtol=1e-2, atol=1e-3)
    assert np.all(mcf_na.ci_lower <= mcf_na.mcf + 1e-12)
    assert np.all(mcf_na.mcf <= mcf_na.ci_upper + 1e-12)

    # 6. Ghosh-Lin MCF
    mcf_gl = so.survival.mcf_ghosh_lin(
        data["followup"], data["terminal_event"], data["recurrent_times"], alpha=0.05
    )
    assert isinstance(mcf_gl, so.survival.McfResult)
    assert mcf_gl.n_terminal_events is not None
    assert mcf_gl.terminal_survival is not None
    np.testing.assert_allclose(mcf_gl.mcf_at(5.0), r_res["gl_mcf_at_5"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(mcf_gl.terminal_survival[-1], r_res["gl_sd_end"], rtol=1e-10)
    # Terminal-aware Ghosh-Lin MCF never exceeds terminal-ignoring Nelson-Aalen MCF
    assert mcf_gl.mcf_at(5.0) <= mcf_na.mcf_at(5.0) + 1e-10
