//! Offline and online changepoint detection:
//! - [`pelt_detect`]: Killick, Fearnhead & Eckley (2012) exact $O(n)$ Pruned Exact Linear
//!   Time DP with compensated prefix sums and exact horizon-aware `Mbic` pruning.
//! - [`binseg_detect`]: Binary Segmentation with max-heap segment splitting.
//! - [`kernel_cpd_detect`]: Exact Gram / Nyström RBF kernel changepoint detection.
//! - [`bocpd_detect`]: Adams & MacKay (2007) / Fearnhead–Murphy log-space Bayesian Online
//!   Changepoint Detection with Normal-Inverse-Gamma and Poisson–Gamma conjugate models.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};
use so_linalg::{
    CholeskySolver, Mat, MatRef, SymEigSolver, accurate_mean, gram_xtx, mat_mul, symmetrize,
    two_sum, validate_finite_mat,
};
use so_special::{NeumaierSum, lgamma, ln_factorial, log1mexp, logsumexp};

// ============================================================================
// Double-Double Compensated Prefix Sums (106-bit segment difference accuracy)
// ============================================================================

#[inline]
fn dd_add_scalar(hi: f64, lo: f64, x: f64) -> (f64, f64) {
    let (s, e) = two_sum(hi, x);
    two_sum(s, lo + e)
}

#[inline]
fn dd_sub_pair(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, -b.0);
    two_sum(s, (a.1 - b.1) + e)
}

#[inline]
fn dd_to_f64(a: (f64, f64)) -> f64 {
    a.0 + a.1
}

struct PrefixDd {
    hi: Vec<f64>,
    lo: Vec<f64>,
}

impl PrefixDd {
    fn from_iter<I: Iterator<Item = f64>>(iter: I, cap: usize) -> Self {
        let mut hi = Vec::with_capacity(cap + 1);
        let mut lo = Vec::with_capacity(cap + 1);
        hi.push(0.0);
        lo.push(0.0);
        let mut h = 0.0_f64;
        let mut l = 0.0_f64;
        for x in iter {
            let (nh, nl) = dd_add_scalar(h, l, x);
            h = nh;
            l = nl;
            hi.push(h);
            lo.push(l);
        }
        Self { hi, lo }
    }

    #[inline]
    fn range_dd(&self, s: usize, t: usize) -> (f64, f64) {
        dd_sub_pair((self.hi[t], self.lo[t]), (self.hi[s], self.lo[s]))
    }

    #[inline]
    fn range_sum(&self, s: usize, t: usize) -> f64 {
        dd_to_f64(self.range_dd(s, t))
    }
}

/// Local 15-line tie-averaging rank helper (1-based ranks in `[1, n]`), avoiding any
/// dependency from `so-tsa` on `so-stats`.
fn average_ranks_1based(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && vals[order[j]] == vals[order[i]] {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

// ============================================================================
// Cost & Penalty Contracts
// ============================================================================

/// Segment cost functional for offline changepoint detection ([`pelt_detect`], [`binseg_detect`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cost", rename_all = "snake_case")]
pub enum CpdCost {
    /// Piecewise-constant Euclidean L2 squared-error cost ($d \ge 1$).
    L2,
    /// Gaussian mean-and-variance shift cost $m \ln\det(\hat{\Sigma}_{s:t} + \varepsilon_{\text{var}} I_d)$ ($d \ge 1$).
    NormalMeanVar {
        /// Positive diagonal variance ridge floor $\varepsilon_{\text{var}} > 0$ (default `1e-6`).
        var_floor: f64,
    },
    /// 1D Poisson deviance shift cost for non-negative counts ($d = 1, y_t \ge 0$).
    Poisson,
    /// 1D piecewise-linear trend cost $y_t = \beta_0 + \beta_1 t + \varepsilon_t$ ($d = 1$).
    LinearTrend,
    /// Nonparametric RBF kernel cost with exact 2D Gram prefix sums ($n \le n_{\text{nystrom}}$)
    /// or Nyström explicit RKHS features ($n > n_{\text{nystrom}}$).
    RbfKernel {
        /// RBF bandwidth $\gamma > 0$ (`None` uses the median pairwise squared-distance heuristic).
        gamma: Option<f64>,
        /// Optional `ruptures`-style exponent clipping `clamp(gamma * d^2, 1e-2, 1e2)`.
        clip_exponent: bool,
        /// Exact-vs-Nyström threshold (default `4096`).
        nystrom_threshold: usize,
        /// Nyström landmark rank (default `256`).
        nystrom_rank: usize,
    },
    /// Multivariate distribution-free rank cost (`ruptures.costs.CostRank`).
    Rank,
}

impl CpdCost {
    /// Default [`CpdCost::NormalMeanVar`] with `var_floor = 1e-6`.
    #[must_use]
    pub const fn normal_mean_var() -> Self {
        Self::NormalMeanVar { var_floor: 1e-6 }
    }

    /// Default [`CpdCost::RbfKernel`] with `nystrom_threshold = 4096`, `nystrom_rank = 256`,
    /// and unclipped kernel exponents.
    #[must_use]
    pub const fn rbf_kernel(gamma: Option<f64>) -> Self {
        Self::RbfKernel {
            gamma,
            clip_exponent: false,
            nystrom_threshold: 4_096,
            nystrom_rank: 256,
        }
    }
}

/// Complexity penalty for offline changepoint detection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "penalty", rename_all = "snake_case")]
pub enum CpdPenalty {
    /// Bayesian Information Criterion $\beta = (p_{\text{seg}} + 1) \ln n$.
    Bic,
    /// Akaike Information Criterion $\beta = 2 (p_{\text{seg}} + 1)$.
    Aic,
    /// Zhang–Siegmund (2007) Modified BIC with exact horizon-aware PELT pruning.
    Mbic,
    /// Explicit non-negative penalty $\beta \ge 0$ on the raw cost scale.
    Manual(f64),
}

/// Output of offline changepoint detectors ([`pelt_detect`], [`binseg_detect`], [`kernel_cpd_detect`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChangepointResult {
    /// Strictly increasing interior changepoint indices in `1..n_obs`.
    pub changepoints: Vec<usize>,
    /// Optimal penalized total objective value.
    pub total_cost: f64,
    /// Effective per-changepoint penalty $\beta$ applied.
    pub penalty_value: f64,
    /// Number of time steps $n$.
    pub n_obs: usize,
    /// Number of signal dimensions $d$.
    pub n_dims: usize,
}

impl ChangepointResult {
    /// Convert interior changepoints into half-open `[start, end)` segment ranges covering `0..n_obs`.
    #[must_use]
    pub fn segments(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(self.changepoints.len() + 1);
        let mut start = 0usize;
        for &cp in &self.changepoints {
            out.push((start, cp));
            start = cp;
        }
        out.push((start, self.n_obs));
        out
    }
}

// ============================================================================
// Precomputed O(1)/O(d)/O(r) Segment Cost Evaluators
// ============================================================================

enum PreparedCost {
    L2 {
        p_sum: Vec<PrefixDd>,
        p_sq: PrefixDd,
    },
    Normal1d {
        p_sum: PrefixDd,
        p_sq: PrefixDd,
        var_floor: f64,
    },
    NormalMd {
        d: usize,
        p_sum: Vec<PrefixDd>,
        /// Upper-triangular outer-product prefix sums of size `d * (d + 1) / 2`.
        p_outer: Vec<PrefixDd>,
        var_floor: f64,
    },
    Poisson {
        p_sum: PrefixDd,
    },
    LinearTrend {
        p_y: PrefixDd,
        p_iy: PrefixDd,
        p_yy: PrefixDd,
    },
    RbfExact {
        n: usize,
        /// Flattened `(n + 1) x (n + 1)` 2D prefix sum table $P_G[a, b]$.
        prefix_2d: Vec<f64>,
    },
    RbfNystrom {
        p_feat: Vec<PrefixDd>,
        p_norm_sq: PrefixDd,
    },
    Rank {
        p_white: Vec<PrefixDd>,
    },
}

impl PreparedCost {
    fn build(data: MatRef<'_, f64>, cost: CpdCost) -> SoResult<(Self, usize, usize, f64)> {
        let n = data.nrows();
        let d = data.ncols();
        if n < 2 || d == 0 {
            return Err(SoError::InsufficientObservations {
                context: "changepoint detection".to_owned(),
                required: 2,
                actual: n,
            });
        }
        validate_finite_mat("changepoint data", data)?;

        match cost {
            CpdCost::L2 => {
                let mut p_sum = Vec::with_capacity(d);
                let mut centered = Mat::<f64>::zeros(n, d);
                let mut diff_sq = NeumaierSum::new();
                for j in 0..d {
                    let col: Vec<f64> = (0..n).map(|i| data[(i, j)]).collect();
                    let mu = accurate_mean(&col)?;
                    for i in 0..n {
                        centered[(i, j)] = col[i] - mu;
                    }
                    for i in 0..(n - 1) {
                        let dv = col[i + 1] - col[i];
                        diff_sq.add(dv * dv);
                    }
                    p_sum.push(PrefixDd::from_iter((0..n).map(|i| centered[(i, j)]), n));
                }
                let p_sq = PrefixDd::from_iter(
                    (0..n).map(|i| {
                        let mut s = 0.0_f64;
                        for j in 0..d {
                            let v = centered[(i, j)];
                            s += v * v;
                        }
                        s
                    }),
                    n,
                );
                let sigma2_diff = diff_sq.sum() / ((2 * d * (n - 1)) as f64);
                let ic_scale = if sigma2_diff > 1e-15 {
                    sigma2_diff
                } else {
                    1.0
                };
                Ok((Self::L2 { p_sum, p_sq }, 1, d, ic_scale))
            }

            CpdCost::NormalMeanVar { var_floor } => {
                validate_positive("CpdCost::NormalMeanVar::var_floor", var_floor)?;
                let min_req = (d + 1).max(2);
                let p_seg = d + d * (d + 1) / 2;
                if d == 1 {
                    let col: Vec<f64> = (0..n).map(|i| data[(i, 0)]).collect();
                    let mu = accurate_mean(&col)?;
                    let p_sum = PrefixDd::from_iter(col.iter().map(|&v| v - mu), n);
                    let p_sq = PrefixDd::from_iter(
                        col.iter().map(|&v| {
                            let c = v - mu;
                            c * c
                        }),
                        n,
                    );
                    Ok((
                        Self::Normal1d {
                            p_sum,
                            p_sq,
                            var_floor,
                        },
                        min_req,
                        p_seg,
                        1.0,
                    ))
                } else {
                    let mut centered = Mat::<f64>::zeros(n, d);
                    let mut p_sum = Vec::with_capacity(d);
                    for j in 0..d {
                        let col: Vec<f64> = (0..n).map(|i| data[(i, j)]).collect();
                        let mu = accurate_mean(&col)?;
                        for i in 0..n {
                            centered[(i, j)] = col[i] - mu;
                        }
                        p_sum.push(PrefixDd::from_iter((0..n).map(|i| centered[(i, j)]), n));
                    }
                    let n_tri = d * (d + 1) / 2;
                    let mut p_outer = Vec::with_capacity(n_tri);
                    for a in 0..d {
                        for b in a..d {
                            p_outer.push(PrefixDd::from_iter(
                                (0..n).map(|i| centered[(i, a)] * centered[(i, b)]),
                                n,
                            ));
                        }
                    }
                    Ok((
                        Self::NormalMd {
                            d,
                            p_sum,
                            p_outer,
                            var_floor,
                        },
                        min_req,
                        p_seg,
                        1.0,
                    ))
                }
            }

            CpdCost::Poisson => {
                if d != 1 {
                    return Err(SoError::InvalidInput(format!(
                        "CpdCost::Poisson requires 1D data (ncols == 1), got {d}"
                    )));
                }
                for i in 0..n {
                    if data[(i, 0)] < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "CpdCost::Poisson requires non-negative values, got {} at index {i}",
                            data[(i, 0)]
                        )));
                    }
                }
                let p_sum = PrefixDd::from_iter((0..n).map(|i| data[(i, 0)]), n);
                Ok((Self::Poisson { p_sum }, 1, 1, 1.0))
            }

            CpdCost::LinearTrend => {
                if d != 1 {
                    return Err(SoError::InvalidInput(format!(
                        "CpdCost::LinearTrend requires 1D data (ncols == 1), got {d}"
                    )));
                }
                let col: Vec<f64> = (0..n).map(|i| data[(i, 0)]).collect();
                let mu = accurate_mean(&col)?;
                let mut diff_sq = NeumaierSum::new();
                for i in 0..(n - 1) {
                    let dv = col[i + 1] - col[i];
                    diff_sq.add(dv * dv);
                }
                let sigma2_diff = diff_sq.sum() / ((2 * (n - 1)) as f64);
                let ic_scale = if sigma2_diff > 1e-15 {
                    sigma2_diff
                } else {
                    1.0
                };
                let p_y = PrefixDd::from_iter(col.iter().map(|&v| v - mu), n);
                let p_iy = PrefixDd::from_iter(
                    col.iter().enumerate().map(|(i, &v)| (i as f64) * (v - mu)),
                    n,
                );
                let p_yy = PrefixDd::from_iter(
                    col.iter().map(|&v| {
                        let c = v - mu;
                        c * c
                    }),
                    n,
                );
                Ok((Self::LinearTrend { p_y, p_iy, p_yy }, 2, 2, ic_scale))
            }

            CpdCost::RbfKernel {
                gamma,
                clip_exponent,
                nystrom_threshold,
                nystrom_rank,
            } => {
                let g = match gamma {
                    Some(v) => {
                        validate_positive("CpdCost::RbfKernel::gamma", v)?;
                        v
                    }
                    None => median_heuristic_gamma(data),
                };

                if n <= nystrom_threshold {
                    let stride = n + 1;
                    let mut prefix_2d = vec![0.0_f64; stride * stride];
                    for i in 0..n {
                        let mut row_sum = 0.0_f64;
                        for j in 0..n {
                            let kij = if i == j {
                                1.0
                            } else {
                                rbf_kernel_entry(data, i, j, g, clip_exponent)
                            };
                            row_sum += kij;
                            prefix_2d[(i + 1) * stride + (j + 1)] =
                                prefix_2d[i * stride + (j + 1)] + row_sum;
                        }
                    }
                    Ok((Self::RbfExact { n, prefix_2d }, 1, d, 1.0))
                } else {
                    let rank = nystrom_rank.clamp(1, n);
                    let landmarks: Vec<usize> = (0..rank)
                        .map(|k| ((k * (n - 1)) / rank.saturating_sub(1).max(1)).min(n - 1))
                        .collect();

                    let c_mat = Mat::from_fn(n, rank, |i, l| {
                        let j = landmarks[l];
                        if i == j {
                            1.0
                        } else {
                            rbf_kernel_entry(data, i, j, g, clip_exponent)
                        }
                    });
                    let mut w_mat = Mat::from_fn(rank, rank, |a, b| {
                        if a == b {
                            1.0
                        } else {
                            rbf_kernel_entry(data, landmarks[a], landmarks[b], g, clip_exponent)
                        }
                    });
                    symmetrize(&mut w_mat)?;
                    let eig = SymEigSolver::factor(w_mat.as_ref())?;
                    let evals = eig.eigenvalues();
                    let evecs = eig.eigenvectors();
                    let max_ev = evals.last().copied().unwrap_or(1.0).max(1e-12);
                    let cutoff = 1e-12 * max_ev;
                    let kept: Vec<usize> = (0..rank).filter(|&k| evals[k] > cutoff).collect();
                    let r_eff = kept.len().max(1);

                    let u_inv_sqrt = Mat::from_fn(rank, r_eff, |row, col_idx| {
                        if kept.is_empty() {
                            if row == col_idx { 1.0 } else { 0.0 }
                        } else {
                            let k = kept[col_idx];
                            evecs[(row, k)] / evals[k].sqrt()
                        }
                    });
                    let psi = mat_mul(c_mat.as_ref(), u_inv_sqrt.as_ref())?;
                    let mut p_feat = Vec::with_capacity(r_eff);
                    for c in 0..r_eff {
                        p_feat.push(PrefixDd::from_iter((0..n).map(|i| psi[(i, c)]), n));
                    }
                    let p_norm_sq = PrefixDd::from_iter(
                        (0..n).map(|i| {
                            let mut s = 0.0_f64;
                            for c in 0..r_eff {
                                let v = psi[(i, c)];
                                s += v * v;
                            }
                            s
                        }),
                        n,
                    );
                    Ok((Self::RbfNystrom { p_feat, p_norm_sq }, 1, d, 1.0))
                }
            }

            CpdCost::Rank => {
                let half_n1 = 0.5 * ((n + 1) as f64);
                let mut r_mat = Mat::<f64>::zeros(n, d);
                for j in 0..d {
                    let col: Vec<f64> = (0..n).map(|i| data[(i, j)]).collect();
                    let ranks = average_ranks_1based(&col);
                    for i in 0..n {
                        r_mat[(i, j)] = ranks[i] - half_n1;
                    }
                }
                let rtr = gram_xtx(r_mat.as_ref())?;
                let nf = n as f64;
                let mut sigma_r = Mat::from_fn(d, d, |a, b| rtr[(a, b)] / nf);
                symmetrize(&mut sigma_r)?;

                let eig = SymEigSolver::factor(sigma_r.as_ref())?;
                let evals = eig.eigenvalues();
                let evecs = eig.eigenvectors();
                let max_ev = evals.last().copied().unwrap_or(0.0);
                let cutoff = 1e-12 * max_ev.max(1.0);
                let kept: Vec<usize> = (0..d).filter(|&k| evals[k] > cutoff).collect();
                let d_eff = kept.len();

                let mut p_white = Vec::with_capacity(d_eff);
                if d_eff > 0 {
                    let l_mat = Mat::from_fn(d, d_eff, |row, idx| {
                        let k = kept[idx];
                        evecs[(row, k)] / evals[k].sqrt()
                    });
                    let white = mat_mul(r_mat.as_ref(), l_mat.as_ref())?;
                    for c in 0..d_eff {
                        p_white.push(PrefixDd::from_iter((0..n).map(|i| white[(i, c)]), n));
                    }
                }
                Ok((Self::Rank { p_white }, 1, d, 1.0))
            }
        }
    }

    /// Evaluate segment cost $C(y_{s:t})$ on half-open interval $[s, t)$.
    fn segment_cost(&self, s: usize, t: usize) -> SoResult<f64> {
        let m = (t - s) as f64;
        match self {
            Self::L2 { p_sum, p_sq } => {
                let sq = p_sq.range_sum(s, t);
                let mut sum_sq = 0.0_f64;
                for ps in p_sum {
                    let sj = ps.range_sum(s, t);
                    sum_sq += sj * sj;
                }
                Ok((sq - sum_sq / m).max(0.0))
            }
            Self::Normal1d {
                p_sum,
                p_sq,
                var_floor,
            } => {
                let sj = p_sum.range_sum(s, t);
                let sq = p_sq.range_sum(s, t);
                let sse = (sq - (sj * sj) / m).max(0.0);
                let var = sse / m + *var_floor;
                Ok(m * var.ln())
            }
            Self::NormalMd {
                d,
                p_sum,
                p_outer,
                var_floor,
            } => {
                let dim = *d;
                let mut means = vec![0.0_f64; dim];
                for j in 0..dim {
                    means[j] = p_sum[j].range_sum(s, t) / m;
                }
                let mut cov = Mat::<f64>::zeros(dim, dim);
                let mut idx = 0usize;
                for a in 0..dim {
                    for b in a..dim {
                        let v = p_outer[idx].range_sum(s, t) / m - means[a] * means[b];
                        let val = if a == b { v.max(0.0) + *var_floor } else { v };
                        cov[(a, b)] = val;
                        cov[(b, a)] = val;
                        idx += 1;
                    }
                }
                let chol = CholeskySolver::factor(cov.as_ref())?;
                Ok(m * chol.log_det())
            }
            Self::Poisson { p_sum } => {
                let sum_y = p_sum.range_sum(s, t);
                if sum_y <= 0.0 {
                    Ok(0.0)
                } else {
                    Ok(2.0 * sum_y * (1.0 - (sum_y / m).ln()))
                }
            }
            Self::LinearTrend { p_y, p_iy, p_yy } => {
                let sy = p_y.range_sum(s, t);
                let siy = p_iy.range_sum(s, t);
                let syy_raw = p_yy.range_sum(s, t);
                let syy = (syy_raw - (sy * sy) / m).max(0.0);
                if t - s <= 2 {
                    return Ok(0.0);
                }
                let stt = m * (m * m - 1.0) / 12.0;
                let t_bar = 0.5 * ((s + t - 1) as f64);
                let sty = siy - t_bar * sy;
                Ok((syy - (sty * sty) / stt).max(0.0))
            }
            Self::RbfExact { n, prefix_2d } => {
                let stride = n + 1;
                let block_sum = prefix_2d[t * stride + t] - 2.0 * prefix_2d[s * stride + t]
                    + prefix_2d[s * stride + s];
                Ok((m - block_sum / m).max(0.0))
            }
            Self::RbfNystrom { p_feat, p_norm_sq } => {
                let diag_sum = p_norm_sq.range_sum(s, t);
                let mut sum_sq = 0.0_f64;
                for pf in p_feat {
                    let sc = pf.range_sum(s, t);
                    sum_sq += sc * sc;
                }
                Ok((diag_sum - sum_sq / m).max(0.0))
            }
            Self::Rank { p_white } => {
                if p_white.is_empty() {
                    return Ok(0.0);
                }
                let mut sum_sq = 0.0_f64;
                for pw in p_white {
                    let sc = pw.range_sum(s, t);
                    sum_sq += sc * sc;
                }
                Ok(-sum_sq / m)
            }
        }
    }
}

fn rbf_kernel_entry(
    data: MatRef<'_, f64>,
    i: usize,
    j: usize,
    gamma: f64,
    clip_exponent: bool,
) -> f64 {
    let d = data.ncols();
    let mut d2 = 0.0_f64;
    for c in 0..d {
        let diff = data[(i, c)] - data[(j, c)];
        d2 += diff * diff;
    }
    let arg = if clip_exponent {
        (gamma * d2).clamp(1e-2, 1e2)
    } else {
        gamma * d2
    };
    (-arg).exp()
}

fn median_heuristic_gamma(data: MatRef<'_, f64>) -> f64 {
    let n = data.nrows();
    let d = data.ncols();
    let sample_n = n.min(200);
    let idxs: Vec<usize> = (0..sample_n)
        .map(|k| ((k * (n - 1)) / sample_n.saturating_sub(1).max(1)).min(n - 1))
        .collect();
    let mut dists = Vec::with_capacity(sample_n * (sample_n.saturating_sub(1)) / 2);
    for a in 0..sample_n {
        for b in (a + 1)..sample_n {
            let mut d2 = 0.0_f64;
            for c in 0..d {
                let diff = data[(idxs[a], c)] - data[(idxs[b], c)];
                d2 += diff * diff;
            }
            if d2 > 0.0 {
                dists.push(d2);
            }
        }
    }
    if dists.is_empty() {
        return 1.0;
    }
    dists.sort_unstable_by(f64::total_cmp);
    let m = dists.len();
    let med = if m.is_multiple_of(2) {
        0.5 * (dists[m / 2 - 1] + dists[m / 2])
    } else {
        dists[m / 2]
    };
    if med > 1e-15 { 1.0 / med } else { 1.0 }
}

fn resolve_penalty(
    penalty: CpdPenalty,
    p_seg: usize,
    n: usize,
    ic_scale: f64,
) -> SoResult<(f64, bool)> {
    let ln_n = (n as f64).ln();
    let k_p = (p_seg + 1) as f64;
    match penalty {
        CpdPenalty::Aic => Ok((ic_scale * 2.0 * k_p, false)),
        CpdPenalty::Bic => Ok((ic_scale * k_p * ln_n, false)),
        CpdPenalty::Mbic => Ok((ic_scale * ((p_seg + 2) as f64) * ln_n, true)),
        CpdPenalty::Manual(b) => {
            if !b.is_finite() || b < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "CpdPenalty::Manual must be finite and >= 0, got {b}"
                )));
            }
            Ok((b, false))
        }
    }
}

// ============================================================================
// PELT (Killick, Fearnhead & Eckley 2012) + Exact Horizon-Aware Mbic Pruning
// ============================================================================

/// Exact Pruned Exact Linear Time (PELT) offline changepoint detection.
///
/// Guarantees 100% global DP optimality across all 6 [`CpdCost`] families and all 4
/// [`CpdPenalty`] rules, including the exact horizon-aware pruning constant
/// $K_{\text{MBIC}}(s, t) = -\ln\max(1, \frac{(t-s)(n-t)}{n-s})$ for [`CpdPenalty::Mbic`].
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
/// [`SoError::NonFiniteInput`].
pub fn pelt_detect(
    data: MatRef<'_, f64>,
    cost: CpdCost,
    penalty: CpdPenalty,
    min_size: usize,
) -> SoResult<ChangepointResult> {
    let n = data.nrows();
    let d = data.ncols();
    let (prepared, cost_min_size, p_seg, ic_scale) = PreparedCost::build(data, cost)?;
    let l_min = min_size.max(cost_min_size);
    if n < l_min {
        return Err(SoError::InsufficientObservations {
            context: "pelt_detect min_size".to_owned(),
            required: l_min,
            actual: n,
        });
    }
    let (beta, is_mbic) = resolve_penalty(penalty, p_seg, n, ic_scale)?;

    let mut f = vec![f64::INFINITY; n + 1];
    let mut prev = vec![0usize; n + 1];
    f[0] = -beta;

    let mut candidates: Vec<usize> = Vec::with_capacity(64);
    let mut next_candidates: Vec<usize> = Vec::with_capacity(64);
    let mut cand_costs: Vec<f64> = Vec::with_capacity(64);
    candidates.push(0);

    for t in l_min..=n {
        let mut best_val = f64::INFINITY;
        let mut best_s = 0usize;
        cand_costs.clear();

        for &s in &candidates {
            if t - s < l_min {
                cand_costs.push(f64::INFINITY);
                continue;
            }
            let base_c = prepared.segment_cost(s, t)?;
            let seg_c = if is_mbic {
                base_c + ic_scale * ((t - s) as f64).ln()
            } else {
                base_c
            };
            cand_costs.push(seg_c);
            let total = f[s] + seg_c + beta;
            if total < best_val {
                best_val = total;
                best_s = s;
            }
        }
        f[t] = best_val;
        prev[t] = best_s;

        // Exact PELT pruning step.
        next_candidates.clear();
        for (&s, &seg_c) in candidates.iter().zip(cand_costs.iter()) {
            if t - s < l_min {
                next_candidates.push(s);
                continue;
            }
            let k_prune = if is_mbic && t < n {
                let ratio = (((t - s) as f64) * ((n - t) as f64)) / ((n - s) as f64);
                -ic_scale * ratio.max(1.0).ln()
            } else {
                0.0
            };
            if f[s] + seg_c + k_prune <= f[t] {
                next_candidates.push(s);
            }
        }
        if t + l_min <= n {
            next_candidates.push(t);
        }
        std::mem::swap(&mut candidates, &mut next_candidates);
    }

    // Backtrack interior changepoints.
    let mut changepoints = Vec::new();
    let mut cur = n;
    while cur > 0 {
        let s = prev[cur];
        if s > 0 {
            changepoints.push(s);
        }
        if s == cur {
            break;
        }
        cur = s;
    }
    changepoints.reverse();

    let total_cost = if is_mbic {
        f[n] - ic_scale * (n as f64).ln()
    } else {
        f[n]
    };

    Ok(ChangepointResult {
        changepoints,
        total_cost,
        penalty_value: beta,
        n_obs: n,
        n_dims: d,
    })
}

// ============================================================================
// Binary Segmentation (Max-Heap Greedy Splitting)
// ============================================================================

#[derive(Clone, Copy)]
struct HeapSplit {
    gain: f64,
    start: usize,
    end: usize,
    split: usize,
    left_cost: f64,
    right_cost: f64,
}

impl PartialEq for HeapSplit {
    fn eq(&self, other: &Self) -> bool {
        self.gain.to_bits() == other.gain.to_bits()
            && self.start == other.start
            && self.end == other.end
            && self.split == other.split
    }
}

impl Eq for HeapSplit {}

impl PartialOrd for HeapSplit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapSplit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| other.split.cmp(&self.split))
    }
}

fn best_segment_split(
    prepared: &PreparedCost,
    start: usize,
    end: usize,
    seg_cost: f64,
    l_min: usize,
    is_mbic: bool,
    ic_scale: f64,
) -> SoResult<Option<HeapSplit>> {
    if end - start < 2 * l_min {
        return Ok(None);
    }
    let mut best: Option<HeapSplit> = None;
    for t in (start + l_min)..=(end - l_min) {
        let mut lc = prepared.segment_cost(start, t)?;
        let mut rc = prepared.segment_cost(t, end)?;
        if is_mbic {
            lc += ic_scale * ((t - start) as f64).ln();
            rc += ic_scale * ((end - t) as f64).ln();
        }
        let gain = seg_cost - (lc + rc);
        let better = match best {
            None => true,
            Some(prev) => gain > prev.gain,
        };
        if better {
            best = Some(HeapSplit {
                gain,
                start,
                end,
                split: t,
                left_cost: lc,
                right_cost: rc,
            });
        }
    }
    Ok(best)
}

/// Binary Segmentation offline changepoint detection ($O(n \log(K + 1))$).
///
/// Repeatedly splits the active segment offering the largest cost reduction $G(s, e) > \beta$
/// until no split exceeds `penalty` or `max_bkps` splits have been found.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
/// [`SoError::NonFiniteInput`].
pub fn binseg_detect(
    data: MatRef<'_, f64>,
    cost: CpdCost,
    penalty: CpdPenalty,
    min_size: usize,
    max_bkps: Option<usize>,
) -> SoResult<ChangepointResult> {
    let n = data.nrows();
    let d = data.ncols();
    let (prepared, cost_min_size, p_seg, ic_scale) = PreparedCost::build(data, cost)?;
    let l_min = min_size.max(cost_min_size);
    if n < l_min {
        return Err(SoError::InsufficientObservations {
            context: "binseg_detect min_size".to_owned(),
            required: l_min,
            actual: n,
        });
    }
    let (beta, is_mbic) = resolve_penalty(penalty, p_seg, n, ic_scale)?;

    let mut full_cost = prepared.segment_cost(0, n)?;
    if is_mbic {
        full_cost += ic_scale * (n as f64).ln();
    }
    let mut total_cost = full_cost;
    let mut heap = BinaryHeap::new();
    if let Some(cand) = best_segment_split(&prepared, 0, n, full_cost, l_min, is_mbic, ic_scale)? {
        heap.push(cand);
    }

    let cap = max_bkps.unwrap_or(usize::MAX);
    let mut changepoints = Vec::new();

    while changepoints.len() < cap {
        let Some(top) = heap.pop() else {
            break;
        };
        if top.gain <= beta {
            break;
        }
        changepoints.push(top.split);
        total_cost = total_cost - top.gain + beta;

        if let Some(left) = best_segment_split(
            &prepared,
            top.start,
            top.split,
            top.left_cost,
            l_min,
            is_mbic,
            ic_scale,
        )? {
            heap.push(left);
        }
        if let Some(right) = best_segment_split(
            &prepared,
            top.split,
            top.end,
            top.right_cost,
            l_min,
            is_mbic,
            ic_scale,
        )? {
            heap.push(right);
        }
    }

    changepoints.sort_unstable();
    if is_mbic {
        total_cost -= ic_scale * (n as f64).ln();
    }

    Ok(ChangepointResult {
        changepoints,
        total_cost,
        penalty_value: beta,
        n_obs: n,
        n_dims: d,
    })
}

/// Kernel changepoint detection via exact RBF Gram prefix sums ($n \le n_{\text{nystrom}}$)
/// or Nyström explicit RKHS approximation ($n > n_{\text{nystrom}}$) with PELT pruning.
///
/// # Errors
///
/// Propagates errors from [`pelt_detect`].
pub fn kernel_cpd_detect(
    data: MatRef<'_, f64>,
    gamma: Option<f64>,
    penalty: CpdPenalty,
    min_size: usize,
    nystrom_threshold: usize,
    nystrom_rank: usize,
) -> SoResult<ChangepointResult> {
    pelt_detect(
        data,
        CpdCost::RbfKernel {
            gamma,
            clip_exponent: false,
            nystrom_threshold,
            nystrom_rank,
        },
        penalty,
        min_size,
    )
}

// ============================================================================
// BOCPD (Adams & MacKay 2007 / Fearnhead–Murphy Exact Log-Space Recursion)
// ============================================================================

/// Conjugate observation model for [`bocpd_detect`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case")]
pub enum BocpdModel {
    /// Normal-Inverse-Gamma conjugate prior for unknown mean and variance.
    NormalUnknownMeanVar {
        /// Prior mean $\mu_0$.
        mu0: f64,
        /// Prior precision weight $\kappa_0 > 0$.
        kappa0: f64,
        /// Prior Gamma shape $\alpha_0 > 0$.
        alpha0: f64,
        /// Prior Gamma rate $\beta_0 > 0$.
        beta0: f64,
    },
    /// Poisson–Gamma conjugate prior for non-negative integer count series.
    PoissonGamma {
        /// Prior Gamma shape $\alpha_0 > 0$.
        alpha0: f64,
        /// Prior Gamma rate $\beta_0 > 0$.
        beta0: f64,
    },
}

/// Output of [`bocpd_detect`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BocpdResult {
    /// MAP run length $\arg\max_r P(r_t = r \mid y_{0..=t})$ at each step $t$.
    pub map_run_lengths: Vec<usize>,
    /// Posterior changepoint probability $P(r_t = 0 \mid y_{0..=t})$ at each step $t$.
    pub changepoint_probs: Vec<f64>,
    /// Posterior expected run length $\mathbb{E}[r_t \mid y_{0..=t}]$ at each step $t$.
    pub expected_run_lengths: Vec<f64>,
    /// Indices $t \ge 1$ where `changepoint_probs[t] >= cp_threshold`.
    pub detected_changepoints: Vec<usize>,
    /// Total log marginal likelihood $\ln p(y_{0..T})$.
    pub log_evidence: f64,
}

#[derive(Clone, Copy)]
enum ConjugateState {
    Nig {
        mu: f64,
        kappa: f64,
        alpha: f64,
        beta: f64,
    },
    PoissonGamma {
        alpha: f64,
        beta: f64,
    },
}

impl ConjugateState {
    fn from_prior(model: BocpdModel) -> SoResult<Self> {
        match model {
            BocpdModel::NormalUnknownMeanVar {
                mu0,
                kappa0,
                alpha0,
                beta0,
            } => {
                if !mu0.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "mu0".to_owned(),
                        index: 0,
                    });
                }
                validate_positive("kappa0", kappa0)?;
                validate_positive("alpha0", alpha0)?;
                validate_positive("beta0", beta0)?;
                Ok(Self::Nig {
                    mu: mu0,
                    kappa: kappa0,
                    alpha: alpha0,
                    beta: beta0,
                })
            }
            BocpdModel::PoissonGamma { alpha0, beta0 } => {
                validate_positive("alpha0", alpha0)?;
                validate_positive("beta0", beta0)?;
                Ok(Self::PoissonGamma {
                    alpha: alpha0,
                    beta: beta0,
                })
            }
        }
    }

    fn log_pred(&self, y: f64) -> f64 {
        match *self {
            Self::Nig {
                mu,
                kappa,
                alpha,
                beta,
            } => {
                let nu = 2.0 * alpha;
                let sigma2 = (beta * (kappa + 1.0)) / (alpha * kappa);
                let diff = y - mu;
                lgamma(0.5 * (nu + 1.0))
                    - lgamma(0.5 * nu)
                    - 0.5 * (std::f64::consts::PI * nu * sigma2).ln()
                    - 0.5 * (nu + 1.0) * ((diff * diff) / (nu * sigma2)).ln_1p()
            }
            Self::PoissonGamma { alpha, beta } => {
                let y_u = y.round() as u64;
                lgamma(alpha + y) - lgamma(alpha) - ln_factorial(y_u)
                    + alpha * (beta / (beta + 1.0)).ln()
                    - y * (beta + 1.0).ln()
            }
        }
    }

    fn update(&self, y: f64) -> Self {
        match *self {
            Self::Nig {
                mu,
                kappa,
                alpha,
                beta,
            } => {
                let k_new = kappa + 1.0;
                let diff = y - mu;
                Self::Nig {
                    mu: (kappa * mu + y) / k_new,
                    kappa: k_new,
                    alpha: alpha + 0.5,
                    beta: beta + 0.5 * kappa * diff * diff / k_new,
                }
            }
            Self::PoissonGamma { alpha, beta } => Self::PoissonGamma {
                alpha: alpha + y,
                beta: beta + 1.0,
            },
        }
    }
}

/// Exact log-space Bayesian Online Changepoint Detection (`bocpd_detect`).
///
/// Uses the Fearnhead–Murphy–Adams convention where $r_t = 0$ denotes that $y_t$ is the first
/// observation of a new regime: initializes $t = 0$ directly as $\mathcal{A}_0 = \{(0, 0.0, \text{update}(\Theta_0, y_0))\}$
/// and runs the exact log-space growth/changepoint recursion for $t = 1, \dots, T-1$ with
/// active run-length pruning at `prune_tol` (never pruning $r = 0$ or the MAP run length)
/// and exact renormalization at every step.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
/// [`SoError::NonFiniteInput`].
pub fn bocpd_detect(
    y: &[f64],
    model: BocpdModel,
    hazard: f64,
    prune_tol: f64,
    cp_threshold: f64,
) -> SoResult<BocpdResult> {
    if y.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "bocpd_detect".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    validate_finite_slice("bocpd_detect::y", y)?;
    if !hazard.is_finite() || hazard <= 0.0 || hazard >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "bocpd_detect hazard must lie in (0, 1), got {hazard}"
        )));
    }
    if !prune_tol.is_finite() || prune_tol < 0.0 || prune_tol >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "bocpd_detect prune_tol must lie in [0, 1), got {prune_tol}"
        )));
    }
    if !cp_threshold.is_finite() || !(0.0..=1.0).contains(&cp_threshold) {
        return Err(SoError::InvalidInput(format!(
            "bocpd_detect cp_threshold must lie in [0, 1], got {cp_threshold}"
        )));
    }

    if matches!(model, BocpdModel::PoissonGamma { .. }) {
        for (idx, &v) in y.iter().enumerate() {
            if v < 0.0 || (v - v.round()).abs() > 1e-9 {
                return Err(SoError::InvalidInput(format!(
                    "bocpd_detect PoissonGamma requires non-negative integer counts, got {v} at index {idx}"
                )));
            }
        }
    }

    let prior = ConjugateState::from_prior(model)?;
    let log_h = hazard.ln();
    let log_1m_h = log1mexp(log_h);
    let log_prune = if prune_tol == 0.0 {
        f64::NEG_INFINITY
    } else {
        prune_tol.ln()
    };

    let t_len = y.len();
    let mut map_run_lengths = Vec::with_capacity(t_len);
    let mut changepoint_probs = Vec::with_capacity(t_len);
    let mut expected_run_lengths = Vec::with_capacity(t_len);
    let mut detected_changepoints = Vec::new();

    // Exact t = 0 initialization: A_0 = {(0, 0.0, update(Theta_0, y_0))}.
    let mut log_evidence = prior.log_pred(y[0]);
    let mut active: Vec<(usize, f64, ConjugateState)> = vec![(0, 0.0, prior.update(y[0]))];
    map_run_lengths.push(0);
    changepoint_probs.push(1.0);
    expected_run_lengths.push(0.0);

    let mut next_active: Vec<(usize, f64, ConjugateState)> = Vec::new();
    let mut log_weights_buf: Vec<f64> = Vec::new();
    let mut prev_map_r = 0usize;

    for (t, &yt) in y.iter().enumerate().skip(1) {
        next_active.clear();
        log_weights_buf.clear();

        // Changepoint branch r = 0: y_t drawn from fresh prior Theta_0.
        let cp_mass_terms: Vec<f64> = active.iter().map(|&(_, lw, _)| lw + log_h).collect();
        let log_cp_unnorm = prior.log_pred(yt) + logsumexp(&cp_mass_terms);
        next_active.push((0, log_cp_unnorm, prior.update(yt)));
        log_weights_buf.push(log_cp_unnorm);

        // Growth branches r -> r + 1.
        for &(r, lw, state) in &active {
            let lp = state.log_pred(yt);
            let growth_lw = lw + lp + log_1m_h;
            next_active.push((r + 1, growth_lw, state.update(yt)));
            log_weights_buf.push(growth_lw);
        }

        let log_z = logsumexp(&log_weights_buf);
        log_evidence += log_z;

        let mut map_r = 0usize;
        let mut map_lw = f64::NEG_INFINITY;
        for entry in &mut next_active {
            entry.1 -= log_z;
            if entry.1 > map_lw {
                map_lw = entry.1;
                map_r = entry.0;
            }
        }

        // Prune negligible run lengths while never pruning r = 0 or MAP r*.
        active.clear();
        log_weights_buf.clear();
        for &(r, lw, state) in &next_active {
            if r == 0 || r == map_r || lw >= log_prune {
                active.push((r, lw, state));
                log_weights_buf.push(lw);
            }
        }
        let renorm = logsumexp(&log_weights_buf);
        let mut cp_prob = 0.0_f64;
        let mut short_rl_mass = 0.0_f64;
        let mut exp_rl = NeumaierSum::new();
        for entry in &mut active {
            entry.1 -= renorm;
            let p = entry.1.exp();
            if entry.0 == 0 {
                cp_prob = p;
            }
            if entry.0 <= map_r {
                short_rl_mass += p;
            }
            exp_rl.add((entry.0 as f64) * p);
        }

        map_run_lengths.push(map_r);
        changepoint_probs.push(cp_prob);
        expected_run_lengths.push(exp_rl.sum());
        if cp_prob >= cp_threshold {
            if detected_changepoints.last().copied() != Some(t) {
                detected_changepoints.push(t);
            }
        } else if map_r < prev_map_r && short_rl_mass >= cp_threshold {
            let cp_loc = t - map_r;
            if cp_loc > 0 && !detected_changepoints.contains(&cp_loc) {
                detected_changepoints.push(cp_loc);
            }
        }
        prev_map_r = map_r;
    }
    detected_changepoints.sort_unstable();

    Ok(BocpdResult {
        map_run_lengths,
        changepoint_probs,
        expected_run_lengths,
        detected_changepoints,
        log_evidence,
    })
}
