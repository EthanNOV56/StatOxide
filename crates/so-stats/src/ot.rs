//! Two-sample distributional distances, kernel two-sample tests, and Optimal Transport:
//!
//! - Exact $O((n + m)\log(n + m))$ cancellation-free 1D Cramér [`energy_distance_1d`] and
//!   general $d$-dimensional permutation [`energy_distance_test`] (`scipy.stats.energy_distance`
//!   & R `energy::eqdist.etest` parity).
//! - Unbiased Maximum Mean Discrepancy [`mmd_u2`] and [`mmd_test`] (Gretton et al. 2012)
//!   with [`MmdKernel`] (`Rbf`, `Laplacian`, `Polynomial`), fast permutation null, and exact
//!   Gretton Gamma moment-matching null.
//! - Exact $O((n + m)\log(n + m))$ co-monotone [`wasserstein_1d`] ($W_p$ for any $p \ge 1$,
//!   weighted or unweighted; `scipy.stats.wasserstein_distance` & Python `POT` parity).
//! - Stabilized log-domain [`sinkhorn_ot`] and Feydy debiased [`sinkhorn_divergence`]
//!   (`POT` `ot.sinkhorn(..., method = "sinkhorn_log")` parity with consistent zero-mass atom
//!   masking and convergence diagnostics).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_empty, validate_non_negative,
    validate_positive,
};
use so_linalg::vml::{vml_exp_into, vml_sqrt_into};
use so_linalg::{Mat, MatRef, mat_mul_t, validate_finite_mat};
use so_special::{NeumaierSum, gammaincc};

use crate::descriptive::validate_finite_scalar;

/// Domain tag for deterministic energy-distance permutation streams (`"ENRG"`).
const ENERGY_PERM_DOMAIN: u64 = 0x454E_5247;
/// Domain tag for deterministic MMD permutation streams (`"MMD2"`).
const MMD_PERM_DOMAIN: u64 = 0x4D4D_4432;
/// Minimum scalar-work threshold before spawning Rayon parallel permutation loops.
const PERM_PAR_WORK_THRESHOLD: usize = 100_000;

// ============================================================================
// Internal Roofline Primitives (BLAS-3 Pairwise Distances, O(M) Median, VML)
// ============================================================================

/// Compute centered pooled matrix $Z \in \mathbb{R}^{(n+m) \times d}$ and its BLAS-3 Gram matrix
/// $G = Z Z^\top$, then extract upper-triangle pairwise squared Euclidean distances
/// $\|z_r - z_c\|_2^2 \ge 0$ for all $0 \le r < c < n + m$ into a contiguous vector.
///
/// Centering $Z$ by column means before squaring is invariant for Euclidean distances and
/// eliminates catastrophic cancellation in $\|z_r\|^2 + \|z_c\|^2 - 2 z_r^\top z_c$ under
/// large mean shifts.
fn pooled_sq_dists_upper(x: MatRef<'_, f64>, y: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let m = y.nrows();
    let d = x.ncols();
    let n_tot = n + m;
    let inv_n = 1.0 / (n_tot as f64);

    let mut col_means = vec![0.0_f64; d];
    for (col, slot) in col_means.iter_mut().enumerate() {
        let mut acc = NeumaierSum::new();
        for i in 0..n {
            acc.add(x[(i, col)]);
        }
        for j in 0..m {
            acc.add(y[(j, col)]);
        }
        *slot = acc.sum() * inv_n;
    }

    let z = Mat::from_fn(n_tot, d, |r, col| {
        let v = if r < n { x[(r, col)] } else { y[(r - n, col)] };
        v - col_means[col]
    });
    let gram = mat_mul_t(z.as_ref(), z.as_ref())?;
    let norms_sq: Vec<f64> = (0..n_tot).map(|r| gram[(r, r)]).collect();

    let n_pairs = n_tot * (n_tot - 1) / 2;
    let mut sq_upper = Vec::with_capacity(n_pairs);
    for r in 0..n_tot {
        let nr = norms_sq[r];
        for (c, &nc) in norms_sq.iter().enumerate().skip(r + 1) {
            sq_upper.push((nr + nc - 2.0 * gram[(r, c)]).max(0.0));
        }
    }
    Ok(sq_upper)
}

/// Compute exact `R7` median of strictly positive values in `vals` in $O(M)$ time via
/// `select_nth_unstable_by`. When `take_sqrt == true`, returns the `R7` median of
/// `sqrt(v)` without evaluating `sqrt` on the full slice (only 1 or 2 scalar `sqrt` calls).
fn median_r7_positive(mut vals: Vec<f64>, take_sqrt: bool) -> f64 {
    let len = vals.len();
    if len == 0 {
        return 1.0;
    }
    let lo = (len - 1) / 2;
    let hi = len / 2;
    let (_, lo_val_ref, right) = vals.select_nth_unstable_by(lo, f64::total_cmp);
    let lo_val = *lo_val_ref;
    let med = if lo == hi {
        if take_sqrt { lo_val.sqrt() } else { lo_val }
    } else {
        let hi_val = right.iter().copied().fold(f64::INFINITY, f64::min);
        if take_sqrt {
            0.5 * (lo_val.sqrt() + hi_val.sqrt())
        } else {
            0.5 * (lo_val + hi_val)
        }
    };
    med.max(1e-12)
}

/// Reusable $O(k)$ partial Fisher–Yates subset sampler that restores `pool` to `0..n_tot`
/// after each draw so every replicate consumes bit-identical RNG draws with zero per-replicate
/// allocations.
struct SubsetSampler {
    pool: Vec<usize>,
    swaps: Vec<usize>,
}

impl SubsetSampler {
    fn new(n_tot: usize, k: usize) -> Self {
        Self {
            pool: (0..n_tot).collect(),
            swaps: vec![0usize; k],
        }
    }

    #[inline]
    fn sample_and_eval<F>(&mut self, rng: &mut SoRng, k: usize, mut eval: F) -> usize
    where
        F: FnMut(&[usize]) -> usize,
    {
        let n = self.pool.len();
        for i in 0..k {
            let j = if let Ok(offset) = rng.gen_range_usize(n - i) {
                i + offset
            } else {
                i
            };
            self.swaps[i] = j;
            self.pool.swap(i, j);
        }
        let res = eval(&self.pool[..k]);
        for i in (0..k).rev() {
            let j = self.swaps[i];
            self.pool.swap(i, j);
        }
        res
    }
}

/// SIMD VML-accelerated log-sum-exp over `src` using caller-owned scratch `exp_buf`
/// (same length as `src`).
#[inline]
fn logsumexp_vml(src: &mut [f64], exp_buf: &mut [f64]) -> SoResult<f64> {
    let mut max_v = f64::NEG_INFINITY;
    for &v in src.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return Ok(max_v);
    }
    for v in src.iter_mut() {
        *v -= max_v;
    }
    vml_exp_into(src, exp_buf)?;
    let mut sum = 0.0_f64;
    for &v in exp_buf.iter() {
        sum += v;
    }
    Ok(max_v + sum.ln())
}

// ============================================================================
// 1. Energy Distance (1D Exact Cramer Integral & d-D Permutation Test)
// ============================================================================

/// Normalize optional non-negative weights (filtering zero-weight atoms) into `(val, weight)`
/// pairs sorted ascending by `val`, summing to `1.0`.
fn prepare_sorted_weighted_1d(
    context: &str,
    name: &str,
    values: &[f64],
    weights: Option<&[f64]>,
) -> SoResult<Vec<(f64, f64)>> {
    validate_non_empty(name, values)?;
    validate_finite_slice(name, values)?;

    let mut pairs = Vec::with_capacity(values.len());
    match weights {
        None => {
            let w = 1.0 / (values.len() as f64);
            for &v in values {
                pairs.push((v, w));
            }
        }
        Some(ws) => {
            if ws.len() != values.len() {
                return Err(SoError::DimensionMismatch {
                    context: format!("{context} {name}_weights"),
                    expected: values.len(),
                    actual: ws.len(),
                });
            }
            validate_finite_slice("weights", ws)?;
            let mut sum_w = NeumaierSum::new();
            for (idx, &w) in ws.iter().enumerate() {
                if w < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: negative weight {w} at index {idx}"
                    )));
                }
                if w > 0.0 {
                    sum_w.add(w);
                }
            }
            let total = sum_w.sum();
            if total <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: {name}_weights must have strictly positive sum"
                )));
            }
            let inv_tot = 1.0 / total;
            for (&v, &w) in values.iter().zip(ws.iter()) {
                if w > 0.0 {
                    pairs.push((v, w * inv_tot));
                }
            }
        }
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    Ok(pairs)
}

/// Evaluate squared 1D energy distance $\mathcal{E}_{n,m} = 2 \int (F(x) - G(x))^2 dx$
/// from already-sorted `(value, normalized_weight)` arrays in $O(n + m)$ time.
fn energy_sq_1d_sorted(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let na = a.len();
    let nb = b.len();
    let mut i = 0usize;
    let mut j = 0usize;
    let mut f_cum = 0.0_f64;
    let mut g_cum = 0.0_f64;
    let mut prev_z = a[0].0.min(b[0].0);
    let mut acc = NeumaierSum::new();

    while i < na || j < nb {
        let take_a = if j == nb {
            true
        } else if i == na {
            false
        } else {
            a[i].0 <= b[j].0
        };
        let (z, wa, wb) = if take_a {
            let p = a[i];
            i += 1;
            (p.0, p.1, 0.0)
        } else {
            let p = b[j];
            j += 1;
            (p.0, 0.0, p.1)
        };
        let dz = z - prev_z;
        if dz > 0.0 {
            let d = f_cum - g_cum;
            acc.add(d * d * dz);
        }
        f_cum += wa;
        g_cum += wb;
        prev_z = z;
    }

    (2.0 * acc.sum()).max(0.0)
}

/// Fast-path unweighted 1D energy distance operating directly on sorted `f64` slices
/// (halves sort memory bandwidth relative to `(f64, f64)` pairs).
fn energy_sq_1d_unweighted(u: &[f64], v: &[f64]) -> SoResult<f64> {
    validate_non_empty("u", u)?;
    validate_non_empty("v", v)?;
    validate_finite_slice("u", u)?;
    validate_finite_slice("v", v)?;

    let mut a = u.to_vec();
    let mut b = v.to_vec();
    a.sort_unstable_by(f64::total_cmp);
    b.sort_unstable_by(f64::total_cmp);

    let na = a.len();
    let nb = b.len();
    let inv_a = 1.0 / (na as f64);
    let inv_b = 1.0 / (nb as f64);
    let mut i = 0usize;
    let mut j = 0usize;
    let mut prev_z = a[0].min(b[0]);
    let mut acc = NeumaierSum::new();

    while i < na || j < nb {
        let take_a = if j == nb {
            true
        } else if i == na {
            false
        } else {
            a[i] <= b[j]
        };
        let z = if take_a { a[i] } else { b[j] };
        let dz = z - prev_z;
        if dz > 0.0 {
            let d = (i as f64) * inv_a - (j as f64) * inv_b;
            acc.add(d * d * dz);
        }
        if take_a {
            i += 1;
        } else {
            j += 1;
        }
        prev_z = z;
    }
    Ok((2.0 * acc.sum()).max(0.0))
}

/// Compute the exact 1D Energy Distance $D_E = \sqrt{2 \int (F(x) - G(x))^2\,dx} \ge 0$
/// in $O((n + m)\log(n + m))$ time without cancellation (`scipy.stats.energy_distance` parity).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `u` or `v` is empty,
/// [`SoError::DimensionMismatch`] if weight lengths differ, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] on negative or zero-sum weights.
pub fn energy_distance_1d(
    u: &[f64],
    v: &[f64],
    u_weights: Option<&[f64]>,
    v_weights: Option<&[f64]>,
) -> SoResult<f64> {
    if u_weights.is_none() && v_weights.is_none() {
        return Ok(energy_sq_1d_unweighted(u, v)?.sqrt());
    }
    let a = prepare_sorted_weighted_1d("energy_distance_1d", "u", u, u_weights)?;
    let b = prepare_sorted_weighted_1d("energy_distance_1d", "v", v, v_weights)?;
    Ok(energy_sq_1d_sorted(&a, &b).sqrt())
}

/// Two-sample multivariate energy-distance permutation test result returned by
/// [`energy_distance_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyTestResult {
    /// Energy distance $D_E = \sqrt{\mathcal{E}_{n,m}} \ge 0$.
    pub energy_distance: f64,
    /// Squared energy statistic $\mathcal{E}_{n,m} = 2\mathbb{E}\|X - Y\| - \mathbb{E}\|X - X'\| - \mathbb{E}\|Y - Y'\|$.
    pub e_statistic: f64,
    /// Székely–Rizzo scaled test statistic $T_{n,m} = \frac{nm}{n + m} \mathcal{E}_{n,m}$.
    pub t_statistic: f64,
    /// Phipson–Smyth exact permutation $p$-value $(1 + \#\{T^{(b)} \ge T^{\mathrm{obs}}\}) / (B + 1)$.
    pub p_value: f64,
    /// Sample size $n$ of `x`.
    pub n_x: usize,
    /// Sample size $m$ of `y`.
    pub n_y: usize,
    /// Ambient dimension $d$.
    pub dim: usize,
    /// Number of permutation replicates $B$.
    pub n_permutations: usize,
}

/// Two-sample Székely–Rizzo energy-distance permutation test (`energy::eqdist.etest` parity).
///
/// Uses an $O(N \log N)$ sort-once + $O(N)$ per-permutation Cramér scan for $d = 1$, and
/// BLAS-3 + VML pooled Euclidean distance matrix with smaller-group $\binom{\min(n, m)}{2}$
/// per-permutation reduction for $d \ge 2$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if either matrix is empty, `n_permutations == 0`, or
/// `x.ncols() == 0`, [`SoError::DimensionMismatch`] if `x.ncols() != y.ncols()`, or
/// [`SoError::NonFiniteInput`] on non-finite matrix entries.
pub fn energy_distance_test(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    n_permutations: usize,
    seed: u64,
) -> SoResult<EnergyTestResult> {
    let n = x.nrows();
    let m = y.nrows();
    let d = x.ncols();
    if d == 0 || n == 0 || m == 0 {
        return Err(SoError::InvalidInput(
            "energy_distance_test: x and y must have >= 1 row and >= 1 column".to_owned(),
        ));
    }
    if y.ncols() != d {
        return Err(SoError::DimensionMismatch {
            context: "energy_distance_test columns".to_owned(),
            expected: d,
            actual: y.ncols(),
        });
    }
    if n_permutations == 0 {
        return Err(SoError::InvalidInput(
            "energy_distance_test: n_permutations must be >= 1".to_owned(),
        ));
    }
    validate_finite_mat("x", x)?;
    validate_finite_mat("y", y)?;

    let n_tot = n + m;
    let nf = n as f64;
    let mf = m as f64;
    let scale_t = (nf * mf) / (nf + mf);

    if d == 1 {
        let mut pooled: Vec<(f64, bool)> = Vec::with_capacity(n_tot);
        for i in 0..n {
            pooled.push((x[(i, 0)], true));
        }
        for j in 0..m {
            pooled.push((y[(j, 0)], false));
        }
        pooled.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let inv_n = 1.0 / nf;
        let inv_m = 1.0 / mf;
        let dz: Vec<f64> = pooled.windows(2).map(|w| w[1].0 - w[0].0).collect();

        let eval_mask = |is_x: &[bool]| -> f64 {
            let mut f_cum = 0.0_f64;
            let mut g_cum = 0.0_f64;
            let mut acc = 0.0_f64;
            for k in 0..(n_tot - 1) {
                if is_x[k] {
                    f_cum += inv_n;
                } else {
                    g_cum += inv_m;
                }
                let step = dz[k];
                if step > 0.0 {
                    let diff = f_cum - g_cum;
                    acc += diff * diff * step;
                }
            }
            (2.0 * acc).max(0.0)
        };

        let obs_mask: Vec<bool> = pooled.iter().map(|&(_, flag)| flag).collect();
        let e_obs = eval_mask(&obs_mask);
        let t_obs = scale_t * e_obs;
        let thresh = e_obs - 1e-14 * e_obs.abs();
        let small = n.min(m);
        let small_is_x = n <= m;

        let exceed: usize = if n_permutations.saturating_mul(n_tot) >= PERM_PAR_WORK_THRESHOLD {
            (0..n_permutations)
                .into_par_iter()
                .map_init(
                    || (SubsetSampler::new(n_tot, small), vec![!small_is_x; n_tot]),
                    |(sampler, mask), b| {
                        let mut rng = SoRng::replicate_stream(seed, ENERGY_PERM_DOMAIN, b as u64);
                        sampler.sample_and_eval(&mut rng, small, |sub| {
                            for &idx in sub {
                                mask[idx] = small_is_x;
                            }
                            let hit = usize::from(eval_mask(mask) >= thresh);
                            for &idx in sub {
                                mask[idx] = !small_is_x;
                            }
                            hit
                        })
                    },
                )
                .sum()
        } else {
            let mut sampler = SubsetSampler::new(n_tot, small);
            let mut mask = vec![!small_is_x; n_tot];
            let mut cnt = 0usize;
            for b in 0..n_permutations {
                let mut rng = SoRng::replicate_stream(seed, ENERGY_PERM_DOMAIN, b as u64);
                cnt += sampler.sample_and_eval(&mut rng, small, |sub| {
                    for &idx in sub {
                        mask[idx] = small_is_x;
                    }
                    let hit = usize::from(eval_mask(&mask) >= thresh);
                    for &idx in sub {
                        mask[idx] = !small_is_x;
                    }
                    hit
                });
            }
            cnt
        };

        let p_value = ((1 + exceed) as f64) / ((n_permutations + 1) as f64);
        return Ok(EnergyTestResult {
            energy_distance: e_obs.sqrt(),
            e_statistic: e_obs,
            t_statistic: t_obs,
            p_value,
            n_x: n,
            n_y: m,
            dim: d,
            n_permutations,
        });
    }

    // General d >= 2: BLAS-3 Gram squared distances + SIMD VML sqrt over upper triangle.
    let sq_upper = pooled_sq_dists_upper(x, y)?;
    let mut d_upper = vec![0.0_f64; sq_upper.len()];
    vml_sqrt_into(&sq_upper, &mut d_upper)?;

    let mut dist = vec![0.0_f64; n_tot * n_tot];
    let mut row_sums = vec![0.0_f64; n_tot];
    let mut u_idx = 0usize;
    for r in 0..n_tot {
        let r_base = r * n_tot;
        let mut rs_r = row_sums[r];
        for c in (r + 1)..n_tot {
            let dij = d_upper[u_idx];
            u_idx += 1;
            dist[r_base + c] = dij;
            dist[c * n_tot + r] = dij;
            rs_r += dij;
            row_sums[c] += dij;
        }
        row_sums[r] = rs_r;
    }
    let mut s_tot_acc = NeumaierSum::new();
    for &rs in &row_sums {
        s_tot_acc.add(rs);
    }
    let s_tot = s_tot_acc.sum();

    let small = n.min(m);
    let small_is_x = n <= m;
    let inv_nm = 2.0 / (nf * mf);
    let inv_n2 = 1.0 / (nf * nf);
    let inv_m2 = 1.0 / (mf * mf);

    let eval_small_subset = |subset: &[usize]| -> f64 {
        let mut s_aa = 0.0_f64;
        let mut r_a = 0.0_f64;
        for (idx_a, &a) in subset.iter().enumerate() {
            r_a += row_sums[a];
            let row = &dist[(a * n_tot)..(a * n_tot + n_tot)];
            let mut row_acc = 0.0_f64;
            for &b in &subset[(idx_a + 1)..] {
                row_acc += row[b];
            }
            s_aa += row_acc;
        }
        let saa = 2.0 * s_aa;
        let sab = r_a - saa;
        let sbb = s_tot - 2.0 * r_a + saa;
        let (sxx, syy) = if small_is_x { (saa, sbb) } else { (sbb, saa) };
        inv_nm * sab - inv_n2 * sxx - inv_m2 * syy
    };

    let obs_small: Vec<usize> = if small_is_x {
        (0..n).collect()
    } else {
        (n..n_tot).collect()
    };
    let e_obs = eval_small_subset(&obs_small);
    let t_obs = scale_t * e_obs;
    let thresh = e_obs - 1e-14 * e_obs.abs();

    let work = n_permutations.saturating_mul(small.saturating_mul(small) / 2);
    let exceed: usize = if work >= PERM_PAR_WORK_THRESHOLD {
        (0..n_permutations)
            .into_par_iter()
            .map_init(
                || SubsetSampler::new(n_tot, small),
                |sampler, b| {
                    let mut rng = SoRng::replicate_stream(seed, ENERGY_PERM_DOMAIN, b as u64);
                    sampler.sample_and_eval(&mut rng, small, |sub| {
                        usize::from(eval_small_subset(sub) >= thresh)
                    })
                },
            )
            .sum()
    } else {
        let mut sampler = SubsetSampler::new(n_tot, small);
        let mut cnt = 0usize;
        for b in 0..n_permutations {
            let mut rng = SoRng::replicate_stream(seed, ENERGY_PERM_DOMAIN, b as u64);
            cnt += sampler.sample_and_eval(&mut rng, small, |sub| {
                usize::from(eval_small_subset(sub) >= thresh)
            });
        }
        cnt
    };

    let p_value = ((1 + exceed) as f64) / ((n_permutations + 1) as f64);

    Ok(EnergyTestResult {
        energy_distance: e_obs.max(0.0).sqrt(),
        e_statistic: e_obs,
        t_statistic: t_obs,
        p_value,
        n_x: n,
        n_y: m,
        dim: d,
        n_permutations,
    })
}

// ============================================================================
// 2. Maximum Mean Discrepancy (Gretton et al. 2012)
// ============================================================================

/// Positive-definite kernel for Maximum Mean Discrepancy ([`mmd_u2`], [`mmd_test`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MmdKernel {
    /// Gaussian RBF kernel $\exp(-\|u - v\|_2^2 / (2\sigma^2))$.
    /// When `sigma` is `None`, uses the pooled pairwise Euclidean `R7` median bandwidth.
    Rbf {
        /// Optional kernel bandwidth $\sigma > 0$.
        sigma: Option<f64>,
    },
    /// Laplacian kernel $\exp(-\|u - v\|_1 / \sigma)$.
    /// When `sigma` is `None`, uses the pooled pairwise $\ell_1$ `R7` median bandwidth.
    Laplacian {
        /// Optional kernel bandwidth $\sigma > 0$.
        sigma: Option<f64>,
    },
    /// Polynomial kernel $(\gamma \langle u, v \rangle + \mathrm{coef0})^{\mathrm{degree}}$.
    Polynomial {
        /// Polynomial degree $d \ge 1$.
        degree: u32,
        /// Inner-product scale $\gamma > 0$.
        gamma: f64,
        /// Additive constant `coef0 >= 0`.
        coef0: f64,
    },
}

impl Default for MmdKernel {
    fn default() -> Self {
        Self::Rbf { sigma: None }
    }
}

/// Null-distribution calibration method for [`mmd_test`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum MmdNullMethod {
    /// Exact finite-sample permutation test using the unbiased $\mathrm{MMD}_u^2$ statistic.
    Permutation {
        /// Number of permutation replicates $B \ge 1$.
        n_permutations: usize,
        /// Deterministic PRNG seed.
        seed: u64,
    },
    /// Gretton et al. (2012) Gamma moment-matching null approximation on the scaled biased
    /// V-statistic $W_{\mathrm{obs}} = \frac{nm}{n+m}\mathrm{MMD}_b^2$.
    GammaApprox,
}

impl Default for MmdNullMethod {
    fn default() -> Self {
        Self::Permutation {
            n_permutations: 1_000,
            seed: 42,
        }
    }
}

/// Result of the two-sample kernel Maximum Mean Discrepancy test returned by [`mmd_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmdTestResult {
    /// Unbiased $\mathrm{MMD}_u^2$ estimate.
    pub mmd_u2: f64,
    /// Biased V-statistic $\mathrm{MMD}_b^2 \ge 0$.
    pub mmd_b2: f64,
    /// Test statistic (`mmd_u2` for `Permutation`, scaled $W_{\mathrm{obs}} = \frac{nm}{n+m}\mathrm{MMD}_b^2$ for `GammaApprox`).
    pub statistic: f64,
    /// Upper-tail $p$-value in `\[0, 1\]`.
    pub p_value: f64,
    /// Effective kernel bandwidth $\sigma$ (for `Rbf` / `Laplacian`; `None` for `Polynomial`).
    pub bandwidth: Option<f64>,
    /// Sample size $n$ of `x`.
    pub n_x: usize,
    /// Sample size $m$ of `y`.
    pub n_y: usize,
    /// Ambient dimension $d$.
    pub dim: usize,
    /// Null calibration method used.
    pub method: MmdNullMethod,
}

/// Scatter an upper-triangle vector into a symmetric $N \times N$ flat buffer with unit diagonal.
fn scatter_unit_diag_upper(n_tot: usize, upper: &[f64]) -> Vec<f64> {
    let mut kmat = vec![1.0_f64; n_tot * n_tot];
    let mut idx = 0usize;
    for r in 0..n_tot {
        let base = r * n_tot;
        for c in (r + 1)..n_tot {
            let val = upper[idx];
            idx += 1;
            kmat[base + c] = val;
            kmat[c * n_tot + r] = val;
        }
    }
    kmat
}

/// Build the pooled $N \times N$ kernel matrix and resolved bandwidth for `x` and `y`
/// using BLAS-3 Gram matrices, $O(N^2)$ `select_nth_unstable_by` median selection, and
/// SIMD VML `exp` over the upper triangle.
fn build_pooled_kernel_matrix(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    kernel: MmdKernel,
) -> SoResult<(Vec<f64>, Option<f64>)> {
    let n = x.nrows();
    let m = y.nrows();
    let d = x.ncols();
    let n_tot = n + m;

    match kernel {
        MmdKernel::Rbf { sigma } => {
            let mut sq_upper = pooled_sq_dists_upper(x, y)?;
            let sig = match sigma {
                Some(s) => {
                    validate_positive("sigma", s)?;
                    s
                }
                None => {
                    let pos_sq: Vec<f64> = sq_upper.iter().copied().filter(|&v| v > 0.0).collect();
                    median_r7_positive(pos_sq, true)
                }
            };
            let neg_inv_2s2 = -1.0 / (2.0 * sig * sig);
            for v in &mut sq_upper {
                *v *= neg_inv_2s2;
            }
            let mut k_upper = vec![0.0_f64; sq_upper.len()];
            vml_exp_into(&sq_upper, &mut k_upper)?;
            Ok((scatter_unit_diag_upper(n_tot, &k_upper), Some(sig)))
        }
        MmdKernel::Laplacian { sigma } => {
            // Pack pooled rows into contiguous row-major storage for cache-friendly L1 norms.
            let mut z_rm = Vec::with_capacity(n_tot * d);
            for i in 0..n {
                for col in 0..d {
                    z_rm.push(x[(i, col)]);
                }
            }
            for j in 0..m {
                for col in 0..d {
                    z_rm.push(y[(j, col)]);
                }
            }

            let n_pairs = n_tot * (n_tot - 1) / 2;
            let mut l1_upper = Vec::with_capacity(n_pairs);
            for r in 0..n_tot {
                let row_r = &z_rm[(r * d)..((r + 1) * d)];
                for c in (r + 1)..n_tot {
                    let row_c = &z_rm[(c * d)..((c + 1) * d)];
                    let mut l1 = 0.0_f64;
                    for col in 0..d {
                        l1 += (row_r[col] - row_c[col]).abs();
                    }
                    l1_upper.push(l1);
                }
            }

            let sig = match sigma {
                Some(s) => {
                    validate_positive("sigma", s)?;
                    s
                }
                None => {
                    let pos_l1: Vec<f64> = l1_upper.iter().copied().filter(|&v| v > 0.0).collect();
                    median_r7_positive(pos_l1, false)
                }
            };
            let neg_inv_s = -1.0 / sig;
            for v in &mut l1_upper {
                *v *= neg_inv_s;
            }
            let mut k_upper = vec![0.0_f64; l1_upper.len()];
            vml_exp_into(&l1_upper, &mut k_upper)?;
            Ok((scatter_unit_diag_upper(n_tot, &k_upper), Some(sig)))
        }
        MmdKernel::Polynomial {
            degree,
            gamma,
            coef0,
        } => {
            if degree == 0 {
                return Err(SoError::InvalidInput(
                    "mmd: polynomial kernel degree must be >= 1".to_owned(),
                ));
            }
            validate_positive("gamma", gamma)?;
            validate_non_negative("coef0", coef0)?;
            let z = Mat::from_fn(
                n_tot,
                d,
                |r, col| {
                    if r < n { x[(r, col)] } else { y[(r - n, col)] }
                },
            );
            let gram = mat_mul_t(z.as_ref(), z.as_ref())?;
            let deg_i = i32::try_from(degree).unwrap_or(i32::MAX);
            let mut kmat = vec![0.0_f64; n_tot * n_tot];
            for r in 0..n_tot {
                let base = r * n_tot;
                for c in r..n_tot {
                    let val = (gamma * gram[(r, c)] + coef0).powi(deg_i);
                    kmat[base + c] = val;
                    kmat[c * n_tot + r] = val;
                }
            }
            Ok((kmat, None))
        }
    }
}

/// Compute the unbiased two-sample Maximum Mean Discrepancy statistic $\mathrm{MMD}_u^2$
/// (Gretton et al. 2012).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.nrows() < 2` or `y.nrows() < 2`,
/// [`SoError::DimensionMismatch`] if column counts differ, [`SoError::InvalidInput`] on
/// empty columns or invalid kernel parameters, or [`SoError::NonFiniteInput`].
pub fn mmd_u2(x: MatRef<'_, f64>, y: MatRef<'_, f64>, kernel: MmdKernel) -> SoResult<f64> {
    let n = x.nrows();
    let m = y.nrows();
    let d = x.ncols();
    if d == 0 {
        return Err(SoError::InvalidInput(
            "mmd_u2: matrices must have at least 1 column".to_owned(),
        ));
    }
    if y.ncols() != d {
        return Err(SoError::DimensionMismatch {
            context: "mmd_u2 columns".to_owned(),
            expected: d,
            actual: y.ncols(),
        });
    }
    if n < 2 || m < 2 {
        return Err(SoError::InsufficientObservations {
            context: "mmd_u2 (requires >= 2 observations per sample)".to_owned(),
            required: 2,
            actual: n.min(m),
        });
    }
    validate_finite_mat("x", x)?;
    validate_finite_mat("y", y)?;

    let (kmat, _) = build_pooled_kernel_matrix(x, y, kernel)?;
    let n_tot = n + m;
    let mut s_xx = NeumaierSum::new();
    for i in 0..n {
        let row = &kmat[(i * n_tot)..(i * n_tot + n_tot)];
        let mut r_xx = 0.0_f64;
        for &v in &row[(i + 1)..n] {
            r_xx += v;
        }
        s_xx.add(r_xx);
    }
    let mut s_yy = NeumaierSum::new();
    for i in n..n_tot {
        let row = &kmat[(i * n_tot)..(i * n_tot + n_tot)];
        let mut r_yy = 0.0_f64;
        for &v in &row[(i + 1)..n_tot] {
            r_yy += v;
        }
        s_yy.add(r_yy);
    }
    let mut s_xy = NeumaierSum::new();
    for i in 0..n {
        let row = &kmat[(i * n_tot)..(i * n_tot + n_tot)];
        let mut r_xy = 0.0_f64;
        for &v in &row[n..n_tot] {
            r_xy += v;
        }
        s_xy.add(r_xy);
    }

    let nf = n as f64;
    let mf = m as f64;
    let term_xx = (2.0 * s_xx.sum()) / (nf * (nf - 1.0));
    let term_yy = (2.0 * s_yy.sum()) / (mf * (mf - 1.0));
    let term_xy = (2.0 * s_xy.sum()) / (nf * mf);
    Ok(term_xx + term_yy - term_xy)
}

/// Two-sample kernel Maximum Mean Discrepancy (MMD) test supporting both exact
/// finite-sample permutation calibration and Gretton's Gamma moment-matching null.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.nrows() < 2` or `y.nrows() < 2`,
/// [`SoError::DimensionMismatch`] on mismatched columns, [`SoError::InvalidInput`] on
/// invalid kernel or `n_permutations == 0`, or [`SoError::NonFiniteInput`].
pub fn mmd_test(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    kernel: MmdKernel,
    method: MmdNullMethod,
) -> SoResult<MmdTestResult> {
    let n = x.nrows();
    let m = y.nrows();
    let d = x.ncols();
    if d == 0 {
        return Err(SoError::InvalidInput(
            "mmd_test: matrices must have at least 1 column".to_owned(),
        ));
    }
    if y.ncols() != d {
        return Err(SoError::DimensionMismatch {
            context: "mmd_test columns".to_owned(),
            expected: d,
            actual: y.ncols(),
        });
    }
    if n < 2 || m < 2 {
        return Err(SoError::InsufficientObservations {
            context: "mmd_test (requires >= 2 observations per sample)".to_owned(),
            required: 2,
            actual: n.min(m),
        });
    }
    if let MmdNullMethod::Permutation { n_permutations, .. } = method
        && n_permutations == 0
    {
        return Err(SoError::InvalidInput(
            "mmd_test: n_permutations must be >= 1".to_owned(),
        ));
    }
    validate_finite_mat("x", x)?;
    validate_finite_mat("y", y)?;

    let (kmat, bandwidth) = build_pooled_kernel_matrix(x, y, kernel)?;
    let n_tot = n + m;
    let nf = n as f64;
    let mf = m as f64;

    // Precompute off-diagonal row sums r_s = sum_{t != s} K_{st} and grand off-diagonal sum.
    let mut off_row_sums = vec![0.0_f64; n_tot];
    let mut s_tot_off_acc = NeumaierSum::new();
    let mut diag_x = NeumaierSum::new();
    let mut diag_y = NeumaierSum::new();

    for (r, off_slot) in off_row_sums.iter_mut().enumerate() {
        let row = &kmat[(r * n_tot)..(r * n_tot + n_tot)];
        let k_rr = row[r];
        if r < n {
            diag_x.add(k_rr);
        } else {
            diag_y.add(k_rr);
        }
        let mut sum_all = 0.0_f64;
        for &v in row {
            sum_all += v;
        }
        let sum_r = sum_all - k_rr;
        *off_slot = sum_r;
        s_tot_off_acc.add(sum_r);
    }
    let s_tot_off = s_tot_off_acc.sum();

    let small = n.min(m);
    let small_is_x = n <= m;
    let inv_nn1 = 1.0 / (nf * (nf - 1.0));
    let inv_mm1 = 1.0 / (mf * (mf - 1.0));
    let inv_nm2 = 2.0 / (nf * mf);

    let eval_u2_small = |subset: &[usize]| -> (f64, f64, f64, f64) {
        let mut s_aa = 0.0_f64;
        let mut r_a = 0.0_f64;
        for (idx_a, &a) in subset.iter().enumerate() {
            r_a += off_row_sums[a];
            let row = &kmat[(a * n_tot)..(a * n_tot + n_tot)];
            let mut row_acc = 0.0_f64;
            for &b in &subset[(idx_a + 1)..] {
                row_acc += row[b];
            }
            s_aa += row_acc;
        }
        let saa = 2.0 * s_aa;
        let sab = r_a - saa;
        let sbb = s_tot_off - 2.0 * r_a + saa;
        let (sxx, syy) = if small_is_x { (saa, sbb) } else { (sbb, saa) };
        let u2 = inv_nn1 * sxx + inv_mm1 * syy - inv_nm2 * sab;
        (u2, sxx, syy, sab)
    };

    let obs_small: Vec<usize> = if small_is_x {
        (0..n).collect()
    } else {
        (n..n_tot).collect()
    };
    let (mmd_u2_obs, sxx_obs, syy_obs, sxy_obs) = eval_u2_small(&obs_small);
    let mmd_b2_obs = ((sxx_obs + diag_x.sum()) / (nf * nf) + (syy_obs + diag_y.sum()) / (mf * mf)
        - inv_nm2 * sxy_obs)
        .max(0.0);

    let (statistic, p_value) = match method {
        MmdNullMethod::Permutation {
            n_permutations,
            seed,
        } => {
            let thresh = mmd_u2_obs - 1e-14 * mmd_u2_obs.abs();
            let work = n_permutations.saturating_mul(small.saturating_mul(small) / 2);
            let exceed: usize = if work >= PERM_PAR_WORK_THRESHOLD {
                (0..n_permutations)
                    .into_par_iter()
                    .map_init(
                        || SubsetSampler::new(n_tot, small),
                        |sampler, b| {
                            let mut rng = SoRng::replicate_stream(seed, MMD_PERM_DOMAIN, b as u64);
                            sampler.sample_and_eval(&mut rng, small, |sub| {
                                usize::from(eval_u2_small(sub).0 >= thresh)
                            })
                        },
                    )
                    .sum()
            } else {
                let mut sampler = SubsetSampler::new(n_tot, small);
                let mut cnt = 0usize;
                for b in 0..n_permutations {
                    let mut rng = SoRng::replicate_stream(seed, MMD_PERM_DOMAIN, b as u64);
                    cnt += sampler.sample_and_eval(&mut rng, small, |sub| {
                        usize::from(eval_u2_small(sub).0 >= thresh)
                    });
                }
                cnt
            };
            let pv = ((1 + exceed) as f64) / ((n_permutations + 1) as f64);
            (mmd_u2_obs, pv)
        }
        MmdNullMethod::GammaApprox => {
            let n_tot_f = n_tot as f64;
            let w_obs = ((nf * mf) / n_tot_f) * mmd_b2_obs;
            let diag_sum = diag_x.sum() + diag_y.sum();
            let mu_w = diag_sum / n_tot_f - s_tot_off / (n_tot_f * (n_tot_f - 1.0));

            // Doubly centered K_c = H K H in O(N^2) via row means & grand mean.
            let inv_ntot = 1.0 / n_tot_f;
            let mut row_means = vec![0.0_f64; n_tot];
            let mut grand_acc = NeumaierSum::new();
            for (r, rm) in row_means.iter_mut().enumerate() {
                let sum_r = off_row_sums[r] + kmat[r * n_tot + r];
                *rm = sum_r * inv_ntot;
                grand_acc.add(*rm);
            }
            let g_mean = grand_acc.sum() * inv_ntot;

            let mut off_kc_sq = NeumaierSum::new();
            for r in 0..n_tot {
                let row = &kmat[(r * n_tot)..(r * n_tot + n_tot)];
                let rm_r = row_means[r] - g_mean;
                let mut row_sq = 0.0_f64;
                for c in (r + 1)..n_tot {
                    let kc = row[c] - rm_r - row_means[c];
                    row_sq += kc * kc;
                }
                off_kc_sq.add(row_sq);
            }
            // Sum_{r != s} (K_c)_{rs}^2 = 2 * sum_{r < s} (K_c)_{rs}^2.
            let var_w = (4.0 * off_kc_sq.sum()) / (n_tot_f * (n_tot_f - 1.0));

            let pv = if mu_w <= 0.0 || var_w <= 0.0 {
                if w_obs <= 0.0 { 1.0 } else { 0.0 }
            } else {
                let k_gamma = (mu_w * mu_w) / var_w;
                let theta_gamma = var_w / mu_w;
                gammaincc(k_gamma, (w_obs / theta_gamma).max(0.0)).clamp(0.0, 1.0)
            };
            (w_obs, pv)
        }
    };

    Ok(MmdTestResult {
        mmd_u2: mmd_u2_obs,
        mmd_b2: mmd_b2_obs,
        statistic,
        p_value,
        bandwidth,
        n_x: n,
        n_y: m,
        dim: d,
        method,
    })
}

// ============================================================================
// 3. Exact 1D p-Wasserstein Distance (p >= 1)
// ============================================================================

/// Fast-path unweighted 1D $p$-Wasserstein distance operating directly on sorted `f64` slices.
fn wasserstein_1d_unweighted(u: &[f64], v: &[f64], p: f64) -> SoResult<f64> {
    validate_non_empty("u", u)?;
    validate_non_empty("v", v)?;
    validate_finite_slice("u", u)?;
    validate_finite_slice("v", v)?;

    let mut a = u.to_vec();
    let mut b = v.to_vec();
    a.sort_unstable_by(f64::total_cmp);
    b.sort_unstable_by(f64::total_cmp);

    let na = a.len();
    let nb = b.len();

    if na == nb {
        let mut acc = NeumaierSum::new();
        if p == 1.0 {
            for (&ai, &bi) in a.iter().zip(b.iter()) {
                acc.add((ai - bi).abs());
            }
            return Ok((acc.sum() / (na as f64)).max(0.0));
        }
        if p == 2.0 {
            for (&ai, &bi) in a.iter().zip(b.iter()) {
                let d = ai - bi;
                acc.add(d * d);
            }
            return Ok((acc.sum() / (na as f64)).max(0.0).sqrt());
        }
        for (&ai, &bi) in a.iter().zip(b.iter()) {
            acc.add((ai - bi).abs().powf(p));
        }
        return Ok((acc.sum() / (na as f64)).max(0.0).powf(1.0 / p));
    }

    let w_a = 1.0 / (na as f64);
    let w_b = 1.0 / (nb as f64);
    let mut i = 0usize;
    let mut j = 0usize;
    let mut r_a = w_a;
    let mut r_b = w_b;
    let mut acc = NeumaierSum::new();

    let cost_p = |diff: f64| -> f64 {
        let d = diff.abs();
        if p == 1.0 {
            d
        } else if p == 2.0 {
            d * d
        } else {
            d.powf(p)
        }
    };

    loop {
        let c_ij = cost_p(a[i] - b[j]);
        if i + 1 == na && j + 1 == nb {
            acc.add(0.5 * (r_a + r_b) * c_ij);
            break;
        } else if (r_a < r_b && i + 1 < na) || j + 1 == nb {
            acc.add(r_a * c_ij);
            r_b = (r_b - r_a).max(0.0);
            i += 1;
            r_a = w_a;
        } else {
            acc.add(r_b * c_ij);
            r_a = (r_a - r_b).max(0.0);
            j += 1;
            r_b = w_b;
        }
    }

    let total = acc.sum().max(0.0);
    if p == 1.0 {
        Ok(total)
    } else if p == 2.0 {
        Ok(total.sqrt())
    } else {
        Ok(total.powf(1.0 / p))
    }
}

/// Compute the exact 1D $p$-Wasserstein distance ($p \ge 1$, weighted or unweighted) via a
/// guaranteed-terminating $(\le n + m - 1)$-step co-monotone quantile sweep
/// (`scipy.stats.wasserstein_distance` & Python `POT` parity).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $p < 1$ or weights are negative / zero-sum,
/// [`SoError::InsufficientObservations`] if `u` or `v` is empty,
/// [`SoError::DimensionMismatch`] if weight lengths differ, or [`SoError::NonFiniteInput`].
pub fn wasserstein_1d(
    u: &[f64],
    v: &[f64],
    p: f64,
    u_weights: Option<&[f64]>,
    v_weights: Option<&[f64]>,
) -> SoResult<f64> {
    validate_finite_scalar("p", p)?;
    if p < 1.0 {
        return Err(SoError::InvalidInput(format!(
            "wasserstein_1d: order p must be >= 1.0, got {p}"
        )));
    }
    if u_weights.is_none() && v_weights.is_none() {
        return wasserstein_1d_unweighted(u, v, p);
    }

    let a = prepare_sorted_weighted_1d("wasserstein_1d", "u", u, u_weights)?;
    let b = prepare_sorted_weighted_1d("wasserstein_1d", "v", v, v_weights)?;

    let na = a.len();
    let nb = b.len();
    let mut i = 0usize;
    let mut j = 0usize;
    let mut r_a = a[0].1;
    let mut r_b = b[0].1;
    let mut acc = NeumaierSum::new();

    let cost_p = |diff: f64| -> f64 {
        let d = diff.abs();
        if p == 1.0 {
            d
        } else if p == 2.0 {
            d * d
        } else {
            d.powf(p)
        }
    };

    loop {
        let c_ij = cost_p(a[i].0 - b[j].0);
        if i + 1 == na && j + 1 == nb {
            acc.add(0.5 * (r_a + r_b) * c_ij);
            break;
        } else if (r_a < r_b && i + 1 < na) || j + 1 == nb {
            acc.add(r_a * c_ij);
            r_b = (r_b - r_a).max(0.0);
            i += 1;
            r_a = a[i].1;
        } else {
            acc.add(r_b * c_ij);
            r_a = (r_a - r_b).max(0.0);
            j += 1;
            r_b = b[j].1;
        }
    }

    let total = acc.sum().max(0.0);
    if p == 1.0 {
        Ok(total)
    } else if p == 2.0 {
        Ok(total.sqrt())
    } else {
        Ok(total.powf(1.0 / p))
    }
}

// ============================================================================
// 4. Stabilized Log-Domain Sinkhorn OT & Feydy Debiased Sinkhorn Divergence
// ============================================================================

/// Configuration for stabilized log-domain Sinkhorn optimal transport ([`sinkhorn_ot`],
/// [`sinkhorn_divergence`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SinkhornConfig {
    /// Entropic regularization strength $\varepsilon > 0$.
    pub reg: f64,
    /// Maximum Sinkhorn iterations (default `2000`).
    pub max_iter: usize,
    /// Stopping tolerance on the exact $\ell_1$ row-marginal error (default `1e-9`).
    pub tol: f64,
}

impl Default for SinkhornConfig {
    fn default() -> Self {
        Self {
            reg: 0.1,
            max_iter: 2_000,
            tol: 1e-9,
        }
    }
}

impl SinkhornConfig {
    /// Construct a configuration with entropic regularization `reg > 0`.
    #[must_use]
    pub const fn new(reg: f64) -> Self {
        Self {
            reg,
            max_iter: 2_000,
            tol: 1e-9,
        }
    }

    /// Set maximum iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set $\ell_1$ marginal error tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }
}

/// Result of entropic-regularized optimal transport returned by [`sinkhorn_ot`].
#[derive(Debug, Clone, PartialEq)]
pub struct SinkhornResult {
    /// Optimal entropic coupling plan $P^\star \in \mathbb{R}^{n \times m}$ (zero rows/cols at zero-mass atoms).
    pub plan: Mat<f64>,
    /// Linear transport cost $\langle P^\star, C \rangle$ (`POT` `ot.sinkhorn2` parity).
    pub transport_cost: f64,
    /// Entropic dual objective $\mathrm{OT}_\varepsilon(a, b) = \langle a, f^\star \rangle + \langle b, g^\star \rangle$.
    pub regularized_cost: f64,
    /// Dual potential $f^\star \in \mathbb{R}^n$ (`0.0` at zero-mass atoms).
    pub f_dual: Vec<f64>,
    /// Dual potential $g^\star \in \mathbb{R}^m$ (`0.0` at zero-mass atoms).
    pub g_dual: Vec<f64>,
    /// Number of Sinkhorn iterations executed.
    pub iterations: usize,
    /// Whether the $\ell_1$ marginal error fell within `config.tol`.
    pub converged: bool,
    /// Final exact $\ell_1$ row-marginal error $\sum_i a_i |\operatorname{expm1}(\ell_{i,\mathrm{row}})|$.
    pub marginal_error: f64,
}

/// Result of Feydy et al. (2019) debiased Sinkhorn divergence returned by [`sinkhorn_divergence`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SinkhornDivergenceResult {
    /// Debiased Sinkhorn divergence $S_\varepsilon(a, b) \ge 0$.
    pub divergence: f64,
    /// Cross regularized cost $\mathrm{OT}_\varepsilon(a, b)$.
    pub ot_ab: f64,
    /// Self regularized cost $\mathrm{OT}_\varepsilon(a, a)$.
    pub ot_aa: f64,
    /// Self regularized cost $\mathrm{OT}_\varepsilon(b, b)$.
    pub ot_bb: f64,
    /// `true` iff all three subproblems (`ab`, `aa`, `bb`) converged within `config.tol`.
    pub converged: bool,
    /// Maximum final $\ell_1$ marginal error across the three subproblems.
    pub marginal_error: f64,
}

/// Validate a non-negative marginal histogram, normalize to sum 1, and extract active indices.
fn validate_and_mask_marginal(
    context: &str,
    name: &str,
    hist: &[f64],
) -> SoResult<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    validate_non_empty(name, hist)?;
    validate_finite_slice(name, hist)?;
    let mut sum = NeumaierSum::new();
    for (idx, &v) in hist.iter().enumerate() {
        if v < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: {name}[{idx}] must be >= 0, got {v}"
            )));
        }
        sum.add(v);
    }
    let total = sum.sum();
    if total <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: {name} must have strictly positive total mass"
        )));
    }
    let inv_tot = 1.0 / total;
    let mut active_idx = Vec::with_capacity(hist.len());
    let mut active_mass = Vec::with_capacity(hist.len());
    let mut active_log = Vec::with_capacity(hist.len());
    for (idx, &v) in hist.iter().enumerate() {
        if v > 0.0 {
            let p = v * inv_tot;
            active_idx.push(idx);
            active_mass.push(p);
            active_log.push(p.ln());
        }
    }
    Ok((active_idx, active_mass, active_log))
}

fn validate_sinkhorn_config(context: &str, config: &SinkhornConfig) -> SoResult<()> {
    validate_positive("reg", config.reg)?;
    validate_positive("tol", config.tol)?;
    if config.max_iter == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: max_iter must be >= 1"
        )));
    }
    Ok(())
}

/// Internal log-domain Sinkhorn solve on strictly positive active supports `a_act`, `b_act`.
struct ActiveSinkhornSol {
    f: Vec<f64>,
    g: Vec<f64>,
    reg_cost: f64,
    iterations: usize,
    converged: bool,
    marginal_error: f64,
}

/// Output of Feydy's damped symmetric self-transport contraction.
type SymmetricSelfSol = (Vec<f64>, f64, usize, bool, f64);

/// Feydy et al. (2019) damped symmetric contraction for $\mathrm{OT}_\varepsilon(a, a) = 2\langle a, f_{aa}^\star\rangle$
/// using dimensionless potentials $u = f / \varepsilon$, pre-scaled cost $C / \varepsilon$, and SIMD VML `exp`.
fn solve_symmetric_self_ot(
    a_act: &[f64],
    log_a: &[f64],
    c_aa_act: &[f64],
    config: &SinkhornConfig,
) -> SoResult<SymmetricSelfSol> {
    let na = a_act.len();
    let eps = config.reg;
    let inv_eps = 1.0 / eps;

    let c_scaled: Vec<f64> = c_aa_act.iter().map(|&c| c * inv_eps).collect();
    let mut u = vec![0.0_f64; na];
    let mut u_next = vec![0.0_f64; na];
    let mut u_plus_loga = vec![0.0_f64; na];
    let mut buf = vec![0.0_f64; na];
    let mut exp_buf = vec![0.0_f64; na];
    let mut converged = false;
    let mut marginal_error = f64::INFINITY;
    let mut iterations = 0usize;

    for iter in 1..=config.max_iter {
        iterations = iter;
        for i in 0..na {
            u_plus_loga[i] = log_a[i] + u[i];
        }
        for (i, un) in u_next.iter_mut().enumerate() {
            let row_c = &c_scaled[(i * na)..((i + 1) * na)];
            for j in 0..na {
                buf[j] = u_plus_loga[j] - row_c[j];
            }
            let lse = logsumexp_vml(&mut buf, &mut exp_buf)?;
            *un = 0.5 * (u[i] - lse);
        }
        u.copy_from_slice(&u_next);

        if iter.is_multiple_of(5) || iter == config.max_iter {
            for i in 0..na {
                u_plus_loga[i] = log_a[i] + u[i];
            }
            let mut err_acc = NeumaierSum::new();
            for i in 0..na {
                let row_c = &c_scaled[(i * na)..((i + 1) * na)];
                for j in 0..na {
                    buf[j] = u_plus_loga[j] - row_c[j];
                }
                let l_row = u[i] + logsumexp_vml(&mut buf, &mut exp_buf)?;
                err_acc.add(a_act[i] * l_row.exp_m1().abs());
            }
            marginal_error = err_acc.sum();
            if marginal_error <= config.tol {
                converged = true;
                break;
            }
        }
    }

    let f: Vec<f64> = u.iter().map(|&ui| eps * ui).collect();
    let mut acc = NeumaierSum::new();
    for i in 0..na {
        acc.add(a_act[i] * f[i]);
    }
    Ok((f, 2.0 * acc.sum(), iterations, converged, marginal_error))
}

/// Check whether `a_act == b_act` and `c_act` is symmetric so Feydy's damped symmetric
/// contraction applies directly (killing translation oscillation modes on near-diagonal costs).
fn is_symmetric_self_problem(a_act: &[f64], b_act: &[f64], c_act: &[f64]) -> bool {
    let n = a_act.len();
    if b_act.len() != n {
        return false;
    }
    for i in 0..n {
        if (a_act[i] - b_act[i]).abs() > 0.0 {
            return false;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if (c_act[i * n + j] - c_act[j * n + i]).abs() > 0.0 {
                return false;
            }
        }
    }
    true
}

fn solve_sinkhorn_active(
    a_act: &[f64],
    log_a: &[f64],
    b_act: &[f64],
    log_b: &[f64],
    c_act: &[f64],
    config: &SinkhornConfig,
) -> SoResult<ActiveSinkhornSol> {
    if is_symmetric_self_problem(a_act, b_act, c_act) {
        let (f, reg_cost, iterations, converged, marginal_error) =
            solve_symmetric_self_ot(a_act, log_a, c_act, config)?;
        return Ok(ActiveSinkhornSol {
            g: f.clone(),
            f,
            reg_cost,
            iterations,
            converged,
            marginal_error,
        });
    }

    let na = a_act.len();
    let nb = b_act.len();
    let eps = config.reg;
    let inv_eps = 1.0 / eps;

    // Pre-scale cost once and keep contiguous row-major & transposed views for cache locality.
    let c_row_scaled: Vec<f64> = c_act.iter().map(|&c| c * inv_eps).collect();
    let mut c_col_scaled = vec![0.0_f64; nb * na];
    for i in 0..na {
        let r_base = i * nb;
        for j in 0..nb {
            c_col_scaled[j * na + i] = c_row_scaled[r_base + j];
        }
    }

    let mut u = vec![0.0_f64; na];
    let mut v = vec![0.0_f64; nb];
    let mut u_plus_loga = vec![0.0_f64; na];
    let mut v_plus_logb = vec![0.0_f64; nb];
    let mut row_buf = vec![0.0_f64; nb];
    let mut row_exp = vec![0.0_f64; nb];
    let mut col_buf = vec![0.0_f64; na];
    let mut col_exp = vec![0.0_f64; na];

    let mut converged = false;
    let mut marginal_error = f64::INFINITY;
    let mut iterations = 0usize;

    for iter in 1..=config.max_iter {
        iterations = iter;
        // u_i <- -logsumexp_j(ln b_j + v_j - C_{ij} / eps)
        for j in 0..nb {
            v_plus_logb[j] = log_b[j] + v[j];
        }
        for (i, ui) in u.iter_mut().enumerate() {
            let row_c = &c_row_scaled[(i * nb)..((i + 1) * nb)];
            for j in 0..nb {
                row_buf[j] = v_plus_logb[j] - row_c[j];
            }
            *ui = -logsumexp_vml(&mut row_buf, &mut row_exp)?;
        }
        // v_j <- -logsumexp_i(ln a_i + u_i - C_{ij} / eps)
        for i in 0..na {
            u_plus_loga[i] = log_a[i] + u[i];
        }
        for (j, vj) in v.iter_mut().enumerate() {
            let col_c = &c_col_scaled[(j * na)..((j + 1) * na)];
            for i in 0..na {
                col_buf[i] = u_plus_loga[i] - col_c[i];
            }
            *vj = -logsumexp_vml(&mut col_buf, &mut col_exp)?;
        }

        if iter.is_multiple_of(10) || iter == config.max_iter {
            for j in 0..nb {
                v_plus_logb[j] = log_b[j] + v[j];
            }
            let mut err_acc = NeumaierSum::new();
            for i in 0..na {
                let row_c = &c_row_scaled[(i * nb)..((i + 1) * nb)];
                for j in 0..nb {
                    row_buf[j] = v_plus_logb[j] - row_c[j];
                }
                let l_row = u[i] + logsumexp_vml(&mut row_buf, &mut row_exp)?;
                err_acc.add(a_act[i] * l_row.exp_m1().abs());
            }
            marginal_error = err_acc.sum();
            if marginal_error <= config.tol {
                converged = true;
                break;
            }
        }
    }

    let f: Vec<f64> = u.iter().map(|&ui| eps * ui).collect();
    let g: Vec<f64> = v.iter().map(|&vj| eps * vj).collect();
    let mut reg_acc = NeumaierSum::new();
    for i in 0..na {
        reg_acc.add(a_act[i] * f[i]);
    }
    for j in 0..nb {
        reg_acc.add(b_act[j] * g[j]);
    }

    Ok(ActiveSinkhornSol {
        f,
        g,
        reg_cost: reg_acc.sum(),
        iterations,
        converged,
        marginal_error,
    })
}

/// Stabilized log-domain Sinkhorn–Knopp entropic optimal transport
/// (`POT` `ot.sinkhorn(..., method = "sinkhorn_log")` parity).
///
/// Masks zero-mass atoms in `a` and `b` prior to log-domain iteration and reinserts exact
/// zero rows/columns in the returned transport plan `plan`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `cost` shape disagrees with `(a.len(), b.len())`,
/// [`SoError::InvalidInput`] on negative/zero-sum marginals, negative costs, or invalid config,
/// or [`SoError::NonFiniteInput`] on non-finite entries.
pub fn sinkhorn_ot(
    a: &[f64],
    b: &[f64],
    cost: MatRef<'_, f64>,
    config: &SinkhornConfig,
) -> SoResult<SinkhornResult> {
    validate_sinkhorn_config("sinkhorn_ot", config)?;
    let (a_idx, a_act, log_a) = validate_and_mask_marginal("sinkhorn_ot", "a", a)?;
    let (b_idx, b_act, log_b) = validate_and_mask_marginal("sinkhorn_ot", "b", b)?;

    let n = a.len();
    let m = b.len();
    if cost.nrows() != n || cost.ncols() != m {
        return Err(SoError::DimensionMismatch {
            context: "sinkhorn_ot cost matrix".to_owned(),
            expected: n * m,
            actual: cost.nrows() * cost.ncols(),
        });
    }
    validate_finite_mat("cost", cost)?;
    for i in 0..n {
        for j in 0..m {
            if cost[(i, j)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "sinkhorn_ot: cost[({i}, {j})] must be >= 0, got {}",
                    cost[(i, j)]
                )));
            }
        }
    }

    let na = a_idx.len();
    let nb = b_idx.len();
    let mut c_act = Vec::with_capacity(na * nb);
    for &i in &a_idx {
        for &j in &b_idx {
            c_act.push(cost[(i, j)]);
        }
    }

    let sol = solve_sinkhorn_active(&a_act, &log_a, &b_act, &log_b, &c_act, config)?;

    let inv_eps = 1.0 / config.reg;
    let mut plan = Mat::<f64>::zeros(n, m);
    let mut tc_acc = NeumaierSum::new();
    let mut arg_row = vec![0.0_f64; nb];
    let mut exp_row = vec![0.0_f64; nb];
    for (ai, &orig_i) in a_idx.iter().enumerate() {
        let base = ai * nb;
        let la_fi = log_a[ai] + sol.f[ai] * inv_eps;
        for bj in 0..nb {
            arg_row[bj] = la_fi + log_b[bj] + (sol.g[bj] - c_act[base + bj]) * inv_eps;
        }
        vml_exp_into(&arg_row, &mut exp_row)?;
        for (bj, &orig_j) in b_idx.iter().enumerate() {
            let p_ij = exp_row[bj];
            plan[(orig_i, orig_j)] = p_ij;
            tc_acc.add(p_ij * c_act[base + bj]);
        }
    }

    let mut f_dual = vec![0.0_f64; n];
    for (ai, &orig_i) in a_idx.iter().enumerate() {
        f_dual[orig_i] = sol.f[ai];
    }
    let mut g_dual = vec![0.0_f64; m];
    for (bj, &orig_j) in b_idx.iter().enumerate() {
        g_dual[orig_j] = sol.g[bj];
    }

    Ok(SinkhornResult {
        plan,
        transport_cost: tc_acc.sum(),
        regularized_cost: sol.reg_cost,
        f_dual,
        g_dual,
        iterations: sol.iterations,
        converged: sol.converged,
        marginal_error: sol.marginal_error,
    })
}

/// Feydy et al. (2019) debiased Sinkhorn divergence
/// $S_\varepsilon(a, b) = \mathrm{OT}_\varepsilon(a, b) - \frac{1}{2}\mathrm{OT}_\varepsilon(a, a) - \frac{1}{2}\mathrm{OT}_\varepsilon(b, b) \ge 0$.
///
/// Masks zero-mass atoms consistently across `(a, b, cost_ab, cost_aa, cost_bb)` and computes
/// symmetric self-potentials via Feydy's damped contraction so $S_\varepsilon(a, a) = 0$ to
/// machine precision.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if cost matrix shapes do not match `(n, m)`, `(n, n)`,
/// and `(m, m)`, [`SoError::InvalidInput`] on invalid marginals, negative costs, or invalid config,
/// or [`SoError::NonFiniteInput`].
pub fn sinkhorn_divergence(
    a: &[f64],
    b: &[f64],
    cost_ab: MatRef<'_, f64>,
    cost_aa: MatRef<'_, f64>,
    cost_bb: MatRef<'_, f64>,
    config: &SinkhornConfig,
) -> SoResult<SinkhornDivergenceResult> {
    validate_sinkhorn_config("sinkhorn_divergence", config)?;
    let (a_idx, a_act, log_a) = validate_and_mask_marginal("sinkhorn_divergence", "a", a)?;
    let (b_idx, b_act, log_b) = validate_and_mask_marginal("sinkhorn_divergence", "b", b)?;

    let n = a.len();
    let m = b.len();
    if cost_ab.nrows() != n || cost_ab.ncols() != m {
        return Err(SoError::DimensionMismatch {
            context: "sinkhorn_divergence cost_ab".to_owned(),
            expected: n * m,
            actual: cost_ab.nrows() * cost_ab.ncols(),
        });
    }
    if cost_aa.nrows() != n || cost_aa.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "sinkhorn_divergence cost_aa".to_owned(),
            expected: n * n,
            actual: cost_aa.nrows() * cost_aa.ncols(),
        });
    }
    if cost_bb.nrows() != m || cost_bb.ncols() != m {
        return Err(SoError::DimensionMismatch {
            context: "sinkhorn_divergence cost_bb".to_owned(),
            expected: m * m,
            actual: cost_bb.nrows() * cost_bb.ncols(),
        });
    }
    validate_finite_mat("cost_ab", cost_ab)?;
    validate_finite_mat("cost_aa", cost_aa)?;
    validate_finite_mat("cost_bb", cost_bb)?;

    let na = a_idx.len();
    let nb = b_idx.len();

    let mut c_ab_act = Vec::with_capacity(na * nb);
    for &i in &a_idx {
        for &j in &b_idx {
            let v = cost_ab[(i, j)];
            if v < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "sinkhorn_divergence: cost_ab[({i}, {j})] must be >= 0, got {v}"
                )));
            }
            c_ab_act.push(v);
        }
    }
    let mut c_aa_act = Vec::with_capacity(na * na);
    for &i in &a_idx {
        for &j in &a_idx {
            let v = cost_aa[(i, j)];
            if v < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "sinkhorn_divergence: cost_aa[({i}, {j})] must be >= 0, got {v}"
                )));
            }
            c_aa_act.push(v);
        }
    }
    let mut c_bb_act = Vec::with_capacity(nb * nb);
    for &i in &b_idx {
        for &j in &b_idx {
            let v = cost_bb[(i, j)];
            if v < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "sinkhorn_divergence: cost_bb[({i}, {j})] must be >= 0, got {v}"
                )));
            }
            c_bb_act.push(v);
        }
    }

    let sol_ab = solve_sinkhorn_active(&a_act, &log_a, &b_act, &log_b, &c_ab_act, config)?;
    let (_, ot_aa, _, conv_aa, err_aa) =
        solve_symmetric_self_ot(&a_act, &log_a, &c_aa_act, config)?;
    let (_, ot_bb, _, conv_bb, err_bb) =
        solve_symmetric_self_ot(&b_act, &log_b, &c_bb_act, config)?;

    let divergence = (sol_ab.reg_cost - 0.5 * ot_aa - 0.5 * ot_bb).max(0.0);
    let converged = sol_ab.converged && conv_aa && conv_bb;
    let marginal_error = sol_ab.marginal_error.max(err_aa).max(err_bb);

    Ok(SinkhornDivergenceResult {
        divergence,
        ot_ab: sol_ab.reg_cost,
        ot_aa,
        ot_bb,
        converged,
        marginal_error,
    })
}
