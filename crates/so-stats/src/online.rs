//! Streaming / out-of-core online statistics: [`OnlineStat`] trait, Pébay (2008) parallel
//! moments ([`OnlineMeanVar`], [`OnlineCov`]), Jain–Chlamtac (1985) $O(1)$-memory
//! [`P2Quantile`], chunked/MapReduce block-QR [`OnlineQr`] & [`OnlineOls`], and
//! [`OnlineGroupBy`].
//!
//! [`OnlineQr`] and [`OnlineOls`] maintain only an $O(p^2)$ upper-triangular factor $R$
//! updated via [`so_linalg::update_triangular_qr_panel_in_place`] and merged across
//! distributed workers via [`so_linalg::merge_triangular_qr_into`] with zero $\kappa(X)^2$
//! normal-equation conditioning loss.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use so_core::{CoefficientRow, ConfInt, SoError, SoResult, SummaryTable, validate_finite_slice};
use so_dist::{ContinuousDist, StudentT};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, Workspace, gram_xtx, map_error, mat_mul_t,
    merge_triangular_qr_into, solve_upper_in_place, symmetrize,
    triangular_qr_merge_workspace_bytes, triangular_qr_panel_workspace_bytes,
    update_triangular_qr_panel_in_place, validate_finite_mat,
};

use crate::descriptive::{validate_alpha, validate_finite_scalar};

const MEAN_VAR_BLOCK_SIZE: usize = 256;
const QR_SINGLE_STAGE_CAP: usize = 256;
const QR_PANEL_CHUNK_ROWS: usize = 4096;

/// Unified streaming and parallel-mergeable online estimator contract.
pub trait OnlineStat: Sized + Send + Sync {
    /// Borrowed single-observation input type.
    type Obs<'a>;
    /// Borrowed contiguous or matrix batch input type.
    type Batch<'a>;

    /// Incorporate a single observation into the accumulator.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::DimensionMismatch`] on invalid input.
    fn fit_one(&mut self, obs: Self::Obs<'_>) -> SoResult<()>;

    /// Incorporate a batch of observations into the accumulator.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::DimensionMismatch`] on invalid input.
    fn fit_slice(&mut self, batch: Self::Batch<'_>) -> SoResult<()>;

    /// Merge another compatible accumulator's sufficient statistics into `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::InvalidInput`] if `other` is
    /// incompatible with `self`.
    fn merge(&mut self, other: &Self) -> SoResult<()>;

    /// Total number of observations accumulated so far.
    fn n_obs(&self) -> u64;
}

// ============================================================================
// 1. OnlineMeanVar (Pébay 2008 4-moment streaming + parallel merge)
// ============================================================================

/// Streaming 4-moment univariate accumulator (mean, variance, skewness, excess kurtosis,
/// min, max) using Pébay (2008) numerically stable single-pass updates and exact parallel
/// Chan–Golub–LeVeque / Pébay merge formulas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct OnlineMeanVar {
    n: u64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    min: Option<f64>,
    max: Option<f64>,
}

impl OnlineMeanVar {
    /// Create an empty [`OnlineMeanVar`] accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min: None,
            max: None,
        }
    }

    #[inline]
    fn push_unchecked(&mut self, x: f64) {
        let n1 = self.n as f64;
        self.n += 1;
        let nf = self.n as f64;
        let delta = x - self.mean;
        let delta_n = delta / nf;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;
        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (nf * nf - 3.0 * nf + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (nf - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
        self.min = Some(match self.min {
            Some(cur) => cur.min(x),
            None => x,
        });
        self.max = Some(match self.max {
            Some(cur) => cur.max(x),
            None => x,
        });
    }

    /// Sample mean $\bar{x}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs == 0`.
    pub fn mean(&self) -> SoResult<f64> {
        if self.n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "OnlineMeanVar::mean".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        Ok(self.mean)
    }

    /// Variance $M_2 / (n - \text{ddof})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs <= ddof`.
    pub fn variance(&self, ddof: usize) -> SoResult<f64> {
        let req = (ddof as u64).saturating_add(1);
        if self.n < req {
            return Err(SoError::InsufficientObservations {
                context: "OnlineMeanVar::variance".to_owned(),
                required: ddof + 1,
                actual: self.n as usize,
            });
        }
        Ok((self.m2 / ((self.n - ddof as u64) as f64)).max(0.0))
    }

    /// Standard deviation $\sqrt{\operatorname{Var}(X)}$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::variance`].
    pub fn std_dev(&self, ddof: usize) -> SoResult<f64> {
        Ok(self.variance(ddof)?.sqrt())
    }

    /// Population-scaled sample skewness $\frac{\sqrt{n} M_3}{M_2^{3/2}}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs < 3`, or
    /// [`SoError::InvalidInput`] if `M_2 == 0`.
    pub fn skewness(&self) -> SoResult<f64> {
        if self.n < 3 {
            return Err(SoError::InsufficientObservations {
                context: "OnlineMeanVar::skewness".to_owned(),
                required: 3,
                actual: self.n as usize,
            });
        }
        if self.m2 <= 0.0 {
            return Err(SoError::InvalidInput(
                "OnlineMeanVar::skewness undefined for zero variance".to_owned(),
            ));
        }
        Ok(((self.n as f64).sqrt() * self.m3) / self.m2.powf(1.5))
    }

    /// Population-scaled excess kurtosis $\frac{n M_4}{M_2^2} - 3$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs < 4`, or
    /// [`SoError::InvalidInput`] if `M_2 == 0`.
    pub fn excess_kurtosis(&self) -> SoResult<f64> {
        if self.n < 4 {
            return Err(SoError::InsufficientObservations {
                context: "OnlineMeanVar::excess_kurtosis".to_owned(),
                required: 4,
                actual: self.n as usize,
            });
        }
        if self.m2 <= 0.0 {
            return Err(SoError::InvalidInput(
                "OnlineMeanVar::excess_kurtosis undefined for zero variance".to_owned(),
            ));
        }
        Ok(((self.n as f64) * self.m4) / (self.m2 * self.m2) - 3.0)
    }

    /// Running minimum observation, or `None` if empty.
    #[inline]
    #[must_use]
    pub const fn min(&self) -> Option<f64> {
        self.min
    }

    /// Running maximum observation, or `None` if empty.
    #[inline]
    #[must_use]
    pub const fn max(&self) -> Option<f64> {
        self.max
    }

    /// Sum of squared deviations $M_2 = \sum (x_i - \bar{x})^2$.
    #[inline]
    #[must_use]
    pub const fn sum_sq_dev(&self) -> f64 {
        self.m2
    }

    /// Uncentered sum of squares $\sum x_i^2 = M_2 + n \bar{x}^2$.
    #[inline]
    #[must_use]
    pub fn sum_sq_uncentered(&self) -> f64 {
        self.m2 + (self.n as f64) * self.mean * self.mean
    }
}

impl OnlineStat for OnlineMeanVar {
    type Obs<'a> = f64;
    type Batch<'a> = &'a [f64];

    fn fit_one(&mut self, obs: f64) -> SoResult<()> {
        validate_finite_scalar("obs", obs)?;
        self.push_unchecked(obs);
        Ok(())
    }

    fn fit_slice(&mut self, batch: &[f64]) -> SoResult<()> {
        validate_finite_slice("batch", batch)?;
        for chunk in batch.chunks(MEAN_VAR_BLOCK_SIZE) {
            let mut local = Self::new();
            for &x in chunk {
                local.push_unchecked(x);
            }
            self.merge(&local)?;
        }
        Ok(())
    }

    fn merge(&mut self, other: &Self) -> SoResult<()> {
        if other.n == 0 {
            return Ok(());
        }
        if self.n == 0 {
            *self = other.clone();
            return Ok(());
        }
        let na = self.n as f64;
        let nb = other.n as f64;
        let n_tot = self.n.checked_add(other.n).ok_or_else(|| {
            SoError::NumericalInstability("OnlineMeanVar n_obs overflow".to_owned())
        })?;
        let nf = n_tot as f64;

        let delta = other.mean - self.mean;
        let d2 = delta * delta;
        let d3 = d2 * delta;
        let d4 = d2 * d2;

        let mean_new = self.mean + (nb / nf) * delta;
        let m2_new = self.m2 + other.m2 + d2 * (na * nb / nf);
        let m3_new = self.m3
            + other.m3
            + d3 * (na * nb * (na - nb)) / (nf * nf)
            + 3.0 * delta * (na * other.m2 - nb * self.m2) / nf;
        let m4_new = self.m4
            + other.m4
            + d4 * (na * nb * (na * na - na * nb + nb * nb)) / (nf * nf * nf)
            + 6.0 * d2 * (na * na * other.m2 + nb * nb * self.m2) / (nf * nf)
            + 4.0 * delta * (na * other.m3 - nb * self.m3) / nf;

        self.n = n_tot;
        self.mean = mean_new;
        self.m2 = m2_new;
        self.m3 = m3_new;
        self.m4 = m4_new;
        self.min = match (self.min, other.min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.max = match (self.max, other.max) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        Ok(())
    }

    #[inline]
    fn n_obs(&self) -> u64 {
        self.n
    }
}

// ============================================================================
// 2. OnlineCov (Pébay pairwise covariance + BLAS-3 gram_xtx batch merge)
// ============================================================================

/// Streaming multivariate mean and covariance accumulator using BLAS-3 [`gram_xtx`]
/// block centering and exact Pébay (2008) parallel covariance merging.
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineCov {
    dim: usize,
    n: u64,
    mean: Vec<f64>,
    c_mat: Mat<f64>,
}

impl OnlineCov {
    /// Construct an empty `dim`-dimensional streaming covariance accumulator (`dim >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0`.
    pub fn new(dim: usize) -> SoResult<Self> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "OnlineCov requires dim >= 1".to_owned(),
            ));
        }
        Ok(Self {
            dim,
            n: 0,
            mean: vec![0.0_f64; dim],
            c_mat: Mat::<f64>::zeros(dim, dim),
        })
    }

    /// Feature dimension $p$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Running mean vector $\bar{x} \in \mathbb{R}^p$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs == 0`.
    pub fn mean(&self) -> SoResult<&[f64]> {
        if self.n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "OnlineCov::mean".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        Ok(&self.mean)
    }

    /// Covariance matrix $C / (n - \text{ddof})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs <= ddof`.
    pub fn cov(&self, ddof: usize) -> SoResult<Mat<f64>> {
        let req = (ddof as u64).saturating_add(1);
        if self.n < req {
            return Err(SoError::InsufficientObservations {
                context: "OnlineCov::cov".to_owned(),
                required: ddof + 1,
                actual: self.n as usize,
            });
        }
        let denom = (self.n - ddof as u64) as f64;
        let mut out = Mat::from_fn(self.dim, self.dim, |i, j| self.c_mat[(i, j)] / denom);
        symmetrize(&mut out)?;
        Ok(out)
    }

    /// Pearson correlation matrix derived from the accumulated covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs < 2` or
    /// [`SoError::InvalidInput`] if any coordinate has zero variance.
    pub fn corr(&self) -> SoResult<Mat<f64>> {
        let cov = self.cov(1)?;
        let mut inv_sd = Vec::with_capacity(self.dim);
        for j in 0..self.dim {
            let v = cov[(j, j)];
            if !v.is_finite() || v <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "OnlineCov::corr: zero variance on coordinate {j}"
                )));
            }
            inv_sd.push(1.0 / v.sqrt());
        }
        let mut r = Mat::from_fn(self.dim, self.dim, |i, j| {
            if i == j {
                1.0
            } else {
                (cov[(i, j)] * inv_sd[i] * inv_sd[j]).clamp(-1.0, 1.0)
            }
        });
        symmetrize(&mut r)?;
        Ok(r)
    }
}

impl OnlineStat for OnlineCov {
    type Obs<'a> = &'a [f64];
    type Batch<'a> = MatRef<'a, f64>;

    fn fit_one(&mut self, obs: &[f64]) -> SoResult<()> {
        if obs.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "OnlineCov::fit_one".to_owned(),
                expected: self.dim,
                actual: obs.len(),
            });
        }
        validate_finite_slice("obs", obs)?;
        self.n += 1;
        let nf = self.n as f64;
        let mut delta = vec![0.0_f64; self.dim];
        let mut delta2 = vec![0.0_f64; self.dim];
        for j in 0..self.dim {
            let d = obs[j] - self.mean[j];
            delta[j] = d;
            self.mean[j] += d / nf;
            delta2[j] = obs[j] - self.mean[j];
        }
        for i in 0..self.dim {
            let di = delta[i];
            for j in i..self.dim {
                let inc = 0.5 * (di * delta2[j] + delta[j] * delta2[i]);
                let val = self.c_mat[(i, j)] + inc;
                self.c_mat[(i, j)] = val;
                self.c_mat[(j, i)] = val;
            }
        }
        Ok(())
    }

    fn fit_slice(&mut self, batch: MatRef<'_, f64>) -> SoResult<()> {
        if batch.ncols() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "OnlineCov::fit_slice".to_owned(),
                expected: self.dim,
                actual: batch.ncols(),
            });
        }
        let nrows = batch.nrows();
        if nrows == 0 {
            return Ok(());
        }
        validate_finite_mat("batch", batch)?;

        let mut start = 0usize;
        while start < nrows {
            let end = (start + QR_PANEL_CHUNK_ROWS).min(nrows);
            let m = end - start;
            let mf = m as f64;

            let mut block_mean = vec![0.0_f64; self.dim];
            for i in start..end {
                for (j, slot) in block_mean.iter_mut().enumerate() {
                    *slot += batch[(i, j)];
                }
            }
            for slot in &mut block_mean {
                *slot /= mf;
            }

            let mut centered = Mat::<f64>::zeros(m, self.dim);
            for r in 0..m {
                let src = start + r;
                for (j, &mj) in block_mean.iter().enumerate() {
                    centered[(r, j)] = batch[(src, j)] - mj;
                }
            }
            let mut block_c = gram_xtx(centered.as_ref())?;
            symmetrize(&mut block_c)?;

            let block_state = Self {
                dim: self.dim,
                n: m as u64,
                mean: block_mean,
                c_mat: block_c,
            };
            self.merge(&block_state)?;
            start = end;
        }
        Ok(())
    }

    fn merge(&mut self, other: &Self) -> SoResult<()> {
        if other.dim != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "OnlineCov::merge".to_owned(),
                expected: self.dim,
                actual: other.dim,
            });
        }
        if other.n == 0 {
            return Ok(());
        }
        if self.n == 0 {
            *self = other.clone();
            return Ok(());
        }
        let na = self.n as f64;
        let nb = other.n as f64;
        let n_tot = self
            .n
            .checked_add(other.n)
            .ok_or_else(|| SoError::NumericalInstability("OnlineCov n_obs overflow".to_owned()))?;
        let nf = n_tot as f64;
        let factor = (na * nb) / nf;

        let mut delta = vec![0.0_f64; self.dim];
        for j in 0..self.dim {
            let d = other.mean[j] - self.mean[j];
            delta[j] = d;
            self.mean[j] += (nb / nf) * d;
        }
        for i in 0..self.dim {
            let di = delta[i];
            for j in i..self.dim {
                let val = self.c_mat[(i, j)] + other.c_mat[(i, j)] + factor * di * delta[j];
                self.c_mat[(i, j)] = val;
                self.c_mat[(j, i)] = val;
            }
        }
        self.n = n_tot;
        Ok(())
    }

    #[inline]
    fn n_obs(&self) -> u64 {
        self.n
    }
}

// ============================================================================
// 3. P2Quantile (Jain & Chlamtac 1985 O(1)-memory streaming quantile)
// ============================================================================

/// Jain & Chlamtac (1985) $P^2$ $O(1)$-memory streaming quantile estimator for a target
/// probability $q \in (0, 1)$, supporting deterministic piecewise-linear ECDF mixture merging.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct P2Quantile {
    q: f64,
    n: u64,
    init_buf: Vec<f64>,
    h: [f64; 5],
    pos: [i64; 5],
    npos: [f64; 5],
    dn: [f64; 5],
}

impl P2Quantile {
    /// Construct a new $P^2$ quantile estimator targeting probability `q` strictly in `(0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `q` is not in `(0, 1)`.
    pub fn new(q: f64) -> SoResult<Self> {
        validate_alpha("q", q)?;
        Ok(Self {
            q,
            n: 0,
            init_buf: Vec::with_capacity(5),
            h: [0.0; 5],
            pos: [1, 2, 3, 4, 5],
            npos: [1.0, 1.0 + 2.0 * q, 1.0 + 4.0 * q, 3.0 + 2.0 * q, 5.0],
            dn: [0.0, 0.5 * q, q, 0.5 * (1.0 + q), 1.0],
        })
    }

    /// Target quantile probability $q \in (0, 1)$.
    #[inline]
    #[must_use]
    pub const fn target_q(&self) -> f64 {
        self.q
    }

    /// Current estimated $q$-quantile.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs == 0`.
    pub fn quantile(&self) -> SoResult<f64> {
        if self.n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "P2Quantile::quantile".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if self.n < 5 {
            let mut s = self.init_buf.clone();
            s.sort_by(f64::total_cmp);
            let idx = (self.q * ((s.len() - 1) as f64)).floor() as usize;
            let frac = self.q * ((s.len() - 1) as f64) - (idx as f64);
            let hi = (idx + 1).min(s.len() - 1);
            return Ok(s[idx] + frac * (s[hi] - s[idx]));
        }
        Ok(self.h[2])
    }

    #[inline]
    fn push_unchecked(&mut self, x: f64) {
        if self.n < 5 {
            self.init_buf.push(x);
            self.n += 1;
            if self.n == 5 {
                self.init_buf.sort_by(f64::total_cmp);
                self.h.copy_from_slice(&self.init_buf[..5]);
                self.init_buf.clear();
                self.pos = [1, 2, 3, 4, 5];
                self.npos = [
                    1.0,
                    1.0 + 2.0 * self.q,
                    1.0 + 4.0 * self.q,
                    3.0 + 2.0 * self.q,
                    5.0,
                ];
            }
            return;
        }

        let k = if x < self.h[0] {
            self.h[0] = x;
            0usize
        } else if x < self.h[1] {
            0usize
        } else if x < self.h[2] {
            1usize
        } else if x < self.h[3] {
            2usize
        } else if x <= self.h[4] {
            3usize
        } else {
            self.h[4] = x;
            3usize
        };

        for p in &mut self.pos[(k + 1)..5] {
            *p += 1;
        }
        for (np, &d) in self.npos.iter_mut().zip(self.dn.iter()) {
            *np += d;
        }
        self.n += 1;

        for i in 1..=3 {
            let d = self.npos[i] - (self.pos[i] as f64);
            if (d >= 1.0 && self.pos[i + 1] - self.pos[i] > 1)
                || (d <= -1.0 && self.pos[i - 1] - self.pos[i] < -1)
            {
                let s: i64 = if d >= 0.0 { 1 } else { -1 };
                let sf = s as f64;
                let pi = self.pos[i] as f64;
                let pm = self.pos[i - 1] as f64;
                let pp = self.pos[i + 1] as f64;
                let hi_par = self.h[i]
                    + (sf / (pp - pm))
                        * ((pi - pm + sf) * (self.h[i + 1] - self.h[i]) / (pp - pi)
                            + (pp - pi - sf) * (self.h[i] - self.h[i - 1]) / (pi - pm));
                if self.h[i - 1] < hi_par && hi_par < self.h[i + 1] {
                    self.h[i] = hi_par;
                } else {
                    let nbr = if s > 0 { i + 1 } else { i - 1 };
                    self.h[i] +=
                        sf * (self.h[nbr] - self.h[i]) / ((self.pos[nbr] - self.pos[i]) as f64);
                }
                self.pos[i] += s;
            }
        }
    }

    #[inline]
    fn approx_cdf(&self, z: f64) -> f64 {
        if z <= self.h[0] {
            return 0.0;
        }
        if z >= self.h[4] {
            return 1.0;
        }
        let denom = ((self.n - 1).max(1)) as f64;
        for k in 0..4 {
            if z <= self.h[k + 1] {
                let pk = ((self.pos[k] - 1) as f64) / denom;
                let pk1 = ((self.pos[k + 1] - 1) as f64) / denom;
                let span = self.h[k + 1] - self.h[k];
                if span <= 0.0 {
                    return pk1;
                }
                return pk + (pk1 - pk) * ((z - self.h[k]) / span);
            }
        }
        1.0
    }
}

impl OnlineStat for P2Quantile {
    type Obs<'a> = f64;
    type Batch<'a> = &'a [f64];

    fn fit_one(&mut self, obs: f64) -> SoResult<()> {
        validate_finite_scalar("obs", obs)?;
        self.push_unchecked(obs);
        Ok(())
    }

    fn fit_slice(&mut self, batch: &[f64]) -> SoResult<()> {
        validate_finite_slice("batch", batch)?;
        for &x in batch {
            self.push_unchecked(x);
        }
        Ok(())
    }

    fn merge(&mut self, other: &Self) -> SoResult<()> {
        if (self.q - other.q).abs() > 1e-12 {
            return Err(SoError::InvalidInput(format!(
                "P2Quantile::merge target q mismatch: {} vs {}",
                self.q, other.q
            )));
        }
        if other.n == 0 {
            return Ok(());
        }
        if self.n == 0 {
            *self = other.clone();
            return Ok(());
        }
        if other.n < 5 {
            for &x in &other.init_buf {
                self.push_unchecked(x);
            }
            return Ok(());
        }
        if self.n < 5 {
            let mut merged = other.clone();
            for &x in &self.init_buf {
                merged.push_unchecked(x);
            }
            *self = merged;
            return Ok(());
        }

        let na = self.n as f64;
        let nb = other.n as f64;
        let n_tot = self
            .n
            .checked_add(other.n)
            .ok_or_else(|| SoError::NumericalInstability("P2Quantile n_obs overflow".to_owned()))?;
        let nf = n_tot as f64;

        let z_min = self.h[0].min(other.h[0]);
        let z_max = self.h[4].max(other.h[4]);
        let targets = [0.0, 0.5 * self.q, self.q, 0.5 * (1.0 + self.q), 1.0];

        let mut new_h = [0.0_f64; 5];
        new_h[0] = z_min;
        new_h[4] = z_max;
        for idx in 1..=3 {
            let target = targets[idx];
            let mut lo = z_min;
            let mut hi = z_max;
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                let fm = (na * self.approx_cdf(mid) + nb * other.approx_cdf(mid)) / nf;
                if fm < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            new_h[idx] = 0.5 * (lo + hi);
        }

        let n_tot_i64 = i64::try_from(n_tot).map_err(|_| {
            SoError::NumericalInstability("P2Quantile n_obs exceeds i64::MAX".to_owned())
        })?;
        let span = (n_tot - 1) as f64;
        let mut new_npos = [0.0_f64; 5];
        let mut new_pos = [0_i64; 5];
        for (i, &target) in targets.iter().enumerate() {
            new_npos[i] = 1.0 + span * target;
            new_pos[i] = new_npos[i].round() as i64;
        }
        new_pos[0] = 1;
        new_pos[4] = n_tot_i64;
        for i in 1..4 {
            if new_pos[i] <= new_pos[i - 1] {
                new_pos[i] = new_pos[i - 1] + 1;
            }
        }
        for i in (1..4).rev() {
            if new_pos[i] >= new_pos[i + 1] {
                new_pos[i] = new_pos[i + 1] - 1;
            }
        }

        self.n = n_tot;
        self.h = new_h;
        self.pos = new_pos;
        self.npos = new_npos;
        Ok(())
    }

    #[inline]
    fn n_obs(&self) -> u64 {
        self.n
    }
}

// ============================================================================
// 4. OnlineQr & OnlineOls (O(p^2) chunked/MapReduce triangular QR)
// ============================================================================

/// Streaming and MapReduce-mergeable upper-triangular QR factorizer maintaining only an
/// $O(k^2)$ upper-triangular matrix $R \in \mathbb{R}^{k \times k}$ updated via
/// [`update_triangular_qr_panel_in_place`] and merged via [`merge_triangular_qr_into`].
#[derive(Debug, Clone)]
pub struct OnlineQr {
    ncols: usize,
    n_obs: u64,
    r: Mat<f64>,
    staged: Vec<f64>,
}

impl OnlineQr {
    /// Construct an empty `ncols`-column streaming QR accumulator (`ncols >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `ncols == 0`.
    pub fn new(ncols: usize) -> SoResult<Self> {
        if ncols == 0 {
            return Err(SoError::InvalidInput(
                "OnlineQr requires ncols >= 1".to_owned(),
            ));
        }
        Ok(Self {
            ncols,
            n_obs: 0,
            r: Mat::<f64>::zeros(ncols, ncols),
            staged: Vec::new(),
        })
    }

    /// Number of columns $k$.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Flush any staged single-row observations into the upper-triangular factor $R$.
    ///
    /// # Errors
    ///
    /// Propagates workspace or QR errors from `so-linalg`.
    pub fn flush(&mut self) -> SoResult<()> {
        if self.staged.is_empty() {
            return Ok(());
        }
        let m = self.staged.len() / self.ncols;
        let mut panel = Mat::<f64>::zeros(m, self.ncols);
        for row in 0..m {
            let base = row * self.ncols;
            for col in 0..self.ncols {
                panel[(row, col)] = self.staged[base + col];
            }
        }
        let ws_bytes = triangular_qr_panel_workspace_bytes(m, self.ncols).map_err(map_error)?;
        let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
        update_triangular_qr_panel_in_place(self.r.as_mut(), panel.as_ref(), &mut ws)
            .map_err(map_error)?;
        self.staged.clear();
        Ok(())
    }

    /// Flush staged rows and borrow the $k \times k$ upper-triangular factor $R$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::flush`].
    pub fn r_factor(&mut self) -> SoResult<MatRef<'_, f64>> {
        self.flush()?;
        Ok(self.r.as_ref())
    }

    /// Return an owned $k \times k$ upper-triangular factor $R$ without mutating `self`.
    ///
    /// # Errors
    ///
    /// Propagates workspace or QR errors from `so-linalg`.
    pub fn r_matrix(&self) -> SoResult<Mat<f64>> {
        if self.staged.is_empty() {
            return Ok(self.r.clone());
        }
        let mut copy = self.clone();
        copy.flush()?;
        Ok(copy.r)
    }
}

impl OnlineStat for OnlineQr {
    type Obs<'a> = &'a [f64];
    type Batch<'a> = MatRef<'a, f64>;

    fn fit_one(&mut self, obs: &[f64]) -> SoResult<()> {
        if obs.len() != self.ncols {
            return Err(SoError::DimensionMismatch {
                context: "OnlineQr::fit_one".to_owned(),
                expected: self.ncols,
                actual: obs.len(),
            });
        }
        validate_finite_slice("obs", obs)?;
        self.staged.extend_from_slice(obs);
        self.n_obs += 1;
        if self.staged.len() >= QR_SINGLE_STAGE_CAP * self.ncols {
            self.flush()?;
        }
        Ok(())
    }

    fn fit_slice(&mut self, batch: MatRef<'_, f64>) -> SoResult<()> {
        if batch.ncols() != self.ncols {
            return Err(SoError::DimensionMismatch {
                context: "OnlineQr::fit_slice".to_owned(),
                expected: self.ncols,
                actual: batch.ncols(),
            });
        }
        let nrows = batch.nrows();
        if nrows == 0 {
            return Ok(());
        }
        validate_finite_mat("batch", batch)?;
        self.flush()?;

        let max_panel = nrows.min(QR_PANEL_CHUNK_ROWS);
        let ws_bytes =
            triangular_qr_panel_workspace_bytes(max_panel, self.ncols).map_err(map_error)?;
        let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
        let mut panel_buf = Mat::<f64>::zeros(max_panel, self.ncols);

        let mut start = 0usize;
        while start < nrows {
            let end = (start + max_panel).min(nrows);
            let m = end - start;
            if m == max_panel {
                for r in 0..m {
                    let src = start + r;
                    for c in 0..self.ncols {
                        panel_buf[(r, c)] = batch[(src, c)];
                    }
                }
                update_triangular_qr_panel_in_place(self.r.as_mut(), panel_buf.as_ref(), &mut ws)
                    .map_err(map_error)?;
            } else {
                let mut tail = Mat::<f64>::zeros(m, self.ncols);
                for r in 0..m {
                    let src = start + r;
                    for c in 0..self.ncols {
                        tail[(r, c)] = batch[(src, c)];
                    }
                }
                update_triangular_qr_panel_in_place(self.r.as_mut(), tail.as_ref(), &mut ws)
                    .map_err(map_error)?;
            }
            start = end;
        }
        self.n_obs = self
            .n_obs
            .checked_add(nrows as u64)
            .ok_or_else(|| SoError::NumericalInstability("OnlineQr n_obs overflow".to_owned()))?;
        Ok(())
    }

    fn merge(&mut self, other: &Self) -> SoResult<()> {
        if other.ncols != self.ncols {
            return Err(SoError::DimensionMismatch {
                context: "OnlineQr::merge".to_owned(),
                expected: self.ncols,
                actual: other.ncols,
            });
        }
        if other.n_obs == 0 {
            return Ok(());
        }
        let other_r = other.r_matrix()?;
        if self.n_obs == 0 {
            self.r = other_r;
            self.n_obs = other.n_obs;
            self.staged.clear();
            return Ok(());
        }
        self.flush()?;
        let ws_bytes = triangular_qr_merge_workspace_bytes(self.ncols).map_err(map_error)?;
        let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
        let mut r_out = Mat::<f64>::zeros(self.ncols, self.ncols);
        merge_triangular_qr_into(self.r.as_ref(), other_r.as_ref(), r_out.as_mut(), &mut ws)
            .map_err(map_error)?;
        self.r = r_out;
        self.n_obs = self
            .n_obs
            .checked_add(other.n_obs)
            .ok_or_else(|| SoError::NumericalInstability("OnlineQr n_obs overflow".to_owned()))?;
        Ok(())
    }

    #[inline]
    fn n_obs(&self) -> u64 {
        self.n_obs
    }
}

/// Fitted inference summary returned by [`OnlineOls::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineOlsResult {
    /// Parameter names (length $p_d$).
    pub names: Vec<String>,
    /// Exact OLS coefficients $\hat{\beta} = R_{XX}^{-1} r_{Xy}$.
    pub coefficients: Vec<f64>,
    /// Homoskedastic OLS standard errors.
    pub std_errors: Vec<f64>,
    /// Two-sided $t$-statistics.
    pub t_stats: Vec<f64>,
    /// Two-sided $t_{\nu}$ $p$-values.
    pub p_values: Vec<f64>,
    /// Two-sided $(1 - \alpha)$ confidence intervals.
    pub conf_ints: Vec<ConfInt>,
    /// Homoskedastic covariance matrix $\hat{\sigma}^2 (X^\top X)^{-1}$.
    pub vcov: Mat<f64>,
    /// Residual sum of squares $\mathrm{RSS} = r_{yy}^2$.
    pub rss: f64,
    /// Estimated residual standard deviation $\hat{\sigma} = \sqrt{\mathrm{RSS} / \nu}$.
    pub sigma_hat: f64,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Total number of observations $n$.
    pub n_obs: u64,
    /// Residual degrees of freedom $\nu = n - p_d$.
    pub df_resid: f64,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Whether an intercept was included.
    pub fit_intercept: bool,
}

impl OnlineOlsResult {
    /// Render coefficients and fit statistics as a publication [`SummaryTable`].
    #[must_use]
    pub fn summary_table(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("Online QR OLS Regression Results");
        tbl.metadata
            .push(("Observations".to_owned(), self.n_obs.to_string()));
        tbl.metadata
            .push(("DF Residuals".to_owned(), format!("{:.0}", self.df_resid)));
        tbl.metadata
            .push(("R-squared".to_owned(), format!("{:.6}", self.r_squared)));
        tbl.metadata.push((
            "Adj. R-squared".to_owned(),
            format!("{:.6}", self.adj_r_squared),
        ));
        tbl.metadata
            .push(("Sigma".to_owned(), format!("{:.6}", self.sigma_hat)));
        for i in 0..self.coefficients.len() {
            tbl.rows.push(CoefficientRow {
                name: self.names[i].clone(),
                estimate: self.coefficients[i],
                std_error: self.std_errors[i],
                statistic: self.t_stats[i],
                p_value: self.p_values[i],
                conf_int: self.conf_ints[i],
            });
        }
        tbl
    }
}

/// Streaming and MapReduce-mergeable exact OLS regression backed by [`OnlineQr`] ($O(p^2)$
/// memory, zero $\kappa(X)^2$ normal-equation loss).
#[derive(Debug, Clone)]
pub struct OnlineOls {
    n_features: usize,
    fit_intercept: bool,
    qr: OnlineQr,
    y_stats: OnlineMeanVar,
}

impl OnlineOls {
    /// Construct an empty streaming OLS accumulator for `n_features` predictors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_features == 0 && !fit_intercept`.
    pub fn new(n_features: usize, fit_intercept: bool) -> SoResult<Self> {
        let p_d = n_features + usize::from(fit_intercept);
        if p_d == 0 {
            return Err(SoError::InvalidInput(
                "OnlineOls requires at least one predictor or an intercept".to_owned(),
            ));
        }
        Ok(Self {
            n_features,
            fit_intercept,
            qr: OnlineQr::new(p_d + 1)?,
            y_stats: OnlineMeanVar::new(),
        })
    }

    /// Number of non-intercept features $p$.
    #[inline]
    #[must_use]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Whether an intercept column is prepended automatically.
    #[inline]
    #[must_use]
    pub const fn fit_intercept(&self) -> bool {
        self.fit_intercept
    }

    /// Total design dimension $p_d = p + \mathbf{1}(\text{fit\_intercept})$.
    #[inline]
    #[must_use]
    pub const fn design_dim(&self) -> usize {
        self.n_features + if self.fit_intercept { 1 } else { 0 }
    }

    /// Solve exact OLS estimates, homoskedastic covariance, and $t_{\nu}$ inference at
    /// significance level `alpha` without mutating `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs <= design_dim()`,
    /// [`SoError::SingularMatrix`] if $R_{XX}$ is rank-deficient, or
    /// [`SoError::DimensionMismatch`] / [`SoError::InvalidInput`] on invalid `names` or `alpha`.
    pub fn solve(&self, alpha: f64, names: Option<&[String]>) -> SoResult<OnlineOlsResult> {
        validate_alpha("alpha", alpha)?;
        let p_d = self.design_dim();
        let n = self.qr.n_obs();
        if n <= p_d as u64 {
            return Err(SoError::InsufficientObservations {
                context: "OnlineOls::solve".to_owned(),
                required: p_d + 1,
                actual: n as usize,
            });
        }

        let resolved_names: Vec<String> = match names {
            Some(ns) => {
                if ns.len() != p_d {
                    return Err(SoError::DimensionMismatch {
                        context: "OnlineOls::solve names".to_owned(),
                        expected: p_d,
                        actual: ns.len(),
                    });
                }
                ns.to_vec()
            }
            None => {
                let mut v = Vec::with_capacity(p_d);
                if self.fit_intercept {
                    v.push("(Intercept)".to_owned());
                }
                for j in 0..self.n_features {
                    v.push(format!("x{j}"));
                }
                v
            }
        };

        let r_aug = self.qr.r_matrix()?;
        let r_xx = Mat::from_fn(p_d, p_d, |i, j| if i <= j { r_aug[(i, j)] } else { 0.0 });
        let mut beta: Vec<f64> = (0..p_d).map(|i| r_aug[(i, p_d)]).collect();
        let r_yy = r_aug[(p_d, p_d)];

        let rank_chk = ColPivQrSolver::factor_equilibrated(r_xx.as_ref())?;
        if rank_chk.rank() < p_d {
            return Err(SoError::SingularMatrix(format!(
                "OnlineOls::solve: design matrix is rank-deficient (rank {} < {})",
                rank_chk.rank(),
                p_d
            )));
        }

        solve_upper_in_place(r_xx.as_ref(), &mut beta)?;

        let mut r_inv = Mat::<f64>::zeros(p_d, p_d);
        let mut col_e = vec![0.0_f64; p_d];
        for j in 0..p_d {
            col_e.fill(0.0);
            col_e[j] = 1.0;
            solve_upper_in_place(r_xx.as_ref(), &mut col_e)?;
            for i in 0..=j {
                r_inv[(i, j)] = col_e[i];
            }
        }
        let mut xtx_inv = mat_mul_t(r_inv.as_ref(), r_inv.as_ref())?;
        symmetrize(&mut xtx_inv)?;

        let rss = (r_yy * r_yy).max(0.0);
        let df_resid = (n - p_d as u64) as f64;
        let sigma2 = rss / df_resid;
        let sigma_hat = sigma2.sqrt();

        let mut vcov = Mat::from_fn(p_d, p_d, |i, j| sigma2 * xtx_inv[(i, j)]);
        symmetrize(&mut vcov)?;

        let t_dist = StudentT::new(df_resid)?;
        let t_crit = t_dist.isf(0.5 * alpha);
        let mut std_errors = Vec::with_capacity(p_d);
        let mut t_stats = Vec::with_capacity(p_d);
        let mut p_values = Vec::with_capacity(p_d);
        let mut conf_ints = Vec::with_capacity(p_d);

        for j in 0..p_d {
            let se = vcov[(j, j)].max(0.0).sqrt();
            let (t_val, p_val) = if se > 0.0 {
                let tv = beta[j] / se;
                (tv, (2.0 * t_dist.sf(tv.abs())).clamp(0.0, 1.0))
            } else if beta[j] == 0.0 {
                (0.0, 1.0)
            } else {
                (f64::INFINITY.copysign(beta[j]), 0.0)
            };
            let hw = t_crit * se;
            let ci = ConfInt::new(beta[j] - hw, beta[j] + hw, 1.0 - alpha)?;
            std_errors.push(se);
            t_stats.push(t_val);
            p_values.push(p_val);
            conf_ints.push(ci);
        }

        let tss = if self.fit_intercept {
            self.y_stats.sum_sq_dev()
        } else {
            self.y_stats.sum_sq_uncentered()
        };
        let r_squared = if tss > 0.0 {
            1.0 - rss / tss
        } else if rss == 0.0 {
            1.0
        } else {
            0.0
        };
        let df_tot = if self.fit_intercept {
            (n - 1) as f64
        } else {
            n as f64
        };
        let adj_r_squared = if df_resid > 0.0 && df_tot > 0.0 {
            1.0 - (1.0 - r_squared) * (df_tot / df_resid)
        } else {
            r_squared
        };

        Ok(OnlineOlsResult {
            names: resolved_names,
            coefficients: beta,
            std_errors,
            t_stats,
            p_values,
            conf_ints,
            vcov,
            rss,
            sigma_hat,
            r_squared,
            adj_r_squared,
            n_obs: n,
            df_resid,
            alpha,
            fit_intercept: self.fit_intercept,
        })
    }

    /// Convenience wrapper for [`Self::solve`] at `alpha = 0.05` with default names.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::solve`].
    pub fn solve_default(&self) -> SoResult<OnlineOlsResult> {
        self.solve(0.05, None)
    }
}

impl OnlineStat for OnlineOls {
    type Obs<'a> = (&'a [f64], f64);
    type Batch<'a> = (MatRef<'a, f64>, &'a [f64]);

    fn fit_one(&mut self, (x, y): (&[f64], f64)) -> SoResult<()> {
        if x.len() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "OnlineOls::fit_one".to_owned(),
                expected: self.n_features,
                actual: x.len(),
            });
        }
        validate_finite_slice("x", x)?;
        validate_finite_scalar("y", y)?;
        let mut row = Vec::with_capacity(self.design_dim() + 1);
        if self.fit_intercept {
            row.push(1.0);
        }
        row.extend_from_slice(x);
        row.push(y);
        self.qr.fit_one(&row)?;
        self.y_stats.fit_one(y)?;
        Ok(())
    }

    fn fit_slice(&mut self, (x, y): (MatRef<'_, f64>, &[f64])) -> SoResult<()> {
        let nrows = x.nrows();
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "OnlineOls::fit_slice features".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        if y.len() != nrows {
            return Err(SoError::DimensionMismatch {
                context: "OnlineOls::fit_slice y".to_owned(),
                expected: nrows,
                actual: y.len(),
            });
        }
        if nrows == 0 {
            return Ok(());
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        self.qr.flush()?;

        let k = self.design_dim() + 1;
        let offset = usize::from(self.fit_intercept);
        let max_panel = nrows.min(QR_PANEL_CHUNK_ROWS);
        let ws_bytes = triangular_qr_panel_workspace_bytes(max_panel, k).map_err(map_error)?;
        let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
        let mut panel_buf = Mat::<f64>::zeros(max_panel, k);

        let mut start = 0usize;
        while start < nrows {
            let end = (start + max_panel).min(nrows);
            let m = end - start;
            if m == max_panel {
                for r in 0..m {
                    let src = start + r;
                    if self.fit_intercept {
                        panel_buf[(r, 0)] = 1.0;
                    }
                    for c in 0..self.n_features {
                        panel_buf[(r, offset + c)] = x[(src, c)];
                    }
                    panel_buf[(r, k - 1)] = y[src];
                }
                update_triangular_qr_panel_in_place(
                    self.qr.r.as_mut(),
                    panel_buf.as_ref(),
                    &mut ws,
                )
                .map_err(map_error)?;
            } else {
                let mut tail = Mat::<f64>::zeros(m, k);
                for r in 0..m {
                    let src = start + r;
                    if self.fit_intercept {
                        tail[(r, 0)] = 1.0;
                    }
                    for c in 0..self.n_features {
                        tail[(r, offset + c)] = x[(src, c)];
                    }
                    tail[(r, k - 1)] = y[src];
                }
                update_triangular_qr_panel_in_place(self.qr.r.as_mut(), tail.as_ref(), &mut ws)
                    .map_err(map_error)?;
            }
            start = end;
        }
        self.qr.n_obs =
            self.qr.n_obs.checked_add(nrows as u64).ok_or_else(|| {
                SoError::NumericalInstability("OnlineOls n_obs overflow".to_owned())
            })?;
        self.y_stats.fit_slice(y)?;
        Ok(())
    }

    fn merge(&mut self, other: &Self) -> SoResult<()> {
        if self.n_features != other.n_features || self.fit_intercept != other.fit_intercept {
            return Err(SoError::InvalidInput(
                "OnlineOls::merge incompatible feature count or intercept flag".to_owned(),
            ));
        }
        self.qr.merge(&other.qr)?;
        self.y_stats.merge(&other.y_stats)?;
        Ok(())
    }

    #[inline]
    fn n_obs(&self) -> u64 {
        self.qr.n_obs()
    }
}

// ============================================================================
// 5. OnlineGroupBy<K, S>
// ============================================================================

/// Deterministic `BTreeMap`-backed streaming grouped aggregator supporting arbitrary
/// [`OnlineStat`] accumulators and parallel merge.
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineGroupBy<K: Ord + Clone + Send + Sync, S: OnlineStat> {
    groups: BTreeMap<K, S>,
}

impl<K: Ord + Clone + Send + Sync, S: OnlineStat> Default for OnlineGroupBy<K, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord + Clone + Send + Sync, S: OnlineStat> OnlineGroupBy<K, S> {
    /// Construct an empty grouped streaming aggregator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            groups: BTreeMap::new(),
        }
    }

    /// Update group `key` with one observation, initializing missing groups via `init`.
    ///
    /// # Errors
    ///
    /// Propagates errors from `init` or [`OnlineStat::fit_one`].
    pub fn fit_one_with<F>(&mut self, key: K, obs: S::Obs<'_>, init: F) -> SoResult<()>
    where
        F: FnOnce() -> SoResult<S>,
    {
        if let Some(acc) = self.groups.get_mut(&key) {
            acc.fit_one(obs)
        } else {
            let mut acc = init()?;
            acc.fit_one(obs)?;
            self.groups.insert(key, acc);
            Ok(())
        }
    }

    /// Update group `key` with one observation when `S: Default`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`OnlineStat::fit_one`].
    pub fn fit_one(&mut self, key: K, obs: S::Obs<'_>) -> SoResult<()>
    where
        S: Default,
    {
        self.groups.entry(key).or_default().fit_one(obs)
    }

    /// Merge another grouped aggregator into `self` (union of keys, merging overlapping groups).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`OnlineStat::merge`].
    pub fn merge(&mut self, other: &Self) -> SoResult<()>
    where
        S: Clone,
    {
        for (key, rhs) in &other.groups {
            if let Some(lhs) = self.groups.get_mut(key) {
                lhs.merge(rhs)?;
            } else {
                self.groups.insert(key.clone(), rhs.clone());
            }
        }
        Ok(())
    }

    /// Borrow all accumulated groups in deterministic key order.
    #[inline]
    #[must_use]
    pub const fn groups(&self) -> &BTreeMap<K, S> {
        &self.groups
    }

    /// Borrow the accumulator for `key`, if present.
    #[inline]
    #[must_use]
    pub fn get(&self, key: &K) -> Option<&S> {
        self.groups.get(key)
    }

    /// Number of distinct groups.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    /// `true` if no groups have been inserted yet.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Total number of observations across all groups.
    #[must_use]
    pub fn n_obs(&self) -> u64 {
        self.groups.values().map(OnlineStat::n_obs).sum()
    }
}
