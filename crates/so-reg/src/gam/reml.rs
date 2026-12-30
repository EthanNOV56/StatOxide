//! Wood (2011) outer REML/ML smoothness selection, rank-preserving multi-penalty
//! $\ln|S_\lambda|_+$ (Appendix B with full off-diagonal congruence updates), working-weight
//! reverse-mode adjoint gradients, Bayesian/Marra–Wood covariances, and Wood (2013) smooth
//! hypothesis tests.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_linalg::{
    CholeskyJitterPolicy, CholeskySolver, EquilibratedCholesky, Mat, MatRef, Par, ProductWorkspace,
    SymEigSolver, Workspace, col_ref_from_slice, frobenius_norm, map_error, mat_mul, mat_mul_t,
    mat_vec_mul, mat_vec_mul_into, mat_vec_update, solve_lower_in_place,
    solve_lower_transpose_in_place,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs_b,
};
use so_special::{
    betainc, digamma, expit, gammaincc, gauss_legendre_nodes_weights, lgamma, norm_sf, trigamma,
};

use crate::glm::{GlmFamily, GlmLink};
use crate::utils::{HALF_LN_2PI, norm_pdf, quad_form, symmetrize};

/// Smoothing-parameter selection criterion for [`crate::gam::GamModel`] and [`crate::gam::BamModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GamSmoothingMethod {
    /// Generalized Cross-Validation (`GCV.Cp` with unknown scale).
    Gcv,
    /// Un-Biased Risk Estimator / Mallows' $C_p$ (`GCV.Cp` with known unit scale $\phi = 1$).
    Ubre,
    /// Wood (2011) Restricted Maximum Likelihood (`REML`, default for `fit_spec`).
    #[default]
    Reml,
    /// Wood (2011) Laplace Maximum Likelihood (`ML`).
    Ml,
    /// Fixed user-supplied smoothing parameters $\lambda$ (no outer optimization).
    Fixed,
}

/// Wood (2013) approximate significance test row for a single smooth term.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothTestRow {
    /// Smooth term label (e.g. `"tp(x0)"`, `"te(x0, x1)"`).
    pub term_label: String,
    /// Effective degrees of freedom $\operatorname{tr}(F_s)$.
    pub edf: f64,
    /// Reference degrees of freedom $r = \operatorname{clamp}(\mathrm{edf1}_s, 1, K_{\max})$.
    pub ref_df: f64,
    /// Test statistic ($F$ when dispersion is estimated, $\chi^2$ when unit dispersion).
    pub stat: f64,
    /// Approximate $p$-value (Wood 2013).
    pub p_value: f64,
    /// `true` if `stat` is an $F$-statistic, `false` if $\chi^2$.
    pub is_f_test: bool,
}

/// Plain inner product (zero `.mul_add()` outside `so_linalg::with_fma`/`with_simd`).
#[inline]
pub(crate) fn plain_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        acc += ai * bi;
    }
    acc
}

/// Plain Frobenius inner product $\operatorname{tr}(A^\top B)$.
#[inline]
pub(crate) fn plain_frob_inner(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    if let (Some(sa), Some(sb)) = (a.try_as_col_major_slice(), b.try_as_col_major_slice()) {
        return plain_dot(sa, sb);
    }
    let mut acc = 0.0_f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            acc += a[(i, j)] * b[(i, j)];
        }
    }
    acc
}

/// Compute $\operatorname{tr}(A B)$ for square matrices of equal dimension.
#[inline]
fn trace_ab(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    let mut acc = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            acc += a[(i, j)] * b[(j, i)];
        }
    }
    acc
}

// ============================================================================
// 1. Wood (2011, Appendix B) Rank-Preserving ln|S_lambda|_+ Engine
// ============================================================================

/// Preprocessed penalty block for one smooth term (single or multi-penalty).
#[derive(Debug, Clone)]
pub(crate) struct PenaltyBlock {
    /// Column offset of this smooth block inside the full $p$-column design matrix.
    pub(crate) col_offset: usize,
    /// Block width $p_s$.
    pub(crate) width: usize,
    /// Global indices of smoothing parameters $\lambda_j$ belonging to this block.
    pub(crate) pen_indices: Vec<usize>,
    /// Original block-local penalty matrices $S_j^{(s)} \in \mathbb{R}^{p_s \times p_s}$.
    pub(crate) local_penalties: Vec<Mat<f64>>,
    /// Orthonormal range basis $U_{+, s} \in \mathbb{R}^{p_s \times r_s}$ of the combined penalty.
    pub(crate) u_plus: Mat<f64>,
    /// Effective combined penalty rank $r_s$.
    pub(crate) rank: usize,
    /// Precomputed positive eigenvalues for single-penalty blocks (`pen_indices.len() == 1`).
    pub(crate) single_log_det_const: f64,
    /// Projected full-rank $r_s \times r_s$ penalty matrices $\tilde{S}_j = U_{+,s}^\top S_j^{(s)} U_{+,s}$
    /// for multi-penalty blocks (`pen_indices.len() >= 2`).
    pub(crate) projected_penalties: Vec<Mat<f64>>,
}

/// Evaluation of $\ln|S_\lambda|_+$ together with exact 1st and optional 2nd derivatives wrt $\rho = \ln\lambda$.
pub(crate) struct PenaltyLogDetEval {
    pub(crate) log_det: f64,
    pub(crate) grad: Vec<f64>,
    pub(crate) hess: Option<Mat<f64>>,
}

impl PenaltyBlock {
    /// Precompute the one-time fixed nullspace projection $U_{+, s}$ and range penalties $\tilde{S}_j$.
    pub(crate) fn new(
        col_offset: usize,
        width: usize,
        pen_indices: Vec<usize>,
        local_penalties: Vec<Mat<f64>>,
    ) -> SoResult<Self> {
        if pen_indices.len() != local_penalties.len() || local_penalties.is_empty() {
            return Err(SoError::InvalidInput(
                "PenaltyBlock requires non-empty aligned penalty indices and matrices".to_owned(),
            ));
        }
        let mut s_bar = Mat::zeros(width, width);
        for s in &local_penalties {
            let fnrm = frobenius_norm(s.as_ref())?;
            if fnrm > 0.0 && fnrm.is_finite() {
                for j in 0..width {
                    for i in 0..width {
                        s_bar[(i, j)] += s[(i, j)] / fnrm;
                    }
                }
            }
        }
        symmetrize(&mut s_bar)?;
        let eig = SymEigSolver::factor(s_bar.as_ref())?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();
        let max_ev = vals.last().copied().unwrap_or(0.0);
        let tol = (width as f64) * 1e-11 * max_ev;
        let pos_cols: Vec<usize> = (0..width)
            .filter(|&i| max_ev > 0.0 && vals[i] > tol)
            .collect();
        let rank = pos_cols.len();
        let mut u_plus = Mat::zeros(width, rank);
        for (dst, &src) in pos_cols.iter().enumerate() {
            for i in 0..width {
                u_plus[(i, dst)] = vecs[(i, src)];
            }
        }

        if local_penalties.len() == 1 {
            let eig1 = SymEigSolver::factor(local_penalties[0].as_ref())?;
            let vals1 = eig1.eigenvalues();
            let max1 = vals1.last().copied().unwrap_or(0.0);
            let tol1 = (width as f64) * 1e-11 * max1;
            let mut log_const = 0.0_f64;
            let mut r1 = 0usize;
            for &v in vals1 {
                if max1 > 0.0 && v > tol1 {
                    log_const += v.ln();
                    r1 += 1;
                }
            }
            Ok(Self {
                col_offset,
                width,
                pen_indices,
                local_penalties,
                u_plus,
                rank: r1,
                single_log_det_const: log_const,
                projected_penalties: Vec::new(),
            })
        } else {
            let mut projected = Vec::with_capacity(local_penalties.len());
            for s in &local_penalties {
                let su = mat_mul(s.as_ref(), u_plus.as_ref())?;
                let mut sp = mat_mul(u_plus.as_ref().transpose(), su.as_ref())?;
                symmetrize(&mut sp)?;
                projected.push(sp);
            }
            Ok(Self {
                col_offset,
                width,
                pen_indices,
                local_penalties,
                u_plus,
                rank,
                single_log_det_const: 0.0,
                projected_penalties: projected,
            })
        }
    }

    /// Evaluate Wood (2011) Appendix B rank-preserving $\ln|S_{\lambda, s}|_+$ and exact derivatives
    /// WITH full off-diagonal congruence updates (`#133 #2`).
    pub(crate) fn eval_log_det(
        &self,
        rho: &[f64],
        need_hess: bool,
    ) -> SoResult<(f64, Vec<f64>, Option<Mat<f64>>)> {
        let m_loc = self.pen_indices.len();
        if self.rank == 0 {
            return Ok((
                0.0,
                vec![0.0; m_loc],
                need_hess.then(|| Mat::zeros(m_loc, m_loc)),
            ));
        }
        if m_loc == 1 {
            let r_j = rho[self.pen_indices[0]];
            let ld = (self.rank as f64) * r_j + self.single_log_det_const;
            return Ok((
                ld,
                vec![self.rank as f64],
                need_hess.then(|| Mat::zeros(1, 1)),
            ));
        }

        let r_s = self.rank;
        let lambdas: Vec<f64> = self.pen_indices.iter().map(|&idx| rho[idx].exp()).collect();
        let mut a_mats: Vec<Mat<f64>> = self.projected_penalties.clone();
        let mut q = r_s;
        let mut log_det_scale = 0.0_f64;

        while q > 0 {
            let mut weights = vec![0.0_f64; m_loc];
            let mut w_max = 0.0_f64;
            for j in 0..m_loc {
                let sub = a_mats[j]
                    .as_ref()
                    .submatrix(0, 0, q, q)
                    .map_err(map_error)?;
                let fnrm = frobenius_norm(sub)?;
                let wj = lambdas[j] * fnrm;
                weights[j] = wj;
                if wj > w_max {
                    w_max = wj;
                }
            }
            if !w_max.is_finite() || w_max <= 0.0 {
                break;
            }
            let dom_thresh = 1e-7 * w_max;
            let mut a_dom = Mat::zeros(q, q);
            for j in 0..m_loc {
                if weights[j] >= dom_thresh {
                    let c = lambdas[j] / w_max;
                    for col in 0..q {
                        for row in 0..q {
                            a_dom[(row, col)] += c * a_mats[j][(row, col)];
                        }
                    }
                }
            }
            symmetrize(&mut a_dom)?;
            let eig = SymEigSolver::factor_with_par(a_dom.as_ref(), Par::Seq)?;
            let gammas = eig.eigenvalues();
            let v_mat = eig.eigenvectors();
            let g_max = gammas[q - 1];
            if !g_max.is_finite() || g_max <= 0.0 {
                break;
            }
            let r_d = gammas.iter().filter(|&&g| g > 3e-11 * g_max).count();
            if r_d == 0 {
                break;
            }

            // Apply full block-orthogonal congruence Q = blkdiag(V, I_{r_s - q}) to every A_j (#133 #2).
            let tail = r_s - q;
            for a_j in &mut a_mats {
                let top_left = a_j.as_ref().submatrix(0, 0, q, q).map_err(map_error)?;
                let av = mat_mul(top_left, v_mat)?;
                let vt_av = mat_mul(v_mat.transpose(), av.as_ref())?;
                if tail > 0 {
                    // Update off-diagonal blocks A_j[0..q, q..r_s] <- V^T A_j[0..q, q..r_s]
                    // and A_j[q..r_s, 0..q] <- A_j[q..r_s, 0..q] V!
                    let top_right = a_j.as_ref().submatrix(0, q, q, tail).map_err(map_error)?;
                    let bot_left = a_j.as_ref().submatrix(q, 0, tail, q).map_err(map_error)?;
                    let tr_new = mat_mul(v_mat.transpose(), top_right)?;
                    let bl_new = mat_mul(bot_left, v_mat)?;
                    for col in 0..tail {
                        for row in 0..q {
                            a_j[(row, q + col)] = tr_new[(row, col)];
                        }
                    }
                    for col in 0..q {
                        for row in 0..tail {
                            a_j[(q + row, col)] = bl_new[(row, col)];
                        }
                    }
                }
                for col in 0..q {
                    for row in 0..q {
                        a_j[(row, col)] = vt_av[(row, col)];
                    }
                }
                symmetrize(a_j)?;
            }

            // Scale dominant rows & columns (all r_s entries!) by d_i = (w_max * gamma_i)^{-1/2}.
            for (i, &gamma_i) in gammas.iter().enumerate().skip(q - r_d) {
                let prod = w_max * gamma_i;
                let d_i = prod.sqrt().recip();
                log_det_scale += prod.ln();
                for a_j in &mut a_mats {
                    for c in 0..r_s {
                        a_j[(i, c)] *= d_i;
                    }
                    for r in 0..r_s {
                        a_j[(r, i)] *= d_i;
                    }
                }
            }
            q -= r_d;
        }

        // Assemble O(1)-conditioned M = sum_j lambda_j A_j.
        let mut m_mat = Mat::zeros(r_s, r_s);
        for (j, a_j) in a_mats.iter().enumerate() {
            let lam = lambdas[j];
            for col in 0..r_s {
                for row in 0..r_s {
                    m_mat[(row, col)] += lam * a_j[(row, col)];
                }
            }
        }
        symmetrize(&mut m_mat)?;

        let (m_log_det, m_inv) = match EquilibratedCholesky::factor_with_policy(
            m_mat.as_ref(),
            CholeskyJitterPolicy::Strict,
        ) {
            Ok(chol) => (chol.log_det(), chol.inverse()?),
            Err(_) => {
                let eig = SymEigSolver::factor_with_par(m_mat.as_ref(), Par::Seq)?;
                let evs = eig.eigenvalues();
                let ev_max = evs.last().copied().unwrap_or(1.0).max(1e-30);
                let floor = 1e-13 * ev_max;
                let mut ld = 0.0_f64;
                let vecs = eig.eigenvectors();
                let mut inv = Mat::zeros(r_s, r_s);
                for (k, &ev) in evs.iter().enumerate() {
                    let e_safe = ev.max(floor);
                    ld += e_safe.ln();
                    let inv_e = 1.0 / e_safe;
                    for col in 0..r_s {
                        let vc = vecs[(col, k)] * inv_e;
                        for row in 0..r_s {
                            inv[(row, col)] += vecs[(row, k)] * vc;
                        }
                    }
                }
                symmetrize(&mut inv)?;
                (ld, inv)
            }
        };

        let mut b_mats = Vec::with_capacity(m_loc);
        let mut grad = Vec::with_capacity(m_loc);
        for j in 0..m_loc {
            let mut b_j = mat_mul(m_inv.as_ref(), a_mats[j].as_ref())?;
            let lam = lambdas[j];
            for col in 0..r_s {
                for row in 0..r_s {
                    b_j[(row, col)] *= lam;
                }
            }
            let mut tr = 0.0_f64;
            for i in 0..r_s {
                tr += b_j[(i, i)];
            }
            grad.push(tr);
            b_mats.push(b_j);
        }

        let hess = if need_hess {
            let mut h_loc = Mat::zeros(m_loc, m_loc);
            for j in 0..m_loc {
                for k in j..m_loc {
                    let tr_jk = trace_ab(b_mats[j].as_ref(), b_mats[k].as_ref());
                    let val = if j == k { grad[j] - tr_jk } else { -tr_jk };
                    h_loc[(j, k)] = val;
                    h_loc[(k, j)] = val;
                }
            }
            Some(h_loc)
        } else {
            None
        };

        Ok((log_det_scale + m_log_det, grad, hess))
    }
}

/// Evaluate total $\ln|S_\lambda|_+$ and exact 1st / optional 2nd derivatives across all penalty blocks.
pub(crate) fn eval_total_penalty_log_det(
    blocks: &[PenaltyBlock],
    rho: &[f64],
    need_hess: bool,
) -> SoResult<PenaltyLogDetEval> {
    let m_tot = rho.len();
    let mut total_ld = 0.0_f64;
    let mut grad = vec![0.0_f64; m_tot];
    let mut hess = need_hess.then(|| Mat::zeros(m_tot, m_tot));

    for blk in blocks {
        let (ld_b, g_b, h_b) = blk.eval_log_det(rho, need_hess)?;
        total_ld += ld_b;
        for (loc, &glob) in blk.pen_indices.iter().enumerate() {
            grad[glob] += g_b[loc];
        }
        if let (Some(h_tot), Some(h_loc)) = (hess.as_mut(), h_b.as_ref()) {
            for (li, &gi) in blk.pen_indices.iter().enumerate() {
                for (lj, &gj) in blk.pen_indices.iter().enumerate() {
                    h_tot[(gi, gj)] += h_loc[(li, lj)];
                }
            }
        }
    }
    Ok(PenaltyLogDetEval {
        log_det: total_ld,
        grad,
        hess,
    })
}

/// Assemble the block-diagonal range basis $U_+ \in \mathbb{R}^{p \times (p - M_0)}$ across all blocks.
pub(crate) fn assemble_u_plus(p: usize, blocks: &[PenaltyBlock]) -> (Mat<f64>, usize) {
    let total_rank: usize = blocks.iter().map(|b| b.rank).sum();
    let m0 = p.saturating_sub(total_rank);
    let mut u_plus = Mat::zeros(p, total_rank);
    let mut col_off = 0usize;
    for blk in blocks {
        for j in 0..blk.rank {
            for i in 0..blk.width {
                u_plus[(blk.col_offset + i, col_off + j)] = blk.u_plus[(i, j)];
            }
        }
        col_off += blk.rank;
    }
    (u_plus, m0)
}

/// Assemble full $p \times p$ combined penalty $S_\lambda = \sum_j \lambda_j S_j$.
pub(crate) fn assemble_full_penalty(
    p: usize,
    blocks: &[PenaltyBlock],
    lambdas: &[f64],
    out: &mut Mat<f64>,
) {
    if let Some(s) = out.try_as_col_major_slice_mut() {
        s.fill(0.0);
    } else {
        for j in 0..p {
            for i in 0..p {
                out[(i, j)] = 0.0;
            }
        }
    }
    for blk in blocks {
        let off = blk.col_offset;
        let w = blk.width;
        for (&p_idx, s_loc) in blk.pen_indices.iter().zip(blk.local_penalties.iter()) {
            let lam = lambdas[p_idx];
            if lam == 0.0 {
                continue;
            }
            for j in 0..w {
                for i in 0..w {
                    out[(off + i, off + j)] += lam * s_loc[(i, j)];
                }
            }
        }
    }
}

/// Compute $S_j v$ into `out` for a single global penalty index `j`.
fn mul_single_penalty_vec(blocks: &[PenaltyBlock], j: usize, v: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for blk in blocks {
        if let Some(loc) = blk.pen_indices.iter().position(|&idx| idx == j) {
            let off = blk.col_offset;
            let w = blk.width;
            let s_loc = &blk.local_penalties[loc];
            for r in 0..w {
                let mut acc = 0.0_f64;
                for c in 0..w {
                    acc += s_loc[(r, c)] * v[off + c];
                }
                out[off + r] = acc;
            }
            return;
        }
    }
}

/// Compute $\operatorname{tr}(A S_j)$ directly on the $p_s \times p_s$ diagonal block of `a`.
fn trace_mat_single_penalty(blocks: &[PenaltyBlock], j: usize, a: MatRef<'_, f64>) -> f64 {
    for blk in blocks {
        if let Some(loc) = blk.pen_indices.iter().position(|&idx| idx == j) {
            let off = blk.col_offset;
            let w = blk.width;
            let s_loc = &blk.local_penalties[loc];
            let mut acc = 0.0_f64;
            for c in 0..w {
                for r in 0..w {
                    acc += a[(off + r, off + c)] * s_loc[(r, c)];
                }
            }
            return acc;
        }
    }
    0.0
}

// ============================================================================
// 2. Family/Link Derivatives (1st, 2nd, 3rd) & Saturated Log-Likelihood
// ============================================================================

/// Evaluate $(\mu, \mu', \mu'', \mu''')$ for any [`GlmLink`].
#[inline]
fn link_derivs_123(link: GlmLink, eta: f64) -> (f64, f64, f64, f64) {
    match link {
        GlmLink::Identity => (eta, 1.0, 0.0, 0.0),
        GlmLink::Log | GlmLink::Power(0.0) => {
            let m = eta.clamp(-300.0, 300.0).exp();
            (m, m, m, m)
        }
        GlmLink::Logit => {
            let m = expit(eta).clamp(1e-15, 1.0 - 1e-15);
            let d1 = m * (1.0 - m);
            let d2 = d1 * (1.0 - 2.0 * m);
            let d3 = d1 * (1.0 - 6.0 * d1);
            (m, d1, d2, d3)
        }
        GlmLink::Probit => {
            let m = link.inv_link(eta);
            let phi = norm_pdf(eta);
            let d1 = phi.max(1e-15);
            let d2 = -eta * phi;
            let d3 = (eta * eta - 1.0) * phi;
            (m, d1, d2, d3)
        }
        GlmLink::CLogLog => {
            let e = eta.clamp(-35.0, 3.6).exp();
            let m = (-(-e).exp_m1()).clamp(1e-15, 1.0 - 1e-15);
            let d1 = (e * (-e).exp()).max(1e-15);
            let d2 = d1 * (1.0 - e);
            let d3 = d1 * (1.0 - 3.0 * e + e * e);
            (m, d1, d2, d3)
        }
        GlmLink::Inverse => {
            let m = 1.0 / eta;
            let m2 = m * m;
            let m3 = m2 * m;
            (m, -m2, 2.0 * m3, -6.0 * m3 * m)
        }
        GlmLink::InverseSquared => {
            let m = eta.powf(-0.5);
            let d1 = -0.5 * eta.powf(-1.5);
            let d2 = 0.75 * eta.powf(-2.5);
            let d3 = -1.875 * eta.powf(-3.5);
            (m, d1, d2, d3)
        }
        GlmLink::Sqrt => (eta * eta, 2.0 * eta, 2.0, 0.0),
        GlmLink::Power(p) => {
            let a = 1.0 / p;
            let m = eta.powf(a);
            let d1 = a * eta.powf(a - 1.0);
            let d2 = a * (a - 1.0) * eta.powf(a - 2.0);
            let d3 = a * (a - 1.0) * (a - 2.0) * eta.powf(a - 3.0);
            (m, d1, d2, d3)
        }
    }
}

/// Evaluate $(V(\mu), V'(\mu), V''(\mu))$ for any [`GlmFamily`].
#[inline]
fn family_variance_12(family: GlmFamily, mu: f64) -> (f64, f64, f64) {
    match family {
        GlmFamily::Gaussian => (1.0, 0.0, 0.0),
        GlmFamily::Binomial | GlmFamily::QuasiBinomial => {
            let m = mu.clamp(1e-12, 1.0 - 1e-12);
            (m * (1.0 - m), 1.0 - 2.0 * m, -2.0)
        }
        GlmFamily::Poisson | GlmFamily::QuasiPoisson => (mu.max(1e-12), 1.0, 0.0),
        GlmFamily::Gamma => {
            let m = mu.max(1e-12);
            (m * m, 2.0 * m, 2.0)
        }
        GlmFamily::InverseGaussian => {
            let m = mu.max(1e-12);
            (m * m * m, 3.0 * m * m, 6.0 * m)
        }
        GlmFamily::NegativeBinomial { alpha } => {
            let m = mu.max(1e-12);
            (m + alpha * m * m, 1.0 + 2.0 * alpha * m, 2.0 * alpha)
        }
        GlmFamily::Tweedie { var_power: p } => {
            if p == 0.0 {
                (1.0, 0.0, 0.0)
            } else {
                let m = mu.max(1e-12);
                (
                    m.powf(p),
                    p * m.powf(p - 1.0),
                    p * (p - 1.0) * m.powf(p - 2.0),
                )
            }
        }
    }
}

/// Compute exact observed working weight $w_i = \frac{1}{2} w_{0,i} \partial^2_\eta d(y_i, \mu_i)$,
/// Fisher weight $w_{F,i} = w_{0,i} (\mu'_i)^2 / V_i$, and $\partial_{\eta_i} w_i$ (`#131 §2.2`).
#[inline]
pub(crate) fn working_weight_and_deriv(
    family: GlmFamily,
    link: GlmLink,
    yi: f64,
    ei: f64,
    w0: f64,
) -> (f64, f64, f64) {
    let (mu, d1, d2, d3) = link_derivs_123(link, ei);
    let (v, dv, d2v) = family_variance_12(family, mu);
    let v_safe = v.max(1e-15);
    let q = d1 / v_safe;
    let d1_sq = d1 * d1;
    let w_fisher = w0 * (d1_sq / v_safe);
    let v2 = v_safe * v_safe;
    let q1 = (d2 * v_safe - d1_sq * dv) / v2;
    let q2 = (d3 / v_safe) - (3.0 * d1 * d2 * dv + d1_sq * d1 * d2v) / v2
        + (2.0 * d1_sq * d1 * dv * dv) / (v2 * v_safe);
    let resid = yi - mu;
    let w_obs = w0 * (d1 * q - resid * q1);
    let dw_deta = w0 * (d2 * q + 2.0 * d1 * q1 - resid * q2);
    (w_obs, w_fisher, dw_deta)
}

/// Exact saturated log-likelihood $\ell_{\text{sat}}(y, w_0, \phi)$ matching `mgcv`.
pub(crate) fn saturated_log_likelihood(family: GlmFamily, y: &[f64], w0: &[f64], phi: f64) -> f64 {
    let phi_s = phi.max(1e-30);
    match family {
        GlmFamily::Gaussian | GlmFamily::QuasiPoisson | GlmFamily::QuasiBinomial => {
            let mut acc = 0.0_f64;
            for &wi in w0 {
                acc += -HALF_LN_2PI - 0.5 * (phi_s / wi.max(1e-30)).ln();
            }
            acc
        }
        GlmFamily::Binomial => {
            // For Bernoulli/proportion with prior weights w0 as trials m_i:
            // l_sat = sum_i [ lgamma(m+1) - lgamma(m*y+1) - lgamma(m*(1-y)+1) + m*(y ln y + (1-y) ln(1-y)) ]
            let mut acc = 0.0_f64;
            for (&yi, &mi) in y.iter().zip(w0.iter()) {
                let y_m = mi * yi;
                let comb = lgamma(mi + 1.0) - lgamma(y_m + 1.0) - lgamma(mi - y_m + 1.0);
                let ent_y = if yi > 0.0 { yi * yi.ln() } else { 0.0 };
                let ent_1y = if yi < 1.0 {
                    (1.0 - yi) * (1.0 - yi).ln()
                } else {
                    0.0
                };
                acc += comb + mi * (ent_y + ent_1y);
            }
            acc
        }
        GlmFamily::Poisson => {
            let mut acc = 0.0_f64;
            for (&yi, &wi) in y.iter().zip(w0.iter()) {
                let term = if yi > 0.0 {
                    yi * yi.ln() - yi - lgamma(yi + 1.0)
                } else {
                    0.0
                };
                acc += wi * term;
            }
            acc
        }
        GlmFamily::Gamma => {
            let mut acc = 0.0_f64;
            for (&yi, &wi) in y.iter().zip(w0.iter()) {
                let k_i = wi / phi_s;
                acc += k_i * k_i.ln() - k_i - yi.max(1e-300).ln() - lgamma(k_i);
            }
            acc
        }
        GlmFamily::InverseGaussian => {
            let mut acc = 0.0_f64;
            for (&yi, &wi) in y.iter().zip(w0.iter()) {
                acc +=
                    -HALF_LN_2PI - 0.5 * (phi_s / wi.max(1e-30)).ln() - 1.5 * yi.max(1e-300).ln();
            }
            acc
        }
        GlmFamily::NegativeBinomial { alpha } => {
            if alpha <= 0.0 {
                return saturated_log_likelihood(GlmFamily::Poisson, y, w0, 1.0);
            }
            let r = 1.0 / alpha;
            let mut acc = 0.0_f64;
            for (&yi, &wi) in y.iter().zip(w0.iter()) {
                let y_log = if yi > 0.0 {
                    yi * (yi / (yi + r)).ln()
                } else {
                    0.0
                };
                let term =
                    lgamma(yi + r) - lgamma(r) - lgamma(yi + 1.0) + y_log + r * (r / (yi + r)).ln();
                acc += wi * term;
            }
            acc
        }
        GlmFamily::Tweedie { .. } => {
            let mut acc = 0.0_f64;
            for &wi in w0 {
                acc += -HALF_LN_2PI - 0.5 * (phi_s / wi.max(1e-30)).ln();
            }
            acc
        }
    }
}

/// Profile optimal scale $\hat{\phi}$ for Gamma REML/ML via 6-step scalar Newton on $\ln \phi$.
fn profile_gamma_scale(d_pen: f64, w0: &[f64], m0: usize, is_reml: bool, n_obs: usize) -> f64 {
    let denom = if is_reml {
        ((n_obs.saturating_sub(m0)).max(1)) as f64
    } else {
        (n_obs.max(1)) as f64
    };
    let mut log_phi = (d_pen / denom).clamp(1e-8, 1e6).ln();
    let m0_f = if is_reml { m0 as f64 } else { 0.0 };
    for _ in 0..8 {
        let phi = log_phi.exp();
        // V(log_phi) = D_p/(2*phi) - sum [k_i ln k_i - k_i - lgamma(k_i)] - 0.5*m0*log_phi
        // where k_i = w0_i / phi, dk_i / d(log_phi) = -k_i.
        // dV/d(log_phi) = -D_p/(2*phi) + sum k_i*(ln k_i - digamma(k_i)) - 0.5*m0
        // d2V/d(log_phi)^2 = D_p/(2*phi) - sum [k_i*(ln k_i - digamma(k_i)) + k_i*(1 - k_i*trigamma(k_i))]
        let mut g = -0.5 * d_pen / phi - 0.5 * m0_f;
        let mut h = 0.5 * d_pen / phi;
        for &wi in w0 {
            let k_i = (wi / phi).clamp(1e-12, 1e12);
            let diff = k_i.ln() - digamma(k_i);
            g += k_i * diff;
            h -= k_i * diff + k_i * (1.0 - k_i * trigamma(k_i));
        }
        if !g.is_finite() || !h.is_finite() || h <= 1e-12 {
            break;
        }
        let step = (g / h).clamp(-1.5, 1.5);
        log_phi = (log_phi - step).clamp(-18.0, 12.0);
        if step.abs() <= 1e-11 {
            break;
        }
    }
    log_phi.exp()
}

// ============================================================================
// 3. Gaussian + Identity Exact Sufficient-Stat REML / ML / GCV / UBRE Solver
// ============================================================================

/// Sufficient statistics $(R, f, \rho_\perp^2)$ from weighted QR of $[W^{1/2} X, W^{1/2} (y - o)]$.
///
/// Exact identity: $X^\top W X = R^\top R$, $X^\top W (y - o) = R^\top f$, and
/// $\|W^{1/2}(y - o - X\beta)\|_2^2 = \|f - R\beta\|_2^2 + \rho_\perp^2$.
/// Shared identically by dense `GamModel` AND streaming/discrete `BamModel`!
pub(crate) struct GaussianSufficientStats {
    pub(crate) n: usize,
    pub(crate) p: usize,
    pub(crate) xtx: Mat<f64>,
    pub(crate) xty: Vec<f64>,
    pub(crate) f_vec: Vec<f64>,
    pub(crate) r_mat: Mat<f64>,
    pub(crate) rho_perp_sq: f64,
    pub(crate) sum_log_w0: f64,
}

/// Evaluation of Gaussian REML / ML / GCV / UBRE objective at $\rho = \ln \lambda$.
pub(crate) struct GaussianCriterionEval {
    pub(crate) score: f64,
    pub(crate) beta: Vec<f64>,
    pub(crate) d_res: f64,
    pub(crate) h_inv: Mat<f64>,
    pub(crate) grad: Vec<f64>,
    pub(crate) hess: Option<Mat<f64>>,
}

/// Evaluate exact Gaussian criterion (`Reml`, `Ml`, `Gcv`, `Ubre`) + exact analytic gradient &
/// optional exact Newton Hessian directly from `GaussianSufficientStats` in $O(p^3)$.
#[allow(
    clippy::too_many_arguments,
    reason = "sufficient-stat criterion evaluation inputs"
)]
pub(crate) fn eval_gaussian_criterion(
    stats: &GaussianSufficientStats,
    blocks: &[PenaltyBlock],
    u_plus: MatRef<'_, f64>,
    m0: usize,
    rho: &[f64],
    method: GamSmoothingMethod,
    need_grad: bool,
    need_hess: bool,
) -> SoResult<GaussianCriterionEval> {
    let p = stats.p;
    let nf = stats.n as f64;
    let m_pen = rho.len();
    let lambdas: Vec<f64> = rho.iter().map(|&r| r.exp()).collect();

    let mut s_lam = Mat::zeros(p, p);
    assemble_full_penalty(p, blocks, &lambdas, &mut s_lam);

    let mut h_mat = Mat::from_fn(p, p, |i, j| stats.xtx[(i, j)] + s_lam[(i, j)]);
    symmetrize(&mut h_mat)?;

    // Factor H = X^T W X + S_lambda via EquilibratedCholesky with SymEig fallback.
    let (h_log_det, h_inv, beta) = match EquilibratedCholesky::factor_with_policy(
        h_mat.as_ref(),
        CholeskyJitterPolicy::Strict,
    ) {
        Ok(chol) => {
            let b = chol.solve(col_ref_from_slice(&stats.xty))?.into_vec();
            let inv = chol.inverse()?;
            (chol.log_det(), inv, b)
        }
        Err(_) => {
            let eig = SymEigSolver::factor_with_par(h_mat.as_ref(), Par::Seq)?;
            let (inv, _) = eig.psd_pinv_with_rank(1e-12)?;
            let b = mat_vec_mul(inv.as_ref(), &stats.xty)?;
            let evs = eig.eigenvalues();
            let ev_max = evs.last().copied().unwrap_or(1.0).max(1e-30);
            let floor = 1e-13 * ev_max;
            let ld: f64 = evs.iter().map(|&e| e.max(floor).ln()).sum();
            (ld, inv, b)
        }
    };

    // Exact cancellation-free residual deviance ||f - R beta||^2 + rho_perp^2.
    let r_beta = mat_vec_mul(stats.r_mat.as_ref(), &beta)?;
    let mut rss_proj = 0.0_f64;
    for (&fi, &rbi) in stats.f_vec.iter().zip(r_beta.iter()) {
        let diff = fi - rbi;
        rss_proj += diff * diff;
    }
    let d_res = (stats.rho_perp_sq + rss_proj).max(0.0);
    let pen_quad = quad_form(&beta, s_lam.as_ref())?.max(0.0);
    let d_pen = (d_res + pen_quad).max(1e-300);

    // Effective degrees of freedom tau = tr(H^{-1} X^T W X).
    let edf_total = trace_ab(h_inv.as_ref(), stats.xtx.as_ref()).clamp(1.0, nf - 1e-6);

    match method {
        GamSmoothingMethod::Gcv | GamSmoothingMethod::Ubre | GamSmoothingMethod::Fixed => {
            let denom = (nf - edf_total).max(1e-6);
            let score = if method == GamSmoothingMethod::Ubre {
                d_res / nf + 2.0 * edf_total / nf - 1.0
            } else {
                d_res * ((nf / denom) / denom)
            };
            let mut grad = vec![0.0_f64; m_pen];
            if need_grad && m_pen > 0 {
                // Exact GCV/UBRE gradient:
                // d(beta)/d(rho_j) = -lam_j H^{-1} S_j beta
                // d(d_res)/d(rho_j) = 2 * lam_j * (H^{-1} X^T W (y - X beta))^T S_j beta
                //                   = 2 * lam_j * (H^{-1} S_lambda beta)^T S_j beta (normal eqs!)
                // d(tau)/d(rho_j) = -lam_j * tr(S_j H^{-1} X^T W X H^{-1}).
                let s_lam_beta = mat_vec_mul(s_lam.as_ref(), &beta)?;
                let h_inv_s_lam_beta = mat_vec_mul(h_inv.as_ref(), &s_lam_beta)?;
                let h_xtx = mat_mul(h_inv.as_ref(), stats.xtx.as_ref())?;
                let m_mat = mat_mul(h_xtx.as_ref(), h_inv.as_ref())?;
                let mut sj_beta = vec![0.0_f64; p];
                for j in 0..m_pen {
                    let lam = lambdas[j];
                    mul_single_penalty_vec(blocks, j, &beta, &mut sj_beta);
                    let dd_res = 2.0 * lam * plain_dot(&h_inv_s_lam_beta, &sj_beta);
                    let d_tau = -lam * trace_mat_single_penalty(blocks, j, m_mat.as_ref());
                    grad[j] = if method == GamSmoothingMethod::Ubre {
                        dd_res / nf + 2.0 * d_tau / nf
                    } else {
                        let inv_d = 1.0 / denom;
                        let outer = nf * inv_d * inv_d;
                        outer * (dd_res + 2.0 * d_res * inv_d * d_tau)
                    };
                }
            }
            Ok(GaussianCriterionEval {
                score,
                beta,
                d_res,
                h_inv,
                grad,
                hess: None,
            })
        }
        GamSmoothingMethod::Reml => {
            let pen_eval = eval_total_penalty_log_det(blocks, rho, need_hess)?;
            let n_eff = (nf - (m0 as f64)).max(1.0);
            let phi_hat = (d_pen / n_eff).max(1e-300);
            let score = 0.5 * n_eff * (1.0 + (2.0 * PI * phi_hat).ln()) + 0.5 * h_log_det
                - 0.5 * pen_eval.log_det
                - 0.5 * stats.sum_log_w0;

            let mut grad = vec![0.0_f64; m_pen];
            let mut hess = need_hess.then(|| Mat::zeros(m_pen, m_pen));

            if need_grad || need_hess {
                let mut sj_betas: Vec<Vec<f64>> = Vec::with_capacity(m_pen);
                let mut d_dp = vec![0.0_f64; m_pen];
                let mut tr_hs = vec![0.0_f64; m_pen];
                for j in 0..m_pen {
                    let lam = lambdas[j];
                    let mut sjb = vec![0.0_f64; p];
                    mul_single_penalty_vec(blocks, j, &beta, &mut sjb);
                    let b_sj_b = plain_dot(&beta, &sjb);
                    d_dp[j] = lam * b_sj_b;
                    tr_hs[j] = lam * trace_mat_single_penalty(blocks, j, h_inv.as_ref());
                    grad[j] = 0.5 * d_dp[j] / phi_hat + 0.5 * tr_hs[j] - 0.5 * pen_eval.grad[j];
                    sj_betas.push(sjb);
                }

                if let (Some(h_out), Some(pen_h)) = (hess.as_mut(), pen_eval.hess.as_ref()) {
                    // Exact REML Hessian (#131 §2.2).
                    let mut h_inv_sjb: Vec<Vec<f64>> = Vec::with_capacity(m_pen);
                    for sjb in &sj_betas {
                        h_inv_sjb.push(mat_vec_mul(h_inv.as_ref(), sjb)?);
                    }
                    // Precompute H^{-1} S_j only on each penalty's active column block.
                    let mut h_inv_sj_mats: Vec<Mat<f64>> = Vec::with_capacity(m_pen);
                    for j in 0..m_pen {
                        let mut m_j = Mat::zeros(p, p);
                        for blk in blocks {
                            if let Some(loc) = blk.pen_indices.iter().position(|&idx| idx == j) {
                                let off = blk.col_offset;
                                let w = blk.width;
                                let h_sub = h_inv.as_ref().subcols(off, w).map_err(map_error)?;
                                let prod = mat_mul(h_sub, blk.local_penalties[loc].as_ref())?;
                                for col in 0..w {
                                    for row in 0..p {
                                        m_j[(row, off + col)] = prod[(row, col)];
                                    }
                                }
                                break;
                            }
                        }
                        h_inv_sj_mats.push(m_j);
                    }

                    for j in 0..m_pen {
                        for k in j..m_pen {
                            let d2_dp = if j == k { d_dp[j] } else { 0.0 }
                                - 2.0
                                    * lambdas[j]
                                    * lambdas[k]
                                    * plain_dot(&sj_betas[j], &h_inv_sjb[k]);
                            let tr_jk = lambdas[j]
                                * lambdas[k]
                                * trace_ab(h_inv_sj_mats[j].as_ref(), h_inv_sj_mats[k].as_ref());
                            let val = 0.5 * d2_dp / phi_hat
                                - (d_dp[j] * d_dp[k]) / (2.0 * n_eff * phi_hat * phi_hat)
                                + if j == k { 0.5 * tr_hs[j] } else { 0.0 }
                                - 0.5 * tr_jk
                                - 0.5 * pen_h[(j, k)];
                            h_out[(j, k)] = val;
                            h_out[(k, j)] = val;
                        }
                    }
                }
            }

            Ok(GaussianCriterionEval {
                score,
                beta,
                d_res,
                h_inv,
                grad,
                hess,
            })
        }
        GamSmoothingMethod::Ml => {
            let pen_eval = eval_total_penalty_log_det(blocks, rho, need_hess)?;
            let phi_hat = (d_pen / nf).max(1e-300);
            let r_tot = u_plus.ncols();
            let (h_pp_log_det, h_pp_inv) = if r_tot == 0 {
                (0.0, Mat::zeros(0, 0))
            } else {
                let hu = mat_mul(h_mat.as_ref(), u_plus)?;
                let mut h_pp = mat_mul(u_plus.transpose(), hu.as_ref())?;
                symmetrize(&mut h_pp)?;
                match EquilibratedCholesky::factor_with_policy(
                    h_pp.as_ref(),
                    CholeskyJitterPolicy::Strict,
                ) {
                    Ok(chol) => (chol.log_det(), chol.inverse()?),
                    Err(_) => {
                        let eig = SymEigSolver::factor_with_par(h_pp.as_ref(), Par::Seq)?;
                        let (inv, _) = eig.psd_pinv_with_rank(1e-12)?;
                        let evs = eig.eigenvalues();
                        let ev_max = evs.last().copied().unwrap_or(1.0).max(1e-30);
                        let floor = 1e-13 * ev_max;
                        let ld: f64 = evs.iter().map(|&e| e.max(floor).ln()).sum();
                        (ld, inv)
                    }
                }
            };
            let score = 0.5 * nf * (1.0 + (2.0 * PI * phi_hat).ln()) + 0.5 * h_pp_log_det
                - 0.5 * pen_eval.log_det
                - 0.5 * stats.sum_log_w0;

            let mut grad = vec![0.0_f64; m_pen];
            let mut hess = need_hess.then(|| Mat::zeros(m_pen, m_pen));
            if (need_grad || need_hess) && r_tot > 0 {
                // Q_pp = U_+ H_{++}^{-1} U_+^T (p x p).
                let u_hpp = mat_mul(u_plus, h_pp_inv.as_ref())?;
                let mut q_pp = mat_mul_t(u_hpp.as_ref(), u_plus)?;
                symmetrize(&mut q_pp)?;

                let mut sj_betas: Vec<Vec<f64>> = Vec::with_capacity(m_pen);
                let mut d_dp = vec![0.0_f64; m_pen];
                let mut tr_qs = vec![0.0_f64; m_pen];
                for j in 0..m_pen {
                    let lam = lambdas[j];
                    let mut sjb = vec![0.0_f64; p];
                    mul_single_penalty_vec(blocks, j, &beta, &mut sjb);
                    d_dp[j] = lam * plain_dot(&beta, &sjb);
                    tr_qs[j] = lam * trace_mat_single_penalty(blocks, j, q_pp.as_ref());
                    grad[j] = 0.5 * d_dp[j] / phi_hat + 0.5 * tr_qs[j] - 0.5 * pen_eval.grad[j];
                    sj_betas.push(sjb);
                }
                if let (Some(h_out), Some(pen_h)) = (hess.as_mut(), pen_eval.hess.as_ref()) {
                    let mut h_inv_sjb: Vec<Vec<f64>> = Vec::with_capacity(m_pen);
                    for sjb in &sj_betas {
                        h_inv_sjb.push(mat_vec_mul(h_inv.as_ref(), sjb)?);
                    }
                    let mut q_sj_mats: Vec<Mat<f64>> = Vec::with_capacity(m_pen);
                    for j in 0..m_pen {
                        let mut m_j = Mat::zeros(p, p);
                        for blk in blocks {
                            if let Some(loc) = blk.pen_indices.iter().position(|&idx| idx == j) {
                                let off = blk.col_offset;
                                let w = blk.width;
                                let q_sub = q_pp.as_ref().subcols(off, w).map_err(map_error)?;
                                let prod = mat_mul(q_sub, blk.local_penalties[loc].as_ref())?;
                                for col in 0..w {
                                    for row in 0..p {
                                        m_j[(row, off + col)] = prod[(row, col)];
                                    }
                                }
                                break;
                            }
                        }
                        q_sj_mats.push(m_j);
                    }
                    for j in 0..m_pen {
                        for k in j..m_pen {
                            let d2_dp = if j == k { d_dp[j] } else { 0.0 }
                                - 2.0
                                    * lambdas[j]
                                    * lambdas[k]
                                    * plain_dot(&sj_betas[j], &h_inv_sjb[k]);
                            let tr_jk = lambdas[j]
                                * lambdas[k]
                                * trace_ab(q_sj_mats[j].as_ref(), q_sj_mats[k].as_ref());
                            let val = 0.5 * d2_dp / phi_hat
                                - (d_dp[j] * d_dp[k]) / (2.0 * nf * phi_hat * phi_hat)
                                + if j == k { 0.5 * tr_qs[j] } else { 0.0 }
                                - 0.5 * tr_jk
                                - 0.5 * pen_h[(j, k)];
                            h_out[(j, k)] = val;
                            h_out[(k, j)] = val;
                        }
                    }
                }
            }
            Ok(GaussianCriterionEval {
                score,
                beta,
                d_res,
                h_inv,
                grad,
                hess,
            })
        }
    }
}

/// Solve an SPD-safeguarded Newton step $H_{\text{reg}} \delta = -g$ with eigenvalue clamping.
fn solve_spd_newton_step(hess: MatRef<'_, f64>, grad: &[f64]) -> SoResult<Vec<f64>> {
    let m = grad.len();
    let eig = SymEigSolver::factor_with_par(hess, Par::Seq)?;
    let vals = eig.eigenvalues();
    let vecs = eig.eigenvectors();
    let max_abs = vals.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
    let floor = (1e-6 * max_abs).max(1e-6);
    let ut_g = mat_vec_mul(vecs.transpose(), grad)?;
    let mut coeff = vec![0.0_f64; m];
    for i in 0..m {
        let lam_safe = if vals[i] > floor {
            vals[i]
        } else {
            vals[i].abs().max(floor)
        };
        coeff[i] = -ut_g[i] / lam_safe;
    }
    mat_vec_mul(vecs, &coeff)
}

/// Optimize Gaussian $\rho = \ln \lambda$ via isotropic warm scan + exact damped Newton
/// (for REML/ML) or analytic-gradient L-BFGS-B (for GCV/UBRE).
pub(crate) fn optimize_gaussian_smoothing(
    stats: &GaussianSufficientStats,
    blocks: &[PenaltyBlock],
    u_plus: MatRef<'_, f64>,
    m0: usize,
    m_pen: usize,
    method: GamSmoothingMethod,
    warm_rho: Option<&[f64]>,
) -> SoResult<(Vec<f64>, GaussianCriterionEval)> {
    if m_pen == 0 || method == GamSmoothingMethod::Fixed {
        let rho = warm_rho.map_or_else(|| vec![0.0; m_pen], ToOwned::to_owned);
        let eval = eval_gaussian_criterion(stats, blocks, u_plus, m0, &rho, method, false, false)?;
        return Ok((rho, eval));
    }

    let lo = -15.0_f64;
    let hi = 20.0_f64;
    let mut best_rho = vec![0.0_f64; m_pen];
    let mut best_score = f64::INFINITY;
    let mut trial = vec![0.0_f64; m_pen];

    if let Some(wr) = warm_rho {
        for (dst, &v) in trial.iter_mut().zip(wr.iter()) {
            *dst = v.clamp(lo, hi);
        }
        if let Ok(ev) =
            eval_gaussian_criterion(stats, blocks, u_plus, m0, &trial, method, false, false)
            && ev.score.is_finite()
        {
            best_score = ev.score;
            best_rho.copy_from_slice(&trial);
        }
    }

    for k in 0..9 {
        let rv = -8.0 + 18.0 * (k as f64) / 8.0;
        trial.fill(rv);
        if let Ok(ev) =
            eval_gaussian_criterion(stats, blocks, u_plus, m0, &trial, method, false, false)
            && ev.score.is_finite()
            && ev.score < best_score
        {
            best_score = ev.score;
            best_rho.copy_from_slice(&trial);
        }
    }

    if matches!(method, GamSmoothingMethod::Reml | GamSmoothingMethod::Ml) {
        // Exact damped Newton with box clamping on [-15, 20]^{M_pen}.
        let mut rho = best_rho;
        let mut cur = eval_gaussian_criterion(stats, blocks, u_plus, m0, &rho, method, true, true)?;
        for _ in 0..60 {
            let mut p_gnorm = 0.0_f64;
            for (j, &rj) in rho.iter().enumerate() {
                let gj = cur.grad[j];
                let proj = if (rj <= lo + 1e-10 && gj > 0.0) || (rj >= hi - 1e-10 && gj < 0.0) {
                    0.0
                } else {
                    gj.abs()
                };
                if proj > p_gnorm {
                    p_gnorm = proj;
                }
            }
            if p_gnorm <= 1e-7 * (1.0 + cur.score.abs().sqrt()) {
                break;
            }
            let step_raw = match cur.hess.as_ref() {
                Some(h) => solve_spd_newton_step(h.as_ref(), &cur.grad)?,
                None => cur.grad.iter().map(|&g| -g).collect(),
            };
            // Cap max step in log-lambda space to 5.0 (mgcv max.half).
            let max_step = step_raw.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let scale = if max_step > 5.0 { 5.0 / max_step } else { 1.0 };

            let mut alpha = 1.0_f64;
            let mut accepted = None;
            for _ in 0..20 {
                let mut cand = vec![0.0_f64; m_pen];
                for j in 0..m_pen {
                    cand[j] = (rho[j] + alpha * scale * step_raw[j]).clamp(lo, hi);
                }
                if let Ok(ev) =
                    eval_gaussian_criterion(stats, blocks, u_plus, m0, &cand, method, true, true)
                    && ev.score.is_finite()
                    && ev.score <= cur.score + 1e-12 * cur.score.abs().max(1.0)
                {
                    accepted = Some((cand, ev));
                    break;
                }
                alpha *= 0.5;
            }
            let Some((next_rho, next_ev)) = accepted else {
                break;
            };
            let dx = next_rho
                .iter()
                .zip(rho.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            let df = (cur.score - next_ev.score).abs();
            rho = next_rho;
            cur = next_ev;
            if dx <= 1e-10 && df <= 1e-12 * (1.0 + cur.score.abs()) {
                break;
            }
        }
        Ok((rho, cur))
    } else {
        // GCV / UBRE via analytic-gradient L-BFGS-B.
        struct GaussGcvObj<'a> {
            stats: &'a GaussianSufficientStats,
            blocks: &'a [PenaltyBlock],
            u_plus: MatRef<'a, f64>,
            m0: usize,
            method: GamSmoothingMethod,
            inv_scale: f64,
        }
        impl ScalarObjective for GaussGcvObj<'_> {
            fn value(&self, x: &[f64]) -> SoResult<f64> {
                let ev = eval_gaussian_criterion(
                    self.stats,
                    self.blocks,
                    self.u_plus,
                    self.m0,
                    x,
                    self.method,
                    false,
                    false,
                )?;
                Ok(ev.score * self.inv_scale)
            }
        }
        impl DiffObjective for GaussGcvObj<'_> {
            fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                let ev = eval_gaussian_criterion(
                    self.stats,
                    self.blocks,
                    self.u_plus,
                    self.m0,
                    x,
                    self.method,
                    true,
                    false,
                )?;
                for (dst, &g) in grad.iter_mut().zip(ev.grad.iter()) {
                    *dst = g * self.inv_scale;
                }
                Ok(ev.score * self.inv_scale)
            }
        }

        let inv_scale = 1.0 / best_score.abs().max(1e-6);
        let obj = GaussGcvObj {
            stats,
            blocks,
            u_plus,
            m0,
            method,
            inv_scale,
        };
        let bounds = Bounds::uniform(m_pen, Some(lo), Some(hi))?;
        let lbfgs_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: 80,
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-10,
            },
            ..LbfgsConfig::default()
        };
        let mut rho = best_rho;
        if let Ok(res) = minimize_lbfgs_b(&obj, &rho, &bounds, &lbfgs_cfg)
            && res.x.len() == m_pen
            && let Ok(ev) =
                eval_gaussian_criterion(stats, blocks, u_plus, m0, &res.x, method, false, false)
            && ev.score.is_finite()
            && ev.score <= best_score
        {
            rho = res.x;
        }
        let final_ev =
            eval_gaussian_criterion(stats, blocks, u_plus, m0, &rho, method, false, false)?;
        Ok((rho, final_ev))
    }
}

// ============================================================================
// 4. Non-Gaussian PIRLS + Exact Outer Laplace-REML / Laplace-ML Gradient
// ============================================================================

/// Result of converged non-Gaussian PIRLS at fixed $\rho = \ln \lambda$.
pub(crate) struct NonGaussPirlsResult {
    pub(crate) beta: Vec<f64>,
    pub(crate) eta: Vec<f64>,
    pub(crate) mu: Vec<f64>,
    pub(crate) deviance: f64,
    pub(crate) pen_deviance: f64,
    pub(crate) dw_deta: Vec<f64>,
    pub(crate) xtwx: Mat<f64>,
    pub(crate) h_mat: Mat<f64>,
    pub(crate) converged: bool,
    pub(crate) iterations: usize,
}

/// Converge PIRLS to `tol` (`<= 1e-11` for outer REML/ML gradient accuracy) with prior weights & offset.
#[allow(
    clippy::too_many_arguments,
    reason = "PIRLS problem components for general GAM"
)]
pub(crate) fn solve_pirls_general(
    design: MatRef<'_, f64>,
    y: &[f64],
    w0: &[f64],
    offset: &[f64],
    blocks: &[PenaltyBlock],
    lambdas: &[f64],
    family: GlmFamily,
    link: GlmLink,
    beta_init: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
) -> SoResult<NonGaussPirlsResult> {
    let n = design.nrows();
    let p = design.ncols();
    let mut s_lam = Mat::zeros(p, p);
    assemble_full_penalty(p, blocks, lambdas, &mut s_lam);

    let mut beta = if let Some(b0) = beta_init
        && b0.len() == p
        && b0.iter().all(|v| v.is_finite())
    {
        b0.to_vec()
    } else {
        let mu0 = family.initial_mu(y);
        let mu_bar = mu0.iter().sum::<f64>() / (n as f64);
        let mut b = vec![0.0_f64; p];
        if p > 0 {
            b[0] = link.link(mu_bar);
        }
        b
    };

    let mut eta = offset.to_vec();
    mat_vec_update(1.0, &mut eta, 1.0, design, &beta)?;
    if !eta.iter().all(|&e| link.is_valid_eta_for(family, e)) {
        let mu0 = family.initial_mu(y);
        let mu_bar = mu0.iter().sum::<f64>() / (n as f64);
        beta.fill(0.0);
        if p > 0 {
            beta[0] = link.link(mu_bar);
        }
        eta.copy_from_slice(offset);
        mat_vec_update(1.0, &mut eta, 1.0, design, &beta)?;
    }

    let eval_pen_dev = |eta_v: &[f64], b_v: &[f64]| -> SoResult<f64> {
        let mut dev = 0.0_f64;
        for ((&ei, &yi), &wi0) in eta_v.iter().zip(y.iter()).zip(w0.iter()) {
            dev += wi0 * family.unit_deviance(yi, link.inv_link(ei));
        }
        Ok(dev + quad_form(b_v, s_lam.as_ref())?)
    };

    let mut cur_pd = eval_pen_dev(&eta, &beta)?;
    let mut w_vec = vec![0.0_f64; n];
    let mut wz_vec = vec![0.0_f64; n];
    let mut xtwx = Mat::zeros(p, p);
    let mut xtwz = vec![0.0_f64; p];
    let mut h_mat = Mat::zeros(p, p);
    let mut beta_cand = vec![0.0_f64; p];
    let mut d_beta = vec![0.0_f64; p];
    let mut d_eta = vec![0.0_f64; n];
    let mut b_try = vec![0.0_f64; p];
    let mut eta_try = vec![0.0_f64; n];
    let mut prod_ws = ProductWorkspace::default();
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..max_iter {
        iterations = iter + 1;
        for i in 0..n {
            let ei = eta[i];
            let mu = link.inv_link(ei);
            let dmu = link.dmu_deta(ei);
            let var = family.variance(mu).max(1e-15);
            let wi = (w0[i] * (dmu * dmu) / var).max(1e-12);
            let dmu_safe = if dmu.abs() < 1e-12 {
                1e-12_f64.copysign(dmu)
            } else {
                dmu
            };
            let zi = (ei - offset[i]) + (y[i] - mu) / dmu_safe;
            w_vec[i] = wi;
            wz_vec[i] = wi * zi;
        }
        prod_ws.weighted_into(&mut xtwx, design, &w_vec)?;
        mat_vec_mul_into(design.transpose(), &wz_vec, &mut xtwz)?;
        for j in 0..p {
            for i in 0..p {
                h_mat[(i, j)] = xtwx[(i, j)] + s_lam[(i, j)];
            }
        }
        symmetrize(&mut h_mat)?;

        if let Ok(chol) = CholeskySolver::factor_with_par(h_mat.as_ref(), Par::Seq) {
            let l = chol.lower_factor();
            beta_cand.copy_from_slice(&xtwz);
            if solve_lower_in_place(l, &mut beta_cand).is_err()
                || solve_lower_transpose_in_place(l, &mut beta_cand).is_err()
                || !beta_cand.iter().all(|v| v.is_finite())
            {
                let eig = SymEigSolver::factor_with_par(h_mat.as_ref(), Par::Seq)?;
                let (inv, _) = eig.psd_pinv_with_rank(1e-12)?;
                mat_vec_mul_into(inv.as_ref(), &xtwz, &mut beta_cand)?;
            }
        } else {
            let eig = SymEigSolver::factor_with_par(h_mat.as_ref(), Par::Seq)?;
            let (inv, _) = eig.psd_pinv_with_rank(1e-12)?;
            mat_vec_mul_into(inv.as_ref(), &xtwz, &mut beta_cand)?;
        }

        for j in 0..p {
            d_beta[j] = beta_cand[j] - beta[j];
        }
        mat_vec_mul_into(design, &d_beta, &mut d_eta)?;

        let mut step = 1.0_f64;
        let mut accepted = None;
        for _ in 0..24 {
            for j in 0..p {
                b_try[j] = beta[j] + step * d_beta[j];
            }
            let mut valid = true;
            for i in 0..n {
                let ev = eta[i] + step * d_eta[i];
                if !link.is_valid_eta_for(family, ev) {
                    valid = false;
                    break;
                }
                eta_try[i] = ev;
            }
            if valid
                && let Ok(pd_try) = eval_pen_dev(&eta_try, &b_try)
                && pd_try.is_finite()
                && pd_try <= cur_pd + 1e-10 * cur_pd.abs().max(1.0)
            {
                accepted = Some(pd_try);
                break;
            }
            step *= 0.5;
        }
        let Some(pd_next) = accepted else {
            break;
        };
        let max_delta = b_try
            .iter()
            .zip(beta.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let b_scale = b_try.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
        beta.copy_from_slice(&b_try);
        eta.copy_from_slice(&eta_try);
        cur_pd = pd_next;
        if max_delta <= tol * b_scale {
            converged = true;
            break;
        }
    }

    // Evaluate final observed weights, Fisher weights fallback (#133 #4), and dw/deta at mode.
    let mut w_obs = vec![0.0_f64; n];
    let mut w_fish = vec![0.0_f64; n];
    let mut dw_deta = vec![0.0_f64; n];
    let mut mu = Vec::with_capacity(n);
    let mut deviance = 0.0_f64;
    for i in 0..n {
        let mi = link.inv_link(eta[i]);
        mu.push(mi);
        deviance += w0[i] * family.unit_deviance(y[i], mi);
        let (wo, wf, dw) = working_weight_and_deriv(family, link, y[i], eta[i], w0[i]);
        w_obs[i] = wo;
        w_fish[i] = wf.max(1e-12);
        dw_deta[i] = dw;
    }

    // Try observed Hessian H_obs = X^T W_obs X + S_lambda; fall back to Fisher weights if non-SPD (#133 #4).
    let use_obs = w_obs.iter().all(|&w| w.is_finite() && w > 0.0);
    let mut need_fisher_fallback = !use_obs;
    if use_obs {
        prod_ws.weighted_into(&mut xtwx, design, &w_obs)?;
        for j in 0..p {
            for i in 0..p {
                h_mat[(i, j)] = xtwx[(i, j)] + s_lam[(i, j)];
            }
        }
        symmetrize(&mut h_mat)?;
        if CholeskySolver::factor_with_par(h_mat.as_ref(), Par::Seq).is_err() {
            need_fisher_fallback = true;
        }
    }
    if need_fisher_fallback {
        prod_ws.weighted_into(&mut xtwx, design, &w_fish)?;
        for j in 0..p {
            for i in 0..p {
                h_mat[(i, j)] = xtwx[(i, j)] + s_lam[(i, j)];
            }
        }
        symmetrize(&mut h_mat)?;
    }

    let pen_deviance = deviance + quad_form(&beta, s_lam.as_ref())?.max(0.0);

    Ok(NonGaussPirlsResult {
        beta,
        eta,
        mu,
        deviance,
        pen_deviance,
        dw_deta,
        xtwx,
        h_mat,
        converged,
        iterations,
    })
}

/// Evaluate exact non-Gaussian Laplace-REML or Laplace-ML objective + exact reverse-mode
/// working-weight-corrected outer gradient (`#131 §2.2`, `#133 #4`).
#[allow(
    clippy::too_many_arguments,
    reason = "full non-Gaussian outer Laplace evaluation"
)]
pub(crate) fn eval_nongauss_laplace_reml_ml(
    design: MatRef<'_, f64>,
    y: &[f64],
    w0: &[f64],
    offset: &[f64],
    blocks: &[PenaltyBlock],
    u_plus: MatRef<'_, f64>,
    m0: usize,
    rho: &[f64],
    family: GlmFamily,
    link: GlmLink,
    is_reml: bool,
    beta_init: Option<&[f64]>,
    max_iter: usize,
    need_grad: bool,
) -> SoResult<(f64, Vec<f64>, NonGaussPirlsResult, f64)> {
    let n = design.nrows();
    let p = design.ncols();
    let m_pen = rho.len();
    let lambdas: Vec<f64> = rho.iter().map(|&r| r.exp()).collect();

    let pirls = solve_pirls_general(
        design, y, w0, offset, blocks, &lambdas, family, link, beta_init, max_iter, 1e-11,
    )?;

    let pen_eval = eval_total_penalty_log_det(blocks, rho, false)?;

    // Scale phi: unit for Binomial/Poisson/NegBin; profiled for Gamma/Gaussian/IG/Quasi.
    let phi = if family.has_unit_dispersion() {
        1.0
    } else if family == GlmFamily::Gamma {
        profile_gamma_scale(pirls.pen_deviance, w0, m0, is_reml, n)
    } else {
        let denom = if is_reml {
            ((n.saturating_sub(m0)).max(1)) as f64
        } else {
            (n.max(1)) as f64
        };
        (pirls.pen_deviance / denom).max(1e-30)
    };
    let l_sat = saturated_log_likelihood(family, y, w0, phi);

    // Factor H = X^T W X + S_lambda.
    let chol_h_res = CholeskySolver::factor_with_par(pirls.h_mat.as_ref(), Par::Seq);
    let (h_log_det, h_inv, chol_h_opt) = match chol_h_res {
        Ok(chol) => {
            let ld = chol.log_det();
            let inv = chol.inverse()?;
            (ld, inv, Some(chol))
        }
        Err(_) => {
            let eig = SymEigSolver::factor_with_par(pirls.h_mat.as_ref(), Par::Seq)?;
            let (inv, _) = eig.psd_pinv_with_rank(1e-12)?;
            let evs = eig.eigenvalues();
            let ev_max = evs.last().copied().unwrap_or(1.0).max(1e-30);
            let floor = 1e-13 * ev_max;
            let ld: f64 = evs.iter().map(|&e| e.max(floor).ln()).sum();
            (ld, inv, None)
        }
    };

    let (score, grad) = if is_reml {
        let v_reml = pirls.pen_deviance / (2.0 * phi) - l_sat + 0.5 * h_log_det
            - 0.5 * pen_eval.log_det
            - 0.5 * (m0 as f64) * (2.0 * PI * phi).ln();

        let mut g_out = vec![0.0_f64; m_pen];
        if need_grad && m_pen > 0 {
            let mut h_diag = vec![0.0_f64; n];
            if let Some(ref chol) = chol_h_opt {
                let mut ws = Workspace::new();
                chol.row_quad_form_inv_into(design, &mut h_diag, &mut ws)?;
            } else {
                let x_hinv = mat_mul(design, h_inv.as_ref())?;
                for i in 0..n {
                    let mut acc = 0.0_f64;
                    for j in 0..p {
                        acc += x_hinv[(i, j)] * design[(i, j)];
                    }
                    h_diag[i] = acc;
                }
            }
            let rhs_obs: Vec<f64> = h_diag
                .iter()
                .zip(pirls.dw_deta.iter())
                .map(|(&h, &dw)| h * dw)
                .collect();
            let x_rhs = mat_vec_mul(design.transpose(), &rhs_obs)?;
            let u_w = match &chol_h_opt {
                Some(chol) => chol.solve(col_ref_from_slice(&x_rhs))?.into_vec(),
                None => mat_vec_mul(h_inv.as_ref(), &x_rhs)?,
            };

            let mut sjb = vec![0.0_f64; p];
            for j in 0..m_pen {
                let lam = lambdas[j];
                mul_single_penalty_vec(blocks, j, &pirls.beta, &mut sjb);
                let b_sj_b = plain_dot(&pirls.beta, &sjb);
                let tr_hs = trace_mat_single_penalty(blocks, j, h_inv.as_ref());
                let adj = plain_dot(&u_w, &sjb);
                g_out[j] = 0.5 * lam * b_sj_b / phi + 0.5 * lam * tr_hs
                    - 0.5 * lam * adj
                    - 0.5 * pen_eval.grad[j];
            }
        }
        (v_reml, g_out)
    } else {
        // Laplace-ML (#133 #4: full p x p H u_W^{ML} = X^T (h_diag^{ML} o dw/deta)!).
        let r_tot = u_plus.ncols();
        let (h_pp_ld, h_pp_inv, chol_pp_opt) = if r_tot == 0 {
            (0.0, Mat::zeros(0, 0), None)
        } else {
            let hu = mat_mul(pirls.h_mat.as_ref(), u_plus)?;
            let mut h_pp = mat_mul(u_plus.transpose(), hu.as_ref())?;
            symmetrize(&mut h_pp)?;
            match CholeskySolver::factor_with_par(h_pp.as_ref(), Par::Seq) {
                Ok(chol) => {
                    let ld = chol.log_det();
                    let inv = chol.inverse()?;
                    (ld, inv, Some(chol))
                }
                Err(_) => {
                    let eig = SymEigSolver::factor_with_par(h_pp.as_ref(), Par::Seq)?;
                    let (inv, _) = eig.psd_pinv_with_rank(1e-12)?;
                    let evs = eig.eigenvalues();
                    let ev_max = evs.last().copied().unwrap_or(1.0).max(1e-30);
                    let floor = 1e-13 * ev_max;
                    let ld: f64 = evs.iter().map(|&e| e.max(floor).ln()).sum();
                    (ld, inv, None)
                }
            }
        };

        let v_ml =
            pirls.pen_deviance / (2.0 * phi) - l_sat + 0.5 * h_pp_ld - 0.5 * pen_eval.log_det;

        let mut g_out = vec![0.0_f64; m_pen];
        if need_grad && m_pen > 0 && r_tot > 0 {
            let xu = mat_mul(design, u_plus)?;
            let mut h_diag_ml = vec![0.0_f64; n];
            if let Some(ref chol_pp) = chol_pp_opt {
                let mut ws = Workspace::new();
                chol_pp.row_quad_form_inv_into(xu.as_ref(), &mut h_diag_ml, &mut ws)?;
            } else {
                let xu_inv = mat_mul(xu.as_ref(), h_pp_inv.as_ref())?;
                for i in 0..n {
                    let mut acc = 0.0_f64;
                    for j in 0..r_tot {
                        acc += xu_inv[(i, j)] * xu[(i, j)];
                    }
                    h_diag_ml[i] = acc;
                }
            }
            // Solve FULL p x p system H u_W^{ML} = X^T (h_diag^{ML} o dw/deta) (#133 #4)!
            let rhs_obs: Vec<f64> = h_diag_ml
                .iter()
                .zip(pirls.dw_deta.iter())
                .map(|(&h, &dw)| h * dw)
                .collect();
            let x_rhs = mat_vec_mul(design.transpose(), &rhs_obs)?;
            let u_w_ml = match &chol_h_opt {
                Some(chol) => chol.solve(col_ref_from_slice(&x_rhs))?.into_vec(),
                None => mat_vec_mul(h_inv.as_ref(), &x_rhs)?,
            };

            let u_hpp = mat_mul(u_plus, h_pp_inv.as_ref())?;
            let mut q_pp = mat_mul_t(u_hpp.as_ref(), u_plus)?;
            symmetrize(&mut q_pp)?;

            let mut sjb = vec![0.0_f64; p];
            for j in 0..m_pen {
                let lam = lambdas[j];
                mul_single_penalty_vec(blocks, j, &pirls.beta, &mut sjb);
                let b_sj_b = plain_dot(&pirls.beta, &sjb);
                let tr_qs = trace_mat_single_penalty(blocks, j, q_pp.as_ref());
                let adj = plain_dot(&u_w_ml, &sjb);
                g_out[j] = 0.5 * lam * b_sj_b / phi + 0.5 * lam * tr_qs
                    - 0.5 * lam * adj
                    - 0.5 * pen_eval.grad[j];
            }
        }
        (v_ml, g_out)
    };

    Ok((score, grad, pirls, phi))
}

/// Optimize non-Gaussian $\rho \in [-12, 16]^{M_{\text{pen}}}$ via `minimize_lbfgs_b`
/// warm-starting PIRLS $\hat{\beta}$ across outer evaluations (`#131 §2.2`).
#[allow(
    clippy::too_many_arguments,
    reason = "non-Gaussian outer smoothing selection"
)]
pub(crate) fn optimize_nongauss_reml_ml(
    design: MatRef<'_, f64>,
    y: &[f64],
    w0: &[f64],
    offset: &[f64],
    blocks: &[PenaltyBlock],
    u_plus: MatRef<'_, f64>,
    m0: usize,
    m_pen: usize,
    family: GlmFamily,
    link: GlmLink,
    is_reml: bool,
    max_iter: usize,
) -> SoResult<(Vec<f64>, f64, NonGaussPirlsResult, f64)> {
    use std::cell::RefCell;

    let lo = -12.0_f64;
    let hi = 16.0_f64;
    let mut best_rho = vec![0.0_f64; m_pen];
    let mut best_score = f64::INFINITY;
    let mut best_beta: Option<Vec<f64>> = None;

    for k in 0..7 {
        let rv = -4.0 + 12.0 * (k as f64) / 6.0;
        let trial = vec![rv; m_pen];
        if let Ok((sc, _, pr, _)) = eval_nongauss_laplace_reml_ml(
            design,
            y,
            w0,
            offset,
            blocks,
            u_plus,
            m0,
            &trial,
            family,
            link,
            is_reml,
            best_beta.as_deref(),
            max_iter,
            false,
        ) && sc.is_finite()
            && sc < best_score
        {
            best_score = sc;
            best_rho = trial;
            best_beta = Some(pr.beta);
        }
    }

    struct NonGaussOuterObj<'a> {
        design: MatRef<'a, f64>,
        y: &'a [f64],
        w0: &'a [f64],
        offset: &'a [f64],
        blocks: &'a [PenaltyBlock],
        u_plus: MatRef<'a, f64>,
        m0: usize,
        family: GlmFamily,
        link: GlmLink,
        is_reml: bool,
        max_iter: usize,
        warm_beta: RefCell<Option<Vec<f64>>>,
    }

    impl ScalarObjective for NonGaussOuterObj<'_> {
        fn value(&self, x: &[f64]) -> SoResult<f64> {
            let warm = self.warm_beta.borrow().clone();
            let (sc, _, pr, _) = eval_nongauss_laplace_reml_ml(
                self.design,
                self.y,
                self.w0,
                self.offset,
                self.blocks,
                self.u_plus,
                self.m0,
                x,
                self.family,
                self.link,
                self.is_reml,
                warm.as_deref(),
                self.max_iter,
                false,
            )?;
            if pr.converged {
                *self.warm_beta.borrow_mut() = Some(pr.beta);
            }
            Ok(sc)
        }
    }

    impl DiffObjective for NonGaussOuterObj<'_> {
        fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
            let warm = self.warm_beta.borrow().clone();
            let (sc, g, pr, _) = eval_nongauss_laplace_reml_ml(
                self.design,
                self.y,
                self.w0,
                self.offset,
                self.blocks,
                self.u_plus,
                self.m0,
                x,
                self.family,
                self.link,
                self.is_reml,
                warm.as_deref(),
                self.max_iter,
                true,
            )?;
            if pr.converged {
                *self.warm_beta.borrow_mut() = Some(pr.beta);
            }
            grad.copy_from_slice(&g);
            Ok(sc)
        }
    }

    let obj = NonGaussOuterObj {
        design,
        y,
        w0,
        offset,
        blocks,
        u_plus,
        m0,
        family,
        link,
        is_reml,
        max_iter,
        warm_beta: RefCell::new(best_beta.clone()),
    };
    let bounds = Bounds::uniform(m_pen, Some(lo), Some(hi))?;
    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: 60,
            grad_tol: 1e-5,
            f_tol: 1e-10,
            x_tol: 1e-8,
        },
        ..LbfgsConfig::default()
    };
    let mut final_rho = best_rho;
    if let Ok(res) = minimize_lbfgs_b(&obj, &final_rho, &bounds, &lbfgs_cfg)
        && res.x.len() == m_pen
        && res.value.is_finite()
        && res.value <= best_score
    {
        final_rho = res.x;
    }

    let warm = obj.warm_beta.borrow().clone();
    let (final_score, _, final_pirls, phi) = eval_nongauss_laplace_reml_ml(
        design,
        y,
        w0,
        offset,
        blocks,
        u_plus,
        m0,
        &final_rho,
        family,
        link,
        is_reml,
        warm.as_deref(),
        max_iter,
        false,
    )?;
    Ok((final_rho, final_score, final_pirls, phi))
}

// ============================================================================
// 5. Post-Fit Covariances (V_beta, V_f), edf/edf1, & Wood (2013) Smooth Tests
// ============================================================================

/// Post-fit covariance, EDF, and Wood (2013) smooth test bundle.
pub(crate) struct GamPostFitStats {
    pub(crate) scale: f64,
    pub(crate) vcov_beta: Mat<f64>,
    pub(crate) vcov_freq: Mat<f64>,
    pub(crate) edf_total: f64,
    pub(crate) edf_per_smooth: Vec<f64>,
    pub(crate) edf1_per_smooth: Vec<f64>,
    pub(crate) smooth_tests: Vec<SmoothTestRow>,
}

/// Compute Bayesian $V_\beta = \hat{\phi} H^{-1}$, Marra–Wood frequentist
/// $V_f = \hat{\phi} H^{-1} (X^\top W X) H^{-1}$, `edf`/`edf1`, and Wood (2013) smooth
/// hypothesis tests (with `#133 #4` GL upper limit `.min(12.0)`!).
#[allow(
    clippy::too_many_arguments,
    reason = "post-fit GAM inference statistics"
)]
pub(crate) fn compute_post_fit_stats(
    n: usize,
    y: &[f64],
    mu: &[f64],
    w0: &[f64],
    beta: &[f64],
    xtwx: MatRef<'_, f64>,
    h_inv: MatRef<'_, f64>,
    family: GlmFamily,
    smooth_labels: &[String],
    smooth_offsets: &[usize],
    smooth_widths: &[usize],
    smooth_r_factors: &[Mat<f64>],
) -> SoResult<GamPostFitStats> {
    let p = beta.len();
    let nf = n as f64;

    // F = H^{-1} (X^T W X).
    let f_mat = mat_mul(h_inv, xtwx)?;
    let mut edf_diag = vec![0.0_f64; p];
    let mut edf1_diag = vec![0.0_f64; p];
    for a in 0..p {
        edf_diag[a] = f_mat[(a, a)];
        let mut f2_aa = 0.0_f64;
        for b in 0..p {
            f2_aa += f_mat[(a, b)] * f_mat[(b, a)];
        }
        edf1_diag[a] = 2.0 * f_mat[(a, a)] - f2_aa;
    }
    let edf_total = edf_diag
        .iter()
        .sum::<f64>()
        .clamp(1.0, (nf - 1e-6).max(1.0));

    // Inference scale phi_hat (Pearson estimator for estimated-dispersion families, 1.0 otherwise).
    let est_disp = !family.has_unit_dispersion();
    let scale = if !est_disp {
        1.0
    } else {
        let mut pearson = 0.0_f64;
        for i in 0..n {
            let r = y[i] - mu[i];
            let v = family.variance(mu[i]).max(1e-15);
            pearson += w0[i] * (r * r) / v;
        }
        (pearson / (nf - edf_total).max(1.0)).max(1e-30)
    };

    let mut vcov_beta = Mat::from_fn(p, p, |i, j| scale * h_inv[(i, j)]);
    symmetrize(&mut vcov_beta)?;
    let mut vcov_freq = mat_mul(f_mat.as_ref(), vcov_beta.as_ref())?;
    symmetrize(&mut vcov_freq)?;

    let s_count = smooth_labels.len();
    let mut edf_per_smooth = Vec::with_capacity(s_count);
    let mut edf1_per_smooth = Vec::with_capacity(s_count);
    let mut smooth_tests = Vec::with_capacity(s_count);
    let d_res = (nf - edf_total).max(1.0);

    for s in 0..s_count {
        let off = smooth_offsets[s];
        let w = smooth_widths[s];
        let edf_s = edf_diag[off..off + w]
            .iter()
            .sum::<f64>()
            .clamp(0.0, w as f64);
        let edf1_s = edf1_diag[off..off + w]
            .iter()
            .sum::<f64>()
            .clamp(0.0, w as f64);
        edf_per_smooth.push(edf_s);
        edf1_per_smooth.push(edf1_s);

        let r_s = &smooth_r_factors[s];
        let beta_s = &beta[off..off + w];
        let v_s = vcov_beta
            .as_ref()
            .submatrix(off, off, w, w)
            .map_err(map_error)?;
        let test_row = wood_2013_smooth_test(
            &smooth_labels[s],
            edf_s,
            edf1_s,
            r_s.as_ref(),
            beta_s,
            v_s,
            est_disp,
            d_res,
        )?;
        smooth_tests.push(test_row);
    }

    Ok(GamPostFitStats {
        scale,
        vcov_beta,
        vcov_freq,
        edf_total,
        edf_per_smooth,
        edf1_per_smooth,
        smooth_tests,
    })
}

/// Compute Wood (2013) smooth term hypothesis test from $R_s$, $\hat{\beta}_s$, and $(V_\beta)_s$
/// (with `#133 #4` Gauss–Legendre upper bound `(t_r / nu).sqrt().min(12.0)`!).
#[allow(clippy::too_many_arguments, reason = "Wood (2013) smooth test inputs")]
pub(crate) fn wood_2013_smooth_test(
    term_label: &str,
    edf_s: f64,
    edf1_s: f64,
    r_s: MatRef<'_, f64>,
    beta_s: &[f64],
    v_s: MatRef<'_, f64>,
    est_disp: bool,
    d_res: f64,
) -> SoResult<SmoothTestRow> {
    let f_tilde = mat_vec_mul(r_s, beta_s)?;
    let rv = mat_mul(r_s, v_s)?;
    let mut v_f = mat_mul_t(rv.as_ref(), r_s)?;
    symmetrize(&mut v_f)?;

    let eig = SymEigSolver::factor_with_par(v_f.as_ref(), Par::Seq)?;
    let evals = eig.eigenvalues();
    let evecs = eig.eigenvectors();
    let m = evals.len();
    let lam_max = evals.last().copied().unwrap_or(0.0);
    if !lam_max.is_finite() || lam_max <= 0.0 {
        return Ok(SmoothTestRow {
            term_label: term_label.to_owned(),
            edf: edf_s,
            ref_df: 1.0,
            stat: 0.0,
            p_value: 1.0,
            is_f_test: est_disp,
        });
    }

    // Collect positive eigenvalues sorted descending (> 1e-12 * lam_max).
    let thresh = 1e-12 * lam_max;
    let mut pos_idx: Vec<usize> = (0..m).rev().filter(|&i| evals[i] > thresh).collect();
    if pos_idx.is_empty() {
        pos_idx.push(m - 1);
    }
    let k_max = pos_idx.len();
    let r_ref = edf1_s.clamp(1.0, k_max as f64);
    let k_int = (r_ref.floor() as usize).clamp(1, k_max);
    let nu = (r_ref - (k_int as f64)).clamp(0.0, 1.0);

    let mut z_sq = Vec::with_capacity((k_int + 1).min(k_max));
    for &idx in pos_idx.iter().take((k_int + 1).min(k_max)) {
        let mut dot_u = 0.0_f64;
        for row in 0..m {
            dot_u += evecs[(row, idx)] * f_tilde[row];
        }
        z_sq.push((dot_u * dot_u) / evals[idx]);
    }

    let t_r = if nu <= 1e-12 || k_int >= k_max {
        z_sq[..k_int].iter().sum::<f64>().max(0.0)
    } else {
        (z_sq[..k_int].iter().sum::<f64>() + nu * z_sq[k_int]).max(0.0)
    };

    let (stat, p_value) = if est_disp {
        let f_stat = t_r / r_ref;
        let d1 = ((k_int as f64) + nu).powi(2) / ((k_int as f64) + nu * nu);
        let p = if f_stat <= 0.0 {
            1.0
        } else {
            let x = d_res / (d_res + d1 * f_stat);
            betainc(0.5 * d_res, 0.5 * d1, x).clamp(0.0, 1.0)
        };
        (f_stat, p)
    } else {
        let p = wood_2013_chi2_mixture_sf(k_int, nu, t_r);
        (t_r, p)
    };

    Ok(SmoothTestRow {
        term_label: term_label.to_owned(),
        edf: edf_s,
        ref_df: r_ref,
        stat,
        p_value,
        is_f_test: est_disp,
    })
}

/// Tail probability $P(\chi^2_k + \nu \chi^2_1 > T_r)$ via 32-point Gauss–Legendre quadrature
/// with upper integration limit capped at `(t_r / nu).sqrt().min(12.0)` (`#133 #4`).
fn wood_2013_chi2_mixture_sf(k: usize, nu: f64, t_r: f64) -> f64 {
    if t_r <= 0.0 {
        return 1.0;
    }
    let half_k = 0.5 * (k as f64);
    if nu <= 1e-12 {
        return gammaincc(half_k, 0.5 * t_r).clamp(0.0, 1.0);
    }
    let upper_raw = (t_r / nu).sqrt();
    let tail = 2.0 * norm_sf(upper_raw);
    let upper = upper_raw.min(12.0);
    let (nodes, weights) = gauss_legendre_nodes_weights(32);
    let half_u = 0.5 * upper;
    let mut integral = 0.0_f64;
    for (&x_gl, &w_gl) in nodes.iter().zip(weights.iter()) {
        let z = half_u * (x_gl + 1.0);
        let rem = (t_r - nu * z * z).max(0.0);
        let q = gammaincc(half_k, 0.5 * rem);
        integral += w_gl * q * norm_pdf(z);
    }
    (tail + 2.0 * half_u * integral).clamp(0.0, 1.0)
}

/// Compute square upper-triangular $R_s \in \mathbb{R}^{p_s \times p_s}$ from unweighted Gram
/// matrix $X_s^\top X_s$ (works uniformly for both dense `GamModel` and out-of-core `BamModel`).
pub(crate) fn r_factor_from_gram(xtx_s: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let p_s = xtx_s.nrows();
    if let Ok(chol) = CholeskySolver::factor_with_par(xtx_s, Par::Seq) {
        return Ok(chol.lower_factor().transpose().to_owned_mat());
    }
    let eig = SymEigSolver::factor_with_par(xtx_s, Par::Seq)?;
    let vals = eig.eigenvalues();
    let vecs = eig.eigenvectors();
    let mut r_s = Mat::zeros(p_s, p_s);
    for k in 0..p_s {
        let s = vals[k].max(0.0).sqrt();
        for j in 0..p_s {
            r_s[(k, j)] = s * vecs[(j, k)];
        }
    }
    Ok(r_s)
}
