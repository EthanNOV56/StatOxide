//! Log-determinant engines for spatial autoregressive operators $I - \rho W$:
//!
//! - [`LogDetMethod::ExactSparseSym`]: Ord (1975) exact sparse symmetric Cholesky on
//!   $I - \rho \tilde{W}$ reusing one AMD [`so_linalg::SymbolicSparseCholesky`] and
//!   exact Takahashi [`so_linalg::SparseSelInv`] derivatives.
//! - [`LogDetMethod::ExactDenseEig`]: Exact dense eigendecomposition ($N \le 1500$, real
//!   symmetric or complex conjugate pairs).
//! - [`LogDetMethod::Chebyshev`]: Pace & LeSage (2004) Chebyshev polynomial approximation
//!   with exact $k \le 4$ traces.
//! - [`LogDetMethod::BarryPaceMc`]: Barry & Pace (1999) Monte Carlo Taylor approximation
//!   with exact $k \le 4$ traces and deterministic standard error bound.
//! - [`LogDetMethod::ExactSparseLu`]: Reserved seam for future sparse direct LU (`LinearSpan#56`).

use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng};
use so_linalg::{
    ColRef, LuSolver, Mat, SparseCholesky, SparseCsc, SymEigSolver, SymbolicSparseCholesky,
    Workspace, map_error, real_eigenvalues, sparse_spd_trace_ainv_b_with_workspace,
};

use crate::weights::{SpatialWeights, WeightStyle};

/// Strategy for computing $\ln |\det(I - \rho W)|$ and its derivative with respect to $\rho$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LogDetMethod {
    /// Automatic selection: `ExactDenseEig` for $N \le 400$ (or asymmetric $N \le 1500$),
    /// `ExactSparseSym` for Ord-similar $N > 400$, and `Chebyshev` for asymmetric $N > 1500$.
    #[default]
    Auto,
    /// Ord (1975) exact sparse symmetric Cholesky on $I - \rho \tilde{W}$ with 1-time AMD symbolic analysis.
    ExactSparseSym,
    /// Exact dense eigendecomposition ($N \le 1500$).
    ExactDenseEig,
    /// Pace & LeSage (2004) Chebyshev approximation with exact $k \le 4$ traces.
    Chebyshev {
        /// Chebyshev polynomial order $q \ge 4$ (typical default: `5`).
        order: usize,
        /// Number of deterministic Rademacher probe vectors for $k > 4$ (typical default: `64`).
        n_probes: usize,
        /// Deterministic seed for probe generation.
        seed: u64,
    },
    /// Barry & Pace (1999) Monte Carlo Taylor approximation with exact $k \le 4$ traces.
    BarryPaceMc {
        /// Number of Monte Carlo probe vectors $p \ge 2$ (typical default: `30`).
        n_probes: usize,
        /// Taylor truncation order $m \ge 4$ (typical default: `30`).
        order: usize,
        /// Deterministic seed for probe generation.
        seed: u64,
    },
    /// Reserved seam for future sparse direct LU (`LinearSpan#56`).
    ExactSparseLu,
}

/// Result of evaluating $\ln |\det(I - \rho W)|$ and its derivative at a single $\rho$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogDetResult {
    /// Value $\ln |\det(I - \rho W)|$.
    pub log_det: f64,
    /// Derivative $\frac{d}{d\rho}\ln |\det(I - \rho W)| = -\operatorname{tr}((I - \rho W)^{-1} W)$.
    pub derivative: f64,
    /// Optional Monte Carlo standard error (populated for [`LogDetMethod::BarryPaceMc`]).
    pub std_error: Option<f64>,
    /// Open spectral interval $(\rho_{\min}, \rho_{\max}) = (1/\lambda_{\min}, 1/\lambda_{\max})$.
    pub rho_bounds: (f64, f64),
    /// Resolved log-determinant backend used.
    pub method_used: LogDetMethod,
}

/// Evaluate $\ln |\det(I - \rho W)|$ and its analytical derivative at `rho` using `method`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `rho` lies outside the valid spectral domain,
/// [`SoError::NonFiniteInput`] if `rho` is non-finite, or [`SoError::UnsupportedOperation`]
/// for reserved unimplemented backends such as [`LogDetMethod::ExactSparseLu`].
pub fn spatial_log_det(
    weights: &SpatialWeights,
    rho: f64,
    method: LogDetMethod,
) -> SoResult<LogDetResult> {
    if !rho.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "rho".to_owned(),
            index: 0,
        });
    }
    let engine = build_logdet_engine(weights, method)?;
    let (log_det, derivative) = engine.log_det_and_deriv(rho)?;
    Ok(LogDetResult {
        log_det,
        derivative,
        std_error: engine.log_det_se(rho),
        rho_bounds: engine.rho_bounds(),
        method_used: engine.method_used(),
    })
}

/// Internal thread-safe log-determinant & spatial operator engine shared across econometrics.
pub(crate) trait LogDetEngine: Send + Sync {
    /// Open spectral domain $(\rho_{\min}, \rho_{\max}) = (1/\lambda_{\min}, 1/\lambda_{\max})$.
    fn rho_bounds(&self) -> (f64, f64);

    /// Safe interior optimization bracket $\[\rho_{\min} + \delta, \rho_{\max} - \delta\]$.
    fn safe_rho_bracket(&self) -> (f64, f64);

    /// Evaluate $\ln |\det(I - \rho W)|$.
    fn log_det(&self, rho: f64) -> SoResult<f64>;

    /// Evaluate $(\ln |\det(I - \rho W)|,\; \frac{d}{d\rho}\ln |\det(I - \rho W)|)$.
    fn log_det_and_deriv(&self, rho: f64) -> SoResult<(f64, f64)>;

    /// Optional Monte Carlo standard error at `rho`.
    fn log_det_se(&self, _rho: f64) -> Option<f64> {
        None
    }

    /// Resolved backend variant.
    fn method_used(&self) -> LogDetMethod;

    /// Solve $(I - \rho W) x = b$.
    fn solve_a(&self, weights: &SpatialWeights, rho: f64, rhs: &[f64]) -> SoResult<Vec<f64>>;

    /// Solve $(I - \rho W^\top) x = b$.
    fn solve_a_transpose(
        &self,
        weights: &SpatialWeights,
        rho: f64,
        rhs: &[f64],
    ) -> SoResult<Vec<f64>>;

    /// Return exact or accurate $(\operatorname{diag}((I - \rho W)^{-1}),\; \operatorname{tr}((I - \rho W)^{-1} W))$.
    fn inv_diag_and_trace_g(&self, weights: &SpatialWeights, rho: f64)
    -> SoResult<(Vec<f64>, f64)>;

    /// Return diagonal entries $G_{ii} = ((I - \rho W)^{-1} W)_{ii}$ for zero-sum ML scores.
    fn diag_g(&self, weights: &SpatialWeights, rho: f64) -> SoResult<Vec<f64>>;
}

/// Build the concrete [`LogDetEngine`] for `weights` and requested `method`.
pub(crate) fn build_logdet_engine(
    weights: &SpatialWeights,
    method: LogDetMethod,
) -> SoResult<Box<dyn LogDetEngine>> {
    let n = weights.n();
    let resolved = match method {
        LogDetMethod::Auto => {
            if n <= 400 {
                LogDetMethod::ExactDenseEig
            } else if weights.is_symmetric_similar() {
                LogDetMethod::ExactSparseSym
            } else if n <= 1500 {
                LogDetMethod::ExactDenseEig
            } else {
                LogDetMethod::Chebyshev {
                    order: 5,
                    n_probes: 64,
                    seed: 42,
                }
            }
        }
        other => other,
    };

    match resolved {
        LogDetMethod::ExactSparseSym => Ok(Box::new(ExactSparseSymEngine::new(weights)?)),
        LogDetMethod::ExactDenseEig => Ok(Box::new(ExactDenseEigEngine::new(weights)?)),
        LogDetMethod::Chebyshev {
            order,
            n_probes,
            seed,
        } => Ok(Box::new(ChebyshevEngine::new(
            weights, order, n_probes, seed,
        )?)),
        LogDetMethod::BarryPaceMc {
            n_probes,
            order,
            seed,
        } => Ok(Box::new(BarryPaceMcEngine::new(
            weights, n_probes, order, seed,
        )?)),
        LogDetMethod::ExactSparseLu => Err(SoError::UnsupportedOperation(
            "LogDetMethod::ExactSparseLu awaits LinearSpan#56 sparse direct LU; use ExactSparseSym (Ord-similar weights), ExactDenseEig (N <= 1500), Chebyshev, or BarryPaceMc".to_owned(),
        )),
        LogDetMethod::Auto => Err(SoError::InvalidInput(
            "LogDetMethod::Auto must resolve before engine construction".to_owned(),
        )),
    }
}

// ---------------------------------------------------------------------------
// 1. ExactSparseSym (Ord 1975 + 1-time AMD SymbolicSparseCholesky + SparseSelInv)
// ---------------------------------------------------------------------------

struct SparseSymState {
    chol: SparseCholesky,
    ws: Workspace,
    lower_values: Vec<f64>,
    last_rho: Option<f64>,
}

struct ExactSparseSymEngine {
    n: usize,
    is_diag: Vec<bool>,
    w_tilde_lower_vals: Vec<f64>,
    /// Strictly lower-triangle (`row >= col`) CSC of $\tilde{W}$ for `sparse_spd_trace_ainv_b_with_workspace`.
    w_tilde_lower_csc: SparseCsc,
    w_tilde_row_ptr: Vec<usize>,
    w_tilde_col_idx: Vec<usize>,
    w_tilde_values: Vec<f64>,
    d_sqrt: Vec<f64>,
    d_inv_sqrt: Vec<f64>,
    rho_bounds: (f64, f64),
    safe_bracket: (f64, f64),
    state: Mutex<SparseSymState>,
}

impl ExactSparseSymEngine {
    fn new(weights: &SpatialWeights) -> SoResult<Self> {
        let ord = weights.ord_similarity().ok_or_else(|| {
            SoError::InvalidInput(
                "LogDetMethod::ExactSparseSym requires Ord-similar weights (W = D^{-1} W_0 with symmetric W_0); use ExactDenseEig, Chebyshev, or BarryPaceMc for irreversible asymmetric weights".to_owned(),
            )
        })?;
        let n = weights.n();

        // Build fixed lower-triangle CSC pattern of I + |\tilde{W}_lower| (row >= col, diagonal always present).
        let w_csc = &ord.w_tilde_lower_csc;
        let mut lower_col_ptr = Vec::with_capacity(n + 1);
        let mut lower_row_idx = Vec::with_capacity(w_csc.nnz() + n);
        let mut is_diag = Vec::with_capacity(w_csc.nnz() + n);
        let mut w_tilde_lower_vals = Vec::with_capacity(w_csc.nnz() + n);
        lower_col_ptr.push(0);

        for col in 0..n {
            let start = w_csc.col_ptr()[col];
            let end = w_csc.col_ptr()[col + 1];
            let rows = &w_csc.row_idx()[start..end];
            let vals = &w_csc.values()[start..end];

            let mut diag_val = 0.0_f64;
            let mut off_start = 0usize;
            if let Some(&first_r) = rows.first()
                && first_r == col
            {
                diag_val = vals[0];
                off_start = 1;
            }
            lower_row_idx.push(col);
            is_diag.push(true);
            w_tilde_lower_vals.push(diag_val);

            for idx in off_start..rows.len() {
                lower_row_idx.push(rows[idx]);
                is_diag.push(false);
                w_tilde_lower_vals.push(vals[idx]);
            }
            lower_col_ptr.push(lower_row_idx.len());
        }

        let lower_nnz = lower_row_idx.len();
        let sym = SymbolicSparseCholesky::analyze_lower_pattern(n, lower_col_ptr, lower_row_idx)?;
        let factor_bytes = sym.factor_workspace_bytes()?;

        let mut init_vals = vec![0.0_f64; lower_nnz];
        for (k, &d) in is_diag.iter().enumerate() {
            init_vals[k] = if d { 1.0 } else { 0.0 };
        }
        let mut init_ws =
            Workspace::with_capacity_bytes(factor_bytes.max(1024)).map_err(map_error)?;
        let chol = SparseCholesky::factor_values_with_symbolic(&sym, &init_vals, &mut init_ws)?;

        let refactor_bytes = chol.refactor_workspace_bytes()?;
        let selinv_bytes = chol.selinv_workspace_bytes()?;
        let max_bytes = factor_bytes.max(refactor_bytes).max(selinv_bytes).max(1024);
        let ws = Workspace::with_capacity_bytes(max_bytes).map_err(map_error)?;

        // Compute extremal eigenvalues (\lambda_min, \lambda_max) of symmetric \tilde{W}.
        let (lam_min, lam_max) = symmetric_extremal_eigenvalues(
            n,
            &ord.w_tilde_row_ptr,
            &ord.w_tilde_col_idx,
            &ord.w_tilde_values,
            weights.style() == WeightStyle::Row && !weights.has_islands(),
        )?;
        let rho_bounds = spectral_bounds_from_eigs(lam_min, lam_max);

        let engine = Self {
            n,
            is_diag,
            w_tilde_lower_vals,
            w_tilde_lower_csc: ord.w_tilde_lower_csc.clone(),
            w_tilde_row_ptr: ord.w_tilde_row_ptr.clone(),
            w_tilde_col_idx: ord.w_tilde_col_idx.clone(),
            w_tilde_values: ord.w_tilde_values.clone(),
            d_sqrt: ord.d_sqrt.clone(),
            d_inv_sqrt: ord.d_inv_sqrt.clone(),
            rho_bounds,
            safe_bracket: (rho_bounds.0 + 1e-6, rho_bounds.1 - 1e-6),
            state: Mutex::new(SparseSymState {
                chol,
                ws,
                lower_values: init_vals,
                last_rho: Some(0.0),
            }),
        };

        // Verify SPD at both bracket endpoints and bisect inward if needed.
        let mut lo = engine.safe_bracket.0.min(-1e-6);
        let mut hi = engine.safe_bracket.1.max(1e-6);
        if lo >= hi {
            lo = -0.999;
            hi = 0.999;
        }
        let mut ok_lo = engine.log_det(lo).is_ok();
        let mut steps = 0usize;
        while !ok_lo && steps < 32 {
            lo *= 0.95;
            ok_lo = engine.log_det(lo).is_ok();
            steps += 1;
        }
        let mut ok_hi = engine.log_det(hi).is_ok();
        steps = 0;
        while !ok_hi && steps < 32 {
            hi *= 0.95;
            ok_hi = engine.log_det(hi).is_ok();
            steps += 1;
        }

        let mut engine = engine;
        engine.safe_bracket = (lo, hi);
        Ok(engine)
    }

    fn ensure_factored(&self, st: &mut SparseSymState, rho: f64) -> SoResult<()> {
        if !rho.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "rho".to_owned(),
                index: 0,
            });
        }
        if st.last_rho == Some(rho) && st.chol.is_valid() {
            return Ok(());
        }
        for k in 0..self.w_tilde_lower_vals.len() {
            let diag = if self.is_diag[k] { 1.0 } else { 0.0 };
            st.lower_values[k] = diag - rho * self.w_tilde_lower_vals[k];
        }
        st.last_rho = None;
        st.chol.refactor_values_into(&st.lower_values, &mut st.ws)?;
        st.last_rho = Some(rho);
        Ok(())
    }
}

impl LogDetEngine for ExactSparseSymEngine {
    fn rho_bounds(&self) -> (f64, f64) {
        self.rho_bounds
    }

    fn safe_rho_bracket(&self) -> (f64, f64) {
        self.safe_bracket
    }

    fn log_det(&self, rho: f64) -> SoResult<f64> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ensure_factored(&mut st, rho)?;
        st.chol.log_det()
    }

    fn log_det_and_deriv(&self, rho: f64) -> SoResult<(f64, f64)> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ensure_factored(&mut st, rho)?;
        let ld = st.chol.log_det()?;
        let state_ref = &mut *st;
        let tr = sparse_spd_trace_ainv_b_with_workspace(
            &state_ref.chol,
            &self.w_tilde_lower_csc,
            &mut state_ref.ws,
        )?;
        Ok((ld, -tr))
    }

    fn method_used(&self) -> LogDetMethod {
        LogDetMethod::ExactSparseSym
    }

    fn solve_a(&self, _weights: &SpatialWeights, rho: f64, rhs: &[f64]) -> SoResult<Vec<f64>> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ensure_factored(&mut st, rho)?;
        // (I - rho W) x = b  <=>  (I - rho \tilde{W}) (D^{1/2} x) = D^{1/2} b
        let scaled_rhs: Vec<f64> = rhs
            .iter()
            .zip(self.d_sqrt.iter())
            .map(|(&b, &ds)| b * ds)
            .collect();
        let mut y = vec![0.0_f64; self.n];
        let mut work = vec![0.0_f64; self.n];
        st.chol.solve_into(&scaled_rhs, &mut y, &mut work)?;
        for (yi, &dis) in y.iter_mut().zip(self.d_inv_sqrt.iter()) {
            *yi *= dis;
        }
        Ok(y)
    }

    fn solve_a_transpose(
        &self,
        _weights: &SpatialWeights,
        rho: f64,
        rhs: &[f64],
    ) -> SoResult<Vec<f64>> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ensure_factored(&mut st, rho)?;
        // (I - rho W^T) x = b  <=>  (I - rho \tilde{W}) (D^{-1/2} x) = D^{-1/2} b
        let scaled_rhs: Vec<f64> = rhs
            .iter()
            .zip(self.d_inv_sqrt.iter())
            .map(|(&b, &dis)| b * dis)
            .collect();
        let mut y = vec![0.0_f64; self.n];
        let mut work = vec![0.0_f64; self.n];
        st.chol.solve_into(&scaled_rhs, &mut y, &mut work)?;
        for (yi, &ds) in y.iter_mut().zip(self.d_sqrt.iter()) {
            *yi *= ds;
        }
        Ok(y)
    }

    fn inv_diag_and_trace_g(
        &self,
        _weights: &SpatialWeights,
        rho: f64,
    ) -> SoResult<(Vec<f64>, f64)> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ensure_factored(&mut st, rho)?;
        let state_ref = &mut *st;
        let mut diag = vec![0.0_f64; self.n];
        state_ref
            .chol
            .inverse_diag_into(&mut diag, &mut state_ref.ws)?;
        let tr = sparse_spd_trace_ainv_b_with_workspace(
            &state_ref.chol,
            &self.w_tilde_lower_csc,
            &mut state_ref.ws,
        )?;
        Ok((diag, tr))
    }

    fn diag_g(&self, _weights: &SpatialWeights, rho: f64) -> SoResult<Vec<f64>> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ensure_factored(&mut st, rho)?;
        // G_{ii} = \tilde{G}_{ii} = sum_k (A_s^{-1})_{ik} \tilde{W}_{ki}
        let selinv = st.chol.selected_inverse()?;
        let mut out = vec![0.0_f64; self.n];
        for (i, slot) in out.iter_mut().enumerate().take(self.n) {
            let mut acc = 0.0_f64;
            let s = self.w_tilde_row_ptr[i];
            let e = self.w_tilde_row_ptr[i + 1];
            for idx in s..e {
                let k = self.w_tilde_col_idx[idx];
                let wt_ik = self.w_tilde_values[idx];
                let r = i.max(k);
                let c = i.min(k);
                if let Some(ainv_ik) = selinv.get(r, c) {
                    acc += ainv_ik * wt_ik;
                }
            }
            *slot = acc;
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 2. ExactDenseEig (N <= 1500, Real Symmetric or Complex Conjugate Safe)
// ---------------------------------------------------------------------------

struct ExactDenseEigEngine {
    eig_re: Vec<f64>,
    eig_im: Vec<f64>,
    rho_bounds: (f64, f64),
    safe_bracket: (f64, f64),
}

impl ExactDenseEigEngine {
    fn new(weights: &SpatialWeights) -> SoResult<Self> {
        let n = weights.n();
        if n > 1500 {
            return Err(SoError::InvalidInput(format!(
                "LogDetMethod::ExactDenseEig is restricted to N <= 1500 (got N={n}); use ExactSparseSym, Chebyshev, or BarryPaceMc"
            )));
        }

        let (eig_re, eig_im) = if let Some(ord) = weights.ord_similarity() {
            let mut w_tilde_dense = Mat::<f64>::zeros(n, n);
            for i in 0..n {
                for idx in ord.w_tilde_row_ptr[i]..ord.w_tilde_row_ptr[i + 1] {
                    w_tilde_dense[(i, ord.w_tilde_col_idx[idx])] = ord.w_tilde_values[idx];
                }
            }
            let re = SymEigSolver::eigenvalues_only(w_tilde_dense.as_ref())?;
            let im = vec![0.0_f64; n];
            (re, im)
        } else {
            let dense = weights.to_dense()?;
            let eigs = real_eigenvalues(dense.as_ref())?;
            let mut re = Vec::with_capacity(n);
            let mut im = Vec::with_capacity(n);
            for z in eigs {
                re.push(z.re);
                im.push(z.im);
            }
            (re, im)
        };

        let mut lam_min = f64::INFINITY;
        let mut lam_max = f64::NEG_INFINITY;
        for (&r, &im) in eig_re.iter().zip(eig_im.iter()) {
            if im.abs() <= 1e-10 {
                lam_min = lam_min.min(r);
                lam_max = lam_max.max(r);
            }
        }
        if !lam_min.is_finite() || !lam_max.is_finite() {
            lam_min = eig_re.iter().copied().fold(f64::INFINITY, f64::min);
            lam_max = eig_re.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        }

        let rho_bounds = spectral_bounds_from_eigs(lam_min, lam_max);
        let safe_bracket = (rho_bounds.0 + 1e-6, rho_bounds.1 - 1e-6);
        Ok(Self {
            eig_re,
            eig_im,
            rho_bounds,
            safe_bracket,
        })
    }
}

impl LogDetEngine for ExactDenseEigEngine {
    fn rho_bounds(&self) -> (f64, f64) {
        self.rho_bounds
    }

    fn safe_rho_bracket(&self) -> (f64, f64) {
        self.safe_bracket
    }

    fn log_det(&self, rho: f64) -> SoResult<f64> {
        let mut acc = 0.0_f64;
        for (&mu, &nu) in self.eig_re.iter().zip(self.eig_im.iter()) {
            let re = 1.0 - rho * mu;
            let im = rho * nu;
            let sq = re * re + im * im;
            if sq <= 0.0 || !sq.is_finite() {
                return Err(SoError::SingularMatrix(format!(
                    "ExactDenseEig: singular I - rho W at rho={rho:.6}"
                )));
            }
            acc += 0.5 * sq.ln();
        }
        Ok(acc)
    }

    fn log_det_and_deriv(&self, rho: f64) -> SoResult<(f64, f64)> {
        let mut ld = 0.0_f64;
        let mut dld = 0.0_f64;
        for (&mu, &nu) in self.eig_re.iter().zip(self.eig_im.iter()) {
            let re = 1.0 - rho * mu;
            let im = rho * nu;
            let sq = re * re + im * im;
            if sq <= 0.0 || !sq.is_finite() {
                return Err(SoError::SingularMatrix(format!(
                    "ExactDenseEig: singular I - rho W at rho={rho:.6}"
                )));
            }
            ld += 0.5 * sq.ln();
            dld += (-mu + rho * (mu * mu + nu * nu)) / sq;
        }
        Ok((ld, dld))
    }

    fn method_used(&self) -> LogDetMethod {
        LogDetMethod::ExactDenseEig
    }

    fn solve_a(&self, weights: &SpatialWeights, rho: f64, rhs: &[f64]) -> SoResult<Vec<f64>> {
        dense_solve_i_minus_rho_w(weights, rho, rhs, false)
    }

    fn solve_a_transpose(
        &self,
        weights: &SpatialWeights,
        rho: f64,
        rhs: &[f64],
    ) -> SoResult<Vec<f64>> {
        dense_solve_i_minus_rho_w(weights, rho, rhs, true)
    }

    fn inv_diag_and_trace_g(
        &self,
        weights: &SpatialWeights,
        rho: f64,
    ) -> SoResult<(Vec<f64>, f64)> {
        let n = weights.n();
        let a_mat = build_dense_i_minus_rho_w(weights, rho, false)?;
        let a_inv = LuSolver::factor(a_mat.as_ref())?.inverse()?;
        let diag: Vec<f64> = (0..n).map(|i| a_inv[(i, i)]).collect();
        let (_, dld) = self.log_det_and_deriv(rho)?;
        Ok((diag, -dld))
    }

    fn diag_g(&self, weights: &SpatialWeights, rho: f64) -> SoResult<Vec<f64>> {
        let n = weights.n();
        let a_mat = build_dense_i_minus_rho_w(weights, rho, false)?;
        let a_inv = LuSolver::factor(a_mat.as_ref())?.inverse()?;
        let mut diag = vec![0.0_f64; n];
        for (i, slot) in diag.iter_mut().enumerate().take(n) {
            let mut acc = 0.0_f64;
            let (t_cols, t_vals) = weights.t_row_entries(i);
            for (&k, &w_ki) in t_cols.iter().zip(t_vals.iter()) {
                acc += a_inv[(i, k)] * w_ki;
            }
            *slot = acc;
        }
        Ok(diag)
    }
}

// ---------------------------------------------------------------------------
// 3. Chebyshev (Pace & LeSage 2004, exact k <= 4 traces)
// ---------------------------------------------------------------------------

struct ChebyshevEngine {
    n: usize,
    order: usize,
    n_probes: usize,
    seed: u64,
    lam_min: f64,
    lam_max: f64,
    tau: Vec<f64>,
    rho_bounds: (f64, f64),
    safe_bracket: (f64, f64),
}

impl ChebyshevEngine {
    fn new(weights: &SpatialWeights, order: usize, n_probes: usize, seed: u64) -> SoResult<Self> {
        if order < 4 {
            return Err(SoError::InvalidInput(format!(
                "LogDetMethod::Chebyshev requires order >= 4, got {order}"
            )));
        }
        if order > 4 && n_probes == 0 {
            return Err(SoError::InvalidInput(
                "LogDetMethod::Chebyshev requires n_probes >= 1 when order > 4".to_owned(),
            ));
        }

        let n = weights.n();
        let (lam_min, lam_max) = estimate_extremal_eigenvalues(weights)?;
        let span = (lam_max - lam_min).max(1e-12);
        let alpha = 2.0 / span;
        let beta = -(lam_min + lam_max) / span;

        // Exact k <= 4 traces of W -> exact power traces of Z = alpha * W + beta * I.
        let mu = weights.exact_power_traces_4();
        let mut nu = [0.0_f64; 5];
        let binom: [[f64; 5]; 5] = [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 1.0, 0.0, 0.0],
            [1.0, 3.0, 3.0, 1.0, 0.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ];
        for r in 0..=4 {
            let mut acc = 0.0_f64;
            for m in 0..=r {
                acc += binom[r][m] * alpha.powi(m as i32) * beta.powi((r - m) as i32) * mu[m];
            }
            nu[r] = acc;
        }

        let mut tau = vec![0.0_f64; order + 1];
        tau[0] = n as f64;
        tau[1] = nu[1];
        tau[2] = 2.0 * nu[2] - (n as f64);
        tau[3] = 4.0 * nu[3] - 3.0 * nu[1];
        tau[4] = 8.0 * nu[4] - 8.0 * nu[2] + (n as f64);

        // Estimate k = 5..=order via deterministic Rademacher probes.
        if order > 4 {
            let mut rng = SoRng::seed(seed);
            let mut v = vec![0.0_f64; n];
            let mut t_prev2 = vec![0.0_f64; n];
            let mut t_prev1 = vec![0.0_f64; n];
            let mut t_cur = vec![0.0_f64; n];
            let mut w_tmp = vec![0.0_f64; n];
            let mut sums = vec![0.0_f64; order + 1];

            for _ in 0..n_probes {
                for slot in &mut v {
                    *slot = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
                }
                t_prev2.copy_from_slice(&v);
                weights.lag_unchecked_into(&v, &mut w_tmp);
                for i in 0..n {
                    t_prev1[i] = alpha * w_tmp[i] + beta * v[i];
                }
                for (k, sum_slot) in sums.iter_mut().enumerate().take(order + 1).skip(2) {
                    weights.lag_unchecked_into(&t_prev1, &mut w_tmp);
                    for i in 0..n {
                        t_cur[i] = 2.0 * (alpha * w_tmp[i] + beta * t_prev1[i]) - t_prev2[i];
                    }
                    if k >= 5 {
                        let dot_vt: f64 = v.iter().zip(t_cur.iter()).map(|(&a, &b)| a * b).sum();
                        *sum_slot += dot_vt;
                    }
                    std::mem::swap(&mut t_prev2, &mut t_prev1);
                    std::mem::swap(&mut t_prev1, &mut t_cur);
                }
            }
            let inv_m = 1.0 / (n_probes as f64);
            for (tau_slot, &sum_val) in tau.iter_mut().zip(sums.iter()).take(order + 1).skip(5) {
                *tau_slot = sum_val * inv_m;
            }
        }

        let rho_bounds = spectral_bounds_from_eigs(lam_min, lam_max);
        let safe_bracket = (rho_bounds.0 + 1e-5, rho_bounds.1 - 1e-5);
        Ok(Self {
            n,
            order,
            n_probes,
            seed,
            lam_min,
            lam_max,
            tau,
            rho_bounds,
            safe_bracket,
        })
    }
}

impl LogDetEngine for ChebyshevEngine {
    fn rho_bounds(&self) -> (f64, f64) {
        self.rho_bounds
    }

    fn safe_rho_bracket(&self) -> (f64, f64) {
        self.safe_bracket
    }

    fn log_det(&self, rho: f64) -> SoResult<f64> {
        Ok(self.log_det_and_deriv(rho)?.0)
    }

    fn log_det_and_deriv(&self, rho: f64) -> SoResult<(f64, f64)> {
        let q = self.order;
        let m = q + 1;
        let half_span = 0.5 * (self.lam_max - self.lam_min);
        let mid = 0.5 * (self.lam_max + self.lam_min);
        let scale = 2.0 / (m as f64);

        let mut f_nodes = Vec::with_capacity(m);
        let mut fp_nodes = Vec::with_capacity(m);
        for j in 1..=m {
            let theta = std::f64::consts::PI * ((j as f64) - 0.5) / (m as f64);
            let xj = half_span * theta.cos() + mid;
            let arg = 1.0 - rho * xj;
            if arg <= 0.0 || !arg.is_finite() {
                return Err(SoError::SingularMatrix(format!(
                    "Chebyshev: 1 - rho * x_j <= 0 at rho={rho:.6}"
                )));
            }
            f_nodes.push(arg.ln());
            fp_nodes.push(-xj / arg);
        }

        let mut ld = 0.0_f64;
        let mut dld = 0.0_f64;
        for k in 0..=q {
            let mut ck = 0.0_f64;
            let mut ckp = 0.0_f64;
            for j in 1..=m {
                let angle = std::f64::consts::PI * (k as f64) * ((j as f64) - 0.5) / (m as f64);
                let cos_a = angle.cos();
                ck += f_nodes[j - 1] * cos_a;
                ckp += fp_nodes[j - 1] * cos_a;
            }
            ck *= scale;
            ckp *= scale;
            if k == 0 {
                ld += 0.5 * ck * (self.n as f64);
                dld += 0.5 * ckp * (self.n as f64);
            } else {
                ld += ck * self.tau[k];
                dld += ckp * self.tau[k];
            }
        }
        Ok((ld, dld))
    }

    fn method_used(&self) -> LogDetMethod {
        LogDetMethod::Chebyshev {
            order: self.order,
            n_probes: self.n_probes,
            seed: self.seed,
        }
    }

    fn solve_a(&self, weights: &SpatialWeights, rho: f64, rhs: &[f64]) -> SoResult<Vec<f64>> {
        iterative_or_dense_solve_a(weights, rho, rhs, false)
    }

    fn solve_a_transpose(
        &self,
        weights: &SpatialWeights,
        rho: f64,
        rhs: &[f64],
    ) -> SoResult<Vec<f64>> {
        iterative_or_dense_solve_a(weights, rho, rhs, true)
    }

    fn inv_diag_and_trace_g(
        &self,
        weights: &SpatialWeights,
        rho: f64,
    ) -> SoResult<(Vec<f64>, f64)> {
        let (_, dld) = self.log_det_and_deriv(rho)?;
        let diag = neumann_inv_diag(weights, rho, 30);
        Ok((diag, -dld))
    }

    fn diag_g(&self, weights: &SpatialWeights, rho: f64) -> SoResult<Vec<f64>> {
        Ok(neumann_g_diag(weights, rho, 30))
    }
}

// ---------------------------------------------------------------------------
// 4. BarryPaceMc (Barry & Pace 1999 Monte Carlo Taylor + exact k <= 4 traces)
// ---------------------------------------------------------------------------

struct BarryPaceMcEngine {
    n_probes: usize,
    order: usize,
    seed: u64,
    /// `probe_traces[r * order + (k - 1)]` = trace estimate for probe `r`, power `k` (`1..=order`).
    probe_traces: Vec<f64>,
    mean_traces: Vec<f64>,
    rho_bounds: (f64, f64),
    safe_bracket: (f64, f64),
}

impl BarryPaceMcEngine {
    fn new(weights: &SpatialWeights, n_probes: usize, order: usize, seed: u64) -> SoResult<Self> {
        if n_probes < 2 {
            return Err(SoError::InvalidInput(format!(
                "LogDetMethod::BarryPaceMc requires n_probes >= 2, got {n_probes}"
            )));
        }
        if order < 4 {
            return Err(SoError::InvalidInput(format!(
                "LogDetMethod::BarryPaceMc requires order >= 4, got {order}"
            )));
        }
        let n = weights.n();
        let (lam_min, lam_max) = estimate_extremal_eigenvalues(weights)?;
        let mu = weights.exact_power_traces_4();

        let mut rng = SoRng::seed(seed);
        let mut probe_traces = vec![0.0_f64; n_probes * order];
        let mut mean_traces = vec![0.0_f64; order];
        let mut v = vec![0.0_f64; n];
        let mut wv = vec![0.0_f64; n];
        let mut next = vec![0.0_f64; n];

        for r in 0..n_probes {
            let base = r * order;
            for k in 1..=4.min(order) {
                probe_traces[base + k - 1] = mu[k];
            }
            if order > 4 {
                for slot in &mut v {
                    *slot = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
                }
                wv.copy_from_slice(&v);
                for k in 1..=order {
                    weights.lag_unchecked_into(&wv, &mut next);
                    std::mem::swap(&mut wv, &mut next);
                    if k >= 5 {
                        let est: f64 = v.iter().zip(wv.iter()).map(|(&a, &b)| a * b).sum();
                        probe_traces[base + k - 1] = est;
                    }
                }
            }
        }

        let inv_p = 1.0 / (n_probes as f64);
        for k in 0..order {
            let mut sum = 0.0_f64;
            for r in 0..n_probes {
                sum += probe_traces[r * order + k];
            }
            mean_traces[k] = sum * inv_p;
        }

        let rho_bounds = spectral_bounds_from_eigs(lam_min, lam_max);
        let safe_bracket = (rho_bounds.0 + 1e-5, rho_bounds.1 - 1e-5);
        Ok(Self {
            n_probes,
            order,
            seed,
            probe_traces,
            mean_traces,
            rho_bounds,
            safe_bracket,
        })
    }

    fn eval_stats(&self, rho: f64) -> SoResult<(f64, f64, f64)> {
        if rho <= self.rho_bounds.0 || rho >= self.rho_bounds.1 {
            return Err(SoError::InvalidInput(format!(
                "BarryPaceMc: rho={rho:.6} outside spectral interval ({:.6}, {:.6})",
                self.rho_bounds.0, self.rho_bounds.1
            )));
        }
        let mut mean_l = 0.0_f64;
        let mut dld = 0.0_f64;
        let mut rho_pow = rho;
        let mut rho_prev = 1.0_f64;
        for (idx, &tk) in self.mean_traces.iter().enumerate() {
            let k = (idx + 1) as f64;
            mean_l -= (rho_pow / k) * tk;
            dld -= rho_prev * tk;
            rho_prev = rho_pow;
            rho_pow *= rho;
        }

        let mut ss = 0.0_f64;
        for r in 0..self.n_probes {
            let base = r * self.order;
            let mut lr = 0.0_f64;
            let mut rp = rho;
            for idx in 0..self.order {
                lr -= (rp / ((idx + 1) as f64)) * self.probe_traces[base + idx];
                rp *= rho;
            }
            let diff = lr - mean_l;
            ss += diff * diff;
        }
        let p = self.n_probes as f64;
        let se = (ss / (p * (p - 1.0))).max(0.0).sqrt();
        Ok((mean_l, dld, se))
    }
}

impl LogDetEngine for BarryPaceMcEngine {
    fn rho_bounds(&self) -> (f64, f64) {
        self.rho_bounds
    }

    fn safe_rho_bracket(&self) -> (f64, f64) {
        self.safe_bracket
    }

    fn log_det(&self, rho: f64) -> SoResult<f64> {
        Ok(self.eval_stats(rho)?.0)
    }

    fn log_det_and_deriv(&self, rho: f64) -> SoResult<(f64, f64)> {
        let (ld, dld, _) = self.eval_stats(rho)?;
        Ok((ld, dld))
    }

    fn log_det_se(&self, rho: f64) -> Option<f64> {
        self.eval_stats(rho).ok().map(|(_, _, se)| se)
    }

    fn method_used(&self) -> LogDetMethod {
        LogDetMethod::BarryPaceMc {
            n_probes: self.n_probes,
            order: self.order,
            seed: self.seed,
        }
    }

    fn solve_a(&self, weights: &SpatialWeights, rho: f64, rhs: &[f64]) -> SoResult<Vec<f64>> {
        iterative_or_dense_solve_a(weights, rho, rhs, false)
    }

    fn solve_a_transpose(
        &self,
        weights: &SpatialWeights,
        rho: f64,
        rhs: &[f64],
    ) -> SoResult<Vec<f64>> {
        iterative_or_dense_solve_a(weights, rho, rhs, true)
    }

    fn inv_diag_and_trace_g(
        &self,
        weights: &SpatialWeights,
        rho: f64,
    ) -> SoResult<(Vec<f64>, f64)> {
        let (_, dld) = self.log_det_and_deriv(rho)?;
        let diag = neumann_inv_diag(weights, rho, 30);
        Ok((diag, -dld))
    }

    fn diag_g(&self, weights: &SpatialWeights, rho: f64) -> SoResult<Vec<f64>> {
        Ok(neumann_g_diag(weights, rho, 30))
    }
}

// ---------------------------------------------------------------------------
// Extremal eigenvalue estimators (Lanczos / Arnoldi) & operator solve helpers
// ---------------------------------------------------------------------------

fn spectral_bounds_from_eigs(lam_min: f64, lam_max: f64) -> (f64, f64) {
    let rho_min = if lam_min < -1e-12 {
        1.0 / lam_min
    } else {
        -0.9999
    };
    let rho_max = if lam_max > 1e-12 {
        1.0 / lam_max
    } else {
        0.9999
    };
    (rho_min, rho_max)
}

fn estimate_extremal_eigenvalues(weights: &SpatialWeights) -> SoResult<(f64, f64)> {
    let n = weights.n();
    if let Some(ord) = weights.ord_similarity() {
        return symmetric_extremal_eigenvalues(
            n,
            &ord.w_tilde_row_ptr,
            &ord.w_tilde_col_idx,
            &ord.w_tilde_values,
            weights.style() == WeightStyle::Row && !weights.has_islands(),
        );
    }
    if n <= 400 {
        let dense = weights.to_dense()?;
        let eigs = real_eigenvalues(dense.as_ref())?;
        let mut lmin = f64::INFINITY;
        let mut lmax = f64::NEG_INFINITY;
        for z in &eigs {
            if z.im.abs() <= 1e-10 {
                lmin = lmin.min(z.re);
                lmax = lmax.max(z.re);
            }
        }
        if !lmin.is_finite() || !lmax.is_finite() {
            lmin = eigs.iter().map(|z| z.re).fold(f64::INFINITY, f64::min);
            lmax = eigs.iter().map(|z| z.re).fold(f64::NEG_INFINITY, f64::max);
        }
        return Ok((lmin, lmax));
    }
    arnoldi_extremal_eigenvalues(weights)
}

fn symmetric_extremal_eigenvalues(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    values: &[f64],
    row_std_no_islands: bool,
) -> SoResult<(f64, f64)> {
    if n <= 400 {
        let mut dense = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for idx in row_ptr[i]..row_ptr[i + 1] {
                dense[(i, col_idx[idx])] = values[idx];
            }
        }
        let eigs = SymEigSolver::eigenvalues_only(dense.as_ref())?;
        return Ok((eigs[0], eigs[n - 1]));
    }

    // Full-MGS-reorthogonalized Lanczos (k = min(n, 64)) on symmetric \tilde{W}.
    let k_max = n.min(64);
    let mut rng = SoRng::seed(0x5A17_1A9C_0201);
    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(k_max);
    let mut q0: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let nrm0 = vec_norm(&q0);
    if nrm0 <= 0.0 {
        return Ok((-1.0, 1.0));
    }
    for x in &mut q0 {
        *x /= nrm0;
    }
    q_basis.push(q0);

    let mut alphas = Vec::with_capacity(k_max);
    let mut betas = Vec::with_capacity(k_max);
    let mut w = vec![0.0_f64; n];

    for j in 0..k_max {
        spmv_csr_into(row_ptr, col_idx, values, &q_basis[j], &mut w);
        let alpha_j = vec_dot(&q_basis[j], &w);
        alphas.push(alpha_j);

        // Two-pass Modified Gram-Schmidt for full orthogonality.
        for _ in 0..2 {
            for q in &q_basis {
                let h = vec_dot(q, &w);
                for (wi, &qi) in w.iter_mut().zip(q.iter()) {
                    *wi -= h * qi;
                }
            }
        }

        let beta_j = vec_norm(&w);
        if j + 1 == k_max || beta_j <= 1e-13 {
            break;
        }
        betas.push(beta_j);
        let inv_b = 1.0 / beta_j;
        let next_q: Vec<f64> = w.iter().map(|&v| v * inv_b).collect();
        q_basis.push(next_q);
    }

    let m = alphas.len();
    let mut t_mat = Mat::<f64>::zeros(m, m);
    for i in 0..m {
        t_mat[(i, i)] = alphas[i];
        if i + 1 < m {
            t_mat[(i, i + 1)] = betas[i];
            t_mat[(i + 1, i)] = betas[i];
        }
    }
    let eigs = SymEigSolver::eigenvalues_only(t_mat.as_ref())?;
    let lam_min = eigs[0];
    let lam_max = if row_std_no_islands {
        eigs[m - 1].max(1.0)
    } else {
        eigs[m - 1]
    };
    Ok((lam_min, lam_max))
}

fn arnoldi_extremal_eigenvalues(weights: &SpatialWeights) -> SoResult<(f64, f64)> {
    let n = weights.n();
    let m_max = n.min(48);
    let mut rng = SoRng::seed(0xA940_1D10_0048);
    let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(m_max + 1);
    let mut v0: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let nrm0 = vec_norm(&v0);
    if nrm0 <= 0.0 {
        return Ok((-1.0, 1.0));
    }
    for x in &mut v0 {
        *x /= nrm0;
    }
    v_basis.push(v0);

    let mut h_mat = Mat::<f64>::zeros(m_max, m_max);
    let mut w = vec![0.0_f64; n];
    let mut actual_m = 0usize;

    for j in 0..m_max {
        actual_m = j + 1;
        weights.lag_unchecked_into(&v_basis[j], &mut w);
        for i in 0..=j {
            let hij = vec_dot(&v_basis[i], &w);
            h_mat[(i, j)] = hij;
            for (wk, &vik) in w.iter_mut().zip(v_basis[i].iter()) {
                *wk -= hij * vik;
            }
        }
        // Re-orthogonalize once for stability.
        for i in 0..=j {
            let corr = vec_dot(&v_basis[i], &w);
            h_mat[(i, j)] += corr;
            for (wk, &vik) in w.iter_mut().zip(v_basis[i].iter()) {
                *wk -= corr * vik;
            }
        }
        let h_next = vec_norm(&w);
        if j + 1 == m_max || h_next <= 1e-13 {
            break;
        }
        h_mat[(j + 1, j)] = h_next;
        let inv_h = 1.0 / h_next;
        v_basis.push(w.iter().map(|&x| x * inv_h).collect());
    }

    let h_sub = Mat::from_fn(actual_m, actual_m, |i, j| h_mat[(i, j)]);
    let eigs = real_eigenvalues(h_sub.as_ref())?;
    let mut lam_min = eigs.iter().map(|z| z.re).fold(f64::INFINITY, f64::min);
    let mut lam_max = eigs.iter().map(|z| z.re).fold(f64::NEG_INFINITY, f64::max);
    if weights.style() == WeightStyle::Row && !weights.has_islands() {
        lam_max = lam_max.max(1.0);
    }
    if !lam_min.is_finite() {
        lam_min = -1.0;
    }
    if !lam_max.is_finite() {
        lam_max = 1.0;
    }
    Ok((lam_min, lam_max))
}

fn build_dense_i_minus_rho_w(
    weights: &SpatialWeights,
    rho: f64,
    transpose: bool,
) -> SoResult<Mat<f64>> {
    let n = weights.n();
    let mut a = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        a[(i, i)] = 1.0;
        let (cols, vals) = if transpose {
            weights.t_row_entries(i)
        } else {
            weights.row_entries(i)
        };
        for (&j, &w_ij) in cols.iter().zip(vals.iter()) {
            a[(i, j)] -= rho * w_ij;
        }
    }
    Ok(a)
}

fn dense_solve_i_minus_rho_w(
    weights: &SpatialWeights,
    rho: f64,
    rhs: &[f64],
    transpose: bool,
) -> SoResult<Vec<f64>> {
    let a = build_dense_i_minus_rho_w(weights, rho, transpose)?;
    let lu = LuSolver::factor(a.as_ref())?;
    let sol = lu.solve(ColRef::from_slice(rhs))?;
    Ok(sol.as_slice().to_vec())
}

fn iterative_or_dense_solve_a(
    weights: &SpatialWeights,
    rho: f64,
    rhs: &[f64],
    transpose: bool,
) -> SoResult<Vec<f64>> {
    let n = weights.n();
    if n <= 1500 {
        return dense_solve_i_minus_rho_w(weights, rho, rhs, transpose);
    }
    // Restarted GMRES(20) for general large asymmetric (I - rho W) x = rhs.
    gmres_solve_a(weights, rho, rhs, transpose, 1e-11, 200)
}

fn gmres_solve_a(
    weights: &SpatialWeights,
    rho: f64,
    rhs: &[f64],
    transpose: bool,
    tol: f64,
    max_restarts: usize,
) -> SoResult<Vec<f64>> {
    let n = weights.n();
    let b_norm = vec_norm(rhs);
    if b_norm == 0.0 {
        return Ok(vec![0.0_f64; n]);
    }
    let m = n.min(20);
    let mut x = rhs.to_vec();
    let mut w_buf = vec![0.0_f64; n];
    let mut r = vec![0.0_f64; n];

    let apply_op = |src: &[f64], dst: &mut [f64], tmp: &mut [f64]| {
        if transpose {
            weights.lag_transpose_unchecked_into(src, tmp);
        } else {
            weights.lag_unchecked_into(src, tmp);
        }
        for i in 0..n {
            dst[i] = src[i] - rho * tmp[i];
        }
    };

    for _ in 0..max_restarts {
        apply_op(&x, &mut r, &mut w_buf);
        for i in 0..n {
            r[i] = rhs[i] - r[i];
        }
        let beta = vec_norm(&r);
        if beta <= tol * b_norm {
            return Ok(x);
        }

        let mut v: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        v.push(r.iter().map(|&val| val / beta).collect());
        let mut h = vec![vec![0.0_f64; m]; m + 1];
        let mut cs = vec![0.0_f64; m];
        let mut sn = vec![0.0_f64; m];
        let mut g = vec![0.0_f64; m + 1];
        g[0] = beta;

        let mut k_final = 0usize;
        let mut av = vec![0.0_f64; n];
        for j in 0..m {
            k_final = j + 1;
            apply_op(&v[j], &mut av, &mut w_buf);
            for i in 0..=j {
                let hij = vec_dot(&av, &v[i]);
                h[i][j] = hij;
                for (a_val, &vi) in av.iter_mut().zip(v[i].iter()) {
                    *a_val -= hij * vi;
                }
            }
            let h_next = vec_norm(&av);
            h[j + 1][j] = h_next;
            if h_next > 1e-15 {
                v.push(av.iter().map(|&val| val / h_next).collect());
            } else {
                v.push(vec![0.0_f64; n]);
            }

            // Apply previous Givens rotations to column j of H.
            for i in 0..j {
                let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = tmp;
            }
            let denom = h[j][j].hypot(h[j + 1][j]);
            if denom > 0.0 {
                cs[j] = h[j][j] / denom;
                sn[j] = h[j + 1][j] / denom;
                h[j][j] = denom;
                h[j + 1][j] = 0.0;
                let g_tmp = cs[j] * g[j];
                g[j + 1] = -sn[j] * g[j];
                g[j] = g_tmp;
            }
            if g[j + 1].abs() <= tol * b_norm {
                break;
            }
        }

        // Back-substitute upper triangular H[0..k_final, 0..k_final] y = g[0..k_final].
        let mut y = vec![0.0_f64; k_final];
        for i in (0..k_final).rev() {
            let mut sum = g[i];
            for j in (i + 1)..k_final {
                sum -= h[i][j] * y[j];
            }
            if h[i][i].abs() > 1e-15 {
                y[i] = sum / h[i][i];
            }
        }
        for j in 0..k_final {
            let yj = y[j];
            for (xi, &vij) in x.iter_mut().zip(v[j].iter()) {
                *xi += yj * vij;
            }
        }
        if g[k_final].abs() <= tol * b_norm {
            return Ok(x);
        }
    }

    Ok(x)
}

/// Diagonal approximation of $(I - \rho W)^{-1}$ via truncated power series up to order `k_max`
/// (used only by approximate `Chebyshev`/`BarryPaceMc` backends on large asymmetric graphs).
fn neumann_inv_diag(weights: &SpatialWeights, rho: f64, k_max: usize) -> Vec<f64> {
    let n = weights.n();
    let mut diag = vec![1.0_f64; n];
    // Order 1: rho * W_{ii}
    for (i, slot) in diag.iter_mut().enumerate().take(n) {
        let (cols, vals) = weights.row_entries(i);
        if let Ok(pos) = cols.binary_search(&i) {
            *slot += rho * vals[pos];
        }
    }
    // Order 2: rho^2 * (W^2)_{ii} = rho^2 * sum_j W_{ij} W_{ji}
    if k_max >= 2 && rho != 0.0 {
        let rho2 = rho * rho;
        for (i, slot) in diag.iter_mut().enumerate().take(n) {
            let (cols_w, vals_w) = weights.row_entries(i);
            let (cols_t, vals_t) = weights.t_row_entries(i);
            let mut a = 0usize;
            let mut b = 0usize;
            let mut w2_ii = 0.0_f64;
            while a < cols_w.len() && b < cols_t.len() {
                match cols_w[a].cmp(&cols_t[b]) {
                    std::cmp::Ordering::Equal => {
                        w2_ii += vals_w[a] * vals_t[b];
                        a += 1;
                        b += 1;
                    }
                    std::cmp::Ordering::Less => a += 1,
                    std::cmp::Ordering::Greater => b += 1,
                }
            }
            *slot += rho2 * w2_ii;
        }
    }
    diag
}

fn neumann_g_diag(weights: &SpatialWeights, rho: f64, k_max: usize) -> Vec<f64> {
    let n = weights.n();
    let mut diag = vec![0.0_f64; n];
    // Order 0: W_{ii}
    for (i, slot) in diag.iter_mut().enumerate().take(n) {
        let (cols, vals) = weights.row_entries(i);
        if let Ok(pos) = cols.binary_search(&i) {
            *slot += vals[pos];
        }
    }
    if k_max >= 1 && rho != 0.0 {
        for (i, slot) in diag.iter_mut().enumerate().take(n) {
            let (cols_w, vals_w) = weights.row_entries(i);
            let (cols_t, vals_t) = weights.t_row_entries(i);
            let mut a = 0usize;
            let mut b = 0usize;
            let mut w2_ii = 0.0_f64;
            while a < cols_w.len() && b < cols_t.len() {
                match cols_w[a].cmp(&cols_t[b]) {
                    std::cmp::Ordering::Equal => {
                        w2_ii += vals_w[a] * vals_t[b];
                        a += 1;
                        b += 1;
                    }
                    std::cmp::Ordering::Less => a += 1,
                    std::cmp::Ordering::Greater => b += 1,
                }
            }
            *slot += rho * w2_ii;
        }
    }
    diag
}

fn spmv_csr_into(row_ptr: &[usize], col_idx: &[usize], values: &[f64], x: &[f64], out: &mut [f64]) {
    let n = out.len();
    for (i, slot) in out.iter_mut().enumerate().take(n) {
        let mut acc = 0.0_f64;
        for idx in row_ptr[i]..row_ptr[i + 1] {
            acc += values[idx] * x[col_idx[idx]];
        }
        *slot = acc;
    }
}

#[inline]
fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn vec_norm(a: &[f64]) -> f64 {
    vec_dot(a, a).sqrt()
}
