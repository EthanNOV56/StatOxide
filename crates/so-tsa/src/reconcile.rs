//! Hierarchical and grouped forecast reconciliation: Bottom-Up, Top-Down (Historical
//! & Forecast Proportions), Minimum Trace (`MinTrace` OLS / WLS-Struct / WLS-Var /
//! exact zero-mean Schäfer–Strimmer Shrinkage), Empirical Risk Minimization (`ERM`
//! closed-form and FISTA $L_1$-regularized), and coherent probabilistic `PERMBU`
//! rank-copula trajectories.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, SymEigSolver, frobenius_norm, gram_xtx,
    mat_mul, mat_mul_t, validate_finite_mat,
};
use so_optim::{DiffObjective, FistaConfig, OptimConfig, ScalarObjective, minimize_fista};
use so_special::NeumaierSum;

use crate::utils::{cholesky_with_jitter, serde_mat, serde_vec_mat, symmetrize};

/// Validated summing matrix $S \in \{0, 1\}^{n_{\text{all}} \times n_{\text{bot}}}$
/// defining a hierarchical or grouped aggregation structure ($y_{\text{all}} = S y_{\text{bot}}$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierarchyMatrix {
    #[serde(with = "serde_mat")]
    s: Mat<f64>,
    bottom_rows: Vec<usize>,
    top_row: Option<usize>,
}

impl HierarchyMatrix {
    /// Construct and validate a [`HierarchyMatrix`] from an $n_{\text{all}} \times n_{\text{bot}}$
    /// binary summing matrix `s`.
    ///
    /// Every entry must be `0.0` or `1.0`, `s` must have full column rank $n_{\text{bot}}$,
    /// and each bottom column $b \in 0..n_{\text{bot}}$ must appear as a unit row $e_b^\top$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `s` is empty, has non-binary entries, or lacks a
    /// bottom identity unit row for any column, or [`SoError::SingularMatrix`] if rank-deficient.
    pub fn new(s: Mat<f64>) -> SoResult<Self> {
        let n_all = s.nrows();
        let n_bot = s.ncols();
        if n_all == 0 || n_bot == 0 || n_all < n_bot {
            return Err(SoError::InvalidInput(format!(
                "HierarchyMatrix requires n_all >= n_bot >= 1, got {n_all}x{n_bot}"
            )));
        }
        validate_finite_mat("HierarchyMatrix::s", s.as_ref())?;

        let mut bottom_rows: Vec<Option<usize>> = vec![None; n_bot];
        let mut top_row: Option<usize> = None;

        for r in 0..n_all {
            let mut ones = 0usize;
            let mut last_col = 0usize;
            for c in 0..n_bot {
                let v = s[(r, c)];
                if v == 1.0 {
                    ones += 1;
                    last_col = c;
                } else if v != 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "HierarchyMatrix entries must be 0 or 1, got {v} at ({r}, {c})"
                    )));
                }
            }
            if ones == 0 {
                return Err(SoError::InvalidInput(format!(
                    "HierarchyMatrix row {r} is all zeros"
                )));
            }
            if ones == 1 && bottom_rows[last_col].is_none() {
                bottom_rows[last_col] = Some(r);
            }
            if ones == n_bot && top_row.is_none() {
                top_row = Some(r);
            }
        }

        let mut resolved_bottom = Vec::with_capacity(n_bot);
        for (c, slot) in bottom_rows.into_iter().enumerate() {
            match slot {
                Some(r) => resolved_bottom.push(r),
                None => {
                    return Err(SoError::InvalidInput(format!(
                        "HierarchyMatrix missing unit bottom row for bottom series {c}"
                    )));
                }
            }
        }

        let qr = ColPivQrSolver::factor_equilibrated(s.as_ref())?;
        if qr.rank() < n_bot {
            return Err(SoError::SingularMatrix(format!(
                "HierarchyMatrix is rank-deficient (rank {} < {n_bot})",
                qr.rank()
            )));
        }

        Ok(Self {
            s,
            bottom_rows: resolved_bottom,
            top_row,
        })
    }

    /// Construct a canonical summing matrix $S = [S_{\text{upper}}; I_{n_{\text{bot}}}]$
    /// by vertically stacking aggregate rows `s_upper` above the $n_{\text{bot}} \times n_{\text{bot}}$
    /// identity matrix.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::new`].
    pub fn from_upper(s_upper: MatRef<'_, f64>) -> SoResult<Self> {
        let n_up = s_upper.nrows();
        let n_bot = s_upper.ncols();
        if n_bot == 0 {
            return Err(SoError::InvalidInput(
                "HierarchyMatrix::from_upper requires n_bot >= 1".to_owned(),
            ));
        }
        let s = Mat::from_fn(n_up + n_bot, n_bot, |r, c| {
            if r < n_up {
                s_upper[(r, c)]
            } else if r - n_up == c {
                1.0
            } else {
                0.0
            }
        });
        Self::new(s)
    }

    /// Borrow the underlying summing matrix $S$.
    #[must_use]
    pub fn as_mat(&self) -> MatRef<'_, f64> {
        self.s.as_ref()
    }

    /// Total number of series $n_{\text{all}}$.
    #[must_use]
    pub fn n_all(&self) -> usize {
        self.s.nrows()
    }

    /// Number of bottom-level series $n_{\text{bot}}$.
    #[must_use]
    pub fn n_bottom(&self) -> usize {
        self.s.ncols()
    }

    /// Row index in `0..n_all()` corresponding to each bottom series `0..n_bottom()`.
    #[must_use]
    pub fn bottom_rows(&self) -> &[usize] {
        &self.bottom_rows
    }

    /// Index of the universal top (root) row where $S_{r, :} = \mathbf{1}^\top$, if present.
    #[must_use]
    pub const fn top_row(&self) -> Option<usize> {
        self.top_row
    }

    /// Maximum absolute coherence violation $\max_{i, h} |Y_{i, h} - (S Y_{\text{bot}})_{i, h}|$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `y.nrows() != self.n_all()`.
    pub fn coherence_error(&self, y: MatRef<'_, f64>) -> SoResult<f64> {
        if y.nrows() != self.n_all() {
            return Err(SoError::DimensionMismatch {
                context: "HierarchyMatrix::coherence_error rows".to_owned(),
                expected: self.n_all(),
                actual: y.nrows(),
            });
        }
        let h = y.ncols();
        let y_bot = Mat::from_fn(self.n_bottom(), h, |b, j| y[(self.bottom_rows[b], j)]);
        let recon = mat_mul(self.s.as_ref(), y_bot.as_ref())?;
        let mut max_err = 0.0_f64;
        for j in 0..h {
            for i in 0..self.n_all() {
                max_err = max_err.max((y[(i, j)] - recon[(i, j)]).abs());
            }
        }
        Ok(max_err)
    }

    /// Return `true` if `coherence_error(y) <= tol`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::coherence_error`].
    pub fn is_coherent(&self, y: MatRef<'_, f64>, tol: f64) -> SoResult<bool> {
        Ok(self.coherence_error(y)? <= tol)
    }

    /// If `self` represents a strict hierarchical tree, return `(root_row, children_by_node)`.
    fn extract_tree(&self) -> Option<(usize, Vec<Vec<usize>>)> {
        let root = self.top_row?;
        let n_all = self.n_all();
        let n_bot = self.n_bottom();

        let mut supports: Vec<Vec<bool>> = Vec::with_capacity(n_all);
        let mut sizes: Vec<usize> = Vec::with_capacity(n_all);
        for r in 0..n_all {
            let mut sup = vec![false; n_bot];
            let mut cnt = 0usize;
            for c in 0..n_bot {
                if self.s[(r, c)] == 1.0 {
                    sup[c] = true;
                    cnt += 1;
                }
            }
            supports.push(sup);
            sizes.push(cnt);
        }

        // Check no duplicate supports (except identical root would break strict tree).
        for i in 0..n_all {
            for j in (i + 1)..n_all {
                if supports[i] == supports[j] {
                    return None;
                }
            }
        }

        let mut children = vec![Vec::new(); n_all];
        for node in 0..n_all {
            if node == root {
                continue;
            }
            let mut best_parent: Option<usize> = None;
            let mut best_size = usize::MAX;
            for cand in 0..n_all {
                if sizes[cand] <= sizes[node] {
                    continue;
                }
                let is_superset = (0..n_bot).all(|c| !supports[node][c] || supports[cand][c]);
                if is_superset && sizes[cand] < best_size {
                    best_size = sizes[cand];
                    best_parent = Some(cand);
                }
            }
            let parent = best_parent?;
            children[parent].push(node);
        }

        // Verify every non-leaf parent's children form an exact disjoint partition of its support.
        for p in 0..n_all {
            if sizes[p] == 1 {
                if !children[p].is_empty() {
                    return None;
                }
                continue;
            }
            let mut covered = vec![0usize; n_bot];
            for &ch in &children[p] {
                for c in 0..n_bot {
                    if supports[ch][c] {
                        covered[c] += 1;
                    }
                }
            }
            for c in 0..n_bot {
                let expected = usize::from(supports[p][c]);
                if covered[c] != expected {
                    return None;
                }
            }
        }

        Some((root, children))
    }
}

/// Historical proportion rule for [`ReconcileMethod::TopDownProportions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopDownProportions {
    /// Average of Historical Proportions (AHP, Gross & Sohl 1990):
    /// $p_b = \frac{1}{T}\sum_t (y_{t, b} / y_{t, \text{top}})$, renormalized to sum to 1.
    AverageProportions,
    /// Proportions of Historical Averages (PHA):
    /// $p_b = (\sum_t y_{t, b}) / (\sum_t y_{t, \text{top}})$.
    ProportionAverages,
}

/// Covariance estimator for Minimum Trace (`MinTrace`, Wickramasuriya et al. 2019).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinTraceMethod {
    /// Ordinary Least Squares ($W_h = I$).
    Ols,
    /// Structural variance scaling ($W_h = \operatorname{diag}(S \mathbf{1})$).
    WlsStruct,
    /// Diagonal 1-step residual MSE variance scaling ($W_h = \operatorname{diag}(\hat{\sigma}_i^2)$).
    WlsVar,
    /// Exact zero-mean Schäfer–Strimmer (2005) optimal shrinkage covariance.
    Shrink,
}

/// Variant for Empirical Risk Minimization (`ERM`, Ben Taieb & Koo 2019).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "variant", rename_all = "snake_case")]
pub enum ErmVariant {
    /// Exact unregularized closed-form QR projection ($\lambda_{\text{reg}} = 0$).
    Closed,
    /// $L_1$-regularized toward zero ($P_0 = 0$) via FISTA.
    Reg {
        /// Non-negative $L_1$ penalty $\lambda_{\text{reg}} \ge 0$.
        lambda: f64,
    },
    /// $L_1$-regularized toward Bottom-Up ($P_0 = P_{\text{BU}}$) via FISTA.
    RegBu {
        /// Non-negative $L_1$ penalty $\lambda_{\text{reg}} \ge 0$.
        lambda: f64,
    },
}

/// Forecast reconciliation method for [`reconcile_forecasts`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum ReconcileMethod {
    /// Bottom-Up aggregation ($\tilde{Y} = S \hat{Y}_{\text{bot}}$).
    BottomUp,
    /// Top-Down disaggregation via historical proportions (`AHP` or `PHA`).
    TopDownProportions(TopDownProportions),
    /// Top-Down disaggregation via Athanasopoulos et al. (2009) forecast proportions.
    TopDownForecastProportions,
    /// Minimum Trace optimal GLS reconciliation.
    MinTrace(MinTraceMethod),
    /// Empirical Risk Minimization (`Closed`, `Reg`, `RegBu`).
    Erm(ErmVariant),
}

/// Output of [`reconcile_forecasts`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconcileResult {
    /// Coherent reconciled forecasts $\tilde{Y} \in \mathbb{R}^{n_{\text{all}} \times H}$.
    #[serde(with = "serde_mat")]
    pub reconciled: Mat<f64>,
    /// Reconciled bottom-level forecasts $\tilde{Y}_{\text{bot}} \in \mathbb{R}^{n_{\text{bot}} \times H}$.
    #[serde(with = "serde_mat")]
    pub bottom_forecasts: Mat<f64>,
    /// Linear mapping matrix $P \in \mathbb{R}^{n_{\text{bot}} \times n_{\text{all}}}$
    /// (`None` for horizon-dependent nonlinear `TopDownForecastProportions`).
    #[serde(default)]
    pub p_matrix: Option<Vec<Vec<f64>>>,
    /// Optimal Schäfer–Strimmer shrinkage intensity $\hat{\lambda}^* \in [0, 1]$
    /// (populated for [`MinTraceMethod::Shrink`]).
    pub shrinkage_lambda: Option<f64>,
    /// Reconciled 1-step covariance $S (S^\top W^{-1} S)^{-1} S^\top$ (populated for `MinTrace`).
    #[serde(default)]
    pub reconciled_cov: Option<Vec<Vec<f64>>>,
    /// Achieved coherence violation $\max_{i, h} |\tilde{Y}_{i, h} - (S \tilde{Y}_{\text{bot}})_{i, h}|$.
    pub coherence_error: f64,
}

fn mat_to_rows(m: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    (0..m.nrows())
        .map(|r| (0..m.ncols()).map(|c| m[(r, c)]).collect())
        .collect()
}

/// Factor SPD matrix `w` via equilibrated Cholesky (falling back to jittered Cholesky)
/// and solve $W X = B$.
fn solve_spd_mat(w: MatRef<'_, f64>, b: MatRef<'_, f64>, ctx: &str) -> SoResult<Mat<f64>> {
    if let Ok(chol) = EquilibratedCholesky::factor_strict(w, ctx) {
        return chol.solve_mat(b);
    }
    let chol = cholesky_with_jitter(w)?;
    chol.solve_mat(b)
}

/// Exact zero-mean Schäfer–Strimmer (2005) shrunk covariance matrix matching `hts::shrink.estim`
/// and `hierarchicalforecast` (`center = FALSE`).
fn schafer_strimmer_zero_mean(residuals: MatRef<'_, f64>) -> SoResult<(Mat<f64>, f64)> {
    let t_len = residuals.nrows();
    let n = residuals.ncols();
    if t_len < 2 {
        return Err(SoError::InsufficientObservations {
            context: "MinTrace::Shrink residuals".to_owned(),
            required: 2,
            actual: t_len,
        });
    }
    validate_finite_mat("residuals", residuals)?;

    let tf = t_len as f64;
    let ete = gram_xtx(residuals)?;
    let mut sigma_hat = Mat::from_fn(n, n, |i, j| ete[(i, j)] / tf);
    symmetrize(&mut sigma_hat)?;

    let mut diag = vec![0.0_f64; n];
    let mut max_d = 0.0_f64;
    for i in 0..n {
        let di = sigma_hat[(i, i)].max(0.0);
        diag[i] = di;
        max_d = max_d.max(di);
    }

    let x_scaled = Mat::from_fn(t_len, n, |t, i| {
        if diag[i] > 0.0 {
            residuals[(t, i)] / diag[i].sqrt()
        } else {
            0.0
        }
    });
    let x_sq = Mat::from_fn(t_len, n, |t, i| {
        let v = x_scaled[(t, i)];
        v * v
    });

    let c_mat = gram_xtx(x_scaled.as_ref())?;
    let c2_mat = gram_xtx(x_sq.as_ref())?;

    let mut num = NeumaierSum::new();
    let mut den = NeumaierSum::new();
    let denom_v = tf * ((t_len - 1) as f64);

    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let r_ij = c_mat[(i, j)] / tf;
            let v_ij = (c2_mat[(i, j)] - (c_mat[(i, j)] * c_mat[(i, j)]) / tf) / denom_v;
            num.add(v_ij);
            den.add(r_ij * r_ij);
        }
    }

    let den_val = den.sum();
    let lambda_star = if den_val <= 0.0 {
        1.0
    } else {
        (num.sum() / den_val).clamp(0.0, 1.0)
    };

    let diag_floor = 1e-12 * max_d.max(1.0);
    let mut w_shr = Mat::from_fn(n, n, |i, j| {
        if i == j {
            if diag[i] > 0.0 { diag[i] } else { diag_floor }
        } else {
            (1.0 - lambda_star) * sigma_hat[(i, j)]
        }
    });
    symmetrize(&mut w_shr)?;

    Ok((w_shr, lambda_star))
}

struct ErmSmoothObjective {
    g_s: Mat<f64>,
    g_y: Mat<f64>,
    c0: Mat<f64>,
    const_term: f64,
    inv_scale: f64,
    n_bot: usize,
    n_all: usize,
}

impl ErmSmoothObjective {
    fn eval_mat(&self, x: &[f64]) -> SoResult<(f64, Mat<f64>)> {
        let d_mat = Mat::from_fn(self.n_bot, self.n_all, |r, c| x[r * self.n_all + c]);
        let gs_d = mat_mul(self.g_s.as_ref(), d_mat.as_ref())?;
        let gs_d_gy = mat_mul(gs_d.as_ref(), self.g_y.as_ref())?;

        let mut quad = NeumaierSum::new();
        let mut lin = NeumaierSum::new();
        for r in 0..self.n_bot {
            for c in 0..self.n_all {
                let d_rc = d_mat[(r, c)];
                quad.add(d_rc * gs_d_gy[(r, c)]);
                lin.add(d_rc * self.c0[(r, c)]);
            }
        }
        let val = 0.5 * self.inv_scale * (self.const_term - 2.0 * lin.sum() + quad.sum()).max(0.0);
        let grad = Mat::from_fn(self.n_bot, self.n_all, |r, c| {
            self.inv_scale * (gs_d_gy[(r, c)] - self.c0[(r, c)])
        });
        Ok((val, grad))
    }
}

impl ScalarObjective for ErmSmoothObjective {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        Ok(self.eval_mat(x)?.0)
    }
}

impl DiffObjective for ErmSmoothObjective {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let (val, g_mat) = self.eval_mat(x)?;
        for r in 0..self.n_bot {
            for c in 0..self.n_all {
                grad[r * self.n_all + c] = g_mat[(r, c)];
            }
        }
        Ok(val)
    }
}

/// Reconcile base forecasts $\hat{Y} \in \mathbb{R}^{n_{\text{all}} \times H}$ to satisfy
/// exact hierarchical/grouped coherence $\tilde{Y} = S \tilde{Y}_{\text{bot}}$.
///
/// - `residuals`: optional $T \times n_{\text{all}}$ matrix of 1-step-ahead in-sample errors
///   $E = Y_{\text{in}} - \hat{Y}_{\text{in}}$ (required for `MinTrace(WlsVar | Shrink)`).
/// - `actuals`: optional $T \times n_{\text{all}}$ matrix of historical actuals $Y_{\text{in}}$
///   (required for `TopDownProportions` and `Erm`).
/// - `base_in_sample`: optional $T \times n_{\text{all}}$ matrix of in-sample base forecasts
///   $\hat{Y}_{\text{in}}$ (used by `Erm`; if omitted when `actuals` and `residuals` are both
///   provided, derived as $Y_{\text{in}} - E$).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`],
/// [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
pub fn reconcile_forecasts(
    hierarchy: &HierarchyMatrix,
    base_forecasts: MatRef<'_, f64>,
    method: ReconcileMethod,
    residuals: Option<MatRef<'_, f64>>,
    actuals: Option<MatRef<'_, f64>>,
    base_in_sample: Option<MatRef<'_, f64>>,
) -> SoResult<ReconcileResult> {
    let n_all = hierarchy.n_all();
    let n_bot = hierarchy.n_bottom();
    let h = base_forecasts.ncols();

    if base_forecasts.nrows() != n_all {
        return Err(SoError::DimensionMismatch {
            context: "reconcile_forecasts base_forecasts rows".to_owned(),
            expected: n_all,
            actual: base_forecasts.nrows(),
        });
    }
    if h == 0 {
        return Err(SoError::InsufficientObservations {
            context: "reconcile_forecasts horizon".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    validate_finite_mat("base_forecasts", base_forecasts)?;

    let s = hierarchy.as_mat();

    match method {
        ReconcileMethod::BottomUp => {
            let mut p_mat = Mat::<f64>::zeros(n_bot, n_all);
            for (b, &r) in hierarchy.bottom_rows().iter().enumerate() {
                p_mat[(b, r)] = 1.0;
            }
            let bottom = Mat::from_fn(n_bot, h, |b, j| {
                base_forecasts[(hierarchy.bottom_rows()[b], j)]
            });
            let reconciled = mat_mul(s, bottom.as_ref())?;
            let coherence_error = hierarchy.coherence_error(reconciled.as_ref())?;
            Ok(ReconcileResult {
                reconciled,
                bottom_forecasts: bottom,
                p_matrix: Some(mat_to_rows(p_mat.as_ref())),
                shrinkage_lambda: None,
                reconciled_cov: None,
                coherence_error,
            })
        }

        ReconcileMethod::TopDownProportions(prop_rule) => {
            let Some((root, _)) = hierarchy.extract_tree() else {
                return Err(SoError::InvalidInput(
                    "TopDownProportions requires a strict hierarchical tree with a universal root"
                        .to_owned(),
                ));
            };
            let y_in = actuals.ok_or_else(|| {
                SoError::InvalidInput(
                    "TopDownProportions requires historical `actuals` matrix (T x n_all)"
                        .to_owned(),
                )
            })?;
            if y_in.ncols() != n_all {
                return Err(SoError::DimensionMismatch {
                    context: "TopDownProportions actuals columns".to_owned(),
                    expected: n_all,
                    actual: y_in.ncols(),
                });
            }
            if y_in.nrows() == 0 {
                return Err(SoError::InsufficientObservations {
                    context: "TopDownProportions actuals".to_owned(),
                    required: 1,
                    actual: 0,
                });
            }
            validate_finite_mat("actuals", y_in)?;
            let t_len = y_in.nrows();

            let mut props = vec![0.0_f64; n_bot];
            match prop_rule {
                TopDownProportions::AverageProportions => {
                    let mut valid_t = 0usize;
                    for t in 0..t_len {
                        let y_top = y_in[(t, root)];
                        if y_top.abs() > 1e-15 {
                            valid_t += 1;
                            for (b, &r) in hierarchy.bottom_rows().iter().enumerate() {
                                props[b] += y_in[(t, r)] / y_top;
                            }
                        }
                    }
                    if valid_t == 0 {
                        return Err(SoError::InvalidInput(
                            "TopDownProportions::AverageProportions: all root historical actuals are zero"
                                .to_owned(),
                        ));
                    }
                    let sum_p = NeumaierSum::from_slice(&props).sum();
                    if sum_p.abs() <= 1e-15 {
                        return Err(SoError::InvalidInput(
                            "TopDownProportions::AverageProportions: proportions sum to zero"
                                .to_owned(),
                        ));
                    }
                    for p in &mut props {
                        *p /= sum_p;
                    }
                }
                TopDownProportions::ProportionAverages => {
                    let mut top_sum = NeumaierSum::new();
                    for t in 0..t_len {
                        top_sum.add(y_in[(t, root)]);
                    }
                    let denom = top_sum.sum();
                    if denom.abs() <= 1e-15 {
                        return Err(SoError::InvalidInput(
                            "TopDownProportions::ProportionAverages: sum of root actuals is zero"
                                .to_owned(),
                        ));
                    }
                    for (b, &r) in hierarchy.bottom_rows().iter().enumerate() {
                        let mut b_sum = NeumaierSum::new();
                        for t in 0..t_len {
                            b_sum.add(y_in[(t, r)]);
                        }
                        props[b] = b_sum.sum() / denom;
                    }
                }
            }

            let mut p_mat = Mat::<f64>::zeros(n_bot, n_all);
            for (b, &pb) in props.iter().enumerate() {
                p_mat[(b, root)] = pb;
            }
            let bottom = Mat::from_fn(n_bot, h, |b, j| props[b] * base_forecasts[(root, j)]);
            let reconciled = mat_mul(s, bottom.as_ref())?;
            let coherence_error = hierarchy.coherence_error(reconciled.as_ref())?;
            Ok(ReconcileResult {
                reconciled,
                bottom_forecasts: bottom,
                p_matrix: Some(mat_to_rows(p_mat.as_ref())),
                shrinkage_lambda: None,
                reconciled_cov: None,
                coherence_error,
            })
        }

        ReconcileMethod::TopDownForecastProportions => {
            let Some((root, children)) = hierarchy.extract_tree() else {
                return Err(SoError::InvalidInput(
                    "TopDownForecastProportions requires a strict hierarchical tree with a universal root"
                        .to_owned(),
                ));
            };
            let mut bottom = Mat::<f64>::zeros(n_bot, h);
            let mut node_prop = vec![0.0_f64; n_all];
            for j in 0..h {
                node_prop.fill(0.0);
                node_prop[root] = 1.0;
                let mut stack = vec![root];
                while let Some(parent) = stack.pop() {
                    let chs = &children[parent];
                    if chs.is_empty() {
                        continue;
                    }
                    let mut sib_sum = NeumaierSum::new();
                    for &c in chs {
                        sib_sum.add(base_forecasts[(c, j)]);
                    }
                    let denom = sib_sum.sum();
                    let eq_share = 1.0 / (chs.len() as f64);
                    for &c in chs {
                        let ratio = if denom.abs() > 1e-15 {
                            base_forecasts[(c, j)] / denom
                        } else {
                            eq_share
                        };
                        node_prop[c] = node_prop[parent] * ratio;
                        stack.push(c);
                    }
                }
                let root_fc = base_forecasts[(root, j)];
                for (b, &r) in hierarchy.bottom_rows().iter().enumerate() {
                    bottom[(b, j)] = node_prop[r] * root_fc;
                }
            }
            let reconciled = mat_mul(s, bottom.as_ref())?;
            let coherence_error = hierarchy.coherence_error(reconciled.as_ref())?;
            Ok(ReconcileResult {
                reconciled,
                bottom_forecasts: bottom,
                p_matrix: None,
                shrinkage_lambda: None,
                reconciled_cov: None,
                coherence_error,
            })
        }

        ReconcileMethod::MinTrace(mt_method) => {
            let (u_mat, z_mat, w_inv_full, shrinkage_lambda) = match mt_method {
                MinTraceMethod::Ols => {
                    let eye = Mat::from_fn(n_all, n_all, |i, j| if i == j { 1.0 } else { 0.0 });
                    (s.to_owned_mat(), base_forecasts.to_owned_mat(), eye, None)
                }
                MinTraceMethod::WlsStruct => {
                    let mut inv_w = vec![0.0_f64; n_all];
                    for i in 0..n_all {
                        let mut row_sum = 0.0_f64;
                        for c in 0..n_bot {
                            row_sum += s[(i, c)];
                        }
                        inv_w[i] = 1.0 / row_sum.max(1.0);
                    }
                    let u = Mat::from_fn(n_all, n_bot, |i, c| inv_w[i] * s[(i, c)]);
                    let z = Mat::from_fn(n_all, h, |i, j| inv_w[i] * base_forecasts[(i, j)]);
                    let w_inv =
                        Mat::from_fn(n_all, n_all, |i, j| if i == j { inv_w[i] } else { 0.0 });
                    (u, z, w_inv, None)
                }
                MinTraceMethod::WlsVar => {
                    let e_mat = residuals.ok_or_else(|| {
                        SoError::InvalidInput(
                            "MinTrace::WlsVar requires in-sample `residuals` (T x n_all)"
                                .to_owned(),
                        )
                    })?;
                    if e_mat.ncols() != n_all {
                        return Err(SoError::DimensionMismatch {
                            context: "MinTrace::WlsVar residuals columns".to_owned(),
                            expected: n_all,
                            actual: e_mat.ncols(),
                        });
                    }
                    if e_mat.nrows() == 0 {
                        return Err(SoError::InsufficientObservations {
                            context: "MinTrace::WlsVar residuals".to_owned(),
                            required: 1,
                            actual: 0,
                        });
                    }
                    validate_finite_mat("residuals", e_mat)?;
                    let t_len = e_mat.nrows();
                    let tf = t_len as f64;
                    let mut inv_w = vec![0.0_f64; n_all];
                    for i in 0..n_all {
                        let mut ss = NeumaierSum::new();
                        for t in 0..t_len {
                            let v = e_mat[(t, i)];
                            ss.add(v * v);
                        }
                        let mse = (ss.sum() / tf).max(1e-12);
                        inv_w[i] = 1.0 / mse;
                    }
                    let u = Mat::from_fn(n_all, n_bot, |i, c| inv_w[i] * s[(i, c)]);
                    let z = Mat::from_fn(n_all, h, |i, j| inv_w[i] * base_forecasts[(i, j)]);
                    let w_inv =
                        Mat::from_fn(n_all, n_all, |i, j| if i == j { inv_w[i] } else { 0.0 });
                    (u, z, w_inv, None)
                }
                MinTraceMethod::Shrink => {
                    let e_mat = residuals.ok_or_else(|| {
                        SoError::InvalidInput(
                            "MinTrace::Shrink requires in-sample `residuals` (T x n_all)"
                                .to_owned(),
                        )
                    })?;
                    if e_mat.ncols() != n_all {
                        return Err(SoError::DimensionMismatch {
                            context: "MinTrace::Shrink residuals columns".to_owned(),
                            expected: n_all,
                            actual: e_mat.ncols(),
                        });
                    }
                    let (w_shr, lam) = schafer_strimmer_zero_mean(e_mat)?;
                    let u = solve_spd_mat(w_shr.as_ref(), s, "MinTrace::Shrink W^-1 S")?;
                    let z =
                        solve_spd_mat(w_shr.as_ref(), base_forecasts, "MinTrace::Shrink W^-1 Y")?;
                    let eye = Mat::from_fn(n_all, n_all, |i, j| if i == j { 1.0 } else { 0.0 });
                    let w_inv =
                        solve_spd_mat(w_shr.as_ref(), eye.as_ref(), "MinTrace::Shrink W^-1")?;
                    (u, z, w_inv, Some(lam))
                }
            };

            let s_t = Mat::from_fn(n_bot, n_all, |r, c| s[(c, r)]);
            let mut m_mat = mat_mul(s_t.as_ref(), u_mat.as_ref())?;
            symmetrize(&mut m_mat)?;

            let rhs_b = mat_mul(s_t.as_ref(), z_mat.as_ref())?;
            let bottom = solve_spd_mat(m_mat.as_ref(), rhs_b.as_ref(), "MinTrace S' W^-1 S")?;
            let reconciled = mat_mul(s, bottom.as_ref())?;

            let st_winv = mat_mul(s_t.as_ref(), w_inv_full.as_ref())?;
            let p_mat = solve_spd_mat(m_mat.as_ref(), st_winv.as_ref(), "MinTrace P")?;

            let eye_bot = Mat::from_fn(n_bot, n_bot, |i, j| if i == j { 1.0 } else { 0.0 });
            let m_inv = solve_spd_mat(m_mat.as_ref(), eye_bot.as_ref(), "MinTrace M^-1")?;
            let s_minv = mat_mul(s, m_inv.as_ref())?;
            let mut rec_cov = mat_mul_t(s_minv.as_ref(), s)?;
            symmetrize(&mut rec_cov)?;

            let coherence_error = hierarchy.coherence_error(reconciled.as_ref())?;
            Ok(ReconcileResult {
                reconciled,
                bottom_forecasts: bottom,
                p_matrix: Some(mat_to_rows(p_mat.as_ref())),
                shrinkage_lambda,
                reconciled_cov: Some(mat_to_rows(rec_cov.as_ref())),
                coherence_error,
            })
        }

        ReconcileMethod::Erm(variant) => {
            let y_in = actuals.ok_or_else(|| {
                SoError::InvalidInput("ERM requires `actuals` matrix (T x n_all)".to_owned())
            })?;
            if y_in.ncols() != n_all {
                return Err(SoError::DimensionMismatch {
                    context: "ERM actuals columns".to_owned(),
                    expected: n_all,
                    actual: y_in.ncols(),
                });
            }
            let t_len = y_in.nrows();
            if t_len == 0 {
                return Err(SoError::InsufficientObservations {
                    context: "ERM actuals".to_owned(),
                    required: 1,
                    actual: 0,
                });
            }
            validate_finite_mat("actuals", y_in)?;

            let y_hat_owned: Mat<f64>;
            let y_hat_in: MatRef<'_, f64> = if let Some(b_in) = base_in_sample {
                if b_in.nrows() != t_len || b_in.ncols() != n_all {
                    return Err(SoError::DimensionMismatch {
                        context: "ERM base_in_sample".to_owned(),
                        expected: t_len * n_all,
                        actual: b_in.nrows() * b_in.ncols(),
                    });
                }
                validate_finite_mat("base_in_sample", b_in)?;
                b_in
            } else if let Some(e_mat) = residuals {
                if e_mat.nrows() != t_len || e_mat.ncols() != n_all {
                    return Err(SoError::DimensionMismatch {
                        context: "ERM residuals".to_owned(),
                        expected: t_len * n_all,
                        actual: e_mat.nrows() * e_mat.ncols(),
                    });
                }
                validate_finite_mat("residuals", e_mat)?;
                y_hat_owned = Mat::from_fn(t_len, n_all, |t, i| y_in[(t, i)] - e_mat[(t, i)]);
                y_hat_owned.as_ref()
            } else {
                return Err(SoError::InvalidInput(
                    "ERM requires `base_in_sample` (or `residuals` alongside `actuals`)".to_owned(),
                ));
            };

            let p_mat = match variant {
                ErmVariant::Closed => {
                    let mut g_s = gram_xtx(s)?;
                    symmetrize(&mut g_s)?;
                    let s_t = Mat::from_fn(n_bot, n_all, |r, c| s[(c, r)]);
                    let pinv_s = solve_spd_mat(g_s.as_ref(), s_t.as_ref(), "ERM (S'S)^-1 S'")?;
                    // Target Y_in * pinv_s^T (T x n_bot)
                    let target = mat_mul_t(y_in, pinv_s.as_ref())?;
                    let qr = ColPivQrSolver::factor_equilibrated(y_hat_in)?;
                    let z_sol = qr.solve_ls_mat(target.as_ref())?;
                    Mat::from_fn(n_bot, n_all, |r, c| z_sol[(c, r)])
                }
                ErmVariant::Reg { lambda } | ErmVariant::RegBu { lambda } => {
                    if !lambda.is_finite() || lambda < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "ERM lambda must be finite and >= 0, got {lambda}"
                        )));
                    }
                    let mut p0 = Mat::<f64>::zeros(n_bot, n_all);
                    if matches!(variant, ErmVariant::RegBu { .. }) {
                        for (b, &r) in hierarchy.bottom_rows().iter().enumerate() {
                            p0[(b, r)] = 1.0;
                        }
                    }

                    // Residualize R0 = Y_in - Y_hat_in * P0^T * S^T
                    let sp0 = mat_mul(s, p0.as_ref())?;
                    let pred0 = mat_mul_t(y_hat_in, sp0.as_ref())?;
                    let r0 = Mat::from_fn(t_len, n_all, |t, i| y_in[(t, i)] - pred0[(t, i)]);

                    let mut g_s = gram_xtx(s)?;
                    symmetrize(&mut g_s)?;
                    let mut g_y = gram_xtx(y_hat_in)?;
                    symmetrize(&mut g_y)?;

                    let r0_t = Mat::from_fn(n_all, t_len, |i, t| r0[(t, i)]);
                    let r0t_yhat = mat_mul(r0_t.as_ref(), y_hat_in)?;
                    let s_t = Mat::from_fn(n_bot, n_all, |r, c| s[(c, r)]);
                    let c0 = mat_mul(s_t.as_ref(), r0t_yhat.as_ref())?;

                    let r0_frob = frobenius_norm(r0.as_ref())?;
                    let inv_scale = 1.0 / ((t_len * n_all) as f64);

                    let eig_s = SymEigSolver::eigenvalues_only(g_s.as_ref())?;
                    let eig_y = SymEigSolver::eigenvalues_only(g_y.as_ref())?;
                    let max_s = eig_s.last().copied().unwrap_or(1.0).max(1e-12);
                    let max_y = eig_y.last().copied().unwrap_or(1.0).max(1e-12);
                    let lip = (max_s * max_y * inv_scale).max(1e-8);

                    let obj = ErmSmoothObjective {
                        g_s,
                        g_y,
                        c0,
                        const_term: r0_frob * r0_frob,
                        inv_scale,
                        n_bot,
                        n_all,
                    };
                    let fista_cfg = FistaConfig {
                        optim: OptimConfig {
                            max_iter: 500,
                            grad_tol: 1e-8,
                            f_tol: 1e-11,
                            x_tol: 1e-9,
                        },
                        initial_lipschitz: lip,
                        backtrack_factor: 2.0,
                        adaptive_restart: true,
                    };
                    let x0 = vec![0.0_f64; n_bot * n_all];
                    let res = minimize_fista(
                        &obj,
                        |v, step, out| {
                            let thresh = step * lambda;
                            for (o, &vi) in out.iter_mut().zip(v.iter()) {
                                *o = if vi > thresh {
                                    vi - thresh
                                } else if vi < -thresh {
                                    vi + thresh
                                } else {
                                    0.0
                                };
                            }
                            Ok(())
                        },
                        &x0,
                        &fista_cfg,
                    )?;
                    Mat::from_fn(n_bot, n_all, |r, c| p0[(r, c)] + res.x[r * n_all + c])
                }
            };

            let bottom = mat_mul(p_mat.as_ref(), base_forecasts)?;
            let reconciled = mat_mul(s, bottom.as_ref())?;
            let coherence_error = hierarchy.coherence_error(reconciled.as_ref())?;
            Ok(ReconcileResult {
                reconciled,
                bottom_forecasts: bottom,
                p_matrix: Some(mat_to_rows(p_mat.as_ref())),
                shrinkage_lambda: None,
                reconciled_cov: None,
                coherence_error,
            })
        }
    }
}

/// Output of [`reconcile_permbu`] (Taieb, Taylor & Hyndman 2017 coherent probabilistic trajectories).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermbuResult {
    /// Coherent joint sample trajectories per horizon $h \in 0..H$, each of shape $n_{\text{all}} \times M$.
    #[serde(with = "serde_vec_mat")]
    pub samples: Vec<Mat<f64>>,
    /// Coherent predictive mean matrix ($n_{\text{all}} \times H$).
    #[serde(with = "serde_mat")]
    pub mean: Mat<f64>,
    /// Maximum coherence violation across all horizons and Monte Carlo draws.
    pub coherence_error: f64,
}

/// Strict tie-broken rank permutation $\pi \in S_M$ for column `col` of `mat`:
/// `pi[m]` is the 0-based rank of row `m` among `0..M`.
fn strict_rank_permutation(mat: MatRef<'_, f64>, col: usize) -> Vec<usize> {
    let m = mat.nrows();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        mat[(a, col)]
            .total_cmp(&mat[(b, col)])
            .then_with(|| a.cmp(&b))
    });
    let mut rank = vec![0usize; m];
    for (pos, &row_idx) in order.iter().enumerate() {
        rank[row_idx] = pos;
    }
    rank
}

/// Coherent probabilistic forecast reconciliation via `PERMBU` (Taieb, Taylor & Hyndman 2017).
///
/// `marginal_samples` is a slice of length $H$ where each matrix has shape $n_{\text{all}} \times M$
/// holding $M$ marginal predictive draws (or quantiles) for each series at horizon $h$.
/// `residuals` has shape $T \times n_{\text{all}}$ and supplies the empirical rank copula.
///
/// Uses strict index-tie-broken rank bijections $\pi_c \in S_M$ to preserve bottom marginal
/// distributions exactly even under residual ties, and propagates exact hierarchical bottom-up
/// rank permutations for strict trees (falling back to bottom-level rank-copula aggregation
/// $S \tilde{Y}_{\text{bot}}$ for general grouped hierarchies).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`].
pub fn reconcile_permbu(
    hierarchy: &HierarchyMatrix,
    marginal_samples: &[MatRef<'_, f64>],
    residuals: MatRef<'_, f64>,
    seed: Option<u64>,
) -> SoResult<PermbuResult> {
    let n_all = hierarchy.n_all();
    let n_bot = hierarchy.n_bottom();
    let h = marginal_samples.len();

    if h == 0 {
        return Err(SoError::InsufficientObservations {
            context: "reconcile_permbu horizons".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if residuals.nrows() == 0 {
        return Err(SoError::InsufficientObservations {
            context: "reconcile_permbu residuals".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if residuals.ncols() != n_all {
        return Err(SoError::DimensionMismatch {
            context: "reconcile_permbu residuals columns".to_owned(),
            expected: n_all,
            actual: residuals.ncols(),
        });
    }
    validate_finite_mat("residuals", residuals)?;

    let m = marginal_samples[0].ncols();
    if m == 0 {
        return Err(SoError::InsufficientObservations {
            context: "reconcile_permbu draws M".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    for (idx, &mat) in marginal_samples.iter().enumerate() {
        if mat.nrows() != n_all || mat.ncols() != m {
            return Err(SoError::DimensionMismatch {
                context: format!("reconcile_permbu marginal_samples[{idx}]"),
                expected: n_all * m,
                actual: mat.nrows() * mat.ncols(),
            });
        }
        validate_finite_mat("marginal_samples", mat)?;
    }

    // Build M x n_all residual sample matrix E*.
    let t_len = residuals.nrows();
    let row_indices: Vec<usize> = if m == t_len {
        (0..m).collect()
    } else if let Some(s_val) = seed {
        let mut rng = SoRng::seed(s_val);
        let mut idxs = Vec::with_capacity(m);
        for _ in 0..m {
            idxs.push(rng.gen_range_usize(t_len)?);
        }
        idxs
    } else {
        (0..m)
            .map(|k| {
                (((k as f64 + 0.5) * (t_len as f64) / (m as f64)).floor() as usize).min(t_len - 1)
            })
            .collect()
    };
    let e_star = Mat::from_fn(m, n_all, |k, c| residuals[(row_indices[k], c)]);

    // Strict rank permutation pi_c in S_M for every series c in 0..n_all.
    let perms: Vec<Vec<usize>> = (0..n_all)
        .map(|c| strict_rank_permutation(e_star.as_ref(), c))
        .collect();

    let tree_opt = hierarchy.extract_tree();
    let s_mat = hierarchy.as_mat();

    let mut samples = Vec::with_capacity(h);
    let mut mean = Mat::<f64>::zeros(n_all, h);
    let mut max_coh_err = 0.0_f64;

    for (h_idx, &marg) in marginal_samples.iter().enumerate() {
        // Sort bottom marginal samples ascending.
        let mut q_bot: Vec<Vec<f64>> = Vec::with_capacity(n_bot);
        for &r in hierarchy.bottom_rows() {
            let mut row: Vec<f64> = (0..m).map(|k| marg[(r, k)]).collect();
            row.sort_unstable_by(f64::total_cmp);
            q_bot.push(row);
        }

        let y_bot = if let Some((_root, ref children)) = tree_opt {
            // Exact bottom-up tree PERMBU preserving both hierarchical copula & S-coherence.
            // Maintain each node's current joint draws for its descendant bottom series.
            let mut row_to_bot: Vec<Option<usize>> = vec![None; n_all];
            for (b, &r) in hierarchy.bottom_rows().iter().enumerate() {
                row_to_bot[r] = Some(b);
            }

            // Order nodes bottom-up by ascending support size.
            let mut sizes: Vec<(usize, usize)> = (0..n_all)
                .map(|r| {
                    let sz = (0..n_bot).filter(|&c| s_mat[(r, c)] == 1.0).count();
                    (sz, r)
                })
                .collect();
            sizes.sort_by_key(|&(sz, r)| (sz, r));

            // For each node u: sorted aggregate vector q_node[u] and associated bottom-member draws
            // aligned with q_node[u] (i.e. bottom_members[u] = Vec<(bot_idx, Vec<f64>)>).
            let mut q_node: Vec<Vec<f64>> = vec![Vec::new(); n_all];
            let mut members: Vec<Vec<(usize, Vec<f64>)>> = vec![Vec::new(); n_all];

            for &(_sz, node) in &sizes {
                if let Some(b) = row_to_bot[node] {
                    q_node[node] = q_bot[b].clone();
                    members[node] = vec![(b, q_bot[b].clone())];
                } else {
                    let chs = &children[node];
                    let mut sum_draws = vec![0.0_f64; m];
                    let mut combined_members: Vec<(usize, Vec<f64>)> = Vec::new();
                    for &c in chs {
                        let pi_c = &perms[c];
                        for k in 0..m {
                            sum_draws[k] += q_node[c][pi_c[k]];
                        }
                        for (b_idx, b_vals) in &members[c] {
                            let permuted: Vec<f64> = (0..m).map(|k| b_vals[pi_c[k]]).collect();
                            combined_members.push((*b_idx, permuted));
                        }
                    }
                    // Sort parent draws ascending and apply the identical sort order to descendant bottom draws.
                    let mut order: Vec<usize> = (0..m).collect();
                    order.sort_by(|&a, &b| {
                        sum_draws[a]
                            .total_cmp(&sum_draws[b])
                            .then_with(|| a.cmp(&b))
                    });
                    let sorted_sum: Vec<f64> = order.iter().map(|&idx| sum_draws[idx]).collect();
                    let sorted_members: Vec<(usize, Vec<f64>)> = combined_members
                        .into_iter()
                        .map(|(b_idx, vals)| {
                            let reordered: Vec<f64> = order.iter().map(|&idx| vals[idx]).collect();
                            (b_idx, reordered)
                        })
                        .collect();
                    q_node[node] = sorted_sum;
                    members[node] = sorted_members;
                }
            }

            let root_node = sizes
                .last()
                .map(|&(_, r)| r)
                .ok_or_else(|| SoError::InvalidInput("empty hierarchy".to_owned()))?;
            let mut yb = Mat::<f64>::zeros(n_bot, m);
            for (b_idx, vals) in &members[root_node] {
                for (k, &v) in vals.iter().enumerate() {
                    yb[(*b_idx, k)] = v;
                }
            }
            yb
        } else {
            // General non-tree grouped hierarchy: apply bottom-level rank permutations directly.
            Mat::from_fn(n_bot, m, |b, k| {
                let r = hierarchy.bottom_rows()[b];
                q_bot[b][perms[r][k]]
            })
        };

        let y_all = mat_mul(s_mat, y_bot.as_ref())?;
        let coh = hierarchy.coherence_error(y_all.as_ref())?;
        max_coh_err = max_coh_err.max(coh);

        for i in 0..n_all {
            let mut acc = NeumaierSum::new();
            for k in 0..m {
                acc.add(y_all[(i, k)]);
            }
            mean[(i, h_idx)] = acc.sum() / (m as f64);
        }
        samples.push(y_all);
    }

    Ok(PermbuResult {
        samples,
        mean,
        coherence_error: max_coh_err,
    })
}
