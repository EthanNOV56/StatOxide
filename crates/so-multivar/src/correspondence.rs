//! Simple Correspondence Analysis (**CA**) and Multiple Correspondence Analysis (**MCA**)
//! with exact R `FactoMineR` / Greenacre parity.
//!
//! - [`CorrespondenceAnalysis::fit_ca`]: Two-way contingency table SVD on standardized
//!   Pearson residuals $S = D_r^{-1/2}(P - r c^\top) D_c^{-1/2}$, returning principal and
//!   standard coordinates, row/column masses, squared cosines (`cos2`), contributions,
//!   Pearson $\chi^2$ inertia test, and supplementary row/column projection.
//! - [`CorrespondenceAnalysis::fit_mca`] & [`CorrespondenceAnalysis::fit_mca_categories`]:
//!   Multi-way categorical analysis supporting both [`McaMethod::Indicator`] and
//!   [`McaMethod::Burt`] parameterizations, exact Benzécri (1979) and Greenacre (1993)
//!   adjusted inertias, and an $O(N Q^2 + J^3)$ Burt eigendecomposition roofline fast path
//!   when $N > 2 J$.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{Mat, MatRef, SvdSolver, SymEigSolver, validate_finite_mat};
use so_special::NeumaierSum;

use crate::utils::{deterministic_sign_flip, serde_mat, validate_data_mat};

// =============================================================================
// Public Types
// =============================================================================

/// Parameterization for Multiple Correspondence Analysis ([`CorrespondenceAnalysis::fit_mca`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum McaMethod {
    /// Indicator-matrix MCA: eigenvalues $\lambda_k = \sigma_k^2$, category principal
    /// coordinates $G = \Gamma \Sigma$ (`FactoMineR::MCA` default).
    #[default]
    Indicator,
    /// Burt-matrix MCA: eigenvalues $\lambda_k^2 = \sigma_k^4$, category principal
    /// coordinates $G^{\text{Burt}} = \Gamma \Sigma^2$.
    Burt,
}

/// Fitted Simple Correspondence Analysis result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaFit {
    /// Number of table rows $I$.
    pub n_rows: usize,
    /// Number of table columns $J$.
    pub n_cols: usize,
    /// Number of retained dimensions $K \le \min(I - 1, J - 1)$.
    pub n_components: usize,
    /// Grand total $n = \sum_{i,j} N_{ij}$.
    pub total_count: f64,
    /// Row marginal masses $r_i = \sum_j P_{ij}$.
    pub row_masses: Vec<f64>,
    /// Column marginal masses $c_j = \sum_i P_{ij}$.
    pub col_masses: Vec<f64>,
    /// Singular values $\sigma_k$ ($k = 1 \dots K$).
    pub singular_values: Vec<f64>,
    /// Principal inertias (eigenvalues) $\lambda_k = \sigma_k^2$.
    pub eigenvalues: Vec<f64>,
    /// Proportion of total inertia explained by each axis $\lambda_k / \mathcal{I}_{\text{tot}}$.
    pub explained_inertia_ratio: Vec<f64>,
    /// Total inertia $\mathcal{I}_{\text{tot}} = \|S\|_F^2 = \chi^2 / n$.
    pub total_inertia: f64,
    /// Pearson independence $\chi^2 = n \mathcal{I}_{\text{tot}}$.
    pub chi2_stat: f64,
    /// Degrees of freedom $(I - 1)(J - 1)$.
    pub chi2_df: usize,
    /// Upper-tail $\chi^2$ independence test $p$-value.
    pub chi2_p_value: f64,
    /// Row standard coordinates $\Phi = D_r^{-1/2} U$ ($I \times K$).
    #[serde(with = "serde_mat")]
    pub row_standard_coords: Mat<f64>,
    /// Column standard coordinates $\Gamma = D_c^{-1/2} V$ ($J \times K$).
    #[serde(with = "serde_mat")]
    pub col_standard_coords: Mat<f64>,
    /// Row principal coordinates $F = \Phi \Sigma$ ($I \times K$).
    #[serde(with = "serde_mat")]
    pub row_principal_coords: Mat<f64>,
    /// Column principal coordinates $G = \Gamma \Sigma$ ($J \times K$).
    #[serde(with = "serde_mat")]
    pub col_principal_coords: Mat<f64>,
    /// Row squared cosines $\operatorname{cos2}^{\text{row}}_{ik} = F_{ik}^2 / d_{r,i}^2$ ($I \times K$).
    #[serde(with = "serde_mat")]
    pub row_cos2: Mat<f64>,
    /// Column squared cosines $\operatorname{cos2}^{\text{col}}_{jk} = G_{jk}^2 / d_{c,j}^2$ ($J \times K$).
    #[serde(with = "serde_mat")]
    pub col_cos2: Mat<f64>,
    /// Row axis contributions $\operatorname{contrib}^{\text{row}}_{ik} = U_{ik}^2$ ($I \times K$).
    #[serde(with = "serde_mat")]
    pub row_contrib: Mat<f64>,
    /// Column axis contributions $\operatorname{contrib}^{\text{col}}_{jk} = V_{jk}^2$ ($J \times K$).
    #[serde(with = "serde_mat")]
    pub col_contrib: Mat<f64>,
}

impl CaFit {
    /// Project supplementary row profiles ($N_{\text{sup}} \times J$) into the fitted row
    /// principal coordinate space via $f_{\text{sup}}^\top = p_{\text{sup}}^\top \Gamma$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `rows` has wrong column count, negative/non-finite entries,
    /// or any zero-sum row.
    pub fn project_supplementary_rows(&self, rows: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("CaFit::project_supplementary_rows", rows)?;
        if rows.ncols() != self.n_cols {
            return Err(SoError::DimensionMismatch {
                context: "CaFit::project_supplementary_rows column count".to_owned(),
                expected: self.n_cols,
                actual: rows.ncols(),
            });
        }
        let n_sup = rows.nrows();
        let mut out = Mat::<f64>::zeros(n_sup, self.n_components);
        for i in 0..n_sup {
            let mut s = NeumaierSum::new();
            for j in 0..self.n_cols {
                let v = rows[(i, j)];
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "CaFit::project_supplementary_rows: negative entry {v} at ({i}, {j})"
                    )));
                }
                s.add(v);
            }
            let r_sum = s.sum();
            if r_sum <= 0.0 || !r_sum.is_finite() {
                return Err(SoError::InvalidInput(format!(
                    "CaFit::project_supplementary_rows: row {i} has non-positive sum"
                )));
            }
            let inv_sum = 1.0 / r_sum;
            for k in 0..self.n_components {
                let mut acc = NeumaierSum::new();
                for j in 0..self.n_cols {
                    acc.add(rows[(i, j)] * inv_sum * self.col_standard_coords[(j, k)]);
                }
                out[(i, k)] = acc.sum();
            }
        }
        Ok(out)
    }

    /// Project supplementary column profiles ($I \times M_{\text{sup}}$) into the fitted column
    /// principal coordinate space via $g_{\text{sup}}^\top = q_{\text{sup}}^\top \Phi$,
    /// returning an $M_{\text{sup}} \times K$ coordinate matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `cols` has wrong row count, negative/non-finite entries,
    /// or any zero-sum column.
    pub fn project_supplementary_cols(&self, cols: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("CaFit::project_supplementary_cols", cols)?;
        if cols.nrows() != self.n_rows {
            return Err(SoError::DimensionMismatch {
                context: "CaFit::project_supplementary_cols row count".to_owned(),
                expected: self.n_rows,
                actual: cols.nrows(),
            });
        }
        let m_sup = cols.ncols();
        let mut out = Mat::<f64>::zeros(m_sup, self.n_components);
        for j in 0..m_sup {
            let mut s = NeumaierSum::new();
            for i in 0..self.n_rows {
                let v = cols[(i, j)];
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "CaFit::project_supplementary_cols: negative entry {v} at ({i}, {j})"
                    )));
                }
                s.add(v);
            }
            let c_sum = s.sum();
            if c_sum <= 0.0 || !c_sum.is_finite() {
                return Err(SoError::InvalidInput(format!(
                    "CaFit::project_supplementary_cols: column {j} has non-positive sum"
                )));
            }
            let inv_sum = 1.0 / c_sum;
            for k in 0..self.n_components {
                let mut acc = NeumaierSum::new();
                for i in 0..self.n_rows {
                    acc.add(cols[(i, j)] * inv_sum * self.row_standard_coords[(i, k)]);
                }
                out[(j, k)] = acc.sum();
            }
        }
        Ok(out)
    }
}

/// Fitted Multiple Correspondence Analysis result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McaFit {
    /// MCA parameterization (`Indicator` or `Burt`).
    pub method: McaMethod,
    /// Number of observations $N$.
    pub n_obs: usize,
    /// Number of categorical variables $Q \ge 2$.
    pub n_vars: usize,
    /// Number of levels $J_q$ per categorical variable $q$.
    pub n_categories_per_var: Vec<usize>,
    /// Total indicator levels $J = \sum_q J_q$.
    pub total_categories: usize,
    /// Number of retained dimensions $K \le \min(N - 1, J - Q)$.
    pub n_components: usize,
    /// Indicator standardized residual singular values $\sigma_k$ ($k = 1 \dots K$).
    pub singular_values: Vec<f64>,
    /// Principal inertias according to `method` ($\lambda_k$ for `Indicator`, $\lambda_k^2$ for `Burt`).
    pub eigenvalues: Vec<f64>,
    /// All $K_{\max} = \min(N - 1, J - Q)$ indicator eigenvalues $\lambda_k$.
    pub indicator_eigenvalues: Vec<f64>,
    /// Total inertia under `method`.
    pub total_inertia: f64,
    /// Proportion of total inertia explained by each retained axis.
    pub explained_inertia_ratio: Vec<f64>,
    /// Benzécri (1979) adjusted eigenvalues $\lambda_k^{\text{adj}}$ for retained axes.
    pub benzecri_eigenvalues: Vec<f64>,
    /// Benzécri adjusted inertia percentages $p_k^{\text{Benzécri}} = \lambda_k^{\text{adj}} / \sum_{\lambda_l > 1/Q}\lambda_l^{\text{adj}}$.
    pub benzecri_inertia_ratio: Vec<f64>,
    /// Greenacre (1993) adjusted total inertia $\mathcal{I}_{\text{Greenacre}}$.
    pub greenacre_total_inertia: f64,
    /// Greenacre adjusted inertia percentages $p_k^{\text{Greenacre}} = \lambda_k^{\text{adj}} / \mathcal{I}_{\text{Greenacre}}$.
    pub greenacre_inertia_ratio: Vec<f64>,
    /// Row masses $r_i = 1 / N$.
    pub row_masses: Vec<f64>,
    /// Category column masses $c_j = n_j / (N Q)$.
    pub col_masses: Vec<f64>,
    /// Individual (row) principal coordinates $F$ ($N \times K$).
    #[serde(with = "serde_mat")]
    pub row_principal_coords: Mat<f64>,
    /// Individual (row) standard coordinates $\Phi$ ($N \times K$).
    #[serde(with = "serde_mat")]
    pub row_standard_coords: Mat<f64>,
    /// Category (column) principal coordinates ($J \times K$: $\Gamma \Sigma$ for `Indicator`,
    /// $\Gamma \Sigma^2$ for `Burt`).
    #[serde(with = "serde_mat")]
    pub col_principal_coords: Mat<f64>,
    /// Category (column) standard coordinates $\Gamma = D_c^{-1/2} V$ ($J \times K$).
    #[serde(with = "serde_mat")]
    pub col_standard_coords: Mat<f64>,
    /// Individual squared cosines ($N \times K$).
    #[serde(with = "serde_mat")]
    pub row_cos2: Mat<f64>,
    /// Category squared cosines ($J \times K$).
    #[serde(with = "serde_mat")]
    pub col_cos2: Mat<f64>,
    /// Individual contributions $U_{ik}^2$ ($N \times K$).
    #[serde(with = "serde_mat")]
    pub row_contrib: Mat<f64>,
    /// Category contributions $V_{jk}^2$ ($J \times K$).
    #[serde(with = "serde_mat")]
    pub col_contrib: Mat<f64>,
    /// Burt contingency matrix $B = Z^\top Z \in \mathbb{R}^{J \times J}$.
    #[serde(with = "serde_mat")]
    pub burt_matrix: Mat<f64>,
}

/// Entry-point estimator for Simple & Multiple Correspondence Analysis.
#[derive(Debug, Clone, Copy, Default)]
pub struct CorrespondenceAnalysis;

impl CorrespondenceAnalysis {
    /// Fit Simple Correspondence Analysis (CA) on a non-negative two-way contingency table
    /// `table` ($I \times J$, $I \ge 2, J \ge 2$) with strictly positive row and column sums.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `table` has invalid shape, negative/non-finite entries, zero
    /// marginal sums, or `n_components` outside `1..=min(I - 1, J - 1)`.
    pub fn fit_ca(table: MatRef<'_, f64>, n_components: Option<usize>) -> SoResult<CaFit> {
        validate_data_mat("correspondence::fit_ca", table, 2, 2)?;
        let n_rows = table.nrows();
        let n_cols = table.ncols();
        let max_k = (n_rows - 1).min(n_cols - 1);
        let k = match n_components {
            Some(0) => {
                return Err(SoError::InvalidInput(
                    "correspondence::fit_ca: n_components must be >= 1".to_owned(),
                ));
            }
            Some(req) if req > max_k => {
                return Err(SoError::InvalidInput(format!(
                    "correspondence::fit_ca: n_components ({req}) exceeds max rank min(I-1, J-1) = {max_k}"
                )));
            }
            Some(req) => req,
            None => max_k,
        };

        let mut row_sums = vec![0.0_f64; n_rows];
        let mut col_sums = vec![0.0_f64; n_cols];
        let mut grand = NeumaierSum::new();
        for i in 0..n_rows {
            for j in 0..n_cols {
                let v = table[(i, j)];
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "correspondence::fit_ca: negative count {v} at ({i}, {j})"
                    )));
                }
                row_sums[i] += v;
                col_sums[j] += v;
                grand.add(v);
            }
        }
        let total_count = grand.sum();
        if total_count <= 0.0 || !total_count.is_finite() {
            return Err(SoError::InvalidInput(
                "correspondence::fit_ca: contingency table total must be > 0".to_owned(),
            ));
        }
        for (i, &rs) in row_sums.iter().enumerate() {
            if rs <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "correspondence::fit_ca: row {i} has zero marginal total"
                )));
            }
        }
        for (j, &cs) in col_sums.iter().enumerate() {
            if cs <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "correspondence::fit_ca: column {j} has zero marginal total"
                )));
            }
        }

        let row_masses: Vec<f64> = row_sums.iter().map(|&v| v / total_count).collect();
        let col_masses: Vec<f64> = col_sums.iter().map(|&v| v / total_count).collect();
        let inv_sqrt_r: Vec<f64> = row_masses.iter().map(|&r| 1.0 / r.sqrt()).collect();
        let inv_sqrt_c: Vec<f64> = col_masses.iter().map(|&c| 1.0 / c.sqrt()).collect();

        // Standardized residual matrix S = D_r^{-1/2} (P - r c^T) D_c^{-1/2}.
        let mut s_mat = Mat::<f64>::zeros(n_rows, n_cols);
        let mut total_inertia_acc = NeumaierSum::new();
        let mut d_r2 = vec![0.0_f64; n_rows];
        let mut d_c2 = vec![0.0_f64; n_cols];

        for i in 0..n_rows {
            let ri = row_masses[i];
            let isr = inv_sqrt_r[i];
            for j in 0..n_cols {
                let p_ij = table[(i, j)] / total_count;
                let sij = (p_ij - ri * col_masses[j]) * isr * inv_sqrt_c[j];
                s_mat[(i, j)] = sij;
                let sq = sij * sij;
                total_inertia_acc.add(sq);
                d_r2[i] += sq;
                d_c2[j] += sq;
            }
        }
        for (i, slot) in d_r2.iter_mut().enumerate() {
            *slot /= row_masses[i];
        }
        for (j, slot) in d_c2.iter_mut().enumerate() {
            *slot /= col_masses[j];
        }
        let total_inertia = total_inertia_acc.sum().max(0.0);

        let svd = SvdSolver::factor_thin(s_mat.as_ref())?;
        let svals_all = svd.singular_values();
        let u_all = svd.u();
        let v_all = svd.v();

        let mut u_k = Mat::<f64>::zeros(n_rows, k);
        let mut v_k = Mat::<f64>::zeros(n_cols, k);
        let mut singular_values = Vec::with_capacity(k);
        let mut eigenvalues = Vec::with_capacity(k);
        for d in 0..k {
            let sv = svals_all[d].max(0.0);
            singular_values.push(sv);
            eigenvalues.push(sv * sv);
            for i in 0..n_rows {
                u_k[(i, d)] = u_all[(i, d)];
            }
            for j in 0..n_cols {
                v_k[(j, d)] = v_all[(j, d)];
            }
        }
        deterministic_sign_flip(&mut v_k, Some(&mut u_k));

        let explained_inertia_ratio: Vec<f64> = eigenvalues
            .iter()
            .map(|&lam| {
                if total_inertia > 0.0 {
                    lam / total_inertia
                } else {
                    0.0
                }
            })
            .collect();

        let mut row_standard_coords = Mat::<f64>::zeros(n_rows, k);
        let mut row_principal_coords = Mat::<f64>::zeros(n_rows, k);
        let mut row_cos2 = Mat::<f64>::zeros(n_rows, k);
        let mut row_contrib = Mat::<f64>::zeros(n_rows, k);

        for i in 0..n_rows {
            let isr = inv_sqrt_r[i];
            let dist2 = d_r2[i];
            for d in 0..k {
                let u_id = u_k[(i, d)];
                let phi = isr * u_id;
                let f = phi * singular_values[d];
                row_standard_coords[(i, d)] = phi;
                row_principal_coords[(i, d)] = f;
                row_cos2[(i, d)] = if dist2 > 0.0 { (f * f) / dist2 } else { 0.0 };
                row_contrib[(i, d)] = u_id * u_id;
            }
        }

        let mut col_standard_coords = Mat::<f64>::zeros(n_cols, k);
        let mut col_principal_coords = Mat::<f64>::zeros(n_cols, k);
        let mut col_cos2 = Mat::<f64>::zeros(n_cols, k);
        let mut col_contrib = Mat::<f64>::zeros(n_cols, k);

        for j in 0..n_cols {
            let isc = inv_sqrt_c[j];
            let dist2 = d_c2[j];
            for d in 0..k {
                let v_jd = v_k[(j, d)];
                let gamma = isc * v_jd;
                let g = gamma * singular_values[d];
                col_standard_coords[(j, d)] = gamma;
                col_principal_coords[(j, d)] = g;
                col_cos2[(j, d)] = if dist2 > 0.0 { (g * g) / dist2 } else { 0.0 };
                col_contrib[(j, d)] = v_jd * v_jd;
            }
        }

        let chi2_stat = total_count * total_inertia;
        let chi2_df = (n_rows - 1) * (n_cols - 1);
        let chi2_p_value = ChiSquared::new(chi2_df as f64)?.sf(chi2_stat);

        Ok(CaFit {
            n_rows,
            n_cols,
            n_components: k,
            total_count,
            row_masses,
            col_masses,
            singular_values,
            eigenvalues,
            explained_inertia_ratio,
            total_inertia,
            chi2_stat,
            chi2_df,
            chi2_p_value,
            row_standard_coords,
            col_standard_coords,
            row_principal_coords,
            col_principal_coords,
            row_cos2,
            col_cos2,
            row_contrib,
            col_contrib,
        })
    }

    /// Fit Multiple Correspondence Analysis (MCA) on an $N \times Q$ matrix of non-negative
    /// integer category codes (`0..J_q` with $Q \ge 2$ and $J_q \ge 2$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `categories` has fewer than 2 rows or 2 variables, non-integer
    /// codes, an unobserved intermediate category code, or invalid `n_components`.
    pub fn fit_mca(
        categories: MatRef<'_, f64>,
        n_components: Option<usize>,
        method: McaMethod,
    ) -> SoResult<McaFit> {
        validate_data_mat("correspondence::fit_mca", categories, 2, 2)?;
        let n_obs = categories.nrows();
        let n_vars = categories.ncols();
        let mut rows = Vec::with_capacity(n_obs);
        for i in 0..n_obs {
            let mut row = Vec::with_capacity(n_vars);
            for q in 0..n_vars {
                let v = categories[(i, q)];
                if v < 0.0 || v.fract() != 0.0 || v > (usize::MAX as f64) {
                    return Err(SoError::InvalidInput(format!(
                        "correspondence::fit_mca: entry ({i}, {q}) = {v} must be a non-negative integer"
                    )));
                }
                row.push(v as usize);
            }
            rows.push(row);
        }
        Self::fit_mca_inner(&rows, n_vars, n_components, method)
    }

    /// Fit Multiple Correspondence Analysis (MCA) on owned integer category rows.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs.
    pub fn fit_mca_categories(
        categories: &[Vec<usize>],
        n_components: Option<usize>,
        method: McaMethod,
    ) -> SoResult<McaFit> {
        if categories.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "correspondence::fit_mca_categories".to_owned(),
                required: 2,
                actual: categories.len(),
            });
        }
        let n_vars = categories[0].len();
        if n_vars < 2 {
            return Err(SoError::InvalidInput(format!(
                "correspondence::fit_mca_categories: need at least 2 categorical variables, got {n_vars}"
            )));
        }
        for (i, row) in categories.iter().enumerate() {
            if row.len() != n_vars {
                return Err(SoError::DimensionMismatch {
                    context: format!("correspondence::fit_mca_categories row {i}"),
                    expected: n_vars,
                    actual: row.len(),
                });
            }
        }
        Self::fit_mca_inner(categories, n_vars, n_components, method)
    }

    fn fit_mca_inner(
        rows: &[Vec<usize>],
        n_vars: usize,
        n_components: Option<usize>,
        method: McaMethod,
    ) -> SoResult<McaFit> {
        let n_obs = rows.len();
        let mut n_cats_per_var = vec![0usize; n_vars];
        for row in rows {
            for (q, &cat) in row.iter().enumerate() {
                if cat + 1 > n_cats_per_var[q] {
                    n_cats_per_var[q] = cat + 1;
                }
            }
        }
        for (q, &jq) in n_cats_per_var.iter().enumerate() {
            if jq < 2 {
                return Err(SoError::InvalidInput(format!(
                    "correspondence::fit_mca: variable {q} has fewer than 2 categories"
                )));
            }
        }

        let mut offsets = Vec::with_capacity(n_vars);
        let mut total_j = 0usize;
        for &jq in &n_cats_per_var {
            offsets.push(total_j);
            total_j += jq;
        }

        // Build exact sparse category index per observation and Burt matrix B = Z^T Z.
        let mut active_cols = vec![vec![0usize; n_vars]; n_obs];
        let mut col_counts = vec![0usize; total_j];
        let mut burt_matrix = Mat::<f64>::zeros(total_j, total_j);
        for (i, row) in rows.iter().enumerate() {
            for (q, &cat) in row.iter().enumerate() {
                let col_idx = offsets[q] + cat;
                active_cols[i][q] = col_idx;
                col_counts[col_idx] += 1;
            }
            let ac = &active_cols[i];
            for &a in ac {
                for &b in ac {
                    burt_matrix[(a, b)] += 1.0;
                }
            }
        }
        for (j, &cnt) in col_counts.iter().enumerate() {
            if cnt == 0 {
                return Err(SoError::InvalidInput(format!(
                    "correspondence::fit_mca: category column {j} has zero observations (codes must be contiguous 0..J_q)"
                )));
            }
        }

        let max_k = (n_obs - 1).min(total_j - n_vars);
        if max_k == 0 {
            return Err(SoError::InvalidInput(
                "correspondence::fit_mca: degenerate table with zero non-trivial dimensions"
                    .to_owned(),
            ));
        }
        let k = match n_components {
            Some(0) => {
                return Err(SoError::InvalidInput(
                    "correspondence::fit_mca: n_components must be >= 1".to_owned(),
                ));
            }
            Some(req) if req > max_k => {
                return Err(SoError::InvalidInput(format!(
                    "correspondence::fit_mca: n_components ({req}) exceeds max rank min(N-1, J-Q) = {max_k}"
                )));
            }
            Some(req) => req,
            None => max_k,
        };

        let nf = n_obs as f64;
        let qf = n_vars as f64;
        let row_masses = vec![1.0 / nf; n_obs];
        let col_masses: Vec<f64> = col_counts
            .iter()
            .map(|&cnt| (cnt as f64) / (nf * qf))
            .collect();
        let sqrt_n = nf.sqrt();
        let inv_sqrt_c: Vec<f64> = col_masses.iter().map(|&c| 1.0 / c.sqrt()).collect();
        let sqrt_c: Vec<f64> = col_masses.iter().map(|&c| c.sqrt()).collect();

        // Compute full K_max indicator spectrum + top-K singular vectors.
        // Roofline branch: when N > 2 * J, eigendecompose J x J matrix M = S_Z^T S_Z
        // in O(N Q^2 + J^3) instead of O(N J^2) SVD.
        let (indicator_eigenvalues, mut u_k, mut v_k, v_all_max) = if n_obs > 2 * total_j {
            let denom = nf * qf * qf;
            let mut m_mat = Mat::<f64>::zeros(total_j, total_j);
            for a in 0..total_j {
                for b in a..total_j {
                    let val = (burt_matrix[(a, b)] / denom - col_masses[a] * col_masses[b])
                        * inv_sqrt_c[a]
                        * inv_sqrt_c[b];
                    m_mat[(a, b)] = val;
                    m_mat[(b, a)] = val;
                }
            }
            let eig = SymEigSolver::factor(m_mat.as_ref())?;
            let evals_asc = eig.eigenvalues();
            let evecs_asc = eig.eigenvectors();

            let mut ind_eigs = Vec::with_capacity(max_k);
            let mut v_max = Mat::<f64>::zeros(total_j, max_k);
            for d in 0..max_k {
                let src = total_j - 1 - d;
                ind_eigs.push(evals_asc[src].max(0.0));
                for j in 0..total_j {
                    v_max[(j, d)] = evecs_asc[(j, src)];
                }
            }

            let mut v_top = Mat::<f64>::zeros(total_j, k);
            let mut u_top = Mat::<f64>::zeros(n_obs, k);
            for d in 0..k {
                let sigma = ind_eigs[d].sqrt();
                let mut dot_sc_v = NeumaierSum::new();
                for j in 0..total_j {
                    let vj = v_max[(j, d)];
                    v_top[(j, d)] = vj;
                    dot_sc_v.add(sqrt_c[j] * vj);
                }
                let shift = dot_sc_v.sum() / sqrt_n;
                if sigma > 1e-14 {
                    let inv_sig = 1.0 / sigma;
                    let row_scale = 1.0 / (sqrt_n * qf);
                    for i in 0..n_obs {
                        let mut sum_pos = 0.0_f64;
                        for &col_idx in &active_cols[i] {
                            sum_pos += v_top[(col_idx, d)] * inv_sqrt_c[col_idx];
                        }
                        u_top[(i, d)] = (sum_pos * row_scale - shift) * inv_sig;
                    }
                }
            }
            (ind_eigs, u_top, v_top, v_max)
        } else {
            let mut s_z = Mat::<f64>::zeros(n_obs, total_j);
            let inv_sqrt_n = 1.0 / sqrt_n;
            let pos_scale = 1.0 / (sqrt_n * qf);
            for i in 0..n_obs {
                for j in 0..total_j {
                    s_z[(i, j)] = -inv_sqrt_n * sqrt_c[j];
                }
                for &col_idx in &active_cols[i] {
                    s_z[(i, col_idx)] += pos_scale * inv_sqrt_c[col_idx];
                }
            }
            let svd = SvdSolver::factor_thin(s_z.as_ref())?;
            let svals = svd.singular_values();
            let u_all = svd.u();
            let v_all = svd.v();

            let mut ind_eigs = Vec::with_capacity(max_k);
            let mut v_max = Mat::<f64>::zeros(total_j, max_k);
            for d in 0..max_k {
                let sv = svals[d].max(0.0);
                ind_eigs.push(sv * sv);
                for j in 0..total_j {
                    v_max[(j, d)] = v_all[(j, d)];
                }
            }
            let mut u_top = Mat::<f64>::zeros(n_obs, k);
            let mut v_top = Mat::<f64>::zeros(total_j, k);
            for d in 0..k {
                for i in 0..n_obs {
                    u_top[(i, d)] = u_all[(i, d)];
                }
                for j in 0..total_j {
                    v_top[(j, d)] = v_all[(j, d)];
                }
            }
            (ind_eigs, u_top, v_top, v_max)
        };

        deterministic_sign_flip(&mut v_k, Some(&mut u_k));

        let singular_values: Vec<f64> = indicator_eigenvalues[..k]
            .iter()
            .map(|&lam| lam.sqrt())
            .collect();

        let (eigenvalues, total_inertia) = match method {
            McaMethod::Indicator => {
                let eigs = indicator_eigenvalues[..k].to_vec();
                let tot = ((total_j - n_vars) as f64) / qf;
                (eigs, tot)
            }
            McaMethod::Burt => {
                let eigs: Vec<f64> = indicator_eigenvalues[..k]
                    .iter()
                    .map(|&lam| lam * lam)
                    .collect();
                let mut tot = NeumaierSum::new();
                for &lam in &indicator_eigenvalues {
                    tot.add(lam * lam);
                }
                (eigs, tot.sum().max(0.0))
            }
        };

        let explained_inertia_ratio: Vec<f64> = eigenvalues
            .iter()
            .map(|&e| {
                if total_inertia > 0.0 {
                    e / total_inertia
                } else {
                    0.0
                }
            })
            .collect();

        // Exact Benzécri (1979) and Greenacre (1993) adjusted inertias over ALL K_max axes.
        let inv_q = 1.0 / qf;
        let q_factor = qf / (qf - 1.0);
        let q_factor2 = q_factor * q_factor;

        let all_adj: Vec<f64> = indicator_eigenvalues
            .iter()
            .map(|&lam| {
                if lam > inv_q {
                    let diff = lam - inv_q;
                    q_factor2 * diff * diff
                } else {
                    0.0
                }
            })
            .collect();
        let sum_adj: f64 = all_adj.iter().sum();

        let mut sum_lam2 = NeumaierSum::new();
        for &lam in &indicator_eigenvalues {
            sum_lam2.add(lam * lam);
        }
        let greenacre_total_inertia =
            (q_factor * (sum_lam2.sum() - ((total_j - n_vars) as f64) / (qf * qf))).max(0.0);

        let benzecri_eigenvalues = all_adj[..k].to_vec();
        let benzecri_inertia_ratio: Vec<f64> = benzecri_eigenvalues
            .iter()
            .map(|&a| if sum_adj > 0.0 { a / sum_adj } else { 0.0 })
            .collect();
        let greenacre_inertia_ratio: Vec<f64> = benzecri_eigenvalues
            .iter()
            .map(|&a| {
                if greenacre_total_inertia > 0.0 {
                    a / greenacre_total_inertia
                } else {
                    0.0
                }
            })
            .collect();

        // Coordinates, exact squared chi^2 distances, cos2, and contributions.
        let mut row_standard_coords = Mat::<f64>::zeros(n_obs, k);
        let mut row_principal_coords = Mat::<f64>::zeros(n_obs, k);
        let mut row_cos2 = Mat::<f64>::zeros(n_obs, k);
        let mut row_contrib = Mat::<f64>::zeros(n_obs, k);

        for i in 0..n_obs {
            let mut sum_inv_c = 0.0_f64;
            for &col_idx in &active_cols[i] {
                sum_inv_c += 1.0 / col_masses[col_idx];
            }
            let d_r2 = (sum_inv_c / (qf * qf) - 1.0).max(0.0);
            for d in 0..k {
                let u_id = u_k[(i, d)];
                let phi = sqrt_n * u_id;
                let f = phi * singular_values[d];
                row_standard_coords[(i, d)] = phi;
                row_principal_coords[(i, d)] = f;
                row_cos2[(i, d)] = if d_r2 > 0.0 { (f * f) / d_r2 } else { 0.0 };
                row_contrib[(i, d)] = u_id * u_id;
            }
        }

        let mut col_standard_coords = Mat::<f64>::zeros(total_j, k);
        let mut col_principal_coords = Mat::<f64>::zeros(total_j, k);
        let mut col_cos2 = Mat::<f64>::zeros(total_j, k);
        let mut col_contrib = Mat::<f64>::zeros(total_j, k);

        for j in 0..total_j {
            let isc = inv_sqrt_c[j];
            let d_c2 = match method {
                McaMethod::Indicator => (1.0 / (qf * col_masses[j]) - 1.0).max(0.0),
                McaMethod::Burt => {
                    let mut s = NeumaierSum::new();
                    for d in 0..max_k {
                        let g = isc * v_all_max[(j, d)] * indicator_eigenvalues[d];
                        s.add(g * g);
                    }
                    s.sum().max(0.0)
                }
            };
            for d in 0..k {
                let v_jd = v_k[(j, d)];
                let gamma = isc * v_jd;
                let scale = match method {
                    McaMethod::Indicator => singular_values[d],
                    McaMethod::Burt => indicator_eigenvalues[d],
                };
                let g = gamma * scale;
                col_standard_coords[(j, d)] = gamma;
                col_principal_coords[(j, d)] = g;
                col_cos2[(j, d)] = if d_c2 > 0.0 { (g * g) / d_c2 } else { 0.0 };
                col_contrib[(j, d)] = v_jd * v_jd;
            }
        }

        Ok(McaFit {
            method,
            n_obs,
            n_vars,
            n_categories_per_var: n_cats_per_var,
            total_categories: total_j,
            n_components: k,
            singular_values,
            eigenvalues,
            indicator_eigenvalues,
            total_inertia,
            explained_inertia_ratio,
            benzecri_eigenvalues,
            benzecri_inertia_ratio,
            greenacre_total_inertia,
            greenacre_inertia_ratio,
            row_masses,
            col_masses,
            row_principal_coords,
            row_standard_coords,
            col_principal_coords,
            col_standard_coords,
            row_cos2,
            col_cos2,
            row_contrib,
            col_contrib,
            burt_matrix,
        })
    }
}
