//! Graphical Causal Models (`DoWhy.gcm` parity — Wave C3):
//!
//! - [`StructuralCausalModel`]: wraps a DAG [`CausalGraph`] with per-node
//!   [`CausalMechanism`]s (`EmpiricalRoot`, `LinearAdditive`, `NonLinearAdditive`,
//!   `ConditionalDiscrete`), providing `fit`, ancestral `sample`, `do`-`intervene`,
//!   and Pearl 3-step invertible-ANM `counterfactual`.
//! - [`attribute_anomalies`]: Budhathoki et al. (2022) Information-Theoretic (IT)
//!   anomaly attribution with exact positive efficiency ($\sum_j \phi_j = +\mathrm{IT}(y_{\text{anom}})$)
//!   and `MedianCdfQuantile` / `ZScore` / `Mad` scorers.
//! - [`distribution_change_attribution`]: Budhathoki et al. (2021) mechanism-swap Shapley
//!   attribution for `MeanDiff`, `VarianceDiff`, and `KlDivergence` (discrete Laplace-smoothed
//!   & continuous 1D Wang–Kulkarni–Verdú 1-NN) with optional local BH-FDR mechanism filtering.
//! - [`intrinsic_causal_influence`]: Janzing et al. (2020) upstream noise Shapley decomposition
//!   of `Variance` ($\sum_j \phi_j = \operatorname{Var}(Y)$) and `Entropy` ($\sum_j \phi_j = H(Y)$).

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::FRAC_1_SQRT_2;
use std::fmt;

use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, SoError, SoResult, SoRng, validate_finite_slice};
use so_learners::{GbdtConfig, HistGbdtRegressor};
use so_linalg::{ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, validate_finite_mat};
use so_special::erfc;

use crate::scm::CausalGraph;
use crate::utils::validate_alpha;

// ============================================================================
// 1. Causal Mechanisms & StructuralCausalModel
// ============================================================================

/// Declarative mechanism specification assigned to a node prior to [`StructuralCausalModel::fit`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum CausalMechanismSpec {
    /// Nonparametric empirical distribution for a root node (no parents).
    EmpiricalRoot,
    /// Linear Additive Noise Model $X_j = \beta_0 + \beta^\top X_{\mathrm{Pa}(j)} + U_j$.
    #[default]
    LinearAdditive,
    /// Nonlinear Additive Noise Model $X_j = \hat{f}_j(X_{\mathrm{Pa}(j)}) + U_j$ backed by
    /// `HistGbdtRegressor`.
    NonLinearAdditive(Box<GbdtConfig>),
    /// Discrete conditional probability table $P(X_j = c \mid X_{\mathrm{Pa}(j)} = s)$.
    ConditionalDiscrete,
}

impl CausalMechanismSpec {
    /// Convenience constructor boxing a [`GbdtConfig`] for [`Self::NonLinearAdditive`].
    #[must_use]
    pub fn non_linear_additive(config: GbdtConfig) -> Self {
        Self::NonLinearAdditive(Box::new(config))
    }
}

/// Fitted structural causal mechanism for a single node in a [`StructuralCausalModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CausalMechanism {
    /// Empirical root distribution with observed support values.
    EmpiricalRoot {
        /// Empirical training sample values for resampling.
        values: Vec<f64>,
    },
    /// Fitted Linear Additive Noise Model.
    LinearAdditive {
        /// Estimated intercept $\hat{\beta}_0$.
        intercept: f64,
        /// Estimated parent slopes $\hat{\beta}$ aligned to `parents`.
        coef: Vec<f64>,
        /// Empirical training residuals $\hat{u}_i = x_{ij} - \hat{f}_j(x_{i,\mathrm{Pa}(j)})$.
        residuals: Vec<f64>,
    },
    /// Fitted Nonlinear Additive Noise Model (`HistGbdtRegressor` + empirical residuals).
    NonLinearAdditive {
        /// Fitted GBDT predictor $\hat{f}_j$.
        model: Box<HistGbdtRegressor>,
        /// Empirical training residuals $\hat{u}_i$.
        residuals: Vec<f64>,
    },
    /// Fitted conditional discrete probability table.
    ConditionalDiscrete {
        /// Sorted distinct discrete category values (stored as integer `i64`).
        categories: Vec<i64>,
        /// Conditional distribution $P(X_j = c \mid \text{parent\_tuple})$ aligned to `categories`.
        cond_probs: BTreeMap<Vec<i64>, Vec<f64>>,
        /// Marginal fallback distribution aligned to `categories`.
        marginal_probs: Vec<f64>,
    },
}

impl CausalMechanism {
    /// Sample a noise value $u_j$ from this mechanism's exogenous noise distribution.
    ///
    /// - For `EmpiricalRoot`: draws an empirical observation value.
    /// - For `LinearAdditive` / `NonLinearAdditive`: draws an empirical residual $\hat{u}_j$.
    /// - For `ConditionalDiscrete`: draws a uniform quantile $u_j \in (0, 1)$ for inverse-CDF sampling.
    fn draw_noise(&self, rng: &mut SoRng) -> f64 {
        match self {
            Self::EmpiricalRoot { values } => {
                if values.is_empty() {
                    0.0
                } else {
                    let idx = rng.gen_range_usize(values.len()).unwrap_or(0);
                    values[idx]
                }
            }
            Self::LinearAdditive { residuals, .. } | Self::NonLinearAdditive { residuals, .. } => {
                if residuals.is_empty() {
                    0.0
                } else {
                    let idx = rng.gen_range_usize(residuals.len()).unwrap_or(0);
                    residuals[idx]
                }
            }
            Self::ConditionalDiscrete { .. } => rng.next_f64().clamp(1e-12, 1.0 - 1e-12),
        }
    }

    /// Evaluate the structural equation $x_j = f_j(x_{\mathrm{Pa}(j)}, u_j)$.
    fn evaluate(&self, parent_vals: &[f64], noise: f64) -> SoResult<f64> {
        match self {
            Self::EmpiricalRoot { .. } => Ok(noise),
            Self::LinearAdditive {
                intercept, coef, ..
            } => {
                let mut f_val = *intercept;
                for (&pv, &b) in parent_vals.iter().zip(coef.iter()) {
                    f_val += pv * b;
                }
                Ok(f_val + noise)
            }
            Self::NonLinearAdditive { model, .. } => {
                let p = parent_vals.len();
                let x_row = Mat::from_fn(1, p, |_, c| parent_vals[c]);
                let pred = model.predict(x_row.as_ref())?;
                Ok(pred[0] + noise)
            }
            Self::ConditionalDiscrete {
                categories,
                cond_probs,
                marginal_probs,
            } => {
                let key: Vec<i64> = parent_vals.iter().map(|&v| v.round() as i64).collect();
                let probs = cond_probs.get(&key).unwrap_or(marginal_probs);
                let u = noise.clamp(0.0, 1.0);
                let mut cdf = 0.0_f64;
                for (&cat, &p) in categories.iter().zip(probs.iter()) {
                    cdf += p;
                    if u <= cdf {
                        return Ok(cat as f64);
                    }
                }
                Ok(categories.last().copied().unwrap_or(0) as f64)
            }
        }
    }

    /// Abduct the exogenous noise $u_j$ from observed `(parent_vals, x_j)`.
    fn abduct(&self, parent_vals: &[f64], observed_x: f64) -> SoResult<f64> {
        match self {
            Self::EmpiricalRoot { .. } => Ok(observed_x),
            Self::LinearAdditive {
                intercept, coef, ..
            } => {
                let mut f_val = *intercept;
                for (&pv, &b) in parent_vals.iter().zip(coef.iter()) {
                    f_val += pv * b;
                }
                Ok(observed_x - f_val)
            }
            Self::NonLinearAdditive { model, .. } => {
                let p = parent_vals.len();
                let x_row = Mat::from_fn(1, p, |_, c| parent_vals[c]);
                let pred = model.predict(x_row.as_ref())?;
                Ok(observed_x - pred[0])
            }
            Self::ConditionalDiscrete {
                categories,
                cond_probs,
                marginal_probs,
            } => {
                let key: Vec<i64> = parent_vals.iter().map(|&v| v.round() as i64).collect();
                let probs = cond_probs.get(&key).unwrap_or(marginal_probs);
                let obs_cat = observed_x.round() as i64;
                let mut cdf = 0.0_f64;
                for (&cat, &p) in categories.iter().zip(probs.iter()) {
                    if cat == obs_cat {
                        return Ok((cdf + 0.5 * p).clamp(1e-12, 1.0 - 1e-12));
                    }
                    cdf += p;
                }
                Ok(0.5)
            }
        }
    }

    /// Borrow empirical samples/residuals for mechanism-change hypothesis testing.
    fn residual_values(&self) -> Option<&[f64]> {
        match self {
            Self::EmpiricalRoot { values } => Some(values),
            Self::LinearAdditive { residuals, .. } | Self::NonLinearAdditive { residuals, .. } => {
                Some(residuals)
            }
            Self::ConditionalDiscrete { .. } => None,
        }
    }
}

/// Fitted Graphical Structural Causal Model (`DoWhy.gcm` parity).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralCausalModel {
    graph: CausalGraph,
    topo_order: Vec<String>,
    node_to_topo: BTreeMap<String, usize>,
    parent_indices: Vec<Vec<usize>>,
    specs: Vec<CausalMechanismSpec>,
    mechanisms: Option<Vec<CausalMechanism>>,
    n_train: usize,
}

impl StructuralCausalModel {
    /// Construct an unfitted [`StructuralCausalModel`] from a DAG [`CausalGraph`].
    ///
    /// Rejects graphs with bidirected latent-confounder edges (use [`CausalGraph::identify_causal_effect`]
    /// for nonparametric ADMG identification) and automatically assigns `EmpiricalRoot` to root
    /// nodes and `LinearAdditive` to non-root nodes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `graph` is empty or contains bidirected edges.
    pub fn new(graph: CausalGraph) -> SoResult<Self> {
        if graph.is_empty() {
            return Err(SoError::InvalidInput(
                "StructuralCausalModel::new requires a non-empty CausalGraph".to_owned(),
            ));
        }
        let topo_order = graph.topological_order();
        for name in &topo_order {
            if !graph.bidirected_neighbors(name)?.is_empty() {
                return Err(SoError::InvalidInput(format!(
                    "StructuralCausalModel requires a DAG without bidirected edges (found bidirected edge on `{name}`)"
                )));
            }
        }
        let mut node_to_topo = BTreeMap::new();
        for (idx, name) in topo_order.iter().enumerate() {
            node_to_topo.insert(name.clone(), idx);
        }
        let mut parent_indices = Vec::with_capacity(topo_order.len());
        let mut specs = Vec::with_capacity(topo_order.len());
        for name in &topo_order {
            let pa_set = graph.parents(name)?;
            let mut pa_idx: Vec<usize> = pa_set
                .iter()
                .filter_map(|p| node_to_topo.get(p).copied())
                .collect();
            pa_idx.sort_unstable();
            if pa_idx.is_empty() {
                specs.push(CausalMechanismSpec::EmpiricalRoot);
            } else {
                specs.push(CausalMechanismSpec::LinearAdditive);
            }
            parent_indices.push(pa_idx);
        }

        Ok(Self {
            graph,
            topo_order,
            node_to_topo,
            parent_indices,
            specs,
            mechanisms: None,
            n_train: 0,
        })
    }

    /// Assign a specific [`CausalMechanismSpec`] to `node` prior to fitting.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `node` is not in the graph or `EmpiricalRoot`
    /// is assigned to a non-root node.
    pub fn set_mechanism(&mut self, node: &str, spec: CausalMechanismSpec) -> SoResult<&mut Self> {
        let Some(&idx) = self.node_to_topo.get(node) else {
            return Err(SoError::InvalidInput(format!(
                "StructuralCausalModel::set_mechanism: unknown node `{node}`"
            )));
        };
        if matches!(spec, CausalMechanismSpec::EmpiricalRoot)
            && !self.parent_indices[idx].is_empty()
        {
            return Err(SoError::InvalidInput(format!(
                "StructuralCausalModel::set_mechanism: `{node}` has parents and cannot use EmpiricalRoot"
            )));
        }
        if !matches!(
            spec,
            CausalMechanismSpec::EmpiricalRoot | CausalMechanismSpec::ConditionalDiscrete
        ) && self.parent_indices[idx].is_empty()
        {
            return Err(SoError::InvalidInput(format!(
                "StructuralCausalModel::set_mechanism: root node `{node}` has no parents; use EmpiricalRoot or ConditionalDiscrete"
            )));
        }
        self.specs[idx] = spec;
        self.mechanisms = None;
        Ok(self)
    }

    /// Ordered node names in topological order (columns of `sample` / `intervene` outputs).
    #[must_use]
    pub fn nodes_topological(&self) -> &[String] {
        &self.topo_order
    }

    /// Borrow underlying [`CausalGraph`].
    #[must_use]
    pub fn graph(&self) -> &CausalGraph {
        &self.graph
    }

    /// Return `true` iff [`Self::fit`] has been called successfully.
    #[must_use]
    pub fn is_fitted(&self) -> bool {
        self.mechanisms.is_some()
    }

    fn require_fitted(&self) -> SoResult<&[CausalMechanism]> {
        self.mechanisms.as_deref().ok_or_else(|| {
            SoError::InvalidInput(
                "StructuralCausalModel must be fitted before sampling or attribution".to_owned(),
            )
        })
    }

    /// Fit all node mechanisms from observational matrix `data` ($n \times d$) with column names `columns`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on missing node columns, non-finite values, or mechanism fitting failure.
    pub fn fit(&mut self, data: MatRef<'_, f64>, columns: &[String]) -> SoResult<()> {
        let n = data.nrows();
        let p = data.ncols();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "StructuralCausalModel::fit".to_owned(),
                required: 2,
                actual: n,
            });
        }
        if columns.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "StructuralCausalModel::fit columns".to_owned(),
                expected: p,
                actual: columns.len(),
            });
        }
        validate_finite_mat("StructuralCausalModel::fit data", data)?;

        let mut col_map = BTreeMap::new();
        for (c, name) in columns.iter().enumerate() {
            col_map.insert(name.as_str(), c);
        }
        let d = self.topo_order.len();
        let mut topo_cols = Vec::with_capacity(d);
        for name in &self.topo_order {
            let Some(&c) = col_map.get(name.as_str()) else {
                return Err(SoError::InvalidInput(format!(
                    "StructuralCausalModel::fit: missing data column for graph node `{name}`"
                )));
            };
            let col_vec: Vec<f64> = (0..n).map(|i| data[(i, c)]).collect();
            topo_cols.push(col_vec);
        }

        let mut fitted = Vec::with_capacity(d);
        for idx in 0..d {
            let pa = &self.parent_indices[idx];
            let y_col = &topo_cols[idx];
            let mech =
                match &self.specs[idx] {
                    CausalMechanismSpec::EmpiricalRoot => CausalMechanism::EmpiricalRoot {
                        values: y_col.clone(),
                    },
                    CausalMechanismSpec::LinearAdditive => {
                        let k = pa.len();
                        let design = Mat::from_fn(n, k + 1, |i, c| {
                            if c == 0 { 1.0 } else { topo_cols[pa[c - 1]][i] }
                        });
                        let qr = ColPivQrSolver::factor(design.as_ref(), None)?;
                        let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(y_col))?.as_ref());
                        let intercept = beta[0];
                        let coef = beta[1..].to_vec();
                        let mut residuals = Vec::with_capacity(n);
                        for (i, &yi) in y_col.iter().enumerate() {
                            let mut pred = intercept;
                            for (c, &p_idx) in pa.iter().enumerate() {
                                pred += coef[c] * topo_cols[p_idx][i];
                            }
                            residuals.push(yi - pred);
                        }
                        CausalMechanism::LinearAdditive {
                            intercept,
                            coef,
                            residuals,
                        }
                    }
                    CausalMechanismSpec::NonLinearAdditive(gbdt_cfg) => {
                        let k = pa.len();
                        let x_pa = Mat::from_fn(n, k, |i, c| topo_cols[pa[c]][i]);
                        let model = HistGbdtRegressor::fit(x_pa.as_ref(), y_col, None, gbdt_cfg)?;
                        let preds = model.predict(x_pa.as_ref())?;
                        let residuals: Vec<f64> = y_col
                            .iter()
                            .zip(preds.iter())
                            .map(|(&yi, &pi)| yi - pi)
                            .collect();
                        CausalMechanism::NonLinearAdditive {
                            model: Box::new(model),
                            residuals,
                        }
                    }
                    CausalMechanismSpec::ConditionalDiscrete => {
                        let mut cat_set = BTreeSet::new();
                        for &yi in y_col {
                            cat_set.insert(yi.round() as i64);
                        }
                        let categories: Vec<i64> = cat_set.into_iter().collect();
                        let c_len = categories.len();
                        let cat_to_pos: BTreeMap<i64, usize> = categories
                            .iter()
                            .enumerate()
                            .map(|(pos, &c)| (c, pos))
                            .collect();
                        let mut marg_counts = vec![0usize; c_len];
                        let mut cond_counts: BTreeMap<Vec<i64>, Vec<usize>> = BTreeMap::new();
                        for (i, &yi) in y_col.iter().enumerate() {
                            let pos = cat_to_pos[&(yi.round() as i64)];
                            marg_counts[pos] += 1;
                            let key: Vec<i64> = pa
                                .iter()
                                .map(|&p_idx| topo_cols[p_idx][i].round() as i64)
                                .collect();
                            let entry = cond_counts
                                .entry(key)
                                .or_insert_with(|| vec![0usize; c_len]);
                            entry[pos] += 1;
                        }
                        let nf = n as f64;
                        let marginal_probs: Vec<f64> =
                            marg_counts.iter().map(|&cnt| (cnt as f64) / nf).collect();
                        let mut cond_probs = BTreeMap::new();
                        for (key, cnts) in cond_counts {
                            let tot = cnts.iter().sum::<usize>() as f64;
                            cond_probs
                                .insert(key, cnts.iter().map(|&cnt| (cnt as f64) / tot).collect());
                        }
                        CausalMechanism::ConditionalDiscrete {
                            categories,
                            cond_probs,
                            marginal_probs,
                        }
                    }
                };
            fitted.push(mech);
        }

        self.mechanisms = Some(fitted);
        self.n_train = n;
        Ok(())
    }

    /// Forward-propagate a single noise vector `noise` (length $d$, topological order) with
    /// optional constant interventions `intervene_vals[j] = Some(v)`.
    fn propagate_one(
        &self,
        mechs: &[CausalMechanism],
        noise: &[f64],
        intervene_vals: &[Option<f64>],
    ) -> SoResult<Vec<f64>> {
        let d = self.topo_order.len();
        let mut vals = vec![0.0_f64; d];
        let mut pa_buf = Vec::new();
        for idx in 0..d {
            if let Some(v) = intervene_vals[idx] {
                vals[idx] = v;
                continue;
            }
            pa_buf.clear();
            for &p_idx in &self.parent_indices[idx] {
                pa_buf.push(vals[p_idx]);
            }
            vals[idx] = mechs[idx].evaluate(&pa_buf, noise[idx])?;
        }
        Ok(vals)
    }

    /// Draw `n_samples` observational samples in topological order (`n_samples x d`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if the SCM is unfitted or `n_samples == 0`.
    pub fn sample(&self, n_samples: usize, seed: u64) -> SoResult<Mat<f64>> {
        self.intervene(&[], n_samples, seed)
    }

    /// Draw `n_samples` interventional samples under constant $\mathrm{do}(X_j = v)$ assignments.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if unfitted, `n_samples == 0`, or an unknown node / non-finite value is given.
    pub fn intervene(
        &self,
        interventions: &[(String, f64)],
        n_samples: usize,
        seed: u64,
    ) -> SoResult<Mat<f64>> {
        let mechs = self.require_fitted()?;
        if n_samples == 0 {
            return Err(SoError::InvalidInput(
                "StructuralCausalModel::intervene requires n_samples >= 1".to_owned(),
            ));
        }
        let d = self.topo_order.len();
        let mut int_vals = vec![None; d];
        for (name, val) in interventions {
            if !val.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("intervention {name}"),
                    index: 0,
                });
            }
            let Some(&idx) = self.node_to_topo.get(name) else {
                return Err(SoError::InvalidInput(format!(
                    "StructuralCausalModel::intervene: unknown node `{name}`"
                )));
            };
            int_vals[idx] = Some(*val);
        }

        let mut rng = SoRng::seed(seed);
        let mut out = Mat::<f64>::zeros(n_samples, d);
        let mut noise = vec![0.0_f64; d];
        for s in 0..n_samples {
            for idx in 0..d {
                noise[idx] = mechs[idx].draw_noise(&mut rng);
            }
            let row = self.propagate_one(mechs, &noise, &int_vals)?;
            for j in 0..d {
                out[(s, j)] = row[j];
            }
        }
        Ok(out)
    }

    /// Compute an exact Pearl 3-step counterfactual (Abduction $\to$ Action $\to$ Prediction)
    /// for a single observed row (aligned to `columns`) under `interventions`, returning
    /// the counterfactual row aligned to `self.nodes_topological()`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on unfitted SCM, column mismatch, or unknown intervention node.
    pub fn counterfactual(
        &self,
        observed_row: &[f64],
        columns: &[String],
        interventions: &[(String, f64)],
    ) -> SoResult<Vec<f64>> {
        let mechs = self.require_fitted()?;
        validate_finite_slice(
            "StructuralCausalModel::counterfactual observed_row",
            observed_row,
        )?;
        if observed_row.len() != columns.len() {
            return Err(SoError::DimensionMismatch {
                context: "StructuralCausalModel::counterfactual columns".to_owned(),
                expected: observed_row.len(),
                actual: columns.len(),
            });
        }
        let d = self.topo_order.len();
        let obs_topo = self.align_row_to_topo(observed_row, columns)?;
        let noise = self.abduct_row(mechs, &obs_topo)?;

        let mut int_vals = vec![None; d];
        for (name, val) in interventions {
            if !val.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("counterfactual intervention {name}"),
                    index: 0,
                });
            }
            let Some(&idx) = self.node_to_topo.get(name) else {
                return Err(SoError::InvalidInput(format!(
                    "StructuralCausalModel::counterfactual: unknown node `{name}`"
                )));
            };
            int_vals[idx] = Some(*val);
        }
        self.propagate_one(mechs, &noise, &int_vals)
    }

    fn align_row_to_topo(&self, row: &[f64], columns: &[String]) -> SoResult<Vec<f64>> {
        let mut col_map = BTreeMap::new();
        for (c, name) in columns.iter().enumerate() {
            col_map.insert(name.as_str(), c);
        }
        let mut out = Vec::with_capacity(self.topo_order.len());
        for name in &self.topo_order {
            let Some(&c) = col_map.get(name.as_str()) else {
                return Err(SoError::InvalidInput(format!(
                    "StructuralCausalModel: missing column `{name}` in observed row"
                )));
            };
            out.push(row[c]);
        }
        Ok(out)
    }

    fn abduct_row(&self, mechs: &[CausalMechanism], obs_topo: &[f64]) -> SoResult<Vec<f64>> {
        let d = self.topo_order.len();
        let mut noise = vec![0.0_f64; d];
        let mut pa_buf = Vec::new();
        for idx in 0..d {
            pa_buf.clear();
            for &p_idx in &self.parent_indices[idx] {
                pa_buf.push(obs_topo[p_idx]);
            }
            noise[idx] = mechs[idx].abduct(&pa_buf, obs_topo[idx])?;
        }
        Ok(noise)
    }

    /// Return topological indices of $\mathrm{Anc}(\text{target}) \cup \{\text{target}\}$ sorted ascending.
    fn ancestor_chain(&self, target: &str) -> SoResult<(usize, Vec<usize>)> {
        let Some(&t_idx) = self.node_to_topo.get(target) else {
            return Err(SoError::InvalidInput(format!(
                "StructuralCausalModel: unknown target node `{target}`"
            )));
        };
        let anc_set = self.graph.ancestors(&[target])?;
        let mut players: Vec<usize> = anc_set
            .iter()
            .filter_map(|name| self.node_to_topo.get(name).copied())
            .collect();
        if !players.contains(&t_idx) {
            players.push(t_idx);
        }
        players.sort_unstable();
        Ok((t_idx, players))
    }

    /// Format a concise human-readable summary.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for StructuralCausalModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "StructuralCausalModel(nodes={}, fitted={}, n_train={})",
            self.topo_order.len(),
            self.is_fitted(),
            self.n_train
        )
    }
}

// ============================================================================
// 2. Shared Shapley Engine & Unified Attribution Result
// ============================================================================

/// Unified Shapley causal attribution result returned by [`attribute_anomalies`],
/// [`distribution_change_attribution`], and [`intrinsic_causal_influence`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GcmAttributionResult {
    /// Attribution method identifier (`"anomaly_it"`, `"distribution_change"`, `"intrinsic_influence"`).
    pub method: String,
    /// Target outcome node name.
    pub target: String,
    /// Per-node Shapley causal attributions $\phi_j$ (ordered by node name).
    pub attributions: BTreeMap<String, f64>,
    /// Total attributed effect $v(V_{\text{anc}}) - v(\emptyset)$ ($\sum_j \phi_j$ matches this up to MC error).
    pub total_value: f64,
    /// Baseline empty-coalition value $v(\emptyset)$.
    pub baseline_value: f64,
    /// Optional raw per-mechanism change $p$-values (populated by [`distribution_change_attribution`] with BH-FDR).
    pub mechanism_p_values: Option<BTreeMap<String, f64>>,
    /// Optional BH-FDR adjusted per-mechanism $q$-values.
    pub mechanism_q_values: Option<BTreeMap<String, f64>>,
}

impl GcmAttributionResult {
    /// Format a human-readable attribution summary table.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for GcmAttributionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "=== GCM {} Attribution (target={}, total={:.6}) ===",
            self.method, self.target, self.total_value
        )?;
        for (node, val) in &self.attributions {
            writeln!(f, "  {node:<20} {val:>12.6}")?;
        }
        Ok(())
    }
}

fn factorial_f64(n: usize) -> f64 {
    let mut acc = 1.0_f64;
    for k in 2..=n {
        acc *= k as f64;
    }
    acc
}

/// Exact $2^p$ Shapley engine for $p \le 5$, deterministic permutation sampling for $p > 5$.
///
/// Returns `(shapley_values, v_empty, v_full)`.
fn compute_shapley<F>(
    p: usize,
    n_permutations: usize,
    seed: u64,
    mut eval_subset: F,
) -> SoResult<(Vec<f64>, f64, f64)>
where
    F: FnMut(&[bool]) -> SoResult<f64>,
{
    if p == 0 {
        return Ok((Vec::new(), 0.0, 0.0));
    }
    if p <= 5 {
        let n_masks = 1usize << p;
        let mut values = vec![0.0_f64; n_masks];
        let mut mask_vec = vec![false; p];
        for (mask, slot) in values.iter_mut().enumerate() {
            for (bit, m_slot) in mask_vec.iter_mut().enumerate() {
                *m_slot = (mask & (1usize << bit)) != 0;
            }
            *slot = eval_subset(&mask_vec)?;
        }
        let fact_p = factorial_f64(p);
        let mut phi = vec![0.0_f64; p];
        for (k, phi_k) in phi.iter_mut().enumerate() {
            let bit_k = 1usize << k;
            let mut acc = 0.0_f64;
            for mask in 0..n_masks {
                if (mask & bit_k) != 0 {
                    continue;
                }
                let s_size = mask.count_ones() as usize;
                let weight = factorial_f64(s_size) * factorial_f64(p - s_size - 1) / fact_p;
                acc += weight * (values[mask | bit_k] - values[mask]);
            }
            *phi_k = acc;
        }
        return Ok((phi, values[0], values[n_masks - 1]));
    }

    // Permutation sampling for p > 5.
    let n_perm = n_permutations.max(1);
    let mut rng = SoRng::seed(seed);
    let empty_mask = vec![false; p];
    let full_mask = vec![true; p];
    let v_empty = eval_subset(&empty_mask)?;
    let v_full = eval_subset(&full_mask)?;

    let mut phi = vec![0.0_f64; p];
    let mut perm: Vec<usize> = (0..p).collect();
    let mut cur_mask = vec![false; p];
    for _ in 0..n_perm {
        rng.shuffle(&mut perm);
        cur_mask.fill(false);
        let mut prev_val = v_empty;
        for (step, &player) in perm.iter().enumerate() {
            cur_mask[player] = true;
            let next_val = if step + 1 == p {
                v_full
            } else {
                eval_subset(&cur_mask)?
            };
            phi[player] += next_val - prev_val;
            prev_val = next_val;
        }
    }
    let inv_p = 1.0 / (n_perm as f64);
    for slot in &mut phi {
        *slot *= inv_p;
    }
    Ok((phi, v_empty, v_full))
}

// ============================================================================
// 3. attribute_anomalies (Budhathoki et al. 2022 / DoWhy.gcm Exact Sign)
// ============================================================================

/// Anomaly scoring function $g(y)$ for [`attribute_anomalies`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnomalyScorer {
    /// Two-sided median-CDF quantile scorer $g(y) = 1 - \frac{2\min(n_>, n_<)}{B + 1}$ (default, `DoWhy.gcm` parity).
    #[default]
    MedianCdfQuantile,
    /// Standardized absolute Z-score $|y - \mu_B| / \sigma_B$.
    ZScore,
    /// Robust Median Absolute Deviation score $|y - \text{med}_B| / (1.4826 \cdot \text{MAD}_B)$.
    Mad,
}

/// Configuration for [`attribute_anomalies`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnomalyAttributionConfig {
    /// Anomaly scorer $g$ (`MedianCdfQuantile`, `ZScore`, or `Mad`).
    pub scorer: AnomalyScorer,
    /// Number of background noise draws $B$ (default `3000`).
    pub n_background: usize,
    /// Number of Shapley permutations when $|\mathrm{Anc}(Y) \cup \{Y\}| > 5$ (default `200`).
    pub n_permutations: usize,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for AnomalyAttributionConfig {
    fn default() -> Self {
        Self {
            scorer: AnomalyScorer::MedianCdfQuantile,
            n_background: 3_000,
            n_permutations: 200,
            seed: 42,
        }
    }
}

impl AnomalyAttributionConfig {
    /// Create a fluent [`AnomalyAttributionConfigBuilder`].
    #[must_use]
    pub fn builder() -> AnomalyAttributionConfigBuilder {
        AnomalyAttributionConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        if self.n_background < 10 {
            return Err(SoError::InvalidInput(format!(
                "AnomalyAttributionConfig::n_background must be >= 10, got {}",
                self.n_background
            )));
        }
        if self.n_permutations == 0 {
            return Err(SoError::InvalidInput(
                "AnomalyAttributionConfig::n_permutations must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`AnomalyAttributionConfig`].
#[derive(Debug, Clone, Default)]
pub struct AnomalyAttributionConfigBuilder {
    config: AnomalyAttributionConfig,
}

impl AnomalyAttributionConfigBuilder {
    /// Set anomaly scorer.
    #[must_use]
    pub fn with_scorer(mut self, scorer: AnomalyScorer) -> Self {
        self.config.scorer = scorer;
        self
    }

    /// Set number of background draws $B$.
    #[must_use]
    pub fn with_n_background(mut self, n_background: usize) -> Self {
        self.config.n_background = n_background;
        self
    }

    /// Set number of Shapley permutations for $p > 5$.
    #[must_use]
    pub fn with_n_permutations(mut self, n_permutations: usize) -> Self {
        self.config.n_permutations = n_permutations;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for AnomalyAttributionConfigBuilder {
    type Config = AnomalyAttributionConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

struct FittedAnomalyScorer {
    kind: AnomalyScorer,
    sorted_bg: Vec<f64>,
    mean: f64,
    sd: f64,
    median: f64,
    mad_scale: f64,
}

impl FittedAnomalyScorer {
    fn fit(bg: &[f64], kind: AnomalyScorer) -> Self {
        let mut sorted_bg = bg.to_vec();
        sorted_bg.sort_by(f64::total_cmp);
        let b = sorted_bg.len();
        let bf = b.max(1) as f64;
        let mean = sorted_bg.iter().sum::<f64>() / bf;
        let var = sorted_bg
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / bf;
        let sd = var.max(0.0).sqrt().max(1e-12);
        let median = if b == 0 {
            0.0
        } else if b.is_multiple_of(2) {
            0.5 * (sorted_bg[b / 2 - 1] + sorted_bg[b / 2])
        } else {
            sorted_bg[b / 2]
        };
        let mut abs_dev: Vec<f64> = sorted_bg.iter().map(|&v| (v - median).abs()).collect();
        abs_dev.sort_by(f64::total_cmp);
        let mad = if b == 0 {
            1.0
        } else if b.is_multiple_of(2) {
            0.5 * (abs_dev[b / 2 - 1] + abs_dev[b / 2])
        } else {
            abs_dev[b / 2]
        };
        let mad_scale = (1.4826 * mad).max(1e-12);
        Self {
            kind,
            sorted_bg,
            mean,
            sd,
            median,
            mad_scale,
        }
    }

    fn score(&self, y: f64) -> f64 {
        match self.kind {
            AnomalyScorer::MedianCdfQuantile => {
                let b = self.sorted_bg.len();
                let lo = self.sorted_bg.partition_point(|&v| v < y);
                let hi = self.sorted_bg.partition_point(|&v| v <= y);
                let n_eq = 1.0 + ((hi - lo) as f64);
                let n_gt = 0.5 * n_eq + (lo as f64);
                let n_lt = 0.5 * n_eq + ((b - hi) as f64);
                1.0 - (2.0 * n_gt.min(n_lt)) / ((b as f64) + 1.0)
            }
            AnomalyScorer::ZScore => (y - self.mean).abs() / self.sd,
            AnomalyScorer::Mad => (y - self.median).abs() / self.mad_scale,
        }
    }
}

/// Attribute a single anomalous observation's target value `target` to causal mechanisms
/// in $\mathrm{Anc}(\text{target}) \cup \{\text{target}\}$ via Budhathoki et al. (2022)
/// Information-Theoretic (IT) Shapley attribution.
///
/// Satisfies exact positive efficiency: $\sum_{j \in V_{\text{anc}}} \phi_j = +\mathrm{IT}(y_{\text{anom}}) \ge 0$.
///
/// # Errors
///
/// Returns [`SoError`] on unfitted SCM, invalid config, missing columns, or unknown target.
pub fn attribute_anomalies(
    scm: &StructuralCausalModel,
    target: &str,
    anomalous_row: &[f64],
    columns: &[String],
    config: &AnomalyAttributionConfig,
) -> SoResult<GcmAttributionResult> {
    config.validate()?;
    let mechs = scm.require_fitted()?;
    validate_finite_slice("attribute_anomalies anomalous_row", anomalous_row)?;
    let (target_idx, players) = scm.ancestor_chain(target)?;
    let obs_topo = scm.align_row_to_topo(anomalous_row, columns)?;
    let u_anom = scm.abduct_row(mechs, &obs_topo)?;
    let y_anom = obs_topo[target_idx];

    let d = scm.topo_order.len();
    let b_cnt = config.n_background;
    let mut rng = SoRng::seed(config.seed);
    let mut bg_noise = vec![vec![0.0_f64; d]; b_cnt];
    let mut bg_y = Vec::with_capacity(b_cnt);
    let no_int = vec![None; d];
    for bg_row in &mut bg_noise {
        for (slot, mech) in bg_row.iter_mut().zip(mechs.iter()) {
            *slot = mech.draw_noise(&mut rng);
        }
        let vals = scm.propagate_one(mechs, bg_row, &no_int)?;
        bg_y.push(vals[target_idx]);
    }

    let scorer = FittedAnomalyScorer::fit(&bg_y, config.scorer);
    let g_anom = scorer.score(y_anom);

    let p = players.len();
    let mut u_buf = vec![0.0_f64; d];
    let (phi, v_empty, v_full) = compute_shapley(
        p,
        config.n_permutations,
        config.seed.wrapping_add(1),
        |mask| {
            let mut in_s = vec![false; d];
            for (&node_idx, &is_fixed) in players.iter().zip(mask.iter()) {
                in_s[node_idx] = is_fixed;
            }
            let mut count_ge = 0usize;
            for bg_row in &bg_noise {
                for (j, slot) in u_buf.iter_mut().enumerate() {
                    *slot = if in_s[j] { u_anom[j] } else { bg_row[j] };
                }
                let vals = scm.propagate_one(mechs, &u_buf, &no_int)?;
                if scorer.score(vals[target_idx]) >= g_anom - 1e-15 {
                    count_ge += 1;
                }
            }
            let prob = (0.5 + (count_ge as f64)) / (0.5 + (b_cnt as f64));
            Ok(prob.ln())
        },
    )?;

    let mut attributions = BTreeMap::new();
    for (&node_idx, &val) in players.iter().zip(phi.iter()) {
        attributions.insert(scm.topo_order[node_idx].clone(), val);
    }
    Ok(GcmAttributionResult {
        method: "anomaly_it".to_owned(),
        target: target.to_owned(),
        attributions,
        total_value: v_full - v_empty,
        baseline_value: v_empty,
        mechanism_p_values: None,
        mechanism_q_values: None,
    })
}

// ============================================================================
// 4. distribution_change_attribution (Budhathoki et al. 2021 + Local BH-FDR)
// ============================================================================

/// Target distribution discrepancy metric for [`distribution_change_attribution`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistributionChangeMetric {
    /// Difference in target expectations $\mathbb{E}\[Y_S\] - \mathbb{E}\[Y_{\text{old}}\]$ (default).
    #[default]
    MeanDiff,
    /// Difference in target variances $\operatorname{Var}(Y_S) - \operatorname{Var}(Y_{\text{old}})$.
    VarianceDiff,
    /// KL divergence $D_{\text{KL}}(P_{\text{old}} \| P_S)$ (discrete Laplace-smoothed or continuous 1D 1-NN).
    KlDivergence,
}

/// Configuration for [`distribution_change_attribution`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributionChangeConfig {
    /// Discrepancy metric (`MeanDiff`, `VarianceDiff`, or `KlDivergence`).
    pub metric: DistributionChangeMetric,
    /// Number of Monte Carlo draws per coalition evaluation (default `2000`).
    pub n_samples: usize,
    /// Number of Shapley permutations for $p > 5$ (default `200`).
    pub n_permutations: usize,
    /// Optional Benjamini–Hochberg FDR threshold $\alpha \in (0, 1)$ to screen unchanged mechanisms.
    pub fdr_alpha: Option<f64>,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for DistributionChangeConfig {
    fn default() -> Self {
        Self {
            metric: DistributionChangeMetric::MeanDiff,
            n_samples: 2_000,
            n_permutations: 200,
            fdr_alpha: None,
            seed: 42,
        }
    }
}

impl DistributionChangeConfig {
    /// Create a fluent [`DistributionChangeConfigBuilder`].
    #[must_use]
    pub fn builder() -> DistributionChangeConfigBuilder {
        DistributionChangeConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        if self.n_samples < 10 {
            return Err(SoError::InvalidInput(format!(
                "DistributionChangeConfig::n_samples must be >= 10, got {}",
                self.n_samples
            )));
        }
        if self.n_permutations == 0 {
            return Err(SoError::InvalidInput(
                "DistributionChangeConfig::n_permutations must be >= 1".to_owned(),
            ));
        }
        if let Some(a) = self.fdr_alpha {
            validate_alpha("DistributionChangeConfig::fdr_alpha", a)?;
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`DistributionChangeConfig`].
#[derive(Debug, Clone, Default)]
pub struct DistributionChangeConfigBuilder {
    config: DistributionChangeConfig,
}

impl DistributionChangeConfigBuilder {
    /// Set distribution discrepancy metric.
    #[must_use]
    pub fn with_metric(mut self, metric: DistributionChangeMetric) -> Self {
        self.config.metric = metric;
        self
    }

    /// Set Monte Carlo sample size per coalition.
    #[must_use]
    pub fn with_n_samples(mut self, n_samples: usize) -> Self {
        self.config.n_samples = n_samples;
        self
    }

    /// Set number of Shapley permutations for $p > 5$.
    #[must_use]
    pub fn with_n_permutations(mut self, n_permutations: usize) -> Self {
        self.config.n_permutations = n_permutations;
        self
    }

    /// Enable optional BH-FDR mechanism-change screening at level `alpha`.
    #[must_use]
    pub fn with_fdr_alpha(mut self, fdr_alpha: Option<f64>) -> Self {
        self.config.fdr_alpha = fdr_alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for DistributionChangeConfigBuilder {
    type Config = DistributionChangeConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Local Benjamini–Hochberg step-up FDR $q$-value adjustment (zero `so-stats` dependency).
fn bh_fdr_adjust(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));
    let mf = m as f64;
    let mut q_sorted = vec![1.0_f64; m];
    let mut running_min = 1.0_f64;
    for rank_rev in (0..m).rev() {
        let rank = (rank_rev + 1) as f64;
        let cand = (p_values[order[rank_rev]] * mf / rank).min(1.0);
        running_min = running_min.min(cand);
        q_sorted[rank_rev] = running_min.clamp(0.0, 1.0);
    }
    let mut out = vec![1.0_f64; m];
    for (pos, &orig) in order.iter().enumerate() {
        out[orig] = q_sorted[pos];
    }
    out
}

/// Two-sample normal-approximated mechanism change test (compares mean/variance of residuals
/// or linear coefficients/discrete distributions) returning a p-value in `[0, 1]`.
fn mechanism_change_p_value(m_old: &CausalMechanism, m_new: &CausalMechanism) -> f64 {
    // If linear slopes changed materially, include direct parameter shift signal.
    if let (
        CausalMechanism::LinearAdditive {
            intercept: b0_a,
            coef: c_a,
            residuals: r_a,
        },
        CausalMechanism::LinearAdditive {
            intercept: b0_b,
            coef: c_b,
            residuals: r_b,
        },
    ) = (m_old, m_new)
    {
        let n1 = r_a.len().max(1) as f64;
        let n2 = r_b.len().max(1) as f64;
        let v1 = sample_var_slice(r_a).max(1e-12);
        let v2 = sample_var_slice(r_b).max(1e-12);
        let param_diff2 = (b0_a - b0_b).powi(2)
            + c_a
                .iter()
                .zip(c_b.iter())
                .map(|(&x, &y)| (x - y).powi(2))
                .sum::<f64>();
        let se_param = (v1 / n1 + v2 / n2).sqrt();
        let z_param = param_diff2.sqrt() / se_param;
        let z_var =
            ((v1 - v2).abs()) / ((2.0 * v1 * v1 / n1 + 2.0 * v2 * v2 / n2).sqrt().max(1e-12));
        let z = z_param.max(z_var);
        return erfc(z * FRAC_1_SQRT_2).clamp(0.0, 1.0);
    }

    if let (Some(a), Some(b)) = (m_old.residual_values(), m_new.residual_values()) {
        let n1 = a.len().max(1) as f64;
        let n2 = b.len().max(1) as f64;
        let mu1 = a.iter().sum::<f64>() / n1;
        let mu2 = b.iter().sum::<f64>() / n2;
        let v1 = sample_var_slice(a).max(1e-12);
        let v2 = sample_var_slice(b).max(1e-12);
        let z_mean = (mu1 - mu2).abs() / (v1 / n1 + v2 / n2).sqrt();
        let z_var = (v1 - v2).abs() / ((2.0 * v1 * v1 / n1 + 2.0 * v2 * v2 / n2).sqrt().max(1e-12));
        return erfc(z_mean.max(z_var) * FRAC_1_SQRT_2).clamp(0.0, 1.0);
    }

    // Discrete fallback: L1 distance scaled by sqrt(n).
    if let (
        CausalMechanism::ConditionalDiscrete {
            marginal_probs: p1, ..
        },
        CausalMechanism::ConditionalDiscrete {
            marginal_probs: p2, ..
        },
    ) = (m_old, m_new)
    {
        let diff: f64 = p1.iter().zip(p2.iter()).map(|(&a, &b)| (a - b).abs()).sum();
        return erfc((diff * 10.0) * FRAC_1_SQRT_2).clamp(0.0, 1.0);
    }
    0.0
}

fn sample_var_slice(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    let mu = v.iter().sum::<f64>() / nf;
    v.iter()
        .map(|&x| {
            let d = x - mu;
            d * d
        })
        .sum::<f64>()
        / ((n - 1) as f64)
}

/// 1D Wang–Kulkarni–Verdú (2009) 1-NN KL divergence estimator $D_{\text{KL}}(P \| Q)$
/// on continuous samples `(p_vals, q_vals)` after dropping exact cross-sample ties.
fn kl_1d_continuous_knn(p_vals: &[f64], q_vals: &[f64]) -> f64 {
    if p_vals.len() < 3 || q_vals.len() < 2 {
        return 0.0;
    }
    let mut ps = p_vals.to_vec();
    let mut qs = q_vals.to_vec();
    ps.sort_by(f64::total_cmp);
    qs.sort_by(f64::total_cmp);
    let n = ps.len();
    let m = qs.len();

    let mut log_ratio_sum = 0.0_f64;
    let mut used = 0usize;
    for i in 0..n {
        let x = ps[i];
        // Nearest neighbor in P \ {i}.
        let mut rho = f64::INFINITY;
        if i > 0 {
            rho = rho.min((x - ps[i - 1]).abs());
        }
        if i + 1 < n {
            rho = rho.min((ps[i + 1] - x).abs());
        }
        if rho <= 1e-15 {
            continue;
        }
        // Nearest neighbor in Q via binary search.
        let pos = qs.partition_point(|&v| v < x);
        let mut nu = f64::INFINITY;
        if pos < m {
            nu = nu.min((qs[pos] - x).abs());
        }
        if pos > 0 {
            nu = nu.min((x - qs[pos - 1]).abs());
        }
        if nu <= 1e-15 {
            // Exact cross-sample tie: drop per WKV tie guard.
            continue;
        }
        log_ratio_sum += (nu / rho).ln();
        used += 1;
    }
    if used == 0 {
        return 0.0;
    }
    let kl = log_ratio_sum / (used as f64) + ((m as f64) / ((n - 1) as f64)).ln();
    kl.max(0.0)
}

/// Discrete Laplace-smoothed KL divergence $\sum_c \hat{p}_{\text{old}}(c) \ln(\hat{p}_{\text{old}}(c)/\hat{p}_S(c))$.
fn kl_discrete_laplace(p_vals: &[f64], q_vals: &[f64]) -> f64 {
    let mut cats = BTreeSet::new();
    for &v in p_vals.iter().chain(q_vals.iter()) {
        cats.insert(v.round() as i64);
    }
    let k = cats.len().max(1) as f64;
    let mut cnt_p: BTreeMap<i64, usize> = BTreeMap::new();
    let mut cnt_q: BTreeMap<i64, usize> = BTreeMap::new();
    for &v in p_vals {
        *cnt_p.entry(v.round() as i64).or_insert(0) += 1;
    }
    for &v in q_vals {
        *cnt_q.entry(v.round() as i64).or_insert(0) += 1;
    }
    let np = (p_vals.len() as f64) + k;
    let nq = (q_vals.len() as f64) + k;
    let mut kl = 0.0_f64;
    for c in cats {
        let pp = ((cnt_p.get(&c).copied().unwrap_or(0) as f64) + 1.0) / np;
        let pq = ((cnt_q.get(&c).copied().unwrap_or(0) as f64) + 1.0) / nq;
        kl += pp * (pp / pq).ln();
    }
    kl.max(0.0)
}

/// Attribute a distributional shift in `target` between `scm_old` and `scm_new` (sharing the
/// same causal DAG) to individual causal mechanism changes via Budhathoki et al. (2021)
/// mechanism-swap Shapley attribution.
///
/// # Errors
///
/// Returns [`SoError`] if either SCM is unfitted, graphs differ, or config is invalid.
pub fn distribution_change_attribution(
    scm_old: &StructuralCausalModel,
    scm_new: &StructuralCausalModel,
    target: &str,
    config: &DistributionChangeConfig,
) -> SoResult<GcmAttributionResult> {
    config.validate()?;
    let m_old = scm_old.require_fitted()?;
    let m_new = scm_new.require_fitted()?;
    if scm_old.topo_order != scm_new.topo_order || scm_old.parent_indices != scm_new.parent_indices
    {
        return Err(SoError::InvalidInput(
            "distribution_change_attribution: scm_old and scm_new must share the same DAG structure"
                .to_owned(),
        ));
    }

    let (target_idx, all_players) = scm_old.ancestor_chain(target)?;
    let d = scm_old.topo_order.len();
    let is_discrete = matches!(
        m_old[target_idx],
        CausalMechanism::ConditionalDiscrete { .. }
    );

    // Optional BH-FDR screening of unchanged mechanisms.
    let (active_players, mech_p, mech_q) = if let Some(fdr_alpha) = config.fdr_alpha {
        let raw_p: Vec<f64> = all_players
            .iter()
            .map(|&idx| mechanism_change_p_value(&m_old[idx], &m_new[idx]))
            .collect();
        let adj_q = bh_fdr_adjust(&raw_p);
        let mut p_map = BTreeMap::new();
        let mut q_map = BTreeMap::new();
        let mut kept = Vec::new();
        for ((&idx, &pv), &qv) in all_players.iter().zip(raw_p.iter()).zip(adj_q.iter()) {
            p_map.insert(scm_old.topo_order[idx].clone(), pv);
            q_map.insert(scm_old.topo_order[idx].clone(), qv);
            if qv <= fdr_alpha {
                kept.push(idx);
            }
        }
        (kept, Some(p_map), Some(q_map))
    } else {
        (all_players.clone(), None, None)
    };

    let n_s = config.n_samples;
    let no_int = vec![None; d];

    // Pre-draw common noise streams for old and new mechanisms across n_samples (variance reduction).
    let mut rng_old = SoRng::seed(config.seed);
    let mut rng_new = SoRng::seed(config.seed.wrapping_add(777));
    let mut noise_old = vec![vec![0.0_f64; d]; n_s];
    let mut noise_new = vec![vec![0.0_f64; d]; n_s];
    for s in 0..n_s {
        for j in 0..d {
            noise_old[s][j] = m_old[j].draw_noise(&mut rng_old);
            noise_new[s][j] = m_new[j].draw_noise(&mut rng_new);
        }
    }

    let sample_target_for_mask = |use_new: &[bool]| -> SoResult<Vec<f64>> {
        let mut y_out = Vec::with_capacity(n_s);
        let mut vals = vec![0.0_f64; d];
        let mut pa_buf = Vec::new();
        for s in 0..n_s {
            for idx in 0..d {
                if let Some(v) = no_int[idx] {
                    vals[idx] = v;
                    continue;
                }
                pa_buf.clear();
                for &p_idx in &scm_old.parent_indices[idx] {
                    pa_buf.push(vals[p_idx]);
                }
                vals[idx] = if use_new[idx] {
                    m_new[idx].evaluate(&pa_buf, noise_new[s][idx])?
                } else {
                    m_old[idx].evaluate(&pa_buf, noise_old[s][idx])?
                };
            }
            y_out.push(vals[target_idx]);
        }
        Ok(y_out)
    };

    let y_old = sample_target_for_mask(&vec![false; d])?;
    let mean_old = y_old.iter().sum::<f64>() / (n_s as f64);
    let var_old = sample_var_slice(&y_old);

    let p_act = active_players.len();
    let (phi_act, v_empty, v_full) = compute_shapley(
        p_act,
        config.n_permutations,
        config.seed.wrapping_add(13),
        |mask| {
            let mut use_new = vec![false; d];
            let mut any_new = false;
            for (&node_idx, &swapped) in active_players.iter().zip(mask.iter()) {
                use_new[node_idx] = swapped;
                if swapped {
                    any_new = true;
                }
            }
            if !any_new {
                return Ok(0.0);
            }
            let y_s = sample_target_for_mask(&use_new)?;
            let val = match config.metric {
                DistributionChangeMetric::MeanDiff => {
                    let mean_s = y_s.iter().sum::<f64>() / (n_s as f64);
                    mean_s - mean_old
                }
                DistributionChangeMetric::VarianceDiff => sample_var_slice(&y_s) - var_old,
                DistributionChangeMetric::KlDivergence => {
                    if is_discrete {
                        kl_discrete_laplace(&y_old, &y_s)
                    } else {
                        kl_1d_continuous_knn(&y_old, &y_s)
                    }
                }
            };
            Ok(val)
        },
    )?;

    let mut attributions = BTreeMap::new();
    for &idx in &all_players {
        attributions.insert(scm_old.topo_order[idx].clone(), 0.0);
    }
    for (&idx, &val) in active_players.iter().zip(phi_act.iter()) {
        attributions.insert(scm_old.topo_order[idx].clone(), val);
    }

    Ok(GcmAttributionResult {
        method: "distribution_change".to_owned(),
        target: target.to_owned(),
        attributions,
        total_value: v_full - v_empty,
        baseline_value: v_empty,
        mechanism_p_values: mech_p,
        mechanism_q_values: mech_q,
    })
}

// ============================================================================
// 5. intrinsic_causal_influence (Janzing et al. 2020)
// ============================================================================

/// Uncertainty metric decomposed by [`intrinsic_causal_influence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntrinsicMetric {
    /// Decompose target variance $\operatorname{Var}(Y)$ across upstream noises ($\sum_j \phi_j = \operatorname{Var}(Y)$, default).
    #[default]
    Variance,
    /// Decompose discrete Shannon entropy $H(Y)$ across upstream noises ($\sum_j \phi_j = H(Y)$).
    Entropy,
}

/// Configuration for [`intrinsic_causal_influence`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntrinsicInfluenceConfig {
    /// Target uncertainty metric (`Variance` or `Entropy`).
    pub metric: IntrinsicMetric,
    /// Number of outer baseline noise draws $B_{\text{base}}$ (default `200`).
    pub n_base: usize,
    /// Number of inner randomization noise draws $B_{\text{rand}}$ (default `100`).
    pub n_rand: usize,
    /// Number of Shapley permutations for $p > 5$ (default `200`).
    pub n_permutations: usize,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for IntrinsicInfluenceConfig {
    fn default() -> Self {
        Self {
            metric: IntrinsicMetric::Variance,
            n_base: 200,
            n_rand: 100,
            n_permutations: 200,
            seed: 42,
        }
    }
}

impl IntrinsicInfluenceConfig {
    /// Create a fluent [`IntrinsicInfluenceConfigBuilder`].
    #[must_use]
    pub fn builder() -> IntrinsicInfluenceConfigBuilder {
        IntrinsicInfluenceConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        if self.n_base < 4 {
            return Err(SoError::InvalidInput(format!(
                "IntrinsicInfluenceConfig::n_base must be >= 4, got {}",
                self.n_base
            )));
        }
        if self.n_rand < 2 {
            return Err(SoError::InvalidInput(format!(
                "IntrinsicInfluenceConfig::n_rand must be >= 2, got {}",
                self.n_rand
            )));
        }
        if self.n_permutations == 0 {
            return Err(SoError::InvalidInput(
                "IntrinsicInfluenceConfig::n_permutations must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`IntrinsicInfluenceConfig`].
#[derive(Debug, Clone, Default)]
pub struct IntrinsicInfluenceConfigBuilder {
    config: IntrinsicInfluenceConfig,
}

impl IntrinsicInfluenceConfigBuilder {
    /// Set target uncertainty metric (`Variance` or `Entropy`).
    #[must_use]
    pub fn with_metric(mut self, metric: IntrinsicMetric) -> Self {
        self.config.metric = metric;
        self
    }

    /// Set outer baseline noise draw count $B_{\text{base}}$.
    #[must_use]
    pub fn with_n_base(mut self, n_base: usize) -> Self {
        self.config.n_base = n_base;
        self
    }

    /// Set inner randomization noise draw count $B_{\text{rand}}$.
    #[must_use]
    pub fn with_n_rand(mut self, n_rand: usize) -> Self {
        self.config.n_rand = n_rand;
        self
    }

    /// Set number of Shapley permutations for $p > 5$.
    #[must_use]
    pub fn with_n_permutations(mut self, n_permutations: usize) -> Self {
        self.config.n_permutations = n_permutations;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for IntrinsicInfluenceConfigBuilder {
    type Config = IntrinsicInfluenceConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Compute Janzing et al. (2020) Intrinsic Causal Influence of each node in
/// $\mathrm{Anc}(\text{target}) \cup \{\text{target}\}$ on `target`, decomposing
/// $\operatorname{Var}(Y)$ (`Variance`) or $H(Y)$ (`Entropy`).
///
/// # Errors
///
/// Returns [`SoError`] on unfitted SCM, invalid config, or unknown target node.
pub fn intrinsic_causal_influence(
    scm: &StructuralCausalModel,
    target: &str,
    config: &IntrinsicInfluenceConfig,
) -> SoResult<GcmAttributionResult> {
    config.validate()?;
    let mechs = scm.require_fitted()?;
    let (target_idx, players) = scm.ancestor_chain(target)?;
    let d = scm.topo_order.len();
    let n_base = config.n_base;
    let n_rand = config.n_rand;
    let no_int = vec![None; d];

    let mut rng = SoRng::seed(config.seed);
    let mut u_base = vec![vec![0.0_f64; d]; n_base];
    for row in &mut u_base {
        for j in 0..d {
            row[j] = mechs[j].draw_noise(&mut rng);
        }
    }
    let mut u_rand = vec![vec![0.0_f64; d]; n_rand];
    for row in &mut u_rand {
        for j in 0..d {
            row[j] = mechs[j].draw_noise(&mut rng);
        }
    }

    let p = players.len();
    let mut u_buf = vec![0.0_f64; d];
    let (phi, v_empty, v_full) = compute_shapley(
        p,
        config.n_permutations,
        config.seed.wrapping_add(29),
        |mask| {
            let mut in_s = vec![false; d];
            let mut n_fixed = 0usize;
            for (&node_idx, &is_fixed) in players.iter().zip(mask.iter()) {
                in_s[node_idx] = is_fixed;
                if is_fixed {
                    n_fixed += 1;
                }
            }

            match config.metric {
                IntrinsicMetric::Variance => {
                    if n_fixed == 0 {
                        return Ok(0.0);
                    }
                    let mut cond_means = Vec::with_capacity(n_base);
                    if n_fixed == p {
                        for base_row in &u_base {
                            let vals = scm.propagate_one(mechs, base_row, &no_int)?;
                            cond_means.push(vals[target_idx]);
                        }
                    } else {
                        for base_row in &u_base {
                            let mut sum_y = 0.0_f64;
                            for rand_row in &u_rand {
                                for (j, slot) in u_buf.iter_mut().enumerate() {
                                    *slot = if in_s[j] { base_row[j] } else { rand_row[j] };
                                }
                                let vals = scm.propagate_one(mechs, &u_buf, &no_int)?;
                                sum_y += vals[target_idx];
                            }
                            cond_means.push(sum_y / (n_rand as f64));
                        }
                    }
                    let nf = n_base as f64;
                    let mu = cond_means.iter().sum::<f64>() / nf;
                    let pop_var = cond_means
                        .iter()
                        .map(|&m| {
                            let diff = m - mu;
                            diff * diff
                        })
                        .sum::<f64>()
                        / nf;
                    Ok(pop_var)
                }
                IntrinsicMetric::Entropy => {
                    if n_fixed == p {
                        return Ok(0.0);
                    }
                    let mut sum_h = 0.0_f64;
                    for base_row in &u_base {
                        let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
                        for rand_row in &u_rand {
                            for (j, slot) in u_buf.iter_mut().enumerate() {
                                *slot = if in_s[j] { base_row[j] } else { rand_row[j] };
                            }
                            let vals = scm.propagate_one(mechs, &u_buf, &no_int)?;
                            *counts.entry(vals[target_idx].round() as i64).or_insert(0) += 1;
                        }
                        let rf = n_rand as f64;
                        let mut h_b = 0.0_f64;
                        for &cnt in counts.values() {
                            if cnt > 0 {
                                let prob = (cnt as f64) / rf;
                                h_b -= prob * prob.ln();
                            }
                        }
                        sum_h += h_b;
                    }
                    Ok(-sum_h / (n_base as f64))
                }
            }
        },
    )?;

    let mut attributions = BTreeMap::new();
    for (&node_idx, &val) in players.iter().zip(phi.iter()) {
        attributions.insert(scm.topo_order[node_idx].clone(), val);
    }

    Ok(GcmAttributionResult {
        method: "intrinsic_influence".to_owned(),
        target: target.to_owned(),
        attributions,
        total_value: v_full - v_empty,
        baseline_value: v_empty,
        mechanism_p_values: None,
        mechanism_q_values: None,
    })
}
