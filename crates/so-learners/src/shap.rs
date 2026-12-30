//! Exact TreeSHAP interpretability (`Linear`, `PathDependent`, `Interventional`, and pairwise
//! interaction matrices) backed by `arborsum-shap` with lossless per-channel `TargetConditioner`
//! rescaling preserving local accuracy (efficiency) and interaction symmetry across every tree
//! learner in `so-learners`.

use arborsum_core::{ParallelismConfig, ThreadPool, TreeEnsemble};
use arborsum_shap::{
    InterventionalTreeShapExplainer as ArborInterventionalExplainer,
    TreeShapAlgorithm as ArborShapAlgorithm, TreeShapConfig as ArborShapConfig,
    TreeShapExplainer as ArborShapExplainer,
};
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_linalg::{Mat, MatRef};

use crate::arbor::{ShapChannelScale, arbor_err, arbor_threads, feature_block};
use crate::forest::{RandomForestClassifier, RandomForestRegressor};
use crate::gbdt::{HistGbdtClassifier, HistGbdtRegressor};
use crate::survival_gbdt::HistGbdtSurvival;
use crate::utils::validate_predict_x_with_policy;

/// TreeSHAP algorithm selector for [`TreeShapExplainer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeShapAlgorithm {
    /// Automatically selects `PathDependent` for trivial ensembles (`max_depth <= 1`) and
    /// exact $O(T L \lceil D / 2 \rceil)$ Gauss-Legendre `Linear` TreeSHAP for `max_depth >= 2`.
    #[default]
    Auto,
    /// Exact $O(T L \lceil D / 2 \rceil)$ Gauss-Legendre Quadrature Linear TreeSHAP ($\kappa = 1.0$).
    Linear,
    /// Exact $O(T L D^2)$ division-free unscaled-polynomial Path-Dependent TreeSHAP.
    PathDependent,
}

impl TreeShapAlgorithm {
    #[inline]
    fn to_arbor(self) -> ArborShapAlgorithm {
        match self {
            Self::Auto => ArborShapAlgorithm::Auto,
            Self::Linear => ArborShapAlgorithm::Linear,
            Self::PathDependent => ArborShapAlgorithm::PathDependent,
        }
    }
}

/// Per-sample SHAP feature attributions and per-output expected base values.
///
/// `values` is stored in row-major `[n_rows, num_outputs, n_features]` order so sample `r`,
/// output channel `k`, and feature `j` sits at `((r * num_outputs + k) * n_features) + j`.
/// Every `(r, k)` satisfies exact local accuracy (efficiency):
/// $$\phi_{0, k} + \sum_{j=0}^{p-1} \phi_{j, k}(x_r) = \hat{f}_{\text{raw}, k}(x_r).$$
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeShapValues {
    /// Row-major SHAP attributions of shape `[n_rows, num_outputs, n_features]`.
    pub values: Vec<f64>,
    /// Expected raw baseline prediction $\phi_{0, k}$ for each output channel `k in 0..num_outputs`.
    pub base_values: Vec<f64>,
    /// Number of explained samples.
    pub n_rows: usize,
    /// Number of input features.
    pub n_features: usize,
    /// Number of model outputs per sample (`1` for scalar models, `K` for multi-output models).
    pub num_outputs: usize,
}

impl TreeShapValues {
    /// Extract the `(n_rows, n_features)` attribution matrix for output channel `output_idx`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `output_idx >= self.num_outputs`.
    pub fn output_matrix(&self, output_idx: usize) -> SoResult<Mat<f64>> {
        if output_idx >= self.num_outputs {
            return Err(SoError::InvalidInput(format!(
                "TreeShapValues::output_matrix: output_idx {output_idx} >= num_outputs ({})",
                self.num_outputs
            )));
        }
        let k = self.num_outputs;
        let p = self.n_features;
        Ok(Mat::from_fn(self.n_rows, p, |r, j| {
            self.values[(r * k + output_idx) * p + j]
        }))
    }

    /// Borrow the length-`n_features` attribution slice for sample `row` and output `output_idx`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `row >= self.n_rows` or `output_idx >= self.num_outputs`.
    pub fn row_slice(&self, row: usize, output_idx: usize) -> SoResult<&[f64]> {
        if row >= self.n_rows || output_idx >= self.num_outputs {
            return Err(SoError::InvalidInput(format!(
                "TreeShapValues::row_slice: index ({row}, {output_idx}) out of bounds for ({}, {})",
                self.n_rows, self.num_outputs
            )));
        }
        let start = (row * self.num_outputs + output_idx) * self.n_features;
        Ok(&self.values[start..start + self.n_features])
    }
}

/// Per-sample symmetric $p \times p$ SHAP pairwise interaction matrices and expected base values.
///
/// `values` is stored in row-major `[n_rows, num_outputs, n_features, n_features]` order.
/// Every `(r, k)` satisfies:
/// - Exact symmetry: $\Phi_{a, b, k}(x_r) = \Phi_{b, a, k}(x_r)$;
/// - Marginal row-sum recovery: $\sum_{b=0}^{p-1} \Phi_{a, b, k}(x_r) = \phi_{a, k}(x_r)$;
/// - Grand-sum efficiency: $\phi_{0, k} + \sum_{a, b} \Phi_{a, b, k}(x_r) = \hat{f}_{\text{raw}, k}(x_r)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeShapInteractions {
    /// Row-major interaction values of shape `[n_rows, num_outputs, n_features, n_features]`.
    pub values: Vec<f64>,
    /// Expected raw baseline prediction $\phi_{0, k}$ for each output channel `k in 0..num_outputs`.
    pub base_values: Vec<f64>,
    /// Number of explained samples.
    pub n_rows: usize,
    /// Number of input features.
    pub n_features: usize,
    /// Number of model outputs per sample.
    pub num_outputs: usize,
}

impl TreeShapInteractions {
    /// Extract the symmetric `(n_features, n_features)` interaction matrix for `(row, output_idx)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `row >= self.n_rows` or `output_idx >= self.num_outputs`.
    pub fn row_matrix(&self, row: usize, output_idx: usize) -> SoResult<Mat<f64>> {
        if row >= self.n_rows || output_idx >= self.num_outputs {
            return Err(SoError::InvalidInput(format!(
                "TreeShapInteractions::row_matrix: index ({row}, {output_idx}) out of bounds for ({}, {})",
                self.n_rows, self.num_outputs
            )));
        }
        let p = self.n_features;
        let base = (row * self.num_outputs + output_idx) * (p * p);
        Ok(Mat::from_fn(p, p, |a, b| self.values[base + a * p + b]))
    }
}

/// Rescale raw `arborsum-shap` `[n_rows, num_outputs, p + 1]` attributions (stripping the trailing
/// bias column) into `[n_rows, num_outputs, p]` user-facing attributions + rescaled `base_values`.
fn unpack_and_scale_shap(
    raw: &[f64],
    base_values: &[f64],
    channels: &[ShapChannelScale],
    n_rows: usize,
    n_features: usize,
    num_outputs: usize,
) -> SoResult<TreeShapValues> {
    let total_elems = n_rows
        .checked_mul(num_outputs)
        .and_then(|v| v.checked_mul(n_features))
        .ok_or_else(|| {
            SoError::InvalidInput("TreeShapValues: output size overflows usize".to_owned())
        })?;
    let mut values = Vec::with_capacity(total_elems);
    let in_stride = n_features + 1;
    for r in 0..n_rows {
        for (k, &ch) in channels.iter().enumerate().take(num_outputs) {
            let in_base = (r * num_outputs + k) * in_stride;
            let slice = &raw[in_base..in_base + n_features];
            if ch.pow2_exp == 0 {
                values.extend_from_slice(slice);
            } else {
                for &v in slice {
                    let sv = ch.scale_attribution(v);
                    if !sv.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "TreeSHAP attribution overflowed finite f64 range during rescaling"
                                .to_owned(),
                        ));
                    }
                    values.push(sv);
                }
            }
        }
    }
    Ok(TreeShapValues {
        values,
        base_values: base_values.to_vec(),
        n_rows,
        n_features,
        num_outputs,
    })
}

/// Rescale raw `arborsum-shap` `[n_rows, num_outputs, p*p + 1]` pairwise interactions (stripping
/// the trailing bias term) into `[n_rows, num_outputs, p, p]`.
fn unpack_and_scale_interactions(
    raw: &[f64],
    base_values: &[f64],
    channels: &[ShapChannelScale],
    n_rows: usize,
    n_features: usize,
    num_outputs: usize,
) -> SoResult<TreeShapInteractions> {
    let p_sq = n_features.checked_mul(n_features).ok_or_else(|| {
        SoError::InvalidInput("TreeShapInteractions: n_features^2 overflows usize".to_owned())
    })?;
    let total_elems = n_rows
        .checked_mul(num_outputs)
        .and_then(|v| v.checked_mul(p_sq))
        .ok_or_else(|| {
            SoError::InvalidInput("TreeShapInteractions: output size overflows usize".to_owned())
        })?;
    let mut values = Vec::with_capacity(total_elems);
    let in_stride = p_sq + 1;
    for r in 0..n_rows {
        for (k, &ch) in channels.iter().enumerate().take(num_outputs) {
            let in_base = (r * num_outputs + k) * in_stride;
            let slice = &raw[in_base..in_base + p_sq];
            if ch.pow2_exp == 0 {
                values.extend_from_slice(slice);
            } else {
                for &v in slice {
                    let sv = ch.scale_attribution(v);
                    if !sv.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "TreeSHAP interaction overflowed finite f64 range during rescaling"
                                .to_owned(),
                        ));
                    }
                    values.push(sv);
                }
            }
        }
    }
    Ok(TreeShapInteractions {
        values,
        base_values: base_values.to_vec(),
        n_rows,
        n_features,
        num_outputs,
    })
}

fn scale_expected_values(
    raw_expected: &[f64],
    channels: &[ShapChannelScale],
) -> SoResult<Vec<f64>> {
    let mut out = Vec::with_capacity(raw_expected.len());
    for (&ev, &ch) in raw_expected.iter().zip(channels.iter()) {
        let scaled = ch.scale_base_value(ev);
        if !scaled.is_finite() {
            return Err(SoError::NumericalInstability(
                "TreeSHAP expected base value overflowed finite f64 range".to_owned(),
            ));
        }
        out.push(scaled);
    }
    Ok(out)
}

/// Exact Path-Dependent and Gauss-Legendre Linear TreeSHAP explainer with pairwise interactions.
#[derive(Debug, Clone)]
pub struct TreeShapExplainer {
    inner: ArborShapExplainer,
    algorithm: TreeShapAlgorithm,
    channels: Vec<ShapChannelScale>,
    base_values: Vec<f64>,
    allow_nan_features: bool,
    categorical_mask: Vec<bool>,
}

impl TreeShapExplainer {
    fn build_from_parts(
        context: &str,
        ensemble: &TreeEnsemble,
        channels: Vec<ShapChannelScale>,
        allow_nan_features: bool,
        categorical_mask: Vec<bool>,
        algorithm: TreeShapAlgorithm,
        background: Option<MatRef<'_, f64>>,
    ) -> SoResult<Self> {
        let threads = arbor_threads();
        let cfg = ArborShapConfig::new()
            .with_algorithm(algorithm.to_arbor())
            .with_threads(threads);
        let inner = if let Some(bg) = background {
            if bg.nrows() == 0 {
                return Err(SoError::InsufficientObservations {
                    context: context.to_owned(),
                    required: 1,
                    actual: 0,
                });
            }
            validate_predict_x_with_policy(
                context,
                bg,
                ensemble.n_features(),
                allow_nan_features,
                Some(&categorical_mask),
            )?;
            let mut scratch = Vec::new();
            let block = feature_block(context, bg, None, &mut scratch)?;
            let pool = ThreadPool::new(threads).map_err(|e| arbor_err(context, e))?;
            ArborShapExplainer::from_background_cover(ensemble, block, cfg, &pool)
                .map_err(|e| arbor_err(context, e))?
        } else {
            ArborShapExplainer::new(ensemble, cfg).map_err(|e| arbor_err(context, e))?
        };
        let base_values = scale_expected_values(inner.expected_values(), &channels)?;
        Ok(Self {
            inner,
            algorithm,
            channels,
            base_values,
            allow_nan_features,
            categorical_mask,
        })
    }

    /// Compile an exact TreeSHAP explainer for a fitted [`HistGbdtRegressor`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if the underlying ensemble lacks valid cover metadata.
    pub fn from_gbdt_regressor(
        model: &HistGbdtRegressor,
        algorithm: TreeShapAlgorithm,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "TreeShapExplainer::from_gbdt_regressor",
            model.ensemble(),
            model.shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
            algorithm,
            None,
        )
    }

    /// Compile an exact TreeSHAP explainer for a fitted [`HistGbdtRegressor`] using empirical
    /// cover calibration routed from `background`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `background` dimensions or entries.
    pub fn from_gbdt_regressor_with_background(
        model: &HistGbdtRegressor,
        background: MatRef<'_, f64>,
        algorithm: TreeShapAlgorithm,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "TreeShapExplainer::from_gbdt_regressor_with_background",
            model.ensemble(),
            model.shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
            algorithm,
            Some(background),
        )
    }

    /// Compile an exact TreeSHAP explainer for a fitted [`HistGbdtClassifier`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if the underlying ensemble lacks valid cover metadata.
    pub fn from_gbdt_classifier(
        model: &HistGbdtClassifier,
        algorithm: TreeShapAlgorithm,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "TreeShapExplainer::from_gbdt_classifier",
            model.ensemble(),
            model.shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
            algorithm,
            None,
        )
    }

    /// Compile an exact TreeSHAP explainer for a fitted [`HistGbdtClassifier`] using empirical
    /// cover calibration routed from `background`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `background` dimensions or entries.
    pub fn from_gbdt_classifier_with_background(
        model: &HistGbdtClassifier,
        background: MatRef<'_, f64>,
        algorithm: TreeShapAlgorithm,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "TreeShapExplainer::from_gbdt_classifier_with_background",
            model.ensemble(),
            model.shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
            algorithm,
            Some(background),
        )
    }

    /// Compile an exact TreeSHAP explainer for a fitted [`HistGbdtSurvival`] (`Cox` or `Aft`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if the underlying ensemble lacks valid cover metadata.
    pub fn from_gbdt_survival(
        model: &HistGbdtSurvival,
        algorithm: TreeShapAlgorithm,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "TreeShapExplainer::from_gbdt_survival",
            model.ensemble(),
            HistGbdtSurvival::shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
            algorithm,
            None,
        )
    }

    /// Compile an exact TreeSHAP explainer for a fitted [`HistGbdtSurvival`] using empirical
    /// cover calibration routed from `background`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `background` dimensions or entries.
    pub fn from_gbdt_survival_with_background(
        model: &HistGbdtSurvival,
        background: MatRef<'_, f64>,
        algorithm: TreeShapAlgorithm,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "TreeShapExplainer::from_gbdt_survival_with_background",
            model.ensemble(),
            HistGbdtSurvival::shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
            algorithm,
            Some(background),
        )
    }

    /// Compile an exact TreeSHAP explainer for a fitted [`RandomForestRegressor`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if the underlying ensemble lacks valid cover metadata.
    pub fn from_random_forest_regressor(
        model: &RandomForestRegressor,
        algorithm: TreeShapAlgorithm,
    ) -> SoResult<Self> {
        let ens = model.ensemble();
        let channels = vec![ShapChannelScale::from_affine(model.cond()); ens.num_outputs()];
        Self::build_from_parts(
            "TreeShapExplainer::from_random_forest_regressor",
            ens,
            channels,
            false,
            vec![false; ens.n_features()],
            algorithm,
            None,
        )
    }

    /// Compile an exact TreeSHAP explainer for a fitted [`RandomForestClassifier`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if the underlying ensemble lacks valid cover metadata.
    pub fn from_random_forest_classifier(
        model: &RandomForestClassifier,
        algorithm: TreeShapAlgorithm,
    ) -> SoResult<Self> {
        let ens = model.ensemble();
        let channels = vec![ShapChannelScale::IDENTITY; ens.num_outputs()];
        Self::build_from_parts(
            "TreeShapExplainer::from_random_forest_classifier",
            ens,
            channels,
            false,
            vec![false; ens.n_features()],
            algorithm,
            None,
        )
    }

    /// Compute exact TreeSHAP main feature attributions for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch, invalid `NaN`/categorical inputs, or overflow.
    pub fn shap_values(&self, x: MatRef<'_, f64>) -> SoResult<TreeShapValues> {
        const CTX: &str = "TreeShapExplainer::shap_values";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.n_features(),
            self.allow_nan_features,
            Some(&self.categorical_mask),
        )?;
        let n = x.nrows();
        if n == 0 {
            return Ok(TreeShapValues {
                values: Vec::new(),
                base_values: self.base_values.clone(),
                n_rows: 0,
                n_features: self.n_features(),
                num_outputs: self.num_outputs(),
            });
        }
        let mut scratch = Vec::new();
        let block = feature_block(CTX, x, None, &mut scratch)?;
        let threads = arbor_threads();
        let pool = ThreadPool::new(threads).map_err(|e| arbor_err(CTX, e))?;
        let out_len = n
            .checked_mul(self.num_outputs())
            .and_then(|v| v.checked_mul(self.n_features() + 1))
            .ok_or_else(|| SoError::InvalidInput(format!("{CTX}: output size overflows usize")))?;
        let mut raw = vec![0.0_f64; out_len];
        self.inner
            .explain_block_into(block, &mut raw, &pool)
            .map_err(|e| arbor_err(CTX, e))?;
        unpack_and_scale_shap(
            &raw,
            &self.base_values,
            &self.channels,
            n,
            self.n_features(),
            self.num_outputs(),
        )
    }

    /// Compute exact symmetric $p \times p$ SHAP pairwise interaction matrices for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch, invalid `NaN`/categorical inputs, or overflow.
    pub fn shap_interaction_values(&self, x: MatRef<'_, f64>) -> SoResult<TreeShapInteractions> {
        const CTX: &str = "TreeShapExplainer::shap_interaction_values";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.n_features(),
            self.allow_nan_features,
            Some(&self.categorical_mask),
        )?;
        let n = x.nrows();
        if n == 0 {
            return Ok(TreeShapInteractions {
                values: Vec::new(),
                base_values: self.base_values.clone(),
                n_rows: 0,
                n_features: self.n_features(),
                num_outputs: self.num_outputs(),
            });
        }
        let mut scratch = Vec::new();
        let block = feature_block(CTX, x, None, &mut scratch)?;
        let p = self.n_features();
        let k = self.num_outputs();
        let per_out = p
            .checked_mul(p)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| SoError::InvalidInput(format!("{CTX}: p^2 + 1 overflows usize")))?;
        let out_len = n
            .checked_mul(k)
            .and_then(|v| v.checked_mul(per_out))
            .ok_or_else(|| SoError::InvalidInput(format!("{CTX}: output size overflows usize")))?;
        let mut raw = vec![0.0_f64; out_len];
        let threads = arbor_threads();
        if threads == 1 {
            self.inner
                .explain_interactions_block_seq_into(block, &mut raw)
                .map_err(|e| arbor_err(CTX, e))?;
        } else {
            let pool = ThreadPool::new(threads).map_err(|e| arbor_err(CTX, e))?;
            self.inner
                .explain_interactions_block_into(block, &mut raw, &pool)
                .map_err(|e| arbor_err(CTX, e))?;
        }
        unpack_and_scale_interactions(&raw, &self.base_values, &self.channels, n, p, k)
    }

    /// Expected raw prediction $\phi_{0, k}$ per output channel (length `num_outputs()`).
    #[must_use]
    pub fn base_values(&self) -> &[f64] {
        &self.base_values
    }

    /// Number of input features expected by the explained ensemble.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    /// Number of output channels per observation.
    #[must_use]
    pub fn num_outputs(&self) -> usize {
        self.inner.num_outputs()
    }

    /// Configured [`TreeShapAlgorithm`].
    #[must_use]
    pub fn algorithm(&self) -> TreeShapAlgorithm {
        self.algorithm
    }
}

/// Exact Interventional TreeSHAP explainer (Lundberg et al., Nature MI 2020 Algorithm 3)
/// evaluating $v_x(S) = \frac{1}{M}\sum_{m=1}^M f(x_S, z^{(m)}_{\setminus S})$ over a reference
/// background dataset.
#[derive(Debug, Clone)]
pub struct InterventionalTreeShapExplainer {
    inner: ArborInterventionalExplainer,
    channels: Vec<ShapChannelScale>,
    base_values: Vec<f64>,
    allow_nan_features: bool,
    categorical_mask: Vec<bool>,
}

impl InterventionalTreeShapExplainer {
    fn build_from_parts(
        context: &str,
        ensemble: &TreeEnsemble,
        background: MatRef<'_, f64>,
        channels: Vec<ShapChannelScale>,
        allow_nan_features: bool,
        categorical_mask: Vec<bool>,
    ) -> SoResult<Self> {
        if background.nrows() == 0 {
            return Err(SoError::InsufficientObservations {
                context: context.to_owned(),
                required: 1,
                actual: 0,
            });
        }
        validate_predict_x_with_policy(
            context,
            background,
            ensemble.n_features(),
            allow_nan_features,
            Some(&categorical_mask),
        )?;
        let mut scratch = Vec::new();
        let block = feature_block(context, background, None, &mut scratch)?;
        let threads = arbor_threads();
        let parallelism = ParallelismConfig::new().with_threads(threads);
        let inner = ArborInterventionalExplainer::new(ensemble, block, parallelism)
            .map_err(|e| arbor_err(context, e))?;
        let base_values = scale_expected_values(inner.expected_values(), &channels)?;
        Ok(Self {
            inner,
            channels,
            base_values,
            allow_nan_features,
            categorical_mask,
        })
    }

    /// Compile an exact interventional TreeSHAP explainer for [`HistGbdtRegressor`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty or invalid `background` matrix.
    pub fn from_gbdt_regressor(
        model: &HistGbdtRegressor,
        background: MatRef<'_, f64>,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "InterventionalTreeShapExplainer::from_gbdt_regressor",
            model.ensemble(),
            background,
            model.shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
        )
    }

    /// Compile an exact interventional TreeSHAP explainer for [`HistGbdtClassifier`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty or invalid `background` matrix.
    pub fn from_gbdt_classifier(
        model: &HistGbdtClassifier,
        background: MatRef<'_, f64>,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "InterventionalTreeShapExplainer::from_gbdt_classifier",
            model.ensemble(),
            background,
            model.shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
        )
    }

    /// Compile an exact interventional TreeSHAP explainer for [`HistGbdtSurvival`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty or invalid `background` matrix.
    pub fn from_gbdt_survival(
        model: &HistGbdtSurvival,
        background: MatRef<'_, f64>,
    ) -> SoResult<Self> {
        Self::build_from_parts(
            "InterventionalTreeShapExplainer::from_gbdt_survival",
            model.ensemble(),
            background,
            HistGbdtSurvival::shap_channels(),
            model.allow_nan_features(),
            model.categorical_mask().to_vec(),
        )
    }

    /// Compile an exact interventional TreeSHAP explainer for [`RandomForestRegressor`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty or invalid `background` matrix.
    pub fn from_random_forest_regressor(
        model: &RandomForestRegressor,
        background: MatRef<'_, f64>,
    ) -> SoResult<Self> {
        let ens = model.ensemble();
        let channels = vec![ShapChannelScale::from_affine(model.cond()); ens.num_outputs()];
        Self::build_from_parts(
            "InterventionalTreeShapExplainer::from_random_forest_regressor",
            ens,
            background,
            channels,
            false,
            vec![false; ens.n_features()],
        )
    }

    /// Compile an exact interventional TreeSHAP explainer for [`RandomForestClassifier`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty or invalid `background` matrix.
    pub fn from_random_forest_classifier(
        model: &RandomForestClassifier,
        background: MatRef<'_, f64>,
    ) -> SoResult<Self> {
        let ens = model.ensemble();
        let channels = vec![ShapChannelScale::IDENTITY; ens.num_outputs()];
        Self::build_from_parts(
            "InterventionalTreeShapExplainer::from_random_forest_classifier",
            ens,
            background,
            channels,
            false,
            vec![false; ens.n_features()],
        )
    }

    /// Compute exact interventional SHAP feature attributions for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch, invalid inputs, or overflow.
    pub fn shap_values(&self, x: MatRef<'_, f64>) -> SoResult<TreeShapValues> {
        const CTX: &str = "InterventionalTreeShapExplainer::shap_values";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.n_features(),
            self.allow_nan_features,
            Some(&self.categorical_mask),
        )?;
        let n = x.nrows();
        if n == 0 {
            return Ok(TreeShapValues {
                values: Vec::new(),
                base_values: self.base_values.clone(),
                n_rows: 0,
                n_features: self.n_features(),
                num_outputs: self.num_outputs(),
            });
        }
        let mut scratch = Vec::new();
        let block = feature_block(CTX, x, None, &mut scratch)?;
        let threads = arbor_threads();
        let pool = ThreadPool::new(threads).map_err(|e| arbor_err(CTX, e))?;
        let out_len = n
            .checked_mul(self.num_outputs())
            .and_then(|v| v.checked_mul(self.n_features() + 1))
            .ok_or_else(|| SoError::InvalidInput(format!("{CTX}: output size overflows usize")))?;
        let mut raw = vec![0.0_f64; out_len];
        self.inner
            .explain_block_into(block, &mut raw, &pool)
            .map_err(|e| arbor_err(CTX, e))?;
        unpack_and_scale_shap(
            &raw,
            &self.base_values,
            &self.channels,
            n,
            self.n_features(),
            self.num_outputs(),
        )
    }

    /// Expected interventional raw prediction $\phi_{0, k}^{\text{int}}$ per output channel.
    #[must_use]
    pub fn base_values(&self) -> &[f64] {
        &self.base_values
    }

    /// Number of input features expected by the explained ensemble.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    /// Number of output channels per observation.
    #[must_use]
    pub fn num_outputs(&self) -> usize {
        self.inner.num_outputs()
    }

    /// Number of reference background rows $M$ stored inside this explainer.
    #[must_use]
    pub fn background_rows(&self) -> usize {
        self.inner.background_rows()
    }
}
