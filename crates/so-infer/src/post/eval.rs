//! Core post-estimation evaluation engine:
//! - Unit-level and averaged [`predictions`] / [`avg_predictions`],
//!   [`comparisons`] / [`avg_comparisons`], and [`slopes`] / [`avg_slopes`].
//! - Composable `so-infer` [`Estimate`] coupling ([`VarianceScope::Conditional`] vs
//!   [`VarianceScope::Unconditional`]) via [`ComposablePostStage`].
//! - Paired [`crate::ResamplingPlan`] (`BootstrapJointEstimate`) and Bayesian
//!   [`crate::PosteriorDrawPlan`] post-estimation adapters.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use so_autodiff::Dual;
use so_core::{
    ColumnView, MissingPolicy, OwnedColumn, SoError, SoResult, Table, TableView, Weights,
};
use so_linalg::{Mat, MatRef, mat_mul, mat_mul_t, symmetrize};
use so_special::NeumaierSum;

use crate::estimate::Estimate;
use crate::posterior::{PosteriorDrawPlan, PosteriorEstimate};
use crate::resample::{BootstrapEstimate, BootstrapJointEstimate, ResamplingScheme};
use crate::sample::Rows;

use super::{
    ComposablePostStage, ContrastKind, DifferentiablePredictor, InferenceDist, PostOptions,
    PostResult, PostRow, SlopeKind, VariableShift, VarianceScope, compute_wald_inference_with_crit,
    delta_se_from_grad, extract_numeric_column_on_rows, normalized_group_weights,
    slope_kind_value_and_chain_weights, validate_hypothesis_target, variance_to_se, vcov_diag_sqrt,
};

const AUTO_VCOV_ROW_LIMIT: usize = 256;

// ---------------------------------------------------------------------------
// 1. Predictions & Average Predictions
// ---------------------------------------------------------------------------

/// Compute unit-level model predictions and exact delta-method inference on `newdata`.
///
/// For large tables (`n > 256`) where `options.compute_vcov` is `None` or `Some(false)`,
/// [`super::SingleIndexPredictor`] models stream standard errors in L2-sized chunks
/// ($\le 1024$ rows) with zero $N \times N$ covariance allocation.
///
/// # Errors
///
/// Propagates model contract, missing-data, non-finite, scale, and numerical errors.
pub fn predictions<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    newdata: &TableView<'_>,
    options: &PostOptions,
) -> SoResult<PostResult> {
    let vcov = validate_hypothesis_target(model, "predictions")?;
    let dist = options.dist.unwrap_or(InferenceDist::Normal);
    dist.validate()?;

    let pre = prepare_aux_and_groups_pre_with_by(newdata, options, &[], "predictions")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let n_active_in = active_table.nrows();
    let want_vcov = options
        .compute_vcov
        .unwrap_or(n_active_in <= AUTO_VCOV_ROW_LIMIT);

    if !want_vcov
        && let Some((vals, ses, kept_rows)) = model.eval_unit_predictions_and_se_chunked(
            active_table,
            options.scale,
            options.missing,
            offset_slice,
        )?
    {
        let raw_kept = pre.map_to_raw_rows(&kept_rows);
        let n_active = pre
            .weights_aligned
            .select_rows(&kept_rows)?
            .active_indices(kept_rows.len())
            .len();
        return build_unit_post_result(
            model, options, dist, None, None, vals, ses, None, raw_kept, n_active,
        );
    }

    let eval = model.eval_predictions_and_grad(
        active_table,
        options.scale,
        options.missing,
        offset_slice,
        true,
    )?;
    let jac = eval.jacobian.as_ref().ok_or_else(|| {
        SoError::InvalidInput("predictions: model did not return parameter Jacobian".to_owned())
    })?;
    let (ses, v_post) = delta_se_and_optional_vcov(jac.as_ref(), vcov, want_vcov, "predictions")?;
    let raw_kept = pre.map_to_raw_rows(&eval.kept_rows);
    let n_active = pre
        .weights_aligned
        .select_rows(&eval.kept_rows)?
        .active_indices(eval.kept_rows.len())
        .len();
    build_unit_post_result(
        model,
        options,
        dist,
        None,
        None,
        eval.values,
        ses,
        v_post,
        raw_kept,
        n_active,
    )
}

/// Compute `ADR-005` weighted average predictions (overall or grouped by `options.by`) with
/// exact delta-method standard errors and full group covariance matrix.
///
/// Dead rows (`w_i = 0`) are strictly excluded from all averages and `by` partitions.
///
/// # Errors
///
/// Propagates model contract, missing-data, weight, `by`-group, and numerical errors.
pub fn avg_predictions<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    newdata: &TableView<'_>,
    options: &PostOptions,
) -> SoResult<PostResult> {
    let vcov = validate_hypothesis_target(model, "avg_predictions")?;
    let dist = options.dist.unwrap_or(InferenceDist::Normal);
    dist.validate()?;

    let pre = prepare_aux_and_groups_pre(newdata, options, "avg_predictions")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    // Single-pass materialization: build active groups once `kept_rows` is known and contract
    // X^T u directly without running a throwaway dry evaluation pass.
    let mut groups_plan_slot: Option<ActiveGroupsPlan> = None;
    let (avgs, _unit_vals, kept_rows) = model.eval_grouped_weighted_predictions_with_builder(
        active_table,
        options.scale,
        options.missing,
        offset_slice,
        &mut |kept_rows| {
            let mut plan =
                build_active_groups(active_table, &pre.weights_aligned, &options.by, kept_rows)?;
            let pairs = plan
                .groups
                .iter_mut()
                .map(|g| {
                    (
                        std::mem::take(&mut g.local_indices),
                        std::mem::take(&mut g.norm_weights),
                    )
                })
                .collect();
            groups_plan_slot = Some(plan);
            Ok(pairs)
        },
    )?;
    let groups_plan = groups_plan_slot.ok_or_else(|| {
        SoError::InvalidInput("avg_predictions: group builder was not invoked".to_owned())
    })?;

    let p = model.params().len();
    let k = avgs.len();
    let mut jac_g = Mat::<f64>::zeros(k, p);
    let mut estimates = Vec::with_capacity(k);
    for (g, avg) in avgs.iter().enumerate() {
        estimates.push(avg.value);
        for j in 0..p {
            jac_g[(g, j)] = avg.grad[j];
        }
    }
    let (ses, v_post) = delta_se_and_optional_vcov(jac_g.as_ref(), vcov, true, "avg_predictions")?;

    let crit = dist.two_sided_crit(options.conf_level)?;
    let mut rows = Vec::with_capacity(k);
    let mut row_names = Vec::with_capacity(k);
    for (g, grp) in groups_plan.groups.iter().enumerate() {
        let est = estimates[g];
        let se = ses[g];
        let (stat, p_val, conf_int, equivalence) = compute_wald_inference_with_crit(
            est,
            se,
            options.null_value,
            options.conf_level,
            crit,
            dist,
            options.equivalence,
        )?;
        row_names.push(format_group_label("prediction", None, &grp.by_values));
        rows.push(PostRow {
            row_id: None,
            term: None,
            contrast: None,
            by_values: grp.by_values.clone(),
            estimate: est,
            std_error: se,
            statistic: stat,
            p_value: p_val,
            conf_int,
            equivalence,
        });
    }

    Ok(PostResult {
        rows,
        row_names,
        estimates,
        vcov: v_post,
        scale: options.scale,
        variance_scope: VarianceScope::Conditional,
        dist,
        vcov_kind: model.vcov_kind(),
        weight_kind: pre.weights_aligned.kind(),
        n_obs: kept_rows.len(),
        n_active: groups_plan.n_active,
    })
}

// ---------------------------------------------------------------------------
// 2. Comparisons & Average Comparisons
// ---------------------------------------------------------------------------

/// Compute unit-level counterfactual comparisons $h(f(\hat{\theta}; x_1), f(\hat{\theta}; x_0))$
/// with exact [`Dual`] contrast derivatives and delta-method inference.
///
/// # Errors
///
/// Propagates model contract, shift/domain, contrast domain (`p0 == 0`, `p <= 0`, `p ∉ (0, 1)`),
/// missing-data, and numerical errors.
pub fn comparisons<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    newdata: &TableView<'_>,
    variable: &str,
    shift: &VariableShift,
    contrast: &ContrastKind,
    options: &PostOptions,
) -> SoResult<PostResult> {
    let vcov = validate_hypothesis_target(model, "comparisons")?;
    let dist = options.dist.unwrap_or(InferenceDist::Normal);
    dist.validate()?;

    let base =
        prepare_comparison_baseline(model, None, newdata, variable, options, &[], "comparisons")?;
    let base_view_owned = base.table.as_ref().map(Table::as_view);
    let base_table = base_view_owned.as_ref().unwrap_or(newdata);
    let base_offset = base.offset.as_deref();
    let n_base = base.raw_rows.len();
    let n_active = base.weights.active_indices(n_base).len();

    let pairs = build_contrast_pairs(
        model,
        base_table,
        variable,
        shift,
        &base.weights,
        MissingPolicy::Raise,
    )?;

    let crit = dist.two_sided_crit(options.conf_level)?;
    let p = model.params().len();
    let mut all_rows = Vec::new();
    let mut all_names = Vec::new();
    let mut all_ests = Vec::new();
    let mut jac_rows: Vec<Vec<f64>> = Vec::new();

    let mut total_expected_rows = 0usize;
    for pair in &pairs {
        let t0 = replace_column_view(base_table, variable, pair.col0.as_view())?;
        let t1 = replace_column_view(base_table, variable, pair.col1.as_view())?;
        let e0 = model.eval_predictions_and_grad(
            &t0,
            options.scale,
            MissingPolicy::Raise,
            base_offset,
            true,
        )?;
        let e1 = model.eval_predictions_and_grad(
            &t1,
            options.scale,
            MissingPolicy::Raise,
            base_offset,
            true,
        )?;
        if e0.kept_rows.len() != n_base
            || e1.kept_rows.len() != n_base
            || e0.kept_rows != e1.kept_rows
        {
            return Err(SoError::InvalidInput(
                "comparisons: counterfactual shift altered retained row set".to_owned(),
            ));
        }
        total_expected_rows += n_base;
        let j0 = e0.jacobian.as_ref().ok_or_else(|| {
            SoError::InvalidInput("comparisons: model did not return baseline Jacobian".to_owned())
        })?;
        let j1 = e1.jacobian.as_ref().ok_or_else(|| {
            SoError::InvalidInput("comparisons: model did not return shifted Jacobian".to_owned())
        })?;

        let name_prefix = format!("{variable}[{}][", pair.label);
        all_rows.reserve(n_base);
        all_names.reserve(n_base);
        all_ests.reserve(n_base);
        jac_rows.reserve(n_base);
        for i in 0..n_base {
            let row_id = base.raw_rows[i];
            let (val, h1, h0) = eval_contrast_dual(
                contrast,
                e1.values[i],
                e0.values[i],
                &format!("comparisons({variable}, row {row_id})"),
            )?;
            let mut g = Vec::with_capacity(p);
            for j in 0..p {
                let gj = h1 * j1[(i, j)] + h0 * j0[(i, j)];
                if !gj.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "non-finite comparison gradient at row {row_id}"
                    )));
                }
                g.push(gj);
            }
            let se = delta_se_from_grad(&g, vcov, "comparisons SE")?;
            let (stat, p_val, conf_int, equivalence) = compute_wald_inference_with_crit(
                val,
                se,
                options.null_value,
                options.conf_level,
                crit,
                dist,
                options.equivalence,
            )?;
            all_names.push(format_indexed_label(&name_prefix, row_id));
            all_ests.push(val);
            all_rows.push(PostRow {
                row_id: Some(row_id),
                term: Some(variable.to_owned()),
                contrast: Some(pair.label.clone()),
                by_values: Vec::new(),
                estimate: val,
                std_error: se,
                statistic: stat,
                p_value: p_val,
                conf_int,
                equivalence,
            });
            jac_rows.push(g);
        }
    }

    let want_vcov = options
        .compute_vcov
        .unwrap_or(total_expected_rows <= AUTO_VCOV_ROW_LIMIT);
    let v_post = if want_vcov && !jac_rows.is_empty() {
        let m = jac_rows.len();
        let mut jac_mat = Mat::<f64>::zeros(m, p);
        for (i, g) in jac_rows.iter().enumerate() {
            for j in 0..p {
                jac_mat[(i, j)] = g[j];
            }
        }
        let jv = mat_mul(jac_mat.as_ref(), vcov)?;
        let mut vp = mat_mul_t(jv.as_ref(), jac_mat.as_ref())?;
        symmetrize(&mut vp)?;
        Some(vp)
    } else {
        None
    };

    Ok(PostResult {
        rows: all_rows,
        row_names: all_names,
        estimates: all_ests,
        vcov: v_post,
        scale: options.scale,
        variance_scope: VarianceScope::Conditional,
        dist,
        vcov_kind: model.vcov_kind(),
        weight_kind: base.weights.kind(),
        n_obs: n_base,
        n_active,
    })
}

/// Compute `ADR-005` weighted average comparisons (unit-average $\sum_{i\in G} \tilde{w}_i h(p_{1i}, p_{0i})$
/// or marginal-of-averages $h(\bar{p}_{1,G}, \bar{p}_{0,G})$ for `*Avg` variants) with exact
/// [`Dual`] derivatives and $O(Np)$ zero-$N\times p$-Jacobian-allocation contraction on
/// [`super::SingleIndexPredictor`] models.
///
/// # Errors
///
/// Propagates model contract, shift/domain, contrast domain, weight, and numerical errors.
pub fn avg_comparisons<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    newdata: &TableView<'_>,
    variable: &str,
    shift: &VariableShift,
    contrast: &ContrastKind,
    options: &PostOptions,
) -> SoResult<PostResult> {
    let vcov = validate_hypothesis_target(model, "avg_comparisons")?;
    let dist = options.dist.unwrap_or(InferenceDist::Normal);
    dist.validate()?;

    let computed =
        compute_avg_comparisons_core(model, newdata, variable, shift, contrast, options)?;
    let p = model.params().len();
    let m = computed.items.len();
    let mut jac_mat = Mat::<f64>::zeros(m, p);
    let mut estimates = Vec::with_capacity(m);
    for (idx, item) in computed.items.iter().enumerate() {
        estimates.push(item.value);
        for j in 0..p {
            jac_mat[(idx, j)] = item.grad[j];
        }
    }
    let (ses, v_post) =
        delta_se_and_optional_vcov(jac_mat.as_ref(), vcov, true, "avg_comparisons")?;

    let crit = dist.two_sided_crit(options.conf_level)?;
    let mut rows = Vec::with_capacity(m);
    let mut row_names = Vec::with_capacity(m);
    for (idx, item) in computed.items.iter().enumerate() {
        let est = estimates[idx];
        let se = ses[idx];
        let (stat, p_val, conf_int, equivalence) = compute_wald_inference_with_crit(
            est,
            se,
            options.null_value,
            options.conf_level,
            crit,
            dist,
            options.equivalence,
        )?;
        row_names.push(format_group_label(
            variable,
            Some(&item.contrast_label),
            &item.by_values,
        ));
        rows.push(PostRow {
            row_id: None,
            term: Some(variable.to_owned()),
            contrast: Some(item.contrast_label.clone()),
            by_values: item.by_values.clone(),
            estimate: est,
            std_error: se,
            statistic: stat,
            p_value: p_val,
            conf_int,
            equivalence,
        });
    }

    Ok(PostResult {
        rows,
        row_names,
        estimates,
        vcov: v_post,
        scale: options.scale,
        variance_scope: VarianceScope::Conditional,
        dist,
        vcov_kind: model.vcov_kind(),
        weight_kind: computed.weight_kind,
        n_obs: computed.n_obs,
        n_active: computed.n_active,
    })
}

// ---------------------------------------------------------------------------
// 3. Slopes & Average Slopes
// ---------------------------------------------------------------------------

/// Compute unit-level exact covariate slopes or elasticities ([`SlopeKind`]) using forward-mode
/// `Dual` formula differentiation and `HyperDual` parameter Jacobians.
///
/// Refuses categorical/boolean variables, non-differentiable kinks (`abs(0)`, etc.), and
/// zero denominators (`x_i == 0` in `EyEx`/`DyEx`, `y_i == 0` in `EyEx`/`EyDx`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] on categorical variables, kinks, or zero denominators,
/// [`SoError::SingularMatrix`] on rank-deficient models, or propagates numerical errors.
pub fn slopes<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    newdata: &TableView<'_>,
    variable: &str,
    kind: SlopeKind,
    options: &PostOptions,
) -> SoResult<PostResult> {
    let vcov = validate_hypothesis_target(model, "slopes")?;
    let dist = options.dist.unwrap_or(InferenceDist::Normal);
    dist.validate()?;

    let pre = prepare_aux_and_groups_pre_with_by(newdata, options, &[], "slopes")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let n_active_in = active_table.nrows();
    let want_vcov = options
        .compute_vcov
        .unwrap_or(n_active_in <= AUTO_VCOV_ROW_LIMIT);

    if !want_vcov
        && let Some((vals, ses, kept_rows)) = model.eval_unit_slopes_and_se_chunked(
            active_table,
            variable,
            kind,
            options.scale,
            options.missing,
            offset_slice,
        )?
    {
        let raw_kept = pre.map_to_raw_rows(&kept_rows);
        let n_active = pre
            .weights_aligned
            .select_rows(&kept_rows)?
            .active_indices(kept_rows.len())
            .len();
        return build_unit_post_result(
            model,
            options,
            dist,
            Some(variable.to_owned()),
            Some(kind.as_str().to_owned()),
            vals,
            ses,
            None,
            raw_kept,
            n_active,
        );
    }

    let eval = model.eval_slopes_and_grad(
        active_table,
        variable,
        options.scale,
        options.missing,
        offset_slice,
        true,
    )?;
    let n = eval.kept_rows.len();
    let p = model.params().len();
    let pred_jac = eval.pred_jacobian.as_ref().ok_or_else(|| {
        SoError::InvalidInput("slopes: model did not return prediction Jacobian".to_owned())
    })?;
    let slope_jac = eval.slope_jacobian.as_ref().ok_or_else(|| {
        SoError::InvalidInput("slopes: model did not return slope Jacobian".to_owned())
    })?;
    let x_raw = if matches!(kind, SlopeKind::DyDx) {
        None
    } else {
        Some(extract_numeric_column_on_rows(
            active_table,
            variable,
            &eval.kept_rows,
        )?)
    };
    let raw_kept = pre.map_to_raw_rows(&eval.kept_rows);

    let mut vals = Vec::with_capacity(n);
    let mut jac = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        let xi = x_raw.as_ref().map_or(0.0, |v| v[i]);
        let (psi_i, du_y, dv_s) = slope_kind_value_and_chain_weights(
            kind,
            xi,
            eval.predictions[i],
            eval.slopes[i],
            raw_kept[i],
        )?;
        vals.push(psi_i);
        for j in 0..p {
            let g = du_y * pred_jac[(i, j)] + dv_s * slope_jac[(i, j)];
            if !g.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite unit slope Jacobian at ({i}, {j})"
                )));
            }
            jac[(i, j)] = g;
        }
    }
    let (ses, v_post) = delta_se_and_optional_vcov(jac.as_ref(), vcov, want_vcov, "slopes")?;
    let n_active = pre
        .weights_aligned
        .select_rows(&eval.kept_rows)?
        .active_indices(n)
        .len();
    build_unit_post_result(
        model,
        options,
        dist,
        Some(variable.to_owned()),
        Some(kind.as_str().to_owned()),
        vals,
        ses,
        v_post,
        raw_kept,
        n_active,
    )
}

/// Compute `ADR-005` weighted average slopes or elasticities ([`SlopeKind`], overall or by
/// `options.by`) using exact `Dual` + `HyperDual` derivatives and the $O(Np)$ zero-Jacobian-alloc
/// fast path on [`super::SingleIndexPredictor`] models.
///
/// Dead rows (`w_i = 0`) are strictly excluded from averages, `by` groups, and zero-denominator
/// elasticity checks (`x_i = 0` on a dead row never causes an error).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] on categorical variables, kinks, or zero denominators on
/// active rows, [`SoError::SingularMatrix`] on rank-deficient models, or propagates numerical errors.
pub fn avg_slopes<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    newdata: &TableView<'_>,
    variable: &str,
    kind: SlopeKind,
    options: &PostOptions,
) -> SoResult<PostResult> {
    let vcov = validate_hypothesis_target(model, "avg_slopes")?;
    let dist = options.dist.unwrap_or(InferenceDist::Normal);
    dist.validate()?;

    let pre = prepare_aux_and_groups_pre(newdata, options, "avg_slopes")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let mut groups_plan_slot: Option<ActiveGroupsPlan> = None;
    let (avgs, _unit_psi, kept_rows) = model.eval_grouped_avg_slopes_with_builder(
        active_table,
        variable,
        kind,
        options.scale,
        options.missing,
        offset_slice,
        &mut |kept_rows| {
            let mut plan =
                build_active_groups(active_table, &pre.weights_aligned, &options.by, kept_rows)?;
            let pairs = plan
                .groups
                .iter_mut()
                .map(|g| {
                    (
                        std::mem::take(&mut g.local_indices),
                        std::mem::take(&mut g.norm_weights),
                    )
                })
                .collect();
            groups_plan_slot = Some(plan);
            Ok(pairs)
        },
    )?;
    let groups_plan = groups_plan_slot.ok_or_else(|| {
        SoError::InvalidInput("avg_slopes: group builder was not invoked".to_owned())
    })?;

    let p = model.params().len();
    let k = avgs.len();
    let mut jac_g = Mat::<f64>::zeros(k, p);
    let mut estimates = Vec::with_capacity(k);
    for (g, avg) in avgs.iter().enumerate() {
        estimates.push(avg.value);
        for j in 0..p {
            jac_g[(g, j)] = avg.grad[j];
        }
    }
    let (ses, v_post) = delta_se_and_optional_vcov(jac_g.as_ref(), vcov, true, "avg_slopes")?;

    let crit = dist.two_sided_crit(options.conf_level)?;
    let mut rows = Vec::with_capacity(k);
    let mut row_names = Vec::with_capacity(k);
    for (g, grp) in groups_plan.groups.iter().enumerate() {
        let est = estimates[g];
        let se = ses[g];
        let (stat, p_val, conf_int, equivalence) = compute_wald_inference_with_crit(
            est,
            se,
            options.null_value,
            options.conf_level,
            crit,
            dist,
            options.equivalence,
        )?;
        row_names.push(format_group_label(
            variable,
            Some(kind.as_str()),
            &grp.by_values,
        ));
        rows.push(PostRow {
            row_id: None,
            term: Some(variable.to_owned()),
            contrast: Some(kind.as_str().to_owned()),
            by_values: grp.by_values.clone(),
            estimate: est,
            std_error: se,
            statistic: stat,
            p_value: p_val,
            conf_int,
            equivalence,
        });
    }

    Ok(PostResult {
        rows,
        row_names,
        estimates,
        vcov: v_post,
        scale: options.scale,
        variance_scope: VarianceScope::Conditional,
        dist,
        vcov_kind: model.vcov_kind(),
        weight_kind: pre.weights_aligned.kind(),
        n_obs: kept_rows.len(),
        n_active: groups_plan.n_active,
    })
}

// ---------------------------------------------------------------------------
// 4. Composable `so-infer::Estimate` Coupling (`Conditional` vs `Unconditional`)
// ---------------------------------------------------------------------------

/// Compute composable [`Estimate`] objects for `avg_predictions` on a [`ComposablePostStage`].
///
/// - [`VarianceScope::Conditional`] (default): pulls back $J_{\theta, G}$ via
///   [`ComposablePostStage::pullback_param_gradient`], yielding root-aligned signed
///   contributions $c_r^{\text{cond}} = J_{\theta, G} \iota_r^{(\theta)}$.
/// - [`VarianceScope::Unconditional`]: requires `eval_rows: Some(rows)` on the same root
///   [`crate::Sample`] as `stage.training_rows()` (refuses `None`/synthetic `datagrid` with
///   [`SoError::InvalidInput`] and compressed [`Weights::Frequency`] with
///   [`SoError::UnsupportedOperation`]), combining [`Estimate::weighted_mean`] on unit
///   predictions with `stage.pullback_param_gradient(&j_g)` via [`Estimate::try_add_upstream`].
///
/// # Errors
///
/// Propagates model contract, scope validation, missing-data, weight, and composition errors.
pub fn avg_predictions_estimates<S: ComposablePostStage + ?Sized>(
    stage: &S,
    newdata: &TableView<'_>,
    scope: VarianceScope,
    eval_rows: Option<&Rows>,
    options: &PostOptions,
) -> SoResult<Vec<(String, Estimate)>> {
    let _ = validate_hypothesis_target(stage, "avg_predictions_estimates")?;
    validate_unconditional_scope(
        stage.training_rows(),
        scope,
        eval_rows,
        &options.weights,
        newdata.nrows(),
        "avg_predictions_estimates",
    )?;

    let pre = prepare_aux_and_groups_pre(newdata, options, "avg_predictions_estimates")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let mut groups_plan_slot: Option<ActiveGroupsPlan> = None;
    let keep_indices = scope == VarianceScope::Unconditional;
    let (avgs, unit_vals, kept) = stage.eval_grouped_weighted_predictions_with_builder(
        active_table,
        options.scale,
        options.missing,
        offset_slice,
        &mut |kept_rows| {
            let mut plan =
                build_active_groups(active_table, &pre.weights_aligned, &options.by, kept_rows)?;
            let pairs = plan
                .groups
                .iter_mut()
                .map(|g| {
                    if keep_indices {
                        (g.local_indices.clone(), std::mem::take(&mut g.norm_weights))
                    } else {
                        (
                            std::mem::take(&mut g.local_indices),
                            std::mem::take(&mut g.norm_weights),
                        )
                    }
                })
                .collect();
            groups_plan_slot = Some(plan);
            Ok(pairs)
        },
    )?;
    let groups_plan = groups_plan_slot.ok_or_else(|| {
        SoError::InvalidInput("avg_predictions_estimates: group builder was not invoked".to_owned())
    })?;

    let mapped_raw_rows = pre.map_to_raw_rows(&kept);
    let mut out = Vec::with_capacity(avgs.len());
    for (g, (avg, grp)) in avgs.iter().zip(groups_plan.groups.iter()).enumerate() {
        let label = format_group_label("prediction", None, &grp.by_values);
        let up = stage.pullback_param_gradient(&avg.grad)?;
        let est = match scope {
            VarianceScope::Conditional => up.try_add_const(avg.value)?,
            VarianceScope::Unconditional => {
                let rows_root = eval_rows.ok_or_else(|| {
                    SoError::InvalidInput(
                        "VarianceScope::Unconditional requires observed eval_rows on the same root Sample"
                            .to_owned(),
                    )
                })?;
                let grp_raw: Vec<usize> = grp
                    .local_indices
                    .iter()
                    .map(|&li| mapped_raw_rows[li])
                    .collect();
                let grp_rows = rows_root.select_local_indices(&grp_raw)?;
                let grp_vals: Vec<f64> =
                    grp.local_indices.iter().map(|&li| unit_vals[li]).collect();
                let grp_weights = subset_weights(&options.weights, &grp_raw)?;
                let emp = Estimate::weighted_mean(
                    &grp_rows,
                    &grp_vals,
                    &grp_weights,
                    MissingPolicy::Raise,
                )?;
                emp.try_add_upstream(&up)?
            }
        };
        let _ = g;
        out.push((label, est));
    }
    Ok(out)
}

/// Compute composable [`Estimate`] objects for `avg_comparisons` on a [`ComposablePostStage`].
///
/// Supports both [`VarianceScope::Conditional`] (default) and [`VarianceScope::Unconditional`]
/// (including marginal-of-averages `*Avg` contrasts via exact delta-method empirical influence).
///
/// # Errors
///
/// Propagates model contract, scope validation, domain, weight, and composition errors.
#[allow(
    clippy::too_many_arguments,
    reason = "public entry point matching avg_comparisons plus scope and eval_rows"
)]
pub fn avg_comparisons_estimates<S: ComposablePostStage + ?Sized>(
    stage: &S,
    newdata: &TableView<'_>,
    variable: &str,
    shift: &VariableShift,
    contrast: &ContrastKind,
    scope: VarianceScope,
    eval_rows: Option<&Rows>,
    options: &PostOptions,
) -> SoResult<Vec<(String, Estimate)>> {
    let _ = validate_hypothesis_target(stage, "avg_comparisons_estimates")?;
    validate_unconditional_scope(
        stage.training_rows(),
        scope,
        eval_rows,
        &options.weights,
        newdata.nrows(),
        "avg_comparisons_estimates",
    )?;

    let computed =
        compute_avg_comparisons_core(stage, newdata, variable, shift, contrast, options)?;
    let mut out = Vec::with_capacity(computed.items.len());
    for item in &computed.items {
        let label = format_group_label(variable, Some(&item.contrast_label), &item.by_values);
        let up = stage.pullback_param_gradient(&item.grad)?;
        let est = match scope {
            VarianceScope::Conditional => up.try_add_const(item.value)?,
            VarianceScope::Unconditional => {
                let rows_root = eval_rows.ok_or_else(|| {
                    SoError::InvalidInput(
                        "VarianceScope::Unconditional requires observed eval_rows on the same root Sample"
                            .to_owned(),
                    )
                })?;
                let grp_rows = rows_root.select_local_indices(&item.raw_row_indices)?;
                let emp = if let Some(ref mparts) = item.marginal_uncond_parts {
                    if grp_rows.len() < 2 {
                        return Err(SoError::InsufficientObservations {
                            context: "avg_comparisons_estimates (Unconditional) requires at least 2 active units"
                                .to_owned(),
                            required: 2,
                            actual: grp_rows.len(),
                        });
                    }
                    let mut contrib = Vec::with_capacity(mparts.p1_g.len());
                    for i in 0..mparts.p1_g.len() {
                        let c = item.norm_weights[i]
                            * (mparts.h1 * (mparts.p1_g[i] - mparts.bar1)
                                + mparts.h0 * (mparts.p0_g[i] - mparts.bar0));
                        if !c.is_finite() {
                            return Err(SoError::NumericalInstability(
                                "non-finite unconditional marginal comparison contribution"
                                    .to_owned(),
                            ));
                        }
                        contrib.push(c);
                    }
                    Estimate::from_contributions(&grp_rows, item.value, &contrib, label.clone())?
                } else {
                    let grp_weights = subset_weights(&options.weights, &item.raw_row_indices)?;
                    Estimate::weighted_mean(
                        &grp_rows,
                        &item.unit_values,
                        &grp_weights,
                        MissingPolicy::Raise,
                    )?
                };
                emp.try_add_upstream(&up)?
            }
        };
        out.push((label, est));
    }
    Ok(out)
}

/// Compute composable [`Estimate`] objects for `avg_slopes` on a [`ComposablePostStage`].
///
/// Supports both [`VarianceScope::Conditional`] (default) and [`VarianceScope::Unconditional`].
///
/// # Errors
///
/// Propagates model contract, scope validation, domain/kink, weight, and composition errors.
#[allow(
    clippy::too_many_arguments,
    reason = "public entry point matching avg_slopes plus scope and eval_rows"
)]
pub fn avg_slopes_estimates<S: ComposablePostStage + ?Sized>(
    stage: &S,
    newdata: &TableView<'_>,
    variable: &str,
    kind: SlopeKind,
    scope: VarianceScope,
    eval_rows: Option<&Rows>,
    options: &PostOptions,
) -> SoResult<Vec<(String, Estimate)>> {
    let _ = validate_hypothesis_target(stage, "avg_slopes_estimates")?;
    validate_unconditional_scope(
        stage.training_rows(),
        scope,
        eval_rows,
        &options.weights,
        newdata.nrows(),
        "avg_slopes_estimates",
    )?;

    let pre = prepare_aux_and_groups_pre(newdata, options, "avg_slopes_estimates")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let mut groups_plan_slot: Option<ActiveGroupsPlan> = None;
    let keep_indices = scope == VarianceScope::Unconditional;
    let (avgs, unit_psi, kept) = stage.eval_grouped_avg_slopes_with_builder(
        active_table,
        variable,
        kind,
        options.scale,
        options.missing,
        offset_slice,
        &mut |kept_rows| {
            let mut plan =
                build_active_groups(active_table, &pre.weights_aligned, &options.by, kept_rows)?;
            let pairs = plan
                .groups
                .iter_mut()
                .map(|g| {
                    if keep_indices {
                        (g.local_indices.clone(), std::mem::take(&mut g.norm_weights))
                    } else {
                        (
                            std::mem::take(&mut g.local_indices),
                            std::mem::take(&mut g.norm_weights),
                        )
                    }
                })
                .collect();
            groups_plan_slot = Some(plan);
            Ok(pairs)
        },
    )?;
    let groups_plan = groups_plan_slot.ok_or_else(|| {
        SoError::InvalidInput("avg_slopes_estimates: group builder was not invoked".to_owned())
    })?;

    let mapped_raw_rows = pre.map_to_raw_rows(&kept);
    let mut out = Vec::with_capacity(avgs.len());
    for (avg, grp) in avgs.iter().zip(groups_plan.groups.iter()) {
        let label = format_group_label(variable, Some(kind.as_str()), &grp.by_values);
        let up = stage.pullback_param_gradient(&avg.grad)?;
        let est = match scope {
            VarianceScope::Conditional => up.try_add_const(avg.value)?,
            VarianceScope::Unconditional => {
                let rows_root = eval_rows.ok_or_else(|| {
                    SoError::InvalidInput(
                        "VarianceScope::Unconditional requires observed eval_rows on the same root Sample"
                            .to_owned(),
                    )
                })?;
                let grp_raw: Vec<usize> = grp
                    .local_indices
                    .iter()
                    .map(|&li| mapped_raw_rows[li])
                    .collect();
                let grp_rows = rows_root.select_local_indices(&grp_raw)?;
                let grp_vals: Vec<f64> = grp.local_indices.iter().map(|&li| unit_psi[li]).collect();
                let grp_weights = subset_weights(&options.weights, &grp_raw)?;
                let emp = Estimate::weighted_mean(
                    &grp_rows,
                    &grp_vals,
                    &grp_weights,
                    MissingPolicy::Raise,
                )?;
                emp.try_add_upstream(&up)?
            }
        };
        out.push((label, est));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 5. Paired `ResamplingPlan` (`BootstrapJointEstimate`) Adapters
// ---------------------------------------------------------------------------

/// Propagate a paired [`BootstrapJointEstimate`] of parameter draws through `avg_predictions`
/// to emit one [`BootstrapEstimate`] per group (preserving exact paired BCa jackknife on
/// `IidUnits`/`OneWayCluster` and automatic BCa refusal on `TimeBlock`/`PanelTimeBlock`).
///
/// # Errors
///
/// Propagates parameter-dimension, scope, missing-data, weight, and resampling errors.
pub fn avg_predictions_bootstrap<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    joint: &BootstrapJointEstimate,
    newdata: &TableView<'_>,
    scope: VarianceScope,
    eval_rows: Option<&Rows>,
    options: &PostOptions,
) -> SoResult<Vec<(String, BootstrapEstimate)>> {
    let p = model.params().len();
    if joint.n_params() != p {
        return Err(SoError::DimensionMismatch {
            context: "avg_predictions_bootstrap joint.n_params()".to_owned(),
            expected: p,
            actual: joint.n_params(),
        });
    }
    let plan = joint.plan();
    validate_unconditional_scope(
        plan.rows(),
        scope,
        eval_rows,
        &options.weights,
        newdata.nrows(),
        "avg_predictions_bootstrap",
    )?;

    let pre = prepare_aux_and_groups_pre(newdata, options, "avg_predictions_bootstrap")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let (base_vals, kept_rows) = model.eval_predictions_at_params(
        joint.estimates(),
        active_table,
        options.scale,
        options.missing,
        offset_slice,
    )?;
    let groups_plan =
        build_active_groups(active_table, &pre.weights_aligned, &options.by, &kept_rows)?;
    let frame_map =
        map_bootstrap_frame_indices(plan, scope, eval_rows, &pre.map_to_raw_rows(&kept_rows))?;

    let k = groups_plan.groups.len();
    let b_len = plan.n_replicates();
    let point_ests: Vec<f64> = groups_plan
        .groups
        .iter()
        .map(|g| weighted_avg_slice(&base_vals, &g.local_indices, &g.norm_weights))
        .collect::<SoResult<Vec<_>>>()?;

    let mut rep_cols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(b_len)).collect();
    let mut idx_scratch = Vec::new();
    let mut mult_buf = vec![0usize; plan.n_units()];

    for b in 0..b_len {
        let theta_b = &joint.replicates()[b * p..(b + 1) * p];
        let (vals_b, _) = model.eval_predictions_at_params(
            theta_b,
            active_table,
            options.scale,
            options.missing,
            offset_slice,
        )?;
        if let Some(fmap) = &frame_map {
            plan.draw_replicate_indices(b, &mut idx_scratch)?;
            fill_multiplicities(&idx_scratch, &mut mult_buf);
            for (g, grp) in groups_plan.groups.iter().enumerate() {
                let v = weighted_avg_resampled(
                    &vals_b,
                    &grp.local_indices,
                    &grp.norm_weights,
                    fmap,
                    &mult_buf,
                )?;
                rep_cols[g].push(v);
            }
        } else {
            for (g, grp) in groups_plan.groups.iter().enumerate() {
                rep_cols[g].push(weighted_avg_slice(
                    &vals_b,
                    &grp.local_indices,
                    &grp.norm_weights,
                )?);
            }
        }
    }

    let jack_cols = if let Some(loo_mat) = joint.jackknife_loo() {
        let u_len = plan.jackknife_units().unwrap_or(0);
        let mut jcols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(u_len)).collect();
        for u in 0..u_len {
            let theta_u = &loo_mat[u * p..(u + 1) * p];
            let (vals_u, _) = model.eval_predictions_at_params(
                theta_u,
                active_table,
                options.scale,
                options.missing,
                offset_slice,
            )?;
            if let Some(fmap) = &frame_map {
                fill_jackknife_mask(plan, u, &mut mult_buf);
                for (g, grp) in groups_plan.groups.iter().enumerate() {
                    let v = weighted_avg_resampled(
                        &vals_u,
                        &grp.local_indices,
                        &grp.norm_weights,
                        fmap,
                        &mult_buf,
                    )?;
                    jcols[g].push(v);
                }
            } else {
                for (g, grp) in groups_plan.groups.iter().enumerate() {
                    jcols[g].push(weighted_avg_slice(
                        &vals_u,
                        &grp.local_indices,
                        &grp.norm_weights,
                    )?);
                }
            }
        }
        Some(jcols)
    } else {
        None
    };

    let mut out = Vec::with_capacity(k);
    for (g, grp) in groups_plan.groups.iter().enumerate() {
        let label = format_group_label("prediction", None, &grp.by_values);
        let jack = jack_cols.as_ref().map(|jc| jc[g].clone());
        let est = BootstrapEstimate::from_replicates(
            plan.clone(),
            point_ests[g],
            std::mem::take(&mut rep_cols[g]),
            jack,
        )?;
        out.push((label, est));
    }
    Ok(out)
}

/// Propagate a paired [`BootstrapJointEstimate`] through `avg_comparisons` to emit
/// [`BootstrapEstimate`] objects (preserving exact paired BCa jackknife).
///
/// # Errors
///
/// Propagates parameter-dimension, scope, shift/contrast domain, and resampling errors.
#[allow(
    clippy::too_many_arguments,
    reason = "matches avg_comparisons plus joint bootstrap estimate, scope, and eval_rows"
)]
pub fn avg_comparisons_bootstrap<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    joint: &BootstrapJointEstimate,
    newdata: &TableView<'_>,
    variable: &str,
    shift: &VariableShift,
    contrast: &ContrastKind,
    scope: VarianceScope,
    eval_rows: Option<&Rows>,
    options: &PostOptions,
) -> SoResult<Vec<(String, BootstrapEstimate)>> {
    let p = model.params().len();
    if joint.n_params() != p {
        return Err(SoError::DimensionMismatch {
            context: "avg_comparisons_bootstrap joint.n_params()".to_owned(),
            expected: p,
            actual: joint.n_params(),
        });
    }
    let plan = joint.plan();
    validate_unconditional_scope(
        plan.rows(),
        scope,
        eval_rows,
        &options.weights,
        newdata.nrows(),
        "avg_comparisons_bootstrap",
    )?;

    let base = prepare_comparison_baseline(
        model,
        Some(joint.estimates()),
        newdata,
        variable,
        options,
        &options.by,
        "avg_comparisons_bootstrap",
    )?;
    let base_view_owned = base.table.as_ref().map(Table::as_view);
    let base_table = base_view_owned.as_ref().unwrap_or(newdata);
    let base_offset = base.offset.as_deref();
    let n_base = base.raw_rows.len();
    let base_kept_identity: Vec<usize> = (0..n_base).collect();

    let pairs = build_contrast_pairs(
        model,
        base_table,
        variable,
        shift,
        &base.weights,
        MissingPolicy::Raise,
    )?;

    let groups_plan =
        build_active_groups(base_table, &base.weights, &options.by, &base_kept_identity)?;
    let frame_map = map_bootstrap_frame_indices(plan, scope, eval_rows, &base.raw_rows)?;
    let k = groups_plan.groups.len();
    let b_len = plan.n_replicates();
    let mut idx_scratch = Vec::new();
    let mut mult_buf = vec![0usize; plan.n_units()];
    let mut out = Vec::new();

    for pair in &pairs {
        let t0 = replace_column_view(base_table, variable, pair.col0.as_view())?;
        let t1 = replace_column_view(base_table, variable, pair.col1.as_view())?;
        let (p0_base, kept0) = model.eval_predictions_at_params(
            joint.estimates(),
            &t0,
            options.scale,
            MissingPolicy::Raise,
            base_offset,
        )?;
        let (p1_base, kept1) = model.eval_predictions_at_params(
            joint.estimates(),
            &t1,
            options.scale,
            MissingPolicy::Raise,
            base_offset,
        )?;
        if kept0.len() != n_base || kept1.len() != n_base || kept0 != kept1 {
            return Err(SoError::InvalidInput(
                "avg_comparisons_bootstrap: counterfactual shift altered retained rows".to_owned(),
            ));
        }

        let point_ests: Vec<f64> = groups_plan
            .groups
            .iter()
            .map(|grp| {
                eval_group_comparison_scalar(
                    contrast,
                    &p1_base,
                    &p0_base,
                    &grp.local_indices,
                    &grp.norm_weights,
                )
            })
            .collect::<SoResult<Vec<_>>>()?;

        let mut rep_cols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(b_len)).collect();
        for b in 0..b_len {
            let theta_b = &joint.replicates()[b * p..(b + 1) * p];
            let (p0_b, _) = model.eval_predictions_at_params(
                theta_b,
                &t0,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
            )?;
            let (p1_b, _) = model.eval_predictions_at_params(
                theta_b,
                &t1,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
            )?;
            if let Some(fmap) = &frame_map {
                plan.draw_replicate_indices(b, &mut idx_scratch)?;
                fill_multiplicities(&idx_scratch, &mut mult_buf);
                for (g, grp) in groups_plan.groups.iter().enumerate() {
                    let w_star = resampled_norm_weights(
                        &grp.local_indices,
                        &grp.norm_weights,
                        fmap,
                        &mult_buf,
                    )?;
                    rep_cols[g].push(eval_group_comparison_scalar(
                        contrast,
                        &p1_b,
                        &p0_b,
                        &grp.local_indices,
                        &w_star,
                    )?);
                }
            } else {
                for (g, grp) in groups_plan.groups.iter().enumerate() {
                    rep_cols[g].push(eval_group_comparison_scalar(
                        contrast,
                        &p1_b,
                        &p0_b,
                        &grp.local_indices,
                        &grp.norm_weights,
                    )?);
                }
            }
        }

        let jack_cols = if let Some(loo_mat) = joint.jackknife_loo() {
            let u_len = plan.jackknife_units().unwrap_or(0);
            let mut jcols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(u_len)).collect();
            for u in 0..u_len {
                let theta_u = &loo_mat[u * p..(u + 1) * p];
                let (p0_u, _) = model.eval_predictions_at_params(
                    theta_u,
                    &t0,
                    options.scale,
                    MissingPolicy::Raise,
                    base_offset,
                )?;
                let (p1_u, _) = model.eval_predictions_at_params(
                    theta_u,
                    &t1,
                    options.scale,
                    MissingPolicy::Raise,
                    base_offset,
                )?;
                if let Some(fmap) = &frame_map {
                    fill_jackknife_mask(plan, u, &mut mult_buf);
                    for (g, grp) in groups_plan.groups.iter().enumerate() {
                        let w_star = resampled_norm_weights(
                            &grp.local_indices,
                            &grp.norm_weights,
                            fmap,
                            &mult_buf,
                        )?;
                        jcols[g].push(eval_group_comparison_scalar(
                            contrast,
                            &p1_u,
                            &p0_u,
                            &grp.local_indices,
                            &w_star,
                        )?);
                    }
                } else {
                    for (g, grp) in groups_plan.groups.iter().enumerate() {
                        jcols[g].push(eval_group_comparison_scalar(
                            contrast,
                            &p1_u,
                            &p0_u,
                            &grp.local_indices,
                            &grp.norm_weights,
                        )?);
                    }
                }
            }
            Some(jcols)
        } else {
            None
        };

        for (g, grp) in groups_plan.groups.iter().enumerate() {
            let label = format_group_label(variable, Some(&pair.label), &grp.by_values);
            let jack = jack_cols.as_ref().map(|jc| jc[g].clone());
            let est = BootstrapEstimate::from_replicates(
                plan.clone(),
                point_ests[g],
                std::mem::take(&mut rep_cols[g]),
                jack,
            )?;
            out.push((label, est));
        }
    }

    Ok(out)
}

/// Propagate a paired [`BootstrapJointEstimate`] through `avg_slopes` to emit
/// [`BootstrapEstimate`] objects (preserving exact paired BCa jackknife).
///
/// # Errors
///
/// Propagates parameter-dimension, scope, slope domain/kink, and resampling errors.
#[allow(
    clippy::too_many_arguments,
    reason = "matches avg_slopes plus joint bootstrap estimate, scope, and eval_rows"
)]
pub fn avg_slopes_bootstrap<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    joint: &BootstrapJointEstimate,
    newdata: &TableView<'_>,
    variable: &str,
    kind: SlopeKind,
    scope: VarianceScope,
    eval_rows: Option<&Rows>,
    options: &PostOptions,
) -> SoResult<Vec<(String, BootstrapEstimate)>> {
    let p = model.params().len();
    if joint.n_params() != p {
        return Err(SoError::DimensionMismatch {
            context: "avg_slopes_bootstrap joint.n_params()".to_owned(),
            expected: p,
            actual: joint.n_params(),
        });
    }
    let plan = joint.plan();
    validate_unconditional_scope(
        plan.rows(),
        scope,
        eval_rows,
        &options.weights,
        newdata.nrows(),
        "avg_slopes_bootstrap",
    )?;

    let pre = prepare_aux_and_groups_pre(newdata, options, "avg_slopes_bootstrap")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let (y_base, s_base, kept_rows) = model.eval_slopes_at_params(
        joint.estimates(),
        active_table,
        variable,
        options.scale,
        options.missing,
        offset_slice,
    )?;
    let x_raw = extract_numeric_column_on_rows(active_table, variable, &kept_rows)?;
    let groups_plan =
        build_active_groups(active_table, &pre.weights_aligned, &options.by, &kept_rows)?;
    let frame_map =
        map_bootstrap_frame_indices(plan, scope, eval_rows, &pre.map_to_raw_rows(&kept_rows))?;
    let k = groups_plan.groups.len();
    let b_len = plan.n_replicates();

    let point_ests: Vec<f64> = groups_plan
        .groups
        .iter()
        .map(|grp| {
            eval_group_slope_scalar(
                kind,
                &x_raw,
                &y_base,
                &s_base,
                &kept_rows,
                &grp.local_indices,
                &grp.norm_weights,
            )
        })
        .collect::<SoResult<Vec<_>>>()?;

    let mut rep_cols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(b_len)).collect();
    let mut idx_scratch = Vec::new();
    let mut mult_buf = vec![0usize; plan.n_units()];

    for b in 0..b_len {
        let theta_b = &joint.replicates()[b * p..(b + 1) * p];
        let (y_b, s_b, _) = model.eval_slopes_at_params(
            theta_b,
            active_table,
            variable,
            options.scale,
            options.missing,
            offset_slice,
        )?;
        if let Some(fmap) = &frame_map {
            plan.draw_replicate_indices(b, &mut idx_scratch)?;
            fill_multiplicities(&idx_scratch, &mut mult_buf);
            for (g, grp) in groups_plan.groups.iter().enumerate() {
                let w_star =
                    resampled_norm_weights(&grp.local_indices, &grp.norm_weights, fmap, &mult_buf)?;
                rep_cols[g].push(eval_group_slope_scalar(
                    kind,
                    &x_raw,
                    &y_b,
                    &s_b,
                    &kept_rows,
                    &grp.local_indices,
                    &w_star,
                )?);
            }
        } else {
            for (g, grp) in groups_plan.groups.iter().enumerate() {
                rep_cols[g].push(eval_group_slope_scalar(
                    kind,
                    &x_raw,
                    &y_b,
                    &s_b,
                    &kept_rows,
                    &grp.local_indices,
                    &grp.norm_weights,
                )?);
            }
        }
    }

    let jack_cols = if let Some(loo_mat) = joint.jackknife_loo() {
        let u_len = plan.jackknife_units().unwrap_or(0);
        let mut jcols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(u_len)).collect();
        for u in 0..u_len {
            let theta_u = &loo_mat[u * p..(u + 1) * p];
            let (y_u, s_u, _) = model.eval_slopes_at_params(
                theta_u,
                active_table,
                variable,
                options.scale,
                options.missing,
                offset_slice,
            )?;
            if let Some(fmap) = &frame_map {
                fill_jackknife_mask(plan, u, &mut mult_buf);
                for (g, grp) in groups_plan.groups.iter().enumerate() {
                    let w_star = resampled_norm_weights(
                        &grp.local_indices,
                        &grp.norm_weights,
                        fmap,
                        &mult_buf,
                    )?;
                    jcols[g].push(eval_group_slope_scalar(
                        kind,
                        &x_raw,
                        &y_u,
                        &s_u,
                        &kept_rows,
                        &grp.local_indices,
                        &w_star,
                    )?);
                }
            } else {
                for (g, grp) in groups_plan.groups.iter().enumerate() {
                    jcols[g].push(eval_group_slope_scalar(
                        kind,
                        &x_raw,
                        &y_u,
                        &s_u,
                        &kept_rows,
                        &grp.local_indices,
                        &grp.norm_weights,
                    )?);
                }
            }
        }
        Some(jcols)
    } else {
        None
    };

    let mut out = Vec::with_capacity(k);
    for (g, grp) in groups_plan.groups.iter().enumerate() {
        let label = format_group_label(variable, Some(kind.as_str()), &grp.by_values);
        let jack = jack_cols.as_ref().map(|jc| jc[g].clone());
        let est = BootstrapEstimate::from_replicates(
            plan.clone(),
            point_ests[g],
            std::mem::take(&mut rep_cols[g]),
            jack,
        )?;
        out.push((label, est));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 6. Bayesian `PosteriorDrawPlan` Adapters
// ---------------------------------------------------------------------------

/// Evaluate `avg_predictions` across `(C, D)` posterior parameter draws on `plan`, returning
/// one [`PosteriorEstimate`] per group.
///
/// # Errors
///
/// Propagates draw-buffer dimension, missing-data, weight, and posterior construction errors.
pub fn avg_predictions_posterior<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    plan: &PosteriorDrawPlan,
    param_draws_row_major: &[f64],
    newdata: &TableView<'_>,
    options: &PostOptions,
) -> SoResult<Vec<(String, PosteriorEstimate)>> {
    let p = model.params().len();
    let total = plan.total_draws();
    validate_posterior_draw_buffer(param_draws_row_major, total, p, "avg_predictions_posterior")?;

    let pre = prepare_aux_and_groups_pre(newdata, options, "avg_predictions_posterior")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let (_, kept_rows) = model.eval_predictions_at_params(
        &param_draws_row_major[0..p],
        active_table,
        options.scale,
        options.missing,
        offset_slice,
    )?;
    let groups_plan =
        build_active_groups(active_table, &pre.weights_aligned, &options.by, &kept_rows)?;
    let k = groups_plan.groups.len();
    let mut draw_cols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(total)).collect();

    for d_idx in 0..total {
        let theta = &param_draws_row_major[d_idx * p..(d_idx + 1) * p];
        let (vals, _) = model.eval_predictions_at_params(
            theta,
            active_table,
            options.scale,
            options.missing,
            offset_slice,
        )?;
        for (g, grp) in groups_plan.groups.iter().enumerate() {
            draw_cols[g].push(weighted_avg_slice(
                &vals,
                &grp.local_indices,
                &grp.norm_weights,
            )?);
        }
    }

    let mut out = Vec::with_capacity(k);
    for (g, grp) in groups_plan.groups.iter().enumerate() {
        let label = format_group_label("prediction", None, &grp.by_values);
        let est = PosteriorEstimate::from_draws(
            plan.clone(),
            std::mem::take(&mut draw_cols[g]),
            label.clone(),
        )?;
        out.push((label, est));
    }
    Ok(out)
}

/// Evaluate `avg_comparisons` across `(C, D)` posterior parameter draws on `plan`, returning
/// one [`PosteriorEstimate`] per contrast × group.
///
/// # Errors
///
/// Propagates draw-buffer dimension, shift/contrast domain, and posterior construction errors.
#[allow(
    clippy::too_many_arguments,
    reason = "matches avg_comparisons plus posterior plan and draws buffer"
)]
pub fn avg_comparisons_posterior<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    plan: &PosteriorDrawPlan,
    param_draws_row_major: &[f64],
    newdata: &TableView<'_>,
    variable: &str,
    shift: &VariableShift,
    contrast: &ContrastKind,
    options: &PostOptions,
) -> SoResult<Vec<(String, PosteriorEstimate)>> {
    let p = model.params().len();
    let total = plan.total_draws();
    validate_posterior_draw_buffer(param_draws_row_major, total, p, "avg_comparisons_posterior")?;

    let base = prepare_comparison_baseline(
        model,
        Some(&param_draws_row_major[0..p]),
        newdata,
        variable,
        options,
        &options.by,
        "avg_comparisons_posterior",
    )?;
    let base_view_owned = base.table.as_ref().map(Table::as_view);
    let base_table = base_view_owned.as_ref().unwrap_or(newdata);
    let base_offset = base.offset.as_deref();
    let n_base = base.raw_rows.len();
    let base_kept_identity: Vec<usize> = (0..n_base).collect();

    let pairs = build_contrast_pairs(
        model,
        base_table,
        variable,
        shift,
        &base.weights,
        MissingPolicy::Raise,
    )?;
    let groups_plan =
        build_active_groups(base_table, &base.weights, &options.by, &base_kept_identity)?;
    let k = groups_plan.groups.len();

    let mut out = Vec::new();
    for pair in &pairs {
        let t0 = replace_column_view(base_table, variable, pair.col0.as_view())?;
        let t1 = replace_column_view(base_table, variable, pair.col1.as_view())?;
        let mut draw_cols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(total)).collect();

        for d_idx in 0..total {
            let theta = &param_draws_row_major[d_idx * p..(d_idx + 1) * p];
            let (p0, kept0) = model.eval_predictions_at_params(
                theta,
                &t0,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
            )?;
            let (p1, kept1) = model.eval_predictions_at_params(
                theta,
                &t1,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
            )?;
            if p0.len() != n_base || p1.len() != n_base || kept0 != kept1 {
                return Err(SoError::InvalidInput(
                    "avg_comparisons_posterior: counterfactual shift altered retained rows"
                        .to_owned(),
                ));
            }
            for (g, grp) in groups_plan.groups.iter().enumerate() {
                draw_cols[g].push(eval_group_comparison_scalar(
                    contrast,
                    &p1,
                    &p0,
                    &grp.local_indices,
                    &grp.norm_weights,
                )?);
            }
        }
        for (g, grp) in groups_plan.groups.iter().enumerate() {
            let label = format_group_label(variable, Some(&pair.label), &grp.by_values);
            let est = PosteriorEstimate::from_draws(
                plan.clone(),
                std::mem::take(&mut draw_cols[g]),
                label.clone(),
            )?;
            out.push((label, est));
        }
    }
    Ok(out)
}

/// Evaluate `avg_slopes` across `(C, D)` posterior parameter draws on `plan`, returning
/// one [`PosteriorEstimate`] per group.
///
/// # Errors
///
/// Propagates draw-buffer dimension, slope domain/kink, and posterior construction errors.
#[allow(
    clippy::too_many_arguments,
    reason = "matches avg_slopes plus posterior plan and draws buffer"
)]
pub fn avg_slopes_posterior<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    plan: &PosteriorDrawPlan,
    param_draws_row_major: &[f64],
    newdata: &TableView<'_>,
    variable: &str,
    kind: SlopeKind,
    options: &PostOptions,
) -> SoResult<Vec<(String, PosteriorEstimate)>> {
    let p = model.params().len();
    let total = plan.total_draws();
    validate_posterior_draw_buffer(param_draws_row_major, total, p, "avg_slopes_posterior")?;

    let pre = prepare_aux_and_groups_pre(newdata, options, "avg_slopes_posterior")?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    let (_, _, kept_rows) = model.eval_slopes_at_params(
        &param_draws_row_major[0..p],
        active_table,
        variable,
        options.scale,
        options.missing,
        offset_slice,
    )?;
    let x_raw = extract_numeric_column_on_rows(active_table, variable, &kept_rows)?;
    let groups_plan =
        build_active_groups(active_table, &pre.weights_aligned, &options.by, &kept_rows)?;
    let k = groups_plan.groups.len();
    let mut draw_cols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(total)).collect();

    for d_idx in 0..total {
        let theta = &param_draws_row_major[d_idx * p..(d_idx + 1) * p];
        let (y_d, s_d, _) = model.eval_slopes_at_params(
            theta,
            active_table,
            variable,
            options.scale,
            options.missing,
            offset_slice,
        )?;
        for (g, grp) in groups_plan.groups.iter().enumerate() {
            draw_cols[g].push(eval_group_slope_scalar(
                kind,
                &x_raw,
                &y_d,
                &s_d,
                &kept_rows,
                &grp.local_indices,
                &grp.norm_weights,
            )?);
        }
    }

    let mut out = Vec::with_capacity(k);
    for (g, grp) in groups_plan.groups.iter().enumerate() {
        let label = format_group_label(variable, Some(kind.as_str()), &grp.by_values);
        let est = PosteriorEstimate::from_draws(
            plan.clone(),
            std::mem::take(&mut draw_cols[g]),
            label.clone(),
        )?;
        out.push((label, est));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Internal helpers: contrast Dual evaluation, shifts, grouping, VCOV, scope
// ---------------------------------------------------------------------------

struct MarginalUncondParts {
    h1: f64,
    h0: f64,
    bar1: f64,
    bar0: f64,
    p1_g: Vec<f64>,
    p0_g: Vec<f64>,
}

struct AvgComparisonItem {
    contrast_label: String,
    by_values: Vec<(String, String)>,
    value: f64,
    grad: Vec<f64>,
    raw_row_indices: Vec<usize>,
    norm_weights: Vec<f64>,
    unit_values: Vec<f64>,
    /// Populated for `*Avg` marginal contrasts.
    marginal_uncond_parts: Option<MarginalUncondParts>,
}

struct AvgComparisonsCore {
    items: Vec<AvgComparisonItem>,
    weight_kind: so_core::WeightKind,
    n_obs: usize,
    n_active: usize,
}

fn compute_avg_comparisons_core<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    newdata: &TableView<'_>,
    variable: &str,
    shift: &VariableShift,
    contrast: &ContrastKind,
    options: &PostOptions,
) -> SoResult<AvgComparisonsCore> {
    let base = prepare_comparison_baseline(
        model,
        None,
        newdata,
        variable,
        options,
        &options.by,
        "avg_comparisons",
    )?;
    let base_view_owned = base.table.as_ref().map(Table::as_view);
    let base_table = base_view_owned.as_ref().unwrap_or(newdata);
    let base_offset = base.offset.as_deref();
    let n_base = base.raw_rows.len();
    let base_kept_identity: Vec<usize> = (0..n_base).collect();

    let pairs = build_contrast_pairs(
        model,
        base_table,
        variable,
        shift,
        &base.weights,
        MissingPolicy::Raise,
    )?;
    let groups_plan =
        build_active_groups(base_table, &base.weights, &options.by, &base_kept_identity)?;

    let p = model.params().len();
    let mut items = Vec::new();
    let last_n_obs = n_base;
    let last_n_active = groups_plan.n_active;

    for pair in &pairs {
        let t0 = replace_column_view(base_table, variable, pair.col0.as_view())?;
        let t1 = replace_column_view(base_table, variable, pair.col1.as_view())?;

        if contrast.is_marginal_avg() {
            // Marginal-of-averages h(bar_p1, bar_p0): two single-pass grouped GEMV/GEMMs with
            // pre-contraction `kept_rows` verification (prevents OOB panic if e.g. `sunab`
            // `g_max` filtering drops rows under counterfactual shift).
            let (avgs0, unit0, _) = model.eval_grouped_weighted_predictions_with_builder(
                &t0,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
                &mut |kept0| {
                    if kept0.len() != n_base || kept0 != base_kept_identity.as_slice() {
                        return Err(SoError::InvalidInput(
                            "avg_comparisons: counterfactual shift altered retained row set"
                                .to_owned(),
                        ));
                    }
                    Ok(groups_plan
                        .groups
                        .iter()
                        .map(|g| (g.local_indices.clone(), g.norm_weights.clone()))
                        .collect())
                },
            )?;
            let (avgs1, unit1, _) = model.eval_grouped_weighted_predictions_with_builder(
                &t1,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
                &mut |kept1| {
                    if kept1.len() != n_base || kept1 != base_kept_identity.as_slice() {
                        return Err(SoError::InvalidInput(
                            "avg_comparisons: counterfactual shift altered retained row set"
                                .to_owned(),
                        ));
                    }
                    Ok(groups_plan
                        .groups
                        .iter()
                        .map(|g| (g.local_indices.clone(), g.norm_weights.clone()))
                        .collect())
                },
            )?;
            for (g, grp) in groups_plan.groups.iter().enumerate() {
                let (val, h1, h0) = eval_contrast_dual(
                    contrast,
                    avgs1[g].value,
                    avgs0[g].value,
                    &format!("avg_comparisons({variable}, {})", pair.label),
                )?;
                let mut grad = Vec::with_capacity(p);
                for j in 0..p {
                    let gj = h1 * avgs1[g].grad[j] + h0 * avgs0[g].grad[j];
                    if !gj.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "non-finite marginal comparison gradient".to_owned(),
                        ));
                    }
                    grad.push(gj);
                }
                let raw_row_indices: Vec<usize> = grp
                    .local_indices
                    .iter()
                    .map(|&li| base.raw_rows[li])
                    .collect();
                let p1_g: Vec<f64> = grp.local_indices.iter().map(|&li| unit1[li]).collect();
                let p0_g: Vec<f64> = grp.local_indices.iter().map(|&li| unit0[li]).collect();
                items.push(AvgComparisonItem {
                    contrast_label: pair.label.clone(),
                    by_values: grp.by_values.clone(),
                    value: val,
                    grad,
                    raw_row_indices,
                    norm_weights: grp.norm_weights.clone(),
                    unit_values: Vec::new(),
                    marginal_uncond_parts: Some(MarginalUncondParts {
                        h1,
                        h0,
                        bar1: avgs1[g].value,
                        bar0: avgs0[g].value,
                        p1_g,
                        p0_g,
                    }),
                });
            }
        } else if matches!(contrast, ContrastKind::Difference) {
            // Exact linear contrast h(p1, p0) = p1 - p0 has constant chain weights dh1 = +1,
            // dh0 = -1: contract directly in ONE pass per counterfactual table after verifying
            // `kept_rows` has not changed under the counterfactual shift!
            let (grad0_res, unit0, _) = model.eval_grouped_weighted_predictions_with_builder(
                &t0,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
                &mut |kept0| {
                    if kept0.len() != n_base || kept0 != base_kept_identity.as_slice() {
                        return Err(SoError::InvalidInput(
                            "avg_comparisons: counterfactual shift altered retained row set"
                                .to_owned(),
                        ));
                    }
                    Ok(groups_plan
                        .groups
                        .iter()
                        .map(|g| {
                            (
                                g.local_indices.clone(),
                                g.norm_weights.iter().map(|&w| -w).collect(),
                            )
                        })
                        .collect())
                },
            )?;
            let (grad1_res, unit1, _) = model.eval_grouped_weighted_predictions_with_builder(
                &t1,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
                &mut |kept1| {
                    if kept1.len() != n_base || kept1 != base_kept_identity.as_slice() {
                        return Err(SoError::InvalidInput(
                            "avg_comparisons: counterfactual shift altered retained row set"
                                .to_owned(),
                        ));
                    }
                    Ok(groups_plan
                        .groups
                        .iter()
                        .map(|g| (g.local_indices.clone(), g.norm_weights.clone()))
                        .collect())
                },
            )?;

            for (g, grp) in groups_plan.groups.iter().enumerate() {
                let mut v_sum = NeumaierSum::new();
                let mut u_vals = Vec::with_capacity(grp.local_indices.len());
                for (&li, &w) in grp.local_indices.iter().zip(grp.norm_weights.iter()) {
                    let (hi, _, _) = eval_contrast_dual(
                        contrast,
                        unit1[li],
                        unit0[li],
                        &format!("avg_comparisons({variable}, row {})", base.raw_rows[li]),
                    )?;
                    u_vals.push(hi);
                    v_sum.add(w * hi);
                }
                let val = v_sum.sum();
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "non-finite unit-average comparison".to_owned(),
                    ));
                }
                let mut grad = Vec::with_capacity(p);
                for j in 0..p {
                    let gj = grad1_res[g].grad[j] + grad0_res[g].grad[j];
                    if !gj.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "non-finite unit-average comparison gradient".to_owned(),
                        ));
                    }
                    grad.push(gj);
                }
                let raw_row_indices: Vec<usize> = grp
                    .local_indices
                    .iter()
                    .map(|&li| base.raw_rows[li])
                    .collect();
                items.push(AvgComparisonItem {
                    contrast_label: pair.label.clone(),
                    by_values: grp.by_values.clone(),
                    value: val,
                    grad,
                    raw_row_indices,
                    norm_weights: grp.norm_weights.clone(),
                    unit_values: u_vals,
                    marginal_uncond_parts: None,
                });
            }
        } else {
            let dry0 = model.eval_predictions_and_grad(
                &t0,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
                false,
            )?;
            let dry1 = model.eval_predictions_and_grad(
                &t1,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
                false,
            )?;
            if dry0.kept_rows.len() != n_base
                || dry1.kept_rows.len() != n_base
                || dry0.kept_rows != dry1.kept_rows
            {
                return Err(SoError::InvalidInput(
                    "avg_comparisons: counterfactual shift altered retained row set".to_owned(),
                ));
            }

            // Unit-average sum_{i in G} w_tilde_i h(p_{1i}, p_{0i}):
            // Compute per-row (h_i, w_i * h_{1i}, w_i * h_{0i}) on active rows ONLY, then
            // contract X_1^T u_1 + X_0^T u_0 with ZERO N x p Jacobian allocation!
            let k = groups_plan.groups.len();
            let mut group_vals = Vec::with_capacity(k);
            let mut group_unit_vals = Vec::with_capacity(k);
            let mut adj1_vecs: Vec<Vec<f64>> = Vec::with_capacity(k);
            let mut adj0_vecs: Vec<Vec<f64>> = Vec::with_capacity(k);

            for grp in &groups_plan.groups {
                let mut v_sum = NeumaierSum::new();
                let mut u_vals = Vec::with_capacity(grp.local_indices.len());
                let mut a1 = Vec::with_capacity(grp.local_indices.len());
                let mut a0 = Vec::with_capacity(grp.local_indices.len());
                for (&li, &w) in grp.local_indices.iter().zip(grp.norm_weights.iter()) {
                    let (hi, dh1, dh0) = eval_contrast_dual(
                        contrast,
                        dry1.values[li],
                        dry0.values[li],
                        &format!("avg_comparisons({variable}, row {})", base.raw_rows[li]),
                    )?;
                    u_vals.push(hi);
                    v_sum.add(w * hi);
                    a1.push(w * dh1);
                    a0.push(w * dh0);
                }
                let val = v_sum.sum();
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "non-finite unit-average comparison".to_owned(),
                    ));
                }
                group_vals.push(val);
                group_unit_vals.push(u_vals);
                adj1_vecs.push(a1);
                adj0_vecs.push(a0);
            }

            let g1_slices: Vec<(&[usize], &[f64])> = groups_plan
                .groups
                .iter()
                .zip(adj1_vecs.iter())
                .map(|(g, a)| (g.local_indices.as_slice(), a.as_slice()))
                .collect();
            let g0_slices: Vec<(&[usize], &[f64])> = groups_plan
                .groups
                .iter()
                .zip(adj0_vecs.iter())
                .map(|(g, a)| (g.local_indices.as_slice(), a.as_slice()))
                .collect();

            let (grad1_res, _, _) = model.eval_grouped_weighted_predictions_and_grad(
                &t1,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
                &g1_slices,
            )?;
            let (grad0_res, _, _) = model.eval_grouped_weighted_predictions_and_grad(
                &t0,
                options.scale,
                MissingPolicy::Raise,
                base_offset,
                &g0_slices,
            )?;

            for (g, grp) in groups_plan.groups.iter().enumerate() {
                let mut grad = Vec::with_capacity(p);
                for j in 0..p {
                    let gj = grad1_res[g].grad[j] + grad0_res[g].grad[j];
                    if !gj.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "non-finite unit-average comparison gradient".to_owned(),
                        ));
                    }
                    grad.push(gj);
                }
                let raw_row_indices: Vec<usize> = grp
                    .local_indices
                    .iter()
                    .map(|&li| base.raw_rows[li])
                    .collect();
                items.push(AvgComparisonItem {
                    contrast_label: pair.label.clone(),
                    by_values: grp.by_values.clone(),
                    value: group_vals[g],
                    grad,
                    raw_row_indices,
                    norm_weights: grp.norm_weights.clone(),
                    unit_values: std::mem::take(&mut group_unit_vals[g]),
                    marginal_uncond_parts: None,
                });
            }
        }
    }

    Ok(AvgComparisonsCore {
        items,
        weight_kind: base.weights.kind(),
        n_obs: last_n_obs,
        n_active: last_n_active,
    })
}

/// Evaluate $h(p_1, p_0)$ and exact partial derivatives $(\partial h / \partial p_1, \partial h / \partial p_0)$
/// via [`so_autodiff::Dual`], enforcing all ADR-006 §1.2 domain guards.
pub(crate) fn eval_contrast_dual(
    kind: &ContrastKind,
    p1: f64,
    p0: f64,
    ctx: &str,
) -> SoResult<(f64, f64, f64)> {
    if !p1.is_finite() || !p0.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{ctx}: non-finite counterfactual predictions ({p1}, {p0})"
        )));
    }
    let (val, d1, d0) = match kind {
        ContrastKind::Difference => (p1 - p0, 1.0, -1.0),
        ContrastKind::Ratio | ContrastKind::RatioAvg => {
            if p0 == 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{ctx}: Ratio contrast is undefined when baseline p0 == 0.0"
                )));
            }
            let r1 = Dual::variable(p1) / Dual::constant(p0);
            let r0 = Dual::constant(p1) / Dual::variable(p0);
            (r1.val, r1.deriv, r0.deriv)
        }
        ContrastKind::LnRatio | ContrastKind::LnRatioAvg => {
            if p1 <= 0.0 || p0 <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{ctx}: LnRatio contrast requires strictly positive predictions (got p1={p1}, p0={p0})"
                )));
            }
            // Cancellation-free primal when |p1 - p0| < 0.5 * p0.
            let val = if (p1 - p0).abs() < 0.5 * p0 {
                ((p1 - p0) / p0).ln_1p()
            } else {
                p1.ln() - p0.ln()
            };
            let r1 = Dual::variable(p1).ln() - Dual::constant(p0).ln();
            let r0 = Dual::constant(p1).ln() - Dual::variable(p0).ln();
            (val, r1.deriv, r0.deriv)
        }
        ContrastKind::Lift | ContrastKind::LiftAvg => {
            if p0 == 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{ctx}: Lift contrast is undefined when baseline p0 == 0.0"
                )));
            }
            let r1 = (Dual::variable(p1) - Dual::constant(p0)) / Dual::constant(p0);
            let r0 = (Dual::constant(p1) - Dual::variable(p0)) / Dual::variable(p0);
            (r1.val, r1.deriv, r0.deriv)
        }
        ContrastKind::OddsRatio | ContrastKind::OddsRatioAvg => {
            if !(p1 > 0.0 && p1 < 1.0 && p0 > 0.0 && p0 < 1.0) {
                return Err(SoError::InvalidInput(format!(
                    "{ctx}: OddsRatio contrast requires probabilities strictly in (0, 1) (got p1={p1}, p0={p0})"
                )));
            }
            let r1 = (Dual::variable(p1).logit() - Dual::constant(p0).logit()).exp();
            let r0 = (Dual::constant(p1).logit() - Dual::variable(p0).logit()).exp();
            (r1.val, r1.deriv, r0.deriv)
        }
        ContrastKind::LnOddsRatio | ContrastKind::LnOddsRatioAvg => {
            if !(p1 > 0.0 && p1 < 1.0 && p0 > 0.0 && p0 < 1.0) {
                return Err(SoError::InvalidInput(format!(
                    "{ctx}: LnOddsRatio contrast requires probabilities strictly in (0, 1) (got p1={p1}, p0={p0})"
                )));
            }
            let r1 = Dual::variable(p1).logit() - Dual::constant(p0).logit();
            let r0 = Dual::constant(p1).logit() - Dual::variable(p0).logit();
            (r1.val, r1.deriv, r0.deriv)
        }
        ContrastKind::Custom(f) => {
            let r1 = f(Dual::variable(p1), Dual::constant(p0))?;
            let r0 = f(Dual::constant(p1), Dual::variable(p0))?;
            (r1.val, r1.deriv, r0.deriv)
        }
    };
    if !val.is_finite() || !d1.is_finite() || !d0.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{ctx}: contrast evaluation overflowed to non-finite value or derivative"
        )));
    }
    Ok((val, d1, d0))
}

struct ContrastPair {
    label: String,
    col0: OwnedColumn,
    col1: OwnedColumn,
}

fn build_contrast_pairs<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    table: &TableView<'_>,
    variable: &str,
    shift: &VariableShift,
    weights: &Weights,
    missing: MissingPolicy,
) -> SoResult<Vec<ContrastPair>> {
    let col = table.column(variable)?;
    let n = table.nrows();
    let is_formula_cat = model
        .formula_encoding()
        .is_some_and(|e| e.categorical_levels.contains_key(variable));

    match col {
        ColumnView::F64(s) if !is_formula_cat => {
            build_numeric_contrast_pairs(variable, s, shift, weights, missing)
        }
        ColumnView::I64(s) if !is_formula_cat => {
            const MAX_EXACT: u64 = 1_u64 << 53;
            let mut fvals = Vec::with_capacity(n);
            for (idx, &v) in s.iter().enumerate() {
                if v.unsigned_abs() > MAX_EXACT {
                    return Err(SoError::InvalidInput(format!(
                        "integer value {v} in `{variable}` at row {idx} exceeds exact f64 precision (2^53)"
                    )));
                }
                fvals.push(v as f64);
            }
            build_numeric_contrast_pairs(variable, &fvals, shift, weights, missing)
        }
        ColumnView::Bool(s) => build_bool_contrast_pairs(variable, s, shift),
        ColumnView::Categorical { codes, levels } => {
            let dict = model
                .formula_encoding()
                .and_then(|e| e.categorical_levels.get(variable))
                .map_or(levels, |st| st.levels.as_slice());
            build_categorical_contrast_pairs(variable, codes, levels, dict, shift)
        }
        ColumnView::I64(s) => {
            // I64 treated as categorical by FormulaEncoding::categorical_levels.
            let dict: Vec<String> = model
                .formula_encoding()
                .and_then(|e| e.categorical_levels.get(variable))
                .map(|st| st.levels.clone())
                .unwrap_or_else(|| {
                    let set: BTreeSet<i64> = s.iter().copied().collect();
                    set.into_iter().map(|v| v.to_string()).collect()
                });
            let pairs = factor_level_pairs(variable, &dict, shift)?;
            let mut out = Vec::with_capacity(pairs.len());
            for (ref_lvl, tgt_lvl) in pairs {
                let v0: i64 = ref_lvl.parse().map_err(|_| {
                    SoError::InvalidInput(format!(
                        "invalid integer level `{ref_lvl}` for column `{variable}`"
                    ))
                })?;
                let v1: i64 = tgt_lvl.parse().map_err(|_| {
                    SoError::InvalidInput(format!(
                        "invalid integer level `{tgt_lvl}` for column `{variable}`"
                    ))
                })?;
                out.push(ContrastPair {
                    label: format!("{ref_lvl} -> {tgt_lvl}"),
                    col0: OwnedColumn::I64(vec![v0; n]),
                    col1: OwnedColumn::I64(vec![v1; n]),
                });
            }
            Ok(out)
        }
        ColumnView::F64(_) => Err(SoError::InvalidInput(format!(
            "cannot apply contrast on `{variable}` with incompatible categorical encoding"
        ))),
    }
}

fn build_numeric_contrast_pairs(
    variable: &str,
    values: &[f64],
    shift: &VariableShift,
    weights: &Weights,
    missing: MissingPolicy,
) -> SoResult<Vec<ContrastPair>> {
    let n = values.len();
    for (idx, &v) in values.iter().enumerate() {
        if v.is_infinite() {
            return Err(SoError::NonFiniteInput {
                name: variable.to_owned(),
                index: idx,
            });
        }
        if v.is_nan() && matches!(missing, MissingPolicy::Raise) {
            return Err(SoError::NonFiniteInput {
                name: variable.to_owned(),
                index: idx,
            });
        }
    }

    match shift {
        VariableShift::Unit => {
            let col0 = OwnedColumn::F64(values.to_vec());
            let col1 = OwnedColumn::F64(values.iter().map(|&v| v + 1.0).collect());
            Ok(vec![ContrastPair {
                label: "+1".to_owned(),
                col0,
                col1,
            }])
        }
        VariableShift::Step(delta) => {
            if !delta.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "shift delta".to_owned(),
                    index: 0,
                });
            }
            if *delta == 0.0 {
                return Err(SoError::InvalidInput(
                    "VariableShift::Step(delta) requires delta != 0.0".to_owned(),
                ));
            }
            let col0 = OwnedColumn::F64(values.to_vec());
            let col1 = OwnedColumn::F64(values.iter().map(|&v| v + *delta).collect());
            let label = if *delta > 0.0 {
                format!("+{delta}")
            } else {
                format!("{delta}")
            };
            Ok(vec![ContrastPair { label, col0, col1 }])
        }
        VariableShift::Values(low, high) => {
            if !low.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "shift low".to_owned(),
                    index: 0,
                });
            }
            if !high.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "shift high".to_owned(),
                    index: 0,
                });
            }
            Ok(vec![ContrastPair {
                label: format!("{low} -> {high}"),
                col0: OwnedColumn::F64(vec![*low; n]),
                col1: OwnedColumn::F64(vec![*high; n]),
            }])
        }
        VariableShift::Sd => {
            let sd = active_weighted_sd(variable, values, weights)?;
            if sd == 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "VariableShift::Sd requires non-constant column `{variable}` (active SD == 0)"
                )));
            }
            let half = 0.5 * sd;
            let col0 = OwnedColumn::F64(values.iter().map(|&v| v - half).collect());
            let col1 = OwnedColumn::F64(values.iter().map(|&v| v + half).collect());
            Ok(vec![ContrastPair {
                label: "sd".to_owned(),
                col0,
                col1,
            }])
        }
        VariableShift::Iqr => {
            let (q25, q75) = active_weighted_quartiles(variable, values, weights)?;
            Ok(vec![ContrastPair {
                label: "iqr".to_owned(),
                col0: OwnedColumn::F64(vec![q25; n]),
                col1: OwnedColumn::F64(vec![q75; n]),
            }])
        }
        VariableShift::MinMax => {
            let (xmin, xmax) = active_min_max(variable, values, weights)?;
            Ok(vec![ContrastPair {
                label: "minmax".to_owned(),
                col0: OwnedColumn::F64(vec![xmin; n]),
                col1: OwnedColumn::F64(vec![xmax; n]),
            }])
        }
        VariableShift::Levels(_, _)
        | VariableShift::FactorReference
        | VariableShift::FactorPairwise
        | VariableShift::FactorSequential => Err(SoError::InvalidInput(format!(
            "categorical shift {shift:?} cannot be applied to numeric column `{variable}`"
        ))),
    }
}

fn build_bool_contrast_pairs(
    variable: &str,
    values: &[bool],
    shift: &VariableShift,
) -> SoResult<Vec<ContrastPair>> {
    let n = values.len();
    match shift {
        VariableShift::FactorReference
        | VariableShift::FactorPairwise
        | VariableShift::FactorSequential => Ok(vec![ContrastPair {
            label: "false -> true".to_owned(),
            col0: OwnedColumn::Bool(vec![false; n]),
            col1: OwnedColumn::Bool(vec![true; n]),
        }]),
        VariableShift::Levels(a, b) => {
            let b0 = parse_bool_level(variable, a)?;
            let b1 = parse_bool_level(variable, b)?;
            Ok(vec![ContrastPair {
                label: format!("{b0} -> {b1}"),
                col0: OwnedColumn::Bool(vec![b0; n]),
                col1: OwnedColumn::Bool(vec![b1; n]),
            }])
        }
        other => Err(SoError::InvalidInput(format!(
            "numeric shift {other:?} cannot be applied to boolean column `{variable}`; use Levels or FactorReference"
        ))),
    }
}

fn parse_bool_level(variable: &str, s: &str) -> SoResult<bool> {
    match s.to_ascii_lowercase().as_str() {
        "false" | "0" => Ok(false),
        "true" | "1" => Ok(true),
        _ => Err(SoError::InvalidInput(format!(
            "invalid boolean level `{s}` for column `{variable}` (expected `false` or `true`)"
        ))),
    }
}

fn build_categorical_contrast_pairs(
    variable: &str,
    _codes: &[i32],
    col_levels: &[String],
    dict_levels: &[String],
    shift: &VariableShift,
) -> SoResult<Vec<ContrastPair>> {
    let n = _codes.len();
    let pairs = factor_level_pairs(variable, dict_levels, shift)?;
    let mut levels = dict_levels.to_vec();
    for lvl in col_levels {
        if !levels.contains(lvl) {
            levels.push(lvl.clone());
        }
    }
    let mut out = Vec::with_capacity(pairs.len());
    for (ref_lvl, tgt_lvl) in pairs {
        let c0 = levels.iter().position(|l| l == &ref_lvl).ok_or_else(|| {
            SoError::InvalidInput(format!(
                "unknown level `{ref_lvl}` for categorical column `{variable}`"
            ))
        })? as i32;
        let c1 = levels.iter().position(|l| l == &tgt_lvl).ok_or_else(|| {
            SoError::InvalidInput(format!(
                "unknown level `{tgt_lvl}` for categorical column `{variable}`"
            ))
        })? as i32;
        out.push(ContrastPair {
            label: format!("{ref_lvl} -> {tgt_lvl}"),
            col0: OwnedColumn::Categorical {
                codes: vec![c0; n],
                levels: levels.clone(),
            },
            col1: OwnedColumn::Categorical {
                codes: vec![c1; n],
                levels: levels.clone(),
            },
        });
    }
    Ok(out)
}

fn factor_level_pairs(
    variable: &str,
    levels: &[String],
    shift: &VariableShift,
) -> SoResult<Vec<(String, String)>> {
    match shift {
        VariableShift::Levels(a, b) => {
            if !levels.contains(a) {
                return Err(SoError::InvalidInput(format!(
                    "unknown reference level `{a}` for categorical column `{variable}` (valid: [{}])",
                    levels.join(", ")
                )));
            }
            if !levels.contains(b) {
                return Err(SoError::InvalidInput(format!(
                    "unknown target level `{b}` for categorical column `{variable}` (valid: [{}])",
                    levels.join(", ")
                )));
            }
            Ok(vec![(a.clone(), b.clone())])
        }
        VariableShift::FactorReference => {
            if levels.len() < 2 {
                return Err(SoError::InvalidInput(format!(
                    "categorical column `{variable}` needs at least 2 levels for FactorReference"
                )));
            }
            let base = &levels[0];
            Ok(levels[1..]
                .iter()
                .map(|lvl| (base.clone(), lvl.clone()))
                .collect())
        }
        VariableShift::FactorPairwise => {
            if levels.len() < 2 {
                return Err(SoError::InvalidInput(format!(
                    "categorical column `{variable}` needs at least 2 levels for FactorPairwise"
                )));
            }
            let mut out = Vec::new();
            for i in 0..levels.len() {
                for j in (i + 1)..levels.len() {
                    out.push((levels[i].clone(), levels[j].clone()));
                }
            }
            Ok(out)
        }
        VariableShift::FactorSequential => {
            if levels.len() < 2 {
                return Err(SoError::InvalidInput(format!(
                    "categorical column `{variable}` needs at least 2 levels for FactorSequential"
                )));
            }
            Ok(levels
                .windows(2)
                .map(|w| (w[0].clone(), w[1].clone()))
                .collect())
        }
        other => Err(SoError::InvalidInput(format!(
            "numeric shift {other:?} cannot be applied to categorical column `{variable}`; use Levels or FactorReference/FactorPairwise/FactorSequential"
        ))),
    }
}

fn active_finite_pairs(
    variable: &str,
    values: &[f64],
    weights: &Weights,
) -> SoResult<(Vec<usize>, Vec<f64>)> {
    let n = values.len();
    let active_all = weights.active_indices(n);
    let active: Vec<usize> = active_all
        .into_iter()
        .filter(|&i| values[i].is_finite())
        .collect();
    if active.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: format!("active observations for `{variable}`"),
            required: 1,
            actual: 0,
        });
    }
    let w_norm = normalized_group_weights(weights, &active)?;
    Ok((active, w_norm))
}

fn active_weighted_sd(variable: &str, values: &[f64], weights: &Weights) -> SoResult<f64> {
    let (active, w_norm) = active_finite_pairs(variable, values, weights)?;
    if active.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: format!("VariableShift::Sd on `{variable}`"),
            required: 2,
            actual: active.len(),
        });
    }
    let mut mean_sum = NeumaierSum::new();
    for (&i, &w) in active.iter().zip(w_norm.iter()) {
        mean_sum.add(w * values[i]);
    }
    let mu = mean_sum.sum();
    let mut var_sum = NeumaierSum::new();
    for (&i, &w) in active.iter().zip(w_norm.iter()) {
        let d = values[i] - mu;
        var_sum.add(w * d * d);
    }
    let raw_var = var_sum.sum().max(0.0);
    let var = match weights {
        Weights::Uniform => raw_var * (active.len() as f64) / ((active.len() - 1) as f64),
        Weights::Frequency(w) => {
            let nf: f64 = active.iter().map(|&i| w[i]).sum();
            if nf <= 1.0 {
                return Err(SoError::InsufficientObservations {
                    context: format!("VariableShift::Sd frequency weight sum on `{variable}`"),
                    required: 2,
                    actual: 1,
                });
            }
            raw_var * nf / (nf - 1.0)
        }
        Weights::Analytic(_) | Weights::Sampling(_) => raw_var,
    };
    Ok(var.sqrt())
}

fn active_weighted_quartiles(
    variable: &str,
    values: &[f64],
    weights: &Weights,
) -> SoResult<(f64, f64)> {
    let (active, w_norm) = active_finite_pairs(variable, values, weights)?;
    let mut pairs: Vec<(f64, f64)> = active
        .iter()
        .zip(w_norm.iter())
        .map(|(&i, &w)| (values[i], w))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    if matches!(weights, Weights::Uniform) {
        let q25 = unweighted_quantile_type7(&pairs, 0.25);
        let q75 = unweighted_quantile_type7(&pairs, 0.75);
        return Ok((q25, q75));
    }
    let q25 = weighted_quantile_linear(&pairs, 0.25);
    let q75 = weighted_quantile_linear(&pairs, 0.75);
    Ok((q25, q75))
}

fn unweighted_quantile_type7(sorted: &[(f64, f64)], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0].0;
    }
    let h = q * ((n - 1) as f64);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - (lo as f64);
    sorted[lo].0 + frac * (sorted[hi].0 - sorted[lo].0)
}

fn weighted_quantile_linear(sorted: &[(f64, f64)], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0].0;
    }
    // Midpoint empirical CDF positions: p_k = cum_w_k - 0.5 * w_k, rescaled to [0, 1].
    let mut cum = 0.0_f64;
    let mut pos = Vec::with_capacity(n);
    for &(_, w) in sorted {
        pos.push(cum + 0.5 * w);
        cum += w;
    }
    let p0 = pos[0];
    let p_last = pos[n - 1];
    if p_last <= p0 {
        return sorted[0].0;
    }
    let target = p0 + q * (p_last - p0);
    if target <= pos[0] {
        return sorted[0].0;
    }
    if target >= pos[n - 1] {
        return sorted[n - 1].0;
    }
    for k in 0..(n - 1) {
        if target >= pos[k] && target <= pos[k + 1] {
            let denom = pos[k + 1] - pos[k];
            let frac = if denom == 0.0 {
                0.0
            } else {
                (target - pos[k]) / denom
            };
            return sorted[k].0 + frac * (sorted[k + 1].0 - sorted[k].0);
        }
    }
    sorted[n - 1].0
}

fn active_min_max(variable: &str, values: &[f64], weights: &Weights) -> SoResult<(f64, f64)> {
    let (active, _) = active_finite_pairs(variable, values, weights)?;
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    for &i in &active {
        let v = values[i];
        if v < xmin {
            xmin = v;
        }
        if v > xmax {
            xmax = v;
        }
    }
    Ok((xmin, xmax))
}

fn replace_column_view<'a>(
    base: &TableView<'a>,
    target: &'a str,
    replacement: ColumnView<'a>,
) -> SoResult<TableView<'a>> {
    let mut out = TableView::new();
    for (name, col) in base.iter() {
        if name == target {
            out.insert(name, replacement)?;
        } else {
            out.insert(name, col)?;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Aux validation, by-grouping, and active-set partitioning
// ---------------------------------------------------------------------------

struct PreAuxData {
    filtered_table: Option<Table>,
    filtered_offset: Option<Vec<f64>>,
    weights_aligned: Weights,
    /// When `filtered_table` is `Some`, maps filtered row index -> original `newdata` row index.
    filtered_to_raw: Option<Vec<usize>>,
}

impl PreAuxData {
    fn map_to_raw_rows(&self, kept_in_active: &[usize]) -> Vec<usize> {
        match &self.filtered_to_raw {
            None => kept_in_active.to_vec(),
            Some(map) => kept_in_active.iter().map(|&i| map[i]).collect(),
        }
    }
}

struct ComparisonBaseline {
    /// Owned sliced table when filtering occurred (`None` means borrow `newdata` directly).
    table: Option<Table>,
    /// Retained offset aligned with `raw_rows`.
    offset: Option<Vec<f64>>,
    /// Retained weights aligned with `raw_rows`.
    weights: Weights,
    /// Original zero-based row indices in `newdata`.
    raw_rows: Vec<usize>,
}

/// Validate `weights`, `offset`, `by`, `variable`, and all model predictors BEFORE constructing
/// counterfactual contrast pairs (`S2`):
/// - Enforces `MissingPolicy::Raise` on missing categorical codes (`code < 0`) and `NaN` in
///   `variable` and every predictor.
/// - Under `MissingPolicy::Omit`, drops rows missing ANY predictor, `variable`, `offset`,
///   `weights`, or `by` column BEFORE computing `Sd`/`Iqr`/`MinMax` shifts and BEFORE
///   substituting counterfactual values.
fn prepare_comparison_baseline<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    theta_override: Option<&[f64]>,
    newdata: &TableView<'_>,
    variable: &str,
    options: &PostOptions,
    by_cols: &[String],
    context: &str,
) -> SoResult<ComparisonBaseline> {
    model.validate_focal_variable(variable)?;
    let pre = prepare_aux_and_groups_pre_with_by(newdata, options, by_cols, context)?;
    let eval_table = pre.filtered_table.as_ref().map(Table::as_view);
    let active_table = eval_table.as_ref().unwrap_or(newdata);
    let offset_slice = pre.filtered_offset.as_deref().or(options.offset.as_deref());

    // Validate focal `variable` explicitly (catches missing values even if `variable` is not in formula).
    let n_active_in = active_table.nrows();
    let var_col = active_table.column(variable)?;
    let mut var_valid = vec![true; n_active_in];
    match var_col {
        ColumnView::F64(s) => {
            for (idx, &v) in s.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: variable.to_owned(),
                        index: pre.map_to_raw_rows(&[idx])[0],
                    });
                }
                if v.is_nan() {
                    match options.missing {
                        MissingPolicy::Raise => {
                            return Err(SoError::NonFiniteInput {
                                name: variable.to_owned(),
                                index: pre.map_to_raw_rows(&[idx])[0],
                            });
                        }
                        MissingPolicy::Omit => var_valid[idx] = false,
                        MissingPolicy::Propagate => {
                            return Err(SoError::InvalidInput(format!(
                                "{context} does not support MissingPolicy::Propagate"
                            )));
                        }
                    }
                }
            }
        }
        ColumnView::Categorical { codes, levels } => {
            for (idx, &c) in codes.iter().enumerate() {
                if c < 0 {
                    match options.missing {
                        MissingPolicy::Raise => {
                            return Err(SoError::NonFiniteInput {
                                name: variable.to_owned(),
                                index: pre.map_to_raw_rows(&[idx])[0],
                            });
                        }
                        MissingPolicy::Omit => var_valid[idx] = false,
                        MissingPolicy::Propagate => {
                            return Err(SoError::InvalidInput(format!(
                                "{context} does not support MissingPolicy::Propagate"
                            )));
                        }
                    }
                } else if (c as usize) >= levels.len() {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: categorical code {c} in `{variable}` out of bounds for {} level(s)",
                        levels.len()
                    )));
                }
            }
        }
        ColumnView::I64(_) | ColumnView::Bool(_) => {}
    }

    // Run baseline predictor evaluation on `active_table` to enforce missingness across ALL predictors.
    let pred_kept = match theta_override {
        Some(theta) => {
            let (_, kept) = model.eval_predictions_at_params(
                theta,
                active_table,
                options.scale,
                options.missing,
                offset_slice,
            )?;
            kept
        }
        None => {
            let dry = model.eval_predictions_and_grad(
                active_table,
                options.scale,
                options.missing,
                offset_slice,
                false,
            )?;
            dry.kept_rows
        }
    };

    let base_kept_in_active: Vec<usize> = pred_kept.into_iter().filter(|&r| var_valid[r]).collect();
    if base_kept_in_active.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} (all rows dropped by MissingPolicy::Omit)"),
            required: 1,
            actual: 0,
        });
    }

    let raw_rows = pre.map_to_raw_rows(&base_kept_in_active);
    let weights = pre.weights_aligned.select_rows(&base_kept_in_active)?;
    let offset = offset_slice.map(|off| base_kept_in_active.iter().map(|&r| off[r]).collect());
    let table = if base_kept_in_active.len() == n_active_in {
        pre.filtered_table
    } else {
        Some(slice_table_rows(active_table, &base_kept_in_active)?)
    };

    Ok(ComparisonBaseline {
        table,
        offset,
        weights,
        raw_rows,
    })
}

fn prepare_aux_and_groups_pre(
    newdata: &TableView<'_>,
    options: &PostOptions,
    context: &str,
) -> SoResult<PreAuxData> {
    prepare_aux_and_groups_pre_with_by(newdata, options, &options.by, context)
}

fn prepare_aux_and_groups_pre_with_by(
    newdata: &TableView<'_>,
    options: &PostOptions,
    by_cols: &[String],
    context: &str,
) -> SoResult<PreAuxData> {
    let n_raw = newdata.nrows();
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // 1. Unconditional ±Inf scan on weights, offset, and `by` columns BEFORE policy checks.
    if let Some(w) = options.weights.as_slice() {
        if w.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} weights"),
                expected: n_raw,
                actual: w.len(),
            });
        }
        for (idx, &v) in w.iter().enumerate() {
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "weights".to_owned(),
                    index: idx,
                });
            }
        }
    }
    if let Some(off) = &options.offset {
        if off.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} offset"),
                expected: n_raw,
                actual: off.len(),
            });
        }
        for (idx, &v) in off.iter().enumerate() {
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "offset".to_owned(),
                    index: idx,
                });
            }
        }
    }
    for by_col in by_cols {
        let col = newdata.column(by_col)?;
        if let ColumnView::F64(s) = col {
            for (idx, &v) in s.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: by_col.clone(),
                        index: idx,
                    });
                }
            }
        }
    }

    // 2. Reject MissingPolicy::Propagate.
    options.missing.validate_for_estimation(context)?;

    // 3. Check NaN/missingness in weights, offset, and `by` columns.
    let mut valid = vec![true; n_raw];
    if let Some(w) = options.weights.as_slice() {
        for (idx, &v) in w.iter().enumerate() {
            if v.is_nan() {
                match options.missing {
                    MissingPolicy::Raise => {
                        return Err(SoError::NonFiniteInput {
                            name: "weights".to_owned(),
                            index: idx,
                        });
                    }
                    MissingPolicy::Omit => valid[idx] = false,
                    MissingPolicy::Propagate => {
                        return Err(SoError::InvalidInput(format!(
                            "{context} does not support MissingPolicy::Propagate"
                        )));
                    }
                }
            }
        }
    }
    if let Some(off) = &options.offset {
        for (idx, &v) in off.iter().enumerate() {
            if v.is_nan() {
                match options.missing {
                    MissingPolicy::Raise => {
                        return Err(SoError::NonFiniteInput {
                            name: "offset".to_owned(),
                            index: idx,
                        });
                    }
                    MissingPolicy::Omit => valid[idx] = false,
                    MissingPolicy::Propagate => {
                        return Err(SoError::InvalidInput(format!(
                            "{context} does not support MissingPolicy::Propagate"
                        )));
                    }
                }
            }
        }
    }
    for by_col in by_cols {
        let col = newdata.column(by_col)?;
        match col {
            ColumnView::F64(s) => {
                for (idx, &v) in s.iter().enumerate() {
                    if v.is_nan() {
                        match options.missing {
                            MissingPolicy::Raise => {
                                return Err(SoError::NonFiniteInput {
                                    name: by_col.clone(),
                                    index: idx,
                                });
                            }
                            MissingPolicy::Omit => valid[idx] = false,
                            MissingPolicy::Propagate => {
                                return Err(SoError::InvalidInput(format!(
                                    "{context} does not support MissingPolicy::Propagate"
                                )));
                            }
                        }
                    }
                }
            }
            ColumnView::Categorical { codes, levels } => {
                for (idx, &c) in codes.iter().enumerate() {
                    if c < 0 {
                        match options.missing {
                            MissingPolicy::Raise => {
                                return Err(SoError::NonFiniteInput {
                                    name: by_col.clone(),
                                    index: idx,
                                });
                            }
                            MissingPolicy::Omit => valid[idx] = false,
                            MissingPolicy::Propagate => {
                                return Err(SoError::InvalidInput(format!(
                                    "{context} does not support MissingPolicy::Propagate"
                                )));
                            }
                        }
                    } else if (c as usize) >= levels.len() {
                        return Err(SoError::InvalidInput(format!(
                            "{context}: categorical code {c} in `by` column `{by_col}` out of bounds"
                        )));
                    }
                }
            }
            ColumnView::I64(_) | ColumnView::Bool(_) => {}
        }
    }

    if valid.iter().all(|&ok| ok) {
        options.weights.validate_len(n_raw)?;
        return Ok(PreAuxData {
            filtered_table: None,
            filtered_offset: None,
            weights_aligned: options.weights.clone(),
            filtered_to_raw: None,
        });
    }

    let keep_idx: Vec<usize> = valid
        .into_iter()
        .enumerate()
        .filter_map(|(idx, ok)| ok.then_some(idx))
        .collect();
    if keep_idx.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} (all rows dropped by MissingPolicy::Omit)"),
            required: 1,
            actual: 0,
        });
    }
    let filtered_table = slice_table_rows(newdata, &keep_idx)?;
    let filtered_offset = options
        .offset
        .as_ref()
        .map(|off| keep_idx.iter().map(|&r| off[r]).collect());
    let weights_aligned = options.weights.select_rows(&keep_idx)?;
    Ok(PreAuxData {
        filtered_table: Some(filtered_table),
        filtered_offset,
        weights_aligned,
        filtered_to_raw: Some(keep_idx),
    })
}

fn slice_table_rows(table: &TableView<'_>, rows: &[usize]) -> SoResult<Table> {
    let mut out = Table::new();
    for (name, col) in table.iter() {
        let owned = match col {
            ColumnView::F64(s) => OwnedColumn::F64(rows.iter().map(|&r| s[r]).collect()),
            ColumnView::I64(s) => OwnedColumn::I64(rows.iter().map(|&r| s[r]).collect()),
            ColumnView::Bool(s) => OwnedColumn::Bool(rows.iter().map(|&r| s[r]).collect()),
            ColumnView::Categorical { codes, levels } => OwnedColumn::Categorical {
                codes: rows.iter().map(|&r| codes[r]).collect(),
                levels: levels.to_vec(),
            },
        };
        out.insert(name, owned)?;
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GroupAtom {
    F64(u64),
    I64(i64),
    Bool(bool),
    Cat(usize, String),
}

impl Ord for GroupAtom {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::F64(a), Self::F64(b)) => f64::from_bits(*a).total_cmp(&f64::from_bits(*b)),
            (Self::I64(a), Self::I64(b)) => a.cmp(b),
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Cat(ca, sa), Self::Cat(cb, sb)) => sa.cmp(sb).then_with(|| ca.cmp(cb)),
            _ => Ordering::Equal,
        }
    }
}

impl PartialOrd for GroupAtom {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl GroupAtom {
    fn display_string(&self) -> String {
        match self {
            Self::F64(bits) => {
                let v = f64::from_bits(*bits);
                if v == 0.0 {
                    "0".to_owned()
                } else {
                    format!("{v}")
                }
            }
            Self::I64(v) => v.to_string(),
            Self::Bool(v) => v.to_string(),
            Self::Cat(_, s) => s.clone(),
        }
    }
}

struct ActiveGroup {
    by_values: Vec<(String, String)>,
    /// Indices into `kept_rows` (`0..kept_rows.len()`).
    local_indices: Vec<usize>,
    /// Power-of-two equilibrated normalized weights summing to `1.0`.
    norm_weights: Vec<f64>,
}

struct ActiveGroupsPlan {
    groups: Vec<ActiveGroup>,
    n_active: usize,
}

fn build_active_groups(
    table: &TableView<'_>,
    weights_aligned: &Weights,
    by_cols: &[String],
    kept_rows: &[usize],
) -> SoResult<ActiveGroupsPlan> {
    let weights_ret = weights_aligned.select_rows(kept_rows)?;
    let n_ret = kept_rows.len();
    let active_local = weights_ret.active_indices(n_ret);
    if active_local.is_empty() {
        return Err(SoError::InvalidInput(
            "no strictly positive active weights (w_i > 0) remain after omission".to_owned(),
        ));
    }
    let n_active = active_local.len();

    if by_cols.is_empty() {
        let norm_weights = normalized_group_weights(&weights_ret, &active_local)?;
        return Ok(ActiveGroupsPlan {
            groups: vec![ActiveGroup {
                by_values: Vec::new(),
                local_indices: active_local,
                norm_weights,
            }],
            n_active,
        });
    }

    let mut cols = Vec::with_capacity(by_cols.len());
    for name in by_cols {
        cols.push((name.as_str(), table.column(name)?));
    }

    let mut buckets: BTreeMap<Vec<GroupAtom>, Vec<usize>> = BTreeMap::new();
    for &li in &active_local {
        let raw_r = kept_rows[li];
        let mut key = Vec::with_capacity(cols.len());
        for &(_, col) in &cols {
            let atom = match col {
                ColumnView::F64(s) => {
                    let v = s[raw_r];
                    let canon = if v == 0.0 { 0.0_f64 } else { v };
                    GroupAtom::F64(canon.to_bits())
                }
                ColumnView::I64(s) => GroupAtom::I64(s[raw_r]),
                ColumnView::Bool(s) => GroupAtom::Bool(s[raw_r]),
                ColumnView::Categorical { codes, levels } => {
                    let c = codes[raw_r] as usize;
                    GroupAtom::Cat(c, levels[c].clone())
                }
            };
            key.push(atom);
        }
        buckets.entry(key).or_default().push(li);
    }

    let mut groups = Vec::with_capacity(buckets.len());
    for (key, local_indices) in buckets {
        let norm_weights = normalized_group_weights(&weights_ret, &local_indices)?;
        let by_values: Vec<(String, String)> = by_cols
            .iter()
            .zip(key.iter())
            .map(|(col_name, atom)| (col_name.clone(), atom.display_string()))
            .collect();
        groups.push(ActiveGroup {
            by_values,
            local_indices,
            norm_weights,
        });
    }

    Ok(ActiveGroupsPlan { groups, n_active })
}

fn delta_se_and_optional_vcov(
    jac: MatRef<'_, f64>,
    vcov: MatRef<'_, f64>,
    materialize_vcov: bool,
    ctx: &str,
) -> SoResult<(Vec<f64>, Option<Mat<f64>>)> {
    let m = jac.nrows();
    let p = jac.ncols();
    let diag_sqrt = vcov_diag_sqrt(vcov);
    let jv = mat_mul(jac, vcov)?;
    if materialize_vcov {
        let mut v_post = mat_mul_t(jv.as_ref(), jac)?;
        symmetrize(&mut v_post)?;
        let mut ses = Vec::with_capacity(m);
        for i in 0..m {
            let mut abs_jv_j = 0.0_f64;
            let mut diag_s = 0.0_f64;
            for j in 0..p {
                abs_jv_j += (jv[(i, j)] * jac[(i, j)]).abs();
                diag_s += jac[(i, j)].abs() * diag_sqrt[j];
            }
            let scale_ref = (diag_s * diag_s).max(abs_jv_j);
            ses.push(variance_to_se(v_post[(i, i)], scale_ref, ctx)?);
        }
        Ok((ses, Some(v_post)))
    } else {
        let mut ses = Vec::with_capacity(m);
        for i in 0..m {
            let mut sum = NeumaierSum::new();
            let mut abs_jv_j = 0.0_f64;
            let mut diag_s = 0.0_f64;
            for j in 0..p {
                let prod = jv[(i, j)] * jac[(i, j)];
                sum.add(prod);
                abs_jv_j += prod.abs();
                diag_s += jac[(i, j)].abs() * diag_sqrt[j];
            }
            let scale_ref = (diag_s * diag_s).max(abs_jv_j);
            ses.push(variance_to_se(sum.sum(), scale_ref, ctx)?);
        }
        Ok((ses, None))
    }
}

fn format_indexed_label(prefix: &str, row_id: usize) -> String {
    let mut digits = [0u8; 20];
    let mut pos = digits.len();
    let mut n = row_id;
    if n == 0 {
        pos -= 1;
        digits[pos] = b'0';
    } else {
        while n > 0 {
            pos -= 1;
            digits[pos] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    let digit_len = digits.len() - pos;
    let mut out = String::with_capacity(prefix.len() + digit_len + 1);
    out.push_str(prefix);
    if let Ok(s) = std::str::from_utf8(&digits[pos..]) {
        out.push_str(s);
    }
    out.push(']');
    out
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper assembling PostResult for unit-level predictions and slopes"
)]
fn build_unit_post_result<M: DifferentiablePredictor + ?Sized>(
    model: &M,
    options: &PostOptions,
    dist: InferenceDist,
    term: Option<String>,
    contrast: Option<String>,
    values: Vec<f64>,
    ses: Vec<f64>,
    vcov: Option<Mat<f64>>,
    kept_rows: Vec<usize>,
    n_active: usize,
) -> SoResult<PostResult> {
    let n = values.len();
    let crit = dist.two_sided_crit(options.conf_level)?;
    let prefix = match (&term, &contrast) {
        (Some(t), Some(c)) => format!("{t}[{c}]["),
        (Some(t), None) => format!("{t}["),
        _ => "row[".to_owned(),
    };
    let mut rows = Vec::with_capacity(n);
    let mut row_names = Vec::with_capacity(n);
    for i in 0..n {
        let est = values[i];
        let se = ses[i];
        let (stat, p_val, conf_int, equivalence) = compute_wald_inference_with_crit(
            est,
            se,
            options.null_value,
            options.conf_level,
            crit,
            dist,
            options.equivalence,
        )?;
        let row_id = kept_rows[i];
        row_names.push(format_indexed_label(&prefix, row_id));
        rows.push(PostRow {
            row_id: Some(row_id),
            term: term.clone(),
            contrast: contrast.clone(),
            by_values: Vec::new(),
            estimate: est,
            std_error: se,
            statistic: stat,
            p_value: p_val,
            conf_int,
            equivalence,
        });
    }
    Ok(PostResult {
        rows,
        row_names,
        estimates: values,
        vcov,
        scale: options.scale,
        variance_scope: VarianceScope::Conditional,
        dist,
        vcov_kind: model.vcov_kind(),
        weight_kind: options.weights.kind(),
        n_obs: n,
        n_active,
    })
}

fn format_group_label(base: &str, sub: Option<&str>, by_values: &[(String, String)]) -> String {
    let mut s = match sub {
        Some(tag) => format!("{base}[{tag}]"),
        None => base.to_owned(),
    };
    if !by_values.is_empty() {
        let parts: Vec<String> = by_values.iter().map(|(k, v)| format!("{k}={v}")).collect();
        s.push('[');
        s.push_str(&parts.join(","));
        s.push(']');
    }
    s
}

fn validate_unconditional_scope(
    anchor_rows: &Rows,
    scope: VarianceScope,
    eval_rows: Option<&Rows>,
    weights: &Weights,
    newdata_nrows: usize,
    context: &str,
) -> SoResult<()> {
    if scope != VarianceScope::Unconditional {
        return Ok(());
    }
    let rows = eval_rows.ok_or_else(|| {
        SoError::InvalidInput(format!(
            "{context}: VarianceScope::Unconditional requires observed eval_rows on the same root Sample (synthetic datagrid cannot be used with Unconditional scope)"
        ))
    })?;
    if !rows.same_root(anchor_rows) {
        return Err(SoError::InvalidInput(format!(
            "{context}: eval_rows does not belong to the same root Sample"
        )));
    }
    if rows.len() != newdata_nrows {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} eval_rows vs newdata"),
            expected: newdata_nrows,
            actual: rows.len(),
        });
    }
    if matches!(weights, Weights::Frequency(_)) {
        return Err(SoError::UnsupportedOperation(format!(
            "{context}: VarianceScope::Unconditional does not support compressed Weights::Frequency because each Sample row represents one independent unit; expand rows or use Uniform/Analytic/Sampling weights"
        )));
    }
    Ok(())
}

fn subset_weights(weights: &Weights, raw_indices: &[usize]) -> SoResult<Weights> {
    match weights {
        Weights::Uniform => Ok(Weights::Uniform),
        Weights::Frequency(w) => Weights::frequency(raw_indices.iter().map(|&r| w[r]).collect()),
        Weights::Analytic(w) => Weights::analytic(raw_indices.iter().map(|&r| w[r]).collect()),
        Weights::Sampling(w) => Weights::sampling(raw_indices.iter().map(|&r| w[r]).collect()),
    }
}

// ---------------------------------------------------------------------------
// Bootstrap & Posterior scalar reduction helpers
// ---------------------------------------------------------------------------

fn validate_posterior_draw_buffer(
    draws: &[f64],
    total_draws: usize,
    p: usize,
    context: &str,
) -> SoResult<()> {
    let expected = total_draws.checked_mul(p).ok_or_else(|| {
        SoError::InvalidInput(format!("{context}: draw buffer length overflowed"))
    })?;
    if draws.len() != expected {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} param_draws_row_major"),
            expected,
            actual: draws.len(),
        });
    }
    for (idx, &v) in draws.iter().enumerate() {
        if !v.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "param_draws_row_major".to_owned(),
                index: idx,
            });
        }
    }
    Ok(())
}

fn map_bootstrap_frame_indices(
    plan: &crate::resample::ResamplingPlan,
    scope: VarianceScope,
    eval_rows: Option<&Rows>,
    mapped_raw_rows: &[usize],
) -> SoResult<Option<Vec<usize>>> {
    if scope != VarianceScope::Unconditional {
        return Ok(None);
    }
    let rows = eval_rows.ok_or_else(|| {
        SoError::InvalidInput("VarianceScope::Unconditional requires observed eval_rows".to_owned())
    })?;
    let retained_rows = rows.select_local_indices(mapped_raw_rows)?;
    let frame_idx = plan.map_subgroup_rows(&retained_rows)?;
    Ok(Some(frame_idx))
}

fn fill_multiplicities(indices: &[usize], mult_buf: &mut [usize]) {
    mult_buf.fill(0);
    for &idx in indices {
        mult_buf[idx] += 1;
    }
}

fn fill_jackknife_mask(
    plan: &crate::resample::ResamplingPlan,
    unit_u: usize,
    mult_buf: &mut [usize],
) {
    mult_buf.fill(1);
    match plan.scheme() {
        ResamplingScheme::IidUnits => {
            if unit_u < mult_buf.len() {
                mult_buf[unit_u] = 0;
            }
        }
        ResamplingScheme::OneWayCluster => {
            if let Some(members) = plan.cluster_members(unit_u) {
                for &m in members {
                    if m < mult_buf.len() {
                        mult_buf[m] = 0;
                    }
                }
            }
        }
        ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => {}
    }
}

fn resampled_norm_weights(
    local_indices: &[usize],
    base_norm_weights: &[f64],
    frame_map: &[usize],
    mult_buf: &[usize],
) -> SoResult<Vec<f64>> {
    let mut sum = NeumaierSum::new();
    let mut raw = Vec::with_capacity(local_indices.len());
    for (&li, &w) in local_indices.iter().zip(base_norm_weights.iter()) {
        let m = mult_buf[frame_map[li]] as f64;
        let rw = w * m;
        raw.push(rw);
        sum.add(rw);
    }
    let total = sum.sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "resampled bootstrap group has zero active weight".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    Ok(raw.into_iter().map(|rw| rw / total).collect())
}

fn weighted_avg_slice(vals: &[f64], local_indices: &[usize], weights: &[f64]) -> SoResult<f64> {
    let mut sum = NeumaierSum::new();
    for (&li, &w) in local_indices.iter().zip(weights.iter()) {
        sum.add(w * vals[li]);
    }
    let out = sum.sum();
    if !out.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite weighted average".to_owned(),
        ));
    }
    Ok(out)
}

fn weighted_avg_resampled(
    vals: &[f64],
    local_indices: &[usize],
    base_norm_weights: &[f64],
    frame_map: &[usize],
    mult_buf: &[usize],
) -> SoResult<f64> {
    let w_star = resampled_norm_weights(local_indices, base_norm_weights, frame_map, mult_buf)?;
    weighted_avg_slice(vals, local_indices, &w_star)
}

fn eval_group_comparison_scalar(
    contrast: &ContrastKind,
    p1: &[f64],
    p0: &[f64],
    local_indices: &[usize],
    norm_weights: &[f64],
) -> SoResult<f64> {
    if contrast.is_marginal_avg() {
        let bar1 = weighted_avg_slice(p1, local_indices, norm_weights)?;
        let bar0 = weighted_avg_slice(p0, local_indices, norm_weights)?;
        let (val, _, _) =
            eval_contrast_dual(contrast, bar1, bar0, "resampled marginal comparison")?;
        return Ok(val);
    }
    let mut sum = NeumaierSum::new();
    for (&li, &w) in local_indices.iter().zip(norm_weights.iter()) {
        if w == 0.0 {
            continue;
        }
        let (hi, _, _) = eval_contrast_dual(contrast, p1[li], p0[li], "resampled comparison")?;
        sum.add(w * hi);
    }
    let out = sum.sum();
    if !out.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite resampled comparison average".to_owned(),
        ));
    }
    Ok(out)
}

fn eval_group_slope_scalar(
    kind: SlopeKind,
    x_raw: &[f64],
    y_vals: &[f64],
    s_vals: &[f64],
    kept_rows: &[usize],
    local_indices: &[usize],
    norm_weights: &[f64],
) -> SoResult<f64> {
    let mut sum = NeumaierSum::new();
    for (&li, &w) in local_indices.iter().zip(norm_weights.iter()) {
        if w == 0.0 {
            continue;
        }
        let (psi_i, _, _) = slope_kind_value_and_chain_weights(
            kind,
            x_raw[li],
            y_vals[li],
            s_vals[li],
            kept_rows[li],
        )?;
        sum.add(w * psi_i);
    }
    let out = sum.sum();
    if !out.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite resampled slope average".to_owned(),
        ));
    }
    Ok(out)
}
