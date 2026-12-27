#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_core::{MissingPolicy, OwnedColumn, SoError, Table};
use so_formula::{Factor, FixedEffectTerm, Formula};
use so_linalg::{Col, ColPivQrSolver, HdfeSpec, Mat, mat_vec_mul};

fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite comparison got={got}, expected={expected}"
    );
    let scale = expected.abs().max(1.0);
    let err = (got - expected).abs();
    assert!(
        err <= tol * scale,
        "{ctx}: got={got:.16e}, expected={expected:.16e}, err={err:.3e}, tol={:.3e}",
        tol * scale
    );
}

// ============================================================================
// 1. FixedEffectTerm upgrades: firm^year, firm[z1, z2], firm[[z1, z2]]
// ============================================================================

#[test]
fn fe_interaction_caret_and_varying_slope_parsing_and_intercept_rules() {
    // 1. `firm^year` is an exact alias for `firm:year`.
    let f_caret = Formula::parse("y ~ x1 | firm^year").unwrap();
    let f_colon = Formula::parse("y ~ x1 | firm:year").unwrap();
    assert!(!f_caret.has_intercept);
    assert_eq!(f_caret.fe_terms.len(), 1);
    assert_eq!(f_caret.fe_terms, f_colon.fe_terms);
    assert_eq!(
        f_caret.fe_terms[0],
        FixedEffectTerm {
            vars: vec!["firm".to_owned(), "year".to_owned()],
            include_intercept: true,
            slope_vars: Vec::new(),
        }
    );
    assert_eq!(f_caret.fe_terms[0].name(), "firm:year");

    // 2. `firm[z1, z2]` -> include_intercept = true, main RHS has_intercept = false.
    let f_slope = Formula::parse("y ~ x1 + x2 | firm[z1, z2]").unwrap();
    assert!(!f_slope.has_intercept);
    assert_eq!(f_slope.fe_terms.len(), 1);
    assert_eq!(
        f_slope.fe_terms[0],
        FixedEffectTerm {
            vars: vec!["firm".to_owned()],
            include_intercept: true,
            slope_vars: vec!["z1".to_owned(), "z2".to_owned()],
        }
    );
    assert_eq!(f_slope.fe_terms[0].name(), "firm[z1, z2]");
    assert!(f_slope.fe_terms[0].has_slopes());

    // 3. `firm[[z1, z2]]` (slope-only FE) -> include_intercept = false, main RHS default_intercept = true!
    let f_slope_only = Formula::parse("y ~ x1 | firm[[z1, z2]]").unwrap();
    assert!(f_slope_only.has_intercept);
    assert_eq!(
        f_slope_only.fe_terms[0],
        FixedEffectTerm {
            vars: vec!["firm".to_owned()],
            include_intercept: false,
            slope_vars: vec!["z1".to_owned(), "z2".to_owned()],
        }
    );
    assert_eq!(f_slope_only.fe_terms[0].name(), "firm[[z1, z2]]");

    // 4. Explicit `0 +` and `- 1` still suppress intercept under slope-only FE.
    let f_no_int_0 = Formula::parse("y ~ 0 + x1 | firm[[z1, z2]]").unwrap();
    assert!(!f_no_int_0.has_intercept);
    let f_no_int_m1 = Formula::parse("y ~ x1 - 1 | firm[[z1, z2]]").unwrap();
    assert!(!f_no_int_m1.has_intercept);

    // 5. Mixing slope-only FE with an intercept FE absorbs the constant intercept.
    let f_mixed = Formula::parse("y ~ x1 | firm[[z1]] + year").unwrap();
    assert!(!f_mixed.has_intercept);
    assert!(!f_mixed.fe_terms[0].include_intercept);
    assert!(f_mixed.fe_terms[1].include_intercept);

    // 6. Interacted FE with slopes: `firm^year[z]` and `firm^year[[z]]`.
    let f_int_slope = Formula::parse("y ~ x1 | firm^year[z]").unwrap();
    assert!(!f_int_slope.has_intercept);
    assert_eq!(f_int_slope.fe_terms[0].vars, vec!["firm", "year"]);
    assert!(f_int_slope.fe_terms[0].include_intercept);
    assert_eq!(f_int_slope.fe_terms[0].slope_vars, vec!["z"]);

    let f_int_slope_only = Formula::parse("y ~ x1 | firm^year[[z]]").unwrap();
    assert!(f_int_slope_only.has_intercept);
    assert_eq!(f_int_slope_only.fe_terms[0].vars, vec!["firm", "year"]);
    assert!(!f_int_slope_only.fe_terms[0].include_intercept);
    assert_eq!(f_int_slope_only.fe_terms[0].slope_vars, vec!["z"]);

    // 7. Invalid FE bracket syntax returns FormulaError.
    for bad in [
        "y ~ x | firm[]",
        "y ~ x | firm[[]]",
        "y ~ x | firm[[z]",
        "y ~ x | firm[z1][z2]",
        "y ~ x | firm[log(z)]",
    ] {
        assert!(
            matches!(Formula::parse(bad), Err(SoError::FormulaError(_))),
            "expected FormulaError for `{bad}`"
        );
    }
}

#[test]
fn fe_varying_slopes_materialize_hdfe_slope_spec_and_match_adr007_fixture_b_dof() {
    // ADR-007 §5.1 Fixture B varying slopes: N = 24, firm = repeat(0..4, 6), year = tile(0..6, 4)
    let mut firm = Vec::with_capacity(24);
    let mut year = Vec::with_capacity(24);
    let mut year_num = Vec::with_capacity(24);
    for f in 0..4_i64 {
        for t in 0..6_i64 {
            firm.push(f);
            year.push(t);
            year_num.push(t as f64);
        }
    }
    let y_nb = vec![
        14.0, 0.0, 28.0, 9.0, 1.0, 0.0, 0.0, 19.0, 1.0, 2.0, 22.0, 0.0, 8.0, 35.0, 0.0, 0.0, 11.0,
        1.0, 1.0, 0.0, 25.0, 6.0, 17.0, 0.0,
    ];
    let x1 = vec![
        0.8, -0.5, 1.2, -0.3, 0.4, -0.9, -1.1, 0.6, -0.2, 0.9, 0.3, -0.4, 0.5, 1.3, -0.8, 0.1,
        -0.6, 0.7, -0.4, 0.2, 0.7, -1.0, 1.1, -0.3,
    ];
    let x2 = vec![
        -0.3, 0.9, 0.2, -0.7, 1.0, -0.4, 0.6, -0.4, 1.1, -0.5, 0.1, 0.8, -0.9, 0.4, 0.8, -0.2, 0.5,
        -0.6, 1.2, -0.6, -0.1, 0.7, -0.8, 0.3,
    ];
    let z = vec![
        1.0, -0.5, 0.8, -1.2, 0.4, -0.3, -0.7, 1.3, 0.2, -0.9, 0.6, 0.5, 0.5, -1.1, 1.4, -0.3, 0.2,
        -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];

    let tbl = Table::from_columns([
        ("y_nb", OwnedColumn::F64(y_nb)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("firm", OwnedColumn::I64(firm)),
        ("year", OwnedColumn::I64(year)),
        ("year_num", OwnedColumn::F64(year_num)),
        ("z", OwnedColumn::F64(z)),
    ])
    .unwrap();
    let view = tbl.as_view();

    // Case 1: `y_nb ~ x1 + x2 | firm[z]` -> absorbed_dof == 7 (firm 3 has all-zero z)
    let f1 = Formula::parse("y_nb ~ x1 + x2 | firm[z]").unwrap();
    let dm1 = f1.materialize(&view, MissingPolicy::Raise).unwrap();
    assert_eq!(dm1.col_names, vec!["x1", "x2"]);
    assert_eq!(dm1.fe_groups.len(), 1);
    assert_eq!(dm1.fe_slopes.len(), 1);
    assert_eq!(dm1.fe_slopes[0].dim, 0);
    assert!(dm1.fe_slopes[0].include_intercept);
    assert_eq!(dm1.fe_slopes[0].slopes.len(), 1);
    let fe_refs1: Vec<&[usize]> = dm1.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();
    let hdfe1 = HdfeSpec::new(&fe_refs1)
        .unwrap()
        .with_slopes(dm1.fe_slopes.clone())
        .unwrap()
        .prepare()
        .unwrap();
    assert_eq!(hdfe1.absorbed_dof, 7);

    // Case 2: `y_nb ~ x1 | firm[year_num] + year` -> absorbed_dof == 12
    let f2 = Formula::parse("y_nb ~ x1 | firm[year_num] + year").unwrap();
    let dm2 = f2.materialize(&view, MissingPolicy::Raise).unwrap();
    assert_eq!(dm2.fe_groups.len(), 2);
    assert_eq!(dm2.fe_slopes.len(), 1);
    assert_eq!(dm2.fe_slopes[0].dim, 0);
    let fe_refs2: Vec<&[usize]> = dm2.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();
    let hdfe2 = HdfeSpec::new(&fe_refs2)
        .unwrap()
        .with_slopes(dm2.fe_slopes.clone())
        .unwrap()
        .prepare()
        .unwrap();
    assert_eq!(hdfe2.absorbed_dof, 12);

    // Case 3: `y_nb ~ x1 | firm[[z]]` keeps `(Intercept)` on main RHS and `include_intercept == false` on slope spec.
    let f3 = Formula::parse("y_nb ~ x1 | firm[[z]]").unwrap();
    let dm3 = f3.materialize(&view, MissingPolicy::Raise).unwrap();
    assert_eq!(dm3.col_names, vec!["(Intercept)", "x1"]);
    assert_eq!(dm3.fe_slopes.len(), 1);
    assert!(!dm3.fe_slopes[0].include_intercept);

    // Out-of-sample transform preserves `fe_slopes`.
    let dm3_tr = dm3.encoding.transform(&view).unwrap();
    assert_eq!(dm3_tr.fe_slopes, dm3.fe_slopes);

    // ADR-007 N8: ±Inf in varying-slope variable fails unconditionally even under MissingPolicy::Omit.
    let mut bad_z = vec![1.0; 24];
    bad_z[5] = f64::INFINITY;
    let bad_tbl = Table::from_columns([
        ("y_nb", OwnedColumn::F64(vec![1.0; 24])),
        ("x1", OwnedColumn::F64(vec![1.0; 24])),
        ("firm", OwnedColumn::I64((0..24).map(|i| i % 4).collect())),
        ("z", OwnedColumn::F64(bad_z)),
    ])
    .unwrap();
    assert!(matches!(
        f3.materialize(&bad_tbl.as_view(), MissingPolicy::Omit),
        Err(SoError::NonFiniteInput { index: 5, .. })
    ));

    // NaN in varying-slope variable omits cleanly under MissingPolicy::Omit.
    let mut nan_z = vec![1.0; 6];
    nan_z[2] = f64::NAN;
    let nan_tbl = Table::from_columns([
        ("y_nb", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        ("x1", OwnedColumn::F64(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6])),
        ("firm", OwnedColumn::I64(vec![0, 0, 1, 1, 2, 2])),
        ("z", OwnedColumn::F64(nan_z)),
    ])
    .unwrap();
    let dm_omit = f3
        .materialize(&nan_tbl.as_view(), MissingPolicy::Omit)
        .unwrap();
    assert_eq!(dm_omit.kept_rows, vec![0, 1, 3, 4, 5]);
    assert_eq!(dm_omit.fe_slopes[0].slopes[0].len(), 5);
}

// ============================================================================
// 2. `i(factor_var, [var], [ref=...], [keep=...], [drop=...])` + Dual AD
// ============================================================================

#[test]
fn indicator_i_parsing_materialization_transform_and_dual_ad() {
    let tbl = Table::from_columns([
        ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        ("x", OwnedColumn::F64(vec![1.5, 2.5, -0.5, 3.0, 0.75, 4.0])),
        ("z", OwnedColumn::F64(vec![0.2, 0.4, 0.6, 0.8, 1.0, 1.2])),
        (
            "treat",
            OwnedColumn::from_strings(&["ctrl", "low", "high", "ctrl", "low", "high"]),
        ),
        ("rel", OwnedColumn::I64(vec![-2, -1, 0, 1, -1, 0])),
    ])
    .unwrap();
    let view = tbl.as_view();

    // 1. Plain indicator with ref: `i(treat, ref="ctrl")`.
    let f_ind = Formula::parse("y ~ i(treat, ref=\"ctrl\")").unwrap();
    let dm_ind = f_ind.materialize(&view, MissingPolicy::Raise).unwrap();
    assert_eq!(
        dm_ind.col_names,
        vec!["(Intercept)", "treat::high", "treat::low"]
    );
    // Row 0: ctrl -> [1, 0, 0]; Row 1: low -> [1, 0, 1]; Row 2: high -> [1, 1, 0]
    assert_eq!(dm_ind.x[(0, 1)], 0.0);
    assert_eq!(dm_ind.x[(0, 2)], 0.0);
    assert_eq!(dm_ind.x[(1, 2)], 1.0);
    assert_eq!(dm_ind.x[(2, 1)], 1.0);

    // 2. Indicator interaction with continuous `x` and `ref`, plus `keep`/`drop`.
    let f_ix = Formula::parse("y ~ i(treat, x, ref=\"ctrl\") + z").unwrap();
    let dm_ix = f_ix.materialize(&view, MissingPolicy::Raise).unwrap();
    assert_eq!(
        dm_ix.col_names,
        vec!["(Intercept)", "treat::high:x", "treat::low:x", "z"]
    );
    assert_close(dm_ix.x[(0, 1)], 0.0, 1e-15, "ctrl high:x");
    assert_close(dm_ix.x[(0, 2)], 0.0, 1e-15, "ctrl low:x");
    assert_close(dm_ix.x[(1, 2)], 2.5, 1e-15, "low low:x");
    assert_close(dm_ix.x[(2, 1)], -0.5, 1e-15, "high high:x");

    let f_keep = Formula::parse("y ~ i(treat, x, keep=c(\"low\", \"high\"))").unwrap();
    let dm_keep = f_keep.materialize(&view, MissingPolicy::Raise).unwrap();
    assert_eq!(
        dm_keep.col_names,
        vec!["(Intercept)", "treat::high:x", "treat::low:x"]
    );

    let f_drop = Formula::parse("y ~ i(rel, x, ref=-1, drop=-2)").unwrap();
    let dm_drop = f_drop.materialize(&view, MissingPolicy::Raise).unwrap();
    assert_eq!(
        dm_drop.col_names,
        vec!["(Intercept)", "rel::0:x", "rel::1:x"]
    );

    // 3. Out-of-sample transform: omitted ref level `"ctrl"` evaluates to 0.0; unseen `"mega"` errors!
    let pred_enc = dm_ix.encoding.predictor_only(false, false);
    let new_ok = Table::from_columns([
        ("x", OwnedColumn::F64(vec![10.0, 20.0])),
        ("z", OwnedColumn::F64(vec![1.0, 2.0])),
        ("treat", OwnedColumn::from_strings(&["ctrl", "low"])),
    ])
    .unwrap();
    let dm_new = pred_enc.transform(&new_ok.as_view()).unwrap();
    assert_eq!(dm_new.x[(0, 1)], 0.0);
    assert_eq!(dm_new.x[(0, 2)], 0.0);
    assert_eq!(dm_new.x[(1, 2)], 20.0);

    let new_unseen = Table::from_columns([
        ("x", OwnedColumn::F64(vec![10.0])),
        ("z", OwnedColumn::F64(vec![1.0])),
        ("treat", OwnedColumn::from_strings(&["mega"])),
    ])
    .unwrap();
    assert!(matches!(
        pred_enc.transform(&new_unseen.as_view()),
        Err(SoError::InvalidInput(_))
    ));

    // 4. Exact `so-autodiff::Dual` differentiation wrt continuous `x` in `i(treat, x)`!
    let eval_x = dm_ix
        .encoding
        .transform_dual_wrt(&view, "x", MissingPolicy::Raise)
        .unwrap();
    assert_eq!(eval_x.col_names, dm_ix.col_names);
    for i in 0..6 {
        let is_high = if i == 2 || i == 5 { 1.0 } else { 0.0 };
        let is_low = if i == 1 || i == 4 { 1.0 } else { 0.0 };
        assert_close(eval_x.dx[(i, 0)], 0.0, 1e-15, "d(Intercept)/dx");
        assert_close(eval_x.dx[(i, 1)], is_high, 1e-15, "d(treat::high:x)/dx");
        assert_close(eval_x.dx[(i, 2)], is_low, 1e-15, "d(treat::low:x)/dx");
        assert_close(eval_x.dx[(i, 3)], 0.0, 1e-15, "dz/dx");
    }

    // Differentiate product `i(treat, x):I(x^2)` wrt `x` -> exact `3 * x^2 * 1{treat == lvl}`!
    let f_prod = Formula::parse("y ~ i(treat, x, ref=\"ctrl\"):I(x^2)").unwrap();
    let dm_prod = f_prod.materialize(&view, MissingPolicy::Raise).unwrap();
    let eval_prod = dm_prod
        .encoding
        .transform_dual_wrt(&view, "x", MissingPolicy::Raise)
        .unwrap();
    let xs = view.f64_column("x").unwrap();
    for (i, &xv) in xs.iter().enumerate() {
        let is_high = if i == 2 || i == 5 { 1.0 } else { 0.0 };
        let is_low = if i == 1 || i == 4 { 1.0 } else { 0.0 };
        assert_close(eval_prod.x[(i, 1)], is_high * xv.powi(3), 1e-14, "primal");
        assert_close(
            eval_prod.dx[(i, 1)],
            is_high * 3.0 * xv * xv,
            1e-14,
            "deriv high",
        );
        assert_close(
            eval_prod.dx[(i, 2)],
            is_low * 3.0 * xv * xv,
            1e-14,
            "deriv low",
        );
    }

    // Differentiating wrt discrete factor `treat` fails loudly with InvalidInput.
    assert!(matches!(
        dm_ix
            .encoding
            .transform_dual_wrt(&view, "treat", MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));

    // Differentiating wrt `z` treats `i(treat, x)` as constant (dx = 0.0).
    let eval_z = dm_ix
        .encoding
        .transform_dual_wrt(&view, "z", MissingPolicy::Raise)
        .unwrap();
    for i in 0..6 {
        assert_eq!(eval_z.dx[(i, 1)], 0.0);
        assert_eq!(eval_z.dx[(i, 2)], 0.0);
        assert_eq!(eval_z.dx[(i, 3)], 1.0);
    }

    // 5. Invalid `i()` arguments and ±Inf under Omit.
    for bad in [
        "y ~ i()",
        "y ~ i(123)",
        "y ~ i(treat, 123)",
        "y ~ i(treat, x, z)",
        "y ~ i(treat, ref=0, x)",
        "y ~ i(treat, unknown=1)",
        "y ~ i(treat, ref=0, ref=1)",
        "y ~ i(treat, ref=c())",
    ] {
        assert!(
            matches!(Formula::parse(bad), Err(SoError::FormulaError(_))),
            "expected FormulaError for `{bad}`"
        );
    }
    assert!(matches!(
        Formula::parse("y ~ i(treat, ref=\"nonexistent\")")
            .unwrap()
            .materialize(&view, MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));

    let inf_tbl = Table::from_columns([
        ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
        ("x", OwnedColumn::F64(vec![1.0, f64::NEG_INFINITY, 3.0])),
        ("treat", OwnedColumn::from_strings(&["ctrl", "low", "high"])),
    ])
    .unwrap();
    assert!(matches!(
        Formula::parse("y ~ i(treat, x, ref=\"ctrl\")")
            .unwrap()
            .materialize(&inf_tbl.as_view(), MissingPolicy::Omit),
        Err(SoError::NonFiniteInput { index: 1, .. })
    ));
}

// ============================================================================
// 3. `sunab(cohort, period, ...)` — ADR-007 Fixture C, ATT, g_max, & N7/N8
// ============================================================================

fn fixture_c_table() -> so_core::SoResult<Table> {
    let cohorts_by_unit = [0_i64, 0, 2, 2, 3, 3];
    let mut unit = Vec::with_capacity(30);
    let mut period = Vec::with_capacity(30);
    let mut cohort = Vec::with_capacity(30);
    for (u, &g) in cohorts_by_unit.iter().enumerate() {
        for t in 0..5_i64 {
            unit.push(u as i64);
            period.push(t);
            cohort.push(g);
        }
    }
    let y_sa = vec![
        1.0, 1.5, 2.1, 2.4, 3.0, 0.8, 1.2, 1.9, 2.5, 2.8, 1.2, 1.6, 4.2, 5.1, 5.9, 0.9, 1.4, 3.8,
        4.7, 5.4, 1.1, 1.7, 2.2, 5.3, 6.2, 1.3, 1.5, 2.4, 5.0, 6.0,
    ];
    Table::from_columns([
        ("y_sa", OwnedColumn::F64(y_sa)),
        ("unit", OwnedColumn::I64(unit)),
        ("period", OwnedColumn::I64(period)),
        ("cohort", OwnedColumn::I64(cohort)),
    ])
}

#[test]
fn sunab_fixture_c_exact_15_digit_iw_estimates_and_att() {
    let tbl = fixture_c_table().unwrap();
    let view = tbl.as_view();

    // Parse both snake_case and R-style dot named args.
    let f = Formula::parse("y_sa ~ sunab(cohort, period, ref_p = -1, ref_c = 0) | unit + period")
        .unwrap();
    let f_dot =
        Formula::parse("y_sa ~ sunab(cohort, period, ref.p = -1, ref.c = 0) | unit + period")
            .unwrap();
    assert_eq!(f.terms, f_dot.terms);

    let dm = f.materialize(&view, MissingPolicy::Raise).unwrap();
    assert_eq!(dm.nrows(), 30);
    assert_eq!(dm.ncols(), 8);
    assert_eq!(
        dm.col_names,
        vec![
            "period::-3:cohort::3",
            "period::-2:cohort::2",
            "period::-2:cohort::3",
            "period::0:cohort::2",
            "period::0:cohort::3",
            "period::1:cohort::2",
            "period::1:cohort::3",
            "period::2:cohort::2",
        ]
    );

    let meta = dm.sunab.as_ref().expect("sunab metadata present");
    assert_eq!(meta.never_treated_cohorts, vec![0]);
    assert_eq!(meta.last_treated_control, None);
    assert!(meta.dropped_gmax_rows.is_empty());
    assert_eq!(meta.treated_cohorts, vec![2, 3]);

    let (m_iw, iw_names) = meta
        .aggregation_matrix(dm.ncols(), &dm.col_names, None)
        .unwrap();
    assert_eq!(
        iw_names,
        vec![
            "period::-3",
            "period::-2",
            "period::0",
            "period::1",
            "period::2",
        ]
    );
    assert_eq!(m_iw.shape(), (5, 8));
    // Verify exact cohort-share weights in M_IW.
    assert_close(m_iw[(0, 0)], 1.0, 1e-15, "w(3|-3)");
    assert_close(m_iw[(1, 1)], 0.5, 1e-15, "w(2|-2)");
    assert_close(m_iw[(1, 2)], 0.5, 1e-15, "w(3|-2)");
    assert_close(m_iw[(2, 3)], 0.5, 1e-15, "w(2|0)");
    assert_close(m_iw[(2, 4)], 0.5, 1e-15, "w(3|0)");
    assert_close(m_iw[(3, 5)], 0.5, 1e-15, "w(2|1)");
    assert_close(m_iw[(3, 6)], 0.5, 1e-15, "w(3|1)");
    assert_close(m_iw[(4, 7)], 1.0, 1e-15, "w(2|2)");

    // Solve stage-1 HDFE OLS via `so-linalg` and apply `M_IW` -> verify exact 15-digit Fixture C!
    let fe_refs: Vec<&[usize]> = dm.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();
    let hdfe = HdfeSpec::new(&fe_refs).unwrap().prepare().unwrap();
    let y = dm.y.as_ref().unwrap();
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(dm.ncols() + 1);
    cols.push((0..dm.nrows()).map(|i| y[i]).collect());
    for j in 0..dm.ncols() {
        cols.push((0..dm.nrows()).map(|i| dm.x[(i, j)]).collect());
    }
    let col_refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let (demeaned, _, _) = hdfe.demean_slices(&col_refs).unwrap();
    let y_tilde = Col::from_fn(dm.nrows(), |i| demeaned[0][i]);
    let x_tilde = Mat::from_fn(dm.nrows(), dm.ncols(), |i, j| demeaned[j + 1][i]);
    let qr = ColPivQrSolver::factor(x_tilde.as_ref(), None).unwrap();
    let beta_stage1 = qr.solve_ls(y_tilde.as_ref()).unwrap();
    let beta_stage1_vec: Vec<f64> = (0..dm.ncols()).map(|j| beta_stage1[j]).collect();
    let beta_iw = mat_vec_mul(m_iw.as_ref(), &beta_stage1_vec).unwrap();

    let expected_est = [0.0, -0.025, 2.125, 2.6, 2.6];
    for (idx, &exp) in expected_est.iter().enumerate() {
        assert_close(beta_iw[idx], exp, 1e-13, &format!("Fixture C est[{idx}]"));
    }

    // Verify `att = true` produces single `"ATT"` target with exact weight 0.2 across all 5 post cells.
    let f_att = Formula::parse(
        "y_sa ~ sunab(cohort, period, ref_p = -1, ref_c = 0, att = true) | unit + period",
    )
    .unwrap();
    let dm_att = f_att.materialize(&view, MissingPolicy::Raise).unwrap();
    let meta_att = dm_att.sunab.as_ref().unwrap();
    let (m_att, att_names) = meta_att
        .aggregation_matrix(dm_att.ncols(), &dm_att.col_names, None)
        .unwrap();
    assert_eq!(att_names, vec!["ATT"]);
    assert_eq!(m_att.shape(), (1, 8));
    for c in 0..3 {
        assert_eq!(m_att[(0, c)], 0.0);
    }
    for c in 3..8 {
        assert_close(m_att[(0, c)], 0.2, 1e-15, "ATT post cell share");
    }
    let att_est = mat_vec_mul(m_att.as_ref(), &beta_stage1_vec).unwrap();
    // Mean of (1.85, 2.40, 2.30, 2.90, 2.60) = 2.41
    assert_close(att_est[0], 2.41, 1e-13, "Fixture C ATT");

    // Extreme weight scaling invariance on `compute_targets` (`1e305` vs `1e-305`).
    let w_huge = vec![1e305_f64; 30];
    let w_tiny = vec![1e-305_f64; 30];
    let t_huge = meta.compute_targets(Some(&w_huge)).unwrap();
    let t_tiny = meta.compute_targets(Some(&w_tiny)).unwrap();
    assert_eq!(t_huge, meta.targets);
    assert_eq!(t_tiny, meta.targets);
}

#[test]
fn sunab_gmax_no_never_treated_and_n7_n8_negative_tests() {
    // 1. ADR-007 N7: `cohort == min(period)` without explicit `ref_c` -> Err(SoError::InvalidInput).
    let tbl_c = fixture_c_table().unwrap();
    let f_ambig = Formula::parse("y_sa ~ sunab(cohort, period) | unit + period").unwrap();
    assert!(matches!(
        f_ambig.materialize(&tbl_c.as_view(), MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));
    // Even if `ref_c` is set to a different number (`999`), `cohort == 0 == min(period)` still errors!
    let f_wrong_refc =
        Formula::parse("y_sa ~ sunab(cohort, period, ref_c = 999) | unit + period").unwrap();
    assert!(matches!(
        f_wrong_refc.materialize(&tbl_c.as_view(), MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));

    // 2. Auto-detected never-treated (`cohort > max(period)` without `ref_c`).
    let tbl_gt = Table::from_columns([
        ("y", OwnedColumn::F64(vec![1.0; 12])),
        (
            "unit",
            OwnedColumn::I64(vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
        ),
        (
            "period",
            OwnedColumn::I64(vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]),
        ),
        (
            "cohort",
            OwnedColumn::I64(vec![9999, 9999, 9999, 9999, 2, 2, 2, 2, 3, 3, 3, 3]),
        ),
    ])
    .unwrap();
    let dm_gt = Formula::parse("y ~ sunab(cohort, period) | unit + period")
        .unwrap()
        .materialize(&tbl_gt.as_view(), MissingPolicy::Raise)
        .unwrap();
    let meta_gt = dm_gt.sunab.as_ref().unwrap();
    assert_eq!(meta_gt.never_treated_cohorts, vec![9999]);
    assert_eq!(meta_gt.last_treated_control, None);
    assert_eq!(dm_gt.nrows(), 12);

    // 3. No never-treated units -> `g_max = 4` control and drop `period >= 4`.
    let tbl_no_nt = Table::from_columns([
        ("y", OwnedColumn::F64((0..12).map(|i| i as f64).collect())),
        (
            "x1",
            OwnedColumn::F64((0..12).map(|i| 0.5 * (i as f64)).collect()),
        ),
        (
            "unit",
            OwnedColumn::I64(vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
        ),
        (
            "period",
            OwnedColumn::I64(vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]),
        ),
        (
            "cohort",
            OwnedColumn::I64(vec![2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]),
        ),
    ])
    .unwrap();
    let dm_gmax = Formula::parse("y ~ x1 + sunab(cohort, period) | unit + period")
        .unwrap()
        .materialize(&tbl_no_nt.as_view(), MissingPolicy::Raise)
        .unwrap();
    let meta_gmax = dm_gmax.sunab.as_ref().unwrap();
    assert!(meta_gmax.never_treated_cohorts.is_empty());
    assert_eq!(meta_gmax.last_treated_control, Some(4));
    assert_eq!(meta_gmax.dropped_gmax_rows, vec![3, 7, 11]);
    assert_eq!(dm_gmax.kept_rows, vec![0, 1, 2, 4, 5, 6, 8, 9, 10]);
    assert_eq!(dm_gmax.nrows(), 9);
    assert_eq!(meta_gmax.treated_cohorts, vec![2, 3]);
    // Control column `x1` preserved in aggregation_matrix at col 0!
    let (m_with_ctrl, names_with_ctrl) = meta_gmax
        .aggregation_matrix(dm_gmax.ncols(), &dm_gmax.col_names, None)
        .unwrap();
    assert_eq!(names_with_ctrl[0], "x1");
    assert_eq!(m_with_ctrl[(0, 0)], 1.0);

    // Dual differentiation on `y ~ x1 + sunab(...)`: smooth wrt `x1`, refused wrt `cohort`/`period`.
    let dual_x1 = dm_gmax
        .encoding
        .transform_dual_wrt(&tbl_no_nt.as_view(), "x1", MissingPolicy::Raise)
        .unwrap();
    for i in 0..dual_x1.nrows() {
        assert_eq!(dual_x1.dx[(i, 0)], 1.0);
        for j in 1..dual_x1.ncols() {
            assert_eq!(dual_x1.dx[(i, j)], 0.0);
        }
    }
    assert!(matches!(
        dm_gmax
            .encoding
            .transform_dual_wrt(&tbl_no_nt.as_view(), "cohort", MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));

    // 4. Interaction / duplicate `sunab` errors, plus N8 ±Inf under Omit.
    assert!(matches!(
        Formula::parse("y ~ sunab(cohort, period):x1"),
        Err(SoError::FormulaError(_))
    ));
    assert!(matches!(
        Formula::parse("y ~ sunab(cohort, period) + sunab(cohort, period, ref_p=0)"),
        Err(SoError::FormulaError(_))
    ));

    let tbl_inf = Table::from_columns([
        ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
        ("cohort", OwnedColumn::F64(vec![0.0, f64::INFINITY, 2.0])),
        ("period", OwnedColumn::I64(vec![1, 2, 3])),
    ])
    .unwrap();
    assert!(matches!(
        Formula::parse("y ~ sunab(cohort, period)")
            .unwrap()
            .materialize(&tbl_inf.as_view(), MissingPolicy::Omit),
        Err(SoError::NonFiniteInput { index: 1, .. })
    ));
}

// ============================================================================
// 4. Multi-Estimation Grammar (`Formula::parse_multi` -> `MultiFormula`)
// ============================================================================

#[test]
fn parse_multi_cartesian_expansion_intercept_restoration_and_i_scalar_lhs() {
    // 1. Canonical Cartesian expansion: `(fe_branch) × (lhs) × (rhs_branch)` = 3 × 2 × 3 = 18 models.
    let mf = Formula::parse_multi("y1 + y2 ~ x1 + sw0(x2, x3) | csw0(f1, f2)").unwrap();
    assert_eq!(mf.len(), 18);
    assert!(!mf.is_empty());
    assert_eq!(mf.lhs_labels, vec!["y1", "y2"]);
    assert_eq!(mf.rhs_step_labels, vec!["∅", "x2", "x3"]);
    assert_eq!(mf.fe_step_labels, vec!["∅", "f1", "f1 + f2"]);

    let expected_fes: Vec<Vec<&str>> = vec![vec![], vec!["f1"], vec!["f1", "f2"]];
    let expected_rhs: Vec<Vec<&str>> = vec![vec!["x1"], vec!["x1", "x2"], vec!["x1", "x3"]];
    let expected_lhs = ["y1", "y2"];

    let mut idx = 0usize;
    for (fe_i, exp_fe) in expected_fes.iter().enumerate() {
        for (lhs_i, &exp_lhs) in expected_lhs.iter().enumerate() {
            for (rhs_i, exp_rhs) in expected_rhs.iter().enumerate() {
                let sp = &mf.specs[idx];
                assert_eq!(sp.fe_branch_idx, fe_i);
                assert_eq!(sp.lhs_idx, lhs_i);
                assert_eq!(sp.rhs_branch_idx, rhs_i);
                assert_eq!(sp.lhs_label, exp_lhs);
                assert_eq!(sp.formula.lhs, Some(Factor::Var(exp_lhs.to_owned())));
                assert_eq!(sp.formula.term_names(), *exp_rhs);
                let fe_names: Vec<String> = sp.formula.fe_terms.iter().map(|f| f.name()).collect();
                assert_eq!(fe_names, *exp_fe);
                // Empty FE branch `∅` restores `has_intercept = true`!
                assert_eq!(sp.formula.has_intercept, fe_i == 0);
                idx += 1;
            }
        }
    }

    // 2. Explicit `0 +` and `- 1` suppress intercept even on empty FE branch `∅`.
    let mf_zero = Formula::parse_multi("y1 ~ 0 + x1 + sw0(x2, x3) | csw0(f1, f2)").unwrap();
    assert_eq!(mf_zero.len(), 9);
    for sp in mf_zero.iter() {
        assert!(!sp.formula.has_intercept);
    }
    let mf_minus1 = Formula::parse_multi("y1 ~ x1 - 1 + sw0(x2, x3) | csw0(f1, f2)").unwrap();
    for sp in mf_minus1.iter() {
        assert!(!sp.formula.has_intercept);
    }

    // 3. Slope-only FE inside `csw0(f1[[z]], f2)` keeps intercept on `∅` AND `f1[[z]]`, drops on `f1[[z]] + f2`.
    let mf_so = Formula::parse_multi("y ~ x1 | csw0(f1[[z]], f2)").unwrap();
    assert_eq!(mf_so.len(), 3);
    assert!(mf_so.specs[0].formula.has_intercept);
    assert!(mf_so.specs[1].formula.has_intercept);
    assert!(!mf_so.specs[2].formula.has_intercept);

    // 4. Multi-LHS aliases: `c(y1, y2)` and `sw(y1, y2)` + cumulative `csw` + `sw`.
    let mf_c = Formula::parse_multi("c(y1, log(y2)) ~ x1 + csw(x2, x3) | sw(f1, f2)").unwrap();
    assert_eq!(mf_c.len(), 8);
    assert_eq!(mf_c.lhs_labels, vec!["y1", "log(y2)"]);
    assert_eq!(mf_c.rhs_step_labels, vec!["x2", "x2 + x3"]);
    assert_eq!(mf_c.fe_step_labels, vec!["f1", "f2"]);

    let mf_sw_lhs = Formula::parse_multi("sw(y1, y2) ~ sw0(x1, x2)").unwrap();
    assert_eq!(mf_sw_lhs.len(), 6);
    // Standalone `sw0(x1, x2)` produces intercept-only model on `∅`.
    assert!(mf_sw_lhs.specs[0].formula.has_intercept);
    assert!(mf_sw_lhs.specs[0].formula.terms.is_empty());
    assert_eq!(mf_sw_lhs.specs[1].formula.term_names(), vec!["x1"]);
    assert_eq!(mf_sw_lhs.specs[2].formula.term_names(), vec!["x2"]);

    // 5. CRITICAL: `I(y1 + y2) ~ x1 + x2` MUST remain a SINGLE scalar arithmetic sum LHS!
    let tbl = Table::from_columns([
        ("y1", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
        ("y2", OwnedColumn::F64(vec![10.0, 20.0, 30.0])),
        ("x1", OwnedColumn::F64(vec![0.5, 1.5, 2.5])),
        ("x2", OwnedColumn::F64(vec![2.0, 4.0, 6.0])),
    ])
    .unwrap();
    let mf_i = Formula::parse_multi("I(y1 + y2) ~ x1 + x2").unwrap();
    assert_eq!(mf_i.len(), 1);
    assert_eq!(mf_i.lhs_labels, vec!["I(y1 + y2)"]);
    assert!(matches!(
        mf_i.specs[0].formula.lhs,
        Some(Factor::Identity(_))
    ));
    let dm_i = mf_i.specs[0]
        .formula
        .materialize(&tbl.as_view(), MissingPolicy::Raise)
        .unwrap();
    let y_sum = dm_i.y.as_ref().unwrap();
    assert_close(y_sum[0], 11.0, 1e-15, "I(y1+y2)[0]");
    assert_close(y_sum[1], 22.0, 1e-15, "I(y1+y2)[1]");
    assert_close(y_sum[2], 33.0, 1e-15, "I(y1+y2)[2]");

    // Combining `I(y1 + y2) + y2 ~ x1` produces 2 LHS items (`I(y1 + y2)` and `y2`).
    let mf_i_plus = Formula::parse_multi("I(y1 + y2) + y2 ~ x1").unwrap();
    assert_eq!(mf_i_plus.len(), 2);
    assert_eq!(mf_i_plus.lhs_labels, vec!["I(y1 + y2)", "y2"]);
}

#[test]
fn parse_multi_rejects_nested_duplicate_and_malformed_stepwise_n7() {
    // ADR-007 N7: nested and duplicated stepwise macros must return FormulaError.
    let bad_multi = [
        "y ~ sw(a, sw(b, c))",
        "y ~ csw0(a, csw(b, c))",
        "y ~ sw(a, b) + sw(c, d)",
        "y ~ csw(a, b) + sw0(c)",
        "y ~ x | sw(f1, sw(f2, f3))",
        "y ~ x | sw(f1, f2) + csw(f3, f4)",
        "y ~ x | (d ~ sw(z1, z2))",
        "y ~ sw()",
        "y ~ x | csw0()",
        "sw0(y1, y2) ~ x",
        "csw(y1, y2) ~ x",
        "csw0(y1, y2) ~ x",
        "c() ~ x",
        "sw() ~ x",
        "c(y1, c(y2, y3)) ~ x",
        "sw(y1, sw(y2, y3)) ~ x",
        "y ~ (sw(a, b))",
    ];
    for f in bad_multi {
        assert!(
            matches!(Formula::parse_multi(f), Err(SoError::FormulaError(_))),
            "expected FormulaError for `{f}`"
        );
    }

    // Single `Formula::parse` rejects stepwise macros and multi-LHS.
    for f in [
        "y ~ x1 + sw(x2, x3)",
        "y ~ x1 | csw0(f1, f2)",
        "y1 + y2 ~ x1",
    ] {
        assert!(
            matches!(Formula::parse(f), Err(SoError::FormulaError(_))),
            "expected single Formula::parse FormulaError for `{f}`"
        );
    }
}

// ============================================================================
// 5. Phase C Round 1 Regressions (S1, S2, S3, M1)
// ============================================================================

#[test]
fn round1_s1_same_grouping_fe_consolidation_connected_components_and_3slope_dof() {
    // 1. `csw(firm, firm[z], year)` on Fixture B (4 firms x 6 years, 1 connected component):
    //    - Branch 2 (`firm + firm[z]`) consolidates to single `firm[z]` (1-way exact MGS).
    //    - Branch 3 (`firm + firm[z] + year`) consolidates to `[firm[z], year]` with connected_components == 1!
    let mf = Formula::parse_multi("y ~ x1 | csw(firm, firm[z], year)").unwrap();
    assert_eq!(mf.len(), 3);
    assert_eq!(mf.specs[0].formula.fe_terms.len(), 1);
    assert_eq!(mf.specs[1].formula.fe_terms.len(), 1);
    assert_eq!(mf.specs[1].formula.fe_terms[0].name(), "firm[z]");
    assert!(mf.specs[1].formula.fe_terms[0].include_intercept);
    assert_eq!(mf.specs[2].formula.fe_terms.len(), 2);
    assert_eq!(mf.specs[2].formula.fe_terms[0].name(), "firm[z]");
    assert_eq!(mf.specs[2].formula.fe_terms[1].name(), "year");

    let mut firm = Vec::with_capacity(24);
    let mut year = Vec::with_capacity(24);
    for f in 0..4_i64 {
        for t in 0..6_i64 {
            firm.push(f);
            year.push(t);
        }
    }
    let z1: Vec<f64> = (0..24).map(|i| ((i % 6) as f64) - 2.5).collect();
    let z2: Vec<f64> = (0..24)
        .map(|i| {
            let t = ((i % 6) as f64) - 2.5;
            t * t
        })
        .collect();
    // Exact linear combination z3 = z1 + z2 (rank 2 within every firm, NOT 3!).
    let z3: Vec<f64> = z1.iter().zip(z2.iter()).map(|(&a, &b)| a + b).collect();
    let y: Vec<f64> = (0..24).map(|i| 1.0 + 0.3 * (i as f64)).collect();
    let x1: Vec<f64> = (0..24).map(|i| ((i * 7) % 11) as f64).collect();

    let tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x1", OwnedColumn::F64(x1)),
        ("firm", OwnedColumn::I64(firm)),
        ("year", OwnedColumn::I64(year)),
        ("z", OwnedColumn::F64(z1.clone())),
        ("z1", OwnedColumn::F64(z1)),
        ("z2", OwnedColumn::F64(z2)),
        ("z3", OwnedColumn::F64(z3)),
    ])
    .unwrap();
    let view = tbl.as_view();

    // Verify Branch 3 (`firm[z] + year`) reports connected_components == 1 (NOT 4).
    let dm_b3 = mf.specs[2]
        .formula
        .materialize(&view, MissingPolicy::Raise)
        .unwrap();
    assert_eq!(dm_b3.fe_groups.len(), 2);
    let fe_refs_b3: Vec<&[usize]> = dm_b3.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();
    let hdfe_b3 = HdfeSpec::new(&fe_refs_b3)
        .unwrap()
        .with_slopes(dm_b3.fe_slopes.clone())
        .unwrap()
        .prepare()
        .unwrap();
    assert_eq!(hdfe_b3.connected_components, 1);

    // 2. 3-slope linear dependence `csw(firm[z1], firm[z2], firm[z3])` with z3 = z1 + z2:
    //    consolidates to single `firm[z1, z2, z3]` so MGS yields exact absorbed_dof = 4 + 4*2 = 12 (NOT 16)!
    let mf_3s = Formula::parse_multi("y ~ x1 | csw(firm[z1], firm[z2], firm[z3])").unwrap();
    let branch3 = &mf_3s.specs[2].formula;
    assert_eq!(branch3.fe_terms.len(), 1);
    assert_eq!(branch3.fe_terms[0].name(), "firm[z1, z2, z3]");
    let dm_3s = branch3.materialize(&view, MissingPolicy::Raise).unwrap();
    let fe_refs_3s: Vec<&[usize]> = dm_3s.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();
    let hdfe_3s = HdfeSpec::new(&fe_refs_3s)
        .unwrap()
        .with_slopes(dm_3s.fe_slopes.clone())
        .unwrap()
        .prepare()
        .unwrap();
    assert_eq!(hdfe_3s.absorbed_dof, 12);

    // 3. `firm[[z1]] + firm[[z2]]` preserves include_intercept = false (main RHS keeps intercept),
    //    while `firm + firm[[z1]]` promotes include_intercept = true (main RHS drops intercept).
    let f_so2 = Formula::parse("y ~ x1 | firm[[z1]] + firm[[z2]]").unwrap();
    assert!(f_so2.has_intercept);
    assert_eq!(f_so2.fe_terms.len(), 1);
    assert!(!f_so2.fe_terms[0].include_intercept);
    assert_eq!(f_so2.fe_terms[0].slope_vars, vec!["z1", "z2"]);

    let f_mix = Formula::parse("y ~ x1 | firm + firm[[z1]]").unwrap();
    assert!(!f_mix.has_intercept);
    assert_eq!(f_mix.fe_terms.len(), 1);
    assert!(f_mix.fe_terms[0].include_intercept);
    assert_eq!(f_mix.fe_terms[0].slope_vars, vec!["z1"]);
}

#[test]
fn round1_s2_sunab_gmax_transform_dual_parity_and_unseen_cell_refusal() {
    // 1. No-never-treated panel (`tbl_no_nt`: 12 rows, cohorts [2, 3, 4], periods [1, 2, 3, 4], g_max = 4).
    let tbl_no_nt = Table::from_columns([
        ("y", OwnedColumn::F64((0..12).map(|i| i as f64).collect())),
        (
            "x1",
            OwnedColumn::F64((0..12).map(|i| 0.5 * (i as f64)).collect()),
        ),
        (
            "unit",
            OwnedColumn::I64(vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
        ),
        (
            "period",
            OwnedColumn::I64(vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]),
        ),
        (
            "cohort",
            OwnedColumn::I64(vec![2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]),
        ),
    ])
    .unwrap();
    let view = tbl_no_nt.as_view();

    let dm = Formula::parse("y ~ x1 + sunab(cohort, period) | unit + period")
        .unwrap()
        .materialize(&view, MissingPolicy::Raise)
        .unwrap();
    assert_eq!(dm.nrows(), 9);
    assert_eq!(dm.kept_rows, vec![0, 1, 2, 4, 5, 6, 8, 9, 10]);

    // Round-trip `encoding.transform(&train)` MUST succeed and match `dm` row-for-row (9 rows, NOT crash on period == 4)!
    let dm_rt = dm.encoding.transform(&view).unwrap();
    assert_eq!(dm_rt.nrows(), 9);
    assert_eq!(dm_rt.kept_rows, dm.kept_rows);
    assert_eq!(dm_rt.fe_groups, dm.fe_groups);
    for i in 0..9 {
        for j in 0..dm.ncols() {
            assert_eq!(dm_rt.x[(i, j)], dm.x[(i, j)]);
        }
    }

    // `predictor_only` transform AND `transform_dual_wrt` MUST also drop `period >= 4` (9 rows, NOT 12)!
    let dm_pred = dm
        .encoding
        .predictor_only(false, false)
        .transform(&view)
        .unwrap();
    assert_eq!(dm_pred.nrows(), 9);
    assert_eq!(dm_pred.kept_rows, dm.kept_rows);

    let dual = dm
        .encoding
        .transform_dual_wrt(&view, "x1", MissingPolicy::Raise)
        .unwrap();
    assert_eq!(dual.nrows(), 9);
    assert_eq!(dual.kept_rows, dm.kept_rows);
    for i in 0..9 {
        assert_eq!(dual.dx[(i, 0)], 1.0);
        for j in 1..dual.ncols() {
            assert_eq!(dual.dx[(i, j)], 0.0);
            assert_eq!(dual.x[(i, j)], dm.x[(i, j)]);
        }
    }

    // All rows with `period >= g_max` -> InsufficientObservations.
    let all_post = Table::from_columns([
        ("x1", OwnedColumn::F64(vec![1.0, 2.0])),
        ("cohort", OwnedColumn::I64(vec![2, 3])),
        ("period", OwnedColumn::I64(vec![4, 5])),
    ])
    .unwrap();
    assert!(matches!(
        dm.encoding
            .predictor_only(false, false)
            .transform(&all_post.as_view()),
        Err(SoError::InsufficientObservations { .. })
    ));

    // 2. Unseen cohort (`g = 99`) and unseen non-reference treated event time (`g = 2, e = +10`)
    //    MUST fail loudly with `InvalidInput` in BOTH `transform` and `transform_dual_wrt`!
    let tbl_c = fixture_c_table().unwrap();
    let mut tbl_c_x_cols = vec![
        (
            "y_sa",
            OwnedColumn::F64(tbl_c.as_view().f64_column("y_sa").unwrap().to_vec()),
        ),
        ("x1", OwnedColumn::F64((0..30).map(|i| i as f64).collect())),
        (
            "unit",
            OwnedColumn::I64(vec![
                0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5,
                5, 5,
            ]),
        ),
        (
            "period",
            OwnedColumn::I64((0..30).map(|i| (i % 5) as i64).collect()),
        ),
        (
            "cohort",
            OwnedColumn::I64(vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                3, 3,
            ]),
        ),
    ];
    let tbl_c_x = Table::from_columns(tbl_c_x_cols.drain(..)).unwrap();
    let dm_c =
        Formula::parse("y_sa ~ x1 + sunab(cohort, period, ref_p = -1, ref_c = 0) | unit + period")
            .unwrap()
            .materialize(&tbl_c_x.as_view(), MissingPolicy::Raise)
            .unwrap();
    let pred_c = dm_c.encoding.predictor_only(false, false);

    // Valid control (`g = 0`) and valid omitted ref_p (`g = 2, t = 1 => e = -1`) evaluate cleanly to 0.0.
    let valid_zeros = Table::from_columns([
        ("x1", OwnedColumn::F64(vec![1.0, 2.0])),
        ("cohort", OwnedColumn::I64(vec![0, 2])),
        ("period", OwnedColumn::I64(vec![3, 1])),
    ])
    .unwrap();
    let dm_vz = pred_c.transform(&valid_zeros.as_view()).unwrap();
    for i in 0..2 {
        for j in 1..dm_vz.ncols() {
            assert_eq!(dm_vz.x[(i, j)], 0.0);
        }
    }

    // Unseen cohort `g = 99` -> InvalidInput in both `transform` and `transform_dual_wrt`.
    let unseen_cohort = Table::from_columns([
        ("x1", OwnedColumn::F64(vec![1.0])),
        ("cohort", OwnedColumn::I64(vec![99])),
        ("period", OwnedColumn::I64(vec![2])),
    ])
    .unwrap();
    assert!(matches!(
        pred_c.transform(&unseen_cohort.as_view()),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        pred_c.transform_dual_wrt(&unseen_cohort.as_view(), "x1", MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));

    // Unseen non-reference event time `g = 2, t = 12 (e = +10)` -> InvalidInput in both.
    let unseen_event = Table::from_columns([
        ("x1", OwnedColumn::F64(vec![1.0])),
        ("cohort", OwnedColumn::I64(vec![2])),
        ("period", OwnedColumn::I64(vec![12])),
    ])
    .unwrap();
    assert!(matches!(
        pred_c.transform(&unseen_event.as_view()),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        pred_c.transform_dual_wrt(&unseen_event.as_view(), "x1", MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn round1_s3_dot_wildcard_excludes_sunab_and_i_and_quoted_indicator_raw_roundtrips() {
    // 1. `.` wildcard MUST NOT leak `sunab(cohort, period)`'s `cohort` or `period` into linear predictors.
    let tbl_c = fixture_c_table().unwrap();
    let tbl = Table::from_columns([
        (
            "y_sa",
            OwnedColumn::F64(tbl_c.as_view().f64_column("y_sa").unwrap().to_vec()),
        ),
        (
            "x1",
            OwnedColumn::F64((0..30).map(|i| 0.1 * (i as f64)).collect()),
        ),
        (
            "unit",
            OwnedColumn::I64(vec![
                0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5,
                5, 5,
            ]),
        ),
        (
            "period",
            OwnedColumn::I64((0..30).map(|i| (i % 5) as i64).collect()),
        ),
        (
            "cohort",
            OwnedColumn::I64(vec![
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                3, 3,
            ]),
        ),
    ])
    .unwrap();
    let dm = Formula::parse("y_sa ~ . + sunab(cohort, period, ref_c = 0) | unit + period")
        .unwrap()
        .materialize(&tbl.as_view(), MissingPolicy::Raise)
        .unwrap();
    assert_eq!(dm.encoding.dot_vars, vec!["x1"]);
    assert!(!dm.col_names.iter().any(|c| c == "cohort" || c == "period"));
    assert_eq!(dm.col_names[0], "x1");
    assert_eq!(dm.ncols(), 1 + 8);

    // Also verify `.` excludes `i(treat, x)`'s `factor_var` (`treat`) while retaining continuous `x` and `z`.
    let tbl_i = Table::from_columns([
        ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
        ("x", OwnedColumn::F64(vec![0.5, 1.5, 2.5, 3.5])),
        ("z", OwnedColumn::F64(vec![2.0, 1.0, 0.0, -1.0])),
        ("treat", OwnedColumn::from_strings(&["a", "b", "a", "b"])),
    ])
    .unwrap();
    let dm_i = Formula::parse("y ~ . + i(treat, x, ref=\"a\")")
        .unwrap()
        .materialize(&tbl_i.as_view(), MissingPolicy::Raise)
        .unwrap();
    assert_eq!(dm_i.encoding.dot_vars, vec!["x", "z"]);
    assert_eq!(dm_i.col_names, vec!["(Intercept)", "x", "z", "treat::b:x"]);

    // 2. String level values with spaces/commas/equals in `i(...)` are properly quoted so
    //    `MultiFormulaSpec.formula.raw` round-trips cleanly through `Formula::parse` without collisions!
    let mf = Formula::parse_multi("y1 + y2 ~ i(region, ref=\"New York\") + sw0(x1, x2)").unwrap();
    for sp in mf.iter() {
        let reparsed =
            Formula::parse(&sp.formula.raw).expect("MultiFormulaSpec.formula.raw must re-parse");
        assert_eq!(reparsed.lhs, sp.formula.lhs);
        assert_eq!(reparsed.has_intercept, sp.formula.has_intercept);
        assert_eq!(reparsed.terms, sp.formula.terms);
    }

    let f_comma = Formula::parse("y ~ i(region, ref=\"a, drop=b\")").unwrap();
    let f_two_args = Formula::parse("y ~ i(region, ref=\"a\", drop=\"b\")").unwrap();
    assert_ne!(f_comma.terms[0].name(), f_two_args.terms[0].name());
    let reparsed_comma = Formula::parse(&format!("y ~ {}", f_comma.terms[0].name())).unwrap();
    assert_eq!(reparsed_comma.terms, f_comma.terms);
}

#[test]
fn round1_m1_indicator_keep_and_drop_reject_unknown_levels() {
    let tbl = Table::from_columns([
        ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
        ("treat", OwnedColumn::from_strings(&["ctrl", "low", "high"])),
    ])
    .unwrap();
    let view = tbl.as_view();

    // Typo in `drop` ("ctlr" instead of "ctrl") fails loudly with InvalidInput!
    assert!(matches!(
        Formula::parse("y ~ i(treat, drop=\"ctlr\")")
            .unwrap()
            .materialize(&view, MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));
    // Typo in `keep` fails loudly with InvalidInput!
    assert!(matches!(
        Formula::parse("y ~ i(treat, keep=c(\"low\", \"nonexistent\"))")
            .unwrap()
            .materialize(&view, MissingPolicy::Raise),
        Err(SoError::InvalidInput(_))
    ));
}
