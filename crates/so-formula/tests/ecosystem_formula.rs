#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use so_core::{ColumnView, MissingPolicy, TableView};
use so_formula::{
    BSplineBasis, ContrastKind, Formula, NaturalSplineBasis, PolyState, contrast_matrix,
};

fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite got={got}, expected={expected}"
    );
    let scale = expected.abs().max(1.0);
    assert!(
        (got - expected).abs() <= tol * scale,
        "{ctx}: got={got:.16e}, expected={expected:.16e}"
    );
}

#[test]
fn formula_parse_materialize_fe_and_out_of_sample_transform() {
    let y: Vec<f64> = (0..18).map(|i| 1.5 + 0.4 * (i as f64)).collect();
    let x1: Vec<f64> = (0..18).map(|i| -2.0 + 0.25 * (i as f64)).collect();
    let x2: Vec<f64> = (0..18).map(|i| 0.1 + 0.3 * (i as f64)).collect();
    let g_levels = vec!["A".to_owned(), "B".to_owned(), "C".to_owned()];
    let g_codes: Vec<i32> = (0..18).map(|i| i % 3).collect();
    let fe1: Vec<i64> = (0..18).map(|i| (i % 6) as i64).collect();
    let fe2: Vec<i64> = (0..18).map(|i| (i / 6) as i64).collect();

    let table = TableView::new()
        .with_column("y", ColumnView::F64(&y))
        .expect("y")
        .with_column("x1", ColumnView::F64(&x1))
        .expect("x1")
        .with_column("x2", ColumnView::F64(&x2))
        .expect("x2")
        .with_column(
            "g",
            ColumnView::Categorical {
                codes: &g_codes,
                levels: &g_levels,
            },
        )
        .expect("g")
        .with_column("fe1", ColumnView::I64(&fe1))
        .expect("fe1")
        .with_column("fe2", ColumnView::I64(&fe2))
        .expect("fe2");

    let formula = Formula::parse("y ~ x1 * g + I(x1^2) + poly(x2, 2) + ns(x2, 4) | fe1 + fe2")
        .expect("parse");
    let dm = formula
        .materialize(&table, MissingPolicy::Omit)
        .expect("materialize");

    assert_eq!(dm.nrows(), 18);
    assert_eq!(dm.y.as_ref().expect("response y").len(), 18);
    assert_eq!(dm.fe_groups.len(), 2);
    assert_eq!(dm.fe_groups[0].1.len(), 18);
    assert_eq!(dm.fe_groups[1].1.len(), 18);
    // Main columns without intercept (absorbed by FE):
    // x1 (1) + g (2) + x1:g (2) + I(x1^2) (1) + poly(x2,2) (2) + ns(x2,4) (4) = 12
    assert_eq!(dm.ncols(), 12);
    assert_eq!(dm.col_names.len(), dm.ncols());

    // Out-of-sample leakage-free transform on a new slice without y
    let x1_new = [-1.0, 0.0, 1.0];
    let x2_new = [0.5, 2.0, 4.0];
    let g_new = [0_i32, 1, 2];
    let fe1_new = [0_i64, 1, 2];
    let fe2_new = [0_i64, 1, 2];
    let new_table = TableView::new()
        .with_column("x1", ColumnView::F64(&x1_new))
        .expect("x1")
        .with_column("x2", ColumnView::F64(&x2_new))
        .expect("x2")
        .with_column(
            "g",
            ColumnView::Categorical {
                codes: &g_new,
                levels: &g_levels,
            },
        )
        .expect("g")
        .with_column("fe1", ColumnView::I64(&fe1_new))
        .expect("fe1")
        .with_column("fe2", ColumnView::I64(&fe2_new))
        .expect("fe2");

    let dm_new = dm.encoding.transform(&new_table).expect("transform");
    assert_eq!(dm_new.nrows(), 3);
    assert_eq!(dm_new.ncols(), dm.ncols());
    assert!(dm_new.y.is_none());
}

#[test]
fn contrast_matrices_orthogonal_polynomials_and_splines_satisfy_identities() {
    // 1. Contrast coding schemes
    let c_sum = contrast_matrix(ContrastKind::Sum, 4, false).expect("Sum");
    assert_eq!((c_sum.nrows(), c_sum.ncols()), (4, 3));
    for j in 0..3 {
        let col_sum: f64 = (0..4).map(|i| c_sum[(i, j)]).sum();
        assert_close(col_sum, 0.0, 1e-14, "Sum contrast column sum");
    }

    let c_poly = contrast_matrix(ContrastKind::Poly, 4, false).expect("Poly");
    assert_eq!((c_poly.nrows(), c_poly.ncols()), (4, 3));
    let gram = so_linalg::gram_xtx(c_poly.as_ref()).expect("Gram matrix");
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(
                gram[(i, j)],
                expected,
                1e-13,
                "Poly contrast orthonormality",
            );
        }
    }

    let c_helm = contrast_matrix(ContrastKind::Helmert, 4, false).expect("Helmert");
    for j in 0..3 {
        for k in (j + 1)..3 {
            let ip: f64 = (0..4).map(|i| c_helm[(i, j)] * c_helm[(i, k)]).sum();
            assert_close(ip, 0.0, 1e-13, "Helmert orthogonality");
        }
    }

    let c_treat =
        contrast_matrix(ContrastKind::Treatment { reference: 1 }, 4, false).expect("Treatment");
    for j in 0..3 {
        assert_eq!(c_treat[(1, j)], 0.0, "reference level row must be zero");
    }

    // 2. Orthogonal polynomial basis PolyState
    let x: Vec<f64> = (0..25).map(|i| (i as f64) * 0.2 - 2.0).collect();
    let poly = PolyState::fit(&x, 3, false).expect("PolyState");
    let p_mat = poly.eval(&x).expect("poly eval");
    let p_gram = so_linalg::gram_xtx(p_mat.as_ref()).expect("Gram matrix");
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(p_gram[(i, j)], expected, 1e-12, "orthogonal poly Gram");
        }
    }

    // 3. B-spline partition of unity with include_intercept = true
    let bs = BSplineBasis::fit(&x, 6, 3, true).expect("BSplineBasis");
    let b_mat = bs.eval(&x).expect("bs eval");
    assert_eq!((b_mat.nrows(), b_mat.ncols()), (x.len(), 6));
    for i in 0..x.len() {
        let row_sum: f64 = (0..6).map(|j| b_mat[(i, j)]).sum();
        assert_close(row_sum, 1.0, 1e-13, "B-spline partition of unity");
    }

    // 4. Natural cubic spline exact zero second derivative at boundary knots
    let ns = NaturalSplineBasis::fit(&x, 5, false).expect("NaturalSplineBasis");
    let bk = ns.boundary_knots();
    let d2 = ns.eval_second_deriv(&bk).expect("ns second deriv");
    assert_eq!((d2.nrows(), d2.ncols()), (2, 5));
    for i in 0..2 {
        for j in 0..5 {
            assert_close(d2[(i, j)], 0.0, 1e-11, "natural spline boundary S'' = 0");
        }
    }
}
