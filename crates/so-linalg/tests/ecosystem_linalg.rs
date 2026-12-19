#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

#[path = "../src/reference.rs"]
mod reference;
use reference::{diff, product};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, HdfeSpec, LuSolver, Mat, SparseCsc, SvdSolver, SymEigSolver,
    col_ref_from_slice, frobenius_norm, gram_xtx, khatri_rao, kronecker, mat_from_row_major,
    solve_banded_spd, solve_discrete_lyapunov, solve_discrete_sylvester, woodbury_update,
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
fn dense_decompositions_qr_svd_cholesky_lu_symeig_consistency() {
    // Rank-deficient 5x3 design matrix where col2 = 2*col0 - col1
    let x = mat_from_row_major(
        &[
            1.0, 2.0, 0.0, 2.0, 1.0, 3.0, 3.0, 4.0, 2.0, 4.0, 3.0, 5.0, 5.0, 6.0, 4.0,
        ],
        5,
        3,
    )
    .expect("X");
    let qr = ColPivQrSolver::factor(x.as_ref(), None).expect("QR");
    assert_eq!(qr.rank(), 2);
    assert!(!qr.is_full_rank());

    let y = [1.0, 4.0, 5.0, 8.0, 9.0];
    let beta_qr = qr.solve_ls(col_ref_from_slice(&y)).expect("QR LS");
    let svd = SvdSolver::factor_thin(x.as_ref()).expect("SVD");
    assert_eq!(svd.rank(None).expect("rank"), 2);
    let beta_svd = svd.solve_ls(col_ref_from_slice(&y), None).expect("SVD LS");

    // Both QR basic solution and SVD min-norm solution must yield identical fitted values X * beta
    for i in 0..5 {
        let fit_qr: f64 = (0..3).map(|j| x[(i, j)] * beta_qr[j]).sum();
        let fit_svd: f64 = (0..3).map(|j| x[(i, j)] * beta_svd[j]).sum();
        assert_close(fit_qr, fit_svd, 1e-11, "QR vs SVD fitted values");
    }

    // SPD matrix: Cholesky, LU, and SymEig agree on inverse, determinant, and square root
    let a =
        mat_from_row_major(&[5.0, 1.2, -0.8, 1.2, 4.0, 0.6, -0.8, 0.6, 3.5], 3, 3).expect("SPD");
    let chol = CholeskySolver::factor(a.as_ref()).expect("Cholesky");
    let lu = LuSolver::factor(a.as_ref()).expect("LU");
    let eig = SymEigSolver::factor(a.as_ref()).expect("SymEig");

    let (sign, log_abs_det) = lu.log_abs_det();
    assert_eq!(sign, 1.0);
    assert_close(chol.log_det(), log_abs_det, 1e-13, "Cholesky vs LU log_det");
    let eig_log_det: f64 = eig.eigenvalues().iter().map(|v| v.ln()).sum();
    assert_close(chol.log_det(), eig_log_det, 1e-12, "SymEig log_det");

    let a_inv_c = chol.inverse().expect("inverse");
    let a_inv_l = lu.inverse().expect("inverse");
    assert!(
        frobenius_norm(diff(a_inv_c.as_ref(), a_inv_l.as_ref()).as_ref()).expect("norm") < 1e-12
    );

    let s = eig.sqrt_psd().expect("square root");
    let s_sq = product(s.as_ref(), s.as_ref());
    assert!(frobenius_norm(diff(s_sq.as_ref(), a.as_ref()).as_ref()).expect("norm") < 1e-12);

    // Gram matrix identity X^T X
    let xtx = gram_xtx(x.as_ref()).expect("Gram");
    let xtx_direct = product(x.as_ref().transpose(), x.as_ref());
    assert!(
        frobenius_norm(diff(xtx.as_ref(), xtx_direct.as_ref()).as_ref()).expect("norm") < 1e-12
    );
}

#[test]
fn matrix_equations_woodbury_sparse_banded_and_hdfe_projection() {
    // 1. Discrete Lyapunov: X - A X A^T = Q
    let a = mat_from_row_major(&[0.6, 0.2, -0.1, 0.5], 2, 2).expect("A");
    let q = mat_from_row_major(&[2.0, 0.4, 0.4, 1.5], 2, 2).expect("Q");
    let x_lyap = solve_discrete_lyapunov(a.as_ref(), q.as_ref()).expect("Lyapunov");
    let axb = product(
        product(a.as_ref(), x_lyap.as_ref()).as_ref(),
        a.as_ref().transpose(),
    );
    let resid_lyap = diff(diff(x_lyap.as_ref(), axb.as_ref()).as_ref(), q.as_ref());
    assert!(frobenius_norm(resid_lyap.as_ref()).expect("norm") < 1e-12);

    // 2. Discrete Sylvester: X - A X B = C
    let b = mat_from_row_major(&[0.4, -0.15, 0.1, 0.3], 2, 2).expect("B");
    let c = mat_from_row_major(&[1.0, 0.5, -0.2, 0.8], 2, 2).expect("C");
    let x_sylv = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref()).expect("Sylvester");
    let axb = product(product(a.as_ref(), x_sylv.as_ref()).as_ref(), b.as_ref());
    let resid_sylv = diff(diff(x_sylv.as_ref(), axb.as_ref()).as_ref(), c.as_ref());
    assert!(frobenius_norm(resid_sylv.as_ref()).expect("norm") < 1e-12);

    // 3. Woodbury update matches direct inverse (A + U C V)^{-1}
    let a0 = mat_from_row_major(&[4.0, 0.5, 0.0, 0.5, 3.0, 0.4, 0.0, 0.4, 2.5], 3, 3).expect("A0");
    let a0_inv = CholeskySolver::factor(a0.as_ref())
        .expect("chol")
        .inverse()
        .expect("inverse");
    let u = mat_from_row_major(&[1.0, 0.2, -0.5, 0.8, 0.3, -0.4], 3, 2).expect("U");
    let c_mat = mat_from_row_major(&[2.0, 0.3, 0.3, 1.5], 2, 2).expect("C");
    let c_inv = CholeskySolver::factor(c_mat.as_ref())
        .expect("chol C")
        .inverse()
        .expect("inverse");
    let v = u.as_ref().transpose();
    let wb = woodbury_update(a0_inv.as_ref(), u.as_ref(), c_inv.as_ref(), v).expect("Woodbury");
    let update = product(product(u.as_ref(), c_mat.as_ref()).as_ref(), v);
    let direct = Mat::from_fn(3, 3, |i, j| a0[(i, j)] + update[(i, j)]);
    let direct_inv = CholeskySolver::factor(direct.as_ref())
        .expect("direct chol")
        .inverse()
        .expect("inverse");
    assert!(frobenius_norm(diff(wb.as_ref(), direct_inv.as_ref()).as_ref()).expect("norm") < 1e-12);

    // 4. Kronecker and Khatri-Rao dimensions & values
    let kron = kronecker(a.as_ref(), b.as_ref()).expect("Kronecker");
    assert_eq!((kron.nrows(), kron.ncols()), (4, 4));
    assert_close(kron[(0, 0)], a[(0, 0)] * b[(0, 0)], 1e-14, "kron(0,0)");
    let kr = khatri_rao(a.as_ref(), b.as_ref()).expect("khatri_rao");
    assert_eq!((kr.nrows(), kr.ncols()), (4, 2));

    // 5. Sparse CSC Cholesky & CG + Banded SPD solve agree on a tridiagonal SPD system
    let n = 8;
    let mut triplets = Vec::new();
    let mut diag = vec![4.0_f64; n];
    let mut sub = vec![-1.0_f64; n - 1];
    for i in 0..n {
        triplets.push((i, i, diag[i]));
        if i + 1 < n {
            triplets.push((i + 1, i, sub[i]));
            triplets.push((i, i + 1, sub[i]));
        }
    }
    let sp = SparseCsc::from_triplets(n, n, &triplets).expect("SparseCsc");
    let rhs: Vec<f64> = (1..=n).map(|k| k as f64).collect();
    let x_chol = sp.solve_spd_cholesky(&rhs).expect("sparse chol");
    let x_cg = sp.solve_spd_cg(&rhs, 1e-12, 200).expect("sparse cg");
    let x_band = solve_banded_spd(&[std::mem::take(&mut diag), std::mem::take(&mut sub)], &rhs)
        .expect("banded spd");
    for i in 0..n {
        assert_close(x_chol[i], x_cg[i], 1e-10, "sparse chol vs cg");
        assert_close(x_chol[i], x_band[i], 1e-12, "sparse chol vs banded");
    }

    // 6. Two-way HDFE projection with singleton pruning eliminates group means to machine tol
    // 3 firms x 3 years (complete 9 obs) + 1 singleton firm/year observation (index 9)
    let fe_firm = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3];
    let fe_year = [0, 1, 2, 0, 1, 2, 0, 1, 2, 3];
    let y_col = [1.2, 2.5, 0.8, 3.1, 4.4, 2.7, 0.5, 1.9, 0.2, 99.0];
    let spec = HdfeSpec::new(&[&fe_firm, &fe_year])
        .expect("HdfeSpec")
        .with_drop_singletons(true);
    let out = spec.demean_columns(&[&y_col]).expect("demean");
    assert_eq!(out.info.n_singletons_dropped, 1);
    assert_eq!(out.info.n_active, 9);
    assert_eq!(out.info.absorbed_dof, 5); // 3 + 3 - 1 connected component
    assert!(out.max_residual < 1e-11);
    let expanded = out.expand_column(0).expect("expand");
    assert_eq!(expanded[9], 0.0, "dropped singleton expands to 0.0");

    // Verify zero-sum within every retained firm and year
    for g in 0..3 {
        let firm_sum: f64 = (0..9)
            .filter(|&i| fe_firm[i] == g)
            .map(|i| expanded[i])
            .sum();
        let year_sum: f64 = (0..9)
            .filter(|&i| fe_year[i] == g)
            .map(|i| expanded[i])
            .sum();
        assert!(firm_sum.abs() < 1e-10);
        assert!(year_sum.abs() < 1e-10);
    }

    // Smoke-check Mat allocation works seamlessly via re-export
    let eye = Mat::<f64>::identity(2, 2);
    assert_eq!(eye[(0, 0)], 1.0);
}
