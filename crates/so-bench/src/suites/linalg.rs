//! Layer-1 benchmark suite for `so-linalg` (including explicit `RowMajor` + `ColMajor` layouts).

use std::hint::black_box;

use so_core::SoRng;
use so_linalg::fft::autocovariance_rfft;
use so_linalg::vml::{vml_exp_into, vml_ln_into};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, HdfeSlopeSpec, HdfeSpec, LuSolver, Mat, MatRef, SparseCholesky,
    SparseCsc, SparseSelInv, SvdSolver, SymEigSolver, SymbolicSparseCholesky, Workspace,
    col_ref_from_slice, frobenius_norm, gram_xtx, mat_ref_col_major, mat_ref_row_major,
    mat_to_row_major, max_asymmetry, shrink_off_diagonal_in_place, solve_banded_spd,
    sparse_spd_trace_ainv_b_with_workspace,
};

use crate::harness::{BenchCaseResult, RunConfig, matches_filter, run_case};

const CRATE_NAME: &str = "so-linalg";
const BENCH_NAME: &str = "linalg_kernels";

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn bench_gram_xtx_dense(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 32) } else { (10_000, 64) };
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let frob_sq = frobenius_norm(x.as_ref())
        .map_err(|e| e.to_string())?
        .powi(2);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gram_xtx_dense",
        warmup,
        iters,
        || {
            let g = gram_xtx(black_box(x.as_ref())).map_err(|e| e.to_string())?;
            let asym = max_asymmetry(g.as_ref()).map_err(|e| e.to_string())?;
            let tr: f64 = (0..p).map(|j| g[(j, j)]).sum();
            let rel_tr_err = (tr - frob_sq).abs() / frob_sq.max(1.0);
            let max_err = asym.max(rel_tr_err);
            if !max_err.is_finite() || max_err > 1e-9 {
                return Err(format!("gram_xtx_dense accuracy failed: {max_err:.3e}"));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_gram_xtx_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 32) } else { (10_000, 64) };
    let mut rng = SoRng::seed(101);
    let x_mat = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let frob_sq = frobenius_norm(x_col).map_err(|e| e.to_string())?.powi(2);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gram_xtx_col_major",
        warmup,
        iters,
        || {
            let g = gram_xtx(black_box(x_col)).map_err(|e| e.to_string())?;
            let asym = max_asymmetry(g.as_ref()).map_err(|e| e.to_string())?;
            let tr: f64 = (0..p).map(|j| g[(j, j)]).sum();
            let rel_tr_err = (tr - frob_sq).abs() / frob_sq.max(1.0);
            let max_err = asym.max(rel_tr_err);
            if !max_err.is_finite() || max_err > 1e-9 {
                return Err(format!("gram_xtx_col_major accuracy failed: {max_err:.3e}"));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_gram_xtx_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 32) } else { (10_000, 64) };
    let mut rng = SoRng::seed(101);
    let x_mat = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let g_ref = gram_xtx(x_mat.as_ref()).map_err(|e| e.to_string())?;
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gram_xtx_row_major",
        warmup,
        iters,
        || {
            let g = gram_xtx(black_box(x_row)).map_err(|e| e.to_string())?;
            let asym = max_asymmetry(g.as_ref()).map_err(|e| e.to_string())?;
            let mut layout_diff = 0.0_f64;
            for j in 0..p {
                for i in 0..p {
                    layout_diff = layout_diff.max((g[(i, j)] - g_ref[(i, j)]).abs());
                }
            }
            let max_err = asym.max(layout_diff);
            if !max_err.is_finite() || max_err > 1e-9 {
                return Err(format!(
                    "gram_xtx_row_major accuracy failed: asym={asym:.3e}, layout_diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn make_qr_ls_problem(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.5 * ((j as f64) - 0.5 * (p as f64)) / (p as f64))
        .collect();
    let mut y = vec![0.0_f64; n];
    for (i, yi) in y.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for (j, &bj) in beta_true.iter().enumerate() {
            s += x[(i, j)] * bj;
        }
        *yi = s;
    }
    (x, y, beta_true)
}

fn bench_col_piv_qr_ls(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 24) } else { (4_000, 48) };
    let (x, y, beta_true) = make_qr_ls_problem(n, p, 202);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "col_piv_qr_ls",
        warmup,
        iters,
        || {
            let qr =
                ColPivQrSolver::factor(black_box(x.as_ref()), None).map_err(|e| e.to_string())?;
            let beta_hat = qr
                .solve_ls(col_ref_from_slice(&y))
                .map_err(|e| e.to_string())?;
            let max_err = beta_true
                .iter()
                .enumerate()
                .map(|(j, &bt)| (beta_hat[j] - bt).abs())
                .fold(0.0_f64, f64::max);
            if qr.rank() != p || !max_err.is_finite() || max_err > 1e-10 {
                return Err(format!(
                    "col_piv_qr_ls accuracy failed: rank={}, max_abs_err={max_err:.3e}",
                    qr.rank()
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_col_piv_qr_ls_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 24) } else { (4_000, 48) };
    let (x_mat, y, beta_true) = make_qr_ls_problem(n, p, 202);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "col_piv_qr_ls_col_major",
        warmup,
        iters,
        || {
            let qr = ColPivQrSolver::factor(black_box(x_col), None).map_err(|e| e.to_string())?;
            let beta_hat = qr
                .solve_ls(col_ref_from_slice(&y))
                .map_err(|e| e.to_string())?;
            let max_err = beta_true
                .iter()
                .enumerate()
                .map(|(j, &bt)| (beta_hat[j] - bt).abs())
                .fold(0.0_f64, f64::max);
            if qr.rank() != p || !max_err.is_finite() || max_err > 1e-10 {
                return Err(format!(
                    "col_piv_qr_ls_col_major accuracy failed: rank={}, max_abs_err={max_err:.3e}",
                    qr.rank()
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_col_piv_qr_ls_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 24) } else { (4_000, 48) };
    let (x_mat, y, beta_true) = make_qr_ls_problem(n, p, 202);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let ref_qr = ColPivQrSolver::factor(x_mat.as_ref(), None).map_err(|e| e.to_string())?;
    let beta_ref = ref_qr
        .solve_ls(col_ref_from_slice(&y))
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "col_piv_qr_ls_row_major",
        warmup,
        iters,
        || {
            let qr = ColPivQrSolver::factor(black_box(x_row), None).map_err(|e| e.to_string())?;
            let beta_hat = qr
                .solve_ls(col_ref_from_slice(&y))
                .map_err(|e| e.to_string())?;
            let true_err = beta_true
                .iter()
                .enumerate()
                .map(|(j, &bt)| (beta_hat[j] - bt).abs())
                .fold(0.0_f64, f64::max);
            let layout_diff = (0..p)
                .map(|j| (beta_hat[j] - beta_ref[j]).abs())
                .fold(0.0_f64, f64::max);
            let max_err = true_err.max(layout_diff);
            if qr.rank() != p || !max_err.is_finite() || max_err > 1e-10 {
                return Err(format!(
                    "col_piv_qr_ls_row_major accuracy failed: rank={}, true_err={true_err:.3e}, layout_diff={layout_diff:.3e}",
                    qr.rank()
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_cholesky_factor_solve(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let d = if cfg.quick { 128 } else { 384 };
    let mut rng = SoRng::seed(303);
    let m = Mat::from_fn(d, d, |_, _| rng.standard_normal() / (d as f64).sqrt());
    let mut a = gram_xtx(m.as_ref()).map_err(|e| e.to_string())?;
    for i in 0..d {
        a[(i, i)] += 2.0;
    }
    let x_true: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();
    let mut b = vec![0.0_f64; d];
    for (i, bi) in b.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for (j, &xj) in x_true.iter().enumerate() {
            s += a[(i, j)] * xj;
        }
        *bi = s;
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "cholesky_factor_solve",
        warmup,
        iters,
        || {
            let chol = CholeskySolver::factor(black_box(a.as_ref())).map_err(|e| e.to_string())?;
            let x_hat = chol
                .solve(col_ref_from_slice(&b))
                .map_err(|e| e.to_string())?;
            let max_err = x_true
                .iter()
                .enumerate()
                .map(|(i, &xt)| (x_hat[i] - xt).abs())
                .fold(0.0_f64, f64::max);
            if !chol.log_det().is_finite() || !max_err.is_finite() || max_err > 1e-9 {
                return Err(format!(
                    "cholesky_factor_solve accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_svd_thin_factor(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (400, 32) } else { (1_500, 64) };
    let mut rng = SoRng::seed(404);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let frob_sq = frobenius_norm(x.as_ref())
        .map_err(|e| e.to_string())?
        .powi(2);
    let (warmup, iters) = if cfg.quick { (2, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svd_thin_factor",
        warmup,
        iters,
        || {
            let svd = SvdSolver::factor_thin(black_box(x.as_ref())).map_err(|e| e.to_string())?;
            let s_sq: f64 = svd.singular_values().iter().map(|&s| s * s).sum();
            let rel_err = (s_sq - frob_sq).abs() / frob_sq.max(1.0);
            if !rel_err.is_finite() || rel_err > 1e-10 {
                return Err(format!(
                    "svd_thin_factor accuracy failed: rel_err={rel_err:.3e}"
                ));
            }
            Ok(Some(rel_err))
        },
    )
}

fn bench_hdfe_two_way_demean(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, g1_count, g2_count) = if cfg.quick {
        (4_000, 200, 40)
    } else {
        (25_000, 1_000, 100)
    };
    let mut rng = SoRng::seed(505);
    let mut g1 = Vec::with_capacity(n);
    let mut g2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    for i in 0..n {
        let u = i % g1_count;
        let t = (i / g1_count + (i * 7)) % g2_count;
        g1.push(u);
        g2.push(t);
        let fe1 = ((u % 17) as f64) * 0.25;
        let fe2 = ((t % 11) as f64) * -0.15;
        let v1 = rng.standard_normal() + 0.3 * fe1;
        let v2 = rng.standard_normal() + 0.2 * fe2;
        x1.push(v1);
        x2.push(v2);
        y.push(fe1 + fe2 + 1.5 * v1 - 0.8 * v2 + 0.5 * rng.standard_normal());
    }
    let spec = HdfeSpec::new(&[&g1, &g2])
        .map_err(|e| e.to_string())?
        .with_tol(1e-10)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hdfe_two_way_demean",
        warmup,
        iters,
        || {
            let prep = spec.prepare().map_err(|e| e.to_string())?;
            let (demeaned, _iters, max_res) = prep
                .demean_slices(black_box(&[&y, &x1, &x2]))
                .map_err(|e| e.to_string())?;
            if demeaned.len() != 3 || !max_res.is_finite() || max_res > 1e-8 {
                return Err(format!(
                    "hdfe_two_way_demean accuracy failed: max_res={max_res:.3e}"
                ));
            }
            Ok(Some(max_res))
        },
    )
}

fn bench_hdfe_xor_peeling_cascade(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    // Deep cascading singleton chain appended to a dense 2-way core:
    // linear-time O(N*G + sum_g K_g) 2-core XOR peeling peels the entire chain in one pass.
    let (n_core, chain_pairs) = if cfg.quick {
        (4_000, 1_500)
    } else {
        (20_000, 8_000)
    };
    let n_ent = 250usize;
    let n_time = 40usize;
    let mut g1 = Vec::with_capacity(n_core + 2 * chain_pairs);
    let mut g2 = Vec::with_capacity(n_core + 2 * chain_pairs);
    for i in 0..n_core {
        g1.push(i % n_ent);
        g2.push((i / n_ent + (i * 5)) % n_time);
    }
    // Chain of degree-2 links anchored at a single leaf at the tail -> full cascade of 2*chain_pairs rows.
    for k in 0..chain_pairs {
        let e_id = n_ent + k;
        let t_prev = if k == 0 { 0 } else { n_time + k - 1 };
        let t_curr = n_time + k;
        g1.push(e_id);
        g2.push(t_prev);
        g1.push(e_id);
        g2.push(t_curr);
    }
    let expected_dropped = 2 * chain_pairs;
    let spec = HdfeSpec::new(&[&g1, &g2])
        .map_err(|e| e.to_string())?
        .with_drop_singletons(true);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hdfe_xor_peeling_cascade",
        warmup,
        iters,
        || {
            let prep = black_box(&spec).prepare().map_err(|e| e.to_string())?;
            if prep.n_singletons_dropped != expected_dropped || prep.n_active != n_core {
                return Err(format!(
                    "hdfe_xor_peeling_cascade mismatch: dropped={} (expected {}), active={} (expected {})",
                    prep.n_singletons_dropped, expected_dropped, prep.n_active, n_core
                ));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_hdfe_varying_slopes(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_firms, n_years) = if cfg.quick { (200, 12) } else { (1_000, 20) };
    let n = n_firms * n_years;
    let mut rng = SoRng::seed(515);
    let mut firms = Vec::with_capacity(n);
    let mut years = Vec::with_capacity(n);
    let mut t_trend = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    for f in 0..n_firms {
        let alpha_f = ((f % 19) as f64) * 0.2 - 1.5;
        let slope_f = ((f % 13) as f64) * 0.05 - 0.3;
        for t in 0..n_years {
            let tf = t as f64;
            let gamma_t = ((t % 7) as f64) * -0.15;
            let v1 = rng.standard_normal() + 0.2 * alpha_f + 0.1 * slope_f * tf;
            firms.push(f);
            years.push(t);
            t_trend.push(tf);
            x1.push(v1);
            y.push(alpha_f + slope_f * tf + gamma_t + 1.25 * v1 + 0.4 * rng.standard_normal());
        }
    }
    let expected_dof = (n_firms + n_years - 1) + n_firms - 1;
    let slope_spec = HdfeSlopeSpec::new(0, true, &[&t_trend]).map_err(|e| e.to_string())?;
    let spec = HdfeSpec::new(&[&firms, &years])
        .map_err(|e| e.to_string())?
        .with_slope(slope_spec)
        .map_err(|e| e.to_string())?
        .with_tol(1e-10)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hdfe_varying_slopes",
        warmup,
        iters,
        || {
            let prep = spec.prepare().map_err(|e| e.to_string())?;
            let (demeaned, _iters, max_res) = prep
                .demean_slices(black_box(&[&y, &x1]))
                .map_err(|e| e.to_string())?;
            if prep.absorbed_dof != expected_dof
                || demeaned.len() != 2
                || !max_res.is_finite()
                || max_res > 1e-8
            {
                return Err(format!(
                    "hdfe_varying_slopes accuracy failed: dof={} (expected {}), max_res={max_res:.3e}",
                    prep.absorbed_dof, expected_dof
                ));
            }
            Ok(Some(max_res))
        },
    )
}

fn bench_sparse_spd_cg_and_banded(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_band = if cfg.quick { 4_096 } else { 16_384 };
    let n_cg = if cfg.quick { 512 } else { 2_048 };
    let mut rng = SoRng::seed(606);

    // Pentadiagonal SPD matrix: diag = 6, sub1 = -1.5, sub2 = 0.25.
    let lower_bands = vec![
        vec![6.0_f64; n_band],
        vec![-1.5_f64; n_band.saturating_sub(1)],
        vec![0.25_f64; n_band.saturating_sub(2)],
    ];
    let x_band_true: Vec<f64> = (0..n_band).map(|_| rng.standard_normal()).collect();
    let mut b_band = vec![0.0_f64; n_band];
    for (i, bi) in b_band.iter_mut().enumerate() {
        let mut s = 6.0 * x_band_true[i];
        if i >= 1 {
            s += -1.5 * x_band_true[i - 1];
        }
        if i + 1 < n_band {
            s += -1.5 * x_band_true[i + 1];
        }
        if i >= 2 {
            s += 0.25 * x_band_true[i - 2];
        }
        if i + 2 < n_band {
            s += 0.25 * x_band_true[i + 2];
        }
        *bi = s;
    }

    // Sparse SPD tridiagonal matrix for CG.
    let mut triplets = Vec::with_capacity(n_cg * 4);
    for i in 0..n_cg {
        triplets.push((i, i, 5.0_f64));
        if i + 1 < n_cg {
            triplets.push((i, i + 1, -1.0_f64));
            triplets.push((i + 1, i, -1.0_f64));
        }
    }
    let sp = SparseCsc::from_triplets(n_cg, n_cg, &triplets).map_err(|e| e.to_string())?;
    let x_cg_true: Vec<f64> = (0..n_cg).map(|_| rng.standard_normal()).collect();
    let b_cg = sp.spmv(&x_cg_true).map_err(|e| e.to_string())?;

    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sparse_spd_cg_and_banded",
        warmup,
        iters,
        || {
            let x_band = solve_banded_spd(black_box(&lower_bands), black_box(&b_band))
                .map_err(|e| e.to_string())?;
            let x_cg = sp
                .solve_spd_cg(black_box(&b_cg), 1e-11, 500)
                .map_err(|e| e.to_string())?;
            let err_band = x_band
                .iter()
                .zip(x_band_true.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let err_cg = x_cg
                .iter()
                .zip(x_cg_true.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_err = err_band.max(err_cg);
            if !max_err.is_finite() || max_err > 1e-7 {
                return Err(format!(
                    "sparse_spd_cg_and_banded accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_sym_eig_factor(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let d = if cfg.quick { 128 } else { 400 };
    let mut rng = SoRng::seed(707);
    let m = Mat::from_fn(d, d, |_, _| rng.standard_normal() / (d as f64).sqrt());
    let mut a = gram_xtx(m.as_ref()).map_err(|e| e.to_string())?;
    for i in 0..d {
        a[(i, i)] += 1.5;
    }
    let frob_sq = frobenius_norm(a.as_ref())
        .map_err(|e| e.to_string())?
        .powi(2);
    let tr_ref: f64 = (0..d).map(|i| a[(i, i)]).sum();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sym_eig_factor",
        warmup,
        iters,
        || {
            let eig = SymEigSolver::factor(black_box(a.as_ref())).map_err(|e| e.to_string())?;
            let vals = eig.eigenvalues();
            let tr_eig: f64 = vals.iter().sum();
            let sq_eig: f64 = vals.iter().map(|&v| v * v).sum();
            let tr_err = (tr_eig - tr_ref).abs() / tr_ref.abs().max(1.0);
            let sq_err = (sq_eig - frob_sq).abs() / frob_sq.max(1.0);
            let max_err = tr_err.max(sq_err);
            if vals.len() != d || !max_err.is_finite() || max_err > 1e-10 {
                return Err(format!(
                    "sym_eig_factor accuracy failed: max_rel_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_lu_factor_solve(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let d = if cfg.quick { 128 } else { 384 };
    let mut rng = SoRng::seed(808);
    let mut a = Mat::from_fn(d, d, |_, _| rng.standard_normal() / (d as f64).sqrt());
    for i in 0..d {
        a[(i, i)] += 2.5;
    }
    let x_true: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();
    let mut b = vec![0.0_f64; d];
    for (i, bi) in b.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for (j, &xj) in x_true.iter().enumerate() {
            s += a[(i, j)] * xj;
        }
        *bi = s;
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "lu_factor_solve",
        warmup,
        iters,
        || {
            let lu = LuSolver::factor(black_box(a.as_ref())).map_err(|e| e.to_string())?;
            let x_hat = lu
                .solve(col_ref_from_slice(&b))
                .map_err(|e| e.to_string())?;
            let max_err = x_true
                .iter()
                .enumerate()
                .map(|(i, &xt)| (x_hat[i] - xt).abs())
                .fold(0.0_f64, f64::max);
            if !lu.log_abs_det().1.is_finite() || !max_err.is_finite() || max_err > 1e-9 {
                return Err(format!(
                    "lu_factor_solve accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_shrink_off_diagonal_in_place(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 150 } else { 400 };
    let shrinkage = 0.35_f64;
    let mut rng = SoRng::seed(1313);
    let base = Mat::from_fn(n, n, |i, j| {
        if i == j {
            2.0 + 0.1 * rng.standard_normal().abs()
        } else {
            rng.standard_normal()
        }
    });
    let diag_orig: Vec<f64> = (0..n).map(|i| base[(i, i)]).collect();
    let off_expected = base[(0, 1)] * (1.0 - shrinkage);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "shrink_off_diagonal_in_place",
        warmup,
        iters,
        || {
            let mut m = base.clone();
            shrink_off_diagonal_in_place(black_box(m.as_mut()), black_box(shrinkage))
                .map_err(|e| e.to_string())?;
            let diag_err = diag_orig
                .iter()
                .enumerate()
                .map(|(i, &d)| (m[(i, i)] - d).abs())
                .fold(0.0_f64, f64::max);
            let off_err = (m[(0, 1)] - off_expected).abs();
            let max_err = diag_err.max(off_err);
            if !max_err.is_finite() || max_err > 1e-13 {
                return Err(format!(
                    "shrink_off_diagonal_in_place accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_sparse_cholesky_selinv_trace(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 400 } else { 2_000 };
    let rho = 0.6_f64;
    let inv_omr2 = 1.0 / (1.0 - rho * rho);
    let mut triplets_a = Vec::with_capacity(3 * n);
    let mut triplets_b = Vec::with_capacity(n);
    for i in 0..n {
        let diag = if i == 0 || i + 1 == n {
            inv_omr2 + 0.5
        } else {
            (1.0 + rho * rho) * inv_omr2 + 0.5
        };
        triplets_a.push((i, i, diag));
        triplets_b.push((i, i, 1.0));
        if i + 1 < n {
            let off = -rho * inv_omr2;
            triplets_a.push((i + 1, i, off));
            triplets_a.push((i, i + 1, off));
        }
    }
    let a = SparseCsc::from_triplets(n, n, &triplets_a).map_err(|e| e.to_string())?;
    let b = SparseCsc::from_triplets(n, n, &triplets_b).map_err(|e| e.to_string())?;
    let sym = SymbolicSparseCholesky::analyze(&a).map_err(|e| e.to_string())?;
    let mut factor_ws =
        Workspace::with_capacity_bytes(sym.factor_workspace_bytes().map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let mut chol = SparseCholesky::factor_with_symbolic(&sym, &a, &mut factor_ws)
        .map_err(|e| e.to_string())?;
    let mut selinv: SparseSelInv = chol.selected_inverse().map_err(|e| e.to_string())?;
    let mut selinv_ws =
        Workspace::with_capacity_bytes(chol.selinv_workspace_bytes().map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sparse_cholesky_selinv_trace",
        warmup,
        iters,
        || {
            chol.refactor_into(black_box(&a), &mut factor_ws)
                .map_err(|e| e.to_string())?;
            chol.selected_inverse_into(&mut selinv, &mut selinv_ws)
                .map_err(|e| e.to_string())?;
            let tr_inv = sparse_spd_trace_ainv_b_with_workspace(
                black_box(&chol),
                black_box(&b),
                &mut selinv_ws,
            )
            .map_err(|e| e.to_string())?;
            let diag_sum: f64 = (0..n).filter_map(|i| selinv.get(i, i)).sum();
            let err = (tr_inv - diag_sum).abs();
            if !tr_inv.is_finite() || !err.is_finite() || err > 1e-10 {
                return Err(format!(
                    "sparse_cholesky_selinv_trace mismatch: tr={tr_inv}, diag_sum={diag_sum}, err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_vml_exp_into(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 65_536 } else { 262_144 };
    let mut rng = SoRng::seed(1414);
    let src: Vec<f64> = (0..n).map(|_| rng.standard_normal() * 4.0).collect();
    let check_idx: Vec<usize> = (0..64).map(|k| (k * n) / 64).collect();
    let expected: Vec<f64> = check_idx.iter().map(|&i| src[i].exp()).collect();
    let mut dst = vec![0.0_f64; n];
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "vml_exp_into",
        warmup,
        iters,
        || {
            vml_exp_into(black_box(&src), black_box(&mut dst)).map_err(|e| e.to_string())?;
            let max_rel_err = check_idx
                .iter()
                .zip(expected.iter())
                .map(|(&i, &ref_y)| (dst[i] - ref_y).abs() / ref_y.abs().max(1.0))
                .fold(0.0_f64, f64::max);
            if !max_rel_err.is_finite() || max_rel_err > 1e-13 {
                return Err(format!(
                    "vml_exp_into accuracy failed: max_rel_err={max_rel_err:.3e}"
                ));
            }
            Ok(Some(max_rel_err))
        },
    )
}

fn bench_vml_ln_into(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 65_536 } else { 262_144 };
    let mut rng = SoRng::seed(1515);
    let src: Vec<f64> = (0..n)
        .map(|_| (2.0 * rng.standard_normal()).exp())
        .collect();
    let check_idx: Vec<usize> = (0..64).map(|k| (k * n) / 64).collect();
    let expected: Vec<f64> = check_idx.iter().map(|&i| src[i].ln()).collect();
    let mut dst = vec![0.0_f64; n];
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "vml_ln_into",
        warmup,
        iters,
        || {
            vml_ln_into(black_box(&src), black_box(&mut dst)).map_err(|e| e.to_string())?;
            let max_rel_err = check_idx
                .iter()
                .zip(expected.iter())
                .map(|(&i, &ref_y)| (dst[i] - ref_y).abs() / ref_y.abs().max(1.0))
                .fold(0.0_f64, f64::max);
            if !max_rel_err.is_finite() || max_rel_err > 1e-13 {
                return Err(format!(
                    "vml_ln_into accuracy failed: max_rel_err={max_rel_err:.3e}"
                ));
            }
            Ok(Some(max_rel_err))
        },
    )
}

fn bench_autocovariance_rfft(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 4_096 } else { 32_768 };
    let mut rng = SoRng::seed(1616);
    let x: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.07).sin() + 0.5 * rng.standard_normal())
        .collect();
    let mean = x.iter().sum::<f64>() / (n as f64);
    let check_lags = [0usize, 1, 7, 31];
    let expected: Vec<f64> = check_lags
        .iter()
        .map(|&lag| {
            let mut acc = 0.0_f64;
            for t in 0..(n - lag) {
                acc += (x[t] - mean) * (x[t + lag] - mean);
            }
            acc / (n as f64)
        })
        .collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "autocovariance_rfft",
        warmup,
        iters,
        || {
            let ac = autocovariance_rfft(black_box(&x)).map_err(|e| e.to_string())?;
            if ac.len() != n {
                return Err(format!(
                    "autocovariance_rfft length mismatch: got {}, expected {n}",
                    ac.len()
                ));
            }
            let max_err = check_lags
                .iter()
                .zip(expected.iter())
                .map(|(&lag, &ref_v)| (ac[lag] - ref_v).abs())
                .fold(0.0_f64, f64::max);
            if !max_err.is_finite() || max_err > 1e-11 {
                return Err(format!(
                    "autocovariance_rfft accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [(&str, CaseFn); 19] = [
        ("gram_xtx_dense", bench_gram_xtx_dense),
        ("gram_xtx_col_major", bench_gram_xtx_col_major),
        ("gram_xtx_row_major", bench_gram_xtx_row_major),
        ("col_piv_qr_ls", bench_col_piv_qr_ls),
        ("col_piv_qr_ls_col_major", bench_col_piv_qr_ls_col_major),
        ("col_piv_qr_ls_row_major", bench_col_piv_qr_ls_row_major),
        ("cholesky_factor_solve", bench_cholesky_factor_solve),
        ("svd_thin_factor", bench_svd_thin_factor),
        ("sym_eig_factor", bench_sym_eig_factor),
        ("lu_factor_solve", bench_lu_factor_solve),
        ("hdfe_two_way_demean", bench_hdfe_two_way_demean),
        ("hdfe_xor_peeling_cascade", bench_hdfe_xor_peeling_cascade),
        ("hdfe_varying_slopes", bench_hdfe_varying_slopes),
        ("sparse_spd_cg_and_banded", bench_sparse_spd_cg_and_banded),
        (
            "sparse_cholesky_selinv_trace",
            bench_sparse_cholesky_selinv_trace,
        ),
        (
            "shrink_off_diagonal_in_place",
            bench_shrink_off_diagonal_in_place,
        ),
        ("vml_exp_into", bench_vml_exp_into),
        ("vml_ln_into", bench_vml_ln_into),
        ("autocovariance_rfft", bench_autocovariance_rfft),
    ];

    let mut out = Vec::with_capacity(cases.len());
    for (name, func) in cases {
        if !matches_filter(cfg, CRATE_NAME, BENCH_NAME, name) {
            continue;
        }
        if let Some(res) = func(cfg)? {
            out.push(res);
        }
    }
    Ok(out)
}
