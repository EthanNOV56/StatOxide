//! Wave B1 integration & numerical accuracy tests for `mgcv`-grade GAM/BAM and
//! `glmmTMB`/`MixedModels.jl`-grade GLMM + structured LMM + `rePCA`.

use std::f64::consts::PI;

use so_core::{ConfigBuilder, PostEstimable, Predictable, SoResult, SoRng};
use so_infer::Sample;
use so_linalg::Mat;
use so_reg::{
    BamConfig, BamModel, GamConfig, GamModel, GamSmoothingMethod, GamSpec, GlmFamily, GlmLink,
    GlmmApprox, GlmmConfig, GlmmFamily, GlmmModel, GlmmRandomTerm, GlmmSpec, LmmConfig, LmmModel,
    LmmSpec, RandomCovStructure, SmoothBasis, SmoothTerm, parse_gam_formula,
};
use so_special::expit;

fn central_fd_grad<F>(mut f: F, x: &[f64], eps: f64) -> SoResult<Vec<f64>>
where
    F: FnMut(&[f64]) -> SoResult<f64>,
{
    let mut grad = Vec::with_capacity(x.len());
    let mut work = x.to_vec();
    for j in 0..x.len() {
        let h = eps * (1.0 + x[j].abs());
        let orig = work[j];
        work[j] = orig + h;
        let fp = f(&work)?;
        work[j] = orig - h;
        let fm = f(&work)?;
        work[j] = orig;
        grad.push((fp - fm) / (2.0 * h));
    }
    Ok(grad)
}

fn max_rel_err(analytic: &[f64], fd: &[f64]) -> f64 {
    analytic
        .iter()
        .zip(fd.iter())
        .map(|(&a, &b)| (a - b).abs() / (1.0 + a.abs().max(b.abs())))
        .fold(0.0_f64, f64::max)
}

// ============================================================================
// 1. GLMM Exact Analytic Gradient vs Central FD (<= 1e-8) Across ALL 7 Families,
//    ZI, Dispersion, ALL 7 Covariance Structures, AGHQ, and Crossed Sparse REs
// ============================================================================

#[test]
fn glmm_analytic_grad_matches_central_fd_all_7_families_zi_disp() -> SoResult<()> {
    let mut rng = SoRng::seed(9001);
    let n_groups = 12usize;
    let per_g = 6usize;
    let n = n_groups * per_g;
    let groups: Vec<usize> = (0..n).map(|i| i / per_g).collect();
    let x = Mat::from_fn(n, 2, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.6 * rng.standard_normal()
        }
    });
    let z = Mat::from_fn(n, 1, |_, _| 1.0);
    let zi_x = Mat::from_fn(n, 2, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.5 * rng.standard_normal()
        }
    });
    let disp_x = Mat::from_fn(n, 2, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.4 * rng.standard_normal()
        }
    });

    let term = GlmmRandomTerm {
        z: z.as_ref(),
        groups: &groups,
        cov_structure: RandomCovStructure::Unstructured,
        time_coords: None,
    };

    // Synthetic valid responses for every family.
    let y_gauss: Vec<f64> = (0..n)
        .map(|i| 0.5 + 0.7 * x[(i, 1)] + 0.8 * rng.standard_normal())
        .collect();
    let y_bin: Vec<f64> = (0..n)
        .map(|i| {
            if rng.next_f64() < expit(0.2 + 0.6 * x[(i, 1)]) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let y_count: Vec<f64> = (0..n)
        .map(|i| {
            if i % 5 == 0 {
                0.0
            } else {
                ((i % 7) as f64) + 1.0
            }
        })
        .collect();
    let y_gamma: Vec<f64> = (0..n)
        .map(|i| (0.4 + 0.3 * x[(i, 1)]).exp() * (0.5 + rng.next_f64()))
        .collect();
    let y_beta: Vec<f64> = (0..n)
        .map(|i| {
            (0.15 + 0.7 * expit(0.2 + 0.4 * x[(i, 1)] + 0.2 * rng.standard_normal()))
                .clamp(0.05, 0.95)
        })
        .collect();

    let cases: Vec<(&str, GlmmFamily, &[f64], bool, bool, Vec<f64>)> = vec![
        (
            "Gaussian",
            GlmmFamily::Gaussian,
            &y_gauss,
            false,
            false,
            vec![0.4, 0.5, -0.3, -0.2],
        ),
        (
            "Gaussian+disp",
            GlmmFamily::Gaussian,
            &y_gauss,
            false,
            true,
            vec![0.4, 0.5, -0.3, -0.2, 0.15],
        ),
        (
            "Binomial",
            GlmmFamily::Binomial,
            &y_bin,
            false,
            false,
            vec![0.1, 0.5, -0.4],
        ),
        (
            "Poisson",
            GlmmFamily::Poisson,
            &y_count,
            false,
            false,
            vec![0.7, 0.3, -0.5],
        ),
        (
            "ZIPoisson",
            GlmmFamily::Poisson,
            &y_count,
            true,
            false,
            vec![0.7, 0.3, -0.5, -0.9, 0.2],
        ),
        (
            "NegBin2",
            GlmmFamily::NegBin2,
            &y_count,
            false,
            false,
            vec![0.7, 0.3, -0.5, 0.4],
        ),
        (
            "ZINegBin2+disp",
            GlmmFamily::NegBin2,
            &y_count,
            true,
            true,
            vec![0.7, 0.3, -0.5, -0.8, 0.25, 0.4, -0.15],
        ),
        (
            "NegBin1+disp",
            GlmmFamily::NegBin1,
            &y_count,
            false,
            true,
            vec![0.7, 0.3, -0.5, 0.2, -0.1],
        ),
        (
            "Gamma+disp",
            GlmmFamily::Gamma,
            &y_gamma,
            false,
            true,
            vec![0.3, 0.25, -0.4, -0.3, 0.12],
        ),
        (
            "Beta+disp",
            GlmmFamily::Beta,
            &y_beta,
            false,
            true,
            vec![0.1, 0.3, -0.4, 1.4, -0.2],
        ),
    ];

    for (label, fam, y, use_zi, use_disp, psi) in cases {
        let zx = use_zi.then_some(zi_x.as_ref());
        let dx = use_disp.then_some(disp_x.as_ref());
        let (_, g_ana) = GlmmModel::eval_nll_and_grad_spec(
            x.as_ref(),
            y,
            &[term],
            fam,
            GlmmApprox::Laplace,
            None,
            None,
            zx,
            dx,
            &psi,
        )?;
        let g_fd = central_fd_grad(
            |p_try| {
                Ok(GlmmModel::eval_nll_and_grad_spec(
                    x.as_ref(),
                    y,
                    &[term],
                    fam,
                    GlmmApprox::Laplace,
                    None,
                    None,
                    zx,
                    dx,
                    p_try,
                )?
                .0)
            },
            &psi,
            5e-6,
        )?;
        let err = max_rel_err(&g_ana, &g_fd);
        assert!(
            err <= 1e-8,
            "{label} Laplace grad mismatch: max_rel_err={err:.3e}, ana={g_ana:?}, fd={g_fd:?}"
        );
    }

    // AGHQ (n_agq = 7) exact finite-Q gradient vs central FD on Binomial & ZINB2.
    let psi_agq = vec![0.15, 0.45, -0.35];
    let (_, g_agq) = GlmmModel::eval_nll_and_grad_spec(
        x.as_ref(),
        &y_bin,
        &[term],
        GlmmFamily::Binomial,
        GlmmApprox::Aghq { n_agq: 7 },
        None,
        None,
        None,
        None,
        &psi_agq,
    )?;
    let g_agq_fd = central_fd_grad(
        |p_try| {
            Ok(GlmmModel::eval_nll_and_grad_spec(
                x.as_ref(),
                &y_bin,
                &[term],
                GlmmFamily::Binomial,
                GlmmApprox::Aghq { n_agq: 7 },
                None,
                None,
                None,
                None,
                p_try,
            )?
            .0)
        },
        &psi_agq,
        1e-6,
    )?;
    let err_agq = max_rel_err(&g_agq, &g_agq_fd);
    assert!(
        err_agq <= 1e-8,
        "AGHQ(7) grad mismatch: max_rel_err={err_agq:.3e}, ana={g_agq:?}, fd={g_agq_fd:?}"
    );
    Ok(())
}

#[test]
fn glmm_analytic_grad_matches_central_fd_all_7_cov_structures_and_crossed_sparse() -> SoResult<()> {
    let mut rng = SoRng::seed(9002);
    let n_groups = 10usize;
    let q = 4usize;
    let per_g = 8usize;
    let n = n_groups * per_g;
    let groups: Vec<usize> = (0..n).map(|i| i / per_g).collect();
    let x = Mat::from_fn(n, 2, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.5 * rng.standard_normal()
        }
    });
    // One-hot / repeated-measures Z of width q = 4.
    let z = Mat::from_fn(n, q, |i, j| {
        if i % q == j {
            1.0
        } else {
            0.1 * rng.standard_normal()
        }
    });
    let y: Vec<f64> = (0..n).map(|i| ((i % 5) as f64) + 0.0).collect();

    let irregular_t = [0.0_f64, 0.7, 2.1, 4.5];
    let tiny_dt_t = [0.0_f64, 1e-8, 2e-8, 3e-8]; // Tests #133 #5 OU small alpha*dt guard!

    let cov_cases: Vec<(&str, RandomCovStructure, Option<&[f64]>, Vec<f64>)> = vec![
        (
            "Unstructured",
            RandomCovStructure::Unstructured,
            None,
            vec![
                0.5, 0.2, -0.4, 0.1, -0.3, -0.05, 0.12, -0.5, 0.08, -0.04, 0.07, -0.6,
            ],
        ),
        (
            "Diagonal",
            RandomCovStructure::Diagonal,
            None,
            vec![0.5, 0.2, -0.4, -0.3, -0.5, -0.6],
        ),
        (
            "CS_hom",
            RandomCovStructure::CompoundSymmetry {
                heterogeneous: false,
            },
            None,
            vec![0.5, 0.2, -0.4, 0.3],
        ),
        (
            "CS_het",
            RandomCovStructure::CompoundSymmetry {
                heterogeneous: true,
            },
            None,
            vec![0.5, 0.2, -0.4, -0.3, -0.5, -0.2, 0.3],
        ),
        (
            "Ar1",
            RandomCovStructure::Ar1,
            None,
            vec![0.5, 0.2, -0.4, 0.6],
        ),
        (
            "OU_irregular",
            RandomCovStructure::OrnsteinUhlenbeck,
            Some(&irregular_t),
            vec![0.5, 0.2, -0.4, -0.5],
        ),
        (
            "OU_tiny_alpha_dt",
            RandomCovStructure::OrnsteinUhlenbeck,
            Some(&tiny_dt_t),
            vec![0.5, 0.2, -0.4, -2.0],
        ),
        (
            "Toeplitz",
            RandomCovStructure::Toeplitz,
            None,
            vec![0.5, 0.2, -0.4, 0.45, -0.2, 0.15],
        ),
        (
            "ReducedRank(2)",
            RandomCovStructure::ReducedRank { rank: 2 },
            None,
            vec![0.5, 0.2, -0.3, 0.2, -0.1, 0.15, -0.5, 0.1, -0.2],
        ),
    ];

    for (label, cov_s, t_coords, psi) in cov_cases {
        let term = GlmmRandomTerm {
            z: z.as_ref(),
            groups: &groups,
            cov_structure: cov_s,
            time_coords: t_coords,
        };
        let (_, g_ana) = GlmmModel::eval_nll_and_grad_spec(
            x.as_ref(),
            &y,
            &[term],
            GlmmFamily::Poisson,
            GlmmApprox::Laplace,
            None,
            None,
            None,
            None,
            &psi,
        )?;
        let g_fd = central_fd_grad(
            |p_try| {
                Ok(GlmmModel::eval_nll_and_grad_spec(
                    x.as_ref(),
                    &y,
                    &[term],
                    GlmmFamily::Poisson,
                    GlmmApprox::Laplace,
                    None,
                    None,
                    None,
                    None,
                    p_try,
                )?
                .0)
            },
            &psi,
            5e-6,
        )?;
        let err = max_rel_err(&g_ana, &g_fd);
        assert!(
            err <= 1e-8,
            "Cov {label} grad mismatch: max_rel_err={err:.3e}, ana={g_ana:?}, fd={g_fd:?}"
        );
    }

    // Crossed 2-term sparse REs (SparseCholesky + Takahashi SparseSelInv) exact gradient vs central FD!
    let g1: Vec<usize> = (0..n).map(|i| i % 8).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i * 3 + i / 8) % 6).collect();
    let z1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[(i, 1)] });
    let z2 = Mat::from_fn(n, 1, |_, _| 1.0);
    let terms = [
        GlmmRandomTerm {
            z: z1.as_ref(),
            groups: &g1,
            cov_structure: RandomCovStructure::Unstructured,
            time_coords: None,
        },
        GlmmRandomTerm {
            z: z2.as_ref(),
            groups: &g2,
            cov_structure: RandomCovStructure::Unstructured,
            time_coords: None,
        },
    ];
    let psi_crossed = vec![0.5, 0.25, -0.4, 0.15, -0.6, -0.35, 0.3];
    let (_, g_cross) = GlmmModel::eval_nll_and_grad_spec(
        x.as_ref(),
        &y,
        &terms,
        GlmmFamily::NegBin2,
        GlmmApprox::Laplace,
        None,
        None,
        None,
        None,
        &psi_crossed,
    )?;
    let g_cross_fd = central_fd_grad(
        |p_try| {
            Ok(GlmmModel::eval_nll_and_grad_spec(
                x.as_ref(),
                &y,
                &terms,
                GlmmFamily::NegBin2,
                GlmmApprox::Laplace,
                None,
                None,
                None,
                None,
                p_try,
            )?
            .0)
        },
        &psi_crossed,
        5e-6,
    )?;
    let err_cross = max_rel_err(&g_cross, &g_cross_fd);
    assert!(
        err_cross <= 1e-8,
        "Crossed sparse RE grad mismatch: max_rel_err={err_cross:.3e}, ana={g_cross:?}, fd={g_cross_fd:?}"
    );

    Ok(())
}

// ============================================================================
// 2. End-to-End GLMM & Structured LMM Fitting + rePCA + AutoInfer 2.0
// ============================================================================

#[test]
fn glmm_and_lmm_end_to_end_structured_zinb2_repca_and_traits() -> SoResult<()> {
    let mut rng = SoRng::seed(9003);
    let n_groups = 24usize;
    let per_g = 12usize;
    let n = n_groups * per_g;
    let groups: Vec<usize> = (0..n).map(|i| i / per_g).collect();
    let x = Mat::from_fn(
        n,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );

    // Singular random-slope LMM (true slope variance = 0) -> rePCA must detect singularity!
    let z_rs = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[(i, 1)] });
    let b_int: Vec<f64> = (0..n_groups).map(|_| 1.1 * rng.standard_normal()).collect();
    let y_sing: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.8 * x[(i, 1)] + b_int[groups[i]] + 0.4 * rng.standard_normal())
        .collect();
    let lmm_cfg = LmmConfig::builder().with_reml(true).build()?;
    let lmm_fit = LmmModel::fit(x.as_ref(), &y_sing, z_rs.as_ref(), &groups, &lmm_cfg, None)?;
    let repca_lmm = lmm_fit.re_pca()?;
    assert!(
        repca_lmm.is_singular,
        "Expected singular LMM rePCA when true slope variance == 0, got {repca_lmm:?}"
    );
    assert_eq!(repca_lmm.effective_rank, 1);

    // Structured LMM with AR(1) and ReducedRank(1) on q = 3.
    let z3 = Mat::from_fn(n, 3, |i, j| if i % 3 == j { 1.0 } else { 0.0 });
    let lmm_ar1_spec = LmmSpec::builder()
        .with_reml(true)
        .with_cov_structure(RandomCovStructure::Ar1)
        .build()?;
    let lmm_ar1 = LmmModel::fit_structured(
        x.as_ref(),
        &y_sing,
        z3.as_ref(),
        &groups,
        &lmm_ar1_spec,
        None,
    )?;
    assert_eq!(lmm_ar1.random_cov.nrows(), 3);
    assert!(lmm_ar1.log_likelihood.is_finite());

    // Predictable, PostEstimable, to_estimate_vec on LmmFit.
    let pred_lmm = Predictable::predict(&lmm_fit, &x.as_ref())?;
    assert_eq!(pred_lmm.len(), n);
    assert_eq!(lmm_fit.param_values().len(), 2);
    let ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&ids, None)?;
    let est_vec = lmm_fit.to_estimate_vec(&sample)?;
    assert_eq!(est_vec.len(), 2);

    // GLMM NegBin2 with ZI & AR1 random effects.
    let q_ar = 3usize;
    let mut b_ar = vec![vec![0.0_f64; q_ar]; n_groups];
    for g in 0..n_groups {
        b_ar[g][0] = 0.5 * rng.standard_normal();
        for t in 1..q_ar {
            b_ar[g][t] = 0.7 * b_ar[g][t - 1] + 0.35 * rng.standard_normal();
        }
    }
    let y_zinb: Vec<f64> = (0..n)
        .map(|i| {
            if rng.next_f64() < 0.25 {
                0.0
            } else {
                let t = i % q_ar;
                let mu = (1.2 + 0.5 * x[(i, 1)] + b_ar[groups[i]][t])
                    .clamp(-2.0, 3.0)
                    .exp();
                let u = rng.next_f64_open01();
                ((-mu * u.ln()).floor()).min(30.0)
            }
        })
        .collect();
    let zi_x = Mat::from_fn(n, 1, |_, _| 1.0);
    let glmm_spec = GlmmSpec::builder()
        .with_family(GlmmFamily::NegBin2)
        .with_approx(GlmmApprox::Laplace)
        .build()?;
    let ar_term = GlmmRandomTerm {
        z: z3.as_ref(),
        groups: &groups,
        cov_structure: RandomCovStructure::Ar1,
        time_coords: None,
    };
    let glmm_fit = GlmmModel::fit_spec(
        x.as_ref(),
        &y_zinb,
        &[ar_term],
        None,
        None,
        Some(zi_x.as_ref()),
        None,
        &glmm_spec,
    )?;
    assert!(glmm_fit.log_likelihood.is_finite());
    assert!(glmm_fit.zi_beta.is_some());
    assert!(glmm_fit.disp_beta.is_some());
    let repca_glmm = glmm_fit.re_pca()?;
    assert_eq!(repca_glmm.singular_values.len(), q_ar);
    let pred_glmm = Predictable::predict(&glmm_fit, &x.as_ref())?;
    assert_eq!(pred_glmm.len(), n);
    let glmm_est_vec = glmm_fit.to_estimate_vec(&sample)?;
    assert_eq!(glmm_est_vec.len(), 2);
    assert!(!glmm_fit.summary().to_markdown().is_empty());

    // ReducedRank GLMM rePCA MUST report is_singular == true and effective_rank <= rank!
    let rr_term = GlmmRandomTerm {
        z: z3.as_ref(),
        groups: &groups,
        cov_structure: RandomCovStructure::ReducedRank { rank: 1 },
        time_coords: None,
    };
    let rr_fit = GlmmModel::fit_spec(
        x.as_ref(),
        &y_zinb,
        &[rr_term],
        None,
        None,
        None,
        None,
        &GlmmSpec::builder()
            .with_family(GlmmFamily::Poisson)
            .build()?,
    )?;
    let repca_rr = rr_fit.re_pca()?;
    assert!(repca_rr.is_singular);
    assert!(repca_rr.effective_rank <= 1);
    assert_eq!(repca_rr.singular_values[1], 0.0);
    assert_eq!(repca_rr.singular_values[2], 0.0);

    // ConfigBuilder check for GlmmConfig.
    let g_cfg = GlmmConfig::builder().with_alpha(0.1).build()?;
    assert!((g_cfg.alpha - 0.1).abs() < 1e-15);
    Ok(())
}

// ============================================================================
// 3. GAM (`tp`, `cc`, `te`, `ti`, `ad`, REML/ML outer gradient, Wood 2013 tests)
//    & BAM (`discrete = false` exact parity + `discrete = true` binning)
// ============================================================================

#[test]
fn gam_reml_ml_outer_gradients_match_central_fd_and_tprs_scale_invariance() -> SoResult<()> {
    let mut rng = SoRng::seed(9004);
    let n = 120usize;
    let x_smooth = Mat::from_fn(n, 2, |_, _| rng.next_f64() * 2.0 - 1.0);
    let y_gauss: Vec<f64> = (0..n)
        .map(|i| {
            let x0 = x_smooth[(i, 0)];
            let x1 = x_smooth[(i, 1)];
            1.2 + (2.0 * x0).sin() + 0.6 * x0 * x1 + 0.3 * rng.standard_normal()
        })
        .collect();
    let y_pois: Vec<f64> = (0..n)
        .map(|i| {
            let x0 = x_smooth[(i, 0)];
            let x1 = x_smooth[(i, 1)];
            let mu = (0.8 + 0.5 * (2.0 * x0).sin() + 0.3 * x1).exp();
            mu.round().max(0.0)
        })
        .collect();

    // Multi-penalty overlapping `te` + `ad` smooths exercise Wood (2011) Appendix B off-diagonal congruence (#133 #2)!
    let te_basis = SmoothBasis::tensor_product(vec![
        SmoothBasis::p_spline(6, 3, 2),
        SmoothBasis::p_spline(6, 3, 2),
    ]);
    let ad_basis = SmoothBasis::adaptive(10, 4);
    let terms = vec![
        SmoothTerm::new("te(x0,x1)", te_basis, vec![0, 1]),
        SmoothTerm::new("ad(x0)", ad_basis, vec![0]),
    ];
    let rho = vec![1.5, -0.5, 0.8, 2.2, -1.0, 0.3];

    for method in [GamSmoothingMethod::Reml, GamSmoothingMethod::Ml] {
        let spec = GamSpec::builder().with_method(method).build()?;
        let (_, g_ana) = GamModel::eval_outer_criterion_and_grad(
            None,
            Some(x_smooth.as_ref()),
            &terms,
            &y_gauss,
            GlmFamily::Gaussian,
            None,
            None,
            &spec,
            &rho,
        )?;
        let g_fd = central_fd_grad(
            |r| {
                Ok(GamModel::eval_outer_criterion_and_grad(
                    None,
                    Some(x_smooth.as_ref()),
                    &terms,
                    &y_gauss,
                    GlmFamily::Gaussian,
                    None,
                    None,
                    &spec,
                    r,
                )?
                .0)
            },
            &rho,
            1e-5,
        )?;
        let err = max_rel_err(&g_ana, &g_fd);
        assert!(
            err <= 1e-7,
            "Gaussian {method:?} outer grad mismatch: err={err:.3e}, ana={g_ana:?}, fd={g_fd:?}"
        );
    }

    // Non-Gaussian Poisson REML & ML (verifies #133 #4 full-p ML adjoint!)
    let terms_tp = vec![SmoothTerm::new(
        "tp(x0)",
        SmoothBasis::thin_plate(8),
        vec![0],
    )];
    let rho_1 = vec![1.2];
    for method in [GamSmoothingMethod::Reml, GamSmoothingMethod::Ml] {
        let spec = GamSpec::builder().with_method(method).build()?;
        let (_, g_ana) = GamModel::eval_outer_criterion_and_grad(
            None,
            Some(x_smooth.as_ref()),
            &terms_tp,
            &y_pois,
            GlmFamily::Poisson,
            None,
            None,
            &spec,
            &rho_1,
        )?;
        let g_fd = central_fd_grad(
            |r| {
                Ok(GamModel::eval_outer_criterion_and_grad(
                    None,
                    Some(x_smooth.as_ref()),
                    &terms_tp,
                    &y_pois,
                    GlmFamily::Poisson,
                    None,
                    None,
                    &spec,
                    r,
                )?
                .0)
            },
            &rho_1,
            1e-5,
        )?;
        let err = max_rel_err(&g_ana, &g_fd);
        assert!(
            err <= 1e-6,
            "Poisson {method:?} outer grad mismatch: err={err:.3e}, ana={g_ana:?}, fd={g_fd:?}"
        );
    }

    // Catch #133 #3: tiny-scale TPRS covariates x ~ 1e-5 must NOT trigger SingularMatrix!
    let x_tiny = Mat::from_fn(n, 2, |i, j| x_smooth[(i, j)] * 1e-5);
    let tp2d = vec![SmoothTerm::new(
        "tp(x0,x1)",
        SmoothBasis::thin_plate(15),
        vec![0, 1],
    )];
    let fit_tiny = GamModel::fit_spec(
        None,
        Some(x_tiny.as_ref()),
        &tp2d,
        &y_gauss,
        GlmFamily::Gaussian,
        None,
        None,
        &GamSpec::default(),
    )?;
    assert!(fit_tiny.converged && fit_tiny.edf_total > 2.0);
    Ok(())
}

#[test]
fn gam_all_bases_wood_tests_formula_sugar_and_bam_exact_parity() -> SoResult<()> {
    let mut rng = SoRng::seed(9005);
    let n = 240usize;
    let x_smooth = Mat::from_fn(n, 3, |i, j| match j {
        0 => (i as f64) / ((n - 1) as f64) * 2.0 * PI, // periodic covariate for `cc`
        1 => rng.next_f64() * 2.0 - 1.0,
        _ => rng.next_f64() * 2.0 - 1.0, // pure noise covariate
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let angle = x_smooth[(i, 0)];
            let u = x_smooth[(i, 1)];
            2.0 + 1.5 * angle.sin() + 1.2 * (u * u - 0.33) + 0.25 * rng.standard_normal()
        })
        .collect();

    // Parse additive GAM formula sugar.
    let parsed = parse_gam_formula(
        "y ~ z1 + tp(x1, k=10) + cc(angle, k=8) + ti(x1, x2, k=5) + ad(x1, k=12, m=4)",
    )?;
    assert_eq!(parsed.response, "y");
    assert_eq!(parsed.parametric_vars, vec!["z1"]);
    assert_eq!(parsed.smooths.len(), 4);

    let terms = vec![
        SmoothTerm::new("cc(angle)", SmoothBasis::cyclic_cubic(10), vec![0]),
        SmoothTerm::new("tp(u)", SmoothBasis::thin_plate(10), vec![1]),
        SmoothTerm::new("tp(noise)", SmoothBasis::thin_plate(8), vec![2]),
        SmoothTerm::new(
            "ti(angle,u)",
            SmoothBasis::tensor_interaction(vec![
                SmoothBasis::cyclic_cubic(6),
                SmoothBasis::p_spline(6, 3, 2),
            ]),
            vec![0, 1],
        ),
    ];

    let spec = GamSpec::builder()
        .with_method(GamSmoothingMethod::Reml)
        .build()?;
    let gam = GamModel::fit_spec(
        None,
        Some(x_smooth.as_ref()),
        &terms,
        &y,
        GlmFamily::Gaussian,
        None,
        None,
        &spec,
    )?;
    assert!(gam.converged);
    assert_eq!(gam.smooth_tests.len(), 4);
    // Signal smooths (cc(angle) and tp(u)) must be highly significant; noise smooth high p-value.
    assert!(
        gam.smooth_tests[0].p_value < 1e-6,
        "cc(angle) should be highly significant: {:?}",
        gam.smooth_tests[0]
    );
    assert!(
        gam.smooth_tests[1].p_value < 1e-6,
        "tp(u) should be highly significant: {:?}",
        gam.smooth_tests[1]
    );
    assert!(
        gam.smooth_tests[2].p_value > 0.05,
        "tp(noise) should not reject H0: {:?}",
        gam.smooth_tests[2]
    );

    // Cyclic cubic boundary continuity: predict_terms at 0 and 2*pi must match identically!
    let x_bdry = Mat::from_fn(2, 3, |i, j| if j == 0 && i == 1 { 2.0 * PI } else { 0.0 });
    let term_preds = gam.predict_terms(x_bdry.as_ref())?;
    assert!(
        (term_preds[0].fit[0] - term_preds[0].fit[1]).abs() < 1e-12,
        "CyclicCubic boundary mismatch: {} vs {}",
        term_preds[0].fit[0],
        term_preds[0].fit[1]
    );
    assert!(
        term_preds[0]
            .std_errors
            .iter()
            .all(|&s| s.is_finite() && s >= 0.0)
    );

    // BAM (discrete = false) chunked triangular QR MUST match dense GamModel to <= 1e-10!
    let bam_qr_cfg = BamConfig::builder()
        .with_method(GamSmoothingMethod::Reml)
        .with_chunk_size(64)
        .with_discrete(false)
        .build()?;
    let bam_qr = BamModel::fit_spec(
        None,
        Some(x_smooth.as_ref()),
        &terms,
        &y,
        GlmFamily::Gaussian,
        None,
        None,
        &bam_qr_cfg,
    )?;
    let max_fit_diff = gam
        .fitted
        .iter()
        .zip(bam_qr.gam.fitted.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_fit_diff <= 1e-10,
        "BAM chunked QR vs dense GAM fitted diff = {max_fit_diff:.3e}"
    );

    // BAM (discrete = true) with B_max >= n (exact unique bins) MUST also match dense GAM!
    let bam_disc_cfg = BamConfig::builder()
        .with_method(GamSmoothingMethod::Reml)
        .with_discrete(true)
        .with_n_discrete_bins(500)
        .with_tensor_marginal_bins(50)
        .build()?;
    let bam_disc = BamModel::fit_spec(
        None,
        Some(x_smooth.as_ref()),
        &terms[..2],
        &y,
        GlmFamily::Gaussian,
        None,
        None,
        &bam_disc_cfg,
    )?;
    let gam_sub = GamModel::fit_spec(
        None,
        Some(x_smooth.as_ref()),
        &terms[..2],
        &y,
        GlmFamily::Gaussian,
        None,
        None,
        &spec,
    )?;
    let disc_diff = gam_sub
        .fitted
        .iter()
        .zip(bam_disc.gam.fitted.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        disc_diff <= 1e-9,
        "BAM discrete (exact unique bins) vs dense GAM diff = {disc_diff:.3e}"
    );

    // Predictable, PostEstimable, to_estimate_vec, summary on both GamFit and BamFit.
    let ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&ids, None)?;
    let _ = gam.to_estimate_vec(&sample)?;
    let _ = bam_qr.to_estimate_vec(&sample)?;
    assert_eq!(Predictable::predict(&gam, &x_smooth.as_ref())?.len(), n);
    assert_eq!(Predictable::predict(&bam_qr, &x_smooth.as_ref())?.len(), n);
    assert!(!gam.summary().to_markdown().is_empty());
    assert!(!bam_disc.summary().to_markdown().is_empty());
    assert!(GamConfig::builder().with_n_basis(12).build()?.n_basis == 12);

    // Non-Gaussian Gamma GAM with log link via REML.
    let y_gam: Vec<f64> = (0..n)
        .map(|i| (0.5 + 0.4 * x_smooth[(i, 0)].sin()).exp() * (0.8 + 0.4 * rng.next_f64()))
        .collect();
    let gam_gamma = GamModel::fit_spec(
        None,
        Some(x_smooth.as_ref()),
        &[SmoothTerm::new(
            "cc(angle)",
            SmoothBasis::cyclic_cubic(8),
            vec![0],
        )],
        &y_gam,
        GlmFamily::Gamma,
        None,
        None,
        &GamSpec::builder()
            .with_link(GlmLink::Log)
            .with_method(GamSmoothingMethod::Reml)
            .build()?,
    )?;
    assert!(gam_gamma.converged && gam_gamma.scale.is_finite() && gam_gamma.scale > 0.0);
    Ok(())
}

#[test]
fn gam_and_bam_discrete_randomized_tprs_large_knots_and_extrapolation() -> SoResult<()> {
    let mut rng = SoRng::seed(9006);
    let n = 600usize;
    let x_smooth = Mat::from_fn(n, 2, |_, _| rng.next_f64() * 2.0 - 1.0);
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let x0 = x_smooth[(i, 0)];
            let x1 = x_smooth[(i, 1)];
            1.5 + (2.5 * x0).sin() + 0.8 * (x1 * x1 - 0.33) + 0.2 * rng.standard_normal()
        })
        .collect();

    // 1D TPRS with n_k = 600 > 4 * k (randomized subspace eig + prefix-sum evaluator).
    let terms_1d = vec![
        SmoothTerm::new("tp(x0)", SmoothBasis::thin_plate(10), vec![0]),
        SmoothTerm::new("tp(x1)", SmoothBasis::thin_plate(10), vec![1]),
    ];
    let spec = GamSpec::builder()
        .with_method(GamSmoothingMethod::Reml)
        .build()?;
    let gam_1d = GamModel::fit_spec(
        None,
        Some(x_smooth.as_ref()),
        &terms_1d,
        &y,
        GlmFamily::Gaussian,
        None,
        None,
        &spec,
    )?;
    assert!(gam_1d.converged);
    assert!(gam_1d.smooth_tests[0].p_value < 1e-10);
    assert!(gam_1d.smooth_tests[1].p_value < 1e-10);

    // BAM discrete with B_max = 150 < n (exercises binning + direct O(N * p_t) cross-products).
    let bam_disc_cfg = BamConfig::builder()
        .with_method(GamSmoothingMethod::Reml)
        .with_discrete(true)
        .with_n_discrete_bins(150)
        .build()?;
    let bam_disc = BamModel::fit_spec(
        None,
        Some(x_smooth.as_ref()),
        &terms_1d,
        &y,
        GlmFamily::Gaussian,
        None,
        None,
        &bam_disc_cfg,
    )?;
    assert!(bam_disc.gam.converged);
    let rms_diff = (gam_1d
        .fitted
        .iter()
        .zip(bam_disc.gam.fitted.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    assert!(
        rms_diff < 1e-2,
        "BAM discrete (B=150) vs dense GAM RMS diff too large: {rms_diff:.3e}"
    );

    // Exact predict(X_train) == fitted contract on BAM discrete (#239).
    let pred_train = Predictable::predict(&bam_disc, &x_smooth.as_ref())?;
    let max_pred_diff = pred_train
        .iter()
        .zip(bam_disc.gam.fitted.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_pred_diff <= 1e-12,
        "BAM discrete predict(X_train) vs fitted diff = {max_pred_diff:.3e}"
    );

    // Far extrapolation (|z| > 8) on 1D TPRS must remain finite and well-behaved.
    let x_far = Mat::from_fn(4, 2, |i, _| match i {
        0 => -20.0,
        1 => -10.0,
        2 => 10.0,
        _ => 20.0,
    });
    let pred_far = Predictable::predict(&gam_1d, &x_far.as_ref())?;
    assert!(pred_far.iter().all(|v| v.is_finite()));

    // 2D TPRS with n_k = 600 > 4 * k (randomized subspace eig + cache-tiled BLAS-3 evaluator).
    let terms_2d = vec![SmoothTerm::new(
        "tp(x0,x1)",
        SmoothBasis::thin_plate(18),
        vec![0, 1],
    )];
    let gam_2d = GamModel::fit_spec(
        None,
        Some(x_smooth.as_ref()),
        &terms_2d,
        &y,
        GlmFamily::Gaussian,
        None,
        None,
        &spec,
    )?;
    assert!(gam_2d.converged && gam_2d.edf_total > 4.0);
    assert!(gam_2d.smooth_tests[0].p_value < 1e-10);
    Ok(())
}
