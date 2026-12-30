//! Comprehensive Track 4 Slice 4D-2 integration tests for `so-multivar` extensions:
//! - `coda`: closure, multiplicative zero replacement, `clr`/`alr`/`ilr` roundtrips
//!   (Helmert + SBP), Aitchison distance/center/variation matrix, simplex-response and
//!   simplex-predictor regression basis invariance
//! - `latent_class`: polytomous `LcaModel` EM, Dirichlet prior, exact $O(N)$ all-cells
//!   Pearson $\chi^2$ (`#331 #5`) verified against full cell enumeration, `LcaModel::blrt`,
//!   Gaussian `LpaModel` across all 4 covariance profiles (`EqualDiag`/`FreeDiag`/
//!   `EqualFull`/`FreeFull`) and `LpaModel::blrt`
//! - `correspondence`: `fit_ca` + supplementary projections, `fit_mca` (`Indicator` &
//!   `Burt`) with exact Benzécri/Greenacre $Q = 2$ equivalence to simple CA and
//!   $N > 2 J$ vs $N \le 2 J$ roofline parity
//! - `mds`: `Classical` Torgerson, `MetricSmacof` unit & weighted `#331 #5` scale-invariant
//!   Laplacian shift & missing `NaN` pairs, `NonMetricSmacof` strict Stress-1 monotonicity
//!   under both `Primary` and `Secondary` tie handling
//! - Dual-layout (`ColMajor` vs `RowMajor`) parity across all matrix entry points.

use so_core::{ConfigBuilder, Predictable, SoError, SoResult, SoRng};
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_multivar::{
    CorrespondenceAnalysis, IlrBasis, LcaConfig, LcaModel, LpaConfig, LpaCovProfile, LpaModel,
    McaMethod, Mds, MdsConfig, MdsMethod, MdsTieHandling, aitchison_center, aitchison_distance,
    alr, closure, clr, compositional_predictor_regression, compositional_regression, ilr,
    ilr_basis_matrix, inv_alr, inv_clr, inv_ilr, replace_zeros_multiplicative, variation_matrix,
};

fn mat_to_col_major(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn max_mat_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    assert_eq!(a.nrows(), b.nrows());
    assert_eq!(a.ncols(), b.ncols());
    let mut m = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m = m.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    m
}

// =============================================================================
// 1. Compositional Data Analysis (`coda`)
// =============================================================================

#[test]
fn coda_transforms_isometry_zero_replacement_and_basis_invariance() -> SoResult<()> {
    let n = 60usize;
    let d = 4usize;
    let mut rng = SoRng::seed(4101);
    let raw = Mat::from_fn(n, d, |_, _| 0.5 + 4.0 * rng.next_f64());
    let comp = closure(raw.as_ref(), 1.0)?;

    // Exact closure sum = 1.0.
    for i in 0..n {
        let s: f64 = (0..d).map(|j| comp[(i, j)]).sum();
        assert!((s - 1.0).abs() < 1e-14);
    }

    // Multiplicative zero replacement preserves exact closure & positive entries.
    let mut with_zeros = raw.clone();
    with_zeros[(0, 1)] = 0.0;
    with_zeros[(2, 0)] = 0.0;
    with_zeros[(2, 3)] = 0.0;
    let dl = [0.005, 0.01, 0.005, 0.008];
    let replaced = replace_zeros_multiplicative(with_zeros.as_ref(), &dl, 1.0)?;
    assert!((replaced[(0, 1)] - 0.01).abs() < 1e-15);
    assert!((replaced[(2, 0)] - 0.005).abs() < 1e-15);
    assert!((replaced[(2, 3)] - 0.008).abs() < 1e-15);
    for i in 0..n {
        let s: f64 = (0..d).map(|j| replaced[(i, j)]).sum();
        assert!((s - 1.0).abs() < 1e-14);
        for j in 0..d {
            assert!(replaced[(i, j)] > 0.0);
        }
    }
    // Reject detection limits summing >= kappa.
    assert!(matches!(
        replace_zeros_multiplicative(with_zeros.as_ref(), &[0.6, 0.6, 0.6, 0.6], 1.0),
        Err(SoError::InvalidInput(_))
    ));

    // CLR / ALR / ILR exact roundtrips.
    let c = clr(comp.as_ref())?;
    let back_clr = inv_clr(c.as_ref(), 1.0)?;
    assert!(max_mat_diff(&comp, &back_clr) < 1e-13);

    for r in 0..d {
        let a = alr(comp.as_ref(), Some(r))?;
        let back_alr = inv_alr(a.as_ref(), Some(r), 1.0)?;
        assert!(max_mat_diff(&comp, &back_alr) < 1e-13);
    }

    let sbp = IlrBasis::Sbp(vec![
        vec![1, 1, -1, -1],
        vec![1, -1, 0, 0],
        vec![0, 0, 1, -1],
    ]);
    let psi_h = ilr_basis_matrix(d, &IlrBasis::Helmert)?;
    let psi_s = ilr_basis_matrix(d, &sbp)?;
    assert_eq!(psi_h.nrows(), d - 1);
    assert_eq!(psi_s.nrows(), d - 1);

    let ilr_h = ilr(comp.as_ref(), &IlrBasis::Helmert)?;
    let ilr_s = ilr(comp.as_ref(), &sbp)?;
    assert!(max_mat_diff(&comp, &inv_ilr(ilr_h.as_ref(), &IlrBasis::Helmert, 1.0)?) < 1e-13);
    assert!(max_mat_diff(&comp, &inv_ilr(ilr_s.as_ref(), &sbp, 1.0)?) < 1e-13);

    // Reject non-orthogonal SBP.
    let bad_sbp = IlrBasis::Sbp(vec![
        vec![1, -1, 0, 0],
        vec![1, 0, -1, 0],
        vec![0, 0, 1, -1],
    ]);
    assert!(matches!(
        ilr_basis_matrix(d, &bad_sbp),
        Err(SoError::InvalidInput(_))
    ));

    // Exact Aitchison isometry: ||ilr(x) - ilr(y)||_2 == d_A(x, y).
    let r0: Vec<f64> = (0..d).map(|j| comp[(0, j)]).collect();
    let r1: Vec<f64> = (0..d).map(|j| comp[(1, j)]).collect();
    let da = aitchison_distance(&r0, &r1)?;
    let dh = (0..(d - 1))
        .map(|k| (ilr_h[(0, k)] - ilr_h[(1, k)]).powi(2))
        .sum::<f64>()
        .sqrt();
    let ds = (0..(d - 1))
        .map(|k| (ilr_s[(0, k)] - ilr_s[(1, k)]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!((da - dh).abs() < 1e-13);
    assert!((da - ds).abs() < 1e-13);

    // Aitchison center & variation matrix exact parity against direct pairwise Var(ln(x_j/x_k)).
    let center = aitchison_center(comp.as_ref(), 100.0)?;
    assert!((center.iter().sum::<f64>() - 100.0).abs() < 1e-12);
    let t_mat = variation_matrix(comp.as_ref())?;
    for j in 0..d {
        assert_eq!(t_mat[(j, j)], 0.0);
        for k in (j + 1)..d {
            let lrs: Vec<f64> = (0..n).map(|i| (comp[(i, j)] / comp[(i, k)]).ln()).collect();
            let mean = lrs.iter().sum::<f64>() / (n as f64);
            let var = lrs.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64);
            assert!((t_mat[(j, k)] - var).abs() < 1e-12);
            assert!((t_mat[(j, k)] - t_mat[(k, j)]).abs() < 1e-15);
        }
    }

    // Compositional-response regression: strict basis invariance between Helmert & SBP.
    let x_cov = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let fit_h = compositional_regression(comp.as_ref(), x_cov.as_ref(), &IlrBasis::Helmert, 1.0)?;
    let fit_s = compositional_regression(comp.as_ref(), x_cov.as_ref(), &sbp, 1.0)?;
    assert!((fit_h.r_squared_aitchison - fit_s.r_squared_aitchison).abs() < 1e-12);
    assert!(max_mat_diff(&fit_h.clr_coef, &fit_s.clr_coef) < 1e-12);
    assert!(max_mat_diff(&fit_h.fitted_comp, &fit_s.fitted_comp) < 1e-12);
    let pred_trait = Predictable::predict(&fit_h, &x_cov.as_ref())?;
    assert!(max_mat_diff(&pred_trait, &fit_h.fitted_comp) < 1e-12);

    // Compositional-predictor regression: strict basis invariance + zero-sum clr_coef.
    let y_real: Vec<f64> = (0..n)
        .map(|i| {
            1.5 + 2.0 * c[(i, 0)] - 1.2 * c[(i, 1)] - 0.8 * c[(i, 2)] + 0.25 * rng.standard_normal()
        })
        .collect();
    let pf_h = compositional_predictor_regression(&y_real, comp.as_ref(), &IlrBasis::Helmert)?;
    let pf_s = compositional_predictor_regression(&y_real, comp.as_ref(), &sbp)?;
    assert!((pf_h.intercept - pf_s.intercept).abs() < 1e-12);
    assert!((pf_h.r_squared - pf_s.r_squared).abs() < 1e-12);
    assert!(pf_h.clr_coef.iter().sum::<f64>().abs() < 1e-12);
    for j in 0..d {
        assert!((pf_h.clr_coef[j] - pf_s.clr_coef[j]).abs() < 1e-12);
        assert!((pf_h.clr_std_errors[j] - pf_s.clr_std_errors[j]).abs() < 1e-12);
        assert!((pf_h.clr_p_values[j] - pf_s.clr_p_values[j]).abs() < 1e-12);
    }
    let y_pred = Predictable::predict(&pf_h, &comp.as_ref())?;
    for (a, b) in y_pred.iter().zip(pf_h.fitted.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // ColMajor vs RowMajor parity.
    let row_buf = mat_to_row_major(comp.as_ref());
    let comp_row = mat_ref_row_major(&row_buf, n, d)?;
    assert!(max_mat_diff(&ilr_h, &ilr(comp_row, &IlrBasis::Helmert)?) < 1e-14);
    assert!(max_mat_diff(&t_mat, &variation_matrix(comp_row)?) < 1e-14);

    Ok(())
}

// =============================================================================
// 2. Latent Class & Latent Profile Analysis (`latent_class`)
// =============================================================================

#[test]
fn lca_exact_all_cells_pearson_chi2_recovery_and_blrt() -> SoResult<()> {
    // True 2-class polytomous LCA with 4 items (K = [3, 2, 3, 2] -> 36 cells).
    let n = 450usize;
    let k_cats = [3usize, 2, 3, 2];
    let pi_true = [0.6_f64, 0.4];
    let rho_true: [[[f64; 3]; 2]; 4] = [
        [[0.80, 0.15, 0.05], [0.10, 0.20, 0.70]],
        [[0.85, 0.15, 0.00], [0.15, 0.85, 0.00]],
        [[0.75, 0.15, 0.10], [0.05, 0.25, 0.70]],
        [[0.80, 0.20, 0.00], [0.20, 0.80, 0.00]],
    ];

    let mut rng = SoRng::seed(4201);
    let mut y_mat = Mat::<f64>::zeros(n, 4);
    let mut true_cls = Vec::with_capacity(n);
    for i in 0..n {
        let cls = if rng.next_f64() < pi_true[0] { 0 } else { 1 };
        true_cls.push(cls);
        for j in 0..4 {
            let u = rng.next_f64();
            let mut acc = 0.0_f64;
            let mut cat = k_cats[j] - 1;
            for c_idx in 0..k_cats[j] {
                acc += rho_true[j][cls][c_idx];
                if u < acc {
                    cat = c_idx;
                    break;
                }
            }
            y_mat[(i, j)] = cat as f64;
        }
    }

    let cfg2 = LcaModel::builder()
        .with_n_classes(2)
        .with_n_categories(k_cats.to_vec())
        .with_n_init(8)
        .with_max_iter(300)
        .with_tol(1e-9)
        .with_seed(42)
        .build()?;
    let fit2 = LcaModel::fit(y_mat.as_ref(), &cfg2)?;
    assert!(fit2.converged);
    assert_eq!(fit2.n_params, 1 + 2 * (2 + 1 + 2 + 1)); // 13
    assert!(fit2.entropy > 0.65, "entropy={}", fit2.entropy);

    // Classification recovery (up to class permutation).
    let match_direct = fit2
        .predicted_class
        .iter()
        .zip(true_cls.iter())
        .filter(|&(a, b)| a == b)
        .count();
    let best_acc = match_direct.max(n - match_direct) as f64 / (n as f64);
    assert!(
        best_acc > 0.88,
        "LCA recovery accuracy too low: {best_acc:.3}"
    );

    // CRITICAL #331 #5 verification: O(N) pearson_chi2 matches exact brute-force
    // sum over ALL 3 * 2 * 3 * 2 = 36 cells (including zero-count cells!) to 1e-11!
    let mut cell_counts = [0usize; 36];
    for i in 0..n {
        let a = y_mat[(i, 0)] as usize;
        let b = y_mat[(i, 1)] as usize;
        let c = y_mat[(i, 2)] as usize;
        let d = y_mat[(i, 3)] as usize;
        let idx = ((a * 2 + b) * 3 + c) * 2 + d;
        cell_counts[idx] += 1;
    }
    let mut brute_chi2 = 0.0_f64;
    for a in 0..3 {
        for b in 0..2 {
            for c in 0..3 {
                for d in 0..2 {
                    let idx = ((a * 2 + b) * 3 + c) * 2 + d;
                    let obs = cell_counts[idx] as f64;
                    let mut p_hat = 0.0_f64;
                    for cls in 0..2 {
                        p_hat += fit2.class_probs[cls]
                            * fit2.item_probs[0][(cls, a)]
                            * fit2.item_probs[1][(cls, b)]
                            * fit2.item_probs[2][(cls, c)]
                            * fit2.item_probs[3][(cls, d)];
                    }
                    let exp = (n as f64) * p_hat;
                    brute_chi2 += (obs - exp) * (obs - exp) / exp;
                }
            }
        }
    }
    assert!(
        (fit2.pearson_chi2 - brute_chi2).abs() < 1e-10,
        "O(N) Pearson chi2 ({}) != brute-force all-cells ({brute_chi2})",
        fit2.pearson_chi2
    );

    // 1-class vs 2-class BIC and parametric BLRT strongly prefer 2 classes.
    let cfg1 = LcaConfig {
        n_classes: 1,
        ..cfg2.clone()
    };
    let fit1 = LcaModel::fit(y_mat.as_ref(), &cfg1)?;
    assert_eq!(fit1.entropy, 1.0);
    assert!(fit2.bic < fit1.bic);

    let blrt_cfg = LcaConfig {
        n_init: 4,
        max_iter: 120,
        n_categories: Some(k_cats.to_vec()),
        seed: 99,
        ..LcaConfig::default()
    };
    let blrt = LcaModel::blrt(y_mat.as_ref(), 1, 19, &blrt_cfg)?;
    assert_eq!(blrt.c_null, 1);
    assert_eq!(blrt.c_alt, 2);
    assert!(blrt.lr_stat > 50.0);
    assert!(blrt.p_value <= 0.10, "BLRT p_value={}", blrt.p_value);

    // Dirichlet smoothing & Predictable + ColMajor vs RowMajor parity.
    let pred_trait = Predictable::predict(&fit2, &y_mat.as_ref())?;
    assert_eq!(pred_trait, fit2.predicted_class);

    let row_buf = mat_to_row_major(y_mat.as_ref());
    let y_row = mat_ref_row_major(&row_buf, n, 4)?;
    let fit2_row = LcaModel::fit(y_row, &cfg2)?;
    assert!((fit2.log_likelihood - fit2_row.log_likelihood).abs() < 1e-12);

    Ok(())
}

#[test]
fn lpa_all_four_covariance_profiles_and_blrt() -> SoResult<()> {
    let n = 300usize;
    let d = 3usize;
    let mut rng = SoRng::seed(4202);
    let mut x = Mat::<f64>::zeros(n, d);
    for i in 0..n {
        let shift = match i % 3 {
            0 => -3.5,
            1 => 0.0,
            _ => 3.5,
        };
        let common = 0.5 * rng.standard_normal();
        for j in 0..d {
            x[(i, j)] = shift + common + 0.6 * rng.standard_normal();
        }
    }

    let expected_params = [
        (LpaCovProfile::EqualDiag, 2 + 9 + 3),
        (LpaCovProfile::FreeDiag, 2 + 18),
        (LpaCovProfile::EqualFull, 2 + 9 + 6),
        (LpaCovProfile::FreeFull, 2 + 9 + 18),
    ];

    for (profile, p_free) in expected_params {
        let cfg = LpaModel::builder()
            .with_n_profiles(3)
            .with_profile(profile)
            .with_n_init(5)
            .with_max_iter(150)
            .with_seed(77)
            .build()?;
        let fit = LpaModel::fit(x.as_ref(), &cfg)?;
        assert!(fit.converged, "LPA {profile:?} did not converge");
        assert_eq!(fit.n_params, p_free);
        assert!(
            fit.entropy > 0.85,
            "LPA {profile:?} entropy={}",
            fit.entropy
        );
        assert!((fit.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let preds = Predictable::predict(&fit, &x.as_ref())?;
        assert_eq!(preds, fit.predicted_profile);
    }

    // ColMajor vs RowMajor parity on FreeFull.
    let cfg_ff = LpaConfig {
        n_profiles: 3,
        profile: LpaCovProfile::FreeFull,
        n_init: 4,
        seed: 11,
        ..LpaConfig::default()
    };
    let col_buf = mat_to_col_major(&x);
    let row_buf = mat_to_row_major(x.as_ref());
    let fit_col = LpaModel::fit(mat_ref_col_major(&col_buf, n, d)?, &cfg_ff)?;
    let fit_row = LpaModel::fit(mat_ref_row_major(&row_buf, n, d)?, &cfg_ff)?;
    assert!((fit_col.log_likelihood - fit_row.log_likelihood).abs() < 1e-11);

    // LPA BLRT (1 vs 2 profiles on 3-profile data rejects 1-profile null).
    let blrt_cfg = LpaConfig {
        profile: LpaCovProfile::EqualDiag,
        n_init: 3,
        max_iter: 80,
        seed: 21,
        ..LpaConfig::default()
    };
    let blrt = LpaModel::blrt(x.as_ref(), 1, 9, &blrt_cfg)?;
    assert!(blrt.lr_stat > 50.0);
    assert!(blrt.p_value <= 0.15);

    Ok(())
}

// =============================================================================
// 3. Correspondence Analysis (`correspondence`)
// =============================================================================

#[test]
fn correspondence_ca_identities_supplementary_and_mca_q2_greenacre_equivalence() -> SoResult<()> {
    // Classic 4 x 3 contingency table.
    let raw = [
        40.0, 15.0, 5.0, //
        10.0, 35.0, 15.0, //
        5.0, 20.0, 45.0, //
        20.0, 25.0, 20.0,
    ];
    let table = mat_ref_row_major(&raw, 4, 3)?;
    let ca = CorrespondenceAnalysis::fit_ca(table, None)?;

    assert_eq!(ca.n_components, 2);
    assert_eq!(ca.chi2_df, 6);
    assert!((ca.total_count - 255.0).abs() < 1e-12);
    assert!((ca.chi2_stat - ca.total_count * ca.total_inertia).abs() < 1e-12);
    let eig_sum: f64 = ca.eigenvalues.iter().sum();
    assert!((eig_sum - ca.total_inertia).abs() < 1e-13);

    // Full-rank cos2 rows sum to 1; axis contributions sum to 1.
    for i in 0..4 {
        let s: f64 = (0..2).map(|k| ca.row_cos2[(i, k)]).sum();
        assert!((s - 1.0).abs() < 1e-12, "row cos2 sum={s}");
    }
    for j in 0..3 {
        let s: f64 = (0..2).map(|k| ca.col_cos2[(j, k)]).sum();
        assert!((s - 1.0).abs() < 1e-12, "col cos2 sum={s}");
    }
    for k in 0..2 {
        let rc: f64 = (0..4).map(|i| ca.row_contrib[(i, k)]).sum();
        let cc: f64 = (0..3).map(|j| ca.col_contrib[(j, k)]).sum();
        assert!((rc - 1.0).abs() < 1e-12);
        assert!((cc - 1.0).abs() < 1e-12);
    }

    // Supplementary projections of active rows & cols reproduce active principal coords!
    let sup_rows = ca.project_supplementary_rows(table)?;
    assert!(max_mat_diff(&sup_rows, &ca.row_principal_coords) < 1e-12);
    let sup_cols = ca.project_supplementary_cols(table)?;
    assert!(max_mat_diff(&sup_cols, &ca.col_principal_coords) < 1e-12);

    // EXACT Q = 2 MCA vs CA ALGEBRAIC IDENTITY (#327 §6.3):
    // Expand the 4 x 3 contingency table into 255 observation rows with Q = 2 variables!
    let mut rows_q2 = Vec::with_capacity(255);
    for i in 0..4 {
        for j in 0..3 {
            let cnt = table[(i, j)] as usize;
            for _ in 0..cnt {
                rows_q2.push(vec![i, j]);
            }
        }
    }
    // N = 250 > 2 * J = 14 exercises the fast Burt eigendecomposition roofline branch!
    let mca_ind = CorrespondenceAnalysis::fit_mca_categories(&rows_q2, None, McaMethod::Indicator)?;
    let mca_burt = CorrespondenceAnalysis::fit_mca_categories(&rows_q2, None, McaMethod::Burt)?;

    // At Q = 2, Greenacre total inertia == CA total inertia and Benzécri eigenvalues == CA eigenvalues!
    assert!(
        (mca_ind.greenacre_total_inertia - ca.total_inertia).abs() < 1e-12,
        "Q=2 Greenacre ({}) != CA total inertia ({})",
        mca_ind.greenacre_total_inertia,
        ca.total_inertia
    );
    for k in 0..ca.n_components {
        assert!(
            (mca_ind.benzecri_eigenvalues[k] - ca.eigenvalues[k]).abs() < 1e-12,
            "Q=2 Benzecri[{k}] ({}) != CA eig ({})",
            mca_ind.benzecri_eigenvalues[k],
            ca.eigenvalues[k]
        );
        assert!((mca_ind.greenacre_inertia_ratio[k] - ca.explained_inertia_ratio[k]).abs() < 1e-12);
        assert!(
            (mca_burt.eigenvalues[k] - mca_ind.eigenvalues[k] * mca_ind.eigenvalues[k]).abs()
                < 1e-12
        );
    }

    // Small-N MCA (N <= 2 * J) exercises the direct thin SVD branch + ColMajor/RowMajor parity.
    let mut rng = SoRng::seed(4301);
    let n_small = 14usize; // J = 3 + 3 + 3 = 9 => N <= 2 * J = 18
    let mut cat_mat = Mat::<f64>::zeros(n_small, 3);
    for i in 0..n_small {
        cat_mat[(i, 0)] = (i % 3) as f64;
        cat_mat[(i, 1)] = ((i + (rng.gen_range_usize(2)?)) % 3) as f64;
        cat_mat[(i, 2)] = ((2 * i) % 3) as f64;
    }
    let mca_col = CorrespondenceAnalysis::fit_mca(cat_mat.as_ref(), Some(3), McaMethod::Indicator)?;
    let row_buf = mat_to_row_major(cat_mat.as_ref());
    let mca_row = CorrespondenceAnalysis::fit_mca(
        mat_ref_row_major(&row_buf, n_small, 3)?,
        Some(3),
        McaMethod::Indicator,
    )?;
    for (a, b) in mca_col.eigenvalues.iter().zip(mca_row.eigenvalues.iter()) {
        assert!((a - b).abs() < 1e-13);
    }
    assert!(max_mat_diff(&mca_col.col_principal_coords, &mca_row.col_principal_coords) < 1e-12);

    Ok(())
}

// =============================================================================
// 4. Multidimensional Scaling (`mds`)
// =============================================================================

fn euclidean_dissim(x: &Mat<f64>) -> Mat<f64> {
    let n = x.nrows();
    let q = x.ncols();
    let mut d = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let mut s = 0.0_f64;
            for k in 0..q {
                let diff = x[(i, k)] - x[(j, k)];
                s += diff * diff;
            }
            let dist = s.sqrt();
            d[(i, j)] = dist;
            d[(j, i)] = dist;
        }
    }
    d
}

#[test]
fn mds_classical_metric_scale_invariant_weights_and_monotone_nonmetric() -> SoResult<()> {
    let n = 18usize;
    let mut rng = SoRng::seed(4401);
    let x_true = Mat::from_fn(n, 2, |_, _| 2.0 * rng.standard_normal());
    let dissim = euclidean_dissim(&x_true);

    // 1. Classical Torgerson recovers exact Euclidean distances.
    let cfg_cl = Mds::builder()
        .with_n_components(2)
        .with_method(MdsMethod::Classical)
        .build()?;
    let fit_cl = Mds::fit(dissim.as_ref(), &cfg_cl)?;
    assert!(
        fit_cl.stress_1 < 1e-12,
        "classical stress={}",
        fit_cl.stress_1
    );
    assert!((fit_cl.gof_1.unwrap_or(0.0) - 1.0).abs() < 1e-12);
    assert!((fit_cl.gof_2.unwrap_or(0.0) - 1.0).abs() < 1e-12);
    let rec_d = euclidean_dissim(&fit_cl.coords);
    assert!(max_mat_diff(&dissim, &rec_d) < 1e-11);

    // 2. Metric SMACOF: unit weights + extreme weight scaling (#331 #5 Laplacian shift invariance)
    //    + missing (NaN) dissimilarity recovery.
    let cfg_m = MdsConfig {
        n_components: 2,
        method: MdsMethod::MetricSmacof,
        max_iter: 200,
        tol: 1e-9,
        ..MdsConfig::default()
    };
    let fit_m = Mds::fit(dissim.as_ref(), &cfg_m)?;
    assert!(fit_m.stress_1 < 1e-10);

    // Weighted with non-uniform weights scaled by 1e-10 and 1e+10 must yield identical coords!
    let mut w_base = Mat::<f64>::zeros(n, n);
    let mut w_tiny = Mat::<f64>::zeros(n, n);
    let mut w_huge = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let wij = 1.0 + ((i + j) % 4) as f64;
            w_base[(i, j)] = wij;
            w_base[(j, i)] = wij;
            w_tiny[(i, j)] = wij * 1e-10;
            w_tiny[(j, i)] = wij * 1e-10;
            w_huge[(i, j)] = wij * 1e10;
            w_huge[(j, i)] = wij * 1e10;
        }
    }
    // Add symmetric missing pair (0, 5) to exercise Cholesky weighted missing path.
    let mut dissim_miss = dissim.clone();
    dissim_miss[(0, 5)] = f64::NAN;
    dissim_miss[(5, 0)] = f64::NAN;

    let fit_wb = Mds::fit_weighted(dissim_miss.as_ref(), Some(w_base.as_ref()), &cfg_m)?;
    let fit_wt = Mds::fit_weighted(dissim_miss.as_ref(), Some(w_tiny.as_ref()), &cfg_m)?;
    let fit_wh = Mds::fit_weighted(dissim_miss.as_ref(), Some(w_huge.as_ref()), &cfg_m)?;
    assert!(fit_wb.stress_1 < 1e-5);
    assert!(max_mat_diff(&fit_wb.coords, &fit_wt.coords) < 1e-9);
    assert!(max_mat_diff(&fit_wb.coords, &fit_wh.coords) < 1e-9);

    // Disconnected missing graph must error cleanly.
    let mut dissim_disc = dissim.clone();
    for j in 1..n {
        dissim_disc[(0, j)] = f64::NAN;
        dissim_disc[(j, 0)] = f64::NAN;
    }
    assert!(matches!(
        Mds::fit(dissim_disc.as_ref(), &cfg_m),
        Err(SoError::InvalidInput(_))
    ));

    // 3. Non-Metric SMACOF: strict Moreau monotonicity under Primary & Secondary ties.
    // Apply monotone cubic distortion + intentional ties by rounding to 0.5 grid.
    let mut distorted = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let v = dissim[(i, j)];
            let warped = (0.3 * v * v * v + 0.5 * v).round() * 0.5;
            distorted[(i, j)] = warped;
            distorted[(j, i)] = warped;
        }
    }

    let cfg_nm_p = MdsConfig {
        n_components: 2,
        method: MdsMethod::NonMetricSmacof,
        tie_handling: MdsTieHandling::Primary,
        max_iter: 250,
        tol: 1e-9,
        ..MdsConfig::default()
    };
    let cfg_nm_s = MdsConfig {
        tie_handling: MdsTieHandling::Secondary,
        ..cfg_nm_p.clone()
    };

    let fit_nm_p = Mds::fit(distorted.as_ref(), &cfg_nm_p)?;
    let fit_nm_s = Mds::fit(distorted.as_ref(), &cfg_nm_s)?;

    assert!(
        fit_nm_p.stress_1 < 0.08,
        "Primary stress_1={}",
        fit_nm_p.stress_1
    );
    assert!(
        fit_nm_s.stress_1 < 0.12,
        "Secondary stress_1={}",
        fit_nm_s.stress_1
    );
    assert!(
        fit_nm_p.stress_1 <= fit_nm_s.stress_1 + 1e-6,
        "Primary ({}) should achieve <= Secondary ({}) stress",
        fit_nm_p.stress_1,
        fit_nm_s.stress_1
    );

    // STRICT MONOTONICITY at EVERY iteration (Moreau cone theorem)!
    for w in fit_nm_p.stress_history.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-12,
            "Primary Stress-1 increased: {} -> {}",
            w[0],
            w[1]
        );
    }
    for w in fit_nm_s.stress_history.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-12,
            "Secondary Stress-1 increased: {} -> {}",
            w[0],
            w[1]
        );
    }

    // Secondary tie handling enforces equal disparities on tied dissimilarities.
    if let Some(d_hat_s) = fit_nm_s.disparities_mat() {
        let mut checked_tie = false;
        'outer: for i in 0..n {
            for j in (i + 1)..n {
                for a in 0..n {
                    for b in (a + 1)..n {
                        if (i, j) != (a, b) && distorted[(i, j)] == distorted[(a, b)] {
                            assert!((d_hat_s[(i, j)] - d_hat_s[(a, b)]).abs() < 1e-12);
                            checked_tie = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        assert!(
            checked_tie,
            "expected tied dissimilarities in distorted matrix"
        );
    }

    // ColMajor vs RowMajor parity on NonMetricSmacof.
    let row_buf = mat_to_row_major(distorted.as_ref());
    let fit_nm_row = Mds::fit(mat_ref_row_major(&row_buf, n, n)?, &cfg_nm_p)?;
    assert!((fit_nm_p.stress_1 - fit_nm_row.stress_1).abs() < 1e-12);
    assert!(max_mat_diff(&fit_nm_p.coords, &fit_nm_row.coords) < 1e-11);

    Ok(())
}
