//! Slice 6B integration tests for paired time-series & panel calendar-block resampling
//! (`BlockBootstrapPlan`, `PanelTimeBlock`, `bootstrap_sd_with_plan`,
//! `bootstrap_subgroup_sd_with_plan`, `bootstrap_sharpe_with_plan`, `bootstrap_acf_with_plan`,
//! normalized-multiplicity WLS `OlsModel::bootstrap_with_plan`, and streaming `spa_test` /
//! `model_confidence_set`).

#![cfg(all(feature = "infer", feature = "stats", feature = "reg", feature = "tsa"))]

use statoxide::infer::{
    BlockBootstrapPlan, BootstrapCiMethod, BootstrapStatus, CheckOutcome, EvidenceParadigm,
    MethodEvidence, ResamplingPlan, ResamplingScheme, Sample, TimeBlockKind,
};
use statoxide::linalg::Mat;
use statoxide::prelude::{
    McsConfig, McsStat, OlsModel, SoError, SoRng, SpaConfig, bootstrap_acf_with_plan,
    bootstrap_mean_with_plan, bootstrap_sd_with_plan, bootstrap_sharpe_with_plan,
    bootstrap_subgroup_mean_with_plan, bootstrap_subgroup_sd_with_plan, bootstrap_ts_with_plan,
    circular_block_bootstrap, model_confidence_set, moving_block_bootstrap, spa_test,
    stationary_bootstrap,
};
use statoxide::stats::std_dev;

struct FixtureB {
    mkt: Vec<f64>,
    r_base: Vec<f64>,
    r_enh: Vec<f64>,
    turn_base: Vec<f64>,
    turn_enh: Vec<f64>,
}

fn build_fixture_b_data() -> FixtureB {
    let t_len = 120usize;
    let mut mkt = Vec::with_capacity(t_len);
    let mut r_base = Vec::with_capacity(t_len);
    let mut r_enh = Vec::with_capacity(t_len);
    let mut turn_base = Vec::with_capacity(t_len);
    let mut turn_enh = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let tf = t as f64;
        let m = 0.012 * (tf / 3.5).sin() + 0.006 * (tf / 2.1).cos();
        let common = 0.005 * (tf / 4.0 + 0.3).sin();
        let rb = 0.0003 + 0.90 * m + common;
        let re = 0.0009 + 0.95 * m + common + 0.002 * (tf / 5.0).cos();
        let tb = 0.10 + 0.03 * (tf / 6.0).sin().abs();
        let te = 0.14 + 0.035 * (tf / 6.0).sin().abs();
        mkt.push(m);
        r_base.push(rb);
        r_enh.push(re);
        turn_base.push(tb);
        turn_enh.push(te);
    }
    FixtureB {
        mkt,
        r_base,
        r_enh,
        turn_base,
        turn_enh,
    }
}

#[test]
fn fixture_a_exact_closed_form_mbb_cbb_sb_moments() {
    let x = [
        1.2, 2.5, 2.1, 0.8, -0.4, -0.9, 0.3, 1.7, 2.8, 1.9, 0.5, -0.6,
    ];
    let n = x.len();
    let ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&ids, None)
        .expect("sample")
        .with_time_axis(&ids)
        .expect("time axis");
    let rows = sample.rows();
    let b_reps = 40_000usize;
    let xbar_exact = 11.9_f64 / 12.0_f64;

    let cases: [(&str, TimeBlockKind, f64, f64, Option<f64>); 5] = [
        (
            "CBB(L=3)",
            TimeBlockKind::CircularBlock { block_len: 3 },
            xbar_exact,
            0.162_968_75_f64,
            None,
        ),
        (
            "CBB(L=5)",
            TimeBlockKind::CircularBlock { block_len: 5 },
            xbar_exact,
            0.070_899_884_259_259_25_f64,
            None,
        ),
        (
            "MBB(L=3)",
            TimeBlockKind::MovingBlock { block_len: 3 },
            1.05_f64,
            0.184_902_777_777_777_8_f64,
            Some(0.04),
        ),
        (
            "MBB(L=5)",
            TimeBlockKind::MovingBlock { block_len: 5 },
            0.929_166_666_666_666_7_f64,
            0.087_597_656_25_f64,
            Some(-0.04),
        ),
        (
            "SB(L_avg=3.5)",
            TimeBlockKind::Stationary { avg_block_len: 3.5 },
            xbar_exact,
            0.097_597_900_254_790_87_f64,
            None,
        ),
    ];

    for (idx, (label, kind, exact_mean, exact_var, bias_bound)) in cases.iter().enumerate() {
        let plan = BlockBootstrapPlan::time_block(&rows, *kind, b_reps, 202_600 + idx as u64)
            .expect(label);
        let est = bootstrap_mean_with_plan(&plan, &x).expect(label);
        assert!(
            (est.estimate() - xbar_exact).abs() < 1e-15,
            "{label}: point mean mismatch"
        );
        let mc_mean = est.replicate_mean();
        let mc_se = est.std_error();
        let mc_var = mc_se * mc_se;
        let mean_tol = 4.0 * (exact_var / (b_reps as f64)).sqrt();
        assert!(
            (mc_mean - exact_mean).abs() <= mean_tol,
            "{label}: mc_mean={mc_mean} vs exact_mean={exact_mean} (tol={mean_tol})"
        );
        let rel_var_err = (mc_var - exact_var).abs() / exact_var;
        assert!(
            rel_var_err <= 0.025,
            "{label}: mc_var={mc_var} vs exact_var={exact_var} (rel_err={rel_var_err:.4})"
        );
        if let Some(bound) = bias_bound {
            if *bound > 0.0 {
                assert!(
                    est.bias() > *bound,
                    "{label}: expected positive MBB edge bias > {bound}, got {}",
                    est.bias()
                );
            } else {
                assert!(
                    est.bias() < *bound,
                    "{label}: expected negative MBB edge bias < {bound}, got {}",
                    est.bias()
                );
            }
        }
    }
}

#[test]
fn fixture_b_multi_domain_paired_sharpe_and_alpha_per_turnover_vs_r_tsboot() {
    let FixtureB {
        mkt,
        r_base,
        r_enh,
        turn_base,
        turn_enh,
    } = build_fixture_b_data();
    let t_len = mkt.len();
    let ids: Vec<i64> = (0..t_len as i64).collect();
    let sample = Sample::new(&ids, None)
        .expect("sample")
        .with_time_axis(&ids)
        .expect("time axis");
    let rows = sample.rows();
    let b_reps = 10_000usize;
    let plan = BlockBootstrapPlan::circular_block(&rows, 6, b_reps, 202_606).expect("cbb plan");

    // 1. Paired Sharpe difference (`sharpe(r_enh) - sharpe(r_base)`, rf=0, ppy=1).
    let sr_enh = bootstrap_sharpe_with_plan(&plan, &r_enh, 0.0, 1.0).expect("sr_enh");
    let sr_base = bootstrap_sharpe_with_plan(&plan, &r_base, 0.0, 1.0).expect("sr_base");
    let sr_diff = sr_enh.try_sub(&sr_base).expect("sr_diff");

    assert!((sr_enh.estimate() - 0.171_737_124_696_252_37).abs() < 1e-12);
    assert!((sr_base.estimate() - 0.122_467_890_955_963_99).abs() < 1e-12);
    assert!((sr_diff.estimate() - 0.049_269_233_740_288_38).abs() < 1e-12);

    // Live R `boot::tsboot` (l=6, sim="fixed", endcorr=TRUE, R=30,000) reference: SE = 0.03292.
    let r_se_sharpe = 0.03292_f64;
    let paired_se = sr_diff.std_error();
    assert!(
        (paired_se - r_se_sharpe).abs() / r_se_sharpe < 0.05,
        "paired Sharpe SE={paired_se} diverged >5% from R tsboot ref={r_se_sharpe}"
    );
    let unpaired_se = (sr_enh.std_error().powi(2) + sr_base.std_error().powi(2)).sqrt();
    assert!(
        unpaired_se > 4.0 * paired_se,
        "expected >4x SE reduction from pairing (paired={paired_se}, unpaired={unpaired_se})"
    );

    // Exact replicate-by-replicate parity (`<= 2e-15`) against monolithic direct joint closure.
    let mut direct_idx = Vec::with_capacity(t_len);
    let mut max_sr_rep_diff = 0.0_f64;
    for b in 0..b_reps {
        plan.draw_replicate_indices(b, &mut direct_idx)
            .expect("idx");
        let eval_sr = |arr: &[f64]| -> f64 {
            let n = direct_idx.len() as f64;
            let mean: f64 = direct_idx.iter().map(|&i| arr[i]).sum::<f64>() / n;
            let sse: f64 = direct_idx
                .iter()
                .map(|&i| {
                    let d = arr[i] - mean;
                    d * d
                })
                .sum();
            mean / (sse / (n - 1.0)).sqrt()
        };
        let direct_diff = eval_sr(&r_enh) - eval_sr(&r_base);
        let d = (sr_diff.replicates()[b] - direct_diff).abs();
        if d > max_sr_rep_diff {
            max_sr_rep_diff = d;
        }
    }
    assert!(
        max_sr_rep_diff <= 2e-15,
        "paired Sharpe replicate diff exceeded 2e-15: {max_sr_rep_diff:e}"
    );

    // EvidenceReport on Sharpe carries `denominator_sign_stability: Passed` and `time_axis_contiguity`.
    let sr_ev = sr_enh
        .evidence("sr_enh", BootstrapCiMethod::Percentile, 0.95)
        .expect("sr_enh evidence");
    assert_eq!(sr_ev.paradigm, EvidenceParadigm::ResamplingBootstrap);
    assert!(
        sr_ev.verified_checks.iter().any(|c| {
            c.code == "denominator_sign_stability" && c.outcome == CheckOutcome::Passed
        })
    );
    assert!(
        sr_ev
            .verified_checks
            .iter()
            .any(|c| { c.code == "time_axis_contiguity" && c.outcome == CheckOutcome::Passed })
    );

    // 2. Cross-crate alpha-per-turnover ratio: `(alpha_enh - alpha_base) / (mean(te) - mean(tb))`.
    let x_fac = Mat::from_fn(t_len, 2, |t, j| if j == 0 { 1.0 } else { mkt[t] });
    let alpha_enh = OlsModel::bootstrap_with_plan(x_fac.as_ref(), &r_enh, &plan)
        .expect("ols enh")
        .component(0)
        .expect("alpha enh");
    let alpha_base = OlsModel::bootstrap_with_plan(x_fac.as_ref(), &r_base, &plan)
        .expect("ols base")
        .component(0)
        .expect("alpha base");
    let m_te = bootstrap_mean_with_plan(&plan, &turn_enh).expect("mean te");
    let m_tb = bootstrap_mean_with_plan(&plan, &turn_base).expect("mean tb");

    let alpha_diff = alpha_enh.try_sub(&alpha_base).expect("alpha_diff");
    let turn_diff = m_te.try_sub(&m_tb).expect("turn_diff");
    let ratio = alpha_diff.try_div(&turn_diff).expect("ratio");

    assert!((ratio.estimate() - 0.011_812_523_503_498_56).abs() < 1e-12);
    let r_se_ratio = 0.006_891_f64;
    assert!(
        (ratio.std_error() - r_se_ratio).abs() / r_se_ratio < 0.05,
        "alpha-per-turnover SE={} diverged >5% from R tsboot ref={r_se_ratio}",
        ratio.std_error()
    );

    // Direct 2x2 OLS+mean parity across first 250 replicates (`<= 1e-12`).
    let mut max_ratio_diff = 0.0_f64;
    for b in 0..250 {
        plan.draw_replicate_indices(b, &mut direct_idx)
            .expect("idx");
        let n = direct_idx.len() as f64;
        let mx: f64 = direct_idx.iter().map(|&i| mkt[i]).sum::<f64>() / n;
        let sxx: f64 = direct_idx.iter().map(|&i| (mkt[i] - mx).powi(2)).sum();
        let alpha_of = |y: &[f64]| -> f64 {
            let my: f64 = direct_idx.iter().map(|&i| y[i]).sum::<f64>() / n;
            let sxy: f64 = direct_idx
                .iter()
                .map(|&i| (mkt[i] - mx) * (y[i] - my))
                .sum();
            my - (sxy / sxx) * mx
        };
        let a_e = alpha_of(&r_enh);
        let a_b = alpha_of(&r_base);
        let t_e: f64 = direct_idx.iter().map(|&i| turn_enh[i]).sum::<f64>() / n;
        let t_b: f64 = direct_idx.iter().map(|&i| turn_base[i]).sum::<f64>() / n;
        let direct_ratio = (a_e - a_b) / (t_e - t_b);
        let d = (ratio.replicates()[b] - direct_ratio).abs();
        if d > max_ratio_diff {
            max_ratio_diff = d;
        }
    }
    assert!(
        max_ratio_diff <= 1e-12,
        "alpha-per-turnover direct parity diff={max_ratio_diff:e}"
    );

    // 3. Volatility & post-plan regime subgroup compose on the same nominal plan.
    let sd_enh = bootstrap_sd_with_plan(&plan, &r_enh).expect("sd_enh");
    let sd_base = bootstrap_sd_with_plan(&plan, &r_base).expect("sd_base");
    let sd_diff = sd_enh.try_sub(&sd_base).expect("sd_diff");
    assert!(
        sd_diff
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("ci")
            .is_some()
    );

    let high_vol_mask: Vec<bool> = mkt.iter().map(|&m| m.abs() > 0.004).collect();
    let sub_rows = rows.filter(&high_vol_mask).expect("sub rows");
    let sub_vals: Vec<f64> = r_enh
        .iter()
        .zip(high_vol_mask.iter())
        .filter_map(|(&v, &keep)| keep.then_some(v))
        .collect();
    let sub_mean =
        bootstrap_subgroup_mean_with_plan(&plan, &sub_rows, &sub_vals).expect("sub mean");
    let sub_sd = bootstrap_subgroup_sd_with_plan(&plan, &sub_rows, &sub_vals).expect("sub sd");
    let sub_ratio = sub_mean.try_div(&sub_sd).expect("sub ratio");
    assert_eq!(sub_ratio.status(), BootstrapStatus::Ok);
}

#[test]
fn bob_acf_eliminates_concatenated_stitch_bias_and_matches_exact_formula() {
    // 1. Exact formula parity on deterministic series.
    let series = [
        0.5, 1.1, 0.9, 0.2, -0.6, -1.2, -0.7, 0.1, 0.8, 1.4, 1.0, 0.3, -0.4, -0.9, -0.2, 0.6,
    ];
    let t_len = series.len();
    let ids: Vec<i64> = (0..t_len as i64).collect();
    let sample = Sample::new(&ids, None)
        .expect("sample")
        .with_time_axis(&ids)
        .expect("time axis");
    let plan = BlockBootstrapPlan::circular_block(&sample.rows(), 4, 80, 314).expect("plan");

    for lag in [1usize, 2, 5] {
        let est = bootstrap_acf_with_plan(&plan, &series, lag).expect("bob acf");
        assert!(est.estimate() >= -1.0 && est.estimate() <= 1.0);
        assert!(est.replicates().iter().all(|&v| (-1.0..=1.0).contains(&v)));

        // Verify exact Künsch Eq. (3.6) formula replicate-by-replicate.
        let n_pairs = t_len - lag;
        let mut counts = vec![0_u32; t_len];
        for b in 0..80 {
            plan.draw_replicate_multiplicities(b, &mut counts)
                .expect("counts");
            let total_w: f64 = counts[..n_pairs].iter().map(|&c| f64::from(c)).sum();
            let w_bar: f64 = (0..n_pairs)
                .map(|t| f64::from(counts[t]) * (series[t] + series[t + lag]))
                .sum::<f64>()
                / (2.0 * total_w);
            let num: f64 = (0..n_pairs)
                .map(|t| f64::from(counts[t]) * (series[t] - w_bar) * (series[t + lag] - w_bar))
                .sum();
            let den: f64 = (0..n_pairs)
                .map(|t| {
                    0.5 * f64::from(counts[t])
                        * ((series[t] - w_bar).powi(2) + (series[t + lag] - w_bar).powi(2))
                })
                .sum();
            let expected = (num / den).clamp(-1.0, 1.0);
            assert!(
                (est.replicates()[b] - expected).abs() < 1e-13,
                "lag={lag}, b={b}: got {}, expected {expected}",
                est.replicates()[b]
            );
        }
    }

    // Extreme boundary lag = T - 2 (only 2 tuples): when a replicate misses tuples (M_k* < 2),
    // `bootstrap_acf_with_plan` fails deterministically with `InsufficientObservations`, whereas
    // full-length block L = T keeps both tuples active on every replicate.
    assert!(matches!(
        bootstrap_acf_with_plan(&plan, &series, t_len - 2),
        Err(SoError::InsufficientObservations { required: 2, .. })
    ));
    let full_block_plan =
        BlockBootstrapPlan::circular_block(&sample.rows(), t_len, 20, 314).expect("full block");
    let max_lag_est =
        bootstrap_acf_with_plan(&full_block_plan, &series, t_len - 2).expect("max lag full block");
    assert!((-1.0..=1.0).contains(&max_lag_est.estimate()));

    // 2. Stationary AR(1) (rho = 0.75, T = 240, L = 12): Künsch BoB vs naive concatenated ACF.
    let rho = 0.75_f64;
    let t_ar = 240usize;
    let ids_ar: Vec<i64> = (0..t_ar as i64).collect();
    let sample_ar = Sample::new(&ids_ar, None)
        .expect("sample_ar")
        .with_time_axis(&ids_ar)
        .expect("time_ar");
    let mut rng = SoRng::seed(998_877);
    let r_mc = 40usize;
    let mut bias_bob_sum = 0.0_f64;
    let mut bias_naive_sum = 0.0_f64;
    let mut cov_bob = 0usize;
    let mut cov_naive = 0usize;

    for mc in 0..r_mc {
        let mut y = vec![0.0_f64; t_ar];
        let mut cur = rng.standard_normal() / (1.0 - rho * rho).sqrt();
        for slot in &mut y {
            cur = rho * cur + rng.standard_normal();
            *slot = cur;
        }
        let plan_mc =
            BlockBootstrapPlan::circular_block(&sample_ar.rows(), 12, 300, 10_000 + mc as u64)
                .expect("plan_mc");
        let bob = bootstrap_acf_with_plan(&plan_mc, &y, 1).expect("bob");
        let naive = bootstrap_ts_with_plan(&plan_mc, &y, |s| {
            let n = s.len() as f64;
            let mu = s.iter().sum::<f64>() / n;
            let num: f64 = (0..s.len() - 1)
                .map(|i| (s[i] - mu) * (s[i + 1] - mu))
                .sum();
            let den: f64 = s.iter().map(|&v| (v - mu).powi(2)).sum();
            Ok(num / den)
        })
        .expect("naive");

        bias_bob_sum += bob.bias();
        bias_naive_sum += naive.bias();

        let ci_bob = bob
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("ci bob")
            .expect("some");
        if ci_bob.lower <= rho && rho <= ci_bob.upper {
            cov_bob += 1;
        }
        let ci_naive = naive
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("ci naive")
            .expect("some");
        if ci_naive.lower <= rho && rho <= ci_naive.upper {
            cov_naive += 1;
        }
    }

    let mean_bias_bob = bias_bob_sum / (r_mc as f64);
    let mean_bias_naive = bias_naive_sum / (r_mc as f64);
    let cov_rate_bob = (cov_bob as f64) / (r_mc as f64);
    let cov_rate_naive = (cov_naive as f64) / (r_mc as f64);

    assert!(
        mean_bias_bob.abs() < 0.03,
        "expected BoB ACF bias near 0, got {mean_bias_bob:.4}"
    );
    assert!(
        mean_bias_naive < -0.05,
        "expected naive concatenated ACF to suffer strong negative stitch bias, got {mean_bias_naive:.4}"
    );
    assert!(
        cov_rate_bob > cov_rate_naive + 0.20,
        "expected BoB 95% coverage ({cov_rate_bob:.3}) to substantially beat naive ({cov_rate_naive:.3})"
    );
}

#[test]
fn scale_shift_panel_permutation_and_bit_identity_invariance() {
    let FixtureB { r_enh, .. } = build_fixture_b_data();
    let t_len = 48usize;
    let r = &r_enh[..t_len];
    let rf = 0.0005_f64;
    let ids: Vec<i64> = (0..t_len as i64).collect();
    let sample = Sample::new(&ids, None)
        .expect("sample")
        .with_time_axis(&ids)
        .expect("time axis");
    let plan = BlockBootstrapPlan::stationary_block(&sample.rows(), 5.0, 200, 42).expect("sb plan");

    // 1. Positive scale invariance of Sharpe & ACF across c in {1e-300, 1e12, 1e300}.
    let sr_ref = bootstrap_sharpe_with_plan(&plan, r, rf, 252.0).expect("sr_ref");
    let acf_ref = bootstrap_acf_with_plan(&plan, r, 2).expect("acf_ref");
    let sr_ci_ref = sr_ref
        .ci(BootstrapCiMethod::Percentile, 0.95)
        .expect("ci")
        .expect("some");
    let acf_ci_ref = acf_ref
        .ci(BootstrapCiMethod::Percentile, 0.95)
        .expect("ci")
        .expect("some");

    for scale in [1e-300_f64, 1e12_f64, 1e300_f64] {
        let r_scaled: Vec<f64> = r.iter().map(|&v| v * scale).collect();
        let sr_sc = bootstrap_sharpe_with_plan(&plan, &r_scaled, rf * scale, 252.0).expect("sr_sc");
        let acf_sc = bootstrap_acf_with_plan(&plan, &r_scaled, 2).expect("acf_sc");

        assert!(
            (sr_sc.estimate() - sr_ref.estimate()).abs()
                <= 1e-12 * sr_ref.estimate().abs().max(1.0),
            "Sharpe scale invariance failed at c={scale:e}"
        );
        assert!(
            (acf_sc.estimate() - acf_ref.estimate()).abs() <= 1e-12,
            "ACF scale invariance failed at c={scale:e}"
        );
        for b in 0..200 {
            assert!(
                (sr_sc.replicates()[b] - sr_ref.replicates()[b]).abs()
                    <= 1e-12 * sr_ref.replicates()[b].abs().max(1.0),
                "Sharpe replicate {b} failed scale invariance at c={scale:e}"
            );
            assert!(
                (acf_sc.replicates()[b] - acf_ref.replicates()[b]).abs() <= 1e-12,
                "ACF replicate {b} failed scale invariance at c={scale:e}"
            );
        }
        let sr_ci_sc = sr_sc
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("ci")
            .expect("some");
        let acf_ci_sc = acf_sc
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("ci")
            .expect("some");
        assert!((sr_ci_sc.lower - sr_ci_ref.lower).abs() <= 1e-12);
        assert!((sr_ci_sc.upper - sr_ci_ref.upper).abs() <= 1e-12);
        assert!((acf_ci_sc.lower - acf_ci_ref.lower).abs() <= 1e-12);
        assert!((acf_ci_sc.upper - acf_ci_ref.upper).abs() <= 1e-12);
    }

    // 2. Location-shift invariance (+1e13) of SD & ACF (using exact quantized representation).
    let y_shifted: Vec<f64> = (0..t_len)
        .map(|t| 1e13_f64 + ((t as f64) * 1.37).sin().round() + (t % 7) as f64)
        .collect();
    let y_unshifted: Vec<f64> = y_shifted.iter().map(|&v| v - 1e13_f64).collect();
    let sd_sh = bootstrap_sd_with_plan(&plan, &y_shifted).expect("sd shifted");
    let sd_un = bootstrap_sd_with_plan(&plan, &y_unshifted).expect("sd unshifted");
    let acf_sh = bootstrap_acf_with_plan(&plan, &y_shifted, 1).expect("acf shifted");
    let acf_un = bootstrap_acf_with_plan(&plan, &y_unshifted, 1).expect("acf unshifted");
    assert!((sd_sh.estimate() - sd_un.estimate()).abs() <= 1e-11);
    assert!((acf_sh.estimate() - acf_un.estimate()).abs() <= 1e-11);
    for b in 0..200 {
        assert!((sd_sh.replicates()[b] - sd_un.replicates()[b]).abs() <= 1e-11);
        assert!((acf_sh.replicates()[b] - acf_un.replicates()[b]).abs() <= 1e-11);
    }

    // 3. Exact LOO / LOCO jackknife delta parity & BCa for `bootstrap_sd_with_plan` (including outlier fallback).
    let mut y_outlier: Vec<f64> = (0..24).map(|i| 1.0 + 0.05 * (i as f64)).collect();
    y_outlier[0] = 1_000_000.0; // triggers cancellation fallback when dropped!
    let cids: Vec<i64> = (0..24).map(|i| (i / 4) as i64).collect();
    let s_cl = Sample::new(&(0..24_i64).collect::<Vec<_>>(), Some(&cids)).expect("s_cl");
    let iid_plan = ResamplingPlan::iid(&s_cl.rows(), 200, 77).expect("iid");
    let cl_plan = ResamplingPlan::one_way_cluster(&s_cl.rows(), 200, 77).expect("cl");
    let sd_iid = bootstrap_sd_with_plan(&iid_plan, &y_outlier).expect("sd iid");
    let sd_cl = bootstrap_sd_with_plan(&cl_plan, &y_outlier).expect("sd cl");
    let loo_iid = sd_iid.jackknife_loo().expect("iid loo");
    for (drop_u, &got_loo) in loo_iid.iter().enumerate() {
        let kept: Vec<f64> = y_outlier
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (i != drop_u).then_some(v))
            .collect();
        let ref_sd = std_dev(&kept, 1).expect("std_dev");
        assert!(
            (got_loo - ref_sd).abs() <= 1e-10 * ref_sd.max(1.0),
            "IID SD LOO mismatch at u={drop_u}: got {got_loo}, ref={ref_sd}"
        );
    }
    let loo_cl = sd_cl.jackknife_loo().expect("cl loo");
    for (drop_g, &got_loo) in loo_cl.iter().enumerate() {
        let kept: Vec<f64> = y_outlier
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| ((i / 4) != drop_g).then_some(v))
            .collect();
        let ref_sd = std_dev(&kept, 1).expect("std_dev");
        assert!(
            (got_loo - ref_sd).abs() <= 1e-10 * ref_sd.max(1.0),
            "Cluster SD LOCO mismatch at g={drop_g}: got {got_loo}, ref={ref_sd}"
        );
    }
    assert!(sd_iid.ci(BootstrapCiMethod::Bca, 0.90).is_ok());

    // 4. Panel row-permutation invariance across mean, sd, and OLS on an unbalanced panel.
    let mut p_ids = Vec::new();
    let mut p_ts = Vec::new();
    let mut p_x = Vec::new();
    let mut p_y = Vec::new();
    let mut uid = 1000_i64;
    for t in 0..16_i64 {
        let n_cross = if t % 3 == 0 { 4 } else { 3 };
        for i in 0..n_cross {
            let xval = ((t as f64) * 0.31 + (i as f64) * 1.17).sin();
            let yval = 2.0 + 1.5 * xval + 0.4 * ((t as f64) * 0.5).cos() + 0.1 * (i as f64);
            p_ids.push(uid);
            p_ts.push(100 + t * 5);
            p_x.push(xval);
            p_y.push(yval);
            uid += 1;
        }
    }
    let m_panel = p_ids.len();
    let mut perm: Vec<usize> = (0..m_panel).collect();
    let mut perm_rng = SoRng::seed(12_345);
    perm_rng.shuffle(&mut perm);

    let p_ids_perm: Vec<i64> = perm.iter().map(|&k| p_ids[k]).collect();
    let p_ts_perm: Vec<i64> = perm.iter().map(|&k| p_ts[k]).collect();
    let p_x_perm: Vec<f64> = perm.iter().map(|&k| p_x[k]).collect();
    let p_y_perm: Vec<f64> = perm.iter().map(|&k| p_y[k]).collect();

    let sp1 = Sample::new(&p_ids, None)
        .expect("sp1")
        .with_time_axis(&p_ts)
        .expect("ts1");
    let sp2 = Sample::new(&p_ids_perm, None)
        .expect("sp2")
        .with_time_axis(&p_ts_perm)
        .expect("ts2");
    let plan_p1 = BlockBootstrapPlan::panel_time_block(
        &sp1.rows(),
        TimeBlockKind::CircularBlock { block_len: 3 },
        150,
        555,
    )
    .expect("plan_p1");
    let plan_p2 = BlockBootstrapPlan::panel_time_block(
        &sp2.rows(),
        TimeBlockKind::CircularBlock { block_len: 3 },
        150,
        555,
    )
    .expect("plan_p2");
    assert_eq!(plan_p1.n_time_periods(), Some(16));
    assert_eq!(plan_p2.n_time_periods(), Some(16));

    let pm1 = bootstrap_mean_with_plan(&plan_p1, &p_y).expect("pm1");
    let pm2 = bootstrap_mean_with_plan(&plan_p2, &p_y_perm).expect("pm2");
    let psd1 = bootstrap_sd_with_plan(&plan_p1, &p_y).expect("psd1");
    let psd2 = bootstrap_sd_with_plan(&plan_p2, &p_y_perm).expect("psd2");
    let xm1 = Mat::from_fn(m_panel, 2, |r, c| if c == 0 { 1.0 } else { p_x[r] });
    let xm2 = Mat::from_fn(m_panel, 2, |r, c| if c == 0 { 1.0 } else { p_x_perm[r] });
    let po1 = OlsModel::bootstrap_with_plan(xm1.as_ref(), &p_y, &plan_p1)
        .expect("po1")
        .component(1)
        .expect("slope1");
    let po2 = OlsModel::bootstrap_with_plan(xm2.as_ref(), &p_y_perm, &plan_p2)
        .expect("po2")
        .component(1)
        .expect("slope2");

    for b in 0..150 {
        assert!((pm1.replicates()[b] - pm2.replicates()[b]).abs() <= 1e-12);
        assert!((psd1.replicates()[b] - psd2.replicates()[b]).abs() <= 1e-12);
        assert!((po1.replicates()[b] - po2.replicates()[b]).abs() <= 1e-12);
    }

    // 5. Bit-identity between standalone `so_tsa::{moving,circular,stationary}_bootstrap` and 1D ResamplingPlan.
    let mbb_standalone = moving_block_bootstrap(t_len, 4, 25, 808).expect("mbb");
    let cbb_standalone = circular_block_bootstrap(t_len, 4, 25, 808).expect("cbb");
    let sb_standalone = stationary_bootstrap(t_len, 4.5, 25, 808).expect("sb");
    let mbb_plan = BlockBootstrapPlan::moving_block(&sample.rows(), 4, 25, 808).expect("mbb plan");
    let cbb_plan =
        BlockBootstrapPlan::circular_block(&sample.rows(), 4, 25, 808).expect("cbb plan");
    let sb_plan =
        BlockBootstrapPlan::stationary_block(&sample.rows(), 4.5, 25, 808).expect("sb plan");
    let mut buf = Vec::new();
    for b in 0..25 {
        mbb_plan.draw_replicate_indices(b, &mut buf).expect("mbb");
        assert_eq!(mbb_standalone[b], buf);
        cbb_plan.draw_replicate_indices(b, &mut buf).expect("cbb");
        assert_eq!(cbb_standalone[b], buf);
        sb_plan.draw_replicate_indices(b, &mut buf).expect("sb");
        assert_eq!(sb_standalone[b], buf);
    }

    // 6. Streaming SPA & MCS determinism + ordering invariants.
    let bench: Vec<f64> = (0..120)
        .map(|t| 1.0 + 0.1 * ((t as f64) * 0.3).sin())
        .collect();
    let losses = Mat::from_fn(120, 3, |t, m| match m {
        0 => 0.75 + 0.08 * ((t as f64) * 0.3).sin(),
        1 => 1.05 + 0.09 * ((t as f64) * 0.4).cos(),
        _ => 1.40 + 0.12 * ((t as f64) * 0.2).sin(),
    });
    let spa_cfg = SpaConfig {
        avg_block_len: 6.0,
        n_boot: 300,
        studentized: true,
        seed: 42,
    };
    let spa1 = spa_test(&bench, losses.as_ref(), &spa_cfg).expect("spa1");
    let spa2 = spa_test(&bench, losses.as_ref(), &spa_cfg).expect("spa2");
    assert_eq!(spa1, spa2);
    assert!(spa1.p_lower <= spa1.p_consistent && spa1.p_consistent <= spa1.p_upper);
    assert_eq!(spa1.best_model_index, 0);

    for stat in [McsStat::Range, McsStat::Max] {
        let mcs_cfg = McsConfig {
            alpha: 0.05,
            avg_block_len: 6.0,
            n_boot: 300,
            stat,
            seed: 42,
        };
        let mcs1 = model_confidence_set(losses.as_ref(), &mcs_cfg).expect("mcs1");
        let mcs2 = model_confidence_set(losses.as_ref(), &mcs_cfg).expect("mcs2");
        assert_eq!(mcs1, mcs2);
        assert!(mcs1.included.contains(&0));
    }
}

#[test]
fn binary64_constant_plateau_and_adversarial_rejection_contracts() {
    // 1. Binary64 constant-plateau counterexample: r = [0.1, 0.1, 0.1, 0.1, 0.1, 0.7], MBB(L=3, B=200).
    let r_plateau = [0.1, 0.1, 0.1, 0.1, 0.1, 0.7];
    let ids6: Vec<i64> = (0..6).collect();
    let s6 = Sample::new(&ids6, None)
        .expect("s6")
        .with_time_axis(&ids6)
        .expect("ts6");
    let mbb6 = BlockBootstrapPlan::moving_block(&s6.rows(), 3, 200, 42).expect("mbb6");

    let mean_p = bootstrap_mean_with_plan(&mbb6, &r_plateau).expect("mean plateau");
    let sd_p = bootstrap_sd_with_plan(&mbb6, &r_plateau).expect("sd plateau");
    let mut hit_plateau = false;
    let mut counts = vec![0_u32; 6];
    for b in 0..200 {
        mbb6.draw_replicate_multiplicities(b, &mut counts)
            .expect("counts");
        if counts[5] == 0 {
            hit_plateau = true;
            assert_eq!(
                mean_p.replicates()[b],
                0.1_f64,
                "constant-plateau mean must be exact 0.1 (0 ULP), not 0.09999999999999999"
            );
            assert_eq!(
                sd_p.replicates()[b],
                0.0_f64,
                "constant-plateau SD must be exact 0.0"
            );
        }
    }
    assert!(
        hit_plateau,
        "expected at least one plateau replicate in B=200"
    );

    // Sharpe & ACF MUST reject plateau replicates with NumericalInstability (never +6.58e15!).
    assert!(matches!(
        bootstrap_sharpe_with_plan(&mbb6, &r_plateau, 0.0, 1.0),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        bootstrap_acf_with_plan(&mbb6, &r_plateau, 1),
        Err(SoError::NumericalInstability(_))
    ));

    // 2. Constant full series [0.1, 0.1, 0.1, 0.1].
    let c4 = [0.1, 0.1, 0.1, 0.1];
    let ids4: Vec<i64> = (0..4).collect();
    let s4 = Sample::new(&ids4, None)
        .expect("s4")
        .with_time_axis(&ids4)
        .expect("ts4");
    let cbb4 = BlockBootstrapPlan::circular_block(&s4.rows(), 2, 30, 1).expect("cbb4");
    assert!(matches!(
        bootstrap_sharpe_with_plan(&cbb4, &c4, 0.0, 1.0),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        bootstrap_acf_with_plan(&cbb4, &c4, 1),
        Err(SoError::NumericalInstability(_))
    ));
    let sd_const = bootstrap_sd_with_plan(&cbb4, &c4).expect("sd const");
    assert_eq!(sd_const.estimate(), 0.0);
    assert_eq!(sd_const.status(), BootstrapStatus::Degenerate);
    assert_eq!(
        sd_const
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("ci"),
        None
    );
    assert!(matches!(
        sd_const.ci(BootstrapCiMethod::Bca, 0.95),
        Err(SoError::UnsupportedOperation(_))
    ));

    // 3. 1D TS producers reject IidUnits, OneWayCluster, and PanelTimeBlock.
    let s_panel = Sample::new(&[0, 1, 2, 3, 4, 5], Some(&[0, 0, 1, 1, 2, 2]))
        .expect("s_panel")
        .with_time_axis(&[10, 10, 20, 20, 30, 30])
        .expect("ts");
    let y6 = [1.0, 2.0, 1.5, 2.5, 3.0, 2.2];
    for wrong_plan in [
        ResamplingPlan::iid(&s_panel.rows(), 20, 1).expect("iid"),
        ResamplingPlan::one_way_cluster(&s_panel.rows(), 20, 1).expect("cluster"),
        BlockBootstrapPlan::panel_time_block(
            &s_panel.rows(),
            TimeBlockKind::CircularBlock { block_len: 2 },
            20,
            1,
        )
        .expect("panel"),
    ] {
        assert!(matches!(
            bootstrap_sharpe_with_plan(&wrong_plan, &y6, 0.0, 1.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            bootstrap_acf_with_plan(&wrong_plan, &y6, 1),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            bootstrap_ts_with_plan(&wrong_plan, &y6, |v| Ok(v[0])),
            Err(SoError::InvalidInput(_))
        ));
    }

    // 4. Invalid ACF lags & Sharpe parameters rejected loudly.
    assert!(matches!(
        bootstrap_acf_with_plan(&mbb6, &r_plateau, 0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        bootstrap_acf_with_plan(&mbb6, &r_plateau, 5), // T - 1
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        bootstrap_sharpe_with_plan(&mbb6, &r_plateau, 0.0, 0.0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        bootstrap_sharpe_with_plan(&mbb6, &r_plateau, f64::NAN, 1.0),
        Err(SoError::NonFiniteInput { .. })
    ));

    // 5. Independent identical-parameter plans rejected on paired operations.
    let FixtureB {
        mkt, r_base, r_enh, ..
    } = build_fixture_b_data();
    let t_len = mkt.len();
    let ids120: Vec<i64> = (0..t_len as i64).collect();
    let s120 = Sample::new(&ids120, None)
        .expect("s120")
        .with_time_axis(&ids120)
        .expect("ts120");
    let p_a = BlockBootstrapPlan::circular_block(&s120.rows(), 6, 500, 42).expect("p_a");
    let p_b = BlockBootstrapPlan::circular_block(&s120.rows(), 6, 500, 42).expect("p_b");
    let sr_a = bootstrap_sharpe_with_plan(&p_a, &r_enh, 0.0, 1.0).expect("sr_a");
    let sr_b = bootstrap_sharpe_with_plan(&p_b, &r_base, 0.0, 1.0).expect("sr_b");
    assert!(matches!(sr_a.try_sub(&sr_b), Err(SoError::InvalidInput(_))));
    assert!(matches!(sr_a.try_div(&sr_b), Err(SoError::InvalidInput(_))));

    // 6. Zero-straddling turnover difference -> UnstableDenominator withholds CI & evidence SE.
    let x_fac = Mat::from_fn(t_len, 2, |t, j| if j == 0 { 1.0 } else { mkt[t] });
    let alpha_enh = OlsModel::bootstrap_with_plan(x_fac.as_ref(), &r_enh, &p_a)
        .expect("ols enh")
        .component(0)
        .expect("a enh");
    let alpha_base = OlsModel::bootstrap_with_plan(x_fac.as_ref(), &r_base, &p_a)
        .expect("ols base")
        .component(0)
        .expect("a base");
    let turn_zero_a: Vec<f64> = (0..t_len)
        .map(|t| 0.10 + 0.05 * ((t as f64) / 8.0).sin())
        .collect();
    let turn_zero_b: Vec<f64> = (0..t_len)
        .map(|t| 0.10 - 0.05 * ((t as f64) / 8.0).sin())
        .collect();
    let mt_a = bootstrap_mean_with_plan(&p_a, &turn_zero_a).expect("mt_a");
    let mt_b = bootstrap_mean_with_plan(&p_a, &turn_zero_b).expect("mt_b");
    let unstable_ratio = alpha_enh
        .try_sub(&alpha_base)
        .expect("diff")
        .try_div(&mt_a.try_sub(&mt_b).expect("t diff"))
        .expect("ratio");
    assert_eq!(
        unstable_ratio.status(),
        BootstrapStatus::UnstableDenominator
    );
    assert_eq!(
        unstable_ratio
            .ci(BootstrapCiMethod::Percentile, 0.95)
            .expect("ci"),
        None
    );
    assert!(matches!(
        unstable_ratio.ci(BootstrapCiMethod::Bca, 0.95),
        Err(SoError::UnsupportedOperation(_))
    ));
    let rep = unstable_ratio
        .evidence(
            "unstable_alpha_per_turn",
            BootstrapCiMethod::Percentile,
            0.95,
        )
        .expect("evidence");
    assert_eq!(rep.std_error_or_sd, None);
    assert_eq!(rep.interval, None);
    assert!(rep.verified_checks.iter().any(|c| {
        c.code == "denominator_sign_stability" && c.outcome == CheckOutcome::Withheld
    }));
    match rep.method {
        MethodEvidence::Bootstrap {
            scheme,
            status,
            has_jackknife_acceleration,
            ..
        } => {
            assert_eq!(
                scheme,
                ResamplingScheme::TimeBlock(TimeBlockKind::CircularBlock { block_len: 6 })
            );
            assert_eq!(status, BootstrapStatus::UnstableDenominator);
            assert!(!has_jackknife_acceleration);
        }
        other => panic!("expected Bootstrap evidence, got {other:?}"),
    }
}

#[test]
fn round2_audit_ghost_outlier_absorption_and_extreme_risk_free_regressions() {
    // Helper: independent per-replicate reference evaluator using Sterbenz-free exact active slice.
    let eval_active_ref = |vals: &[f64], counts: &[u32]| -> (f64, f64, f64) {
        let mut active = Vec::new();
        for (&v, &c) in vals.iter().zip(counts.iter()) {
            for _ in 0..c {
                active.push(v);
            }
        }
        let vmin = active.iter().copied().fold(f64::INFINITY, f64::min);
        let vmax = active.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let anchor = if vmin > 0.0 && (vmax - vmin) <= vmin {
            vmin
        } else {
            0.0
        };
        let n = active.len() as f64;
        let d_mean = active.iter().map(|&v| v - anchor).sum::<f64>() / n;
        let mean = anchor + d_mean;
        let sse: f64 = active
            .iter()
            .map(|&v| ((v - anchor) - d_mean).powi(2))
            .sum();
        let sd = (sse / (n - 1.0)).sqrt();
        (mean, sd, mean / sd)
    };
    let eval_active_acf1_ref = |vals: &[f64], counts: &[u32]| -> f64 {
        let n_pairs = vals.len() - 1;
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        let mut total_w = 0usize;
        for t in 0..n_pairs {
            if counts[t] != 0 {
                total_w += counts[t] as usize;
                vmin = vmin.min(vals[t]).min(vals[t + 1]);
                vmax = vmax.max(vals[t]).max(vals[t + 1]);
            }
        }
        let anchor = if vmin > 0.0 && (vmax - vmin) <= vmin {
            vmin
        } else {
            0.0
        };
        let w_bar: f64 = (0..n_pairs)
            .map(|t| f64::from(counts[t]) * ((vals[t] - anchor) + (vals[t + 1] - anchor)))
            .sum::<f64>()
            / (2.0 * (total_w as f64));
        let num: f64 = (0..n_pairs)
            .map(|t| {
                f64::from(counts[t])
                    * ((vals[t] - anchor) - w_bar)
                    * ((vals[t + 1] - anchor) - w_bar)
            })
            .sum();
        let den: f64 = (0..n_pairs)
            .map(|t| {
                0.5 * f64::from(counts[t])
                    * (((vals[t] - anchor) - w_bar).powi(2)
                        + ((vals[t + 1] - anchor) - w_bar).powi(2))
            })
            .sum();
        (num / den).clamp(-1.0, 1.0)
    };

    // 1. Finding 1: Ghost-outlier absorption regressions on 3 adversarial spike fixtures.
    let ids10: Vec<i64> = (0..10).collect();
    let s10 = Sample::new(&ids10, None)
        .expect("s10")
        .with_time_axis(&ids10)
        .expect("ts10");
    let mbb10 = BlockBootstrapPlan::moving_block(&s10.rows(), 3, 50, 42).expect("mbb10");

    let fixtures: [(&str, [f64; 10]); 3] = [
        (
            "abs_1e25",
            [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0e25],
        ),
        (
            "quant_1e8_1e24",
            [
                1.0e8, 2.0e8, 3.0e8, 1.0e8, 2.0e8, 3.0e8, 1.0e8, 2.0e8, 3.0e8, 1.0e24,
            ],
        ),
        (
            "shift_1e13_1e25",
            [
                1.0e13 + 1.0,
                1.0e13 + 2.0,
                1.0e13 + 3.0,
                1.0e13 + 1.0,
                1.0e13 + 2.0,
                1.0e13 + 3.0,
                1.0e13 + 1.0,
                1.0e13 + 2.0,
                1.0e13 + 3.0,
                1.0e25,
            ],
        ),
    ];

    let mut counts = vec![0_u32; 10];
    for (name, y) in fixtures {
        let est_mean = bootstrap_mean_with_plan(&mbb10, &y).expect(name);
        let est_sd = bootstrap_sd_with_plan(&mbb10, &y).expect(name);
        let est_sr = bootstrap_sharpe_with_plan(&mbb10, &y, 0.0, 1.0).expect(name);
        let est_acf = bootstrap_acf_with_plan(&mbb10, &y, 1).expect(name);

        let mut omitted_outlier_count = 0usize;
        for b in 0..50 {
            mbb10
                .draw_replicate_multiplicities(b, &mut counts)
                .expect("counts");
            if counts[9] == 0 {
                omitted_outlier_count += 1;
            }
            let (ref_mean, ref_sd, ref_sr) = eval_active_ref(&y, &counts);
            let ref_acf = eval_active_acf1_ref(&y, &counts);

            assert!(
                (est_mean.replicates()[b] - ref_mean).abs() <= 1e-12 * ref_mean.abs().max(1.0),
                "{name} mean[{b}]: got={}, ref={ref_mean}",
                est_mean.replicates()[b]
            );
            assert!(
                (est_sd.replicates()[b] - ref_sd).abs() <= 1e-12 * ref_sd.abs().max(1.0),
                "{name} sd[{b}]: got={}, ref={ref_sd}",
                est_sd.replicates()[b]
            );
            assert!(
                (est_sr.replicates()[b] - ref_sr).abs() <= 1e-12 * ref_sr.abs().max(1.0),
                "{name} sharpe[{b}]: got={}, ref={ref_sr}",
                est_sr.replicates()[b]
            );
            assert!(
                (est_acf.replicates()[b] - ref_acf).abs() <= 1e-12,
                "{name} acf[{b}]: got={}, ref={ref_acf}",
                est_acf.replicates()[b]
            );
        }
        assert!(
            omitted_outlier_count >= 10,
            "{name}: expected many outlier-omitting draws, got {omitted_outlier_count}"
        );
    }

    // 2. Subgroup mean & subgroup SD under IID + Cluster with outlier (including LOO/LOCO fallback).
    let ids8: Vec<i64> = (0..8).collect();
    let cl8: Vec<i64> = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let s8 = Sample::new(&ids8, Some(&cl8)).expect("s8");
    let sub_mask8 = [true, true, true, true, true, true, false, false];
    let sub_rows8 = s8.rows().filter(&sub_mask8).expect("sub_rows8");
    // Cluster 0: [1, 2], Cluster 1: [3, 1], Cluster 2: [2, 1e14] (large spike inside cluster 2).
    let y_sub_1e14 = [1.0, 2.0, 3.0, 1.0, 2.0, 1.0e14];
    let y_sub_1e25 = [1.0, 2.0, 3.0, 1.0, 2.0, 1.0e25];

    for (label, y_sub) in [("sub_1e14", y_sub_1e14), ("sub_1e25", y_sub_1e25)] {
        let iid8 = ResamplingPlan::iid(&s8.rows(), 80, 17).expect("iid8");
        let cl_plan8 = ResamplingPlan::one_way_cluster(&s8.rows(), 80, 17).expect("cl8");

        let sm_iid = bootstrap_subgroup_mean_with_plan(&iid8, &sub_rows8, &y_sub).expect(label);
        let ssd_iid = bootstrap_subgroup_sd_with_plan(&iid8, &sub_rows8, &y_sub).expect(label);
        let sm_cl = bootstrap_subgroup_mean_with_plan(&cl_plan8, &sub_rows8, &y_sub).expect(label);
        let ssd_cl = bootstrap_subgroup_sd_with_plan(&cl_plan8, &sub_rows8, &y_sub).expect(label);

        let mut c8 = vec![0_u32; 8];
        for b in 0..80 {
            iid8.draw_replicate_multiplicities(b, &mut c8).expect("c8");
            let (ref_m, ref_s, _) = eval_active_ref(&y_sub, &c8[..6]);
            assert!(
                (sm_iid.replicates()[b] - ref_m).abs() <= 1e-12 * ref_m.abs().max(1.0),
                "{label} iid subgroup mean[{b}]: got={}, ref={ref_m}",
                sm_iid.replicates()[b]
            );
            if c8[..6].iter().map(|&x| x as usize).sum::<usize>() >= 2 {
                let active_vals: Vec<f64> = y_sub
                    .iter()
                    .zip(c8[..6].iter())
                    .filter(|&(_, &c)| c > 0)
                    .map(|(&v, _)| v)
                    .collect();
                let is_const = active_vals.iter().all(|&v| v == active_vals[0]);
                let expected_s = if is_const { 0.0 } else { ref_s };
                assert!(
                    (ssd_iid.replicates()[b] - expected_s).abs()
                        <= 1e-12 * expected_s.abs().max(1.0),
                    "{label} iid subgroup sd[{b}]: got={}, ref={expected_s}",
                    ssd_iid.replicates()[b]
                );
            }
        }

        // Verify LOO/LOCO jackknife fallback on dropping the spike unit / spike cluster!
        if label == "sub_1e14" {
            let ulp_est = sm_iid.estimate().next_up() - sm_iid.estimate();
            let loo_iid = sm_iid.jackknife_loo().expect("iid subgroup mean loo");
            // Dropping unit 5 (1e14) leaves [1, 2, 3, 1, 2] with exact mean 1.8 (represented as
            // `estimate + (1.8 - estimate)`, accurate to 1 ULP of `estimate`).
            assert!(
                (loo_iid[5] - 1.8).abs() <= ulp_est,
                "expected 1-ULP optimal LOO fallback 1.8 when dropping 1e14 (ulp={ulp_est:e}), got {}",
                loo_iid[5]
            );
            assert_eq!(loo_iid[6], sm_iid.estimate());
            assert_eq!(loo_iid[7], sm_iid.estimate());

            let loo_cl = sm_cl.jackknife_loo().expect("cluster subgroup mean loo");
            // Dropping cluster 2 (units 4, 5) leaves [1, 2, 3, 1] with exact mean 1.75.
            assert!(
                (loo_cl[2] - 1.75).abs() <= ulp_est,
                "expected 1-ULP optimal LOCO fallback 1.75 when dropping 1e14 cluster (ulp={ulp_est:e}), got {}",
                loo_cl[2]
            );
            assert_eq!(loo_cl[3], sm_cl.estimate());

            let sd_loo_cl = ssd_cl.jackknife_loo().expect("cluster subgroup sd loo");
            let ref_sd_c2 = std_dev(&[1.0, 2.0, 3.0, 1.0], 1).expect("sd");
            let ulp_sd = ssd_cl.estimate().next_up() - ssd_cl.estimate();
            assert!(
                (sd_loo_cl[2] - ref_sd_c2).abs() <= ulp_sd,
                "cluster subgroup sd LOCO[2]: got={}, ref={ref_sd_c2} (ulp={ulp_sd:e})",
                sd_loo_cl[2]
            );
        }
    }

    // 3. Finding 2: Extreme-scale `risk_free`, `mu - rf > f64::MAX`, and `1e13` Sterbenz Sharpe.
    let ids4: Vec<i64> = (0..4).collect();
    let s4 = Sample::new(&ids4, None)
        .expect("s4")
        .with_time_axis(&ids4)
        .expect("ts4");
    // Use block_len = 2 so every replicate draws pairs with distinct values (never constant).
    let cbb4 = BlockBootstrapPlan::circular_block(&s4.rows(), 2, 40, 123).expect("cbb4");

    // 3a. max_abs_r = 0.4 < 0.5 and risk_free = 0.6e308 (true Sharpe = -1.299038105676658e308).
    let r_small = [-0.4, 0.4, -0.4, 0.4];
    let sr_rf_huge = bootstrap_sharpe_with_plan(&cbb4, &r_small, 0.6e308, 1.0).expect("rf huge");
    let expected_huge = -0.6e308 / (0.4 * (4.0_f64 / 3.0).sqrt());
    assert!(
        (sr_rf_huge.estimate() - expected_huge).abs() <= 1e-12 * expected_huge.abs(),
        "rf=0.6e308 Sharpe: got={}, expected={expected_huge}",
        sr_rf_huge.estimate()
    );
    assert!(sr_rf_huge.replicates().iter().all(|v| v.is_finite()));

    // 3b. returns = [0.6e308, 1.0e308, 0.6e308, 1.0e308], risk_free = -1.0e308:
    //     mu - rf = 1.8e308 > f64::MAX, yet true Sharpe = 1.8 / (0.2 * sqrt(4/3)) = 7.794228634059948!
    let r_big = [0.6e308, 1.0e308, 0.6e308, 1.0e308];
    let sr_diff_over =
        bootstrap_sharpe_with_plan(&cbb4, &r_big, -1.0e308, 1.0).expect("mu-rf > f64::MAX");
    let expected_over = 1.8_f64 / (0.2 * (4.0_f64 / 3.0).sqrt());
    assert!(
        (sr_diff_over.estimate() - expected_over).abs() <= 1e-12 * expected_over,
        "mu-rf > f64::MAX Sharpe: got={}, expected={expected_over}",
        sr_diff_over.estimate()
    );
    assert!(sr_diff_over.replicates().iter().all(|v| v.is_finite()));

    // 3c. Large offset with closely matched risk_free:
    //     returns = [1e13 + 1, 1e13 + 2, 1e13 + 3, 1e13 + 2], risk_free = 1e13 + 1.5 -> +0.5 / sqrt(2/3).
    let r_off = [1.0e13 + 1.0, 1.0e13 + 2.0, 1.0e13 + 3.0, 1.0e13 + 2.0];
    let sr_off = bootstrap_sharpe_with_plan(&cbb4, &r_off, 1.0e13 + 1.5, 1.0).expect("1e13 offset");
    let expected_off = 0.5_f64 / (2.0_f64 / 3.0).sqrt();
    assert!(
        (sr_off.estimate() - expected_off).abs() <= 1e-12,
        "1e13 offset Sharpe: got={}, expected={expected_off}",
        sr_off.estimate()
    );
    // Replicate parity against shifted-down [1, 2, 3, 2], rf = 1.5.
    let sr_base_off =
        bootstrap_sharpe_with_plan(&cbb4, &[1.0, 2.0, 3.0, 2.0], 1.5, 1.0).expect("base off");
    for b in 0..40 {
        assert!(
            (sr_off.replicates()[b] - sr_base_off.replicates()[b]).abs() <= 1e-12,
            "1e13 offset replicate[{b}]: got={}, base={}",
            sr_off.replicates()[b],
            sr_base_off.replicates()[b]
        );
    }

    // 3d. Extreme periods_per_year = 1e-300 combined with huge excess/sd stays finite!
    let sr_ppy_tiny =
        bootstrap_sharpe_with_plan(&cbb4, &r_small, 0.6e308, 1.0e-300).expect("tiny ppy");
    let expected_ppy_tiny = expected_huge * 1.0e-150;
    assert!(
        (sr_ppy_tiny.estimate() - expected_ppy_tiny).abs() <= 1e-12 * expected_ppy_tiny.abs(),
        "tiny ppy Sharpe: got={}, expected={expected_ppy_tiny}",
        sr_ppy_tiny.estimate()
    );
}

#[test]
#[ignore = "release benchmark run explicitly during verification"]
fn benchmark_slice6b_release_timing_and_streaming_spa() {
    use std::time::Instant;

    let read_vm_hwm_kib = || -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                return rest.split_whitespace().next()?.parse::<u64>().ok();
            }
        }
        None
    };

    // 1. Streaming SPA at T = 10_000, M = 10, B = 2_000 (old materialized index matrix was 152.6 MiB).
    let t_spa = 10_000usize;
    let m_spa = 10usize;
    let b_spa = 2_000usize;
    let mut rng = SoRng::seed(202_606);
    let bench: Vec<f64> = (0..t_spa)
        .map(|_| 1.0 + 0.2 * rng.standard_normal())
        .collect();
    let losses = Mat::from_fn(t_spa, m_spa, |_, k| {
        let shift = if k == 0 {
            0.97
        } else {
            1.0 + 0.02 * (k as f64)
        };
        shift + 0.2 * rng.standard_normal()
    });
    let hwm_before = read_vm_hwm_kib().unwrap_or(0);
    let t0 = Instant::now();
    let spa = spa_test(
        &bench,
        losses.as_ref(),
        &SpaConfig {
            avg_block_len: 10.0,
            n_boot: b_spa,
            studentized: true,
            seed: 42,
        },
    )
    .expect("spa bench");
    let spa_ms = t0.elapsed().as_secs_f64() * 1e3;
    let hwm_after_spa = read_vm_hwm_kib().unwrap_or(0);
    assert!(spa.p_lower <= spa.p_consistent && spa.p_consistent <= spa.p_upper);

    // 2. Paired BlockBootstrapPlan workflow at T = 1_000, B = 2_000.
    let t_wf = 1_000usize;
    let b_wf = 2_000usize;
    let ids: Vec<i64> = (0..t_wf as i64).collect();
    let sample = Sample::new(&ids, None)
        .expect("s")
        .with_time_axis(&ids)
        .expect("ts");
    let mkt: Vec<f64> = (0..t_wf).map(|_| 0.01 * rng.standard_normal()).collect();
    let r_base: Vec<f64> = mkt
        .iter()
        .map(|&m| 0.0003 + 0.9 * m + 0.004 * rng.standard_normal())
        .collect();
    let r_enh: Vec<f64> = r_base
        .iter()
        .map(|&rb| rb + 0.0005 + 0.001 * rng.standard_normal())
        .collect();
    let x_fac = Mat::from_fn(t_wf, 2, |t, j| if j == 0 { 1.0 } else { mkt[t] });

    let t1 = Instant::now();
    let plan = BlockBootstrapPlan::circular_block(&sample.rows(), 10, b_wf, 42).expect("plan");
    let sr_diff = bootstrap_sharpe_with_plan(&plan, &r_enh, 0.0, 252.0)
        .expect("sr_e")
        .try_sub(&bootstrap_sharpe_with_plan(&plan, &r_base, 0.0, 252.0).expect("sr_b"))
        .expect("sr_diff");
    let sd_diff = bootstrap_sd_with_plan(&plan, &r_enh)
        .expect("sd_e")
        .try_sub(&bootstrap_sd_with_plan(&plan, &r_base).expect("sd_b"))
        .expect("sd_diff");
    let acf_1 = bootstrap_acf_with_plan(&plan, &r_enh, 1).expect("acf1");
    let ols_alpha = OlsModel::bootstrap_with_plan(x_fac.as_ref(), &r_enh, &plan)
        .expect("ols")
        .component(0)
        .expect("alpha");
    let wf_ms = t1.elapsed().as_secs_f64() * 1e3;
    let hwm_end = read_vm_hwm_kib().unwrap_or(0);

    eprintln!(
        "[SLICE6B_BENCH] spa_test(T={t_spa}, M={m_spa}, B={b_spa}): {spa_ms:.2} ms | VmHWM before={hwm_before} KiB after={hwm_after_spa} KiB (delta={} KiB, materialized_index_saved=156250 KiB)",
        hwm_after_spa.saturating_sub(hwm_before)
    );
    eprintln!(
        "[SLICE6B_BENCH] paired_workflow(T={t_wf}, B={b_wf}, Sharpe+SD+ACF+OLS): {wf_ms:.2} ms | sr_diff={:.4} (se={:.4}) | sd_diff={:.6} | acf1={:.4} | alpha={:.6} | VmHWM_end={hwm_end} KiB",
        sr_diff.estimate(),
        sr_diff.std_error(),
        sd_diff.estimate(),
        acf_1.estimate(),
        ols_alpha.estimate()
    );
}
