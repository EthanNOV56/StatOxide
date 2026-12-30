//! Layer-1 benchmark suite for `so-infer` (including explicit `RowMajor` + `ColMajor` layouts).

use std::hint::black_box;

use indexmap::IndexMap;
use so_core::{HacKernel, MissingPolicy, OwnedColumn, SoRng, Table, Weights};
use so_infer::{
    BootstrapCiMethod, BootstrapEstimate, BootstrapJointEstimate, COMPARISON_SCHEMA_VERSION,
    ContrastKind, DataGridOptions, Estimate, EstimateVec, GridMode, GridValue, HacSpec,
    HypothesisOptions, InferenceRequest, InferenceStatus, InferenceVcov, PostOptions,
    PosteriorEstimate, ResamplingPlan, ResamplingScheme, RubinConfig, RubinPool, Sample, SlopeKind,
    TwoWayPsdPolicy, VariableShift, avg_comparisons, avg_predictions, avg_slopes,
    compare_inference, datagrid, ess_bulk_chains, ess_tail_chains, hdi_samples, hypotheses,
    mcse_mean_chains, r_hat_chains, weighted_mean_estimate,
};
use so_linalg::{Col, Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major, max_asymmetry};
use so_reg::{GlmConfig, GlmFamily, GlmFit, GlmLink, GlmModel};

use crate::harness::{BenchCaseResult, RunConfig, matches_filter, run_case};

const CRATE_NAME: &str = "so-infer";
const BENCH_NAME: &str = "infer_kernels";

fn bench_estimate_compose_hc0_cr0(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_clusters) = if cfg.quick {
        (4_000, 100)
    } else {
        (25_000, 500)
    };
    let mut rng = SoRng::seed(101);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i % n_clusters) as i64).collect();
    let scale = 1.0 / (n as f64);
    let ca: Vec<f64> = (0..n).map(|_| rng.standard_normal() * scale).collect();
    let cb: Vec<f64> = (0..n)
        .map(|i| 0.6 * ca[i] + 0.8 * rng.standard_normal() * scale)
        .collect();
    let cm: Vec<f64> = (0..n)
        .map(|_| 0.4 * rng.standard_normal() * scale)
        .collect();

    let a_val = 2.0_f64;
    let b_val = 4.5_f64;
    let m_val = 3.0_f64;
    let lift_val = (b_val - a_val) / m_val;

    // Exact delta-method HC0 variance for lift = (b - a) / m.
    let mut exact_hc0 = 0.0_f64;
    let mut cluster_sums = vec![0.0_f64; n_clusters];
    for (i, ((&cai, &cbi), &cmi)) in ca.iter().zip(cb.iter()).zip(cm.iter()).enumerate() {
        let d_i = (cbi - cai) / m_val - (lift_val / m_val) * cmi;
        exact_hc0 += d_i * d_i;
        cluster_sums[i % n_clusters] += d_i;
    }
    let exact_cr0: f64 = cluster_sums.iter().map(|&s| s * s).sum();

    let sample = Sample::new(&ids, Some(&clusters)).map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let a = Estimate::from_contributions(&rows, a_val, &ca, "a").map_err(|e| e.to_string())?;
    let b = Estimate::from_contributions(&rows, b_val, &cb, "b").map_err(|e| e.to_string())?;
    let m = Estimate::from_contributions(&rows, m_val, &cm, "m").map_err(|e| e.to_string())?;

    let hc0_req = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0_req = InferenceRequest::new(InferenceVcov::Cr0);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "estimate_compose_hc0_cr0",
        warmup,
        iters,
        || {
            let diff = b.try_sub(&a).map_err(|e| e.to_string())?;
            let lift = diff.try_div(&m).map_err(|e| e.to_string())?;
            let inf_hc0 = lift.infer(&hc0_req).map_err(|e| e.to_string())?;
            let inf_cr0 = lift.infer(&cr0_req).map_err(|e| e.to_string())?;
            if inf_hc0.status != InferenceStatus::Ok || inf_cr0.status != InferenceStatus::Ok {
                return Err("unexpected non-Ok inference status".to_owned());
            }
            let se_hc0 = inf_hc0
                .std_error
                .ok_or_else(|| "missing HC0 std_error".to_owned())?;
            let se_cr0 = inf_cr0
                .std_error
                .ok_or_else(|| "missing CR0 std_error".to_owned())?;
            let err_hc0 = (se_hc0 * se_hc0 - exact_hc0).abs();
            let err_cr0 = (se_cr0 * se_cr0 - exact_cr0).abs();
            let max_err = err_hc0.max(err_cr0);
            if !max_err.is_finite() || max_err > 1e-12 {
                return Err(format!(
                    "estimate_compose_hc0_cr0 accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_estimate_hac_newey_west(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let t_len = if cfg.quick { 2_000 } else { 10_000 };
    let lags = 8_usize;
    let mut rng = SoRng::seed(202);
    let ids: Vec<i64> = (0..t_len).map(|i| (i as i64) + 1).collect();
    let ts: Vec<i64> = (0..t_len).map(|i| i as i64).collect();
    let scale = 1.0 / (t_len as f64);
    let mut contrib = Vec::with_capacity(t_len);
    let mut prev = 0.0_f64;
    for _ in 0..t_len {
        prev = 0.65 * prev + rng.standard_normal();
        contrib.push(prev * scale);
    }

    // Exact Bartlett Newey-West variance for fixed lags.
    let mut exact_var: f64 = contrib.iter().map(|&c| c * c).sum();
    for lag in 1..=lags {
        let w = 1.0 - (lag as f64) / ((lags + 1) as f64);
        let cov: f64 = contrib
            .iter()
            .skip(lag)
            .zip(contrib.iter())
            .map(|(&ct, &cl)| ct * cl)
            .sum();
        exact_var += 2.0 * w * cov;
    }

    let sample = Sample::new(&ids, None)
        .map_err(|e| e.to_string())?
        .with_time_axis(&ts)
        .map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let est = Estimate::from_contributions(&rows, 1.25, &contrib, "mean:ar1")
        .map_err(|e| e.to_string())?;
    let req_fixed = InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(lags)));
    let req_auto = InferenceRequest::new(InferenceVcov::Hac(HacSpec::andrews(HacKernel::Bartlett)));
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "estimate_hac_newey_west",
        warmup,
        iters,
        || {
            let inf_fixed = est
                .infer(black_box(&req_fixed))
                .map_err(|e| e.to_string())?;
            let inf_auto = est.infer(black_box(&req_auto)).map_err(|e| e.to_string())?;
            let se_fixed = inf_fixed
                .std_error
                .ok_or_else(|| "missing HAC fixed std_error".to_owned())?;
            let se_auto = inf_auto
                .std_error
                .ok_or_else(|| "missing HAC auto std_error".to_owned())?;
            let err = (se_fixed * se_fixed - exact_var).abs();
            if !se_auto.is_finite() || se_auto <= 0.0 || !err.is_finite() || err > 1e-12 {
                return Err(format!(
                    "estimate_hac_newey_west accuracy failed: err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_estimate_driscoll_kraay(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_units, t_periods) = if cfg.quick { (20, 100) } else { (50, 200) };
    let n = n_units * t_periods;
    let lags = 4_usize;
    let mut rng = SoRng::seed(303);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let mut ts = Vec::with_capacity(n);
    let mut contrib = Vec::with_capacity(n);
    let mut period_sums = vec![0.0_f64; t_periods];
    let scale = 1.0 / (n as f64);

    let mut common = vec![0.0_f64; t_periods];
    let mut prev = 0.0_f64;
    for c in &mut common {
        prev = 0.6 * prev + rng.standard_normal();
        *c = prev;
    }

    for u in 0..n_units {
        for (t, &ct) in common.iter().enumerate() {
            ts.push(t as i64);
            let val = (0.7 * ct + 0.7 * rng.standard_normal() + 0.01 * (u as f64)) * scale;
            contrib.push(val);
            period_sums[t] += val;
        }
    }

    let mut exact_var: f64 = period_sums.iter().map(|&s| s * s).sum();
    for lag in 1..=lags {
        let w = 1.0 - (lag as f64) / ((lags + 1) as f64);
        let cov: f64 = period_sums
            .iter()
            .skip(lag)
            .zip(period_sums.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        exact_var += 2.0 * w * cov;
    }

    let sample = Sample::new(&ids, None)
        .map_err(|e| e.to_string())?
        .with_time_axis(&ts)
        .map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let est = Estimate::from_contributions(&rows, 0.75, &contrib, "panel:dk")
        .map_err(|e| e.to_string())?;
    let req = InferenceRequest::new(InferenceVcov::DriscollKraay(HacSpec::newey_west(lags)));
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "estimate_driscoll_kraay",
        warmup,
        iters,
        || {
            let inf = est.infer(black_box(&req)).map_err(|e| e.to_string())?;
            let se = inf
                .std_error
                .ok_or_else(|| "missing Driscoll-Kraay std_error".to_owned())?;
            let err = (se * se - exact_var).abs();
            if !err.is_finite() || err > 1e-12 {
                return Err(format!(
                    "estimate_driscoll_kraay accuracy failed: err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_resampling_cluster_bca(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_clusters, n_reps) = if cfg.quick {
        (2_000, 50, 199)
    } else {
        (8_000, 100, 799)
    };
    let mut rng = SoRng::seed(404);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i % n_clusters) as i64).collect();
    let cluster_eff: Vec<f64> = (0..n_clusters)
        .map(|_| 0.4 * rng.standard_normal())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 + cluster_eff[i % n_clusters] + rng.standard_normal())
        .collect();

    let total_sum: f64 = y.iter().sum();
    let point_mean = total_sum / (n as f64);

    let sample = Sample::new(&ids, Some(&clusters)).map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let plan = ResamplingPlan::one_way_cluster(&rows, n_reps, 777).map_err(|e| e.to_string())?;

    // Exact cluster delete-1 jackknife means for BCa acceleration.
    let mut jackknife_loo = Vec::with_capacity(n_clusters);
    for c in 0..n_clusters {
        let members = plan
            .cluster_members(c)
            .ok_or_else(|| format!("missing cluster members for cluster {c}"))?;
        let c_sum: f64 = members.iter().map(|&idx| y[idx]).sum();
        let rem_n = n - members.len();
        jackknife_loo.push((total_sum - c_sum) / (rem_n as f64));
    }

    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "resampling_cluster_bca",
        warmup,
        iters,
        || {
            let mut counts = vec![0_u32; n];
            let mut boot_vals = Vec::with_capacity(n_reps);
            for b in 0..n_reps {
                let total_m = plan
                    .draw_replicate_multiplicities(b, &mut counts)
                    .map_err(|e| e.to_string())?;
                let weighted_sum: f64 = counts
                    .iter()
                    .zip(y.iter())
                    .map(|(&w, &yi)| (w as f64) * yi)
                    .sum();
                boot_vals.push(weighted_sum / (total_m as f64));
            }
            let boot = BootstrapEstimate::from_replicates(
                plan.clone(),
                point_mean,
                boot_vals,
                Some(jackknife_loo.clone()),
            )
            .map_err(|e| e.to_string())?;
            let ci = boot
                .ci(BootstrapCiMethod::Bca, 0.05)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "missing BCa confidence interval".to_owned())?;
            let se = boot.std_error();
            let err = (boot.replicate_mean() - point_mean).abs();
            if !se.is_finite() || se <= 0.0 || !(ci.lower < point_mean && point_mean < ci.upper) {
                return Err(format!(
                    "resampling_cluster_bca sanity failed: se={se}, ci=[{}, {}], est={point_mean}",
                    ci.lower, ci.upper
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_posterior_rhat_ess(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_chains = 4_usize;
    let n_draws = if cfg.quick { 500 } else { 2_000 };
    let mut rng = SoRng::seed(505);
    let mut chains = Vec::with_capacity(n_chains);
    let mut flat = Vec::with_capacity(n_chains * n_draws);
    for _ in 0..n_chains {
        let mut chain = Vec::with_capacity(n_draws);
        let mut cur = rng.standard_normal();
        for _ in 0..n_draws {
            cur = 0.5 * cur + 0.866_025_403_784_438_6 * rng.standard_normal();
            chain.push(cur);
            flat.push(cur);
        }
        chains.push(chain);
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "posterior_rhat_ess",
        warmup,
        iters,
        || {
            let rhat = r_hat_chains(black_box(&chains)).map_err(|e| e.to_string())?;
            let ess_b = ess_bulk_chains(black_box(&chains)).map_err(|e| e.to_string())?;
            let ess_t = ess_tail_chains(black_box(&chains)).map_err(|e| e.to_string())?;
            let mcse = mcse_mean_chains(black_box(&chains)).map_err(|e| e.to_string())?;
            let (hdi_lo, hdi_hi) =
                hdi_samples(black_box(&flat), 0.94).map_err(|e| e.to_string())?;
            let err = (rhat - 1.0).abs();
            if !rhat.is_finite()
                || !ess_b.is_finite()
                || !ess_t.is_finite()
                || !mcse.is_finite()
                || !hdi_lo.is_finite()
                || !hdi_hi.is_finite()
                || hdi_lo >= hdi_hi
                || err > 0.15
            {
                return Err(format!(
                    "posterior_rhat_ess sanity failed: rhat={rhat}, ess_b={ess_b}, ess_t={ess_t}"
                ));
            }
            Ok(Some(err))
        },
    )
}

struct JointBootstrapFixture {
    plan: ResamplingPlan,
    estimates: Vec<f64>,
    reps_rm: Vec<f64>,
    reps_cm: Vec<f64>,
}

fn make_joint_bootstrap_fixture(n_reps: usize, p: usize) -> Result<JointBootstrapFixture, String> {
    let ids: Vec<i64> = (0..64_i64).map(|i| i + 1).collect();
    let sample = Sample::new(&ids, None).map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let plan = ResamplingPlan::new(&rows, ResamplingScheme::IidUnits, n_reps, 707)
        .map_err(|e| e.to_string())?;

    let mut rng = SoRng::seed(707);
    let estimates: Vec<f64> = (0..p).map(|j| 0.5 + 0.1 * (j as f64)).collect();
    let mut reps_rm = vec![0.0_f64; n_reps * p];
    for b in 0..n_reps {
        let common = 0.25 * rng.standard_normal();
        let row_base = b * p;
        for (j, &est_j) in estimates.iter().enumerate() {
            reps_rm[row_base + j] = est_j + common + 0.15 * rng.standard_normal();
        }
    }
    let mut reps_cm = vec![0.0_f64; n_reps * p];
    for j in 0..p {
        let col_base = j * n_reps;
        for b in 0..n_reps {
            reps_cm[col_base + b] = reps_rm[b * p + j];
        }
    }
    Ok(JointBootstrapFixture {
        plan,
        estimates,
        reps_rm,
        reps_cm,
    })
}

fn bench_joint_bootstrap_vcov_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n_reps, p) = if cfg.quick { (400, 12) } else { (1_500, 24) };
    let JointBootstrapFixture {
        plan,
        estimates,
        reps_rm,
        reps_cm: _,
    } = make_joint_bootstrap_fixture(n_reps, p)?;
    let reps_row = mat_ref_row_major(&reps_rm, n_reps, p).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "joint_bootstrap_vcov_row_major",
        warmup,
        iters,
        || {
            let flat = mat_to_row_major(black_box(reps_row));
            let joint = BootstrapJointEstimate::from_replicates(
                plan.clone(),
                estimates.clone(),
                flat,
                None,
                None,
            )
            .map_err(|e| e.to_string())?;
            let vcov = joint.vcov();
            let ses = joint.std_errors();
            let asym = max_asymmetry(vcov.as_ref()).map_err(|e| e.to_string())?;
            let diag_err = ses
                .iter()
                .enumerate()
                .map(|(j, &se)| (vcov[(j, j)].sqrt() - se).abs())
                .fold(0.0_f64, f64::max);
            let max_err = asym.max(diag_err);
            if !max_err.is_finite() || max_err > 1e-12 {
                return Err(format!(
                    "joint_bootstrap_vcov_row_major failed: asym={asym:.3e}, diag_err={diag_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_joint_bootstrap_vcov_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n_reps, p) = if cfg.quick { (400, 12) } else { (1_500, 24) };
    let JointBootstrapFixture {
        plan,
        estimates,
        reps_rm,
        reps_cm,
    } = make_joint_bootstrap_fixture(n_reps, p)?;
    let reps_col = mat_ref_col_major(&reps_cm, n_reps, p).map_err(|e| e.to_string())?;
    let ref_joint = BootstrapJointEstimate::from_replicates(
        plan.clone(),
        estimates.clone(),
        reps_rm,
        None,
        None,
    )
    .map_err(|e| e.to_string())?;
    let vcov_ref = ref_joint.vcov();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "joint_bootstrap_vcov_col_major",
        warmup,
        iters,
        || {
            let flat = mat_to_row_major(black_box(reps_col));
            let joint = BootstrapJointEstimate::from_replicates(
                plan.clone(),
                estimates.clone(),
                flat,
                None,
                None,
            )
            .map_err(|e| e.to_string())?;
            let vcov = joint.vcov();
            let mut max_diff = 0.0_f64;
            for j in 0..p {
                for i in 0..p {
                    max_diff = max_diff.max((vcov[(i, j)] - vcov_ref[(i, j)]).abs());
                }
            }
            if !max_diff.is_finite() || max_diff > 1e-12 {
                return Err(format!(
                    "joint_bootstrap_vcov_col_major layout drift: max_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn make_posterior_matrix_fixture(n_chains: usize, n_draws: usize) -> (Vec<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(808);
    let mut draws_rm = vec![0.0_f64; n_chains * n_draws];
    for c in 0..n_chains {
        let mut cur = rng.standard_normal();
        let row_base = c * n_draws;
        for d in 0..n_draws {
            cur = 0.5 * cur + 0.866_025_403_784_438_6 * rng.standard_normal();
            draws_rm[row_base + d] = cur;
        }
    }
    let mut draws_cm = vec![0.0_f64; n_chains * n_draws];
    for d in 0..n_draws {
        let col_base = d * n_chains;
        for c in 0..n_chains {
            draws_cm[col_base + c] = draws_rm[c * n_draws + d];
        }
    }
    (draws_rm, draws_cm)
}

fn bench_posterior_matrix_diag_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n_chains = 4_usize;
    let n_draws = if cfg.quick { 500 } else { 2_000 };
    let (draws_rm, _draws_cm) = make_posterior_matrix_fixture(n_chains, n_draws);
    let draws_row = mat_ref_row_major(&draws_rm, n_chains, n_draws).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "posterior_matrix_diag_row_major",
        warmup,
        iters,
        || {
            let view = black_box(draws_row);
            let slice = view
                .try_as_row_major_slice()
                .ok_or_else(|| "expected contiguous row-major posterior slice".to_owned())?;
            let rhat = PosteriorEstimate::r_hat_matrix(slice, n_chains, n_draws)
                .map_err(|e| e.to_string())?;
            let ess_b = PosteriorEstimate::ess_bulk_matrix(slice, n_chains, n_draws)
                .map_err(|e| e.to_string())?;
            let ess_t = PosteriorEstimate::ess_tail_matrix(slice, n_chains, n_draws)
                .map_err(|e| e.to_string())?;
            let mcse = PosteriorEstimate::mcse_mean_matrix(slice, n_chains, n_draws)
                .map_err(|e| e.to_string())?;
            let err = (rhat - 1.0).abs();
            if !rhat.is_finite()
                || !ess_b.is_finite()
                || ess_b <= 0.0
                || !ess_t.is_finite()
                || ess_t <= 0.0
                || !mcse.is_finite()
                || mcse <= 0.0
                || err > 0.15
            {
                return Err(format!(
                    "posterior_matrix_diag_row_major sanity failed: rhat={rhat}, ess_b={ess_b}, ess_t={ess_t}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_posterior_matrix_diag_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n_chains = 4_usize;
    let n_draws = if cfg.quick { 500 } else { 2_000 };
    let (draws_rm, draws_cm) = make_posterior_matrix_fixture(n_chains, n_draws);
    let draws_col = mat_ref_col_major(&draws_cm, n_chains, n_draws).map_err(|e| e.to_string())?;
    let rhat_ref =
        PosteriorEstimate::r_hat_matrix(&draws_rm, n_chains, n_draws).map_err(|e| e.to_string())?;
    let ess_b_ref = PosteriorEstimate::ess_bulk_matrix(&draws_rm, n_chains, n_draws)
        .map_err(|e| e.to_string())?;
    let ess_t_ref = PosteriorEstimate::ess_tail_matrix(&draws_rm, n_chains, n_draws)
        .map_err(|e| e.to_string())?;
    let mcse_ref = PosteriorEstimate::mcse_mean_matrix(&draws_rm, n_chains, n_draws)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "posterior_matrix_diag_col_major",
        warmup,
        iters,
        || {
            let flat = mat_to_row_major(black_box(draws_col));
            let rhat = PosteriorEstimate::r_hat_matrix(&flat, n_chains, n_draws)
                .map_err(|e| e.to_string())?;
            let ess_b = PosteriorEstimate::ess_bulk_matrix(&flat, n_chains, n_draws)
                .map_err(|e| e.to_string())?;
            let ess_t = PosteriorEstimate::ess_tail_matrix(&flat, n_chains, n_draws)
                .map_err(|e| e.to_string())?;
            let mcse = PosteriorEstimate::mcse_mean_matrix(&flat, n_chains, n_draws)
                .map_err(|e| e.to_string())?;
            let max_err = (rhat - rhat_ref)
                .abs()
                .max((ess_b - ess_b_ref).abs())
                .max((ess_t - ess_t_ref).abs())
                .max((mcse - mcse_ref).abs());
            if !max_err.is_finite() || max_err > 1e-12 {
                return Err(format!(
                    "posterior_matrix_diag_col_major layout drift: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_weighted_mean_estimate(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_clusters) = if cfg.quick {
        (4_000, 100)
    } else {
        (25_000, 500)
    };
    let mut rng = SoRng::seed(909);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i % n_clusters) as i64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 3.5 + 0.2 * ((i % 7) as f64) + rng.standard_normal())
        .collect();
    let w_raw: Vec<f64> = (0..n)
        .map(|i| 0.5 + 2.0 * (((i * 13) % 17) as f64) / 16.0)
        .collect();
    let w_sum: f64 = w_raw.iter().sum();
    let exact_mean: f64 = w_raw
        .iter()
        .zip(y.iter())
        .map(|(&wi, &yi)| wi * yi)
        .sum::<f64>()
        / w_sum;
    let mut exact_hc0 = 0.0_f64;
    let mut cluster_sums = vec![0.0_f64; n_clusters];
    for (i, (&wi, &yi)) in w_raw.iter().zip(y.iter()).enumerate() {
        let ci = (wi / w_sum) * (yi - exact_mean);
        exact_hc0 += ci * ci;
        cluster_sums[i % n_clusters] += ci;
    }
    let exact_cr0: f64 = cluster_sums.iter().map(|&s| s * s).sum();

    let sample = Sample::new(&ids, Some(&clusters)).map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let weights = Weights::Sampling(w_raw);
    let req_hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let req_cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "weighted_mean_estimate",
        warmup,
        iters,
        || {
            let est = weighted_mean_estimate(
                black_box(&rows),
                black_box(&y),
                black_box(&weights),
                MissingPolicy::Raise,
            )
            .map_err(|e| e.to_string())?;
            let inf_hc0 = est.infer(&req_hc0).map_err(|e| e.to_string())?;
            let inf_cr0 = est.infer(&req_cr0).map_err(|e| e.to_string())?;
            let se_hc0 = inf_hc0
                .std_error
                .ok_or_else(|| "missing weighted_mean HC0 std_error".to_owned())?;
            let se_cr0 = inf_cr0
                .std_error
                .ok_or_else(|| "missing weighted_mean CR0 std_error".to_owned())?;
            let max_err = (est.value() - exact_mean)
                .abs()
                .max((se_hc0 * se_hc0 - exact_hc0).abs())
                .max((se_cr0 * se_cr0 - exact_cr0).abs());
            if !max_err.is_finite() || max_err > 1e-11 {
                return Err(format!(
                    "weighted_mean_estimate accuracy failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn make_post_glm_fixture(n: usize) -> Result<(Table, GlmFit), String> {
    let mut rng = SoRng::seed(1206);
    let mut treat = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i % 2 == 0 { 0.0 } else { 1.0 };
        let xi = 0.5 * rng.standard_normal() + 1.0;
        let zi = rng.standard_normal();
        let eta = -0.6 + 0.7 * t + 0.5 * xi - 0.3 * zi + 0.25 * t * xi;
        let p = 1.0 / (1.0 + (-eta).exp());
        let yi = if rng.next_f64() < p { 1.0 } else { 0.0 };
        treat.push(t);
        x.push(xi);
        z.push(zi);
        y.push(yi);
    }
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("treat", OwnedColumn::F64(treat)),
        ("x", OwnedColumn::F64(x)),
        ("z", OwnedColumn::F64(z)),
    ])
    .map_err(|e| e.to_string())?;
    let cfg = GlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    let fit = GlmModel::fit_formula(
        "y ~ treat * x + z",
        &table.as_view(),
        MissingPolicy::Raise,
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    Ok((table, fit))
}

fn bench_post_avg_predictions(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_000 } else { 20_000 };
    let (table, fit) = make_post_glm_fixture(n)?;
    let view = table.as_view();
    let opts = PostOptions::new();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "post_avg_predictions",
        warmup,
        iters,
        || {
            let res = avg_predictions(black_box(&fit), black_box(&view), black_box(&opts))
                .map_err(|e| e.to_string())?;
            let est = res.estimates[0];
            let se = res.rows[0].std_error;
            if !est.is_finite() || !(0.0 < est && est < 1.0) || !se.is_finite() || se <= 0.0 {
                return Err(format!("post_avg_predictions invalid: est={est}, se={se}"));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_post_avg_comparisons(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_000 } else { 20_000 };
    let (table, fit) = make_post_glm_fixture(n)?;
    let view = table.as_view();
    let shift = VariableShift::Values(0.0, 1.0);
    let contrast = ContrastKind::Difference;
    let opts = PostOptions::new();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "post_avg_comparisons",
        warmup,
        iters,
        || {
            let res = avg_comparisons(
                black_box(&fit),
                black_box(&view),
                "treat",
                black_box(&shift),
                black_box(&contrast),
                black_box(&opts),
            )
            .map_err(|e| e.to_string())?;
            let est = res.estimates[0];
            let se = res.rows[0].std_error;
            if !est.is_finite() || !se.is_finite() || se <= 0.0 {
                return Err(format!("post_avg_comparisons invalid: est={est}, se={se}"));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_post_avg_slopes(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_000 } else { 20_000 };
    let (table, fit) = make_post_glm_fixture(n)?;
    let view = table.as_view();
    let opts = PostOptions::new();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "post_avg_slopes",
        warmup,
        iters,
        || {
            let res = avg_slopes(
                black_box(&fit),
                black_box(&view),
                "x",
                SlopeKind::DyDx,
                black_box(&opts),
            )
            .map_err(|e| e.to_string())?;
            let est = res.estimates[0];
            let se = res.rows[0].std_error;
            if !est.is_finite() || !se.is_finite() || se <= 0.0 {
                return Err(format!("post_avg_slopes invalid: est={est}, se={se}"));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_post_hypotheses(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (table, fit) = make_post_glm_fixture(2_000)?;
    let _ = table;
    let exprs = ["treat + 2 * treat:x = 0", "exp(x) - 1 = 0", "treat / x = 0"];
    let opts = HypothesisOptions::new().with_equivalence(-3.0, 3.0);
    let (warmup, iters) = if cfg.quick { (3, 15) } else { (5, 50) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "post_hypotheses",
        warmup,
        iters,
        || {
            let res = hypotheses(black_box(&fit), black_box(&exprs), black_box(&opts))
                .map_err(|e| e.to_string())?;
            if res.rows.len() != 3 || !res.joint.statistic.is_finite() || res.joint.statistic < 0.0
            {
                return Err(format!(
                    "post_hypotheses invalid: joint={}",
                    res.joint.statistic
                ));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_post_datagrid(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_000 } else { 20_000 };
    let (table, _fit) = make_post_glm_fixture(n)?;
    let view = table.as_view();
    let mut overrides = IndexMap::new();
    overrides.insert("treat".to_owned(), GridValue::F64(vec![0.0, 1.0]));
    overrides.insert("x".to_owned(), GridValue::F64(vec![0.0, 1.0, 2.0]));
    let opts = DataGridOptions::new().with_mode(GridMode::MeanOrMode);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "post_datagrid",
        warmup,
        iters,
        || {
            let res = datagrid(black_box(&view), black_box(&overrides), black_box(&opts))
                .map_err(|e| e.to_string())?;
            if res.table.nrows() != 6 {
                return Err(format!(
                    "post_datagrid expected 6 rows, got {}",
                    res.table.nrows()
                ));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_estimate_vec_vcov_two_way_cluster(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, g1, g2, k) = if cfg.quick {
        (4_000, 50, 40, 6)
    } else {
        (25_000, 120, 80, 10)
    };
    let mut rng = SoRng::seed(1401);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let c1: Vec<i64> = (0..n).map(|i| (i % g1) as i64).collect();
    let c2: Vec<i64> = (0..n).map(|i| ((i * 7 + i / g1) % g2) as i64).collect();
    let sample = Sample::new(&ids, Some(&c1))
        .map_err(|e| e.to_string())?
        .with_second_cluster(&c2)
        .map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let scale = 1.0 / (n as f64);

    let mut ests = Vec::with_capacity(k);
    for j in 0..k {
        let u1: Vec<f64> = (0..g1).map(|_| 0.4 * rng.standard_normal()).collect();
        let u2: Vec<f64> = (0..g2).map(|_| 0.3 * rng.standard_normal()).collect();
        let c: Vec<f64> = (0..n)
            .map(|i| (u1[c1[i] as usize] + u2[c2[i] as usize] + rng.standard_normal()) * scale)
            .collect();
        ests.push(
            Estimate::from_contributions(&rows, 0.5 + 0.1 * (j as f64), &c, format!("p{j}"))
                .map_err(|e| e.to_string())?,
        );
    }
    let ev = EstimateVec::new(ests).map_err(|e| e.to_string())?;
    let req = InferenceRequest::new(InferenceVcov::TwoWayCluster)
        .with_psd_policy(TwoWayPsdPolicy::ClipZero);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "estimate_vec_vcov_two_way_cluster",
        warmup,
        iters,
        || {
            let rep = ev
                .vcov_with_policy(
                    black_box(InferenceVcov::TwoWayCluster),
                    TwoWayPsdPolicy::ClipZero,
                )
                .map_err(|e| e.to_string())?;
            let wald = ev
                .joint_wald(black_box(&req), None)
                .map_err(|e| e.to_string())?;
            let asym = max_asymmetry(rep.vcov.as_ref()).map_err(|e| e.to_string())?;
            if wald.status != InferenceStatus::Ok || !asym.is_finite() || asym > 1e-12 {
                return Err(format!(
                    "estimate_vec_vcov_two_way_cluster invalid: status={:?}, asym={asym:.3e}",
                    wald.status
                ));
            }
            Ok(Some(asym))
        },
    )
}

fn bench_estimate_vec_simultaneous_ci(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, k, n_draws) = if cfg.quick {
        (2_000, 8, 2_000)
    } else {
        (10_000, 16, 10_000)
    };
    let mut rng = SoRng::seed(1402);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let sample = Sample::new(&ids, None).map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let scale = 1.0 / (n as f64);
    let common: Vec<f64> = (0..n).map(|_| 0.5 * rng.standard_normal()).collect();

    let mut ests = Vec::with_capacity(k);
    for j in 0..k {
        let c: Vec<f64> = (0..n)
            .map(|i| (common[i] + 0.8 * rng.standard_normal()) * scale)
            .collect();
        ests.push(
            Estimate::from_contributions(&rows, 0.25 * (j as f64), &c, format!("c{j}"))
                .map_err(|e| e.to_string())?,
        );
    }
    let ev = EstimateVec::new(ests).map_err(|e| e.to_string())?;
    let req = InferenceRequest::new(InferenceVcov::Hc0);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "estimate_vec_simultaneous_ci",
        warmup,
        iters,
        || {
            let res = ev
                .simultaneous_ci(black_box(&req), n_draws, 42)
                .map_err(|e| e.to_string())?;
            let crit = res
                .crit_value
                .ok_or_else(|| "missing simultaneous crit_value".to_owned())?;
            if res.status != InferenceStatus::Ok
                || !crit.is_finite()
                || crit < res.pointwise_crit_value - 0.05
                || crit > res.bonferroni_crit_value + 0.05
            {
                return Err(format!(
                    "estimate_vec_simultaneous_ci invalid: crit={crit}, pw={}, bonf={}",
                    res.pointwise_crit_value, res.bonferroni_crit_value
                ));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_compare_inference_multi_design(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, g1, g2) = if cfg.quick {
        (4_000, 50, 40)
    } else {
        (25_000, 120, 80)
    };
    let mut rng = SoRng::seed(1403);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let c1: Vec<i64> = (0..n).map(|i| (i % g1) as i64).collect();
    let c2: Vec<i64> = (0..n).map(|i| ((i * 7 + i / g1) % g2) as i64).collect();
    let sample = Sample::new(&ids, Some(&c1))
        .map_err(|e| e.to_string())?
        .with_second_cluster(&c2)
        .map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let scale = 1.0 / (n as f64);

    let u1: Vec<f64> = (0..g1).map(|_| 0.4 * rng.standard_normal()).collect();
    let u2: Vec<f64> = (0..g2).map(|_| 0.3 * rng.standard_normal()).collect();
    let c: Vec<f64> = (0..n)
        .map(|i| (u1[c1[i] as usize] + u2[c2[i] as usize] + rng.standard_normal()) * scale)
        .collect();
    let est = Estimate::from_contributions(&rows, 1.25, &c, "theta").map_err(|e| e.to_string())?;
    let requests = [
        InferenceRequest::new(InferenceVcov::Hc0),
        InferenceRequest::new(InferenceVcov::Cr0),
        InferenceRequest::new(InferenceVcov::TwoWayCluster)
            .with_psd_policy(TwoWayPsdPolicy::ClipZero),
    ];
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "compare_inference_multi_design",
        warmup,
        iters,
        || {
            let cmp = compare_inference(black_box(&est), black_box(&requests), None, None)
                .map_err(|e| e.to_string())?;
            if cmp.schema_version != COMPARISON_SCHEMA_VERSION || cmp.entries.len() != 3 {
                return Err(format!(
                    "compare_inference_multi_design invalid: schema={}, entries={}",
                    cmp.schema_version,
                    cmp.entries.len()
                ));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_rubin_pool_m20_p50(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (m, p) = if cfg.quick { (10, 20) } else { (20, 50) };
    let mut rng = SoRng::seed(1501);
    let mut q_vecs = Vec::with_capacity(m);
    let mut u_mats = Vec::with_capacity(m);
    let mut q_scalar = Vec::with_capacity(m);
    let mut u_scalar = Vec::with_capacity(m);
    let mut d2_stats = Vec::with_capacity(m);

    for l in 0..m {
        let shift = 0.02 * ((l as f64) - 0.5 * (m as f64));
        let q = Col::from_fn(p, |j| {
            0.5 + 0.05 * (j as f64) + shift + 0.04 * rng.standard_normal()
        });
        let mut u = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            u[(i, i)] = 0.04 + 0.002 * ((i % 7) as f64);
            if i + 1 < p {
                u[(i, i + 1)] = 0.005;
                u[(i + 1, i)] = 0.005;
            }
        }
        q_scalar.push(q[0]);
        u_scalar.push(u[(0, 0)]);
        d2_stats.push((p as f64) * (1.8 + 0.1 * rng.standard_normal().abs()));
        q_vecs.push(q);
        u_mats.push(u);
    }

    // Dual-layout contrast matrix (RowMajor + ColMajor) for D1 contrast parity.
    let mut c_rm = vec![0.0_f64; 2 * p];
    c_rm[0] = 1.0;
    c_rm[1] = -1.0;
    c_rm[p + 2] = 1.0;
    let mut c_cm = vec![0.0_f64; 2 * p];
    for j in 0..p {
        c_cm[2 * j] = c_rm[j];
        c_cm[2 * j + 1] = c_rm[p + j];
    }
    let c_row = mat_ref_row_major(&c_rm, 2, p).map_err(|e| e.to_string())?;
    let c_col = mat_ref_col_major(&c_cm, 2, p).map_err(|e| e.to_string())?;
    let null = vec![0.0_f64; p];
    let rcfg = RubinConfig::new().with_df_com(Some(500.0));

    // Also prepare tiny Estimate / EstimateVec handles to cover pool_estimates & pool_estimate_vecs.
    let ids: Vec<i64> = (1..=32_i64).collect();
    let sample = Sample::new(&ids, None).map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let mut est_handles = Vec::with_capacity(3);
    let mut ev_handles = Vec::with_capacity(3);
    for l in 0..3 {
        let c1: Vec<f64> = (0..32).map(|_| rng.standard_normal() / 32.0).collect();
        let c2: Vec<f64> = (0..32).map(|_| rng.standard_normal() / 32.0).collect();
        let e1 = Estimate::from_contributions(&rows, 1.0 + 0.05 * (l as f64), &c1, "a")
            .map_err(|e| e.to_string())?;
        let e2 = Estimate::from_contributions(&rows, -0.5 + 0.03 * (l as f64), &c2, "b")
            .map_err(|e| e.to_string())?;
        est_handles.push(e1.clone());
        ev_handles.push(EstimateVec::new(vec![e1, e2]).map_err(|e| e.to_string())?);
    }
    let req_hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "rubin_pool_m20_p50",
        warmup,
        iters,
        || {
            let ps = RubinPool::pool_scalar(black_box(&q_scalar), black_box(&u_scalar), &rcfg)
                .map_err(|e| e.to_string())?;
            let pm = RubinPool::pool_multivar(black_box(&q_vecs), black_box(&u_mats), None, &rcfg)
                .map_err(|e| e.to_string())?;
            let d1 = pm.test_d1(&null).map_err(|e| e.to_string())?;
            let d1_rm = pm
                .test_d1_contrast(black_box(c_row), &[0.0, 0.0])
                .map_err(|e| e.to_string())?;
            let d1_cm = pm
                .test_d1_contrast(black_box(c_col), &[0.0, 0.0])
                .map_err(|e| e.to_string())?;
            let d2 = RubinPool::pool_d2(black_box(&d2_stats), p).map_err(|e| e.to_string())?;
            let pe = RubinPool::pool_estimates(&est_handles, &req_hc0, &rcfg)
                .map_err(|e| e.to_string())?;
            let pev = RubinPool::pool_estimate_vecs(
                &ev_handles,
                InferenceVcov::Hc0,
                TwoWayPsdPolicy::ClipZero,
                &rcfg,
            )
            .map_err(|e| e.to_string())?;
            let d2_ev = RubinPool::pool_d2_estimate_vecs(
                &ev_handles,
                &[0.0, 0.0],
                InferenceVcov::Hc0,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let ev_rep = ps.to_evidence_report("beta0");
            let diff = (d1_rm.statistic - d1_cm.statistic).abs();
            if ps.status != InferenceStatus::Ok
                || pe.status != InferenceStatus::Ok
                || pev.dim != 2
                || !d1.statistic.is_finite()
                || !d2.statistic.is_finite()
                || !d2_ev.statistic.is_finite()
                || ev_rep.verified_checks.len() != 3
                || diff > 1e-12
            {
                return Err(format!(
                    "rubin_pool_m20_p50 invariant failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [(&str, CaseFn); 19] = [
        ("estimate_compose_hc0_cr0", bench_estimate_compose_hc0_cr0),
        ("estimate_hac_newey_west", bench_estimate_hac_newey_west),
        ("estimate_driscoll_kraay", bench_estimate_driscoll_kraay),
        ("resampling_cluster_bca", bench_resampling_cluster_bca),
        ("posterior_rhat_ess", bench_posterior_rhat_ess),
        (
            "joint_bootstrap_vcov_row_major",
            bench_joint_bootstrap_vcov_row_major,
        ),
        (
            "joint_bootstrap_vcov_col_major",
            bench_joint_bootstrap_vcov_col_major,
        ),
        (
            "posterior_matrix_diag_row_major",
            bench_posterior_matrix_diag_row_major,
        ),
        (
            "posterior_matrix_diag_col_major",
            bench_posterior_matrix_diag_col_major,
        ),
        ("weighted_mean_estimate", bench_weighted_mean_estimate),
        ("post_avg_predictions", bench_post_avg_predictions),
        ("post_avg_comparisons", bench_post_avg_comparisons),
        ("post_avg_slopes", bench_post_avg_slopes),
        ("post_hypotheses", bench_post_hypotheses),
        ("post_datagrid", bench_post_datagrid),
        (
            "estimate_vec_vcov_two_way_cluster",
            bench_estimate_vec_vcov_two_way_cluster,
        ),
        (
            "estimate_vec_simultaneous_ci",
            bench_estimate_vec_simultaneous_ci,
        ),
        (
            "compare_inference_multi_design",
            bench_compare_inference_multi_design,
        ),
        ("rubin_pool_m20_p50", bench_rubin_pool_m20_p50),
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
