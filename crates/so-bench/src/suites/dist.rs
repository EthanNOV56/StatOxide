//! Layer-1 benchmark suite for `so-dist`.

use std::hint::black_box;

use so_core::SoRng;
use so_dist::{
    Beta, Bijector, Binomial, Censored, ContinuousDist, DiscreteDist, Gamma,
    GeneralizedExtremeValue, LkjCorr, Mixture, MultivariateDist, MultivariateNormal, Normal,
    Poisson, StudentT, Truncated,
};
use so_linalg::{Mat, gram_xtx};

use crate::harness::{BenchCaseResult, RunConfig, matches_filter, run_case};

const CRATE_NAME: &str = "so-dist";
const BENCH_NAME: &str = "dist_kernels";

fn bench_normal_student_t_pdf_cdf_50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let norm = Normal::new(0.5, 1.8).map_err(|e| e.to_string())?;
    let stud = StudentT::with_loc_scale(7.0, -0.3, 1.2).map_err(|e| e.to_string())?;
    let xs: Vec<f64> = (0..n)
        .map(|i| -4.5 + 9.0 * ((i as f64) / ((n - 1) as f64)))
        .collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "normal_student_t_pdf_cdf_50k",
        warmup,
        iters,
        || {
            let mut lp_sum = 0.0_f64;
            let mut max_err = 0.0_f64;
            for &x in black_box(&xs) {
                lp_sum += norm.log_pdf(x) + stud.log_pdf(x);
                let n_err = (norm.cdf(x) + norm.sf(x) - 1.0).abs();
                let t_err = (stud.cdf(x) + stud.sf(x) - 1.0).abs();
                max_err = max_err.max(n_err).max(t_err);
            }
            black_box(lp_sum);
            if !lp_sum.is_finite() || !max_err.is_finite() || max_err > 1e-12 {
                return Err(format!(
                    "normal_student_t_pdf_cdf_50k failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_gamma_beta_gev_log_pdf_50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let gamma = Gamma::new(3.5, 1.4).map_err(|e| e.to_string())?;
    let beta = Beta::new(2.5, 4.0).map_err(|e| e.to_string())?;
    let gev = GeneralizedExtremeValue::new(1.0, 2.0, 0.15).map_err(|e| e.to_string())?;

    let xg: Vec<f64> = (0..n)
        .map(|i| 0.1 + 9.9 * ((i as f64) / ((n - 1) as f64)))
        .collect();
    let xb: Vec<f64> = (0..n)
        .map(|i| 0.02 + 0.96 * ((i as f64) / ((n - 1) as f64)))
        .collect();
    let xgev: Vec<f64> = (0..n)
        .map(|i| -2.0 + 14.0 * ((i as f64) / ((n - 1) as f64)))
        .collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gamma_beta_gev_log_pdf_50k",
        warmup,
        iters,
        || {
            let mut lp_sum = 0.0_f64;
            let mut max_err = 0.0_f64;
            for ((&g, &b), &v) in black_box(&xg)
                .iter()
                .zip(black_box(&xb).iter())
                .zip(black_box(&xgev).iter())
            {
                lp_sum += gamma.log_pdf(g) + beta.log_pdf(b) + gev.log_pdf(v);
                let e_g = (gamma.cdf(g) + gamma.sf(g) - 1.0).abs();
                let e_b = (beta.cdf(b) + beta.sf(b) - 1.0).abs();
                let e_v = (gev.cdf(v) + gev.sf(v) - 1.0).abs();
                max_err = max_err.max(e_g).max(e_b).max(e_v);
            }
            black_box(lp_sum);
            if !lp_sum.is_finite() || !max_err.is_finite() || max_err > 1e-12 {
                return Err(format!(
                    "gamma_beta_gev_log_pdf_50k failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_mvn_lkj_log_pdf_d20(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (d, m_mvn, m_lkj) = if cfg.quick {
        (12, 250, 40)
    } else {
        (20, 1_000, 160)
    };
    let mut rng = SoRng::seed(303);
    let a = Mat::from_fn(d, d, |_, _| rng.standard_normal() / (d as f64).sqrt());
    let mut cov = gram_xtx(a.as_ref()).map_err(|e| e.to_string())?;
    for i in 0..d {
        cov[(i, i)] += 1.5;
    }
    let mean: Vec<f64> = (0..d).map(|j| 0.1 * (j as f64)).collect();
    let mvn = MultivariateNormal::new(mean, cov.as_ref()).map_err(|e| e.to_string())?;
    let lkj = LkjCorr::new(d, 2.0).map_err(|e| e.to_string())?;

    let mut samples_mvn = Vec::with_capacity(m_mvn);
    for _ in 0..m_mvn {
        samples_mvn.push(mvn.sample(&mut rng).map_err(|e| e.to_string())?);
    }
    let mut samples_l = Vec::with_capacity(m_lkj);
    let mut samples_r = Vec::with_capacity(m_lkj);
    for _ in 0..m_lkj {
        let l = lkj.sample_cholesky(&mut rng);
        let mut r = gram_xtx(l.as_ref().transpose()).map_err(|e| e.to_string())?;
        for i in 0..d {
            r[(i, i)] = 1.0;
        }
        samples_l.push(l);
        samples_r.push(r);
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mvn_lkj_log_pdf_d20",
        warmup,
        iters,
        || {
            let mut lp_sum = 0.0_f64;
            for v in black_box(&samples_mvn) {
                let lp = mvn.log_pdf(v).map_err(|e| e.to_string())?;
                if !lp.is_finite() {
                    return Err("mvn_lkj_log_pdf_d20: non-finite MVN log_pdf".to_owned());
                }
                lp_sum += lp;
            }
            let mut max_jac_err = 0.0_f64;
            for (l, r) in black_box(&samples_l)
                .iter()
                .zip(black_box(&samples_r).iter())
            {
                let lp_r = lkj.log_pdf_mat(r.as_ref()).map_err(|e| e.to_string())?;
                let lp_l = lkj
                    .log_pdf_cholesky(l.as_ref())
                    .map_err(|e| e.to_string())?;
                // Exact change-of-variables identity: ln p_L(L) = ln p_R(L L^T) + sum_{i=1}^{d-1} (d - 1 - i) ln L_{ii}.
                let mut jac = 0.0_f64;
                for i in 1..d {
                    jac += ((d - 1 - i) as f64) * l[(i, i)].ln();
                }
                let diff = (lp_l - (lp_r + jac)).abs();
                max_jac_err = max_jac_err.max(diff);
                lp_sum += lp_r + lp_l;
            }
            black_box(lp_sum);
            if !lp_sum.is_finite() || !max_jac_err.is_finite() || max_jac_err > 1e-9 {
                return Err(format!(
                    "mvn_lkj_log_pdf_d20 failed: max_jac_err={max_jac_err:.3e}"
                ));
            }
            Ok(Some(max_jac_err))
        },
    )
}

fn bench_bijector_forward_inverse_50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let n_chunks = if cfg.quick { 200 } else { 800 };
    let mut rng = SoRng::seed(404);
    let z_vec: Vec<f64> = (0..n).map(|_| 1.5 * rng.standard_normal()).collect();
    let z_simp_all: Vec<Vec<f64>> = (0..n_chunks)
        .map(|_| (0..9).map(|_| 0.8 * rng.standard_normal()).collect())
        .collect();
    let z_chol_all: Vec<Vec<f64>> = (0..n_chunks)
        .map(|_| (0..45).map(|_| 0.35 * rng.standard_normal()).collect())
        .collect();

    let b_exp = Bijector::Exp;
    let b_int = Bijector::interval(-3.0, 5.0).map_err(|e| e.to_string())?;
    let b_simp = Bijector::Simplex;
    let b_chol = Bijector::cholesky_corr(10).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "bijector_forward_inverse_50k",
        warmup,
        iters,
        || {
            let mut max_rt_err = 0.0_f64;

            let x_exp = b_exp
                .forward(black_box(&z_vec))
                .map_err(|e| e.to_string())?;
            let z_exp_rt = b_exp.inverse(&x_exp).map_err(|e| e.to_string())?;
            let ldj_exp = b_exp
                .log_det_jacobian_forward(&z_vec)
                .map_err(|e| e.to_string())?;
            for (&a, &b) in z_vec.iter().zip(z_exp_rt.iter()) {
                max_rt_err = max_rt_err.max((a - b).abs());
            }

            let x_int = b_int
                .forward(black_box(&z_vec))
                .map_err(|e| e.to_string())?;
            let z_int_rt = b_int.inverse(&x_int).map_err(|e| e.to_string())?;
            let ldj_int = b_int
                .log_det_jacobian_forward(&z_vec)
                .map_err(|e| e.to_string())?;
            for (&a, &b) in z_vec.iter().zip(z_int_rt.iter()) {
                max_rt_err = max_rt_err.max((a - b).abs());
            }

            let mut ldj_sum = ldj_exp + ldj_int;
            for zs in black_box(&z_simp_all) {
                let xs = b_simp.forward(zs).map_err(|e| e.to_string())?;
                let zrt = b_simp.inverse(&xs).map_err(|e| e.to_string())?;
                ldj_sum += b_simp
                    .log_det_jacobian_forward(zs)
                    .map_err(|e| e.to_string())?;
                for (&a, &b) in zs.iter().zip(zrt.iter()) {
                    max_rt_err = max_rt_err.max((a - b).abs());
                }
            }
            for zc in black_box(&z_chol_all) {
                let xc = b_chol.forward(zc).map_err(|e| e.to_string())?;
                let zrt = b_chol.inverse(&xc).map_err(|e| e.to_string())?;
                ldj_sum += b_chol
                    .log_det_jacobian_forward(zc)
                    .map_err(|e| e.to_string())?;
                for (&a, &b) in zc.iter().zip(zrt.iter()) {
                    max_rt_err = max_rt_err.max((a - b).abs());
                }
            }
            black_box(ldj_sum);
            if !ldj_sum.is_finite() || !max_rt_err.is_finite() || max_rt_err > 1e-10 {
                return Err(format!(
                    "bijector_forward_inverse_50k failed: max_rt_err={max_rt_err:.3e}"
                ));
            }
            Ok(Some(max_rt_err))
        },
    )
}

fn bench_exact_samplers_50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let gamma = Gamma::new(3.5, 1.4).map_err(|e| e.to_string())?;
    let beta = Beta::new(2.5, 4.0).map_err(|e| e.to_string())?;
    let pois = Poisson::new(7.5).map_err(|e| e.to_string())?;
    let binom = Binomial::new(20, 0.35).map_err(|e| e.to_string())?;
    let g_mean = gamma
        .mean()
        .ok_or_else(|| "Gamma mean undefined".to_owned())?;
    let b_mean = beta
        .mean()
        .ok_or_else(|| "Beta mean undefined".to_owned())?;
    let p_mean = pois
        .mean()
        .ok_or_else(|| "Poisson mean undefined".to_owned())?;
    let bi_mean = binom
        .mean()
        .ok_or_else(|| "Binomial mean undefined".to_owned())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "exact_samplers_50k",
        warmup,
        iters,
        || {
            let mut rng = SoRng::seed(black_box(505));
            let sg = gamma.sample_vec(&mut rng, n);
            let sb = beta.sample_vec(&mut rng, n);
            let sp = pois.sample_vec(&mut rng, n);
            let sbi = binom.sample_vec(&mut rng, n);

            let nf = n as f64;
            let mg = sg.iter().sum::<f64>() / nf;
            let mb = sb.iter().sum::<f64>() / nf;
            let mp = sp.iter().map(|&k| k as f64).sum::<f64>() / nf;
            let mbi = sbi.iter().map(|&k| k as f64).sum::<f64>() / nf;

            let rel_err = ((mg - g_mean).abs() / g_mean)
                .max((mb - b_mean).abs() / b_mean)
                .max((mp - p_mean).abs() / p_mean)
                .max((mbi - bi_mean).abs() / bi_mean);
            if !rel_err.is_finite() || rel_err > 0.08 {
                return Err(format!("exact_samplers_50k failed: rel_err={rel_err:.3e}"));
            }
            Ok(Some(rel_err))
        },
    )
}

fn bench_combinators_truncated_censored_mixture(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_000 } else { 10_000 };
    let trunc = Truncated::new(Normal::standard(), 6.0, 10.0).map_err(|e| e.to_string())?;
    let cens = Censored::interval(Normal::new(0.5, 1.5).map_err(|e| e.to_string())?, 0.0, 2.0)
        .map_err(|e| e.to_string())?;
    let mix = Mixture::new(
        vec![
            Normal::new(-2.0, 0.8).map_err(|e| e.to_string())?,
            Normal::new(3.0, 1.2).map_err(|e| e.to_string())?,
        ],
        vec![0.35, 0.65],
    )
    .map_err(|e| e.to_string())?;
    let ps: Vec<f64> = (1..=n).map(|i| (i as f64) / ((n + 1) as f64)).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "combinators_truncated_censored_mixture",
        warmup,
        iters,
        || {
            let mut max_err = 0.0_f64;
            for &p in black_box(&ps) {
                let qt = trunc.ppf(p);
                let et = (trunc.cdf(qt) - p).abs();
                let qc = cens.ppf(p);
                let lc = cens.log_pdf(qc);
                let qm = mix.ppf(p);
                let em = (mix.cdf(qm) - p).abs();
                if !lc.is_finite() {
                    return Err("combinators: non-finite Censored log_pdf".to_owned());
                }
                max_err = max_err.max(et).max(em);
            }
            let mu_t = trunc
                .mean()
                .ok_or_else(|| "Truncated mean missing".to_owned())?;
            let mu_c = cens
                .mean()
                .ok_or_else(|| "Censored mean missing".to_owned())?;
            let mu_m = mix
                .mean()
                .ok_or_else(|| "Mixture mean missing".to_owned())?;
            if !mu_t.is_finite()
                || !mu_c.is_finite()
                || !mu_m.is_finite()
                || !max_err.is_finite()
                || max_err > 1e-10
            {
                return Err(format!(
                    "combinators_truncated_censored_mixture failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [(&str, CaseFn); 6] = [
        (
            "normal_student_t_pdf_cdf_50k",
            bench_normal_student_t_pdf_cdf_50k,
        ),
        (
            "gamma_beta_gev_log_pdf_50k",
            bench_gamma_beta_gev_log_pdf_50k,
        ),
        ("mvn_lkj_log_pdf_d20", bench_mvn_lkj_log_pdf_d20),
        (
            "bijector_forward_inverse_50k",
            bench_bijector_forward_inverse_50k,
        ),
        ("exact_samplers_50k", bench_exact_samplers_50k),
        (
            "combinators_truncated_censored_mixture",
            bench_combinators_truncated_censored_mixture,
        ),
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
