//! Layer-1 benchmark suite for `so-special`.

use std::f64::consts::PI;
use std::hint::black_box;

use so_special::{
    Complex64, autocovariance_fft, bessel_i0e, bessel_i1e, bessel_j0, bessel_j1, bessel_k0,
    bessel_k0e, bessel_k1, bessel_k1e, betainc, betaincinv, erf, erfinv, fft, gammainc,
    gammaincinv, gauss_hermite_nodes_weights, ifft, norm_cdf, norm_ppf, norm_ppf_slice,
    quad_adaptive, rfft,
};

use crate::harness::{BenchCaseResult, RunConfig, matches_filter, run_case};

const CRATE_NAME: &str = "so-special";
const BENCH_NAME: &str = "special_kernels";

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 12;
        ((bits as f64) + 0.5) / ((1_u64 << 52) as f64)
    }
}

fn bench_norm_ppf_erf_roundtrip(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 4_096 } else { 16_384 };
    let mut rng = SplitMix64::new(101);
    let zs: Vec<f64> = (0..n).map(|_| -5.0 + 10.0 * rng.next_unit_open()).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "norm_ppf_erf_roundtrip",
        warmup,
        iters,
        || {
            let mut max_err = 0.0_f64;
            for &z in &zs {
                let z_hat = norm_ppf(norm_cdf(black_box(z)));
                let e_hat = erfinv(erf(black_box(0.5 * z)));
                let err1 = (z_hat - z).abs();
                let err2 = (e_hat - 0.5 * z).abs();
                max_err = max_err.max(err1).max(err2);
            }
            if !max_err.is_finite() || max_err > 1e-10 {
                return Err(format!(
                    "norm_ppf_erf_roundtrip accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_gammainc_and_inv(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 512 } else { 2_048 };
    let mut rng = SplitMix64::new(202);
    let pairs: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let a = match i % 4 {
                0 => 0.25 + 1.5 * rng.next_unit_open(),
                1 => 2.0 + 25.0 * rng.next_unit_open(),
                2 => 50.0 + 400.0 * rng.next_unit_open(),
                _ => 500.0 + 2_000.0 * rng.next_unit_open(),
            };
            let p = 1e-6 + (1.0 - 2e-6) * rng.next_unit_open();
            (a, p)
        })
        .collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gammainc_and_inv",
        warmup,
        iters,
        || {
            let mut max_err = 0.0_f64;
            for &(a, p) in &pairs {
                let x = gammaincinv(black_box(a), black_box(p));
                let p_hat = gammainc(a, x);
                max_err = max_err.max((p_hat - p).abs());
            }
            if !max_err.is_finite() || max_err > 1e-10 {
                return Err(format!(
                    "gammainc_and_inv accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_betainc_and_inv(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 512 } else { 2_048 };
    let mut rng = SplitMix64::new(303);
    let triples: Vec<(f64, f64, f64)> = (0..n)
        .map(|i| {
            let (a, b) = match i % 3 {
                0 => (
                    0.35 + 2.0 * rng.next_unit_open(),
                    0.35 + 2.0 * rng.next_unit_open(),
                ),
                1 => (
                    3.0 + 30.0 * rng.next_unit_open(),
                    3.0 + 30.0 * rng.next_unit_open(),
                ),
                _ => (
                    40.0 + 400.0 * rng.next_unit_open(),
                    40.0 + 400.0 * rng.next_unit_open(),
                ),
            };
            let p = 1e-5 + (1.0 - 2e-5) * rng.next_unit_open();
            (a, b, p)
        })
        .collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "betainc_and_inv",
        warmup,
        iters,
        || {
            let mut max_err = 0.0_f64;
            for &(a, b, p) in &triples {
                let x = betaincinv(black_box(a), black_box(b), black_box(p));
                let p_hat = betainc(a, b, x);
                max_err = max_err.max((p_hat - p).abs());
            }
            if !max_err.is_finite() || max_err > 1e-10 {
                return Err(format!(
                    "betainc_and_inv accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_bessel_j_k_wronskian(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_048 } else { 8_192 };
    let mut rng = SplitMix64::new(404);
    let xs: Vec<f64> = (0..n).map(|_| 0.15 + 35.0 * rng.next_unit_open()).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "bessel_j_k_wronskian",
        warmup,
        iters,
        || {
            let mut max_err = 0.0_f64;
            let mut sink = 0.0_f64;
            for &x in &xs {
                let xb = black_box(x);
                sink += bessel_j0(xb) + bessel_j1(xb) + bessel_k0(xb) + bessel_k1(xb);
                let wronskian = bessel_i0e(xb) * bessel_k1e(xb) + bessel_i1e(xb) * bessel_k0e(xb);
                let err = (wronskian - 1.0 / xb).abs();
                max_err = max_err.max(err);
            }
            black_box(sink);
            if !sink.is_finite() || !max_err.is_finite() || max_err > 1e-11 {
                return Err(format!(
                    "bessel_j_k_wronskian accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_fft_rfft_autocov(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 4_096 } else { 16_384 };
    let mut rng = SplitMix64::new(505);
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / (n as f64);
            (2.0 * PI * 7.0 * t).sin()
                + 0.4 * (2.0 * PI * 19.0 * t).cos()
                + 0.1 * rng.next_unit_open()
        })
        .collect();
    let complex_in: Vec<Complex64> = signal.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fft_rfft_autocov",
        warmup,
        iters,
        || {
            let spec = rfft(black_box(&signal));
            let acov = autocovariance_fft(black_box(&signal));
            let freq = fft(black_box(&complex_in));
            let recon = ifft(&freq);

            let mut max_err = 0.0_f64;
            for (&orig, &rec) in signal.iter().zip(recon.iter()) {
                max_err = max_err.max((orig - rec.re).abs()).max(rec.im.abs());
            }
            if spec.is_empty() || acov.is_empty() || !acov[0].is_finite() || max_err > 1e-11 {
                return Err(format!(
                    "fft_rfft_autocov accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_quad_adaptive_and_gh(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let gh_n = if cfg.quick { 24 } else { 48 };
    let exact_erf4 = 0.5 * PI.sqrt() * erf(4.0);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "quad_adaptive_and_gh",
        warmup,
        iters,
        || {
            let (nodes, weights) = gauss_hermite_nodes_weights(black_box(gh_n));
            let gh_int: f64 = nodes
                .iter()
                .zip(weights.iter())
                .map(|(&x, &w)| w * (x * x))
                .sum();
            let gh_err = (gh_int - 0.5 * PI.sqrt()).abs();

            let (val, est_err) = quad_adaptive(|x| (-x * x).exp(), 0.0, 4.0, 1e-13, 1e-13, 200);
            let quad_err = (val - exact_erf4).abs();
            let max_err = gh_err.max(quad_err);
            if !est_err.is_finite() || !max_err.is_finite() || max_err > 1e-11 {
                return Err(format!(
                    "quad_adaptive_and_gh accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_norm_ppf_slice_100k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 16_384 } else { 100_000 };
    let mut rng = SplitMix64::new(707);
    let ps: Vec<f64> = (0..n)
        .map(|_| 1e-6 + (1.0 - 2e-6) * rng.next_unit_open())
        .collect();
    let mut out = vec![0.0_f64; n];
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 15) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "norm_ppf_slice_100k",
        warmup,
        iters,
        || {
            norm_ppf_slice(black_box(&ps), black_box(&mut out));
            let mut max_err = 0.0_f64;
            for i in (0..n).step_by(257) {
                let err = (norm_cdf(out[i]) - ps[i]).abs();
                max_err = max_err.max(err);
            }
            if !max_err.is_finite() || max_err > 1e-12 {
                return Err(format!(
                    "norm_ppf_slice_100k accuracy failed: max_abs_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [(&str, CaseFn); 7] = [
        ("norm_ppf_erf_roundtrip", bench_norm_ppf_erf_roundtrip),
        ("norm_ppf_slice_100k", bench_norm_ppf_slice_100k),
        ("gammainc_and_inv", bench_gammainc_and_inv),
        ("betainc_and_inv", bench_betainc_and_inv),
        ("bessel_j_k_wronskian", bench_bessel_j_k_wronskian),
        ("fft_rfft_autocov", bench_fft_rfft_autocov),
        ("quad_adaptive_and_gh", bench_quad_adaptive_and_gh),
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
