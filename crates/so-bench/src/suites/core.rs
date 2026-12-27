//! Layer-1 benchmark suite for `so-core`.

use std::hint::black_box;

use so_core::{
    CoefficientRow, ConfInt, FitDiagnostics, FixedEffectsDisplay, MissingPolicy, ModelColumn,
    OwnedColumn, SoRng, StarPreset, Table, TableFormat, TabularFit, VcovKind, WeightKind, Weights,
    etable, validate_finite_slice,
};

use crate::harness::{BenchCaseResult, RunConfig, matches_filter, run_case};

const CRATE_NAME: &str = "so-core";
const BENCH_NAME: &str = "core_kernels";

fn bench_so_rng_standard_normal_100k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 25_000 } else { 100_000 };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    // Precompute reference sum from the exact same seed to verify bit-reproducibility.
    let mut ref_rng = SoRng::seed(101);
    let mut ref_sum = 0.0_f64;
    for _ in 0..n {
        ref_sum += ref_rng.standard_normal();
    }

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "so_rng_standard_normal_100k",
        warmup,
        iters,
        || {
            let mut rng = SoRng::seed(black_box(101));
            let mut sum = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            for _ in 0..n {
                let z = rng.standard_normal();
                sum += z;
                sum_sq += z * z;
            }
            let mean = sum / (n as f64);
            let var = sum_sq / (n as f64) - mean * mean;
            let det_err = (sum - ref_sum).abs();
            if !mean.is_finite()
                || !var.is_finite()
                || det_err > 0.0
                || mean.abs() > 0.08
                || (var - 1.0).abs() > 0.12
            {
                return Err(format!(
                    "so_rng_standard_normal_100k failed: mean={mean:.4}, var={var:.4}, det_err={det_err:.3e}"
                ));
            }
            Ok(Some(det_err))
        },
    )
}

fn bench_so_rng_replicate_stream_2k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_reps: u64 = if cfg.quick { 500 } else { 2_000 };
    let draws_per_rep = 32usize;
    let domain_tag: u64 = 0xCAFE_BABE_1234_5678;

    let mut ref_acc = 0.0_f64;
    for r in 0..n_reps {
        let mut rng = SoRng::replicate_stream(2026, domain_tag, r);
        for _ in 0..draws_per_rep {
            ref_acc += rng.next_f64();
            let idx = rng.gen_range_usize(1_024).map_err(|e| e.to_string())?;
            ref_acc += (idx as f64) * 1e-4;
        }
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "so_rng_replicate_stream_2k",
        warmup,
        iters,
        || {
            let mut acc = 0.0_f64;
            for r in 0..n_reps {
                let mut rng = SoRng::replicate_stream(black_box(2026), domain_tag, r);
                for _ in 0..draws_per_rep {
                    acc += rng.next_f64();
                    let idx = rng.gen_range_usize(1_024).map_err(|e| e.to_string())?;
                    acc += (idx as f64) * 1e-4;
                }
            }
            let err = (acc - ref_acc).abs();
            if !acc.is_finite() || err > 0.0 {
                return Err(format!(
                    "so_rng_replicate_stream_2k determinism failed: err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_table_view_column_scan(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n: usize = if cfg.quick { 25_000 } else { 100_000 };
    let mut rng = SoRng::seed(303);
    let y: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x3: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let ids: Vec<i64> = (0..n).map(|i| (i % 500) as i64).collect();
    let codes: Vec<i32> = (0..n).map(|i| (i % 8) as i32).collect();
    let levels: Vec<String> = (0..8).map(|k| format!("grp_{k}")).collect();
    let cat = OwnedColumn::categorical(codes, levels).map_err(|e| e.to_string())?;

    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("x3", OwnedColumn::F64(x3)),
        ("id", OwnedColumn::I64(ids)),
        ("grp", cat),
    ])
    .map_err(|e| e.to_string())?;

    let ref_view = table.as_view();
    let ref_y = ref_view.f64_column("y").map_err(|e| e.to_string())?;
    let ref_x1 = ref_view.f64_column("x1").map_err(|e| e.to_string())?;
    let ref_x2 = ref_view.f64_column("x2").map_err(|e| e.to_string())?;
    let ref_x3 = ref_view.f64_column("x3").map_err(|e| e.to_string())?;
    let mut ref_total = 0.0_f64;
    for (((&yi, &a), &b), &c) in ref_y
        .iter()
        .zip(ref_x1.iter())
        .zip(ref_x2.iter())
        .zip(ref_x3.iter())
    {
        ref_total += yi * (a + 0.5 * b - 0.25 * c);
    }

    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "table_view_column_scan",
        warmup,
        iters,
        || {
            let view = black_box(&table).as_view();
            let vy = view.f64_column("y").map_err(|e| e.to_string())?;
            let vx1 = view.f64_column("x1").map_err(|e| e.to_string())?;
            let vx2 = view.f64_column("x2").map_err(|e| e.to_string())?;
            let vx3 = view.f64_column("x3").map_err(|e| e.to_string())?;
            let vid = view.i64_column("id").map_err(|e| e.to_string())?;
            let (vcodes, vlevels) = view.categorical_column("grp").map_err(|e| e.to_string())?;

            validate_finite_slice("y", vy).map_err(|e| e.to_string())?;
            validate_finite_slice("x1", vx1).map_err(|e| e.to_string())?;
            validate_finite_slice("x2", vx2).map_err(|e| e.to_string())?;
            validate_finite_slice("x3", vx3).map_err(|e| e.to_string())?;

            let mut total = 0.0_f64;
            let mut grp_sums = vec![0.0_f64; vlevels.len()];
            let mut id_sum = 0_i64;
            for (idx, (((&yi, &a), &b), &c)) in vy
                .iter()
                .zip(vx1.iter())
                .zip(vx2.iter())
                .zip(vx3.iter())
                .enumerate()
            {
                total += yi * (a + 0.5 * b - 0.25 * c);
                grp_sums[vcodes[idx] as usize] += yi;
                id_sum += vid[idx];
            }
            black_box((&grp_sums, id_sum));
            let err = (total - ref_total).abs();
            if !total.is_finite() || err > 1e-10 {
                return Err(format!("table_view_column_scan drift: err={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_so_rng_stratified_kfold_50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let k = 5usize;
    let strata: Vec<i32> = (0..n).map(|i| (i % 5) as i32).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "so_rng_stratified_kfold_50k",
        warmup,
        iters,
        || {
            let mut rng = SoRng::seed(black_box(404));
            let folds = rng
                .stratified_kfold_indices(black_box(&strata), k)
                .map_err(|e| e.to_string())?;
            let total_len: usize = folds.iter().map(Vec::len).sum();
            let expected_each = n / k;
            let balanced = folds.iter().all(|f| f.len() == expected_each);
            if folds.len() != k || total_len != n || !balanced {
                return Err(format!(
                    "so_rng_stratified_kfold_50k invalid partition: total={total_len}, balanced={balanced}"
                ));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_weights_validate_and_normalize_100k(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 25_000 } else { 100_000 };
    let mut rng = SoRng::seed(505);
    let raw: Vec<f64> = (0..n).map(|_| 0.1 + 3.0 * rng.next_f64()).collect();
    let weights = Weights::analytic(raw).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "weights_validate_and_normalize_100k",
        warmup,
        iters,
        || {
            weights.validate_len(n).map_err(|e| e.to_string())?;
            let norm = black_box(&weights)
                .normalized(n)
                .map_err(|e| e.to_string())?;
            let sum: f64 = norm.iter().sum();
            let rel_err = (sum - (n as f64)).abs() / (n as f64);
            if !rel_err.is_finite() || rel_err > 1e-11 {
                return Err(format!(
                    "weights_validate_and_normalize_100k rel_err={rel_err:.3e}"
                ));
            }
            Ok(Some(rel_err))
        },
    )
}

fn bench_weights_equilibrate_and_select_100k(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 25_000 } else { 100_000 };
    let mut rng = SoRng::seed(606);
    let raw_aw: Vec<f64> = (0..n)
        .map(|i| {
            if i % 10 == 0 {
                0.0
            } else {
                (0.25 + 4.0 * rng.next_f64()) * 1e120
            }
        })
        .collect();
    let raw_y: Vec<f64> = (0..n)
        .map(|i| {
            if i % 20 == 3 {
                f64::NAN
            } else {
                rng.standard_normal()
            }
        })
        .collect();
    let weights = Weights::analytic(raw_aw).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "weights_equilibrate_and_select_100k",
        warmup,
        iters,
        || {
            let kept = MissingPolicy::Omit
                .listwise_kept_rows(n, &[("y", black_box(&raw_y))])
                .map_err(|e| e.to_string())?;
            let sub_w = black_box(&weights)
                .select_rows(&kept)
                .map_err(|e| e.to_string())?;
            let eq = sub_w
                .equilibrated_active(kept.len())
                .map_err(|e| e.to_string())?;
            let ess = sub_w.kish_ess(kept.len()).map_err(|e| e.to_string())?;
            let eq_max = eq.iter().copied().fold(0.0_f64, f64::max);
            if !(1.0..2.0).contains(&eq_max) || !ess.is_finite() || ess <= 0.0 {
                return Err(format!(
                    "weights_equilibrate_and_select_100k invalid output: eq_max={eq_max:.4e}, ess={ess:.4e}"
                ));
            }
            black_box((eq, ess));
            Ok(Some(0.0))
        },
    )
}

fn bench_model_table_render_all_formats(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let inner_loops = if cfg.quick { 50 } else { 250 };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    let mut columns = Vec::with_capacity(6);
    for m in 0..6 {
        let mut coefs = Vec::with_capacity(12);
        for k in 0..12 {
            if k > 8 && m < 3 {
                continue;
            }
            let est = 0.25 * ((k + 1) as f64) - 0.05 * (m as f64);
            let se = 0.08 + 0.01 * (k as f64);
            let stat = est / se;
            let p = if k % 3 == 0 { 0.0004 } else { 0.03 };
            let ci =
                ConfInt::new(est - 1.96 * se, est + 1.96 * se, 0.95).map_err(|e| e.to_string())?;
            coefs.push(CoefficientRow {
                name: if k == 0 {
                    "(Intercept)".to_owned()
                } else {
                    format!("x_{k}_var%rate")
                },
                estimate: est,
                std_error: se,
                statistic: stat,
                p_value: p,
                conf_int: ci,
            });
        }
        columns.push(ModelColumn {
            label: format!("({}) Model_{}", m + 1, m + 1),
            outcome_name: Some("y_outcome".to_owned()),
            coefficients: coefs,
            vcov_kind: if m % 2 == 0 {
                VcovKind::HC1
            } else {
                VcovKind::Clustered {
                    groups: 50,
                    small_sample_correction: true,
                }
            },
            diagnostics: FitDiagnostics {
                n_obs: 5_000,
                df_model: 11.0,
                df_resid: 4_988.0,
                log_likelihood: Some(-3_210.5 + 10.0 * (m as f64)),
                aic: Some(6_445.0 - 20.0 * (m as f64)),
                bic: Some(6_520.0 - 20.0 * (m as f64)),
                r_squared: Some(0.55 + 0.05 * (m as f64)),
                adj_r_squared: Some(0.54 + 0.05 * (m as f64)),
                converged: true,
                iterations: 1,
                weight_kind: if m >= 4 {
                    WeightKind::Analytic
                } else {
                    WeightKind::Uniform
                },
                n_raw: Some(5_050),
                n_active: Some(5_000),
                n_eff: Some(5_000.0),
            },
            absorbed_fixed_effects: if m >= 2 {
                vec![("firm".to_owned(), 250), ("year".to_owned(), 20)]
            } else {
                Vec::new()
            },
            extra_gof_metrics: vec![("Within R2".to_owned(), 0.28 + 0.02 * (m as f64))],
        });
    }

    let col_refs: Vec<&dyn TabularFit> = columns.iter().map(|c| c as &dyn TabularFit).collect();
    let table = etable(&col_refs)
        .map_err(|e| e.to_string())?
        .with_title("Model Comparison & Escaping Benchmark")
        .with_stars(StarPreset::Econometrics)
        .with_fe_display(FixedEffectsDisplay::Count);

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "model_table_render_all_formats",
        warmup,
        iters,
        || {
            let mut total_bytes = 0usize;
            for _ in 0..inner_loops {
                for fmt in [
                    TableFormat::Console,
                    TableFormat::Markdown,
                    TableFormat::Latex,
                    TableFormat::Html,
                    TableFormat::Typst,
                ] {
                    let rendered = black_box(&table).render(fmt);
                    total_bytes += rendered.len();
                    black_box(rendered);
                }
            }
            if total_bytes == 0 {
                return Err("model_table_render_all_formats produced empty output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [(&str, CaseFn); 7] = [
        (
            "so_rng_standard_normal_100k",
            bench_so_rng_standard_normal_100k,
        ),
        (
            "so_rng_replicate_stream_2k",
            bench_so_rng_replicate_stream_2k,
        ),
        ("table_view_column_scan", bench_table_view_column_scan),
        (
            "so_rng_stratified_kfold_50k",
            bench_so_rng_stratified_kfold_50k,
        ),
        (
            "weights_validate_and_normalize_100k",
            bench_weights_validate_and_normalize_100k,
        ),
        (
            "weights_equilibrate_and_select_100k",
            bench_weights_equilibrate_and_select_100k,
        ),
        (
            "model_table_render_all_formats",
            bench_model_table_render_all_formats,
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
