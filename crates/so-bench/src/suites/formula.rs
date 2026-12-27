//! Layer-1 benchmark suite for `so-formula`.

use std::hint::black_box;

use so_core::{MissingPolicy, OwnedColumn, SoRng, Table};
use so_formula::{BSplineBasis, Formula, NaturalSplineBasis};
use so_linalg::validate_finite_mat;

use crate::harness::{BenchCaseResult, RunConfig, matches_filter, run_case};

const CRATE_NAME: &str = "so-formula";
const BENCH_NAME: &str = "formula_materialize";

fn make_formula_table(n: usize, seed: u64) -> Result<Table, String> {
    let mut rng = SoRng::seed(seed);
    let y: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x3: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let reg_codes: Vec<i32> = (0..n).map(|i| (i % 6) as i32).collect();
    let reg_levels: Vec<String> = (0..6).map(|k| format!("reg_{k}")).collect();
    let region = OwnedColumn::categorical(reg_codes, reg_levels).map_err(|e| e.to_string())?;
    let tier_codes: Vec<i32> = (0..n).map(|i| ((i * 3 + 1) % 4) as i32).collect();
    let tier_levels: Vec<String> = (0..4).map(|k| format!("tier_{k}")).collect();
    let tier = OwnedColumn::categorical(tier_codes, tier_levels).map_err(|e| e.to_string())?;
    let fe1: Vec<i64> = (0..n).map(|i| (i % 100) as i64).collect();
    let fe2: Vec<i64> = (0..n).map(|i| ((i / 100 + i * 7) % 25) as i64).collect();

    Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("x3", OwnedColumn::F64(x3)),
        ("region", region),
        ("tier", tier),
        ("fe1", OwnedColumn::I64(fe1)),
        ("fe2", OwnedColumn::I64(fe2)),
    ])
    .map_err(|e| e.to_string())
}

fn bench_parse_complex_wilkinson_hdfe(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let formulas = [
        "y ~ (x1 + x2 + x3)^2 + C(region, Treatment) * x1 + poly(x2, 3) + ns(x3, 5) + I(x1^2 + 2*x2)",
        "y ~ x1 * x2 + bs(x3, 6, 3) | fe1 + fe2 | (endog ~ z1 + z2)",
        "log(y) ~ center(x1) + scale(x2) + C(sector, Sum) + (1 + x1 | group) + offset(log(expo))",
        "y ~ (a + b + c + d)^2 - a:d + a / b",
    ];
    let inner_loops = if cfg.quick { 25 } else { 100 };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "parse_complex_wilkinson_hdfe",
        warmup,
        iters,
        || {
            for _ in 0..inner_loops {
                let f0 = Formula::parse(black_box(formulas[0])).map_err(|e| e.to_string())?;
                let f1 = Formula::parse(black_box(formulas[1])).map_err(|e| e.to_string())?;
                let f2 = Formula::parse(black_box(formulas[2])).map_err(|e| e.to_string())?;
                let f3 = Formula::parse(black_box(formulas[3])).map_err(|e| e.to_string())?;
                if !f0.has_intercept
                    || f1.has_intercept
                    || f1.fe_terms.len() != 2
                    || f1.iv.is_none()
                    || f2.random_effects.len() != 1
                    || f2.offsets.len() != 1
                    || f3.terms.len() < 9
                {
                    return Err("parse_complex_wilkinson_hdfe AST invariant failed".to_owned());
                }
                black_box((f0, f1, f2, f3));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_formula_encoding_fit_n20k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 20_000 };
    let table = make_formula_table(n, 202)?;
    let view = table.as_view();
    let formula = Formula::parse(
        "y ~ center(x1) + scale(x2) + x1:x2 + poly(x3, 3) + bs(x1, 5) + ns(x2, 4) + C(region, Sum) + tier | fe1 + fe2",
    )
    .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "formula_encoding_fit_n20k",
        warmup,
        iters,
        || {
            let dm = formula
                .materialize(black_box(&view), MissingPolicy::Raise)
                .map_err(|e| e.to_string())?;
            validate_finite_mat("dm.x", dm.x.as_ref()).map_err(|e| e.to_string())?;
            if dm.nrows() != n || dm.ncols() < 20 || dm.fe_groups.len() != 2 || dm.y.is_none() {
                return Err(format!(
                    "formula_encoding_fit_n20k unexpected shape: {}x{}, fe={}",
                    dm.nrows(),
                    dm.ncols(),
                    dm.fe_groups.len()
                ));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_formula_encoding_transform_n20k(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 20_000 };
    let table = make_formula_table(n, 303)?;
    let view = table.as_view();
    let formula = Formula::parse(
        "y ~ center(x1) + scale(x2) + x1:x2 + poly(x3, 3) + bs(x1, 5) + ns(x2, 4) + C(region, Sum) + tier | fe1 + fe2",
    )
    .map_err(|e| e.to_string())?;
    let fitted = formula
        .materialize(&view, MissingPolicy::Raise)
        .map_err(|e| e.to_string())?;
    let encoding = fitted.encoding.clone();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "formula_encoding_transform_n20k",
        warmup,
        iters,
        || {
            let dm = encoding
                .transform(black_box(&view))
                .map_err(|e| e.to_string())?;
            if dm.nrows() != fitted.nrows()
                || dm.ncols() != fitted.ncols()
                || dm.col_names != fitted.col_names
            {
                return Err("formula_encoding_transform_n20k schema mismatch".to_owned());
            }
            let mut max_diff = 0.0_f64;
            for j in 0..dm.ncols() {
                for i in 0..dm.nrows() {
                    max_diff = max_diff.max((dm.x[(i, j)] - fitted.x[(i, j)]).abs());
                }
            }
            if !max_diff.is_finite() || max_diff > 1e-12 {
                return Err(format!(
                    "formula_encoding_transform_n20k drift: max_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_bspline_natural_spline_basis_n20k(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 20_000 };
    let mut rng = SoRng::seed(404);
    let x: Vec<f64> = (0..n).map(|_| 10.0 * rng.next_f64()).collect();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "bspline_natural_spline_basis_n20k",
        warmup,
        iters,
        || {
            let bs = BSplineBasis::fit(black_box(&x), 8, 3, true).map_err(|e| e.to_string())?;
            let bs_mat = bs.eval(black_box(&x)).map_err(|e| e.to_string())?;
            let ns = NaturalSplineBasis::fit(black_box(&x), 7, true).map_err(|e| e.to_string())?;
            let ns_mat = ns.eval(black_box(&x)).map_err(|e| e.to_string())?;
            validate_finite_mat("ns_mat", ns_mat.as_ref()).map_err(|e| e.to_string())?;

            // Exact partition-of-unity invariant for clamped B-splines with intercept: sum_j B_j(x) == 1.
            let mut max_pou_err = 0.0_f64;
            for i in 0..n {
                let row_sum: f64 = (0..bs_mat.ncols()).map(|j| bs_mat[(i, j)]).sum();
                max_pou_err = max_pou_err.max((row_sum - 1.0).abs());
            }
            if bs_mat.ncols() != 8
                || ns_mat.ncols() != 7
                || !max_pou_err.is_finite()
                || max_pou_err > 1e-12
            {
                return Err(format!(
                    "bspline_natural_spline_basis_n20k failed: pou_err={max_pou_err:.3e}"
                ));
            }
            Ok(Some(max_pou_err))
        },
    )
}

fn bench_formula_omit_listwise_aux_n20k(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 20_000 };
    let mut rng = SoRng::seed(505);
    let y: Vec<f64> = (0..n)
        .map(|i| {
            if i % 29 == 0 {
                f64::NAN
            } else {
                rng.standard_normal()
            }
        })
        .collect();
    let x1: Vec<f64> = (0..n)
        .map(|i| {
            if i % 41 == 0 {
                f64::NAN
            } else {
                1.0 + rng.next_f64() * 5.0
            }
        })
        .collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let aux_w: Vec<f64> = (0..n)
        .map(|i| {
            if i % 53 == 0 {
                f64::NAN
            } else {
                0.5 + rng.next_f64() * 2.0
            }
        })
        .collect();
    let fe1: Vec<i64> = (0..n).map(|i| (i % 100) as i64).collect();
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("fe1", OwnedColumn::I64(fe1)),
    ])
    .map_err(|e| e.to_string())?;
    let view = table.as_view();
    let formula = Formula::parse("y ~ log(x1) + center(x2) | fe1").map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "formula_omit_listwise_aux_n20k",
        warmup,
        iters,
        || {
            let dm = formula
                .materialize_with_aux(
                    black_box(&view),
                    MissingPolicy::Omit,
                    &[("weights", black_box(&aux_w))],
                    &[],
                )
                .map_err(|e| e.to_string())?;
            validate_finite_mat("dm.x", dm.x.as_ref()).map_err(|e| e.to_string())?;
            if dm.nrows() == 0 || dm.nrows() >= n || dm.kept_rows.len() != dm.nrows() {
                return Err(format!(
                    "formula_omit_listwise_aux_n20k unexpected nrows={}",
                    dm.nrows()
                ));
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_formula_transform_dual_wrt_n20k(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 20_000 };
    let table = make_formula_table(n, 606)?;
    let view = table.as_view();
    let formula = Formula::parse(
        "y ~ center(x1) + scale(x1) + x1:x2 + x1:region + poly(x1, 3) + bs(x1, 5) + ns(x1, 4) + I(x1^2 + 0.5 * x2) | fe1",
    )
    .map_err(|e| e.to_string())?;
    let fitted = formula
        .materialize(&view, MissingPolicy::Raise)
        .map_err(|e| e.to_string())?;
    let encoding = fitted.encoding.clone();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "formula_transform_dual_wrt_n20k",
        warmup,
        iters,
        || {
            let dual_eval = encoding
                .transform_dual_wrt(black_box(&view), "x1", MissingPolicy::Raise)
                .map_err(|e| e.to_string())?;
            validate_finite_mat("dual_eval.x", dual_eval.x.as_ref()).map_err(|e| e.to_string())?;
            validate_finite_mat("dual_eval.dx", dual_eval.dx.as_ref())
                .map_err(|e| e.to_string())?;
            if dual_eval.nrows() != n || dual_eval.ncols() != fitted.ncols() {
                return Err(format!(
                    "formula_transform_dual_wrt_n20k shape mismatch: {}x{}",
                    dual_eval.nrows(),
                    dual_eval.ncols()
                ));
            }
            // Column 0 is `center(x1)` (no intercept because of `| fe1`) -> exact derivative 1.0.
            let mut max_err = 0.0_f64;
            for i in 0..n {
                max_err = max_err.max((dual_eval.dx[(i, 0)] - 1.0).abs());
            }
            if !max_err.is_finite() || max_err > 1e-13 {
                return Err(format!(
                    "formula_transform_dual_wrt_n20k center(x1) derivative drift: {max_err:.3e}"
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
            "parse_complex_wilkinson_hdfe",
            bench_parse_complex_wilkinson_hdfe,
        ),
        ("formula_encoding_fit_n20k", bench_formula_encoding_fit_n20k),
        (
            "formula_encoding_transform_n20k",
            bench_formula_encoding_transform_n20k,
        ),
        (
            "bspline_natural_spline_basis_n20k",
            bench_bspline_natural_spline_basis_n20k,
        ),
        (
            "formula_omit_listwise_aux_n20k",
            bench_formula_omit_listwise_aux_n20k,
        ),
        (
            "formula_transform_dual_wrt_n20k",
            bench_formula_transform_dual_wrt_n20k,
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
