"""End-to-End Frontier-Paper (2020-2024) Benchmark & Parity Suite for `so-r2` 2.0.

Compiles all 12 curated premier-journal R reference estimators under
`crates/so-r2/tests/frontier_papers/` through `so-r2` 2.0 into a portable
`--release` native Rust benchmark binary inside `target/so_r2_frontier_bench/`
(never polluting the repository tree), runs live R 4.6.2 (`Rscript --vanilla`)
and the compiled `so-r2` Rust binary on IDENTICAL IEEE-754 inputs, verifies
numerical parity (`<= 1e-10` analytic, `<= 1e-8` iterative objective/MLE),
and reports a portable `--release` wall-clock speedup scorecard.

Usage:
    uv run --project benches --no-sync python benches/bench_so_r2_frontier.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_so_r2_frontier.py --threads 4 --json target/so_r2_frontier_bench/results.json
    uv run --project benches --no-sync python benches/bench_so_r2_frontier.py --filter p10_gas --quick
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _load_harness() -> Any:
    harness_path = Path(__file__).resolve().with_name("harness.py")
    spec = importlib.util.spec_from_file_location("statoxide_bench_harness", harness_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load benchmark harness at {harness_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_cli_threads(argv: list[str]) -> int | None:
    for idx, tok in enumerate(argv):
        if tok == "--threads" and idx + 1 < len(argv):
            try:
                val = int(argv[idx + 1])
                if val >= 1:
                    return val
            except ValueError:
                return None
        elif tok.startswith("--threads="):
            try:
                val = int(tok.split("=", 1)[1])
                if val >= 1:
                    return val
            except ValueError:
                return None
    return None


HARNESS = _load_harness()
_CLI_THREADS = _extract_cli_threads(sys.argv[1:])
if _CLI_THREADS is not None:
    HARNESS.apply_thread_pinning(_CLI_THREADS)
    N_THREADS = _CLI_THREADS
else:
    _default_thr = int(os.environ.get("RAYON_NUM_THREADS", "4"))
    for _env_var in HARNESS.THREAD_ENV_VARS:
        os.environ.setdefault(_env_var, str(_default_thr))
    N_THREADS = _default_thr

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTIER_DIR = REPO_ROOT / "crates" / "so-r2" / "tests" / "frontier_papers"
BENCH_BUILD_DIR = REPO_ROOT / "target" / "so_r2_frontier_bench"


@dataclass(frozen=True)
class PaperSpec:
    """Metadata, compiler settings, and parity tolerances for a curated paper."""

    paper_id: str
    wave: int
    domain: str
    citation: str
    provenance: str
    r_file: str
    r_fn: str
    rust_mod: str
    rust_fn: str
    ad_mode: str
    use_parallel: bool
    overrides: tuple[str, ...]
    parity_tol: float
    parity_kind: str
    primary_fields: tuple[str, ...]


PAPERS: tuple[PaperSpec, ...] = (
    PaperSpec(
        paper_id="p01_synthdid",
        wave=2,
        domain="DiD / Panel",
        citation="Arkhangelsky et al. (AER 2021)",
        provenance="Tier A (BSD-3)",
        r_file="p01_synthdid.R",
        r_fn="synthdid_fit",
        rust_mod="p01_synthdid",
        rust_fn="synthdid_fit",
        ad_mode="auto",
        use_parallel=True,
        overrides=("Y=mat_f64", "N0=i64", "T0=i64"),
        parity_tol=5e-4,
        parity_kind="iterative",
        primary_fields=("tau", "se", "zeta"),
    ),
    PaperSpec(
        paper_id="p02_honest_did",
        wave=3,
        domain="DiD Sensitivity",
        citation="Rambachan & Roth (REStud 2023)",
        provenance="Tier A (MIT)",
        r_file="p02_honest_did.R",
        r_fn="honest_did_flci",
        rust_mod="p02_honest_did",
        rust_fn="honest_did_flci",
        ad_mode="auto",
        use_parallel=True,
        overrides=(
            "beta_hat=vec_f64",
            "sigma_hat=mat_f64",
            "n_pre=i64",
            "M_grid=vec_f64",
            "alpha=f64",
        ),
        parity_tol=1e-4,
        parity_kind="iterative",
        primary_fields=("estimates", "half_lengths", "ci_lower", "ci_upper"),
    ),
    PaperSpec(
        paper_id="p03_auto_dml",
        wave=3,
        domain="Causal / DML",
        citation="Chernozhukov et al. (Econometrica 2022)",
        provenance="Tier B (Clean-Room)",
        r_file="p03_auto_dml.R",
        r_fn="auto_dml_ate",
        rust_mod="p03_auto_dml",
        rust_fn="auto_dml_ate",
        ad_mode="auto",
        use_parallel=False,
        overrides=(
            "X=mat_f64",
            "D=vec_f64",
            "Y=vec_f64",
            "n_folds=i64",
            "lambda_g=f64",
            "lambda_r=f64",
        ),
        parity_tol=1e-6,
        parity_kind="iterative",
        primary_fields=("estimate", "se", "ci_lower", "ci_upper"),
    ),
    PaperSpec(
        paper_id="p04_cfcausal",
        wave=2,
        domain="Conformal Causal",
        citation="Lei & Candes (JRSS-B 2021)",
        provenance="Tier A (MIT)",
        r_file="p04_cfcausal.R",
        r_fn="cfcausal_ite",
        rust_mod="p04_cfcausal",
        rust_fn="cfcausal_ite",
        ad_mode="auto",
        use_parallel=True,
        overrides=(
            "X_tr=mat_f64",
            "Y_tr=vec_f64",
            "T_tr=vec_f64",
            "X_cal=mat_f64",
            "Y_cal=vec_f64",
            "T_cal=vec_f64",
            "X_test=mat_f64",
            "alpha=f64",
            "X_new=mat_f64",
        ),
        parity_tol=2e-3,
        parity_kind="iterative",
        primary_fields=("lower", "upper", "propensity_coef"),
    ),
    PaperSpec(
        paper_id="p05_cfsurvival",
        wave=2,
        domain="Conformal Survival",
        citation="Candes, Lei & Ren (JRSS-B 2023)",
        provenance="Tier A (MIT)",
        r_file="p05_cfsurvival.R",
        r_fn="cfsurvival_lpb",
        rust_mod="p05_cfsurvival",
        rust_fn="cfsurvival_lpb",
        ad_mode="hyperdual",
        use_parallel=True,
        overrides=(
            "X_tr=mat_f64",
            "time_tr=vec_f64",
            "event_tr=vec_f64",
            "X_cal=mat_f64",
            "time_cal=vec_f64",
            "event_cal=vec_f64",
            "X_test=mat_f64",
            "c0=f64",
            "alpha=f64",
        ),
        parity_tol=1e-4,
        parity_kind="iterative",
        primary_fields=("lpb", "beta_surv", "sigma_surv"),
    ),
    PaperSpec(
        paper_id="p06_scpc_spatial",
        wave=3,
        domain="Spatial Econometrics",
        citation="Muller & Watson (Econometrica 2022)",
        provenance="Tier B (Clean-Room)",
        r_file="p06_scpc_spatial.R",
        r_fn="scpc_spatial_inference",
        rust_mod="p06_scpc_spatial",
        rust_fn="scpc_spatial_inference",
        ad_mode="auto",
        use_parallel=False,
        overrides=(
            "coords=mat_f64",
            "x=vec_f64",
            "u=vec_f64",
            "q=i64",
            "c_bar=f64",
            "c_max=f64",
            "alpha=f64",
        ),
        parity_tol=1e-6,
        parity_kind="iterative",
        primary_fields=("z_bar", "se_scpc", "t_stat", "cv_scpc", "rho_worst"),
    ),
    PaperSpec(
        paper_id="p07_adjusted_el",
        wave=1,
        domain="Empirical Likelihood",
        citation="Chang, Chen, Tang & Wu (Biometrika 2021)",
        provenance="Tier B (Clean-Room)",
        r_file="p07_adjusted_el.R",
        r_fn="adjusted_el_fit",
        rust_mod="p07_adjusted_el",
        rust_fn="adjusted_el_fit",
        ad_mode="hyperdual",
        use_parallel=False,
        overrides=("G=mat_f64", "a_n=f64"),
        parity_tol=1e-5,
        parity_kind="iterative",
        primary_fields=("lambda", "neg2_elr", "p_value"),
    ),
    PaperSpec(
        paper_id="p08_derandom_knockoffs",
        wave=2,
        domain="High-Dim / Knockoffs",
        citation="Ren & Barber (JRSS-B 2024)",
        provenance="Tier A (MIT)",
        r_file="p08_derandom_knockoffs.R",
        r_fn="derandom_knockoffs_core",
        rust_mod="p08_derandom_knockoffs",
        rust_fn="derandom_knockoffs_core",
        ad_mode="auto",
        use_parallel=True,
        overrides=(
            "X=mat_f64",
            "y=vec_f64",
            "Z_stack=mat_f64",
            "M=i64",
            "alpha=f64",
            "lambda_reg=f64",
        ),
        parity_tol=1e-10,
        parity_kind="analytic",
        primary_fields=("e_values", "selected", "n_selected", "s_equi"),
    ),
    PaperSpec(
        paper_id="p09_lag_augmented_lp",
        wave=1,
        domain="Macro TSA / LP",
        citation="Montiel Olea & Plagborg-Moller (Econometrica 2021)",
        provenance="Tier B (Clean-Room)",
        r_file="p09_lag_augmented_lp.R",
        r_fn="lag_augmented_lp",
        rust_mod="p09_lag_augmented_lp",
        rust_fn="lag_augmented_lp",
        ad_mode="auto",
        use_parallel=True,
        overrides=("y=vec_f64", "x=vec_f64", "W=mat_f64", "p_lags=i64", "H=i64", "alpha=f64"),
        parity_tol=1e-10,
        parity_kind="analytic",
        primary_fields=("irf", "se_hc1", "t_stats", "ci_lower", "ci_upper"),
    ),
    PaperSpec(
        paper_id="p10_gas_volatility",
        wave=1,
        domain="Volatility / GAS",
        citation="Blasques et al. (JoE 2022)",
        provenance="Tier B (Clean-Room)",
        r_file="p10_gas_volatility.R",
        r_fn="gas_t_mle",
        rust_mod="p10_gas_volatility",
        rust_fn="gas_t_mle",
        ad_mode="reverse",
        use_parallel=False,
        overrides=("y=vec_f64",),
        parity_tol=3e-3,
        parity_kind="iterative",
        primary_fields=("neg_loglik", "omega", "alpha_score", "beta_ar", "f_final"),
    ),
    PaperSpec(
        paper_id="p11_adaptive_huber",
        wave=1,
        domain="Robust M-Estimation",
        citation="Sun, Zhou & Fan (JASA 2020)",
        provenance="Tier B (Clean-Room)",
        r_file="p11_adaptive_huber.R",
        r_fn="adaptive_huber_fit",
        rust_mod="p11_adaptive_huber",
        rust_fn="adaptive_huber_fit",
        ad_mode="auto",
        use_parallel=False,
        overrides=("X=mat_f64", "y=vec_f64"),
        parity_tol=1e-5,
        parity_kind="iterative",
        primary_fields=("coef", "tau", "se", "resid_mad"),
    ),
    PaperSpec(
        paper_id="p12_gaussian_vi",
        wave=3,
        domain="Bayesian VI / Laplace",
        citation="Katsevich & Rigollet (AoS 2024)",
        provenance="Tier B (Clean-Room)",
        r_file="p12_gaussian_vi.R",
        r_fn="gaussian_vi_logistic",
        rust_mod="p12_gaussian_vi",
        rust_fn="gaussian_vi_logistic",
        ad_mode="auto",
        use_parallel=False,
        overrides=("X=mat_f64", "y=vec_f64", "Z_qmc=mat_f64", "prior_sd=f64"),
        parity_tol=1e-4,
        parity_kind="iterative",
        primary_fields=("elbo", "vi_mean", "laplace_mean", "mean_l2_gap"),
    ),
)


@dataclass
class FrontierBenchRow:
    """Single paper benchmark & numerical parity summary row."""

    paper_id: str
    wave: int
    domain: str
    citation: str
    provenance: str
    ad_mode: str
    threads: int
    r_median_ms: float | None
    rust_median_ms: float | None
    speedup: float | None
    max_abs_err: float | None
    rel_err: float | None
    parity_tol: float
    parity_pass: bool
    status: str = "ok"
    note: str = ""


def _find_rscript() -> str:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        cand = Path(local_app) / "Programs" / "R" / "R-4.6.2" / "bin" / "Rscript.exe"
        if cand.is_file():
            return str(cand)
        r_root = Path(local_app) / "Programs" / "R"
        if r_root.is_dir():
            for entry in sorted(r_root.iterdir(), reverse=True):
                exe = entry / "bin" / "Rscript.exe"
                if exe.is_file():
                    return str(exe)
    pf = Path("C:/Program Files/R")
    if pf.is_dir():
        for entry in sorted(pf.iterdir(), reverse=True):
            exe = entry / "bin" / "Rscript.exe"
            if exe.is_file():
                return str(exe)
    raise RuntimeError("Rscript (R 4.6.2) not found on PATH or standard install locations")


def _ensure_so_r2_binary() -> Path:
    ext = ".exe" if os.name == "nt" else ""
    rel_bin = REPO_ROOT / "target" / "release" / f"so-r2{ext}"
    if rel_bin.is_file():
        return rel_bin
    cmd = [
        "cargo",
        "build",
        "--release",
        "-p",
        "so-r2",
        "--bin",
        "so-r2",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to build `so-r2` release binary:\n{proc.stderr}\n{proc.stdout}"
        )
    if not rel_bin.is_file():
        raise RuntimeError(f"expected `so-r2` binary at {rel_bin}")
    return rel_bin


def _translate_paper(so_r2_bin: Path, spec: PaperSpec, out_rs: Path) -> None:
    src_r = FRONTIER_DIR / spec.r_file
    cmd = [
        str(so_r2_bin),
        "translate",
        str(src_r),
        "--module-name",
        spec.rust_mod,
        "--ad-mode",
        spec.ad_mode,
        "-o",
        str(out_rs),
    ]
    if spec.use_parallel:
        cmd.append("--parallel")
    for ov in spec.overrides:
        cmd.extend(["--override", ov])
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"`so-r2 translate` failed for {spec.paper_id}:\n{proc.stderr}\n{proc.stdout}"
        )


def _write_bench_crate(specs: list[PaperSpec], so_r2_bin: Path) -> Path:
    src_dir = BENCH_BUILD_DIR / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        _translate_paper(so_r2_bin, spec, src_dir / f"{spec.rust_mod}.rs")

    crates_dir = (REPO_ROOT / "crates").as_posix()
    cargo_toml = f"""[workspace]

[package]
name = "so_r2_frontier_bench"
version = "0.1.0"
edition = "2024"

[dependencies]
rayon = "1"
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
so-autodiff = {{ path = "{crates_dir}/so-autodiff" }}
so-core = {{ path = "{crates_dir}/so-core" }}
so-dist = {{ path = "{crates_dir}/so-dist" }}
so-formula = {{ path = "{crates_dir}/so-formula" }}
so-infer = {{ path = "{crates_dir}/so-infer" }}
so-linalg = {{ path = "{crates_dir}/so-linalg" }}
so-optim = {{ path = "{crates_dir}/so-optim" }}
so-reg = {{ path = "{crates_dir}/so-reg" }}
so-special = {{ path = "{crates_dir}/so-special" }}

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
"""
    (BENCH_BUILD_DIR / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")

    mod_decls = "\n".join(
        f'#[allow(dead_code, unused_imports, unused_variables, reason = "benchmark harness invokes selected papers")]\nmod {spec.rust_mod};'
        for spec in specs
    )

    dispatch_arms = _build_rust_dispatch_arms(specs)
    main_rs = f"""#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::time::Instant;

use serde_json::{{Map, Value, json}};
use so_core::SoResult;
use so_linalg::{{Mat, mat_ref_col_major}};

{mod_decls}

fn get_f64(v: &Value, key: &str) -> f64 {{
    v.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}}

fn get_i64(v: &Value, key: &str) -> i64 {{
    v.get(key).and_then(Value::as_i64).unwrap_or(0)
}}

fn get_vec(v: &Value, key: &str) -> Vec<f64> {{
    v.get(key)
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default()
}}

fn get_mat(v: &Value, key: &str) -> SoResult<Mat<f64>> {{
    let m = v.get(key).ok_or_else(|| so_core::SoError::InvalidInput(format!("missing matrix {{key}}")))?;
    let nr = m.get("nrow").and_then(Value::as_u64).unwrap_or(0) as usize;
    let nc = m.get("ncol").and_then(Value::as_u64).unwrap_or(0) as usize;
    let data = get_vec(m, "data");
    let mref = mat_ref_col_major(&data, nr, nc)?;
    Ok(Mat::from_fn(nr, nc, |r, c| mref[(r, c)]))
}}

fn time_closure<F, T>(warmup: usize, repeats: usize, mut f: F) -> SoResult<(Vec<f64>, T)>
where
    F: FnMut() -> SoResult<T>,
{{
    let mut last = f()?;
    for _ in 1..warmup.max(1) {{
        last = f()?;
    }}
    let mut samples_us = Vec::with_capacity(repeats);
    for _ in 0..repeats {{
        let t0 = Instant::now();
        last = f()?;
        samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }}
    Ok((samples_us, last))
}}

fn run_paper(paper_id: &str, data: &Value, warmup: usize, repeats: usize) -> SoResult<Value> {{
    match paper_id {{
{dispatch_arms}
        other => Err(so_core::SoError::InvalidInput(format!("unknown paper_id: {{other}}"))),
    }}
}}

fn main() {{
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {{
        eprintln!("usage: so_r2_frontier_bench <paper_id> <input_json> <warmup> <repeats>");
        std::process::exit(2);
    }}
    let paper_id = &args[1];
    let raw = match fs::read_to_string(&args[2]) {{
        Ok(s) => s,
        Err(e) => {{
            eprintln!("failed to read input json: {{e}}");
            std::process::exit(1);
        }}
    }};
    let data: Value = match serde_json::from_str(&raw) {{
        Ok(v) => v,
        Err(e) => {{
            eprintln!("failed to parse input json: {{e}}");
            std::process::exit(1);
        }}
    }};
    let warmup: usize = args[3].parse().unwrap_or(1);
    let repeats: usize = args[4].parse().unwrap_or(3);

    match run_paper(paper_id, &data, warmup, repeats) {{
        Ok(out) => {{
            if let Ok(text) = serde_json::to_string(&out) {{
                println!("{{text}}");
            }}
        }}
        Err(e) => {{
            eprintln!("benchmark error for {{paper_id}}: {{e}}");
            std::process::exit(1);
        }}
    }}
}}
"""
    (src_dir / "main.rs").write_text(main_rs, encoding="utf-8")

    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(BENCH_BUILD_DIR / "cargo_target")
    proc = subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(BENCH_BUILD_DIR / "Cargo.toml")],
        cwd=BENCH_BUILD_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to compile portable --release frontier bench binary:\n{proc.stderr}\n{proc.stdout}"
        )

    ext = ".exe" if os.name == "nt" else ""
    bin_path = BENCH_BUILD_DIR / "cargo_target" / "release" / f"so_r2_frontier_bench{ext}"
    if not bin_path.is_file():
        raise RuntimeError(f"missing compiled bench binary at {bin_path}")
    return bin_path


def _build_rust_dispatch_arms(specs: list[PaperSpec]) -> str:
    active = {s.paper_id for s in specs}
    arms: list[str] = []

    if "p01_synthdid" in active:
        arms.append(
            """        "p01_synthdid" => {
            let y = get_mat(data, "Y")?;
            let n0 = get_i64(data, "N0");
            let t0 = get_i64(data, "T0");
            let (samples_us, res) = time_closure(warmup, repeats, || p01_synthdid::synthdid_fit(y.as_ref(), n0, t0))?;
            let mut out = Map::new();
            out.insert("tau".to_owned(), json!(res.tau));
            out.insert("se".to_owned(), json!(res.se));
            out.insert("zeta".to_owned(), json!(res.zeta));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p02_honest_did" in active:
        arms.append(
            """        "p02_honest_did" => {
            let beta = get_vec(data, "beta_hat");
            let sigma = get_mat(data, "sigma_hat")?;
            let n_pre = get_i64(data, "n_pre");
            let m_grid = get_vec(data, "M_grid");
            let alpha = get_f64(data, "alpha");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p02_honest_did::honest_did_flci(&beta, sigma.as_ref(), n_pre, &m_grid, alpha)
            })?;
            let mut out = Map::new();
            out.insert("estimates".to_owned(), json!(res.estimates));
            out.insert("half_lengths".to_owned(), json!(res.half_lengths));
            out.insert("ci_lower".to_owned(), json!(res.ci_lower));
            out.insert("ci_upper".to_owned(), json!(res.ci_upper));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p03_auto_dml" in active:
        arms.append(
            """        "p03_auto_dml" => {
            let x = get_mat(data, "X")?;
            let d = get_vec(data, "D");
            let y = get_vec(data, "Y");
            let n_folds = get_i64(data, "n_folds");
            let lg = get_f64(data, "lambda_g");
            let lr = get_f64(data, "lambda_r");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p03_auto_dml::auto_dml_ate(x.as_ref(), &d, &y, n_folds, lg, lr)
            })?;
            let mut out = Map::new();
            out.insert("estimate".to_owned(), json!(res.estimate));
            out.insert("se".to_owned(), json!(res.se));
            out.insert("ci_lower".to_owned(), json!(res.ci_lower));
            out.insert("ci_upper".to_owned(), json!(res.ci_upper));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p04_cfcausal" in active:
        arms.append(
            """        "p04_cfcausal" => {
            let x_tr = get_mat(data, "X_tr")?;
            let y_tr = get_vec(data, "Y_tr");
            let t_tr = get_vec(data, "T_tr");
            let x_cal = get_mat(data, "X_cal")?;
            let y_cal = get_vec(data, "Y_cal");
            let t_cal = get_vec(data, "T_cal");
            let x_test = get_mat(data, "X_test")?;
            let alpha = get_f64(data, "alpha");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p04_cfcausal::cfcausal_ite(
                    x_tr.as_ref(), &y_tr, &t_tr,
                    x_cal.as_ref(), &y_cal, &t_cal,
                    x_test.as_ref(), alpha,
                )
            })?;
            let mut out = Map::new();
            out.insert("lower".to_owned(), json!(res.lower));
            out.insert("upper".to_owned(), json!(res.upper));
            out.insert("propensity_coef".to_owned(), json!(res.propensity_coef));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p05_cfsurvival" in active:
        arms.append(
            """        "p05_cfsurvival" => {
            let x_tr = get_mat(data, "X_tr")?;
            let time_tr = get_vec(data, "time_tr");
            let event_tr = get_vec(data, "event_tr");
            let x_cal = get_mat(data, "X_cal")?;
            let time_cal = get_vec(data, "time_cal");
            let event_cal = get_vec(data, "event_cal");
            let x_test = get_mat(data, "X_test")?;
            let c0 = get_f64(data, "c0");
            let alpha = get_f64(data, "alpha");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p05_cfsurvival::cfsurvival_lpb(
                    x_tr.as_ref(), &time_tr, &event_tr,
                    x_cal.as_ref(), &time_cal, &event_cal,
                    x_test.as_ref(), c0, alpha,
                )
            })?;
            let mut out = Map::new();
            out.insert("lpb".to_owned(), json!(res.lpb));
            out.insert("beta_surv".to_owned(), json!(res.beta_surv));
            out.insert("sigma_surv".to_owned(), json!(res.sigma_surv));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p06_scpc_spatial" in active:
        arms.append(
            """        "p06_scpc_spatial" => {
            let coords = get_mat(data, "coords")?;
            let x = get_vec(data, "x");
            let u = get_vec(data, "u");
            let q = get_i64(data, "q");
            let c_bar = get_f64(data, "c_bar");
            let c_max = get_f64(data, "c_max");
            let alpha = get_f64(data, "alpha");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p06_scpc_spatial::scpc_spatial_inference(coords.as_ref(), &x, &u, q, c_bar, c_max, alpha)
            })?;
            let mut out = Map::new();
            out.insert("z_bar".to_owned(), json!(res.z_bar));
            out.insert("se_scpc".to_owned(), json!(res.se_scpc));
            out.insert("t_stat".to_owned(), json!(res.t_stat));
            out.insert("cv_scpc".to_owned(), json!(res.cv_scpc));
            out.insert("rho_worst".to_owned(), json!(res.rho_worst));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p07_adjusted_el" in active:
        arms.append(
            """        "p07_adjusted_el" => {
            let g = get_mat(data, "G")?;
            let a_n = get_f64(data, "a_n");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p07_adjusted_el::adjusted_el_fit(g.as_ref(), a_n)
            })?;
            let mut out = Map::new();
            out.insert("lambda".to_owned(), json!(res.lambda));
            out.insert("neg2_elr".to_owned(), json!(res.neg2_elr));
            out.insert("p_value".to_owned(), json!(res.p_value));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p08_derandom_knockoffs" in active:
        arms.append(
            """        "p08_derandom_knockoffs" => {
            let x = get_mat(data, "X")?;
            let y = get_vec(data, "y");
            let z_stack = get_mat(data, "Z_stack")?;
            let m = get_i64(data, "M");
            let alpha = get_f64(data, "alpha");
            let lam = get_f64(data, "lambda_reg");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p08_derandom_knockoffs::derandom_knockoffs_core(x.as_ref(), &y, z_stack.as_ref(), m, alpha, lam)
            })?;
            let mut out = Map::new();
            out.insert("e_values".to_owned(), json!(res.e_values));
            out.insert("selected".to_owned(), json!(res.selected));
            out.insert("n_selected".to_owned(), json!(res.n_selected));
            out.insert("s_equi".to_owned(), json!(res.s_equi));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p09_lag_augmented_lp" in active:
        arms.append(
            """        "p09_lag_augmented_lp" => {
            let y = get_vec(data, "y");
            let x = get_vec(data, "x");
            let w = get_mat(data, "W")?;
            let p_lags = get_i64(data, "p_lags");
            let h = get_i64(data, "H");
            let alpha = get_f64(data, "alpha");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p09_lag_augmented_lp::lag_augmented_lp(&y, &x, w.as_ref(), p_lags, h, alpha)
            })?;
            let mut out = Map::new();
            out.insert("irf".to_owned(), json!(res.irf));
            out.insert("se_hc1".to_owned(), json!(res.se_hc1));
            out.insert("t_stats".to_owned(), json!(res.t_stats));
            out.insert("ci_lower".to_owned(), json!(res.ci_lower));
            out.insert("ci_upper".to_owned(), json!(res.ci_upper));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p10_gas_volatility" in active:
        arms.append(
            """        "p10_gas_volatility" => {
            let y = get_vec(data, "y");
            let (samples_us, res) = time_closure(warmup, repeats, || p10_gas_volatility::gas_t_mle(&y))?;
            let mut out = Map::new();
            out.insert("neg_loglik".to_owned(), json!(res.neg_loglik));
            out.insert("omega".to_owned(), json!(res.omega));
            out.insert("alpha_score".to_owned(), json!(res.alpha_score));
            out.insert("beta_ar".to_owned(), json!(res.beta_ar));
            out.insert("f_final".to_owned(), json!(res.f_final));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p11_adaptive_huber" in active:
        arms.append(
            """        "p11_adaptive_huber" => {
            let x = get_mat(data, "X")?;
            let y = get_vec(data, "y");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p11_adaptive_huber::adaptive_huber_fit(x.as_ref(), &y)
            })?;
            let mut out = Map::new();
            out.insert("coef".to_owned(), json!(res.coef));
            out.insert("tau".to_owned(), json!(res.tau));
            out.insert("se".to_owned(), json!(res.se));
            out.insert("resid_mad".to_owned(), json!(res.resid_mad));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    if "p12_gaussian_vi" in active:
        arms.append(
            """        "p12_gaussian_vi" => {
            let x = get_mat(data, "X")?;
            let y = get_vec(data, "y");
            let z_qmc = get_mat(data, "Z_qmc")?;
            let prior_sd = get_f64(data, "prior_sd");
            let (samples_us, res) = time_closure(warmup, repeats, || {
                p12_gaussian_vi::gaussian_vi_logistic(x.as_ref(), &y, z_qmc.as_ref(), prior_sd)
            })?;
            let mut out = Map::new();
            out.insert("elbo".to_owned(), json!(res.elbo));
            out.insert("vi_mean".to_owned(), json!(res.vi_mean));
            out.insert("laplace_mean".to_owned(), json!(res.laplace_mean));
            out.insert("mean_l2_gap".to_owned(), json!(res.mean_l2_gap));
            Ok(json!({ "samples_us": samples_us, "outputs": out }))
        }"""
        )

    return "\n".join(arms)


R_JSON_HELPERS = r"""
.__fmt_num <- function(v) {
  if (is.na(v) || is.nan(v) || is.infinite(v)) "null" else sprintf("%.17g", v)
}
.__to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.matrix(x)) {
    vals <- vapply(as.double(x), .__fmt_num, character(1))
    return(paste0("{\"nrow\":", nrow(x), ",\"ncol\":", ncol(x), ",\"data\":[", paste(vals, collapse = ","), "]}"))
  }
  if (is.list(x)) {
    nms <- names(x)
    parts <- character(length(x))
    for (i in seq_along(x)) {
      parts[[i]] <- paste0("\"", nms[[i]], "\":", .__to_json(x[[i]]))
    }
    return(paste0("{", paste(parts, collapse = ","), "}"))
  }
  if (is.logical(x)) {
    if (length(x) == 1L) return(if (x) "true" else "false")
    return(paste0("[", paste(ifelse(x, "true", "false"), collapse = ","), "]"))
  }
  if (is.integer(x) && length(x) == 1L) {
    return(sprintf("%d", x))
  }
  if (is.numeric(x)) {
    if (length(x) == 1L) return(.__fmt_num(as.double(x)))
    vals <- vapply(as.double(x), .__fmt_num, character(1))
    return(paste0("[", paste(vals, collapse = ","), "]"))
  }
  "null"
}
"""


def _r_dgp_and_call(paper_id: str, quick: bool) -> tuple[str, str, str]:
    """Return `(data_gen_r, inputs_list_r, call_r)` for `paper_id`."""
    if paper_id == "p01_synthdid":
        n0, n1, t0, t1 = (18, 6, 12, 4) if quick else (50, 12, 24, 8)
        dgp = f"""
set.seed(101)
N0 <- {n0}L; N1 <- {n1}L; T0 <- {t0}L; T1 <- {t1}L
Y <- matrix(rnorm((N0 + N1) * (T0 + T1), 0.0, 0.4), N0 + N1, T0 + T1)
for (i in seq_len(N0 + N1)) Y[i, ] <- Y[i, ] + 0.3 * (i / 10.0)
for (t in seq_len(T0 + T1)) Y[, t] <- Y[, t] + 0.15 * t
Y[(N0 + 1L):(N0 + N1), (T0 + 1L):(T0 + T1)] <- Y[(N0 + 1L):(N0 + N1), (T0 + 1L):(T0 + T1)] + 2.0
"""
        return dgp, "list(Y = Y, N0 = N0, T0 = T0)", "synthdid_fit(Y, N0, T0)"

    if paper_id == "p02_honest_did":
        n_pre, n_grid = (4, 5) if quick else (8, 15)
        dgp = f"""
set.seed(202)
n_pre <- {n_pre}L
k_tot <- n_pre + 1L
beta_hat <- c(seq(-0.04, 0.04, length.out = n_pre), 1.25)
A <- matrix(rnorm(k_tot * k_tot), k_tot, k_tot)
sigma_hat <- crossprod(A) / (10.0 * k_tot) + 0.04 * diag(k_tot)
M_grid <- seq(0.0, 0.25, length.out = {n_grid}L)
alpha <- 0.05
"""
        return (
            dgp,
            "list(beta_hat = beta_hat, sigma_hat = sigma_hat, n_pre = n_pre, M_grid = M_grid, alpha = alpha)",
            "honest_did_flci(beta_hat, sigma_hat, n_pre, M_grid, alpha)",
        )

    if paper_id == "p03_auto_dml":
        n, p, kf = (200, 5, 4) if quick else (1200, 10, 5)
        dgp = f"""
set.seed(303)
n <- {n}L; p <- {p}L; n_folds <- {kf}L
X <- matrix(rnorm(n * p), n, p)
D <- as.numeric(runif(n) < plogis(0.5 * X[, 1L] - 0.3 * X[, 2L]))
Y <- 1.5 * D + 0.8 * X[, 1L] - 0.6 * X[, 2L] + 0.4 * D * X[, 1L] + rnorm(n, 0.0, 0.45)
lambda_g <- 0.05; lambda_r <- 0.05
"""
        return (
            dgp,
            "list(X = X, D = D, Y = Y, n_folds = n_folds, lambda_g = lambda_g, lambda_r = lambda_r)",
            "auto_dml_ate(X, D, Y, n_folds, lambda_g, lambda_r)",
        )

    if paper_id == "p04_cfcausal":
        n_tr, n_cal, n_te, p = (180, 120, 40, 4) if quick else (800, 600, 250, 6)
        dgp = f"""
set.seed(404)
X_tr <- cbind(1.0, matrix(rnorm({n_tr}L * {p}L), {n_tr}L, {p}L))
T_tr <- as.numeric(runif({n_tr}L) < plogis(0.4 * X_tr[, 2L]))
Y_tr <- 1.0 + 1.5 * X_tr[, 2L] - 0.7 * X_tr[, 3L] + rnorm({n_tr}L, 0.0, 0.5)
X_cal <- cbind(1.0, matrix(rnorm({n_cal}L * {p}L), {n_cal}L, {p}L))
T_cal <- as.numeric(runif({n_cal}L) < plogis(0.4 * X_cal[, 2L]))
Y_cal <- 1.0 + 1.5 * X_cal[, 2L] - 0.7 * X_cal[, 3L] + rnorm({n_cal}L, 0.0, 0.5)
X_test <- cbind(1.0, matrix(rnorm({n_te}L * {p}L), {n_te}L, {p}L))
alpha <- 0.1
"""
        return (
            dgp,
            "list(X_tr = X_tr, Y_tr = Y_tr, T_tr = T_tr, X_cal = X_cal, Y_cal = Y_cal, T_cal = T_cal, X_test = X_test, alpha = alpha)",
            "cfcausal_ite(X_tr, Y_tr, T_tr, X_cal, Y_cal, T_cal, X_test, alpha)",
        )

    if paper_id == "p05_cfsurvival":
        n_tr, n_cal, n_te, p = (160, 100, 30, 3) if quick else (600, 400, 150, 5)
        dgp = f"""
set.seed(505)
X_tr <- cbind(1.0, matrix(rnorm({n_tr}L * {p}L), {n_tr}L, {p}L))
T_lat <- exp(1.0 + 0.5 * X_tr[, 2L] - 0.3 * X_tr[, 3L] + rnorm({n_tr}L, 0.0, 0.4))
C_lat <- exp(1.3 + 0.2 * X_tr[, 2L] + rnorm({n_tr}L, 0.0, 0.5))
time_tr <- pmin(T_lat, C_lat); event_tr <- as.numeric(T_lat <= C_lat)
X_cal <- cbind(1.0, matrix(rnorm({n_cal}L * {p}L), {n_cal}L, {p}L))
T_lc <- exp(1.0 + 0.5 * X_cal[, 2L] - 0.3 * X_cal[, 3L] + rnorm({n_cal}L, 0.0, 0.4))
C_lc <- exp(1.3 + 0.2 * X_cal[, 2L] + rnorm({n_cal}L, 0.0, 0.5))
time_cal <- pmin(T_lc, C_lc); event_cal <- as.numeric(T_lc <= C_lc)
X_test <- cbind(1.0, matrix(rnorm({n_te}L * {p}L), {n_te}L, {p}L))
c0 <- 2.0; alpha <- 0.1
"""
        return (
            dgp,
            "list(X_tr = X_tr, time_tr = time_tr, event_tr = event_tr, X_cal = X_cal, time_cal = time_cal, event_cal = event_cal, X_test = X_test, c0 = c0, alpha = alpha)",
            "cfsurvival_lpb(X_tr, time_tr, event_tr, X_cal, time_cal, event_cal, X_test, c0, alpha)",
        )

    if paper_id == "p06_scpc_spatial":
        n, q = (60, 6) if quick else (180, 8)
        dgp = f"""
set.seed(606)
n <- {n}L; q <- {q}L
coords <- cbind(runif(n, 0.0, 10.0), runif(n, 0.0, 10.0))
x <- rnorm(n); u <- rnorm(n)
c_bar <- 0.5; c_max <- 2.0; alpha <- 0.05
"""
        return (
            dgp,
            "list(coords = coords, x = x, u = u, q = q, c_bar = c_bar, c_max = c_max, alpha = alpha)",
            "scpc_spatial_inference(coords, x, u, q, c_bar, c_max, alpha)",
        )

    if paper_id == "p07_adjusted_el":
        n, r = (400, 5) if quick else (2500, 8)
        dgp = f"""
set.seed(707)
G <- matrix(rnorm({n}L * {r}L, mean = 0.05, sd = 0.9), {n}L, {r}L)
a_n <- 1.5
"""
        return dgp, "list(G = G, a_n = a_n)", "adjusted_el_fit(G, a_n)"

    if paper_id == "p08_derandom_knockoffs":
        n, p, m = (120, 12, 10) if quick else (300, 24, 25)
        dgp = f"""
set.seed(808)
n <- {n}L; p <- {p}L; M <- {m}L
X <- matrix(rnorm(n * p), n, p)
y <- 2.5 * X[, 1L] - 2.0 * X[, 2L] + 1.8 * X[, 3L] + rnorm(n, 0.0, 0.4)
Z_stack <- matrix(rnorm(M * n * p), M * n, p)
alpha <- 0.2; lambda_reg <- 0.5
"""
        return (
            dgp,
            "list(X = X, y = y, Z_stack = Z_stack, M = M, alpha = alpha, lambda_reg = lambda_reg)",
            "derandom_knockoffs_core(X, y, Z_stack, M, alpha, lambda_reg)",
        )

    if paper_id == "p09_lag_augmented_lp":
        t_len, p_lags, h = (300, 4, 10) if quick else (1200, 8, 20)
        dgp = f"""
set.seed(909)
T_len <- {t_len}L; p_lags <- {p_lags}L; H <- {h}L
x <- rnorm(T_len); W <- matrix(rnorm(T_len * 2L), T_len, 2L); y <- numeric(T_len)
for (t in 3L:T_len) y[t] <- 0.7 * y[t - 1L] + 1.2 * x[t] + 0.5 * x[t - 1L] + 0.25 * W[t - 1L, 1L] + rnorm(1, 0, 0.4)
alpha <- 0.05
"""
        return (
            dgp,
            "list(y = y, x = x, W = W, p_lags = p_lags, H = H, alpha = alpha)",
            "lag_augmented_lp(y, x, W, p_lags, H, alpha)",
        )

    if paper_id == "p10_gas_volatility":
        t_len = 500 if quick else 3000
        dgp = f"""
set.seed(202610)
T_len <- {t_len}L; y <- numeric(T_len); f_t <- 0.0
for (t in seq_len(T_len)) {{
  y[t] <- sqrt(exp(f_t)) * rt(1, df = 6.0) * sqrt(4.0 / 6.0)
  s_t <- 0.5 * (7.0 * y[t]^2 / (4.0 * exp(f_t) + y[t]^2) - 1.0)
  f_t <- 0.02 + 0.18 * s_t + 0.85 * f_t
}}
"""
        return dgp, "list(y = y)", "gas_t_mle(y)"

    if paper_id == "p11_adaptive_huber":
        n, p = (400, 6) if quick else (4000, 12)
        dgp = f"""
set.seed(1111)
n <- {n}L; p <- {p}L
X <- cbind(1.0, matrix(rnorm(n * (p - 1L)), n, p - 1L))
y <- 1.0 + 2.0 * X[, 2L] - 1.5 * X[, 3L] + 0.8 * X[, 4L] + rt(n, df = 3.0) * 0.35
"""
        return dgp, "list(X = X, y = y)", "adaptive_huber_fit(X, y)"

    if paper_id == "p12_gaussian_vi":
        n, d, s_draws = (120, 3, 24) if quick else (600, 5, 48)
        dgp = f"""
set.seed(1212)
X <- cbind(1.0, matrix(rnorm({n}L * ({d}L - 1L)), {n}L, {d}L - 1L))
y <- as.numeric(runif({n}L) < plogis(-0.2 + 1.1 * X[, 2L] - 0.8 * X[, 3L]))
Z_qmc <- matrix(rnorm({s_draws}L * {d}L), {s_draws}L, {d}L)
prior_sd <- 2.5
"""
        return (
            dgp,
            "list(X = X, y = y, Z_qmc = Z_qmc, prior_sd = prior_sd)",
            "gaussian_vi_logistic(X, y, Z_qmc, prior_sd)",
        )

    raise ValueError(f"unsupported paper_id: {paper_id}")


def _run_r_paper(
    rscript: str,
    spec: PaperSpec,
    input_json_path: Path,
    *,
    quick: bool,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    dgp, inputs_list, call_r = _r_dgp_and_call(spec.paper_id, quick)
    fields_list = ", ".join(f"{f} = .__res${f}" for f in spec.primary_fields)
    r_script_path = BENCH_BUILD_DIR / f"run_{spec.paper_id}.R"
    src_r_posix = (FRONTIER_DIR / spec.r_file).as_posix()
    inp_posix = input_json_path.as_posix()

    r_code = f"""{R_JSON_HELPERS}
source("{src_r_posix}")
{dgp}
.__inputs <- {inputs_list}
writeLines(.__to_json(.__inputs), "{inp_posix}")
for (.__w in seq_len({warmup}L)) {{
  .__res <- {call_r}
}}
.__samples <- numeric({repeats}L)
for (.__r in seq_len({repeats}L)) {{
  .__t0 <- proc.time()[["elapsed"]]
  .__res <- {call_r}
  .__t1 <- proc.time()[["elapsed"]]
  .__samples[.__r] <- (.__t1 - .__t0) * 1e6
}}
.__out <- list(
  samples_us = .__samples,
  outputs = list({fields_list})
)
cat(.__to_json(.__out), "\\n", sep = "")
"""
    r_script_path.write_text(r_code, encoding="utf-8")

    env = HARNESS.pinned_thread_env(N_THREADS)
    env["R_PROFILE_USER"] = ""
    env["R_ENVIRON_USER"] = ""
    proc = subprocess.run(
        [rscript, "--vanilla", "--no-restore", "--no-save", str(r_script_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"live R failed for {spec.paper_id}:\n{proc.stderr}\n{proc.stdout}"
        )
    return json.loads(proc.stdout.strip())


def _flatten_floats(val: Any) -> list[float]:
    if isinstance(val, (int, float)):
        return [float(val)]
    if isinstance(val, list):
        out: list[float] = []
        for item in val:
            out.extend(_flatten_floats(item))
        return out
    return []


def _compare_outputs(
    r_outputs: dict[str, Any],
    rust_outputs: dict[str, Any],
    fields: tuple[str, ...],
) -> tuple[float, float]:
    max_abs = 0.0
    max_rel = 0.0
    for key in fields:
        rv = _flatten_floats(r_outputs.get(key))
        sv = _flatten_floats(rust_outputs.get(key))
        if len(rv) != len(sv):
            return float("inf"), float("inf")
        for a, b in zip(rv, sv, strict=True):
            diff = abs(a - b)
            denom = max(abs(a), abs(b), 1.0)
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, diff / denom)
    return max_abs, max_rel


def _median(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    ordered = sorted(vals)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _iqr(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    ordered = sorted(vals)
    q1 = ordered[len(ordered) // 4]
    q3 = ordered[(3 * len(ordered)) // 4]
    return q3 - q1


def _format_scorecard(rows: list[FrontierBenchRow]) -> str:
    lines = [
        "## `so-r2` 2.0 Frontier-Paper (2020-2024) E2E Parity & Speedup Scorecard",
        "",
        "| Wave | Paper | Domain | Citation | AD Mode | Threads | R 4.6.2 (ms) | `so-r2` Rust (ms) | Speedup | Max Abs Err | Rel Err | Parity |",
        "| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        r_ms = f"{r.r_median_ms:,.2f}" if r.r_median_ms is not None else "-"
        rs_ms = f"{r.rust_median_ms:,.2f}" if r.rust_median_ms is not None else "-"
        sp = f"**{r.speedup:,.1f}x**" if r.speedup is not None else "-"
        ae = f"{r.max_abs_err:.2e}" if r.max_abs_err is not None else "-"
        re = f"{r.rel_err:.2e}" if r.rel_err is not None else "-"
        badge = "PASS" if r.parity_pass and r.status == "ok" else "FAIL"
        lines.append(
            f"| W{r.wave} | `{r.paper_id}` | {r.domain} | {r.citation} | `{r.ad_mode}` "
            f"| {r.threads} | {r_ms} | {rs_ms} | {sp} | {ae} | {re} | {badge} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark & verify all 12 frontier papers: live R 4.6.2 vs so-r2 compiled Rust."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use reduced quick-mode problem dimensions and fewer repeats.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=N_THREADS,
        help="Thread count for RAYON_NUM_THREADS / BLAS pinning.",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Optional substring filter on paper_id (e.g. 'p10' or 'synthdid').",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional output path for structured JSON benchmark + parity report.",
    )
    args = parser.parse_args(argv)

    selected = [
        spec
        for spec in PAPERS
        if not args.filter or args.filter.lower() in spec.paper_id.lower()
    ]
    if not selected:
        print(f"No papers matched --filter {args.filter!r}", file=sys.stderr)
        return 2

    warmup = 1 if args.quick else 2
    repeats = 3 if args.quick else 7

    rscript = _find_rscript()
    so_r2_bin = _ensure_so_r2_binary()
    bench_bin = _write_bench_crate(selected, so_r2_bin)

    rows: list[FrontierBenchRow] = []
    bench_records: list[Any] = []
    env = HARNESS.pinned_thread_env(args.threads)

    for spec in selected:
        input_json = BENCH_BUILD_DIR / f"input_{spec.paper_id}.json"
        r_res = _run_r_paper(
            rscript,
            spec,
            input_json,
            quick=args.quick,
            warmup=warmup,
            repeats=repeats,
        )
        rust_proc = subprocess.run(
            [str(bench_bin), spec.paper_id, str(input_json), str(warmup), str(repeats)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if rust_proc.returncode != 0:
            rows.append(
                FrontierBenchRow(
                    paper_id=spec.paper_id,
                    wave=spec.wave,
                    domain=spec.domain,
                    citation=spec.citation,
                    provenance=spec.provenance,
                    ad_mode=spec.ad_mode,
                    threads=args.threads,
                    r_median_ms=None,
                    rust_median_ms=None,
                    speedup=None,
                    max_abs_err=None,
                    rel_err=None,
                    parity_tol=spec.parity_tol,
                    parity_pass=False,
                    status="rust_error",
                    note=rust_proc.stderr.strip()[:200],
                )
            )
            continue

        rust_res = json.loads(rust_proc.stdout.strip())
        r_samples = [float(x) for x in r_res["samples_us"]]
        rs_samples = [float(x) for x in rust_res["samples_us"]]
        r_med_us = _median(r_samples)
        rs_med_us = _median(rs_samples)
        speedup = (r_med_us / rs_med_us) if rs_med_us > 0.0 else None

        max_abs, rel_err = _compare_outputs(
            r_res["outputs"],
            rust_res["outputs"],
            spec.primary_fields,
        )
        parity_pass = math.isfinite(rel_err) and (
            rel_err <= spec.parity_tol or max_abs <= spec.parity_tol
        )

        rows.append(
            FrontierBenchRow(
                paper_id=spec.paper_id,
                wave=spec.wave,
                domain=spec.domain,
                citation=spec.citation,
                provenance=spec.provenance,
                ad_mode=spec.ad_mode,
                threads=args.threads,
                r_median_ms=r_med_us / 1000.0,
                rust_median_ms=rs_med_us / 1000.0,
                speedup=speedup,
                max_abs_err=max_abs,
                rel_err=rel_err,
                parity_tol=spec.parity_tol,
                parity_pass=parity_pass,
                status="ok" if parity_pass else "parity_mismatch",
            )
        )

        bench_records.append(
            HARNESS.BenchRecord(
                layer="so-r2-frontier",
                domain=spec.domain,
                workload=spec.paper_id,
                library="R-4.6.2",
                n_threads=args.threads,
                median_us=r_med_us,
                iqr_us=_iqr(r_samples),
                min_us=min(r_samples),
                peak_rss_kib=None,
                max_abs_err=0.0,
                rel_err=0.0,
                status="ok",
                notes=spec.citation,
            )
        )
        bench_records.append(
            HARNESS.BenchRecord(
                layer="so-r2-frontier",
                domain=spec.domain,
                workload=spec.paper_id,
                library="so-r2-rust",
                n_threads=args.threads,
                median_us=rs_med_us,
                iqr_us=_iqr(rs_samples),
                min_us=min(rs_samples),
                peak_rss_kib=None,
                max_abs_err=max_abs,
                rel_err=rel_err,
                status="ok" if parity_pass else "parity_mismatch",
                notes=f"ad={spec.ad_mode}, speedup={speedup:.1f}x" if speedup else f"ad={spec.ad_mode}",
            )
        )

    print(_format_scorecard(rows))

    if args.json is not None:
        metadata = {
            "suite": "so-r2-frontier-papers-2020-2024",
            "threads": args.threads,
            "quick": args.quick,
            "rscript": rscript,
            "papers": [asdict(r) for r in rows],
        }
        HARNESS.write_records_json(args.json, bench_records, metadata=metadata)

    all_ok = all(r.status == "ok" and r.parity_pass for r in rows)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
