//! Compiler-enforced two-crate external estimator plugin verification suite (Phase 5A).
//!
//! Proves mechanically—without adding a dummy workspace crate or modifying any domain crate—that
//! a completely independent external Rust library crate (`ext_poisson_plugin`, `#![forbid(unsafe_code)]`)
//! compiled via `rustc --edition 2024 --crate-type rlib -D warnings` and linked **exclusively**
//! against `{so_core, so_linalg, so_special, so_infer}` (zero domain crates in `--extern`) can:
//!
//! 1. Implement a nonlinear Stage-1 M-estimator (`PoissonStage`: column-equilibrated damped
//!    QR-Newton canonical Poisson log-link QMLE) producing `Estimate`, `GeneratedColumn` +
//!    `UpstreamPullback`, `ResamplingPlan`-backed `BootstrapJointEstimate` (via
//!    `draw_replicate_multiplicities` + centered LOO/LOCO `jackknife_deltas`), and Laplace
//!    `PosteriorDrawPlan` / `PosteriorEstimate`.
//! 2. Validate regular calendar spacing via the public `Rows::validate_regular_time_axis` seam
//!    (including `[i64::MIN, i64::MAX]` -> `u64::MAX`) without touching any `pub(crate)` internals.
//! 3. Compose seamlessly in a downstream consumer binary with unmodified `so-stats` and `so-reg`
//!    across `HC0`, `CR0`, `HAC(Bartlett(4))`, `HAC(QuadraticSpectral, AutoAndrews1991)`, panel
//!    `DriscollKraay`, paired BCa bootstrap, Bayesian posterior pairing, and `EvidenceReport`
//!    (`schema_version = 1`) JSON round-trips.

#![cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg",
    feature = "special"
))]
#![allow(
    unused_crate_dependencies,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration harness compiles and runs standalone external plugin crate via rustc"
)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

static HARNESS_COUNTER: AtomicU64 = AtomicU64::new(1);

/// RAII temporary directory guard guaranteeing cleanup on both pass and panic.
struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Reference every crate required by the two-crate `rustc` harness so Cargo builds their
/// `.rlib`s and records exact dependency fingerprints for this test binary.
#[inline(never)]
fn ensure_crates_linked() {
    let _ = std::any::type_name::<so_core::SoError>();
    let _ = std::any::type_name::<so_linalg::Mat<f64>>();
    let _ = std::any::type_name::<so_special::NeumaierSum>();
    let _ = std::any::type_name::<so_infer::Sample>();
    let _ = std::any::type_name::<so_stats::BootstrapMethod>();
    let _ = std::any::type_name::<so_reg::OlsModel>();
    let _ = std::any::type_name::<serde_json::Value>();
}

fn parse_le_hex_u64(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.len() != 16 {
        return None;
    }
    let mut bytes = [0_u8; 8];
    for (i, slot) in bytes.iter_mut().enumerate() {
        let pair = s.get(i * 2..i * 2 + 2)?;
        *slot = u8::from_str_radix(pair, 16).ok()?;
    }
    Some(u64::from_le_bytes(bytes))
}

fn parse_deps_from_fingerprint_dir(fp_dir: &Path, out: &mut HashMap<String, u64>) {
    let Ok(entries) = fs::read_dir(fp_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(deps) = val.get("deps").and_then(serde_json::Value::as_array) else {
            continue;
        };
        for dep in deps {
            let Some(arr) = dep.as_array() else {
                continue;
            };
            if let (Some(name), Some(hash)) = (
                arr.get(1).and_then(serde_json::Value::as_str),
                arr.get(3).and_then(serde_json::Value::as_u64),
            ) {
                out.insert(name.to_owned(), hash);
            }
        }
    }
}

fn read_exe_dep_fingerprints(exe: &Path, profile_dir: &Path) -> HashMap<String, u64> {
    let mut deps = HashMap::new();

    // Per-unit layout: `<profile>/build/<pkg>/<unit_hash>/out/<exe>`
    if let Some(unit_dir) = exe.parent().and_then(Path::parent) {
        let fp_dir = unit_dir.join("fingerprint");
        if fp_dir.is_dir() {
            parse_deps_from_fingerprint_dir(&fp_dir, &mut deps);
        }
    }
    if !deps.is_empty() {
        return deps;
    }

    // Classic layout: `<profile>/deps/<test_name>-<hash>` -> `<profile>/.fingerprint/*-<hash>/`
    let stem = exe.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
    if let Some((_, suffix)) = stem.rsplit_once('-') {
        let fp_root = profile_dir.join(".fingerprint");
        if let Ok(entries) = fs::read_dir(&fp_root) {
            let needle = format!("-{suffix}");
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir()
                    && path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.ends_with(&needle))
                {
                    parse_deps_from_fingerprint_dir(&path, &mut deps);
                }
            }
        }
    }

    deps
}

fn rlib_fingerprint(rlib_path: &Path, krate: &str, profile_dir: &Path) -> Option<u64> {
    let fp_name = format!("lib-{krate}");

    // Per-unit layout: `<unit_dir>/out/lib<krate>-<hash>.rlib`
    if let Some(unit_dir) = rlib_path.parent().and_then(Path::parent) {
        let fp_file = unit_dir.join("fingerprint").join(&fp_name);
        if let Ok(raw) = fs::read_to_string(&fp_file)
            && let Some(val) = parse_le_hex_u64(&raw)
        {
            return Some(val);
        }
    }

    // Classic layout: `<profile>/deps/lib<krate>-<hash>.rlib`
    let stem = rlib_path.file_stem()?.to_str()?;
    let prefix = format!("lib{krate}-");
    let hash = stem.strip_prefix(&prefix)?;
    let fp_root = profile_dir.join(".fingerprint");
    for pkg in [krate.replace('_', "-"), krate.to_owned()] {
        let fp_file = fp_root.join(format!("{pkg}-{hash}")).join(&fp_name);
        if let Ok(raw) = fs::read_to_string(&fp_file)
            && let Some(val) = parse_le_hex_u64(&raw)
        {
            return Some(val);
        }
    }

    None
}

fn discover_rlibs(needed: &[&str]) -> (Vec<PathBuf>, HashMap<String, PathBuf>) {
    ensure_crates_linked();
    let exe = std::env::current_exe().expect("current test executable path");
    let exe_mtime = fs::metadata(&exe)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH);

    let mut profile_dir = exe.parent().expect("exe parent").to_path_buf();
    for anc in exe.ancestors() {
        let name = anc.file_name().and_then(|s| s.to_str());
        if matches!(name, Some("deps" | "build"))
            && let Some(p) = anc.parent()
        {
            profile_dir = p.to_path_buf();
            break;
        }
    }

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let deps_dir = profile_dir.join("deps");
    if deps_dir.is_dir() {
        search_dirs.push(deps_dir);
    }
    let build_dir = profile_dir.join("build");
    if build_dir.is_dir()
        && let Ok(pkgs) = fs::read_dir(&build_dir)
    {
        for pkg in pkgs.flatten() {
            let pkg_path = pkg.path();
            if !pkg_path.is_dir() {
                continue;
            }
            if let Ok(hashes) = fs::read_dir(&pkg_path) {
                for h in hashes.flatten() {
                    let out_dir = h.path().join("out");
                    if out_dir.is_dir() {
                        search_dirs.push(out_dir);
                    }
                }
            }
        }
    }

    let expected_deps = read_exe_dep_fingerprints(&exe, &profile_dir);
    let mut candidates: HashMap<String, Vec<(SystemTime, PathBuf)>> = HashMap::new();

    for dir in &search_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("rlib") {
                continue;
            }
            if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                for &krate in needed {
                    let prefix = format!("lib{krate}-");
                    if fname.starts_with(&prefix) {
                        let mtime = entry
                            .metadata()
                            .and_then(|m| m.modified())
                            .unwrap_or(SystemTime::UNIX_EPOCH);
                        candidates
                            .entry(krate.to_owned())
                            .or_default()
                            .push((mtime, p.clone()));
                    }
                }
            }
        }
    }

    let mut found: HashMap<String, PathBuf> = HashMap::new();
    for (krate, mut list) in candidates {
        if let Some(&want_fp) = expected_deps.get(&krate)
            && let Some((_, exact)) = list.iter().find(|(_, p)| {
                rlib_fingerprint(p, &krate, &profile_dir).is_some_and(|fp| fp == want_fp)
            })
        {
            found.insert(krate, exact.clone());
            continue;
        }
        list.sort_by_key(|(t, _)| *t);
        if let Some((_, best)) = list.iter().rev().find(|(t, _)| *t <= exe_mtime) {
            found.insert(krate, best.clone());
        } else if let Some((_, newest)) = list.pop() {
            found.insert(krate, newest);
        }
    }

    for &krate in needed {
        assert!(
            found.contains_key(krate),
            "could not locate compiled rlib for `{krate}` under {}",
            profile_dir.display()
        );
    }

    (search_dirs, found)
}

/// Standalone external third-party library crate source (`ext_poisson_plugin`).
///
/// Linked strictly against `{so_core, so_linalg, so_special, so_infer}` with zero domain crates!
const EXT_POISSON_PLUGIN_RS: &str = r#"
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::sync::Arc;

use so_core::{SoError, SoResult, SoRng, validate_finite_slice};
use so_infer::{
    BootstrapJointEstimate, Estimate, GeneratedColumn, PosteriorDrawPlan, PosteriorEstimate,
    ResamplingPlan, ResamplingScheme, Rows, StageIdentity, UpstreamPullback,
    collect_bootstrap_outcomes,
};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, gram_xtx,
    validate_finite_mat,
};
use so_special::NeumaierSum;

const MAX_ETA_ABS: f64 = 500.0;
const MAX_IRLS_ITER: usize = 80;

struct PoissonEqFit {
    beta: Vec<f64>,
    scales: Vec<f64>,
    qr_wx: ColPivQrSolver,
    pearson_resid: Vec<f64>,
}

fn exact_pow2_scale(rms: f64) -> f64 {
    let exp = rms.log2().round() as i32;
    2.0_f64.powi(exp.clamp(-512, 512))
}

fn equilibrate_columns(x: MatRef<'_, f64>) -> SoResult<(Mat<f64>, Vec<f64>)> {
    let m = x.nrows();
    let p = x.ncols();
    let mf = m as f64;
    let mut scales = Vec::with_capacity(p);
    for j in 0..p {
        let mut ssq = NeumaierSum::new();
        for i in 0..m {
            let v = x[(i, j)];
            ssq.add(v * v);
        }
        let rms = (ssq.sum() / mf).sqrt();
        if !rms.is_finite() || rms == 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "PoissonStage: predictor column {j} has zero or non-finite norm"
            )));
        }
        scales.push(exact_pow2_scale(rms));
    }
    let x_eq = Mat::from_fn(m, p, |i, j| x[(i, j)] / scales[j]);
    Ok((x_eq, scales))
}

fn fit_poisson_weighted(
    x: MatRef<'_, f64>,
    y: &[f64],
    w_obs: &[f64],
) -> SoResult<PoissonEqFit> {
    let m = x.nrows();
    let p = x.ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "PoissonStage requires at least one predictor column".to_owned(),
        ));
    }
    if m <= p {
        return Err(SoError::InsufficientObservations {
            context: "PoissonStage residual degrees of freedom".to_owned(),
            required: p + 1,
            actual: m,
        });
    }
    if y.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "PoissonStage response length".to_owned(),
            expected: m,
            actual: y.len(),
        });
    }
    if w_obs.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "PoissonStage weights length".to_owned(),
            expected: m,
            actual: w_obs.len(),
        });
    }
    validate_finite_mat("x", x)?;
    validate_finite_slice("y", y)?;
    validate_finite_slice("weights", w_obs)?;

    let mut sum_w = NeumaierSum::new();
    let mut sum_wy = NeumaierSum::new();
    for i in 0..m {
        if y[i] < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "PoissonStage requires non-negative counts; y[{i}] = {}",
                y[i]
            )));
        }
        if w_obs[i] <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "PoissonStage requires strictly positive weights; w[{i}] = {}",
                w_obs[i]
            )));
        }
        sum_w.add(w_obs[i]);
        sum_wy.add(w_obs[i] * y[i]);
    }
    let total_wy = sum_wy.sum();
    if total_wy <= 0.0 || !total_wy.is_finite() {
        return Err(SoError::NumericalInstability(
            "PoissonStage requires strictly positive total count (all-zero counts rejected)"
                .to_owned(),
        ));
    }

    let (x_eq, scales) = equilibrate_columns(x)?;
    let y_bar = total_wy / sum_w.sum();
    let mut beta_eq = vec![0.0_f64; p];

    // If column 0 is constant, initialize intercept to log(y_bar) for immediate Newton convergence.
    let c0 = x_eq[(0, 0)];
    if c0 != 0.0 && (1..m).all(|i| x_eq[(i, 0)] == c0) {
        beta_eq[0] = y_bar.max(1.0e-3).ln() / c0;
    }

    let eval_obj = |b_eq: &[f64]| -> Option<f64> {
        let mut acc = NeumaierSum::new();
        for i in 0..m {
            let mut eta = 0.0_f64;
            for (j, &bj) in b_eq.iter().enumerate() {
                eta += x_eq[(i, j)] * bj;
            }
            if !eta.is_finite() || eta.abs() > MAX_ETA_ABS {
                return None;
            }
            let mu = eta.exp();
            if !mu.is_finite() {
                return None;
            }
            acc.add(w_obs[i] * (mu - y[i] * eta));
        }
        let f = acc.sum();
        f.is_finite().then_some(f)
    };

    let mut f_curr = eval_obj(&beta_eq).ok_or_else(|| {
        SoError::NumericalInstability("PoissonStage initial objective is non-finite".to_owned())
    })?;

    let mut converged = false;
    let mut xw = Mat::<f64>::zeros(m, p);
    let mut rw = vec![0.0_f64; m];
    let mut grad = vec![0.0_f64; p];
    let mut cand = vec![0.0_f64; p];

    for _iter in 0..MAX_IRLS_ITER {
        grad.fill(0.0);
        for i in 0..m {
            let mut eta = 0.0_f64;
            for (j, &bj) in beta_eq.iter().enumerate() {
                eta += x_eq[(i, j)] * bj;
            }
            if !eta.is_finite() || eta.abs() > MAX_ETA_ABS {
                return Err(SoError::NumericalInstability(
                    "PoissonStage log-rate diverged beyond [-500, 500] (count separation)"
                        .to_owned(),
                ));
            }
            let mu = eta.exp();
            let sw = (w_obs[i] * mu).sqrt();
            if !sw.is_finite() || sw <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "PoissonStage Fisher weight degenerated (count separation)".to_owned(),
                ));
            }
            let diff = w_obs[i] * (mu - y[i]);
            rw[i] = -diff / sw;
            for j in 0..p {
                let xij = x_eq[(i, j)];
                xw[(i, j)] = sw * xij;
                grad[j] += xij * diff;
            }
        }

        let qr = ColPivQrSolver::factor(xw.as_ref(), None)?;
        if qr.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "PoissonStage weighted design is rank-deficient (rank {} < {p})",
                qr.rank()
            )));
        }
        let step_col = qr.solve_ls(col_ref_from_slice(&rw))?;
        let step = col_to_vec(step_col.as_ref());
        let mut step_inf = 0.0_f64;
        let mut beta_inf = 0.0_f64;
        for j in 0..p {
            if !step[j].is_finite() {
                return Err(SoError::NumericalInstability(
                    "PoissonStage Newton step is non-finite".to_owned(),
                ));
            }
            step_inf = step_inf.max(step[j].abs());
            beta_inf = beta_inf.max(beta_eq[j].abs());
        }

        if step_inf <= 1.0e-13 * (1.0 + beta_inf) {
            for j in 0..p {
                beta_eq[j] += step[j];
            }
            converged = true;
            break;
        }

        if step_inf <= 1.0e-2 {
            // Local quadratic Newton basin: take full unit step directly.
            for j in 0..p {
                beta_eq[j] += step[j];
            }
            f_curr = eval_obj(&beta_eq).ok_or_else(|| {
                SoError::NumericalInstability(
                    "PoissonStage objective diverged in quadratic basin".to_owned(),
                )
            })?;
            continue;
        }

        let mut slope = 0.0_f64;
        for j in 0..p {
            slope += grad[j] * step[j];
        }
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        while alpha >= 2.0_f64.powi(-30) {
            for j in 0..p {
                cand[j] = beta_eq[j] + alpha * step[j];
            }
            if let Some(f_cand) = eval_obj(&cand)
                && f_cand <= f_curr + 1.0e-4 * alpha * slope
            {
                beta_eq.copy_from_slice(&cand);
                f_curr = f_cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Err(SoError::ConvergenceFailure {
                algorithm: "PoissonStage".to_owned(),
                iterations: _iter + 1,
                detail: "damped Newton Armijo line search failed".to_owned(),
            });
        }
    }

    if !converged {
        return Err(SoError::ConvergenceFailure {
            algorithm: "PoissonStage".to_owned(),
            iterations: MAX_IRLS_ITER,
            detail: "IRLS did not meet step tolerance within iteration budget".to_owned(),
        });
    }

    // Factor final converged weighted design once for exact QR-based pullbacks and covariance.
    let mut pearson_resid = Vec::with_capacity(m);
    for i in 0..m {
        let mut eta = 0.0_f64;
        for (j, &bj) in beta_eq.iter().enumerate() {
            eta += x_eq[(i, j)] * bj;
        }
        if !eta.is_finite() || eta.abs() > MAX_ETA_ABS {
            return Err(SoError::NumericalInstability(
                "PoissonStage converged log-rate exceeds stability bound".to_owned(),
            ));
        }
        let mu = eta.exp();
        let sw = (w_obs[i] * mu).sqrt();
        if !sw.is_finite() || sw <= 0.0 {
            return Err(SoError::NumericalInstability(
                "PoissonStage converged Fisher weight degenerated".to_owned(),
            ));
        }
        for j in 0..p {
            xw[(i, j)] = sw * x_eq[(i, j)];
        }
        let pr = w_obs[i] * (y[i] - mu) / sw;
        if !pr.is_finite() {
            return Err(SoError::NumericalInstability(
                "PoissonStage Pearson residual is non-finite".to_owned(),
            ));
        }
        pearson_resid.push(pr);
    }

    let qr_wx = ColPivQrSolver::factor(xw.as_ref(), None)?;
    if qr_wx.rank() < p {
        return Err(SoError::SingularMatrix(format!(
            "PoissonStage converged weighted design is rank-deficient (rank {} < {p})",
            qr_wx.rank()
        )));
    }

    let mut beta = Vec::with_capacity(p);
    for j in 0..p {
        let bj = beta_eq[j] / scales[j];
        if !bj.is_finite() {
            return Err(SoError::NumericalInstability(
                "PoissonStage unscaled coefficient overflowed".to_owned(),
            ));
        }
        beta.push(bj);
    }

    Ok(PoissonEqFit {
        beta,
        scales,
        qr_wx,
        pearson_resid,
    })
}

struct PoissonStageShared {
    fit_rows: Rows,
    stage_id: StageIdentity,
    label: String,
    beta: Vec<f64>,
    scales: Vec<f64>,
    qr_wx: ColPivQrSolver,
    pearson_resid: Vec<f64>,
}

struct PoissonPullback {
    shared: Arc<PoissonStageShared>,
    x_eval: Mat<f64>,
    mu_eval: Vec<f64>,
}

impl UpstreamPullback for PoissonPullback {
    fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
        let m_eval = self.mu_eval.len();
        if adjoint.len() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "PoissonPullback::pullback adjoint".to_owned(),
                expected: m_eval,
                actual: adjoint.len(),
            });
        }
        let p = self.shared.beta.len();
        let mut g_eq = Vec::with_capacity(p);
        for k in 0..p {
            let mut acc = NeumaierSum::new();
            for (j, (&adj_j, &mu_j)) in adjoint.iter().zip(self.mu_eval.iter()).enumerate() {
                let prod = adj_j * mu_j * self.x_eval[(j, k)];
                if !prod.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "PoissonPullback::pullback overflowed at eval row {j}, col {k}"
                    )));
                }
                acc.add(prod);
            }
            let gk = acc.sum() / self.shared.scales[k];
            if !gk.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "PoissonPullback::pullback gradient component {k} is non-finite"
                )));
            }
            g_eq.push(gk);
        }

        let q = self.shared.qr_wx.solve_x_xtx_inv_contrast(&g_eq)?;
        let mut c_up = Vec::with_capacity(self.shared.pearson_resid.len());
        for (&qi, &ri) in q.iter().zip(self.shared.pearson_resid.iter()) {
            let ci = qi * ri;
            if !ci.is_finite() {
                return Err(SoError::NumericalInstability(
                    "PoissonPullback::pullback contribution overflowed".to_owned(),
                ));
            }
            c_up.push(ci);
        }

        Estimate::from_upstream_pullback(
            &self.shared.fit_rows,
            &self.shared.stage_id,
            &c_up,
            self.shared.label.clone(),
        )
    }
}

/// External third-party canonical Poisson log-link QMLE Stage-1 estimator built strictly on
/// StatOxide's public kernel contracts (`so-core`, `so-linalg`, `so-special`, `so-infer`).
#[derive(Clone)]
pub struct PoissonStage {
    shared: Arc<PoissonStageShared>,
}

impl PoissonStage {
    /// Fit an unpenalized canonical Poisson log-link QMLE on `(rows, x, y)`.
    pub fn fit(
        rows: &Rows,
        x: MatRef<'_, f64>,
        y: &[f64],
        label: impl Into<String>,
    ) -> SoResult<Self> {
        if rows.len() != x.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "PoissonStage::fit rows".to_owned(),
                expected: rows.len(),
                actual: x.nrows(),
            });
        }
        let unit_w = vec![1.0_f64; x.nrows()];
        let fit = fit_poisson_weighted(x, y, &unit_w)?;
        Ok(Self {
            shared: Arc::new(PoissonStageShared {
                fit_rows: rows.clone(),
                stage_id: StageIdentity::new(),
                label: label.into(),
                beta: fit.beta,
                scales: fit.scales,
                qr_wx: fit.qr_wx,
                pearson_resid: fit.pearson_resid,
            }),
        })
    }

    /// Verify regular calendar spacing on `rows` through the public `so_infer::Rows` seam.
    pub fn check_regular_time_grid(rows: &Rows) -> SoResult<u64> {
        rows.validate_regular_time_axis()
    }

    /// Fitted canonical log-link coefficients $\hat{\beta}$.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.shared.beta
    }

    /// Produce a composable [`Estimate`] for fitted coefficient `coef_index`.
    pub fn estimate_coef(&self, coef_index: usize) -> SoResult<Estimate> {
        let p = self.shared.beta.len();
        if coef_index >= p {
            return Err(SoError::InvalidInput(format!(
                "PoissonStage::estimate_coef: coef_index {coef_index} out of bounds for {p} parameter(s)"
            )));
        }
        let mut c_eq = vec![0.0_f64; p];
        c_eq[coef_index] = 1.0 / self.shared.scales[coef_index];
        let q = self.shared.qr_wx.solve_x_xtx_inv_contrast(&c_eq)?;
        let mut signed = Vec::with_capacity(self.shared.pearson_resid.len());
        for (&qi, &ri) in q.iter().zip(self.shared.pearson_resid.iter()) {
            let ci = qi * ri;
            if !ci.is_finite() {
                return Err(SoError::NumericalInstability(
                    "PoissonStage::estimate_coef contribution overflowed".to_owned(),
                ));
            }
            signed.push(ci);
        }
        Estimate::from_stage_contributions_two_part(
            &self.shared.fit_rows,
            &self.shared.stage_id,
            self.shared.label.clone(),
            self.shared.beta[coef_index],
            0.0,
            0.0,
            &signed,
            format!("{}:beta[{coef_index}]", self.shared.label),
        )
    }

    /// Predict conditional rates $\hat{\mu}_E = \exp(X_E \hat{\beta})$ carrying exact reverse-mode
    /// [`UpstreamPullback`] for downstream `so-stats` and `so-reg` composition.
    pub fn predict(
        &self,
        eval_rows: &Rows,
        x_eval: MatRef<'_, f64>,
        pred_label: impl Into<String>,
    ) -> SoResult<GeneratedColumn> {
        if !eval_rows.same_root(&self.shared.fit_rows) {
            return Err(SoError::InvalidInput(
                "PoissonStage::predict: eval_rows does not belong to Stage-1 root Sample"
                    .to_owned(),
            ));
        }
        let m_eval = eval_rows.len();
        let p = self.shared.beta.len();
        if x_eval.nrows() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "PoissonStage::predict x_eval rows".to_owned(),
                expected: m_eval,
                actual: x_eval.nrows(),
            });
        }
        if x_eval.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "PoissonStage::predict x_eval cols".to_owned(),
                expected: p,
                actual: x_eval.ncols(),
            });
        }
        validate_finite_mat("x_eval", x_eval)?;

        let mut mu_eval = Vec::with_capacity(m_eval);
        for i in 0..m_eval {
            let mut eta = 0.0_f64;
            for j in 0..p {
                eta += x_eval[(i, j)] * self.shared.beta[j];
            }
            if !eta.is_finite() || eta.abs() > MAX_ETA_ABS {
                return Err(SoError::NumericalInstability(format!(
                    "PoissonStage::predict log-rate out of range at eval row {i}"
                )));
            }
            let mu = eta.exp();
            if !mu.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "PoissonStage::predict rate overflowed at eval row {i}"
                )));
            }
            mu_eval.push(mu);
        }

        let pb = Arc::new(PoissonPullback {
            shared: Arc::clone(&self.shared),
            x_eval: x_eval.to_owned_mat(),
            mu_eval: mu_eval.clone(),
        });
        GeneratedColumn::new(eval_rows.clone(), mu_eval, pred_label, pb)
    }

    /// Paired frequency-multiplicity bootstrap across `IidUnits`, `OneWayCluster`, and `TimeBlock`
    /// schemes sharing `plan`'s exact RNG draw sequence, with centered LOO/LOCO `jackknife_deltas`.
    pub fn bootstrap_with_plan(
        x: MatRef<'_, f64>,
        y: &[f64],
        plan: &ResamplingPlan,
    ) -> SoResult<BootstrapJointEstimate> {
        let m = plan.n_units();
        let p = x.ncols();
        if x.nrows() != m {
            return Err(SoError::DimensionMismatch {
                context: "PoissonStage::bootstrap_with_plan x rows".to_owned(),
                expected: m,
                actual: x.nrows(),
            });
        }
        if y.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "PoissonStage::bootstrap_with_plan y len".to_owned(),
                expected: m,
                actual: y.len(),
            });
        }
        let unit_w = vec![1.0_f64; m];
        let full = fit_poisson_weighted(x, y, &unit_w)?;

        let n_boot = plan.n_replicates();
        let mut counts = vec![0_u32; m];
        let mut outcomes: Vec<SoResult<Vec<f64>>> = Vec::with_capacity(n_boot);
        for b in 0..n_boot {
            let res = (|| -> SoResult<Vec<f64>> {
                let total = plan.draw_replicate_multiplicities(b, &mut counts)?;
                let n_active = counts.iter().filter(|&&c| c > 0).count();
                if total == 0 || n_active <= p {
                    return Err(SoError::SingularMatrix(format!(
                        "PoissonStage::bootstrap_with_plan: replicate {b} has {n_active} active row(s)"
                    )));
                }
                let mut x_act = Mat::<f64>::zeros(n_active, p);
                let mut y_act = Vec::with_capacity(n_active);
                let mut w_act = Vec::with_capacity(n_active);
                let total_f = total as f64;
                let mut out_r = 0usize;
                for (row_i, &c) in counts.iter().enumerate() {
                    if c == 0 {
                        continue;
                    }
                    y_act.push(y[row_i]);
                    w_act.push(f64::from(c) / total_f);
                    for j in 0..p {
                        x_act[(out_r, j)] = x[(row_i, j)];
                    }
                    out_r += 1;
                }
                Ok(fit_poisson_weighted(x_act.as_ref(), &y_act, &w_act)?.beta)
            })();
            outcomes.push(res);
        }

        let reps_vec = collect_bootstrap_outcomes("PoissonStage::bootstrap_with_plan", outcomes)?;
        let mut reps_flat = Vec::with_capacity(n_boot * p);
        for b_vec in reps_vec {
            reps_flat.extend_from_slice(&b_vec);
        }

        let jackknife_deltas = match plan.scheme() {
            ResamplingScheme::IidUnits => {
                if m <= p + 1 {
                    None
                } else {
                    let mut deltas = Vec::with_capacity(m * p);
                    let w_sub = vec![1.0_f64; m - 1];
                    let mut x_sub = Mat::<f64>::zeros(m - 1, p);
                    let mut y_sub = Vec::with_capacity(m - 1);
                    let mut ok = true;
                    for drop_u in 0..m {
                        y_sub.clear();
                        let mut dst = 0usize;
                        for src in 0..m {
                            if src == drop_u {
                                continue;
                            }
                            y_sub.push(y[src]);
                            for j in 0..p {
                                x_sub[(dst, j)] = x[(src, j)];
                            }
                            dst += 1;
                        }
                        match fit_poisson_weighted(x_sub.as_ref(), &y_sub, &w_sub) {
                            Ok(f_u) => {
                                for j in 0..p {
                                    let d = f_u.beta[j] - full.beta[j];
                                    if !d.is_finite() {
                                        ok = false;
                                        break;
                                    }
                                    deltas.push(d);
                                }
                            }
                            Err(_) => {
                                ok = false;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok { Some(deltas) } else { None }
                }
            }
            ResamplingScheme::OneWayCluster => {
                if let Some(g) = plan.jackknife_units() {
                    let mut deltas = Vec::with_capacity(g * p);
                    let mut dropped = vec![false; m];
                    let mut ok = true;
                    for drop_g in 0..g {
                        let Some(members) = plan.cluster_members(drop_g) else {
                            ok = false;
                            break;
                        };
                        let kept = m.saturating_sub(members.len());
                        if kept <= p {
                            ok = false;
                            break;
                        }
                        for &idx in members {
                            dropped[idx] = true;
                        }
                        let mut x_sub = Mat::<f64>::zeros(kept, p);
                        let mut y_sub = Vec::with_capacity(kept);
                        let w_sub = vec![1.0_f64; kept];
                        let mut dst = 0usize;
                        for src in 0..m {
                            if dropped[src] {
                                continue;
                            }
                            y_sub.push(y[src]);
                            for j in 0..p {
                                x_sub[(dst, j)] = x[(src, j)];
                            }
                            dst += 1;
                        }
                        for &idx in members {
                            dropped[idx] = false;
                        }
                        match fit_poisson_weighted(x_sub.as_ref(), &y_sub, &w_sub) {
                            Ok(f_g) => {
                                for j in 0..p {
                                    let d = f_g.beta[j] - full.beta[j];
                                    if !d.is_finite() {
                                        ok = false;
                                        break;
                                    }
                                    deltas.push(d);
                                }
                            }
                            Err(_) => {
                                ok = false;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok { Some(deltas) } else { None }
                } else {
                    None
                }
            }
            ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
        };

        BootstrapJointEstimate::from_replicates_with_deltas(
            plan.clone(),
            full.beta,
            reps_flat,
            jackknife_deltas,
            None,
        )
    }

    /// Generate paired 2D `(n_chains, n_draws)` Gaussian Laplace posterior draws around
    /// $(\hat{\beta}, \widehat{I}_F^{-1})$ bound to a nominal [`PosteriorDrawPlan`].
    pub fn laplace_posterior_draws(
        &self,
        n_chains: usize,
        n_draws: usize,
        seed: u64,
    ) -> SoResult<(PosteriorDrawPlan, Vec<PosteriorEstimate>)> {
        let p = self.shared.beta.len();
        let m = self.shared.pearson_resid.len();
        let eye = Mat::<f64>::identity(p, p);
        let mut q_mat = Mat::<f64>::zeros(m, p);
        self.shared
            .qr_wx
            .solve_x_xtx_inv_contrasts(eye.as_ref(), q_mat.as_mut())?;
        let cov_eq = gram_xtx(q_mat.as_ref()).expect("finite Gram matrix");
        let cov = Mat::from_fn(p, p, |r, c| {
            cov_eq[(r, c)] / (self.shared.scales[r] * self.shared.scales[c])
        });
        let chol = CholeskySolver::factor(cov.as_ref())?;
        let l_fac = chol.lower_factor();

        let plan = PosteriorDrawPlan::new(n_chains, n_draws, 0, 1, Some(seed), "laplace", 0)?;
        let total = plan.total_draws();
        let mut per_param = vec![vec![0.0_f64; total]; p];
        let parent_rng = SoRng::seed(seed);
        let mut z = vec![0.0_f64; p];

        for c in 0..n_chains {
            let mut rng = parent_rng.split_stream(c as u64);
            for d in 0..n_draws {
                for slot in &mut z {
                    *slot = rng.standard_normal();
                }
                let idx = c * n_draws + d;
                for j in 0..p {
                    let mut acc = self.shared.beta[j];
                    for (k, &zk) in z.iter().enumerate().take(j + 1) {
                        acc += l_fac[(j, k)] * zk;
                    }
                    per_param[j][idx] = acc;
                }
            }
        }

        let mut estimates = Vec::with_capacity(p);
        for (j, draws) in per_param.into_iter().enumerate() {
            estimates.push(PosteriorEstimate::from_draws(
                plan.clone(),
                draws,
                format!("{}:beta[{j}]", self.shared.label),
            )?);
        }
        Ok((plan, estimates))
    }
}
"#;

/// Downstream analyst consumer binary linking `ext_poisson_plugin` + `so-stats` + `so-reg` + `so-infer`.
const CONSUMER_SUITE_RS: &str = r#"
#![forbid(unsafe_code)]

use std::collections::HashSet;

use ext_poisson_plugin::PoissonStage;
use so_core::{HacKernel, SoError, SoResult};
use so_infer::{
    BootstrapCiMethod, EVIDENCE_SCHEMA_VERSION, EvidenceParadigm, EvidenceReport, HacBandwidth,
    HacSpec, InferenceRequest, InferenceStatus, InferenceVcov, PosteriorIntervalKind,
    ResamplingPlan, Sample,
};
use so_linalg::Mat;
use so_reg::{DesignColumn, OlsModel};
use so_stats::{bootstrap_subgroup_mean_with_plan, mean_estimate, mean_generated};

const FORBIDDEN_KEYS: &[&str] = &[
    "unit_ids",
    "cluster_ids",
    "timestamps",
    "contributions",
    "residuals",
    "draws",
    "replicates",
    "unconstrained_draws",
    "jackknife_loo",
];

fn assert_no_forbidden_keys(val: &serde_json::Value) {
    match val {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                assert!(
                    !FORBIDDEN_KEYS.contains(&k.as_str()),
                    "EvidenceReport leaked forbidden raw key `{k}`"
                );
                assert_no_forbidden_keys(v);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                assert_no_forbidden_keys(item);
            }
        }
        _ => {}
    }
}

fn assert_valid_evidence_json(report: &EvidenceReport, expected_paradigm: EvidenceParadigm) {
    assert_eq!(report.schema_version, EVIDENCE_SCHEMA_VERSION);
    assert_eq!(report.paradigm, expected_paradigm);
    let check_codes: HashSet<&str> = report
        .verified_checks
        .iter()
        .map(|c| c.code.as_str())
        .collect();
    let assump_codes: HashSet<&str> = report
        .unverified_assumptions
        .iter()
        .map(|a| a.code.as_str())
        .collect();
    assert!(!check_codes.is_empty());
    assert!(!assump_codes.is_empty());
    assert!(
        check_codes.is_disjoint(&assump_codes),
        "overlapping verified_checks and unverified_assumptions"
    );

    let json_str = serde_json::to_string(report).expect("serialize EvidenceReport");
    let parsed_val: serde_json::Value =
        serde_json::from_str(&json_str).expect("parse EvidenceReport JSON");
    assert_no_forbidden_keys(&parsed_val);
    let roundtrip: EvidenceReport =
        serde_json::from_str(&json_str).expect("round-trip EvidenceReport");
    assert_eq!(roundtrip.schema_version, EVIDENCE_SCHEMA_VERSION);
    assert_eq!(roundtrip.paradigm, expected_paradigm);
    assert_eq!(roundtrip.verified_checks.len(), report.verified_checks.len());
    assert_eq!(
        roundtrip.unverified_assumptions.len(),
        report.unverified_assumptions.len()
    );
}

struct Fixture60 {
    ids: Vec<i64>,
    clusters: Vec<i64>,
    timestamps: Vec<i64>,
    treat: Vec<f64>,
    w_aux: Vec<f64>,
    y_cnt: Vec<f64>,
    y2_out: Vec<f64>,
    x1: Mat<f64>,
    x_t1: Mat<f64>,
    x_t0: Mat<f64>,
}

fn build_fixture_60() -> Fixture60 {
    let n = 60usize;
    let ids: Vec<i64> = (1000..1000 + n as i64).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i / 5) as i64).collect();
    let timestamps: Vec<i64> = (0..n).map(|i| 1000 + 7 * (i as i64)).collect();
    let treat: Vec<f64> = (0..n)
        .map(|i| if i % 3 == 1 || i % 7 == 0 { 1.0 } else { 0.0 })
        .collect();
    let z_cov: Vec<f64> = (0..n)
        .map(|i| 0.8 * (0.37 * ((i + 1) as f64)).sin() + 0.35 * (0.19 * ((i + 2) as f64)).cos())
        .collect();
    let w_aux: Vec<f64> = (0..n)
        .map(|i| 0.6 * (0.29 * ((i + 1) as f64)).cos() - 0.25 * (((i % 5) as f64) - 2.0))
        .collect();
    let y_cnt: Vec<f64> = (0..n)
        .map(|i| {
            let eta = 0.35 + 0.55 * treat[i] - 0.40 * z_cov[i]
                + 0.20 * (0.25 * (clusters[i] as f64)).sin();
            let bump = if (i * 5 + 3) % 4 >= 2 { 0.85 } else { 0.15 };
            (eta.exp() + bump).floor()
        })
        .collect();
    let y2_out: Vec<f64> = (0..n)
        .map(|i| 1.2 + 0.75 * y_cnt[i] - 0.50 * w_aux[i] + 0.30 * (0.41 * ((i + 1) as f64)).sin())
        .collect();

    let x1 = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => treat[i],
        _ => z_cov[i],
    });
    let x_t1 = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => 1.0,
        _ => z_cov[i],
    });
    let x_t0 = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => 0.0,
        _ => z_cov[i],
    });

    Fixture60 {
        ids,
        clusters,
        timestamps,
        treat,
        w_aux,
        y_cnt,
        y2_out,
        x1,
        x_t1,
        x_t0,
    }
}

fn assert_close(got: f64, expected: f64, tol: f64, label: &str) {
    let diff = (got - expected).abs();
    assert!(
        diff < tol,
        "{label}: got={got:.15}, expected={expected:.15}, diff={diff:.3e} >= tol={tol:.1e}"
    );
}

#[test]
fn external_plugin_multistage_score_identity_ird_irr_stage2_ols_hc0_cr0_hac_dk() -> SoResult<()> {
    let fx = build_fixture_60();
    let sample = Sample::new(&fx.ids, Some(&fx.clusters))?.with_time_axis(&fx.timestamps)?;
    let rows = sample.rows();

    let stage = PoissonStage::fit(&rows, fx.x1.as_ref(), &fx.y_cnt, "poisson_s1")?;
    let beta = stage.coefficients();
    assert_close(beta[0], 0.534079826321968, 1e-12, "beta[0]");
    assert_close(beta[1], 0.512435117447499, 1e-12, "beta[1]");
    assert_close(beta[2], -0.395688641833358, 1e-12, "beta[2]");

    let hc0 = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0 = InferenceRequest::new(InferenceVcov::Cr0);
    let hac4 = InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(4)));
    let hac_qs_andrews = InferenceRequest::new(InferenceVcov::Hac(HacSpec {
        kernel: HacKernel::QuadraticSpectral,
        bandwidth: HacBandwidth::AutoAndrews1991,
    }));

    // 1. Exact Training-Sample Score Identity: mean_generated(mu_train) == mean_estimate(y_cnt).
    let mu_train = stage.predict(&rows, fx.x1.as_ref(), "mu_train")?;
    let m_gen_train = mean_generated(&mu_train)?;
    let m_y_direct = mean_estimate(&rows, &fx.y_cnt)?;
    assert_close(m_gen_train.value(), m_y_direct.value(), 1e-13, "score_id value");
    for (name, req) in [("hc0", &hc0), ("cr0", &cr0), ("hac4", &hac4)] {
        let i_gen = m_gen_train.infer(req)?;
        let i_dir = m_y_direct.infer(req)?;
        assert_close(
            i_gen.std_error.expect("se"),
            i_dir.std_error.expect("se"),
            1e-13,
            &format!("score_id {name}"),
        );
    }
    let score_diff = m_gen_train.try_sub(&m_y_direct)?;
    let score_diff_hc0 = score_diff.infer(&hc0)?;
    assert!(
        score_diff_hc0.status == InferenceStatus::Degenerate
            || score_diff_hc0.std_error.unwrap_or(1.0) < 1e-13,
        "training-sample contribution identity residual SE too large: {:?}",
        score_diff_hc0.std_error
    );

    // 2. Counterfactual IRD & IRR sharing the exact same PoissonStage identity.
    let mu1 = stage.predict(&rows, fx.x_t1.as_ref(), "mu_t1")?;
    let mu0 = stage.predict(&rows, fx.x_t0.as_ref(), "mu_t0")?;
    let m1 = mean_generated(&mu1)?;
    let m0 = mean_generated(&mu0)?;
    let ird = m1.try_sub(&m0)?;
    let irr = m1.try_div(&m0)?;

    assert_close(ird.value(), 1.163874716717185, 1e-12, "IRD value");
    assert_close(
        ird.infer(&hc0)?.std_error.expect("ird hc0"),
        0.131940377526655,
        1e-12,
        "IRD HC0",
    );
    assert_close(
        ird.infer(&cr0)?.std_error.expect("ird cr0"),
        0.182465308794622,
        1e-12,
        "IRD CR0",
    );
    assert_close(
        ird.infer(&hac4)?.std_error.expect("ird hac4"),
        0.143895847755208,
        1e-12,
        "IRD HAC4",
    );

    assert_close(irr.value(), 1.669351316019390, 1e-12, "IRR value");
    assert_close(
        irr.infer(&hc0)?.std_error.expect("irr hc0"),
        0.096587631608429,
        1e-12,
        "IRR HC0",
    );
    assert_close(
        irr.infer(&cr0)?.std_error.expect("irr cr0"),
        0.132814621818032,
        1e-12,
        "IRR CR0",
    );
    assert_close(
        irr.infer(&hac4)?.std_error.expect("irr hac4"),
        0.100836769037876,
        1e-12,
        "IRR HAC4",
    );

    // 3. Stage-2 Generated-Regressor OLS (`so_reg::OlsModel::estimate_columns`) consuming external `GeneratedColumn`.
    let ones = vec![1.0_f64; 60];
    let s2_slope = OlsModel::estimate_columns(
        &rows,
        &[
            DesignColumn::Fixed(&ones),
            DesignColumn::Generated(&mu_train),
            DesignColumn::Fixed(&fx.w_aux),
        ],
        &fx.y2_out,
        1,
        "s2_ols_on_poisson_mu",
    )?;
    assert_close(s2_slope.value(), 0.687752223296916, 1e-12, "Stage-2 OLS alpha_1");
    assert_close(
        s2_slope.infer(&hc0)?.std_error.expect("s2 hc0"),
        0.032756736853995,
        1e-12,
        "Stage-2 OLS HC0",
    );
    assert_close(
        s2_slope.infer(&cr0)?.std_error.expect("s2 cr0"),
        0.042148865445404,
        1e-12,
        "Stage-2 OLS CR0",
    );
    assert_close(
        s2_slope.infer(&hac4)?.std_error.expect("s2 hac4"),
        0.037155303555536,
        1e-12,
        "Stage-2 OLS HAC4",
    );

    // 4. HAC QuadraticSpectral + AutoAndrews1991 succeeds across all 3 multi-stage targets.
    for est in [&ird, &irr, &s2_slope] {
        let out = est.infer(&hac_qs_andrews)?;
        assert_eq!(out.status, InferenceStatus::Ok);
        assert!(out.std_error.expect("qs andrews se") > 0.0);
    }

    // 5. Shared StageIdentity deduplication + EvidenceReport (`upstream_stage_pullback` verified check).
    let exp_irr = irr.explain(&hac4)?;
    let s1_leaves = exp_irr
        .leaves
        .iter()
        .filter(|l| l.label == "poisson_s1")
        .count();
    assert_eq!(s1_leaves, 1, "shared Stage-1 PoissonStage must deduplicate to 1 leaf");
    let rep_irr = irr.evidence(&hac4)?;
    assert_eq!(rep_irr, exp_irr.to_evidence_report());
    assert_valid_evidence_json(&rep_irr, EvidenceParadigm::FirstOrderAsymptotic);
    assert!(
        rep_irr
            .verified_checks
            .iter()
            .any(|c| c.code == "upstream_stage_pullback"),
        "expected upstream_stage_pullback verified check on external multi-stage Estimate"
    );

    // 6. Frozen Stage-1 negative control: ignoring UpstreamPullback misstates SEs by > 40% (IRD) / > 10% (Stage-2).
    let frozen_ird_vals: Vec<f64> = mu1
        .values()
        .iter()
        .zip(mu0.values().iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let frozen_ird_se = mean_estimate(&rows, &frozen_ird_vals)?
        .infer(&hc0)?
        .std_error
        .expect("frozen ird se");
    assert!((frozen_ird_se - 0.131940377526655).abs() > 0.40 * 0.131940377526655);

    let frozen_s2 = OlsModel::estimate_columns(
        &rows,
        &[
            DesignColumn::Fixed(&ones),
            DesignColumn::Fixed(mu_train.values()),
            DesignColumn::Fixed(&fx.w_aux),
        ],
        &fx.y2_out,
        1,
        "frozen_s2",
    )?;
    let frozen_s2_se = frozen_s2.infer(&hc0)?.std_error.expect("frozen s2 se");
    assert!((frozen_s2_se - 0.032756736853995).abs() > 0.10 * 0.032756736853995);

    // 7. Panel Driscoll-Kraay: 5 firms x 12 periods (duplicate timestamps -> HAC rejected,
    //    DriscollKraay(0) == CR0(time) bit-for-bit, DriscollKraay(3) succeeds with external pullback!).
    let n_firms = 5usize;
    let n_periods = 12usize;
    let pan_ts: Vec<i64> = (0..n_firms * n_periods)
        .map(|i| 2000 + (i % n_periods) as i64)
        .collect();
    let pan_sample = Sample::new(&fx.ids, Some(&pan_ts))?.with_time_axis(&pan_ts)?;
    let pan_rows = pan_sample.rows();
    let pan_stage = PoissonStage::fit(&pan_rows, fx.x1.as_ref(), &fx.y_cnt, "pan_poisson")?;
    let pan_mu1 = pan_stage.predict(&pan_rows, fx.x_t1.as_ref(), "pan_mu1")?;
    let pan_mu0 = pan_stage.predict(&pan_rows, fx.x_t0.as_ref(), "pan_mu0")?;
    let pan_ird = mean_generated(&pan_mu1)?.try_sub(&mean_generated(&pan_mu0)?)?;
    assert!(matches!(pan_ird.infer(&hac4), Err(SoError::InvalidInput(_))));
    let dk0_se = pan_ird
        .infer(&InferenceRequest::new(InferenceVcov::DriscollKraay(
            HacSpec::newey_west(0),
        )))?
        .std_error
        .expect("dk0 se");
    let cr0_time_se = pan_ird.infer(&cr0)?.std_error.expect("cr0 time se");
    assert_eq!(dk0_se.to_bits(), cr0_time_se.to_bits());
    let dk3 = pan_ird.infer(&InferenceRequest::new(InferenceVcov::DriscollKraay(
        HacSpec::newey_west(3),
    )))?;
    assert_eq!(dk3.status, InferenceStatus::Ok);
    assert!(dk3.std_error.expect("dk3 se") > 0.0);

    // 8. Failure contracts: singular design & all-zero counts fail loudly.
    let x_sing = Mat::from_fn(60, 2, |_, _| 1.0);
    assert!(matches!(
        PoissonStage::fit(&rows, x_sing.as_ref(), &fx.y_cnt, "sing"),
        Err(SoError::SingularMatrix(_))
    ));
    let y_zeros = vec![0.0_f64; 60];
    assert!(matches!(
        PoissonStage::fit(&rows, fx.x1.as_ref(), &y_zeros, "zeros"),
        Err(SoError::NumericalInstability(_))
    ));

    // Also verify single-stage estimate_coef from external plugin.
    let b1_est = stage.estimate_coef(1)?;
    assert_close(b1_est.value(), 0.512435117447499, 1e-12, "estimate_coef(1)");
    assert!(b1_est.infer(&cr0)?.std_error.expect("b1 cr0 se") > 0.0);

    Ok(())
}

#[test]
fn external_plugin_regular_time_axis_seam() -> SoResult<()> {
    let fx = build_fixture_60();
    let sample = Sample::new(&fx.ids, Some(&fx.clusters))?.with_time_axis(&fx.timestamps)?;
    assert_eq!(PoissonStage::check_regular_time_grid(&sample.rows())?, 7);

    // Full i64 range `[i64::MIN, i64::MAX]` -> `u64::MAX`.
    let extreme = Sample::new(&[1, 2], None)?.with_time_axis(&[i64::MIN, i64::MAX])?;
    assert_eq!(
        PoissonStage::check_regular_time_grid(&extreme.rows())?,
        u64::MAX
    );

    // Missing TimeAxis, scrambled, gapped, duplicate, and < 2 rows all fail loudly.
    let no_ts = Sample::new(&fx.ids, None)?;
    assert!(matches!(
        PoissonStage::check_regular_time_grid(&no_ts.rows()),
        Err(SoError::InvalidInput(_))
    ));
    let scrambled = sample.select(&[1000, 1002, 1001, 1003])?;
    assert!(matches!(
        PoissonStage::check_regular_time_grid(&scrambled),
        Err(SoError::InvalidInput(_))
    ));
    let gapped = sample.select(&[1000, 1001, 1003])?;
    assert!(matches!(
        PoissonStage::check_regular_time_grid(&gapped),
        Err(SoError::InvalidInput(_))
    ));
    let dup = Sample::new(&[1, 2, 3], None)?.with_time_axis(&[5, 5, 10])?;
    assert!(matches!(
        PoissonStage::check_regular_time_grid(&dup.rows()),
        Err(SoError::InvalidInput(_))
    ));
    let single = sample.select(&[1000])?;
    assert!(matches!(
        PoissonStage::check_regular_time_grid(&single),
        Err(SoError::InsufficientObservations { .. })
    ));
    Ok(())
}

#[test]
fn external_plugin_paired_resampling_and_laplace_posterior_evidence() -> SoResult<()> {
    let fx = build_fixture_60();
    let sample = Sample::new(&fx.ids, Some(&fx.clusters))?.with_time_axis(&fx.timestamps)?;
    let rows = sample.rows();
    let sub_mask: Vec<bool> = fx.treat.iter().map(|&t| t > 0.5).collect();
    let sub_rows = rows.filter(&sub_mask)?;
    let sub_y2: Vec<f64> = fx
        .y2_out
        .iter()
        .zip(sub_mask.iter())
        .filter_map(|(&v, &keep)| keep.then_some(v))
        .collect();
    let x_ols = Mat::from_fn(60, 2, |i, j| if j == 0 { 1.0 } else { fx.treat[i] });

    // 1. Paired ResamplingPlan across IID and OneWayCluster composing external PoissonStage
    //    with unmodified `so_stats::bootstrap_subgroup_mean_with_plan` and `so_reg::OlsModel::bootstrap_with_plan`!
    for plan in [
        ResamplingPlan::iid(&rows, 119, 42)?,
        ResamplingPlan::one_way_cluster(&rows, 119, 42)?,
    ] {
        let bs_pois = PoissonStage::bootstrap_with_plan(fx.x1.as_ref(), &fx.y_cnt, &plan)?
            .component(1)?;
        let bs_sub_mean = bootstrap_subgroup_mean_with_plan(&plan, &sub_rows, &sub_y2)?;
        let bs_ols = OlsModel::bootstrap_with_plan(x_ols.as_ref(), &fx.y2_out, &plan)?
            .component(1)?;

        let cross_ratio = bs_pois.try_div(&bs_sub_mean)?;
        let cross_diff = bs_ols.try_sub(&bs_pois)?;
        let ci_ratio = cross_ratio
            .ci(BootstrapCiMethod::Bca, 0.95)?
            .expect("paired ratio BCa");
        assert!(ci_ratio.lower < cross_ratio.estimate() && cross_ratio.estimate() < ci_ratio.upper);
        let ci_diff = cross_diff
            .ci(BootstrapCiMethod::Bca, 0.95)?
            .expect("paired diff BCa");
        assert!(ci_diff.lower < cross_diff.estimate() && cross_diff.estimate() < ci_diff.upper);

        let rep_bs = cross_ratio.evidence("pois_beta1 / sub_y2", BootstrapCiMethod::Bca, 0.95)?;
        assert_valid_evidence_json(&rep_bs, EvidenceParadigm::ResamplingBootstrap);
    }

    // Duplicate `seed = 42` separate ResamplingPlans MUST be rejected on pairing!
    let p_a = ResamplingPlan::iid(&rows, 49, 42)?;
    let p_b = ResamplingPlan::iid(&rows, 49, 42)?;
    let est_a = PoissonStage::bootstrap_with_plan(fx.x1.as_ref(), &fx.y_cnt, &p_a)?.component(1)?;
    let est_b = OlsModel::bootstrap_with_plan(x_ols.as_ref(), &fx.y2_out, &p_b)?.component(1)?;
    assert!(matches!(est_a.try_sub(&est_b), Err(SoError::InvalidInput(_))));

    // 2. External Laplace PosteriorDrawPlan + PosteriorEstimate paired ratio, diagnostics & EvidenceReport.
    let stage = PoissonStage::fit(&rows, fx.x1.as_ref(), &fx.y_cnt, "poisson_s1")?;
    let (plan_1, post_1) = stage.laplace_posterior_draws(2, 200, 42)?;
    let (plan_2, post_2) = stage.laplace_posterior_draws(2, 200, 42)?;
    assert!(!plan_1.is_same_plan(&plan_2));
    assert!(matches!(
        post_1[1].try_div(&post_2[0]),
        Err(SoError::InvalidInput(_))
    ));

    let post_ratio = post_1[1].try_div(&post_1[0])?;
    assert!(post_ratio.r_hat()? < 1.05);
    assert!(post_ratio.ess_bulk()? > 100.0);
    let hpd = post_ratio
        .credible_interval(PosteriorIntervalKind::ShortestHpd, 0.95)?
        .expect("shortest HPD");
    assert!(hpd.lower < post_ratio.median() && post_ratio.median() < hpd.upper);
    let rep_post = post_ratio.evidence(PosteriorIntervalKind::ShortestHpd, 0.95)?;
    assert_valid_evidence_json(&rep_post, EvidenceParadigm::BayesianPosterior);

    Ok(())
}
"#;

#[test]
fn external_poisson_plugin_compiles_kernel_only_and_composes_across_domains() {
    let needed = [
        "so_core",
        "so_linalg",
        "so_special",
        "so_infer",
        "so_stats",
        "so_reg",
        "serde_json",
    ];
    let (search_dirs, rlibs) = discover_rlibs(&needed);

    let seq = HARNESS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!(
        "statoxide_phase5_ext_plugin_{}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&work_dir).expect("create external plugin temp dir");
    let _cleanup_guard = TempDirGuard(work_dir.clone());

    let plugin_src = work_dir.join("ext_poisson_plugin.rs");
    let plugin_rlib = work_dir.join("libext_poisson_plugin.rlib");
    let consumer_src = work_dir.join("consumer_suite.rs");
    let consumer_bin = work_dir.join("consumer_suite_bin");

    fs::write(&plugin_src, EXT_POISSON_PLUGIN_RS).expect("write ext_poisson_plugin.rs");
    fs::write(&consumer_src, CONSUMER_SUITE_RS).expect("write consumer_suite.rs");

    // Step 1: Compile standalone external plugin `rlib` linked EXCLUSIVELY against kernel crates
    // (`so_core`, `so_linalg`, `so_special`, `so_infer`) — ZERO domain crates in `--extern`!
    // Pass args via a `@response` file (one literal UTF-8 arg per line) to avoid Windows' 32 KiB
    // CreateProcess command-line length limit (`ERROR_FILENAME_EXCED_RANGE`, code 206).
    let mut plugin_args: Vec<String> = vec![
        "--edition".to_owned(),
        "2024".to_owned(),
        "--crate-type".to_owned(),
        "rlib".to_owned(),
        "--crate-name".to_owned(),
        "ext_poisson_plugin".to_owned(),
        "-D".to_owned(),
        "warnings".to_owned(),
    ];
    for dir in &search_dirs {
        plugin_args.push("-L".to_owned());
        plugin_args.push(format!("dependency={}", dir.display()));
    }
    for krate in ["so_core", "so_linalg", "so_special", "so_infer"] {
        let p = &rlibs[krate];
        plugin_args.push("--extern".to_owned());
        plugin_args.push(format!("{krate}={}", p.display()));
    }
    plugin_args.push(plugin_src.display().to_string());
    plugin_args.push("-o".to_owned());
    plugin_args.push(plugin_rlib.display().to_string());

    let plugin_args_path = work_dir.join("rustc_plugin_args.txt");
    fs::write(&plugin_args_path, plugin_args.join("\n")).expect("write rustc_plugin_args.txt");

    let plugin_out = Command::new("rustc")
        .arg(format!("@{}", plugin_args_path.display()))
        .output()
        .expect("spawn rustc for ext_poisson_plugin");
    assert!(
        plugin_out.status.success(),
        "ext_poisson_plugin failed kernel-only compilation!\n--- STDERR ---\n{}",
        String::from_utf8_lossy(&plugin_out.stderr)
    );
    assert!(plugin_rlib.is_file());

    // Step 2: Compile consumer test binary linking `ext_poisson_plugin` + domain crates + `serde_json`.
    let mut consumer_args: Vec<String> = vec![
        "--edition".to_owned(),
        "2024".to_owned(),
        "--test".to_owned(),
        "--crate-name".to_owned(),
        "phase5_plugin_consumer".to_owned(),
        "-D".to_owned(),
        "warnings".to_owned(),
    ];
    for dir in &search_dirs {
        consumer_args.push("-L".to_owned());
        consumer_args.push(format!("dependency={}", dir.display()));
    }
    consumer_args.push("-L".to_owned());
    consumer_args.push(format!("dependency={}", work_dir.display()));
    consumer_args.push("--extern".to_owned());
    consumer_args.push(format!("ext_poisson_plugin={}", plugin_rlib.display()));
    for krate in needed {
        let p = &rlibs[krate];
        consumer_args.push("--extern".to_owned());
        consumer_args.push(format!("{krate}={}", p.display()));
    }
    consumer_args.push(consumer_src.display().to_string());
    consumer_args.push("-o".to_owned());
    consumer_args.push(consumer_bin.display().to_string());

    let consumer_args_path = work_dir.join("rustc_consumer_args.txt");
    fs::write(&consumer_args_path, consumer_args.join("\n"))
        .expect("write rustc_consumer_args.txt");

    let consumer_out = Command::new("rustc")
        .arg(format!("@{}", consumer_args_path.display()))
        .output()
        .expect("spawn rustc for consumer_suite");
    assert!(
        consumer_out.status.success(),
        "consumer_suite failed compilation!\n--- STDERR ---\n{}",
        String::from_utf8_lossy(&consumer_out.stderr)
    );

    // Step 3: Execute consumer test binary and assert every test passes.
    let run_out = Command::new(&consumer_bin)
        .arg("--nocapture")
        .output()
        .expect("execute phase5_plugin_consumer");
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    let stderr = String::from_utf8_lossy(&run_out.stderr);
    assert!(
        run_out.status.success(),
        "phase5_plugin_consumer tests failed!\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}"
    );
}
