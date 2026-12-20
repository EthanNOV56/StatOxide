//! Derivative-free optimization: Nelder–Mead simplex (with Gao–Han 2012 adaptive
//! parameters) and Powell's conjugate direction-set method backed by [`crate::root1d::brent_min`].

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_non_negative, validate_positive};
use so_linalg::{axpy, l2_norm, scal, xpby};

use crate::root1d::brent_min;
use crate::traits::{OptimResult, OptimStatus, ScalarObjective, validate_x0};

/// Configuration for the Nelder–Mead simplex optimizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NelderMeadConfig {
    /// Maximum number of simplex iterations (default `2000`; when `None`, uses `400 * dim`).
    pub max_iter: Option<usize>,
    /// Function-value spread tolerance $\max_k |f(v_k) - f(v_0)|$ (default `1e-12`).
    pub f_tol: f64,
    /// Simplex infinity-norm diameter tolerance $\max_k \|v_k - v_0\|_\infty$ (default `1e-12`).
    pub x_tol: f64,
    /// Relative perturbation factor for building the initial simplex on non-zero coordinates (default `0.05`).
    pub initial_step: f64,
    /// Use Gao & Han (2012) dimension-adaptive parameters when `dim >= 2` (default `true`).
    pub adaptive: bool,
}

impl Default for NelderMeadConfig {
    fn default() -> Self {
        Self {
            max_iter: None,
            f_tol: 1e-12,
            x_tol: 1e-12,
            initial_step: 0.05,
            adaptive: true,
        }
    }
}

impl NelderMeadConfig {
    /// Validate Nelder–Mead configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        if let Some(m) = self.max_iter
            && m == 0
        {
            return Err(SoError::InvalidInput(
                "NelderMeadConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("NelderMeadConfig::f_tol", self.f_tol)?;
        validate_non_negative("NelderMeadConfig::x_tol", self.x_tol)?;
        validate_positive("NelderMeadConfig::initial_step", self.initial_step)?;
        Ok(())
    }
}

fn eval_safe<F: ScalarObjective + ?Sized>(obj: &F, x: &[f64], n_evals: &mut usize) -> f64 {
    *n_evals += 1;
    match obj.value(x) {
        Ok(v) if v.is_finite() => v,
        _ => f64::INFINITY,
    }
}

/// Minimize a scalar objective without derivatives using the Nelder–Mead simplex algorithm
/// with Gao–Han (2012) adaptive parameters for arbitrary dimension $p$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `x0` or `config`
/// is invalid, or [`SoError::NumericalInstability`] if `obj.value(x0)` is non-finite.
pub fn nelder_mead<F: ScalarObjective + ?Sized>(
    obj: &F,
    x0: &[f64],
    config: &NelderMeadConfig,
) -> SoResult<OptimResult> {
    validate_x0(x0)?;
    config.validate()?;

    let n = x0.len();
    let max_iter = config.max_iter.unwrap_or_else(|| (400 * n).max(500));

    // Gao & Han (2012) adaptive parameters for n >= 2; classic parameters for n == 1.
    let (alpha, beta, gamma, delta) = if config.adaptive && n >= 2 {
        let nf = n as f64;
        (1.0, 1.0 + 2.0 / nf, 0.75 - 0.5 / nf, 1.0 - 1.0 / nf)
    } else {
        (1.0, 2.0, 0.5, 0.5)
    };

    let mut n_evals = 0usize;
    let f0 = obj.value(x0)?;
    n_evals += 1;
    if !f0.is_finite() {
        return Err(SoError::NumericalInstability(
            "nelder_mead: objective returned non-finite value at x0".to_owned(),
        ));
    }

    let mut verts: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    let mut vals: Vec<f64> = Vec::with_capacity(n + 1);
    verts.push(x0.to_vec());
    vals.push(f0);

    for j in 0..n {
        let mut v = x0.to_vec();
        let step = if v[j] != 0.0 {
            config.initial_step * v[j]
        } else {
            0.00025
        };
        v[j] += step;
        let fv = eval_safe(obj, &v, &mut n_evals);
        verts.push(v);
        vals.push(fv);
    }

    let mut order: Vec<usize> = (0..=n).collect();
    let mut centroid = vec![0.0_f64; n];
    let mut x_ref = vec![0.0_f64; n];
    let mut x_trial = vec![0.0_f64; n];

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;

    for iter in 0..max_iter {
        order.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
        let best = order[0];
        let second_worst = order[n - 1];
        let worst = order[n];

        let mut diam = 0.0_f64;
        let mut f_spread = 0.0_f64;
        for &idx in &order[1..] {
            f_spread = f_spread.max((vals[idx] - vals[best]).abs());
            for (vi, &vb) in verts[idx].iter().zip(verts[best].iter()) {
                diam = diam.max((vi - vb).abs());
            }
        }
        if diam <= config.x_tol && f_spread <= config.f_tol {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        // Centroid of the n best vertices (excluding worst)
        centroid.fill(0.0);
        for &idx in &order[..n] {
            axpy(1.0, &verts[idx], &mut centroid)?;
        }
        scal(1.0 / (n as f64), &mut centroid);

        // Reflection: x_ref = centroid + alpha * (centroid - x_worst)
        x_ref.copy_from_slice(&centroid);
        axpy(-1.0, &verts[worst], &mut x_ref)?;
        xpby(&centroid, alpha, &mut x_ref)?;
        let f_ref = eval_safe(obj, &x_ref, &mut n_evals);

        if f_ref < vals[best] {
            // Expansion: x_trial = centroid + beta * (x_ref - centroid)
            x_trial.copy_from_slice(&x_ref);
            axpy(-1.0, &centroid, &mut x_trial)?;
            xpby(&centroid, beta, &mut x_trial)?;
            let f_exp = eval_safe(obj, &x_trial, &mut n_evals);
            if f_exp < f_ref {
                verts[worst].copy_from_slice(&x_trial);
                vals[worst] = f_exp;
            } else {
                verts[worst].copy_from_slice(&x_ref);
                vals[worst] = f_ref;
            }
        } else if f_ref < vals[second_worst] {
            verts[worst].copy_from_slice(&x_ref);
            vals[worst] = f_ref;
        } else {
            // Contraction (outside if f_ref < vals[worst], inside otherwise)
            let do_shrink = if f_ref < vals[worst] {
                x_trial.copy_from_slice(&x_ref);
                axpy(-1.0, &centroid, &mut x_trial)?;
                xpby(&centroid, gamma, &mut x_trial)?;
                let f_con = eval_safe(obj, &x_trial, &mut n_evals);
                if f_con <= f_ref {
                    verts[worst].copy_from_slice(&x_trial);
                    vals[worst] = f_con;
                    false
                } else {
                    true
                }
            } else {
                x_trial.copy_from_slice(&centroid);
                axpy(-1.0, &verts[worst], &mut x_trial)?;
                xpby(&centroid, -gamma, &mut x_trial)?;
                let f_con = eval_safe(obj, &x_trial, &mut n_evals);
                if f_con < vals[worst] {
                    verts[worst].copy_from_slice(&x_trial);
                    vals[worst] = f_con;
                    false
                } else {
                    true
                }
            };

            if do_shrink {
                x_trial.copy_from_slice(&verts[best]);
                for &idx in &order[1..] {
                    axpy(-1.0, &x_trial, &mut verts[idx])?;
                    xpby(&x_trial, delta, &mut verts[idx])?;
                    vals[idx] = eval_safe(obj, &verts[idx], &mut n_evals);
                }
            }
        }
    }

    order.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
    let best = order[0];
    let worst = order[n];
    let spread = (vals[worst] - vals[best]).abs();

    Ok(OptimResult {
        x: verts[best].clone(),
        value: vals[best],
        grad: None,
        grad_norm: spread,
        iterations,
        n_evals,
        converged: status == OptimStatus::Converged,
        status,
        inv_hessian: None,
    })
}

/// Configuration for Powell's derivative-free direction-set optimizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowellConfig {
    /// Maximum number of outer direction-set cycles (default `500`).
    pub max_iter: usize,
    /// Relative objective tolerance across a full cycle (default `1e-12`).
    pub f_tol: f64,
    /// Infinity-norm step tolerance across a full cycle (default `1e-12`).
    pub x_tol: f64,
    /// Tolerance passed to 1D [`crate::root1d::brent_min`] line minimizations (default `1e-12`).
    pub line_tol: f64,
}

impl Default for PowellConfig {
    fn default() -> Self {
        Self {
            max_iter: 500,
            f_tol: 1e-12,
            x_tol: 1e-12,
            line_tol: 1e-12,
        }
    }
}

impl PowellConfig {
    /// Validate Powell configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "PowellConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("PowellConfig::f_tol", self.f_tol)?;
        validate_non_negative("PowellConfig::x_tol", self.x_tol)?;
        validate_positive("PowellConfig::line_tol", self.line_tol)?;
        Ok(())
    }
}

/// Minimize $f(x + t d)$ along direction `d` using downhill bracketing followed by [`brent_min`].
fn minimize_along_dir<F: ScalarObjective + ?Sized>(
    obj: &F,
    x: &mut [f64],
    f_cur: &mut f64,
    dir: &[f64],
    line_tol: f64,
    work: &mut [f64],
    n_evals: &mut usize,
) -> SoResult<()> {
    let dir_norm = l2_norm(dir);
    if dir_norm == 0.0 || !dir_norm.is_finite() {
        return Ok(());
    }

    let mut eval_line = |t: f64| -> f64 {
        work.copy_from_slice(x);
        if axpy(t, dir, work).is_err() {
            return f64::INFINITY;
        }
        eval_safe(obj, work, n_evals)
    };

    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    let h = 0.1 / dir_norm.max(1.0);
    let mut a = 0.0_f64;
    let fa = *f_cur;
    let mut b = h;
    let mut fb = eval_line(b);

    let (lo, hi) = if fb > fa {
        let c = -h;
        let fc = eval_line(c);
        if fc >= fa {
            (-h, h)
        } else {
            b = c;
            fb = fc;
            let mut bracket = (a.min(b), a.max(b));
            for _ in 0..45 {
                let next = b + phi * (b - a);
                if next.abs() > 1e6 {
                    bracket = (a.min(b), a.max(b));
                    break;
                }
                let f_next = eval_line(next);
                if f_next > fb {
                    bracket = (a.min(next), a.max(next));
                    break;
                }
                a = b;
                b = next;
                fb = f_next;
                bracket = (a.min(b), a.max(b));
            }
            bracket
        }
    } else {
        let mut bracket = (a.min(b), a.max(b));
        for _ in 0..45 {
            let next = b + phi * (b - a);
            if next.abs() > 1e6 {
                bracket = (a.min(b), a.max(b));
                break;
            }
            let f_next = eval_line(next);
            if f_next > fb {
                bracket = (a.min(next), a.max(next));
                break;
            }
            a = b;
            b = next;
            fb = f_next;
            bracket = (a.min(b), a.max(b));
        }
        bracket
    };

    if lo >= hi {
        return Ok(());
    }

    if let Ok((t_min, f_min)) = brent_min(eval_line, lo, hi, line_tol, 150)
        && f_min < *f_cur
    {
        axpy(t_min, dir, x)?;
        *f_cur = f_min;
    } else if fb < *f_cur {
        axpy(b, dir, x)?;
        *f_cur = fb;
    }
    Ok(())
}

/// Minimize a scalar objective without derivatives using Powell's conjugate direction-set
/// method backed by 1D [`crate::root1d::brent_min`] line minimizations and Powell's
/// linear-independence direction replacement safeguard.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `x0` or `config`
/// is invalid, or [`SoError::NumericalInstability`] if `obj.value(x0)` is non-finite.
pub fn powell<F: ScalarObjective + ?Sized>(
    obj: &F,
    x0: &[f64],
    config: &PowellConfig,
) -> SoResult<OptimResult> {
    validate_x0(x0)?;
    config.validate()?;

    let n = x0.len();
    let mut x = x0.to_vec();
    let mut n_evals = 1usize;
    let mut f_cur = obj.value(&x)?;
    if !f_cur.is_finite() {
        return Err(SoError::NumericalInstability(
            "powell: objective returned non-finite value at x0".to_owned(),
        ));
    }

    let mut dirs: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let mut e = vec![0.0_f64; n];
            e[j] = 1.0;
            e
        })
        .collect();

    let mut x_start = vec![0.0_f64; n];
    let mut x_extrap = vec![0.0_f64; n];
    let mut d_new = vec![0.0_f64; n];
    let mut work = vec![0.0_f64; n];

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut last_step_norm = f64::INFINITY;

    for iter in 0..config.max_iter {
        iterations = iter + 1;
        x_start.copy_from_slice(&x);
        let f_start = f_cur;

        let mut max_drop = 0.0_f64;
        let mut ibig = 0usize;

        for (idx, dir) in dirs.iter().enumerate() {
            let f_before = f_cur;
            minimize_along_dir(
                obj,
                &mut x,
                &mut f_cur,
                dir,
                config.line_tol,
                &mut work,
                &mut n_evals,
            )?;
            let drop = f_before - f_cur;
            if drop > max_drop {
                max_drop = drop;
                ibig = idx;
            }
        }

        let mut step_inf = 0.0_f64;
        for ((dn, &xn), &xs) in d_new.iter_mut().zip(x.iter()).zip(x_start.iter()) {
            let diff = xn - xs;
            *dn = diff;
            step_inf = step_inf.max(diff.abs());
        }
        last_step_norm = step_inf;

        let df = (f_start - f_cur).abs();
        let f_scale = f_start.abs() + f_cur.abs() + 1e-15;
        if 2.0 * df <= config.f_tol * f_scale && step_inf <= config.x_tol {
            status = OptimStatus::Converged;
            break;
        }

        // Extrapolated point p_e = 2 * p_n - p_0
        for ((xe, &xn), &xs) in x_extrap.iter_mut().zip(x.iter()).zip(x_start.iter()) {
            *xe = 2.0 * xn - xs;
        }
        let f_extrap = eval_safe(obj, &x_extrap, &mut n_evals);

        // Powell's modified replacement criterion to preserve linearly independent directions
        if f_extrap < f_start {
            let lhs =
                2.0 * (f_start - 2.0 * f_cur + f_extrap) * (f_start - f_cur - max_drop).powi(2);
            let rhs = max_drop * (f_start - f_extrap).powi(2);
            if lhs < rhs {
                let dn_norm = l2_norm(&d_new);
                if dn_norm > 1e-15 {
                    scal(1.0 / dn_norm, &mut d_new);
                    minimize_along_dir(
                        obj,
                        &mut x,
                        &mut f_cur,
                        &d_new,
                        config.line_tol,
                        &mut work,
                        &mut n_evals,
                    )?;
                    if ibig < n - 1 {
                        let (left, right) = dirs.split_at_mut(n - 1);
                        left[ibig].copy_from_slice(&right[0]);
                    }
                    dirs[n - 1].copy_from_slice(&d_new);
                }
            }
        }
    }

    Ok(OptimResult {
        x,
        value: f_cur,
        grad: None,
        grad_norm: last_step_norm,
        iterations,
        n_evals,
        converged: status == OptimStatus::Converged,
        status,
        inv_hessian: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rosenbrock;
    impl ScalarObjective for Rosenbrock {
        fn value(&self, x: &[f64]) -> SoResult<f64> {
            let mut sum = 0.0;
            for i in 0..(x.len() - 1) {
                let a = 1.0 - x[i];
                let b = x[i + 1] - x[i] * x[i];
                sum += a * a + 100.0 * b * b;
            }
            Ok(sum)
        }
    }

    struct Beale;
    impl ScalarObjective for Beale {
        fn value(&self, x: &[f64]) -> SoResult<f64> {
            let t1 = 1.5 - x[0] + x[0] * x[1];
            let t2 = 2.25 - x[0] + x[0] * x[1] * x[1];
            let t3 = 2.625 - x[0] + x[0] * x[1].powi(3);
            Ok(t1 * t1 + t2 * t2 + t3 * t3)
        }
    }

    #[test]
    fn nelder_mead_solves_rosenbrock_and_beale_to_high_precision() {
        let cfg = NelderMeadConfig {
            max_iter: Some(5000),
            f_tol: 1e-22,
            x_tol: 1e-12,
            ..NelderMeadConfig::default()
        };

        let res_r = nelder_mead(&Rosenbrock, &[-1.2, 1.0], &cfg).unwrap();
        assert!(res_r.converged, "status={:?}", res_r.status);
        assert!((res_r.x[0] - 1.0).abs() < 1e-10, "x={:?}", res_r.x);
        assert!((res_r.x[1] - 1.0).abs() < 1e-10, "x={:?}", res_r.x);
        assert!(res_r.value < 1e-20);

        let res_b = nelder_mead(&Beale, &[0.5, 0.2], &cfg).unwrap();
        assert!(res_b.converged);
        assert!((res_b.x[0] - 3.0).abs() < 1e-10, "x={:?}", res_b.x);
        assert!((res_b.x[1] - 0.5).abs() < 1e-10, "x={:?}", res_b.x);
    }

    #[test]
    fn powell_solves_rosenbrock_and_beale_to_high_precision() {
        let cfg = PowellConfig {
            max_iter: 1000,
            f_tol: 1e-15,
            x_tol: 1e-12,
            line_tol: 1e-13,
        };

        let res_r = powell(&Rosenbrock, &[-1.2, 1.0], &cfg).unwrap();
        assert!(res_r.converged, "status={:?}", res_r.status);
        assert!((res_r.x[0] - 1.0).abs() < 1e-10, "x={:?}", res_r.x);
        assert!((res_r.x[1] - 1.0).abs() < 1e-10, "x={:?}", res_r.x);

        let res_b = powell(&Beale, &[0.5, 0.2], &cfg).unwrap();
        assert!(res_b.converged);
        assert!((res_b.x[0] - 3.0).abs() < 1e-10, "x={:?}", res_b.x);
        assert!((res_b.x[1] - 0.5).abs() < 1e-10, "x={:?}", res_b.x);
    }
}
