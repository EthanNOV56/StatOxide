//! Strong Wolfe (Nocedal & Wright Algorithms 3.5–3.6) and projected Armijo
//! backtracking line search with non-finite objective safeguards.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_positive};

use crate::traits::{Bounds, DiffObjective, ScalarObjective, vec_dot};

/// Current iterate snapshot supplied to line-search routines.
#[derive(Debug, Clone, Copy)]
pub struct LineSearchPoint<'a> {
    /// Current iterate $x_k$.
    pub x: &'a [f64],
    /// Objective value $f(x_k)$.
    pub f: f64,
    /// Gradient $\nabla f(x_k)$.
    pub grad: &'a [f64],
}

/// Result returned by a successful line search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineSearchResult {
    /// Accepted step length $\alpha > 0$.
    pub alpha: f64,
    /// Objective value at the accepted iterate.
    pub value: f64,
    /// Number of objective (or objective+gradient) evaluations performed.
    pub n_evals: usize,
}

/// Configuration for Strong Wolfe line search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WolfeConfig {
    /// Armijo sufficient-decrease constant $c_1 \in (0, c_2)$ (default `1e-4`).
    pub c1: f64,
    /// Strong Wolfe curvature constant $c_2 \in (c_1, 1)$ (default `0.9`).
    pub c2: f64,
    /// Initial trial step length $\alpha_1 > 0$ (default `1.0`).
    pub alpha_init: f64,
    /// Maximum permissible step length $\alpha_{\max} > 0$ (default `1e6`).
    pub alpha_max: f64,
    /// Maximum bracketing and zoom iterations (default `30`).
    pub max_iter: usize,
}

impl Default for WolfeConfig {
    fn default() -> Self {
        Self {
            c1: 1e-4,
            c2: 0.9,
            alpha_init: 1.0,
            alpha_max: 1e6,
            max_iter: 30,
        }
    }
}

impl WolfeConfig {
    /// Validate Strong Wolfe parameters ($0 < c_1 < c_2 < 1$, positive step bounds).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        validate_positive("WolfeConfig::c1", self.c1)?;
        validate_positive("WolfeConfig::c2", self.c2)?;
        if self.c1 >= self.c2 || self.c2 >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "Wolfe constants must satisfy 0 < c1 < c2 < 1, got c1={}, c2={}",
                self.c1, self.c2
            )));
        }
        validate_positive("WolfeConfig::alpha_init", self.alpha_init)?;
        validate_positive("WolfeConfig::alpha_max", self.alpha_max)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "WolfeConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Configuration for Armijo (optionally box-projected) backtracking line search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmijoConfig {
    /// Armijo sufficient-decrease constant $c_1 \in (0, 1)$ (default `1e-4`).
    pub c1: f64,
    /// Step contraction factor $\tau \in (0, 1)$ (default `0.5`).
    pub shrink: f64,
    /// Initial trial step length $\alpha_0 > 0$ (default `1.0`).
    pub alpha_init: f64,
    /// Maximum number of backtracking contractions (default `40`).
    pub max_iter: usize,
}

impl Default for ArmijoConfig {
    fn default() -> Self {
        Self {
            c1: 1e-4,
            shrink: 0.5,
            alpha_init: 1.0,
            max_iter: 40,
        }
    }
}

impl ArmijoConfig {
    /// Validate Armijo backtracking parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        validate_positive("ArmijoConfig::c1", self.c1)?;
        if self.c1 >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "Armijo c1 must lie in (0, 1), got {}",
                self.c1
            )));
        }
        validate_positive("ArmijoConfig::shrink", self.shrink)?;
        if self.shrink >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "Armijo shrink must lie in (0, 1), got {}",
                self.shrink
            )));
        }
        validate_positive("ArmijoConfig::alpha_init", self.alpha_init)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "ArmijoConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

struct WolfeScratch<'a> {
    x_trial: &'a mut [f64],
    g_trial: &'a mut [f64],
    n_evals: usize,
}

/// Evaluate $\phi(\alpha) = f(x + \alpha d)$ and $\phi'(\alpha) = \nabla f(x + \alpha d)^\top d$.
///
/// Domain errors and non-finite outputs are mapped to `None` so the line search safely
/// shrinks the step instead of aborting prematurely.
fn eval_phi_diff<F: DiffObjective + ?Sized>(
    obj: &F,
    x: &[f64],
    dir: &[f64],
    alpha: f64,
    scratch: &mut WolfeScratch<'_>,
) -> Option<(f64, f64)> {
    for ((xt, &xi), &di) in scratch.x_trial.iter_mut().zip(x.iter()).zip(dir.iter()) {
        *xt = xi + alpha * di;
    }
    scratch.n_evals += 1;
    let Ok(f_val) = obj.value_and_grad(scratch.x_trial, scratch.g_trial) else {
        return None;
    };
    if !f_val.is_finite() || !scratch.g_trial.iter().all(|g| g.is_finite()) {
        return None;
    }
    let dg = vec_dot(scratch.g_trial, dir).ok()?;
    Some((f_val, dg))
}

/// Safeguarded cubic Hermite interpolation inside the open interval between `a_lo` and `a_hi`.
fn cubic_safeguarded_step(br: &ZoomBracket) -> f64 {
    let min_a = br.a_lo.min(br.a_hi);
    let max_a = br.a_lo.max(br.a_hi);
    let width = max_a - min_a;
    let mid = 0.5 * (br.a_lo + br.a_hi);
    if width <= 0.0 || !br.f_hi.is_finite() || !br.dg_hi.is_finite() {
        return mid;
    }

    let d1 = br.dg_lo + br.dg_hi - 3.0 * (br.f_lo - br.f_hi) / (br.a_lo - br.a_hi);
    let disc = d1 * d1 - br.dg_lo * br.dg_hi;
    if disc < 0.0 || !disc.is_finite() {
        return mid;
    }
    let d2 = disc.sqrt().copysign(br.a_hi - br.a_lo);
    let denom = br.dg_hi - br.dg_lo + 2.0 * d2;
    if denom == 0.0 || !denom.is_finite() {
        return mid;
    }
    let alpha = br.a_hi - (br.a_hi - br.a_lo) * (br.dg_hi + d2 - d1) / denom;
    let margin = 0.1 * width;
    if alpha.is_finite() && alpha >= min_a + margin && alpha <= max_a - margin {
        alpha
    } else {
        mid
    }
}

/// Endpoint state for the Strong Wolfe zoom phase.
#[derive(Debug, Clone, Copy)]
struct ZoomBracket {
    dg0: f64,
    eps_f: f64,
    a_lo: f64,
    f_lo: f64,
    dg_lo: f64,
    a_hi: f64,
    f_hi: f64,
    dg_hi: f64,
}

fn wolfe_zoom<F: DiffObjective + ?Sized>(
    obj: &F,
    point: LineSearchPoint<'_>,
    dir: &[f64],
    mut br: ZoomBracket,
    config: &WolfeConfig,
    scratch: &mut WolfeScratch<'_>,
) -> SoResult<LineSearchResult> {
    let f0 = point.f;
    let dg0 = br.dg0;
    let eps_f = br.eps_f;
    let mut last_alpha = f64::NAN;

    for _ in 0..config.max_iter {
        let alpha_j = cubic_safeguarded_step(&br);

        if (br.a_hi - br.a_lo).abs() <= 1e-15 * br.a_lo.abs().max(1.0) {
            if br.a_lo > 0.0 {
                if (last_alpha - br.a_lo).abs() > 0.0 {
                    let _ = eval_phi_diff(obj, point.x, dir, br.a_lo, scratch);
                }
                return Ok(LineSearchResult {
                    alpha: br.a_lo,
                    value: br.f_lo,
                    n_evals: scratch.n_evals,
                });
            }
            break;
        }

        let Some((f_j, dg_j)) = eval_phi_diff(obj, point.x, dir, alpha_j, scratch) else {
            br.a_hi = alpha_j;
            br.f_hi = f64::INFINITY;
            br.dg_hi = f64::NAN;
            continue;
        };
        last_alpha = alpha_j;

        let armijo_ok = f_j <= f0 + config.c1 * alpha_j * dg0 + eps_f;
        if armijo_ok && dg_j.abs() <= -config.c2 * dg0 {
            return Ok(LineSearchResult {
                alpha: alpha_j,
                value: f_j,
                n_evals: scratch.n_evals,
            });
        }

        let flat_overshoot = (f_j - br.f_lo).abs() <= eps_f && dg_j >= 0.0;
        if !armijo_ok || f_j > br.f_lo + eps_f || flat_overshoot {
            br.a_hi = alpha_j;
            br.f_hi = f_j;
            br.dg_hi = dg_j;
        } else {
            if dg_j * (br.a_hi - br.a_lo) >= 0.0 {
                br.a_hi = br.a_lo;
                br.f_hi = br.f_lo;
                br.dg_hi = br.dg_lo;
            }
            br.a_lo = alpha_j;
            br.f_lo = f_j;
            br.dg_lo = dg_j;
        }
    }

    if br.a_lo > 0.0 && br.f_lo <= f0 + config.c1 * br.a_lo * dg0 + eps_f {
        if (last_alpha - br.a_lo).abs() > 0.0 {
            let _ = eval_phi_diff(obj, point.x, dir, br.a_lo, scratch);
        }
        return Ok(LineSearchResult {
            alpha: br.a_lo,
            value: br.f_lo,
            n_evals: scratch.n_evals,
        });
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "strong_wolfe_line_search (zoom)".to_owned(),
        iterations: config.max_iter,
        detail: "zoom phase failed to satisfy Strong Wolfe conditions".to_owned(),
    })
}

/// Strong Wolfe line search (Nocedal & Wright Algorithms 3.5 & 3.6) with safeguarded
/// cubic interpolation, Hager–Zhang-style ULP-floor tolerance near smooth non-zero minima,
/// and automatic contraction on non-finite objective evaluations.
///
/// Upon returning `Ok(res)`, `x_trial` holds $x + \alpha d$ and `g_trial` holds
/// $\nabla f(x + \alpha d)$ with zero redundant gradient re-evaluation.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] on mismatched vector lengths,
/// [`SoError::InvalidInput`] if `dir` is not a descent direction ($\nabla f(x)^\top d \ge 0$)
/// or `config` is invalid, or [`SoError::ConvergenceFailure`] if no valid step is found.
pub fn strong_wolfe_line_search<F: DiffObjective + ?Sized>(
    obj: &F,
    point: LineSearchPoint<'_>,
    dir: &[f64],
    config: &WolfeConfig,
    x_trial: &mut [f64],
    g_trial: &mut [f64],
) -> SoResult<LineSearchResult> {
    config.validate()?;
    let n = point.x.len();
    if point.grad.len() != n || dir.len() != n || x_trial.len() != n || g_trial.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "strong_wolfe_line_search vectors".to_owned(),
            expected: n,
            actual: dir.len(),
        });
    }
    if !point.f.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "point.f".to_owned(),
            index: 0,
        });
    }

    let dg0 = vec_dot(point.grad, dir)?;
    if !dg0.is_finite() || dg0 >= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "strong_wolfe_line_search: direction is not a descent direction (g^T d = {dg0:.3e})"
        )));
    }

    let eps_f = 16.0 * f64::EPSILON * point.f.abs().max(1.0);
    let mut scratch = WolfeScratch {
        x_trial,
        g_trial,
        n_evals: 0,
    };
    let mut alpha_prev = 0.0_f64;
    let mut f_prev = point.f;
    let mut dg_prev = dg0;

    let mut alpha_upper = config.alpha_max;
    let mut alpha = config.alpha_init.min(alpha_upper);

    for i in 0..config.max_iter {
        let Some((f_a, dg_a)) = eval_phi_diff(obj, point.x, dir, alpha, &mut scratch) else {
            // Non-finite or out-of-domain step: contract upper bound toward alpha_prev.
            alpha_upper = alpha;
            alpha = 0.5 * (alpha_prev + alpha_upper);
            if (alpha - alpha_prev).abs() <= 1e-15 * alpha_prev.max(1.0) {
                break;
            }
            continue;
        };

        let armijo_ok = f_a <= point.f + config.c1 * alpha * dg0 + eps_f;
        if armijo_ok && dg_a.abs() <= -config.c2 * dg0 {
            return Ok(LineSearchResult {
                alpha,
                value: f_a,
                n_evals: scratch.n_evals,
            });
        }

        let non_monotone =
            i > 0 && (f_a > f_prev + eps_f || ((f_a - f_prev).abs() <= eps_f && dg_a >= 0.0));
        if !armijo_ok || non_monotone {
            return wolfe_zoom(
                obj,
                point,
                dir,
                ZoomBracket {
                    dg0,
                    eps_f,
                    a_lo: alpha_prev,
                    f_lo: f_prev,
                    dg_lo: dg_prev,
                    a_hi: alpha,
                    f_hi: f_a,
                    dg_hi: dg_a,
                },
                config,
                &mut scratch,
            );
        }

        if dg_a >= 0.0 {
            return wolfe_zoom(
                obj,
                point,
                dir,
                ZoomBracket {
                    dg0,
                    eps_f,
                    a_lo: alpha,
                    f_lo: f_a,
                    dg_lo: dg_a,
                    a_hi: alpha_prev,
                    f_hi: f_prev,
                    dg_hi: dg_prev,
                },
                config,
                &mut scratch,
            );
        }

        alpha_prev = alpha;
        f_prev = f_a;
        dg_prev = dg_a;

        if alpha >= alpha_upper {
            return Ok(LineSearchResult {
                alpha,
                value: f_a,
                n_evals: scratch.n_evals,
            });
        }
        alpha = (2.0 * alpha).min(alpha_upper);
    }

    if alpha_prev > 0.0 && f_prev <= point.f + config.c1 * alpha_prev * dg0 + eps_f {
        let _ = eval_phi_diff(obj, point.x, dir, alpha_prev, &mut scratch);
        return Ok(LineSearchResult {
            alpha: alpha_prev,
            value: f_prev,
            n_evals: scratch.n_evals,
        });
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "strong_wolfe_line_search".to_owned(),
        iterations: config.max_iter,
        detail: "failed to bracket or locate a Strong Wolfe step".to_owned(),
    })
}

/// Armijo backtracking line search with optional box projection onto `bounds`.
///
/// Checks the projected sufficient-decrease condition
/// $f(P(x + \alpha d)) \le f(x) + c_1 \langle \nabla f(x), P(x + \alpha d) - x \rangle$,
/// which reduces to standard Armijo backtracking when `bounds` is `None`.
///
/// Upon returning `Ok(res)`, `x_trial` holds the accepted (projected) iterate.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] on shape mismatch, [`SoError::InvalidInput`]
/// for invalid configuration or non-descent direction, or [`SoError::ConvergenceFailure`]
/// if backtracking exhausts `config.max_iter`.
pub fn armijo_backtracking<F: ScalarObjective + ?Sized>(
    obj: &F,
    point: LineSearchPoint<'_>,
    dir: &[f64],
    bounds: Option<&Bounds>,
    config: &ArmijoConfig,
    x_trial: &mut [f64],
) -> SoResult<LineSearchResult> {
    config.validate()?;
    let n = point.x.len();
    if point.grad.len() != n || dir.len() != n || x_trial.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "armijo_backtracking vectors".to_owned(),
            expected: n,
            actual: dir.len(),
        });
    }
    if let Some(b) = bounds {
        b.validate(n)?;
    }
    if !point.f.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "point.f".to_owned(),
            index: 0,
        });
    }

    let mut alpha = config.alpha_init;
    let mut n_evals = 0usize;

    for _ in 0..config.max_iter {
        for ((xt, &xi), &di) in x_trial.iter_mut().zip(point.x.iter()).zip(dir.iter()) {
            *xt = xi + alpha * di;
        }
        if let Some(b) = bounds {
            b.project(x_trial);
        }

        let mut slope = 0.0_f64;
        for ((&gi, &xt), &xi) in point.grad.iter().zip(x_trial.iter()).zip(point.x.iter()) {
            slope += gi * (xt - xi);
        }

        if slope < 0.0 {
            n_evals += 1;
            if let Ok(f_val) = obj.value(x_trial)
                && f_val.is_finite()
                && f_val <= point.f + config.c1 * slope
            {
                return Ok(LineSearchResult {
                    alpha,
                    value: f_val,
                    n_evals,
                });
            }
        }
        alpha *= config.shrink;
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "armijo_backtracking".to_owned(),
        iterations: config.max_iter,
        detail: "backtracking exhausted without satisfying Armijo sufficient decrease".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct LogBarrierQuad;

    impl ScalarObjective for LogBarrierQuad {
        fn value(&self, x: &[f64]) -> SoResult<f64> {
            if x[0] <= 0.0 {
                return Err(SoError::InvalidInput("domain violation x <= 0".to_owned()));
            }
            Ok(0.5 * (x[0] - 2.0).powi(2) - x[0].ln())
        }
    }

    impl DiffObjective for LogBarrierQuad {
        fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
            let f = self.value(x)?;
            grad[0] = (x[0] - 2.0) - 1.0 / x[0];
            Ok(f)
        }
    }

    #[test]
    fn strong_wolfe_handles_domain_violation_safely() {
        let obj = LogBarrierQuad;
        let x = [0.2];
        let mut g = [0.0];
        let f = obj.value_and_grad(&x, &mut g).unwrap();
        // Steepest descent points right (+6.8); test an oversized initial alpha too.
        let dir = [-g[0]];
        let cfg = WolfeConfig {
            alpha_init: 10.0,
            ..WolfeConfig::default()
        };
        let mut xt = [0.0];
        let mut gt = [0.0];
        let res = strong_wolfe_line_search(
            &obj,
            LineSearchPoint { x: &x, f, grad: &g },
            &dir,
            &cfg,
            &mut xt,
            &mut gt,
        )
        .unwrap();
        assert!(res.alpha > 0.0);
        assert!(res.value < f);
        assert!(gt[0].abs() * dir[0].abs() <= -cfg.c2 * (g[0] * dir[0]) + 1e-12);
    }

    #[test]
    fn projected_armijo_respects_box_bounds() {
        let obj = LogBarrierQuad;
        let x = [1.0];
        let mut g = [0.0];
        let f = obj.value_and_grad(&x, &mut g).unwrap();
        let dir = [-g[0] * 5.0];
        let bounds = Bounds::new(vec![(Some(0.5), Some(1.8))]).unwrap();
        let mut xt = [0.0];
        let res = armijo_backtracking(
            &obj,
            LineSearchPoint { x: &x, f, grad: &g },
            &dir,
            Some(&bounds),
            &ArmijoConfig::default(),
            &mut xt,
        )
        .unwrap();
        assert!(xt[0] >= 0.5 && xt[0] <= 1.8);
        assert!(res.value < f);
    }
}
