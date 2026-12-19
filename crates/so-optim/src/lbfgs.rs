//! Quasi-Newton optimization: dense BFGS (returning inverse Hessian approximation),
//! limited-memory L-BFGS (zero-allocation cyclic two-loop recursion), and box-constrained
//! L-BFGS-B (Byrd–Lu–Nocedal–Zhu generalized Cauchy point + exact Woodbury subspace solve).

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_linalg::{LuSolver, Mat, col_ref_from_slice, l2_norm};

use crate::line_search::{
    ArmijoConfig, LineSearchPoint, WolfeConfig, armijo_backtracking, strong_wolfe_line_search,
};
use crate::traits::{
    Bounds, DiffObjective, OptimConfig, OptimResult, OptimStatus, inf_norm, validate_x0, vec_dot,
};

/// Configuration for L-BFGS and L-BFGS-B solvers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LbfgsConfig {
    /// Core stopping tolerances and iteration budget.
    pub optim: OptimConfig,
    /// Number of curvature pairs `(s_k, y_k)` retained in memory (default `10`).
    pub memory: usize,
    /// Strong Wolfe line-search configuration.
    pub wolfe: WolfeConfig,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig::default(),
            memory: 10,
            wolfe: WolfeConfig::default(),
        }
    }
}

impl LbfgsConfig {
    /// Validate L-BFGS / L-BFGS-B configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        self.optim.validate()?;
        if self.memory == 0 {
            return Err(SoError::InvalidInput(
                "LbfgsConfig::memory must be at least 1".to_owned(),
            ));
        }
        self.wolfe.validate()?;
        Ok(())
    }
}

/// Minimize a smooth unconstrained objective via dense BFGS with Strong Wolfe line search
/// and curvature safeguard $s_k^\top y_k > 10^{-12} \|s_k\|_2 \|y_k\|_2$.
///
/// Populates [`OptimResult::inv_hessian`] with the terminal symmetric inverse Hessian
/// approximation $H_k \approx (\nabla^2 f(\hat{x}))^{-1}$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] for invalid `x0` or
/// `config`, or [`SoError::NumericalInstability`] if the initial evaluation is non-finite.
pub fn minimize_bfgs<F: DiffObjective + ?Sized>(
    obj: &F,
    x0: &[f64],
    config: &OptimConfig,
) -> SoResult<OptimResult> {
    validate_x0(x0)?;
    config.validate()?;

    let n = x0.len();
    let mut x = x0.to_vec();
    let mut g = vec![0.0_f64; n];
    let mut f = obj.value_and_grad(&x, &mut g)?;
    let mut n_evals = 1usize;

    if !f.is_finite() || !g.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "minimize_bfgs: non-finite value or gradient at x0".to_owned(),
        ));
    }

    let mut inv_h = Mat::<f64>::identity(n, n);
    let mut has_scaled = false;

    let mut dir = vec![0.0_f64; n];
    let mut x_next = vec![0.0_f64; n];
    let mut g_next = vec![0.0_f64; n];
    let mut s = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    let mut hy = vec![0.0_f64; n];

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut stagnant_steps = 0usize;

    for iter in 0..config.max_iter {
        let g_inf = inf_norm(&g);
        if g_inf <= config.grad_tol {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        // p_k = -H_k g_k
        so_linalg::mat_vec_mul_into(inv_h.as_ref(), &g, &mut dir)?;
        for d in &mut dir {
            *d = -*d;
        }
        if vec_dot(&g, &dir) >= 0.0 {
            inv_h = Mat::<f64>::identity(n, n);
            has_scaled = false;
            for (d, &gi) in dir.iter_mut().zip(g.iter()) {
                *d = -gi;
            }
        }

        let wolfe_cfg = WolfeConfig {
            alpha_init: if iter == 0 {
                1.0 / l2_norm(&g).max(1.0)
            } else {
                1.0
            },
            ..WolfeConfig::default()
        };

        let Ok(ls) = strong_wolfe_line_search(
            obj,
            LineSearchPoint { x: &x, f, grad: &g },
            &dir,
            &wolfe_cfg,
            &mut x_next,
            &mut g_next,
        ) else {
            status = OptimStatus::LineSearchFailed;
            break;
        };
        n_evals += ls.n_evals;

        for (((si, yi), (&xn, &xo)), (&gn, &go)) in s
            .iter_mut()
            .zip(y.iter_mut())
            .zip(x_next.iter().zip(x.iter()))
            .zip(g_next.iter().zip(g.iter()))
        {
            *si = xn - xo;
            *yi = gn - go;
        }

        let df = (f - ls.value).abs();
        let step_inf = inf_norm(&s);
        let f_scale = f.abs().max(1.0);

        x.copy_from_slice(&x_next);
        g.copy_from_slice(&g_next);
        f = ls.value;

        let g_inf_new = inf_norm(&g);
        if g_inf_new <= config.grad_tol {
            status = OptimStatus::Converged;
            break;
        }

        if step_inf <= config.x_tol && df <= config.f_tol * f_scale {
            stagnant_steps += 1;
            if stagnant_steps >= 3 {
                status = OptimStatus::Stagnated;
                break;
            }
        } else {
            stagnant_steps = 0;
        }

        let sy = vec_dot(&s, &y);
        let sn = l2_norm(&s);
        let yn = l2_norm(&y);
        if sy > 1e-12 * sn * yn {
            if !has_scaled {
                let yy = vec_dot(&y, &y);
                if yy > 0.0 {
                    let gamma = sy / yy;
                    for i in 0..n {
                        inv_h[(i, i)] = gamma;
                    }
                    has_scaled = true;
                }
            }
            let rho = 1.0 / sy;
            so_linalg::mat_vec_mul_into(inv_h.as_ref(), &y, &mut hy)?;
            let yhy = vec_dot(&y, &hy);
            let coef = 1.0 + rho * yhy;

            for j in 0..n {
                let sj = s[j];
                let hyj = hy[j];
                for i in j..n {
                    let delta = rho * (coef * s[i] * sj - hy[i] * sj - s[i] * hyj);
                    let val = inv_h[(i, j)] + delta;
                    inv_h[(i, j)] = val;
                    inv_h[(j, i)] = val;
                }
            }
        }
    }

    let grad_norm = inf_norm(&g);
    Ok(OptimResult {
        x,
        value: f,
        grad: Some(g),
        grad_norm,
        iterations,
        n_evals,
        converged: status == OptimStatus::Converged,
        status,
        inv_hessian: Some(inv_h),
    })
}

/// Minimize a smooth unconstrained objective via limited-memory BFGS (Nocedal & Wright
/// Algorithms 7.4–7.5) with zero-allocation cyclic history buffers and Strong Wolfe line search.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] for invalid `x0` or
/// `config`, or [`SoError::NumericalInstability`] if the initial evaluation is non-finite.
pub fn minimize_lbfgs<F: DiffObjective + ?Sized>(
    obj: &F,
    x0: &[f64],
    config: &LbfgsConfig,
) -> SoResult<OptimResult> {
    validate_x0(x0)?;
    config.validate()?;

    let n = x0.len();
    let m = config.memory;

    let mut x = x0.to_vec();
    let mut g = vec![0.0_f64; n];
    let mut f = obj.value_and_grad(&x, &mut g)?;
    let mut n_evals = 1usize;

    if !f.is_finite() || !g.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "minimize_lbfgs: non-finite value or gradient at x0".to_owned(),
        ));
    }

    // Pre-allocated cyclic buffers (zero heap allocation inside optimization loop)
    let mut s_hist = vec![vec![0.0_f64; n]; m];
    let mut y_hist = vec![vec![0.0_f64; n]; m];
    let mut rho_hist = vec![0.0_f64; m];
    let mut alpha_buf = vec![0.0_f64; m];
    let mut head = 0usize;
    let mut len = 0usize;
    let mut gamma = 1.0_f64;

    let mut dir = vec![0.0_f64; n];
    let mut x_next = vec![0.0_f64; n];
    let mut g_next = vec![0.0_f64; n];

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut stagnant_steps = 0usize;

    for iter in 0..config.optim.max_iter {
        let g_inf = inf_norm(&g);
        if g_inf <= config.optim.grad_tol {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        // Two-loop recursion
        dir.copy_from_slice(&g);
        for k in 0..len {
            let slot = (head + m - 1 - k) % m;
            let a = rho_hist[slot] * vec_dot(&s_hist[slot], &dir);
            alpha_buf[slot] = a;
            for (d, &yi) in dir.iter_mut().zip(y_hist[slot].iter()) {
                *d -= a * yi;
            }
        }
        for d in &mut dir {
            *d *= gamma;
        }
        for k in (0..len).rev() {
            let slot = (head + m - 1 - k) % m;
            let beta = rho_hist[slot] * vec_dot(&y_hist[slot], &dir);
            let diff = alpha_buf[slot] - beta;
            for (d, &si) in dir.iter_mut().zip(s_hist[slot].iter()) {
                *d += diff * si;
            }
        }
        for d in &mut dir {
            *d = -*d;
        }

        if vec_dot(&g, &dir) >= 0.0 {
            len = 0;
            head = 0;
            gamma = 1.0;
            for (d, &gi) in dir.iter_mut().zip(g.iter()) {
                *d = -gi;
            }
        }

        let mut wolfe_cfg = config.wolfe.clone();
        if len == 0 {
            wolfe_cfg.alpha_init = 1.0 / l2_norm(&g).max(1.0);
        }

        let Ok(ls) = strong_wolfe_line_search(
            obj,
            LineSearchPoint { x: &x, f, grad: &g },
            &dir,
            &wolfe_cfg,
            &mut x_next,
            &mut g_next,
        ) else {
            status = OptimStatus::LineSearchFailed;
            break;
        };
        n_evals += ls.n_evals;

        let mut sy = 0.0_f64;
        let mut yy = 0.0_f64;
        let mut ss = 0.0_f64;
        let mut step_inf = 0.0_f64;

        for (((sh, yh), (&xn, &xo)), (&gn, &go)) in s_hist[head]
            .iter_mut()
            .zip(y_hist[head].iter_mut())
            .zip(x_next.iter().zip(x.iter()))
            .zip(g_next.iter().zip(g.iter()))
        {
            let si = xn - xo;
            let yi = gn - go;
            *sh = si;
            *yh = yi;
            sy += si * yi;
            yy += yi * yi;
            ss += si * si;
            step_inf = step_inf.max(si.abs());
        }

        let df = (f - ls.value).abs();
        let f_scale = f.abs().max(1.0);

        x.copy_from_slice(&x_next);
        g.copy_from_slice(&g_next);
        f = ls.value;

        let g_inf_new = inf_norm(&g);
        if g_inf_new <= config.optim.grad_tol {
            status = OptimStatus::Converged;
            break;
        }

        if step_inf <= config.optim.x_tol && df <= config.optim.f_tol * f_scale {
            stagnant_steps += 1;
            if stagnant_steps >= 3 {
                status = OptimStatus::Stagnated;
                break;
            }
        } else {
            stagnant_steps = 0;
        }

        if sy > 1e-12 * ss.sqrt() * yy.sqrt() && yy > 0.0 {
            rho_hist[head] = 1.0 / sy;
            gamma = sy / yy;
            head = (head + 1) % m;
            if len < m {
                len += 1;
            }
        }
    }

    let grad_norm = inf_norm(&g);
    Ok(OptimResult {
        x,
        value: f,
        grad: Some(g),
        grad_norm,
        iterations,
        n_evals,
        converged: status == OptimStatus::Converged,
        status,
        inv_hessian: None,
    })
}

// ============================================================================
// Box-constrained L-BFGS-B (Byrd, Lu, Nocedal, Zhu 1995)
// ============================================================================

/// Compact limited-memory BFGS Hessian representation $B_k = \theta I - W M W^\top$.
struct CompactLbfgs {
    m: usize,
    n: usize,
    s_list: Vec<Vec<f64>>,
    y_list: Vec<Vec<f64>>,
    sy_list: Vec<f64>,
    theta: f64,
}

/// Assembled compact factors for a single L-BFGS-B outer iteration.
struct CompactFactor {
    k: usize,
    theta: f64,
    /// $W = [Y_k, \theta S_k] \in \mathbb{R}^{n \times 2k}$.
    w: Mat<f64>,
    /// $M^{-1} = \begin{bmatrix} -D_k & L_k^\top \\ L_k & \theta S_k^\top S_k \end{bmatrix}$.
    m_inv: Mat<f64>,
    /// $M = (M^{-1})^{-1} \in \mathbb{R}^{2k \times 2k}$.
    m_mat: Mat<f64>,
}

impl CompactLbfgs {
    fn new(n: usize, m: usize) -> Self {
        Self {
            m,
            n,
            s_list: Vec::with_capacity(m),
            y_list: Vec::with_capacity(m),
            sy_list: Vec::with_capacity(m),
            theta: 1.0,
        }
    }

    fn clear(&mut self) {
        self.s_list.clear();
        self.y_list.clear();
        self.sy_list.clear();
        self.theta = 1.0;
    }

    fn push(&mut self, s: &[f64], y: &[f64]) {
        let sy = vec_dot(s, y);
        let yy = vec_dot(y, y);
        let ss = vec_dot(s, s);
        if sy <= 1e-12 * ss.sqrt() * yy.sqrt() || sy <= f64::EPSILON * yy || yy <= 0.0 {
            return;
        }
        self.theta = yy / sy;
        if self.s_list.len() == self.m {
            self.s_list.rotate_left(1);
            self.y_list.rotate_left(1);
            self.sy_list.rotate_left(1);
            let last = self.m - 1;
            self.s_list[last].copy_from_slice(s);
            self.y_list[last].copy_from_slice(y);
            self.sy_list[last] = sy;
        } else {
            self.s_list.push(s.to_vec());
            self.y_list.push(y.to_vec());
            self.sy_list.push(sy);
        }
    }

    // A singular compact system invalidates the secant history. Restart
    // once with the projected-gradient model and propagate all other errors.
    fn step(&mut self, x: &[f64], g: &[f64], bounds: &Bounds) -> SoResult<(Vec<f64>, Vec<f64>)> {
        match self.try_step(x, g, bounds) {
            Err(SoError::SingularMatrix(_)) if !self.s_list.is_empty() => {
                self.clear();
                self.try_step(x, g, bounds)
            }
            result => result,
        }
    }

    fn try_step(&self, x: &[f64], g: &[f64], bounds: &Bounds) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let cf = self.factor()?;
        let (xc, c) = generalized_cauchy_point(x, g, bounds, &cf);
        let xb = subspace_minimize_woodbury(x, g, &xc, &c, bounds, &cf)?;
        Ok((xc, xb))
    }

    fn factor(&self) -> SoResult<CompactFactor> {
        let k = self.s_list.len();
        if k == 0 {
            return Ok(CompactFactor {
                k: 0,
                theta: self.theta,
                w: Mat::<f64>::zeros(self.n, 0),
                m_inv: Mat::<f64>::zeros(0, 0),
                m_mat: Mat::<f64>::zeros(0, 0),
            });
        }

        let two_k = 2 * k;
        let mut w = Mat::<f64>::zeros(self.n, two_k);
        for j in 0..k {
            for i in 0..self.n {
                w[(i, j)] = self.y_list[j][i];
                w[(i, k + j)] = self.theta * self.s_list[j][i];
            }
        }

        let mut m_inv = Mat::<f64>::zeros(two_k, two_k);
        for i in 0..k {
            m_inv[(i, i)] = -self.sy_list[i];
            for j in 0..i {
                let s_i_y_j = vec_dot(&self.s_list[i], &self.y_list[j]);
                m_inv[(k + i, j)] = s_i_y_j;
                m_inv[(j, k + i)] = s_i_y_j;
            }
            for j in i..k {
                let val = self.theta * vec_dot(&self.s_list[i], &self.s_list[j]);
                m_inv[(k + i, k + j)] = val;
                m_inv[(k + j, k + i)] = val;
            }
        }

        let m_mat = LuSolver::factor(m_inv.as_ref())?.inverse()?;
        Ok(CompactFactor {
            k,
            theta: self.theta,
            w,
            m_inv,
            m_mat,
        })
    }
}

impl CompactFactor {
    /// Compute quadratic form $u^\top M v$ for vectors $u, v \in \mathbb{R}^{2k}$.
    fn quad_m(&self, u: &[f64], v: &[f64]) -> f64 {
        let m = 2 * self.k;
        if m == 0 {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        for j in 0..m {
            let vj = v[j];
            if vj != 0.0 {
                let mut col_dot = 0.0_f64;
                for (i, &ui) in u.iter().enumerate().take(m) {
                    col_dot += ui * self.m_mat[(i, j)];
                }
                acc += col_dot * vj;
            }
        }
        acc
    }

    /// Extract row `row_idx` of $W$ into `out` (length $2k$).
    fn w_row(&self, row_idx: usize, out: &mut [f64]) {
        for (j, slot) in out.iter_mut().enumerate().take(2 * self.k) {
            *slot = self.w[(row_idx, j)];
        }
    }
}

/// Compute the exact Generalized Cauchy Point $x_c$ along $x(t) = P_{[l, u]}(x - t g)$
/// and return `(x_c, c_vec)` where `c_vec = W^T (x_c - x)`.
fn generalized_cauchy_point(
    x: &[f64],
    g: &[f64],
    bounds: &Bounds,
    cf: &CompactFactor,
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let two_k = 2 * cf.k;

    let mut d = vec![0.0_f64; n];
    let mut breaks: Vec<(f64, usize)> = Vec::with_capacity(n);

    for (i, (&xi, &gi)) in x.iter().zip(g.iter()).enumerate() {
        let ti = if gi < 0.0 {
            bounds.upper(i).map_or(f64::INFINITY, |u| (xi - u) / gi)
        } else if gi > 0.0 {
            bounds.lower(i).map_or(f64::INFINITY, |l| (xi - l) / gi)
        } else {
            f64::INFINITY
        };
        let ti = ti.max(0.0);
        if ti == 0.0 {
            d[i] = 0.0;
        } else {
            d[i] = -gi;
            if ti.is_finite() {
                breaks.push((ti, i));
            }
        }
    }

    breaks.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut x_c = x.to_vec();
    let mut c_vec = vec![0.0_f64; two_k];
    let mut p_vec = vec![0.0_f64; two_k];
    for (j, p_slot) in p_vec.iter_mut().enumerate().take(two_k) {
        let mut sum = 0.0_f64;
        for (i, &di) in d.iter().enumerate() {
            sum += cf.w[(i, j)] * di;
        }
        *p_slot = sum;
    }

    let mut f_prime = -vec_dot(&d, &d);
    let mut f_second = (cf.theta * (-f_prime) - cf.quad_m(&p_vec, &p_vec)).max(0.0);

    if f_prime >= 0.0 {
        bounds.project(&mut x_c);
        return (x_c, c_vec);
    }

    let mut t_prev = 0.0_f64;
    let mut w_b = vec![0.0_f64; two_k];
    let mut idx = 0usize;

    while idx < breaks.len() {
        let t_cur = breaks[idx].0;
        let dt = t_cur - t_prev;
        let dt_min = if f_second > 0.0 {
            -f_prime / f_second
        } else {
            f64::INFINITY
        };

        if dt_min < dt {
            let step = dt_min.max(0.0);
            let t_star = t_prev + step;
            for (xc_i, (&xi, &di)) in x_c.iter_mut().zip(x.iter().zip(d.iter())) {
                if di != 0.0 {
                    *xc_i = xi + t_star * di;
                }
            }
            for (cj, &pj) in c_vec.iter_mut().zip(p_vec.iter()) {
                *cj += step * pj;
            }
            bounds.project(&mut x_c);
            return (x_c, c_vec);
        }

        // Advance to breakpoint t_cur
        for (cj, &pj) in c_vec.iter_mut().zip(p_vec.iter()) {
            *cj += dt * pj;
        }
        f_prime += dt * f_second;

        // Freeze all coordinates sharing breakpoint t_cur
        while idx < breaks.len() && breaks[idx].0 <= t_cur {
            let b = breaks[idx].1;
            idx += 1;

            let gb = g[b];
            if gb < 0.0
                && let Some(u) = bounds.upper(b)
            {
                x_c[b] = u;
            } else if gb > 0.0
                && let Some(l) = bounds.lower(b)
            {
                x_c[b] = l;
            }
            let zb = x_c[b] - x[b];

            cf.w_row(b, &mut w_b);
            let wb_m_c = cf.quad_m(&w_b, &c_vec);
            let wb_m_p = cf.quad_m(&w_b, &p_vec);
            let wb_m_wb = cf.quad_m(&w_b, &w_b);

            f_prime += gb * gb + cf.theta * gb * zb - gb * wb_m_c;
            f_second -= cf.theta * gb * gb + 2.0 * gb * wb_m_p + gb * gb * wb_m_wb;
            for (pj, &wbj) in p_vec.iter_mut().zip(w_b.iter()) {
                *pj += gb * wbj;
            }
            d[b] = 0.0;
        }

        // Guard against floating-point cancellation in f''
        let dd = vec_dot(&d, &d);
        if dd == 0.0 {
            bounds.project(&mut x_c);
            return (x_c, c_vec);
        }
        if f_second <= 0.0 {
            f_second = (cf.theta * dd - cf.quad_m(&p_vec, &p_vec)).max(0.0);
        }
        t_prev = t_cur;

        if f_prime >= 0.0 {
            for (xc_i, (&xi, &di)) in x_c.iter_mut().zip(x.iter().zip(d.iter())) {
                if di != 0.0 {
                    *xc_i = xi + t_prev * di;
                }
            }
            bounds.project(&mut x_c);
            return (x_c, c_vec);
        }
    }

    // Beyond the last finite breakpoint: step to unconstrained segment minimum
    let dt_min = if f_second > 0.0 {
        (-f_prime / f_second).max(0.0)
    } else {
        0.0
    };
    let t_star = t_prev + dt_min;
    for (xc_i, (&xi, &di)) in x_c.iter_mut().zip(x.iter().zip(d.iter())) {
        if di != 0.0 {
            *xc_i = xi + t_star * di;
        }
    }
    for (cj, &pj) in c_vec.iter_mut().zip(p_vec.iter()) {
        *cj += dt_min * pj;
    }
    bounds.project(&mut x_c);
    (x_c, c_vec)
}

/// Exact direct-primal subspace minimization on free variables $\mathcal{F}$ via
/// Sherman–Morrison–Woodbury inversion of $B_{\mathcal{F}\mathcal{F}} = \theta I - W_{\mathcal{F}} M W_{\mathcal{F}}^\top$.
fn subspace_minimize_woodbury(
    x: &[f64],
    g: &[f64],
    x_c: &[f64],
    c_vec: &[f64],
    bounds: &Bounds,
    cf: &CompactFactor,
) -> SoResult<Vec<f64>> {
    let n = x.len();
    let two_k = 2 * cf.k;

    let mut free_idx: Vec<usize> = Vec::with_capacity(n);
    for (i, &xc_i) in x_c.iter().enumerate() {
        let at_lo = bounds.lower(i).is_some_and(|l| xc_i <= l);
        let at_hi = bounds.upper(i).is_some_and(|u| xc_i >= u);
        if !at_lo && !at_hi {
            free_idx.push(i);
        }
    }

    if free_idx.is_empty() {
        return Ok(x_c.to_vec());
    }

    // Compute reduced gradient r_F = (g + theta (x_c - x) - W M c)_F
    let mut mc = vec![0.0_f64; two_k];
    if two_k > 0 {
        so_linalg::mat_vec_mul_into(cf.m_mat.as_ref(), c_vec, &mut mc)?;
    }

    let nf = free_idx.len();
    let mut r_free = vec![0.0_f64; nf];
    for (pos, &i) in free_idx.iter().enumerate() {
        let mut w_mc = 0.0_f64;
        for (j, &mcj) in mc.iter().enumerate().take(two_k) {
            w_mc += cf.w[(i, j)] * mcj;
        }
        r_free[pos] = g[i] + cf.theta * (x_c[i] - x[i]) - w_mc;
    }

    // Solve B_FF * delta_F = -r_F via Woodbury:
    // B_FF^{-1} = theta^{-1} I + theta^{-2} W_F (M^{-1} - theta^{-1} W_F^T W_F)^{-1} W_F^T
    let inv_theta = 1.0 / cf.theta;
    let mut delta_free: Vec<f64> = r_free.iter().map(|&rv| -inv_theta * rv).collect();

    if two_k > 0 {
        // Build K = M^{-1} - theta^{-1} W_F^T W_F (2k x 2k) and rhs = W_F^T (-r_F)
        let mut k_mat = cf.m_inv.clone();
        for a in 0..two_k {
            for b in a..two_k {
                let mut dot_ab = 0.0_f64;
                for &i in &free_idx {
                    dot_ab += cf.w[(i, a)] * cf.w[(i, b)];
                }
                let val = k_mat[(a, b)] - inv_theta * dot_ab;
                k_mat[(a, b)] = val;
                k_mat[(b, a)] = val;
            }
        }

        let mut wf_t_neg_r = vec![0.0_f64; two_k];
        for (a, slot) in wf_t_neg_r.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for (pos, &i) in free_idx.iter().enumerate() {
                sum -= cf.w[(i, a)] * r_free[pos];
            }
            *slot = sum;
        }

        let sol = LuSolver::factor(k_mat.as_ref())?.solve(col_ref_from_slice(&wf_t_neg_r))?;

        let inv_theta_sq = inv_theta * inv_theta;
        for (pos, &i) in free_idx.iter().enumerate() {
            let mut corr = 0.0_f64;
            for a in 0..two_k {
                corr += cf.w[(i, a)] * sol[a];
            }
            delta_free[pos] += inv_theta_sq * corr;
        }
    }

    // Backtrack subspace step delta_F inside [l, u] (Byrd-Lu-Nocedal-Zhu Eq. 5.8)
    let mut alpha_star = 1.0_f64;
    for (pos, &i) in free_idx.iter().enumerate() {
        let di = delta_free[pos];
        if di < 0.0
            && let Some(l) = bounds.lower(i)
        {
            let ratio = (l - x_c[i]) / di;
            if ratio < alpha_star {
                alpha_star = ratio.max(0.0);
            }
        } else if di > 0.0
            && let Some(u) = bounds.upper(i)
        {
            let ratio = (u - x_c[i]) / di;
            if ratio < alpha_star {
                alpha_star = ratio.max(0.0);
            }
        }
    }

    let mut x_bar = x_c.to_vec();
    for (pos, &i) in free_idx.iter().enumerate() {
        x_bar[i] = x_c[i] + alpha_star * delta_free[pos];
    }
    bounds.project(&mut x_bar);
    Ok(x_bar)
}

/// Compute the maximum feasible step $\alpha_{\max} \ge 0$ along `dir` from `x` staying inside `bounds`.
fn max_feasible_step(x: &[f64], dir: &[f64], bounds: &Bounds) -> f64 {
    let mut alpha_max = f64::INFINITY;
    for (i, (&xi, &di)) in x.iter().zip(dir.iter()).enumerate() {
        if di < 0.0
            && let Some(l) = bounds.lower(i)
        {
            alpha_max = alpha_max.min(((l - xi) / di).max(0.0));
        } else if di > 0.0
            && let Some(u) = bounds.upper(i)
        {
            alpha_max = alpha_max.min(((u - xi) / di).max(0.0));
        }
    }
    alpha_max
}

/// Minimize a smooth objective subject to per-coordinate box constraints $l \le x \le u$
/// via L-BFGS-B (Byrd–Lu–Nocedal–Zhu 1995: compact Hessian representation, exact
/// piecewise-linear Generalized Cauchy Point, Woodbury active-set subspace minimization,
/// and feasible Strong Wolfe / projected Armijo line search).
///
/// Convergence is verified to the exact projected-gradient KKT norm
/// $\|P_{[l, u]}(x - \nabla f(x)) - x\|_\infty \le \text{grad\_tol}$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] for invalid inputs/bounds/config, or
/// [`SoError::NumericalInstability`] if the initial evaluation is non-finite.
pub fn minimize_lbfgs_b<F: DiffObjective + ?Sized>(
    obj: &F,
    x0: &[f64],
    bounds: &Bounds,
    config: &LbfgsConfig,
) -> SoResult<OptimResult> {
    validate_x0(x0)?;
    bounds.validate(x0.len())?;
    config.validate()?;

    if bounds.is_unbounded() {
        return minimize_lbfgs(obj, x0, config);
    }

    let n = x0.len();
    let mut x = x0.to_vec();
    bounds.project(&mut x);

    let mut g = vec![0.0_f64; n];
    let mut f = obj.value_and_grad(&x, &mut g)?;
    let mut n_evals = 1usize;

    if !f.is_finite() || !g.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "minimize_lbfgs_b: non-finite value or gradient at projected x0".to_owned(),
        ));
    }

    let mut compact = CompactLbfgs::new(n, config.memory);
    let mut dir = vec![0.0_f64; n];
    let mut x_next = vec![0.0_f64; n];
    let mut g_next = vec![0.0_f64; n];
    let mut s = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut stagnant_steps = 0usize;

    for iter in 0..config.optim.max_iter {
        let pg_norm = bounds.projected_grad_norm(&x, &g);
        if pg_norm <= config.optim.grad_tol {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        let (x_c, x_bar) = compact.step(&x, &g, bounds)?;

        for ((di, &xb), &xi) in dir.iter_mut().zip(x_bar.iter()).zip(x.iter()) {
            *di = xb - xi;
        }

        // Descent safeguard: fall back to Cauchy step, then projected negative gradient
        if vec_dot(&g, &dir) >= 0.0 {
            for ((di, &xc), &xi) in dir.iter_mut().zip(x_c.iter()).zip(x.iter()) {
                *di = xc - xi;
            }
        }
        if vec_dot(&g, &dir) >= 0.0 {
            compact.clear();
            for (i, ((di, &xi), &gi)) in dir.iter_mut().zip(x.iter()).zip(g.iter()).enumerate() {
                let mut target = xi - gi;
                if let Some(l) = bounds.lower(i)
                    && target < l
                {
                    target = l;
                }
                if let Some(u) = bounds.upper(i)
                    && target > u
                {
                    target = u;
                }
                *di = target - xi;
            }
        }

        if vec_dot(&g, &dir) >= 0.0 {
            status = OptimStatus::Stagnated;
            break;
        }

        // Feasible Strong Wolfe when room exists along the ray, with Armijo fallback
        let alpha_max = max_feasible_step(&x, &dir, bounds);
        let mut wolfe_f: Option<f64> = None;

        if alpha_max > 1.0 + 1e-12 {
            let mut wolfe_cfg = config.wolfe.clone();
            wolfe_cfg.alpha_max = alpha_max.min(config.wolfe.alpha_max);
            wolfe_cfg.alpha_init = 1.0_f64.min(wolfe_cfg.alpha_max);
            if let Ok(ls) = strong_wolfe_line_search(
                obj,
                LineSearchPoint { x: &x, f, grad: &g },
                &dir,
                &wolfe_cfg,
                &mut x_next,
                &mut g_next,
            ) {
                n_evals += ls.n_evals;
                bounds.project(&mut x_next);
                wolfe_f = Some(ls.value);
            }
        }

        let accepted_f = if let Some(val) = wolfe_f {
            val
        } else {
            let armijo_cfg = ArmijoConfig {
                alpha_init: 1.0_f64.min(alpha_max.max(1e-12)),
                ..ArmijoConfig::default()
            };
            let Ok(ls) = armijo_backtracking(
                obj,
                LineSearchPoint { x: &x, f, grad: &g },
                &dir,
                Some(bounds),
                &armijo_cfg,
                &mut x_next,
            ) else {
                status = OptimStatus::LineSearchFailed;
                break;
            };
            n_evals += ls.n_evals;
            bounds.project(&mut x_next);
            let f_val = obj.value_and_grad(&x_next, &mut g_next)?;
            n_evals += 1;
            if !f_val.is_finite() || !g_next.iter().all(|v| v.is_finite()) {
                status = OptimStatus::LineSearchFailed;
                break;
            }
            f_val
        };

        for (((si, yi), (&xn, &xo)), (&gn, &go)) in s
            .iter_mut()
            .zip(y.iter_mut())
            .zip(x_next.iter().zip(x.iter()))
            .zip(g_next.iter().zip(g.iter()))
        {
            *si = xn - xo;
            *yi = gn - go;
        }

        let df = (f - accepted_f).abs();
        let step_inf = inf_norm(&s);
        let f_scale = f.abs().max(1.0);

        x.copy_from_slice(&x_next);
        g.copy_from_slice(&g_next);
        f = accepted_f;

        if bounds.projected_grad_norm(&x, &g) <= config.optim.grad_tol {
            status = OptimStatus::Converged;
            break;
        }

        if step_inf <= config.optim.x_tol && df <= config.optim.f_tol * f_scale {
            stagnant_steps += 1;
            if stagnant_steps >= 3 {
                status = OptimStatus::Stagnated;
                break;
            }
        } else {
            stagnant_steps = 0;
        }

        compact.push(&s, &y);
    }

    let grad_norm = bounds.projected_grad_norm(&x, &g);
    Ok(OptimResult {
        x,
        value: f,
        grad: Some(g),
        grad_norm,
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
    use crate::traits::ScalarObjective;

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

    impl DiffObjective for Rosenbrock {
        fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
            grad.fill(0.0);
            let mut sum = 0.0;
            for i in 0..(x.len() - 1) {
                let a = 1.0 - x[i];
                let b = x[i + 1] - x[i] * x[i];
                sum += a * a + 100.0 * b * b;
                grad[i] += -2.0 * a - 400.0 * x[i] * b;
                grad[i + 1] += 200.0 * b;
            }
            Ok(sum)
        }
    }

    struct LogisticMle {
        x: Vec<[f64; 2]>,
        y: Vec<f64>,
    }

    impl ScalarObjective for LogisticMle {
        fn value(&self, beta: &[f64]) -> SoResult<f64> {
            let mut nll = 0.0;
            for (row, &yi) in self.x.iter().zip(self.y.iter()) {
                let eta = row[0] * beta[0] + row[1] * beta[1];
                let softplus = if eta > 0.0 {
                    eta + (-eta).exp().ln_1p()
                } else {
                    eta.exp().ln_1p()
                };
                nll += softplus - yi * eta;
            }
            Ok(nll)
        }
    }

    impl DiffObjective for LogisticMle {
        fn value_and_grad(&self, beta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
            grad.fill(0.0);
            let mut nll = 0.0;
            for (row, &yi) in self.x.iter().zip(self.y.iter()) {
                let eta = row[0] * beta[0] + row[1] * beta[1];
                let softplus = if eta > 0.0 {
                    eta + (-eta).exp().ln_1p()
                } else {
                    eta.exp().ln_1p()
                };
                nll += softplus - yi * eta;
                let p = 1.0 / (1.0 + (-eta).exp());
                let diff = p - yi;
                grad[0] += diff * row[0];
                grad[1] += diff * row[1];
            }
            Ok(nll)
        }
    }

    #[test]
    fn singular_compact_step_restarts_once_but_nonfinite_history_errors() {
        let mut compact = super::CompactLbfgs::new(1, 1);
        compact.push(&[1.0], &[1.0]);
        compact.sy_list[0] = 0.0;
        let bounds = super::Bounds::new(vec![(Some(0.0), Some(2.0))]).unwrap();
        assert!(matches!(
            compact.factor(),
            Err(so_core::SoError::SingularMatrix(_))
        ));
        let (_, step) = compact.step(&[1.0], &[2.0], &bounds).unwrap();
        assert_eq!(step, [0.0]);
        assert!(compact.s_list.is_empty());
        compact.push(&[1.0], &[1.0]);
        compact.sy_list[0] = f64::NAN;
        assert!(compact.step(&[1.0], &[2.0], &bounds).is_err());
        assert_eq!(compact.s_list.len(), 1);
    }

    #[test]
    fn bfgs_and_lbfgs_solve_2d_and_10d_rosenbrock_and_logistic_mle() {
        let cfg_bfgs = OptimConfig {
            max_iter: 1000,
            grad_tol: 1e-11,
            f_tol: 1e-15,
            x_tol: 1e-15,
        };
        let r2 = minimize_bfgs(&Rosenbrock, &[-1.2, 1.0], &cfg_bfgs).unwrap();
        assert!(r2.converged, "status={:?}, g={}", r2.status, r2.grad_norm);
        assert!((r2.x[0] - 1.0).abs() < 1e-10);
        assert!((r2.x[1] - 1.0).abs() < 1e-10);
        assert!(r2.inv_hessian.is_some());

        let x0_10 = vec![-1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0];
        let cfg_lbfgs = LbfgsConfig {
            optim: OptimConfig {
                max_iter: 2000,
                grad_tol: 1e-11,
                f_tol: 1e-15,
                x_tol: 1e-15,
            },
            memory: 10,
            wolfe: WolfeConfig::default(),
        };
        let r10 = minimize_lbfgs(&Rosenbrock, &x0_10, &cfg_lbfgs).unwrap();
        assert!(
            r10.converged,
            "status={:?}, g={}",
            r10.status, r10.grad_norm
        );
        for &xi in &r10.x {
            assert!((xi - 1.0).abs() < 1e-10, "x={:?}", r10.x);
        }

        // Logistic MLE
        let logit = LogisticMle {
            x: vec![
                [1.0, -2.0],
                [1.0, -1.5],
                [1.0, -1.0],
                [1.0, -0.5],
                [1.0, 0.0],
                [1.0, 0.5],
                [1.0, 1.0],
                [1.0, 1.5],
                [1.0, 2.0],
                [1.0, 2.5],
            ],
            y: vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        };
        let r_mle = minimize_lbfgs(&logit, &[0.0, 0.0], &cfg_lbfgs).unwrap();
        assert!(r_mle.converged);
        assert!(r_mle.grad_norm < 1e-11);

        // Beale function: min at (3.0, 0.5), f* = 0
        struct Beale;
        impl ScalarObjective for Beale {
            fn value(&self, x: &[f64]) -> SoResult<f64> {
                let t1 = 1.5 - x[0] + x[0] * x[1];
                let t2 = 2.25 - x[0] + x[0] * x[1] * x[1];
                let t3 = 2.625 - x[0] + x[0] * x[1].powi(3);
                Ok(t1 * t1 + t2 * t2 + t3 * t3)
            }
        }
        impl DiffObjective for Beale {
            fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                let (x0, x1) = (x[0], x[1]);
                let t1 = 1.5 - x0 + x0 * x1;
                let t2 = 2.25 - x0 + x0 * x1 * x1;
                let t3 = 2.625 - x0 + x0 * x1.powi(3);
                grad[0] =
                    2.0 * (t1 * (-1.0 + x1) + t2 * (-1.0 + x1 * x1) + t3 * (-1.0 + x1.powi(3)));
                grad[1] = 2.0 * (t1 * x0 + t2 * (2.0 * x0 * x1) + t3 * (3.0 * x0 * x1 * x1));
                Ok(t1 * t1 + t2 * t2 + t3 * t3)
            }
        }
        let r_beale_bfgs = minimize_bfgs(&Beale, &[0.5, 0.2], &cfg_bfgs).unwrap();
        assert!(r_beale_bfgs.converged);
        assert!((r_beale_bfgs.x[0] - 3.0).abs() < 1e-10);
        assert!((r_beale_bfgs.x[1] - 0.5).abs() < 1e-10);

        let r_beale_lbfgs = minimize_lbfgs(&Beale, &[0.5, 0.2], &cfg_lbfgs).unwrap();
        assert!(r_beale_lbfgs.converged);
        assert!((r_beale_lbfgs.x[0] - 3.0).abs() < 1e-10);
        assert!((r_beale_lbfgs.x[1] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn lbfgs_b_hits_exact_kkt_on_constrained_quadratic_and_rosenbrock() {
        // Constrained quadratic: min 0.5 * ((x0 - 3)^2 + 4*(x1 + 2)^2 + (x2 - 1)^2 + 2*x0*x2)
        // subject to x0 in [0, 1.5], x1 in [-1.0, 5.0], x2 in [0.0, 3.0]
        // Active bounds: x0 hits upper 1.5, x1 hits lower -1.0, x2 stays strictly interior!
        struct ConstrainedQuad;
        impl ScalarObjective for ConstrainedQuad {
            fn value(&self, x: &[f64]) -> SoResult<f64> {
                Ok(0.5 * (x[0] - 3.0).powi(2)
                    + 2.0 * (x[1] + 2.0).powi(2)
                    + 0.5 * (x[2] - 1.0).powi(2)
                    + x[0] * x[2])
            }
        }
        impl DiffObjective for ConstrainedQuad {
            fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                grad[0] = (x[0] - 3.0) + x[2];
                grad[1] = 4.0 * (x[1] + 2.0);
                grad[2] = (x[2] - 1.0) + x[0];
                self.value(x)
            }
        }

        let bounds = Bounds::new(vec![
            (Some(0.0), Some(1.5)),
            (Some(-1.0), Some(5.0)),
            (Some(-5.0), Some(3.0)),
        ])
        .unwrap();
        let cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: 500,
                grad_tol: 1e-11,
                f_tol: 1e-15,
                x_tol: 1e-15,
            },
            memory: 10,
            wolfe: WolfeConfig::default(),
        };
        let res = minimize_lbfgs_b(&ConstrainedQuad, &[0.5, 2.0, 0.0], &bounds, &cfg).unwrap();
        assert!(
            res.converged,
            "status={:?}, pg={}",
            res.status, res.grad_norm
        );
        // Analytic KKT solution: x0 = 1.5, x1 = -1.0, x2 = 1.0 - 1.5 = -0.5!
        assert!((res.x[0] - 1.5).abs() < 1e-10, "x={:?}", res.x);
        assert!((res.x[1] - (-1.0)).abs() < 1e-10, "x={:?}", res.x);
        assert!((res.x[2] - (-0.5)).abs() < 1e-10, "x={:?}", res.x);
        let g = res.grad.as_ref().unwrap();
        assert!(g[0] < 0.0); // upper bound active
        assert!(g[1] > 0.0); // lower bound active
        assert!(g[2].abs() < 1e-10); // interior stationary

        // Constrained 2D Rosenbrock with upper bound x0 <= 0.5 => optimum at (0.5, 0.25)!
        let r_bounds = Bounds::new(vec![(Some(-2.0), Some(0.5)), (Some(-2.0), Some(2.0))]).unwrap();
        let res_r = minimize_lbfgs_b(&Rosenbrock, &[-1.2, 1.0], &r_bounds, &cfg).unwrap();
        assert!(
            res_r.converged,
            "status={:?}, pg={}",
            res_r.status, res_r.grad_norm
        );
        assert!((res_r.x[0] - 0.5).abs() < 1e-10, "x={:?}", res_r.x);
        assert!((res_r.x[1] - 0.25).abs() < 1e-10, "x={:?}", res_r.x);
        assert!(res_r.grad_norm < 1e-10);
    }
}
