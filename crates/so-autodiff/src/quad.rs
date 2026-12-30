//! Differentiable 15-point Gauss–Kronrod `(G7, K15)` numerical quadrature over
//! `f64`, [`Dual`], [`HyperDual`], and static [`GraphBuilder`] reverse-mode tapes.
//!
//! Features:
//! - Exact 21-digit IEEE-754 symmetric `(G7, K15)` abscissae and weights (QUADPACK `dqk15`,
//!   exact for polynomials of degree $\le 23$, $O(h^{24})$ local error).
//! - Exact automatic Leibniz boundary differentiation
//!   $\partial_\theta \int_{a(\theta)}^{b(\theta)} f(t; \theta)\,dt$ through `Dual`,
//!   `HyperDual`, and `GraphBuilder::quad_gk15` — never short-circuiting zero-width
//!   primal intervals when boundary tangents are non-zero.
//! - Component-wise QUADPACK error rescaling with exact product-rule roundoff floor
//!   and immediate fail-closed error on non-finite samples.
//! - Finite, semi-infinite, and doubly-infinite domain transformations via strictly
//!   open quadrature nodes.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::{Add, AddAssign, Div, Mul, Sub};

use so_core::{ConfigBuilder, SoError, SoResult, validate_positive};
use so_special::NeumaierSum;

use crate::dual::{Dual, HyperDual};
use crate::graph::{GraphBuilder, Var};

/// Non-negative 15-point Gauss–Kronrod abscissae on `[0, 1]` in descending order.
///
/// `GK15_X[7] == 0.0` is the panel center; odd indices (`1, 3, 5`) and the center
/// (`7`) form the embedded 7-point Gauss–Legendre rule $G_7$.
#[allow(
    clippy::excessive_precision,
    reason = "QUADPACK dqk15 21-digit reference abscissae"
)]
pub const GK15_X: [f64; 8] = [
    0.991_455_371_120_812_639_21,
    0.949_107_912_342_758_524_53,
    0.864_864_423_359_769_072_79,
    0.741_531_185_599_394_439_86,
    0.586_087_235_467_691_130_29,
    0.405_845_151_377_397_166_91,
    0.207_784_955_007_898_467_60,
    0.000_000_000_000_000_000_00,
];

/// Weights of the 15-point Gauss–Kronrod rule $K_{15}$ corresponding to [`GK15_X`].
#[allow(
    clippy::excessive_precision,
    reason = "QUADPACK dqk15 21-digit reference K15 weights"
)]
pub const GK15_W15: [f64; 8] = [
    0.022_935_322_010_529_224_96,
    0.063_092_092_629_978_553_29,
    0.104_790_010_322_250_183_84,
    0.140_653_259_715_525_918_75,
    0.169_004_726_639_267_902_83,
    0.190_350_578_064_785_409_91,
    0.204_432_940_075_298_892_41,
    0.209_482_141_084_727_828_01,
];

/// Weights of the embedded 7-point Gauss–Legendre rule $G_7$ at `GK15_X[1]`,
/// `GK15_X[3]`, `GK15_X[5]`, and center `GK15_X[7] = 0.0` ($512 / 1225$).
#[allow(
    clippy::excessive_precision,
    reason = "QUADPACK dqk15 21-digit reference G7 weights"
)]
pub const GK15_W7: [f64; 4] = [
    0.129_484_966_168_869_693_27,
    0.279_705_391_489_276_667_90,
    0.381_830_050_505_118_944_95,
    0.417_959_183_673_469_387_76,
];

/// Ordered 15-point canonical nodes $\xi_q \in (-1, 1)$ for static tape lowering.
const GK15_NODES_15: [f64; 15] = [
    -GK15_X[0], -GK15_X[1], -GK15_X[2], -GK15_X[3], -GK15_X[4], -GK15_X[5], -GK15_X[6], GK15_X[7],
    GK15_X[6], GK15_X[5], GK15_X[4], GK15_X[3], GK15_X[2], GK15_X[1], GK15_X[0],
];

/// Ordered 15-point canonical weights $w_q^{(15)}$ matching `GK15_NODES_15`.
const GK15_WEIGHTS_15: [f64; 15] = [
    GK15_W15[0],
    GK15_W15[1],
    GK15_W15[2],
    GK15_W15[3],
    GK15_W15[4],
    GK15_W15[5],
    GK15_W15[6],
    GK15_W15[7],
    GK15_W15[6],
    GK15_W15[5],
    GK15_W15[4],
    GK15_W15[3],
    GK15_W15[2],
    GK15_W15[1],
    GK15_W15[0],
];

/// Minimum scale threshold before applying the QUADPACK $50 \varepsilon_{\text{mach}}$ roundoff floor.
const ROUNDOFF_FACTOR: f64 = 50.0 * f64::EPSILON;
const ROUNDOFF_GUARD_MIN: f64 = f64::MIN_POSITIVE / ROUNDOFF_FACTOR;

/// Scalar algebra supported by differentiable quadrature and generic ODE right-hand sides.
///
/// Implemented for `f64` (1 component), [`Dual`] (2 components), and [`HyperDual`] (4 components).
pub trait QuadScalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Mul<f64, Output = Self>
    + AddAssign
{
    /// Number of scalar components (`1` for `f64`, `2` for `Dual`, `4` for `HyperDual`).
    const N_COMP: usize;

    /// Additive identity.
    fn zero() -> Self;

    /// Embed a constant `f64` with zero derivative components.
    fn from_f64(value: f64) -> Self;

    /// Extract the primal `f64` value.
    fn primal(self) -> f64;

    /// Return `true` iff every scalar component is finite.
    fn is_all_finite(self) -> bool;

    /// Read component `idx` (`0 <= idx < Self::N_COMP`).
    fn component(self, idx: usize) -> f64;

    /// Reconstruct a scalar from its leading `Self::N_COMP` components.
    fn from_components(comps: [f64; 4]) -> Self;

    /// Exact product-rule component-wise magnitude bound for `self * S`,
    /// where `abs_sums[r]` is the weighted absolute sum of component `r` of `S`.
    ///
    /// For `Dual` ($r=1$): $|h_0| A_1 + |h_1| A_0$.
    /// For `HyperDual` ($r=3$): $|h_0| A_3 + |h_1| A_2 + |h_2| A_1 + |h_{12}| A_0$.
    fn product_abs_scale(self, abs_sums: &[f64; 4], comp: usize) -> f64;
}

impl QuadScalar for f64 {
    const N_COMP: usize = 1;

    #[inline]
    fn zero() -> Self {
        0.0
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }

    #[inline]
    fn primal(self) -> f64 {
        self
    }

    #[inline]
    fn is_all_finite(self) -> bool {
        self.is_finite()
    }

    #[inline]
    fn component(self, _idx: usize) -> f64 {
        self
    }

    #[inline]
    fn from_components(comps: [f64; 4]) -> Self {
        comps[0]
    }

    #[inline]
    fn product_abs_scale(self, abs_sums: &[f64; 4], _comp: usize) -> f64 {
        self.abs() * abs_sums[0]
    }
}

impl QuadScalar for Dual {
    const N_COMP: usize = 2;

    #[inline]
    fn zero() -> Self {
        Self::constant(0.0)
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        Self::constant(value)
    }

    #[inline]
    fn primal(self) -> f64 {
        self.val
    }

    #[inline]
    fn is_all_finite(self) -> bool {
        self.is_finite()
    }

    #[inline]
    fn component(self, idx: usize) -> f64 {
        match idx {
            0 => self.val,
            _ => self.deriv,
        }
    }

    #[inline]
    fn from_components(comps: [f64; 4]) -> Self {
        Self::new(comps[0], comps[1])
    }

    #[inline]
    fn product_abs_scale(self, abs_sums: &[f64; 4], comp: usize) -> f64 {
        match comp {
            0 => self.val.abs() * abs_sums[0],
            _ => self.val.abs() * abs_sums[1] + self.deriv.abs() * abs_sums[0],
        }
    }
}

impl QuadScalar for HyperDual {
    const N_COMP: usize = 4;

    #[inline]
    fn zero() -> Self {
        Self::constant(0.0)
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        Self::constant(value)
    }

    #[inline]
    fn primal(self) -> f64 {
        self.val
    }

    #[inline]
    fn is_all_finite(self) -> bool {
        self.is_finite()
    }

    #[inline]
    fn component(self, idx: usize) -> f64 {
        match idx {
            0 => self.val,
            1 => self.d1,
            2 => self.d2,
            _ => self.d12,
        }
    }

    #[inline]
    fn from_components(comps: [f64; 4]) -> Self {
        Self::new(comps[0], comps[1], comps[2], comps[3])
    }

    #[inline]
    fn product_abs_scale(self, abs_sums: &[f64; 4], comp: usize) -> f64 {
        match comp {
            0 => self.val.abs() * abs_sums[0],
            1 => self.val.abs() * abs_sums[1] + self.d1.abs() * abs_sums[0],
            2 => self.val.abs() * abs_sums[2] + self.d2.abs() * abs_sums[0],
            _ => {
                self.val.abs() * abs_sums[3]
                    + self.d1.abs() * abs_sums[2]
                    + self.d2.abs() * abs_sums[1]
                    + self.d12.abs() * abs_sums[0]
            }
        }
    }
}

/// Integration domain for adaptive or static-tape Gauss–Kronrod quadrature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QuadDomain<S> {
    /// Finite interval $\[a, b\]$ (supports both $a \le b$ and $a > b$, as well as
    /// differentiable boundary endpoints $a(\theta), b(\theta)$).
    Finite(S, S),
    /// Semi-infinite lower interval $(-\infty, b\]$ mapped via $t(u) = b - (1 - u)/u$ on $u \in (0, 1\]$.
    SemiInfiniteLower(S),
    /// Semi-infinite upper interval $\[a, +\infty)$ mapped via $t(u) = a + (1 - u)/u$ on $u \in (0, 1\]$.
    SemiInfiniteUpper(S),
    /// Doubly-infinite real line $(-\infty, +\infty)$ mapped via $t(u) = u / ((1 - u)(1 + u))$ on $u \in (-1, 1)$.
    Infinite,
}

/// Configuration for adaptive Gauss–Kronrod quadrature ([`quad_gk15_adaptive`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadConfig {
    /// Absolute error tolerance applied to every scalar/derivative component (default `1e-10`).
    pub abs_tol: f64,
    /// Relative error tolerance applied to every scalar/derivative component (default `1e-10`).
    pub rel_tol: f64,
    /// Maximum number of adaptive panel bisections allowed (default `256`).
    pub max_subdivisions: usize,
}

impl Default for QuadConfig {
    fn default() -> Self {
        Self {
            abs_tol: 1e-10,
            rel_tol: 1e-10,
            max_subdivisions: 256,
        }
    }
}

impl QuadConfig {
    /// Create a fluent [`QuadConfigBuilder`] starting from [`QuadConfig::default`].
    #[must_use]
    pub fn builder() -> QuadConfigBuilder {
        QuadConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate tolerance and subdivision bounds.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if tolerances
    /// are non-finite or negative (or both zero), or if `max_subdivisions == 0`.
    pub fn validate(&self) -> SoResult<()> {
        if !self.abs_tol.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "QuadConfig::abs_tol".to_owned(),
                index: 0,
            });
        }
        if !self.rel_tol.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "QuadConfig::rel_tol".to_owned(),
                index: 0,
            });
        }
        if self.abs_tol < 0.0 || self.rel_tol < 0.0 || (self.abs_tol == 0.0 && self.rel_tol == 0.0)
        {
            return Err(SoError::InvalidInput(format!(
                "QuadConfig requires non-negative tolerances with at least one positive (got abs_tol={}, rel_tol={})",
                self.abs_tol, self.rel_tol
            )));
        }
        if self.rel_tol > 0.0 {
            validate_positive("QuadConfig::rel_tol", self.rel_tol)?;
        }
        if self.max_subdivisions == 0 {
            return Err(SoError::InvalidInput(
                "QuadConfig::max_subdivisions must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Fluent builder for [`QuadConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, Copy)]
pub struct QuadConfigBuilder {
    config: QuadConfig,
}

impl QuadConfigBuilder {
    /// Set absolute error tolerance.
    #[must_use]
    pub const fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.config.abs_tol = abs_tol;
        self
    }

    /// Set relative error tolerance.
    #[must_use]
    pub const fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.config.rel_tol = rel_tol;
        self
    }

    /// Set maximum adaptive panel subdivisions.
    #[must_use]
    pub const fn with_max_subdivisions(mut self, max_subdivisions: usize) -> Self {
        self.config.max_subdivisions = max_subdivisions;
        self
    }
}

impl ConfigBuilder for QuadConfigBuilder {
    type Config = QuadConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Result of single-panel ([`quad_gk15`]) or adaptive ([`quad_gk15_adaptive`])
/// 15-point Gauss–Kronrod quadrature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadResult<S> {
    /// Quadrature value (carrying exact derivatives when `S` is [`Dual`] or [`HyperDual`]).
    pub value: S,
    /// QUADPACK-rescaled primal error estimate.
    pub error_estimate: f64,
    /// Raw primal difference $|I_{15} - I_7|$.
    pub raw_error: f64,
    /// Maximum QUADPACK-rescaled error across all scalar/derivative components.
    pub max_component_error: f64,
    /// Total number of integrand evaluations performed.
    pub n_evals: usize,
    /// Number of panel bisections performed (`0` for a single panel).
    pub n_subdivisions: usize,
    /// Whether all components satisfied the requested error tolerances.
    pub converged: bool,
}

/// Internal panel record for single-panel and adaptive evaluation.
#[derive(Debug, Clone, Copy)]
struct PanelEval<S> {
    alpha: S,
    beta: S,
    value: S,
    err_comp: [f64; 4],
    raw_err: f64,
    id: usize,
}

#[derive(Debug, Clone, Copy)]
struct HeapPanel<S> {
    priority: f64,
    panel: PanelEval<S>,
}

impl<S> PartialEq for HeapPanel<S> {
    fn eq(&self, other: &Self) -> bool {
        self.priority.to_bits() == other.priority.to_bits() && self.panel.id == other.panel.id
    }
}

impl<S> Eq for HeapPanel<S> {}

impl<S> PartialOrd for HeapPanel<S> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<S> Ord for HeapPanel<S> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.panel.id.cmp(&self.panel.id))
    }
}

/// Evaluate a single 15-point Gauss–Kronrod `(G7, K15)` panel on `[alpha, beta]` in scalar `S`.
///
/// Never short-circuits `beta.primal() == alpha.primal()` so Leibniz boundary derivatives
/// remain exact at zero-width primal intervals.
fn eval_gk15_panel<S, F>(alpha: S, beta: S, id: usize, f: &mut F) -> SoResult<PanelEval<S>>
where
    S: QuadScalar,
    F: FnMut(S) -> SoResult<S>,
{
    if !alpha.is_all_finite() {
        return Err(SoError::NonFiniteInput {
            name: "quad panel lower bound".to_owned(),
            index: 0,
        });
    }
    if !beta.is_all_finite() {
        return Err(SoError::NonFiniteInput {
            name: "quad panel upper bound".to_owned(),
            index: 0,
        });
    }

    let c = (alpha + beta) * 0.5;
    let h = (beta - alpha) * 0.5;

    let fc = f(c)?;
    if !fc.is_all_finite() {
        return Err(SoError::NumericalInstability(
            "quad_gk15: non-finite integrand value at panel center".to_owned(),
        ));
    }

    let mut fm = [S::zero(); 7];
    let mut fp = [S::zero(); 7];
    for k in 0..7 {
        let dx = h * GK15_X[k];
        let v_minus = f(c - dx)?;
        if !v_minus.is_all_finite() {
            return Err(SoError::NumericalInstability(format!(
                "quad_gk15: non-finite integrand value at left node {k}"
            )));
        }
        let v_plus = f(c + dx)?;
        if !v_plus.is_all_finite() {
            return Err(SoError::NumericalInstability(format!(
                "quad_gk15: non-finite integrand value at right node {k}"
            )));
        }
        fm[k] = v_minus;
        fp[k] = v_plus;
    }

    let mut s15 = fc * GK15_W15[7];
    for k in 0..7 {
        s15 += (fm[k] + fp[k]) * GK15_W15[k];
    }

    let mut s7 = fc * GK15_W7[3];
    for (j, &w7) in GK15_W7.iter().take(3).enumerate() {
        let k = 2 * j + 1;
        s7 += (fm[k] + fp[k]) * w7;
    }

    let i15 = h * s15;
    let i7 = h * s7;
    if !i15.is_all_finite() || !i7.is_all_finite() {
        return Err(SoError::NumericalInstability(
            "quad_gk15: non-finite panel integral".to_owned(),
        ));
    }

    // Component-wise weighted absolute sums & mean-deviation sums for exact product-rule
    // roundoff floor and QUADPACK rescaling across all components.
    let mut abs_sums = [0.0_f64; 4];
    let mut dev_sums = [0.0_f64; 4];
    for r in 0..S::N_COMP {
        let f_mean = 0.5 * s15.component(r);
        let fc_r = fc.component(r);
        let mut a_sum = GK15_W15[7] * fc_r.abs();
        let mut d_sum = GK15_W15[7] * (fc_r - f_mean).abs();
        for k in 0..7 {
            let w = GK15_W15[k];
            let l_r = fm[k].component(r);
            let r_r = fp[k].component(r);
            a_sum += w * (l_r.abs() + r_r.abs());
            d_sum += w * ((l_r - f_mean).abs() + (r_r - f_mean).abs());
        }
        abs_sums[r] = a_sum;
        dev_sums[r] = d_sum;
    }

    let mut err_comp = [0.0_f64; 4];
    let raw_err = (i15.primal() - i7.primal()).abs();
    for (r, err_slot) in err_comp.iter_mut().enumerate().take(S::N_COMP) {
        let e0 = (i15.component(r) - i7.component(r)).abs();
        let i_abs_eff = h.product_abs_scale(&abs_sums, r);
        let i_asc_eff = h.product_abs_scale(&dev_sums, r);

        let e1 = if i_asc_eff > 0.0 && e0 > 0.0 && e0 <= i_asc_eff {
            let ratio = 200.0 * e0 / i_asc_eff;
            let scale = (ratio * ratio.sqrt()).min(1.0);
            i_asc_eff * scale
        } else {
            e0
        };

        let e_final = if i_abs_eff > ROUNDOFF_GUARD_MIN {
            e1.max(ROUNDOFF_FACTOR * i_abs_eff)
        } else {
            e1
        };
        if !e_final.is_finite() {
            return Err(SoError::NumericalInstability(
                "quad_gk15: non-finite error estimate".to_owned(),
            ));
        }
        *err_slot = e_final;
    }

    Ok(PanelEval {
        alpha,
        beta,
        value: i15,
        err_comp,
        raw_err,
        id,
    })
}

/// Evaluate a single 15-point Gauss–Kronrod `(G7, K15)` rule on finite interval `\[a, b\]`.
///
/// Supports `f64`, [`Dual`], and [`HyperDual`] with exact Leibniz boundary differentiation
/// (including zero-width primal intervals $a(\theta_0) = b(\theta_0)$ with non-zero boundary
/// tangents).
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `a` or `b` is non-finite, or
/// [`SoError::NumericalInstability`] (or the integrand's error) if any sample is non-finite.
pub fn quad_gk15<S, F>(mut f: F, a: S, b: S) -> SoResult<QuadResult<S>>
where
    S: QuadScalar,
    F: FnMut(S) -> SoResult<S>,
{
    let panel = eval_gk15_panel(a, b, 0, &mut f)?;
    let mut max_comp_err = 0.0_f64;
    for &e in panel.err_comp.iter().take(S::N_COMP) {
        max_comp_err = max_comp_err.max(e);
    }
    Ok(QuadResult {
        value: panel.value,
        error_estimate: panel.err_comp[0],
        raw_error: panel.raw_err,
        max_component_error: max_comp_err,
        n_evals: 15,
        n_subdivisions: 0,
        converged: true,
    })
}

/// Compute component-wise excess error ratio for global adaptive priority ordering.
#[inline]
fn panel_excess_ratio<S: QuadScalar>(
    err_comp: &[f64; 4],
    tot_val_comp: &[f64; 4],
    abs_tol: f64,
    rel_tol: f64,
) -> f64 {
    let mut max_ratio = 0.0_f64;
    for r in 0..S::N_COMP {
        let denom = abs_tol.max(rel_tol * tot_val_comp[r].abs()).max(1e-300);
        let ratio = err_comp[r] / denom;
        if ratio > max_ratio {
            max_ratio = ratio;
        }
    }
    max_ratio
}

/// Core adaptive global max-heap `(G7, K15)` driver over initial panel list `init_panels`.
fn adaptive_gk15_loop<S, F>(
    init_panels: &[(S, S)],
    config: &QuadConfig,
    f: &mut F,
) -> SoResult<QuadResult<S>>
where
    S: QuadScalar,
    F: FnMut(S) -> SoResult<S>,
{
    let mut next_id = 0usize;
    let mut initial_evals = Vec::with_capacity(init_panels.len());
    let mut tot_val = [0.0_f64; 4];
    let mut tot_err = [0.0_f64; 4];
    let mut tot_raw_err = 0.0_f64;
    let mut n_evals = 0usize;

    for &(a, b) in init_panels {
        let p = eval_gk15_panel(a, b, next_id, f)?;
        next_id += 1;
        n_evals += 15;
        for r in 0..S::N_COMP {
            tot_val[r] += p.value.component(r);
            tot_err[r] += p.err_comp[r];
        }
        tot_raw_err += p.raw_err;
        initial_evals.push(p);
    }

    let mut heap: BinaryHeap<HeapPanel<S>> = BinaryHeap::with_capacity(init_panels.len() + 32);
    for p in initial_evals {
        let prio = panel_excess_ratio::<S>(&p.err_comp, &tot_val, config.abs_tol, config.rel_tol);
        heap.push(HeapPanel {
            priority: prio,
            panel: p,
        });
    }

    let mut done_panels: Vec<PanelEval<S>> = Vec::new();
    let mut n_subdivisions = 0usize;
    let mut converged = false;

    loop {
        let mut all_ok = true;
        for r in 0..S::N_COMP {
            let tol_r = config.abs_tol.max(config.rel_tol * tot_val[r].abs());
            if tot_err[r] > tol_r {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            converged = true;
            break;
        }
        if n_subdivisions >= config.max_subdivisions {
            break;
        }

        let Some(top) = heap.pop() else {
            break;
        };
        let p = top.panel;
        let mid = (p.alpha + p.beta) * 0.5;
        // Stop splitting a panel whose primal midpoint collapses onto an endpoint.
        if mid.primal() == p.alpha.primal() || mid.primal() == p.beta.primal() {
            done_panels.push(p);
            continue;
        }

        let left = eval_gk15_panel(p.alpha, mid, next_id, f)?;
        next_id += 1;
        let right = eval_gk15_panel(mid, p.beta, next_id, f)?;
        next_id += 1;
        n_evals += 30;
        n_subdivisions += 1;

        for r in 0..S::N_COMP {
            tot_val[r] += left.value.component(r) + right.value.component(r) - p.value.component(r);
            tot_err[r] += left.err_comp[r] + right.err_comp[r] - p.err_comp[r];
            if tot_err[r] < 0.0 {
                tot_err[r] = 0.0;
            }
        }
        tot_raw_err = (tot_raw_err + left.raw_err + right.raw_err - p.raw_err).max(0.0);

        let prio_l =
            panel_excess_ratio::<S>(&left.err_comp, &tot_val, config.abs_tol, config.rel_tol);
        let prio_r =
            panel_excess_ratio::<S>(&right.err_comp, &tot_val, config.abs_tol, config.rel_tol);
        heap.push(HeapPanel {
            priority: prio_l,
            panel: left,
        });
        heap.push(HeapPanel {
            priority: prio_r,
            panel: right,
        });
    }

    // Re-sum all terminal panels in deterministic panel-id order using compensated summation.
    let mut all_panels = done_panels;
    all_panels.reserve(heap.len());
    while let Some(hp) = heap.pop() {
        all_panels.push(hp.panel);
    }
    all_panels.sort_unstable_by_key(|p| p.id);

    let mut val_sums = [NeumaierSum::new(); 4];
    let mut err_sums = [NeumaierSum::new(); 4];
    let mut raw_sum = NeumaierSum::new();
    for p in &all_panels {
        for r in 0..S::N_COMP {
            val_sums[r].add(p.value.component(r));
            err_sums[r].add(p.err_comp[r]);
        }
        raw_sum.add(p.raw_err);
    }

    let mut final_val_comps = [0.0_f64; 4];
    let mut final_err_comps = [0.0_f64; 4];
    let mut max_comp_err = 0.0_f64;
    for r in 0..S::N_COMP {
        final_val_comps[r] = val_sums[r].sum();
        final_err_comps[r] = err_sums[r].sum();
        max_comp_err = max_comp_err.max(final_err_comps[r]);
    }
    let final_value = S::from_components(final_val_comps);

    // Re-check convergence against compensated sums in case floating-point drift occurred.
    if !converged {
        let mut ok_after_resum = true;
        for r in 0..S::N_COMP {
            let tol_r = config
                .abs_tol
                .max(config.rel_tol * final_val_comps[r].abs());
            if final_err_comps[r] > tol_r {
                ok_after_resum = false;
                break;
            }
        }
        converged = ok_after_resum;
    }

    if !converged {
        return Err(SoError::ConvergenceFailure {
            algorithm: "quad_gk15_adaptive".to_owned(),
            iterations: n_subdivisions,
            detail: format!(
                "failed to reach tolerance (abs_tol={:.3e}, rel_tol={:.3e}); max_component_error={max_comp_err:.3e}",
                config.abs_tol, config.rel_tol
            ),
        });
    }

    Ok(QuadResult {
        value: final_value,
        error_estimate: final_err_comps[0],
        raw_error: raw_sum.sum(),
        max_component_error: max_comp_err,
        n_evals,
        n_subdivisions,
        converged: true,
    })
}

/// Global adaptive 15-point Gauss–Kronrod `(G7, K15)` quadrature over finite,
/// semi-infinite, or infinite domains for `f64`, [`Dual`], or [`HyperDual`].
///
/// Adaptive subdivision refines all scalar and derivative components jointly so
/// forward derivatives converge even when the primal integrand vanishes identically.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] on invalid configuration
/// or non-finite domain bounds, [`SoError::NumericalInstability`] on non-finite samples,
/// or [`SoError::ConvergenceFailure`] if `config.max_subdivisions` is exhausted.
pub fn quad_gk15_adaptive<S, F>(
    mut f: F,
    domain: QuadDomain<S>,
    config: &QuadConfig,
) -> SoResult<QuadResult<S>>
where
    S: QuadScalar,
    F: FnMut(S) -> SoResult<S>,
{
    config.validate()?;
    match domain {
        QuadDomain::Finite(a, b) => {
            if !a.is_all_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "QuadDomain::Finite lower bound".to_owned(),
                    index: 0,
                });
            }
            if !b.is_all_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "QuadDomain::Finite upper bound".to_owned(),
                    index: 0,
                });
            }
            adaptive_gk15_loop(&[(a, b)], config, &mut f)
        }
        QuadDomain::SemiInfiniteUpper(a) => {
            if !a.is_all_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "QuadDomain::SemiInfiniteUpper lower bound".to_owned(),
                    index: 0,
                });
            }
            let u0 = S::from_f64(0.0);
            let u1 = S::from_f64(1.0);
            let mut transformed = |u: S| -> SoResult<S> {
                let u_p = u.primal();
                let inv_u = 1.0 / u_p;
                let shift = (1.0 - u_p) * inv_u;
                let jac = inv_u * inv_u;
                let t = a + S::from_f64(shift);
                let val = f(t)?;
                Ok(val * jac)
            };
            adaptive_gk15_loop(&[(u0, u1)], config, &mut transformed)
        }
        QuadDomain::SemiInfiniteLower(b) => {
            if !b.is_all_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "QuadDomain::SemiInfiniteLower upper bound".to_owned(),
                    index: 0,
                });
            }
            let u0 = S::from_f64(0.0);
            let u1 = S::from_f64(1.0);
            let mut transformed = |u: S| -> SoResult<S> {
                let u_p = u.primal();
                let inv_u = 1.0 / u_p;
                let shift = (1.0 - u_p) * inv_u;
                let jac = inv_u * inv_u;
                let t = b - S::from_f64(shift);
                let val = f(t)?;
                Ok(val * jac)
            };
            adaptive_gk15_loop(&[(u0, u1)], config, &mut transformed)
        }
        QuadDomain::Infinite => {
            let neg1 = S::from_f64(-1.0);
            let zero = S::from_f64(0.0);
            let pos1 = S::from_f64(1.0);
            let mut transformed = |u: S| -> SoResult<S> {
                let u_p = u.primal();
                let denom = (1.0 - u_p) * (1.0 + u_p);
                let t_p = u_p / denom;
                let jac = (1.0 + u_p * u_p) / (denom * denom);
                let val = f(S::from_f64(t_p))?;
                Ok(val * jac)
            };
            adaptive_gk15_loop(&[(neg1, zero), (zero, pos1)], config, &mut transformed)
        }
    }
}

impl GraphBuilder {
    /// Lower a composite $M$-panel 15-point Gauss–Kronrod quadrature
    /// $\int_{a}^{b} f(t; \theta)\,dt$ directly onto the static reverse-mode tape.
    ///
    /// Uses only existing affine / `LinearCombination` / `Mul` primitives so the
    /// resulting compiled graph automatically supports zero-allocation `eval_value`,
    /// `eval_value_and_grad`, exact Forward-over-Reverse `eval_hvp`, `eval_hessian`,
    /// `eval_third_dir`, and exact `hessian_sparsity_subspace`, including exact
    /// Leibniz boundary sensitivities when `a` or `b` depend on model parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_panels == 0`, or propagates errors from
    /// `integrand` or graph construction.
    pub fn quad_gk15<F>(&mut self, a: Var, b: Var, n_panels: usize, integrand: F) -> SoResult<Var>
    where
        F: FnMut(&mut Self, Var) -> SoResult<Var>,
    {
        self.quad_gk15_domain(QuadDomain::Finite(a, b), n_panels, integrand)
    }

    /// Lower a composite $M$-panel 15-point Gauss–Kronrod quadrature over any
    /// [`QuadDomain`] (`Finite`, `SemiInfiniteLower`, `SemiInfiniteUpper`, `Infinite`)
    /// directly onto the static reverse-mode tape.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_panels == 0`, or propagates errors from
    /// `integrand` or graph construction.
    pub fn quad_gk15_domain<F>(
        &mut self,
        domain: QuadDomain<Var>,
        n_panels: usize,
        mut integrand: F,
    ) -> SoResult<Var>
    where
        F: FnMut(&mut Self, Var) -> SoResult<Var>,
    {
        if n_panels == 0 {
            return Err(SoError::InvalidInput(
                "GraphBuilder::quad_gk15 requires n_panels >= 1".to_owned(),
            ));
        }

        let m_f = n_panels as f64;
        let total_nodes = 15 * n_panels;
        let mut f_vars = Vec::with_capacity(total_nodes);
        let mut w_all = Vec::with_capacity(total_nodes);

        match domain {
            QuadDomain::Finite(a, b) => {
                let inv_2m = 0.5 / m_f;
                for m in 0..n_panels {
                    let base = 2.0 * (m as f64) + 1.0;
                    for q in 0..15 {
                        let lambda = (base + GK15_NODES_15[q]) * inv_2m;
                        let t_var = self.linear_combination(&[1.0 - lambda, lambda], &[a, b])?;
                        let f_val = integrand(self, t_var)?;
                        f_vars.push(f_val);
                        w_all.push(GK15_WEIGHTS_15[q]);
                    }
                }
                let weighted = self.linear_combination(&w_all, &f_vars)?;
                let diff = self.sub(b, a);
                let scale = self.constant(inv_2m);
                let h_panel = self.mul(diff, scale);
                Ok(self.mul(h_panel, weighted))
            }
            QuadDomain::SemiInfiniteUpper(a) => {
                let inv_2m = 0.5 / m_f;
                for m in 0..n_panels {
                    let base = 2.0 * (m as f64) + 1.0;
                    for q in 0..15 {
                        let u = (base + GK15_NODES_15[q]) * inv_2m;
                        let shift = (1.0 - u) / u;
                        let w_eff = GK15_WEIGHTS_15[q] * inv_2m / (u * u);
                        let shift_var = self.constant(shift);
                        let t_var = self.add(a, shift_var);
                        let f_val = integrand(self, t_var)?;
                        f_vars.push(f_val);
                        w_all.push(w_eff);
                    }
                }
                self.linear_combination(&w_all, &f_vars)
            }
            QuadDomain::SemiInfiniteLower(b) => {
                let inv_2m = 0.5 / m_f;
                for m in 0..n_panels {
                    let base = 2.0 * (m as f64) + 1.0;
                    for q in 0..15 {
                        let u = (base + GK15_NODES_15[q]) * inv_2m;
                        let shift = (1.0 - u) / u;
                        let w_eff = GK15_WEIGHTS_15[q] * inv_2m / (u * u);
                        let shift_var = self.constant(shift);
                        let t_var = self.sub(b, shift_var);
                        let f_val = integrand(self, t_var)?;
                        f_vars.push(f_val);
                        w_all.push(w_eff);
                    }
                }
                self.linear_combination(&w_all, &f_vars)
            }
            QuadDomain::Infinite => {
                let inv_m = 1.0 / m_f;
                for m in 0..n_panels {
                    let u_lo = -1.0 + 2.0 * (m as f64) * inv_m;
                    let u_mid = u_lo + inv_m;
                    for q in 0..15 {
                        let u = u_mid + inv_m * GK15_NODES_15[q];
                        let denom = (1.0 - u) * (1.0 + u);
                        let t_const = u / denom;
                        let w_eff = GK15_WEIGHTS_15[q] * inv_m * (1.0 + u * u) / (denom * denom);
                        let t_var = self.constant(t_const);
                        let f_val = integrand(self, t_var)?;
                        f_vars.push(f_val);
                        w_all.push(w_eff);
                    }
                }
                self.linear_combination(&w_all, &f_vars)
            }
        }
    }
}
