//! 2D spatial point pattern summary functions and Complete Spatial Randomness (CSR)
//! Monte Carlo envelope tests (`spatstat` parity).
//!
//! Provides:
//! - [`RectWindow`] rectangular observation windows with exact area and membership checks.
//! - [`EdgeCorrection`] (`Isotropic` 4-quadrant exact Ripley arc weights, Ohser–Stoyan
//!   `Translation`, reduced-sample `Border`, and `None`).
//! - [`ripley_k`] (Ripley's $K(r)$), [`ripley_l`] (Besag's $L(r)$ and centered $L(r) - r$),
//!   and [`pair_correlation_g`] (Epanechnikov kernel pair-correlation function $g(r)$ using
//!   unbiased `divisor = "d"` with exact origin reflection-mass correction so
//!   $\mathbb{E}\[\hat{g}(r)\] \equiv 1$ under CSR for all $r > 0$).
//! - [`csr_envelope`] deterministic Rayon-parallel CSR pointwise and simultaneous global
//!   simulation envelopes plus exact Monte Carlo MAD and Diggle–Cressie–Loosmore–Ford (DCLF)
//!   goodness-of-fit tests.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, HypothesisTest, SoError, SoResult, SoRng, validate_finite_slice, validate_positive,
};
use so_linalg::{MatRef, validate_finite_mat};
use so_special::{NeumaierSum, lgamma};

/// Maximum edge-correction weight cap (matching `spatstat::Kest` `MAX_EDGE_WT = 100`).
const MAX_EDGE_WEIGHT: f64 = 100.0;
/// Default Stoyan bandwidth coefficient $c = 0.15$ in $h = c / \sqrt{\hat{\lambda}}$.
const DEFAULT_STOYAN_C: f64 = 0.15;

/// Axis-aligned 2D rectangular observation window $W = \[x_{\min}, x_{\max}\] \times \[y_{\min}, y_{\max}\]$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RectWindow {
    /// Minimum $x$-coordinate.
    pub x_min: f64,
    /// Maximum $x$-coordinate (`x_max > x_min`).
    pub x_max: f64,
    /// Minimum $y$-coordinate.
    pub y_min: f64,
    /// Maximum $y$-coordinate (`y_max > y_min`).
    pub y_max: f64,
}

impl RectWindow {
    /// Construct a validated rectangular window requiring finite bounds with
    /// `x_min < x_max` and `y_min < y_max`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid bounds.
    pub fn new(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> SoResult<Self> {
        let win = Self {
            x_min,
            x_max,
            y_min,
            y_max,
        };
        win.validate()?;
        Ok(win)
    }

    /// Construct the canonical unit square `\[0, 1\] x \[0, 1\]`.
    #[must_use]
    pub const fn unit_square() -> Self {
        Self {
            x_min: 0.0,
            x_max: 1.0,
            y_min: 0.0,
            y_max: 1.0,
        }
    }

    /// Construct a rectangular bounding window around `coords` (`n x 2`) expanded by `pad >= 0`
    /// on every side.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `coords` has wrong shape, non-finite entries, negative `pad`,
    /// or zero width/height after padding.
    pub fn from_points_padded(coords: MatRef<'_, f64>, pad: f64) -> SoResult<Self> {
        if coords.nrows() == 0 {
            return Err(SoError::InsufficientObservations {
                context: "RectWindow::from_points_padded".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if coords.ncols() != 2 {
            return Err(SoError::DimensionMismatch {
                context: "2D point coordinates columns".to_owned(),
                expected: 2,
                actual: coords.ncols(),
            });
        }
        validate_finite_mat("coords", coords)?;
        if !pad.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "pad".to_owned(),
                index: 0,
            });
        }
        if pad < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "RectWindow padding must be non-negative, got {pad}"
            )));
        }
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for i in 0..coords.nrows() {
            let x = coords[(i, 0)];
            let y = coords[(i, 1)];
            if x < x_min {
                x_min = x;
            }
            if x > x_max {
                x_max = x;
            }
            if y < y_min {
                y_min = y;
            }
            if y > y_max {
                y_max = y;
            }
        }
        Self::new(x_min - pad, x_max + pad, y_min - pad, y_max + pad)
    }

    /// Validate that all four bounds are finite and form a positive-area rectangle.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`].
    pub fn validate(&self) -> SoResult<()> {
        for (idx, &(name, v)) in [
            ("x_min", self.x_min),
            ("x_max", self.x_max),
            ("y_min", self.y_min),
            ("y_max", self.y_max),
        ]
        .iter()
        .enumerate()
        {
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("RectWindow::{name}"),
                    index: idx,
                });
            }
        }
        if self.x_max <= self.x_min {
            return Err(SoError::InvalidInput(format!(
                "RectWindow requires x_min < x_max, got [{}, {}]",
                self.x_min, self.x_max
            )));
        }
        if self.y_max <= self.y_min {
            return Err(SoError::InvalidInput(format!(
                "RectWindow requires y_min < y_max, got [{}, {}]",
                self.y_min, self.y_max
            )));
        }
        let area = self.area();
        if !area.is_finite() || area <= 0.0 {
            return Err(SoError::InvalidInput(
                "RectWindow area must be strictly positive and finite".to_owned(),
            ));
        }
        Ok(())
    }

    /// Horizontal width $\Delta x = x_{\max} - x_{\min}$.
    #[inline]
    #[must_use]
    pub fn width(&self) -> f64 {
        self.x_max - self.x_min
    }

    /// Vertical height $\Delta y = y_{\max} - y_{\min}$.
    #[inline]
    #[must_use]
    pub fn height(&self) -> f64 {
        self.y_max - self.y_min
    }

    /// Window area $A = \Delta x \, \Delta y$.
    #[inline]
    #[must_use]
    pub fn area(&self) -> f64 {
        self.width() * self.height()
    }

    /// Return `true` if `(x, y)` lies inside the closed window $W$.
    #[inline]
    #[must_use]
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x_min && x <= self.x_max && y >= self.y_min && y <= self.y_max
    }

    /// Shortest Euclidean distance from interior point `(x, y)` to the boundary $\partial W$.
    #[inline]
    #[must_use]
    pub fn border_distance(&self, x: f64, y: f64) -> f64 {
        let dl = x - self.x_min;
        let dr = self.x_max - x;
        let db = y - self.y_min;
        let dt = self.y_max - y;
        dl.min(dr).min(db.min(dt))
    }
}

/// Edge-correction method for 2D spatial point pattern summary functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeCorrection {
    /// Exact 4-quadrant Ripley isotropic arc-fraction correction (default, `spatstat` parity).
    #[default]
    Isotropic,
    /// Ohser–Stoyan translation correction $A / ((\Delta x - |x_i - x_j|)(\Delta y - |y_i - y_j|))$.
    Translation,
    /// Reduced-sample border correction restricting focus points to $b_i \ge r$.
    Border,
    /// Uncorrected raw pair counts ($w \equiv 1$).
    None,
}

/// Result of Ripley's $K(r)$ function estimation ([`ripley_k`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RipleyKResult {
    /// Evaluation radii $0 \le r_1 < \dots < r_G$.
    pub radii: Vec<f64>,
    /// Estimated $\hat{K}(r_g)$ at each radius.
    pub k_hat: Vec<f64>,
    /// Theoretical CSR value $K_{\mathrm{CSR}}(r_g) = \pi r_g^2$.
    pub k_theo: Vec<f64>,
    /// Edge-correction method used.
    pub correction: EdgeCorrection,
    /// Empirical point intensity $\hat{\lambda} = n / A$.
    pub intensity: f64,
    /// Number of observed points $n$.
    pub n_points: usize,
    /// Observation window $W$.
    pub window: RectWindow,
}

/// Result of Besag's variance-stabilized $L(r)$ function estimation ([`ripley_l`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RipleyLResult {
    /// Evaluation radii $0 \le r_1 < \dots < r_G$.
    pub radii: Vec<f64>,
    /// Besag $\hat{L}(r_g) = \sqrt{\max(\hat{K}(r_g), 0) / \pi}$.
    pub l_hat: Vec<f64>,
    /// Centered Besag $\hat{L}_c(r_g) = \hat{L}(r_g) - r_g$ (zero under CSR).
    pub l_centered: Vec<f64>,
    /// Underlying $\hat{K}(r_g)$ curve.
    pub k_hat: Vec<f64>,
    /// Edge-correction method used.
    pub correction: EdgeCorrection,
    /// Empirical point intensity $\hat{\lambda} = n / A$.
    pub intensity: f64,
    /// Number of observed points $n$.
    pub n_points: usize,
    /// Observation window $W$.
    pub window: RectWindow,
}

/// Result of Epanechnikov kernel pair-correlation function $g(r)$ estimation ([`pair_correlation_g`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairCorrelationResult {
    /// Evaluation radii $0 \le r_1 < \dots < r_G$.
    pub radii: Vec<f64>,
    /// Estimated pair-correlation $\hat{g}(r_g)$ (`1.0` under CSR).
    pub g_hat: Vec<f64>,
    /// Theoretical CSR value $g_{\mathrm{CSR}}(r_g) = 1.0$.
    pub g_theo: Vec<f64>,
    /// Epanechnikov kernel half-width $h > 0$.
    pub bandwidth: f64,
    /// Edge-correction method used.
    pub correction: EdgeCorrection,
    /// Empirical point intensity $\hat{\lambda} = n / A$.
    pub intensity: f64,
    /// Number of observed points $n$.
    pub n_points: usize,
    /// Observation window $W$.
    pub window: RectWindow,
}

/// Summary functional evaluated inside [`csr_envelope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CsrEnvelopeSummary {
    /// Ripley's $K(r)$ (theoretical CSR mean $\pi r^2$).
    RipleyK,
    /// Besag's $L(r)$ (theoretical CSR mean $r$).
    RipleyL,
    /// Centered Besag's $L(r) - r$ (theoretical CSR mean `0.0`, default).
    #[default]
    CenteredL,
    /// Pair-correlation function $g(r)$ (theoretical CSR mean `1.0`).
    PairCorrelationG,
}

/// Null CSR point-generation process inside [`csr_envelope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CsrProcessKind {
    /// Binomial point process conditioning on exact observed count $n$ (default).
    #[default]
    BinomialFixedN,
    /// Homogeneous Poisson point process with $N_{\mathrm{sim}} \sim \mathrm{Poisson}(n)$.
    Poisson,
}

/// Configuration for [`csr_envelope`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CsrEnvelopeConfig {
    /// Number of Monte Carlo CSR simulations $M \ge 19$ (default `99`).
    pub n_sim: usize,
    /// Extreme order-statistic rank $k_{\mathrm{rank}} \ge 1$ (`2 * rank <= n_sim`, default `1`).
    pub rank: usize,
    /// Summary functional to evaluate (default [`CsrEnvelopeSummary::CenteredL`]).
    pub summary: CsrEnvelopeSummary,
    /// Edge-correction method (default [`EdgeCorrection::Isotropic`]).
    pub correction: EdgeCorrection,
    /// Simulated CSR null process (default [`CsrProcessKind::BinomialFixedN`]).
    pub process: CsrProcessKind,
    /// Optional explicit kernel bandwidth when `summary == PairCorrelationG` (`None` = Stoyan rule).
    pub bandwidth: Option<f64>,
    /// Use exact theoretical CSR curve as reference mean instead of pooled Monte Carlo mean (default `false`).
    pub use_theoretical_mean: bool,
    /// Master deterministic RNG seed for [`SoRng::split_streams`] (default `42`).
    pub seed: u64,
}

impl Default for CsrEnvelopeConfig {
    fn default() -> Self {
        Self {
            n_sim: 99,
            rank: 1,
            summary: CsrEnvelopeSummary::CenteredL,
            correction: EdgeCorrection::Isotropic,
            process: CsrProcessKind::BinomialFixedN,
            bandwidth: None,
            use_theoretical_mean: false,
            seed: 42,
        }
    }
}

impl CsrEnvelopeConfig {
    /// Set the number of CSR Monte Carlo simulations ($M \ge 19$).
    #[must_use]
    pub const fn with_n_sim(mut self, n_sim: usize) -> Self {
        self.n_sim = n_sim;
        self
    }

    /// Set the envelope rank $k_{\mathrm{rank}} \ge 1$.
    #[must_use]
    pub const fn with_rank(mut self, rank: usize) -> Self {
        self.rank = rank;
        self
    }

    /// Set the summary functional evaluated across simulations.
    #[must_use]
    pub const fn with_summary(mut self, summary: CsrEnvelopeSummary) -> Self {
        self.summary = summary;
        self
    }

    /// Set the edge-correction method.
    #[must_use]
    pub const fn with_correction(mut self, correction: EdgeCorrection) -> Self {
        self.correction = correction;
        self
    }

    /// Set the simulated CSR null process (`BinomialFixedN` or `Poisson`).
    #[must_use]
    pub const fn with_process(mut self, process: CsrProcessKind) -> Self {
        self.process = process;
        self
    }

    /// Set an explicit kernel bandwidth for [`CsrEnvelopeSummary::PairCorrelationG`].
    #[must_use]
    pub const fn with_bandwidth(mut self, bandwidth: Option<f64>) -> Self {
        self.bandwidth = bandwidth;
        self
    }

    /// Toggle theoretical CSR curve vs pooled Monte Carlo reference mean.
    #[must_use]
    pub const fn with_use_theoretical_mean(mut self, use_theoretical_mean: bool) -> Self {
        self.use_theoretical_mean = use_theoretical_mean;
        self
    }

    /// Set the deterministic master seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all envelope configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `n_sim`, `rank`, or `bandwidth`.
    pub fn validate(&self) -> SoResult<()> {
        if self.n_sim < 19 {
            return Err(SoError::InvalidInput(format!(
                "CsrEnvelopeConfig::n_sim must be at least 19, got {}",
                self.n_sim
            )));
        }
        if self.rank == 0 || 2 * self.rank > self.n_sim {
            return Err(SoError::InvalidInput(format!(
                "CsrEnvelopeConfig::rank must satisfy 1 <= rank <= n_sim / 2, got rank={} for n_sim={}",
                self.rank, self.n_sim
            )));
        }
        if let Some(h) = self.bandwidth {
            validate_positive("CsrEnvelopeConfig::bandwidth", h)?;
        }
        Ok(())
    }
}

/// Output of [`csr_envelope`]: pointwise & simultaneous global CSR envelopes plus exact
/// Monte Carlo MAD and DCLF goodness-of-fit tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsrEnvelopeResult {
    /// Evaluation radii $r_1 < \dots < r_G$.
    pub radii: Vec<f64>,
    /// Observed summary curve $S^{(0)}(r_g)$.
    pub observed: Vec<f64>,
    /// Theoretical CSR summary curve $S_{\mathrm{CSR}}(r_g)$.
    pub theoretical: Vec<f64>,
    /// Reference mean curve $\bar{S}(r_g)$ used for global envelopes and MAD/DCLF statistics.
    pub sim_mean: Vec<f64>,
    /// Pointwise lower envelope ($k_{\mathrm{rank}}$-th smallest simulated value at each $r_g$).
    pub pointwise_lower: Vec<f64>,
    /// Pointwise upper envelope ($k_{\mathrm{rank}}$-th largest simulated value at each $r_g$).
    pub pointwise_upper: Vec<f64>,
    /// Simultaneous global lower envelope $\bar{S}(r_g) - d_{\mathrm{crit}}$.
    pub global_lower: Vec<f64>,
    /// Simultaneous global upper envelope $\bar{S}(r_g) + d_{\mathrm{crit}}$.
    pub global_upper: Vec<f64>,
    /// Maximum Absolute Deviation (MAD) Monte Carlo test.
    pub mad_test: HypothesisTest,
    /// Diggle–Cressie–Loosmore–Ford (DCLF) integrated squared deviation Monte Carlo test.
    pub dclf_test: HypothesisTest,
    /// Number of Monte Carlo CSR simulations executed.
    pub n_sim: usize,
    /// Order-statistic rank $k_{\mathrm{rank}}$.
    pub rank: usize,
    /// Summary functional evaluated.
    pub summary: CsrEnvelopeSummary,
}

/// Compact internal point representation sorted by `x` for sweep-line pair pruning.
#[derive(Debug, Clone, Copy)]
struct Point2d {
    x: f64,
    y: f64,
    border: f64,
}

fn validate_and_sort_points(
    coords: MatRef<'_, f64>,
    window: &RectWindow,
) -> SoResult<Vec<Point2d>> {
    window.validate()?;
    let n = coords.nrows();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "2D spatial point pattern".to_owned(),
            required: 2,
            actual: n,
        });
    }
    if coords.ncols() != 2 {
        return Err(SoError::DimensionMismatch {
            context: "point coordinates columns".to_owned(),
            expected: 2,
            actual: coords.ncols(),
        });
    }
    validate_finite_mat("coords", coords)?;

    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let x = coords[(i, 0)];
        let y = coords[(i, 1)];
        if !window.contains(x, y) {
            return Err(SoError::InvalidInput(format!(
                "point index {i} ({x}, {y}) lies outside RectWindow [{}, {}] x [{}, {}]",
                window.x_min, window.x_max, window.y_min, window.y_max
            )));
        }
        pts.push(Point2d {
            x,
            y,
            border: window.border_distance(x, y),
        });
    }
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    Ok(pts)
}

fn validate_radii(radii: &[f64]) -> SoResult<()> {
    if radii.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "radii".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    validate_finite_slice("radii", radii)?;
    for (g, &r) in radii.iter().enumerate() {
        if r < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "radii[{g}] must be non-negative, got {r}"
            )));
        }
        if g > 0 && r <= radii[g - 1] {
            return Err(SoError::InvalidInput(format!(
                "radii must be strictly increasing, found radii[{}]={} <= radii[{}]={}",
                g,
                r,
                g - 1,
                radii[g - 1]
            )));
        }
    }
    Ok(())
}

/// Exact 4-quadrant Ripley isotropic arc fraction inside `window` for a circle of radius `d`
/// centered at `(x, y)`.
#[inline]
fn ripley_isotropic_weight(x: f64, y: f64, d: f64, window: &RectWindow) -> f64 {
    let dl = x - window.x_min;
    let dr = window.x_max - x;
    let db = y - window.y_min;
    let dt = window.y_max - y;

    let quads = [(dr, dt), (dl, dt), (dl, db), (dr, db)];
    let mut arc = 0.0_f64;
    for (a, b) in quads {
        let phi_min = if d <= a {
            0.0
        } else {
            (a / d).clamp(0.0, 1.0).acos()
        };
        let phi_max = if d <= b {
            FRAC_PI_2
        } else {
            (b / d).clamp(0.0, 1.0).asin()
        };
        let delta = phi_max - phi_min;
        if delta > 0.0 {
            arc += delta;
        }
    }
    let p_iso = arc / TAU;
    if p_iso > 0.0 {
        (1.0 / p_iso).min(MAX_EDGE_WEIGHT)
    } else {
        0.0
    }
}

/// Combined unordered-pair edge weight $w(u_i, u_j) + w(u_j, u_i)$ for `Isotropic`,
/// `Translation`, or `None`.
#[inline]
fn pair_edge_weight_sum(
    pi: Point2d,
    pj: Point2d,
    d: f64,
    dx: f64,
    dy_abs: f64,
    window: &RectWindow,
    correction: EdgeCorrection,
) -> f64 {
    match correction {
        EdgeCorrection::Isotropic => {
            ripley_isotropic_weight(pi.x, pi.y, d, window)
                + ripley_isotropic_weight(pj.x, pj.y, d, window)
        }
        EdgeCorrection::Translation => {
            let rx = window.width() - dx;
            let ry = window.height() - dy_abs;
            if rx > 0.0 && ry > 0.0 {
                let w = (window.area() / (rx * ry)).min(MAX_EDGE_WEIGHT);
                2.0 * w
            } else {
                0.0
            }
        }
        EdgeCorrection::None => 2.0,
        EdgeCorrection::Border => 0.0,
    }
}

/// Core sweep-line Ripley $K(r)$ computation over pre-sorted points `pts`.
fn compute_ripley_k_sorted(
    pts: &[Point2d],
    window: &RectWindow,
    radii: &[f64],
    correction: EdgeCorrection,
) -> Vec<f64> {
    let n = pts.len();
    let g_len = radii.len();
    if n < 2 {
        return vec![0.0; g_len];
    }
    let area = window.area();
    let r_max = radii[g_len - 1];

    if correction == EdgeCorrection::Border {
        // Count eroded focus points n(r_g) = #{i : b_i >= r_g} in O(n log n + G log n).
        let mut borders: Vec<f64> = pts.iter().map(|p| p.border).collect();
        borders.sort_by(f64::total_cmp);
        let n_focus: Vec<usize> = radii
            .iter()
            .map(|&rg| n - borders.partition_point(|&b| b < rg))
            .collect();

        // For each ordered pair (i, j) with 0 < d_ij <= r_max:
        // pair contributes +1 to every radius g satisfying d_ij <= radii[g] <= b_i.
        let mut diff = vec![0.0_f64; g_len + 1];
        for i in 0..n {
            let pi = pts[i];
            for &pj in &pts[(i + 1)..n] {
                let dx = pj.x - pi.x;
                if dx > r_max {
                    break;
                }
                let dy = (pj.y - pi.y).abs();
                if dy > r_max {
                    continue;
                }
                let d = dx.hypot(dy);
                if d <= 0.0 || d > r_max {
                    continue;
                }
                let g_lo = radii.partition_point(|&r| r < d);
                if g_lo >= g_len {
                    continue;
                }
                // Contribution with i as focus: radii[g] in [d, pi.border].
                let g_hi_i = radii.partition_point(|&r| r <= pi.border);
                if g_hi_i > g_lo {
                    diff[g_lo] += 1.0;
                    diff[g_hi_i] -= 1.0;
                }
                // Contribution with j as focus: radii[g] in [d, pj.border].
                let g_hi_j = radii.partition_point(|&r| r <= pj.border);
                if g_hi_j > g_lo {
                    diff[g_lo] += 1.0;
                    diff[g_hi_j] -= 1.0;
                }
            }
        }

        let nf = n as f64;
        let mut k_hat = vec![0.0_f64; g_len];
        let mut acc = NeumaierSum::new();
        for g in 0..g_len {
            acc.add(diff[g]);
            let count = acc.sum().max(0.0);
            if n_focus[g] > 0 {
                k_hat[g] = area * count / (nf * (n_focus[g] as f64));
            } else if radii[g] == 0.0 {
                k_hat[g] = 0.0;
            } else {
                k_hat[g] = f64::NAN;
            }
        }
        return k_hat;
    }

    // Isotropic, Translation, or None: bucket pair weights into first radius >= d and prefix-sum.
    let mut bucket = vec![NeumaierSum::new(); g_len];
    for i in 0..n {
        let pi = pts[i];
        for &pj in &pts[(i + 1)..n] {
            let dx = pj.x - pi.x;
            if dx > r_max {
                break;
            }
            let dy = (pj.y - pi.y).abs();
            if dy > r_max {
                continue;
            }
            let d = dx.hypot(dy);
            if d <= 0.0 || d > r_max {
                continue;
            }
            let g_lo = radii.partition_point(|&r| r < d);
            if g_lo >= g_len {
                continue;
            }
            let w_sum = pair_edge_weight_sum(pi, pj, d, dx, dy, window, correction);
            bucket[g_lo].add(w_sum);
        }
    }

    let scale = area / ((n as f64) * ((n - 1) as f64));
    let mut k_hat = vec![0.0_f64; g_len];
    let mut cum = NeumaierSum::new();
    for g in 0..g_len {
        cum.add(bucket[g].sum());
        k_hat[g] = scale * cum.sum();
    }
    k_hat
}

/// Origin reflection-mass factor $c_{\mathrm{refl}}(r, h) = \frac{1}{2} + \frac{3}{4}(r/h) - \frac{1}{4}(r/h)^3$
/// for $0 \le r < h$, and `1.0` for $r \ge h$.
#[inline]
fn epanechnikov_reflection_mass(r: f64, h: f64) -> f64 {
    if r >= h {
        1.0
    } else {
        let u = (r / h).max(0.0);
        0.5 + 0.75 * u - 0.25 * u * u * u
    }
}

/// Core sweep-line Epanechnikov pair-correlation function $g(r)$ with `divisor = "d"`
/// (putting $d_{ij}$ inside the sum so $\mathbb{E}\[\hat{g}(r)\] \equiv 1$ under CSR for all $r > 0$).
fn compute_pcf_sorted(
    pts: &[Point2d],
    window: &RectWindow,
    radii: &[f64],
    correction: EdgeCorrection,
    h: f64,
) -> Vec<f64> {
    let n = pts.len();
    let g_len = radii.len();
    if n < 2 {
        return vec![0.0; g_len];
    }
    let area = window.area();
    let max_dist = radii[g_len - 1] + h;
    let kernel_pref = 0.75 / h;
    let inv_h = 1.0 / h;

    if correction == EdgeCorrection::Border {
        let mut borders: Vec<f64> = pts.iter().map(|p| p.border).collect();
        borders.sort_by(f64::total_cmp);
        let n_focus: Vec<usize> = radii
            .iter()
            .map(|&rg| n - borders.partition_point(|&b| b < rg))
            .collect();

        let mut sums = vec![NeumaierSum::new(); g_len];
        for i in 0..n {
            let pi = pts[i];
            for &pj in &pts[(i + 1)..n] {
                let dx = pj.x - pi.x;
                if dx > max_dist {
                    break;
                }
                let dy = (pj.y - pi.y).abs();
                if dy > max_dist {
                    continue;
                }
                let d = dx.hypot(dy);
                if d <= 0.0 || d > max_dist {
                    continue;
                }
                let inv_d = 1.0 / d;
                let g_lo = radii.partition_point(|&r| r < d - h);
                let g_hi = radii.partition_point(|&r| r <= d + h);
                for g in g_lo..g_hi {
                    let rg = radii[g];
                    let u = (rg - d) * inv_h;
                    let k_val = kernel_pref * (1.0 - u * u);
                    if k_val <= 0.0 {
                        continue;
                    }
                    let contrib = k_val * inv_d;
                    if pi.border >= rg {
                        sums[g].add(contrib);
                    }
                    if pj.border >= rg {
                        sums[g].add(contrib);
                    }
                }
            }
        }

        let nf = n as f64;
        let mut g_hat = vec![0.0_f64; g_len];
        for g in 0..g_len {
            if n_focus[g] > 0 {
                let c_refl = epanechnikov_reflection_mass(radii[g], h);
                g_hat[g] = area * sums[g].sum() / (TAU * nf * (n_focus[g] as f64) * c_refl);
            } else {
                g_hat[g] = f64::NAN;
            }
        }
        return g_hat;
    }

    // Isotropic, Translation, or None with `divisor = "d"`:
    // g_hat(r_g) = A / (2 pi n (n - 1) c_refl(r_g, h)) * sum_{i<j} (k_h(r_g - d_ij) / d_ij) * (w_ij + w_ji).
    let mut sums = vec![NeumaierSum::new(); g_len];
    for i in 0..n {
        let pi = pts[i];
        for &pj in &pts[(i + 1)..n] {
            let dx = pj.x - pi.x;
            if dx > max_dist {
                break;
            }
            let dy = (pj.y - pi.y).abs();
            if dy > max_dist {
                continue;
            }
            let d = dx.hypot(dy);
            if d <= 0.0 || d > max_dist {
                continue;
            }
            let g_lo = radii.partition_point(|&r| r < d - h);
            let g_hi = radii.partition_point(|&r| r <= d + h);
            if g_lo >= g_hi {
                continue;
            }
            let w_sum = pair_edge_weight_sum(pi, pj, d, dx, dy, window, correction);
            if w_sum == 0.0 {
                continue;
            }
            let w_over_d = w_sum / d;
            for g in g_lo..g_hi {
                let u = (radii[g] - d) * inv_h;
                let k_val = kernel_pref * (1.0 - u * u);
                if k_val > 0.0 {
                    sums[g].add(k_val * w_over_d);
                }
            }
        }
    }

    let base_denom = TAU * (n as f64) * ((n - 1) as f64);
    let mut g_hat = vec![0.0_f64; g_len];
    for g in 0..g_len {
        let c_refl = epanechnikov_reflection_mass(radii[g], h);
        g_hat[g] = area * sums[g].sum() / (base_denom * c_refl);
    }
    g_hat
}

/// Estimate Ripley's $K(r)$ function for a 2D spatial point pattern `coords` (`n x 2`)
/// observed inside `window` at strictly increasing radii `radii`.
///
/// # Errors
///
/// Returns [`SoError`] if `coords` has fewer than 2 points or wrong column count, contains
/// non-finite values or points outside `window`, or `radii` is invalid.
pub fn ripley_k(
    coords: MatRef<'_, f64>,
    window: &RectWindow,
    radii: &[f64],
    correction: EdgeCorrection,
) -> SoResult<RipleyKResult> {
    validate_radii(radii)?;
    let pts = validate_and_sort_points(coords, window)?;
    let n_points = pts.len();
    let k_hat = compute_ripley_k_sorted(&pts, window, radii, correction);
    let k_theo: Vec<f64> = radii.iter().map(|&r| PI * r * r).collect();
    let intensity = (n_points as f64) / window.area();

    Ok(RipleyKResult {
        radii: radii.to_vec(),
        k_hat,
        k_theo,
        correction,
        intensity,
        n_points,
        window: *window,
    })
}

/// Estimate Besag's variance-stabilized $L(r) = \sqrt{\max(K(r), 0) / \pi}$ and centered
/// $L_c(r) = L(r) - r$ for a 2D spatial point pattern `coords` (`n x 2`).
///
/// # Errors
///
/// Returns [`SoError`] under the same conditions as [`ripley_k`].
pub fn ripley_l(
    coords: MatRef<'_, f64>,
    window: &RectWindow,
    radii: &[f64],
    correction: EdgeCorrection,
) -> SoResult<RipleyLResult> {
    let k_res = ripley_k(coords, window, radii, correction)?;
    let l_hat: Vec<f64> = k_res
        .k_hat
        .iter()
        .map(|&k| {
            if k.is_nan() {
                f64::NAN
            } else {
                (k.max(0.0) / PI).sqrt()
            }
        })
        .collect();
    let l_centered: Vec<f64> = l_hat
        .iter()
        .zip(radii.iter())
        .map(|(&l, &r)| l - r)
        .collect();

    Ok(RipleyLResult {
        radii: k_res.radii,
        l_hat,
        l_centered,
        k_hat: k_res.k_hat,
        correction: k_res.correction,
        intensity: k_res.intensity,
        n_points: k_res.n_points,
        window: k_res.window,
    })
}

/// Estimate the Epanechnikov kernel pair-correlation function $g(r)$ (`spatstat::pcf.ppp`
/// `divisor = "d"` parity) with exact origin reflection-mass correction so
/// $\mathbb{E}\[\hat{g}(r)\] \equiv 1$ under CSR for all $r > 0$.
///
/// When `bandwidth` is `None`, uses Stoyan's default rule $h = 0.15 / \sqrt{\hat{\lambda}}$.
///
/// # Errors
///
/// Returns [`SoError`] on invalid coordinates, window, radii, or non-positive bandwidth.
pub fn pair_correlation_g(
    coords: MatRef<'_, f64>,
    window: &RectWindow,
    radii: &[f64],
    correction: EdgeCorrection,
    bandwidth: Option<f64>,
) -> SoResult<PairCorrelationResult> {
    validate_radii(radii)?;
    let pts = validate_and_sort_points(coords, window)?;
    let n_points = pts.len();
    let intensity = (n_points as f64) / window.area();
    let h = match bandwidth {
        Some(val) => {
            validate_positive("bandwidth", val)?;
            val
        }
        None => DEFAULT_STOYAN_C / intensity.sqrt(),
    };

    let g_hat = compute_pcf_sorted(&pts, window, radii, correction, h);
    let g_theo = vec![1.0_f64; radii.len()];

    Ok(PairCorrelationResult {
        radii: radii.to_vec(),
        g_hat,
        g_theo,
        bandwidth: h,
        correction,
        intensity,
        n_points,
        window: *window,
    })
}

fn eval_summary_sorted(
    pts: &[Point2d],
    window: &RectWindow,
    radii: &[f64],
    summary: CsrEnvelopeSummary,
    correction: EdgeCorrection,
    bandwidth: f64,
) -> Vec<f64> {
    match summary {
        CsrEnvelopeSummary::RipleyK => compute_ripley_k_sorted(pts, window, radii, correction),
        CsrEnvelopeSummary::RipleyL => compute_ripley_k_sorted(pts, window, radii, correction)
            .into_iter()
            .map(|k| {
                if k.is_nan() {
                    f64::NAN
                } else {
                    (k.max(0.0) / PI).sqrt()
                }
            })
            .collect(),
        CsrEnvelopeSummary::CenteredL => compute_ripley_k_sorted(pts, window, radii, correction)
            .into_iter()
            .zip(radii.iter())
            .map(|(k, &r)| {
                if k.is_nan() {
                    f64::NAN
                } else {
                    (k.max(0.0) / PI).sqrt() - r
                }
            })
            .collect(),
        CsrEnvelopeSummary::PairCorrelationG => {
            compute_pcf_sorted(pts, window, radii, correction, bandwidth)
        }
    }
}

fn theoretical_csr_curve(radii: &[f64], summary: CsrEnvelopeSummary) -> Vec<f64> {
    match summary {
        CsrEnvelopeSummary::RipleyK => radii.iter().map(|&r| PI * r * r).collect(),
        CsrEnvelopeSummary::RipleyL => radii.to_vec(),
        CsrEnvelopeSummary::CenteredL => vec![0.0_f64; radii.len()],
        CsrEnvelopeSummary::PairCorrelationG => vec![1.0_f64; radii.len()],
    }
}

fn sample_csr_points(
    n_obs: usize,
    window: &RectWindow,
    process: CsrProcessKind,
    rng: &mut SoRng,
) -> Vec<Point2d> {
    let count = match process {
        CsrProcessKind::BinomialFixedN => n_obs,
        CsrProcessKind::Poisson => sample_poisson(n_obs as f64, rng) as usize,
    };
    let wx = window.width();
    let wy = window.height();
    let mut pts = Vec::with_capacity(count);
    for _ in 0..count {
        let x = window.x_min + rng.next_f64() * wx;
        let y = window.y_min + rng.next_f64() * wy;
        pts.push(Point2d {
            x,
            y,
            border: window.border_distance(x, y),
        });
    }
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    pts
}

fn sample_poisson(lambda: f64, rng: &mut SoRng) -> u64 {
    if !lambda.is_finite() || lambda <= 0.0 {
        return 0;
    }
    if lambda < 30.0 {
        let limit = (-lambda).exp();
        let mut prod = 1.0_f64;
        let mut k = 0u64;
        loop {
            k += 1;
            prod *= rng.next_f64_open01();
            if prod <= limit {
                return k - 1;
            }
        }
    }
    // PTRS rejection algorithm (Hörmann 1993).
    let slam = lambda.sqrt();
    let log_lam = lambda.ln();
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = rng.next_f64() - 0.5;
        let v = rng.next_f64_open01();
        let us = 0.5 - u.abs();
        let kf = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
        if kf < 0.0 {
            continue;
        }
        let k = kf as u64;
        if us >= 0.07 && v <= vr {
            return k;
        }
        if kf < 10.0 && u.abs() > 0.458 {
            continue;
        }
        let lhs = (v * inv_alpha / (a / (us * us) + b)).ln();
        let rhs = -lambda + kf * log_lam - lgamma(kf + 1.0);
        if lhs <= rhs {
            return k;
        }
    }
}

/// Compute deterministic Rayon-parallel Complete Spatial Randomness (CSR) pointwise and
/// simultaneous global simulation envelopes together with exact Monte Carlo MAD and DCLF
/// goodness-of-fit tests.
///
/// # Errors
///
/// Returns [`SoError`] on invalid coordinates, window, radii, or envelope configuration.
pub fn csr_envelope(
    coords: MatRef<'_, f64>,
    window: &RectWindow,
    radii: &[f64],
    config: &CsrEnvelopeConfig,
) -> SoResult<CsrEnvelopeResult> {
    config.validate()?;
    validate_radii(radii)?;
    let obs_pts = validate_and_sort_points(coords, window)?;
    let n_obs = obs_pts.len();
    let g_len = radii.len();
    let intensity = (n_obs as f64) / window.area();
    let h = config
        .bandwidth
        .unwrap_or_else(|| DEFAULT_STOYAN_C / intensity.sqrt());

    let observed = eval_summary_sorted(
        &obs_pts,
        window,
        radii,
        config.summary,
        config.correction,
        h,
    );
    let theoretical = theoretical_csr_curve(radii, config.summary);

    let streams = SoRng::seed(config.seed).split_streams(config.n_sim);
    let sim_curves: Vec<Vec<f64>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let pts = sample_csr_points(n_obs, window, config.process, &mut rng);
            eval_summary_sorted(&pts, window, radii, config.summary, config.correction, h)
        })
        .collect();

    // Compute pointwise envelopes and reference mean curve S_bar(r_g).
    let mut pointwise_lower = vec![f64::NAN; g_len];
    let mut pointwise_upper = vec![f64::NAN; g_len];
    let mut sim_mean = vec![0.0_f64; g_len];
    let mut col_buf = Vec::with_capacity(config.n_sim);

    for g in 0..g_len {
        col_buf.clear();
        for curve in &sim_curves {
            let v = curve[g];
            if v.is_finite() {
                col_buf.push(v);
            }
        }
        if !col_buf.is_empty() {
            col_buf.sort_by(f64::total_cmp);
            let lo_idx = (config.rank - 1).min(col_buf.len() - 1);
            let hi_idx = col_buf.len().saturating_sub(config.rank);
            pointwise_lower[g] = col_buf[lo_idx];
            pointwise_upper[g] = col_buf[hi_idx];
        }

        if config.use_theoretical_mean {
            sim_mean[g] = theoretical[g];
        } else {
            let mut sum = NeumaierSum::new();
            let mut cnt = 0usize;
            if observed[g].is_finite() {
                sum.add(observed[g]);
                cnt += 1;
            }
            for &v in &col_buf {
                sum.add(v);
                cnt += 1;
            }
            sim_mean[g] = if cnt > 0 {
                sum.sum() / (cnt as f64)
            } else {
                theoretical[g]
            };
        }
    }

    // Evaluate MAD and DCLF discrepancy statistics for observed (m=0) and simulated (m=1..M).
    let mad_of = |curve: &[f64]| -> f64 {
        let mut max_dev = 0.0_f64;
        for g in 0..g_len {
            let s = curve[g];
            let mu = sim_mean[g];
            if s.is_finite() && mu.is_finite() {
                max_dev = max_dev.max((s - mu).abs());
            }
        }
        max_dev
    };

    let dclf_of = |curve: &[f64]| -> f64 {
        if g_len < 2 {
            let d = if curve[0].is_finite() && sim_mean[0].is_finite() {
                curve[0] - sim_mean[0]
            } else {
                0.0
            };
            return d * d;
        }
        let mut acc = NeumaierSum::new();
        for g in 0..(g_len - 1) {
            let s0 = curve[g];
            let s1 = curve[g + 1];
            let m0 = sim_mean[g];
            let m1 = sim_mean[g + 1];
            if s0.is_finite() && s1.is_finite() && m0.is_finite() && m1.is_finite() {
                let d0 = s0 - m0;
                let d1 = s1 - m1;
                acc.add(0.5 * (d0 * d0 + d1 * d1) * (radii[g + 1] - radii[g]));
            }
        }
        acc.sum()
    };

    let mad_obs = mad_of(&observed);
    let dclf_obs = dclf_of(&observed);

    let mut mad_sims = Vec::with_capacity(config.n_sim);
    let mut mad_ge = 0usize;
    let mut dclf_ge = 0usize;

    for curve in &sim_curves {
        let m_s = mad_of(curve);
        let d_s = dclf_of(curve);
        mad_sims.push(m_s);
        if m_s >= mad_obs {
            mad_ge += 1;
        }
        if d_s >= dclf_obs {
            dclf_ge += 1;
        }
    }

    mad_sims.sort_by(f64::total_cmp);
    let crit_idx = config.n_sim.saturating_sub(config.rank);
    let d_crit = mad_sims[crit_idx];

    let global_lower: Vec<f64> = sim_mean.iter().map(|&m| m - d_crit).collect();
    let global_upper: Vec<f64> = sim_mean.iter().map(|&m| m + d_crit).collect();

    let denom = (config.n_sim + 1) as f64;
    let p_mad = ((1 + mad_ge) as f64) / denom;
    let p_dclf = ((1 + dclf_ge) as f64) / denom;

    let mad_test = HypothesisTest {
        test_name: "CSR Monte Carlo MAD envelope test".to_owned(),
        statistic: mad_obs,
        p_value: p_mad,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(mad_obs),
        null_value: Some(0.0),
        conf_int: None,
    };
    let dclf_test = HypothesisTest {
        test_name: "CSR Monte Carlo DCLF envelope test".to_owned(),
        statistic: dclf_obs,
        p_value: p_dclf,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(dclf_obs),
        null_value: Some(0.0),
        conf_int: None,
    };

    Ok(CsrEnvelopeResult {
        radii: radii.to_vec(),
        observed,
        theoretical,
        sim_mean,
        pointwise_lower,
        pointwise_upper,
        global_lower,
        global_upper,
        mad_test,
        dclf_test,
        n_sim: config.n_sim,
        rank: config.rank,
        summary: config.summary,
    })
}
