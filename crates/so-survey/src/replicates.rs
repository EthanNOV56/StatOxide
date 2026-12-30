//! Replicate-weight survey designs (`ReplicateDesign`, `ReplicateMethod`) supporting
//! Balanced Repeated Replication (`Brr`), Fay's modification (`Fay { rho }`), Delete-1
//! Jackknife (`Jk1`, `Jkn`), deterministic counter-keyed Rao–Wu–Yue rescaled bootstrap
//! (`RaoWuBootstrap`), and custom replicate weight matrices.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, SummaryTable, validate_finite_slice};
use so_linalg::{Mat, MatRef, symmetrize, validate_finite_mat};
use so_reg::GlmModel;

use crate::design::{CERTAINTY_FPC_TOL, LonelyPsuPolicy, SurveyDesign};
use crate::estimators::SurveyGlmConfig;
use crate::serde_util::{
    SummaryInput, build_summary, inference_from_vcov, resolve_names, serde_mat,
};

/// Frozen 64-bit domain separation tag for deterministic counter-keyed Rao–Wu–Yue bootstrap.
const TAG_SURVEY_RAO_WU: u64 = 0x534F_5356_5257_0001;

/// Replicate-weight construction method for [`ReplicateDesign::from_design`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum ReplicateMethod {
    /// Balanced Repeated Replication (2 PSUs per non-certainty stratum, $\rho = 0$).
    Brr,
    /// Fay's modified BRR with perturbation factor $\rho \in [0, 1)$.
    Fay {
        /// Perturbation factor $0 \le \rho < 1$ (`0.0` reduces to standard BRR).
        rho: f64,
    },
    /// Unstratified delete-1 PSU jackknife (`H == 1`, $R = n_{\text{PSU}}$).
    Jk1,
    /// Stratified delete-1 PSU jackknife.
    Jkn,
    /// Rao–Wu–Yue (1992) rescaled $(n_h - 1)$ bootstrap with counter-keyed [`SoRng`].
    RaoWuBootstrap {
        /// Number of bootstrap replicates $R \ge 2$.
        n_replicates: usize,
        /// Deterministic 64-bit seed (`1T == NT` bit-identical).
        seed: u64,
    },
    /// Caller-supplied replicate weights constructed via [`ReplicateDesign::from_weights`].
    Custom,
}

/// Replicate-weight survey design (`N` root observations $\times$ `R` replicate columns).
#[derive(Debug, Clone)]
pub struct ReplicateDesign {
    n_obs: usize,
    weights: Vec<f64>,
    rep_weights: Mat<f64>,
    domain_mask: Vec<bool>,
    scale: f64,
    rscales: Vec<f64>,
    mse: bool,
    df: Option<usize>,
    method: ReplicateMethod,
}

/// Result of replicate-weight variance estimation (`svrVar` formula).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicateEstimate {
    /// Coordinate display names (length $k$).
    pub names: Vec<String>,
    /// Full-sample point estimates $\hat{\theta} \in \mathbb{R}^k$.
    pub estimates: Vec<f64>,
    /// Matrix of replicate estimates ($R \times k$, row $r$ = $\hat{\theta}_r$).
    #[serde(with = "serde_mat")]
    pub replicates: Mat<f64>,
    /// Replicate variance-covariance matrix $\widehat{V}_{\text{rep}} \in \mathbb{R}^{k \times k}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors $\sqrt{\widehat{V}_{jj}}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ (or $z$) statistics.
    pub t_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Two-sided $(1 - \alpha)$ confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Degrees of freedom (`None` uses asymptotic normal).
    pub df: Option<usize>,
    /// Whether variance was centered on $\hat{\theta}$ (`true`) or $\bar{\theta}^*$ (`false`).
    pub mse: bool,
    /// Global replicate scale factor.
    pub scale: f64,
    /// Per-replicate scale factors (length $R$).
    pub rscales: Vec<f64>,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
}

impl ReplicateEstimate {
    /// Format this replicate estimate result as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let df_str = self.df.map_or_else(|| "Inf".to_owned(), |d| d.to_string());
        build_summary(
            "Survey Replicate Estimate",
            vec![
                ("Replicates".to_owned(), self.replicates.nrows().to_string()),
                ("Design df".to_owned(), df_str),
                ("MSE centering".to_owned(), self.mse.to_string()),
            ],
            &SummaryInput {
                names: &self.names,
                estimates: &self.estimates,
                std_errors: &self.std_errors,
                statistics: &self.t_values,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            Vec::new(),
        )
    }
}

/// Deterministic primality test for small/moderate positive integers.
fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut d = 5usize;
    while d * d <= n {
        if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
            return false;
        }
        d += 6;
    }
    true
}

/// Modular exponentiation `(base^exp) % modulus`.
fn pow_mod(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut res = 1_u64;
    base %= modulus;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((u128::from(res) * u128::from(base)) % u128::from(modulus)) as u64;
        }
        base = ((u128::from(base) * u128::from(base)) % u128::from(modulus)) as u64;
        exp >>= 1;
    }
    res
}

/// Legendre symbol `(a | q)` in `{-1, 0, +1}` for odd prime `q`.
fn legendre(a: usize, q: usize) -> i8 {
    let r = a % q;
    if r == 0 {
        return 0;
    }
    let p = pow_mod(r as u64, ((q - 1) / 2) as u64, q as u64);
    if p == 1 { 1 } else { -1 }
}

/// Sylvester Kronecker doubling: $H_{2k} = \begin{pmatrix} H_k & H_k \\ H_k & -H_k \end{pmatrix}$.
fn sylvester_double(h: &[Vec<i8>]) -> Vec<Vec<i8>> {
    let k = h.len();
    let mut out = vec![vec![0_i8; 2 * k]; 2 * k];
    for r in 0..k {
        for c in 0..k {
            let v = h[r][c];
            out[r][c] = v;
            out[r][c + k] = v;
            out[r + k][c] = v;
            out[r + k][c + k] = -v;
        }
    }
    out
}

/// Paley Type I normalized Hadamard matrix of order `q + 1` for odd prime $q \equiv 3 \pmod 4$.
fn paley_type1(q: usize) -> Vec<Vec<i8>> {
    let r = q + 1;
    let mut h = vec![vec![1_i8; r]; r];
    // Row 0 is all +1; col 0 for rows 1..=q is -1.
    for a in 0..q {
        h[a + 1][0] = -1;
        for b in 0..q {
            let diff = (b + q - a) % q;
            let q_ab = legendre(diff, q);
            h[a + 1][b + 1] = q_ab + if a == b { 1 } else { 0 };
        }
    }
    h
}

/// Paley Type II normalized Hadamard matrix of order `2(q + 1)` for odd prime $q \equiv 1 \pmod 4$.
fn paley_type2(q: usize) -> Vec<Vec<i8>> {
    let m = q + 1;
    let r = 2 * m;
    // Build Jacobsthal-bordered symmetric matrix S of order m = q + 1.
    let mut s = vec![vec![0_i8; m]; m];
    for j in 1..m {
        s[0][j] = 1;
        s[j][0] = 1;
    }
    for a in 0..q {
        for b in 0..q {
            let diff = (b + q - a) % q;
            s[a + 1][b + 1] = legendre(diff, q);
        }
    }
    // Expand H_tilde = S (x) [[1, 1], [1, -1]] + I_m (x) [[1, -1], [-1, -1]].
    let mut h = vec![vec![0_i8; r]; r];
    for a in 0..m {
        for b in 0..m {
            let sab = s[a][b];
            let iab = if a == b { 1_i8 } else { 0_i8 };
            h[2 * a][2 * b] = sab + iab;
            h[2 * a][2 * b + 1] = sab - iab;
            h[2 * a + 1][2 * b] = sab - iab;
            h[2 * a + 1][2 * b + 1] = -sab - iab;
        }
    }
    // Normalize row 0 to all +1 by multiplying column c by h[0][c].
    for c in 0..r {
        if h[0][c] < 0 {
            for row in &mut h {
                row[c] = -row[c];
            }
        }
    }
    h
}

/// Build a normalized Hadamard matrix of minimal achievable order $R \ge \max(4, h_{\text{strata}} + 1)$
/// by scanning multiples of 4 and factoring $R = 2^d R_0$ ($R_0 \in \{1\}$, Paley I, or Paley II).
///
/// Guarantees row 0 is $\mathbf{1}_R^\top$ and rows $1..R$ satisfy $\sum_c H_{i,c} = 0$,
/// $H H^\top = R I_R$.
pub(crate) fn build_hadamard(h_strata: usize) -> SoResult<Vec<Vec<i8>>> {
    let min_r = (h_strata + 1).max(4);
    let start_r = min_r.div_ceil(4) * 4;
    let max_scan = start_r.saturating_add(4096);

    let mut r = start_r;
    while r <= max_scan {
        // Factor r = 2^d * cand for all feasible d >= 0.
        let mut d = 0usize;
        while r.is_multiple_of(1usize << d) {
            let cand = r >> d;
            let base = if cand == 1 {
                Some(vec![vec![1_i8]])
            } else if cand >= 4 && cand.is_multiple_of(4) {
                let q1 = cand - 1;
                if is_prime(q1) && q1 % 4 == 3 {
                    Some(paley_type1(q1))
                } else if cand % 8 == 4 {
                    let q2 = cand / 2 - 1;
                    if is_prime(q2) && q2 % 4 == 1 {
                        Some(paley_type2(q2))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(mut mat) = base {
                for _ in 0..d {
                    mat = sylvester_double(&mat);
                }
                return Ok(mat);
            }
            if d >= (usize::BITS as usize - 1) {
                break;
            }
            d += 1;
        }
        r += 4;
    }

    Err(SoError::UnsupportedOperation(format!(
        "no Hadamard matrix found for {h_strata} strata within scan limit"
    )))
}

impl ReplicateDesign {
    /// Construct a [`ReplicateDesign`] from a [`SurveyDesign`] using `method`
    /// (`Brr`, `Fay`, `Jk1`, `Jkn`, or `RaoWuBootstrap`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `method` is [`ReplicateMethod::Custom`] (use [`Self::from_weights`]),
    /// design constraints are violated (e.g. non-2-PSU strata for BRR/Fay, stratified design for JK1,
    /// lonely PSUs under [`LonelyPsuPolicy::Fail`]), or parameters (`rho`, `n_replicates`) are invalid.
    pub fn from_design(design: &SurveyDesign, method: ReplicateMethod) -> SoResult<Self> {
        let n = design.n_obs();
        let stage0 = &design.stages[0];
        let h_total = stage0.n_strata;
        let w = design.weights();
        let policy = design.lonely_psu();
        let df_val = design.degf();

        match method {
            ReplicateMethod::Custom => Err(SoError::InvalidInput(
                "use ReplicateDesign::from_weights for ReplicateMethod::Custom".to_owned(),
            )),
            ReplicateMethod::Brr | ReplicateMethod::Fay { .. } => {
                let rho = match method {
                    ReplicateMethod::Fay { rho } => {
                        if !rho.is_finite() {
                            return Err(SoError::NonFiniteInput {
                                name: "Fay::rho".to_owned(),
                                index: 0,
                            });
                        }
                        if !(0.0..1.0).contains(&rho) {
                            return Err(SoError::InvalidInput(format!(
                                "Fay rho must lie in [0, 1), got {rho}"
                            )));
                        }
                        rho
                    }
                    _ => 0.0,
                };

                // Map non-certainty strata -> dense BRR index 0..h_brr; require 2 PSUs per non-certainty stratum.
                let mut stratum_to_brr: Vec<Option<usize>> = vec![None; h_total];
                let mut h_brr = 0usize;
                for h in 0..h_total {
                    let f_h = stage0.fpc_fraction[h];
                    if 1.0 - f_h < CERTAINTY_FPC_TOL {
                        continue;
                    }
                    let n_h = stage0.stratum_psu_offsets[h + 1] - stage0.stratum_psu_offsets[h];
                    if n_h != 2 {
                        return Err(SoError::InvalidInput(format!(
                            "BRR/Fay requires exactly 2 PSUs in every non-certainty stratum; stratum {h} has {n_h} PSUs"
                        )));
                    }
                    stratum_to_brr[h] = Some(h_brr);
                    h_brr += 1;
                }
                if h_brr == 0 {
                    return Err(SoError::InvalidInput(
                        "BRR/Fay requires at least one non-certainty stratum with 2 PSUs"
                            .to_owned(),
                    ));
                }

                let had = build_hadamard(h_brr)?;
                let r_count = had.len();
                let one_minus_rho = 1.0 - rho;
                let rep_weights = Mat::from_fn(n, r_count, |i, r| {
                    let h = stage0.stratum_code[i];
                    let Some(m) = stratum_to_brr[h] else {
                        return w[i];
                    };
                    let local_psu = (stage0.psu_code[i] as usize) - stage0.stratum_psu_offsets[h];
                    let s_mr = f64::from(had[m + 1][r]);
                    if local_psu == 0 {
                        w[i] * (1.0 + s_mr * one_minus_rho)
                    } else {
                        w[i] * (1.0 - s_mr * one_minus_rho)
                    }
                });

                let scale = 1.0 / ((r_count as f64) * one_minus_rho * one_minus_rho);
                let rscales = vec![1.0_f64; r_count];
                Ok(Self {
                    n_obs: n,
                    weights: w.to_vec(),
                    rep_weights,
                    domain_mask: design.domain_mask().to_vec(),
                    scale,
                    rscales,
                    mse: true,
                    df: Some(df_val),
                    method,
                })
            }
            ReplicateMethod::Jk1 => {
                if h_total != 1 {
                    return Err(SoError::InvalidInput(format!(
                        "ReplicateMethod::Jk1 requires an unstratified design (1 stratum), got {h_total} strata; use ReplicateMethod::Jkn"
                    )));
                }
                let n_psu = stage0.n_clusters;
                if n_psu < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "ReplicateMethod::Jk1 requires at least 2 PSUs".to_owned(),
                        required: 2,
                        actual: n_psu,
                    });
                }
                let f = stage0.fpc_fraction[0];
                let mult = (n_psu as f64) / ((n_psu - 1) as f64);
                let rep_weights = Mat::from_fn(n, n_psu, |i, r| {
                    if (stage0.psu_code[i] as usize) == r {
                        0.0
                    } else {
                        w[i] * mult
                    }
                });
                let scale = ((n_psu - 1) as f64) / (n_psu as f64);
                let rscales = vec![(1.0 - f).max(0.0); n_psu];
                Ok(Self {
                    n_obs: n,
                    weights: w.to_vec(),
                    rep_weights,
                    domain_mask: design.domain_mask().to_vec(),
                    scale,
                    rscales,
                    mse: true,
                    df: Some(df_val),
                    method,
                })
            }
            ReplicateMethod::Jkn => {
                let mut n_lonely = 0usize;
                let mut total_non_cert_psus = 0usize;
                for h in 0..h_total {
                    let f_h = stage0.fpc_fraction[h];
                    if 1.0 - f_h < CERTAINTY_FPC_TOL {
                        continue;
                    }
                    let n_h = stage0.stratum_psu_offsets[h + 1] - stage0.stratum_psu_offsets[h];
                    total_non_cert_psus += n_h;
                    if n_h == 1 {
                        n_lonely += 1;
                    }
                }
                if n_lonely > 0 {
                    match policy {
                        LonelyPsuPolicy::Fail => {
                            return Err(SoError::InsufficientObservations {
                                context: "JKn encountered a lonely PSU stratum".to_owned(),
                                required: 2,
                                actual: 1,
                            });
                        }
                        LonelyPsuPolicy::Average => {
                            if h_total <= n_lonely {
                                return Err(SoError::InsufficientObservations {
                                    context: "JKn with LonelyPsuPolicy::Average requires at least one non-lonely stratum".to_owned(),
                                    required: 1,
                                    actual: 0,
                                });
                            }
                        }
                        LonelyPsuPolicy::Adjust => {
                            if total_non_cert_psus < 2 {
                                return Err(SoError::InsufficientObservations {
                                    context: "JKn with LonelyPsuPolicy::Adjust requires at least 2 total non-certainty PSUs".to_owned(),
                                    required: 2,
                                    actual: total_non_cert_psus,
                                });
                            }
                        }
                        LonelyPsuPolicy::Certainty => {}
                    }
                }

                // Plan replicate columns: (target_stratum, target_psu_global, is_adjust_lonely, rscale).
                let mut cols: Vec<(usize, usize, bool, f64)> = Vec::new();
                let avg_mult = if policy == LonelyPsuPolicy::Average && n_lonely > 0 {
                    (h_total as f64) / ((h_total - n_lonely) as f64)
                } else {
                    1.0
                };
                for h in 0..h_total {
                    let f_h = stage0.fpc_fraction[h];
                    if 1.0 - f_h < CERTAINTY_FPC_TOL {
                        continue;
                    }
                    let start = stage0.stratum_psu_offsets[h];
                    let end = stage0.stratum_psu_offsets[h + 1];
                    let n_h = end - start;
                    if n_h >= 2 {
                        let rsc = (1.0 - f_h) * ((n_h - 1) as f64) / (n_h as f64) * avg_mult;
                        for g in start..end {
                            cols.push((h, g, false, rsc));
                        }
                    } else if policy == LonelyPsuPolicy::Adjust {
                        let rsc = (1.0 - f_h) * ((total_non_cert_psus - 1) as f64)
                            / (total_non_cert_psus as f64);
                        cols.push((h, start, true, rsc));
                    }
                }

                if cols.is_empty() {
                    return Err(SoError::InvalidInput(
                        "JKn produced 0 replicate columns (all strata are certainty or dropped lonely strata)"
                            .to_owned(),
                    ));
                }

                let r_count = cols.len();
                let g_mult_adjust = (total_non_cert_psus as f64)
                    / ((total_non_cert_psus.saturating_sub(1).max(1)) as f64);
                let rep_weights = Mat::from_fn(n, r_count, |i, r| {
                    let (target_h, target_g, is_adjust, _) = cols[r];
                    let h_i = stage0.stratum_code[i];
                    let g_i = stage0.psu_code[i] as usize;
                    if is_adjust {
                        if g_i == target_g {
                            0.0
                        } else if 1.0 - stage0.fpc_fraction[h_i] < CERTAINTY_FPC_TOL {
                            w[i]
                        } else {
                            w[i] * g_mult_adjust
                        }
                    } else if h_i != target_h {
                        w[i]
                    } else if g_i == target_g {
                        0.0
                    } else {
                        let n_h = stage0.stratum_psu_offsets[target_h + 1]
                            - stage0.stratum_psu_offsets[target_h];
                        w[i] * (n_h as f64) / ((n_h - 1) as f64)
                    }
                });
                let rscales: Vec<f64> = cols.iter().map(|c| c.3).collect();
                Ok(Self {
                    n_obs: n,
                    weights: w.to_vec(),
                    rep_weights,
                    domain_mask: design.domain_mask().to_vec(),
                    scale: 1.0,
                    rscales,
                    mse: true,
                    df: Some(df_val),
                    method,
                })
            }
            ReplicateMethod::RaoWuBootstrap { n_replicates, seed } => {
                if n_replicates < 2 {
                    return Err(SoError::InvalidInput(format!(
                        "RaoWuBootstrap requires n_replicates >= 2, got {n_replicates}"
                    )));
                }
                for h in 0..h_total {
                    let f_h = stage0.fpc_fraction[h];
                    let n_h = stage0.stratum_psu_offsets[h + 1] - stage0.stratum_psu_offsets[h];
                    if n_h == 1
                        && (1.0 - f_h) >= CERTAINTY_FPC_TOL
                        && policy == LonelyPsuPolicy::Fail
                    {
                        return Err(SoError::InsufficientObservations {
                            context: "RaoWuBootstrap encountered a lonely PSU stratum".to_owned(),
                            required: 2,
                            actual: 1,
                        });
                    }
                }

                // Counter-keyed parallel replicate generation (1T == NT 0-ULP deterministic!).
                let cols: Vec<Vec<f64>> = (0..n_replicates)
                    .into_par_iter()
                    .map(|r| {
                        let mut rng = SoRng::replicate_stream(seed, TAG_SURVEY_RAO_WU, r as u64);
                        let mut mult_by_psu = vec![1.0_f64; stage0.n_clusters];
                        for h in 0..h_total {
                            let f_h = stage0.fpc_fraction[h];
                            let start = stage0.stratum_psu_offsets[h];
                            let end = stage0.stratum_psu_offsets[h + 1];
                            let n_h = end - start;
                            if 1.0 - f_h < CERTAINTY_FPC_TOL || n_h < 2 {
                                continue;
                            }
                            let m_h = n_h - 1;
                            let mut counts = vec![0usize; n_h];
                            for _ in 0..m_h {
                                let pick = rng.gen_range_usize(n_h)?;
                                counts[pick] += 1;
                            }
                            let sqrt_1mf = (1.0 - f_h).max(0.0).sqrt();
                            let ratio = (n_h as f64) / (m_h as f64);
                            for c in 0..n_h {
                                let m_star = counts[c] as f64;
                                let mult = (1.0 - sqrt_1mf + sqrt_1mf * ratio * m_star).max(0.0);
                                mult_by_psu[start + c] = mult;
                            }
                        }
                        let mut col = Vec::with_capacity(n);
                        for i in 0..n {
                            let g = stage0.psu_code[i] as usize;
                            col.push(w[i] * mult_by_psu[g]);
                        }
                        Ok(col)
                    })
                    .collect::<SoResult<Vec<_>>>()?;

                let rep_weights = Mat::from_fn(n, n_replicates, |i, r| cols[r][i]);
                let scale = 1.0 / (n_replicates as f64);
                let rscales = vec![1.0_f64; n_replicates];
                Ok(Self {
                    n_obs: n,
                    weights: w.to_vec(),
                    rep_weights,
                    domain_mask: design.domain_mask().to_vec(),
                    scale,
                    rscales,
                    mse: true,
                    df: Some(df_val),
                    method,
                })
            }
        }
    }

    /// Construct a [`ReplicateDesign`] directly from caller-supplied full-sample and replicate
    /// weight matrices (`rep_weights` has shape `n_obs x n_replicates`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if dimensions mismatch, weights/scales are non-finite or invalid,
    /// or `n_replicates == 0`.
    pub fn from_weights(
        weights: Vec<f64>,
        rep_weights: Mat<f64>,
        scale: f64,
        rscales: Vec<f64>,
        mse: bool,
        df: Option<usize>,
    ) -> SoResult<Self> {
        let n = weights.len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "ReplicateDesign::from_weights".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        validate_finite_slice("weights", &weights)?;
        for (i, &wi) in weights.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "ReplicateDesign weights must be non-negative, got weights[{i}] = {wi}"
                )));
            }
        }
        let r_count = rep_weights.ncols();
        if rep_weights.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: "ReplicateDesign rep_weights rows".to_owned(),
                expected: n,
                actual: rep_weights.nrows(),
            });
        }
        if r_count == 0 {
            return Err(SoError::InvalidInput(
                "ReplicateDesign requires at least 1 replicate weight column".to_owned(),
            ));
        }
        validate_finite_mat("rep_weights", rep_weights.as_ref())?;
        if !scale.is_finite() || scale < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "ReplicateDesign scale must be finite and non-negative, got {scale}"
            )));
        }
        if rscales.len() != r_count {
            return Err(SoError::DimensionMismatch {
                context: "ReplicateDesign rscales".to_owned(),
                expected: r_count,
                actual: rscales.len(),
            });
        }
        validate_finite_slice("rscales", &rscales)?;
        for (r, &rs) in rscales.iter().enumerate() {
            if rs < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "ReplicateDesign rscales must be non-negative, got rscales[{r}] = {rs}"
                )));
            }
        }

        Ok(Self {
            n_obs: n,
            weights,
            rep_weights,
            domain_mask: vec![true; n],
            scale,
            rscales,
            mse,
            df,
            method: ReplicateMethod::Custom,
        })
    }

    /// Number of root observations $N$.
    #[inline]
    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Number of replicate columns $R$.
    #[inline]
    #[must_use]
    pub fn n_replicates(&self) -> usize {
        self.rep_weights.ncols()
    }

    /// Full-sample weights $w_i$.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Replicate weights matrix ($N \times R$).
    #[inline]
    #[must_use]
    pub fn rep_weights(&self) -> MatRef<'_, f64> {
        self.rep_weights.as_ref()
    }

    /// Domain indicator mask $I_i \in \{0, 1\}$.
    #[inline]
    #[must_use]
    pub fn domain_mask(&self) -> &[bool] {
        &self.domain_mask
    }

    /// Global replicate variance scale factor.
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Per-replicate variance scale factors.
    #[inline]
    #[must_use]
    pub fn rscales(&self) -> &[f64] {
        &self.rscales
    }

    /// Whether variance is centered on the full-sample estimate (`true`) or replicate mean (`false`).
    #[inline]
    #[must_use]
    pub const fn mse(&self) -> bool {
        self.mse
    }

    /// Optional design degrees of freedom.
    #[inline]
    #[must_use]
    pub const fn df(&self) -> Option<usize> {
        self.df
    }

    /// Replicate generation method used to build this design.
    #[inline]
    #[must_use]
    pub const fn method(&self) -> ReplicateMethod {
        self.method
    }

    /// Toggle `mse` centering (`true` = center on $\hat{\theta}$, `false` = center on $\bar{\theta}^*$).
    #[must_use]
    pub const fn with_mse(mut self, mse: bool) -> Self {
        self.mse = mse;
        self
    }

    /// Override design degrees of freedom.
    #[must_use]
    pub const fn with_df(mut self, df: Option<usize>) -> Self {
        self.df = df;
        self
    }

    /// Create a weight-preserving domain subpopulation replicate design without dropping rows.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `mask.len() != self.n_obs()`.
    pub fn subset_domain(&self, mask: &[bool]) -> SoResult<Self> {
        if mask.len() != self.n_obs {
            return Err(SoError::DimensionMismatch {
                context: "ReplicateDesign::subset_domain mask".to_owned(),
                expected: self.n_obs,
                actual: mask.len(),
            });
        }
        let mut out = self.clone();
        for (cur, &keep) in out.domain_mask.iter_mut().zip(mask.iter()) {
            *cur = *cur && keep;
        }
        Ok(out)
    }

    /// Extract replicate column `r` as a length-$N$ vector.
    pub(crate) fn replicate_column(&self, r: usize) -> Vec<f64> {
        (0..self.n_obs).map(|i| self.rep_weights[(i, r)]).collect()
    }

    /// Replace full-sample and replicate weights after re-calibration.
    pub(crate) fn with_calibrated_weights(
        &self,
        new_weights: Vec<f64>,
        new_rep_weights: Mat<f64>,
    ) -> SoResult<Self> {
        if new_weights.len() != self.n_obs
            || new_rep_weights.nrows() != self.n_obs
            || new_rep_weights.ncols() != self.n_replicates()
        {
            return Err(SoError::DimensionMismatch {
                context: "ReplicateDesign calibrated weights".to_owned(),
                expected: self.n_obs,
                actual: new_weights.len(),
            });
        }
        let mut out = self.clone();
        out.weights = new_weights;
        out.rep_weights = new_rep_weights;
        Ok(out)
    }

    /// Evaluate an arbitrary estimator closure across the full sample and all $R$ replicates
    /// in parallel via Rayon, computing exact R `svrVar` replicate covariance.
    ///
    /// Each invocation receives domain-masked weights $I_i w_i$ (or $I_i w_{ir}$).
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `estimator`, dimension mismatches across replicates,
    /// non-finite estimates, or invalid `alpha`.
    pub fn with_replicates<F>(
        &self,
        estimator: F,
        names: Option<Vec<String>>,
        alpha: f64,
    ) -> SoResult<ReplicateEstimate>
    where
        F: Fn(&[f64]) -> SoResult<Vec<f64>> + Sync,
    {
        let n = self.n_obs;
        let r_count = self.n_replicates();
        let w_full: Vec<f64> = (0..n)
            .map(|i| {
                if self.domain_mask[i] {
                    self.weights[i]
                } else {
                    0.0
                }
            })
            .collect();
        let theta_full = estimator(&w_full)?;
        let k = theta_full.len();
        if k == 0 {
            return Err(SoError::InvalidInput(
                "ReplicateDesign::with_replicates estimator returned empty vector".to_owned(),
            ));
        }
        validate_finite_slice("theta_full", &theta_full)?;
        let resolved_names = resolve_names(names, k, "theta_")?;

        let rep_vecs: Vec<Vec<f64>> = (0..r_count)
            .into_par_iter()
            .map(|r| {
                let w_r: Vec<f64> = (0..n)
                    .map(|i| {
                        if self.domain_mask[i] {
                            self.rep_weights[(i, r)]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let est_r = estimator(&w_r)?;
                if est_r.len() != k {
                    return Err(SoError::DimensionMismatch {
                        context: format!("replicate {r} estimate length"),
                        expected: k,
                        actual: est_r.len(),
                    });
                }
                validate_finite_slice(&format!("replicate_{r}"), &est_r)?;
                Ok(est_r)
            })
            .collect::<SoResult<Vec<_>>>()?;

        let replicates = Mat::from_fn(r_count, k, |r, j| rep_vecs[r][j]);

        // Compute centering vector theta_tilde per R `svrVar` verbatim:
        // mse == true => full-sample theta_full;
        // mse == false => unweighted mean over replicates with rscale > 0.
        let center: Vec<f64> = if self.mse {
            theta_full.clone()
        } else {
            let mut sum = vec![0.0_f64; k];
            let mut n_pos = 0usize;
            for r in 0..r_count {
                if self.rscales[r] > 0.0 {
                    n_pos += 1;
                    for j in 0..k {
                        sum[j] += rep_vecs[r][j];
                    }
                }
            }
            if n_pos == 0 {
                theta_full.clone()
            } else {
                let inv = 1.0 / (n_pos as f64);
                sum.into_iter().map(|s| s * inv).collect()
            }
        };

        let mut vcov = Mat::zeros(k, k);
        for r in 0..r_count {
            let mult = self.scale * self.rscales[r];
            if mult == 0.0 {
                continue;
            }
            for a in 0..k {
                let da = rep_vecs[r][a] - center[a];
                for b in a..k {
                    let db = rep_vecs[r][b] - center[b];
                    vcov[(a, b)] += mult * da * db;
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                vcov[(b, a)] = vcov[(a, b)];
            }
        }
        symmetrize(&mut vcov)?;

        let df_opt = self.df.filter(|&d| d > 0).map(|d| d as f64);
        let (std_errors, t_values, p_values, conf_int) =
            inference_from_vcov(&theta_full, &vcov, df_opt, alpha)?;

        Ok(ReplicateEstimate {
            names: resolved_names,
            estimates: theta_full,
            replicates,
            vcov,
            std_errors,
            t_values,
            p_values,
            conf_int,
            df: self.df,
            mse: self.mse,
            scale: self.scale,
            rscales: self.rscales.clone(),
            alpha,
        })
    }

    /// Estimate survey means with replicate-weight variance estimation.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, or zero active weight sum.
    pub fn svy_mean(
        &self,
        y: MatRef<'_, f64>,
        names: Option<Vec<String>>,
        alpha: f64,
    ) -> SoResult<ReplicateEstimate> {
        if y.nrows() != self.n_obs || y.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "ReplicateDesign::svy_mean y".to_owned(),
                expected: self.n_obs,
                actual: y.nrows(),
            });
        }
        validate_finite_mat("y", y)?;
        let k = y.ncols();
        let resolved_names = resolve_names(names, k, "y_")?;
        self.with_replicates(
            |w| {
                let mut w_sum = 0.0_f64;
                let mut wy = vec![0.0_f64; k];
                for i in 0..w.len() {
                    let wi = w[i];
                    if wi > 0.0 {
                        w_sum += wi;
                        for j in 0..k {
                            wy[j] += wi * y[(i, j)];
                        }
                    }
                }
                if w_sum <= 0.0 {
                    return Err(SoError::InsufficientObservations {
                        context: "ReplicateDesign::svy_mean positive weight sum".to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
                Ok(wy.into_iter().map(|s| s / w_sum).collect())
            },
            Some(resolved_names),
            alpha,
        )
    }

    /// Estimate survey totals with replicate-weight variance estimation.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn svy_total(
        &self,
        y: MatRef<'_, f64>,
        names: Option<Vec<String>>,
        alpha: f64,
    ) -> SoResult<ReplicateEstimate> {
        if y.nrows() != self.n_obs || y.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "ReplicateDesign::svy_total y".to_owned(),
                expected: self.n_obs,
                actual: y.nrows(),
            });
        }
        validate_finite_mat("y", y)?;
        let k = y.ncols();
        let resolved_names = resolve_names(names, k, "y_")?;
        self.with_replicates(
            |w| {
                let mut wy = vec![0.0_f64; k];
                for i in 0..w.len() {
                    let wi = w[i];
                    if wi > 0.0 {
                        for j in 0..k {
                            wy[j] += wi * y[(i, j)];
                        }
                    }
                }
                Ok(wy)
            },
            Some(resolved_names),
            alpha,
        )
    }

    /// Estimate survey ratios $\hat{Y}_j / \hat{X}_j$ with replicate-weight variance estimation.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, or zero denominator total.
    pub fn svy_ratio(
        &self,
        numerator: MatRef<'_, f64>,
        denominator: MatRef<'_, f64>,
        names: Option<Vec<String>>,
        alpha: f64,
    ) -> SoResult<ReplicateEstimate> {
        if numerator.nrows() != self.n_obs
            || denominator.nrows() != self.n_obs
            || numerator.ncols() == 0
            || numerator.ncols() != denominator.ncols()
        {
            return Err(SoError::DimensionMismatch {
                context: "ReplicateDesign::svy_ratio".to_owned(),
                expected: self.n_obs,
                actual: numerator.nrows(),
            });
        }
        validate_finite_mat("numerator", numerator)?;
        validate_finite_mat("denominator", denominator)?;
        let k = numerator.ncols();
        let resolved_names = resolve_names(names, k, "ratio_")?;
        self.with_replicates(
            |w| {
                let mut wy = vec![0.0_f64; k];
                let mut wx = vec![0.0_f64; k];
                for i in 0..w.len() {
                    let wi = w[i];
                    if wi > 0.0 {
                        for j in 0..k {
                            wy[j] += wi * numerator[(i, j)];
                            wx[j] += wi * denominator[(i, j)];
                        }
                    }
                }
                let mut out = Vec::with_capacity(k);
                for j in 0..k {
                    if wx[j] == 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "ReplicateDesign::svy_ratio denominator total is zero at column {j}"
                        )));
                    }
                    out.push(wy[j] / wx[j]);
                }
                Ok(out)
            },
            Some(resolved_names),
            alpha,
        )
    }

    /// Fit a survey GLM across all replicates in parallel via Rayon with replicate-weight SEs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, invalid family/link/inputs, or IRLS failure.
    pub fn svy_glm(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &SurveyGlmConfig,
    ) -> SoResult<ReplicateEstimate> {
        let n = self.n_obs;
        let p = x.ncols();
        if x.nrows() != n || y.len() != n || p == 0 {
            return Err(SoError::DimensionMismatch {
                context: "ReplicateDesign::svy_glm".to_owned(),
                expected: n,
                actual: x.nrows(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        config.family.validate()?;
        let link = config.link.unwrap_or_else(|| config.family.default_link());
        link.validate()?;
        if let Some(ref off) = config.offset {
            if off.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "ReplicateDesign::svy_glm offset".to_owned(),
                    expected: n,
                    actual: off.len(),
                });
            }
            validate_finite_slice("offset", off)?;
        }
        let col_names = resolve_names(config.col_names.clone(), p, "x")?;

        self.with_replicates(
            |w| {
                let active: Vec<usize> = (0..n).filter(|&i| w[i] > 0.0).collect();
                let n_act = active.len();
                if n_act < p {
                    return Err(SoError::InsufficientObservations {
                        context: "ReplicateDesign::svy_glm active rows".to_owned(),
                        required: p,
                        actual: n_act,
                    });
                }
                let w_sum: f64 = active.iter().map(|&i| w[i]).sum();
                let scale_w = (n_act as f64) / w_sum;
                let x_act = Mat::from_fn(n_act, p, |r, c| x[(active[r], c)]);
                let y_act: Vec<f64> = active.iter().map(|&i| y[i]).collect();
                let pw_act: Vec<f64> = active.iter().map(|&i| w[i] * scale_w).collect();
                let mut glm_cfg = so_reg::GlmConfig::new(config.family)
                    .with_link(link)
                    .with_prior_weights(pw_act)
                    .with_vcov_kind(so_core::VcovKind::HC0);
                glm_cfg.irls = config.irls.clone();
                if let Some(ref off) = config.offset {
                    glm_cfg = glm_cfg.with_offset(active.iter().map(|&i| off[i]).collect());
                }
                let fit = GlmModel::fit(x_act.as_ref(), &y_act, &glm_cfg, None)?;
                Ok(fit.coefficients)
            },
            Some(col_names),
            config.alpha,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::build_hadamard;

    #[test]
    fn hadamard_orthogonality_and_row0_normalization_1_to_64() {
        for h in 1..=64 {
            let mat = build_hadamard(h).expect("hadamard construction");
            let r = mat.len();
            assert!(r >= (h + 1).max(4), "h={h}, r={r}");
            assert_eq!(r % 4, 0, "h={h}, r={r}");
            for row in &mat {
                assert_eq!(row.len(), r);
                for &v in row {
                    assert!(v == 1 || v == -1);
                }
            }
            // Row 0 must be all +1.
            assert!(mat[0].iter().all(|&v| v == 1), "row 0 not all +1 for r={r}");
            // Exact orthogonality H H^T = R I_R.
            for a in 0..r {
                for b in a..r {
                    let dot: i64 = (0..r)
                        .map(|c| i64::from(mat[a][c]) * i64::from(mat[b][c]))
                        .sum();
                    if a == b {
                        assert_eq!(dot, r as i64, "diag mismatch at r={r}, a={a}");
                    } else {
                        assert_eq!(dot, 0, "off-diag mismatch at r={r}, a={a}, b={b}");
                    }
                }
            }
        }
    }
}
