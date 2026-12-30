//! Industrial Design of Experiments (DoE):
//! full and $2^{k-p}$ fractional factorials (with minimum-aberration catalog/search,
//! word-length pattern, resolution, and alias chains), exact Hadamard Plackett–Burman
//! screening designs (Sylvester, Paley Type I/II, and doubling), Central Composite
//! Designs (CCC / CCF / CCI), Box–Behnken response-surface designs, and Fedorov
//! row-exchange D-/A-/I-optimal experimental designs using singularity-free Rank-2
//! Woodbury updates.
//!
//! Matches R `FrF2`, `rsm`, and `AlgDesign::optFederov`.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_positive};
use so_linalg::{
    EquilibratedCholesky, Mat, MatRef, mat_mul, mat_vec_mul, symmetrize, validate_finite_mat,
};
use so_special::NeumaierSum;

/// Maximum permitted total runs in generated factorial/RSM designs.
const MAX_DESIGN_RUNS: usize = 1_000_000;

/// Generate a general multi-level full factorial design coded linearly onto `\[-1, 1\]`
/// in standard Yates order (`levels[0]` varies fastest).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `levels` is empty, any factor has fewer than 2 levels,
/// or the total run count exceeds `1_000_000` (or overflows `usize`).
pub fn full_factorial(levels: &[usize]) -> SoResult<Mat<f64>> {
    if levels.is_empty() {
        return Err(SoError::InvalidInput(
            "full_factorial: requires at least 1 factor".to_owned(),
        ));
    }
    let k = levels.len();
    let mut n_runs = 1usize;
    for (j, &lv) in levels.iter().enumerate() {
        if lv < 2 {
            return Err(SoError::InvalidInput(format!(
                "full_factorial: levels[{j}] must be >= 2, got {lv}"
            )));
        }
        n_runs = n_runs
            .checked_mul(lv)
            .filter(|&tot| tot <= MAX_DESIGN_RUNS)
            .ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "full_factorial: total run count exceeds limit {MAX_DESIGN_RUNS}"
                ))
            })?;
    }

    let mut design = Mat::<f64>::zeros(n_runs, k);
    let mut stride = 1usize;
    for (j, &lv) in levels.iter().enumerate() {
        let denom = (lv - 1) as f64;
        for i in 0..n_runs {
            let level_idx = (i / stride) % lv;
            design[(i, j)] = -1.0 + (2.0 * (level_idx as f64)) / denom;
        }
        stride *= lv;
    }
    Ok(design)
}

/// Generate a $2^k$ two-level full factorial design coded in `{-1, +1}` in standard Yates order.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `k == 0` or $2^k > 1{,}000{,}000$ (`k > 19`).
pub fn full_factorial_2level(k: usize) -> SoResult<Mat<f64>> {
    if k == 0 {
        return Err(SoError::InvalidInput(
            "full_factorial_2level: k must be >= 1".to_owned(),
        ));
    }
    if k > 19 {
        return Err(SoError::InvalidInput(format!(
            "full_factorial_2level: 2^{k} exceeds run limit {MAX_DESIGN_RUNS}"
        )));
    }
    let n_runs = 1usize << k;
    let mut design = Mat::<f64>::zeros(n_runs, k);
    for i in 0..n_runs {
        for j in 0..k {
            design[(i, j)] = if ((i >> j) & 1) == 1 { 1.0 } else { -1.0 };
        }
    }
    Ok(design)
}

/// Result of a $2^{k-p}$ regular fractional factorial design returned by [`fractional_factorial`].
#[derive(Debug, Clone, PartialEq)]
pub struct FractionalFactorialResult {
    /// $2^{k-p} \times k$ coded design matrix with entries in `{-1.0, +1.0}`.
    pub design: Mat<f64>,
    /// Total number of factors $k$.
    pub k: usize,
    /// Number of fractionating generators $p$.
    pub p: usize,
    /// Generator bitmasks `g_r` over base factors `0..(k - p)` (length `p`).
    pub generators: Vec<u64>,
    /// Defining words $w_r = g_r \mid (1 \ll (k - p + r))$ (length `p`).
    pub defining_words: Vec<u64>,
    /// Word-length pattern `word_length_pattern[len - 3] = A_len` for `len = 3..=k`.
    pub word_length_pattern: Vec<usize>,
    /// Design resolution $R = \min\{\ell \ge 3 : A_\ell > 0\}$.
    pub resolution: usize,
    /// Alias chains over 1- and 2-factor effects (retaining terms of order $\le 3$).
    pub aliases: Vec<Vec<u64>>,
}

/// Evaluate defining contrast subgroup word-length pattern $(A_3, \dots, A_k)$ and minimum
/// non-identity word length for candidate generator masks `gens` over `m = k - p` base factors.
fn evaluate_wlp(k: usize, m: usize, gens: &[u64]) -> (usize, Vec<usize>) {
    let p = gens.len();
    let mut words = Vec::with_capacity(p);
    for (r, &g) in gens.iter().enumerate() {
        words.push(g | (1_u64 << (m + r)));
    }
    let mut wlp = vec![0usize; k.saturating_sub(2)];
    let mut min_len = usize::MAX;
    let n_sub = 1usize << p;
    for s in 1..n_sub {
        let mut mask = 0_u64;
        for (r, &w) in words.iter().enumerate() {
            if ((s >> r) & 1) == 1 {
                mask ^= w;
            }
        }
        let len = mask.count_ones() as usize;
        if len < min_len {
            min_len = len;
        }
        if len >= 3 && len <= k {
            wlp[len - 3] += 1;
        }
    }
    (min_len, wlp)
}

/// Lexicographic minimum-aberration comparison: `true` if `(min_a, wlp_a)` is strictly better
/// than `(min_b, wlp_b)` (higher resolution, or equal resolution and lexicographically smaller WLP).
fn is_better_wlp(min_a: usize, wlp_a: &[usize], min_b: usize, wlp_b: &[usize]) -> bool {
    if min_a != min_b {
        return min_a > min_b;
    }
    wlp_a < wlp_b
}

/// Box–Hunter–Hunter / `FrF2` minimum-aberration generator catalog for standard $2^{k-p}$ designs.
fn standard_min_aberration_generators(k: usize, p: usize) -> Option<Vec<u64>> {
    match (k, p) {
        (3, 1) => Some(vec![0b11]),
        (4, 1) => Some(vec![0b111]),
        (5, 1) => Some(vec![0b1111]),
        (5, 2) => Some(vec![0b011, 0b101]),
        (6, 1) => Some(vec![0b11111]),
        (6, 2) => Some(vec![0b0111, 0b1110]),
        (6, 3) => Some(vec![0b011, 0b101, 0b110]),
        (7, 1) => Some(vec![0b111111]),
        (7, 2) => Some(vec![0b01111, 0b10111]),
        (7, 3) => Some(vec![0b0111, 0b1011, 0b1101]),
        (7, 4) => Some(vec![0b011, 0b101, 0b110, 0b111]),
        (8, 1) => Some(vec![0b1111111]),
        (8, 2) => Some(vec![0b001111, 0b111100]),
        (8, 3) => Some(vec![0b00111, 0b01011, 0b11110]),
        (8, 4) => Some(vec![0b0111, 0b1011, 0b1101, 0b1110]),
        (9, 1) => Some(vec![0b11111111]),
        (9, 2) => Some(vec![0b0011111, 0b1111100]),
        (9, 3) => Some(vec![0b001111, 0b010111, 0b111001]),
        (9, 4) => Some(vec![0b00111, 0b01011, 0b01101, 0b11110]),
        (9, 5) => Some(vec![0b0011, 0b0101, 0b0110, 0b1001, 0b1111]),
        (10, 1) => Some(vec![0b111111111]),
        (10, 2) => Some(vec![0b00011111, 0b11111000]),
        (10, 3) => Some(vec![0b0001111, 0b0110011, 0b1010101]),
        (10, 4) => Some(vec![0b001111, 0b010111, 0b101011, 0b111100]),
        (10, 5) => Some(vec![0b00111, 0b01011, 0b01101, 0b10110, 0b11010]),
        (11, 1) => Some(vec![0b1111111111]),
        (11, 2) => Some(vec![0b000111111, 0b111111000]),
        (11, 5) => Some(vec![0b000111, 0b001011, 0b010101, 0b101100, 0b110110]),
        _ => None,
    }
}

/// Branch-and-bound / greedy minimum-aberration generator search for arbitrary $2^{k-p}$.
fn search_min_aberration_generators(k: usize, p: usize) -> SoResult<Vec<u64>> {
    let m = k - p;
    let max_mask = (1_u64 << m) - 1;
    let mut candidates: Vec<u64> = (1_u64..=max_mask)
        .filter(|mask| mask.count_ones() >= 2)
        .collect();
    if candidates.len() < p {
        return Err(SoError::InvalidInput(format!(
            "fractional_factorial: cannot construct 2^({k}-{p}) design (only {} valid base interactions for m={m})",
            candidates.len()
        )));
    }
    // Prefer higher-order interactions first to reach high resolution rapidly.
    candidates.sort_by(|a, b| b.count_ones().cmp(&a.count_ones()).then_with(|| a.cmp(b)));

    // Use exact branch-and-bound when the search space is tractable, else greedy incremental.
    if p <= 4 && candidates.len() <= 64 {
        let mut best_gens: Option<Vec<u64>> = None;
        let mut best_res = 0usize;
        let mut best_wlp = vec![usize::MAX; k.saturating_sub(2)];
        let mut cur = Vec::with_capacity(p);
        let mut nodes_visited = 0usize;
        let max_nodes = 200_000usize;

        #[allow(
            clippy::too_many_arguments,
            reason = "Recursive branch-and-bound state over generator masks"
        )]
        fn dfs(
            start: usize,
            k: usize,
            m: usize,
            p: usize,
            candidates: &[u64],
            cur: &mut Vec<u64>,
            best_gens: &mut Option<Vec<u64>>,
            best_res: &mut usize,
            best_wlp: &mut Vec<usize>,
            nodes_visited: &mut usize,
            max_nodes: usize,
        ) {
            if *nodes_visited >= max_nodes {
                return;
            }
            if cur.len() == p {
                *nodes_visited += 1;
                let (res, wlp) = evaluate_wlp(k, m, cur);
                if res >= 3
                    && (best_gens.is_none() || is_better_wlp(res, &wlp, *best_res, best_wlp))
                {
                    *best_res = res;
                    *best_wlp = wlp;
                    *best_gens = Some(cur.clone());
                }
                return;
            }
            let rem = p - cur.len();
            if start + rem > candidates.len() {
                return;
            }
            for idx in start..=(candidates.len() - rem) {
                cur.push(candidates[idx]);
                // Quick partial validity check against already chosen words.
                let (part_res, _) = evaluate_wlp(k, m, cur);
                if part_res >= 3 && (best_gens.is_none() || part_res >= *best_res) {
                    dfs(
                        idx + 1,
                        k,
                        m,
                        p,
                        candidates,
                        cur,
                        best_gens,
                        best_res,
                        best_wlp,
                        nodes_visited,
                        max_nodes,
                    );
                }
                cur.pop();
            }
        }

        dfs(
            0,
            k,
            m,
            p,
            &candidates,
            &mut cur,
            &mut best_gens,
            &mut best_res,
            &mut best_wlp,
            &mut nodes_visited,
            max_nodes,
        );
        if let Some(g) = best_gens {
            return Ok(g);
        }
    }

    // Greedy incremental selection maximizing resolution then minimizing WLP.
    let mut chosen: Vec<u64> = Vec::with_capacity(p);
    let mut used = BTreeSet::new();
    for _ in 0..p {
        let mut best_cand = None;
        let mut best_res = 0usize;
        let mut best_wlp = vec![usize::MAX; k.saturating_sub(2)];
        for &c in &candidates {
            if used.contains(&c) {
                continue;
            }
            chosen.push(c);
            let (res, wlp) = evaluate_wlp(k, m, &chosen);
            chosen.pop();
            if res >= 3 && (best_cand.is_none() || is_better_wlp(res, &wlp, best_res, &best_wlp)) {
                best_cand = Some(c);
                best_res = res;
                best_wlp = wlp;
            }
        }
        let Some(pick) = best_cand else {
            return Err(SoError::InvalidInput(format!(
                "fractional_factorial: failed to find resolution >= III generators for 2^({k}-{p})"
            )));
        };
        used.insert(pick);
        chosen.push(pick);
    }
    Ok(chosen)
}

/// Generate a regular $2^{k-p}$ fractional factorial design with defining contrast subgroup,
/// word-length pattern, resolution, and alias chains up to 3-factor interactions.
///
/// When `generators` is `None`, selects minimum-aberration generators from the standard
/// Box–Hunter–Hunter catalog (or exact branch-and-bound / greedy search).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $p = 0$, $m = k - p < 2$, $k > 50$, $2^m > 1{,}000{,}000$,
/// `p > 20` (defining subgroup size), or any supplied generator is invalid / produces a defining
/// word of length $< 3$.
pub fn fractional_factorial(
    k: usize,
    p: usize,
    generators: Option<&[u64]>,
) -> SoResult<FractionalFactorialResult> {
    if p == 0 || k <= p {
        return Err(SoError::InvalidInput(format!(
            "fractional_factorial: requires p >= 1 and k > p, got k={k}, p={p}"
        )));
    }
    let m = k - p;
    if m < 2 || k > 50 || m > 19 {
        return Err(SoError::InvalidInput(format!(
            "fractional_factorial: requires 2 <= k - p <= 19 and k <= 50, got k={k}, p={p}"
        )));
    }
    if p > 20 {
        return Err(SoError::InvalidInput(format!(
            "fractional_factorial: p must be <= 20 for defining contrast enumeration, got p={p}"
        )));
    }
    let base_mask_limit = (1_u64 << m) - 1;

    let gens = match generators {
        Some(g) => {
            if g.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "fractional_factorial generators".to_owned(),
                    expected: p,
                    actual: g.len(),
                });
            }
            for (r, &mask) in g.iter().enumerate() {
                if mask == 0 || (mask & !base_mask_limit) != 0 || mask.count_ones() < 2 {
                    return Err(SoError::InvalidInput(format!(
                        "fractional_factorial: generator[{r}] = {mask:#b} must be a subset of 0..{m} with >= 2 factors"
                    )));
                }
            }
            g.to_vec()
        }
        None => match standard_min_aberration_generators(k, p) {
            Some(g) => g,
            None => search_min_aberration_generators(k, p)?,
        },
    };

    let (resolution, word_length_pattern) = evaluate_wlp(k, m, &gens);
    if resolution < 3 {
        return Err(SoError::InvalidInput(format!(
            "fractional_factorial: generators induce a defining word of length {resolution} < 3"
        )));
    }

    let defining_words: Vec<u64> = gens
        .iter()
        .enumerate()
        .map(|(r, &g)| g | (1_u64 << (m + r)))
        .collect();

    // Build full defining contrast subgroup I of size 2^p.
    let n_sub = 1usize << p;
    let mut subgroup = Vec::with_capacity(n_sub);
    for s in 0..n_sub {
        let mut word = 0_u64;
        for (r, &w) in defining_words.iter().enumerate() {
            if ((s >> r) & 1) == 1 {
                word ^= w;
            }
        }
        subgroup.push(word);
    }

    // Build alias chains over all 1- and 2-factor effects (retaining terms of order <= 3).
    let mut effects = Vec::new();
    for a in 0..k {
        effects.push(1_u64 << a);
    }
    for a in 0..k {
        for b in (a + 1)..k {
            effects.push((1_u64 << a) | (1_u64 << b));
        }
    }
    let mut coset_map: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    for &eff in &effects {
        let mut members = BTreeSet::new();
        let mut canonical = u64::MAX;
        for &w in &subgroup {
            let aliased = eff ^ w;
            if aliased < canonical {
                canonical = aliased;
            }
            let ord = aliased.count_ones();
            if (1..=3).contains(&ord) {
                members.insert(aliased);
            }
        }
        coset_map.entry(canonical).or_default().extend(members);
    }
    let mut aliases: Vec<Vec<u64>> = coset_map
        .into_values()
        .filter(|set| !set.is_empty())
        .map(|set| {
            let mut v: Vec<u64> = set.into_iter().collect();
            v.sort_by(|a, b| a.count_ones().cmp(&b.count_ones()).then_with(|| a.cmp(b)));
            v
        })
        .collect();
    aliases.sort_by(|a, b| {
        a[0].count_ones()
            .cmp(&b[0].count_ones())
            .then_with(|| a[0].cmp(&b[0]))
    });

    // Materialize 2^m x k design matrix.
    let n_runs = 1usize << m;
    let mut design = Mat::<f64>::zeros(n_runs, k);
    for i in 0..n_runs {
        for j in 0..m {
            design[(i, j)] = if ((i >> j) & 1) == 1 { 1.0 } else { -1.0 };
        }
        for (r, &g) in gens.iter().enumerate() {
            let mut prod = 1.0_f64;
            for b in 0..m {
                if ((g >> b) & 1) == 1 {
                    prod *= design[(i, b)];
                }
            }
            design[(i, m + r)] = prod;
        }
    }

    Ok(FractionalFactorialResult {
        design,
        k,
        p,
        generators: gens,
        defining_words,
        word_length_pattern,
        resolution,
        aliases,
    })
}

/// Primality check for small positive integers used in Paley Hadamard constructions.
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
fn mod_pow(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut res = 1_u64;
    base %= modulus;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = (res * base) % modulus;
        }
        base = (base * base) % modulus;
        exp >>= 1;
    }
    res
}

/// Legendre symbol `(a / q)` for odd prime `q`, returning `-1.0`, `0.0`, or `+1.0`.
fn legendre_symbol(a: usize, q: usize) -> f64 {
    let r = a % q;
    if r == 0 {
        return 0.0;
    }
    let v = mod_pow(r as u64, ((q - 1) / 2) as u64, q as u64);
    if v == 1 { 1.0 } else { -1.0 }
}

/// Recursively construct an exact $N \times N$ Hadamard matrix ($H^\top H = N I_N$) using
/// Sylvester powers of two, Paley Type I, Paley Type II, and Sylvester doubling.
fn construct_hadamard(n: usize) -> Option<Mat<f64>> {
    if n == 1 {
        return Some(Mat::from_fn(1, 1, |_, _| 1.0));
    }
    if n == 2 {
        return Some(Mat::from_fn(2, 2, |i, j| {
            if i == 1 && j == 1 { -1.0 } else { 1.0 }
        }));
    }
    if !n.is_multiple_of(4) {
        return None;
    }
    // 1. Sylvester power of two.
    if n.is_power_of_two() {
        return Some(Mat::from_fn(n, n, |i, j| {
            if ((i & j).count_ones() & 1) == 0 {
                1.0
            } else {
                -1.0
            }
        }));
    }
    // 2. Paley Type I: q = N - 1 prime, q == 3 (mod 4).
    let q1 = n - 1;
    if is_prime(q1) && q1 % 4 == 3 {
        let mut h = Mat::<f64>::zeros(n, n);
        h[(0, 0)] = 1.0;
        for b in 0..q1 {
            h[(0, b + 1)] = -1.0;
            h[(b + 1, 0)] = 1.0;
        }
        for a in 0..q1 {
            for b in 0..q1 {
                let diff = (b + q1 - a) % q1;
                h[(a + 1, b + 1)] = if a == b {
                    1.0
                } else {
                    legendre_symbol(diff, q1)
                };
            }
        }
        return Some(h);
    }
    // 3. Paley Type II: q = N/2 - 1 prime, q == 1 (mod 4).
    let half = n / 2;
    let q2 = half - 1;
    if is_prime(q2) && q2 % 4 == 1 {
        let m = q2 + 1;
        let mut s = Mat::<f64>::zeros(m, m);
        for b in 0..q2 {
            s[(0, b + 1)] = 1.0;
            s[(b + 1, 0)] = 1.0;
        }
        for a in 0..q2 {
            for b in 0..q2 {
                let diff = (b + q2 - a) % q2;
                s[(a + 1, b + 1)] = legendre_symbol(diff, q2);
            }
        }
        let a_blk = [[1.0_f64, 1.0], [1.0, -1.0]];
        let b_blk = [[1.0_f64, -1.0], [-1.0, -1.0]];
        let mut h = Mat::<f64>::zeros(n, n);
        for i in 0..m {
            for j in 0..m {
                let sij = s[(i, j)];
                for r in 0..2 {
                    for c in 0..2 {
                        let val = if i == j {
                            b_blk[r][c]
                        } else {
                            sij * a_blk[r][c]
                        };
                        h[(2 * i + r, 2 * j + c)] = val;
                    }
                }
            }
        }
        return Some(h);
    }
    // 4. Sylvester doubling: N = 2 * M where M >= 4 is constructible.
    if half.is_multiple_of(4)
        && let Some(hm) = construct_hadamard(half)
    {
        let mut h = Mat::<f64>::zeros(n, n);
        for i in 0..half {
            for j in 0..half {
                let v = hm[(i, j)];
                h[(i, j)] = v;
                h[(i, j + half)] = v;
                h[(i + half, j)] = v;
                h[(i + half, j + half)] = -v;
            }
        }
        return Some(h);
    }
    None
}

/// Generate an exact orthogonal Plackett–Burman screening design ($X^\top X = N I_k$,
/// $\mathbf{1}_N^\top X = 0$) for $k \ge 1$ two-level factors using the smallest
/// constructible Hadamard order $N = 4t \ge k + 1$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `k == 0` or `k > 4095`.
pub fn plackett_burman(k: usize) -> SoResult<Mat<f64>> {
    if k == 0 {
        return Err(SoError::InvalidInput(
            "plackett_burman: k must be >= 1".to_owned(),
        ));
    }
    if k > 4095 {
        return Err(SoError::InvalidInput(format!(
            "plackett_burman: k={k} exceeds maximum supported factor count 4095"
        )));
    }
    let mut n = ((k + 4) / 4) * 4;
    let h = loop {
        if let Some(mat) = construct_hadamard(n) {
            break mat;
        }
        n += 4;
    };

    // Normalize row signs so column 0 is +1, then drop column 0 and take columns 1..=k.
    let mut design = Mat::<f64>::zeros(n, k);
    for i in 0..n {
        let sgn = if h[(i, 0)] < 0.0 { -1.0 } else { 1.0 };
        for j in 0..k {
            design[(i, j)] = sgn * h[(i, j + 1)];
        }
    }
    Ok(design)
}

/// Axial star-point distance $\alpha$ choice for Circumscribed Central Composite Designs.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CcdAlpha {
    /// Rotatable design $\alpha = n_F^{1/4}$ (equal prediction variance on spheres).
    #[default]
    Rotatable,
    /// Spherical design $\alpha = \sqrt{k}$.
    Spherical,
    /// Orthogonal quadratic design $\alpha = \sqrt{(\sqrt{n_F(n_F + 2k + n_c)} - n_F)/2}$.
    Orthogonal,
    /// Explicit user-specified axial distance $\alpha > 0$.
    Custom(f64),
}

/// Central Composite Design geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CcdKind {
    /// Circumscribed (CCC): factorial cube at `±1`, axial points at `±alpha`.
    Circumscribed(CcdAlpha),
    /// Face-centered (CCF): factorial cube at `±1`, axial points at `±1`.
    FaceCentered,
    /// Inscribed (CCI): rotatable CCC scaled by `1 / alpha` so all points lie inside `\[-1, 1\]^k`.
    Inscribed,
}

impl Default for CcdKind {
    fn default() -> Self {
        Self::Circumscribed(CcdAlpha::Rotatable)
    }
}

/// Central Composite Design returned by [`central_composite`].
#[derive(Debug, Clone, PartialEq)]
pub struct CcdResult {
    /// Full coded design matrix $(n_F + 2k + n_c) \times k$.
    pub design: Mat<f64>,
    /// Effective axial distance $\alpha$ (equals `1.0` for `FaceCentered` and `Inscribed`).
    pub alpha: f64,
    /// Number of factorial cube points $n_F = 2^{k-p}$.
    pub n_factorial: usize,
    /// Number of axial star points $2k$.
    pub n_axial: usize,
    /// Number of center points $n_c$.
    pub n_center: usize,
}

/// Generate a Central Composite Design (CCC, CCF, or CCI) for $k \ge 2$ factors with
/// optional resolution-V fractional factorial cube ($p \ge 0$) and $n_c$ center points.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $k < 2$, `Custom(alpha)` is non-positive/non-finite,
/// or a requested fractional cube (`fraction_p > 0`) has resolution $< 5$.
pub fn central_composite(
    k: usize,
    kind: CcdKind,
    n_center: usize,
    fraction_p: usize,
) -> SoResult<CcdResult> {
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "central_composite: requires k >= 2 factors, got k={k}"
        )));
    }
    let cube = if fraction_p == 0 {
        full_factorial_2level(k)?
    } else {
        let ff = fractional_factorial(k, fraction_p, None)?;
        if ff.resolution < 5 {
            return Err(SoError::InvalidInput(format!(
                "central_composite: fractional cube 2^({k}-{fraction_p}) has resolution {} < V",
                ff.resolution
            )));
        }
        ff.design
    };
    let n_f = cube.nrows();
    let n_axial = 2 * k;
    let n_total = n_f + n_axial + n_center;

    let nf_f = n_f as f64;
    let (cube_scale, axial_dist, effective_alpha) = match kind {
        CcdKind::Circumscribed(alpha_spec) => {
            let a = match alpha_spec {
                CcdAlpha::Rotatable => nf_f.powf(0.25),
                CcdAlpha::Spherical => (k as f64).sqrt(),
                CcdAlpha::Orthogonal => {
                    let tot = n_total as f64;
                    (((nf_f * tot).sqrt() - nf_f) * 0.5).max(0.0).sqrt()
                }
                CcdAlpha::Custom(v) => {
                    validate_positive("alpha", v)?;
                    v
                }
            };
            (1.0, a, a)
        }
        CcdKind::FaceCentered => (1.0, 1.0, 1.0),
        CcdKind::Inscribed => {
            let a_rot = nf_f.powf(0.25);
            (1.0 / a_rot, 1.0, 1.0)
        }
    };

    let mut design = Mat::<f64>::zeros(n_total, k);
    for i in 0..n_f {
        for j in 0..k {
            design[(i, j)] = cube_scale * cube[(i, j)];
        }
    }
    for j in 0..k {
        design[(n_f + 2 * j, j)] = -axial_dist;
        design[(n_f + 2 * j + 1, j)] = axial_dist;
    }
    // Center points remain 0.0.

    Ok(CcdResult {
        design,
        alpha: effective_alpha,
        n_factorial: n_f,
        n_axial,
        n_center,
    })
}

/// Generate an exact Box & Behnken (1960) three-level response-surface design for $k \ge 3$
/// factors with `n_center` center points.
///
/// Uses the exact 6-block PBIBD ($48 + n_c$ runs) for $k = 6$, the exact 7-block Fano BIBD
/// ($56 + n_c$ runs) for $k = 7$, and all $\binom{k}{2}$ 2-factor blocks ($4\binom{k}{2} + n_c$)
/// for $k \in \{3, 4, 5\}$ and $k \ge 8$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $k < 3$ or total runs exceed `1_000_000`.
pub fn box_behnken(k: usize, n_center: usize) -> SoResult<Mat<f64>> {
    if k < 3 {
        return Err(SoError::InvalidInput(format!(
            "box_behnken: requires k >= 3 factors, got k={k}"
        )));
    }
    let blocks: Vec<Vec<usize>> = match k {
        6 => vec![
            vec![0, 1, 3],
            vec![1, 2, 4],
            vec![2, 3, 5],
            vec![0, 3, 4],
            vec![1, 4, 5],
            vec![0, 2, 5],
        ],
        7 => vec![
            vec![0, 1, 3],
            vec![1, 2, 4],
            vec![2, 3, 5],
            vec![3, 4, 6],
            vec![0, 4, 5],
            vec![1, 5, 6],
            vec![0, 2, 6],
        ],
        _ => {
            let mut b = Vec::with_capacity(k * (k - 1) / 2);
            for i in 0..k {
                for j in (i + 1)..k {
                    b.push(vec![i, j]);
                }
            }
            b
        }
    };

    let block_runs: usize = blocks.iter().map(|b| 1usize << b.len()).sum();
    let n_total = block_runs
        .checked_add(n_center)
        .filter(|&tot| tot <= MAX_DESIGN_RUNS)
        .ok_or_else(|| {
            SoError::InvalidInput(format!(
                "box_behnken: total runs exceed limit {MAX_DESIGN_RUNS}"
            ))
        })?;

    let mut design = Mat::<f64>::zeros(n_total, k);
    let mut row = 0usize;
    for blk in &blocks {
        let m = blk.len();
        let n_sub = 1usize << m;
        for s in 0..n_sub {
            for (bit, &col) in blk.iter().enumerate() {
                design[(row, col)] = if ((s >> bit) & 1) == 1 { 1.0 } else { -1.0 };
            }
            row += 1;
        }
    }
    Ok(design)
}

// ============================================================================
// Fedorov Row-Exchange D- / A- / I-Optimal Experimental Designs
// ============================================================================

/// Polynomial regression model expansion used by [`expand_design_model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DesignModel {
    /// Intercept plus main effects: `\[1, x_1, ..., x_k\]`.
    Linear,
    /// Intercept, main effects, and all two-factor interactions `x_i x_j` ($i < j$).
    Interaction,
    /// Full second-order response-surface model: intercept, main effects, interactions, and squares `x_i^2`.
    #[default]
    Quadratic,
}

/// Expand an $N_c \times k$ factor candidate matrix into its polynomial model matrix $X_{\mathrm{cand}}$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `factors` has 0 rows or 0 columns, or
/// [`SoError::NonFiniteInput`] on non-finite entries.
pub fn expand_design_model(factors: MatRef<'_, f64>, model: DesignModel) -> SoResult<Mat<f64>> {
    let n = factors.nrows();
    let k = factors.ncols();
    if n == 0 || k == 0 {
        return Err(SoError::InvalidInput(
            "expand_design_model: factors matrix must be non-empty".to_owned(),
        ));
    }
    validate_finite_mat("factors", factors)?;

    let n_inter = match model {
        DesignModel::Linear => 0,
        DesignModel::Interaction | DesignModel::Quadratic => k * (k - 1) / 2,
    };
    let n_quad = match model {
        DesignModel::Quadratic => k,
        DesignModel::Linear | DesignModel::Interaction => 0,
    };
    let p = 1 + k + n_inter + n_quad;
    let mut out = Mat::<f64>::zeros(n, p);

    for i in 0..n {
        let mut col = 0usize;
        out[(i, col)] = 1.0;
        col += 1;
        for j in 0..k {
            out[(i, col)] = factors[(i, j)];
            col += 1;
        }
        if matches!(model, DesignModel::Interaction | DesignModel::Quadratic) {
            for a in 0..k {
                for b in (a + 1)..k {
                    out[(i, col)] = factors[(i, a)] * factors[(i, b)];
                    col += 1;
                }
            }
        }
        if matches!(model, DesignModel::Quadratic) {
            for j in 0..k {
                let v = factors[(i, j)];
                out[(i, col)] = v * v;
                col += 1;
            }
        }
    }
    Ok(out)
}

/// Alphabetic optimality criterion for [`optimal_design`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimalityCriterion {
    /// D-optimality: maximize $\ln \det(X^\top X)$.
    #[default]
    D,
    /// A-optimality: minimize $\operatorname{tr}((X^\top X)^{-1})$.
    A,
    /// I-optimality (average prediction variance): minimize $\operatorname{tr}(M_{\mathrm{int}} (X^\top X)^{-1})$.
    I,
}

/// Configuration for Fedorov row-exchange [`optimal_design`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OptimalDesignConfig {
    /// Number of design runs $n \ge p$ to select (with candidate replication allowed).
    pub n_runs: usize,
    /// Optimality criterion (`D`, `A`, or `I`).
    pub criterion: OptimalityCriterion,
    /// Number of deterministic multi-start restarts (default `16`).
    pub n_starts: usize,
    /// Maximum Fedorov exchange passes per restart (default `200`).
    pub max_iter: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl OptimalDesignConfig {
    /// Construct a configuration for `n_runs` with sensible defaults (`D`, `16` starts, `200` iters).
    #[must_use]
    pub const fn new(n_runs: usize) -> Self {
        Self {
            n_runs,
            criterion: OptimalityCriterion::D,
            n_starts: 16,
            max_iter: 200,
            seed: 42,
        }
    }

    /// Set the optimality criterion.
    #[must_use]
    pub const fn with_criterion(mut self, criterion: OptimalityCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    /// Set number of random restarts.
    #[must_use]
    pub const fn with_n_starts(mut self, n_starts: usize) -> Self {
        self.n_starts = n_starts;
        self
    }

    /// Set maximum exchange passes per restart.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Optimal experimental design result returned by [`optimal_design`].
#[derive(Debug, Clone, PartialEq)]
pub struct OptimalDesignResult {
    /// Indices into the candidate matrix rows selected for the optimal design (length `n_runs`).
    pub selected_indices: Vec<usize>,
    /// Selected $n \times p$ design model matrix $X$.
    pub design: Mat<f64>,
    /// Information matrix $M = X^\top X$ ($p \times p$).
    pub info_matrix: Mat<f64>,
    /// Normalized D-efficiency $\frac{1}{n} \exp(\frac{1}{p}\ln\det M)$.
    pub d_eff: f64,
    /// Normalized A-efficiency $\frac{p}{n \operatorname{tr}(M^{-1})}$.
    pub a_eff: f64,
    /// G-efficiency $\frac{p}{\max_c n\, z_c^\top M^{-1} z_c}$ over the candidate set.
    pub g_eff: f64,
    /// I-optimality criterion $\operatorname{tr}(M_{\mathrm{int}} M^{-1})$.
    pub i_crit: f64,
    /// Log-determinant $\ln\det(X^\top X)$.
    pub log_det: f64,
    /// Trace of inverse information matrix $\operatorname{tr}((X^\top X)^{-1})$.
    pub trace_inv: f64,
    /// Number of exchange passes performed by the winning restart.
    pub iterations: usize,
}

/// Compute $M = X^\top X$ for a subset of candidate row indices.
fn info_from_indices(candidates: MatRef<'_, f64>, indices: &[usize]) -> Mat<f64> {
    let p = candidates.ncols();
    let mut m = Mat::<f64>::zeros(p, p);
    for &idx in indices {
        for r in 0..p {
            let xr = candidates[(idx, r)];
            for c in r..p {
                m[(r, c)] += xr * candidates[(idx, c)];
            }
        }
    }
    for r in 0..p {
        for c in (r + 1)..p {
            m[(c, r)] = m[(r, c)];
        }
    }
    m
}

/// Non-singular greedy pivoted Gram–Schmidt initialization of `n_runs` indices from `candidates`.
fn initialize_nonsingular_design(
    candidates: MatRef<'_, f64>,
    n_runs: usize,
    rng: &mut SoRng,
) -> SoResult<Vec<usize>> {
    let n_cand = candidates.nrows();
    let p = candidates.ncols();
    let mut selected = Vec::with_capacity(n_runs);

    // Draw a random starting candidate with non-zero norm.
    let mut first = rng.gen_range_usize(n_cand)?;
    let mut norm2 = 0.0_f64;
    for j in 0..p {
        norm2 += candidates[(first, j)].powi(2);
    }
    if norm2 <= 1e-24 {
        for c in 0..n_cand {
            let mut s = 0.0_f64;
            for j in 0..p {
                s += candidates[(c, j)].powi(2);
            }
            if s > norm2 {
                norm2 = s;
                first = c;
            }
        }
    }
    if norm2 <= 1e-24 {
        return Err(SoError::SingularMatrix(
            "optimal_design: all candidate rows are zero".to_owned(),
        ));
    }
    selected.push(first);

    // Maintain orthonormal basis Q of selected rows in R^p (up to p vectors).
    let inv_norm = 1.0 / norm2.sqrt();
    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(p);
    q_basis.push((0..p).map(|j| candidates[(first, j)] * inv_norm).collect());

    let mut proj_buf = vec![0.0_f64; p];
    for _ in 1..p {
        let mut best_c = 0usize;
        let mut best_res = -1.0_f64;
        for c in 0..n_cand {
            for (j, slot) in proj_buf.iter_mut().enumerate() {
                *slot = candidates[(c, j)];
            }
            for qv in &q_basis {
                let mut dot = 0.0_f64;
                for j in 0..p {
                    dot += proj_buf[j] * qv[j];
                }
                for j in 0..p {
                    proj_buf[j] -= dot * qv[j];
                }
            }
            let mut res2 = 0.0_f64;
            for &val in &proj_buf {
                res2 += val * val;
            }
            if res2 > best_res {
                best_res = res2;
                best_c = c;
            }
        }
        if best_res <= 1e-20 {
            return Err(SoError::SingularMatrix(
                "optimal_design: candidate matrix is rank-deficient (rank < p)".to_owned(),
            ));
        }
        selected.push(best_c);
        // Recompute orthogonalized vector for best_c and normalize.
        for (j, slot) in proj_buf.iter_mut().enumerate() {
            *slot = candidates[(best_c, j)];
        }
        for qv in &q_basis {
            let mut dot = 0.0_f64;
            for j in 0..p {
                dot += proj_buf[j] * qv[j];
            }
            for j in 0..p {
                proj_buf[j] -= dot * qv[j];
            }
        }
        let mut n2 = 0.0_f64;
        for &val in &proj_buf {
            n2 += val * val;
        }
        let inv = 1.0 / n2.sqrt();
        q_basis.push(proj_buf.iter().map(|&v| v * inv).collect());
    }

    for _ in p..n_runs {
        selected.push(rng.gen_range_usize(n_cand)?);
    }
    Ok(selected)
}

/// Evaluate one multi-start Fedorov exchange run using the unified singularity-free Rank-2
/// Woodbury update (exact at both saturated $n = p$ and $n > p$, zero `1 - d_x` division).
struct FedorovRun {
    indices: Vec<usize>,
    info: Mat<f64>,
    inv: Mat<f64>,
    log_det: f64,
    objective: f64,
    iterations: usize,
}

fn run_fedorov_single(
    candidates: MatRef<'_, f64>,
    l_mat: Option<MatRef<'_, f64>>,
    config: &OptimalDesignConfig,
    rng: &mut SoRng,
) -> SoResult<FedorovRun> {
    let n_cand = candidates.nrows();
    let p = candidates.ncols();
    let n = config.n_runs;

    let mut indices = initialize_nonsingular_design(candidates, n, rng)?;
    let mut info = info_from_indices(candidates, &indices);
    let mut chol = EquilibratedCholesky::factor_strict(info.as_ref(), "optimal_design init")?;
    let mut v_mat = chol.inverse()?;

    let mut swaps_since_refactor = 0usize;
    let mut iterations = 0usize;

    let mut x_row = vec![0.0_f64; p];
    let mut lu_buf = vec![0.0_f64; p];

    for pass in 1..=config.max_iter {
        iterations = pass;
        let mut improved_in_pass = false;

        // Precompute W_cand = X_cand * V (N_c x p) and d_{z,c} = z_c^T v_c.
        let mut w_cand = mat_mul(candidates, v_mat.as_ref())?;
        let mut d_z = vec![0.0_f64; n_cand];
        for (c, dz_slot) in d_z.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for j in 0..p {
                s += candidates[(c, j)] * w_cand[(c, j)];
            }
            *dz_slot = s;
        }

        // For A/I-optimality, precompute q_{z,c} = v_c^T L v_c.
        let mut q_z = if config.criterion != OptimalityCriterion::D {
            let mut qv = vec![0.0_f64; n_cand];
            if let Some(lm) = l_mat {
                let wl = mat_mul(w_cand.as_ref(), lm)?;
                for (c, slot) in qv.iter_mut().enumerate() {
                    let mut s = 0.0_f64;
                    for j in 0..p {
                        s += w_cand[(c, j)] * wl[(c, j)];
                    }
                    *slot = s;
                }
            } else {
                for (c, slot) in qv.iter_mut().enumerate() {
                    let mut s = 0.0_f64;
                    for j in 0..p {
                        let wv = w_cand[(c, j)];
                        s += wv * wv;
                    }
                    *slot = s;
                }
            }
            qv
        } else {
            Vec::new()
        };

        for i in 0..n {
            let cur_idx = indices[i];
            for (j, slot) in x_row.iter_mut().enumerate() {
                *slot = candidates[(cur_idx, j)];
            }
            let u = mat_vec_mul(v_mat.as_ref(), &x_row)?;
            let mut d_x = 0.0_f64;
            for j in 0..p {
                d_x += x_row[j] * u[j];
            }
            let d_xz = mat_vec_mul(w_cand.as_ref(), &x_row)?;

            let (q_x, q_xz) = if config.criterion != OptimalityCriterion::D {
                if let Some(lm) = l_mat {
                    let lu = mat_vec_mul(lm, &u)?;
                    lu_buf.copy_from_slice(&lu);
                } else {
                    lu_buf.copy_from_slice(&u);
                }
                let mut qx = 0.0_f64;
                for j in 0..p {
                    qx += u[j] * lu_buf[j];
                }
                let qxz = mat_vec_mul(w_cand.as_ref(), &lu_buf)?;
                (qx, qxz)
            } else {
                (0.0, Vec::new())
            };

            let mut best_c: Option<usize> = None;
            let mut best_gain = 1e-12_f64;
            let mut best_denom = 1.0_f64;

            for c in 0..n_cand {
                if c == cur_idx {
                    continue;
                }
                let dzc = d_z[c];
                let dxzc = d_xz[c];
                let delta_d = dzc - d_x + dxzc * dxzc - d_x * dzc;
                let denom = 1.0 + delta_d;
                if denom <= 1e-9 {
                    continue;
                }
                let gain = match config.criterion {
                    OptimalityCriterion::D => delta_d,
                    OptimalityCriterion::A | OptimalityCriterion::I => {
                        let num = (1.0 - d_x) * q_z[c] + 2.0 * dxzc * q_xz[c] - (1.0 + dzc) * q_x;
                        num / denom
                    }
                };
                if gain > best_gain {
                    best_gain = gain;
                    best_c = Some(c);
                    best_denom = denom;
                }
            }

            if let Some(c_star) = best_c {
                improved_in_pass = true;
                let dzc = d_z[c_star];
                let dxzc = d_xz[c_star];
                let inv_d = 1.0 / best_denom;
                let c_uu = -(1.0 + dzc) * inv_d;
                let c_uv = dxzc * inv_d;
                let c_vv = (1.0 - d_x) * inv_d;

                let vc: Vec<f64> = (0..p).map(|j| w_cand[(c_star, j)]).collect();
                for r in 0..p {
                    let ur = u[r];
                    let vr = vc[r];
                    for col in r..p {
                        let uc = u[col];
                        let vc_col = vc[col];
                        let delta_v =
                            c_uu * ur * uc + c_uv * (ur * vc_col + vr * uc) + c_vv * vr * vc_col;
                        v_mat[(r, col)] -= delta_v;
                        v_mat[(col, r)] = v_mat[(r, col)];
                    }
                }
                indices[i] = c_star;
                swaps_since_refactor += 1;

                if swaps_since_refactor >= 32 {
                    info = info_from_indices(candidates, &indices);
                    chol = EquilibratedCholesky::factor_strict(
                        info.as_ref(),
                        "optimal_design refact",
                    )?;
                    v_mat = chol.inverse()?;
                    swaps_since_refactor = 0;
                } else {
                    symmetrize(&mut v_mat)?;
                }

                // Refresh cached W_cand, d_z, q_z after swap so subsequent rows see exact V'.
                w_cand = mat_mul(candidates, v_mat.as_ref())?;
                for (c, dz_slot) in d_z.iter_mut().enumerate() {
                    let mut s = 0.0_f64;
                    for j in 0..p {
                        s += candidates[(c, j)] * w_cand[(c, j)];
                    }
                    *dz_slot = s;
                }
                if config.criterion != OptimalityCriterion::D {
                    if let Some(lm) = l_mat {
                        let wl = mat_mul(w_cand.as_ref(), lm)?;
                        for (c, slot) in q_z.iter_mut().enumerate() {
                            let mut s = 0.0_f64;
                            for j in 0..p {
                                s += w_cand[(c, j)] * wl[(c, j)];
                            }
                            *slot = s;
                        }
                    } else {
                        for (c, slot) in q_z.iter_mut().enumerate() {
                            let mut s = 0.0_f64;
                            for j in 0..p {
                                let wv = w_cand[(c, j)];
                                s += wv * wv;
                            }
                            *slot = s;
                        }
                    }
                }
            }
        }

        if !improved_in_pass {
            break;
        }
    }

    // Exact final refactorization for zero drift.
    info = info_from_indices(candidates, &indices);
    chol = EquilibratedCholesky::factor_strict(info.as_ref(), "optimal_design final")?;
    let log_det = chol.log_det();
    let inv = chol.inverse()?;

    let objective = match config.criterion {
        OptimalityCriterion::D => log_det,
        OptimalityCriterion::A => {
            let mut tr = NeumaierSum::new();
            for j in 0..p {
                tr.add(inv[(j, j)]);
            }
            -tr.sum()
        }
        OptimalityCriterion::I => {
            let mut tr = NeumaierSum::new();
            if let Some(lm) = l_mat {
                for r in 0..p {
                    for c in 0..p {
                        tr.add(lm[(r, c)] * inv[(c, r)]);
                    }
                }
            }
            -tr.sum()
        }
    };

    Ok(FedorovRun {
        indices,
        info,
        inv,
        log_det,
        objective,
        iterations,
    })
}

/// Construct a D-, A-, or I-optimal experimental design via multi-start Fedorov row-exchange
/// over candidate model matrix `candidates` ($N_c \times p$), matching `AlgDesign::optFederov`.
///
/// Uses the unified singularity-free Rank-2 Woodbury update (exact at both saturated
/// $n = p$ and $n > p$ with zero division by $1 - d_x$). When `moment_matrix` is `None`,
/// uses the discrete candidate moment matrix $M_{\mathrm{int}} = \frac{1}{N_c} X_{\mathrm{cand}}^\top X_{\mathrm{cand}}$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `candidates` is empty, `n_runs < p`, `n_starts == 0`,
/// `max_iter == 0`, [`SoError::DimensionMismatch`] if `moment_matrix` is not $p \times p$,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::SingularMatrix`] if
/// `candidates` is rank-deficient.
pub fn optimal_design(
    candidates: MatRef<'_, f64>,
    config: &OptimalDesignConfig,
    moment_matrix: Option<MatRef<'_, f64>>,
) -> SoResult<OptimalDesignResult> {
    let n_cand = candidates.nrows();
    let p = candidates.ncols();
    if n_cand == 0 || p == 0 {
        return Err(SoError::InvalidInput(
            "optimal_design: candidates matrix must be non-empty".to_owned(),
        ));
    }
    validate_finite_mat("candidates", candidates)?;
    if config.n_runs < p {
        return Err(SoError::InvalidInput(format!(
            "optimal_design: n_runs ({}) must be >= model columns p ({p})",
            config.n_runs
        )));
    }
    if config.n_starts == 0 || config.max_iter == 0 {
        return Err(SoError::InvalidInput(
            "optimal_design: n_starts and max_iter must be >= 1".to_owned(),
        ));
    }

    // Prepare I-optimality moment matrix (always computed so `i_crit` is reported accurately).
    let m_int = match moment_matrix {
        Some(mm) => {
            if mm.nrows() != p || mm.ncols() != p {
                return Err(SoError::DimensionMismatch {
                    context: "optimal_design moment_matrix".to_owned(),
                    expected: p,
                    actual: mm.nrows(),
                });
            }
            validate_finite_mat("moment_matrix", mm)?;
            let mut owned = mm.to_owned_mat();
            symmetrize(&mut owned)?;
            owned
        }
        None => {
            let inv_nc = 1.0 / (n_cand as f64);
            let mut mm = Mat::<f64>::zeros(p, p);
            for r in 0..p {
                for c in r..p {
                    let mut s = NeumaierSum::new();
                    for i in 0..n_cand {
                        s.add(candidates[(i, r)] * candidates[(i, c)]);
                    }
                    let v = s.sum() * inv_nc;
                    mm[(r, c)] = v;
                    mm[(c, r)] = v;
                }
            }
            mm
        }
    };

    let l_opt = if config.criterion == OptimalityCriterion::I {
        Some(m_int.as_ref())
    } else {
        None
    };

    let streams = SoRng::seed(config.seed).split_streams(config.n_starts);
    let runs: Vec<SoResult<FedorovRun>> = streams
        .into_par_iter()
        .map(|mut rng| run_fedorov_single(candidates, l_opt, config, &mut rng))
        .collect();

    let mut best: Option<FedorovRun> = None;
    for res in runs {
        let run = res?;
        if best.as_ref().is_none_or(|b| run.objective > b.objective) {
            best = Some(run);
        }
    }
    let Some(best_run) = best else {
        return Err(SoError::SingularMatrix(
            "optimal_design: no valid design restart succeeded".to_owned(),
        ));
    };

    let nf = config.n_runs as f64;
    let pf = p as f64;
    let mut tr_v = NeumaierSum::new();
    for j in 0..p {
        tr_v.add(best_run.inv[(j, j)]);
    }
    let trace_inv = tr_v.sum();

    let mut i_acc = NeumaierSum::new();
    for r in 0..p {
        for c in 0..p {
            i_acc.add(m_int[(r, c)] * best_run.inv[(c, r)]);
        }
    }
    let i_crit = i_acc.sum();

    let w_cand = mat_mul(candidates, best_run.inv.as_ref())?;
    let mut max_dz = 0.0_f64;
    for c in 0..n_cand {
        let mut s = 0.0_f64;
        for j in 0..p {
            s += candidates[(c, j)] * w_cand[(c, j)];
        }
        if s > max_dz {
            max_dz = s;
        }
    }

    let d_eff = (best_run.log_det / pf).exp() / nf;
    let a_eff = if trace_inv > 0.0 {
        pf / (nf * trace_inv)
    } else {
        0.0
    };
    let g_eff = if max_dz > 0.0 {
        pf / (nf * max_dz)
    } else {
        0.0
    };

    let design = Mat::from_fn(config.n_runs, p, |i, j| {
        candidates[(best_run.indices[i], j)]
    });

    Ok(OptimalDesignResult {
        selected_indices: best_run.indices,
        design,
        info_matrix: best_run.info,
        d_eff,
        a_eff,
        g_eff,
        i_crit,
        log_det: best_run.log_det,
        trace_inv,
        iterations: best_run.iterations,
    })
}
