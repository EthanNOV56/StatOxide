//! Quasi-Monte Carlo (QMC) low-discrepancy engines, discrepancy diagnostics, randomized
//! QMC numerical integration, and Saltelli/Jansen Sobol global sensitivity indices.
//!
//! Includes:
//! - [`SobolSequence`]: Joe & Kuo (`new-joe-kuo-6.21201`) direction numbers up to $d = 128$
//!   matching `scipy.stats.qmc.Sobol` bitwise, $O(1)$ Gray-code generation, and Burley
//!   (2020) hash-based $O(1)$ `u32` Laine–Karras Owen scrambling (`SobolScramble::Owen`).
//! - [`HaltonSequence`]: first 128 prime bases with optional Faure (1992) or stateless Owen
//!   digit scrambling.
//! - [`LatinHypercube`]: centered, random, and Morris–Mitchell $\phi_{15}$ maximin-optimized
//!   Latin Hypercube designs.
//! - [`qmc_scale`], [`centered_discrepancy`], [`qmc_integrate`], and
//!   [`sobol_sensitivity_indices`].

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, validate_finite_slice};
use so_dist::{ContinuousDist, StudentT};
use so_linalg::{Mat, MatRef, validate_finite_mat};
use so_special::{NeumaierSum, logsumexp};

use crate::descriptive::validate_alpha;

/// Maximum supported dimension for [`SobolSequence`] and [`HaltonSequence`].
pub const MAX_QMC_DIM: usize = 128;

/// Maximum supported input dimension for [`sobol_sensitivity_indices`] ($2d \le 128$).
pub const MAX_SOBOL_SENSITIVITY_DIM: usize = 64;

/// First 127 Joe & Kuo (`new-joe-kuo-6.21201`) direction-number rows for dimensions `2..=128`
/// stored as `(s, a, m_init[..10])` (matching `scipy/stats/_sobol_direction_numbers.npz` to
/// exact `0.0` error).
const SOBOL_DIR_TABLE: [(u8, u32, [u32; 10]); 127] = [
    (1, 0, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    (2, 1, [1, 3, 0, 0, 0, 0, 0, 0, 0, 0]),
    (3, 1, [1, 3, 1, 0, 0, 0, 0, 0, 0, 0]),
    (3, 2, [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
    (4, 1, [1, 1, 3, 3, 0, 0, 0, 0, 0, 0]),
    (4, 4, [1, 3, 5, 13, 0, 0, 0, 0, 0, 0]),
    (5, 2, [1, 1, 5, 5, 17, 0, 0, 0, 0, 0]),
    (5, 4, [1, 1, 5, 5, 5, 0, 0, 0, 0, 0]),
    (5, 7, [1, 1, 7, 11, 19, 0, 0, 0, 0, 0]),
    (5, 11, [1, 1, 5, 1, 1, 0, 0, 0, 0, 0]),
    (5, 13, [1, 1, 1, 3, 11, 0, 0, 0, 0, 0]),
    (5, 14, [1, 3, 5, 5, 31, 0, 0, 0, 0, 0]),
    (6, 1, [1, 3, 3, 9, 7, 49, 0, 0, 0, 0]),
    (6, 13, [1, 1, 1, 15, 21, 21, 0, 0, 0, 0]),
    (6, 16, [1, 3, 1, 13, 27, 49, 0, 0, 0, 0]),
    (6, 19, [1, 1, 1, 15, 7, 5, 0, 0, 0, 0]),
    (6, 22, [1, 3, 1, 15, 13, 25, 0, 0, 0, 0]),
    (6, 25, [1, 1, 5, 5, 19, 61, 0, 0, 0, 0]),
    (7, 1, [1, 3, 7, 11, 23, 15, 103, 0, 0, 0]),
    (7, 4, [1, 3, 7, 13, 13, 15, 69, 0, 0, 0]),
    (7, 7, [1, 1, 3, 13, 7, 35, 63, 0, 0, 0]),
    (7, 8, [1, 3, 5, 9, 1, 25, 53, 0, 0, 0]),
    (7, 14, [1, 3, 1, 13, 9, 35, 107, 0, 0, 0]),
    (7, 19, [1, 3, 1, 5, 27, 61, 31, 0, 0, 0]),
    (7, 21, [1, 1, 5, 11, 19, 41, 61, 0, 0, 0]),
    (7, 28, [1, 3, 5, 3, 3, 13, 69, 0, 0, 0]),
    (7, 31, [1, 1, 7, 13, 1, 19, 1, 0, 0, 0]),
    (7, 32, [1, 3, 7, 5, 13, 19, 59, 0, 0, 0]),
    (7, 37, [1, 1, 3, 9, 25, 29, 41, 0, 0, 0]),
    (7, 41, [1, 3, 5, 13, 23, 1, 55, 0, 0, 0]),
    (7, 42, [1, 3, 7, 3, 13, 59, 17, 0, 0, 0]),
    (7, 50, [1, 3, 1, 3, 5, 53, 69, 0, 0, 0]),
    (7, 55, [1, 1, 5, 5, 23, 33, 13, 0, 0, 0]),
    (7, 56, [1, 1, 7, 7, 1, 61, 123, 0, 0, 0]),
    (7, 59, [1, 1, 7, 9, 13, 61, 49, 0, 0, 0]),
    (7, 62, [1, 3, 3, 5, 3, 55, 33, 0, 0, 0]),
    (8, 14, [1, 3, 1, 15, 31, 13, 49, 245, 0, 0]),
    (8, 21, [1, 3, 5, 15, 31, 59, 63, 97, 0, 0]),
    (8, 22, [1, 3, 1, 11, 11, 11, 77, 249, 0, 0]),
    (8, 38, [1, 3, 1, 11, 27, 43, 71, 9, 0, 0]),
    (8, 47, [1, 1, 7, 15, 21, 11, 81, 45, 0, 0]),
    (8, 49, [1, 3, 7, 3, 25, 31, 65, 79, 0, 0]),
    (8, 50, [1, 3, 1, 1, 19, 11, 3, 205, 0, 0]),
    (8, 52, [1, 1, 5, 9, 19, 21, 29, 157, 0, 0]),
    (8, 56, [1, 3, 7, 11, 1, 33, 89, 185, 0, 0]),
    (8, 67, [1, 3, 3, 3, 15, 9, 79, 71, 0, 0]),
    (8, 70, [1, 3, 7, 11, 15, 39, 119, 27, 0, 0]),
    (8, 84, [1, 1, 3, 1, 11, 31, 97, 225, 0, 0]),
    (8, 97, [1, 1, 1, 3, 23, 43, 57, 177, 0, 0]),
    (8, 103, [1, 3, 7, 7, 17, 17, 37, 71, 0, 0]),
    (8, 115, [1, 3, 1, 5, 27, 63, 123, 213, 0, 0]),
    (8, 122, [1, 1, 3, 5, 11, 43, 53, 133, 0, 0]),
    (9, 8, [1, 3, 5, 5, 29, 17, 47, 173, 479, 0]),
    (9, 13, [1, 3, 3, 11, 3, 1, 109, 9, 69, 0]),
    (9, 16, [1, 1, 1, 5, 17, 39, 23, 5, 343, 0]),
    (9, 22, [1, 3, 1, 5, 25, 15, 31, 103, 499, 0]),
    (9, 25, [1, 1, 1, 11, 11, 17, 63, 105, 183, 0]),
    (9, 44, [1, 1, 5, 11, 9, 29, 97, 231, 363, 0]),
    (9, 47, [1, 1, 5, 15, 19, 45, 41, 7, 383, 0]),
    (9, 52, [1, 3, 7, 7, 31, 19, 83, 137, 221, 0]),
    (9, 55, [1, 1, 1, 3, 23, 15, 111, 223, 83, 0]),
    (9, 59, [1, 1, 5, 13, 31, 15, 55, 25, 161, 0]),
    (9, 62, [1, 1, 3, 13, 25, 47, 39, 87, 257, 0]),
    (9, 67, [1, 1, 1, 11, 21, 53, 125, 249, 293, 0]),
    (9, 74, [1, 1, 7, 11, 11, 7, 57, 79, 323, 0]),
    (9, 81, [1, 1, 5, 5, 17, 13, 81, 3, 131, 0]),
    (9, 82, [1, 1, 7, 13, 23, 7, 65, 251, 475, 0]),
    (9, 87, [1, 3, 5, 1, 9, 43, 3, 149, 11, 0]),
    (9, 91, [1, 1, 3, 13, 31, 13, 13, 255, 487, 0]),
    (9, 94, [1, 3, 3, 1, 5, 63, 89, 91, 127, 0]),
    (9, 103, [1, 1, 3, 3, 1, 19, 123, 127, 237, 0]),
    (9, 104, [1, 1, 5, 7, 23, 31, 37, 243, 289, 0]),
    (9, 109, [1, 1, 5, 11, 17, 53, 117, 183, 491, 0]),
    (9, 122, [1, 1, 1, 5, 1, 13, 13, 209, 345, 0]),
    (9, 124, [1, 1, 3, 15, 1, 57, 115, 7, 33, 0]),
    (9, 137, [1, 3, 1, 11, 7, 43, 81, 207, 175, 0]),
    (9, 138, [1, 3, 1, 1, 15, 27, 63, 255, 49, 0]),
    (9, 143, [1, 3, 5, 3, 27, 61, 105, 171, 305, 0]),
    (9, 145, [1, 1, 5, 3, 1, 3, 57, 249, 149, 0]),
    (9, 152, [1, 1, 3, 5, 5, 57, 15, 13, 159, 0]),
    (9, 157, [1, 1, 1, 11, 7, 11, 105, 141, 225, 0]),
    (9, 167, [1, 3, 3, 5, 27, 59, 121, 101, 271, 0]),
    (9, 173, [1, 3, 5, 9, 11, 49, 51, 59, 115, 0]),
    (9, 176, [1, 1, 7, 1, 23, 45, 125, 71, 419, 0]),
    (9, 181, [1, 1, 3, 5, 23, 5, 105, 109, 75, 0]),
    (9, 182, [1, 1, 7, 15, 7, 11, 67, 121, 453, 0]),
    (9, 185, [1, 3, 7, 3, 9, 13, 31, 27, 449, 0]),
    (9, 191, [1, 3, 1, 15, 19, 39, 39, 89, 15, 0]),
    (9, 194, [1, 1, 1, 1, 1, 33, 73, 145, 379, 0]),
    (9, 199, [1, 3, 1, 15, 15, 43, 29, 13, 483, 0]),
    (9, 218, [1, 1, 7, 3, 19, 27, 85, 131, 431, 0]),
    (9, 220, [1, 3, 3, 3, 5, 35, 23, 195, 349, 0]),
    (9, 227, [1, 3, 3, 7, 9, 27, 39, 59, 297, 0]),
    (9, 229, [1, 1, 3, 9, 11, 17, 13, 241, 157, 0]),
    (9, 230, [1, 3, 7, 15, 25, 57, 33, 189, 213, 0]),
    (9, 234, [1, 1, 7, 1, 9, 55, 73, 83, 217, 0]),
    (9, 236, [1, 3, 3, 13, 19, 27, 23, 113, 249, 0]),
    (9, 241, [1, 3, 5, 3, 23, 43, 3, 253, 479, 0]),
    (9, 244, [1, 1, 5, 5, 11, 5, 45, 117, 217, 0]),
    (9, 253, [1, 3, 3, 7, 29, 37, 33, 123, 147, 0]),
    (10, 4, [1, 3, 1, 15, 5, 5, 37, 227, 223, 459]),
    (10, 13, [1, 1, 7, 5, 5, 39, 63, 255, 135, 487]),
    (10, 19, [1, 3, 1, 7, 9, 7, 87, 249, 217, 599]),
    (10, 22, [1, 1, 3, 13, 9, 47, 7, 225, 363, 247]),
    (10, 50, [1, 3, 7, 13, 19, 13, 9, 67, 9, 737]),
    (10, 55, [1, 3, 5, 5, 19, 59, 7, 41, 319, 677]),
    (10, 64, [1, 1, 5, 3, 31, 63, 15, 43, 207, 789]),
    (10, 69, [1, 1, 7, 9, 13, 39, 3, 47, 497, 169]),
    (10, 98, [1, 3, 1, 7, 21, 17, 97, 19, 415, 905]),
    (10, 107, [1, 3, 7, 1, 3, 31, 71, 111, 165, 127]),
    (10, 115, [1, 1, 5, 11, 1, 61, 83, 119, 203, 847]),
    (10, 121, [1, 3, 3, 13, 9, 61, 19, 97, 47, 35]),
    (10, 127, [1, 1, 7, 7, 15, 29, 63, 95, 417, 469]),
    (10, 134, [1, 3, 1, 9, 25, 9, 71, 57, 213, 385]),
    (10, 140, [1, 3, 5, 13, 31, 47, 101, 57, 39, 341]),
    (10, 145, [1, 1, 3, 3, 31, 57, 125, 173, 365, 551]),
    (10, 152, [1, 3, 7, 1, 13, 57, 67, 157, 451, 707]),
    (10, 158, [1, 1, 1, 7, 21, 13, 105, 89, 429, 965]),
    (10, 161, [1, 1, 5, 9, 17, 51, 45, 119, 157, 141]),
    (10, 171, [1, 3, 7, 7, 13, 45, 91, 9, 129, 741]),
    (10, 181, [1, 3, 7, 1, 23, 57, 67, 141, 151, 571]),
    (10, 194, [1, 1, 3, 11, 17, 47, 93, 107, 375, 157]),
    (10, 199, [1, 3, 3, 5, 11, 21, 43, 51, 169, 915]),
    (10, 203, [1, 1, 5, 3, 15, 55, 101, 67, 455, 625]),
    (10, 208, [1, 3, 5, 9, 1, 23, 29, 47, 345, 595]),
    (10, 227, [1, 3, 7, 7, 5, 49, 29, 155, 323, 589]),
    (10, 242, [1, 3, 3, 7, 5, 41, 127, 61, 261, 717]),
];

/// First 128 prime numbers for [`HaltonSequence`].
const PRIMES_128: [u32; 128] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307,
    311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421,
    431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547,
    557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659,
    661, 673, 677, 683, 691, 701, 709, 719,
];

const INV_2_POW_32: f64 = 1.0 / 4_294_967_296.0;

#[inline]
const fn splitmix64_hash(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Burley (2020) $O(1)$ hash-based Laine–Karras nested Owen scrambling in `u32`.
#[inline]
fn owen_scramble_u32(x: u32, tree_seed: u32, shift_seed: u32) -> f64 {
    let mut v = x.reverse_bits().wrapping_add(tree_seed);
    v ^= v.wrapping_mul(0x6c50_b47c);
    v ^= v.wrapping_mul(0xb82f_1e52);
    v ^= v.wrapping_mul(0xc7af_e638);
    v ^= v.wrapping_mul(0x8d22_f6e6);
    let scrambled = v.reverse_bits() ^ shift_seed;
    (scrambled as f64) * INV_2_POW_32
}

// ============================================================================
// 1. SobolSequence
// ============================================================================

/// Scrambling and randomization strategy for [`SobolSequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SobolScramble {
    /// Unscrambled deterministic Joe–Kuo Sobol sequence.
    #[default]
    None,
    /// Burley (2020) $O(1)$ Laine–Karras nested Owen scrambling preserving $(t, m, s)$-net
    /// stratification.
    Owen {
        /// Deterministic 64-bit RNG seed.
        seed: u64,
    },
    /// Per-dimension bitwise XOR digital shift.
    DigitalShift {
        /// Deterministic 64-bit RNG seed.
        seed: u64,
    },
    /// Per-dimension Cranley–Patterson modulo-1 shift.
    CranleyPatterson {
        /// Deterministic 64-bit RNG seed.
        seed: u64,
    },
}

/// High-dimensional Sobol low-discrepancy sequence generator ($1 \le d \le 128$) with
/// exact Joe & Kuo direction numbers, $O(1)$ Gray-code stepping, and optional Burley (2020)
/// Owen scrambling.
#[derive(Debug, Clone)]
pub struct SobolSequence {
    dim: usize,
    scramble: SobolScramble,
    v: Vec<[u32; 32]>,
    state: Vec<u32>,
    index: u64,
    tree_seeds: Vec<u32>,
    shift_seeds: Vec<u32>,
    cp_shifts: Vec<f64>,
}

impl SobolSequence {
    /// Construct a `dim`-dimensional Sobol generator ($1 \le \text{dim} \le 128$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or `dim > MAX_QMC_DIM`.
    pub fn new(dim: usize, scramble: SobolScramble) -> SoResult<Self> {
        if dim == 0 || dim > MAX_QMC_DIM {
            return Err(SoError::InvalidInput(format!(
                "SobolSequence requires 1 <= dim <= {MAX_QMC_DIM}, got {dim}"
            )));
        }

        let mut v = vec![[0_u32; 32]; dim];
        for (k, slot) in v[0].iter_mut().enumerate() {
            *slot = 1_u32 << (31 - k);
        }
        for j in 1..dim {
            let (s_u8, a, m_init) = SOBOL_DIR_TABLE[j - 1];
            let s = usize::from(s_u8);
            for k in 1..=s {
                v[j][k - 1] = m_init[k - 1] << (32 - k);
            }
            for k in (s + 1)..=32 {
                let mut val = v[j][k - 1 - s] ^ (v[j][k - 1 - s] >> s);
                for r in 1..s {
                    if ((a >> (s - 1 - r)) & 1) == 1 {
                        val ^= v[j][k - 1 - r];
                    }
                }
                v[j][k - 1] = val;
            }
        }

        let mut tree_seeds = Vec::new();
        let mut shift_seeds = Vec::new();
        let mut cp_shifts = Vec::new();
        match scramble {
            SobolScramble::None => {}
            SobolScramble::Owen { seed } => {
                let mut rng = SoRng::seed(seed);
                tree_seeds.reserve(dim);
                shift_seeds.reserve(dim);
                for _ in 0..dim {
                    tree_seeds.push(rng.next_u32());
                    shift_seeds.push(rng.next_u32());
                }
            }
            SobolScramble::DigitalShift { seed } => {
                let mut rng = SoRng::seed(seed);
                shift_seeds.reserve(dim);
                for _ in 0..dim {
                    shift_seeds.push(rng.next_u32());
                }
            }
            SobolScramble::CranleyPatterson { seed } => {
                let mut rng = SoRng::seed(seed);
                cp_shifts.reserve(dim);
                for _ in 0..dim {
                    cp_shifts.push(rng.next_f64());
                }
            }
        }

        Ok(Self {
            dim,
            scramble,
            v,
            state: vec![0_u32; dim],
            index: 0,
            tree_seeds,
            shift_seeds,
            cp_shifts,
        })
    }

    /// Ambient sequence dimension $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of points emitted so far.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }

    /// Reset the generator back to index `0`.
    pub fn reset(&mut self) {
        self.state.fill(0);
        self.index = 0;
    }

    /// Fast-forward the generator by `n` points in $O(d \log(t + n))$ time.
    pub fn fast_forward(&mut self, n: u64) {
        if n == 0 {
            return;
        }
        let target = self.index.saturating_add(n);
        self.index = target;
        if target == 0 {
            self.state.fill(0);
            return;
        }
        let gray = (target - 1) ^ ((target - 1) >> 1);
        for j in 0..self.dim {
            let mut acc = 0_u32;
            let mut g = gray;
            let mut bit = 0usize;
            while g != 0 && bit < 32 {
                if (g & 1) == 1 {
                    acc ^= self.v[j][bit];
                }
                g >>= 1;
                bit += 1;
            }
            self.state[j] = acc;
        }
    }

    #[inline]
    fn emit_coord(&self, j: usize) -> f64 {
        let x = self.state[j];
        match self.scramble {
            SobolScramble::None => (x as f64) * INV_2_POW_32,
            SobolScramble::Owen { .. } => {
                owen_scramble_u32(x, self.tree_seeds[j], self.shift_seeds[j])
            }
            SobolScramble::DigitalShift { .. } => ((x ^ self.shift_seeds[j]) as f64) * INV_2_POW_32,
            SobolScramble::CranleyPatterson { .. } => {
                let u = (x as f64) * INV_2_POW_32 + self.cp_shifts[j];
                if u >= 1.0 { u - 1.0 } else { u }
            }
        }
    }

    #[inline]
    fn advance_state(&mut self) {
        if self.index > 0 {
            let c = ((self.index - 1) as u32).trailing_ones() as usize;
            if c < 32 {
                for j in 0..self.dim {
                    self.state[j] ^= self.v[j][c];
                }
            }
        }
        self.index += 1;
    }

    /// Generate the next point in `\[0, 1)^d`.
    pub fn next_point(&mut self) -> Vec<f64> {
        self.advance_state();
        let mut out = Vec::with_capacity(self.dim);
        for j in 0..self.dim {
            out.push(self.emit_coord(j));
        }
        out
    }

    /// Generate `n` consecutive points into an $n \times d$ matrix.
    pub fn generate(&mut self, n: usize) -> Mat<f64> {
        let mut out = Mat::<f64>::zeros(n, self.dim);
        for row in 0..n {
            self.advance_state();
            for j in 0..self.dim {
                out[(row, j)] = self.emit_coord(j);
            }
        }
        out
    }

    /// Generate $2^m$ balanced net points into a $2^m \times d$ matrix ($m \le 24$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `m > 24`.
    pub fn generate_pow2(&mut self, m: u32) -> SoResult<Mat<f64>> {
        if m > 24 {
            return Err(SoError::InvalidInput(format!(
                "SobolSequence::generate_pow2 requires m <= 24, got {m}"
            )));
        }
        Ok(self.generate(1usize << m))
    }
}

// ============================================================================
// 2. HaltonSequence
// ============================================================================

/// Digit scrambling strategy for [`HaltonSequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum HaltonScramble {
    /// Unscrambled deterministic Halton sequence.
    #[default]
    None,
    /// Deterministic Faure (1992) recursive digit permutation.
    Faure,
    /// Stateless hash-seeded nested Owen digit permutation.
    Owen {
        /// Deterministic 64-bit RNG seed.
        seed: u64,
    },
}

/// Recursive Faure (1992) digit permutation of `0..base`.
fn faure_permutation(base: usize) -> Vec<u16> {
    if base <= 2 {
        return (0..base).map(|i| i as u16).collect();
    }
    if base.is_multiple_of(2) {
        let half = faure_permutation(base / 2);
        let mut out = Vec::with_capacity(base);
        for &v in &half {
            out.push(2 * v);
        }
        for &v in &half {
            out.push(2 * v + 1);
        }
        out
    } else {
        let prev = faure_permutation(base - 1);
        let mid = ((base - 1) / 2) as u16;
        let mut out = Vec::with_capacity(base);
        for (idx, &v) in prev.iter().enumerate() {
            if idx == (mid as usize) {
                out.push(mid);
            }
            out.push(if v >= mid { v + 1 } else { v });
        }
        out
    }
}

/// Stateless Owen digit permutation of `digit` in `0..base` keyed by `(seed, dim, depth, prefix)`.
fn owen_permute_digit(
    seed: u64,
    dim: usize,
    depth: usize,
    prefix: u64,
    base: usize,
    digit: usize,
) -> usize {
    let mut perm = [0_u16; 727];
    for (i, slot) in perm.iter_mut().take(base).enumerate() {
        *slot = i as u16;
    }
    let mut state = splitmix64_hash(
        seed ^ ((dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((depth as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
            ^ prefix.wrapping_mul(0x94D0_49BB_1331_11EB),
    );
    for i in (1..base).rev() {
        state = splitmix64_hash(state.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let j = (state as usize) % (i + 1);
        perm.swap(i, j);
    }
    usize::from(perm[digit])
}

/// Prime-base Halton low-discrepancy sequence generator ($1 \le d \le 128$) supporting
/// unscrambled, Faure (1992), and stateless nested Owen digit permutations.
#[derive(Debug, Clone)]
pub struct HaltonSequence {
    dim: usize,
    scramble: HaltonScramble,
    index: u64,
    faure_perms: Vec<Vec<u16>>,
}

impl HaltonSequence {
    /// Construct a `dim`-dimensional Halton generator ($1 \le \text{dim} \le 128$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or `dim > MAX_QMC_DIM`.
    pub fn new(dim: usize, scramble: HaltonScramble) -> SoResult<Self> {
        if dim == 0 || dim > MAX_QMC_DIM {
            return Err(SoError::InvalidInput(format!(
                "HaltonSequence requires 1 <= dim <= {MAX_QMC_DIM}, got {dim}"
            )));
        }
        let faure_perms = if matches!(scramble, HaltonScramble::Faure) {
            (0..dim)
                .map(|j| faure_permutation(PRIMES_128[j] as usize))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            dim,
            scramble,
            index: 0,
            faure_perms,
        })
    }

    /// Ambient sequence dimension $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Current sequence index.
    #[inline]
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }

    /// Reset sequence index back to `0`.
    pub fn reset(&mut self) {
        self.index = 0;
    }

    /// Fast-forward sequence index by `n`.
    pub fn fast_forward(&mut self, n: u64) {
        self.index = self.index.saturating_add(n);
    }

    fn radical_inverse(&self, dim: usize, mut n: u64) -> f64 {
        let base = u64::from(PRIMES_128[dim]);
        let base_usize = base as usize;
        let inv_base = 1.0 / (base as f64);
        let mut f = inv_base;
        let mut acc = 0.0_f64;
        let mut depth = 0usize;
        let mut prefix = 0_u64;

        match self.scramble {
            HaltonScramble::None => {
                while n > 0 {
                    let digit = (n % base) as usize;
                    acc += (digit as f64) * f;
                    n /= base;
                    f *= inv_base;
                }
            }
            HaltonScramble::Faure => {
                let perm = &self.faure_perms[dim];
                while n > 0 {
                    let digit = (n % base) as usize;
                    acc += f64::from(perm[digit]) * f;
                    n /= base;
                    f *= inv_base;
                }
            }
            HaltonScramble::Owen { seed } => {
                // Emit digits until contribution falls below binary64 precision.
                while f > f64::EPSILON * 0.25 {
                    let digit = (n % base) as usize;
                    let p_digit = owen_permute_digit(seed, dim, depth, prefix, base_usize, digit);
                    acc += (p_digit as f64) * f;
                    prefix = prefix.wrapping_mul(base).wrapping_add(digit as u64);
                    n /= base;
                    f *= inv_base;
                    depth += 1;
                }
            }
        }
        acc.clamp(0.0, 1.0 - f64::EPSILON)
    }

    /// Emit the next point in `\[0, 1)^d`.
    pub fn next_point(&mut self) -> Vec<f64> {
        let idx = self.index;
        self.index += 1;
        (0..self.dim)
            .map(|j| self.radical_inverse(j, idx))
            .collect()
    }

    /// Generate `n` consecutive Halton points into an $n \times d$ matrix.
    pub fn generate(&mut self, n: usize) -> Mat<f64> {
        let mut out = Mat::<f64>::zeros(n, self.dim);
        for row in 0..n {
            let idx = self.index;
            self.index += 1;
            for j in 0..self.dim {
                out[(row, j)] = self.radical_inverse(j, idx);
            }
        }
        out
    }
}

// ============================================================================
// 3. LatinHypercube
// ============================================================================

/// Sampling and space-filling optimization mode for [`LatinHypercube`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum LhsMode {
    /// Deterministic cell midpoints `(perm[i] + 0.5) / n`.
    Centered,
    /// Independent uniform jitter inside each stratified cell `(perm[i] + U) / n`.
    #[default]
    Random,
    /// Random LHS refined via Morris–Mitchell $\phi_{15}$ pairwise-distance column swaps.
    Maximin {
        /// Number of candidate swap iterations.
        iterations: usize,
    },
}

/// Latin Hypercube Sampler guaranteeing exact 1D marginal stratification across `n` bins.
#[derive(Debug, Clone)]
pub struct LatinHypercube {
    dim: usize,
    mode: LhsMode,
    rng: SoRng,
}

impl LatinHypercube {
    /// Construct a `dim`-dimensional Latin Hypercube sampler (`dim >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0`.
    pub fn new(dim: usize, mode: LhsMode, seed: u64) -> SoResult<Self> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "LatinHypercube requires dim >= 1".to_owned(),
            ));
        }
        Ok(Self {
            dim,
            mode,
            rng: SoRng::seed(seed),
        })
    }

    /// Ambient dimension $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Generate an $n \times d$ Latin Hypercube design in `\[0, 1)^d`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n == 0`.
    pub fn generate(&mut self, n: usize) -> SoResult<Mat<f64>> {
        if n == 0 {
            return Err(SoError::InvalidInput(
                "LatinHypercube::generate requires n >= 1".to_owned(),
            ));
        }
        let nf = n as f64;
        let mut pts = Mat::<f64>::zeros(n, self.dim);
        let mut perm: Vec<usize> = (0..n).collect();

        for j in 0..self.dim {
            self.rng.shuffle(&mut perm);
            for (row, &bin) in perm.iter().enumerate() {
                let jitter = match self.mode {
                    LhsMode::Centered => 0.5,
                    LhsMode::Random | LhsMode::Maximin { .. } => self.rng.next_f64(),
                };
                pts[(row, j)] = ((bin as f64) + jitter) / nf;
            }
        }

        if let LhsMode::Maximin { iterations } = self.mode
            && n >= 2
            && iterations > 0
        {
            const P_EXP: f64 = 15.0;
            let mut dist_sq = vec![0.0_f64; n * n];
            for a in 0..n {
                for b in (a + 1)..n {
                    let mut s = 0.0_f64;
                    for j in 0..self.dim {
                        let d = pts[(a, j)] - pts[(b, j)];
                        s += d * d;
                    }
                    dist_sq[a * n + b] = s;
                    dist_sq[b * n + a] = s;
                }
            }

            let pair_log_term = |d2: f64| -> f64 { -0.5 * P_EXP * d2.max(1e-30).ln() };

            let mut cur_logs = Vec::with_capacity(n * (n - 1) / 2);
            for a in 0..n {
                for b in (a + 1)..n {
                    cur_logs.push(pair_log_term(dist_sq[a * n + b]));
                }
            }
            let mut cur_obj = logsumexp(&cur_logs);

            let mut delta_a = vec![0.0_f64; n];
            let mut delta_b = vec![0.0_f64; n];

            for _ in 0..iterations {
                let col = self.rng.gen_range_usize(self.dim)?;
                let r1 = self.rng.gen_range_usize(n)?;
                let mut r2 = self.rng.gen_range_usize(n - 1)?;
                if r2 >= r1 {
                    r2 += 1;
                }
                let x1 = pts[(r1, col)];
                let x2 = pts[(r2, col)];

                // Evaluate candidate log-phi15 using updated distances on rows r1 and r2.
                for k in 0..n {
                    if k != r1 && k != r2 {
                        let xk = pts[(k, col)];
                        let old1 = (x1 - xk) * (x1 - xk);
                        let new1 = (x2 - xk) * (x2 - xk);
                        delta_a[k] = (dist_sq[r1 * n + k] - old1 + new1).max(0.0);

                        let old2 = (x2 - xk) * (x2 - xk);
                        let new2 = (x1 - xk) * (x1 - xk);
                        delta_b[k] = (dist_sq[r2 * n + k] - old2 + new2).max(0.0);
                    }
                }

                // Exact change in logsumexp: check via affected log-terms relative to cur_obj.
                let mut old_sum = 0.0_f64;
                let mut new_sum = 0.0_f64;
                for k in 0..n {
                    if k != r1 && k != r2 {
                        old_sum += (pair_log_term(dist_sq[r1 * n + k]) - cur_obj).exp();
                        old_sum += (pair_log_term(dist_sq[r2 * n + k]) - cur_obj).exp();
                        new_sum += (pair_log_term(delta_a[k]) - cur_obj).exp();
                        new_sum += (pair_log_term(delta_b[k]) - cur_obj).exp();
                    }
                }
                if new_sum < old_sum {
                    pts[(r1, col)] = x2;
                    pts[(r2, col)] = x1;
                    for k in 0..n {
                        if k != r1 && k != r2 {
                            dist_sq[r1 * n + k] = delta_a[k];
                            dist_sq[k * n + r1] = delta_a[k];
                            dist_sq[r2 * n + k] = delta_b[k];
                            dist_sq[k * n + r2] = delta_b[k];
                        }
                    }
                    let ratio = (1.0 + new_sum - old_sum).max(1e-300);
                    cur_obj += ratio.ln();
                }
            }
        }

        Ok(pts)
    }
}

// ============================================================================
// 4. QMC Utilities: Scaling & Centered Discrepancy
// ============================================================================

/// Affinely map points in `\[0, 1\]^d` onto the hyperrectangle $\prod_{j=1}^d \[\text{lower}_j, \text{upper}_j\]$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `lower.len() != points.ncols()` or
/// `upper.len() != points.ncols()`, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::InvalidInput`] if any `lower[j] >= upper[j]`.
pub fn qmc_scale(points: MatRef<'_, f64>, lower: &[f64], upper: &[f64]) -> SoResult<Mat<f64>> {
    let n = points.nrows();
    let d = points.ncols();
    if lower.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "qmc_scale lower".to_owned(),
            expected: d,
            actual: lower.len(),
        });
    }
    if upper.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "qmc_scale upper".to_owned(),
            expected: d,
            actual: upper.len(),
        });
    }
    validate_finite_mat("points", points)?;
    validate_finite_slice("lower", lower)?;
    validate_finite_slice("upper", upper)?;
    for j in 0..d {
        if lower[j] >= upper[j] {
            return Err(SoError::InvalidInput(format!(
                "qmc_scale requires lower[{j}] < upper[{j}], got [{}, {}]",
                lower[j], upper[j]
            )));
        }
    }
    let spans: Vec<f64> = lower
        .iter()
        .zip(upper.iter())
        .map(|(&lo, &hi)| hi - lo)
        .collect();
    Ok(Mat::from_fn(n, d, |i, j| {
        lower[j] + points[(i, j)] * spans[j]
    }))
}

/// Hickernell (1998) exact squared centered $L_2$-discrepancy $C_2^2(P)$ for points in
/// `\[0, 1\]^d` (matching `scipy.stats.qmc.discrepancy(sample, method="CD")`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `points.nrows() == 0`,
/// [`SoError::InvalidInput`] if `points.ncols() == 0` or any entry falls outside `\[0, 1\]`,
/// or [`SoError::NonFiniteInput`] on non-finite values.
pub fn centered_discrepancy(points: MatRef<'_, f64>) -> SoResult<f64> {
    let n = points.nrows();
    let d = points.ncols();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "centered_discrepancy".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if d == 0 {
        return Err(SoError::InvalidInput(
            "centered_discrepancy requires ncols >= 1".to_owned(),
        ));
    }
    validate_finite_mat("points", points)?;
    for i in 0..n {
        for j in 0..d {
            let v = points[(i, j)];
            if !(0.0..=1.0).contains(&v) {
                return Err(SoError::InvalidInput(format!(
                    "centered_discrepancy requires entries in [0, 1], got {v} at ({i}, {j})"
                )));
            }
        }
    }

    let nf = n as f64;
    let abs_half = Mat::from_fn(n, d, |i, j| (points[(i, j)] - 0.5).abs());

    let mut term1 = NeumaierSum::new();
    for i in 0..n {
        let mut prod = 1.0_f64;
        for j in 0..d {
            let a = abs_half[(i, j)];
            prod *= 1.0 + 0.5 * a - 0.5 * a * a;
        }
        term1.add(prod);
    }

    let mut term2 = NeumaierSum::new();
    for i in 0..n {
        let mut diag_prod = 1.0_f64;
        for j in 0..d {
            diag_prod *= 1.0 + abs_half[(i, j)];
        }
        term2.add(diag_prod);

        for k in (i + 1)..n {
            let mut prod = 1.0_f64;
            for j in 0..d {
                let a = abs_half[(i, j)];
                let b = abs_half[(k, j)];
                let diff = (points[(i, j)] - points[(k, j)]).abs();
                prod *= 1.0 + 0.5 * a + 0.5 * b - 0.5 * diff;
            }
            term2.add(2.0 * prod);
        }
    }

    let c2_sq =
        (13.0_f64 / 12.0_f64).powi(d as i32) - (2.0 / nf) * term1.sum() + term2.sum() / (nf * nf);
    Ok(c2_sq.max(0.0))
}

// ============================================================================
// 5. Randomized QMC Integration
// ============================================================================

/// Result of multi-scramble randomized QMC integration returned by [`qmc_integrate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QmcIntegrateResult {
    /// Mean integral estimate $\hat{I}$ across $R$ independent Owen-scrambled Sobol replicates.
    pub estimate: f64,
    /// Exact randomized QMC standard error $\sqrt{\frac{1}{R(R-1)} \sum (\hat{I}_r - \hat{I})^2}$.
    pub std_error: f64,
    /// Two-sided $(1 - \alpha)$ $t_{R-1}$ confidence interval.
    pub conf_int: ConfInt,
    /// Individual replicate integral estimates $\hat{I}_1, \dots, \hat{I}_R$.
    pub replicates: Vec<f64>,
    /// Number of Sobol points per replicate ($2^m$).
    pub n_points: usize,
    /// Number of independent Owen scrambles $R$.
    pub n_replicates: usize,
}

/// Integrate `f` over $\prod_{j=1}^d \[\text{lower}_j, \text{upper}_j\]$ via $R \ge 2$
/// parallel independent Owen-scrambled Sobol replicates of $N = 2^m$ points.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `lower` is empty, `lower.len() > MAX_QMC_DIM`,
/// `n_replicates < 2`, `n_points_pow2 > 22`, any `lower[j] >= upper[j]`, or `alpha` is
/// outside `(0, 1)`; [`SoError::DimensionMismatch`] if `lower.len() != upper.len()`; or
/// [`SoError::NumericalInstability`] if `f` produces non-finite values.
pub fn qmc_integrate<F>(
    f: F,
    lower: &[f64],
    upper: &[f64],
    n_points_pow2: u32,
    n_replicates: usize,
    alpha: f64,
    seed: u64,
) -> SoResult<QmcIntegrateResult>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    let d = lower.len();
    if d == 0 || d > MAX_QMC_DIM {
        return Err(SoError::InvalidInput(format!(
            "qmc_integrate requires 1 <= dim <= {MAX_QMC_DIM}, got {d}"
        )));
    }
    if upper.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "qmc_integrate upper".to_owned(),
            expected: d,
            actual: upper.len(),
        });
    }
    if n_replicates < 2 {
        return Err(SoError::InvalidInput(format!(
            "qmc_integrate requires n_replicates >= 2, got {n_replicates}"
        )));
    }
    if n_points_pow2 > 22 {
        return Err(SoError::InvalidInput(format!(
            "qmc_integrate requires n_points_pow2 <= 22, got {n_points_pow2}"
        )));
    }
    validate_finite_slice("lower", lower)?;
    validate_finite_slice("upper", upper)?;
    validate_alpha("alpha", alpha)?;

    let mut volume = 1.0_f64;
    let mut spans = Vec::with_capacity(d);
    for j in 0..d {
        if lower[j] >= upper[j] {
            return Err(SoError::InvalidInput(format!(
                "qmc_integrate requires lower[{j}] < upper[{j}]"
            )));
        }
        let span = upper[j] - lower[j];
        spans.push(span);
        volume *= span;
    }

    let n_points = 1usize << n_points_pow2;
    let streams = SoRng::seed(seed).split_streams(n_replicates);
    let rep_seeds: Vec<u64> = streams.iter().map(SoRng::seed_value).collect();

    let replicates: Vec<f64> = rep_seeds
        .par_iter()
        .map(|&r_seed| -> SoResult<f64> {
            let mut sobol = SobolSequence::new(d, SobolScramble::Owen { seed: r_seed })?;
            let mut acc = NeumaierSum::new();
            let mut pt = vec![0.0_f64; d];
            for _ in 0..n_points {
                sobol.advance_state();
                for (j, slot) in pt.iter_mut().enumerate() {
                    *slot = lower[j] + sobol.emit_coord(j) * spans[j];
                }
                let val = f(&pt);
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "qmc_integrate: integrand returned non-finite value".to_owned(),
                    ));
                }
                acc.add(val);
            }
            Ok(volume * (acc.sum() / (n_points as f64)))
        })
        .collect::<SoResult<Vec<_>>>()?;

    let rf = n_replicates as f64;
    let estimate = NeumaierSum::from_slice(&replicates).sum() / rf;
    let mut ss = NeumaierSum::new();
    for &ir in &replicates {
        let diff = ir - estimate;
        ss.add(diff * diff);
    }
    let std_error = (ss.sum() / (rf * (rf - 1.0))).max(0.0).sqrt();
    let t_crit = StudentT::new(rf - 1.0)?.isf(0.5 * alpha);
    let hw = t_crit * std_error;
    let conf_int = ConfInt::new(estimate - hw, estimate + hw, 1.0 - alpha)?;

    Ok(QmcIntegrateResult {
        estimate,
        std_error,
        conf_int,
        replicates,
        n_points,
        n_replicates,
    })
}

// ============================================================================
// 6. Saltelli / Jansen Sobol Global Sensitivity Indices
// ============================================================================

/// First-order ($S_i$, Saltelli 2010) and total-effect ($S_{Ti}$, Jansen 1999) Sobol
/// global sensitivity indices with both Janon et al. (2014) analytical delta-method SEs
/// and paired row-bootstrap SEs/CIs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SobolIndicesResult {
    /// First-order Sobol indices $\hat{S}_i$ (Saltelli 2010).
    pub first_order: Vec<f64>,
    /// Total-effect Sobol indices $\hat{S}_{Ti}$ (Jansen 1999).
    pub total_order: Vec<f64>,
    /// Janon et al. (2014) analytical delta-method SEs for $\hat{S}_i$.
    pub first_order_se_analytical: Vec<f64>,
    /// Janon et al. (2014) analytical delta-method SEs for $\hat{S}_{Ti}$.
    pub total_order_se_analytical: Vec<f64>,
    /// Paired row-bootstrap SEs for $\hat{S}_i$ (`None` if `n_boot == 0`).
    pub first_order_se_boot: Option<Vec<f64>>,
    /// Paired row-bootstrap SEs for $\hat{S}_{Ti}$ (`None` if `n_boot == 0`).
    pub total_order_se_boot: Option<Vec<f64>>,
    /// Two-sided $(1 - \alpha)$ confidence intervals for $S_i$ (bootstrap percentile when
    /// `n_boot >= 2`, else normal analytical).
    pub first_order_ci: Vec<ConfInt>,
    /// Two-sided $(1 - \alpha)$ confidence intervals for $S_{Ti}$.
    pub total_order_ci: Vec<ConfInt>,
    /// Pooled output variance $\hat{V}$ across $2N$ base evaluations.
    pub output_variance: f64,
    /// Base Sobol sample size $N = 2^m$.
    pub n_base: usize,
    /// Total model evaluations $N (d + 2)$.
    pub n_evals: usize,
}

/// Compute Saltelli (2010) first-order $S_i$ and Jansen (1999) total-effect $S_{Ti}$ Sobol
/// global sensitivity indices on an $N \times 2d$ Owen-scrambled Sobol design ($d \le 64$,
/// $N = 2^m$).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `lower` is empty, `d > MAX_SOBOL_SENSITIVITY_DIM`,
/// `n_base_pow2 < 2 || n_base_pow2 > 20`, any `lower[j] >= upper[j]`, `alpha` is outside
/// `(0, 1)`, or model output variance is zero; [`SoError::DimensionMismatch`] if
/// `lower.len() != upper.len()`; or [`SoError::NumericalInstability`] if `f` returns
/// non-finite values.
pub fn sobol_sensitivity_indices<F>(
    f: F,
    lower: &[f64],
    upper: &[f64],
    n_base_pow2: u32,
    n_boot: usize,
    alpha: f64,
    seed: u64,
) -> SoResult<SobolIndicesResult>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    let d = lower.len();
    if d == 0 || d > MAX_SOBOL_SENSITIVITY_DIM {
        return Err(SoError::InvalidInput(format!(
            "sobol_sensitivity_indices requires 1 <= dim <= {MAX_SOBOL_SENSITIVITY_DIM}, got {d}"
        )));
    }
    if upper.len() != d {
        return Err(SoError::DimensionMismatch {
            context: "sobol_sensitivity_indices upper".to_owned(),
            expected: d,
            actual: upper.len(),
        });
    }
    if !(2..=20).contains(&n_base_pow2) {
        return Err(SoError::InvalidInput(format!(
            "sobol_sensitivity_indices requires 2 <= n_base_pow2 <= 20, got {n_base_pow2}"
        )));
    }
    validate_finite_slice("lower", lower)?;
    validate_finite_slice("upper", upper)?;
    validate_alpha("alpha", alpha)?;

    let mut spans = Vec::with_capacity(d);
    for j in 0..d {
        if lower[j] >= upper[j] {
            return Err(SoError::InvalidInput(format!(
                "sobol_sensitivity_indices requires lower[{j}] < upper[{j}]"
            )));
        }
        spans.push(upper[j] - lower[j]);
    }

    let n = 1usize << n_base_pow2;
    let nf = n as f64;
    let mut sobol = SobolSequence::new(2 * d, SobolScramble::Owen { seed })?;
    let raw = sobol.generate(n);

    let a_mat = Mat::from_fn(n, d, |r, j| lower[j] + raw[(r, j)] * spans[j]);
    let b_mat = Mat::from_fn(n, d, |r, j| lower[j] + raw[(r, d + j)] * spans[j]);

    let eval_rows = |rows_fn: &(dyn Fn(usize, &mut [f64]) + Sync)| -> SoResult<Vec<f64>> {
        (0..n)
            .into_par_iter()
            .map(|r| -> SoResult<f64> {
                let mut pt = vec![0.0_f64; d];
                rows_fn(r, &mut pt);
                let val = f(&pt);
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "sobol_sensitivity_indices: model returned non-finite value".to_owned(),
                    ));
                }
                Ok(val)
            })
            .collect()
    };

    let y_a = eval_rows(&|r, pt| {
        for (j, slot) in pt.iter_mut().enumerate() {
            *slot = a_mat[(r, j)];
        }
    })?;
    let y_b = eval_rows(&|r, pt| {
        for (j, slot) in pt.iter_mut().enumerate() {
            *slot = b_mat[(r, j)];
        }
    })?;

    let mut y_ab: Vec<Vec<f64>> = Vec::with_capacity(d);
    for col in 0..d {
        let vals = eval_rows(&|r, pt| {
            for (j, slot) in pt.iter_mut().enumerate() {
                *slot = if j == col {
                    b_mat[(r, j)]
                } else {
                    a_mat[(r, j)]
                };
            }
        })?;
        y_ab.push(vals);
    }

    // Pooled 2N output mean and variance.
    let mut mean_sum = NeumaierSum::new();
    for (&ya, &yb) in y_a.iter().zip(y_b.iter()) {
        mean_sum.add(ya);
        mean_sum.add(yb);
    }
    let y_mean = mean_sum.sum() / (2.0 * nf);

    let mut row_v = Vec::with_capacity(n);
    let mut v_sum = NeumaierSum::new();
    for (&ya, &yb) in y_a.iter().zip(y_b.iter()) {
        let da = ya - y_mean;
        let db = yb - y_mean;
        let rv = 0.5 * (da * da + db * db);
        row_v.push(rv);
        v_sum.add(rv);
    }
    let var_y = v_sum.sum() / nf;
    if !var_y.is_finite() || var_y <= 0.0 {
        return Err(SoError::InvalidInput(
            "sobol_sensitivity_indices: output variance is zero".to_owned(),
        ));
    }

    let z_crit = so_special::norm_isf(0.5 * alpha);
    let mut first_order = Vec::with_capacity(d);
    let mut total_order = Vec::with_capacity(d);
    let mut first_se_an = Vec::with_capacity(d);
    let mut total_se_an = Vec::with_capacity(d);

    for y_ab_i in &y_ab {
        let mut num_s = NeumaierSum::new();
        let mut num_st = NeumaierSum::new();
        for t in 0..n {
            num_s.add(y_b[t] * (y_ab_i[t] - y_a[t]));
            let diff = y_a[t] - y_ab_i[t];
            num_st.add(0.5 * diff * diff);
        }
        let s_i = (num_s.sum() / nf) / var_y;
        let st_i = (num_st.sum() / nf) / var_y;
        first_order.push(s_i);
        total_order.push(st_i);

        // Janon et al. (2014) ratio influence-function SE across the N paired rows.
        let mut if_s2 = NeumaierSum::new();
        let mut if_st2 = NeumaierSum::new();
        for t in 0..n {
            let ns_t = y_b[t] * (y_ab_i[t] - y_a[t]);
            let psi_s = (ns_t - s_i * row_v[t]) / var_y;
            if_s2.add(psi_s * psi_s);

            let diff = y_a[t] - y_ab_i[t];
            let nst_t = 0.5 * diff * diff;
            let psi_st = (nst_t - st_i * row_v[t]) / var_y;
            if_st2.add(psi_st * psi_st);
        }
        first_se_an.push((if_s2.sum() / (nf * nf)).max(0.0).sqrt());
        total_se_an.push((if_st2.sum() / (nf * nf)).max(0.0).sqrt());
    }

    let (first_se_boot, total_se_boot, first_ci, total_ci) = if n_boot >= 2 {
        let mut boot_s = vec![Vec::with_capacity(n_boot); d];
        let mut boot_st = vec![Vec::with_capacity(n_boot); d];
        let mut rng = SoRng::seed(seed).split_stream(0x50B0_1B00);

        for _ in 0..n_boot {
            let idx = rng.sample_indices_with_replacement(n, n)?;
            let mut m_b = NeumaierSum::new();
            for &t in &idx {
                m_b.add(y_a[t]);
                m_b.add(y_b[t]);
            }
            let mu_b = m_b.sum() / (2.0 * nf);
            let mut v_b = NeumaierSum::new();
            for &t in &idx {
                let da = y_a[t] - mu_b;
                let db = y_b[t] - mu_b;
                v_b.add(0.5 * (da * da + db * db));
            }
            let var_b = v_b.sum() / nf;
            if var_b <= 0.0 {
                for i in 0..d {
                    boot_s[i].push(first_order[i]);
                    boot_st[i].push(total_order[i]);
                }
                continue;
            }
            for (i, y_ab_i) in y_ab.iter().enumerate() {
                let mut ns = NeumaierSum::new();
                let mut nst = NeumaierSum::new();
                for &t in &idx {
                    ns.add(y_b[t] * (y_ab_i[t] - y_a[t]));
                    let diff = y_a[t] - y_ab_i[t];
                    nst.add(0.5 * diff * diff);
                }
                boot_s[i].push((ns.sum() / nf) / var_b);
                boot_st[i].push((nst.sum() / nf) / var_b);
            }
        }

        let summarize_boot = |draws: &mut [f64]| -> SoResult<(f64, ConfInt)> {
            let bf = draws.len() as f64;
            let mean_b = NeumaierSum::from_slice(draws).sum() / bf;
            let mut ss = NeumaierSum::new();
            for &v in draws.iter() {
                let diff = v - mean_b;
                ss.add(diff * diff);
            }
            let se = (ss.sum() / (bf - 1.0)).max(0.0).sqrt();
            draws.sort_by(f64::total_cmp);
            let lo_idx = ((0.5 * alpha) * (bf - 1.0)).floor() as usize;
            let hi_idx = ((1.0 - 0.5 * alpha) * (bf - 1.0)).ceil() as usize;
            let lo = draws[lo_idx.min(draws.len() - 1)];
            let hi = draws[hi_idx.min(draws.len() - 1)];
            Ok((se, ConfInt::new(lo.min(hi), hi.max(lo), 1.0 - alpha)?))
        };

        let mut s_ses = Vec::with_capacity(d);
        let mut st_ses = Vec::with_capacity(d);
        let mut s_cis = Vec::with_capacity(d);
        let mut st_cis = Vec::with_capacity(d);
        for i in 0..d {
            let (se_s, ci_s) = summarize_boot(&mut boot_s[i])?;
            let (se_st, ci_st) = summarize_boot(&mut boot_st[i])?;
            s_ses.push(se_s);
            st_ses.push(se_st);
            s_cis.push(ci_s);
            st_cis.push(ci_st);
        }
        (Some(s_ses), Some(st_ses), s_cis, st_cis)
    } else {
        let mut s_cis = Vec::with_capacity(d);
        let mut st_cis = Vec::with_capacity(d);
        for i in 0..d {
            let hws = z_crit * first_se_an[i];
            let hwt = z_crit * total_se_an[i];
            s_cis.push(ConfInt::new(
                first_order[i] - hws,
                first_order[i] + hws,
                1.0 - alpha,
            )?);
            st_cis.push(ConfInt::new(
                total_order[i] - hwt,
                total_order[i] + hwt,
                1.0 - alpha,
            )?);
        }
        (None, None, s_cis, st_cis)
    };

    Ok(SobolIndicesResult {
        first_order,
        total_order,
        first_order_se_analytical: first_se_an,
        total_order_se_analytical: total_se_an,
        first_order_se_boot: first_se_boot,
        total_order_se_boot: total_se_boot,
        first_order_ci: first_ci,
        total_order_ci: total_ci,
        output_variance: var_y,
        n_base: n,
        n_evals: n * (d + 2),
    })
}
