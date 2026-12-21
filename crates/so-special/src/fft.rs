//! Pure-Rust $O(n \log n)$ Fast Fourier Transform (FFT) for arbitrary lengths.
//!
//! Combines iterative Cooley-Tukey radix-2 decimation-in-time for power-of-two sizes
//! with Bluestein's chirp-z transform (using exact `u128` modular phase reduction) for
//! arbitrary prime or composite lengths, plus real-input `rfft` and exact zero-padded
//! $O(n \log n)$ sample autocovariance.

use std::f64::consts::PI;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::numerics::NeumaierSum;

/// Lightweight double-precision complex number $z = \mathrm{re} + i\,\mathrm{im}$.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// Constructs a new complex number `re + i * im`.
    #[inline]
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Constructs a purely real complex number `re + 0i`.
    #[inline]
    #[must_use]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Additive identity `0 + 0i`.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }

    /// Constructs $r e^{i\theta} = r\cos\theta + i\,r\sin\theta$.
    #[inline]
    #[must_use]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self {
            re: r * c,
            im: r * s,
        }
    }

    /// Complex conjugate $\bar{z} = \mathrm{re} - i\,\mathrm{im}$.
    #[inline]
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus $|z|^2 = \mathrm{re}^2 + \mathrm{im}^2$.
    #[inline]
    #[must_use]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Overflow-safe Euclidean modulus $|z| = \operatorname{hypot}(\mathrm{re}, \mathrm{im})$.
    #[inline]
    #[must_use]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Complex exponential $e^{z} = e^{\mathrm{re}}(\cos\mathrm{im} + i\sin\mathrm{im})$.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        Self::from_polar(self.re.exp(), self.im)
    }
}

impl Add for Complex64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for Complex64 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for Complex64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl SubAssign for Complex64 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl Mul for Complex64 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl MulAssign for Complex64 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Div for Complex64 {
    type Output = Self;

    /// Smith's overflow-safe complex division algorithm.
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if rhs.re.abs() >= rhs.im.abs() {
            let r = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / denom,
                im: (self.im - self.re * r) / denom,
            }
        } else {
            let r = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / denom,
                im: (self.im * r - self.re) / denom,
            }
        }
    }
}

impl Neg for Complex64 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

/// Build contiguous radix-2 forward twiddle tables for power-of-two size `n >= 8`.
///
/// For each stage `len = 2 * half` (`half` in `4, 8, ..., n / 2`), slice `&tw[half..2 * half]`
/// stores $W_{\text{len}}^k = e^{-2\pi i k / \text{len}}$ for $k \in \{0, \dots, \text{half} - 1\}$.
/// Uses quarter-wave `sin_cos` symmetry ($n / 4$ trig calls total) and downsamples upper tables
/// into all smaller stages in a single allocation.
fn build_radix2_twiddles(n: usize) -> Vec<Complex64> {
    debug_assert!(n >= 8 && n.is_power_of_two());
    let mut tw = vec![Complex64::zero(); n];
    let half = n >> 1;
    let quarter = half >> 1;
    let angle_step = -(2.0 * PI) / (n as f64);

    for k in 0..quarter {
        let (s, c) = (angle_step * (k as f64)).sin_cos();
        tw[half + k] = Complex64::new(c, s);
        tw[half + quarter + k] = Complex64::new(s, -c);
    }

    let mut src_half = half;
    while src_half >= 8 {
        let dst_half = src_half >> 1;
        for k in 0..dst_half {
            tw[dst_half + k] = tw[src_half + 2 * k];
        }
        src_half = dst_half;
    }

    tw
}

/// In-place iterative Cooley-Tukey radix-2 FFT for power-of-two buffers using precomputed
/// forward twiddle tables (`tw.len() >= buf.len()` whenever `buf.len() >= 8`).
/// Computes forward DFT when `inverse == false`, normalized inverse DFT when `inverse == true`.
fn fft_radix2_with_twiddles(buf: &mut [Complex64], tw: &[Complex64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Stage len = 2 (twiddle = 1).
    for chunk in buf.as_chunks_mut::<2>().0 {
        let u = chunk[0];
        let v = chunk[1];
        chunk[0] = u + v;
        chunk[1] = u - v;
    }

    // Stage len = 4 (twiddles = 1, ±i; zero complex multiplications).
    if n >= 4 {
        if inverse {
            for chunk in buf.as_chunks_mut::<4>().0 {
                let u0 = chunk[0];
                let u1 = chunk[1];
                let v0 = chunk[2];
                let v1 = chunk[3];
                let t1 = Complex64::new(-v1.im, v1.re);
                chunk[0] = u0 + v0;
                chunk[2] = u0 - v0;
                chunk[1] = u1 + t1;
                chunk[3] = u1 - t1;
            }
        } else {
            for chunk in buf.as_chunks_mut::<4>().0 {
                let u0 = chunk[0];
                let u1 = chunk[1];
                let v0 = chunk[2];
                let v1 = chunk[3];
                let t1 = Complex64::new(v1.im, -v1.re);
                chunk[0] = u0 + v0;
                chunk[2] = u0 - v0;
                chunk[1] = u1 + t1;
                chunk[3] = u1 - t1;
            }
        }
    }

    // Stages len = 8, 16, ..., n using contiguous precomputed stage twiddles.
    let mut len = 8usize;
    while len <= n {
        let half = len >> 1;
        let stage_tw = &tw[half..len];
        if inverse {
            for chunk in buf.chunks_exact_mut(len) {
                let (left, right) = chunk.split_at_mut(half);
                for ((u, v), &w) in left.iter_mut().zip(right.iter_mut()).zip(stage_tw.iter()) {
                    // Inverse twiddle is w.conj() = (w.re, -w.im).
                    let vr = v.re;
                    let vi = v.im;
                    let tr = vr * w.re + vi * w.im;
                    let ti = vi * w.re - vr * w.im;
                    let ur = u.re;
                    let ui = u.im;
                    u.re = ur + tr;
                    u.im = ui + ti;
                    v.re = ur - tr;
                    v.im = ui - ti;
                }
            }
        } else {
            for chunk in buf.chunks_exact_mut(len) {
                let (left, right) = chunk.split_at_mut(half);
                for ((u, v), &w) in left.iter_mut().zip(right.iter_mut()).zip(stage_tw.iter()) {
                    let vr = v.re;
                    let vi = v.im;
                    let tr = vr * w.re - vi * w.im;
                    let ti = vr * w.im + vi * w.re;
                    let ur = u.re;
                    let ui = u.im;
                    u.re = ur + tr;
                    u.im = ui + ti;
                    v.re = ur - tr;
                    v.im = ui - ti;
                }
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for z in buf.iter_mut() {
            z.re *= inv_n;
            z.im *= inv_n;
        }
    }
}

/// In-place iterative Cooley-Tukey radix-2 FFT for power-of-two buffers.
fn fft_radix2_in_place(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    if n >= 8 {
        let tw = build_radix2_twiddles(n);
        fft_radix2_with_twiddles(buf, &tw, inverse);
    } else {
        fft_radix2_with_twiddles(buf, &[], inverse);
    }
}

/// Arbitrary-length forward DFT via Bluestein's chirp-z transform in $O(n \log n)$ time.
fn fft_bluestein(input: &[Complex64]) -> Vec<Complex64> {
    let n = input.len();
    let m = (2 * n - 1).next_power_of_two();
    let two_n = (2 * n) as u128;

    // Chirp factors c_k = exp(-i * pi * (k^2 mod 2n) / n) using u128 for exact phase reduction.
    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        let k128 = k as u128;
        let rem = (k128 * k128) % two_n;
        let angle = -PI * (rem as f64) / (n as f64);
        let (s, c) = angle.sin_cos();
        chirp.push(Complex64::new(c, s));
    }

    let mut a = vec![Complex64::zero(); m];
    for ((slot, &x), &c) in a.iter_mut().zip(input.iter()).zip(chirp.iter()) {
        *slot = x * c;
    }

    let mut b = vec![Complex64::zero(); m];
    b[0] = chirp[0].conj();
    for i in 1..n {
        let conj_c = chirp[i].conj();
        b[i] = conj_c;
        b[m - i] = conj_c;
    }

    let tw = if m >= 8 {
        build_radix2_twiddles(m)
    } else {
        Vec::new()
    };
    fft_radix2_with_twiddles(&mut a, &tw, false);
    fft_radix2_with_twiddles(&mut b, &tw, false);
    for (ai, bi) in a.iter_mut().zip(b.iter()) {
        *ai *= *bi;
    }
    fft_radix2_with_twiddles(&mut a, &tw, true);

    a.iter()
        .take(n)
        .zip(chirp.iter())
        .map(|(&conv, &c)| conv * c)
        .collect()
}

/// Computes the forward Discrete Fourier Transform
/// $X_k = \sum_{j=0}^{n-1} x_j e^{-2\pi i j k / n}$ in $O(n \log n)$ time
/// for any input length $n \ge 0$.
#[must_use]
pub fn fft(input: &[Complex64]) -> Vec<Complex64> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n.is_power_of_two() {
        let mut buf = input.to_vec();
        fft_radix2_in_place(&mut buf, false);
        buf
    } else {
        fft_bluestein(input)
    }
}

/// Computes the normalized inverse Discrete Fourier Transform
/// $x_j = \frac{1}{n} \sum_{k=0}^{n-1} X_k e^{+2\pi i j k / n}$ in $O(n \log n)$ time
/// for any input length $n \ge 0$.
#[must_use]
pub fn ifft(input: &[Complex64]) -> Vec<Complex64> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n.is_power_of_two() {
        let mut buf = input.to_vec();
        fft_radix2_in_place(&mut buf, true);
        buf
    } else {
        let conj_in: Vec<Complex64> = input.iter().map(|z| z.conj()).collect();
        let mut out = fft_bluestein(&conj_in);
        let inv_n = 1.0 / (n as f64);
        for z in &mut out {
            z.re *= inv_n;
            z.im = -z.im * inv_n;
        }
        out
    }
}

/// Computes the one-sided real-input Discrete Fourier Transform of length `n / 2 + 1`
/// (matching NumPy/SciPy `rfft` Hermitian half-spectrum convention).
#[must_use]
pub fn rfft(input: &[f64]) -> Vec<Complex64> {
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![Complex64::from_real(input[0])];
    }

    if n >= 8 && n.is_power_of_two() {
        let half = n >> 1;
        let tw = build_radix2_twiddles(n);
        let mut packed: Vec<Complex64> = input
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Complex64::new(pair[0], pair[1]))
            .collect();
        fft_radix2_with_twiddles(&mut packed, &tw, false);

        let mut out = Vec::with_capacity(half + 1);
        out.push(Complex64::from_real(packed[0].re + packed[0].im));
        for k in 1..half {
            let zk = packed[k];
            let znk_conj = packed[half - k].conj();
            let even = Complex64::new(0.5 * (zk.re + znk_conj.re), 0.5 * (zk.im + znk_conj.im));
            let odd = Complex64::new(0.5 * (zk.im - znk_conj.im), -0.5 * (zk.re - znk_conj.re));
            out.push(even + odd * tw[half + k]);
        }
        out.push(Complex64::from_real(packed[0].re - packed[0].im));
        out
    } else if n.is_multiple_of(2) {
        // Pack real sequence of even length n into complex sequence of length n/2.
        let half = n / 2;
        let packed: Vec<Complex64> = input
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Complex64::new(pair[0], pair[1]))
            .collect();
        let z = fft(&packed);

        let mut out = Vec::with_capacity(half + 1);
        out.push(Complex64::from_real(z[0].re + z[0].im));
        for k in 1..half {
            let zk = z[k];
            let znk_conj = z[half - k].conj();
            let even = Complex64::new(0.5 * (zk.re + znk_conj.re), 0.5 * (zk.im + znk_conj.im));
            let odd = Complex64::new(0.5 * (zk.im - znk_conj.im), -0.5 * (zk.re - znk_conj.re));
            let angle = -2.0 * PI * (k as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            out.push(even + odd * Complex64::new(c, s));
        }
        out.push(Complex64::from_real(z[0].re - z[0].im));
        out
    } else {
        let complex_in: Vec<Complex64> = input.iter().map(|&v| Complex64::from_real(v)).collect();
        let mut full = fft(&complex_in);
        full.truncate(n / 2 + 1);
        full
    }
}

/// Computes the unnormalized linear autocorrelation sequence
/// $R(h) = \sum_{t=0}^{n-1-h} u_t u_{t+h}$ for lags $h = 0, \dots, \min(\text{max\_lag}, n - 1)$
/// of an already centered and equilibrated finite slice `u` in $O(M \log M)$ time via a
/// real-packed FFT of minimal power-of-two size $M = \max(4, \operatorname{next\_pow2}(n + L))$.
///
/// Packs the length-$M$ real signal into $M / 2$ complex numbers using Hermitian symmetry and
/// reuses a single quarter-wave twiddle table for both forward and inverse transforms.
#[must_use]
pub fn correlate_fft_lags(u: &[f64], max_lag: usize) -> Vec<f64> {
    let n = u.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![u[0] * u[0]];
    }

    let lag_cap = max_lag.min(n - 1);
    let m = n.saturating_add(lag_cap).next_power_of_two().max(4);
    let half = m >> 1;
    let quarter = half >> 1;

    let mut buf = vec![Complex64::zero(); half];
    let (pairs, rem) = u.as_chunks::<2>();
    for (slot, pair) in buf.iter_mut().zip(pairs.iter()) {
        *slot = Complex64::new(pair[0], pair[1]);
    }
    if let Some(&last) = rem.first() {
        buf[n >> 1] = Complex64::from_real(last);
    }

    let tw = if m >= 8 {
        build_radix2_twiddles(m)
    } else {
        Vec::new()
    };

    fft_radix2_with_twiddles(&mut buf, &tw, false);

    // Unpack real-FFT spectrum, compute power spectrum |U_k|^2, and repack in-place for
    // even-real inverse FFT of size M/2.
    let u0 = buf[0].re + buf[0].im;
    let u_h = buf[0].re - buf[0].im;
    let p0 = u0 * u0;
    let p_h = u_h * u_h;
    buf[0] = Complex64::new(0.5 * (p0 + p_h), 0.5 * (p0 - p_h));
    buf[quarter] = Complex64::from_real(buf[quarter].norm_sqr());

    for k in 1..quarter {
        let zk = buf[k];
        let znk = buf[half - k];
        let even_re = 0.5 * (zk.re + znk.re);
        let even_im = 0.5 * (zk.im - znk.im);
        let odd_re = 0.5 * (zk.im + znk.im);
        let odd_im = 0.5 * (znk.re - zk.re);
        let w = tw[half + k];
        let t_re = odd_re * w.re - odd_im * w.im;
        let t_im = odd_re * w.im + odd_im * w.re;
        let pk_re = even_re + t_re;
        let pk_im = even_im + t_im;
        let phk_re = even_re - t_re;
        let phk_im = even_im - t_im;
        let p_k = pk_re * pk_re + pk_im * pk_im;
        let p_hk = phk_re * phk_re + phk_im * phk_im;
        let s = 0.5 * (p_k + p_hk);
        let d = 0.5 * (p_k - p_hk);
        let re_shift = w.im * d;
        let im_part = w.re * d;
        buf[k] = Complex64::new(s + re_shift, im_part);
        buf[half - k] = Complex64::new(s - re_shift, im_part);
    }

    fft_radix2_with_twiddles(&mut buf, &tw, true);

    let out_len = lag_cap + 1;
    let mut out = Vec::with_capacity(out_len);
    let out_pairs = out_len >> 1;
    for z in &buf[..out_pairs] {
        out.push(z.re);
        out.push(z.im);
    }
    if !out_len.is_multiple_of(2) {
        out.push(buf[out_pairs].re);
    }
    out
}

/// Computes the exact biased sample autocovariance sequence
/// $\hat{\gamma}(h) = \frac{1}{n} \sum_{t=0}^{n-1-h} (x_t - \bar{x})(x_{t+h} - \bar{x})$
/// for lags $h = 0, \dots, n - 1$ in $O(n \log n)$ time via Sterbenz-anchored two-pass
/// centering, power-of-two equilibration, and real-packed zero-padded FFT.
///
/// The $1/n$ normalization guarantees a positive-semidefinite Toeplitz autocovariance
/// structure suitable for ACF/PACF, Yule-Walker/Levinson-Durbin, and MCMC ESS estimators.
#[must_use]
pub fn autocovariance_fft(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return if x[0].is_finite() {
            vec![0.0]
        } else {
            vec![f64::NAN]
        };
    }

    let mut x_min = x[0];
    let mut x_max = x[0];
    for &v in x {
        if !v.is_finite() {
            return vec![f64::NAN; n];
        }
        if v < x_min {
            x_min = v;
        }
        if v > x_max {
            x_max = v;
        }
    }
    if x_min == x_max {
        return vec![0.0; n];
    }

    // Overflow-safe Sterbenz anchor removes large constant shifts with 0-ULP cancellation.
    let anchor = if x_min > 0.0 && (x_max - x_min) <= x_min {
        x_min
    } else if x_max < 0.0 && (x_max - x_min) <= -x_max {
        x_max
    } else {
        0.0
    };
    let max_d = if anchor != 0.0 {
        (x_max - anchor).abs().max((x_min - anchor).abs())
    } else {
        x_min.abs().max(x_max.abs())
    };
    let (_, e_d) = libm::frexp(max_d);

    let mut u = vec![0.0_f64; n];
    let neg_e = -e_d;
    if (-1022..=1023).contains(&neg_e) {
        let scale = f64::from_bits(((1023 + neg_e) as u64) << 52);
        if anchor == 0.0 {
            for (dst, &v) in u.iter_mut().zip(x.iter()) {
                *dst = v * scale;
            }
        } else {
            for (dst, &v) in u.iter_mut().zip(x.iter()) {
                *dst = (v - anchor) * scale;
            }
        }
    } else {
        let half_e = neg_e / 2;
        let rest_e = neg_e - half_e;
        let s1 = f64::from_bits(((1023 + half_e) as u64) << 52);
        let s2 = f64::from_bits(((1023 + rest_e) as u64) << 52);
        if anchor == 0.0 {
            for (dst, &v) in u.iter_mut().zip(x.iter()) {
                *dst = (v * s1) * s2;
            }
        } else {
            for (dst, &v) in u.iter_mut().zip(x.iter()) {
                *dst = ((v - anchor) * s1) * s2;
            }
        }
    }

    // Two-pass compensated centering on equilibrated u (bounded in [-1, 1]).
    let nf = n as f64;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (quads, rem) = u.as_chunks::<4>();
    for &[a0, a1, a2, a3] in quads {
        s0 += a0;
        s1 += a1;
        s2 += a2;
        s3 += a3;
    }
    for &a in rem {
        s0 += a;
    }
    let m0 = ((s0 + s1) + (s2 + s3)) / nf;

    let mut sum2 = NeumaierSum::new();
    for slot in &mut u {
        let d = *slot - m0;
        *slot = d;
        sum2.add(d);
    }
    let delta = sum2.sum() / nf;
    if delta != 0.0 {
        for slot in &mut u {
            *slot -= delta;
        }
    }

    let mut out = correlate_fft_lags(&u, n - 1);
    let inv_n = 1.0 / nf;
    let scale_exp = 2 * e_d;
    if (-1022..=1023).contains(&scale_exp) {
        let pow2 = f64::from_bits(((1023 + scale_exp) as u64) << 52);
        for slot in &mut out {
            *slot = (*slot * inv_n) * pow2;
        }
    } else {
        for slot in &mut out {
            *slot = libm::ldexp(*slot * inv_n, scale_exp);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::correlate_fft_lags;

    #[test]
    fn correlate_fft_lags_matches_direct_sum_across_even_odd_and_truncated_lags() {
        assert!(correlate_fft_lags(&[], 5).is_empty());
        assert_eq!(correlate_fft_lags(&[2.5], 5), vec![6.25]);

        for &(n, max_lag) in &[(7usize, 6), (16, 8), (33, 15), (129, 40)] {
            let u: Vec<f64> = (0..n)
                .map(|i| ((i as f64) * 0.37).sin() - 0.25 * ((i as f64) * 0.19).cos())
                .collect();
            let got = correlate_fft_lags(&u, max_lag);
            assert_eq!(got.len(), max_lag.min(n - 1) + 1);
            for (h, &gh) in got.iter().enumerate() {
                let exact: f64 = u[..n - h]
                    .iter()
                    .zip(u[h..].iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                assert!(
                    (gh - exact).abs() <= 1e-11 * exact.abs().max(1.0),
                    "n={n}, max_lag={max_lag}, h={h}: got={gh:.16e}, exact={exact:.16e}"
                );
            }
        }
    }
}
