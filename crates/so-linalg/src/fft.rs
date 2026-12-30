//! PocketFFT-style 1D/batched FFT, RFFT, and DCT backed by `linearspan-fft`.
//!
//! `linearspan-fft` stays strictly isolated inside `so-linalg` per `tools/policy.toml`.

use linearspan::core::Complex64;
use so_core::{SoError, SoResult};

use crate::map_error;

pub use linearspan_fft::{
    DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan, dct_workspace_bytes, dct2, dct3,
    fft, fft_workspace_bytes, idct2, ifft, irfft, next_smooth_len, rfft, rfft_workspace_bytes,
};

/// Compute unnormalized real-input linear autocorrelation
/// $A_d = \sum_{k=0}^{n-1-d} x_k x_{k+d}$ for $d = 0, \dots, n-1$ via zero-padded RFFT.
///
/// Uses `linearspan-fft`'s 2-3-5 smooth `RfftPlan` (2x smaller and faster than complex FFT).
pub fn raw_autocorrelation_rfft(x: &[f64]) -> SoResult<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        let v = x[0];
        if !v.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "raw_autocorrelation_rfft".to_owned(),
                index: 0,
            });
        }
        return Ok(vec![v * v]);
    }
    let min_pad = n
        .checked_mul(2)
        .ok_or_else(|| SoError::InvalidInput("FFT padding length overflow".to_owned()))?;
    let pad = next_smooth_len(min_pad).map_err(map_error)?;
    let mut buf = vec![0.0_f64; pad];
    buf[..n].copy_from_slice(x);
    let spec = rfft(&buf).map_err(map_error)?;
    let power: Vec<Complex64> = spec
        .into_iter()
        .map(|z| Complex64::new(z.re * z.re + z.im * z.im, 0.0))
        .collect();
    let mut conv = irfft(&power, pad).map_err(map_error)?;
    conv.truncate(n);
    Ok(conv)
}

/// Compute mean-centered sample autocovariance
/// $\hat{\gamma}(k) = \frac{1}{n}\sum_{t=0}^{n-1-k}(x_t - \bar{x})(x_{t+k} - \bar{x})$
/// for $k = 0, \dots, n-1$ using `linearspan-fft` real RFFT.
pub fn autocovariance_rfft(x: &[f64]) -> SoResult<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mean = crate::accurate_mean(x)?;
    if x.iter().all(|&v| v == x[0]) {
        return Ok(vec![0.0_f64; n]);
    }
    let centered: Vec<f64> = x.iter().map(|&v| v - mean).collect();
    let mut ac = raw_autocorrelation_rfft(&centered)?;
    let inv_n = 1.0 / (n as f64);
    for v in &mut ac {
        *v *= inv_n;
    }
    Ok(ac)
}

/// Compute circular real-valued convolution $(a * b)$ of two equal-length real buffers
/// using `linearspan-fft` real RFFT/IRFFT.
pub fn convolve_circular_rfft(a: &[f64], b: &[f64]) -> SoResult<Vec<f64>> {
    if a.len() != b.len() {
        return Err(SoError::DimensionMismatch {
            context: "convolve_circular_rfft".to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    let n = a.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let fa = rfft(a).map_err(map_error)?;
    let fb = rfft(b).map_err(map_error)?;
    let prod: Vec<Complex64> = fa
        .iter()
        .zip(fb.iter())
        .map(|(u, v)| Complex64::new(u.re * v.re - u.im * v.im, u.re * v.im + u.im * v.re))
        .collect();
    irfft(&prod, n).map_err(map_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autocovariance_and_convolution_match_direct_reference() -> Result<(), String> {
        let x: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.31).sin() + 1.5).collect();
        let ac = autocovariance_rfft(&x).map_err(|e| e.to_string())?;
        let mean = x.iter().sum::<f64>() / (x.len() as f64);
        for (lag, &got) in ac.iter().enumerate() {
            let mut exact = 0.0;
            for t in 0..(x.len() - lag) {
                exact += (x[t] - mean) * (x[t + lag] - mean);
            }
            exact /= x.len() as f64;
            if (got - exact).abs() > 1e-12 {
                return Err(format!("lag {lag}: got={got} exact={exact}"));
            }
        }

        if !raw_autocorrelation_rfft(&[])
            .map_err(|e| e.to_string())?
            .is_empty()
        {
            return Err("expected empty autocorrelation for empty input".to_owned());
        }
        if raw_autocorrelation_rfft(&[2.5]).map_err(|e| e.to_string())? != vec![6.25] {
            return Err("expected [6.25] for singleton autocorrelation".to_owned());
        }
        if !matches!(
            raw_autocorrelation_rfft(&[f64::NAN]),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ) {
            return Err("expected NonFiniteInput for NaN singleton".to_owned());
        }

        let a = vec![1.0, 2.0, -0.5, 0.25, 0.0, 0.0, 0.0, 0.0];
        let b = vec![0.5, 0.25, 0.125, 0.0, 0.0, 0.0, 0.125, 0.25];
        let conv = convolve_circular_rfft(&a, &b).map_err(|e| e.to_string())?;
        let n = a.len();
        for (k, &got) in conv.iter().enumerate() {
            let mut exact = 0.0;
            for j in 0..n {
                exact += a[j] * b[(k + n - j) % n];
            }
            if (got - exact).abs() > 1e-13 {
                return Err(format!("k={k}: got={got} exact={exact}"));
            }
        }

        if !matches!(
            convolve_circular_rfft(&a, &[1.0, 2.0]),
            Err(SoError::DimensionMismatch {
                expected: 8,
                actual: 2,
                ..
            })
        ) {
            return Err("expected DimensionMismatch for unequal convolution slices".to_owned());
        }
        Ok(())
    }
}
