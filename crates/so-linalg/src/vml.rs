//! Portable SIMD elementary math (`exp`, `expm1`, `ln`, `log1p`, `pow`, `sqrt`)
//! backed by `linearspan-vml`.
//!
//! `linearspan-vml` stays strictly isolated inside `so-linalg` per `tools/policy.toml`.

use so_core::{SoError, SoResult};

pub use linearspan_vml::{
    VmlError, exp_f32_in_place, exp_f32_into, exp_f64_in_place, exp_f64_into, expm1_f32_in_place,
    expm1_f32_into, expm1_f64_in_place, expm1_f64_into, ln_f32_in_place, ln_f32_into,
    ln_f64_in_place, ln_f64_into, log1p_f32_in_place, log1p_f32_into, log1p_f64_in_place,
    log1p_f64_into, pow_f32_in_place, pow_f32_into, pow_f64_in_place, pow_f64_into,
    pow_scalar_f32_in_place, pow_scalar_f32_into, pow_scalar_f64_in_place, pow_scalar_f64_into,
    sqrt_f32_in_place, sqrt_f32_into, sqrt_f64_in_place, sqrt_f64_into,
};

/// Map a `linearspan-vml` failure to [`SoError`].
#[must_use]
pub fn map_vml_error(error: VmlError) -> SoError {
    match error {
        VmlError::LengthMismatch { src_len, dst_len } => SoError::DimensionMismatch {
            context: "so_linalg::vml".to_owned(),
            expected: src_len,
            actual: dst_len,
        },
    }
}

/// Evaluate $\exp(x_i)$ into `dst` using portable SIMD dispatch.
pub fn vml_exp_into(src: &[f64], dst: &mut [f64]) -> SoResult<()> {
    exp_f64_into(src, dst).map_err(map_vml_error)
}

/// Evaluate $\exp(x_i) - 1$ into `dst` using portable SIMD dispatch.
pub fn vml_expm1_into(src: &[f64], dst: &mut [f64]) -> SoResult<()> {
    expm1_f64_into(src, dst).map_err(map_vml_error)
}

/// Evaluate $\ln(x_i)$ into `dst` using portable SIMD dispatch.
pub fn vml_ln_into(src: &[f64], dst: &mut [f64]) -> SoResult<()> {
    ln_f64_into(src, dst).map_err(map_vml_error)
}

/// Evaluate $\ln(1 + x_i)$ into `dst` using portable SIMD dispatch.
pub fn vml_log1p_into(src: &[f64], dst: &mut [f64]) -> SoResult<()> {
    log1p_f64_into(src, dst).map_err(map_vml_error)
}

/// Evaluate $\sqrt{x_i}$ into `dst` using portable SIMD dispatch.
pub fn vml_sqrt_into(src: &[f64], dst: &mut [f64]) -> SoResult<()> {
    sqrt_f64_into(src, dst).map_err(map_vml_error)
}

/// Evaluate $x_i^p$ for scalar exponent `p` into `dst` using portable SIMD dispatch.
pub fn vml_pow_scalar_into(src: &[f64], exponent: f64, dst: &mut [f64]) -> SoResult<()> {
    pow_scalar_f64_into(src, exponent, dst).map_err(map_vml_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vml_elementary_ops_match_std_within_tight_ulps() -> Result<(), String> {
        let x: Vec<f64> = (1..=65).map(|i| 0.05 * (i as f64)).collect();
        let mut out = vec![0.0_f64; x.len()];

        vml_exp_into(&x, &mut out).map_err(|e| e.to_string())?;
        for (&xi, &yi) in x.iter().zip(out.iter()) {
            let ref_y = xi.exp();
            if (yi - ref_y).abs() > 4.0 * f64::EPSILON * ref_y.abs() {
                return Err(format!("exp({xi}): got={yi}, ref={ref_y}"));
            }
        }

        vml_ln_into(&x, &mut out).map_err(|e| e.to_string())?;
        for (&xi, &yi) in x.iter().zip(out.iter()) {
            let ref_y = xi.ln();
            if (yi - ref_y).abs() > 4.0 * f64::EPSILON * ref_y.abs().max(1.0) {
                return Err(format!("ln({xi}): got={yi}, ref={ref_y}"));
            }
        }

        vml_expm1_into(&x, &mut out).map_err(|e| e.to_string())?;
        for (&xi, &yi) in x.iter().zip(out.iter()) {
            let ref_y = xi.exp_m1();
            if (yi - ref_y).abs() > 4.0 * f64::EPSILON * ref_y.abs().max(1.0) {
                return Err(format!("expm1({xi}): got={yi}, ref={ref_y}"));
            }
        }

        vml_log1p_into(&x, &mut out).map_err(|e| e.to_string())?;
        for (&xi, &yi) in x.iter().zip(out.iter()) {
            let ref_y = xi.ln_1p();
            if (yi - ref_y).abs() > 4.0 * f64::EPSILON * ref_y.abs().max(1.0) {
                return Err(format!("log1p({xi}): got={yi}, ref={ref_y}"));
            }
        }

        vml_sqrt_into(&x, &mut out).map_err(|e| e.to_string())?;
        for (&xi, &yi) in x.iter().zip(out.iter()) {
            let ref_y = xi.sqrt();
            if (yi - ref_y).abs() > 2.0 * f64::EPSILON * ref_y {
                return Err(format!("sqrt({xi}): got={yi}, ref={ref_y}"));
            }
        }

        vml_pow_scalar_into(&x, 0.35, &mut out).map_err(|e| e.to_string())?;
        for (&xi, &yi) in x.iter().zip(out.iter()) {
            let ref_y = xi.powf(0.35);
            if (yi - ref_y).abs() > 8.0 * f64::EPSILON * ref_y.abs().max(1.0) {
                return Err(format!("pow({xi}, 0.35): got={yi}, ref={ref_y}"));
            }
        }

        let mut short = vec![0.0_f64; 3];
        if !matches!(
            vml_exp_into(&x, &mut short),
            Err(SoError::DimensionMismatch {
                expected: 65,
                actual: 3,
                ..
            })
        ) {
            return Err("expected DimensionMismatch for mismatched VML slice lengths".to_owned());
        }
        Ok(())
    }
}
