//! Python bindings (`statoxide.dist`) for `so-dist`.
//!
//! Exposes unified parameterized evaluators (`eval_continuous`, `eval_discrete`,
//! `eval_multivariate`), deterministic samplers (`sample_continuous`, `sample_discrete`,
//! `sample_multivariate`), unconstrained parameter bijectors (`bijector_forward`,
//! `bijector_inverse`), and `lkj_log_normalizer` covering every Wave 1 distribution
//! family with GIL release on evaluation and sampling loops.

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use so_core::{SoResult, SoRng};
use so_dist::{
    Bernoulli, Beta, BetaBinomial, BetaPrime, Bijector, Binomial, Categorical, Cauchy, Censored,
    ChiSquared, ContinuousDist, ConwayMaxwellPoisson, Dirichlet, DiscreteDist, DiscreteUniform,
    Exponential, FisherF, Gamma, GeneralizedError, GeneralizedExtremeValue, GeneralizedGamma,
    GeneralizedPareto, Geometric, Gompertz, Gumbel, HalfNormal, HansenSkewT, Hypergeometric,
    InverseGamma, InverseGaussian, InverseWishart, Laplace, LkjCorr, LogLogistic, LogNormal,
    Logistic, MatrixNormal, Mixture, Multinomial, MultivariateDist, MultivariateNormal,
    MultivariateStudentT, NegativeBinomial, NoncentralChiSquared, NoncentralF, NoncentralT, Normal,
    Pareto, Poisson, Rayleigh, Skellam, SkewNormal, StudentT, Truncated, TruncatedNormal, Uniform,
    VonMises, Weibull, Wishart, ZeroInflatedNegBin, ZeroInflatedPoisson, Zipf,
};
use so_linalg::{Mat, mat_ref_row_major};

use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_i64_vec, mat_to_pyarray2, vec_f64_to_pyarray1,
    vec_i64_to_pyarray1, vec_mat_to_pyarray3,
};
use crate::so_err_to_py;

fn req_f64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<f64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<f64>();
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires parameter {}",
        keys.join(" or ")
    )))
}

fn opt_f64(params: &Bound<'_, PyDict>, keys: &[&str], default: f64) -> PyResult<f64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<f64>();
        }
    }
    Ok(default)
}

fn has_key(params: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    Ok(params.get_item(key)?.is_some())
}

fn req_u64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<u64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<u64>();
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires integer parameter {}",
        keys.join(" or ")
    )))
}

fn req_i64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<i64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<i64>();
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires integer parameter {}",
        keys.join(" or ")
    )))
}

fn req_vec_f64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<Vec<f64>> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            let h = Array1F64::extract(&v)?;
            return Ok(h.as_slice()?.to_vec());
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires 1D array parameter {}",
        keys.join(" or ")
    )))
}

fn req_mat_f64<'py>(
    params: &Bound<'py, PyDict>,
    keys: &[&str],
    dist_name: &str,
) -> PyResult<Array2F64<'py>> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return Array2F64::extract(&v);
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires 2D matrix parameter {}",
        keys.join(" or ")
    )))
}

/// Element-count threshold above which continuous distribution evaluators switch to Rayon.
const DIST_PAR_THRESHOLD: usize = 4_096;
/// Minimum Rayon chunk size for distribution array kernels.
const DIST_PAR_MIN_CHUNK: usize = 1_024;

/// Zero-copy 1D `f64` input holder supporting either a Python scalar or a contiguous 1D array.
enum F64Input<'py> {
    Scalar([f64; 1]),
    Array(Array1F64<'py>),
}

impl<'py> F64Input<'py> {
    fn extract(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(scalar) = obj.extract::<f64>() {
            return Ok(Self::Scalar([scalar]));
        }
        Ok(Self::Array(Array1F64::extract(obj)?))
    }

    fn as_slice(&self) -> PyResult<&[f64]> {
        match self {
            Self::Scalar(s) => Ok(s.as_slice()),
            Self::Array(a) => a.as_slice(),
        }
    }
}

fn extract_f64_1d_or_scalar(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(scalar) = obj.extract::<f64>() {
        return Ok(vec![scalar]);
    }
    let holder = Array1F64::extract(obj)?;
    Ok(holder.as_slice()?.to_vec())
}

#[inline]
fn exp_log_pdf(lp: f64) -> f64 {
    if lp.is_nan() {
        f64::NAN
    } else if lp == f64::NEG_INFINITY {
        0.0
    } else {
        lp.exp()
    }
}

#[inline]
fn log_from_cdf_sf(primary: f64, complement: f64) -> f64 {
    if primary.is_nan() {
        f64::NAN
    } else if primary <= 0.0 {
        f64::NEG_INFINITY
    } else if primary >= 1.0 {
        0.0
    } else if primary > 0.5 {
        if complement <= 0.0 {
            0.0
        } else {
            (-complement).ln_1p()
        }
    } else {
        primary.ln()
    }
}

struct ContinuousEvalOutput {
    pdf: Vec<f64>,
    log_pdf: Vec<f64>,
    cdf: Vec<f64>,
    sf: Vec<f64>,
    log_cdf: Vec<f64>,
    log_sf: Vec<f64>,
    ppf: Vec<f64>,
    isf: Vec<f64>,
    mean: Option<f64>,
    var: Option<f64>,
    skew: Option<f64>,
    kurt: Option<f64>,
    entropy: f64,
    support: (f64, f64),
}

fn pack_continuous_output<'py>(
    py: Python<'py>,
    res: ContinuousEvalOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("pdf", vec_f64_to_pyarray1(py, res.pdf))?;
    out.set_item("log_pdf", vec_f64_to_pyarray1(py, res.log_pdf))?;
    out.set_item("cdf", vec_f64_to_pyarray1(py, res.cdf))?;
    out.set_item("sf", vec_f64_to_pyarray1(py, res.sf))?;
    out.set_item("log_cdf", vec_f64_to_pyarray1(py, res.log_cdf))?;
    out.set_item("log_sf", vec_f64_to_pyarray1(py, res.log_sf))?;
    out.set_item("ppf", vec_f64_to_pyarray1(py, res.ppf))?;
    out.set_item("isf", vec_f64_to_pyarray1(py, res.isf))?;
    out.set_item("mean", res.mean)?;
    out.set_item("variance", res.var)?;
    out.set_item("skewness", res.skew)?;
    out.set_item("excess_kurtosis", res.kurt)?;
    out.set_item("entropy", res.entropy)?;
    out.set_item("support", res.support)?;
    Ok(out)
}

fn eval_student_t_continuous(dist: &StudentT, xs: &[f64], ps: &[f64]) -> ContinuousEvalOutput {
    let nx = xs.len();
    let np = ps.len();
    let n_threads = rayon::current_num_threads();

    let (pdf, log_pdf, cdf, sf, log_cdf, log_sf) = if nx == 0 {
        (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    } else {
        let mut pdf = vec![0.0_f64; nx];
        let mut log_pdf = vec![0.0_f64; nx];
        let mut cdf = vec![0.0_f64; nx];
        let mut sf = vec![0.0_f64; nx];
        let mut log_cdf = vec![0.0_f64; nx];
        let mut log_sf = vec![0.0_f64; nx];

        if nx >= DIST_PAR_THRESHOLD && n_threads > 1 {
            let chunk_len = nx
                .div_ceil(n_threads)
                .next_multiple_of(64)
                .max(DIST_PAR_MIN_CHUNK);
            xs.par_chunks(chunk_len)
                .zip(
                    pdf.par_chunks_mut(chunk_len)
                        .zip(log_pdf.par_chunks_mut(chunk_len)),
                )
                .zip(
                    cdf.par_chunks_mut(chunk_len)
                        .zip(sf.par_chunks_mut(chunk_len))
                        .zip(
                            log_cdf
                                .par_chunks_mut(chunk_len)
                                .zip(log_sf.par_chunks_mut(chunk_len)),
                        ),
                )
                .for_each(|((x_c, (pdf_c, lp_c)), ((cdf_c, sf_c), (lc_c, ls_c)))| {
                    for (i, &v) in x_c.iter().enumerate() {
                        let lp = dist.log_pdf(v);
                        lp_c[i] = lp;
                        pdf_c[i] = exp_log_pdf(lp);
                        let (c, s) = dist.cdf_sf_pair(v);
                        cdf_c[i] = c;
                        sf_c[i] = s;
                        lc_c[i] = log_from_cdf_sf(c, s);
                        ls_c[i] = log_from_cdf_sf(s, c);
                    }
                });
        } else {
            for (i, &v) in xs.iter().enumerate() {
                let lp = dist.log_pdf(v);
                log_pdf[i] = lp;
                pdf[i] = exp_log_pdf(lp);
                let (c, s) = dist.cdf_sf_pair(v);
                cdf[i] = c;
                sf[i] = s;
                log_cdf[i] = log_from_cdf_sf(c, s);
                log_sf[i] = log_from_cdf_sf(s, c);
            }
        }
        (pdf, log_pdf, cdf, sf, log_cdf, log_sf)
    };

    let (ppf, isf) = if np == 0 {
        (Vec::new(), Vec::new())
    } else {
        let mut ppf = vec![0.0_f64; np];
        let mut isf = vec![0.0_f64; np];
        if np >= DIST_PAR_THRESHOLD && n_threads > 1 {
            let chunk_len = np
                .div_ceil(n_threads)
                .next_multiple_of(64)
                .max(DIST_PAR_MIN_CHUNK);
            ppf.par_chunks_mut(chunk_len)
                .zip(isf.par_chunks_mut(chunk_len))
                .zip(ps.par_chunks(chunk_len))
                .for_each(|((ppf_c, isf_c), p_c)| {
                    dist.ppf_isf_slice(p_c, ppf_c, isf_c);
                });
        } else {
            dist.ppf_isf_slice(ps, &mut ppf, &mut isf);
        }
        (ppf, isf)
    };

    ContinuousEvalOutput {
        pdf,
        log_pdf,
        cdf,
        sf,
        log_cdf,
        log_sf,
        ppf,
        isf,
        mean: dist.mean(),
        var: dist.variance(),
        skew: dist.skewness(),
        kurt: dist.excess_kurtosis(),
        entropy: dist.entropy(),
        support: dist.support(),
    }
}

fn eval_continuous_impl<D: ContinuousDist + Sync + ?Sized>(
    dist: &D,
    xs: &[f64],
    ps: &[f64],
) -> ContinuousEvalOutput {
    let nx = xs.len();
    let np = ps.len();
    let n_threads = rayon::current_num_threads();

    let (pdf, log_pdf, cdf, sf, log_cdf, log_sf) = if nx == 0 {
        (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    } else if nx >= DIST_PAR_THRESHOLD && n_threads > 1 {
        let mut pdf = vec![0.0_f64; nx];
        let mut log_pdf = vec![0.0_f64; nx];
        let mut cdf = vec![0.0_f64; nx];
        let mut sf = vec![0.0_f64; nx];
        let mut log_cdf = vec![0.0_f64; nx];
        let mut log_sf = vec![0.0_f64; nx];
        let chunk_len = nx
            .div_ceil(n_threads)
            .next_multiple_of(64)
            .max(DIST_PAR_MIN_CHUNK);
        xs.par_chunks(chunk_len)
            .zip(
                pdf.par_chunks_mut(chunk_len)
                    .zip(log_pdf.par_chunks_mut(chunk_len)),
            )
            .zip(
                cdf.par_chunks_mut(chunk_len)
                    .zip(sf.par_chunks_mut(chunk_len))
                    .zip(
                        log_cdf
                            .par_chunks_mut(chunk_len)
                            .zip(log_sf.par_chunks_mut(chunk_len)),
                    ),
            )
            .for_each(|((x_c, (pdf_c, lp_c)), ((cdf_c, sf_c), (lc_c, ls_c)))| {
                for (i, &v) in x_c.iter().enumerate() {
                    let lp = dist.log_pdf(v);
                    lp_c[i] = lp;
                    pdf_c[i] = exp_log_pdf(lp);
                    cdf_c[i] = dist.cdf(v);
                    sf_c[i] = dist.sf(v);
                    lc_c[i] = dist.log_cdf(v);
                    ls_c[i] = dist.log_sf(v);
                }
            });
        (pdf, log_pdf, cdf, sf, log_cdf, log_sf)
    } else {
        let mut pdf = Vec::with_capacity(nx);
        let mut log_pdf = Vec::with_capacity(nx);
        let mut cdf = Vec::with_capacity(nx);
        let mut sf = Vec::with_capacity(nx);
        let mut log_cdf = Vec::with_capacity(nx);
        let mut log_sf = Vec::with_capacity(nx);
        for &v in xs {
            let lp = dist.log_pdf(v);
            log_pdf.push(lp);
            pdf.push(exp_log_pdf(lp));
            cdf.push(dist.cdf(v));
            sf.push(dist.sf(v));
            log_cdf.push(dist.log_cdf(v));
            log_sf.push(dist.log_sf(v));
        }
        (pdf, log_pdf, cdf, sf, log_cdf, log_sf)
    };

    let (ppf, isf) = if np == 0 {
        (Vec::new(), Vec::new())
    } else if np >= DIST_PAR_THRESHOLD && n_threads > 1 {
        let mut ppf = vec![0.0_f64; np];
        let mut isf = vec![0.0_f64; np];
        let chunk_len = np
            .div_ceil(n_threads)
            .next_multiple_of(64)
            .max(DIST_PAR_MIN_CHUNK);
        ppf.par_chunks_mut(chunk_len)
            .zip(isf.par_chunks_mut(chunk_len))
            .zip(ps.par_chunks(chunk_len))
            .for_each(|((ppf_c, isf_c), p_c)| {
                for (i, &p) in p_c.iter().enumerate() {
                    ppf_c[i] = dist.ppf(p);
                    isf_c[i] = dist.isf(p);
                }
            });
        (ppf, isf)
    } else {
        let mut ppf = Vec::with_capacity(np);
        let mut isf = Vec::with_capacity(np);
        for &p in ps {
            ppf.push(dist.ppf(p));
            isf.push(dist.isf(p));
        }
        (ppf, isf)
    };

    ContinuousEvalOutput {
        pdf,
        log_pdf,
        cdf,
        sf,
        log_cdf,
        log_sf,
        ppf,
        isf,
        mean: dist.mean(),
        var: dist.variance(),
        skew: dist.skewness(),
        kurt: dist.excess_kurtosis(),
        entropy: dist.entropy(),
        support: dist.support(),
    }
}

struct DynContinuousDist(Box<dyn ContinuousDist + Send + Sync>);

impl ContinuousDist for DynContinuousDist {
    fn pdf(&self, x: f64) -> f64 {
        self.0.pdf(x)
    }

    fn log_pdf(&self, x: f64) -> f64 {
        self.0.log_pdf(x)
    }

    fn cdf(&self, x: f64) -> f64 {
        self.0.cdf(x)
    }

    fn sf(&self, x: f64) -> f64 {
        self.0.sf(x)
    }

    fn log_cdf(&self, x: f64) -> f64 {
        self.0.log_cdf(x)
    }

    fn log_sf(&self, x: f64) -> f64 {
        self.0.log_sf(x)
    }

    fn ppf(&self, p: f64) -> f64 {
        self.0.ppf(p)
    }

    fn isf(&self, q: f64) -> f64 {
        self.0.isf(q)
    }

    fn mean(&self) -> Option<f64> {
        self.0.mean()
    }

    fn variance(&self) -> Option<f64> {
        self.0.variance()
    }

    fn skewness(&self) -> Option<f64> {
        self.0.skewness()
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        self.0.excess_kurtosis()
    }

    fn entropy(&self) -> f64 {
        self.0.entropy()
    }

    fn support(&self) -> (f64, f64) {
        self.0.support()
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.0.sample(rng)
    }

    fn sample_vec(&self, rng: &mut SoRng, n: usize) -> Vec<f64> {
        self.0.sample_vec(rng, n)
    }
}

fn parse_mixture_components(components: &Bound<'_, PyAny>) -> PyResult<Vec<DynContinuousDist>> {
    let iter = components.try_iter().map_err(|_| {
        PyValueError::new_err("components must be a sequence of (name, params_dict) tuples")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        let (comp_name, comp_params): (String, Bound<'_, PyDict>) =
            elem.extract().map_err(|_| {
                PyValueError::new_err("each component must be a (name: str, params: dict) tuple")
            })?;
        out.push(DynContinuousDist(build_continuous(
            &comp_name,
            &comp_params,
        )?));
    }
    Ok(out)
}

fn build_continuous(
    name: &str,
    params: &Bound<'_, PyDict>,
) -> PyResult<Box<dyn ContinuousDist + Send + Sync>> {
    let dist: Box<dyn ContinuousDist + Send + Sync> = match name {
        "normal" => Box::new(
            Normal::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                opt_f64(params, &["sigma", "scale"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "lognormal" => Box::new(
            LogNormal::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                opt_f64(params, &["sigma", "scale"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "half_normal" => Box::new(
            HalfNormal::new(opt_f64(params, &["sigma", "scale"], 1.0)?).map_err(so_err_to_py)?,
        ),
        "truncated_normal" => Box::new(
            TruncatedNormal::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                opt_f64(params, &["sigma", "scale"], 1.0)?,
                req_f64(params, &["low", "a"], name)?,
                req_f64(params, &["high", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "student_t" => {
            Box::new(StudentT::new(req_f64(params, &["df", "nu"], name)?).map_err(so_err_to_py)?)
        }
        "noncentral_t" => Box::new(
            NoncentralT::new(
                req_f64(params, &["df", "nu"], name)?,
                req_f64(params, &["nc", "ncp"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "cauchy" => Box::new(
            Cauchy::new(
                opt_f64(params, &["loc", "x0"], 0.0)?,
                opt_f64(params, &["scale", "gamma"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "laplace" => Box::new(
            Laplace::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "b"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "logistic" => Box::new(
            Logistic::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "s"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "uniform" => Box::new(
            Uniform::new(
                opt_f64(params, &["low", "a"], 0.0)?,
                opt_f64(params, &["high", "b"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "exponential" => {
            if has_key(params, "scale")? {
                Box::new(
                    Exponential::from_scale(req_f64(params, &["scale"], name)?)
                        .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    Exponential::new(opt_f64(params, &["rate", "lam", "lambda"], 1.0)?)
                        .map_err(so_err_to_py)?,
                )
            }
        }
        "gamma" => {
            let shape = req_f64(params, &["shape", "a", "alpha"], name)?;
            if has_key(params, "scale")? && !has_key(params, "rate")? {
                Box::new(
                    Gamma::from_shape_scale(shape, req_f64(params, &["scale"], name)?)
                        .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    Gamma::new(shape, opt_f64(params, &["rate", "beta"], 1.0)?)
                        .map_err(so_err_to_py)?,
                )
            }
        }
        "invgamma" => Box::new(
            InverseGamma::new(
                req_f64(params, &["shape", "a", "alpha"], name)?,
                opt_f64(params, &["scale", "beta"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "chi2" => Box::new(ChiSquared::new(req_f64(params, &["df"], name)?).map_err(so_err_to_py)?),
        "noncentral_chi2" => Box::new(
            NoncentralChiSquared::new(
                req_f64(params, &["df"], name)?,
                req_f64(params, &["nc", "ncp"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "f" => Box::new(
            FisherF::new(
                req_f64(params, &["df1", "dfn"], name)?,
                req_f64(params, &["df2", "dfd"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "noncentral_f" => Box::new(
            NoncentralF::new(
                req_f64(params, &["df1", "dfn"], name)?,
                req_f64(params, &["df2", "dfd"], name)?,
                req_f64(params, &["nc", "ncp"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "beta" => Box::new(
            Beta::new(
                req_f64(params, &["alpha", "a"], name)?,
                req_f64(params, &["beta", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "beta_prime" => Box::new(
            BetaPrime::new(
                req_f64(params, &["alpha", "a"], name)?,
                req_f64(params, &["beta", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "skewnorm" => Box::new(
            SkewNormal::new(
                opt_f64(params, &["loc", "xi"], 0.0)?,
                opt_f64(params, &["scale", "omega"], 1.0)?,
                req_f64(params, &["alpha", "a"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "hansen_skew_t" => Box::new(
            HansenSkewT::new(
                req_f64(params, &["nu", "df"], name)?,
                req_f64(params, &["lambda", "lam"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "ged" => {
            let beta = req_f64(params, &["beta", "shape"], name)?;
            let unit_var = params
                .get_item("unit_variance")?
                .map_or(Ok(false), |v| v.extract::<bool>())?;
            if unit_var {
                Box::new(GeneralizedError::unit_variance(beta).map_err(so_err_to_py)?)
            } else {
                Box::new(
                    GeneralizedError::new(
                        opt_f64(params, &["loc", "mu"], 0.0)?,
                        opt_f64(params, &["scale", "sigma"], 1.0)?,
                        beta,
                    )
                    .map_err(so_err_to_py)?,
                )
            }
        }
        "weibull" => Box::new(
            Weibull::new(
                req_f64(params, &["shape", "c", "k"], name)?,
                opt_f64(params, &["scale", "lam", "lambda"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "loglogistic" => Box::new(
            LogLogistic::new(
                req_f64(params, &["shape", "c", "beta"], name)?,
                opt_f64(params, &["scale", "alpha"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "invgauss" => Box::new(
            InverseGaussian::new(
                req_f64(params, &["mu"], name)?,
                req_f64(params, &["lambda", "lam", "shape"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "gompertz" => Box::new(
            Gompertz::new(
                req_f64(params, &["shape", "c", "eta"], name)?,
                opt_f64(params, &["scale", "b"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "generalized_gamma" => {
            if has_key(params, "a")? && has_key(params, "c")? {
                Box::new(
                    GeneralizedGamma::from_scipy(
                        req_f64(params, &["a"], name)?,
                        req_f64(params, &["c"], name)?,
                        opt_f64(params, &["scale"], 1.0)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    GeneralizedGamma::new(
                        opt_f64(params, &["scale"], 1.0)?,
                        req_f64(params, &["d"], name)?,
                        req_f64(params, &["p"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            }
        }
        "rayleigh" => Box::new(
            Rayleigh::new(opt_f64(params, &["scale", "sigma"], 1.0)?).map_err(so_err_to_py)?,
        ),
        "gumbel" => Box::new(
            Gumbel::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "beta"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "gev" => Box::new(
            GeneralizedExtremeValue::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "sigma"], 1.0)?,
                req_f64(params, &["shape", "xi", "c"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "gpd" => Box::new(
            GeneralizedPareto::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "sigma"], 1.0)?,
                req_f64(params, &["shape", "xi", "c"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "pareto" => Box::new(
            Pareto::new(
                opt_f64(params, &["scale", "xm"], 1.0)?,
                req_f64(params, &["shape", "alpha", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "vonmises" => Box::new(
            VonMises::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                req_f64(params, &["kappa"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "truncated" => {
            let base_name = params
                .get_item("base_name")?
                .ok_or_else(|| {
                    PyValueError::new_err("distribution `truncated` requires `base_name`")
                })?
                .extract::<String>()?;
            let base_params_obj = params.get_item("base_params")?.ok_or_else(|| {
                PyValueError::new_err("distribution `truncated` requires `base_params`")
            })?;
            let base_params = base_params_obj
                .cast::<PyDict>()
                .map_err(|_| PyValueError::new_err("`base_params` must be a dict"))?;
            let inner = DynContinuousDist(build_continuous(&base_name, base_params)?);
            let lo = opt_f64(params, &["lo", "low", "a"], f64::NEG_INFINITY)?;
            let hi = opt_f64(params, &["hi", "high", "b"], f64::INFINITY)?;
            Box::new(Truncated::new(inner, lo, hi).map_err(so_err_to_py)?)
        }
        "censored" => {
            let base_name = params
                .get_item("base_name")?
                .ok_or_else(|| {
                    PyValueError::new_err("distribution `censored` requires `base_name`")
                })?
                .extract::<String>()?;
            let base_params_obj = params.get_item("base_params")?.ok_or_else(|| {
                PyValueError::new_err("distribution `censored` requires `base_params`")
            })?;
            let base_params = base_params_obj
                .cast::<PyDict>()
                .map_err(|_| PyValueError::new_err("`base_params` must be a dict"))?;
            let inner = DynContinuousDist(build_continuous(&base_name, base_params)?);
            let lo = match params.get_item("lo")? {
                Some(v) if !v.is_none() => Some(v.extract::<f64>()?),
                _ => None,
            };
            let hi = match params.get_item("hi")? {
                Some(v) if !v.is_none() => Some(v.extract::<f64>()?),
                _ => None,
            };
            Box::new(Censored::new(inner, lo, hi).map_err(so_err_to_py)?)
        }
        "mixture" => {
            let comps_obj = params.get_item("components")?.ok_or_else(|| {
                PyValueError::new_err("distribution `mixture` requires `components`")
            })?;
            let comps = parse_mixture_components(&comps_obj)?;
            let weights = req_vec_f64(params, &["weights"], name)?;
            Box::new(Mixture::new(comps, weights).map_err(so_err_to_py)?)
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown continuous distribution `{other}`"
            )));
        }
    };
    Ok(dist)
}

fn build_discrete(
    name: &str,
    params: &Bound<'_, PyDict>,
) -> PyResult<Box<dyn DiscreteDist + Send + Sync>> {
    let dist: Box<dyn DiscreteDist + Send + Sync> = match name {
        "bernoulli" => {
            Box::new(Bernoulli::new(req_f64(params, &["p"], name)?).map_err(so_err_to_py)?)
        }
        "binomial" => Box::new(
            Binomial::new(
                req_u64(params, &["n"], name)?,
                req_f64(params, &["p"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "betabinom" => Box::new(
            BetaBinomial::new(
                req_u64(params, &["n"], name)?,
                req_f64(params, &["alpha", "a"], name)?,
                req_f64(params, &["beta", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "poisson" => Box::new(
            Poisson::new(req_f64(params, &["lambda", "lam", "mu"], name)?).map_err(so_err_to_py)?,
        ),
        "negbin" => {
            if has_key(params, "mu")? && has_key(params, "alpha")? {
                Box::new(
                    NegativeBinomial::from_mean_dispersion(
                        req_f64(params, &["mu"], name)?,
                        req_f64(params, &["alpha"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    NegativeBinomial::new(
                        req_f64(params, &["r", "n"], name)?,
                        req_f64(params, &["p"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            }
        }
        "zip" => Box::new(
            ZeroInflatedPoisson::new(
                req_f64(params, &["pi", "p_zero"], name)?,
                req_f64(params, &["lambda", "lam", "mu"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "zinb" => {
            let pi = req_f64(params, &["pi", "p_zero"], name)?;
            if has_key(params, "mu")? && has_key(params, "alpha")? {
                Box::new(
                    ZeroInflatedNegBin::from_mean_dispersion(
                        pi,
                        req_f64(params, &["mu"], name)?,
                        req_f64(params, &["alpha"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    ZeroInflatedNegBin::new(
                        pi,
                        req_f64(params, &["r", "n"], name)?,
                        req_f64(params, &["p"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            }
        }
        "geometric" => {
            Box::new(Geometric::new(req_f64(params, &["p"], name)?).map_err(so_err_to_py)?)
        }
        "hypergeom" => Box::new(
            Hypergeometric::new(
                req_u64(params, &["population", "M", "total"], name)?,
                req_u64(params, &["successes", "K", "n"], name)?,
                req_u64(params, &["draws", "N"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "discrete_uniform" => Box::new(
            DiscreteUniform::new(
                req_i64(params, &["low"], name)?,
                req_i64(params, &["high"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "categorical" => Box::new(
            Categorical::new(req_vec_f64(params, &["probs", "p"], name)?).map_err(so_err_to_py)?,
        ),
        "skellam" => Box::new(
            Skellam::new(
                req_f64(params, &["mu1"], name)?,
                req_f64(params, &["mu2"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "zipf" => Box::new(Zipf::new(req_f64(params, &["a", "s"], name)?).map_err(so_err_to_py)?),
        "cmp" => Box::new(
            ConwayMaxwellPoisson::new(
                req_f64(params, &["lambda", "lam"], name)?,
                req_f64(params, &["nu"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown discrete distribution `{other}`"
            )));
        }
    };
    Ok(dist)
}

/// Frozen rich result handle returned by continuous distribution evaluators
/// (`eval_continuous`, `eval_truncated`, `eval_censored`, `eval_mixture`).
#[pyclass(
    frozen,
    mapping,
    name = "ContinuousEvalResult",
    module = "statoxide.dist"
)]
struct PyContinuousEvalResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyContinuousEvalResult, "ContinuousEvalResult");

/// Frozen rich result handle returned by `eval_discrete`.
#[pyclass(
    frozen,
    mapping,
    name = "DiscreteEvalResult",
    module = "statoxide.dist"
)]
struct PyDiscreteEvalResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyDiscreteEvalResult, "DiscreteEvalResult");

/// Frozen rich result handle returned by `eval_multivariate`.
#[pyclass(
    frozen,
    mapping,
    name = "MultivariateEvalResult",
    module = "statoxide.dist"
)]
struct PyMultivariateEvalResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyMultivariateEvalResult, "MultivariateEvalResult");

/// Frozen rich result handle returned by `bijector_forward`.
#[pyclass(
    frozen,
    mapping,
    name = "BijectorForwardResult",
    module = "statoxide.dist"
)]
struct PyBijectorForwardResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyBijectorForwardResult, "BijectorForwardResult");

/// Evaluate a continuous distribution family across evaluation points `x` and optional
/// quantile probabilities `probs`.
///
/// Returns a frozen `ContinuousEvalResult` with keys `pdf`, `log_pdf`, `cdf`, `sf`, `log_cdf`,
/// `log_sf`, `ppf`, `isf`, `mean`, `variance`, `skewness`, `excess_kurtosis`, `entropy`, `support`.
#[pyfunction]
#[pyo3(signature = (name, params, x, probs = None))]
fn eval_continuous<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    x: &Bound<'py, PyAny>,
    probs: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyContinuousEvalResult> {
    let x_holder = F64Input::extract(x)?;
    let xs = x_holder.as_slice()?;
    let p_holder = match probs {
        Some(p) => Some(F64Input::extract(p)?),
        None => None,
    };
    let ps = match &p_holder {
        Some(h) => h.as_slice()?,
        None => &[],
    };

    let res = match name {
        "student_t" => {
            let dist =
                StudentT::new(req_f64(params, &["df", "nu"], name)?).map_err(so_err_to_py)?;
            py.detach(|| eval_student_t_continuous(&dist, xs, ps))
        }
        "normal" => {
            let dist = Normal::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                opt_f64(params, &["sigma", "scale"], 1.0)?,
            )
            .map_err(so_err_to_py)?;
            py.detach(|| eval_continuous_impl(&dist, xs, ps))
        }
        "gamma" => {
            let shape = req_f64(params, &["shape", "a", "alpha"], name)?;
            let dist = if has_key(params, "scale")? && !has_key(params, "rate")? {
                Gamma::from_shape_scale(shape, req_f64(params, &["scale"], name)?)
                    .map_err(so_err_to_py)?
            } else {
                Gamma::new(shape, opt_f64(params, &["rate", "beta"], 1.0)?).map_err(so_err_to_py)?
            };
            py.detach(|| eval_continuous_impl(&dist, xs, ps))
        }
        "beta" => {
            let dist = Beta::new(
                req_f64(params, &["alpha", "a"], name)?,
                req_f64(params, &["beta", "b"], name)?,
            )
            .map_err(so_err_to_py)?;
            py.detach(|| eval_continuous_impl(&dist, xs, ps))
        }
        _ => {
            let dist = build_continuous(name, params)?;
            py.detach(|| eval_continuous_impl(&*dist, xs, ps))
        }
    };

    Ok(PyContinuousEvalResult::from_dict(pack_continuous_output(
        py, res,
    )?))
}

/// Evaluate a discrete distribution family across integer points `k` and optional
/// quantile probabilities `probs`.
///
/// Returns a frozen `DiscreteEvalResult` with keys `pmf`, `log_pmf`, `cdf`, `sf`, `ppf`, `isf`,
/// `mean`, `variance`, `entropy`, `support`.
#[pyfunction]
#[pyo3(signature = (name, params, k, probs = None))]
fn eval_discrete<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    k: &Bound<'py, PyAny>,
    probs: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyDiscreteEvalResult> {
    let dist = build_discrete(name, params)?;
    let ks = extract_i64_vec(k)?;
    let ps = match probs {
        Some(p) => extract_f64_1d_or_scalar(p)?,
        None => Vec::new(),
    };

    let (pmf, log_pmf, cdf, sf, ppf, isf, mean, var, entropy, support) = py.detach(|| {
        let pmf: Vec<f64> = ks.iter().map(|&ki| dist.pmf(ki)).collect();
        let log_pmf: Vec<f64> = ks.iter().map(|&ki| dist.log_pmf(ki)).collect();
        let cdf: Vec<f64> = ks.iter().map(|&ki| dist.cdf(ki)).collect();
        let sf: Vec<f64> = ks.iter().map(|&ki| dist.sf(ki)).collect();
        let ppf: Vec<i64> = ps.iter().map(|&p| dist.ppf(p)).collect();
        let isf: Vec<i64> = ps.iter().map(|&q| dist.ppf(1.0 - q)).collect();
        (
            pmf,
            log_pmf,
            cdf,
            sf,
            ppf,
            isf,
            dist.mean(),
            dist.variance(),
            dist.entropy(),
            dist.support(),
        )
    });

    let out = PyDict::new(py);
    out.set_item("pmf", vec_f64_to_pyarray1(py, pmf))?;
    out.set_item("log_pmf", vec_f64_to_pyarray1(py, log_pmf))?;
    out.set_item("cdf", vec_f64_to_pyarray1(py, cdf))?;
    out.set_item("sf", vec_f64_to_pyarray1(py, sf))?;
    out.set_item("ppf", vec_i64_to_pyarray1(py, ppf))?;
    out.set_item("isf", vec_i64_to_pyarray1(py, isf))?;
    out.set_item("mean", mean)?;
    out.set_item("variance", var)?;
    out.set_item("entropy", entropy)?;
    out.set_item("support", support)?;
    Ok(PyDiscreteEvalResult::from_dict(out))
}

fn eval_vector_mv<'py, D: MultivariateDist + Send + Sync>(
    py: Python<'py>,
    dist: &D,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    if let Ok(mat_holder) = Array2F64::extract(x) {
        let m = mat_holder.as_mat_ref()?;
        let n = m.nrows();
        let d = m.ncols();
        let (log_pdfs, pdfs, mean, cov, entropy) = py
            .detach(|| {
                let mut lps = Vec::with_capacity(n);
                let mut ps = Vec::with_capacity(n);
                let mut row = vec![0.0_f64; d];
                for i in 0..n {
                    for (j, slot) in row.iter_mut().enumerate() {
                        *slot = m[(i, j)];
                    }
                    let lp = dist.log_pdf(&row)?;
                    lps.push(lp);
                    ps.push(if lp == f64::NEG_INFINITY {
                        0.0
                    } else {
                        lp.exp()
                    });
                }
                Ok((lps, ps, dist.mean(), dist.cov()?, dist.entropy()))
            })
            .map_err(so_err_to_py)?;
        out.set_item("log_pdf", vec_f64_to_pyarray1(py, log_pdfs))?;
        out.set_item("pdf", vec_f64_to_pyarray1(py, pdfs))?;
        out.set_item("mean", vec_f64_to_pyarray1(py, mean))?;
        match cov {
            Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
            None => out.set_item("cov", py.None())?,
        }
        out.set_item("entropy", entropy)?;
    } else {
        let x_holder = Array1F64::extract(x)?;
        let x_slice = x_holder.as_slice()?;
        let (lp, p, mean, cov, entropy) = py
            .detach(|| {
                let lp = dist.log_pdf(x_slice)?;
                let p = if lp == f64::NEG_INFINITY {
                    0.0
                } else {
                    lp.exp()
                };
                Ok((lp, p, dist.mean(), dist.cov()?, dist.entropy()))
            })
            .map_err(so_err_to_py)?;
        out.set_item("log_pdf", lp)?;
        out.set_item("pdf", p)?;
        out.set_item("mean", vec_f64_to_pyarray1(py, mean))?;
        match cov {
            Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
            None => out.set_item("cov", py.None())?,
        }
        out.set_item("entropy", entropy)?;
    }
    Ok(out)
}

fn build_mvn(params: &Bound<'_, PyDict>, name: &str) -> PyResult<MultivariateNormal> {
    let mean = req_vec_f64(params, &["mean", "mu", "loc"], name)?;
    if has_key(params, "precision")? {
        let prec = req_mat_f64(params, &["precision"], name)?;
        MultivariateNormal::from_precision(mean, prec.as_mat_ref()?).map_err(so_err_to_py)
    } else {
        let cov = req_mat_f64(params, &["cov", "sigma"], name)?;
        MultivariateNormal::new(mean, cov.as_mat_ref()?).map_err(so_err_to_py)
    }
}

fn build_mvt(params: &Bound<'_, PyDict>, name: &str) -> PyResult<MultivariateStudentT> {
    let loc = req_vec_f64(params, &["loc", "mean", "mu"], name)?;
    let scale = req_mat_f64(params, &["scale", "cov", "sigma"], name)?;
    let df = req_f64(params, &["df", "nu"], name)?;
    MultivariateStudentT::new(loc, scale.as_mat_ref()?, df).map_err(so_err_to_py)
}

fn build_dirichlet(params: &Bound<'_, PyDict>, name: &str) -> PyResult<Dirichlet> {
    let alpha = req_vec_f64(params, &["alpha"], name)?;
    Dirichlet::new(alpha).map_err(so_err_to_py)
}

fn build_multinomial(params: &Bound<'_, PyDict>, name: &str) -> PyResult<Multinomial> {
    let n = req_u64(params, &["n"], name)?;
    let probs = req_vec_f64(params, &["probs", "p"], name)?;
    Multinomial::new(n, probs).map_err(so_err_to_py)
}

fn build_wishart(params: &Bound<'_, PyDict>, name: &str) -> PyResult<Wishart> {
    let df = req_f64(params, &["df", "nu"], name)?;
    let scale = req_mat_f64(params, &["scale", "V"], name)?;
    Wishart::new(df, scale.as_mat_ref()?).map_err(so_err_to_py)
}

fn build_invwishart(params: &Bound<'_, PyDict>, name: &str) -> PyResult<InverseWishart> {
    let df = req_f64(params, &["df", "nu"], name)?;
    let scale = req_mat_f64(params, &["scale", "psi"], name)?;
    InverseWishart::new(df, scale.as_mat_ref()?).map_err(so_err_to_py)
}

fn build_lkj(params: &Bound<'_, PyDict>, name: &str) -> PyResult<LkjCorr> {
    let dim_u64 = req_u64(params, &["dim", "n", "d"], name)?;
    let dim =
        usize::try_from(dim_u64).map_err(|_| PyValueError::new_err("LKJ dim exceeds usize"))?;
    let eta = req_f64(params, &["eta"], name)?;
    LkjCorr::new(dim, eta).map_err(so_err_to_py)
}

fn build_matrix_normal(params: &Bound<'_, PyDict>, name: &str) -> PyResult<MatrixNormal> {
    let mean_m = req_mat_f64(params, &["mean", "M"], name)?;
    let row_cov = req_mat_f64(params, &["row_cov", "U"], name)?;
    let col_cov = req_mat_f64(params, &["col_cov", "V"], name)?;
    MatrixNormal::new(
        mean_m.as_mat_ref()?,
        row_cov.as_mat_ref()?,
        col_cov.as_mat_ref()?,
    )
    .map_err(so_err_to_py)
}

fn sample_vector_mv<'py, D: MultivariateDist + Send + Sync>(
    py: Python<'py>,
    dist: &D,
    n_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let d = dist.dim();
    let flat = py
        .detach(|| {
            let mut rng = SoRng::seed(seed);
            let mut out = Vec::with_capacity(n_samples * d);
            for _ in 0..n_samples {
                out.extend_from_slice(&dist.sample(&mut rng)?);
            }
            Ok(out)
        })
        .map_err(so_err_to_py)?;
    PyArray1::from_vec(py, flat).reshape([n_samples, d])
}

fn sample_matrix_mv<'py, F>(
    py: Python<'py>,
    nrows: usize,
    ncols: usize,
    n_samples: usize,
    seed: u64,
    draw: F,
) -> PyResult<Bound<'py, PyArray3<f64>>>
where
    F: Fn(&mut SoRng) -> SoResult<Mat<f64>> + Send + Sync,
{
    if n_samples == 0 {
        return PyArray1::from_vec(py, Vec::<f64>::new()).reshape([0, nrows, ncols]);
    }
    let mats = py
        .detach(|| {
            let mut rng = SoRng::seed(seed);
            (0..n_samples)
                .map(|_| draw(&mut rng))
                .collect::<SoResult<Vec<_>>>()
        })
        .map_err(so_err_to_py)?;
    vec_mat_to_pyarray3(py, &mats)
}

fn build_bijector(
    kind: &str,
    low: Option<f64>,
    high: Option<f64>,
    dim: Option<usize>,
) -> PyResult<Bijector> {
    match kind.to_ascii_lowercase().as_str() {
        "identity" => Ok(Bijector::Identity),
        "exp" => Ok(Bijector::Exp),
        "lower_bound" => {
            let a = low.ok_or_else(|| {
                PyValueError::new_err("bijector `lower_bound` requires `low` parameter")
            })?;
            Bijector::lower_bound(a).map_err(so_err_to_py)
        }
        "upper_bound" => {
            let b = high.ok_or_else(|| {
                PyValueError::new_err("bijector `upper_bound` requires `high` parameter")
            })?;
            Bijector::upper_bound(b).map_err(so_err_to_py)
        }
        "interval" => {
            let a = low.ok_or_else(|| {
                PyValueError::new_err("bijector `interval` requires `low` parameter")
            })?;
            let b = high.ok_or_else(|| {
                PyValueError::new_err("bijector `interval` requires `high` parameter")
            })?;
            Bijector::interval(a, b).map_err(so_err_to_py)
        }
        "simplex" => Ok(Bijector::Simplex),
        "ordered" => Ok(Bijector::Ordered),
        "cholesky_corr" => {
            let d = dim.ok_or_else(|| {
                PyValueError::new_err("bijector `cholesky_corr` requires `dim` parameter")
            })?;
            Bijector::cholesky_corr(d).map_err(so_err_to_py)
        }
        "lower_cholesky_pos_diag" => {
            let d = dim.ok_or_else(|| {
                PyValueError::new_err("bijector `lower_cholesky_pos_diag` requires `dim` parameter")
            })?;
            Bijector::lower_cholesky_pos_diag(d).map_err(so_err_to_py)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown bijector `{other}` (expected 'identity', 'exp', 'lower_bound', 'upper_bound', \
             'interval', 'simplex', 'ordered', 'cholesky_corr', or 'lower_cholesky_pos_diag')"
        ))),
    }
}

/// Evaluate a multivariate or matrix-variate distribution (`mvn`, `mvt`, `dirichlet`,
/// `multinomial`, `wishart`, `invwishart`, `lkj_cholesky`, `lkj_corr`, `matrix_normal`).
///
/// Returns a frozen `MultivariateEvalResult` with keys `log_pdf`, `pdf`, `mean`, `cov`, `entropy`.
#[pyfunction]
fn eval_multivariate<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    x: &Bound<'py, PyAny>,
) -> PyResult<PyMultivariateEvalResult> {
    let out = match name {
        "mvn" => {
            let dist = build_mvn(params, name)?;
            eval_vector_mv(py, &dist, x)?
        }
        "mvt" => {
            let dist = build_mvt(params, name)?;
            eval_vector_mv(py, &dist, x)?
        }
        "dirichlet" => {
            let dist = build_dirichlet(params, name)?;
            eval_vector_mv(py, &dist, x)?
        }
        "multinomial" => {
            let dist = build_multinomial(params, name)?;
            eval_vector_mv(py, &dist, x)?
        }
        "wishart" => {
            let dist = build_wishart(params, name)?;
            let d = dist.matrix_dim();
            let lp = if let Ok(mat_holder) = Array2F64::extract(x) {
                let x_ref = mat_holder.as_mat_ref()?;
                py.detach(|| dist.log_pdf_mat(x_ref))
                    .map_err(so_err_to_py)?
            } else {
                let vec_holder = Array1F64::extract(x)?;
                let slice = vec_holder.as_slice()?;
                py.detach(|| {
                    let m = mat_ref_row_major(slice, d, d)?;
                    dist.log_pdf_mat(m)
                })
                .map_err(so_err_to_py)?
            };
            let pdf = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp()
            };
            let out = PyDict::new(py);
            out.set_item("log_pdf", lp)?;
            out.set_item("pdf", pdf)?;
            out.set_item("mean", mat_to_pyarray2(py, dist.mean_mat().as_ref())?)?;
            match dist.cov().map_err(so_err_to_py)? {
                Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
                None => out.set_item("cov", py.None())?,
            }
            out.set_item("entropy", dist.entropy())?;
            out
        }
        "invwishart" => {
            let dist = build_invwishart(params, name)?;
            let d = dist.matrix_dim();
            let lp = if let Ok(mat_holder) = Array2F64::extract(x) {
                let x_ref = mat_holder.as_mat_ref()?;
                py.detach(|| dist.log_pdf_mat(x_ref))
                    .map_err(so_err_to_py)?
            } else {
                let vec_holder = Array1F64::extract(x)?;
                let slice = vec_holder.as_slice()?;
                py.detach(|| {
                    let m = mat_ref_row_major(slice, d, d)?;
                    dist.log_pdf_mat(m)
                })
                .map_err(so_err_to_py)?
            };
            let pdf = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp()
            };
            let out = PyDict::new(py);
            out.set_item("log_pdf", lp)?;
            out.set_item("pdf", pdf)?;
            match dist.mean_mat() {
                Some(m) => out.set_item("mean", mat_to_pyarray2(py, m.as_ref())?)?,
                None => out.set_item("mean", py.None())?,
            }
            match dist.cov().map_err(so_err_to_py)? {
                Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
                None => out.set_item("cov", py.None())?,
            }
            out.set_item("entropy", dist.entropy())?;
            out
        }
        "lkj_cholesky" | "lkj_corr" => {
            let dist = build_lkj(params, name)?;
            let dim = dist.matrix_dim();
            let is_chol = name == "lkj_cholesky";

            let lp = if let Ok(mat_holder) = Array2F64::extract(x) {
                let x_ref = mat_holder.as_mat_ref()?;
                py.detach(|| {
                    if is_chol {
                        dist.log_pdf_cholesky(x_ref)
                    } else {
                        dist.log_pdf_mat(x_ref)
                    }
                })
                .map_err(so_err_to_py)?
            } else {
                let vec_holder = Array1F64::extract(x)?;
                let slice = vec_holder.as_slice()?;
                py.detach(|| {
                    if is_chol && slice.len() == dim * (dim + 1) / 2 {
                        dist.log_pdf_cholesky_packed(slice)
                    } else {
                        let m = mat_ref_row_major(slice, dim, dim)?;
                        if is_chol {
                            dist.log_pdf_cholesky(m)
                        } else {
                            dist.log_pdf_mat(m)
                        }
                    }
                })
                .map_err(so_err_to_py)?
            };
            let pdf = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp()
            };
            let out = PyDict::new(py);
            out.set_item("log_pdf", lp)?;
            out.set_item("pdf", pdf)?;
            out.set_item("mean", vec_f64_to_pyarray1(py, dist.mean()))?;
            match dist.cov().map_err(so_err_to_py)? {
                Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
                None => out.set_item("cov", py.None())?,
            }
            out.set_item("entropy", dist.entropy())?;
            out
        }
        "matrix_normal" => {
            let dist = build_matrix_normal(params, name)?;
            let x_holder = Array2F64::extract(x)?;
            let x_ref = x_holder.as_mat_ref()?;
            let lp = py
                .detach(|| dist.log_pdf_mat(x_ref))
                .map_err(so_err_to_py)?;
            let pdf = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp()
            };
            let out = PyDict::new(py);
            out.set_item("log_pdf", lp)?;
            out.set_item("pdf", pdf)?;
            out.set_item("mean", mat_to_pyarray2(py, dist.mean_mat())?)?;
            match dist.cov().map_err(so_err_to_py)? {
                Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
                None => out.set_item("cov", py.None())?,
            }
            out.set_item("entropy", dist.entropy())?;
            out
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown multivariate distribution `{other}`"
            )));
        }
    };
    Ok(PyMultivariateEvalResult::from_dict(out))
}

/// Draw `n_samples` deterministic variates from any continuous distribution family.
#[pyfunction]
#[pyo3(signature = (name, params, n_samples, seed = 42))]
fn sample_continuous<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let dist = build_continuous(name, params)?;
    let samples = py.detach(|| {
        let mut rng = SoRng::seed(seed);
        dist.sample_vec(&mut rng, n_samples)
    });
    Ok(vec_f64_to_pyarray1(py, samples))
}

/// Draw `n_samples` deterministic integer variates from any discrete distribution family.
#[pyfunction]
#[pyo3(signature = (name, params, n_samples, seed = 42))]
fn sample_discrete<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let dist = build_discrete(name, params)?;
    let samples = py.detach(|| {
        let mut rng = SoRng::seed(seed);
        dist.sample_vec(&mut rng, n_samples)
    });
    Ok(vec_i64_to_pyarray1(py, samples))
}

/// Draw `n_samples` deterministic realizations from any multivariate or matrix-variate
/// distribution family (`mvn`, `mvt`, `dirichlet`, `multinomial`, `wishart`, `invwishart`,
/// `lkj_cholesky`, `lkj_corr`, `matrix_normal`).
///
/// Returns a 2D array `(n_samples, dim)` for vector families and a 3D array
/// `(n_samples, nrows, ncols)` for matrix-variate families.
#[pyfunction]
#[pyo3(signature = (name, params, n_samples, seed = 42))]
fn sample_multivariate<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyAny>> {
    match name {
        "mvn" => {
            let dist = build_mvn(params, name)?;
            Ok(sample_vector_mv(py, &dist, n_samples, seed)?.into_any())
        }
        "mvt" => {
            let dist = build_mvt(params, name)?;
            Ok(sample_vector_mv(py, &dist, n_samples, seed)?.into_any())
        }
        "dirichlet" => {
            let dist = build_dirichlet(params, name)?;
            Ok(sample_vector_mv(py, &dist, n_samples, seed)?.into_any())
        }
        "multinomial" => {
            let dist = build_multinomial(params, name)?;
            Ok(sample_vector_mv(py, &dist, n_samples, seed)?.into_any())
        }
        "wishart" => {
            let dist = build_wishart(params, name)?;
            let d = dist.matrix_dim();
            Ok(sample_matrix_mv(py, d, d, n_samples, seed, |rng| dist.sample_mat(rng))?.into_any())
        }
        "invwishart" => {
            let dist = build_invwishart(params, name)?;
            let d = dist.matrix_dim();
            Ok(sample_matrix_mv(py, d, d, n_samples, seed, |rng| dist.sample_mat(rng))?.into_any())
        }
        "lkj_cholesky" => {
            let dist = build_lkj(params, name)?;
            let d = dist.matrix_dim();
            Ok(sample_matrix_mv(py, d, d, n_samples, seed, |rng| {
                Ok(dist.sample_cholesky(rng))
            })?
            .into_any())
        }
        "lkj_corr" => {
            let dist = build_lkj(params, name)?;
            let d = dist.matrix_dim();
            Ok(sample_matrix_mv(py, d, d, n_samples, seed, |rng| dist.sample_mat(rng))?.into_any())
        }
        "matrix_normal" => {
            let dist = build_matrix_normal(params, name)?;
            let (nr, nc) = dist.shape();
            Ok(
                sample_matrix_mv(py, nr, nc, n_samples, seed, |rng| dist.sample_mat(rng))?
                    .into_any(),
            )
        }
        other => Err(PyValueError::new_err(format!(
            "unknown multivariate distribution `{other}`"
        ))),
    }
}

/// Apply the forward bijector transform $x = T(z)$ and return a frozen
/// `BijectorForwardResult` (`constrained`, `log_det_jacobian`).
#[pyfunction]
#[pyo3(signature = (kind, z, low = None, high = None, dim = None))]
fn bijector_forward<'py>(
    py: Python<'py>,
    kind: &str,
    z: &Bound<'py, PyAny>,
    low: Option<f64>,
    high: Option<f64>,
    dim: Option<usize>,
) -> PyResult<PyBijectorForwardResult> {
    let bij = build_bijector(kind, low, high, dim)?;
    let z_vec = extract_f64_1d_or_scalar(z)?;
    let (constrained, log_det_jacobian) = py
        .detach(|| {
            let x = bij.forward(&z_vec)?;
            let ldj = bij.log_det_jacobian_forward(&z_vec)?;
            Ok((x, ldj))
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("constrained", vec_f64_to_pyarray1(py, constrained))?;
    out.set_item("log_det_jacobian", log_det_jacobian)?;
    Ok(PyBijectorForwardResult::from_dict(out))
}

/// Apply the inverse bijector transform $z = T^{-1}(x)$ back to unconstrained space.
#[pyfunction]
#[pyo3(signature = (kind, x, low = None, high = None, dim = None))]
fn bijector_inverse<'py>(
    py: Python<'py>,
    kind: &str,
    x: &Bound<'py, PyAny>,
    low: Option<f64>,
    high: Option<f64>,
    dim: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let bij = build_bijector(kind, low, high, dim)?;
    let x_vec = extract_f64_1d_or_scalar(x)?;
    let z = py.detach(|| bij.inverse(&x_vec)).map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, z))
}

/// Exact log normalizing constant $\ln c_d(\eta)$ of the $d$-dimensional LKJ($\eta$) correlation prior.
#[pyfunction]
fn lkj_log_normalizer(dim: usize, eta: f64) -> PyResult<f64> {
    let dist = LkjCorr::new(dim, eta).map_err(so_err_to_py)?;
    Ok(dist.log_normalizer())
}

/// Evaluate a tail-accurate truncated continuous distribution (`so_dist::Truncated`) over `x` and `probs`.
#[pyfunction]
#[pyo3(signature = (base_name, base_params, lo, hi, x, probs = None))]
fn eval_truncated<'py>(
    py: Python<'py>,
    base_name: &str,
    base_params: &Bound<'py, PyDict>,
    lo: f64,
    hi: f64,
    x: &Bound<'py, PyAny>,
    probs: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyContinuousEvalResult> {
    let inner = DynContinuousDist(build_continuous(base_name, base_params)?);
    let dist = Truncated::new(inner, lo, hi).map_err(so_err_to_py)?;
    let x_holder = F64Input::extract(x)?;
    let p_holder = match probs {
        Some(po) => Some(F64Input::extract(po)?),
        None => None,
    };
    let xs = x_holder.as_slice()?;
    let ps = match &p_holder {
        Some(h) => h.as_slice()?,
        None => &[],
    };
    let ln_z = dist.log_normalizer();
    let res = py.detach(|| eval_continuous_impl(&dist, xs, ps));
    let out = pack_continuous_output(py, res)?;
    out.set_item("log_normalizer", ln_z)?;
    Ok(PyContinuousEvalResult::from_dict(out))
}

/// Draw `n_samples` deterministic samples from a truncated continuous distribution (`so_dist::Truncated`).
#[pyfunction]
#[pyo3(signature = (base_name, base_params, lo, hi, n_samples, seed = 42))]
fn sample_truncated<'py>(
    py: Python<'py>,
    base_name: &str,
    base_params: &Bound<'py, PyDict>,
    lo: f64,
    hi: f64,
    n_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let inner = DynContinuousDist(build_continuous(base_name, base_params)?);
    let dist = Truncated::new(inner, lo, hi).map_err(so_err_to_py)?;
    let out = py.detach(|| {
        let mut rng = SoRng::seed(seed);
        dist.sample_vec(&mut rng, n_samples)
    });
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Evaluate a Tobit / interval-censored continuous distribution (`so_dist::Censored`) over `x` and `probs`.
#[pyfunction]
#[pyo3(signature = (base_name, base_params, x, lo = None, hi = None, probs = None))]
fn eval_censored<'py>(
    py: Python<'py>,
    base_name: &str,
    base_params: &Bound<'py, PyDict>,
    x: &Bound<'py, PyAny>,
    lo: Option<f64>,
    hi: Option<f64>,
    probs: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyContinuousEvalResult> {
    let inner = DynContinuousDist(build_continuous(base_name, base_params)?);
    let dist = Censored::new(inner, lo, hi).map_err(so_err_to_py)?;
    let x_holder = F64Input::extract(x)?;
    let p_holder = match probs {
        Some(po) => Some(F64Input::extract(po)?),
        None => None,
    };
    let xs = x_holder.as_slice()?;
    let ps = match &p_holder {
        Some(h) => h.as_slice()?,
        None => &[],
    };
    let res = py.detach(|| eval_continuous_impl(&dist, xs, ps));
    Ok(PyContinuousEvalResult::from_dict(pack_continuous_output(
        py, res,
    )?))
}

/// Draw `n_samples` deterministic samples from a censored continuous distribution (`so_dist::Censored`).
#[pyfunction]
#[pyo3(signature = (base_name, base_params, n_samples, lo = None, hi = None, seed = 42))]
fn sample_censored<'py>(
    py: Python<'py>,
    base_name: &str,
    base_params: &Bound<'py, PyDict>,
    n_samples: usize,
    lo: Option<f64>,
    hi: Option<f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let inner = DynContinuousDist(build_continuous(base_name, base_params)?);
    let dist = Censored::new(inner, lo, hi).map_err(so_err_to_py)?;
    let out = py.detach(|| {
        let mut rng = SoRng::seed(seed);
        dist.sample_vec(&mut rng, n_samples)
    });
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Evaluate a finite convex mixture of continuous distributions (`so_dist::Mixture`) over `x` and `probs`.
#[pyfunction]
#[pyo3(signature = (components, weights, x, probs = None))]
fn eval_mixture<'py>(
    py: Python<'py>,
    components: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    probs: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyContinuousEvalResult> {
    let comps = parse_mixture_components(components)?;
    let w_vec = extract_f64_1d_or_scalar(weights)?;
    let dist = Mixture::new(comps, w_vec).map_err(so_err_to_py)?;
    let x_holder = F64Input::extract(x)?;
    let p_holder = match probs {
        Some(po) => Some(F64Input::extract(po)?),
        None => None,
    };
    let xs = x_holder.as_slice()?;
    let ps = match &p_holder {
        Some(h) => h.as_slice()?,
        None => &[],
    };
    let res = py.detach(|| eval_continuous_impl(&dist, xs, ps));
    Ok(PyContinuousEvalResult::from_dict(pack_continuous_output(
        py, res,
    )?))
}

/// Draw `n_samples` deterministic ancestral samples from a finite mixture (`so_dist::Mixture`).
#[pyfunction]
#[pyo3(signature = (components, weights, n_samples, seed = 42))]
fn sample_mixture<'py>(
    py: Python<'py>,
    components: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let comps = parse_mixture_components(components)?;
    let w_vec = extract_f64_1d_or_scalar(weights)?;
    let dist = Mixture::new(comps, w_vec).map_err(so_err_to_py)?;
    let out = py.detach(|| {
        let mut rng = SoRng::seed(seed);
        dist.sample_vec(&mut rng, n_samples)
    });
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Register the `dist` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "dist")?;
    sub.add_class::<PyContinuousEvalResult>()?;
    sub.add_class::<PyDiscreteEvalResult>()?;
    sub.add_class::<PyMultivariateEvalResult>()?;
    sub.add_class::<PyBijectorForwardResult>()?;
    sub.add_function(wrap_pyfunction!(eval_continuous, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eval_discrete, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eval_multivariate, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_continuous, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_discrete, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_multivariate, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bijector_forward, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bijector_inverse, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lkj_log_normalizer, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eval_truncated, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_truncated, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eval_censored, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_censored, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eval_mixture, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_mixture, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.dist", &sub)?;
    Ok(())
}
