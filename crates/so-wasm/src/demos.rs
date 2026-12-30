//! Eight interactive statistical computing demos dispatched via JSON for `so-wasm`.

use std::f64::consts::SQRT_2;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use so_bayes::{BayesLinearConfig, NutsConfig, SigmaPrior, bayesian_linear_regression};
use so_core::{Alternative, ColumnView, MissingPolicy, TableView, VcovKind, Weights};
use so_dist::{ContinuousDist, Normal};
use so_formula::Formula;
use so_infer::{InferenceRequest, InferenceVcov, Sample, weighted_mean_estimate};
use so_linalg::Mat;
use so_reg::{GlmConfig, GlmFamily, GlmModel, OlsModel, VcovRequest};
use so_special::{expit, norm_cdf};
use so_stats::{
    AucCiMethod, CutoffCriterion, RocDirection, delong_roc_ci, describe, mann_whitney_u,
    optimal_roc_cutoff, roc_curve, t_test_ind,
};
use so_survival::{CoxConfig, CoxPhModel, KaplanMeier, logrank_test};
use so_tsa::{ArimaConfig, ArimaModel, ArimaOrder, SeasonalOrder};

use crate::audit_preview::{AuditPreviewParams, analyze_r_source, default_r_code};

/// Catalog descriptor for one interactive playground demo.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct DemoDescriptor {
    pub(crate) id: &'static str,
    pub(crate) title: &'static str,
    pub(crate) category: &'static str,
    pub(crate) crates: Vec<&'static str>,
    pub(crate) description: &'static str,
    pub(crate) default_params: Value,
}

/// Return metadata and default parameters for all eight built-in demos.
pub(crate) fn demo_catalog() -> Vec<DemoDescriptor> {
    vec![
        DemoDescriptor {
            id: "ols_formula",
            title: "OLS Regression with Formula & HC3 Robust SEs",
            category: "Regression & Inference",
            crates: vec!["so-formula", "so-reg", "so-infer"],
            description: "Parses a Wilkinson-Rogers formula, fits rank-revealing OLS with classical and MacKinnon-White HC3 sandwich SEs, and computes composable HC0 mean inference.",
            default_params: serde_json::json!({
                "formula": "y ~ x1 + x2",
                "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                "x2": [0.5, 1.2, 0.8, 2.1, 1.5, 2.8, 2.2, 3.4, 2.9, 4.1, 3.7, 4.8, 4.2, 5.3, 4.9, 6.0],
                "y": [3.1, 5.9, 6.4, 10.5, 10.2, 14.1, 14.8, 18.6, 17.9, 23.0, 22.8, 27.5, 26.9, 32.1, 31.8, 37.4]
            }),
        },
        DemoDescriptor {
            id: "glm_logit",
            title: "Logistic GLM with Odds Ratios & Deviance",
            category: "Generalized Linear Models",
            crates: vec!["so-reg", "so-special", "so-formula"],
            description: "Fits a Binomial logistic GLM via condition-guarded IRLS, reporting deviance, McFadden pseudo-R2, odds ratios with 95% Wald CIs, and predicted probabilities.",
            default_params: serde_json::json!({
                "x1": [-2.4, -2.0, -1.7, -1.4, -1.1, -0.8, -0.5, -0.2, 0.0, 0.2, 0.4, 0.6, 0.9, 1.1, 1.4, 1.7, 2.0, 2.2, 2.5, 2.8],
                "x2": [0.9, -0.5, 0.4, -0.8, 1.1, -0.3, 0.7, -1.0, 0.5, -0.2, 0.8, -0.6, 0.3, 1.0, -0.4, 0.6, -0.7, 0.9, 0.2, 1.2],
                "y": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            }),
        },
        DemoDescriptor {
            id: "welch_t_and_mann_whitney",
            title: "Welch t-Test & Exact Mann-Whitney U",
            category: "Two-Sample Inference",
            crates: vec!["so-stats", "so-dist", "so-special"],
            description: "Compares two independent samples with parametric Welch-Satterthwaite t-test, exact/asymptotic Mann-Whitney U test, Cohen's d, and descriptive quantiles.",
            default_params: serde_json::json!({
                "group_a": [12.4, 13.1, 11.8, 14.0, 12.9, 13.5, 12.2, 13.8, 12.7, 13.3, 14.2, 12.6],
                "group_b": [10.8, 11.5, 10.2, 12.1, 11.0, 11.9, 10.6, 11.4, 12.0, 10.9, 11.7, 10.5],
                "alternative": "two_sided"
            }),
        },
        DemoDescriptor {
            id: "arima_forecast",
            title: "ARIMA State-Space Forecast & Intervals",
            category: "Time Series",
            crates: vec!["so-tsa"],
            description: "Fits an exact Harvey-Gardner Kalman MLE ARIMA(p, d, q) model and generates multi-step point forecasts with symmetric Gaussian prediction intervals.",
            default_params: serde_json::json!({
                "series": [
                    100.0, 101.4, 102.9, 103.8, 105.5, 106.7, 108.1, 109.0, 110.8, 112.1,
                    113.0, 114.6, 115.9, 117.2, 118.4, 120.1, 121.3, 122.5, 124.2, 125.6,
                    126.9, 128.1, 129.8, 131.0, 132.4, 133.9, 135.1, 136.8, 138.2, 139.5,
                    141.1, 142.3, 143.8, 145.2, 146.7, 148.0
                ],
                "p": 1,
                "d": 1,
                "q": 0,
                "steps": 6,
                "alpha": 0.05
            }),
        },
        DemoDescriptor {
            id: "kaplan_meier_and_cox",
            title: "Kaplan-Meier Curves & Cox PH Hazard Ratios",
            category: "Survival Analysis",
            crates: vec!["so-survival", "so-linalg"],
            description: "Estimates arm-stratified Kaplan-Meier survival curves, RMST, two-sample Log-Rank test, and Efron-tied multivariable Cox Proportional Hazards ratios.",
            default_params: serde_json::json!({
                "durations": [2.0, 3.5, 4.0, 5.5, 6.0, 7.2, 8.0, 9.5, 11.0, 12.5, 4.5, 6.5, 8.5, 10.0, 11.5, 13.0, 14.5, 16.0, 18.0, 20.0],
                "events": [true, true, true, false, true, true, true, false, true, false, true, false, true, true, false, true, true, false, true, false],
                "treatment": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                "age": [68.0, 71.0, 64.0, 59.0, 73.0, 66.0, 62.0, 57.0, 65.0, 55.0, 67.0, 60.0, 70.0, 63.0, 58.0, 69.0, 61.0, 54.0, 64.0, 52.0],
                "tau": 12.0,
                "alpha": 0.05
            }),
        },
        DemoDescriptor {
            id: "bayes_nuts_demo",
            title: "Bayesian Linear Regression via Dynamic NUTS",
            category: "Bayesian Inference",
            crates: vec!["so-bayes", "so-linalg"],
            description: "Samples a Bayesian linear-Gaussian regression with fused so-autodiff gradients and dynamic multinomial NUTS, returning R-hat, Bulk/Tail ESS, PSIS-LOO, and WAIC.",
            default_params: serde_json::json!({
                "x": [-2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4],
                "y": [-2.9, -2.0, -1.3, -0.3, 0.2, 1.1, 1.9, 2.5, 3.4, 4.3, 5.1, 5.8],
                "n_chains": 2,
                "n_warmup": 120,
                "n_draws": 150,
                "seed": 42
            }),
        },
        DemoDescriptor {
            id: "delong_roc",
            title: "DeLong ROC Curve, Exact AUC CI & Youden Cutoff",
            category: "Diagnostics & Classification",
            crates: vec!["so-stats"],
            description: "Computes an empirical ROC curve, O(N log N) tie-exact Sun-Xu DeLong AUC variance and confidence interval, and optimal Youden's J diagnostic threshold.",
            default_params: serde_json::json!({
                "labels": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                "scores": [0.08, 0.14, 0.19, 0.22, 0.27, 0.31, 0.35, 0.39, 0.44, 0.51, 0.56, 0.63, 0.42, 0.55, 0.61, 0.66, 0.72, 0.77, 0.81, 0.85, 0.88, 0.91, 0.95, 0.98],
                "alpha": 0.05
            }),
        },
        DemoDescriptor {
            id: "so_r2_audit_preview",
            title: "Static R-Code Hotspot & Hardening Audit Preview",
            category: "R-to-Rust Compiler Preview",
            crates: vec!["so-wasm"],
            description: "Statically inspects R estimator source for loop depth, optimization/resampling hotspots, so-autodiff eligibility, and numerical hardening rewrites (zero Rscript required).",
            default_params: serde_json::json!({
                "r_code": default_r_code()
            }),
        },
    ]
}

/// Dispatch result metadata + JSON payload for one demo execution.
pub(crate) struct DemoOutcome {
    pub(crate) title: &'static str,
    pub(crate) crates: Vec<&'static str>,
    pub(crate) result: Value,
}

/// Execute one named demo with an optional JSON `params` object.
pub(crate) fn run_demo(demo_id: &str, params: Option<Value>) -> Result<DemoOutcome, String> {
    match demo_id {
        "ols_formula" => run_ols_formula(params),
        "glm_logit" => run_glm_logit(params),
        "welch_t_and_mann_whitney" => run_welch_t_and_mann_whitney(params),
        "arima_forecast" => run_arima_forecast(params),
        "kaplan_meier_and_cox" => run_kaplan_meier_and_cox(params),
        "bayes_nuts_demo" => run_bayes_nuts_demo(params),
        "delong_roc" => run_delong_roc(params),
        "so_r2_audit_preview" => run_so_r2_audit_preview(params),
        other => Err(format!(
            "unknown demo `{other}`; expected one of: ols_formula, glm_logit, welch_t_and_mann_whitney, arima_forecast, kaplan_meier_and_cox, bayes_nuts_demo, delong_roc, so_r2_audit_preview"
        )),
    }
}

fn parse_params<T>(params: Option<Value>) -> Result<T, String>
where
    T: Default + for<'de> Deserialize<'de>,
{
    match params {
        None | Some(Value::Null) => Ok(T::default()),
        Some(val) => serde_json::from_value(val).map_err(|e| format!("invalid params: {e}")),
    }
}

fn to_value<T: Serialize>(value: &T) -> Result<Value, String> {
    serde_json::to_value(value).map_err(|e| format!("failed to serialize output: {e}"))
}

fn finite_opt(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

// =============================================================================
// 1. ols_formula
// =============================================================================

#[derive(Debug, Clone, Deserialize)]
struct OlsFormulaParams {
    #[serde(default = "default_ols_formula")]
    formula: String,
    #[serde(default = "default_ols_x1")]
    x1: Vec<f64>,
    #[serde(default = "default_ols_x2")]
    x2: Vec<f64>,
    #[serde(default = "default_ols_y")]
    y: Vec<f64>,
}

fn default_ols_formula() -> String {
    "y ~ x1 + x2".to_owned()
}

fn default_ols_x1() -> Vec<f64> {
    vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ]
}

fn default_ols_x2() -> Vec<f64> {
    vec![
        0.5, 1.2, 0.8, 2.1, 1.5, 2.8, 2.2, 3.4, 2.9, 4.1, 3.7, 4.8, 4.2, 5.3, 4.9, 6.0,
    ]
}

fn default_ols_y() -> Vec<f64> {
    vec![
        3.1, 5.9, 6.4, 10.5, 10.2, 14.1, 14.8, 18.6, 17.9, 23.0, 22.8, 27.5, 26.9, 32.1, 31.8, 37.4,
    ]
}

impl Default for OlsFormulaParams {
    fn default() -> Self {
        Self {
            formula: default_ols_formula(),
            x1: default_ols_x1(),
            x2: default_ols_x2(),
            y: default_ols_y(),
        }
    }
}

#[derive(Debug, Serialize)]
struct OlsCoefRow {
    term: String,
    estimate: f64,
    se_classical: f64,
    se_hc3: f64,
    t_hc3: f64,
    p_hc3: f64,
    ci_lower_hc3: f64,
    ci_upper_hc3: f64,
}

#[derive(Debug, Serialize)]
struct OlsFormulaOutput {
    formula: String,
    has_intercept: bool,
    parsed_terms: Vec<String>,
    n_obs: usize,
    df_resid: f64,
    r_squared: f64,
    adj_r_squared: f64,
    f_statistic: f64,
    f_p_value: f64,
    sigma: f64,
    aic: f64,
    bic: f64,
    coefficients: Vec<OlsCoefRow>,
    y_mean_hc0: Option<MeanHc0Summary>,
}

#[derive(Debug, Serialize)]
struct MeanHc0Summary {
    estimate: f64,
    std_error: Option<f64>,
    ci_lower: Option<f64>,
    ci_upper: Option<f64>,
    p_value: Option<f64>,
}

fn run_ols_formula(params: Option<Value>) -> Result<DemoOutcome, String> {
    let p: OlsFormulaParams = parse_params(params)?;
    let parsed = Formula::parse(&p.formula).map_err(|e| e.to_string())?;
    let table = TableView::from_columns([
        ("y", ColumnView::F64(&p.y)),
        ("x1", ColumnView::F64(&p.x1)),
        ("x2", ColumnView::F64(&p.x2)),
    ])
    .map_err(|e| e.to_string())?;

    let classical = OlsModel::fit_formula(&p.formula, &table, MissingPolicy::Raise)
        .map_err(|e| e.to_string())?;
    let hc3_req = VcovRequest::new(VcovKind::HC3, classical.df_resid);
    let hc3 = OlsModel::fit_formula_weighted(
        &p.formula,
        &table,
        &Weights::Uniform,
        MissingPolicy::Raise,
        Some(&hc3_req),
    )
    .map_err(|e| e.to_string())?;

    let mut coefficients = Vec::with_capacity(hc3.coefficients.len());
    for (i, &estimate) in hc3.coefficients.iter().enumerate() {
        let ci = hc3.conf_int.get(i);
        coefficients.push(OlsCoefRow {
            term: hc3
                .col_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}")),
            estimate,
            se_classical: classical.std_errors.get(i).copied().unwrap_or(0.0),
            se_hc3: hc3.std_errors.get(i).copied().unwrap_or(0.0),
            t_hc3: hc3.t_values.get(i).copied().unwrap_or(0.0),
            p_hc3: hc3.p_values.get(i).copied().unwrap_or(0.0),
            ci_lower_hc3: ci.map_or(0.0, |c| c.lower),
            ci_upper_hc3: ci.map_or(0.0, |c| c.upper),
        });
    }

    let y_mean_hc0 = if !p.y.is_empty() {
        let ids: Vec<i64> = (0..p.y.len()).map(|i| i as i64).collect();
        let sample = Sample::new(&ids, None).map_err(|e| e.to_string())?;
        let rows = sample.rows();
        let est = weighted_mean_estimate(&rows, &p.y, &Weights::Uniform, MissingPolicy::Raise)
            .map_err(|e| e.to_string())?;
        let inf = est
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .map_err(|e| e.to_string())?;
        Some(MeanHc0Summary {
            estimate: inf.estimate,
            std_error: inf.std_error,
            ci_lower: inf.conf_int.map(|c| c.lower),
            ci_upper: inf.conf_int.map(|c| c.upper),
            p_value: inf.p_value,
        })
    } else {
        None
    };

    let out = OlsFormulaOutput {
        formula: parsed.raw.clone(),
        has_intercept: parsed.has_intercept,
        parsed_terms: parsed.term_names(),
        n_obs: hc3.n_obs,
        df_resid: hc3.df_resid,
        r_squared: hc3.r_squared,
        adj_r_squared: hc3.adj_r_squared,
        f_statistic: hc3.f_statistic,
        f_p_value: hc3.f_p_value,
        sigma: hc3.sigma,
        aic: hc3.aic,
        bic: hc3.bic,
        coefficients,
        y_mean_hc0,
    };

    Ok(DemoOutcome {
        title: "OLS Regression with Formula & HC3 Robust SEs",
        crates: vec!["so-formula", "so-reg", "so-infer"],
        result: to_value(&out)?,
    })
}

// =============================================================================
// 2. glm_logit
// =============================================================================

#[derive(Debug, Clone, Deserialize)]
struct GlmLogitParams {
    #[serde(default = "default_glm_x1")]
    x1: Vec<f64>,
    #[serde(default = "default_glm_x2")]
    x2: Vec<f64>,
    #[serde(default = "default_glm_y")]
    y: Vec<f64>,
}

fn default_glm_x1() -> Vec<f64> {
    vec![
        -2.4, -2.0, -1.7, -1.4, -1.1, -0.8, -0.5, -0.2, 0.0, 0.2, 0.4, 0.6, 0.9, 1.1, 1.4, 1.7,
        2.0, 2.2, 2.5, 2.8,
    ]
}

fn default_glm_x2() -> Vec<f64> {
    vec![
        0.9, -0.5, 0.4, -0.8, 1.1, -0.3, 0.7, -1.0, 0.5, -0.2, 0.8, -0.6, 0.3, 1.0, -0.4, 0.6,
        -0.7, 0.9, 0.2, 1.2,
    ]
}

fn default_glm_y() -> Vec<f64> {
    vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0,
    ]
}

impl Default for GlmLogitParams {
    fn default() -> Self {
        Self {
            x1: default_glm_x1(),
            x2: default_glm_x2(),
            y: default_glm_y(),
        }
    }
}

#[derive(Debug, Serialize)]
struct GlmCoefRow {
    term: String,
    estimate: f64,
    std_error: f64,
    z_value: f64,
    p_value: f64,
    odds_ratio: f64,
    or_ci_lower: f64,
    or_ci_upper: f64,
}

#[derive(Debug, Serialize)]
struct GlmLogitOutput {
    n_obs: usize,
    converged: bool,
    iterations: usize,
    deviance: f64,
    null_deviance: f64,
    mcfadden_r2: f64,
    pearson_chi2: f64,
    log_likelihood: f64,
    aic: f64,
    bic: f64,
    baseline_prob: f64,
    coefficients: Vec<GlmCoefRow>,
    predicted_probs: Vec<f64>,
}

fn run_glm_logit(params: Option<Value>) -> Result<DemoOutcome, String> {
    let p: GlmLogitParams = parse_params(params)?;
    let table = TableView::from_columns([
        ("y", ColumnView::F64(&p.y)),
        ("x1", ColumnView::F64(&p.x1)),
        ("x2", ColumnView::F64(&p.x2)),
    ])
    .map_err(|e| e.to_string())?;

    let cfg = GlmConfig::new(GlmFamily::Binomial);
    let fit = GlmModel::fit_formula("y ~ x1 + x2", &table, MissingPolicy::Raise, &cfg)
        .map_err(|e| e.to_string())?;

    let mut coefficients = Vec::with_capacity(fit.coefficients.len());
    for (i, &coef) in fit.coefficients.iter().enumerate() {
        let ci = fit.conf_int.get(i);
        coefficients.push(GlmCoefRow {
            term: fit
                .col_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}")),
            estimate: coef,
            std_error: fit.std_errors.get(i).copied().unwrap_or(0.0),
            z_value: fit.z_values.get(i).copied().unwrap_or(0.0),
            p_value: fit.p_values.get(i).copied().unwrap_or(0.0),
            odds_ratio: coef.exp(),
            or_ci_lower: ci.map_or(0.0, |c| c.lower.exp()),
            or_ci_upper: ci.map_or(0.0, |c| c.upper.exp()),
        });
    }

    let intercept = fit.coefficients.first().copied().unwrap_or(0.0);
    let mcfadden_r2 = if fit.null_deviance > 0.0 {
        1.0 - fit.deviance / fit.null_deviance
    } else {
        0.0
    };

    let out = GlmLogitOutput {
        n_obs: fit.n_obs,
        converged: fit.converged,
        iterations: fit.iterations,
        deviance: fit.deviance,
        null_deviance: fit.null_deviance,
        mcfadden_r2,
        pearson_chi2: fit.pearson_chi2,
        log_likelihood: fit.log_likelihood,
        aic: fit.aic,
        bic: fit.bic,
        baseline_prob: expit(intercept),
        coefficients,
        predicted_probs: fit.mu,
    };

    Ok(DemoOutcome {
        title: "Logistic GLM with Odds Ratios & Deviance",
        crates: vec!["so-reg", "so-special", "so-formula"],
        result: to_value(&out)?,
    })
}

// =============================================================================
// 3. welch_t_and_mann_whitney
// =============================================================================

#[derive(Debug, Clone, Deserialize)]
struct TwoSampleParams {
    #[serde(default = "default_group_a")]
    group_a: Vec<f64>,
    #[serde(default = "default_group_b")]
    group_b: Vec<f64>,
    #[serde(default = "default_alternative")]
    alternative: String,
}

fn default_group_a() -> Vec<f64> {
    vec![
        12.4, 13.1, 11.8, 14.0, 12.9, 13.5, 12.2, 13.8, 12.7, 13.3, 14.2, 12.6,
    ]
}

fn default_group_b() -> Vec<f64> {
    vec![
        10.8, 11.5, 10.2, 12.1, 11.0, 11.9, 10.6, 11.4, 12.0, 10.9, 11.7, 10.5,
    ]
}

fn default_alternative() -> String {
    "two_sided".to_owned()
}

impl Default for TwoSampleParams {
    fn default() -> Self {
        Self {
            group_a: default_group_a(),
            group_b: default_group_b(),
            alternative: default_alternative(),
        }
    }
}

#[derive(Debug, Serialize)]
struct GroupSummary {
    count: usize,
    mean: f64,
    std: f64,
    median: f64,
    q25: f64,
    q75: f64,
}

#[derive(Debug, Serialize)]
struct WelchSummary {
    statistic: f64,
    df: Option<f64>,
    p_value: f64,
    mean_diff: Option<f64>,
    ci_lower: Option<f64>,
    ci_upper: Option<f64>,
}

#[derive(Debug, Serialize)]
struct MannWhitneySummary {
    u_statistic: f64,
    p_value: f64,
    rank_biserial_auc: Option<f64>,
}

#[derive(Debug, Serialize)]
struct TwoSampleOutput {
    alternative: String,
    group_a: GroupSummary,
    group_b: GroupSummary,
    welch_t: WelchSummary,
    mann_whitney_u: MannWhitneySummary,
    cohens_d: f64,
    cohens_d_ci_95: [f64; 2],
    prob_superiority_normal: f64,
}

fn run_welch_t_and_mann_whitney(params: Option<Value>) -> Result<DemoOutcome, String> {
    let p: TwoSampleParams = parse_params(params)?;
    let alt = match p.alternative.as_str() {
        "two_sided" | "two-sided" => Alternative::TwoSided,
        "less" => Alternative::Less,
        "greater" => Alternative::Greater,
        other => {
            return Err(format!(
                "invalid alternative `{other}`; expected `two_sided`, `less`, or `greater`"
            ));
        }
    };

    let da = describe(&p.group_a).map_err(|e| e.to_string())?;
    let db = describe(&p.group_b).map_err(|e| e.to_string())?;
    let welch = t_test_ind(&p.group_a, &p.group_b, false, alt).map_err(|e| e.to_string())?;
    let mwu = mann_whitney_u(&p.group_a, &p.group_b, alt, true).map_err(|e| e.to_string())?;

    let na = da.count as f64;
    let nb = db.count as f64;
    let pooled_var = if na + nb > 2.0 {
        ((na - 1.0) * da.variance + (nb - 1.0) * db.variance) / (na + nb - 2.0)
    } else {
        0.0
    };
    let cohens_d = if pooled_var > 0.0 {
        (da.mean - db.mean) / pooled_var.sqrt()
    } else {
        0.0
    };
    let se_d = ((na + nb) / (na * nb) + (cohens_d * cohens_d) / (2.0 * (na + nb))).sqrt();
    let z_975 = Normal::standard().isf(0.025);
    let cohens_d_ci_95 = [cohens_d - z_975 * se_d, cohens_d + z_975 * se_d];

    let out = TwoSampleOutput {
        alternative: alt.to_string(),
        group_a: GroupSummary {
            count: da.count,
            mean: da.mean,
            std: da.std,
            median: da.median,
            q25: da.q25,
            q75: da.q75,
        },
        group_b: GroupSummary {
            count: db.count,
            mean: db.mean,
            std: db.std,
            median: db.median,
            q25: db.q25,
            q75: db.q75,
        },
        welch_t: WelchSummary {
            statistic: welch.statistic,
            df: welch.df,
            p_value: welch.p_value,
            mean_diff: welch.estimate,
            ci_lower: welch.conf_int.map(|c| c.lower),
            ci_upper: welch.conf_int.map(|c| c.upper),
        },
        mann_whitney_u: MannWhitneySummary {
            u_statistic: mwu.statistic,
            p_value: mwu.p_value,
            rank_biserial_auc: mwu.estimate,
        },
        cohens_d,
        cohens_d_ci_95,
        prob_superiority_normal: norm_cdf(cohens_d / SQRT_2),
    };

    Ok(DemoOutcome {
        title: "Welch t-Test & Exact Mann-Whitney U",
        crates: vec!["so-stats", "so-dist", "so-special"],
        result: to_value(&out)?,
    })
}

// =============================================================================
// 4. arima_forecast
// =============================================================================

#[derive(Debug, Clone, Deserialize)]
struct ArimaDemoParams {
    #[serde(default = "default_arima_series")]
    series: Vec<f64>,
    #[serde(default = "default_arima_p")]
    p: usize,
    #[serde(default = "default_arima_d")]
    d: usize,
    #[serde(default)]
    q: usize,
    #[serde(default = "default_arima_steps")]
    steps: usize,
    #[serde(default = "default_alpha")]
    alpha: f64,
}

fn default_arima_series() -> Vec<f64> {
    vec![
        100.0, 101.4, 102.9, 103.8, 105.5, 106.7, 108.1, 109.0, 110.8, 112.1, 113.0, 114.6, 115.9,
        117.2, 118.4, 120.1, 121.3, 122.5, 124.2, 125.6, 126.9, 128.1, 129.8, 131.0, 132.4, 133.9,
        135.1, 136.8, 138.2, 139.5, 141.1, 142.3, 143.8, 145.2, 146.7, 148.0,
    ]
}

const fn default_arima_p() -> usize {
    1
}

const fn default_arima_d() -> usize {
    1
}

const fn default_arima_steps() -> usize {
    6
}

const fn default_alpha() -> f64 {
    0.05
}

impl Default for ArimaDemoParams {
    fn default() -> Self {
        Self {
            series: default_arima_series(),
            p: default_arima_p(),
            d: default_arima_d(),
            q: 0,
            steps: default_arima_steps(),
            alpha: default_alpha(),
        }
    }
}

#[derive(Debug, Serialize)]
struct ArimaDemoOutput {
    order: [usize; 3],
    n_obs: usize,
    converged: bool,
    log_likelihood: f64,
    aic: f64,
    aicc: f64,
    bic: f64,
    sigma2: f64,
    constant: Option<f64>,
    ar_coefs: Vec<f64>,
    ma_coefs: Vec<f64>,
    forecast_mean: Vec<f64>,
    forecast_se: Vec<f64>,
    forecast_lower: Vec<f64>,
    forecast_upper: Vec<f64>,
    alpha: f64,
}

fn run_arima_forecast(params: Option<Value>) -> Result<DemoOutcome, String> {
    let p: ArimaDemoParams = parse_params(params)?;
    if p.p > 4 || p.d > 2 || p.q > 4 {
        return Err("playground ARIMA orders are bounded to p <= 4, d <= 2, q <= 4".to_owned());
    }
    if p.steps == 0 || p.steps > 24 {
        return Err("steps must be in 1..=24".to_owned());
    }
    let order = ArimaOrder::new(p.p, p.d, p.q);
    let fit = ArimaModel::fit(
        &p.series,
        order,
        SeasonalOrder::none(),
        None,
        &ArimaConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    let fc = fit
        .forecast(p.steps, None, p.alpha)
        .map_err(|e| e.to_string())?;

    let out = ArimaDemoOutput {
        order: [p.p, p.d, p.q],
        n_obs: fit.n_obs,
        converged: fit.converged,
        log_likelihood: fit.log_likelihood,
        aic: fit.aic,
        aicc: fit.aicc,
        bic: fit.bic,
        sigma2: fit.sigma2,
        constant: fit.constant,
        ar_coefs: fit.ar_coefs,
        ma_coefs: fit.ma_coefs,
        forecast_mean: fc.mean,
        forecast_se: fc.std_errors,
        forecast_lower: fc.lower,
        forecast_upper: fc.upper,
        alpha: fc.alpha,
    };

    Ok(DemoOutcome {
        title: "ARIMA State-Space Forecast & Intervals",
        crates: vec!["so-tsa"],
        result: to_value(&out)?,
    })
}

// =============================================================================
// 5. kaplan_meier_and_cox
// =============================================================================

#[derive(Debug, Clone, Deserialize)]
struct SurvivalDemoParams {
    #[serde(default = "default_surv_durations")]
    durations: Vec<f64>,
    #[serde(default = "default_surv_events")]
    events: Vec<bool>,
    #[serde(default = "default_surv_treatment")]
    treatment: Vec<f64>,
    #[serde(default = "default_surv_age")]
    age: Vec<f64>,
    #[serde(default = "default_surv_tau")]
    tau: f64,
    #[serde(default = "default_alpha")]
    alpha: f64,
}

fn default_surv_durations() -> Vec<f64> {
    vec![
        2.0, 3.5, 4.0, 5.5, 6.0, 7.2, 8.0, 9.5, 11.0, 12.5, 4.5, 6.5, 8.5, 10.0, 11.5, 13.0, 14.5,
        16.0, 18.0, 20.0,
    ]
}

fn default_surv_events() -> Vec<bool> {
    vec![
        true, true, true, false, true, true, true, false, true, false, true, false, true, true,
        false, true, true, false, true, false,
    ]
}

fn default_surv_treatment() -> Vec<f64> {
    vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0,
    ]
}

fn default_surv_age() -> Vec<f64> {
    vec![
        68.0, 71.0, 64.0, 59.0, 73.0, 66.0, 62.0, 57.0, 65.0, 55.0, 67.0, 60.0, 70.0, 63.0, 58.0,
        69.0, 61.0, 54.0, 64.0, 52.0,
    ]
}

const fn default_surv_tau() -> f64 {
    12.0
}

impl Default for SurvivalDemoParams {
    fn default() -> Self {
        Self {
            durations: default_surv_durations(),
            events: default_surv_events(),
            treatment: default_surv_treatment(),
            age: default_surv_age(),
            tau: default_surv_tau(),
            alpha: default_alpha(),
        }
    }
}

#[derive(Debug, Serialize)]
struct KmArmSummary {
    n_obs: usize,
    total_events: f64,
    median_survival: Option<f64>,
    rmst_tau: f64,
    rmst_estimate: f64,
    rmst_se: f64,
    timeline: Vec<f64>,
    survival: Vec<f64>,
    ci_lower: Vec<f64>,
    ci_upper: Vec<f64>,
}

#[derive(Debug, Serialize)]
struct CoxCoefRow {
    term: String,
    coef: f64,
    hazard_ratio: f64,
    std_error: f64,
    z_value: f64,
    p_value: f64,
    hr_ci_lower: f64,
    hr_ci_upper: f64,
}

#[derive(Debug, Serialize)]
struct SurvivalDemoOutput {
    km_control: KmArmSummary,
    km_treatment: KmArmSummary,
    logrank_chi2: f64,
    logrank_p_value: f64,
    cox_concordance: f64,
    cox_log_partial_likelihood: f64,
    cox_lr_stat: f64,
    cox_lr_p_value: f64,
    cox_coefficients: Vec<CoxCoefRow>,
}

fn run_kaplan_meier_and_cox(params: Option<Value>) -> Result<DemoOutcome, String> {
    let p: SurvivalDemoParams = parse_params(params)?;
    let n = p.durations.len();
    if n < 4 || p.events.len() != n || p.treatment.len() != n || p.age.len() != n {
        return Err(
            "durations, events, treatment, and age must have matching lengths >= 4".to_owned(),
        );
    }

    let mut ctrl_d = Vec::new();
    let mut ctrl_e = Vec::new();
    let mut trt_d = Vec::new();
    let mut trt_e = Vec::new();
    for i in 0..n {
        if p.treatment[i] >= 0.5 {
            trt_d.push(p.durations[i]);
            trt_e.push(p.events[i]);
        } else {
            ctrl_d.push(p.durations[i]);
            ctrl_e.push(p.events[i]);
        }
    }
    if ctrl_d.is_empty() || trt_d.is_empty() {
        return Err(
            "treatment must contain both control (< 0.5) and treated (>= 0.5) observations"
                .to_owned(),
        );
    }

    let km_ctrl = KaplanMeier::fit(&ctrl_d, &ctrl_e, None, p.alpha).map_err(|e| e.to_string())?;
    let km_trt = KaplanMeier::fit(&trt_d, &trt_e, None, p.alpha).map_err(|e| e.to_string())?;
    let rmst_ctrl = km_ctrl.rmst(p.tau).map_err(|e| e.to_string())?;
    let rmst_trt = km_trt.rmst(p.tau).map_err(|e| e.to_string())?;
    let lr = logrank_test(&ctrl_d, &ctrl_e, &trt_d, &trt_e).map_err(|e| e.to_string())?;

    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { p.treatment[i] } else { p.age[i] });
    let cox_cfg = CoxConfig {
        alpha: p.alpha,
        col_names: Some(vec!["treatment".to_owned(), "age".to_owned()]),
        ..CoxConfig::default()
    };
    let cox = CoxPhModel::fit(x.as_ref(), &p.durations, &p.events, &cox_cfg)
        .map_err(|e| e.to_string())?;

    let mut cox_coefficients = Vec::with_capacity(cox.coefficients.len());
    for (i, &coef) in cox.coefficients.iter().enumerate() {
        let hr_ci = cox.hazard_ratio_conf_int.get(i);
        cox_coefficients.push(CoxCoefRow {
            term: cox
                .col_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{i}")),
            coef,
            hazard_ratio: cox.hazard_ratios.get(i).copied().unwrap_or(0.0),
            std_error: cox.std_errors.get(i).copied().unwrap_or(0.0),
            z_value: cox.z_values.get(i).copied().unwrap_or(0.0),
            p_value: cox.p_values.get(i).copied().unwrap_or(0.0),
            hr_ci_lower: hr_ci.map_or(0.0, |c| c.lower),
            hr_ci_upper: hr_ci.map_or(0.0, |c| c.upper),
        });
    }

    let out = SurvivalDemoOutput {
        km_control: KmArmSummary {
            n_obs: km_ctrl.n_obs,
            total_events: km_ctrl.total_events,
            median_survival: km_ctrl.median_survival().estimate,
            rmst_tau: rmst_ctrl.tau,
            rmst_estimate: rmst_ctrl.rmst,
            rmst_se: rmst_ctrl.std_error,
            timeline: km_ctrl.timeline,
            survival: km_ctrl.survival,
            ci_lower: km_ctrl.ci_lower,
            ci_upper: km_ctrl.ci_upper,
        },
        km_treatment: KmArmSummary {
            n_obs: km_trt.n_obs,
            total_events: km_trt.total_events,
            median_survival: km_trt.median_survival().estimate,
            rmst_tau: rmst_trt.tau,
            rmst_estimate: rmst_trt.rmst,
            rmst_se: rmst_trt.std_error,
            timeline: km_trt.timeline,
            survival: km_trt.survival,
            ci_lower: km_trt.ci_lower,
            ci_upper: km_trt.ci_upper,
        },
        logrank_chi2: lr.test.statistic,
        logrank_p_value: lr.test.p_value,
        cox_concordance: cox.concordance,
        cox_log_partial_likelihood: cox.log_partial_likelihood,
        cox_lr_stat: cox.lr_test.statistic,
        cox_lr_p_value: cox.lr_test.p_value,
        cox_coefficients,
    };

    Ok(DemoOutcome {
        title: "Kaplan-Meier Curves & Cox PH Hazard Ratios",
        crates: vec!["so-survival", "so-linalg"],
        result: to_value(&out)?,
    })
}

// =============================================================================
// 6. bayes_nuts_demo
// =============================================================================

#[derive(Debug, Clone, Deserialize)]
struct BayesNutsParams {
    #[serde(default = "default_bayes_x")]
    x: Vec<f64>,
    #[serde(default = "default_bayes_y")]
    y: Vec<f64>,
    #[serde(default = "default_bayes_chains")]
    n_chains: usize,
    #[serde(default = "default_bayes_warmup")]
    n_warmup: usize,
    #[serde(default = "default_bayes_draws")]
    n_draws: usize,
    #[serde(default = "default_bayes_seed")]
    seed: u64,
}

fn default_bayes_x() -> Vec<f64> {
    vec![
        -2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4,
    ]
}

fn default_bayes_y() -> Vec<f64> {
    vec![
        -2.9, -2.0, -1.3, -0.3, 0.2, 1.1, 1.9, 2.5, 3.4, 4.3, 5.1, 5.8,
    ]
}

const fn default_bayes_chains() -> usize {
    2
}

const fn default_bayes_warmup() -> usize {
    120
}

const fn default_bayes_draws() -> usize {
    150
}

const fn default_bayes_seed() -> u64 {
    42
}

impl Default for BayesNutsParams {
    fn default() -> Self {
        Self {
            x: default_bayes_x(),
            y: default_bayes_y(),
            n_chains: default_bayes_chains(),
            n_warmup: default_bayes_warmup(),
            n_draws: default_bayes_draws(),
            seed: default_bayes_seed(),
        }
    }
}

#[derive(Debug, Serialize)]
struct BayesParamRow {
    name: String,
    mean: f64,
    sd: f64,
    hdi_low: f64,
    hdi_high: f64,
    ess_bulk: f64,
    ess_tail: f64,
    r_hat: f64,
}

#[derive(Debug, Serialize)]
struct BayesNutsOutput {
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    n_divergences: usize,
    bfmi: Vec<f64>,
    elpd_loo: f64,
    looic: f64,
    p_loo: f64,
    waic: f64,
    hdi_prob: f64,
    params: Vec<BayesParamRow>,
}

fn run_bayes_nuts_demo(params: Option<Value>) -> Result<DemoOutcome, String> {
    let p: BayesNutsParams = parse_params(params)?;
    let n = p.x.len();
    if n < 4 || p.y.len() != n {
        return Err("x and y must have matching lengths >= 4".to_owned());
    }
    let n_chains = p.n_chains.clamp(1, 4);
    let n_warmup = p.n_warmup.clamp(40, 400);
    let n_draws = p.n_draws.clamp(40, 400);

    let x_mat = Mat::from_fn(n, 1, |i, _| p.x[i]);
    let nuts = NutsConfig {
        n_chains,
        n_warmup,
        n_draws,
        seed: p.seed,
        ..NutsConfig::default()
    };
    let cfg = BayesLinearConfig {
        fit_intercept: true,
        beta_prior_sd: 5.0,
        intercept_prior_sd: 10.0,
        sigma_prior: SigmaPrior::HalfNormal(5.0),
        hdi_prob: 0.94,
        nuts,
    };

    let res = bayesian_linear_regression(x_mat.as_ref(), &p.y, &cfg).map_err(|e| e.to_string())?;
    let param_rows = res
        .summary
        .params
        .into_iter()
        .map(|row| BayesParamRow {
            name: row.name,
            mean: row.mean,
            sd: row.sd,
            hdi_low: row.hdi_low,
            hdi_high: row.hdi_high,
            ess_bulk: row.ess_bulk,
            ess_tail: row.ess_tail,
            r_hat: row.r_hat,
        })
        .collect();

    let out = BayesNutsOutput {
        n_chains: res.summary.n_chains,
        n_warmup,
        n_draws: res.summary.n_draws,
        n_divergences: res.summary.n_divergences,
        bfmi: res.summary.bfmi,
        elpd_loo: res.loo.elpd_loo,
        looic: res.loo.looic,
        p_loo: res.loo.p_loo,
        waic: res.waic.waic,
        hdi_prob: res.summary.hdi_prob,
        params: param_rows,
    };

    Ok(DemoOutcome {
        title: "Bayesian Linear Regression via Dynamic NUTS",
        crates: vec!["so-bayes", "so-linalg"],
        result: to_value(&out)?,
    })
}

// =============================================================================
// 7. delong_roc
// =============================================================================

#[derive(Debug, Clone, Deserialize)]
struct DelongRocParams {
    #[serde(default = "default_roc_labels")]
    labels: Vec<u8>,
    #[serde(default = "default_roc_scores")]
    scores: Vec<f64>,
    #[serde(default = "default_alpha")]
    alpha: f64,
}

fn default_roc_labels() -> Vec<u8> {
    vec![
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ]
}

fn default_roc_scores() -> Vec<f64> {
    vec![
        0.08, 0.14, 0.19, 0.22, 0.27, 0.31, 0.35, 0.39, 0.44, 0.51, 0.56, 0.63, 0.42, 0.55, 0.61,
        0.66, 0.72, 0.77, 0.81, 0.85, 0.88, 0.91, 0.95, 0.98,
    ]
}

impl Default for DelongRocParams {
    fn default() -> Self {
        Self {
            labels: default_roc_labels(),
            scores: default_roc_scores(),
            alpha: default_alpha(),
        }
    }
}

#[derive(Debug, Serialize)]
struct RocCurvePoint {
    fpr: f64,
    tpr: f64,
    specificity: f64,
    threshold: Option<f64>,
}

#[derive(Debug, Serialize)]
struct YoudenCutoffSummary {
    threshold: Option<f64>,
    sensitivity: f64,
    specificity: f64,
    ppv: f64,
    npv: f64,
    youden_j: f64,
}

#[derive(Debug, Serialize)]
struct DelongRocOutput {
    auc: f64,
    std_error: f64,
    variance: f64,
    ci_lower: f64,
    ci_upper: f64,
    ci_level: f64,
    n_pos: usize,
    n_neg: usize,
    youden_cutoff: YoudenCutoffSummary,
    curve_points: Vec<RocCurvePoint>,
}

fn run_delong_roc(params: Option<Value>) -> Result<DemoOutcome, String> {
    let p: DelongRocParams = parse_params(params)?;
    let curve = roc_curve(&p.labels, &p.scores, RocDirection::ControlsLtCases)
        .map_err(|e| e.to_string())?;
    let ci = delong_roc_ci(
        &p.labels,
        &p.scores,
        RocDirection::ControlsLtCases,
        AucCiMethod::DeLong,
        p.alpha,
    )
    .map_err(|e| e.to_string())?;
    let cut = optimal_roc_cutoff(
        &p.labels,
        &p.scores,
        RocDirection::ControlsLtCases,
        CutoffCriterion::Youden,
    )
    .map_err(|e| e.to_string())?;

    let mut curve_points = Vec::with_capacity(curve.fpr.len());
    for (i, &fpr) in curve.fpr.iter().enumerate() {
        curve_points.push(RocCurvePoint {
            fpr,
            tpr: curve.tpr.get(i).copied().unwrap_or(0.0),
            specificity: curve.specificity.get(i).copied().unwrap_or(0.0),
            threshold: curve.thresholds.get(i).copied().and_then(finite_opt),
        });
    }

    let out = DelongRocOutput {
        auc: ci.auc,
        std_error: ci.std_error,
        variance: ci.variance,
        ci_lower: ci.conf_int.lower,
        ci_upper: ci.conf_int.upper,
        ci_level: ci.conf_int.level,
        n_pos: ci.n_pos,
        n_neg: ci.n_neg,
        youden_cutoff: YoudenCutoffSummary {
            threshold: finite_opt(cut.threshold),
            sensitivity: cut.sensitivity,
            specificity: cut.specificity,
            ppv: cut.ppv,
            npv: cut.npv,
            youden_j: cut.score,
        },
        curve_points,
    };

    Ok(DemoOutcome {
        title: "DeLong ROC Curve, Exact AUC CI & Youden Cutoff",
        crates: vec!["so-stats"],
        result: to_value(&out)?,
    })
}

// =============================================================================
// 8. so_r2_audit_preview
// =============================================================================

fn run_so_r2_audit_preview(params: Option<Value>) -> Result<DemoOutcome, String> {
    let p: AuditPreviewParams = parse_params(params)?;
    let report = analyze_r_source(&p.r_code)?;
    Ok(DemoOutcome {
        title: "Static R-Code Hotspot & Hardening Audit Preview",
        crates: vec!["so-wasm"],
        result: to_value(&report)?,
    })
}
