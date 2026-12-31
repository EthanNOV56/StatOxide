//! Pure-Rust descriptive statistics, correlation, parametric and nonparametric
//! hypothesis testing, multiple-testing corrections, FFT-accelerated KDE, deterministic
//! resampling, online A/B experimentation, and distribution-free conformal prediction
//! for StatOxide.
//!
//! `so-stats` sits in the `domain` tier and builds strictly on kernel crates
//! (`so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`) plus `rayon` and `serde`,
//! with zero direct `libm` dependencies and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod agreement;
pub mod applied;
pub mod conformal;
pub mod correlation;
pub mod descriptive;
pub mod doe;
pub mod entropy;
pub mod experiments;
pub mod extended_tests;
pub mod kde;
pub mod meta;
pub mod meta_ext;
pub mod mice;
pub mod multiple_testing;
pub mod nonparametric;
pub mod online;
pub mod ot;
pub mod parametric;
pub mod qmc;
pub mod resampling;
pub mod roc;
pub mod spc;
pub mod transform;

pub use agreement::{KappaResult, KappaWeights, cohens_kappa, fleiss_kappa};
pub use applied::{
    BarnardResult, BarnardStatistic, BoschlooResult, CronbachAlphaResult, IccResult, IccType,
    KrippendorffAlphaResult, KrippendorffScale, OaxacaComponent, OaxacaFold, OaxacaReference,
    OaxacaResult, OaxacaVcov, RmAnovaResult, barnard_exact_2x2, boschloo_exact_2x2, circular_mean,
    circular_resultant_length, cronbach_alpha, icc, jonckheere_terpstra_test, krippendorff_alpha,
    oaxaca_blinder, page_trend_test, power_anova_oneway, power_chi2_gof, power_correlation,
    power_one_sample_mean, power_paired_mean, rayleigh_test, rm_anova, sample_size_anova_oneway,
    sample_size_chi2_gof, sample_size_correlation, sample_size_one_sample_mean,
    sample_size_paired_mean, tost_1samp, tost_correlation, tost_paired, tost_two_proportions,
    watson_williams_test,
};
pub use conformal::{
    AciMethod, AciResult, ApsResult, ConformalIntervals, CpsResult, EnsembleAggregation,
    MondrianApsResult, MondrianIntervals, RcpsBound, RcpsResult, aci_conformal,
    adaptive_prediction_sets, conformal_predictive_system, cqr_intervals, cv_plus_intervals,
    enbpi_intervals, jackknife_plus_after_bootstrap, jackknife_plus_intervals, mondrian_aps,
    mondrian_conformal_regression, raps_prediction_sets, rcps_threshold,
    split_conformal_regression, weighted_conformal_regression,
};
pub use correlation::{
    KendallVariant, Ols1dResult, SpearmanNanScratch, corr_matrix, cov_matrix, covariance,
    distance_correlation, distance_correlation_u, hsic, kendall_tau, ols_1d, partial_correlation,
    pearson_corr, pearson_corr_nan, pearson_r, spearman_corr, spearman_corr_from_ranks,
    spearman_corr_matrix, spearman_corr_nan, spearman_corr_nan_into, spearman_r, wls_1d,
};
pub use descriptive::{
    DescribeSummary, QuantileMethod, TieMethod, WeightedStatsConfig, WelfordAccumulator, describe,
    ecdf, huber_location, iqr, kurtosis, mad, mean, mean_abs_dev, mean_estimate, mean_generated,
    median, qn_scale, quantile, quantile_sorted, quantiles, r2_oos, rank_data, rank_data_into,
    rank_from_sorted_indices_into, rank_gauss, residual_mean_estimate, residual_mean_table,
    skewness, sn_scale, std_dev, trimmed_mean, variance, weighted_mean, weighted_variance,
    weighted_zscore, winsorize, winsorize_bounds, zscore,
};
pub use doe::{
    CcdAlpha, CcdKind, CcdResult, DesignModel, FractionalFactorialResult, OptimalDesignConfig,
    OptimalDesignResult, OptimalityCriterion, box_behnken, central_composite, expand_design_model,
    fractional_factorial, full_factorial, full_factorial_2level, optimal_design, plackett_burman,
};
pub use entropy::{DiffEntropyMethod, differential_entropy, shannon_entropy};
pub use experiments::{
    AlphaSpending, CupedResult, GroupSequentialBound, LogRankSampleSize, MsprtResult,
    RatioMetricResult, cupac_lin_ab_test, cuped_ab_test, group_sequential_bounds, msprt_normal,
    msprt_stream, power_two_proportions, power_two_sample_mean, ratio_metric_ab_test,
    sample_size_log_rank, sample_size_two_proportions, sample_size_two_sample_mean,
    statistical_power,
};
pub use extended_tests::{
    AdDistribution, AndersonKSampResult, DunnettResult, LillieforsDist, OddsRatioResult,
    PropCiMethod, RelativeRiskResult, TostResult, anderson_darling_test, anderson_ksamp,
    ansari_bradley_test, bws_test, chatterjee_xi, dunnett_test, epps_singleton_2samp,
    lilliefors_test, mood_scale_test, odds_ratio_2x2, proportion_confint, proportions_ztest,
    relative_risk_2x2, somers_d, tost_ind,
};
pub use kde::{BandwidthRule, Kde1d, KdeNd, KernelKind};
pub use meta::{MetaAnalysisResult, MetaMethod, meta_analysis};
pub use meta_ext::{
    EggerModel, EggerTestResult, HksjResult, MetaRegMethod, MetaRegression, MetaRegressionConfig,
    MetaRegressionResult, NetSplitRow, NmaConfig, NmaContrast, NmaModel, NmaResult, NmaSmallValues,
    NmaStudy, TrimFillEstimator, TrimFillResult, TrimFillSide, begg_mazumdar_test, egger_test,
    meta_analysis_hksj, trim_and_fill,
};
pub use mice::{
    FittedColumnImputer, MiceConfig, MiceConfigBuilder, MiceEngine, MiceImputer, MiceMethod,
    MiceResult, MiceTrace, PmmMatchType, RfDonorNode, VisitSequence,
};
pub use multiple_testing::{
    MultipleTestingMethod, MultipleTestingResult, adjust_pvalues, adjust_pvalues_dd,
    romano_wolf_stepdown,
};
pub use nonparametric::{
    ContingencyResult, WilcoxonZeroMethod, binomial_test, brunner_munzel, chi2_contingency,
    chi2_gof, cochran_q, fisher_exact_2x2, friedman_test, kruskal_wallis, mann_whitney_u,
    mcnemar_test, mood_median_test, runs_test, sign_test, wilcoxon_signed_rank,
};
pub use online::{
    OnlineCov, OnlineGroupBy, OnlineMeanVar, OnlineOls, OnlineOlsResult, OnlineQr, OnlineStat,
    P2Quantile,
};
pub use ot::{
    EnergyTestResult, MmdKernel, MmdNullMethod, MmdTestResult, SinkhornConfig,
    SinkhornDivergenceResult, SinkhornResult, energy_distance_1d, energy_distance_test, mmd_test,
    mmd_u2, sinkhorn_divergence, sinkhorn_ot, wasserstein_1d,
};
pub use parametric::{
    LeveneCenter, PostHocComparison, anderson_darling_normal, anova_oneway, bartlett_test,
    cramer_von_mises_1samp, cramer_von_mises_2samp, dagostino_pearson, f_test_var,
    fligner_killeen_test, games_howell, jarque_bera, ks_1samp, ks_2samp, levene_test, shapiro_wilk,
    studentized_range_sf, t_test_1samp, t_test_ind, t_test_rel, tukey_hsd, welch_anova,
    z_test_1samp, z_test_2samp,
};
pub use qmc::{
    HaltonScramble, HaltonSequence, LatinHypercube, LhsMode, MAX_QMC_DIM,
    MAX_SOBOL_SENSITIVITY_DIM, QmcIntegrateResult, SobolIndicesResult, SobolScramble,
    SobolSequence, centered_discrepancy, qmc_integrate, qmc_scale, sobol_sensitivity_indices,
};
pub use resampling::{
    BootstrapMethod, BootstrapResult, JackknifeResult, PermutationKind, bootstrap_ci,
    bootstrap_mean_with_plan, bootstrap_sd_with_plan, bootstrap_subgroup_mean_with_plan,
    bootstrap_subgroup_sd_with_plan, bootstrap_subgroup_with_plan, bootstrap_with_plan, jackknife,
    permutation_test,
};
pub use roc::{
    AucCiMethod, CutoffCriterion, DeLongCiResult, DeLongCovResult, DeLongTestResult, NriIdiResult,
    OptimalCutoffResult, PartialAucFocus, PartialAucResult, PrcAucMethod, PrcCurveResult,
    RocCurveResult, RocDirection, delong_covariance_matrix, delong_roc_ci, delong_roc_test,
    delong_test_paired, delong_test_unpaired, nri_idi, optimal_roc_cutoff, partial_auc, prc_auc,
    prc_curve, roc_curve,
};
pub use spc::{
    CapabilityResult, CusumChartResult, DualShewhartResult, EwmaChartResult, GageRrResult,
    HotellingT2Result, MewmaChartResult, ShewhartChartResult, SpcConstants, SpcPhase,
    SpcRulePreset, SpcRuleViolation, c_chart, cusum_chart, evaluate_spc_rules, ewma_chart,
    gage_rr_anova, hotelling_t2_chart, i_mr_chart, mewma_chart, np_chart, p_chart,
    process_capability, spc_constants, u_chart, xbar_r_chart, xbar_s_chart,
};
pub use transform::{
    BoxCoxResult, boxcox_llf, boxcox_transform, yeojohnson_llf, yeojohnson_transform,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_json_roundtrips_for_public_contracts() {
        let desc = describe(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let json = serde_json::to_string(&desc).unwrap();
        let back: DescribeSummary = serde_json::from_str(&json).unwrap();
        assert_eq!(desc, back);

        let mt = adjust_pvalues(
            &[0.01, 0.04, 0.2],
            0.05,
            MultipleTestingMethod::BenjaminiHochberg,
        )
        .unwrap();
        let mt_json = serde_json::to_string(&mt).unwrap();
        let mt_back: MultipleTestingResult = serde_json::from_str(&mt_json).unwrap();
        assert_eq!(mt, mt_back);

        let ms = msprt_normal(0.1, 1.0, 100, 0.2, 0.05).unwrap();
        let ms_json = serde_json::to_string(&ms).unwrap();
        let ms_back: MsprtResult = serde_json::from_str(&ms_json).unwrap();
        assert_eq!(ms, ms_back);

        let gs = group_sequential_bounds(&[0.5, 1.0], 0.05, AlphaSpending::OBrienFleming).unwrap();
        let gs_json = serde_json::to_string(&gs).unwrap();
        let gs_back: Vec<GroupSequentialBound> = serde_json::from_str(&gs_json).unwrap();
        assert_eq!(gs, gs_back);

        let sc = split_conformal_regression(&[1.0, 2.0, 3.0], &[1.25, 1.75, 3.25], &[2.5], 0.25)
            .unwrap();
        let sc_json = serde_json::to_string(&sc).unwrap();
        let sc_back: ConformalIntervals = serde_json::from_str(&sc_json).unwrap();
        assert_eq!(sc.alpha, sc_back.alpha);
        assert!((sc.quantile.unwrap() - sc_back.quantile.unwrap()).abs() < 1e-14);
        assert!((sc.lower[0] - sc_back.lower[0]).abs() < 1e-14);
        assert!((sc.upper[0] - sc_back.upper[0]).abs() < 1e-14);
    }
}
