//! Pure-Rust umbrella facade for the **StatOxide** statistical computing ecosystem.
//!
//! StatOxide is organized as an acyclic three-tier workspace (`kernel` → `domain` → `surface`).
//! This crate re-exports all 17 `kernel` and `domain` crates behind granular Cargo feature flags
//! together with a curated [`prelude`] of high-frequency types, estimators, and inference contracts.
//!
//! # Architecture & Feature Flags
//!
//! By default (`default = ["full"]`), all kernel and domain crates are enabled. Disable default
//! features to compile only the domains you need:
//!
//! ```toml
//! [dependencies]
//! statoxide = { version = "0.8.0", default-features = false, features = ["reg", "stats"] }
//! ```
//!
//! | Feature | Tier | Crate | Scope |
//! | :--- | :--- | :--- | :--- |
//! | *(always on)* | `kernel` | `so-core` | Errors, policies, `SoRng`, zero-copy `TableView`, inference contracts |
//! | `full` *(default)* | umbrella | `kernel` + `domain` | Enables all 17 kernel and domain crates |
//! | `kernel` | `kernel` | all 8 kernel crates | `special`, `linalg`, `autodiff`, `optim`, `dist`, `formula`, `infer` |
//! | `domain` | `domain` | all 9 domain crates | `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes` |
//! | `special` | `kernel` | `so-special` | Pure-Rust special functions, tail-accurate inverses, quadrature, FFT |
//! | `linalg` | `kernel` | `so-linalg` | Dense/sparse/banded linear algebra (`LinearSpan`), Lyapunov/Sylvester, HDFE |
//! | `autodiff` | `kernel` | `so-autodiff` | Forward dual/hyper-dual numbers & static compiled reverse-mode AD |
//! | `optim` | `kernel` | `so-optim` | 1D root/min, L-BFGS-B, Newton-CG, LM, IRLS, ElasticNet CD, IPM LP/QP |
//! | `dist` | `kernel` | `so-dist` | Continuous, discrete, multivariate distributions, bijectors, AD log-pdfs |
//! | `formula` | `kernel` | `so-formula` | Wilkinson-Rogers formula compiler, contrasts, B-spline & natural splines |
//! | `infer` | `kernel` | `so-infer` | Composable first-order inference (HC0/CR0/HAC/DK), paired bootstrap, joint posterior pairing, `EvidenceReport` |
//! | `stats` | `domain` | `so-stats` | Descriptive stats, hypothesis/GoF tests, multiple testing, FFT KDE, conformal |
//! | `reg` | `domain` | `so-reg` | OLS/WLS/GLS, HC0–HC4/HAC/CR2, GLM/GEE, discrete choice, QuantReg, LMM/GLMM, GAM |
//! | `panel` | `domain` | `so-panel` | HDFE FE/RE/Dynamic GMM, 2SLS/LIML/GMM/CUE IV, SUR/3SLS, staggered DiD, SDID, RDD |
//! | `tsa` | `domain` | `so-tsa` | Kalman state-space, ARIMA/SARIMAX/ETS, VAR/SVAR/VECM, Markov-Switching, GARCH/DCC |
//! | `learners` | `domain` | `so-learners` | Pure-Rust CART, Honest RF, GRF (Causal/Quantile/IV), Histogram GBDT |
//! | `causal` | `domain` | `so-causal` | SCM/ADMG Shpitser-Pearl ID, DoWhy refuters, IPW/AIPW/TMLE, DoubleML, CATE, PolicyTree |
//! | `survival` | `domain` | `so-survival` | Kaplan-Meier, Nelson-Aalen, weighted log-rank, Cox PH/TV, AFT, Royston-Parmar, Fine-Gray |
//! | `multivar` | `domain` | `so-multivar` | PCA/PPCA/SparsePCA, EFA, CCA, lavaan-style SEM, MANOVA, GMM, glasso, copulas, EVT |
//! | `bayes` | `domain` | `so-bayes` | PPL, NUTS/HMC/Slice/MH, ADVI, Pathfinder, Laplace, SMC, ArviZ diagnostics & PSIS-LOO |
//! | `survey` | `domain` | `so-survey` | Complex survey Taylor linearization, BRR/Fay/JK/Rao–Wu replicates, calibration, survey GLM/Cox/KM, Fay–Herriot SAE |
//! | `spatial` | `domain` | `so-spatial` | Spatial weights, Ord sparse Cholesky log-det, ESDA, SAR/SEM/SDM/SARAR/KP-GM, GWR/MGWR, Kriging & 2D FEM SPDE Matérn |
//!
//! # Quickstart
//!
//! ```rust
//! # #[cfg(feature = "reg")]
//! # fn main() -> statoxide::SoResult<()> {
//! use statoxide::prelude::*;
//!
//! let table = Table::from_columns([
//!     ("y", OwnedColumn::F64(vec![3.1, 4.9, 7.2, 8.8, 11.1, 13.0])),
//!     ("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
//! ])?;
//!
//! let fit = OlsModel::fit_formula("y ~ x", &table.as_view(), MissingPolicy::Raise)?;
//! assert!((fit.coefficients[0] - 1.0).abs() < 0.1);
//! assert!((fit.coefficients[1] - 2.0).abs() < 0.05);
//! assert!(!fit.summary().to_markdown().is_empty());
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "reg"))]
//! # fn main() {}
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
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

pub use so_core as core;
pub use so_core::{MissingPolicy, SoError, SoResult, VERSION, etable};

#[cfg(feature = "special")]
#[cfg_attr(docsrs, doc(cfg(feature = "special")))]
pub use so_special as special;

#[cfg(feature = "linalg")]
#[cfg_attr(docsrs, doc(cfg(feature = "linalg")))]
pub use so_linalg as linalg;

#[cfg(feature = "autodiff")]
#[cfg_attr(docsrs, doc(cfg(feature = "autodiff")))]
pub use so_autodiff as autodiff;

#[cfg(feature = "optim")]
#[cfg_attr(docsrs, doc(cfg(feature = "optim")))]
pub use so_optim as optim;

#[cfg(feature = "dist")]
#[cfg_attr(docsrs, doc(cfg(feature = "dist")))]
pub use so_dist as dist;

#[cfg(feature = "formula")]
#[cfg_attr(docsrs, doc(cfg(feature = "formula")))]
pub use so_formula as formula;

#[cfg(feature = "infer")]
#[cfg_attr(docsrs, doc(cfg(feature = "infer")))]
pub use so_infer as infer;

#[cfg(feature = "stats")]
#[cfg_attr(docsrs, doc(cfg(feature = "stats")))]
pub use so_stats as stats;

#[cfg(feature = "reg")]
#[cfg_attr(docsrs, doc(cfg(feature = "reg")))]
pub use so_reg as reg;

#[cfg(feature = "panel")]
#[cfg_attr(docsrs, doc(cfg(feature = "panel")))]
pub use so_panel as panel;

#[cfg(feature = "tsa")]
#[cfg_attr(docsrs, doc(cfg(feature = "tsa")))]
pub use so_tsa as tsa;

#[cfg(feature = "learners")]
#[cfg_attr(docsrs, doc(cfg(feature = "learners")))]
pub use so_learners as learners;

#[cfg(feature = "causal")]
#[cfg_attr(docsrs, doc(cfg(feature = "causal")))]
pub use so_causal as causal;

#[cfg(feature = "survival")]
#[cfg_attr(docsrs, doc(cfg(feature = "survival")))]
pub use so_survival as survival;

#[cfg(feature = "multivar")]
#[cfg_attr(docsrs, doc(cfg(feature = "multivar")))]
pub use so_multivar as multivar;

#[cfg(feature = "bayes")]
#[cfg_attr(docsrs, doc(cfg(feature = "bayes")))]
pub use so_bayes as bayes;

#[cfg(feature = "survey")]
#[cfg_attr(docsrs, doc(cfg(feature = "survey")))]
pub use so_survey as survey;

#[cfg(feature = "spatial")]
#[cfg_attr(docsrs, doc(cfg(feature = "spatial")))]
pub use so_spatial as spatial;

/// Curated prelude re-exporting high-frequency StatOxide kernel and domain types.
pub mod prelude {
    pub use so_core::{
        Alternative, CoefficientRow, ColumnView, ConfInt, ConfigBuilder, FitDiagnostics,
        FixedEffectsDisplay, HacKernel, HypothesisTest, InterceptPosition, MissingPolicy,
        ModelColumn, ModelTable, OwnedColumn, PostEstimable, Predictable, SoError, SoResult, SoRng,
        StarPreset, SummaryTable, Table, TableFormat, TableView, TabularFit, UncertaintyDisplay,
        VERSION, VcovKind, WeightKind, Weights, etable,
    };

    #[cfg(feature = "special")]
    pub use so_special::{
        boxcox, boxcox1p, exp1, expi, hurwitz_zeta, log1mexp, ndtri_exp, norm_pdf, spence,
        student_t_cdf, wright_omega, xlog1py, xlogy, zeta,
    };

    #[cfg(feature = "linalg")]
    pub use so_linalg::{
        CholeskySolver, Col, ColMut, ColPivQrSolver, ColRef, EquilibratedCholesky, EquilibratedLu,
        HdfeDemeanOutput, HdfeResult, HdfeSlopeSpec, HdfeSpec, LowRankWoodbury, LuSolver, Mat,
        MatMut, MatRef, Par, PrevalidatedMat, ProductWorkspace, SparseCholesky, SparseCsc,
        SparseSelInv, SvdSolver, SymEigSolver, SymbolicSparseCholesky, get_global_parallelism,
        set_global_parallelism, shrink_off_diagonal_in_place,
        sparse_spd_trace_ainv_b_with_workspace,
    };

    #[cfg(feature = "autodiff")]
    pub use so_autodiff::{
        CompiledGraph, DirectRecoveryEntry, Dual, Dual2, EvalWorkspace, GK15_W7, GK15_W15, GK15_X,
        GraphBuilder, HyperDual, OdeAdjointResult, OdeConfig, OdeConfigBuilder,
        OdeForwardSensResult, OdeRhs, OdeSolution, OdeSystem, OdeTrajectory, QuadConfig,
        QuadConfigBuilder, QuadDomain, QuadResult, QuadScalar, SparseHessianPattern,
        SymmetricStarColoring, ThirdDirOutput, ThirdDirWorkspace, Var, ode_rk45, ode_rk45_adjoint,
        ode_rk45_forward_sens, powell_toint_star_coloring, quad_gk15, quad_gk15_adaptive,
    };

    #[cfg(feature = "optim")]
    pub use so_optim::{
        AdmmQpConfig, AdmmQpResult, AdmmWarmStart, ArmijoConfig, Bounds, CenteredGramStats,
        CoordinateDescentConfig, DiffObjective, ElasticNetPathResult, ElasticNetResult,
        FiniteDiffObjective, FistaConfig, GramAccumulator, GramSufficientStats, IpmConfig,
        IrlsConfig, IrlsModel, IrlsResult, LbfgsConfig, LeastSquaresObjective,
        LevenbergMarquardtConfig, LineSearchPoint, LineSearchResult, LogBarrierQpConfig,
        LogBarrierQpResult, LpResult, NelderMeadConfig, OptimConfig, OptimResult, OptimStatus,
        PowellConfig, QpResult, QuantileLpResult, ScalarObjective, StandardizedColumns,
        TrustRegionConfig, TwiceDiffObjective, ValidatedGram, WolfeConfig, armijo_backtracking,
        brent_min, brent_min_try, brent_root, brent_root_try, center_gram_sufficient_stats,
        compute_gram_lambda_max, compute_lambda_max, golden_section_min, golden_section_min_try,
        log_lambda_grid, minimize_bfgs, minimize_fista, minimize_lbfgs, minimize_lbfgs_b,
        minimize_levenberg_marquardt, minimize_trust_region_ncg, nelder_mead, powell,
        project_box_simplex, project_box_simplex_in_place, project_simplex,
        project_simplex_in_place, solve_elastic_net_cd, solve_elastic_net_gram_cd,
        solve_elastic_net_gram_path, solve_elastic_net_path, solve_irls, solve_log_barrier_qp,
        solve_lp, solve_non_negative_gram_ridge_active_set, solve_qp, solve_quantile_lp,
        solve_woodbury_admm_qp, standardize_columns, strong_wolfe_line_search, unscale_elastic_net,
    };

    #[cfg(feature = "dist")]
    pub use so_dist::{
        Beta, Bijector, Binomial, Censored, ChiSquared, ContinuousDist, DiscreteDist, FisherF,
        Gamma, Mixture, MultivariateDist, MultivariateNormal, Normal, Poisson, StudentT, Truncated,
    };

    #[cfg(feature = "formula")]
    pub use so_formula::{
        BSplineBasis, ContrastKind, DesignMatrix, DualDesignEval, FixedEffectTerm, Formula,
        FormulaEncoding, IndicatorSpec, IndicatorState, MultiFormula, MultiFormulaSpec,
        NaturalSplineBasis, PolyState, SunAbCell, SunAbMetadata, SunAbSpec, SunAbState,
        SunAbTarget, contrast_matrix,
    };

    #[cfg(feature = "infer")]
    pub use so_infer::{
        AvgPredictionEval, BlockBootstrapPlan, BootstrapCiMethod, BootstrapEstimate,
        BootstrapJointEstimate, BootstrapStatus, COMPARISON_SCHEMA_VERSION, CheckOutcome,
        ComposablePostStage, ContrastKind as PostContrastKind, Cr0Restriction, Cr0RestrictionKind,
        DataGridOptions, DataGridResult, DenominatorCheck, DesignDiscrepancyEntry,
        DifferentiablePredictor, EVIDENCE_SCHEMA_VERSION, Estimate, EstimateVec, EvidenceParadigm,
        EvidenceReport, Explanation, GeneratedColumn, GridMode, GridValue, HacBandwidth, HacSpec,
        HypothesisOptions, HypothesisResult, HypothesisRow, HypothesisTarget, Inference,
        InferenceComparison, InferenceDist, InferenceRequest, InferenceStatus, InferenceVcov,
        JointVcovReport, JointWaldResult, JointWaldTest, LeafInfo, MStage, MStageBuilder,
        MStageConfig, MeanHacResult, MethodEvidence, PostOptions, PostResult, PostRow,
        PosteriorDrawPlan, PosteriorEstimate, PosteriorIntervalKind, PosteriorStatus, PredictScale,
        PredictionEval, ResamplingPlan, ResamplingScheme, Rows, RowsClusterCodes, RubinConfig,
        RubinConfigBuilder, RubinMultivarResult, RubinPool, RubinScalarResult, RubinWaldResult,
        Sample, SimultaneousCiBuilder, SimultaneousCiConfig, SimultaneousCiResult,
        SingleIndexDesign, SingleIndexPredictor, SlopeEval, SlopeKind, StageIdentity,
        TimeBlockKind, TostResult as PostTostResult, TwoWayPsdPolicy, UnitChunkedEval,
        UnverifiedAssumption, UpstreamPullback, VariableShift, VarianceScope, VerifiedCheck,
        avg_comparisons, avg_comparisons_bootstrap, avg_comparisons_estimates,
        avg_comparisons_posterior, avg_predictions, avg_predictions_bootstrap,
        avg_predictions_estimates, avg_predictions_posterior, avg_slopes, avg_slopes_bootstrap,
        avg_slopes_estimates, avg_slopes_posterior, compare_inference, comparisons, datagrid,
        datagrid_for_model, hac_mean_test, hypotheses, hypotheses_posterior, predictions, slopes,
        weighted_mean_estimate,
    };

    #[cfg(feature = "stats")]
    pub use so_stats::{
        AciMethod, AciResult, AdDistribution, AlphaSpending, AndersonKSampResult, ApsResult,
        AucCiMethod, BandwidthRule, BarnardResult, BarnardStatistic, BootstrapMethod,
        BootstrapResult, BoschlooResult, BoxCoxResult, CapabilityResult, CcdAlpha, CcdKind,
        CcdResult, ConformalIntervals, CpsResult, CronbachAlphaResult, CupedResult,
        CusumChartResult, CutoffCriterion, DeLongCiResult, DeLongCovResult, DeLongTestResult,
        DescribeSummary, DesignModel, DiffEntropyMethod, DualShewhartResult, DunnettResult,
        EggerModel, EggerTestResult, EnergyTestResult, EnsembleAggregation, EwmaChartResult,
        FittedColumnImputer, FractionalFactorialResult, GageRrResult, HaltonScramble,
        HaltonSequence, HksjResult, HotellingT2Result, IccResult, IccType, KappaResult,
        KappaWeights, Kde1d, KdeNd, KendallVariant, KernelKind, KrippendorffAlphaResult,
        KrippendorffScale, LatinHypercube, LeveneCenter, LhsMode, LillieforsDist, MAX_QMC_DIM,
        MAX_SOBOL_SENSITIVITY_DIM, MetaAnalysisResult, MetaMethod, MetaRegMethod, MetaRegression,
        MetaRegressionConfig, MetaRegressionResult, MewmaChartResult, MiceConfig,
        MiceConfigBuilder, MiceEngine, MiceImputer, MiceMethod, MiceResult, MiceTrace, MmdKernel,
        MmdNullMethod, MmdTestResult, MondrianApsResult, MondrianIntervals, MultipleTestingMethod,
        MultipleTestingResult, NetSplitRow, NmaConfig, NmaContrast, NmaModel, NmaResult,
        NmaSmallValues, NmaStudy, NriIdiResult, OaxacaComponent, OaxacaFold, OaxacaReference,
        OaxacaResult, OaxacaVcov, OddsRatioResult, Ols1dResult, OnlineCov, OnlineGroupBy,
        OnlineMeanVar, OnlineOls, OnlineOlsResult, OnlineQr, OnlineStat, OptimalCutoffResult,
        OptimalDesignConfig, OptimalDesignResult, OptimalityCriterion, P2Quantile, PartialAucFocus,
        PartialAucResult, PermutationKind, PmmMatchType, PrcAucMethod, PrcCurveResult,
        PropCiMethod, QmcIntegrateResult, QuantileMethod, RcpsBound, RcpsResult,
        RelativeRiskResult, RfDonorNode, RmAnovaResult, RocCurveResult, RocDirection,
        ShewhartChartResult, SinkhornConfig, SinkhornDivergenceResult, SinkhornResult,
        SobolIndicesResult, SobolScramble, SobolSequence, SpcConstants, SpcPhase, SpcRulePreset,
        SpcRuleViolation, TieMethod, TostResult, TrimFillEstimator, TrimFillResult, TrimFillSide,
        VisitSequence, WeightedStatsConfig, WelfordAccumulator, WilcoxonZeroMethod, aci_conformal,
        adaptive_prediction_sets, adjust_pvalues, anderson_darling_test, anderson_ksamp,
        anova_oneway, ansari_bradley_test, barnard_exact_2x2, begg_mazumdar_test, bootstrap_ci,
        bootstrap_mean_with_plan, bootstrap_sd_with_plan, bootstrap_subgroup_mean_with_plan,
        bootstrap_subgroup_sd_with_plan, bootstrap_subgroup_with_plan, bootstrap_with_plan,
        boschloo_exact_2x2, box_behnken, boxcox_llf, boxcox_transform, bws_test, c_chart,
        centered_discrepancy, central_composite, chatterjee_xi, circular_mean,
        circular_resultant_length, cohens_kappa, conformal_predictive_system, covariance,
        cqr_intervals, cronbach_alpha, cupac_lin_ab_test, cuped_ab_test, cusum_chart,
        cv_plus_intervals, delong_covariance_matrix, delong_roc_ci, delong_roc_test,
        delong_test_paired, delong_test_unpaired, describe, differential_entropy, dunnett_test,
        egger_test, enbpi_intervals, energy_distance_1d, energy_distance_test,
        epps_singleton_2samp, evaluate_spc_rules, ewma_chart, expand_design_model, fleiss_kappa,
        fractional_factorial, full_factorial, full_factorial_2level, gage_rr_anova,
        group_sequential_bounds, hotelling_t2_chart, i_mr_chart, icc,
        jackknife_plus_after_bootstrap, jackknife_plus_intervals, jonckheere_terpstra_test,
        kendall_tau, krippendorff_alpha, kruskal_wallis, lilliefors_test, mann_whitney_u,
        mean_abs_dev, mean_estimate, mean_generated, meta_analysis, meta_analysis_hksj,
        mewma_chart, mmd_test, mmd_u2, mondrian_aps, mondrian_conformal_regression,
        mood_scale_test, msprt_normal, np_chart, nri_idi, oaxaca_blinder, odds_ratio_2x2, ols_1d,
        optimal_design, optimal_roc_cutoff, p_chart, page_trend_test, partial_auc, pearson_corr,
        pearson_r, permutation_test, plackett_burman, power_anova_oneway, power_chi2_gof,
        power_correlation, power_one_sample_mean, power_paired_mean, prc_auc, prc_curve,
        process_capability, proportion_confint, proportions_ztest, qmc_integrate, qmc_scale,
        quantile_sorted, r2_oos, rank_data_into, rank_gauss, raps_prediction_sets, rayleigh_test,
        rcps_threshold, relative_risk_2x2, residual_mean_estimate, residual_mean_table, rm_anova,
        roc_curve, sample_size_anova_oneway, sample_size_chi2_gof, sample_size_correlation,
        sample_size_one_sample_mean, sample_size_paired_mean, shannon_entropy, shapiro_wilk,
        sinkhorn_divergence, sinkhorn_ot, sobol_sensitivity_indices, somers_d, spc_constants,
        spearman_corr, spearman_r, split_conformal_regression, statistical_power, t_test_1samp,
        t_test_ind, t_test_rel, tost_1samp, tost_correlation, tost_ind, tost_paired,
        tost_two_proportions, trim_and_fill, tukey_hsd, u_chart, wasserstein_1d,
        watson_williams_test, weighted_conformal_regression, weighted_zscore, wilcoxon_signed_rank,
        winsorize_bounds, wls_1d, xbar_r_chart, xbar_s_chart, yeojohnson_llf, yeojohnson_transform,
        zscore,
    };

    #[cfg(feature = "reg")]
    pub use so_reg::{
        AdNlmeFunction, AdNlsFunction, AnovaLmResult, AnovaLmRow, BamConfig, BamConfigBuilder,
        BamFit, BamModel, BetaLink, BetaRegConfig, BetaRegFit, BetaRegModel, ClusterSpec,
        Cr0Estimability, DEFAULT_REPCA_TOL, DebiasedLasso, DebiasedLassoConfig, DebiasedLassoFit,
        DeltaMethodResult, DesignColumn, DiscreteConfig, ElasticNetCvFit, ElasticNetModel,
        FittedCyclicCubic, FittedPSpline, FittedSmoothBlock, FittedSmoothKind,
        FittedTensorMarginal, FittedTensorProduct, FittedThinPlate, FixedXKnockoffs, FosrConfig,
        FosrFit, FosrPredictorFit, Fpca, FpcaConfig, FpcaFit, FunctionOnScalarReg,
        FunctionalEffectFit, FunctionalPredictor, FusedLasso, FusedLassoConfig, FusedLassoFit,
        FusedLassoSolver, GamConfig, GamConfigBuilder, GamFit, GamFormulaSmooth, GamModel,
        GamSmoothingMethod, GamSpec, GamSpecBuilder, GamTermPrediction, GamlssAlgorithm,
        GamlssConfig, GamlssConfigBuilder, GamlssFamily, GamlssFit, GamlssModel, GamlssParamDesign,
        GamlssParamFit, GamlssParamSpec, GamlssPrediction, GeeConfig, GeeFit, GeeModel, GlmConfig,
        GlmFamily, GlmFit, GlmLink, GlmModel, GlmStage, GlmStageBuilder, GlmStageConfig,
        GlmmApprox, GlmmConfig, GlmmConfigBuilder, GlmmFamily, GlmmFit, GlmmModel, GlmmRandomTerm,
        GlmmSpec, GlmmSpecBuilder, GlsModel, GlsarModel, GroupLasso, GroupLassoConfig,
        GroupLassoCvFit, GroupLassoFit, GroupLassoPathFit, HeckmanTwoStep, HurdleKind, HurdleModel,
        KernelReg, KernelRegFit, KernelRegKind, KnockoffConfig, KnockoffFdrMode, KnockoffMethod,
        KnockoffResult, KnockoffStat, LassoLambdaScale, LinearFit, LinearPrediction, LmFTestResult,
        LmmConfig, LmmConfigBuilder, LmmFit, LmmModel, LmmSpec, LmmSpecBuilder, LogitModel,
        LogitStage, LowessResult, MarginalEffectKind, MarginalEffectsResult, McpRegression,
        MixedLogitConfig, MixedLogitConfigBuilder, MixedLogitFit, MixedLogitModel, MmEstimator,
        ModelXKnockoffs, MultinomialLogit, Nb2LogLikEval, NegBinModel, NestIiaDiagnostic,
        NestedLogitConfig, NestedLogitConfigBuilder, NestedLogitFit, NestedLogitModel, NlmeConfig,
        NlmeConfigBuilder, NlmeFit, NlmeFunction, NlmeMethod, NlmeModel, NlsConfig,
        NlsConfigBuilder, NlsFit, NlsFunction, NlsModel, NlsPrediction, NlsProfileCi,
        NonconvexConfig, NonconvexCvFit, NonconvexFit, NonconvexMethod, NonconvexPathFit,
        NonconvexPenalty, OlsModel, OlsStage, OrderedLink, OrderedModel, PaceConfig, PaceFit,
        ParsedGamFormula, PenalizedLogitConfig, PenalizedLogitFit, PenalizedLogitModel,
        PenalizedLoss, PolyhedralInferenceResult, PriceParam, ProbitModel, QuadratureRule,
        QuantRegConfig, QuantRegFit, QuantRegModel, QuantRegSeMethod, RandomCoefDist,
        RandomCovStructure, RePcaReport, RecursiveLs, RecursiveLsResult, RegistrationResult,
        RestrictedLsFit, RestrictedLsModel, RidgeCvCriterion, RidgeCvFit, RidgeFit, RidgeGramFit,
        RidgeModel, RlmConfig, RlmCovType, RlmFit, RlmModel, RobustNorm, RollingOls,
        RollingOlsConfig, RollingOlsResult, ScadRegression, ScalarOnFunctionReg, ScaleEstimator,
        ScaleMethod, SelectiveInferenceConfig, SelectiveInferenceResult, SelectiveInferenceRow,
        SmoothBasis, SmoothKernel, SmoothTerm, SmoothTestRow, SmoothingSpline, SmoothingSplineFit,
        SofrConfig, SofrFit, SparseCurve, SparseGroupLasso, SparseGroupLassoConfig,
        SparseGroupLassoCvFit, SparseGroupLassoFit, SparseGroupLassoPathFit, SrvfConfig,
        TheilSenResult, TobitModel, VcovRequest, WildBootstrapConfig, WildBootstrapWeight,
        WlsModel, WorkingCorrelation, WtpEntry, WtpReport, ZeroInflatedKind, ZeroInflatedModel,
        anova_lm_nested, breusch_godfrey_test, breusch_pagan_test, check_design_cr0_estimability,
        chow_test, compute_cr2_vcov, compute_linear_sandwich_vcov, compute_re_pca,
        compute_sandwich_vcov, covratio, default_ridge_lambdas, delta_method, dfbetas,
        durbin_watson, fit_smooth_block, flsa_1d, fraiman_muniz_depth, goldfeld_quandt_test,
        internally_studentized_residuals, knockoff_threshold, likelihood_ratio_test, lowess,
        modified_band_depth, nb2_loglik_and_derivs, parse_gam_formula, quadrature_weights,
        ramsey_reset_test, register_landmark, register_srvf, selective_inference_lasso,
        selective_inference_polyhedral, solve_knockoff_s, solve_ridge_gram, solve_ridge_gram_path,
        theil_sen_1d, white_test, wild_cluster_bootstrap,
    };

    #[cfg(feature = "panel")]
    pub use so_panel::{
        AdGmmMoments, AttGtCell, AugSynthConfig, AugSynthFit, AugmentedSynth, BetweenModel,
        BorusyakConfig, BorusyakFit, BorusyakImputation, CallawaySantAnna, CallawaySantAnnaConfig,
        CallawaySantAnnaFit, ControlGroup, DidAggEntry, DidAggregation, DidAggregationResult,
        DidEstMethod, DynamicPanelConfig, DynamicPanelGmm, DynamicPanelGmmFit, DynamicPanelMethod,
        ElConfig, ElConfigBuilder, EmpiricalLikelihoodResult, EquationFit, EventStudy,
        EventStudyConfig, EventStudyFit, EventTimeEstimate, FamaMacBeth, FamaMacBethConfig,
        FamaMacBethFit, FamaMacBethSeMethod, FeGlmConfig, FeGlmFit, FeGlmModel, FeNegBinFit,
        FeNegBinModel, FeOlsConfig, FeOlsFit, FeOlsModel, FeOlsStage, FePoissonModel,
        FirstDifferenceModel, FixestMulti, GmmMomentCov, GmmMomentFunction, GmmWeighting,
        HonestDidMethod, HonestDidResult, HonestDidSensitivity, IvConfig, IvDiagnostics,
        IvEstimator, IvFit, IvModel, MultiSplitMode, NonlinearGmmConfig, NonlinearGmmConfigBuilder,
        NonlinearGmmFit, NonlinearGmmModel, PanelLinearConfig, PanelLinearFit, PanelVcovSpec,
        PooledOlsModel, PreparedFeOls, RandomEffectsConfig, RandomEffectsFit, RandomEffectsModel,
        RddConfig, RddDensityTestResult, RddFit, RddKernel, RddModel, ReVarianceMethod,
        RiPermutationScheme, RiStatKind, RiTestConfig, RiTestResult, SdidConfig, SdidFit,
        SdidSeMethod, SeparationCheck, SunAbraham, SunAbrahamConfig, SunAbrahamFit, SurConfig,
        SurFit, SurModel, SynthConfig, SynthFit, SyntheticControl, SyntheticDid, SystemEquation,
        ThreeSlsFit, ThreeSlsModel, c_statistic, el_mean_ci, empirical_likelihood_estimating_eq,
        empirical_likelihood_mean, empirical_likelihood_mean_1d, endogeneity_c_statistic,
        feglm_multi, fenegbin_multi, feols_multi, fepois_multi, hausman_test, pesaran_cd_test,
        rdd_density_test, ritest_feols, ritest_ols,
    };

    #[cfg(feature = "tsa")]
    pub use so_tsa::{
        AcfResult, AdfResult, AdfTrend, Adida, ArEstimate, ArchLmResult, ArdlBoundsTest, ArdlCase,
        ArdlConfig, ArdlConfigBuilder, ArdlFit, ArdlModel, ArimaConfig, ArimaFit, ArimaModel,
        ArimaOrder, AutoArima, AutoArimaConfig, AutoArimaCriterion, AutoCes, AutoCesConfig,
        AutoCesConfigBuilder, AutoCesFit, BatchModelSpec, BdsResult, BnsJumpTestResult, BocpdModel,
        BocpdResult, BoundsCriticalValues, CesSeasonality, ChangepointResult, ClarkWestResult,
        CointRegConfig, CointRegFit, CointTrend, CpdCost, CpdPenalty, CriticalValues,
        CrostonClassic, CrostonSba, CscvConfig, CscvMetric, CscvResult, DccConfig, DccGarch,
        DccGarchFit, DecomposeKind, DecomposeResult, DfGlsResult, DfGlsTrend, DfmConfig, DfmFit,
        DfmMqConfig, DfmMqConfigBuilder, DfmMqFit, DieboldMarianoResult, DmLoss,
        DynamicFactorModel, DynamicFactorMq, EngleGrangerResult, ErmVariant, EsAcerbiSzekelyResult,
        EsMcNeilFreyResult, EtsConfig, EtsError, EtsFit, EtsModel, EtsSeasonal, EtsSpec, EtsTrend,
        ForecastPanelResult, ForecastResult, ForecastRunner, ForecastRunnerBuilder,
        ForecastRunnerConfig, GarchConfig, GarchFit, GarchForecast, GarchModel, GrangerResult,
        HamiltonFilterResult, HannanRissanenFit, HawkesConfig, HawkesDecaySpec, HawkesFit,
        HawkesGoodnessOfFit, HawkesLogLikGrad, HawkesProcess, HawkesSimulation, HierarchyMatrix,
        HmmConfig, HmmEmission, HmmEmissionParams, HmmFit, HmmInitMethod, HmmModel, Imapa,
        InnovationDist, IntermittentFit, IrfBootstrapConfig, IrfResult, JohansenDetOrder,
        JohansenResult, KalmanFilterResult, KalmanSmootherResult, KpssCriticalValues, KpssResult,
        KpssTrend, LagSelection, LocalProjections, LocalProjectionsResult, MarkovSwitchingConfig,
        MarkovSwitchingFit, MarkovSwitchingModel, McsConfig, McsResult, McsStat, MeanSpec,
        MidasConfig, MidasConfigBuilder, MidasFit, MidasModel, MidasPredictInput, MidasWeight,
        MinTraceMethod, MstlConfig, MstlResult, PanelSeries, PermbuResult, PhillipsOuliarisResult,
        PhillipsPerronResult, PoTestType, PolitisWhiteResult, ReconcileMethod, ReconcileResult,
        SeasonalOrder, SeriesForecast, SpaConfig, SpaResult, SpectralDensity, StateInit,
        StateSpaceForecast, StateSpaceSpec, StlConfig, SvarFit, SvarIdent, SvarModel, Tbats,
        TbatsConfig, TbatsConfigBuilder, TbatsFit, ThetaFit, ThetaModel, TimeMatrix, TimeVector,
        TopDownProportions, TrendCycleResult, Tsb, UcConfig, UcFit, UcLevel,
        UnobservedComponentsModel, VarChristoffersenResult, VarFit, VarForecast, VarKupiecResult,
        VarLagScore, VarModel, VarOrderSelection, VarTrend, VarianceRatioResult, VecmFit,
        VecmModel, VolForecastMethod, VolSpec, ZaBreak, ZivotAndrewsResult, acf, adf_test,
        andrews_bandwidth, arch_lm_test, bds_test, binseg_detect, bipower_variation, bk_filter,
        bns_jump_test, bocpd_detect, bootstrap_acf_with_plan, bootstrap_sharpe_with_plan,
        bootstrap_ts_with_plan, box_pierce_test, burg, ccf, cf_filter, circular_block_bootstrap,
        clark_west_test, classical_decompose, cscv_overfitting_test, df_gls_test,
        diebold_mariano_test, engle_granger_test, es_acerbi_szekely_test, es_mcneil_frey_test,
        fit_ccr, fit_dols, fit_fmols, hamilton_filter, hannan_rissanen_arma, hp_filter,
        is_ar_stationary, johansen_test, kalman_filter, kalman_smoother, kernel_cpd_detect,
        kpss_test, ljung_box_test, model_confidence_set, moving_block_bootstrap, mstl_decompose,
        pacf, pelt_detect, periodogram, phillips_ouliaris_test, phillips_perron_test,
        politis_white_block_length, realized_kernel, realized_variance, reconcile_forecasts,
        reconcile_permbu, seasonal_naive_forecast, select_var_order, simulation_smoother, spa_test,
        stationary_bootstrap, stl_decompose, var_christoffersen_test, var_kupiec_test,
        variance_ratio_test, welch_psd, yule_walker, zivot_andrews_test,
    };

    #[cfg(feature = "learners")]
    pub use so_learners::{
        ClassifierFactory, DecisionTreeClassifier, DecisionTreeClassifierFactory,
        DecisionTreeRegressor, DecisionTreeRegressorFactory, ElasticNetLearner, FittedElasticNet,
        FittedPenalizedLogit, FittedRidge, FittedSplineGamClassifier, FittedSplineGamRegressor,
        ForestConfig, GbdtConfig, GbdtConfigBuilder, GbdtLoss, GrfCausalForest, GrfConfig,
        GrfIvForest, GrfPrediction, GrfQuantileForest, GrfRegressionForest, HistGbdtClassifier,
        HistGbdtClassifierFactory, HistGbdtRegressor, HistGbdtRegressorFactory, HistGbdtSurvival,
        InterventionalTreeShapExplainer, IsotonicCalibrator, IsotonicConfig, IsotonicConfigBuilder,
        IsotonicDirection, IsotonicOutOfBounds, IsotonicRegression, LearnerSpec,
        PenalizedLogitLearner, Predictor, ProbPredictor, RandomForestClassifier,
        RandomForestClassifierFactory, RandomForestRegressor, RandomForestRegressorFactory,
        RegressorFactory, RidgeLearner, SparseForestWeights, SplineBasisKind, SplineGamLearner,
        SurvivalAftDist, SurvivalGbdtConfig, SurvivalGbdtConfigBuilder, SurvivalGbdtLoss,
        SurvivalTieMethod, TreeConfig, TreeCriterion, TreeNode, TreeShapAlgorithm,
        TreeShapExplainer, TreeShapInteractions, TreeShapValues,
    };

    #[cfg(feature = "causal")]
    pub use so_causal::{
        AipwConfig, AipwEstimator, AnomalyAttributionConfig, AnomalyAttributionConfigBuilder,
        AnomalyScorer, BenchmarkConfounderResult, BlpTestResult, CatePrediction, CausalEstimand,
        CausalForestDml, CausalForestDmlConfig, CausalGraph, CausalMechanism, CausalMechanismSpec,
        CiTest, CiTestResult, CinelliHazlettResult, ClassicalCausalResult, CovariateBalance, Cpdag,
        Dagma, DagmaConfig, DagmaConfigBuilder, DidCellKey, DidControlGroup, DidPrePeriodMode,
        DidScoreKind, DirectLingam, DirectLingamConfig, DirectLingamConfigBuilder, DiscoveryGraph,
        DiscoveryResult, DistributionChangeConfig, DistributionChangeConfigBuilder,
        DistributionChangeMetric, DmlApo, DmlApoConfig, DmlApos, DmlAposConfig,
        DmlAposConfigBuilder, DmlAposResult, DmlConfig, DmlCvar, DmlDid, DmlDidCs, DmlDidMulti,
        DmlDidMultiConfig, DmlDidMultiConfigBuilder, DmlDidMultiResult, DmlExtResult, DmlIivm,
        DmlIrm, DmlLplr, DmlLplrConfig, DmlLplrConfigBuilder, DmlLpq, DmlPliv, DmlPlpr,
        DmlPlprConfig, DmlPlprConfigBuilder, DmlPlr, DmlPq, DmlQte, DmlQteConfig,
        DmlQteConfigBuilder, DmlQuantileConfig, DmlQuantileConfigBuilder, DmlResult,
        DmlSensitivityConfig, DmlSensitivityElements, DmlSensitivityResult, DmlSsm, DrFinalKind,
        DrLearner, DrLearnerConfig, DynamicDml, DynamicDmlConfig, DynamicDmlConfigBuilder,
        DynamicDmlResult, EValueResult, EValueScale, Endpoint, FciAlgorithm, FciConfig,
        FciConfigBuilder, GatesTestResult, GcmAttributionResult, GesAlgorithm, GesConfig,
        GesConfigBuilder, GesScore, IdentificationMethod, IdentificationResult,
        IntrinsicInfluenceConfig, IntrinsicInfluenceConfigBuilder, IntrinsicMetric, IpwConfig,
        IpwEstimator, IrmScore, LinearDml, LinearDmlConfig, LplrScore, MatchingConfig,
        MatchingEstimator, MatchingMetric, MatchingResult, MultiplierBootMethod,
        MultiplierBootstrapResult, NonParamDml, NonParamDmlConfig, OrthoIv, OrthoIvConfig,
        OrthoIvConfigBuilder, OrthoIvResult, OverlapMask, Pag, PcAlgorithm, PcConfig,
        PcConfigBuilder, PlprTransform, PlrScore, PolicyEvaluation, PolicyNode, PolicyTree,
        ProbExpr, PropensityCalibration, PropensityConfig, PropensityConfigBuilder,
        PropensityProcessor, PropensityResult, PropensityTrim, QteMethod, RLearner, RScorer,
        RScorerConfig, RScorerConfigBuilder, RScorerResult, RefutationResult, SLearner,
        SparseLinearDml, SparseLinearDmlConfig, StructuralCausalModel, TLearner, TmleConfig,
        TmleEstimator, TmleResult, UpliftRateResult, XLearner, attribute_anomalies,
        benchmark_confounder_from_stats, blp_test, bootstrap_refuter, ci_test,
        cinelli_hazlett_sensitivity, covariate_balance_smd, crump_overlap_mask,
        data_subset_refuter, distribution_change_attribution, dml_sensitivity_bounds,
        dummy_outcome_refuter, e_value, gates_test, intrinsic_causal_influence,
        multiplier_bootstrap, orientation_f1, placebo_treatment_refuter,
        random_common_cause_refuter, skeleton_f1, structural_hamming_distance, uplift_qini_autoc,
        varsortability,
    };

    #[cfg(feature = "survival")]
    pub use so_survival::{
        AalenAdditiveModel, AalenConfig, AalenFit, AalenJohansen, AalenJohansenFit,
        AalenWeightKind, AftConfig, AftFamily, AftFit, AftModel, ConcordanceResult, CoxConfig,
        CoxPhFit, CoxPhModel, CoxTimeVarying, CoxTimeVaryingFit, CoxZphResult, CoxnetConfig,
        CoxnetModel, CureLatency, CvCoxnetConfig, CvCoxnetResult, FineGrayConfig, FineGrayFit,
        FineGrayModel, FlemingHarrington, FlemingHarringtonFit, FrailtyDist, KaplanMeier,
        KaplanMeierFit, KmCiMethod, LifeTableRow, LogRankTestResult, LogRankWeight, McfResult,
        MedianSurvival, MixtureCureConfig, MixtureCureFit, MixtureCureModel, MultiStateAjFit,
        MultiStateCoxConfig, MultiStateCoxFit, MultiStateEpisode, MultiStateModel,
        MultiStateRmstResult, NelsonAalen, NelsonAalenFit, RandomSurvivalForest, RecurrentConfig,
        RecurrentEventFit, RecurrentEventModel, RecurrentMethod, RmstResult, RoystonParmarConfig,
        RoystonParmarFit, RoystonParmarModel, RoystonParmarScale, RsfConfig, RsfConfigBuilder,
        RsfSampleMode, RsfSplitRule, RsfSplitSearch, SharedFrailtyConfig, SharedFrailtyCox,
        SharedFrailtyFit, StateOccupationResult, StratumBaseline, SurvCalibMethod,
        SurvivalCalibrationResult, TieMethod as SurvTieMethod, TransitionCovariateMode,
        TransitionCoxEntry, TransitionGraph, TurnbullConfig, TurnbullFit, TurnbullInterval,
        TurnbullNpmle, ZphCovariateRow, ZphTransform, concordance_index, concordance_index_details,
        cox_zph_test, cox_zph_test_with_coef, cv_coxnet, integrated_brier_score, ipcw_brier_score,
        logrank_test, logrank_trend_test, mcf_ghosh_lin, mcf_nelson_aalen, survival_calibration,
        time_dependent_auc, uno_c_index, weighted_logrank_test,
    };

    #[cfg(feature = "multivar")]
    pub use so_multivar::{
        BivariateCopula, BivariateCopulaFamily, BlrtResult, BoxMResult, CaFit, CanonicalTest, Cca,
        CompositionalPredictorFit, CompositionalRegressionFit, CorrespondenceAnalysis, DifType,
        EtsDifFlag, EvtMethod, FactorAnalysis, FactorAnalysisConfig, FactorMethod, FactorRotation,
        FactorScoreMethod, FastIca, FastIcaConfig, FimlSemFit, GaussianCopula, GaussianMixture,
        GevFit, GmmConfig, GmmCovType, GmmFitEvaluation, GpdFit, GraphicalLassoResult,
        HenzeZirklerResult, HotellingResult, IcaAlgorithm, IcaFun, IlrBasis, ItemFitSChi2,
        ItemType, LcaConfig, LcaConfigBuilder, LcaFit, LcaModel, LdaModel, LowOverlapPolicy,
        LowRankLedoitWolfResult, LpaConfig, LpaConfigBuilder, LpaCovProfile, LpaFit, LpaModel,
        LrDifRow, M2FitResult, ManovaResult, ManovaStat, MantelHaenszelDifRow, MardiaTestResult,
        McaFit, McaMethod, Mds, MdsConfig, MdsConfigBuilder, MdsFit, MdsMethod, MdsTieHandling,
        MeanResidualLifePoint, MirtAlgorithm, MirtConfig, MirtFit, MirtItemParams, MirtModel,
        ModificationIndex, Pca, PcaConfig, PersonScoreResult, PlsRegression,
        PolychoricMatrixResult, PolychoricResult, PolyserialResult, ProbabilisticPca, QdaModel,
        RandomizedPca, ReturnLevelResult, SemConfig, SemEstimator, SemFit, SemFitIndices,
        SemFormula, SemMissing, SemModel, SemModelSpec, SemOperator, SemParamEstimate, SemSeKind,
        SemTerm, ShrinkageCovResult, SparsePca, StudentTCopula, TailIndexEstimate, VineCopula,
        VineCriterion, VineStructure, WlsmvSemFit, aitchison_center, aitchison_distance, alr,
        bivariate_normal_cdf, box_m_test, closure, clr, compositional_predictor_regression,
        compositional_regression, ewma_cov, fit_fiml, fit_wlsmv, graphical_lasso,
        henze_zirkler_test, hill_estimator, hotelling_t2_1samp, hotelling_t2_2samp, ilr,
        ilr_basis_matrix, inv_alr, inv_clr, inv_ilr, ledoit_wolf_cov, ledoit_wolf_cov_low_rank,
        ledoit_wolf_cov_low_rank_with_ddof, ledoit_wolf_cov_pairwise_nan,
        ledoit_wolf_cov_pairwise_nan_with_options, ledoit_wolf_cov_with_ddof, lr_dif, manova,
        mantel_haenszel_dif, mardia_normality_test, mean_residual_life, oas_cov,
        pickands_estimator, polychoric_corr, polychoric_matrix, polychoric_matrix_from_mat,
        polyserial_corr, pseudo_observations, replace_zeros_multiplicative, sample_cov_low_rank,
        tetrachoric_corr, variation_matrix,
    };

    #[cfg(feature = "bayes")]
    pub use so_bayes::{
        AbcDistance, AbcKernel, AbcTarget, AdviConfig, AdviMode, AdviResult, ArdBaseKernel,
        AutoScalePrior, BartConfig, BartConfigBuilder, BartFit, BartKind, BartModel, BartNode,
        BartPrediction, BartTree, BayesFactorResult, BayesFamily, BayesFormulaConfig,
        BayesFormulaModel, BayesLinearConfig, BayesLogisticConfig, BayesRegressionResult,
        BhCalibrationConfig, BhCalibrationResult, BhParamResult, CalibrationFailure,
        ClosureAbcTarget, ClosureLogDensity, CompiledBayesModel, CompoundInferenceData,
        CompoundNutsGibbsConfig, CompoundNutsGibbsConfigBuilder, CompoundTarget, DiscreteDomain,
        DiscreteGibbsConfig, DiscreteGibbsConfigBuilder, DiscreteGibbsResult, DiscreteGibbsTarget,
        DiscreteKernelKind, DiscreteParamDiagnostics, DiscreteScanOrder, ExactGp, ExactGpConfig,
        ExactGpConfigBuilder, ExactGpFit, GpKernel, GpPrediction, HierarchicalNormalConfig,
        HmcConfig, HsgpBasis, HsgpConfig, HsgpConfigBuilder, HsgpFit, HsgpHandle, HsgpKernel,
        HsgpModel, HsgpPriorSpec, InferenceData, LaplaceConfig, LaplaceResult, LogDensity,
        LogDensityEval, LooPitConfig, LooPitResult, MarkovKernel1d, MassMatrixKind, MclmcConfig,
        MclmcDiagnostics, MetropolisConfig, ModelBuilder, ModelComparisonResult,
        ModelComparisonRow, NutsConfig, Param, ParamSummary, PathfinderConfig, PathfinderResult,
        PosteriorSummary, PredictiveSamples, PsisLooResult, QuasiseparableGp1d,
        QuasiseparableGp1dConfig, QuasiseparableGp1dConfigBuilder, QuasiseparableGp1dFit,
        RandomEffectBlockMeta, RandomEffectsParam, ReferenceMoments, RvHandle, RvVecHandle,
        SampleStats, SavageDickeyResult, SbcConfig, SbcParamResult, SbcResult, SigmaPrior,
        SliceConfig, SmcAbcConfig, SmcAbcConfigBuilder, SmcAbcResult, SmcAbcStopReason, SmcConfig,
        SmcKernel, SmcResult, SmcTarget, SparseGp, SparseGpConfig, SparseGpConfigBuilder,
        SparseGpFit, SparseGpMethod, SparseGpObjectiveGrad, SparseLaplaceConfig, SparseLaplaceEval,
        SparseLaplaceResult, TestedMoment, WaicResult, WalnutsConfig, WeightMethod, bayes_factor,
        bayesian_linear_regression, bayesian_logistic_regression, bfmi_per_chain,
        bfmi_per_chain_matrix, compare_models, ess_adjusted_bh_test,
        ess_adjusted_bh_test_from_draws, ess_bulk, ess_bulk_matrix, ess_tail, ess_tail_matrix, eti,
        eval_marginal_laplace, fit_advi, fit_hierarchical_normal, fit_laplace,
        fit_marginal_laplace, fit_pathfinder, hdi, hierarchical_normal_model,
        hierarchical_normal_model_configured, hsgp_rq_spectral_density_quad, hsgp_spectral_density,
        loo_pit, loo_pit_continuous, loo_pit_discrete, loo_pit_discrete_cdf, mcse_mean,
        mcse_mean_matrix, mcse_sd, mcse_sd_matrix, psis_loo, psis_smooth_log_weights, r_hat,
        r_hat_matrix, sample_compound_nuts_gibbs, sample_discrete_gibbs, sample_hmc, sample_mclmc,
        sample_metropolis, sample_nuts, sample_slice, sample_smc, sample_smc_abc, sample_walnuts,
        savage_dickey_bf, sbc_check, sbc_from_draws, sbc_from_ranks, summarize, waic,
    };

    #[cfg(feature = "survey")]
    pub use so_survey::{
        CalibrationFun, FayHerriotResult, FpcSpec, LonelyPsuPolicy, QuantileCiMethod, QuantileRule,
        RakeMargin, RaoScottTestMethod, RaoScottTestResult, ReplicateDesign, ReplicateEstimate,
        ReplicateMethod, SaeMethod, SurveyCoxConfig, SurveyCoxPhFit, SurveyCoxTieMethod,
        SurveyDesign, SurveyDesignBuilder, SurveyEstimateResult, SurveyGlmConfig, SurveyGlmFit,
        SurveyKmResult, SurveyLinearizedInference, SurveyQuantileResult, calibrate_greg,
        calibrate_greg_replicates, post_stratify, post_stratify_replicates, rake, rake_replicates,
        sae_fay_herriot, svy_coxph, svy_glm, svy_glm_formula, svy_km, svy_mean, svy_quantile,
        svy_ratio, svy_total,
    };

    #[cfg(feature = "spatial")]
    pub use so_spatial::{
        Contiguity, CsrEnvelopeConfig, CsrEnvelopeResult, CsrEnvelopeSummary, CsrProcessKind,
        EdgeCorrection, EmpiricalVariogram, EsdaConfig, EsdaConfigBuilder, FemSpdeMatern,
        GearyResult, GetisOrdGResult, GetisOrdLocalResult, GwrConfig, GwrConfigBuilder,
        GwrCriterion, GwrFit, GwrKernel, GwrModel, GwrPredictInput, GwrSigmaMode, IslandPolicy,
        JoinCountStat, JoinCountsResult, JoinSampling, KnnSymmetry, KrigingLooCv,
        KrigingPrediction, LisaConfig, LisaConfigBuilder, LisaQuadrant, LisaResult, LogDetMethod,
        LogDetResult, MgwrConfig, MgwrConfigBuilder, MgwrConvergence, MgwrFit, MgwrModel,
        MoranResult, OrdinaryKriging, PairCorrelationResult, RectWindow, RipleyKResult,
        RipleyLResult, SarFit, SarModel, SararFit, SararModel, SdmFit, SdmModel,
        SemFit as SpatialSemFit, SemModel as SpatialSemModel, SlxFit, SlxModel, SpatialGmConfig,
        SpatialGmConfigBuilder, SpatialGmFit, SpatialGmMethod, SpatialGmModel, SpatialImpactRow,
        SpatialImpacts, SpatialLmTests, SpatialMlConfig, SpatialMlConfigBuilder,
        SpatialPredictInput, SpatialWeights, SpdePosterior, TriangularMesh2d, UniversalKriging,
        VarianceAssumption, VariogramEstimator, VariogramFit, VariogramModelKind, WeightStyle,
        bivariate_moran, csr_envelope, empirical_variogram, fit_variogram, geary_c, getis_ord_g,
        getis_ord_gi_star, join_counts, local_moran_lisa, moran_i, pair_correlation_g, ripley_k,
        ripley_l, spatial_lm_tests, spatial_log_det,
    };
}

/// Return the StatOxide workspace version string.
#[must_use]
pub const fn version() -> &'static str {
    VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_core_constant() {
        assert_eq!(version(), VERSION);
        assert!(!version().is_empty());
    }

    #[test]
    fn core_reexports_work_through_umbrella() {
        assert_eq!(MissingPolicy::default(), MissingPolicy::Propagate);
        assert!(core::validate_positive("alpha", 0.05).is_ok());
        let err: SoResult<()> = core::validate_probability("p", 1.5);
        assert!(matches!(err, Err(SoError::InvalidInput(_))));
    }

    #[cfg(all(
        feature = "special",
        feature = "linalg",
        feature = "dist",
        feature = "formula"
    ))]
    #[test]
    fn end_to_end_formula_qr_ols_and_student_t_inference() {
        use crate::prelude::*;

        // Synthetic linear model: y = 2.0 + 3.0 * x1 - 1.5 * x2 + 0.5 * I(group == "b") + eps
        let mut rng = SoRng::seed(42);
        let n = 40usize;
        let mut x1 = Vec::with_capacity(n);
        let mut x2 = Vec::with_capacity(n);
        let mut grp = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n {
            let v1 = (i as f64) * 0.1 - 2.0;
            let v2 = ((i * 7) % 11) as f64 * 0.25 - 1.0;
            let g = if i % 2 == 0 { "a" } else { "b" };
            let g_eff = if g == "b" { 0.5 } else { 0.0 };
            let noise = 0.05 * rng.standard_normal();
            x1.push(v1);
            x2.push(v2);
            grp.push(g);
            y.push(2.0 + 3.0 * v1 - 1.5 * v2 + g_eff + noise);
        }

        let table = Table::from_columns([
            ("y", OwnedColumn::F64(y)),
            ("x1", OwnedColumn::F64(x1)),
            ("x2", OwnedColumn::F64(x2)),
            ("grp", OwnedColumn::from_strings(&grp)),
        ])
        .expect("build table");

        let f = Formula::parse("y ~ x1 + x2 + grp").expect("parse formula");
        let dm = f
            .materialize(&table.as_view(), MissingPolicy::Raise)
            .expect("materialize formula");
        assert_eq!(dm.col_names, vec!["(Intercept)", "x1", "x2", "grp[T.b]"]);

        let qr = ColPivQrSolver::factor(dm.x.as_ref(), None).expect("qr factor");
        assert_eq!(qr.rank(), 4);
        let y_col = dm.y.as_ref().expect("response y");
        let beta = qr.solve_ls(y_col.as_ref()).expect("solve ls");
        let xtx_inv = qr.xtx_pinv().expect("xtx pinv");
        let hat = qr.hat_diag().expect("valid QR leverage");
        let hat_sum: f64 = hat.iter().sum();
        assert!((hat_sum - 4.0).abs() < 1e-11);

        // Residual variance & Student-t p-values
        let df = (n - 4) as f64;
        let mut rss = 0.0_f64;
        for i in 0..n {
            let mut pred = 0.0_f64;
            for j in 0..4 {
                pred += dm.x[(i, j)] * beta[j];
            }
            let r = y_col[i] - pred;
            rss += r * r;
        }
        let s2 = rss / df;
        let t_dist = StudentT::new(df).expect("t dist");
        let se_x1 = (s2 * xtx_inv[(1, 1)]).sqrt();
        let t_stat_x1 = beta[1] / se_x1;
        let p_val_x1 = 2.0 * t_dist.sf(t_stat_x1.abs());

        assert!((beta[0] - 2.0).abs() < 0.05);
        assert!((beta[1] - 3.0).abs() < 0.02);
        assert!((beta[2] + 1.5).abs() < 0.05);
        assert!((beta[3] - 0.5).abs() < 0.05);
        assert!(p_val_x1 < 1e-15);
        assert!((special::norm_cdf(0.0) - 0.5).abs() < 1e-15);
    }

    #[cfg(all(feature = "autodiff", feature = "optim", feature = "dist"))]
    #[test]
    fn end_to_end_autodiff_lbfgs_normal_mle() {
        use crate::prelude::*;

        struct GraphNegLogLik {
            graph: CompiledGraph,
        }

        impl ScalarObjective for GraphNegLogLik {
            fn value(&self, x: &[f64]) -> SoResult<f64> {
                let mut ws = self.graph.new_workspace();
                self.graph.eval_value(x, &mut ws)
            }
        }

        impl DiffObjective for GraphNegLogLik {
            fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                let mut ws = self.graph.new_workspace();
                let (val, g) = self.graph.eval_value_and_grad(x, &mut ws)?;
                grad.copy_from_slice(g);
                Ok(val)
            }
        }

        let data = [1.8, 2.1, 2.4, 1.9, 2.3, 2.0, 2.2, 1.7];
        let sample_mean = data.iter().sum::<f64>() / (data.len() as f64);
        let sample_var =
            data.iter().map(|&v| (v - sample_mean).powi(2)).sum::<f64>() / (data.len() as f64);

        let mut gb = GraphBuilder::new();
        let mu = gb.param("mu");
        let log_sigma = gb.param("log_sigma");
        let sigma = gb.exp(log_sigma);
        let mut ll_terms = Vec::with_capacity(data.len());
        for &obs in &data {
            let xv = gb.constant(obs);
            ll_terms.push(dist::normal_logpdf_var(&mut gb, xv, mu, sigma));
        }
        let total_ll = gb.sum(&ll_terms);
        let neg_ll = gb.neg(total_ll);
        let graph = gb.compile(neg_ll).expect("compile graph");

        let obj = GraphNegLogLik { graph };
        let res = optim::minimize_lbfgs(&obj, &[0.0, 0.0], &LbfgsConfig::default()).expect("lbfgs");
        assert!(res.converged);
        assert!((res.x[0] - sample_mean).abs() < 1e-6);
        assert!((res.x[1].exp() - sample_var.sqrt()).abs() < 1e-6);
    }

    #[cfg(all(feature = "formula", feature = "linalg", feature = "optim"))]
    #[test]
    fn end_to_end_hdfe_fwl_quantile_and_elastic_net() {
        use crate::prelude::*;

        // Two-way FE Frisch-Waugh-Lovell exact slope recovery: y = 2.5 * x + alpha_i + gamma_t
        let table = Table::from_columns([
            (
                "y",
                OwnedColumn::F64(vec![
                    10.0 + 1.0 + 2.5 * 1.0,
                    10.0 + 3.0 + 2.5 * 2.0,
                    20.0 + 1.0 + 2.5 * 4.0,
                    20.0 + 3.0 + 2.5 * 1.0,
                    30.0 + 1.0 + 2.5 * 2.0,
                    30.0 + 3.0 + 2.5 * 5.0,
                ]),
            ),
            ("x", OwnedColumn::F64(vec![1.0, 2.0, 4.0, 1.0, 2.0, 5.0])),
            (
                "firm",
                OwnedColumn::from_strings(&["f1", "f1", "f2", "f2", "f3", "f3"]),
            ),
            (
                "year",
                OwnedColumn::from_strings(&["t1", "t2", "t1", "t2", "t1", "t2"]),
            ),
        ])
        .expect("build panel table");

        let dm = Formula::parse("y ~ x | firm + year")
            .expect("parse fe formula")
            .materialize(&table.as_view(), MissingPolicy::Raise)
            .expect("materialize fe");
        assert_eq!(dm.fe_groups.len(), 2);

        let fe_refs: Vec<&[usize]> = dm.fe_groups.iter().map(|(_, c)| c.as_slice()).collect();
        let y_vec: Vec<f64> = dm.y.as_ref().expect("y").iter().copied().collect();
        let x_vec: Vec<f64> = (0..dm.nrows()).map(|i| dm.x[(i, 0)]).collect();
        let hdfe = HdfeSpec::new(&fe_refs)
            .expect("hdfe spec")
            .demean_columns(&[&y_vec, &x_vec])
            .expect("hdfe demean");
        assert_eq!(hdfe.info.absorbed_dof, 4);

        let dy = &hdfe.demeaned[0];
        let dx = &hdfe.demeaned[1];
        let slope = linalg::dot(dx, dy).expect("dot") / linalg::dot(dx, dx).expect("dot");
        assert!((slope - 2.5).abs() < 1e-10);

        // Quantile regression LP & ElasticNet CD through umbrella
        let x_mat =
            linalg::mat_from_row_major(&[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0], 5, 2)
                .expect("x_mat");
        let y_q = [1.0, 3.0, 5.0, 7.0, 9.0];
        let qr_res = optim::solve_quantile_lp(x_mat.as_ref(), &y_q, 0.5, &IpmConfig::default())
            .expect("quantile lp");
        assert!(qr_res.converged);
        assert!((qr_res.coef[0] - 1.0).abs() < 1e-6);
        assert!((qr_res.coef[1] - 2.0).abs() < 1e-6);

        let en_x = linalg::mat_from_row_major(&[0.0, 1.0, 2.0, 3.0, 4.0], 5, 1).expect("en_x");
        let en_res = optim::solve_elastic_net_cd(
            en_x.as_ref(),
            &y_q,
            None,
            0.0,
            &CoordinateDescentConfig::default(),
        )
        .expect("elastic net");
        assert!(en_res.converged);
        assert!((en_res.intercept - 1.0).abs() < 1e-6);
        assert!((en_res.coef[0] - 2.0).abs() < 1e-6);
    }

    #[cfg(feature = "stats")]
    #[test]
    fn end_to_end_stats_umbrella_tests_experiments_and_conformal() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(2026);
        let n = 80usize;
        let x: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let y: Vec<f64> = (0..n).map(|_| 0.8 + rng.standard_normal()).collect();

        let desc = describe(&x).expect("describe");
        assert_eq!(desc.count, n);

        let sw = shapiro_wilk(&x).expect("shapiro_wilk");
        assert!(sw.statistic > 0.9 && sw.p_value > 0.01);

        let tt = t_test_ind(&x, &y, false, Alternative::TwoSided).expect("t_test_ind");
        assert!(tt.p_value < 0.01);

        let mw = mann_whitney_u(&x, &y, Alternative::TwoSided, true).expect("mann_whitney_u");
        assert!(mw.p_value < 0.01);

        let adj = adjust_pvalues(
            &[0.001, 0.02, 0.04, 0.5],
            0.05,
            MultipleTestingMethod::BenjaminiHochberg,
        )
        .expect("adjust_pvalues");
        assert_eq!(adj.rejected, vec![true, true, false, false]);

        let x_ctrl: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
        let y_ctrl: Vec<f64> = x_ctrl
            .iter()
            .map(|&xi| 2.0 * xi + 0.3 * rng.standard_normal())
            .collect();
        let x_trt: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
        let y_trt: Vec<f64> = x_trt
            .iter()
            .map(|&xi| 0.5 + 2.0 * xi + 0.3 * rng.standard_normal())
            .collect();
        let cuped = cuped_ab_test(&y_ctrl, &x_ctrl, &y_trt, &x_trt, 0.05).expect("cuped_ab_test");
        assert!(cuped.variance_reduction_pct > 80.0);
        assert!((cuped.ate - 0.5).abs() < 0.25);

        let sc = split_conformal_regression(
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            &[1.1, 1.9, 3.2, 3.8, 5.1],
            &[2.5, 4.5],
            0.2,
        )
        .expect("split_conformal");
        assert_eq!(sc.len(), 2);
        assert!(sc.mean_width() > 0.0);
    }

    #[cfg(all(feature = "reg", feature = "linalg", feature = "optim"))]
    #[test]
    fn end_to_end_reg_umbrella_ols_glm_quantreg_lmm_and_elastic_net() {
        use crate::prelude::*;

        // 1. Formula OLS + HC3 vcov
        let mut rng = SoRng::seed(12345);
        let n = 60usize;
        let x1: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1 - 3.0).collect();
        let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let y: Vec<f64> = x1
            .iter()
            .zip(x2.iter())
            .map(|(&a, &b)| 1.5 + 2.0 * a - 0.7 * b + 0.2 * rng.standard_normal())
            .collect();
        let tbl = Table::from_columns([
            ("y", OwnedColumn::F64(y.clone())),
            ("x1", OwnedColumn::F64(x1.clone())),
            ("x2", OwnedColumn::F64(x2.clone())),
        ])
        .expect("table");

        let ols = OlsModel::fit_formula("y ~ x1 + x2", &tbl.as_view(), MissingPolicy::Raise)
            .expect("ols formula");
        assert!((ols.coefficients[0] - 1.5).abs() < 0.2);
        assert!((ols.coefficients[1] - 2.0).abs() < 0.1);
        assert!((ols.coefficients[2] + 0.7).abs() < 0.1);
        assert!(!ols.summary().to_markdown().is_empty());

        let x_mat = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => x1[i],
            _ => x2[i],
        });
        let ols_hc3 = ols
            .with_vcov(
                x_mat.as_ref(),
                &VcovRequest::new(VcovKind::HC3, ols.df_resid),
            )
            .expect("hc3");
        assert!(ols_hc3.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));

        // 2. Poisson GLM + AME
        let y_pois: Vec<f64> = x1
            .iter()
            .map(|&a| (0.5 + 0.3 * a).exp().round().max(0.0))
            .collect();
        let glm = GlmModel::fit(
            x_mat.as_ref(),
            &y_pois,
            &GlmConfig::new(GlmFamily::Poisson),
            None,
        )
        .expect("glm poisson");
        assert!(glm.converged);
        let ame = glm.average_marginal_effects(x_mat.as_ref()).expect("ame");
        assert_eq!(ame.effects.len(), 3);

        // 3. Quantile regression
        let qr = QuantRegModel::fit(x_mat.as_ref(), &y, 0.5, &QuantRegConfig::default(), None)
            .expect("quantreg");
        assert!(qr.converged);
        assert!((qr.coefficients[1] - 2.0).abs() < 0.2);

        // 4. Random-intercept LMM (REML)
        let n_groups = 12usize;
        let groups: Vec<usize> = (0..n).map(|i| i % n_groups).collect();
        let z_mat = Mat::from_fn(n, 1, |_, _| 1.0);
        let lmm = LmmModel::fit(
            x_mat.as_ref(),
            &y,
            z_mat.as_ref(),
            &groups,
            &LmmConfig::default(),
            None,
        )
        .expect("lmm");
        assert!(lmm.converged);
        assert_eq!(lmm.n_groups, n_groups);

        // 5. ElasticNet CV
        let x_feat = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
        let en = ElasticNetModel::fit_cv(
            x_feat.as_ref(),
            &y,
            None,
            5,
            42,
            &CoordinateDescentConfig::default(),
        )
        .expect("en cv");
        assert!(en.lambda_min >= 0.0);
    }

    #[cfg(all(feature = "panel", feature = "linalg"))]
    #[test]
    fn end_to_end_panel_umbrella_fe_iv_did_and_rdd() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(31415);
        let n_entities = 20usize;
        let n_periods = 6usize;
        let n = n_entities * n_periods;
        let mut entity = Vec::with_capacity(n);
        let mut time = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n_entities {
            let alpha_i = (i as f64) * 0.4;
            for t in 0..n_periods {
                let gamma_t = (t as f64) * 0.25;
                let zi = rng.standard_normal();
                let u = 0.2 * rng.standard_normal();
                let xi = 0.8 * zi + 0.3 * u + 0.4 * rng.standard_normal();
                let yi = alpha_i + gamma_t + 2.5 * xi + u;
                entity.push(i);
                time.push(t);
                x.push(xi);
                z.push(zi);
                y.push(yi);
            }
        }

        // 1. Two-way FE OLS with entity-clustered SEs
        let x_mat = Mat::from_fn(n, 1, |i, _| x[i]);
        let fe_cfg = FeOlsConfig {
            vcov: PanelVcovSpec::OneWayCluster {
                clusters: entity.clone(),
                small_sample_correction: true,
            },
            ..FeOlsConfig::default()
        };
        let fe_fit =
            FeOlsModel::fit(&y, x_mat.as_ref(), &[&entity, &time], &fe_cfg).expect("fe fit");
        assert!((fe_fit.coefficients[0] - 2.5).abs() < 0.25);
        assert!(!fe_fit.summary().to_markdown().is_empty());

        // 2. Two-way FE 2SLS IV
        let z_mat = Mat::from_fn(n, 1, |i, _| z[i]);
        let iv_cfg = IvConfig {
            estimator: IvEstimator::TwoSls,
            fe_groups: Some(vec![entity.clone(), time.clone()]),
            ..IvConfig::default()
        };
        let iv_fit =
            IvModel::fit(&y, None, x_mat.as_ref(), z_mat.as_ref(), &iv_cfg).expect("iv fit");
        assert!((iv_fit.coefficients[0] - 2.5).abs() < 0.25);
        assert!(iv_fit.diagnostics.first_stage_f[0] > 20.0);

        // 3. Sharp RDD
        let n_rdd = 240usize;
        let r_var: Vec<f64> = (0..n_rdd)
            .map(|i| -1.0 + 2.0 * (i as f64 + 0.5) / (n_rdd as f64))
            .collect();
        let y_rdd: Vec<f64> = r_var
            .iter()
            .map(|&r| {
                1.0 + 0.8 * r + if r >= 0.0 { 2.0 } else { 0.0 } + 0.1 * rng.standard_normal()
            })
            .collect();
        let rdd = RddModel::fit(&y_rdd, &r_var, None, 0.0, &RddConfig::default()).expect("rdd");
        assert!((rdd.tau_conventional - 2.0).abs() < 0.25);
        assert!(rdd.se_robust > 0.0);
    }

    #[cfg(all(feature = "tsa", feature = "linalg"))]
    #[test]
    fn end_to_end_tsa_umbrella_arima_var_garch_and_decomp() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(27182);
        let t_len = 240usize;
        let mut ar1 = vec![0.0_f64; t_len];
        for t in 1..t_len {
            ar1[t] = 0.65 * ar1[t - 1] + 0.5 * rng.standard_normal();
        }

        // 1. ACF, ADF & HP filter
        let ac = acf(&ar1, 5, false).expect("acf");
        assert!((ac.values[0] - 1.0).abs() < 1e-12);
        let adf = adf_test(&ar1, AdfTrend::Const, LagSelection::Fixed(1)).expect("adf");
        assert!(adf.statistic < -2.5);
        let hp = hp_filter(&ar1, 1600.0).expect("hp");
        assert_eq!(hp.trend.len(), t_len);

        // 2. ARIMA(1,0,0) Kalman MLE + forecast
        let arima = ArimaModel::fit(
            &ar1,
            ArimaOrder::new(1, 0, 0),
            SeasonalOrder::none(),
            None,
            &ArimaConfig::default(),
        )
        .expect("arima");
        assert!((arima.ar_coefs[0] - 0.65).abs() < 0.2);
        let fc = arima.forecast(5, None, 0.05).expect("arima forecast");
        assert_eq!(fc.mean.len(), 5);

        // 3. Bivariate VAR(1) + OIRF
        let mut y_var = Mat::<f64>::zeros(t_len, 2);
        for t in 1..t_len {
            y_var[(t, 0)] = 0.5 * y_var[(t - 1, 0)] + 0.3 * rng.standard_normal();
            y_var[(t, 1)] =
                0.35 * y_var[(t - 1, 0)] + 0.4 * y_var[(t - 1, 1)] + 0.3 * rng.standard_normal();
        }
        let vfit = VarModel::fit(y_var.as_ref(), 1, VarTrend::Const).expect("var");
        assert!(vfit.is_stable);
        let oirf = vfit.oirf(4, None).expect("oirf");
        assert_eq!(oirf.responses.len(), 5);

        // 4. GARCH(1,1)-Normal + analytic forecast
        let mut h = 0.05_f64;
        let mut ret = Vec::with_capacity(400);
        for _ in 0..400 {
            let eps = h.sqrt() * rng.standard_normal();
            ret.push(eps);
            h = 0.02 + 0.10 * eps * eps + 0.80 * h;
        }
        let gfit = GarchModel::fit(&ret, &GarchConfig::default()).expect("garch");
        assert!(gfit.log_likelihood.is_finite());
        let gfc = gfit
            .forecast(5, VolForecastMethod::Analytic)
            .expect("garch fc");
        assert_eq!(gfc.variance.len(), 5);
    }

    #[cfg(all(feature = "learners", feature = "linalg"))]
    #[test]
    fn end_to_end_learners_umbrella_gbdt_and_grf_causal_forest() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(4041);

        // 1. HistGbdtRegressor on a nonlinear regression surface
        let n_tr = 240usize;
        let n_te = 60usize;
        let p = 3usize;
        let x_tr = Mat::from_fn(n_tr, p, |_, _| rng.uniform(-2.0, 2.0).expect("uniform"));
        let x_te = Mat::from_fn(n_te, p, |_, _| rng.uniform(-2.0, 2.0).expect("uniform"));
        let signal = |x: &Mat<f64>, i: usize| 2.0 * x[(i, 0)].sin() + 1.2 * x[(i, 1)];
        let y_tr: Vec<f64> = (0..n_tr)
            .map(|i| signal(&x_tr, i) + 0.2 * rng.standard_normal())
            .collect();
        let y_te: Vec<f64> = (0..n_te).map(|i| signal(&x_te, i)).collect();

        let gbdt_cfg = GbdtConfig {
            loss: GbdtLoss::Squared,
            n_estimators: 60,
            learning_rate: 0.1,
            max_depth: 4,
            max_leaves: 15,
            min_child_samples: 8,
            seed: 11,
            ..GbdtConfig::default()
        };
        let gbdt = HistGbdtRegressor::fit(x_tr.as_ref(), &y_tr, None, &gbdt_cfg).expect("gbdt");
        let preds = gbdt.predict(x_te.as_ref()).expect("gbdt predict");
        assert_eq!(preds.len(), n_te);
        let y_mean = y_te.iter().sum::<f64>() / (n_te as f64);
        let sst: f64 = y_te.iter().map(|&v| (v - y_mean).powi(2)).sum();
        let sse: f64 = y_te
            .iter()
            .zip(preds.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum();
        assert!(1.0 - sse / sst > 0.80);
        let imp = gbdt.feature_importances();
        assert!((imp.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(imp[0] + imp[1] > 0.80);

        // 2. Auto-orthogonalized GrfCausalForest on a confounded heterogeneous CATE DGP
        let n_cf = 360usize;
        let x_cf = Mat::from_fn(n_cf, p, |_, _| rng.uniform(-1.0, 1.0).expect("uniform"));
        let mut y_cf = Vec::with_capacity(n_cf);
        let mut w_cf = Vec::with_capacity(n_cf);
        for i in 0..n_cf {
            let x0 = x_cf[(i, 0)];
            let x1 = x_cf[(i, 1)];
            let m0 = 1.2 * x1;
            let e = 1.0 / (1.0 + (-(0.5 * x0 - 0.3 * x1)).exp());
            let w = if rng.next_f64() < e { 1.0 } else { 0.0 };
            let tau = if x0 > 0.0 { 2.5 } else { 0.5 };
            y_cf.push(m0 + tau * (w - e) + 0.3 * rng.standard_normal());
            w_cf.push(w);
        }

        let grf_cfg = GrfConfig {
            n_trees: 80,
            sample_fraction: 0.5,
            honesty: true,
            honesty_fraction: 0.5,
            min_node_size: 6,
            max_depth: 6,
            mtry: Some(p),
            alpha_imbalance: 0.05,
            num_groups: 20,
            seed: 42,
        };
        let cf = GrfCausalForest::fit(x_cf.as_ref(), &y_cf, &w_cf, &grf_cfg).expect("grf causal");
        assert!(cf.y_hat().is_some() && cf.w_hat().is_some());
        assert!((cf.global_ate() - 1.5).abs() < 0.5);

        let x_q = Mat::from_fn(20, p, |i, j| match j {
            0 => {
                if i < 10 {
                    -0.6
                } else {
                    0.6
                }
            }
            1 => -0.45 + 0.1 * ((i % 10) as f64),
            _ => 0.0,
        });
        let pred = cf.predict_with_se(x_q.as_ref(), 0.05).expect("grf pred");
        assert_eq!(pred.estimates.len(), 20);
        assert!(pred.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
        let mean_low = pred.estimates[..10].iter().sum::<f64>() / 10.0;
        let mean_high = pred.estimates[10..].iter().sum::<f64>() / 10.0;
        assert!(mean_high > mean_low + 1.0);
    }

    #[cfg(all(feature = "causal", feature = "learners", feature = "linalg"))]
    #[test]
    fn end_to_end_causal_umbrella_scm_and_dml_plr() {
        use crate::prelude::*;

        // 1. CausalGraph backdoor adjustment, Shpitser-Pearl general ID, and non-identifiable hedge
        let g_bd = CausalGraph::from_dot("digraph { Z -> X; Z -> Y; X -> Y; }").expect("dot");
        assert_eq!(
            g_bd.find_backdoor_sets("X", "Y").expect("backdoor"),
            vec![vec!["Z"]]
        );
        assert!(matches!(
            g_bd.identify_causal_effect("X", "Y").expect("id bd"),
            IdentificationResult::Identifiable {
                method: IdentificationMethod::Backdoor,
                ..
            }
        ));

        let g_napkin = CausalGraph::from_edges(
            &[("W", "Z"), ("Z", "X"), ("X", "Y")],
            &[("W", "X"), ("W", "Y")],
        )
        .expect("napkin");
        assert!(matches!(
            g_napkin
                .identify_causal_effect("X", "Y")
                .expect("id napkin"),
            IdentificationResult::Identifiable {
                method: IdentificationMethod::GeneralId,
                ..
            }
        ));

        let g_bow = CausalGraph::from_edges(&[("X", "Y")], &[("X", "Y")]).expect("bow");
        assert!(matches!(
            g_bow.identify_causal_effect("X", "Y").expect("id bow"),
            IdentificationResult::NonIdentifiable { .. }
        ));

        // 2. Double/Debiased ML Partially Linear Regression (DmlPlr)
        let mut rng = SoRng::seed(301);
        let n = 240usize;
        let p = 3usize;
        let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let di = 0.7 * x[(i, 0)] - 0.5 * x[(i, 1)] + rng.standard_normal();
            let yi = 2.0 * di + 1.2 * x[(i, 0)] + 0.8 * x[(i, 2)] + 0.5 * rng.standard_normal();
            d.push(di);
            y.push(yi);
        }

        let ridge = RidgeLearner {
            lambda: Some(0.05),
            ..RidgeLearner::default()
        };
        let cfg = DmlConfig {
            n_folds: 4,
            n_rep: 2,
            seed: 77,
            ..DmlConfig::default()
        };
        let plr = DmlPlr::fit_single(
            &y,
            &d,
            x.as_ref(),
            &ridge,
            &ridge,
            PlrScore::PartiallingOut,
            &cfg,
        )
        .expect("dml plr");
        assert!((plr.estimate() - 2.0).abs() < 0.25);
        assert!(plr.se().is_finite() && plr.se() > 0.0);
        assert_eq!(plr.all_rep_coefs.len(), 2);
        assert!(plr.conf_int[0].contains(plr.estimate()));
        assert!(plr.p_value[0] < 1e-10);
    }

    #[cfg(all(feature = "survival", feature = "linalg"))]
    #[test]
    fn end_to_end_survival_umbrella_kaplan_meier_and_cox_ph() {
        use crate::prelude::*;

        // 1. Kaplan-Meier product-limit survival, median survival, and RMST
        let durations = [2.0, 4.0, 4.0, 6.0, 7.0, 10.0, 12.0, 15.0];
        let events = [true, true, false, true, false, true, true, false];
        let km = KaplanMeier::fit(&durations, &events, None, 0.05).expect("km fit");
        assert!((km.survival_at(4.0) - 0.75).abs() < 1e-12);
        assert!((km.survival_at(10.0) - 0.4).abs() < 1e-12);
        assert_eq!(km.median_survival().estimate, Some(10.0));
        let rmst = km.rmst(10.0).expect("rmst");
        assert!((rmst.rmst - 7.65).abs() < 1e-12);

        // 2. Cox Proportional Hazards with Efron ties (disambiguated prelude SurvTieMethod)
        let mut rng = SoRng::seed(202605);
        let n = 250usize;
        let x = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
        let mut cox_dur = Vec::with_capacity(n);
        let mut cox_ev = Vec::with_capacity(n);
        for i in 0..n {
            let rate = (0.8 * x[(i, 0)] - 0.6 * x[(i, 1)]).exp();
            let t_ev = rng.standard_exponential() / rate;
            let t_cen = rng.standard_exponential() / 0.25;
            if t_ev <= t_cen {
                cox_dur.push(t_ev);
                cox_ev.push(true);
            } else {
                cox_dur.push(t_cen);
                cox_ev.push(false);
            }
        }

        let cfg = CoxConfig::default().with_tie_method(SurvTieMethod::Efron);
        let cox = CoxPhModel::fit(x.as_ref(), &cox_dur, &cox_ev, &cfg).expect("cox fit");
        assert!(cox.converged);
        assert!((cox.coefficients[0] - 0.8).abs() < 0.35);
        assert!((cox.coefficients[1] + 0.6).abs() < 0.35);
        assert!(cox.concordance > 0.65);
        assert!(cox.lr_test.p_value < 1e-4);
        assert!(!cox.summary().to_markdown().is_empty());
    }

    #[cfg(all(feature = "multivar", feature = "linalg", feature = "dist"))]
    #[test]
    fn end_to_end_multivar_umbrella_pca_sem_and_gev() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(2027);

        // 1. Exact SVD PCA with full reconstruction invariance
        let n_pca = 120usize;
        let p_pca = 4usize;
        let mut x_pca = Mat::<f64>::zeros(n_pca, p_pca);
        for i in 0..n_pca {
            let z1 = rng.standard_normal();
            let z2 = rng.standard_normal();
            x_pca[(i, 0)] = 2.0 * z1 + 0.2 * rng.standard_normal();
            x_pca[(i, 1)] = 1.8 * z1 + 0.2 * rng.standard_normal();
            x_pca[(i, 2)] = 1.9 * z2 + 0.2 * rng.standard_normal();
            x_pca[(i, 3)] = 1.7 * z2 + 0.2 * rng.standard_normal();
        }
        let pca = Pca::fit(x_pca.as_ref(), p_pca, false).expect("pca fit");
        let ratio_sum: f64 = pca.explained_variance_ratio.iter().sum();
        assert!((ratio_sum - 1.0).abs() < 1e-12);
        assert!(pca.explained_variance_ratio[0] + pca.explained_variance_ratio[1] > 0.95);
        let recon = pca.inverse_transform(pca.scores.as_ref()).expect("pca inv");
        let mut max_err = 0.0_f64;
        for j in 0..p_pca {
            for i in 0..n_pca {
                max_err = max_err.max((recon[(i, j)] - x_pca[(i, j)]).abs());
            }
        }
        assert!(max_err < 1e-11);

        // 2. Two-factor CFA via lavaan-style SemModel
        let n_sem = 400usize;
        let mut data_cfa = Mat::<f64>::zeros(n_sem, 6);
        for i in 0..n_sem {
            let f1 = rng.standard_normal();
            let f2 = 0.4 * f1 + (1.0 - 0.16_f64).sqrt() * rng.standard_normal();
            data_cfa[(i, 0)] = f1 + 0.6 * rng.standard_normal();
            data_cfa[(i, 1)] = 0.8 * f1 + 0.6 * rng.standard_normal();
            data_cfa[(i, 2)] = 0.9 * f1 + 0.6 * rng.standard_normal();
            data_cfa[(i, 3)] = f2 + 0.6 * rng.standard_normal();
            data_cfa[(i, 4)] = 0.75 * f2 + 0.6 * rng.standard_normal();
            data_cfa[(i, 5)] = 1.1 * f2 + 0.6 * rng.standard_normal();
        }
        let spec = SemModelSpec::parse("f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6").expect("sem spec");
        let cols = ["x1", "x2", "x3", "x4", "x5", "x6"];
        let sem =
            SemModel::fit(&spec, data_cfa.as_ref(), &cols, &SemConfig::default()).expect("sem fit");
        assert!(sem.converged);
        assert_eq!(sem.fit_indices.df, 8);
        assert!(sem.fit_indices.cfi > 0.95);
        assert!(sem.fit_indices.rmsea < 0.08);
        assert!(sem.fit_indices.srmr < 0.06);

        // 3. Block Maxima GEV MLE + 50-year return level
        let gev_dist = dist::GeneralizedExtremeValue::new(10.0, 2.0, 0.2).expect("gev dist");
        let maxima = gev_dist.sample_vec(&mut rng, 400);
        let gev = GevFit::fit(&maxima, EvtMethod::Mle).expect("gev mle");
        assert!(gev.converged);
        assert!((gev.loc - 10.0).abs() < 0.5);
        assert!((gev.scale - 2.0).abs() < 0.5);
        assert!((gev.shape - 0.2).abs() < 0.2);
        let rl = gev.return_level(50.0, 0.05).expect("gev rl");
        assert!(rl.ci_lower < rl.level && rl.level < rl.ci_upper);
    }

    #[cfg(feature = "bayes")]
    #[test]
    fn end_to_end_bayes_umbrella_ppl_nuts_summary_and_psis_loo() {
        use crate::prelude::*;

        // Conjugate Normal-Normal model: mu ~ N(2.0, 1.5^2), y_i ~ N(mu, 1.2^2)
        let mu0 = 2.0_f64;
        let tau0 = 1.5_f64;
        let sigma = 1.2_f64;
        let mut rng = SoRng::seed(101);
        let n = 25usize;
        let y: Vec<f64> = (0..n)
            .map(|_| 4.5 + sigma * rng.standard_normal())
            .collect();

        let y_bar = y.iter().sum::<f64>() / (n as f64);
        let prec_post = 1.0 / (tau0 * tau0) + (n as f64) / (sigma * sigma);
        let var_post = 1.0 / prec_post;
        let sd_post = var_post.sqrt();
        let mean_post = var_post * (mu0 / (tau0 * tau0) + (n as f64) * y_bar / (sigma * sigma));

        let mut mb = ModelBuilder::new();
        let mu = mb.normal("mu", mu0, tau0).expect("normal prior");
        mb.observe_normal("y", mu, sigma, &y)
            .expect("observe normal");
        let model = mb.compile().expect("compile model");

        let idata = sample_nuts(
            &model,
            &NutsConfig {
                n_chains: 4,
                n_warmup: 200,
                n_draws: 250,
                seed: 2,
                ..NutsConfig::default()
            },
        )
        .expect("sample nuts");
        assert_eq!(idata.total_divergences(), 0);

        let summary = summarize(&idata, 0.94).expect("summarize");
        let mu_row = summary.get("mu").expect("mu summary");
        assert!(mu_row.r_hat < 1.03);
        assert!(mu_row.ess_bulk > 150.0);
        assert!((mu_row.mean - mean_post).abs() < 0.08);
        assert!((mu_row.sd - sd_post).abs() < 0.06);
        assert!(mu_row.hdi_low < mu_row.mean && mu_row.mean < mu_row.hdi_high);

        let log_lik = idata.log_likelihood.as_ref().expect("pointwise log_lik");
        let loo = psis_loo(log_lik).expect("psis_loo");
        assert!(loo.elpd_loo.is_finite());
        assert!((loo.looic + 2.0 * loo.elpd_loo).abs() < 1e-12);
        assert_eq!(loo.pareto_k.len(), n);
        assert_eq!(loo.n_bad + loo.n_very_bad, 0);
    }

    #[cfg(all(
        feature = "special",
        feature = "linalg",
        feature = "optim",
        feature = "stats",
        feature = "reg",
        feature = "multivar"
    ))]
    #[test]
    fn prelude_070_linearspan_and_pure_primitives_smoke() {
        use crate::prelude::*;

        // so-special
        assert!((norm_pdf(0.0) - (2.0 * std::f64::consts::PI).sqrt().recip()).abs() < 1e-15);
        assert!((student_t_cdf(0.0, 5.0) - 0.5).abs() < 1e-15);

        // so-linalg mutable views, workspaces, and equilibrated solvers
        let mut a = Mat::<f64>::identity(2, 2);
        let a_mut: MatMut<'_, f64> = a.as_mut();
        assert_eq!(a_mut.nrows(), 2);
        let mut c = Col::<f64>::zeros(2);
        let c_mut: ColMut<'_, f64> = c.as_mut();
        assert_eq!(c_mut.len(), 2);
        let _ws = ProductWorkspace::default();
        let _eq_lu = EquilibratedLu::factor(a.as_ref()).expect("eq lu");
        let _eq_ch = EquilibratedCholesky::factor_strict(a.as_ref(), "smoke").expect("eq chol");

        // so-optim
        let mut acc = GramAccumulator::zeros(2).expect("gram acc");
        acc.add_row(&[1.0, 2.0], 3.0).expect("add row 1");
        acc.add_row(&[2.0, 1.0], 4.0).expect("add row 2");
        acc.add_row(&[3.0, 4.0], 7.0).expect("add row 3");
        let centered: CenteredGramStats = acc.center().expect("center");
        let gram = centered.as_stats();
        let _lmax =
            compute_gram_lambda_max(&gram, &CoordinateDescentConfig::default()).expect("lmax");
        let grid = log_lambda_grid(1e-2, 1.0, 3).expect("grid");
        assert_eq!(grid.len(), 3);
        let proj = project_box_simplex(&[0.6, 0.4], &[0.0, 0.0], &[1.0, 1.0], 1.0).expect("proj");
        let mut proj_ip = [0.6, 0.4];
        project_box_simplex_in_place(&mut proj_ip, &[0.0, 0.0], &[1.0, 1.0], 1.0).expect("proj ip");
        assert!((proj[0] - proj_ip[0]).abs() < 1e-14);
        let _ =
            solve_non_negative_gram_ridge_active_set(gram.xtx, gram.xty, gram.n, 1.0, None, 1e-10)
                .expect("nn ridge");

        let x = Mat::from_fn(4, 2, |i, j| if j == 0 { i as f64 } else { (i * i) as f64 });
        let std_cols: StandardizedColumns =
            standardize_columns(x.as_ref(), None, true).expect("std cols");
        let mut coef = vec![1.0, 2.0];
        let mut intercept = 0.5;
        unscale_elastic_net(
            &mut coef,
            &mut intercept,
            &std_cols.means,
            &std_cols.stds,
            true,
        )
        .expect("unscale");

        // so-stats
        let xs = [1.0, 2.0, 3.0, 4.0];
        let ys = [2.0, 4.0, 6.0, 8.0];
        assert!(covariance(&xs, &ys, 1).expect("cov") > 0.0);
        let fit1d: Ols1dResult = ols_1d(&xs, &ys).expect("ols1d");
        assert!((fit1d.slope - 2.0).abs() < 1e-13);
        let _wfit1d = wls_1d(&xs, &ys, &[1.0; 4]).expect("wls1d");
        assert!(mean_abs_dev(&xs).expect("mad") > 0.0);
        let mut order = [0usize; 4];
        let mut ranks = [0.0; 4];
        rank_data_into(&xs, TieMethod::Average, true, &mut order, &mut ranks)
            .expect("rank_data_into");
        let _wb = winsorize_bounds(&xs, 0.1, 0.1, QuantileMethod::R7).expect("winsorize");
        assert_eq!(zscore(&xs, 1).expect("zscore").len(), 4);
        assert_eq!(
            weighted_zscore(&xs, &[1.0; 4], false)
                .expect("wzscore")
                .len(),
            4
        );
        assert_eq!(
            rank_gauss(&xs, TieMethod::Average)
                .expect("rank_gauss")
                .len(),
            4
        );
        let mut wf = WelfordAccumulator::new();
        for &v in &xs {
            wf.update(v).expect("welford");
        }
        assert_eq!(wf.count(), 4);
        assert!(statistical_power(0.5, 0.2, 0.05).expect("power") > 0.5);

        // so-reg
        let lams = default_ridge_lambdas(10.0, 4).expect("default lambdas");
        assert_eq!(
            solve_ridge_gram_path(&gram, &lams, false)
                .expect("ridge path")
                .len(),
            4
        );
        let vcov = compute_linear_sandwich_vcov(
            x.as_ref(),
            &[0.1, -0.2, 0.15, -0.05],
            None,
            VcovKind::HC1,
            None,
            true,
        )
        .expect("sandwich");
        assert_eq!(vcov.shape(), (2, 2));

        // so-multivar
        let _lw1 = ledoit_wolf_cov_with_ddof(x.as_ref(), 1).expect("lw ddof");
        let _lw_lr = ledoit_wolf_cov_low_rank_with_ddof(x.as_ref(), 1).expect("lw lr ddof");
        let _lw_pw =
            ledoit_wolf_cov_pairwise_nan_with_options(x.as_ref(), 2, 1, LowOverlapPolicy::Error)
                .expect("lw pw");
        let _sc_lr = sample_cov_low_rank(x.as_ref(), 1).expect("sample cov lr");
    }

    #[cfg(all(feature = "formula", feature = "reg", feature = "panel"))]
    #[test]
    fn end_to_end_tabular_fit_and_etable_across_ols_glm_fe_and_iv() {
        use crate::prelude::*;

        let mut rng = SoRng::seed(20261227);
        let n_firms = 12usize;
        let n_years = 5usize;
        let n = n_firms * n_years;

        let mut firm = Vec::with_capacity(n);
        let mut year = Vec::with_capacity(n);
        let mut x1 = Vec::with_capacity(n);
        let mut x2 = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        let mut endog = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut y_bin = Vec::with_capacity(n);

        for f in 0..n_firms {
            let alpha_f = (f as f64) * 0.35;
            for t in 0..n_years {
                let gamma_t = (t as f64) * 0.20;
                let v1 = rng.standard_normal();
                let v2 = rng.standard_normal();
                let vz = rng.standard_normal();
                let u = 0.25 * rng.standard_normal();
                let vend = 0.85 * vz + 0.35 * u + 0.30 * rng.standard_normal();
                let yi = 1.5 + alpha_f + gamma_t + 2.0 * v1 - 0.8 * v2 + 1.2 * vend + u;
                let logit_p = 1.0 / (1.0 + (-(-0.2 + 0.9 * v1 - 0.5 * v2)).exp());
                let yb = if rng.next_f64() < logit_p { 1.0 } else { 0.0 };
                firm.push(format!("f{f}"));
                year.push(format!("y{t}"));
                x1.push(v1);
                x2.push(v2);
                z.push(vz);
                endog.push(vend);
                y.push(yi);
                y_bin.push(yb);
            }
        }

        let firm_refs: Vec<&str> = firm.iter().map(String::as_str).collect();
        let year_refs: Vec<&str> = year.iter().map(String::as_str).collect();
        let table = Table::from_columns([
            ("y", OwnedColumn::F64(y)),
            ("y_bin", OwnedColumn::F64(y_bin)),
            ("x1", OwnedColumn::F64(x1)),
            ("x2", OwnedColumn::F64(x2)),
            ("endog", OwnedColumn::F64(endog)),
            ("z", OwnedColumn::F64(z)),
            ("firm", OwnedColumn::from_strings(&firm_refs)),
            ("year", OwnedColumn::from_strings(&year_refs)),
        ])
        .expect("build panel table");
        let view = table.as_view();

        let ols = OlsModel::fit_formula("y ~ x1 + x2", &view, MissingPolicy::Raise).expect("ols");
        let glm = GlmModel::fit_formula(
            "y_bin ~ x1 + x2",
            &view,
            MissingPolicy::Raise,
            &GlmConfig::new(GlmFamily::Binomial),
        )
        .expect("glm");
        let fe =
            FeOlsModel::fit_formula("y ~ x1 + x2 | firm + year", &view, &FeOlsConfig::default())
                .expect("fe_ols");
        assert!(matches!(
            fe.with_vcov(&PanelVcovSpec::HC3),
            Err(SoError::UnsupportedOperation(_))
        ));
        let fe_hc1 = fe.with_vcov(&PanelVcovSpec::HC1).expect("fe with_vcov HC1");
        assert_eq!(fe_hc1.vcov_kind, VcovKind::HC1);
        assert_ne!(fe_hc1.std_errors, fe.std_errors);

        let iv = IvModel::fit_formula(
            "y ~ x1 | firm + year | (endog ~ z)",
            &view,
            &IvConfig::default(),
        )
        .expect("iv");

        // Verify TabularFit metadata directly across all 4 domain fits.
        assert_eq!(ols.model_label(), "OLS");
        assert_eq!(ols.outcome_name().as_deref(), Some("y"));
        assert_eq!(glm.model_label(), "Logit");
        assert_eq!(glm.outcome_name().as_deref(), Some("y_bin"));
        assert!(
            glm.extra_gof_metrics()
                .iter()
                .any(|(k, _)| k == "Pseudo R2")
        );
        assert_eq!(fe_hc1.model_label(), "FE-OLS");
        assert_eq!(
            fe_hc1.absorbed_fixed_effects(),
            vec![("firm".to_owned(), n_firms), ("year".to_owned(), n_years),]
        );
        assert!(
            fe_hc1
                .extra_gof_metrics()
                .iter()
                .any(|(k, _)| k == "Within R2")
        );
        assert_eq!(iv.model_label(), "2SLS");
        assert!(
            iv.extra_gof_metrics()
                .iter()
                .any(|(k, _)| k == "First-Stage F")
        );

        let tbl = etable(&[&ols, &glm, &fe_hc1, &iv])
            .expect("etable")
            .with_title("Cross-Domain Model Comparison")
            .with_stars(StarPreset::Econometrics)
            .with_uncertainty(UncertaintyDisplay::StdError)
            .with_intercept_position(InterceptPosition::First)
            .with_fe_display(FixedEffectsDisplay::Count)
            .with_digits(3)
            .expect("digits");

        assert_eq!(
            tbl.aligned_param_names(),
            vec![
                "(Intercept)".to_owned(),
                "x1".to_owned(),
                "x2".to_owned(),
                "endog".to_owned(),
            ]
        );

        let console = tbl.render(TableFormat::Console);
        assert!(console.contains("Cross-Domain Model Comparison"));
        assert!(console.contains("FE: firm"));
        assert!(console.contains("Yes (12)"));
        assert!(console.contains("Within R2"));
        assert!(console.contains("Pseudo R2"));
        assert!(console.contains("First-Stage F"));
        assert!(console.contains("HC1"));

        assert!(tbl.render(TableFormat::Markdown).contains("| FE: firm |"));
        assert!(tbl.render(TableFormat::Latex).contains("\\toprule"));
        assert!(tbl.render(TableFormat::Html).contains("<table>"));
        assert!(tbl.render(TableFormat::Typst).contains("#table("));
    }
}
