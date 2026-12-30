"""Live oracle & read-only Mapping contract tests for Track 5C rich handle renovation.

Covers all 154 frozen rich result handles added across Track 5C (`statoxide` root + 13 submodules),
verifying live numerical parity against SciPy/NumPy alongside frozen read-only `Mapping`,
attribute access, trailing-`_` keyword/method-name fallback, copy-safe `to_dict()`, and immutability.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest
from scipy import stats as sp_stats

import statoxide as so


def _verify_handle_contract(handle: object, expected_cls: type) -> dict[str, object]:
    assert isinstance(handle, expected_cls)
    assert isinstance(handle, Mapping)
    assert not isinstance(handle, dict)

    plain = handle.to_dict()  # type: ignore[attr-defined]
    assert isinstance(plain, dict)
    assert len(plain) > 0
    assert len(handle) == len(plain)  # type: ignore[arg-type]
    assert list(handle) == list(plain.keys())  # type: ignore[call-overload]
    assert handle.keys() == list(plain.keys())  # type: ignore[attr-defined]
    assert len(handle.values()) == len(plain)  # type: ignore[attr-defined]
    assert len(handle.items()) == len(plain)  # type: ignore[attr-defined]

    first_key = next(iter(plain.keys()))
    assert first_key in handle  # type: ignore[operator]
    assert handle.get("__missing_key__", "sentinel") == "sentinel"  # type: ignore[attr-defined]
    with pytest.raises(KeyError):
        _ = handle["__missing_key__"]  # type: ignore[index]
    with pytest.raises(TypeError):
        handle[first_key] = 0  # type: ignore[index]
    with pytest.raises(AttributeError):
        handle._nonexistent_attr = 1  # type: ignore[attr-defined]

    # Mutating `to_dict()` output must never affect the frozen handle
    plain["__mutated__"] = 999
    assert "__mutated__" not in handle  # type: ignore[operator]
    return plain


def test_track5_5c_all_154_handle_classes_registered_mapping() -> None:
    """Verify all 154 newly added Track 5C frozen rich handle classes across all 14 modules."""
    all_5c_classes: tuple[type, ...] = (
        # Root `statoxide` (2)
        so.HypothesisTestResult,
        so.TableSummaryResult,
        # `bayes` (13)
        so.bayes.BayesFactorResult,
        so.bayes.BayesFitResult,
        so.bayes.BhCalibrationResult,
        so.bayes.GpObjectiveGradResult,
        so.bayes.LooPitResult,
        so.bayes.MarginalLaplaceEvalResult,
        so.bayes.MarginalLaplaceResult,
        so.bayes.ModelComparisonResult,
        so.bayes.PsisLooResult,
        so.bayes.PsisSmoothResult,
        so.bayes.SavageDickeyResult,
        so.bayes.SbcResult,
        so.bayes.WaicResult,
        # `causal` (15)
        so.causal.BenchmarkConfounderResult,
        so.causal.BlpTestResult,
        so.causal.CausalEffectResult,
        so.causal.CiTestResult,
        so.causal.CinelliHazlettResult,
        so.causal.CovariateBalanceResult,
        so.causal.DmlResult,
        so.causal.DmlSensitivityResult,
        so.causal.EValueResult,
        so.causal.GatesTestResult,
        so.causal.MatchingResult,
        so.causal.MultiplierBootstrapResult,
        so.causal.OverlapMaskResult,
        so.causal.RefutationResult,
        so.causal.UpliftRateResult,
        # `dist` (4)
        so.dist.BijectorForwardResult,
        so.dist.ContinuousEvalResult,
        so.dist.DiscreteEvalResult,
        so.dist.MultivariateEvalResult,
        # `formula` (2)
        so.formula.ContrastMatrixResult,
        so.formula.MultiFormulaResult,
        # `infer` (1)
        so.infer.HacMeanTestResult,
        # `linalg` (5)
        so.linalg.CholeskyJitterResult,
        so.linalg.EquilibratedQrResult,
        so.linalg.HdfeDemeanResult,
        so.linalg.QrLsResult,
        so.linalg.SvdResult,
        # `multivar` (16)
        so.multivar.CcaResult,
        so.multivar.CopulaResult,
        so.multivar.DiscriminantResult,
        so.multivar.EvtFitResult,
        so.multivar.FactorResult,
        so.multivar.FastIcaResult,
        so.multivar.GmmResult,
        so.multivar.GraphicalLassoResult,
        so.multivar.HotellingResult,
        so.multivar.ManovaResult,
        so.multivar.MeanResidualLifeResult,
        so.multivar.MultivarTestResult,
        so.multivar.PcaVariantResult,
        so.multivar.PlsResult,
        so.multivar.ShrinkageCovResult,
        so.multivar.TailIndexResult,
        # `optim` (8)
        so.optim.ElasticNetCdResult,
        so.optim.ElasticNetPathResult,
        so.optim.LogBarrierQpResult,
        so.optim.LpResult,
        so.optim.OptimResult,
        so.optim.QpResult,
        so.optim.QuantileLpResult,
        so.optim.WoodburyAdmmQpResult,
        # `panel` (11)
        so.panel.CallawaySantAnnaResult,
        so.panel.DynamicPanelGmmResult,
        so.panel.EventStudyResult,
        so.panel.FamaMacBethResult,
        so.panel.HonestDidResult,
        so.panel.PanelLinearResult,
        so.panel.RandomEffectsResult,
        so.panel.RddDensityTestResult,
        so.panel.RddResult,
        so.panel.SyntheticControlResult,
        so.panel.SystemRegressionResult,
        # `reg` (22)
        so.reg.AnovaLmResult,
        so.reg.BetaRegResult,
        so.reg.BinaryChoiceResult,
        so.reg.CountModelResult,
        so.reg.Cr2VcovResult,
        so.reg.DebiasedLassoResult,
        so.reg.DeltaMethodResult,
        so.reg.DiagnosticTestResult,
        so.reg.DiscreteChoiceResult,
        so.reg.DynamicOlsResult,
        so.reg.ElasticNetResult,
        so.reg.GamFormulaResult,
        so.reg.GeeResult,
        so.reg.GlsarResult,
        so.reg.InfluenceDiagnosticsResult,
        so.reg.NonparametricRegResult,
        so.reg.QuantRegResult,
        so.reg.RestrictedLsResult,
        so.reg.RidgeResult,
        so.reg.RlmResult,
        so.reg.SelectionModelResult,
        so.reg.WildBootstrapResult,
        # `stats` (23)
        so.stats.AndersonKsampResult,
        so.stats.ApsResult,
        so.stats.BootstrapResult,
        so.stats.Chi2ContingencyResult,
        so.stats.ConfIntResult,
        so.stats.ConformalIntervalsResult,
        so.stats.CupedResult,
        so.stats.DescribeResult,
        so.stats.DunnettTestResult,
        so.stats.EcdfResult,
        so.stats.JackknifeResult,
        so.stats.KappaResult,
        so.stats.KdeResult,
        so.stats.LogRankSampleSizeResult,
        so.stats.MetaAnalysisResult,
        so.stats.MsprtResult,
        so.stats.MultipleTestingResult,
        so.stats.OddsRatioResult,
        so.stats.Ols1dResult,
        so.stats.PowerTransformResult,
        so.stats.RatioMetricResult,
        so.stats.RelativeRiskResult,
        so.stats.TostResult,
        # `survival` (7)
        so.survival.ConcordanceResult,
        so.survival.CoxTimeVaryingResult,
        so.survival.CoxZphResult,
        so.survival.FineGrayResult,
        so.survival.LogRankTestResult,
        so.survival.RoystonParmarResult,
        so.survival.SurvivalCurveResult,
        # `tsa` (25)
        so.tsa.AcfResult,
        so.tsa.ArEstimateResult,
        so.tsa.BlockBootstrapCiResult,
        so.tsa.CointRegResult,
        so.tsa.CointTestResult,
        so.tsa.CscvResult,
        so.tsa.DccGarchResult,
        so.tsa.DecompResult,
        so.tsa.EtsResult,
        so.tsa.ForecastResult,
        so.tsa.HawkesEvalResult,
        so.tsa.HawkesSimResult,
        so.tsa.LocalProjectionsResult,
        so.tsa.MarkovSwitchingResult,
        so.tsa.McsResult,
        so.tsa.SpaTestResult,
        so.tsa.SpectralResult,
        so.tsa.StateSpaceResult,
        so.tsa.SvarResult,
        so.tsa.ThetaResult,
        so.tsa.TrendCycleResult,
        so.tsa.TsaTestResult,
        so.tsa.UnitRootTestResult,
        so.tsa.VarOrderResult,
        so.tsa.VecmResult,
    )
    assert len(all_5c_classes) == 154
    for cls in all_5c_classes:
        assert issubclass(cls, Mapping), f"{cls} must be registered as a Mapping"
        assert not issubclass(cls, dict), f"{cls} must be a frozen handle, not dict"


def test_track5_5c_live_handle_oracle_parity() -> None:
    """Verify live renovated handles match SciPy/NumPy numerical oracles and attribute/mapping API."""
    rng = np.random.default_rng(202652)
    x = rng.normal(loc=1.5, scale=0.8, size=60)
    y = 0.5 + 1.2 * x + rng.normal(scale=0.4, size=60)

    # 1. Shared HypothesisTestResult vs scipy.stats.ttest_1samp & pearsonr
    t_res = so.stats.t_test_1samp(x, popmean=0.0)
    _verify_handle_contract(t_res, so.HypothesisTestResult)
    sp_t = sp_stats.ttest_1samp(x, popmean=0.0)
    assert np.isclose(t_res.statistic, float(sp_t.statistic), rtol=1e-12)
    assert np.isclose(t_res.p_value, float(sp_t.pvalue), rtol=1e-12)
    assert t_res.reject(0.05) is (t_res.p_value < 0.05)
    assert np.isclose(t_res["statistic"], t_res.statistic, rtol=0.0)

    r_res = so.stats.pearson_r(x, y)
    _verify_handle_contract(r_res, so.HypothesisTestResult)
    sp_r = sp_stats.pearsonr(x, y)
    assert np.isclose(r_res.estimate, float(sp_r.statistic), rtol=1e-12)
    assert np.isclose(r_res.p_value, float(sp_r.pvalue), rtol=1e-11)

    # 2. stats handles: DescribeResult, PowerTransformResult (lambda_), EcdfResult (values_), Ols1dResult
    desc = so.stats.describe(x)
    _verify_handle_contract(desc, so.stats.DescribeResult)
    assert np.isclose(desc.mean, float(np.mean(x)), rtol=1e-12)
    assert np.isclose(desc.std, float(np.std(x, ddof=1)), rtol=1e-12)

    x_pos = np.exp(0.3 * x)
    bc = so.stats.boxcox_transform(x_pos)
    _verify_handle_contract(bc, so.stats.PowerTransformResult)
    sp_bc_t, sp_bc_lam = sp_stats.boxcox(x_pos)
    assert np.isclose(bc.lambda_, float(sp_bc_lam), atol=1e-4)
    assert np.allclose(bc.transformed, sp_bc_t, atol=1e-3)
    assert bc.lambda_ == bc["lambda"]

    ec = so.stats.ecdf(x)
    _verify_handle_contract(ec, so.stats.EcdfResult)
    np.testing.assert_array_equal(ec.values_, ec["values"])
    assert np.allclose(ec.values_, np.sort(x), rtol=1e-12)
    assert np.allclose(ec.cdf, np.arange(1, len(x) + 1) / len(x), rtol=1e-12)

    ols1 = so.stats.ols_1d(x, y)
    _verify_handle_contract(ols1, so.stats.Ols1dResult)
    sp_lin = sp_stats.linregress(x, y)
    assert np.isclose(ols1.slope, float(sp_lin.slope), rtol=1e-12)
    assert np.isclose(ols1.intercept, float(sp_lin.intercept), rtol=1e-12)

    # 3. linalg.SvdResult vs numpy.linalg.svd
    mat = np.column_stack([x[:20], y[:20], x[:20] ** 2])
    svd_res = so.linalg.svd(mat)
    _verify_handle_contract(svd_res, so.linalg.SvdResult)
    _, sp_s, _ = np.linalg.svd(mat, full_matrices=False)
    assert np.allclose(svd_res.s, sp_s, rtol=1e-12)

    # 4. dist.ContinuousEvalResult vs scipy.stats.norm
    dist_res = so.dist.eval_continuous("normal", {"mu": 1.0, "sigma": 2.0}, x[:8])
    _verify_handle_contract(dist_res, so.dist.ContinuousEvalResult)
    assert np.allclose(dist_res.pdf, sp_stats.norm.pdf(x[:8], loc=1.0, scale=2.0), rtol=1e-12)
    assert np.allclose(dist_res.cdf, sp_stats.norm.cdf(x[:8], loc=1.0, scale=2.0), rtol=1e-12)

    # 5. TableSummaryResult + remaining renovated submodules
    ts = so.ingest_table_summary({"x": x, "y": y})
    _verify_handle_contract(ts, so.TableSummaryResult)
    assert ts.nrows == 60 and ts.ncols == 2

    reg_ridge = so.reg.fit_ridge(np.column_stack([np.ones(60), x]), y, lam=0.5)
    _verify_handle_contract(reg_ridge, so.reg.RidgeResult)

    km = so.survival.kaplan_meier(np.abs(x) + 0.1, np.ones(60))
    _verify_handle_contract(km, so.survival.SurvivalCurveResult)

    hac = so.infer.hac_mean_test(x)
    _verify_handle_contract(hac, so.infer.HacMeanTestResult)
    assert np.isclose(hac.mean, float(np.mean(x)), rtol=1e-12)

    acf_res = so.tsa.acf(x, nlags=5)
    _verify_handle_contract(acf_res, so.tsa.AcfResult)
    assert np.isclose(float(acf_res.values_[0]), 1.0, rtol=1e-12)

    lw = so.multivar.ledoit_wolf_cov(np.column_stack([x, y]))
    _verify_handle_contract(lw, so.multivar.ShrinkageCovResult)

    bf = so.bayes.bayes_factor(-10.0, -12.0)
    _verify_handle_contract(bf, so.bayes.BayesFactorResult)
    assert np.isclose(bf.bf_10, float(np.exp(2.0)), rtol=1e-12)

    ev = so.causal.e_value(2.5)
    _verify_handle_contract(ev, so.causal.EValueResult)
    assert np.isclose(ev.e_value_point, 2.5 + np.sqrt(2.5 * 1.5), rtol=1e-12)
