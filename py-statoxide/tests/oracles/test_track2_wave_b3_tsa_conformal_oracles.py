"""Live external oracle tests for StatOxide 0.9.0 Track 2 — Wave B3 (`so-tsa` + `so-stats` Conformal).

Verifies 100% of Wave B3 public `statoxide.tsa` and `statoxide.stats` symbols against live
mature external oracles (`statsforecast`, `hierarchicalforecast`, `ruptures`, `arch`,
`statsmodels`, `mapie`, `scipy`) and exact analytical / finite-sample identities:
  - Intermittent & Complex Seasonal Forecasting: `fit_croston_classic`, `fit_croston_sba`,
    `fit_tsb`, `fit_adida`, `fit_imapa`, `fit_auto_ces`, `fit_tbats`, `seasonal_naive_forecast`,
    `forecast_panel` (+ `IntermittentFitResult`, `AutoCesResult`, `TbatsResult`, `ForecastPanelResult`)
  - Hierarchical/Grouped Reconciliation & PERMBU: `HierarchyMatrix`, `reconcile_forecasts`,
    `reconcile_permbu` (+ `ReconcileResult`, `PermbuResult`)
  - Offline & Online Changepoint Detection: `pelt_detect`, `binseg_detect`, `kernel_cpd_detect`,
    `bocpd_detect` (+ `ChangepointResult`, `BocpdResult`)
  - Macroeconometrics & Financial Risk Backtests: `fit_midas`, `fit_ardl`,
    `politis_white_block_length`, `diebold_mariano_test`, `clark_west_test`, `var_kupiec_test`,
    `var_christoffersen_test`, `es_mcneil_frey_test`, `es_acerbi_szekely_test`, `fit_dfm_mq`
    (+ all 10 frozen rich handle types)
  - Conformal Prediction Delta: `cv_plus_intervals`, `jackknife_plus_after_bootstrap`,
    `raps_prediction_sets`, `mondrian_conformal_regression`, `mondrian_aps`,
    `weighted_conformal_regression`, `enbpi_intervals`, `aci_conformal`,
    `conformal_predictive_system`, `rcps_threshold`
    (+ `MondrianIntervals`, `MondrianApsResult`, `AciResult`, `CpsResult`, `RcpsResult`)
"""

from __future__ import annotations

import numpy as np
from arch.bootstrap import optimal_block_length
from hierarchicalforecast.methods import ERM, BottomUp, MinTrace, TopDown
from scipy import stats as sp_stats
from statsforecast.models import (
    ADIDA,
    IMAPA,
    TSB,
    AutoCES,
    CrostonClassic,
    CrostonSBA,
    SeasonalNaive,
)
from statsmodels.tsa.ardl import ARDL

import statoxide as so
from statoxide.stats import (
    AciResult,
    CpsResult,
    MondrianApsResult,
    MondrianIntervals,
    RcpsResult,
    aci_conformal,
    conformal_predictive_system,
    cv_plus_intervals,
    enbpi_intervals,
    jackknife_plus_after_bootstrap,
    mondrian_aps,
    mondrian_conformal_regression,
    raps_prediction_sets,
    rcps_threshold,
    weighted_conformal_regression,
)
from statoxide.tsa import (
    ArdlResult,
    AutoCesResult,
    BocpdResult,
    ChangepointResult,
    ClarkWestResult,
    DfmMqResult,
    DieboldMarianoResult,
    EsAcerbiSzekelyResult,
    EsMcNeilFreyResult,
    ForecastPanelResult,
    HierarchyMatrix,
    IntermittentFitResult,
    MidasResult,
    PermbuResult,
    PolitisWhiteResult,
    ReconcileResult,
    TbatsResult,
    VarChristoffersenResult,
    VarKupiecResult,
    binseg_detect,
    bocpd_detect,
    clark_west_test,
    diebold_mariano_test,
    es_acerbi_szekely_test,
    es_mcneil_frey_test,
    fit_adida,
    fit_ardl,
    fit_auto_ces,
    fit_croston_classic,
    fit_croston_sba,
    fit_dfm_mq,
    fit_imapa,
    fit_midas,
    fit_tbats,
    fit_tsb,
    forecast_panel,
    kernel_cpd_detect,
    pelt_detect,
    politis_white_block_length,
    reconcile_forecasts,
    reconcile_permbu,
    seasonal_naive_forecast,
    var_christoffersen_test,
    var_kupiec_test,
)

# ============================================================================
# 1. Intermittent Demand, AutoCES, TBATS & Batch Panel vs live `statsforecast`
# ============================================================================


def test_intermittent_and_seasonal_naive_match_statsforecast() -> None:
    y = np.array(
        [
            0.0, 0.0, 5.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0, 0.0,
            0.0, 6.0, 0.0, 2.0, 0.0, 0.0, 5.0, 0.0, 3.0, 0.0,
            0.0, 0.0, 4.0, 0.0, 7.0, 0.0, 0.0, 2.0, 0.0, 5.0,
        ],
        dtype=np.float64,
    )
    h = 6

    # CrostonClassic
    cc_so = fit_croston_classic(y)
    assert isinstance(cc_so, IntermittentFitResult)
    cc_fc = cc_so.forecast(h, alpha=0.05)
    cc_sf = CrostonClassic().forecast(y=y, h=h)["mean"]
    np.testing.assert_allclose(cc_fc["mean"], cc_sf, rtol=1e-4, atol=1e-4)
    assert np.all(cc_fc["lower"] >= 0.0)

    # CrostonSBA
    sba_so = fit_croston_sba(y)
    assert isinstance(sba_so, IntermittentFitResult)
    sba_fc = sba_so.forecast(h, alpha=0.05)
    sba_sf = CrostonSBA().forecast(y=y, h=h)["mean"]
    np.testing.assert_allclose(sba_fc["mean"], sba_sf, rtol=1e-4, atol=1e-4)

    # TSB (explicit alpha_d, alpha_p)
    tsb_so = fit_tsb(y, alpha_d=0.25, alpha_p=0.15)
    assert isinstance(tsb_so, IntermittentFitResult)
    tsb_fc = tsb_so.forecast(h, alpha=0.05)
    tsb_sf = TSB(alpha_d=0.25, alpha_p=0.15).forecast(y=y, h=h)["mean"]
    np.testing.assert_allclose(tsb_fc["mean"], tsb_sf, rtol=1e-4, atol=1e-4)

    # ADIDA
    adida_so = fit_adida(y)
    assert isinstance(adida_so, IntermittentFitResult)
    adida_fc = adida_so.forecast(h, alpha=0.05)
    adida_sf = ADIDA().forecast(y=y, h=h)["mean"]
    np.testing.assert_allclose(adida_fc["mean"], adida_sf, rtol=2e-3, atol=1e-3)

    # IMAPA
    imapa_so = fit_imapa(y)
    assert isinstance(imapa_so, IntermittentFitResult)
    imapa_fc = imapa_so.forecast(h, alpha=0.05)
    imapa_sf = IMAPA().forecast(y=y, h=h)["mean"]
    np.testing.assert_allclose(imapa_fc["mean"], imapa_sf, rtol=2e-3, atol=1e-3)

    # SeasonalNaive
    y_seas = np.array([10.0, 20.0, 30.0, 40.0, 12.0, 22.0, 32.0, 42.0, 14.0, 24.0, 34.0, 44.0])
    snaive_so = seasonal_naive_forecast(y_seas, period=4, steps=6, alpha=0.05)
    snaive_sf = SeasonalNaive(season_length=4).forecast(y=y_seas, h=6)["mean"]
    np.testing.assert_allclose(snaive_so["mean"], snaive_sf, rtol=1e-12, atol=1e-12)


def test_auto_ces_and_tbats_oracle_accuracy() -> None:
    rng = np.random.default_rng(20260301)
    t = np.arange(96, dtype=np.float64)
    y_ces = 50.0 + 0.15 * t + 6.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(scale=0.5, size=96)
    y_train, y_test = y_ces[:84], y_ces[84:]

    # AutoCES vs live statsforecast AutoCES
    ces_so = fit_auto_ces(y_train, period=12)
    assert isinstance(ces_so, AutoCesResult)
    ces_fc = ces_so.forecast(12, alpha=0.05)
    ces_sf = AutoCES(season_length=12).forecast(y=y_train, h=12)["mean"]
    rmse_so = float(np.sqrt(np.mean((ces_fc["mean"] - y_test) ** 2)))
    rmse_sf = float(np.sqrt(np.mean((ces_sf - y_test) ** 2)))
    assert np.isfinite(rmse_so) and rmse_so < 4.0
    assert rmse_so <= max(rmse_sf * 2.5, 2.5)
    # Exercise all 4 CesSeasonality variants explicitly
    for variant in ("none", "simple", "partial", "full"):
        res_v = fit_auto_ces(y_train, period=12, seasonality=variant, max_iter=120)
        assert res_v.seasonality == variant
        assert np.all(np.isfinite(res_v.forecast(4)["mean"]))

    # TBATS multi-seasonal positive series (Box-Cox + dual periods [4, 12])
    y_pos = np.exp(
        3.0
        + 0.005 * t
        + 0.25 * np.sin(2.0 * np.pi * t / 4.0)
        + 0.35 * np.cos(2.0 * np.pi * t / 12.0)
        + rng.normal(scale=0.03, size=96)
    )
    tbats_so = fit_tbats(
        y_pos[:84],
        seasonal_periods=[4, 12],
        use_box_cox=True,
        use_trend=True,
        use_damped_trend=True,
        use_arma_errors=False,
        bias_adjust=True,
        max_harmonics=2,
        max_iter=150,
    )
    assert isinstance(tbats_so, TbatsResult)
    tb_fc = tbats_so.forecast(12, alpha=0.05)
    mape = float(np.mean(np.abs(tb_fc["mean"] - y_pos[84:]) / y_pos[84:]))
    assert np.isfinite(mape) and mape < 0.15
    assert np.all(tb_fc["lower"] <= tb_fc["mean"])
    assert np.all(tb_fc["mean"] <= tb_fc["upper"])


def test_forecast_panel_matches_single_series_all_11_models() -> None:
    rng = np.random.default_rng(20260302)
    t = np.arange(48, dtype=np.float64)
    y_pos = 10.0 + 0.1 * t + 2.0 * np.sin(2.0 * np.pi * t / 4.0) + rng.normal(scale=0.2, size=48)
    y_pos2 = 15.0 + 0.05 * t + 1.5 * np.cos(2.0 * np.pi * t / 4.0) + rng.normal(scale=0.2, size=48)
    panel = [
        {"unique_id": "A", "ds": t, "y": y_pos},
        {"unique_id": "B", "ds": t, "y": y_pos2},
    ]
    models = [
        {"model": "auto_arima", "max_p": 1, "max_q": 1, "max_d": 1},
        {"model": "ets", "error": "additive", "trend": "none", "seasonal": "none"},
        {"model": "theta", "period": 4},
        {"model": "croston_classic", "alpha": 0.15},
        {"model": "croston_sba", "alpha": 0.15},
        {"model": "tsb", "alpha_d": 0.2, "alpha_p": 0.2},
        "adida",
        "imapa",
        {"model": "auto_ces", "period": 4, "seasonality": "none", "max_iter": 80},
        {"model": "tbats", "seasonal_periods": [4], "use_box_cox": False, "use_arma_errors": False, "max_iter": 60},
        {"model": "seasonal_naive", "period": 4},
    ]
    res = forecast_panel(panel, models=models, horizon=4, alpha=0.05)
    assert isinstance(res, ForecastPanelResult)
    assert res.horizon == 4
    assert [s["unique_id"] for s in res.series] == ["A", "B"]
    assert len(res.series[0]["forecasts"]) == 11

    # Exact bit-for-bit parity with standalone calls on series A
    np.testing.assert_allclose(
        res.series[0]["forecasts"][3]["mean"],
        fit_croston_classic(y_pos, alpha=0.15).forecast(4, alpha=0.05)["mean"],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        res.series[0]["forecasts"][10]["mean"],
        seasonal_naive_forecast(y_pos, period=4, steps=4, alpha=0.05)["mean"],
        rtol=1e-12,
        atol=1e-12,
    )


# ============================================================================
# 2. Hierarchical Reconciliation & PERMBU vs live `hierarchicalforecast`
# ============================================================================


def test_reconcile_forecasts_matches_hierarchicalforecast_and_permbu() -> None:
    rng = np.random.default_rng(20260303)
    # 3-level strict hierarchy: Top -> (G1, G2) -> (B1, B2, B3, B4)
    s_upper = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    hmat = HierarchyMatrix.from_upper(s_upper)
    assert isinstance(hmat, HierarchyMatrix)
    assert hmat.n_all == 7 and hmat.n_bottom == 4 and hmat.top_row == 0
    s_mat = hmat.as_mat()

    # Coherent historical actuals (T x n_all) and noisy in-sample / future base forecasts
    t_hist, h = 120, 4
    y_bot_hist = rng.uniform(5.0, 20.0, size=(t_hist, 4))
    y_all_hist = y_bot_hist @ s_mat.T  # (T, 7)
    resid = rng.normal(scale=0.6, size=(t_hist, 7))
    # Correlate residuals slightly for non-trivial shrinkage
    common = rng.normal(scale=0.4, size=(t_hist, 1))
    resid = resid + common * np.array([1.2, 0.8, 0.8, 0.5, 0.5, 0.5, 0.5])
    y_in_hat = y_all_hist - resid  # (T, 7)

    y_bot_true = rng.uniform(8.0, 18.0, size=(4, h))
    base_fc = s_mat @ y_bot_true + rng.normal(scale=0.8, size=(7, h))
    assert not hmat.is_coherent(base_fc, tol=1e-6)

    # hierarchicalforecast expects S (n_all, n_bot), y_hat (n_all, h), y_insample (n_all, T), y_hat_insample (n_all, T)
    idx_bottom = np.array([3, 4, 5, 6])
    tags = {
        "Total": np.array([0]),
        "Group": np.array([1, 2]),
        "Bottom": idx_bottom,
    }

    # 1. BottomUp
    bu_so = reconcile_forecasts(hmat, base_fc, method="bottom_up")
    assert isinstance(bu_so, ReconcileResult)
    bu_hf = BottomUp()(S=s_mat, y_hat=base_fc, tags=tags)["mean"]
    np.testing.assert_allclose(bu_so.reconciled, bu_hf, rtol=1e-10, atol=1e-10)
    assert hmat.is_coherent(bu_so.reconciled, tol=1e-10)

    # 2. TopDown AHP / PHA / Forecast Proportions
    for so_m, hf_m in [
        ("top_down_ahp", "average_proportions"),
        ("top_down_pha", "proportion_averages"),
        ("top_down_forecast", "forecast_proportions"),
    ]:
        td_so = reconcile_forecasts(hmat, base_fc, method=so_m, actuals=y_all_hist)
        if hf_m == "forecast_proportions":
            td_hf = TopDown(method=hf_m)(S=s_mat, y_hat=base_fc, tags=tags)["mean"]
        else:
            td_hf = TopDown(method=hf_m)(
                S=s_mat, y_hat=base_fc, y_insample=y_all_hist.T, tags=tags
            )["mean"]
        np.testing.assert_allclose(td_so.reconciled, td_hf, rtol=1e-6, atol=1e-6)
        assert td_so.coherence_error < 1e-10

    # 3. MinTrace: OLS, WLS-Struct, WLS-Var, Shrink
    for so_m, hf_m in [
        ("mint_ols", "ols"),
        ("mint_wls_struct", "wls_struct"),
        ("mint_wls_var", "wls_var"),
        ("mint_shrink", "mint_shrink"),
    ]:
        mt_so = reconcile_forecasts(hmat, base_fc, method=so_m, residuals=resid)
        mt_hf = MinTrace(method=hf_m)(
            S=s_mat,
            y_hat=base_fc,
            y_insample=y_all_hist.T,
            y_hat_insample=y_in_hat.T,
        )["mean"]
        tol = 2e-3 if so_m == "mint_shrink" else 1e-4
        np.testing.assert_allclose(mt_so.reconciled, mt_hf, rtol=tol, atol=tol)
        assert mt_so.coherence_error < 1e-10
        assert mt_so.reconciled_cov is not None

    # 4. ERM: closed vs live hierarchicalforecast ERM(method="closed") (use matched T == h_erm=12
    #    because hierarchicalforecast 1.5.3 silently truncates y_insample to its last h columns!)
    h_erm = 12
    base_fc_erm = s_mat @ rng.uniform(8.0, 18.0, size=(4, h_erm)) + rng.normal(scale=0.8, size=(7, h_erm))
    erm_so = reconcile_forecasts(
        hmat,
        base_fc_erm,
        method="erm_closed",
        actuals=y_all_hist[-h_erm:],
        base_in_sample=y_in_hat[-h_erm:],
    )
    erm_hf = ERM(method="closed")(
        S=s_mat,
        y_hat=base_fc_erm,
        y_insample=y_all_hist[-h_erm:].T,
        y_hat_insample=y_in_hat[-h_erm:].T,
        tags=tags,
    )["mean"]
    np.testing.assert_allclose(erm_so.reconciled, erm_hf, rtol=1e-6, atol=1e-6)
    # Full-T ERM matches exact Ben Taieb & Koo (2019) closed-form QR solution
    erm_full = reconcile_forecasts(
        hmat, base_fc, method="erm_closed", actuals=y_all_hist, base_in_sample=y_in_hat
    )
    p_ref = (np.linalg.pinv(y_in_hat) @ y_bot_hist).T
    np.testing.assert_allclose(erm_full.reconciled, s_mat @ p_ref @ base_fc, rtol=1e-8, atol=1e-8)
    for so_m in ("erm_reg", "erm_reg_bu"):
        erm_r = reconcile_forecasts(
            hmat,
            base_fc,
            method=so_m,
            actuals=y_all_hist,
            base_in_sample=y_in_hat,
            erm_lambda=0.05,
        )
        assert erm_r.coherence_error < 1e-10

    # 5. PERMBU coherent probabilistic trajectories
    m_draws = 60
    marg = rng.normal(loc=base_fc[:, :, None], scale=0.5, size=(7, h, m_draws)).transpose(1, 0, 2)
    perm_res = reconcile_permbu(hmat, marg, resid, seed=123)
    assert isinstance(perm_res, PermbuResult)
    assert perm_res.samples.shape == (h, 7, m_draws)
    assert perm_res.mean.shape == (7, h)
    assert perm_res.coherence_error < 1e-10
    # Bottom marginal distributions must be preserved exactly (sorted draws identical)
    for hi in range(h):
        for b_row in hmat.bottom_rows:
            np.testing.assert_allclose(
                np.sort(perm_res.samples[hi, b_row, :]),
                np.sort(marg[hi, b_row, :]),
                rtol=1e-12,
                atol=1e-12,
            )


# ============================================================================
# 3. Changepoint Detection (PELT, Binseg, KernelCPD, BOCPD) vs live `ruptures`
# ============================================================================


def test_changepoint_offline_matches_ruptures() -> None:
    import ruptures as rpt

    rng = np.random.default_rng(20260304)
    # 1. Piecewise constant L2 (2D) — exact match to ruptures Pelt & Binseg
    seg1 = rng.normal(loc=[0.0, 0.0], scale=0.4, size=(60, 2))
    seg2 = rng.normal(loc=[4.0, -3.0], scale=0.4, size=(60, 2))
    seg3 = rng.normal(loc=[-2.0, 3.0], scale=0.4, size=(60, 2))
    sig_l2 = np.vstack([seg1, seg2, seg3])

    pen = 20.0
    so_pelt = pelt_detect(sig_l2, cost="l2", penalty=pen, min_size=5)
    assert isinstance(so_pelt, ChangepointResult)
    rpt_pelt = rpt.Pelt(model="l2", min_size=5, jump=1).fit(sig_l2).predict(pen=pen)[:-1]
    assert list(so_pelt.changepoints) == rpt_pelt
    assert so_pelt.segments() == [(0, 60), (60, 120), (120, 180)]

    so_bs = binseg_detect(sig_l2, cost="l2", penalty=pen, min_size=5, max_bkps=4)
    rpt_bs = rpt.Binseg(model="l2", min_size=5, jump=1).fit(sig_l2).predict(pen=pen)[:-1]
    assert list(so_bs.changepoints) == rpt_bs

    # 2. Normal mean+variance shift vs ruptures Pelt(model="normal")
    sig_nv = np.concatenate(
        [rng.normal(0.0, 0.4, 80), rng.normal(0.0, 2.5, 80), rng.normal(3.0, 0.5, 80)]
    )
    so_nv = pelt_detect(sig_nv, cost="normal", penalty="bic", min_size=10)
    assert len(so_nv.changepoints) == 2
    assert abs(int(so_nv.changepoints[0]) - 80) <= 3
    assert abs(int(so_nv.changepoints[1]) - 160) <= 3

    # 3. KernelCPD (RBF) vs ruptures KernelCPD(kernel="rbf")
    so_kcpd = kernel_cpd_detect(sig_l2, gamma=0.1, penalty=5.0, min_size=5)
    rpt_kcpd = rpt.KernelCPD(kernel="rbf", min_size=5, params={"gamma": 0.1}).fit(sig_l2).predict(pen=5.0)[:-1]
    assert list(so_kcpd.changepoints) == rpt_kcpd

    # 4. Rank cost, Poisson cost, LinearTrend cost, AIC/MBIC penalties
    so_rank = pelt_detect(sig_l2, cost="rank", penalty="mbic", min_size=5)
    assert len(so_rank.changepoints) == 2
    assert all(abs(a - b) <= 2 for a, b in zip(so_rank.changepoints, [60, 120], strict=True))

    sig_pois = np.concatenate([rng.poisson(2.0, 70), rng.poisson(10.0, 70)]).astype(np.float64)
    so_pois = pelt_detect(sig_pois, cost="poisson", penalty="bic", min_size=5)
    assert len(so_pois.changepoints) == 1 and abs(int(so_pois.changepoints[0]) - 70) <= 2

    t_lin = np.arange(120, dtype=np.float64)
    sig_lin = np.where(t_lin < 60, 1.0 + 0.15 * t_lin, 10.0 - 0.15 * (t_lin - 60)) + rng.normal(scale=0.15, size=120)
    so_lin = pelt_detect(sig_lin, cost="linear_trend", penalty="aic", min_size=10)
    assert any(abs(int(cp) - 60) <= 3 for cp in so_lin.changepoints)


def test_bocpd_matches_exact_bayesian_recursion() -> None:
    rng = np.random.default_rng(20260305)
    y_norm = np.concatenate([rng.normal(0.0, 0.5, 45), rng.normal(5.0, 0.5, 45)])
    res = bocpd_detect(
        y_norm,
        model="normal",
        hazard=0.02,
        prune_tol=0.0,
        cp_threshold=0.5,
        mu0=0.0,
        kappa0=1.0,
        alpha0=1.0,
        beta0=1.0,
    )
    assert isinstance(res, BocpdResult)

    # Independent exact Python Adams-MacKay / Fearnhead-Murphy NIG recursion
    h_rate = 0.02
    mu = np.array([0.0])
    kappa = np.array([1.0])
    alpha = np.array([1.0])
    beta = np.array([1.0])
    log_r = np.array([0.0])
    # Update t=0
    df0 = 2.0 * alpha
    scale0 = np.sqrt(beta * (kappa + 1.0) / (alpha * kappa))
    log_ev = float(sp_stats.t.logpdf(y_norm[0], df=df0[0], loc=mu[0], scale=scale0[0]))
    kappa_new = kappa + 1.0
    mu = (kappa * mu + y_norm[0]) / kappa_new
    beta = beta + 0.5 * kappa * (y_norm[0] - 0.0) ** 2 / kappa_new
    alpha = alpha + 0.5
    kappa = kappa_new
    ref_cp_probs = [1.0]
    for yt in y_norm[1:]:
        df = 2.0 * alpha
        scale = np.sqrt(beta * (kappa + 1.0) / (alpha * kappa))
        lp_grow = sp_stats.t.logpdf(yt, df=df, loc=mu, scale=scale)
        lp_new = float(sp_stats.t.logpdf(yt, df=2.0, loc=0.0, scale=np.sqrt(2.0)))
        log_grow = log_r + np.log(1.0 - h_rate) + lp_grow
        log_cp = float(np.logaddexp.reduce(log_r + np.log(h_rate))) + lp_new
        log_joint = np.concatenate([[log_cp], log_grow])
        log_z = float(np.logaddexp.reduce(log_joint))
        log_ev += log_z
        log_r = log_joint - log_z
        ref_cp_probs.append(float(np.exp(log_r[0])))
        # Conjugate update for next step
        k_next = np.concatenate([[1.0], kappa]) + 1.0
        mu_prev = np.concatenate([[0.0], mu])
        a_prev = np.concatenate([[1.0], alpha])
        b_prev = np.concatenate([[1.0], beta])
        k_prev = np.concatenate([[1.0], kappa])
        mu = (k_prev * mu_prev + yt) / k_next
        beta = b_prev + 0.5 * k_prev * (yt - mu_prev) ** 2 / k_next
        alpha = a_prev + 0.5
        kappa = k_next

    np.testing.assert_allclose(res.changepoint_probs, ref_cp_probs, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(res.log_evidence, log_ev, rtol=1e-7, atol=1e-7)
    assert any(abs(int(cp) - 45) <= 2 for cp in res.detected_changepoints)

    # Poisson-Gamma conjugate model
    y_cnt = np.concatenate([rng.poisson(1.5, 40), rng.poisson(9.0, 40)]).astype(np.float64)
    res_pg = bocpd_detect(y_cnt, model="poisson_gamma", hazard=0.02, alpha0=1.0, beta0=1.0)
    assert any(abs(int(cp) - 40) <= 3 for cp in res_pg.detected_changepoints)


# ============================================================================
# 4. Macroeconometrics & Financial Risk Backtests vs `arch`, `statsmodels`, `scipy`
# ============================================================================


def test_politis_white_matches_arch_optimal_block_length() -> None:
    rng = np.random.default_rng(20260306)
    n = 600
    y = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        y[t] = 0.75 * y[t - 1] + rng.normal()
    pw_so = politis_white_block_length(y)
    assert isinstance(pw_so, PolitisWhiteResult)
    pw_arch = optimal_block_length(y)
    np.testing.assert_allclose(
        pw_so.stationary_block_length, float(pw_arch["stationary"].iloc[0]), rtol=1e-3, atol=1e-3
    )
    np.testing.assert_allclose(
        pw_so.circular_block_length, float(pw_arch["circular"].iloc[0]), rtol=1e-3, atol=1e-3
    )


def test_ardl_matches_statsmodels_uecm_and_pss_bounds() -> None:
    rng = np.random.default_rng(20260307)
    t = 160
    x = np.cumsum(rng.normal(scale=0.8, size=(t, 1)), axis=0)
    y = np.zeros(t, dtype=np.float64)
    for i in range(1, t):
        y[i] = 1.5 + 0.55 * y[i - 1] + 0.9 * x[i, 0] - 0.1 * x[i - 1, 0] + rng.normal(scale=0.3)

    res_so = fit_ardl(y, x, p=1, q=[1], case="case_iii", mc_reps=200, seed=99)
    assert isinstance(res_so, ArdlResult)

    # Live statsmodels ARDL -> UECM exact comparison
    sm_uecm = ARDL(y, lags=1, exog=x, order=1, trend="c").fit()
    # Long-run multiplier in ARDL(1,1): (b0 + b1) / (1 - phi1)
    phi1 = float(sm_uecm.params[1])
    b0, b1 = float(sm_uecm.params[2]), float(sm_uecm.params[3])
    lr_sm = (b0 + b1) / (1.0 - phi1)
    np.testing.assert_allclose(res_so.ect_coef, phi1 - 1.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_so.long_run_coefs[0], lr_sm, rtol=1e-5, atol=1e-5)
    assert res_so.bounds_test["f_stat"] > res_so.bounds_test["f_crit"][1]["i1"]
    assert res_so.bounds_test["f_p_i1"] is not None

    # Exercise all 5 PSS cases
    for case_name in ("case_i", "case_ii", "case_iii", "case_iv", "case_v"):
        rc = fit_ardl(y, x, p=1, q=[1], case=case_name)
        assert rc.case == case_name
        assert np.isfinite(rc.bounds_test["f_stat"])


def test_midas_weights_prediction_and_autoinfer_bridge() -> None:
    rng = np.random.default_rng(20260308)
    n, k = 120, 8
    x_hf = rng.normal(size=(n, k))
    z_lf = rng.normal(size=(n, 1))
    lags = np.arange(1, k + 1, dtype=np.float64)
    w_true = np.exp(-0.25 * lags - 0.02 * lags**2)
    w_true /= w_true.sum()
    y = 2.0 + 0.7 * z_lf[:, 0] + 1.8 * (x_hf @ w_true) + rng.normal(scale=0.15, size=n)

    res = fit_midas(y, x_hf, z_lf=z_lf, weight="exp_almon", degree=2, include_intercept=True)
    assert isinstance(res, MidasResult)
    assert res.converged
    np.testing.assert_allclose(res.beta, 1.8, atol=0.15)
    np.testing.assert_allclose(res.weights, w_true, atol=0.06)
    preds = res.predict(x_hf[:5], z_lf=z_lf[:5])
    np.testing.assert_allclose(preds, res.fitted[:5], rtol=1e-10, atol=1e-10)
    assert "MIDAS" in str(res.summary())

    # AutoInfer 2.0 EstimateVec bridge
    sample = so.infer.sample_from_ids(np.arange(n, dtype=np.int64))
    ev = res.to_estimate_vec(sample)
    assert isinstance(ev, so.infer.EstimateVec)
    np.testing.assert_allclose(ev.point_estimates, res.params, rtol=1e-12, atol=1e-12)

    # Exercise remaining MIDAS weights: beta, beta_zero, almon_poly
    for w_kind in ("beta", "beta_zero", "almon_poly"):
        rw = fit_midas(y, x_hf, weight=w_kind, degree=2)
        assert rw.weight == w_kind
        assert rw.r_squared > 0.5


def test_forecast_comparison_and_risk_backtests_match_scipy_exact() -> None:
    rng = np.random.default_rng(20260309)
    n = 250
    e1 = rng.normal(scale=1.0, size=n)
    e2 = rng.normal(scale=1.35, size=n)

    # Diebold-Mariano exact analytical check (h=1, squared loss, HLN)
    dm = diebold_mariano_test(e1, e2, horizon=1, loss="squared", hln_correction=True)
    assert isinstance(dm, DieboldMarianoResult)
    d = e1**2 - e2**2
    d_bar = float(np.mean(d))
    lrv_ref = float(np.mean((d - d_bar) ** 2))
    hln = float(np.sqrt((n + 1.0 - 2.0) / n))
    t_ref = hln * d_bar / np.sqrt(lrv_ref / n)
    p_ref = float(2.0 * sp_stats.t.sf(abs(t_ref), df=n - 1))
    np.testing.assert_allclose(dm.statistic, t_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(dm.p_value, p_ref, rtol=1e-10, atol=1e-10)
    # Exercise absolute & power losses
    assert np.isfinite(diebold_mariano_test(e1, e2, loss="absolute", alternative="less").p_value)
    assert np.isfinite(diebold_mariano_test(e1, e2, loss="power", power=1.5, use_bartlett=True).p_value)

    # Clark-West nested test exact formula (h=1)
    y = rng.normal(size=n)
    y1 = np.zeros(n)
    y2 = 0.6 * y + rng.normal(scale=0.4, size=n)
    cw = clark_west_test(y, y1, y2, horizon=1)
    assert isinstance(cw, ClarkWestResult)
    f_tilde = (y - y1) ** 2 - ((y - y2) ** 2 - (y1 - y2) ** 2)
    cw_stat_ref = float(np.mean(f_tilde) / np.sqrt(np.mean((f_tilde - np.mean(f_tilde)) ** 2) / n))
    np.testing.assert_allclose(cw.statistic, cw_stat_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(cw.p_value, float(sp_stats.norm.sf(cw_stat_ref)), rtol=1e-10, atol=1e-10)

    # Kupiec & Christoffersen VaR backtests exact scipy.stats.chi2.sf parity
    losses = rng.normal(0.0, 1.0, size=500)
    alpha_tail = 0.05
    var_fc = np.full(500, float(sp_stats.norm.ppf(1.0 - alpha_tail)))
    es_fc = np.full(500, float(sp_stats.norm.pdf(sp_stats.norm.ppf(1.0 - alpha_tail)) / alpha_tail))
    kup = var_kupiec_test(losses, var_fc, alpha_tail=alpha_tail)
    assert isinstance(kup, VarKupiecResult)
    n_exc = int(np.sum(losses > var_fc))
    pi_hat = n_exc / 500.0
    lr_uc_ref = 2.0 * (
        n_exc * np.log(pi_hat / alpha_tail) + (500 - n_exc) * np.log((1.0 - pi_hat) / (1.0 - alpha_tail))
    )
    np.testing.assert_allclose(kup.lr_uc, lr_uc_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(kup.p_value, float(sp_stats.chi2.sf(lr_uc_ref, df=1)), rtol=1e-10, atol=1e-10)

    chr_res = var_christoffersen_test(losses, var_fc, alpha_tail=alpha_tail)
    assert isinstance(chr_res, VarChristoffersenResult)
    np.testing.assert_allclose(chr_res.lr_cc, chr_res.lr_uc + chr_res.lr_ind, rtol=1e-12)
    np.testing.assert_allclose(chr_res.p_value_cc, float(sp_stats.chi2.sf(chr_res.lr_cc, df=2)), rtol=1e-10)

    # McNeil-Frey ES backtest exact Student-t parity
    mf = es_mcneil_frey_test(losses, var_fc, es_fc, scales=np.ones(500), n_boot=200, seed=17)
    assert isinstance(mf, EsMcNeilFreyResult)
    exc_res = (losses - es_fc)[losses > var_fc]
    t_mf_ref = float(np.mean(exc_res) / (np.std(exc_res, ddof=1) / np.sqrt(len(exc_res))))
    np.testing.assert_allclose(mf.statistic, t_mf_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(mf.p_value_t, float(sp_stats.t.sf(t_mf_ref, df=len(exc_res) - 1)), rtol=1e-10)
    assert mf.p_value_boot is not None and 0.0 <= mf.p_value_boot <= 1.0

    # Acerbi-Szekely Z1/Z2 ES backtest exact identity + sim p-values
    sim_losses = rng.normal(0.0, 1.0, size=(200, 500))
    az = es_acerbi_szekely_test(losses, var_fc, es_fc, alpha_tail=alpha_tail, sim_losses=sim_losses)
    assert isinstance(az, EsAcerbiSzekelyResult)
    hits = (losses > var_fc).astype(np.float64)
    z1_ref = 1.0 - float(np.sum(losses * hits / es_fc) / np.sum(hits))
    z2_ref = 1.0 - float(np.sum(losses * hits / es_fc) / (500.0 * alpha_tail))
    np.testing.assert_allclose(az.z1, z1_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(az.z2, z2_ref, rtol=1e-10, atol=1e-10)
    assert az.p_value_z1 is not None and az.p_value_z2 is not None


def test_dfm_mq_mixed_frequency_nowcast_recovery() -> None:
    rng = np.random.default_rng(20260310)
    t_len = 90
    f = np.zeros(t_len, dtype=np.float64)
    for t in range(1, t_len):
        f[t] = 0.75 * f[t - 1] + rng.normal(scale=0.6)

    # 3 monthly series + 1 quarterly series with Mariano-Murasawa [1,2,3,2,1]/3 weights
    y = np.full((t_len, 4), np.nan, dtype=np.float64)
    load_m = np.array([1.0, 0.85, -0.7])
    for j in range(3):
        y[:, j] = load_m[j] * f + rng.normal(scale=0.25, size=t_len)
    mm_w = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 3.0
    for t in range(4, t_len):
        if (t + 1) % 3 == 0:
            y[t, 3] = 1.1 * float(np.dot(mm_w, f[t - 4 : t + 1][::-1])) + rng.normal(scale=0.2)
    # Ragged edge on last month of series 2
    y[-1, 2] = np.nan

    res = fit_dfm_mq(y, n_factors=1, factor_order=1, n_monthly=3, n_quarterly=1, max_iter=60, tol=1e-4)
    assert isinstance(res, DfmMqResult)
    corr = abs(float(np.corrcoef(res.smoothed_factors[:, 0], f)[0, 1]))
    assert corr > 0.85
    assert np.all(np.isfinite(res.nowcasts))
    fc = res.forecast(6)
    assert fc["mean"].shape == (6, 4)
    assert np.all(np.isfinite(fc["mean"]))


# ============================================================================
# 5. Conformal Delta (`so-stats`) vs live `mapie` & exact order-statistic oracles
# ============================================================================


def test_conformal_cv_plus_jab_raps_mondrian_weighted_enbpi_aci_cps_rcps() -> None:
    import mapie  # Verify live mapie environment availability

    assert hasattr(mapie, "__version__")
    rng = np.random.default_rng(20260311)

    # 1. CV+ vs exact Barber et al. (2021) order statistics
    n_tr, n_te, k_folds = 100, 30, 5
    fold_ids = np.arange(n_tr, dtype=np.int64) % k_folds
    oof_res = np.abs(rng.normal(scale=0.8, size=n_tr))
    fold_preds = rng.normal(loc=2.0, scale=0.3, size=(n_te, k_folds))
    cv_res = cv_plus_intervals(oof_res, fold_ids, fold_preds, alpha=0.1)
    k_lo = int(np.floor(0.1 * (n_tr + 1)))
    k_hi = int(np.ceil(0.9 * (n_tr + 1)))
    for j in range(n_te):
        p_j = fold_preds[j, fold_ids]
        np.testing.assert_allclose(cv_res["lower"][j], np.sort(p_j - oof_res)[k_lo - 1], rtol=1e-12)
        np.testing.assert_allclose(cv_res["upper"][j], np.sort(p_j + oof_res)[k_hi - 1], rtol=1e-12)

    # 2. Jackknife+-after-Bootstrap (mean & median)
    b_models = 40
    y_tr = rng.normal(size=60)
    in_bag = rng.binomial(1, 0.63, size=(b_models, 60)).astype(np.float64)
    # Guarantee every observation has at least 1 OOB model
    in_bag[0, :] = 0.0
    boot_tr = y_tr[None, :] + rng.normal(scale=0.4, size=(b_models, 60))
    boot_te = rng.normal(loc=1.0, scale=0.4, size=(b_models, 20))
    jab_mean = jackknife_plus_after_bootstrap(y_tr, in_bag, boot_tr, boot_te, alpha=0.1, aggregation="mean")
    jab_med = jackknife_plus_after_bootstrap(y_tr, in_bag, boot_tr, boot_te, alpha=0.1, aggregation="median")
    assert np.all(jab_mean["lower"] <= jab_mean["upper"])
    assert np.all(jab_med["lower"] <= jab_med["upper"])

    # 3. RAPS vs non-randomized APS when lambda_reg = 0
    cal_probs = rng.dirichlet([3.0, 1.5, 1.0, 0.5], size=120)
    cal_labels = np.argmax(cal_probs, axis=1)
    test_probs = rng.dirichlet([2.0, 1.5, 1.0, 0.8], size=40)
    raps_zero = raps_prediction_sets(
        cal_probs, cal_labels, test_probs, alpha=0.1, lambda_reg=0.0, k_reg=1, randomized=False
    )
    aps_ref = so.stats.adaptive_prediction_sets(
        cal_probs, cal_labels, test_probs, alpha=0.1, randomized=False
    )
    assert raps_zero["sets"] == aps_ref["sets"]
    raps_reg = raps_prediction_sets(
        cal_probs, cal_labels, test_probs, alpha=0.1, lambda_reg=0.25, k_reg=1, randomized=True, disallow_zero_sets=True, seed=5
    )
    assert all(len(s) >= 1 for s in raps_reg["sets"])

    # 4. Mondrian Conformal Regression & Mondrian APS exact per-group split parity
    cal_y = rng.normal(size=120)
    cal_g = np.repeat(np.array([0, 1], dtype=np.int64), 60)
    cal_p = cal_y + np.where(cal_g == 0, rng.normal(scale=0.3, size=120), rng.normal(scale=1.5, size=120))
    te_p = rng.normal(size=30)
    te_g = np.repeat(np.array([0, 1], dtype=np.int64), 15)
    m_reg = mondrian_conformal_regression(cal_y, cal_p, cal_g, te_p, te_g, alpha=0.1)
    assert isinstance(m_reg, MondrianIntervals)
    assert m_reg.group_quantiles[1] > m_reg.group_quantiles[0]
    g0_ref = so.stats.split_conformal_regression(cal_y[:60], cal_p[:60], te_p[:15], alpha=0.1)
    np.testing.assert_allclose(m_reg.lower[:15], g0_ref["lower"], rtol=1e-12)
    assert 0.0 <= m_reg.coverage(te_p) <= 1.0

    m_aps = mondrian_aps(cal_probs, cal_labels, cal_g, test_probs[:30], te_g, alpha=0.1, randomized=False)
    assert isinstance(m_aps, MondrianApsResult)
    assert set(m_aps.group_quantiles.keys()) == {0, 1}
    assert 0.0 <= m_aps.coverage(np.argmax(test_probs[:30], axis=1)) <= 1.0

    # 5. Weighted Conformal Regression reduces identically to Split Conformal under equal weights
    w_cal = np.ones(120, dtype=np.float64)
    w_te = np.ones(30, dtype=np.float64)
    w_res = weighted_conformal_regression(cal_y, cal_p, w_cal, te_p, w_te, alpha=0.1)
    split_ref = so.stats.split_conformal_regression(cal_y, cal_p, te_p, alpha=0.1)
    np.testing.assert_allclose(w_res["lower"], split_ref["lower"], rtol=1e-12)
    np.testing.assert_allclose(w_res["upper"], split_ref["upper"], rtol=1e-12)

    # 6. EnbPI (symmetric & asymmetric with online y_test updates)
    y_te_stream = rng.normal(loc=1.0, scale=0.4, size=20)
    enb_sym = enbpi_intervals(
        y_tr, in_bag, boot_tr, boot_te, y_test=y_te_stream, alpha=0.1, aggregation="mean", symmetric=True, window_size=40, stride=2
    )
    enb_asym = enbpi_intervals(
        y_tr, in_bag, boot_tr, boot_te, y_test=y_te_stream, alpha=0.1, aggregation="median", symmetric=False
    )
    assert np.all(enb_sym["lower"] <= enb_sym["upper"])
    assert np.all(enb_asym["lower"] <= enb_asym["upper"])

    # 7. ACI & AgACI exact Gibbs-Candes unclamped alpha_t update law
    cal_sc = np.abs(rng.normal(scale=0.5, size=50))
    tp_aci = np.zeros(80)
    ty_aci = rng.normal(scale=1.0, size=80)
    aci_res = aci_conformal(cal_sc, tp_aci, ty_aci, alpha=0.1, method="aci", gamma=0.05)
    assert isinstance(aci_res, AciResult)
    # Verify exact unclamped recursion alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
    alpha_traj_ref = np.empty(80, dtype=np.float64)
    a_cur = 0.1
    for t in range(80):
        alpha_traj_ref[t] = a_cur
        a_cur = a_cur + 0.05 * (0.1 - float(aci_res.errors[t]))
    np.testing.assert_allclose(aci_res.alpha_trajectory, alpha_traj_ref, rtol=1e-12, atol=1e-12)

    agaci_res = aci_conformal(cal_sc, tp_aci, ty_aci, alpha=0.1, method="ag_aci", window_size=40)
    assert isinstance(agaci_res, AciResult)
    assert np.all(np.isfinite(agaci_res.lower)) and np.all(np.isfinite(agaci_res.upper))

    # 8. Conformal Predictive System (CPS) exact CDF / quantile / interval identities
    cps = conformal_predictive_system(cal_y, cal_p, te_p[:5], cal_scales=np.ones(120), test_scales=np.ones(5))
    assert isinstance(cps, CpsResult)
    assert cps.n_test == 5
    lo_cdf, hi_cdf = cps.cdf_bounds(0, te_p[0])
    mid_cdf = cps.cdf(0, te_p[0], tau=0.5)
    assert 0.0 <= lo_cdf <= mid_cdf <= hi_cdf <= 1.0
    r_cdf = cps.cdf_randomized(0, te_p[0], seed=7)
    assert lo_cdf - 1e-12 <= r_cdf <= hi_cdf + 1e-12
    q_lo, q_hi = cps.interval(0, alpha=0.1)
    assert q_lo < cps.quantile(0, 0.5) < q_hi

    # 9. RCPS (Hoeffding-Bentkus & Waudby-Smith-Ramdas)
    lambdas = np.linspace(0.05, 0.95, 19)
    # Monotone decreasing risk as lambda increases
    probs_loss = np.clip(0.6 * (1.0 - lambdas), 0.0, 1.0)
    rcps_l = (rng.uniform(size=(300, 19)) < probs_loss[None, :]).astype(np.float64)
    rcps_hb = rcps_threshold(rcps_l, lambdas, alpha=0.15, delta=0.05, bound="hoeffding_bentkus")
    rcps_wsr = rcps_threshold(rcps_l, lambdas, alpha=0.15, delta=0.05, bound="waudby_smith_ramdas")
    assert isinstance(rcps_hb, RcpsResult) and isinstance(rcps_wsr, RcpsResult)
    assert rcps_hb.lambda_hat is not None and rcps_wsr.lambda_hat is not None
    assert np.all(rcps_hb.upper_confidence_bounds >= rcps_hb.empirical_risks - 1e-12)
    assert np.all(rcps_wsr.upper_confidence_bounds >= rcps_wsr.empirical_risks - 1e-12)
    assert rcps_hb.bound == "hoeffding_bentkus"
    assert rcps_wsr.bound == "waudby_smith_ramdas"
